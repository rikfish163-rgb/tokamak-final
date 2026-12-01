"""Timestamp-based, strictly trailing 17-channel features and a bounded online engine."""
from collections import deque

import numpy as np

if __package__:
    from .shared import data, reference
else:
    from shared import data, reference

CHANNELS = ("ip", "v_loop", "ne_nG", "qa_proxy", "dx_a", "dy_a", "Z_proxy",
            "n=1 amplitude", "Mir_VV", "sxr_mean", "sxr_var", "sxr_skew", "sxr_kurt",
            "xuv_ratio", "xuv_var", "xuv_skew", "xuv_kurt")
COLS = [data.RAW23.index(c) for c in CHANNELS]
START_SAMPLES = 32
STRIDE = 5
GROUPS = ("last", "mean8", "mean32", "mean128", "change8", "change16_48",
          "change32_96", "relative_slope8", "relative_slope16_48",
          "relative_slope32_96", "std8", "std32", "volatility_growth", "prefix_deviation")
INTERACTIONS = ("mag_rms_n1", "mag_rms_mir", "mag_growth_n1", "mag_growth_mir",
                "mag_joint_growth", "position_amplitude", "position_rate",
                "sxr_variance_growth", "xuv_variance_growth", "radiation_joint_growth",
                "radiation_shape_joint", "ip_drop127")
FEATURE_NAMES = tuple(f"{group}:{c}" for group in GROUPS for c in CHANNELS) + INTERACTIONS


def read(device, shot):
    s = data.read_signals(device, shot)
    x = s["values"][:, COLS].astype(np.float64)
    x[~s["available"][:, COLS]] = np.nan
    return s["times"], x


def prefix(x):
    return reference.prefix(x)


def coordinates(prefixes, fallback=None):
    return reference.coordinates(prefixes, fallback)


def _safe_ratio(a, b, floor):
    return a / np.maximum(np.abs(b), floor)


def _moments(times, grid, counts, sums, squares):
    """(t-width, t] windows; a 0.1 ns boundary tolerance defeats clock cancellation."""
    end = grid + 1
    now = times[grid]

    def mean(width, offset=0., squared=False):
        stop = end if offset == 0 else np.searchsorted(times, now - offset + 1e-10, side="right")
        start = np.searchsorted(times, now - offset - width + 1e-10, side="right")
        n = (stop - start)[:, None]
        totals = squares if squared else sums
        good = (n > 0) & (counts[stop] - counts[start] == n)
        return np.where(good, (totals[stop] - totals[start]) / np.maximum(n, 1), np.nan)

    m8, m32, m128 = mean(.008), mean(.032), mean(.128)
    prev8, m16, prev48 = mean(.008, .008), mean(.016), mean(.048, .016)
    prev96 = mean(.096, .032)
    std8 = np.sqrt(np.maximum(0., mean(.008, squared=True) - m8 ** 2))
    std32 = np.sqrt(np.maximum(0., mean(.032, squared=True) - m32 ** 2))
    prev32 = mean(.032, .032)
    prevstd32 = np.sqrt(np.maximum(0., mean(.032, .032, squared=True) - prev32 ** 2))
    rms32 = np.sqrt(np.maximum(0., mean(.032, squared=True)))
    prevrms32 = np.sqrt(np.maximum(0., mean(.032, .032, squared=True)))
    return m8, m32, m128, prev8, m16, prev48, prev96, std8, std32, prevstd32, rms32, prevrms32, prev32


def _assemble(last, old_ip, reference_start, parts, coords):
    m8, m32, m128, p8, m16, p48, p96, s8, s32, ps32, rms, prms, p32 = parts
    center, scale, change = (coords[:, i] for i in range(3))
    diff = (m8 - p8, m16 - p48, m32 - p96)
    slopes = [_safe_ratio(d, prev, .02 * scale) / dt
              for d, prev, dt in zip(diff, (p8, p48, p96), (.008, .032, .064), strict=True)]
    columns = [(level - center) / scale for level in (last, m8, m32, m128)]
    columns += [d / change for d in diff] + slopes
    columns += [s8 / change, s32 / change, _safe_ratio(s32 - ps32, ps32, .01 * change),
                (last - reference_start) / scale]
    mag = [CHANNELS.index(c) for c in ("n=1 amplitude", "Mir_VV")]
    growth = _safe_ratio(rms[:, mag] - prms[:, mag], prms[:, mag], .01 * scale[:, mag])
    columns += [rms[:, mag] / scale[:, mag], growth,
                np.sqrt(np.maximum(0., growth[:, 0]) * np.maximum(0., growth[:, 1]))[:, None]]
    xy = [CHANNELS.index(c) for c in ("dx_a", "dy_a")]
    norm = np.sqrt(np.sum(scale[:, xy] ** 2, axis=1))
    amplitude = np.sqrt(np.sum((last[:, xy] - reference_start[:, xy]) ** 2, axis=1))
    prior_amp = np.sqrt(np.sum((p8[:, xy] - reference_start[:, xy]) ** 2, axis=1))
    columns += [(amplitude / norm)[:, None], ((amplitude - prior_amp) / norm / .008)[:, None]]
    radiation = [CHANNELS.index(c) for c in ("sxr_var", "xuv_var")]
    rgrowth = _safe_ratio(m32[:, radiation] - p32[:, radiation], p32[:, radiation],
                         .01 * scale[:, radiation])
    columns += [rgrowth, np.sqrt(np.maximum(0., rgrowth[:, 0]) *
                                np.maximum(0., rgrowth[:, 1]))[:, None]]
    shape = (last - reference_start) / scale
    sx = np.sqrt(np.mean(shape[:, [11, 12]] ** 2, axis=1))
    xu = np.sqrt(np.mean(shape[:, [15, 16]] ** 2, axis=1))
    columns += [np.sqrt(sx * xu)[:, None]]
    drop = np.full(len(last), np.nan)
    np.divide(old_ip - last[:, 0], np.abs(old_ip), out=drop,
              where=np.isfinite(old_ip) & (old_ip != 0))
    columns += [drop[:, None]]
    return np.column_stack(columns).astype(np.float32)


def batch(times, x, source, history=(), *, align=True):
    """No labels/whole-shot statistics. History contains completed-shot prefix summaries."""
    times, x = np.asarray(times, float), np.asarray(x, float)
    if x.shape != (len(times), len(CHANNELS)) or not len(times):
        raise ValueError("nonempty time-aligned 17-channel matrix required")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("timestamps must be finite and strictly increasing")
    good = np.isfinite(x)
    clean = np.where(good, x, 0.)
    counts, sums, squares = [np.vstack([np.zeros(len(CHANNELS)), np.cumsum(v, axis=0)])
                             for v in (good, clean, clean ** 2)]
    grid = np.arange(0, len(x), STRIDE)
    parts = _moments(times, grid, counts, sums, squares)
    before = coordinates(history, source) if align and len(history) else source
    after = coordinates([*list(history)[-127:], prefix(x)], source) if align else source
    stats = np.repeat(before[None], len(grid), axis=0)
    # The complete current prefix is used only after its 32nd sample has arrived.
    stats[grid >= START_SAMPLES - 1] = after
    initial = np.repeat(prefix(x)[0][None], len(grid), axis=0)
    for i, endpoint in enumerate(grid[grid < START_SAMPLES - 1]):
        initial[i] = prefix(x[:endpoint + 1])[0]
    old_ip = np.full(len(grid), np.nan)
    eligible = grid >= 127
    old = np.maximum(0, grid - 127)
    valid = eligible & (counts[grid + 1, 0] - counts[old, 0] == 128)
    old_ip[valid] = x[old[valid], 0]
    return grid, _assemble(x[grid], old_ip, initial, parts, stats)


class OnlineFeatures:
    """Single stream, O(512*channels) memory; source/history are immutable for the shot."""

    def __init__(self, source, history=(), *, align=True):
        self.source = np.array(source, copy=True)
        self.history = [np.array(p, copy=True) for p in history][-128:]
        self.align = align
        self.before = coordinates(self.history, self.source) if align and self.history else self.source
        self.after = None
        self.records = deque(maxlen=512)
        self.initial = []
        self.total = np.zeros((3, len(CHANNELS)))
        self.n = 0
        self.last_time = None

    def push(self, time, value):
        value = np.asarray(value, float)
        if value.shape != (len(CHANNELS),) or not np.isfinite(time):
            raise ValueError("invalid streamed sample")
        if self.last_time is not None and time <= self.last_time:
            raise ValueError("stream time did not increase")
        if self.last_time is not None and time - self.last_time < .0005 - 1e-10:
            raise ValueError("online ring supports the audited 1 kHz contract and rates <= 2 kHz")
        self.last_time = time
        self.records.append((time, value.copy(), self.total.copy()))
        good = np.isfinite(value)
        clean = np.where(good, value, 0.)
        self.total += np.stack([good, clean, clean ** 2])
        if self.n < START_SAMPLES:
            self.initial.append(value.copy())
        endpoint = self.n
        self.n += 1
        if endpoint % STRIDE:
            return None
        start = prefix(np.asarray(self.initial))[0]
        if self.n >= START_SAMPLES and self.after is None:
            self.after = coordinates([*self.history[-127:], prefix(np.asarray(self.initial))],
                                     self.source) if self.align else self.source
        stats = self.after if self.after is not None else self.before
        times = np.asarray([r[0] for r in self.records])
        cumulative = np.stack([r[2] for r in self.records] + [self.total])
        parts = _moments(times, np.array([len(times) - 1]),
                         cumulative[:, 0], cumulative[:, 1], cumulative[:, 2])
        old_ip = np.array([np.nan])
        if self.n >= 128:
            old = self.records[-128]
            if self.total[0, 0] - old[2][0, 0] == 128:
                old_ip[0] = old[1][0]
        return _assemble(value[None], old_ip, start[None], parts, stats[None])[0]

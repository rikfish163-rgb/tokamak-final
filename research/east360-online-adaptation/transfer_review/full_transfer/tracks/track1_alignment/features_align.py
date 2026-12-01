"""Track 1 causal input transformations; established WP2 files are read-only."""
import importlib.util
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]
sys.path.insert(0, str(BASE))
spec = importlib.util.spec_from_file_location("track1_wp2_features", BASE / "features.py")
wp2 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = wp2
spec.loader.exec_module(wp2)
data = wp2.data
CHANNELS = wp2.CHANNELS + ("Mir_avg_amp", "Mir_avg_fre", "mode_number_n", "CIII", "Bt")
COLS = [data.RAW23.index(c) for c in CHANNELS]
IDENTITY = np.stack([np.zeros(17), np.ones(17), np.ones(17)])
EXTRA_NAMES = tuple(f"{g}:{c}" for g in ("last", "mean32", "change32", "valid", "coverage32")
                    for c in CHANNELS[17:])
EVOLUTION_NAMES = (
    "n1_growth", "mir_growth", "frequency_persistence", "low_frequency_fraction",
    "sxr_relative_collapse", "xuv_relative_rise", "radiation_synchrony",
    "density_velocity", "qa_velocity", "dx_velocity", "dy_velocity",
    "position_accumulated_deviation",
)


def is_timely(t, down):
    """One strict boundary, shared by ranking, sampling and first-alarm grading."""
    if down is None:
        return np.ones_like(np.asarray(t), dtype=bool)
    return np.asarray(t) < float(down) - .030


def read(device, sid):
    s = data.read_signals(device, sid)
    x = s["values"][:, COLS].astype(float)
    x[~s["available"][:, COLS]] = np.nan
    return s["times"], x


def prefix(x):
    return wp2.prefix(x)


def coordinates(prefixes, fallback=None):
    """Unsupported additional channels retain NaN values, with finite scale defaults."""
    if fallback is None:
        fallback = np.stack([np.zeros(22), np.ones(22), np.ones(22)])
    return wp2.coordinates(prefixes, fallback)


class RelativeInput:
    """Signed dimensionless numeric proxies; no unverified unit or polarity correction."""

    def __init__(self, source, history=()):
        self.source = np.array(source, copy=True)
        self.history = [np.array(p, copy=True) for p in history][-128:]
        self.past = coordinates(self.history, source) if self.history else source
        self.initial = []
        self.start = None
        self.scale = None

    def push(self, value):
        value = np.asarray(value, float)
        if len(self.initial) < 32:
            self.initial.append(value.copy())
            summary = prefix(np.asarray(self.initial))
            center, within = summary
            # Positive scales preserve signs. All scale evidence is already available.
            scale = np.maximum.reduce([
                np.abs(center), within, .05 * self.past[1], np.full(22, 1e-6)])
            # Displacement offsets have no certified physical zero or direction.
            scale[4:6] = np.maximum(within[4:6], self.past[1, 4:6])
            self.start, self.scale = center, scale
        out = np.arcsinh((value - self.start) / self.scale)
        return out


def transform(x, source, history=()):
    engine = RelativeInput(source, history)
    return np.asarray([engine.push(row) for row in x])


def extras(times, raw, relative, grid):
    good = np.isfinite(raw[:, 17:])
    clean = np.where(np.isfinite(relative[:, 17:]), relative[:, 17:], 0.)
    count = np.vstack([np.zeros(5), np.cumsum(good, axis=0)])
    total = np.vstack([np.zeros(5), np.cumsum(clean, axis=0)])
    end = grid + 1
    start = np.searchsorted(times, times[grid] - .032 + 1e-10, side="right")
    previous = np.searchsorted(times, times[grid] - .064 + 1e-10, side="right")
    n = (end - start)[:, None]
    pn = (start - previous)[:, None]
    mean = np.where(count[end] - count[start] == n,
                    (total[end] - total[start]) / np.maximum(n, 1), np.nan)
    prior = np.where((pn > 0) & (count[start] - count[previous] == pn),
                     (total[start] - total[previous]) / np.maximum(pn, 1), np.nan)
    return np.column_stack([relative[grid, 17:], mean, mean - prior,
                            good[grid], (count[end] - count[start]) / np.maximum(n, 1)])


def evolution(times, relative, grid):
    result = []
    for i in grid:
        begin = np.searchsorted(times, times[i] - .032 + 1e-10, side="right")
        old = max(0, begin - 1)
        window = relative[begin:i + 1]
        dt = times[i] - times[old]
        velocity = ((relative[i] - relative[old]) / dt
                    if dt > 0 else np.full(22, np.nan))
        r = relative[i]
        frequency = window[:, 18]
        finite = np.isfinite(frequency)
        persistence = float(np.mean(np.abs(frequency[finite]) < .1)) if finite.any() else np.nan
        low = float(np.mean(frequency[finite] < -.5)) if finite.any() else np.nan
        collapse, rise = max(0., -r[9]), max(0., r[13])
        result.append([velocity[7], velocity[8], persistence, low, collapse, rise,
                       np.sqrt(collapse * rise), velocity[2], velocity[3],
                       velocity[4], velocity[5], np.hypot(r[4], r[5])])
    return np.asarray(result, np.float32)


def batch(times, x, source, history=(), *, aligned=False, extra=False,
          mask_only=False, physical_evolution=False, source_domain=False):
    if aligned:
        relative = transform(x, source, history)
        grid, matrix = wp2.batch(times, relative[:, :17], IDENTITY, align=False)
        old = np.maximum(0, grid - 127)
        good = np.isfinite(x[:, 0])
        count = np.r_[0, np.cumsum(good)]
        valid = (grid >= 127) & (count[grid + 1] - count[old] == 128) & (x[old, 0] != 0)
        matrix[:, -1] = np.nan
        matrix[valid, -1] = (x[old[valid], 0] - x[grid[valid], 0]) / np.abs(x[old[valid], 0])
    else:
        relative = transform(x, source, history) if extra or physical_evolution else x
        grid, matrix = wp2.batch(times, x[:, :17], source[:, :17],
                                 [p[:, :17] for p in history], align=not source_domain)
    if extra:
        additional = extras(times, x, relative, grid)
        if mask_only:
            additional[:, :15] = np.nan
        matrix = np.column_stack([matrix, additional])
    if physical_evolution:
        matrix = np.column_stack([matrix, evolution(times, relative, grid)])
    return grid, matrix.astype(np.float32)


class OnlineFeatures:
    """Bounded stream, identical arithmetic to batch WP2 moments and trailing additions."""

    def __init__(self, source, history=(), *, aligned=False, extra=False,
                 mask_only=False, physical_evolution=False):
        self.options = {"aligned": aligned, "extra": extra, "mask_only": mask_only,
                        "physical_evolution": physical_evolution}
        self.relative = RelativeInput(source, history) if aligned or extra or physical_evolution else None
        self.core = wp2.OnlineFeatures(
            IDENTITY if aligned else source[:, :17],
            () if aligned else [p[:, :17] for p in history], align=not aligned)
        self.times, self.raw, self.transformed = (deque(maxlen=512) for _ in range(3))

    def push(self, time, value):
        value = np.asarray(value, float)
        relative = self.relative.push(value) if self.relative else value
        row = self.core.push(time, relative[:17] if self.options["aligned"] else value[:17])
        self.times.append(time)
        self.raw.append(value.copy())
        self.transformed.append(relative.copy())
        if row is None:
            return None
        times, raw, transformed = map(np.asarray, (self.times, self.raw, self.transformed))
        grid = np.array([len(times) - 1])
        if self.options["aligned"]:
            row[-1] = np.nan
            if len(raw) >= 128 and np.isfinite(raw[-128:, 0]).all() and raw[-128, 0] != 0:
                row[-1] = (raw[-128, 0] - raw[-1, 0]) / abs(raw[-128, 0])
        if self.options["extra"]:
            additional = extras(times, raw, transformed, grid)[0]
            if self.options["mask_only"]:
                additional[:15] = np.nan
            row = np.r_[row, additional]
        if self.options["physical_evolution"]:
            row = np.r_[row, evolution(times, transformed, grid)[0]]
        return row.astype(np.float32)

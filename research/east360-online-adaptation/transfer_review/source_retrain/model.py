"""Causal diagnostic features, shot-balanced supervision and J-TEXT source training."""
import argparse
import json
import warnings
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import joblib
import numpy as np
from scipy.signal import lfilter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
# The shared HDF5 reader has no framework dependency. The legacy package initializer imports PyTorch.
_reader = spec_from_file_location("source_retrain_hdf5", ROOT.parents[3] / "zero_cold_start/data.py")
data = module_from_spec(_reader)
_reader.loader.exec_module(data)

CHANNELS = ("ip", "v_loop", "Mir_avg_amp", "n=1 amplitude", "sxr_mean", "xuv_ratio", "xuv_var")
COLS = [data.RAW23.index(c) for c in CHANNELS]
START_SAMPLES = 32
STRIDE = 5


def read(device, sid, columns=COLS):
    sig = data.read_signals(device, sid)
    x = sig["values"][:, columns].astype(float)
    x[~sig["available"][:, columns]] = np.nan
    return sig["times"], x


def quantiles(x, q, axis=0):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        return np.nanquantile(x, q, axis=axis)


def prefix(x):
    lo, center, hi = quantiles(x[:START_SAMPLES], [.25, .5, .75])
    return np.stack([center, hi - lo])


def coordinates(prefixes, fallback=None):
    summaries = np.asarray(prefixes)
    lo, loc, hi = quantiles(summaries[:, 0], [.25, .5, .75])
    within = quantiles(summaries[:, 1], .75)
    scale = np.maximum.reduce([hi - lo, within, .02 * np.abs(loc), np.full_like(loc, 1e-6)])
    change = np.maximum(within, .01 * scale)
    stats = np.stack([loc, scale, change])
    if fallback is not None:
        unsupported = ~np.isfinite(stats).all(axis=0) | ((hi == lo) & (within == 0) & (loc == 0))
        stats[:, unsupported] = fallback[:, unsupported]
    if not np.isfinite(stats).all():
        raise ValueError("source training prefixes lack a diagnostic")
    return stats


def windows(x):
    """Seven-channel moments on trailing sample windows. Invalid windows remain missing."""
    good = np.isfinite(x)
    clean = np.where(good, x, 0.)
    count, total, squares = [np.vstack([np.zeros(x.shape[1]), np.cumsum(a, axis=0)])
                             for a in (good, clean, clean**2)]
    grid = np.arange(0, len(x), STRIDE)

    def mean(width, offset=0, squared=False):
        end = np.maximum(grid + 1 - offset, 0)
        start = np.maximum(end - width, 0)
        n = (end - start)[:, None]
        sums = squares if squared else total
        return np.where((n > 0) & (count[end] - count[start] == n),
                        (sums[end] - sums[start]) / np.maximum(n, 1), np.nan)

    level = mean(8)
    short = level - mean(8, 8)
    long = mean(16) - mean(48, 16)
    noise = np.sqrt(np.maximum(0., mean(32, squared=True) - mean(32)**2))
    old = np.maximum(0, grid - 127)
    ip0 = x[old, 0]
    ok = (grid >= 127) & (ip0 != 0.) & (count[grid + 1, 0] - count[old, 0] == 128)
    ip_drop = np.full(len(grid), np.nan)
    np.divide(ip0 - x[grid, 0], np.abs(ip0), out=ip_drop, where=ok)
    return grid, (level, short, long, noise, ip_drop[:, None])


def features(parts, coords):
    level, short, long, noise, ip = parts
    center, scale, change = coords
    return np.column_stack([(level - center) / scale, short / change, long / change,
                            noise / change, ip]).astype(np.float32)


def aligned_features(grid, parts, before, after):
    boundary = np.searchsorted(grid, START_SAMPLES - 1)
    return np.concatenate([features([x[:boundary] for x in parts], before),
                           features([x[boundary:] for x in parts], after)])


def preserve_units(stats, source):
    corrected = stats.copy()
    ip = CHANNELS.index("ip")
    corrected[:, ip] = source[:, ip]
    for name in ("Mir_avg_amp", "n=1 amplitude"):
        c = CHANNELS.index(name)
        gain = source[1, c] / stats[1, c]
        corrected[:, c] = source[:, c] / gain
    return corrected


def relative(z, times, source_background):
    """Initial reference uses earlier samples; every later reference update uses the preceding score."""
    i = int(np.searchsorted(times - times[0], .032))
    corrected = z.copy()
    if i == len(z):
        return corrected
    dev = np.clip(z - source_background, -2., 2.)
    base = float(np.median(dev[:i]))
    corrected[i] -= .5 * base
    if i + 1 < len(z):
        decay = np.exp(-(times[i + 1] - times[i]) / .2)
        track, _ = lfilter([1 - decay], [1., -decay], dev[i:-1], zi=[decay * base])
        corrected[i + 1:] -= .5 * track
    return corrected


def sustained(z):
    return np.r_[-1e4, np.minimum(z[:-1], z[1:])]


def cutoff(source_peaks, normal_peaks=(), alpha=.15, *, normal_weights=None):
    values = np.r_[source_peaks, np.array(normal_peaks, dtype=float)]
    if normal_weights is None:
        normal_weights = np.ones(len(normal_peaks))
    weights = np.r_[np.full(len(source_peaks), 16. / len(source_peaks)), normal_weights]
    order = np.argsort(values, kind="stable")
    idx = np.searchsorted(np.cumsum(weights[order]), weights.sum() * (1. - alpha) - 1e-10)
    return float(np.nextafter(values[order[idx]], np.inf))


def first_time(t, score, line):
    hits = np.flatnonzero(score >= line)
    return float(t[hits[0]]) if len(hits) else None


def classify(first, down, deadline):
    if down is None:
        return ("FP" if first is not None else "TN"), None
    if first is None or first > down + 1e-9:
        return "MISS", None
    lead = round(1000. * (down - first), 6)
    return ("TP_timely" if lead > deadline else "TARDY"), lead


def unit_waveforms(x):
    bounded = np.where(np.isfinite(x), np.tanh(x), 0.)
    phi = np.column_stack([np.ones(len(x)), bounded])
    return phi / np.linalg.norm(phi, axis=1, keepdims=True)


def correct_after_shot(weights, phi, t, score, line, kind, down, *, max_norm=1.):
    """Change the next shot's weights using the issued scores and the revealed outcome."""
    row, direction, step = None, "hold", 0.
    updated = weights
    if kind == "FP":
        row = int(np.flatnonzero(score >= line)[0])
        direction = "lower"
        step = min(.25, max(0., score[row] - line + .1))
    elif kind in ("MISS", "TARDY"):
        lead = np.round((down - t) * 1000, 6)
        eligible = (lead > 30.) & (lead <= 125.)
        pairs = np.flatnonzero(eligible[:-1] & eligible[1:]) + 1
        if len(pairs):
            row = int(pairs[np.argmax(score[pairs])])
            direction = "raise"
            step = min(.25, max(0., line - score[row] + .1))
        else:
            direction = "no_pair"
    if row is not None:
        assert row >= 1
        delta = step * (phi[row - 1] + phi[row]) / 2.
        updated = weights - delta if direction == "lower" else weights + delta
        updated = updated / max(1., np.linalg.norm(updated) / max_norm)
    return updated, {"direction": direction, "endpoint": row, "step": float(step),
                     "score_at_pair": None if row is None else float(score[row]),
                     "delta_norm": float(np.linalg.norm(updated - weights)),
                     "norm": float(np.linalg.norm(updated)), "w_out_sha256": sha256(updated.tobytes()).hexdigest()}


def sample_indices(mask, limit=12):
    ix = np.flatnonzero(mask)
    return ix[np.linspace(0, len(ix) - 1, min(len(ix), limit), dtype=int)]


def examples(x, t, down, horizon, deadline, kind=None, score=None, first=None):
    lead = np.round(1000. * (down - t), 6) if down is not None else np.full(len(t), np.inf)
    neg = sample_indices(lead > horizon)
    if len(neg) and score is not None:
        hardest = int(np.argmax(np.where(lead > horizon, score, -np.inf)))
        extra = [hardest]
        if kind == "FP":
            crossing = int(np.searchsorted(t, first))
            extra.extend([max(0, crossing - 1), crossing])
        neg = np.unique(np.r_[neg, extra])
    early = sample_indices((lead > deadline) & (lead <= horizon))
    late = sample_indices((lead > 0) & (lead <= deadline))
    weight_early = .75 if len(late) else 1.
    weight_late = .25 if len(early) else 1.
    positive_weight = 2. if kind in ("MISS", "TARDY") else 1.
    indices = np.r_[neg, early, late]
    labels = np.r_[np.zeros(len(neg)), np.ones(len(early) + len(late))]
    weights = np.r_[np.full(len(neg), (2. if kind == "FP" else 1.) / max(1, len(neg))),
                    np.full(len(early), positive_weight * weight_early / max(1, len(early))),
                    np.full(len(late), positive_weight * weight_late / max(1, len(late)))]
    return x[indices], labels, weights


def fit(samples, source=False):
    x, y, w = (np.concatenate(items) for items in zip(*samples, strict=True))
    for label in (0, 1):
        pick = y == label
        w[pick] *= .5 * len(y) / w[pick].sum()
    tree = HistGradientBoostingClassifier(max_iter=96 if source else 32, max_leaf_nodes=15 if source else 7,
                                         min_samples_leaf=20, l2_regularization=1., max_bins=63,
                                         learning_rate=.1, early_stopping=False, random_state=133)
    return tree.fit(x, y, sample_weight=w)


def source_scores(device, ids, tree, coords):
    result = []
    for sid in ids:
        t, x = read(device, sid)
        grid, parts = windows(x)
        z = tree.decision_function(features(parts, coords))
        _, down = data.read_outcome(device, sid)
        result.append((sid, t[grid], z, down))
    return result


def source_calibration(val):
    quiet = [(t, z) for _, t, z, down in val if down is None]
    background = float(np.median([np.median(z[t - t[0] < .032]) for t, z in quiet]))
    peaks = {"absolute": [], "relative": []}
    for t, z in quiet:
        peaks["absolute"].append(float(sustained(z).max()))
        peaks["relative"].append(float(sustained(relative(z, t, background)).max()))
    return background, peaks


def source_test(rows, thresholds):
    out = {}
    for deadline in (10., 30.):
        truth, peaks, totals = [], [], {tag: {} for tag in thresholds}
        for _, t, z, down in rows:
            s = sustained(z)
            valid = np.round((down - t) * 1000, 6) > deadline if down is not None else np.ones(len(t), bool)
            peaks.append(float(s[valid].max(initial=-1e4)))
            truth.append(down is not None)
            for tag, line in thresholds.items():
                kind, _ = classify(first_time(t, s, line), down, deadline)
                totals[tag][kind] = totals[tag].get(kind, 0) + 1
        out[str(int(deadline))] = {"auc_timely_peak": roc_auc_score(truth, peaks), "counts": totals}
    return out


def train(output):
    splits = data.load_jtext_splits()
    adv = data.read_advanced_time("J-TEXT")
    train_shots = []
    for sid in splits["train"]:
        t, x = read("J-TEXT", sid)
        _, down = data.read_outcome("J-TEXT", sid)
        train_shots.append((sid, t, x, down))
    coords = coordinates([prefix(x) for _, _, x, _ in train_shots])
    samples = []
    for sid, t, x, down in train_shots:
        grid, parts = windows(x)
        samples.append(examples(features(parts, coords), t[grid], down, max(25., adv.get(sid, 25.)), 10.))
    tree = fit(samples, source=True)
    val = source_scores("J-TEXT", splits["val"], tree, coords)
    background, peaks = source_calibration(val)
    lines = {str(p): cutoff(peaks["absolute"], alpha=p / 100) for p in (5, 15)}
    bundle = {"tree": tree, "coordinates": coords, "background": background, "peaks": peaks, "channels": CHANNELS}
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "jtext_histogram.joblib"
    if model_path.exists():
        raise FileExistsError(model_path)
    joblib.dump(bundle, model_path)
    test = source_scores("J-TEXT", splits["test"], tree, coords)
    result = {"splits": {k: len(v) for k, v in splits.items()}, "training_endpoints": sum(len(e[1]) for e in samples),
              "source_disruptive_train": sum(d is not None for *_, d in train_shots),
              "source_coordinates": coords.tolist(), "channels": CHANNELS, "lines": lines,
              "val": source_test(val, lines), "test": source_test(test, lines)}
    (output / "source.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["test"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    with threadpool_limits(limits=2):
        train(parser.parse_args().output)

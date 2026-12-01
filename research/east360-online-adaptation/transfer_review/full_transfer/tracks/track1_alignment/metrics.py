"""Recompute strict timely shot metrics and paired continuous-block uncertainty."""
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score

from features_align import is_timely


def classify(first, down):
    if down is None:
        return "FP" if first is not None else "TN"
    if first is None or first > down:
        return "Miss"
    if not is_timely(first, down):
        return "Late"
    return "Near" if (down - first) * 1000 <= 3000 else "Early"


def ranking(rows, margin=False):
    y = np.array([r["down"] is not None for r in rows])
    z = np.array([r["eligible"] - (r["line"] if margin else 0.) for r in rows])
    d, n = int(y.sum()), int((~y).sum())
    out = {"D": d, "N": n, "timely_auroc": float(roc_auc_score(y, z)) if d and n else None,
           "upper_at_fpr": {}}
    for pct in (5, 8):
        if not n:
            continue
        normals = np.sort(z[~y])[::-1]
        budget = pct * n // 100
        line = float(np.nextafter(normals[budget], np.inf))
        tp, fp = int(np.sum(z[y] >= line)), int(np.sum(z[~y] >= line))
        out["upper_at_fpr"][str(pct)] = {
            "timely": tp, "D": d, "FP": fp, "N": n,
            "tpr": tp / d if d else None, "fpr": fp / n,
            "tpr_wilson95": wilson(tp, d), "fpr_wilson95": wilson(fp, n),
            "threshold": line, "fp_budget": budget}
    return out


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0., float(center - radius)), min(1., float(center + radius))]


def describe(rows):
    counts = Counter(classify(r["first"], r["down"]) for r in rows)
    tp = counts["Near"] + counts["Early"]
    d = tp + counts["Late"] + counts["Miss"]
    fp, tn = counts["FP"], counts["TN"]
    n, total = fp + tn, len(rows)
    leads = [(r["down"] - r["first"]) * 1000 for r in rows
             if r["down"] is not None and r["first"] is not None and r["first"] <= r["down"]]
    return {
        "total": total, "D": d, "N": n, "Timely_D": tp, "FP": fp, "TN": tn,
        "Near": counts["Near"], "Early": counts["Early"], "Late": counts["Late"],
        "Miss": counts["Miss"], "timely_tpr": tp / d if d else None,
        "fpr": fp / n if n else None, "tpr_wilson95": wilson(tp, d),
        "fpr_wilson95": wilson(fp, n),
        "accuracy": (tp + counts["Late"] + tn) / total if total else None,
        "timely_accuracy": (tp + tn) / total if total else None,
        "first_lead_ms_p10_p50_p90": np.quantile(leads, [.1, .5, .9]).tolist() if leads else None,
        "ranking_raw": ranking(rows), "uniform_margin_offset_diagnostic": ranking(rows, True)}


def block_ci(rows, reference, repetitions=500, block=21):
    """Paired moving contiguous-shot blocks; seeded descriptive bootstrap."""
    rng = np.random.default_rng(137)
    index = {r["shot"]: r for r in reference}
    delta = []
    for r in rows:
        base = index[r["shot"]]
        target_timely = classify(r["first"], r["down"]) in ("Near", "Early")
        base_timely = classify(base["first"], base["down"]) in ("Near", "Early")
        target_fp, base_fp = r["down"] is None and r["first"] is not None, (
            base["down"] is None and base["first"] is not None)
        delta.append([int(target_timely) - int(base_timely), int(target_fp) - int(base_fp),
                      int(r["down"] is not None), int(r["down"] is None)])
    delta = np.asarray(delta)
    if not len(delta):
        return {}
    ranks = np.asarray([r["rank"] for r in rows])
    span = int(ranks.max() - ranks.min() + 1)
    values = []
    for _ in range(repetitions):
        starts = rng.integers(int(ranks.min()), max(int(ranks.min()) + 1, int(ranks.max()) - block + 2),
                             size=int(np.ceil(span / block)))
        ix = np.concatenate([np.flatnonzero((ranks >= s) & (ranks < s + block)) for s in starts])
        sums = delta[ix].sum(axis=0)
        values.append([sums[0] / max(1, sums[2]), sums[1] / max(1, sums[3])])
    gains = {"new_timely": 0, "lost_timely": 0, "new_FP": 0, "removed_FP": 0}
    for a, b, _, _ in delta:
        gains["new_timely"] += int(a > 0)
        gains["lost_timely"] += int(a < 0)
        gains["new_FP"] += int(b > 0)
        gains["removed_FP"] += int(b < 0)
    gains.update({"timely_tpr_difference_ci95": np.quantile(np.asarray(values)[:, 0], [.025, .975]).tolist(),
                  "fpr_difference_ci95": np.quantile(np.asarray(values)[:, 1], [.025, .975]).tolist(),
                  "bootstrap_repetitions": repetitions, "contiguous_block_shots": block,
                  "bootstrap_block_definition": "21 original consecutive ranks, then apply subgroup membership",
                  "comparison": "original WP2 issued fixed-source threshold; calibration differs"})
    return gains


def stratified_auc(rows, reference, exposure_cuts):
    """Only D/N pairs in the same chronological block and exposure stratum."""
    index = {r["shot"]: r for r in reference}
    by_stratum = {}
    for r in rows:
        stratum = ((r["rank"] - 1) // 105, int(np.searchsorted(exposure_cuts, r["exposure_ms"])))
        by_stratum.setdefault(stratum, []).append(r)
    target_win = baseline_win = pairs = 0.
    cells = []
    for key, group in sorted(by_stratum.items()):
        disrupt = [r for r in group if r["down"] is not None]
        normal = [r for r in group if r["down"] is None]
        count = len(disrupt) * len(normal)
        a = b = 0.
        for d in disrupt:
            for n in normal:
                da = d["eligible"] - n["eligible"]
                db = index[d["shot"]]["eligible"] - index[n["shot"]]["eligible"]
                a += (da > 0) + .5 * (da == 0)
                b += (db > 0) + .5 * (db == 0)
        target_win += a
        baseline_win += b
        pairs += count
        cells.append({"order_block": key[0], "exposure_stratum": key[1], "D": len(disrupt),
                      "N": len(normal), "pairs": count,
                      "track1_auc": a / count if count else None,
                      "wp2_auc": b / count if count else None})
    return {"track1_auc": target_win / pairs if pairs else None,
            "wp2_auc": baseline_win / pairs if pairs else None, "matched_pairs": int(pairs),
            "exposure_cuts_ms_locked_first210": exposure_cuts, "cells": cells,
            "definition": "eligible issued time exposure; posthoc stratification only"}

"""Exact online metrics and shot-paired changes, never selection by oracle threshold."""
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score

from threshold import timely


def classify(row):
    first, down = row["first"], row["down"]
    if down is None:
        return "FP" if first is not None else "TN"
    if first is None or first > down:
        return "Miss"
    return "Timely" if timely(first, down) else "Late"


def wilson(k, n):
    if n == 0:
        return None
    z = 1.959963984540054
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(max(0, center - radius)), float(min(1, center + radius))]


def paired(rows, baseline):
    index = {r["shot"]: r for r in baseline}
    out = {"new_timely": [], "lost_timely": [], "new_FP": [], "removed_FP": []}
    for r in rows:
        a, b = classify(r), classify(index[r["shot"]])
        for name, changed in (
            ("new_timely", a == "Timely" and b != "Timely"),
            ("lost_timely", a != "Timely" and b == "Timely"),
            ("new_FP", a == "FP" and b != "FP"),
            ("removed_FP", a != "FP" and b == "FP"),
        ):
            if changed:
                out[name].append(r["shot"])
    return {name: {"count": len(ids), "shots": ids} for name, ids in out.items()}


def summary(rows):
    counts = Counter(classify(r) for r in rows)
    d = sum(r["down"] is not None for r in rows)
    n, total = len(rows) - d, len(rows)
    tp, fp, tn = counts["Timely"], counts["FP"], counts["TN"]
    truth = [int(r["down"] is not None) for r in rows]
    raw = [r["eligible"] for r in rows]
    margins = [r["eligible"] - r["line"] for r in rows]
    return {"Total": total, "D": d, "N": n, "Timely": tp, "FP": fp, "TN": tn,
            "Late": counts["Late"], "Miss": counts["Miss"],
            "Timely_D": f"{tp}/{d}", "FP_N": f"{fp}/{n}",
            "tpr_wilson95": wilson(tp, d), "fpr_wilson95": wilson(fp, n),
            "accuracy": (tp + counts["Late"] + tn) / total if total else None,
            "timely_accuracy": (tp + tn) / total if total else None,
            "timely_auroc": float(roc_auc_score(truth, raw)) if d and n else None,
            "timely_margin_auroc": (float(roc_auc_score(truth, margins))
                                    if d and n and np.isfinite(margins).all() else None),
            "normal_peak_p92": float(np.quantile(
                [r["peak"] for r in rows if r["down"] is None], .92)) if n else None,
            "threshold_median": float(np.median([r["line"] for r in rows])) if rows else None}

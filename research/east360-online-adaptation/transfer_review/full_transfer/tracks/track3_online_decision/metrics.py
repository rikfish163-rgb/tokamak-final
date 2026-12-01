"""Recomputable shot-level raw ranking, causal decisions and paired uncertainty."""
import math
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score

from decision import classify


def quantiles(values):
    return np.quantile(values, [0.1, 0.5, 0.9]).tolist() if len(values) else None


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p, denom = k / n, 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0, center - radius), min(1, center + radius)]


def ranking(rows, key="eligible"):
    y = np.array([r["down"] is not None for r in rows])
    z = np.array([r[key] for r in rows])
    d, n = int(y.sum()), int((~y).sum())
    if not d or not n:
        return {"D": d, "N": n, "timely_auroc": None, "upper_at_fpr": {}}
    limits = {}
    for pct in (5, 8):
        budget = pct * n // 100
        line = float(np.nextafter(np.sort(z[~y])[::-1][budget], np.inf))
        tp, fp = int(np.sum(z[y] >= line)), int(np.sum(z[~y] >= line))
        limits[str(pct)] = {
            "timely": tp, "D": d, "FP": fp, "N": n, "tpr": tp / d,
            "fpr": fp / n, "tpr_wilson95": wilson(tp, d),
            "fpr_wilson95": wilson(fp, n), "threshold": line,
        }
    return {
        "D": d, "N": n, "timely_auroc": float(roc_auc_score(y, z)),
        "upper_at_fpr": limits,
    }


def online(rows, alpha):
    counts, leads = Counter(), []
    for r in rows:
        kind, lead = classify(r["first"][str(alpha)], r["down"])
        counts[kind] += 1
        if lead is not None:
            leads.append(lead)
    timely = counts["Near"] + counts["Early"]
    d = timely + counts["Late"] + counts["Miss"]
    n = counts["FP"] + counts["TN"]
    return {
        "total": d + n, "D": d, "N": n, "timely": timely, "Near": counts["Near"],
        "Early": counts["Early"], "Late": counts["Late"], "Miss": counts["Miss"],
        "FP": counts["FP"], "TN": counts["TN"],
        "timely_tpr": timely / d if d else None, "tpr_wilson95": wilson(timely, d),
        "fpr": counts["FP"] / n if n else None, "fpr_wilson95": wilson(counts["FP"], n),
        "accuracy": (timely + counts["Late"] + counts["TN"]) / (d + n) if d + n else None,
        "timely_accuracy": (timely + counts["TN"]) / (d + n) if d + n else None,
        "first_lead_ms_p10_p50_p90": quantiles(leads),
        "timely_lead_ms_p10_p50_p90": quantiles([
            classify(r["first"][str(alpha)], r["down"])[1] for r in rows
            if classify(r["first"][str(alpha)], r["down"])[0] in ("Near", "Early")
        ]),
    }


def summary(rows):
    return {
        "ranking_raw": ranking(rows),
        "margin_uniform_offset_diagnostic": {
            str(a): ranking([
                dict(r, margin=r["margin"][str(a)]) for r in rows
                if r["margin"][str(a)] is not None
            ], "margin") for a in (0.08, 0.05)
        },
        "online": {str(a): online(rows, a) for a in (0.08, 0.05)},
        "empty_timely_window": sum(r.get("empty_timely", False) for r in rows),
        "blocked_threshold_shots": {
            str(a): sum(r["margin"][str(a)] is None for r in rows) for a in (0.08, 0.05)
        },
    }


def paired(rows, baseline, alpha, seed=137, replicates=2000):
    pairs = []
    flips = {"new_timely": [], "lost_timely": [], "new_FP": [], "removed_FP": []}
    for r in rows:
        b = baseline[r["shot"]]
        rk, _ = classify(r["first"][str(alpha)], r["down"])
        bk, _ = classify(b["first"], b["down"])
        rt, bt = rk in ("Near", "Early"), bk in ("Near", "Early")
        rf, bf = rk == "FP", bk == "FP"
        for key, condition in (
            ("new_timely", rt and not bt), ("lost_timely", bt and not rt),
            ("new_FP", rf and not bf), ("removed_FP", bf and not rf),
        ):
            if condition:
                flips[key].append(r["shot"])
        pairs.append([int(rt) - int(bt), int(rf) - int(bf), int(r["down"] is not None)])
    values = np.array(pairs)
    if not len(values):
        return None
    # Contiguous rank blocks preserve within-block dependence; unequal last block retained.
    blocks = [values[i:i + 16] for i in range(0, len(values), 16)]
    totals = np.array([np.r_[v[:, :2].sum(axis=0), v[:, 2].sum(), len(v) - v[:, 2].sum()] for v in blocks])
    rng = np.random.default_rng(seed)
    counts = totals[rng.integers(0, len(blocks), (replicates, len(blocks)))].sum(axis=1)
    deltas = np.divide(
        counts[:, :2], counts[:, 2:], out=np.full((replicates, 2), np.nan),
        where=counts[:, 2:] > 0,
    )
    return {
        "counts": {k: len(v) for k, v in flips.items()}, "shot_ids": flips,
        "timely_tpr_delta": float(values[:, 0].sum() / values[:, 2].sum()) if values[:, 2].sum() else None,
        "fpr_delta": float(values[:, 1].sum() / (len(values) - values[:, 2].sum())) if len(values) > values[:, 2].sum() else None,
        "contiguous_block_bootstrap95": np.nanquantile(deltas, [0.025, 0.975], axis=0).T.tolist()
        if np.isfinite(deltas).any() else None,
        "block_shots": 16, "replicates": replicates, "seed": seed,
        "baseline": "WP2 fusion fixed source8 line; same baseline for target5 and target8",
    }


def stratified(rows, baseline, old):
    strata = {}
    for r in rows:
        duration = r["exposure_s"]
        key = f"B{(r['rank'] - 1) // 105 + 1}:" + (
            "<1s" if duration < 1 else "1..4s" if duration <= 4 else ">4s"
        )
        strata.setdefault(key, []).append(r)
    outputs = {}
    weighted, denom = np.zeros(3), 0
    for key, subset in strata.items():
        a = ranking(subset)
        b = ranking([baseline[r["shot"]] for r in subset])
        c = ranking([old[r["shot"]] for r in subset])
        weight = a["D"] * a["N"]
        outputs[key] = {
            "D": a["D"], "N": a["N"], "pair_weight": weight,
            "candidate": a["timely_auroc"], "WP2": b["timely_auroc"], "old7": c["timely_auroc"],
        }
        if weight:
            weighted += weight * np.array([a["timely_auroc"], b["timely_auroc"], c["timely_auroc"]])
            denom += weight
    return {
        "strata": outputs, "weighted_AUROC_candidate_WP2_old7": (weighted / denom).tolist() if denom else None,
        "weighting": "D*N within each order-block x scored exposure stratum; cross-stratum pairs excluded",
    }

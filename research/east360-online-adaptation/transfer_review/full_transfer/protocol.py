"""Lock memberships and regrade sealed reference alarms against original HDF5."""
import argparse
import functools
import gzip
import json
import math
import operator
from collections import Counter
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

if __package__:
    from .shared import BASELINE, ROOT, data, reference
else:
    from shared import BASELINE, ROOT, data, reference


def membership_hash(ids):
    return sha256(",".join(map(str, sorted(ids))).encode()).hexdigest()


def cohorts():
    lists = data.ROOT / "code/shot_list/TEST"
    if not lists.exists():
        lists = data.ROOT / "shot_list/TEST"
    nominal = {
        label: list(map(int, json.loads((lists / f"{name}_EAST_Test.json").read_text())))
        for label, name in (("D", "Disruption"), ("N", "Non-disruption"))
    }
    test = set(nominal["D"]) | set(nominal["N"])
    all_ids = sorted(int(p.stem) for p in (data.ROOT / "data/EAST/unified_hdf5").rglob("*.hdf5"))
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("duplicate EAST HDF5 shot IDs")
    dev = set(data._east360())
    tv_dir = data.ROOT / "shot_list/EAST"
    tv = set()
    for name in ("Disruption", "Non-disruption"):
        tv.update(map(int, json.loads((tv_dir / f"{name}_EAST_TV.json").read_text())))
    tv_clean = sorted(tv - test)
    dev_cohort = tv_clean[::4]
    assert len(tv_clean) == 1683 and len(dev_cohort) == 421
    assert not set(dev_cohort) & test
    assert set(dev_cohort) <= set(all_ids) - dev
    result = {"test723": sorted(test), "extension2593": sorted(set(all_ids) - dev),
                  "all2953": all_ids, "dev360": sorted(dev), "dev_only": sorted(dev - test),
                  "dev_cohort": dev_cohort, "extension_remaining": sorted(set(all_ids) - dev - set(dev_cohort))}
    expected = {"test723": 723, "extension2593": 2593, "all2953": 2953, "dev360": 360}
    for name, n in expected.items():
        if len(result[name]) != n:
            raise ValueError(f"{name}: expected {n}, got {len(result[name])}")
    return result, nominal


def wilson(fp, n):
    if not n:
        return None
    z = 1.959963984540054
    p = fp / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0., center - radius), min(1., center + radius)]


def ranking(truth, peaks, percentages=(5, 8, 10)):
    """Exact empirical upper envelope; ties cannot be split, FP <= floor(alpha*N)."""
    y, z = np.asarray(truth, bool), np.asarray(peaks, float)
    d, n = int(y.sum()), int((~y).sum())
    if not np.isfinite(z).all():
        raise ValueError("nonfinite ranking scores")
    if not d or not n:
        return {"D": d, "N": n, "timely_auroc": None, "upper_at_fpr": {},
                    "status": "undefined", "reason": "ranking requires both D and N shots"}
    normal = np.sort(z[~y])[::-1]
    limits = {}
    for pct in percentages:
        budget = pct * n // 100
        line = float(np.nextafter(normal[budget], np.inf)) if budget < n else -1e20
        tp, fp = int(np.sum(z[y] >= line)), int(np.sum(z[~y] >= line))
        limits[str(pct)] = {"timely": tp, "D": d, "FP": fp, "N": n, "tpr": tp / d,
                               "fpr": fp / n, "fpr_wilson95": wilson(fp, n),
                               "threshold": line, "fp_budget": budget}
    return {"D": d, "N": n, "timely_auroc": float(roc_auc_score(y, z)), "upper_at_fpr": limits}


def describe(rows):
    counts = Counter()
    truth, peaks, margins = [], [], []
    for r in rows:
        kind, lead = reference.classify(r["first"], r["down"], 30.)
        counts[kind] += 1
        if kind == "TP_timely":
            counts["near" if lead <= 3000. else "early"] += 1
        truth.append(r["down"] is not None)
        peaks.append(r["eligible"])
        margins.append(r["eligible"] - r["line"])
    tp, late, miss, fp, tn = [counts[k] for k in ("TP_timely", "TARDY", "MISS", "FP", "TN")]
    d, n = tp + late + miss, fp + tn
    conventional_tp = tp + late
    return {"D": d, "N": n, "total": d + n, "timely": tp, "near": counts["near"], "early": counts["early"],
                "late": late, "miss": miss, "FP": fp, "TN": tn, "timely_tpr": tp / d if d else None,
                "fpr": fp / n if n else None,
                "fpr_wilson95": wilson(fp, n),
                "accuracy": (conventional_tp + tn) / (d + n) if d + n else None,
                "timely_accuracy": (tp + tn) / (d + n) if d + n else None,
                "balanced_accuracy": (conventional_tp / d + tn / n) / 2 if d and n else None,
                "timely_balanced_accuracy": (tp / d + tn / n) / 2 if d and n else None,
                "f1": 2 * conventional_tp / (2 * conventional_tp + fp + miss)
                if 2 * conventional_tp + fp + miss else None,
                "timely_f1": 2 * tp / (2 * tp + fp + late + miss)
                if 2 * tp + fp + late + miss else None,
                "ranking_raw": ranking(truth, peaks),
                "posthoc_uniform_margin_offset": ranking(truth, margins)}


def read_ledger(stem, outcomes):
    records = []
    with gzip.open(BASELINE / f"{stem}_issued.jsonl.gz", "rt") as issued, gzip.open(
            BASELINE / f"{stem}_scored.jsonl.gz", "rt") as scored:
        for raw, score_line in zip(issued, scored, strict=True):
            a, b = json.loads(raw), json.loads(score_line)
            if a["shot"] != b["shot"] or a["rank"] != b["rank"]:
                raise ValueError("issued/scored ledger misalignment")
            if sha256(raw.rstrip("\n").encode()).hexdigest() != b["pre_reveal_sha256"]:
                raise ValueError("sealed receipt hash mismatch")
            sid = a["shot"]
            down = outcomes[sid]["down"]
            if down != b["down"]:
                raise ValueError(f"ledger outcome differs from HDF5: {sid}")
            if any(v["fit_to_rank"] >= a["rank"] for v in a["arms"].values()):
                raise ValueError("same-shot/future target model in reference ledger")
            arm = a["arms"]["per_shot"]
            records.append({"shot": sid, "down": down, "first": arm["first"], "line": arm["line"],
                                "eligible": b["arms"]["per_shot"]["eligible"]})
    if len({r["shot"] for r in records}) != len(records):
        raise ValueError("duplicate sealed shot")
    return records


def negative_controls(ids):
    """Audit-only, blocked out-of-fold acquisition probes on approved dev421."""
    if not ids:
        return {"cohort": "dev_only", "n": 0, "status": "blocked", "probes": {}, "rows": [],
                    "reason": "dev360 is entirely contained in test723; dev_only is empty",
                    "prohibited_inputs": ["absolute timestamp", "record duration", "sampling rate",
                                       "shot ID", "whole-shot availability"]}
    values, labels, rows = [], [], []
    for sid in ids:
        s = data.read_signals("EAST", sid)
        d, _ = data.read_outcome("EAST", sid)
        v = [s["start"], s["rate"], float(s["times"][-1] - s["times"][0]),
             float(1. - s["available"].mean())]
        values.append(v)
        labels.append(d)
        rows.append({"shot": sid, "start": v[0], "rate": v[1], "duration": v[2], "missing_fraction": v[3]})
    x, y = np.asarray(values), np.asarray(labels)
    # Contiguous held-out blocks; these diagnostic models never enter a predictor.
    folds = np.array_split(np.arange(len(ids)), 5)
    probes = {}
    for cols, name in [([i], n) for i, n in enumerate(
            ("start", "rate", "duration", "missing_fraction"))] + [(list(range(4)), "joint")]:
        score = np.empty(len(ids))
        for hold in folds:
            fit = np.setdiff1d(np.arange(len(ids)), hold)
            tree = HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=7,
                                                 min_samples_leaf=15, l2_regularization=2.,
                                                 early_stopping=False, random_state=137)
            tree.fit(x[fit][:, cols], y[fit])
            score[hold] = tree.predict_proba(x[hold][:, cols])[:, 1]
        probes[name] = {"heldout_auc": float(roc_auc_score(y, score)),
                            "D_quantiles": np.quantile(x[y][:, cols], [.1, .5, .9], axis=0).tolist(),
                            "N_quantiles": np.quantile(x[~y][:, cols], [.1, .5, .9], axis=0).tolist()}
    return {"cohort": "dev_cohort", "n": len(ids), "design": "five contiguous held-out blocks, audit only",
                "probes": probes, "rows": rows,
                "prohibited_inputs": ["absolute timestamp", "record duration", "sampling rate",
                                   "shot ID", "whole-shot availability"]}


def run(audit, verify_baseline):
    groups, nominal = cohorts()
    outcomes = {}
    for sid in sorted(set(functools.reduce(operator.iadd, groups.values(), []))):
        try:
            d, down = data.read_outcome("EAST", sid)
            outcomes[sid] = {"D": int(d), "down": down}
        except FileNotFoundError:
            outcomes[sid] = {"D": None, "down": None, "missing_hdf5": True}
    if audit:
        audit_map = json.loads((audit / "meta.json").read_text())
        differences = [sid for sid, v in outcomes.items() if str(sid) not in audit_map
                       or [v["D"], v["down"]] != audit_map[str(sid)][:2]]
        if differences:
            raise ValueError(f"read-only prior audit differs: {differences}")
    memberships = {}
    for name, ids in groups.items():
        d = sum(outcomes[s]["D"] == 1 for s in ids)
        n = sum(outcomes[s]["D"] == 0 for s in ids)
        memberships[name] = {"members": ids, "sha256_sorted_comma_utf8": membership_hash(ids),
                                 "total": len(ids), "D": d, "N": n, "unresolved": len(ids) - d - n,
                                 "shot_range": [min(ids), max(ids)] if ids else None}
    differences = {k: [s for s in ids if outcomes[s]["D"] != (k == "D")]
                   for k, ids in nominal.items()}
    result = {"protocol_version": 1, "deadline_ms": 30, "grid_stride": 5,
                  "membership_hash_encoding": "sorted decimal shot IDs joined by ASCII comma, UTF-8",
                  "ground_truth": "original HDF5 meta/IsDisrupt; DownTime only when IsDisrupt=1",
                  "memberships": memberships,
                  "test_nominal": {"D": len(nominal["D"]), "N": len(nominal["N"]),
                                    "duplicate_within": {k: len(v) - len(set(v)) for k, v in nominal.items()},
                                    "cross_list_overlap": sorted(set(nominal["D"]) & set(nominal["N"])),
                                    "differing_members": differences,
                                    "difference_counts": {k: len(v) for k, v in differences.items()}},
                  "intersections": {name: sorted(set(groups["test723"]) & set(groups[name]))
                                 for name in ("dev360", "extension2593")},
                  "intersection_counts": {name: len(set(groups["test723"]) & set(groups[name]))
                                       for name in ("dev360", "extension2593")},
                  "wp2_label_boundary": "approved dev_cohort=sorted(TV union minus test723)[::4] only",
                  "revision_reason": "dev360 is wholly contained in test723; original dev_only is empty",
                  "dev_cohort_definition": "tv_clean sorted numerical shot IDs, take indices 0,4,8,...",
                  "dev_cohort_intersections": {
                      "test723": len(set(groups["dev_cohort"]) & set(groups["test723"])),
                      "extension2593": len(set(groups["dev_cohort"]) & set(groups["extension2593"]))},
                  "metric_definitions": {
                      "conventional": "Late before DownTime counts as detected for Accuracy/BA/F1",
                      "timely": "Late counts as failure for Timely Accuracy/BA/F1",
                      "peak": "D: issued score strictly before DownTime-30ms; N: whole issued stream",
                      "baseline_precision": "reference ledger uses lead milliseconds rounded to 6 decimals",
                      "offset": "eligible issued score minus that shot's issued threshold; posthoc only"}}
    if verify_baseline:
        if any(v["unresolved"] for v in memberships.values()):
            raise ValueError("cannot verify baseline with unresolved HDF5 labels")
        extension = read_ledger("extension2593_immediate", outcomes)
        full = read_ledger("all2953_immediate", outcomes)
        if sorted(r["shot"] for r in extension) != groups["extension2593"]:
            raise ValueError("reference extension membership differs")
        if sorted(r["shot"] for r in full) != groups["all2953"]:
            raise ValueError("reference full membership differs")
        result["baseline"] = {"extension2593": describe(extension), "all2953": describe(full)}
        for name in ("dev_only", "test723", "dev_cohort"):
            pick = set(groups[name])
            result["baseline"][name] = describe([r for r in full if r["shot"] in pick])
            result["baseline"][name]["history_origin"] = "all2953 slice; not an isolated dev replay"
        ext = result["baseline"]["extension2593"]
        if (ext["D"], ext["N"], ext["timely"], ext["FP"]) != (1018, 1575, 791, 249):
            raise ValueError("reference 791/1018, 249/1575 did not reproduce")
        result["baseline_claim_check"] = {
            str(p): {"recomputed": ext["posthoc_uniform_margin_offset"]["upper_at_fpr"][str(p)]["tpr"],
                         "reported_percent": claim,
                         "matches_two_decimal_percent": round(
                             100 * ext["posthoc_uniform_margin_offset"]["upper_at_fpr"][str(p)]["tpr"], 2) == claim}
            for p, claim in ((8, 63.06), (5, 51.87))
        }
        result["ledger_evidence"] = {
            p.name: sha256(p.read_bytes()).hexdigest()
            for stem in ("extension2593_immediate", "all2953_immediate")
            for p in (BASELINE / f"{stem}_issued.jsonl.gz", BASELINE / f"{stem}_scored.jsonl.gz")
        }
    result["acquisition_negative_control"] = negative_controls(groups["dev_cohort"])
    result["hdf5_outcomes"] = outcomes
    # Also independently confirm the raw stored current unit against the shared reader.
    unit_check = {}
    for device, sid in (("J-TEXT", data.load_jtext_splits()["train"][0]),
                        ("EAST", groups["dev_cohort"][0])):
        with h5py.File(data._path(device, sid), "r") as f:
            raw_ip = np.asarray(f["data/ip"][:], np.float32)
        converted = data.read_signals(device, sid)["ip_A"]
        factor = 1000. if device == "J-TEXT" else 1.
        if not np.array_equal(raw_ip * factor, converted):
            raise ValueError("current reader unit/polarity mismatch")
        unit_check[device] = {"shot": sid, "multiplier_to_A": factor, "polarity": "unchanged",
                                 "raw_median": float(np.median(raw_ip)),
                                 "A_median": float(np.median(converted))}
    result["ip_unit_check"] = unit_check
    (ROOT / "wp1_protocol.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: {n: v[n] for n in ("total", "D", "N", "unresolved")}
                      for k, v in memberships.items()}, indent=2), flush=True)
    if verify_baseline:
        print(json.dumps(result["baseline_claim_check"], indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--verify-baseline", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.audit, args.verify_baseline)

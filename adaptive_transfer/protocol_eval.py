"""Exact Decimal timely evaluation protocol, stratified honesty audits, and sealed ledgers."""
from __future__ import annotations

import gzip
import json
import math
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

SENTINEL_SCORE: float = -10_000.0


def is_timely(
    alarm_time: float | None,
    down_time: float | None,
    deadline_ms: float = 30.0,
) -> bool:
    """Exact Decimal lead-time check: (down_time - alarm_time) > deadline_ms / 1000."""
    if alarm_time is None or down_time is None:
        return False
    if not (np.isfinite(alarm_time) and np.isfinite(down_time)):
        return False
    lead_sec = Decimal(str(float(down_time))) - Decimal(str(float(alarm_time)))
    cutoff_sec = Decimal(str(float(deadline_ms))) / Decimal("1000")
    return bool(lead_sec > cutoff_sec)


def classify_alarm(
    alarm_time: float | None,
    down_time: float | None,
    deadline_ms: float = 30.0,
    near_upper_ms: float = 3000.0,
) -> tuple[str, float | None]:
    """Classify a single shot's first alarm time against authoritative HDF5 outcome.

    Returns (kind, lead_ms) where kind is in {"TN", "FP", "Miss", "Late", "Near", "Early"}.
    Timely operational TP = {"Near", "Early"}.
    """
    if down_time is None:
        return ("FP" if alarm_time is not None else "TN"), None
    if alarm_time is None:
        return "Miss", None
    d_alarm = Decimal(str(float(alarm_time)))
    d_down = Decimal(str(float(down_time)))
    if d_alarm > d_down:
        return "Miss", None
    lead_ms = float((d_down - d_alarm) * Decimal("1000"))
    if is_timely(alarm_time, down_time, deadline_ms=deadline_ms):
        return ("Near" if lead_ms <= near_upper_ms else "Early"), lead_ms
    return "Late", lead_ms


def eligible_mask(
    times: np.ndarray,
    down_time: float | None,
    deadline_ms: float = 30.0,
) -> np.ndarray:
    """Boolean mask of timestamps eligible for timely detection (or full stream if safe)."""
    t = np.asarray(times, dtype=np.float64)
    if down_time is None:
        return np.ones(len(t), dtype=bool)
    cutoff = Decimal(str(float(down_time))) - Decimal(str(float(deadline_ms))) / Decimal("1000")
    nearest = float(cutoff)
    if Decimal(str(nearest)) < cutoff:
        mask = t <= nearest
    else:
        mask = t < nearest
    # Exact tie-break guard around the boundary sample
    near_idx = np.flatnonzero(np.abs(t - nearest) <= 1e-6)
    for i in near_idx:
        mask[i] = is_timely(float(t[i]), down_time, deadline_ms=deadline_ms)
    return mask


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    """95% Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return None
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    radius = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z2 / (4.0 * n * n))) / denom
    return [max(0.0, center - radius), min(1.0, center + radius)]


def compute_ranking_metrics(
    y_true: Sequence[bool] | np.ndarray,
    timely_peaks: Sequence[float] | np.ndarray,
    fpr_targets: Sequence[float] = (0.10, 0.15, 0.18, 0.20),
) -> dict[str, Any]:
    """Compute timely AUROC, AP, and tie-safe empirical TPR@FPR<=alpha upper envelope."""
    y = np.asarray(y_true, dtype=bool)
    z = np.asarray(timely_peaks, dtype=np.float64)
    if len(y) != len(z):
        raise ValueError("y_true and timely_peaks length mismatch")
    if len(z) and not np.isfinite(z).all():
        raise ValueError("non-finite values in timely_peaks")
    d = int(y.sum())
    n = int((~y).sum())
    if d == 0 or n == 0:
        return {
            "D": d,
            "N": n,
            "timely_auroc": None,
            "timely_ap": None,
            "tpr_at_fpr": {},
        }

    auroc = float(roc_auc_score(y, z))
    ap = float(average_precision_score(y, z))
    normal_desc = np.sort(z[~y])[::-1]

    tpr_at_fpr: dict[str, dict[str, Any]] = {}
    for alpha in fpr_targets:
        key = f"{int(round(alpha * 100))}%"
        budget = int(math.floor(alpha * n + 1e-12))
        if budget >= n:
            line = float(-1e20)
        else:
            line = float(np.nextafter(normal_desc[budget], np.inf))
        tp = int(np.sum(z[y] >= line))
        fp = int(np.sum(z[~y] >= line))
        tpr_at_fpr[key] = {
            "alpha": float(alpha),
            "tp": tp,
            "D": d,
            "fp": fp,
            "N": n,
            "tpr": tp / d,
            "fpr": fp / n,
            "fpr_wilson95": wilson_ci(fp, n),
            "threshold": line,
            "fp_budget": budget,
        }

    return {
        "D": d,
        "N": n,
        "timely_auroc": auroc,
        "timely_ap": ap,
        "tpr_at_fpr": tpr_at_fpr,
    }


def _summarize_records(
    records: Sequence[dict[str, Any]],
    *,
    deadline_ms: float = 30.0,
    near_upper_ms: float = 3000.0,
    fpr_targets: Sequence[float] = (0.10, 0.15, 0.18, 0.20),
    include_rolling: bool = False,
    rolling_window: int = 100,
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    leads_timely: list[float] = []
    y_true: list[bool] = []
    peaks: list[float] = []
    margins: list[float] = []
    has_margins = True

    # For rolling chronological FPR / TPR tracking
    safe_flags: list[int] = []
    dis_flags: list[int] = []

    for r in records:
        down = r.get("down_time")
        is_dis = bool(r.get("is_disrupt", down is not None))
        if is_dis and down is None:
            raise ValueError(f"disruptive record missing down_time: shot={r.get('shot')}")
        alarm = r.get("alarm_time")
        kind, lead = classify_alarm(
            alarm,
            down if is_dis else None,
            deadline_ms=deadline_ms,
            near_upper_ms=near_upper_ms,
        )
        counts[kind] += 1
        if kind in ("Near", "Early") and lead is not None:
            leads_timely.append(lead)

        y_true.append(is_dis)
        peak = float(r.get("timely_peak", SENTINEL_SCORE))
        peaks.append(peak)
        if "margin_peak" in r and r["margin_peak"] is not None:
            margins.append(float(r["margin_peak"]))
        elif "threshold" in r and r["threshold"] is not None and np.isfinite(r["threshold"]):
            margins.append(peak - float(r["threshold"]))
        else:
            has_margins = False

        if is_dis:
            dis_flags.append(1 if kind in ("Near", "Early") else 0)
        else:
            safe_flags.append(1 if kind == "FP" else 0)

    near_tp = counts["Near"]
    early_tp = counts["Early"]
    timely_tp = near_tp + early_tp
    late = counts["Late"]
    miss = counts["Miss"]
    fp = counts["FP"]
    tn = counts["TN"]
    d = timely_tp + late + miss
    n = fp + tn
    total = d + n

    op_tpr = (timely_tp / d) if d else None
    near_tpr = (near_tp / d) if d else None
    early_rate = (early_tp / d) if d else None
    fpr = (fp / n) if n else None
    timely_f1 = (2.0 * timely_tp / (2 * timely_tp + fp + late + miss)) if (2 * timely_tp + fp + late + miss) else None
    timely_bal_acc = (0.5 * (op_tpr + (tn / n))) if (d and n) else None

    ranking = compute_ranking_metrics(y_true, peaks, fpr_targets=fpr_targets)
    margin_ranking = compute_ranking_metrics(y_true, margins, fpr_targets=fpr_targets) if (has_margins and len(margins) == len(records)) else None

    out: dict[str, Any] = {
        "total": total,
        "D": d,
        "N": n,
        "timely_tp": timely_tp,
        "near_tp": near_tp,
        "early_tp": early_tp,
        "late": late,
        "miss": miss,
        "fp": fp,
        "tn": tn,
        "operational_tpr": op_tpr,
        "near_tpr": near_tpr,
        "early_rate": early_rate,
        "fpr": fpr,
        "tpr_wilson95": wilson_ci(timely_tp, d),
        "fpr_wilson95": wilson_ci(fp, n),
        "timely_f1": timely_f1,
        "timely_balanced_accuracy": timely_bal_acc,
        "median_lead_ms": float(np.median(leads_timely)) if leads_timely else None,
        "p25_lead_ms": float(np.percentile(leads_timely, 25)) if leads_timely else None,
        "p75_lead_ms": float(np.percentile(leads_timely, 75)) if leads_timely else None,
        "timely_auroc": ranking["timely_auroc"],
        "timely_ap": ranking["timely_ap"],
        "tpr_at_fpr": ranking["tpr_at_fpr"],
        "margin_ranking": margin_ranking,
    }

    if include_rolling:
        w = int(rolling_window)
        # Rolling over chronological stream windows of `w` shots AND rolling over `w` safe shots
        roll_stream_fpr: list[float] = []
        roll_stream_tpr: list[float] = []
        if total >= w:
            for end in range(w, total + 1):
                win = records[end - w : end]
                ws_fp = ws_n = ws_tp = ws_d = 0
                for r in win:
                    down = r.get("down_time")
                    is_d = bool(r.get("is_disrupt", down is not None))
                    knd, _ = classify_alarm(r.get("alarm_time"), down if is_d else None, deadline_ms, near_upper_ms)
                    if is_d:
                        ws_d += 1
                        ws_tp += int(knd in ("Near", "Early"))
                    else:
                        ws_n += 1
                        ws_fp += int(knd == "FP")
                if ws_n >= 10:
                    roll_stream_fpr.append(ws_fp / ws_n)
                if ws_d >= 10:
                    roll_stream_tpr.append(ws_tp / ws_d)

        roll_safe_fpr: list[float] = []
        if len(safe_flags) >= w:
            cs = np.concatenate(([0], np.cumsum(safe_flags)))
            roll_safe_fpr = ((cs[w:] - cs[:-w]) / float(w)).tolist()

        out["rolling_window"] = w
        out["rolling_100_max_fpr"] = float(max(roll_stream_fpr)) if roll_stream_fpr else fpr
        out["rolling_100_min_tpr"] = float(min(roll_stream_tpr)) if roll_stream_tpr else op_tpr
        out["rolling_safe_100_max_fpr"] = float(max(roll_safe_fpr)) if roll_safe_fpr else fpr

    return out


def evaluate_stream(
    records: Sequence[dict[str, Any]],
    *,
    deadline_ms: float = 30.0,
    near_upper_ms: float = 3000.0,
    audit_meta: dict[int, dict[str, Any]] | None = None,
    rolling_window: int = 100,
    fpr_targets: Sequence[float] = (0.10, 0.15, 0.18, 0.20),
) -> dict[str, Any]:
    """Full operational + ranking + stratified evaluation of a chronological prediction stream."""
    summary = _summarize_records(
        records,
        deadline_ms=deadline_ms,
        near_upper_ms=near_upper_ms,
        fpr_targets=fpr_targets,
        include_rolling=True,
        rolling_window=rolling_window,
    )
    summary["deadline_ms"] = float(deadline_ms)
    summary["near_upper_ms"] = float(near_upper_ms)

    if audit_meta is None:
        return summary

    def _group_eval(key_fn) -> dict[str, Any]:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            m = audit_meta.get(int(r["shot"]))
            if m is None:
                continue
            g = str(key_fn(m))
            buckets.setdefault(g, []).append(r)
        return {
            g: _summarize_records(
                rows,
                deadline_ms=deadline_ms,
                near_upper_ms=near_upper_ms,
                fpr_targets=fpr_targets,
                include_rolling=False,
            )
            for g, rows in sorted(buckets.items())
        }

    def _adv_bucket(m: dict[str, Any]) -> str:
        if not m.get("is_disrupt"):
            return "safe"
        a = m.get("adv_time_ms")
        if a is None:
            return "no_adv"
        return "adv_lt30ms" if float(a) < 30.0 else "adv_ge30ms"

    summary["subgroups"] = {
        "by_era": _group_eval(lambda m: m["era"]),
        "by_quarter": _group_eval(lambda m: m["quarter"]),
        "by_ip_band": _group_eval(lambda m: m["ip_band"]),
        "by_bt_fault": _group_eval(lambda m: "bt_fault" if m["bt_fault"] else "bt_valid"),
        "by_ciii_fault": _group_eval(lambda m: "ciii_fault" if m["ciii_fault"] else "ciii_valid"),
        "by_provenance": _group_eval(lambda m: "unlisted547" if m["is_unlisted547"] else "TV_TEST"),
        "by_adv_time": _group_eval(_adv_bucket),
    }

    # Explicit TV/TEST-only clean cohort evaluation (excludes unlisted547 completely)
    tv_test_rows = [r for r in records if int(r["shot"]) in audit_meta and not audit_meta[int(r["shot"])]["is_unlisted547"]]
    u547_plus_safe = [
        r for r in records
        if int(r["shot"]) in audit_meta
        and (audit_meta[int(r["shot"])]["is_unlisted547"] or not audit_meta[int(r["shot"])]["is_disrupt"])
    ]
    summary["provenance_splits"] = {
        "TV_TEST_only": _summarize_records(tv_test_rows, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms, fpr_targets=fpr_targets)
        if tv_test_rows else None,
        "unlisted547_vs_safe": _summarize_records(u547_plus_safe, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms, fpr_targets=fpr_targets)
        if u547_plus_safe else None,
    }
    return summary


def write_sealed_ledger(
    stem_path: Path,
    issued_records: Sequence[dict[str, Any]],
    scored_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Write pre-reveal sealed JSONL.gz + post-reveal scored JSONL.gz linked by line SHA-256."""
    if len(issued_records) != len(scored_records):
        raise ValueError("issued_records and scored_records must have equal length")
    stem = Path(stem_path)
    stem.parent.mkdir(parents=True, exist_ok=True)
    issued_path = stem.parent / f"{stem.name}_issued.jsonl.gz"
    scored_path = stem.parent / f"{stem.name}_scored.jsonl.gz"

    with gzip.open(issued_path, "wt", encoding="utf-8") as fi, gzip.open(scored_path, "wt", encoding="utf-8") as fs:
        for iss, sco in zip(issued_records, scored_records):
            if iss.get("shot") != sco.get("shot"):
                raise ValueError(f"shot mismatch between issued and scored: {iss.get('shot')} vs {sco.get('shot')}")
            line_i = json.dumps(iss, allow_nan=False, separators=(",", ":"))
            digest = sha256(line_i.encode("utf-8")).hexdigest()
            sco_out = dict(sco)
            sco_out["pre_reveal_sha256"] = digest
            line_s = json.dumps(sco_out, allow_nan=False, separators=(",", ":"))
            fi.write(line_i + "\n")
            fs.write(line_s + "\n")

    return {
        "issued_path": str(issued_path),
        "scored_path": str(scored_path),
        "issued_sha256": sha256(issued_path.read_bytes()).hexdigest(),
        "scored_sha256": sha256(scored_path.read_bytes()).hexdigest(),
        "n_shots": len(issued_records),
    }


def verify_sealed_ledger(issued_path: Path, scored_path: Path) -> bool:
    """Verify strict 1:1 shot/rank alignment, equal row count, and SHA-256 pre-reveal receipt integrity."""
    with gzip.open(issued_path, "rt", encoding="utf-8") as fi, gzip.open(scored_path, "rt", encoding="utf-8") as fs:
        for row_idx, (raw_i, raw_s) in enumerate(zip_longest(fi, fs, fillvalue=None), 1):
            if raw_i is None or raw_s is None:
                raise ValueError(
                    f"row count mismatch between {issued_path.name} and {scored_path.name} at line {row_idx}"
                )
            rec_i = json.loads(raw_i)
            rec_s = json.loads(raw_s)
            if rec_i.get("shot") != rec_s.get("shot"):
                raise ValueError(f"shot mismatch: {rec_i.get('shot')} vs {rec_s.get('shot')}")
            if ("rank" in rec_i or "rank" in rec_s) and rec_i.get("rank") != rec_s.get("rank"):
                raise ValueError(f"rank mismatch at shot {rec_i.get('shot')}: {rec_i.get('rank')} vs {rec_s.get('rank')}")
            expected = sha256(raw_i.rstrip("\n").encode("utf-8")).hexdigest()
            if rec_s.get("pre_reveal_sha256") != expected:
                raise ValueError(f"pre_reveal_sha256 mismatch at shot {rec_i.get('shot')}")
    return True

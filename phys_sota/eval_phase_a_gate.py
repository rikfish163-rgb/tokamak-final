"""Fail-Closed Phase A2 Promotion Gate Evaluator (`v11_v5` vs `v11_v6_e3_hybrid`, 3 Matched Seeds).

Evaluates matched same-hardware 3-seed paired runs (`seeds = 137, 2025, 777`) on both:
  - Full `S2_ext2593` (2,593 shots)
  - Disjoint `balanced360` dev (360 shots)

Enforces BOTH:
  1. Complete fail-closed protocol, config/seed, canonical shot-roster, verify-trace digest,
     GPU-UUID, deterministic-mode, and source-snapshot provenance integrity on every run.
  2. Independent recomputation of ALL operational & ranking metrics from verified ledgers,
     plus prespecified 3-seed mean AND worst-seed floor thresholds with strict-win tie rule.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
if not os.access(str(_CODE_ROOT / "adaptive_transfer"), os.W_OK):
    try:
        os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())
    except OSError:
        pass

from adaptive_transfer.data_io import get_east_era, load_east_splits
from phys_sota.engine import compute_pauc_shen
from phys_sota.phys_transformer_wm_v11 import build_v11_preset_overrides
from phys_sota.run_wm_s2_study import verify_sealed_ledger_full, verify_trace_full

DEFAULT_SEEDS: tuple[int, ...] = (137, 2025, 777)

# Prespecified Phase A2 Promotion Gate Thresholds (v6 promotes over v5 ONLY IF ALL hold)
GATE_THRESHOLDS: dict[str, float | int] = {
    "s2_rank_pauc10_mean_min_delta": 0.0020,
    "s2_rank_pauc10_min_strict_wins": 2,
    "s2_rank_pauc10_worst_min_delta": -0.0020,
    "s2_raw_pauc10_mean_min_delta": -0.0010,
    "s2_raw_pauc10_worst_min_delta": -0.0050,
    "s2_optpr_mean_min_delta": -0.0025,
    "s2_optpr_worst_min_delta": -0.0100,
    "s2_neartpr_mean_min_delta": -0.0050,
    "s2_neartpr_worst_min_delta": -0.0150,
    "s2_fpr_mean_max_delta": 0.0050,
    "s2_fpr_worst_max_delta": 0.0150,
    "s2_max_era_fpr_mean_max_delta": 0.0100,
    "s2_max_era_fpr_worst_max_delta": 0.0250,
    "dev_optpr_mean_min_delta": -0.0100,
    "dev_optpr_worst_min_delta": -0.0250,
    "dev_rank_pauc10_mean_min_delta": -0.0050,
    "dev_rank_pauc10_worst_min_delta": -0.0150,
    "max_additivity_err": 1e-12,
}


def _finite_float(val: Any, name: str) -> float:
    if val is None:
        raise ValueError(f"Missing required metric: {name}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite required metric {name}: {val!r}")
    return f


def _recompute_operational_from_rows(sco_rows: list[dict[str, Any]]) -> dict[str, float]:
    """Recompute OpTPR, NearTPR, FPR, and MaxEraFPR (N >= 20) directly from verified scored rows."""
    d_rows = [r for r in sco_rows if bool(r["is_disrupt"])]
    n_rows = [r for r in sco_rows if not bool(r["is_disrupt"])]
    if not d_rows or not n_rows:
        raise ValueError("Scored rows missing disruptive or normal class")
    n_near = sum(1 for r in d_rows if str(r.get("outcome_kind")) == "Near")
    n_timely = sum(1 for r in d_rows if str(r.get("outcome_kind")) in ("Near", "Early"))
    n_fp = sum(1 for r in n_rows if str(r.get("outcome_kind")) == "FP")

    by_era_n: dict[str, list[dict[str, Any]]] = {}
    for r in n_rows:
        era = str(r.get("era") or get_east_era(int(r["shot"])))
        by_era_n.setdefault(era, []).append(r)
    era_fprs = [
        sum(1 for r in erows if str(r.get("outcome_kind")) == "FP") / len(erows)
        for erows in by_era_n.values()
        if len(erows) >= 20
    ]
    if not era_fprs:
        raise ValueError("No eras with N >= 20 found in scored rows")
    return {
        "optpr": float(n_timely / len(d_rows)),
        "neartpr": float(n_near / len(d_rows)),
        "fpr": float(n_fp / len(n_rows)),
        "max_era_fpr": float(max(era_fprs)),
    }


def _json_norm(v: Any) -> Any:
    if isinstance(v, (tuple, list)):
        return [_json_norm(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _json_norm(val) for k, val in v.items()}
    return v


def _audit_single_run(
    run_dir: Path,
    *,
    expected_n: int,
    expected_split: str,
    expected_preset: str,
    expected_seed: int,
) -> dict[str, Any]:
    """Fail-closed audit of one completed run directory."""
    mpath = run_dir / "metrics.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing metrics.json in {run_dir}")
    data = json.loads(mpath.read_text(encoding="utf-8"))
    cfg = data.get("config") or {}
    metrics = data.get("metrics") or {}
    runtime = data.get("runtime") or {}
    env = runtime.get("env_manifest") or {}

    if str(data.get("v11_preset")) != expected_preset:
        raise ValueError(f"{run_dir.name}: preset mismatch {data.get('v11_preset')} != {expected_preset}")
    if int(cfg.get("seed", -1)) != int(expected_seed):
        raise ValueError(f"{run_dir.name}: seed mismatch {cfg.get('seed')} != {expected_seed}")
    cfg_sha = str(data.get("config_sha256") or "")
    if len(cfg_sha) != 64:
        raise ValueError(f"{run_dir.name}: missing or invalid config_sha256")

    exp_ov = build_v11_preset_overrides(expected_preset, stride=5, horizon_ms=20, time_policy="legacy")
    act_ov = cfg.get("model_overrides") or {}
    for k, v in exp_ov.items():
        if k not in act_ov or _json_norm(act_ov.get(k)) != _json_norm(v):
            raise ValueError(f"{run_dir.name}: model_overrides[{k!r}]={act_ov.get(k)!r} != expected {v!r}")
    if expected_preset == "v11_fix3_tail_rank" and bool(act_ov.get("v11_enable_e3_hybrid_adv_label", False)):
        raise ValueError(f"{run_dir.name}: v5 arm unexpectedly has v11_enable_e3_hybrid_adv_label=True")

    if int(runtime.get("n_eval_shots", -1)) != expected_n:
        raise ValueError(f"{run_dir.name}: n_eval_shots={runtime.get('n_eval_shots')} != {expected_n}")
    if bool(runtime.get("use_cache_only", True)) is not False:
        raise ValueError(f"{run_dir.name}: use_cache_only must be False (got {runtime.get('use_cache_only')})")
    if bool(runtime.get("receipts_committed_pre_reveal", False)) is not True:
        raise ValueError(f"{run_dir.name}: receipts_committed_pre_reveal is not True")
    if int(runtime.get("receipts_committed_count", -1)) != expected_n:
        raise ValueError(
            f"{run_dir.name}: receipts_committed_count={runtime.get('receipts_committed_count')} != {expected_n}"
        )
    if int(runtime.get("fast_hygiene_violations", -1)) != 0:
        raise ValueError(f"{run_dir.name}: fast_hygiene_violations != 0")
    if int(runtime.get("isolation_violations", -1)) != 0:
        raise ValueError(f"{run_dir.name}: isolation_violations != 0")
    if bool(runtime.get("frozen_backbone_immutable", False)) is not True:
        raise ValueError(f"{run_dir.name}: frozen_backbone_immutable is not True")
    add_err = _finite_float(runtime.get("component_additivity_max_err"), "component_additivity_max_err")
    if add_err > float(GATE_THRESHOLDS["max_additivity_err"]):
        raise ValueError(f"{run_dir.name}: component_additivity_max_err={add_err} exceeds 1e-12")

    vt_sha = str(runtime.get("verify_trace_sha256") or "")
    if len(vt_sha) != 64:
        raise ValueError(f"{run_dir.name}: missing or invalid verify_trace_sha256 ({vt_sha!r})")

    iss_path = run_dir / f"{expected_split}_issued.jsonl.gz"
    sco_path = run_dir / f"{expected_split}_scored.jsonl.gz"
    trace_path = run_dir / f"{expected_split}_verify_trace.npz"
    ledger_audit = verify_sealed_ledger_full(iss_path, sco_path)
    if not ledger_audit["verified"] or int(ledger_audit["n_shots"]) != expected_n:
        raise ValueError(f"{run_dir.name}: ledger verification failed: {ledger_audit}")

    trace_audit = verify_trace_full(
        trace_path,
        iss_path,
        sco_path,
        expected_sha256=vt_sha,
        expected_total_shots=expected_n,
    )
    if not trace_audit["verified"]:
        raise ValueError(f"{run_dir.name}: verify_trace failed: {trace_audit}")

    # Check exact rank sequence 1..N AND exact canonical ordered shot roster
    with gzip.open(sco_path, "rt", encoding="utf-8") as fs:
        sco_rows = [json.loads(line) for line in fs if line.strip()]
    ranks = [int(r["rank"]) for r in sco_rows]
    shots = [int(r["shot"]) for r in sco_rows]
    expected_roster = [int(s) for s in load_east_splits()[expected_split]]
    if ranks != list(range(1, expected_n + 1)):
        raise ValueError(f"{run_dir.name}: ranks are not exact 1..{expected_n}")
    if shots != expected_roster:
        raise ValueError(f"{run_dir.name}: shot roster does not match canonical {expected_split}")

    # Independently recompute operational AND ranking metrics from verified ledgers
    ops = _recompute_operational_from_rows(sco_rows)
    saved_optpr = _finite_float(metrics.get("operational_tpr"), "metrics.operational_tpr")
    saved_near = _finite_float(metrics.get("near_tpr"), "metrics.near_tpr")
    saved_fpr = _finite_float(metrics.get("fpr"), "metrics.fpr")
    if abs(saved_optpr - ops["optpr"]) > 1e-12:
        raise ValueError(f"{run_dir.name}: saved OpTPR {saved_optpr} != recomputed {ops['optpr']}")
    if abs(saved_near - ops["neartpr"]) > 1e-12:
        raise ValueError(f"{run_dir.name}: saved NearTPR {saved_near} != recomputed {ops['neartpr']}")
    if abs(saved_fpr - ops["fpr"]) > 1e-12:
        raise ValueError(f"{run_dir.name}: saved FPR {saved_fpr} != recomputed {ops['fpr']}")

    y = np.array([bool(r["is_disrupt"]) for r in sco_rows], dtype=bool)
    s_raw = np.array([_finite_float(r.get("timely_peak"), "timely_peak") for r in sco_rows], dtype=np.float64)
    s_rk = np.array([_finite_float(r.get("rank_timely_peak"), "rank_timely_peak") for r in sco_rows], dtype=np.float64)
    recomp_raw_auc = _finite_float(roc_auc_score(y.astype(int), s_raw), "recomp_raw_auroc")
    recomp_rk_auc = _finite_float(roc_auc_score(y.astype(int), s_rk), "recomp_rank_auroc")
    recomp_raw = _finite_float(compute_pauc_shen(y, s_raw, max_fpr=0.10), "recomp_raw_pauc10")
    recomp_rk = _finite_float(compute_pauc_shen(y, s_rk, max_fpr=0.10), "recomp_rank_pauc10")

    saved_raw_auc = _finite_float(metrics.get("timely_auroc"), "metrics.timely_auroc")
    saved_rk_auc = _finite_float(metrics.get("rank_auroc"), "metrics.rank_auroc")
    if abs(saved_raw_auc - recomp_raw_auc) > 1e-12:
        raise ValueError(f"{run_dir.name}: saved raw AUROC {saved_raw_auc} != recomputed {recomp_raw_auc}")
    if abs(saved_rk_auc - recomp_rk_auc) > 1e-12:
        raise ValueError(f"{run_dir.name}: saved rank AUROC {saved_rk_auc} != recomputed {recomp_rk_auc}")

    saved_raw = _finite_float(metrics.get("pauc10_shen"), "metrics.pauc10_shen")
    saved_rk = _finite_float(metrics.get("rank_pauc10_shen"), "metrics.rank_pauc10_shen")
    if abs(saved_raw - recomp_raw) > 1e-12:
        raise ValueError(f"{run_dir.name}: saved raw pAUC10 {saved_raw} != recomputed {recomp_raw}")
    if abs(saved_rk - recomp_rk) > 1e-12:
        raise ValueError(f"{run_dir.name}: saved rank pAUC10 {saved_rk} != recomputed {recomp_rk}")

    return {
        "run_dir": str(run_dir),
        "preset": expected_preset,
        "seed": int(expected_seed),
        "cohort": expected_split,
        "n_shots": expected_n,
        "optpr": ops["optpr"],
        "neartpr": ops["neartpr"],
        "fpr": ops["fpr"],
        "max_era_fpr": ops["max_era_fpr"],
        "raw_auroc": recomp_raw_auc,
        "raw_pauc10": recomp_raw,
        "rank_auroc": recomp_rk_auc,
        "rank_pauc10": recomp_rk,
        "checkpoint_sha256": str(data.get("checkpoint_sha256") or ""),
        "config_sha256": cfg_sha,
        "source_scales_fingerprint": str(runtime.get("source_scales_fingerprint") or ""),
        "source_scales_sha256": str(runtime.get("source_scales_sha256") or ""),
        "git_rev": str(env.get("git_rev") or ""),
        "code_snapshot_sha256": str(env.get("code_snapshot_sha256") or ""),
        "torch_version": str(env.get("torch_version") or ""),
        "cuda_version": str(env.get("cuda_version") or ""),
        "driver_version": str(env.get("driver_version") or ""),
        "gpu_uuid": str(env.get("gpu_uuid") or ""),
        "gpu_name": str(env.get("gpu_name") or ""),
        "cuda_visible_devices": str(env.get("cuda_visible_devices") or ""),
        "deterministic_mode": bool(env.get("deterministic_mode", False)),
    }


def evaluate_phase_a_gate_from_records(
    s2_pairs: dict[int, tuple[dict[str, Any], dict[str, Any]]],
    dev_pairs: dict[int, tuple[dict[str, Any], dict[str, Any]]],
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    require_same_gpu_per_seed: bool = True,
) -> dict[str, Any]:
    """Evaluate all provenance, determinism, pairing, mean, and worst-seed floor checks fail-closed."""
    checks: dict[str, dict[str, Any]] = {}
    all_runs: list[dict[str, Any]] = []
    for sd in seeds:
        if sd not in s2_pairs or sd not in dev_pairs:
            raise ValueError(f"Missing required seed {sd} in S2 or dev pairs")
        all_runs.extend([s2_pairs[sd][0], s2_pairs[sd][1], dev_pairs[sd][0], dev_pairs[sd][1]])

    # Strict provenance & environment consistency across all 12 runs
    for field in (
        "checkpoint_sha256",
        "source_scales_fingerprint",
        "source_scales_sha256",
        "code_snapshot_sha256",
        "torch_version",
        "cuda_version",
        "driver_version",
    ):
        vals = {str(r.get(field, "")).strip() for r in all_runs}
        ok = len(vals) == 1 and ("" not in vals) and ("unknown" not in vals)
        checks[f"provenance_unique_{field}"] = {"passed": ok, "values": sorted(vals)}

    # Require non-empty config_sha256 and deterministic_mode=True on every run
    cfg_ok = all(bool(str(r.get("config_sha256", "")).strip()) for r in all_runs)
    checks["provenance_all_config_sha256_present"] = {"passed": cfg_ok}
    det_ok = all(bool(r.get("deterministic_mode", False)) is True for r in all_runs)
    checks["provenance_all_deterministic_mode"] = {"passed": det_ok}

    # Strict same-GPU UUID pairing per seed (for both S2 and dev; never fall back to GPU name!)
    if require_same_gpu_per_seed:
        for cohort_lbl, pairs in (("s2", s2_pairs), ("dev", dev_pairs)):
            for sd in seeds:
                r5, r6 = pairs[sd]
                g5 = str(r5.get("gpu_uuid", "")).strip()
                g6 = str(r6.get("gpu_uuid", "")).strip()
                checks[f"same_gpu_uuid_{cohort_lbl}_seed{sd}"] = {
                    "passed": bool(g5) and (g5 == g6),
                    "v5_gpu_uuid": g5,
                    "v6_gpu_uuid": g6,
                }

    def _deltas(pairs: dict[int, tuple[dict[str, Any], dict[str, Any]]], key: str) -> list[float]:
        return [float(pairs[sd][1][key]) - float(pairs[sd][0][key]) for sd in seeds]

    # S2 Primary & Guardrails
    d_s2_rk = _deltas(s2_pairs, "rank_pauc10")
    d_s2_raw = _deltas(s2_pairs, "raw_pauc10")
    d_s2_optpr = _deltas(s2_pairs, "optpr")
    d_s2_near = _deltas(s2_pairs, "neartpr")
    d_s2_fpr = _deltas(s2_pairs, "fpr")
    d_s2_era = _deltas(s2_pairs, "max_era_fpr")

    # Dev Guardrails
    d_dev_optpr = _deltas(dev_pairs, "optpr")
    d_dev_rk = _deltas(dev_pairs, "rank_pauc10")

    strict_wins = sum(1 for d in d_s2_rk if d > 0.0)
    t = GATE_THRESHOLDS

    def _ge(name: str, val: float, thr: float) -> None:
        checks[name] = {"passed": bool(val >= thr), "value": val, "threshold": thr, "op": ">="}

    def _le(name: str, val: float, thr: float) -> None:
        checks[name] = {"passed": bool(val <= thr), "value": val, "threshold": thr, "op": "<="}

    _ge("s2_rank_pauc10_mean_delta", float(np.mean(d_s2_rk)), float(t["s2_rank_pauc10_mean_min_delta"]))
    _ge("s2_rank_pauc10_strict_wins", float(strict_wins), float(t["s2_rank_pauc10_min_strict_wins"]))
    _ge("s2_rank_pauc10_worst_delta", float(np.min(d_s2_rk)), float(t["s2_rank_pauc10_worst_min_delta"]))
    _ge("s2_raw_pauc10_mean_delta", float(np.mean(d_s2_raw)), float(t["s2_raw_pauc10_mean_min_delta"]))
    _ge("s2_raw_pauc10_worst_delta", float(np.min(d_s2_raw)), float(t["s2_raw_pauc10_worst_min_delta"]))

    _ge("s2_optpr_mean_delta", float(np.mean(d_s2_optpr)), float(t["s2_optpr_mean_min_delta"]))
    _ge("s2_optpr_worst_delta", float(np.min(d_s2_optpr)), float(t["s2_optpr_worst_min_delta"]))
    _ge("s2_neartpr_mean_delta", float(np.mean(d_s2_near)), float(t["s2_neartpr_mean_min_delta"]))
    _ge("s2_neartpr_worst_delta", float(np.min(d_s2_near)), float(t["s2_neartpr_worst_min_delta"]))
    _le("s2_fpr_mean_delta", float(np.mean(d_s2_fpr)), float(t["s2_fpr_mean_max_delta"]))
    _le("s2_fpr_worst_delta", float(np.max(d_s2_fpr)), float(t["s2_fpr_worst_max_delta"]))
    _le("s2_max_era_fpr_mean_delta", float(np.mean(d_s2_era)), float(t["s2_max_era_fpr_mean_max_delta"]))
    _le("s2_max_era_fpr_worst_delta", float(np.max(d_s2_era)), float(t["s2_max_era_fpr_worst_max_delta"]))

    _ge("dev_optpr_mean_delta", float(np.mean(d_dev_optpr)), float(t["dev_optpr_mean_min_delta"]))
    _ge("dev_optpr_worst_delta", float(np.min(d_dev_optpr)), float(t["dev_optpr_worst_min_delta"]))
    _ge("dev_rank_pauc10_mean_delta", float(np.mean(d_dev_rk)), float(t["dev_rank_pauc10_mean_min_delta"]))
    _ge("dev_rank_pauc10_worst_delta", float(np.min(d_dev_rk)), float(t["dev_rank_pauc10_worst_min_delta"]))

    all_passed = all(bool(c["passed"]) for c in checks.values())
    return {
        "promote_v6": all_passed,
        "verdict": "PROMOTE_V11_V6" if all_passed else "KEEP_V11_V5",
        "seeds": list(seeds),
        "checks": checks,
        "failed_checks": [k for k, v in checks.items() if not v["passed"]],
        "s2_pairs": {str(sd): {"v5": s2_pairs[sd][0], "v6": s2_pairs[sd][1]} for sd in seeds},
        "dev_pairs": {str(sd): {"v5": dev_pairs[sd][0], "v6": dev_pairs[sd][1]} for sd in seeds},
    }


def evaluate_phase_a_gate_dir(
    root_dir: Path,
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> dict[str, Any]:
    s2_pairs: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
    dev_pairs: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
    for sd in seeds:
        s2_v5 = _audit_single_run(
            root_dir / f"s2_v5_seed{sd}",
            expected_n=2593,
            expected_split="S2_ext2593",
            expected_preset="v11_fix3_tail_rank",
            expected_seed=sd,
        )
        s2_v6 = _audit_single_run(
            root_dir / f"s2_v6_seed{sd}",
            expected_n=2593,
            expected_split="S2_ext2593",
            expected_preset="v11_v6_e3_hybrid",
            expected_seed=sd,
        )
        dev_v5 = _audit_single_run(
            root_dir / f"dev_v5_seed{sd}",
            expected_n=360,
            expected_split="balanced360",
            expected_preset="v11_fix3_tail_rank",
            expected_seed=sd,
        )
        dev_v6 = _audit_single_run(
            root_dir / f"dev_v6_seed{sd}",
            expected_n=360,
            expected_split="balanced360",
            expected_preset="v11_v6_e3_hybrid",
            expected_seed=sd,
        )
        s2_pairs[sd] = (s2_v5, s2_v6)
        dev_pairs[sd] = (dev_v5, dev_v6)
    return evaluate_phase_a_gate_from_records(s2_pairs, dev_pairs, seeds=seeds)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Phase A2 3-seed promotion gate (v5 vs v6)")
    p.add_argument("--root", type=str, required=True, help="Directory holding {s2,dev}_{v5,v6}_seed{137,2025,777}")
    p.add_argument("--out", type=str, default="", help="Optional path to save gate summary JSON")
    args = p.parse_args()
    res = evaluate_phase_a_gate_dir(Path(args.root))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": res["verdict"], "failed_checks": res["failed_checks"]}, indent=2))
    if not res["promote_v6"]:
        print("Gate result: KEEP_V11_V5 (promotion criteria not met)")


if __name__ == "__main__":
    main()

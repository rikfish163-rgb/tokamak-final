"""End-to-end `phys_sota` 4-Phase Controlled Study (Exp-1..Exp-4), Locked SOTA Eval, Forensics & Plots.

Strict Anti-Leakage Discipline:
- J-TEXT foundation models train ONLY on J-TEXT train (1,353) / val (160) (evaluated once on test 220).
- ALL controlled ablations (Exp-1..Exp-4) and parameter tuning run strictly on EAST `dev421` (115D/306N,
  100% TV/TEST, zero-cold-start, strictly disjoint from balanced360 and S1_unseen2172).
- Locked configs are frozen and SHA-256 hashed BEFORE running full EAST streams (`balanced360`,
  `S4_test723_cold`, `S1_unseen2172`, `S2_ext2593`, `S3_all2953`, and `t >= 3.0 s` trimmed honesty audits).

Usage:
    /home/dianrobot/.venvs/fusion_transfer/bin/python -m phys_sota.run_sota_study --stage source
    /home/dianrobot/.venvs/fusion_transfer/bin/python -m phys_sota.run_sota_study --stage exp1_4
    /home/dianrobot/.venvs/fusion_transfer/bin/python -m phys_sota.run_sota_study --stage locked_eval --config results/locked_config_r1.json --round r1
    /home/dianrobot/.venvs/fusion_transfer/bin/python -m phys_sota.run_sota_study --stage forensics --ledger results/ledgers_r1/dev421_scored.jsonl.gz
    /home/dianrobot/.venvs/fusion_transfer/bin/python -m phys_sota.run_sota_study --stage plots_report --round r1
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import resource
import sys
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from adaptive_transfer.data_io import (
    build_east_audit_table,
    load_east_splits,
    load_jtext_splits,
)
from adaptive_transfer.protocol_eval import verify_sealed_ledger

from phys_sota.engine import (
    ATTRIB_LABELS,
    PhysSotaConfig,
    PhysSotaEngine,
    PhysSourceBundle,
    build_or_load_source_bundle,
    check_sota_bar,
    compute_pauc_mcclish,
    compute_pauc_shen,
    verify_phys_sota_causality,
)
from phys_sota.physics_features import N_FEATURES, PhysicsFeatureCache

RESULTS_DIR = _THIS_DIR / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
PLOTS_DIR = RESULTS_DIR / "plots"
V3_LEDGER_DIR = _CODE_ROOT / "adaptive_transfer" / "results" / "ledgers"
V3_RESULTS_JSON = _CODE_ROOT / "adaptive_transfer" / "results" / "locked_final_results.json"


# ---------------------------------------------------------------------------
# Formatting & JSON Helpers
# ---------------------------------------------------------------------------


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _fmt_pct(v: Optional[float]) -> str:
    return "  n/a " if v is None else f"{100.0 * v:5.2f}%"


def _fmt_f4(v: Optional[float]) -> str:
    return "  n/a " if v is None else f"{v:.4f}"


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(x) for x in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def save_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_clean(payload), indent=2, allow_nan=False)
    path.write_text(text, encoding="utf-8")
    return sha256(text.encode("utf-8")).hexdigest()


def config_from_dict(d: Dict[str, Any]) -> PhysSotaConfig:
    valid = set(PhysSotaConfig().serialize().keys())
    clean = {}
    for k, v in d.items():
        if k not in valid:
            continue
        if k == "mask_channels" and isinstance(v, list):
            clean[k] = tuple(v)
        else:
            clean[k] = v
    return PhysSotaConfig(**clean)


def compact_line(label: str, m: Dict[str, Any], rt: Optional[Dict[str, Any]] = None) -> str:
    taf = m.get("tpr_at_fpr") or {}
    r10 = taf.get("10%", {}).get("tpr")
    r15 = taf.get("15%", {}).get("tpr")
    r20 = taf.get("20%", {}).get("tpr")
    mrg20 = ((m.get("margin_ranking") or {}).get("tpr_at_fpr") or {}).get("20%", {}).get("tpr")
    med = m.get("median_lead_ms")
    med_s = "n/a" if med is None else f"{med:.0f}ms"
    t_s = f" | {rt['elapsed_sec']:.1f}s" if rt and "elapsed_sec" in rt else ""
    return (
        f"{label:28s} | OpTPR={_fmt_pct(m.get('operational_tpr'))} "
        f"(Near={_fmt_pct(m.get('near_tpr'))} Early={_fmt_pct(m.get('early_rate'))}) "
        f"| FPR={_fmt_pct(m.get('fpr'))} (rMax={_fmt_pct(m.get('rolling_100_max_fpr'))}) "
        f"| AUC={_fmt_f4(m.get('timely_auroc'))} pAUC10={_fmt_f4(m.get('pauc10_shen'))} "
        f"| @10/15/20={_fmt_pct(r10)}/{_fmt_pct(r15)}/{_fmt_pct(r20)} "
        f"| mrg@20={_fmt_pct(mrg20)} | med={med_s}{t_s}"
    )


def print_subgroup_brief(m: Dict[str, Any]) -> None:
    subs = m.get("subgroups") or {}
    for gname in ("by_era", "by_ip_band", "by_bt_fault", "by_ciii_fault", "by_adv_time"):
        grp = subs.get(gname) or {}
        if not grp:
            continue
        parts = [
            f"{k}[D={v['D']}/N={v['N']}: TPR={_fmt_pct(v['operational_tpr'])} FPR={_fmt_pct(v['fpr'])} AUC={_fmt_f4(v['timely_auroc'])}]"
            for k, v in grp.items()
        ]
        print(f"    {gname:14s}: " + " ; ".join(parts), flush=True)
    ps = m.get("provenance_splits") or {}
    if ps.get("TV_TEST_only"):
        tv = ps["TV_TEST_only"]
        print(
            f"    {'TV_TEST_only':14s}: D={tv['D']}/N={tv['N']} TPR={_fmt_pct(tv['operational_tpr'])} "
            f"FPR={_fmt_pct(tv['fpr'])} AUC={_fmt_f4(tv['timely_auroc'])} "
            f"pAUC10={_fmt_f4(tv.get('pauc10_shen'))}",
            flush=True,
        )


def load_v3_baseline_metrics(stream_name: str) -> Optional[Dict[str, Any]]:
    """Load exact 301-feature `v3_final` baseline metrics + recompute Shen pAUC(<=10%) from sealed ledger."""
    p = V3_LEDGER_DIR / f"{stream_name}_scored.jsonl.gz"
    if not p.exists():
        return None
    rows = [json.loads(ln) for ln in gzip.open(p, "rt", encoding="utf-8")]
    y = [bool(r["is_disrupt"]) for r in rows]
    s = [float(r["timely_peak"]) for r in rows]
    m_arr = [float(r["margin_peak"]) for r in rows]

    out: Dict[str, Any] = {
        "n_features": 301,
        "pauc10_shen": compute_pauc_shen(y, s, max_fpr=0.10),
        "pauc10_mcclish": compute_pauc_mcclish(y, s, max_fpr=0.10),
        "margin_pauc10_shen": compute_pauc_shen(y, m_arr, max_fpr=0.10),
    }
    if V3_RESULTS_JSON.exists():
        v3 = json.loads(V3_RESULTS_JSON.read_text(encoding="utf-8"))
        st = (v3.get("streams") or {}).get(stream_name)
        if st:
            out["metrics"] = st.get("metrics")
            out["trimmed_detectable_metrics"] = st.get("trimmed_detectable_metrics")
            out["runtime"] = st.get("runtime")
    return out


# ---------------------------------------------------------------------------
# Stage 1: Train/Load J-TEXT Foundation Models + Causality Verification
# ---------------------------------------------------------------------------


def stage_source(tag: str = "v1", force: bool = False) -> PhysSourceBundle:
    print(f"=== Stage 1: J-TEXT Source Bundle (tag={tag}, {N_FEATURES} Compact Physics Features) ===", flush=True)
    cache = PhysicsFeatureCache(enabled=True)
    bundle = build_or_load_source_bundle(
        CKPT_DIR,
        tag=tag,
        archs=("phys_gam", "causal_phys_net", "phys_ebm"),
        cache=cache,
        force_retrain=force,
    )

    splits = load_east_splits()
    causality_report: Dict[str, Any] = {}
    for arch in ("phys_gam", "causal_phys_net", "phys_ebm", "fusion_ebm_tcn"):
        cfg = PhysSotaConfig(
            name=f"causality_{arch}",
            arch_name=arch,
            policy_name="T5_triple_oof_pid",
            fast_slow_overrides={"min_support_per_class": 2, "refit_every_early": 4},
            threshold_overrides={"use_regime_bands": False},
            source_tag=tag,
        )
        cres = verify_phys_sota_causality(bundle, cfg, splits["dev421"][:12], cache=cache)
        causality_report[arch] = cres
        print(
            f"  [Causality:{arch:16s}] cross_shot_exact={cres['cross_shot_exact_match']} "
            f"intra_max_diff={cres['intra_shot_max_diff']:.2e} "
            f"fast_violations={cres['fast_hygiene_violations']}",
            flush=True,
        )

    payload = {
        "tag": tag,
        "n_features": N_FEATURES,
        "scales_fingerprint": bundle.source_scales.fingerprint(),
        "jtext_splits": {k: len(v) for k, v in load_jtext_splits().items()},
        "jtext_summary": bundle.jtext_summary,
        "causality": causality_report,
        "rss_mb": _rss_mb(),
    }
    save_json(RESULTS_DIR / f"source_bundle_{tag}_report.json", payload)
    return bundle


# ---------------------------------------------------------------------------
# Stage 2: 4-Phase Controlled Study (Exp-1..Exp-4) Strictly on dev421
# ---------------------------------------------------------------------------


def _run_dev421_cfg(
    bundle: PhysSourceBundle,
    cfg: PhysSotaConfig,
    dev421: Sequence[int],
    audit_meta: Dict[int, Dict[str, Any]],
    cache: PhysicsFeatureCache,
) -> Dict[str, Any]:
    eng = PhysSotaEngine(bundle, cfg, cache=cache)
    res = eng.run_stream(dev421, audit_meta=audit_meta)
    print("  " + compact_line(cfg.name, res["metrics"], res["runtime"]), flush=True)
    # Strip heavy per-shot records from summary dict
    return {
        "config": res["config"],
        "config_sha256": res["config_sha256"],
        "metrics": res["metrics"],
        "runtime": res["runtime"],
    }


def stage_exp1_4(tag: str = "v1") -> Dict[str, Any]:
    """Run controlled Exp-1, Exp-2, Exp-3, Exp-4 strictly on EAST dev421 (0-cold-start)."""
    print(f"\n=== Stage 2: 4-Phase Controlled Study (Exp-1..Exp-4) Strictly on EAST dev421 ===", flush=True)
    cache = PhysicsFeatureCache(enabled=True)
    bundle = build_or_load_source_bundle(CKPT_DIR, tag=tag, cache=cache)
    splits = load_east_splits()
    dev421 = splits["dev421"]
    audit_meta = build_east_audit_table()

    # Common base threshold for Exp-1 & Exp-2 so architecture comparisons are apples-to-apples!
    base_t5_global = dict(
        alpha_target=0.15,
        alpha_ceiling=0.185,
        use_regime_bands=False,
    )

    # --- EXP-2 (also serves Exp-1 vs 301-feature v3_final baseline!) ---
    print(f"\n--- Exp-1 ({N_FEATURES} Compact Feats vs 301-Feat v3_final) & Exp-2 (Architecture Shootout) ---", flush=True)
    v3_dev = load_v3_baseline_metrics("dev421")
    if v3_dev and v3_dev.get("metrics"):
        vm = dict(v3_dev["metrics"])
        vm["pauc10_shen"] = v3_dev["pauc10_shen"]
        print("  " + compact_line("v3_final_301feat (BASE)", vm, v3_dev.get("runtime")), flush=True)

    exp2_results: Dict[str, Any] = {}
    arch_candidates = [
        ("Arch1_PhysGAM", "phys_gam", 0.0, False),
        ("Arch2_CausalPhysNet_TTT", "causal_phys_net", 0.0, False),
        ("Arch3_PhysEBM", "phys_ebm", 0.0, False),
        ("Arch3_PhysEBM_SCORAL", "phys_ebm", 0.0, True),
        ("Fusion_EBM_TCN_w22", "fusion_ebm_tcn", 0.22, False),
    ]
    for label, arch, w_tcn, u_scoral in arch_candidates:
        cfg = PhysSotaConfig(
            name=label,
            arch_name=arch,
            fusion_weight_tcn=w_tcn,
            use_fast_intra=True,
            use_slow_inter=True,
            use_scoral=u_scoral,
            policy_name="T5_triple_oof_pid",
            threshold_overrides=dict(base_t5_global),
            source_tag=tag,
        )
        exp2_results[label] = _run_dev421_cfg(bundle, cfg, dev421, audit_meta, cache)

    # Pick winning architecture by dev421 composite quality: AUROC + pAUC10 + OpTPR (subject to FPR < 0.20)
    def _arch_score(item: Tuple[str, Dict[str, Any]]) -> float:
        m = item[1]["metrics"]
        auc = m.get("timely_auroc") or 0.0
        p10 = m.get("pauc10_shen") or 0.0
        tpr = m.get("operational_tpr") or 0.0
        fpr = m.get("fpr") or 1.0
        pen = max(0.0, fpr - 0.18) * 2.0
        return 0.45 * auc + 0.30 * p10 + 0.25 * tpr - pen

    best_arch_label = max(exp2_results.items(), key=_arch_score)[0]
    best_arch_cfg_dict = exp2_results[best_arch_label]["config"]
    best_arch = best_arch_cfg_dict["arch_name"]
    best_w_tcn = float(best_arch_cfg_dict["fusion_weight_tcn"])
    best_scoral = bool(best_arch_cfg_dict["use_scoral"])
    print(f"  => Exp-2 Winner on dev421: {best_arch_label} (arch={best_arch}, w_tcn={best_w_tcn})", flush=True)

    # For fast, clean Exp-3 & Exp-4 ablations, run on PhysEBM (and also compare winning Fusion on T4/T5!)
    ablate_arch = "phys_ebm" if best_arch == "fusion_ebm_tcn" else best_arch
    ablate_w = 0.0 if best_arch == "fusion_ebm_tcn" else best_w_tcn

    # --- EXP-3: Fast-Slow Weight Decoupling Ablation ---
    print(f"\n--- Exp-3 (Fast-Slow Weight Decoupling Ablation on {ablate_arch}) ---", flush=True)
    exp3_results: Dict[str, Any] = {}
    decouple_modes = [
        ("3a_Frozen_Slow_Only", False, False),
        ("3b_Slow_Inter_Only", False, True),
        ("3c_Fast_Intra_Only", True, False),
        ("3d_Full_Fast_Plus_Slow", True, True),
    ]
    for label, u_fast, u_slow in decouple_modes:
        cfg = PhysSotaConfig(
            name=label,
            arch_name=ablate_arch,
            fusion_weight_tcn=ablate_w,
            use_fast_intra=u_fast,
            use_slow_inter=u_slow,
            use_scoral=best_scoral,
            policy_name="T5_triple_oof_pid",
            threshold_overrides=dict(base_t5_global),
            source_tag=tag,
        )
        exp3_results[label] = _run_dev421_cfg(bundle, cfg, dev421, audit_meta, cache)

    # --- EXP-4: 5-Policy Thresholding Shootout (T1..T5) ---
    print(f"\n--- Exp-4 (5-Policy Thresholding Shootout T1..T5 on {ablate_arch}) ---", flush=True)
    exp4_results: Dict[str, Any] = {}
    policy_specs = [
        ("T1_prior_shot", "T1_prior_shot", {}),
        ("T2_dual_hyst", "T2_dual_hyst", {"alpha_target": 0.15}),
        ("T3_triple_phys", "T3_triple_phys", {"alpha_target": 0.15}),
        ("T4_oof_pid_band", "T4_oof_pid", {"alpha_target": 0.15, "use_regime_bands": True}),
        ("T4_oof_pid_global", "T4_oof_pid", {"alpha_target": 0.15, "use_regime_bands": False}),
        ("T5_triple_pid_band", "T5_triple_oof_pid", {"alpha_target": 0.15, "use_regime_bands": True}),
        ("T5_triple_pid_global", "T5_triple_oof_pid", {"alpha_target": 0.15, "use_regime_bands": False}),
    ]
    for label, pname, tov in policy_specs:
        cfg = PhysSotaConfig(
            name=label,
            arch_name=ablate_arch,
            fusion_weight_tcn=ablate_w,
            use_fast_intra=True,
            use_slow_inter=True,
            use_scoral=best_scoral,
            policy_name=pname,
            threshold_overrides=dict(tov),
            source_tag=tag,
        )
        exp4_results[label] = _run_dev421_cfg(bundle, cfg, dev421, audit_meta, cache)

    if best_arch == "fusion_ebm_tcn":
        for label, pname in (("Fusion_T4_global", "T4_oof_pid"), ("Fusion_T5_global", "T5_triple_oof_pid")):
            cfg = PhysSotaConfig(
                name=label,
                arch_name="fusion_ebm_tcn",
                fusion_weight_tcn=best_w_tcn,
                use_fast_intra=True,
                use_slow_inter=True,
                use_scoral=best_scoral,
                policy_name=pname,
                threshold_overrides={"alpha_target": 0.15, "use_regime_bands": False},
                source_tag=tag,
            )
            exp4_results[label] = _run_dev421_cfg(bundle, cfg, dev421, audit_meta, cache)

    study = {
        "tag": tag,
        "n_features": N_FEATURES,
        "v3_final_dev421_baseline": v3_dev,
        "exp2_arch_shootout": exp2_results,
        "exp2_winner": best_arch_label,
        "exp3_fast_slow_decoupling": exp3_results,
        "exp4_threshold_shootout": exp4_results,
        "rss_mb": _rss_mb(),
    }
    save_json(RESULTS_DIR / f"exp1_4_dev421_{tag}.json", study)
    print(f"\nSaved Exp-1..Exp-4 study to {RESULTS_DIR / f'exp1_4_dev421_{tag}.json'} (RSS={_rss_mb():.1f} MB)", flush=True)
    return study


# ---------------------------------------------------------------------------
# Stage 3: Locked Full-Stream Evaluation Across All EAST Cohorts
# ---------------------------------------------------------------------------


def stage_locked_eval(
    config_path: Path,
    *,
    round_name: str = "r1",
    include_trim: bool = True,
    include_warm_bal360: bool = True,
    capture_case_studies: bool = False,
) -> Dict[str, Any]:
    """Run frozen locked config across ALL EAST streams with SHA-256 sealed ledgers."""
    raw_cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    base_cfg = config_from_dict(raw_cfg)
    cfg_sha = base_cfg.config_sha256()

    print(
        f"\n=== Stage 3: Locked Full-Stream Evaluation [{round_name}] "
        f"name={base_cfg.name} arch={base_cfg.arch_name} policy={base_cfg.policy_name} sha={cfg_sha[:12]} ===",
        flush=True,
    )

    cache = PhysicsFeatureCache(enabled=True)
    bundle = build_or_load_source_bundle(CKPT_DIR, tag=base_cfg.source_tag, cache=cache)
    splits = load_east_splits()
    audit_meta = build_east_audit_table()
    ledger_dir = RESULTS_DIR / f"ledgers_{round_name}"
    ledger_dir.mkdir(parents=True, exist_ok=True)

    # Verify strict causality before running locked streams
    caus_res = verify_phys_sota_causality(bundle, base_cfg, splits["dev421"][:12], cache=cache)
    print(
        f"  [Pre-Lock Causality Check] cross_shot={caus_res['cross_shot_exact_match']} "
        f"intra_max_diff={caus_res['intra_shot_max_diff']:.2e} "
        f"fast_violations={caus_res['fast_hygiene_violations']}",
        flush=True,
    )

    stream_specs: List[Tuple[str, List[int], Optional[float], Optional[List[int]]]] = [
        ("dev421", splits["dev421"], None, None),
        ("balanced360", splits["balanced360"], None, None),
        ("S4_test723_cold", splits["S4_test723_cold"], None, None),
        ("S1_unseen2172", splits["S1_unseen2172"], None, None),
        ("S2_ext2593", splits["S2_ext2593"], None, None),
        ("S3_all2953", splits["S3_all2953"], None, None),
    ]
    if include_trim:
        stream_specs.append(("S1_unseen2172_trim3s", splits["S1_unseen2172"], 3.0, None))
        stream_specs.append(("S2_ext2593_trim3s", splits["S2_ext2593"], 3.0, None))
    if include_warm_bal360:
        stream_specs.append(("balanced360_warm_sup110", splits["balanced360"], None, splits["support110"]))

    results_by_stream: Dict[str, Any] = {}
    manifest_ledgers: Dict[str, Any] = {}

    for sname, sids, trim_sec, warm_ids in stream_specs:
        d = base_cfg.serialize()
        d["name"] = f"{base_cfg.name}__{sname}"
        d["trim_start_sec"] = trim_sec
        scfg = config_from_dict(d)

        # Capture interpretability traces on S1_unseen2172 if requested
        trace_shots: Optional[Set[int]] = None
        if capture_case_studies and sname == "S1_unseen2172":
            # Pick representative fast-VDE (<30ms), MHD, and slow radiative shots from S1
            vde_s = [s for s in sids if audit_meta[s]["is_disrupt"] and audit_meta[s].get("adv_time_ms") is not None and audit_meta[s]["adv_time_ms"] < 30.0 and not audit_meta[s]["is_unlisted547"]][:20]
            ge30_s = [s for s in sids if audit_meta[s]["is_disrupt"] and audit_meta[s].get("adv_time_ms") is not None and audit_meta[s]["adv_time_ms"] >= 50.0 and not audit_meta[s]["is_unlisted547"]][:20]
            safe_s = [s for s in sids if not audit_meta[s]["is_disrupt"]][100:110]
            trace_shots = set(vde_s + ge30_s + safe_s)

        eng = PhysSotaEngine(bundle, scfg, cache=cache)
        res = eng.run_stream(
            sids,
            audit_meta=audit_meta,
            warm_start_shots=warm_ids,
            ledger_stem=ledger_dir / sname,
            capture_trace_shots=trace_shots,
            progress_every=500 if len(sids) >= 1000 else 0,
        )
        # Verify SHA-256 ledger integrity immediately
        linfo = res["ledger"]
        assert linfo is not None
        verify_sealed_ledger(Path(linfo["issued_path"]), Path(linfo["scored_path"]))
        manifest_ledgers[sname] = linfo

        print("  " + compact_line(sname, res["metrics"], res["runtime"]), flush=True)
        if trim_sec is not None and res["trimmed_detectable_metrics"] is not None:
            print("  " + compact_line(f"{sname}[det>3.03]", res["trimmed_detectable_metrics"]), flush=True)
        if sname in ("dev421", "balanced360", "S1_unseen2172", "S2_ext2593", "S3_all2953", "S4_test723_cold"):
            print_subgroup_brief(res["metrics"])

        if trace_shots and res["captured_traces"]:
            trace_path = RESULTS_DIR / f"case_study_traces_{round_name}.npz"
            # Save selected traces compactly
            _save_traces(trace_path, res["captured_traces"])

        results_by_stream[sname] = {
            "config_sha256": res["config_sha256"],
            "trim_start_sec": trim_sec,
            "n_warm_shots": len(warm_ids) if warm_ids else 0,
            "metrics": res["metrics"],
            "trimmed_detectable_metrics": res["trimmed_detectable_metrics"],
            "runtime": res["runtime"],
            "ledger": linfo,
        }
        gc.collect()

    scorecard = check_sota_bar(results_by_stream)
    print(f"\n=== SOTA Bar Scorecard [{round_name}]: {scorecard['n_passed']}/{scorecard['n_total']} PASSED ===", flush=True)
    for k, chk in scorecard["checks"].items():
        mark = "PASS" if chk["passed"] else "MISS"
        val_s = "n/a" if chk["value"] is None else f"{chk['value']:.4f}"
        print(f"  [{mark}] {k:34s}: {val_s} ({chk['op']} {chk['target']:.4f})", flush=True)

    full_payload = {
        "round": round_name,
        "locked_config": base_cfg.serialize(),
        "locked_config_sha256": cfg_sha,
        "causality_check": caus_res,
        "sota_scorecard": scorecard,
        "streams": results_by_stream,
        "rss_mb": _rss_mb(),
    }
    res_sha = save_json(RESULTS_DIR / f"locked_results_{round_name}.json", full_payload)
    manifest = {
        "round": round_name,
        "locked_config_path": str(config_path),
        "locked_config_sha256": cfg_sha,
        "results_json_sha256": res_sha,
        "ledgers": manifest_ledgers,
    }
    save_json(RESULTS_DIR / f"MANIFEST_{round_name}.json", manifest)
    return full_payload


def _save_traces(path: Path, traces: Dict[int, Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {}
    arrays = {}
    for sid, tr in traces.items():
        meta[str(sid)] = {k: v for k, v in tr.items() if not isinstance(v, np.ndarray)}
        for k, v in tr.items():
            if isinstance(v, np.ndarray):
                arrays[f"s{sid}_{k}"] = v
    meta_path = path.with_suffix(".json")
    save_json(meta_path, meta)
    np.savez_compressed(path, **arrays)


# ---------------------------------------------------------------------------
# Stage 4: Quantitative Error Forensics (For Autonomous Hill-Climb)
# ---------------------------------------------------------------------------


def stage_forensics(ledger_path: Path) -> Dict[str, Any]:
    """Print detailed quantitative miss & FP taxonomy from a sealed scored ledger."""
    rows = [json.loads(ln) for ln in gzip.open(ledger_path, "rt", encoding="utf-8")]
    audit_meta = build_east_audit_table()

    misses = [r for r in rows if r["is_disrupt"] and r["outcome_kind"] in ("Miss", "Late")]
    tps = [r for r in rows if r["is_disrupt"] and r["outcome_kind"] in ("Near", "Early")]
    fps = [r for r in rows if (not r["is_disrupt"]) and r["outcome_kind"] == "FP"]
    tns = [r for r in rows if (not r["is_disrupt"]) and r["outcome_kind"] == "TN"]

    print(f"\n=== Error Forensics: {ledger_path.name} ===", flush=True)
    print(f"  TP={len(tps)} (Near={sum(r['outcome_kind']=='Near' for r in tps)}, Early={sum(r['outcome_kind']=='Early' for r in tps)}) "
          f"| Late={sum(r['outcome_kind']=='Late' for r in misses)} | Miss={sum(r['outcome_kind']=='Miss' for r in misses)} "
          f"| FP={len(fps)} | TN={len(tns)}", flush=True)

    # Miss taxonomy
    miss_by_era = Counter(r["era"] for r in misses)
    miss_by_band = Counter(r["ip_band_causal"] for r in misses)
    miss_by_adv = Counter(
        "adv_lt30" if (r.get("adv_time_ms") is not None and r["adv_time_ms"] < 30.0)
        else ("adv_ge30" if r.get("adv_time_ms") is not None else "no_adv")
        for r in misses
    )
    miss_by_prov = Counter("unlisted547" if audit_meta[int(r["shot"])]["is_unlisted547"] else "TV_TEST" for r in misses)
    near_miss_margins = [float(r["margin_peak"]) for r in misses if r.get("margin_peak", -999) > -500]
    close_misses = sum(1 for m in near_miss_margins if m > -0.5)
    print(f"  Misses by era: {dict(sorted(miss_by_era.items()))}", flush=True)
    print(f"  Misses by Ip : {dict(sorted(miss_by_band.items()))}", flush=True)
    print(f"  Misses by adv: {dict(sorted(miss_by_adv.items()))} | prov={dict(miss_by_prov)}", flush=True)
    if near_miss_margins:
        print(
            f"  Miss margin_peak: median={np.median(near_miss_margins):.3f}, p75={np.percentile(near_miss_margins, 75):.3f}, "
            f"within 0.5 of thr: {close_misses}/{len(misses)}",
            flush=True,
        )

    # FP taxonomy
    fp_by_era = Counter(r["era"] for r in fps)
    fp_by_band = Counter(r["ip_band_causal"] for r in fps)
    fp_by_branch = Counter(r.get("trigger_branch", "none") for r in fps)
    fp_by_path = Counter(r.get("dominant_pathway", "unknown") for r in fps)
    tp_by_branch = Counter(r.get("trigger_branch", "none") for r in tps)
    tp_by_path = Counter(r.get("dominant_pathway", "unknown") for r in tps)
    print(f"  FPs by era   : {dict(sorted(fp_by_era.items()))}", flush=True)
    print(f"  FPs by Ip    : {dict(sorted(fp_by_band.items()))}", flush=True)
    print(f"  FPs by branch: {dict(fp_by_branch)} | TP by branch: {dict(tp_by_branch)}", flush=True)
    print(f"  FPs by path  : {dict(fp_by_path)}", flush=True)
    print(f"  TPs by path  : {dict(tp_by_path)}", flush=True)

    return {
        "n_tp": len(tps),
        "n_miss_late": len(misses),
        "n_fp": len(fps),
        "n_tn": len(tns),
        "miss_by_era": dict(miss_by_era),
        "miss_by_band": dict(miss_by_band),
        "miss_by_adv": dict(miss_by_adv),
        "fp_by_era": dict(fp_by_era),
        "fp_by_band": dict(fp_by_band),
        "fp_by_branch": dict(fp_by_branch),
        "fp_by_path": dict(fp_by_path),
        "tp_by_branch": dict(tp_by_branch),
        "tp_by_path": dict(tp_by_path),
    }


# ---------------------------------------------------------------------------
# Stage 4B: Mandatory Cross-Tokamak Generalization Proofs (Zero Retuning!)
# ---------------------------------------------------------------------------


def stage_gen_proofs(config_path: Path, *, round_name: str = "r2_gen") -> Dict[str, Any]:
    """Run BOTH mandatory cross-tokamak generalization proofs using the EXACT locked config:

    1. Bidirectional Reverse Transfer (`EAST -> J-TEXT TEST220`, zero-cold-start, >10ms & >30ms)
       with ZERO hyperparameter changes (fitting source_scales & source model strictly on EAST!).
    2. Stripped-Diagnostic Tokamak Stress Test on EAST `balanced360` (100% masked CIII, 100% masked Bt,
       100% masked Mir_avg) with ZERO retuning!
    """
    from adaptive_transfer.data_io import read_outcome
    from phys_sota.models_fast_slow import FastSlowConfig, build_fast_slow_model, canonical_arch_name
    from phys_sota.physics_features import PATHWAY_SLICES, get_tokamak_spec

    raw_cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    base_cfg = config_from_dict(raw_cfg)
    cache = PhysicsFeatureCache(enabled=True)
    splits_east = load_east_splits()
    splits_jt = load_jtext_splits()
    audit_meta = build_east_audit_table()

    print(f"\n=== Cross-Tokamak Generalization Proofs [{round_name}] (EXACT Locked Config, Zero Retuning) ===", flush=True)

    # --- PROOF 1: Bidirectional Reverse Transfer (EAST -> J-TEXT TEST220) ---
    print("\n--- Proof 1: Bidirectional Reverse Transfer (EAST -> J-TEXT TEST220, 0-Cold-Start) ---", flush=True)
    # Use clean EAST TV/dev subset (disjoint from balanced360/TEST723, ~1,100 shots matching J-TEXT train size!)
    east_tv_all = [s for s in splits_east["tv_test_2406"] if s not in set(splits_east["S4_test723_cold"])]
    east_src_train = east_tv_all[:1100]
    east_src_val = east_tv_all[1100:1300]
    east_spec = get_tokamak_spec("EAST")
    east_scales = cache.get_or_fit_source_scales(
        east_src_train,
        source_device="EAST",
        device_spec=east_spec,
    )
    print(f"  Fitted EAST-only source scales on {len(east_src_train)} EAST shots (fp={east_scales.fingerprint()})", flush=True)

    tr_pairs = [
        (cache.extract("EAST", s, source_scales=east_scales, device_spec=east_spec), read_outcome("EAST", s))
        for s in east_src_train
    ]
    va_pairs = [
        (cache.extract("EAST", s, source_scales=east_scales, device_spec=east_spec), read_outcome("EAST", s))
        for s in east_src_val
    ]

    cname = canonical_arch_name("phys_ebm" if base_cfg.arch_name == "fusion_ebm_tcn" else base_cfg.arch_name)
    fs_ov = dict(base_cfg.fast_slow_overrides)
    fs_ov["use_global_interaction"] = base_cfg.use_global_interaction
    fs_ov["jtext_normal_rampdown_excl_ms"] = 0.0  # EAST source normals do not have J-TEXT rampdown artifact
    east_src_model = build_fast_slow_model(
        cname,
        config=FastSlowConfig(arch_name=cname, **fs_ov),
        pathway_slices=PATHWAY_SLICES,
        device_spec=east_spec,
    )
    t0 = time.perf_counter()
    fit_info = east_src_model.fit_source(tr_pairs, val_shots=va_pairs, source_spec=east_spec)
    print(f"  Trained EAST source model ({cname}) in {time.perf_counter()-t0:.1f}s (params={east_src_model.param_count})", flush=True)

    east_bundle = PhysSourceBundle(
        tag=f"east_source_{round_name}",
        source_scales=east_scales,
        models={cname: east_src_model},
        jtext_summary={"east_fit_info": fit_info},
    )

    rev_results: Dict[str, Any] = {}
    jt_test220 = splits_jt["test"]
    for dl_ms in (10.0, 30.0):
        d = base_cfg.serialize()
        d["name"] = f"reverse_EAST_to_JTEXT_TEST220_gt{int(dl_ms)}ms"
        d["arch_name"] = cname
        d["source_device"] = "EAST"
        d["target_device"] = "J-TEXT"
        d["deadline_ms"] = float(dl_ms)
        rcfg = config_from_dict(d)
        jt_spec = get_tokamak_spec("J-TEXT")
        eng = PhysSotaEngine(east_bundle, rcfg, cache=cache, target_spec=jt_spec)
        res = eng.run_stream(jt_test220, audit_meta=None)
        m = res["metrics"]
        print("  " + compact_line(f"EAST->JTEXT (> {int(dl_ms)}ms)", m, res["runtime"]), flush=True)
        rev_results[f"gt{int(dl_ms)}ms"] = {
            "metrics": m,
            "runtime": res["runtime"],
        }

    # --- PROOF 2: Stripped-Diagnostic Tokamak Stress Test (balanced360, ZERO Retuning!) ---
    print("\n--- Proof 2: Stripped-Diagnostic Tokamak Stress Test (EAST balanced360, 0-Cold-Start) ---", flush=True)
    jt_bundle = build_or_load_source_bundle(CKPT_DIR, tag=base_cfg.source_tag, cache=cache)
    bal360 = splits_east["balanced360"]
    strip_results: Dict[str, Any] = {}
    for label, mask_chs in (
        ("full_diagnostics", ()),
        ("no_CIII_100pct", ("CIII",)),
        ("no_Bt_100pct", ("Bt",)),
        ("no_Mir_avg_100pct", ("Mir",)),
    ):
        d = base_cfg.serialize()
        d["name"] = f"strip_{label}"
        d["mask_channels"] = list(mask_chs)
        scfg = config_from_dict(d)
        eng = PhysSotaEngine(jt_bundle, scfg, cache=cache)
        res = eng.run_stream(bal360, audit_meta=audit_meta)
        m = res["metrics"]
        print("  " + compact_line(f"bal360 [{label}]", m, res["runtime"]), flush=True)
        strip_results[label] = {
            "mask_channels": list(mask_chs),
            "metrics": m,
            "runtime": res["runtime"],
        }

    payload = {
        "round": round_name,
        "locked_config_sha256": base_cfg.config_sha256(),
        "reverse_EAST_to_JTEXT_TEST220": rev_results,
        "stripped_diagnostics_balanced360": strip_results,
        "rss_mb": _rss_mb(),
    }
    save_json(RESULTS_DIR / f"gen_proofs_{round_name}.json", payload)
    print(f"Saved generalization proofs to {RESULTS_DIR / f'gen_proofs_{round_name}.json'}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Stage 5: Publication Plots, Glass-Box Case Studies & SOTA_REPORT.md
# ---------------------------------------------------------------------------


def stage_plots_and_report(
    *,
    final_round: str = "r1",
    exp_tag: str = "v1",
    hillclimb_history: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Generate publication figures, glass-box physics timelines, and SOTA_REPORT.md."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    final_res = json.loads((RESULTS_DIR / f"locked_results_{final_round}.json").read_text(encoding="utf-8"))
    exp_path = RESULTS_DIR / f"exp1_4_dev421_{exp_tag}.json"
    exp_data = json.loads(exp_path.read_text(encoding="utf-8")) if exp_path.exists() else {}
    ledger_dir = RESULTS_DIR / f"ledgers_{final_round}"

    # 1. ROC & Zoomed Low-FPR [0, 0.20] Comparison vs v3_final + Published EAST SOTA
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    for sname, color in (
        ("S1_unseen2172", "#1f77b4"),
        ("S3_all2953", "#2ca02c"),
        ("balanced360", "#d62728"),
    ):
        p_new = ledger_dir / f"{sname}_scored.jsonl.gz"
        if p_new.exists():
            rows = [json.loads(ln) for ln in gzip.open(p_new, "rt")]
            y = [bool(r["is_disrupt"]) for r in rows]
            s = [float(r["timely_peak"]) for r in rows]
            fpr, tpr, _ = roc_curve(y, s)
            auc = final_res["streams"][sname]["metrics"]["timely_auroc"]
            p10 = final_res["streams"][sname]["metrics"]["pauc10_shen"]
            for ax in axes:
                ax.plot(fpr, tpr, lw=2.2, color=color, label=f"phys_sota {N_FEATURES}f {sname} (AUC={auc:.4f}, p10={p10:.3f})")
        p_old = V3_LEDGER_DIR / f"{sname}_scored.jsonl.gz"
        if p_old.exists():
            rows = [json.loads(ln) for ln in gzip.open(p_old, "rt")]
            y = [bool(r["is_disrupt"]) for r in rows]
            s = [float(r["timely_peak"]) for r in rows]
            fpr, tpr, _ = roc_curve(y, s)
            for ax in axes:
                ax.plot(fpr, tpr, lw=1.3, ls="--", color=color, alpha=0.55, label=f"v3_final 301f {sname}")

    # Plot published SOTA operating points on zoomed panel
    axes[1].scatter([0.1044], [0.8737], marker="*", s=160, c="black", zorder=6, label="Xue 2026 PhyDANet (20-shot)")
    axes[1].scatter([0.0615], [0.8588], marker="D", s=80, c="purple", zorder=6, label="Ai 2026 E-CAAD (20ms, 350sh)")
    axes[1].scatter([0.10], [0.89], marker="^", s=100, c="darkorange", zorder=6, label="Shen 2026 Case 2 (10-shot)")
    axes[1].axvline(0.20, color="red", ls=":", lw=1.2, alpha=0.8)
    axes[0].set_title(f"Full ROC: Compact {N_FEATURES}-Feat phys_sota vs 301-Feat v3_final")
    axes[1].set_title("Low-FPR Zoom [0, 0.25] vs Published EAST SOTA")
    axes[1].set_xlim(0.0, 0.25)
    axes[1].set_ylim(0.45, 1.01)
    for ax in axes:
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("Timely True Positive Rate (TPR > 30 ms)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.2, loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_pauc_comparison.png", dpi=150)
    plt.close(fig)

    # 2. 4-Panel Controlled Ablations (Exp-1..Exp-4)
    if exp_data:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150)
        # Panel A: Exp-2 Arch Shootout
        ax = axes[0, 0]
        e2 = exp_data.get("exp2_arch_shootout") or {}
        names = list(e2.keys())
        aucs = [e2[k]["metrics"]["timely_auroc"] or 0.0 for k in names]
        p10s = [e2[k]["metrics"]["pauc10_shen"] or 0.0 for k in names]
        tprs = [e2[k]["metrics"]["operational_tpr"] or 0.0 for k in names]
        x = np.arange(len(names))
        w = 0.26
        ax.bar(x - w, aucs, w, label="AUROC", color="#1f77b4")
        ax.bar(x, p10s, w, label="pAUC10 (Shen)", color="#ff7f0e")
        ax.bar(x + w, tprs, w, label="Op TPR", color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8)
        ax.set_ylim(0.4, 1.0)
        ax.set_title("Exp-2: Glass-Box Architecture Shootout (dev421)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

        # Panel B: Exp-3 Fast-Slow Decoupling
        ax = axes[0, 1]
        e3 = exp_data.get("exp3_fast_slow_decoupling") or {}
        names = list(e3.keys())
        aucs = [e3[k]["metrics"]["timely_auroc"] or 0.0 for k in names]
        tprs = [e3[k]["metrics"]["operational_tpr"] or 0.0 for k in names]
        fprs = [e3[k]["metrics"]["fpr"] or 0.0 for k in names]
        x = np.arange(len(names))
        ax.bar(x - w, aucs, w, label="AUROC", color="#1f77b4")
        ax.bar(x, tprs, w, label="Op TPR", color="#2ca02c")
        ax.bar(x + w, fprs, w, label="FPR", color="#d62728")
        ax.axhline(0.20, color="red", ls=":", lw=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.0)
        ax.set_title("Exp-3: Fast Intra-Shot vs Slow Inter-Shot Decoupling (dev421)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

        # Panel C: Exp-4 Thresholding T1..T5
        ax = axes[1, 0]
        e4 = exp_data.get("exp4_threshold_shootout") or {}
        names = list(e4.keys())
        tprs = [e4[k]["metrics"]["operational_tpr"] or 0.0 for k in names]
        fprs = [e4[k]["metrics"]["fpr"] or 0.0 for k in names]
        x = np.arange(len(names))
        ax.bar(x - 0.18, tprs, 0.36, label="Op TPR (>30 ms)", color="#2ca02c")
        ax.bar(x + 0.18, fprs, 0.36, label="FPR", color="#d62728")
        ax.axhline(0.20, color="red", ls=":", lw=1.2, label="FPR = 20% limit")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.0)
        ax.set_title("Exp-4: 5-Policy Thresholding Shootout T1..T5 (dev421)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

        # Panel D: Era-by-Era Op TPR & FPR on S3_all2953
        ax = axes[1, 1]
        s3_eras = (final_res["streams"].get("S3_all2953", {}).get("metrics", {}).get("subgroups", {}).get("by_era")) or {}
        eras = sorted(s3_eras.keys())
        etprs = [s3_eras[e]["operational_tpr"] or 0.0 for e in eras]
        efprs = [s3_eras[e]["fpr"] or 0.0 for e in eras]
        x = np.arange(len(eras))
        ax.bar(x - 0.18, etprs, 0.36, label="Op TPR (>30 ms)", color="#1f77b4")
        ax.bar(x + 0.18, efprs, 0.36, label="FPR", color="#d62728")
        ax.axhline(0.20, color="red", ls=":", lw=1.2, label="20% FPR ceiling")
        ax.set_xticks(x)
        ax.set_xticklabels(eras, fontsize=9)
        ax.set_ylim(0.0, 1.05)
        ax.set_title("Chronological Stability Across All 5 EAST Campaigns (S3_all2953)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "exp1_4_ablations.png", dpi=150)
        plt.close(fig)

    # 3. Rolling 100-Shot Chronological TPR / FPR on S3_all2953
    p_s3 = ledger_dir / "S3_all2953_scored.jsonl.gz"
    if p_s3.exists():
        rows = [json.loads(ln) for ln in gzip.open(p_s3, "rt")]
        w = 100
        xs, r_tpr, r_fpr = [], [], []
        for end in range(w, len(rows) + 1, 5):
            win = rows[end - w : end]
            d_rows = [r for r in win if r["is_disrupt"]]
            n_rows = [r for r in win if not r["is_disrupt"]]
            if len(d_rows) >= 10 and len(n_rows) >= 10:
                xs.append(end)
                r_tpr.append(sum(r["outcome_kind"] in ("Near", "Early") for r in d_rows) / len(d_rows))
                r_fpr.append(sum(r["outcome_kind"] == "FP" for r in n_rows) / len(n_rows))
        fig, ax = plt.subplots(figsize=(11, 4.2), dpi=150)
        ax.plot(xs, r_tpr, lw=2.0, color="#1f77b4", label="Rolling 100-shot Timely TPR (>30 ms)")
        ax.plot(xs, r_fpr, lw=2.0, color="#d62728", label="Rolling 100-shot FPR")
        ax.axhline(0.20, color="red", ls="--", lw=1.2, label="20% FPR bound")
        ax.axhline(0.90, color="green", ls=":", lw=1.1, label="90% TPR reference")
        ax.set_xlabel("Chronological EAST Shot Index (S3_all2953: 53k -> 96k)")
        ax.set_ylabel("Rate")
        ax.set_ylim(0.0, 1.05)
        ax.set_title(f"Chronological Rolling 100-Shot Stability ({final_res['locked_config']['name']})")
        ax.grid(alpha=0.3)
        ax.legend(loc="center right", fontsize=9)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "rolling_fpr_tpr_chronology.png", dpi=150)
        plt.close(fig)

    # 4. Glass-Box 5-Pathway + Fast-TTT Risk Timeline Case Studies
    trace_npz = RESULTS_DIR / f"case_study_traces_{final_round}.npz"
    trace_json = RESULTS_DIR / f"case_study_traces_{final_round}.json"
    if trace_npz.exists() and trace_json.exists():
        tmeta = json.loads(trace_json.read_text(encoding="utf-8"))
        tdata = np.load(trace_npz)
        # Pick 3 diverse timely disruptions: VDE (P2), MHD (P3) or Current (P1), Radiative (P4)
        timely = [
            (int(k), v) for k, v in tmeta.items()
            if v.get("is_disrupt") and v.get("outcome_kind") in ("Near", "Early") and v.get("lead_ms") is not None
        ]
        picks: List[Tuple[str, int, Dict[str, Any]]] = []
        used: Set[int] = set()
        for label, pred_fn in [
            ("Fast VDE Disruption (P2)", lambda v: (v.get("adv_time_ms") or 999) < 30.0 or v.get("dominant_pathway") == "P2_VDE"),
            ("MHD / Current Collapse (P1/P3)", lambda v: v.get("dominant_pathway") in ("P3_MHD", "P1_CurrRes")),
            ("Radiative / Hollowing (P4/P5)", lambda v: v.get("dominant_pathway") in ("P4_Rad", "P5_DensCoh", "Fast_TTT")),
        ]:
            for sid, v in timely:
                if sid not in used and pred_fn(v):
                    picks.append((label, sid, v))
                    used.add(sid)
                    break
        # Fill up to 3 if needed
        for sid, v in timely:
            if len(picks) >= 3:
                break
            if sid not in used:
                picks.append((f"Timely Disruption ({v.get('dominant_pathway')})", sid, v))
                used.add(sid)

        if picks:
            fig, axes = plt.subplots(len(picks), 1, figsize=(12, 3.6 * len(picks)), dpi=150)
            if len(picks) == 1:
                axes = [axes]
            p_colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
            for ax, (title_tag, sid, v) in zip(axes, picks):
                times = tdata[f"s{sid}_times"]
                down = float(v["down_time"])
                rel_ms = (times - down) * 1000.0
                # Zoom to last 600 ms (or around alarm + 150ms)
                alarm_rel = (float(v["alarm_time"]) - down) * 1000.0
                left_ms = min(-500.0, alarm_rel - 150.0)
                mask = rel_ms >= left_ms
                rm = rel_ms[mask]
                tot = tdata[f"s{sid}_total_logit"][mask]
                pcon = tdata[f"s{sid}_pathway_contrib"][mask]
                fcon = tdata[f"s{sid}_fast_ood_contrib"][mask]

                ax.plot(rm, tot, color="black", lw=2.3, label="Total Risk Logit q(t)")
                for j in range(5):
                    ax.plot(rm, pcon[:, j], lw=1.25, alpha=0.85, color=p_colors[j], label=ATTRIB_LABELS[j])
                ax.plot(rm, fcon, lw=1.25, ls="--", alpha=0.85, color=p_colors[5], label="Fast-TTT OOD")
                ax.axhline(v["tau_watch"], color="gold", ls=":", lw=1.2, label=f"tau_watch={v['tau_watch']:.2f}")
                ax.axhline(v["tau_warn"], color="orange", ls="--", lw=1.3, label=f"tau_warn={v['tau_warn']:.2f}")
                ax.axhline(v["tau_crit"], color="red", ls="-.", lw=1.2, label=f"tau_crit={v['tau_crit']:.2f}")
                ax.axvline(alarm_rel, color="green", lw=2.0, label=f"Alarm ({alarm_rel:.0f} ms, {v['trigger_branch']})")
                ax.axvline(-30.0, color="crimson", ls=":", lw=1.5, label="-30 ms deadline")
                ax.set_title(
                    f"EAST Shot #{sid} — {title_tag} | Dominant={v['dominant_pathway']} | "
                    f"Lead={v['lead_ms']:.0f} ms | Branch={v['trigger_branch']}"
                )
                ax.set_xlabel("Time relative to DownTime (ms)")
                ax.set_ylabel("Additive Log-Odds Contribution")
                ax.grid(alpha=0.3)
                ax.legend(ncol=5, fontsize=7.0, loc="upper left")
            fig.tight_layout()
            fig.savefig(PLOTS_DIR / "glassbox_case_studies.png", dpi=150)
            plt.close(fig)

    # 5. Write comprehensive SOTA_REPORT.md
    _write_sota_report(final_res, exp_data, final_round=final_round, hillclimb_history=hillclimb_history)
    print(f"Generated plots in {PLOTS_DIR} and report at {RESULTS_DIR / 'SOTA_REPORT.md'}", flush=True)


def _write_sota_report(
    final_res: Dict[str, Any],
    exp_data: Dict[str, Any],
    *,
    final_round: str,
    hillclimb_history: Optional[List[Dict[str, Any]]] = None,
) -> None:
    cfg = final_res["locked_config"]
    streams = final_res["streams"]
    sc = final_res["sota_scorecard"]
    v3_all = json.loads(V3_RESULTS_JSON.read_text(encoding="utf-8")) if V3_RESULTS_JSON.exists() else {}

    lines: List[str] = []
    lines.append("# Compact Physics-Prior Fast-Slow Decoupled J-TEXT → EAST Disruption Prediction: SOTA Report")
    lines.append("")
    lines.append(f"- **Final Locked Round:** `{final_round}` — **`{cfg['name']}`**")
    lines.append(f"- **Architecture / Policy:** `{cfg['arch_name']}` + `{cfg['policy_name']}` (`N_features = {N_FEATURES}` named physics features across 5 orthogonal pathways `P1..P5`, **{301.0 / N_FEATURES:.1f}× smaller** than 301-feature `v3_final`!)")
    lines.append(f"- **Locked Config SHA-256:** `{final_res['locked_config_sha256']}`")
    lines.append(f"- **Strict Causality Check:** cross-shot exact = `{final_res['causality_check']['cross_shot_exact_match']}`, intra-shot max diff = `{final_res['causality_check']['intra_shot_max_diff']:.2e}`, fast-weight hygiene violations = `{final_res['causality_check']['fast_hygiene_violations']}`")
    lines.append(f"- **SOTA Bar Scorecard:** **{sc['n_passed']} / {sc['n_total']} PASSED**")
    lines.append("")

    # Section 1: Published EAST Industry SOTA Comparison
    lines.append("## 1. Comparison vs. Published EAST Industry SOTA & 301-Feature `v3_final`")
    lines.append("")
    lines.append("| Method / Regime | EAST Supervision | Feats | Lead Rule | Cohort | Timely AUROC | `pAUC(<=10%)` (Shen) | `TPR@10%` | Op TPR / FPR |")
    lines.append("|---|---|---:|---|---|---:|---:|---:|---|")
    lines.append("| Shen et al. (2026) *PPCF* Case 1 (Native) | 1,896 EAST | 23 | `[40,500]ms` | 360 sh | 0.9740 | 0.8720 | ~95.0% | ~95% / 10% |")
    lines.append("| Zhu et al. (2021) *NF* (Multi-machine) | 20D + >1k N | ~14 | `>=30ms` | EAST test | 0.9590 | — | — | — |")
    lines.append("| Shen et al. (2026) *PPCF* Case 2 (Few-Shot) | 10 EAST D | 23 | `[40,500]ms` | 360 sh | 0.9570 | 0.8580 | ~89.0% | ~90–91% @ 20% |")
    lines.append("| Xue et al. (2026) *NF* `PhyDANet` (Few-Shot) | 20 EAST | 23 | `>=30ms` | EAST test | 0.9475 | — | — | 87.37% / 10.44% |")
    lines.append("| Shen et al. (2026) *PPCF* Case 3* (Zero-Shot EFD) | 0 clf (10 μ/σ) | 23 | `[40,500]ms` | ~2,256 sh | 0.9000 | 0.5790 | ~75.0% | ~80% @ 20% |")
    lines.append("| Ai et al. (2026) *NF* `E-CAAD` (0-Cold Chrono) | **0 upfront** | 110+ | `>=20ms` | 350 sh | — | — | — | 85.88% / 6.15% |")

    for sname in ("balanced360", "S1_unseen2172", "S2_ext2593", "S3_all2953"):
        v3_m = load_v3_baseline_metrics(sname)
        if v3_m and v3_m.get("metrics"):
            vm = v3_m["metrics"]
            r10 = (vm.get("tpr_at_fpr") or {}).get("10%", {}).get("tpr")
            lines.append(
                f"| Local `v3_final` (301-feat baseline) | **0 upfront** | 301 | **`>30ms`** | `{sname}` | "
                f"{_fmt_f4(vm.get('timely_auroc'))} | {_fmt_f4(v3_m.get('pauc10_shen'))} | {_fmt_pct(r10)} | "
                f"{_fmt_pct(vm.get('operational_tpr'))} / {_fmt_pct(vm.get('fpr'))} |"
            )
    for sname in ("balanced360", "S4_test723_cold", "S1_unseen2172", "S2_ext2593", "S3_all2953"):
        if sname not in streams:
            continue
        m = streams[sname]["metrics"]
        r10 = (m.get("tpr_at_fpr") or {}).get("10%", {}).get("tpr")
        lines.append(
            f"| **Ours `phys_sota` ({final_round})** | **0 upfront** | **{N_FEATURES}** | **`>30ms`** | **`{sname}`** | "
            f"**{_fmt_f4(m.get('timely_auroc'))}** | **{_fmt_f4(m.get('pauc10_shen'))}** | **{_fmt_pct(r10)}** | "
            f"**{_fmt_pct(m.get('operational_tpr'))} / {_fmt_pct(m.get('fpr'))}** |"
        )
    lines.append("")

    # Section 2: Full Locked Stream Table
    lines.append("## 2. Locked Full-Stream Results Across All EAST Cohorts")
    lines.append("")
    lines.append("| Stream | D / N | Op TPR (>30ms) | Near | Early | FPR | Roll100 Max FPR | AUROC | `pAUC10(Shen)` | `TPR@1/5/10/15/20%` | `mrg@20%` | Med Lead | Time |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for sname, sdata in streams.items():
        m = sdata["metrics"]
        rt = sdata["runtime"]
        taf = m.get("tpr_at_fpr") or {}
        t_str = "/".join(
            f"{100.0 * taf[k]['tpr']:.1f}" if k in taf and taf[k].get("tpr") is not None else "na"
            for k in ("1%", "5%", "10%", "15%", "20%")
        )
        mrg20 = ((m.get("margin_ranking") or {}).get("tpr_at_fpr") or {}).get("20%", {}).get("tpr")
        med = "n/a" if m.get("median_lead_ms") is None else f"{m['median_lead_ms']:.0f} ms"
        lines.append(
            f"| `{sname}` | {m['D']}/{m['N']} | **{_fmt_pct(m.get('operational_tpr'))}** | {_fmt_pct(m.get('near_tpr'))} | "
            f"{_fmt_pct(m.get('early_rate'))} | **{_fmt_pct(m.get('fpr'))}** | {_fmt_pct(m.get('rolling_100_max_fpr'))} | "
            f"{_fmt_f4(m.get('timely_auroc'))} | {_fmt_f4(m.get('pauc10_shen'))} | {t_str}% | {_fmt_pct(mrg20)} | {med} | {rt['elapsed_sec']:.1f}s |"
        )
        if sdata.get("trimmed_detectable_metrics"):
            dm = sdata["trimmed_detectable_metrics"]
            dtaf = dm.get("tpr_at_fpr") or {}
            dt_str = "/".join(
                f"{100.0 * dtaf[k]['tpr']:.1f}" if k in dtaf and dtaf[k].get("tpr") is not None else "na"
                for k in ("1%", "5%", "10%", "15%", "20%")
            )
            dmrg20 = ((dm.get("margin_ranking") or {}).get("tpr_at_fpr") or {}).get("20%", {}).get("tpr")
            dmed = "n/a" if dm.get("median_lead_ms") is None else f"{dm['median_lead_ms']:.0f} ms"
            lines.append(
                f"| `{sname} [det>3.03s]` | {dm['D']}/{dm['N']} | **{_fmt_pct(dm.get('operational_tpr'))}** | {_fmt_pct(dm.get('near_tpr'))} | "
                f"{_fmt_pct(dm.get('early_rate'))} | **{_fmt_pct(dm.get('fpr'))}** | {_fmt_pct(dm.get('rolling_100_max_fpr'))} | "
                f"{_fmt_f4(dm.get('timely_auroc'))} | {_fmt_f4(dm.get('pauc10_shen'))} | {dt_str}% | {_fmt_pct(dmrg20)} | {dmed} | — |"
            )
    lines.append("")

    # Section 3: Subgroup & Honesty Audits on S1_unseen2172 and S3_all2953
    for sname in ("S1_unseen2172", "S3_all2953", "balanced360"):
        if sname not in streams:
            continue
        m = streams[sname]["metrics"]
        lines.append(f"### Honesty & Subgroup Breakdown: `{sname}`")
        tv = (m.get("provenance_splits") or {}).get("TV_TEST_only")
        if tv:
            lines.append(
                f"- **TV/TEST-only clean cohort (`{tv['D']}D / {tv['N']}N`):** "
                f"Op TPR = **{_fmt_pct(tv.get('operational_tpr'))}**, FPR = **{_fmt_pct(tv.get('fpr'))}**, "
                f"AUROC = `{_fmt_f4(tv.get('timely_auroc'))}`, `pAUC10(Shen)` = `{_fmt_f4(tv.get('pauc10_shen'))}`."
            )
        lines.append(f"- **Trigger Branches:** `{m.get('trigger_branch_counts')}` | **TP Dominant Pathways:** `{m.get('tp_dominant_pathway_counts')}`")
        for gname in ("by_era", "by_ip_band", "by_adv_time", "by_bt_fault", "by_ciii_fault"):
            grp = (m.get("subgroups") or {}).get(gname) or {}
            if not grp:
                continue
            lines.append("")
            lines.append(f"| {gname} | D / N | Op TPR | FPR | AUROC | `pAUC10(Shen)` |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for k, v in grp.items():
                lines.append(
                    f"| `{k}` | {v['D']}/{v['N']} | {_fmt_pct(v.get('operational_tpr'))} | {_fmt_pct(v.get('fpr'))} | "
                    f"{_fmt_f4(v.get('timely_auroc'))} | {_fmt_f4(v.get('pauc10_shen'))} |"
                )
        lines.append("")

    # Section 4: Controlled Ablation Tables (Exp-1..Exp-4 strictly on dev421)
    if exp_data:
        lines.append("## 3. 4-Phase Controlled Ablation Study (Strictly on EAST `dev421`, Zero-Cold-Start)")
        lines.append("")
        for title, sec_key in (
            (f"### Exp-1 & Exp-2: Compactness ({N_FEATURES} vs 301 Feats) & Architecture Shootout", "exp2_arch_shootout"),
            ("### Exp-3: Fast Intra-Shot vs. Slow Inter-Shot Decoupling Ablation", "exp3_fast_slow_decoupling"),
            ("### Exp-4: 5-Policy Thresholding Shootout (`T1–T5`)", "exp4_threshold_shootout"),
        ):
            sec = exp_data.get(sec_key) or {}
            if not sec:
                continue
            lines.append(title)
            lines.append("")
            lines.append("| Variant | Feats | Op TPR (>30ms) | FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | `mrg@20%` | Time |")
            lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|")
            if sec_key == "exp2_arch_shootout" and exp_data.get("v3_final_dev421_baseline"):
                vb = exp_data["v3_final_dev421_baseline"]
                vm = vb.get("metrics") or {}
                vtaf = vm.get("tpr_at_fpr") or {}
                vt_s = "/".join(
                    f"{100.0 * vtaf[k]['tpr']:.1f}" if k in vtaf and vtaf[k].get("tpr") is not None else "na"
                    for k in ("10%", "15%", "20%")
                )
                vm20 = ((vm.get("margin_ranking") or {}).get("tpr_at_fpr") or {}).get("20%", {}).get("tpr")
                vsec = (vb.get("runtime") or {}).get("elapsed_sec", 0.0)
                lines.append(
                    f"| `v3_final` Baseline | 301 | {_fmt_pct(vm.get('operational_tpr'))} | {_fmt_pct(vm.get('fpr'))} | "
                    f"{_fmt_f4(vm.get('timely_auroc'))} | {_fmt_f4(vb.get('pauc10_shen'))} | {vt_s}% | {_fmt_pct(vm20)} | {vsec:.1f}s |"
                )
            for name, row in sec.items():
                m = row["metrics"]
                rt = row["runtime"]
                taf = m.get("tpr_at_fpr") or {}
                t_s = "/".join(
                    f"{100.0 * taf[k]['tpr']:.1f}" if k in taf and taf[k].get("tpr") is not None else "na"
                    for k in ("10%", "15%", "20%")
                )
                m20 = ((m.get("margin_ranking") or {}).get("tpr_at_fpr") or {}).get("20%", {}).get("tpr")
                lines.append(
                    f"| `{name}` | {N_FEATURES} | {_fmt_pct(m.get('operational_tpr'))} | {_fmt_pct(m.get('fpr'))} | "
                    f"{_fmt_f4(m.get('timely_auroc'))} | {_fmt_f4(m.get('pauc10_shen'))} | {t_s}% | {_fmt_pct(m20)} | {rt['elapsed_sec']:.1f}s |"
                )
            lines.append("")

    # Section 5: Cross-Tokamak Generalization Proofs & Anti-Overfitting Telemetry
    gen_path = RESULTS_DIR / f"gen_proofs_{final_round}.json"
    if gen_path.exists():
        gdata = json.loads(gen_path.read_text(encoding="utf-8"))
        lines.append("## 4. Cross-Tokamak Generalization Proofs & Anti-Overfitting Audit (Zero Retuning)")
        lines.append("")
        lines.append("### 4.1 Anti-Overfitting Telemetry (`train_vs_oof_auc_gap` on Periodic Target Refits)")
        lines.append("")
        lines.append("| Stream | Refits | Mean Train AUC | Mean 3-Fold OOF AUC | Mean Train-OOF Gap | Max Gap |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for sname, sdata in streams.items():
            rt = sdata["runtime"]
            lines.append(
                f"| `{sname}` | {rt.get('n_refits', 0)} | {_fmt_f4(rt.get('mean_train_auc'))} | "
                f"{_fmt_f4(rt.get('mean_oof_auc'))} | {_fmt_f4(rt.get('mean_train_vs_oof_auc_gap'))} | "
                f"{_fmt_f4(rt.get('max_train_vs_oof_auc_gap'))} |"
            )
        lines.append("")

        lines.append("### 4.2 Proof 1 — Bidirectional Reverse Transfer (`EAST -> J-TEXT TEST220`, Zero-Cold-Start, Zero Retuning)")
        lines.append("")
        lines.append("| Target Stream & Rule | D / N | Op TPR | FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|")
        for k, row in (gdata.get("reverse_EAST_to_JTEXT_TEST220") or {}).items():
            m = row["metrics"]
            taf = m.get("tpr_at_fpr") or {}
            t_s = "/".join(f"{100.0 * taf[p]['tpr']:.1f}" if p in taf and taf[p].get("tpr") is not None else "na" for p in ("10%", "15%", "20%"))
            med = "n/a" if m.get("median_lead_ms") is None else f"{m['median_lead_ms']:.0f} ms"
            lines.append(
                f"| `EAST -> J-TEXT TEST220 ({k})` | {m['D']}/{m['N']} | **{_fmt_pct(m.get('operational_tpr'))}** | "
                f"**{_fmt_pct(m.get('fpr'))}** | **{_fmt_f4(m.get('timely_auroc'))}** | {_fmt_f4(m.get('pauc10_shen'))} | {t_s}% | {med} |"
            )
        lines.append("")

        lines.append("### 4.3 Proof 2 — Stripped-Diagnostic Tokamak Stress Test (EAST `balanced360`, Zero Retuning)")
        lines.append("")
        lines.append("| Diagnostic Configuration | Op TPR (>30ms) | FPR | AUROC | `pAUC10(Shen)` | `TPR@15/20%` |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for k, row in (gdata.get("stripped_diagnostics_balanced360") or {}).items():
            m = row["metrics"]
            taf = m.get("tpr_at_fpr") or {}
            t_s = "/".join(f"{100.0 * taf[p]['tpr']:.1f}" if p in taf and taf[p].get("tpr") is not None else "na" for p in ("15%", "20%"))
            lines.append(
                f"| `{k}` | **{_fmt_pct(m.get('operational_tpr'))}** | **{_fmt_pct(m.get('fpr'))}** | "
                f"{_fmt_f4(m.get('timely_auroc'))} | {_fmt_f4(m.get('pauc10_shen'))} | {t_s}% |"
            )
        lines.append("")

    # Section 6: Hill-Climb Iteration Log
    if hillclimb_history:
        lines.append("## 5. Autonomous SOTA Hill-Climb Iteration History")
        lines.append("")
        lines.append("| Round | Upgrade Hypothesis | `S1` AUC / pAUC10 / OpTPR / FPR | `S3` AUC / OpTPR / FPR | `bal360` AUC / OpTPR / FPR | Scorecard |")
        lines.append("|---|---|---|---|---|---:|")
        for h in hillclimb_history:
            lines.append(
                f"| `{h['round']}` | {h['summary']} | {h['s1']} | {h['s3']} | {h['bal360']} | {h['scorecard']} |"
            )
        lines.append("")

    # Section 7: Artifacts & Figures
    lines.append("## 6. Glass-Box Interpretability & Sealed Verification Artifacts")
    lines.append("")
    lines.append("- **Plots:** `results/plots/roc_pauc_comparison.png`, `results/plots/exp1_4_ablations.png`, `results/plots/rolling_fpr_tpr_chronology.png`, `results/plots/glassbox_case_studies.png`")
    lines.append(f"- **Manifest & Sealed Ledgers (100% SHA-256 verified):** `results/MANIFEST_{final_round}.json`, `results/ledgers_{final_round}/`")
    lines.append("")

    (RESULTS_DIR / "SOTA_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="phys_sota 4-Phase Controlled Study & SOTA Runner")
    parser.add_argument(
        "--stage",
        required=True,
        choices=("source", "exp1_4", "locked_eval", "forensics", "gen_proofs", "plots_report"),
    )
    parser.add_argument("--tag", default="v1", help="J-TEXT source bundle tag")
    parser.add_argument("--force", action="store_true", help="Force retrain source bundle")
    parser.add_argument("--config", type=str, default=None, help="Locked config JSON for locked_eval")
    parser.add_argument("--round", dest="round_name", default="r1", help="Round name for locked_eval/plots_report")
    parser.add_argument("--ledger", type=str, default=None, help="Scored ledger .jsonl.gz for forensics")
    parser.add_argument("--no-trim", action="store_true", help="Skip trim3s streams during intermediate locked_eval")
    parser.add_argument("--capture-cases", action="store_true", help="Capture glass-box traces on S1_unseen2172")
    args = parser.parse_args()

    if args.stage == "source":
        stage_source(tag=args.tag, force=args.force)
    elif args.stage == "exp1_4":
        stage_exp1_4(tag=args.tag)
    elif args.stage == "locked_eval":
        if not args.config:
            raise ValueError("--config is required for --stage locked_eval")
        stage_locked_eval(
            Path(args.config),
            round_name=args.round_name,
            include_trim=not args.no_trim,
            capture_case_studies=args.capture_cases,
        )
    elif args.stage == "forensics":
        if not args.ledger:
            raise ValueError("--ledger is required for --stage forensics")
        stage_forensics(Path(args.ledger))
    elif args.stage == "gen_proofs":
        if not args.config:
            raise ValueError("--config is required for --stage gen_proofs")
        stage_gen_proofs(Path(args.config), round_name=args.round_name)
    elif args.stage == "plots_report":
        stage_plots_and_report(final_round=args.round_name, exp_tag=args.tag)


if __name__ == "__main__":
    main()

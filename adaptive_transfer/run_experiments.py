"""End-to-end J-TEXT -> EAST adaptive transfer experiment runner, ablations, diagnostics, and plots.

Strict scientific & anti-leakage protocol:
- J-TEXT foundation models train ONLY on J-TEXT train (1,353) / val (160) (evaluated once on test 220).
- All ablations (`A0..A5`), error inspection, and hyperparameter tuning happen EXCLUSIVELY on EAST
  `dev421` (115D/306N, strictly disjoint from TEST723 and S1_unseen2172).
- The frozen locked configuration is run ONCE on `balanced360`, `S1_unseen2172`, `S2_ext2593`,
  `S3_all2953`, `S4_test723_cold`, `t >= 3.0 s` trimmed honesty audits, and optional
  `support110`-warm-start comparison (strictly excluding `support110` from evaluation).

Usage:
    /home/dianrobot/.venvs/fusion_transfer/bin/python -m adaptive_transfer.run_experiments --stage train_source
    /home/dianrobot/.venvs/fusion_transfer/bin/python -m adaptive_transfer.run_experiments --stage ablation
    /home/dianrobot/.venvs/fusion_transfer/bin/python -m adaptive_transfer.run_experiments --stage locked_eval --config results/locked_config.json
    /home/dianrobot/.venvs/fusion_transfer/bin/python -m adaptive_transfer.run_experiments --stage plots_report
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import gc
import gzip
import json
import math
import multiprocessing as mp
import resource
import sys
import time
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure package import works whether invoked via `-m` or direct script
_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from adaptive_transfer.data_io import (
    build_east_audit_table,
    load_east_splits,
    load_jtext_splits,
)
from adaptive_transfer.features import FeatureCache
from adaptive_transfer.online_engine import (
    CausalOnlineEngine,
    EngineConfig,
    SourceBundle,
    build_or_load_source_bundle,
    verify_engine_causality,
)
from adaptive_transfer.protocol_eval import (
    classify_alarm,
    verify_sealed_ledger,
)

RESULTS_DIR = _THIS_DIR / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
LEDGER_DIR = RESULTS_DIR / "ledgers"
PLOTS_DIR = RESULTS_DIR / "plots"


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _fmt_pct(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{100.0 * v:5.2f}%"


def _fmt_f4(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(x) for x in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def _save_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_clean(payload), indent=2, allow_nan=False)
    path.write_text(text, encoding="utf-8")
    return sha256(text.encode("utf-8")).hexdigest()


def _config_from_dict(d: Dict[str, Any]) -> EngineConfig:
    valid_fields = {f.name for f in dataclasses.fields(EngineConfig)}
    clean = {}
    for k, v in d.items():
        if k not in valid_fields:
            continue
        if k == "margin_fast" and v is None:
            clean[k] = math.inf
        elif k in ("source_seeds", "source_head_weights") and isinstance(v, list):
            clean[k] = tuple(v)
        else:
            clean[k] = v
    return EngineConfig(**clean)


def _compact_metrics_line(label: str, m: Dict[str, Any]) -> str:
    r15 = m.get("tpr_at_fpr", {}).get("15%", {}).get("tpr")
    r18 = m.get("tpr_at_fpr", {}).get("18%", {}).get("tpr")
    r20 = m.get("tpr_at_fpr", {}).get("20%", {}).get("tpr")
    mrg20 = (m.get("margin_ranking") or {}).get("tpr_at_fpr", {}).get("20%", {}).get("tpr")
    med = m.get("median_lead_ms")
    med_s = "n/a" if med is None else f"{med:.0f}ms"
    return (
        f"{label:24s} | TPR={_fmt_pct(m.get('operational_tpr'))} "
        f"(Near={_fmt_pct(m.get('near_tpr'))} Early={_fmt_pct(m.get('early_rate'))}) "
        f"| FPR={_fmt_pct(m.get('fpr'))} (rollMax={_fmt_pct(m.get('rolling_100_max_fpr'))}) "
        f"| AUC={_fmt_f4(m.get('timely_auroc'))} AP={_fmt_f4(m.get('timely_ap'))} "
        f"| raw@15/18/20={_fmt_pct(r15)}/{_fmt_pct(r18)}/{_fmt_pct(r20)} "
        f"| mrg@20={_fmt_pct(mrg20)} | medLead={med_s}"
    )


def _print_subgroup_brief(m: Dict[str, Any]) -> None:
    subs = m.get("subgroups", {})
    if not subs:
        return
    for gname in ("by_era", "by_ip_band", "by_quarter", "by_bt_fault", "by_ciii_fault", "by_adv_time"):
        grp = subs.get(gname, {})
        if not grp:
            continue
        parts = []
        for k, v in grp.items():
            parts.append(
                f"{k}[D={v['D']}/N={v['N']}: TPR={_fmt_pct(v['operational_tpr'])} FPR={_fmt_pct(v['fpr'])} AUC={_fmt_f4(v['timely_auroc'])}]"
            )
        print(f"    {gname:14s}: " + " ; ".join(parts), flush=True)
    ps = m.get("provenance_splits", {})
    if ps and ps.get("TV_TEST_only"):
        tv = ps["TV_TEST_only"]
        print(
            f"    {'TV_TEST_only':14s}: D={tv['D']}/N={tv['N']} TPR={_fmt_pct(tv['operational_tpr'])} "
            f"FPR={_fmt_pct(tv['fpr'])} AUC={_fmt_f4(tv['timely_auroc'])} "
            f"raw@20={_fmt_pct(tv.get('tpr_at_fpr', {}).get('20%', {}).get('tpr'))}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Stage 1: Train / Validate / Cache J-TEXT Foundation Bundles
# ---------------------------------------------------------------------------


def stage_train_source(force: bool = False) -> Dict[str, SourceBundle]:
    print("=== Stage 1: Training / Loading J-TEXT Foundation Bundles ===", flush=True)
    cache = FeatureCache(enabled=True)
    splits = load_east_splits()

    # 1. Base multiscale-only J-TEXT source (for clean A0 ablation without dual_baseline/decaf/hl3)
    b_base = build_or_load_source_bundle(
        CKPT_DIR,
        tag="jtext_base_ms_fls",
        use_fls=True,
        include_dual_baseline=False,
        include_decaf=False,
        include_hl3=False,
        train_neural=False,
        cache=cache,
        force_retrain=force,
    )
    print(
        f"  [jtext_base_ms_fls] FLS p50={b_base.fls_stats['onset_ms_p50']:.1f}ms "
        f"(>30ms: {b_base.fls_stats['n_gt_30ms']}/{b_base.fls_stats['n_disrupt']}) | "
        f"J-TEXT val AUC={_fmt_f4(b_base.jtext_val_metrics['tabular']['timely_auroc'])} | "
        f"J-TEXT test AUC={_fmt_f4(b_base.jtext_test_metrics['tabular']['timely_auroc'])} "
        f"TPR={_fmt_pct(b_base.jtext_test_metrics['tabular']['operational_tpr'])} "
        f"FPR={_fmt_pct(b_base.jtext_test_metrics['tabular']['fpr'])}",
        flush=True,
    )

    # 2. Full physics J-TEXT source (FLS + Dual-Baseline + DECAF + HL-3 + PyTorch 200ms TCN-GRU + E-CAAD)
    b_full = build_or_load_source_bundle(
        CKPT_DIR,
        tag="jtext_full_physics_fls",
        use_fls=True,
        include_dual_baseline=True,
        include_decaf=True,
        include_hl3=True,
        train_neural=True,
        cache=cache,
        force_retrain=force,
    )
    print(
        f"  [jtext_full_physics_fls] FLS p50={b_full.fls_stats['onset_ms_p50']:.1f}ms "
        f"(>30ms: {b_full.fls_stats['n_gt_30ms']}/{b_full.fls_stats['n_disrupt']})",
        flush=True,
    )
    for mode_k in ("tabular", "hybrid"):
        if mode_k in b_full.jtext_val_metrics:
            vm = b_full.jtext_val_metrics[mode_k]
            tm = b_full.jtext_test_metrics[mode_k]
            print(
                f"    J-TEXT ({mode_k:7s}) val: AUC={_fmt_f4(vm['timely_auroc'])} "
                f"TPR={_fmt_pct(vm['operational_tpr'])} FPR={_fmt_pct(vm['fpr'])} | "
                f"test: AUC={_fmt_f4(tm['timely_auroc'])} "
                f"TPR={_fmt_pct(tm['operational_tpr'])} FPR={_fmt_pct(tm['fpr'])}",
                flush=True,
            )

    # 3. Causality self-test on 12 real dev421 shots!
    causality_cfg = EngineConfig(
        name="causality_check",
        use_neural_hybrid=bool(b_full.neural is not None and b_full.neural.fitted_),
        min_support_per_class=2,
        refit_every_early=4,
    )
    caus_res = verify_engine_causality(b_full, causality_cfg, splits["dev421"][:12], cache=cache)
    print(
        f"  [Causality Verify] cross_shot_exact={caus_res['cross_shot_exact_match']} "
        f"intra_shot_max_diff={caus_res['intra_shot_max_diff']:.2e} | RSS={_rss_mb():.1f} MB",
        flush=True,
    )

    summary = {
        "jtext_splits": {k: len(v) for k, v in load_jtext_splits().items()},
        "jtext_base_ms_fls": {
            "fls_stats": b_base.fls_stats,
            "val": b_base.jtext_val_metrics,
            "test": b_base.jtext_test_metrics,
        },
        "jtext_full_physics_fls": {
            "fls_stats": b_full.fls_stats,
            "val": b_full.jtext_val_metrics,
            "test": b_full.jtext_test_metrics,
            "neural_summary": b_full.neural.train_summary_ if b_full.neural is not None else None,
        },
        "causality_check": caus_res,
        "rss_mb": _rss_mb(),
    }
    _save_json(RESULTS_DIR / "source_jtext_summary.json", summary)
    return {"base": b_base, "full": b_full}


# ---------------------------------------------------------------------------
# Stage 2: Disciplined Ablation Ladder A0..A5 Strictly on dev421
# ---------------------------------------------------------------------------


def build_ablation_configs() -> List[Tuple[str, EngineConfig]]:
    """Return ordered A0..A5 ablation ladder configs paired with source bundle tag ('base' or 'full')."""
    # Common baseline threshold for A0..A4 so A5 isolates recalibration + regime PID + hysteresis cleanly!
    base_thresh = dict(
        use_version_recal=False,
        use_regime_pid=False,
        alpha_target=0.15,
        alarm_mode="envelope",
        ewma_tau_ms=0.0,
        persist_m=2,
        persist_n=2,
        delta_hyst=0.0,
        margin_fast=math.inf,
    )
    return [
        # A0: J-TEXT Source Only (FLS + Shen-clean multiscale features, zero-shot EAST, no align update)
        (
            "base",
            EngineConfig(
                name="A0_source_only",
                use_fls=True,
                use_align=False,
                include_dual_baseline=False,
                include_decaf=False,
                include_hl3=False,
                use_intra_fast=False,
                use_target_refit=False,
                use_scoral=False,
                use_episodic_mem=False,
                use_proto_mem=False,
                use_per_shot_corr=False,
                use_neural_hybrid=False,
                **base_thresh,
            ),
        ),
        # A0b: J-TEXT Source + Tier-1 Unlabeled Alignment ONLY (isolates alignment value before new features)
        (
            "base",
            EngineConfig(
                name="A0b_source_aligned",
                use_fls=True,
                use_align=True,
                include_dual_baseline=False,
                include_decaf=False,
                include_hl3=False,
                use_intra_fast=False,
                use_target_refit=False,
                use_scoral=False,
                use_episodic_mem=False,
                use_proto_mem=False,
                use_per_shot_corr=False,
                use_neural_hybrid=False,
                **base_thresh,
            ),
        ),
        # A1: A0 + Tier-1 Alignment + Dual-Baseline & DECAF/HL-3 + Ephemeral Intra-Shot Fast Adapter
        (
            "full",
            EngineConfig(
                name="A1_align_phys_intra",
                use_fls=True,
                use_align=True,
                include_dual_baseline=True,
                include_decaf=True,
                include_hl3=True,
                use_intra_fast=True,
                use_target_refit=False,
                use_scoral=False,
                use_episodic_mem=False,
                use_proto_mem=False,
                use_per_shot_corr=False,
                use_neural_hybrid=False,
                **base_thresh,
            ),
        ),
        # A2: A1 + Inter-Shot S-CORAL + Adaptive-Capacity Recency-Weighted Target Refit + Hard-Neg Mining
        (
            "full",
            EngineConfig(
                name="A2_scoral_target_refit",
                use_fls=True,
                use_align=True,
                include_dual_baseline=True,
                include_decaf=True,
                include_hl3=True,
                use_intra_fast=True,
                use_target_refit=True,
                use_scoral=True,
                use_episodic_mem=False,
                use_proto_mem=False,
                use_per_shot_corr=False,
                use_neural_hybrid=False,
                **base_thresh,
            ),
        ),
        # A3: A2 + Long-Term Stratified Episodic Memory + Prototype Memory + Per-Shot Error Corrector
        (
            "full",
            EngineConfig(
                name="A3_episodic_proto_corr",
                use_fls=True,
                use_align=True,
                include_dual_baseline=True,
                include_decaf=True,
                include_hl3=True,
                use_intra_fast=True,
                use_target_refit=True,
                use_scoral=True,
                use_episodic_mem=True,
                use_proto_mem=True,
                use_per_shot_corr=True,
                use_neural_hybrid=False,
                **base_thresh,
            ),
        ),
        # A4: A3 + PyTorch 200ms Causal TCN-GRU & E-CAAD Autoencoder Neural Hybrid Fusion
        (
            "full",
            EngineConfig(
                name="A4_neural_hybrid",
                use_fls=True,
                use_align=True,
                include_dual_baseline=True,
                include_decaf=True,
                include_hl3=True,
                use_intra_fast=True,
                use_target_refit=True,
                use_scoral=True,
                use_episodic_mem=True,
                use_proto_mem=True,
                use_per_shot_corr=True,
                use_neural_hybrid=True,
                use_ecaad_online=False,
                **base_thresh,
            ),
        ),
        # A5_tab: A3 (tabular-only) + Version-Consistent Recalibration + Regime Conformal PID + Persistence/Fast-Escape
        (
            "full",
            EngineConfig(
                name="A5_tab_recal_pid",
                use_fls=True,
                use_align=True,
                include_dual_baseline=True,
                include_decaf=True,
                include_hl3=True,
                use_intra_fast=True,
                use_target_refit=True,
                use_scoral=True,
                use_episodic_mem=True,
                use_proto_mem=True,
                use_per_shot_corr=True,
                use_neural_hybrid=False,
                use_version_recal=True,
                use_regime_pid=True,
                alpha_target=0.15,
                alarm_mode="envelope",
                ewma_tau_ms=10.0,
                persist_m=2,
                persist_n=3,
                margin_fast=1.8,
            ),
        ),
        # A5_hyb: A4 (neural hybrid) + Version-Consistent Recalibration + Regime Conformal PID + Persistence/Fast-Escape
        (
            "full",
            EngineConfig(
                name="A5_hyb_recal_pid",
                use_fls=True,
                use_align=True,
                include_dual_baseline=True,
                include_decaf=True,
                include_hl3=True,
                use_intra_fast=True,
                use_target_refit=True,
                use_scoral=True,
                use_episodic_mem=True,
                use_proto_mem=True,
                use_per_shot_corr=True,
                use_neural_hybrid=True,
                use_ecaad_online=False,
                use_version_recal=True,
                use_regime_pid=True,
                alpha_target=0.15,
                alarm_mode="envelope",
                ewma_tau_ms=10.0,
                persist_m=2,
                persist_n=3,
                margin_fast=1.8,
            ),
        ),
    ]


def _diagnose_errors(scored_records: Sequence[Dict[str, Any]], audit_meta: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize exact Miss/Late and FP failure modes on dev421 for data-driven iteration."""
    fps = [r for r in scored_records if r["outcome_kind"] == "FP"]
    misses = [r for r in scored_records if r["outcome_kind"] in ("Miss", "Late")]

    def _breakdown(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        by_era: Dict[str, int] = {}
        by_band: Dict[str, int] = {}
        by_q: Dict[str, int] = {}
        bt_f = ciii_f = adv_lt30 = adv_ge30 = 0
        for r in rows:
            m = audit_meta.get(int(r["shot"]), {})
            by_era[m.get("era", "?")] = by_era.get(m.get("era", "?"), 0) + 1
            by_band[m.get("ip_band", "?")] = by_band.get(m.get("ip_band", "?"), 0) + 1
            by_q[m.get("quarter", "?")] = by_q.get(m.get("quarter", "?"), 0) + 1
            bt_f += int(bool(m.get("bt_fault")))
            ciii_f += int(bool(m.get("ciii_fault")))
            a = m.get("adv_time_ms")
            if a is not None:
                if float(a) < 30.0:
                    adv_lt30 += 1
                else:
                    adv_ge30 += 1
        return {
            "count": len(rows),
            "by_era": dict(sorted(by_era.items())),
            "by_ip_band": dict(sorted(by_band.items())),
            "by_quarter": dict(sorted(by_q.items())),
            "bt_fault": bt_f,
            "ciii_fault": ciii_f,
            "adv_lt30": adv_lt30,
            "adv_ge30": adv_ge30,
        }

    # Startup vs flat-top FP timing
    fp_early_100ms = 0
    for r in fps:
        m = audit_meta.get(int(r["shot"]), {})
        st = m.get("start_time")
        at = r.get("alarm_time")
        if st is not None and at is not None and (float(at) - float(st)) < 0.15:
            fp_early_100ms += 1

    return {
        "fp_summary": {**_breakdown(fps), "fp_within_150ms_of_start": fp_early_100ms},
        "fn_late_summary": _breakdown(misses),
        "worst_fn_shots": [
            {
                "shot": r["shot"],
                "kind": r["outcome_kind"],
                "era": r["era"],
                "band": r["ip_band_causal"],
                "adv_ms": r["adv_time_ms"],
                "margin": r["margin_peak"],
                "lead_ms": r["lead_ms"],
            }
            for r in sorted(misses, key=lambda x: float(x["margin_peak"]))[:15]
        ],
        "worst_fp_shots": [
            {
                "shot": r["shot"],
                "era": r["era"],
                "band": r["ip_band_causal"],
                "margin": r["margin_peak"],
                "alarm_time": r["alarm_time"],
                "start_time": audit_meta.get(int(r["shot"]), {}).get("start_time"),
            }
            for r in sorted(fps, key=lambda x: -float(x["margin_peak"]))[:15]
        ],
    }


def stage_ablation() -> Dict[str, Any]:
    print("=== Stage 2: Disciplined Ablation Ladder (A0..A5) on dev421 (115D/306N) ===", flush=True)
    bundles = stage_train_source(force=False)
    cache = FeatureCache(enabled=True)
    splits = load_east_splits()
    audit_meta = build_east_audit_table()
    dev421 = splits["dev421"]

    results: Dict[str, Any] = {}
    for btag, cfg in build_ablation_configs():
        eng = CausalOnlineEngine(bundles[btag], cfg, cache=cache)
        res = eng.run_stream(dev421, audit_meta=audit_meta)
        m = res["metrics"]
        diag = _diagnose_errors(res["scored_records"], audit_meta)
        print(_compact_metrics_line(cfg.name, m) + f" | {res['runtime']['elapsed_sec']:.1f}s", flush=True)
        _print_subgroup_brief(m)
        results[cfg.name] = {
            "bundle_tag": btag,
            "config": res["config"],
            "config_sha256": res["config_sha256"],
            "metrics": m,
            "runtime": res["runtime"],
            "diagnostics": diag,
        }
        del eng, res
        gc.collect()

    out_path = RESULTS_DIR / "ablation_dev421.json"
    _save_json(out_path, {"stream": "dev421", "n_shots": len(dev421), "runs": results, "rss_mb": _rss_mb()})
    print(f"Saved dev421 ablation results to {out_path} (RSS={_rss_mb():.1f} MB)", flush=True)
    return results


# ---------------------------------------------------------------------------
# Stage 3: Locked Final Evaluation Across ALL Streams + Honesty Audits
# ---------------------------------------------------------------------------


def _run_locked_stream_worker(task: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    key = task["key"]
    cfg_dict = dict(task["cfg_dict"])
    run_cfg = _config_from_dict(cfg_dict)
    run_cfg = dataclasses.replace(
        run_cfg,
        name=f"{run_cfg.name}__{key}",
        trim_start_sec=task["trim"],
    )
    cache = FeatureCache(enabled=True)
    audit_meta = build_east_audit_table()
    btag = task["bundle_tag"]
    tag = "jtext_full_physics_fls" if btag == "full" else "jtext_base_ms_fls"
    bundle = build_or_load_source_bundle(CKPT_DIR, tag=tag, cache=cache, force_retrain=False)
    stem = LEDGER_DIR / key
    eng = CausalOnlineEngine(bundle, run_cfg, cache=cache)
    res = eng.run_stream(
        task["shots"],
        audit_meta=audit_meta,
        warm_start_shots=task["warm"],
        ledger_stem=stem,
        progress_every=500,
    )
    assert res["ledger"] is not None
    ok_ledger = verify_sealed_ledger(
        Path(res["ledger"]["issued_path"]), Path(res["ledger"]["scored_path"])
    )
    assert ok_ledger, f"Ledger verification failed for {key}"
    entry = {
        "config_sha256": res["config_sha256"],
        "trim_start_sec": task["trim"],
        "n_warm_shots": len(task["warm"] or []),
        "metrics": res["metrics"],
        "trimmed_detectable_metrics": res["trimmed_detectable_metrics"],
        "runtime": res["runtime"],
        "ledger": res["ledger"],
        "ledger_verified": bool(ok_ledger),
    }
    del eng, res, bundle
    gc.collect()
    return key, entry


def stage_locked_eval(
    config_path: Path,
    bundle_tag: str = "full",
    run_warm: bool = True,
    workers: int = 1,
    resume: bool = True,
) -> Dict[str, Any]:
    print(f"=== Stage 3: Locked Final Evaluation using {config_path} (workers={workers}) ===", flush=True)
    raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    cfg_dict = raw_cfg.get("config", raw_cfg)
    locked_cfg = _config_from_dict(cfg_dict)
    cfg_hash = locked_cfg.config_sha256()
    print(f"  Locked config: name={locked_cfg.name} sha256={cfg_hash}", flush=True)

    # Ensure source bundles & audit table exist before spawning workers
    bundles = stage_train_source(force=False)
    del bundles
    gc.collect()
    splits = load_east_splits()
    build_east_audit_table()

    # Exact streams required by brief (all strictly chronological zero-cold-start, plus trimmed & warm-start audits)
    stream_plan: List[Dict[str, Any]] = [
        {"key": "dev421", "shots": splits["dev421"], "trim": None, "warm": None},
        {"key": "balanced360", "shots": splits["balanced360"], "trim": None, "warm": None},
        {"key": "S4_test723_cold", "shots": splits["S4_test723_cold"], "trim": None, "warm": None},
        {"key": "S1_unseen2172", "shots": splits["S1_unseen2172"], "trim": None, "warm": None},
        {"key": "S2_ext2593", "shots": splits["S2_ext2593"], "trim": None, "warm": None},
        {"key": "S3_all2953", "shots": splits["S3_all2953"], "trim": None, "warm": None},
        # Strict t >= 3.0 s anti-leakage trimmed audits!
        {"key": "S1_unseen2172_trim3s", "shots": splits["S1_unseen2172"], "trim": 3.0, "warm": None},
        {"key": "S2_ext2593_trim3s", "shots": splits["S2_ext2593"], "trim": 3.0, "warm": None},
    ]

    if run_warm:
        sup110 = splits["support110"]
        stream_plan.append(
            {"key": "S2_ext2593_no_sup110_warm", "shots": splits["S2_ext2593_no_sup110"], "trim": None, "warm": sup110}
        )
        if set(sup110).isdisjoint(set(splits["balanced360"])):
            stream_plan.append(
                {"key": "balanced360_warm_sup110", "shots": splits["balanced360"], "trim": None, "warm": sup110}
            )
        else:
            bal_disj = [s for s in splits["balanced360"] if s not in set(sup110)]
            stream_plan.append(
                {"key": "balanced360_no_sup110_warm", "shots": bal_disj, "trim": None, "warm": sup110}
            )

    all_out: Dict[str, Any] = {}
    manifest_entries: Dict[str, Any] = {}
    final_path = RESULTS_DIR / "locked_final_results.json"
    if resume and final_path.exists():
        prev = json.loads(final_path.read_text(encoding="utf-8"))
        if prev.get("locked_config_sha256") == cfg_hash:
            all_out = dict(prev.get("streams", {}))
            for k, v in all_out.items():
                if v.get("ledger"):
                    manifest_entries[k] = v["ledger"]
            print(f"  Resuming with {len(all_out)} already-completed streams: {sorted(all_out.keys())}", flush=True)

    pending_tasks: List[Dict[str, Any]] = []
    for item in stream_plan:
        if item["key"] in all_out:
            continue
        pending_tasks.append(
            {
                "key": item["key"],
                "shots": item["shots"],
                "trim": item["trim"],
                "warm": item["warm"],
                "cfg_dict": locked_cfg.serialize(),
                "bundle_tag": bundle_tag,
            }
        )

    def _record_done(key: str, entry: Dict[str, Any]) -> None:
        m = entry["metrics"]
        print(
            "\n" + _compact_metrics_line(key, m) + f" | {entry['runtime']['elapsed_sec']:.1f}s | RSS={_rss_mb():.0f}MB",
            flush=True,
        )
        _print_subgroup_brief(m)
        if entry.get("trimmed_detectable_metrics") is not None:
            td = entry["trimmed_detectable_metrics"]
            print(_compact_metrics_line(f"{key}[det>3.03s]", td), flush=True)
        all_out[key] = entry
        manifest_entries[key] = entry["ledger"]
        ordered_streams = {item["key"]: all_out[item["key"]] for item in stream_plan if item["key"] in all_out}
        _save_json(
            final_path,
            {
                "locked_config": locked_cfg.serialize(),
                "locked_config_sha256": cfg_hash,
                "bundle_tag": bundle_tag,
                "streams": ordered_streams,
                "peak_rss_mb": _rss_mb(),
            },
        )

    if workers > 1 and len(pending_tasks) > 1:
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
            futs = [ex.submit(_run_locked_stream_worker, t) for t in pending_tasks]
            for fut in concurrent.futures.as_completed(futs):
                k, entry = fut.result()
                _record_done(k, entry)
    else:
        for t in pending_tasks:
            k, entry = _run_locked_stream_worker(t)
            _record_done(k, entry)

    ordered_streams = {item["key"]: all_out[item["key"]] for item in stream_plan if item["key"] in all_out}
    ordered_manifest = {item["key"]: manifest_entries[item["key"]] for item in stream_plan if item["key"] in manifest_entries}
    final_payload = {
        "locked_config": locked_cfg.serialize(),
        "locked_config_sha256": cfg_hash,
        "bundle_tag": bundle_tag,
        "streams": ordered_streams,
        "peak_rss_mb": _rss_mb(),
    }
    res_sha = _save_json(final_path, final_payload)
    manifest = {
        "locked_config_path": str(config_path),
        "locked_config_sha256": cfg_hash,
        "locked_final_results_sha256": res_sha,
        "ledgers": ordered_manifest,
    }
    _save_json(RESULTS_DIR / "MANIFEST.json", manifest)
    print(f"\nSaved locked_final_results.json & MANIFEST.json (peak RSS={_rss_mb():.1f} MB)", flush=True)
    return final_payload


# ---------------------------------------------------------------------------
# Stage 4: Diagnostic Plots & Honest Markdown Summary Report
# ---------------------------------------------------------------------------


def _load_scored_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def stage_plots_and_report() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    print("=== Stage 4: Generating Diagnostic Plots & EXPERIMENT_REPORT.md ===", flush=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    final_path = RESULTS_DIR / "locked_final_results.json"
    ablation_path = RESULTS_DIR / "ablation_dev421.json"
    baseline_path = RESULTS_DIR / "baseline_cand17_audit.json"
    source_path = RESULTS_DIR / "source_jtext_summary.json"

    final_data = json.loads(final_path.read_text(encoding="utf-8"))
    ablation_data = json.loads(ablation_path.read_text(encoding="utf-8")) if ablation_path.exists() else None
    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None
    source_data = json.loads(source_path.read_text(encoding="utf-8")) if source_path.exists() else None

    streams = final_data["streams"]

    # --- Plot 1: Timely ROC Curves across Locked Streams ---
    fig, ax = plt.subplots(figsize=(7.5, 6.0), dpi=150)
    plot_keys = [
        ("balanced360", "balanced360 (180D/180N)", "#1f77b4"),
        ("S1_unseen2172", "S1_unseen2172 (903D/1269N)", "#d62728"),
        ("S2_ext2593", "S2_ext2593 (1018D/1575N)", "#2ca02c"),
        ("S3_all2953", "S3_all2953 (1198D/1755N)", "#9467bd"),
        ("S4_test723_cold", "S4_test723_cold (191D/532N)", "#ff7f0e"),
    ]
    for k, label, color in plot_keys:
        if k not in streams:
            continue
        scored_p = Path(streams[k]["ledger"]["scored_path"])
        rows = _load_scored_jsonl(scored_p)
        y = np.array([bool(r["is_disrupt"]) for r in rows], dtype=int)
        z = np.array([float(r["margin_peak"]) for r in rows], dtype=np.float64)
        fpr_c, tpr_c, _ = roc_curve(y, z)
        m = streams[k]["metrics"]
        ax.plot(fpr_c, tpr_c, lw=2.0, color=color, label=f"{label} (AUC={m['timely_auroc']:.4f})")
        # Mark actual causal operating point!
        ax.scatter([m["fpr"]], [m["operational_tpr"]], color=color, edgecolor="black", s=55, zorder=5)

    ax.axvline(0.20, color="gray", ls="--", lw=1.2, label="FPR = 0.20 limit")
    ax.axhline(0.90, color="black", ls=":", lw=1.2, label="TPR = 0.90 target")
    ax.set_xlim(0.0, 0.40)
    ax.set_ylim(0.50, 1.01)
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("Operational Timely TPR (lead > 30 ms)")
    ax.set_title("Locked Strictly Causal Margin-ROC & Operating Points (Zero-Cold-Start)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_curves.png")
    plt.close(fig)

    # --- Plot 2: Rolling 100-Shot Chronological TPR & FPR across S3_all2953 (with Era Boundaries) ---
    if "S3_all2953" in streams:
        rows = _load_scored_jsonl(Path(streams["S3_all2953"]["ledger"]["scored_path"]))
        w = 100
        xs, roll_tpr, roll_fpr = [], [], []
        era_bounds = []
        prev_era = None
        for idx, r in enumerate(rows):
            if r["era"] != prev_era:
                era_bounds.append((idx, r["era"]))
                prev_era = r["era"]
            if idx + 1 >= w:
                win = rows[idx + 1 - w : idx + 1]
                d_w = sum(1 for x in win if x["is_disrupt"])
                tp_w = sum(1 for x in win if x["outcome_kind"] in ("Near", "Early"))
                n_w = sum(1 for x in win if not x["is_disrupt"])
                fp_w = sum(1 for x in win if x["outcome_kind"] == "FP")
                xs.append(idx + 1)
                roll_tpr.append(tp_w / d_w if d_w >= 8 else np.nan)
                roll_fpr.append(fp_w / n_w if n_w >= 8 else np.nan)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, dpi=150)
        ax1.plot(xs, roll_tpr, color="#1f77b4", lw=1.6, label="Rolling 100-shot Timely TPR")
        ax1.axhline(0.90, color="green", ls="--", lw=1.1, label="Target 0.90")
        ax1.set_ylabel("Timely TPR (>30 ms)")
        ax1.set_ylim(0.45, 1.02)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="lower right")
        ax1.set_title("Chronological Stability Across All 2,953 EAST Shots (S3_all2953, Zero-Cold-Start)")

        ax2.plot(xs, roll_fpr, color="#d62728", lw=1.6, label="Rolling 100-shot FPR")
        ax2.axhline(0.20, color="black", ls="--", lw=1.1, label="Limit 0.20")
        ax2.set_ylabel("FPR")
        ax2.set_xlabel("Chronological EAST Shot Rank")
        ax2.set_ylim(0.0, 0.40)
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="upper right")

        for b_idx, b_era in era_bounds:
            for ax_i in (ax1, ax2):
                ax_i.axvline(b_idx, color="gray", ls=":", lw=0.9, alpha=0.7)
            ax1.text(b_idx + 15, 0.50, b_era, fontsize=9, fontweight="bold", color="#333333")
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "rolling_100shot_tpr_fpr.png")
        plt.close(fig)

    # --- Plot 3: Lead-Time CDF on S1_unseen2172 & balanced360 ---
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150)
    for k, label, color in [
        ("balanced360", "balanced360", "#1f77b4"),
        ("S1_unseen2172", "S1_unseen2172", "#d62728"),
        ("S3_all2953", "S3_all2953", "#2ca02c"),
        ("S4_test723_cold", "S4_test723_cold", "#ff7f0e"),
    ]:
        if k not in streams:
            continue
        rows = _load_scored_jsonl(Path(streams[k]["ledger"]["scored_path"]))
        leads = sorted(
            float(r["lead_ms"])
            for r in rows
            if r["outcome_kind"] in ("Near", "Early") and r.get("lead_ms") is not None
        )
        if not leads:
            continue
        ys = np.arange(1, len(leads) + 1) / float(len(leads))
        ax.plot(leads, ys, lw=2.0, color=color, label=f"{label} (med={np.median(leads):.0f} ms)")
    ax.axvline(30.0, color="black", ls="--", lw=1.1, label="30 ms deadline")
    ax.axvline(3000.0, color="gray", ls=":", lw=1.1, label="3000 ms Near/Early boundary")
    ax.set_xscale("log")
    ax.set_xlim(25.0, 20000.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Warning Lead Time (ms, log scale)")
    ax.set_ylabel("Cumulative Fraction of Timely Alarms")
    ax.set_title("Timely Warning Lead-Time CDF")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "lead_time_cdf.png")
    plt.close(fig)

    # --- Plot 4: dev421 Ablation Ladder ---
    if ablation_data is not None:
        runs = ablation_data["runs"]
        names = list(runs.keys())
        tprs = [100.0 * (runs[n]["metrics"]["operational_tpr"] or 0.0) for n in names]
        fprs = [100.0 * (runs[n]["metrics"]["fpr"] or 0.0) for n in names]
        aucs = [100.0 * (runs[n]["metrics"]["timely_auroc"] or 0.0) for n in names]

        x = np.arange(len(names))
        w_bar = 0.27
        fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
        ax.bar(x - w_bar, tprs, width=w_bar, label="Operational TPR (%)", color="#1f77b4")
        ax.bar(x, fprs, width=w_bar, label="FPR (%)", color="#d62728")
        ax.bar(x + w_bar, aucs, width=w_bar, label="Timely AUROC (%)", color="#2ca02c")
        ax.axhline(20.0, color="#d62728", ls="--", lw=1.0, alpha=0.7)
        ax.axhline(90.0, color="#1f77b4", ls=":", lw=1.0, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0, 105)
        ax.set_title("dev421 (115D/306N) Strictly Causal Ablation Ladder (A0 -> A5)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "ablation_ladder.png")
        plt.close(fig)

    # --- Build Comprehensive Honest Markdown Report ---
    lines: List[str] = []
    lines.append("# J-TEXT → EAST Adaptive Disruption Transfer: Experimental Report\n")
    lines.append(f"- **Locked Config Name:** `{final_data['locked_config']['name']}`")
    lines.append(f"- **Locked Config SHA-256:** `{final_data['locked_config_sha256']}`")
    lines.append(f"- **Peak Host RSS:** `{final_data['peak_rss_mb']:.1f} MB`")
    lines.append("- **Protocol:** Strict `predict -> seal -> reveal -> update`, exact `Decimal > 30 ms` lead time, zero tuning on `S1_unseen2172 / S2_ext2593 / S3_all2953`.\n")

    if source_data is not None:
        lines.append("## 1. J-TEXT Source Foundation Validation\n")
        fp = source_data["jtext_full_physics_fls"]
        lines.append(
            f"- **FLS Onset Detection:** p25={fp['fls_stats']['onset_ms_p25']:.1f} ms, "
            f"p50={fp['fls_stats']['onset_ms_p50']:.1f} ms, p75={fp['fls_stats']['onset_ms_p75']:.1f} ms "
            f"(`>30 ms`: {fp['fls_stats']['n_gt_30ms']}/{fp['fls_stats']['n_disrupt']} disruptions)."
        )
        for mk in ("tabular", "hybrid"):
            if mk in fp["test"]:
                vm, tm = fp["val"][mk], fp["test"][mk]
                lines.append(
                    f"- **J-TEXT `{mk}`:** Val AUROC `{vm['timely_auroc']:.4f}` (TPR `{100*vm['operational_tpr']:.2f}%` @ FPR `{100*vm['fpr']:.2f}%`) | "
                    f"Test AUROC `{tm['timely_auroc']:.4f}` (TPR `{100*tm['operational_tpr']:.2f}%` @ FPR `{100*tm['fpr']:.2f}%`)."
                )
        lines.append(
            f"- **Causality Self-Test:** cross-shot exact match = `{source_data['causality_check']['cross_shot_exact_match']}`, "
            f"intra-shot max truncation diff = `{source_data['causality_check']['intra_shot_max_diff']:.2e}`.\n"
        )

    if ablation_data is not None:
        lines.append("## 2. Disciplined Ablation Ladder on `dev421` (`115D / 306N`, Zero-Cold-Start)\n")
        lines.append("| Rung | Op TPR (>30ms) | Near TPR | Early >3s | FPR | Roll100 Max FPR | Timely AUROC | Timely AP | raw@20% | mrg@20% | Med Lead |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rname, rval in ablation_data["runs"].items():
            m = rval["metrics"]
            r20 = m.get("tpr_at_fpr", {}).get("20%", {}).get("tpr")
            m20 = (m.get("margin_ranking") or {}).get("tpr_at_fpr", {}).get("20%", {}).get("tpr")
            med = f"{m['median_lead_ms']:.0f} ms" if m.get("median_lead_ms") is not None else "n/a"
            lines.append(
                f"| `{rname}` | {_fmt_pct(m['operational_tpr'])} | {_fmt_pct(m['near_tpr'])} | "
                f"{_fmt_pct(m['early_rate'])} | {_fmt_pct(m['fpr'])} | {_fmt_pct(m['rolling_100_max_fpr'])} | "
                f"{_fmt_f4(m['timely_auroc'])} | {_fmt_f4(m['timely_ap'])} | {_fmt_pct(r20)} | {_fmt_pct(m20)} | {med} |"
            )
        lines.append("")

    lines.append("## 3. Locked Evaluation Across All EAST Streams\n")
    lines.append("| Stream | D / N | Op TPR (>30ms) | Near (30-3000ms) | Early (>3s) | FPR | Roll100 Max FPR | Timely AUROC | Timely AP | raw@20% | mrg@20% | Med Lead | Time |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, sval in streams.items():
        m = sval["metrics"]
        r20 = m.get("tpr_at_fpr", {}).get("20%", {}).get("tpr")
        m20 = (m.get("margin_ranking") or {}).get("tpr_at_fpr", {}).get("20%", {}).get("tpr")
        med = f"{m['median_lead_ms']:.0f} ms" if m.get("median_lead_ms") is not None else "n/a"
        lines.append(
            f"| `{k}` | {m['D']}/{m['N']} | **{_fmt_pct(m['operational_tpr'])}** | {_fmt_pct(m['near_tpr'])} | "
            f"{_fmt_pct(m['early_rate'])} | **{_fmt_pct(m['fpr'])}** | {_fmt_pct(m['rolling_100_max_fpr'])} | "
            f"{_fmt_f4(m['timely_auroc'])} | {_fmt_f4(m['timely_ap'])} | {_fmt_pct(r20)} | {_fmt_pct(m20)} | "
            f"{med} | {sval['runtime']['elapsed_sec']:.1f}s |"
        )
        if sval.get("trimmed_detectable_metrics") is not None:
            td = sval["trimmed_detectable_metrics"]
            td_r20 = td.get("tpr_at_fpr", {}).get("20%", {}).get("tpr")
            td_m20 = (td.get("margin_ranking") or {}).get("tpr_at_fpr", {}).get("20%", {}).get("tpr")
            td_med = f"{td['median_lead_ms']:.0f} ms" if td.get("median_lead_ms") is not None else "n/a"
            lines.append(
                f"| `{k} [det>3.03s]` | {td['D']}/{td['N']} | **{_fmt_pct(td['operational_tpr'])}** | {_fmt_pct(td['near_tpr'])} | "
                f"{_fmt_pct(td['early_rate'])} | **{_fmt_pct(td['fpr'])}** | {_fmt_pct(td['rolling_100_max_fpr'])} | "
                f"{_fmt_f4(td['timely_auroc'])} | {_fmt_f4(td['timely_ap'])} | {_fmt_pct(td_r20)} | {_fmt_pct(td_m20)} | {td_med} | — |"
            )
    lines.append("")

    # Subgroup honesty audit for S1_unseen2172 and S3_all2953
    for sk in ("S1_unseen2172", "S3_all2953", "balanced360", "S4_test723_cold"):
        if sk not in streams:
            continue
        m = streams[sk]["metrics"]
        lines.append(f"### Honesty & Subgroup Breakdown: `{sk}`\n")
        ps = m.get("provenance_splits", {})
        if ps.get("TV_TEST_only"):
            tv = ps["TV_TEST_only"]
            lines.append(
                f"- **TV/TEST-only clean cohort (`{tv['D']}D / {tv['N']}N`):** "
                f"Op TPR = **{_fmt_pct(tv['operational_tpr'])}** (Near {_fmt_pct(tv['near_tpr'])}, Early {_fmt_pct(tv['early_rate'])}), "
                f"FPR = **{_fmt_pct(tv['fpr'])}**, Timely AUROC = `{_fmt_f4(tv['timely_auroc'])}`, "
                f"raw@20% = `{_fmt_pct(tv.get('tpr_at_fpr', {}).get('20%', {}).get('tpr'))}`."
            )
        if ps.get("unlisted547_vs_safe"):
            u = ps["unlisted547_vs_safe"]
            lines.append(
                f"- **unlisted547 vs safe (`{u['D']}D / {u['N']}N`):** "
                f"Op TPR = {_fmt_pct(u['operational_tpr'])}, FPR = {_fmt_pct(u['fpr'])}, Timely AUROC = `{_fmt_f4(u['timely_auroc'])}`."
            )
        lines.append("")
        for gname in ("by_era", "by_ip_band", "by_quarter", "by_bt_fault", "by_ciii_fault", "by_adv_time"):
            grp = m.get("subgroups", {}).get(gname, {})
            if not grp:
                continue
            lines.append(f"| {gname} | D / N | Op TPR | FPR | Timely AUROC | raw@20% |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for gk, gv in grp.items():
                gr20 = gv.get("tpr_at_fpr", {}).get("20%", {}).get("tpr")
                lines.append(
                    f"| `{gk}` | {gv['D']}/{gv['N']} | {_fmt_pct(gv['operational_tpr'])} | "
                    f"{_fmt_pct(gv['fpr'])} | {_fmt_f4(gv['timely_auroc'])} | {_fmt_pct(gr20)} |"
                )
            lines.append("")

    if baseline_data is not None:
        lines.append("## 4. Apples-to-Apples Comparison vs Prior Baselines (`east360-row5`, `old7`, `cand17`)\n")
        lines.append("| Cohort | `east360-row5` Op TPR / FPR | `old7` Op TPR / FPR (AUC) | `cand17` Op TPR / FPR (AUC, raw@20%) | **Ours (Locked v2)** Op TPR / FPR (AUC, raw@20%) |")
        lines.append("|---|---|---|---|---|")
        b_map = {
            "dev421": ("dev421_isolated_wp2", "B_postshot_learning:multi17_dual_fusion", "B_postshot_learning:old7", "—"),
            "balanced360": ("balanced360_in_S3", "cand17_exp_decay_a008", "old7_orig", "81.11% / 18.89%"),
            "S1_unseen2172": ("S1_unseen2172", "cand17_exp_decay_a008", "old7_orig", "—"),
            "S2_ext2593": ("S2_ext2593", "cand17_exp_decay_a008", "old7_orig", "69.35% / 27.56%"),
            "S3_all2953": ("S3_all2953", "cand17_exp_decay_a008", "old7_orig", "—"),
            "S4_test723_cold": ("S4_test723_cold", "cand17_exp_decay_a008", "old7_orig", "—"),
        }
        b_streams = baseline_data.get("streams", {})
        for sk, (bk, c17k, o7k, e360_s) in b_map.items():
            if sk not in streams:
                continue
            ours = streams[sk]["metrics"]
            ours_r20 = ours.get("tpr_at_fpr", {}).get("20%", {}).get("tpr")
            c17_ov = (b_streams.get(bk, {}).get(c17k) or {}).get("overall")
            o7_ov = (b_streams.get(bk, {}).get(o7k) or {}).get("overall")

            def _fmt_b(ov: Optional[Dict[str, Any]], with_r20: bool = False) -> str:
                if not ov:
                    return "n/a"
                tpr_v = ov.get("tpr", ov.get("operational_tpr"))
                fpr_v = ov.get("fpr")
                auc_v = ov.get("timely_auroc")
                if with_r20:
                    r20_v = (ov.get("ranking_tpr_at_fpr", {}).get("fpr_20") or {}).get("tpr")
                    return f"{_fmt_pct(tpr_v)} / {_fmt_pct(fpr_v)} (`{_fmt_f4(auc_v)}`, raw@20 `{_fmt_pct(r20_v)}`)"
                return f"{_fmt_pct(tpr_v)} / {_fmt_pct(fpr_v)} (`{_fmt_f4(auc_v)}`)"

            lines.append(
                f"| `{sk}` | {e360_s} | {_fmt_b(o7_ov)} | {_fmt_b(c17_ov, with_r20=True)} | "
                f"**{_fmt_pct(ours['operational_tpr'])} / {_fmt_pct(ours['fpr'])}** (`{_fmt_f4(ours['timely_auroc'])}`, raw@20 `{_fmt_pct(ours_r20)}`) |"
            )
        lines.append("")

    report_path = RESULTS_DIR / "EXPERIMENT_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved plots to {PLOTS_DIR} and report to {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="J-TEXT -> EAST adaptive transfer experiment runner")
    parser.add_argument(
        "--stage",
        choices=("train_source", "ablation", "locked_eval", "plots_report"),
        required=True,
    )
    parser.add_argument("--force", action="store_true", help="Force retrain cached J-TEXT bundles")
    parser.add_argument("--config", type=str, default=str(RESULTS_DIR / "locked_config.json"))
    parser.add_argument("--bundle-tag", choices=("base", "full"), default="full")
    parser.add_argument("--no-warm", action="store_true", help="Skip support110 warm-start comparison")
    parser.add_argument("--workers", type=int, default=1, help="Parallel stream workers for locked_eval")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing locked_final_results.json")
    args = parser.parse_args()

    if args.stage == "train_source":
        stage_train_source(force=args.force)
    elif args.stage == "ablation":
        stage_ablation()
    elif args.stage == "locked_eval":
        stage_locked_eval(
            Path(args.config),
            bundle_tag=args.bundle_tag,
            run_warm=not args.no_warm,
            workers=args.workers,
            resume=not args.no_resume,
        )
    elif args.stage == "plots_report":
        stage_plots_and_report()


if __name__ == "__main__":
    main()

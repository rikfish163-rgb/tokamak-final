"""Strictly causal `phys_sota` online engine, extended SOTA metrics, and J-TEXT source bundle.

Enforces:
1. Pre-reveal isolation: authoritative HDF5 outcomes (`read_outcome`) are NEVER accessed until
   after the shot's prediction receipt (`issued_record`) is finalized and sealed.
2. Strict Fast-Slow decoupling:
   - Slow weights `theta_slow^(s)` stay 100% frozen during shot `s` and update ONLY post-reveal.
   - Fast intra-shot weights `phi_fast(t)` start neutral at `t=0`, update ONLY while in S0 Safe
     (gated by pre-shot locked `tau_watch`), and reset cleanly at shot end.
3. Exact 5-pathway + Fast-TTT glass-box attribution logged for every shot (and full millisecond
   trace capture on demand for physics interpretability case studies).
4. Extended evaluation reusing `adaptive_transfer.protocol_eval` PLUS Shen 2026 normalized
   `pAUC(FPR <= 0.10)`, McClish standardized `pAUC(<=10%)`, `TPR@1%/5%/10%/15%/18%/20%`, and
   automated EAST Industry SOTA scorecard checks.
"""
from __future__ import annotations

import copy
import gc
import json
import math
import time
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from adaptive_transfer.data_io import (
    IDX_BT,
    IDX_CIII,
    IDX_MIR_AMP,
    IDX_MIR_FRE,
    ShotOutcome,
    ShotSignals,
    build_east_audit_table,
    get_east_era,
    get_east_quarter,
    load_jtext_splits,
    read_outcome,
)
from adaptive_transfer.protocol_eval import (
    SENTINEL_SCORE,
    classify_alarm,
    eligible_mask,
    evaluate_stream,
    write_sealed_ledger,
)

from .models_fast_slow import (
    N_PATHWAYS,
    PATHWAY_NAMES,
    FastSlowConfig,
    FastSlowModel,
    PathwayRiskOutput,
    build_fast_slow_model,
    canonical_arch_name,
)
from .physics_features import (
    FEATURE_NAMES,
    N_FEATURES,
    PATHWAY_DESCRIPTIONS,
    PATHWAY_SLICES,
    STRIDE,
    PhysicsFeatureCache,
    PhysicsShotData,
    PhysicsSourceScales,
    TokamakSpec,
    batch_extract,
    get_tokamak_spec,
)
from .thresholds_multi import (
    POLICY_NAMES,
    STATE_S0_SAFE,
    STATE_S1_WATCH,
    STATE_S2_CONFIRM,
    STATE_S3_EMERGENCY,
    BaseThresholdPolicy,
    ThresholdConfig,
    causal_ewma_1d,
    make_threshold_policy,
)

EXTENDED_FPR_TARGETS: Tuple[float, ...] = (0.01, 0.05, 0.10, 0.15, 0.18, 0.20)
ATTRIB_LABELS: Tuple[str, ...] = ("P1_CurrRes", "P2_VDE", "P3_MHD", "P4_Rad", "P5_DensCoh", "Fast_TTT")


# ---------------------------------------------------------------------------
# Extended SOTA Metrics (Shen 2026 pAUC<=10% + McClish pAUC + Full TPR@FPR)
# ---------------------------------------------------------------------------


def compute_pauc_shen(
    y_true: Sequence[bool] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    max_fpr: float = 0.10,
) -> Optional[float]:
    """Shen et al. (2026 PPCF Table 3) normalized partial AUC on [0, max_fpr]:

        pAUC_shen(max_fpr) = (1 / max_fpr) * integral_0^{max_fpr} TPR(f) df  in [0, 1]
    """
    y = np.asarray(y_true, dtype=bool)
    z = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or int(y.sum()) == 0 or int((~y).sum()) == 0:
        return None
    if not np.isfinite(z).all():
        z = np.where(np.isfinite(z), z, SENTINEL_SCORE)
    fpr, tpr, _ = roc_curve(y, z)
    mf = float(max_fpr)
    mask = fpr <= mf
    fx = fpr[mask]
    ty = tpr[mask]
    if len(fx) == 0:
        return 0.0
    if fx[-1] < mf:
        idx = int(np.searchsorted(fpr, mf))
        if idx < len(fpr):
            f0, f1 = float(fpr[idx - 1]), float(fpr[idx])
            t0, t1 = float(tpr[idx - 1]), float(tpr[idx])
            t_interp = t0 + (t1 - t0) * (mf - f0) / max(f1 - f0, 1e-12)
        else:
            t_interp = float(ty[-1])
        fx = np.append(fx, mf)
        ty = np.append(ty, t_interp)
    trap_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    area = float(trap_fn(ty, fx))
    return float(max(0.0, min(1.0, area / mf)))


def compute_pauc_mcclish(
    y_true: Sequence[bool] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    max_fpr: float = 0.10,
) -> Optional[float]:
    """Sklearn McClish standardized partial AUC on [0, max_fpr] (random = 0.5)."""
    y = np.asarray(y_true, dtype=bool)
    z = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or int(y.sum()) == 0 or int((~y).sum()) == 0:
        return None
    if not np.isfinite(z).all():
        z = np.where(np.isfinite(z), z, SENTINEL_SCORE)
    return float(roc_auc_score(y, z, max_fpr=float(max_fpr)))


def _attach_pauc_block(
    records: Sequence[Dict[str, Any]],
    summary: Dict[str, Any],
) -> None:
    """Attach Shen & McClish pAUC(<=10%) for raw timely_peak, margin_peak, and composite_peak."""
    if not records or summary is None:
        return
    y = np.array([bool(r.get("is_disrupt", r.get("down_time") is not None)) for r in records], dtype=bool)
    s_raw = np.array([float(r.get("timely_peak", SENTINEL_SCORE)) for r in records], dtype=np.float64)
    summary["pauc10_shen"] = compute_pauc_shen(y, s_raw, max_fpr=0.10)
    summary["pauc10_mcclish"] = compute_pauc_mcclish(y, s_raw, max_fpr=0.10)

    if all("margin_peak" in r and r["margin_peak"] is not None for r in records):
        s_mrg = np.array([float(r["margin_peak"]) for r in records], dtype=np.float64)
        summary["margin_pauc10_shen"] = compute_pauc_shen(y, s_mrg, max_fpr=0.10)
        summary["margin_pauc10_mcclish"] = compute_pauc_mcclish(y, s_mrg, max_fpr=0.10)
    else:
        summary["margin_pauc10_shen"] = None
        summary["margin_pauc10_mcclish"] = None

    if all("composite_timely_peak" in r and r["composite_timely_peak"] is not None for r in records):
        s_cmp = np.array([float(r["composite_timely_peak"]) for r in records], dtype=np.float64)
        summary["composite_auroc"] = (
            float(roc_auc_score(y, s_cmp)) if (int(y.sum()) > 0 and int((~y).sum()) > 0) else None
        )
        summary["composite_pauc10_shen"] = compute_pauc_shen(y, s_cmp, max_fpr=0.10)
    else:
        summary["composite_auroc"] = None
        summary["composite_pauc10_shen"] = None

    if all("rank_timely_peak" in r and r["rank_timely_peak"] is not None for r in records):
        s_rk = np.array([float(r["rank_timely_peak"]) for r in records], dtype=np.float64)
        summary["rank_auroc"] = (
            float(roc_auc_score(y, s_rk)) if (int(y.sum()) > 0 and int((~y).sum()) > 0) else None
        )
        summary["rank_pauc10_shen"] = compute_pauc_shen(y, s_rk, max_fpr=0.10)
        summary["rank_pauc10_mcclish"] = compute_pauc_mcclish(y, s_rk, max_fpr=0.10)
    else:
        summary["rank_auroc"] = None
        summary["rank_pauc10_shen"] = None
        summary["rank_pauc10_mcclish"] = None


def evaluate_stream_sota(
    records: Sequence[Dict[str, Any]],
    *,
    deadline_ms: float = 30.0,
    near_upper_ms: float = 3000.0,
    audit_meta: Optional[Dict[int, Dict[str, Any]]] = None,
    rolling_window: int = 100,
) -> Dict[str, Any]:
    """Full protocol_eval evaluation enriched with Shen 2026 pAUC(<=10%) & TPR@1/5/10/15/18/20%."""
    summary = evaluate_stream(
        records,
        deadline_ms=deadline_ms,
        near_upper_ms=near_upper_ms,
        audit_meta=audit_meta,
        rolling_window=rolling_window,
        fpr_targets=EXTENDED_FPR_TARGETS,
    )
    _attach_pauc_block(records, summary)

    # Also attach pAUC10 to TV_TEST_only and by_era subgroups for complete auditability
    if audit_meta is not None:
        ps = summary.get("provenance_splits") or {}
        if ps.get("TV_TEST_only") is not None:
            tv_rows = [
                r for r in records
                if int(r["shot"]) in audit_meta and not audit_meta[int(r["shot"])]["is_unlisted547"]
            ]
            _attach_pauc_block(tv_rows, ps["TV_TEST_only"])
        subs = summary.get("subgroups") or {}
        for gname, key_fn in (
            ("by_era", lambda m: m["era"]),
            ("by_ip_band", lambda m: m["ip_band"]),
        ):
            grp = subs.get(gname) or {}
            buckets: Dict[str, List[Dict[str, Any]]] = {}
            for r in records:
                m = audit_meta.get(int(r["shot"]))
                if m is not None:
                    buckets.setdefault(str(key_fn(m)), []).append(r)
            for k, sub_sum in grp.items():
                if k in buckets:
                    _attach_pauc_block(buckets[k], sub_sum)

    # Branch & pathway attribution counts
    branch_counts: Dict[str, int] = {}
    tp_pathway_counts: Dict[str, int] = {}
    fp_pathway_counts: Dict[str, int] = {}
    for r in records:
        br = str(r.get("trigger_branch", "none"))
        if r.get("alarm_time") is not None:
            branch_counts[br] = branch_counts.get(br, 0) + 1
        dom = str(r.get("dominant_pathway", "unknown"))
        okind = str(r.get("outcome_kind", ""))
        if okind in ("Near", "Early"):
            tp_pathway_counts[dom] = tp_pathway_counts.get(dom, 0) + 1
        elif okind == "FP":
            fp_pathway_counts[dom] = fp_pathway_counts.get(dom, 0) + 1
    summary["trigger_branch_counts"] = branch_counts
    summary["tp_dominant_pathway_counts"] = tp_pathway_counts
    summary["fp_dominant_pathway_counts"] = fp_pathway_counts
    return summary


def check_sota_bar(stream_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Audit locked full-stream results against the Published EAST Industry SOTA Bar."""
    checks: Dict[str, Dict[str, Any]] = {}

    def _add(name: str, val: Optional[float], target: float, op: str = ">=") -> None:
        if val is None:
            passed = False
        elif op == ">=":
            passed = bool(val >= target)
        else:
            passed = bool(val < target)
        checks[name] = {"value": val, "target": target, "op": op, "passed": passed}

    for sname in ("S1_unseen2172", "S2_ext2593", "S3_all2953"):
        if sname not in stream_results:
            continue
        m = stream_results[sname]["metrics"]
        _add(f"{sname}:AUROC", m.get("timely_auroc"), 0.955, ">=")
        _add(f"{sname}:pAUC10_shen", m.get("pauc10_shen"), 0.78, ">=")
        _add(f"{sname}:TPR@10%", (m.get("tpr_at_fpr") or {}).get("10%", {}).get("tpr"), 0.86, ">=")
        _add(f"{sname}:Op_TPR", m.get("operational_tpr"), 0.91, ">=")
        _add(f"{sname}:FPR<20%", m.get("fpr"), 0.20, "<")
        by_era = (m.get("subgroups") or {}).get("by_era") or {}
        max_era_fpr = max((v["fpr"] for v in by_era.values() if v.get("fpr") is not None and v.get("N", 0) >= 15), default=0.0)
        _add(f"{sname}:MaxEraFPR<20%", max_era_fpr, 0.20, "<")
        tv = (m.get("provenance_splits") or {}).get("TV_TEST_only") or {}
        _add(f"{sname}:TV_TEST_TPR", tv.get("operational_tpr"), 0.88, ">=")
        adv_lt = ((m.get("subgroups") or {}).get("by_adv_time") or {}).get("adv_lt30ms") or {}
        if adv_lt.get("D", 0) > 0:
            _add(f"{sname}:VDE_lt30ms_TPR", adv_lt.get("operational_tpr"), 0.82, ">=")

    if "balanced360" in stream_results:
        m = stream_results["balanced360"]["metrics"]
        _add("balanced360:AUROC", m.get("timely_auroc"), 0.940, ">=")
        _add("balanced360:Op_TPR", m.get("operational_tpr"), 0.89, ">=")
        _add("balanced360:FPR<20%", m.get("fpr"), 0.20, "<")

    for tname in ("S1_unseen2172_trim3s", "S2_ext2593_trim3s"):
        if tname in stream_results and stream_results[tname].get("trimmed_detectable_metrics"):
            dm = stream_results[tname]["trimmed_detectable_metrics"]
            _add(f"{tname}:det_TPR", dm.get("operational_tpr"), 0.86, ">=")
            _add(f"{tname}:FPR<20%", dm.get("fpr"), 0.20, "<")

    n_pass = sum(1 for c in checks.values() if c["passed"])
    return {
        "n_passed": n_pass,
        "n_total": len(checks),
        "all_passed": (n_pass == len(checks) and len(checks) > 0),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Engine Configuration & Compact 2-Model Fusion Wrapper
# ---------------------------------------------------------------------------


@dataclass
class PhysSotaConfig:
    """Serializable, SHA-256 hashable configuration for one `phys_sota` causal run."""

    name: str = "phys_sota_default"
    arch_name: str = "phys_ebm"  # "phys_gam" | "causal_phys_net" | "phys_ebm" | "fusion_ebm_tcn"
    fusion_weight_tcn: float = 0.28  # Weight on CausalPhysNet-TTT when arch_name == "fusion_ebm_tcn"

    # Fast-Slow Decoupling & Transfer Ablation Flags
    use_fast_intra: bool = True
    use_slow_inter: bool = True
    use_scoral: bool = True
    use_east_fls: bool = True
    use_global_interaction: bool = True

    # Thresholding Policy (T1..T5)
    policy_name: str = "T5_triple_oof_pid"

    # Optional clean overrides for FastSlowConfig and ThresholdConfig
    fast_slow_overrides: Dict[str, Any] = field(default_factory=dict)
    threshold_overrides: Dict[str, Any] = field(default_factory=dict)

    # Protocol & Runtime (device-agnostic via TokamakSpec!)
    source_tag: str = "v1"
    source_device: str = "J-TEXT"
    target_device: str = "EAST"
    deadline_ms: float = 30.0
    near_upper_ms: float = 3000.0
    trim_start_sec: Optional[float] = None
    mask_channels: Tuple[str, ...] = ()  # e.g. ("CIII",), ("Bt",), ("Mir",) for stripped-diagnostic stress tests
    stride: int = STRIDE
    seed: int = 137

    def to_threshold_config(self) -> ThresholdConfig:
        base = ThresholdConfig(policy_name=self.policy_name).serialize()
        base.update(self.threshold_overrides)
        base["policy_name"] = self.policy_name
        return ThresholdConfig(**base)

    def serialize(self) -> Dict[str, Any]:
        return asdict(self)

    def config_sha256(self) -> str:
        raw = json.dumps(self.serialize(), sort_keys=True, separators=(",", ":"))
        return sha256(raw.encode("utf-8")).hexdigest()


class DualArchFastSlowFusion:
    """Clean 2-model compact fusion (`PhysEBM-FastSlow + CausalPhysNet-TTT`) on the SAME 28 features.

    Preserves exact additive 5-pathway + Fast-TTT decomposition and unbiased 2-Fold OOF recalibration.
    """

    def __init__(
        self,
        ebm_model: FastSlowModel,
        tcn_model: FastSlowModel,
        weight_tcn: float = 0.28,
    ) -> None:
        self.ebm = ebm_model
        self.tcn = tcn_model
        self.w_tcn = float(np.clip(weight_tcn, 0.0, 1.0))
        self.w_ebm = 1.0 - self.w_tcn
        self.arch_name = "fusion_ebm_tcn"
        self.version: int = 0
        self.source_normal_peaks_ = self._fuse_source_peaks()
        self.source_normal_mean_ = (
            self.w_ebm * float(ebm_model.source_normal_mean_)
            + self.w_tcn * float(tcn_model.source_normal_mean_)
        )
        self.source_normal_std_ = max(
            0.05,
            self.w_ebm * float(ebm_model.source_normal_std_)
            + self.w_tcn * float(tcn_model.source_normal_std_),
        )

    def _fuse_source_peaks(self) -> np.ndarray:
        p1 = np.sort(np.asarray(self.ebm.source_normal_peaks_, dtype=np.float64))
        p2 = np.sort(np.asarray(self.tcn.source_normal_peaks_, dtype=np.float64))
        m = min(len(p1), len(p2))
        if m == 0:
            return p1 if len(p1) else p2
        q = np.linspace(0.0, 1.0, m)
        return self.w_ebm * np.quantile(p1, q) + self.w_tcn * np.quantile(p2, q)

    @property
    def param_count(self) -> int:
        return int(self.ebm.param_count + self.tcn.param_count)

    @property
    def target_mix(self) -> float:
        return float(self.w_ebm * self.ebm.target_mix + self.w_tcn * self.tcn.target_mix)

    def score_shot(
        self,
        shot_data: PhysicsShotData,
        *,
        ip_band: Optional[str] = None,
        state_gate: Optional[np.ndarray] = None,
        tau_watch: Optional[float] = None,
    ) -> PathwayRiskOutput:
        r_e = self.ebm.score_shot(shot_data, ip_band=ip_band, state_gate=state_gate, tau_watch=tau_watch)
        r_t = self.tcn.score_shot(shot_data, ip_band=ip_band, state_gate=state_gate, tau_watch=tau_watch)
        we, wt = self.w_ebm, self.w_tcn

        ft_e = r_e.fast_state_trace
        ft_t = r_t.fast_state_trace
        fused_trace = {
            "started_neutral": bool(ft_e.get("started_neutral", True) and ft_t.get("started_neutral", True)),
            "reset_at_end": bool(ft_e.get("reset_at_end", True) and ft_t.get("reset_at_end", True)),
            "use_fast_intra": bool(ft_e.get("use_fast_intra", False) or ft_t.get("use_fast_intra", False)),
            "gate_trace": ft_e.get("gate_trace", np.empty(0, dtype=np.int8)),
            "hot_start_bypass": bool(ft_e.get("hot_start_bypass", False) or ft_t.get("hot_start_bypass", False)),
            "ebm_risk": r_e,
            "tcn_risk": r_t,
        }
        return PathwayRiskOutput(
            pathway_logits=we * r_e.pathway_logits + wt * r_t.pathway_logits,
            fast_ood_logit=we * r_e.fast_ood_logit + wt * r_t.fast_ood_logit,
            total_logit=we * r_e.total_logit + wt * r_t.total_logit,
            fast_state_trace=fused_trace,
            raw_pathway_logits=we * r_e.raw_pathway_logits + wt * r_t.raw_pathway_logits,
            pathway_contrib=we * r_e.pathway_contrib + wt * r_t.pathway_contrib,
            pairwise_contrib=we * r_e.pairwise_contrib + wt * r_t.pairwise_contrib,
            global_interaction_logit=we * r_e.global_interaction_logit + wt * r_t.global_interaction_logit,
            bias=we * r_e.bias + wt * r_t.bias,
            slow_weights=we * r_e.slow_weights + wt * r_t.slow_weights,
            w_global=we * r_e.w_global + wt * r_t.w_global,
            model_version=int(self.version),
        )

    def reveal_and_update(
        self,
        shot_data: PhysicsShotData,
        *,
        is_disrupt: bool,
        down_time: Optional[float] = None,
        risk_out: Optional[PathwayRiskOutput] = None,
        outcome_kind: Optional[str] = None,
        alarm_idx: Optional[int] = None,
        shot_id: Optional[int] = None,
        rank: Optional[int] = None,
        ip_band: Optional[str] = None,
        era: str = "E_online",
    ) -> Dict[str, Any]:
        r_e = risk_out.fast_state_trace.get("ebm_risk") if risk_out is not None else None
        r_t = risk_out.fast_state_trace.get("tcn_risk") if risk_out is not None else None
        u_e = self.ebm.reveal_and_update(
            shot_data,
            is_disrupt=is_disrupt,
            down_time=down_time,
            risk_out=r_e,
            outcome_kind=outcome_kind,
            alarm_idx=alarm_idx,
            shot_id=shot_id,
            rank=rank,
            ip_band=ip_band,
            era=era,
        )
        u_t = self.tcn.reveal_and_update(
            shot_data,
            is_disrupt=is_disrupt,
            down_time=down_time,
            risk_out=r_t,
            outcome_kind=outcome_kind,
            alarm_idx=alarm_idx,
            shot_id=shot_id,
            rank=rank,
            ip_band=ip_band,
            era=era,
        )
        refit = bool(u_e.get("refit_happened") or u_t.get("refit_happened"))
        if refit:
            self.version += 1
        return {
            "refit_happened": refit,
            "version": int(self.version),
            "slow_updated": bool(u_e.get("slow_updated") or u_t.get("slow_updated")),
            "fls_onset_ms": u_e.get("fls_onset_ms"),
            "n_target_d": int(u_e.get("n_target_d", 0)),
            "n_target_n": int(u_e.get("n_target_n", 0)),
        }

    def make_oof_scorer(self) -> Callable[..., np.ndarray]:
        oof_e = self.ebm.make_oof_scorer()
        oof_t = self.tcn.make_oof_scorer()
        we, wt = self.w_ebm, self.w_tcn

        def _fused_oof(X: np.ndarray, shot_ids: Optional[np.ndarray] = None, seg_slices=None) -> np.ndarray:
            se = oof_e(X, shot_ids=shot_ids, seg_slices=seg_slices)
            st = oof_t(X, shot_ids=shot_ids, seg_slices=seg_slices)
            return we * se + wt * st

        return _fused_oof


# ---------------------------------------------------------------------------
# J-TEXT Source Foundation Bundle (Train / Cache / Load / Evaluate)
# ---------------------------------------------------------------------------


@dataclass
class PhysSourceBundle:
    """Reusable J-TEXT foundation bundle (strictly trained on J-TEXT train/val only)."""

    tag: str
    source_scales: PhysicsSourceScales
    models: Dict[str, FastSlowModel]  # keyed by canonical arch: "phys_gam", "causal_phys_net", "phys_ebm"
    jtext_summary: Dict[str, Any]


def _eval_jtext_model(
    model: FastSlowModel,
    shots: Sequence[Tuple[PhysicsShotData, ShotOutcome]],
    threshold: float,
    *,
    deadline_ms: float = 30.0,
) -> Dict[str, Any]:
    """Evaluate frozen J-TEXT foundation model on J-TEXT val or test split (strict >30 ms)."""
    records: List[Dict[str, Any]] = []
    for sd, out in shots:
        rout = model.score_shot(sd)
        t = sd.times_grid
        z = causal_ewma_1d(t, rout.total_logit, ewma_tau_ms=3.0)
        n = len(z)
        if n >= 2:
            env = np.full(n, SENTINEL_SCORE, dtype=np.float64)
            env[1:] = np.minimum(z[:-1], z[1:])
        elif n == 1:
            env = z.copy()
        else:
            env = np.empty(0, dtype=np.float64)

        hit = np.flatnonzero(env >= threshold)
        alarm_time = float(t[int(hit[0])]) if len(hit) > 0 else None
        down = out.down_time if out.is_disrupt else None
        elig = eligible_mask(t, down, deadline_ms=deadline_ms)
        tpeak = float(np.max(env[elig])) if (len(env) > 0 and np.any(elig)) else SENTINEL_SCORE
        records.append(
            {
                "shot": int(out.shot),
                "is_disrupt": bool(out.is_disrupt),
                "down_time": down,
                "alarm_time": alarm_time,
                "threshold": float(threshold),
                "timely_peak": tpeak,
                "margin_peak": float(tpeak - threshold) if math.isfinite(tpeak) else SENTINEL_SCORE,
            }
        )
    return evaluate_stream_sota(records, deadline_ms=deadline_ms, audit_meta=None)


def build_or_load_source_bundle(
    checkpoint_dir: Path,
    *,
    tag: str = "v1",
    archs: Sequence[str] = ("phys_gam", "causal_phys_net", "phys_ebm"),
    cfg_overrides_by_arch: Optional[Dict[str, Dict[str, Any]]] = None,
    cache: Optional[PhysicsFeatureCache] = None,
    force_retrain: bool = False,
    data_root: Optional[Path] = None,
) -> PhysSourceBundle:
    """Train or load cached J-TEXT source models strictly on J-TEXT train (1,353) / val (160)."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fcache = cache if cache is not None else PhysicsFeatureCache(data_root=data_root, enabled=True)
    scales = fcache.get_or_fit_source_scales()

    canonical_archs = [canonical_arch_name(a) for a in archs]
    meta_path = ckpt_dir / f"source_bundle_{tag}_meta.json"
    summary_all: Dict[str, Any] = {}
    if meta_path.exists() and not force_retrain:
        try:
            summary_all = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            summary_all = {}

    need_train = [
        a for a in canonical_archs
        if force_retrain or not (ckpt_dir / f"{tag}_{a}_source.joblib").exists()
    ]

    jt_train: Optional[List[Tuple[PhysicsShotData, ShotOutcome]]] = None
    jt_val: Optional[List[Tuple[PhysicsShotData, ShotOutcome]]] = None
    jt_test: Optional[List[Tuple[PhysicsShotData, ShotOutcome]]] = None

    if need_train:
        jt_splits = load_jtext_splits()

        def _load_split(sids: Sequence[int]) -> List[Tuple[PhysicsShotData, ShotOutcome]]:
            rows = []
            for sid in sids:
                sd = fcache.extract("J-TEXT", sid, source_scales=scales)
                out = read_outcome("J-TEXT", sid, data_root=data_root)
                rows.append((sd, out))
            return rows

        jt_train = _load_split(jt_splits["train"])
        jt_val = _load_split(jt_splits["val"])
        jt_test = _load_split(jt_splits["test"])

    models: Dict[str, FastSlowModel] = {}
    for a in canonical_archs:
        model_path = ckpt_dir / f"{tag}_{a}_source.joblib"
        if a not in need_train and model_path.exists():
            models[a] = FastSlowModel.load(model_path)
            continue

        assert jt_train is not None and jt_val is not None and jt_test is not None
        t0 = time.perf_counter()
        ov = dict((cfg_overrides_by_arch or {}).get(a, {}))
        fs_cfg = FastSlowConfig(arch_name=a, **ov)
        model = build_fast_slow_model(a, config=fs_cfg, pathway_slices=PATHWAY_SLICES)
        fit_info = model.fit_source(jt_train, val_shots=jt_val)
        tau_val = float(np.quantile(model.source_normal_peaks_, 0.85)) if len(model.source_normal_peaks_) else 0.0
        val_m = _eval_jtext_model(model, jt_val, tau_val)
        test_m = _eval_jtext_model(model, jt_test, tau_val)
        model.save(model_path)
        elapsed = time.perf_counter() - t0
        models[a] = model
        summary_all[a] = {
            "fit_info": fit_info,
            "train_seconds": float(elapsed),
            "tau_val_q85": float(tau_val),
            "jtext_val": {
                "timely_auroc": val_m.get("timely_auroc"),
                "pauc10_shen": val_m.get("pauc10_shen"),
                "operational_tpr": val_m.get("operational_tpr"),
                "fpr": val_m.get("fpr"),
            },
            "jtext_test": {
                "timely_auroc": test_m.get("timely_auroc"),
                "pauc10_shen": test_m.get("pauc10_shen"),
                "operational_tpr": test_m.get("operational_tpr"),
                "fpr": test_m.get("fpr"),
            },
        }
        print(
            f"  [Source:{tag}/{a}] params={model.param_count} train={elapsed:.1f}s | "
            f"JT-val AUC={val_m['timely_auroc']:.4f} pAUC10={val_m['pauc10_shen']:.4f} | "
            f"JT-test AUC={test_m['timely_auroc']:.4f} pAUC10={test_m['pauc10_shen']:.4f}",
            flush=True,
        )

    if need_train:
        summary_all["scales_fingerprint"] = scales.fingerprint()
        summary_all["n_features"] = N_FEATURES
        meta_path.write_text(json.dumps(summary_all, indent=2, allow_nan=False), encoding="utf-8")
        del jt_train, jt_val, jt_test
        gc.collect()

    return PhysSourceBundle(
        tag=tag,
        source_scales=scales,
        models=models,
        jtext_summary=summary_all,
    )


# ---------------------------------------------------------------------------
# Strictly Causal Online Engine (`predict -> seal -> reveal -> update`)
# ---------------------------------------------------------------------------


def _apply_fast_slow_overrides(model: FastSlowModel, overrides: Dict[str, Any]) -> None:
    if not overrides:
        return
    valid = set(model.cfg.serialize().keys())
    for k, v in overrides.items():
        if k in valid:
            setattr(model.cfg, k, v)
    # Propagate any updated fast-module / combiner / memory config references cleanly
    model.fast_module.cfg = model.cfg
    model.combiner.cfg = model.cfg
    model.memory.cfg = model.cfg
    if not model.cfg.use_global_interaction:
        model.w_global = 0.0
        model.prior_w_global = 0.0


def _compute_attribution_at_idx(risk_out: PathwayRiskOutput, idx: int) -> Tuple[str, List[float]]:
    """Return dominant physical pathway name & exact 6-component contribution vector at step `idx`."""
    if len(risk_out.total_logit) == 0:
        return "none", [0.0] * 6
    i = int(np.clip(idx, 0, len(risk_out.total_logit) - 1))
    p_contrib = risk_out.pathway_contrib[i]  # (5,)
    ood_c = float(risk_out.slow_weights[-1] * risk_out.fast_ood_logit[i])
    vec = [float(p_contrib[k]) for k in range(N_PATHWAYS)] + [ood_c]
    best = int(np.argmax(vec))
    return ATTRIB_LABELS[best], vec


def _two_step_envelope(scores: np.ndarray) -> np.ndarray:
    n = len(scores)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n == 1:
        return scores.astype(np.float64, copy=True)
    out = np.full(n, SENTINEL_SCORE, dtype=np.float64)
    out[1:] = np.minimum(scores[:-1], scores[1:])
    return out


def _mask_signal_channels(sig: ShotSignals, mask_channels: Sequence[str]) -> ShotSignals:
    """Strictly causal simulation of a tokamak lacking specified diagnostic channels."""
    if not mask_channels:
        return sig
    req = {str(c).strip().upper() for c in mask_channels}
    vals = sig.values.copy()
    avail = sig.available.copy()
    masks = {k: v.copy() for k, v in sig.masks.items()}
    if "CIII" in req:
        vals[:, IDX_CIII] = 0.0
        avail[:, IDX_CIII] = False
        masks["ciii_valid"][:] = False
    if "BT" in req:
        vals[:, IDX_BT] = 0.0
        avail[:, IDX_BT] = False
        masks["bt_valid"][:] = False
    if "MIR" in req or "MIR_AVG" in req:
        vals[:, IDX_MIR_AMP] = 0.0
        vals[:, IDX_MIR_FRE] = 0.0
        avail[:, IDX_MIR_AMP] = False
        avail[:, IDX_MIR_FRE] = False
        masks["mir_active"][:] = False
    return ShotSignals(
        device=sig.device,
        shot=sig.shot,
        times=sig.times,
        values=vals,
        available=avail,
        masks=masks,
        ip_A=sig.ip_A,
        rate=sig.rate,
        start_time=sig.start_time,
        meta=dict(sig.meta),
    )


class PhysSotaEngine:
    """Strict `predict -> seal -> reveal -> update` online engine for `phys_sota` (device-agnostic)."""

    def __init__(
        self,
        bundle: PhysSourceBundle,
        cfg: PhysSotaConfig,
        *,
        cache: Optional[PhysicsFeatureCache] = None,
        data_root: Optional[Path] = None,
        target_spec: Optional[TokamakSpec] = None,
    ) -> None:
        self.bundle = bundle
        self.cfg = cfg
        self.cache = cache if cache is not None else PhysicsFeatureCache(data_root=data_root, enabled=True)
        self.data_root = data_root
        base_spec = target_spec if target_spec is not None else get_tokamak_spec(cfg.target_device)
        if abs(float(base_spec.timely_deadline_ms) - float(cfg.deadline_ms)) > 1e-6:
            base_spec = TokamakSpec(**{**base_spec.__dict__, "timely_deadline_ms": float(cfg.deadline_ms)})
        self.target_spec: TokamakSpec = base_spec
        self._reset_state()

    def _clone_single(self, canonical_name: str) -> FastSlowModel:
        cfg = self.cfg
        if canonical_name not in self.bundle.models:
            raise KeyError(f"Source bundle missing arch {canonical_name!r}; has {list(self.bundle.models)}")
        m = self.bundle.models[canonical_name].clone_fresh_for_stream(
            use_fast_intra=cfg.use_fast_intra,
            use_slow_inter=cfg.use_slow_inter,
            use_scoral=cfg.use_scoral,
            use_east_fls=cfg.use_east_fls,
            device_spec=self.target_spec,
        )
        ov = dict(cfg.fast_slow_overrides)
        ov["use_global_interaction"] = cfg.use_global_interaction
        ov["deadline_ms"] = float(cfg.deadline_ms)
        _apply_fast_slow_overrides(m, ov)
        return m

    def _reset_state(self) -> None:
        cfg = self.cfg
        if cfg.arch_name == "fusion_ebm_tcn":
            ebm = self._clone_single("phys_ebm")
            tcn = self._clone_single("causal_phys_net")
            self.model: Any = DualArchFastSlowFusion(ebm, tcn, weight_tcn=cfg.fusion_weight_tcn)
        else:
            cname = canonical_arch_name(cfg.arch_name)
            self.model = self._clone_single(cname)

        tcfg = cfg.to_threshold_config()
        self.tcfg = tcfg
        self.policy: BaseThresholdPolicy = make_threshold_policy(
            cfg.policy_name,
            tcfg,
            source_peaks=self.model.source_normal_peaks_,
            source_normal_mean=self.model.source_normal_mean_,
            source_normal_std=self.model.source_normal_std_,
            device_spec=self.target_spec,
        )
        self._rank: int = 0
        self._refit_count: int = 0
        self._recal_total: int = 0
        self._fast_hygiene_violations: int = 0
        self._refit_oof_gaps: List[float] = []
        self._refit_train_aucs: List[float] = []
        self._refit_oof_aucs: List[float] = []

    def _score_single_shot_causal(
        self,
        shot_data: PhysicsShotData,
        rank: int,
    ) -> Dict[str, Any]:
        """Strictly pre-reveal causal scoring for one shot."""
        t_grid = shot_data.times_grid
        band_for_lock = shot_data.ip_band if self.tcfg.use_regime_bands else "unknown"
        lock_info = self.policy.lock(rank, ip_band=band_for_lock)
        tau_watch = float(lock_info.get("tau_watch", 0.0))
        tau_warn = float(lock_info.get("tau_warn", lock_info.get("line", 0.0)))
        tau_crit = float(lock_info.get("tau_crit", tau_warn + 1.0))

        risk_out: PathwayRiskOutput = self.model.score_shot(
            shot_data,
            ip_band=band_for_lock,
            tau_watch=tau_watch,
        )

        # Audit fast-weight start-neutral & reset-at-end hygiene
        ft = risk_out.fast_state_trace
        if not (bool(ft.get("started_neutral", True)) and bool(ft.get("reset_at_end", True))):
            self._fast_hygiene_violations += 1

        start_time = float(t_grid[0]) if len(t_grid) > 0 else None
        tres = self.policy.score_shot(
            risk_out.total_logit,
            t_grid,
            vde_power=shot_data.vde_power,
            coherence=shot_data.coherence,
            ip_band=band_for_lock,
            start_time=start_time,
        )
        diag = dict(self.policy.last_diagnostics)
        margin_series = np.asarray(self.policy.last_margin_series, dtype=np.float64)
        comp_margin = (
            np.asarray(diag["composite_margin"], dtype=np.float64)
            if "composite_margin" in diag
            else None
        )

        # Dominant physics pathway attribution at alarm step (or peak risk step)
        if tres.alarm_idx is not None:
            attr_idx = int(tres.alarm_idx)
        elif len(risk_out.total_logit) > 0:
            attr_idx = int(np.argmax(risk_out.total_logit))
        else:
            attr_idx = 0
        dom_pathway, attrib_vec = _compute_attribution_at_idx(risk_out, attr_idx)
        n_frozen = int(np.sum(np.asarray(ft.get("gate_trace", np.empty(0))) == 0))

        return {
            "shot_data": shot_data,
            "lock_info": lock_info,
            "tau_watch": tau_watch,
            "tau_warn": tau_warn,
            "tau_crit": tau_crit,
            "band_used": band_for_lock,
            "risk_out": risk_out,
            "alarm_time": tres.alarm_time,
            "alarm_idx": tres.alarm_idx,
            "state_trace": tres.state_trace,
            "peak_margin": float(tres.peak_margin),
            "margin_series": margin_series,
            "composite_margin": comp_margin,
            "trigger_branch": str(diag.get("trigger_branch", "none")),
            "dominant_pathway": dom_pathway,
            "attrib_vec": attrib_vec,
            "n_frozen_steps": n_frozen,
        }

    def _step_shot(
        self,
        sid: int,
        *,
        is_warmup: bool = False,
        capture_trace: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]:
        """Execute ONE strict `predict -> seal -> reveal -> update` cycle for EAST shot `sid`."""
        cfg = self.cfg
        self._rank += 1
        rank = self._rank
        t0 = time.perf_counter()

        # --- STAGE 1: READ SIGNALS & EXTRACT COMPACT PHYSICS FEATURES (ZERO OUTCOME!) ---
        if cfg.mask_channels:
            sig_raw = self.cache.load_signals(cfg.target_device, sid, trim_start_sec=cfg.trim_start_sec)
            sig_masked = _mask_signal_channels(sig_raw, cfg.mask_channels)
            sd = batch_extract(
                sig_masked,
                stride=cfg.stride,
                source_scales=self.bundle.source_scales,
                device_spec=self.target_spec,
            )
        else:
            sd = self.cache.extract(
                cfg.target_device,
                sid,
                stride=cfg.stride,
                source_scales=self.bundle.source_scales,
                trim_start_sec=cfg.trim_start_sec,
                device_spec=self.target_spec,
            )

        # --- STAGE 2: STRICTLY CAUSAL PREDICTION ---
        pred = self._score_single_shot_causal(sd, rank)
        pred_ms = (time.perf_counter() - t0) * 1000.0

        t_grid = sd.times_grid
        risk_out: PathwayRiskOutput = pred["risk_out"]
        alarm_time = pred["alarm_time"]
        alarm_idx = pred["alarm_idx"]
        tau_warn = float(pred["tau_warn"])
        peak_margin = float(pred["peak_margin"])

        # --- STAGE 3: SEAL PRE-REVEAL RECEIPT (BEFORE read_outcome!) ---
        scores_hash = sha256(np.asarray(risk_out.total_logit, dtype=np.float64).tobytes()).hexdigest()[:16]
        issued_record: Dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
            "is_warmup": bool(is_warmup),
            "alarm_time": None if alarm_time is None else float(alarm_time),
            "alarm_idx": None if alarm_idx is None else int(alarm_idx),
            "threshold": float(tau_warn) if math.isfinite(tau_warn) else None,
            "tau_watch": float(pred["tau_watch"]) if math.isfinite(pred["tau_watch"]) else None,
            "tau_crit": float(pred["tau_crit"]) if math.isfinite(pred["tau_crit"]) else None,
            "ip_band_causal": str(sd.ip_band),
            "ip_init_A": None if not math.isfinite(sd.ip_init_A) else float(sd.ip_init_A),
            "shot_peak": float(peak_margin) if math.isfinite(peak_margin) else SENTINEL_SCORE,
            "trigger_branch": str(pred["trigger_branch"]),
            "dominant_pathway": str(pred["dominant_pathway"]),
            "pathway_attrib_at_alarm": [round(float(x), 4) for x in pred["attrib_vec"]],
            "n_frozen_fast_steps": int(pred["n_frozen_steps"]),
            "model_version": int(self.model.version),
            "target_mix": float(self.model.target_mix),
            "n_grid_steps": int(len(t_grid)),
            "scores_sha256": scores_hash,
            "predict_ms": float(pred_ms),
        }

        # --- STAGE 4: REVEAL AUTHORITATIVE GROUND TRUTH ---
        out: ShotOutcome = read_outcome(cfg.target_device, sid, data_root=self.data_root)
        down_time = out.down_time if out.is_disrupt else None
        kind, lead_ms = classify_alarm(
            alarm_time,
            down_time,
            deadline_ms=cfg.deadline_ms,
            near_upper_ms=cfg.near_upper_ms,
        )

        # Exact timely eligible peaks for ROC/pAUC evaluation
        if len(t_grid) > 0:
            elig = eligible_mask(t_grid, down_time, deadline_ms=cfg.deadline_ms)
            if np.any(elig):
                q_s = causal_ewma_1d(t_grid, risk_out.total_logit, self.tcfg.ewma_tau_ms)
                env2 = _two_step_envelope(q_s)
                timely_peak = float(np.max(env2[elig]))
                if len(pred["margin_series"]) == len(t_grid):
                    margin_peak = float(np.max(pred["margin_series"][elig]))
                else:
                    margin_peak = float(timely_peak - tau_warn) if math.isfinite(tau_warn) else SENTINEL_SCORE
                if pred["composite_margin"] is not None and len(pred["composite_margin"]) == len(t_grid):
                    comp_peak = float(np.max(pred["composite_margin"][elig]))
                else:
                    comp_peak = timely_peak
            else:
                timely_peak = SENTINEL_SCORE
                margin_peak = SENTINEL_SCORE
                comp_peak = SENTINEL_SCORE
        else:
            timely_peak = SENTINEL_SCORE
            margin_peak = SENTINEL_SCORE
            comp_peak = SENTINEL_SCORE

        # Optional glass-box interpretability trace capture
        trace_payload: Optional[Dict[str, Any]] = None
        if capture_trace and len(t_grid) > 0:
            trace_payload = {
                "shot": int(sid),
                "is_disrupt": bool(out.is_disrupt),
                "down_time": None if down_time is None else float(down_time),
                "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
                "alarm_time": None if alarm_time is None else float(alarm_time),
                "outcome_kind": str(kind),
                "lead_ms": None if lead_ms is None else float(lead_ms),
                "trigger_branch": str(pred["trigger_branch"]),
                "dominant_pathway": str(pred["dominant_pathway"]),
                "tau_watch": float(pred["tau_watch"]),
                "tau_warn": float(tau_warn),
                "tau_crit": float(pred["tau_crit"]),
                "times": t_grid.astype(np.float64),
                "total_logit": risk_out.total_logit.astype(np.float32),
                "pathway_contrib": risk_out.pathway_contrib.astype(np.float32),
                "fast_ood_contrib": (risk_out.slow_weights[-1] * risk_out.fast_ood_logit).astype(np.float32),
                "state_trace": pred["state_trace"].astype(np.int8),
                "composite_margin": (
                    pred["composite_margin"].astype(np.float32)
                    if pred["composite_margin"] is not None
                    else risk_out.total_logit.astype(np.float32)
                ),
                "vde_power": sd.vde_power.astype(np.float32),
                "coherence": sd.coherence.astype(np.float32),
            }

        # --- STAGE 5: STRICTLY POST-REVEAL UPDATES ---
        band_used = pred["band_used"]
        if len(t_grid) > 0 and math.isfinite(peak_margin) and peak_margin > SENTINEL_SCORE + 1.0:
            self.policy.reveal_and_update(
                is_disrupt=out.is_disrupt,
                peak_margin=peak_margin,
                triggered=(alarm_time is not None),
                ip_band=sd.ip_band,
                rank=rank,
                shot_id=sid,
                times=t_grid if not out.is_disrupt else None,
                scores=risk_out.total_logit if not out.is_disrupt else None,
                X=sd.X if not out.is_disrupt else None,
                vde_power=sd.vde_power if not out.is_disrupt else None,
                coherence=sd.coherence if not out.is_disrupt else None,
                alarm_idx=alarm_idx,
                model_version=int(self.model.version),
            )
        else:
            # Advance rank safely without polluting normal peak distribution on empty trimmed shots
            self.policy.reveal_and_update(
                is_disrupt=True,
                peak_margin=0.0,
                triggered=False,
                ip_band=sd.ip_band,
                rank=rank,
            )

        refit_happened = False
        recal_n = 0
        fls_onset_ms = None
        era_str = get_east_era(sid) if cfg.target_device == "EAST" else str(cfg.target_device)
        qtr_str = get_east_quarter(sid) if cfg.target_device == "EAST" else str(cfg.target_device)
        if len(t_grid) > 0:
            upd = self.model.reveal_and_update(
                sd,
                is_disrupt=out.is_disrupt,
                down_time=down_time,
                risk_out=risk_out,
                outcome_kind=kind,
                alarm_idx=alarm_idx,
                shot_id=sid,
                rank=rank,
                ip_band=sd.ip_band,
                era=era_str,
            )
            fls_onset_ms = upd.get("fls_onset_ms")
            refit_happened = bool(upd.get("refit_happened", False))
            if refit_happened:
                self._refit_count += 1
                gap = upd.get("train_vs_oof_auc_gap")
                tr_a = upd.get("train_auc")
                oo_a = upd.get("oof_auc")
                if gap is not None and math.isfinite(float(gap)):
                    self._refit_oof_gaps.append(float(gap))
                if tr_a is not None and math.isfinite(float(tr_a)):
                    self._refit_train_aucs.append(float(tr_a))
                if oo_a is not None and math.isfinite(float(oo_a)):
                    self._refit_oof_aucs.append(float(oo_a))
                recal_n = int(self.policy.recalibrate(self.model.make_oof_scorer(), int(upd["version"])))
                self._recal_total += recal_n

        scored_record: Dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
            "is_warmup": bool(is_warmup),
            "is_disrupt": bool(out.is_disrupt),
            "down_time": None if down_time is None else float(down_time),
            "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
            "alarm_time": None if alarm_time is None else float(alarm_time),
            "threshold": float(tau_warn) if math.isfinite(tau_warn) else None,
            "outcome_kind": str(kind),
            "lead_ms": None if lead_ms is None else float(lead_ms),
            "timely_peak": float(timely_peak) if math.isfinite(timely_peak) else SENTINEL_SCORE,
            "margin_peak": float(margin_peak) if math.isfinite(margin_peak) else SENTINEL_SCORE,
            "composite_timely_peak": float(comp_peak) if math.isfinite(comp_peak) else SENTINEL_SCORE,
            "trigger_branch": str(pred["trigger_branch"]),
            "dominant_pathway": str(pred["dominant_pathway"]),
            "pathway_attrib_at_alarm": [round(float(x), 4) for x in pred["attrib_vec"]],
            "ip_band_causal": str(sd.ip_band),
            "band_used": str(band_used),
            "era": era_str,
            "quarter": qtr_str,
            "fls_onset_ms": None if fls_onset_ms is None else float(fls_onset_ms),
            "model_version": int(self.model.version),
            "refit_happened": bool(refit_happened),
            "recal_n": int(recal_n),
            "predict_ms": float(pred_ms),
        }
        return issued_record, scored_record, trace_payload

    def run_stream(
        self,
        shot_ids: Sequence[int],
        *,
        audit_meta: Optional[Dict[int, Dict[str, Any]]] = None,
        warm_start_shots: Optional[Sequence[int]] = None,
        ledger_stem: Optional[Path] = None,
        capture_trace_shots: Optional[Set[int]] = None,
        progress_every: int = 0,
    ) -> Dict[str, Any]:
        """Run strictly chronological zero-cold-start (or warm-start) evaluation over `shot_ids`."""
        eval_ids = [int(s) for s in shot_ids]
        warm_ids = [int(s) for s in (warm_start_shots or [])]
        if warm_ids and not set(warm_ids).isdisjoint(set(eval_ids)):
            overlap = sorted(set(warm_ids) & set(eval_ids))[:5]
            raise ValueError(f"Leakage error: warm_start_shots overlaps eval shot_ids: {overlap}")

        self._reset_state()
        t0 = time.perf_counter()

        for sid in warm_ids:
            self._step_shot(sid, is_warmup=True, capture_trace=False)

        issued_records: List[Dict[str, Any]] = []
        scored_records: List[Dict[str, Any]] = []
        captured_traces: Dict[int, Dict[str, Any]] = {}
        pred_latencies: List[float] = []
        trace_set = set(int(x) for x in (capture_trace_shots or ()))

        for idx, sid in enumerate(eval_ids, 1):
            iss, sco, tr = self._step_shot(sid, is_warmup=False, capture_trace=(sid in trace_set))
            issued_records.append(iss)
            scored_records.append(sco)
            pred_latencies.append(float(iss["predict_ms"]))
            if tr is not None:
                captured_traces[int(sid)] = tr
            if progress_every > 0 and (idx % progress_every == 0 or idx == len(eval_ids)):
                elapsed = time.perf_counter() - t0
                print(
                    f"  [{self.cfg.name}] {idx}/{len(eval_ids)} shots ({elapsed:.1f}s) "
                    f"ver={self.model.version} refits={self._refit_count} recal={self._recal_total}",
                    flush=True,
                )

        elapsed_total = time.perf_counter() - t0
        if audit_meta is None and self.cfg.target_device == "EAST":
            audit_meta = build_east_audit_table(data_root=self.data_root)

        metrics = evaluate_stream_sota(
            scored_records,
            deadline_ms=self.cfg.deadline_ms,
            near_upper_ms=self.cfg.near_upper_ms,
            audit_meta=audit_meta,
            rolling_window=100,
        )

        trimmed_detectable_metrics = None
        if self.cfg.trim_start_sec is not None:
            cutoff = float(self.cfg.trim_start_sec) + self.cfg.deadline_ms / 1000.0
            det_rows = [
                r
                for r in scored_records
                if (not r["is_disrupt"]) or (r["down_time"] is not None and float(r["down_time"]) > cutoff)
            ]
            trimmed_detectable_metrics = evaluate_stream_sota(
                det_rows,
                deadline_ms=self.cfg.deadline_ms,
                near_upper_ms=self.cfg.near_upper_ms,
                audit_meta=audit_meta,
                rolling_window=100,
            )

        ledger_info = None
        if ledger_stem is not None:
            ledger_info = write_sealed_ledger(ledger_stem, issued_records, scored_records)

        runtime_stats = {
            "n_eval_shots": len(eval_ids),
            "n_warm_shots": len(warm_ids),
            "n_features": N_FEATURES,
            "param_count": int(self.model.param_count),
            "elapsed_sec": float(elapsed_total),
            "mean_predict_ms": float(np.mean(pred_latencies)) if pred_latencies else 0.0,
            "p50_predict_ms": float(np.median(pred_latencies)) if pred_latencies else 0.0,
            "p95_predict_ms": float(np.percentile(pred_latencies, 95)) if pred_latencies else 0.0,
            "n_refits": int(self._refit_count),
            "recal_total_shots": int(self._recal_total),
            "final_version": int(self.model.version),
            "final_mix": float(self.model.target_mix),
            "fast_hygiene_violations": int(self._fast_hygiene_violations),
            "mean_train_auc": float(np.mean(self._refit_train_aucs)) if self._refit_train_aucs else None,
            "mean_oof_auc": float(np.mean(self._refit_oof_aucs)) if self._refit_oof_aucs else None,
            "mean_train_vs_oof_auc_gap": float(np.mean(self._refit_oof_gaps)) if self._refit_oof_gaps else None,
            "max_train_vs_oof_auc_gap": float(np.max(self._refit_oof_gaps)) if self._refit_oof_gaps else None,
        }

        return {
            "config": self.cfg.serialize(),
            "config_sha256": self.cfg.config_sha256(),
            "metrics": metrics,
            "trimmed_detectable_metrics": trimmed_detectable_metrics,
            "runtime": runtime_stats,
            "ledger": ledger_info,
            "issued_records": issued_records,
            "scored_records": scored_records,
            "captured_traces": captured_traces,
        }


# ---------------------------------------------------------------------------
# Strict Causality Self-Test (Cross-Shot + Intra-Shot Prefix Truncation)
# ---------------------------------------------------------------------------


def verify_phys_sota_causality(
    bundle: PhysSourceBundle,
    cfg: PhysSotaConfig,
    sample_shots: Sequence[int],
    *,
    cache: Optional[PhysicsFeatureCache] = None,
) -> Dict[str, Any]:
    """Verify strict cross-shot future invariance, intra-shot prefix truncation, & fast-weight reset."""
    ids = [int(s) for s in sample_shots]
    if len(ids) < 6:
        raise ValueError("Need at least 6 sample shots for causality verification")

    fcache = cache if cache is not None else PhysicsFeatureCache(enabled=True)

    # 1. Cross-shot future-shot invariance
    eng_full = PhysSotaEngine(bundle, cfg, cache=fcache)
    res_full = eng_full.run_stream(ids)
    k = len(ids) // 2
    eng_short = PhysSotaEngine(bundle, cfg, cache=fcache)
    res_short = eng_short.run_stream(ids[:k])

    for i in range(k):
        a = res_full["issued_records"][i]
        b = res_short["issued_records"][i]
        for key in ("shot", "alarm_time", "threshold", "shot_peak", "scores_sha256", "model_version"):
            if a[key] != b[key]:
                raise AssertionError(f"Cross-shot causality mismatch at idx {i} key={key}: {a[key]} vs {b[key]}")

    # 2. Intra-shot prefix-truncation invariance (at warmed engine state rank = k)
    test_sid = ids[k]
    sig_full = fcache.load_signals("EAST", test_sid)
    sd_full = batch_extract(sig_full, stride=cfg.stride, source_scales=bundle.source_scales)
    pred_full = eng_short._score_single_shot_causal(sd_full, k + 1)

    cuts = (25, 65, 180) if not eng_short.tcfg.use_regime_bands else (105, 180, 320)
    max_diff = 0.0
    tested_cuts = []
    for t_cut in cuts:
        if len(sig_full.times) <= t_cut:
            continue
        sig_trunc = ShotSignals(
            device=sig_full.device,
            shot=sig_full.shot,
            times=sig_full.times[:t_cut].copy(),
            values=sig_full.values[:t_cut].copy(),
            available=sig_full.available[:t_cut].copy(),
            masks={mk: mv[:t_cut].copy() for mk, mv in sig_full.masks.items()},
            ip_A=sig_full.ip_A[:t_cut].copy(),
            rate=sig_full.rate,
            start_time=sig_full.start_time,
            meta=dict(sig_full.meta),
        )
        sd_trunc = batch_extract(sig_trunc, stride=cfg.stride, source_scales=bundle.source_scales)
        pred_trunc = eng_short._score_single_shot_causal(sd_trunc, k + 1)
        g_cut = len(sd_trunc.times_grid)
        sc_diff = float(
            np.max(np.abs(pred_full["risk_out"].total_logit[:g_cut] - pred_trunc["risk_out"].total_logit))
        )
        pw_diff = float(
            np.max(np.abs(pred_full["risk_out"].pathway_logits[:g_cut] - pred_trunc["risk_out"].pathway_logits))
        )
        max_diff = max(max_diff, sc_diff, pw_diff)
        tested_cuts.append({"t_cut": t_cut, "g_cut": g_cut, "score_max_diff": sc_diff, "pathway_max_diff": pw_diff})
        if sc_diff > 1e-5 or pw_diff > 1e-5:
            raise AssertionError(
                f"Intra-shot future leakage at t_cut={t_cut}: score_diff={sc_diff}, pathway_diff={pw_diff}"
            )

    return {
        "cross_shot_exact_match": True,
        "intra_shot_max_diff": float(max_diff),
        "fast_hygiene_violations": int(res_full["runtime"]["fast_hygiene_violations"]),
        "tested_cuts": tested_cuts,
    }


__all__ = [
    "ATTRIB_LABELS",
    "EXTENDED_FPR_TARGETS",
    "DualArchFastSlowFusion",
    "PhysSotaConfig",
    "PhysSotaEngine",
    "PhysSourceBundle",
    "build_or_load_source_bundle",
    "check_sota_bar",
    "compute_pauc_mcclish",
    "compute_pauc_shen",
    "evaluate_stream_sota",
    "verify_phys_sota_causality",
]

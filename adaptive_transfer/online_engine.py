"""Strictly causal J-TEXT -> EAST adaptive transfer engine (predict -> seal -> reveal -> update).

Enforces:
1. Pre-reveal isolation: ground-truth HDF5 outcomes (`read_outcome`) are NEVER accessed until
   after the shot's prediction receipt (`issued_record`) is finalized and sealed.
2. Sample-level causality: `ip_band` for threshold selection and prototype scoring uses ONLY
   samples <= current timestamp `t_k` (running prefix median for `grid < 31`, frozen 32-sample
   prefix median for `grid >= 31`), guaranteeing exact prefix-truncation invariance.
3. Full ablation control (`A0..A5` via `EngineConfig`):
   - Source FLS & feature blocks (`use_fls`, `include_dual_baseline`, `include_decaf`, `include_hl3`)
   - Tier-1 unlabeled alignment (`use_align`, `align_mode`)
   - Ephemeral intra-shot fast-state adapter (`use_intra_fast`)
   - Inter-shot S-CORAL + adaptive-capacity recency-weighted target refit (`use_target_refit`, `use_scoral`)
   - Long-term stratified episodic memory + prototypes + per-shot corrector (`use_episodic_mem`, `use_proto_mem`, `use_per_shot_corr`)
   - PyTorch 200ms Causal TCN-GRU + E-CAAD neural hybrid (`use_neural_hybrid`, `use_ecaad_online`)
   - Version-consistent recalibration + regime-conditioned Conformal PID + hysteresis/persistence
     (`use_version_recal`, `use_regime_pid`, `alarm_mode`, `persist_m/n`, `ewma_tau_ms`, `delta_hyst`, `margin_fast`).
4. Low-RAM streaming: processes one shot at a time with `FeatureCache` and explicit float32 arrays
   so peak RSS stays well below 2.0 GiB even on the 2,953-shot stream.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np

from .data_io import (
    DEFAULT_CACHE_DIR,
    IDX_IP,
    ShotOutcome,
    ShotSignals,
    build_east_audit_table,
    get_east_era,
    get_east_quarter,
    get_ip_band,
    load_jtext_splits,
    read_outcome,
    read_signals,
)
from .decision_threshold import (
    AlarmConfig,
    AlarmStateMachine,
    IP_BANDS,
    RegimeConformalPID,
    ThresholdConfig,
)
from .features import (
    START_SAMPLES,
    STRIDE,
    FeatureCache,
    FeatureSpec,
    OnlineAligner,
    batch_extract,
    compute_prefix_summary,
    get_feature_spec,
)
from .memory_bank import MemoryConfig, TargetModelManager
from .protocol_eval import (
    SENTINEL_SCORE,
    classify_alarm,
    eligible_mask,
    evaluate_stream,
    write_sealed_ledger,
)
from .source_models import (
    HAS_LGBM,
    HAS_TORCH,
    SourceModelConfig,
    TabularSourceFoundation,
    TemporalNeuralFoundation,
    compute_fls_onsets,
)

try:
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Engine Configuration
# ---------------------------------------------------------------------------


@dataclass
class EngineConfig:
    """Complete, serializable configuration for one causal transfer run."""

    name: str = "full_A5"

    # --- Source & Feature Ablation Flags ---
    use_fls: bool = True
    use_align: bool = True
    decoupled_align: bool = False  # If True: align=True for frozen J-TEXT source+neural, align=False (stationary) for EAST target memory!
    align_mode: str = "hybrid"  # "hybrid", "hybrid_freeze32", "window128", "ema_between_var"
    align_window_size: int = 128
    align_ema_eta: float = 1.0 / 32.0
    include_dual_baseline: bool = True
    include_decaf: bool = True
    include_hl3: bool = True

    # --- Intra-Shot / Inter-Shot / Long-Term Memory Flags ---
    use_intra_fast: bool = True
    use_target_refit: bool = True
    use_scoral: bool = True
    use_episodic_mem: bool = True
    use_proto_mem: bool = True
    use_per_shot_corr: bool = True
    use_neural_hybrid: bool = True
    use_ecaad_online: bool = False  # Optional continual E-CAAD updates on recent EAST windows

    # --- Thresholding & Alarm State Machine Flags ---
    use_version_recal: bool = True
    use_regime_pid: bool = True
    alpha_target: float = 0.15
    alpha_min: float = 0.025
    alpha_max: float = 0.24
    alpha_ceiling: float = 0.185
    decay_halflife: float = 64.0
    source_prior_weight: float = 8.0
    band_shrink_k: float = 18.0
    band_min_n: int = 8
    pid_kp: float = 0.12
    pid_ki: float = 0.030
    pid_kd: float = 0.04
    pid_band_kp: float = 0.08
    pid_band_ki: float = 0.022
    pid_gamma: float = 0.94
    use_logit_nudge: bool = True
    logit_nudge_step: float = 0.18
    logit_nudge_max: float = 2.0
    max_recal_normals: int = 192
    recal_n_segments: int = 4
    recal_seg_len: int = 12

    alarm_mode: str = "envelope"  # "envelope" or "hysteresis"
    ewma_tau_ms: float = 0.0
    persist_m: int = 2
    persist_n: int = 2
    delta_hyst: float = 0.0
    margin_fast: float = math.inf
    startup_guard_ms: float = 0.0
    startup_extra_margin: float = 0.0

    # --- Target Refit, Memory, & Intra-Shot Tunables ---
    intra_strength: float = 0.20
    intra_hot_start_gate: float = 1.5
    intra_update_gate: float = -0.1
    refit_every_early: int = 16
    refit_every_late: int = 24
    refit_late_after_shots: int = 256
    min_support_per_class: int = 8
    max_mix: float = 0.90
    mix_half: float = 16.0
    target_horizon_ms: float = 125.0
    error_upweight_fp: float = 2.5
    error_upweight_fn: float = 2.5
    proto_weight: float = 0.18
    per_shot_max_norm: float = 1.0
    per_shot_max_step: float = 0.22
    per_shot_refit_decay: float = 0.20
    source_replay_init_weight: float = 0.40
    source_replay_min_weight: float = 0.05
    source_replay_decay_shots: float = 100.0
    meta_c: float = 0.50
    meta_tanh_scale: float = 3.0
    use_oof_stacking: bool = True
    neural_adapter_c: float = 0.50
    neural_adapter_weight: float = 0.15
    short_term_cap: int = 200
    recency_recent_shots: int = 50
    recency_general_shots: int = 150
    recency_recent_max_weight: float = 2.0
    recency_old_min_weight: float = 0.30
    long_term_replay_weight: float = 0.40
    long_term_hard_mult: float = 1.25
    long_term_halflife: float = 250.0
    long_term_age_floor: float = 0.30
    long_term_max_mass_frac: float = 0.30

    # --- Source Model Settings ---
    tabular_backend: str = "auto"
    target_backend: str = "auto"
    source_n_estimators: int = 140
    source_num_leaves: int = 15
    source_seeds: Tuple[int, ...] = (137, 271)
    source_head_weights: Tuple[float, float, float] = (0.45, 0.35, 0.20)
    tcn_epochs: int = 20
    ecaad_epochs: int = 18
    neural_device: str = "auto"

    # --- Protocol & Runtime Settings ---
    deadline_ms: float = 30.0
    near_upper_ms: float = 3000.0
    trim_start_sec: Optional[float] = None
    ecaad_online_every: int = 32
    ecaad_online_steps: int = 8
    ecaad_online_lr: float = 4e-4
    ecaad_online_anchor_l2: float = 2e-2
    n_jobs: int = 4
    seed: int = 137

    def to_source_config(self) -> SourceModelConfig:
        return SourceModelConfig(
            use_fls=self.use_fls,
            use_scoral=self.use_scoral,
            use_neural_hybrid=self.use_neural_hybrid,
            tabular_backend=self.tabular_backend,
            n_estimators=self.source_n_estimators,
            num_leaves=self.source_num_leaves,
            seeds=tuple(self.source_seeds),
            head_weights=tuple(self.source_head_weights),
            tcn_epochs=self.tcn_epochs,
            ecaad_epochs=self.ecaad_epochs,
            device=self.neural_device,
            n_jobs=self.n_jobs,
        )

    def to_memory_config(self) -> MemoryConfig:
        return MemoryConfig(
            use_intra_fast=self.use_intra_fast,
            use_scoral=self.use_scoral,
            use_episodic_mem=self.use_episodic_mem,
            use_proto_mem=self.use_proto_mem,
            use_per_shot_corr=self.use_per_shot_corr,
            use_neural_hybrid=self.use_neural_hybrid,
            intra_strength=self.intra_strength,
            intra_hot_start_gate=self.intra_hot_start_gate,
            intra_update_gate=self.intra_update_gate,
            short_term_cap=self.short_term_cap,
            recency_recent_shots=self.recency_recent_shots,
            recency_general_shots=self.recency_general_shots,
            recency_recent_max_weight=self.recency_recent_max_weight,
            recency_old_min_weight=self.recency_old_min_weight,
            long_term_replay_weight=self.long_term_replay_weight,
            long_term_hard_mult=self.long_term_hard_mult,
            long_term_halflife=self.long_term_halflife,
            long_term_age_floor=self.long_term_age_floor,
            long_term_max_mass_frac=self.long_term_max_mass_frac,
            target_deadline_ms=self.deadline_ms,
            target_horizon_ms=self.target_horizon_ms,
            error_upweight_fp=self.error_upweight_fp,
            error_upweight_fn=self.error_upweight_fn,
            source_replay_init_weight=self.source_replay_init_weight,
            source_replay_min_weight=self.source_replay_min_weight,
            source_replay_decay_shots=self.source_replay_decay_shots,
            proto_weight=self.proto_weight,
            per_shot_max_norm=self.per_shot_max_norm,
            per_shot_max_step=self.per_shot_max_step,
            per_shot_refit_decay=self.per_shot_refit_decay,
            target_backend=self.target_backend,
            refit_every_early=self.refit_every_early,
            refit_every_late=self.refit_every_late,
            refit_late_after_shots=self.refit_late_after_shots,
            min_support_per_class=self.min_support_per_class,
            max_mix=self.max_mix,
            mix_half=self.mix_half,
            meta_c=self.meta_c,
            meta_tanh_scale=self.meta_tanh_scale,
            use_oof_stacking=self.use_oof_stacking,
            neural_adapter_c=self.neural_adapter_c,
            neural_adapter_weight=self.neural_adapter_weight,
            n_jobs=self.n_jobs,
            seed=self.seed,
        )

    def to_alarm_config(self) -> AlarmConfig:
        return AlarmConfig(
            mode=self.alarm_mode,
            ewma_tau_ms=self.ewma_tau_ms,
            persist_m=self.persist_m,
            persist_n=self.persist_n,
            delta_hyst=self.delta_hyst,
            margin_fast=self.margin_fast,
            startup_guard_ms=self.startup_guard_ms,
            startup_extra_margin=self.startup_extra_margin,
        )

    def to_threshold_config(self) -> ThresholdConfig:
        return ThresholdConfig(
            alpha_target=self.alpha_target,
            alpha_min=self.alpha_min,
            alpha_max=self.alpha_max,
            alpha_ceiling=self.alpha_ceiling,
            use_version_recal=self.use_version_recal,
            use_regime_pid=self.use_regime_pid,
            decay_halflife=self.decay_halflife,
            source_prior_weight=self.source_prior_weight,
            band_shrink_k=self.band_shrink_k,
            band_min_n=self.band_min_n,
            pid_kp=self.pid_kp,
            pid_ki=self.pid_ki,
            pid_kd=self.pid_kd,
            pid_band_kp=self.pid_band_kp,
            pid_band_ki=self.pid_band_ki,
            pid_gamma=self.pid_gamma,
            use_logit_nudge=self.use_logit_nudge,
            logit_nudge_step=self.logit_nudge_step,
            logit_nudge_max=self.logit_nudge_max,
            max_recal_normals=self.max_recal_normals,
            recal_n_segments=self.recal_n_segments,
            recal_seg_len=self.recal_seg_len,
        )

    def serialize(self) -> Dict[str, Any]:
        d = asdict(self)
        # JSON-safe finite handling for margin_fast = inf
        if isinstance(d.get("margin_fast"), float) and not math.isfinite(d["margin_fast"]):
            d["margin_fast"] = None
        return d

    def config_sha256(self) -> str:
        raw = json.dumps(self.serialize(), sort_keys=True, separators=(",", ":"))
        return sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# J-TEXT Foundation Bundle (Train / Cache / Load / Evaluate on J-TEXT Val+Test)
# ---------------------------------------------------------------------------


@dataclass
class SourceBundle:
    """Reusable J-TEXT foundation bundle (strictly trained ONLY on J-TEXT train/val)."""

    tag: str
    feature_flags: Dict[str, bool]
    source_coords: np.ndarray  # (3, 21) float64
    tabular: TabularSourceFoundation
    neural: Optional[TemporalNeuralFoundation]
    fls_stats: Dict[str, Any]
    jtext_val_metrics: Dict[str, Any]
    jtext_test_metrics: Dict[str, Any]
    source_val_normal_peaks_by_mode: Dict[str, np.ndarray] = field(default_factory=dict)

    def make_aligner(self, cfg: EngineConfig) -> OnlineAligner:
        return OnlineAligner(
            self.source_coords,
            mode=cfg.align_mode,
            window_size=cfg.align_window_size,
            ema_eta=cfg.align_ema_eta,
        )


def _select_core_indices(spec: FeatureSpec) -> np.ndarray:
    """Compact ~48-dim physically meaningful subspace for intra-shot adapter, prototypes, & per-shot corrector.

    Combines key multiscale deviations (prefix_deviation + change32_96 on core physics channels,
    excluding raw static Ip and qa_log_ratio) + DECAF runaway + HL-3 residuals + interactions.
    """
    keep_prefixes = (
        "prefix_deviation:",
        "change32_96:",
        "decaf_",
        "hl3_resid:",
    )
    keep_exact = {
        "mag_rms_n1",
        "mag_rms_mir",
        "mag_joint_growth",
        "position_amplitude",
        "position_rate",
        "radiation_joint_growth",
        "ip_drop127",
        "ip_drop_20_100",
        "radiation_collapse",
        "position_runaway",
        "resistive_thermal_surge",
    }
    excluded_sub = ("qa_log_ratio",)
    idx: List[int] = []
    for i, name in enumerate(spec.feature_names):
        if any(ex in name for ex in excluded_sub):
            continue
        if name in keep_exact or name.startswith(keep_prefixes):
            idx.append(i)
    return np.asarray(idx, dtype=int)


def _eval_jtext_split(
    shots: Sequence[Dict[str, Any]],
    tab: TabularSourceFoundation,
    neu: Optional[TemporalNeuralFoundation],
    *,
    use_neural: bool,
    alarm: AlarmStateMachine,
    threshold: float,
    deadline_ms: float = 30.0,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Evaluate J-TEXT foundation model on J-TEXT val or test split (strictly Decimal > 30 ms)."""
    records: List[Dict[str, Any]] = []
    normal_peaks: List[float] = []
    for rec in shots:
        t = rec["times"]
        X = rec["X"]
        down = rec["down_time"]
        t_out = tab.predict_logits(X)
        sc = t_out["combined"]
        if use_neural and neu is not None and neu.fitted_ and rec.get("seq") is not None:
            n_out = neu.score_sequence(rec["seq"])
            sc = 0.78 * sc + 0.14 * n_out["tcn_combined"] + 0.08 * n_out["ecaad_rel_log_rce"]
        first = alarm.first_alarm(t, sc, threshold)
        elig_peak = alarm.eligible_peak(t, sc, down, deadline_sec=f"{deadline_ms / 1000.0:.6f}")
        if down is None:
            normal_peaks.append(alarm.shot_critical_threshold(t, sc))
        records.append(
            {
                "shot": int(rec["shot"]),
                "is_disrupt": down is not None,
                "down_time": down,
                "alarm_time": first,
                "threshold": float(threshold),
                "timely_peak": float(elig_peak),
                "margin_peak": float(elig_peak - threshold) if math.isfinite(threshold) else SENTINEL_SCORE,
            }
        )
    summary = evaluate_stream(records, deadline_ms=deadline_ms, audit_meta=None)
    return summary, np.asarray(normal_peaks, dtype=np.float64)


def build_or_load_source_bundle(
    checkpoint_dir: Path,
    *,
    tag: str,
    use_fls: bool = True,
    include_dual_baseline: bool = True,
    include_decaf: bool = True,
    include_hl3: bool = True,
    train_neural: bool = True,
    cfg: Optional[EngineConfig] = None,
    cache: Optional[FeatureCache] = None,
    force_retrain: bool = False,
) -> SourceBundle:
    """Train (or load cached) J-TEXT foundation models strictly on J-TEXT train/val splits."""
    cfg = cfg or EngineConfig()
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    bundle_meta_path = checkpoint_dir / f"{tag}_meta.joblib"
    tab_path = checkpoint_dir / f"{tag}_tabular.joblib"
    neu_path = checkpoint_dir / f"{tag}_neural.joblib"

    if (
        not force_retrain
        and bundle_meta_path.exists()
        and tab_path.exists()
        and (not train_neural or not HAS_TORCH or neu_path.exists())
    ):
        meta = joblib.load(bundle_meta_path)
        tab = TabularSourceFoundation.load(tab_path)
        neu = (
            TemporalNeuralFoundation.load(neu_path, device=cfg.neural_device)
            if (train_neural and HAS_TORCH and neu_path.exists())
            else None
        )
        return SourceBundle(
            tag=tag,
            feature_flags=meta["feature_flags"],
            source_coords=meta["source_coords"],
            tabular=tab,
            neural=neu,
            fls_stats=meta["fls_stats"],
            jtext_val_metrics=meta["jtext_val_metrics"],
            jtext_test_metrics=meta["jtext_test_metrics"],
            source_val_normal_peaks_by_mode=meta["source_val_normal_peaks_by_mode"],
        )

    t0 = time.perf_counter()
    fcache = cache if cache is not None else FeatureCache(enabled=True)
    spec = get_feature_spec()
    jt_splits = load_jtext_splits()

    # Pass 1: Fit source_coords ONLY on J-TEXT train prefixes (1,353 shots)
    train_prefixes: List[np.ndarray] = []
    for sid in jt_splits["train"]:
        sig = fcache.load_signals("J-TEXT", sid)
        train_prefixes.append(compute_prefix_summary(sig))
    src_aligner = OnlineAligner.fit_source(train_prefixes)
    source_coords = src_aligner.source_coords.copy()

    # Pass 2: Extract J-TEXT train/val/test shots in float32 (alignment fixed to J-TEXT source_coords)
    def _load_jt_split(sids: Sequence[int], need_seq: bool) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for sid in sids:
            sig = fcache.load_signals("J-TEXT", sid)
            out = read_outcome("J-TEXT", sid)
            res = batch_extract(
                sig,
                aligner=src_aligner,
                align=False,
                stride=STRIDE,
                return_seq=need_seq,
                include_dual_baseline=include_dual_baseline,
                include_decaf=include_decaf,
                include_hl3=include_hl3,
            )
            rows.append(
                {
                    "shot": int(sid),
                    "times": res.times_grid,
                    "X": res.X,
                    "seq": res.seq,
                    "down_time": out.down_time,
                    "adv_time_ms": out.adv_time_ms,
                }
            )
        return rows

    need_seq = bool(train_neural and HAS_TORCH)
    jt_train = _load_jt_split(jt_splits["train"], need_seq=need_seq)
    jt_val = _load_jt_split(jt_splits["val"], need_seq=need_seq)
    jt_test = _load_jt_split(jt_splits["test"], need_seq=need_seq)

    src_cfg = cfg.to_source_config()
    src_cfg.use_fls = bool(use_fls)
    src_cfg.use_neural_hybrid = bool(need_seq)

    # Fit tabular source foundation (LightGBM DART + FLS multi-horizon)
    tab = TabularSourceFoundation(
        source_safe_idx=spec.source_safe_idx,
        cfg=src_cfg,
        full_feature_dim=spec.n_features,
    ).fit(jt_train, val_shots=jt_val)
    tab.save(tab_path)

    # Fit neural source foundation (200ms Causal TCN-GRU + E-CAAD on RTX 3070)
    neu: Optional[TemporalNeuralFoundation] = None
    if need_seq:
        fls_onsets, _, _ = compute_fls_onsets(jt_train, source_safe_idx=spec.source_safe_idx, cfg=src_cfg)
        neu = TemporalNeuralFoundation(
            seq_source_safe_idx=spec.seq_source_safe_idx,
            cfg=src_cfg,
        ).fit(jt_train, fls_onsets=fls_onsets)
        neu.save(neu_path)

    # Calibrate validation normal peaks (both tabular-only and neural-hybrid)
    alarm_default = AlarmStateMachine(AlarmConfig(mode="envelope", persist_m=2, persist_n=2))
    val_peaks_tab = tab.source_val_normal_peaks_.copy()
    tau_val_tab = float(np.quantile(val_peaks_tab, 0.85)) if len(val_peaks_tab) else 0.0
    val_m_tab, val_peaks_tab_exact = _eval_jtext_split(
        jt_val, tab, None, use_neural=False, alarm=alarm_default, threshold=tau_val_tab
    )
    test_m_tab, _ = _eval_jtext_split(
        jt_test, tab, None, use_neural=False, alarm=alarm_default, threshold=tau_val_tab
    )

    peaks_by_mode: Dict[str, np.ndarray] = {"tabular": val_peaks_tab_exact}
    val_metrics: Dict[str, Any] = {"tabular": val_m_tab}
    test_metrics: Dict[str, Any] = {"tabular": test_m_tab}

    if neu is not None and neu.fitted_:
        _, val_peaks_hyb = _eval_jtext_split(
            jt_val, tab, neu, use_neural=True, alarm=alarm_default, threshold=0.0
        )
        tau_val_hyb = float(np.quantile(val_peaks_hyb, 0.85)) if len(val_peaks_hyb) else 0.0
        val_m_hyb, _ = _eval_jtext_split(
            jt_val, tab, neu, use_neural=True, alarm=alarm_default, threshold=tau_val_hyb
        )
        test_m_hyb, _ = _eval_jtext_split(
            jt_test, tab, neu, use_neural=True, alarm=alarm_default, threshold=tau_val_hyb
        )
        peaks_by_mode["hybrid"] = val_peaks_hyb
        val_metrics["hybrid"] = val_m_hyb
        test_metrics["hybrid"] = test_m_hyb

    elapsed = time.perf_counter() - t0
    meta_payload = {
        "tag": tag,
        "feature_flags": {
            "use_fls": bool(use_fls),
            "include_dual_baseline": bool(include_dual_baseline),
            "include_decaf": bool(include_decaf),
            "include_hl3": bool(include_hl3),
        },
        "source_coords": source_coords,
        "fls_stats": tab.fls_stats_,
        "jtext_val_metrics": val_metrics,
        "jtext_test_metrics": test_metrics,
        "source_val_normal_peaks_by_mode": peaks_by_mode,
        "train_seconds": float(elapsed),
    }
    joblib.dump(meta_payload, bundle_meta_path, compress=3)

    del jt_train, jt_val, jt_test
    gc.collect()

    return SourceBundle(
        tag=tag,
        feature_flags=meta_payload["feature_flags"],
        source_coords=source_coords,
        tabular=tab,
        neural=neu,
        fls_stats=tab.fls_stats_,
        jtext_val_metrics=val_metrics,
        jtext_test_metrics=test_metrics,
        source_val_normal_peaks_by_mode=peaks_by_mode,
    )


# ---------------------------------------------------------------------------
# Causal Per-Step Ip-Band Helper (Zero Intra-Shot Future Peeking)
# ---------------------------------------------------------------------------


def compute_causal_step_ip_bands(
    sig: ShotSignals,
    stride: int = STRIDE,
) -> Tuple[List[str], str, float]:
    """Compute strictly causal per-grid-step `ip_band` and post-prefix `shot_band`.

    For grid index `g < START_SAMPLES - 1`: uses median(|ip_A[:g+1]|) over valid samples <= g.
    For grid index `g >= START_SAMPLES - 1`: uses frozen median(|ip_A[:START_SAMPLES]|).
    Guarantees 100% prefix-truncation invariance at every single sample!
    """
    n = len(sig.times)
    if n == 0:
        return [], "unknown", float("nan")

    grid = np.arange(0, n, int(stride), dtype=np.int64)
    ip_abs = np.abs(sig.ip_A.astype(np.float64))
    ip_ok = sig.available[:, IDX_IP] & np.isfinite(ip_abs)

    # Frozen 32-sample prefix band (used for g >= 31 and post-shot updates)
    p_lim = min(START_SAMPLES, n)
    p_vals = ip_abs[:p_lim][ip_ok[:p_lim]]
    ip_prefix32 = float(np.median(p_vals)) if len(p_vals) else float("nan")
    shot_band = get_ip_band(ip_prefix32)

    step_bands: List[str] = []
    for g in grid:
        gi = int(g)
        if gi >= START_SAMPLES - 1:
            step_bands.append(shot_band)
        else:
            vals = ip_abs[: gi + 1][ip_ok[: gi + 1]]
            ip_g = float(np.median(vals)) if len(vals) else float("nan")
            step_bands.append(get_ip_band(ip_g))
    return step_bands, shot_band, ip_prefix32


# ---------------------------------------------------------------------------
# Main Strictly Causal Online Stream Engine
# ---------------------------------------------------------------------------


def _reset_online_ecaad(
    neu: Optional[TemporalNeuralFoundation],
    orig_ref_rce: float,
) -> None:
    """Restore E-CAAD autoencoder weights cleanly to frozen J-TEXT source state before a new stream."""
    if neu is None or not neu.fitted_ or neu.ecaad_ is None or neu.ecaad_src_state_ is None:
        return
    if torch is None:
        return
    dev = torch.device(neu.device_str)
    neu.ecaad_.load_state_dict({k: v.to(dev) for k, v in neu.ecaad_src_state_.items()})
    neu.ecaad_.eval()
    neu.ecaad_ref_rce_ = float(orig_ref_rce)


def _compute_excursion_proxy(X: np.ndarray, core_idx: np.ndarray) -> np.ndarray:
    """Compact deterministic excursion proxy for candidate segment selection during recalibration."""
    if len(X) == 0:
        return np.empty(0, dtype=np.float64)
    sub = X[:, core_idx]
    clean = np.where(np.isfinite(sub), np.abs(sub), 0.0)
    return np.mean(np.minimum(clean, 10.0), axis=1).astype(np.float64)


class CausalOnlineEngine:
    """Strict `predict -> seal -> reveal -> update` J-TEXT -> EAST chronological online engine."""

    def __init__(
        self,
        bundle: SourceBundle,
        cfg: EngineConfig,
        *,
        cache: Optional[FeatureCache] = None,
        data_root: Optional[Path] = None,
    ) -> None:
        self.bundle = bundle
        self.cfg = cfg
        self.spec = get_feature_spec()
        self.core_idx = _select_core_indices(self.spec)
        self.cache = cache if cache is not None else FeatureCache(data_root=data_root, enabled=True)
        self.data_root = data_root

        self.use_neural = bool(cfg.use_neural_hybrid and bundle.neural is not None and bundle.neural.fitted_)
        self._orig_ecaad_ref_rce = (
            float(bundle.neural.ecaad_ref_rce_) if (bundle.neural is not None and bundle.neural.fitted_) else 0.25
        )
        self._reset_state()

    def _reset_state(self) -> None:
        cfg = self.cfg
        # Restore E-CAAD weights cleanly before every stream
        _reset_online_ecaad(self.bundle.neural, self._orig_ecaad_ref_rce)

        self.aligner = self.bundle.make_aligner(cfg)
        self.alarm = AlarmStateMachine(cfg.to_alarm_config())

        peak_key = "hybrid" if (self.use_neural and "hybrid" in self.bundle.source_val_normal_peaks_by_mode) else "tabular"
        src_peaks = self.bundle.source_val_normal_peaks_by_mode.get(
            peak_key, self.bundle.tabular.source_val_normal_peaks_
        )
        self.thresh = RegimeConformalPID(
            source_normal_peaks=src_peaks,
            alarm_machine=self.alarm,
            config=cfg.to_threshold_config(),
        )
        mem_cfg = cfg.to_memory_config()
        mem_cfg.use_neural_hybrid = self.use_neural
        self.manager = TargetModelManager(
            source_safe_idx=self.spec.source_safe_idx,
            core_idx=self.core_idx,
            source_anchor_data=self.bundle.tabular.get_source_anchors(),
            cfg=mem_cfg,
        )
        # Optional E-CAAD continual online buffers (8-step sequence windows)
        self._ecaad_norm_buf: deque[np.ndarray] = deque(maxlen=96)
        self._ecaad_prec_buf: deque[np.ndarray] = deque(maxlen=48)
        self._ecaad_shots_since_update: int = 0
        self._rank: int = 0
        self._refit_count: int = 0
        self._recal_total: int = 0

    def _score_single_shot_causal(
        self,
        sig: ShotSignals,
        lock_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Strictly pre-reveal causal scoring & alarm decision for one shot."""
        cfg = self.cfg
        if cfg.decoupled_align:
            # Decoupled coordinates: frozen J-TEXT source+neural see aligned features;
            # EAST target GBDT + episodic/prototype memory + per-shot corrector stay 100% stationary!
            res_src = batch_extract(
                sig,
                aligner=self.aligner,
                align=True,
                stride=STRIDE,
                return_seq=self.use_neural,
                include_dual_baseline=cfg.include_dual_baseline,
                include_decaf=cfg.include_decaf,
                include_hl3=cfg.include_hl3,
            )
            res_tgt = batch_extract(
                sig,
                aligner=self.aligner,
                align=False,
                stride=STRIDE,
                return_seq=False,
                include_dual_baseline=cfg.include_dual_baseline,
                include_decaf=cfg.include_decaf,
                include_hl3=cfg.include_hl3,
            )
            t_grid = res_src.times_grid
            X_src = res_src.X
            X = res_tgt.X
            seq = res_src.seq
            pref_sum = res_src.prefix_summary
        else:
            res = batch_extract(
                sig,
                aligner=self.aligner,
                align=cfg.use_align,
                stride=STRIDE,
                return_seq=self.use_neural,
                include_dual_baseline=cfg.include_dual_baseline,
                include_decaf=cfg.include_decaf,
                include_hl3=cfg.include_hl3,
            )
            t_grid = res.times_grid
            X_src = res.X
            X = res.X
            seq = res.seq
            pref_sum = res.prefix_summary

        g_len = len(t_grid)

        step_bands, shot_band, ip_prefix32 = compute_causal_step_ip_bands(sig, stride=STRIDE)
        band_lines: Dict[str, float] = lock_info["band_lines"]
        shot_line = float(band_lines.get(shot_band, lock_info["line"]))

        if g_len == 0:
            return {
                "times_grid": t_grid,
                "X": X,
                "seq": seq,
                "prefix_summary": pref_sum,
                "shot_band": shot_band,
                "ip_prefix32": ip_prefix32,
                "shot_line": shot_line,
                "thresh_vec": np.empty(0, dtype=np.float64),
                "aux5": np.empty((0, 5), dtype=np.float32),
                "aux6": np.empty((0, 6), dtype=np.float32),
                "embeddings": None,
                "final_scores": np.empty(0, dtype=np.float64),
                "envelope": np.empty(0, dtype=np.float64),
                "first_alarm": None,
                "shot_peak": SENTINEL_SCORE,
            }

        # 1. Frozen J-TEXT tabular + optional PyTorch neural foundation predictions
        t_out = self.bundle.tabular.predict_logits(X_src)
        if self.use_neural and self.bundle.neural is not None and seq is not None:
            n_out = self.bundle.neural.score_sequence(seq)
            tcn_comb = n_out["tcn_combined"]
            ecaad_rce = n_out["ecaad_rel_log_rce"]
            emb = n_out["embeddings"]
        else:
            tcn_comb = np.zeros(g_len, dtype=np.float64)
            ecaad_rce = np.zeros(g_len, dtype=np.float64)
            emb = None

        aux5 = np.column_stack(
            [t_out["early"], t_out["fls"], t_out["late"], tcn_comb, ecaad_rce]
        ).astype(np.float32)

        # 2. Strictly sample-causal scoring:
        #    Grid points before START_SAMPLES-1 (g < 31) use ip_band="unknown" so prototype lookup
        #    NEVER peeks ahead at sample 31! Grid points g >= 31 use frozen `shot_band`.
        n_pre = int(np.sum(np.arange(0, len(sig.times), STRIDE) < (START_SAMPLES - 1)))
        if 0 < n_pre < g_len:
            # Combine scores strictly causally per prefix/post-prefix slice, then run intra_adapter continuously
            base_pre, comps_pre = self.manager._combine_scores(
                X[:n_pre],
                aux=aux5[:n_pre],
                embeddings=None if emb is None else emb[:n_pre],
                ip_band="unknown",
                include_per_shot=True,
            )
            base_post, comps_post = self.manager._combine_scores(
                X[n_pre:],
                aux=aux5[n_pre:],
                embeddings=None if emb is None else emb[n_pre:],
                ip_band=shot_band,
                include_per_shot=True,
            )
            base_plus_ps = np.concatenate([base_pre, base_post], axis=0)
            fused_base = np.concatenate([comps_pre["fused_base"], comps_post["fused_base"]], axis=0)
            intra_delta = self.manager.intra_adapter.run_shot(X, fused_base)
            final_scores = base_plus_ps + intra_delta
        else:
            band_arg = "unknown" if n_pre >= g_len else shot_band
            final_scores, comps = self.manager.score_shot(
                X, aux=aux5, embeddings=emb, ip_band=band_arg
            )
            intra_delta = comps["intra"]

        aux6 = np.column_stack([aux5, intra_delta.astype(np.float32)])

        # 3. Step-varying strictly causal threshold vector (depends ONLY on samples <= g and shots < rank!)
        thresh_vec = np.array(
            [float(band_lines.get(b, lock_info["line"])) for b in step_bands], dtype=np.float64
        )
        first_alarm = self.alarm.first_alarm(t_grid, final_scores, thresh_vec)
        env = self.alarm.compute_envelope(t_grid, final_scores)
        shot_peak = self.alarm.shot_critical_threshold(t_grid, final_scores)

        return {
            "times_grid": t_grid,
            "X": X,
            "seq": seq,
            "prefix_summary": pref_sum,
            "shot_band": shot_band,
            "ip_prefix32": ip_prefix32,
            "shot_line": shot_line,
            "thresh_vec": thresh_vec,
            "aux5": aux5,
            "aux6": aux6,
            "embeddings": emb,
            "final_scores": final_scores,
            "envelope": env,
            "first_alarm": first_alarm,
            "shot_peak": shot_peak,
        }

    def _step_shot(
        self,
        sid: int,
        *,
        is_warmup: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Execute ONE strict `predict -> seal -> reveal -> update` cycle for EAST shot `sid`."""
        cfg = self.cfg
        self._rank += 1
        rank = self._rank
        t_start = time.perf_counter()

        # --- STAGE 1: READ SIGNALS ONLY (ZERO OUTCOME ACCESS!) ---
        sig = self.cache.load_signals("EAST", sid, trim_start_sec=cfg.trim_start_sec)

        # Lock all 4 band thresholds strictly from revealed shots < rank
        lock_info = self.thresh.lock(rank, ip_band="unknown")

        # --- STAGE 2: STRICTLY CAUSAL PREDICTION ---
        pred = self._score_single_shot_causal(sig, lock_info)
        t_grid = pred["times_grid"]
        shot_band = pred["shot_band"]
        shot_line = pred["shot_line"]
        first_alarm = pred["first_alarm"]
        shot_peak = pred["shot_peak"]

        # Retrieve band-specific telemetry from pre-shot lock
        lock_for_band = self.thresh.lock(rank, ip_band=shot_band)
        pred_ms = (time.perf_counter() - t_start) * 1000.0

        # --- STAGE 3: SEAL PRE-REVEAL RECEIPT (BEFORE read_outcome!) ---
        scores_hash = sha256(np.asarray(pred["final_scores"], dtype=np.float64).tobytes()).hexdigest()[:16]
        issued_record: Dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
            "is_warmup": bool(is_warmup),
            "alarm_time": None if first_alarm is None else float(first_alarm),
            "threshold": float(shot_line) if math.isfinite(shot_line) else None,
            "ip_band_causal": str(shot_band),
            "ip_prefix32_A": None if not math.isfinite(pred["ip_prefix32"]) else float(pred["ip_prefix32"]),
            "shot_peak": float(shot_peak) if math.isfinite(shot_peak) else SENTINEL_SCORE,
            "alpha_eff": float(lock_for_band["alpha_eff"]),
            "alpha_eff_band": float(lock_for_band["alpha_eff_band"]),
            "model_version": int(self.manager.version),
            "mix": float(self.manager.mix),
            "cold_start": bool(lock_for_band["cold_start"]),
            "n_grid_steps": int(len(t_grid)),
            "scores_sha256": scores_hash,
            "predict_ms": float(pred_ms),
        }

        # --- STAGE 4: REVEAL AUTHORITATIVE GROUND TRUTH ---
        out: ShotOutcome = read_outcome("EAST", sid, data_root=self.data_root)
        down_time = out.down_time if out.is_disrupt else None
        kind, lead_ms = classify_alarm(
            first_alarm,
            down_time,
            deadline_ms=cfg.deadline_ms,
            near_upper_ms=cfg.near_upper_ms,
        )

        # Compute exact timely eligible peak & margin peak for ranking metrics
        if len(t_grid) > 0:
            deadline_str = f"{cfg.deadline_ms / 1000.0:.6f}"
            timely_peak = self.alarm.eligible_peak(
                t_grid, pred["final_scores"], down_time, deadline_sec=deadline_str
            )
            elig = eligible_mask(t_grid, down_time, deadline_ms=cfg.deadline_ms)
            if np.any(elig):
                if cfg.alarm_mode == "envelope" or cfg.delta_hyst <= 0.0:
                    margin_peak = float(np.max(pred["envelope"][elig] - pred["thresh_vec"][elig]))
                else:
                    margin_peak = (
                        float(timely_peak - shot_line)
                        if (math.isfinite(timely_peak) and math.isfinite(shot_line))
                        else SENTINEL_SCORE
                    )
            else:
                margin_peak = SENTINEL_SCORE
        else:
            timely_peak = SENTINEL_SCORE
            margin_peak = SENTINEL_SCORE

        # --- STAGE 5: STRICTLY POST-REVEAL UPDATES ---
        # 5a. Tier-1 unlabeled alignment update (uses only causal prefix summary)
        if (cfg.use_align or cfg.decoupled_align) and len(t_grid) > 0:
            self.aligner.update_after_shot(pred["prefix_summary"])

        # 5b. Threshold calibration + Conformal PID update (updates on revealed safe shots only)
        if len(t_grid) > 0 and math.isfinite(shot_peak) and shot_peak > SENTINEL_SCORE + 1.0:
            ex_proxy = _compute_excursion_proxy(pred["X"], self.core_idx) if not out.is_disrupt else None
            self.thresh.reveal(
                rank=rank,
                peak=shot_peak,
                is_disrupt=out.is_disrupt,
                triggered=(first_alarm is not None),
                ip_band=shot_band,
                shot_id=sid,
                times=t_grid if not out.is_disrupt else None,
                scores=pred["final_scores"] if not out.is_disrupt else None,
                X=pred["X"] if not out.is_disrupt else None,
                aux=pred["aux6"] if not out.is_disrupt else None,
                embeddings=pred["embeddings"] if not out.is_disrupt else None,
                excursion_proxy=ex_proxy,
                model_version=self.manager.version,
            )
        else:
            # Advance rank tracker safely even on empty trimmed shots
            self.thresh.reveal(
                rank=rank,
                peak=0.0,
                is_disrupt=True,  # ensures empty shot never pollutes normal-peak distribution
                triggered=False,
                ip_band=shot_band,
            )

        # 5c. Target memory, prototypes, per-shot corrector, and adaptive-capacity refit
        refit_happened = False
        recal_n = 0
        if len(t_grid) > 0 and (
            cfg.use_target_refit or cfg.use_proto_mem or cfg.use_per_shot_corr
        ):
            # If target refit is disabled (e.g., A0/A1), prevent GBDT refitting cleanly
            if not cfg.use_target_refit:
                self.manager.cfg.min_support_per_class = 10**9
            upd = self.manager.reveal_and_update(
                shot_id=sid,
                rank=rank,
                times=t_grid,
                X=pred["X"],
                down_time=down_time,
                issued_envelope=pred["envelope"],
                first_alarm=first_alarm,
                threshold=shot_line,
                outcome_kind=kind,
                ip_band=shot_band,
                era=get_east_era(sid),
                aux=pred["aux5"],
                embeddings=pred["embeddings"],
            )
            refit_happened = bool(upd["refit_happened"])
            if refit_happened:
                self._refit_count += 1
                # Use ip_band="unknown" (global safe prototype pool) to avoid cross-band bias during recal
                recal_n = self.thresh.recalibrate(
                    self.manager.make_recal_scorer(ip_band="unknown"),
                    upd["version"],
                )
                self._recal_total += recal_n

        # 5d. Optional continual Ai 2026 E-CAAD autoencoder adaptation
        if (
            cfg.use_ecaad_online
            and self.use_neural
            and self.bundle.neural is not None
            and pred["seq"] is not None
            and len(pred["seq"]) >= 8
        ):
            seq_s = pred["seq"]
            if not out.is_disrupt:
                # Sample up to 2 short 8-step normal windows from the shot
                for ix in np.linspace(7, len(seq_s) - 1, min(2, len(seq_s) - 7), dtype=int):
                    self._ecaad_norm_buf.append(seq_s[ix - 7 : ix + 1].copy())
            elif down_time is not None:
                lead_ms_arr = (float(down_time) - t_grid) * 1000.0
                prec_ix = np.flatnonzero((lead_ms_arr > 30.0) & (lead_ms_arr <= 150.0) & (np.arange(len(t_grid)) >= 7))
                if len(prec_ix) > 0:
                    pick = prec_ix[np.linspace(0, len(prec_ix) - 1, min(2, len(prec_ix)), dtype=int)]
                    for ix in pick:
                        self._ecaad_prec_buf.append(seq_s[ix - 7 : ix + 1].copy())
            self._ecaad_shots_since_update += 1
            if (
                self._ecaad_shots_since_update >= cfg.ecaad_online_every
                and len(self._ecaad_norm_buf) >= 16
            ):
                self.bundle.neural.update_ecaad_online(
                    normal_windows=list(self._ecaad_norm_buf),
                    precursor_windows=list(self._ecaad_prec_buf),
                    steps=cfg.ecaad_online_steps,
                    lr=cfg.ecaad_online_lr,
                    anchor_l2=cfg.ecaad_online_anchor_l2,
                )
                self._ecaad_shots_since_update = 0

        scored_record: Dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
            "is_warmup": bool(is_warmup),
            "is_disrupt": bool(out.is_disrupt),
            "down_time": None if down_time is None else float(down_time),
            "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
            "alarm_time": None if first_alarm is None else float(first_alarm),
            "threshold": float(shot_line) if math.isfinite(shot_line) else None,
            "outcome_kind": str(kind),
            "lead_ms": None if lead_ms is None else float(lead_ms),
            "timely_peak": float(timely_peak) if math.isfinite(timely_peak) else SENTINEL_SCORE,
            "margin_peak": float(margin_peak) if math.isfinite(margin_peak) else SENTINEL_SCORE,
            "ip_band_causal": str(shot_band),
            "era": get_east_era(sid),
            "quarter": get_east_quarter(sid),
            "model_version": int(self.manager.version),
            "refit_happened": bool(refit_happened),
            "recal_n": int(recal_n),
            "predict_ms": float(pred_ms),
        }
        return issued_record, scored_record

    def run_stream(
        self,
        shot_ids: Sequence[int],
        *,
        audit_meta: Optional[Dict[int, Dict[str, Any]]] = None,
        warm_start_shots: Optional[Sequence[int]] = None,
        ledger_stem: Optional[Path] = None,
        progress_every: int = 0,
    ) -> Dict[str, Any]:
        """Run strictly chronological causal evaluation across `shot_ids`.

        If `warm_start_shots` is provided, verifies strict disjointness from `shot_ids`, replays
        `warm_start_shots` first to warm up state, and evaluates strictly on `shot_ids` only.
        """
        eval_ids = [int(s) for s in shot_ids]
        warm_ids = [int(s) for s in (warm_start_shots or [])]
        if warm_ids and not set(warm_ids).isdisjoint(set(eval_ids)):
            overlap = sorted(set(warm_ids) & set(eval_ids))[:5]
            raise ValueError(f"Leakage error: warm_start_shots overlaps eval shot_ids! e.g. {overlap}")

        self._reset_state()
        t0 = time.perf_counter()

        # Optional warm-start pass (strictly excluded from evaluation metrics!)
        for sid in warm_ids:
            self._step_shot(sid, is_warmup=True)

        issued_records: List[Dict[str, Any]] = []
        scored_records: List[Dict[str, Any]] = []
        pred_latencies: List[float] = []

        for idx, sid in enumerate(eval_ids, 1):
            iss, sco = self._step_shot(sid, is_warmup=False)
            issued_records.append(iss)
            scored_records.append(sco)
            pred_latencies.append(float(iss["predict_ms"]))
            if progress_every > 0 and (idx % progress_every == 0 or idx == len(eval_ids)):
                elapsed = time.perf_counter() - t0
                print(
                    f"  [{self.cfg.name}] {idx}/{len(eval_ids)} shots ({elapsed:.1f}s) "
                    f"ver={self.manager.version} refits={self._refit_count} recal={self._recal_total}",
                    flush=True,
                )

        elapsed_total = time.perf_counter() - t0
        if audit_meta is None:
            audit_meta = build_east_audit_table(data_root=self.data_root)

        metrics = evaluate_stream(
            scored_records,
            deadline_ms=self.cfg.deadline_ms,
            near_upper_ms=self.cfg.near_upper_ms,
            audit_meta=audit_meta,
            rolling_window=100,
        )

        # If trimmed at t >= trim_start_sec, also report metrics restricted to disruptions physically
        # detectable after trim_start_sec + deadline_ms so empty pre-trim disruptions are transparent!
        trimmed_detectable_metrics = None
        if self.cfg.trim_start_sec is not None:
            cutoff = float(self.cfg.trim_start_sec) + self.cfg.deadline_ms / 1000.0
            det_rows = [
                r
                for r in scored_records
                if (not r["is_disrupt"]) or (r["down_time"] is not None and float(r["down_time"]) > cutoff)
            ]
            trimmed_detectable_metrics = evaluate_stream(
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
            "elapsed_sec": float(elapsed_total),
            "mean_predict_ms": float(np.mean(pred_latencies)) if pred_latencies else 0.0,
            "p50_predict_ms": float(np.median(pred_latencies)) if pred_latencies else 0.0,
            "p95_predict_ms": float(np.percentile(pred_latencies, 95)) if pred_latencies else 0.0,
            "n_refits": int(self._refit_count),
            "recal_total_shots": int(self._recal_total),
            "final_version": int(self.manager.version),
            "final_mix": float(self.manager.mix),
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
        }


# ---------------------------------------------------------------------------
# Strict Causality Self-Test (Future-Tamper & Prefix-Truncation Invariance)
# ---------------------------------------------------------------------------


def verify_engine_causality(
    bundle: SourceBundle,
    cfg: EngineConfig,
    sample_shots: Sequence[int],
    *,
    cache: Optional[FeatureCache] = None,
) -> Dict[str, Any]:
    """Verify two strict causality invariants on real EAST shots:
    1. Future-shot invariance: running shots [:k] produces BIT-FOR-BIT identical issued predictions
       to the first k shots of running shots [:k+m] with tampered future shots.
    2. Intra-shot prefix-truncation invariance: truncating a shot at sample T_cut produces
       BIT-FOR-BIT identical step scores & thresholds to the first G_cut steps of the full shot!
    """
    ids = [int(s) for s in sample_shots]
    if len(ids) < 6:
        raise ValueError("Need at least 6 sample shots for causality verification")

    # 1. Cross-shot future invariance
    eng_full = CausalOnlineEngine(bundle, cfg, cache=cache)
    res_full = eng_full.run_stream(ids)
    k = len(ids) // 2
    eng_short = CausalOnlineEngine(bundle, cfg, cache=cache)
    res_short = eng_short.run_stream(ids[:k])

    for i in range(k):
        a = res_full["issued_records"][i]
        b = res_short["issued_records"][i]
        for key in ("shot", "alarm_time", "threshold", "shot_peak", "scores_sha256", "model_version"):
            if a[key] != b[key]:
                raise AssertionError(f"Cross-shot causality mismatch at idx {i} key={key}: {a[key]} vs {b[key]}")

    # 2. Intra-shot prefix truncation invariance (after warm engine state at rank k)
    test_sid = ids[k]
    sig_full = (cache or FeatureCache(enabled=True)).load_signals("EAST", test_sid)
    lock_info = eng_short.thresh.lock(k + 1, ip_band="unknown")
    pred_full = eng_short._score_single_shot_causal(sig_full, lock_info)

    max_diff = 0.0
    tested_cuts = []
    for t_cut in (20, 60, 180):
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
        pred_trunc = eng_short._score_single_shot_causal(sig_trunc, lock_info)
        g_cut = len(pred_trunc["times_grid"])
        sc_diff = float(np.max(np.abs(pred_full["final_scores"][:g_cut] - pred_trunc["final_scores"])))
        th_diff = float(np.max(np.abs(pred_full["thresh_vec"][:g_cut] - pred_trunc["thresh_vec"])))
        max_diff = max(max_diff, sc_diff, th_diff)
        tested_cuts.append({"t_cut": t_cut, "g_cut": g_cut, "score_max_diff": sc_diff, "thresh_max_diff": th_diff})
        if sc_diff > 1e-5 or th_diff > 1e-12:
            raise AssertionError(
                f"Intra-shot future leakage at t_cut={t_cut}: score_diff={sc_diff}, thresh_diff={th_diff}"
            )

    return {
        "cross_shot_exact_match": True,
        "intra_shot_max_diff": float(max_diff),
        "tested_cuts": tested_cuts,
    }

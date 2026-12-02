"""Glass-box, strictly Fast-Slow decoupled disruption predictors (Arch-1, Arch-2, Arch-3).

Core innovations:
1. Exact Additive 5-Pathway + Fast-OOD Glass-Box Contract shared across all 3 architectures:
     total_logit(t) = bias
                    + sum_{p=1}^5 w_p * r_p(t)
                    + sum_{p<q}   w_{pq} * ReLU(r_p(t)) * ReLU(r_q(t))
                    + w_ood * r_ood(t)
                    [+ w_global * r_global(t)  (optional Arch-3 depth-3 interaction term)]
2. Shen 2026 Floating Labelling Strategy (FLS) — Offline J-TEXT PCA-RCE multi-horizon FLS
   (anti-NF-1: all 188 J-TEXT disruptions contribute >30 ms precursors) + Online Causal
   EAST FLS (fitted strictly on past safe shots to clamp onset to [35, 450] ms).
3. Exact Full-Rank 28x28 Class-Conditional S-CORAL (`FullSCoralAligner`) with automatic
   diagonal shrinkage when N_target_c < 15 + Zhong 2024 density-ratio source weights
   clipped to [0.25, 3.0].
4. Strictly Decoupled Fast (Intra-Shot) vs. Slow (Inter-Shot) Weight Updates:
   - Fast Intra-Shot (`FastIntraShotModule`, toggle `use_fast_intra`):
       100% ephemeral, starts neutral at t=0, updates ONLY when `gate == 1` (S0 Safe),
       strictly frozen in S1/S2/S3, hot-start absolute bypass, reset cleanly at shot end.
       Combines gated per-pathway FiLM (gamma_fast, beta_fast) + genuine `TTT-Linear`
       online fast dynamics continuity matrix W_fast(t) (initialized to I).
   - Slow Inter-Shot (`CLSDualMemory` + `SlowRLSCombiner` + Consolidated Periodic Refitter,
     toggle `use_slow_inter`):
       100% frozen during a shot; updated ONLY post-shot via CLS dual memory (Tier-2 Ai 2026
       trapezoidal 200-shot recency + Tier-3 stratified episodic bank capped at <=30% mass +
       exact FP/timely-FN witness mining), shot-by-shot closed-form RLS on the 16 slow
       combiner weights (<1 ms), and periodic consolidated refits with shot-grouped 2-Fold
       OOF models (`_oof_models[0/1]`, `_oof_fold_map`) for 100% unbiased OOF recalibration.
5. Three Competing Glass-Box Architectures (unified `FastSlowModel` interface via `arch_name`):
   - Arch-1 (`phys_gam`): ~2k-param PyTorch 5-pathway SiLU GAM + EWC-anchored slow refresh.
   - Arch-2 (`causal_phys_net`): ~5.5k-param PyTorch CUDA 5-pathway isolated 2-layer causal
     TCNs (~65 ms receptive field, 20% feature dropout, random left-crop) + 20x20 TTT-Linear.
   - Arch-3 (`phys_ebm`): 5 shallow depth-3 FLS-trained LightGBM-DART pathway encoders +
     optional shallow depth-3 global interaction residual on the same 28 compact features.
"""
from __future__ import annotations

import copy
import math
import warnings
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

try:
    import lightgbm as lgb

    HAS_LGBM = True
except Exception:  # pragma: no cover
    lgb = None
    HAS_LGBM = False

from sklearn.ensemble import HistGradientBoostingClassifier

from .thresholds_multi import IP_BANDS, SENTINEL, eligible_mask, is_timely

# ---------------------------------------------------------------------------
# Pathway Layout & Naming Constants (dynamically synced with physics_features)
# ---------------------------------------------------------------------------

PATHWAY_NAMES: Tuple[str, ...] = ("P1", "P2", "P3", "P4", "P5")
N_PATHWAYS: int = 5


def _load_default_pathway_layout() -> Tuple[int, Dict[str, slice]]:
    try:
        from . import physics_features as _pf  # noqa: PLC0415

        return int(_pf.N_FEATURES), dict(_pf.PATHWAY_SLICES)
    except Exception:
        fallback = {
            "P1": slice(0, 8),
            "P2": slice(8, 17),
            "P3": slice(17, 24),
            "P4": slice(24, 33),
            "P5": slice(33, 40),
        }
        return 40, fallback


N_FEATURES_DEFAULT, DEFAULT_PATHWAY_SLICES = _load_default_pathway_layout()

PAIRWISE_INDEX_PAIRS: Tuple[Tuple[int, int], ...] = tuple(
    (p, q) for p in range(N_PATHWAYS) for q in range(p + 1, N_PATHWAYS)
)
N_PAIRWISE: int = len(PAIRWISE_INDEX_PAIRS)  # 10
N_COMBINER_WEIGHTS: int = N_PATHWAYS + N_PAIRWISE + 1  # 5 + 10 + 1 (OOD) = 16

ARCH_ALIASES: Dict[str, str] = {
    "phys_gam": "phys_gam",
    "arch-1": "phys_gam",
    "arch1": "phys_gam",
    "physgam": "phys_gam",
    "physgam-fastslow": "phys_gam",
    "causal_phys_net": "causal_phys_net",
    "arch-2": "causal_phys_net",
    "arch2": "causal_phys_net",
    "causalphysnet": "causal_phys_net",
    "causalphysnet-ttt": "causal_phys_net",
    "phys_ebm": "phys_ebm",
    "arch-3": "phys_ebm",
    "arch3": "phys_ebm",
    "physebm": "phys_ebm",
    "physebm-fastslow": "phys_ebm",
    "hybrid-physebm-fastslow": "phys_ebm",
}


def canonical_arch_name(arch_name: str) -> str:
    key = arch_name.strip().lower()
    if key not in ARCH_ALIASES:
        raise ValueError(
            f"Unknown arch_name={arch_name!r}; expected one of 'phys_gam', 'causal_phys_net', 'phys_ebm'"
        )
    return ARCH_ALIASES[key]


def _resolve_pathway_slices(
    pathway_slices: Optional[Mapping[str, slice | Sequence[int]]] = None,
) -> Dict[str, Tuple[int, ...]]:
    if pathway_slices is None:
        _, src = _load_default_pathway_layout()
    else:
        src = pathway_slices
    resolved: Dict[str, Tuple[int, ...]] = {}
    for pname in PATHWAY_NAMES:
        spec = src[pname]
        if isinstance(spec, slice):
            resolved[pname] = tuple(range(spec.start, spec.stop))
        else:
            resolved[pname] = tuple(int(i) for i in spec)
    return resolved


def _extract_shot_fields(shot_data: Any) -> Tuple[np.ndarray, np.ndarray, str]:
    """Extract (X float32 (G, D), times float64 (G,), ip_band str) from PhysicsShotData or dict."""
    if hasattr(shot_data, "X") and hasattr(shot_data, "times_grid"):
        X = np.asarray(shot_data.X, dtype=np.float32)
        times = np.asarray(shot_data.times_grid, dtype=np.float64)
        ip_band = str(getattr(shot_data, "ip_band", "unknown"))
    elif isinstance(shot_data, Mapping):
        X = np.asarray(shot_data["X"], dtype=np.float32)
        times = np.asarray(shot_data.get("times_grid", shot_data.get("times")), dtype=np.float64)
        ip_band = str(shot_data.get("ip_band", "unknown"))
    else:
        raise TypeError(f"Unsupported shot_data type: {type(shot_data)!r}")
    X = np.where(np.isfinite(X), X, 0.0).astype(np.float32, copy=False)
    return X, times, ip_band


def _extract_outcome_fields(outcome: Any) -> Tuple[bool, Optional[float], Optional[int]]:
    if hasattr(outcome, "is_disrupt"):
        is_d = bool(outcome.is_disrupt)
        down = getattr(outcome, "down_time", None)
        sid = getattr(outcome, "shot", None)
    elif isinstance(outcome, Mapping):
        is_d = bool(outcome["is_disrupt"])
        down = outcome.get("down_time")
        sid = outcome.get("shot", outcome.get("shot_id"))
    else:
        raise TypeError(f"Unsupported outcome type: {type(outcome)!r}")
    return is_d, (None if down is None else float(down)), (None if sid is None else int(sid))


def _logit_clip(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _sample_even_indices(n: int, k: int) -> np.ndarray:
    if n <= 0 or k <= 0:
        return np.empty(0, dtype=np.int64)
    if n <= k:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, num=k, dtype=np.int64))


def _build_combiner_features(
    pathway_logits: np.ndarray,
    fast_ood_logit: np.ndarray,
) -> np.ndarray:
    """Build exact 16-dim combiner feature matrix [r_1..r_5, ReLU(r_p)*ReLU(r_q) (10), r_ood]."""
    r = np.asarray(pathway_logits, dtype=np.float64)
    ood = np.asarray(fast_ood_logit, dtype=np.float64)
    n = len(r)
    phi = np.empty((n, N_COMBINER_WEIGHTS), dtype=np.float64)
    phi[:, :N_PATHWAYS] = r
    r_pos = np.maximum(r, 0.0)
    for k, (p, q) in enumerate(PAIRWISE_INDEX_PAIRS):
        phi[:, N_PATHWAYS + k] = r_pos[:, p] * r_pos[:, q]
    phi[:, N_PATHWAYS + N_PAIRWISE] = ood
    return phi


# ---------------------------------------------------------------------------
# Output & Configuration Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class PathwayRiskOutput:
    """Exact additive 5-pathway + fast-OOD glass-box output for one shot."""

    pathway_logits: np.ndarray  # (G, 5) float64: fast-modulated pathway risk r_p(t)
    fast_ood_logit: np.ndarray  # (G,) float64: TTT-Linear / RLS continuity residual r_ood(t)
    total_logit: np.ndarray  # (G,) float64: exact calibrated log-odds risk
    fast_state_trace: Dict[str, Any]  # neutral-start, freeze-in-S1/S2/S3, reset-at-end audit
    raw_pathway_logits: np.ndarray  # (G, 5) float64: pure slow pathway logits before fast FiLM
    pathway_contrib: np.ndarray  # (G, 5) float64: w_p * r_p(t) [+ exact TreeSHAP global pathway contrib]
    pairwise_contrib: np.ndarray  # (G, 10) float64: w_{pq} * ReLU(r_p) * ReLU(r_q)
    global_interaction_logit: np.ndarray  # (G,) float64: optional Arch-3 depth-5 interaction term
    bias: float
    slow_weights: np.ndarray  # (16,) float64: [w_P1..w_P5, w_pair(10), w_ood]
    w_global: float = 0.0
    model_version: int = 0
    global_pathway_contrib: Optional[np.ndarray] = None  # (G, 5) TreeSHAP of w_global * g_logit
    global_bias_contrib: float = 0.0  # TreeSHAP expected value bias * w_global
    slow_total_logit: Optional[np.ndarray] = None  # (G,) pure slow total logit (pre-fast-FiLM/OOD)


@dataclass
class FastSlowConfig:
    """Unified configuration for Arch-1/2/3, FLS, 28x28 S-CORAL, Fast-Intra & Slow-Inter."""

    arch_name: str = "phys_ebm"  # "phys_gam" | "causal_phys_net" | "phys_ebm"
    use_fast_intra: bool = True  # Toggle fast ephemeral intra-shot weights
    use_slow_inter: bool = True  # Toggle slow consolidated inter-shot weights
    use_scoral: bool = True
    use_zhong_weights: bool = True
    use_east_fls: bool = True
    use_global_interaction: bool = True  # Arch-3 optional shallow depth-3 interaction on same 28 feats

    # FLS onset parameters (anti-NF-1: never starve >30 ms J-TEXT precursors!)
    deadline_ms: float = 30.0
    jtext_fls_min_ms: float = 65.0
    jtext_fls_max_ms: float = 300.0
    jtext_fls_fallback_ms: float = 125.0
    jtext_normal_rampdown_excl_ms: float = 120.0  # Exclude planned J-TEXT normal ramp-down tail ONLY in fit_source
    east_fls_min_ms: float = 35.0
    east_fls_max_ms: float = 450.0
    east_fls_fallback_ms: float = 125.0
    fls_pca_components: int = 10
    fls_rce_quantile: float = 0.96

    # Exact 28x28 S-CORAL + Zhong 2024 Density-Ratio
    scoral_reg: float = 0.20
    scoral_diag_threshold: int = 15  # Auto diagonal shrinkage when N_target_c < 15
    scoral_shrink_k: float = 18.0
    scoral_eig_min: float = 0.35
    scoral_eig_max: float = 2.80
    zhong_w_min: float = 0.25
    zhong_w_max: float = 3.00

    # Fast Intra-Shot Module (100% ephemeral, strictly gated to S0 Safe!)
    fast_prefix_steps: int = 6
    fast_hot_start_gate: float = 1.40
    fast_default_watch_tau: float = 0.0
    fast_eta_beta: float = 0.025
    fast_eta_gamma: float = 0.020
    fast_max_beta: float = 0.15
    fast_gamma_min: float = 0.88
    fast_gamma_max: float = 1.15
    fast_dev_gate: float = 2.25
    ttt_lag_steps: int = 2  # 10 ms at stride=5
    ttt_eta: float = 0.04
    ttt_decay_to_eye: float = 0.015
    ttt_max_fro_norm: float = 2.0
    fast_ood_init_weight: float = 0.12

    # Slow Inter-Shot CLS Dual Memory
    short_term_cap: int = 200
    recency_recent_shots: int = 50
    recency_general_shots: int = 150
    recency_max_weight: float = 2.0
    recency_min_weight: float = 0.30
    tier3_cap_per_bucket: int = 120
    tier3_halflife: float = 250.0
    tier3_age_floor: float = 0.30
    tier3_max_mass_frac: float = 0.30
    error_upweight: float = 2.5
    max_pos_per_shot: int = 18
    max_neg_uniform_per_shot: int = 16
    hard_neg_top_k: int = 10
    hard_neg_min_gap: int = 6  # >=30 ms separation at stride=5
    hard_neg_weight: float = 1.8
    fp_crossing_weight: float = 2.8
    cand_neg_bank_size: int = 32  # Compact <=32-row excursion bank per safe shot (<1 MB total)
    use_two_pass_hard_neg: bool = True
    source_replay_max_shots: int = 120
    source_replay_init_weight: float = 0.40
    source_replay_min_weight: float = 0.03
    source_replay_decay_shots: float = 120.0

    # Fast-Response Shot-by-Shot Slow RLS on 16 combiner weights (<1 ms)
    rls_lambda: float = 0.985
    rls_prior_anchor: float = 0.15
    rls_max_step: float = 0.08
    rls_min_pathway_w: float = 0.05
    rls_max_pathway_w: float = 2.50
    rls_max_pair_w: float = 0.80
    rls_max_ood_w: float = 0.80

    # Consolidated Periodic Slow Refit (with 3-Fold OOF models!)
    refit_every_early: int = 12
    refit_every_late: int = 24
    refit_late_after_shots: int = 256
    min_support_per_class: int = 6
    mix_half_shots: float = 8.0
    max_target_mix: float = 0.94
    n_oof_folds: int = 3

    # Architecture-specific hyperparameters
    # Arch-1: PhysGAM-FastSlow (~2k params)
    gam_hidden: int = 16
    gam_lr: float = 4e-3
    gam_epochs_src: int = 28
    gam_epochs_refit: int = 12
    gam_weight_decay: float = 2e-3
    gam_ewc_lambda: float = 0.25

    # Arch-2: CausalPhysNet-TTT (~5.5k params CUDA TCN)
    tcn_hidden: int = 12
    tcn_emb_dim: int = 4  # 4 dims * 5 pathways = 20-dim TTT-Linear state
    tcn_feat_dropout: float = 0.20  # HL-3 dead-sensor feature dropout
    tcn_lr: float = 3e-3
    tcn_epochs_src: int = 24
    tcn_epochs_refit: int = 10
    tcn_weight_decay: float = 2e-3
    tcn_ewc_lambda: float = 0.30
    tcn_seq_len: int = 48  # 240 ms window at stride=5 (> 65 ms RF)
    tcn_random_crop_prob: float = 0.50

    # Arch-3: PhysEBM-FastSlow (5 pathway encoders + 3-horizon multi-head global interaction with TreeSHAP)
    # Strong physics-grounded anti-overfitting defaults (reg_lambda>=5, min_child>=25, colsample<=0.80, subsample<=0.85)
    ebm_src_boosting: str = "dart"
    ebm_refit_boosting: str = "gbdt"
    ebm_n_estimators_src: int = 140
    ebm_n_estimators_refit: int = 110
    ebm_n_estimators_refit_late: int = 140
    ebm_max_depth: int = 4
    ebm_num_leaves: int = 11
    ebm_learning_rate: float = 0.06
    ebm_min_child_samples: int = 28
    ebm_reg_alpha: float = 0.75
    ebm_reg_lambda: float = 5.5
    ebm_colsample_bytree: float = 0.78
    ebm_subsample: float = 0.82
    ebm_global_n_estimators: int = 130
    ebm_global_n_estimators_late: int = 165  # Capped late scaling (strong E4/E5 without memorizing shot noise)
    ebm_global_max_depth: int = 5
    ebm_global_num_leaves: int = 15
    ebm_global_min_weight: float = 0.60
    ebm_global_max_weight: float = 1.50
    ebm_head_fls_weight: float = 0.45
    ebm_head_imm_weight: float = 0.30
    ebm_head_pre_weight: float = 0.25
    ebm_imm_horizon_ms: float = 80.0
    ebm_imm_tau_ms: float = 60.0
    ebm_pre_horizon_ms: float = 400.0

    device: str = "auto"  # "auto" (cuda if available for PyTorch), "cpu", "cuda"
    n_jobs: int = 4
    seed: int = 137

    def serialize(self) -> Dict[str, Any]:
        return asdict(self)


def _resolve_torch_device(device_pref: str) -> torch.device:
    if device_pref == "cpu":
        return torch.device("cpu")
    if device_pref == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. Shen 2026 FLS (Offline J-TEXT + Online Causal EAST FLS)
# ---------------------------------------------------------------------------


class NormalStatePCARCE:
    """Regularized PCA Reconstruction-Error (RCE) anomaly model fitted strictly on safe plasma."""

    def __init__(self, n_components: int = 10, reg: float = 1e-3) -> None:
        self.n_components = int(n_components)
        self.reg = float(reg)
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None  # (k, D)
        self.rce_median_: float = 1.0
        self.rce_iqr_: float = 0.5
        self.rce_thr_: float = 3.0
        self._fitted: bool = False

    def fit(self, X_safe: np.ndarray, *, quantile: float = 0.96) -> "NormalStatePCARCE":
        X = np.asarray(X_safe, dtype=np.float64)
        X = np.where(np.isfinite(X), X, 0.0)
        if X.ndim != 2 or len(X) < 10:
            d = X.shape[1] if X.ndim == 2 else N_FEATURES_DEFAULT
            self.mean_ = np.zeros(d, dtype=np.float64)
            self.scale_ = np.ones(d, dtype=np.float64)
            self.components_ = np.eye(min(self.n_components, d), d, dtype=np.float64)
            self.rce_median_ = 1.0
            self.rce_iqr_ = 0.5
            self.rce_thr_ = 3.0
            self._fitted = True
            return self

        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.maximum(np.std(X, axis=0), 0.15)
        Z = np.clip((X - self.mean_) / self.scale_, -10.0, 10.0)
        cov = (Z.T @ Z) / max(len(Z) - 1, 1) + self.reg * np.eye(Z.shape[1])
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        k = max(1, min(self.n_components, Z.shape[1] - 1))
        self.components_ = eigvecs[:, order[:k]].T.copy()  # (k, D)
        self._fitted = True

        rce = self.score_raw(X)
        self.rce_median_ = float(np.median(rce))
        q75, q25 = np.percentile(rce, [75.0, 25.0])
        self.rce_iqr_ = float(max((q75 - q25) / 1.349, 0.25))
        self.rce_thr_ = float(np.quantile(rce, float(np.clip(quantile, 0.80, 0.995))))
        return self

    def score_raw(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted or self.mean_ is None or self.scale_ is None or self.components_ is None:
            return np.zeros(len(X), dtype=np.float64)
        Xf = np.asarray(X, dtype=np.float64)
        Xf = np.where(np.isfinite(Xf), Xf, 0.0)
        Z = np.clip((Xf - self.mean_) / self.scale_, -12.0, 12.0)
        proj = (Z @ self.components_.T) @ self.components_
        resid = Z - proj
        # Combine subspace reconstruction error + mild radial norm so scaled excursions also show up
        rce = np.sqrt(np.mean(resid * resid, axis=1) + 0.15 * np.mean(Z * Z, axis=1))
        return rce

    def score_z(self, X: np.ndarray) -> np.ndarray:
        raw = self.score_raw(X)
        return (raw - self.rce_median_) / max(self.rce_iqr_, 0.25)


def _trim_jtext_normal_rampdown(
    X: np.ndarray,
    times: np.ndarray,
    excl_ms: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exclude planned J-TEXT normal ramp-down tail (last `excl_ms` ms) ONLY during J-TEXT fit_source.

    Safely preserves at least 60% of the shot (or >= 6 steps) on short J-TEXT pulses so no normal
    shot is ever emptied. Never applied to EAST shots.
    """
    n = len(X)
    if n <= 6 or excl_ms <= 0.0:
        return X, times
    t_end = float(times[-1])
    cutoff = t_end - float(excl_ms) / 1000.0
    keep = np.flatnonzero(times <= cutoff)
    min_keep = min(n, max(6, int(math.ceil(0.60 * n))))
    if len(keep) < min_keep:
        return X[:min_keep], times[:min_keep]
    end_idx = int(keep[-1]) + 1
    return X[:end_idx], times[:end_idx]


def compute_fls_onsets(
    shots: Sequence[Tuple[Any, Any]],
    *,
    deadline_ms: float = 30.0,
    min_lead_ms: float = 65.0,
    max_lead_ms: float = 300.0,
    fallback_lead_ms: float = 125.0,
    normal_rampdown_excl_ms: float = 120.0,
    n_components: int = 10,
    rce_quantile: float = 0.96,
    max_safe_rows: int = 40000,
) -> Tuple[Dict[int, float], NormalStatePCARCE]:
    """Shen 2026 Offline Source-Device Floating Labelling Strategy (FLS) via normal-state PCA-RCE.

    Device-agnostic: adapts candidate search floor to `deadline_ms + 5 ms` and clamps onsets to
    `[eff_min_lead_ms, max_lead_ms]` so 100% of source disruptions contribute timely precursors!
    """
    safe_chunks: List[np.ndarray] = []
    disrupt_items: List[Tuple[int, np.ndarray, np.ndarray, float]] = []

    for idx, (sd, out) in enumerate(shots):
        X, times, _ = _extract_shot_fields(sd)
        is_d, down_time, sid = _extract_outcome_fields(out)
        key = idx if sid is None else int(sid)
        if len(X) == 0:
            continue
        if not is_d:
            X_clean, _ = _trim_jtext_normal_rampdown(X, times, normal_rampdown_excl_ms)
            take = _sample_even_indices(len(X_clean), 40)
            safe_chunks.append(X_clean[take])
        elif down_time is not None:
            disrupt_items.append((key, X, times, float(down_time)))

    if safe_chunks:
        X_safe = np.concatenate(safe_chunks, axis=0)
        if len(X_safe) > max_safe_rows:
            X_safe = X_safe[_sample_even_indices(len(X_safe), max_safe_rows)]
    else:
        X_safe = np.zeros((20, N_FEATURES_DEFAULT), dtype=np.float32)

    rce_model = NormalStatePCARCE(n_components=n_components).fit(X_safe, quantile=rce_quantile)
    thr = rce_model.rce_thr_

    search_lo = max(5.0, float(deadline_ms) + 5.0)
    eff_min = max(search_lo + 10.0, min(float(min_lead_ms), float(max_lead_ms)))
    eff_fb = float(np.clip(fallback_lead_ms, eff_min, max_lead_ms))

    onsets: Dict[int, float] = {}
    for key, X, times, down_time in disrupt_items:
        leads_ms = (down_time - times) * 1000.0
        cand_mask = (leads_ms >= search_lo) & (leads_ms <= max_lead_ms)
        if not np.any(cand_mask):
            onsets[key] = eff_fb
            continue
        rce = rce_model.score_raw(X)
        cand_idx = np.flatnonzero(cand_mask)
        # Find earliest sustained (2-step) crossing in candidate band before DownTime
        detected_lead: Optional[float] = None
        for j in range(len(cand_idx) - 1):
            i0 = int(cand_idx[j])
            i1 = int(cand_idx[j + 1])
            if rce[i0] >= thr and rce[i1] >= thr:
                detected_lead = float(leads_ms[i0])
                break
        if detected_lead is None:
            high_hits = cand_idx[rce[cand_idx] >= 1.25 * thr]
            if len(high_hits) > 0:
                detected_lead = float(leads_ms[int(high_hits[0])])
            else:
                detected_lead = eff_fb
        onsets[key] = float(np.clip(detected_lead, eff_min, max_lead_ms))

    return onsets, rce_model


class OnlineCausalNormalRCE:
    """Strictly causal EAST normal-state RCE tracker updated ONLY on revealed safe shots."""

    def __init__(
        self,
        source_rce: Optional[NormalStatePCARCE] = None,
        *,
        n_components: int = 10,
        max_safe_shots: int = 160,
        rows_per_shot: int = 24,
        quantile: float = 0.96,
    ) -> None:
        self.n_components = int(n_components)
        self.max_safe_shots = int(max_safe_shots)
        self.rows_per_shot = int(rows_per_shot)
        self.quantile = float(quantile)
        self._source_rce = source_rce
        self._active_rce: Optional[NormalStatePCARCE] = copy.deepcopy(source_rce) if source_rce else None
        self._safe_buf: deque[np.ndarray] = deque(maxlen=self.max_safe_shots)
        self._n_updates: int = 0

    def update_safe_shot(self, X: np.ndarray, *, safe_end_idx: Optional[int] = None) -> None:
        if len(X) == 0:
            return
        X_use = X[:safe_end_idx] if (safe_end_idx is not None and safe_end_idx >= 6) else X
        take = _sample_even_indices(len(X_use), self.rows_per_shot)
        self._safe_buf.append(np.asarray(X_use[take], dtype=np.float32))
        self._n_updates += 1
        # Refit compact PCA-RCE every 8 safe shots (takes <5 ms)
        if self._n_updates >= 6 and (self._n_updates <= 12 or self._n_updates % 8 == 0):
            X_all = np.concatenate(list(self._safe_buf), axis=0)
            self._active_rce = NormalStatePCARCE(n_components=self.n_components).fit(
                X_all, quantile=self.quantile
            )

    def score_raw(self, X: np.ndarray) -> np.ndarray:
        if self._active_rce is None:
            return np.zeros(len(X), dtype=np.float64)
        return self._active_rce.score_raw(X)

    @property
    def threshold(self) -> float:
        if self._active_rce is None:
            return 2.5
        return float(self._active_rce.rce_thr_)


def estimate_target_precursor_onset(
    X: np.ndarray,
    times: np.ndarray,
    down_time: float,
    causal_rce: Optional[OnlineCausalNormalRCE] = None,
    pathway_logits: Optional[np.ndarray] = None,
    *,
    deadline_ms: float = 30.0,
    min_lead_ms: Optional[float] = None,
    max_lead_ms: float = 450.0,
    fallback_lead_ms: float = 125.0,
) -> float:
    """Device-agnostic Online Causal Target FLS: detect true precursor onset from past safe shots.

    Adapts automatically to any tokamak `deadline_ms` (e.g. 10 ms J-TEXT, 30 ms EAST, 40 ms ITER).
    Prevents labeling calm flat-top as disruptive on sudden fast VDEs while extending the window
    up to `max_lead_ms` on slow radiative/locked-mode collapses.
    """
    eff_min = float(max(5.0, deadline_ms + 5.0)) if min_lead_ms is None else float(min_lead_ms)
    eff_max = max(eff_min + 20.0, float(max_lead_ms))
    eff_fb = float(np.clip(fallback_lead_ms, eff_min, eff_max))

    if len(X) == 0 or not math.isfinite(down_time):
        return eff_fb
    leads_ms = (float(down_time) - np.asarray(times, dtype=np.float64)) * 1000.0
    cand_idx = np.flatnonzero((leads_ms >= eff_min) & (leads_ms <= eff_max))
    if len(cand_idx) < 2:
        return eff_fb

    # Combine strictly causal normal-state RCE anomaly + optional pathway anomaly
    rce_raw = causal_rce.score_raw(X) if causal_rce is not None else np.zeros(len(X), dtype=np.float64)
    rce_thr = causal_rce.threshold if causal_rce is not None else 2.5
    anom_rce = rce_raw / max(rce_thr, 0.25)

    # Also measure shot-internal early-quiet excess so even before RCE sees 20 target shots it works
    early_mask = leads_ms > eff_max
    if np.sum(early_mask) >= 6:
        early_rce = rce_raw[early_mask]
        shot_thr = float(np.percentile(early_rce, 95.0) + 1.5 * max(float(np.std(early_rce)), 0.15))
        anom_shot = rce_raw / max(shot_thr, 0.25)
    else:
        anom_shot = anom_rce

    anom = 0.60 * anom_rce + 0.40 * anom_shot
    if pathway_logits is not None and len(pathway_logits) == len(X):
        p_max = np.max(np.asarray(pathway_logits, dtype=np.float64), axis=1)
        if np.sum(early_mask) >= 6:
            p_base = float(np.percentile(p_max[early_mask], 95.0))
            p_std = max(float(np.std(p_max[early_mask])), 0.35)
            p_anom = np.maximum(0.0, (p_max - p_base) / (2.0 * p_std))
            anom = np.maximum(anom, p_anom)

    # Walk backwards from eff_min toward eff_max to find contiguous precursor segment!
    cand_rev = cand_idx[::-1]
    onset_lead: Optional[float] = None
    quiet_run = 0
    for idx in cand_rev:
        if anom[int(idx)] >= 1.0:
            onset_lead = float(leads_ms[int(idx)])
            quiet_run = 0
        else:
            if onset_lead is not None:
                quiet_run += 1
                if quiet_run >= 4:  # 20 ms of calm plasma terminates precursor walk-back
                    break

    if onset_lead is None:
        near_hi = eff_min + 25.0
        near_idx = cand_idx[leads_ms[cand_idx] <= near_hi]
        if len(near_idx) > 0 and float(np.max(anom[near_idx])) < 0.75:
            return float(np.clip(eff_min + 15.0, eff_min, eff_max))
        return eff_fb

    return float(np.clip(onset_lead, eff_min, eff_max))


# Backward-compatible alias
estimate_east_precursor_onset = estimate_target_precursor_onset


# ---------------------------------------------------------------------------
# 2. Exact Full-Rank 28x28 S-CORAL + Zhong 2024 Density-Ratio Weighter
# ---------------------------------------------------------------------------


def _sym_matrix_power(mat: np.ndarray, power: float, eig_min: float, eig_max: float) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, eig_min, eig_max)
    return (eigvecs * (eigvals ** power)[None, :]) @ eigvecs.T


class FullSCoralAligner:
    """Exact full-rank 28x28 class-conditional S-CORAL with automatic diagonal shrinkage.

    Aligns source class c -> target class c via:
      X_{S->T}^(c) = (X_S^(c) - mu_S^(c)) (C_S^(c) + lam I)^{-1/2} (C_T^(c) + lam I)^{1/2} + mu_T^(c)
    When N_target_c < diag_threshold (default 15), automatically shrinks target covariance
    toward diagonal to avoid singular/noisy full-rank estimation, and smoothly blends the
    transform toward identity based on effective target sample count.
    """

    def __init__(
        self,
        *,
        reg: float = 0.20,
        diag_threshold: int = 15,
        shrink_k: float = 18.0,
        eig_min: float = 0.35,
        eig_max: float = 2.80,
    ) -> None:
        self.reg = float(reg)
        self.diag_threshold = int(diag_threshold)
        self.shrink_k = float(shrink_k)
        self.eig_min = float(eig_min)
        self.eig_max = float(eig_max)
        self._class_params: Dict[int, Dict[str, Any]] = {}
        self._fitted: bool = False

    def fit(
        self,
        X_src: np.ndarray,
        y_src: np.ndarray,
        X_tgt: np.ndarray,
        y_tgt: np.ndarray,
        *,
        n_tgt_shots_by_class: Optional[Mapping[int, int]] = None,
    ) -> "FullSCoralAligner":
        Xs = np.where(np.isfinite(X_src), np.asarray(X_src, dtype=np.float64), 0.0)
        ys = np.asarray(y_src, dtype=np.int64)
        Xt = np.where(np.isfinite(X_tgt), np.asarray(X_tgt, dtype=np.float64), 0.0)
        yt = np.asarray(y_tgt, dtype=np.int64)
        D = Xs.shape[1]
        eye = np.eye(D, dtype=np.float64)

        self._class_params.clear()
        for cls in (0, 1):
            ms = ys == cls
            mt = yt == cls
            n_s = int(np.sum(ms))
            n_t = int(np.sum(mt))
            n_eff_shots = (
                int(n_tgt_shots_by_class.get(cls, 0))
                if n_tgt_shots_by_class is not None
                else max(0, n_t // 8)
            )
            if n_s < 4 or n_t < 4 or n_eff_shots <= 0:
                self._class_params[cls] = {
                    "active": False,
                    "diag_mode": True,
                    "n_tgt_shots": n_eff_shots,
                    "alpha": 0.0,
                }
                continue

            Xs_c = Xs[ms]
            Xt_c = Xt[mt]
            mu_s = np.mean(Xs_c, axis=0)
            mu_t = np.mean(Xt_c, axis=0)
            Cs = np.cov(Xs_c, rowvar=False)
            Ct = np.cov(Xt_c, rowvar=False)
            if Cs.ndim == 0:
                Cs = np.array([[float(Cs)]])
            if Ct.ndim == 0:
                Ct = np.array([[float(Ct)]])

            Cs_reg = 0.5 * (Cs + Cs.T) + self.reg * eye
            Ct_reg = 0.5 * (Ct + Ct.T) + self.reg * eye

            # Automatic diagonal shrinkage when N_target_c < 15
            diag_mode = n_eff_shots < self.diag_threshold
            if diag_mode:
                # Smoothly shrink off-diagonals toward 0 based on target shot count
                off_keep = float(np.clip(n_eff_shots / max(self.diag_threshold, 1), 0.0, 1.0)) * 0.25
                Ct_diag = np.diag(np.diag(Ct_reg))
                Ct_use = off_keep * Ct_reg + (1.0 - off_keep) * Ct_diag
            else:
                Ct_use = Ct_reg

            Cs_inv_sqrt = _sym_matrix_power(Cs_reg, -0.5, self.eig_min, self.eig_max)
            Ct_sqrt = _sym_matrix_power(Ct_use, +0.5, self.eig_min, self.eig_max)
            M_full = Cs_inv_sqrt @ Ct_sqrt

            # Clip singular values of M_full to prevent extreme stretching (anti-NF-10)
            u_m, s_m, vt_m = np.linalg.svd(M_full, full_matrices=False)
            s_m = np.clip(s_m, 0.45, 2.20)
            M_bounded = (u_m * s_m[None, :]) @ vt_m

            alpha = float(n_eff_shots / (n_eff_shots + max(self.shrink_k, 1.0)))
            M_eff = (1.0 - alpha) * eye + alpha * M_bounded
            mu_eff = (1.0 - alpha) * mu_s + alpha * mu_t

            self._class_params[cls] = {
                "active": True,
                "diag_mode": bool(diag_mode),
                "n_tgt_shots": int(n_eff_shots),
                "alpha": alpha,
                "mu_s": mu_s,
                "mu_eff": mu_eff,
                "M_eff": M_eff,
            }

        self._fitted = True
        return self

    def transform(self, X_src: np.ndarray, y_src: np.ndarray) -> np.ndarray:
        Xs = np.where(np.isfinite(X_src), np.asarray(X_src, dtype=np.float64), 0.0)
        if not self._fitted:
            return Xs.astype(np.float32)
        ys = np.asarray(y_src, dtype=np.int64)
        out = Xs.copy()
        for cls in (0, 1):
            p = self._class_params.get(cls)
            if not p or not p.get("active", False):
                continue
            mask = ys == cls
            if not np.any(mask):
                continue
            out[mask] = (Xs[mask] - p["mu_s"]) @ p["M_eff"] + p["mu_eff"]
        return np.clip(out, -15.0, 15.0).astype(np.float32)

    @property
    def class_diagnostics(self) -> Dict[int, Dict[str, Any]]:
        return {
            c: {
                "active": bool(p.get("active", False)),
                "diag_mode": bool(p.get("diag_mode", True)),
                "n_tgt_shots": int(p.get("n_tgt_shots", 0)),
                "alpha": float(p.get("alpha", 0.0)),
            }
            for c, p in self._class_params.items()
        }


class ZhongDensityRatioWeighter:
    """Zhong 2024 source importance weighting w(x) = clip(P(T|x)/P(S|x) * n_S/n_T, [0.25, 3.0])."""

    def __init__(self, *, w_min: float = 0.25, w_max: float = 3.0, reg_c: float = 0.35) -> None:
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.reg_c = float(reg_c)
        self._scaler: Optional[StandardScaler] = None
        self._clf: Optional[LogisticRegression] = None
        self._prior_ratio: float = 1.0
        self._fitted: bool = False

    def fit(self, X_src: np.ndarray, X_tgt: np.ndarray) -> "ZhongDensityRatioWeighter":
        Xs = np.where(np.isfinite(X_src), np.asarray(X_src, dtype=np.float64), 0.0)
        Xt = np.where(np.isfinite(X_tgt), np.asarray(X_tgt, dtype=np.float64), 0.0)
        if len(Xs) < 16 or len(Xt) < 16:
            self._fitted = False
            return self
        # Cap subsample size so domain classifier fits in <15 ms
        if len(Xs) > 4000:
            Xs = Xs[_sample_even_indices(len(Xs), 4000)]
        if len(Xt) > 4000:
            Xt = Xt[_sample_even_indices(len(Xt), 4000)]

        X_dom = np.concatenate([Xs, Xt], axis=0)
        y_dom = np.concatenate([np.zeros(len(Xs), dtype=np.int64), np.ones(len(Xt), dtype=np.int64)])
        self._scaler = StandardScaler().fit(X_dom)
        Z_dom = np.clip(self._scaler.transform(X_dom), -10.0, 10.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._clf = LogisticRegression(C=self.reg_c, max_iter=150, solver="lbfgs")
            self._clf.fit(Z_dom, y_dom)
        self._prior_ratio = float(len(Xs)) / float(max(len(Xt), 1))
        self._fitted = True
        return self

    def weights(self, X_src: np.ndarray) -> np.ndarray:
        n = len(X_src)
        if not self._fitted or self._scaler is None or self._clf is None or n == 0:
            return np.ones(n, dtype=np.float64)
        Xs = np.where(np.isfinite(X_src), np.asarray(X_src, dtype=np.float64), 0.0)
        Z = np.clip(self._scaler.transform(Xs), -10.0, 10.0)
        p_t = np.clip(self._clf.predict_proba(Z)[:, 1], 1e-3, 1.0 - 1e-3)
        ratio = (p_t / (1.0 - p_t)) * self._prior_ratio
        w = np.clip(ratio, self.w_min, self.w_max)
        # Keep within [w_min, w_max] while centering roughly near 1.0
        mean_w = float(np.mean(w))
        if mean_w > 1e-6:
            w = np.clip(w / mean_w, self.w_min, self.w_max)
        return w


# ---------------------------------------------------------------------------
# 3. Fast Intra-Shot Module (100% Ephemeral, Strictly Gated to S0 Safe!)
# ---------------------------------------------------------------------------


class FastIntraShotModule:
    """Strictly causal, ephemeral intra-shot fast-weight module (FiLM + TTT-Linear).

    Guarantees:
    1. Starts strictly neutral at t=0 of every shot (gamma=1, beta=0, W_fast=I).
    2. Updates ONLY while `gate == 1` (S0 Safe) and NOT hot-start contaminated.
    3. Strictly FROZEN in S1/S2/S3 (zero parameter change: ||dW||==0, ||dbeta||==0, dgamma==0).
    4. Strictly reset to neutral at shot end (zero cross-shot state leakage).
    """

    def __init__(self, state_dim: int, cfg: FastSlowConfig) -> None:
        self.state_dim = int(state_dim)
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.gamma: np.ndarray = np.ones(N_PATHWAYS, dtype=np.float64)
        self.beta: np.ndarray = np.zeros(N_PATHWAYS, dtype=np.float64)
        self.W_fast: np.ndarray = np.eye(self.state_dim, dtype=np.float64)
        self._is_neutral: bool = True

    def is_neutral(self) -> bool:
        return bool(
            np.allclose(self.gamma, 1.0, atol=1e-12)
            and np.allclose(self.beta, 0.0, atol=1e-12)
            and np.allclose(self.W_fast, np.eye(self.state_dim), atol=1e-12)
        )

    def run_shot(
        self,
        raw_pathway_logits: np.ndarray,
        state_embeddings: np.ndarray,
        *,
        combiner_bias: float,
        combiner_weights: np.ndarray,
        global_logit: Optional[np.ndarray] = None,
        w_global: float = 0.0,
        tau_watch: Optional[float] = None,
        state_gate: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Run fast FiLM + TTT-Linear strictly causally across one shot and reset at end."""
        self.reset()
        started_neutral = self.is_neutral()

        r_raw = np.asarray(raw_pathway_logits, dtype=np.float64)
        H = np.asarray(state_embeddings, dtype=np.float64)
        n = len(r_raw)
        if n == 0:
            self.reset()
            return (
                np.empty((0, N_PATHWAYS), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                {
                    "started_neutral": started_neutral,
                    "reset_at_end": self.is_neutral(),
                    "use_fast_intra": bool(self.cfg.use_fast_intra),
                    "gate_trace": np.empty(0, dtype=np.int8),
                    "gamma_trace": np.empty((0, N_PATHWAYS), dtype=np.float32),
                    "beta_trace": np.empty((0, N_PATHWAYS), dtype=np.float32),
                    "ttt_delta_norm": np.empty(0, dtype=np.float32),
                    "beta_delta_norm": np.empty(0, dtype=np.float32),
                    "hot_start_bypass": False,
                },
            )

        if not self.cfg.use_fast_intra:
            self.reset()
            return (
                r_raw.copy(),
                np.zeros(n, dtype=np.float64),
                {
                    "started_neutral": started_neutral,
                    "reset_at_end": self.is_neutral(),
                    "use_fast_intra": False,
                    "gate_trace": np.zeros(n, dtype=np.int8),
                    "gamma_trace": np.ones((n, N_PATHWAYS), dtype=np.float32),
                    "beta_trace": np.zeros((n, N_PATHWAYS), dtype=np.float32),
                    "ttt_delta_norm": np.zeros(n, dtype=np.float32),
                    "beta_delta_norm": np.zeros(n, dtype=np.float32),
                    "hot_start_bypass": False,
                },
            )

        cfg = self.cfg
        H_clean = np.where(np.isfinite(H), H, 0.0)
        H_clean = np.clip(H_clean, -12.0, 12.0)
        r_clean = np.where(np.isfinite(r_raw), r_raw, 0.0)
        g_vec = np.zeros(n, dtype=np.float64) if global_logit is None else np.asarray(global_logit, dtype=np.float64)

        w_p = combiner_weights[:N_PATHWAYS]
        w_pair = combiner_weights[N_PATHWAYS : N_PATHWAYS + N_PAIRWISE]
        watch_thr = float(cfg.fast_default_watch_tau if tau_watch is None else tau_watch)
        hot_thr = float(cfg.fast_hot_start_gate) if tau_watch is None else float(watch_thr + 0.75)

        ext_gate: Optional[np.ndarray] = None
        if state_gate is not None:
            ext_gate = (np.asarray(state_gate) > 0).astype(np.int8)
            if len(ext_gate) != n:
                raise ValueError(f"state_gate length {len(ext_gate)} != shot length {n}")

        r_mod = np.empty((n, N_PATHWAYS), dtype=np.float64)
        r_ood = np.zeros(n, dtype=np.float64)
        gate_trace = np.zeros(n, dtype=np.int8)
        gamma_trace = np.empty((n, N_PATHWAYS), dtype=np.float32)
        beta_trace = np.empty((n, N_PATHWAYS), dtype=np.float32)
        ttt_delta_norm = np.zeros(n, dtype=np.float32)
        beta_delta_norm = np.zeros(n, dtype=np.float32)

        prefix_k = max(2, int(cfg.fast_prefix_steps))
        lag = max(1, int(cfg.ttt_lag_steps))
        eye_d = np.eye(self.state_dim, dtype=np.float64)

        prefix_r: List[np.ndarray] = []
        prefix_err: List[float] = []
        mu_r0: Optional[np.ndarray] = None
        sigma_r0: Optional[np.ndarray] = None
        sigma_local: Optional[np.ndarray] = None
        sigma_ttt: float = 0.50
        hot_start_bypass = False

        for i in range(n):
            ri = r_clean[i]
            hi = H_clean[i]

            # 1. Strictly causal prediction BEFORE any fast-weight update at step i
            rm = self.gamma * ri - self.beta
            r_mod[i] = rm

            # Compute causal pre-update TTT-Linear continuity residual
            if i >= lag:
                h_prev = H_clean[i - lag]
                pred_h = self.W_fast @ h_prev
                err_vec = hi - pred_h
                err_norm = float(np.linalg.norm(err_vec))
            else:
                h_prev = hi
                err_vec = np.zeros(self.state_dim, dtype=np.float64)
                err_norm = 0.0

            if i >= prefix_k and i >= lag:
                r_ood[i] = float(
                    np.clip(math.log((err_norm + 0.05) / (sigma_ttt + 0.05)), -0.35, 4.0)
                )
            else:
                r_ood[i] = 0.0

            # Estimate current slow+modulated logit strictly causally to evaluate S0 Safe gate
            r_pos = np.maximum(rm, 0.0)
            pair_sum = 0.0
            for k, (p, q) in enumerate(PAIRWISE_INDEX_PAIRS):
                pair_sum += float(w_pair[k]) * float(r_pos[p] * r_pos[q])
            cur_est_logit = (
                float(combiner_bias)
                + float(np.dot(w_p, rm))
                + pair_sum
                + float(w_global) * float(g_vec[i])
            )

            # Prefix warmup & hot-start absolute bypass detection
            if i < prefix_k:
                if cur_est_logit >= hot_thr:
                    hot_start_bypass = True
                prefix_r.append(ri)
                if i >= lag:
                    prefix_err.append(err_norm)
                gamma_trace[i] = self.gamma.astype(np.float32)
                beta_trace[i] = self.beta.astype(np.float32)
                if i == prefix_k - 1:
                    mat_r = np.stack(prefix_r, axis=0)
                    mu_r0 = np.median(mat_r, axis=0)
                    mad_r = 1.4826 * np.median(np.abs(mat_r - mu_r0[None, :]), axis=0)
                    sigma_r0 = np.maximum(mad_r, 0.35)
                    sigma_local = sigma_r0.copy()
                    if prefix_err:
                        sigma_ttt = float(max(0.20, np.median(prefix_err) + 0.5 * np.std(prefix_err)))
                continue

            assert mu_r0 is not None and sigma_r0 is not None and sigma_local is not None

            # 2. Evaluate strict S0 Safe gate (gate == 1 iff S0 Safe AND not hot-start AND calm)
            dev_norm = float(np.sqrt(np.mean(((ri - mu_r0) / sigma_r0) ** 2)))
            in_s0 = (cur_est_logit < watch_thr) and (not hot_start_bypass) and (dev_norm < cfg.fast_dev_gate)
            if ext_gate is not None:
                in_s0 = in_s0 and (ext_gate[i] == 1)

            gate_trace[i] = 1 if in_s0 else 0

            # 3. Update fast weights ONLY when gate == 1 (STRICT FREEZE in S1/S2/S3!)
            if in_s0:
                prev_beta = self.beta.copy()
                prev_W = self.W_fast.copy()

                # (a) Bounded fast FiLM offset beta_fast: tracks quiet flat-top offset only
                # Clamp both relative to 0 AND relative to 0.85 * sigma_r0
                beta_cap = np.minimum(cfg.fast_max_beta, 0.85 * sigma_r0)
                target_beta = np.clip(ri - mu_r0, -beta_cap, beta_cap)
                cand_beta = (1.0 - cfg.fast_eta_beta) * self.beta + cfg.fast_eta_beta * target_beta
                self.beta = np.clip(cand_beta, -beta_cap, beta_cap)

                # (b) Bounded fast FiLM volatility reliability gain gamma_fast
                abs_dev = np.abs(ri - mu_r0)
                sigma_local = 0.94 * sigma_local + 0.06 * np.maximum(abs_dev, 0.25)
                target_gamma = np.clip(sigma_r0 / np.maximum(sigma_local, 0.25), cfg.fast_gamma_min, cfg.fast_gamma_max)
                self.gamma = (1.0 - cfg.fast_eta_gamma) * self.gamma + cfg.fast_eta_gamma * target_gamma

                # (c) Genuine TTT-Linear / normalized LMS-RLS fast dynamics continuity update
                if i >= lag:
                    denom = float(np.dot(h_prev, h_prev)) + 1.0
                    step_W = (cfg.ttt_eta / denom) * np.outer(err_vec, h_prev)
                    cand_W = (1.0 - cfg.ttt_decay_to_eye) * self.W_fast + cfg.ttt_decay_to_eye * eye_d + step_W
                    diff_eye = cand_W - eye_d
                    frob = float(np.linalg.norm(diff_eye, ord="fro"))
                    if frob > cfg.ttt_max_fro_norm:
                        cand_W = eye_d + diff_eye * (cfg.ttt_max_fro_norm / frob)
                    self.W_fast = cand_W
                    sigma_ttt = 0.95 * sigma_ttt + 0.05 * max(err_norm, 0.20)

                beta_delta_norm[i] = float(np.linalg.norm(self.beta - prev_beta))
                ttt_delta_norm[i] = float(np.linalg.norm(self.W_fast - prev_W, ord="fro"))
            else:
                beta_delta_norm[i] = 0.0
                ttt_delta_norm[i] = 0.0

            gamma_trace[i] = self.gamma.astype(np.float32)
            beta_trace[i] = self.beta.astype(np.float32)

        # 4. Reset cleanly at shot end (100% ephemeral guarantee!)
        self.reset()
        reset_at_end = self.is_neutral()

        trace = {
            "started_neutral": started_neutral,
            "reset_at_end": reset_at_end,
            "use_fast_intra": True,
            "gate_trace": gate_trace,
            "gamma_trace": gamma_trace,
            "beta_trace": beta_trace,
            "ttt_delta_norm": ttt_delta_norm,
            "beta_delta_norm": beta_delta_norm,
            "hot_start_bypass": bool(hot_start_bypass),
        }
        return r_mod, r_ood, trace


# ---------------------------------------------------------------------------
# 4. Slow Inter-Shot Combiner (Closed-Form Forgetting-Factor RLS on 16 Weights)
# ---------------------------------------------------------------------------


class SlowRLSCombiner:
    """Closed-form forgetting-factor RLS + L2 prior anchor on the 16 slow combiner weights.

    Weights vector w (16,):
      [w_P1..w_P5 (5), w_pair_0..w_pair_9 (10), w_ood (1)] + scalar bias.
    Enforces non-negative pathway weights (w_p >= min_pathway_w) and non-negative w_ood so
    every physical pathway's risk remains monotonically interpretable.
    """

    def __init__(self, cfg: FastSlowConfig) -> None:
        self.cfg = cfg
        self.bias: float = 0.0
        self.w: np.ndarray = np.zeros(N_COMBINER_WEIGHTS, dtype=np.float64)
        self.w[:N_PATHWAYS] = 1.0 / N_PATHWAYS
        self.w[-1] = float(cfg.fast_ood_init_weight)

        self.prior_bias: float = 0.0
        self.prior_w: np.ndarray = self.w.copy()

        # RLS precision/covariance over augmented vector [1, phi(16)] -> 17x17
        self.P: np.ndarray = np.eye(N_COMBINER_WEIGHTS + 1, dtype=np.float64) * 0.50

    def _project_weights(self, bias: float, w: np.ndarray) -> Tuple[float, np.ndarray]:
        wc = np.asarray(w, dtype=np.float64).copy()
        wc[:N_PATHWAYS] = np.clip(wc[:N_PATHWAYS], self.cfg.rls_min_pathway_w, self.cfg.rls_max_pathway_w)
        # Strictly non-negative pairwise multi-pathway synergy (never subtract risk when 2 pathways fire!)
        wc[N_PATHWAYS : N_PATHWAYS + N_PAIRWISE] = np.clip(
            wc[N_PATHWAYS : N_PATHWAYS + N_PAIRWISE], 0.0, self.cfg.rls_max_pair_w
        )
        wc[-1] = float(np.clip(wc[-1], 0.0, self.cfg.rls_max_ood_w))
        return float(np.clip(bias, -6.0, 6.0)), wc

    def set_prior(self, bias: float, w: np.ndarray) -> None:
        b_p, w_p = self._project_weights(bias, w)
        self.bias = b_p
        self.w = w_p.copy()
        self.prior_bias = b_p
        self.prior_w = w_p.copy()
        self.P = np.eye(N_COMBINER_WEIGHTS + 1, dtype=np.float64) * 0.35

    def fit_offline_logistic(
        self,
        phi: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        *,
        l2_reg: float = 2.0,
        anchor_bias: Optional[float] = None,
        anchor_w: Optional[np.ndarray] = None,
        anchor_strength: float = 0.0,
    ) -> Tuple[float, np.ndarray]:
        """Fit calibrated non-negative combiner via L-BFGS-B on logistic loss + L2/prior anchor."""
        b_opt, w_opt, _ = self.fit_offline_logistic_with_global(
            phi,
            y,
            sample_weight,
            g_logit=None,
            max_w_global=0.0,
            l2_reg=l2_reg,
            anchor_bias=anchor_bias,
            anchor_w=anchor_w,
            anchor_strength=anchor_strength,
        )
        return b_opt, w_opt

    def fit_offline_logistic_with_global(
        self,
        phi: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        *,
        g_logit: Optional[np.ndarray] = None,
        min_w_global: float = 0.0,
        max_w_global: float = 1.50,
        l2_reg: float = 2.0,
        anchor_bias: Optional[float] = None,
        anchor_w: Optional[np.ndarray] = None,
        anchor_w_global: float = 0.0,
        anchor_strength: float = 0.0,
    ) -> Tuple[float, np.ndarray, float]:
        """Jointly fit calibrated [bias, w(16), w_global] via L-BFGS-B on OOF logits."""
        X_f = np.where(np.isfinite(phi), np.asarray(phi, dtype=np.float64), 0.0)
        y_f = np.asarray(y, dtype=np.float64)
        sw = np.ones(len(y_f), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        sw = sw / max(float(np.mean(sw)), 1e-6)
        X_f = np.clip(X_f, -15.0, 15.0)

        use_g = (g_logit is not None) and (max_w_global > 0.0) and (len(g_logit) == len(y_f))
        if use_g:
            g_arr = np.clip(np.where(np.isfinite(g_logit), np.asarray(g_logit, dtype=np.float64), 0.0), -12.0, 12.0)
            if float(np.std(g_arr)) < 1e-4:
                use_g = False
        else:
            g_arr = np.zeros(len(y_f), dtype=np.float64)

        lo_wg = float(min(max(0.0, min_w_global), max_w_global)) if use_g else 0.0
        hi_wg = float(max_w_global) if use_g else 0.0

        a_b = 0.0 if anchor_bias is None else float(anchor_bias)
        a_w = self.prior_w if anchor_w is None else np.asarray(anchor_w, dtype=np.float64)
        a_wg = float(anchor_w_global)

        wg_init = float(np.clip(max(lo_wg, 0.75), lo_wg, hi_wg)) if use_g else 0.0
        w_init = self.w.copy()
        w_init[N_PATHWAYS : N_PATHWAYS + N_PAIRWISE] = np.maximum(w_init[N_PATHWAYS : N_PATHWAYS + N_PAIRWISE], 0.0)
        theta0 = np.concatenate([[self.bias], w_init, [wg_init]])
        bounds: List[Tuple[float, float]] = [(-6.0, 6.0)]
        for _ in range(N_PATHWAYS):
            bounds.append((self.cfg.rls_min_pathway_w, self.cfg.rls_max_pathway_w))
        for _ in range(N_PAIRWISE):
            bounds.append((0.0, self.cfg.rls_max_pair_w))
        bounds.append((0.0, self.cfg.rls_max_ood_w))
        bounds.append((lo_wg, hi_wg))

        n = max(len(y_f), 1)

        def loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            b = theta[0]
            w = theta[1 : 1 + N_COMBINER_WEIGHTS]
            wg = theta[-1]
            z = b + X_f @ w + (wg * g_arr if use_g else 0.0)
            loss_vec = np.logaddexp(0.0, z) - y_f * z
            p = _sigmoid(z)
            diff = (p - y_f) * sw / n
            g_b = float(np.sum(diff))
            g_w = X_f.T @ diff
            g_wg = float(np.dot(g_arr, diff)) if use_g else 0.0

            loss = float(np.dot(sw, loss_vec) / n)
            reg_vec = np.full(N_COMBINER_WEIGHTS, l2_reg / n, dtype=np.float64)
            reg_vec[N_PATHWAYS : N_PATHWAYS + N_PAIRWISE] *= 2.5
            loss += 0.5 * float(np.sum(reg_vec * (w * w)))
            g_w = g_w + reg_vec * w
            if use_g:
                reg_g = (l2_reg / n)
                loss += 0.5 * reg_g * (wg * wg)
                g_wg += reg_g * wg

            if anchor_strength > 0.0:
                loss += 0.5 * anchor_strength * ((b - a_b) ** 2 + float(np.sum((w - a_w) ** 2)))
                g_b += anchor_strength * (b - a_b)
                g_w = g_w + anchor_strength * (w - a_w)
                if use_g:
                    loss += 0.5 * anchor_strength * ((wg - a_wg) ** 2)
                    g_wg += anchor_strength * (wg - a_wg)

            return loss, np.concatenate([[g_b], g_w, [g_wg]])

        res = minimize(loss_and_grad, theta0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80})
        b_opt, w_opt = self._project_weights(float(res.x[0]), res.x[1 : 1 + N_COMBINER_WEIGHTS])
        wg_opt = float(np.clip(res.x[-1], lo_wg, hi_wg)) if use_g else 0.0
        return b_opt, w_opt, wg_opt

    def rls_step_shot(
        self,
        phi_rows: np.ndarray,
        y_rows: np.ndarray,
        w_rows: np.ndarray,
        *,
        fixed_offset: Optional[np.ndarray] = None,
    ) -> None:
        """Closed-form forgetting-factor IRLS/RLS shot-by-shot update (<0.5 ms)."""
        if len(phi_rows) == 0:
            return
        X_f = np.clip(np.where(np.isfinite(phi_rows), np.asarray(phi_rows, dtype=np.float64), 0.0), -12.0, 12.0)
        y_f = np.asarray(y_rows, dtype=np.float64)
        sw = np.asarray(w_rows, dtype=np.float64)
        sw = np.clip(sw, 0.05, 5.0)
        sw = sw / max(float(np.sum(sw)), 1e-6)
        off = (
            np.zeros(len(X_f), dtype=np.float64)
            if fixed_offset is None
            else np.clip(np.where(np.isfinite(fixed_offset), np.asarray(fixed_offset, dtype=np.float64), 0.0), -15.0, 15.0)
        )

        theta = np.concatenate([[self.bias], self.w])
        theta_prior = np.concatenate([[self.prior_bias], self.prior_w])
        lam = float(np.clip(self.cfg.rls_lambda, 0.90, 0.999))

        # Augmented design matrix A = [1, phi]
        A = np.concatenate([np.ones((len(X_f), 1), dtype=np.float64), X_f], axis=1)
        z = A @ theta + off
        p = _sigmoid(z)
        # IRLS pseudo-residual (bounded) and Fisher curvature weight
        fisher = np.maximum(p * (1.0 - p), 0.05) * sw
        grad = A.T @ ((y_f - p) * sw)

        # Update inverse covariance P with forgetting factor + Woodbury/rank-k update
        P_pred = self.P / lam
        H_shot = (A.T * fisher[None, :]) @ A
        # Exact 17x17 matrix inversion (<0.05 ms!) keeps P strictly symmetric positive definite
        P_inv = np.linalg.inv(P_pred + 1e-6 * np.eye(len(theta))) + H_shot + self.cfg.rls_prior_anchor * np.eye(len(theta))
        self.P = np.linalg.inv(P_inv)
        self.P = 0.5 * (self.P + self.P.T)

        # Bounded step with prior pull toward J-TEXT anchor
        raw_delta = self.P @ (grad - self.cfg.rls_prior_anchor * (theta - theta_prior))
        step_norm = float(np.linalg.norm(raw_delta))
        if step_norm > self.cfg.rls_max_step:
            raw_delta = raw_delta * (self.cfg.rls_max_step / step_norm)

        theta_new = theta + raw_delta
        self.bias, self.w = self._project_weights(float(theta_new[0]), theta_new[1:])

    def predict(self, pathway_logits: np.ndarray, fast_ood_logit: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact additive decomposition returning (total_core_logit, pathway_contrib, pairwise_contrib)."""
        r = np.asarray(pathway_logits, dtype=np.float64)
        ood = np.asarray(fast_ood_logit, dtype=np.float64)
        w_p = self.w[:N_PATHWAYS]
        w_pair = self.w[N_PATHWAYS : N_PATHWAYS + N_PAIRWISE]
        w_ood = float(self.w[-1])

        pathway_contrib = r * w_p[None, :]
        r_pos = np.maximum(r, 0.0)
        pairwise_contrib = np.empty((len(r), N_PAIRWISE), dtype=np.float64)
        for k, (p, q) in enumerate(PAIRWISE_INDEX_PAIRS):
            pairwise_contrib[:, k] = w_pair[k] * (r_pos[:, p] * r_pos[:, q])

        total_core = (
            float(self.bias)
            + np.sum(pathway_contrib, axis=1)
            + np.sum(pairwise_contrib, axis=1)
            + w_ood * ood
        )
        return total_core, pathway_contrib, pairwise_contrib


# ---------------------------------------------------------------------------
# 5. CLS Dual-Timescale Memory (Tier-2 Ai 2026 Trapezoidal + Tier-3 Stratified)
# ---------------------------------------------------------------------------


@dataclass
class ShotWitnessRecord:
    shot_id: int
    rank: int
    is_disrupt: bool
    outcome_kind: str
    ip_band: str
    era: str
    X_w: np.ndarray  # (K, D) float32
    y_w: np.ndarray  # (K,) float32
    w_w: np.ndarray  # (K,) float32
    lead_w: Optional[np.ndarray] = None  # (K,) float32 lead_ms (>0 for positives, -1.0 for negatives)
    fls_w: Optional[np.ndarray] = None  # (K,) float32 shot fls_onset_ms (for positives, -1.0 for negatives)
    X_cand: Optional[np.ndarray] = None  # (<=32, D) float32 compact candidate excursion bank (safe shots only)
    X_seq: Optional[np.ndarray] = None  # (L_seq, D) float32 primary contiguous window for Arch-2 TCN
    y_seq: Optional[np.ndarray] = None  # (L_seq,) float32
    w_seq: Optional[np.ndarray] = None  # (L_seq,) float32
    seq_windows: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)
    witness_indices: Optional[np.ndarray] = None  # (K,) int64 grid indices for X_w
    fls_onset_ms: Optional[float] = None
    severity: float = 0.0


class CLSDualMemory:
    """Complementary Learning Systems Dual Memory:
    - Tier 2: Ai 2026 trapezoidal 200-shot recency buffer (`2 -> 1 -> 0.3`).
    - Tier 3: Stratified `(Ip_band x class x era)` episodic bank for hard-FP, hard-FN,
              diverse safe, and diverse disruptions, strictly capped at `<= 30%` of Tier-2 mass.
    - Source Anchor Replay: Compact J-TEXT shots aligned online via exact 28x28 S-CORAL + Zhong weights.
    """

    def __init__(self, cfg: FastSlowConfig) -> None:
        self.cfg = cfg
        self.short_term: deque[ShotWitnessRecord] = deque(maxlen=int(cfg.short_term_cap))
        self.tier3_hard_fp: List[ShotWitnessRecord] = []
        self.tier3_hard_fn: List[ShotWitnessRecord] = []
        self.tier3_safe: List[ShotWitnessRecord] = []
        self.tier3_disrupt: List[ShotWitnessRecord] = []
        self.source_bank: List[ShotWitnessRecord] = []
        self.n_target_d: int = 0
        self.n_target_n: int = 0
        self.n_target_total: int = 0

    def set_source_bank(self, records: Sequence[ShotWitnessRecord]) -> None:
        cap = int(self.cfg.source_replay_max_shots)
        if len(records) <= cap:
            self.source_bank = list(records)
            return
        dis = [r for r in records if r.is_disrupt]
        nor = [r for r in records if not r.is_disrupt]
        n_d = min(len(dis), cap // 2)
        n_n = min(len(nor), cap - n_d)
        keep_d = [dis[i] for i in _sample_even_indices(len(dis), n_d)]
        keep_n = [nor[i] for i in _sample_even_indices(len(nor), n_n)]
        self.source_bank = keep_d + keep_n

    def _recency_weight(self, age: int) -> float:
        """Ai 2026 Fig. 4 trapezoidal profile: 2->1 over 0..50, 1 over 50..150, 1->0.3 over 150..200."""
        cfg = self.cfg
        r1 = max(1, int(cfg.recency_recent_shots))
        r2 = max(r1 + 1, int(cfg.recency_general_shots))
        r3 = max(r2 + 1, int(cfg.short_term_cap))
        if age <= r1:
            return float(cfg.recency_max_weight - (cfg.recency_max_weight - 1.0) * (age / r1))
        if age <= r2:
            return 1.0
        frac = min(1.0, (age - r2) / max(r3 - r2, 1))
        return float(1.0 - (1.0 - cfg.recency_min_weight) * frac)

    def _insert_stratified(self, bucket: List[ShotWitnessRecord], rec: ShotWitnessRecord, cap: int) -> None:
        bucket.append(rec)
        if len(bucket) <= cap:
            return
        # Evict from the most over-represented (ip_band, era) stratum, preferring oldest/lowest severity
        strata_counts: Dict[Tuple[str, str], int] = {}
        for r in bucket:
            k = (r.ip_band, r.era)
            strata_counts[k] = strata_counts.get(k, 0) + 1
        max_count = max(strata_counts.values())
        cand_idx = [
            i for i, r in enumerate(bucket) if strata_counts[(r.ip_band, r.era)] == max_count
        ]
        evict_i = min(cand_idx, key=lambda i: (bucket[i].severity, bucket[i].rank))
        bucket.pop(evict_i)

    def add_target_shot(self, rec: ShotWitnessRecord) -> None:
        self.short_term.append(rec)
        self.n_target_total += 1
        if rec.is_disrupt:
            self.n_target_d += 1
            if rec.outcome_kind in ("Miss", "Late"):
                self._insert_stratified(self.tier3_hard_fn, rec, self.cfg.tier3_cap_per_bucket)
            else:
                self._insert_stratified(self.tier3_disrupt, rec, self.cfg.tier3_cap_per_bucket)
        else:
            self.n_target_n += 1
            if rec.outcome_kind == "FP":
                self._insert_stratified(self.tier3_hard_fp, rec, self.cfg.tier3_cap_per_bucket)
            else:
                self._insert_stratified(self.tier3_safe, rec, self.cfg.tier3_cap_per_bucket)

    def assemble_training_batch(
        self,
        *,
        current_rank: int,
        use_scoral: bool = True,
        use_zhong: bool = True,
    ) -> Dict[str, Any]:
        """Assemble Tier-2 + Tier-3 (capped <=30% mass) + S-CORAL/Zhong J-TEXT source replay."""
        st_list = list(self.short_term)
        st_ids = {r.shot_id for r in st_list}

        tgt_X: List[np.ndarray] = []
        tgt_y: List[np.ndarray] = []
        tgt_w: List[np.ndarray] = []
        tgt_lead: List[np.ndarray] = []
        tgt_fls: List[np.ndarray] = []
        tgt_sids: List[np.ndarray] = []
        tgt_seqs: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, int]] = []
        cand_safe_records: List[Tuple[ShotWitnessRecord, float]] = []

        def _rec_lead_fls(rec: ShotWitnessRecord) -> Tuple[np.ndarray, np.ndarray]:
            k = len(rec.y_w)
            lw = (
                rec.lead_w.astype(np.float32)
                if (rec.lead_w is not None and len(rec.lead_w) == k)
                else np.where(rec.y_w >= 0.5, float(rec.fls_onset_ms or 125.0), -1.0).astype(np.float32)
            )
            fw = (
                rec.fls_w.astype(np.float32)
                if (rec.fls_w is not None and len(rec.fls_w) == k)
                else np.where(rec.y_w >= 0.5, float(rec.fls_onset_ms or 125.0), -1.0).astype(np.float32)
            )
            return lw, fw

        # Tier-2 recency mass
        tier2_mass = 0.0
        n_st = len(st_list)
        n_tgt_d_shots = 0
        n_tgt_n_shots = 0
        for idx, rec in enumerate(st_list):
            age = (n_st - 1) - idx
            rw = self._recency_weight(age)
            w_eff = rec.w_w.astype(np.float64) * rw
            tier2_mass += float(np.sum(w_eff))
            lw, fw = _rec_lead_fls(rec)
            tgt_X.append(rec.X_w)
            tgt_y.append(rec.y_w)
            tgt_w.append(w_eff)
            tgt_lead.append(lw)
            tgt_fls.append(fw)
            tgt_sids.append(np.full(len(rec.y_w), rec.shot_id, dtype=np.int64))
            if rec.is_disrupt:
                n_tgt_d_shots += 1
            else:
                n_tgt_n_shots += 1
                if rec.X_cand is not None and len(rec.X_cand) > 0:
                    cand_safe_records.append((rec, rw))
            if rec.seq_windows:
                per_w = rw / len(rec.seq_windows)
                for xs, ys, ws in rec.seq_windows:
                    tgt_seqs.append((xs, ys, ws, per_w, rec.shot_id))
            elif rec.X_seq is not None and rec.y_seq is not None and rec.w_seq is not None:
                tgt_seqs.append((rec.X_seq, rec.y_seq, rec.w_seq, rw, rec.shot_id))

        # Tier-3 stratified episodic records NOT already in Tier-2
        t3_records: List[Tuple[ShotWitnessRecord, float]] = []
        seen_t3: set[int] = set()
        for mult, bucket in (
            (1.25, self.tier3_hard_fp),
            (1.25, self.tier3_hard_fn),
            (1.0, self.tier3_safe),
            (1.0, self.tier3_disrupt),
        ):
            for rec in bucket:
                if rec.shot_id in st_ids or rec.shot_id in seen_t3:
                    continue
                seen_t3.add(rec.shot_id)
                age = max(0, int(current_rank) - rec.rank)
                decay = max(self.cfg.tier3_age_floor, 0.5 ** (age / max(self.cfg.tier3_halflife, 1.0)))
                t3_records.append((rec, mult * decay))

        if t3_records:
            raw_t3_mass = sum(float(np.sum(r.w_w)) * m for r, m in t3_records)
            max_t3_mass = float(self.cfg.tier3_max_mass_frac) * max(tier2_mass, 1.0)
            scale_t3 = min(1.0, max_t3_mass / max(raw_t3_mass, 1e-6))
            for rec, mult in t3_records:
                eff_m = mult * scale_t3
                w_eff = rec.w_w.astype(np.float64) * eff_m
                lw, fw = _rec_lead_fls(rec)
                tgt_X.append(rec.X_w)
                tgt_y.append(rec.y_w)
                tgt_w.append(w_eff)
                tgt_lead.append(lw)
                tgt_fls.append(fw)
                tgt_sids.append(np.full(len(rec.y_w), rec.shot_id, dtype=np.int64))
                if rec.is_disrupt:
                    n_tgt_d_shots += 1
                else:
                    n_tgt_n_shots += 1
                    if rec.X_cand is not None and len(rec.X_cand) > 0:
                        cand_safe_records.append((rec, eff_m))
                if rec.seq_windows:
                    per_w = eff_m / len(rec.seq_windows)
                    for xs, ys, ws in rec.seq_windows:
                        tgt_seqs.append((xs, ys, ws, per_w, rec.shot_id))
                elif rec.X_seq is not None and rec.y_seq is not None and rec.w_seq is not None:
                    tgt_seqs.append((rec.X_seq, rec.y_seq, rec.w_seq, eff_m, rec.shot_id))

        feat_dim = (
            int(tgt_X[0].shape[1])
            if tgt_X
            else (int(self.source_bank[0].X_w.shape[1]) if self.source_bank else N_FEATURES_DEFAULT)
        )
        X_tgt = np.concatenate(tgt_X, axis=0) if tgt_X else np.empty((0, feat_dim), dtype=np.float32)
        y_tgt = np.concatenate(tgt_y, axis=0) if tgt_y else np.empty(0, dtype=np.float32)
        w_tgt = np.concatenate(tgt_w, axis=0) if tgt_w else np.empty(0, dtype=np.float64)
        lead_tgt = np.concatenate(tgt_lead, axis=0) if tgt_lead else np.empty(0, dtype=np.float32)
        fls_tgt = np.concatenate(tgt_fls, axis=0) if tgt_fls else np.empty(0, dtype=np.float32)
        sids_tgt = np.concatenate(tgt_sids, axis=0) if tgt_sids else np.empty(0, dtype=np.int64)

        # Balance class weights across target shots
        w_tgt = _balance_binary_weights(y_tgt, w_tgt)

        # Source anchor replay with exact D x D S-CORAL + Zhong 2024 density-ratio weights
        X_src_aligned = np.empty((0, feat_dim), dtype=np.float32)
        y_src = np.empty(0, dtype=np.float32)
        w_src = np.empty(0, dtype=np.float64)
        lead_src = np.empty(0, dtype=np.float32)
        fls_src = np.empty(0, dtype=np.float32)
        sids_src = np.empty(0, dtype=np.int64)
        src_seqs: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, int]] = []
        scoral_diag: Dict[int, Dict[str, Any]] = {}

        if self.source_bank and len(X_tgt) > 0:
            Xs_raw = np.concatenate([r.X_w for r in self.source_bank], axis=0)
            y_src = np.concatenate([r.y_w for r in self.source_bank], axis=0)
            ws_base = np.concatenate([r.w_w.astype(np.float64) for r in self.source_bank], axis=0)
            src_lf = [_rec_lead_fls(r) for r in self.source_bank]
            lead_src = np.concatenate([p[0] for p in src_lf], axis=0)
            fls_src = np.concatenate([p[1] for p in src_lf], axis=0)
            sids_src = np.concatenate(
                [np.full(len(r.y_w), -100000 - i, dtype=np.int64) for i, r in enumerate(self.source_bank)],
                axis=0,
            )

            scoral = FullSCoralAligner(
                reg=self.cfg.scoral_reg,
                diag_threshold=self.cfg.scoral_diag_threshold,
                shrink_k=self.cfg.scoral_shrink_k,
                eig_min=self.cfg.scoral_eig_min,
                eig_max=self.cfg.scoral_eig_max,
            )
            if use_scoral:
                scoral.fit(
                    Xs_raw,
                    (y_src >= 0.5).astype(np.int64),
                    X_tgt,
                    (y_tgt >= 0.5).astype(np.int64),
                    n_tgt_shots_by_class={0: n_tgt_n_shots, 1: n_tgt_d_shots},
                )
                X_src_aligned = scoral.transform(Xs_raw, (y_src >= 0.5).astype(np.int64))
                scoral_diag = scoral.class_diagnostics
            else:
                X_src_aligned = Xs_raw.copy()

            if use_zhong:
                zhong = ZhongDensityRatioWeighter(
                    w_min=self.cfg.zhong_w_min, w_max=self.cfg.zhong_w_max
                ).fit(X_src_aligned, X_tgt)
                w_z = zhong.weights(X_src_aligned)
            else:
                w_z = np.ones(len(X_src_aligned), dtype=np.float64)

            ws_eff = _balance_binary_weights(y_src, ws_base * w_z)
            # Smoothly decay source replay mass as target EAST memory grows
            src_frac = float(
                self.cfg.source_replay_min_weight
                + (self.cfg.source_replay_init_weight - self.cfg.source_replay_min_weight)
                * math.exp(-self.n_target_total / max(self.cfg.source_replay_decay_shots, 1.0))
            )
            tgt_mass_tot = max(float(np.sum(w_tgt)), 1.0)
            src_mass_tot = max(float(np.sum(ws_eff)), 1e-6)
            w_src = ws_eff * (src_frac * tgt_mass_tot / src_mass_tot)

            # Sequence replay for Arch-2 TCN
            seq_scale = src_frac
            for i, rec in enumerate(self.source_bank):
                wins = rec.seq_windows if rec.seq_windows else (
                    [(rec.X_seq, rec.y_seq, rec.w_seq)]
                    if (rec.X_seq is not None and rec.y_seq is not None and rec.w_seq is not None)
                    else []
                )
                if wins:
                    per_w = seq_scale / len(wins)
                    for xs, ys, ws in wins:
                        X_sq = scoral.transform(xs, (ys >= 0.5).astype(np.int64)) if use_scoral else xs
                        src_seqs.append((X_sq, ys, ws, per_w, -100000 - i))

        X_all = np.concatenate([X_tgt, X_src_aligned], axis=0) if len(X_src_aligned) > 0 else X_tgt
        y_all = np.concatenate([y_tgt, y_src], axis=0) if len(y_src) > 0 else y_tgt
        w_all = np.concatenate([w_tgt, w_src], axis=0) if len(w_src) > 0 else w_tgt
        lead_all = np.concatenate([lead_tgt, lead_src], axis=0) if len(lead_src) > 0 else lead_tgt
        fls_all = np.concatenate([fls_tgt, fls_src], axis=0) if len(fls_src) > 0 else fls_tgt
        sids_all = np.concatenate([sids_tgt, sids_src], axis=0) if len(sids_src) > 0 else sids_tgt

        return {
            "X": X_all,
            "y": y_all,
            "w": w_all,
            "lead_ms": lead_all,
            "fls_ms": fls_all,
            "shot_ids": sids_all,
            "X_tgt": X_tgt,
            "y_tgt": y_tgt,
            "w_tgt": w_tgt,
            "lead_tgt": lead_tgt,
            "fls_tgt": fls_tgt,
            "sids_tgt": sids_tgt,
            "cand_safe_records": cand_safe_records,
            "seqs": tgt_seqs + src_seqs,
            "tgt_seqs": tgt_seqs,
            "n_tgt_d_shots": n_tgt_d_shots,
            "n_tgt_n_shots": n_tgt_n_shots,
            "scoral_diag": scoral_diag,
        }


def _balance_binary_weights(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Normalize positive & negative total sample weights to equal mass."""
    if len(y) == 0:
        return w.copy()
    out = np.asarray(w, dtype=np.float64).copy()
    pos = y >= 0.5
    neg = ~pos
    m_pos = float(np.sum(out[pos]))
    m_neg = float(np.sum(out[neg]))
    if m_pos > 1e-9 and m_neg > 1e-9:
        total = m_pos + m_neg
        out[pos] *= (0.5 * total) / m_pos
        out[neg] *= (0.5 * total) / m_neg
    return out


# ---------------------------------------------------------------------------
# 6. Witness Mining (J-TEXT Multi-Horizon FLS & EAST Causal FLS + FP/FN Mining)
# ---------------------------------------------------------------------------


def _extract_sequence_window(
    X: np.ndarray,
    y_full: np.ndarray,
    w_full: np.ndarray,
    center_idx: int,
    seq_len: int,
    *,
    ensure_full_len: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract a contiguous causal window of length <= seq_len ending near center_idx."""
    n = len(X)
    if n == 0:
        return (
            np.empty((0, X.shape[1]), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )
    hi = min(n, max(1, int(center_idx) + 1))
    if ensure_full_len:
        hi = min(n, max(hi, min(n, int(seq_len))))
    lo = max(0, hi - int(seq_len))
    return (
        X[lo:hi].astype(np.float32, copy=True),
        y_full[lo:hi].astype(np.float32, copy=True),
        w_full[lo:hi].astype(np.float32, copy=True),
    )


def _select_separated_topk(priority: np.ndarray, k: int, min_gap: int = 6) -> np.ndarray:
    """Select up to `k` highest-priority indices with temporal separation >= `min_gap` steps."""
    n = len(priority)
    if n == 0 or k <= 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(priority)[::-1]
    picked: List[int] = []
    gap = max(1, int(min_gap))
    for idx in order:
        i = int(idx)
        if all(abs(i - p) >= gap for p in picked):
            picked.append(i)
            if len(picked) >= k:
                break
    if len(picked) < min(k, n):
        picked_set = set(picked)
        for idx in order:
            i = int(idx)
            if i not in picked_set:
                picked.append(i)
                picked_set.add(i)
                if len(picked) >= min(k, n):
                    break
    return np.array(picked, dtype=np.int64)


def mine_shot_witnesses(
    X: np.ndarray,
    times: np.ndarray,
    *,
    is_disrupt: bool,
    down_time: Optional[float],
    fls_onset_ms: float,
    scores: Optional[np.ndarray],
    outcome_kind: str,
    alarm_idx: Optional[int],
    shot_id: int,
    rank: int,
    ip_band: str,
    era: str,
    cfg: FastSlowConfig,
) -> Optional[ShotWitnessRecord]:
    """Mine asymmetric temporally-separated hard-negatives + 3-horizon disruptive witnesses."""
    n = len(X)
    if n == 0:
        return None
    X_clip = np.clip(np.where(np.isfinite(X), X, 0.0), -12.0, 12.0)
    row_norm = np.linalg.norm(X_clip, axis=1).astype(np.float64)
    has_scores = scores is not None and len(scores) == n
    sc = (
        np.where(np.isfinite(scores), np.asarray(scores, dtype=np.float64), 0.0)
        if has_scores
        else row_norm
    )
    y_full = np.zeros(n, dtype=np.float32)
    w_full = np.zeros(n, dtype=np.float32)

    if not is_disrupt:
        # Normal shot: uniform flat-top (16) + temporally-separated hard-neg peaks (10, gap>=6, 1.8x)
        # + exact FP crossing peak (2.8x) + compact 32-row candidate excursion bank `X_cand`!
        unif_idx = _sample_even_indices(n, cfg.max_neg_uniform_per_shot)
        hard_idx = _select_separated_topk(sc, int(cfg.hard_neg_top_k), min_gap=int(cfg.hard_neg_min_gap))
        hard_set = set(map(int, hard_idx))

        idx_list: List[int] = list(map(int, unif_idx)) + list(map(int, hard_idx))
        extra_fp: set[int] = set()
        if outcome_kind == "FP" and alarm_idx is not None and 0 <= alarm_idx < n:
            for d in (-2, -1, 0, 1):
                j = alarm_idx + d
                if 0 <= j < n:
                    idx_list.append(j)
                    extra_fp.add(j)

        uniq_idx = np.array(sorted(set(idx_list)), dtype=np.int64)
        X_w = X[uniq_idx].astype(np.float32, copy=True)
        y_w = np.zeros(len(uniq_idx), dtype=np.float32)
        w_w = np.ones(len(uniq_idx), dtype=np.float32)
        for pos_i, orig_i in enumerate(uniq_idx):
            oi = int(orig_i)
            if oi in extra_fp:
                w_w[pos_i] = float(cfg.fp_crossing_weight)
            elif oi in hard_set:
                w_w[pos_i] = float(cfg.hard_neg_weight)
        target_mass = float(cfg.fp_crossing_weight) if outcome_kind == "FP" else 1.0
        w_w = (w_w / max(float(np.sum(w_w)), 1e-6) * target_mass).astype(np.float32)
        lead_w = np.full(len(uniq_idx), -1.0, dtype=np.float32)
        fls_w = np.full(len(uniq_idx), -1.0, dtype=np.float32)

        # Compact <=32-row temporally-separated candidate excursion bank for fast 2-pass refresh (<1 MB)
        cand_cap = max(8, int(cfg.cand_neg_bank_size))
        sc_z = (sc - float(np.median(sc))) / max(float(np.std(sc)), 1e-3)
        rn_z = (row_norm - float(np.median(row_norm))) / max(float(np.std(row_norm)), 1e-3)
        cand_pri = np.maximum(sc_z, rn_z)
        n_cand_hard = max(4, (cand_cap * 3) // 4)
        cand_hard = _select_separated_topk(cand_pri, n_cand_hard, min_gap=max(3, int(cfg.hard_neg_min_gap) - 2))
        cand_unif = _sample_even_indices(n, max(2, cand_cap - len(cand_hard)))
        cand_idx = np.array(sorted(set(list(map(int, cand_hard)) + list(map(int, cand_unif)))), dtype=np.int64)[
            :cand_cap
        ]
        X_cand = X[cand_idx].astype(np.float32, copy=True)

        # Sample up to 3 full seq_len contiguous normal windows (mid-flat-top + peak/FP + late flat-top)
        w_full[:] = 1.0
        if outcome_kind == "FP" and alarm_idx is not None and 0 <= alarm_idx < n:
            peak_center = int(alarm_idx)
            w_full[max(0, peak_center - 4) : min(n, peak_center + 2)] *= float(cfg.fp_crossing_weight)
        else:
            peak_center = int(np.argmax(sc))

        cand_centers = [peak_center, n // 2, n - 1]
        seq_windows: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        seen_spans: set[Tuple[int, int]] = set()
        for c_idx in cand_centers:
            hi = min(n, max(int(c_idx) + 1, min(n, int(cfg.tcn_seq_len))))
            lo = max(0, hi - int(cfg.tcn_seq_len))
            if (lo, hi) in seen_spans:
                continue
            seen_spans.add((lo, hi))
            ws_win = w_full[lo:hi].astype(np.float32, copy=True)
            ws_sum = float(np.sum(ws_win))
            if ws_sum > 1e-6:
                ws_win = (ws_win / ws_sum * target_mass).astype(np.float32)
            seq_windows.append(
                (
                    X[lo:hi].astype(np.float32, copy=True),
                    y_full[lo:hi].astype(np.float32, copy=True),
                    ws_win,
                )
            )
        X_seq, y_seq, w_seq = seq_windows[0]
        severity = float(np.max(sc)) + (2.0 if outcome_kind == "FP" else 0.0)
        return ShotWitnessRecord(
            shot_id=int(shot_id),
            rank=int(rank),
            is_disrupt=False,
            outcome_kind=outcome_kind,
            ip_band=ip_band,
            era=era,
            X_w=X_w,
            y_w=y_w,
            w_w=w_w,
            lead_w=lead_w,
            fls_w=fls_w,
            X_cand=X_cand,
            X_seq=X_seq,
            y_seq=y_seq,
            w_seq=w_seq,
            seq_windows=seq_windows,
            witness_indices=uniq_idx,
            fls_onset_ms=None,
            severity=severity,
        )

    # Disruptive shot: 3-horizon sampling across (30, 80], (30, fls_onset_ms], and (30, 400] ms!
    if down_time is None:
        return None
    leads_ms = (float(down_time) - times) * 1000.0
    elig = eligible_mask(times, down_time, deadline_ms=cfg.deadline_ms)

    fls_lead = float(fls_onset_ms)
    eff_dead = float(cfg.deadline_ms)
    eff_imm_h = max(eff_dead + 50.0, float(cfg.ebm_imm_horizon_ms))
    eff_fb_h = max(eff_dead + 95.0, 125.0)
    eff_pre_h = max(eff_fb_h + 75.0, float(cfg.ebm_pre_horizon_ms))

    imm_idx = np.flatnonzero(elig & (leads_ms <= eff_imm_h))
    fls_idx = np.flatnonzero(elig & (leads_ms <= fls_lead))
    pre_idx_all = np.flatnonzero(elig & (leads_ms <= eff_pre_h))

    if len(fls_idx) < 2:
        fls_idx = np.flatnonzero(elig & (leads_ms <= eff_fb_h))
    if len(fls_idx) == 0:
        elig_idx = np.flatnonzero(elig)
        if len(elig_idx) > 0:
            fls_idx = elig_idx[-min(4, len(elig_idx)) :]
        else:
            pre_near = np.flatnonzero(leads_ms >= 0.0)
            if len(pre_near) == 0:
                return None
            fls_idx = pre_near[-min(3, len(pre_near)) :]

    chosen_pos: List[int] = []
    # (1) Immediate horizon (>deadline, imm_h] ms (up to 6 evenly + peak -> crushes fast VDEs & Late!)
    if len(imm_idx) > 0:
        chosen_pos.extend(map(int, imm_idx[_sample_even_indices(len(imm_idx), 6)]))
        chosen_pos.append(int(imm_idx[int(np.argmax(sc[imm_idx]))]))
    # (2) FLS onset window (>deadline, fls_onset_ms]
    chosen_pos.extend(map(int, fls_idx[_sample_even_indices(len(fls_idx), 7)]))
    timely_fb = np.flatnonzero(elig & (leads_ms <= eff_fb_h))
    if len(timely_fb) > 0:
        chosen_pos.append(int(timely_fb[int(np.argmax(sc[timely_fb]))]))
    # (3) Broad precursor horizon (>deadline, pre_h] ms (slow radiative / MHD cascades)
    if len(pre_idx_all) > 0:
        chosen_pos.extend(map(int, pre_idx_all[_sample_even_indices(len(pre_idx_all), 6)]))

    uniq_pos = sorted(set(chosen_pos))
    max_p = max(6, int(cfg.max_pos_per_shot))
    if len(uniq_pos) > max_p:
        # Keep evenly spaced across the union, always retaining the closest timely point
        take_p = _sample_even_indices(len(uniq_pos), max_p)
        uniq_pos = [uniq_pos[int(i)] for i in take_p]
    chosen_pos_arr = np.array(uniq_pos, dtype=np.int64)

    # Clean early safe negatives strictly before exclusion buffer
    excl_ms = max(fls_lead + 100.0, float(cfg.ebm_pre_horizon_ms) + 50.0)
    early_safe_idx = np.flatnonzero(leads_ms > excl_ms)
    chosen_neg_arr = (
        early_safe_idx[_sample_even_indices(len(early_safe_idx), min(6, cfg.max_neg_uniform_per_shot))]
        if len(early_safe_idx) >= 4
        else np.empty(0, dtype=np.int64)
    )

    is_fn = outcome_kind in ("Miss", "Late")
    pos_mass = float(cfg.error_upweight) if is_fn else 1.0
    w_pos = np.full(len(chosen_pos_arr), pos_mass / max(len(chosen_pos_arr), 1), dtype=np.float32)
    lead_pos = np.maximum(leads_ms[chosen_pos_arr], 0.0).astype(np.float32)
    fls_pos = np.full(len(chosen_pos_arr), fls_lead, dtype=np.float32)

    if len(chosen_neg_arr) > 0:
        wit_idx = np.concatenate([chosen_pos_arr, chosen_neg_arr])
        X_w = np.concatenate([X[chosen_pos_arr], X[chosen_neg_arr]], axis=0).astype(np.float32, copy=True)
        y_w = np.concatenate(
            [np.ones(len(chosen_pos_arr), dtype=np.float32), np.zeros(len(chosen_neg_arr), dtype=np.float32)]
        )
        w_neg = np.full(len(chosen_neg_arr), 0.35 / len(chosen_neg_arr), dtype=np.float32)
        w_w = np.concatenate([w_pos, w_neg])
        lead_w = np.concatenate([lead_pos, np.full(len(chosen_neg_arr), -1.0, dtype=np.float32)])
        fls_w = np.concatenate([fls_pos, np.full(len(chosen_neg_arr), -1.0, dtype=np.float32)])
    else:
        wit_idx = chosen_pos_arr.copy()
        X_w = X[chosen_pos_arr].astype(np.float32, copy=True)
        y_w = np.ones(len(chosen_pos_arr), dtype=np.float32)
        w_w = w_pos
        lead_w = lead_pos
        fls_w = fls_pos

    # Full-shot sequence labels for Arch-2 TCN (centered at end of timely window!)
    y_full[fls_idx] = 1.0
    w_full[fls_idx] = pos_mass / max(len(fls_idx), 1)
    if len(early_safe_idx) > 0:
        w_full[early_safe_idx] = 0.25 / max(len(early_safe_idx), 1)
    center = int(chosen_pos_arr[-1])
    if center < min(n - 1, 3):
        center = min(n - 1, 3)
    X_seq, y_seq, w_seq = _extract_sequence_window(X, y_full, w_full, center, cfg.tcn_seq_len)
    seq_windows_d: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = [(X_seq, y_seq, w_seq)]
    if len(early_safe_idx) >= 16:
        early_end = int(early_safe_idx[-1])
        xs_e, ys_e, ws_e = _extract_sequence_window(X, y_full, w_full, early_end, cfg.tcn_seq_len)
        if len(xs_e) >= 4 and float(np.sum(ws_e)) > 0.0:
            seq_windows_d.append((xs_e, ys_e, ws_e))

    timely_peak = float(np.max(sc[fls_idx])) if len(fls_idx) > 0 else 0.0
    severity = (-timely_peak) + (2.0 if is_fn else 0.0)

    return ShotWitnessRecord(
        shot_id=int(shot_id),
        rank=int(rank),
        is_disrupt=True,
        outcome_kind=outcome_kind,
        ip_band=ip_band,
        era=era,
        X_w=X_w,
        y_w=y_w,
        w_w=w_w,
        lead_w=lead_w,
        fls_w=fls_w,
        X_cand=None,
        X_seq=X_seq,
        y_seq=y_seq,
        w_seq=w_seq,
        seq_windows=seq_windows_d,
        witness_indices=wit_idx,
        fls_onset_ms=fls_lead,
        severity=severity,
    )


# ---------------------------------------------------------------------------
# 7. Three Competing Glass-Box Pathway Backbones (Arch-1, Arch-2, Arch-3)
# ---------------------------------------------------------------------------


class _PhysGAMModule(nn.Module):
    """Arch-1: 5 isolated tiny 2-layer SiLU pathway MLPs (d_p -> 16 -> 1, ~1.9k params total)."""

    def __init__(self, pathway_dims: Sequence[int], hidden: int = 16) -> None:
        super().__init__()
        self.nets = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(int(d), int(hidden)),
                    nn.SiLU(),
                    nn.Linear(int(hidden), int(hidden)),
                    nn.SiLU(),
                    nn.Linear(int(hidden), 1),
                )
                for d in pathway_dims
            ]
        )

    def forward_pathway(self, p: int, x_p: torch.Tensor) -> torch.Tensor:
        return self.nets[p](x_p).squeeze(-1)


class _IsolatedCausalTCNPathway(nn.Module):
    """Single-pathway 2-layer strictly causal 1D-TCN (~65 ms RF at stride=5 -> 4-dim emb + 1 logit)."""

    def __init__(self, in_dim: int, hidden: int = 12, emb_dim: int = 4) -> None:
        super().__init__()
        self.pad1 = 2  # kernel=3, dilation=1 -> 2 past steps
        self.conv1 = nn.Conv1d(int(in_dim), int(hidden), kernel_size=3, dilation=1)
        self.pad2 = 12  # kernel=5, dilation=3 -> 12 past steps (total RF = 14 steps = 70 ms @ 5ms)
        self.conv2_dw = nn.Conv1d(int(hidden), int(hidden), kernel_size=5, dilation=3, groups=int(hidden))
        self.conv2_pw = nn.Conv1d(int(hidden), int(hidden), kernel_size=1)
        self.emb_proj = nn.Linear(int(hidden), int(emb_dim))
        self.head = nn.Linear(int(emb_dim), 1)

    def forward(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x_seq: (B, T, d_p) -> conv expects (B, d_p, T)
        h = x_seq.transpose(1, 2)
        h = F.pad(h, (self.pad1, 0))
        h = F.silu(self.conv1(h))
        h_res = h
        h = F.pad(h, (self.pad2, 0))
        h = F.silu(self.conv2_pw(F.silu(self.conv2_dw(h))) + h_res)
        h = h.transpose(1, 2)  # (B, T, hidden)
        emb = torch.tanh(self.emb_proj(h))  # (B, T, emb_dim=4)
        logit = self.head(emb).squeeze(-1)  # (B, T)
        return logit, emb


class _CausalPhysNetModule(nn.Module):
    """Arch-2: 5 completely isolated causal TCNs (~5.5k params total) -> (G, 5) logits + (G, 20) emb."""

    def __init__(self, pathway_dims: Sequence[int], hidden: int = 12, emb_dim: int = 4) -> None:
        super().__init__()
        self.pathways = nn.ModuleList(
            [_IsolatedCausalTCNPathway(int(d), hidden=hidden, emb_dim=emb_dim) for d in pathway_dims]
        )

    def forward(
        self, x_seq: torch.Tensor, pathway_idx: Sequence[Tuple[int, ...]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits_list = []
        embs_list = []
        for p, cols in enumerate(pathway_idx):
            xp = x_seq[:, :, list(cols)]
            lp, ep = self.pathways[p](xp)
            logits_list.append(lp)
            embs_list.append(ep)
        logits = torch.stack(logits_list, dim=-1)  # (B, T, 5)
        embs = torch.cat(embs_list, dim=-1)  # (B, T, 20)
        return logits, embs


class _BasePathwayBackbone:
    """Common interface for Arch-1, Arch-2, and Arch-3 slow pathway encoders."""

    def __init__(self, pathway_idx: Dict[str, Tuple[int, ...]], cfg: FastSlowConfig) -> None:
        self.pathway_idx = pathway_idx
        self.pathway_cols: Tuple[Tuple[int, ...], ...] = tuple(pathway_idx[p] for p in PATHWAY_NAMES)
        self.cfg = cfg

    @property
    def ttt_state_dim(self) -> int:
        return N_PATHWAYS * 2  # Default 10 dims: [r_1..r_5, 5 pathway RMS norms]

    @property
    def param_count(self) -> int:
        return 0

    def predict_shot(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (raw_pathway_logits (G, 5), state_emb (G, D_h), global_logit (G,))."""
        raise NotImplementedError

    def predict_segments(
        self, X_all: np.ndarray, seg_slices: Optional[Sequence[Tuple[int, int]]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (raw_pathway_logits (N, 5), global_logit (N,)) for OOF recalibration."""
        r, _, g = self.predict_shot(X_all)
        return r, g

    def state_to_cpu_dict(self) -> Dict[str, Any]:
        raise NotImplementedError

    def load_cpu_dict(self, state: Dict[str, Any]) -> None:
        raise NotImplementedError


def _pathway_norm_embeddings(
    X: np.ndarray,
    raw_logits: np.ndarray,
    pathway_cols: Sequence[Tuple[int, ...]],
) -> np.ndarray:
    """Construct compact 10-dim state [r_1..r_5, 5 pathway RMS magnitudes] for Arch-1 & Arch-3 TTT."""
    n = len(X)
    emb = np.empty((n, N_PATHWAYS * 2), dtype=np.float64)
    emb[:, :N_PATHWAYS] = np.clip(raw_logits, -8.0, 8.0) * 0.5
    for p, cols in enumerate(pathway_cols):
        xp = np.clip(np.asarray(X[:, list(cols)], dtype=np.float64), -10.0, 10.0)
        emb[:, N_PATHWAYS + p] = np.sqrt(np.mean(xp * xp, axis=1) + 1e-6)
    return emb


class PhysGAMBackbone(_BasePathwayBackbone):
    """Arch-1: ~1.9k-param PyTorch 5-pathway SiLU GAM with EWC-anchored slow refresh."""

    def __init__(self, pathway_idx: Dict[str, Tuple[int, ...]], cfg: FastSlowConfig) -> None:
        super().__init__(pathway_idx, cfg)
        self.device = _resolve_torch_device(cfg.device)
        dims = [len(c) for c in self.pathway_cols]
        torch.manual_seed(int(cfg.seed))
        self.net = _PhysGAMModule(dims, hidden=cfg.gam_hidden).to(self.device)
        self.mean_: np.ndarray = np.zeros(sum(dims), dtype=np.float32)
        self.scale_: np.ndarray = np.ones(sum(dims), dtype=np.float32)
        self._src_anchor_params: Optional[List[torch.Tensor]] = None

    @property
    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=np.float32) - self.mean_) / self.scale_
        return np.clip(np.where(np.isfinite(Z), Z, 0.0), -10.0, 10.0)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        *,
        is_source: bool = True,
        seed_offset: int = 0,
    ) -> "PhysGAMBackbone":
        torch.manual_seed(int(self.cfg.seed) + int(seed_offset))
        Xf = np.where(np.isfinite(X), np.asarray(X, dtype=np.float32), 0.0)
        yf = np.asarray(y, dtype=np.float32)
        wf = np.asarray(w, dtype=np.float32)
        wf = wf / max(float(np.mean(wf)), 1e-6)

        if is_source:
            self.mean_ = np.mean(Xf, axis=0).astype(np.float32)
            self.scale_ = np.maximum(np.std(Xf, axis=0), 0.15).astype(np.float32)
            dims = [len(c) for c in self.pathway_cols]
            self.net = _PhysGAMModule(dims, hidden=self.cfg.gam_hidden).to(self.device)

        Z = self._standardize(Xf)
        n = len(Z)
        if n == 0:
            return self

        Zt = torch.from_numpy(Z).to(self.device)
        yt = torch.from_numpy(yf).to(self.device)
        wt = torch.from_numpy(wf).to(self.device)

        epochs = int(self.cfg.gam_epochs_src if is_source else self.cfg.gam_epochs_refit)
        lr = float(self.cfg.gam_lr if is_source else self.cfg.gam_lr * 0.5)
        batch_size = min(512, max(64, n))
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=self.cfg.gam_weight_decay)

        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = Zt[idx]
                yb = yt[idx]
                wb = wt[idx]
                # Train each isolated pathway head directly against labels + joint sum
                p_logits = [
                    self.net.forward_pathway(p, xb[:, list(cols)]) for p, cols in enumerate(self.pathway_cols)
                ]
                loss_ind = sum(
                    torch.mean(F.binary_cross_entropy_with_logits(lp, yb, reduction="none") * wb)
                    for lp in p_logits
                ) / N_PATHWAYS
                sum_logit = sum(p_logits) / N_PATHWAYS
                loss_joint = torch.mean(F.binary_cross_entropy_with_logits(sum_logit, yb, reduction="none") * wb)
                loss = 0.55 * loss_ind + 0.45 * loss_joint

                if (not is_source) and self._src_anchor_params is not None and self.cfg.gam_ewc_lambda > 0.0:
                    ewc = sum(
                        torch.sum((param - anc) ** 2)
                        for param, anc in zip(self.net.parameters(), self._src_anchor_params)
                    )
                    loss = loss + float(self.cfg.gam_ewc_lambda) * ewc / max(self.param_count, 1) * 100.0

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.5)
                opt.step()

        self.net.eval()
        if is_source:
            self._src_anchor_params = [p.detach().clone() for p in self.net.parameters()]
        return self

    @torch.no_grad()
    def predict_shot(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(X)
        if n == 0:
            return (
                np.empty((0, N_PATHWAYS), dtype=np.float64),
                np.empty((0, self.ttt_state_dim), dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        Z = self._standardize(X)
        self.net.eval()
        Zt = torch.from_numpy(Z).to(self.device)
        outs = [
            self.net.forward_pathway(p, Zt[:, list(cols)]).detach().cpu().numpy()
            for p, cols in enumerate(self.pathway_cols)
        ]
        raw_logits = np.clip(np.stack(outs, axis=1).astype(np.float64), -12.0, 12.0)
        emb = _pathway_norm_embeddings(Z, raw_logits, self.pathway_cols)
        return raw_logits, emb, np.zeros(n, dtype=np.float64)

    def state_to_cpu_dict(self) -> Dict[str, Any]:
        return {
            "kind": "phys_gam",
            "mean": self.mean_.copy(),
            "scale": self.scale_.copy(),
            "net_state": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
            "anchor": (
                None if self._src_anchor_params is None else [t.detach().cpu() for t in self._src_anchor_params]
            ),
        }

    def load_cpu_dict(self, state: Dict[str, Any]) -> None:
        self.mean_ = np.asarray(state["mean"], dtype=np.float32)
        self.scale_ = np.asarray(state["scale"], dtype=np.float32)
        self.net.load_state_dict({k: v.to(self.device) for k, v in state["net_state"].items()})
        self.net.eval()
        anc = state.get("anchor")
        self._src_anchor_params = None if anc is None else [t.to(self.device) for t in anc]


class CausalPhysNetBackbone(_BasePathwayBackbone):
    """Arch-2: ~5.5k-param PyTorch CUDA 5-pathway isolated causal TCNs + 20-dim TTT-Linear state."""

    def __init__(self, pathway_idx: Dict[str, Tuple[int, ...]], cfg: FastSlowConfig) -> None:
        super().__init__(pathway_idx, cfg)
        self.device = _resolve_torch_device(cfg.device)
        dims = [len(c) for c in self.pathway_cols]
        torch.manual_seed(int(cfg.seed))
        self.net = _CausalPhysNetModule(
            dims, hidden=cfg.tcn_hidden, emb_dim=cfg.tcn_emb_dim
        ).to(self.device)
        self.mean_: np.ndarray = np.zeros(sum(dims), dtype=np.float32)
        self.scale_: np.ndarray = np.ones(sum(dims), dtype=np.float32)
        self._src_anchor_params: Optional[List[torch.Tensor]] = None

    @property
    def ttt_state_dim(self) -> int:
        return N_PATHWAYS * int(self.cfg.tcn_emb_dim)  # 20

    @property
    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=np.float32) - self.mean_) / self.scale_
        return np.clip(np.where(np.isfinite(Z), Z, 0.0), -10.0, 10.0)

    def fit_sequences(
        self,
        seqs: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, float]],
        *,
        is_source: bool = True,
        seed_offset: int = 0,
    ) -> "CausalPhysNetBackbone":
        torch.manual_seed(int(self.cfg.seed) + int(seed_offset))
        rng = np.random.default_rng(int(self.cfg.seed) + int(seed_offset))
        valid = [s for s in seqs if len(s[0]) >= 4 and float(np.sum(s[2])) > 0.0]
        if not valid:
            return self

        if is_source:
            X_cat = np.concatenate([s[0] for s in valid], axis=0)
            X_cat = np.where(np.isfinite(X_cat), X_cat, 0.0)
            self.mean_ = np.mean(X_cat, axis=0).astype(np.float32)
            self.scale_ = np.maximum(np.std(X_cat, axis=0), 0.15).astype(np.float32)
            dims = [len(c) for c in self.pathway_cols]
            self.net = _CausalPhysNetModule(
                dims, hidden=self.cfg.tcn_hidden, emb_dim=self.cfg.tcn_emb_dim
            ).to(self.device)

        # Pad sequences on the right to fixed T_max (masking padded steps with w=0)
        seq_len = int(self.cfg.tcn_seq_len)
        D = len(self.mean_)
        n_seq = len(valid)
        X_pad = np.zeros((n_seq, seq_len, D), dtype=np.float32)
        y_pad = np.zeros((n_seq, seq_len), dtype=np.float32)
        w_pad = np.zeros((n_seq, seq_len), dtype=np.float32)
        lengths = np.zeros(n_seq, dtype=np.int64)

        for i, (xs, ys, ws, scale_w) in enumerate(valid):
            L = min(len(xs), seq_len)
            Z = self._standardize(xs[-L:])
            X_pad[i, :L] = Z
            y_pad[i, :L] = ys[-L:]
            w_pad[i, :L] = ws[-L:] * float(scale_w)
            lengths[i] = L

        # Balance positive & negative total weights across sequence steps
        pos_m = (y_pad >= 0.5) & (w_pad > 0)
        neg_m = (y_pad < 0.5) & (w_pad > 0)
        mp = float(np.sum(w_pad[pos_m]))
        mn = float(np.sum(w_pad[neg_m]))
        if mp > 1e-8 and mn > 1e-8:
            tot = mp + mn
            w_pad[pos_m] *= (0.5 * tot) / mp
            w_pad[neg_m] *= (0.5 * tot) / mn
        w_pad /= max(float(np.mean(w_pad[w_pad > 0])) if np.any(w_pad > 0) else 1.0, 1e-6)

        epochs = int(self.cfg.tcn_epochs_src if is_source else self.cfg.tcn_epochs_refit)
        lr = float(self.cfg.tcn_lr if is_source else self.cfg.tcn_lr * 0.5)
        batch_size = min(64, max(8, n_seq))
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=self.cfg.tcn_weight_decay)

        self.net.train()
        for _ in range(epochs):
            perm = rng.permutation(n_seq)
            for start in range(0, n_seq, batch_size):
                b_idx = perm[start : start + batch_size]
                xb_np = X_pad[b_idx].copy()
                yb_np = y_pad[b_idx].copy()
                wb_np = w_pad[b_idx].copy()

                # Random left-crop context invariance (anti-PADFIX / length shortcut)
                if self.cfg.tcn_random_crop_prob > 0.0 and rng.random() < self.cfg.tcn_random_crop_prob:
                    for j, orig_i in enumerate(b_idx):
                        L = int(lengths[orig_i])
                        if L > 12:
                            crop = int(rng.integers(1, max(2, L // 3)))
                            new_L = L - crop
                            xb_np[j, :new_L] = xb_np[j, crop:L]
                            xb_np[j, new_L:] = 0.0
                            yb_np[j, :new_L] = yb_np[j, crop:L]
                            yb_np[j, new_L:] = 0.0
                            wb_np[j, :new_L] = wb_np[j, crop:L]
                            wb_np[j, new_L:] = 0.0

                xb = torch.from_numpy(xb_np).to(self.device)
                yb = torch.from_numpy(yb_np).to(self.device)
                wb = torch.from_numpy(wb_np).to(self.device)

                # HL-3 20% feature dropout for dead-sensor immunity
                if self.cfg.tcn_feat_dropout > 0.0:
                    fmask = (torch.rand((xb.shape[0], 1, xb.shape[2]), device=self.device) > self.cfg.tcn_feat_dropout).float()
                    xb = xb * fmask / max(1.0 - self.cfg.tcn_feat_dropout, 0.2)

                logits_p, _ = self.net(xb, self.pathway_cols)  # (B, T, 5)
                denom = torch.clamp(wb.sum(), min=1e-4)
                loss_ind = sum(
                    (F.binary_cross_entropy_with_logits(logits_p[:, :, p], yb, reduction="none") * wb).sum() / denom
                    for p in range(N_PATHWAYS)
                ) / N_PATHWAYS
                loss_joint = (
                    F.binary_cross_entropy_with_logits(logits_p.mean(dim=-1), yb, reduction="none") * wb
                ).sum() / denom
                loss = 0.55 * loss_ind + 0.45 * loss_joint

                if (not is_source) and self._src_anchor_params is not None and self.cfg.tcn_ewc_lambda > 0.0:
                    ewc = sum(
                        torch.sum((param - anc) ** 2)
                        for param, anc in zip(self.net.parameters(), self._src_anchor_params)
                    )
                    loss = loss + float(self.cfg.tcn_ewc_lambda) * ewc / max(self.param_count, 1) * 100.0

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.5)
                opt.step()

        self.net.eval()
        if is_source:
            self._src_anchor_params = [p.detach().clone() for p in self.net.parameters()]
        return self

    @torch.no_grad()
    def predict_shot(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(X)
        if n == 0:
            return (
                np.empty((0, N_PATHWAYS), dtype=np.float64),
                np.empty((0, self.ttt_state_dim), dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        Z = self._standardize(X)
        self.net.eval()
        xt = torch.from_numpy(Z[None, :, :]).to(self.device)  # (1, G, D)
        logits_t, embs_t = self.net(xt, self.pathway_cols)
        raw_logits = np.clip(logits_t[0].detach().cpu().numpy().astype(np.float64), -12.0, 12.0)
        embs = embs_t[0].detach().cpu().numpy().astype(np.float64)  # (G, 20)
        return raw_logits, embs, np.zeros(n, dtype=np.float64)

    @torch.no_grad()
    def predict_segments(
        self, X_all: np.ndarray, seg_slices: Optional[Sequence[Tuple[int, int]]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate each contiguous segment independently so TCN never bleeds across shots."""
        n = len(X_all)
        if n == 0:
            return np.empty((0, N_PATHWAYS), dtype=np.float64), np.empty(0, dtype=np.float64)
        if not seg_slices:
            r, _, g = self.predict_shot(X_all)
            return r, g

        self.net.eval()
        out_r = np.zeros((n, N_PATHWAYS), dtype=np.float64)
        # Batch segments of identical length together for fast GPU inference
        by_len: Dict[int, List[Tuple[int, int]]] = {}
        for lo, hi in seg_slices:
            L = hi - lo
            if L > 0:
                by_len.setdefault(L, []).append((lo, hi))
        for L, spans in by_len.items():
            batch = np.stack([self._standardize(X_all[lo:hi]) for lo, hi in spans], axis=0)
            xt = torch.from_numpy(batch).to(self.device)
            logits_t, _ = self.net(xt, self.pathway_cols)
            logits_np = np.clip(logits_t.detach().cpu().numpy().astype(np.float64), -12.0, 12.0)
            for idx, (lo, hi) in enumerate(spans):
                out_r[lo:hi] = logits_np[idx]
        return out_r, np.zeros(n, dtype=np.float64)

    def state_to_cpu_dict(self) -> Dict[str, Any]:
        return {
            "kind": "causal_phys_net",
            "mean": self.mean_.copy(),
            "scale": self.scale_.copy(),
            "net_state": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
            "anchor": (
                None if self._src_anchor_params is None else [t.detach().cpu() for t in self._src_anchor_params]
            ),
        }

    def load_cpu_dict(self, state: Dict[str, Any]) -> None:
        self.mean_ = np.asarray(state["mean"], dtype=np.float32)
        self.scale_ = np.asarray(state["scale"], dtype=np.float32)
        self.net.load_state_dict({k: v.to(self.device) for k, v in state["net_state"].items()})
        self.net.eval()
        anc = state.get("anchor")
        self._src_anchor_params = None if anc is None else [t.to(self.device) for t in anc]


def _fit_tree_binary(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    boosting_type: str,
    n_estimators: int,
    max_depth: int,
    num_leaves: int,
    learning_rate: float,
    min_child_samples: int,
    reg_lambda: float,
    reg_alpha: float = 0.75,
    colsample_bytree: float = 0.78,
    subsample: float = 0.82,
    seed: int,
    n_jobs: int,
) -> Any:
    y_bin = (np.asarray(y) >= 0.5).astype(np.int32)
    if len(np.unique(y_bin)) < 2:
        return None
    Xf = np.where(np.isfinite(X), np.asarray(X, dtype=np.float32), 0.0)
    wf = np.clip(np.asarray(w, dtype=np.float64), 1e-6, 1e6)

    if HAS_LGBM:
        params: Dict[str, Any] = {
            "boosting_type": boosting_type,
            "n_estimators": int(n_estimators),
            "max_depth": int(max_depth),
            "num_leaves": int(num_leaves),
            "learning_rate": float(learning_rate),
            "min_child_samples": max(5, min(int(min_child_samples), max(5, len(y_bin) // 8))),
            "subsample": float(np.clip(subsample, 0.5, 1.0)),
            "subsample_freq": 1 if boosting_type == "gbdt" else 0,
            "colsample_bytree": float(np.clip(colsample_bytree, 0.4, 1.0)),
            "reg_alpha": float(reg_alpha),
            "reg_lambda": float(reg_lambda),
            "random_state": int(seed),
            "n_jobs": int(n_jobs),
            "verbosity": -1,
            "force_col_wise": True,
        }
        if boosting_type == "dart":
            params["drop_rate"] = 0.10
            params["max_drop"] = 20
            params["xgboost_dart_mode"] = True
        model = lgb.LGBMClassifier(**params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with threadpool_limits(limits=max(1, int(n_jobs))):
                model.fit(Xf, y_bin, sample_weight=wf)
        return model

    # Fallback if LightGBM unavailable
    clf = HistGradientBoostingClassifier(
        max_iter=int(n_estimators),
        max_depth=int(max_depth),
        max_leaf_nodes=int(num_leaves),
        learning_rate=float(learning_rate),
        l2_regularization=float(reg_lambda),
        random_state=int(seed),
    )
    clf.fit(Xf, y_bin, sample_weight=wf)
    return clf


def _predict_tree_logits(model: Any, X: np.ndarray) -> np.ndarray:
    n = len(X)
    if model is None or n == 0:
        return np.zeros(n, dtype=np.float64)
    Xf = np.where(np.isfinite(X), np.asarray(X, dtype=np.float32), 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if HAS_LGBM and isinstance(model, lgb.LGBMClassifier):
            raw = np.asarray(model.predict(Xf, raw_score=True), dtype=np.float64)
            return np.clip(raw, -12.0, 12.0)
        proba = model.predict_proba(Xf)[:, 1]
        return np.clip(_logit_clip(proba), -12.0, 12.0)


def _predict_tree_pathway_shap(
    model: Any,
    X: np.ndarray,
    pathway_cols: Sequence[Tuple[int, ...]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact LightGBM TreeSHAP decomposition summed over the 5 pathway slices.

    Returns (pathway_shap (G, 5), bias_shap (G,)) such that
    `bias_shap + pathway_shap.sum(axis=1) == _predict_tree_logits(model, X)` to <1e-6!
    """
    n = len(X)
    if model is None or n == 0:
        return np.zeros((n, N_PATHWAYS), dtype=np.float64), np.zeros(n, dtype=np.float64)
    Xf = np.where(np.isfinite(X), np.asarray(X, dtype=np.float32), 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if HAS_LGBM and isinstance(model, lgb.LGBMClassifier):
            contrib = np.asarray(model.predict(Xf, pred_contrib=True), dtype=np.float64)
            # contrib has shape (G, D + 1); last column is expected value bias
            feat_shap = contrib[:, :-1]
            bias_shap = contrib[:, -1].copy()
            p_shap = np.empty((n, N_PATHWAYS), dtype=np.float64)
            for p, cols in enumerate(pathway_cols):
                p_shap[:, p] = np.sum(feat_shap[:, list(cols)], axis=1)
            raw_sum = bias_shap + np.sum(p_shap, axis=1)
            clipped = np.clip(raw_sum, -12.0, 12.0)
            # Match exact clipping at +-12.0 if any extreme saturated step occurs
            over = np.abs(raw_sum - clipped) > 1e-9
            if np.any(over):
                scale = np.where(np.abs(raw_sum[over]) > 1e-9, clipped[over] / raw_sum[over], 1.0)
                p_shap[over] *= scale[:, None]
                bias_shap[over] *= scale
            return p_shap, bias_shap
    # Fallback for non-LGBM trees: distribute evenly across 5 pathways
    g = _predict_tree_logits(model, Xf)
    return np.repeat((g / N_PATHWAYS)[:, None], N_PATHWAYS, axis=1), np.zeros(n, dtype=np.float64)


class PhysEBMBackbone(_BasePathwayBackbone):
    """Arch-3: 5 pathway LightGBM encoders + 3-horizon multi-head global interaction with exact TreeSHAP."""

    def __init__(self, pathway_idx: Dict[str, Tuple[int, ...]], cfg: FastSlowConfig) -> None:
        super().__init__(pathway_idx, cfg)
        d_total = sum(len(c) for c in self.pathway_cols)
        self.pathway_models: List[Any] = [None] * N_PATHWAYS
        self.head_fls: Any = None
        self.head_imm: Any = None
        self.head_pre: Any = None
        self.global_model: Any = None  # Alias to head_fls for backward compatibility
        self.mean_: np.ndarray = np.zeros(d_total, dtype=np.float32)
        self.scale_: np.ndarray = np.ones(d_total, dtype=np.float32)

    def _active_global_heads(self) -> List[Tuple[Any, float]]:
        raw = [
            (self.head_fls, float(self.cfg.ebm_head_fls_weight)),
            (self.head_imm, float(self.cfg.ebm_head_imm_weight)),
            (self.head_pre, float(self.cfg.ebm_head_pre_weight)),
        ]
        active = [(m, wt) for m, wt in raw if m is not None and wt > 0.0]
        if not active:
            return []
        tot = sum(wt for _, wt in active)
        return [(m, wt / tot) for m, wt in active]

    @property
    def param_count(self) -> int:
        cnt = 0
        for m in self.pathway_models:
            if m is not None and hasattr(m, "n_estimators"):
                cnt += int(m.n_estimators) * int(self.cfg.ebm_num_leaves)
        for m, _ in self._active_global_heads():
            if hasattr(m, "n_estimators"):
                cnt += int(m.n_estimators) * int(self.cfg.ebm_global_num_leaves)
        return cnt

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        *,
        is_source: bool = True,
        seed_offset: int = 0,
        lead_ms: Optional[np.ndarray] = None,
        fls_ms: Optional[np.ndarray] = None,
        n_target_shots: int = 0,
    ) -> "PhysEBMBackbone":
        Xf = np.where(np.isfinite(X), np.asarray(X, dtype=np.float32), 0.0)
        yf = np.asarray(y, dtype=np.float32)
        wf = np.asarray(w, dtype=np.float64)
        if is_source and len(Xf) > 0:
            self.mean_ = np.mean(Xf, axis=0).astype(np.float32)
            self.scale_ = np.maximum(np.std(Xf, axis=0), 0.15).astype(np.float32)

        boosting = self.cfg.ebm_src_boosting if is_source else self.cfg.ebm_refit_boosting
        # Gentle late-stream capacity scaling when n_target >= 250 (strong E4/E5 adaptation!)
        late_frac = 0.0 if is_source else float(np.clip((n_target_shots - 100.0) / 150.0, 0.0, 1.0))
        if is_source:
            n_est_p = int(self.cfg.ebm_n_estimators_src)
            n_est_g = int(self.cfg.ebm_global_n_estimators)
        else:
            n_est_p = int(
                round(
                    self.cfg.ebm_n_estimators_refit
                    + late_frac * (self.cfg.ebm_n_estimators_refit_late - self.cfg.ebm_n_estimators_refit)
                )
            )
            n_est_g = int(
                round(
                    self.cfg.ebm_global_n_estimators
                    + late_frac * (self.cfg.ebm_global_n_estimators_late - self.cfg.ebm_global_n_estimators)
                )
            )

        # Build FLS-focused subset mask for pathways & head_fls when lead_ms/fls_ms are provided
        has_horizons = (
            lead_ms is not None
            and fls_ms is not None
            and len(lead_ms) == len(yf)
            and len(fls_ms) == len(yf)
        )
        pos_mask = yf >= 0.5
        neg_mask = ~pos_mask

        if has_horizons:
            lm = np.asarray(lead_ms, dtype=np.float64)
            fm = np.asarray(fls_ms, dtype=np.float64)
            fls_pos = pos_mask & (lm >= 0.0) & (lm <= np.maximum(fm, 45.0))
            if int(np.sum(fls_pos)) < 8:
                fls_pos = pos_mask
            fls_keep = neg_mask | fls_pos
            X_fls = Xf[fls_keep]
            y_fls = yf[fls_keep]
            w_fls = _balance_binary_weights(y_fls, wf[fls_keep])
        else:
            X_fls, y_fls, w_fls = Xf, yf, _balance_binary_weights(yf, wf)

        self.pathway_models = []
        for p, cols in enumerate(self.pathway_cols):
            m_p = _fit_tree_binary(
                X_fls[:, list(cols)],
                y_fls,
                w_fls,
                boosting_type=boosting,
                n_estimators=n_est_p,
                max_depth=self.cfg.ebm_max_depth,
                num_leaves=self.cfg.ebm_num_leaves,
                learning_rate=self.cfg.ebm_learning_rate,
                min_child_samples=self.cfg.ebm_min_child_samples,
                reg_lambda=self.cfg.ebm_reg_lambda,
                reg_alpha=self.cfg.ebm_reg_alpha,
                colsample_bytree=min(0.85, max(self.cfg.ebm_colsample_bytree, 0.75)),
                subsample=self.cfg.ebm_subsample,
                seed=int(self.cfg.seed) + 17 * p + int(seed_offset),
                n_jobs=self.cfg.n_jobs,
            )
            self.pathway_models.append(m_p)

        if not self.cfg.use_global_interaction:
            self.head_fls = None
            self.head_imm = None
            self.head_pre = None
            self.global_model = None
            return self

        # Head 1: FLS horizon (>deadline, fls_onset_ms] (dart on source / gbdt on refit)
        self.head_fls = _fit_tree_binary(
            X_fls,
            y_fls,
            w_fls,
            boosting_type=boosting,
            n_estimators=n_est_g,
            max_depth=self.cfg.ebm_global_max_depth,
            num_leaves=self.cfg.ebm_global_num_leaves,
            learning_rate=self.cfg.ebm_learning_rate,
            min_child_samples=self.cfg.ebm_min_child_samples,
            reg_lambda=self.cfg.ebm_reg_lambda * 1.1,
            reg_alpha=self.cfg.ebm_reg_alpha,
            colsample_bytree=self.cfg.ebm_colsample_bytree,
            subsample=self.cfg.ebm_subsample,
            seed=int(self.cfg.seed) + 99 + int(seed_offset),
            n_jobs=self.cfg.n_jobs,
        )
        self.global_model = self.head_fls

        if has_horizons:
            lm = np.asarray(lead_ms, dtype=np.float64)
            eff_imm_h = max(float(self.cfg.deadline_ms) + 50.0, float(self.cfg.ebm_imm_horizon_ms))
            # Head 2: Immediate horizon (>deadline, imm_h] ms with exponential lead weighting
            imm_pos = pos_mask & (lm >= 0.0) & (lm <= eff_imm_h)
            if int(np.sum(imm_pos)) < 8:
                imm_pos = pos_mask & (lm >= 0.0) & (lm <= max(eff_imm_h + 45.0, 125.0))
            if int(np.sum(imm_pos)) >= 6 and int(np.sum(neg_mask)) >= 6:
                imm_keep = neg_mask | imm_pos
                w_imm_raw = wf[imm_keep].copy()
                imm_is_pos = yf[imm_keep] >= 0.5
                tau_imm = max(10.0, float(self.cfg.ebm_imm_tau_ms))
                lead_sub = np.maximum(lm[imm_keep][imm_is_pos] - float(self.cfg.deadline_ms), 0.0)
                w_imm_raw[imm_is_pos] *= np.exp(-lead_sub / tau_imm)
                w_imm = _balance_binary_weights(yf[imm_keep], w_imm_raw)
                self.head_imm = _fit_tree_binary(
                    Xf[imm_keep],
                    yf[imm_keep],
                    w_imm,
                    boosting_type="gbdt" if not is_source else boosting,
                    n_estimators=n_est_g,
                    max_depth=self.cfg.ebm_global_max_depth,
                    num_leaves=self.cfg.ebm_global_num_leaves,
                    learning_rate=self.cfg.ebm_learning_rate,
                    min_child_samples=self.cfg.ebm_min_child_samples,
                    reg_lambda=self.cfg.ebm_reg_lambda,
                    reg_alpha=self.cfg.ebm_reg_alpha,
                    colsample_bytree=self.cfg.ebm_colsample_bytree,
                    subsample=self.cfg.ebm_subsample,
                    seed=int(self.cfg.seed) + 199 + int(seed_offset),
                    n_jobs=self.cfg.n_jobs,
                )
            else:
                self.head_imm = None

            # Head 3: Broad precursor horizon (>deadline, pre_h] ms (slow radiative / MHD cascades)
            pre_pos = pos_mask & (lm >= 0.0) & (lm <= float(self.cfg.ebm_pre_horizon_ms))
            if int(np.sum(pre_pos)) < 8:
                pre_pos = pos_mask
            if int(np.sum(pre_pos)) >= 6 and int(np.sum(neg_mask)) >= 6:
                pre_keep = neg_mask | pre_pos
                w_pre = _balance_binary_weights(yf[pre_keep], wf[pre_keep])
                self.head_pre = _fit_tree_binary(
                    Xf[pre_keep],
                    yf[pre_keep],
                    w_pre,
                    boosting_type="gbdt" if not is_source else boosting,
                    n_estimators=n_est_g,
                    max_depth=self.cfg.ebm_global_max_depth,
                    num_leaves=self.cfg.ebm_global_num_leaves,
                    learning_rate=self.cfg.ebm_learning_rate,
                    min_child_samples=self.cfg.ebm_min_child_samples,
                    reg_lambda=max(5.0, float(self.cfg.ebm_reg_lambda)),
                    reg_alpha=self.cfg.ebm_reg_alpha,
                    colsample_bytree=self.cfg.ebm_colsample_bytree,
                    subsample=self.cfg.ebm_subsample,
                    seed=int(self.cfg.seed) + 299 + int(seed_offset),
                    n_jobs=self.cfg.n_jobs,
                )
            else:
                self.head_pre = None
        else:
            self.head_imm = None
            self.head_pre = None
        return self

    def predict_global_logit(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        heads = self._active_global_heads()
        if not self.cfg.use_global_interaction or not heads or n == 0:
            return np.zeros(n, dtype=np.float64)
        Xf = np.where(np.isfinite(X), np.asarray(X, dtype=np.float32), 0.0)
        g_tot = np.zeros(n, dtype=np.float64)
        for m_h, wt in heads:
            g_tot += wt * _predict_tree_logits(m_h, Xf)
        return g_tot

    def predict_global_pathway_shap(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Exact linear TreeSHAP across all active multi-horizon global heads summed into P1..P5."""
        n = len(X)
        heads = self._active_global_heads()
        if not self.cfg.use_global_interaction or not heads or n == 0:
            return np.zeros((n, N_PATHWAYS), dtype=np.float64), np.zeros(n, dtype=np.float64)
        p_tot = np.zeros((n, N_PATHWAYS), dtype=np.float64)
        b_tot = np.zeros(n, dtype=np.float64)
        for m_h, wt in heads:
            p_h, b_h = _predict_tree_pathway_shap(m_h, X, self.pathway_cols)
            p_tot += wt * p_h
            b_tot += wt * b_h
        return p_tot, b_tot

    def predict_shot(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(X)
        if n == 0:
            return (
                np.empty((0, N_PATHWAYS), dtype=np.float64),
                np.empty((0, self.ttt_state_dim), dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        Xf = np.where(np.isfinite(X), np.asarray(X, dtype=np.float32), 0.0)
        raw_logits = np.empty((n, N_PATHWAYS), dtype=np.float64)
        for p, cols in enumerate(self.pathway_cols):
            raw_logits[:, p] = _predict_tree_logits(self.pathway_models[p], Xf[:, list(cols)])
        g_logit = self.predict_global_logit(Xf)
        Z = (Xf - self.mean_) / np.maximum(self.scale_, 0.15)
        emb = _pathway_norm_embeddings(Z, raw_logits, self.pathway_cols)
        return raw_logits, emb, g_logit

    def state_to_cpu_dict(self) -> Dict[str, Any]:
        return {
            "kind": "phys_ebm",
            "mean": self.mean_.copy(),
            "scale": self.scale_.copy(),
            "pathway_models": copy.deepcopy(self.pathway_models),
            "head_fls": copy.deepcopy(self.head_fls),
            "head_imm": copy.deepcopy(self.head_imm),
            "head_pre": copy.deepcopy(self.head_pre),
            "global_model": copy.deepcopy(self.head_fls),
        }

    def load_cpu_dict(self, state: Dict[str, Any]) -> None:
        self.mean_ = np.asarray(state["mean"], dtype=np.float32)
        self.scale_ = np.asarray(state["scale"], dtype=np.float32)
        self.pathway_models = copy.deepcopy(state["pathway_models"])
        self.head_fls = copy.deepcopy(state.get("head_fls", state.get("global_model")))
        self.head_imm = copy.deepcopy(state.get("head_imm"))
        self.head_pre = copy.deepcopy(state.get("head_pre"))
        self.global_model = self.head_fls


# ---------------------------------------------------------------------------
# 8. Unbiased 2-Fold OOF Scorer (for Threshold Recalibration)
# ---------------------------------------------------------------------------


class OOFScorer:
    """Strictly Out-Of-Fold scorer for unbiased threshold recalibration.

    For any `shot_id` that was inside the latest consolidated refit training set, scores that
    shot using the exact 2-fold model that NEVER saw `shot_id`. Supports both:
      - `oof_scorer(shot_data, shot_id)` -> `(G,)` float64
      - `oof_scorer(X_all, shot_ids=..., seg_slices=...)` -> `(N,)` float64
    """

    def __init__(self, model: "FastSlowModel") -> None:
        self._model = model

    def _score_with_backbone(
        self,
        backbone: _BasePathwayBackbone,
        X: np.ndarray,
        seg_slices: Optional[Sequence[Tuple[int, int]]],
        bias: float,
        w: np.ndarray,
        w_global: float,
    ) -> np.ndarray:
        raw_p, g_logit = backbone.predict_segments(X, seg_slices=seg_slices)
        r_pos = np.maximum(raw_p, 0.0)
        total = np.full(len(X), float(bias), dtype=np.float64) + raw_p @ w[:N_PATHWAYS]
        w_pair = w[N_PATHWAYS : N_PATHWAYS + N_PAIRWISE]
        for k, (p, q) in enumerate(PAIRWISE_INDEX_PAIRS):
            total += w_pair[k] * (r_pos[:, p] * r_pos[:, q])
        if w_global != 0.0:
            total += float(w_global) * g_logit
        if self._model.cfg.use_fast_intra and self._model._fast_peak_offset_ema != 0.0:
            total = total + float(self._model._fast_peak_offset_ema)
        return total

    def __call__(
        self,
        first_arg: Any,
        shot_ids: Optional[Any] = None,
        *,
        seg_slices: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> np.ndarray:
        m = self._model
        # Mode A: oof_scorer(shot_data, shot_id)
        if not isinstance(first_arg, np.ndarray):
            X, _, _ = _extract_shot_fields(first_arg)
            sid = -1 if shot_ids is None else int(shot_ids)
            return self._score_single_shot_oof(X, sid)

        # Mode B: vectorized oof_scorer(X_all, shot_ids=..., seg_slices=...)
        X_all = np.asarray(first_arg, dtype=np.float32)
        n = len(X_all)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        if shot_ids is None:
            sids_arr = np.full(n, -1, dtype=np.int64)
        elif np.ndim(shot_ids) == 0:
            sids_arr = np.full(n, int(shot_ids), dtype=np.int64)
        else:
            sids_arr = np.asarray(shot_ids, dtype=np.int64)

        n_folds = len(m._oof_models)
        has_oof = (n_folds >= 2) and all(fm is not None for fm in m._oof_models) and bool(m._oof_fold_map)
        if not has_oof:
            return self._score_with_backbone(
                m._active_backbone(),
                X_all,
                seg_slices=seg_slices,
                bias=m.combiner.bias,
                w=m.combiner.w,
                w_global=m.w_global,
            )

        # Partition rows/segments by K-Fold OOF assignment:
        #   fold_map[sid] == k -> _oof_models[k] was trained strictly on target shots with fold != k
        #                         (NEVER saw `sid`!) -> score `sid` with `_oof_models[k]`!
        #   sid not in fold_map -> genuinely unseen since last refit -> score with full target_backbone!
        out = np.empty(n, dtype=np.float64)
        spans = list(seg_slices) if seg_slices else [(0, n)]
        unseen_bucket = n_folds
        bucket_spans: Dict[int, List[Tuple[int, int]]] = {k: [] for k in range(n_folds + 1)}
        for lo, hi in spans:
            if hi <= lo:
                continue
            sid0 = int(sids_arr[lo])
            if sid0 in m._oof_fold_map:
                eval_model_id = int(m._oof_fold_map[sid0])
                if not (0 <= eval_model_id < n_folds):
                    eval_model_id = unseen_bucket
            else:
                eval_model_id = unseen_bucket
            bucket_spans[eval_model_id].append((lo, hi))

        for bucket_id, b_spans in bucket_spans.items():
            if not b_spans:
                continue
            sub_X_parts = [X_all[lo:hi] for lo, hi in b_spans]
            sub_X = np.concatenate(sub_X_parts, axis=0)
            sub_slices: List[Tuple[int, int]] = []
            off = 0
            for lo, hi in b_spans:
                L = hi - lo
                sub_slices.append((off, off + L))
                off += L

            if bucket_id < n_folds:
                oof_tgt_backbone = m._oof_models[bucket_id]
                assert oof_tgt_backbone is not None
                sc_sub = self._score_blended_oof(oof_tgt_backbone, sub_X, sub_slices)
            else:
                sc_sub = self._score_blended_oof(m.target_backbone, sub_X, sub_slices)

            pos = 0
            for lo, hi in b_spans:
                L = hi - lo
                out[lo:hi] = sc_sub[pos : pos + L]
                pos += L
        return out

    def _score_blended_oof(
        self,
        tgt_backbone: Optional[_BasePathwayBackbone],
        X: np.ndarray,
        seg_slices: Optional[Sequence[Tuple[int, int]]],
    ) -> np.ndarray:
        m = self._model
        raw_src, g_src = m.source_backbone.predict_segments(X, seg_slices=seg_slices)
        if tgt_backbone is None or m.target_mix <= 0.0:
            raw_p = raw_src
            g_tot = g_src
        else:
            raw_tgt, g_tgt = tgt_backbone.predict_segments(X, seg_slices=seg_slices)
            mix = float(m.target_mix)
            raw_p = (1.0 - mix) * raw_src + mix * raw_tgt
            g_tot = (1.0 - mix) * g_src + mix * g_tgt

        r_pos = np.maximum(raw_p, 0.0)
        total = np.full(len(X), float(m.combiner.bias), dtype=np.float64) + raw_p @ m.combiner.w[:N_PATHWAYS]
        w_pair = m.combiner.w[N_PATHWAYS : N_PATHWAYS + N_PAIRWISE]
        for k, (p, q) in enumerate(PAIRWISE_INDEX_PAIRS):
            total += w_pair[k] * (r_pos[:, p] * r_pos[:, q])
        if m.w_global != 0.0:
            total += float(m.w_global) * g_tot
        # Align OOF slow scale strictly to live Fast+Slow normal-peak scale (causal safe-shot EMA)
        if m.cfg.use_fast_intra and m._fast_peak_offset_ema != 0.0:
            total = total + float(m._fast_peak_offset_ema)
        return total

    def _score_single_shot_oof(self, X: np.ndarray, shot_id: int) -> np.ndarray:
        m = self._model
        n_folds = len(m._oof_models)
        if (
            shot_id in m._oof_fold_map
            and n_folds >= 2
            and all(fm is not None for fm in m._oof_models)
        ):
            eval_fold = int(m._oof_fold_map[shot_id])
            if 0 <= eval_fold < n_folds:
                return self._score_blended_oof(m._oof_models[eval_fold], X, seg_slices=[(0, len(X))])
        return self._score_blended_oof(m.target_backbone, X, seg_slices=[(0, len(X))])


# ---------------------------------------------------------------------------
# 9. Unified FastSlowModel (Arch-1 / Arch-2 / Arch-3)
# ---------------------------------------------------------------------------


class FastSlowModel:
    """Unified Glass-Box Fast-Slow Decoupled Disruption Predictor (Arch-1 / Arch-2 / Arch-3)."""

    def __init__(
        self,
        arch_name: str = "phys_ebm",
        *,
        config: Optional[FastSlowConfig] = None,
        pathway_slices: Optional[Mapping[str, slice | Sequence[int]]] = None,
        device_spec: Optional[Any] = None,
        use_fast_intra: Optional[bool] = None,
        use_slow_inter: Optional[bool] = None,
    ) -> None:
        canon = canonical_arch_name(arch_name)
        cfg = copy.deepcopy(config) if config is not None else FastSlowConfig(arch_name=canon)
        cfg.arch_name = canon
        if device_spec is not None and hasattr(device_spec, "timely_deadline_ms"):
            d_ms = float(device_spec.timely_deadline_ms)
            cfg.deadline_ms = d_ms
            cfg.east_fls_min_ms = max(5.0, d_ms + 5.0)
        if use_fast_intra is not None:
            cfg.use_fast_intra = bool(use_fast_intra)
        if use_slow_inter is not None:
            cfg.use_slow_inter = bool(use_slow_inter)
        self.cfg = cfg
        self.arch_name = canon
        self.device_spec = device_spec
        self.pathway_idx = _resolve_pathway_slices(pathway_slices)

        self.source_backbone: _BasePathwayBackbone = self._make_backbone()
        self.target_backbone: Optional[_BasePathwayBackbone] = None
        self._oof_models: List[Optional[_BasePathwayBackbone]] = []
        self._oof_fold_map: Dict[int, int] = {}

        self.fast_module = FastIntraShotModule(self.source_backbone.ttt_state_dim, self.cfg)
        self.combiner = SlowRLSCombiner(self.cfg)
        self.memory = CLSDualMemory(self.cfg)
        self.source_rce: Optional[NormalStatePCARCE] = None
        self.causal_east_rce: Optional[OnlineCausalNormalRCE] = None

        self.w_global: float = 0.0
        self.prior_w_global: float = 0.0
        self.target_mix: float = 0.0
        self.version: int = 0
        self._shots_since_refit: int = 0
        self._auto_rank: int = 0
        self._fast_peak_offset_ema: float = 0.0  # Causal safe-shot EMA of (live peak - slow peak)
        self._fast_offset_n: int = 0
        self.last_refit_telemetry: Dict[str, Any] = {}

    def set_target_spec(self, device_spec: Any) -> None:
        """Bind a target TokamakSpec dynamically (e.g. EAST -> J-TEXT or unseen 3rd tokamak)."""
        self.device_spec = device_spec
        if device_spec is not None and hasattr(device_spec, "timely_deadline_ms"):
            d_ms = float(device_spec.timely_deadline_ms)
            self.cfg.deadline_ms = d_ms
            self.cfg.east_fls_min_ms = max(5.0, d_ms + 5.0)

        # Source calibration statistics for Shot-0 thresholding
        self.source_normal_peaks_: np.ndarray = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        self.source_normal_mean_: float = 0.5
        self.source_normal_std_: float = 0.25
        self.source_fls_onsets_: Dict[int, float] = {}
        self._source_fitted: bool = False

    def _make_backbone(self) -> _BasePathwayBackbone:
        if self.arch_name == "phys_gam":
            return PhysGAMBackbone(self.pathway_idx, self.cfg)
        if self.arch_name == "causal_phys_net":
            return CausalPhysNetBackbone(self.pathway_idx, self.cfg)
        return PhysEBMBackbone(self.pathway_idx, self.cfg)

    def _active_backbone(self) -> _BasePathwayBackbone:
        return self.target_backbone if self.target_backbone is not None else self.source_backbone

    @property
    def use_fast_intra(self) -> bool:
        return bool(self.cfg.use_fast_intra)

    @use_fast_intra.setter
    def use_fast_intra(self, val: bool) -> None:
        self.cfg.use_fast_intra = bool(val)

    @property
    def use_slow_inter(self) -> bool:
        return bool(self.cfg.use_slow_inter)

    @use_slow_inter.setter
    def use_slow_inter(self, val: bool) -> None:
        self.cfg.use_slow_inter = bool(val)

    @property
    def param_count(self) -> int:
        return self.source_backbone.param_count + N_COMBINER_WEIGHTS + 1

    # ------------------------------------------------------------------
    # Offline J-TEXT Source Pretraining (with Shen 2026 Multi-Horizon FLS)
    # ------------------------------------------------------------------

    def fit_source(
        self,
        jtext_shots: Sequence[Tuple[Any, Any]],
        *,
        val_shots: Optional[Sequence[Tuple[Any, Any]]] = None,
        source_spec: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Pretrain source-device slow foundation using Shen 2026 Multi-Horizon FLS (device-agnostic)."""
        src_dead_ms = (
            float(source_spec.timely_deadline_ms)
            if (source_spec is not None and hasattr(source_spec, "timely_deadline_ms"))
            else float(self.cfg.deadline_ms)
        )
        onsets, rce_model = compute_fls_onsets(
            jtext_shots,
            deadline_ms=src_dead_ms,
            min_lead_ms=self.cfg.jtext_fls_min_ms,
            max_lead_ms=self.cfg.jtext_fls_max_ms,
            fallback_lead_ms=self.cfg.jtext_fls_fallback_ms,
            normal_rampdown_excl_ms=self.cfg.jtext_normal_rampdown_excl_ms,
            n_components=self.cfg.fls_pca_components,
            rce_quantile=self.cfg.fls_rce_quantile,
        )
        self.source_rce = rce_model
        self.source_fls_onsets_ = onsets
        self.causal_east_rce = OnlineCausalNormalRCE(
            source_rce=rce_model,
            n_components=self.cfg.fls_pca_components,
            quantile=self.cfg.fls_rce_quantile,
        )

        # Mine witness records for all J-TEXT training shots
        # Exclude planned normal ramp-down tail (last ~120 ms) ONLY on J-TEXT normal shots!
        records: List[ShotWitnessRecord] = []
        for idx, (sd, out) in enumerate(jtext_shots):
            X, times, ip_band = _extract_shot_fields(sd)
            is_d, down_time, sid = _extract_outcome_fields(out)
            if not is_d:
                X, times = _trim_jtext_normal_rampdown(X, times, self.cfg.jtext_normal_rampdown_excl_ms)
            key = idx if sid is None else int(sid)
            onset_ms = float(onsets.get(key, self.cfg.jtext_fls_fallback_ms))
            rec = mine_shot_witnesses(
                X,
                times,
                is_disrupt=is_d,
                down_time=down_time,
                fls_onset_ms=onset_ms,
                scores=None,
                outcome_kind="Near" if is_d else "TN",
                alarm_idx=None,
                shot_id=key,
                rank=idx,
                ip_band=ip_band,
                era="JTEXT",
                cfg=self.cfg,
            )
            if rec is not None:
                records.append(rec)

        if not records:
            raise ValueError("No valid J-TEXT shots provided to fit_source")

        self.memory.set_source_bank(records)

        X_all = np.concatenate([r.X_w for r in records], axis=0)
        y_all = np.concatenate([r.y_w for r in records], axis=0)
        w_raw = np.concatenate([r.w_w.astype(np.float64) for r in records], axis=0)
        lead_all = np.concatenate(
            [
                r.lead_w.astype(np.float32)
                if r.lead_w is not None
                else np.where(r.y_w >= 0.5, float(r.fls_onset_ms or 125.0), -1.0).astype(np.float32)
                for r in records
            ],
            axis=0,
        )
        fls_all = np.concatenate(
            [
                r.fls_w.astype(np.float32)
                if r.fls_w is not None
                else np.where(r.y_w >= 0.5, float(r.fls_onset_ms or 125.0), -1.0).astype(np.float32)
                for r in records
            ],
            axis=0,
        )
        w_all = _balance_binary_weights(y_all, w_raw)
        seq_list: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
        for r in records:
            wins = r.seq_windows if r.seq_windows else (
                [(r.X_seq, r.y_seq, r.w_seq)]
                if (r.X_seq is not None and r.y_seq is not None and r.w_seq is not None)
                else []
            )
            if wins:
                per_w = 1.0 / len(wins)
                for xs, ys, ws in wins:
                    seq_list.append((xs, ys, ws, per_w))

        # Fast 2-pass hard-negative refresh on J-TEXT safe candidate excursion bank (tabular archs)
        is_tcn = self.arch_name == "causal_phys_net"
        if (not is_tcn) and self.cfg.use_two_pass_hard_neg:
            safe_cands = [(r, 1.0) for r in records if (not r.is_disrupt) and r.X_cand is not None and len(r.X_cand) > 0]
            if safe_cands and len(X_all) >= 40:
                scout = _fit_tree_binary(
                    X_all,
                    y_all,
                    w_all,
                    boosting_type="gbdt",
                    n_estimators=50,
                    max_depth=4,
                    num_leaves=11,
                    learning_rate=0.08,
                    min_child_samples=20,
                    reg_lambda=4.0,
                    seed=int(self.cfg.seed) + 777,
                    n_jobs=self.cfg.n_jobs,
                )
                if scout is not None:
                    X_hn, y_hn, w_hn, l_hn, f_hn, _ = self._mine_two_pass_hard_negs(
                        safe_cands, lambda Xc: _predict_tree_logits(scout, Xc)
                    )
                    if len(X_hn) > 0:
                        X_all = np.concatenate([X_all, X_hn], axis=0)
                        y_all = np.concatenate([y_all, y_hn], axis=0)
                        w_all = _balance_binary_weights(y_all, np.concatenate([w_all, w_hn], axis=0))
                        lead_all = np.concatenate([lead_all, l_hn], axis=0)
                        fls_all = np.concatenate([fls_all, f_hn], axis=0)

        # Fit primary source backbone
        self._fit_backbone(
            self.source_backbone,
            X_all,
            y_all,
            w_all,
            seq_list,
            is_source=True,
            seed_offset=0,
            lead_ms=lead_all,
            fls_ms=fls_all,
            n_target_shots=0,
        )

        # Shot-grouped 2-Fold OOF on J-TEXT to jointly calibrate [bias, w(16), w_global]!
        # For CausalPhysNet (TCN), score strictly on contiguous sequences (never discontinuous X_w!).
        if is_tcn:
            oof_r_parts: List[np.ndarray] = []
            oof_g_parts: List[np.ndarray] = []
            oof_y_parts: List[np.ndarray] = []
            oof_w_parts: List[np.ndarray] = []
            for fold in (0, 1):
                tr_recs = [r for i, r in enumerate(records) if i % 2 == fold]
                va_recs = [r for i, r in enumerate(records) if i % 2 != fold]
                if not tr_recs or not va_recs:
                    continue
                seq_tr: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
                for r in tr_recs:
                    wins = r.seq_windows if r.seq_windows else (
                        [(r.X_seq, r.y_seq, r.w_seq)]
                        if (r.X_seq is not None and r.y_seq is not None and r.w_seq is not None)
                        else []
                    )
                    if wins:
                        per_w = 1.0 / len(wins)
                        for xs, ys, ws in wins:
                            seq_tr.append((xs, ys, ws, per_w))
                fb = self._make_backbone()
                self._fit_backbone(fb, X_all[:1], y_all[:1], w_all[:1], seq_tr, is_source=True, seed_offset=100 + fold)
                for r in va_recs:
                    wins = r.seq_windows if r.seq_windows else (
                        [(r.X_seq, r.y_seq, r.w_seq)]
                        if (r.X_seq is not None and r.y_seq is not None and r.w_seq is not None)
                        else []
                    )
                    for xs, ys, ws in wins:
                        if len(xs) < 4:
                            continue
                        m_pos = ws > 0.0
                        if not np.any(m_pos):
                            continue
                        rp, _, gp = fb.predict_shot(xs)
                        oof_r_parts.append(rp[m_pos])
                        oof_g_parts.append(gp[m_pos])
                        oof_y_parts.append(ys[m_pos].astype(np.float64))
                        oof_w_parts.append((ws[m_pos] / max(len(wins), 1)).astype(np.float64))
            if oof_r_parts:
                oof_r_cal = np.concatenate(oof_r_parts, axis=0)
                oof_g_cal = np.concatenate(oof_g_parts, axis=0)
                oof_y_cal = np.concatenate(oof_y_parts, axis=0)
                oof_w_cal = _balance_binary_weights(oof_y_cal, np.concatenate(oof_w_parts, axis=0))
            else:
                oof_r_cal = np.zeros((len(X_all), N_PATHWAYS), dtype=np.float64)
                oof_g_cal = np.zeros(len(X_all), dtype=np.float64)
                oof_y_cal = y_all
                oof_w_cal = w_all
        else:
            X_base = np.concatenate([r.X_w for r in records], axis=0)
            y_base = np.concatenate([r.y_w for r in records], axis=0)
            w_base = _balance_binary_weights(y_base, np.concatenate([r.w_w.astype(np.float64) for r in records], axis=0))
            oof_r_cal = np.zeros((len(X_base), N_PATHWAYS), dtype=np.float64)
            oof_g_cal = np.zeros(len(X_base), dtype=np.float64)
            row_offsets: List[Tuple[int, int, int]] = []
            off = 0
            for i, rec in enumerate(records):
                L = len(rec.y_w)
                row_offsets.append((off, off + L, i % 2))
                off += L

            for fold in (0, 1):
                tr_recs = [r for i, r in enumerate(records) if i % 2 == fold]
                va_spans = [(lo, hi) for lo, hi, f in row_offsets if f != fold]
                if not tr_recs or not va_spans:
                    continue
                X_tr = np.concatenate([r.X_w for r in tr_recs], axis=0)
                y_tr = np.concatenate([r.y_w for r in tr_recs], axis=0)
                w_tr = _balance_binary_weights(y_tr, np.concatenate([r.w_w.astype(np.float64) for r in tr_recs], axis=0))
                l_tr = np.concatenate(
                    [
                        r.lead_w.astype(np.float32)
                        if r.lead_w is not None
                        else np.where(r.y_w >= 0.5, float(r.fls_onset_ms or 125.0), -1.0).astype(np.float32)
                        for r in tr_recs
                    ],
                    axis=0,
                )
                f_tr = np.concatenate(
                    [
                        r.fls_w.astype(np.float32)
                        if r.fls_w is not None
                        else np.where(r.y_w >= 0.5, float(r.fls_onset_ms or 125.0), -1.0).astype(np.float32)
                        for r in tr_recs
                    ],
                    axis=0,
                )
                fb = self._make_backbone()
                self._fit_backbone(
                    fb, X_tr, y_tr, w_tr, [], is_source=True, seed_offset=100 + fold, lead_ms=l_tr, fls_ms=f_tr
                )
                for lo, hi in va_spans:
                    rp, _, gp = fb.predict_shot(X_base[lo:hi])
                    oof_r_cal[lo:hi] = rp
                    oof_g_cal[lo:hi] = gp
            oof_y_cal = y_base
            oof_w_cal = w_base

        # Jointly calibrate [bias, w(16), w_global] strictly on J-TEXT 2-Fold OOF logits!
        phi_oof = _build_combiner_features(oof_r_cal, np.zeros(len(oof_r_cal), dtype=np.float64))
        use_g_ebm = (self.arch_name == "phys_ebm") and self.cfg.use_global_interaction
        min_wg = float(self.cfg.ebm_global_min_weight) if use_g_ebm else 0.0
        max_wg = float(self.cfg.ebm_global_max_weight) if use_g_ebm else 0.0
        b_src, w_src, wg_src = self.combiner.fit_offline_logistic_with_global(
            phi_oof,
            oof_y_cal,
            oof_w_cal,
            g_logit=oof_g_cal if max_wg > 0.0 else None,
            min_w_global=min_wg,
            max_w_global=max_wg,
            l2_reg=2.5,
        )
        w_src[-1] = float(self.cfg.fast_ood_init_weight)
        self.combiner.set_prior(b_src, w_src)
        self.w_global = float(wg_src)
        self.prior_w_global = float(wg_src)

        # Compute clean J-TEXT normal peak distribution (excluding planned J-TEXT ramp-down tail!)
        cal_pool = val_shots if val_shots else jtext_shots
        normal_peaks: List[float] = []
        normal_u_means: List[float] = []
        normal_u_stds: List[float] = []
        for sd, out in cal_pool:
            is_d, _, _ = _extract_outcome_fields(out)
            if is_d:
                continue
            X_c, t_c, b_c = _extract_shot_fields(sd)
            X_c, t_c = _trim_jtext_normal_rampdown(X_c, t_c, self.cfg.jtext_normal_rampdown_excl_ms)
            rout = self.score_shot({"X": X_c, "times_grid": t_c, "ip_band": b_c})
            if len(rout.total_logit) >= 2:
                z = rout.total_logit
                env2 = np.minimum(z[:-1], z[1:])
                normal_peaks.append(float(np.max(env2)))
                u = np.log1p(np.exp(-np.abs(z + 2.0))) + np.maximum(z + 2.0, 0.0)
                normal_u_means.append(float(np.mean(u)))
                normal_u_stds.append(float(np.std(u)))

        if normal_peaks:
            self.source_normal_peaks_ = np.sort(np.asarray(normal_peaks, dtype=np.float64))
            self.source_normal_mean_ = float(np.median(normal_u_means))
            self.source_normal_std_ = float(max(0.05, np.median(normal_u_stds)))

        self._source_fitted = True
        self.version = 0
        self.target_backbone = None
        self.target_mix = 0.0
        self._fast_peak_offset_ema = 0.0
        self._fast_offset_n = 0
        self._oof_models = []
        self._oof_fold_map.clear()

        return {
            "arch_name": self.arch_name,
            "n_jtext_shots": len(records),
            "n_jtext_disrupt": sum(1 for r in records if r.is_disrupt),
            "n_jtext_normal": sum(1 for r in records if not r.is_disrupt),
            "fls_median_onset_ms": float(np.median(list(onsets.values()))) if onsets else self.cfg.jtext_fls_fallback_ms,
            "param_count": self.param_count,
            "prior_bias": float(self.combiner.bias),
            "prior_pathway_weights": self.combiner.w[:N_PATHWAYS].tolist(),
            "w_global": float(self.w_global),
        }

    def _mine_two_pass_hard_negs(
        self,
        cand_records: Sequence[Tuple[ShotWitnessRecord, float]],
        scorer_fn: Callable[[np.ndarray], np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Score compact <=32-row safe candidate excursion banks in ONE batch & mine top hardest rows."""
        valid = [(r, float(m)) for r, m in cand_records if r.X_cand is not None and len(r.X_cand) > 0]
        if not valid:
            empty_x = np.empty((0, sum(len(c) for c in self.pathway_idx.values())), dtype=np.float32)
            empty_f = np.empty(0, dtype=np.float32)
            return empty_x, empty_f, np.empty(0, dtype=np.float64), empty_f, empty_f, np.empty(0, dtype=np.int64)

        X_cat = np.concatenate([r.X_cand for r, _ in valid], axis=0)
        sc_all = np.asarray(scorer_fn(X_cat), dtype=np.float64)
        k_top = max(2, int(self.cfg.hard_neg_top_k))
        hn_w = float(self.cfg.hard_neg_weight)

        x_parts: List[np.ndarray] = []
        w_parts: List[np.ndarray] = []
        sid_parts: List[np.ndarray] = []
        off = 0
        for rec, mult in valid:
            assert rec.X_cand is not None
            m_len = len(rec.X_cand)
            sc_s = sc_all[off : off + m_len]
            off += m_len
            take_k = min(k_top, m_len)
            top_i = np.argsort(sc_s)[::-1][:take_k]
            x_parts.append(rec.X_cand[top_i])
            # Controlled extra tail mass so hard negatives sharpen low-FPR boundary without drowning flat-tops
            shot_hn_mass = 0.55 * hn_w * mult
            w_parts.append(np.full(take_k, shot_hn_mass / take_k, dtype=np.float64))
            sid_parts.append(np.full(take_k, rec.shot_id, dtype=np.int64))

        X_hn = np.concatenate(x_parts, axis=0).astype(np.float32, copy=False)
        n_hn = len(X_hn)
        y_hn = np.zeros(n_hn, dtype=np.float32)
        w_hn = np.concatenate(w_parts, axis=0)
        l_hn = np.full(n_hn, -1.0, dtype=np.float32)
        f_hn = np.full(n_hn, -1.0, dtype=np.float32)
        sid_hn = np.concatenate(sid_parts, axis=0)
        return X_hn, y_hn, w_hn, l_hn, f_hn, sid_hn

    def _fit_backbone(
        self,
        backbone: _BasePathwayBackbone,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        seqs: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, float]],
        *,
        is_source: bool,
        seed_offset: int,
        lead_ms: Optional[np.ndarray] = None,
        fls_ms: Optional[np.ndarray] = None,
        n_target_shots: int = 0,
    ) -> None:
        if isinstance(backbone, CausalPhysNetBackbone):
            backbone.fit_sequences(seqs, is_source=is_source, seed_offset=seed_offset)
        elif isinstance(backbone, PhysEBMBackbone):
            backbone.fit(
                X,
                y,
                w,
                is_source=is_source,
                seed_offset=seed_offset,
                lead_ms=lead_ms,
                fls_ms=fls_ms,
                n_target_shots=n_target_shots,
            )
        elif isinstance(backbone, PhysGAMBackbone):
            backbone.fit(X, y, w, is_source=is_source, seed_offset=seed_offset)
        else:
            raise TypeError(f"Unknown backbone type: {type(backbone)!r}")

    # ------------------------------------------------------------------
    # Intra-Shot Inference (Slow Weights 100% Frozen; Fast Weights Ephemeral)
    # ------------------------------------------------------------------

    def score_shot(
        self,
        shot_data: Any,
        *,
        ip_band: Optional[str] = None,
        state_gate: Optional[np.ndarray] = None,
        tau_watch: Optional[float] = None,
    ) -> PathwayRiskOutput:
        """Strictly causal intra-shot scoring with frozen slow weights & ephemeral fast weights."""
        X, _, _ = _extract_shot_fields(shot_data)
        n = len(X)
        if n == 0:
            empty_p = np.empty((0, N_PATHWAYS), dtype=np.float64)
            empty_1 = np.empty(0, dtype=np.float64)
            return PathwayRiskOutput(
                pathway_logits=empty_p,
                fast_ood_logit=empty_1,
                total_logit=empty_1,
                fast_state_trace={
                    "started_neutral": True,
                    "reset_at_end": True,
                    "use_fast_intra": bool(self.cfg.use_fast_intra),
                    "gate_trace": np.empty(0, dtype=np.int8),
                    "gamma_trace": np.empty((0, N_PATHWAYS), dtype=np.float32),
                    "beta_trace": np.empty((0, N_PATHWAYS), dtype=np.float32),
                    "ttt_delta_norm": np.empty(0, dtype=np.float32),
                    "beta_delta_norm": np.empty(0, dtype=np.float32),
                    "hot_start_bypass": False,
                },
                raw_pathway_logits=empty_p,
                pathway_contrib=empty_p,
                pairwise_contrib=np.empty((0, N_PAIRWISE), dtype=np.float64),
                global_interaction_logit=empty_1,
                bias=float(self.combiner.bias),
                slow_weights=self.combiner.w.copy(),
                w_global=float(self.w_global),
                model_version=int(self.version),
            )

        # 1. Slow pathway encoders (100% FROZEN during shot!)
        raw_src, emb_src, g_src = self.source_backbone.predict_shot(X)
        if self.target_backbone is not None and self.target_mix > 0.0:
            raw_tgt, emb_tgt, g_tgt = self.target_backbone.predict_shot(X)
            mix = float(self.target_mix)
            raw_pathway = (1.0 - mix) * raw_src + mix * raw_tgt
            emb = (1.0 - mix) * emb_src + mix * emb_tgt
            g_logit = (1.0 - mix) * g_src + mix * g_tgt
        else:
            raw_pathway = raw_src
            emb = emb_src
            g_logit = g_src

        # 2. Ephemeral Fast Intra-Shot Module (FiLM + TTT-Linear, strictly gated to S0 Safe!)
        r_mod, r_ood, fast_trace = self.fast_module.run_shot(
            raw_pathway,
            emb,
            combiner_bias=self.combiner.bias,
            combiner_weights=self.combiner.w,
            global_logit=g_logit,
            w_global=self.w_global,
            tau_watch=tau_watch,
            state_gate=state_gate,
        )

        # 3. Exact additive risk decomposition (exact to machine precision!)
        slow_core, _, _ = self.combiner.predict(raw_pathway, np.zeros(n, dtype=np.float64))
        slow_total_logit = slow_core + float(self.w_global) * g_logit

        total_core, pathway_contrib_base, pairwise_contrib = self.combiner.predict(r_mod, r_ood)
        total_logit = total_core + float(self.w_global) * g_logit

        # Exact TreeSHAP 5-pathway attribution for Arch-3 global 28-feature interaction tree
        global_pathway_contrib = np.zeros((n, N_PATHWAYS), dtype=np.float64)
        global_bias_contrib = 0.0
        if self.arch_name == "phys_ebm" and self.w_global != 0.0 and isinstance(self.source_backbone, PhysEBMBackbone):
            gs_src, gb_src = self.source_backbone.predict_global_pathway_shap(X)
            if (
                self.target_backbone is not None
                and self.target_mix > 0.0
                and isinstance(self.target_backbone, PhysEBMBackbone)
            ):
                gs_tgt, gb_tgt = self.target_backbone.predict_global_pathway_shap(X)
                mix = float(self.target_mix)
                gs_blend = (1.0 - mix) * gs_src + mix * gs_tgt
                gb_blend = (1.0 - mix) * gb_src + mix * gb_tgt
            else:
                gs_blend = gs_src
                gb_blend = gb_src
            global_pathway_contrib = float(self.w_global) * gs_blend
            global_bias_contrib = float(self.w_global) * float(np.mean(gb_blend)) if n > 0 else 0.0

        pathway_contrib = pathway_contrib_base + global_pathway_contrib

        return PathwayRiskOutput(
            pathway_logits=r_mod,
            fast_ood_logit=r_ood,
            total_logit=total_logit,
            fast_state_trace=fast_trace,
            raw_pathway_logits=raw_pathway,
            pathway_contrib=pathway_contrib,
            pairwise_contrib=pairwise_contrib,
            global_interaction_logit=g_logit,
            bias=float(self.combiner.bias),
            slow_weights=self.combiner.w.copy(),
            w_global=float(self.w_global),
            model_version=int(self.version),
            global_pathway_contrib=global_pathway_contrib,
            global_bias_contrib=global_bias_contrib,
            slow_total_logit=slow_total_logit,
        )

    # ------------------------------------------------------------------
    # Post-Shot Inter-Shot Slow Update (CLS Memory + RLS + Periodic 2-Fold OOF Refit)
    # ------------------------------------------------------------------

    def reveal_and_update(
        self,
        shot_data: Any,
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
        """Strictly post-shot slow-weight update. No-op when `use_slow_inter=False`."""
        if not self.cfg.use_slow_inter:
            return {
                "refit_happened": False,
                "version": int(self.version),
                "slow_updated": False,
                "fls_onset_ms": None,
                "n_target_d": int(self.memory.n_target_d),
                "n_target_n": int(self.memory.n_target_n),
            }

        X, times, inferred_band = _extract_shot_fields(shot_data)
        band = inferred_band if ip_band is None else str(ip_band)
        r_idx = self._auto_rank if rank is None else int(rank)
        self._auto_rank = max(self._auto_rank, r_idx + 1)
        sid = r_idx if shot_id is None else int(shot_id)

        kind = outcome_kind
        if kind is None:
            if not is_disrupt:
                kind = "FP" if alarm_idx is not None else "TN"
            else:
                kind = "Near" if alarm_idx is not None else "Miss"

        if self.causal_east_rce is None:
            self.causal_east_rce = OnlineCausalNormalRCE(
                source_rce=self.source_rce,
                n_components=self.cfg.fls_pca_components,
                quantile=self.cfg.fls_rce_quantile,
            )

        # 1. Online Causal EAST FLS (uses ONLY past safe shots!) or safe RCE + fast-vs-slow offset update
        fls_onset_ms: Optional[float] = None
        if not is_disrupt:
            safe_end = alarm_idx if (kind == "FP" and alarm_idx is not None and alarm_idx >= 6) else None
            self.causal_east_rce.update_safe_shot(X, safe_end_idx=safe_end)
            onset_for_mine = float(self.cfg.east_fls_fallback_ms)
            # Track exact causal EMA of (live Fast+Slow normal peak - pure Slow normal peak)
            # so OOFScorer stays 100% scale-aligned with live score_shot!
            if (
                self.cfg.use_fast_intra
                and risk_out is not None
                and risk_out.slow_total_logit is not None
                and len(risk_out.total_logit) >= 2
            ):
                z_live = risk_out.total_logit
                z_slow = risk_out.slow_total_logit
                pk_live = float(np.max(np.minimum(z_live[:-1], z_live[1:])))
                pk_slow = float(np.max(np.minimum(z_slow[:-1], z_slow[1:])))
                delta_pk = float(np.clip(pk_live - pk_slow, -0.50, 0.50))
                self._fast_offset_n += 1
                eta_off = max(0.12, 1.0 / self._fast_offset_n)
                self._fast_peak_offset_ema = float(
                    np.clip((1.0 - eta_off) * self._fast_peak_offset_ema + eta_off * delta_pk, -0.50, 0.50)
                )
        else:
            if self.cfg.use_east_fls and down_time is not None:
                fls_onset_ms = estimate_target_precursor_onset(
                    X,
                    times,
                    float(down_time),
                    causal_rce=self.causal_east_rce,
                    pathway_logits=(None if risk_out is None else risk_out.pathway_logits),
                    deadline_ms=self.cfg.deadline_ms,
                    min_lead_ms=self.cfg.east_fls_min_ms,
                    max_lead_ms=self.cfg.east_fls_max_ms,
                    fallback_lead_ms=self.cfg.east_fls_fallback_ms,
                )
            else:
                fls_onset_ms = float(self.cfg.east_fls_fallback_ms)
            onset_for_mine = fls_onset_ms

        # 2. Mine compact high-signal witnesses & push to CLS Dual Memory
        scores = None if risk_out is None else risk_out.total_logit
        rec = mine_shot_witnesses(
            X,
            times,
            is_disrupt=bool(is_disrupt),
            down_time=down_time,
            fls_onset_ms=onset_for_mine,
            scores=scores,
            outcome_kind=kind,
            alarm_idx=alarm_idx,
            shot_id=sid,
            rank=r_idx,
            ip_band=band,
            era=era,
            cfg=self.cfg,
        )
        if rec is None:
            return {
                "refit_happened": False,
                "version": int(self.version),
                "slow_updated": False,
                "fls_onset_ms": fls_onset_ms,
                "n_target_d": int(self.memory.n_target_d),
                "n_target_n": int(self.memory.n_target_n),
            }

        self.memory.add_target_shot(rec)
        self._shots_since_refit += 1

        # 3. Fast-Response Shot-by-Shot Slow Update (<1 ms): RLS on 16 slow combiner weights
        if (
            risk_out is not None
            and rec.witness_indices is not None
            and len(risk_out.raw_pathway_logits) == len(X)
        ):
            # Reuses exact contiguous-context pathway & global logits (critical for CausalPhysNet TCN!)
            raw_p_w = risk_out.raw_pathway_logits[rec.witness_indices]
            g_w = risk_out.global_interaction_logit[rec.witness_indices]
        else:
            raw_p_w, _, g_w = self.source_backbone.predict_shot(rec.X_w)
            if self.target_backbone is not None and self.target_mix > 0.0:
                raw_p_t, _, g_t = self.target_backbone.predict_shot(rec.X_w)
                raw_p_w = (1.0 - self.target_mix) * raw_p_w + self.target_mix * raw_p_t
                g_w = (1.0 - self.target_mix) * g_w + self.target_mix * g_t
        phi_w = _build_combiner_features(raw_p_w, np.zeros(len(raw_p_w), dtype=np.float64))
        fixed_off = (float(self.w_global) * g_w) if self.w_global != 0.0 else None
        self.combiner.rls_step_shot(phi_w, rec.y_w, rec.w_w, fixed_offset=fixed_off)

        # 4. Periodic Consolidated Slow Refit (with 2-Fold OOF models!)
        refit_every = (
            self.cfg.refit_every_early
            if self.memory.n_target_total < self.cfg.refit_late_after_shots
            else self.cfg.refit_every_late
        )
        ready = (
            self.memory.n_target_d >= self.cfg.min_support_per_class
            and self.memory.n_target_n >= self.cfg.min_support_per_class
            and self._shots_since_refit >= refit_every
        )
        refit_happened = False
        scoral_diag: Dict[int, Dict[str, Any]] = {}
        refit_telemetry: Dict[str, Any] = {}
        if ready:
            scoral_diag = self._consolidated_refit(current_rank=r_idx)
            refit_happened = True
            self._shots_since_refit = 0
            refit_telemetry = dict(self.last_refit_telemetry)

        return {
            "refit_happened": bool(refit_happened),
            "version": int(self.version),
            "slow_updated": True,
            "fls_onset_ms": fls_onset_ms,
            "n_target_d": int(self.memory.n_target_d),
            "n_target_n": int(self.memory.n_target_n),
            "target_mix": float(self.target_mix),
            "scoral_diag": scoral_diag,
            "train_auc": refit_telemetry.get("train_auc"),
            "oof_auc": refit_telemetry.get("oof_auc"),
            "train_vs_oof_auc_gap": refit_telemetry.get("train_vs_oof_auc_gap"),
        }

    def _consolidated_refit(self, *, current_rank: int) -> Dict[int, Dict[str, Any]]:
        """Consolidated periodic refit + shot-grouped 2-Fold OOF models for unbiased recalibration."""
        batch = self.memory.assemble_training_batch(
            current_rank=current_rank,
            use_scoral=self.cfg.use_scoral,
            use_zhong=self.cfg.use_zhong_weights,
        )
        X_all = batch["X"]
        y_all = batch["y"]
        w_all = batch["w"]
        lead_all = batch["lead_ms"]
        fls_all = batch["fls_ms"]
        sids_all = batch["shot_ids"]
        seqs_all = [(a, b, c, d) for (a, b, c, d, _) in batch["seqs"]]
        n_d = int(batch["n_tgt_d_shots"])
        n_n = int(batch["n_tgt_n_shots"])
        min_cls = min(n_d, n_n)
        n_tgt_tot = int(self.memory.n_target_total)

        if len(X_all) < 20 or len(np.unique((y_all >= 0.5).astype(np.int32))) < 2:
            return batch["scoral_diag"]

        # Fast 2-pass hard-negative refresh against the latest model BEFORE fitting target & OOF folds!
        # Strictly carries exact shot_id so 3-fold OOF never leaks refreshed hard-neg rows across folds.
        is_tcn = self.arch_name == "causal_phys_net"
        if (not is_tcn) and self.cfg.use_two_pass_hard_neg and batch["cand_safe_records"]:
            def _cur_slow_score(Xc: np.ndarray) -> np.ndarray:
                rp_s, _, g_s = self.source_backbone.predict_shot(Xc)
                if self.target_backbone is not None and self.target_mix > 0.0:
                    rp_t, _, g_t = self.target_backbone.predict_shot(Xc)
                    rp = (1.0 - self.target_mix) * rp_s + self.target_mix * rp_t
                    g = (1.0 - self.target_mix) * g_s + self.target_mix * g_t
                else:
                    rp, g = rp_s, g_s
                core, _, _ = self.combiner.predict(rp, np.zeros(len(Xc), dtype=np.float64))
                return core + float(self.w_global) * g

            X_hn, y_hn, w_hn, l_hn, f_hn, sid_hn = self._mine_two_pass_hard_negs(
                batch["cand_safe_records"], _cur_slow_score
            )
            if len(X_hn) > 0:
                X_all = np.concatenate([X_all, X_hn], axis=0)
                y_all = np.concatenate([y_all, y_hn], axis=0)
                w_all = _balance_binary_weights(y_all, np.concatenate([w_all, w_hn], axis=0))
                lead_all = np.concatenate([lead_all, l_hn], axis=0)
                fls_all = np.concatenate([fls_all, f_hn], axis=0)
                sids_all = np.concatenate([sids_all, sid_hn], axis=0)

        # 1. Fit full target backbone (warm-started from J-TEXT anchor for PyTorch EWC backbones!)
        tgt_backbone = self._make_backbone()
        if isinstance(tgt_backbone, (PhysGAMBackbone, CausalPhysNetBackbone)):
            tgt_backbone.load_cpu_dict(self.source_backbone.state_to_cpu_dict())
        self._fit_backbone(
            tgt_backbone,
            X_all,
            y_all,
            w_all,
            seqs_all,
            is_source=False,
            seed_offset=200 + self.version,
            lead_ms=lead_all,
            fls_ms=fls_all,
            n_target_shots=n_tgt_tot,
        )
        self.target_backbone = tgt_backbone
        self.target_mix = float(
            self.cfg.max_target_mix * (min_cls / (min_cls + max(self.cfg.mix_half_shots, 1.0)))
        )

        # 2. Shot-grouped stratified K-Fold (default 3-Fold = 67% train) OOF models strictly over target EAST shot IDs!
        # Source anchor shots (sid < 0) are included in ALL folds; target EAST shots are strictly split!
        # Convention: fold_map[sid] == k means `_oof_models[k]` NEVER trained on `sid` (trained on fold != k).
        tgt_unique_sids = sorted({int(s) for s in batch["sids_tgt"] if int(s) >= 0})
        d_sids: List[int] = []
        n_sids: List[int] = []
        for sid_u in tgt_unique_sids:
            m_s = batch["sids_tgt"] == sid_u
            is_d_s = bool(np.any(batch["y_tgt"][m_s] >= 0.5))
            (d_sids if is_d_s else n_sids).append(sid_u)

        req_folds = max(2, int(self.cfg.n_oof_folds))
        eff_folds = max(2, min(req_folds, len(d_sids), len(n_sids)))
        fold_map: Dict[int, int] = {}
        for i, s in enumerate(d_sids):
            fold_map[s] = i % eff_folds
        for i, s in enumerate(n_sids):
            fold_map[s] = i % eff_folds

        oof_models: List[Optional[_BasePathwayBackbone]] = [None] * eff_folds
        oof_p_tgt = np.zeros((len(batch["X_tgt"]), N_PATHWAYS), dtype=np.float64)
        oof_g_tgt = np.zeros(len(batch["X_tgt"]), dtype=np.float64)
        oof_valid = np.zeros(len(batch["X_tgt"]), dtype=bool)
        tcn_oof_r_src: List[np.ndarray] = []
        tcn_oof_r_tgt: List[np.ndarray] = []
        tcn_oof_y: List[np.ndarray] = []
        tcn_oof_w: List[np.ndarray] = []

        for fold in range(eff_folds):
            # Model `fold` trains on source shots (sid < 0) + target shots assigned to `!= fold` (67% for 3-fold!)
            keep_mask = np.array([(int(s) < 0) or (fold_map.get(int(s), -1) != fold) for s in sids_all], dtype=bool)
            if np.sum(keep_mask) < 16 or len(np.unique((y_all[keep_mask] >= 0.5).astype(np.int32))) < 2:
                oof_models[fold] = tgt_backbone
                continue
            seq_fold = [
                (a, b, c, d)
                for (a, b, c, d, sid_s) in batch["seqs"]
                if (int(sid_s) < 0) or (fold_map.get(int(sid_s), -1) != fold)
            ]
            fb = self._make_backbone()
            if isinstance(fb, (PhysGAMBackbone, CausalPhysNetBackbone)):
                fb.load_cpu_dict(self.source_backbone.state_to_cpu_dict())
            self._fit_backbone(
                fb,
                X_all[keep_mask],
                y_all[keep_mask],
                w_all[keep_mask],
                seq_fold,
                is_source=False,
                seed_offset=500 + 10 * self.version + fold,
                lead_ms=lead_all[keep_mask],
                fls_ms=fls_all[keep_mask],
                n_target_shots=n_tgt_tot,
            )
            oof_models[fold] = fb

            if is_tcn:
                # Score held-out target contiguous sequences (fold_map == fold) strictly out-of-fold!
                for xs, ys, ws, mult_w, sid_s in batch["tgt_seqs"]:
                    if fold_map.get(int(sid_s), -1) != fold or len(xs) < 4:
                        continue
                    m_pos = ws > 0.0
                    if not np.any(m_pos):
                        continue
                    rp_t, _, _ = fb.predict_shot(xs)
                    rp_s, _, _ = self.source_backbone.predict_shot(xs)
                    tcn_oof_r_tgt.append(rp_t[m_pos])
                    tcn_oof_r_src.append(rp_s[m_pos])
                    tcn_oof_y.append(ys[m_pos].astype(np.float64))
                    tcn_oof_w.append((ws[m_pos] * float(mult_w)).astype(np.float64))
            else:
                # Score held-out target rows (assigned to `fold`) strictly out-of-fold!
                val_mask = np.array([fold_map.get(int(s), -1) == fold for s in batch["sids_tgt"]], dtype=bool)
                if np.any(val_mask):
                    rp, _, gp = fb.predict_shot(batch["X_tgt"][val_mask])
                    oof_p_tgt[val_mask] = rp
                    oof_g_tgt[val_mask] = gp
                    oof_valid[val_mask] = True

        self._oof_models = oof_models
        self._oof_fold_map = fold_map

        # 3. Jointly re-calibrate [bias, w(16), w_global] strictly on OOF blended logits + overfit telemetry!
        mix = float(self.target_mix)
        use_g_ebm = (self.arch_name == "phys_ebm") and self.cfg.use_global_interaction
        min_wg = float(self.cfg.ebm_global_min_weight) if use_g_ebm else 0.0
        max_wg = float(self.cfg.ebm_global_max_weight) if use_g_ebm else 0.0

        train_auc: Optional[float] = None
        oof_auc: Optional[float] = None
        auc_gap: Optional[float] = None

        if is_tcn and tcn_oof_r_tgt:
            r_src_c = np.concatenate(tcn_oof_r_src, axis=0)
            r_tgt_c = np.concatenate(tcn_oof_r_tgt, axis=0)
            y_v = np.concatenate(tcn_oof_y, axis=0)
            w_v = _balance_binary_weights(y_v, np.concatenate(tcn_oof_w, axis=0))
            r_blend = (1.0 - mix) * r_src_c + mix * r_tgt_c
            phi_v = _build_combiner_features(r_blend, np.zeros(len(y_v), dtype=np.float64))
            b_new, w_new, wg_new = self.combiner.fit_offline_logistic_with_global(
                phi_v,
                y_v,
                w_v,
                g_logit=None,
                min_w_global=0.0,
                max_w_global=0.0,
                l2_reg=2.5,
                anchor_bias=self.combiner.prior_bias,
                anchor_w=self.combiner.prior_w,
                anchor_w_global=0.0,
                anchor_strength=0.15,
            )
            w_new[-1] = float(np.clip(self.combiner.w[-1], 0.05, self.cfg.rls_max_ood_w))
            self.combiner.bias = b_new
            self.combiner.w = w_new
            self.w_global = float(wg_new)
            self.combiner.P = np.eye(N_COMBINER_WEIGHTS + 1, dtype=np.float64) * 0.25

            # Overfit telemetry on contiguous target sequences (in-sample vs 3-fold OOF)
            y_bin_v = (y_v >= 0.5).astype(np.int32)
            if len(np.unique(y_bin_v)) >= 2:
                s_oof_c, _, _ = self.combiner.predict(r_blend, np.zeros(len(y_v), dtype=np.float64))
                tr_parts: List[np.ndarray] = []
                for xs, _, ws, _, sid_s in batch["tgt_seqs"]:
                    if int(sid_s) not in fold_map or len(xs) < 4:
                        continue
                    m_pos = ws > 0.0
                    if not np.any(m_pos):
                        continue
                    rp_tr, _, _ = tgt_backbone.predict_shot(xs)
                    tr_parts.append(rp_tr[m_pos])
                if tr_parts and sum(len(a) for a in tr_parts) == len(r_src_c):
                    r_tr_blend = (1.0 - mix) * r_src_c + mix * np.concatenate(tr_parts, axis=0)
                    s_tr_c, _, _ = self.combiner.predict(r_tr_blend, np.zeros(len(y_v), dtype=np.float64))
                    train_auc = float(roc_auc_score(y_bin_v, s_tr_c))
                    oof_auc = float(roc_auc_score(y_bin_v, s_oof_c))
                    auc_gap = float(train_auc - oof_auc)
        elif (not is_tcn) and np.any(oof_valid):
            X_v = batch["X_tgt"][oof_valid]
            y_v = batch["y_tgt"][oof_valid]
            w_v = batch["w_tgt"][oof_valid]
            raw_src_v, _, g_src_v = self.source_backbone.predict_shot(X_v)
            r_blend = (1.0 - mix) * raw_src_v + mix * oof_p_tgt[oof_valid]
            g_blend = (1.0 - mix) * g_src_v + mix * oof_g_tgt[oof_valid]
            phi_v = _build_combiner_features(r_blend, np.zeros(len(X_v), dtype=np.float64))
            b_new, w_new, wg_new = self.combiner.fit_offline_logistic_with_global(
                phi_v,
                y_v,
                w_v,
                g_logit=g_blend if max_wg > 0.0 else None,
                min_w_global=min_wg,
                max_w_global=max_wg,
                l2_reg=2.5,
                anchor_bias=self.combiner.prior_bias,
                anchor_w=self.combiner.prior_w,
                anchor_w_global=self.prior_w_global,
                anchor_strength=0.15,
            )
            w_new[-1] = float(np.clip(self.combiner.w[-1], 0.05, self.cfg.rls_max_ood_w))
            self.combiner.bias = b_new
            self.combiner.w = w_new
            self.w_global = float(wg_new)
            self.combiner.P = np.eye(N_COMBINER_WEIGHTS + 1, dtype=np.float64) * 0.25

            # Overfit telemetry: in-sample vs strictly 3-Fold OOF AUC on target witnesses
            y_bin_v = (y_v >= 0.5).astype(np.int32)
            if len(np.unique(y_bin_v)) >= 2:
                s_oof_core, _, _ = self.combiner.predict(r_blend, np.zeros(len(X_v), dtype=np.float64))
                s_oof = s_oof_core + float(self.w_global) * g_blend
                raw_tr_v, _, g_tr_v = tgt_backbone.predict_shot(X_v)
                r_tr_blend = (1.0 - mix) * raw_src_v + mix * raw_tr_v
                g_tr_blend = (1.0 - mix) * g_src_v + mix * g_tr_v
                s_tr_core, _, _ = self.combiner.predict(r_tr_blend, np.zeros(len(X_v), dtype=np.float64))
                s_tr = s_tr_core + float(self.w_global) * g_tr_blend
                train_auc = float(roc_auc_score(y_bin_v, s_tr))
                oof_auc = float(roc_auc_score(y_bin_v, s_oof))
                auc_gap = float(train_auc - oof_auc)

        self.version += 1
        self.last_refit_telemetry = {
            "version": int(self.version),
            "n_oof_folds": int(eff_folds),
            "n_tgt_d": int(n_d),
            "n_tgt_n": int(n_n),
            "target_mix": float(self.target_mix),
            "train_auc": train_auc,
            "oof_auc": oof_auc,
            "train_vs_oof_auc_gap": auc_gap,
        }
        return batch["scoral_diag"]

    def make_oof_scorer(self) -> OOFScorer:
        """Return strictly Out-Of-Fold scorer for unbiased threshold recalibration."""
        return OOFScorer(self)

    # ------------------------------------------------------------------
    # Persistence & Fast Cloning for Exp-1..Exp-4
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cfg": self.cfg.serialize(),
            "arch_name": self.arch_name,
            "pathway_idx": self.pathway_idx,
            "source_backbone": self.source_backbone.state_to_cpu_dict(),
            "target_backbone": (
                None if self.target_backbone is None else self.target_backbone.state_to_cpu_dict()
            ),
            "combiner": {
                "bias": self.combiner.bias,
                "w": self.combiner.w.copy(),
                "prior_bias": self.combiner.prior_bias,
                "prior_w": self.combiner.prior_w.copy(),
                "P": self.combiner.P.copy(),
            },
            "w_global": self.w_global,
            "prior_w_global": self.prior_w_global,
            "target_mix": self.target_mix,
            "version": self.version,
            "source_rce": self.source_rce,
            "source_bank": self.memory.source_bank,
            "source_normal_peaks": self.source_normal_peaks_.copy(),
            "source_normal_mean": self.source_normal_mean_,
            "source_normal_std": self.source_normal_std_,
            "source_fls_onsets": dict(self.source_fls_onsets_),
            "source_fitted": self._source_fitted,
        }
        joblib.dump(payload, out_path, compress=3)
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        use_fast_intra: Optional[bool] = None,
        use_slow_inter: Optional[bool] = None,
        device: Optional[str] = None,
    ) -> "FastSlowModel":
        payload = joblib.load(Path(path))
        cfg_dict = dict(payload["cfg"])
        if device is not None:
            cfg_dict["device"] = device
        cfg = FastSlowConfig(**cfg_dict)
        model = cls(
            arch_name=payload["arch_name"],
            config=cfg,
            pathway_slices=payload["pathway_idx"],
            use_fast_intra=use_fast_intra,
            use_slow_inter=use_slow_inter,
        )
        model.source_backbone.load_cpu_dict(payload["source_backbone"])
        if payload["target_backbone"] is not None:
            model.target_backbone = model._make_backbone()
            model.target_backbone.load_cpu_dict(payload["target_backbone"])
        comb = payload["combiner"]
        model.combiner.bias = float(comb["bias"])
        model.combiner.w = np.asarray(comb["w"], dtype=np.float64)
        model.combiner.prior_bias = float(comb["prior_bias"])
        model.combiner.prior_w = np.asarray(comb["prior_w"], dtype=np.float64)
        model.combiner.P = np.asarray(comb["P"], dtype=np.float64)
        model.w_global = float(payload["w_global"])
        model.prior_w_global = float(payload["prior_w_global"])
        model.target_mix = float(payload["target_mix"])
        model.version = int(payload["version"])
        model.source_rce = payload["source_rce"]
        model.causal_east_rce = OnlineCausalNormalRCE(
            source_rce=model.source_rce,
            n_components=cfg.fls_pca_components,
            quantile=cfg.fls_rce_quantile,
        )
        model.memory.source_bank = list(payload["source_bank"])
        model.source_normal_peaks_ = np.asarray(payload["source_normal_peaks"], dtype=np.float64)
        model.source_normal_mean_ = float(payload["source_normal_mean"])
        model.source_normal_std_ = float(payload["source_normal_std"])
        model.source_fls_onsets_ = dict(payload.get("source_fls_onsets", {}))
        model._source_fitted = bool(payload.get("source_fitted", True))
        return model

    def clone_fresh_for_stream(
        self,
        *,
        device_spec: Optional[Any] = None,
        use_fast_intra: Optional[bool] = None,
        use_slow_inter: Optional[bool] = None,
        use_scoral: Optional[bool] = None,
        use_east_fls: Optional[bool] = None,
    ) -> "FastSlowModel":
        """Clone source pretrained model cleanly to Shot 0 of any target tokamak stream."""
        new_cfg = copy.deepcopy(self.cfg)
        if use_fast_intra is not None:
            new_cfg.use_fast_intra = bool(use_fast_intra)
        if use_slow_inter is not None:
            new_cfg.use_slow_inter = bool(use_slow_inter)
        if use_scoral is not None:
            new_cfg.use_scoral = bool(use_scoral)
        if use_east_fls is not None:
            new_cfg.use_east_fls = bool(use_east_fls)

        clone = FastSlowModel(
            arch_name=self.arch_name,
            config=new_cfg,
            pathway_slices=self.pathway_idx,
            device_spec=(self.device_spec if device_spec is None else device_spec),
        )
        clone.source_backbone.load_cpu_dict(self.source_backbone.state_to_cpu_dict())
        clone.combiner.set_prior(self.combiner.prior_bias, self.combiner.prior_w.copy())
        clone.w_global = float(self.prior_w_global)
        clone.prior_w_global = float(self.prior_w_global)
        clone.source_rce = copy.deepcopy(self.source_rce)
        clone.causal_east_rce = OnlineCausalNormalRCE(
            source_rce=clone.source_rce,
            n_components=new_cfg.fls_pca_components,
            quantile=new_cfg.fls_rce_quantile,
        )
        clone.memory.source_bank = list(self.memory.source_bank)
        clone.source_normal_peaks_ = self.source_normal_peaks_.copy()
        clone.source_normal_mean_ = float(self.source_normal_mean_)
        clone.source_normal_std_ = float(self.source_normal_std_)
        clone.source_fls_onsets_ = dict(self.source_fls_onsets_)
        clone._source_fitted = bool(self._source_fitted)
        return clone


def build_fast_slow_model(
    arch_name: str = "phys_ebm",
    *,
    config: Optional[FastSlowConfig] = None,
    pathway_slices: Optional[Mapping[str, slice | Sequence[int]]] = None,
    device_spec: Optional[Any] = None,
    use_fast_intra: Optional[bool] = None,
    use_slow_inter: Optional[bool] = None,
) -> FastSlowModel:
    """Factory helper for Arch-1 ('phys_gam'), Arch-2 ('causal_phys_net'), Arch-3 ('phys_ebm')."""
    return FastSlowModel(
        arch_name=arch_name,
        config=config,
        pathway_slices=pathway_slices,
        device_spec=device_spec,
        use_fast_intra=use_fast_intra,
        use_slow_inter=use_slow_inter,
    )


__all__ = [
    "ARCH_ALIASES",
    "DEFAULT_PATHWAY_SLICES",
    "N_COMBINER_WEIGHTS",
    "N_FEATURES_DEFAULT",
    "N_PAIRWISE",
    "N_PATHWAYS",
    "PAIRWISE_INDEX_PAIRS",
    "PATHWAY_NAMES",
    "CLSDualMemory",
    "CausalPhysNetBackbone",
    "FastIntraShotModule",
    "FastSlowConfig",
    "FastSlowModel",
    "FullSCoralAligner",
    "NormalStatePCARCE",
    "OOFScorer",
    "OnlineCausalNormalRCE",
    "PathwayRiskOutput",
    "PhysEBMBackbone",
    "PhysGAMBackbone",
    "ShotWitnessRecord",
    "SlowRLSCombiner",
    "ZhongDensityRatioWeighter",
    "build_fast_slow_model",
    "canonical_arch_name",
    "compute_fls_onsets",
    "estimate_east_precursor_onset",
    "estimate_target_precursor_onset",
    "mine_shot_witnesses",
]

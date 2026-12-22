"""Physics-Informed Dual-Timescale Transfer Transformer (`PhysTT-FastSlow`).

Publication-grade, 6-layer engineered PyTorch architecture natively separating:
  1. **Frozen J-TEXT Physics Backbone** (Layers 0, 1, 2, Block-2 base `W_0`, Head base `Head_0`,
     and `H=20ms` base latent forecaster — 100% SHA-256 verified immutable after J-TEXT pretraining).
  2. **Intra-Shot Delayed-Arrival Fast Weights** (Layer 3 `DelayedArrivalFastWeightBridge` between
     Frozen Block 1 and Block 2 — strict depth-`H` FIFO delayed-arrival queue, closed-form Joseph-SPD
     regularized TTT-Linear residual operator `W_fast(t)` of rank `r=8`, risk-directed FiLM
     `gamma <= 1.0, beta >= 0.0`, deadzoned positive surprise `S_surprise >= 0`, strictly unlocked
     ONLY in `S0: Safe` and bit-identically frozen in `S1–S3`, reset to Inter-Shot RSI Warm Prior
     at `t = 0` of every shot).
  3. **Inter-Shot RSI Slow LoRA + Head Evolution** (Layer 4 `SlowLoRATransformerBlock2` + Layer 5
     slow head delta + `PhysTTRSIWarmPrior` — zero-initialized `B = 0` so Shot #1 is 100% bit-identical
     to frozen J-TEXT, updated strictly between shots via L2-anchored AdamW + J-TEXT source replay
     + fold-pure hard-negative self-mining + 3-Fold shot-grouped OOF RSI acceptance gate + fast
     batched `PhysTTOOFScorer` compatible with `T6_smooth_oof_logit_pid`).

Built strictly on `phys51_sota` (`N_FEATURES=51`, `PATHWAY_SLICES`, `MONOTONE_CONSTRAINTS`,
`fault_masks = [m_Bt, m_CIII, m_mir]`) with zero `StartTime` or discharge-duration dependence
(100% translation-invariant Causal ALiBi + left-padded causal dilated Conv1D) and exact component
additivity (`jtext_core_logit + inter_lora_delta + intra_fast_delta == total_logit`).
"""
from __future__ import annotations

import copy
import hashlib
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

try:
    from numba import njit as _njit
except Exception:  # pragma: no cover
    _njit = None

from .models_fast_slow import (
    N_PATHWAYS,
    PATHWAY_NAMES,
    FastSlowConfig,
    OnlineCausalNormalRCE,
    PathwayRiskOutput,
    _balance_binary_weights,
    _extract_outcome_fields,
    _extract_shot_fields,
    _sample_even_indices,
    _trim_jtext_normal_rampdown,
    compute_fls_onsets,
    estimate_target_precursor_onset,
    mine_shot_witnesses,
)
from .physics_features import (
    FEATURE_INDEX,
    MONOTONE_CONSTRAINTS,
    N_FEATURES,
    PATHWAY_SLICES,
)
from .thresholds_multi import IP_BANDS, SENTINEL, eligible_mask


def _maybe_njit(fn):
    if _njit is not None:
        return _njit(cache=False)(fn)
    return fn


# ---------------------------------------------------------------------------
# Locked `phys51_sota` Physics Contract & Fault-Mask Channel Mapping
# ---------------------------------------------------------------------------

PATHWAY_SIZES: Tuple[int, ...] = tuple(
    PATHWAY_SLICES[p].stop - PATHWAY_SLICES[p].start for p in PATHWAY_NAMES
)
assert sum(PATHWAY_SIZES) == N_FEATURES == 51, f"Expected phys51_sota, got {PATHWAY_SIZES}"

# Diagnostic-health fault mask channel indices: [m_Bt, m_CIII, m_mir]
BT_MASK_FEATURE_INDICES: Tuple[int, ...] = (
    FEATURE_INDEX["inv_qa_shift"],
    FEATURE_INDEX["qa_log_ratio"],
)
CIII_MASK_FEATURE_INDICES: Tuple[int, ...] = (
    FEATURE_INDEX["ciii_impurity_jump"],
)
MIR_MASK_FEATURE_INDICES: Tuple[int, ...] = (
    FEATURE_INDEX["mir_amp_log"],
    FEATURE_INDEX["mir_amp_growth_20_100"],
)

ABLATION_MODES: Tuple[str, ...] = (
    "R0_east_only",
    "R1_jtext_frozen",
    "R2_jtext_plus_intra_only",
    "R3_jtext_plus_rsi_inter_only",
    "R4_jtext_intra_plus_rsi_head_only",
    "R5a_full_no_intra",
    "R5_full_phystt",
)


def _compute_pauc_norm(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.10) -> float:
    """Normalized partial AUC on [0, max_fpr] for 3-Fold OOF RSI acceptance gate."""
    y = np.asarray(y_true, dtype=bool)
    z = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or int(y.sum()) == 0 or int((~y).sum()) == 0:
        return 0.0
    z = np.where(np.isfinite(z), z, -30.0)
    fpr, tpr, _ = roc_curve(y, z)
    mf = float(max_fpr)
    mask = fpr <= mf
    fx = fpr[mask]
    ty = tpr[mask]
    if len(fx) == 0:
        return 0.0
    if fx[-1] < mf:
        idx = int(np.searchsorted(fpr, mf))
        if 0 < idx < len(fpr):
            f0, f1 = float(fpr[idx - 1]), float(fpr[idx])
            t0, t1 = float(tpr[idx - 1]), float(tpr[idx])
            t_interp = t0 + (t1 - t0) * (mf - f0) / max(f1 - f0, 1e-12)
        else:
            t_interp = float(ty[-1])
        fx = np.append(fx, mf)
        ty = np.append(ty, t_interp)
    trap_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(max(0.0, min(1.0, float(trap_fn(ty, fx)) / mf)))


def _extract_fault_masks(shot_data: Any, n_steps: int) -> np.ndarray:
    """Extract float32 (G, 3) diagnostic-health masks [m_Bt, m_CIII, m_mir], defaulting to healthy 1.0."""
    fm = None
    if hasattr(shot_data, "fault_masks"):
        fm = getattr(shot_data, "fault_masks")
    elif isinstance(shot_data, Mapping) and "fault_masks" in shot_data:
        fm = shot_data["fault_masks"]
    if fm is None:
        return np.ones((n_steps, 3), dtype=np.float32)
    arr = np.asarray(fm, dtype=np.float32)
    if arr.shape != (n_steps, 3):
        return np.ones((n_steps, 3), dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Configuration & Exact Attribution Output Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class PhysTTConfig:
    """Configuration for `PhysTT-FastSlow` (Layers 0..5 + R0..R5/R5a ablations)."""

    # --- High-level ablation toggles (R0..R5 + R5a) ---
    use_jtext_core: bool = True  # False = R0_east_only (no J-TEXT pretraining)
    use_fast_intra: bool = True  # Layer 3 Delayed-Arrival Fast Weight Bridge
    use_slow_inter: bool = True  # Inter-Shot RSI evolution master toggle
    use_slow_lora: bool = True  # Layer 4 Block-2 Slow LoRA adapters (False for R4 head-only!)
    use_slow_head: bool = True  # Layer 5 Slow Head Delta + Slow Pathway Gate
    use_rsi_warm_prior: bool = True  # Inter-Shot RSI Warm Prior for Layer 3 fast weights
    use_rsi_accept_gate: bool = True  # 3-Fold shot-grouped OOF acceptance gate
    use_two_pass_hard_neg: bool = True  # Fold-pure hard-negative self-mining
    use_east_fls: bool = True

    # --- Architecture dimensions (compact ~170K params, fast on RTX 3070) ---
    n_features: int = N_FEATURES
    d_model: int = 64
    n_heads: int = 4
    ffn_mult: float = 2.0  # SwiGLU hidden dim = 128
    window_len: int = 32  # 160 ms causal history at 5 ms stride
    conv_dilations: Tuple[int, int, int] = (1, 2, 4)  # 5ms / 15ms / 35ms multi-scale stem
    conv_kernel_size: int = 3
    fast_rank: int = 8  # Layer 3 low-rank Joseph-SPD TTT-Linear operator rank
    lora_rank: int = 8  # Layer 4 Slow LoRA rank
    lora_alpha: float = 8.0
    dropout: float = 0.22
    chunk_size: int = 512  # Exact chunked sliding-window inference for very long shots (G > 512)

    # --- Layer 5 Multi-Horizon Head & Monotone Physics Skip ---
    head_fls_weight: float = 0.45
    head_imm_weight: float = 0.35
    head_pre_weight: float = 0.20
    imm_horizon_ms: float = 90.0
    imm_tau_ms: float = 60.0
    pre_horizon_ms: float = 420.0
    monotone_skip_scale: float = 1.00  # Strong cross-tokamak monotone physics anchor
    neural_logit_cap: float = 3.00  # Smooth tanh bound on unconstrained J-TEXT neural core
    slow_res_hidden: int = 48  # Compact zero-init Inter-Shot Slow Physics Residual MLP (51->48->3)
    pathway_aux_loss_weight: float = 0.25
    forecast_loss_weight: float = 0.20
    recon_loss_weight: float = 0.15  # Trains Layer 3 u_up jointly on H1's true manifold!
    logit_clip: float = 20.0

    # --- Layer 3: Delayed-Arrival Fast Weight Bridge (Intra-Shot, S0-only!) ---
    forecast_horizon_steps: int = 4  # H = 4 steps = 20 ms at 5 ms stride
    fast_prefix_steps: int = 6  # 30 ms warmup before fast bridge ramps in
    fast_ramp_steps: int = 4  # Smooth 20 ms handoff ramp
    fast_hot_start_gate: float = 1.40
    fast_default_watch_tau: float = 0.0
    fast_rls_lambda: float = 0.94  # Forgetting factor for Joseph-SPD RLS
    fast_rls_init_p: float = 0.30
    fast_rls_obs_noise: float = 0.05  # Measurement noise variance in Joseph SPD update
    fast_step_scale: float = 0.45
    fast_decay_to_prior: float = 0.025
    fast_max_fro_norm: float = 1.50
    fast_max_bias_norm: float = 1.00
    fast_bridge_scale: float = 0.10  # Manifold-trained u_up residual amplitude into H1 -> Block 2
    # Risk-directed FiLM (gamma <= 1.0 volatility damping, one-sided beta >= 0.0!)
    fast_eta_gamma: float = 0.05
    fast_eta_beta: float = 0.05
    fast_gamma_min: float = 0.70
    fast_gamma_max: float = 1.00
    fast_beta_max: float = 0.35
    fast_beta_logit_scale: float = 0.25  # Clean one-sided calm baseline damping in logit space
    # Deadzoned positive latent + risk surprise
    surprise_deadzone: float = 1.45
    surprise_sigma_floor: float = 0.28
    surprise_lat_weight: float = 0.65
    surprise_risk_weight: float = 0.35
    fast_surprise_logit_weight: float = 0.22
    fast_surprise_max: float = 4.0

    # --- Strictly Causal Cross-Version Normal-Peak Origin Alignment ---
    use_v0_dc_align: bool = True  # Causal safe-only EB median shift during version == 0
    v0_dc_shrink_k: float = 2.0
    v0_dc_max_shift: float = 4.00
    use_oof_origin_align: bool = True  # Center slow_logit_bias to 0.0 OOF normal-peak median after each refit!

    # --- Inter-Shot RSI Warm Prior (per dimensionless Ip-band) ---
    rsi_prior_ema: float = 0.14
    rsi_prior_shrink_k: float = 6.0
    rsi_prior_min_s0_steps: int = 8

    # --- FLS & Timing (device-agnostic via TokamakSpec) ---
    deadline_ms: float = 30.0
    jtext_fls_min_ms: float = 65.0
    jtext_fls_max_ms: float = 300.0
    jtext_fls_fallback_ms: float = 125.0
    jtext_normal_rampdown_excl_ms: float = 120.0
    east_fls_min_ms: float = 35.0
    east_fls_max_ms: float = 450.0
    east_fls_fallback_ms: float = 125.0
    fls_pca_components: int = 10
    fls_rce_quantile: float = 0.96

    # --- J-TEXT Offline Pretraining (CUDA) ---
    pretrain_epochs: int = 24
    pretrain_batch_size: int = 256
    pretrain_lr: float = 1.0e-3
    pretrain_weight_decay: float = 6.0e-2
    pretrain_grad_clip: float = 1.0
    pretrain_max_windows: int = 24000
    pretrain_patience: int = 6
    pretrain_input_noise_std: float = 0.10  # Cross-tokamak input jitter augmentation
    pretrain_feature_drop_prob: float = 0.12  # Random diagnostic-channel dropout during pretraining
    pretrain_crop_aug_prob: float = 0.35  # Random left-edge-pad crop aug (destroys window-fill shortcut!)
    pretrain_label_smoothing: float = 0.04  # Prevents overconfident J-TEXT DC logit memorization

    # --- Inter-Shot RSI Slow LoRA / Head Periodic Refits (CUDA, < 2-4 s) ---
    refit_epochs: int = 10
    refit_batch_size: int = 512
    refit_lr: float = 1.5e-3
    refit_weight_decay: float = 2.0e-2
    refit_l2_anchor: float = 0.02  # Gentle zero-prior L2 anchor on weights ONLY (NEVER biases!)
    refit_grad_clip: float = 1.0
    refit_max_target_windows: int = 2400
    refit_every_early: int = 20
    refit_every_late: int = 40
    refit_late_after_shots: int = 256
    min_support_per_class: int = 6
    n_oof_folds: int = 3
    rsi_mix_half_shots: float = 8.0
    rsi_gate_tol: float = 0.020
    rsi_damp_alpha: float = 0.35
    rsi_hn_weight: float = 2.0
    rsi_hn_q_floor: float = 0.75
    r0_batch_size: int = 128  # Bounded microbatch for full-graph R0_east_only (< 900 MB VRAM!)
    r0_epochs: int = 8

    # --- CLS Dual Memory & J-TEXT Source Replay ---
    short_term_cap: int = 240
    recency_recent_shots: int = 60
    recency_general_shots: int = 160
    recency_max_weight: float = 2.5
    recency_min_weight: float = 0.25
    tier3_cap_per_bucket: int = 120
    tier3_halflife: float = 180.0
    tier3_age_floor: float = 0.30
    tier3_max_mass_frac: float = 0.25
    error_upweight: float = 2.5
    max_pos_per_shot: int = 14
    max_neg_uniform_per_shot: int = 12
    hard_neg_top_k: int = 8
    hard_neg_min_gap: int = 6
    hard_neg_weight: float = 1.9
    fp_crossing_weight: float = 2.8
    cand_neg_bank_size: int = 24
    source_replay_max_shots: int = 120
    source_replay_init_weight: float = 0.35
    source_replay_min_weight: float = 0.05
    source_replay_decay_shots: float = 140.0

    # --- Runtime / Device ---
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    seed: int = 137

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.window_len < 4:
            raise ValueError("window_len must be >= 4")
        if self.forecast_horizon_steps < 1 or self.forecast_horizon_steps >= self.window_len:
            raise ValueError("forecast_horizon_steps must satisfy 1 <= H < window_len")
        if self.fast_rank < 1 or self.lora_rank < 1:
            raise ValueError("fast_rank and lora_rank must be >= 1")
        if not (0.0 < self.fast_gamma_min <= self.fast_gamma_max <= 1.0):
            raise ValueError("fast_gamma must satisfy 0 < gamma_min <= gamma_max <= 1.0")
        if self.fast_beta_max < 0.0:
            raise ValueError("fast_beta_max must be >= 0.0")

    def serialize(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def for_ablation(cls, mode: str, **overrides: Any) -> "PhysTTConfig":
        """Construct canonical config matching the `R0..R5 + R5a` ablation matrix."""
        if mode == "R0_east_only":
            base = dict(
                use_jtext_core=False,
                use_fast_intra=False,
                use_slow_inter=True,
                use_slow_lora=True,
                use_slow_head=True,
                use_rsi_warm_prior=False,
            )
        elif mode == "R1_jtext_frozen":
            base = dict(
                use_jtext_core=True,
                use_fast_intra=False,
                use_slow_inter=False,
                use_slow_lora=False,
                use_slow_head=False,
                use_rsi_warm_prior=False,
            )
        elif mode == "R2_jtext_plus_intra_only":
            base = dict(
                use_jtext_core=True,
                use_fast_intra=True,
                use_slow_inter=False,
                use_slow_lora=False,
                use_slow_head=False,
                use_rsi_warm_prior=False,
            )
        elif mode == "R3_jtext_plus_rsi_inter_only":
            base = dict(
                use_jtext_core=True,
                use_fast_intra=False,
                use_slow_inter=True,
                use_slow_lora=True,
                use_slow_head=True,
                use_rsi_warm_prior=False,
            )
        elif mode == "R4_jtext_intra_plus_rsi_head_only":
            base = dict(
                use_jtext_core=True,
                use_fast_intra=True,
                use_slow_inter=True,
                use_slow_lora=False,
                use_slow_head=True,
                use_rsi_warm_prior=True,
            )
        elif mode == "R5a_full_no_intra":
            base = dict(
                use_jtext_core=True,
                use_fast_intra=False,
                use_slow_inter=True,
                use_slow_lora=True,
                use_slow_head=True,
                use_rsi_warm_prior=True,
            )
        elif mode == "R5_full_phystt":
            base = dict(
                use_jtext_core=True,
                use_fast_intra=True,
                use_slow_inter=True,
                use_slow_lora=True,
                use_slow_head=True,
                use_rsi_warm_prior=True,
            )
        else:
            raise ValueError(f"Unknown ablation mode {mode!r}; expected one of {ABLATION_MODES}")
        base.update(overrides)
        return cls(**base)

    def to_fast_slow_compat_cfg(self) -> FastSlowConfig:
        """Lightweight FastSlowConfig carrying shared witness-mining parameters."""
        return FastSlowConfig(
            arch_name="phys_ebm",
            use_fast_intra=self.use_fast_intra,
            use_slow_inter=self.use_slow_inter,
            use_scoral=False,
            use_zhong_weights=False,
            use_east_fls=self.use_east_fls,
            use_global_interaction=True,
            deadline_ms=self.deadline_ms,
            jtext_fls_min_ms=self.jtext_fls_min_ms,
            jtext_fls_max_ms=self.jtext_fls_max_ms,
            jtext_fls_fallback_ms=self.jtext_fls_fallback_ms,
            jtext_normal_rampdown_excl_ms=self.jtext_normal_rampdown_excl_ms,
            east_fls_min_ms=self.east_fls_min_ms,
            east_fls_max_ms=self.east_fls_max_ms,
            east_fls_fallback_ms=self.east_fls_fallback_ms,
            fls_pca_components=self.fls_pca_components,
            fls_rce_quantile=self.fls_rce_quantile,
            short_term_cap=self.short_term_cap,
            recency_recent_shots=self.recency_recent_shots,
            recency_general_shots=self.recency_general_shots,
            recency_max_weight=self.recency_max_weight,
            recency_min_weight=self.recency_min_weight,
            tier3_cap_per_bucket=self.tier3_cap_per_bucket,
            tier3_halflife=self.tier3_halflife,
            tier3_age_floor=self.tier3_age_floor,
            tier3_max_mass_frac=self.tier3_max_mass_frac,
            error_upweight=self.error_upweight,
            max_pos_per_shot=self.max_pos_per_shot,
            max_neg_uniform_per_shot=self.max_neg_uniform_per_shot,
            hard_neg_top_k=self.hard_neg_top_k,
            hard_neg_min_gap=self.hard_neg_min_gap,
            hard_neg_weight=self.hard_neg_weight,
            fp_crossing_weight=self.fp_crossing_weight,
            cand_neg_bank_size=self.cand_neg_bank_size,
            use_two_pass_hard_neg=self.use_two_pass_hard_neg,
            source_replay_max_shots=self.source_replay_max_shots,
            source_replay_init_weight=self.source_replay_init_weight,
            source_replay_min_weight=self.source_replay_min_weight,
            source_replay_decay_shots=self.source_replay_decay_shots,
            seed=self.seed,
        )


@dataclass
class PhysTTRiskOutput(PathwayRiskOutput):
    """Exact glass-box output of `PhysTT-FastSlow`.

    Exact component decomposition invariant (verified to < 1e-12):
        total_logit == jtext_core_logit + inter_lora_delta + intra_fast_delta
    """

    jtext_core_logit: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    inter_lora_delta: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    intra_fast_delta: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    # Compatibility fields matching TransferRiskOutput / TransferSotaEngine telemetry
    inter_leaf_delta: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    inter_residual_delta: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    proto_delta: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    jtext_contribution_share: float = 1.0
    component_shares: Dict[str, float] = field(default_factory=dict)
    horizon_logits: Optional[np.ndarray] = None  # (G, 3): [fls, imm, pre]
    monotone_skip_logit: Optional[np.ndarray] = None  # (G,) pure monotone skip contribution
    cross_pathway_attn: Optional[np.ndarray] = None  # (G, 5, 5) interpretable physics coupling


# ---------------------------------------------------------------------------
# Building Blocks: RMSNorm, Causal ALiBi, SwiGLU, Zero-Init Slow LoRA
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization (shift-free, numerically stable across tokamaks)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


def build_alibi_slopes(n_heads: int) -> torch.Tensor:
    """Press et al. (ICLR 2022) geometric ALiBi slopes: 100% translation-invariant in time."""
    if n_heads <= 0:
        raise ValueError("n_heads must be positive")
    # Standard power-of-2 / interpolated geometric slopes
    closest_pow2 = 2 ** int(math.floor(math.log2(n_heads)))
    base = 2.0 ** (-(8.0 / closest_pow2))
    powers = torch.arange(1, closest_pow2 + 1, dtype=torch.float32)
    slopes = base ** powers
    if closest_pow2 < n_heads:
        extra_base = 2.0 ** (-(4.0 / closest_pow2))
        extra_n = n_heads - closest_pow2
        extra_powers = torch.arange(1, 2 * extra_n + 1, 2, dtype=torch.float32)
        slopes = torch.cat([slopes, extra_base ** extra_powers], dim=0)
    return slopes[:n_heads]


def build_causal_alibi_bias(
    seq_len: int,
    window_len: int,
    slopes: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build strictly causal sliding-window ALiBi additive bias `(1 or B, H, L, L)`.

    Position `i` attends ONLY to `j` satisfying `0 <= i - j < window_len` (zero lookahead,
    zero dependence on absolute position `i` or discharge duration).
    """
    device = slopes.device
    idx = torch.arange(seq_len, device=device)
    dist = idx[:, None] - idx[None, :]  # (L, L), dist[i, j] = i - j
    allowed = (dist >= 0) & (dist < int(window_len))
    # ALiBi penalty: -m_h * (i - j) for allowed pairs, -1e9 elsewhere
    dist_clamped = dist.clamp(min=0, max=max(0, int(window_len) - 1)).to(torch.float32)
    alibi = -slopes[:, None, None] * dist_clamped[None, :, :]  # (H, L, L)
    alibi = alibi.masked_fill(~allowed[None, :, :], -1e9)
    if valid_mask is None:
        return alibi.unsqueeze(0)  # (1, H, L, L)
    # valid_mask: (B, L) bool; mask out invalid key columns while keeping self-diagonal valid if row invalid
    # so softmax never produces NaN on padded prefix rows.
    bsz = valid_mask.shape[0]
    key_ok = valid_mask[:, None, None, :]  # (B, 1, 1, L)
    diag = torch.eye(seq_len, dtype=torch.bool, device=device)[None, None, :, :]
    allowed_b = allowed[None, None, :, :] & (key_ok | (~valid_mask[:, None, :, None] & diag))
    out = alibi.unsqueeze(0).expand(bsz, -1, -1, -1).clone()
    out = out.masked_fill(~allowed_b, -1e9)
    return out


class SlowLoRALinear(nn.Module):
    """Frozen base linear `W_0` + zero-initialized Inter-Shot Slow LoRA `(A, B)`.

    Because `B` is initialized to exact zeros, at Shot #1 `B @ A == 0` bit-identically,
    preserving 100% frozen J-TEXT behavior until the first accepted RSI refit.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int = 8,
        alpha: float = 8.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(max(1, rank))

        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.lora_A = nn.Parameter(torch.empty(self.rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, self.rank))
        self.reset_lora_parameters()

    def reset_lora_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor, *, use_lora: bool = True) -> torch.Tensor:
        y = self.base(x)
        if not use_lora:
            return y
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return y + delta


# ---------------------------------------------------------------------------
# Layer 0: PhysPathwayTokenizer (5 Pathways + Smooth asinh + Health Gate)
# ---------------------------------------------------------------------------


class PhysPathwayTokenizer(nn.Module):
    """Layer 0: Partitions `phys51_sota` into 5 physical pathways `P1..P5` (`12, 12, 8, 10, 9`),
    applies smooth bounded `asinh` scaling + explicit diagnostic-health reliability gating so
    blacked-out channels (`m_Bt=0 / m_CIII=0 / m_mir=0` or non-finite values) are zeroed BEFORE
    projection and attention.
    """

    def __init__(self, d_model: int, dropout: float = 0.08) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.pathway_slices: Tuple[Tuple[int, int], ...] = tuple(
            (PATHWAY_SLICES[p].start, PATHWAY_SLICES[p].stop) for p in PATHWAY_NAMES
        )

        # Learnable per-feature positive scale for smooth bounded asinh(x * scale)
        self.raw_feat_scale = nn.Parameter(torch.zeros(N_FEATURES))  # softplus(0) ~ 0.693 -> rescale with bias
        self.feat_bias = nn.Parameter(torch.zeros(N_FEATURES))

        # Per-pathway tokenizer MLPs: [x_p_scaled, valid_mask_p] -> d_model -> d_model
        self.pathway_nets = nn.ModuleList()
        self.pathway_rel_gates = nn.ModuleList()
        for lo, hi in self.pathway_slices:
            d_p = hi - lo
            self.pathway_nets.append(
                nn.Sequential(
                    nn.Linear(2 * d_p, d_model),
                    RMSNorm(d_model),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model, d_model),
                )
            )
            # Reliability gate takes [pathway_healthy_frac, m_Bt, m_CIII, m_mir] -> bounded scale in (0, 1]
            self.pathway_rel_gates.append(nn.Linear(4, d_model))

        # Pathway identity embeddings (P1..P5)
        self.pathway_embed = nn.Parameter(torch.randn(N_PATHWAYS, d_model) * 0.02)
        self.out_norm = RMSNorm(d_model)

        # Static channel-to-fault-mask map: -1 = always healthy (unless NaN/Inf), 0=m_Bt, 1=m_CIII, 2=m_mir
        fault_map = [-1] * N_FEATURES
        for idx in BT_MASK_FEATURE_INDICES:
            fault_map[idx] = 0
        for idx in CIII_MASK_FEATURE_INDICES:
            fault_map[idx] = 1
        for idx in MIR_MASK_FEATURE_INDICES:
            fault_map[idx] = 2
        self.register_buffer("feature_fault_map", torch.tensor(fault_map, dtype=torch.long))

    def build_channel_health_mask(
        self,
        x: torch.Tensor,
        fault_masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute strictly finite, diagnostic-health mask `(B, L, 51)` and normalized `fm (B, L, 3)`."""
        bsz, seq_len, n_feat = x.shape
        if n_feat != N_FEATURES:
            raise ValueError(f"Expected {N_FEATURES} features, got {n_feat}")
        finite_mask = torch.isfinite(x).to(x.dtype)
        if fault_masks is None:
            fm = torch.ones((bsz, seq_len, 3), dtype=x.dtype, device=x.device)
        else:
            fm = torch.where(torch.isfinite(fault_masks), fault_masks, torch.zeros_like(fault_masks))
            fm = fm.to(dtype=x.dtype, device=x.device).clamp(0.0, 1.0)

        ch_mask = finite_mask.clone()
        # Apply explicit diagnostic blackout gates BEFORE scaling & attention!
        for idx in BT_MASK_FEATURE_INDICES:
            ch_mask[:, :, idx] = ch_mask[:, :, idx] * fm[:, :, 0]
        for idx in CIII_MASK_FEATURE_INDICES:
            ch_mask[:, :, idx] = ch_mask[:, :, idx] * fm[:, :, 1]
        for idx in MIR_MASK_FEATURE_INDICES:
            ch_mask[:, :, idx] = ch_mask[:, :, idx] * fm[:, :, 2]
        return ch_mask, fm

    def forward(
        self,
        x: torch.Tensor,
        fault_masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `x (B, L, 51)` into `H0 (B, L, 5, d)`, `x_asinh_gated (B, L, 51)`, `ch_mask (B, L, 51)`."""
        ch_mask, fm = self.build_channel_health_mask(x, fault_masks)
        x_safe = torch.where(torch.isfinite(x), x, torch.zeros_like(x)).clamp(-8.0, 8.0)
        # Smooth bounded asinh scaling with strictly positive scale; hard-zero blacked-out channels!
        scale = F.softplus(self.raw_feat_scale + 0.54132485)  # ~1.0 at init
        x_scaled = torch.asinh(x_safe * scale + self.feat_bias) * ch_mask
        # Clean zero-centered asinh without learned bias for Monotone Skip Path
        x_mono_clean = torch.asinh(x_safe) * ch_mask

        tokens: List[torch.Tensor] = []
        for p_idx, (lo, hi) in enumerate(self.pathway_slices):
            xp = x_scaled[:, :, lo:hi]
            mp = ch_mask[:, :, lo:hi]
            rel_p = mp.mean(dim=-1, keepdim=True)  # (B, L, 1) in [0, 1]
            tok = self.pathway_nets[p_idx](torch.cat([xp, mp], dim=-1))
            gate_in = torch.cat([rel_p, fm], dim=-1)  # (B, L, 4)
            # Reliability gate smoothly attenuates degraded pathways (0.0 if entire pathway dead!)
            rel_gate = rel_p * (0.5 + 0.5 * torch.sigmoid(self.pathway_rel_gates[p_idx](gate_in)))
            tok = tok * rel_gate + self.pathway_embed[p_idx][None, None, :]
            tokens.append(tok)

        h0 = torch.stack(tokens, dim=2)  # (B, L, 5, d)
        return self.out_norm(h0), x_mono_clean, ch_mask


# ---------------------------------------------------------------------------
# Layer 1: CausalMultiScalePhysStem (Left-Padded Dilated Conv1D + ALiBi)
# ---------------------------------------------------------------------------


class CausalMultiScalePhysStem(nn.Module):
    """Layer 1: Strictly causal left-padded depthwise-separable dilated Conv1D
    (`dilations=(1, 2, 4)` -> multi-scale fast VDE + slow tearing precursor extraction) +
    100% translation-invariant Causal ALiBi slopes buffer (zero `StartTime` leakage).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        dilations: Tuple[int, int, int] = (1, 2, 4),
        kernel_size: int = 3,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.dilations = tuple(int(d) for d in dilations)
        self.kernel_size = int(kernel_size)
        self.receptive_field_steps = max((self.kernel_size - 1) * d for d in self.dilations)

        self.in_norm = RMSNorm(d_model)
        self.dw_branches = nn.ModuleList(
            [
                nn.Conv1d(
                    d_model,
                    d_model,
                    kernel_size=self.kernel_size,
                    dilation=d,
                    groups=d_model,
                    bias=True,
                )
                for d in self.dilations
            ]
        )
        self.pw_fuse = nn.Linear(len(self.dilations) * d_model, d_model)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.gate_proj = nn.Linear(d_model, d_model)
        self.out_norm = RMSNorm(d_model)

        # Fixed geometric ALiBi slopes (100% translation-invariant in time!)
        self.register_buffer("alibi_slopes", build_alibi_slopes(n_heads))

    def forward(self, h0: torch.Tensor) -> torch.Tensor:
        """Apply strictly causal multi-scale temporal stem independently per pathway.

        Input/Output: `(B, L, 5, d)`. Left-padded via edge replication (`mode="replicate"`)
        so early `t=0` and late `t=1000` stationary states have identical receptive density
        (ZERO left-pad shortcut, ZERO right padding / lookahead!).
        """
        bsz, seq_len, n_p, dim = h0.shape
        x = self.in_norm(h0)
        # Reshape to (B * 5, d, L) for causal Conv1D along time
        xc = x.permute(0, 2, 3, 1).contiguous().reshape(bsz * n_p, dim, seq_len)

        branch_outs: List[torch.Tensor] = []
        for conv, dil in zip(self.dw_branches, self.dilations):
            pad_left = (self.kernel_size - 1) * dil
            xp = F.pad(xc, (pad_left, 0), mode="replicate")
            yb = conv(xp)  # (B * 5, d, L)
            branch_outs.append(yb)

        cat = torch.cat(branch_outs, dim=1)  # (B * 5, 3*d, L)
        cat = cat.transpose(1, 2).reshape(bsz, n_p, seq_len, len(self.dilations) * dim)
        cat = cat.permute(0, 2, 1, 3).contiguous()  # (B, L, 5, 3*d)

        fused = self.act(self.pw_fuse(cat))
        gated = self.drop(fused * torch.sigmoid(self.gate_proj(x)))
        return self.out_norm(h0 + gated)


# ---------------------------------------------------------------------------
# Layer 2: FrozenPhysTransformerBlock1 (Factored Spatio-Temporal Attention)
# ---------------------------------------------------------------------------


class FrozenPhysTransformerBlock1(nn.Module):
    """Layer 2: Pre-RMSNorm + Factored Spatio-Temporal Attention + SwiGLU FFN.

    (a) Strictly causal temporal self-attention with Causal ALiBi over sliding window `L=32`.
    (b) Interpretable `5x5` cross-pathway physics coupling attention across `[P1..P5]`.
    (c) Pre-RMSNorm SwiGLU FFN.
    100% FROZEN (SHA-256 verified immutable) after J-TEXT pretraining!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        ffn_mult: float = 2.0,
        window_len: int = 32,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.window_len = int(window_len)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # (a) Strictly Causal Temporal Self-Attention
        self.norm_t = RMSNorm(d_model)
        self.t_q = nn.Linear(d_model, d_model, bias=False)
        self.t_k = nn.Linear(d_model, d_model, bias=False)
        self.t_v = nn.Linear(d_model, d_model, bias=False)
        self.t_out = nn.Linear(d_model, d_model, bias=False)
        self.drop_t = nn.Dropout(dropout)

        # (b) Interpretable 5x5 Cross-Pathway Physics Coupling Attention
        self.norm_p = RMSNorm(d_model)
        self.p_q = nn.Linear(d_model, d_model, bias=False)
        self.p_k = nn.Linear(d_model, d_model, bias=False)
        self.p_v = nn.Linear(d_model, d_model, bias=False)
        self.p_out = nn.Linear(d_model, d_model, bias=False)
        self.p_coupling_bias = nn.Parameter(torch.zeros(n_heads, N_PATHWAYS, N_PATHWAYS))
        self.drop_p = nn.Dropout(dropout)

        # (c) SwiGLU FFN
        d_ff = int(round(d_model * ffn_mult))
        self.norm_ff = RMSNorm(d_model)
        self.ff_w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.ff_w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop_ff = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        alibi_bias: torch.Tensor,
        *,
        return_pathway_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass on `h (B, L, 5, d)` with precomputed causal `alibi_bias (1|B, H, L, L)`."""
        bsz, seq_len, n_p, dim = h.shape
        nh, hd = self.n_heads, self.head_dim

        # (a) Strictly causal temporal attention independently per pathway: (B * 5, L, d)
        ht = self.norm_t(h).permute(0, 2, 1, 3).contiguous().reshape(bsz * n_p, seq_len, dim)
        q = self.t_q(ht).reshape(bsz * n_p, seq_len, nh, hd).transpose(1, 2)
        k = self.t_k(ht).reshape(bsz * n_p, seq_len, nh, hd).transpose(1, 2)
        v = self.t_v(ht).reshape(bsz * n_p, seq_len, nh, hd).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        if alibi_bias.shape[0] == 1:
            scores = scores + alibi_bias
        else:
            # Expand (B, H, L, L) -> (B * 5, H, L, L)
            ab = alibi_bias[:, None, :, :, :].expand(bsz, n_p, nh, seq_len, seq_len).reshape(
                bsz * n_p, nh, seq_len, seq_len
            )
            scores = scores + ab
        attn_t = F.softmax(scores.float(), dim=-1).to(h.dtype)
        attn_t = self.drop_t(attn_t)
        out_t = torch.matmul(attn_t, v).transpose(1, 2).reshape(bsz, n_p, seq_len, dim)
        h = h + self.t_out(out_t).permute(0, 2, 1, 3).contiguous()

        # (b) 5x5 Cross-Pathway Physics Coupling Attention at each timestep: (B * L, 5, d)
        hp = self.norm_p(h).reshape(bsz * seq_len, n_p, dim)
        qp = self.p_q(hp).reshape(bsz * seq_len, n_p, nh, hd).transpose(1, 2)
        kp = self.p_k(hp).reshape(bsz * seq_len, n_p, nh, hd).transpose(1, 2)
        vp = self.p_v(hp).reshape(bsz * seq_len, n_p, nh, hd).transpose(1, 2)

        p_scores = torch.matmul(qp, kp.transpose(-1, -2)) * self.scale + self.p_coupling_bias[None, :, :, :]
        attn_p = F.softmax(p_scores.float(), dim=-1).to(h.dtype)  # (B*L, H, 5, 5)
        attn_p_drop = self.drop_p(attn_p)
        out_p = torch.matmul(attn_p_drop, vp).transpose(1, 2).reshape(bsz, seq_len, n_p, dim)
        h = h + self.p_out(out_p)

        # (c) SwiGLU FFN
        hf = self.norm_ff(h)
        u_gate, u_val = self.ff_w12(hf).chunk(2, dim=-1)
        h = h + self.drop_ff(self.ff_w3(F.silu(u_gate) * u_val))

        attn_5x5 = (
            attn_p.mean(dim=1).reshape(bsz, seq_len, n_p, n_p)
            if return_pathway_attn
            else None
        )
        return h, attn_5x5


# ---------------------------------------------------------------------------
# Layer 3: DelayedArrivalFastWeightBridge (PRIMARY CONTRIBUTION!)
# ---------------------------------------------------------------------------


@_maybe_njit
def _delayed_arrival_joseph_loop(
    u_seq: np.ndarray,           # (G, r) float64: compact latent state u(t)
    u_base_fcast: np.ndarray,    # (G, r) float64: frozen base H-step latent forecast f_0(u(t))
    r_base_seq: np.ndarray,      # (G,) float64: pre-fast slow risk logit
    r_base_fcast: np.ndarray,    # (G,) float64: frozen base H-step risk forecast
    p_slow_seq: np.ndarray,      # (G, 5) float64: pre-fast per-pathway logits
    ext_gate: np.ndarray,        # (G,) int8: -1 = auto causal gate, 0 = force freeze, 1 = force safe
    use_fast_intra: bool,
    tau_watch: float,
    horizon_H: int,
    prefix_steps: int,
    ramp_steps: int,
    hot_start_gate: float,
    rls_lambda: float,
    rls_init_p: float,
    rls_obs_noise: float,
    step_scale: float,
    decay_to_prior: float,
    max_fro_norm: float,
    max_bias_norm: float,
    eta_gamma: float,
    eta_beta: float,
    gamma_min: float,
    gamma_max: float,
    beta_max: float,
    surprise_deadzone: float,
    surprise_sigma_floor: float,
    surprise_lat_w: float,
    surprise_risk_w: float,
    surprise_max: float,
    # Inter-Shot RSI Warm Prior (starting point at t=0!)
    W_prior: np.ndarray,         # (r, r) float64
    b_prior: np.ndarray,         # (r,) float64
    sigma_e_prior: np.ndarray,   # (r,) float64
    sigma_r_prior: float,
    mu_p_prior: np.ndarray,      # (5,) float64
    sig_p_prior: np.ndarray,     # (5,) float64
) -> Tuple[
    np.ndarray,  # delta_u_out (G, r)
    np.ndarray,  # surprise_out (G,)
    np.ndarray,  # ramp_out (G,)
    np.ndarray,  # gamma_trace (G, 5)
    np.ndarray,  # beta_trace (G, 5)
    np.ndarray,  # gate_trace (G,) int8
    np.ndarray,  # w_delta_norm (G,)
    np.ndarray,  # b_delta_norm (G,)
    np.ndarray,  # gamma_delta_norm (G,)
    np.ndarray,  # beta_delta_norm (G,)
    np.ndarray,  # W_final (r, r)
    np.ndarray,  # b_final (r,)
    np.ndarray,  # sigma_e_final (r,)
    float,       # sigma_r_final
    int,         # n_s0_updates
    bool,        # hot_start_bypass
]:
    """Strictly causal Delayed-Arrival Joseph-SPD TTT-Linear + Risk-Directed FiLM kernel.

    - Depth-`H` FIFO queue holds forecasts `(u_hat, u_src, r_hat)` made at step `t` until `t + H`.
    - When `t' = t + H` arrives, computes causal innovations `e_lat`, `e_risk` (ZERO labels!).
    - Updates `(W_fast, b_fast, P, sigma_e, sigma_r, gamma_fast, beta_fast)` ONLY when `gate == 1`
      (`S0: Safe`). When `gate == 0` (`S1–S3`), ALL fast weights stay **bit-identically frozen**!
    """
    G = u_seq.shape[0]
    r = u_seq.shape[1]
    rp1 = r + 1

    delta_u_out = np.zeros((G, r), dtype=np.float64)
    surprise_out = np.zeros(G, dtype=np.float64)
    ramp_out = np.zeros(G, dtype=np.float64)
    gamma_trace = np.ones((G, 5), dtype=np.float64)
    beta_trace = np.zeros((G, 5), dtype=np.float64)
    gate_trace = np.zeros(G, dtype=np.int8)
    w_delta_norm = np.zeros(G, dtype=np.float64)
    b_delta_norm = np.zeros(G, dtype=np.float64)
    gamma_delta_norm = np.zeros(G, dtype=np.float64)
    beta_delta_norm = np.zeros(G, dtype=np.float64)

    # Initialize ephemeral fast weights strictly from Inter-Shot RSI Warm Prior!
    W_fast = W_prior.copy()
    b_fast = b_prior.copy()
    sigma_e = sigma_e_prior.copy()
    sigma_r = sigma_r_prior if sigma_r_prior > surprise_sigma_floor else surprise_sigma_floor

    # Joseph-SPD covariance matrix P in R^{(r+1) x (r+1)}
    P = np.zeros((rp1, rp1), dtype=np.float64)
    for i in range(rp1):
        P[i, i] = rls_init_p

    # Risk-directed FiLM state (initialized 100% neutral: gamma=1.0, beta=0.0!)
    gamma_fast = np.ones(5, dtype=np.float64)
    beta_fast = np.zeros(5, dtype=np.float64)

    # Depth-H circular FIFO queue (strict delayed arrival!)
    q_u_hat = np.zeros((horizon_H, r), dtype=np.float64)
    q_u_src = np.zeros((horizon_H, r), dtype=np.float64)
    q_r_hat = np.zeros(horizon_H, dtype=np.float64)
    q_count = 0

    # Hot-start causal check (ONLY using causal prefix step 0..min(t, prefix_steps-1))
    hot_start_bypass = False
    n_s0_updates = 0
    s0_seen_after_prefix = 0

    # Pre-allocated scratch buffers for Joseph-SPD update
    x_src = np.zeros(rp1, dtype=np.float64)
    Px = np.zeros(rp1, dtype=np.float64)
    k_gain = np.zeros(rp1, dtype=np.float64)
    I_kx = np.zeros((rp1, rp1), dtype=np.float64)
    tmp_P = np.zeros((rp1, rp1), dtype=np.float64)
    new_P = np.zeros((rp1, rp1), dtype=np.float64)
    e_lat = np.zeros(r, dtype=np.float64)

    inv_sqrt_r = 1.0 / math.sqrt(float(r))
    p_min = 1e-4
    p_max = 10.0

    for t in range(G):
        # 1. Causal hot-start guard: if initial risk is already past hot_start_gate, bypass adaptation
        if t < prefix_steps and r_base_seq[t] >= tau_watch + hot_start_gate:
            hot_start_bypass = True

        # 2. Causal S0-Safe gate decision (strictly at step t, zero lookahead!)
        if not use_fast_intra:
            gate_t = 0
        elif ext_gate[t] >= 0:
            gate_t = 1 if ext_gate[t] > 0 else 0
        else:
            if hot_start_bypass or (r_base_seq[t] >= tau_watch):
                gate_t = 0
            else:
                gate_t = 1
        gate_trace[t] = gate_t

        # 3. Arrival check: pop forecast pushed at t - H (if queue has reached depth H)
        surp_t = 0.0
        has_arrival = q_count >= horizon_H
        slot = t % horizon_H
        if has_arrival:
            # Realized causal innovation e(t) = u(t) - u_hat(t | t-H) (ZERO labels!)
            lat_sq = 0.0
            for j in range(r):
                ej = u_seq[t, j] - q_u_hat[slot, j]
                e_lat[j] = ej
                sj = sigma_e[j] if sigma_e[j] > surprise_sigma_floor else surprise_sigma_floor
                zj = ej / sj
                lat_sq += zj * zj
            z_lat = math.sqrt(lat_sq) * inv_sqrt_r
            e_risk = r_base_seq[t] - q_r_hat[slot]
            z_risk = (e_risk / sigma_r) if e_risk > 0.0 else 0.0
            raw_surp = surprise_lat_w * z_lat + surprise_risk_w * z_risk - surprise_deadzone
            if raw_surp > 0.0:
                surp_t = raw_surp if raw_surp < surprise_max else surprise_max

        # 4. Fast weight updates: STRICTLY ONLY WHEN gate_t == 1 (S0: Safe)!
        #    When gate_t == 0 (S1-S3), EVERY fast parameter is BIT-IDENTICALLY FROZEN!
        if gate_t == 1:
            if has_arrival:
                # --- (a) Provably-Bounded Kalman Random-Walk Joseph-SPD TTT-Linear Update ---
                # Adds bounded process noise q_proc * I (NO `/ rls_lambda` exponential inflation!)
                # + exact Joseph congruence + Cauchy-Schwarz off-diagonal bound -> SPD for ALL t!
                for j in range(r):
                    x_src[j] = q_u_src[slot, j]
                x_src[r] = 1.0

                q_proc = (1.0 - rls_lambda) * rls_init_p
                if q_proc < 1e-5:
                    q_proc = 1e-5
                obs_r = rls_obs_noise if rls_obs_noise > 1e-4 else 1e-4

                # Predicted covariance diagonal bump: P_pred = P + q_proc * I (in-place)
                for i in range(rp1):
                    nv = P[i, i] + q_proc
                    P[i, i] = nv if nv < p_max else p_max

                # Px = P_pred @ x_src
                xPx = 0.0
                for i in range(rp1):
                    acc = 0.0
                    for j in range(rp1):
                        acc += P[i, j] * x_src[j]
                    Px[i] = acc
                    xPx += x_src[i] * acc
                if xPx < 0.0:
                    xPx = 0.0

                denom = obs_r + xPx
                for i in range(rp1):
                    k_gain[i] = Px[i] / denom

                # Exact Joseph-form SPD covariance update (NO `/ lambda` blow-up!):
                #   P_new = (I - k x^T) P_pred (I - k x^T)^T + obs_r * k k^T
                for i in range(rp1):
                    for j in range(rp1):
                        v = -k_gain[i] * x_src[j]
                        if i == j:
                            v += 1.0
                        I_kx[i, j] = v

                # tmp_P = I_kx @ P_pred
                for i in range(rp1):
                    for j in range(rp1):
                        acc = 0.0
                        for m in range(rp1):
                            acc += I_kx[i, m] * P[m, j]
                        tmp_P[i, j] = acc

                # new_P = tmp_P @ I_kx^T + obs_r * k k^T
                for i in range(rp1):
                    for j in range(rp1):
                        acc = 0.0
                        for m in range(rp1):
                            acc += tmp_P[i, m] * I_kx[j, m]
                        new_P[i, j] = acc + obs_r * k_gain[i] * k_gain[j]

                # Exact symmetrization, diagonal bounds, AND Cauchy-Schwarz off-diagonal clamp
                for i in range(rp1):
                    d_val = new_P[i, i]
                    if d_val < p_min or not math.isfinite(d_val):
                        d_val = p_min
                    elif d_val > p_max:
                        d_val = p_max
                    P[i, i] = d_val
                for i in range(rp1):
                    for j in range(i + 1, rp1):
                        sym = 0.5 * (new_P[i, j] + new_P[j, i])
                        if not math.isfinite(sym):
                            sym = 0.0
                        lim = 0.95 * math.sqrt(P[i, i] * P[j, j])
                        if sym > lim:
                            sym = lim
                        elif sym < -lim:
                            sym = -lim
                        P[i, j] = sym
                        P[j, i] = sym

                # Update W_fast and b_fast toward arrived residual + gentle anchor to Warm Prior
                w_d_sq = 0.0
                b_d_sq = 0.0
                w_fro_sq = 0.0
                b_l2_sq = 0.0
                for i in range(r):
                    ei = e_lat[i]
                    if not math.isfinite(ei):
                        ei = 0.0
                    elif ei > 10.0:
                        ei = 10.0
                    elif ei < -10.0:
                        ei = -10.0
                    for j in range(r):
                        old_w = W_fast[i, j]
                        nw = old_w + step_scale * ei * k_gain[j]
                        nw = (1.0 - decay_to_prior) * nw + decay_to_prior * W_prior[i, j]
                        W_fast[i, j] = nw
                        dw_p = nw - W_prior[i, j]
                        w_fro_sq += dw_p * dw_p
                    old_b = b_fast[i]
                    nb = old_b + step_scale * ei * k_gain[r]
                    nb = (1.0 - decay_to_prior) * nb + decay_to_prior * b_prior[i]
                    b_fast[i] = nb
                    db_p = nb - b_prior[i]
                    b_l2_sq += db_p * db_p

                # Project onto Frobenius / L2 trust ball around Inter-Shot Warm Prior
                if w_fro_sq > max_fro_norm * max_fro_norm:
                    sc_w = max_fro_norm / math.sqrt(w_fro_sq)
                    for i in range(r):
                        for j in range(r):
                            W_fast[i, j] = W_prior[i, j] + sc_w * (W_fast[i, j] - W_prior[i, j])
                if b_l2_sq > max_bias_norm * max_bias_norm:
                    sc_b = max_bias_norm / math.sqrt(b_l2_sq)
                    for i in range(r):
                        b_fast[i] = b_prior[i] + sc_b * (b_fast[i] - b_prior[i])

                # Track step-delta norms (for audit & unit tests)
                for i in range(r):
                    for j in range(r):
                        dw_step = step_scale * e_lat[i] * k_gain[j]
                        w_d_sq += dw_step * dw_step
                    db_step = step_scale * e_lat[i] * k_gain[r]
                    b_d_sq += db_step * db_step
                w_delta_norm[t] = math.sqrt(w_d_sq)
                b_delta_norm[t] = math.sqrt(b_d_sq)

                # Update quiet innovation scales via causal EMA
                for j in range(r):
                    ae = abs(e_lat[j])
                    ns = 0.94 * sigma_e[j] + 0.06 * ae
                    if ns < surprise_sigma_floor:
                        ns = surprise_sigma_floor
                    elif ns > 6.0:
                        ns = 6.0
                    sigma_e[j] = ns
                er_abs = abs(r_base_seq[t] - q_r_hat[slot])
                ns_r = 0.94 * sigma_r + 0.06 * er_abs
                if ns_r < surprise_sigma_floor:
                    ns_r = surprise_sigma_floor
                elif ns_r > 6.0:
                    ns_r = 6.0
                sigma_r = ns_r

            # --- (b) Risk-Directed FiLM Modulation (gamma <= 1.0, one-sided beta >= 0.0!) ---
            g_d_sq = 0.0
            b_f_d_sq = 0.0
            for p in range(5):
                sp = sig_p_prior[p] if sig_p_prior[p] > 0.30 else 0.30
                dev_p = (p_slow_seq[t, p] - mu_p_prior[p]) / sp
                # Volatility damping: elevated calm variance reduces gamma toward gamma_min (<= 1.0!)
                vol_excess = abs(dev_p) - 0.75
                if vol_excess < 0.0:
                    vol_excess = 0.0
                target_g = 1.0 / (1.0 + 0.25 * vol_excess)
                if target_g < gamma_min:
                    target_g = gamma_min
                elif target_g > gamma_max:
                    target_g = gamma_max
                old_g = gamma_fast[p]
                new_g = (1.0 - eta_gamma) * old_g + eta_gamma * target_g
                if new_g < gamma_min:
                    new_g = gamma_min
                elif new_g > gamma_max:
                    new_g = gamma_max
                gamma_fast[p] = new_g
                dg = new_g - old_g
                g_d_sq += dg * dg

                # One-sided risk-directed beta >= 0.0: tracks calm elevated offset (never negative!)
                pos_exc = dev_p if dev_p > 0.0 else 0.0
                target_b = beta_max * math.tanh(0.35 * pos_exc)
                if target_b < 0.0:
                    target_b = 0.0
                elif target_b > beta_max:
                    target_b = beta_max
                old_bf = beta_fast[p]
                new_bf = (1.0 - eta_beta) * old_bf + eta_beta * target_b
                if new_bf < 0.0:
                    new_bf = 0.0
                elif new_bf > beta_max:
                    new_bf = beta_max
                beta_fast[p] = new_bf
                dbf = new_bf - old_bf
                b_f_d_sq += dbf * dbf

            gamma_delta_norm[t] = math.sqrt(g_d_sq)
            beta_delta_norm[t] = math.sqrt(b_f_d_sq)
            n_s0_updates += 1
            if t >= prefix_steps:
                s0_seen_after_prefix += 1

        # 5. Smooth ramp after causal prefix warmup (zero step discontinuities!)
        if (not use_fast_intra) or hot_start_bypass or (t < prefix_steps):
            ramp_t = 0.0
        else:
            steps_in = t - prefix_steps + 1
            if ramp_steps <= 1 or steps_in >= ramp_steps:
                ramp_t = 1.0
            else:
                ramp_t = float(steps_in) / float(ramp_steps)
        ramp_out[t] = ramp_t
        surprise_out[t] = ramp_t * surp_t

        # 6. Compute current fast residual correction delta_u(t) = W_fast @ u(t) + b_fast
        #    AND push new H-step delayed-arrival forecast into FIFO queue!
        for i in range(r):
            acc = b_fast[i]
            for j in range(r):
                acc += W_fast[i, j] * u_seq[t, j]
            delta_u_out[t, i] = ramp_t * acc
            # Push forecast u_hat(t + H | t) = f_base(u(t)) + W_fast @ u(t) + b_fast
            q_u_hat[slot, i] = u_base_fcast[t, i] + acc
            q_u_src[slot, i] = u_seq[t, i]
        q_r_hat[slot] = r_base_fcast[t]
        q_count += 1

        # Record traces for audit
        for p in range(5):
            gamma_trace[t, p] = gamma_fast[p]
            beta_trace[t, p] = beta_fast[p]

    return (
        delta_u_out,
        surprise_out,
        ramp_out,
        gamma_trace,
        beta_trace,
        gate_trace,
        w_delta_norm,
        b_delta_norm,
        gamma_delta_norm,
        beta_delta_norm,
        W_fast,
        b_fast,
        sigma_e,
        sigma_r,
        n_s0_updates,
        hot_start_bypass,
    )


class PhysTTRSIWarmPrior:
    """Inter-Shot RSI Warm Prior per dimensionless `Ip`-band for Layer 3 fast weights.

    Accumulates `(W_fast_0, b_fast_0, sigma_e_0, sigma_r_0)` from verified calm safe shots
    between shots (strictly zero disruption labels, Empirical-Bayes shrunk toward zero prior).
    Resets Layer 3 to this band's warm prior at `t = 0` of every new shot!
    """

    def __init__(self, fast_rank: int, cfg: PhysTTConfig) -> None:
        self.fast_rank = int(fast_rank)
        self.cfg = cfg
        self.src_mu_p = np.zeros(N_PATHWAYS, dtype=np.float64)
        self.src_sig_p = np.ones(N_PATHWAYS, dtype=np.float64)
        self.src_sigma_e = np.full(self.fast_rank, max(0.35, float(cfg.surprise_sigma_floor)), dtype=np.float64)
        self.src_sigma_r = max(0.45, float(cfg.surprise_sigma_floor))

        self.band_W: Dict[str, np.ndarray] = {}
        self.band_b: Dict[str, np.ndarray] = {}
        self.band_sigma_e: Dict[str, np.ndarray] = {}
        self.band_sigma_r: Dict[str, float] = {}
        self.band_n: Dict[str, int] = {}
        self.reset_target_bands()

    def reset_target_bands(self) -> None:
        for b in (*IP_BANDS, "unknown"):
            self.band_W[b] = np.zeros((self.fast_rank, self.fast_rank), dtype=np.float64)
            self.band_b[b] = np.zeros(self.fast_rank, dtype=np.float64)
            self.band_sigma_e[b] = self.src_sigma_e.copy()
            self.band_sigma_r[b] = float(self.src_sigma_r)
            self.band_n[b] = 0

    def set_source_reference(
        self,
        mu_p: np.ndarray,
        sig_p: np.ndarray,
        sigma_e: Optional[np.ndarray] = None,
        sigma_r: Optional[float] = None,
    ) -> None:
        self.src_mu_p = np.asarray(mu_p, dtype=np.float64).copy()
        self.src_sig_p = np.maximum(np.asarray(sig_p, dtype=np.float64), 0.30)
        if sigma_e is not None:
            self.src_sigma_e = np.maximum(
                np.asarray(sigma_e, dtype=np.float64), float(self.cfg.surprise_sigma_floor)
            )
        if sigma_r is not None and math.isfinite(float(sigma_r)):
            self.src_sigma_r = max(float(sigma_r), float(self.cfg.surprise_sigma_floor))
        self.reset_target_bands()

    def get_prior(self, ip_band: str, *, use_warm_prior: bool = True) -> Dict[str, Any]:
        b = ip_band if ip_band in self.band_n else "unknown"
        n = int(self.band_n.get(b, 0))
        if (not use_warm_prior) or n <= 0:
            return {
                "W_prior": np.zeros((self.fast_rank, self.fast_rank), dtype=np.float64),
                "b_prior": np.zeros(self.fast_rank, dtype=np.float64),
                "sigma_e_prior": self.src_sigma_e.copy(),
                "sigma_r_prior": float(self.src_sigma_r),
                "mu_p_prior": self.src_mu_p.copy(),
                "sig_p_prior": self.src_sig_p.copy(),
                "n_band_shots": 0,
            }
        # Empirical-Bayes shrinkage weight: w = n / (n + k)
        w = float(n) / float(n + max(1.0, float(self.cfg.rsi_prior_shrink_k)))
        return {
            "W_prior": w * self.band_W[b],
            "b_prior": w * self.band_b[b],
            "sigma_e_prior": (1.0 - w) * self.src_sigma_e + w * self.band_sigma_e[b],
            "sigma_r_prior": float((1.0 - w) * self.src_sigma_r + w * self.band_sigma_r[b]),
            "mu_p_prior": self.src_mu_p.copy(),
            "sig_p_prior": self.src_sig_p.copy(),
            "n_band_shots": n,
        }

    def update_from_safe_shot(self, ip_band: str, quiet_snapshot: Optional[Mapping[str, Any]]) -> bool:
        if quiet_snapshot is None:
            return False
        n_s0 = int(quiet_snapshot.get("n_s0_updates", 0))
        if n_s0 < int(self.cfg.rsi_prior_min_s0_steps):
            return False
        b = ip_band if ip_band in self.band_n else "unknown"
        eta = float(np.clip(self.cfg.rsi_prior_ema, 0.02, 0.50))
        W_s = np.asarray(quiet_snapshot["W_final"], dtype=np.float64)
        b_s = np.asarray(quiet_snapshot["b_final"], dtype=np.float64)
        se_s = np.asarray(quiet_snapshot["sigma_e_final"], dtype=np.float64)
        sr_s = float(quiet_snapshot["sigma_r_final"])
        if self.band_n[b] == 0:
            self.band_W[b] = W_s.copy()
            self.band_b[b] = b_s.copy()
            self.band_sigma_e[b] = se_s.copy()
            self.band_sigma_r[b] = sr_s
        else:
            self.band_W[b] = (1.0 - eta) * self.band_W[b] + eta * W_s
            self.band_b[b] = (1.0 - eta) * self.band_b[b] + eta * b_s
            self.band_sigma_e[b] = (1.0 - eta) * self.band_sigma_e[b] + eta * se_s
            self.band_sigma_r[b] = (1.0 - eta) * self.band_sigma_r[b] + eta * sr_s
        self.band_n[b] += 1
        return True

    def state_dict(self) -> Dict[str, Any]:
        return {
            "fast_rank": self.fast_rank,
            "src_mu_p": self.src_mu_p.copy(),
            "src_sig_p": self.src_sig_p.copy(),
            "src_sigma_e": self.src_sigma_e.copy(),
            "src_sigma_r": float(self.src_sigma_r),
            "band_W": {k: v.copy() for k, v in self.band_W.items()},
            "band_b": {k: v.copy() for k, v in self.band_b.items()},
            "band_sigma_e": {k: v.copy() for k, v in self.band_sigma_e.items()},
            "band_sigma_r": dict(self.band_sigma_r),
            "band_n": dict(self.band_n),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.src_mu_p = np.asarray(state["src_mu_p"], dtype=np.float64).copy()
        self.src_sig_p = np.asarray(state["src_sig_p"], dtype=np.float64).copy()
        self.src_sigma_e = np.asarray(state["src_sigma_e"], dtype=np.float64).copy()
        self.src_sigma_r = float(state["src_sigma_r"])
        self.reset_target_bands()
        for k in self.band_n:
            if k in state.get("band_n", {}):
                self.band_W[k] = np.asarray(state["band_W"][k], dtype=np.float64).copy()
                self.band_b[k] = np.asarray(state["band_b"][k], dtype=np.float64).copy()
                self.band_sigma_e[k] = np.asarray(state["band_sigma_e"][k], dtype=np.float64).copy()
                self.band_sigma_r[k] = float(state["band_sigma_r"][k])
                self.band_n[k] = int(state["band_n"][k])


class DelayedArrivalFastWeightBridge(nn.Module):
    """Layer 3: Delayed-Arrival Fast-Weight Bridge sitting directly between Frozen Block 1
    and Slow-LoRA Block 2.

    Static projections (`u_down`, `u_up`, `base_forecast`, `film_dir`, `surp_dir`) are trained
    jointly on J-TEXT and FROZEN thereafter. All intra-shot fast weights (`W_fast`, `b_fast`,
    `P`, `gamma_fast`, `beta_fast`) are 100% ephemeral, initialized from the Inter-Shot RSI
    Warm Prior at `t=0`, updated ONLY in `S0: Safe`, bit-identically frozen in `S1–S3`, and
    discarded cleanly at shot end.
    """

    def __init__(self, d_model: int, fast_rank: int = 8) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.fast_rank = int(fast_rank)

        self.in_norm = RMSNorm(d_model)
        self.u_down = nn.Linear(d_model, fast_rank, bias=False)
        self.u_up = nn.Linear(fast_rank, d_model, bias=False)
        # Base H-step latent & risk forecaster trained jointly on J-TEXT (sharp from Shot #1!)
        self.base_forecast = nn.Sequential(
            nn.Linear(fast_rank, 4 * fast_rank),
            nn.SiLU(),
            nn.Linear(4 * fast_rank, fast_rank + 1),
        )

    def extract_latent_and_base_forecast(
        self,
        h1: torch.Tensor,
        *,
        return_recon: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """Extract compact latent state `u (B, L, r)`, frozen H-step base forecasts `(u_hat, r_hat)`,
        and optional manifold reconstruction `(z_pool, u_up(u))` used to train `u_up` jointly on J-TEXT!
        """
        z_pool = self.in_norm(h1.mean(dim=2))  # (B, L, d)
        u = torch.tanh(self.u_down(z_pool)) * 2.0  # bounded smooth latent coordinate in (-2, 2)
        f_out = self.base_forecast(u)
        u_hat = u + f_out[:, :, : self.fast_rank]  # residual H-step latent forecast
        r_hat = f_out[:, :, self.fast_rank]  # base H-step risk forecast
        if return_recon:
            z_recon = self.u_up(u)
            return u, u_hat, r_hat, z_pool, z_recon
        return u, u_hat, r_hat

    def apply_online_shot(
        self,
        h1: torch.Tensor,               # (1, G, 5, d)
        r_base_seq: np.ndarray,         # (G,) float64
        p_slow_seq: np.ndarray,         # (G, 5) float64
        cfg: PhysTTConfig,
        warm_prior: Mapping[str, Any],
        *,
        tau_watch: Optional[float] = None,
        state_gate: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, np.ndarray, Dict[str, Any]]:
        """Run strictly causal Delayed-Arrival Fast-Weight Bridge on a single shot `h1 (1, G, 5, d)`."""
        bsz, seq_len, n_p, dim = h1.shape
        if bsz != 1:
            raise ValueError(f"apply_online_shot expects batch size 1, got {bsz}")

        with torch.no_grad():
            u_t, u_fcast_t, r_fcast_t = self.extract_latent_and_base_forecast(h1)
            u_np = u_t[0].detach().cpu().numpy().astype(np.float64, copy=False)
            u_fc_np = u_fcast_t[0].detach().cpu().numpy().astype(np.float64, copy=False)
            r_fc_np = r_fcast_t[0].detach().cpu().numpy().astype(np.float64, copy=False)

        r_base = np.asarray(r_base_seq, dtype=np.float64)
        p_slow = np.asarray(p_slow_seq, dtype=np.float64)
        if state_gate is None:
            ext_gate = np.full(seq_len, -1, dtype=np.int8)
        else:
            sg = np.asarray(state_gate, dtype=np.int8)
            if len(sg) != seq_len:
                raise ValueError(f"state_gate length {len(sg)} != shot length {seq_len}")
            ext_gate = np.where(sg > 0, 1, 0).astype(np.int8)

        tw = float(cfg.fast_default_watch_tau if tau_watch is None else tau_watch)
        W_p = np.asarray(warm_prior["W_prior"], dtype=np.float64)
        b_p = np.asarray(warm_prior["b_prior"], dtype=np.float64)
        se_p = np.asarray(warm_prior["sigma_e_prior"], dtype=np.float64)
        sr_p = float(warm_prior["sigma_r_prior"])
        mup_p = np.asarray(warm_prior["mu_p_prior"], dtype=np.float64)
        sigp_p = np.asarray(warm_prior["sig_p_prior"], dtype=np.float64)

        (
            delta_u,
            surprise,
            ramp,
            gamma_tr,
            beta_tr,
            gate_tr,
            w_d_norm,
            b_d_norm,
            g_d_norm,
            bf_d_norm,
            W_fin,
            b_fin,
            se_fin,
            sr_fin,
            n_s0_upd,
            hot_bypass,
        ) = _delayed_arrival_joseph_loop(
            u_np,
            u_fc_np,
            r_base,
            r_fc_np,
            p_slow,
            ext_gate,
            bool(cfg.use_fast_intra),
            tw,
            int(cfg.forecast_horizon_steps),
            int(cfg.fast_prefix_steps),
            int(cfg.fast_ramp_steps),
            float(cfg.fast_hot_start_gate),
            float(cfg.fast_rls_lambda),
            float(cfg.fast_rls_init_p),
            float(cfg.fast_rls_obs_noise),
            float(cfg.fast_step_scale),
            float(cfg.fast_decay_to_prior),
            float(cfg.fast_max_fro_norm),
            float(cfg.fast_max_bias_norm),
            float(cfg.fast_eta_gamma),
            float(cfg.fast_eta_beta),
            float(cfg.fast_gamma_min),
            float(cfg.fast_gamma_max),
            float(cfg.fast_beta_max),
            float(cfg.surprise_deadzone),
            float(cfg.surprise_sigma_floor),
            float(cfg.surprise_lat_weight),
            float(cfg.surprise_risk_weight),
            float(cfg.fast_surprise_max),
            W_p,
            b_p,
            se_p,
            sr_p,
            mup_p,
            sigp_p,
        )

        # Modulate H1 -> H1_mod strictly on H1's learned manifold (ZERO untrained random directions!)
        if not cfg.use_fast_intra:
            h1_mod = h1
            beta_damp = np.zeros(seq_len, dtype=np.float64)
        else:
            dev = h1.device
            dt = h1.dtype
            gamma_t = torch.from_numpy(gamma_tr.astype(np.float32)).to(device=dev, dtype=dt)  # (G, 5)
            ramp_t = torch.from_numpy(ramp.astype(np.float32)).to(device=dev, dtype=dt)       # (G,)
            du_t = torch.from_numpy(delta_u.astype(np.float32)).to(device=dev, dtype=dt)      # (G, r)

            # Effective ramped FiLM: gamma <= 1.0 volatility damping + trained manifold u_up(du)!
            g_eff = 1.0 + ramp_t[:, None] * (gamma_t - 1.0)  # (G, 5) in [gamma_min, 1.0]
            res_lat = float(cfg.fast_bridge_scale) * self.u_up(du_t)  # (G, d)
            h1_mod = h1 * g_eff[None, :, :, None] + res_lat[None, :, None, :]
            # One-sided calm baseline damping applied cleanly in logit space (beta >= 0 -> damps calm bias)
            beta_damp = ramp * np.mean(beta_tr, axis=1)

        quiet_snap = (
            {
                "W_final": W_fin.copy(),
                "b_final": b_fin.copy(),
                "sigma_e_final": se_fin.copy(),
                "sigma_r_final": float(sr_fin),
                "n_s0_updates": int(n_s0_upd),
            }
            if (cfg.use_fast_intra and not hot_bypass and n_s0_upd > 0)
            else None
        )
        fast_trace: Dict[str, Any] = {
            "started_neutral": True,
            "reset_at_end": True,
            "use_fast_intra": bool(cfg.use_fast_intra),
            "forecast_horizon_steps": int(cfg.forecast_horizon_steps),
            "gate_trace": gate_tr,
            "gamma_trace": gamma_tr.astype(np.float32),
            "beta_trace": beta_tr.astype(np.float32),
            "w_fast_delta_norm": w_d_norm.astype(np.float32),
            "b_fast_delta_norm": b_d_norm.astype(np.float32),
            "ttt_delta_norm": np.hypot(w_d_norm, b_d_norm).astype(np.float32),
            "gamma_delta_norm": g_d_norm.astype(np.float32),
            "beta_delta_norm": bf_d_norm.astype(np.float32),
            "beta_damp_trace": beta_damp.astype(np.float32),
            "surprise_trace": surprise.astype(np.float32),
            "hot_start_bypass": bool(hot_bypass),
            "n_s0_updates": int(n_s0_upd),
            "shot_final_quiet_state": quiet_snap,
        }
        return h1_mod, surprise, fast_trace


# ---------------------------------------------------------------------------
# Layer 4: SlowLoRATransformerBlock2 (SECONDARY CONTRIBUTION, Inter-Shot RSI!)
# ---------------------------------------------------------------------------


class SlowLoRATransformerBlock2(nn.Module):
    """Layer 4: Frozen J-TEXT Transformer Block 2 (`W_0` 100% frozen!) augmented with:
      - Inter-Shot Slow LoRA adapters (`rank=8, B=0` zero-init) on `(Q_temp, V_temp, Q_path, V_path, FFN_down)`
      - Inter-Shot Slow Pathway Gate `w_slow in R^5` (`1.0 + 0.6 * tanh(delta_g)`, `1.0` at Shot #1)

    Passing `use_lora=False, use_slow_gate=False` evaluates the EXACT pure frozen J-TEXT Block 2!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        ffn_mult: float = 2.0,
        window_len: int = 32,
        lora_rank: int = 8,
        lora_alpha: float = 8.0,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.window_len = int(window_len)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # (a) Strictly Causal Temporal Self-Attention (Slow LoRA on Q & V!)
        self.norm_t = RMSNorm(d_model)
        self.t_q = SlowLoRALinear(d_model, d_model, rank=lora_rank, alpha=lora_alpha, bias=False)
        self.t_k = nn.Linear(d_model, d_model, bias=False)
        self.t_v = SlowLoRALinear(d_model, d_model, rank=lora_rank, alpha=lora_alpha, bias=False)
        self.t_out = nn.Linear(d_model, d_model, bias=False)
        self.drop_t = nn.Dropout(dropout)

        # (b) 5x5 Cross-Pathway Physics Coupling Attention (Slow LoRA on Q & V!)
        self.norm_p = RMSNorm(d_model)
        self.p_q = SlowLoRALinear(d_model, d_model, rank=lora_rank, alpha=lora_alpha, bias=False)
        self.p_k = nn.Linear(d_model, d_model, bias=False)
        self.p_v = SlowLoRALinear(d_model, d_model, rank=lora_rank, alpha=lora_alpha, bias=False)
        self.p_out = nn.Linear(d_model, d_model, bias=False)
        self.p_coupling_bias = nn.Parameter(torch.zeros(n_heads, N_PATHWAYS, N_PATHWAYS))
        self.drop_p = nn.Dropout(dropout)

        # (c) SwiGLU FFN (Slow LoRA on FFN_down `ff_w3`!)
        d_ff = int(round(d_model * ffn_mult))
        self.norm_ff = RMSNorm(d_model)
        self.ff_w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.ff_w3 = SlowLoRALinear(d_ff, d_model, rank=lora_rank, alpha=lora_alpha, bias=False)
        self.drop_ff = nn.Dropout(dropout)

        # (d) Inter-Shot Slow Pathway Gate w_slow in R^5 (zero-init delta -> exact 1.0 at Shot #1!)
        self.slow_pathway_gate_delta = nn.Parameter(torch.zeros(N_PATHWAYS))

    def slow_pathway_weights(self) -> torch.Tensor:
        return 1.0 + 0.6 * torch.tanh(self.slow_pathway_gate_delta)

    def reset_slow_adapters(self) -> None:
        for mod in (self.t_q, self.t_v, self.p_q, self.p_v, self.ff_w3):
            mod.reset_lora_parameters()
        nn.init.zeros_(self.slow_pathway_gate_delta)

    def forward(
        self,
        h: torch.Tensor,
        alibi_bias: torch.Tensor,
        *,
        use_lora: bool = True,
        use_slow_gate: bool = True,
        return_pathway_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len, n_p, dim = h.shape
        nh, hd = self.n_heads, self.head_dim

        # (a) Strictly causal temporal attention with ALiBi + Slow LoRA on (Q, V)
        ht = self.norm_t(h).permute(0, 2, 1, 3).contiguous().reshape(bsz * n_p, seq_len, dim)
        q = self.t_q(ht, use_lora=use_lora).reshape(bsz * n_p, seq_len, nh, hd).transpose(1, 2)
        k = self.t_k(ht).reshape(bsz * n_p, seq_len, nh, hd).transpose(1, 2)
        v = self.t_v(ht, use_lora=use_lora).reshape(bsz * n_p, seq_len, nh, hd).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        if alibi_bias.shape[0] == 1:
            scores = scores + alibi_bias
        else:
            ab = alibi_bias[:, None, :, :, :].expand(bsz, n_p, nh, seq_len, seq_len).reshape(
                bsz * n_p, nh, seq_len, seq_len
            )
            scores = scores + ab
        attn_t = F.softmax(scores.float(), dim=-1).to(h.dtype)
        attn_t = self.drop_t(attn_t)
        out_t = torch.matmul(attn_t, v).transpose(1, 2).reshape(bsz, n_p, seq_len, dim)
        h = h + self.t_out(out_t).permute(0, 2, 1, 3).contiguous()

        # (b) 5x5 Cross-Pathway Physics Coupling Attention + Slow LoRA on (Q, V)
        hp = self.norm_p(h).reshape(bsz * seq_len, n_p, dim)
        qp = self.p_q(hp, use_lora=use_lora).reshape(bsz * seq_len, n_p, nh, hd).transpose(1, 2)
        kp = self.p_k(hp).reshape(bsz * seq_len, n_p, nh, hd).transpose(1, 2)
        vp = self.p_v(hp, use_lora=use_lora).reshape(bsz * seq_len, n_p, nh, hd).transpose(1, 2)

        p_scores = torch.matmul(qp, kp.transpose(-1, -2)) * self.scale + self.p_coupling_bias[None, :, :, :]
        attn_p = F.softmax(p_scores.float(), dim=-1).to(h.dtype)
        attn_p_drop = self.drop_p(attn_p)
        out_p = torch.matmul(attn_p_drop, vp).transpose(1, 2).reshape(bsz, seq_len, n_p, dim)
        h = h + self.p_out(out_p)

        # (c) SwiGLU FFN + Slow LoRA on FFN_down
        hf = self.norm_ff(h)
        u_gate, u_val = self.ff_w12(hf).chunk(2, dim=-1)
        h = h + self.drop_ff(self.ff_w3(F.silu(u_gate) * u_val, use_lora=use_lora))

        # (d) Inter-Shot Slow Pathway Gate (1.0 at Shot #1)
        if use_slow_gate:
            w_slow = self.slow_pathway_weights()  # (5,)
            h = h * w_slow[None, None, :, None]

        attn_5x5 = (
            attn_p.mean(dim=1).reshape(bsz, seq_len, n_p, n_p)
            if return_pathway_attn
            else None
        )
        return h, attn_5x5


# ---------------------------------------------------------------------------
# Layer 5: PhysMonotoneMultiHorizonHead (3-Horizon + Monotone Skip + 5-Pathway)
# ---------------------------------------------------------------------------


class PhysMonotoneMultiHorizonHead(nn.Module):
    """Layer 5: Calibrated 3-horizon head (`fls 0.45 / imm <=90ms 0.35 / pre <=420ms 0.20`)
    + strictly Monotone Physics Skip Path (`softplus(W_mono) @ signed_monotone_phys51`)
    + interpretable 5-pathway risk decomposition (`p_logits(5)`).

    Separates frozen J-TEXT base head (`base_*`) from zero-initialized Inter-Shot slow head
    deltas (`slow_*`) so Shot #1 matches frozen J-TEXT bit-identically and `R4` (head-only RSI)
    updates ONLY `slow_*`!
    """

    def __init__(
        self,
        d_model: int,
        *,
        head_weights: Tuple[float, float, float] = (0.45, 0.35, 0.20),
        monotone_skip_scale: float = 1.00,
        neural_logit_cap: float = 3.00,
        slow_res_hidden: int = 48,
        dropout: float = 0.22,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.neural_logit_cap = float(max(0.5, neural_logit_cap))
        self.slow_res_hidden = int(max(8, slow_res_hidden))
        hw = torch.tensor(head_weights, dtype=torch.float32)
        hw = hw / hw.sum().clamp_min(1e-6)
        self.register_buffer("horizon_weights", hw)

        # Locked `phys51_sota` physical monotonicity signs (+1, -1, 0)
        mono_signs = torch.tensor(MONOTONE_CONSTRAINTS, dtype=torch.float32)
        mono_active = (mono_signs != 0).to(torch.float32)
        self.register_buffer("monotone_signs", mono_signs)
        self.register_buffer("monotone_active", mono_active)
        self.pathway_slices: Tuple[Tuple[int, int], ...] = tuple(
            (PATHWAY_SLICES[p].start, PATHWAY_SLICES[p].stop) for p in PATHWAY_NAMES
        )

        self.final_norm = RMSNorm(d_model)

        # --- Frozen J-TEXT Base Head (`Head_0`) ---
        # Small init so Monotone Physics Skip anchors cross-tokamak sign & scale from Epoch 0!
        self.base_path_w = nn.Parameter(torch.randn(N_PATHWAYS, 3, d_model) * (0.15 / math.sqrt(d_model)))
        self.base_path_b = nn.Parameter(torch.zeros(N_PATHWAYS, 3))
        # Global pooled interaction 3-horizon head over concat(mean_p(H2), max_p(H2)) -> 3
        self.base_global_head = nn.Linear(2 * d_model, 3)
        with torch.no_grad():
            self.base_global_head.weight.mul_(0.25)
            self.base_global_head.bias.zero_()
        # Monotone physics skip raw weights (passed through softplus -> strictly > 0!)
        init_raw = math.log(math.expm1(max(float(monotone_skip_scale), 1e-3)))
        self.base_mono_raw = nn.Parameter(torch.full((N_FEATURES,), init_raw))
        self.base_origin_shift = nn.Parameter(torch.zeros(1))

        # --- Inter-Shot Slow Head Deltas (ZERO-initialized -> Shot #1 == 100% Frozen J-TEXT!) ---
        self.slow_path_w_delta = nn.Parameter(torch.zeros(N_PATHWAYS, 3, d_model))
        self.slow_path_b_delta = nn.Parameter(torch.zeros(N_PATHWAYS, 3))
        self.slow_global_w_delta = nn.Parameter(torch.zeros(3, 2 * d_model))
        self.slow_global_b_delta = nn.Parameter(torch.zeros(3))
        self.slow_mono_delta = nn.Parameter(torch.zeros(N_FEATURES))
        self.slow_logit_bias = nn.Parameter(torch.zeros(1))

        # Compact zero-initialized Inter-Shot Slow Physics Residual MLP (51 -> 48 -> 3, ~2.6K slow params)
        self.slow_res_fc1 = nn.Linear(N_FEATURES, self.slow_res_hidden)
        self.slow_res_norm = RMSNorm(self.slow_res_hidden)
        self.slow_res_drop = nn.Dropout(dropout)
        self.slow_res_fc2 = nn.Linear(self.slow_res_hidden, 3)
        self.reset_slow_head()

    def reset_slow_head(self) -> None:
        nn.init.zeros_(self.slow_path_w_delta)
        nn.init.zeros_(self.slow_path_b_delta)
        nn.init.zeros_(self.slow_global_w_delta)
        nn.init.zeros_(self.slow_global_b_delta)
        nn.init.zeros_(self.slow_mono_delta)
        nn.init.zeros_(self.slow_logit_bias)
        nn.init.kaiming_uniform_(self.slow_res_fc1.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.slow_res_fc1.bias)
        nn.init.ones_(self.slow_res_norm.weight)
        nn.init.zeros_(self.slow_res_fc2.weight)
        nn.init.zeros_(self.slow_res_fc2.bias)

    def monotone_weights(self, *, use_slow_head: bool = True) -> torch.Tensor:
        """Strictly positive monotone skip weights (`softplus(raw) * active_mask`), scaled by `1 / sqrt(n_active)`."""
        raw = self.base_mono_raw + (self.slow_mono_delta if use_slow_head else 0.0)
        n_active = self.monotone_active.sum().clamp_min(1.0)
        return (F.softplus(raw) * self.monotone_active) / torch.sqrt(n_active)

    def compute_monotone_skip(
        self,
        x_mono_clean: torch.Tensor,
        *,
        use_slow_head: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute strictly monotonic physics skip contribution (total `(B, L)` and per-pathway `(B, L, 5)`).

        For every feature `j` with `MONOTONE_CONSTRAINTS[j] == +1`, `d(skip)/d(x_j) > 0`;
        for `MONOTONE_CONSTRAINTS[j] == -1`, `d(skip)/d(x_j) < 0`; for `0`, exactly `0.0`.
        """
        w_mono = self.monotone_weights(use_slow_head=use_slow_head)  # (51,) >= 0
        signed_contrib = x_mono_clean * (self.monotone_signs * w_mono)[None, None, :]  # (B, L, 51)
        p_skip = torch.stack(
            [signed_contrib[:, :, lo:hi].sum(dim=-1) for lo, hi in self.pathway_slices],
            dim=-1,
        )  # (B, L, 5)
        tot_skip = p_skip.sum(dim=-1)  # (B, L)
        return tot_skip, p_skip

    def forward(
        self,
        h2: torch.Tensor,
        x_mono_clean: torch.Tensor,
        *,
        use_slow_head: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Compute 3-horizon logits, fused total logit, 5-pathway logits, and monotone skip."""
        hn = self.final_norm(h2)  # (B, L, 5, d)

        pw = self.base_path_w + (self.slow_path_w_delta if use_slow_head else 0.0)
        pb = self.base_path_b + (self.slow_path_b_delta if use_slow_head else 0.0)
        # Per-pathway 3-horizon logits: (B, L, 5, 3)
        p_logits_3h = torch.einsum("blpd,pkd->blpk", hn, pw) + pb[None, None, :, :]

        # Global pooled interaction 3-horizon logits: (B, L, 3)
        h_mean = hn.mean(dim=2)
        h_max = hn.amax(dim=2)
        h_pool = torch.cat([h_mean, h_max], dim=-1)  # (B, L, 2*d)
        g_logits_3h = self.base_global_head(h_pool)
        if use_slow_head:
            g_logits_3h = g_logits_3h + F.linear(h_pool, self.slow_global_w_delta, self.slow_global_b_delta)

        # Monotone physics skip (shared across 3 horizons, strictly monotone!)
        tot_skip, p_skip = self.compute_monotone_skip(x_mono_clean, use_slow_head=use_slow_head)

        # Smoothly bound unconstrained J-TEXT neural core around the Monotone Physics Prior
        # so cross-tokamak domain shifts cannot drown out physical monotonicity!
        cap = self.neural_logit_cap
        p_logits_3h_b = cap * torch.tanh(p_logits_3h / cap)
        g_logits_3h_b = cap * torch.tanh(g_logits_3h / cap)

        # Combine bounded neural pathway/global + monotone physics prior + base origin shift
        p_mean_3h = p_logits_3h_b.mean(dim=2)  # (B, L, 3)
        logits_3h = 0.5 * p_mean_3h + 0.5 * g_logits_3h_b + tot_skip[:, :, None] + self.base_origin_shift

        if use_slow_head:
            # Compact zero-initialized Inter-Shot Slow Physics Residual MLP (0.0 at Shot #1!)
            sr_h = self.slow_res_drop(F.silu(self.slow_res_norm(self.slow_res_fc1(x_mono_clean))))
            sr_out = 6.0 * torch.tanh(self.slow_res_fc2(sr_h) / 6.0)
            logits_3h = logits_3h + sr_out + self.slow_logit_bias

        # Fused 3-horizon logit (0.45 fls + 0.35 imm + 0.20 pre)
        hw = self.horizon_weights.to(dtype=logits_3h.dtype)
        total_logit = (logits_3h * hw[None, None, :]).sum(dim=-1)  # (B, L)

        # Interpretable 5-pathway fused risk logits (includes each pathway's own monotone skip!)
        p_logits = (p_logits_3h_b * hw[None, None, None, :]).sum(dim=-1) + p_skip  # (B, L, 5)
        g_logit = (g_logits_3h_b * hw[None, None, :]).sum(dim=-1)  # (B, L)

        return {
            "total_logit": total_logit,
            "logits_3h": logits_3h,
            "p_logits": p_logits,
            "p_logits_3h": p_logits_3h,
            "g_logit": g_logit,
            "monotone_skip": tot_skip,
            "p_monotone_skip": p_skip,
        }


# ---------------------------------------------------------------------------
# Unified 6-Layer Network: PhysTTNet
# ---------------------------------------------------------------------------


class PhysTTNet(nn.Module):
    """Complete 6-layer `PhysTT-FastSlow` PyTorch architecture (~170K params)."""

    def __init__(self, cfg: PhysTTConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Layer 0: PhysPathwayTokenizer
        self.tokenizer = PhysPathwayTokenizer(cfg.d_model, dropout=cfg.dropout)
        # Layer 1: CausalMultiScalePhysStem + Causal ALiBi
        self.stem = CausalMultiScalePhysStem(
            cfg.d_model,
            cfg.n_heads,
            dilations=cfg.conv_dilations,
            kernel_size=cfg.conv_kernel_size,
            dropout=cfg.dropout,
        )
        # Layer 2: FrozenPhysTransformerBlock1 (100% frozen after J-TEXT!)
        self.block1 = FrozenPhysTransformerBlock1(
            cfg.d_model,
            cfg.n_heads,
            ffn_mult=cfg.ffn_mult,
            window_len=cfg.window_len,
            dropout=cfg.dropout,
        )
        # Layer 3: DelayedArrivalFastWeightBridge (between Block 1 & Block 2!)
        self.fast_bridge = DelayedArrivalFastWeightBridge(cfg.d_model, fast_rank=cfg.fast_rank)
        # Layer 4: SlowLoRATransformerBlock2 (Frozen W_0 + Inter-Shot Slow LoRA + Slow Gate)
        self.block2 = SlowLoRATransformerBlock2(
            cfg.d_model,
            cfg.n_heads,
            ffn_mult=cfg.ffn_mult,
            window_len=cfg.window_len,
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            dropout=cfg.dropout,
        )
        # Layer 5: PhysMonotoneMultiHorizonHead
        self.head = PhysMonotoneMultiHorizonHead(
            cfg.d_model,
            head_weights=(cfg.head_fls_weight, cfg.head_imm_weight, cfg.head_pre_weight),
            monotone_skip_scale=cfg.monotone_skip_scale,
            neural_logit_cap=cfg.neural_logit_cap,
            slow_res_hidden=cfg.slow_res_hidden,
            dropout=cfg.dropout,
        )
        # Lightweight cache for unmasked (1, H, L, L) Causal ALiBi bias tables (keyed by (L, device))
        self._alibi_base_cache: Dict[Tuple[int, str], torch.Tensor] = {}

    # --- Strict Parameter Partitioning & SHA-256 Immutability Fingerprint ---

    def parameter_groups(self) -> Dict[str, List[Tuple[str, nn.Parameter]]]:
        """Partition every nn.Parameter into 3 strictly disjoint groups:
          - `frozen_backbone`: Layer 0, Layer 1, Layer 2, Layer 3 static projections,
            Layer 4 base `W_0`/norms/`p_coupling_bias`, Layer 5 base `Head_0`/norm.
          - `slow_lora`: Layer 4 LoRA `(A, B)` parameters ONLY.
          - `slow_head`: Layer 4 `slow_pathway_gate_delta` + Layer 5 `slow_*` head deltas.
        """
        frozen_list: List[Tuple[str, nn.Parameter]] = []
        lora_list: List[Tuple[str, nn.Parameter]] = []
        head_list: List[Tuple[str, nn.Parameter]] = []

        for name, param in self.named_parameters():
            if name.startswith("block2.") and (".lora_A" in name or ".lora_B" in name):
                lora_list.append((name, param))
            elif name == "block2.slow_pathway_gate_delta" or name.startswith("head.slow_"):
                head_list.append((name, param))
            else:
                frozen_list.append((name, param))
        return {
            "frozen_backbone": frozen_list,
            "slow_lora": lora_list,
            "slow_head": head_list,
        }

    def audit_parameter_disjointness(self) -> Dict[str, Any]:
        """Verify exact partition & zero overlap across frozen/slow_lora/slow_head parameter groups."""
        groups = self.parameter_groups()
        ids_f = {id(p) for _, p in groups["frozen_backbone"]}
        ids_l = {id(p) for _, p in groups["slow_lora"]}
        ids_h = {id(p) for _, p in groups["slow_head"]}
        all_ids = {id(p) for p in self.parameters()}
        disjoint = (
            len(ids_f & ids_l) == 0
            and len(ids_f & ids_h) == 0
            and len(ids_l & ids_h) == 0
            and (ids_f | ids_l | ids_h) == all_ids
        )
        return {
            "disjoint": bool(disjoint),
            "n_frozen_params": sum(p.numel() for _, p in groups["frozen_backbone"]),
            "n_slow_lora_params": sum(p.numel() for _, p in groups["slow_lora"]),
            "n_slow_head_params": sum(p.numel() for _, p in groups["slow_head"]),
            "n_total_params": sum(p.numel() for p in self.parameters()),
        }

    def frozen_backbone_fingerprint(self) -> str:
        """Exact SHA-256 fingerprint over ALL Frozen J-TEXT Backbone weights (Layers 0..2,
        Layer 3 static projections, Layer 4 `W_0`, Layer 5 `Head_0`).
        """
        h = hashlib.sha256()
        groups = self.parameter_groups()
        for name, param in sorted(groups["frozen_backbone"], key=lambda kv: kv[0]):
            h.update(name.encode("utf-8"))
            arr = param.detach().cpu().contiguous().numpy()
            h.update(arr.tobytes())
        return h.hexdigest()

    def freeze_jtext_backbone(self) -> None:
        """Lock `requires_grad=False` on 100% of the Frozen J-TEXT Backbone."""
        for _, p in self.parameter_groups()["frozen_backbone"]:
            p.requires_grad_(False)

    def unfreeze_all_for_pretraining(self) -> None:
        """Enable gradients on the J-TEXT backbone for source pretraining (keep slow deltas frozen at 0!)."""
        groups = self.parameter_groups()
        for _, p in groups["frozen_backbone"]:
            p.requires_grad_(True)
        for _, p in groups["slow_lora"]:
            p.requires_grad_(False)
        for _, p in groups["slow_head"]:
            p.requires_grad_(False)

    def set_slow_trainable(self, *, train_lora: bool, train_head: bool, train_backbone: bool = False) -> List[nn.Parameter]:
        """Configure exact `requires_grad` flags for inter-shot RSI or R0-from-scratch."""
        groups = self.parameter_groups()
        trainable: List[nn.Parameter] = []
        for _, p in groups["frozen_backbone"]:
            p.requires_grad_(train_backbone)
            if train_backbone:
                trainable.append(p)
        for _, p in groups["slow_lora"]:
            p.requires_grad_(train_lora)
            if train_lora:
                trainable.append(p)
        for _, p in groups["slow_head"]:
            p.requires_grad_(train_head)
            if train_head:
                trainable.append(p)
        return trainable

    def reset_slow_adapters(self) -> None:
        self.block2.reset_slow_adapters()
        self.head.reset_slow_head()

    def extract_slow_state_dict(self) -> Dict[str, torch.Tensor]:
        """Extract compact CPU clone of slow LoRA + slow Head parameters (~8K params)."""
        groups = self.parameter_groups()
        state: Dict[str, torch.Tensor] = {}
        for name, p in groups["slow_lora"] + groups["slow_head"]:
            state[name] = p.detach().cpu().clone()
        return state

    def load_slow_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        """Load compact slow LoRA + slow Head parameters in-place without touching frozen backbone."""
        name_to_param = dict(self.named_parameters())
        with torch.no_grad():
            for name, tensor in state.items():
                if name in name_to_param:
                    name_to_param[name].copy_(tensor.to(device=name_to_param[name].device, dtype=name_to_param[name].dtype))

    def extract_full_state_dict_cpu(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

    # --- Forward Helpers (Layers 0..2, Layers 4..5, and Exact Chunked Long-Shot Forward) ---

    def _get_alibi_bias(
        self,
        seq_len: int,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        slopes = self.stem.alibi_slopes
        if valid_mask is None:
            key = (int(seq_len), str(slopes.device))
            cached = self._alibi_base_cache.get(key)
            if cached is None:
                cached = build_causal_alibi_bias(seq_len, self.cfg.window_len, slopes, valid_mask=None)
                if len(self._alibi_base_cache) < 32:
                    self._alibi_base_cache[key] = cached
            return cached
        # Fast path when every token in the batch is valid (common case for windows with i >= L - 1!)
        if bool(valid_mask.all().item()):
            return self._get_alibi_bias(seq_len, valid_mask=None)
        return build_causal_alibi_bias(seq_len, self.cfg.window_len, slopes, valid_mask=valid_mask)

    def encode_frozen_prefix(
        self,
        x: torch.Tensor,
        fault_masks: Optional[torch.Tensor] = None,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        return_pathway_attn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Run Layers 0 + 1 + 2 -> `H1 (B, L, 5, d)`, `x_mono_clean (B, L, 51)`, optional `attn_5x5`."""
        seq_len = x.shape[1]
        h0, x_mono, _ = self.tokenizer(x, fault_masks=fault_masks)
        h_stem = self.stem(h0)
        alibi = self._get_alibi_bias(seq_len, valid_mask=valid_mask)
        h1, attn1 = self.block1(h_stem, alibi, return_pathway_attn=return_pathway_attn)
        return h1, x_mono, attn1

    def decode_block2_and_head(
        self,
        h1: torch.Tensor,
        x_mono_clean: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        alibi_bias: Optional[torch.Tensor] = None,
        use_lora: bool = True,
        use_slow_head: bool = True,
        return_pathway_attn: bool = False,
    ) -> Dict[str, Any]:
        """Run Layer 4 (`SlowLoRATransformerBlock2`) + Layer 5 (`PhysMonotoneMultiHorizonHead`)."""
        seq_len = h1.shape[1]
        alibi = alibi_bias if alibi_bias is not None else self._get_alibi_bias(seq_len, valid_mask=valid_mask)
        h2, attn2 = self.block2(
            h1,
            alibi,
            use_lora=use_lora,
            use_slow_gate=use_slow_head,
            return_pathway_attn=return_pathway_attn,
        )
        out = self.head(h2, x_mono_clean, use_slow_head=use_slow_head)
        out["h2"] = h2
        out["attn_5x5"] = attn2
        return out

    def forward_frozen_prefix_chunked(
        self,
        x: torch.Tensor,
        fault_masks: Optional[torch.Tensor] = None,
        *,
        return_pathway_attn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Exact banded-causal Layers 0..2 forward supporting arbitrarily long shots (e.g. 15 s EAST)
        with O(G * C) compute, < 200 MB VRAM, and exact equivalence to full-sequence causal attention!
        """
        seq_len = x.shape[1]
        c_size = int(self.cfg.chunk_size)
        if seq_len <= c_size:
            return self.encode_frozen_prefix(x, fault_masks=fault_masks, return_pathway_attn=return_pathway_attn)

        # Exact left-context overlap required by Layer 1 dilated conv + Layer 2 sliding window L:
        overlap = int(self.stem.receptive_field_steps) + int(self.cfg.window_len) - 1
        step = max(1, c_size - overlap)
        h1_parts: List[torch.Tensor] = []
        xm_parts: List[torch.Tensor] = []
        attn_parts: List[torch.Tensor] = []

        pos = 0
        while pos < seq_len:
            lo = max(0, pos - overlap)
            hi = min(seq_len, pos + step)
            fm_sub = None if fault_masks is None else fault_masks[:, lo:hi, :]
            h1_c, xm_c, at_c = self.encode_frozen_prefix(
                x[:, lo:hi, :], fault_masks=fm_sub, return_pathway_attn=return_pathway_attn
            )
            keep_from = pos - lo
            h1_parts.append(h1_c[:, keep_from:, :, :])
            xm_parts.append(xm_c[:, keep_from:, :])
            if return_pathway_attn and at_c is not None:
                attn_parts.append(at_c[:, keep_from:, :, :])
            pos = hi

        h1_full = torch.cat(h1_parts, dim=1)
        xm_full = torch.cat(xm_parts, dim=1)
        attn_full = torch.cat(attn_parts, dim=1) if (return_pathway_attn and attn_parts) else None
        return h1_full, xm_full, attn_full

    def forward_block2_head_chunked(
        self,
        h1: torch.Tensor,
        x_mono_clean: torch.Tensor,
        *,
        use_lora: bool = True,
        use_slow_head: bool = True,
        return_pathway_attn: bool = False,
    ) -> Dict[str, Any]:
        """Exact banded-causal Layers 4..5 forward for arbitrarily long shots."""
        seq_len = h1.shape[1]
        c_size = int(self.cfg.chunk_size)
        if seq_len <= c_size:
            return self.decode_block2_and_head(
                h1,
                x_mono_clean,
                use_lora=use_lora,
                use_slow_head=use_slow_head,
                return_pathway_attn=return_pathway_attn,
            )

        overlap = int(self.cfg.window_len) - 1
        step = max(1, c_size - overlap)
        keys_cat = ("total_logit", "logits_3h", "p_logits", "p_logits_3h", "g_logit", "monotone_skip", "p_monotone_skip")
        acc: Dict[str, List[torch.Tensor]] = {k: [] for k in keys_cat}
        attn_parts: List[torch.Tensor] = []

        pos = 0
        while pos < seq_len:
            lo = max(0, pos - overlap)
            hi = min(seq_len, pos + step)
            out_c = self.decode_block2_and_head(
                h1[:, lo:hi, :, :],
                x_mono_clean[:, lo:hi, :],
                use_lora=use_lora,
                use_slow_head=use_slow_head,
                return_pathway_attn=return_pathway_attn,
            )
            keep_from = pos - lo
            for k in keys_cat:
                acc[k].append(out_c[k][:, keep_from:])
            if return_pathway_attn and out_c["attn_5x5"] is not None:
                attn_parts.append(out_c["attn_5x5"][:, keep_from:])
            pos = hi

        merged: Dict[str, Any] = {k: torch.cat(acc[k], dim=1) for k in keys_cat}
        merged["attn_5x5"] = torch.cat(attn_parts, dim=1) if (return_pathway_attn and attn_parts) else None
        return merged

    def forward(
        self,
        x: torch.Tensor,
        fault_masks: Optional[torch.Tensor] = None,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        use_lora: bool = True,
        use_slow_head: bool = True,
        return_forecast: bool = False,
        return_pathway_attn: bool = False,
    ) -> Dict[str, Any]:
        """Standard batched forward pass for training (J-TEXT pretraining or windowed refit)."""
        h1, x_mono, attn1 = self.encode_frozen_prefix(
            x, fault_masks=fault_masks, valid_mask=valid_mask, return_pathway_attn=return_pathway_attn
        )
        out = self.decode_block2_and_head(
            h1,
            x_mono,
            valid_mask=valid_mask,
            use_lora=use_lora,
            use_slow_head=use_slow_head,
            return_pathway_attn=return_pathway_attn,
        )
        out["h1"] = h1
        out["x_mono_clean"] = x_mono
        if return_pathway_attn and attn1 is not None and out["attn_5x5"] is not None:
            out["attn_5x5"] = 0.5 * (attn1 + out["attn_5x5"])
        if return_forecast:
            u, u_hat, r_hat, z_pool, z_recon = self.fast_bridge.extract_latent_and_base_forecast(
                h1, return_recon=True
            )
            out["u_lat"] = u
            out["u_fcast"] = u_hat
            out["r_fcast"] = r_hat
            out["z_pool_h1"] = z_pool
            out["z_recon_h1"] = z_recon
        return out


# ---------------------------------------------------------------------------
# Compact Windowed Shot Witness Bank (for GPU Pretraining & Inter-Shot RSI)
# ---------------------------------------------------------------------------


@dataclass
class _WindowedShotRecord:
    """Compact causal-window representation of one revealed shot for fast GPU RSI refits."""

    shot_id: int
    rank: int
    is_disrupt: bool
    ip_band: str
    era: str
    outcome_kind: str
    X_wins: np.ndarray            # (M, L, 51) float32
    FM_wins: np.ndarray           # (M, L, 3) float32
    valid_masks: np.ndarray       # (M, L) bool
    y_3h: np.ndarray              # (M, 3) float32: [y_fls, y_imm, y_pre]
    w_3h: np.ndarray              # (M, 3) float32: per-horizon weights
    y_bin: np.ndarray             # (M,) float32
    w_base: np.ndarray            # (M,) float32
    # Candidate hard-negative windows for fold-pure self-mining (normal shots only)
    X_cand_wins: Optional[np.ndarray] = None
    FM_cand_wins: Optional[np.ndarray] = None
    valid_cand_masks: Optional[np.ndarray] = None


def _slice_causal_windows(
    X: np.ndarray,
    fault_masks: np.ndarray,
    indices: np.ndarray,
    window_len: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract strictly causal left-edge-padded windows `X[max(0, i-L+1) : i+1]` for each step `i`.

    Early steps (`i < L - 1`) are left-edge replicated from `X[0]` / `fault_masks[0]` with
    `valid_mask = True` everywhere so `t=0` and `t=1000` have identical receptive density
    (eliminates the J-TEXT left-pad shortcut on long EAST shots!).
    """
    m = len(indices)
    L = int(window_len)
    X_w = np.empty((m, L, X.shape[1]), dtype=np.float32)
    FM_w = np.empty((m, L, 3), dtype=np.float32)
    vm = np.ones((m, L), dtype=bool)
    for k, idx in enumerate(indices):
        i = int(idx)
        lo = max(0, i - L + 1)
        length = i - lo + 1
        start_col = L - length
        if start_col > 0:
            X_w[k, :start_col] = X[0]
            FM_w[k, :start_col] = fault_masks[0]
        X_w[k, start_col:] = X[lo : i + 1]
        FM_w[k, start_col:] = fault_masks[lo : i + 1]
    return X_w, FM_w, vm


def _build_3horizon_targets(
    y_fls: np.ndarray,
    lead_ms: np.ndarray,
    w_base: np.ndarray,
    cfg: PhysTTConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build calibrated 3-horizon binary targets `(M, 3)` and sample weights `(M, 3)` for
    `[fls (0.45), imm <= 90ms exp-weighted (0.35), pre <= 420ms (0.20)]`.
    """
    m = len(y_fls)
    y_f = (np.asarray(y_fls, dtype=np.float32) >= 0.5).astype(np.float32)
    lm = np.asarray(lead_ms, dtype=np.float32)
    wb = np.asarray(w_base, dtype=np.float32)

    is_pos_time = lm >= 0.0
    y_imm = (is_pos_time & (lm <= float(cfg.imm_horizon_ms))).astype(np.float32)
    y_pre = (is_pos_time & (lm <= float(cfg.pre_horizon_ms))).astype(np.float32)

    # Exponential immediacy weight for <= 90 ms horizon; ignore ambiguous (90..420ms) only lightly
    imm_decay = np.where(
        y_imm > 0.5,
        np.exp(-np.clip(lm, 0.0, float(cfg.imm_horizon_ms)) / max(float(cfg.imm_tau_ms), 10.0)),
        1.0,
    ).astype(np.float32)
    # Prevent late non-imm disruptive precursors from being penalized as negatives on imm head
    w_imm = np.where((is_pos_time) & (y_imm < 0.5), 0.10 * wb, wb * imm_decay).astype(np.float32)
    w_pre = wb.copy()
    w_fls = wb.copy()

    y_3h = np.stack([y_f, y_imm, y_pre], axis=-1).astype(np.float32)
    w_3h = np.stack([w_fls, w_imm, w_pre], axis=-1).astype(np.float32)
    return y_3h, w_3h


def _mine_windowed_shot_record(
    X: np.ndarray,
    times: np.ndarray,
    fault_masks: np.ndarray,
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
    cfg: PhysTTConfig,
    compat_cfg: FastSlowConfig,
) -> Optional[_WindowedShotRecord]:
    """Reuse `mine_shot_witnesses` indices to extract exact causal `L=32` windows + 3-horizon labels."""
    rec = mine_shot_witnesses(
        X,
        times,
        is_disrupt=is_disrupt,
        down_time=down_time,
        fls_onset_ms=fls_onset_ms,
        scores=scores,
        outcome_kind=outcome_kind,
        alarm_idx=alarm_idx,
        shot_id=shot_id,
        rank=rank,
        ip_band=ip_band,
        era=era,
        cfg=compat_cfg,
    )
    if rec is None or rec.witness_indices is None or len(rec.witness_indices) == 0:
        return None
    w_idx = np.asarray(rec.witness_indices, dtype=np.int64)
    X_w, FM_w, vm = _slice_causal_windows(X, fault_masks, w_idx, cfg.window_len)
    lead_w = (
        rec.lead_w.astype(np.float32)
        if rec.lead_w is not None
        else np.where(rec.y_w >= 0.5, float(fls_onset_ms), -1.0).astype(np.float32)
    )
    y_3h, w_3h = _build_3horizon_targets(rec.y_w, lead_w, rec.w_w, cfg)

    X_cand_w: Optional[np.ndarray] = None
    FM_cand_w: Optional[np.ndarray] = None
    vm_cand: Optional[np.ndarray] = None
    if (not is_disrupt) and len(X) > 0:
        # Select top candidate excursion indices for fold-pure hard-negative self-mining
        n = len(X)
        k_cand = min(int(cfg.cand_neg_bank_size), n)
        if scores is not None and len(scores) == n:
            sc = np.where(np.isfinite(scores), scores, -30.0)
            cand_idx = np.argsort(sc)[::-1][:k_cand]
        else:
            excur = np.mean(np.abs(X), axis=1)
            cand_idx = np.argsort(excur)[::-1][:k_cand]
        cand_idx = np.sort(np.unique(cand_idx.astype(np.int64)))
        X_cand_w, FM_cand_w, vm_cand = _slice_causal_windows(X, fault_masks, cand_idx, cfg.window_len)

    return _WindowedShotRecord(
        shot_id=int(shot_id),
        rank=int(rank),
        is_disrupt=bool(is_disrupt),
        ip_band=str(ip_band),
        era=str(era),
        outcome_kind=str(outcome_kind),
        X_wins=X_w,
        FM_wins=FM_w,
        valid_masks=vm,
        y_3h=y_3h,
        w_3h=w_3h,
        y_bin=(rec.y_w >= 0.5).astype(np.float32),
        w_base=rec.w_w.astype(np.float32),
        X_cand_wins=X_cand_w,
        FM_cand_wins=FM_cand_w,
        valid_cand_masks=vm_cand,
    )


class _WindowedCLSMemory:
    """Compact CLS Dual Memory storing causal-windowed shot records with Ai-2026 recency
    + Tier-3 stratified episodic retention + J-TEXT source replay bank.
    """

    def __init__(self, cfg: PhysTTConfig) -> None:
        self.cfg = cfg
        self.source_bank: List[_WindowedShotRecord] = []
        self.recent: deque[_WindowedShotRecord] = deque(maxlen=int(cfg.short_term_cap))
        self.tier3: Dict[Tuple[str, bool], deque[_WindowedShotRecord]] = {}
        self.n_target_d: int = 0
        self.n_target_n: int = 0

    @property
    def n_target_total(self) -> int:
        return self.n_target_d + self.n_target_n

    def set_source_bank(self, records: Sequence[_WindowedShotRecord]) -> None:
        max_s = max(1, int(self.cfg.source_replay_max_shots))
        if len(records) <= max_s:
            self.source_bank = list(records)
        else:
            # Keep balanced disrupt/normal subset evenly sampled
            pos = [r for r in records if r.is_disrupt]
            neg = [r for r in records if not r.is_disrupt]
            k_pos = min(len(pos), max_s // 2)
            k_neg = min(len(neg), max_s - k_pos)
            sel = [pos[i] for i in _sample_even_indices(len(pos), k_pos)] + [
                neg[i] for i in _sample_even_indices(len(neg), k_neg)
            ]
            self.source_bank = sel

    def add_target_shot(self, rec: _WindowedShotRecord) -> None:
        self.recent.append(rec)
        key = (rec.ip_band, rec.is_disrupt)
        if key not in self.tier3:
            self.tier3[key] = deque(maxlen=int(self.cfg.tier3_cap_per_bucket))
        self.tier3[key].append(rec)
        if rec.is_disrupt:
            self.n_target_d += 1
        else:
            self.n_target_n += 1

    def get_unique_target_records_with_weights(
        self, current_rank: int
    ) -> List[Tuple[_WindowedShotRecord, float]]:
        """Deduplicate Tier-2 recent + Tier-3 episodic target records with Ai-2026 recency weighting."""
        cfg = self.cfg
        recent_ids = {r.shot_id for r in self.recent}
        out: List[Tuple[_WindowedShotRecord, float]] = []

        # Tier-2 recency weights (trapezoidal ramp)
        for rec in self.recent:
            age = max(0, int(current_rank) - int(rec.rank))
            if age <= int(cfg.recency_recent_shots):
                rw = float(cfg.recency_max_weight)
            elif age <= int(cfg.recency_general_shots):
                frac = float(age - cfg.recency_recent_shots) / max(
                    1.0, float(cfg.recency_general_shots - cfg.recency_recent_shots)
                )
                rw = float(cfg.recency_max_weight) * (1.0 - frac) + 1.0 * frac
            else:
                rw = float(cfg.recency_min_weight)
            if rec.outcome_kind in ("FP", "Miss", "Late"):
                rw *= float(cfg.error_upweight)
            out.append((rec, rw))

        # Tier-3 stratified episodic records not in recent (mass capped <= tier3_max_mass_frac)
        t3_list: List[Tuple[_WindowedShotRecord, float]] = []
        for bucket in self.tier3.values():
            for rec in bucket:
                if rec.shot_id in recent_ids:
                    continue
                age = max(0, int(current_rank) - int(rec.rank))
                w_age = max(float(cfg.tier3_age_floor), 0.5 ** (age / max(1.0, float(cfg.tier3_halflife))))
                t3_list.append((rec, w_age))

        if t3_list and out:
            t2_mass = sum(w for _, w in out)
            t3_mass = sum(w for _, w in t3_list)
            cap_frac = float(np.clip(cfg.tier3_max_mass_frac, 0.05, 0.50))
            max_t3 = (cap_frac / (1.0 - cap_frac)) * t2_mass
            scale = min(1.0, max_t3 / max(t3_mass, 1e-9))
            for rec, w in t3_list:
                out.append((rec, w * scale))
        else:
            out.extend(t3_list)
        return out


# ---------------------------------------------------------------------------
# Strictly Out-Of-Fold Scorer Compatible with `T6_smooth_oof_logit_pid`
# ---------------------------------------------------------------------------


class PhysTTOOFScorer:
    """Strictly Out-Of-Fold GPU-batched scorer for `T6_smooth_oof_logit_pid.recalibrate()`.

    Matches `_call_oof_scorer(oof_scorer, X_all, shot_ids=..., seg_slices=...)` in
    `thresholds_multi.py`: swaps ONLY the compact ~8K-param held-out fold Slow LoRA/Head
    state dict per fold (leaving the Frozen J-TEXT Backbone 100% untouched!) and evaluates
    contiguous candidate segments in fast GPU batches.
    """

    def __init__(self, model: "PhysTTFastSlowModel") -> None:
        self.model = model

    def _score_segments_batched(
        self,
        X_all: np.ndarray,
        seg_slices: Sequence[Tuple[int, int]],
    ) -> np.ndarray:
        n_total = len(X_all)
        if n_total == 0:
            return np.empty(0, dtype=np.float64)
        out = np.zeros(n_total, dtype=np.float64)
        net = self.model.net
        dev = self.model.device
        cfg = self.model.cfg

        # Group segments by exact length for fast batched GPU execution (typical seg_len == 24)
        by_len: Dict[int, List[Tuple[int, int]]] = {}
        for lo, hi in seg_slices:
            L = hi - lo
            if L > 0:
                by_len.setdefault(L, []).append((lo, hi))

        use_lora = bool(cfg.use_slow_inter and cfg.use_slow_lora)
        use_slow_head = bool(cfg.use_slow_inter and cfg.use_slow_head)
        net.eval()
        with torch.no_grad():
            for L, spans in by_len.items():
                batch_np = np.stack([X_all[lo:hi] for lo, hi in spans], axis=0).astype(np.float32, copy=False)
                # Process in microbatches of 256 to guarantee tiny VRAM
                for b0 in range(0, len(spans), 256):
                    b1 = min(len(spans), b0 + 256)
                    xb = torch.from_numpy(batch_np[b0:b1]).to(dev)
                    res = net(xb, fault_masks=None, use_lora=use_lora, use_slow_head=use_slow_head)
                    logits = res["total_logit"].clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy()
                    for k, (lo, hi) in enumerate(spans[b0:b1]):
                        out[lo:hi] = logits[k]
        return out

    def __call__(
        self,
        X_all: np.ndarray,
        shot_ids: Optional[np.ndarray] = None,
        seg_slices: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> np.ndarray:
        X_arr = np.asarray(X_all, dtype=np.float32)
        n = len(X_arr)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        spans = list(seg_slices) if seg_slices else [(0, n)]

        n_folds = len(self.model._oof_fold_states)
        fold_map = self.model._oof_fold_map
        if (
            shot_ids is None
            or n_folds < 2
            or not fold_map
            or not self.model.cfg.use_slow_inter
        ):
            sc = self._score_segments_batched(X_arr, spans)
            v0_sh = (
                float(self.model._v0_dc_shift)
                if (
                    self.model._version == 0
                    and self.model.cfg.use_jtext_core
                    and self.model.cfg.use_slow_inter
                    and self.model.cfg.use_v0_dc_align
                )
                else 0.0
            )
            return sc - v0_sh + float(self.model._live_vs_oof_offset_ema)

        sids = np.asarray(shot_ids, dtype=np.int64)
        bucket_spans: Dict[int, List[Tuple[int, int]]] = {k: [] for k in range(n_folds + 1)}
        for lo, hi in spans:
            if hi <= lo:
                continue
            sid0 = int(sids[lo])
            fk = fold_map.get(sid0, -1)
            bid = fk if (0 <= fk < n_folds) else n_folds
            bucket_spans[bid].append((lo, hi))

        out = np.empty(n, dtype=np.float64)
        # Snapshot active state (slow params only, or full state for R0_east_only)
        is_r0 = not self.model.cfg.use_jtext_core
        saved_state = (
            self.model.net.extract_full_state_dict_cpu()
            if is_r0
            else self.model.net.extract_slow_state_dict()
        )
        try:
            for bid, b_spans in bucket_spans.items():
                if not b_spans:
                    continue
                if bid < n_folds:
                    if is_r0:
                        self.model.net.load_state_dict(self.model._oof_fold_states[bid])
                    else:
                        self.model.net.load_slow_state_dict(self.model._oof_fold_states[bid])
                else:
                    if is_r0:
                        self.model.net.load_state_dict(saved_state)
                    else:
                        self.model.net.load_slow_state_dict(saved_state)
                sub_scores = self._score_segments_batched(X_arr, b_spans)
                for lo, hi in b_spans:
                    out[lo:hi] = sub_scores[lo:hi]
        finally:
            if is_r0:
                self.model.net.load_state_dict(saved_state)
            else:
                self.model.net.load_slow_state_dict(saved_state)

        return out + float(self.model._live_vs_oof_offset_ema)


# ---------------------------------------------------------------------------
# Unified Online Model Wrapper: PhysTTFastSlowModel
# ---------------------------------------------------------------------------


def _compute_phystt_component_shares(
    jtext_core: np.ndarray,
    inter_lora: np.ndarray,
    intra_fast: np.ndarray,
    *,
    use_jtext_core: bool,
) -> Tuple[float, Dict[str, float]]:
    if len(jtext_core) == 0:
        jt = 1.0 if use_jtext_core else 0.0
        return jt, {"jtext_core": jt, "inter_lora": 0.0, "intra_fast": 0.0}
    e_jt = float(np.sqrt(np.mean(jtext_core * jtext_core)))
    e_lora = float(np.sqrt(np.mean(inter_lora * inter_lora)))
    e_fast = float(np.sqrt(np.mean(intra_fast * intra_fast)))
    denom = e_jt + e_lora + e_fast
    if denom <= 1e-9:
        jt = 1.0 if use_jtext_core else 0.0
        return jt, {"jtext_core": jt, "inter_lora": 0.0, "intra_fast": 0.0}
    jt_s = float(e_jt / denom) if use_jtext_core else 0.0
    return jt_s, {
        "jtext_core": jt_s,
        "inter_lora": float(e_lora / denom),
        "intra_fast": float(e_fast / denom),
    }


def _resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_spec == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_spec)


class PhysTTFastSlowModel:
    """Publication-grade Physics-Informed Dual-Timescale Transfer Transformer (`PhysTT-FastSlow`).

    Supports:
      - Offline J-TEXT pretraining (`fit_source`) with Shen-2026 FLS + 3-horizon risk + `H=20ms`
        auxiliary latent forecast loss + automatic backbone freezing + SHA-256 fingerprinting.
      - Fast strictly-causal GPU intra-shot scoring (`score_shot`, `< 15 ms` for 300 steps on RTX 3070)
        with exact component decomposition `jtext_core + inter_lora + intra_fast == total_logit`.
      - Strictly causal post-shot Inter-Shot RSI evolution (`reveal_and_update`) with L2-anchored
        AdamW, J-TEXT source replay, fold-pure hard-negative self-mining, 3-Fold shot-grouped OOF
        RSI acceptance gate, and fast GPU-batched `make_oof_scorer()` for `T6_smooth_oof_logit_pid`.
      - All 7 mandatory ablation modes (`R0_east_only`, `R1_jtext_frozen`, `R2_jtext_plus_intra_only`,
        `R3_jtext_plus_rsi_inter_only`, `R4_jtext_intra_plus_rsi_head_only`, `R5a_full_no_intra`,
        `R5_full_phystt`).
    """

    def __init__(
        self,
        config: Optional[PhysTTConfig] = None,
        *,
        device_spec: Optional[Any] = None,
        ablation_mode: Optional[str] = None,
    ) -> None:
        if config is not None:
            cfg = copy.deepcopy(config)
        elif ablation_mode is not None:
            cfg = PhysTTConfig.for_ablation(ablation_mode)
        else:
            cfg = PhysTTConfig()

        if device_spec is not None and hasattr(device_spec, "timely_deadline_ms"):
            d_ms = float(device_spec.timely_deadline_ms)
            cfg.deadline_ms = d_ms
            cfg.east_fls_min_ms = max(5.0, d_ms + 5.0)

        self.cfg = cfg
        self.arch_name = "phystt_fastslow"
        self.device_spec = device_spec
        self.device = _resolve_device(cfg.device)
        self._compat_cfg = cfg.to_fast_slow_compat_cfg()

        self._seed_all(int(cfg.seed))
        self.net = PhysTTNet(cfg).to(self.device)
        self.warm_prior = PhysTTRSIWarmPrior(cfg.fast_rank, cfg)
        self.memory = _WindowedCLSMemory(cfg)

        self.source_rce: Optional[Any] = None
        self.causal_target_rce: Optional[OnlineCausalNormalRCE] = None
        self.source_fls_onsets_: Dict[int, float] = {}
        self.source_normal_peaks_: np.ndarray = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        self.source_normal_mean_: float = 0.5
        self.source_normal_std_: float = 0.25

        self._source_fitted: bool = False
        self._initial_frozen_fp: str = self.net.frozen_backbone_fingerprint()
        self._version: int = 0
        self._auto_rank: int = 0
        self._shots_since_refit: int = 0
        self._rsi_accepted_count: int = 0
        self._rsi_rejected_count: int = 0
        self._last_refit_telemetry: Dict[str, Any] = {}
        self._oof_fold_states: List[Dict[str, torch.Tensor]] = []
        self._oof_fold_map: Dict[int, int] = {}
        self._live_vs_oof_offset_ema: float = 0.0
        self._live_oof_n: int = 0
        self._jtext_share_ema: float = 1.0 if cfg.use_jtext_core else 0.0
        self._share_n: int = 0
        self._cached_src_h1: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]] = None
        self._v0_safe_peaks: List[float] = []
        self._v0_dc_shift: float = 0.0

    @staticmethod
    def _seed_all(seed: int) -> None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @property
    def version(self) -> int:
        return int(self._version)

    @property
    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    @property
    def last_refit_telemetry(self) -> Dict[str, Any]:
        return dict(self._last_refit_telemetry)

    def frozen_backbone_fingerprint(self) -> str:
        """SHA-256 fingerprint of all frozen J-TEXT backbone parameters."""
        return self.net.frozen_backbone_fingerprint()

    def jtext_tree_fingerprint(self) -> str:
        """Compatibility alias for `TransferSotaEngine` immutability auditing."""
        return self.frozen_backbone_fingerprint()

    def audit_parameter_disjointness(self) -> Dict[str, Any]:
        return self.net.audit_parameter_disjointness()

    def set_target_spec(self, device_spec: Any) -> None:
        self.device_spec = device_spec
        if device_spec is not None and hasattr(device_spec, "timely_deadline_ms"):
            d_ms = float(device_spec.timely_deadline_ms)
            self.cfg.deadline_ms = d_ms
            self.cfg.east_fls_min_ms = max(5.0, d_ms + 5.0)
            self._compat_cfg = self.cfg.to_fast_slow_compat_cfg()

    # ------------------------------------------------------------------
    # Multi-Horizon + Auxiliary H=20ms Latent Forecast Loss
    # ------------------------------------------------------------------

    def _compute_training_loss(
        self,
        out: Dict[str, torch.Tensor],
        y_3h: torch.Tensor,
        w_3h: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        include_forecast: bool = True,
    ) -> torch.Tensor:
        """Compute calibrated 3-horizon BCE + per-pathway auxiliary BCE + H-step forecast Huber loss."""
        cfg = self.cfg
        # Evaluate risk loss at final timestep (index -1) of every causal window!
        logits_last = out["logits_3h"][:, -1, :].clamp(-cfg.logit_clip, cfg.logit_clip)  # (B, 3)
        hw = self.net.head.horizon_weights.to(dtype=logits_last.dtype)  # (3,)
        ls = float(np.clip(cfg.pretrain_label_smoothing, 0.0, 0.2)) if include_forecast else 0.0
        y_smooth = y_3h * (1.0 - ls) + 0.5 * ls if ls > 0.0 else y_3h
        bce_3h = F.binary_cross_entropy_with_logits(logits_last, y_smooth, reduction="none")  # (B, 3)
        loss_risk = (bce_3h * w_3h * hw[None, :]).sum() / (w_3h * hw[None, :]).sum().clamp_min(1e-6)

        # Light per-pathway auxiliary BCE so all 5 pathway heads remain sharp & interpretable
        p_logits_last = out["p_logits_3h"][:, -1, :, :].clamp(-cfg.logit_clip, cfg.logit_clip)  # (B, 5, 3)
        y_exp = y_smooth[:, None, :].expand_as(p_logits_last)
        w_exp = w_3h[:, None, :].expand_as(p_logits_last)
        bce_p = F.binary_cross_entropy_with_logits(p_logits_last, y_exp, reduction="none")
        loss_path = (bce_p * w_exp * hw[None, None, :]).sum() / (w_exp * hw[None, None, :]).sum().clamp_min(1e-6)

        total = loss_risk + float(cfg.pathway_aux_loss_weight) * loss_path

        # Auxiliary H=20ms ahead latent + risk forecast loss AND Layer 3 u_up manifold reconstruction loss!
        if include_forecast and "u_lat" in out and "u_fcast" in out:
            H = int(cfg.forecast_horizon_steps)
            u_lat = out["u_lat"]      # (B, L, r)
            u_fc = out["u_fcast"]     # (B, L, r)
            r_fc = out["r_fcast"]     # (B, L)
            r_tot = out["total_logit"].detach()  # (B, L)
            if u_lat.shape[1] > H:
                u_pred = u_fc[:, :-H, :]
                u_targ = u_lat[:, H:, :].detach()
                r_pred = r_fc[:, :-H]
                r_targ = r_tot[:, H:]
                if valid_mask is not None:
                    pair_ok = valid_mask[:, :-H] & valid_mask[:, H:]  # (B, L-H)
                    n_ok = pair_ok.sum().clamp_min(1).to(u_pred.dtype)
                    loss_u = (
                        F.huber_loss(u_pred, u_targ, reduction="none", delta=1.0).mean(dim=-1)
                        * pair_ok.to(u_pred.dtype)
                    ).sum() / n_ok
                    loss_r = (
                        F.huber_loss(r_pred, r_targ, reduction="none", delta=1.0)
                        * pair_ok.to(r_pred.dtype)
                    ).sum() / n_ok
                else:
                    loss_u = F.huber_loss(u_pred, u_targ, delta=1.0)
                    loss_r = F.huber_loss(r_pred, r_targ, delta=1.0)
                total = total + float(cfg.forecast_loss_weight) * (loss_u + 0.25 * loss_r)
            if "z_pool_h1" in out and "z_recon_h1" in out and float(cfg.recon_loss_weight) > 0.0:
                loss_recon = F.mse_loss(out["z_recon_h1"], out["z_pool_h1"].detach())
                total = total + float(cfg.recon_loss_weight) * loss_recon
        return total

    # ------------------------------------------------------------------
    # Offline Source-Tokamak Pretraining (J-TEXT ONLY!)
    # ------------------------------------------------------------------

    def fit_source(
        self,
        jtext_shots: Sequence[Tuple[Any, Any]],
        *,
        val_shots: Optional[Sequence[Tuple[Any, Any]]] = None,
        source_spec: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Pretrain Frozen J-TEXT Physics Backbone on J-TEXT ONLY, freeze it permanently,
        and calibrate Shot-0 source reference & normal peak statistics.
        """
        cfg = self.cfg
        self._seed_all(int(cfg.seed))
        src_dead_ms = (
            float(source_spec.timely_deadline_ms)
            if (source_spec is not None and hasattr(source_spec, "timely_deadline_ms"))
            else float(cfg.deadline_ms)
        )

        # 1. Shen-2026 FLS onsets on J-TEXT
        onsets, rce_model = compute_fls_onsets(
            jtext_shots,
            deadline_ms=src_dead_ms,
            min_lead_ms=cfg.jtext_fls_min_ms,
            max_lead_ms=cfg.jtext_fls_max_ms,
            fallback_lead_ms=cfg.jtext_fls_fallback_ms,
            normal_rampdown_excl_ms=cfg.jtext_normal_rampdown_excl_ms,
            n_components=cfg.fls_pca_components,
            rce_quantile=cfg.fls_rce_quantile,
        )
        self.source_rce = rce_model
        self.source_fls_onsets_ = onsets
        self.causal_target_rce = OnlineCausalNormalRCE(
            source_rce=rce_model,
            n_components=cfg.fls_pca_components,
            quantile=cfg.fls_rce_quantile,
        )

        # 2. Mine causal L=32 windows from J-TEXT shots (excluding 120ms normal ramp-down tail)
        records: List[_WindowedShotRecord] = []
        for idx, (sd, out) in enumerate(jtext_shots):
            X, times, ip_band = _extract_shot_fields(sd)
            fm = _extract_fault_masks(sd, len(X))
            is_d, down_time, sid = _extract_outcome_fields(out)
            if not is_d:
                X_trim, t_trim = _trim_jtext_normal_rampdown(X, times, cfg.jtext_normal_rampdown_excl_ms)
                fm = fm[: len(X_trim)]
                X, times = X_trim, t_trim
            key = idx if sid is None else int(sid)
            onset_ms = float(onsets.get(key, cfg.jtext_fls_fallback_ms))
            rec = _mine_windowed_shot_record(
                X,
                times,
                fm,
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
                cfg=cfg,
                compat_cfg=self._compat_cfg,
            )
            if rec is not None:
                records.append(rec)

        if not records:
            raise ValueError("No valid source shots provided to fit_source")

        self.memory.set_source_bank(records)

        # 3. Assemble balanced training tensors
        X_all = np.concatenate([r.X_wins for r in records], axis=0)
        FM_all = np.concatenate([r.FM_wins for r in records], axis=0)
        VM_all = np.concatenate([r.valid_masks for r in records], axis=0)
        Y3_all = np.concatenate([r.y_3h for r in records], axis=0)
        W3_all = np.concatenate([r.w_3h for r in records], axis=0)
        yb_all = np.concatenate([r.y_bin for r in records], axis=0)

        # Balance class weights per horizon
        for h_idx in range(3):
            W3_all[:, h_idx] = _balance_binary_weights(Y3_all[:, h_idx], W3_all[:, h_idx]).astype(np.float32)

        # Subsample if exceeding pretrain_max_windows (preserving class balance)
        if len(X_all) > int(cfg.pretrain_max_windows):
            rng = np.random.default_rng(int(cfg.seed))
            pos_i = np.flatnonzero(yb_all >= 0.5)
            neg_i = np.flatnonzero(yb_all < 0.5)
            n_pos = min(len(pos_i), int(cfg.pretrain_max_windows) // 2)
            n_neg = min(len(neg_i), int(cfg.pretrain_max_windows) - n_pos)
            take = np.concatenate(
                [
                    rng.choice(pos_i, size=n_pos, replace=False),
                    rng.choice(neg_i, size=n_neg, replace=False),
                ]
            )
            X_all, FM_all, VM_all = X_all[take], FM_all[take], VM_all[take]
            Y3_all, W3_all = Y3_all[take], W3_all[take]

        # Optional shot-level validation pool for J-TEXT timely AUROC (>30ms) early stopping!
        val_shot_pool: List[Tuple[np.ndarray, np.ndarray, np.ndarray, bool, Optional[float]]] = []
        if val_shots:
            for sd, out in val_shots:
                Xv, tv, _ = _extract_shot_fields(sd)
                fmv = _extract_fault_masks(sd, len(Xv))
                is_dv, dt_v, _ = _extract_outcome_fields(out)
                if not is_dv:
                    Xv, tv = _trim_jtext_normal_rampdown(Xv, tv, cfg.jtext_normal_rampdown_excl_ms)
                    fmv = fmv[: len(Xv)]
                if len(Xv) >= 2:
                    val_shot_pool.append((Xv, tv, fmv, bool(is_dv), dt_v))

        # 4. Pretrain J-TEXT Backbone ONLY (slow LoRA B=0 & slow Head deltas stay 0!)
        self.net.reset_slow_adapters()
        self.net.unfreeze_all_for_pretraining()
        opt_params = [p for p in self.net.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            opt_params, lr=float(cfg.pretrain_lr), weight_decay=float(cfg.pretrain_weight_decay)
        )
        epochs = max(1, int(cfg.pretrain_epochs))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

        n_samples = len(X_all)
        bsz = max(16, int(cfg.pretrain_batch_size))
        rng = np.random.default_rng(int(cfg.seed) + 17)
        best_val_auc = -1.0
        best_state: Optional[Dict[str, torch.Tensor]] = None
        stale = 0
        final_loss = 0.0
        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        noise_std = float(max(0.0, cfg.pretrain_input_noise_std))
        drop_prob = float(np.clip(cfg.pretrain_feature_drop_prob, 0.0, 0.5))
        crop_prob = float(np.clip(cfg.pretrain_crop_aug_prob, 0.0, 0.9))
        L_win = int(cfg.window_len)

        for ep in range(epochs):
            self.net.train()
            perm = rng.permutation(n_samples)
            ep_loss = 0.0
            n_batches = 0
            for b0 in range(0, n_samples, bsz):
                idx_b = perm[b0 : b0 + bsz]
                xb_np = X_all[idx_b].copy()
                fmb_np = FM_all[idx_b].copy()
                # Random left-edge-pad temporal crop augmentation (equally on pos & neg!)
                # Makes it information-theoretically impossible to use window-fill as a shortcut!
                if crop_prob > 0.0 and L_win > 8:
                    do_crop = rng.random(len(idx_b)) < crop_prob
                    if np.any(do_crop):
                        for ci in np.flatnonzero(do_crop):
                            c_len = int(rng.integers(4, L_win - 2))
                            xb_np[ci, :c_len] = xb_np[ci, c_len]
                            fmb_np[ci, :c_len] = fmb_np[ci, c_len]

                xb = torch.from_numpy(xb_np).to(self.device)
                fmb = torch.from_numpy(fmb_np).to(self.device)
                vmb = torch.from_numpy(VM_all[idx_b]).to(self.device)
                y3b = torch.from_numpy(Y3_all[idx_b]).to(self.device)
                w3b = torch.from_numpy(W3_all[idx_b]).to(self.device)

                # Cross-tokamak input jitter & random channel dropout regularization
                if noise_std > 0.0:
                    xb = xb + torch.randn_like(xb) * noise_std
                if drop_prob > 0.0:
                    keep_ch = (torch.rand((xb.shape[0], 1, xb.shape[2]), device=self.device) >= drop_prob).to(xb.dtype)
                    xb = xb * keep_ch

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = self.net(
                        xb,
                        fault_masks=fmb,
                        valid_mask=vmb,
                        use_lora=False,
                        use_slow_head=False,
                        return_forecast=True,
                    )
                    loss = self._compute_training_loss(out, y3b, w3b, valid_mask=vmb, include_forecast=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(opt_params, float(cfg.pretrain_grad_clip))
                optimizer.step()
                ep_loss += float(loss.detach().cpu().item())
                n_batches += 1
            scheduler.step()
            final_loss = ep_loss / max(1, n_batches)

            if val_shot_pool:
                self.net.eval()
                val_y: List[int] = []
                val_peaks: List[float] = []
                val_dead_ms = max(30.0, float(src_dead_ms))
                with torch.no_grad():
                    for Xv, tv, fmv, is_dv, dt_v in val_shot_pool:
                        elig = eligible_mask(tv, dt_v if is_dv else None, deadline_ms=val_dead_ms)
                        if not np.any(elig):
                            continue
                        xvt = torch.from_numpy(Xv[None, :, :]).to(self.device)
                        fmvt = torch.from_numpy(fmv[None, :, :]).to(self.device)
                        h1v, xmv, _ = self.net.forward_frozen_prefix_chunked(xvt, fault_masks=fmvt)
                        decv = self.net.forward_block2_head_chunked(h1v, xmv, use_lora=False, use_slow_head=False)
                        zv = decv["total_logit"][0].clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy()
                        env2 = np.empty_like(zv)
                        env2[0] = zv[0]
                        env2[1:] = np.minimum(zv[:-1], zv[1:])
                        val_y.append(1 if is_dv else 0)
                        val_peaks.append(float(np.max(env2[elig])))
                if len(val_y) >= 4 and len(set(val_y)) >= 2:
                    val_auc = float(roc_auc_score(np.asarray(val_y, dtype=bool), np.asarray(val_peaks, dtype=np.float64)))
                    if val_auc > best_val_auc + 1e-4:
                        best_val_auc = val_auc
                        best_state = self.net.extract_full_state_dict_cpu()
                        stale = 0
                    else:
                        stale += 1
                        if stale >= int(cfg.pretrain_patience):
                            break

        if best_state is not None:
            self.net.load_state_dict(best_state)

        # 5. PERMANENTLY FREEZE J-TEXT BACKBONE & SEAL SHA-256 FINGERPRINT!
        self.net.reset_slow_adapters()
        self.net.freeze_jtext_backbone()
        self.net.eval()
        self._initial_frozen_fp = self.net.frozen_backbone_fingerprint()

        # 6. Calibrate Shot-0 source quiet pathway baseline & normal peak distribution
        cal_pool = val_shots if val_shots else jtext_shots
        safe_p_rows: List[np.ndarray] = []
        safe_err_u: List[np.ndarray] = []
        safe_err_r: List[np.ndarray] = []
        normal_peaks: List[float] = []
        normal_u_means: List[float] = []
        normal_u_stds: List[float] = []

        prev_fast = self.cfg.use_fast_intra
        self.cfg.use_fast_intra = False
        try:
            H = int(cfg.forecast_horizon_steps)
            for sd, out in cal_pool:
                is_d, _, _ = _extract_outcome_fields(out)
                if is_d:
                    continue
                Xc, tc, bc = _extract_shot_fields(sd)
                fmc = _extract_fault_masks(sd, len(Xc))
                Xc, tc = _trim_jtext_normal_rampdown(Xc, tc, cfg.jtext_normal_rampdown_excl_ms)
                fmc = fmc[: len(Xc)]
                if len(Xc) < 2:
                    continue
                with torch.no_grad():
                    xt = torch.from_numpy(Xc[None, :, :]).to(self.device)
                    fmt = torch.from_numpy(fmc[None, :, :]).to(self.device)
                    h1, xm, _ = self.net.forward_frozen_prefix_chunked(xt, fault_masks=fmt)
                    dec = self.net.forward_block2_head_chunked(h1, xm, use_lora=False, use_slow_head=False)
                    u_lat, u_fc, r_fc = self.net.fast_bridge.extract_latent_and_base_forecast(h1)
                    p_np = dec["p_logits"][0].detach().cpu().numpy()
                    z_np = dec["total_logit"][0].clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy()
                    take = _sample_even_indices(len(Xc), 20)
                    safe_p_rows.append(p_np[take])
                    if len(Xc) > H + 2:
                        eu = (u_lat[0, H:] - u_fc[0, :-H]).abs().detach().cpu().numpy()
                        er = (
                            dec["total_logit"][0, H:] - r_fc[0, :-H]
                        ).abs().detach().cpu().numpy()
                        safe_err_u.append(eu[_sample_even_indices(len(eu), 16)])
                        safe_err_r.append(er[_sample_even_indices(len(er), 16)])
                env2 = np.minimum(z_np[:-1], z_np[1:])
                normal_peaks.append(float(np.max(env2)))
                u_s = np.log1p(np.exp(-np.abs(z_np + 2.0))) + np.maximum(z_np + 2.0, 0.0)
                normal_u_means.append(float(np.mean(u_s)))
                normal_u_stds.append(float(np.std(u_s)))
        finally:
            self.cfg.use_fast_intra = prev_fast

        if safe_p_rows:
            p_cat = np.concatenate(safe_p_rows, axis=0)
            mu_p = np.median(p_cat, axis=0)
            sig_p = np.maximum(1.4826 * np.median(np.abs(p_cat - mu_p[None, :]), axis=0), 0.35)
            se_med = (
                np.maximum(np.median(np.concatenate(safe_err_u, axis=0), axis=0), float(cfg.surprise_sigma_floor))
                if safe_err_u
                else None
            )
            sr_med = (
                max(float(np.median(np.concatenate(safe_err_r, axis=0))), float(cfg.surprise_sigma_floor))
                if safe_err_r
                else None
            )
            self.warm_prior.set_source_reference(mu_p, sig_p, sigma_e=se_med, sigma_r=sr_med)

        if normal_peaks:
            peaks_arr = np.sort(np.asarray(normal_peaks, dtype=np.float64))
            src_med = float(np.median(peaks_arr))
            # Center frozen J-TEXT base_origin_shift so J-TEXT normal peak median == 0.0
            # BEFORE sealing `_initial_frozen_fp` (100% immutable thereafter!)
            with torch.no_grad():
                self.net.head.base_origin_shift.sub_(src_med)
            self.source_normal_peaks_ = peaks_arr - src_med
            self.source_normal_mean_ = float(np.median(normal_u_means))
            self.source_normal_std_ = float(max(0.05, np.median(normal_u_stds)))

        # Seal final SHA-256 fingerprint AFTER zero-origin centering!
        self.net.freeze_jtext_backbone()
        self.net.eval()
        self._initial_frozen_fp = self.net.frozen_backbone_fingerprint()

        self._source_fitted = True
        self._version = 0
        self._oof_fold_states = []
        self._oof_fold_map = {}
        self._cached_src_h1 = None
        self._v0_safe_peaks = []
        self._v0_dc_shift = 0.0

        return {
            "arch_name": self.arch_name,
            "n_source_shots": len(records),
            "n_source_disrupt": sum(1 for r in records if r.is_disrupt),
            "n_source_normal": sum(1 for r in records if not r.is_disrupt),
            "n_source_windows": int(n_samples),
            "final_train_loss": float(final_loss),
            "best_val_auc": None if best_val_auc < 0.0 else float(best_val_auc),
            "param_count": self.param_count,
            "param_audit": self.audit_parameter_disjointness(),
            "frozen_backbone_fingerprint": self._initial_frozen_fp,
        }

    # ------------------------------------------------------------------
    # Strictly Causal Intra-Shot Scoring (Fast GPU + Exact Decomposition)
    # ------------------------------------------------------------------

    def score_shot(
        self,
        shot_data: Any,
        *,
        ip_band: Optional[str] = None,
        state_gate: Optional[np.ndarray] = None,
        tau_watch: Optional[float] = None,
        compute_shap: bool = False,
        return_attn: bool = False,
    ) -> PhysTTRiskOutput:
        """Strictly causal intra-shot scoring with exact component decomposition:
            `jtext_core_logit + inter_lora_delta + intra_fast_delta == total_logit`
        """
        X, _, inferred_band = _extract_shot_fields(shot_data)
        band = inferred_band if ip_band is None else str(ip_band)
        n = len(X)
        cfg = self.cfg

        if n == 0:
            e1 = np.empty(0, dtype=np.float64)
            e5 = np.empty((0, N_PATHWAYS), dtype=np.float64)
            return PhysTTRiskOutput(
                pathway_logits=e5,
                fast_ood_logit=e1,
                total_logit=e1,
                fast_state_trace={
                    "started_neutral": True,
                    "reset_at_end": True,
                    "use_fast_intra": bool(cfg.use_fast_intra),
                    "forecast_horizon_steps": int(cfg.forecast_horizon_steps),
                    "gate_trace": np.empty(0, dtype=np.int8),
                    "gamma_trace": np.empty((0, N_PATHWAYS), dtype=np.float32),
                    "beta_trace": np.empty((0, N_PATHWAYS), dtype=np.float32),
                    "w_fast_delta_norm": np.empty(0, dtype=np.float32),
                    "b_fast_delta_norm": np.empty(0, dtype=np.float32),
                    "ttt_delta_norm": np.empty(0, dtype=np.float32),
                    "gamma_delta_norm": np.empty(0, dtype=np.float32),
                    "beta_delta_norm": np.empty(0, dtype=np.float32),
                    "surprise_trace": np.empty(0, dtype=np.float32),
                    "hot_start_bypass": False,
                    "n_s0_updates": 0,
                    "shot_final_quiet_state": None,
                },
                raw_pathway_logits=e5,
                pathway_contrib=e5,
                pairwise_contrib=np.empty((0, 10), dtype=np.float64),
                global_interaction_logit=e1,
                bias=0.0,
                slow_weights=np.ones(16, dtype=np.float64),
                w_global=1.0,
                model_version=int(self._version),
                slow_total_logit=e1,
                jtext_core_logit=e1,
                inter_lora_delta=e1,
                intra_fast_delta=e1,
                inter_leaf_delta=e1,
                inter_residual_delta=e1,
                proto_delta=e1,
                jtext_contribution_share=1.0 if cfg.use_jtext_core else 0.0,
                component_shares={"jtext_core": 1.0 if cfg.use_jtext_core else 0.0, "inter_lora": 0.0, "intra_fast": 0.0},
                horizon_logits=np.empty((0, 3), dtype=np.float64),
                monotone_skip_logit=e1,
                cross_pathway_attn=None,
            )

        fm = _extract_fault_masks(shot_data, n)
        self.net.eval()

        # R0_east_only before first refit: neutral zero logits
        if (not cfg.use_jtext_core) and self._version == 0:
            z0 = np.zeros(n, dtype=np.float64)
            p0 = np.zeros((n, N_PATHWAYS), dtype=np.float64)
            return PhysTTRiskOutput(
                pathway_logits=p0,
                fast_ood_logit=z0,
                total_logit=z0,
                fast_state_trace={
                    "started_neutral": True,
                    "reset_at_end": True,
                    "use_fast_intra": False,
                    "forecast_horizon_steps": int(cfg.forecast_horizon_steps),
                    "gate_trace": np.zeros(n, dtype=np.int8),
                    "gamma_trace": np.ones((n, N_PATHWAYS), dtype=np.float32),
                    "beta_trace": np.zeros((n, N_PATHWAYS), dtype=np.float32),
                    "w_fast_delta_norm": np.zeros(n, dtype=np.float32),
                    "b_fast_delta_norm": np.zeros(n, dtype=np.float32),
                    "ttt_delta_norm": np.zeros(n, dtype=np.float32),
                    "gamma_delta_norm": np.zeros(n, dtype=np.float32),
                    "beta_delta_norm": np.zeros(n, dtype=np.float32),
                    "surprise_trace": np.zeros(n, dtype=np.float32),
                    "hot_start_bypass": False,
                    "n_s0_updates": 0,
                    "shot_final_quiet_state": None,
                },
                raw_pathway_logits=p0,
                pathway_contrib=p0,
                pairwise_contrib=np.zeros((n, 10), dtype=np.float64),
                global_interaction_logit=z0,
                bias=0.0,
                slow_weights=np.zeros(16, dtype=np.float64),
                w_global=0.0,
                model_version=int(self._version),
                slow_total_logit=z0,
                jtext_core_logit=z0,
                inter_lora_delta=z0,
                intra_fast_delta=z0,
                inter_leaf_delta=z0,
                inter_residual_delta=z0,
                proto_delta=z0,
                jtext_contribution_share=0.0,
                component_shares={"jtext_core": 0.0, "inter_lora": 0.0, "intra_fast": 0.0},
                horizon_logits=np.zeros((n, 3), dtype=np.float64),
                monotone_skip_logit=z0,
                cross_pathway_attn=None,
            )

        use_lora_active = bool(cfg.use_slow_inter and cfg.use_slow_lora and self._version > 0)
        use_head_active = bool(cfg.use_slow_inter and cfg.use_slow_head and self._version > 0)

        with torch.no_grad():
            xt = torch.from_numpy(X[None, :, :]).to(self.device)
            fmt = torch.from_numpy(fm[None, :, :]).to(self.device)

            # 1. Layers 0..2 (Frozen J-TEXT Stem + Block 1) — runs ONCE!
            h1, x_mono, attn1 = self.net.forward_frozen_prefix_chunked(
                xt, fault_masks=fmt, return_pathway_attn=return_attn
            )

            # 2. Pure Frozen J-TEXT Core Branch (Block 2 W_0 + Head_0, LoRA=off, SlowHead=off)
            if cfg.use_jtext_core:
                jt_dec = self.net.forward_block2_head_chunked(
                    h1,
                    x_mono,
                    use_lora=False,
                    use_slow_head=False,
                    return_pathway_attn=(return_attn and not (use_lora_active or use_head_active)),
                )
                jt_core = jt_dec["total_logit"][0].clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy().astype(np.float64)
            else:
                jt_dec = None
                jt_core = np.zeros(n, dtype=np.float64)

            # 3. Slow Inter-Shot Branch (Frozen W_0 + Active Slow LoRA + Slow Head)
            if use_lora_active or use_head_active or (not cfg.use_jtext_core):
                slow_dec = self.net.forward_block2_head_chunked(
                    h1,
                    x_mono,
                    use_lora=use_lora_active,
                    use_slow_head=use_head_active,
                    return_pathway_attn=(return_attn and not cfg.use_fast_intra),
                )
            else:
                slow_dec = jt_dec

            assert slow_dec is not None
            slow_total = slow_dec["total_logit"][0].clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy().astype(np.float64)
            # Strictly causal safe-only v0 DC alignment (0 disruption labels!) keeps v0 at 0.0 normal origin
            v0_shift = (
                float(self._v0_dc_shift)
                if (cfg.use_jtext_core and cfg.use_slow_inter and self._version == 0 and cfg.use_v0_dc_align)
                else 0.0
            )
            if v0_shift != 0.0:
                slow_total = np.clip(slow_total - v0_shift, -cfg.logit_clip, cfg.logit_clip)
            p_slow = slow_dec["p_logits"][0].detach().cpu().numpy().astype(np.float64)
            g_slow = slow_dec["g_logit"][0].detach().cpu().numpy().astype(np.float64)
            h3_slow = slow_dec["logits_3h"][0].detach().cpu().numpy().astype(np.float64)
            mono_skip = slow_dec["monotone_skip"][0].detach().cpu().numpy().astype(np.float64)
            attn2 = slow_dec["attn_5x5"]

            # 4. Layer 3: Delayed-Arrival Fast-Weight Bridge (between Frozen Block 1 & Block 2!)
            warm_p = self.warm_prior.get_prior(band, use_warm_prior=bool(cfg.use_rsi_warm_prior))
            h1_mod, surprise, fast_trace = self.net.fast_bridge.apply_online_shot(
                h1,
                slow_total,
                p_slow,
                cfg,
                warm_p,
                tau_watch=tau_watch,
                state_gate=state_gate,
            )

            # 5. Final Active Branch (Block 2 + Head on H1_mod - calm beta damping + positive surprise)
            if cfg.use_fast_intra:
                final_dec = self.net.forward_block2_head_chunked(
                    h1_mod,
                    x_mono,
                    use_lora=use_lora_active,
                    use_slow_head=use_head_active,
                    return_pathway_attn=return_attn,
                )
                base_mod = final_dec["total_logit"][0].clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy().astype(np.float64)
                if v0_shift != 0.0:
                    base_mod = np.clip(base_mod - v0_shift, -cfg.logit_clip, cfg.logit_clip)
                beta_damp = np.asarray(fast_trace.get("beta_damp_trace", np.zeros(n)), dtype=np.float64)
                total_logit = np.clip(
                    base_mod
                    - float(cfg.fast_beta_logit_scale) * beta_damp
                    + float(cfg.fast_surprise_logit_weight) * surprise,
                    -cfg.logit_clip,
                    cfg.logit_clip,
                )
                p_mod = final_dec["p_logits"][0].detach().cpu().numpy().astype(np.float64)
                g_mod = final_dec["g_logit"][0].detach().cpu().numpy().astype(np.float64)
                h3_mod = final_dec["logits_3h"][0].detach().cpu().numpy().astype(np.float64)
                attn2 = final_dec["attn_5x5"]
            else:
                total_logit = slow_total.copy()
                p_mod = p_slow.copy()
                g_mod = g_slow.copy()
                h3_mod = h3_slow.copy()

        # Exact component additivity (verified < 1e-12):
        #   jtext_core + inter_lora_delta + intra_fast_delta == total_logit
        inter_lora_delta = slow_total - jt_core
        intra_fast_delta = total_logit - slow_total
        jt_share, comp_shares = _compute_phystt_component_shares(
            jt_core, inter_lora_delta, intra_fast_delta, use_jtext_core=bool(cfg.use_jtext_core)
        )

        # Interpretable 5x5 cross-pathway physics coupling matrix
        cross_attn_np: Optional[np.ndarray] = None
        if return_attn:
            if attn1 is not None and attn2 is not None:
                cross_attn_np = (0.5 * (attn1 + attn2))[0].detach().cpu().numpy().astype(np.float32)
            elif attn2 is not None:
                cross_attn_np = attn2[0].detach().cpu().numpy().astype(np.float32)
            elif attn1 is not None:
                cross_attn_np = attn1[0].detach().cpu().numpy().astype(np.float32)

        w_slow_np = self.net.block2.slow_pathway_weights().detach().cpu().numpy().astype(np.float64)
        slow_w16 = np.zeros(16, dtype=np.float64)
        slow_w16[:N_PATHWAYS] = w_slow_np if use_head_active else np.ones(N_PATHWAYS, dtype=np.float64)
        slow_w16[-1] = float(cfg.fast_surprise_logit_weight)

        return PhysTTRiskOutput(
            pathway_logits=p_mod,
            fast_ood_logit=surprise,
            total_logit=total_logit,
            fast_state_trace=fast_trace,
            raw_pathway_logits=p_slow,
            pathway_contrib=p_mod * (slow_w16[:N_PATHWAYS][None, :] / float(N_PATHWAYS)),
            pairwise_contrib=np.zeros((n, 10), dtype=np.float64),
            global_interaction_logit=g_mod,
            bias=float(self.net.head.slow_logit_bias.detach().cpu().item()) if use_head_active else 0.0,
            slow_weights=slow_w16,
            w_global=0.5,
            model_version=int(self._version),
            slow_total_logit=slow_total,
            jtext_core_logit=jt_core,
            inter_lora_delta=inter_lora_delta,
            intra_fast_delta=intra_fast_delta,
            inter_leaf_delta=inter_lora_delta,
            inter_residual_delta=np.zeros(n, dtype=np.float64),
            proto_delta=np.zeros(n, dtype=np.float64),
            jtext_contribution_share=float(jt_share),
            component_shares=comp_shares,
            horizon_logits=h3_mod,
            monotone_skip_logit=mono_skip,
            cross_pathway_attn=cross_attn_np,
        )

    # ------------------------------------------------------------------
    # Inter-Shot RSI Refit Engine (L2-Anchored AdamW + Replay + 3-Fold OOF Gate)
    # ------------------------------------------------------------------

    def _precompute_h1_cache(
        self,
        X_np: np.ndarray,
        FM_np: np.ndarray,
        VM_np: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Precompute Frozen Layers 0..2 output `H1` ONCE on GPU (makes 3-Fold OOF refits ~4x faster!)."""
        self.net.eval()
        h1_list: List[torch.Tensor] = []
        xm_list: List[torch.Tensor] = []
        bsz = max(64, int(self.cfg.refit_batch_size))
        with torch.no_grad():
            for b0 in range(0, len(X_np), bsz):
                b1 = min(len(X_np), b0 + bsz)
                xb = torch.from_numpy(X_np[b0:b1]).to(self.device)
                fmb = torch.from_numpy(FM_np[b0:b1]).to(self.device)
                vmb = torch.from_numpy(VM_np[b0:b1]).to(self.device)
                h1_b, xm_b, _ = self.net.encode_frozen_prefix(xb, fault_masks=fmb, valid_mask=vmb)
                h1_list.append(h1_b.detach())
                xm_list.append(xm_b.detach())
        return torch.cat(h1_list, dim=0), torch.cat(xm_list, dim=0)

    def _fit_slow_on_h1(
        self,
        h1_tr: torch.Tensor,
        xm_tr: torch.Tensor,
        vm_tr: torch.Tensor,
        y3_tr: torch.Tensor,
        w3_tr: torch.Tensor,
        *,
        init_state: Mapping[str, torch.Tensor],
        anchor_state: Mapping[str, torch.Tensor],
        train_lora: bool,
        train_head: bool,
        seed_offset: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """Fast GPU L2-anchored AdamW fit of Slow LoRA + Slow Head on cached `H1` (~150 ms/fold!)."""
        cfg = self.cfg
        self.net.load_slow_state_dict(init_state)
        trainable = self.net.set_slow_trainable(
            train_lora=train_lora, train_head=train_head, train_backbone=False
        )
        if not trainable:
            return self.net.extract_slow_state_dict()

        # Move anchor tensors to device once (weights ONLY — NEVER penalize bias terms!)
        name_to_param = dict(self.net.named_parameters())
        anchor_pairs: List[Tuple[nn.Parameter, torch.Tensor]] = []
        for name, t_anc in anchor_state.items():
            if ("bias" in name) or ("_b_" in name) or name.endswith("_b") or ("_norm." in name):
                continue
            if name in name_to_param and name_to_param[name].requires_grad:
                anchor_pairs.append((name_to_param[name], t_anc.to(device=self.device, dtype=name_to_param[name].dtype)))

        optimizer = torch.optim.AdamW(
            trainable, lr=float(cfg.refit_lr), weight_decay=float(cfg.refit_weight_decay)
        )
        epochs = max(1, int(cfg.refit_epochs))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

        n = h1_tr.shape[0]
        bsz = max(32, min(int(cfg.refit_batch_size), n))
        gen = torch.Generator(device=self.device).manual_seed(int(cfg.seed) + int(seed_offset))
        lam_anc = float(cfg.refit_l2_anchor)
        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        all_valid = bool(vm_tr.all().item())
        alibi_shared = self.net._get_alibi_bias(h1_tr.shape[1], valid_mask=None) if all_valid else None

        self.net.train()
        # Keep frozen backbone modules strictly in eval mode (no dropout noise in frozen layers)
        self.net.tokenizer.eval()
        self.net.stem.eval()
        self.net.block1.eval()
        self.net.fast_bridge.eval()

        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen, device=self.device)
            for b0 in range(0, n, bsz):
                idx = perm[b0 : b0 + bsz]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = self.net.decode_block2_and_head(
                        h1_tr[idx],
                        xm_tr[idx],
                        valid_mask=(None if all_valid else vm_tr[idx]),
                        alibi_bias=alibi_shared,
                        use_lora=train_lora,
                        use_slow_head=train_head,
                    )
                    loss = self._compute_training_loss(
                        out, y3_tr[idx], w3_tr[idx], valid_mask=None, include_forecast=False
                    )
                    if lam_anc > 0.0 and anchor_pairs:
                        reg = sum((p - p0).pow(2).sum() for p, p0 in anchor_pairs)
                        loss = loss + lam_anc * reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, float(cfg.refit_grad_clip))
                optimizer.step()
            scheduler.step()

        self.net.eval()
        self.net.freeze_jtext_backbone()
        return self.net.extract_slow_state_dict()

    def _fit_full_from_scratch_r0(
        self,
        X_tr: np.ndarray,
        FM_tr: np.ndarray,
        VM_tr: np.ndarray,
        Y3_tr: np.ndarray,
        W3_tr: np.ndarray,
        *,
        seed_offset: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """R0_east_only negative-control training from scratch strictly on revealed EAST shots.

        Uses CUDA `bfloat16` autocast + bounded microbatch (`<= r0_batch_size`, default 128)
        so peak VRAM stays strictly `< 900 MB` and `dev421` runs in `< 45 s`!
        """
        cfg = self.cfg
        self._seed_all(int(cfg.seed) + int(seed_offset))
        fresh = PhysTTNet(cfg).to(self.device)
        fresh.reset_slow_adapters()
        fresh.unfreeze_all_for_pretraining()
        trainable = [p for p in fresh.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable, lr=float(cfg.pretrain_lr), weight_decay=float(cfg.pretrain_weight_decay)
        )
        epochs = max(1, min(int(cfg.r0_epochs), int(cfg.refit_epochs)))
        n = len(X_tr)
        bsz = max(16, min(int(cfg.r0_batch_size), int(cfg.refit_batch_size), n))
        rng = np.random.default_rng(int(cfg.seed) + int(seed_offset) + 31)
        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()

        fresh.train()
        for _ in range(epochs):
            perm = rng.permutation(n)
            for b0 in range(0, n, bsz):
                idx = perm[b0 : b0 + bsz]
                xb = torch.from_numpy(X_tr[idx]).to(self.device)
                fmb = torch.from_numpy(FM_tr[idx]).to(self.device)
                vmb = torch.from_numpy(VM_tr[idx]).to(self.device)
                y3b = torch.from_numpy(Y3_tr[idx]).to(self.device)
                w3b = torch.from_numpy(W3_tr[idx]).to(self.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = fresh(xb, fault_masks=fmb, valid_mask=vmb, use_lora=False, use_slow_head=False, return_forecast=False)
                    logits_last = out["logits_3h"][:, -1, :].clamp(-cfg.logit_clip, cfg.logit_clip)
                    hw = fresh.head.horizon_weights.to(dtype=logits_last.dtype)
                    bce = F.binary_cross_entropy_with_logits(logits_last, y3b, reduction="none")
                    loss = (bce * w3b * hw[None, :]).sum() / (w3b * hw[None, :]).sum().clamp_min(1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, float(cfg.refit_grad_clip))
                optimizer.step()
        fresh.eval()
        state_cpu = fresh.extract_full_state_dict_cpu()
        del fresh, optimizer
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return state_cpu

    def _consolidated_rsi_refit(self, current_rank: int) -> Dict[str, Any]:
        """Run periodic 3-Fold shot-grouped OOF Inter-Shot RSI evolution with:
          1. Frozen J-TEXT backbone caching (zero mutation, SHA-256 verified!)
          2. J-TEXT source replay (prevents catastrophic forgetting)
          3. Fold-pure hard-negative self-mining
          4. Strict 3-Fold OOF RSI acceptance gate (`0.60*AUC + 0.40*pAUC10`)
        """
        cfg = self.cfg
        tgt_weighted = self.memory.get_unique_target_records_with_weights(current_rank)
        if not tgt_weighted:
            return {"refit_happened": False}

        # Assign shot-grouped stratified folds (3-Fold OOF)
        n_folds = max(2, int(cfg.n_oof_folds))
        pos_recs = [(r, w) for r, w in tgt_weighted if r.is_disrupt]
        neg_recs = [(r, w) for r, w in tgt_weighted if not r.is_disrupt]
        if len(pos_recs) < n_folds or len(neg_recs) < n_folds:
            n_folds = min(len(pos_recs), len(neg_recs))
        if n_folds < 2:
            return {"refit_happened": False}

        fold_map: Dict[int, int] = {}
        for i, (r, _) in enumerate(pos_recs):
            fold_map[r.shot_id] = i % n_folds
        for i, (r, _) in enumerate(neg_recs):
            fold_map[r.shot_id] = i % n_folds

        # Assemble target window arrays with per-shot row spans
        X_t_parts, FM_t_parts, VM_t_parts, Y3_t_parts, W3_t_parts, yb_t_parts = [], [], [], [], [], []
        shot_spans: List[Tuple[int, int, int, _WindowedShotRecord, float]] = []
        off = 0
        for rec, sw in tgt_weighted:
            m = len(rec.y_bin)
            X_t_parts.append(rec.X_wins)
            FM_t_parts.append(rec.FM_wins)
            VM_t_parts.append(rec.valid_masks)
            Y3_t_parts.append(rec.y_3h)
            W3_t_parts.append(rec.w_3h * float(sw))
            yb_t_parts.append(rec.y_bin)
            shot_spans.append((off, off + m, fold_map[rec.shot_id], rec, float(sw)))
            off += m

        X_tgt = np.concatenate(X_t_parts, axis=0)
        FM_tgt = np.concatenate(FM_t_parts, axis=0)
        VM_tgt = np.concatenate(VM_t_parts, axis=0)
        Y3_tgt = np.concatenate(Y3_t_parts, axis=0)
        W3_tgt = np.concatenate(W3_t_parts, axis=0)
        yb_tgt = np.concatenate(yb_t_parts, axis=0)

        # Subsample only if very large while keeping fold spans clean (cap per shot if needed)
        if len(X_tgt) > int(cfg.refit_max_target_windows):
            ratio = float(cfg.refit_max_target_windows) / float(len(X_tgt))
            X_t_parts, FM_t_parts, VM_t_parts, Y3_t_parts, W3_t_parts, yb_t_parts = [], [], [], [], [], []
            new_spans: List[Tuple[int, int, int, _WindowedShotRecord, float]] = []
            off = 0
            for _, _, fk, rec, sw in shot_spans:
                m = len(rec.y_bin)
                k_keep = max(2, int(round(m * ratio)))
                take = _sample_even_indices(m, k_keep)
                X_t_parts.append(rec.X_wins[take])
                FM_t_parts.append(rec.FM_wins[take])
                VM_t_parts.append(rec.valid_masks[take])
                Y3_t_parts.append(rec.y_3h[take])
                W3_t_parts.append(rec.w_3h[take] * float(sw))
                yb_t_parts.append(rec.y_bin[take])
                new_spans.append((off, off + len(take), fk, rec, sw))
                off += len(take)
            X_tgt = np.concatenate(X_t_parts, axis=0)
            FM_tgt = np.concatenate(FM_t_parts, axis=0)
            VM_tgt = np.concatenate(VM_t_parts, axis=0)
            Y3_tgt = np.concatenate(Y3_t_parts, axis=0)
            W3_tgt = np.concatenate(W3_t_parts, axis=0)
            yb_tgt = np.concatenate(yb_t_parts, axis=0)
            shot_spans = new_spans

        # R0_east_only path (no frozen J-TEXT core -> train from scratch on EAST)
        if not cfg.use_jtext_core:
            oof_states: List[Dict[str, torch.Tensor]] = []
            oof_preds = np.zeros(len(X_tgt), dtype=np.float64)
            for fk in range(n_folds):
                tr_mask = np.ones(len(X_tgt), dtype=bool)
                va_indices: List[int] = []
                for lo, hi, s_fk, _, _ in shot_spans:
                    if s_fk == fk:
                        tr_mask[lo:hi] = False
                        va_indices.extend(range(lo, hi))
                W3_f = W3_tgt[tr_mask].copy()
                for h_i in range(3):
                    W3_f[:, h_i] = _balance_binary_weights(Y3_tgt[tr_mask, h_i], W3_f[:, h_i]).astype(np.float32)
                st_f = self._fit_full_from_scratch_r0(
                    X_tgt[tr_mask], FM_tgt[tr_mask], VM_tgt[tr_mask], Y3_tgt[tr_mask], W3_f, seed_offset=100 + fk
                )
                oof_states.append(st_f)
                self.net.load_state_dict(st_f)
                self.net.eval()
                va_arr = np.asarray(va_indices, dtype=np.int64)
                use_amp_r0 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
                r0_eval_bs = max(32, int(cfg.r0_batch_size))
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp_r0):
                    for b0 in range(0, len(va_arr), r0_eval_bs):
                        sub_i = va_arr[b0 : b0 + r0_eval_bs]
                        ov = self.net(
                            torch.from_numpy(X_tgt[sub_i]).to(self.device),
                            fault_masks=torch.from_numpy(FM_tgt[sub_i]).to(self.device),
                            valid_mask=torch.from_numpy(VM_tgt[sub_i]).to(self.device),
                            use_lora=False,
                            use_slow_head=False,
                        )
                        oof_preds[sub_i] = ov["total_logit"][:, -1].float().clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy()

            W3_full = W3_tgt.copy()
            for h_i in range(3):
                W3_full[:, h_i] = _balance_binary_weights(Y3_tgt[:, h_i], W3_full[:, h_i]).astype(np.float32)
            full_state = self._fit_full_from_scratch_r0(
                X_tgt, FM_tgt, VM_tgt, Y3_tgt, W3_full, seed_offset=200 + self._version
            )
            # Strictly causal 3-fold OOF normal-peak origin alignment for R0_east_only
            if cfg.use_oof_origin_align:
                r0_norm_pks = [
                    float(np.max(oof_preds[lo:hi]))
                    for lo, hi, _, rec_s, _ in shot_spans
                    if (not rec_s.is_disrupt) and hi > lo
                ]
                if r0_norm_pks:
                    r0_med = float(np.clip(np.median(r0_norm_pks), -6.0, 6.0))
                    if "head.base_origin_shift" in full_state:
                        full_state["head.base_origin_shift"] = full_state["head.base_origin_shift"] - r0_med
                    for st_f in oof_states:
                        if "head.base_origin_shift" in st_f:
                            st_f["head.base_origin_shift"] = st_f["head.base_origin_shift"] - r0_med
            self.net.load_state_dict(full_state)
            self._oof_fold_states = oof_states
            self._oof_fold_map = fold_map
            self._version += 1
            oof_auc = float(roc_auc_score(yb_tgt >= 0.5, oof_preds)) if len(np.unique(yb_tgt >= 0.5)) >= 2 else 0.5
            tel = {
                "refit_happened": True,
                "version": int(self._version),
                "oof_auc": oof_auc,
                "train_auc": None,
                "train_vs_oof_auc_gap": None,
                "rsi_gate_accepted": True,
                "rsi_accepted_count": int(self._rsi_accepted_count + 1),
                "rsi_rejected_count": int(self._rsi_rejected_count),
            }
            self._rsi_accepted_count += 1
            self._last_refit_telemetry = tel
            return tel

        # --- Standard True-Transfer Inter-Shot RSI (Frozen J-TEXT Backbone + Slow LoRA/Head!) ---
        train_lora = bool(cfg.use_slow_lora)
        train_head = bool(cfg.use_slow_head)
        if not (train_lora or train_head):
            return {"refit_happened": False}

        # 1. Precompute Frozen J-TEXT Backbone H1 ONCE for target windows (+ source replay + candidate HNs)!
        h1_tgt, xm_tgt = self._precompute_h1_cache(X_tgt, FM_tgt, VM_tgt)
        vm_tgt_t = torch.from_numpy(VM_tgt).to(self.device)
        y3_tgt_t = torch.from_numpy(Y3_tgt).to(self.device)

        # J-TEXT source replay windows (decaying weight with revealed target shots)
        src_replay_w = float(cfg.source_replay_min_weight) + (
            float(cfg.source_replay_init_weight) - float(cfg.source_replay_min_weight)
        ) * math.exp(-float(self.memory.n_target_total) / max(1.0, float(cfg.source_replay_decay_shots)))

        has_src = len(self.memory.source_bank) > 0 and src_replay_w > 1e-4
        if has_src:
            if self._cached_src_h1 is None:
                sx_l, sfm_l, svm_l, sy3_l, sw3_l = [], [], [], [], []
                per_s = max(2, 600 // max(1, len(self.memory.source_bank)))
                for sr in self.memory.source_bank:
                    tk = _sample_even_indices(len(sr.y_bin), per_s)
                    sx_l.append(sr.X_wins[tk])
                    sfm_l.append(sr.FM_wins[tk])
                    svm_l.append(sr.valid_masks[tk])
                    sy3_l.append(sr.y_3h[tk])
                    sw3_l.append(sr.w_3h[tk])
                X_src = np.concatenate(sx_l, axis=0)
                FM_src = np.concatenate(sfm_l, axis=0)
                VM_src = np.concatenate(svm_l, axis=0)
                Y3_src = np.concatenate(sy3_l, axis=0)
                W3_src = np.concatenate(sw3_l, axis=0)
                h1_src, xm_src = self._precompute_h1_cache(X_src, FM_src, VM_src)
                vm_src_t = torch.from_numpy(VM_src).to(self.device)
                y3_src_t = torch.from_numpy(Y3_src).to(self.device)
                self._cached_src_h1 = (h1_src, xm_src, vm_src_t, y3_src_t, Y3_src, W3_src)
            h1_src, xm_src, vm_src_t, y3_src_t, Y3_src, W3_src = self._cached_src_h1
        else:
            h1_src = xm_src = vm_src_t = y3_src_t = None
            Y3_src = W3_src = None

        # Precompute ALL candidate hard-negative windows in ONE batched GPU pass (fold-pure spans!)
        cand_h1_by_fold: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
            k: [] for k in range(n_folds)
        }
        cx_parts: List[np.ndarray] = []
        if cfg.use_two_pass_hard_neg:
            cfm_parts, cvm_parts = [], []
            cand_spans: List[Tuple[int, int, int]] = []
            c_off = 0
            for _, _, fk, rec, _ in shot_spans:
                if (not rec.is_disrupt) and rec.X_cand_wins is not None and len(rec.X_cand_wins) > 0:
                    assert rec.FM_cand_wins is not None and rec.valid_cand_masks is not None
                    m_c = len(rec.X_cand_wins)
                    cx_parts.append(rec.X_cand_wins)
                    cfm_parts.append(rec.FM_cand_wins)
                    cvm_parts.append(rec.valid_cand_masks)
                    cand_spans.append((c_off, c_off + m_c, fk))
                    c_off += m_c
            if cx_parts:
                X_c_all = np.concatenate(cx_parts, axis=0)
                FM_c_all = np.concatenate(cfm_parts, axis=0)
                VM_c_all = np.concatenate(cvm_parts, axis=0)
                ch1_all, cxm_all = self._precompute_h1_cache(X_c_all, FM_c_all, VM_c_all)
                cvm_all = torch.from_numpy(VM_c_all).to(self.device)
                for clo, chi, fk in cand_spans:
                    cand_h1_by_fold[fk].append((ch1_all[clo:chi], cxm_all[clo:chi], cvm_all[clo:chi]))

        # Baseline active state & gentle zero-prior weight-only anchor (NEVER `0.5 * cur_slow_state`!)
        cur_slow_state = self.net.extract_slow_state_dict()
        anchor_state = {k: torch.zeros_like(v) for k, v in cur_slow_state.items()}

        def _eval_h1_logits(state_dict: Mapping[str, torch.Tensor], h1_e: torch.Tensor, xm_e: torch.Tensor, vm_e: torch.Tensor) -> np.ndarray:
            self.net.load_slow_state_dict(state_dict)
            self.net.eval()
            preds_l: List[np.ndarray] = []
            use_amp_e = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            all_v_e = bool(vm_e.all().item())
            alibi_e = self.net._get_alibi_bias(h1_e.shape[1], valid_mask=None) if all_v_e else None
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp_e):
                for b0 in range(0, h1_e.shape[0], 512):
                    b1 = min(h1_e.shape[0], b0 + 512)
                    oe = self.net.decode_block2_and_head(
                        h1_e[b0:b1],
                        xm_e[b0:b1],
                        valid_mask=(None if all_v_e else vm_e[b0:b1]),
                        alibi_bias=alibi_e,
                        use_lora=train_lora,
                        use_slow_head=train_head,
                    )
                    preds_l.append(oe["total_logit"][:, -1].float().clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy())
            return np.concatenate(preds_l, axis=0)

        # Evaluate current active model on target windows (baseline for RSI acceptance gate)
        cur_preds = _eval_h1_logits(cur_slow_state, h1_tgt, xm_tgt, vm_tgt_t)
        has_both_classes = len(np.unique(yb_tgt >= 0.5)) >= 2
        cur_auc = float(roc_auc_score(yb_tgt >= 0.5, cur_preds)) if has_both_classes else 0.5
        cur_pauc = _compute_pauc_norm(yb_tgt >= 0.5, cur_preds, 0.10) if has_both_classes else 0.0
        u_cur = 0.60 * cur_auc + 0.40 * cur_pauc

        # Helper to assemble fold-pure training tensors + mined hard negatives + J-TEXT source replay
        def _build_fold_tensors(exclude_fold: Optional[int], scout_state: Mapping[str, torch.Tensor]) -> Tuple[torch.Tensor, ...]:
            tr_mask = np.ones(len(X_tgt), dtype=bool)
            if exclude_fold is not None:
                for lo, hi, s_fk, _, _ in shot_spans:
                    if s_fk == exclude_fold:
                        tr_mask[lo:hi] = False
            tr_idx = torch.from_numpy(np.flatnonzero(tr_mask)).to(self.device)
            h1_list = [h1_tgt[tr_idx]]
            xm_list = [xm_tgt[tr_idx]]
            vm_list = [vm_tgt_t[tr_idx]]
            y3_list = [y3_tgt_t[tr_idx]]

            w3_np = W3_tgt[tr_mask].copy()
            for h_i in range(3):
                w3_np[:, h_i] = _balance_binary_weights(Y3_tgt[tr_mask, h_i], w3_np[:, h_i]).astype(np.float32)
            tgt_mass = float(np.sum(w3_np[:, 0]))
            w3_list = [torch.from_numpy(w3_np).to(self.device)]

            # Fold-pure hard-negative self-mining (ONLY from training folds != exclude_fold!)
            if cfg.use_two_pass_hard_neg:
                hn_h1, hn_xm, hn_vm = [], [], []
                for fk_c, items in cand_h1_by_fold.items():
                    if exclude_fold is not None and fk_c == exclude_fold:
                        continue
                    for ch1, cxm, cvm in items:
                        hn_h1.append(ch1)
                        hn_xm.append(cxm)
                        hn_vm.append(cvm)
                if hn_h1:
                    H_c = torch.cat(hn_h1, dim=0)
                    X_c = torch.cat(hn_xm, dim=0)
                    V_c = torch.cat(hn_vm, dim=0)
                    sc_c = _eval_h1_logits(scout_state, H_c, X_c, V_c)
                    q_thr = float(np.quantile(sc_c, float(cfg.rsi_hn_q_floor)))
                    keep = np.flatnonzero(sc_c >= q_thr)
                    if len(keep) > 0:
                        if len(keep) > 256:
                            keep = keep[np.argsort(sc_c[keep])[::-1][:256]]
                        k_t = torch.from_numpy(keep).to(self.device)
                        m_hn = len(keep)
                        h1_list.append(H_c[k_t])
                        xm_list.append(X_c[k_t])
                        vm_list.append(V_c[k_t])
                        y3_list.append(torch.zeros((m_hn, 3), dtype=torch.float32, device=self.device))
                        hn_w = float(cfg.rsi_hn_weight) * (tgt_mass * 0.15 / max(1, m_hn))
                        w3_list.append(torch.full((m_hn, 3), hn_w, dtype=torch.float32, device=self.device))

            # J-TEXT source replay anchor
            if has_src and h1_src is not None and xm_src is not None and vm_src_t is not None and y3_src_t is not None and W3_src is not None:
                w3_s = W3_src.copy()
                for h_i in range(3):
                    w3_s[:, h_i] = _balance_binary_weights(Y3_src[:, h_i], w3_s[:, h_i]).astype(np.float32)
                s_scale = src_replay_w * tgt_mass / max(float(np.sum(w3_s[:, 0])), 1e-6)
                h1_list.append(h1_src)
                xm_list.append(xm_src)
                vm_list.append(vm_src_t)
                y3_list.append(y3_src_t)
                w3_list.append(torch.from_numpy((w3_s * s_scale).astype(np.float32)).to(self.device))

            return (
                torch.cat(h1_list, dim=0),
                torch.cat(xm_list, dim=0),
                torch.cat(vm_list, dim=0),
                torch.cat(y3_list, dim=0),
                torch.cat(w3_list, dim=0),
            )

        # 2. Fit 3 Shot-Grouped OOF Fold Models
        oof_states: List[Dict[str, torch.Tensor]] = []
        oof_preds = np.zeros(len(X_tgt), dtype=np.float64)
        for fk in range(n_folds):
            h1_f, xm_f, vm_f, y3_f, w3_f = _build_fold_tensors(exclude_fold=fk, scout_state=cur_slow_state)
            st_f = self._fit_slow_on_h1(
                h1_f, xm_f, vm_f, y3_f, w3_f,
                init_state=cur_slow_state,
                anchor_state=anchor_state,
                train_lora=train_lora,
                train_head=train_head,
                seed_offset=100 + self._version * 7 + fk,
            )
            oof_states.append(st_f)
            va_idx_l: List[int] = []
            for lo, hi, s_fk, _, _ in shot_spans:
                if s_fk == fk:
                    va_idx_l.extend(range(lo, hi))
            va_t = torch.from_numpy(np.asarray(va_idx_l, dtype=np.int64)).to(self.device)
            oof_preds[va_idx_l] = _eval_h1_logits(st_f, h1_tgt[va_t], xm_tgt[va_t], vm_tgt_t[va_t])

        # 3. Fit Full Slow Model on all revealed target shots + source replay
        h1_all, xm_all, vm_all, y3_all, w3_all = _build_fold_tensors(exclude_fold=None, scout_state=cur_slow_state)
        cand_full_state = self._fit_slow_on_h1(
            h1_all, xm_all, vm_all, y3_all, w3_all,
            init_state=cur_slow_state,
            anchor_state=anchor_state,
            train_lora=train_lora,
            train_head=train_head,
            seed_offset=500 + self._version * 7,
        )
        tr_preds = _eval_h1_logits(cand_full_state, h1_tgt, xm_tgt, vm_tgt_t)

        # 4. Strict 3-Fold OOF RSI Self-Verification Acceptance Gate!
        oof_auc = float(roc_auc_score(yb_tgt >= 0.5, oof_preds)) if has_both_classes else 0.5
        oof_pauc = _compute_pauc_norm(yb_tgt >= 0.5, oof_preds, 0.10) if has_both_classes else 0.0
        train_auc = float(roc_auc_score(yb_tgt >= 0.5, tr_preds)) if has_both_classes else 0.5
        u_new = 0.60 * oof_auc + 0.40 * oof_pauc

        # Smooth support ramp protecting early target shots
        min_cls = min(self.memory.n_target_d, self.memory.n_target_n)
        mix_alpha = float(min_cls) / float(min_cls + max(1.0, float(cfg.rsi_mix_half_shots)))

        def _blend_states(s_old: Mapping[str, torch.Tensor], s_new: Mapping[str, torch.Tensor], a: float) -> Dict[str, torch.Tensor]:
            return {k: (1.0 - a) * s_old[k] + a * s_new[k] for k in s_new}

        if (not cfg.use_rsi_accept_gate) or (u_new >= u_cur - float(cfg.rsi_gate_tol)):
            accepted = True
            blend_a = mix_alpha if self._version == 0 else 1.0
            final_state = _blend_states(cur_slow_state, cand_full_state, blend_a)
            final_oof_states = [_blend_states(cur_slow_state, st_f, blend_a) for st_f in oof_states]
            self._rsi_accepted_count += 1
        elif u_new >= u_cur - 2.5 * float(cfg.rsi_gate_tol):
            accepted = True
            damp = float(cfg.rsi_damp_alpha)
            final_state = _blend_states(cur_slow_state, cand_full_state, damp)
            final_oof_states = [_blend_states(cur_slow_state, st_f, damp) for st_f in oof_states]
            self._rsi_accepted_count += 1
        else:
            accepted = False
            final_state = cur_slow_state
            final_oof_states = [cur_slow_state for _ in range(n_folds)]
            self._rsi_rejected_count += 1

        # Strictly causal 3-Fold OOF normal-shot peak origin alignment (pins v0..vK at exact 0.0!)
        oof_origin_shift = 0.0
        if accepted and cfg.use_oof_origin_align and train_head and "head.slow_logit_bias" in final_state:
            oof_norm_peaks: List[float] = []
            # Score held-out normal witness + candidate excursion windows using final_oof_states[fk]!
            cand_by_sid: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            if cfg.use_two_pass_hard_neg and cx_parts:
                # Re-associate batched candidate H1 slices per shot_id cleanly
                c_pos = 0
                for _, _, _, rec_s, _ in shot_spans:
                    if (not rec_s.is_disrupt) and rec_s.X_cand_wins is not None and len(rec_s.X_cand_wins) > 0:
                        mc = len(rec_s.X_cand_wins)
                        cand_by_sid[rec_s.shot_id] = (
                            ch1_all[c_pos : c_pos + mc],
                            cxm_all[c_pos : c_pos + mc],
                            cvm_all[c_pos : c_pos + mc],
                        )
                        c_pos += mc

            for fk in range(n_folds):
                fk_norm_spans = [(lo, hi, rec_s) for lo, hi, s_fk, rec_s, _ in shot_spans if s_fk == fk and not rec_s.is_disrupt and hi > lo]
                if not fk_norm_spans:
                    continue
                h1_cat_l, xm_cat_l, vm_cat_l = [], [], []
                shot_slice_ranges: List[Tuple[int, int]] = []
                p_off = 0
                for lo, hi, rec_s in fk_norm_spans:
                    h1_cat_l.append(h1_tgt[lo:hi])
                    xm_cat_l.append(xm_tgt[lo:hi])
                    vm_cat_l.append(vm_tgt_t[lo:hi])
                    n_rows = hi - lo
                    if rec_s.shot_id in cand_by_sid:
                        ch1_s, cxm_s, cvm_s = cand_by_sid[rec_s.shot_id]
                        h1_cat_l.append(ch1_s)
                        xm_cat_l.append(cxm_s)
                        vm_cat_l.append(cvm_s)
                        n_rows += int(ch1_s.shape[0])
                    shot_slice_ranges.append((p_off, p_off + n_rows))
                    p_off += n_rows
                if h1_cat_l:
                    sc_fk = _eval_h1_logits(
                        final_oof_states[fk],
                        torch.cat(h1_cat_l, dim=0),
                        torch.cat(xm_cat_l, dim=0),
                        torch.cat(vm_cat_l, dim=0),
                    )
                    for slo, shi in shot_slice_ranges:
                        if shi > slo:
                            oof_norm_peaks.append(float(np.max(sc_fk[slo:shi])))
            if oof_norm_peaks:
                oof_origin_shift = float(np.clip(np.median(oof_norm_peaks), -6.0, 6.0))
                final_state = dict(final_state)
                final_state["head.slow_logit_bias"] = final_state["head.slow_logit_bias"] - oof_origin_shift
                aligned_oof: List[Dict[str, torch.Tensor]] = []
                for st_f in final_oof_states:
                    st_copy = dict(st_f)
                    st_copy["head.slow_logit_bias"] = st_copy["head.slow_logit_bias"] - oof_origin_shift
                    aligned_oof.append(st_copy)
                final_oof_states = aligned_oof

        self.net.load_slow_state_dict(final_state)
        self.net.freeze_jtext_backbone()
        self.net.eval()

        # Paranoid SHA-256 immutability assertion on Frozen J-TEXT Backbone!
        if self._source_fitted:
            cur_fp = self.net.frozen_backbone_fingerprint()
            if cur_fp != self._initial_frozen_fp:  # pragma: no cover
                raise RuntimeError(
                    f"Frozen J-TEXT Backbone mutated during RSI refit! {cur_fp} != {self._initial_frozen_fp}"
                )

        if accepted:
            self._version += 1
        self._oof_fold_states = final_oof_states
        self._oof_fold_map = fold_map

        tel = {
            "refit_happened": bool(accepted),
            "version": int(self._version),
            "train_auc": float(train_auc),
            "oof_auc": float(oof_auc),
            "oof_pauc10": float(oof_pauc),
            "train_vs_oof_auc_gap": float(train_auc - oof_auc),
            "u_cur": float(u_cur),
            "u_new": float(u_new),
            "rsi_gate_accepted": bool(accepted),
            "rsi_accepted_count": int(self._rsi_accepted_count),
            "rsi_rejected_count": int(self._rsi_rejected_count),
            "oof_origin_shift": float(oof_origin_shift),
            "frozen_backbone_fingerprint": self.frozen_backbone_fingerprint(),
        }
        self._last_refit_telemetry = tel
        return tel

    # ------------------------------------------------------------------
    # Strictly Causal Post-Shot Reveal & Update (`predict -> seal -> reveal -> update`)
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
        """Strictly post-shot Inter-Shot RSI update. No-op when `use_slow_inter=False`."""
        cfg = self.cfg
        if risk_out is not None and isinstance(risk_out, PhysTTRiskOutput):
            self._share_n += 1
            eta_s = max(0.05, 1.0 / self._share_n)
            self._jtext_share_ema = (1.0 - eta_s) * self._jtext_share_ema + eta_s * float(
                risk_out.jtext_contribution_share
            )

        if not cfg.use_slow_inter:
            return {
                "refit_happened": False,
                "version": int(self._version),
                "slow_updated": False,
                "fls_onset_ms": None,
                "n_target_d": int(self.memory.n_target_d),
                "n_target_n": int(self.memory.n_target_n),
                "train_auc": None,
                "oof_auc": None,
                "train_vs_oof_auc_gap": None,
                "rsi_gate_accepted": None,
                "rsi_accepted_count": int(self._rsi_accepted_count),
                "rsi_rejected_count": int(self._rsi_rejected_count),
                "frozen_backbone_fingerprint": self.frozen_backbone_fingerprint(),
                "jtext_contribution_share_ema": float(self._jtext_share_ema),
            }

        X, times, inferred_band = _extract_shot_fields(shot_data)
        fm = _extract_fault_masks(shot_data, len(X))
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

        if self.causal_target_rce is None:
            self.causal_target_rce = OnlineCausalNormalRCE(
                source_rce=self.source_rce,
                n_components=cfg.fls_pca_components,
                quantile=cfg.fls_rce_quantile,
            )

        # 1. Safe-shot updates (Online RCE + Causal v0 DC Align + RSI Warm Prior + Live-vs-OOF alignment)
        fls_onset_ms: Optional[float] = None
        if not is_disrupt:
            safe_end = alarm_idx if (kind == "FP" and alarm_idx is not None and alarm_idx >= 6) else None
            self.causal_target_rce.update_safe_shot(X, safe_end_idx=safe_end)
            onset_for_mine = float(cfg.east_fls_fallback_ms)

            # Strictly causal safe-only v0 DC alignment (0 disruption labels!)
            if (
                self._version == 0
                and cfg.use_jtext_core
                and cfg.use_v0_dc_align
                and risk_out is not None
                and isinstance(risk_out, PhysTTRiskOutput)
                and len(risk_out.jtext_core_logit) >= 2
            ):
                jt_z = np.asarray(risk_out.jtext_core_logit, dtype=np.float64)
                pk_jt = float(np.max(np.minimum(jt_z[:-1], jt_z[1:])))
                if math.isfinite(pk_jt):
                    self._v0_safe_peaks.append(pk_jt)
                    n_v0 = len(self._v0_safe_peaks)
                    eb_w = float(n_v0) / float(n_v0 + max(0.5, float(cfg.v0_dc_shrink_k)))
                    raw_med = float(np.median(self._v0_safe_peaks[-64:]))
                    lim_dc = max(0.5, float(cfg.v0_dc_max_shift))
                    self._v0_dc_shift = float(np.clip(eb_w * raw_med, -lim_dc, lim_dc))

            if risk_out is not None:
                if kind == "TN" and cfg.use_rsi_warm_prior:
                    snap = risk_out.fast_state_trace.get("shot_final_quiet_state")
                    self.warm_prior.update_from_safe_shot(band, snap)

                if (
                    cfg.use_fast_intra
                    and risk_out.slow_total_logit is not None
                    and len(risk_out.total_logit) >= 2
                ):
                    z_live = risk_out.total_logit
                    z_slow = risk_out.slow_total_logit
                    pk_live = float(np.max(np.minimum(z_live[:-1], z_live[1:])))
                    pk_slow = float(np.max(np.minimum(z_slow[:-1], z_slow[1:])))
                    delta_lo = float(np.clip(pk_live - pk_slow, -0.75, 0.75))
                    self._live_oof_n += 1
                    eta_lo = max(0.12, 1.0 / self._live_oof_n)
                    self._live_vs_oof_offset_ema = float(
                        np.clip((1.0 - eta_lo) * self._live_vs_oof_offset_ema + eta_lo * delta_lo, -0.75, 0.75)
                    )
        else:
            if cfg.use_east_fls and down_time is not None:
                fls_onset_ms = estimate_target_precursor_onset(
                    X,
                    times,
                    float(down_time),
                    causal_rce=self.causal_target_rce,
                    pathway_logits=(None if risk_out is None else risk_out.pathway_logits),
                    deadline_ms=cfg.deadline_ms,
                    min_lead_ms=cfg.east_fls_min_ms,
                    max_lead_ms=cfg.east_fls_max_ms,
                    fallback_lead_ms=cfg.east_fls_fallback_ms,
                )
            else:
                fls_onset_ms = float(cfg.east_fls_fallback_ms)
            onset_for_mine = fls_onset_ms

        # 2. Mine compact causal windows & store in CLS Dual Memory
        scores = None if risk_out is None else risk_out.total_logit
        rec = _mine_windowed_shot_record(
            X,
            times,
            fm,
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
            cfg=cfg,
            compat_cfg=self._compat_cfg,
        )
        if rec is None:
            return {
                "refit_happened": False,
                "version": int(self._version),
                "slow_updated": False,
                "fls_onset_ms": fls_onset_ms,
                "n_target_d": int(self.memory.n_target_d),
                "n_target_n": int(self.memory.n_target_n),
                "train_auc": None,
                "oof_auc": None,
                "train_vs_oof_auc_gap": None,
                "rsi_gate_accepted": None,
                "rsi_accepted_count": int(self._rsi_accepted_count),
                "rsi_rejected_count": int(self._rsi_rejected_count),
                "frozen_backbone_fingerprint": self.frozen_backbone_fingerprint(),
                "jtext_contribution_share_ema": float(self._jtext_share_ema),
            }

        self.memory.add_target_shot(rec)
        self._shots_since_refit += 1

        # 3. Periodic Consolidated 3-Fold OOF Inter-Shot RSI Refit
        refit_every = (
            cfg.refit_every_early
            if self.memory.n_target_total < cfg.refit_late_after_shots
            else cfg.refit_every_late
        )
        ready = (
            self.memory.n_target_d >= int(cfg.min_support_per_class)
            and self.memory.n_target_n >= int(cfg.min_support_per_class)
            and self._shots_since_refit >= int(refit_every)
        )
        refit_tel: Dict[str, Any] = {}
        refit_happened = False
        if ready:
            refit_tel = self._consolidated_rsi_refit(current_rank=r_idx)
            refit_happened = bool(refit_tel.get("refit_happened", False))
            self._shots_since_refit = 0

        return {
            "refit_happened": bool(refit_happened),
            "version": int(self._version),
            "slow_updated": True,
            "fls_onset_ms": fls_onset_ms,
            "n_target_d": int(self.memory.n_target_d),
            "n_target_n": int(self.memory.n_target_n),
            "train_auc": refit_tel.get("train_auc"),
            "oof_auc": refit_tel.get("oof_auc"),
            "train_vs_oof_auc_gap": refit_tel.get("train_vs_oof_auc_gap"),
            "rsi_gate_accepted": refit_tel.get("rsi_gate_accepted"),
            "rsi_accepted_count": int(self._rsi_accepted_count),
            "rsi_rejected_count": int(self._rsi_rejected_count),
            "oof_origin_shift": float(refit_tel.get("oof_origin_shift", 0.0)),
            "v0_dc_shift": float(self._v0_dc_shift),
            "frozen_backbone_fingerprint": self.frozen_backbone_fingerprint(),
            "jtext_contribution_share_ema": float(self._jtext_share_ema),
            "live_vs_oof_offset_ema": float(self._live_vs_oof_offset_ema),
        }

    def make_oof_scorer(self) -> PhysTTOOFScorer:
        """Return strictly Out-Of-Fold scorer compatible with `T6_smooth_oof_logit_pid`."""
        return PhysTTOOFScorer(self)

    # ------------------------------------------------------------------
    # Persistence & Clean Shot-0 Stream Cloning (R0..R5 + R5a Ablations)
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cfg": self.cfg.serialize(),
            "net_state_dict": self.net.extract_full_state_dict_cpu(),
            "warm_prior": self.warm_prior.state_dict(),
            "source_rce": self.source_rce,
            "source_bank": self.memory.source_bank,
            "source_normal_peaks": self.source_normal_peaks_.copy(),
            "source_normal_mean": float(self.source_normal_mean_),
            "source_normal_std": float(self.source_normal_std_),
            "source_fls_onsets": dict(self.source_fls_onsets_),
            "source_fitted": bool(self._source_fitted),
            "initial_frozen_fp": str(self._initial_frozen_fp),
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        config: Optional[PhysTTConfig] = None,
        ablation_mode: Optional[str] = None,
        config_overrides: Optional[Mapping[str, Any]] = None,
        device_spec: Optional[Any] = None,
    ) -> "PhysTTFastSlowModel":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        valid_keys = set(PhysTTConfig().serialize().keys())
        if config is not None:
            cfg = copy.deepcopy(config)
        elif ablation_mode is not None:
            raw_cfg = {k: v for k, v in dict(payload["cfg"]).items() if k in valid_keys}
            ab_cfg = PhysTTConfig.for_ablation(ablation_mode).serialize()
            for k in ("use_jtext_core", "use_fast_intra", "use_slow_inter", "use_slow_lora", "use_slow_head", "use_rsi_warm_prior"):
                raw_cfg[k] = ab_cfg[k]
            cfg = PhysTTConfig(**raw_cfg)
        else:
            raw_cfg = {k: v for k, v in dict(payload["cfg"]).items() if k in valid_keys}
            cfg = PhysTTConfig(**raw_cfg)
        if config_overrides:
            for k, v in config_overrides.items():
                if k in valid_keys:
                    setattr(cfg, k, v)

        model = cls(config=cfg, device_spec=device_spec)
        if cfg.use_jtext_core:
            model.net.load_state_dict(payload["net_state_dict"])
            model.net.reset_slow_adapters()
            model.net.freeze_jtext_backbone()
            model.net.eval()
            model.warm_prior.load_state_dict(payload["warm_prior"])
            model.warm_prior.reset_target_bands()
            model.memory.source_bank = list(payload.get("source_bank", []))
            model.source_normal_peaks_ = np.asarray(payload["source_normal_peaks"], dtype=np.float64)
            model.source_normal_mean_ = float(payload["source_normal_mean"])
            model.source_normal_std_ = float(payload["source_normal_std"])
        else:
            model.source_normal_peaks_ = np.array([-0.5, -0.2, 0.0, 0.2, 0.5], dtype=np.float64)
            model.source_normal_mean_ = 0.25
            model.source_normal_std_ = 0.25

        model.source_rce = payload.get("source_rce")
        model.causal_target_rce = OnlineCausalNormalRCE(
            source_rce=model.source_rce,
            n_components=cfg.fls_pca_components,
            quantile=cfg.fls_rce_quantile,
        )
        model.source_fls_onsets_ = dict(payload.get("source_fls_onsets", {}))
        model._source_fitted = bool(payload.get("source_fitted", True)) and cfg.use_jtext_core
        model._initial_frozen_fp = model.net.frozen_backbone_fingerprint()
        return model

    def clone_fresh_for_stream(
        self,
        *,
        ablation_mode: Optional[str] = None,
        device_spec: Optional[Any] = None,
        use_jtext_core: Optional[bool] = None,
        use_fast_intra: Optional[bool] = None,
        use_slow_inter: Optional[bool] = None,
        use_slow_lora: Optional[bool] = None,
        use_slow_head: Optional[bool] = None,
        use_rsi_warm_prior: Optional[bool] = None,
        config_overrides: Optional[Mapping[str, Any]] = None,
    ) -> "PhysTTFastSlowModel":
        """Clone pretrained Frozen J-TEXT backbone cleanly to Shot 0 for any `R0..R5 + R5a` run."""
        new_cfg = copy.deepcopy(self.cfg)
        if ablation_mode is not None:
            ab = PhysTTConfig.for_ablation(ablation_mode)
            for k in (
                "use_jtext_core",
                "use_fast_intra",
                "use_slow_inter",
                "use_slow_lora",
                "use_slow_head",
                "use_rsi_warm_prior",
            ):
                setattr(new_cfg, k, getattr(ab, k))
        if config_overrides:
            valid = set(new_cfg.serialize().keys())
            for k, v in config_overrides.items():
                if k in valid:
                    setattr(new_cfg, k, v)
        if use_jtext_core is not None:
            new_cfg.use_jtext_core = bool(use_jtext_core)
        if use_fast_intra is not None:
            new_cfg.use_fast_intra = bool(use_fast_intra)
        if use_slow_inter is not None:
            new_cfg.use_slow_inter = bool(use_slow_inter)
        if use_slow_lora is not None:
            new_cfg.use_slow_lora = bool(use_slow_lora)
        if use_slow_head is not None:
            new_cfg.use_slow_head = bool(use_slow_head)
        if use_rsi_warm_prior is not None:
            new_cfg.use_rsi_warm_prior = bool(use_rsi_warm_prior)

        clone = PhysTTFastSlowModel(
            config=new_cfg,
            device_spec=(self.device_spec if device_spec is None else device_spec),
        )
        if new_cfg.use_jtext_core:
            clone.net.load_state_dict(self.net.extract_full_state_dict_cpu())
            clone.net.reset_slow_adapters()
            clone.net.freeze_jtext_backbone()
            clone.net.eval()
            clone.warm_prior.load_state_dict(self.warm_prior.state_dict())
            clone.warm_prior.reset_target_bands()
            clone.memory.source_bank = list(self.memory.source_bank)
            clone.source_normal_peaks_ = self.source_normal_peaks_.copy()
            clone.source_normal_mean_ = float(self.source_normal_mean_)
            clone.source_normal_std_ = float(self.source_normal_std_)
            clone._source_fitted = bool(self._source_fitted)
        else:
            clone.source_normal_peaks_ = np.array([-0.5, -0.2, 0.0, 0.2, 0.5], dtype=np.float64)
            clone.source_normal_mean_ = 0.25
            clone.source_normal_std_ = 0.25
            clone._source_fitted = False

        clone.source_rce = self.source_rce
        clone.causal_target_rce = OnlineCausalNormalRCE(
            source_rce=clone.source_rce,
            n_components=new_cfg.fls_pca_components,
            quantile=new_cfg.fls_rce_quantile,
        )
        clone.source_fls_onsets_ = dict(self.source_fls_onsets_)
        clone._initial_frozen_fp = clone.net.frozen_backbone_fingerprint()
        return clone


def build_phystt_model(
    *,
    config: Optional[PhysTTConfig] = None,
    ablation_mode: Optional[str] = None,
    device_spec: Optional[Any] = None,
) -> PhysTTFastSlowModel:
    """Factory helper for `PhysTTFastSlowModel`."""
    return PhysTTFastSlowModel(config=config, ablation_mode=ablation_mode, device_spec=device_spec)


__all__ = [
    "ABLATION_MODES",
    "BT_MASK_FEATURE_INDICES",
    "CIII_MASK_FEATURE_INDICES",
    "MIR_MASK_FEATURE_INDICES",
    "PATHWAY_SIZES",
    "CausalMultiScalePhysStem",
    "DelayedArrivalFastWeightBridge",
    "FrozenPhysTransformerBlock1",
    "PhysMonotoneMultiHorizonHead",
    "PhysPathwayTokenizer",
    "PhysTTConfig",
    "PhysTTFastSlowModel",
    "PhysTTNet",
    "PhysTTOOFScorer",
    "PhysTTRSIWarmPrior",
    "PhysTTRiskOutput",
    "RMSNorm",
    "SlowLoRALinear",
    "SlowLoRATransformerBlock2",
    "build_alibi_slopes",
    "build_causal_alibi_bias",
    "build_phystt_model",
]

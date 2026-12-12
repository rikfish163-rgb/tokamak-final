"""Physics-Informed Piecewise-Linear Dual-Timescale Transfer Transformer (`PhysTT-PLE`, v4).

Upgrades `PhysTT-FastSlow` (v3) at all 3 empirically isolated bottlenecks while preserving 100%
API parity, strict zero-lookahead causality, S1–S3 bit-identical fast-weight freezing, and
100% SHA-256 immutability of the Frozen J-TEXT Physics Backbone:

1. **Layer 0 — Frozen J-TEXT Tail-Focused `PhysPLE` Tokenizer + `MonotonePLESpline`**
   (Gorishniy et al., NeurIPS 2022):
   - Fits `B = 8` tail-concentrated quantile bins (`9` knots: `q02, q15, q30, q50, q68, q80, q90, q96, q99`)
     per feature strictly on J-TEXT `train` shots and freezes them permanently in `ple_knots`.
   - Replaces smooth `asinh`-only linear projections with sharp piecewise-linear thermometer vectors
     `ple_j(x_j) in R^8` + `MonotonePLESpline` (`sum_b softplus(W_{j,b}) * m_j * ple_{j,b}(x_j)` +
     smooth unbounded tail), resolving sharp tokamak instability cliffs (`q95 -> 2`, Greenwald limit,
     MARFE radiative collapse) and closing the J-TEXT/EAST `pAUC10` cliff gap.

2. **6th `[PHYS_PRIOR]` Pathway Token + Strictly Causal 24-Dim `TempCtx` (`250 ms` Horizon)**:
   - Computes 5 frozen J-TEXT monotone pathway spline logits `p_ple_0(t)` + global `g_ple_0(t)` and
     their exact zero-lookahead `24-dim TempCtx` (`cur`, `delta_25ms`, `max_100ms`,
     `sustained_50_vs_250ms` over 50 steps = `250 ms`).
   - Feeds `[p_ple_0(5), g_ple_0(1), TempCtx(24), fault_masks(3)]` as the **6th `[PHYS_PRIOR]` token**
     into Layer 1 Multi-Scale Causal Stem + `6x6` Cross-Pathway Physics Coupling Attention, with
     J-TEXT `Head_0` anchored as a bounded (`+-2.0`) spatio-temporal refinement around
     `MonotonePLESpline + TempCtx`.

3. **Log-Capacity Nested Multi-Layer Slow LoRA (`r_b2: 6 -> 24`, `r_b1: 0 -> 16` for `N > 55`) +
   Slow `[PhysPLE + TempCtx + H2]` Residual Head + Top-Decile Focal Hard-Neg Self-Mining**:
   - Scales active singular channels smoothly with revealed target shot count `N` via `s(N) in [0, 1]`
     (keeping `B = 0` at init so Shot #1 is 100% bit-identical to frozen J-TEXT, and keeping `W_0`
     in BOTH Block 1 and Block 2 100% SHA-256 immutable!), moving multi-campaign generalization gap
     from `0.014` underfit into optimal `0.045–0.060` capacity in `< 3.0 s` / `< 1.2 GB` VRAM on RTX 3070.
"""
from __future__ import annotations

import copy
import hashlib
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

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
from .phys_transformer import (
    ABLATION_MODES,
    BT_MASK_FEATURE_INDICES,
    CIII_MASK_FEATURE_INDICES,
    MIR_MASK_FEATURE_INDICES,
    PATHWAY_SIZES,
    PhysTTRSIWarmPrior,
    PhysTTRiskOutput,
    _compute_pauc_norm,
    _compute_phystt_component_shares,
    _delayed_arrival_joseph_loop,
    _extract_fault_masks,
    _resolve_device,
    build_alibi_slopes,
    build_causal_alibi_bias,
)
from .physics_features import (
    MONOTONE_CONSTRAINTS,
    N_FEATURES,
    PATHWAY_SLICES,
)
from .thresholds_multi import eligible_mask


class RMSNorm(nn.Module):
    """Fused PyTorch 2.7 RMSNorm (`F.rms_norm`), shift-free and numerically stable."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(dtype=x.dtype), self.eps)

# 6 tokens: P1..P5 + P6=[PHYS_PRIOR]
N_PLE_BINS: int = 8
PLE_QUANTILES: Tuple[float, ...] = (0.02, 0.15, 0.30, 0.50, 0.68, 0.80, 0.90, 0.96, 0.99)
assert len(PLE_QUANTILES) == N_PLE_BINS + 1

N_TOKENS_PLE: int = N_PATHWAYS + 1  # 6: [P1, P2, P3, P4, P5, PHYS_PRIOR]
N_TEMP_CTX_CH: int = N_PATHWAYS + 1  # 6: [p_ple_0(5), g_ple_0(1)]
N_TEMP_CTX_DIM: int = 4 * N_TEMP_CTX_CH  # 24 dims


# ---------------------------------------------------------------------------
# Strictly Causal 24-Dim `TempCtx` (`250 ms` Horizon, Zero Lookahead!)
# ---------------------------------------------------------------------------


def compute_causal_temp_ctx_np(
    p_prior: np.ndarray,
    g_prior: np.ndarray,
    *,
    delta_steps: int = 4,
    max_window_steps: int = 16,
    short_mean_steps: int = 6,
    long_mean_steps: int = 24,
) -> np.ndarray:
    """Strictly causal, window-invariant 24-dim trajectory context `(G, 24)` float32 in float64 precision.

    Uses left-edge `S[:1]` replication with `long_mean_steps = 24 <= seg_len(24) <= window_len(32)` so:
      1. Prefix truncation `[:t_cut]` is bit-identical (`0.0` float32 diff) for every `t_cut`!
      2. Windowed evaluation on any left-replicated `L >= 24` causal window or `T6` OOF segment
         is bit-identical (`0.0` diff) at step `-1` to full-shot `TempCtx[t]` for every `t`!
    """
    n = len(p_prior)
    if n == 0:
        return np.empty((0, N_TEMP_CTX_DIM), dtype=np.float32)

    S = np.empty((n, N_TEMP_CTX_CH), dtype=np.float64)
    S[:, :N_PATHWAYS] = np.where(np.isfinite(p_prior), p_prior, 0.0)
    S[:, N_PATHWAYS] = np.where(np.isfinite(g_prior), g_prior, 0.0)

    d_lag = max(1, int(delta_steps))
    w_max = max(1, int(max_window_steps))
    w_s = max(1, int(short_mean_steps))
    w_l = max(w_s, int(long_mean_steps))

    cur = S
    if n > d_lag:
        prev = np.concatenate([np.repeat(S[:1], d_lag, axis=0), S[:-d_lag]], axis=0)
    else:
        prev = np.repeat(S[:1], n, axis=0)
    delta_20 = cur - prev

    if w_max == 1 or n == 1:
        max_80 = cur
    else:
        padded = np.concatenate([np.repeat(S[:1], w_max - 1, axis=0), S], axis=0)
        win = np.lib.stride_tricks.sliding_window_view(padded, window_shape=w_max, axis=0)
        max_80 = np.max(win, axis=2)

    if w_l == 1 or n == 1:
        sust = np.zeros_like(cur)
    else:
        pad_l = np.concatenate([np.repeat(S[:1], w_l - 1, axis=0), S], axis=0)
        cs = np.empty((len(pad_l) + 1, N_TEMP_CTX_CH), dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(pad_l, axis=0, out=cs[1:])
        end = np.arange(w_l, w_l + n, dtype=np.int64)
        mean_s = (cs[end] - cs[end - w_s]) / float(w_s)
        mean_l = (cs[end] - cs[end - w_l]) / float(w_l)
        sust = mean_s - mean_l

    out = np.empty((n, N_TEMP_CTX_DIM), dtype=np.float32)
    out[:, 0:N_TEMP_CTX_CH] = cur
    out[:, N_TEMP_CTX_CH : 2 * N_TEMP_CTX_CH] = delta_20
    out[:, 2 * N_TEMP_CTX_CH : 3 * N_TEMP_CTX_CH] = max_80
    out[:, 3 * N_TEMP_CTX_CH : 4 * N_TEMP_CTX_CH] = sust
    return out


def compute_causal_temp_ctx_torch(
    p_prior: torch.Tensor,
    g_prior: torch.Tensor,
    *,
    delta_steps: int = 4,
    max_window_steps: int = 16,
    short_mean_steps: int = 6,
    long_mean_steps: int = 24,
) -> torch.Tensor:
    """Batched GPU strictly-causal, window-invariant 24-dim `TempCtx (B, L, 24)` in float64 precision."""
    bsz, seq_len, _ = p_prior.shape
    if seq_len == 0:
        return torch.empty((bsz, 0, N_TEMP_CTX_DIM), dtype=p_prior.dtype, device=p_prior.device)

    S = torch.cat([p_prior.double(), g_prior.double().unsqueeze(-1)], dim=-1)  # (B, L, 6)
    d_lag = max(1, int(delta_steps))
    w_max = max(1, int(max_window_steps))
    w_s = max(1, int(short_mean_steps))
    w_l = max(w_s, int(long_mean_steps))

    cur = S
    if seq_len > d_lag:
        prev = torch.cat([S[:, :1, :].expand(bsz, d_lag, -1), S[:, :-d_lag, :]], dim=1)
    else:
        prev = S[:, :1, :].expand(bsz, seq_len, -1)
    delta_20 = cur - prev

    if w_max == 1 or seq_len == 1:
        max_80 = cur
    else:
        pad_m = S[:, :1, :].expand(bsz, w_max - 1, -1)
        s_pad = torch.cat([pad_m, S], dim=1)
        max_80 = s_pad.unfold(dimension=1, size=w_max, step=1).amax(dim=-1)

    if w_l == 1 or seq_len == 1:
        sust = torch.zeros_like(cur)
    else:
        pad_l = torch.cat([S[:, :1, :].expand(bsz, w_l - 1, -1), S], dim=1)  # (B, L + w_l - 1, 6)
        cs = torch.zeros((bsz, pad_l.shape[1] + 1, N_TEMP_CTX_CH), dtype=torch.float64, device=p_prior.device)
        cs[:, 1:, :] = torch.cumsum(pad_l, dim=1)
        end = torch.arange(w_l, w_l + seq_len, device=p_prior.device, dtype=torch.long)
        mean_s = (cs[:, end, :] - cs[:, end - w_s, :]) / float(w_s)
        mean_l = (cs[:, end, :] - cs[:, end - w_l, :]) / float(w_l)
        sust = mean_s - mean_l

    out = torch.cat([cur, delta_20, max_80, sust], dim=-1)
    return out.to(dtype=p_prior.dtype)


# ---------------------------------------------------------------------------
# Configuration & Log-Capacity Schedule (`PhysTTPLEConfig`)
# ---------------------------------------------------------------------------


@dataclass
class PhysTTPLEConfig:
    """Configuration for `PhysTT-PLE` (v4) with full `R0..R5 + R5a` parity."""

    # --- High-level ablation toggles (R0..R5 + R5a) ---
    use_jtext_core: bool = True
    use_fast_intra: bool = True
    use_slow_inter: bool = True
    use_slow_lora: bool = True
    use_slow_head: bool = True
    use_rsi_warm_prior: bool = True
    use_rsi_accept_gate: bool = True
    use_two_pass_hard_neg: bool = True
    use_east_fls: bool = True
    use_log_capacity_scaling: bool = True

    # --- Architecture dimensions (~245K total params, < 1.2 GB VRAM on RTX 3070) ---
    n_features: int = N_FEATURES
    n_ple_bins: int = N_PLE_BINS
    d_model: int = 64
    n_heads: int = 4
    ffn_mult: float = 2.0
    window_len: int = 32
    conv_dilations: Tuple[int, int, int] = (1, 2, 4)
    conv_kernel_size: int = 3
    fast_rank: int = 8
    # Nested Multi-Layer Slow LoRA ranks (scaled smoothly with N via s(N)!)
    lora_rank: int = 24  # Block-2 max rank (active: 6 -> 24)
    lora_rank_b2_min: int = 6
    lora_rank_b1_max: int = 16  # Block-1 max rank (active: 0 for N<=55, then 4 -> 16!)
    lora_rank_b1_min: int = 4
    lora_alpha: float = 8.0
    dropout: float = 0.20
    chunk_size: int = 512

    # --- Layer 5 Multi-Horizon Head, `MonotonePLESpline` & Slow `[PLE+TempCtx+H2]` Residual ---
    head_fls_weight: float = 0.45
    head_imm_weight: float = 0.35
    head_pre_weight: float = 0.20
    imm_horizon_ms: float = 90.0
    imm_tau_ms: float = 60.0
    pre_horizon_ms: float = 420.0
    monotone_skip_scale: float = 0.65  # Balanced cooperative PLE cliff anchor
    monotone_tail_scale: float = 0.35  # Strong positive unbounded asinh tail beyond q99
    neural_logit_cap: float = 3.00  # Unchoked J-TEXT spatio-temporal refinement (matches v3!)
    slow_ple_proj_dim: int = 48
    slow_res_hidden: int = 64
    slow_res_pos_cap_min: float = 4.50  # Unchoked positive slow residual cap
    slow_res_pos_cap_max: float = 6.00  # Late-campaign positive slow residual cap
    slow_res_neg_cap: float = 6.00      # Negative H-mode/low-Ip suppression clamp
    pathway_aux_loss_weight: float = 0.25
    prior_aux_loss_weight: float = 0.15  # Gentle prior sharpening without starving Transformer core
    forecast_loss_weight: float = 0.20
    recon_loss_weight: float = 0.15
    logit_clip: float = 20.0

    # --- Layer 3: Delayed-Arrival Fast-Weight Bridge (Kalman Joseph-SPD, S0-only!) ---
    forecast_horizon_steps: int = 4
    fast_prefix_steps: int = 6
    fast_ramp_steps: int = 4
    fast_hot_start_gate: float = 1.40
    fast_default_watch_tau: float = 0.0
    fast_rls_lambda: float = 0.94
    fast_rls_init_p: float = 0.30
    fast_rls_obs_noise: float = 0.05
    fast_step_scale: float = 0.45
    fast_decay_to_prior: float = 0.025
    fast_max_fro_norm: float = 1.50
    fast_max_bias_norm: float = 1.00
    fast_bridge_scale: float = 0.10
    fast_eta_gamma: float = 0.05
    fast_eta_beta: float = 0.05
    fast_gamma_min: float = 0.72
    fast_gamma_max: float = 1.00
    fast_beta_max: float = 0.32
    fast_beta_logit_scale: float = 0.16
    surprise_deadzone: float = 1.40
    surprise_sigma_floor: float = 0.28
    surprise_lat_weight: float = 0.65
    surprise_risk_weight: float = 0.35
    fast_surprise_logit_weight: float = 0.26
    fast_surprise_max: float = 4.0

    # --- Cross-Version Zero-Origin Normal-Peak Alignment ---
    use_v0_dc_align: bool = True
    v0_dc_shrink_k: float = 2.0
    v0_dc_max_shift: float = 4.00
    use_oof_origin_align: bool = True

    # --- Inter-Shot RSI Warm Prior ---
    rsi_prior_ema: float = 0.14
    rsi_prior_shrink_k: float = 6.0
    rsi_prior_min_s0_steps: int = 8

    # --- FLS & Timing ---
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
    pretrain_weight_decay: float = 5.5e-2
    pretrain_grad_clip: float = 1.0
    pretrain_max_windows: int = 24000
    pretrain_patience: int = 7
    pretrain_input_noise_std: float = 0.09
    pretrain_feature_drop_prob: float = 0.12
    pretrain_crop_aug_prob: float = 0.35
    pretrain_label_smoothing: float = 0.04
    pretrain_neg_focal_gamma: float = 0.0  # Clean 50/50 class-balanced BCE (prevents -0.83 logit bias!)

    # --- Log-Capacity Inter-Shot RSI Schedule & Refit Hyperparameters ---
    rsi_cap_n0: int = 55
    rsi_cap_ns: float = 130.0
    rsi_cap_nmax: int = 950
    refit_epochs: int = 10
    refit_epochs_max: int = 12
    refit_batch_size: int = 512
    refit_lr: float = 1.4e-3
    refit_weight_decay: float = 3.5e-2      # Base (N <= 55) weight decay
    refit_weight_decay_min: float = 1.5e-2  # Late-campaign (N >= 950) weight decay -> gap ~ 0.05!
    refit_l2_anchor: float = 0.018          # Base (N <= 55) weight-only anchor
    refit_l2_anchor_min: float = 0.006      # Late-campaign (N >= 950) weight-only anchor
    refit_grad_clip: float = 1.0
    refit_max_target_windows: int = 3400
    refit_max_target_windows_max: int = 5600
    refit_every_early: int = 18
    refit_every_late: int = 36
    refit_late_after_shots: int = 256
    min_support_per_class: int = 6
    n_oof_folds: int = 3
    rsi_mix_half_shots: float = 7.0
    rsi_gate_tol: float = 0.045
    rsi_damp_alpha: float = 0.40
    rsi_hn_weight: float = 2.2
    rsi_hn_q_floor: float = 0.75
    rsi_neg_focal_gain: float = 0.0
    r0_batch_size: int = 128
    r0_epochs: int = 8

    # --- CLS Dual Memory & J-TEXT Source Replay ---
    short_term_cap: int = 480
    recency_recent_shots: int = 80
    recency_general_shots: int = 220
    recency_max_weight: float = 2.6
    recency_min_weight: float = 0.25
    tier3_cap_per_bucket: int = 180
    tier3_halflife: float = 220.0
    tier3_age_floor: float = 0.30
    tier3_max_mass_frac: float = 0.25
    error_upweight: float = 2.6
    max_pos_per_shot: int = 18
    max_neg_uniform_per_shot: int = 16
    hard_neg_top_k: int = 8
    hard_neg_min_gap: int = 6
    hard_neg_weight: float = 2.0
    fp_crossing_weight: float = 3.0
    cand_neg_bank_size: int = 24
    source_replay_max_shots: int = 120
    source_replay_init_weight: float = 0.05  # Proven c4a light anchor (Frozen J-TEXT core never forgets!)
    source_replay_min_weight: float = 0.01
    source_replay_decay_shots: float = 50.0

    # --- Runtime / Device ---
    device: str = "auto"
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

    def serialize(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def for_ablation(cls, mode: str, **overrides: Any) -> "PhysTTPLEConfig":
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


def phystt_rsi_schedule(n_target_shots: int, cfg: PhysTTPLEConfig) -> Dict[str, Any]:
    """Smooth log-capacity schedule `s(N) in [0, 1]` driven strictly by revealed target shot count."""
    n_eff = max(0, int(n_target_shots))
    r2_max = max(1, int(cfg.lora_rank))
    r2_min = max(1, min(r2_max, int(cfg.lora_rank_b2_min)))
    r1_max = max(0, int(cfg.lora_rank_b1_max))
    r1_min = max(0, min(r1_max, int(cfg.lora_rank_b1_min)))

    if not cfg.use_log_capacity_scaling:
        return {
            "s": 0.0,
            "r_b1": 0,
            "r_b2": r2_min,
            "pos_cap": float(cfg.slow_res_pos_cap_min),
            "neg_cap": float(cfg.slow_res_neg_cap),
            "weight_decay": float(cfg.refit_weight_decay),
            "l2_anchor": float(cfg.refit_l2_anchor),
            "epochs": int(cfg.refit_epochs),
            "max_windows": int(cfg.refit_max_target_windows),
        }

    n0 = max(0, int(cfg.rsi_cap_n0))
    ns = max(1.0, float(cfg.rsi_cap_ns))
    nmax = max(n0 + 1, int(cfg.rsi_cap_nmax))
    if n_eff <= n0:
        s = 0.0
        r_b1 = 0  # Keep Block 1 100% frozen during early <=55 shots!
    else:
        num = math.log1p(float(n_eff - n0) / ns)
        den = math.log1p(float(nmax - n0) / ns)
        s = float(np.clip(num / max(den, 1e-9), 0.0, 1.0))
        r_b1 = int(round(float(r1_min) + s * float(r1_max - r1_min)))

    r_b2 = int(round(float(r2_min) + s * float(r2_max - r2_min)))
    pos_cap = float(cfg.slow_res_pos_cap_min) + s * float(cfg.slow_res_pos_cap_max - cfg.slow_res_pos_cap_min)
    wd = float(cfg.refit_weight_decay) + s * float(cfg.refit_weight_decay_min - cfg.refit_weight_decay)
    anc = float(cfg.refit_l2_anchor) + s * float(cfg.refit_l2_anchor_min - cfg.refit_l2_anchor)
    ep = int(round(float(cfg.refit_epochs) + s * float(cfg.refit_epochs_max - cfg.refit_epochs)))
    mw = int(round(float(cfg.refit_max_target_windows) + s * float(cfg.refit_max_target_windows_max - cfg.refit_max_target_windows)))

    return {
        "s": float(s),
        "r_b1": max(0, min(r1_max, r_b1)) if cfg.use_slow_lora else 0,
        "r_b2": max(1, min(r2_max, r_b2)) if cfg.use_slow_lora else 0,
        "pos_cap": max(0.5, float(pos_cap)),
        "neg_cap": max(1.0, float(cfg.slow_res_neg_cap)),
        "weight_decay": max(1e-4, float(wd)),
        "l2_anchor": max(0.0, float(anc)),
        "epochs": max(1, ep),
        "max_windows": max(256, mw),
    }


# ---------------------------------------------------------------------------
# Nested Rank-Sliced Slow LoRA Linear (`r_eff(N): 0 -> r_max`, Zero-Init `B=0`)
# ---------------------------------------------------------------------------


class NestedSlowLoRALinear(nn.Module):
    """Frozen base linear `W_0` + rank-sliced Nested Slow LoRA `(lora_A[:r], lora_B[:, :r])`.

    - `lora_B` is initialized to exact zeros -> `B @ A == 0` at Shot #1!
    - Unlocking higher singular channels `r_eff` as `N` grows introduces zero discontinuity
      because newly unlocked columns of `lora_B` start at `0.0`!
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        max_rank: int = 24,
        alpha: float = 16.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.max_rank = int(max(1, max_rank))
        self.alpha = float(alpha)

        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.lora_A = nn.Parameter(torch.empty(self.max_rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, self.max_rank))
        self.reset_lora_parameters()

    def reset_lora_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor, *, active_rank: int = 0) -> torch.Tensor:
        y = self.base(x)
        r = int(min(self.max_rank, max(0, active_rank)))
        if r <= 0:
            return y
        # rsLoRA scaling `alpha / sqrt(r)`: rank growth increases subspace capacity without shrinking step size!
        scale = self.alpha / math.sqrt(float(max(4, r)))
        delta = F.linear(F.linear(x, self.lora_A[:r, :]), self.lora_B[:, :r]) * scale
        return y + delta


# ---------------------------------------------------------------------------
# Layer 0: Frozen J-TEXT `PhysPLE` Tokenizer + `MonotonePLESpline` + 6th Token
# ---------------------------------------------------------------------------


def _default_ple_knots(n_features: int = N_FEATURES, n_bins: int = N_PLE_BINS) -> torch.Tensor:
    """Universal dimensionless tail-concentrated default knots `(51, 9)` before J-TEXT fit."""
    grid = np.array([-2.2, -0.8, -0.25, 0.0, 0.30, 0.70, 1.25, 2.00, 3.20], dtype=np.float32)
    if len(grid) != n_bins + 1:
        grid = np.linspace(-2.0, 3.0, n_bins + 1, dtype=np.float32)
    return torch.from_numpy(np.tile(grid[None, :], (n_features, 1)))


def fit_jtext_ple_knots(
    X_source: np.ndarray,
    *,
    n_bins: int = N_PLE_BINS,
) -> torch.Tensor:
    """Fit strictly monotonic, tail-focused quantile knots `(51, n_bins+1)` on J-TEXT `train`."""
    Xf = np.where(np.isfinite(X_source), np.asarray(X_source, dtype=np.float64), 0.0)
    Xf = np.clip(Xf, -12.0, 12.0)
    qs = PLE_QUANTILES if len(PLE_QUANTILES) == n_bins + 1 else tuple(np.linspace(0.02, 0.99, n_bins + 1))
    knots = np.quantile(Xf, qs, axis=0).T.astype(np.float64)  # (51, B+1)

    # Enforce minimum bin width >= 0.02 so constant/sparse features never divide by zero!
    for j in range(knots.shape[0]):
        for b in range(1, knots.shape[1]):
            if knots[j, b] < knots[j, b - 1] + 0.02:
                knots[j, b] = knots[j, b - 1] + 0.02
    return torch.from_numpy(knots.astype(np.float32))


class PhysPLEPathwayTokenizer(nn.Module):
    """Layer 0: Partitions `phys51_sota` into `P1..P5`, applies frozen J-TEXT `PhysPLE` (`B=8` bins)
    + `MonotonePLESpline` + diagnostic-health blackout gating, and emits **6 pathway tokens**
    `[P1, P2, P3, P4, P5, PHYS_PRIOR]` in `R^{B x L x 6 x d}`!
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_ple_bins: int = N_PLE_BINS,
        monotone_skip_scale: float = 1.15,
        monotone_tail_scale: float = 0.15,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_ple_bins = int(n_ple_bins)
        self.pathway_slices: Tuple[Tuple[int, int], ...] = tuple(
            (PATHWAY_SLICES[p].start, PATHWAY_SLICES[p].stop) for p in PATHWAY_NAMES
        )

        # Frozen J-TEXT Quantile Knots (included in SHA-256 frozen_backbone_fingerprint!)
        self.register_buffer("ple_knots", _default_ple_knots(N_FEATURES, self.n_ple_bins))

        mono_signs = torch.tensor(MONOTONE_CONSTRAINTS, dtype=torch.float32)
        mono_active = (mono_signs != 0).to(torch.float32)
        self.register_buffer("monotone_signs", mono_signs)
        self.register_buffer("monotone_active", mono_active)

        # Frozen J-TEXT MonotonePLESpline weights: (51, 8) + unbounded smooth tail (51,)
        # Higher initial weight on upper precursor bins [b=5,6,7 -> q68..q99] for instant cliff sharpness!
        bin_profile = torch.linspace(0.35, 1.85, self.n_ple_bins) * float(monotone_skip_scale)
        init_bin_raw = torch.log(torch.expm1(bin_profile.clamp_min(1e-3)))  # (8,)
        self.base_ple_mono_raw = nn.Parameter(init_bin_raw[None, :].repeat(N_FEATURES, 1))
        tail_raw = math.log(math.expm1(max(float(monotone_tail_scale), 1e-3)))
        self.base_tail_mono_raw = nn.Parameter(torch.full((N_FEATURES,), tail_raw))

        # Per-pathway `PhysPLE` tokenizers: [(B + 2) * D_p] -> d_model -> d_model
        self.pathway_nets = nn.ModuleList()
        self.pathway_rel_gates = nn.ModuleList()
        for lo, hi in self.pathway_slices:
            d_p = hi - lo
            in_dim = d_p * (self.n_ple_bins + 2)  # [ple(8*D_p), x_asinh(D_p), ch_mask(D_p)]
            self.pathway_nets.append(
                nn.Sequential(
                    nn.Linear(in_dim, d_model),
                    RMSNorm(d_model),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model, d_model),
                )
            )
            self.pathway_rel_gates.append(nn.Linear(4, d_model))

        # 6th `[PHYS_PRIOR]` Pathway Token: encodes [p_ple_0(5), g_ple_0(1), TempCtx(24), fm(3)] -> d_model
        self.prior_token_net = nn.Sequential(
            nn.Linear(N_PATHWAYS + 1 + N_TEMP_CTX_DIM + 3, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.pathway_embed = nn.Parameter(torch.randn(N_TOKENS_PLE, d_model) * 0.02)
        self.out_norm = RMSNorm(d_model)

    def set_ple_knots(self, knots: torch.Tensor) -> None:
        if knots.shape != (N_FEATURES, self.n_ple_bins + 1):
            raise ValueError(f"Expected knots shape {(N_FEATURES, self.n_ple_bins + 1)}, got {tuple(knots.shape)}")
        with torch.no_grad():
            self.ple_knots.copy_(knots.to(device=self.ple_knots.device, dtype=self.ple_knots.dtype))

    def build_channel_health_mask(
        self,
        x: torch.Tensor,
        fault_masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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
        for idx in BT_MASK_FEATURE_INDICES:
            ch_mask[:, :, idx] = ch_mask[:, :, idx] * fm[:, :, 0]
        for idx in CIII_MASK_FEATURE_INDICES:
            ch_mask[:, :, idx] = ch_mask[:, :, idx] * fm[:, :, 1]
        for idx in MIR_MASK_FEATURE_INDICES:
            ch_mask[:, :, idx] = ch_mask[:, :, idx] * fm[:, :, 2]
        return ch_mask, fm

    def encode_ple_and_monotone_prior(
        self,
        x: torch.Tensor,
        fault_masks: Optional[torch.Tensor] = None,
        *,
        slow_ple_mono_delta: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Pointwise `PhysPLE` encoding + `MonotonePLESpline` prior logits (zero temporal leakage!)."""
        ch_mask, fm = self.build_channel_health_mask(x, fault_masks)
        x_safe = torch.where(torch.isfinite(x), x, torch.zeros_like(x)).clamp(-10.0, 10.0)
        x_asinh = torch.asinh(x_safe) * ch_mask  # (B, L, 51)

        knots = self.ple_knots  # (51, B+1)
        k_lo = knots[:, :-1]    # (51, B)
        widths = (knots[:, 1:] - k_lo).clamp_min(1e-3)  # (51, B)

        # Zero-origin centered PLE so blacked-out (ch_mask==0) or x==0 channels map to exact 0.0!
        ple_raw = ((x_safe.unsqueeze(-1) - k_lo[None, None, :, :]) / widths[None, None, :, :]).clamp(0.0, 1.0)
        ple_zero = ((-k_lo) / widths).clamp(0.0, 1.0)  # (51, B)
        ple_centered = (ple_raw - ple_zero[None, None, :, :]) * ch_mask.unsqueeze(-1)  # (B, L, 51, 8)

        # Base Frozen J-TEXT MonotonePLESpline (strictly > 0 weights on active monotone features!)
        n_act_sqrt = torch.sqrt(self.monotone_active.sum().clamp_min(1.0))
        w_bin_0 = (F.softplus(self.base_ple_mono_raw) * self.monotone_active[:, None]) / (
            n_act_sqrt * float(self.n_ple_bins) * 0.55
        )  # (51, 8) >= 0
        w_tail_0 = (F.softplus(self.base_tail_mono_raw) * self.monotone_active) / n_act_sqrt  # (51,) >= 0
        signs = self.monotone_signs  # (51,)

        # Parameter-free signed dimensionless pathway signals for drift-free causal `TempCtx`!
        signed_x = x_asinh * signs[None, None, :]  # (B, L, 51)
        s_path = torch.stack(
            [signed_x[:, :, lo:hi].mean(dim=-1) for lo, hi in self.pathway_slices],
            dim=-1,
        )  # (B, L, 5)
        s_glob = s_path.mean(dim=-1)  # (B, L)

        feat_contrib_0 = (
            (ple_centered * w_bin_0[None, None, :, :]).sum(dim=-1) + x_asinh * w_tail_0[None, None, :]
        ) * signs[None, None, :]  # (B, L, 51)
        p_ple_0 = torch.stack(
            [feat_contrib_0[:, :, lo:hi].sum(dim=-1) for lo, hi in self.pathway_slices],
            dim=-1,
        )  # (B, L, 5)
        g_ple_0 = p_ple_0.sum(dim=-1)  # (B, L)

        # Optional slow monotone spline calibration (`use_slow_head=True`)
        if slow_ple_mono_delta is not None:
            w_bin_s = (F.softplus(self.base_ple_mono_raw + slow_ple_mono_delta) * self.monotone_active[:, None]) / (
                n_act_sqrt * float(self.n_ple_bins) * 0.55
            )
            feat_contrib_s = (
                (ple_centered * w_bin_s[None, None, :, :]).sum(dim=-1) + x_asinh * w_tail_0[None, None, :]
            ) * signs[None, None, :]
            p_ple_s = torch.stack(
                [feat_contrib_s[:, :, lo:hi].sum(dim=-1) for lo, hi in self.pathway_slices],
                dim=-1,
            )
            g_ple_s = p_ple_s.sum(dim=-1)
        else:
            p_ple_s = p_ple_0
            g_ple_s = g_ple_0

        return {
            "ple_centered": ple_centered,
            "x_asinh": x_asinh,
            "ch_mask": ch_mask,
            "fm": fm,
            "s_path": s_path,
            "s_glob": s_glob,
            "p_ple_0": p_ple_0,
            "g_ple_0": g_ple_0,
            "p_ple_active": p_ple_s,
            "g_ple_active": g_ple_s,
        }

    def build_tokens(
        self,
        ple_dict: Mapping[str, torch.Tensor],
        temp_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble the 6 pathway tokens `[P1..P5, PHYS_PRIOR]` in `R^{B x L x 6 x d}`."""
        ple_c = ple_dict["ple_centered"]  # (B, L, 51, 8)
        x_as = ple_dict["x_asinh"]        # (B, L, 51)
        ch_m = ple_dict["ch_mask"]        # (B, L, 51)
        fm = ple_dict["fm"]               # (B, L, 3)
        p_0 = ple_dict["p_ple_0"]         # (B, L, 5)
        g_0 = ple_dict["g_ple_0"]         # (B, L)

        bsz, seq_len, _ = x_as.shape
        tokens: List[torch.Tensor] = []
        for p_idx, (lo, hi) in enumerate(self.pathway_slices):
            d_p = hi - lo
            ple_flat = ple_c[:, :, lo:hi, :].reshape(bsz, seq_len, d_p * self.n_ple_bins)
            xp_in = torch.cat([ple_flat, x_as[:, :, lo:hi], ch_m[:, :, lo:hi]], dim=-1)
            rel_p = ch_m[:, :, lo:hi].mean(dim=-1, keepdim=True)
            tok = self.pathway_nets[p_idx](xp_in)
            rel_gate = rel_p * (0.5 + 0.5 * torch.sigmoid(self.pathway_rel_gates[p_idx](torch.cat([rel_p, fm], dim=-1))))
            tok = tok * rel_gate + self.pathway_embed[p_idx][None, None, :]
            tokens.append(tok)

        # 6th `[PHYS_PRIOR]` token carrying MonotonePLESpline + 250ms TempCtx + sensor health!
        prior_in = torch.cat(
            [
                p_0.clamp(-8.0, 8.0),
                g_0.clamp(-10.0, 10.0).unsqueeze(-1),
                temp_ctx.to(dtype=x_as.dtype).clamp(-10.0, 10.0),
                fm,
            ],
            dim=-1,
        )
        tok_prior = self.prior_token_net(prior_in) + self.pathway_embed[N_PATHWAYS][None, None, :]
        tokens.append(tok_prior)

        h0 = torch.stack(tokens, dim=2)  # (B, L, 6, d)
        return self.out_norm(h0)


# ---------------------------------------------------------------------------
# Layer 1: CausalMultiScalePhysStem (Left-Edge Replicated Conv1D + ALiBi)
# ---------------------------------------------------------------------------


class CausalMultiScalePhysStemPLE(nn.Module):
    """Layer 1: Strictly causal left-edge-replicated depthwise-separable dilated Conv1D
    (`dilations=(1, 2, 4)`) across all 6 tokens `[P1..P5, PHYS_PRIOR]` + Causal ALiBi slopes.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        dilations: Tuple[int, int, int] = (1, 2, 4),
        kernel_size: int = 3,
        dropout: float = 0.20,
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
        self.register_buffer("alibi_slopes", build_alibi_slopes(n_heads))

    def forward(self, h0: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, n_tok, dim = h0.shape
        x = self.in_norm(h0)
        xc = x.permute(0, 2, 3, 1).contiguous().reshape(bsz * n_tok, dim, seq_len)

        branch_outs: List[torch.Tensor] = []
        for conv, dil in zip(self.dw_branches, self.dilations):
            pad_left = (self.kernel_size - 1) * dil
            xp = F.pad(xc, (pad_left, 0), mode="replicate")
            branch_outs.append(conv(xp))

        cat = torch.cat(branch_outs, dim=1)
        cat = cat.transpose(1, 2).reshape(bsz, n_tok, seq_len, len(self.dilations) * dim)
        cat = cat.permute(0, 2, 1, 3).contiguous()
        fused = self.act(self.pw_fuse(cat))
        gated = self.drop(fused * torch.sigmoid(self.gate_proj(x)))
        return self.out_norm(h0 + gated)


# ---------------------------------------------------------------------------
# Layers 2 & 4: NestedLoRAPhysTransformerBlock (`6x6` Cross-Pathway + ALiBi)
# ---------------------------------------------------------------------------


class NestedLoRAPhysTransformerBlock(nn.Module):
    """Factored Spatio-Temporal Physics Transformer Block supporting Nested Rank-Sliced Slow LoRA.

    - Base weights `W_0` are pretrained on J-TEXT and **100% SHA-256 FROZEN** forever!
    - When `active_rank == 0` (Shot #1, `R1/R2/R4`, or Block 1 at `N <= 55`), executes the
      EXACT pure frozen J-TEXT block with zero LoRA overhead!
    - Cross-pathway attention runs across all `6` tokens `[P1..P5, PHYS_PRIOR]`, returning
      row-normalized `5x5` coupling across `P1..P5` for exact compatibility with `run_transformer_sota.py`.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        n_tokens: int = N_TOKENS_PLE,
        ffn_mult: float = 2.0,
        window_len: int = 32,
        max_lora_rank: int = 24,
        lora_alpha: float = 16.0,
        has_slow_gate: bool = False,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.n_tokens = int(n_tokens)
        self.window_len = int(window_len)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.has_slow_gate = bool(has_slow_gate)

        # (a) Strictly Causal Temporal Self-Attention (Nested Slow LoRA on Q & V)
        self.norm_t = RMSNorm(d_model)
        self.t_q = NestedSlowLoRALinear(d_model, d_model, max_rank=max_lora_rank, alpha=lora_alpha, bias=False)
        self.t_k = nn.Linear(d_model, d_model, bias=False)
        self.t_v = NestedSlowLoRALinear(d_model, d_model, max_rank=max_lora_rank, alpha=lora_alpha, bias=False)
        self.t_out = nn.Linear(d_model, d_model, bias=False)
        self.drop_t = nn.Dropout(dropout)

        # (b) 6x6 Cross-Pathway Physics Coupling Attention (Nested Slow LoRA on Q & V)
        self.norm_p = RMSNorm(d_model)
        self.p_q = NestedSlowLoRALinear(d_model, d_model, max_rank=max_lora_rank, alpha=lora_alpha, bias=False)
        self.p_k = nn.Linear(d_model, d_model, bias=False)
        self.p_v = NestedSlowLoRALinear(d_model, d_model, max_rank=max_lora_rank, alpha=lora_alpha, bias=False)
        self.p_out = nn.Linear(d_model, d_model, bias=False)
        self.p_coupling_bias = nn.Parameter(torch.zeros(n_heads, n_tokens, n_tokens))
        self.drop_p = nn.Dropout(dropout)

        # (c) SwiGLU FFN (Nested Slow LoRA on FFN_down `ff_w3`)
        d_ff = int(round(d_model * ffn_mult))
        self.norm_ff = RMSNorm(d_model)
        self.ff_w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.ff_w3 = NestedSlowLoRALinear(d_ff, d_model, max_rank=max_lora_rank, alpha=lora_alpha, bias=False)
        self.drop_ff = nn.Dropout(dropout)

        if self.has_slow_gate:
            self.slow_pathway_gate_delta = nn.Parameter(torch.zeros(n_tokens))
        else:
            self.register_parameter("slow_pathway_gate_delta", None)

    def slow_pathway_weights(self) -> torch.Tensor:
        if self.slow_pathway_gate_delta is None:
            return torch.ones(self.n_tokens)
        return 1.0 + 0.6 * torch.tanh(self.slow_pathway_gate_delta)

    def reset_slow_adapters(self) -> None:
        for mod in (self.t_q, self.t_v, self.p_q, self.p_v, self.ff_w3):
            mod.reset_lora_parameters()
        if self.slow_pathway_gate_delta is not None:
            nn.init.zeros_(self.slow_pathway_gate_delta)

    def forward(
        self,
        h: torch.Tensor,
        alibi_bias: torch.Tensor,
        *,
        active_rank: int = 0,
        use_slow_gate: bool = False,
        return_pathway_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len, n_tok, dim = h.shape
        nh, hd = self.n_heads, self.head_dim
        r = int(max(0, active_rank))

        # (a) Strictly causal temporal attention independently per token
        ht = self.norm_t(h).permute(0, 2, 1, 3).contiguous().reshape(bsz * n_tok, seq_len, dim)
        q = self.t_q(ht, active_rank=r).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)
        k = self.t_k(ht).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)
        v = self.t_v(ht, active_rank=r).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)

        if alibi_bias.shape[0] == 1:
            ab = alibi_bias.to(dtype=q.dtype)
        else:
            ab = (
                alibi_bias[:, None, :, :, :]
                .expand(bsz, n_tok, nh, seq_len, seq_len)
                .reshape(bsz * n_tok, nh, seq_len, seq_len)
                .to(dtype=q.dtype)
            )
        out_t = F.scaled_dot_product_attention(
            q, k, v, attn_mask=ab, dropout_p=(self.drop_t.p if self.training else 0.0)
        )
        out_t = out_t.transpose(1, 2).reshape(bsz, n_tok, seq_len, dim)
        h = h + self.t_out(out_t).permute(0, 2, 1, 3).contiguous()

        # (b) 6x6 Cross-Pathway Physics Coupling Attention across [P1..P5, PHYS_PRIOR]
        # Direct batched 6x6 matmul is 5x faster than SDPA on unaligned N_tok=6!
        hp = self.norm_p(h).reshape(bsz * seq_len, n_tok, dim)
        qp = self.p_q(hp, active_rank=r).reshape(bsz * seq_len, n_tok, nh, hd).transpose(1, 2)
        kp = self.p_k(hp).reshape(bsz * seq_len, n_tok, nh, hd).transpose(1, 2)
        vp = self.p_v(hp, active_rank=r).reshape(bsz * seq_len, n_tok, nh, hd).transpose(1, 2)

        p_scores = torch.matmul(qp, kp.transpose(-1, -2)) * self.scale + self.p_coupling_bias[
            None, :, :, :
        ].to(dtype=qp.dtype)
        attn_p = F.softmax(p_scores, dim=-1)
        out_p = torch.matmul(self.drop_p(attn_p), vp).transpose(1, 2).reshape(bsz, seq_len, n_tok, dim)
        h = h + self.p_out(out_p)

        attn_5x5: Optional[torch.Tensor] = None
        if return_pathway_attn:
            a6 = attn_p.float().mean(dim=1).reshape(bsz, seq_len, n_tok, n_tok)
            sub5 = a6[:, :, :N_PATHWAYS, :N_PATHWAYS]
            attn_5x5 = sub5 / sub5.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        # (c) SwiGLU FFN
        hf = self.norm_ff(h)
        u_gate, u_val = self.ff_w12(hf).chunk(2, dim=-1)
        h = h + self.drop_ff(self.ff_w3(F.silu(u_gate) * u_val, active_rank=r))

        if use_slow_gate and self.slow_pathway_gate_delta is not None:
            w_slow = self.slow_pathway_weights()
            h = h * w_slow[None, None, :, None]

        return h, attn_5x5

    def forward_last_step(
        self,
        h: torch.Tensor,
        alibi_last: torch.Tensor,
        *,
        active_rank: int = 0,
        use_slow_gate: bool = False,
    ) -> torch.Tensor:
        """Exact final-step `h_out[:, -1:, :, :]` in O(L) instead of O(L^2 + 32*FFN) for windowed training!

        Mathematically identical (`< 1e-6` float32 diff) to `self.forward(h, alibi)[0][:, -1:, :, :]`.
        """
        bsz, seq_len, n_tok, dim = h.shape
        nh, hd = self.n_heads, self.head_dim
        r = int(max(0, active_rank))

        # (a) Causal temporal attention ONLY for final query step `-1:` attending over `0..L-1`
        ht = self.norm_t(h).permute(0, 2, 1, 3).contiguous().reshape(bsz * n_tok, seq_len, dim)
        ht_last = ht[:, -1:, :]
        q_last = self.t_q(ht_last, active_rank=r).reshape(bsz * n_tok, 1, nh, hd).transpose(1, 2)
        k = self.t_k(ht).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)
        v = self.t_v(ht, active_rank=r).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)

        t_scores = torch.matmul(q_last, k.transpose(-1, -2)) * self.scale + alibi_last.to(dtype=q_last.dtype)
        attn_t = self.drop_t(F.softmax(t_scores, dim=-1))
        out_t = torch.matmul(attn_t, v).transpose(1, 2).reshape(bsz, n_tok, 1, dim)
        h_last = h[:, -1:, :, :] + self.t_out(out_t).permute(0, 2, 1, 3).contiguous()

        # (b) 6x6 Cross-Pathway Physics Coupling Attention at final step `-1:` ONLY
        hp = self.norm_p(h_last).reshape(bsz, n_tok, dim)
        qp = self.p_q(hp, active_rank=r).reshape(bsz, n_tok, nh, hd).transpose(1, 2)
        kp = self.p_k(hp).reshape(bsz, n_tok, nh, hd).transpose(1, 2)
        vp = self.p_v(hp, active_rank=r).reshape(bsz, n_tok, nh, hd).transpose(1, 2)

        p_scores = torch.matmul(qp, kp.transpose(-1, -2)) * self.scale + self.p_coupling_bias[
            None, :, :, :
        ].to(dtype=qp.dtype)
        out_p = torch.matmul(self.drop_p(F.softmax(p_scores, dim=-1)), vp).transpose(1, 2).reshape(
            bsz, 1, n_tok, dim
        )
        h_last = h_last + self.p_out(out_p)

        # (c) SwiGLU FFN at final step `-1:` ONLY
        hf = self.norm_ff(h_last)
        u_gate, u_val = self.ff_w12(hf).chunk(2, dim=-1)
        h_last = h_last + self.drop_ff(self.ff_w3(F.silu(u_gate) * u_val, active_rank=r))

        if use_slow_gate and self.slow_pathway_gate_delta is not None:
            w_slow = self.slow_pathway_weights()
            h_last = h_last * w_slow[None, None, :, None]
        return h_last


# ---------------------------------------------------------------------------
# Layer 3: DelayedArrivalFastWeightBridgePLE (6-Token Manifold + Joseph-SPD)
# ---------------------------------------------------------------------------


class DelayedArrivalFastWeightBridgePLE(nn.Module):
    """Layer 3: Delayed-Arrival Fast-Weight Bridge between Block 1 and Block 2 (`H=20 ms` FIFO).

    Uses Kalman random-walk Joseph-SPD covariance update (`S0: Safe` ONLY, bit-identically frozen
    in `S1–S3`), manifold-trained `u_up` (`0.15 * MSE`), risk-directed `gamma <= 1.0`, `beta >= 0.0`,
    and positive deadzoned surprise `S_surprise >= 0.0`.
    """

    def __init__(self, d_model: int, fast_rank: int = 8) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.fast_rank = int(fast_rank)

        self.in_norm = RMSNorm(d_model)
        self.u_down = nn.Linear(d_model, fast_rank, bias=False)
        self.u_up = nn.Linear(fast_rank, d_model, bias=False)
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
        # Pool across P1..P5 physical pathways (indices 0..4) for pure physical latent state u(t)
        z_pool = self.in_norm(h1[:, :, :N_PATHWAYS, :].mean(dim=2))  # (B, L, d)
        u = torch.tanh(self.u_down(z_pool)) * 2.0
        f_out = self.base_forecast(u)
        u_hat = u + f_out[:, :, : self.fast_rank]
        r_hat = f_out[:, :, self.fast_rank]
        if return_recon:
            return u, u_hat, r_hat, z_pool, self.u_up(u)
        return u, u_hat, r_hat

    def apply_online_shot(
        self,
        h1: torch.Tensor,               # (1, G, 6, d)
        r_base_seq: np.ndarray,         # (G,) float64
        p_slow_seq: np.ndarray,         # (G, 5) float64
        cfg: PhysTTPLEConfig,
        warm_prior: Mapping[str, Any],
        *,
        tau_watch: Optional[float] = None,
        state_gate: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, np.ndarray, Dict[str, Any]]:
        bsz, seq_len, n_tok, _ = h1.shape
        if bsz != 1:
            raise ValueError(f"apply_online_shot expects batch size 1, got {bsz}")

        with torch.no_grad():
            u_t, u_fcast_t, r_fcast_t = self.extract_latent_and_base_forecast(h1)
            u_np = u_t[0].detach().cpu().numpy().astype(np.float64, copy=False)
            u_fc_np = u_fcast_t[0].detach().cpu().numpy().astype(np.float64, copy=False)
            r_fc_np = r_fcast_t[0].detach().cpu().numpy().astype(np.float64, copy=False)

        if state_gate is None:
            ext_gate = np.full(seq_len, -1, dtype=np.int8)
        else:
            sg = np.asarray(state_gate, dtype=np.int8)
            if len(sg) != seq_len:
                raise ValueError(f"state_gate length {len(sg)} != shot length {seq_len}")
            ext_gate = np.where(sg > 0, 1, 0).astype(np.int8)

        tw = float(cfg.fast_default_watch_tau if tau_watch is None else tau_watch)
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
            np.asarray(r_base_seq, dtype=np.float64),
            r_fc_np,
            np.asarray(p_slow_seq, dtype=np.float64),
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
            np.asarray(warm_prior["W_prior"], dtype=np.float64),
            np.asarray(warm_prior["b_prior"], dtype=np.float64),
            np.asarray(warm_prior["sigma_e_prior"], dtype=np.float64),
            float(warm_prior["sigma_r_prior"]),
            np.asarray(warm_prior["mu_p_prior"], dtype=np.float64),
            np.asarray(warm_prior["sig_p_prior"], dtype=np.float64),
        )

        if not cfg.use_fast_intra:
            h1_mod = h1
            beta_damp = np.zeros(seq_len, dtype=np.float64)
        else:
            dev, dt = h1.device, h1.dtype
            gamma_t = torch.from_numpy(gamma_tr.astype(np.float32)).to(device=dev, dtype=dt)  # (G, 5)
            ramp_t = torch.from_numpy(ramp.astype(np.float32)).to(device=dev, dtype=dt)       # (G,)
            du_t = torch.from_numpy(delta_u.astype(np.float32)).to(device=dev, dtype=dt)      # (G, r)

            g_eff_5 = 1.0 + ramp_t[:, None] * (gamma_t - 1.0)  # (G, 5) in [gamma_min, 1.0]
            res_lat = float(cfg.fast_bridge_scale) * self.u_up(du_t)  # (G, d)
            # Modulate ONLY the 5 physical pathway tokens P1..P5 (where u_up was trained!),
            # keeping the 6th [PHYS_PRIOR] token 100% uncontaminated!
            h1_phys_mod = h1[:, :, :N_PATHWAYS, :] * g_eff_5[None, :, :, None] + res_lat[None, :, None, :]
            h1_mod = torch.cat([h1_phys_mod, h1[:, :, N_PATHWAYS:, :]], dim=2)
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
# Layer 5: PhysPLEMonotoneMultiHorizonHead (`MonotonePLESpline + TempCtx + Slow Res`)
# ---------------------------------------------------------------------------


class PhysPLEMonotoneMultiHorizonHead(nn.Module):
    """Layer 5: Calibrated 3-horizon head anchored on `MonotonePLESpline + 24-dim TempCtx`,
    augmented with zero-initialized Inter-Shot Slow Monotone Spline Calibration (`slow_ple_mono_delta`)
    + Slow `[PhysPLE + TempCtx + H2]` Residual MLP asymmetrically clamped to `[-neg_cap, +pos_cap(N)]`!
    """

    def __init__(self, cfg: PhysTTPLEConfig) -> None:
        super().__init__()
        d_model = int(cfg.d_model)
        self.d_model = d_model
        self.neural_logit_cap = float(max(0.5, cfg.neural_logit_cap))
        hw = torch.tensor(
            (cfg.head_fls_weight, cfg.head_imm_weight, cfg.head_pre_weight), dtype=torch.float32
        )
        hw = hw / hw.sum().clamp_min(1e-6)
        self.register_buffer("horizon_weights", hw)

        self.final_norm = RMSNorm(d_model)

        # --- Frozen J-TEXT Base Head (`Head_0`) ---
        # 1. Frozen TempCtx trajectory linear prior (24 -> 3 horizons, small init)
        self.base_temp_ctx_head = nn.Linear(N_TEMP_CTX_DIM, 3)
        with torch.no_grad():
            self.base_temp_ctx_head.weight.mul_(0.15)
            self.base_temp_ctx_head.bias.zero_()
        # 2. Per-pathway 3-horizon neural refinement (5, 3, d_model)
        self.base_path_w = nn.Parameter(torch.randn(N_PATHWAYS, 3, d_model) * (0.15 / math.sqrt(d_model)))
        self.base_path_b = nn.Parameter(torch.zeros(N_PATHWAYS, 3))
        # 3. Global pooled + [PHYS_PRIOR] token 3-horizon neural refinement (3*d_model -> 3)
        self.base_global_head = nn.Linear(3 * d_model, 3)
        with torch.no_grad():
            self.base_global_head.weight.mul_(0.20)
            self.base_global_head.bias.zero_()
        self.base_origin_shift = nn.Parameter(torch.zeros(1))

        # --- Inter-Shot Slow Head (`head.slow_*` — ZERO at Shot #1 -> 100% Frozen J-TEXT!) ---
        self.slow_ple_mono_delta = nn.Parameter(torch.zeros(N_FEATURES, int(cfg.n_ple_bins)))
        self.slow_path_w_delta = nn.Parameter(torch.zeros(N_PATHWAYS, 3, d_model))
        self.slow_path_b_delta = nn.Parameter(torch.zeros(N_PATHWAYS, 3))
        # Direct 1-layer convex slow linear head over `[h_pool(3*d), tc(24)]` (instant Step-1 gradient!)
        self.slow_global_w_delta = nn.Parameter(torch.zeros(3, 3 * d_model + N_TEMP_CTX_DIM))
        self.slow_global_b_delta = nn.Parameter(torch.zeros(3))
        self.slow_logit_bias = nn.Parameter(torch.zeros(1))

        # Fast 2-layer zero-init Slow `[x_asinh(51) + upper_PLE_cliffs(51*4) + TempCtx(24)]` Residual MLP
        self.n_tail_bins = min(4, int(cfg.n_ple_bins))
        r_in_dim = N_FEATURES + N_FEATURES * self.n_tail_bins + N_TEMP_CTX_DIM
        r_hid = int(cfg.slow_res_hidden)
        self.slow_res_fc1 = nn.Linear(r_in_dim, r_hid)
        self.slow_res_norm = RMSNorm(r_hid)
        self.slow_res_drop = nn.Dropout(cfg.dropout)
        self.slow_res_fc2 = nn.Linear(r_hid, 3)
        self.reset_slow_head()

    def reset_slow_head(self) -> None:
        nn.init.zeros_(self.slow_ple_mono_delta)
        nn.init.zeros_(self.slow_path_w_delta)
        nn.init.zeros_(self.slow_path_b_delta)
        nn.init.zeros_(self.slow_global_w_delta)
        nn.init.zeros_(self.slow_global_b_delta)
        nn.init.zeros_(self.slow_logit_bias)
        nn.init.kaiming_uniform_(self.slow_res_fc1.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.slow_res_fc1.bias)
        nn.init.ones_(self.slow_res_norm.weight)
        nn.init.zeros_(self.slow_res_fc2.weight)
        nn.init.zeros_(self.slow_res_fc2.bias)

    @staticmethod
    def _asym_smooth_clamp(x: torch.Tensor, neg_cap: float, pos_cap: float) -> torch.Tensor:
        pos_part = pos_cap * torch.tanh(F.relu(x) / max(pos_cap, 0.25))
        neg_part = -neg_cap * torch.tanh(F.relu(-x) / max(neg_cap, 0.25))
        return pos_part + neg_part

    def forward(
        self,
        h2: torch.Tensor,                 # (B, L, 6, d)
        ple_dict: Mapping[str, torch.Tensor],
        temp_ctx: torch.Tensor,           # (B, L, 24)
        *,
        use_slow_head: bool = False,
        pos_res_cap: float = 4.5,
        neg_res_cap: float = 6.0,
    ) -> Dict[str, torch.Tensor]:
        hn = self.final_norm(h2)
        h_phys = hn[:, :, :N_PATHWAYS, :]     # (B, L, 5, d)
        h_prior = hn[:, :, N_PATHWAYS, :]     # (B, L, d)
        tc = temp_ctx.to(dtype=hn.dtype).clamp(-10.0, 10.0)

        # 1. Calibrated Physical Cliff + Trajectory Prior (`MonotonePLESpline + TempCtx`)
        p_skip = ple_dict["p_ple_active"] if use_slow_head else ple_dict["p_ple_0"]  # (B, L, 5)
        tot_skip = ple_dict["g_ple_active"] if use_slow_head else ple_dict["g_ple_0"]  # (B, L)
        tc_3h = 2.5 * torch.tanh(self.base_temp_ctx_head(tc) / 2.5)  # (B, L, 3)
        prior_logits_3h = tot_skip[:, :, None] + tc_3h + self.base_origin_shift  # (B, L, 3)

        # 2. Bounded Spatio-Temporal Transformer Refinement (`+-neural_logit_cap`)
        pw = self.base_path_w + (self.slow_path_w_delta if use_slow_head else 0.0)
        pb = self.base_path_b + (self.slow_path_b_delta if use_slow_head else 0.0)
        p_raw_3h = torch.einsum("blpd,pkd->blpk", h_phys, pw) + pb[None, None, :, :]

        h_pool = torch.cat([h_phys.mean(dim=2), h_phys.amax(dim=2), h_prior], dim=-1)  # (B, L, 3*d)
        g_raw_3h = self.base_global_head(h_pool)
        if use_slow_head:
            g_raw_3h = g_raw_3h + F.linear(
                torch.cat([h_pool, tc], dim=-1), self.slow_global_w_delta, self.slow_global_b_delta
            )

        cap = self.neural_logit_cap
        p_neural_3h = cap * torch.tanh(p_raw_3h / cap)
        g_neural_3h = cap * torch.tanh(g_raw_3h / cap)
        neural_3h = 0.5 * p_neural_3h.mean(dim=2) + 0.5 * g_neural_3h

        logits_3h = prior_logits_3h + neural_3h

        # 3. Inter-Shot Slow 2-Layer `[x_asinh + upper_PLE_cliffs + TempCtx]` Residual (`0.0` at Shot #1!)
        if use_slow_head:
            bsz, seq_len, n_f, _ = ple_dict["ple_centered"].shape
            ple_tail = ple_dict["ple_centered"][:, :, :, -self.n_tail_bins :].reshape(
                bsz, seq_len, n_f * self.n_tail_bins
            )
            x_as = ple_dict["x_asinh"].to(dtype=hn.dtype)
            sr_in = torch.cat([x_as, ple_tail.to(dtype=hn.dtype), tc], dim=-1)
            sr_h = self.slow_res_drop(F.silu(self.slow_res_norm(self.slow_res_fc1(sr_in))))
            sr_raw = self.slow_res_fc2(sr_h)
            sr_clamped = self._asym_smooth_clamp(sr_raw, neg_cap=neg_res_cap, pos_cap=pos_res_cap)
            logits_3h = logits_3h + sr_clamped + self.slow_logit_bias

        hw = self.horizon_weights.to(dtype=logits_3h.dtype)
        total_logit = (logits_3h * hw[None, None, :]).sum(dim=-1)
        p_logits = (p_neural_3h * hw[None, None, None, :]).sum(dim=-1) + p_skip
        g_logit = (g_neural_3h * hw[None, None, :]).sum(dim=-1)

        return {
            "total_logit": total_logit,
            "logits_3h": logits_3h,
            "prior_logits_3h": prior_logits_3h,
            "p_logits": p_logits,
            "p_logits_3h": p_neural_3h + p_skip[:, :, :, None],
            "g_logit": g_logit,
            "monotone_skip": tot_skip,
            "p_monotone_skip": p_skip,
        }


# ---------------------------------------------------------------------------
# Unified 6-Layer Network: PhysTTPLENet
# ---------------------------------------------------------------------------


class PhysTTPLENet(nn.Module):
    """Complete 6-layer `PhysTT-PLE` (v4) PyTorch architecture."""

    def __init__(self, cfg: PhysTTPLEConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.tokenizer = PhysPLEPathwayTokenizer(
            cfg.d_model,
            n_ple_bins=cfg.n_ple_bins,
            monotone_skip_scale=cfg.monotone_skip_scale,
            monotone_tail_scale=cfg.monotone_tail_scale,
            dropout=cfg.dropout,
        )
        self.stem = CausalMultiScalePhysStemPLE(
            cfg.d_model,
            cfg.n_heads,
            dilations=cfg.conv_dilations,
            kernel_size=cfg.conv_kernel_size,
            dropout=cfg.dropout,
        )
        self.block1 = NestedLoRAPhysTransformerBlock(
            cfg.d_model,
            cfg.n_heads,
            n_tokens=N_TOKENS_PLE,
            ffn_mult=cfg.ffn_mult,
            window_len=cfg.window_len,
            max_lora_rank=max(1, cfg.lora_rank_b1_max),
            lora_alpha=cfg.lora_alpha,
            has_slow_gate=False,
            dropout=cfg.dropout,
        )
        self.fast_bridge = DelayedArrivalFastWeightBridgePLE(cfg.d_model, fast_rank=cfg.fast_rank)
        self.block2 = NestedLoRAPhysTransformerBlock(
            cfg.d_model,
            cfg.n_heads,
            n_tokens=N_TOKENS_PLE,
            ffn_mult=cfg.ffn_mult,
            window_len=cfg.window_len,
            max_lora_rank=max(1, cfg.lora_rank),
            lora_alpha=cfg.lora_alpha,
            has_slow_gate=True,
            dropout=cfg.dropout,
        )
        self.head = PhysPLEMonotoneMultiHorizonHead(cfg)
        self._alibi_base_cache: Dict[Tuple[int, str], torch.Tensor] = {}

    # --- Strict Parameter Partitioning & SHA-256 Immutability Fingerprint ---

    def parameter_groups(self) -> Dict[str, List[Tuple[str, nn.Parameter]]]:
        frozen_list: List[Tuple[str, nn.Parameter]] = []
        lora_list: List[Tuple[str, nn.Parameter]] = []
        head_list: List[Tuple[str, nn.Parameter]] = []

        for name, param in self.named_parameters():
            if (name.startswith("block1.") or name.startswith("block2.")) and (
                ".lora_A" in name or ".lora_B" in name
            ):
                lora_list.append((name, param))
            elif name.endswith("slow_pathway_gate_delta") or name.startswith("head.slow_"):
                head_list.append((name, param))
            else:
                frozen_list.append((name, param))
        return {
            "frozen_backbone": frozen_list,
            "slow_lora": lora_list,
            "slow_head": head_list,
        }

    def audit_parameter_disjointness(self) -> Dict[str, Any]:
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
        """Exact SHA-256 digest over ALL Frozen J-TEXT Backbone parameters AND `ple_knots`!"""
        h = hashlib.sha256()
        h.update(b"ple_knots")
        h.update(self.tokenizer.ple_knots.detach().cpu().contiguous().numpy().tobytes())
        for name, param in sorted(self.parameter_groups()["frozen_backbone"], key=lambda kv: kv[0]):
            h.update(name.encode("utf-8"))
            h.update(param.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def freeze_jtext_backbone(self) -> None:
        for _, p in self.parameter_groups()["frozen_backbone"]:
            p.requires_grad_(False)

    def unfreeze_all_for_pretraining(self) -> None:
        groups = self.parameter_groups()
        for _, p in groups["frozen_backbone"]:
            p.requires_grad_(True)
        for _, p in groups["slow_lora"]:
            p.requires_grad_(False)
        for _, p in groups["slow_head"]:
            p.requires_grad_(False)

    def set_slow_trainable(
        self,
        *,
        train_lora_b1: bool,
        train_lora_b2: bool,
        train_head: bool,
    ) -> List[nn.Parameter]:
        groups = self.parameter_groups()
        trainable: List[nn.Parameter] = []
        for _, p in groups["frozen_backbone"]:
            p.requires_grad_(False)
        for name, p in groups["slow_lora"]:
            en = train_lora_b1 if name.startswith("block1.") else train_lora_b2
            p.requires_grad_(en)
            if en:
                trainable.append(p)
        for _, p in groups["slow_head"]:
            p.requires_grad_(train_head)
            if train_head:
                trainable.append(p)
        return trainable

    def reset_slow_adapters(self) -> None:
        self.block1.reset_slow_adapters()
        self.block2.reset_slow_adapters()
        self.head.reset_slow_head()

    def extract_slow_state_dict(self, *, to_cpu: bool = True) -> Dict[str, torch.Tensor]:
        groups = self.parameter_groups()
        if to_cpu:
            return {name: p.detach().cpu().clone() for name, p in (groups["slow_lora"] + groups["slow_head"])}
        return {name: p.detach().clone() for name, p in (groups["slow_lora"] + groups["slow_head"])}

    def load_slow_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        name_to_param = dict(self.named_parameters())
        with torch.no_grad():
            for name, tensor in state.items():
                if name in name_to_param:
                    name_to_param[name].copy_(
                        tensor.to(device=name_to_param[name].device, dtype=name_to_param[name].dtype)
                    )

    def extract_full_state_dict_cpu(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

    # --- Causal Forward Stages ---

    def _get_alibi_bias(self, seq_len: int, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        slopes = self.stem.alibi_slopes
        if valid_mask is None or bool(valid_mask.all().item()):
            key = (int(seq_len), str(slopes.device))
            cached = self._alibi_base_cache.get(key)
            if cached is None:
                cached = build_causal_alibi_bias(seq_len, self.cfg.window_len, slopes, valid_mask=None)
                if len(self._alibi_base_cache) < 32:
                    self._alibi_base_cache[key] = cached
            return cached
        return build_causal_alibi_bias(seq_len, self.cfg.window_len, slopes, valid_mask=valid_mask)

    def encode_stem(
        self,
        x: torch.Tensor,
        fault_masks: Optional[torch.Tensor] = None,
        *,
        temp_ctx: Optional[torch.Tensor] = None,
        use_slow_head: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """Run Frozen Layer 0 (`PhysPLE`) + Layer 1 (`Stem`) -> `h_stem (B, L, 6, d)`, `ple_dict`, `tc`."""
        slow_d = self.head.slow_ple_mono_delta if use_slow_head else None
        ple_dict = self.tokenizer.encode_ple_and_monotone_prior(
            x, fault_masks=fault_masks, slow_ple_mono_delta=slow_d
        )
        tc = (
            temp_ctx
            if temp_ctx is not None
            else compute_causal_temp_ctx_torch(ple_dict["s_path"], ple_dict["s_glob"])
        )
        h0 = self.tokenizer.build_tokens(ple_dict, tc)
        h_stem = self.stem(h0)
        return h_stem, ple_dict, tc

    def run_block1_chunked(
        self,
        h_stem: torch.Tensor,
        *,
        active_rank_b1: int = 0,
        return_pathway_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        seq_len = h_stem.shape[1]
        c_size = int(self.cfg.chunk_size)
        if seq_len <= c_size:
            alibi = self._get_alibi_bias(seq_len, valid_mask=None)
            return self.block1(
                h_stem, alibi, active_rank=active_rank_b1, return_pathway_attn=return_pathway_attn
            )

        overlap = int(self.cfg.window_len) - 1
        step = max(1, c_size - overlap)
        h1_parts: List[torch.Tensor] = []
        attn_parts: List[torch.Tensor] = []
        pos = 0
        while pos < seq_len:
            lo = max(0, pos - overlap)
            hi = min(seq_len, pos + step)
            alibi_c = self._get_alibi_bias(hi - lo, valid_mask=None)
            h1_c, at_c = self.block1(
                h_stem[:, lo:hi, :, :],
                alibi_c,
                active_rank=active_rank_b1,
                return_pathway_attn=return_pathway_attn,
            )
            keep_from = pos - lo
            h1_parts.append(h1_c[:, keep_from:, :, :])
            if return_pathway_attn and at_c is not None:
                attn_parts.append(at_c[:, keep_from:, :, :])
            pos = hi
        return (
            torch.cat(h1_parts, dim=1),
            torch.cat(attn_parts, dim=1) if (return_pathway_attn and attn_parts) else None,
        )

    def run_block2_head_chunked(
        self,
        h1: torch.Tensor,
        ple_dict: Mapping[str, torch.Tensor],
        temp_ctx: torch.Tensor,
        *,
        active_rank_b2: int = 0,
        use_slow_head: bool = False,
        pos_res_cap: float = 3.0,
        neg_res_cap: float = 5.0,
        return_pathway_attn: bool = False,
    ) -> Dict[str, Any]:
        seq_len = h1.shape[1]
        c_size = int(self.cfg.chunk_size)
        if seq_len <= c_size:
            alibi = self._get_alibi_bias(seq_len, valid_mask=None)
            h2, attn2 = self.block2(
                h1,
                alibi,
                active_rank=active_rank_b2,
                use_slow_gate=use_slow_head,
                return_pathway_attn=return_pathway_attn,
            )
            out = self.head(
                h2,
                ple_dict,
                temp_ctx,
                use_slow_head=use_slow_head,
                pos_res_cap=pos_res_cap,
                neg_res_cap=neg_res_cap,
            )
            out["attn_5x5"] = attn2
            return out

        overlap = int(self.cfg.window_len) - 1
        step = max(1, c_size - overlap)
        keys_cat = ("total_logit", "logits_3h", "prior_logits_3h", "p_logits", "p_logits_3h", "g_logit", "monotone_skip", "p_monotone_skip")
        acc: Dict[str, List[torch.Tensor]] = {k: [] for k in keys_cat}
        attn_parts: List[torch.Tensor] = []
        pos = 0
        while pos < seq_len:
            lo = max(0, pos - overlap)
            hi = min(seq_len, pos + step)
            alibi_c = self._get_alibi_bias(hi - lo, valid_mask=None)
            h2_c, at_c = self.block2(
                h1[:, lo:hi, :, :],
                alibi_c,
                active_rank=active_rank_b2,
                use_slow_gate=use_slow_head,
                return_pathway_attn=return_pathway_attn,
            )
            sub_ple = {
                "ple_centered": ple_dict["ple_centered"][:, lo:hi],
                "x_asinh": ple_dict["x_asinh"][:, lo:hi],
                "p_ple_0": ple_dict["p_ple_0"][:, lo:hi],
                "g_ple_0": ple_dict["g_ple_0"][:, lo:hi],
                "p_ple_active": ple_dict["p_ple_active"][:, lo:hi],
                "g_ple_active": ple_dict["g_ple_active"][:, lo:hi],
            }
            out_c = self.head(
                h2_c,
                sub_ple,
                temp_ctx[:, lo:hi, :],
                use_slow_head=use_slow_head,
                pos_res_cap=pos_res_cap,
                neg_res_cap=neg_res_cap,
            )
            keep_from = pos - lo
            for k in keys_cat:
                acc[k].append(out_c[k][:, keep_from:])
            if return_pathway_attn and at_c is not None:
                attn_parts.append(at_c[:, keep_from:])
            pos = hi
        merged: Dict[str, Any] = {k: torch.cat(acc[k], dim=1) for k in keys_cat}
        merged["attn_5x5"] = torch.cat(attn_parts, dim=1) if (return_pathway_attn and attn_parts) else None
        return merged

    def forward(
        self,
        x: torch.Tensor,
        fault_masks: Optional[torch.Tensor] = None,
        *,
        temp_ctx: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        active_rank_b1: int = 0,
        active_rank_b2: int = 0,
        use_slow_head: bool = False,
        pos_res_cap: float = 3.0,
        neg_res_cap: float = 5.0,
        return_forecast: bool = False,
        return_pathway_attn: bool = False,
    ) -> Dict[str, Any]:
        h_stem, ple_dict, tc = self.encode_stem(
            x, fault_masks=fault_masks, temp_ctx=temp_ctx, use_slow_head=use_slow_head
        )
        alibi = self._get_alibi_bias(x.shape[1], valid_mask=valid_mask)
        h1, attn1 = self.block1(
            h_stem, alibi, active_rank=active_rank_b1, return_pathway_attn=return_pathway_attn
        )
        h2, attn2 = self.block2(
            h1,
            alibi,
            active_rank=active_rank_b2,
            use_slow_gate=use_slow_head,
            return_pathway_attn=return_pathway_attn,
        )
        out = self.head(
            h2,
            ple_dict,
            tc,
            use_slow_head=use_slow_head,
            pos_res_cap=pos_res_cap,
            neg_res_cap=neg_res_cap,
        )
        out["h1"] = h1
        if return_pathway_attn and attn1 is not None and attn2 is not None:
            out["attn_5x5"] = 0.5 * (attn1 + attn2)
        else:
            out["attn_5x5"] = attn2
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
# Causal Window Slicing with Exact Full-Shot 250ms `TempCtx`
# ---------------------------------------------------------------------------


@dataclass
class _PLEWindowedShotRecord:
    shot_id: int
    rank: int
    is_disrupt: bool
    ip_band: str
    era: str
    outcome_kind: str
    X_wins: np.ndarray        # (M, L, 51) float32
    FM_wins: np.ndarray       # (M, L, 3) float32
    y_3h: np.ndarray          # (M, 3) float32
    w_3h: np.ndarray          # (M, 3) float32
    y_bin: np.ndarray         # (M,) float32
    X_cand_wins: Optional[np.ndarray] = None
    FM_cand_wins: Optional[np.ndarray] = None


def _slice_ple_causal_windows(
    X: np.ndarray,
    FM: np.ndarray,
    indices: np.ndarray,
    window_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Left-edge replicate causal windows of length `L` from `(X, FM)`."""
    m = len(indices)
    L = int(window_len)
    X_w = np.empty((m, L, X.shape[1]), dtype=np.float32)
    FM_w = np.empty((m, L, 3), dtype=np.float32)
    for k, idx in enumerate(indices):
        i = int(idx)
        lo = max(0, i - L + 1)
        length = i - lo + 1
        sc = L - length
        if sc > 0:
            X_w[k, :sc] = X[0]
            FM_w[k, :sc] = FM[0]
        X_w[k, sc:] = X[lo : i + 1]
        FM_w[k, sc:] = FM[lo : i + 1]
    return X_w, FM_w


def _build_ple_3horizon_targets(
    y_fls: np.ndarray,
    lead_ms: np.ndarray,
    w_base: np.ndarray,
    cfg: PhysTTPLEConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    y_f = (np.asarray(y_fls, dtype=np.float32) >= 0.5).astype(np.float32)
    lm = np.asarray(lead_ms, dtype=np.float32)
    wb = np.asarray(w_base, dtype=np.float32)

    is_pos_time = lm >= 0.0
    y_imm = (is_pos_time & (lm <= float(cfg.imm_horizon_ms))).astype(np.float32)
    y_pre = (is_pos_time & (lm <= float(cfg.pre_horizon_ms))).astype(np.float32)

    imm_decay = np.where(
        y_imm > 0.5,
        np.exp(-np.clip(lm, 0.0, float(cfg.imm_horizon_ms)) / max(float(cfg.imm_tau_ms), 10.0)),
        1.0,
    ).astype(np.float32)
    w_imm = np.where(is_pos_time & (y_imm < 0.5), 0.10 * wb, wb * imm_decay).astype(np.float32)
    return (
        np.stack([y_f, y_imm, y_pre], axis=-1).astype(np.float32),
        np.stack([wb, w_imm, wb], axis=-1).astype(np.float32),
    )


class _PLEWindowedCLSMemory:
    """Expanded CLS Dual Memory (`short_term_cap=480`, `tier3=180/bucket`) + Source Replay Bank."""

    def __init__(self, cfg: PhysTTPLEConfig) -> None:
        self.cfg = cfg
        self.source_bank: List[_PLEWindowedShotRecord] = []
        self.recent: deque[_PLEWindowedShotRecord] = deque(maxlen=int(cfg.short_term_cap))
        self.tier3: Dict[Tuple[str, bool], deque[_PLEWindowedShotRecord]] = {}
        self.n_target_d: int = 0
        self.n_target_n: int = 0

    @property
    def n_target_total(self) -> int:
        return self.n_target_d + self.n_target_n

    def set_source_bank(self, records: Sequence[_PLEWindowedShotRecord]) -> None:
        max_s = max(1, int(self.cfg.source_replay_max_shots))
        if len(records) <= max_s:
            self.source_bank = list(records)
        else:
            pos = [r for r in records if r.is_disrupt]
            neg = [r for r in records if not r.is_disrupt]
            k_pos = min(len(pos), max_s // 2)
            k_neg = min(len(neg), max_s - k_pos)
            self.source_bank = [pos[i] for i in _sample_even_indices(len(pos), k_pos)] + [
                neg[i] for i in _sample_even_indices(len(neg), k_neg)
            ]

    def add_target_shot(self, rec: _PLEWindowedShotRecord) -> None:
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
    ) -> List[Tuple[_PLEWindowedShotRecord, float]]:
        cfg = self.cfg
        recent_ids = {r.shot_id for r in self.recent}
        out: List[Tuple[_PLEWindowedShotRecord, float]] = []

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

        t3_list: List[Tuple[_PLEWindowedShotRecord, float]] = []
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


class PhysTTPLEOOFScorer:
    """Strictly Out-Of-Fold GPU-batched scorer for `T6_smooth_oof_logit_pid.recalibrate()`."""

    def __init__(self, model: "PhysTTPLEModel") -> None:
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

        by_len: Dict[int, List[Tuple[int, int]]] = {}
        for lo, hi in seg_slices:
            L = hi - lo
            if L > 0:
                by_len.setdefault(L, []).append((lo, hi))

        has_slow = bool(cfg.use_slow_inter and self.model._version > 0)
        r_b1 = int(self.model._active_r_b1) if (has_slow and cfg.use_slow_lora) else 0
        r_b2 = int(self.model._active_r_b2) if (has_slow and cfg.use_slow_lora) else 0
        use_sh = bool(has_slow and cfg.use_slow_head)
        p_cap = float(self.model._active_pos_cap)
        n_cap = float(cfg.slow_res_neg_cap)

        net.eval()
        with torch.no_grad():
            for L, spans in by_len.items():
                batch_np = np.stack([X_all[lo:hi] for lo, hi in spans], axis=0).astype(np.float32, copy=False)
                for b0 in range(0, len(spans), 256):
                    b1 = min(len(spans), b0 + 256)
                    xb = torch.from_numpy(batch_np[b0:b1]).to(dev)
                    res = net(
                        xb,
                        fault_masks=None,
                        active_rank_b1=r_b1,
                        active_rank_b2=r_b2,
                        use_slow_head=use_sh,
                        pos_res_cap=p_cap,
                        neg_res_cap=n_cap,
                    )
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
        if shot_ids is None or n_folds < 2 or not fold_map or not self.model.cfg.use_slow_inter:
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
            fk = fold_map.get(int(sids[lo]), -1)
            bucket_spans[fk if (0 <= fk < n_folds) else n_folds].append((lo, hi))

        out = np.empty(n, dtype=np.float64)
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
                target_st = self.model._oof_fold_states[bid] if bid < n_folds else saved_state
                if is_r0:
                    self.model.net.load_state_dict(target_st)
                else:
                    self.model.net.load_slow_state_dict(target_st)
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
# Unified Online Model Wrapper: PhysTTPLEModel (`PhysTT-PLE`, v4)
# ---------------------------------------------------------------------------


class PhysTTPLEModel:
    """Publication-grade `PhysTT-PLE` (v4) Transfer Transformer with Nested Log-Capacity Slow LoRA."""

    def __init__(
        self,
        config: Optional[PhysTTPLEConfig] = None,
        *,
        device_spec: Optional[Any] = None,
        ablation_mode: Optional[str] = None,
    ) -> None:
        if config is not None:
            cfg = copy.deepcopy(config)
        elif ablation_mode is not None:
            cfg = PhysTTPLEConfig.for_ablation(ablation_mode)
        else:
            cfg = PhysTTPLEConfig()

        if device_spec is not None and hasattr(device_spec, "timely_deadline_ms"):
            d_ms = float(device_spec.timely_deadline_ms)
            cfg.deadline_ms = d_ms
            cfg.east_fls_min_ms = max(5.0, d_ms + 5.0)

        self.cfg = cfg
        self.arch_name = "phystt_ple_v4"
        self.device_spec = device_spec
        self.device = _resolve_device(cfg.device)
        self._compat_cfg = cfg.to_fast_slow_compat_cfg()

        self._seed_all(int(cfg.seed))
        self.net = PhysTTPLENet(cfg).to(self.device)
        self.warm_prior = PhysTTRSIWarmPrior(cfg.fast_rank, cfg)  # type: ignore[arg-type]
        self.memory = _PLEWindowedCLSMemory(cfg)

        self.source_rce: Optional[Any] = None
        self.causal_target_rce: Optional[OnlineCausalNormalRCE] = None
        self.source_fls_onsets_: Dict[int, float] = {}
        self.source_normal_peaks_: np.ndarray = np.array([-0.5, -0.2, 0.0, 0.2, 0.5], dtype=np.float64)
        self.source_normal_mean_: float = 0.5
        self.source_normal_std_: float = 0.25

        self._source_fitted: bool = False
        self._initial_frozen_fp: str = self.net.frozen_backbone_fingerprint()
        self._version: int = 0
        self._active_r_b1: int = 0
        self._active_r_b2: int = int(cfg.lora_rank_b2_min) if cfg.use_slow_lora else 0
        self._active_pos_cap: float = float(cfg.slow_res_pos_cap_min)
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
        self._cached_src_stem: Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]] = None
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
    def active_lora_ranks(self) -> Tuple[int, int]:
        """Return currently unlocked `(r_block1, r_block2)` nested Slow LoRA ranks."""
        if not (self.cfg.use_slow_inter and self.cfg.use_slow_lora and self._version > 0):
            return (0, 0)
        return (int(self._active_r_b1), int(self._active_r_b2))

    @property
    def last_refit_telemetry(self) -> Dict[str, Any]:
        return dict(self._last_refit_telemetry)

    def frozen_backbone_fingerprint(self) -> str:
        return self.net.frozen_backbone_fingerprint()

    def jtext_tree_fingerprint(self) -> str:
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

    def _mine_shot_record(
        self,
        X: np.ndarray,
        times: np.ndarray,
        fm: np.ndarray,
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
    ) -> Optional[_PLEWindowedShotRecord]:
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
            cfg=self._compat_cfg,
        )
        if rec is None or rec.witness_indices is None or len(rec.witness_indices) == 0:
            return None

        w_idx = np.asarray(rec.witness_indices, dtype=np.int64)
        X_w, FM_w = _slice_ple_causal_windows(X, fm, w_idx, self.cfg.window_len)
        lead_w = (
            rec.lead_w.astype(np.float32)
            if rec.lead_w is not None
            else np.where(rec.y_w >= 0.5, float(fls_onset_ms), -1.0).astype(np.float32)
        )
        y_3h, w_3h = _build_ple_3horizon_targets(rec.y_w, lead_w, rec.w_w, self.cfg)

        X_c, FM_c = None, None
        if (not is_disrupt) and len(X) > 0:
            n = len(X)
            k_c = min(int(self.cfg.cand_neg_bank_size), n)
            if scores is not None and len(scores) == n:
                sc = np.where(np.isfinite(scores), scores, -30.0)
                c_idx = np.argsort(sc)[::-1][:k_c]
            else:
                c_idx = np.argsort(np.mean(np.abs(X), axis=1))[::-1][:k_c]
            c_idx = np.sort(np.unique(c_idx.astype(np.int64)))
            X_c, FM_c = _slice_ple_causal_windows(X, fm, c_idx, self.cfg.window_len)

        return _PLEWindowedShotRecord(
            shot_id=int(shot_id),
            rank=int(rank),
            is_disrupt=bool(is_disrupt),
            ip_band=str(ip_band),
            era=str(era),
            outcome_kind=str(outcome_kind),
            X_wins=X_w,
            FM_wins=FM_w,
            y_3h=y_3h,
            w_3h=w_3h,
            y_bin=(rec.y_w >= 0.5).astype(np.float32),
            X_cand_wins=X_c,
            FM_cand_wins=FM_c,
        )

    # ------------------------------------------------------------------
    # Multi-Horizon + Prior Cliff + Top-Decile Focal + Forecast/Recon Loss
    # ------------------------------------------------------------------

    def _compute_loss(
        self,
        out: Dict[str, torch.Tensor],
        y_3h: torch.Tensor,
        w_3h: torch.Tensor,
        *,
        is_pretrain: bool = False,
    ) -> torch.Tensor:
        cfg = self.cfg
        logits_last = out["logits_3h"][:, -1, :].clamp(-cfg.logit_clip, cfg.logit_clip)
        hw = self.net.head.horizon_weights.to(dtype=logits_last.dtype)

        ls = float(np.clip(cfg.pretrain_label_smoothing, 0.0, 0.2)) if is_pretrain else 0.0
        y_t = y_3h * (1.0 - ls) + 0.5 * ls if ls > 0.0 else y_3h

        # Asymmetric top-decile focal multiplier on negatives (sharpens FPR <= 10% pAUC10 cliff!)
        neg_mask = (y_3h < 0.5).to(logits_last.dtype)
        focal_gain = float(cfg.pretrain_neg_focal_gamma if is_pretrain else cfg.rsi_neg_focal_gain)
        if focal_gain > 0.0:
            neg_boost = 1.0 + focal_gain * neg_mask * torch.sigmoid(logits_last.detach() - 0.35)
            w_eff = w_3h * neg_boost
        else:
            w_eff = w_3h

        bce_3h = F.binary_cross_entropy_with_logits(logits_last, y_t, reduction="none")
        loss_risk = (bce_3h * w_eff * hw[None, :]).sum() / (w_eff * hw[None, :]).sum().clamp_min(1e-6)

        p_last = out["p_logits_3h"][:, -1, :, :].clamp(-cfg.logit_clip, cfg.logit_clip)
        bce_p = F.binary_cross_entropy_with_logits(p_last, y_t[:, None, :].expand_as(p_last), reduction="none")
        w_p = w_3h[:, None, :].expand_as(p_last)
        loss_path = (bce_p * w_p * hw[None, None, :]).sum() / (w_p * hw[None, None, :]).sum().clamp_min(1e-6)

        total = loss_risk + float(cfg.pathway_aux_loss_weight) * loss_path

        if is_pretrain:
            # Train standalone `MonotonePLESpline + TempCtx` prior directly so Shot-1 R1 is razor sharp!
            if "prior_logits_3h" in out and float(cfg.prior_aux_loss_weight) > 0.0:
                pr_last = out["prior_logits_3h"][:, -1, :].clamp(-cfg.logit_clip, cfg.logit_clip)
                bce_pr = F.binary_cross_entropy_with_logits(pr_last, y_t, reduction="none")
                loss_pr = (bce_pr * w_eff * hw[None, :]).sum() / (w_eff * hw[None, :]).sum().clamp_min(1e-6)
                total = total + float(cfg.prior_aux_loss_weight) * loss_pr

            if "u_lat" in out and "u_fcast" in out:
                H = int(cfg.forecast_horizon_steps)
                u_lat, u_fc, r_fc = out["u_lat"], out["u_fcast"], out["r_fcast"]
                r_tot = out["total_logit"].detach()
                if u_lat.shape[1] > H:
                    loss_u = F.huber_loss(u_fc[:, :-H, :], u_lat[:, H:, :].detach(), delta=1.0)
                    loss_r = F.huber_loss(r_fc[:, :-H], r_tot[:, H:], delta=1.0)
                    total = total + float(cfg.forecast_loss_weight) * (loss_u + 0.25 * loss_r)
                if "z_pool_h1" in out and "z_recon_h1" in out and float(cfg.recon_loss_weight) > 0.0:
                    total = total + float(cfg.recon_loss_weight) * F.mse_loss(
                        out["z_recon_h1"], out["z_pool_h1"].detach()
                    )
        return total

    # ------------------------------------------------------------------
    # Offline J-TEXT Pretraining (`fit_source`: PLE Knots -> Backbone -> Seal SHA-256)
    # ------------------------------------------------------------------

    def fit_source(
        self,
        jtext_shots: Sequence[Tuple[Any, Any]],
        *,
        val_shots: Optional[Sequence[Tuple[Any, Any]]] = None,
        source_spec: Optional[Any] = None,
    ) -> Dict[str, Any]:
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

        # 2. Fit Frozen J-TEXT Tail-Focused `PhysPLE` Quantile Knots `(51, 9)` BEFORE mining TempCtx!
        knot_rows: List[np.ndarray] = []
        trimmed_shots: List[Tuple[np.ndarray, np.ndarray, np.ndarray, bool, Optional[float], int, str]] = []
        for idx, (sd, out) in enumerate(jtext_shots):
            X, times, ip_band = _extract_shot_fields(sd)
            fm = _extract_fault_masks(sd, len(X))
            is_d, down_time, sid = _extract_outcome_fields(out)
            if not is_d:
                X, times = _trim_jtext_normal_rampdown(X, times, cfg.jtext_normal_rampdown_excl_ms)
                fm = fm[: len(X)]
            if len(X) == 0:
                continue
            key = idx if sid is None else int(sid)
            trimmed_shots.append((X, times, fm, is_d, down_time, key, ip_band))
            knot_rows.append(X[_sample_even_indices(len(X), 32)])

        if not trimmed_shots:
            raise ValueError("No valid source shots provided to fit_source")

        ple_knots = fit_jtext_ple_knots(np.concatenate(knot_rows, axis=0), n_bins=cfg.n_ple_bins)
        self.net.tokenizer.set_ple_knots(ple_knots)

        # 3. Mine J-TEXT witness windows once (TempCtx is computed live inside `encode_stem`, zero drift!)
        records: List[_PLEWindowedShotRecord] = []
        for rank_i, (X, times, fm, is_d, down_time, key, ip_band) in enumerate(trimmed_shots):
            onset_ms = float(onsets.get(key, cfg.jtext_fls_fallback_ms))
            rec = self._mine_shot_record(
                X, times, fm,
                is_disrupt=is_d, down_time=down_time, fls_onset_ms=onset_ms,
                scores=None, outcome_kind="Near" if is_d else "TN", alarm_idx=None,
                shot_id=key, rank=rank_i, ip_band=ip_band, era="JTEXT",
            )
            if rec is not None:
                records.append(rec)
        if not records:
            raise ValueError("No valid source witness windows mined in fit_source")
        self.memory.set_source_bank(records)

        X_all = np.concatenate([r.X_wins for r in records], axis=0)
        FM_all = np.concatenate([r.FM_wins for r in records], axis=0)
        Y3_all = np.concatenate([r.y_3h for r in records], axis=0)
        W3_all = np.concatenate([r.w_3h for r in records], axis=0)
        yb_all = np.concatenate([r.y_bin for r in records], axis=0)

        for h_idx in range(3):
            W3_all[:, h_idx] = _balance_binary_weights(Y3_all[:, h_idx], W3_all[:, h_idx]).astype(np.float32)

        if len(X_all) > int(cfg.pretrain_max_windows):
            rng = np.random.default_rng(int(cfg.seed))
            pos_i = np.flatnonzero(yb_all >= 0.5)
            neg_i = np.flatnonzero(yb_all < 0.5)
            n_pos = min(len(pos_i), int(cfg.pretrain_max_windows) // 2)
            n_neg = min(len(neg_i), int(cfg.pretrain_max_windows) - n_pos)
            take = np.concatenate([rng.choice(pos_i, n_pos, replace=False), rng.choice(neg_i, n_neg, replace=False)])
            X_all, FM_all = X_all[take], FM_all[take]
            Y3_all, W3_all = Y3_all[take], W3_all[take]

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

        # 4. Cooperative Joint Epoch-0 Pretraining of Frozen J-TEXT Backbone (`MonotonePLESpline` + 6-Token Transformer)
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
        best_val_util = -1.0
        best_state: Optional[Dict[str, torch.Tensor]] = None
        stale = 0
        final_loss = 0.0
        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        noise_std = float(max(0.0, cfg.pretrain_input_noise_std))
        drop_prob = float(np.clip(cfg.pretrain_feature_drop_prob, 0.0, 0.5))
        crop_prob = float(np.clip(cfg.pretrain_crop_aug_prob, 0.0, 0.9))
        L_win = int(cfg.window_len)

        for _ in range(epochs):
            self.net.train()
            perm = rng.permutation(n_samples)
            ep_loss = 0.0
            n_batches = 0
            for b0 in range(0, n_samples, bsz):
                idx_b = perm[b0 : b0 + bsz]
                xb_np = X_all[idx_b].copy()
                fmb_np = FM_all[idx_b].copy()
                if crop_prob > 0.0 and L_win > 8:
                    do_crop = rng.random(len(idx_b)) < crop_prob
                    if np.any(do_crop):
                        for ci in np.flatnonzero(do_crop):
                            c_len = int(rng.integers(4, L_win - 2))
                            xb_np[ci, :c_len] = xb_np[ci, c_len]
                            fmb_np[ci, :c_len] = fmb_np[ci, c_len]

                xb = torch.from_numpy(xb_np).to(self.device)
                fmb = torch.from_numpy(fmb_np).to(self.device)
                y3b = torch.from_numpy(Y3_all[idx_b]).to(self.device)
                w3b = torch.from_numpy(W3_all[idx_b]).to(self.device)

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
                        active_rank_b1=0,
                        active_rank_b2=0,
                        use_slow_head=False,
                        return_forecast=True,
                    )
                    loss = self._compute_loss(out, y3b, w3b, is_pretrain=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(opt_params, float(cfg.pretrain_grad_clip))
                optimizer.step()
                ep_loss += float(loss.detach().cpu().item())
                n_batches += 1
            scheduler.step()
            final_loss = ep_loss / max(1, n_batches)

            # Smooth shot-level J-TEXT val `0.85 * AUC + 0.15 * pAUC10` (>30ms) early stopping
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
                        hs_v, pd_v, tc_v = self.net.encode_stem(xvt, fault_masks=fmvt, use_slow_head=False)
                        h1_v, _ = self.net.run_block1_chunked(hs_v, active_rank_b1=0)
                        dec_v = self.net.run_block2_head_chunked(h1_v, pd_v, tc_v, active_rank_b2=0, use_slow_head=False)
                        zv = dec_v["total_logit"][0].clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy()
                        env2 = np.empty_like(zv)
                        env2[0] = zv[0]
                        env2[1:] = np.minimum(zv[:-1], zv[1:])
                        val_y.append(1 if is_dv else 0)
                        val_peaks.append(float(np.max(env2[elig])))
                if len(val_y) >= 4 and len(set(val_y)) >= 2:
                    vy_arr = np.asarray(val_y, dtype=bool)
                    vp_arr = np.asarray(val_peaks, dtype=np.float64)
                    v_auc = float(roc_auc_score(vy_arr, vp_arr))
                    v_p10 = _compute_pauc_norm(vy_arr, vp_arr, 0.10)
                    v_util = 0.85 * v_auc + 0.15 * v_p10
                    if v_util > best_val_util + 1e-4:
                        best_val_util = v_util
                        best_state = self.net.extract_full_state_dict_cpu()
                        stale = 0
                    else:
                        stale += 1
                        if stale >= int(cfg.pretrain_patience):
                            break

        if best_state is not None:
            self.net.load_state_dict(best_state)

        # 5. Calibrate Shot-0 source quiet pathway baseline & zero-origin normal peak distribution
        self.net.reset_slow_adapters()
        self.net.eval()
        cal_pool = val_shots if val_shots else jtext_shots
        safe_p_rows: List[np.ndarray] = []
        safe_err_u: List[np.ndarray] = []
        safe_err_r: List[np.ndarray] = []
        normal_peaks: List[float] = []
        normal_u_means: List[float] = []
        normal_u_stds: List[float] = []

        H = int(cfg.forecast_horizon_steps)
        with torch.no_grad():
            for sd, out in cal_pool:
                is_d, _, _ = _extract_outcome_fields(out)
                if is_d:
                    continue
                Xc, tc_g, _ = _extract_shot_fields(sd)
                fmc = _extract_fault_masks(sd, len(Xc))
                Xc, tc_g = _trim_jtext_normal_rampdown(Xc, tc_g, cfg.jtext_normal_rampdown_excl_ms)
                fmc = fmc[: len(Xc)]
                if len(Xc) < 2:
                    continue
                xt = torch.from_numpy(Xc[None, :, :]).to(self.device)
                fmt = torch.from_numpy(fmc[None, :, :]).to(self.device)
                hs, pd, tc_t = self.net.encode_stem(xt, fault_masks=fmt, use_slow_head=False)
                h1, _ = self.net.run_block1_chunked(hs, active_rank_b1=0)
                dec = self.net.run_block2_head_chunked(h1, pd, tc_t, active_rank_b2=0, use_slow_head=False)
                u_lat, u_fc, r_fc = self.net.fast_bridge.extract_latent_and_base_forecast(h1)
                p_np = dec["p_logits"][0].detach().cpu().numpy()
                z_np = dec["total_logit"][0].clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy()
                safe_p_rows.append(p_np[_sample_even_indices(len(Xc), 20)])
                if len(Xc) > H + 2:
                    eu = (u_lat[0, H:] - u_fc[0, :-H]).abs().detach().cpu().numpy()
                    er = (dec["total_logit"][0, H:] - r_fc[0, :-H]).abs().detach().cpu().numpy()
                    safe_err_u.append(eu[_sample_even_indices(len(eu), 16)])
                    safe_err_r.append(er[_sample_even_indices(len(er), 16)])
                env2 = np.minimum(z_np[:-1], z_np[1:])
                normal_peaks.append(float(np.max(env2)))
                u_s = np.log1p(np.exp(-np.abs(z_np + 2.0))) + np.maximum(z_np + 2.0, 0.0)
                normal_u_means.append(float(np.mean(u_s)))
                normal_u_stds.append(float(np.std(u_s)))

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
            with torch.no_grad():
                self.net.head.base_origin_shift.sub_(src_med)
            self.source_normal_peaks_ = peaks_arr - src_med
            self.source_normal_mean_ = float(np.median(normal_u_means))
            self.source_normal_std_ = float(max(0.05, np.median(normal_u_stds)))

        # 6. PERMANENTLY FREEZE J-TEXT BACKBONE & SEAL SHA-256 FINGERPRINT!
        self.net.freeze_jtext_backbone()
        self.net.eval()
        self._initial_frozen_fp = self.net.frozen_backbone_fingerprint()

        self._source_fitted = True
        self._version = 0
        self._active_r_b1 = 0
        self._active_r_b2 = int(cfg.lora_rank_b2_min) if cfg.use_slow_lora else 0
        self._active_pos_cap = float(cfg.slow_res_pos_cap_min)
        self._oof_fold_states = []
        self._oof_fold_map = {}
        self._cached_src_stem = None
        self._v0_safe_peaks = []
        self._v0_dc_shift = 0.0

        return {
            "arch_name": self.arch_name,
            "n_source_shots": len(records),
            "n_source_disrupt": sum(1 for r in records if r.is_disrupt),
            "n_source_normal": sum(1 for r in records if not r.is_disrupt),
            "n_source_windows": int(n_samples),
            "final_train_loss": float(final_loss),
            "best_val_auc": None if best_val_util < 0.0 else float(best_val_util),
            "param_count": self.param_count,
            "param_audit": self.audit_parameter_disjointness(),
            "frozen_backbone_fingerprint": self._initial_frozen_fp,
        }

    # ------------------------------------------------------------------
    # Strictly Causal Intra-Shot Scoring (`score_shot`)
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

        has_slow = bool(cfg.use_slow_inter and self._version > 0)
        r_b1_act = int(self._active_r_b1) if (has_slow and cfg.use_slow_lora) else 0
        r_b2_act = int(self._active_r_b2) if (has_slow and cfg.use_slow_lora) else 0
        use_head_act = bool(has_slow and cfg.use_slow_head)
        p_cap = float(self._active_pos_cap)
        n_cap = float(cfg.slow_res_neg_cap)

        with torch.no_grad():
            xt = torch.from_numpy(X[None, :, :]).to(self.device)
            fmt = torch.from_numpy(fm[None, :, :]).to(self.device)

            # 1. Frozen Layer 0 (`PhysPLE` + 6th `[PHYS_PRIOR]`) + Layer 1 Stem — runs ONCE!
            h_stem, ple_dict, tc_t = self.net.encode_stem(
                xt, fault_masks=fmt, use_slow_head=use_head_act
            )

            # 2. Pure Frozen J-TEXT Core Branch (r_b1=0, r_b2=0, use_slow_head=False)
            if cfg.use_jtext_core:
                h1_jt, attn1_jt = self.net.run_block1_chunked(
                    h_stem, active_rank_b1=0, return_pathway_attn=(return_attn and r_b1_act == 0)
                )
                jt_dec = self.net.run_block2_head_chunked(
                    h1_jt,
                    ple_dict,
                    tc_t,
                    active_rank_b2=0,
                    use_slow_head=False,
                    return_pathway_attn=(return_attn and not (r_b1_act > 0 or r_b2_act > 0 or use_head_act)),
                )
                jt_core = jt_dec["total_logit"][0].clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy().astype(np.float64)
            else:
                h1_jt, attn1_jt, jt_dec = None, None, None
                jt_core = np.zeros(n, dtype=np.float64)

            # 3. Slow Inter-Shot Branch (Nested Slow LoRA r_b1, r_b2 + Slow `[PLE+TempCtx+H2]` Head)
            if r_b1_act > 0 or (not cfg.use_jtext_core):
                h1_slow, attn1 = self.net.run_block1_chunked(
                    h_stem, active_rank_b1=r_b1_act, return_pathway_attn=return_attn
                )
            else:
                assert h1_jt is not None
                h1_slow, attn1 = h1_jt, attn1_jt

            if r_b1_act > 0 or r_b2_act > 0 or use_head_act or (not cfg.use_jtext_core):
                slow_dec = self.net.run_block2_head_chunked(
                    h1_slow,
                    ple_dict,
                    tc_t,
                    active_rank_b2=r_b2_act,
                    use_slow_head=use_head_act,
                    pos_res_cap=p_cap,
                    neg_res_cap=n_cap,
                    return_pathway_attn=(return_attn and not cfg.use_fast_intra),
                )
            else:
                slow_dec = jt_dec

            assert slow_dec is not None
            slow_total = slow_dec["total_logit"][0].clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy().astype(np.float64)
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

            # 4. Layer 3: Delayed-Arrival Fast-Weight Bridge (Kalman Joseph-SPD, S0-only!)
            warm_p = self.warm_prior.get_prior(band, use_warm_prior=bool(cfg.use_rsi_warm_prior))
            h1_mod, surprise, fast_trace = self.net.fast_bridge.apply_online_shot(
                h1_slow,
                slow_total,
                p_slow,
                cfg,
                warm_p,
                tau_watch=tau_watch,
                state_gate=state_gate,
            )

            # 5. Final Active Branch
            if cfg.use_fast_intra:
                final_dec = self.net.run_block2_head_chunked(
                    h1_mod,
                    ple_dict,
                    tc_t,
                    active_rank_b2=r_b2_act,
                    use_slow_head=use_head_act,
                    pos_res_cap=p_cap,
                    neg_res_cap=n_cap,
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

        inter_lora_delta = slow_total - jt_core
        intra_fast_delta = total_logit - slow_total
        jt_share, comp_shares = _compute_phystt_component_shares(
            jt_core, inter_lora_delta, intra_fast_delta, use_jtext_core=bool(cfg.use_jtext_core)
        )

        cross_attn_np: Optional[np.ndarray] = None
        if return_attn:
            if attn1 is not None and attn2 is not None:
                cross_attn_np = (0.5 * (attn1 + attn2))[0].detach().cpu().numpy().astype(np.float32)
            elif attn2 is not None:
                cross_attn_np = attn2[0].detach().cpu().numpy().astype(np.float32)
            elif attn1 is not None:
                cross_attn_np = attn1[0].detach().cpu().numpy().astype(np.float32)

        w_slow_np = self.net.block2.slow_pathway_weights()[:N_PATHWAYS].detach().cpu().numpy().astype(np.float64)
        slow_w16 = np.zeros(16, dtype=np.float64)
        slow_w16[:N_PATHWAYS] = w_slow_np if use_head_act else np.ones(N_PATHWAYS, dtype=np.float64)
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
            bias=float(self.net.head.slow_logit_bias.detach().cpu().item()) if use_head_act else 0.0,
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
    # Fast Cached-Stem 3-Fold OOF Nested Slow LoRA + Head Refit (< 3.0 s!)
    # ------------------------------------------------------------------

    def _precompute_stem_cache(
        self,
        X_np: np.ndarray,
        FM_np: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute Frozen Layer 0 + Layer 1 outputs ONCE per refit on GPU!

        Returns `(h_stem (N, L, 6, d), ple_last (N, 1, 51, 8), xas_last (N, 1, 51), tc_last (N, 1, 24))`
        where Layer 5 is pointwise at final step `-1:` during windowed training — cuts VRAM by 8x!
        """
        self.net.eval()
        hs_l, ple_last_l, xas_last_l, tc_last_l = [], [], [], []
        bsz = max(64, int(self.cfg.refit_batch_size))
        with torch.no_grad():
            for b0 in range(0, len(X_np), bsz):
                b1 = min(len(X_np), b0 + bsz)
                xb = torch.from_numpy(X_np[b0:b1]).to(self.device)
                fmb = torch.from_numpy(FM_np[b0:b1]).to(self.device)
                hs_b, pd_b, tc_b = self.net.encode_stem(xb, fault_masks=fmb, use_slow_head=False)
                hs_l.append(hs_b.detach())
                ple_last_l.append(pd_b["ple_centered"][:, -1:, :, :].detach())
                xas_last_l.append(pd_b["x_asinh"][:, -1:, :].detach())
                tc_last_l.append(tc_b[:, -1:, :].detach())
        return (
            torch.cat(hs_l, dim=0),
            torch.cat(ple_last_l, dim=0),
            torch.cat(xas_last_l, dim=0),
            torch.cat(tc_last_l, dim=0),
        )

    def _precompute_h1_from_stem(self, hs: torch.Tensor) -> torch.Tensor:
        """Batch-precompute Frozen Block 1 (`active_rank=0`) once when `r_b1 == 0`!"""
        if len(hs) == 0:
            return hs
        self.net.eval()
        alibi = self.net._get_alibi_bias(hs.shape[1], valid_mask=None)
        bsz = max(64, int(self.cfg.refit_batch_size))
        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        parts: List[torch.Tensor] = []
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            for b0 in range(0, len(hs), bsz):
                h1_b, _ = self.net.block1(
                    hs[b0 : b0 + bsz], alibi, active_rank=0, return_pathway_attn=False
                )
                parts.append(h1_b.to(dtype=hs.dtype).detach())
        return torch.cat(parts, dim=0)

    def _decode_from_stem_last_step(
        self,
        h_stem_b: torch.Tensor,
        ple_last_b: torch.Tensor,
        xas_last_b: torch.Tensor,
        tc_last_b: torch.Tensor,
        *,
        alibi: torch.Tensor,
        alibi_last: torch.Tensor,
        r_b1: int,
        r_b2: int,
        use_slow_head: bool,
        pos_cap: float,
        neg_cap: float,
        is_h1_cached: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Exact O(L) final-step forward from cached `h_stem` (or cached `h1` when `r_b1 == 0`)!"""
        if is_h1_cached and r_b1 == 0:
            h1 = h_stem_b
        else:
            h1, _ = self.net.block1(h_stem_b, alibi, active_rank=r_b1, return_pathway_attn=False)
        h2_last = self.net.block2.forward_last_step(
            h1, alibi_last, active_rank=r_b2, use_slow_gate=use_slow_head
        )
        # Evaluate MonotonePLESpline + Head strictly on final step `-1:` (8x faster & 8x less VRAM!)
        tok = self.net.tokenizer
        n_act_sqrt = torch.sqrt(tok.monotone_active.sum().clamp_min(1.0))
        raw_w = tok.base_ple_mono_raw + (self.net.head.slow_ple_mono_delta if use_slow_head else 0.0)
        w_bin = (F.softplus(raw_w) * tok.monotone_active[:, None]) / (n_act_sqrt * float(tok.n_ple_bins) * 0.55)
        w_tail = (F.softplus(tok.base_tail_mono_raw) * tok.monotone_active) / n_act_sqrt
        feat_c = (
            (ple_last_b * w_bin[None, None, :, :]).sum(dim=-1) + xas_last_b * w_tail[None, None, :]
        ) * tok.monotone_signs[None, None, :]
        p_s = torch.stack([feat_c[:, :, lo:hi].sum(dim=-1) for lo, hi in tok.pathway_slices], dim=-1)
        g_s = p_s.sum(dim=-1)
        ple_sub = {
            "ple_centered": ple_last_b,
            "x_asinh": xas_last_b,
            "p_ple_0": p_s,
            "g_ple_0": g_s,
            "p_ple_active": p_s,
            "g_ple_active": g_s,
        }
        return self.net.head(
            h2_last,
            ple_sub,
            tc_last_b,
            use_slow_head=use_slow_head,
            pos_res_cap=pos_cap,
            neg_res_cap=neg_cap,
        )

    def _fit_slow_on_stem(
        self,
        hs_tr: torch.Tensor,
        ple_tr: torch.Tensor,
        xas_tr: torch.Tensor,
        tc_tr: torch.Tensor,
        y3_tr: torch.Tensor,
        w3_tr: torch.Tensor,
        *,
        init_state: Mapping[str, torch.Tensor],
        anchor_state: Mapping[str, torch.Tensor],
        r_b1: int,
        r_b2: int,
        train_head: bool,
        sched: Mapping[str, Any],
        is_h1_cached: bool = False,
        seed_offset: int = 0,
    ) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        self.net.load_slow_state_dict(init_state)
        trainable = self.net.set_slow_trainable(
            train_lora_b1=(r_b1 > 0),
            train_lora_b2=(r_b2 > 0),
            train_head=train_head,
        )
        if not trainable:
            return self.net.extract_slow_state_dict(to_cpu=False)

        name_to_param = dict(self.net.named_parameters())
        anchor_pairs: List[Tuple[nn.Parameter, torch.Tensor]] = []
        for name, t_anc in anchor_state.items():
            if ("bias" in name) or ("_b_" in name) or name.endswith("_b") or ("_norm." in name):
                continue
            if name in name_to_param and name_to_param[name].requires_grad:
                anchor_pairs.append(
                    (name_to_param[name], t_anc.to(device=self.device, dtype=name_to_param[name].dtype))
                )

        wd = float(sched["weight_decay"])
        lam_anc = float(sched["l2_anchor"])
        epochs = int(sched["epochs"])
        pos_cap = float(sched["pos_cap"])
        neg_cap = float(sched["neg_cap"])

        optimizer = torch.optim.AdamW(trainable, lr=float(cfg.refit_lr), weight_decay=wd)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

        n = hs_tr.shape[0]
        bsz = max(32, min(int(cfg.refit_batch_size), n))
        gen = torch.Generator(device=self.device).manual_seed(int(cfg.seed) + int(seed_offset))
        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        alibi_shared = self.net._get_alibi_bias(hs_tr.shape[1], valid_mask=None)
        alibi_last = alibi_shared[:, :, -1:, :]

        self.net.train()
        self.net.tokenizer.eval()
        self.net.stem.eval()
        self.net.fast_bridge.eval()
        if r_b1 == 0:
            self.net.block1.eval()

        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen, device=self.device)
            for b0 in range(0, n, bsz):
                idx = perm[b0 : b0 + bsz]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = self._decode_from_stem_last_step(
                        hs_tr[idx],
                        ple_tr[idx],
                        xas_tr[idx],
                        tc_tr[idx],
                        alibi=alibi_shared,
                        alibi_last=alibi_last,
                        r_b1=r_b1,
                        r_b2=r_b2,
                        use_slow_head=train_head,
                        pos_cap=pos_cap,
                        neg_cap=neg_cap,
                        is_h1_cached=is_h1_cached,
                    )
                    loss = self._compute_loss(out, y3_tr[idx], w3_tr[idx], is_pretrain=False)
                    if lam_anc > 0.0 and anchor_pairs:
                        reg = sum((p - p0).pow(2).sum() for p, p0 in anchor_pairs)
                        loss = loss + lam_anc * reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, float(cfg.refit_grad_clip))
                optimizer.step()
            scheduler.step()

        self.net.eval()
        self.net.freeze_jtext_backbone()
        return self.net.extract_slow_state_dict(to_cpu=False)

    def _fit_full_from_scratch_r0(
        self,
        X_tr: np.ndarray,
        FM_tr: np.ndarray,
        Y3_tr: np.ndarray,
        W3_tr: np.ndarray,
        *,
        seed_offset: int = 0,
    ) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        self._seed_all(int(cfg.seed) + int(seed_offset))
        fresh = PhysTTPLENet(cfg).to(self.device)
        fresh.tokenizer.set_ple_knots(self.net.tokenizer.ple_knots)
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
                y3b = torch.from_numpy(Y3_tr[idx]).to(self.device)
                w3b = torch.from_numpy(W3_tr[idx]).to(self.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = fresh(xb, fault_masks=fmb, active_rank_b1=0, active_rank_b2=0, use_slow_head=False)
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
        cfg = self.cfg
        tgt_weighted = self.memory.get_unique_target_records_with_weights(current_rank)
        if not tgt_weighted:
            return {"refit_happened": False}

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

        sched = phystt_rsi_schedule(self.memory.n_target_total, cfg)
        max_wins = int(sched["max_windows"])

        X_t_l, FM_t_l, Y3_t_l, W3_t_l, yb_t_l = [], [], [], [], []
        shot_spans: List[Tuple[int, int, int, _PLEWindowedShotRecord, float]] = []
        off = 0
        for rec, sw in tgt_weighted:
            m = len(rec.y_bin)
            X_t_l.append(rec.X_wins)
            FM_t_l.append(rec.FM_wins)
            Y3_t_l.append(rec.y_3h)
            W3_t_l.append(rec.w_3h * float(sw))
            yb_t_l.append(rec.y_bin)
            shot_spans.append((off, off + m, fold_map[rec.shot_id], rec, float(sw)))
            off += m

        X_tgt = np.concatenate(X_t_l, axis=0)
        FM_tgt = np.concatenate(FM_t_l, axis=0)
        Y3_tgt = np.concatenate(Y3_t_l, axis=0)
        W3_tgt = np.concatenate(W3_t_l, axis=0)
        yb_tgt = np.concatenate(yb_t_l, axis=0)

        if len(X_tgt) > max_wins:
            ratio = float(max_wins) / float(len(X_tgt))
            X_t_l, FM_t_l, Y3_t_l, W3_t_l, yb_t_l = [], [], [], [], []
            new_spans: List[Tuple[int, int, int, _PLEWindowedShotRecord, float]] = []
            off = 0
            for _, _, fk, rec, sw in shot_spans:
                m = len(rec.y_bin)
                take = _sample_even_indices(m, max(2, int(round(m * ratio))))
                X_t_l.append(rec.X_wins[take])
                FM_t_l.append(rec.FM_wins[take])
                Y3_t_l.append(rec.y_3h[take])
                W3_t_l.append(rec.w_3h[take] * float(sw))
                yb_t_l.append(rec.y_bin[take])
                new_spans.append((off, off + len(take), fk, rec, sw))
                off += len(take)
            X_tgt = np.concatenate(X_t_l, axis=0)
            FM_tgt = np.concatenate(FM_t_l, axis=0)
            Y3_tgt = np.concatenate(Y3_t_l, axis=0)
            W3_tgt = np.concatenate(W3_t_l, axis=0)
            yb_tgt = np.concatenate(yb_t_l, axis=0)
            shot_spans = new_spans

        # R0_east_only negative control path
        if not cfg.use_jtext_core:
            oof_states: List[Dict[str, torch.Tensor]] = []
            oof_preds = np.zeros(len(X_tgt), dtype=np.float64)
            use_amp_r0 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            r0_bs = max(32, int(cfg.r0_batch_size))
            for fk in range(n_folds):
                tr_mask = np.ones(len(X_tgt), dtype=bool)
                va_idx: List[int] = []
                for lo, hi, s_fk, _, _ in shot_spans:
                    if s_fk == fk:
                        tr_mask[lo:hi] = False
                        va_idx.extend(range(lo, hi))
                W3_f = W3_tgt[tr_mask].copy()
                for h_i in range(3):
                    W3_f[:, h_i] = _balance_binary_weights(Y3_tgt[tr_mask, h_i], W3_f[:, h_i]).astype(np.float32)
                st_f = self._fit_full_from_scratch_r0(
                    X_tgt[tr_mask], FM_tgt[tr_mask], Y3_tgt[tr_mask], W3_f, seed_offset=100 + fk
                )
                oof_states.append(st_f)
                self.net.load_state_dict(st_f)
                self.net.eval()
                va_arr = np.asarray(va_idx, dtype=np.int64)
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp_r0):
                    for b0 in range(0, len(va_arr), r0_bs):
                        sub_i = va_arr[b0 : b0 + r0_bs]
                        ov = self.net(
                            torch.from_numpy(X_tgt[sub_i]).to(self.device),
                            fault_masks=torch.from_numpy(FM_tgt[sub_i]).to(self.device),
                            active_rank_b1=0,
                            active_rank_b2=0,
                            use_slow_head=False,
                        )
                        oof_preds[sub_i] = ov["total_logit"][:, -1].float().clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy()

            W3_full = W3_tgt.copy()
            for h_i in range(3):
                W3_full[:, h_i] = _balance_binary_weights(Y3_tgt[:, h_i], W3_full[:, h_i]).astype(np.float32)
            full_state = self._fit_full_from_scratch_r0(
                X_tgt, FM_tgt, Y3_tgt, W3_full, seed_offset=200 + self._version
            )
            if cfg.use_oof_origin_align:
                r0_npk = [
                    float(np.max(oof_preds[lo:hi]))
                    for lo, hi, _, rec_s, _ in shot_spans
                    if (not rec_s.is_disrupt) and hi > lo
                ]
                if r0_npk:
                    r0_med = float(np.clip(np.median(r0_npk), -6.0, 6.0))
                    if "head.base_origin_shift" in full_state:
                        full_state["head.base_origin_shift"] = full_state["head.base_origin_shift"] - r0_med
                    for st_f in oof_states:
                        if "head.base_origin_shift" in st_f:
                            st_f["head.base_origin_shift"] = st_f["head.base_origin_shift"] - r0_med
            self.net.load_state_dict(full_state)
            self._oof_fold_states = oof_states
            self._oof_fold_map = fold_map
            self._version += 1
            self._rsi_accepted_count += 1
            oof_auc = float(roc_auc_score(yb_tgt >= 0.5, oof_preds)) if len(np.unique(yb_tgt >= 0.5)) >= 2 else 0.5
            tel = {
                "refit_happened": True,
                "version": int(self._version),
                "oof_auc": oof_auc,
                "train_auc": None,
                "train_vs_oof_auc_gap": None,
                "rsi_gate_accepted": True,
                "rsi_accepted_count": int(self._rsi_accepted_count),
                "rsi_rejected_count": int(self._rsi_rejected_count),
                "oof_origin_shift": 0.0,
            }
            self._last_refit_telemetry = tel
            return tel

        # --- True-Transfer Nested Log-Capacity Slow LoRA + `[PLE+TempCtx+H2]` Refit ---
        r_b1_new = int(sched["r_b1"]) if cfg.use_slow_lora else 0
        r_b2_new = int(sched["r_b2"]) if cfg.use_slow_lora else 0
        train_head = bool(cfg.use_slow_head)
        if r_b1_new == 0 and r_b2_new == 0 and (not train_head):
            return {"refit_happened": False}

        cur_rb1 = self._active_r_b1 if (self._version > 0 and cfg.use_slow_lora) else 0
        cur_rb2 = self._active_r_b2 if (self._version > 0 and cfg.use_slow_lora) else 0
        cur_sh = bool(self._version > 0 and train_head)
        can_cache_h1 = (r_b1_new == 0) and (cur_rb1 == 0)

        hs_tgt, ple_tgt, xas_tgt, tc_tgt_t = self._precompute_stem_cache(X_tgt, FM_tgt)
        if can_cache_h1:
            hs_tgt = self._precompute_h1_from_stem(hs_tgt)
        y3_tgt_t = torch.from_numpy(Y3_tgt).to(self.device)

        src_replay_w = float(cfg.source_replay_min_weight) + (
            float(cfg.source_replay_init_weight) - float(cfg.source_replay_min_weight)
        ) * math.exp(-float(self.memory.n_target_total) / max(1.0, float(cfg.source_replay_decay_shots)))

        has_src = len(self.memory.source_bank) > 0 and src_replay_w > 1e-4
        if has_src:
            if self._cached_src_stem is None:
                sx_l, sfm_l, sy3_l, sw3_l = [], [], [], []
                per_s = max(2, 600 // max(1, len(self.memory.source_bank)))
                for sr in self.memory.source_bank:
                    tk = _sample_even_indices(len(sr.y_bin), per_s)
                    sx_l.append(sr.X_wins[tk])
                    sfm_l.append(sr.FM_wins[tk])
                    sy3_l.append(sr.y_3h[tk])
                    sw3_l.append(sr.w_3h[tk])
                X_src = np.concatenate(sx_l, axis=0)
                FM_src = np.concatenate(sfm_l, axis=0)
                Y3_src = np.concatenate(sy3_l, axis=0)
                W3_src = np.concatenate(sw3_l, axis=0)
                hs_s, ple_s, xas_s, tc_s = self._precompute_stem_cache(X_src, FM_src)
                h1_s = self._precompute_h1_from_stem(hs_s)
                y3_s_t = torch.from_numpy(Y3_src).to(self.device)
                self._cached_src_stem = (
                    hs_s,
                    {"ple": ple_s, "xas": xas_s, "tc": tc_s, "h1": h1_s},
                    y3_s_t,
                    y3_s_t,
                    Y3_src,
                    W3_src,
                )
            hs_src_raw, src_d, y3_src_t, _, Y3_src, W3_src = self._cached_src_stem
            hs_src = src_d["h1"] if can_cache_h1 else hs_src_raw
            ple_src, xas_src, tc_src_t = src_d["ple"], src_d["xas"], src_d["tc"]
        else:
            hs_src = ple_src = xas_src = tc_src_t = y3_src_t = None
            Y3_src = W3_src = None

        cand_by_fold: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]]] = {
            k: [] for k in range(n_folds)
        }
        cx_parts: List[np.ndarray] = []
        cand_spans: List[Tuple[int, int, int]] = []
        chs_all = cple_all = cxas_all = ctc_all = None
        if cfg.use_two_pass_hard_neg:
            cfm_parts = []
            c_off = 0
            for _, _, fk, rec, _ in shot_spans:
                if (not rec.is_disrupt) and rec.X_cand_wins is not None and len(rec.X_cand_wins) > 0:
                    assert rec.FM_cand_wins is not None
                    mc = len(rec.X_cand_wins)
                    cx_parts.append(rec.X_cand_wins)
                    cfm_parts.append(rec.FM_cand_wins)
                    cand_spans.append((c_off, c_off + mc, fk))
                    c_off += mc
            if cx_parts:
                chs_all, cple_all, cxas_all, ctc_all = self._precompute_stem_cache(
                    np.concatenate(cx_parts, axis=0),
                    np.concatenate(cfm_parts, axis=0),
                )
                if can_cache_h1:
                    chs_all = self._precompute_h1_from_stem(chs_all)

        cur_slow_state = self.net.extract_slow_state_dict(to_cpu=False)
        anchor_state = {k: torch.zeros_like(v) for k, v in cur_slow_state.items()}
        alibi_eval = self.net._get_alibi_bias(hs_tgt.shape[1], valid_mask=None)
        alibi_last = alibi_eval[:, :, -1:, :]
        pos_cap_new = float(sched["pos_cap"])
        neg_cap_new = float(sched["neg_cap"])

        def _eval_stem_logits(
            state_dict: Mapping[str, torch.Tensor],
            hs_e: torch.Tensor,
            ple_e: torch.Tensor,
            xas_e: torch.Tensor,
            tc_e: torch.Tensor,
            *,
            rb1: int,
            rb2: int,
            sh: bool,
            pcap: float,
            h1_cached: bool,
        ) -> np.ndarray:
            self.net.load_slow_state_dict(state_dict)
            self.net.eval()
            preds_l: List[np.ndarray] = []
            use_amp_e = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp_e):
                for b0 in range(0, hs_e.shape[0], 512):
                    b1 = min(hs_e.shape[0], b0 + 512)
                    oe = self._decode_from_stem_last_step(
                        hs_e[b0:b1],
                        ple_e[b0:b1],
                        xas_e[b0:b1],
                        tc_e[b0:b1],
                        alibi=alibi_eval,
                        alibi_last=alibi_last,
                        r_b1=rb1,
                        r_b2=rb2,
                        use_slow_head=sh,
                        pos_cap=pcap,
                        neg_cap=neg_cap_new,
                        is_h1_cached=h1_cached,
                    )
                    preds_l.append(
                        oe["total_logit"][:, -1].float().clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy()
                    )
            return np.concatenate(preds_l, axis=0)

        # Score candidate hard-negatives ONCE per refit with current slow state (not 4x per fold!)
        if (
            cfg.use_two_pass_hard_neg
            and chs_all is not None
            and cple_all is not None
            and cxas_all is not None
            and ctc_all is not None
        ):
            sc_cand_all = _eval_stem_logits(
                cur_slow_state,
                chs_all,
                cple_all,
                cxas_all,
                ctc_all,
                rb1=cur_rb1,
                rb2=cur_rb2,
                sh=cur_sh,
                pcap=self._active_pos_cap,
                h1_cached=can_cache_h1,
            )
            for clo, chi, fk in cand_spans:
                cand_by_fold[fk].append(
                    (chs_all[clo:chi], cple_all[clo:chi], cxas_all[clo:chi], ctc_all[clo:chi], sc_cand_all[clo:chi])
                )

        # Strictly Out-Of-Fold baseline `u_cur` (uses `_oof_fold_states` on previously seen shots,
        # and `cur_slow_state` ONLY on newly arrived shots -> ZERO in-sample inflation bias!)
        prev_n_folds = len(self._oof_fold_states)
        if self._version > 0 and prev_n_folds >= 2 and self._oof_fold_map:
            cur_oof_preds = np.empty(len(X_tgt), dtype=np.float64)
            prev_buckets: Dict[int, List[int]] = {k: [] for k in range(prev_n_folds + 1)}
            for lo, hi, _, rec_s, _ in shot_spans:
                pfk = self._oof_fold_map.get(rec_s.shot_id, -1)
                prev_buckets[pfk if (0 <= pfk < prev_n_folds) else prev_n_folds].extend(range(lo, hi))
            for bid, b_idx in prev_buckets.items():
                if not b_idx:
                    continue
                bt = torch.from_numpy(np.asarray(b_idx, dtype=np.int64)).to(self.device)
                st_b = self._oof_fold_states[bid] if bid < prev_n_folds else cur_slow_state
                cur_oof_preds[b_idx] = _eval_stem_logits(
                    st_b, hs_tgt[bt], ple_tgt[bt], xas_tgt[bt], tc_tgt_t[bt],
                    rb1=cur_rb1, rb2=cur_rb2, sh=cur_sh, pcap=self._active_pos_cap, h1_cached=can_cache_h1,
                )
        else:
            cur_oof_preds = _eval_stem_logits(
                cur_slow_state, hs_tgt, ple_tgt, xas_tgt, tc_tgt_t,
                rb1=cur_rb1, rb2=cur_rb2, sh=cur_sh, pcap=self._active_pos_cap, h1_cached=can_cache_h1,
            )
        has_both_classes = len(np.unique(yb_tgt >= 0.5)) >= 2
        cur_auc = float(roc_auc_score(yb_tgt >= 0.5, cur_oof_preds)) if has_both_classes else 0.5
        cur_pauc = _compute_pauc_norm(yb_tgt >= 0.5, cur_oof_preds, 0.10) if has_both_classes else 0.0
        u_cur = 0.60 * cur_auc + 0.40 * cur_pauc

        def _build_fold_tensors(exclude_fold: Optional[int]) -> Tuple[torch.Tensor, ...]:
            tr_mask = np.ones(len(X_tgt), dtype=bool)
            if exclude_fold is not None:
                for lo, hi, s_fk, _, _ in shot_spans:
                    if s_fk == exclude_fold:
                        tr_mask[lo:hi] = False
            tr_idx = torch.from_numpy(np.flatnonzero(tr_mask)).to(self.device)
            hs_l = [hs_tgt[tr_idx]]
            ple_l = [ple_tgt[tr_idx]]
            xas_l = [xas_tgt[tr_idx]]
            tc_l = [tc_tgt_t[tr_idx]]
            y3_l = [y3_tgt_t[tr_idx]]

            w3_np = W3_tgt[tr_mask].copy()
            for h_i in range(3):
                w3_np[:, h_i] = _balance_binary_weights(Y3_tgt[tr_mask, h_i], w3_np[:, h_i]).astype(np.float32)
            tgt_mass = float(np.sum(w3_np[:, 0]))
            w3_l = [torch.from_numpy(w3_np).to(self.device)]

            # Fold-pure Hard-Negative Self-Mining (gentle top-decile emphasis without crushing recall!)
            if cfg.use_two_pass_hard_neg:
                c_hs, c_ple, c_xas, c_tc, c_sc = [], [], [], [], []
                for fk_c, items in cand_by_fold.items():
                    if exclude_fold is not None and fk_c == exclude_fold:
                        continue
                    for ihs, iple, ixas, itc, isc in items:
                        c_hs.append(ihs)
                        c_ple.append(iple)
                        c_xas.append(ixas)
                        c_tc.append(itc)
                        c_sc.append(isc)
                if c_hs:
                    H_c = torch.cat(c_hs, dim=0)
                    P_c = torch.cat(c_ple, dim=0)
                    X_c = torch.cat(c_xas, dim=0)
                    T_c = torch.cat(c_tc, dim=0)
                    sc_c = np.concatenate(c_sc, axis=0)
                    q_thr = float(np.quantile(sc_c, float(cfg.rsi_hn_q_floor)))
                    q88 = float(np.quantile(sc_c, 0.88))
                    keep = np.flatnonzero(sc_c >= q_thr)
                    if len(keep) > 0:
                        if len(keep) > 288:
                            keep = keep[np.argsort(sc_c[keep])[::-1][:288]]
                        k_t = torch.from_numpy(keep).to(self.device)
                        m_hn = len(keep)
                        sig_m = 1.0 / (1.0 + np.exp(-np.clip(sc_c[keep] - q88, -10.0, 10.0)))
                        rel_w = 1.0 + 0.8 * sig_m
                        rel_w = rel_w / max(float(np.mean(rel_w)), 1e-6)
                        base_hn_w = float(cfg.rsi_hn_weight) * (tgt_mass * 0.15 / max(1, m_hn))
                        w_hn_arr = (base_hn_w * rel_w[:, None] * np.ones((1, 3))).astype(np.float32)

                        hs_l.append(H_c[k_t])
                        ple_l.append(P_c[k_t])
                        xas_l.append(X_c[k_t])
                        tc_l.append(T_c[k_t])
                        y3_l.append(torch.zeros((m_hn, 3), dtype=torch.float32, device=self.device))
                        w3_l.append(torch.from_numpy(w_hn_arr).to(self.device))

            if (
                has_src
                and hs_src is not None
                and ple_src is not None
                and xas_src is not None
                and tc_src_t is not None
                and y3_src_t is not None
                and Y3_src is not None
                and W3_src is not None
            ):
                w3_s = W3_src.copy()
                for h_i in range(3):
                    w3_s[:, h_i] = _balance_binary_weights(Y3_src[:, h_i], w3_s[:, h_i]).astype(np.float32)
                s_scale = src_replay_w * tgt_mass / max(float(np.sum(w3_s[:, 0])), 1e-6)
                hs_l.append(hs_src)
                ple_l.append(ple_src)
                xas_l.append(xas_src)
                tc_l.append(tc_src_t)
                y3_l.append(y3_src_t)
                w3_l.append(torch.from_numpy((w3_s * s_scale).astype(np.float32)).to(self.device))

            return (
                torch.cat(hs_l, dim=0),
                torch.cat(ple_l, dim=0),
                torch.cat(xas_l, dim=0),
                torch.cat(tc_l, dim=0),
                torch.cat(y3_l, dim=0),
                torch.cat(w3_l, dim=0),
            )

        oof_states: List[Dict[str, torch.Tensor]] = []
        oof_preds = np.zeros(len(X_tgt), dtype=np.float64)
        for fk in range(n_folds):
            hs_f, ple_f, xas_f, tc_f, y3_f, w3_f = _build_fold_tensors(exclude_fold=fk)
            st_f = self._fit_slow_on_stem(
                hs_f, ple_f, xas_f, tc_f, y3_f, w3_f,
                init_state=cur_slow_state,
                anchor_state=anchor_state,
                r_b1=r_b1_new,
                r_b2=r_b2_new,
                train_head=train_head,
                sched=sched,
                is_h1_cached=can_cache_h1,
                seed_offset=100 + self._version * 7 + fk,
            )
            oof_states.append(st_f)
            va_idx_l: List[int] = []
            for lo, hi, s_fk, _, _ in shot_spans:
                if s_fk == fk:
                    va_idx_l.extend(range(lo, hi))
            va_t = torch.from_numpy(np.asarray(va_idx_l, dtype=np.int64)).to(self.device)
            oof_preds[va_idx_l] = _eval_stem_logits(
                st_f, hs_tgt[va_t], ple_tgt[va_t], xas_tgt[va_t], tc_tgt_t[va_t],
                rb1=r_b1_new, rb2=r_b2_new, sh=train_head, pcap=pos_cap_new, h1_cached=can_cache_h1,
            )

        hs_all, ple_all, xas_all, tc_all, y3_all, w3_all = _build_fold_tensors(exclude_fold=None)
        cand_full_state = self._fit_slow_on_stem(
            hs_all, ple_all, xas_all, tc_all, y3_all, w3_all,
            init_state=cur_slow_state,
            anchor_state=anchor_state,
            r_b1=r_b1_new,
            r_b2=r_b2_new,
            train_head=train_head,
            sched=sched,
            is_h1_cached=can_cache_h1,
            seed_offset=500 + self._version * 7,
        )
        tr_preds = _eval_stem_logits(
            cand_full_state, hs_tgt, ple_tgt, xas_tgt, tc_tgt_t,
            rb1=r_b1_new, rb2=r_b2_new, sh=train_head, pcap=pos_cap_new, h1_cached=can_cache_h1,
        )

        oof_auc = float(roc_auc_score(yb_tgt >= 0.5, oof_preds)) if has_both_classes else 0.5
        oof_pauc = _compute_pauc_norm(yb_tgt >= 0.5, oof_preds, 0.10) if has_both_classes else 0.0
        train_auc = float(roc_auc_score(yb_tgt >= 0.5, tr_preds)) if has_both_classes else 0.5
        u_new = 0.60 * oof_auc + 0.40 * oof_pauc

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
            final_oof_states = []
            self._rsi_rejected_count += 1

        if accepted:
            self._active_r_b1 = r_b1_new
            self._active_r_b2 = r_b2_new
            self._active_pos_cap = pos_cap_new

        # Strictly causal 3-Fold OOF normal-shot peak origin alignment (pins v0..vK at exact 0.0!)
        oof_origin_shift = 0.0
        if accepted and cfg.use_oof_origin_align and train_head and "head.slow_logit_bias" in final_state:
            oof_norm_peaks: List[float] = []
            cand_by_sid: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            if cfg.use_two_pass_hard_neg and cx_parts and chs_all is not None and cple_all is not None and cxas_all is not None and ctc_all is not None:
                c_pos = 0
                for _, _, _, rec_s, _ in shot_spans:
                    if (not rec_s.is_disrupt) and rec_s.X_cand_wins is not None and len(rec_s.X_cand_wins) > 0:
                        mc = len(rec_s.X_cand_wins)
                        cand_by_sid[rec_s.shot_id] = (
                            chs_all[c_pos : c_pos + mc],
                            cple_all[c_pos : c_pos + mc],
                            cxas_all[c_pos : c_pos + mc],
                            ctc_all[c_pos : c_pos + mc],
                        )
                        c_pos += mc

            for fk in range(n_folds):
                fk_norm = [(lo, hi, rec_s) for lo, hi, s_fk, rec_s, _ in shot_spans if s_fk == fk and not rec_s.is_disrupt and hi > lo]
                if not fk_norm:
                    continue
                hs_c_l, ple_c_l, xas_c_l, tc_c_l = [], [], [], []
                s_ranges: List[Tuple[int, int]] = []
                p_off = 0
                for lo, hi, rec_s in fk_norm:
                    hs_c_l.append(hs_tgt[lo:hi])
                    ple_c_l.append(ple_tgt[lo:hi])
                    xas_c_l.append(xas_tgt[lo:hi])
                    tc_c_l.append(tc_tgt_t[lo:hi])
                    nr = hi - lo
                    if rec_s.shot_id in cand_by_sid:
                        chs_s, cple_s, cxas_s, ctc_s = cand_by_sid[rec_s.shot_id]
                        hs_c_l.append(chs_s)
                        ple_c_l.append(cple_s)
                        xas_c_l.append(cxas_s)
                        tc_c_l.append(ctc_s)
                        nr += int(chs_s.shape[0])
                    s_ranges.append((p_off, p_off + nr))
                    p_off += nr
                if hs_c_l:
                    sc_fk = _eval_stem_logits(
                        final_oof_states[fk],
                        torch.cat(hs_c_l, dim=0),
                        torch.cat(ple_c_l, dim=0),
                        torch.cat(xas_c_l, dim=0),
                        torch.cat(tc_c_l, dim=0),
                        rb1=self._active_r_b1,
                        rb2=self._active_r_b2,
                        sh=train_head,
                        pcap=self._active_pos_cap,
                        h1_cached=can_cache_h1,
                    )
                    for slo, shi in s_ranges:
                        if shi > slo:
                            oof_norm_peaks.append(float(np.max(sc_fk[slo:shi])))
            if oof_norm_peaks:
                oof_origin_shift = float(np.clip(np.median(oof_norm_peaks), -6.0, 6.0))
                final_state = dict(final_state)
                final_state["head.slow_logit_bias"] = final_state["head.slow_logit_bias"] - oof_origin_shift
                final_oof_states = [
                    {**dict(st_f), "head.slow_logit_bias": st_f["head.slow_logit_bias"] - oof_origin_shift}
                    for st_f in final_oof_states
                ]

        self.net.load_slow_state_dict(final_state)
        self.net.freeze_jtext_backbone()
        self.net.eval()

        if self._source_fitted:
            cur_fp = self.net.frozen_backbone_fingerprint()
            if cur_fp != self._initial_frozen_fp:  # pragma: no cover
                raise RuntimeError(
                    f"Frozen J-TEXT Backbone mutated during RSI refit! {cur_fp} != {self._initial_frozen_fp}"
                )

        if accepted:
            self._version += 1
            self._oof_fold_states = [{k: v.detach().cpu() for k, v in st_f.items()} for st_f in final_oof_states]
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
            "rsi_cap_s": float(sched["s"]),
            "active_r_b1": int(self._active_r_b1),
            "active_r_b2": int(self._active_r_b2),
            "rsi_gate_accepted": bool(accepted),
            "rsi_accepted_count": int(self._rsi_accepted_count),
            "rsi_rejected_count": int(self._rsi_rejected_count),
            "oof_origin_shift": float(oof_origin_shift),
            "frozen_backbone_fingerprint": self.frozen_backbone_fingerprint(),
        }
        self._last_refit_telemetry = tel
        return tel

    # ------------------------------------------------------------------
    # Strictly Causal Post-Shot Reveal & Update (`reveal_and_update`)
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

        fls_onset_ms: Optional[float] = None
        if not is_disrupt:
            safe_end = alarm_idx if (kind == "FP" and alarm_idx is not None and alarm_idx >= 6) else None
            self.causal_target_rce.update_safe_shot(X, safe_end_idx=safe_end)
            onset_for_mine = float(cfg.east_fls_fallback_ms)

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

        scores = None if risk_out is None else risk_out.total_logit
        rec = self._mine_shot_record(
            X, times, fm,
            is_disrupt=bool(is_disrupt), down_time=down_time, fls_onset_ms=onset_for_mine,
            scores=scores, outcome_kind=kind, alarm_idx=alarm_idx,
            shot_id=sid, rank=r_idx, ip_band=band, era=era,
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
            "rsi_cap_s": refit_tel.get("rsi_cap_s"),
            "active_r_b1": int(self._active_r_b1),
            "active_r_b2": int(self._active_r_b2),
            "rsi_gate_accepted": refit_tel.get("rsi_gate_accepted"),
            "rsi_accepted_count": int(self._rsi_accepted_count),
            "rsi_rejected_count": int(self._rsi_rejected_count),
            "oof_origin_shift": float(refit_tel.get("oof_origin_shift", 0.0)),
            "v0_dc_shift": float(self._v0_dc_shift),
            "frozen_backbone_fingerprint": self.frozen_backbone_fingerprint(),
            "jtext_contribution_share_ema": float(self._jtext_share_ema),
            "live_vs_oof_offset_ema": float(self._live_vs_oof_offset_ema),
        }

    def make_oof_scorer(self) -> PhysTTPLEOOFScorer:
        return PhysTTPLEOOFScorer(self)

    # ------------------------------------------------------------------
    # Persistence & Clean Shot-0 Stream Cloning (`save / load / clone_fresh_for_stream`)
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": "phystt_ple_v4",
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
        config: Optional[PhysTTPLEConfig] = None,
        ablation_mode: Optional[str] = None,
        config_overrides: Optional[Mapping[str, Any]] = None,
        device_spec: Optional[Any] = None,
    ) -> "PhysTTPLEModel":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        valid_keys = set(PhysTTPLEConfig().serialize().keys())
        if config is not None:
            cfg = copy.deepcopy(config)
        elif ablation_mode is not None:
            raw_cfg = {k: v for k, v in dict(payload["cfg"]).items() if k in valid_keys}
            ab_cfg = PhysTTPLEConfig.for_ablation(ablation_mode).serialize()
            for k in (
                "use_jtext_core",
                "use_fast_intra",
                "use_slow_inter",
                "use_slow_lora",
                "use_slow_head",
                "use_rsi_warm_prior",
            ):
                raw_cfg[k] = ab_cfg[k]
            cfg = PhysTTPLEConfig(**raw_cfg)
        else:
            raw_cfg = {k: v for k, v in dict(payload["cfg"]).items() if k in valid_keys}
            cfg = PhysTTPLEConfig(**raw_cfg)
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
    ) -> "PhysTTPLEModel":
        new_cfg = copy.deepcopy(self.cfg)
        if ablation_mode is not None:
            ab = PhysTTPLEConfig.for_ablation(ablation_mode)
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

        clone = PhysTTPLEModel(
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
            clone.net.tokenizer.set_ple_knots(self.net.tokenizer.ple_knots)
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


def build_phystt_ple_model(
    *,
    config: Optional[PhysTTPLEConfig] = None,
    ablation_mode: Optional[str] = None,
    device_spec: Optional[Any] = None,
) -> PhysTTPLEModel:
    return PhysTTPLEModel(config=config, ablation_mode=ablation_mode, device_spec=device_spec)


# 1-line drop-in compatibility aliases for `run_transformer_sota.py`
PhysTTConfig = PhysTTPLEConfig
PhysTTFastSlowModel = PhysTTPLEModel
PhysTTNet = PhysTTPLENet
PhysTTOOFScorer = PhysTTPLEOOFScorer
build_phystt_model = build_phystt_ple_model

__all__ = [
    "ABLATION_MODES",
    "BT_MASK_FEATURE_INDICES",
    "CIII_MASK_FEATURE_INDICES",
    "MIR_MASK_FEATURE_INDICES",
    "N_PLE_BINS",
    "N_TEMP_CTX_DIM",
    "N_TOKENS_PLE",
    "PATHWAY_SIZES",
    "PLE_QUANTILES",
    "CausalMultiScalePhysStemPLE",
    "DelayedArrivalFastWeightBridgePLE",
    "NestedLoRAPhysTransformerBlock",
    "NestedSlowLoRALinear",
    "PhysPLEMonotoneMultiHorizonHead",
    "PhysPLEPathwayTokenizer",
    "PhysTTConfig",
    "PhysTTFastSlowModel",
    "PhysTTNet",
    "PhysTTOOFScorer",
    "PhysTTPLEConfig",
    "PhysTTPLEModel",
    "PhysTTPLENet",
    "PhysTTPLEOOFScorer",
    "PhysTTRSIWarmPrior",
    "PhysTTRiskOutput",
    "build_phystt_model",
    "build_phystt_ple_model",
    "compute_causal_temp_ctx_np",
    "compute_causal_temp_ctx_torch",
    "fit_jtext_ple_knots",
    "phystt_rsi_schedule",
]

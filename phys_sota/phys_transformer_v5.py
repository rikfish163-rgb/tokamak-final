"""Theorem-Guided Interpretable Fast-Slow Physics Transformer (`PhysTT-v5`).

5-layer (`L0`–`L4`) engineered PyTorch architecture built natively on `phys65_v5` (`physics_theorems.py`)
for universal cross-tokamak disruption transfer, large zero-leakage intra-shot AND inter-shot gains,
and full glass-box physical interpretability:

  - **L0 — Universal Dimensionless Theorem + 1 kHz Microstructure Tokenizer (`UniversalTheoremTokenizer`)**:
      * Consumes all 65 channels (`phys51_sota` + 14 parameter-free dimensionless physics theorems &
        1 kHz microstructure channels; seamlessly promotes 51-feature legacy inputs via `ensure_phys65_np`).
      * Replaces device-fitted quantile PLE knots (which distorted reverse `EAST -> J-TEXT` transfer)
        with fixed universal dimensionless knots `(-2.0, -0.75, -0.25, 0.0, 0.35, 0.85, 1.60, 2.75, 4.50)`
        + multi-scale `[asinh(x), asinh(0.35*x)]` basis + explicit missing-sensor blackout gates
        (`[m_Bt, m_CIII, m_mir]`).
      * Emits 6 semantically orthogonal tokens `[P1, P2, P3, P4, P5, T6_Theorem]` + strictly monotone
        universal physics prior + window-invariant `L=24` `TempCtx` (`0.0` drift vs `T6` OOF segments).

  - **L1 — Frozen Physics-Causal Graph Transformer Backbone (100% SHA-256 Immutable)**:
      * Left-edge-replicated multi-scale dilated Conv1D stem (`dilations=(1, 2, 4)`) + Causal ALiBi
        (`0.0` absolute-time / `StartTime` leakage).
      * Frozen Block 1 (`r_b1 = 0` permanently -> enables exact cached-`H1` `< 3 s` RSI refits!) with
        explicit `6x6` **DECAF Causal Event-Chain Attention Prior** (`P4 -> P5 -> P3 -> P1 <-> P2`,
        hub `T6`), exposing human-readable causal-edge attributions at every 5 ms timestep.

  - **L2 — High-Gain Intra-Shot Adaptation Engine (`HighGainIntraShotEngine`, 100% Zero-Label, `<= t`)**:
      * Single shared `@njit` kernel (`< 0.5 ms / 300 steps`) + exact differentiable PyTorch episodic
        mirror meta-trained end-to-end on the source tokamak with synthetic cross-device offset &
        noise-floor episodes:
        - **Mechanism A (Dynamics-Gated One-Sided Quiescent Baseline & Volatility Self-Calibration)**:
          Breaks the `tau_watch=0` lockout catch-22 by gating strictly on *stationarity of physics
          dynamics* rather than static logit level; suppresses persistent `low-Ip` static noise-floor
          offsets at BOTH feature and per-pathway levels, and provably freezes (`delta == 0.0`
          bit-identically) during `S1–S3` OR accelerating dynamics.
        - **Mechanism B (Meta-Learned `H=20 ms` Delayed-Arrival Directed Forward-Dynamics TTT)**:
          Depth-`H` circular FIFO queue + provably-SPD (`lambda_min(P) >= 1e-4` over 1,500+ steps)
          Joseph-form TTT-Linear fast weights over coupled `[p(t), r(t), u(t)]`, outputting BOTH
          fast-adapted latent representations AND an uncapped coherence-weighted positive
          **Physics Dynamics Surprise** risk channel.

  - **L3 — Inter-Shot Slow Adaptation & Meta-Prior Coupling (`predict -> seal -> reveal -> update`)**:
      * Disjoint Block-2 Nested Slow LoRA (`r_b2: 6 -> 20`, rsLoRA scaling, `B=0` at Shot #1) +
        bounded monotone-guided slow residual head + per-`Ip`-band Empirical-Bayes warm-prior
        coupling for L2 + strict 3-fold OOF `T6` calibration (`u_cur` strictly OOF) + cached-`H1`
        fast refits (`< 3 s`).

  - **L4 — Glass-Box Additive Multi-Horizon Head (`PhysV5AdditiveHead`)**:
      * Exact 5-term additive decomposition verified to `< 1e-12`:
        `source_core + intra_baseline_calib + intra_ttt_surprise + inter_slow_lora + inter_head == total_logit`
        (while maintaining 100% `v3/v4b` 3-term parity `jtext_core + inter_lora + intra_fast == total_logit`),
        plus per-pathway (`P1..P5`), 4-theorem (`T1..T4`), and `6x6` DECAF causal-edge attributions.
"""
from __future__ import annotations

import copy
import hashlib
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn

try:
    from numba import njit as _njit
except ImportError:  # pragma: no cover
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
from .phys_transformer import (
    ABLATION_MODES,
    PhysTTRiskOutput,
    _compute_pauc_norm,
    _compute_phystt_component_shares,
    _extract_fault_masks,
    _resolve_device,
    build_alibi_slopes,
    build_causal_alibi_bias,
)
from .phys_transformer_ple import (
    N_TEMP_CTX_DIM,
    NestedSlowLoRALinear,
    RMSNorm,
    compute_causal_temp_ctx_np,
)


def compute_causal_temp_ctx_torch(
    p_prior: torch.Tensor,
    g_prior: torch.Tensor,
    *,
    delta_steps: int = 4,
    max_window_steps: int = 16,
    short_mean_steps: int = 6,
    long_mean_steps: int = 24,
) -> torch.Tensor:
    """Fast FP32 fused-pooling causal `TempCtx (B, L, 24)` (`< 1e-6` exact parity with `compute_causal_temp_ctx_np`)."""
    bsz, seq_len, _ = p_prior.shape
    if seq_len == 0:
        return torch.empty((bsz, 0, N_TEMP_CTX_DIM), dtype=p_prior.dtype, device=p_prior.device)

    S = torch.cat([p_prior.float(), g_prior.float().unsqueeze(-1)], dim=-1)  # (B, L, 6)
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

    # Channel-first (B, 6, L) for fused 1D max_pool / avg_pool (avoids 1/64-rate FP64 on RTX 3070!)
    St = S.transpose(1, 2)  # (B, 6, L)
    if w_max == 1 or seq_len == 1:
        max_80 = cur
    else:
        s_pad_m = F.pad(St, (w_max - 1, 0), mode="replicate")
        max_80 = F.max_pool1d(s_pad_m, kernel_size=w_max, stride=1).transpose(1, 2)

    if w_l == 1 or seq_len == 1:
        sust = torch.zeros_like(cur)
    else:
        s_pad_s = F.pad(St, (w_s - 1, 0), mode="replicate")
        s_pad_l = F.pad(St, (w_l - 1, 0), mode="replicate")
        mean_s = F.avg_pool1d(s_pad_s, kernel_size=w_s, stride=1).transpose(1, 2)
        mean_l = F.avg_pool1d(s_pad_l, kernel_size=w_l, stride=1).transpose(1, 2)
        sust = mean_s - mean_l

    return torch.cat([cur, delta_20, max_80, sust], dim=-1).to(dtype=p_prior.dtype)
from .physics_features import IDX_FEAT_COHERENCE
from .physics_theorems import (
    BT_MASK_FEATURE_INDICES_V5,
    CIII_MASK_FEATURE_INDICES_V5,
    DECAF_CAUSAL_PRIOR_6X6,
    MIR_MASK_FEATURE_INDICES_V5,
    MONOTONE_CONSTRAINTS_V5,
    N_FEATURES_V5,
    N_THEOREM_FEATURES,
    N_TOKENS_V5,
    N_UNIVERSAL_BINS,
    PATHWAY_INDICES_V5,
    PATHWAY_SIZES_V5,
    THEOREM_GROUP_INDICES,
    THEOREM_GROUP_NAMES,
    THEOREM_TOKEN_INDICES,
    UNIVERSAL_SPLINE_KNOTS,
    ensure_phys65_np,
)
from .thresholds_multi import eligible_mask


def _maybe_njit(fn):
    if _njit is not None:
        return _njit(cache=False)(fn)
    return fn


N_THEOREM_GROUPS: int = len(THEOREM_GROUP_NAMES)  # 4
L2_Y_DIM: int = N_PATHWAYS + 1  # 6: [p_1..p_5, r_base]


# ---------------------------------------------------------------------------
# Configuration & Exact 5-Term Glass-Box Output Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class PhysTTv5Config:
    """Configuration for `PhysTT-v5` (`L0`–`L4` + exact `R0..R5 + R5a` ablation parity)."""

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

    # --- Architecture dimensions (~250K params, < 12 ms/300 steps, < 1.2 GB VRAM) ---
    n_features: int = N_FEATURES_V5
    n_spline_bins: int = N_UNIVERSAL_BINS
    d_model: int = 64
    n_heads: int = 4
    ffn_mult: float = 2.0
    window_len: int = 32
    conv_dilations: tuple[int, int, int] = (1, 2, 4)
    conv_kernel_size: int = 3
    fast_rank: int = 8  # Compact latent state u(t) in R^8
    # Block 1 permanently frozen (r_b1 = 0) for exact cached-H1 < 3 s refits!
    lora_rank_b1_max: int = 0
    lora_rank_b2_min: int = 4
    lora_rank: int = 14  # Block-2 Nested Slow LoRA max rank (4 -> 14, disciplined vs over-hot 6 -> 20)
    lora_alpha: float = 4.0
    decaf_prior_init: float = 0.80
    decaf_bias_cap: float = 1.50
    dropout: float = 0.25
    chunk_size: int = 512

    # --- L4 Multi-Horizon Head & Bounded Slow Residual ---
    head_fls_weight: float = 0.45
    head_imm_weight: float = 0.35
    head_pre_weight: float = 0.20
    imm_horizon_ms: float = 90.0
    imm_tau_ms: float = 60.0
    pre_horizon_ms: float = 420.0
    monotone_skip_scale: float = 1.05
    monotone_tail_scale: float = 0.40
    neural_logit_cap: float = 1.25
    temp_ctx_logit_cap: float = 0.85
    slow_res_hidden: int = 64
    slow_res_pos_cap_min: float = 3.50
    slow_res_pos_cap_max: float = 5.00
    slow_res_neg_cap: float = 6.00
    pathway_aux_loss_weight: float = 0.25
    prior_aux_loss_weight: float = 0.35
    forecast_loss_weight: float = 0.22
    recon_loss_weight: float = 0.15
    meta_l2_loss_weight: float = 0.25
    meta_l2_epochs: int = 4
    logit_clip: float = 20.0

    # --- L2 High-Gain Intra-Shot Engine (100% Zero-Label, H = 20 ms Delayed Arrival) ---
    forecast_horizon_steps: int = 4  # H = 4 steps = 20 ms at 5 ms stride
    fast_prefix_steps: int = 20  # 100 ms causal stationary prefix baseline estimation
    fast_ramp_start: int = 2
    fast_ramp_steps: int = 6
    # Stationarity gate (decoupled from static r >= 0 so low-Ip safe shots calibrate!)
    fast_r_guard: float = 3.20
    fast_hot_start_gate: float = 3.20
    fast_coh_guard: float = 1.80
    fast_tau_stat: float = 2.60
    fast_delta_r_stat: float = 0.90
    fast_default_watch_tau: float = 0.0
    # Mechanism A: Feature + Per-Pathway One-Sided Dynamics-Gated Calibration
    fast_eta_feat: float = 0.006
    fast_feat_delta_gate: float = 0.45
    fast_feat_val_cap: float = 2.80
    fast_feat_above_base: float = 0.50
    fast_feat_base_cap: float = 2.50
    fast_eta_path: float = 0.015
    fast_path_delta_gate: float = 0.45
    fast_path_above_base: float = 0.50
    fast_path_disp_floor: float = 0.35
    fast_gamma_min: float = 0.55
    fast_gamma_max: float = 1.00
    fast_beta_max: float = 3.00
    fast_use_feat_calib: bool = True
    # Mechanism B: Joseph-SPD Directed Forward-Dynamics TTT (y in R^6, u in R^8)
    fast_rls_lambda: float = 0.94
    fast_rls_init_p: float = 0.30
    fast_rls_obs_noise: float = 0.05
    fast_step_scale: float = 0.45
    fast_decay_to_prior: float = 0.025
    fast_max_fro_norm: float = 1.50
    fast_max_bias_norm: float = 1.00
    fast_bridge_scale: float = 0.04
    surprise_sigma_floor: float = 0.35
    surprise_ema_alpha: float = 0.45
    surprise_deadzone_init: float = 2.00
    fast_surprise_logit_weight_init: float = 0.16
    # Round-2 Universal Causal L2 (Prefix Quiescent Calib + Multi-Pathway/Theorem Consensus + Spike Self-Damping)
    fast_v5c_enabled: bool = True
    fast_prefix_alpha_r: float = 0.55
    fast_prefix_ref_r: float = -0.80
    fast_spike_damp_w: float = 0.65
    fast_spike_deadzone: float = 1.00
    fast_pcons_w: float = 1.15
    fast_tcons_w: float = 1.05
    fast_ttt_surprise_scale: float = 0.08
    fast_ttt_bridge_v5c: float = 0.0

    # --- Cross-Version Zero-Origin Normal-Peak Alignment ---
    use_v0_dc_align: bool = True
    v0_dc_shrink_k: float = 2.0
    v0_dc_max_shift: float = 4.00
    use_oof_origin_align: bool = True

    # --- Inter-Shot L2 Meta-Prior Coupling (per dimensionless Ip-band) ---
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

    # --- Source Offline Pretraining + Stage-2 Frozen-Backbone L2 Calibration (CUDA) ---
    pretrain_epochs: int = 24
    pretrain_batch_size: int = 256
    pretrain_lr: float = 1.0e-3
    pretrain_weight_decay: float = 8.0e-2
    pretrain_grad_clip: float = 1.0
    pretrain_max_windows: int = 24000
    pretrain_patience: int = 7
    pretrain_input_noise_std: float = 0.09
    pretrain_feature_drop_prob: float = 0.12
    pretrain_crop_aug_prob: float = 0.35
    pretrain_label_smoothing: float = 0.04
    pretrain_meta_episode_prob: float = 0.50

    # --- Log-Capacity Inter-Shot RSI Schedule & Cached-H1 Refit ---
    rsi_cap_n0: int = 55
    rsi_cap_ns: float = 130.0
    rsi_cap_nmax: int = 950
    refit_epochs: int = 8
    refit_epochs_max: int = 10
    refit_batch_size: int = 512
    refit_lr: float = 1.2e-3
    refit_lora_lr_mult: float = 0.45
    refit_lora_anchor_mult: float = 2.5
    refit_weight_decay: float = 3.5e-2
    refit_weight_decay_min: float = 1.5e-2
    refit_l2_anchor: float = 0.022
    refit_l2_anchor_min: float = 0.008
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
    # Round-2 Target Inter-Shot Refit (Shot-Peak Top-Decile Ranking + FP Hard-Neg Mining + Shot-Peak OOF Gate)
    rsi_use_path_aux_in_refit: bool = False
    rsi_refit_temp: float = 3.00
    rsi_rank_loss_weight: float = 0.70
    rsi_rank_margin: float = 5.00
    rsi_rank_hard_neg_frac: float = 0.25
    rsi_shot_gate_tol: float = 0.008
    rsi_shot_pauc_drop_tol: float = 0.020
    rsi_hn_mass_frac: float = 0.35
    rsi_hn_max_windows: int = 512
    rsi_fp_shot_mult: float = 2.5
    rsi_low_ip_neg_mult: float = 1.4
    rsi_v5c_lora_lr_mult: float = 0.50
    rsi_v5c_lora_anchor_mult: float = 1.6
    rsi_v5c_anchor_scale: float = 0.45
    rsi_v5c_v0_shrink_k: float = 0.50
    r0_batch_size: int = 128
    r0_epochs: int = 8

    # --- CLS Dual Memory & Source Replay ---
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
    source_replay_init_weight: float = 0.05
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

    def serialize(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def for_ablation(cls, mode: str, **overrides: Any) -> PhysTTv5Config:
        """Construct canonical config matching the exact `R0..R5 + R5a` ablation matrix."""
        if mode == "R0_east_only":
            base = {
                "use_jtext_core": False,
                "use_fast_intra": False,
                "use_slow_inter": True,
                "use_slow_lora": True,
                "use_slow_head": True,
                "use_rsi_warm_prior": False,
            }
        elif mode == "R1_jtext_frozen":
            base = {
                "use_jtext_core": True,
                "use_fast_intra": False,
                "use_slow_inter": False,
                "use_slow_lora": False,
                "use_slow_head": False,
                "use_rsi_warm_prior": False,
            }
        elif mode == "R2_jtext_plus_intra_only":
            base = {
                "use_jtext_core": True,
                "use_fast_intra": True,
                "use_slow_inter": False,
                "use_slow_lora": False,
                "use_slow_head": False,
                "use_rsi_warm_prior": False,
            }
        elif mode == "R3_jtext_plus_rsi_inter_only":
            base = {
                "use_jtext_core": True,
                "use_fast_intra": False,
                "use_slow_inter": True,
                "use_slow_lora": True,
                "use_slow_head": True,
                "use_rsi_warm_prior": False,
            }
        elif mode == "R4_jtext_intra_plus_rsi_head_only":
            base = {
                "use_jtext_core": True,
                "use_fast_intra": True,
                "use_slow_inter": True,
                "use_slow_lora": False,
                "use_slow_head": True,
                "use_rsi_warm_prior": True,
            }
        elif mode == "R5a_full_no_intra":
            base = {
                "use_jtext_core": True,
                "use_fast_intra": False,
                "use_slow_inter": True,
                "use_slow_lora": True,
                "use_slow_head": True,
                "use_rsi_warm_prior": True,
            }
        elif mode == "R5_full_phystt":
            base = {
                "use_jtext_core": True,
                "use_fast_intra": True,
                "use_slow_inter": True,
                "use_slow_lora": True,
                "use_slow_head": True,
                "use_rsi_warm_prior": True,
            }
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


@dataclass
class PhysTTv5RiskOutput(PhysTTRiskOutput):
    """Exact 5-term glass-box additive output of `PhysTT-v5` (inherits 100% `v3/v4b` parity).

    Exact 5-term decomposition invariant (verified to < 1e-12):
        source_core_logit + intra_baseline_calib + intra_ttt_surprise
        + inter_slow_lora_delta + inter_head_delta == total_logit
    """

    source_core_logit: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    intra_baseline_calib: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    intra_ttt_surprise: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    inter_slow_lora_delta: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    inter_head_delta: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    theorem_contrib: np.ndarray | None = None  # (G, 4): [T1, T2, T3, T4]
    decaf_causal_attn: np.ndarray | None = None  # (G, 6, 6): [P1..P5, T6]
    decomposition_dict: dict[str, np.ndarray] = field(default_factory=dict)


def phystt_v5_rsi_schedule(n_target_shots: int, cfg: PhysTTv5Config) -> dict[str, Any]:
    """Smooth log-capacity schedule `s(N) in [0, 1]` with `r_b1 = 0` permanently (cached-H1!)."""
    n_eff = max(0, int(n_target_shots))
    r2_max = max(1, int(cfg.lora_rank))
    r2_min = max(1, min(r2_max, int(cfg.lora_rank_b2_min)))

    if not cfg.use_log_capacity_scaling:
        return {
            "s": 0.0,
            "r_b1": 0,
            "r_b2": r2_min if cfg.use_slow_lora else 0,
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
    else:
        num = math.log1p(float(n_eff - n0) / ns)
        den = math.log1p(float(nmax - n0) / ns)
        s = float(np.clip(num / max(den, 1e-9), 0.0, 1.0))

    r_b2 = round(float(r2_min) + s * float(r2_max - r2_min))
    pos_cap = float(cfg.slow_res_pos_cap_min) + s * float(cfg.slow_res_pos_cap_max - cfg.slow_res_pos_cap_min)
    wd = float(cfg.refit_weight_decay) + s * float(cfg.refit_weight_decay_min - cfg.refit_weight_decay)
    anc = float(cfg.refit_l2_anchor) + s * float(cfg.refit_l2_anchor_min - cfg.refit_l2_anchor)
    ep = round(float(cfg.refit_epochs) + s * float(cfg.refit_epochs_max - cfg.refit_epochs))
    mw = round(
            float(cfg.refit_max_target_windows)
            + s * float(cfg.refit_max_target_windows_max - cfg.refit_max_target_windows)
        )

    return {
        "s": float(s),
        "r_b1": 0,  # Block 1 permanently frozen -> exact cached-H1 < 3 s refits!
        "r_b2": max(1, min(r2_max, r_b2)) if cfg.use_slow_lora else 0,
        "pos_cap": max(0.5, float(pos_cap)),
        "neg_cap": max(1.0, float(cfg.slow_res_neg_cap)),
        "weight_decay": max(1e-4, float(wd)),
        "l2_anchor": max(0.0, float(anc)),
        "epochs": max(1, ep),
        "max_windows": max(256, mw),
    }


# ---------------------------------------------------------------------------
# L0: Universal Dimensionless Monotone Spline + 6-Token Theorem Tokenizer
# ---------------------------------------------------------------------------


class UniversalTheoremTokenizer(nn.Module):
    """L0: Universal fixed-knot dimensionless spline + multi-scale `asinh` tokenizer (`phys65_v5`).

    - ZERO device-fitted quantile knots -> immune to source-distribution shift (`EAST -> J-TEXT`
      and synthetic 3rd tokamak stay rock-solid!).
    - Explicit missing-sensor blackout gates (`[m_Bt, m_CIII, m_mir]`) hard-zero affected channels
      before spline encoding and attention.
    - Emits 6 tokens `[P1, P2, P3, P4, P5, T6_Theorem] in R^{B x L x 6 x d}` + monotone pathway
      priors + grouped 4-theorem attributions (`T1..T4`).
    """

    def __init__(
        self,
        d_model: int,
        *,
        monotone_skip_scale: float = 0.65,
        monotone_tail_scale: float = 0.35,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_bins = N_UNIVERSAL_BINS
        self.pathway_idx_list: tuple[tuple[int, ...], ...] = tuple(
            PATHWAY_INDICES_V5[p] for p in PATHWAY_NAMES
        )
        self.theorem_group_idx_list: tuple[tuple[int, ...], ...] = tuple(
            THEOREM_GROUP_INDICES[g] for g in THEOREM_GROUP_NAMES
        )

        # Register FIXED universal dimensionless knots (ZERO source-quantile fitting!)
        knots_1d = torch.tensor(UNIVERSAL_SPLINE_KNOTS, dtype=torch.float32)  # (9,)
        self.register_buffer("universal_knots", knots_1d)
        self.register_buffer("k_lo", knots_1d[:-1])  # (8,)
        self.register_buffer("k_widths", (knots_1d[1:] - knots_1d[:-1]).clamp_min(1e-3))  # (8,)
        self.register_buffer("ple_zero", ((-knots_1d[:-1]) / (knots_1d[1:] - knots_1d[:-1]).clamp_min(1e-3)).clamp(0.0, 1.0))

        mono_signs = torch.tensor(MONOTONE_CONSTRAINTS_V5, dtype=torch.float32)
        mono_active = (mono_signs != 0).to(torch.float32)
        self.register_buffer("monotone_signs", mono_signs)
        self.register_buffer("monotone_active", mono_active)

        # Pathway & theorem-group projection matrices + single contiguous permutation for fast GPU dispatch
        p_proj = torch.zeros((N_FEATURES_V5, N_PATHWAYS), dtype=torch.float32)
        p_mean = torch.zeros((N_FEATURES_V5, N_PATHWAYS), dtype=torch.float32)
        perm_list: list[int] = []
        p_slices: list[tuple[int, int]] = []
        cur_off = 0
        for p_idx, idxs in enumerate(self.pathway_idx_list):
            for fi in idxs:
                p_proj[fi, p_idx] = 1.0
                p_mean[fi, p_idx] = 1.0 / float(len(idxs))
                perm_list.append(fi)
            p_slices.append((cur_off, cur_off + len(idxs)))
            cur_off += len(idxs)
        self.pathway_perm_slices: tuple[tuple[int, int], ...] = tuple(p_slices)
        self.register_buffer("pathway_proj_mat", p_proj)
        self.register_buffer("pathway_mean_mat", p_mean)
        self.register_buffer("pathway_perm", torch.tensor(perm_list, dtype=torch.long))

        thm_proj = torch.zeros((N_FEATURES_V5, N_THEOREM_GROUPS), dtype=torch.float32)
        for g_idx, idxs in enumerate(self.theorem_group_idx_list):
            for fi in idxs:
                thm_proj[fi, g_idx] = 1.0
        self.register_buffer("thm_group_proj_mat", thm_proj)
        self.register_buffer("thm_tok_idx", torch.tensor(THEOREM_TOKEN_INDICES, dtype=torch.long))

        # Monotone Universal Spline weights (strictly > 0 via softplus on monotone_active features;
        # 1.25x initial theorem & 1 kHz microstructure boost on channels 51..64 so T1..T4 anchor Shot #1!)
        bin_profile = torch.linspace(0.35, 1.85, self.n_bins) * float(monotone_skip_scale)
        feat_boost = torch.ones((N_FEATURES_V5, 1), dtype=torch.float32)
        feat_boost[N_FEATURES_V5 - N_THEOREM_FEATURES :, :] = 1.25
        init_bin_raw = torch.log(torch.expm1((bin_profile[None, :] * feat_boost).clamp_min(1e-3)))
        self.base_mono_raw = nn.Parameter(init_bin_raw)
        tail_profile = torch.full((N_FEATURES_V5,), max(float(monotone_tail_scale), 1e-3), dtype=torch.float32)
        tail_profile[N_FEATURES_V5 - N_THEOREM_FEATURES :] *= 1.25
        self.base_tail_raw = nn.Parameter(torch.log(torch.expm1(tail_profile.clamp_min(1e-3))))

        # Per-pathway tokenizers: [ple(8*D_p), asinh(D_p), asinh_035(D_p), ch_mask(D_p)] = 11*D_p -> d -> d
        self.pathway_nets = nn.ModuleList()
        self.pathway_rel_gates = nn.ModuleList()
        for d_p in PATHWAY_SIZES_V5:
            in_dim = d_p * (self.n_bins + 3)  # 11 * D_p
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

        # 6th [THEOREM_ENERGY] token: [x_thm_asinh(9), p_prior_0(5), g_prior_0(1), TempCtx(24), fm(3)] = 42
        thm_in_dim = len(THEOREM_TOKEN_INDICES) + N_PATHWAYS + 1 + N_TEMP_CTX_DIM + 3
        self.theorem_token_net = nn.Sequential(
            nn.Linear(thm_in_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.token_embed = nn.Parameter(torch.randn(N_TOKENS_V5, d_model) * 0.02)
        self.out_norm = RMSNorm(d_model)

    def build_channel_health_mask(
        self,
        x: torch.Tensor,
        fault_masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, n_feat = x.shape
        if n_feat != N_FEATURES_V5:
            raise ValueError(f"Expected {N_FEATURES_V5} features, got {n_feat}")
        finite_mask = torch.isfinite(x).to(x.dtype)
        if fault_masks is None:
            fm = torch.ones((bsz, seq_len, 3), dtype=x.dtype, device=x.device)
        else:
            fm = torch.where(torch.isfinite(fault_masks), fault_masks, torch.zeros_like(fault_masks))
            fm = fm.to(dtype=x.dtype, device=x.device).clamp(0.0, 1.0)

        ch_mask = finite_mask.clone()
        for idx in BT_MASK_FEATURE_INDICES_V5:
            ch_mask[:, :, idx] = ch_mask[:, :, idx] * fm[:, :, 0]
        for idx in CIII_MASK_FEATURE_INDICES_V5:
            ch_mask[:, :, idx] = ch_mask[:, :, idx] * fm[:, :, 1]
        for idx in MIR_MASK_FEATURE_INDICES_V5:
            ch_mask[:, :, idx] = ch_mask[:, :, idx] * fm[:, :, 2]
        return ch_mask, fm

    def encode_universal_basis_and_prior(
        self,
        x: torch.Tensor,
        fault_masks: torch.Tensor | None = None,
        *,
        slow_mono_delta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Pointwise universal spline + multi-scale `asinh` encoding & monotone prior (zero lookahead)."""
        ch_mask, fm = self.build_channel_health_mask(x, fault_masks)
        x_safe = torch.where(torch.isfinite(x), x, torch.zeros_like(x)).clamp(-10.0, 10.0)
        x_asinh = torch.asinh(x_safe) * ch_mask
        x_asinh_wide = torch.asinh(0.35 * x_safe) * ch_mask

        # Universal fixed dimensionless thermometer basis centered at x == 0
        k_lo = self.k_lo.to(dtype=x.dtype)
        widths = self.k_widths.to(dtype=x.dtype)
        ple_zero = self.ple_zero.to(dtype=x.dtype)
        ple_raw = ((x_safe.unsqueeze(-1) - k_lo[None, None, None, :]) / widths[None, None, None, :]).clamp(0.0, 1.0)
        ple_centered = (ple_raw - ple_zero[None, None, None, :]) * ch_mask.unsqueeze(-1)  # (B, L, 65, 8)

        n_act_sqrt = torch.sqrt(self.monotone_active.sum().clamp_min(1.0))
        signs = self.monotone_signs.to(dtype=x.dtype)
        active = self.monotone_active.to(dtype=x.dtype)

        # Parameter-free signed dimensionless pathway signals for drift-free L=24 TempCtx!
        p_mean_m = self.pathway_mean_mat.to(dtype=x.dtype)
        p_proj_m = self.pathway_proj_mat.to(dtype=x.dtype)
        thm_proj_m = self.thm_group_proj_mat.to(dtype=x.dtype)

        signed_x = x_asinh * signs[None, None, :]
        s_path = torch.matmul(signed_x, p_mean_m)  # (B, L, 5)
        s_glob = s_path.mean(dim=-1)  # (B, L)

        w_bin_0 = (F.softplus(self.base_mono_raw) * active[:, None]) / (n_act_sqrt * float(self.n_bins) * 0.55)
        w_tail_0 = (F.softplus(self.base_tail_raw) * active) / n_act_sqrt
        feat_c_0 = (
            (ple_centered * w_bin_0[None, None, :, :]).sum(dim=-1) + x_asinh * w_tail_0[None, None, :]
        ) * signs[None, None, :]  # (B, L, 65)

        p_prior_0 = torch.matmul(feat_c_0, p_proj_m)  # (B, L, 5)
        g_prior_0 = p_prior_0.sum(dim=-1)  # (B, L)
        thm_prior_0 = torch.matmul(feat_c_0, thm_proj_m)  # (B, L, 4)

        if slow_mono_delta is not None:
            w_bin_s = (F.softplus(self.base_mono_raw + slow_mono_delta) * active[:, None]) / (
                n_act_sqrt * float(self.n_bins) * 0.55
            )
            feat_c_s = (
                (ple_centered * w_bin_s[None, None, :, :]).sum(dim=-1) + x_asinh * w_tail_0[None, None, :]
            ) * signs[None, None, :]
            p_prior_s = torch.matmul(feat_c_s, p_proj_m)
            g_prior_s = p_prior_s.sum(dim=-1)
            thm_prior_s = torch.matmul(feat_c_s, thm_proj_m)
        else:
            p_prior_s = p_prior_0
            g_prior_s = g_prior_0
            thm_prior_s = thm_prior_0

        return {
            "ple_centered": ple_centered,
            "x_asinh": x_asinh,
            "x_asinh_wide": x_asinh_wide,
            "ch_mask": ch_mask,
            "fm": fm,
            "s_path": s_path,
            "s_glob": s_glob,
            "p_prior_0": p_prior_0,
            "g_prior_0": g_prior_0,
            "p_prior_active": p_prior_s,
            "g_prior_active": g_prior_s,
            "thm_prior_0": thm_prior_0,
            "thm_prior_active": thm_prior_s,
        }

    def build_tokens(
        self,
        basis_dict: Mapping[str, torch.Tensor],
        temp_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble the 6 semantic tokens `[P1..P5, T6_Theorem] in R^{B x L x 6 x d}`."""
        ple_c = basis_dict["ple_centered"]
        x_as = basis_dict["x_asinh"]
        x_aw = basis_dict["x_asinh_wide"]
        ch_m = basis_dict["ch_mask"]
        fm = basis_dict["fm"]
        p_0 = basis_dict["p_prior_0"]
        g_0 = basis_dict["g_prior_0"]

        bsz, seq_len, _ = x_as.shape
        # Single contiguous permutation gather replaces 15 per-pathway index_select launches!
        feat_all = torch.cat(
            [ple_c, x_as.unsqueeze(-1), x_aw.unsqueeze(-1), ch_m.unsqueeze(-1)],
            dim=-1,
        )  # (B, L, 65, 11)
        feat_perm = feat_all.index_select(2, self.pathway_perm)
        tokens: list[torch.Tensor] = []
        for p_idx, (lo, hi) in enumerate(self.pathway_perm_slices):
            fp = feat_perm[:, :, lo:hi, :]  # (B, L, D_p, 11)
            d_p = hi - lo
            xp_in = fp.reshape(bsz, seq_len, d_p * (self.n_bins + 3))
            rel_p = fp[:, :, :, -1].mean(dim=-1, keepdim=True)
            tok = self.pathway_nets[p_idx](xp_in)
            rel_gate = rel_p * (
                0.5 + 0.5 * torch.sigmoid(self.pathway_rel_gates[p_idx](torch.cat([rel_p, fm], dim=-1)))
            )
            tok = tok * rel_gate + self.token_embed[p_idx][None, None, :]
            tokens.append(tok)

        # 6th [THEOREM_ENERGY] Token: 9 Theorem invariants + Monotone Prior + 24-dim TempCtx + masks
        x_thm = x_as.index_select(2, self.thm_tok_idx).clamp(-8.0, 8.0)
        thm_in = torch.cat(
            [
                x_thm,
                p_0.clamp(-8.0, 8.0),
                g_0.clamp(-10.0, 10.0).unsqueeze(-1),
                temp_ctx.to(dtype=x_as.dtype).clamp(-10.0, 10.0),
                fm,
            ],
            dim=-1,
        )
        tok_thm = self.theorem_token_net(thm_in) + self.token_embed[N_PATHWAYS][None, None, :]
        tokens.append(tok_thm)

        h0 = torch.stack(tokens, dim=2)  # (B, L, 6, d)
        return self.out_norm(h0)


# ---------------------------------------------------------------------------
# L1: Causal Multi-Scale Stem & DECAF Causal-Graph Transformer Block
# ---------------------------------------------------------------------------


class CausalMultiScaleStemV5(nn.Module):
    """Strictly causal left-edge-replicated depthwise-separable dilated Conv1D across 6 tokens."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        dilations: tuple[int, int, int] = (1, 2, 4),
        kernel_size: int = 3,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.dilations = tuple(int(d) for d in dilations)
        self.kernel_size = int(kernel_size)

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

        branch_outs: list[torch.Tensor] = []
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


class DECAFGraphTransformerBlock(nn.Module):
    """Factored Spatio-Temporal Block with Explicit `6x6` DECAF Causal-Chain Attention Prior.

    - Block 1 uses `max_lora_rank = 0` (100% pure frozen `W_0`, enabling exact cached-`H1` refits!).
    - Block 2 uses Nested Rank-Sliced Slow LoRA (`r_b2: 6 -> 20`, zero-init `B = 0`).
    - Cross-pathway attention bias:
        `B_DECAF^(h) = softplus(alpha_h) * M_DECAF + beta_cap * tanh(delta_B^(h))`
      preserving physical causal-chain directionality from Shot #1 on any unseen tokamak!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        n_tokens: int = N_TOKENS_V5,
        ffn_mult: float = 2.0,
        window_len: int = 32,
        max_lora_rank: int = 0,
        lora_alpha: float = 10.0,
        decaf_prior_init: float = 0.80,
        decaf_bias_cap: float = 1.50,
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
        self.max_lora_rank = int(max(0, max_lora_rank))
        self.has_slow_gate = bool(has_slow_gate)
        self.decaf_bias_cap = float(decaf_bias_cap)

        # (a) Strictly Causal Temporal Self-Attention
        self.norm_t = RMSNorm(d_model)
        if self.max_lora_rank > 0:
            self.t_q: nn.Module = NestedSlowLoRALinear(
                d_model, d_model, max_rank=self.max_lora_rank, alpha=lora_alpha, bias=False
            )
            self.t_v: nn.Module = NestedSlowLoRALinear(
                d_model, d_model, max_rank=self.max_lora_rank, alpha=lora_alpha, bias=False
            )
        else:
            self.t_q = nn.Linear(d_model, d_model, bias=False)
            self.t_v = nn.Linear(d_model, d_model, bias=False)
        self.t_k = nn.Linear(d_model, d_model, bias=False)
        self.t_out = nn.Linear(d_model, d_model, bias=False)
        self.drop_t = nn.Dropout(dropout)

        # (b) DECAF Causal-Chain-Biased 6x6 Cross-Pathway Attention
        self.norm_p = RMSNorm(d_model)
        if self.max_lora_rank > 0:
            self.p_q: nn.Module = NestedSlowLoRALinear(
                d_model, d_model, max_rank=self.max_lora_rank, alpha=lora_alpha, bias=False
            )
            self.p_v: nn.Module = NestedSlowLoRALinear(
                d_model, d_model, max_rank=self.max_lora_rank, alpha=lora_alpha, bias=False
            )
        else:
            self.p_q = nn.Linear(d_model, d_model, bias=False)
            self.p_v = nn.Linear(d_model, d_model, bias=False)
        self.p_k = nn.Linear(d_model, d_model, bias=False)
        self.p_out = nn.Linear(d_model, d_model, bias=False)
        self.drop_p = nn.Dropout(dropout)

        self.register_buffer("decaf_prior_mat", torch.from_numpy(DECAF_CAUSAL_PRIOR_6X6.copy()))
        alpha_raw = math.log(math.expm1(max(float(decaf_prior_init), 1e-3)))
        self.decaf_prior_alpha = nn.Parameter(torch.full((n_heads,), alpha_raw))
        self.p_coupling_delta = nn.Parameter(torch.zeros(n_heads, n_tokens, n_tokens))

        # (c) SwiGLU FFN
        d_ff = round(d_model * ffn_mult)
        self.norm_ff = RMSNorm(d_model)
        self.ff_w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        if self.max_lora_rank > 0:
            self.ff_w3: nn.Module = NestedSlowLoRALinear(
                d_ff, d_model, max_rank=self.max_lora_rank, alpha=lora_alpha, bias=False
            )
        else:
            self.ff_w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop_ff = nn.Dropout(dropout)

        if self.has_slow_gate:
            self.slow_pathway_gate_delta = nn.Parameter(torch.zeros(n_tokens))
        else:
            self.register_parameter("slow_pathway_gate_delta", None)

    def _apply_maybe_lora(self, mod: nn.Module, x: torch.Tensor, active_rank: int) -> torch.Tensor:
        if isinstance(mod, NestedSlowLoRALinear):
            return mod(x, active_rank=active_rank)
        return mod(x)

    def decaf_attention_bias(self, dtype: torch.dtype) -> torch.Tensor:
        lam = F.softplus(self.decaf_prior_alpha).to(dtype=dtype)  # (H,) > 0
        prior = self.decaf_prior_mat.to(dtype=dtype)  # (6, 6)
        delta = self.decaf_bias_cap * torch.tanh(self.p_coupling_delta).to(dtype=dtype)
        return lam[:, None, None] * prior[None, :, :] + delta  # (H, 6, 6)

    def slow_pathway_weights(self) -> torch.Tensor:
        if self.slow_pathway_gate_delta is None:
            return torch.ones(self.n_tokens)
        return 1.0 + 0.6 * torch.tanh(self.slow_pathway_gate_delta)

    def reset_slow_adapters(self) -> None:
        for mod in (self.t_q, self.t_v, self.p_q, self.p_v, self.ff_w3):
            if isinstance(mod, NestedSlowLoRALinear):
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
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        bsz, seq_len, n_tok, dim = h.shape
        nh, hd = self.n_heads, self.head_dim
        r = int(max(0, active_rank))

        # (a) Strictly causal temporal self-attention per token
        ht = self.norm_t(h).permute(0, 2, 1, 3).contiguous().reshape(bsz * n_tok, seq_len, dim)
        q = self._apply_maybe_lora(self.t_q, ht, r).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)
        k = self.t_k(ht).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)
        v = self._apply_maybe_lora(self.t_v, ht, r).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)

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

        # (b) DECAF Causal-Chain-Biased 6x6 Cross-Pathway Attention
        hp = self.norm_p(h).reshape(bsz * seq_len, n_tok, dim)
        qp = self._apply_maybe_lora(self.p_q, hp, r).reshape(bsz * seq_len, n_tok, nh, hd).transpose(1, 2)
        kp = self.p_k(hp).reshape(bsz * seq_len, n_tok, nh, hd).transpose(1, 2)
        vp = self._apply_maybe_lora(self.p_v, hp, r).reshape(bsz * seq_len, n_tok, nh, hd).transpose(1, 2)

        decaf_b = self.decaf_attention_bias(qp.dtype)
        p_scores = torch.matmul(qp, kp.transpose(-1, -2)) * self.scale + decaf_b[None, :, :, :]
        attn_p = F.softmax(p_scores, dim=-1)
        out_p = torch.matmul(self.drop_p(attn_p), vp).transpose(1, 2).reshape(bsz, seq_len, n_tok, dim)
        h = h + self.p_out(out_p)

        attn_5x5: torch.Tensor | None = None
        attn_6x6: torch.Tensor | None = None
        if return_pathway_attn:
            attn_6x6 = attn_p.float().mean(dim=1).reshape(bsz, seq_len, n_tok, n_tok)
            sub5 = attn_6x6[:, :, :N_PATHWAYS, :N_PATHWAYS]
            attn_5x5 = sub5 / sub5.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        # (c) SwiGLU FFN
        hf = self.norm_ff(h)
        u_gate, u_val = self.ff_w12(hf).chunk(2, dim=-1)
        h = h + self.drop_ff(self._apply_maybe_lora(self.ff_w3, F.silu(u_gate) * u_val, r))

        if use_slow_gate and self.slow_pathway_gate_delta is not None:
            w_slow = self.slow_pathway_weights().to(dtype=h.dtype)
            h = h * w_slow[None, None, :, None]

        return h, attn_5x5, attn_6x6

    def forward_last_step(
        self,
        h: torch.Tensor,
        alibi_last: torch.Tensor,
        *,
        active_rank: int = 0,
        use_slow_gate: bool = False,
    ) -> torch.Tensor:
        """Exact O(L) final-step `h_out[:, -1:, :, :]` for fast cached-H1 windowed refits."""
        bsz, seq_len, n_tok, dim = h.shape
        nh, hd = self.n_heads, self.head_dim
        r = int(max(0, active_rank))

        ht = self.norm_t(h).permute(0, 2, 1, 3).contiguous().reshape(bsz * n_tok, seq_len, dim)
        ht_last = ht[:, -1:, :]
        q_last = self._apply_maybe_lora(self.t_q, ht_last, r).reshape(bsz * n_tok, 1, nh, hd).transpose(1, 2)
        k = self.t_k(ht).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)
        v = self._apply_maybe_lora(self.t_v, ht, r).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)

        t_scores = torch.matmul(q_last, k.transpose(-1, -2)) * self.scale + alibi_last.to(dtype=q_last.dtype)
        attn_t = self.drop_t(F.softmax(t_scores, dim=-1))
        out_t = torch.matmul(attn_t, v).transpose(1, 2).reshape(bsz, n_tok, 1, dim)
        h_last = h[:, -1:, :, :] + self.t_out(out_t).permute(0, 2, 1, 3).contiguous()

        hp = self.norm_p(h_last).reshape(bsz, n_tok, dim)
        qp = self._apply_maybe_lora(self.p_q, hp, r).reshape(bsz, n_tok, nh, hd).transpose(1, 2)
        kp = self.p_k(hp).reshape(bsz, n_tok, nh, hd).transpose(1, 2)
        vp = self._apply_maybe_lora(self.p_v, hp, r).reshape(bsz, n_tok, nh, hd).transpose(1, 2)

        decaf_b = self.decaf_attention_bias(qp.dtype)
        p_scores = torch.matmul(qp, kp.transpose(-1, -2)) * self.scale + decaf_b[None, :, :, :]
        out_p = torch.matmul(self.drop_p(F.softmax(p_scores, dim=-1)), vp).transpose(1, 2).reshape(
            bsz, 1, n_tok, dim
        )
        h_last = h_last + self.p_out(out_p)

        hf = self.norm_ff(h_last)
        u_gate, u_val = self.ff_w12(hf).chunk(2, dim=-1)
        h_last = h_last + self.drop_ff(self._apply_maybe_lora(self.ff_w3, F.silu(u_gate) * u_val, r))

        if use_slow_gate and self.slow_pathway_gate_delta is not None:
            w_slow = self.slow_pathway_weights().to(dtype=h_last.dtype)
            h_last = h_last * w_slow[None, None, :, None]
        return h_last


# ---------------------------------------------------------------------------
# L2: High-Gain Intra-Shot Adaptation Engine (Mechanism A + Mechanism B)
# ---------------------------------------------------------------------------


@_maybe_njit
def _joseph_spd_step(
    P: np.ndarray,           # (d, d) float64, updated IN-PLACE, provably SPD!
    x_vec: np.ndarray,       # (d,) float64
    q_proc: float,
    obs_r: float,
    p_init: float,
    p_max: float,
    Px: np.ndarray,          # (d,) scratch
    k_gain: np.ndarray,      # (d,) output Kalman gain
) -> None:
    """Exact O(d^2) symmetric Joseph-form covariance update (`lambda_min(P) >= 5e-4 > 1e-4` for all t!)."""
    d = P.shape[0]
    # 1. Predicted covariance P_pred = P + q_proc * I (strictly increases min eigenvalue)
    for i in range(d):
        P[i, i] = P[i, i] + q_proc

    # 2. Kalman gain k = P_pred x / (obs_r + x^T P_pred x)
    xPx = 0.0
    for i in range(d):
        acc = 0.0
        for j in range(d):
            acc += P[i, j] * x_vec[j]
        Px[i] = acc
        xPx += x_vec[i] * acc
    xPx = max(xPx, 0.0)
    denom = obs_r + xPx
    inv_denom = 1.0 / denom
    for i in range(d):
        k_gain[i] = Px[i] * inv_denom

    # 3. Exact O(d^2) symmetric Joseph identity:
    #    (I - k x^T) P_pred (I - x k^T) + obs_r k k^T = P_pred - k Px^T - Px k^T + (xPx + obs_r) k k^T
    tr = 0.0
    for i in range(d):
        ki = k_gain[i]
        pxi = Px[i]
        d_val = P[i, i] - 2.0 * ki * pxi + denom * ki * ki
        if (not math.isfinite(d_val)) or d_val < 0.0:
            d_val = 0.0
        P[i, i] = d_val
        tr += d_val
        for j in range(i + 1, d):
            v = P[i, j] - ki * Px[j] - pxi * k_gain[j] + denom * ki * k_gain[j]
            if not math.isfinite(v):
                v = 0.0
            P[i, j] = v
            P[j, i] = v

    # 4. Uniform trace bound (preserves SPD!) + convex isotropic floor (>= 6e-4 > 1e-4 unconditionally)
    max_tr = p_max * float(d)
    tr_scale = (max_tr / tr) if (tr > max_tr and tr > 0.0) else 1.0
    iso_floor = max(0.002 * p_init, 2e-4)
    scale_eff = 0.998 * tr_scale

    for i in range(d):
        P[i, i] = scale_eff * P[i, i] + iso_floor
        for j in range(i + 1, d):
            v = scale_eff * P[i, j]
            P[i, j] = v
            P[j, i] = v


@_maybe_njit
def _v5_intrashot_kernel(
    X_seq: np.ndarray,           # (G, 65) float64
    mono_pos_mask: np.ndarray,   # (65,) int8: 1 iff MONOTONE == +1
    r_base_seq: np.ndarray,      # (G,) float64
    p_slow_seq: np.ndarray,      # (G, 5) float64
    thm_seq: np.ndarray,         # (G, 4) float64
    coh_seq: np.ndarray,         # (G,) float64
    u_seq: np.ndarray,           # (G, r) float64
    y_base_fcast: np.ndarray,    # (G, 6) float64: f_0(phi(t))
    u_base_fcast: np.ndarray,    # (G, r) float64: g_0(u(t))
    ext_gate: np.ndarray,        # (G,) int8: -1 auto, 0 force freeze (S1-S3), 1 force safe
    use_fast_intra: bool,
    use_feat_calib: bool,
    use_v5c_calib: bool,
    prefix_alpha_r: float,
    prefix_ref_r: float,
    spike_damp_w: float,
    spike_deadzone: float,
    pcons_w: float,
    tcons_w: float,
    ttt_surprise_scale: float,
    horizon_H: int,
    prefix_steps: int,
    ramp_start: int,
    ramp_steps: int,
    r_guard: float,
    hot_start_gate: float,
    coh_guard: float,
    tau_stat: float,
    delta_r_stat: float,
    eta_feat: float,
    feat_delta_gate: float,
    feat_val_cap: float,
    feat_above_base: float,
    feat_base_cap: float,
    eta_path: float,
    path_delta_gate: float,
    path_above_base: float,
    path_disp_floor: float,
    gamma_min: float,
    gamma_max: float,
    beta_max: float,
    rls_lambda: float,
    rls_init_p: float,
    rls_obs_noise: float,
    step_scale: float,
    decay_to_prior: float,
    max_fro_norm: float,
    sigma_floor: float,
    surprise_ema_alpha: float,
    # Meta-learned frozen source parameters
    alpha_x: np.ndarray,         # (65,) float64 in [0, 0.75]
    alpha_p: np.ndarray,         # (5,) float64
    lambda_vol: np.ndarray,      # (5,) float64
    w_calib: np.ndarray,         # (5,) float64
    w_ttt: float,
    surprise_d0: float,
    # Inter-Shot Empirical-Bayes Warm Priors (shot-start state at t=0!)
    W_y_prior: np.ndarray,       # (6, 6+r+1) float64
    W_u_prior: np.ndarray,       # (r, r+1) float64
    sigma_y_prior: np.ndarray,   # (6,) float64
    b_ref_p_prior: np.ndarray,   # (5,) float64
) -> tuple[
    np.ndarray,  # X_cal (G, 65) float64
    np.ndarray,  # delta_path_calib (G,) float64
    np.ndarray,  # delta_ttt_surprise (G,) float64
    np.ndarray,  # surprise_tilde (G,) float64
    np.ndarray,  # delta_u_out (G, r) float64
    np.ndarray,  # ramp_out (G,) float64
    np.ndarray,  # gamma_trace (G, 5) float64
    np.ndarray,  # beta_trace (G, 5) float64
    np.ndarray,  # gate_trace (G,) int8
    np.ndarray,  # w_y_delta_norm (G,) float64
    np.ndarray,  # w_u_delta_norm (G,) float64
    np.ndarray,  # b_f_delta_norm (G,) float64
    np.ndarray,  # b_p_delta_norm (G,) float64
    np.ndarray,  # W_y_final (6, d_phi) float64
    np.ndarray,  # W_u_final (r, r+1) float64
    np.ndarray,  # sigma_y_final (6,) float64
    np.ndarray,  # b_p_final (5,) float64
    np.ndarray,  # P_y_final (d_phi, d_phi) float64
    np.ndarray,  # P_u_final (r+1, r+1) float64
    int,         # n_s0_updates
    bool,        # hot_start_bypass
]:
    """Strictly causal L2 kernel fusing Mechanism A (Feature+Pathway Self-Calib) & Mechanism B (Joseph-SPD TTT)."""
    G = X_seq.shape[0]
    F_dim = X_seq.shape[1]
    r = u_seq.shape[1]
    d_y = L2_Y_DIM  # 6
    d_phi = d_y + r + 1  # 15
    d_u1 = r + 1  # 9

    X_cal = X_seq.copy()
    delta_path_calib = np.zeros(G, dtype=np.float64)
    delta_ttt_surprise = np.zeros(G, dtype=np.float64)
    surprise_tilde = np.zeros(G, dtype=np.float64)
    delta_u_out = np.zeros((G, r), dtype=np.float64)
    ramp_out = np.zeros(G, dtype=np.float64)
    gamma_trace = np.ones((G, 5), dtype=np.float64)
    beta_trace = np.zeros((G, 5), dtype=np.float64)
    gate_trace = np.zeros(G, dtype=np.int8)
    w_y_delta_norm = np.zeros(G, dtype=np.float64)
    w_u_delta_norm = np.zeros(G, dtype=np.float64)
    b_f_delta_norm = np.zeros(G, dtype=np.float64)
    b_p_delta_norm = np.zeros(G, dtype=np.float64)

    # Initialize fast weights strictly from Inter-Shot Warm Prior
    W_y = W_y_prior.copy()
    W_u = W_u_prior.copy()
    sigma_y = sigma_y_prior.copy()
    for j in range(d_y):
        sigma_y[j] = max(sigma_y[j], sigma_floor)

    P_y = np.zeros((d_phi, d_phi), dtype=np.float64)
    for i in range(d_phi):
        P_y[i, i] = rls_init_p
    P_u = np.zeros((d_u1, d_u1), dtype=np.float64)
    for i in range(d_u1):
        P_u[i, i] = rls_init_p

    # Mechanism A ephemeral per-shot quiescent states (neutral at t=0!)
    b_feat = np.zeros(F_dim, dtype=np.float64)
    b_feat_init = np.zeros(F_dim, dtype=np.int8)
    b_path = b_ref_p_prior.copy()
    b_path_init = np.zeros(5, dtype=np.int8)
    s_path = np.full(5, path_disp_floor, dtype=np.float64)
    gamma_fast = np.ones(5, dtype=np.float64)
    beta_fast = np.zeros(5, dtype=np.float64)
    # Round-2 prefix-quiescent & causal 12-step EMA states (neutral at t=0, frozen after prefix_steps!)
    b_r_pre = r_base_seq[0] if G > 0 else 0.0
    b_p_pre = np.zeros(5, dtype=np.float64)
    b_t_pre = np.zeros(4, dtype=np.float64)
    if G > 0:
        for p in range(5):
            b_p_pre[p] = p_slow_seq[0, p]
        for g in range(4):
            b_t_pre[g] = thm_seq[0, g]
    n_pre_cnt = 1
    ema12_r = b_r_pre
    dp_tmp = np.zeros(5, dtype=np.float64)
    dt_tmp = np.zeros(4, dtype=np.float64)

    # Depth-H circular FIFO queues (strictly delayed arrival: t-H -> t!)
    q_y_hat = np.zeros((horizon_H, d_y), dtype=np.float64)
    q_u_hat = np.zeros((horizon_H, r), dtype=np.float64)
    q_phi = np.zeros((horizon_H, d_phi), dtype=np.float64)
    q_u1 = np.zeros((horizon_H, d_u1), dtype=np.float64)
    q_count = 0

    # Scratch arrays for O(d^2) Joseph-SPD updates
    Py_x = np.zeros(d_phi, dtype=np.float64)
    ky = np.zeros(d_phi, dtype=np.float64)
    Pu_x = np.zeros(d_u1, dtype=np.float64)
    ku = np.zeros(d_u1, dtype=np.float64)

    y_cur = np.zeros(d_y, dtype=np.float64)
    phi_cur = np.zeros(d_phi, dtype=np.float64)
    u1_cur = np.zeros(d_u1, dtype=np.float64)
    e_y = np.zeros(d_y, dtype=np.float64)
    e_u = np.zeros(r, dtype=np.float64)
    z_y_pos = np.zeros(d_y, dtype=np.float64)

    hot_start_bypass = False
    n_s0_updates = 0
    s_tilde_prev = 0.0
    q_proc = (1.0 - rls_lambda) * rls_init_p
    q_proc = max(q_proc, 1e-5)
    obs_r = max(0.0001, rls_obs_noise)

    for t in range(G):
        # 1. Assemble current coupled state y(t) = [p_1..p_5, r_base] and phi(t) = [y(t), u(t), 1]
        for p in range(5):
            y_cur[p] = p_slow_seq[t, p]
            phi_cur[p] = p_slow_seq[t, p]
        y_cur[5] = r_base_seq[t]
        phi_cur[5] = r_base_seq[t]
        for j in range(r):
            phi_cur[d_y + j] = u_seq[t, j]
            u1_cur[j] = u_seq[t, j]
        phi_cur[d_y + r] = 1.0
        u1_cur[r] = 1.0

        # Smooth causal ramp rho(t) = clip((t - ramp_start) / ramp_steps, 0, 1)
        if not use_fast_intra or t <= ramp_start:
            rho = 0.0
        else:
            rho = float(t - ramp_start) / float(ramp_steps if ramp_steps > 0 else 1)
            rho = min(rho, 1.0)
        ramp_out[t] = rho

        # Causal hot-start extreme check (requires BOTH extreme risk AND multi-pathway coherence,
        # so stationary low-Ip positive-offset safe shots NEVER lock out!)
        if t < 6 and (r_base_seq[t] >= hot_start_gate and coh_seq[t] >= coh_guard):
            hot_start_bypass = True

        # 2. Delayed-arrival check: pop forecast pushed at t - H
        has_arrival = q_count >= horizon_H
        slot = t % horizon_H
        s_raw_t = 0.0
        dyn_innov_t = 0.0

        if has_arrival:
            for j in range(d_y):
                ej = y_cur[j] - q_y_hat[slot, j]
                if not math.isfinite(ej):
                    ej = 0.0
                elif ej > 12.0:
                    ej = 12.0
                elif ej < -12.0:
                    ej = -12.0
                e_y[j] = ej
                sj = max(sigma_floor, sigma_y[j])
                z_y_pos[j] = (ej / sj) if ej > 0.0 else 0.0

            for j in range(r):
                eu = u_seq[t, j] - q_u_hat[slot, j]
                if not math.isfinite(eu):
                    eu = 0.0
                elif eu > 10.0:
                    eu = 10.0
                elif eu < -10.0:
                    eu = -10.0
                e_u[j] = eu

            # Top-2 positive pathway surprises + global risk surprise (uncapped, coherence-weighted!)
            top1 = 0.0
            top2 = 0.0
            for p in range(5):
                zp = z_y_pos[p]
                if zp >= top1:
                    top2 = top1
                    top1 = zp
                elif zp > top2:
                    top2 = zp
            coh_c = coh_seq[t]
            if coh_c < 0.0:
                coh_c = 0.0
            elif coh_c > 3.0:
                coh_c = 3.0
            coh_mult = 0.60 + 0.40 * (coh_c / 3.0)
            s_raw_t = (0.55 * z_y_pos[5] + 0.45 * 0.5 * (top1 + top2)) * coh_mult
            # Bidirectional innovation magnitude for stationarity gate
            dyn_innov_t = max(s_raw_t, abs(e_y[5]) / (max(sigma_floor, sigma_y[5])))

            exc = s_raw_t - surprise_d0
            s_inst = math.log1p(exc) if exc > 0.0 else 0.0
            s_tilde_t = (1.0 - surprise_ema_alpha) * s_tilde_prev + surprise_ema_alpha * s_inst
            s_tilde_prev = s_tilde_t
        else:
            s_tilde_t = (1.0 - surprise_ema_alpha) * s_tilde_prev
            s_tilde_prev = s_tilde_t

        surprise_tilde[t] = s_tilde_t if use_fast_intra else 0.0
        delta_ttt_surprise[t] = (rho * w_ttt * s_tilde_t) if use_fast_intra else 0.0

        # 3. Stationarity Gate g_stat(t) in {0, 1}
        #    - ext_gate[t] == 0 (S1-S3) ALWAYS forces g_stat = 0 (bit-identical 0.0 delta!).
        #    - Otherwise allows elevated static initial offset (e.g. EAST low-Ip safe shots) to calibrate
        #      ONLY while physics dynamics remain stationary; freezes immediately on acceleration!
        if not use_fast_intra or ext_gate[t] == 0:
            g_stat = 0
        elif ext_gate[t] == 1:
            g_stat = 1
        else:
            r_lag = r_base_seq[t - horizon_H] if t >= horizon_H else r_base_seq[0]
            dr_loc = abs(r_base_seq[t] - r_lag)
            if use_v5c_calib:
                # Decouple early-prefix stationarity from static r_base level (EAST low-Ip sits at r=+1..+4!)
                coh_lim = max(coh_guard, 2.20) if t < prefix_steps else coh_guard
                dr_lim = max(delta_r_stat, 1.20) if t < prefix_steps else delta_r_stat
                if (
                    hot_start_bypass
                    or (coh_seq[t] >= coh_lim)
                    or (dr_loc > dr_lim)
                    or (t >= prefix_steps and ((r_base_seq[t] >= max(r_guard, 4.20)) or (dyn_innov_t >= tau_stat)))
                ):
                    g_stat = 0
                else:
                    g_stat = 1
            else:
                if (
                    hot_start_bypass
                    or (r_base_seq[t] >= r_guard)
                    or (coh_seq[t] >= coh_guard)
                    or (dyn_innov_t >= tau_stat)
                    or (dr_loc > delta_r_stat)
                ):
                    g_stat = 0
                else:
                    g_stat = 1
        gate_trace[t] = g_stat

        # Causal 12-step EMA of r_base for isolated-spike self-damping
        if t > 0:
            ema12_r = (11.0 / 13.0) * ema12_r + (2.0 / 13.0) * r_base_seq[t]

        # 4. Update Fast States STRICTLY ONLY WHEN g_stat == 1!
        #    When g_stat == 0 (S1-S3 OR accelerating physics), ALL fast weights & baselines are 0.0 delta!
        if g_stat == 1:
            n_s0_updates += 1

            # --- Round-2 Quiescent Prefix Baseline (ONLY t < prefix_steps, frozen forever after!) ---
            if use_v5c_calib and t > 0 and t < prefix_steps:
                old_br = b_r_pre
                n_pre_cnt += 1
                inv_n = 1.0 / float(n_pre_cnt)
                b_r_pre = b_r_pre + (r_base_seq[t] - b_r_pre) * inv_n
                bp_pre_sq = (b_r_pre - old_br) * (b_r_pre - old_br)
                for p in range(5):
                    obp = b_p_pre[p]
                    b_p_pre[p] = obp + (p_slow_seq[t, p] - obp) * inv_n
                    bp_pre_sq += (b_p_pre[p] - obp) * (b_p_pre[p] - obp)
                for g in range(4):
                    obt = b_t_pre[g]
                    b_t_pre[g] = obt + (thm_seq[t, g] - obt) * inv_n
                    bp_pre_sq += (b_t_pre[g] - obt) * (b_t_pre[g] - obt)
                b_p_delta_norm[t] = math.sqrt(bp_pre_sq)
                for p in range(5):
                    b_path[p] = b_p_pre[p]
                    b_pos = b_path[p] - b_ref_p_prior[p]
                    if b_pos < 0.0:
                        b_pos = 0.0
                    elif b_pos > beta_max:
                        b_pos = beta_max
                    beta_fast[p] = b_pos

            # --- Mechanism A1: Feature-Level One-Sided Quiescent Floor Calibration ---
            if use_feat_calib and (not use_v5c_calib):
                bf_sq = 0.0
                for j in range(F_dim):
                    if mono_pos_mask[j] == 0:
                        continue
                    xj = X_seq[t, j]
                    if not math.isfinite(xj):
                        continue
                    xj_prev = X_seq[t - horizon_H, j] if t >= horizon_H else X_seq[0, j]
                    dxj = abs(xj - xj_prev)
                    old_bf = b_feat[j]
                    if b_feat_init[j] == 0:
                        # Initialize strictly within safe cap on first stationary step
                        if xj < feat_val_cap:
                            b_feat[j] = max(0.0, xj)
                            b_feat_init[j] = 1
                            db = b_feat[j] - old_bf
                            bf_sq += db * db
                    elif t < prefix_steps:
                        # Faster stationary prefix floor tracking (still frozen when xj spikes!)
                        if dxj <= feat_delta_gate and xj < feat_val_cap and xj <= old_bf + feat_above_base:
                            eta_p = 0.12
                            nv = (1.0 - eta_p) * old_bf + eta_p * (max(0.0, xj))
                            b_feat[j] = nv
                            db = nv - old_bf
                            bf_sq += db * db
                    else:
                        if dxj <= feat_delta_gate and xj < feat_val_cap and xj <= old_bf + feat_above_base:
                            nv = (1.0 - eta_feat) * old_bf + eta_feat * (max(0.0, xj))
                            b_feat[j] = nv
                            db = nv - old_bf
                            bf_sq += db * db
                b_f_delta_norm[t] = math.sqrt(bf_sq)

            # --- Mechanism A2: Per-Pathway One-Sided Offset & Volatility FiLM ---
            if not use_v5c_calib:
                bp_sq = 0.0
                for p in range(5):
                    pk = p_slow_seq[t, p]
                    pk_prev = p_slow_seq[t - horizon_H, p] if t >= horizon_H else p_slow_seq[0, p]
                    dpk = abs(pk - pk_prev)
                    old_bp = b_path[p]
                    old_sp = s_path[p]
                    if b_path_init[p] == 0:
                        b_path[p] = pk
                        b_path_init[p] = 1
                        dbp = b_path[p] - old_bp
                        bp_sq += dbp * dbp
                    elif dpk <= path_delta_gate and pk <= old_bp + path_above_base:
                        eta_use = 0.12 if t < prefix_steps else eta_path
                        new_bp = (1.0 - eta_use) * old_bp + eta_use * pk
                        b_path[p] = new_bp
                        disp_inst = 1.4826 * abs(pk - new_bp)
                        disp_inst = max(disp_inst, path_disp_floor)
                        new_sp = (1.0 - eta_use) * old_sp + eta_use * disp_inst
                        new_sp = max(new_sp, path_disp_floor)
                        s_path[p] = new_sp
                        dbp = new_bp - old_bp
                        dsp = new_sp - old_sp
                        bp_sq += dbp * dbp + dsp * dsp

                    # Compute risk-directed FiLM gamma_p in [gamma_min, 1.0] & one-sided beta_p >= 0
                    vol_exc = (s_path[p] / path_disp_floor) - 1.0
                    vol_exc = max(vol_exc, 0.0)
                    g_val = 1.0 / (1.0 + lambda_vol[p] * vol_exc)
                    if g_val < gamma_min:
                        g_val = gamma_min
                    elif g_val > gamma_max:
                        g_val = gamma_max
                    gamma_fast[p] = g_val

                    b_pos = b_path[p] - b_ref_p_prior[p]
                    if b_pos < 0.0:
                        b_pos = 0.0
                    elif b_pos > beta_max:
                        b_pos = beta_max
                    beta_fast[p] = b_pos
                b_p_delta_norm[t] = math.sqrt(bp_sq)

            # --- Mechanism B: Joseph-SPD Forward-Dynamics TTT Updates (on delayed arrival!) ---
            if has_arrival:
                # (i) Update W_y in R^{6 x d_phi}
                _joseph_spd_step(P_y, q_phi[slot], q_proc, obs_r, rls_init_p, 10.0, Py_x, ky)
                wy_d_sq = 0.0
                wy_fro_sq = 0.0
                for i in range(d_y):
                    ei = e_y[i]
                    for j in range(d_phi):
                        dw = step_scale * ei * ky[j]
                        nw = (1.0 - decay_to_prior) * (W_y[i, j] + dw) + decay_to_prior * W_y_prior[i, j]
                        W_y[i, j] = nw
                        wy_d_sq += dw * dw
                        dp = nw - W_y_prior[i, j]
                        wy_fro_sq += dp * dp
                if wy_fro_sq > max_fro_norm * max_fro_norm:
                    sc_y = max_fro_norm / math.sqrt(wy_fro_sq)
                    for i in range(d_y):
                        for j in range(d_phi):
                            W_y[i, j] = W_y_prior[i, j] + sc_y * (W_y[i, j] - W_y_prior[i, j])
                w_y_delta_norm[t] = math.sqrt(wy_d_sq)

                # (ii) Update W_u in R^{r x (r+1)}
                _joseph_spd_step(P_u, q_u1[slot], q_proc, obs_r, rls_init_p, 10.0, Pu_x, ku)
                wu_d_sq = 0.0
                wu_fro_sq = 0.0
                for i in range(r):
                    eui = e_u[i]
                    for j in range(d_u1):
                        dwu = step_scale * eui * ku[j]
                        nwu = (1.0 - decay_to_prior) * (W_u[i, j] + dwu) + decay_to_prior * W_u_prior[i, j]
                        W_u[i, j] = nwu
                        wu_d_sq += dwu * dwu
                        dpu = nwu - W_u_prior[i, j]
                        wu_fro_sq += dpu * dpu
                if wu_fro_sq > max_fro_norm * max_fro_norm:
                    sc_u = max_fro_norm / math.sqrt(wu_fro_sq)
                    for i in range(r):
                        for j in range(d_u1):
                            W_u[i, j] = W_u_prior[i, j] + sc_u * (W_u[i, j] - W_u_prior[i, j])
                w_u_delta_norm[t] = math.sqrt(wu_d_sq)

                # (iii) Update causal quiescent innovation scale EMA sigma_y
                for j in range(d_y):
                    ns = 0.94 * sigma_y[j] + 0.06 * abs(e_y[j])
                    if ns < sigma_floor:
                        ns = sigma_floor
                    elif ns > 6.0:
                        ns = 6.0
                    sigma_y[j] = ns

        # 5. Apply Mechanism A & Mechanism B outputs causally at step t
        if use_fast_intra and rho > 0.0:
            if use_v5c_calib:
                # (i) Multi-pathway (2nd+3rd of 5) & Multi-theorem (2nd+3rd of 4) consensus rise above THIS shot's prefix
                for p in range(5):
                    v_dp = p_slow_seq[t, p] - b_p_pre[p]
                    dp_tmp[p] = max(0.0, v_dp)
                # Insertion sort 5 elements in-place (Numba-friendly, zero allocation!)
                for ii in range(1, 5):
                    kv = dp_tmp[ii]
                    jj = ii - 1
                    while jj >= 0 and dp_tmp[jj] > kv:
                        dp_tmp[jj + 1] = dp_tmp[jj]
                        jj -= 1
                    dp_tmp[jj + 1] = kv
                p_cons_raw = 0.5 * (dp_tmp[2] + dp_tmp[3])
                p_cons = max(0.0, p_cons_raw - 0.15)

                for g in range(4):
                    v_dt = thm_seq[t, g] - b_t_pre[g]
                    dt_tmp[g] = max(0.0, v_dt)
                for ii in range(1, 4):
                    kv = dt_tmp[ii]
                    jj = ii - 1
                    while jj >= 0 and dt_tmp[jj] > kv:
                        dt_tmp[jj + 1] = dt_tmp[jj]
                        jj -= 1
                    dt_tmp[jj + 1] = kv
                t_cons = max(0.0, 0.5 * (dt_tmp[1] + dt_tmp[2]) - 0.12)

                # (ii) Mechanism A: One-sided quiescent prefix offset removal + isolated-spike self-damping
                b_exc = b_r_pre - prefix_ref_r
                if b_exc < 0.0:
                    b_exc = 0.0
                elif b_exc > 4.5:
                    b_exc = 4.5
                delta_cal = -prefix_alpha_r * b_exc

                sh12 = r_base_seq[t] - ema12_r
                spike_exc = sh12 - spike_deadzone
                if spike_exc > 0.0:
                    spike_damp = -spike_damp_w * spike_exc / (1.0 + 0.8 * p_cons_raw)
                else:
                    spike_damp = 0.0
                delta_path_calib[t] = rho * (delta_cal + spike_damp)

                # (iii) Mechanism B: Strictly non-negative multi-pathway/theorem consensus + consensus-gated TTT surprise
                cons_gate = min(p_cons / 0.5, 1.0)
                delta_ttt_surprise[t] = rho * (
                    pcons_w * p_cons
                    + tcons_w * t_cons
                    + ttt_surprise_scale * cons_gate * w_ttt * s_tilde_t
                )
            else:
                if use_feat_calib:
                    for j in range(F_dim):
                        if mono_pos_mask[j] == 0:
                            continue
                        bf = b_feat[j]
                        if bf > 0.0:
                            bf = min(bf, feat_base_cap)
                            X_cal[t, j] = X_seq[t, j] - rho * alpha_x[j] * bf

                acc_cal = 0.0
                for p in range(5):
                    pk = p_slow_seq[t, p]
                    p_adj = gamma_fast[p] * (pk - alpha_p[p] * beta_fast[p])
                    acc_cal += w_calib[p] * (p_adj - pk)
                delta_path_calib[t] = rho * acc_cal

        for p in range(5):
            gamma_trace[t, p] = gamma_fast[p]
            beta_trace[t, p] = beta_fast[p]

        # 6. Compute fast-adapted latent residual delta_u(t) and push forecasts for t + H into FIFO
        for i in range(r):
            du_i = 0.0
            for j in range(d_u1):
                du_i += W_u[i, j] * u1_cur[j]
            if du_i > 3.0:
                du_i = 3.0
            elif du_i < -3.0:
                du_i = -3.0
            delta_u_out[t, i] = rho * du_i if use_fast_intra else 0.0
            q_u_hat[slot, i] = u_base_fcast[t, i] + du_i

        for i in range(d_y):
            dy_i = 0.0
            for j in range(d_phi):
                dy_i += W_y[i, j] * phi_cur[j]
            if dy_i > 6.0:
                dy_i = 6.0
            elif dy_i < -6.0:
                dy_i = -6.0
            q_y_hat[slot, i] = y_base_fcast[t, i] + dy_i

        for j in range(d_phi):
            q_phi[slot, j] = phi_cur[j]
        for j in range(d_u1):
            q_u1[slot, j] = u1_cur[j]
        q_count += 1

    return (
        X_cal,
        delta_path_calib,
        delta_ttt_surprise,
        surprise_tilde,
        delta_u_out,
        ramp_out,
        gamma_trace,
        beta_trace,
        gate_trace,
        w_y_delta_norm,
        w_u_delta_norm,
        b_f_delta_norm,
        b_p_delta_norm,
        W_y,
        W_u,
        sigma_y,
        b_path,
        P_y,
        P_u,
        n_s0_updates,
        hot_start_bypass,
    )


class HighGainIntraShotEngine(nn.Module):
    """L2: Meta-Learned High-Gain Intra-Shot Engine (Mechanism A + Mechanism B).

    - Frozen after source pretraining (included in `frozen_backbone_fingerprint()`).
    - Holds compact forward-dynamics transition priors `f_0(phi)` and `g_0(u)` plus meta-learned
      per-feature/per-pathway calibration parameters (`alpha_x, alpha_p, lambda_vol, w_calib, w_ttt, d0`).
    - Provides BOTH:
        1. `apply_online_shot(...)`: ultra-fast `@njit` causal execution (`< 0.5 ms / 300 steps`),
        2. `meta_episode_forward(...)`: differentiable PyTorch mirror for episodic source meta-training!
    """

    def __init__(self, cfg: PhysTTv5Config) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.fast_rank = int(cfg.fast_rank)
        self.d_phi = L2_Y_DIM + self.fast_rank + 1  # 15

        # Compact latent projection + H=20ms forward-dynamics priors (f_0, g_0)
        self.in_norm = RMSNorm(self.d_model)
        self.u_down = nn.Linear(self.d_model, self.fast_rank, bias=False)
        self.u_up = nn.Linear(self.fast_rank, self.d_model, bias=False)
        self.u_fcast_net = nn.Sequential(
            nn.Linear(self.fast_rank, 4 * self.fast_rank),
            nn.SiLU(),
            nn.Linear(4 * self.fast_rank, self.fast_rank),
        )
        self.y_fcast_net = nn.Sequential(
            nn.Linear(self.d_phi, 32),
            nn.SiLU(),
            nn.Linear(32, L2_Y_DIM),
        )

        # Meta-learned Mechanism A & B calibration parameters (trained end-to-end on source tokamak!)
        mono_pos = torch.tensor([1 if m == 1 else 0 for m in MONOTONE_CONSTRAINTS_V5], dtype=torch.int8)
        self.register_buffer("mono_pos_mask", mono_pos)

        # alpha_x in [0, 0.80] (init ~0.55 on MONOTONE=+1 channels)
        ax_logit = math.log(0.55 / (0.80 - 0.55))
        self.alpha_x_raw = nn.Parameter(torch.full((N_FEATURES_V5,), ax_logit))
        # alpha_p in [0, 0.85] (init ~0.58 per pathway)
        ap_logit = math.log(0.58 / (0.85 - 0.58))
        self.alpha_p_raw = nn.Parameter(torch.full((N_PATHWAYS,), ap_logit))
        # lambda_vol > 0 (init ~0.50)
        lv_init = math.log(math.expm1(0.50))
        self.lambda_vol_raw = nn.Parameter(torch.full((N_PATHWAYS,), lv_init))
        # w_calib > 0 (init ~0.38 per pathway, direct scale on p_monotone_skip — NOT divided by 5!)
        wc_init = math.log(math.expm1(0.38))
        self.w_calib_raw = nn.Parameter(torch.full((N_PATHWAYS,), wc_init))
        # w_ttt > 0 & high-deadzone d0 in [0.80, 2.80] (fires strictly on real dynamic precursor surges!)
        wttt_init = math.log(math.expm1(max(float(cfg.fast_surprise_logit_weight_init), 0.02)))
        self.w_ttt_raw = nn.Parameter(torch.tensor(wttt_init, dtype=torch.float32))
        d0_frac = float(np.clip((cfg.surprise_deadzone_init - 0.80) / 2.00, 0.05, 0.95))
        self.surprise_d0_raw = nn.Parameter(torch.tensor(math.log(d0_frac / (1.0 - d0_frac)), dtype=torch.float32))
        self._cached_calib_np: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray] | None
        ) = None

    def invalidate_calib_cache(self) -> None:
        self._cached_calib_np = None

    def _get_calib_params_np(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]:
        if (not self.training) and (self._cached_calib_np is not None):
            return self._cached_calib_np
        cp = self.get_calib_params()
        packed = torch.cat(
            [
                cp["alpha_x"].reshape(-1),
                cp["alpha_p"].reshape(-1),
                cp["lambda_vol"].reshape(-1),
                cp["w_calib"].reshape(-1),
                cp["w_ttt"].reshape(1),
                cp["surprise_d0"].reshape(1),
            ],
            dim=0,
        ).detach().cpu().numpy().astype(np.float64)
        nf = N_FEATURES_V5
        ax_np = packed[:nf]
        ap_np = packed[nf : nf + N_PATHWAYS]
        lv_np = packed[nf + N_PATHWAYS : nf + 2 * N_PATHWAYS]
        wc_np = packed[nf + 2 * N_PATHWAYS : nf + 3 * N_PATHWAYS]
        wttt_f = float(packed[nf + 3 * N_PATHWAYS])
        d0_f = float(packed[nf + 3 * N_PATHWAYS + 1])
        mono_pos_np = self.mono_pos_mask.detach().cpu().numpy().astype(np.int8)
        res = (ax_np, ap_np, lv_np, wc_np, wttt_f, d0_f, mono_pos_np)
        if not self.training:
            self._cached_calib_np = res
        return res

    def get_calib_params(self) -> dict[str, torch.Tensor]:
        alpha_x = 0.80 * torch.sigmoid(self.alpha_x_raw) * self.mono_pos_mask.to(self.alpha_x_raw.dtype)
        alpha_p = 0.85 * torch.sigmoid(self.alpha_p_raw)
        lambda_vol = F.softplus(self.lambda_vol_raw).clamp(0.05, 2.0)
        w_calib = F.softplus(self.w_calib_raw).clamp(0.05, 0.75)
        w_ttt = F.softplus(self.w_ttt_raw).clamp(0.02, 0.65)
        surprise_d0 = 0.80 + 2.00 * torch.sigmoid(self.surprise_d0_raw)
        return {
            "alpha_x": alpha_x,
            "alpha_p": alpha_p,
            "lambda_vol": lambda_vol,
            "w_calib": w_calib,
            "w_ttt": w_ttt,
            "surprise_d0": surprise_d0,
        }

    def extract_latent_and_forecasts(
        self,
        h1: torch.Tensor,         # (B, L, 6, d)
        p_logits: torch.Tensor,   # (B, L, 5)
        r_logit: torch.Tensor,    # (B, L)
        *,
        return_recon: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        z_pool = self.in_norm(h1[:, :, :N_PATHWAYS, :].mean(dim=2))  # (B, L, d)
        u = torch.tanh(self.u_down(z_pool)) * 2.0  # (B, L, r)
        u_hat = u + self.u_fcast_net(u)

        y = torch.cat([p_logits, r_logit.unsqueeze(-1)], dim=-1)  # (B, L, 6)
        ones = torch.ones((y.shape[0], y.shape[1], 1), dtype=y.dtype, device=y.device)
        phi = torch.cat([y, u, ones], dim=-1)  # (B, L, 15)
        y_hat = y + self.y_fcast_net(phi)

        if return_recon:
            return u, u_hat, y, y_hat, z_pool, self.u_up(u)
        return u, u_hat, y, y_hat

    def apply_online_shot(
        self,
        X_np: np.ndarray,           # (G, 65) float32/float64
        h1: torch.Tensor,           # (1, G, 6, d)
        r_base_seq: np.ndarray,     # (G,) float64
        p_slow_seq: np.ndarray,     # (G, 5) float64
        thm_seq: np.ndarray,        # (G, 4) float64
        coh_seq: np.ndarray,        # (G,) float64
        cfg: PhysTTv5Config,
        warm_prior: Mapping[str, Any],
        *,
        state_gate: np.ndarray | None = None,
        p_slow_t: torch.Tensor | None = None,
        r_base_t: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        bsz, seq_len, _, _ = h1.shape
        if bsz != 1:
            raise ValueError(f"apply_online_shot expects batch size 1, got {bsz}")

        with torch.no_grad():
            dev, dt = h1.device, h1.dtype
            p_t = (
                p_slow_t.to(device=dev, dtype=dt)
                if p_slow_t is not None
                else torch.from_numpy(p_slow_seq[None, :, :].astype(np.float32)).to(device=dev, dtype=dt)
            )
            r_t = (
                r_base_t.to(device=dev, dtype=dt)
                if r_base_t is not None
                else torch.from_numpy(r_base_seq[None, :].astype(np.float32)).to(device=dev, dtype=dt)
            )
            u_t, u_fc_t, _, y_fc_t = self.extract_latent_and_forecasts(h1, p_t, r_t)
            packed_lat = torch.cat([u_t[0], u_fc_t[0], y_fc_t[0]], dim=-1).detach().cpu().numpy().astype(np.float64)
            r_dim = self.fast_rank
            u_np = np.ascontiguousarray(packed_lat[:, :r_dim])
            u_fc_np = np.ascontiguousarray(packed_lat[:, r_dim : 2 * r_dim])
            y_fc_np = np.ascontiguousarray(packed_lat[:, 2 * r_dim :])
            ax_np, ap_np, lv_np, wc_np, wttt_f, d0_f, mono_pos_np = self._get_calib_params_np()

        if state_gate is None:
            ext_gate = np.full(seq_len, -1, dtype=np.int8)
        else:
            sg = np.asarray(state_gate, dtype=np.int8)
            if len(sg) != seq_len:
                raise ValueError(f"state_gate length {len(sg)} != shot length {seq_len}")
            ext_gate = np.where(sg > 0, 1, 0).astype(np.int8)

        (
            X_cal,
            delta_path_calib,
            delta_ttt_surprise,
            surprise_tilde,
            delta_u,
            _ramp,
            gamma_tr,
            beta_tr,
            gate_tr,
            wy_d_norm,
            wu_d_norm,
            bf_d_norm,
            bp_d_norm,
            Wy_fin,
            Wu_fin,
            sy_fin,
            bp_fin,
            Py_fin,
            Pu_fin,
            n_s0_upd,
            hot_bypass,
        ) = _v5_intrashot_kernel(
            np.ascontiguousarray(X_np, dtype=np.float64),
            mono_pos_np,
            np.ascontiguousarray(r_base_seq, dtype=np.float64),
            np.ascontiguousarray(p_slow_seq, dtype=np.float64),
            np.ascontiguousarray(thm_seq, dtype=np.float64),
            np.ascontiguousarray(coh_seq, dtype=np.float64),
            u_np,
            y_fc_np,
            u_fc_np,
            ext_gate,
            bool(cfg.use_fast_intra),
            bool(cfg.fast_use_feat_calib),
            bool(getattr(cfg, "fast_v5c_enabled", True)),
            float(getattr(cfg, "fast_prefix_alpha_r", 0.55)),
            float(getattr(cfg, "fast_prefix_ref_r", -0.80)),
            float(getattr(cfg, "fast_spike_damp_w", 0.65)),
            float(getattr(cfg, "fast_spike_deadzone", 1.00)),
            float(getattr(cfg, "fast_pcons_w", 1.15)),
            float(getattr(cfg, "fast_tcons_w", 1.05)),
            float(getattr(cfg, "fast_ttt_surprise_scale", 0.08)),
            int(cfg.forecast_horizon_steps),
            int(cfg.fast_prefix_steps),
            int(cfg.fast_ramp_start),
            int(cfg.fast_ramp_steps),
            float(cfg.fast_r_guard),
            float(cfg.fast_hot_start_gate),
            float(cfg.fast_coh_guard),
            float(cfg.fast_tau_stat),
            float(cfg.fast_delta_r_stat),
            float(cfg.fast_eta_feat),
            float(cfg.fast_feat_delta_gate),
            float(cfg.fast_feat_val_cap),
            float(cfg.fast_feat_above_base),
            float(cfg.fast_feat_base_cap),
            float(cfg.fast_eta_path),
            float(cfg.fast_path_delta_gate),
            float(cfg.fast_path_above_base),
            float(cfg.fast_path_disp_floor),
            float(cfg.fast_gamma_min),
            float(cfg.fast_gamma_max),
            float(cfg.fast_beta_max),
            float(cfg.fast_rls_lambda),
            float(cfg.fast_rls_init_p),
            float(cfg.fast_rls_obs_noise),
            float(cfg.fast_step_scale),
            float(cfg.fast_decay_to_prior),
            float(cfg.fast_max_fro_norm),
            float(cfg.surprise_sigma_floor),
            float(cfg.surprise_ema_alpha),
            ax_np,
            ap_np,
            lv_np,
            wc_np,
            wttt_f,
            d0_f,
            np.asarray(warm_prior["W_y_prior"], dtype=np.float64),
            np.asarray(warm_prior["W_u_prior"], dtype=np.float64),
            np.asarray(warm_prior["sigma_y_prior"], dtype=np.float64),
            np.asarray(warm_prior["b_ref_p_prior"], dtype=np.float64),
        )

        # Build fast-adapted latent residual for Block-2 TTT channel
        use_v5c = bool(getattr(cfg, "fast_v5c_enabled", True))
        b_scale = float(getattr(cfg, "fast_ttt_bridge_v5c", 0.0)) if use_v5c else float(cfg.fast_bridge_scale)
        if cfg.use_fast_intra and b_scale > 0.0:
            du_t = torch.from_numpy(delta_u.astype(np.float32)).to(device=h1.device, dtype=h1.dtype)
            res_lat = b_scale * self.u_up(du_t)  # (G, d)
        else:
            res_lat = None

        w_fast_combined = np.hypot(wy_d_norm, wu_d_norm)
        min_eig_py = float(np.linalg.eigvalsh(Py_fin).min()) if Py_fin.size > 0 else 1.0
        min_eig_pu = float(np.linalg.eigvalsh(Pu_fin).min()) if Pu_fin.size > 0 else 1.0

        quiet_snap = (
            {
                "W_y_final": Wy_fin.copy(),
                "W_u_final": Wu_fin.copy(),
                "sigma_y_final": sy_fin.copy(),
                "b_p_final": bp_fin.copy(),
                "P_y_final": Py_fin.copy(),
                "P_u_final": Pu_fin.copy(),
                "n_s0_updates": int(n_s0_upd),
            }
            if (cfg.use_fast_intra and not hot_bypass and n_s0_upd > 0)
            else None
        )

        fast_trace: dict[str, Any] = {
            "started_neutral": True,
            "reset_at_end": True,
            "use_fast_intra": bool(cfg.use_fast_intra),
            "forecast_horizon_steps": int(cfg.forecast_horizon_steps),
            "gate_trace": gate_tr,
            "gamma_trace": gamma_tr.astype(np.float32),
            "beta_trace": beta_tr.astype(np.float32),
            "w_fast_delta_norm": w_fast_combined.astype(np.float32),
            "w_y_delta_norm": wy_d_norm.astype(np.float32),
            "w_u_delta_norm": wu_d_norm.astype(np.float32),
            "b_fast_delta_norm": bf_d_norm.astype(np.float32),
            "b_f_delta_norm": bf_d_norm.astype(np.float32),
            "b_p_delta_norm": bp_d_norm.astype(np.float32),
            "ttt_delta_norm": w_fast_combined.astype(np.float32),
            "gamma_delta_norm": bp_d_norm.astype(np.float32),
            "beta_delta_norm": bp_d_norm.astype(np.float32),
            "surprise_trace": surprise_tilde.astype(np.float32),
            "delta_path_calib": delta_path_calib.astype(np.float32),
            "delta_ttt_surprise": delta_ttt_surprise.astype(np.float32),
            "min_eig_P_y": min_eig_py,
            "min_eig_P_u": min_eig_pu,
            "hot_start_bypass": bool(hot_bypass),
            "n_s0_updates": int(n_s0_upd),
            "shot_final_quiet_state": quiet_snap,
        }

        return {
            "X_cal": X_cal.astype(np.float32, copy=False),
            "delta_path_calib": delta_path_calib,
            "delta_ttt_surprise": delta_ttt_surprise,
            "surprise_tilde": surprise_tilde,
            "res_lat": res_lat,
            "fast_trace": fast_trace,
        }


# ---------------------------------------------------------------------------
# L3 Inter-Shot Empirical-Bayes Warm Prior for L2 (per dimensionless Ip-band)
# ---------------------------------------------------------------------------


class PhysTTv5WarmPrior:
    """Per-`Ip`-band Empirical-Bayes shot-start warm prior for L2 (strictly calm S0 safe shots!)."""

    def __init__(self, fast_rank: int, cfg: PhysTTv5Config) -> None:
        self.fast_rank = int(fast_rank)
        self.d_y = L2_Y_DIM
        self.d_phi = L2_Y_DIM + self.fast_rank + 1
        self.d_u1 = self.fast_rank + 1
        self.cfg = cfg

        self.src_W_y = np.zeros((self.d_y, self.d_phi), dtype=np.float64)
        self.src_W_u = np.zeros((self.fast_rank, self.d_u1), dtype=np.float64)
        self.src_sigma_y = np.full(self.d_y, max(0.55, float(cfg.surprise_sigma_floor)), dtype=np.float64)
        self.src_b_ref_p = np.zeros(N_PATHWAYS, dtype=np.float64)

        self._band_state: dict[str, dict[str, Any]] = {}

    def set_source_reference(
        self,
        b_ref_p: np.ndarray,
        sigma_y: np.ndarray | None = None,
    ) -> None:
        self.src_b_ref_p = np.maximum(np.asarray(b_ref_p, dtype=np.float64).reshape(N_PATHWAYS), 0.0).copy()
        if sigma_y is not None:
            self.src_sigma_y = np.maximum(
                np.asarray(sigma_y, dtype=np.float64).reshape(self.d_y),
                float(self.cfg.surprise_sigma_floor),
            )

    def reset_target_bands(self) -> None:
        self._band_state.clear()

    def get_prior(self, ip_band: str, *, use_warm_prior: bool = True) -> dict[str, Any]:
        if (not use_warm_prior) or (ip_band not in self._band_state):
            return {
                "W_y_prior": self.src_W_y.copy(),
                "W_u_prior": self.src_W_u.copy(),
                "sigma_y_prior": self.src_sigma_y.copy(),
                "b_ref_p_prior": self.src_b_ref_p.copy(),
            }
        st = self._band_state[ip_band]
        n = int(st["n"])
        w = float(n) / float(n + max(1.0, float(self.cfg.rsi_prior_shrink_k)))
        return {
            "W_y_prior": (1.0 - w) * self.src_W_y + w * st["W_y"],
            "W_u_prior": (1.0 - w) * self.src_W_u + w * st["W_u"],
            "sigma_y_prior": np.maximum(
                (1.0 - w) * self.src_sigma_y + w * st["sigma_y"],
                float(self.cfg.surprise_sigma_floor),
            ),
            # Keep quiescent pathway floor reference anchored at source zero-risk reference
            # so Mechanism A2 static-offset suppression NEVER erodes over target safe shots!
            "b_ref_p_prior": self.src_b_ref_p.copy(),
        }

    def update_from_safe_shot(self, ip_band: str, snap: Mapping[str, Any] | None) -> None:
        if snap is None:
            return
        if int(snap.get("n_s0_updates", 0)) < int(self.cfg.rsi_prior_min_s0_steps):
            return
        Wy = np.asarray(snap["W_y_final"], dtype=np.float64)
        Wu = np.asarray(snap["W_u_final"], dtype=np.float64)
        sy = np.asarray(snap["sigma_y_final"], dtype=np.float64)
        bp = np.asarray(snap["b_p_final"], dtype=np.float64)
        if not (np.all(np.isfinite(Wy)) and np.all(np.isfinite(Wu)) and np.all(np.isfinite(sy)) and np.all(np.isfinite(bp))):
            return

        eta = float(self.cfg.rsi_prior_ema)
        if ip_band not in self._band_state:
            self._band_state[ip_band] = {
                "n": 1,
                "W_y": Wy.copy(),
                "W_u": Wu.copy(),
                "sigma_y": sy.copy(),
                "b_ref_p": bp.copy(),
            }
        else:
            st = self._band_state[ip_band]
            st["n"] = int(st["n"]) + 1
            st["W_y"] = (1.0 - eta) * st["W_y"] + eta * Wy
            st["W_u"] = (1.0 - eta) * st["W_u"] + eta * Wu
            st["sigma_y"] = (1.0 - eta) * st["sigma_y"] + eta * sy
            st["b_ref_p"] = (1.0 - eta) * st["b_ref_p"] + eta * bp

    def state_dict(self) -> dict[str, Any]:
        return {
            "fast_rank": self.fast_rank,
            "src_W_y": self.src_W_y.copy(),
            "src_W_u": self.src_W_u.copy(),
            "src_sigma_y": self.src_sigma_y.copy(),
            "src_b_ref_p": self.src_b_ref_p.copy(),
            "band_state": copy.deepcopy(self._band_state),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.src_W_y = np.asarray(state["src_W_y"], dtype=np.float64).copy()
        self.src_W_u = np.asarray(state["src_W_u"], dtype=np.float64).copy()
        self.src_sigma_y = np.asarray(state["src_sigma_y"], dtype=np.float64).copy()
        self.src_b_ref_p = np.asarray(state["src_b_ref_p"], dtype=np.float64).copy()
        self._band_state = copy.deepcopy(dict(state.get("band_state", {})))


# ---------------------------------------------------------------------------
# L4: Glass-Box Additive Multi-Horizon Head (`PhysV5AdditiveHead`)
# ---------------------------------------------------------------------------


class PhysV5AdditiveHead(nn.Module):
    """L4: Multi-horizon head cleanly separating frozen `Head_0` from zero-init `SlowHead`.

    Returns BOTH `base_total_logit` (pure `Head_0` evaluated on `h2`) AND `total_logit`
    (`Head_0 + SlowHead`) in ONE single pass so `inter_slow_lora` and `inter_head` decompose
    cleanly without extra Block-2 passes!
    """

    def __init__(self, cfg: PhysTTv5Config) -> None:
        super().__init__()
        d_model = int(cfg.d_model)
        self.d_model = d_model
        self.neural_logit_cap = float(max(0.5, cfg.neural_logit_cap))
        self.temp_ctx_logit_cap = float(max(0.25, cfg.temp_ctx_logit_cap))
        hw = torch.tensor((cfg.head_fls_weight, cfg.head_imm_weight, cfg.head_pre_weight), dtype=torch.float32)
        hw = hw / hw.sum().clamp_min(1e-6)
        self.register_buffer("horizon_weights", hw)

        self.final_norm = RMSNorm(d_model)

        # --- Frozen Source Base Head (`Head_0`) ---
        self.base_temp_ctx_head = nn.Linear(N_TEMP_CTX_DIM, 3)
        with torch.no_grad():
            self.base_temp_ctx_head.weight.mul_(0.15)
            self.base_temp_ctx_head.bias.zero_()
        self.base_path_w = nn.Parameter(torch.randn(N_PATHWAYS, 3, d_model) * (0.15 / math.sqrt(d_model)))
        self.base_path_b = nn.Parameter(torch.zeros(N_PATHWAYS, 3))
        self.base_global_head = nn.Linear(3 * d_model, 3)
        with torch.no_grad():
            self.base_global_head.weight.mul_(0.20)
            self.base_global_head.bias.zero_()
        self.base_origin_shift = nn.Parameter(torch.zeros(1))

        # --- Inter-Shot Slow Head (`head.slow_*`, exact 0.0 at Shot #1!) ---
        self.slow_mono_delta = nn.Parameter(torch.zeros(N_FEATURES_V5, int(cfg.n_spline_bins)))
        self.slow_path_w_delta = nn.Parameter(torch.zeros(N_PATHWAYS, 3, d_model))
        self.slow_path_b_delta = nn.Parameter(torch.zeros(N_PATHWAYS, 3))
        self.slow_global_w_delta = nn.Parameter(torch.zeros(3, 3 * d_model + N_TEMP_CTX_DIM))
        self.slow_global_b_delta = nn.Parameter(torch.zeros(3))
        self.slow_logit_bias = nn.Parameter(torch.zeros(1))

        # Bounded Monotone-Guided Slow Residual MLP over `[x_asinh(65), upper_spline(65*4), TempCtx(24)]`
        self.n_tail_bins = min(4, int(cfg.n_spline_bins))
        r_in_dim = N_FEATURES_V5 + N_FEATURES_V5 * self.n_tail_bins + N_TEMP_CTX_DIM
        r_hid = int(cfg.slow_res_hidden)
        self.slow_res_fc1 = nn.Linear(r_in_dim, r_hid)
        self.slow_res_norm = RMSNorm(r_hid)
        self.slow_res_drop = nn.Dropout(cfg.dropout)
        self.slow_res_fc2 = nn.Linear(r_hid, 3)
        self.reset_slow_head()

    def reset_slow_head(self) -> None:
        nn.init.zeros_(self.slow_mono_delta)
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
        h2: torch.Tensor,                      # (B, L, 6, d)
        basis_dict: Mapping[str, torch.Tensor],
        temp_ctx: torch.Tensor,                # (B, L, 24)
        *,
        use_slow_head: bool = False,
        pos_res_cap: float = 4.5,
        neg_res_cap: float = 6.0,
    ) -> dict[str, torch.Tensor]:
        hn = self.final_norm(h2)
        h_phys = hn[:, :, :N_PATHWAYS, :]      # (B, L, 5, d)
        h_thm = hn[:, :, N_PATHWAYS, :]        # (B, L, d)
        tc = temp_ctx.to(dtype=hn.dtype).clamp(-10.0, 10.0)
        cap = self.neural_logit_cap
        hw = self.horizon_weights.to(dtype=hn.dtype)

        # 1. Pure Base Head (`Head_0`) on `h2`
        p_skip_0 = basis_dict["p_prior_0"]
        g_skip_0 = basis_dict["g_prior_0"]
        tc_cap = self.temp_ctx_logit_cap
        tc_3h = tc_cap * torch.tanh(self.base_temp_ctx_head(tc) / tc_cap)
        prior_0_3h = g_skip_0[:, :, None] + tc_3h + self.base_origin_shift

        p_raw_0 = torch.einsum("blpd,pkd->blpk", h_phys, self.base_path_w) + self.base_path_b[None, None, :, :]
        h_pool = torch.cat([h_phys.mean(dim=2), h_phys.amax(dim=2), h_thm], dim=-1)
        g_raw_0 = self.base_global_head(h_pool)

        p_neu_0 = cap * torch.tanh(p_raw_0 / cap)
        g_neu_0 = cap * torch.tanh(g_raw_0 / cap)
        base_logits_3h = prior_0_3h + 0.5 * p_neu_0.mean(dim=2) + 0.5 * g_neu_0
        base_total_logit = (base_logits_3h * hw[None, None, :]).sum(dim=-1)

        if not use_slow_head:
            p_logits = (p_neu_0 * hw[None, None, None, :]).sum(dim=-1) + p_skip_0
            g_logit = (g_neu_0 * hw[None, None, :]).sum(dim=-1)
            return {
                "total_logit": base_total_logit,
                "base_total_logit": base_total_logit,
                "logits_3h": base_logits_3h,
                "prior_logits_3h": prior_0_3h,
                "p_logits": p_logits,
                "p_logits_3h": p_neu_0 + p_skip_0[:, :, :, None],
                "g_logit": g_logit,
                "monotone_skip": g_skip_0,
                "p_monotone_skip": p_skip_0,
                "thm_contrib": basis_dict["thm_prior_0"],
            }

        # 2. Active Slow Head (`Head_0 + SlowHead`)
        p_skip_s = basis_dict["p_prior_active"]
        g_skip_s = basis_dict["g_prior_active"]
        prior_s_3h = g_skip_s[:, :, None] + tc_3h + self.base_origin_shift

        pw = self.base_path_w + self.slow_path_w_delta
        pb = self.base_path_b + self.slow_path_b_delta
        p_raw_s = torch.einsum("blpd,pkd->blpk", h_phys, pw) + pb[None, None, :, :]
        g_raw_s = g_raw_0 + F.linear(
            torch.cat([h_pool, tc], dim=-1), self.slow_global_w_delta, self.slow_global_b_delta
        )

        p_neu_s = cap * torch.tanh(p_raw_s / cap)
        g_neu_s = cap * torch.tanh(g_raw_s / cap)
        logits_3h = prior_s_3h + 0.5 * p_neu_s.mean(dim=2) + 0.5 * g_neu_s

        bsz, seq_len, n_f, _ = basis_dict["ple_centered"].shape
        ple_tail = basis_dict["ple_centered"][:, :, :, -self.n_tail_bins :].reshape(
            bsz, seq_len, n_f * self.n_tail_bins
        )
        sr_in = torch.cat([basis_dict["x_asinh"].to(dtype=hn.dtype), ple_tail.to(dtype=hn.dtype), tc], dim=-1)
        sr_h = self.slow_res_drop(F.silu(self.slow_res_norm(self.slow_res_fc1(sr_in))))
        sr_clamped = self._asym_smooth_clamp(self.slow_res_fc2(sr_h), neg_cap=neg_res_cap, pos_cap=pos_res_cap)
        logits_3h = logits_3h + sr_clamped + self.slow_logit_bias

        total_logit = (logits_3h * hw[None, None, :]).sum(dim=-1)
        p_logits = (p_neu_s * hw[None, None, None, :]).sum(dim=-1) + p_skip_s
        g_logit = (g_neu_s * hw[None, None, :]).sum(dim=-1)
        return {
            "total_logit": total_logit,
            "base_total_logit": base_total_logit,
            "logits_3h": logits_3h,
            "prior_logits_3h": prior_s_3h,
            "p_logits": p_logits,
            "p_logits_3h": p_neu_s + p_skip_s[:, :, :, None],
            "g_logit": g_logit,
            "monotone_skip": g_skip_s,
            "p_monotone_skip": p_skip_s,
            "thm_contrib": basis_dict["thm_prior_active"],
        }


# ---------------------------------------------------------------------------
# Unified 5-Layer Network: `PhysTTv5Net`
# ---------------------------------------------------------------------------


class PhysTTv5Net(nn.Module):
    """Complete `PhysTT-v5` (`L0`–`L4`) PyTorch architecture."""

    def __init__(self, cfg: PhysTTv5Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.tokenizer = UniversalTheoremTokenizer(
            cfg.d_model,
            monotone_skip_scale=cfg.monotone_skip_scale,
            monotone_tail_scale=cfg.monotone_tail_scale,
            dropout=cfg.dropout,
        )
        self.stem = CausalMultiScaleStemV5(
            cfg.d_model,
            cfg.n_heads,
            dilations=cfg.conv_dilations,
            kernel_size=cfg.conv_kernel_size,
            dropout=cfg.dropout,
        )
        # Block 1: permanently frozen (max_lora_rank=0 -> exact cached-H1 refits!)
        self.block1 = DECAFGraphTransformerBlock(
            cfg.d_model,
            cfg.n_heads,
            n_tokens=N_TOKENS_V5,
            ffn_mult=cfg.ffn_mult,
            window_len=cfg.window_len,
            max_lora_rank=0,
            decaf_prior_init=cfg.decaf_prior_init,
            decaf_bias_cap=cfg.decaf_bias_cap,
            has_slow_gate=False,
            dropout=cfg.dropout,
        )
        # L2: High-Gain Intra-Shot Engine (meta-learned on source, frozen afterward)
        self.intra_engine = HighGainIntraShotEngine(cfg)
        # Block 2: Nested Slow LoRA (r_b2: 6 -> 20, B=0 at Shot #1)
        self.block2 = DECAFGraphTransformerBlock(
            cfg.d_model,
            cfg.n_heads,
            n_tokens=N_TOKENS_V5,
            ffn_mult=cfg.ffn_mult,
            window_len=cfg.window_len,
            max_lora_rank=max(1, cfg.lora_rank),
            lora_alpha=cfg.lora_alpha,
            decaf_prior_init=cfg.decaf_prior_init,
            decaf_bias_cap=cfg.decaf_bias_cap,
            has_slow_gate=True,
            dropout=cfg.dropout,
        )
        self.head = PhysV5AdditiveHead(cfg)
        self._alibi_base_cache: dict[tuple[int, str], torch.Tensor] = {}

    # --- Strict Parameter Partitioning & SHA-256 Immutability Fingerprint ---

    def parameter_groups(self) -> dict[str, list[tuple[str, nn.Parameter]]]:
        frozen_list: list[tuple[str, nn.Parameter]] = []
        lora_list: list[tuple[str, nn.Parameter]] = []
        head_list: list[tuple[str, nn.Parameter]] = []

        for name, param in self.named_parameters():
            if name.startswith("block2.") and (".lora_A" in name or ".lora_B" in name):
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

    def audit_parameter_disjointness(self) -> dict[str, Any]:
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
        """Exact SHA-256 digest over ALL Frozen Source Backbone parameters + universal knots + DECAF prior."""
        h = hashlib.sha256()
        h.update(b"universal_knots")
        h.update(self.tokenizer.universal_knots.detach().cpu().contiguous().numpy().tobytes())
        h.update(b"decaf_prior_mat")
        h.update(self.block1.decaf_prior_mat.detach().cpu().contiguous().numpy().tobytes())
        for name, param in sorted(self.parameter_groups()["frozen_backbone"], key=lambda kv: kv[0]):
            h.update(name.encode("utf-8"))
            h.update(param.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def freeze_jtext_backbone(self) -> None:
        for _, p in self.parameter_groups()["frozen_backbone"]:
            p.requires_grad_(False)
        self.intra_engine.invalidate_calib_cache()

    def unfreeze_all_for_pretraining(self) -> None:
        self.intra_engine.invalidate_calib_cache()
        groups = self.parameter_groups()
        for _, p in groups["frozen_backbone"]:
            p.requires_grad_(True)
        for _, p in groups["slow_lora"]:
            p.requires_grad_(False)
        for _, p in groups["slow_head"]:
            p.requires_grad_(False)

    def unfreeze_l2_calib_only(self) -> list[nn.Parameter]:
        """Freeze entire L0/L1/B2/Head_0 backbone & unfreeze ONLY the 82 L2 calibration scalars."""
        self.intra_engine.invalidate_calib_cache()
        for p in self.parameters():
            p.requires_grad_(False)
        l2_calib_params: list[nn.Parameter] = [
            self.intra_engine.alpha_x_raw,
            self.intra_engine.alpha_p_raw,
            self.intra_engine.lambda_vol_raw,
            self.intra_engine.w_calib_raw,
            self.intra_engine.w_ttt_raw,
            self.intra_engine.surprise_d0_raw,
        ]
        for p in l2_calib_params:
            p.requires_grad_(True)
        return l2_calib_params

    def set_slow_trainable(
        self,
        *,
        train_lora_b2: bool,
        train_head: bool,
    ) -> list[nn.Parameter]:
        groups = self.parameter_groups()
        trainable: list[nn.Parameter] = []
        for _, p in groups["frozen_backbone"]:
            p.requires_grad_(False)
        for _, p in groups["slow_lora"]:
            p.requires_grad_(train_lora_b2)
            if train_lora_b2:
                trainable.append(p)
        for _, p in groups["slow_head"]:
            p.requires_grad_(train_head)
            if train_head:
                trainable.append(p)
        return trainable

    def reset_slow_adapters(self) -> None:
        self.block2.reset_slow_adapters()
        self.head.reset_slow_head()

    def extract_slow_state_dict(self, *, to_cpu: bool = True) -> dict[str, torch.Tensor]:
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

    def extract_full_state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

    # --- Causal Forward Stages ---

    def _get_alibi_bias(self, seq_len: int, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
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
        fault_masks: torch.Tensor | None = None,
        *,
        temp_ctx: torch.Tensor | None = None,
        use_slow_head: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        slow_d = self.head.slow_mono_delta if use_slow_head else None
        basis_dict = self.tokenizer.encode_universal_basis_and_prior(
            x, fault_masks=fault_masks, slow_mono_delta=slow_d
        )
        tc = (
            temp_ctx
            if temp_ctx is not None
            else compute_causal_temp_ctx_torch(basis_dict["s_path"], basis_dict["s_glob"])
        )
        h0 = self.tokenizer.build_tokens(basis_dict, tc)
        h_stem = self.stem(h0)
        return h_stem, basis_dict, tc

    def run_block1_chunked(
        self,
        h_stem: torch.Tensor,
        *,
        return_pathway_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        seq_len = h_stem.shape[1]
        c_size = int(self.cfg.chunk_size)
        if seq_len <= c_size:
            alibi = self._get_alibi_bias(seq_len, valid_mask=None)
            return self.block1(h_stem, alibi, active_rank=0, return_pathway_attn=return_pathway_attn)

        overlap = int(self.cfg.window_len) - 1
        step = max(1, c_size - overlap)
        h1_parts: list[torch.Tensor] = []
        a5_parts: list[torch.Tensor] = []
        a6_parts: list[torch.Tensor] = []
        pos = 0
        while pos < seq_len:
            lo = max(0, pos - overlap)
            hi = min(seq_len, pos + step)
            alibi_c = self._get_alibi_bias(hi - lo, valid_mask=None)
            h1_c, a5_c, a6_c = self.block1(
                h_stem[:, lo:hi, :, :], alibi_c, active_rank=0, return_pathway_attn=return_pathway_attn
            )
            keep_from = pos - lo
            h1_parts.append(h1_c[:, keep_from:, :, :])
            if return_pathway_attn and a5_c is not None and a6_c is not None:
                a5_parts.append(a5_c[:, keep_from:, :, :])
                a6_parts.append(a6_c[:, keep_from:, :, :])
            pos = hi
        return (
            torch.cat(h1_parts, dim=1),
            torch.cat(a5_parts, dim=1) if a5_parts else None,
            torch.cat(a6_parts, dim=1) if a6_parts else None,
        )

    def run_block2_head_chunked(
        self,
        h1: torch.Tensor,
        basis_dict: Mapping[str, torch.Tensor],
        temp_ctx: torch.Tensor,
        *,
        active_rank_b2: int = 0,
        use_slow_head: bool = False,
        pos_res_cap: float = 4.5,
        neg_res_cap: float = 6.0,
        return_pathway_attn: bool = False,
    ) -> dict[str, Any]:
        seq_len = h1.shape[1]
        c_size = int(self.cfg.chunk_size)
        if seq_len <= c_size:
            alibi = self._get_alibi_bias(seq_len, valid_mask=None)
            h2, a5, a6 = self.block2(
                h1,
                alibi,
                active_rank=active_rank_b2,
                use_slow_gate=use_slow_head,
                return_pathway_attn=return_pathway_attn,
            )
            out = self.head(
                h2,
                basis_dict,
                temp_ctx,
                use_slow_head=use_slow_head,
                pos_res_cap=pos_res_cap,
                neg_res_cap=neg_res_cap,
            )
            out["attn_5x5"] = a5
            out["attn_6x6"] = a6
            return out

        overlap = int(self.cfg.window_len) - 1
        step = max(1, c_size - overlap)
        keys_cat = (
            "total_logit",
            "base_total_logit",
            "logits_3h",
            "prior_logits_3h",
            "p_logits",
            "p_logits_3h",
            "g_logit",
            "monotone_skip",
            "p_monotone_skip",
            "thm_contrib",
        )
        acc: dict[str, list[torch.Tensor]] = {k: [] for k in keys_cat}
        a5_parts: list[torch.Tensor] = []
        a6_parts: list[torch.Tensor] = []
        pos = 0
        while pos < seq_len:
            lo = max(0, pos - overlap)
            hi = min(seq_len, pos + step)
            alibi_c = self._get_alibi_bias(hi - lo, valid_mask=None)
            h2_c, a5_c, a6_c = self.block2(
                h1[:, lo:hi, :, :],
                alibi_c,
                active_rank=active_rank_b2,
                use_slow_gate=use_slow_head,
                return_pathway_attn=return_pathway_attn,
            )
            sub_basis = {
                "ple_centered": basis_dict["ple_centered"][:, lo:hi],
                "x_asinh": basis_dict["x_asinh"][:, lo:hi],
                "p_prior_0": basis_dict["p_prior_0"][:, lo:hi],
                "g_prior_0": basis_dict["g_prior_0"][:, lo:hi],
                "p_prior_active": basis_dict["p_prior_active"][:, lo:hi],
                "g_prior_active": basis_dict["g_prior_active"][:, lo:hi],
                "thm_prior_0": basis_dict["thm_prior_0"][:, lo:hi],
                "thm_prior_active": basis_dict["thm_prior_active"][:, lo:hi],
            }
            out_c = self.head(
                h2_c,
                sub_basis,
                temp_ctx[:, lo:hi, :],
                use_slow_head=use_slow_head,
                pos_res_cap=pos_res_cap,
                neg_res_cap=neg_res_cap,
            )
            keep_from = pos - lo
            for k in keys_cat:
                acc[k].append(out_c[k][:, keep_from:])
            if return_pathway_attn and a5_c is not None and a6_c is not None:
                a5_parts.append(a5_c[:, keep_from:])
                a6_parts.append(a6_c[:, keep_from:])
            pos = hi
        merged: dict[str, Any] = {k: torch.cat(acc[k], dim=1) for k in keys_cat}
        merged["attn_5x5"] = torch.cat(a5_parts, dim=1) if a5_parts else None
        merged["attn_6x6"] = torch.cat(a6_parts, dim=1) if a6_parts else None
        return merged

    def forward(
        self,
        x: torch.Tensor,
        fault_masks: torch.Tensor | None = None,
        *,
        temp_ctx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        active_rank_b2: int = 0,
        use_slow_head: bool = False,
        pos_res_cap: float = 4.5,
        neg_res_cap: float = 6.0,
        return_forecast: bool = False,
        return_pathway_attn: bool = False,
    ) -> dict[str, Any]:
        h_stem, basis_dict, tc = self.encode_stem(
            x, fault_masks=fault_masks, temp_ctx=temp_ctx, use_slow_head=use_slow_head
        )
        alibi = self._get_alibi_bias(x.shape[1], valid_mask=valid_mask)
        h1, a5_1, a6_1 = self.block1(h_stem, alibi, active_rank=0, return_pathway_attn=return_pathway_attn)
        h2, a5_2, a6_2 = self.block2(
            h1,
            alibi,
            active_rank=active_rank_b2,
            use_slow_gate=use_slow_head,
            return_pathway_attn=return_pathway_attn,
        )
        out = self.head(
            h2,
            basis_dict,
            tc,
            use_slow_head=use_slow_head,
            pos_res_cap=pos_res_cap,
            neg_res_cap=neg_res_cap,
        )
        out["h1"] = h1
        if return_pathway_attn and a5_1 is not None and a5_2 is not None and a6_1 is not None and a6_2 is not None:
            out["attn_5x5"] = 0.5 * (a5_1 + a5_2)
            out["attn_6x6"] = 0.5 * (a6_1 + a6_2)
        else:
            out["attn_5x5"] = a5_2
            out["attn_6x6"] = a6_2
        if return_forecast:
            u, u_hat, y_seq, y_hat, z_pool, z_recon = self.intra_engine.extract_latent_and_forecasts(
                h1, out["p_monotone_skip"].detach(), out["total_logit"].detach(), return_recon=True
            )
            out["u_lat"] = u
            out["u_fcast"] = u_hat
            out["y_lat"] = y_seq
            out["y_fcast"] = y_hat
            out["z_pool_h1"] = z_pool
            out["z_recon_h1"] = z_recon
        return out


# ---------------------------------------------------------------------------
# Causal Window Slicing & CLS Dual Memory (`phys65_v5`)
# ---------------------------------------------------------------------------


@dataclass
class _V5WindowedShotRecord:
    shot_id: int
    rank: int
    is_disrupt: bool
    ip_band: str
    era: str
    outcome_kind: str
    X_wins: np.ndarray        # (M, L, 65) float32
    FM_wins: np.ndarray       # (M, L, 3) float32
    y_3h: np.ndarray          # (M, 3) float32
    w_3h: np.ndarray          # (M, 3) float32
    y_bin: np.ndarray         # (M,) float32
    X_cand_wins: np.ndarray | None = None
    FM_cand_wins: np.ndarray | None = None


def _slice_v5_causal_windows(
    X: np.ndarray,
    fm: np.ndarray,
    indices: np.ndarray,
    window_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    _n, d = X.shape
    L = int(window_len)
    m = len(indices)
    X_w = np.empty((m, L, d), dtype=np.float32)
    FM_w = np.empty((m, L, 3), dtype=np.float32)
    for k, idx_raw in enumerate(indices):
        idx = int(idx_raw)
        lo = max(0, idx - L + 1)
        seg_x = X[lo : idx + 1]
        seg_fm = fm[lo : idx + 1]
        s_len = len(seg_x)
        if s_len == L:
            X_w[k] = seg_x
            FM_w[k] = seg_fm
        else:
            pad_n = L - s_len
            X_w[k, :pad_n] = seg_x[0]
            X_w[k, pad_n:] = seg_x
            FM_w[k, :pad_n] = seg_fm[0]
            FM_w[k, pad_n:] = seg_fm
    return X_w, FM_w


def _build_v5_3horizon_targets(
    y_fls: np.ndarray,
    lead_ms: np.ndarray,
    w_base: np.ndarray,
    cfg: PhysTTv5Config,
) -> tuple[np.ndarray, np.ndarray]:
    y_f = (np.asarray(y_fls, dtype=np.float32) >= 0.5).astype(np.float32)
    lm = np.asarray(lead_ms, dtype=np.float32)
    wb = np.asarray(w_base, dtype=np.float32)
    is_pos_time = lm >= 0.0
    y_imm = np.where(is_pos_time & (lm <= float(cfg.imm_horizon_ms)), 1.0, 0.0).astype(np.float32)
    y_pre = np.where(is_pos_time & (lm <= float(cfg.pre_horizon_ms)), 1.0, y_f).astype(np.float32)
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


class _V5WindowedCLSMemory:
    """CLS Dual Memory (`short_term_cap=480`, `tier3=180/bucket`) + Source Replay Bank."""

    def __init__(self, cfg: PhysTTv5Config) -> None:
        self.cfg = cfg
        self.source_bank: list[_V5WindowedShotRecord] = []
        self.recent: deque[_V5WindowedShotRecord] = deque(maxlen=int(cfg.short_term_cap))
        self.tier3: dict[tuple[str, bool], deque[_V5WindowedShotRecord]] = {}
        self.n_target_d: int = 0
        self.n_target_n: int = 0

    @property
    def n_target_total(self) -> int:
        return self.n_target_d + self.n_target_n

    def set_source_bank(self, records: Sequence[_V5WindowedShotRecord]) -> None:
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

    def add_target_shot(self, rec: _V5WindowedShotRecord) -> None:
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
    ) -> list[tuple[_V5WindowedShotRecord, float]]:
        cfg = self.cfg
        recent_ids = {r.shot_id for r in self.recent}
        out: list[tuple[_V5WindowedShotRecord, float]] = []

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

        t3_list: list[tuple[_V5WindowedShotRecord, float]] = []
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


class PhysTTv5OOFScorer:
    """Strictly Out-Of-Fold GPU-batched scorer for `T6_smooth_oof_logit_pid.recalibrate()`."""

    def __init__(self, model: PhysTTv5Model) -> None:
        self.model = model

    def _score_segments_batched(
        self,
        X_all: np.ndarray,
        seg_slices: Sequence[tuple[int, int]],
    ) -> np.ndarray:
        n_total = len(X_all)
        if n_total == 0:
            return np.empty(0, dtype=np.float64)
        out = np.zeros(n_total, dtype=np.float64)
        net = self.model.net
        dev = self.model.device
        cfg = self.model.cfg

        by_len: dict[int, list[tuple[int, int]]] = {}
        for lo, hi in seg_slices:
            L = hi - lo
            if L > 0:
                by_len.setdefault(L, []).append((lo, hi))

        has_slow = bool(cfg.use_slow_inter and self.model._version > 0)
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
        shot_ids: np.ndarray | None = None,
        seg_slices: Sequence[tuple[int, int]] | None = None,
    ) -> np.ndarray:
        X_arr = ensure_phys65_np(np.asarray(X_all, dtype=np.float32))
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
        bucket_spans: dict[int, list[tuple[int, int]]] = {k: [] for k in range(n_folds + 1)}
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
# Unified Online Model Wrapper: `PhysTTv5Model`
# ---------------------------------------------------------------------------


class PhysTTv5Model:
    """`PhysTT-v5` Theorem-Guided Interpretable Fast-Slow Physics Transformer."""

    def __init__(
        self,
        config: PhysTTv5Config | None = None,
        *,
        device_spec: Any | None = None,
        ablation_mode: str | None = None,
    ) -> None:
        if config is not None:
            cfg = copy.deepcopy(config)
        elif ablation_mode is not None:
            cfg = PhysTTv5Config.for_ablation(ablation_mode)
        else:
            cfg = PhysTTv5Config()

        if device_spec is not None and hasattr(device_spec, "timely_deadline_ms"):
            d_ms = float(device_spec.timely_deadline_ms)
            cfg.deadline_ms = d_ms
            cfg.east_fls_min_ms = max(5.0, d_ms + 5.0)

        self.cfg = cfg
        self.arch_name = "phystt_v5"
        self.device_spec = device_spec
        self.device = _resolve_device(cfg.device)
        self._compat_cfg = cfg.to_fast_slow_compat_cfg()

        self._seed_all(int(cfg.seed))
        self.net = PhysTTv5Net(cfg).to(self.device)
        self.warm_prior = PhysTTv5WarmPrior(cfg.fast_rank, cfg)
        self.memory = _V5WindowedCLSMemory(cfg)

        self.source_rce: Any | None = None
        self.causal_target_rce: OnlineCausalNormalRCE | None = None
        self.source_fls_onsets_: dict[int, float] = {}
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
        self._last_refit_telemetry: dict[str, Any] = {}
        self._oof_fold_states: list[dict[str, torch.Tensor]] = []
        self._oof_fold_map: dict[int, int] = {}
        self._live_vs_oof_offset_ema: float = 0.0
        self._live_oof_n: int = 0
        self._jtext_share_ema: float = 1.0 if cfg.use_jtext_core else 0.0
        self._share_n: int = 0
        self._cached_src_h1: tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, np.ndarray, np.ndarray] | None = None
        self._v0_safe_peaks: list[float] = []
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
    def active_lora_ranks(self) -> tuple[int, int]:
        if not (self.cfg.use_slow_inter and self.cfg.use_slow_lora and self._version > 0):
            return (0, 0)
        return (0, int(self._active_r_b2))

    @property
    def last_refit_telemetry(self) -> dict[str, Any]:
        return dict(self._last_refit_telemetry)

    def frozen_backbone_fingerprint(self) -> str:
        return self.net.frozen_backbone_fingerprint()

    def jtext_tree_fingerprint(self) -> str:
        return self.frozen_backbone_fingerprint()

    def audit_parameter_disjointness(self) -> dict[str, Any]:
        return self.net.audit_parameter_disjointness()

    def set_target_spec(self, device_spec: Any) -> None:
        self.device_spec = device_spec
        if device_spec is not None and hasattr(device_spec, "timely_deadline_ms"):
            d_ms = float(device_spec.timely_deadline_ms)
            self.cfg.deadline_ms = d_ms
            self.cfg.east_fls_min_ms = max(5.0, d_ms + 5.0)
            self._compat_cfg = self.cfg.to_fast_slow_compat_cfg()

    def _extract_shot_65(self, shot_data: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        X_raw, times, ip_band = _extract_shot_fields(shot_data)
        X_65 = ensure_phys65_np(X_raw)
        fm = _extract_fault_masks(shot_data, len(X_65))
        return X_65, times, fm, ip_band

    def _mine_shot_record(
        self,
        X: np.ndarray,
        times: np.ndarray,
        fm: np.ndarray,
        *,
        is_disrupt: bool,
        down_time: float | None,
        fls_onset_ms: float,
        scores: np.ndarray | None,
        outcome_kind: str,
        alarm_idx: int | None,
        shot_id: int,
        rank: int,
        ip_band: str,
        era: str,
    ) -> _V5WindowedShotRecord | None:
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
        X_w, FM_w = _slice_v5_causal_windows(X, fm, w_idx, self.cfg.window_len)
        lead_w = (
            rec.lead_w.astype(np.float32)
            if rec.lead_w is not None
            else np.where(rec.y_w >= 0.5, float(fls_onset_ms), -1.0).astype(np.float32)
        )
        y_3h, w_3h = _build_v5_3horizon_targets(rec.y_w, lead_w, rec.w_w, self.cfg)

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
            X_c, FM_c = _slice_v5_causal_windows(X, fm, c_idx, self.cfg.window_len)

        return _V5WindowedShotRecord(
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
    # Multi-Horizon + Forecast/Recon + Episodic Cross-Device L2 Meta-Loss
    # ------------------------------------------------------------------

    def _compute_loss(
        self,
        out: dict[str, torch.Tensor],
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

        # Scale-preserving temperature for target refit: prevents BCE saturation from compressing
        # v>=1 logit spread below v==0 (R1) spread, keeping cross-version pooled pAUC10 rock-solid!
        refit_temp = 1.0 if is_pretrain else max(1.0, float(getattr(cfg, "rsi_refit_temp", 2.20)))
        bce_3h = F.binary_cross_entropy_with_logits(logits_last / refit_temp, y_t, reduction="none")
        loss_risk = (bce_3h * w_3h * hw[None, :]).sum() / (w_3h * hw[None, :]).sum().clamp_min(1e-6)

        if is_pretrain or bool(getattr(cfg, "rsi_use_path_aux_in_refit", False)):
            p_last = out["p_logits_3h"][:, -1, :, :].clamp(-cfg.logit_clip, cfg.logit_clip)
            bce_p = F.binary_cross_entropy_with_logits(p_last, y_t[:, None, :].expand_as(p_last), reduction="none")
            w_p = w_3h[:, None, :].expand_as(p_last)
            loss_path = (bce_p * w_p * hw[None, None, :]).sum() / (w_p * hw[None, None, :]).sum().clamp_min(1e-6)
            total = loss_risk + float(cfg.pathway_aux_loss_weight) * loss_path
        else:
            total = loss_risk

        # Shift-invariant Top-Decile Hard-Negative Pairwise Ranking Loss (directly lifts target AUC + pAUC10!)
        rank_w = float(getattr(cfg, "rsi_rank_loss_weight", 0.55))
        if (not is_pretrain) and rank_w > 0.0:
            z_last = out["total_logit"][:, -1].clamp(-cfg.logit_clip, cfg.logit_clip)
            pos_m = y_3h[:, 0] >= 0.5
            neg_m = y_3h[:, 0] < 0.5
            n_p = int(pos_m.sum().item())
            n_n = int(neg_m.sum().item())
            if n_p >= 2 and n_n >= 2:
                z_pos = z_last[pos_m]
                z_neg = z_last[neg_m]
                k_hard = max(2, min(n_n, round(n_n * float(getattr(cfg, "rsi_rank_hard_neg_frac", 0.25)))))
                z_neg_hard = torch.topk(z_neg, k=k_hard, largest=True).values
                margin = float(getattr(cfg, "rsi_rank_margin", 4.00))
                loss_rank = F.softplus((margin - (z_pos[:, None] - z_neg_hard[None, :])) / refit_temp).mean()
                total = total + rank_w * loss_rank

        if is_pretrain:
            if "prior_logits_3h" in out and float(cfg.prior_aux_loss_weight) > 0.0:
                pr_last = out["prior_logits_3h"][:, -1, :].clamp(-cfg.logit_clip, cfg.logit_clip)
                bce_pr = F.binary_cross_entropy_with_logits(pr_last, y_t, reduction="none")
                loss_pr = (bce_pr * w_3h * hw[None, :]).sum() / (w_3h * hw[None, :]).sum().clamp_min(1e-6)
                total = total + float(cfg.prior_aux_loss_weight) * loss_pr

            if "u_lat" in out and "u_fcast" in out and "y_lat" in out and "y_fcast" in out:
                H = int(cfg.forecast_horizon_steps)
                u_lat, u_fc = out["u_lat"], out["u_fcast"]
                y_lat, y_fc = out["y_lat"], out["y_fcast"]
                if u_lat.shape[1] > H:
                    loss_u = F.huber_loss(u_fc[:, :-H, :], u_lat[:, H:, :].detach(), delta=1.0)
                    loss_y = F.huber_loss(y_fc[:, :-H, :], y_lat[:, H:, :].detach(), delta=1.0)
                    total = total + float(cfg.forecast_loss_weight) * (loss_u + 0.65 * loss_y)
                if "z_pool_h1" in out and "z_recon_h1" in out and float(cfg.recon_loss_weight) > 0.0:
                    total = total + float(cfg.recon_loss_weight) * F.mse_loss(
                        out["z_recon_h1"], out["z_pool_h1"].detach()
                    )
        return total

    def _compute_episodic_l2_meta_loss(
        self,
        xb_clean: torch.Tensor,     # (B, L, 65)
        fmb: torch.Tensor,          # (B, L, 3)
        y_bin: torch.Tensor,        # (B,) in {0, 1}
        w_bin: torch.Tensor,        # (B,)
    ) -> torch.Tensor:
        """Differentiable episodic cross-device nuisance meta-training for L2 (zero target data!).

        Perturbs half the batch with synthetic stationary positive offsets + quiescent noise-floor
        scaling (simulating unseen-tokamak / low-Ip diagnostic SNR shifts) and runs a differentiable
        mirror of L2 Mechanism A + Mechanism B so L2 learns to suppress static offsets while firing
        decisively on dynamic precursors!
        """
        bsz, seq_len, n_feat = xb_clean.shape
        H = int(self.cfg.forecast_horizon_steps)
        if seq_len <= H + 6 or bsz < 4:
            return torch.zeros((), device=xb_clean.device, dtype=xb_clean.dtype)

        cp = self.net.intra_engine.get_calib_params()
        mono_pos = self.net.intra_engine.mono_pos_mask.to(dtype=xb_clean.dtype)

        # Synthesize cross-device stationary positive offset + noise on 50% of batch
        is_pert = (torch.rand((bsz, 1, 1), device=xb_clean.device) < 0.50).to(xb_clean.dtype)
        ch_sel = (torch.rand((bsz, 1, n_feat), device=xb_clean.device) < 0.35).to(xb_clean.dtype) * mono_pos[None, None, :]
        offset_mag = torch.rand((bsz, 1, n_feat), device=xb_clean.device) * 1.6 + 0.2
        noise_mag = torch.randn_like(xb_clean) * (0.25 * is_pert * ch_sel)
        xb_ep = xb_clean + is_pert * ch_sel * offset_mag + noise_mag

        # Differentiable Mechanism A1: Causal stationary prefix floor subtraction (uses first 8 steps)
        pref_k = min(8, seq_len - H - 1)
        b_feat = xb_ep[:, :pref_k, :].mean(dim=1, keepdim=True).clamp(0.0, float(self.cfg.fast_feat_base_cap))
        x_cal = xb_ep - cp["alpha_x"][None, None, :] * b_feat

        out_cal = self.net(x_cal, fault_masks=fmb, active_rank_b2=0, use_slow_head=False, return_forecast=True)
        r_cal = out_cal["total_logit"]  # (B, L)
        p_cal = out_cal["p_monotone_skip"]  # (B, L, 5) — clean zero-centered monotone pathway risk!

        # Differentiable Mechanism A2: Per-pathway quiescent offset & volatility FiLM
        b_path = p_cal[:, :pref_k, :].mean(dim=1, keepdim=True)
        s_path = (1.4826 * (p_cal[:, :pref_k, :] - b_path).abs().mean(dim=1, keepdim=True)).clamp_min(
            float(self.cfg.fast_path_disp_floor)
        )
        vol_exc = F.relu(s_path / float(self.cfg.fast_path_disp_floor) - 1.0)
        gamma_p = (1.0 / (1.0 + cp["lambda_vol"][None, None, :] * vol_exc)).clamp(
            float(self.cfg.fast_gamma_min), float(self.cfg.fast_gamma_max)
        )
        beta_pos = b_path.clamp(0.0, float(self.cfg.fast_beta_max))
        p_last = p_cal[:, -1, :]
        delta_path = (
            cp["w_calib"][None, :]
            * (gamma_p[:, 0, :] * (p_last - cp["alpha_p"][None, :] * beta_pos[:, 0, :]) - p_last)
        ).sum(dim=-1)

        # Differentiable Mechanism B: Directed H=20ms physics-dynamics surprise at step -1
        y_lat = out_cal["y_lat"]    # (B, L, 6)
        y_fc = out_cal["y_fcast"]   # (B, L, 6)
        e_y = y_lat[:, -1, :] - y_fc[:, -1 - H, :]  # (B, 6)
        sigma_y = (y_lat[:, H:pref_k + H, :] - y_fc[:, :pref_k, :]).abs().mean(dim=1).clamp_min(
            float(self.cfg.surprise_sigma_floor)
        ).detach()
        z_pos = F.relu(e_y) / sigma_y  # (B, 6)
        top2 = torch.topk(z_pos[:, :N_PATHWAYS], k=2, dim=-1).values.mean(dim=-1)
        coh_last = xb_ep[:, -1, IDX_FEAT_COHERENCE].clamp(0.0, 3.0)
        s_raw = (0.55 * z_pos[:, N_PATHWAYS] + 0.45 * top2) * (0.60 + 0.40 * coh_last / 3.0)
        delta_ttt = cp["w_ttt"] * torch.log1p(F.relu(s_raw - cp["surprise_d0"]))

        z_l2 = (r_cal[:, -1] + delta_path + delta_ttt).clamp(-self.cfg.logit_clip, self.cfg.logit_clip)
        bce_l2 = F.binary_cross_entropy_with_logits(z_l2, y_bin, reduction="none")
        return (bce_l2 * w_bin).sum() / w_bin.sum().clamp_min(1e-6)

    # ------------------------------------------------------------------
    # Offline Source Pretraining (`fit_source`: Universal Basis -> Backbone + L2 -> Seal SHA-256)
    # ------------------------------------------------------------------

    def fit_source(
        self,
        jtext_shots: Sequence[tuple[Any, Any]],
        *,
        val_shots: Sequence[tuple[Any, Any]] | None = None,
        source_spec: Any | None = None,
    ) -> dict[str, Any]:
        cfg = self.cfg
        self._seed_all(int(cfg.seed))
        src_dead_ms = (
            float(source_spec.timely_deadline_ms)
            if (source_spec is not None and hasattr(source_spec, "timely_deadline_ms"))
            else float(cfg.deadline_ms)
        )

        # 1. Promote source shots to phys65_v5 (no-op if already 65-col) & compute Shen-2026 FLS onsets
        promoted_shots: list[tuple[dict[str, Any], Any]] = []
        trimmed_shots: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool, float | None, int, str]] = []
        for idx, (sd, out) in enumerate(jtext_shots):
            X, times, fm, ip_band = self._extract_shot_65(sd)
            is_d, down_time, sid = _extract_outcome_fields(out)
            promoted_shots.append(({"X": X, "times_grid": times, "ip_band": ip_band}, out))
            if not is_d:
                X_tr, t_tr = _trim_jtext_normal_rampdown(X, times, cfg.jtext_normal_rampdown_excl_ms)
                fm_tr = fm[: len(X_tr)]
            else:
                X_tr, t_tr, fm_tr = X, times, fm
            if len(X_tr) == 0:
                continue
            key = idx if sid is None else int(sid)
            trimmed_shots.append((X_tr, t_tr, fm_tr, is_d, down_time, key, ip_band))

        if not trimmed_shots:
            raise ValueError("No valid source shots provided to fit_source")

        onsets, rce_model = compute_fls_onsets(
            promoted_shots,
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

        # 2. Mine witness windows (NO source quantile knot fitting — universal knots are fixed!)
        records: list[_V5WindowedShotRecord] = []
        for rank_i, (X, times, fm, is_d, down_time, key, ip_band) in enumerate(trimmed_shots):
            onset_ms = float(onsets.get(key, cfg.jtext_fls_fallback_ms))
            rec = self._mine_shot_record(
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
                rank=rank_i,
                ip_band=ip_band,
                era="SOURCE",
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

        val_shot_pool: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool, float | None]] = []
        if val_shots:
            for sd, out in val_shots:
                Xv, tv, fmv, _ = self._extract_shot_65(sd)
                is_dv, dt_v, _ = _extract_outcome_fields(out)
                if not is_dv:
                    Xv, tv = _trim_jtext_normal_rampdown(Xv, tv, cfg.jtext_normal_rampdown_excl_ms)
                    fmv = fmv[: len(Xv)]
                if len(Xv) >= 2:
                    val_shot_pool.append((Xv, tv, fmv, bool(is_dv), dt_v))

        # 3. Clean Stage-1 Source Pretraining (ZERO L2 nuisance backprop into L0/L1/B2/Head_0!)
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
        best_state: dict[str, torch.Tensor] | None = None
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

                xb_clean = torch.from_numpy(xb_np).to(self.device)
                fmb = torch.from_numpy(fmb_np).to(self.device)
                y3b = torch.from_numpy(Y3_all[idx_b]).to(self.device)
                w3b = torch.from_numpy(W3_all[idx_b]).to(self.device)

                xb = xb_clean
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

            if val_shot_pool:
                self.net.eval()
                val_y: list[int] = []
                val_peaks: list[float] = []
                val_dead_ms = max(30.0, float(src_dead_ms))
                with torch.no_grad():
                    for Xv, tv, fmv, is_dv, dt_v in val_shot_pool:
                        elig = eligible_mask(tv, dt_v if is_dv else None, deadline_ms=val_dead_ms)
                        if not np.any(elig):
                            continue
                        xvt = torch.from_numpy(Xv[None, :, :]).to(self.device)
                        fmvt = torch.from_numpy(fmv[None, :, :]).to(self.device)
                        hs_v, bd_v, tc_v = self.net.encode_stem(xvt, fault_masks=fmvt, use_slow_head=False)
                        h1_v, _, _ = self.net.run_block1_chunked(hs_v)
                        dec_v = self.net.run_block2_head_chunked(
                            h1_v, bd_v, tc_v, active_rank_b2=0, use_slow_head=False
                        )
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
                    v_util = 0.75 * v_auc + 0.25 * v_p10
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

        # 3b. Stage-2 Frozen-Backbone Episodic L2 Calibration (ONLY 82 L2 calibration scalars!)
        meta_epochs = int(getattr(cfg, "meta_l2_epochs", 4))
        if float(cfg.meta_l2_loss_weight) > 0.0 and meta_epochs > 0 and n_samples >= 8:
            l2_params = self.net.unfreeze_l2_calib_only()
            l2_opt = torch.optim.Adam(l2_params, lr=1.5e-2)
            self.net.eval()
            max_meta_batches = 16
            for _ in range(meta_epochs):
                perm_m = rng.permutation(n_samples)
                for b_idx, b0 in enumerate(range(0, n_samples, bsz)):
                    if b_idx >= max_meta_batches:
                        break
                    idx_b = perm_m[b0 : b0 + bsz]
                    if len(idx_b) < 4:
                        continue
                    xb_m = torch.from_numpy(X_all[idx_b]).to(self.device)
                    fmb_m = torch.from_numpy(FM_all[idx_b]).to(self.device)
                    yb_m = torch.from_numpy(Y3_all[idx_b, 0]).to(self.device)
                    wb_m = torch.from_numpy(W3_all[idx_b, 0]).to(self.device)
                    l2_opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                        loss_meta = self._compute_episodic_l2_meta_loss(xb_m, fmb_m, yb_m, wb_m)
                    loss_meta.backward()
                    torch.nn.utils.clip_grad_norm_(l2_params, float(cfg.pretrain_grad_clip))
                    l2_opt.step()
            self.net.freeze_jtext_backbone()

        # 4. Calibrate Shot-0 source quiet pathway reference (monotone-anchored!), innovation scales & zero-origin normal peak
        self.net.reset_slow_adapters()
        self.net.eval()
        cal_pool = val_shots if val_shots else jtext_shots
        safe_p_rows: list[np.ndarray] = []
        safe_err_y: list[np.ndarray] = []
        normal_peaks: list[float] = []
        normal_u_means: list[float] = []
        normal_u_stds: list[float] = []

        H = int(cfg.forecast_horizon_steps)
        with torch.no_grad():
            for sd, out in cal_pool:
                is_d, _, _ = _extract_outcome_fields(out)
                if is_d:
                    continue
                Xc, tc_g, fmc, _ = self._extract_shot_65(sd)
                Xc, tc_g = _trim_jtext_normal_rampdown(Xc, tc_g, cfg.jtext_normal_rampdown_excl_ms)
                fmc = fmc[: len(Xc)]
                if len(Xc) < 2:
                    continue
                xt = torch.from_numpy(Xc[None, :, :]).to(self.device)
                fmt = torch.from_numpy(fmc[None, :, :]).to(self.device)
                hs, bd, tc_t = self.net.encode_stem(xt, fault_masks=fmt, use_slow_head=False)
                h1, _, _ = self.net.run_block1_chunked(hs)
                dec = self.net.run_block2_head_chunked(h1, bd, tc_t, active_rank_b2=0, use_slow_head=False)
                _, _, y_lat, y_fc = self.net.intra_engine.extract_latent_and_forecasts(
                    h1, dec["p_monotone_skip"], dec["total_logit"]
                )
                p_np = dec["p_monotone_skip"][0].detach().cpu().numpy()
                z_np = dec["total_logit"][0].clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy()
                safe_p_rows.append(p_np[_sample_even_indices(len(Xc), 20)])
                if len(Xc) > H + 2:
                    ey = (y_lat[0, H:] - y_fc[0, :-H]).abs().detach().cpu().numpy()
                    safe_err_y.append(ey[_sample_even_indices(len(ey), 16)])
                env2 = np.minimum(z_np[:-1], z_np[1:])
                normal_peaks.append(float(np.max(env2)))
                u_s = np.log1p(np.exp(-np.abs(z_np + 2.0))) + np.maximum(z_np + 2.0, 0.0)
                normal_u_means.append(float(np.mean(u_s)))
                normal_u_stds.append(float(np.std(u_s)))

        if safe_p_rows:
            p_cat = np.concatenate(safe_p_rows, axis=0)
            b_ref_p = np.maximum(np.median(p_cat, axis=0), 0.0)
            sy_med = (
                np.maximum(
                    1.4826 * np.median(np.concatenate(safe_err_y, axis=0), axis=0),
                    float(cfg.surprise_sigma_floor),
                )
                if safe_err_y
                else None
            )
            self.warm_prior.set_source_reference(b_ref_p, sigma_y=sy_med)

        if normal_peaks:
            peaks_arr = np.sort(np.asarray(normal_peaks, dtype=np.float64))
            src_med = float(np.median(peaks_arr))
            with torch.no_grad():
                self.net.head.base_origin_shift.sub_(src_med)
            self.source_normal_peaks_ = peaks_arr - src_med
            self.source_normal_mean_ = float(np.median(normal_u_means))
            self.source_normal_std_ = float(max(0.05, np.median(normal_u_stds)))

        # 5. PERMANENTLY FREEZE SOURCE BACKBONE & SEAL SHA-256 FINGERPRINT!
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
            "best_val_auc": None if best_val_util < 0.0 else float(best_val_util),
            "param_count": self.param_count,
            "param_audit": self.audit_parameter_disjointness(),
            "frozen_backbone_fingerprint": self._initial_frozen_fp,
        }

    # ------------------------------------------------------------------
    # Strictly Causal Intra-Shot Scoring (`score_shot`, Exact 5-Term Additivity)
    # ------------------------------------------------------------------

    def score_shot(
        self,
        shot_data: Any,
        *,
        ip_band: str | None = None,
        state_gate: np.ndarray | None = None,
        tau_watch: float | None = None,
        compute_shap: bool = False,
        return_attn: bool = False,
    ) -> PhysTTv5RiskOutput:
        _ = (tau_watch, compute_shap)
        X, _, fm, inferred_band = self._extract_shot_65(shot_data)
        band = inferred_band if ip_band is None else str(ip_band)
        n = len(X)
        cfg = self.cfg

        if n == 0:
            e1 = np.empty(0, dtype=np.float64)
            e5 = np.empty((0, N_PATHWAYS), dtype=np.float64)
            return PhysTTv5RiskOutput(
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
                    "b_f_delta_norm": np.empty(0, dtype=np.float32),
                    "b_p_delta_norm": np.empty(0, dtype=np.float32),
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
                component_shares={
                    "jtext_core": 1.0 if cfg.use_jtext_core else 0.0,
                    "inter_lora": 0.0,
                    "intra_fast": 0.0,
                },
                horizon_logits=np.empty((0, 3), dtype=np.float64),
                monotone_skip_logit=e1,
                cross_pathway_attn=None,
                source_core_logit=e1,
                intra_baseline_calib=e1,
                intra_ttt_surprise=e1,
                inter_slow_lora_delta=e1,
                inter_head_delta=e1,
                theorem_contrib=np.empty((0, N_THEOREM_GROUPS), dtype=np.float64),
                decaf_causal_attn=None,
                decomposition_dict={
                    "source_core": e1,
                    "intra_baseline_calib": e1,
                    "intra_ttt_surprise": e1,
                    "inter_slow_lora": e1,
                    "inter_head": e1,
                    "total_logit": e1,
                },
            )

        self.net.eval()

        if (not cfg.use_jtext_core) and self._version == 0:
            z0 = np.zeros(n, dtype=np.float64)
            p0 = np.zeros((n, N_PATHWAYS), dtype=np.float64)
            return PhysTTv5RiskOutput(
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
                    "b_f_delta_norm": np.zeros(n, dtype=np.float32),
                    "b_p_delta_norm": np.zeros(n, dtype=np.float32),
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
                source_core_logit=z0,
                intra_baseline_calib=z0,
                intra_ttt_surprise=z0,
                inter_slow_lora_delta=z0,
                inter_head_delta=z0,
                theorem_contrib=np.zeros((n, N_THEOREM_GROUPS), dtype=np.float64),
                decaf_causal_attn=None,
                decomposition_dict={
                    "source_core": z0,
                    "intra_baseline_calib": z0,
                    "intra_ttt_surprise": z0,
                    "inter_slow_lora": z0,
                    "inter_head": z0,
                    "total_logit": z0,
                },
            )

        has_slow = bool(cfg.use_slow_inter and self._version > 0)
        r_b2_act = int(self._active_r_b2) if (has_slow and cfg.use_slow_lora) else 0
        use_head_act = bool(has_slow and cfg.use_slow_head)
        p_cap = float(self._active_pos_cap)
        n_cap = float(cfg.slow_res_neg_cap)
        clip_v = float(cfg.logit_clip)

        v0_shift = (
            float(self._v0_dc_shift)
            if (cfg.use_jtext_core and cfg.use_slow_inter and self._version == 0 and cfg.use_v0_dc_align)
            else 0.0
        )

        with torch.no_grad():
            xt = torch.from_numpy(X[None, :, :]).to(self.device)
            fmt = torch.from_numpy(fm[None, :, :]).to(self.device)

            # 1. Frozen L0 (Universal Basis + 6th Theorem Token) + L1 (Stem + Frozen Block 1) — runs ONCE!
            h_stem, basis_dict, tc_t = self.net.encode_stem(xt, fault_masks=fmt, use_slow_head=use_head_act)
            h1, a5_1, a6_1 = self.net.run_block1_chunked(h_stem, return_pathway_attn=return_attn)

            # 2. Pure Frozen Source Core (r_b2=0, Head_0) & Inter-Shot Slow Branch
            if cfg.use_jtext_core:
                src_dec = self.net.run_block2_head_chunked(
                    h1,
                    basis_dict,
                    tc_t,
                    active_rank_b2=0,
                    use_slow_head=False,
                    return_pathway_attn=(return_attn and r_b2_act == 0 and not use_head_act),
                )
                src_tot_t = src_dec["total_logit"][0].clamp(-clip_v, clip_v)
            else:
                src_dec = None
                src_tot_t = torch.zeros(n, dtype=h1.dtype, device=self.device)

            if r_b2_act > 0 or use_head_act or (not cfg.use_jtext_core):
                slow_dec = self.net.run_block2_head_chunked(
                    h1,
                    basis_dict,
                    tc_t,
                    active_rank_b2=r_b2_act,
                    use_slow_head=use_head_act,
                    pos_res_cap=p_cap,
                    neg_res_cap=n_cap,
                    return_pathway_attn=(return_attn and not cfg.use_fast_intra),
                )
                base_lora_t = slow_dec["base_total_logit"][0].clamp(-clip_v, clip_v)
                slow_tot_t = slow_dec["total_logit"][0].clamp(-clip_v, clip_v)
            else:
                assert src_dec is not None
                slow_dec = src_dec
                base_lora_t = src_tot_t
                slow_tot_t = src_tot_t

            # Single fused Pass-1 GPU->CPU transfer (eliminates 7 separate pipeline stalls!)
            use_v5c_l2 = bool(getattr(cfg, "fast_v5c_enabled", True))
            need_p1_diag = (not cfg.use_fast_intra) or use_v5c_l2
            p1_cols = [
                src_tot_t.unsqueeze(-1),               # 0
                base_lora_t.unsqueeze(-1),             # 1
                slow_tot_t.unsqueeze(-1),              # 2
                slow_dec["p_monotone_skip"][0],        # 3..8 (5) — clean zero-centered monotone pathway risk for L2!
                slow_dec["monotone_skip"][0].unsqueeze(-1),  # 8
                slow_dec["thm_contrib"][0],            # 9..13 (4) — theorem contribs for L2 consensus & output!
            ]
            if need_p1_diag:
                p1_cols.extend(
                    [
                        slow_dec["p_logits"][0],               # 13..18 (5)
                        slow_dec["g_logit"][0].unsqueeze(-1),  # 18
                        slow_dec["logits_3h"][0],              # 19..22 (3)
                    ]
                )
            p1_np = torch.cat(p1_cols, dim=-1).detach().cpu().numpy().astype(np.float64)
            source_core = np.ascontiguousarray(p1_np[:, 0])
            base_on_lora = p1_np[:, 1]
            slow_total = np.ascontiguousarray(p1_np[:, 2])
            p_slow_l2 = np.ascontiguousarray(p1_np[:, 3:8])
            mono_skip = np.ascontiguousarray(p1_np[:, 8])
            thm_contrib = np.ascontiguousarray(p1_np[:, 9:13])
            if need_p1_diag:
                p_slow_diag = np.ascontiguousarray(p1_np[:, 13:18])
                g_slow = np.ascontiguousarray(p1_np[:, 18])
                h3_slow = np.ascontiguousarray(p1_np[:, 19:22])

            if r_b2_act > 0 or use_head_act or (not cfg.use_jtext_core):
                if not cfg.use_jtext_core:
                    inter_slow_lora = np.zeros(n, dtype=np.float64)
                    inter_head = slow_total.copy()
                else:
                    inter_slow_lora = (base_on_lora - source_core) if r_b2_act > 0 else np.zeros(n, dtype=np.float64)
                    inter_head = slow_total - (source_core + inter_slow_lora)
            else:
                inter_slow_lora = np.zeros(n, dtype=np.float64)
                inter_head = np.zeros(n, dtype=np.float64)

            if v0_shift != 0.0:
                slow_shifted = np.clip(slow_total - v0_shift, -clip_v, clip_v)
                inter_head = inter_head + (slow_shifted - slow_total)
                slow_total = slow_shifted

            a5_2 = slow_dec["attn_5x5"]
            a6_2 = slow_dec["attn_6x6"]

            # 4. L2 High-Gain Intra-Shot Engine (Mechanism A + Mechanism B)
            coh_seq = np.clip(np.asarray(X[:, IDX_FEAT_COHERENCE], dtype=np.float64), 0.0, 4.0)
            warm_p = self.warm_prior.get_prior(band, use_warm_prior=bool(cfg.use_rsi_warm_prior))
            r_for_l2_t = (slow_tot_t - v0_shift).clamp(-clip_v, clip_v).unsqueeze(0) if v0_shift != 0.0 else slow_tot_t.unsqueeze(0)
            l2_res = self.net.intra_engine.apply_online_shot(
                X,
                h1,
                slow_total,
                p_slow_l2,
                thm_contrib,
                coh_seq,
                cfg,
                warm_p,
                state_gate=state_gate,
                p_slow_t=slow_dec["p_monotone_skip"],
                r_base_t=r_for_l2_t,
            )
            fast_trace = l2_res["fast_trace"]
            surprise = np.asarray(l2_res["surprise_tilde"], dtype=np.float64)

            if cfg.use_fast_intra:
                res_lat = l2_res["res_lat"]
                if use_v5c_l2 and (res_lat is None):
                    # Fast single-pass v5c path: zero redundant GPU reruns (~5.5 ms / 300 steps)!
                    r_feat_cal = slow_total
                    r_ttt_lat_delta = np.zeros(n, dtype=np.float64)
                    p_mod = p_slow_diag
                    g_mod = g_slow
                    h3_mod = h3_slow
                else:
                    # Legacy/bridge path: batch [h1_c, h1_ttt] into ONE single Block-2 GPU pass
                    if cfg.fast_use_feat_calib and (not use_v5c_l2):
                        x_cal_t = torch.from_numpy(l2_res["X_cal"][None, :, :]).to(self.device)
                        hs_c, bd_c, tc_c = self.net.encode_stem(x_cal_t, fault_masks=fmt, use_slow_head=use_head_act)
                        h1_c, _, _ = self.net.run_block1_chunked(hs_c, return_pathway_attn=False)
                    else:
                        h1_c, bd_c, tc_c = h1, basis_dict, tc_t

                    if res_lat is not None:
                        h1_phys_ttt = h1_c[:, :, :N_PATHWAYS, :] + res_lat[None, :, None, :]
                        h1_ttt = torch.cat([h1_phys_ttt, h1_c[:, :, N_PATHWAYS:, :]], dim=2)
                        if cfg.fast_use_feat_calib and (not use_v5c_l2):
                            h1_pair = torch.cat([h1_c, h1_ttt], dim=0)  # (2, G, 6, d)
                            bd_pair = {k: v.expand(2, *v.shape[1:]) for k, v in bd_c.items()}
                            tc_pair = tc_c.expand(2, *tc_c.shape[1:])
                            pair_dec = self.net.run_block2_head_chunked(
                                h1_pair,
                                bd_pair,
                                tc_pair,
                                active_rank_b2=r_b2_act,
                                use_slow_head=use_head_act,
                                pos_res_cap=p_cap,
                                neg_res_cap=n_cap,
                                return_pathway_attn=return_attn,
                            )
                            p2_np = torch.cat(
                                [
                                    pair_dec["total_logit"][0].clamp(-clip_v, clip_v).unsqueeze(-1),  # 0
                                    pair_dec["total_logit"][1].clamp(-clip_v, clip_v).unsqueeze(-1),  # 1
                                    pair_dec["p_logits"][1],                                          # 2..7 (5)
                                    pair_dec["g_logit"][1].unsqueeze(-1),                             # 7
                                    pair_dec["logits_3h"][1],                                         # 8..11 (3)
                                    pair_dec["thm_contrib"][1],                                       # 11..15 (4)
                                ],
                                dim=-1,
                            ).detach().cpu().numpy().astype(np.float64)
                            r_feat_cal = np.ascontiguousarray(p2_np[:, 0])
                            r_ttt_h2 = np.ascontiguousarray(p2_np[:, 1])
                            if v0_shift != 0.0:
                                r_feat_cal = np.clip(r_feat_cal - v0_shift, -clip_v, clip_v)
                                r_ttt_h2 = np.clip(r_ttt_h2 - v0_shift, -clip_v, clip_v)
                            p_mod = np.ascontiguousarray(p2_np[:, 2:7])
                            g_mod = np.ascontiguousarray(p2_np[:, 7])
                            h3_mod = np.ascontiguousarray(p2_np[:, 8:11])
                            thm_contrib = np.ascontiguousarray(p2_np[:, 11:15])
                            a5_2 = pair_dec["attn_5x5"][1:2] if pair_dec["attn_5x5"] is not None else None
                            a6_2 = pair_dec["attn_6x6"][1:2] if pair_dec["attn_6x6"] is not None else None
                        else:
                            r_feat_cal = slow_total
                            ttt_dec = self.net.run_block2_head_chunked(
                                h1_ttt,
                                bd_c,
                                tc_c,
                                active_rank_b2=r_b2_act,
                                use_slow_head=use_head_act,
                                pos_res_cap=p_cap,
                                neg_res_cap=n_cap,
                                return_pathway_attn=return_attn,
                            )
                            p2_np = torch.cat(
                                [
                                    ttt_dec["total_logit"][0].clamp(-clip_v, clip_v).unsqueeze(-1),
                                    ttt_dec["p_logits"][0],
                                    ttt_dec["g_logit"][0].unsqueeze(-1),
                                    ttt_dec["logits_3h"][0],
                                    ttt_dec["thm_contrib"][0],
                                ],
                                dim=-1,
                            ).detach().cpu().numpy().astype(np.float64)
                            r_ttt_h2 = np.ascontiguousarray(p2_np[:, 0])
                            if v0_shift != 0.0:
                                r_ttt_h2 = np.clip(r_ttt_h2 - v0_shift, -clip_v, clip_v)
                            p_mod = np.ascontiguousarray(p2_np[:, 1:6])
                            g_mod = np.ascontiguousarray(p2_np[:, 6])
                            h3_mod = np.ascontiguousarray(p2_np[:, 7:10])
                            thm_contrib = np.ascontiguousarray(p2_np[:, 10:14])
                            a5_2 = ttt_dec["attn_5x5"]
                            a6_2 = ttt_dec["attn_6x6"]
                        r_ttt_lat_delta = r_ttt_h2 - r_feat_cal
                    else:
                        if cfg.fast_use_feat_calib and (not use_v5c_l2):
                            cal_dec = self.net.run_block2_head_chunked(
                                h1_c,
                                bd_c,
                                tc_c,
                                active_rank_b2=r_b2_act,
                                use_slow_head=use_head_act,
                                pos_res_cap=p_cap,
                                neg_res_cap=n_cap,
                                return_pathway_attn=return_attn,
                            )
                            p2_np = torch.cat(
                                [
                                    cal_dec["total_logit"][0].clamp(-clip_v, clip_v).unsqueeze(-1),
                                    cal_dec["p_logits"][0],
                                    cal_dec["g_logit"][0].unsqueeze(-1),
                                    cal_dec["logits_3h"][0],
                                    cal_dec["thm_contrib"][0],
                                ],
                                dim=-1,
                            ).detach().cpu().numpy().astype(np.float64)
                            r_feat_cal = np.ascontiguousarray(p2_np[:, 0])
                            if v0_shift != 0.0:
                                r_feat_cal = np.clip(r_feat_cal - v0_shift, -clip_v, clip_v)
                            p_mod = np.ascontiguousarray(p2_np[:, 1:6])
                            g_mod = np.ascontiguousarray(p2_np[:, 6])
                            h3_mod = np.ascontiguousarray(p2_np[:, 7:10])
                            thm_contrib = np.ascontiguousarray(p2_np[:, 10:14])
                            a5_2 = cal_dec["attn_5x5"]
                            a6_2 = cal_dec["attn_6x6"]
                        else:
                            r_feat_cal = slow_total
                            p2_np = torch.cat(
                                [
                                    slow_dec["p_logits"][0],
                                    slow_dec["g_logit"][0].unsqueeze(-1),
                                    slow_dec["logits_3h"][0],
                                    slow_dec["thm_contrib"][0],
                                ],
                                dim=-1,
                            ).detach().cpu().numpy().astype(np.float64)
                            p_mod = np.ascontiguousarray(p2_np[:, 0:5])
                            g_mod = np.ascontiguousarray(p2_np[:, 5])
                            h3_mod = np.ascontiguousarray(p2_np[:, 6:9])
                            thm_contrib = np.ascontiguousarray(p2_np[:, 9:13])
                        r_ttt_lat_delta = np.zeros(n, dtype=np.float64)

                after_calib = np.clip(r_feat_cal + l2_res["delta_path_calib"], -clip_v, clip_v)
                intra_baseline_calib = after_calib - slow_total
                total_logit = np.clip(
                    after_calib + r_ttt_lat_delta + l2_res["delta_ttt_surprise"],
                    -clip_v,
                    clip_v,
                )
                intra_ttt_surprise = total_logit - after_calib
            else:
                intra_baseline_calib = np.zeros(n, dtype=np.float64)
                intra_ttt_surprise = np.zeros(n, dtype=np.float64)
                total_logit = slow_total.copy()
                p_mod = p_slow_diag.copy()
                g_mod = g_slow.copy()
                h3_mod = h3_slow.copy()

        # Exact 3-term & 5-term decomposition parity (< 1e-12)
        inter_total_delta = inter_slow_lora + inter_head
        intra_total_delta = intra_baseline_calib + intra_ttt_surprise
        jt_share, comp_shares = _compute_phystt_component_shares(
            source_core, inter_total_delta, intra_total_delta, use_jtext_core=bool(cfg.use_jtext_core)
        )

        cross_attn_5: np.ndarray | None = None
        decaf_attn_6: np.ndarray | None = None
        if return_attn:
            if a5_1 is not None and a5_2 is not None:
                cross_attn_5 = (0.5 * (a5_1 + a5_2))[0].detach().cpu().numpy().astype(np.float32)
            elif a5_2 is not None:
                cross_attn_5 = a5_2[0].detach().cpu().numpy().astype(np.float32)
            elif a5_1 is not None:
                cross_attn_5 = a5_1[0].detach().cpu().numpy().astype(np.float32)

            if a6_1 is not None and a6_2 is not None:
                decaf_attn_6 = (0.5 * (a6_1 + a6_2))[0].detach().cpu().numpy().astype(np.float32)
            elif a6_2 is not None:
                decaf_attn_6 = a6_2[0].detach().cpu().numpy().astype(np.float32)
            elif a6_1 is not None:
                decaf_attn_6 = a6_1[0].detach().cpu().numpy().astype(np.float32)

        slow_w16 = np.zeros(16, dtype=np.float64)
        if use_head_act:
            slow_w16[:N_PATHWAYS] = self.net.block2.slow_pathway_weights()[:N_PATHWAYS].detach().cpu().numpy().astype(np.float64)
        else:
            slow_w16[:N_PATHWAYS] = 1.0
        slow_w16[-1] = float(self.net.intra_engine._get_calib_params_np()[4])

        decomp = {
            "source_core": source_core,
            "intra_baseline_calib": intra_baseline_calib,
            "intra_ttt_surprise": intra_ttt_surprise,
            "inter_slow_lora": inter_slow_lora,
            "inter_head": inter_head,
            "total_logit": total_logit,
        }

        return PhysTTv5RiskOutput(
            pathway_logits=p_mod,
            fast_ood_logit=surprise,
            total_logit=total_logit,
            fast_state_trace=fast_trace,
            raw_pathway_logits=p_slow_l2,
            pathway_contrib=p_mod * (slow_w16[:N_PATHWAYS][None, :] / float(N_PATHWAYS)),
            pairwise_contrib=np.zeros((n, 10), dtype=np.float64),
            global_interaction_logit=g_mod,
            bias=float(self.net.head.slow_logit_bias.detach().cpu().item()) if use_head_act else 0.0,
            slow_weights=slow_w16,
            w_global=0.5,
            model_version=int(self._version),
            slow_total_logit=slow_total,
            jtext_core_logit=source_core,
            inter_lora_delta=inter_total_delta,
            intra_fast_delta=intra_total_delta,
            inter_leaf_delta=inter_slow_lora,
            inter_residual_delta=inter_head,
            proto_delta=np.zeros(n, dtype=np.float64),
            jtext_contribution_share=float(jt_share),
            component_shares=comp_shares,
            horizon_logits=h3_mod,
            monotone_skip_logit=mono_skip,
            cross_pathway_attn=cross_attn_5,
            source_core_logit=source_core,
            intra_baseline_calib=intra_baseline_calib,
            intra_ttt_surprise=intra_ttt_surprise,
            inter_slow_lora_delta=inter_slow_lora,
            inter_head_delta=inter_head,
            theorem_contrib=thm_contrib,
            decaf_causal_attn=decaf_attn_6,
            decomposition_dict=decomp,
        )

    # ------------------------------------------------------------------
    # Exact Cached-H1 3-Fold OOF Nested Slow LoRA + Head Refit (< 3.0 s!)
    # ------------------------------------------------------------------

    def _precompute_h1_cache(
        self,
        X_np: np.ndarray,
        FM_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute Frozen L0 + L1 (`H1`, `ple_last`, `xas_last`, `tc_last`) ONCE per refit on GPU!"""
        self.net.eval()
        h1_l, ple_l, xas_l, tc_l = [], [], [], []
        bsz = max(64, int(self.cfg.refit_batch_size))
        alibi = self.net._get_alibi_bias(X_np.shape[1], valid_mask=None)
        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            for b0 in range(0, len(X_np), bsz):
                b1 = min(len(X_np), b0 + bsz)
                xb = torch.from_numpy(X_np[b0:b1]).to(self.device)
                fmb = torch.from_numpy(FM_np[b0:b1]).to(self.device)
                hs_b, bd_b, tc_b = self.net.encode_stem(xb, fault_masks=fmb, use_slow_head=False)
                h1_b, _, _ = self.net.block1(hs_b, alibi, active_rank=0, return_pathway_attn=False)
                h1_l.append(h1_b.float().detach())
                ple_l.append(bd_b["ple_centered"][:, -1:, :, :].float().detach())
                xas_l.append(bd_b["x_asinh"][:, -1:, :].float().detach())
                tc_l.append(tc_b[:, -1:, :].float().detach())
        return (
            torch.cat(h1_l, dim=0),
            torch.cat(ple_l, dim=0),
            torch.cat(xas_l, dim=0),
            torch.cat(tc_l, dim=0),
        )

    def _decode_from_h1_last_step(
        self,
        h1_b: torch.Tensor,
        ple_last_b: torch.Tensor,
        xas_last_b: torch.Tensor,
        tc_last_b: torch.Tensor,
        *,
        alibi_last: torch.Tensor,
        r_b2: int,
        use_slow_head: bool,
        pos_cap: float,
        neg_cap: float,
    ) -> dict[str, torch.Tensor]:
        """Exact O(L) final-step forward from cached frozen `H1`!"""
        h2_last = self.net.block2.forward_last_step(
            h1_b, alibi_last, active_rank=r_b2, use_slow_gate=use_slow_head
        )
        tok = self.net.tokenizer
        n_act_sqrt = torch.sqrt(tok.monotone_active.sum().clamp_min(1.0))
        signs = tok.monotone_signs.to(dtype=h2_last.dtype)
        active = tok.monotone_active.to(dtype=h2_last.dtype)

        w_bin_0 = (F.softplus(tok.base_mono_raw) * active[:, None]) / (n_act_sqrt * float(tok.n_bins) * 0.55)
        w_tail_0 = (F.softplus(tok.base_tail_raw) * active) / n_act_sqrt
        p_proj_m = tok.pathway_proj_mat.to(dtype=h2_last.dtype)
        thm_proj_m = tok.thm_group_proj_mat.to(dtype=h2_last.dtype)
        feat_c_0 = (
            (ple_last_b.to(dtype=h2_last.dtype) * w_bin_0[None, None, :, :]).sum(dim=-1)
            + xas_last_b.to(dtype=h2_last.dtype) * w_tail_0[None, None, :]
        ) * signs[None, None, :]
        p_0 = torch.matmul(feat_c_0, p_proj_m)
        g_0 = p_0.sum(dim=-1)
        thm_0 = torch.matmul(feat_c_0, thm_proj_m)

        if use_slow_head:
            w_bin_s = (F.softplus(tok.base_mono_raw + self.net.head.slow_mono_delta) * active[:, None]) / (
                n_act_sqrt * float(tok.n_bins) * 0.55
            )
            feat_c_s = (
                (ple_last_b.to(dtype=h2_last.dtype) * w_bin_s[None, None, :, :]).sum(dim=-1)
                + xas_last_b.to(dtype=h2_last.dtype) * w_tail_0[None, None, :]
            ) * signs[None, None, :]
            p_s = torch.matmul(feat_c_s, p_proj_m)
            g_s = p_s.sum(dim=-1)
            thm_s = torch.matmul(feat_c_s, thm_proj_m)
        else:
            p_s, g_s, thm_s = p_0, g_0, thm_0

        basis_sub = {
            "ple_centered": ple_last_b,
            "x_asinh": xas_last_b,
            "p_prior_0": p_0,
            "g_prior_0": g_0,
            "p_prior_active": p_s,
            "g_prior_active": g_s,
            "thm_prior_0": thm_0,
            "thm_prior_active": thm_s,
        }
        return self.net.head(
            h2_last,
            basis_sub,
            tc_last_b,
            use_slow_head=use_slow_head,
            pos_res_cap=pos_cap,
            neg_res_cap=neg_cap,
        )

    def _fit_slow_on_h1(
        self,
        h1_tr: torch.Tensor,
        ple_tr: torch.Tensor,
        xas_tr: torch.Tensor,
        tc_tr: torch.Tensor,
        y3_tr: torch.Tensor,
        w3_tr: torch.Tensor,
        *,
        init_state: Mapping[str, torch.Tensor],
        anchor_state: Mapping[str, torch.Tensor],
        r_b2: int,
        train_head: bool,
        sched: Mapping[str, Any],
        seed_offset: int = 0,
    ) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        self.net.load_slow_state_dict(init_state)
        trainable = self.net.set_slow_trainable(train_lora_b2=(r_b2 > 0), train_head=train_head)
        if not trainable:
            return self.net.extract_slow_state_dict(to_cpu=False)

        name_to_param = dict(self.net.named_parameters())
        groups = self.net.parameter_groups()
        lora_names = {n for n, _ in groups["slow_lora"]}
        lora_params = [p for _, p in groups["slow_lora"] if p.requires_grad]
        head_params = [p for _, p in groups["slow_head"] if p.requires_grad]

        lora_anchor_pairs: list[tuple[nn.Parameter, torch.Tensor]] = []
        head_anchor_pairs: list[tuple[nn.Parameter, torch.Tensor]] = []
        for name, t_anc in anchor_state.items():
            if ("bias" in name) or ("_b_" in name) or name.endswith("_b") or ("_norm." in name):
                continue
            if name in name_to_param and name_to_param[name].requires_grad:
                pair = (name_to_param[name], t_anc.to(device=self.device, dtype=name_to_param[name].dtype))
                if name in lora_names:
                    lora_anchor_pairs.append(pair)
                else:
                    head_anchor_pairs.append(pair)

        wd = float(sched["weight_decay"])
        lam_anc = float(sched["l2_anchor"]) * float(getattr(cfg, "rsi_v5c_anchor_scale", 0.45))
        lora_anc_mult = float(getattr(cfg, "rsi_v5c_lora_anchor_mult", 1.6))
        lora_lr_mult = float(getattr(cfg, "rsi_v5c_lora_lr_mult", 0.50))
        epochs = int(sched["epochs"])
        pos_cap = float(sched["pos_cap"])
        neg_cap = float(sched["neg_cap"])

        param_groups: list[dict[str, Any]] = []
        if head_params:
            param_groups.append({"params": head_params, "lr": float(cfg.refit_lr), "weight_decay": wd})
        if lora_params:
            param_groups.append(
                {"params": lora_params, "lr": float(cfg.refit_lr) * lora_lr_mult, "weight_decay": wd}
            )
        optimizer = torch.optim.AdamW(param_groups)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

        n = h1_tr.shape[0]
        bsz = max(32, min(int(cfg.refit_batch_size), n))
        gen = torch.Generator(device=self.device).manual_seed(int(cfg.seed) + int(seed_offset))
        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        alibi_last = self.net._get_alibi_bias(h1_tr.shape[1], valid_mask=None)[:, :, -1:, :]

        self.net.train()
        self.net.tokenizer.eval()
        self.net.stem.eval()
        self.net.block1.eval()
        self.net.intra_engine.eval()

        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen, device=self.device)
            for b0 in range(0, n, bsz):
                idx = perm[b0 : b0 + bsz]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = self._decode_from_h1_last_step(
                        h1_tr[idx],
                        ple_tr[idx],
                        xas_tr[idx],
                        tc_tr[idx],
                        alibi_last=alibi_last,
                        r_b2=r_b2,
                        use_slow_head=train_head,
                        pos_cap=pos_cap,
                        neg_cap=neg_cap,
                    )
                    loss = self._compute_loss(out, y3_tr[idx], w3_tr[idx], is_pretrain=False)
                    if lam_anc > 0.0:
                        if head_anchor_pairs:
                            reg_h = sum((p - p0).pow(2).sum() for p, p0 in head_anchor_pairs)
                            loss = loss + lam_anc * reg_h
                        if lora_anchor_pairs:
                            reg_l = sum((p - p0).pow(2).sum() for p, p0 in lora_anchor_pairs)
                            loss = loss + (lam_anc * lora_anc_mult) * reg_l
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
    ) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        self._seed_all(int(cfg.seed) + int(seed_offset))
        fresh = PhysTTv5Net(cfg).to(self.device)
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
                    out = fresh(xb, fault_masks=fmb, active_rank_b2=0, use_slow_head=False)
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

    def _consolidated_rsi_refit(self, current_rank: int) -> dict[str, Any]:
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

        fold_map: dict[int, int] = {}
        for i, (r, _) in enumerate(pos_recs):
            fold_map[r.shot_id] = i % n_folds
        for i, (r, _) in enumerate(neg_recs):
            fold_map[r.shot_id] = i % n_folds

        sched = phystt_v5_rsi_schedule(self.memory.n_target_total, cfg)
        max_wins = int(sched["max_windows"])

        X_t_l, FM_t_l, Y3_t_l, W3_t_l, yb_t_l = [], [], [], [], []
        shot_spans: list[tuple[int, int, int, _V5WindowedShotRecord, float]] = []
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
            new_spans: list[tuple[int, int, int, _V5WindowedShotRecord, float]] = []
            off = 0
            for _, _, fk, rec, sw in shot_spans:
                m = len(rec.y_bin)
                take = _sample_even_indices(m, max(2, round(m * ratio)))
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
            oof_states: list[dict[str, torch.Tensor]] = []
            oof_preds = np.zeros(len(X_tgt), dtype=np.float64)
            use_amp_r0 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            r0_bs = max(32, int(cfg.r0_batch_size))
            for fk in range(n_folds):
                tr_mask = np.ones(len(X_tgt), dtype=bool)
                va_idx: list[int] = []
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
                            active_rank_b2=0,
                            use_slow_head=False,
                        )
                        oof_preds[sub_i] = (
                            ov["total_logit"][:, -1].float().clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy()
                        )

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

        # --- True-Transfer Cached-H1 Block-2 Nested Slow LoRA + Bounded Head Refit ---
        r_b2_new = int(sched["r_b2"]) if cfg.use_slow_lora else 0
        train_head = bool(cfg.use_slow_head)
        if r_b2_new == 0 and (not train_head):
            return {"refit_happened": False}

        cur_rb2 = self._active_r_b2 if (self._version > 0 and cfg.use_slow_lora) else 0
        cur_sh = bool(self._version > 0 and train_head)

        h1_tgt, ple_tgt, xas_tgt, tc_tgt_t = self._precompute_h1_cache(X_tgt, FM_tgt)
        y3_tgt_t = torch.from_numpy(Y3_tgt).to(self.device)

        src_replay_w = float(cfg.source_replay_min_weight) + (
            float(cfg.source_replay_init_weight) - float(cfg.source_replay_min_weight)
        ) * math.exp(-float(self.memory.n_target_total) / max(1.0, float(cfg.source_replay_decay_shots)))

        has_src = len(self.memory.source_bank) > 0 and src_replay_w > 1e-4
        if has_src:
            if self._cached_src_h1 is None:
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
                h1_s, ple_s, xas_s, tc_s = self._precompute_h1_cache(X_src, FM_src)
                y3_s_t = torch.from_numpy(Y3_src).to(self.device)
                self._cached_src_h1 = (h1_s, {"ple": ple_s, "xas": xas_s, "tc": tc_s}, y3_s_t, Y3_src, W3_src)
            h1_src, src_d, y3_src_t, Y3_src, W3_src = self._cached_src_h1
            ple_src, xas_src, tc_src_t = src_d["ple"], src_d["xas"], src_d["tc"]
        else:
            h1_src = ple_src = xas_src = tc_src_t = y3_src_t = None
            Y3_src = W3_src = None

        cand_by_fold: dict[
            int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, str, str, int]]
        ] = {k: [] for k in range(n_folds)}
        cx_parts: list[np.ndarray] = []
        cand_spans: list[tuple[int, int, int, str, str, int]] = []
        ch1_all = cple_all = cxas_all = ctc_all = None
        if cfg.use_two_pass_hard_neg:
            cfm_parts = []
            c_off = 0
            for _, _, fk, rec, _ in shot_spans:
                if (not rec.is_disrupt) and rec.X_cand_wins is not None and len(rec.X_cand_wins) > 0:
                    assert rec.FM_cand_wins is not None
                    mc = len(rec.X_cand_wins)
                    cx_parts.append(rec.X_cand_wins)
                    cfm_parts.append(rec.FM_cand_wins)
                    cand_spans.append((c_off, c_off + mc, fk, rec.outcome_kind, rec.ip_band, rec.shot_id))
                    c_off += mc
            if cx_parts:
                ch1_all, cple_all, cxas_all, ctc_all = self._precompute_h1_cache(
                    np.concatenate(cx_parts, axis=0),
                    np.concatenate(cfm_parts, axis=0),
                )

        cur_slow_state = self.net.extract_slow_state_dict(to_cpu=False)
        if not hasattr(self, "_init_slow_res_fc1_weight") or self._init_slow_res_fc1_weight is None:
            self._init_slow_res_fc1_weight = (
                cur_slow_state["head.slow_res_fc1.weight"].detach().clone()
                if "head.slow_res_fc1.weight" in cur_slow_state
                else None
            )
        anchor_state = {k: torch.zeros_like(v) for k, v in cur_slow_state.items()}
        if self._init_slow_res_fc1_weight is not None and "head.slow_res_fc1.weight" in anchor_state:
            anchor_state["head.slow_res_fc1.weight"] = self._init_slow_res_fc1_weight.to(
                device=anchor_state["head.slow_res_fc1.weight"].device,
                dtype=anchor_state["head.slow_res_fc1.weight"].dtype,
            )
        alibi_last = self.net._get_alibi_bias(h1_tgt.shape[1], valid_mask=None)[:, :, -1:, :]
        pos_cap_new = float(sched["pos_cap"])
        neg_cap_new = float(sched["neg_cap"])

        def _eval_h1_logits(
            state_dict: Mapping[str, torch.Tensor],
            h1_e: torch.Tensor,
            ple_e: torch.Tensor,
            xas_e: torch.Tensor,
            tc_e: torch.Tensor,
            *,
            rb2: int,
            sh: bool,
            pcap: float,
        ) -> np.ndarray:
            self.net.load_slow_state_dict(state_dict)
            self.net.eval()
            preds_l: list[np.ndarray] = []
            use_amp_e = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp_e):
                for b0 in range(0, h1_e.shape[0], 512):
                    b1 = min(h1_e.shape[0], b0 + 512)
                    oe = self._decode_from_h1_last_step(
                        h1_e[b0:b1],
                        ple_e[b0:b1],
                        xas_e[b0:b1],
                        tc_e[b0:b1],
                        alibi_last=alibi_last,
                        r_b2=rb2,
                        use_slow_head=sh,
                        pos_cap=pcap,
                        neg_cap=neg_cap_new,
                    )
                    preds_l.append(
                        oe["total_logit"][:, -1].float().clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy()
                    )
            return np.concatenate(preds_l, axis=0)

        cand_span_by_sid: dict[int, tuple[int, int]] = {}
        if (
            cfg.use_two_pass_hard_neg
            and ch1_all is not None
            and cple_all is not None
            and cxas_all is not None
            and ctc_all is not None
        ):
            sc_cand_all = _eval_h1_logits(
                cur_slow_state,
                ch1_all,
                cple_all,
                cxas_all,
                ctc_all,
                rb2=cur_rb2,
                sh=cur_sh,
                pcap=self._active_pos_cap,
            )
            for clo, chi, fk, okind, iband, csid in cand_spans:
                cand_span_by_sid[csid] = (clo, chi)
                cand_by_fold[fk].append(
                    (
                        ch1_all[clo:chi],
                        cple_all[clo:chi],
                        cxas_all[clo:chi],
                        ctc_all[clo:chi],
                        sc_cand_all[clo:chi],
                        okind,
                        iband,
                        csid,
                    )
                )

        # Strictly Out-Of-Fold baseline `u_cur` (SHOT-LEVEL MAX-PEAK AUC + pAUC10, ZERO in-sample bias!)
        prev_n_folds = len(self._oof_fold_states)
        cur_oof_cand = np.empty(int(ch1_all.shape[0]), dtype=np.float64) if ch1_all is not None else None
        if self._version > 0 and prev_n_folds >= 2 and self._oof_fold_map:
            cur_oof_preds = np.empty(len(X_tgt), dtype=np.float64)
            prev_buckets: dict[int, list[int]] = {k: [] for k in range(prev_n_folds + 1)}
            prev_cbuckets: dict[int, list[int]] = {k: [] for k in range(prev_n_folds + 1)}
            for lo, hi, _, rec_s, _ in shot_spans:
                pfk = self._oof_fold_map.get(rec_s.shot_id, -1)
                bk = pfk if (0 <= pfk < prev_n_folds) else prev_n_folds
                prev_buckets[bk].extend(range(lo, hi))
                if cur_oof_cand is not None and rec_s.shot_id in cand_span_by_sid:
                    clo, chi = cand_span_by_sid[rec_s.shot_id]
                    prev_cbuckets[bk].extend(range(clo, chi))
            for bid, b_idx in prev_buckets.items():
                st_b = self._oof_fold_states[bid] if bid < prev_n_folds else cur_slow_state
                if b_idx:
                    bt = torch.from_numpy(np.asarray(b_idx, dtype=np.int64)).to(self.device)
                    cur_oof_preds[b_idx] = _eval_h1_logits(
                        st_b,
                        h1_tgt[bt],
                        ple_tgt[bt],
                        xas_tgt[bt],
                        tc_tgt_t[bt],
                        rb2=cur_rb2,
                        sh=cur_sh,
                        pcap=self._active_pos_cap,
                    )
                cb_idx = prev_cbuckets[bid]
                if cur_oof_cand is not None and cb_idx and ch1_all is not None and cple_all is not None and cxas_all is not None and ctc_all is not None:
                    cbt = torch.from_numpy(np.asarray(cb_idx, dtype=np.int64)).to(self.device)
                    cur_oof_cand[cb_idx] = _eval_h1_logits(
                        st_b,
                        ch1_all[cbt],
                        cple_all[cbt],
                        cxas_all[cbt],
                        ctc_all[cbt],
                        rb2=cur_rb2,
                        sh=cur_sh,
                        pcap=self._active_pos_cap,
                    )
        else:
            cur_oof_preds = _eval_h1_logits(
                cur_slow_state,
                h1_tgt,
                ple_tgt,
                xas_tgt,
                tc_tgt_t,
                rb2=cur_rb2,
                sh=cur_sh,
                pcap=self._active_pos_cap,
            )
            if cur_oof_cand is not None and ch1_all is not None and cple_all is not None and cxas_all is not None and ctc_all is not None:
                cur_oof_cand[:] = sc_cand_all

        def _shot_peak_oof_metrics(win_preds: np.ndarray, cand_preds: np.ndarray | None) -> tuple[float, float, float]:
            sy_l: list[int] = []
            sp_l: list[float] = []
            for lo, hi, _, rec_s, _ in shot_spans:
                if hi <= lo:
                    continue
                pk_s = float(np.max(win_preds[lo:hi]))
                if (not rec_s.is_disrupt) and cand_preds is not None and rec_s.shot_id in cand_span_by_sid:
                    clo, chi = cand_span_by_sid[rec_s.shot_id]
                    if chi > clo:
                        pk_s = max(pk_s, float(np.max(cand_preds[clo:chi])))
                sy_l.append(1 if rec_s.is_disrupt else 0)
                sp_l.append(pk_s)
            if len(sy_l) >= 4 and len(set(sy_l)) >= 2:
                sy_a = np.asarray(sy_l, dtype=bool)
                sp_a = np.asarray(sp_l, dtype=np.float64)
                s_auc = float(roc_auc_score(sy_a, sp_a))
                s_p10 = _compute_pauc_norm(sy_a, sp_a, 0.10)
                return s_auc, s_p10, 0.55 * s_auc + 0.45 * s_p10
            return 0.5, 0.0, 0.275

        has_both_classes = len(np.unique(yb_tgt >= 0.5)) >= 2
        _cur_shot_auc, cur_shot_p10, u_cur = _shot_peak_oof_metrics(cur_oof_preds, cur_oof_cand)

        def _build_fold_tensors(exclude_fold: int | None) -> tuple[torch.Tensor, ...]:
            tr_mask = np.ones(len(X_tgt), dtype=bool)
            if exclude_fold is not None:
                for lo, hi, s_fk, _, _ in shot_spans:
                    if s_fk == exclude_fold:
                        tr_mask[lo:hi] = False
            tr_idx = torch.from_numpy(np.flatnonzero(tr_mask)).to(self.device)
            h1_l = [h1_tgt[tr_idx]]
            ple_l = [ple_tgt[tr_idx]]
            xas_l = [xas_tgt[tr_idx]]
            tc_l = [tc_tgt_t[tr_idx]]
            y3_l = [y3_tgt_t[tr_idx]]

            w3_np = W3_tgt[tr_mask].copy()
            for h_i in range(3):
                w3_np[:, h_i] = _balance_binary_weights(Y3_tgt[tr_mask, h_i], w3_np[:, h_i]).astype(np.float32)
            tgt_mass = float(np.sum(w3_np[:, 0]))
            w3_l = [torch.from_numpy(w3_np).to(self.device)]

            if cfg.use_two_pass_hard_neg:
                fp_mult = float(getattr(cfg, "rsi_fp_shot_mult", 2.5))
                lo_mult = float(getattr(cfg, "rsi_low_ip_neg_mult", 1.4))
                c_h1, c_ple, c_xas, c_tc, c_sc, c_sm = [], [], [], [], [], []
                for fk_c, items in cand_by_fold.items():
                    if exclude_fold is not None and fk_c == exclude_fold:
                        continue
                    for ih1, iple, ixas, itc, isc, okind, iband, _ in items:
                        c_h1.append(ih1)
                        c_ple.append(iple)
                        c_xas.append(ixas)
                        c_tc.append(itc)
                        c_sc.append(isc)
                        sm = (fp_mult if okind == "FP" else 1.0) * (lo_mult if iband == "low" else 1.0)
                        c_sm.append(np.full(len(isc), sm, dtype=np.float64))
                if c_h1:
                    H_c = torch.cat(c_h1, dim=0)
                    P_c = torch.cat(c_ple, dim=0)
                    X_c = torch.cat(c_xas, dim=0)
                    T_c = torch.cat(c_tc, dim=0)
                    sc_c = np.concatenate(c_sc, axis=0)
                    sm_c = np.concatenate(c_sm, axis=0)
                    q_thr = float(np.quantile(sc_c, float(cfg.rsi_hn_q_floor)))
                    q88 = float(np.quantile(sc_c, 0.88))
                    keep = np.flatnonzero(sc_c >= q_thr)
                    max_hn = int(getattr(cfg, "rsi_hn_max_windows", 512))
                    if len(keep) > 0:
                        if len(keep) > max_hn:
                            keep = keep[np.argsort(sc_c[keep])[::-1][:max_hn]]
                        k_t = torch.from_numpy(keep).to(self.device)
                        m_hn = len(keep)
                        sig_m = 1.0 / (1.0 + np.exp(-np.clip(sc_c[keep] - q88, -10.0, 10.0)))
                        rel_w = (1.0 + 0.8 * sig_m) * sm_c[keep]
                        rel_w = rel_w / max(float(np.mean(rel_w)), 1e-6)
                        hn_mass = float(getattr(cfg, "rsi_hn_mass_frac", 0.35))
                        base_hn_w = float(cfg.rsi_hn_weight) * (tgt_mass * hn_mass / max(1, m_hn))
                        w_hn_arr = (base_hn_w * rel_w[:, None] * np.ones((1, 3))).astype(np.float32)

                        h1_l.append(H_c[k_t])
                        ple_l.append(P_c[k_t])
                        xas_l.append(X_c[k_t])
                        tc_l.append(T_c[k_t])
                        y3_l.append(torch.zeros((m_hn, 3), dtype=torch.float32, device=self.device))
                        w3_l.append(torch.from_numpy(w_hn_arr).to(self.device))

            if (
                has_src
                and h1_src is not None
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
                h1_l.append(h1_src)
                ple_l.append(ple_src)
                xas_l.append(xas_src)
                tc_l.append(tc_src_t)
                y3_l.append(y3_src_t)
                w3_l.append(torch.from_numpy((w3_s * s_scale).astype(np.float32)).to(self.device))

            return (
                torch.cat(h1_l, dim=0),
                torch.cat(ple_l, dim=0),
                torch.cat(xas_l, dim=0),
                torch.cat(tc_l, dim=0),
                torch.cat(y3_l, dim=0),
                torch.cat(w3_l, dim=0),
            )

        oof_states: list[dict[str, torch.Tensor]] = []
        oof_preds = np.zeros(len(X_tgt), dtype=np.float64)
        new_oof_cand = np.empty(int(ch1_all.shape[0]), dtype=np.float64) if ch1_all is not None else None
        for fk in range(n_folds):
            h1_f, ple_f, xas_f, tc_f, y3_f, w3_f = _build_fold_tensors(exclude_fold=fk)
            st_f = self._fit_slow_on_h1(
                h1_f,
                ple_f,
                xas_f,
                tc_f,
                y3_f,
                w3_f,
                init_state=cur_slow_state,
                anchor_state=anchor_state,
                r_b2=r_b2_new,
                train_head=train_head,
                sched=sched,
                seed_offset=100 + self._version * 7 + fk,
            )
            oof_states.append(st_f)
            va_idx_l: list[int] = []
            va_cidx_l: list[int] = []
            for lo, hi, s_fk, rec_s, _ in shot_spans:
                if s_fk == fk:
                    va_idx_l.extend(range(lo, hi))
                    if new_oof_cand is not None and rec_s.shot_id in cand_span_by_sid:
                        clo, chi = cand_span_by_sid[rec_s.shot_id]
                        va_cidx_l.extend(range(clo, chi))
            va_t = torch.from_numpy(np.asarray(va_idx_l, dtype=np.int64)).to(self.device)
            oof_preds[va_idx_l] = _eval_h1_logits(
                st_f,
                h1_tgt[va_t],
                ple_tgt[va_t],
                xas_tgt[va_t],
                tc_tgt_t[va_t],
                rb2=r_b2_new,
                sh=train_head,
                pcap=pos_cap_new,
            )
            if new_oof_cand is not None and va_cidx_l and ch1_all is not None and cple_all is not None and cxas_all is not None and ctc_all is not None:
                vct = torch.from_numpy(np.asarray(va_cidx_l, dtype=np.int64)).to(self.device)
                new_oof_cand[va_cidx_l] = _eval_h1_logits(
                    st_f,
                    ch1_all[vct],
                    cple_all[vct],
                    cxas_all[vct],
                    ctc_all[vct],
                    rb2=r_b2_new,
                    sh=train_head,
                    pcap=pos_cap_new,
                )

        h1_all, ple_all, xas_all, tc_all, y3_all, w3_all = _build_fold_tensors(exclude_fold=None)
        cand_full_state = self._fit_slow_on_h1(
            h1_all,
            ple_all,
            xas_all,
            tc_all,
            y3_all,
            w3_all,
            init_state=cur_slow_state,
            anchor_state=anchor_state,
            r_b2=r_b2_new,
            train_head=train_head,
            sched=sched,
            seed_offset=500 + self._version * 7,
        )
        tr_preds = _eval_h1_logits(
            cand_full_state,
            h1_tgt,
            ple_tgt,
            xas_tgt,
            tc_tgt_t,
            rb2=r_b2_new,
            sh=train_head,
            pcap=pos_cap_new,
        )

        oof_auc = float(roc_auc_score(yb_tgt >= 0.5, oof_preds)) if has_both_classes else 0.5
        train_auc = float(roc_auc_score(yb_tgt >= 0.5, tr_preds)) if has_both_classes else 0.5
        _new_shot_auc, new_shot_p10, u_new = _shot_peak_oof_metrics(oof_preds, new_oof_cand)
        oof_pauc = new_shot_p10

        min_cls = min(self.memory.n_target_d, self.memory.n_target_n)
        mix_alpha = float(min_cls) / float(min_cls + max(1.0, float(cfg.rsi_mix_half_shots)))

        def _blend_states(
            s_old: Mapping[str, torch.Tensor], s_new: Mapping[str, torch.Tensor], a: float
        ) -> dict[str, torch.Tensor]:
            return {k: (1.0 - a) * s_old[k] + a * s_new[k] for k in s_new}

        gate_tol = float(getattr(cfg, "rsi_shot_gate_tol", 0.008))
        p10_guard = float(getattr(cfg, "rsi_shot_pauc_drop_tol", 0.020))
        if (not cfg.use_rsi_accept_gate) or (
            (u_new >= u_cur - gate_tol) and (new_shot_p10 >= cur_shot_p10 - p10_guard)
        ):
            accepted = True
            blend_a = mix_alpha if self._version == 0 else 1.0
            final_state = _blend_states(cur_slow_state, cand_full_state, blend_a)
            final_oof_states = [_blend_states(cur_slow_state, st_f, blend_a) for st_f in oof_states]
            self._rsi_accepted_count += 1
        elif (u_new >= u_cur - 3.0 * gate_tol) and (new_shot_p10 >= cur_shot_p10 - 2.0 * p10_guard):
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
            self._active_r_b1 = 0
            self._active_r_b2 = r_b2_new
            self._active_pos_cap = pos_cap_new

        oof_origin_shift = 0.0
        if accepted and cfg.use_oof_origin_align and train_head and "head.slow_logit_bias" in final_state:
            oof_norm_peaks: list[float] = []
            cand_by_sid: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            if (
                cfg.use_two_pass_hard_neg
                and cx_parts
                and ch1_all is not None
                and cple_all is not None
                and cxas_all is not None
                and ctc_all is not None
            ):
                c_pos = 0
                for _, _, _, rec_s, _ in shot_spans:
                    if (not rec_s.is_disrupt) and rec_s.X_cand_wins is not None and len(rec_s.X_cand_wins) > 0:
                        mc = len(rec_s.X_cand_wins)
                        cand_by_sid[rec_s.shot_id] = (
                            ch1_all[c_pos : c_pos + mc],
                            cple_all[c_pos : c_pos + mc],
                            cxas_all[c_pos : c_pos + mc],
                            ctc_all[c_pos : c_pos + mc],
                        )
                        c_pos += mc

            for fk in range(n_folds):
                fk_norm = [
                    (lo, hi, rec_s)
                    for lo, hi, s_fk, rec_s, _ in shot_spans
                    if s_fk == fk and not rec_s.is_disrupt and hi > lo
                ]
                if not fk_norm:
                    continue
                h1_c_l, ple_c_l, xas_c_l, tc_c_l = [], [], [], []
                s_ranges: list[tuple[int, int]] = []
                p_off = 0
                for lo, hi, rec_s in fk_norm:
                    h1_c_l.append(h1_tgt[lo:hi])
                    ple_c_l.append(ple_tgt[lo:hi])
                    xas_c_l.append(xas_tgt[lo:hi])
                    tc_c_l.append(tc_tgt_t[lo:hi])
                    nr = hi - lo
                    if rec_s.shot_id in cand_by_sid:
                        ch1_s, cple_s, cxas_s, ctc_s = cand_by_sid[rec_s.shot_id]
                        h1_c_l.append(ch1_s)
                        ple_c_l.append(cple_s)
                        xas_c_l.append(cxas_s)
                        tc_c_l.append(ctc_s)
                        nr += int(ch1_s.shape[0])
                    s_ranges.append((p_off, p_off + nr))
                    p_off += nr
                if h1_c_l:
                    sc_fk = _eval_h1_logits(
                        final_oof_states[fk],
                        torch.cat(h1_c_l, dim=0),
                        torch.cat(ple_c_l, dim=0),
                        torch.cat(xas_c_l, dim=0),
                        torch.cat(tc_c_l, dim=0),
                        rb2=self._active_r_b2,
                        sh=train_head,
                        pcap=self._active_pos_cap,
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
                    f"Frozen Source Backbone mutated during RSI refit! {cur_fp} != {self._initial_frozen_fp}"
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
            "active_r_b1": 0,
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
        down_time: float | None = None,
        risk_out: PathwayRiskOutput | None = None,
        outcome_kind: str | None = None,
        alarm_idx: int | None = None,
        shot_id: int | None = None,
        rank: int | None = None,
        ip_band: str | None = None,
        era: str = "E_online",
    ) -> dict[str, Any]:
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

        X, times, fm, inferred_band = self._extract_shot_65(shot_data)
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

        fls_onset_ms: float | None = None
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
                    v0_k = min(float(cfg.v0_dc_shrink_k), float(getattr(cfg, "rsi_v5c_v0_shrink_k", 0.50)))
                    eb_w = float(n_v0) / float(n_v0 + max(0.25, v0_k))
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
                    delta_lo = float(np.clip(pk_live - pk_slow, -4.0, 4.0))
                    self._live_oof_n += 1
                    eta_lo = max(0.12, 1.0 / self._live_oof_n)
                    self._live_vs_oof_offset_ema = float(
                        np.clip((1.0 - eta_lo) * self._live_vs_oof_offset_ema + eta_lo * delta_lo, -4.0, 4.0)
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
        refit_tel: dict[str, Any] = {}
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
            "active_r_b1": 0,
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

    def make_oof_scorer(self) -> PhysTTv5OOFScorer:
        return PhysTTv5OOFScorer(self)

    # ------------------------------------------------------------------
    # Persistence & Clean Shot-0 Stream Cloning (`save / load / clone_fresh_for_stream`)
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": "phystt_v5",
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
        config: PhysTTv5Config | None = None,
        ablation_mode: str | None = None,
        config_overrides: Mapping[str, Any] | None = None,
        device_spec: Any | None = None,
    ) -> PhysTTv5Model:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        valid_keys = set(PhysTTv5Config().serialize().keys())
        if config is not None:
            cfg = copy.deepcopy(config)
        elif ablation_mode is not None:
            raw_cfg = {k: v for k, v in dict(payload["cfg"]).items() if k in valid_keys}
            ab_cfg = PhysTTv5Config.for_ablation(ablation_mode).serialize()
            for k in (
                "use_jtext_core",
                "use_fast_intra",
                "use_slow_inter",
                "use_slow_lora",
                "use_slow_head",
                "use_rsi_warm_prior",
            ):
                raw_cfg[k] = ab_cfg[k]
            cfg = PhysTTv5Config(**raw_cfg)
        else:
            raw_cfg = {k: v for k, v in dict(payload["cfg"]).items() if k in valid_keys}
            cfg = PhysTTv5Config(**raw_cfg)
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
        ablation_mode: str | None = None,
        device_spec: Any | None = None,
        use_jtext_core: bool | None = None,
        use_fast_intra: bool | None = None,
        use_slow_inter: bool | None = None,
        use_slow_lora: bool | None = None,
        use_slow_head: bool | None = None,
        use_rsi_warm_prior: bool | None = None,
        config_overrides: Mapping[str, Any] | None = None,
    ) -> PhysTTv5Model:
        new_cfg = copy.deepcopy(self.cfg)
        if ablation_mode is not None:
            ab = PhysTTv5Config.for_ablation(ablation_mode)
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

        clone = PhysTTv5Model(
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


def build_phystt_v5_model(
    *,
    config: PhysTTv5Config | None = None,
    ablation_mode: str | None = None,
    device_spec: Any | None = None,
) -> PhysTTv5Model:
    return PhysTTv5Model(config=config, ablation_mode=ablation_mode, device_spec=device_spec)


# 1-line drop-in compatibility aliases for `run_transformer_sota.py`
PhysTTConfig = PhysTTv5Config
PhysTTFastSlowModel = PhysTTv5Model
PhysTTNet = PhysTTv5Net
PhysTTOOFScorer = PhysTTv5OOFScorer
build_phystt_model = build_phystt_v5_model

__all__ = [
    "ABLATION_MODES",
    "BT_MASK_FEATURE_INDICES_V5",
    "CIII_MASK_FEATURE_INDICES_V5",
    "MIR_MASK_FEATURE_INDICES_V5",
    "N_FEATURES_V5",
    "N_TEMP_CTX_DIM",
    "N_THEOREM_GROUPS",
    "N_TOKENS_V5",
    "N_UNIVERSAL_BINS",
    "PATHWAY_SIZES_V5",
    "CausalMultiScaleStemV5",
    "DECAFGraphTransformerBlock",
    "HighGainIntraShotEngine",
    "PhysTTConfig",
    "PhysTTFastSlowModel",
    "PhysTTNet",
    "PhysTTOOFScorer",
    "PhysTTv5Config",
    "PhysTTv5Model",
    "PhysTTv5Net",
    "PhysTTv5OOFScorer",
    "PhysTTv5RiskOutput",
    "PhysTTv5WarmPrior",
    "PhysV5AdditiveHead",
    "UniversalTheoremTokenizer",
    "build_phystt_model",
    "build_phystt_v5_model",
    "compute_causal_temp_ctx_np",
    "compute_causal_temp_ctx_torch",
    "phystt_v5_rsi_schedule",
]

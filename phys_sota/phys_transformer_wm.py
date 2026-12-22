"""Pure Transformer 23-Channel H-ms Physics World-Model TTT Architecture (`PhysTT-WM`).

Unifies strictly causal 23-channel `H`-ms physical forward-dynamics prediction (`WorldModelHead`),
Stage-A dual-task + first-order Meta-TTT pretraining (`train_phystt_wm_source`), strictly causal
chunked intra-shot test-time training with quiet-phase anti-absorption freezing (`WorldModelIntraTTT`),
and dual-task inter-shot slow evolution (`PhysTTWMModel.reveal_and_update`).

Key invariants enforced across `M0..M3`:
  1. Exact 3-term additive decomposition (`max_err < 1e-12`):
       `jtext_core + intra_wm_ttt + inter_slow == total_logit`
  2. Strict ablation isolation:
       - `use_fast_intra=False` (`M0`, `M2`): zero intra-shot TTT (`wm_ttt_n_params_updated == 0`)
         and zero residual enhancement (`intra_wm_ttt == 0.0` identically).
       - `use_slow_inter=False` (`M0`, `M1`): zero inter-shot slow updates (`inter_slow == 0.0`).
  3. Zero-leakage causality:
       - Prefix truncation `[:t_cut]` matches full-shot scoring to `< 1e-6` even with active TTT.
       - Shot-end byte-exact parameter restoration (`0.0` drift) in `finally:` and immutable
         SHA-256 frozen Stage-A backbone (`frozen_backbone_fingerprint`).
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
from torch.func import functional_call

from .models_fast_slow import (
    N_PATHWAYS,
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
    PhysTTRiskOutput,
    _compute_pauc_norm,
    _compute_phystt_component_shares,
    _extract_fault_masks,
    _resolve_device,
    build_causal_alibi_bias,
)
from .phys_transformer_ple import (
    N_TEMP_CTX_DIM,
    RMSNorm,
    compute_causal_temp_ctx_np,
)
from .phys_transformer_v5 import (
    BT_MASK_FEATURE_INDICES_V5,
    CIII_MASK_FEATURE_INDICES_V5,
    L2_Y_DIM,
    MIR_MASK_FEATURE_INDICES_V5,
    N_FEATURES_V5,
    N_THEOREM_GROUPS,
    N_TOKENS_V5,
    CausalMultiScaleStemV5,
    DECAFGraphTransformerBlock,
    PhysTTv5Config,
    PhysTTv5RiskOutput,
    PhysTTv5WarmPrior,
    UniversalTheoremTokenizer,
    _build_v5_3horizon_targets,
    _joseph_spd_step,
    _maybe_njit,
    _slice_v5_causal_windows,
    compute_causal_temp_ctx_torch,
)
from .phys_transformer_v6 import (
    REGIME_PAIR_FEATURE_INDICES_V6,
    _compute_tpr_at_fpr_np,
    _segment_log_mean_exp,
)
from .phys_transformer_v7 import (
    V7_P1_FAST_INDICES,
    V7_P2_FAST_INDICES,
    V7_P5_FAST_INDICES,
    IntraShotV7Adapter,
    PhysTTv7Config,
    _V7WindowedCLSMemory,
    _V7WindowedShotRecord,
)
from .physics_features import IDX_FEAT_COHERENCE, IDX_FEAT_VDE_POWER
from .physics_theorems import MONOTONE_CONSTRAINTS_V5, ensure_phys65_np
from .thresholds_multi import eligible_mask
from .world_model_targets import (
    N_WM_CHANNELS,
    RAW_23_CHANNELS,
    WorldModelTargets,
    _compute_alignment_plan,
    align_forecast_to_obs,
    extract_world_model_targets_from_raw,
)

_ALIGN_PLAN_GPU_CACHE: dict[tuple[int, int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _align_cached_torch(
    dx_hat: torch.Tensor,
    horizon_ms: int,
    stride: int,
) -> torch.Tensor:
    """Zero-allocation cached GPU/CPU causal forecast alignment matching `align_forecast_to_obs`."""
    g_len = int(dx_hat.shape[-2])
    if g_len == 0:
        return dx_hat.clone()
    key = (g_len, int(horizon_ms), int(stride), str(dx_hat.device))
    plan = _ALIGN_PLAN_GPU_CACHE.get(key)
    if plan is None:
        g_lo_np, g_hi_np, w_lo_np, w_hi_np, valid_np = _compute_alignment_plan(
            g_len, int(horizon_ms), int(stride)
        )
        dev = dx_hat.device
        plan = (
            torch.as_tensor(g_lo_np, dtype=torch.long, device=dev),
            torch.as_tensor(g_hi_np, dtype=torch.long, device=dev),
            torch.as_tensor(w_lo_np, dtype=torch.float32, device=dev).view(g_len, 1),
            torch.as_tensor(w_hi_np, dtype=torch.float32, device=dev).view(g_len, 1),
            torch.as_tensor(valid_np, dtype=torch.bool, device=dev).view(g_len, 1),
        )
        if len(_ALIGN_PLAN_GPU_CACHE) > 64:
            _ALIGN_PLAN_GPU_CACHE.clear()
        _ALIGN_PLAN_GPU_CACHE[key] = plan
    idx_lo, idx_hi, w_lo, w_hi, valid_mask = plan
    lo_vals = dx_hat.index_select(-2, idx_lo)
    hi_vals = dx_hat.index_select(-2, idx_hi)
    blended = lo_vals * w_lo.to(dtype=dx_hat.dtype) + hi_vals * w_hi.to(dtype=dx_hat.dtype)
    return torch.where(valid_mask, blended, torch.zeros_like(blended))


def _align_tail_fast_torch(
    x: torch.Tensor,
    horizon_ms: int,
    stride: int,
    d_steps: int,
) -> torch.Tensor:
    """Zero-index-select exact causal delayed alignment for steps `[d_steps : L)` when `horizon_ms >= stride`."""
    h_i = int(horizon_ms)
    s_i = int(stride)
    seq_len = int(x.shape[-2])
    if h_i < s_i or seq_len <= d_steps:
        return _align_cached_torch(x, h_i, s_i)[:, d_steps:, :]
    k_back_hi = (h_i + s_i - 1) // s_i
    k_back_lo = h_i // s_i
    rem = (-h_i) % s_i
    w_hi = float(rem) / float(s_i) if rem != 0 else 0.0
    w_lo = 1.0 - w_hi
    if k_back_hi == k_back_lo or w_hi == 0.0:
        return x[:, d_steps - k_back_hi : seq_len - k_back_hi, :]
    return (
        w_lo * x[:, d_steps - k_back_hi : seq_len - k_back_hi, :]
        + w_hi * x[:, d_steps - k_back_lo : seq_len - k_back_lo, :]
    )


def _align_window_gpu(
    dx_hat_buf: torch.Tensor,
    t0: int,
    t1: int,
    horizon_ms: int,
    stride: int,
    d_steps: int,
) -> torch.Tensor:
    """Exact causal delayed alignment restricted to `[t0, t1)` without full-prefix allocation."""
    h_i = int(horizon_ms)
    s_i = int(stride)
    if h_i < s_i:
        return _align_cached_torch(dx_hat_buf[:, :t1, :], h_i, s_i)[:, t0:t1, :]
    span = t1 - t0
    if t1 <= d_steps:
        return torch.zeros((dx_hat_buf.shape[0], span, dx_hat_buf.shape[2]), dtype=dx_hat_buf.dtype, device=dx_hat_buf.device)
    k_back_hi = (h_i + s_i - 1) // s_i
    k_back_lo = h_i // s_i
    rem = (-h_i) % s_i
    w_hi = float(rem) / float(s_i) if rem != 0 else 0.0
    w_lo = 1.0 - w_hi
    lo_v = max(t0, d_steps)
    if k_back_hi == k_back_lo or w_hi == 0.0:
        tail = dx_hat_buf[:, lo_v - k_back_hi : t1 - k_back_hi, :]
    else:
        tail = (
            w_lo * dx_hat_buf[:, lo_v - k_back_hi : t1 - k_back_hi, :]
            + w_hi * dx_hat_buf[:, lo_v - k_back_lo : t1 - k_back_lo, :]
        )
    if lo_v == t0:
        return tail
    pad_n = lo_v - t0
    head_z = torch.zeros((dx_hat_buf.shape[0], pad_n, dx_hat_buf.shape[2]), dtype=dx_hat_buf.dtype, device=dx_hat_buf.device)
    return torch.cat([head_z, tail], dim=1)

# ---------------------------------------------------------------------------
# 23-Channel Physical Group Partition (Magnetic, VDE, MHD, Radiation, Density)
# ---------------------------------------------------------------------------

WM_ABLATION_MODES: tuple[str, ...] = (
    "M0_frozen",
    "M1_intra_wm_ttt_only",
    "M2_inter_only",
    "M3_full_wm_dual",
)

WM_GROUP_NAMES: tuple[str, ...] = (
    "Mag_Equil",
    "VDE_Pos",
    "MHD_Mode",
    "Rad_Impurity",
    "Density_Edge",
)
N_WM_GROUPS: int = len(WM_GROUP_NAMES)  # 5

WM_GROUP_CHANNELS: dict[str, tuple[str, ...]] = {
    "Mag_Equil": ("Bt", "ip", "qa_proxy", "v_loop"),
    "VDE_Pos": ("Z_proxy", "dx_a", "dy_a"),
    "MHD_Mode": ("MNM", "Mir_VV", "Mir_avg_amp", "Mir_avg_fre", "mode_number_n", "n=1 amplitude"),
    "Rad_Impurity": (
        "CIII",
        "sxr_kurt",
        "sxr_mean",
        "sxr_skew",
        "sxr_var",
        "xuv_kurt",
        "xuv_ratio",
        "xuv_skew",
        "xuv_var",
    ),
    "Density_Edge": ("ne_nG",),
}

_RAW23_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(RAW_23_CHANNELS)}
WM_GROUP_INDICES: dict[str, tuple[int, ...]] = {
    g: tuple(_RAW23_TO_IDX[ch] for ch in WM_GROUP_CHANNELS[g]) for g in WM_GROUP_NAMES
}
assert sum(len(v) for v in WM_GROUP_INDICES.values()) == N_WM_CHANNELS == 23


def _build_wm_group_matrix() -> torch.Tensor:
    mat = torch.zeros((N_WM_CHANNELS, N_WM_GROUPS), dtype=torch.float32)
    for g_idx, g_name in enumerate(WM_GROUP_NAMES):
        for ch_idx in WM_GROUP_INDICES[g_name]:
            mat[ch_idx, g_idx] = 1.0
    return mat


# ---------------------------------------------------------------------------
# Configuration & Output Dataclasses (`PhysTTWMConfig`, `PhysTTWMRiskOutput`)
# ---------------------------------------------------------------------------


@dataclass
class PhysTTWMConfig(PhysTTv7Config):
    """Configuration for `PhysTT-WM` (23-channel H-ms World-Model TTT + ShotMIL Transformer)."""

    # --- World-Model Horizon & Grid ---
    horizon_ms: int = 16
    stride: int = 5

    # --- Block-2 Nested Slow LoRA (`r_b1 = 0`, `r_b2: 6 -> 24`) ---
    lora_rank_b1_max: int = 0
    lora_rank_b2_min: int = 6
    lora_rank: int = 24
    lora_alpha: float = 8.0

    # --- WorldModelHead & Loss ---
    wm_hidden: int = 128
    wm_pred_clip: float = 8.0
    world_huber_delta: float = 1.0
    world_log_var_min: float = -4.0
    world_log_var_max: float = 4.0
    wm_scale_floor: float = 0.35

    # --- DisruptionWMHead Restrained Causal Residual Encoder (Non-Neg Multi-Group Confirmation) ---
    wm_res_hidden: int = 64
    wm_res_neg_cap: float = 0.0
    wm_res_pos_cap: float = 0.35
    wm_persist_half_life_ms: float = 20.0
    wm_sat_cap: float = 3.20
    wm_group_quiet_thr: float = 0.25
    wm_res_top1_thr: float = 0.70

    # --- Stage A: Clean v5/v7 L_disrupt + Detached-H1 WorldModelHead + First-Order Meta-TTT ---
    lambda_world: float = 0.15
    stem_world_grad_scale: float = 0.0
    lambda_meta: float = 0.12
    meta_inner_lr: float = 0.02
    meta_inner_clip: float = 1.0
    meta_episode_len: int = 48
    meta_episodes_per_batch: int = 12
    meta_margin_weight: float = 0.20

    # --- Stage B: Strictly Causal 23-Ch World-Model TTT + WM-Gated v7 Safe Anchor Kernel ---
    ttt_enabled: bool = True
    ttt_chunk_steps: int = 36
    ttt_window_steps: int = 36
    ttt_max_updates: int = 40
    ttt_update_every_n_chunks: int = 3
    ttt_lr: float = 8.0e-3
    ttt_lambda_anchor: float = 0.12
    ttt_grad_clip: float = 1.0
    ttt_logit_trust_cap: float = 0.15
    ttt_quiet_gate: float = 1.60
    ttt_energy_abs_gate: float = 0.90
    ttt_energy_jump_ratio: float = 2.50
    ttt_quiet_min_valid_frac: float = 0.20
    ttt_warmup_steps: int = 4
    ttt_eb_prior_k: float = 12.0
    ttt_quiet_calib_cap: float = 0.55
    ttt_quiet_calib_shrink_k: float = 20.0
    wm_anchor_freeze_thr: float = 1.15

    # --- Module A: Source M0 keeps clean UniversalTheoremTokenizer (no PLR/ms_ctx overfit) ---
    use_plr_tokenizer: bool = False
    plr_n_freqs: int = 2
    plr_sigma: float = 0.25
    use_multiscale_ctx: bool = False
    multiscale_windows_ms: tuple[int, ...] = (50, 200, 500, 1500)

    # --- Stage C: End-to-End `ShotMILCausalTransformerAdapter` + 3-Seed Ensemble ---
    use_shot_mil: bool = True
    shot_mil_n_bins: int = 8
    shot_mil_dim_per_feat: int = 4
    shot_mil_d_model: int = 96
    shot_mil_n_heads: int = 4
    shot_mil_window: int = 32
    shot_mil_chunk_len: int = 192
    shot_mil_dilations: tuple[int, int, int] = (1, 3, 9)
    shot_mil_kernel_size: int = 5
    shot_mil_res_cap: float = 5.50
    shot_mil_max_len: int = 800
    shot_mil_step_bce_weight: float = 0.50
    shot_mil_top_tail_weight: float = 0.0
    shot_mil_top_tail_frac: float = 0.30
    shot_mil_dropout: float = 0.25
    shot_mil_lr: float = 2.5e-3
    shot_mil_weight_decay: float = 2.5e-2
    shot_mil_l2_anchor: float = 1.0e-4
    shot_mil_batch_shots: int = 24
    shot_mil_cold_epochs: int = 16
    shot_mil_oof_epochs: int = 16
    shot_mil_ens_epochs: int = 16
    shot_mil_patience: int = 2
    shot_mil_max_gap: float = 0.035
    recency_recent_shots: int = 180
    recency_general_shots: int = 720
    recency_max_shots: int = 900

    n_slow_ensemble: int = 3
    v0_logit_scale: float = 0.72
    head_fls_weight: float = 0.45
    head_imm_weight: float = 0.35
    head_pre_weight: float = 0.20
    refit_every_early: int = 22
    refit_every_mid: int = 45
    refit_mid_after_shots: int = 180
    refit_every_late: int = 75
    refit_late_after_shots: int = 520
    rsi_shot_gate_tol: float = 0.030
    rsi_damp_alpha: float = 1.0
    live_oof_offset_quantile: float = 0.50
    live_oof_offset_window: int = 32

    # --- Step-Level Unified Tri-View Pure-Transformer Slow Engine (`PhysTT-WM v5`) ---
    use_triview_slow: bool = True
    triview_max_len: int = 1600
    triview_epochs: int = 14
    triview_max_history_shots: int = 1000
    triview_recency_half_life: float = 220.0
    triview_recency_base: float = 0.30
    triview_recency_gain: float = 1.70
    triview_prior_w0: float = 0.55
    triview_prior_decay_shots: float = 90.0
    triview_alpha_start_shots: float = 18.0
    triview_alpha_ramp_shots: float = 48.0
    triview_w_causal_tf: float = 0.40
    triview_w_ft_group: float = 0.0
    triview_w_realmlp: float = 0.60
    triview_step_bce_weight: float = 0.35
    triview_fp_supp_weight: float = 0.35
    triview_ignore_lead_ms: float = 350.0
    triview_step_pos_weight: float = 3.0
    triview_d_model_causal: int = 96
    triview_d_tok_ft: int = 48
    triview_realmlp_k: int = 8
    triview_realmlp_d_hid: int = 160
    m3_intra_early_scale: float = 0.85
    m3_intra_late_scale: float = 0.38
    m3_intra_mature_after_shots: int = 80
    oof_normal_cache_size: int = 200

    # --- `V1_clean` Zero-Rejection Cross-Pathway Theorem LoRA + `q84_oof_n` Zero-Point Alignment (`v6`) ---
    use_v1_pathway_slow: bool = True
    v1_slow_blend_weight: float = 0.45
    v1_early_blend_weight: float = 0.65
    v1_blend_ramp_shots: int = 65
    v1_use_rsi_accept_gate: bool = False
    v1_rsi_cap_n0: int = 55
    v1_rsi_cap_ns: float = 130.0
    v1_rsi_cap_nmax: int = 950
    v0_prior_q84: float = 2.80

    # --- Module B: [WM-RES] 7th Attention Token ---
    use_wm_res_token_attn: bool = True
    wm_res_attn_heads: int = 4

    # --- Module C: CausalRunningEFD + CausalMemoryCrossAttn ---
    use_causal_efd: bool = True
    efd_shrinkage_k: float = 10.0
    use_causal_memory_attn: bool = True
    mem_bank_max_tokens: int = 4096
    mem_proj_dim: int = 32
    mem_res_cap: float = 2.50

    # --- Module D: Causal EAST FLS + FP-Crossing Mining + Faster RSI Ramp ---
    east_fls_min_ms: float = 25.0
    east_fls_max_ms: float = 300.0
    wm_fls_res_jump_z: float = 2.20
    rsi_cap_n0: int = 35
    rsi_cap_nmax: int = 450
    fp_crossing_weight: float = 2.00
    hard_neg_weight: float = 1.40

    # --- Stage C: Dual-Task Inter-Shot Slow Evolution ---
    lambda_wm_inter: float = 0.25

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.horizon_ms < 1:
            raise ValueError(f"horizon_ms must be >= 1, got {self.horizon_ms}")
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}")
        if self.world_log_var_min >= self.world_log_var_max:
            raise ValueError("world_log_var_min must be < world_log_var_max")

    @classmethod
    def for_ablation(cls, mode: str, **overrides: Any) -> PhysTTWMConfig:
        """Construct canonical config for `M0_frozen` .. `M3_full_wm_dual` (and `R0..R5` aliases)."""
        mapping: dict[str, dict[str, bool]] = {
            "M0_frozen": {
                "use_jtext_core": True,
                "use_fast_intra": False,
                "use_slow_inter": False,
                "use_slow_lora": False,
                "use_slow_head": False,
                "use_rsi_warm_prior": False,
            },
            "M1_intra_wm_ttt_only": {
                "use_jtext_core": True,
                "use_fast_intra": True,
                "use_slow_inter": False,
                "use_slow_lora": False,
                "use_slow_head": False,
                "use_rsi_warm_prior": False,
            },
            "M2_inter_only": {
                "use_jtext_core": True,
                "use_fast_intra": False,
                "use_slow_inter": True,
                "use_slow_lora": True,
                "use_slow_head": True,
                "use_rsi_warm_prior": True,
            },
            "M3_full_wm_dual": {
                "use_jtext_core": True,
                "use_fast_intra": True,
                "use_slow_inter": True,
                "use_slow_lora": True,
                "use_slow_head": True,
                "use_rsi_warm_prior": True,
            },
        }
        if mode in mapping:
            ab_flags: dict[str, Any] = dict(mapping[mode])
        else:
            base_v5 = PhysTTv5Config.for_ablation(mode)
            ab_flags = {
                "use_jtext_core": base_v5.use_jtext_core,
                "use_fast_intra": base_v5.use_fast_intra,
                "use_slow_inter": base_v5.use_slow_inter,
                "use_slow_lora": base_v5.use_slow_lora,
                "use_slow_head": base_v5.use_slow_head,
                "use_rsi_warm_prior": base_v5.use_rsi_warm_prior,
            }
        ab_flags.update(overrides)
        return cls(**ab_flags)


def make_m0_frozen_config(**overrides: Any) -> PhysTTWMConfig:
    return PhysTTWMConfig.for_ablation("M0_frozen", **overrides)


def make_m1_intra_wm_ttt_only_config(**overrides: Any) -> PhysTTWMConfig:
    return PhysTTWMConfig.for_ablation("M1_intra_wm_ttt_only", **overrides)


def make_m2_inter_only_config(**overrides: Any) -> PhysTTWMConfig:
    return PhysTTWMConfig.for_ablation("M2_inter_only", **overrides)


def make_m3_full_wm_dual_config(**overrides: Any) -> PhysTTWMConfig:
    return PhysTTWMConfig.for_ablation("M3_full_wm_dual", **overrides)


@dataclass
class PhysTTWMRiskOutput(PhysTTv5RiskOutput):
    """Exact 3-term additive output (`jtext_core + intra_wm_ttt + inter_slow == total_logit`)."""

    intra_wm_ttt: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    inter_slow: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    wm_residual_energy: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    wm_group_scores: np.ndarray = field(default_factory=lambda: np.empty((0, N_WM_GROUPS), dtype=np.float32))
    wm_channel_residual_23: np.ndarray = field(
        default_factory=lambda: np.empty((0, N_WM_CHANNELS), dtype=np.float32)
    )
    attn_wm_to_paths: np.ndarray | None = None
    mem_delta_logit: np.ndarray | None = None


def phystt_wm_rsi_schedule(n_target_shots: int, cfg: PhysTTWMConfig) -> dict[str, Any]:
    """Sample-adaptive RSI schedule (`r_b1 = 0`, `r_b2: 6 -> 24`, annealed WD/L2/dropout)."""
    n_eff = max(0, int(n_target_shots))
    r2_max = max(1, int(cfg.lora_rank))
    r2_min = max(1, min(r2_max, int(cfg.lora_rank_b2_min)))

    if not cfg.use_log_capacity_scaling:
        return {
            "s": 0.0,
            "r_b1": 0,
            "r_b2": r2_min if cfg.use_slow_lora else 0,
            "pos_cap": float(cfg.slow_res_pos_cap_min),
            "neg_cap": float(cfg.slow_res_neg_cap_min),
            "weight_decay": float(cfg.refit_weight_decay),
            "l2_anchor": float(cfg.refit_l2_anchor),
            "dropout": float(cfg.slow_dropout_max),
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
    neg_cap = float(cfg.slow_res_neg_cap_min) + s * float(cfg.slow_res_neg_cap - cfg.slow_res_neg_cap_min)
    wd = float(cfg.refit_weight_decay) + s * float(cfg.refit_weight_decay_min - cfg.refit_weight_decay)
    anc = float(cfg.refit_l2_anchor) + s * float(cfg.refit_l2_anchor_min - cfg.refit_l2_anchor)
    drop = float(cfg.slow_dropout_max) + s * float(cfg.slow_dropout_min - cfg.slow_dropout_max)
    ep = round(float(cfg.refit_epochs) + s * float(cfg.refit_epochs_max - cfg.refit_epochs))
    mw = round(
        float(cfg.refit_max_target_windows)
        + s * float(cfg.refit_max_target_windows_max - cfg.refit_max_target_windows)
    )
    return {
        "s": float(s),
        "r_b1": 0,
        "r_b2": max(1, min(r2_max, r_b2)) if cfg.use_slow_lora else 0,
        "pos_cap": max(0.5, float(pos_cap)),
        "neg_cap": max(1.0, float(neg_cap)),
        "weight_decay": max(1e-4, float(wd)),
        "l2_anchor": max(0.0, float(anc)),
        "dropout": float(np.clip(drop, 0.0, 0.5)),
        "epochs": max(1, ep),
        "max_windows": max(256, mw),
    }


# ---------------------------------------------------------------------------
# WorldModelHead (23-Channel H-ms Dynamics + Heteroscedastic Uncertainty)
# ---------------------------------------------------------------------------


class WorldModelHead(nn.Module):
    """Predicts future `H`-ms 23-channel physical increments `dx_hat` & `log_var` from `Block-2`."""

    def __init__(self, cfg: PhysTTWMConfig) -> None:
        super().__init__()
        d_model = int(cfg.d_model)
        hid = max(64, int(cfg.wm_hidden))
        self.pred_clip = float(max(1.0, cfg.wm_pred_clip))
        self.log_var_min = float(cfg.world_log_var_min)
        self.log_var_max = float(cfg.world_log_var_max)
        self.lv_mid = 0.5 * (self.log_var_min + self.log_var_max)
        self.lv_half = max(0.5, 0.5 * (self.log_var_max - self.log_var_min))

        in_dim = N_TOKENS_V5 * d_model  # 6 * 64 = 384
        self.in_norm = RMSNorm(d_model)
        self.fc_in = nn.Linear(in_dim, hid)
        self.norm1 = RMSNorm(hid)
        self.fc_gate = nn.Linear(hid, 2 * hid)
        self.fc_proj = nn.Linear(hid, hid)
        self.norm2 = RMSNorm(hid)
        self.drop = nn.Dropout(float(cfg.dropout))
        self.dx_head = nn.Linear(hid, N_WM_CHANNELS)
        self.log_var_head = nn.Linear(hid, N_WM_CHANNELS)
        with torch.no_grad():
            self.dx_head.weight.mul_(0.25)
            self.dx_head.bias.zero_()
            self.log_var_head.weight.mul_(0.10)
            self.log_var_head.bias.fill_(-0.5)

    def forward(self, h2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(dx_hat, log_var)` of shape `(B, L, 23)`."""
        bsz, seq_len, n_tok, dim = h2.shape
        hn = self.in_norm(h2).reshape(bsz, seq_len, n_tok * dim)
        z = F.silu(self.norm1(self.fc_in(hn)))
        g, v = self.fc_gate(z).chunk(2, dim=-1)
        proj = self.fc_proj(F.silu(g) * v)
        if self.training and self.drop.p > 0.0:
            proj = self.drop(proj)
        z = self.norm2(z + proj)

        dx_raw = self.dx_head(z)
        dx_hat = self.pred_clip * torch.tanh(dx_raw / self.pred_clip)

        log_var = self.lv_mid + self.lv_half * torch.tanh(self.log_var_head(z) / self.lv_half)
        return dx_hat, log_var


def compute_world_model_loss(
    dx_hat: torch.Tensor,
    log_var: torch.Tensor,
    dx_target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    huber_delta: float = 1.0,
    log_var_min: float = -4.0,
    step_weights: torch.Tensor | None = None,
    check_empty: bool = True,
) -> torch.Tensor:
    """Masked 23-channel heteroscedastic Huber loss (computed strictly where `valid_mask > 0`).

    Shifts `0.5 * (log_var - log_var_min) >= 0` so per-element loss is strictly non-negative
    while preserving exact gradients wrt `dx_hat` and `log_var`.
    """
    m = valid_mask.float().clamp(0.0, 1.0)
    if step_weights is not None:
        sw = step_weights.float()
        while sw.ndim < m.ndim:
            sw = sw.unsqueeze(-1)
        m = m * sw
    denom = m.sum()
    if check_empty and float(denom.detach().item()) <= 0.0:
        return dx_hat.sum() * 0.0

    dx_f = dx_hat.float()
    tgt_f = dx_target.float()
    lv_f = log_var.float()
    huber = F.huber_loss(dx_f, tgt_f, delta=float(max(0.05, huber_delta)), reduction="none")
    inv_var = torch.exp(-lv_f)
    elem = inv_var * huber + 0.5 * (lv_f - float(log_var_min))
    return (elem * m).sum() / denom.clamp_min(1.0)


# ---------------------------------------------------------------------------
# Module B: [WM-RES] 7th Attention Token Cross-Pathway Fusion
# ---------------------------------------------------------------------------


class WMResidualTokenCrossAttn(nn.Module):
    """Encodes causal 23-ch residual into a 7th `[WM-RES]` token and cross-attends to `[P1..P5, T6]`."""

    def __init__(self, cfg: PhysTTWMConfig) -> None:
        super().__init__()
        d_model = int(cfg.d_model)
        n_heads = max(1, min(int(cfg.wm_res_attn_heads), d_model))
        while d_model % n_heads != 0 and n_heads > 1:
            n_heads -= 1
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        # Features: [asinh(e_signed_norm)(23), log1p(e_abs_norm)(23), group_scores(5), log1p(energy)(1)] -> 52
        in_dim = 2 * N_WM_CHANNELS + N_WM_GROUPS + 1
        self.in_norm = RMSNorm(in_dim)
        self.tok_proj = nn.Linear(in_dim, d_model)
        self.q_norm = RMSNorm(d_model)
        self.kv_norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model)
        self.ff_norm = RMSNorm(d_model)
        self.ff_w12 = nn.Linear(d_model, 2 * d_model)
        self.ff_w3 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(float(cfg.dropout))

    def forward(
        self,
        h_tokens6: torch.Tensor,   # (B, L, 6, d_model)
        res_vec: torch.Tensor,     # (B, L, 52)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(h_wm_fused: (B, L, d), attn_wm_to_paths: (B, L, 6))` strictly pointwise in `t`."""
        bsz, seq_len, n_tok, dim = h_tokens6.shape
        tok_wm = F.silu(self.tok_proj(self.in_norm(res_vec)))

        qn = self.q_norm(tok_wm)
        kvn = self.kv_norm(h_tokens6)
        q = self.q_proj(qn).view(bsz, seq_len, 1, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        k = self.k_proj(kvn).view(bsz, seq_len, n_tok, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        v = self.v_proj(kvn).view(bsz, seq_len, n_tok, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).squeeze(-2).reshape(bsz, seq_len, dim)
        h_wm = tok_wm + self.o_proj(ctx)
        if self.training and self.drop.p > 0.0:
            h_wm = self.drop(h_wm)

        g, val = self.ff_w12(self.ff_norm(h_wm)).chunk(2, dim=-1)
        h_wm = h_wm + self.ff_w3(F.silu(g) * val)
        attn_6 = attn.float().mean(dim=2).squeeze(-2)
        return h_wm, attn_6


# ---------------------------------------------------------------------------
# Module C: TabR-Style Strictly Causal Historical Memory Cross-Attention
# ---------------------------------------------------------------------------


class CausalMemoryCrossAttn(nn.Module):
    """TabR-style 1-layer causal cross-attention over revealed shot prototypes `M_{<k}`."""

    def __init__(self, cfg: PhysTTWMConfig) -> None:
        super().__init__()
        d_pool = 3 * int(cfg.d_model)
        d_proj = max(16, int(cfg.mem_proj_dim))
        self.mem_res_cap = float(max(0.5, cfg.mem_res_cap))
        self.q_norm = RMSNorm(d_pool)
        self.k_norm = RMSNorm(d_pool)
        self.q_proj = nn.Linear(d_pool, d_proj, bias=False)
        self.k_proj = nn.Linear(d_pool, d_proj, bias=False)
        self.v_proj = nn.Linear(d_pool, d_proj)
        self.temp_raw = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.recency_raw = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
        self.out_norm = RMSNorm(d_proj + 3)
        self.out_proj = nn.Linear(d_proj + 3, 3)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.q_norm.weight)
        nn.init.ones_(self.k_norm.weight)
        nn.init.kaiming_uniform_(self.q_proj.weight, a=math.sqrt(5.0))
        nn.init.kaiming_uniform_(self.k_proj.weight, a=math.sqrt(5.0))
        nn.init.kaiming_uniform_(self.v_proj.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.v_proj.bias)
        with torch.no_grad():
            self.temp_raw.fill_(1.0)
            self.recency_raw.fill_(-1.5)
        nn.init.ones_(self.out_norm.weight)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        h_pool_q: torch.Tensor,
        mem_bank_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        *,
        query_shot_ranks: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        """Return strictly causal memory residual logits `(B, L, 3)` (`0.0` when memory empty)."""
        bsz, seq_len, _ = h_pool_q.shape
        if mem_bank_tensors is None:
            return torch.zeros((bsz, seq_len, 3), dtype=h_pool_q.dtype, device=h_pool_q.device)
        mem_keys, mem_meta, mem_ranks = mem_bank_tensors
        if mem_keys.numel() == 0:
            return torch.zeros((bsz, seq_len, 3), dtype=h_pool_q.dtype, device=h_pool_q.device)

        dt = h_pool_q.dtype
        mk = mem_keys.to(device=h_pool_q.device, dtype=dt)
        mm = mem_meta.to(device=h_pool_q.device, dtype=dt)
        mr = mem_ranks.to(device=h_pool_q.device)

        q = F.normalize(self.q_proj(self.q_norm(h_pool_q)), dim=-1)
        kn = self.k_norm(mk)
        k = F.normalize(self.k_proj(kn), dim=-1)
        temp = F.softplus(self.temp_raw.to(dtype=dt)) + 0.5
        logits = torch.einsum("blp,mp->blm", q, k) * temp

        if query_shot_ranks is not None:
            if isinstance(query_shot_ranks, int):
                qr = torch.full((bsz,), query_shot_ranks, device=h_pool_q.device, dtype=mr.dtype)
            else:
                qr = query_shot_ranks.to(device=h_pool_q.device, dtype=mr.dtype)
            delta_r = (qr[:, None] - mr[None, :]).float()
            valid = qr[:, None] > mr[None, :]
            decay = F.softplus(self.recency_raw.to(dtype=dt)) * torch.log1p(delta_r.clamp_min(0.0)).to(dtype=dt)
            logits = logits - decay[:, None, :]
            has_any = valid.any(dim=-1)
            safe_valid = torch.where(has_any[:, None], valid, torch.ones_like(valid))
            logits = logits.masked_fill(~safe_valid[:, None, :], -1e4)
            attn = F.softmax(logits, dim=-1) * has_any.to(dtype=dt)[:, None, None]
        else:
            attn = F.softmax(logits, dim=-1)

        v_feat = torch.cat([F.silu(self.v_proj(kn)), mm], dim=-1)
        ctx = torch.einsum("blm,mv->blv", attn, v_feat)
        delta_z = self.mem_res_cap * torch.tanh(self.out_proj(self.out_norm(ctx)) / self.mem_res_cap)
        if query_shot_ranks is not None and isinstance(query_shot_ranks, torch.Tensor):
            has_any_b = (query_shot_ranks.to(device=h_pool_q.device, dtype=mr.dtype)[:, None] > mr[None, :]).any(dim=-1)
            delta_z = delta_z * has_any_b.to(dtype=dt)[:, None, None]
        return delta_z


# ---------------------------------------------------------------------------
# DisruptionWMHead (Base + Slow Inter + [WM-RES] + CausalMemoryCrossAttn)
# ---------------------------------------------------------------------------


N_SHOT_MIL_IN_DIM: int = N_FEATURES_V5 + 3 + N_WM_CHANNELS  # 65 + 3 + 23 = 91


class ShotMILCausalTransformerAdapter(nn.Module):
    """End-to-end strictly causal sequence Transformer (`~162k` params) for EAST Shot-MIL adaptation.

    - Inputs: raw `(X_65, fm_3, wm_excess_23)` (`D = 91`; `wm_excess_23` is identically 0 in `M2`).
    - Fold-strict robust normalization `(rob_med, rob_iqr)` + 8-bin piecewise-linear `PLE` (`ple_knots`).
    - Multi-scale causal dilated DS-Convs (`k=5, dil ∈ {1, 3, 9}`, left zero-pad)
      + chunked local sliding-window causal self-attention (`d=96, heads=4, window=32`, chunk `192+31` overlap)
      + SwiGLU FFN + zero-initialized residual output (`5.5 * tanh(z / 5.5)`).
    """

    def __init__(self, cfg: PhysTTWMConfig) -> None:
        super().__init__()
        self.d_in = N_SHOT_MIL_IN_DIM
        self.n_bins = max(4, int(cfg.shot_mil_n_bins))
        self.dim_per_feat = max(2, int(cfg.shot_mil_dim_per_feat))
        self.d_model = int(cfg.shot_mil_d_model)
        n_heads = max(1, min(int(cfg.shot_mil_n_heads), self.d_model))
        while self.d_model % n_heads != 0 and n_heads > 1:
            n_heads -= 1
        self.n_heads = n_heads
        self.head_dim = self.d_model // self.n_heads
        self.window_len = max(4, int(cfg.shot_mil_window))
        self.chunk_len = max(self.window_len + 8, int(cfg.shot_mil_chunk_len))
        self.dilations = tuple(int(d) for d in cfg.shot_mil_dilations)
        self.kernel_size = max(3, int(cfg.shot_mil_kernel_size))
        self.res_cap = max(1.0, float(cfg.shot_mil_res_cap))

        knots_1d = torch.linspace(-3.0, 3.0, self.n_bins + 1, dtype=torch.float32)
        knots_init = knots_1d.unsqueeze(0).repeat(self.d_in, 1)
        self.rob_med = nn.Parameter(torch.zeros(self.d_in, dtype=torch.float32), requires_grad=False)
        self.rob_iqr = nn.Parameter(torch.ones(self.d_in, dtype=torch.float32), requires_grad=False)
        self.ple_knots = nn.Parameter(knots_init, requires_grad=False)
        self.register_buffer("default_knots_ref", knots_init.clone())

        # Per-channel [x_norm(1), ple_8(8)] -> dim_per_feat=4 via grouped conv1d (groups=91)
        feat_ch_in = 1 + self.n_bins
        self.feat_w = nn.Parameter(torch.empty(self.d_in * self.dim_per_feat, feat_ch_in, 1))
        self.feat_b = nn.Parameter(torch.zeros(self.d_in * self.dim_per_feat))

        emb_flat_dim = self.d_in * self.dim_per_feat
        self.in_norm = RMSNorm(emb_flat_dim)
        self.in_proj = nn.Linear(emb_flat_dim, self.d_model)

        self.conv_norms = nn.ModuleList([RMSNorm(self.d_model) for _ in self.dilations])
        self.conv_dws = nn.ModuleList(
            [
                nn.Conv1d(
                    self.d_model,
                    self.d_model,
                    kernel_size=self.kernel_size,
                    groups=self.d_model,
                    padding=0,
                    bias=True,
                )
                for _ in self.dilations
            ]
        )
        self.conv_pws = nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in self.dilations])

        self.attn_norm = RMSNorm(self.d_model)
        self.attn_qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.attn_out = nn.Linear(self.d_model, self.d_model)

        self.ff_norm = RMSNorm(self.d_model)
        self.ff_w12 = nn.Linear(self.d_model, 2 * 2 * self.d_model)
        self.ff_w3 = nn.Linear(2 * self.d_model, self.d_model)

        self.out_norm = RMSNorm(self.d_model)
        self.out_proj = nn.Linear(self.d_model, 1)
        self.drop = nn.Dropout(float(cfg.shot_mil_dropout))
        self._local_mask_cache: dict[tuple[int, str], torch.Tensor] = {}
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.rob_med.zero_()
            self.rob_iqr.fill_(1.0)
            self.ple_knots.copy_(self.default_knots_ref.to(self.ple_knots.device))
        nn.init.kaiming_uniform_(self.feat_w, a=math.sqrt(5.0))
        nn.init.zeros_(self.feat_b)
        nn.init.ones_(self.in_norm.weight)
        nn.init.kaiming_uniform_(self.in_proj.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.in_proj.bias)
        for nm, dw, pw in zip(self.conv_norms, self.conv_dws, self.conv_pws):
            nn.init.ones_(nm.weight)
            nn.init.kaiming_uniform_(dw.weight, a=math.sqrt(5.0))
            if dw.bias is not None:
                nn.init.zeros_(dw.bias)
            nn.init.kaiming_uniform_(pw.weight, a=math.sqrt(5.0))
            nn.init.zeros_(pw.bias)
        nn.init.ones_(self.attn_norm.weight)
        nn.init.kaiming_uniform_(self.attn_qkv.weight, a=math.sqrt(5.0))
        nn.init.kaiming_uniform_(self.attn_out.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.attn_out.bias)
        nn.init.ones_(self.ff_norm.weight)
        nn.init.kaiming_uniform_(self.ff_w12.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.ff_w12.bias)
        nn.init.kaiming_uniform_(self.ff_w3.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.ff_w3.bias)
        nn.init.ones_(self.out_norm.weight)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def fit_norm_and_knots(self, x_raw_tr: torch.Tensor, *, active_dim: int | None = None) -> None:
        """Fit robust `(med, iqr)` and monotonic quantile `ple_knots` strictly on fold-train data."""
        if x_raw_tr.numel() < 4 * self.d_in:
            return
        act = self.d_in if active_dim is None else max(1, min(self.d_in, int(active_dim)))
        with torch.no_grad():
            vals = torch.nan_to_num(x_raw_tr.reshape(-1, self.d_in).float(), nan=0.0, posinf=12.0, neginf=-12.0)
            med = torch.median(vals, dim=0).values
            q75 = torch.quantile(vals, 0.75, dim=0)
            q25 = torch.quantile(vals, 0.25, dim=0)
            iqr = q75 - q25
            iqr = torch.where(iqr > 1e-4, iqr, torch.ones_like(iqr)).clamp_min(1e-2)
            x_n = ((vals - med[None, :]) / iqr[None, :]).clamp(-8.0, 8.0)

            qs = torch.linspace(0.02, 0.98, self.n_bins + 1, device=vals.device, dtype=torch.float32)
            q_mat = torch.quantile(x_n, qs, dim=0).T.contiguous()
            q_np = q_mat.detach().cpu().numpy().astype(np.float32)
            for fi in range(self.d_in):
                for b in range(1, self.n_bins + 1):
                    q_np[fi, b] = max(q_np[fi, b], q_np[fi, b - 1] + 1e-3)
            if act < self.d_in:
                med[act:] = 0.0
                iqr[act:] = 1.0
                q_np[act:, :] = self.default_knots_ref.detach().cpu().numpy().astype(np.float32)[act:, :]
            self.rob_med.copy_(med.to(self.rob_med.device))
            self.rob_iqr.copy_(iqr.to(self.rob_iqr.device))
            self.ple_knots.copy_(torch.from_numpy(q_np).to(self.ple_knots.device))

    def _get_local_causal_mask(self, length: int, device: torch.device) -> torch.Tensor:
        key = (int(length), str(device))
        m = self._local_mask_cache.get(key)
        if m is None:
            idx = torch.arange(length, device=device)
            diff = idx[:, None] - idx[None, :]
            allowed = (diff >= 0) & (diff < self.window_len)
            m = torch.zeros((length, length), dtype=torch.float32, device=device).masked_fill(~allowed, -1e4)
            if len(self._local_mask_cache) < 32:
                self._local_mask_cache[key] = m
        return m

    def _local_window_attn(self, h: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = h.shape
        hn = self.attn_norm(h)
        qkv = self.attn_qkv(hn).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # (B, H, L, hd)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        mask = self._get_local_causal_mask(seq_len, h.device).to(dtype=q.dtype)
        ctx = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=(self.drop.p if self.training else 0.0),
        )
        ctx = ctx.permute(0, 2, 1, 3).reshape(bsz, seq_len, dim)
        out = self.attn_out(ctx)
        if self.training and self.drop.p > 0.0:
            out = self.drop(out)
        return h + out

    def forward(self, x_raw: torch.Tensor, *, active_dim: int | None = None) -> torch.Tensor:
        """Return strictly causal residual logit `(B, L)` bounded in `[-res_cap, +res_cap]`."""
        bsz, seq_len, _ = x_raw.shape
        if seq_len == 0:
            return torch.zeros((bsz, 0), dtype=x_raw.dtype, device=x_raw.device)
        dt = x_raw.dtype
        med = self.rob_med.to(dtype=dt)[None, None, :]
        iqr = self.rob_iqr.to(dtype=dt).clamp_min(1e-2)[None, None, :]
        x_n = ((x_raw - med) / iqr).clamp(-8.0, 8.0)

        kn = self.ple_knots.to(dtype=dt)
        k_lo = kn[:, :-1][None, None, :, :]
        k_w = (kn[:, 1:] - kn[:, :-1]).clamp_min(1e-3)[None, None, :, :]
        ple = ((x_n.unsqueeze(-1) - k_lo) / k_w).clamp(0.0, 1.0) - 0.5  # (B, L, 91, 8)

        feat_in = torch.cat([x_n.unsqueeze(-1), ple], dim=-1)  # (B, L, 91, 9)
        feat_c = feat_in.reshape(bsz * seq_len, self.d_in * (1 + self.n_bins), 1)
        emb = F.silu(
            F.conv1d(feat_c, self.feat_w.to(dtype=dt), self.feat_b.to(dtype=dt), groups=self.d_in)
        ).reshape(bsz, seq_len, self.d_in * self.dim_per_feat)
        if active_dim is not None and active_dim < self.d_in:
            act_c = max(1, int(active_dim)) * self.dim_per_feat
            emb = torch.cat([emb[:, :, :act_c], emb.new_zeros((bsz, seq_len, emb.shape[-1] - act_c))], dim=-1)

        h = F.silu(self.in_proj(self.in_norm(emb)))  # (B, L, d_model)
        if self.training and self.drop.p > 0.0:
            h = self.drop(h)

        # Multi-scale causal dilated DS-Conv blocks (left zero-padding only -> exact prefix causality)
        for dil, nm, dw, pw in zip(self.dilations, self.conv_norms, self.conv_dws, self.conv_pws):
            pad_l = (self.kernel_size - 1) * dil
            ht = nm(h).transpose(1, 2)  # (B, d, L)
            if pad_l > 0:
                ht = F.pad(ht, (pad_l, 0), mode="constant", value=0.0)
            y_dw = F.conv1d(
                ht,
                dw.weight.to(dtype=dt),
                None if dw.bias is None else dw.bias.to(dtype=dt),
                dilation=dil,
                groups=self.d_model,
            ).transpose(1, 2)
            y_pw = pw(F.silu(y_dw))
            if self.training and self.drop.p > 0.0:
                y_pw = self.drop(y_pw)
            h = h + y_pw

        # Sliding-window causal attention: exact O(T * W) chunked at inference (`seq_len > chunk_len`)
        if seq_len <= self.chunk_len or self.training:
            h = self._local_window_attn(h)
        else:
            overlap = self.window_len - 1
            step = max(1, self.chunk_len - overlap)
            parts: list[torch.Tensor] = []
            pos = 0
            while pos < seq_len:
                lo = max(0, pos - overlap)
                hi = min(seq_len, pos + step)
                hc = self._local_window_attn(h[:, lo:hi, :])
                parts.append(hc[:, pos - lo :, :])
                pos = hi
            h = torch.cat(parts, dim=1)

        fg, fv = self.ff_w12(self.ff_norm(h)).chunk(2, dim=-1)
        ff_out = self.ff_w3(F.silu(fg) * fv)
        if self.training and self.drop.p > 0.0:
            ff_out = self.drop(ff_out)
        h = h + ff_out

        raw = self.out_proj(self.out_norm(h)).squeeze(-1)
        return self.res_cap * torch.tanh(raw / self.res_cap)


# ---------------------------------------------------------------------------
# Unified Step-Level Tri-View Pure-Transformer Slow Adapters (`v5`)
# ---------------------------------------------------------------------------

N_TRIVIEW_M2_DIM: int = N_FEATURES_V5 + 3 + N_TEMP_CTX_DIM + N_PATHWAYS + N_THEOREM_GROUPS + 1 + 3  # 105
N_TRIVIEW_M3_DIM: int = N_TRIVIEW_M2_DIM + N_WM_GROUPS  # 110


def _ip_band_to_onehot(ip_band: str | np.ndarray, n_steps: int) -> np.ndarray:
    if isinstance(ip_band, np.ndarray):
        arr = np.asarray(ip_band, dtype=np.float32)
        if arr.shape == (n_steps, 3):
            return arr
        raise ValueError(f"Causal ip_band array must have shape ({n_steps}, 3), got {arr.shape}")
    oh = np.zeros((n_steps, 3), dtype=np.float32)
    b = str(ip_band).lower()
    if b in ("neutral", "none", "unobserved"):
        return oh
    idx = 0 if b == "low" else (1 if b == "mid" else 2)
    oh[:, idx] = 1.0
    return oh


def _build_triview_features(
    X: np.ndarray,
    fm: np.ndarray,
    p_mod: np.ndarray,
    thm_contrib: np.ndarray,
    source_core: np.ndarray,
    ip_band: str,
    *,
    tc_precomp: np.ndarray | None = None,
    group_scores: np.ndarray | None = None,
    include_wm_groups: bool = False,
) -> np.ndarray:
    """Assemble strictly causal `D=105` (`M2`) or `D=110` (`M3`, +5 physical WM groups) features."""
    n = len(X)
    if n == 0:
        dim = N_TRIVIEW_M3_DIM if include_wm_groups else N_TRIVIEW_M2_DIM
        return np.empty((0, dim), dtype=np.float32)
    pl = np.asarray(p_mod, dtype=np.float32)
    z0 = np.asarray(source_core, dtype=np.float32)
    tc = (
        np.asarray(tc_precomp, dtype=np.float32)
        if tc_precomp is not None and len(tc_precomp) == n
        else compute_causal_temp_ctx_np(pl.astype(np.float64), z0.astype(np.float64)).astype(np.float32)
    )
    th = (
        np.asarray(thm_contrib, dtype=np.float32)
        if len(thm_contrib) == n
        else np.zeros((n, N_THEOREM_GROUPS), dtype=np.float32)
    )
    ib_oh = _ip_band_to_onehot(ip_band, n)
    parts = [
        np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0),
        np.asarray(fm, dtype=np.float32),
        tc,
        pl,
        th,
        z0[:, None],
        ib_oh,
    ]
    if include_wm_groups:
        grp = (
            np.asarray(group_scores, dtype=np.float32)
            if group_scores is not None and len(group_scores) == n
            else np.zeros((n, N_WM_GROUPS), dtype=np.float32)
        )
        parts.append(grp)
    return np.concatenate(parts, axis=1).astype(np.float32, copy=False)


class CausalTransformerV2(nn.Module):
    """View A: Multi-Scale Dilated Causal Conv (`d={1,3,9}`) + Sliding-Window Causal MHSA (`W=32`)."""

    def __init__(
        self,
        d_in: int,
        med: np.ndarray,
        iqr: np.ndarray,
        knots: np.ndarray,
        d_model: int = 96,
        n_heads: int = 4,
        dropout: float = 0.25,
        window_len: int = 32,
        conv_dilations: tuple[int, int, int] = (1, 3, 9),
    ) -> None:
        super().__init__()
        self.window_len = max(2, int(window_len))
        d1, d2, d3 = (max(1, int(conv_dilations[0])), max(1, int(conv_dilations[1])), max(1, int(conv_dilations[2])))
        self.conv_dilations = (d1, d2, d3)
        self.register_buffer("med", torch.tensor(med, dtype=torch.float32))
        self.register_buffer("iqr", torch.tensor(iqr, dtype=torch.float32))
        self.register_buffer("k_lo", torch.tensor(knots[:, :-1], dtype=torch.float32))
        self.register_buffer("k_w", torch.tensor(np.maximum(knots[:, 1:] - knots[:, :-1], 1e-3), dtype=torch.float32))
        d_feat = d_in * knots.shape[1]
        self.feat_scale = nn.Parameter(torch.ones(d_feat))
        self.in_proj = nn.Sequential(nn.Linear(d_feat, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dropout))
        self.c1 = nn.Conv1d(d_model, d_model, kernel_size=5, dilation=d1, groups=d_model)
        self.c2 = nn.Conv1d(d_model, d_model, kernel_size=5, dilation=d2, groups=d_model)
        self.c3 = nn.Conv1d(d_model, d_model, kernel_size=5, dilation=d3, groups=d_model)
        self.mix = nn.Sequential(nn.Linear(d_model * 3, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dropout))
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def _cc(x_ct: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        return conv(F.pad(x_ct, ((conv.kernel_size[0] - 1) * conv.dilation[0], 0)))

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.med) / self.iqr
        xs = z / torch.sqrt(1.0 + (z / 3.0).pow(2))
        ple = ((xs.unsqueeze(-1) - self.k_lo) / self.k_w).clamp(0.0, 1.0) - 0.5
        f = torch.cat([xs.unsqueeze(-1), ple], dim=-1).reshape(x.shape[0], x.shape[1], -1) * self.feat_scale
        T = x.shape[1]
        if not self.training:
            # Fixed 64-step eval chunking ensures prefix truncation bit-stability on cuBLAS SGEMM
            pad = (-T) % 64
            fp = F.pad(f, (0, 0, 0, pad)) if pad else f
            h = torch.cat([self.in_proj(fp[:, i : i + 64, :]) for i in range(0, fp.shape[1], 64)], dim=1)[:, :T]
        else:
            h = self.in_proj(f)
        ht = h.transpose(1, 2)
        h = h + self.mix(
            torch.cat([self._cc(ht, self.c1), self._cc(ht, self.c2), self._cc(ht, self.c3)], dim=1).transpose(1, 2)
        )
        h_n = self.norm1(h)
        w_len = int(getattr(self, "window_len", 32))
        chunk_step = max(224, w_len * 2)
        if self.training and T <= max(256, chunk_step):
            ii = torch.arange(T, device=h.device)
            allow = (ii[:, None] >= ii[None, :]) & ((ii[:, None] - ii[None, :]) < w_len)
            ao, _ = self.attn(h_n, h_n, h_n, attn_mask=torch.where(allow, 0.0, float("-inf")), need_weights=False)
            h = h + ao
        else:
            chunks = []
            for s0 in range(0, T, chunk_step):
                s1 = min(T, s0 + chunk_step)
                c0 = max(0, s0 - (w_len - 1))
                sub = h_n[:, c0:s1, :]
                L = sub.shape[1]
                ii = torch.arange(L, device=h.device)
                allow = (ii[:, None] >= ii[None, :]) & ((ii[:, None] - ii[None, :]) < w_len)
                ao, _ = self.attn(sub, sub, sub, attn_mask=torch.where(allow, 0.0, float("-inf")), need_weights=False)
                chunks.append(ao[:, (s0 - c0) :, :])
            h = h + torch.cat(chunks, dim=1)
        h = h + self.ffn(self.norm2(h))
        return 10.0 * torch.tanh(self.head(self.out_norm(h)).squeeze(-1) / 10.0)


class FTGroupTransformerV2(nn.Module):
    """View B: 10-Token (`M2`, D=105) or 11-Token (`M3`, D=110) Cross-Physics-Group MHSA + Causal Conv."""

    GROUP_SLICES: tuple[tuple[int, int], ...] = (
        (0, 12),    # P1 Current & Resistive Collapse
        (12, 24),   # P2 VDE & Equilibrium Runaway
        (24, 32),   # P3 MHD Tearing & Mode Locking
        (32, 42),   # P4 Radiation & Core Hollowing
        (42, 51),   # P5 Density, Safety & Coherence
        (51, 65),   # V2 3rd-tokamak invariant features
        (65, 68),   # Fault masks
        (68, 80),   # Causal pathway temp_ctx (1)
        (80, 92),   # Causal pathway+global temp_ctx (2)
        (92, 105),  # J-TEXT pathways + theorems + z0 + ip_band
    )

    def __init__(
        self,
        d_in: int,
        med: np.ndarray,
        iqr: np.ndarray,
        knots: np.ndarray,
        d_tok: int = 48,
        n_heads: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.register_buffer("med", torch.tensor(med, dtype=torch.float32))
        self.register_buffer("iqr", torch.tensor(iqr, dtype=torch.float32))
        self.register_buffer("k_lo", torch.tensor(knots[:, :-1], dtype=torch.float32))
        self.register_buffer("k_w", torch.tensor(np.maximum(knots[:, 1:] - knots[:, :-1], 1e-3), dtype=torch.float32))
        self.group_slices = list(self.GROUP_SLICES) + ([(105, int(d_in))] if int(d_in) > 105 else [])
        n_b1 = knots.shape[1]
        self.tokenizers = nn.ModuleList(
            [nn.Sequential(nn.Linear((b - a) * n_b1, d_tok), nn.LayerNorm(d_tok), nn.SiLU()) for a, b in self.group_slices]
        )
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, d_tok))
        self.pos_emb = nn.Parameter(torch.randn(1, len(self.group_slices) + 1, d_tok) * 0.02)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_tok,
                nhead=n_heads,
                dim_feedforward=d_tok * 3,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.t_norm = nn.LayerNorm(d_tok * 2)
        self.c1 = nn.Conv1d(d_tok * 2, d_tok * 2, kernel_size=5, dilation=1, groups=d_tok * 2)
        self.c2 = nn.Conv1d(d_tok * 2, d_tok * 2, kernel_size=5, dilation=4, groups=d_tok * 2)
        self.t_mix = nn.Sequential(
            nn.Linear(d_tok * 4, d_tok * 2), nn.LayerNorm(d_tok * 2), nn.SiLU(), nn.Dropout(dropout)
        )
        self.head = nn.Linear(d_tok * 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def _cc(x_ct: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        return conv(F.pad(x_ct, ((conv.kernel_size[0] - 1) * conv.dilation[0], 0)))

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        z = (x - self.med) / self.iqr
        xs = z / torch.sqrt(1.0 + (z / 3.0).pow(2))
        ple = ((xs.unsqueeze(-1) - self.k_lo) / self.k_w).clamp(0.0, 1.0) - 0.5
        f_all = torch.cat([xs.unsqueeze(-1), ple], dim=-1).reshape(B * T, x.shape[2], -1)
        BT = B * T
        chunk_bt = 8192 if self.training else 256
        pad = (-BT) % chunk_bt if (not self.training and BT > 0) else 0
        f_run = F.pad(f_all, (0, 0, 0, 0, 0, pad)) if pad else f_all
        pooled_chunks = []
        for i0 in range(0, f_run.shape[0], chunk_bt):
            fa = f_run[i0 : i0 + chunk_bt]
            nc = fa.shape[0]
            toks = [tok_fn(fa[:, a:b, :].reshape(nc, -1)) for (a, b), tok_fn in zip(self.group_slices, self.tokenizers)]
            seq = torch.cat([self.cls_tok.expand(nc, -1, -1), torch.stack(toks, dim=1)], dim=1) + self.pos_emb
            out = self.enc(seq)
            pooled_chunks.append(torch.cat([out[:, 0, :], out[:, 1:, :].mean(dim=1)], dim=-1))
        pooled = torch.cat(pooled_chunks, dim=0)[:BT].reshape(B, T, -1)
        ht = self.t_norm(pooled).transpose(1, 2)
        pooled = pooled + self.t_mix(torch.cat([self._cc(ht, self.c1), self._cc(ht, self.c2)], dim=1).transpose(1, 2))
        return 10.0 * torch.tanh(self.head(pooled).squeeze(-1) / 10.0)


class RealMLPPLEV2(nn.Module):
    """View C: BatchEnsemble (`K=8`) pointwise sharp PLE MLP."""

    def __init__(
        self,
        d_in: int,
        med: np.ndarray,
        iqr: np.ndarray,
        knots: np.ndarray,
        k: int = 8,
        d_hid: int = 160,
        dropout: float = 0.28,
    ) -> None:
        super().__init__()
        self.register_buffer("med", torch.tensor(med, dtype=torch.float32))
        self.register_buffer("iqr", torch.tensor(iqr, dtype=torch.float32))
        self.register_buffer("k_lo", torch.tensor(knots[:, :-1], dtype=torch.float32))
        self.register_buffer("k_w", torch.tensor(np.maximum(knots[:, 1:] - knots[:, :-1], 1e-3), dtype=torch.float32))
        d_feat = d_in * knots.shape[1]
        self.feat_scale = nn.Parameter(torch.ones(d_feat))
        self.in_w = nn.Linear(d_feat, d_hid)
        self.in_n = nn.LayerNorm(d_hid)
        self.r1 = nn.Parameter(torch.ones(k, d_hid) + 0.08 * torch.randn(k, d_hid))
        self.w1 = nn.Linear(d_hid, d_hid)
        self.s1 = nn.Parameter(torch.ones(k, d_hid) + 0.08 * torch.randn(k, d_hid))
        self.n1 = nn.LayerNorm(d_hid)
        self.r2 = nn.Parameter(torch.ones(k, d_hid) + 0.08 * torch.randn(k, d_hid))
        self.w2 = nn.Linear(d_hid, d_hid)
        self.s2 = nn.Parameter(torch.ones(k, d_hid) + 0.08 * torch.randn(k, d_hid))
        self.n2 = nn.LayerNorm(d_hid)
        self.head_w = nn.Parameter(torch.zeros(k, d_hid))
        self.head_b = nn.Parameter(torch.zeros(k))
        self.drop = dropout

    def _forward_core(self, f_bt: torch.Tensor) -> torch.Tensor:
        h0 = F.mish(self.in_n(self.in_w(f_bt)))
        h0 = F.dropout(h0, p=self.drop, training=self.training)
        h = h0.unsqueeze(1) + F.mish(self.n1(self.w1(h0.unsqueeze(1) * self.r1.unsqueeze(0)) * self.s1.unsqueeze(0)))
        h = F.dropout(h, p=self.drop, training=self.training)
        h = h + F.mish(self.n2(self.w2(h * self.r2.unsqueeze(0)) * self.s2.unsqueeze(0)))
        h = F.dropout(h, p=self.drop, training=self.training)
        lg = (h * self.head_w.unsqueeze(0)).sum(dim=-1) + self.head_b.unsqueeze(0)
        return 10.0 * torch.tanh(lg / 10.0)

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        z = (x - self.med) / self.iqr
        xs = z / torch.sqrt(1.0 + (z / 3.0).pow(2))
        ple = ((xs.unsqueeze(-1) - self.k_lo) / self.k_w).clamp(0.0, 1.0) - 0.5
        f = torch.cat([xs.unsqueeze(-1), ple], dim=-1).reshape(B * T, -1) * self.feat_scale
        if self.training or B * T == 0:
            return self._forward_core(f).reshape(B, T, -1)
        pad = (-(B * T)) % 64
        f_pad = F.pad(f, (0, 0, 0, pad)) if pad else f
        parts = [self._forward_core(f_pad[i : i + 64]) for i in range(0, f_pad.shape[0], 64)]
        return torch.cat(parts, dim=0)[: B * T].reshape(B, T, -1)


@dataclass
class _TriViewSlowRecord:
    shot_id: int
    rank: int
    is_disrupt: bool
    feat: np.ndarray     # (L, 105 or 110) float32
    y_step: np.ndarray   # (L,) float32
    st_w: np.ndarray     # (L,) float32
    z0: np.ndarray       # (L,) float32
    is_fp: bool = False


def _fit_triview_knots(recs: Sequence[_TriViewSlowRecord]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_cat = np.concatenate([r.feat[:: max(1, len(r.feat) // 16)] for r in recs], axis=0)
    med = np.median(x_cat, axis=0).astype(np.float32)
    iqr = np.maximum(np.quantile(x_cat, 0.75, axis=0) - np.quantile(x_cat, 0.25, axis=0), 0.25).astype(np.float32)
    zs = (x_cat - med) / iqr
    xs = zs / np.sqrt(1.0 + (zs / 3.0) ** 2)
    knots = np.quantile(xs, np.linspace(0.02, 0.98, 9), axis=0).T.astype(np.float32)
    for b in range(1, knots.shape[1]):
        knots[:, b] = np.maximum(knots[:, b], knots[:, b - 1] + 1e-3)
    return med, iqr, knots


def _weighted_quantile_np(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    if len(values) == 0:
        return 0.0
    order = np.argsort(values)
    v = np.asarray(values, dtype=np.float64)[order]
    w = np.maximum(np.asarray(weights, dtype=np.float64)[order], 1e-8)
    cw = np.cumsum(w)
    cw = cw / cw[-1]
    return float(np.interp(q, cw, v))


def _v1_rsi_schedule(n_target_shots: int, cfg: PhysTTWMConfig) -> dict[str, Any]:
    """Sample-adaptive `V1_clean` LoRA/head schedule (`r_b1 = 0`, `r_b2: 6 -> 24`)."""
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
            "dropout": float(cfg.slow_dropout_max),
            "epochs": int(cfg.refit_epochs),
            "max_windows": int(cfg.refit_max_target_windows),
        }
    n0 = max(0, int(cfg.v1_rsi_cap_n0))
    ns = max(1.0, float(cfg.v1_rsi_cap_ns))
    nmax = max(n0 + 1, int(cfg.v1_rsi_cap_nmax))
    s = 0.0 if n_eff <= n0 else float(np.clip(math.log1p(float(n_eff - n0) / ns) / max(math.log1p(float(nmax - n0) / ns), 1e-9), 0.0, 1.0))
    r_b2 = round(float(r2_min) + s * float(r2_max - r2_min))
    pos_cap = float(cfg.slow_res_pos_cap_min) + s * float(cfg.slow_res_pos_cap_max - cfg.slow_res_pos_cap_min)
    wd = float(cfg.refit_weight_decay) + s * float(cfg.refit_weight_decay_min - cfg.refit_weight_decay)
    anc = float(cfg.refit_l2_anchor) + s * float(cfg.refit_l2_anchor_min - cfg.refit_l2_anchor)
    drop = float(cfg.slow_dropout_max) + s * float(cfg.slow_dropout_min - cfg.slow_dropout_max)
    ep = round(float(cfg.refit_epochs) + s * float(cfg.refit_epochs_max - cfg.refit_epochs))
    mw = round(float(cfg.refit_max_target_windows) + s * float(cfg.refit_max_target_windows_max - cfg.refit_max_target_windows))
    return {
        "s": float(s),
        "r_b1": 0,
        "r_b2": max(1, min(r2_max, r_b2)) if cfg.use_slow_lora else 0,
        "pos_cap": max(0.5, float(pos_cap)),
        "neg_cap": max(1.0, float(cfg.slow_res_neg_cap)),
        "weight_decay": max(1e-4, float(wd)),
        "l2_anchor": max(0.0, float(anc)),
        "dropout": float(np.clip(drop, 0.0, 0.5)),
        "epochs": max(1, ep),
        "max_windows": max(256, mw),
    }


class DisruptionWMHead(nn.Module):
    """Multi-horizon disruption head with strictly causal 23-channel residual encoder."""

    def __init__(self, cfg: PhysTTWMConfig) -> None:
        super().__init__()
        d_model = int(cfg.d_model)
        self.d_model = d_model
        self.neural_logit_cap = float(max(0.5, cfg.neural_logit_cap))
        self.temp_ctx_logit_cap = float(max(0.25, cfg.temp_ctx_logit_cap))
        self.wm_scale_floor = float(max(0.10, cfg.wm_scale_floor))
        self.wm_res_neg_cap = float(max(0.0, cfg.wm_res_neg_cap))
        self.wm_res_pos_cap = float(max(0.25, cfg.wm_res_pos_cap))
        self.wm_sat_cap = float(max(0.5, cfg.wm_sat_cap))
        self.wm_persist_half_life_ms = float(max(1.0, cfg.wm_persist_half_life_ms))
        self.wm_group_quiet_thr = float(max(0.0, cfg.wm_group_quiet_thr))
        self.wm_res_top1_thr = float(max(0.2, cfg.wm_res_top1_thr))
        self.use_east_slow_plr = False
        self.use_east_slow_ms_ctx = False
        self.use_shot_mil = bool(cfg.use_shot_mil)
        self.stride_ms = int(cfg.stride)

        hw = torch.tensor((cfg.head_fls_weight, cfg.head_imm_weight, cfg.head_pre_weight), dtype=torch.float32)
        hw = hw / hw.sum().clamp_min(1e-6)
        self.register_buffer("horizon_weights", hw)
        self.register_buffer("regime_pair_idx", torch.tensor(REGIME_PAIR_FEATURE_INDICES_V6, dtype=torch.long))
        self.register_buffer("mono_signs", torch.tensor(MONOTONE_CONSTRAINTS_V5, dtype=torch.float32))
        self.register_buffer("wm_group_mat", _build_wm_group_matrix())
        self.register_buffer("wm_scale_quiet", torch.ones(N_WM_CHANNELS, dtype=torch.float32))
        self.register_buffer("wm_u_quiet_mean", torch.zeros(N_WM_CHANNELS, dtype=torch.float32))
        self.register_buffer("wm_energy_quiet_ref", torch.tensor(0.35, dtype=torch.float32))
        self.register_buffer("base_quiet_logit_ref", torch.tensor(-2.0, dtype=torch.float32))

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

        # --- Causal 23-Channel Physics Residual Precursor Encoder (Device-Invariant Non-Negative) ---
        # Features: [u_signed_persist(23), excess_c(23), group_scores(5), log1p(res_energy)(1)]
        self.use_wm_res_token_attn = bool(cfg.use_wm_res_token_attn)
        self.wm_res_token_attn = WMResidualTokenCrossAttn(cfg) if self.use_wm_res_token_attn else None
        self.wm_res_align_proj = nn.Linear(d_model, 1) if self.use_wm_res_token_attn else None
        if self.wm_res_align_proj is not None:
            with torch.no_grad():
                self.wm_res_align_proj.weight.mul_(0.10)
                self.wm_res_align_proj.bias.fill_(1.0)
        self._ewma_mat_cache: dict[tuple[int, int, str, str], torch.Tensor] = {}

        # Causal learned 23-channel non-negative weights (unlocked ONLY in M3 EAST slow head; 0.0 at Shot 0)
        self.slow_wm_ch_delta = nn.Parameter(torch.zeros(N_WM_CHANNELS))
        self.slow_wm_res_gain = nn.Parameter(torch.zeros(3))

        # --- Module C: TabR-Style Causal Historical Memory Cross-Attn (`head.slow_mem_attn.*`) ---
        self.use_causal_memory_attn = bool(cfg.use_causal_memory_attn)
        self.slow_mem_attn = CausalMemoryCrossAttn(cfg) if self.use_causal_memory_attn else None

        # --- ShotMILCausalTransformerAdapter (`head.slow_shot_mil.*`, exact 0.0 delta at Shot 0) ---
        self.slow_shot_mil = ShotMILCausalTransformerAdapter(cfg) if self.use_shot_mil else None

        # --- Inter-Shot Slow Head (`head.slow_*`, exact 0.0 delta at Shot #1) ---
        self.slow_mono_delta = nn.Parameter(torch.zeros(N_FEATURES_V5, int(cfg.n_spline_bins)))
        self.slow_path_w_delta = nn.Parameter(torch.zeros(N_PATHWAYS, 3, d_model))
        self.slow_path_b_delta = nn.Parameter(torch.zeros(N_PATHWAYS, 3))
        self.slow_global_w_delta = nn.Parameter(torch.zeros(3, 3 * d_model + N_TEMP_CTX_DIM))
        self.slow_global_b_delta = nn.Parameter(torch.zeros(3))
        self.slow_logit_bias = nn.Parameter(torch.zeros(1))
        self.slow_out_scale = nn.Parameter(torch.ones(1), requires_grad=False)

        self.spline_k = max(1, int(cfg.slow_spline_proj_dim))
        self.slow_int_dim = max(32, int(cfg.slow_int_dim))
        self.slow_pair_dim = max(8, int(cfg.slow_pair_dim))
        self.slow_int_ple_proj = nn.Parameter(torch.empty(N_FEATURES_V5, int(cfg.n_spline_bins), self.spline_k))

        int_in_dim = (
            3 * d_model
            + N_FEATURES_V5
            + N_FEATURES_V5 * self.spline_k
            + N_TEMP_CTX_DIM
            + N_PATHWAYS
            + N_THEOREM_GROUPS
            + N_PATHWAYS
        )
        self.slow_int_in_norm = RMSNorm(int_in_dim)
        self.slow_int_w12 = nn.Linear(int_in_dim, 2 * self.slow_int_dim)
        self.slow_int_norm2 = RMSNorm(self.slow_int_dim)
        self.slow_int_w34 = nn.Linear(self.slow_int_dim, 2 * self.slow_int_dim)
        self.slow_int_w5 = nn.Linear(self.slow_int_dim, self.slow_int_dim)
        self.slow_int_out_norm = RMSNorm(self.slow_int_dim)
        self.slow_int_out = nn.Linear(self.slow_int_dim, 3)
        self.slow_int_drop = nn.Dropout(float(cfg.slow_dropout_max))
        self.slow_input_noise_std = float(max(0.0, cfg.slow_input_noise_std))

        pair_in_dim = N_PATHWAYS + N_THEOREM_GROUPS + 6 + len(REGIME_PAIR_FEATURE_INDICES_V6)
        self.slow_int_pair_norm = RMSNorm(pair_in_dim)
        self.slow_int_pair_u = nn.Linear(pair_in_dim, self.slow_pair_dim)
        self.slow_int_pair_v = nn.Linear(pair_in_dim, self.slow_pair_dim)
        self.slow_int_pair_out = nn.Linear(self.slow_pair_dim, 3)

        self.slow_mono_conj_dim = max(8, int(cfg.slow_mono_conj_dim))
        mono_in_dim = N_PATHWAYS + N_THEOREM_GROUPS + N_FEATURES_V5
        self.slow_mono_conj_w1 = nn.Parameter(torch.empty(self.slow_mono_conj_dim, mono_in_dim))
        self.slow_mono_conj_b1 = nn.Parameter(torch.full((self.slow_mono_conj_dim,), -1.2))
        self.slow_mono_conj_w2 = nn.Parameter(torch.zeros(3, self.slow_mono_conj_dim))

        self.reset_slow_head()

    def set_slow_dropout(self, p: float) -> None:
        dp = float(np.clip(p, 0.0, 0.5))
        self.slow_int_drop.p = dp
        if getattr(self, "slow_shot_mil", None) is not None:
            assert self.slow_shot_mil is not None
            self.slow_shot_mil.drop.p = dp

    def reset_slow_head(self) -> None:
        nn.init.zeros_(self.slow_mono_delta)
        nn.init.zeros_(self.slow_path_w_delta)
        nn.init.zeros_(self.slow_path_b_delta)
        nn.init.zeros_(self.slow_global_w_delta)
        nn.init.zeros_(self.slow_global_b_delta)
        nn.init.zeros_(self.slow_logit_bias)
        with torch.no_grad():
            self.slow_out_scale.fill_(1.0)

        nn.init.kaiming_uniform_(self.slow_int_ple_proj, a=math.sqrt(5.0))
        nn.init.ones_(self.slow_int_in_norm.weight)
        nn.init.kaiming_uniform_(self.slow_int_w12.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.slow_int_w12.bias)
        nn.init.ones_(self.slow_int_norm2.weight)
        nn.init.kaiming_uniform_(self.slow_int_w34.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.slow_int_w34.bias)
        nn.init.zeros_(self.slow_int_w5.weight)
        nn.init.zeros_(self.slow_int_w5.bias)
        nn.init.ones_(self.slow_int_out_norm.weight)
        nn.init.zeros_(self.slow_int_out.weight)
        nn.init.zeros_(self.slow_int_out.bias)

        nn.init.ones_(self.slow_int_pair_norm.weight)
        nn.init.kaiming_uniform_(self.slow_int_pair_u.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.slow_int_pair_u.bias)
        nn.init.kaiming_uniform_(self.slow_int_pair_v.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.slow_int_pair_v.bias)
        nn.init.zeros_(self.slow_int_pair_out.weight)
        nn.init.zeros_(self.slow_int_pair_out.bias)

        nn.init.uniform_(self.slow_mono_conj_w1, -2.2, -0.8)
        nn.init.constant_(self.slow_mono_conj_b1, -1.2)
        nn.init.zeros_(self.slow_mono_conj_w2)
        nn.init.zeros_(self.slow_wm_ch_delta)
        nn.init.zeros_(self.slow_wm_res_gain)
        if getattr(self, "slow_shot_mil", None) is not None:
            assert self.slow_shot_mil is not None
            self.slow_shot_mil.reset_parameters()
        if getattr(self, "slow_mem_attn", None) is not None:
            assert self.slow_mem_attn is not None
            self.slow_mem_attn.reset_parameters()

    @staticmethod
    def _asym_smooth_clamp(x: torch.Tensor, neg_cap: float, pos_cap: float) -> torch.Tensor:
        pos_c = max(float(pos_cap), 0.25)
        neg_c = max(float(neg_cap), 0.25)
        return torch.where(
            x >= 0.0,
            pos_c * torch.tanh(x / pos_c),
            neg_c * torch.tanh(x / neg_c),
        )

    def _causal_ewma_seq(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        """Strictly causal persistence EWMA `y[t] = (1-alpha)*y[t-1] + alpha*x[t]` along dim=1."""
        seq_len = int(x.shape[1])
        if seq_len == 0:
            return x
        if seq_len <= 128:
            key = (seq_len, round(alpha * 1e6), str(x.device), str(x.dtype))
            mat = self._ewma_mat_cache.get(key)
            if mat is None:
                idx = torch.arange(seq_len, device=x.device)
                diff = (idx[:, None] - idx[None, :]).to(dtype=torch.float32)
                valid = (diff >= 0).to(dtype=torch.float32)
                ker = alpha * torch.pow(max(1e-6, 1.0 - alpha), diff.clamp_min(0.0)) * valid
                mat = ker.to(dtype=x.dtype)
                if len(self._ewma_mat_cache) < 32:
                    self._ewma_mat_cache[key] = mat
            return torch.einsum("ts,bsc->btc", mat, x)
        ys: list[torch.Tensor] = []
        y_prev = torch.zeros_like(x[:, 0, :])
        one_m_a = 1.0 - alpha
        for t_i in range(seq_len):
            y_prev = one_m_a * y_prev + alpha * x[:, t_i, :]
            ys.append(y_prev)
        return torch.stack(ys, dim=1)

    def compute_residual_diagnostics(
        self,
        dx_obs: torch.Tensor,
        valid_obs: torch.Tensor,
        dx_hat_delayed: torch.Tensor,
        *,
        scale_quiet: torch.Tensor | None = None,
        mu_quiet_u: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute bounded, glitch-immune, causal persistent excess 23-ch residuals & 5 group scores."""
        v_m = valid_obs.to(dtype=dx_obs.dtype).clamp(0.0, 1.0)
        e_wm = v_m * (dx_obs - dx_hat_delayed.to(dtype=dx_obs.dtype))
        if scale_quiet is None:
            sc = self.wm_scale_quiet.to(device=dx_obs.device, dtype=dx_obs.dtype).clamp_min(self.wm_scale_floor)
            sc = sc[None, None, :]
        elif scale_quiet.ndim == 1:
            sc = scale_quiet.to(device=dx_obs.device, dtype=dx_obs.dtype).clamp_min(self.wm_scale_floor)[None, None, :]
        else:
            sc = scale_quiet.to(device=dx_obs.device, dtype=dx_obs.dtype).clamp_min(self.wm_scale_floor)

        sat = self.wm_sat_cap
        u_signed = v_m * (sat * torch.tanh(e_wm / (sat * sc)))
        u_abs = u_signed.abs()

        alpha_p = 1.0 - math.exp(-float(self.stride_ms) / self.wm_persist_half_life_ms)
        u_signed_p = self._causal_ewma_seq(u_signed, alpha_p)
        u_abs_p = self._causal_ewma_seq(u_abs, alpha_p)

        if mu_quiet_u is None:
            mu_q = self.wm_u_quiet_mean.to(device=dx_obs.device, dtype=dx_obs.dtype)[None, None, :]
        elif mu_quiet_u.ndim == 1:
            mu_q = mu_quiet_u.to(device=dx_obs.device, dtype=dx_obs.dtype)[None, None, :]
        else:
            mu_q = mu_quiet_u.to(device=dx_obs.device, dtype=dx_obs.dtype)

        excess_c = v_m * F.relu(u_abs_p - mu_q)
        n_valid = v_m.sum(dim=-1)
        has_obs = (n_valid > 0.0).to(dtype=dx_obs.dtype)
        res_energy = has_obs * torch.sqrt(
            (excess_c.pow(2).sum(dim=-1) / n_valid.clamp_min(1.0)).clamp_min(0.0) + 1e-8
        )

        gmat = self.wm_group_mat.to(device=dx_obs.device, dtype=dx_obs.dtype)
        g_counts = torch.matmul(v_m, gmat)
        g_has = (g_counts > 0.0).to(dtype=dx_obs.dtype)
        group_scores = g_has * (torch.matmul(excess_c, gmat) / g_counts.clamp_min(1.0))

        return {
            "e_wm": e_wm,
            "u_signed_persist": u_signed_p,
            "u_abs_persist": u_abs_p,
            "e_signed_norm": u_signed_p,
            "e_abs_norm": excess_c,
            "res_energy": res_energy,
            "group_scores": group_scores,
            "has_obs": has_obs,
        }

    def _encode_wm_residual_3h(
        self,
        h_tokens6: torch.Tensor,
        h_pool: torch.Tensor,
        dx_obs: torch.Tensor,
        valid_obs: torch.Tensor,
        dx_hat_delayed: torch.Tensor,
        *,
        scale_quiet: torch.Tensor | None = None,
        mu_quiet_u: torch.Tensor | None = None,
        precomputed_res_diag: dict[str, torch.Tensor] | None = None,
        use_slow_head: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _ = h_pool
        diag = (
            precomputed_res_diag
            if precomputed_res_diag is not None
            else self.compute_residual_diagnostics(
                dx_obs, valid_obs, dx_hat_delayed, scale_quiet=scale_quiet, mu_quiet_u=mu_quiet_u
            )
        )
        dtype = h_tokens6.dtype
        u_sgn = diag["u_signed_persist"].to(dtype=dtype).clamp(-self.wm_sat_cap, self.wm_sat_cap)
        exc_c = diag["e_abs_norm"].to(dtype=dtype).clamp(0.0, self.wm_sat_cap)
        g_sc = diag["group_scores"].to(dtype=dtype).clamp(0.0, self.wm_sat_cap)
        res_e = diag["res_energy"].to(dtype=dtype).clamp(0.0, self.wm_sat_cap)
        e_log = torch.log1p(res_e).unsqueeze(-1)
        has_obs = diag["has_obs"].to(dtype=dtype)

        res_feats52 = torch.cat([u_sgn, exc_c, g_sc, e_log], dim=-1)
        if self.wm_res_token_attn is not None and self.wm_res_align_proj is not None:
            h_wm_fused, attn_6 = self.wm_res_token_attn(h_tokens6, res_feats52)
            diag["attn_wm_to_paths"] = attn_6
            align_mult = 0.55 + 0.45 * torch.sigmoid(self.wm_res_align_proj(h_wm_fused).squeeze(-1))
        else:
            diag["attn_wm_to_paths"] = torch.zeros(
                (h_tokens6.shape[0], h_tokens6.shape[1], N_TOKENS_V5), dtype=torch.float32, device=h_tokens6.device
            )
            align_mult = torch.ones_like(res_e)

        # Device-invariant, strictly non-negative 5-group symmetric consensus precursor
        g_exc = F.relu(g_sc - self.wm_group_quiet_thr)  # (B, L, 5) >= 0, exact 0 in quiet
        g_sorted, _ = torch.sort(g_exc, dim=-1)
        # Geometric mean of Top-2 physical groups: strictly 0.0 if < 2 groups are elevated!
        top2_geo = F.relu(torch.sqrt(g_sorted[..., -1] * g_sorted[..., -2] + 1e-12) - 1e-6)
        top3_mean = g_sorted[..., -3:].mean(dim=-1)
        top1_hi = 0.35 * F.relu(g_sorted[..., -1] - self.wm_res_top1_thr)

        raw_pos = (0.75 * top2_geo + 0.25 * top3_mean + top1_hi) * has_obs * align_mult
        pos_cap = self.wm_res_pos_cap
        wm_scalar = pos_cap * torch.tanh(raw_pos / max(0.25, pos_cap))
        wm_3h = wm_scalar.unsqueeze(-1).expand(-1, -1, 3)

        if use_slow_head:
            # Causal learned non-negative 23-channel weights (`w_ch = softplus(0.5413 + slow_wm_ch_delta)`)
            w_ch = F.softplus(0.54132485 + self.slow_wm_ch_delta.to(dtype=dtype))
            s_ch = (exc_c * w_ch[None, None, :]).mean(dim=-1, keepdim=True) * has_obs.unsqueeze(-1)
            gain = F.relu(self.slow_wm_res_gain.to(dtype=dtype))[None, None, :]
            wm_3h = wm_3h + 1.50 * torch.tanh((gain * s_ch) / 1.50)

        return wm_3h, diag

    def forward(
        self,
        h2: torch.Tensor,
        basis_dict: Mapping[str, torch.Tensor],
        temp_ctx: torch.Tensor,
        *,
        dx_obs: torch.Tensor | None = None,
        valid_obs: torch.Tensor | None = None,
        dx_hat_delayed: torch.Tensor | None = None,
        scale_quiet: torch.Tensor | None = None,
        mu_quiet_u: torch.Tensor | None = None,
        precomputed_res_diag: dict[str, torch.Tensor] | None = None,
        mem_bank_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        query_shot_ranks: torch.Tensor | int | None = None,
        wm_excess_cached: torch.Tensor | None = None,
        use_slow_head: bool = False,
        use_wm_residual: bool = False,
        pos_res_cap: float = 5.5,
        neg_res_cap: float = 7.0,
    ) -> dict[str, torch.Tensor]:
        hn = self.final_norm(h2)
        h_phys = hn[:, :, :N_PATHWAYS, :]
        h_thm = hn[:, :, N_PATHWAYS, :]
        tc = temp_ctx.to(dtype=hn.dtype).clamp(-10.0, 10.0)
        cap = self.neural_logit_cap
        hw = self.horizon_weights.to(dtype=hn.dtype)

        # 1. Frozen Source Base Head (`Head_0`)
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

        bsz_h, seq_h, _ = tc.shape
        if use_wm_residual and (
            precomputed_res_diag is not None
            or (dx_obs is not None and valid_obs is not None and dx_hat_delayed is not None)
        ):
            assert dx_obs is not None and valid_obs is not None
            dx_del_arg = dx_obs if dx_hat_delayed is None else dx_hat_delayed
            wm_res_3h, res_diag = self._encode_wm_residual_3h(
                hn,
                h_pool,
                dx_obs,
                valid_obs,
                dx_del_arg,
                scale_quiet=scale_quiet,
                mu_quiet_u=mu_quiet_u,
                precomputed_res_diag=precomputed_res_diag,
                use_slow_head=use_slow_head,
            )
            wm_res_logit = (wm_res_3h * hw[None, None, :]).sum(dim=-1)
        else:
            wm_res_3h = torch.zeros((bsz_h, seq_h, 3), dtype=hn.dtype, device=hn.device)
            wm_res_logit = torch.zeros((bsz_h, seq_h), dtype=hn.dtype, device=hn.device)
            res_diag = {
                "e_wm": torch.zeros((bsz_h, seq_h, N_WM_CHANNELS), dtype=hn.dtype, device=hn.device),
                "e_abs_norm": torch.zeros((bsz_h, seq_h, N_WM_CHANNELS), dtype=hn.dtype, device=hn.device),
                "res_energy": torch.zeros((bsz_h, seq_h), dtype=hn.dtype, device=hn.device),
                "group_scores": torch.zeros((bsz_h, seq_h, N_WM_GROUPS), dtype=hn.dtype, device=hn.device),
                "attn_wm_to_paths": torch.zeros((bsz_h, seq_h, N_TOKENS_V5), dtype=torch.float32, device=hn.device),
            }

        if not use_slow_head:
            logits_3h = base_logits_3h + wm_res_3h
            total_logit = (logits_3h * hw[None, None, :]).sum(dim=-1)
            p_logits = (p_neu_0 * hw[None, None, None, :]).sum(dim=-1) + p_skip_0
            g_logit = (g_neu_0 * hw[None, None, :]).sum(dim=-1)
            return {
                "total_logit": total_logit,
                "base_total_logit": base_total_logit,
                "base_logits_3h": base_logits_3h,
                "wm_res_3h": wm_res_3h,
                "wm_res_logit": wm_res_logit,
                "mem_delta_logit": torch.zeros((bsz_h, seq_h), dtype=hn.dtype, device=hn.device),
                "logits_3h": logits_3h,
                "prior_logits_3h": prior_0_3h,
                "p_logits": p_logits,
                "p_logits_3h": p_neu_0 + p_skip_0[:, :, :, None],
                "g_logit": g_logit,
                "h_pool": h_pool,
                "monotone_skip": g_skip_0,
                "p_monotone_skip": p_skip_0,
                "thm_contrib": basis_dict["thm_prior_0"],
                "res_energy": res_diag["res_energy"],
                "group_scores": res_diag["group_scores"],
                "e_abs_norm": res_diag["e_abs_norm"],
                "attn_wm_to_paths": res_diag["attn_wm_to_paths"],
            }

        # 2. Active Slow Head (`Head_0 + SlowLinear + SlowInteractionBlock`)
        p_skip_s = basis_dict["p_prior_active"]
        g_skip_s = basis_dict["g_prior_active"]
        thm_s = basis_dict["thm_prior_active"]
        prior_s_3h = g_skip_s[:, :, None] + tc_3h + self.base_origin_shift

        pw = self.base_path_w + self.slow_path_w_delta
        pb = self.base_path_b + self.slow_path_b_delta
        p_raw_s = torch.einsum("blpd,pkd->blpk", h_phys, pw) + pb[None, None, :, :]
        g_raw_s = g_raw_0 + F.linear(
            torch.cat([h_pool, tc], dim=-1), self.slow_global_w_delta, self.slow_global_b_delta
        )

        p_neu_s = cap * torch.tanh(p_raw_s / cap)
        g_neu_s = cap * torch.tanh(g_raw_s / cap)
        logits_3h_s = prior_s_3h + 0.5 * p_neu_s.mean(dim=2) + 0.5 * g_neu_s

        ple_c = basis_dict["ple_centered"].to(dtype=hn.dtype)
        bsz, seq_len, n_f, _ = ple_c.shape
        ple_enc = torch.einsum("blfn,fnk->blfk", ple_c, self.slow_int_ple_proj.to(dtype=hn.dtype)).reshape(
            bsz, seq_len, n_f * self.spline_k
        )
        x_as = basis_dict["x_asinh"].to(dtype=hn.dtype)
        p_neu_0_w = (p_neu_0 * hw[None, None, None, :]).sum(dim=-1)

        z_int = torch.cat(
            [
                h_pool,
                x_as,
                ple_enc,
                tc,
                p_skip_s.to(dtype=hn.dtype).clamp(-10.0, 10.0),
                thm_s.to(dtype=hn.dtype).clamp(-10.0, 10.0),
                p_neu_0_w,
            ],
            dim=-1,
        )
        z_int_n = self.slow_int_in_norm(z_int)
        if self.training and self.slow_input_noise_std > 0.0:
            z_int_n = z_int_n + torch.randn_like(z_int_n) * self.slow_input_noise_std
        g1, v1 = self.slow_int_w12(z_int_n).chunk(2, dim=-1)
        u1 = self.slow_int_drop(F.silu(g1) * v1)
        g2, v2 = self.slow_int_w34(self.slow_int_norm2(u1)).chunk(2, dim=-1)
        u2 = u1 + self.slow_int_drop(self.slow_int_w5(F.silu(g2) * v2))
        delta_swiglu = self.slow_int_out(self.slow_int_out_norm(u2))

        x_reg = x_as.index_select(2, self.regime_pair_idx)
        s_pt = torch.cat(
            [
                p_skip_s.to(dtype=hn.dtype).clamp(-10.0, 10.0),
                thm_s.to(dtype=hn.dtype).clamp(-10.0, 10.0),
                tc[:, :, :6],
                x_reg,
            ],
            dim=-1,
        )
        s_pt_n = self.slow_int_pair_norm(s_pt)
        u_pair = self.slow_int_drop(self.slow_int_pair_u(s_pt_n) * self.slow_int_pair_v(s_pt_n))
        delta_pair = self.slow_int_pair_out(u_pair)

        x_signed_mono = x_as * self.mono_signs.to(dtype=hn.dtype)[None, None, :]
        s_mono = torch.cat(
            [
                p_skip_s.to(dtype=hn.dtype).clamp(-10.0, 10.0),
                thm_s.to(dtype=hn.dtype).clamp(-10.0, 10.0),
                x_signed_mono,
            ],
            dim=-1,
        )
        w1_pos = F.softplus(self.slow_mono_conj_w1.to(dtype=hn.dtype)) / math.sqrt(float(s_mono.shape[-1]))
        b1_m = self.slow_mono_conj_b1.to(dtype=hn.dtype)
        h_mono = F.softplus(F.linear(s_mono, w1_pos, b1_m)) - F.softplus(b1_m)
        w2_pos = F.softplus(self.slow_mono_conj_w2.to(dtype=hn.dtype)) - math.log(2.0)
        delta_mono = F.linear(self.slow_int_drop(h_mono), w2_pos)

        delta_east_plr = torch.zeros((bsz_h, seq_h, 3), dtype=hn.dtype, device=hn.device)

        sr_clamped = self._asym_smooth_clamp(
            delta_swiglu + delta_pair + delta_mono + delta_east_plr, neg_cap=neg_res_cap, pos_cap=pos_res_cap
        )
        out_scale = self.slow_out_scale.to(dtype=hn.dtype)
        if self.slow_mem_attn is not None and mem_bank_tensors is not None:
            delta_mem_3h = self.slow_mem_attn(h_pool, mem_bank_tensors, query_shot_ranks=query_shot_ranks)
        else:
            delta_mem_3h = torch.zeros((bsz_h, seq_h, 3), dtype=hn.dtype, device=hn.device)
        mem_delta_logit = (delta_mem_3h * hw[None, None, :]).sum(dim=-1)

        if (not use_wm_residual) and wm_excess_cached is not None:
            w_ch = F.softplus(0.54132485 + self.slow_wm_ch_delta.to(dtype=hn.dtype))
            exc_l = wm_excess_cached.to(dtype=hn.dtype).clamp(0.0, self.wm_sat_cap)
            s_ch = (exc_l * w_ch[None, None, :]).mean(dim=-1, keepdim=True)
            gain = F.relu(self.slow_wm_res_gain.to(dtype=hn.dtype))[None, None, :]
            wm_slow_extra = 1.50 * torch.tanh((gain * s_ch) / 1.50)
        else:
            wm_slow_extra = wm_res_3h

        logits_3h_s = (logits_3h_s + sr_clamped) * out_scale + self.slow_logit_bias + delta_mem_3h + wm_slow_extra

        total_logit = (logits_3h_s * hw[None, None, :]).sum(dim=-1)
        p_logits = (p_neu_s * hw[None, None, None, :]).sum(dim=-1) + p_skip_s
        g_logit = (g_neu_s * hw[None, None, :]).sum(dim=-1)
        return {
            "total_logit": total_logit,
            "base_total_logit": base_total_logit,
            "base_logits_3h": base_logits_3h,
            "wm_res_3h": wm_res_3h,
            "wm_res_logit": wm_res_logit,
            "mem_delta_logit": mem_delta_logit,
            "logits_3h": logits_3h_s,
            "prior_logits_3h": prior_s_3h,
            "p_logits": p_logits,
            "p_logits_3h": p_neu_s + p_skip_s[:, :, :, None],
            "g_logit": g_logit,
            "h_pool": h_pool,
            "monotone_skip": g_skip_s,
            "p_monotone_skip": p_skip_s,
            "thm_contrib": thm_s,
            "res_energy": res_diag["res_energy"],
            "group_scores": res_diag["group_scores"],
            "e_abs_norm": res_diag["e_abs_norm"],
            "attn_wm_to_paths": res_diag["attn_wm_to_paths"],
        }


# ---------------------------------------------------------------------------
# Module A: PLR Fourier Embeddings + Causal Multi-Scale Context (50-1500 ms)
# ---------------------------------------------------------------------------


N_MS_CTX_SIGNALS: int = N_PATHWAYS + 2  # s_path(5) + s_glob(1) + VDE_power(1)


def compute_causal_multiscale_ctx_torch(
    s_path: torch.Tensor,
    s_glob: torch.Tensor,
    x_as: torch.Tensor,
    *,
    windows_ms: tuple[int, ...] = (50, 200, 500, 1500),
    stride_ms: int = 5,
) -> torch.Tensor:
    """Strictly causal `[50, 200, 500, 1500] ms` multi-scale mean, max, and trends `(<= t)`."""
    vde_ch = x_as[:, :, IDX_FEAT_VDE_POWER : IDX_FEAT_VDE_POWER + 1]
    sig = torch.cat([s_path, s_glob.unsqueeze(-1), vde_ch], dim=-1).float().clamp(-12.0, 12.0)
    bsz, seq_len, n_sig = sig.shape
    sig_t = sig.transpose(1, 2).contiguous()
    cs = F.pad(torch.cumsum(sig_t, dim=-1), (1, 0), value=0.0)
    pos = torch.arange(1, seq_len + 1, device=sig.device, dtype=torch.float32)

    means: list[torch.Tensor] = []
    feats: list[torch.Tensor] = []
    for w_ms in windows_ms:
        w = max(2, round(float(w_ms) / float(max(1, stride_ms))))
        lag_idx = torch.clamp(torch.arange(1, seq_len + 1, device=sig.device) - w, min=0)
        counts = pos.clamp_max(float(w)).view(1, 1, seq_len)
        w_mean = (cs[:, :, 1:] - cs.index_select(-1, lag_idx)) / counts

        padded = F.pad(sig_t, (w - 1, 0), value=-1e4)
        w_max = F.max_pool1d(padded, kernel_size=w, stride=1)

        means.append(w_mean)
        feats.append(w_mean.transpose(1, 2))
        feats.append(w_max.transpose(1, 2))

    if len(means) >= 4:
        feats.append((means[0] - means[2]).transpose(1, 2))
        feats.append((means[1] - means[3]).transpose(1, 2))
    elif len(means) >= 2:
        feats.append((means[0] - means[-1]).transpose(1, 2))
        feats.append(torch.zeros((bsz, seq_len, n_sig), dtype=torch.float32, device=sig.device))
    else:
        z = torch.zeros((bsz, seq_len, n_sig), dtype=torch.float32, device=sig.device)
        feats.extend([z, z])

    return torch.cat(feats, dim=-1)


class PLRPhysicsTokenizer(UniversalTheoremTokenizer):
    """Extends `UniversalTheoremTokenizer` with Periodic Fourier (PLR) + 1.5s Multi-Scale Context."""

    def __init__(
        self,
        d_model: int = 64,
        *,
        monotone_skip_scale: float = 0.70,
        monotone_tail_scale: float = 0.14,
        dropout: float = 0.20,
        use_plr: bool = True,
        n_freqs: int = 4,
        plr_sigma: float = 0.85,
        use_multiscale_ctx: bool = True,
        ms_windows_ms: tuple[int, ...] = (50, 200, 500, 1500),
    ) -> None:
        super().__init__(
            d_model,
            monotone_skip_scale=monotone_skip_scale,
            monotone_tail_scale=monotone_tail_scale,
            dropout=dropout,
        )
        self.use_plr = bool(use_plr)
        self.n_freqs = max(1, int(n_freqs))
        self.use_multiscale_ctx = bool(use_multiscale_ctx)
        self.ms_ctx_dim = (2 * len(ms_windows_ms) + 2) * N_MS_CTX_SIGNALS

        knots_init = self.universal_knots.detach().clone().unsqueeze(0).repeat(N_FEATURES_V5, 1)
        self.register_buffer("jtext_feature_knots", knots_init)  # (65, n_bins+1), monotonic ref
        if self.use_plr:
            self.plr_freqs = nn.Parameter(torch.randn(N_FEATURES_V5, self.n_freqs) * float(max(0.05, plr_sigma)))
            self.plr_pathway_nets = nn.ModuleList()
            for lo_i, hi_i in self.pathway_perm_slices:
                d_p = hi_i - lo_i
                mlp = nn.Sequential(
                    nn.Linear(d_p * (2 * self.n_freqs + self.n_bins), d_model),
                    nn.SiLU(),
                    nn.Linear(d_model, d_model),
                )
                with torch.no_grad():
                    mlp[2].weight.mul_(0.08)
                    mlp[2].bias.zero_()
                self.plr_pathway_nets.append(mlp)
        else:
            self.register_parameter("plr_freqs", None)
            self.plr_pathway_nets = nn.ModuleList()

        if self.use_multiscale_ctx:
            self.ms_ctx_norm = RMSNorm(self.ms_ctx_dim)
            self.ms_ctx_proj = nn.Linear(self.ms_ctx_dim, d_model)
            with torch.no_grad():
                self.ms_ctx_proj.weight.mul_(0.12)
                self.ms_ctx_proj.bias.zero_()
        else:
            self.ms_ctx_norm = None
            self.ms_ctx_proj = None

    def fit_jtext_knots(self, X_source: np.ndarray) -> None:
        """Fit per-feature J-TEXT `train` quantile knots `(65, n_bins+1)` with 0 target leakage."""
        if self.jtext_feature_knots.numel() == 0:
            return
        arr = np.asarray(X_source, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 8 or arr.shape[1] != N_FEATURES_V5:
            return
        qs = np.linspace(0.02, 0.98, self.n_bins + 1)
        knots = np.empty((N_FEATURES_V5, self.n_bins + 1), dtype=np.float32)
        for fi in range(N_FEATURES_V5):
            col = arr[:, fi]
            valid = np.isfinite(col)
            if int(np.sum(valid)) >= 8:
                vals = np.clip(col[valid], -12.0, 12.0)
                q_vals = np.quantile(vals, qs).astype(np.float32)
                for b in range(1, self.n_bins + 1):
                    q_vals[b] = max(q_vals[b - 1] + 1e-3, q_vals[b])
                knots[fi] = q_vals
            else:
                knots[fi] = self.universal_knots.detach().cpu().numpy().astype(np.float32)
        with torch.no_grad():
            self.jtext_feature_knots.copy_(torch.from_numpy(knots).to(self.jtext_feature_knots.device))

    def build_tokens(
        self,
        basis_dict: Mapping[str, torch.Tensor],
        temp_ctx: torch.Tensor,
        ms_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ple_c = basis_dict["ple_centered"]
        x_as = basis_dict["x_asinh"]
        x_aw = basis_dict["x_asinh_wide"]
        ch_m = basis_dict["ch_mask"]
        fm = basis_dict["fm"]
        p_0 = basis_dict["p_prior_0"]
        g_0 = basis_dict["g_prior_0"]

        bsz, seq_len, _ = x_as.shape
        feat_all = torch.cat([ple_c, x_as.unsqueeze(-1), x_aw.unsqueeze(-1), ch_m.unsqueeze(-1)], dim=-1)
        feat_perm = feat_all.index_select(2, self.pathway_perm)

        if self.use_plr and self.plr_freqs is not None:
            angles = (2.0 * math.pi) * x_as.unsqueeze(-1) * self.plr_freqs.to(dtype=x_as.dtype)[None, None, :, :]
            # Mix 70% universal dimensionless knots + 30% J-TEXT knots so out-of-distribution EAST never saturates
            kn = (0.70 * self.universal_knots.unsqueeze(0) + 0.30 * self.jtext_feature_knots).to(dtype=x_as.dtype)
            k_lo_f = kn[:, :-1][None, None, :, :]
            k_w_f = (kn[:, 1:] - kn[:, :-1]).clamp_min(1e-3)[None, None, :, :]
            x_raw_clamped = basis_dict["x_asinh"].to(dtype=x_as.dtype)
            ple_jt = ((x_raw_clamped.unsqueeze(-1) - k_lo_f) / k_w_f).clamp(0.0, 1.0) - 0.5
            plr_all = torch.cat([torch.sin(angles), torch.cos(angles), ple_jt], dim=-1)  # (B, L, 65, 2*K+8)
            plr_perm = plr_all.index_select(2, self.pathway_perm)
        else:
            plr_perm = None

        tokens: list[torch.Tensor] = []
        for p_idx, (lo, hi) in enumerate(self.pathway_perm_slices):
            fp = feat_perm[:, :, lo:hi, :]
            d_p = hi - lo
            xp_in = fp.reshape(bsz, seq_len, d_p * (self.n_bins + 3))
            rel_p = fp[:, :, :, -1].mean(dim=-1, keepdim=True)
            tok = self.pathway_nets[p_idx](xp_in)
            if plr_perm is not None:
                pp_in = plr_perm[:, :, lo:hi, :].reshape(bsz, seq_len, d_p * (2 * self.n_freqs + self.n_bins))
                tok = tok + self.plr_pathway_nets[p_idx](pp_in)
            rel_gate = rel_p * (
                0.5 + 0.5 * torch.sigmoid(self.pathway_rel_gates[p_idx](torch.cat([rel_p, fm], dim=-1)))
            )
            tok = tok * rel_gate + self.token_embed[p_idx][None, None, :]
            tokens.append(tok)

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
        if self.use_multiscale_ctx and self.ms_ctx_proj is not None and self.ms_ctx_norm is not None and ms_ctx is not None:
            tok_thm = tok_thm + 0.35 * F.silu(self.ms_ctx_proj(self.ms_ctx_norm(ms_ctx.to(dtype=x_as.dtype))))
        tokens.append(tok_thm)

        h0 = torch.stack(tokens, dim=2)
        return self.out_norm(h0)


# ---------------------------------------------------------------------------
# Unified Pure Transformer World-Model Network (`PhysTTWMNet`)
# ---------------------------------------------------------------------------


class _ScaleGradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_outputs[0] * ctx.scale, None


def _scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale >= 1.0 - 1e-6 or not x.requires_grad:
        return x
    return _ScaleGradFn.apply(x, float(scale))


class PhysTTWMNet(nn.Module):
    """Complete `PhysTT-WM-SOTA` causal Transformer + 23-channel `WorldModelHead` + `DisruptionWMHead`."""

    def __init__(self, cfg: PhysTTWMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tokenizer: UniversalTheoremTokenizer = PLRPhysicsTokenizer(
            cfg.d_model,
            monotone_skip_scale=cfg.monotone_skip_scale,
            monotone_tail_scale=cfg.monotone_tail_scale,
            dropout=cfg.dropout,
            use_plr=cfg.use_plr_tokenizer,
            n_freqs=cfg.plr_n_freqs,
            plr_sigma=cfg.plr_sigma,
            use_multiscale_ctx=cfg.use_multiscale_ctx,
            ms_windows_ms=cfg.multiscale_windows_ms,
        )
        self.stem = CausalMultiScaleStemV5(
            cfg.d_model,
            cfg.n_heads,
            dilations=cfg.conv_dilations,
            kernel_size=cfg.conv_kernel_size,
            dropout=cfg.dropout,
        )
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
        self.block2 = DECAFGraphTransformerBlock(
            cfg.d_model,
            cfg.n_heads,
            n_tokens=N_TOKENS_V5,
            ffn_mult=max(float(cfg.ffn_mult), 3.0),
            window_len=cfg.window_len,
            max_lora_rank=max(1, int(cfg.lora_rank)),
            lora_alpha=cfg.lora_alpha,
            decaf_prior_init=cfg.decaf_prior_init,
            decaf_bias_cap=cfg.decaf_bias_cap,
            has_slow_gate=True,
            dropout=cfg.dropout,
        )
        self.intra_engine: IntraShotV7Adapter = IntraShotV7Adapter(cfg)
        self.wm_head = WorldModelHead(cfg)
        self.head = DisruptionWMHead(cfg)
        self._alibi_base_cache: dict[tuple[int, str], torch.Tensor] = {}
        self._named_params_cache: dict[str, nn.Parameter] | None = None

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
            "n_wm_head_params": sum(p.numel() for p in self.wm_head.parameters()),
            "n_total_params": sum(p.numel() for p in self.parameters()),
        }

    def frozen_backbone_fingerprint(self) -> str:
        """Exact SHA-256 digest over ALL frozen Stage-A parameters + knots + DECAF prior."""
        h = hashlib.sha256()
        h.update(b"universal_knots")
        h.update(self.tokenizer.universal_knots.detach().cpu().contiguous().numpy().tobytes())
        if hasattr(self.tokenizer, "jtext_feature_knots"):
            h.update(b"jtext_feature_knots")
            h.update(self.tokenizer.jtext_feature_knots.detach().cpu().contiguous().numpy().tobytes())
        h.update(b"decaf_prior_mat")
        h.update(self.block1.decaf_prior_mat.detach().cpu().contiguous().numpy().tobytes())
        h.update(b"wm_scale_quiet")
        h.update(self.head.wm_scale_quiet.detach().cpu().contiguous().numpy().tobytes())
        h.update(b"wm_u_quiet_mean")
        h.update(self.head.wm_u_quiet_mean.detach().cpu().contiguous().numpy().tobytes())
        h.update(b"base_quiet_logit_ref")
        h.update(self.head.base_quiet_logit_ref.detach().cpu().contiguous().numpy().tobytes())
        for name, param in sorted(self.parameter_groups()["frozen_backbone"], key=lambda kv: kv[0]):
            h.update(name.encode("utf-8"))
            h.update(param.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def freeze_jtext_backbone(self) -> None:
        self.intra_engine.invalidate_calib_cache()
        for _, p in self.parameter_groups()["frozen_backbone"]:
            p.requires_grad_(False)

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
        """Freeze entire backbone and unfreeze ONLY the 82 L2 calibration scalars."""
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
        shot_mil_only: bool = False,
        exclude_shot_mil: bool = False,
    ) -> list[nn.Parameter]:
        groups = self.parameter_groups()
        trainable: list[nn.Parameter] = []
        for _, p in groups["frozen_backbone"]:
            p.requires_grad_(False)
        for _, p in groups["slow_lora"]:
            en = bool(train_lora_b2 and not shot_mil_only)
            p.requires_grad_(en)
            if en:
                trainable.append(p)
        for name, p in groups["slow_head"]:
            if name.endswith(("slow_out_scale", ".rob_med", ".rob_iqr", ".ple_knots")):
                p.requires_grad_(False)
                continue
            if shot_mil_only and (not name.startswith("head.slow_shot_mil.")):
                p.requires_grad_(False)
                continue
            if exclude_shot_mil and name.startswith(("head.slow_shot_mil.", "head.slow_mem_attn.", "head.slow_wm_")):
                p.requires_grad_(False)
                continue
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
        if self._named_params_cache is None:
            self._named_params_cache = dict(self.named_parameters())
        name_to_param = self._named_params_cache
        dsts: list[torch.Tensor] = []
        srcs: list[torch.Tensor] = []
        with torch.no_grad():
            for name, tensor in state.items():
                p = name_to_param.get(name)
                if p is None:
                    continue
                if tensor.device == p.device and tensor.dtype == p.dtype:
                    dsts.append(p)
                    srcs.append(tensor)
                else:
                    p.copy_(tensor.to(device=p.device, dtype=p.dtype))
            if dsts:
                torch._foreach_copy_(dsts, srcs)

    def extract_full_state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

    def _get_alibi_bias(self, seq_len: int, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        slopes = self.stem.alibi_slopes
        if getattr(self.cfg, "time_policy", "legacy") == "physical_v1":
            slopes = slopes * (float(self.cfg.stride) / 5.0)
        if valid_mask is None or bool(valid_mask.all().item()):
            key = (int(seq_len), str(slopes.device), str(getattr(self.cfg, "time_policy", "legacy")), int(self.cfg.stride))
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
        force_ms_ctx: bool = False,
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
        need_ms_ctx = (
            (isinstance(self.tokenizer, PLRPhysicsTokenizer) and self.tokenizer.use_multiscale_ctx)
            or (self.head.use_east_slow_ms_ctx and (use_slow_head or force_ms_ctx))
        )
        if need_ms_ctx:
            ms_ctx = compute_causal_multiscale_ctx_torch(
                basis_dict["s_path"],
                basis_dict["s_glob"],
                basis_dict["x_asinh"],
                windows_ms=self.cfg.multiscale_windows_ms,
                stride_ms=int(self.cfg.stride),
            )
            basis_dict["ms_ctx"] = ms_ctx
            if isinstance(self.tokenizer, PLRPhysicsTokenizer) and self.tokenizer.use_multiscale_ctx:
                h0 = self.tokenizer.build_tokens(basis_dict, tc, ms_ctx=ms_ctx)
            else:
                h0 = self.tokenizer.build_tokens(basis_dict, tc)
        else:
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

    def run_block2_chunked(
        self,
        h1: torch.Tensor,
        *,
        active_rank_b2: int = 0,
        use_slow_gate: bool = False,
        return_pathway_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        seq_len = h1.shape[1]
        c_size = int(self.cfg.chunk_size)
        if seq_len <= c_size:
            alibi = self._get_alibi_bias(seq_len, valid_mask=None)
            return self.block2(
                h1,
                alibi,
                active_rank=active_rank_b2,
                use_slow_gate=use_slow_gate,
                return_pathway_attn=return_pathway_attn,
            )

        overlap = int(self.cfg.window_len) - 1
        step = max(1, c_size - overlap)
        h2_parts: list[torch.Tensor] = []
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
                use_slow_gate=use_slow_gate,
                return_pathway_attn=return_pathway_attn,
            )
            keep_from = pos - lo
            h2_parts.append(h2_c[:, keep_from:, :, :])
            if return_pathway_attn and a5_c is not None and a6_c is not None:
                a5_parts.append(a5_c[:, keep_from:, :, :])
                a6_parts.append(a6_c[:, keep_from:, :, :])
            pos = hi
        return (
            torch.cat(h2_parts, dim=1),
            torch.cat(a5_parts, dim=1) if a5_parts else None,
            torch.cat(a6_parts, dim=1) if a6_parts else None,
        )

    def _block2_attn_window(
        self,
        h: torch.Tensor,
        alibi_bias: torch.Tensor,
        *,
        active_rank: int = 0,
        return_pathway_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run `Block-2` causal temporal + 6x6 pathway attention (pre-FFN) without mutating module state."""
        b2 = self.block2
        bsz, seq_len, n_tok, dim = h.shape
        nh, hd = b2.n_heads, b2.head_dim
        r = int(max(0, active_rank))

        ht = b2.norm_t(h).permute(0, 2, 1, 3).contiguous().reshape(bsz * n_tok, seq_len, dim)
        q = b2._apply_maybe_lora(b2.t_q, ht, r).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)
        k = b2.t_k(ht).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)
        v = b2._apply_maybe_lora(b2.t_v, ht, r).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)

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
            q, k, v, attn_mask=ab, dropout_p=(b2.drop_t.p if b2.training else 0.0)
        )
        out_t = out_t.transpose(1, 2).reshape(bsz, n_tok, seq_len, dim)
        h = h + b2.t_out(out_t).permute(0, 2, 1, 3).contiguous()

        hp = b2.norm_p(h).reshape(bsz * seq_len, n_tok, dim)
        qp = b2._apply_maybe_lora(b2.p_q, hp, r).reshape(bsz * seq_len, n_tok, nh, hd).transpose(1, 2)
        kp = b2.p_k(hp).reshape(bsz * seq_len, n_tok, nh, hd).transpose(1, 2)
        vp = b2._apply_maybe_lora(b2.p_v, hp, r).reshape(bsz * seq_len, n_tok, nh, hd).transpose(1, 2)

        decaf_b = b2.decaf_attention_bias(qp.dtype)
        p_scores = torch.matmul(qp, kp.transpose(-1, -2)) * b2.scale + decaf_b[None, :, :, :]
        attn_p = F.softmax(p_scores, dim=-1)
        out_p = torch.matmul(b2.drop_p(attn_p), vp).transpose(1, 2).reshape(bsz, seq_len, n_tok, dim)
        h_attn = h + b2.p_out(out_p)

        attn_5x5: torch.Tensor | None = None
        attn_6x6: torch.Tensor | None = None
        if return_pathway_attn:
            attn_6x6 = attn_p.float().mean(dim=1).reshape(bsz, seq_len, n_tok, n_tok)
            sub5 = attn_6x6[:, :, :N_PATHWAYS, :N_PATHWAYS]
            attn_5x5 = sub5 / sub5.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return h_attn, attn_5x5, attn_6x6

    def run_block2_attn_chunked(
        self,
        h1: torch.Tensor,
        *,
        active_rank_b2: int = 0,
        return_pathway_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Compute `Block-2` pre-FFN attention states across `h1` in causal chunks."""
        seq_len = h1.shape[1]
        c_size = int(self.cfg.chunk_size)
        if seq_len <= c_size:
            alibi = self._get_alibi_bias(seq_len, valid_mask=None)
            return self._block2_attn_window(
                h1,
                alibi,
                active_rank=active_rank_b2,
                return_pathway_attn=return_pathway_attn,
            )

        overlap = int(self.cfg.window_len) - 1
        step = max(1, c_size - overlap)
        ha_parts: list[torch.Tensor] = []
        a5_parts: list[torch.Tensor] = []
        a6_parts: list[torch.Tensor] = []
        pos = 0
        while pos < seq_len:
            lo = max(0, pos - overlap)
            hi = min(seq_len, pos + step)
            alibi_c = self._get_alibi_bias(hi - lo, valid_mask=None)
            ha_c, a5_c, a6_c = self._block2_attn_window(
                h1[:, lo:hi, :, :],
                alibi_c,
                active_rank=active_rank_b2,
                return_pathway_attn=return_pathway_attn,
            )
            keep_from = pos - lo
            ha_parts.append(ha_c[:, keep_from:, :, :])
            if return_pathway_attn and a5_c is not None and a6_c is not None:
                a5_parts.append(a5_c[:, keep_from:, :, :])
                a6_parts.append(a6_c[:, keep_from:, :, :])
            pos = hi
        return (
            torch.cat(ha_parts, dim=1),
            torch.cat(a5_parts, dim=1) if a5_parts else None,
            torch.cat(a6_parts, dim=1) if a6_parts else None,
        )

    def apply_block2_ffn(
        self,
        h_attn: torch.Tensor,
        *,
        active_rank: int = 0,
        use_slow_gate: bool = False,
        precomputed_slow_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply pointwise `Block-2` SwiGLU FFN (+ optional slow pathway gate) to `h_attn`."""
        b2 = self.block2
        hf = b2.norm_ff(h_attn)
        u_gate, u_val = b2.ff_w12(hf).chunk(2, dim=-1)
        act = F.silu(u_gate) * u_val
        ff3 = b2.ff_w3
        r = int(max(0, active_rank))
        if r > 0:
            ff_out = b2._apply_maybe_lora(ff3, act, r)
        elif hasattr(ff3, "base"):
            ff_out = ff3.base(act)
        else:
            ff_out = ff3(act)
        h2 = h_attn + (b2.drop_ff(ff_out) if (b2.training and b2.drop_ff.p > 0.0) else ff_out)
        if precomputed_slow_gate is not None:
            h2 = h2 * precomputed_slow_gate.to(dtype=h2.dtype)
        elif use_slow_gate and b2.slow_pathway_gate_delta is not None:
            w_slow = b2.slow_pathway_weights().to(dtype=h2.dtype)
            h2 = h2 * w_slow[None, None, :, None]
        return h2

    def run_block2_head_chunked(
        self,
        h1: torch.Tensor,
        basis_dict: Mapping[str, torch.Tensor],
        temp_ctx: torch.Tensor,
        *,
        dx_obs: torch.Tensor | None = None,
        valid_obs: torch.Tensor | None = None,
        scale_quiet: torch.Tensor | None = None,
        mem_bank_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        query_shot_ranks: torch.Tensor | int | None = None,
        slow_head_states: Sequence[Mapping[str, torch.Tensor]] | None = None,
        active_rank_b2: int = 0,
        use_slow_head: bool = False,
        use_wm_residual: bool = False,
        pos_res_cap: float = 5.5,
        neg_res_cap: float = 7.0,
        return_pathway_attn: bool = False,
    ) -> dict[str, Any]:
        h2, a5, a6 = self.run_block2_chunked(
            h1,
            active_rank_b2=active_rank_b2,
            use_slow_gate=use_slow_head,
            return_pathway_attn=return_pathway_attn,
        )
        dx_hat, log_var = self.wm_head(h2)
        dx_hat_delayed = (
            align_forecast_to_obs(dx_hat, horizon_ms=self.cfg.horizon_ms, stride=self.cfg.stride)
            if (use_wm_residual and dx_obs is not None and valid_obs is not None)
            else None
        )
        if slow_head_states is not None and len(slow_head_states) > 1 and use_slow_head:
            out_acc: dict[str, torch.Tensor] = {}
            avg_keys = (
                "total_logit",
                "mem_delta_logit",
                "logits_3h",
                "p_logits",
                "g_logit",
                "monotone_skip",
                "p_monotone_skip",
                "thm_contrib",
            )
            last_out: dict[str, torch.Tensor] | None = None
            m0_total: torch.Tensor | None = None
            try:
                for idx_m, st_m in enumerate(slow_head_states):
                    self.load_slow_state_dict(st_m)
                    om = self.head(
                        h2,
                        basis_dict,
                        temp_ctx,
                        dx_obs=dx_obs,
                        valid_obs=valid_obs,
                        dx_hat_delayed=dx_hat_delayed,
                        scale_quiet=scale_quiet,
                        mem_bank_tensors=mem_bank_tensors,
                        query_shot_ranks=query_shot_ranks,
                        use_slow_head=True,
                        use_wm_residual=use_wm_residual,
                        pos_res_cap=pos_res_cap,
                        neg_res_cap=neg_res_cap,
                    )
                    if idx_m == 0:
                        m0_total = om["total_logit"]
                    last_out = om
                    for ak in avg_keys:
                        out_acc[ak] = om[ak] if idx_m == 0 else (out_acc[ak] + om[ak])
            finally:
                self.load_slow_state_dict(slow_head_states[0])
            assert last_out is not None
            inv_e = 1.0 / float(len(slow_head_states))
            out = dict(last_out)
            for ak in avg_keys:
                out[ak] = out_acc[ak] * inv_e
            if m0_total is not None:
                out["member0_total_logit"] = m0_total
        else:
            out = self.head(
                h2,
                basis_dict,
                temp_ctx,
                dx_obs=dx_obs,
                valid_obs=valid_obs,
                dx_hat_delayed=dx_hat_delayed,
                scale_quiet=scale_quiet,
                mem_bank_tensors=mem_bank_tensors,
                query_shot_ranks=query_shot_ranks,
                use_slow_head=use_slow_head,
                use_wm_residual=use_wm_residual,
                pos_res_cap=pos_res_cap,
                neg_res_cap=neg_res_cap,
            )
        out["h2"] = h2
        out["dx_hat"] = dx_hat
        out["log_var"] = log_var
        out["attn_5x5"] = a5
        out["attn_6x6"] = a6
        return out

    def forward(
        self,
        x: torch.Tensor,
        fault_masks: torch.Tensor | None = None,
        *,
        dx_obs: torch.Tensor | None = None,
        valid_obs: torch.Tensor | None = None,
        temp_ctx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        active_rank_b2: int = 0,
        use_slow_head: bool = False,
        use_wm_residual: bool = False,
        pos_res_cap: float = 5.5,
        neg_res_cap: float = 7.0,
        return_world_model: bool = False,
        return_pathway_attn: bool = False,
        world_stem_grad_scale: float = 1.0,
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
        if return_world_model and world_stem_grad_scale <= 0.0:
            h2_wm, _, _ = self.block2(
                h1.detach(), alibi, active_rank=active_rank_b2, use_slow_gate=use_slow_head, return_pathway_attn=False
            )
            dx_hat, log_var = self.wm_head(h2_wm)
        elif return_world_model and world_stem_grad_scale < 1.0 - 1e-6 and h1.requires_grad:
            h1_wm = _scale_grad(h1, world_stem_grad_scale)
            h2_wm, _, _ = self.block2(
                h1_wm, alibi, active_rank=active_rank_b2, use_slow_gate=use_slow_head, return_pathway_attn=False
            )
            dx_hat, log_var = self.wm_head(h2_wm)
        else:
            dx_hat, log_var = self.wm_head(h2)
        dx_hat_delayed = (
            align_forecast_to_obs(dx_hat, horizon_ms=self.cfg.horizon_ms, stride=self.cfg.stride)
            if (use_wm_residual and dx_obs is not None and valid_obs is not None)
            else None
        )
        out = self.head(
            h2,
            basis_dict,
            tc,
            dx_obs=dx_obs,
            valid_obs=valid_obs,
            dx_hat_delayed=dx_hat_delayed,
            use_slow_head=use_slow_head,
            use_wm_residual=use_wm_residual,
            pos_res_cap=pos_res_cap,
            neg_res_cap=neg_res_cap,
        )
        out["h1"] = h1
        out["h2"] = h2
        if return_world_model:
            out["dx_hat"] = dx_hat
            out["log_var"] = log_var
            out["dx_hat_delayed"] = dx_hat_delayed
        if return_pathway_attn and a5_1 is not None and a5_2 is not None and a6_1 is not None and a6_2 is not None:
            out["attn_5x5"] = 0.5 * (a5_1 + a5_2)
            out["attn_6x6"] = 0.5 * (a6_1 + a6_2)
        else:
            out["attn_5x5"] = a5_2
            out["attn_6x6"] = a6_2
        return out


# ---------------------------------------------------------------------------
# Stage B: Strictly Causal 23-Ch World-Model Intra-Shot TTT (`WorldModelIntraTTT`)
# ---------------------------------------------------------------------------


_BT_MASK_IDX_NP = np.asarray(BT_MASK_FEATURE_INDICES_V5, dtype=np.int64)
_CIII_MASK_IDX_NP = np.asarray(CIII_MASK_FEATURE_INDICES_V5, dtype=np.int64)
_MIR_MASK_IDX_NP = np.asarray(MIR_MASK_FEATURE_INDICES_V5, dtype=np.int64)
_V7_P1_IDX_NP = np.asarray(V7_P1_FAST_INDICES, dtype=np.int64)
_V7_P2_IDX_NP = np.asarray(V7_P2_FAST_INDICES, dtype=np.int64)
_V7_P5_IDX_NP = np.asarray(V7_P5_FAST_INDICES, dtype=np.int64)


@_maybe_njit
def _wm_v7_intrashot_kernel(
    X_seq: np.ndarray,             # (G, 65) float64
    fm_seq: np.ndarray,            # (G, 3) float64
    r_base_seq: np.ndarray,        # (G,) float64
    p_slow_seq: np.ndarray,        # (G, 5) float64
    thm_seq: np.ndarray,           # (G, 4) float64
    coh_seq: np.ndarray,           # (G,) float64
    u_seq: np.ndarray,             # (G, r) float64
    y_base_fcast: np.ndarray,      # (G, 6) float64
    u_base_fcast: np.ndarray,      # (G, r) float64
    wm_res_energy: np.ndarray,     # (G,) float64: 23-ch persistent WM excess energy
    ext_gate: np.ndarray,          # (G,) int8: -1 auto, 0 force freeze, 1 force safe
    bt_mask_idx: np.ndarray,
    ciii_mask_idx: np.ndarray,
    mir_mask_idx: np.ndarray,
    p1_fast_idx: np.ndarray,
    p2_fast_idx: np.ndarray,
    p5_fast_idx: np.ndarray,
    use_fast_intra: bool,
    horizon_H: int,
    prefix_steps: int,
    ramp_start: int,
    ramp_steps: int,
    quiet_gate: float,
    wm_anchor_freeze_thr: float,
    slope_eps: float,
    slope_consec_min: int,
    slope_path_min: int,
    prefix_alpha_r: float,
    prefix_ref_r: float,
    spike_damp_w: float,
    spike_deadzone: float,
    anchor_eta_early: float,
    anchor_eta_late: float,
    deadzone_low: float,
    p_cons_deadzone: float,
    t_cons_deadzone: float,
    vde_deadzone: float,
    vde_accel_deadzone: float,
    surge_ramp_w: float,
    surge_innov_w: float,
    surge_vde_w: float,
    surge_cap: float,
    surge_scale_mult: float,
    r_guard: float,
    hot_start_gate: float,
    coh_guard: float,
    tau_stat: float,
    delta_r_stat: float,
    rls_lambda: float,
    rls_init_p: float,
    rls_obs_noise: float,
    step_scale: float,
    decay_to_prior: float,
    max_fro_norm: float,
    sigma_floor: float,
    surprise_ema_alpha: float,
    W_y_prior: np.ndarray,
    W_u_prior: np.ndarray,
    sigma_y_prior: np.ndarray,
    b_ref_p_prior: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    bool,
]:
    """Exact `v7` causal quiet-anchor + precursor surge kernel coupled with 23-ch WM anchor freeze."""
    G = X_seq.shape[0]
    F_dim = X_seq.shape[1]
    r = u_seq.shape[1]
    d_y = L2_Y_DIM
    d_phi = d_y + r + 1
    d_u1 = r + 1

    delta_path_calib = np.zeros(G, dtype=np.float64)
    delta_intra_surge = np.zeros(G, dtype=np.float64)
    intra_innov_trace = np.zeros(G, dtype=np.float64)
    intra_ramp_coh_trace = np.zeros(G, dtype=np.float64)
    intra_vde_rate_trace = np.zeros(G, dtype=np.float64)
    anchor_frozen_trace = np.zeros(G, dtype=np.int8)
    delta_u_out = np.zeros((G, r), dtype=np.float64)
    gate_trace = np.zeros(G, dtype=np.int8)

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

    b_r_anchor = prefix_ref_r
    ema12_r = r_base_seq[0] if (G > 0 and math.isfinite(r_base_seq[0])) else prefix_ref_r
    b_p_anchor = np.zeros(5, dtype=np.float64)
    b_t_anchor = np.zeros(4, dtype=np.float64)
    p_s_ema = np.zeros(5, dtype=np.float64)
    consec_slope = np.zeros(5, dtype=np.int32)
    if G > 0:
        for p in range(5):
            b_p_anchor[p] = p_slow_seq[0, p]
            p_s_ema[p] = p_slow_seq[0, p]
        for g in range(4):
            b_t_anchor[g] = thm_seq[0, g]

    b_vde_anchor = 0.0
    vde_combo_hist = np.zeros(horizon_H, dtype=np.float64)
    p1_prev = 0.0
    p2_prev = 0.0
    p5_prev = 0.0
    n_anchor_updates = 0
    anchor_frozen = False
    ch_healthy = np.ones(F_dim, dtype=np.int8)
    dp_tmp = np.zeros(5, dtype=np.float64)
    dt_tmp = np.zeros(4, dtype=np.float64)
    vp_tmp = np.zeros(5, dtype=np.float64)

    q_y_hat = np.zeros((horizon_H, d_y), dtype=np.float64)
    q_u_hat = np.zeros((horizon_H, r), dtype=np.float64)
    q_phi = np.zeros((horizon_H, d_phi), dtype=np.float64)
    q_u1 = np.zeros((horizon_H, d_u1), dtype=np.float64)

    Py_x = np.zeros(d_phi, dtype=np.float64)
    ky = np.zeros(d_phi, dtype=np.float64)
    Pu_x = np.zeros(d_u1, dtype=np.float64)
    ku = np.zeros(d_u1, dtype=np.float64)

    y_cur = np.zeros(d_y, dtype=np.float64)
    phi_cur = np.zeros(d_phi, dtype=np.float64)
    u1_cur = np.zeros(d_u1, dtype=np.float64)
    e_y = np.zeros(d_y, dtype=np.float64)
    e_u = np.zeros(r, dtype=np.float64)
    z_y_pos_dead = np.zeros(d_y, dtype=np.float64)

    hot_start_bypass = False
    n_s0_updates = 0
    innov_prev = 0.0
    ramp_coh_prev = 0.0
    vde_rate_prev = 0.0
    q_proc = max((1.0 - rls_lambda) * rls_init_p, 1e-5)
    obs_r = max(0.0001, rls_obs_noise)

    for t in range(G):
        for j in range(F_dim):
            ch_healthy[j] = 1
        if fm_seq[t, 0] < 0.5:
            for k in range(len(bt_mask_idx)):
                ch_healthy[bt_mask_idx[k]] = 0
        if fm_seq[t, 1] < 0.5:
            for k in range(len(ciii_mask_idx)):
                ch_healthy[ciii_mask_idx[k]] = 0
        if fm_seq[t, 2] < 0.5:
            for k in range(len(mir_mask_idx)):
                ch_healthy[mir_mask_idx[k]] = 0

        p1_sum = 0.0
        for k in range(len(p1_fast_idx)):
            fi = p1_fast_idx[k]
            if ch_healthy[fi] != 0:
                xv = X_seq[t, fi]
                if math.isfinite(xv):
                    xv = min(10.0, max(-10.0, xv))
                    av = math.asinh(xv)
                    if av > 0.0:
                        p1_sum += av
        p1_fast = p1_sum / float(max(1, len(p1_fast_idx)))

        p2_sum = 0.0
        for k in range(len(p2_fast_idx)):
            fi = p2_fast_idx[k]
            if ch_healthy[fi] != 0:
                xv = X_seq[t, fi]
                if math.isfinite(xv):
                    xv = min(10.0, max(-10.0, xv))
                    av = math.asinh(xv)
                    if av > 0.0:
                        p2_sum += av
        p2_fast = p2_sum / float(max(1, len(p2_fast_idx)))

        p5_sum = 0.0
        for k in range(len(p5_fast_idx)):
            fi = p5_fast_idx[k]
            if ch_healthy[fi] != 0:
                xv = X_seq[t, fi]
                if math.isfinite(xv):
                    xv = min(10.0, max(-10.0, xv))
                    av = math.asinh(xv)
                    if av > 0.0:
                        p5_sum += av
        p5_fast = p5_sum / float(max(1, len(p5_fast_idx)))

        vde_combo_cur = 0.50 * p2_fast + 0.30 * p1_fast + 0.20 * p5_fast
        if t == 0:
            b_vde_anchor = vde_combo_cur
            p1_prev = p1_fast
            p2_prev = p2_fast
            p5_prev = p5_fast

        for p in range(5):
            y_cur[p] = p_slow_seq[t, p]
            phi_cur[p] = p_slow_seq[t, p]
        r_cur = r_base_seq[t] if math.isfinite(r_base_seq[t]) else 0.0
        if t > 0:
            ema12_r = (11.0 / 13.0) * ema12_r + (2.0 / 13.0) * r_cur
        y_cur[5] = r_cur
        phi_cur[5] = r_cur
        for j in range(r):
            phi_cur[d_y + j] = u_seq[t, j]
            u1_cur[j] = u_seq[t, j]
        phi_cur[d_y + r] = 1.0
        u1_cur[r] = 1.0

        if not use_fast_intra or t <= ramp_start:
            rho = 0.0
        else:
            rho = float(t - ramp_start) / float(ramp_steps if ramp_steps > 0 else 1)
            rho = min(rho, 1.0)

        if t < 6 and (r_cur >= hot_start_gate and coh_seq[t] >= coh_guard):
            hot_start_bypass = True

        n_ramping = 0
        for p in range(5):
            vp_tmp[p] = 0.0
        if t > 0:
            for p in range(5):
                old_ema = p_s_ema[p]
                new_ema = 0.60 * old_ema + 0.40 * p_slow_seq[t, p]
                p_s_ema[p] = new_ema
                dp_ema = new_ema - old_ema
                dp_raw = p_slow_seq[t, p] - p_slow_seq[t - 1, p]
                vp_tmp[p] = max(0.0, dp_ema)
                above_anc = (p_slow_seq[t, p] - b_p_anchor[p]) > 0.02
                if dp_ema > slope_eps and dp_raw > 0.0 and above_anc:
                    consec_slope[p] += 1
                else:
                    consec_slope[p] = 0
                if consec_slope[p] >= slope_consec_min:
                    n_ramping += 1
            if n_ramping >= slope_path_min:
                anchor_frozen = True

        wm_freeze_t = wm_res_energy[t] >= wm_anchor_freeze_thr

        coh_c = min(3.0, max(0.0, coh_seq[t]))
        coh_mult = 0.60 + 0.40 * (coh_c / 3.0)

        has_arrival = t >= horizon_H
        slot = t % horizon_H
        s_raw_unshifted = 0.0
        s_innov_dead = 0.0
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
                zp_raw = (ej / sj) if ej > 0.0 else 0.0
                z_y_pos_dead[j] = (zp_raw - deadzone_low) if zp_raw > deadzone_low else 0.0

            for j in range(r):
                eu = u_seq[t, j] - q_u_hat[slot, j]
                if not math.isfinite(eu):
                    eu = 0.0
                elif eu > 10.0:
                    eu = 10.0
                elif eu < -10.0:
                    eu = -10.0
                e_u[j] = eu

            top1_d = 0.0
            top2_d = 0.0
            top1_r = 0.0
            top2_r = 0.0
            for p in range(5):
                zpd = z_y_pos_dead[p]
                if zpd >= top1_d:
                    top2_d = top1_d
                    top1_d = zpd
                elif zpd > top2_d:
                    top2_d = zpd
                zpr = max(0.0, e_y[p]) / max(sigma_floor, sigma_y[p])
                if zpr >= top1_r:
                    top2_r = top1_r
                    top1_r = zpr
                elif zpr > top2_r:
                    top2_r = zpr

            zr5 = max(0.0, e_y[5]) / max(sigma_floor, sigma_y[5])
            s_raw_unshifted = (0.55 * zr5 + 0.45 * 0.5 * (top1_r + top2_r)) * coh_mult
            s_innov_dead = (0.55 * z_y_pos_dead[5] + 0.45 * 0.5 * (top1_d + top2_d)) * coh_mult
            dyn_innov_t = max(s_raw_unshifted, abs(e_y[5]) / max(sigma_floor, sigma_y[5]))
            innov_t = (1.0 - surprise_ema_alpha) * innov_prev + surprise_ema_alpha * math.log1p(s_innov_dead)
            innov_prev = innov_t
        else:
            innov_t = (1.0 - surprise_ema_alpha) * innov_prev
            innov_prev = innov_t

        if not use_fast_intra or ext_gate[t] == 0:
            g_stat = 0
        elif ext_gate[t] == 1:
            g_stat = 1
        else:
            r_lag = r_base_seq[t - horizon_H] if t >= horizon_H else r_cur
            dr_loc = abs(r_cur - r_lag)
            coh_lim = max(coh_guard, 2.20) if t < prefix_steps else coh_guard
            dr_lim = max(delta_r_stat, 1.20) if t < prefix_steps else delta_r_stat
            if (
                hot_start_bypass
                or (coh_seq[t] >= coh_lim)
                or (dr_loc > dr_lim)
                or (t >= prefix_steps and ((r_cur >= max(r_guard, 4.20)) or (dyn_innov_t >= tau_stat)))
            ):
                g_stat = 0
            else:
                g_stat = 1
        gate_trace[t] = g_stat

        if g_stat == 1:
            n_s0_updates += 1
            if (not anchor_frozen) and (not wm_freeze_t) and (not hot_start_bypass) and has_arrival and n_ramping == 0:
                r_delayed = r_base_seq[t - horizon_H]
                if math.isfinite(r_delayed) and r_delayed < quiet_gate:
                    old_br = b_r_anchor
                    if n_anchor_updates == 0:
                        b_r_anchor = r_delayed
                        for p in range(5):
                            b_p_anchor[p] = p_slow_seq[t - horizon_H, p]
                        for g in range(4):
                            b_t_anchor[g] = thm_seq[t - horizon_H, g]
                        b_vde_anchor = vde_combo_hist[slot]
                    else:
                        eta_a = anchor_eta_early if t < prefix_steps else anchor_eta_late
                        b_r_anchor = (1.0 - eta_a) * old_br + eta_a * r_delayed
                        for p in range(5):
                            b_p_anchor[p] = (1.0 - eta_a) * b_p_anchor[p] + eta_a * p_slow_seq[t - horizon_H, p]
                        for g in range(4):
                            b_t_anchor[g] = (1.0 - eta_a) * b_t_anchor[g] + eta_a * thm_seq[t - horizon_H, g]
                        b_vde_anchor = (1.0 - eta_a) * b_vde_anchor + eta_a * vde_combo_hist[slot]
                    n_anchor_updates += 1

            if has_arrival:
                _joseph_spd_step(P_y, q_phi[slot], q_proc, obs_r, rls_init_p, 10.0, Py_x, ky)
                wy_fro_sq = 0.0
                for i in range(d_y):
                    ei = e_y[i]
                    for j in range(d_phi):
                        dw = step_scale * ei * ky[j]
                        nw = (1.0 - decay_to_prior) * (W_y[i, j] + dw) + decay_to_prior * W_y_prior[i, j]
                        W_y[i, j] = nw
                        dp = nw - W_y_prior[i, j]
                        wy_fro_sq += dp * dp
                if wy_fro_sq > max_fro_norm * max_fro_norm:
                    sc_y = max_fro_norm / math.sqrt(wy_fro_sq)
                    for i in range(d_y):
                        for j in range(d_phi):
                            W_y[i, j] = W_y_prior[i, j] + sc_y * (W_y[i, j] - W_y_prior[i, j])

                _joseph_spd_step(P_u, q_u1[slot], q_proc, obs_r, rls_init_p, 10.0, Pu_x, ku)
                wu_fro_sq = 0.0
                for i in range(r):
                    eui = e_u[i]
                    for j in range(d_u1):
                        dwu = step_scale * eui * ku[j]
                        nwu = (1.0 - decay_to_prior) * (W_u[i, j] + dwu) + decay_to_prior * W_u_prior[i, j]
                        W_u[i, j] = nwu
                        dpu = nwu - W_u_prior[i, j]
                        wu_fro_sq += dpu * dpu
                if wu_fro_sq > max_fro_norm * max_fro_norm:
                    sc_u = max_fro_norm / math.sqrt(wu_fro_sq)
                    for i in range(r):
                        for j in range(d_u1):
                            W_u[i, j] = W_u_prior[i, j] + sc_u * (W_u[i, j] - W_u_prior[i, j])

                for j in range(d_y):
                    ns = 0.94 * sigma_y[j] + 0.06 * abs(e_y[j])
                    sigma_y[j] = min(6.0, max(sigma_floor, ns))

        if use_fast_intra:
            for p in range(5):
                dp_tmp[p] = max(0.0, p_slow_seq[t, p] - b_p_anchor[p])
            for ii in range(1, 5):
                kv = dp_tmp[ii]
                jj = ii - 1
                while jj >= 0 and dp_tmp[jj] > kv:
                    dp_tmp[jj + 1] = dp_tmp[jj]
                    jj -= 1
                dp_tmp[jj + 1] = kv
            p_cons_raw = 0.5 * (dp_tmp[2] + dp_tmp[3])
            p_cons = max(0.0, p_cons_raw - p_cons_deadzone)

            for g in range(4):
                dt_tmp[g] = max(0.0, thm_seq[t, g] - b_t_anchor[g])
            for ii in range(1, 4):
                kv = dt_tmp[ii]
                jj = ii - 1
                while jj >= 0 and dt_tmp[jj] > kv:
                    dt_tmp[jj + 1] = dt_tmp[jj]
                    jj -= 1
                dt_tmp[jj + 1] = kv
            t_cons = max(0.0, 0.5 * (dt_tmp[1] + dt_tmp[2]) - t_cons_deadzone)

            for ii in range(1, 5):
                kv = vp_tmp[ii]
                jj = ii - 1
                while jj >= 0 and vp_tmp[jj] > kv:
                    vp_tmp[jj + 1] = vp_tmp[jj]
                    jj -= 1
                vp_tmp[jj + 1] = kv
            slope_cons = max(0.0, 0.5 * (vp_tmp[3] + vp_tmp[4]) - slope_eps)
            mom_gate = 1.0 if (anchor_frozen or wm_freeze_t or p_cons > 0.0) else 0.0
            ramp_coh_inst = (p_cons + 0.65 * t_cons + 1.5 * mom_gate * slope_cons) * coh_mult
            ramp_coh_t = 0.45 * ramp_coh_prev + 0.55 * ramp_coh_inst
            ramp_coh_prev = ramp_coh_t

            vde_exc = max(0.0, vde_combo_cur - b_vde_anchor - vde_deadzone)
            vde_acc_raw = (
                0.50 * max(0.0, p2_fast - p2_prev)
                + 0.30 * max(0.0, p1_fast - p1_prev)
                + 0.20 * max(0.0, p5_fast - p5_prev)
            )
            vde_acc = max(0.0, vde_acc_raw - vde_accel_deadzone)
            vde_rate_t = 0.45 * vde_rate_prev + 0.55 * (vde_exc + 1.4 * vde_acc)
            vde_rate_prev = vde_rate_t

            intra_innov_trace[t] = innov_t
            intra_ramp_coh_trace[t] = ramp_coh_t
            intra_vde_rate_trace[t] = vde_rate_t

            if rho > 0.0:
                if n_anchor_updates > 0:
                    b_exc = min(4.5, max(0.0, b_r_anchor - prefix_ref_r))
                    delta_cal = -prefix_alpha_r * b_exc
                else:
                    delta_cal = 0.0
                sh12 = r_cur - ema12_r
                spike_exc = sh12 - spike_deadzone
                spike_damp = (-spike_damp_w * spike_exc / (1.0 + 0.8 * p_cons_raw)) if (spike_damp_w > 0.0 and spike_exc > 0.0) else 0.0
                delta_path_calib[t] = rho * (delta_cal + spike_damp)

                surge_raw = surge_ramp_w * ramp_coh_t + surge_innov_w * innov_t + surge_vde_w * vde_rate_t
                if surge_raw > 0.0:
                    cap_s = max(surge_cap, 1e-3)
                    delta_intra_surge[t] = rho * surge_scale_mult * cap_s * math.tanh(surge_raw / cap_s)

        anchor_frozen_trace[t] = 1 if (anchor_frozen or wm_freeze_t) else 0

        for i in range(r):
            du_i = 0.0
            for j in range(d_u1):
                du_i += W_u[i, j] * u1_cur[j]
            du_i = min(3.0, max(-3.0, du_i))
            delta_u_out[t, i] = rho * du_i if use_fast_intra else 0.0
            q_u_hat[slot, i] = u_base_fcast[t, i] + du_i

        for i in range(d_y):
            dy_i = 0.0
            for j in range(d_phi):
                dy_i += W_y[i, j] * phi_cur[j]
            dy_i = min(6.0, max(-6.0, dy_i))
            q_y_hat[slot, i] = y_base_fcast[t, i] + dy_i

        for j in range(d_phi):
            q_phi[slot, j] = phi_cur[j]
        for j in range(d_u1):
            q_u1[slot, j] = u1_cur[j]
        vde_combo_hist[slot] = vde_combo_cur
        p1_prev = p1_fast
        p2_prev = p2_fast
        p5_prev = p5_fast

    return (
        delta_path_calib,
        delta_intra_surge,
        intra_innov_trace,
        intra_ramp_coh_trace,
        intra_vde_rate_trace,
        anchor_frozen_trace,
        delta_u_out,
        gate_trace,
        n_s0_updates,
        hot_start_bypass,
    )


def apply_wm_v7_intrashot(
    net: PhysTTWMNet,
    X_np: np.ndarray,
    fm_np: np.ndarray,
    h1: torch.Tensor,
    r_base_seq: np.ndarray,
    p_slow_seq: np.ndarray,
    thm_seq: np.ndarray,
    coh_seq: np.ndarray,
    wm_res_energy: np.ndarray,
    cfg: PhysTTWMConfig,
    warm_prior: Mapping[str, Any],
    *,
    state_gate: np.ndarray | None = None,
    p_slow_t: torch.Tensor | None = None,
    r_base_t: torch.Tensor | None = None,
    surge_scale_mult: float = 1.0,
    surge_cap: float | None = None,
    prefix_ref_r: float | None = None,
) -> dict[str, np.ndarray | int | bool]:
    """Run exact `v7` causal quiet-anchor + precursor surge kernel coupled with 23-ch WM anchor freeze."""
    seq_len = len(X_np)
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
        u_t, u_fc_t, _, y_fc_t = net.intra_engine.extract_latent_and_forecasts(h1, p_t, r_t)
        packed = torch.cat([u_t[0], u_fc_t[0], y_fc_t[0]], dim=-1).detach().cpu().numpy().astype(np.float64)
        r_dim = net.intra_engine.fast_rank
        u_np = np.ascontiguousarray(packed[:, :r_dim])
        u_fc_np = np.ascontiguousarray(packed[:, r_dim : 2 * r_dim])
        y_fc_np = np.ascontiguousarray(packed[:, 2 * r_dim :])

    ext_gate = (
        np.full(seq_len, -1, dtype=np.int8)
        if state_gate is None
        else np.where(np.asarray(state_gate, dtype=np.int8) > 0, 1, 0).astype(np.int8)
    )
    fm_clean = np.where(np.isfinite(fm_np), np.clip(fm_np, 0.0, 1.0), 0.0).astype(np.float64)
    (
        d_calib,
        d_surge,
        innov_tr,
        ramp_tr,
        vde_tr,
        frz_tr,
        _du_out,
        gate_tr,
        n_s0_upd,
        hot_bypass,
    ) = _wm_v7_intrashot_kernel(
        np.ascontiguousarray(X_np, dtype=np.float64),
        np.ascontiguousarray(fm_clean, dtype=np.float64),
        np.ascontiguousarray(r_base_seq, dtype=np.float64),
        np.ascontiguousarray(p_slow_seq, dtype=np.float64),
        np.ascontiguousarray(thm_seq, dtype=np.float64),
        np.ascontiguousarray(coh_seq, dtype=np.float64),
        u_np,
        y_fc_np,
        u_fc_np,
        np.ascontiguousarray(wm_res_energy, dtype=np.float64),
        ext_gate,
        _BT_MASK_IDX_NP,
        _CIII_MASK_IDX_NP,
        _MIR_MASK_IDX_NP,
        _V7_P1_IDX_NP,
        _V7_P2_IDX_NP,
        _V7_P5_IDX_NP,
        bool(cfg.use_fast_intra),
        int(cfg.forecast_horizon_steps),
        int(cfg.fast_prefix_steps),
        int(cfg.fast_ramp_start),
        int(cfg.fast_ramp_steps),
        float(cfg.fast_v7_quiet_gate),
        float(cfg.wm_anchor_freeze_thr),
        float(cfg.fast_v7_slope_eps),
        int(cfg.fast_v7_slope_consec_min),
        int(cfg.fast_v7_slope_path_min),
        float(cfg.fast_prefix_alpha_r),
        float(cfg.fast_prefix_ref_r if prefix_ref_r is None else prefix_ref_r),
        float(cfg.fast_spike_damp_w),
        float(cfg.fast_spike_deadzone),
        float(cfg.fast_v7_anchor_eta_early),
        float(cfg.fast_v7_anchor_eta_late),
        float(cfg.fast_v7_deadzone_low),
        float(cfg.fast_v7_p_cons_deadzone),
        float(cfg.fast_v7_t_cons_deadzone),
        float(cfg.fast_v7_vde_deadzone),
        float(cfg.fast_v7_vde_accel_deadzone),
        float(cfg.fast_v7_surge_ramp_w),
        float(cfg.fast_v7_surge_innov_w),
        float(cfg.fast_v7_surge_vde_w),
        float(surge_cap if surge_cap is not None else cfg.fast_v7_surge_cap),
        float(surge_scale_mult),
        float(cfg.fast_r_guard),
        float(cfg.fast_hot_start_gate),
        float(cfg.fast_coh_guard),
        float(cfg.fast_tau_stat),
        float(cfg.fast_delta_r_stat),
        float(cfg.fast_rls_lambda),
        float(cfg.fast_rls_init_p),
        float(cfg.fast_rls_obs_noise),
        float(cfg.fast_step_scale),
        float(cfg.fast_decay_to_prior),
        float(cfg.fast_max_fro_norm),
        float(cfg.surprise_sigma_floor),
        float(cfg.surprise_ema_alpha),
        np.asarray(warm_prior["W_y_prior"], dtype=np.float64),
        np.asarray(warm_prior["W_u_prior"], dtype=np.float64),
        np.asarray(warm_prior["sigma_y_prior"], dtype=np.float64),
        np.asarray(warm_prior["b_ref_p_prior"], dtype=np.float64),
    )
    return {
        "delta_path_calib": d_calib,
        "delta_intra_surge": d_surge,
        "intra_innov_trace": innov_tr,
        "intra_ramp_coh_trace": ramp_tr,
        "intra_vde_rate_trace": vde_tr,
        "anchor_frozen_trace": frz_tr,
        "gate_trace": gate_tr,
        "n_s0_updates": int(n_s0_upd),
        "hot_start_bypass": bool(hot_bypass),
    }


class WorldModelIntraTTT:
    """Strictly causal chunked online SGD over shared `Block-2` (`wm_head` frozen, 0 target labels).

    - Snapshots shared `Block-2` weights (`>= 65,000` params) before each shot and restores
      every byte in `finally:` (`0.0` drift, SHA-256 immutable). `WorldModelHead` stays frozen
      so adapting to 23-ch `H`-ms errors must pull shared `h2(t)` back onto the physics manifold.
    - Covers full long-pulse flat-top (`ttt_chunk_steps=36`, `ttt_max_updates=40`, strided cadence)
      with per-step causal gating (no permanent latch) and causal quiet drift calibration `b_quiet(t)`.
    """

    def __init__(self, cfg: PhysTTWMConfig) -> None:
        self.cfg = cfg

    @staticmethod
    def select_ttt_params(net: PhysTTWMNet) -> list[nn.Parameter]:
        """Select shared `Block-2` weights (`>= 65k` params); `WorldModelHead` stays strictly frozen."""
        params: list[nn.Parameter] = []
        for name, p in net.block2.named_parameters():
            if ".lora_A" in name or ".lora_B" in name or name.endswith("slow_pathway_gate_delta"):
                continue
            params.append(p)
        return params

    def run_shot(
        self,
        net: PhysTTWMNet,
        h1: torch.Tensor,                      # (1, G, 6, d)
        basis_dict: Mapping[str, torch.Tensor],
        tc_t: torch.Tensor,                    # (1, G, 24)
        dx_obs_t: torch.Tensor,                # (1, G, 23)
        valid_obs_t: torch.Tensor,             # (1, G, 23)
        r_base_seq: np.ndarray,                # (G,)
        ext_gate: np.ndarray | None,           # (G,) int8 or None
        *,
        r_b2_act: int,
        use_head_act: bool,
        pos_cap: float,
        neg_cap: float,
        clip_v: float,
        v0_shift: float = 0.0,
        v0_scale: float = 1.0,
        mem_bank_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        query_shot_ranks: torch.Tensor | int | None = None,
        slow_head_states: Sequence[Mapping[str, torch.Tensor]] | None = None,
        r_base_m0_seq: np.ndarray | None = None,
        p_slow_seq: np.ndarray | None = None,
        thm_seq: np.ndarray | None = None,
        coh_seq: np.ndarray | None = None,
        X_np: np.ndarray | None = None,
        fm_np: np.ndarray | None = None,
        return_pathway_attn: bool = False,
    ) -> dict[str, Any]:
        cfg = self.cfg
        seq_len = int(h1.shape[1])
        dev = h1.device
        if seq_len == 0:
            e1 = np.empty(0, dtype=np.float64)
            e1_f32 = np.empty(0, dtype=np.float32)
            return {
                "total_logit": e1,
                "logits_3h": np.empty((0, 3), dtype=np.float64),
                "p_logits": np.empty((0, N_PATHWAYS), dtype=np.float64),
                "g_logit": e1,
                "wm_res_logit": e1,
                "mem_delta_logit": e1,
                "res_energy": e1_f32,
                "group_scores": np.empty((0, N_WM_GROUPS), dtype=np.float32),
                "e_abs_norm": np.empty((0, N_WM_CHANNELS), dtype=np.float32),
                "attn_wm_to_paths": np.empty((0, N_TOKENS_V5), dtype=np.float32),
                "anchor_frozen_trace": np.empty(0, dtype=np.int8),
                "intra_baseline_calib": e1,
                "intra_ttt_surprise": e1,
                "attn_5x5": None,
                "attn_6x6": None,
                "wm_ttt_n_params_updated": 0,
                "wm_ttt_n_steps": 0,
                "wm_ttt_delta_l2_norm": 0.0,
                "wm_ttt_loss_init": 0.0,
                "wm_ttt_loss_final": 0.0,
                "wm_residual_energy_peak": 0.0,
                "wm_channel_residual_peak_23": np.zeros(N_WM_CHANNELS, dtype=np.float32),
                "wm_group_residual_peak_5": np.zeros(N_WM_GROUPS, dtype=np.float32),
            }

        chunk_steps = max(4, int(cfg.ttt_chunk_steps))
        w_ttt = max(8, int(cfg.ttt_window_steps))
        max_updates = max(0, int(cfg.ttt_max_updates))
        update_stride = max(1, int(cfg.ttt_update_every_n_chunks))
        horizon_ms = int(cfg.horizon_ms)
        stride = int(cfg.stride)
        d_steps = max(1, math.ceil(float(horizon_ms) / float(stride)))
        ttt_lr = float(cfg.ttt_lr)
        lam_anc = float(cfg.ttt_lambda_anchor)
        grad_clip = float(cfg.ttt_grad_clip)
        quiet_gate = float(cfg.ttt_quiet_gate)
        abs_gate = float(cfg.ttt_energy_abs_gate)
        jump_ratio = float(cfg.ttt_energy_jump_ratio)
        min_v_frac = float(cfg.ttt_quiet_min_valid_frac)
        warmup_steps = max(1, int(cfg.ttt_warmup_steps))
        eb_k = float(max(1.0, cfg.ttt_eb_prior_k))
        scale_floor = float(max(0.10, cfg.wm_scale_floor))
        sat_cap = float(max(0.5, cfg.wm_sat_cap))
        half_life_ms = float(max(1.0, cfg.wm_persist_half_life_ms))
        alpha_p = 1.0 - math.exp(-float(stride) / half_life_ms)
        one_m_ap = 1.0 - alpha_p
        overlap = max(0, int(cfg.window_len) - 1)

        ttt_params = self.select_ttt_params(net)
        snapshot = [p.detach().clone() for p in ttt_params]
        orig_req_grad = [bool(p.requires_grad) for p in ttt_params]

        if net.training:
            net.eval()
        for p in ttt_params:
            p.requires_grad_(True)
            p.grad = None

        src_scale_np = net.head.wm_scale_quiet.detach().cpu().numpy().astype(np.float64)
        src_scale_np = np.maximum(src_scale_np, scale_floor)
        src_u_quiet_np = net.head.wm_u_quiet_mean.detach().cpu().numpy().astype(np.float64)
        src_u_quiet_np = np.clip(src_u_quiet_np, 0.0, sat_cap * 0.8)
        quiet_e_ref = max(0.20, float(net.head.wm_energy_quiet_ref.detach().cpu().item()))

        ema_abs_e = src_scale_np.copy()
        ema_quiet_u = src_u_quiet_np.copy()
        u_signed_p = np.zeros(N_WM_CHANNELS, dtype=np.float64)
        u_abs_p = np.zeros(N_WM_CHANNELS, dtype=np.float64)
        n_quiet_obs = 0.0

        dx_obs_np = dx_obs_t[0].detach().cpu().numpy().astype(np.float64)
        valid_obs_np = valid_obs_t[0].detach().cpu().numpy().astype(np.float64)
        valid_bool_np = valid_obs_np > 0.5
        n_valid_np = valid_obs_np.sum(axis=1)
        gmat_np = net.head.wm_group_mat.detach().cpu().numpy().astype(np.float64)  # (23, 5)
        g_counts_np = valid_obs_np @ gmat_np  # (G, 5)

        u_signed_p_seq_np = np.zeros((seq_len, N_WM_CHANNELS), dtype=np.float32)
        excess_seq_np = np.zeros((seq_len, N_WM_CHANNELS), dtype=np.float32)
        res_energy_seq_np = np.zeros(seq_len, dtype=np.float32)
        group_scores_seq_np = np.zeros((seq_len, N_WM_GROUPS), dtype=np.float32)
        has_obs_seq_np = (n_valid_np > 0.0).astype(np.float32)
        anchor_frozen_np = np.zeros(seq_len, dtype=np.int8)
        q_eligible_np = np.zeros(seq_len, dtype=bool)
        orig_quiet_np = np.zeros(seq_len, dtype=bool)
        if seq_len > d_steps:
            orig_quiet_np[d_steps:] = r_base_seq[:-d_steps] < quiet_gate
            if ext_gate is not None:
                orig_quiet_np[d_steps:] &= (ext_gate[:-d_steps] != 0) & (ext_gate[d_steps:] != 0)

        h2_chunks: list[torch.Tensor] = []
        a5_chunks: list[torch.Tensor] = []
        a6_chunks: list[torch.Tensor] = []
        dx_hat_buf = torch.empty((1, seq_len, N_WM_CHANNELS), dtype=torch.float32, device=dev)
        loss_tensors: list[torch.Tensor] = []
        updated_param_ids: set[int] = set()
        updates_done = 0
        chunk_idx = 0
        loss_init = 0.0
        loss_final = 0.0
        delta_l2_norm = 0.0
        n_params_updated = 0

        def _update_causal_quiet_state(t0_c: int, t1_c: int) -> None:
            nonlocal ema_abs_e, ema_quiet_u, u_signed_p, u_abs_p, n_quiet_obs, quiet_e_ref
            del_c_t = _align_window_gpu(dx_hat_buf, t0_c, t1_c, horizon_ms, stride, d_steps)
            del_c_np = del_c_t[0].detach().cpu().numpy().astype(np.float64)
            inv_min_v = min_v_frac * float(N_WM_CHANNELS)
            inv_sat = 1.0 / sat_cap

            pos_sub = 0
            tot_span = t1_c - t0_c
            while pos_sub < tot_span:
                end_sub = min(tot_span, pos_sub + chunk_steps)
                a = t0_c + pos_sub
                b = t0_c + end_sub
                len_sub = end_sub - pos_sub

                denom_eb = eb_k + n_quiet_obs
                sc_cur = np.maximum((eb_k * src_scale_np + n_quiet_obs * ema_abs_e) / denom_eb, scale_floor)
                mu_q_cur = (eb_k * src_u_quiet_np + n_quiet_obs * ema_quiet_u) / denom_eb

                vf_sub = valid_obs_np[a:b]
                n_v_sub = n_valid_np[a:b]
                orig_sub = orig_quiet_np[a:b]
                e_sub = vf_sub * (dx_obs_np[a:b] - del_c_np[pos_sub:end_sub])
                u_sgn_sub = vf_sub * (sat_cap * np.tanh((e_sub * inv_sat) / sc_cur[None, :]))
                u_abs_sub = np.abs(u_sgn_sub)

                u_sp_blk = np.empty((len_sub, N_WM_CHANNELS), dtype=np.float64)
                u_ap_blk = np.empty((len_sub, N_WM_CHANNELS), dtype=np.float64)
                for loc_i in range(len_sub):
                    u_signed_p *= one_m_ap
                    u_signed_p += alpha_p * u_sgn_sub[loc_i]
                    u_abs_p *= one_m_ap
                    u_abs_p += alpha_p * u_abs_sub[loc_i]
                    u_sp_blk[loc_i] = u_signed_p
                    u_ap_blk[loc_i] = u_abs_p

                excess_blk = vf_sub * np.maximum(u_ap_blk - mu_q_cur[None, :], 0.0)
                sq_sum_blk = np.einsum("tc,tc->t", excess_blk, excess_blk)
                has_obs_blk = n_v_sub > 0.0
                res_e_blk = np.where(has_obs_blk, np.sqrt(sq_sum_blk / np.maximum(n_v_sub, 1.0) + 1e-8), 0.0)

                u_signed_p_seq_np[a:b] = u_sp_blk.astype(np.float32)
                excess_seq_np[a:b] = excess_blk.astype(np.float32)
                res_energy_seq_np[a:b] = res_e_blk.astype(np.float32)
                gc_blk = g_counts_np[a:b]
                g_sum_blk = excess_blk @ gmat_np
                group_scores_seq_np[a:b] = np.where(
                    gc_blk > 0.0, g_sum_blk / np.maximum(gc_blk, 1.0), 0.0
                ).astype(np.float32)

                res_list = res_e_blk.tolist()
                has_list = has_obs_blk.tolist()
                nv_list = n_v_sub.tolist()
                orig_list = orig_sub.tolist()
                is_q_sub = np.zeros(len_sub, dtype=bool)
                for loc_i in range(len_sub):
                    tau = a + loc_i
                    has_o = bool(has_list[loc_i])
                    e_rms_exc = float(res_list[loc_i])
                    e_ok = (
                        (not has_o)
                        or (n_quiet_obs < float(warmup_steps))
                        or (tau < d_steps + warmup_steps)
                        or (e_rms_exc < max(abs_gate, jump_ratio * quiet_e_ref))
                    )
                    step_quiet = bool(orig_list[loc_i]) and e_ok
                    anchor_frozen_np[tau] = 0 if step_quiet else 1
                    is_q = step_quiet and (float(nv_list[loc_i]) >= inv_min_v)
                    q_eligible_np[tau] = is_q
                    is_q_sub[loc_i] = is_q and has_o
                    if is_q and has_o:
                        if n_quiet_obs < float(warmup_steps):
                            w_cnt = n_quiet_obs + 1.0
                            clamped_e = min(max(e_rms_exc, 0.15), 2.0)
                            quiet_e_ref = (
                                (quiet_e_ref * n_quiet_obs + clamped_e) / w_cnt
                                if n_quiet_obs > 0.0
                                else clamped_e
                            )
                        else:
                            quiet_e_ref = 0.90 * quiet_e_ref + 0.10 * min(
                                max(e_rms_exc, 0.15), quiet_e_ref * 1.25
                            )
                        n_quiet_obs = min(n_quiet_obs + 1.0, 200.0)

                if bool(np.any(is_q_sub)):
                    vm_q = valid_bool_np[a:b][is_q_sub]
                    abs_q = np.abs(e_sub[is_q_sub])
                    uap_q = u_ap_blk[is_q_sub]
                    for q_r in range(vm_q.shape[0]):
                        vm_b = vm_q[q_r]
                        ema_abs_e = np.where(
                            vm_b, 0.96 * ema_abs_e + 0.04 * np.maximum(abs_q[q_r], scale_floor), ema_abs_e
                        )
                        ema_quiet_u = np.where(vm_b, 0.96 * ema_quiet_u + 0.04 * uap_q[q_r], ema_quiet_u)
                pos_sub = end_sub

        b2 = net.block2
        try:
            with torch.no_grad():
                # Fold active LoRA into Block-2 shared base weights temporarily (0.0 restored in `finally:`)
                if r_b2_act > 0:
                    for mod_name in ("t_q", "t_v", "p_q", "p_v", "ff_w3"):
                        mod = getattr(b2, mod_name, None)
                        if mod is not None and hasattr(mod, "base") and hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                            r_eff = int(min(mod.max_rank, max(0, r_b2_act)))
                            if r_eff > 0:
                                sc_l = mod.alpha / math.sqrt(float(max(4, r_eff)))
                                mod.base.weight.add_((mod.lora_B[:, :r_eff] @ mod.lora_A[:r_eff, :]) * sc_l)
                    anchor_snap = [p.detach().clone() for p in ttt_params]
                else:
                    anchor_snap = snapshot
            param_to_anchor = {id(p): s for p, s in zip(ttt_params, anchor_snap)}

            t0 = 0
            first_update_t1 = seq_len

            def _can_update_at(c_t0: int, c_t1: int, c_idx: int) -> bool:
                if c_t1 >= seq_len or updates_done >= max_updates:
                    return False
                if not ((updates_done < 2) or (c_idx % update_stride == 0)):
                    return False
                if ext_gate is not None and int(ext_gate[c_t1 - 1]) == 0:
                    return False
                w_lo_c = min(c_t0, max(0, c_t0 - overlap, c_t1 - w_ttt))
                if (c_t1 - w_lo_c) < (d_steps + 2):
                    return False
                return bool(np.any(orig_quiet_np[w_lo_c + d_steps : c_t1]))

            while t0 < seq_len:
                if updates_done >= max_updates:
                    lo_rem = max(0, t0 - overlap)
                    with torch.no_grad():
                        h2_rem, a5_r, a6_r = net.run_block2_chunked(
                            h1[:, lo_rem:seq_len].float(),
                            active_rank_b2=0,
                            use_slow_gate=use_head_act,
                            return_pathway_attn=return_pathway_attn,
                        )
                        keep_rem = t0 - lo_rem
                        h2_keep = h2_rem[:, keep_rem:]
                        dx_rem, _ = net.wm_head(h2_keep)
                        h2_chunks.append(h2_keep.detach())
                        dx_hat_buf[:, t0:seq_len] = dx_rem.detach()
                        if return_pathway_attn and a5_r is not None and a6_r is not None:
                            a5_chunks.append(a5_r[:, keep_rem:].detach())
                            a6_chunks.append(a6_r[:, keep_rem:].detach())
                    _update_causal_quiet_state(t0, seq_len)
                    break

                t1 = min(seq_len, t0 + chunk_steps)
                lo_ctx = max(0, t0 - overlap)
                w_lo = min(t0, max(lo_ctx, t1 - w_ttt))
                can_maybe_update = _can_update_at(t0, t1, chunk_idx)

                if can_maybe_update:
                    alibi_ctx = net._get_alibi_bias(t1 - lo_ctx, valid_mask=None)
                    with torch.enable_grad():
                        h2_ctx, a5_c, a6_c = net.block2(
                            h1[:, lo_ctx:t1].float(),
                            alibi_ctx,
                            active_rank=0,
                            use_slow_gate=use_head_act,
                            return_pathway_attn=return_pathway_attn,
                        )
                        h2_win = h2_ctx[:, w_lo - lo_ctx :]
                        dx_w, lv_w = net.wm_head(h2_win)

                        c_off = t0 - w_lo
                        h2_chunks.append(h2_win[:, c_off:].detach())
                        dx_hat_buf[:, t0:t1] = dx_w[:, c_off:].detach()
                        if return_pathway_attn and a5_c is not None and a6_c is not None:
                            a5_chunks.append(a5_c[:, t0 - lo_ctx :].detach())
                            a6_chunks.append(a6_c[:, t0 - lo_ctx :].detach())

                        _update_causal_quiet_state(t0, t1)
                        q_win_np = q_eligible_np[w_lo + d_steps : t1]
                        if bool(np.any(q_win_np)):
                            qm_gpu = torch.from_numpy(q_win_np).to(device=dev, dtype=torch.float32)
                            dxlv_del = _align_tail_fast_torch(
                                torch.cat([dx_w, lv_w], dim=-1), horizon_ms, stride, d_steps
                            )
                            dx_del_t, lv_del_t = dxlv_del.split(N_WM_CHANNELS, dim=-1)
                            l_world = compute_world_model_loss(
                                dx_del_t,
                                lv_del_t,
                                dx_obs_t[:, w_lo + d_steps : t1, :],
                                valid_obs_t[:, w_lo + d_steps : t1, :],
                                huber_delta=float(cfg.world_huber_delta),
                                log_var_min=float(cfg.world_log_var_min),
                                step_weights=qm_gpu.unsqueeze(0),
                                check_empty=False,
                            )
                            loss_tensors.append(l_world.detach())
                            l_world.backward()
                            act_p = [p for p in ttt_params if p.grad is not None]
                            act_g = [p.grad for p in act_p if p.grad is not None]
                            if act_p:
                                with torch.no_grad():
                                    if lam_anc > 0.0:
                                        act_s = [param_to_anchor[id(p)] for p in act_p]
                                        diffs = torch._foreach_sub(act_p, act_s)
                                        torch._foreach_add_(act_g, diffs, alpha=lam_anc)
                                    torch._foreach_clamp_min_(act_g, -grad_clip)
                                    torch._foreach_clamp_max_(act_g, grad_clip)
                                    torch._foreach_sub_(act_p, act_g, alpha=ttt_lr)
                                    torch._foreach_zero_(act_g)
                                for p in act_p:
                                    updated_param_ids.add(id(p))
                                updates_done += 1
                                first_update_t1 = min(first_update_t1, t1)
                    t0 = t1
                    chunk_idx += 1
                else:
                    # Coalesce consecutive non-update chunks (identical Block-2 weights) for fast CUDA inference
                    t1_coal = t1
                    next_idx = chunk_idx + 1
                    while t1_coal < seq_len:
                        nt0 = t1_coal
                        nt1 = min(seq_len, nt0 + chunk_steps)
                        if _can_update_at(nt0, nt1, next_idx):
                            break
                        t1_coal = nt1
                        next_idx += 1
                    with torch.no_grad():
                        h2_ctx, a5_c, a6_c = net.run_block2_chunked(
                            h1[:, lo_ctx:t1_coal].float(),
                            active_rank_b2=0,
                            use_slow_gate=use_head_act,
                            return_pathway_attn=return_pathway_attn,
                        )
                        h2_c = h2_ctx[:, t0 - lo_ctx :]
                        dx_c, _ = net.wm_head(h2_c)
                        h2_chunks.append(h2_c.detach())
                        dx_hat_buf[:, t0:t1_coal] = dx_c.detach()
                        if return_pathway_attn and a5_c is not None and a6_c is not None:
                            a5_chunks.append(a5_c[:, t0 - lo_ctx :].detach())
                            a6_chunks.append(a6_c[:, t0 - lo_ctx :].detach())
                    _update_causal_quiet_state(t0, t1_coal)
                    t0 = t1_coal
                    chunk_idx = next_idx

            if updates_done > 0:
                n_params_updated = sum(p.numel() for p in ttt_params if id(p) in updated_param_ids)
                with torch.no_grad():
                    diffs_fin = torch._foreach_sub(ttt_params, anchor_snap)
                    tot_sq = torch.stack([d.pow(2).sum() for d in diffs_fin]).sum()
                    delta_l2_norm = math.sqrt(max(0.0, float(tot_sq.item())))
                    if loss_tensors:
                        loss_init = float(loss_tensors[0].item())
                        loss_final = float(loss_tensors[-1].item())

            with torch.no_grad():
                h2_full = torch.cat(h2_chunks, dim=1)
                dx_hat_del = _align_window_gpu(dx_hat_buf, 0, seq_len, horizon_ms, stride, d_steps)
                pre_diag = {
                    "u_signed_persist": torch.from_numpy(u_signed_p_seq_np).to(device=dev).unsqueeze(0),
                    "e_abs_norm": torch.from_numpy(excess_seq_np).to(device=dev).unsqueeze(0),
                    "res_energy": torch.from_numpy(res_energy_seq_np).to(device=dev).unsqueeze(0),
                    "group_scores": torch.from_numpy(group_scores_seq_np).to(device=dev).unsqueeze(0),
                    "has_obs": torch.from_numpy(has_obs_seq_np).to(device=dev).unsqueeze(0),
                }
                _ = (slow_head_states, mem_bank_tensors, query_shot_ranks, pos_cap, neg_cap, p_slow_seq, thm_seq, coh_seq, X_np, fm_np)
                dec = net.head(
                    h2_full,
                    basis_dict,
                    tc_t.float(),
                    dx_obs=dx_obs_t.float(),
                    valid_obs=valid_obs_t.float(),
                    dx_hat_delayed=dx_hat_del.float(),
                    precomputed_res_diag=pre_diag,
                    use_slow_head=False,
                    use_wm_residual=True,
                )
                tot_wo_wm_t = (dec["total_logit"][0] - dec["wm_res_logit"][0]).clamp(-clip_v, clip_v)
                tot_wo_wm_np = tot_wo_wm_t.detach().cpu().numpy().astype(np.float64)
                l3h_np = dec["logits_3h"][0].detach().cpu().numpy().astype(np.float64)
                pl_np = dec["p_logits"][0].detach().cpu().numpy().astype(np.float64)
                gl_np = dec["g_logit"][0].detach().cpu().numpy().astype(np.float64)
                wm_res_np = dec["wm_res_logit"][0].detach().cpu().numpy().astype(np.float64)
                mem_d_np = dec["mem_delta_logit"][0].detach().cpu().numpy().astype(np.float64)
                attn_wm_np = dec["attn_wm_to_paths"][0].detach().cpu().numpy().astype(np.float32)
                a5_fin = torch.cat(a5_chunks, dim=1) if a5_chunks else None
                a6_fin = torch.cat(a6_chunks, dim=1) if a6_chunks else None

            # Trust-region bounded Block-2 TTT logit shift (`clip(z_ttt_wo_wm - r_base_m0, -trust_cap, +trust_cap)`)
            trust_cap = float(max(0.05, cfg.ttt_logit_trust_cap))
            b2_shift_ref = tot_wo_wm_np * float(v0_scale) - float(v0_shift)
            ref_m0_np = r_base_seq if r_base_m0_seq is None else (r_base_m0_seq * float(v0_scale) - float(v0_shift))
            if updates_done > 0 and first_update_t1 < seq_len:
                delta_b2_ttt = np.zeros(seq_len, dtype=np.float64)
                delta_b2_ttt[first_update_t1:] = np.clip(
                    b2_shift_ref[first_update_t1:] - ref_m0_np[first_update_t1:],
                    -trust_cap,
                    trust_cap,
                )
            else:
                delta_b2_ttt = np.zeros(seq_len, dtype=np.float64)
            tot_np = np.clip(r_base_seq + delta_b2_ttt + wm_res_np, -clip_v, clip_v)
            intra_surprise_np = delta_b2_ttt + wm_res_np
        finally:
            with torch.no_grad():
                torch._foreach_copy_(ttt_params, snapshot)
                for p, rg in zip(ttt_params, orig_req_grad):
                    p.requires_grad_(rg)
                    p.grad = None
            if net.training:
                net.eval()

        return {
            "total_logit": tot_np,
            "delta_b2_ttt": delta_b2_ttt,
            "logits_3h": l3h_np,
            "p_logits": pl_np,
            "g_logit": gl_np,
            "wm_res_logit": wm_res_np,
            "mem_delta_logit": mem_d_np,
            "res_energy": res_energy_seq_np,
            "group_scores": group_scores_seq_np,
            "e_abs_norm": excess_seq_np,
            "attn_wm_to_paths": attn_wm_np,
            "anchor_frozen_trace": anchor_frozen_np,
            "intra_baseline_calib": np.zeros(seq_len, dtype=np.float64),
            "intra_ttt_surprise": intra_surprise_np,
            "attn_5x5": a5_fin,
            "attn_6x6": a6_fin,
            "wm_ttt_n_params_updated": int(n_params_updated),
            "wm_ttt_n_steps": int(updates_done),
            "wm_ttt_delta_l2_norm": float(delta_l2_norm),
            "wm_ttt_loss_init": float(loss_init),
            "wm_ttt_loss_final": float(loss_final),
            "wm_residual_energy_peak": float(np.max(res_energy_seq_np)) if len(res_energy_seq_np) > 0 else 0.0,
            "wm_channel_residual_peak_23": np.max(excess_seq_np, axis=0).astype(np.float32)
            if len(excess_seq_np) > 0
            else np.zeros(N_WM_CHANNELS, dtype=np.float32),
            "wm_group_residual_peak_5": np.max(group_scores_seq_np, axis=0).astype(np.float32)
            if len(group_scores_seq_np) > 0
            else np.zeros(N_WM_GROUPS, dtype=np.float32),
        }


# ---------------------------------------------------------------------------
# Module C Helpers: CausalRunningEFD + CausalPrototypeMemoryBank
# ---------------------------------------------------------------------------


class CausalRunningEFD:
    """Strictly causal target-device feature moment alignment (`0..k-1` revealed safe shots only)."""

    def __init__(self, *, shrinkage_k: float = 10.0) -> None:
        self.shrinkage_k = float(max(0.5, shrinkage_k))
        self.mu_src = np.zeros(N_FEATURES_V5, dtype=np.float64)
        self.sigma_src = np.ones(N_FEATURES_V5, dtype=np.float64)
        self.n_normal_shots: int = 0
        self._n_frames: float = 0.0
        self._sum_x = np.zeros(N_FEATURES_V5, dtype=np.float64)
        self._sum_x2 = np.zeros(N_FEATURES_V5, dtype=np.float64)

    def fit_source(self, X_src: np.ndarray) -> None:
        arr = np.asarray(X_src, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return
        finite = np.where(np.isfinite(arr), arr, 0.0)
        finite = np.clip(finite, -12.0, 12.0)
        self.mu_src = np.mean(finite, axis=0)
        self.sigma_src = np.clip(np.std(finite, axis=0), 0.25, 6.0)

    def reset_target(self) -> None:
        self.n_normal_shots = 0
        self._n_frames = 0.0
        self._sum_x.fill(0.0)
        self._sum_x2.fill(0.0)

    def update_safe_shot(self, X_shot: np.ndarray, *, safe_end_idx: int | None = None) -> None:
        arr = np.asarray(X_shot, dtype=np.float64)
        if safe_end_idx is not None:
            arr = arr[: max(1, int(safe_end_idx))]
        if arr.ndim != 2 or arr.shape[0] == 0:
            return
        finite = np.where(np.isfinite(arr), arr, 0.0)
        finite = np.clip(finite, -12.0, 12.0)
        self._sum_x += np.sum(finite, axis=0)
        self._sum_x2 += np.sum(finite * finite, axis=0)
        self._n_frames += float(finite.shape[0])
        self.n_normal_shots += 1

    def current_moments(self) -> tuple[np.ndarray, np.ndarray]:
        if self.n_normal_shots <= 0 or self._n_frames <= 1.0:
            return self.mu_src, self.sigma_src
        alpha = float(self.n_normal_shots) / float(self.n_normal_shots + self.shrinkage_k)
        mu_raw = self._sum_x / self._n_frames
        var_raw = np.maximum(self._sum_x2 / self._n_frames - mu_raw * mu_raw, 0.04)
        mu_t = alpha * mu_raw + (1.0 - alpha) * self.mu_src
        var_src = self.sigma_src * self.sigma_src
        sigma_t = np.sqrt(np.maximum(alpha * var_raw + (1.0 - alpha) * var_src, 0.04))
        sigma_t = np.clip(sigma_t, 0.35, 6.0)
        return mu_t, sigma_t

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.n_normal_shots <= 0:
            return X
        arr = np.asarray(X, dtype=np.float32)
        mu_t, sigma_t = self.current_moments()
        out = ((arr.astype(np.float64) - mu_t) / sigma_t) * self.sigma_src + self.mu_src
        return np.clip(out, -12.0, 12.0).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "shrinkage_k": float(self.shrinkage_k),
            "mu_src": self.mu_src.copy(),
            "sigma_src": self.sigma_src.copy(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.shrinkage_k = float(state.get("shrinkage_k", self.shrinkage_k))
        if "mu_src" in state:
            self.mu_src = np.asarray(state["mu_src"], dtype=np.float64).copy()
        if "sigma_src" in state:
            self.sigma_src = np.asarray(state["sigma_src"], dtype=np.float64).copy()
        self.reset_target()


class CausalPrototypeMemoryBank:
    """FIFO prototype token store `M_{<k}` (max `4,096` tokens, <=2 tokens/revealed shot)."""

    def __init__(self, *, max_tokens: int = 4096) -> None:
        self.max_tokens = max(16, int(max_tokens))
        self._keys: list[np.ndarray] = []
        self._meta: list[np.ndarray] = []
        self._ranks: list[int] = []
        self._gpu_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @property
    def size(self) -> int:
        return len(self._ranks)

    def clear(self) -> None:
        self._keys.clear()
        self._meta.clear()
        self._ranks.clear()
        self._gpu_cache.clear()

    def add_shot(
        self,
        h_pool_seq: np.ndarray,                 # (L, 3*d) float32
        *,
        is_disrupt: bool,
        shot_rank: int,
        fls_mask: np.ndarray | None = None,
        total_logit: np.ndarray | None = None,
        is_fp_or_hard_neg: bool = False,
    ) -> None:
        n = len(h_pool_seq)
        if n == 0 or h_pool_seq.ndim != 2:
            return
        added = False
        if is_disrupt:
            if fls_mask is not None and np.any(fls_mask):
                prec_idx = np.flatnonzero(fls_mask)
                early_idx = np.flatnonzero(~fls_mask)
            else:
                k_tail = max(1, min(n, 8))
                prec_idx = np.arange(n - k_tail, n)
                early_idx = np.arange(0, max(0, n - k_tail))
            if len(early_idx) > 0:
                self._keys.append(h_pool_seq[early_idx].mean(axis=0).astype(np.float32))
                self._meta.append(np.array([-1.0, 0.0, 0.0], dtype=np.float32))
                self._ranks.append(int(shot_rank))
                added = True
            self._keys.append(h_pool_seq[prec_idx].mean(axis=0).astype(np.float32))
            self._meta.append(np.array([1.0, 1.0, 0.0], dtype=np.float32))
            self._ranks.append(int(shot_rank))
            added = True
        else:
            # Representative quiet prototype + peak-risk hard-neg prototype
            self._keys.append(np.median(h_pool_seq, axis=0).astype(np.float32))
            self._meta.append(np.array([-1.0, 0.0, 0.0], dtype=np.float32))
            self._ranks.append(int(shot_rank))
            if n >= 4:
                if total_logit is not None and len(total_logit) == n:
                    top_idx = np.argsort(total_logit)[::-1][: max(1, min(4, n // 4))]
                else:
                    top_idx = np.array([n - 1], dtype=np.int64)
                self._keys.append(h_pool_seq[top_idx].mean(axis=0).astype(np.float32))
                self._meta.append(np.array([-1.0, 0.0, 1.0 if is_fp_or_hard_neg else 0.0], dtype=np.float32))
                self._ranks.append(int(shot_rank))
            added = True

        if added:
            if len(self._ranks) > self.max_tokens:
                excess = len(self._ranks) - self.max_tokens
                self._keys = self._keys[excess:]
                self._meta = self._meta[excess:]
                self._ranks = self._ranks[excess:]
            self._gpu_cache.clear()

    def get_tensors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if not self._ranks:
            return None
        dkey = str(device)
        cached = self._gpu_cache.get(dkey)
        if cached is not None:
            return cached
        keys_t = torch.from_numpy(np.stack(self._keys, axis=0)).to(device=device, dtype=torch.float32)
        meta_t = torch.from_numpy(np.stack(self._meta, axis=0)).to(device=device, dtype=torch.float32)
        ranks_t = torch.tensor(self._ranks, device=device, dtype=torch.long)
        tup = (keys_t, meta_t, ranks_t)
        self._gpu_cache[dkey] = tup
        return tup


# ---------------------------------------------------------------------------
# Windowed Shot Record with 23-Ch World-Model Targets
# ---------------------------------------------------------------------------


@dataclass
class _WMWindowedShotRecord(_V7WindowedShotRecord):
    DX_obs_wins: np.ndarray | None = None   # (M, L, 23) float32
    V_obs_wins: np.ndarray | None = None    # (M, L, 23) float32
    DX_fut_wins: np.ndarray | None = None   # (M, 23) float32 (last-step target for H1 refits)
    V_fut_wins: np.ndarray | None = None    # (M, 23) float32
    WM_ch_res_wins: np.ndarray | None = None  # (M, 23) float32 pre-reveal causal excess_c
    shot_weight_mult: float = 1.0
    is_fp_crossing: bool = False
    is_hard_neg: bool = False


@dataclass
class _ShotMILSeqRecord:
    shot_id: int
    rank: int
    is_disrupt: bool
    X_seq: np.ndarray            # (L, 65) float32
    fm_seq: np.ndarray           # (L, 3) float32
    wm_excess_seq: np.ndarray    # (L, 23) float32 (exact 0.0 in M2; causal excess_c in M3)
    z_jtext_seq: np.ndarray      # (L,) float32
    y_step: np.ndarray           # (L,) float32 (1.0 inside causal EAST FLS window [t_onset, t_D-30ms])
    elig_mask: np.ndarray        # (L,) bool
    shot_weight_mult: float = 1.0
    is_fp_crossing: bool = False
    is_hard_neg: bool = False
    is_short_precursor: bool = False


# ---------------------------------------------------------------------------
# Strictly Out-Of-Fold Scorer (`PhysTTWMOOFScorer`)
# ---------------------------------------------------------------------------


class PhysTTWMOOFScorer:
    """Strictly Out-Of-Fold GPU-batched scorer with `v7` intra-shot parity for `T6_smooth_oof_logit_pid`."""

    def __init__(self, model: PhysTTWMModel) -> None:
        self.model = model

    @staticmethod
    def _match_seg_in_shot(X_shot: np.ndarray, X_seg: np.ndarray) -> int | None:
        n_s = len(X_shot)
        n_g = len(X_seg)
        if n_g == 0 or n_g > n_s:
            return None
        if n_g == n_s and np.allclose(X_shot, X_seg, atol=1e-4):
            return 0
        # Fast anchor match on row 0 + row -1
        diffs = np.abs(X_shot[: n_s - n_g + 1] - X_seg[0:1]).max(axis=1)
        cand_i = int(np.argmin(diffs))
        if float(diffs[cand_i]) < 1e-4 and float(np.abs(X_shot[cand_i + n_g - 1] - X_seg[-1]).max()) < 1e-4:
            return cand_i
        return None

    def _score_segments_batched(
        self,
        X_all: np.ndarray,
        seg_slices: Sequence[tuple[int, int]],
        *,
        shot_ids: np.ndarray | None = None,
        ensemble_states: Sequence[Mapping[str, torch.Tensor]] | None = None,
        triview_bundle_idx: int | None = None,
    ) -> np.ndarray:
        n_total = len(X_all)
        if n_total == 0:
            return np.empty(0, dtype=np.float64)
        out = np.zeros(n_total, dtype=np.float64)
        net = self.model.net
        dev = self.model.device
        cfg = self.model.cfg
        clip_v = float(cfg.logit_clip)

        use_triview = bool(cfg.use_slow_inter and cfg.use_triview_slow)
        fold_bundles = self.model._triview_fold_bundles if use_triview else []
        has_triview_trained = bool(use_triview and self.model._version > 0 and len(fold_bundles) > 0)
        has_slow = bool(
            cfg.use_slow_inter
            and self.model._version > 0
            and (has_triview_trained or (not use_triview and net.head.slow_shot_mil is not None))
        )
        use_ens = bool((not use_triview) and has_slow and ensemble_states is not None and len(ensemble_states) > 1)
        ens_list = list(ensemble_states) if (use_ens and ensemble_states is not None) else None
        apply_v0 = bool(
            (not use_triview)
            and self.model._version == 0
            and cfg.use_jtext_core
            and cfg.use_slow_inter
            and cfg.use_v0_dc_align
        )
        v0_sc = float(cfg.v0_logit_scale) if (cfg.use_slow_inter and cfg.use_jtext_core and not use_triview) else 1.0
        v0_sh = float(self.model._v0_dc_shift) if apply_v0 else 0.0

        n_tot_revealed = int(self.model.memory.n_target_total)
        w_p_tv = float(self.model._triview_w_prior) if has_triview_trained else float(cfg.triview_prior_w0)
        alpha_tv = (
            float(
                np.clip(
                    (float(n_tot_revealed) - float(cfg.triview_alpha_start_shots))
                    / max(1.0, float(cfg.triview_alpha_ramp_shots)),
                    0.0,
                    1.0,
                )
            )
            if has_triview_trained
            else 0.0
        )
        intra_scale = (
            (
                float(cfg.m3_intra_early_scale)
                if n_tot_revealed < int(cfg.m3_intra_mature_after_shots)
                else float(cfg.m3_intra_late_scale)
            )
            if (cfg.use_slow_inter and cfg.use_fast_intra)
            else 1.0
        )

        if net.training:
            net.eval()
        saved_head_st = (
            {k: v.detach().clone() for k, v in net.extract_slow_state_dict(to_cpu=False).items() if k.startswith("head.slow_shot_mil.")}
            if ens_list is not None
            else None
        )
        oof_cache = self.model._oof_normal_cache
        warm_p = self.model.warm_prior.get_prior("unknown", use_warm_prior=bool(cfg.use_rsi_warm_prior))
        surge_mult = float(cfg.fast_v7_post_refit_surge_scale) if has_slow else 1.0
        surge_cap = float(cfg.fast_v7_post_refit_surge_cap) if has_slow else float(cfg.fast_v7_surge_cap)
        pref_ref_r = float(cfg.fast_v7_post_refit_prefix_ref_r) if has_slow else float(cfg.fast_prefix_ref_r)

        def _eval_triview_feat_np(feat_np: np.ndarray) -> np.ndarray:
            if not has_triview_trained:
                return np.zeros(len(feat_np), dtype=np.float64)
            xt_f = torch.from_numpy(feat_np).unsqueeze(0).to(dev)
            if triview_bundle_idx is not None and 0 <= triview_bundle_idx < len(fold_bundles):
                bundles_use = [fold_bundles[triview_bundle_idx]]
            else:
                bundles_use = fold_bundles
            dm_acc = torch.zeros(len(feat_np), dtype=torch.float32, device=dev)
            inv_nb = 1.0 / float(len(bundles_use))
            for bundle_fk in bundles_use:
                for vname, vw, nn_m in bundle_fk:
                    nn_m.eval()
                    vo = nn_m.forward_seq(xt_f)
                    if vname == "realmlp":
                        vo = vo.mean(dim=-1)
                    dm_acc = dm_acc + (float(vw) * inv_nb) * vo[0].float()
            return dm_acc.detach().cpu().numpy().astype(np.float64)

        v1_states = self.model._v1_oof_states if (use_triview and cfg.use_v1_pathway_slow) else []
        has_v1_trained = bool(has_slow and len(v1_states) > 0)
        q84_v0 = self.model._current_v0_q84() if (use_triview and not has_triview_trained) else 0.0
        q84_mil = float(self.model._mil_q84_oof_n) if has_triview_trained else 0.0
        q84_v1 = float(self.model._v1_q84_oof_n) if has_v1_trained else 0.0
        w_v1 = self.model._v1_blend_weight(n_tot_revealed) if has_v1_trained else 0.0
        r_b2_v1 = int(self.model._active_r_b2)
        pos_cap_v1 = float(self.model._active_pos_cap)
        neg_cap_v1 = float(self.model._active_neg_cap)

        def _eval_v1_from_h1(h1_in: torch.Tensor, xb_in: torch.Tensor, fmb_in: torch.Tensor) -> np.ndarray:
            if not has_v1_trained:
                return np.zeros(h1_in.shape[1], dtype=np.float64)
            if triview_bundle_idx is not None and 0 <= triview_bundle_idx < len(v1_states):
                sts_use = [v1_states[triview_bundle_idx]]
            else:
                sts_use = v1_states
            bd_v = net.tokenizer.encode_universal_basis_and_prior(xb_in, fault_masks=fmb_in, slow_mono_delta=None)
            tc_v = compute_causal_temp_ctx_torch(bd_v["s_path"], bd_v["s_glob"])
            return self.model._eval_v1_seq(
                h1_in,
                bd_v,
                tc_v,
                sts_use,
                r_b2=r_b2_v1,
                pos_cap=pos_cap_v1,
                neg_cap=neg_cap_v1,
            )

        uncached_by_len: dict[int, list[tuple[int, int]]] = {}
        try:
            with torch.no_grad():
                for lo, hi in seg_slices:
                    L_seg = hi - lo
                    if L_seg <= 0:
                        continue
                    sid = -1 if shot_ids is None else int(shot_ids[lo])
                    cached = oof_cache.get(sid)
                    s0 = None if cached is None else self._match_seg_in_shot(cached["X"], X_all[lo:hi])
                    if cached is None or s0 is None:
                        uncached_by_len.setdefault(L_seg, []).append((lo, hi))
                        continue

                    end_i = s0 + L_seg
                    Xc = cached["X"][:end_i]
                    fmc = cached["fm"][:end_i]
                    zj = cached["z_jtext"][:end_i].astype(np.float64, copy=False)
                    ps = cached["p_slow"][:end_i].astype(np.float64, copy=False)
                    th = cached["thm"][:end_i].astype(np.float64, copy=False)
                    wme = cached["wm_excess"][:end_i] if cfg.use_fast_intra else np.zeros((end_i, N_WM_CHANNELS), dtype=np.float32)

                    if use_triview:
                        if has_triview_trained:
                            p_mod_c = cached.get("p_mod", ps)[:end_i]
                            tc_tv_c = cached.get("tc_triview")
                            if tc_tv_c is not None and len(tc_tv_c) >= end_i:
                                tc_tv_c = tc_tv_c[:end_i]
                            else:
                                tc_tv_c = None
                            grp_c = cached.get("group_scores")
                            if grp_c is not None and len(grp_c) >= end_i:
                                grp_c = grp_c[:end_i]
                            else:
                                grp_c = wme[:, :N_WM_GROUPS]
                            feat_c = _build_triview_features(
                                Xc,
                                fmc,
                                p_mod_c,
                                th,
                                zj,
                                self.model._encode_ip_band_for_triview(Xc, str(cached.get("ip_band", "unknown"))),
                                tc_precomp=tc_tv_c,
                                group_scores=grp_c,
                                include_wm_groups=bool(cfg.use_fast_intra),
                            )
                            dm_tv = _eval_triview_feat_np(feat_c)
                            z_mil_al = np.clip(w_p_tv * zj + alpha_tv * dm_tv, -clip_v, clip_v) - q84_mil
                            if has_v1_trained:
                                h1_v1 = torch.from_numpy(cached["h1_prefix"][:end_i]).to(dev).unsqueeze(0)
                                xb_v1 = torch.from_numpy(Xc).to(dev).unsqueeze(0)
                                fm_v1 = torch.from_numpy(fmc).to(dev).unsqueeze(0)
                                z_v1_al = _eval_v1_from_h1(h1_v1, xb_v1, fm_v1) - q84_v1
                                slow_seq = np.clip(w_v1 * z_v1_al + (1.0 - w_v1) * z_mil_al, -clip_v, clip_v)
                            else:
                                slow_seq = np.clip(z_mil_al, -clip_v, clip_v)
                        else:
                            slow_seq = np.clip(zj - q84_v0, -clip_v, clip_v)
                    elif has_slow:
                        assert net.head.slow_shot_mil is not None
                        act_dim = (N_FEATURES_V5 + 3 + N_WM_GROUPS) if cfg.use_fast_intra else (N_FEATURES_V5 + 3)
                        x91 = np.concatenate([Xc, fmc, wme], axis=-1).astype(np.float32, copy=False)
                        x91_t = torch.from_numpy(x91).to(dev).unsqueeze(0)
                        if ens_list is not None:
                            d_acc = torch.zeros(end_i, dtype=torch.float32, device=dev)
                            for st_m in ens_list:
                                net.load_slow_state_dict(st_m)
                                d_acc = d_acc + net.head.slow_shot_mil(x91_t, active_dim=act_dim)[0]
                            d_mil = (d_acc / float(len(ens_list))).detach().cpu().numpy().astype(np.float64)
                        else:
                            d_mil = (
                                net.head.slow_shot_mil(x91_t, active_dim=act_dim)[0]
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(np.float64)
                            )
                        slow_seq = np.clip(v0_sc * zj + d_mil, -clip_v, clip_v)
                    else:
                        slow_seq = np.clip(zj * (v0_sc if apply_v0 else 1.0) - v0_sh, -clip_v, clip_v)

                    if cfg.use_fast_intra:
                        h1_c = torch.from_numpy(cached["h1_prefix"][:end_i]).to(dev).unsqueeze(0)
                        res_e = cached["res_energy"][:end_i].astype(np.float64, copy=False)
                        coh_c = np.clip(np.asarray(Xc[:, IDX_FEAT_COHERENCE], dtype=np.float64), 0.0, 4.0)
                        v7r = apply_wm_v7_intrashot(
                            net,
                            Xc,
                            fmc,
                            h1_c,
                            slow_seq,
                            ps,
                            th,
                            coh_c,
                            res_e,
                            cfg,
                            warm_p,
                            surge_scale_mult=surge_mult,
                            surge_cap=surge_cap,
                            prefix_ref_r=pref_ref_r,
                        )
                        after_cal = np.clip(
                            slow_seq + intra_scale * np.asarray(v7r["delta_path_calib"], dtype=np.float64),
                            -clip_v,
                            clip_v,
                        )
                        tot_full = np.clip(
                            after_cal
                            + intra_scale
                            * (
                                cached["delta_b2_ttt"][:end_i]
                                + cached["wm_res_logit"][:end_i]
                                + np.asarray(v7r["delta_intra_surge"], dtype=np.float64)
                            ),
                            -clip_v,
                            clip_v,
                        )
                        out[lo:hi] = tot_full[s0:end_i]
                    else:
                        out[lo:hi] = slow_seq[s0:end_i]

                # Fallback for uncached synthetic segments (unit tests / unseen segments)
                for L_u, spans in uncached_by_len.items():
                    batch_np = np.stack([X_all[lo:hi] for lo, hi in spans], axis=0).astype(np.float32, copy=False)
                    for b0 in range(0, len(spans), 256):
                        b1 = min(len(spans), b0 + 256)
                        xb = torch.from_numpy(batch_np[b0:b1]).to(dev)
                        fmb = torch.ones((b1 - b0, L_u, 3), dtype=xb.dtype, device=dev)
                        hs_b, bd_b, tc_b = net.encode_stem(xb, fault_masks=fmb, use_slow_head=False)
                        h1_b, _, _ = net.run_block1_chunked(hs_b, return_pathway_attn=False)
                        src_b = net.run_block2_head_chunked(
                            h1_b, bd_b, tc_b, active_rank_b2=0, use_slow_head=False, use_wm_residual=False
                        )
                        zj_b = src_b["total_logit"].clamp(-clip_v, clip_v).detach().cpu().numpy().astype(np.float64)
                        ps_b = src_b["p_monotone_skip"].detach().cpu().numpy().astype(np.float64)
                        pm_b = src_b["p_logits"].detach().cpu().numpy().astype(np.float64)
                        th_b = src_b["thm_contrib"].detach().cpu().numpy().astype(np.float64)
                        if use_triview:
                            if has_triview_trained:
                                slow_b = np.empty_like(zj_b)
                                fm_u = np.ones((L_u, 3), dtype=np.float32)
                                for k in range(b1 - b0):
                                    feat_u = _build_triview_features(
                                        batch_np[b0 + k],
                                        fm_u,
                                        pm_b[k],
                                        th_b[k],
                                        zj_b[k],
                                        self.model._encode_ip_band_for_triview(batch_np[b0 + k], "unknown"),
                                        group_scores=None,
                                        include_wm_groups=bool(cfg.use_fast_intra),
                                    )
                                    dm_u = _eval_triview_feat_np(feat_u)
                                    z_mil_u = np.clip(w_p_tv * zj_b[k] + alpha_tv * dm_u, -clip_v, clip_v) - q84_mil
                                    if has_v1_trained:
                                        z_v1_u = _eval_v1_from_h1(h1_b[k : k + 1], xb[b0 + k : b0 + k + 1], fmb[k : k + 1]) - q84_v1
                                        slow_b[k] = np.clip(w_v1 * z_v1_u + (1.0 - w_v1) * z_mil_u, -clip_v, clip_v)
                                    else:
                                        slow_b[k] = np.clip(z_mil_u, -clip_v, clip_v)
                            else:
                                slow_b = np.clip(zj_b - q84_v0, -clip_v, clip_v)
                        elif has_slow:
                            assert net.head.slow_shot_mil is not None
                            act_dim = (N_FEATURES_V5 + 3 + N_WM_GROUPS) if cfg.use_fast_intra else (N_FEATURES_V5 + 3)
                            z23 = torch.zeros((b1 - b0, L_u, N_WM_CHANNELS), dtype=xb.dtype, device=dev)
                            x91_b = torch.cat([xb, fmb, z23], dim=-1)
                            if ens_list is not None:
                                dm_acc = torch.zeros((b1 - b0, L_u), dtype=torch.float32, device=dev)
                                for st_m in ens_list:
                                    net.load_slow_state_dict(st_m)
                                    dm_acc = dm_acc + net.head.slow_shot_mil(x91_b, active_dim=act_dim)
                                dm_b = (dm_acc / float(len(ens_list))).detach().cpu().numpy().astype(np.float64)
                            else:
                                dm_b = (
                                    net.head.slow_shot_mil(x91_b, active_dim=act_dim)
                                    .detach()
                                    .cpu()
                                    .numpy()
                                    .astype(np.float64)
                                )
                            slow_b = np.clip(v0_sc * zj_b + dm_b, -clip_v, clip_v)
                        else:
                            slow_b = np.clip(zj_b * (v0_sc if apply_v0 else 1.0) - v0_sh, -clip_v, clip_v)

                        for k, (lo, hi) in enumerate(spans[b0:b1]):
                            if cfg.use_fast_intra:
                                xs = batch_np[b0 + k]
                                coh_s = np.clip(np.asarray(xs[:, IDX_FEAT_COHERENCE], dtype=np.float64), 0.0, 4.0)
                                v7r = apply_wm_v7_intrashot(
                                    net,
                                    xs,
                                    np.ones((L_u, 3), dtype=np.float32),
                                    h1_b[k : k + 1],
                                    slow_b[k],
                                    ps_b[k],
                                    th_b[k],
                                    coh_s,
                                    np.zeros(L_u, dtype=np.float64),
                                    cfg,
                                    warm_p,
                                    surge_scale_mult=surge_mult,
                                    surge_cap=surge_cap,
                                    prefix_ref_r=pref_ref_r,
                                )
                                ac = np.clip(
                                    slow_b[k] + intra_scale * np.asarray(v7r["delta_path_calib"], dtype=np.float64),
                                    -clip_v,
                                    clip_v,
                                )
                                out[lo:hi] = np.clip(
                                    ac + intra_scale * np.asarray(v7r["delta_intra_surge"], dtype=np.float64),
                                    -clip_v,
                                    clip_v,
                                )
                            else:
                                out[lo:hi] = slow_b[k]
        finally:
            if saved_head_st is not None:
                net.load_slow_state_dict(saved_head_st)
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

        cfg = self.model.cfg
        use_triview = bool(cfg.use_slow_inter and cfg.use_triview_slow)
        fold_map = self.model._oof_fold_map
        sids = None if shot_ids is None else np.asarray(shot_ids, dtype=np.int64)

        if use_triview:
            n_folds = len(self.model._triview_fold_bundles)
            if sids is None or n_folds < 2 or not fold_map:
                return self._score_segments_batched(X_arr, spans, shot_ids=sids, triview_bundle_idx=None)
            bucket_spans: dict[int, list[tuple[int, int]]] = {k: [] for k in range(n_folds + 1)}
            for lo, hi in spans:
                if hi <= lo:
                    continue
                fk = fold_map.get(int(sids[lo]), -1)
                bucket_spans[fk if (0 <= fk < n_folds) else n_folds].append((lo, hi))
            out = np.empty(n, dtype=np.float64)
            for bid, b_spans in bucket_spans.items():
                if not b_spans:
                    continue
                b_arg = bid if bid < n_folds else None
                sub_scores = self._score_segments_batched(
                    X_arr, b_spans, shot_ids=sids, triview_bundle_idx=b_arg
                )
                for lo, hi in b_spans:
                    out[lo:hi] = sub_scores[lo:hi]
            return out

        n_folds = len(self.model._oof_fold_states)
        if sids is None or n_folds < 2 or not fold_map or not cfg.use_slow_inter:
            sc = self._score_segments_batched(
                X_arr, spans, shot_ids=sids, ensemble_states=self.model._slow_ensemble_states
            )
            return sc + float(self.model._live_vs_oof_offset_ema)

        bucket_spans_lg: dict[int, list[tuple[int, int]]] = {k: [] for k in range(n_folds + 1)}
        for lo, hi in spans:
            if hi <= lo:
                continue
            fk = fold_map.get(int(sids[lo]), -1)
            bucket_spans_lg[fk if (0 <= fk < n_folds) else n_folds].append((lo, hi))

        out = np.empty(n, dtype=np.float64)
        saved_state = self.model.net.extract_slow_state_dict()
        try:
            for bid, b_spans in bucket_spans_lg.items():
                if not b_spans:
                    continue
                target_st = self.model._oof_fold_states[bid] if bid < n_folds else saved_state
                ens_arg = None if bid < n_folds else self.model._slow_ensemble_states
                self.model.net.load_slow_state_dict(target_st)
                sub_scores = self._score_segments_batched(
                    X_arr, b_spans, shot_ids=sids, ensemble_states=ens_arg
                )
                for lo, hi in b_spans:
                    out[lo:hi] = sub_scores[lo:hi]
        finally:
            self.model.net.load_slow_state_dict(saved_state)
        return out + float(self.model._live_vs_oof_offset_ema)


# ---------------------------------------------------------------------------
# Unified Online Model Wrapper (`PhysTTWMModel`)
# ---------------------------------------------------------------------------


class PhysTTWMModel:
    """`PhysTT-WM`: Pure Transformer 23-Channel H-ms World-Model TTT Predictor."""

    def __init__(
        self,
        config: PhysTTWMConfig | None = None,
        *,
        device_spec: Any | None = None,
        ablation_mode: str | None = None,
    ) -> None:
        if config is not None:
            cfg = copy.deepcopy(config)
        elif ablation_mode is not None:
            cfg = PhysTTWMConfig.for_ablation(ablation_mode)
        else:
            cfg = PhysTTWMConfig()

        if device_spec is not None and hasattr(device_spec, "timely_deadline_ms"):
            d_ms = float(device_spec.timely_deadline_ms)
            cfg.deadline_ms = d_ms
            cfg.east_fls_min_ms = max(25.0, float(cfg.east_fls_min_ms))

        self.cfg: PhysTTWMConfig = cfg
        self.arch_name = "phystt_wm"
        self.device_spec = device_spec
        self.device = _resolve_device(cfg.device)
        self._compat_cfg = cfg.to_fast_slow_compat_cfg()

        self._seed_all(int(cfg.seed))
        self.net: PhysTTWMNet = PhysTTWMNet(cfg).to(self.device)
        self.warm_prior = PhysTTv5WarmPrior(cfg.fast_rank, cfg)
        self.memory = _V7WindowedCLSMemory(cfg)
        self.efd = CausalRunningEFD(shrinkage_k=cfg.efd_shrinkage_k)
        self.proto_mem = CausalPrototypeMemoryBank(max_tokens=cfg.mem_bank_max_tokens)
        self._last_h_pool_cache: tuple[int, torch.Tensor] | None = None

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
        self._active_neg_cap: float = float(cfg.slow_res_neg_cap_min)
        self._auto_rank: int = 0
        self._shots_since_refit: int = 0
        self._rsi_accepted_count: int = 0
        self._rsi_rejected_count: int = 0
        self._last_refit_telemetry: dict[str, Any] = {}
        self._oof_fold_states: list[dict[str, torch.Tensor]] = []
        self._oof_fold_map: dict[int, int] = {}
        self._slow_ensemble_states: list[dict[str, torch.Tensor]] = []
        self._shot_id_to_rank: dict[int, int] = {}
        self._live_vs_oof_offset_ema: float = 0.0
        self._live_oof_deltas: deque[float] = deque(maxlen=max(8, int(cfg.live_oof_offset_window)))
        self._live_oof_era_ver: int = 0
        self._jtext_share_ema: float = 1.0 if cfg.use_jtext_core else 0.0
        self._share_n: int = 0
        self._cached_src_h1: tuple[Any, ...] | None = None
        self._v0_safe_peaks: list[float] = []
        self._v0_dc_shift: float = 0.0
        self._init_slow_anchor_weights: dict[str, torch.Tensor] | None = None
        self._shot_fold_registry: dict[int, int] = {}
        self._fold_class_counts: list[list[int]] = [[0, 0], [0, 0], [0, 0]]
        self._shot_mil_records: list[_ShotMILSeqRecord] = []
        self._shot_mil_by_sid: dict[int, _ShotMILSeqRecord] = {}
        self._triview_records: list[_TriViewSlowRecord] = []
        self._triview_by_sid: dict[int, _TriViewSlowRecord] = {}
        self._triview_fold_bundles: list[list[tuple[str, float, nn.Module]]] = []
        self._triview_w_prior: float = float(cfg.triview_prior_w0)
        self._v0_norm_peaks: list[float] = []
        self._v1_oof_states: list[dict[str, torch.Tensor]] = []
        self._v1_q84_oof_n: float = 0.0
        self._mil_q84_oof_n: float = 0.0
        self._oof_normal_cache: dict[int, dict[str, Any]] = {}
        self._last_src_cache: (
            tuple[int, np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, np.ndarray, str] | None
        ) = None

    def _get_or_assign_persistent_fold(self, shot_id: int, is_disrupt: bool, n_folds: int = 3) -> int:
        sid = int(shot_id)
        if sid in self._shot_fold_registry:
            return int(self._shot_fold_registry[sid] % max(2, n_folds))
        nf = max(2, int(n_folds))
        while len(self._fold_class_counts) < nf:
            self._fold_class_counts.append([0, 0])
        cls_i = 1 if is_disrupt else 0
        best_f = min(range(nf), key=lambda f: (self._fold_class_counts[f][cls_i], self._fold_class_counts[f][0] + self._fold_class_counts[f][1], f))
        self._fold_class_counts[best_f][cls_i] += 1
        self._shot_fold_registry[sid] = best_f
        return best_f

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

    def audit_parameter_disjointness(self) -> dict[str, Any]:
        return self.net.audit_parameter_disjointness()

    def make_oof_scorer(self) -> PhysTTWMOOFScorer:
        return PhysTTWMOOFScorer(self)

    def _extract_shot_65(self, shot_data: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        X_raw, times, ip_band = _extract_shot_fields(shot_data)
        X_65 = ensure_phys65_np(X_raw)
        fm = _extract_fault_masks(shot_data, len(X_65))
        return X_65, times, fm, ip_band

    def _extract_wm_targets(
        self,
        shot_data: Any,
        n_steps: int,
        wm_targets: WorldModelTargets | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract causal `(dx_obs, valid_obs, dx_fut, valid_fut)` of shape `(G, 23)`."""
        wt = wm_targets
        if wt is None:
            if hasattr(shot_data, "wm_targets") and shot_data.wm_targets is not None:
                wt = shot_data.wm_targets
            elif isinstance(shot_data, Mapping) and shot_data.get("wm_targets") is not None:
                wt = shot_data["wm_targets"]
            elif hasattr(shot_data, "raw_23") and shot_data.raw_23 is not None:
                wt = extract_world_model_targets_from_raw(
                    np.asarray(shot_data.raw_23),
                    horizon_ms=self.cfg.horizon_ms,
                    stride=self.cfg.stride,
                )
            elif isinstance(shot_data, Mapping) and shot_data.get("raw_23") is not None:
                wt = extract_world_model_targets_from_raw(
                    np.asarray(shot_data["raw_23"]),
                    horizon_ms=self.cfg.horizon_ms,
                    stride=self.cfg.stride,
                )

        if wt is not None:
            dx_obs = np.asarray(wt.dx_obs, dtype=np.float32)[:n_steps]
            v_obs = np.asarray(wt.valid_obs, dtype=np.float32)[:n_steps]
            dx_fut = np.asarray(wt.dx_fut, dtype=np.float32)[:n_steps]
            v_fut = np.asarray(wt.valid_fut, dtype=np.float32)[:n_steps]
            if len(dx_obs) == n_steps:
                return dx_obs, v_obs, dx_fut, v_fut

        def _get_field(name: str) -> np.ndarray | None:
            if hasattr(shot_data, name):
                val = getattr(shot_data, name)
                return None if val is None else np.asarray(val, dtype=np.float32)
            if isinstance(shot_data, Mapping) and name in shot_data and shot_data[name] is not None:
                return np.asarray(shot_data[name], dtype=np.float32)
            return None

        dx_o = _get_field("dx_obs")
        v_o = _get_field("valid_obs")
        dx_f = _get_field("dx_fut")
        v_f = _get_field("valid_fut")
        zeros = np.zeros((n_steps, N_WM_CHANNELS), dtype=np.float32)
        return (
            dx_o[:n_steps] if dx_o is not None and len(dx_o) >= n_steps else zeros,
            v_o[:n_steps] if v_o is not None and len(v_o) >= n_steps else zeros,
            dx_f[:n_steps] if dx_f is not None and len(dx_f) >= n_steps else zeros,
            v_f[:n_steps] if v_f is not None and len(v_f) >= n_steps else zeros,
        )

    def _mine_wm_shot_record(
        self,
        X: np.ndarray,
        times: np.ndarray,
        fm: np.ndarray,
        dx_obs: np.ndarray,
        valid_obs: np.ndarray,
        dx_fut: np.ndarray,
        valid_fut: np.ndarray,
        *,
        is_disrupt: bool,
        down_time: float | None,
        fls_onset_ms: float,
        scores: np.ndarray | None,
        wm_ch_res: np.ndarray | None,
        outcome_kind: str,
        alarm_idx: int | None,
        shot_id: int,
        rank: int,
        ip_band: str,
        era: str,
    ) -> _WMWindowedShotRecord | None:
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
        L_w = int(self.cfg.window_len)
        m_w = len(w_idx)
        DX_obs_w = np.zeros((m_w, L_w, N_WM_CHANNELS), dtype=np.float32)
        V_obs_w = np.zeros((m_w, L_w, N_WM_CHANNELS), dtype=np.float32)
        for k, idx_raw in enumerate(w_idx):
            idx_i = int(idx_raw)
            lo_i = max(0, idx_i - L_w + 1)
            seg_dx = dx_obs[lo_i : idx_i + 1]
            seg_vo = valid_obs[lo_i : idx_i + 1]
            s_len = len(seg_dx)
            DX_obs_w[k, L_w - s_len :] = seg_dx
            V_obs_w[k, L_w - s_len :] = seg_vo

        DX_fut_last = dx_fut[w_idx].astype(np.float32, copy=False)
        V_fut_last = valid_fut[w_idx].astype(np.float32, copy=False)
        WM_ch_last = (
            wm_ch_res[w_idx].astype(np.float32, copy=False)
            if (wm_ch_res is not None and len(wm_ch_res) == len(X))
            else np.zeros((m_w, N_WM_CHANNELS), dtype=np.float32)
        )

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

        is_short_prec = False
        if is_disrupt:
            onset_thr = float(getattr(self.cfg, "rsi_short_precursor_onset_ms", 85.0))
            pos_m = rec.y_w >= 0.5
            imm_frac = float(np.mean(y_3h[pos_m, 1] >= 0.5)) if np.any(pos_m) else 0.0
            vde_tail = float(np.max(X[-min(len(X), 10) :, IDX_FEAT_VDE_POWER])) if len(X) > 0 else 0.0
            if float(fls_onset_ms) <= onset_thr or imm_frac >= 0.75 or (vde_tail >= 1.25 and imm_frac >= 0.50):
                is_short_prec = True

        is_fp_crossing = False
        is_hard_neg = False
        shot_weight_mult = 1.0
        if not is_disrupt:
            sc_max = float(np.max(scores)) if (scores is not None and len(scores) > 0) else -10.0
            is_fp_crossing = bool(outcome_kind == "FP" or sc_max >= 0.0)
            is_hard_neg = bool((not is_fp_crossing) and (sc_max >= -0.75))
            if is_fp_crossing:
                shot_weight_mult = float(self.cfg.fp_crossing_weight)
            elif is_hard_neg:
                shot_weight_mult = float(self.cfg.hard_neg_weight)

        return _WMWindowedShotRecord(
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
            fls_onset_ms=float(fls_onset_ms),
            is_short_precursor=is_short_prec,
            DX_obs_wins=DX_obs_w,
            V_obs_wins=V_obs_w,
            DX_fut_wins=DX_fut_last,
            V_fut_wins=V_fut_last,
            WM_ch_res_wins=WM_ch_last,
            shot_weight_mult=float(shot_weight_mult),
            is_fp_crossing=bool(is_fp_crossing),
            is_hard_neg=bool(is_hard_neg),
        )

    @staticmethod
    def _build_shot_meta_episode(
        X: np.ndarray,
        fm: np.ndarray,
        dx_obs: np.ndarray,
        valid_obs: np.ndarray,
        dx_fut: np.ndarray,
        valid_fut: np.ndarray,
        times: np.ndarray,
        *,
        is_disrupt: bool,
        down_time: float | None,
        fls_onset_ms: float,
        ep_len: int,
        cfg: PhysTTWMConfig,
    ) -> dict[str, np.ndarray]:
        """Build a contiguous `(L_ep, ...)` episode split into quiet prefix + tail precursor/safe."""
        n = len(X)
        L = int(ep_len)
        if is_disrupt and down_time is not None:
            elig = eligible_mask(times, float(down_time), deadline_ms=cfg.deadline_ms)
            end_idx = int(np.flatnonzero(elig)[-1]) if np.any(elig) else (n - 1)
        else:
            end_idx = n - 1
        lo = max(0, end_idx - L + 1)
        seg_len = end_idx - lo + 1

        def _pad_left(arr: np.ndarray, zero_pad: bool = False) -> np.ndarray:
            sub = arr[lo : end_idx + 1]
            if seg_len >= L:
                return sub[-L:].astype(np.float32, copy=False)
            out = np.zeros((L,) + arr.shape[1:], dtype=np.float32)
            pad_n = L - seg_len
            if not zero_pad:
                out[:pad_n] = sub[0]
            out[pad_n:] = sub
            return out

        t_sub = times[lo : end_idx + 1]
        if seg_len < L:
            dt = float(cfg.stride) * 1e-3
            t_pad = t_sub[0] - dt * np.arange(L - seg_len, 0, -1, dtype=np.float64)
            t_ep = np.concatenate([t_pad, t_sub], axis=0)
        else:
            t_ep = t_sub[-L:]

        if is_disrupt:
            ref_t = float(down_time) if down_time is not None else float(t_ep[-1] + cfg.deadline_ms * 1e-3)
            lead_ms = (ref_t - t_ep) * 1000.0
            y_fls = ((lead_ms >= 0.0) & (lead_ms <= float(fls_onset_ms))).astype(np.float32)
            w_base = np.ones(L, dtype=np.float32)
            y_3h, w_3h = _build_v5_3horizon_targets(y_fls, lead_ms.astype(np.float32), w_base, cfg)
        else:
            y_3h = np.zeros((L, 3), dtype=np.float32)
            w_3h = np.ones((L, 3), dtype=np.float32)

        return {
            "X": _pad_left(X, zero_pad=False),
            "FM": _pad_left(fm, zero_pad=False),
            "dx_obs": _pad_left(dx_obs, zero_pad=True),
            "valid_obs": _pad_left(valid_obs, zero_pad=True),
            "dx_fut": _pad_left(dx_fut, zero_pad=True),
            "valid_fut": _pad_left(valid_fut, zero_pad=True),
            "y_3h": y_3h,
            "w_3h": w_3h,
            "is_disrupt": np.array(1 if is_disrupt else 0, dtype=np.int64),
        }

    # ------------------------------------------------------------------
    # Stage A: Dual-Task + First-Order Meta-TTT Source Pretraining
    # ------------------------------------------------------------------

    def _compute_first_order_meta_ttt_loss(
        self,
        ep_batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, float, float]:
        """1-step differentiable inner SGD on support prefix -> query `L_disrupt` reduction."""
        cfg = self.cfg
        xb = ep_batch["X"]
        fmb = ep_batch["FM"]
        dx_obs = ep_batch["dx_obs"]
        v_obs = ep_batch["valid_obs"]
        dx_fut = ep_batch["dx_fut"]
        v_fut = ep_batch["valid_fut"]
        y_3h = ep_batch["y_3h"]
        w_3h = ep_batch["w_3h"]

        bsz, seq_len, _ = xb.shape
        L_sup = max(4, seq_len // 2)
        if seq_len - L_sup < 4 or bsz < 2:
            z0 = xb.sum() * 0.0
            return z0, 0.0, 0.0

        h_stem, basis_dict, tc = self.net.encode_stem(xb, fault_masks=fmb, use_slow_head=False)
        h1, _, _ = self.net.run_block1_chunked(h_stem)
        # Detach L0/L1 representations so Meta-TTT never warps M0 backbone (stem/block1/tokenizer)
        h1_m = h1.detach()
        basis_m = {k: v.detach() for k, v in basis_dict.items()}
        tc_m = tc.detach()
        alibi_ep = self.net._get_alibi_bias(seq_len, valid_mask=None)
        alibi_sup = self.net._get_alibi_bias(L_sup, valid_mask=None)

        hw = self.net.head.horizon_weights.to(device=xb.device, dtype=torch.float32)
        clip_v = float(cfg.logit_clip)

        def _query_disrupt_loss(h2_q: torch.Tensor, dx_hat_full: torch.Tensor) -> torch.Tensor:
            dx_del = align_forecast_to_obs(dx_hat_full, horizon_ms=cfg.horizon_ms, stride=cfg.stride)
            sub_basis = {k: v[:, L_sup:] for k, v in basis_m.items()}
            dec_q = self.net.head(
                h2_q[:, L_sup:],
                sub_basis,
                tc_m[:, L_sup:],
                dx_obs=dx_obs[:, L_sup:],
                valid_obs=v_obs[:, L_sup:],
                dx_hat_delayed=dx_del[:, L_sup:],
                use_slow_head=False,
                use_wm_residual=True,
            )
            l3h = dec_q["logits_3h"].float().clamp(-clip_v, clip_v)
            yq = y_3h[:, L_sup:].float()
            wq = w_3h[:, L_sup:].float()
            bce = F.binary_cross_entropy_with_logits(l3h, yq, reduction="none")
            loss_q = (bce * wq * hw[None, None, :]).sum() / (wq * hw[None, None, :]).sum().clamp_min(1e-6)

            is_d_ep = ep_batch["is_disrupt"] > 0
            if int(is_d_ep.sum().item()) >= 1 and int((~is_d_ep).sum().item()) >= 1:
                z_ep = dec_q["total_logit"].float().clamp(-clip_v, clip_v)
                z_peak = torch.logsumexp(z_ep * 1.5, dim=1) / 1.5
                s_pos = z_peak[is_d_ep]
                s_neg = z_peak[~is_d_ep]
                loss_mil = F.softplus((2.0 - (s_pos[:, None] - s_neg[None, :])) / 1.5).mean()
                loss_q = loss_q + 0.35 * loss_mil
            return loss_q

        # Pre-update query loss (reference baseline)
        with torch.no_grad():
            h2_pre, _, _ = self.net.block2(h1_m, alibi_ep, active_rank=0, use_slow_gate=False)
            dx_pre, _ = self.net.wm_head(h2_pre)
            l_q_pre = _query_disrupt_loss(h2_pre, dx_pre)

        adapt_params = [
            (n, p)
            for n, p in self.net.block2.named_parameters()
            if p.requires_grad and (".lora_" not in n) and (not n.endswith("slow_pathway_gate_delta"))
        ]
        h2_sup, _, _ = self.net.block2(h1_m[:, :L_sup], alibi_sup, active_rank=0, use_slow_gate=False)
        dx_sup, lv_sup = self.net.wm_head(h2_sup)
        d_steps = max(1, math.ceil(float(cfg.horizon_ms) / float(cfg.stride)))
        if L_sup > d_steps + 1 and float(v_fut[:, : L_sup - d_steps].sum().detach().item()) > 0.0:
            l_w_sup = compute_world_model_loss(
                dx_sup[:, : L_sup - d_steps],
                lv_sup[:, : L_sup - d_steps],
                dx_fut[:, : L_sup - d_steps],
                v_fut[:, : L_sup - d_steps],
                huber_delta=float(cfg.world_huber_delta),
                log_var_min=float(cfg.world_log_var_min),
            )
        else:
            l_w_sup = compute_world_model_loss(
                dx_sup,
                lv_sup,
                dx_fut[:, :L_sup],
                v_fut[:, :L_sup],
                huber_delta=float(cfg.world_huber_delta),
                log_var_min=float(cfg.world_log_var_min),
            )

        inner_grads = torch.autograd.grad(
            l_w_sup,
            [p for _, p in adapt_params],
            create_graph=False,
            allow_unused=True,
        )
        inner_lr = float(cfg.meta_inner_lr)
        inner_clip = float(cfg.meta_inner_clip)
        b2_fast: dict[str, torch.Tensor] = {}
        for (name, param), grad in zip(adapt_params, inner_grads):
            b2_fast[name] = (
                param - inner_lr * grad.detach().clamp(-inner_clip, inner_clip)
                if grad is not None
                else param
            )

        h2_post, _, _ = functional_call(
            self.net.block2,
            b2_fast,
            (h1_m, alibi_ep),
            {"active_rank": 0, "use_slow_gate": False, "return_pathway_attn": False},
            strict=False,
        )
        dx_post, _ = self.net.wm_head(h2_post)
        l_q_post = _query_disrupt_loss(h2_post, dx_post)

        margin_pen = float(cfg.meta_margin_weight) * F.relu(l_q_post - l_q_pre.detach())
        return l_q_post + margin_pen, float(l_q_pre.detach().item()), float(l_q_post.detach().item())

    def _compute_episodic_l2_meta_loss(
        self,
        xb_clean: torch.Tensor,
        fmb: torch.Tensor,
        y_bin: torch.Tensor,
        w_bin: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable episodic cross-device nuisance meta-training for the 82 `v7` L2 scalars."""
        bsz, seq_len, n_feat = xb_clean.shape
        H = int(self.cfg.forecast_horizon_steps)
        if seq_len <= H + 6 or bsz < 4:
            return torch.zeros((), device=xb_clean.device, dtype=xb_clean.dtype)

        cp = self.net.intra_engine.get_calib_params()
        mono_pos = self.net.intra_engine.mono_pos_mask.to(dtype=xb_clean.dtype)
        is_pert = (torch.rand((bsz, 1, 1), device=xb_clean.device) < 0.50).to(xb_clean.dtype)
        ch_sel = (torch.rand((bsz, 1, n_feat), device=xb_clean.device) < 0.35).to(xb_clean.dtype) * mono_pos[None, None, :]
        offset_mag = torch.rand((bsz, 1, n_feat), device=xb_clean.device) * 1.6 + 0.2
        noise_mag = torch.randn_like(xb_clean) * (0.25 * is_pert * ch_sel)
        xb_ep = xb_clean + is_pert * ch_sel * offset_mag + noise_mag

        pref_k = min(8, seq_len - H - 1)
        b_feat = xb_ep[:, :pref_k, :].mean(dim=1, keepdim=True).clamp(0.0, float(self.cfg.fast_feat_base_cap))
        x_cal = xb_ep - cp["alpha_x"][None, None, :] * b_feat

        out_cal = self.net(x_cal, fault_masks=fmb, active_rank_b2=0, use_slow_head=False, use_wm_residual=False)
        r_cal = out_cal["total_logit"]
        p_cal = out_cal["p_monotone_skip"]
        _u, _ufc, y_lat, y_fc = self.net.intra_engine.extract_latent_and_forecasts(
            out_cal["h1"].detach(), p_cal.detach(), r_cal.detach()
        )
        _ = (_u, _ufc)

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

        e_y = y_lat[:, -1, :] - y_fc[:, -1 - H, :]
        sigma_y = (y_lat[:, H : pref_k + H, :] - y_fc[:, :pref_k, :]).abs().mean(dim=1).clamp_min(
            float(self.cfg.surprise_sigma_floor)
        ).detach()
        z_pos = F.relu(e_y) / sigma_y
        top2 = torch.topk(z_pos[:, :N_PATHWAYS], k=2, dim=-1).values.mean(dim=-1)
        coh_last = xb_ep[:, -1, IDX_FEAT_COHERENCE].clamp(0.0, 3.0)
        s_raw = (0.55 * z_pos[:, N_PATHWAYS] + 0.45 * top2) * (0.60 + 0.40 * coh_last / 3.0)
        delta_ttt = cp["w_ttt"] * torch.log1p(F.relu(s_raw - cp["surprise_d0"]))

        z_l2 = (r_cal[:, -1] + delta_path + delta_ttt).clamp(-self.cfg.logit_clip, self.cfg.logit_clip)
        bce_l2 = F.binary_cross_entropy_with_logits(z_l2, y_bin, reduction="none")
        return (bce_l2 * w_bin).sum() / w_bin.sum().clamp_min(1e-6)

    def fit_source(
        self,
        jtext_shots: Sequence[tuple[Any, ...]],
        *,
        val_shots: Sequence[tuple[Any, ...]] | None = None,
        wm_targets_by_shot: Mapping[int, WorldModelTargets] | Sequence[WorldModelTargets | None] | None = None,
        val_wm_targets_by_shot: Mapping[int, WorldModelTargets] | Sequence[WorldModelTargets | None] | None = None,
        source_spec: Any | None = None,
    ) -> dict[str, Any]:
        cfg = self.cfg
        self._seed_all(int(cfg.seed))
        src_dead_ms = (
            float(source_spec.timely_deadline_ms)
            if (source_spec is not None and hasattr(source_spec, "timely_deadline_ms"))
            else float(cfg.deadline_ms)
        )

        def _unpack_item(
            idx: int,
            item: tuple[Any, ...],
            wt_map: Mapping[int, WorldModelTargets] | Sequence[WorldModelTargets | None] | None,
        ) -> tuple[Any, Any, WorldModelTargets | None]:
            if len(item) == 2:
                sd_i, out_i = item
                wt_i = None
            elif len(item) == 3:
                sd_i, wt_i, out_i = item
            else:
                raise ValueError(f"Expected 2- or 3-tuple shot item, got len={len(item)}")
            if wt_i is None and wt_map is not None:
                _, _, sid_i = _extract_outcome_fields(out_i)
                if isinstance(wt_map, Mapping):
                    wt_i = wt_map.get(sid_i if sid_i is not None else idx)
                elif idx < len(wt_map):
                    wt_i = wt_map[idx]
            return sd_i, out_i, wt_i

        promoted_shots: list[tuple[dict[str, Any], Any]] = []
        trimmed_shots: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, float | None, int, str]
        ] = []
        for idx, raw_item in enumerate(jtext_shots):
            sd, out, wt_opt = _unpack_item(idx, raw_item, wm_targets_by_shot)
            X, times, fm, ip_band = self._extract_shot_65(sd)
            dx_obs, v_obs, dx_fut, v_fut = self._extract_wm_targets(sd, len(X), wm_targets=wt_opt)
            is_d, down_time, sid = _extract_outcome_fields(out)
            promoted_shots.append(({"X": X, "times_grid": times, "ip_band": ip_band}, out))
            if not is_d:
                X_tr, t_tr = _trim_jtext_normal_rampdown(X, times, cfg.jtext_normal_rampdown_excl_ms)
                n_keep = len(X_tr)
                fm_tr = fm[:n_keep]
                dx_o_tr, v_o_tr = dx_obs[:n_keep], v_obs[:n_keep]
                dx_f_tr, v_f_tr = dx_fut[:n_keep], v_fut[:n_keep]
            else:
                X_tr, t_tr, fm_tr = X, times, fm
                dx_o_tr, v_o_tr, dx_f_tr, v_f_tr = dx_obs, v_obs, dx_fut, v_fut
            if len(X_tr) == 0:
                continue
            key = idx if sid is None else int(sid)
            trimmed_shots.append(
                (X_tr, t_tr, fm_tr, dx_o_tr, v_o_tr, dx_f_tr, v_f_tr, is_d, down_time, key, ip_band)
            )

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

        records: list[_WMWindowedShotRecord] = []
        shot_win_spans: list[tuple[int, int, bool]] = []
        ep_list: list[dict[str, np.ndarray]] = []
        win_off = 0
        ep_len = max(int(cfg.window_len) + 8, int(cfg.meta_episode_len))

        for rank_i, (X, times, fm, dx_o, v_o, dx_f, v_f, is_d, down_time, key, ip_band) in enumerate(trimmed_shots):
            onset_ms = float(onsets.get(key, cfg.jtext_fls_fallback_ms))
            rec = self._mine_wm_shot_record(
                X,
                times,
                fm,
                dx_o,
                v_o,
                dx_f,
                v_f,
                is_disrupt=is_d,
                down_time=down_time,
                fls_onset_ms=onset_ms,
                scores=None,
                wm_ch_res=None,
                outcome_kind="Near" if is_d else "TN",
                alarm_idx=None,
                shot_id=key,
                rank=rank_i,
                ip_band=ip_band,
                era="SOURCE",
            )
            if rec is not None:
                records.append(rec)
                m = len(rec.y_bin)
                shot_win_spans.append((win_off, win_off + m, bool(is_d)))
                win_off += m

            ep_list.append(
                self._build_shot_meta_episode(
                    X,
                    fm,
                    dx_o,
                    v_o,
                    dx_f,
                    v_f,
                    times,
                    is_disrupt=is_d,
                    down_time=down_time,
                    fls_onset_ms=onset_ms,
                    ep_len=ep_len,
                    cfg=cfg,
                )
            )

        if not records:
            raise ValueError("No valid source witness windows mined in fit_source")
        self.memory.set_source_bank(records)

        X_all = np.concatenate([r.X_wins for r in records], axis=0)
        if isinstance(self.net.tokenizer, PLRPhysicsTokenizer):
            self.net.tokenizer.fit_jtext_knots(X_all.reshape(-1, N_FEATURES_V5))
        if cfg.use_causal_efd:
            self.efd.fit_source(X_all.reshape(-1, N_FEATURES_V5))
        self.efd.reset_target()
        self.proto_mem.clear()
        FM_all = np.concatenate([r.FM_wins for r in records], axis=0)
        DX_obs_all = np.concatenate([r.DX_obs_wins for r in records if r.DX_obs_wins is not None], axis=0)
        V_obs_all = np.concatenate([r.V_obs_wins for r in records if r.V_obs_wins is not None], axis=0)
        DX_fut_all = np.concatenate([r.DX_fut_wins for r in records if r.DX_fut_wins is not None], axis=0)
        V_fut_all = np.concatenate([r.V_fut_wins for r in records if r.V_fut_wins is not None], axis=0)
        Y3_all = np.concatenate([r.y_3h for r in records], axis=0)
        W3_all = np.concatenate([r.w_3h for r in records], axis=0)
        yb_all = np.concatenate([r.y_bin for r in records], axis=0)

        for h_idx in range(3):
            W3_all[:, h_idx] = _balance_binary_weights(Y3_all[:, h_idx], W3_all[:, h_idx]).astype(np.float32)

        if len(X_all) > int(cfg.pretrain_max_windows):
            rng_s = np.random.default_rng(int(cfg.seed))
            pos_i = np.flatnonzero(yb_all >= 0.5)
            neg_i = np.flatnonzero(yb_all < 0.5)
            n_pos = min(len(pos_i), int(cfg.pretrain_max_windows) // 2)
            n_neg = min(len(neg_i), int(cfg.pretrain_max_windows) - n_pos)
            take = np.concatenate([rng_s.choice(pos_i, n_pos, replace=False), rng_s.choice(neg_i, n_neg, replace=False)])
            X_all, FM_all = X_all[take], FM_all[take]
            DX_obs_all, V_obs_all = DX_obs_all[take], V_obs_all[take]
            DX_fut_all, V_fut_all = DX_fut_all[take], V_fut_all[take]
            Y3_all, W3_all = Y3_all[take], W3_all[take]

        val_shot_pool: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, float | None]] = []
        if val_shots:
            for idx, raw_v in enumerate(val_shots):
                sd_v, out_v, wt_v = _unpack_item(idx, raw_v, val_wm_targets_by_shot)
                Xv, tv, fmv, _ = self._extract_shot_65(sd_v)
                dx_ov, v_ov, _, _ = self._extract_wm_targets(sd_v, len(Xv), wm_targets=wt_v)
                is_dv, dt_v, _ = _extract_outcome_fields(out_v)
                if not is_dv:
                    Xv, tv = _trim_jtext_normal_rampdown(Xv, tv, cfg.jtext_normal_rampdown_excl_ms)
                    fmv = fmv[: len(Xv)]
                    dx_ov, v_ov = dx_ov[: len(Xv)], v_ov[: len(Xv)]
                if len(Xv) >= 2:
                    val_shot_pool.append((Xv, tv, fmv, dx_ov, v_ov, bool(is_dv), dt_v))

        # Episode tensors for first-order Meta-TTT
        ep_tensors = {
            k: torch.from_numpy(np.stack([ep[k] for ep in ep_list], axis=0)).to(self.device)
            for k in ep_list[0]
        }
        n_eps = len(ep_list)
        ep_pos_idx = np.flatnonzero(np.array([int(ep["is_disrupt"]) for ep in ep_list]) > 0)
        ep_neg_idx = np.flatnonzero(np.array([int(ep["is_disrupt"]) for ep in ep_list]) == 0)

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
        last_meta_pre = 0.0
        last_meta_post = 0.0
        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        noise_std = float(max(0.0, cfg.pretrain_input_noise_std))
        drop_prob = float(np.clip(cfg.pretrain_feature_drop_prob, 0.0, 0.5))
        crop_prob = float(np.clip(cfg.pretrain_crop_aug_prob, 0.0, 0.9))
        L_win = int(cfg.window_len)
        hw = self.net.head.horizon_weights.to(device=self.device, dtype=torch.float32)
        ls = float(np.clip(cfg.pretrain_label_smoothing, 0.0, 0.2))
        clip_v = float(cfg.logit_clip)
        lam_world = float(cfg.lambda_world)
        lam_meta = float(cfg.lambda_meta)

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
                dx_ob = torch.from_numpy(DX_obs_all[idx_b]).to(self.device)
                v_ob = torch.from_numpy(V_obs_all[idx_b]).to(self.device)
                dx_fb = torch.from_numpy(DX_fut_all[idx_b]).to(self.device)
                v_fb = torch.from_numpy(V_fut_all[idx_b]).to(self.device)
                y3b = torch.from_numpy(Y3_all[idx_b]).to(self.device)
                w3b = torch.from_numpy(W3_all[idx_b]).to(self.device)
                yb_t = y3b * (1.0 - ls) + 0.5 * ls if ls > 0.0 else y3b

                if noise_std > 0.0:
                    xb = xb + torch.randn_like(xb) * noise_std
                if drop_prob > 0.0:
                    keep_ch = (torch.rand((xb.shape[0], 1, xb.shape[2]), device=self.device) >= drop_prob).to(xb.dtype)
                    xb = xb * keep_ch

                # Stage-A cross-device spike + channel scale augmentation on `dx_ob_aug`
                # Teaches [WM-RES] to reject 1-2 step 5x-20x sensor glitches and single-channel noise drift
                dx_ob_aug = dx_ob.clone()
                if torch.rand(1).item() < 0.50 and dx_ob_aug.shape[1] >= 4:
                    bsz_a, l_a, c_a = dx_ob_aug.shape
                    # Random per-channel scale drift (0.5x..2.5x) on observed channels
                    ch_scale = torch.empty((bsz_a, 1, c_a), device=self.device).uniform_(0.6, 2.2)
                    dx_ob_aug = dx_ob_aug * ch_scale
                    # Inject 1-2 step extreme glitches (5x..20x) on 1-3 random channels
                    n_sp_b = max(1, bsz_a // 3)
                    sp_b = torch.randint(0, bsz_a, (n_sp_b, 2), device=self.device)
                    sp_t = torch.randint(0, l_a, (n_sp_b, 2), device=self.device)
                    sp_c = torch.randint(0, c_a, (n_sp_b, 2), device=self.device)
                    sp_val = (torch.randint(0, 2, (n_sp_b, 2), device=self.device).float() * 2.0 - 1.0) * torch.empty(
                        (n_sp_b, 2), device=self.device
                    ).uniform_(5.0, 20.0)
                    dx_ob_aug[sp_b, sp_t, sp_c] = dx_ob_aug[sp_b, sp_t, sp_c] + sp_val * v_ob[sp_b, sp_t, sp_c]

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = self.net(
                        xb,
                        fault_masks=fmb,
                        active_rank_b2=0,
                        use_slow_head=False,
                        use_wm_residual=False,
                        return_world_model=True,
                        world_stem_grad_scale=float(cfg.stem_world_grad_scale),
                    )
                    # 1. Clean v5/v7 L_disrupt purely on Head_0 (`base_logits_3h`) for >= 0.860 zero-shot M0!
                    base_3h = out["base_logits_3h"][:, -1, :].float().clamp(-clip_v, clip_v)
                    bce_base = F.binary_cross_entropy_with_logits(base_3h, yb_t, reduction="none")
                    den_w = (w3b * hw[None, :]).sum().clamp_min(1e-6)
                    l_disrupt = (bce_base * w3b * hw[None, :]).sum() / den_w

                    p_last = out["p_logits_3h"][:, -1, :, :].float().clamp(-clip_v, clip_v)
                    bce_p = F.binary_cross_entropy_with_logits(
                        p_last, yb_t[:, None, :].expand_as(p_last), reduction="none"
                    )
                    w_p = w3b[:, None, :].expand_as(p_last)
                    l_disrupt = l_disrupt + float(cfg.pathway_aux_loss_weight) * (
                        (bce_p * w_p * hw[None, None, :]).sum() / (w_p * hw[None, None, :]).sum().clamp_min(1e-6)
                    )
                    pr_last = out["prior_logits_3h"][:, -1, :].float().clamp(-clip_v, clip_v)
                    bce_pr = F.binary_cross_entropy_with_logits(pr_last, yb_t, reduction="none")
                    l_disrupt = l_disrupt + float(cfg.prior_aux_loss_weight) * (
                        (bce_pr * w3b * hw[None, :]).sum() / den_w
                    )

                    # IntraShotV7Adapter forward-dynamics priors trained cleanly on detached H1 & Head_0
                    H_f = int(cfg.forecast_horizon_steps)
                    u_lat, u_fc, y_lat, y_fc, z_pool_h1, z_rec_h1 = self.net.intra_engine.extract_latent_and_forecasts(
                        out["h1"].detach(),
                        out["p_monotone_skip"].detach(),
                        out["base_total_logit"].detach(),
                        return_recon=True,
                    )
                    if u_lat.shape[1] > H_f:
                        loss_u = F.huber_loss(u_fc[:, :-H_f, :], u_lat[:, H_f:, :].detach(), delta=1.0)
                        loss_y = F.huber_loss(y_fc[:, :-H_f, :], y_lat[:, H_f:, :].detach(), delta=1.0)
                        l_disrupt = l_disrupt + float(cfg.forecast_loss_weight) * (loss_u + 0.65 * loss_y)
                    if float(cfg.recon_loss_weight) > 0.0:
                        l_disrupt = l_disrupt + float(cfg.recon_loss_weight) * F.mse_loss(z_rec_h1, z_pool_h1.detach())

                    # 2. L_world: 23-ch masked heteroscedastic Huber loss on valid_fut == 1 (`h1.detach() -> Block2 -> wm_head`)
                    l_world = compute_world_model_loss(
                        out["dx_hat"][:, -1, :],
                        out["log_var"][:, -1, :],
                        dx_fb,
                        v_fb,
                        huber_delta=float(cfg.world_huber_delta),
                        log_var_min=float(cfg.world_log_var_min),
                    )
                    loss = l_disrupt + lam_world * l_world

                # 3. L_meta: First-order Meta-TTT on shot episodes (float32 for crisp inner grad)
                if lam_meta > 0.0 and n_eps >= 2:
                    m_ep = min(n_eps, int(cfg.meta_episodes_per_batch))
                    if len(ep_pos_idx) >= 1 and len(ep_neg_idx) >= 1:
                        k_p = min(len(ep_pos_idx), max(1, m_ep // 2))
                        k_n = min(len(ep_neg_idx), max(1, m_ep - k_p))
                        sel_ep = np.concatenate(
                            [
                                rng.choice(ep_pos_idx, size=k_p, replace=False),
                                rng.choice(ep_neg_idx, size=k_n, replace=False),
                            ]
                        )
                    else:
                        sel_ep = rng.choice(n_eps, size=m_ep, replace=False)
                    sel_t = torch.from_numpy(sel_ep).to(self.device)
                    ep_sub = {k: v[sel_t] for k, v in ep_tensors.items()}
                    l_meta, m_pre, m_post = self._compute_first_order_meta_ttt_loss(ep_sub)
                    last_meta_pre, last_meta_post = m_pre, m_post
                    loss = loss + lam_meta * l_meta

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
                    for Xv, tv, fmv, dx_ov, v_ov, is_dv, dt_v in val_shot_pool:
                        elig = eligible_mask(tv, dt_v if is_dv else None, deadline_ms=val_dead_ms)
                        if not np.any(elig):
                            continue
                        xvt = torch.from_numpy(Xv[None, :, :]).to(self.device)
                        fmvt = torch.from_numpy(fmv[None, :, :]).to(self.device)
                        dx_ot = torch.from_numpy(dx_ov[None, :, :]).to(self.device)
                        v_ot = torch.from_numpy(v_ov[None, :, :]).to(self.device)
                        hs_v, bd_v, tc_v = self.net.encode_stem(xvt, fault_masks=fmvt, use_slow_head=False)
                        h1_v, _, _ = self.net.run_block1_chunked(hs_v)
                        dec_v = self.net.run_block2_head_chunked(
                            h1_v,
                            bd_v,
                            tc_v,
                            active_rank_b2=0,
                            use_slow_head=False,
                            use_wm_residual=False,
                        )
                        zv = dec_v["base_total_logit"][0].clamp(-clip_v, clip_v).detach().cpu().numpy()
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
            for _ in range(meta_epochs):
                perm_m = rng.permutation(n_samples)
                for b_idx, b0 in enumerate(range(0, n_samples, bsz)):
                    if b_idx >= 16:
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

        # 4. Calibrate source quiet residual scale (23-ch MAD), `warm_prior`, quiet energy ref, and normal peak origin
        self.net.reset_slow_adapters()
        self.net.eval()
        cal_pool_raw = val_shots if val_shots else jtext_shots
        abs_errs_by_ch: list[list[np.ndarray]] = [[] for _ in range(N_WM_CHANNELS)]
        energy_vals: list[float] = []
        normal_peaks: list[float] = []
        normal_u_means: list[float] = []
        normal_u_stds: list[float] = []
        safe_p_rows: list[np.ndarray] = []
        safe_err_y: list[np.ndarray] = []
        H_v7 = int(cfg.forecast_horizon_steps)

        with torch.no_grad():
            for idx, raw_c in enumerate(cal_pool_raw):
                sd_c, out_c, wt_c = _unpack_item(idx, raw_c, val_wm_targets_by_shot if val_shots else wm_targets_by_shot)
                is_d, _, _ = _extract_outcome_fields(out_c)
                if is_d:
                    continue
                Xc, tc_g, fmc, _ = self._extract_shot_65(sd_c)
                dx_oc, v_oc, _, _ = self._extract_wm_targets(sd_c, len(Xc), wm_targets=wt_c)
                Xc, tc_g = _trim_jtext_normal_rampdown(Xc, tc_g, cfg.jtext_normal_rampdown_excl_ms)
                n_k = len(Xc)
                fmc, dx_oc, v_oc = fmc[:n_k], dx_oc[:n_k], v_oc[:n_k]
                if n_k < 2:
                    continue
                xt = torch.from_numpy(Xc[None, :, :]).to(self.device)
                fmt = torch.from_numpy(fmc[None, :, :]).to(self.device)
                dx_ot = torch.from_numpy(dx_oc[None, :, :]).to(self.device)
                v_ot = torch.from_numpy(v_oc[None, :, :]).to(self.device)
                hs, bd, tc_t = self.net.encode_stem(xt, fault_masks=fmt, use_slow_head=False)
                h1, _, _ = self.net.run_block1_chunked(hs)
                dec = self.net.run_block2_head_chunked(
                    h1,
                    bd,
                    tc_t,
                    dx_obs=dx_ot,
                    valid_obs=v_ot,
                    active_rank_b2=0,
                    use_slow_head=False,
                    use_wm_residual=False,
                )
                _, _, y_lat, y_fc = self.net.intra_engine.extract_latent_and_forecasts(
                    h1, dec["p_monotone_skip"], dec["base_total_logit"]
                )
                p_np = dec["p_monotone_skip"][0].detach().cpu().numpy()
                safe_p_rows.append(p_np[_sample_even_indices(n_k, 20)])
                if n_k > H_v7 + 2:
                    ey = (y_lat[0, H_v7:] - y_fc[0, :-H_v7]).abs().detach().cpu().numpy()
                    safe_err_y.append(ey[_sample_even_indices(len(ey), 16)])
                dx_del = align_forecast_to_obs(dec["dx_hat"], horizon_ms=cfg.horizon_ms, stride=cfg.stride)
                e_np = (v_ot * (dx_ot - dx_del))[0].detach().cpu().numpy()
                vo_np = v_ot[0].detach().cpu().numpy()
                for c in range(N_WM_CHANNELS):
                    m_c = vo_np[:, c] > 0.5
                    if np.any(m_c):
                        abs_errs_by_ch[c].append(np.abs(e_np[m_c, c]))

                z_np = dec["base_total_logit"][0].clamp(-clip_v, clip_v).detach().cpu().numpy()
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

        scale_arr = np.ones(N_WM_CHANNELS, dtype=np.float32)
        for c in range(N_WM_CHANNELS):
            if abs_errs_by_ch[c]:
                vals = np.concatenate(abs_errs_by_ch[c], axis=0)
                scale_arr[c] = float(max(cfg.wm_scale_floor, 1.4826 * float(np.median(vals))))
        with torch.no_grad():
            self.net.head.wm_scale_quiet.copy_(torch.from_numpy(scale_arr).to(self.device))

        # Second lightweight pass on quiet normal shots to record persistent excess ref, `wm_u_quiet_mean`, and quiet base logit
        u_persist_by_ch: list[list[np.ndarray]] = [[] for _ in range(N_WM_CHANNELS)]
        base_quiet_meds: list[float] = []
        with torch.no_grad():
            for idx, raw_c in enumerate(cal_pool_raw):
                sd_c, out_c, wt_c = _unpack_item(idx, raw_c, val_wm_targets_by_shot if val_shots else wm_targets_by_shot)
                is_d, _, _ = _extract_outcome_fields(out_c)
                if is_d:
                    continue
                Xc, tc_g, fmc, _ = self._extract_shot_65(sd_c)
                dx_oc, v_oc, _, _ = self._extract_wm_targets(sd_c, len(Xc), wm_targets=wt_c)
                Xc, _ = _trim_jtext_normal_rampdown(Xc, tc_g, cfg.jtext_normal_rampdown_excl_ms)
                n_k = len(Xc)
                if n_k < 4:
                    continue
                fmc, dx_oc, v_oc = fmc[:n_k], dx_oc[:n_k], v_oc[:n_k]
                xt = torch.from_numpy(Xc[None, :, :]).to(self.device)
                fmt = torch.from_numpy(fmc[None, :, :]).to(self.device)
                dx_ot = torch.from_numpy(dx_oc[None, :, :]).to(self.device)
                v_ot = torch.from_numpy(v_oc[None, :, :]).to(self.device)
                hs, bd, tc_t = self.net.encode_stem(xt, fault_masks=fmt, use_slow_head=False)
                h1, _, _ = self.net.run_block1_chunked(hs)
                dec = self.net.run_block2_head_chunked(
                    h1, bd, tc_t, dx_obs=dx_ot, valid_obs=v_ot, active_rank_b2=0, use_wm_residual=True
                )
                dx_del_c = align_forecast_to_obs(dec["dx_hat"], horizon_ms=cfg.horizon_ms, stride=cfg.stride)
                r_diag = self.net.head.compute_residual_diagnostics(dx_ot, v_ot, dx_del_c)
                up_np = r_diag["u_abs_persist"][0].detach().cpu().numpy()
                for c in range(N_WM_CHANNELS):
                    mc = v_oc[:, c] > 0.5
                    if np.any(mc):
                        u_persist_by_ch[c].append(up_np[mc, c])
                re_np = dec["res_energy"][0].detach().cpu().numpy()
                vo_s = v_oc.sum(axis=-1) > 0.0
                if np.any(vo_s):
                    energy_vals.append(float(np.median(re_np[vo_s])))
                bz = dec["base_total_logit"][0].clamp(-clip_v, clip_v).detach().cpu().numpy()
                base_quiet_meds.append(float(np.median(bz)))

        u_quiet_arr = np.zeros(N_WM_CHANNELS, dtype=np.float32)
        for c in range(N_WM_CHANNELS):
            if u_persist_by_ch[c]:
                u_quiet_arr[c] = float(np.clip(np.median(np.concatenate(u_persist_by_ch[c], axis=0)), 0.0, 1.5))
        with torch.no_grad():
            self.net.head.wm_u_quiet_mean.copy_(torch.from_numpy(u_quiet_arr).to(self.device))
        if energy_vals:
            with torch.no_grad():
                self.net.head.wm_energy_quiet_ref.fill_(float(max(0.20, np.median(energy_vals))))

        if normal_peaks:
            peaks_arr = np.sort(np.asarray(normal_peaks, dtype=np.float64))
            src_med = float(np.median(peaks_arr))
            with torch.no_grad():
                self.net.head.base_origin_shift.sub_(src_med)
                if base_quiet_meds:
                    self.net.head.base_quiet_logit_ref.fill_(float(np.median(base_quiet_meds)) - src_med)
            self.source_normal_peaks_ = peaks_arr - src_med
            self.source_normal_mean_ = float(np.median(normal_u_means))
            self.source_normal_std_ = float(max(0.05, np.median(normal_u_stds)))
        elif base_quiet_meds:
            with torch.no_grad():
                self.net.head.base_quiet_logit_ref.fill_(float(np.median(base_quiet_meds)))

        self.net.freeze_jtext_backbone()
        if self.net.training:
            self.net.eval()
        self.efd.reset_target()
        self.proto_mem.clear()
        self._initial_frozen_fp = self.net.frozen_backbone_fingerprint()

        self._source_fitted = True
        self._version = 0
        self._active_r_b1 = 0
        self._active_r_b2 = int(cfg.lora_rank_b2_min) if cfg.use_slow_lora else 0
        self._active_pos_cap = float(cfg.slow_res_pos_cap_min)
        self._active_neg_cap = float(cfg.slow_res_neg_cap_min)
        self._oof_fold_states = []
        self._oof_fold_map = {}
        self._slow_ensemble_states = []
        self._shot_id_to_rank = {}
        self._cached_src_h1 = None
        self._v0_safe_peaks = []
        self._v0_dc_shift = 0.0
        self._init_slow_anchor_weights = None
        self._shot_fold_registry = {}
        self._fold_class_counts = [[0, 0], [0, 0], [0, 0]]
        self._shot_mil_records = []
        self._shot_mil_by_sid = {}
        self._triview_records = []
        self._triview_by_sid = {}
        self._triview_fold_bundles = []
        self._triview_w_prior = float(cfg.triview_prior_w0)
        self._v0_norm_peaks = []
        self._v1_oof_states = []
        self._v1_q84_oof_n = 0.0
        self._mil_q84_oof_n = 0.0
        self._oof_normal_cache = {}
        self._last_src_cache = None

        return {
            "arch_name": self.arch_name,
            "horizon_ms": int(cfg.horizon_ms),
            "stride": int(cfg.stride),
            "n_source_shots": len(records),
            "n_source_disrupt": sum(1 for r in records if r.is_disrupt),
            "n_source_normal": sum(1 for r in records if not r.is_disrupt),
            "n_source_windows": int(n_samples),
            "final_train_loss": float(final_loss),
            "meta_query_loss_pre": float(last_meta_pre),
            "meta_query_loss_post": float(last_meta_post),
            "best_val_auc": None if best_val_util < 0.0 else float(best_val_util),
            "wm_scale_quiet_mean": float(np.mean(scale_arr)),
            "wm_energy_quiet_ref": float(self.net.head.wm_energy_quiet_ref.item()),
            "param_count": self.param_count,
            "param_audit": self.audit_parameter_disjointness(),
            "frozen_backbone_fingerprint": self._initial_frozen_fp,
        }

    def _current_v0_q84(self) -> float:
        prior = float(self.cfg.v0_prior_q84)
        n_p = len(self._v0_norm_peaks)
        if n_p == 0:
            return prior
        q84_emp = float(np.quantile(np.asarray(self._v0_norm_peaks, dtype=np.float64), 0.84))
        if n_p < 6:
            w = float(n_p) / 6.0
            return w * q84_emp + (1.0 - w) * prior
        return q84_emp

    def _v1_blend_weight(self, n_tot: int) -> float:
        cfg = self.cfg
        ramp_k = max(1.0, float(cfg.v1_blend_ramp_shots))
        t_frac = float(np.clip(float(n_tot) / ramp_k, 0.0, 1.0))
        return float(cfg.v1_early_blend_weight) + t_frac * (
            float(cfg.v1_slow_blend_weight) - float(cfg.v1_early_blend_weight)
        )

    def _eval_v1_seq(
        self,
        h1: torch.Tensor,
        basis_dict: Mapping[str, torch.Tensor],
        tc_t: torch.Tensor,
        states: Sequence[Mapping[str, torch.Tensor]],
        *,
        r_b2: int,
        pos_cap: float,
        neg_cap: float,
    ) -> np.ndarray:
        n_steps = int(h1.shape[1])
        if n_steps == 0 or not states:
            return np.zeros(n_steps, dtype=np.float64)
        clip_v = float(self.cfg.logit_clip)
        saved_slow = self.net.extract_slow_state_dict(to_cpu=False)
        acc = torch.zeros(n_steps, dtype=torch.float32, device=self.device)
        try:
            self.net.eval()
            with torch.no_grad():
                for st_m in states:
                    self.net.load_slow_state_dict(st_m)
                    dec = self.net.run_block2_head_chunked(
                        h1,
                        basis_dict,
                        tc_t,
                        active_rank_b2=r_b2,
                        use_slow_head=True,
                        use_wm_residual=False,
                        pos_res_cap=pos_cap,
                        neg_res_cap=neg_cap,
                        return_pathway_attn=False,
                    )
                    acc = acc + dec["total_logit"][0].float().clamp(-clip_v, clip_v)
            return (acc / float(len(states))).detach().cpu().numpy().astype(np.float64)
        finally:
            self.net.load_slow_state_dict(saved_slow)

    # ------------------------------------------------------------------
    # Strictly Causal Intra-Shot Scoring (`score_shot`, Exact 3-Term Additivity)
    # ------------------------------------------------------------------

    def score_shot(
        self,
        shot_data: Any,
        *,
        wm_targets: WorldModelTargets | None = None,
        ip_band: str | None = None,
        state_gate: np.ndarray | None = None,
        tau_watch: float | None = None,
        compute_shap: bool = False,
        return_attn: bool = False,
    ) -> PhysTTWMRiskOutput:
        _ = (tau_watch, compute_shap)
        X, _, fm, inferred_band = self._extract_shot_65(shot_data)
        _ = inferred_band if ip_band is None else str(ip_band)
        n = len(X)
        cfg = self.cfg

        if n == 0:
            e1 = np.empty(0, dtype=np.float64)
            e1_f32 = np.empty(0, dtype=np.float32)
            e5 = np.empty((0, N_PATHWAYS), dtype=np.float64)
            return PhysTTWMRiskOutput(
                pathway_logits=e5,
                fast_ood_logit=e1,
                total_logit=e1,
                fast_state_trace={
                    "started_neutral": True,
                    "reset_at_end": True,
                    "use_fast_intra": bool(cfg.use_fast_intra),
                    "horizon_ms": int(cfg.horizon_ms),
                    "stride": int(cfg.stride),
                    "wm_ttt_n_params_updated": 0,
                    "wm_ttt_n_steps": 0,
                    "wm_ttt_delta_l2_norm": 0.0,
                    "wm_ttt_loss_init": 0.0,
                    "wm_ttt_loss_final": 0.0,
                    "wm_residual_energy_peak": 0.0,
                    "wm_channel_residual_peak_23": np.zeros(N_WM_CHANNELS, dtype=np.float32),
                    "wm_group_residual_peak_5": np.zeros(N_WM_GROUPS, dtype=np.float32),
                    "intra_ttt_n_params_updated": 0,
                    "intra_ttt_n_steps": 0,
                    "intra_ttt_delta_l2_norm": 0.0,
                    "intra_ttt_loss_init": 0.0,
                    "intra_ttt_loss_final": 0.0,
                    "anchor_frozen_trace": np.empty(0, dtype=np.int8),
                    "gate_trace": np.empty(0, dtype=np.int8),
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
                    "jtext_core": e1,
                    "intra_wm_ttt": e1,
                    "inter_slow": e1,
                    "inter_slow_lora": e1,
                    "inter_head": e1,
                    "total_logit": e1,
                },
                intra_wm_ttt=e1,
                inter_slow=e1,
                wm_residual_energy=e1_f32,
                wm_group_scores=np.empty((0, N_WM_GROUPS), dtype=np.float32),
                wm_channel_residual_23=np.empty((0, N_WM_CHANNELS), dtype=np.float32),
            )

        dx_obs, valid_obs, _, _ = self._extract_wm_targets(shot_data, n, wm_targets=wm_targets)
        if self.net.training:
            self.net.eval()

        use_triview = bool(cfg.use_slow_inter and cfg.use_triview_slow)
        has_slow = bool(
            cfg.use_slow_inter
            and self._version > 0
            and (len(self._triview_fold_bundles) > 0 if use_triview else (self.net.head.slow_shot_mil is not None))
        )
        clip_v = float(cfg.logit_clip)
        apply_v0_dc = bool(
            (not use_triview) and cfg.use_jtext_core and cfg.use_slow_inter and self._version == 0 and cfg.use_v0_dc_align
        )
        v0_scale = float(cfg.v0_logit_scale) if ((not use_triview) and cfg.use_jtext_core and cfg.use_slow_inter and (has_slow or apply_v0_dc)) else 1.0
        v0_shift = float(self._v0_dc_shift) if apply_v0_dc else 0.0
        q_rank_cur = int(self._auto_rank)
        slow_ens_arg = (
            self._slow_ensemble_states
            if ((not use_triview) and has_slow and len(self._slow_ensemble_states) > 1)
            else None
        )
        band_eff: str | np.ndarray = (
            inferred_band if ip_band is None else (ip_band if isinstance(ip_band, np.ndarray) else str(ip_band))
        )
        n_tot_revealed = int(self.memory.n_target_total)
        w_p_tv = float(self._triview_w_prior) if (use_triview and self._version > 0) else float(cfg.triview_prior_w0)
        intra_scale = (
            (
                float(cfg.m3_intra_early_scale)
                if n_tot_revealed < int(cfg.m3_intra_mature_after_shots)
                else float(cfg.m3_intra_late_scale)
            )
            if (cfg.use_slow_inter and cfg.use_fast_intra)
            else 1.0
        )

        # 1. Frozen L0 + L1 + Base J-TEXT Core (always active_rank_b2=0, use_slow_head=False, use_wm_residual=False)
        with torch.no_grad():
            xt = torch.from_numpy(X[None, :, :]).to(self.device)
            fmt = torch.from_numpy(fm[None, :, :]).to(self.device)
            dx_ot = torch.from_numpy(dx_obs[None, :, :]).to(self.device)
            v_ot = torch.from_numpy(valid_obs[None, :, :]).to(self.device)

            h_stem, basis_dict, tc_t = self.net.encode_stem(xt, fault_masks=fmt, use_slow_head=False)
            h1, a5_1, a6_1 = self.net.run_block1_chunked(h_stem, return_pathway_attn=return_attn)

            if cfg.use_jtext_core:
                src_dec = self.net.run_block2_head_chunked(
                    h1,
                    basis_dict,
                    tc_t,
                    active_rank_b2=0,
                    use_slow_head=False,
                    use_wm_residual=False,
                    return_pathway_attn=(return_attn and not cfg.use_fast_intra),
                )
                src_tot_t = src_dec["base_total_logit"][0].clamp(-clip_v, clip_v)
                p_slow_l2 = src_dec["p_monotone_skip"][0].detach().cpu().numpy().astype(np.float64)
                mono_skip = src_dec["monotone_skip"][0].detach().cpu().numpy().astype(np.float64)
                thm_contrib = src_dec["thm_contrib"][0].detach().cpu().numpy().astype(np.float64)
                p_mod = src_dec["p_logits"][0].detach().cpu().numpy().astype(np.float64)
                g_mod = src_dec["g_logit"][0].detach().cpu().numpy().astype(np.float64)
                h3_mod = src_dec["logits_3h"][0].detach().cpu().numpy().astype(np.float64)
                h_pool_0 = src_dec["h_pool"][0].detach()
                a5_2 = src_dec["attn_5x5"]
                a6_2 = src_dec["attn_6x6"]
            else:
                src_dec = None
                src_tot_t = torch.zeros(n, dtype=h1.dtype, device=self.device)
                p_slow_l2 = np.zeros((n, N_PATHWAYS), dtype=np.float64)
                mono_skip = np.zeros(n, dtype=np.float64)
                thm_contrib = np.zeros((n, N_THEOREM_GROUPS), dtype=np.float64)
                p_mod = np.zeros((n, N_PATHWAYS), dtype=np.float64)
                g_mod = np.zeros(n, dtype=np.float64)
                h3_mod = np.zeros((n, 3), dtype=np.float64)
                h_pool_0 = torch.zeros((n, 3 * int(cfg.d_model)), dtype=h1.dtype, device=self.device)
                a5_2 = None
                a6_2 = None

            source_core = src_tot_t.detach().cpu().numpy().astype(np.float64)
            self._last_h_pool_cache = (n, h_pool_0)
            self._last_src_cache = (n, source_core, p_slow_l2, thm_contrib, h1.detach(), h_pool_0, p_mod, band_eff)

        z_v1_aligned: np.ndarray | None = None
        if use_triview and has_slow and cfg.use_v1_pathway_slow and self._v1_oof_states:
            # Evaluate V1_clean cross-pathway LoRA branch BEFORE WorldModelIntraTTT (zero weight cross-talk!)
            z_v1_raw = self._eval_v1_seq(
                h1,
                basis_dict,
                tc_t,
                self._v1_oof_states,
                r_b2=int(self._active_r_b2),
                pos_cap=float(self._active_pos_cap),
                neg_cap=float(self._active_neg_cap),
            )
            z_v1_aligned = z_v1_raw - float(self._v1_q84_oof_n)

        attn_wm_paths: np.ndarray | None = None
        # 2. Stage B-1: 23-Channel World-Model Intra-Shot TTT (only when use_fast_intra=True)
        if cfg.use_fast_intra and bool(cfg.ttt_enabled):
            ext_g = (
                None
                if state_gate is None
                else np.where(np.asarray(state_gate, dtype=np.int8) > 0, 1, 0).astype(np.int8)
            )
            if use_triview:
                v0_sc_ttt = 1.0 if self._version == 0 else w_p_tv
                v0_sh_ttt = self._current_v0_q84() if self._version == 0 else float(self._mil_q84_oof_n)
                gate_ref_seq = np.clip(v0_sc_ttt * source_core - v0_sh_ttt, -clip_v, clip_v)
            else:
                v0_sc_ttt = v0_scale
                v0_sh_ttt = v0_shift
                gate_ref_seq = np.clip(source_core * v0_scale - v0_shift, -clip_v, clip_v)
            ttt_runner = WorldModelIntraTTT(cfg)
            ttt_res = ttt_runner.run_shot(
                self.net,
                h1,
                basis_dict,
                tc_t,
                dx_ot,
                v_ot,
                gate_ref_seq,
                ext_g,
                r_b2_act=0,
                use_head_act=False,
                pos_cap=float(cfg.wm_res_pos_cap),
                neg_cap=float(cfg.wm_res_neg_cap),
                clip_v=clip_v,
                v0_shift=v0_sh_ttt,
                v0_scale=v0_sc_ttt,
                return_pathway_attn=return_attn,
            )
            delta_b2_ttt = np.asarray(ttt_res["delta_b2_ttt"], dtype=np.float64)
            wm_res_logit = np.asarray(ttt_res["wm_res_logit"], dtype=np.float64)
            res_energy = np.asarray(ttt_res["res_energy"], dtype=np.float32)
            group_scores = np.asarray(ttt_res["group_scores"], dtype=np.float32)
            ch_res_23 = np.asarray(ttt_res["e_abs_norm"], dtype=np.float32)
            attn_wm_paths = ttt_res["attn_wm_to_paths"]
            anchor_frozen_ttt = np.asarray(ttt_res["anchor_frozen_trace"], dtype=np.int8)
            if return_attn and ttt_res["attn_5x5"] is not None:
                a5_2 = ttt_res["attn_5x5"]
                a6_2 = ttt_res["attn_6x6"]
            ttt_tel = ttt_res
        else:
            delta_b2_ttt = np.zeros(n, dtype=np.float64)
            wm_res_logit = np.zeros(n, dtype=np.float64)
            res_energy = np.zeros(n, dtype=np.float32)
            group_scores = np.zeros((n, N_WM_GROUPS), dtype=np.float32)
            ch_res_23 = np.zeros((n, N_WM_CHANNELS), dtype=np.float32)
            anchor_frozen_ttt = np.zeros(n, dtype=np.int8)
            ttt_tel = {
                "wm_ttt_n_params_updated": 0,
                "wm_ttt_n_steps": 0,
                "wm_ttt_delta_l2_norm": 0.0,
                "wm_ttt_loss_init": 0.0,
                "wm_ttt_loss_final": 0.0,
                "wm_residual_energy_peak": 0.0,
                "wm_channel_residual_peak_23": np.zeros(N_WM_CHANNELS, dtype=np.float32),
                "wm_group_residual_peak_5": np.zeros(N_WM_GROUPS, dtype=np.float32),
            }

        # 3. Stage C: Unified Step-Level `V1_clean + Dual-View Shot-MIL` with `q84_oof_n` Zero-Point Alignment
        if use_triview:
            if has_slow and len(self._triview_fold_bundles) > 0:
                alpha_tv = float(
                    np.clip(
                        (float(n_tot_revealed) - float(cfg.triview_alpha_start_shots))
                        / max(1.0, float(cfg.triview_alpha_ramp_shots)),
                        0.0,
                        1.0,
                    )
                )
                feat_tv = _build_triview_features(
                    X,
                    fm,
                    p_mod,
                    thm_contrib,
                    source_core,
                    band_eff,
                    group_scores=(group_scores if cfg.use_fast_intra else None),
                    include_wm_groups=bool(cfg.use_fast_intra),
                )
                with torch.no_grad():
                    xt_tv = torch.from_numpy(feat_tv).unsqueeze(0).to(self.device)
                    dm_acc = torch.zeros(n, dtype=torch.float32, device=self.device)
                    inv_nb = 1.0 / float(len(self._triview_fold_bundles))
                    for bundle_fk in self._triview_fold_bundles:
                        for vname, vw, nn_m in bundle_fk:
                            nn_m.eval()
                            vo = nn_m.forward_seq(xt_tv)
                            if vname == "realmlp":
                                vo = vo.mean(dim=-1)
                            dm_acc = dm_acc + (float(vw) * inv_nb) * vo[0].float()
                    dm_step_np = dm_acc.detach().cpu().numpy().astype(np.float64)
                z_mil_aligned = np.clip(w_p_tv * source_core + alpha_tv * dm_step_np, -clip_v, clip_v) - float(
                    self._mil_q84_oof_n
                )
                if z_v1_aligned is not None:
                    w_v1 = self._v1_blend_weight(n_tot_revealed)
                    slow_total = np.clip(w_v1 * z_v1_aligned + (1.0 - w_v1) * z_mil_aligned, -clip_v, clip_v)
                else:
                    slow_total = np.clip(z_mil_aligned, -clip_v, clip_v)
            elif z_v1_aligned is not None:
                slow_total = np.clip(z_v1_aligned, -clip_v, clip_v)
            else:
                slow_total = np.clip(source_core - self._current_v0_q84(), -clip_v, clip_v)
            inter_slow_lora = np.zeros(n, dtype=np.float64)
            inter_head = slow_total - source_core
            inter_slow = inter_head
        elif has_slow:
            assert self.net.head.slow_shot_mil is not None
            act_dim = (N_FEATURES_V5 + 3 + N_WM_GROUPS) if cfg.use_fast_intra else (N_FEATURES_V5 + 3)
            with torch.no_grad():
                wme_np = np.zeros((n, N_WM_CHANNELS), dtype=np.float32)
                if cfg.use_fast_intra and len(group_scores) == n:
                    wme_np[:, :N_WM_GROUPS] = group_scores.astype(np.float32, copy=False)
                wme_in_t = torch.from_numpy(wme_np[None, :, :]).to(self.device)
                x91_t = torch.cat([xt, fmt, wme_in_t], dim=-1)
                if slow_ens_arg is not None:
                    saved_mil_st = {
                        k: v.detach().clone()
                        for k, v in self.net.extract_slow_state_dict(to_cpu=False).items()
                        if k.startswith("head.slow_shot_mil.")
                    }
                    try:
                        dm_acc = torch.zeros(n, dtype=torch.float32, device=self.device)
                        for st_m in slow_ens_arg:
                            self.net.load_slow_state_dict(st_m)
                            dm_acc = dm_acc + self.net.head.slow_shot_mil(x91_t, active_dim=act_dim)[0]
                        delta_mil_np = (dm_acc / float(len(slow_ens_arg))).detach().cpu().numpy().astype(np.float64)
                    finally:
                        self.net.load_slow_state_dict(saved_mil_st)
                else:
                    delta_mil_np = (
                        self.net.head.slow_shot_mil(x91_t, active_dim=act_dim)[0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
            slow_total = np.clip(v0_scale * source_core + delta_mil_np, -clip_v, clip_v)
            inter_slow_lora = np.zeros(n, dtype=np.float64)
            inter_head = slow_total - source_core
            inter_slow = inter_head
        else:
            if cfg.use_slow_inter and apply_v0_dc:
                slow_total = np.clip(source_core * v0_scale - v0_shift, -clip_v, clip_v)
                inter_slow_lora = np.zeros(n, dtype=np.float64)
                inter_head = slow_total - source_core
                inter_slow = inter_head
            else:
                slow_total = source_core.copy()
                inter_slow_lora = np.zeros(n, dtype=np.float64)
                inter_head = np.zeros(n, dtype=np.float64)
                inter_slow = np.zeros(n, dtype=np.float64)

        # 4. Stage B-2: WM-Gated `v7` Quiet-Phase Safe Anchor + Multi-Pathway/VDE Surge Kernel
        if cfg.use_fast_intra:
            coh_arr = np.clip(np.asarray(X[:, IDX_FEAT_COHERENCE], dtype=np.float64), 0.0, 4.0)
            warm_p = self.warm_prior.get_prior(
                inferred_band if ip_band is None else str(ip_band),
                use_warm_prior=bool(cfg.use_rsi_warm_prior),
            )
            v7_res = apply_wm_v7_intrashot(
                self.net,
                X,
                fm,
                h1,
                slow_total,
                p_slow_l2,
                thm_contrib,
                coh_arr,
                res_energy,
                cfg,
                warm_p,
                state_gate=state_gate,
                p_slow_t=(None if src_dec is None else src_dec["p_monotone_skip"]),
                surge_scale_mult=(float(cfg.fast_v7_post_refit_surge_scale) if has_slow else 1.0),
                surge_cap=(float(cfg.fast_v7_post_refit_surge_cap) if has_slow else float(cfg.fast_v7_surge_cap)),
                prefix_ref_r=(float(cfg.fast_v7_post_refit_prefix_ref_r) if has_slow else float(cfg.fast_prefix_ref_r)),
            )
            d_calib_raw = np.asarray(v7_res["delta_path_calib"], dtype=np.float64)
            d_surge_raw = np.asarray(v7_res["delta_intra_surge"], dtype=np.float64)
            after_calib = np.clip(slow_total + intra_scale * d_calib_raw, -clip_v, clip_v)
            total_logit = np.clip(
                after_calib + intra_scale * (delta_b2_ttt + wm_res_logit + d_surge_raw),
                -clip_v,
                clip_v,
            )
            intra_wm_ttt = total_logit - slow_total
            intra_calib_arr = after_calib - slow_total
            intra_surp_arr = total_logit - after_calib
            anchor_frozen = np.maximum(
                anchor_frozen_ttt, np.asarray(v7_res["anchor_frozen_trace"], dtype=np.int8)
            ).astype(np.int8)
            fast_trace: dict[str, Any] = {
                "started_neutral": True,
                "reset_at_end": True,
                "use_fast_intra": True,
                "horizon_ms": int(cfg.horizon_ms),
                "stride": int(cfg.stride),
                "wm_ttt_n_params_updated": ttt_tel["wm_ttt_n_params_updated"],
                "wm_ttt_n_steps": ttt_tel["wm_ttt_n_steps"],
                "wm_ttt_delta_l2_norm": ttt_tel["wm_ttt_delta_l2_norm"],
                "wm_ttt_loss_init": ttt_tel["wm_ttt_loss_init"],
                "wm_ttt_loss_final": ttt_tel["wm_ttt_loss_final"],
                "wm_residual_energy_peak": ttt_tel["wm_residual_energy_peak"],
                "wm_channel_residual_peak_23": ttt_tel["wm_channel_residual_peak_23"],
                "wm_group_residual_peak_5": ttt_tel["wm_group_residual_peak_5"],
                "mem_size": int(self.proto_mem.size),
                "efd_n_normal_shots": int(self.efd.n_normal_shots),
                "intra_ttt_n_params_updated": ttt_tel["wm_ttt_n_params_updated"],
                "intra_ttt_n_steps": ttt_tel["wm_ttt_n_steps"],
                "intra_ttt_delta_l2_norm": ttt_tel["wm_ttt_delta_l2_norm"],
                "intra_ttt_loss_init": ttt_tel["wm_ttt_loss_init"],
                "intra_ttt_loss_final": ttt_tel["wm_ttt_loss_final"],
                "anchor_frozen_trace": anchor_frozen,
                "gate_trace": np.asarray(v7_res["gate_trace"], dtype=np.int8),
                "intra_innov_trace": np.asarray(v7_res["intra_innov_trace"], dtype=np.float32),
                "intra_ramp_coh_trace": np.asarray(v7_res["intra_ramp_coh_trace"], dtype=np.float32),
                "intra_vde_rate_trace": np.asarray(v7_res["intra_vde_rate_trace"], dtype=np.float32),
                "delta_b2_ttt": delta_b2_ttt.astype(np.float32),
                "shot_final_quiet_state": None,
            }
        else:
            total_logit = slow_total.copy()
            intra_wm_ttt = np.zeros(n, dtype=np.float64)
            intra_calib_arr = np.zeros(n, dtype=np.float64)
            intra_surp_arr = np.zeros(n, dtype=np.float64)
            fast_trace = {
                "started_neutral": True,
                "reset_at_end": True,
                "use_fast_intra": False,
                "horizon_ms": int(cfg.horizon_ms),
                "stride": int(cfg.stride),
                "wm_ttt_n_params_updated": 0,
                "wm_ttt_n_steps": 0,
                "wm_ttt_delta_l2_norm": 0.0,
                "wm_ttt_loss_init": 0.0,
                "wm_ttt_loss_final": 0.0,
                "wm_residual_energy_peak": 0.0,
                "wm_channel_residual_peak_23": np.zeros(N_WM_CHANNELS, dtype=np.float32),
                "wm_group_residual_peak_5": np.zeros(N_WM_GROUPS, dtype=np.float32),
                "mem_size": int(self.proto_mem.size),
                "efd_n_normal_shots": int(self.efd.n_normal_shots),
                "intra_ttt_n_params_updated": 0,
                "intra_ttt_n_steps": 0,
                "intra_ttt_delta_l2_norm": 0.0,
                "intra_ttt_loss_init": 0.0,
                "intra_ttt_loss_final": 0.0,
                "anchor_frozen_trace": np.zeros(n, dtype=np.int8),
                "gate_trace": np.zeros(n, dtype=np.int8),
                "shot_final_quiet_state": None,
            }

        mem_d_np = np.zeros(n, dtype=np.float64)
        _ = q_rank_cur

        jt_share, comp_shares = _compute_phystt_component_shares(
            source_core, inter_slow, intra_wm_ttt, use_jtext_core=bool(cfg.use_jtext_core)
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

        use_head_act = has_slow
        slow_w16 = np.ones(16, dtype=np.float64)
        if use_head_act:
            slow_w16[:N_PATHWAYS] = (
                self.net.block2.slow_pathway_weights()[:N_PATHWAYS].detach().cpu().numpy().astype(np.float64)
            )

        decomp = {
            "jtext_core": source_core,
            "intra_wm_ttt": intra_wm_ttt,
            "inter_slow": inter_slow,
            "inter_slow_lora": inter_slow_lora,
            "inter_head": inter_head,
            "total_logit": total_logit,
        }

        return PhysTTWMRiskOutput(
            pathway_logits=p_mod,
            fast_ood_logit=wm_res_logit,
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
            inter_lora_delta=inter_slow,
            intra_fast_delta=intra_wm_ttt,
            inter_leaf_delta=inter_slow_lora,
            inter_residual_delta=inter_head,
            proto_delta=np.zeros(n, dtype=np.float64),
            jtext_contribution_share=float(jt_share),
            component_shares=comp_shares,
            horizon_logits=h3_mod,
            monotone_skip_logit=mono_skip,
            cross_pathway_attn=cross_attn_5,
            source_core_logit=source_core,
            intra_baseline_calib=intra_calib_arr,
            intra_ttt_surprise=intra_surp_arr,
            inter_slow_lora_delta=inter_slow_lora,
            inter_head_delta=inter_head,
            theorem_contrib=thm_contrib,
            decaf_causal_attn=decaf_attn_6,
            decomposition_dict=decomp,
            intra_wm_ttt=intra_wm_ttt,
            inter_slow=inter_slow,
            wm_residual_energy=res_energy,
            wm_group_scores=group_scores,
            wm_channel_residual_23=ch_res_23,
            attn_wm_to_paths=attn_wm_paths,
            mem_delta_logit=mem_d_np,
        )

    # ------------------------------------------------------------------
    # Stage C: Dual-Task Inter-Shot Slow Evolution (Cached-H1 + RSI OOF Gate)
    # ------------------------------------------------------------------

    def _precompute_h1_cache(
        self,
        X_np: np.ndarray,
        FM_np: np.ndarray,
        *,
        apply_efd: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.net.training:
            self.net.eval()
        use_efd = bool(apply_efd and self.cfg.use_slow_inter and self.cfg.use_causal_efd and self.efd.n_normal_shots > 0)
        X_in = self.efd.transform(X_np) if use_efd else X_np
        h1_l, ple_l, xas_l, tc_l, ms_l = [], [], [], [], []
        bsz = max(64, int(self.cfg.refit_batch_size))
        alibi = self.net._get_alibi_bias(X_in.shape[1], valid_mask=None)
        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        ms_dim = (2 * len(self.cfg.multiscale_windows_ms) + 2) * N_MS_CTX_SIGNALS
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            for b0 in range(0, len(X_in), bsz):
                b1 = min(len(X_in), b0 + bsz)
                xb = torch.from_numpy(X_in[b0:b1]).to(self.device)
                fmb = torch.from_numpy(FM_np[b0:b1]).to(self.device)
                hs_b, bd_b, tc_b = self.net.encode_stem(
                    xb, fault_masks=fmb, use_slow_head=False, force_ms_ctx=True
                )
                h1_b, _, _ = self.net.block1(hs_b, alibi, active_rank=0, return_pathway_attn=False)
                h1_l.append(h1_b.float().detach())
                ple_l.append(bd_b["ple_centered"][:, -1:, :, :].float().detach())
                xas_l.append(bd_b["x_asinh"][:, -1:, :].float().detach())
                tc_l.append(tc_b[:, -1:, :].float().detach())
                ms_b = bd_b.get("ms_ctx")
                if ms_b is not None:
                    ms_l.append(ms_b[:, -1:, :].float().detach())
                else:
                    ms_l.append(torch.zeros((b1 - b0, 1, ms_dim), dtype=torch.float32, device=self.device))
        return (
            torch.cat(h1_l, dim=0),
            torch.cat(ple_l, dim=0),
            torch.cat(xas_l, dim=0),
            torch.cat(tc_l, dim=0),
            torch.cat(ms_l, dim=0),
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
        ms_last_b: torch.Tensor | None = None,
        wm_exc_last_b: torch.Tensor | None = None,
        h2_last_precomp: torch.Tensor | None = None,
        mem_bank_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        query_shot_ranks: torch.Tensor | int | None = None,
        compute_wm: bool = False,
    ) -> dict[str, torch.Tensor]:
        h2_last = (
            h2_last_precomp
            if h2_last_precomp is not None
            else self.net.block2.forward_last_step(
                h1_b, alibi_last, active_rank=r_b2, use_slow_gate=use_slow_head
            )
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

        basis_sub: dict[str, torch.Tensor] = {
            "ple_centered": ple_last_b,
            "x_asinh": xas_last_b,
            "p_prior_0": p_0,
            "g_prior_0": g_0,
            "p_prior_active": p_s,
            "g_prior_active": g_s,
            "thm_prior_0": thm_0,
            "thm_prior_active": thm_s,
        }
        if ms_last_b is not None:
            basis_sub["ms_ctx"] = ms_last_b
        wm_exc_in = None if wm_exc_last_b is None else wm_exc_last_b.unsqueeze(1)
        out = self.net.head(
            h2_last,
            basis_sub,
            tc_last_b,
            mem_bank_tensors=mem_bank_tensors,
            query_shot_ranks=query_shot_ranks,
            wm_excess_cached=wm_exc_in,
            use_slow_head=use_slow_head,
            use_wm_residual=False,
            pos_res_cap=pos_cap,
            neg_res_cap=neg_cap,
        )
        if compute_wm:
            dx_hat, log_var = self.net.wm_head(h2_last)
            out["dx_hat"] = dx_hat
            out["log_var"] = log_var
        return out

    def _capture_init_slow_anchors(self, slow_state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self._init_slow_anchor_weights is None:
            saved: dict[str, torch.Tensor] = {}
            for name, tensor in slow_state.items():
                if ".lora_A" in name or name.endswith(
                    (
                        "slow_int_ple_proj",
                        "slow_int_w12.weight",
                        "slow_int_w34.weight",
                        "slow_int_pair_u.weight",
                        "slow_int_pair_v.weight",
                        "slow_mono_conj_w1",
                        "slow_mem_attn.q_proj.weight",
                        "slow_mem_attn.k_proj.weight",
                        "slow_mem_attn.v_proj.weight",
                        "slow_east_blk.east_feat_w",
                        "slow_east_blk.ms_proj.weight",
                        "slow_east_blk.in_proj.weight",
                        "slow_east_blk.q_proj.weight",
                        "slow_east_blk.k_proj.weight",
                        "slow_east_blk.v_proj.weight",
                        "slow_east_blk.ff_w12.weight",
                    )
                ):
                    saved[name] = tensor.detach().clone()
            self._init_slow_anchor_weights = saved

        anchor_state: dict[str, torch.Tensor] = {}
        for name, tensor in slow_state.items():
            if name in self._init_slow_anchor_weights:
                anchor_state[name] = self._init_slow_anchor_weights[name].to(
                    device=tensor.device, dtype=tensor.dtype
                )
            else:
                anchor_state[name] = torch.zeros_like(tensor)
        return anchor_state

    def _build_shot_mil_seq_record(
        self,
        X: np.ndarray,
        times: np.ndarray,
        fm: np.ndarray,
        wm_excess_23: np.ndarray,
        z_jtext: np.ndarray,
        *,
        is_disrupt: bool,
        down_time: float | None,
        fls_onset_ms: float,
        scores: np.ndarray | None,
        outcome_kind: str,
        shot_id: int,
        rank: int,
        rec_wm: _WMWindowedShotRecord | None = None,
    ) -> _ShotMILSeqRecord | None:
        cfg = self.cfg
        n = len(X)
        if n == 0:
            return None
        max_len = max(64, int(cfg.shot_mil_max_len))
        wme_clean = (
            wm_excess_23.astype(np.float32, copy=False)
            if (cfg.use_fast_intra and len(wm_excess_23) == n)
            else np.zeros((n, N_WM_CHANNELS), dtype=np.float32)
        )
        zj_clean = z_jtext.astype(np.float32, copy=False) if len(z_jtext) == n else np.zeros(n, dtype=np.float32)

        if is_disrupt:
            if down_time is not None:
                elig = eligible_mask(times, float(down_time), deadline_ms=cfg.deadline_ms)
            else:
                elig = np.ones(n, dtype=bool)
            if not np.any(elig):
                elig[: max(1, n - 6)] = True
            last_el = int(np.flatnonzero(elig)[-1])
            lo = max(0, last_el + 1 - max_len)
            sel_idx = np.arange(lo, last_el + 1, dtype=np.int64)
            t_sl = times[sel_idx]
            if down_time is not None:
                lead_ms = (float(down_time) - t_sl) * 1000.0
                y_step = ((lead_ms >= float(cfg.deadline_ms)) & (lead_ms <= float(fls_onset_ms))).astype(np.float32)
            else:
                y_step = np.zeros(len(sel_idx), dtype=np.float32)
            if float(np.sum(y_step)) < 0.5:
                y_step[-min(len(sel_idx), 6) :] = 1.0
            elig_sl = np.ones(len(sel_idx), dtype=bool)
        else:
            if n <= max_len:
                sel_idx = np.arange(n, dtype=np.int64)
            else:
                # Preserve prefix + highest peak neighborhood + tail covering hardest FP peaks
                pk_src = scores if (scores is not None and len(scores) == n) else zj_clean
                pk_i = int(np.argmax(np.where(np.isfinite(pk_src), pk_src, -30.0)))
                pref_hi = min(n, 180)
                tail_lo = max(pref_hi, n - 200)
                rem_budget = max(32, max_len - pref_hi - (n - tail_lo))
                half_b = rem_budget // 2
                pk_lo = max(pref_hi, pk_i - half_b)
                pk_hi = min(tail_lo, pk_lo + rem_budget)
                if pk_hi - pk_lo < rem_budget and pk_lo > pref_hi:
                    pk_lo = max(pref_hi, pk_hi - rem_budget)
                sel_idx = np.unique(
                    np.concatenate(
                        [
                            np.arange(0, pref_hi, dtype=np.int64),
                            np.arange(pk_lo, pk_hi, dtype=np.int64),
                            np.arange(tail_lo, n, dtype=np.int64),
                        ]
                    )
                )
                if len(sel_idx) > max_len:
                    sel_idx = sel_idx[:max_len]
            y_step = np.zeros(len(sel_idx), dtype=np.float32)
            elig_sl = np.ones(len(sel_idx), dtype=bool)

        is_fp = bool(getattr(rec_wm, "is_fp_crossing", False))
        is_hn = bool(getattr(rec_wm, "is_hard_neg", False))
        is_sp = bool(getattr(rec_wm, "is_short_precursor", False))
        sw = 1.0
        if not is_disrupt:
            sc_max = float(np.max(scores)) if (scores is not None and len(scores) > 0) else -10.0
            is_fp = bool(is_fp or outcome_kind == "FP" or sc_max >= 0.0)
            is_hn = bool((not is_fp) and (is_hn or sc_max >= -0.75))
            if is_fp:
                sw = float(cfg.fp_crossing_weight)
            elif is_hn:
                sw = float(cfg.hard_neg_weight)
        elif is_sp:
            sw = float(cfg.rsi_short_precursor_mult)

        return _ShotMILSeqRecord(
            shot_id=int(shot_id),
            rank=int(rank),
            is_disrupt=bool(is_disrupt),
            X_seq=X[sel_idx].astype(np.float32, copy=True),
            fm_seq=fm[sel_idx].astype(np.float32, copy=True),
            wm_excess_seq=wme_clean[sel_idx].astype(np.float32, copy=True),
            z_jtext_seq=zj_clean[sel_idx].astype(np.float32, copy=True),
            y_step=y_step,
            elig_mask=elig_sl,
            shot_weight_mult=float(sw),
            is_fp_crossing=is_fp,
            is_hard_neg=is_hn,
            is_short_precursor=is_sp,
        )

    def _select_recency_mil_records(self) -> list[_ShotMILSeqRecord]:
        recs = self._shot_mil_records
        cfg = self.cfg
        max_tot = max(16, int(cfg.recency_max_shots))
        if len(recs) <= max_tot:
            return list(recs)
        n_recent = min(len(recs), max(1, int(cfg.recency_recent_shots)))
        recent_part = recs[-n_recent:]
        older_pool = recs[:-n_recent]
        gen_budget = max(0, min(int(cfg.recency_general_shots), max_tot - len(recent_part)))
        if len(older_pool) <= gen_budget:
            return list(older_pool) + list(recent_part)
        # Prioritize FP-crossing & hard-neg & disruptive shots while sampling evenly across earlier eras
        prio = [r for r in older_pool if (r.is_fp_crossing or r.is_hard_neg)]
        other = [r for r in older_pool if not (r.is_fp_crossing or r.is_hard_neg)]
        if len(prio) > gen_budget // 2:
            take_p = _sample_even_indices(len(prio), gen_budget // 2)
            prio_sel = [prio[int(i)] for i in take_p]
        else:
            prio_sel = prio
        rem = max(0, gen_budget - len(prio_sel))
        if rem > 0 and other:
            take_o = _sample_even_indices(len(other), rem)
            other_sel = [other[int(i)] for i in take_o]
        else:
            other_sel = []
        chosen = sorted(prio_sel + other_sel, key=lambda r: r.rank)
        return chosen + list(recent_part)

    def _eval_mil_shot_scores(
        self,
        state_dict: Mapping[str, torch.Tensor],
        recs: Sequence[_ShotMILSeqRecord],
    ) -> np.ndarray:
        mil = self.net.head.slow_shot_mil
        assert mil is not None
        if not recs:
            return np.empty(0, dtype=np.float64)
        self.net.load_slow_state_dict(state_dict)
        self.net.eval()
        cfg = self.cfg
        v0_sc = float(cfg.v0_logit_scale) if cfg.use_jtext_core else 1.0
        clip_v = float(cfg.logit_clip)
        act_dim = (N_FEATURES_V5 + 3 + N_WM_GROUPS) if cfg.use_fast_intra else (N_FEATURES_V5 + 3)
        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        scores = np.empty(len(recs), dtype=np.float64)
        order = sorted(range(len(recs)), key=lambda i: len(recs[i].X_seq))
        bsz_eval = 32
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            for b0 in range(0, len(order), bsz_eval):
                b_idx = order[b0 : b0 + bsz_eval]
                bsz = len(b_idx)
                L_max = max(len(recs[i].X_seq) for i in b_idx)
                x91_np = np.zeros((bsz, L_max, N_SHOT_MIL_IN_DIM), dtype=np.float32)
                zj_np = np.zeros((bsz, L_max), dtype=np.float32)
                el_np = np.zeros((bsz, L_max), dtype=bool)
                for k, ri in enumerate(b_idx):
                    r = recs[ri]
                    li = len(r.X_seq)
                    x91_np[k, :li, :N_FEATURES_V5] = r.X_seq
                    x91_np[k, :li, N_FEATURES_V5 : N_FEATURES_V5 + 3] = r.fm_seq
                    x91_np[k, :li, N_FEATURES_V5 + 3 :] = r.wm_excess_seq
                    zj_np[k, :li] = r.z_jtext_seq
                    el_np[k, :li] = r.elig_mask
                x91_t = torch.from_numpy(x91_np).to(self.device)
                zj_t = torch.from_numpy(zj_np).to(self.device)
                el_t = torch.from_numpy(el_np).to(self.device)
                dm = mil(x91_t, active_dim=act_dim).float()
                zb = (v0_sc * zj_t + dm).clamp(-clip_v, clip_v)
                z_masked = zb.masked_fill(~el_t, -1e4)
                sc_b = 0.65 * z_masked.amax(dim=1) + 0.35 * (torch.logsumexp(z_masked * 2.5, dim=1) / 2.5)
                sc_np = sc_b.detach().cpu().numpy().astype(np.float64)
                for k, ri in enumerate(b_idx):
                    scores[ri] = sc_np[k]
        return scores

    def _fit_slow_shot_mil(
        self,
        train_recs: Sequence[_ShotMILSeqRecord],
        *,
        val_recs: Sequence[_ShotMILSeqRecord] | None = None,
        t_max_epochs: int | None = None,
        stop_epoch: int | None = None,
        seed_offset: int = 0,
    ) -> tuple[dict[str, torch.Tensor], int, float]:
        """100% cold-start ShotMIL training with OOF validation early-stopping (`best_epoch`)."""
        mil = self.net.head.slow_shot_mil
        assert mil is not None
        cfg = self.cfg
        # ALWAYS cold-start from zero! Never carry over cumulative weights or mix across ple_knots!
        torch.manual_seed(int(cfg.seed) + int(seed_offset))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(cfg.seed) + int(seed_offset))
        mil.reset_parameters()

        act_dim = (N_FEATURES_V5 + 3 + N_WM_GROUPS) if cfg.use_fast_intra else (N_FEATURES_V5 + 3)
        with torch.no_grad():
            x_cat_l = [
                np.concatenate([r.X_seq, r.fm_seq, r.wm_excess_seq], axis=-1).astype(np.float32, copy=False)
                for r in train_recs
            ]
            if x_cat_l:
                mil.fit_norm_and_knots(torch.from_numpy(np.concatenate(x_cat_l, axis=0)).to(self.device), active_dim=act_dim)

        mil.drop.p = float(np.clip(cfg.shot_mil_dropout, 0.0, 0.5))
        trainable = self.net.set_slow_trainable(train_lora_b2=False, train_head=True, shot_mil_only=True)
        if not trainable:
            return self.net.extract_slow_state_dict(to_cpu=False), 1, 0.5

        anc_weights = [p for n, p in self.net.named_parameters() if p.requires_grad and "bias" not in n and "_norm." not in n]
        opt = torch.optim.AdamW(
            trainable, lr=float(cfg.shot_mil_lr), weight_decay=float(cfg.shot_mil_weight_decay)
        )
        t_max = max(1, int(cfg.shot_mil_cold_epochs if t_max_epochs is None else t_max_epochs))
        n_ep = t_max if stop_epoch is None else max(1, min(t_max, int(stop_epoch)))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_max, eta_min=1.0e-4)

        pos_recs = [r for r in train_recs if r.is_disrupt]
        neg_recs = [r for r in train_recs if not r.is_disrupt]
        n_p, n_n = len(pos_recs), len(neg_recs)
        spb = max(4, int(cfg.shot_mil_batch_shots))
        n_batches = max(1, math.ceil((n_p + n_n) / float(spb)))
        rng = np.random.default_rng(int(cfg.seed) + int(seed_offset))

        v0_sc = float(cfg.v0_logit_scale) if cfg.use_jtext_core else 1.0
        clip_v = float(cfg.logit_clip)
        w_step = float(cfg.shot_mil_step_bce_weight)
        w_tail = float(cfg.shot_mil_top_tail_weight)
        tail_frac = float(np.clip(cfg.shot_mil_top_tail_frac, 0.10, 0.50))
        l2_anc = float(cfg.shot_mil_l2_anchor)
        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        max_gap = float(cfg.shot_mil_max_gap)
        patience = max(1, int(cfg.shot_mil_patience))

        p_mults = np.array([r.shot_weight_mult for r in pos_recs], dtype=np.float64) if n_p > 0 else np.empty(0)
        n_mults = np.array([r.shot_weight_mult for r in neg_recs], dtype=np.float64) if n_n > 0 else np.empty(0)
        p_mults = p_mults / max(float(np.mean(p_mults)), 1e-6) if n_p > 0 else p_mults
        n_mults = n_mults / max(float(np.mean(n_mults)), 1e-6) if n_n > 0 else n_mults

        val_y = np.array([1 if r.is_disrupt else 0 for r in val_recs], dtype=np.int32) if val_recs else np.empty(0, dtype=np.int32)
        has_val = bool(val_recs and len(val_y) >= 4 and len(np.unique(val_y)) >= 2)
        tr_sub = list(train_recs)
        if len(tr_sub) > 160:
            tr_sub = [tr_sub[int(i)] for i in _sample_even_indices(len(tr_sub), 160)]
        tr_y_sub = np.array([1 if r.is_disrupt else 0 for r in tr_sub], dtype=np.int32)
        has_tr_sub = len(tr_y_sub) >= 4 and len(np.unique(tr_y_sub)) >= 2

        best_state: dict[str, torch.Tensor] | None = None
        best_util = -1e9
        best_epoch = n_ep
        stale_checks = 0

        for ep_i in range(1, n_ep + 1):
            self.net.eval()
            mil.train()
            p_perm = rng.permutation(n_p) if n_p > 0 else np.empty(0, dtype=np.int64)
            n_perm = rng.permutation(n_n) if n_n > 0 else np.empty(0, dtype=np.int64)
            for b_i in range(n_batches):
                if n_p > 0:
                    p_lo, p_hi = (b_i * n_p) // n_batches, ((b_i + 1) * n_p) // n_batches
                    p_sel = p_perm[p_lo:p_hi]
                    if len(p_sel) < min(4, n_p):
                        p_sel = rng.choice(n_p, size=min(4, n_p), replace=False)
                else:
                    p_sel = np.empty(0, dtype=np.int64)
                if n_n > 0:
                    n_lo, n_hi = (b_i * n_n) // n_batches, ((b_i + 1) * n_n) // n_batches
                    n_sel = n_perm[n_lo:n_hi]
                    if len(n_sel) < min(6, n_n):
                        n_sel = rng.choice(n_n, size=min(6, n_n), replace=False)
                else:
                    n_sel = np.empty(0, dtype=np.int64)

                batch_recs: list[_ShotMILSeqRecord] = []
                w_list: list[float] = []
                for pi in p_sel:
                    batch_recs.append(pos_recs[int(pi)])
                    w_list.append(float(p_mults[int(pi)]))
                for ni in n_sel:
                    batch_recs.append(neg_recs[int(ni)])
                    w_list.append(float(n_mults[int(ni)]))
                if not batch_recs:
                    continue

                bsz = len(batch_recs)
                L_max = max(len(r.X_seq) for r in batch_recs)
                x91_np = np.zeros((bsz, L_max, N_SHOT_MIL_IN_DIM), dtype=np.float32)
                zj_np = np.zeros((bsz, L_max), dtype=np.float32)
                ys_np = np.zeros((bsz, L_max), dtype=np.float32)
                el_np = np.zeros((bsz, L_max), dtype=bool)
                yshot_np = np.zeros(bsz, dtype=np.float32)

                for i, r in enumerate(batch_recs):
                    li = len(r.X_seq)
                    x91_np[i, :li, :N_FEATURES_V5] = r.X_seq
                    x91_np[i, :li, N_FEATURES_V5 : N_FEATURES_V5 + 3] = r.fm_seq
                    x91_np[i, :li, N_FEATURES_V5 + 3 :] = r.wm_excess_seq
                    zj_np[i, :li] = r.z_jtext_seq
                    ys_np[i, :li] = r.y_step
                    el_np[i, :li] = r.elig_mask
                    yshot_np[i] = 1.0 if r.is_disrupt else 0.0

                x91_t = torch.from_numpy(x91_np).to(self.device)
                zj_t = torch.from_numpy(zj_np).to(self.device)
                ys_t = torch.from_numpy(ys_np).to(self.device)
                el_t = torch.from_numpy(el_np).to(self.device)
                yshot_t = torch.from_numpy(yshot_np).to(self.device)
                wshot_t = torch.tensor(w_list, dtype=torch.float32, device=self.device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    dm = mil(x91_t, active_dim=act_dim).float()
                    zb = (v0_sc * zj_t + dm).clamp(-clip_v, clip_v)
                    z_masked = zb.masked_fill(~el_t, -1e4)
                    shot_sc = 0.65 * z_masked.amax(dim=1) + 0.35 * (torch.logsumexp(z_masked * 2.5, dim=1) / 2.5)

                    bce_shot = F.binary_cross_entropy_with_logits(shot_sc, yshot_t, reduction="none")
                    loss = (bce_shot * wshot_t).sum() / wshot_t.sum().clamp_min(1e-6)

                    if w_step > 0.0 and bool(el_t.any().item()):
                        pos_sm = el_t & (ys_t >= 0.5)
                        neg_sm = el_t & (ys_t < 0.5)
                        step_bce = F.binary_cross_entropy_with_logits(zb, ys_t, reduction="none")
                        w_grid = wshot_t[:, None].expand_as(step_bce)
                        l_s_pos = (
                            (step_bce[pos_sm] * w_grid[pos_sm]).sum() / w_grid[pos_sm].sum().clamp_min(1e-6)
                            if bool(pos_sm.any().item())
                            else zb.sum() * 0.0
                        )
                        l_s_neg = (
                            (step_bce[neg_sm] * w_grid[neg_sm]).sum() / w_grid[neg_sm].sum().clamp_min(1e-6)
                            if bool(neg_sm.any().item())
                            else zb.sum() * 0.0
                        )
                        loss = loss + w_step * (0.5 * l_s_pos + 0.5 * l_s_neg)

                    pos_m = yshot_t >= 0.5
                    neg_m = yshot_t < 0.5
                    if w_tail > 0.0 and int(pos_m.sum().item()) >= 1 and int(neg_m.sum().item()) >= 2:
                        sp = shot_sc[pos_m]
                        sn = shot_sc[neg_m]
                        wp = wshot_t[pos_m]
                        wn = wshot_t[neg_m]
                        kt = max(1, min(len(sn), math.ceil(tail_frac * len(sn))))
                        sn_t, top_idx = torch.topk(sn, k=kt, largest=True)
                        wn_t = wn[top_idx]
                        w_pair = wp[:, None] * wn_t[None, :]
                        loss_rank = (F.softplus((2.5 - (sp[:, None] - sn_t[None, :])) / 1.5) * w_pair).sum() / w_pair.sum().clamp_min(1e-6)
                        loss = loss + w_tail * loss_rank

                    if l2_anc > 0.0 and anc_weights:
                        loss = loss + l2_anc * sum(p.pow(2).sum() for p in anc_weights)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, float(cfg.refit_grad_clip))
                opt.step()
            sched.step()

            if has_val and (ep_i >= 3 or ep_i == n_ep) and (ep_i % 2 == 0 or ep_i == n_ep):
                assert val_recs is not None
                cur_st = self.net.extract_slow_state_dict(to_cpu=False)
                vp = self._eval_mil_shot_scores(cur_st, val_recs)
                v_auc = float(roc_auc_score(val_y >= 1, vp))
                v_p10 = _compute_pauc_norm(val_y >= 1, vp, 0.10)
                gap_pen = 0.0
                if has_tr_sub:
                    tp = self._eval_mil_shot_scores(cur_st, tr_sub)
                    t_auc = float(roc_auc_score(tr_y_sub >= 1, tp))
                    gap_pen = 0.5 * max(0.0, (t_auc - v_auc) - max_gap)
                util = 0.65 * v_auc + 0.35 * v_p10 - gap_pen
                if util > best_util + 5e-4:
                    best_util = util
                    best_state = {k: v.detach().clone() for k, v in cur_st.items()}
                    best_epoch = ep_i
                    stale_checks = 0
                else:
                    stale_checks += 1
                    if stale_checks >= patience and ep_i >= 4:
                        break

        self.net.eval()
        self.net.freeze_jtext_backbone()
        if best_state is not None:
            self.net.load_slow_state_dict(best_state)
            return best_state, best_epoch, float(best_util)
        return self.net.extract_slow_state_dict(to_cpu=False), n_ep, float(best_util)

    def _encode_ip_band_for_triview(self, X: np.ndarray, ip_band: str) -> str | np.ndarray:
        """Resolve Ip-band input for `_build_triview_features` consistently across train, OOF, and live."""
        return str(ip_band)

    def _build_triview_slow_record(
        self,
        X: np.ndarray,
        times: np.ndarray,
        fm: np.ndarray,
        p_mod: np.ndarray,
        thm_contrib: np.ndarray,
        z_jtext: np.ndarray,
        ip_band: str,
        group_scores: np.ndarray | None,
        *,
        tc_precomp: np.ndarray | None = None,
        is_disrupt: bool,
        down_time: float | None,
        outcome_kind: str,
        scores: np.ndarray | None,
        shot_id: int,
        rank: int,
    ) -> _TriViewSlowRecord | None:
        cfg = self.cfg
        n = len(X)
        if n == 0:
            return None
        feat_full = _build_triview_features(
            X,
            fm,
            p_mod,
            thm_contrib,
            z_jtext,
            ip_band,
            tc_precomp=tc_precomp,
            group_scores=(group_scores if cfg.use_fast_intra else None),
            include_wm_groups=bool(cfg.use_fast_intra),
        )
        zj_full = np.asarray(z_jtext, dtype=np.float32)
        if is_disrupt and down_time is not None:
            mask = times <= float(down_time) - float(cfg.deadline_ms) * 1e-3
            idx = np.flatnonzero(mask)
            if len(idx) == 0:
                idx = np.arange(max(1, n - 6), dtype=np.int64)
            lead_ms = (float(down_time) - times[idx]) * 1000.0
            ign = float(cfg.triview_ignore_lead_ms)
            pw = float(cfg.triview_step_pos_weight)
            y_step = (lead_ms <= ign).astype(np.float32)
            st_w = np.where(lead_ms <= ign, pw, 0.0).astype(np.float32)
            if float(y_step.sum()) < 0.5:
                y_step[-1] = 1.0
                st_w[-1] = pw
        elif is_disrupt:
            idx = np.arange(n, dtype=np.int64)
            y_step = np.zeros(n, dtype=np.float32)
            st_w = np.zeros(n, dtype=np.float32)
            k_tail = min(n, 6)
            y_step[-k_tail:] = 1.0
            st_w[-k_tail:] = float(cfg.triview_step_pos_weight)
        else:
            idx = np.arange(n, dtype=np.int64)
            y_step = np.zeros(n, dtype=np.float32)
            st_w = np.ones(n, dtype=np.float32)

        is_fp = False
        if not is_disrupt:
            sc_max = float(np.max(scores)) if (scores is not None and len(scores) > 0) else -10.0
            is_fp = bool(outcome_kind == "FP" or (outcome_kind not in ("TN",) and sc_max >= 0.0))

        return _TriViewSlowRecord(
            shot_id=int(shot_id),
            rank=int(rank),
            is_disrupt=bool(is_disrupt),
            feat=feat_full[idx].astype(np.float32, copy=True),
            y_step=y_step,
            st_w=st_w,
            z0=zj_full[idx].astype(np.float32, copy=True),
            is_fp=is_fp,
        )

    def _make_triview_net(
        self,
        vname: str,
        d_in: int,
        med: np.ndarray,
        iqr: np.ndarray,
        knots: np.ndarray,
    ) -> nn.Module:
        cfg = self.cfg
        if vname == "causal_tf":
            return CausalTransformerV2(
                d_in, med, iqr, knots, d_model=int(cfg.triview_d_model_causal), n_heads=4, dropout=0.25
            ).to(self.device)
        if vname == "ft_group":
            return FTGroupTransformerV2(
                d_in, med, iqr, knots, d_tok=int(cfg.triview_d_tok_ft), n_heads=4, dropout=0.25
            ).to(self.device)
        return RealMLPPLEV2(
            d_in, med, iqr, knots, k=int(cfg.triview_realmlp_k), d_hid=int(cfg.triview_realmlp_d_hid), dropout=0.28
        ).to(self.device)

    def _eval_triview_bundle_shots(
        self,
        v_nets: Sequence[tuple[str, float, nn.Module]],
        s_list: Sequence[_TriViewSlowRecord],
        wp: float,
    ) -> np.ndarray:
        if not s_list:
            return np.empty(0, dtype=np.float64)
        for _, _, nn_m in v_nets:
            nn_m.eval()
        d_in = int(s_list[0].feat.shape[1])
        out = np.zeros(len(s_list), dtype=np.float64)
        order = sorted(range(len(s_list)), key=lambda idx: len(s_list[idx].feat))
        bsz = 12
        dev = self.device
        with torch.no_grad():
            for i0 in range(0, len(order), bsz):
                idxs = order[i0 : i0 + bsz]
                maxT = max(len(s_list[j].feat) for j in idxs)
                B = len(idxs)
                xb = torch.zeros((B, maxT, d_in), dtype=torch.float32, device=dev)
                zjb = torch.zeros((B, maxT), dtype=torch.float32, device=dev)
                mb = torch.zeros((B, maxT), dtype=torch.bool, device=dev)
                for bi, j in enumerate(idxs):
                    s = s_list[j]
                    L = len(s.feat)
                    xb[bi, :L] = torch.from_numpy(s.feat)
                    zjb[bi, :L] = torch.from_numpy(s.z0)
                    mb[bi, :L] = True
                dm_sum = torch.zeros((B, maxT), dtype=torch.float32, device=dev)
                for vname, vw, nn_m in v_nets:
                    vo = nn_m.forward_seq(xb)
                    if vname == "realmlp":
                        vo = vo.mean(dim=-1)
                    dm_sum = dm_sum + float(vw) * vo.float()
                lg = (float(wp) * zjb + dm_sum).masked_fill(~mb, -1e4)
                pks = lg.max(dim=1).values.detach().cpu().numpy()
                for bi, j in enumerate(idxs):
                    out[j] = float(pks[bi])
        return out

    def _fit_triview_single_view(
        self,
        vname: str,
        tr_pairs: Sequence[tuple[_TriViewSlowRecord, float]],
        va_list: Sequence[_TriViewSlowRecord],
        med: np.ndarray,
        iqr: np.ndarray,
        knots: np.ndarray,
        pos_w: float,
        wp: float,
        n_ep: int,
        seed: int,
    ) -> nn.Module:
        cfg = self.cfg
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        rng = np.random.default_rng(seed)

        d_in = int(tr_pairs[0][0].feat.shape[1])
        model = self._make_triview_net(vname, d_in, med, iqr, knots)
        is_k = vname == "realmlp"
        lr = 3.0e-3 if is_k else 2.5e-3
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep))

        dev = self.device
        amp_enabled = dev.type == "cuda"
        use_bf16 = amp_enabled and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and not use_bf16))

        max_len = max(32, int(cfg.triview_max_len))
        tok_budget = 9500 if vname == "ft_group" else 14000
        max_bsz = 16 if vname == "ft_group" else 24
        w_st_loss = float(cfg.triview_step_bce_weight)
        w_fp_loss = float(cfg.triview_fp_supp_weight)

        ps = sorted(tr_pairs, key=lambda p: len(p[0].feat))
        bu = -1.0
        bst: dict[str, torch.Tensor] | None = None
        vy = np.array([1 if s.is_disrupt else 0 for s in va_list], dtype=np.int64)
        has_val = len(vy) >= 4 and len(np.unique(vy)) >= 2

        for ep in range(n_ep):
            model.train()
            batches: list[list[tuple[_TriViewSlowRecord, float]]] = []
            cur_b: list[tuple[_TriViewSlowRecord, float]] = []
            cur_max = 0
            for p in ps:
                L = min(len(p[0].feat), max_len)
                nxt = max(cur_max, L)
                if cur_b and (len(cur_b) >= max_bsz or (len(cur_b) + 1) * nxt > tok_budget):
                    batches.append(cur_b)
                    cur_b, cur_max = [p], L
                else:
                    cur_b.append(p)
                    cur_max = nxt
            if cur_b:
                batches.append(cur_b)
            perm_b = rng.permutation(len(batches))

            for bi_idx in perm_b:
                b = batches[int(bi_idx)]
                maxT = max(min(len(p[0].feat), max_len) for p in b)
                B = len(b)
                xb = torch.zeros((B, maxT, d_in), dtype=torch.float32, device=dev)
                zjb = torch.zeros((B, maxT), dtype=torch.float32, device=dev)
                yb = torch.zeros((B, maxT), dtype=torch.float32, device=dev)
                swb = torch.zeros((B, maxT), dtype=torch.float32, device=dev)
                mb = torch.zeros((B, maxT), dtype=torch.bool, device=dev)
                yd = torch.zeros(B, dtype=torch.float32, device=dev)
                rw = torch.zeros(B, dtype=torch.float32, device=dev)
                for bi, (s, wr) in enumerate(b):
                    Lf = len(s.feat)
                    if Lf <= maxT:
                        sl = slice(0, Lf)
                    elif s.is_disrupt:
                        sl = slice(Lf - maxT, Lf)
                    else:
                        st0 = int(rng.integers(0, Lf - maxT + 1))
                        sl = slice(st0, st0 + maxT)
                    f_s = s.feat[sl]
                    L = len(f_s)
                    xb[bi, :L] = torch.from_numpy(f_s)
                    zjb[bi, :L] = torch.from_numpy(s.z0[sl])
                    yb[bi, :L] = torch.from_numpy(s.y_step[sl])
                    swb[bi, :L] = torch.from_numpy(s.st_w[sl])
                    mb[bi, :L] = True
                    yd[bi] = 1.0 if s.is_disrupt else 0.0
                    rw[bi] = float(wr)

                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                    dm = model.forward_seq(xb)
                    if is_k:
                        lg = (float(wp) * zjb.unsqueeze(-1) + dm).float()
                        lg_m = lg.masked_fill(~mb.unsqueeze(-1), -1e4)
                        shot_sc = 0.65 * lg_m.max(dim=1).values + 0.35 * (torch.logsumexp(lg_m * 2.5, dim=1) / 2.5)
                        yd_k = yd.unsqueeze(-1).expand_as(shot_sc)
                        w_s = (rw * torch.where(yd > 0.5, float(pos_w), 1.0)).unsqueeze(-1).expand_as(shot_sc)
                        loss_mil = (F.binary_cross_entropy_with_logits(shot_sc, yd_k, reduction="none") * w_s).sum() / w_s.sum().clamp_min(1e-6)
                        yb_k = yb.unsqueeze(-1).expand_as(lg)
                        w_st = (rw[:, None] * swb * mb.float()).unsqueeze(-1).expand_as(lg)
                        loss_st = (F.binary_cross_entropy_with_logits(lg, yb_k, reduction="none") * w_st).sum() / w_st.sum().clamp_min(1e-6)
                        neg_m = yd < 0.5
                        if bool(neg_m.any().item()):
                            tk = lg_m[neg_m].topk(min(16, lg_m.shape[1]), dim=1).values
                            wn = rw[neg_m].view(-1, 1, 1).expand_as(tk)
                            loss_fp = (F.binary_cross_entropy_with_logits(tk, torch.zeros_like(tk), reduction="none") * wn).sum() / wn.sum().clamp_min(1e-6)
                        else:
                            loss_fp = lg.sum() * 0.0
                    else:
                        lg = (float(wp) * zjb + dm).float()
                        lg_m = lg.masked_fill(~mb, -1e4)
                        shot_sc = 0.65 * lg_m.max(dim=1).values + 0.35 * (torch.logsumexp(lg_m * 2.5, dim=1) / 2.5)
                        w_s = rw * torch.where(yd > 0.5, float(pos_w), 1.0)
                        loss_mil = (F.binary_cross_entropy_with_logits(shot_sc, yd, reduction="none") * w_s).sum() / w_s.sum().clamp_min(1e-6)
                        w_st = rw[:, None] * swb * mb.float()
                        loss_st = (F.binary_cross_entropy_with_logits(lg, yb, reduction="none") * w_st).sum() / w_st.sum().clamp_min(1e-6)
                        neg_m = yd < 0.5
                        if bool(neg_m.any().item()):
                            tk = lg_m[neg_m].topk(min(16, lg_m.shape[1]), dim=1).values
                            wn = rw[neg_m].view(-1, 1).expand_as(tk)
                            loss_fp = (F.binary_cross_entropy_with_logits(tk, torch.zeros_like(tk), reduction="none") * wn).sum() / wn.sum().clamp_min(1e-6)
                        else:
                            loss_fp = lg.sum() * 0.0
                    loss = loss_mil + w_st_loss * loss_st + w_fp_loss * loss_fp

                opt.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
            sched.step()

            do_val = has_val and ((n_ep <= 6 and ep >= 1) or (ep >= 5 and (ep % 3 == 2 or ep == n_ep - 1)))
            if do_val:
                vs = self._eval_triview_bundle_shots([(vname, 1.0, model)], va_list, wp)
                u = 0.50 * float(roc_auc_score(vy >= 1, vs)) + 0.50 * _compute_pauc_norm(vy >= 1, vs, 0.10)
                if u > bu:
                    bu = u
                    bst = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}

        if bst is not None:
            model.load_state_dict(bst)
        model.eval()
        return model

    def _fit_v1_slow_mil_on_h1(
        self,
        h1_tr: torch.Tensor,
        ple_tr: torch.Tensor,
        xas_tr: torch.Tensor,
        tc_tr: torch.Tensor,
        y3_tr: torch.Tensor,
        w3_tr: torch.Tensor,
        shot_groups: Sequence[tuple[np.ndarray, bool, float]],
        src_indices: np.ndarray,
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
        with torch.no_grad():
            self.net.head.slow_out_scale.fill_(1.0)
        self.net.head.set_slow_dropout(float(sched["dropout"]))

        trainable = self.net.set_slow_trainable(
            train_lora_b2=(r_b2 > 0), train_head=train_head, exclude_shot_mil=True
        )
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
            if "bias" in name or "_b_" in name or "_norm." in name or name.endswith(("_b", "slow_out_scale")):
                continue
            if name in name_to_param and name_to_param[name].requires_grad:
                pair = (name_to_param[name], t_anc.to(device=self.device, dtype=name_to_param[name].dtype))
                if name in lora_names:
                    lora_anchor_pairs.append(pair)
                else:
                    head_anchor_pairs.append(pair)

        wd = float(sched["weight_decay"])
        lam_anc = float(sched["l2_anchor"])
        lora_anc_mult = float(cfg.refit_lora_anchor_mult)
        lora_lr_mult = float(cfg.refit_lora_lr_mult)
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
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1.5e-4)

        pos_shots = [(idx, sw) for idx, is_d, sw in shot_groups if is_d and len(idx) > 0]
        neg_shots = [(idx, sw) for idx, is_d, sw in shot_groups if (not is_d) and len(idx) > 0]
        n_pos_s, n_neg_s = len(pos_shots), len(neg_shots)
        spb = max(8, int(cfg.refit_shots_per_batch))
        n_batches = max(1, math.ceil((n_pos_s + n_neg_s) / float(spb)))

        rng = np.random.default_rng(int(cfg.seed) + int(seed_offset))
        torch.manual_seed(int(cfg.seed) + int(seed_offset))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(cfg.seed) + int(seed_offset))
        amp_enabled = self.device.type == "cuda"
        use_bf16 = amp_enabled and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and not use_bf16))

        alibi_last = self.net._get_alibi_bias(h1_tr.shape[1], valid_mask=None)[:, :, -1:, :]
        hw = self.net.head.horizon_weights.to(device=self.device, dtype=torch.float32)

        refit_temp = max(1.0, float(cfg.rsi_refit_temp))
        w_mil_rank = float(cfg.rsi_mil_rank_weight)
        w_mil_bce = float(cfg.rsi_mil_bce_weight)
        mil_margin = float(cfg.rsi_mil_margin)
        mil_temp = max(0.5, float(cfg.rsi_mil_temp))
        beta_pos = float(cfg.rsi_mil_beta_pos)
        beta_neg = float(cfg.rsi_mil_beta_neg)
        hn_frac = float(np.clip(cfg.rsi_mil_hard_neg_frac, 0.10, 0.80))
        clip_v = float(cfg.logit_clip)

        self.net.train()
        self.net.tokenizer.eval()
        self.net.stem.eval()
        self.net.block1.eval()
        self.net.intra_engine.eval()
        self.net.wm_head.eval()

        for _ in range(epochs):
            pos_perm = rng.permutation(n_pos_s) if n_pos_s > 0 else np.empty(0, dtype=np.int64)
            neg_perm = rng.permutation(n_neg_s) if n_neg_s > 0 else np.empty(0, dtype=np.int64)
            src_perm = rng.permutation(len(src_indices)) if len(src_indices) > 0 else np.empty(0, dtype=np.int64)

            for b_i in range(n_batches):
                if n_pos_s > 0:
                    p_lo, p_hi = (b_i * n_pos_s) // n_batches, ((b_i + 1) * n_pos_s) // n_batches
                    p_sel = pos_perm[p_lo:p_hi]
                    if len(p_sel) < min(6, n_pos_s):
                        p_sel = rng.choice(n_pos_s, size=min(6, n_pos_s), replace=False)
                else:
                    p_sel = np.empty(0, dtype=np.int64)

                if n_neg_s > 0:
                    n_lo, n_hi = (b_i * n_neg_s) // n_batches, ((b_i + 1) * n_neg_s) // n_batches
                    n_sel = neg_perm[n_lo:n_hi]
                    if len(n_sel) < min(10, n_neg_s):
                        n_sel = rng.choice(n_neg_s, size=min(10, n_neg_s), replace=False)
                else:
                    n_sel = np.empty(0, dtype=np.int64)

                idx_parts: list[np.ndarray] = []
                seg_parts: list[np.ndarray] = []
                shot_w_l: list[float] = []
                seg_cur = 0

                for pi in p_sel:
                    w_arr, sw = pos_shots[int(pi)]
                    idx_parts.append(w_arr)
                    seg_parts.append(np.full(len(w_arr), seg_cur, dtype=np.int64))
                    shot_w_l.append(float(sw))
                    seg_cur += 1

                for ni in n_sel:
                    w_arr, sw = neg_shots[int(ni)]
                    idx_parts.append(w_arr)
                    seg_parts.append(np.full(len(w_arr), seg_cur, dtype=np.int64))
                    shot_w_l.append(float(sw))
                    seg_cur += 1

                if len(src_indices) > 0:
                    s_lo, s_hi = (b_i * len(src_indices)) // n_batches, ((b_i + 1) * len(src_indices)) // n_batches
                    if s_hi > s_lo:
                        s_arr = src_indices[src_perm[s_lo:s_hi]]
                        idx_parts.append(s_arr)
                        seg_parts.append(np.full(len(s_arr), -1, dtype=np.int64))

                if not idx_parts:
                    continue

                b_idx = torch.from_numpy(np.concatenate(idx_parts, axis=0)).to(self.device)
                b_seg = torch.from_numpy(np.concatenate(seg_parts, axis=0)).to(self.device)
                n_pos_b, n_neg_b = len(p_sel), len(n_sel)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                    out = self._decode_from_h1_last_step(
                        h1_tr[b_idx],
                        ple_tr[b_idx],
                        xas_tr[b_idx],
                        tc_tr[b_idx],
                        alibi_last=alibi_last,
                        r_b2=r_b2,
                        use_slow_head=train_head,
                        pos_cap=pos_cap,
                        neg_cap=neg_cap,
                    )
                    logits_last = out["logits_3h"][:, -1, :].float().clamp(-clip_v, clip_v)
                    y3_b = y3_tr[b_idx].float()
                    w3_b = w3_tr[b_idx].float()
                    bce_3h = F.binary_cross_entropy_with_logits(logits_last / refit_temp, y3_b, reduction="none")
                    loss = (bce_3h * w3_b * hw[None, :]).sum() / (w3_b * hw[None, :]).sum().clamp_min(1e-6)

                    if n_pos_b >= 2 and n_neg_b >= 2 and (w_mil_rank > 0.0 or w_mil_bce > 0.0):
                        z_win = out["total_logit"][:, -1].float().clamp(-clip_v, clip_v)
                        pos_win_m = (b_seg >= 0) & (b_seg < n_pos_b) & (y3_b[:, 0] >= 0.5)
                        neg_win_m = b_seg >= n_pos_b

                        if bool(pos_win_m.any().item()) and bool(neg_win_m.any().item()):
                            s_pos_all, c_pos = _segment_log_mean_exp(z_win[pos_win_m], b_seg[pos_win_m], n_pos_b, beta=beta_pos)
                            s_neg_all, c_neg = _segment_log_mean_exp(z_win[neg_win_m], b_seg[neg_win_m] - n_pos_b, n_neg_b, beta=beta_neg)
                            vp, vn = c_pos > 0.0, c_neg > 0.0
                            if int(vp.sum().item()) >= 2 and int(vn.sum().item()) >= 2:
                                sw_t = torch.tensor(shot_w_l, device=self.device, dtype=torch.float32)
                                s_pos = s_pos_all[vp]
                                w_pos = sw_t[:n_pos_b][vp]
                                w_pos = w_pos / w_pos.mean().clamp_min(1e-6)
                                s_neg = s_neg_all[vn]
                                w_neg = sw_t[n_pos_b : n_pos_b + n_neg_b][vn]
                                w_neg = w_neg / w_neg.mean().clamp_min(1e-6)

                                if w_mil_rank > 0.0:
                                    diff_all = s_pos[:, None] - s_neg[None, :]
                                    w_pair_all = w_pos[:, None] * w_neg[None, :]
                                    loss_rank_all = (F.softplus((mil_margin - diff_all) / mil_temp) * w_pair_all).sum() / w_pair_all.sum().clamp_min(1e-6)
                                    k_hard = max(2, min(len(s_neg), math.ceil(len(s_neg) * hn_frac)))
                                    hard_idx = torch.topk(s_neg, k=k_hard, largest=True).indices
                                    s_neg_h, w_neg_h = s_neg[hard_idx], w_neg[hard_idx]
                                    diff_h = s_pos[:, None] - s_neg_h[None, :]
                                    w_pair_h = w_pos[:, None] * w_neg_h[None, :]
                                    loss_rank_hard = (F.softplus((mil_margin - diff_h) / mil_temp) * w_pair_h).sum() / w_pair_h.sum().clamp_min(1e-6)
                                    loss = loss + w_mil_rank * (0.65 * loss_rank_hard + 0.35 * loss_rank_all)

                                if w_mil_bce > 0.0:
                                    bce_p = (F.binary_cross_entropy_with_logits(s_pos / mil_temp, torch.ones_like(s_pos), reduction="none") * w_pos).sum() / w_pos.sum().clamp_min(1e-6)
                                    bce_n = (F.binary_cross_entropy_with_logits(s_neg / mil_temp, torch.zeros_like(s_neg), reduction="none") * w_neg).sum() / w_neg.sum().clamp_min(1e-6)
                                    loss = loss + w_mil_bce * (0.5 * bce_p + 0.5 * bce_n)

                    if lam_anc > 0.0:
                        if head_anchor_pairs:
                            loss = loss + lam_anc * sum((p - p0).pow(2).sum() for p, p0 in head_anchor_pairs)
                        if lora_anchor_pairs:
                            loss = loss + (lam_anc * lora_anc_mult) * sum((p - p0).pow(2).sum() for p, p0 in lora_anchor_pairs)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, float(cfg.refit_grad_clip))
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, float(cfg.refit_grad_clip))
                    optimizer.step()
                if train_head:
                    with torch.no_grad():
                        self.net.head.slow_mono_conj_w2.clamp_min_(0.0)
            scheduler.step()

        self.net.eval()
        self.net.freeze_jtext_backbone()
        return self.net.extract_slow_state_dict(to_cpu=False)

    def _consolidated_v1_refit(
        self,
        current_rank: int,
        *,
        fold_map: Mapping[int, int],
        n_folds: int,
    ) -> dict[str, Any]:
        """Zero-rejection `V1_clean` Cached-H1 Block-2 LoRA + Cross-Pathway Theorem refit."""
        cfg = self.cfg
        tgt_weighted = self.memory.get_unique_target_records_with_weights(current_rank)
        if not tgt_weighted:
            return {"v1_fitted": False}

        sched = _v1_rsi_schedule(self.memory.n_target_total, cfg)
        r_b2_new = int(sched["r_b2"]) if cfg.use_slow_lora else 0
        train_head = bool(cfg.use_slow_head)
        if r_b2_new == 0 and (not train_head):
            return {"v1_fitted": False}

        max_wins = int(sched["max_windows"])
        X_t_l, FM_t_l, Y3_t_l, W3_t_l, yb_t_l = [], [], [], [], []
        shot_spans: list[tuple[int, int, int, _V7WindowedShotRecord, float]] = []
        off = 0
        for rec, sw in tgt_weighted:
            m = len(rec.y_bin)
            fk = fold_map.get(rec.shot_id, self._get_or_assign_persistent_fold(rec.shot_id, rec.is_disrupt, n_folds))
            X_t_l.append(rec.X_wins)
            FM_t_l.append(rec.FM_wins)
            Y3_t_l.append(rec.y_3h)
            W3_t_l.append(rec.w_3h * float(sw))
            yb_t_l.append(rec.y_bin)
            shot_spans.append((off, off + m, int(fk), rec, float(sw)))
            off += m

        X_tgt = np.concatenate(X_t_l, axis=0)
        FM_tgt = np.concatenate(FM_t_l, axis=0)
        Y3_tgt = np.concatenate(Y3_t_l, axis=0)
        W3_tgt = np.concatenate(W3_t_l, axis=0)
        yb_tgt = np.concatenate(yb_t_l, axis=0)

        if len(X_tgt) > max_wins:
            ratio = float(max_wins) / float(len(X_tgt))
            X_t_l, FM_t_l, Y3_t_l, W3_t_l, yb_t_l = [], [], [], [], []
            new_spans: list[tuple[int, int, int, _V7WindowedShotRecord, float]] = []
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

        h1_tgt, ple_tgt, xas_tgt, tc_tgt_t, _ = self._precompute_h1_cache(X_tgt, FM_tgt, apply_efd=False)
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
                h1_s, ple_s, xas_s, tc_s, _ = self._precompute_h1_cache(X_src, FM_src, apply_efd=False)
                y3_s_t = torch.from_numpy(Y3_src).to(self.device)
                self._cached_src_h1 = (h1_s, {"ple": ple_s, "xas": xas_s, "tc": tc_s}, y3_s_t, Y3_src, W3_src)
            h1_src, src_d, y3_src_t, Y3_src, W3_src = self._cached_src_h1
            ple_src, xas_src, tc_src_t = src_d["ple"], src_d["xas"], src_d["tc"]
        else:
            h1_src = ple_src = xas_src = tc_src_t = y3_src_t = Y3_src = W3_src = None

        cx_parts: list[np.ndarray] = []
        cfm_parts: list[np.ndarray] = []
        cand_spans: list[tuple[int, int, int, str, str, int]] = []
        ch1_all = cple_all = cxas_all = ctc_all = None
        if cfg.use_two_pass_hard_neg:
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
                ch1_all, cple_all, cxas_all, ctc_all, _ = self._precompute_h1_cache(
                    np.concatenate(cx_parts, axis=0),
                    np.concatenate(cfm_parts, axis=0),
                    apply_efd=False,
                )

        cur_slow_state = (
            {k: v.to(self.device) for k, v in self._v1_oof_states[0].items()}
            if self._v1_oof_states
            else self.net.extract_slow_state_dict(to_cpu=False)
        )
        anchor_state = self._capture_init_slow_anchors(cur_slow_state)
        cur_rb2 = int(self._active_r_b2) if (self._version > 0 and cfg.use_slow_lora) else 0
        cur_sh = bool(self._version > 0 and train_head)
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
            with torch.no_grad():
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
                    preds_l.append(oe["total_logit"][:, -1].float().clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy())
            return np.concatenate(preds_l, axis=0)

        cand_span_by_sid: dict[int, tuple[int, int]] = {}
        sc_cand_all: np.ndarray | None = None
        if cfg.use_two_pass_hard_neg and ch1_all is not None and cple_all is not None and cxas_all is not None and ctc_all is not None:
            sc_cand_all = _eval_h1_logits(
                cur_slow_state, ch1_all, cple_all, cxas_all, ctc_all, rb2=cur_rb2, sh=cur_sh, pcap=self._active_pos_cap
            )
            for clo, chi, _, _, _, csid in cand_spans:
                cand_span_by_sid[csid] = (clo, chi)

        def _build_fold_tensors(exclude_fold: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[np.ndarray, bool, float]], np.ndarray]:
            tr_mask = np.ones(len(X_tgt), dtype=bool)
            for lo, hi, s_fk, _, _ in shot_spans:
                if s_fk == exclude_fold:
                    tr_mask[lo:hi] = False
            tr_idx_np = np.flatnonzero(tr_mask)
            if len(tr_idx_np) == 0:
                tr_idx_np = np.arange(len(X_tgt), dtype=np.int64)
                tr_mask[:] = True
            orig_to_local = np.full(len(X_tgt), -1, dtype=np.int64)
            orig_to_local[tr_idx_np] = np.arange(len(tr_idx_np), dtype=np.int64)

            tr_idx = torch.from_numpy(tr_idx_np).to(self.device)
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

            fp_mult = float(cfg.rsi_fp_shot_mult)
            lo_mult = float(cfg.rsi_low_ip_neg_mult)
            k_cand = max(0, int(cfg.rsi_mil_cand_top_k))
            cand_local_by_sid: dict[int, np.ndarray] = {}
            cur_offset = len(tr_idx_np)

            if cfg.use_two_pass_hard_neg and k_cand > 0 and ch1_all is not None and cple_all is not None and cxas_all is not None and ctc_all is not None and sc_cand_all is not None:
                sel_c_global: list[np.ndarray] = []
                sel_c_mults: list[np.ndarray] = []
                for _, _, fk, rec_s, _ in shot_spans:
                    if rec_s.is_disrupt or fk == exclude_fold or rec_s.shot_id not in cand_span_by_sid:
                        continue
                    clo, chi = cand_span_by_sid[rec_s.shot_id]
                    if chi <= clo:
                        continue
                    sc_sub = sc_cand_all[clo:chi]
                    k_take = min(k_cand, len(sc_sub))
                    top_loc = np.argsort(sc_sub)[::-1][:k_take]
                    sel_c_global.append(clo + top_loc)
                    sm = (fp_mult if rec_s.outcome_kind == "FP" else 1.0) * (lo_mult if rec_s.ip_band == "low" else 1.0)
                    sel_c_mults.append(np.full(k_take, sm, dtype=np.float64))
                    cand_local_by_sid[rec_s.shot_id] = np.arange(cur_offset, cur_offset + k_take, dtype=np.int64)
                    cur_offset += k_take
                if sel_c_global:
                    cg = np.concatenate(sel_c_global, axis=0)
                    cm = np.concatenate(sel_c_mults, axis=0)
                    cg_t = torch.from_numpy(cg).to(self.device)
                    m_hn = len(cg)
                    rel_w = cm / max(float(np.mean(cm)), 1e-6)
                    hn_mass = float(getattr(cfg, "rsi_hn_mass_frac", 0.35))
                    base_hn_w = float(cfg.rsi_hn_weight) * (tgt_mass * hn_mass / max(1, m_hn))
                    w_hn_arr = (base_hn_w * rel_w[:, None] * np.ones((1, 3))).astype(np.float32)
                    h1_l.append(ch1_all[cg_t])
                    ple_l.append(cple_all[cg_t])
                    xas_l.append(cxas_all[cg_t])
                    tc_l.append(ctc_all[cg_t])
                    y3_l.append(torch.zeros((m_hn, 3), dtype=torch.float32, device=self.device))
                    w3_l.append(torch.from_numpy(w_hn_arr).to(self.device))

            shot_groups: list[tuple[np.ndarray, bool, float]] = []
            for lo, hi, s_fk, rec_s, sw in shot_spans:
                if s_fk == exclude_fold or hi <= lo:
                    continue
                loc_main = orig_to_local[lo:hi]
                loc_all = (
                    np.concatenate([loc_main, cand_local_by_sid[rec_s.shot_id]], axis=0)
                    if (not rec_s.is_disrupt and rec_s.shot_id in cand_local_by_sid)
                    else loc_main
                )
                s_weight = float(sw)
                if not rec_s.is_disrupt:
                    if rec_s.outcome_kind == "FP":
                        s_weight *= fp_mult
                    if rec_s.ip_band == "low":
                        s_weight *= lo_mult
                shot_groups.append((loc_all, bool(rec_s.is_disrupt), s_weight))

            src_local_idx = np.empty(0, dtype=np.int64)
            if has_src and h1_src is not None and ple_src is not None and xas_src is not None and tc_src_t is not None and y3_src_t is not None and Y3_src is not None and W3_src is not None:
                w3_s = W3_src.copy()
                for h_i in range(3):
                    w3_s[:, h_i] = _balance_binary_weights(Y3_src[:, h_i], w3_s[:, h_i]).astype(np.float32)
                s_scale = src_replay_w * tgt_mass / max(float(np.sum(w3_s[:, 0])), 1e-6)
                n_s_rows = int(h1_src.shape[0])
                src_local_idx = np.arange(cur_offset, cur_offset + n_s_rows, dtype=np.int64)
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
                shot_groups,
                src_local_idx,
            )

        oof_states: list[dict[str, torch.Tensor]] = []
        oof_preds = np.zeros(len(X_tgt), dtype=np.float64)
        new_oof_cand = np.empty(int(ch1_all.shape[0]), dtype=np.float64) if ch1_all is not None else None
        for fk in range(n_folds):
            h1_f, ple_f, xas_f, tc_f, y3_f, w3_f, sg_f, src_i_f = _build_fold_tensors(exclude_fold=fk)
            st_f = self._fit_v1_slow_mil_on_h1(
                h1_f,
                ple_f,
                xas_f,
                tc_f,
                y3_f,
                w3_f,
                sg_f,
                src_i_f,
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
            if va_idx_l:
                va_t = torch.from_numpy(np.asarray(va_idx_l, dtype=np.int64)).to(self.device)
                oof_preds[va_idx_l] = _eval_h1_logits(
                    st_f, h1_tgt[va_t], ple_tgt[va_t], xas_tgt[va_t], tc_tgt_t[va_t], rb2=r_b2_new, sh=train_head, pcap=pos_cap_new
                )
            if new_oof_cand is not None and va_cidx_l and ch1_all is not None and cple_all is not None and cxas_all is not None and ctc_all is not None:
                vct = torch.from_numpy(np.asarray(va_cidx_l, dtype=np.int64)).to(self.device)
                new_oof_cand[va_cidx_l] = _eval_h1_logits(
                    st_f, ch1_all[vct], cple_all[vct], cxas_all[vct], ctc_all[vct], rb2=r_b2_new, sh=train_head, pcap=pos_cap_new
                )

        # Blend slowly at early shots for smooth stabilization (zero rejection!)
        min_cls = min(self.memory.n_target_d, self.memory.n_target_n)
        mix_alpha = float(min_cls) / float(min_cls + max(1.0, float(cfg.rsi_mix_half_shots)))
        blend_a = mix_alpha if self._version == 0 else float(np.clip(cfg.rsi_update_blend_alpha, 0.25, 1.0))

        def _blend_st(s_old: Mapping[str, torch.Tensor], s_new: Mapping[str, torch.Tensor], a: float) -> dict[str, torch.Tensor]:
            out_s: dict[str, torch.Tensor] = {}
            for k, v_new in s_new.items():
                if k.endswith("slow_out_scale") or k not in s_old:
                    out_s[k] = v_new.detach().clone()
                else:
                    out_s[k] = ((1.0 - a) * s_old[k] + a * v_new).detach().clone()
            return out_s

        final_oof_states = [_blend_st(cur_slow_state, st_f, blend_a) for st_f in oof_states]

        # Compute shot-level V1 OOF metrics + recency-weighted normal q84 (`_v1_q84_oof_n`)
        sy_l: list[int] = []
        sp_l: list[float] = []
        norm_pks: list[float] = []
        norm_ws: list[float] = []
        hl = max(1.0, float(cfg.triview_recency_half_life))
        r_base = float(cfg.triview_recency_base)
        r_gain = float(cfg.triview_recency_gain)
        for lo, hi, _, rec_s, _ in shot_spans:
            if hi <= lo:
                continue
            if rec_s.is_disrupt:
                pos_m = rec_s.y_bin[: hi - lo] >= 0.5 if len(rec_s.y_bin) == (hi - lo) else (yb_tgt[lo:hi] >= 0.5)
                pk_s = float(np.max(oof_preds[lo:hi][pos_m])) if np.any(pos_m) else float(np.max(oof_preds[lo:hi]))
            else:
                pk_s = float(np.max(oof_preds[lo:hi]))
                if new_oof_cand is not None and rec_s.shot_id in cand_span_by_sid:
                    clo, chi = cand_span_by_sid[rec_s.shot_id]
                    if chi > clo:
                        pk_s = max(pk_s, float(np.max(new_oof_cand[clo:chi])))
                age = max(0, int(current_rank) - int(rec_s.rank))
                w_rec = r_base + r_gain * math.exp(-float(age) / hl)
                norm_pks.append(pk_s)
                norm_ws.append(w_rec)
            sy_l.append(1 if rec_s.is_disrupt else 0)
            sp_l.append(pk_s)

        v1_auc = float(roc_auc_score(np.asarray(sy_l, dtype=bool), np.asarray(sp_l, dtype=np.float64))) if (len(sy_l) >= 4 and len(set(sy_l)) >= 2) else 0.5
        v1_q84 = _weighted_quantile_np(np.asarray(norm_pks, dtype=np.float64), np.asarray(norm_ws, dtype=np.float64), 0.84) if norm_pks else 0.0

        self._v1_oof_states = [{k: v.detach().clone() for k, v in st_f.items()} for st_f in final_oof_states]
        self._v1_q84_oof_n = float(v1_q84)
        self._active_r_b1 = 0
        self._active_r_b2 = r_b2_new
        self._active_pos_cap = pos_cap_new
        self._active_neg_cap = neg_cap_new
        self.net.load_slow_state_dict(self._v1_oof_states[0])
        self.net.freeze_jtext_backbone()
        self.net.eval()
        return {"v1_fitted": True, "v1_oof_auc": float(v1_auc), "v1_q84_oof_n": float(v1_q84)}

    def _consolidated_triview_rsi_refit(self, current_rank: int) -> dict[str, Any]:
        cfg = self.cfg
        max_hist = max(16, int(cfg.triview_max_history_shots))
        hist = self._triview_records[-max_hist:]
        if not hist:
            return {"refit_happened": False}

        n_folds = max(2, int(cfg.n_oof_folds))
        pos_cnt = sum(1 for r in hist if r.is_disrupt)
        neg_cnt = sum(1 for r in hist if not r.is_disrupt)
        if pos_cnt < n_folds or neg_cnt < n_folds:
            n_folds = min(pos_cnt, neg_cnt)
        if n_folds < 2:
            return {"refit_happened": False}

        fold_map: dict[int, int] = {
            r.shot_id: self._get_or_assign_persistent_fold(r.shot_id, r.is_disrupt, n_folds) for r in hist
        }
        n_tot = int(self.memory.n_target_total)
        w_prior_cur = float(
            float(cfg.triview_prior_w0)
            * math.exp(-float(n_tot) / max(1.0, float(cfg.triview_prior_decay_shots)))
        )

        n_h = len(hist)
        hl = max(1.0, float(cfg.triview_recency_half_life))
        r_base = float(cfg.triview_recency_base)
        r_gain = float(cfg.triview_recency_gain)
        fp_mult = float(cfg.fp_crossing_weight)
        weighted: list[tuple[_TriViewSlowRecord, float]] = []
        rec_weights = np.zeros(n_h, dtype=np.float64)
        for idx_r, r in enumerate(hist):
            w = r_base + r_gain * math.exp(-float(n_h - 1 - idx_r) / hl)
            rec_weights[idx_r] = w
            if (not r.is_disrupt) and r.is_fp:
                w *= fp_mult
            weighted.append((r, w))
        pos_w = float(neg_cnt) / float(max(1, pos_cnt))

        raw_specs = [
            ("causal_tf", float(cfg.triview_w_causal_tf)),
            ("ft_group", float(cfg.triview_w_ft_group)),
            ("realmlp", float(cfg.triview_w_realmlp)),
        ]
        view_specs = [(vn, vw) for vn, vw in raw_specs if vw > 0.0]
        if not view_specs:
            view_specs = [("realmlp", 0.60), ("causal_tf", 0.40)]
        w_sum = sum(vw for _, vw in view_specs)
        view_specs = [(vn, vw / w_sum) for vn, vw in view_specs]

        n_ep = max(2, int(cfg.triview_epochs))
        new_bundles: list[list[tuple[str, float, nn.Module]]] = []
        y_shots = np.array([1 if r.is_disrupt else 0 for r in hist], dtype=np.int32)
        oof_sc = np.zeros(n_h, dtype=np.float64)

        for fk in range(n_folds):
            tr_p = [p for p in weighted if fold_map[p[0].shot_id] != fk]
            va_pairs = [(j, r) for j, r in enumerate(hist) if fold_map[r.shot_id] == fk]
            va_l = [r for _, r in va_pairs]
            med_fk, iqr_fk, knots_fk = _fit_triview_knots([p[0] for p in tr_p])
            bundle_fk: list[tuple[str, float, nn.Module]] = []
            for vi, (vname, vw) in enumerate(view_specs):
                seed_v = int(cfg.seed) + 100 + self._version * 19 + fk * 5 + vi
                net_v = self._fit_triview_single_view(
                    vname, tr_p, va_l, med_fk, iqr_fk, knots_fk, pos_w, w_prior_cur, n_ep, seed_v
                )
                bundle_fk.append((vname, vw, net_v))
            if va_pairs:
                va_idx = [j for j, _ in va_pairs]
                oof_sc[va_idx] = self._eval_triview_bundle_shots(bundle_fk, va_l, w_prior_cur)
            new_bundles.append(bundle_fk)

        nm_mil = y_shots == 0
        mil_q84_oof_n = (
            _weighted_quantile_np(oof_sc[nm_mil], rec_weights[nm_mil], 0.84)
            if bool(np.any(nm_mil))
            else 0.0
        )

        if len(np.unique(y_shots)) >= 2:
            yb = y_shots >= 1
            oof_auc = float(roc_auc_score(yb, oof_sc))
            oof_p10 = _compute_pauc_norm(yb, oof_sc, 0.10)
            oof_t15 = _compute_tpr_at_fpr_np(yb, oof_sc, 0.15)
            u_new = 0.50 * oof_auc + 0.35 * oof_p10 + 0.15 * oof_t15
            tr_sc = self._eval_triview_bundle_shots(new_bundles[0], hist, w_prior_cur)
            train_auc = float(roc_auc_score(yb, tr_sc))
        else:
            oof_auc, oof_p10, oof_t15, u_new, train_auc = 0.5, 0.0, 0.0, 0.25, 0.5

        v1_tel: dict[str, Any] = {}
        if bool(cfg.use_v1_pathway_slow) and bool(cfg.use_slow_head):
            v1_tel = self._consolidated_v1_refit(current_rank, fold_map=fold_map, n_folds=n_folds)

        self._triview_fold_bundles = new_bundles
        self._oof_fold_map = fold_map
        self._triview_w_prior = w_prior_cur
        self._mil_q84_oof_n = float(mil_q84_oof_n)
        self._version += 1
        self._rsi_accepted_count += 1
        self._live_vs_oof_offset_ema = 0.0

        self.net.freeze_jtext_backbone()
        self.net.eval()
        if self._source_fitted:
            cur_fp = self.net.frozen_backbone_fingerprint()
            if cur_fp != self._initial_frozen_fp:  # pragma: no cover
                raise RuntimeError(
                    f"Frozen Source Backbone mutated during TriView refit! {cur_fp} != {self._initial_frozen_fp}"
                )

        sched = _v1_rsi_schedule(self.memory.n_target_total, cfg) if v1_tel.get("v1_fitted") else phystt_wm_rsi_schedule(self.memory.n_target_total, cfg)
        tel = {
            "refit_happened": True,
            "version": int(self._version),
            "train_auc": float(train_auc),
            "oof_auc": float(oof_auc),
            "oof_shot_auc": float(oof_auc),
            "oof_pauc10": float(oof_p10),
            "oof_tpr15": float(oof_t15),
            "train_vs_oof_auc_gap": float(train_auc - oof_auc),
            "u_cur": float(u_new),
            "u_new": float(u_new),
            "best_ep_ens": int(n_ep),
            "triview_w_prior": float(w_prior_cur),
            "mil_q84_oof_n": float(self._mil_q84_oof_n),
            "v1_oof_auc": v1_tel.get("v1_oof_auc"),
            "v1_q84_oof_n": float(self._v1_q84_oof_n),
            "rsi_cap_s": float(sched["s"]),
            "active_r_b1": 0,
            "active_r_b2": int(self._active_r_b2),
            "active_pos_cap": float(self._active_pos_cap),
            "active_neg_cap": float(self._active_neg_cap),
            "rsi_gate_accepted": True,
            "rsi_accepted_count": int(self._rsi_accepted_count),
            "rsi_rejected_count": int(self._rsi_rejected_count),
            "oof_origin_shift": 0.0,
            "oof_scale_factor": 1.0,
            "frozen_backbone_fingerprint": self.frozen_backbone_fingerprint(),
        }
        self._last_refit_telemetry = tel
        return tel

    def _consolidated_rsi_refit(self, current_rank: int) -> dict[str, Any]:
        if bool(self.cfg.use_triview_slow):
            return self._consolidated_triview_rsi_refit(current_rank)
        _ = current_rank
        cfg = self.cfg
        recs = self._select_recency_mil_records()
        if not recs or self.net.head.slow_shot_mil is None:
            return {"refit_happened": False}

        n_folds = max(2, int(cfg.n_oof_folds))
        pos_recs = [r for r in recs if r.is_disrupt]
        neg_recs = [r for r in recs if not r.is_disrupt]
        if len(pos_recs) < n_folds or len(neg_recs) < n_folds:
            n_folds = min(len(pos_recs), len(neg_recs))
        if n_folds < 2:
            return {"refit_happened": False}

        fold_map: dict[int, int] = {
            r.shot_id: self._get_or_assign_persistent_fold(r.shot_id, r.is_disrupt, n_folds) for r in recs
        }

        def _shot_metrics(y_arr: np.ndarray, p_arr: np.ndarray) -> tuple[float, float, float, float]:
            if len(y_arr) >= 4 and len(np.unique(y_arr)) >= 2:
                yb = y_arr.astype(bool)
                pf = p_arr.astype(np.float64)
                s_auc = float(roc_auc_score(yb, pf))
                s_p10 = _compute_pauc_norm(yb, pf, 0.10)
                s_t15 = _compute_tpr_at_fpr_np(yb, pf, 0.15)
                return s_auc, s_p10, s_t15, 0.50 * s_auc + 0.35 * s_p10 + 0.15 * s_t15
            return 0.5, 0.0, 0.0, 0.25

        y_shots = np.array([1 if r.is_disrupt else 0 for r in recs], dtype=np.int32)
        cur_slow_state = self.net.extract_slow_state_dict(to_cpu=False)
        cur_oof_scores = np.empty(len(recs), dtype=np.float64)

        if self._version > 0 and len(self._oof_fold_states) >= n_folds:
            by_fk: dict[int, list[int]] = {k: [] for k in range(n_folds)}
            for i, r in enumerate(recs):
                fk = fold_map[r.shot_id]
                by_fk[fk].append(i)
            for fk, idxs in by_fk.items():
                if idxs:
                    cur_oof_scores[idxs] = self._eval_mil_shot_scores(
                        self._oof_fold_states[fk], [recs[i] for i in idxs]
                    )
        else:
            cur_oof_scores[:] = self._eval_mil_shot_scores(cur_slow_state, recs)

        _cur_auc, _cur_p10, _cur_t15, u_cur = _shot_metrics(y_shots, cur_oof_scores)

        t_max_ep = max(2, int(cfg.shot_mil_oof_epochs if self._version > 0 else cfg.shot_mil_cold_epochs))

        # 1. Cold-start 3-Fold OOF ShotMIL with validation early stopping -> determines `best_ep_ens`
        oof_states: list[dict[str, torch.Tensor]] = []
        best_eps: list[int] = []
        new_oof_scores = np.empty(len(recs), dtype=np.float64)
        for fk in range(n_folds):
            tr_recs = [r for r in recs if fold_map[r.shot_id] != fk]
            va_pairs = [(i, r) for i, r in enumerate(recs) if fold_map[r.shot_id] == fk]
            va_recs = [r for _, r in va_pairs]
            st_fk, bep_fk, _ = self._fit_slow_shot_mil(
                tr_recs,
                val_recs=va_recs,
                t_max_epochs=t_max_ep,
                seed_offset=100 + self._version * 7 + fk,
            )
            oof_states.append(st_fk)
            best_eps.append(bep_fk)
            if va_pairs:
                va_idx = [i for i, _ in va_pairs]
                new_oof_scores[va_idx] = self._eval_mil_shot_scores(st_fk, va_recs)

        new_shot_auc, new_shot_p10, new_shot_tpr15, u_new = _shot_metrics(y_shots, new_oof_scores)
        ens_t_max = max(2, int(cfg.shot_mil_ens_epochs if self._version > 0 else cfg.shot_mil_cold_epochs))
        best_ep_ens = max(2, min(ens_t_max, round(float(np.mean(best_eps)))))

        # 2. 3-Seed Cold-Start Full-Data Ensemble stopping at OOF-validated `best_ep_ens` (capped for gap <= 0.035)
        n_ens = max(1, int(cfg.n_slow_ensemble))
        cand_ens_states: list[dict[str, torch.Tensor]] = []
        for m_idx in range(n_ens):
            st_m, _, _ = self._fit_slow_shot_mil(
                recs,
                val_recs=None,
                t_max_epochs=max(ens_t_max, t_max_ep),
                stop_epoch=best_ep_ens,
                seed_offset=500 + self._version * 11 + 37 * m_idx,
            )
            cand_ens_states.append(st_m)
        cand_full_state = cand_ens_states[0]

        tr_scores = self._eval_mil_shot_scores(cand_full_state, recs)
        train_auc = float(roc_auc_score(y_shots >= 1, tr_scores)) if len(np.unique(y_shots)) >= 2 else 0.5

        # Gap guard: if full-shot train_auc exceeds oof_auc by > 0.035 + 0.015, step down epochs once
        if (train_auc - new_shot_auc) > (float(cfg.shot_mil_max_gap) + 0.015) and best_ep_ens > 3:
            capped_ep = max(2, best_ep_ens - 2)
            cand_ens_states = []
            for m_idx in range(n_ens):
                st_m, _, _ = self._fit_slow_shot_mil(
                    recs,
                    val_recs=None,
                    t_max_epochs=max(ens_t_max, t_max_ep),
                    stop_epoch=capped_ep,
                    seed_offset=500 + self._version * 11 + 37 * m_idx,
                )
                cand_ens_states.append(st_m)
            cand_full_state = cand_ens_states[0]
            tr_scores = self._eval_mil_shot_scores(cand_full_state, recs)
            train_auc = float(roc_auc_score(y_shots >= 1, tr_scores)) if len(np.unique(y_shots)) >= 2 else 0.5

        tol = float(cfg.rsi_shot_gate_tol)
        gate_accepted = True
        if cfg.use_rsi_accept_gate and self._version > 0 and (u_new < u_cur - tol):
            gate_accepted = False

        # Never blend weights across different `ple_knots`! Use exact cold-start states cleanly.
        if gate_accepted or (u_new >= u_cur - 3.0 * tol):
            refit_happened = True
            final_state = {k: v.detach().clone() for k, v in cand_full_state.items()}
            final_ens_states = [{k: v.detach().clone() for k, v in st_m.items()} for st_m in cand_ens_states]
            final_oof_states = [{k: v.detach().clone() for k, v in st_f.items()} for st_f in oof_states]
            if gate_accepted:
                self._rsi_accepted_count += 1
            else:
                self._rsi_rejected_count += 1
        else:
            refit_happened = False
            final_state = cur_slow_state
            final_ens_states = list(self._slow_ensemble_states) if self._slow_ensemble_states else [cur_slow_state]
            final_oof_states = list(self._oof_fold_states)
            self._rsi_rejected_count += 1

        self.net.load_slow_state_dict(final_state)
        self.net.freeze_jtext_backbone()
        self.net.eval()

        if self._source_fitted:
            cur_fp = self.net.frozen_backbone_fingerprint()
            if cur_fp != self._initial_frozen_fp:  # pragma: no cover
                raise RuntimeError(
                    f"Frozen Source Backbone mutated during RSI refit! {cur_fp} != {self._initial_frozen_fp}"
                )

        if refit_happened:
            self._version += 1
            self._oof_fold_states = [{k: v.detach().cpu() for k, v in st_f.items()} for st_f in final_oof_states]
            self._oof_fold_map = fold_map
            self._slow_ensemble_states = [
                {k: v.detach().clone() for k, v in st_m.items()} for st_m in final_ens_states
            ]

        sched = phystt_wm_rsi_schedule(self.memory.n_target_total, cfg)
        tel = {
            "refit_happened": bool(refit_happened),
            "version": int(self._version),
            "train_auc": float(train_auc),
            "oof_auc": float(new_shot_auc),
            "oof_shot_auc": float(new_shot_auc),
            "oof_pauc10": float(new_shot_p10),
            "oof_tpr15": float(new_shot_tpr15),
            "train_vs_oof_auc_gap": float(train_auc - new_shot_auc),
            "u_cur": float(u_cur),
            "u_new": float(u_new),
            "best_ep_ens": int(best_ep_ens),
            "rsi_cap_s": float(sched["s"]),
            "active_r_b1": 0,
            "active_r_b2": 0,
            "active_pos_cap": float(cfg.shot_mil_res_cap),
            "active_neg_cap": float(cfg.shot_mil_res_cap),
            "rsi_gate_accepted": bool(gate_accepted),
            "rsi_accepted_count": int(self._rsi_accepted_count),
            "rsi_rejected_count": int(self._rsi_rejected_count),
            "oof_origin_shift": 0.0,
            "oof_scale_factor": 1.0,
            "frozen_backbone_fingerprint": self.frozen_backbone_fingerprint(),
        }
        self._last_refit_telemetry = tel
        return tel

    def reveal_and_update(
        self,
        shot_data: Any,
        *,
        is_disrupt: bool,
        down_time: float | None = None,
        wm_targets: WorldModelTargets | None = None,
        risk_out: PathwayRiskOutput | None = None,
        outcome_kind: str | None = None,
        alarm_idx: int | None = None,
        shot_id: int | None = None,
        rank: int | None = None,
        ip_band: str | None = None,
        era: str = "E_online",
    ) -> dict[str, Any]:
        """Strictly causal post-shot reveal using ONLY historical shots `0..k-1`."""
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

        prev_ver = int(self._version)
        X, times, fm, inferred_band = self._extract_shot_65(shot_data)
        dx_obs, valid_obs, dx_fut, valid_fut = self._extract_wm_targets(shot_data, len(X), wm_targets=wm_targets)
        band = inferred_band if ip_band is None else str(ip_band)
        r_idx = self._auto_rank if rank is None else int(rank)
        self._auto_rank = max(self._auto_rank, r_idx + 1)
        sid = r_idx if shot_id is None else int(shot_id)
        self._shot_id_to_rank[sid] = r_idx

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
            if cfg.use_causal_efd:
                self.efd.update_safe_shot(X, safe_end_idx=safe_end)
            onset_for_mine = float(cfg.east_fls_fallback_ms)

            if (
                self._version == 0
                and cfg.use_jtext_core
                and cfg.use_v0_dc_align
                and risk_out is not None
                and isinstance(risk_out, PhysTTRiskOutput)
                and len(risk_out.jtext_core_logit) >= 2
            ):
                jt_z = np.asarray(risk_out.jtext_core_logit, dtype=np.float64) * float(cfg.v0_logit_scale)
                pk_jt = float(np.max(np.minimum(jt_z[:-1], jt_z[1:])))
                if math.isfinite(pk_jt):
                    self._v0_safe_peaks.append(pk_jt)
                    n_v0 = len(self._v0_safe_peaks)
                    v0_k = min(float(cfg.v0_dc_shrink_k), float(cfg.rsi_v5c_v0_shrink_k))
                    eb_w = float(n_v0) / float(n_v0 + max(0.25, v0_k))
                    raw_med = float(np.median(self._v0_safe_peaks[-64:]))
                    lim_dc = max(0.5, float(cfg.v0_dc_max_shift))
                    self._v0_dc_shift = float(np.clip(eb_w * raw_med, -lim_dc, lim_dc))
        else:
            if cfg.use_east_fls and down_time is not None:
                fls_rce_ms = estimate_target_precursor_onset(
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
                fls_onset_ms = float(fls_rce_ms)
                wm_re = getattr(risk_out, "wm_residual_energy", None) if risk_out is not None else None
                jt_sc = getattr(risk_out, "jtext_core_logit", None) if risk_out is not None else None
                elig = eligible_mask(times, float(down_time), deadline_ms=cfg.deadline_ms)
                if wm_re is not None and len(wm_re) == len(times) and np.any(elig):
                    e_arr = np.asarray(wm_re, dtype=np.float64)
                    burst = elig & (e_arr >= float(cfg.wm_fls_res_jump_z))
                    if jt_sc is not None and len(jt_sc) == len(times):
                        burst = burst | (elig & (np.asarray(jt_sc, dtype=np.float64) >= 0.5))
                    if np.any(burst):
                        first_idx = int(np.flatnonzero(burst)[0])
                        lead_wm_ms = (float(down_time) - float(times[first_idx])) * 1000.0
                        lead_wm_ms = float(
                            np.clip(lead_wm_ms, float(cfg.east_fls_min_ms), float(cfg.east_fls_max_ms))
                        )
                        fls_onset_ms = float(
                            np.clip(0.5 * (fls_rce_ms + lead_wm_ms), cfg.east_fls_min_ms, cfg.east_fls_max_ms)
                        )
            else:
                fls_onset_ms = float(cfg.east_fls_fallback_ms)
            onset_for_mine = fls_onset_ms

        scores = None if risk_out is None else risk_out.total_logit
        wm_grp_raw = None if risk_out is None else getattr(risk_out, "wm_group_scores", None)
        wm_ch_res = None if risk_out is None else getattr(risk_out, "wm_channel_residual_23", None)
        wm_ch_res_seq = np.zeros((len(X), N_WM_CHANNELS), dtype=np.float32)
        if cfg.use_fast_intra and wm_grp_raw is not None and len(wm_grp_raw) == len(X):
            wm_ch_res_seq[:, :N_WM_GROUPS] = np.asarray(wm_grp_raw, dtype=np.float32)

        # Obtain frozen J-TEXT score & stem representations from cache (0 extra GPU calls when scored right before)
        if self._last_src_cache is not None and self._last_src_cache[0] == len(X):
            _, z_jtext_seq, p_slow_seq, thm_seq, h1_seq_t, h_pool_t, p_mod_seq, _ = self._last_src_cache
        else:
            with torch.no_grad():
                xt_p = torch.from_numpy(X[None, :, :]).to(self.device)
                fmt_p = torch.from_numpy(fm[None, :, :]).to(self.device)
                hs_p, bd_p, tc_p = self.net.encode_stem(xt_p, fault_masks=fmt_p, use_slow_head=False)
                h1_seq_t, _, _ = self.net.run_block1_chunked(hs_p, return_pathway_attn=False)
                dec_p = self.net.run_block2_head_chunked(
                    h1_seq_t, bd_p, tc_p, active_rank_b2=0, use_slow_head=False, use_wm_residual=False
                )
                z_jtext_seq = dec_p["base_total_logit"][0].clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy().astype(np.float64)
                p_slow_seq = dec_p["p_monotone_skip"][0].detach().cpu().numpy().astype(np.float64)
                p_mod_seq = dec_p["p_logits"][0].detach().cpu().numpy().astype(np.float64)
                thm_seq = dec_p["thm_contrib"][0].detach().cpu().numpy().astype(np.float64)
                h_pool_t = dec_p["h_pool"][0].detach()

        tc_tv_seq = (
            compute_causal_temp_ctx_np(p_mod_seq.astype(np.float64), z_jtext_seq.astype(np.float64)).astype(np.float32)
            if (cfg.use_triview_slow and len(X) > 0)
            else np.empty((0, N_TEMP_CTX_DIM), dtype=np.float32)
        )

        # Cache full-shot causal arrays for normal shots (`<= 200` shots) so T6 OOF recalibration matches live 100%
        if (not is_disrupt) and len(X) >= 2:
            if len(z_jtext_seq) > 0:
                pk_v0_n = float(np.max(z_jtext_seq))
                if math.isfinite(pk_v0_n):
                    self._v0_norm_peaks.append(pk_v0_n)
                    if len(self._v0_norm_peaks) > 128:
                        self._v0_norm_peaks = self._v0_norm_peaks[-128:]
            res_e_seq = (
                np.asarray(risk_out.wm_residual_energy, dtype=np.float32)
                if (risk_out is not None and hasattr(risk_out, "wm_residual_energy") and len(risk_out.wm_residual_energy) == len(X))
                else np.zeros(len(X), dtype=np.float32)
            )
            wm_res_l_seq = (
                np.asarray(risk_out.fast_ood_logit, dtype=np.float64)
                if (risk_out is not None and hasattr(risk_out, "fast_ood_logit") and len(risk_out.fast_ood_logit) == len(X))
                else np.zeros(len(X), dtype=np.float64)
            )
            ft_r = getattr(risk_out, "fast_state_trace", None) if risk_out is not None else None
            db2_raw = ft_r.get("delta_b2_ttt") if isinstance(ft_r, Mapping) else None
            db2_seq = (
                np.asarray(db2_raw, dtype=np.float64)
                if (db2_raw is not None and len(db2_raw) == len(X))
                else np.zeros(len(X), dtype=np.float64)
            )
            grp_cache = (
                np.asarray(wm_grp_raw, dtype=np.float32)
                if (cfg.use_fast_intra and wm_grp_raw is not None and len(wm_grp_raw) == len(X))
                else np.zeros((len(X), N_WM_GROUPS), dtype=np.float32)
            )
            self._oof_normal_cache[sid] = {
                "X": X.astype(np.float32, copy=True),
                "fm": fm.astype(np.float32, copy=True),
                "ip_band": str(band),
                "z_jtext": z_jtext_seq.astype(np.float32, copy=True),
                "p_slow": p_slow_seq.astype(np.float32, copy=True),
                "p_mod": p_mod_seq.astype(np.float32, copy=True),
                "thm": thm_seq.astype(np.float32, copy=True),
                "tc_triview": tc_tv_seq.astype(np.float32, copy=True),
                "group_scores": grp_cache.astype(np.float32, copy=True),
                "h1_prefix": h1_seq_t[0].detach().cpu().numpy().astype(np.float32),
                "wm_excess": wm_ch_res_seq.astype(np.float32, copy=True),
                "res_energy": res_e_seq,
                "wm_res_logit": wm_res_l_seq,
                "delta_b2_ttt": db2_seq,
            }
            max_oof_c = max(160, int(cfg.oof_normal_cache_size))
            if len(self._oof_normal_cache) > max_oof_c:
                oldest_k = next(iter(self._oof_normal_cache))
                del self._oof_normal_cache[oldest_k]

            # Track exact live-vs-OOF offset only in legacy ShotMIL mode (TriView has zero shift)
            if (not cfg.use_triview_slow) and risk_out is not None and len(risk_out.total_logit) >= 2:
                era_cur = 1 if prev_ver > 0 else 0
                if era_cur != self._live_oof_era_ver:
                    self._live_oof_deltas.clear()
                    self._live_oof_era_ver = era_cur
                if prev_ver > 0 and len(self._oof_fold_states) >= 2 and self.net.head.slow_shot_mil is not None:
                    z_live = np.asarray(risk_out.total_logit, dtype=np.float64)
                    pk_live = float(np.max(np.minimum(z_live[:-1], z_live[1:])))
                    fk_est = self._get_or_assign_persistent_fold(sid, False, max(2, len(self._oof_fold_states)))
                    saved_m_st = self.net.extract_slow_state_dict(to_cpu=False)
                    try:
                        self.net.load_slow_state_dict(self._oof_fold_states[fk_est])
                        self.net.eval()
                        with torch.no_grad():
                            act_dim_o = (N_FEATURES_V5 + 3 + N_WM_GROUPS) if cfg.use_fast_intra else (N_FEATURES_V5 + 3)
                            wme_o = torch.from_numpy(wm_ch_res_seq[None, :, :]).to(self.device) if cfg.use_fast_intra else torch.zeros((1, len(X), N_WM_CHANNELS), device=self.device)
                            x91_o = torch.cat([torch.from_numpy(X[None, :, :]).to(self.device), torch.from_numpy(fm[None, :, :]).to(self.device), wme_o], dim=-1)
                            d_mil_o = self.net.head.slow_shot_mil(x91_o, active_dim=act_dim_o)[0].detach().cpu().numpy().astype(np.float64)
                    finally:
                        self.net.load_slow_state_dict(saved_m_st)
                    v0_sc = float(cfg.v0_logit_scale) if cfg.use_jtext_core else 1.0
                    slow_o = np.clip(v0_sc * z_jtext_seq + d_mil_o, -cfg.logit_clip, cfg.logit_clip)
                    if cfg.use_fast_intra:
                        coh_c = np.clip(np.asarray(X[:, IDX_FEAT_COHERENCE], dtype=np.float64), 0.0, 4.0)
                        wp_o = self.warm_prior.get_prior(band, use_warm_prior=bool(cfg.use_rsi_warm_prior))
                        v7_o = apply_wm_v7_intrashot(
                            self.net,
                            X,
                            fm,
                            h1_seq_t,
                            slow_o,
                            p_slow_seq,
                            thm_seq,
                            coh_c,
                            res_e_seq,
                            cfg,
                            wp_o,
                            surge_scale_mult=float(cfg.fast_v7_post_refit_surge_scale),
                            surge_cap=float(cfg.fast_v7_post_refit_surge_cap),
                            prefix_ref_r=float(cfg.fast_v7_post_refit_prefix_ref_r),
                        )
                        z_o = np.clip(
                            np.clip(slow_o + np.asarray(v7_o["delta_path_calib"], dtype=np.float64), -cfg.logit_clip, cfg.logit_clip)
                            + db2_seq
                            + wm_res_l_seq
                            + np.asarray(v7_o["delta_intra_surge"], dtype=np.float64),
                            -cfg.logit_clip,
                            cfg.logit_clip,
                        )
                    else:
                        z_o = slow_o
                    pk_oof = float(np.max(np.minimum(z_o[:-1], z_o[1:])))
                    if math.isfinite(pk_live) and math.isfinite(pk_oof):
                        self._live_oof_deltas.append(float(np.clip(pk_live - pk_oof, -2.0, 2.0)))

        rec = self._mine_wm_shot_record(
            X,
            times,
            fm,
            dx_obs,
            valid_obs,
            dx_fut,
            valid_fut,
            is_disrupt=bool(is_disrupt),
            down_time=down_time,
            fls_onset_ms=onset_for_mine,
            scores=scores,
            wm_ch_res=wm_ch_res,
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
                "mem_size": int(self.proto_mem.size),
                "efd_n_normal_shots": int(self.efd.n_normal_shots),
                "train_auc": None,
                "oof_auc": None,
                "train_vs_oof_auc_gap": None,
                "rsi_gate_accepted": None,
                "rsi_accepted_count": int(self._rsi_accepted_count),
                "rsi_rejected_count": int(self._rsi_rejected_count),
                "frozen_backbone_fingerprint": self.frozen_backbone_fingerprint(),
                "jtext_contribution_share_ema": float(self._jtext_share_ema),
            }

        if cfg.use_causal_memory_attn and len(X) > 0:
            h_pool_np = h_pool_t.detach().cpu().numpy().astype(np.float32)
            fls_mask = None
            if is_disrupt and down_time is not None:
                lead_s = (float(down_time) - times) * 1000.0
                fls_mask = (lead_s >= float(cfg.deadline_ms)) & (lead_s <= float(onset_for_mine))
            self.proto_mem.add_shot(
                h_pool_np,
                is_disrupt=bool(is_disrupt),
                shot_rank=r_idx,
                fls_mask=fls_mask,
                total_logit=scores,
                is_fp_or_hard_neg=bool(rec.is_fp_crossing or rec.is_hard_neg),
            )

        if cfg.use_triview_slow:
            tv_rec = self._build_triview_slow_record(
                X,
                times,
                fm,
                p_mod_seq,
                thm_seq,
                z_jtext_seq,
                band,
                wm_grp_raw,
                tc_precomp=tc_tv_seq,
                is_disrupt=bool(is_disrupt),
                down_time=down_time,
                outcome_kind=kind,
                scores=scores,
                shot_id=sid,
                rank=r_idx,
            )
            if tv_rec is not None:
                if sid in self._triview_by_sid:
                    self._triview_records = [r for r in self._triview_records if r.shot_id != sid]
                self._triview_records.append(tv_rec)
                self._triview_by_sid[sid] = tv_rec
                max_tv_buf = max(32, int(cfg.triview_max_history_shots) + 64)
                if len(self._triview_records) > max_tv_buf:
                    drop_r = self._triview_records.pop(0)
                    self._triview_by_sid.pop(drop_r.shot_id, None)
                self._get_or_assign_persistent_fold(sid, bool(is_disrupt), max(2, int(cfg.n_oof_folds)))
        else:
            mil_rec = self._build_shot_mil_seq_record(
                X,
                times,
                fm,
                wm_ch_res_seq,
                z_jtext_seq,
                is_disrupt=bool(is_disrupt),
                down_time=down_time,
                fls_onset_ms=onset_for_mine,
                scores=scores,
                outcome_kind=kind,
                shot_id=sid,
                rank=r_idx,
                rec_wm=rec,
            )
            if mil_rec is not None:
                if sid in self._shot_mil_by_sid:
                    old_r = self._shot_mil_by_sid[sid]
                    self._shot_mil_records = [r for r in self._shot_mil_records if r.shot_id != sid]
                    _ = old_r
                self._shot_mil_records.append(mil_rec)
                self._shot_mil_by_sid[sid] = mil_rec
                self._get_or_assign_persistent_fold(sid, bool(is_disrupt), max(2, int(cfg.n_oof_folds)))

        self.memory.add_target_shot(rec)
        self._shots_since_refit += 1

        n_tot = int(self.memory.n_target_total)
        if n_tot < int(cfg.refit_mid_after_shots):
            refit_every = int(cfg.refit_every_early)
        elif n_tot < int(cfg.refit_late_after_shots):
            refit_every = int(cfg.refit_every_mid)
        else:
            refit_every = int(cfg.refit_every_late)
        ready = (
            self.memory.n_target_d >= int(cfg.min_support_per_class)
            and self.memory.n_target_n >= int(cfg.min_support_per_class)
            and (self._shots_since_refit >= refit_every or (self._version == 0 and n_tot >= refit_every))
        )
        refit_tel: dict[str, Any] = {}
        refit_happened = False
        if ready:
            refit_tel = self._consolidated_rsi_refit(current_rank=r_idx)
            refit_happened = bool(refit_tel.get("refit_happened", False))
            self._shots_since_refit = 0

        if cfg.use_triview_slow:
            self._live_vs_oof_offset_ema = 0.0
        elif prev_ver == 0 and int(self._version) > 0:
            self._live_oof_deltas.clear()
            self._live_oof_era_ver = 1
            self._live_vs_oof_offset_ema = 0.0
        elif cfg.use_fast_intra and len(self._live_oof_deltas) >= 1:
            arr_d = np.asarray(self._live_oof_deltas, dtype=np.float64)
            q_lo = float(np.clip(cfg.live_oof_offset_quantile, 0.50, 0.90))
            n_d = len(arr_d)
            shrink = float(n_d) / float(n_d + 2.0)
            self._live_vs_oof_offset_ema = float(np.clip(shrink * float(np.quantile(arr_d, q_lo)), -4.0, 4.0))

        return {
            "refit_happened": bool(refit_happened),
            "version": int(self._version),
            "slow_updated": True,
            "fls_onset_ms": fls_onset_ms,
            "n_target_d": int(self.memory.n_target_d),
            "n_target_n": int(self.memory.n_target_n),
            "mem_size": int(self.proto_mem.size),
            "efd_n_normal_shots": int(self.efd.n_normal_shots),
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

    # ------------------------------------------------------------------
    # Persistence & Clean Shot-0 Stream Cloning (`save / load / clone_fresh_for_stream`)
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": "phystt_wm",
            "cfg": asdict(self.cfg),
            "net_state_dict": self.net.extract_full_state_dict_cpu(),
            "warm_prior": self.warm_prior.state_dict(),
            "efd_state": self.efd.state_dict(),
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
        config: PhysTTWMConfig | None = None,
        ablation_mode: str | None = None,
        config_overrides: Mapping[str, Any] | None = None,
        device_spec: Any | None = None,
    ) -> PhysTTWMModel:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        valid_keys = set(asdict(PhysTTWMConfig()).keys())
        if config is not None:
            cfg = copy.deepcopy(config)
        else:
            raw_cfg = {k: v for k, v in dict(payload.get("cfg", {})).items() if k in valid_keys}
            if "use_v1_pathway_slow" not in raw_cfg:
                for legacy_k in (
                    "refit_every_early",
                    "refit_every_mid",
                    "refit_mid_after_shots",
                    "refit_every_late",
                    "refit_late_after_shots",
                    "fp_crossing_weight",
                    "recency_max_shots",
                    "triview_w_causal_tf",
                    "triview_w_ft_group",
                    "triview_w_realmlp",
                    "m3_intra_late_scale",
                ):
                    raw_cfg.pop(legacy_k, None)
            if ablation_mode is not None:
                ab_cfg = asdict(PhysTTWMConfig.for_ablation(ablation_mode))
                for k in (
                    "use_jtext_core",
                    "use_fast_intra",
                    "use_slow_inter",
                    "use_slow_lora",
                    "use_slow_head",
                    "use_rsi_warm_prior",
                ):
                    raw_cfg[k] = ab_cfg[k]
            cfg = PhysTTWMConfig(**raw_cfg)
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
            if "warm_prior" in payload:
                model.warm_prior.load_state_dict(payload["warm_prior"])
            model.warm_prior.reset_target_bands()
            if "efd_state" in payload:
                model.efd.load_state_dict(payload["efd_state"])
            model.efd.reset_target()
            model.proto_mem.clear()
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
        model._init_slow_anchor_weights = None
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
    ) -> PhysTTWMModel:
        new_cfg = copy.deepcopy(self.cfg)
        if ablation_mode is not None:
            ab = PhysTTWMConfig.for_ablation(ablation_mode)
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
            valid = set(asdict(new_cfg).keys())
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

        clone = PhysTTWMModel(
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
            clone.efd.load_state_dict(self.efd.state_dict())
            clone.efd.reset_target()
            clone.proto_mem.clear()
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
        clone._init_slow_anchor_weights = None
        return clone


# ---------------------------------------------------------------------------
# Stage-A Entry Function & Model Builders
# ---------------------------------------------------------------------------


def train_phystt_wm_source(
    jtext_shots: Sequence[tuple[Any, ...]],
    *,
    config: PhysTTWMConfig | None = None,
    horizon_ms: int | None = None,
    stride: int | None = None,
    val_shots: Sequence[tuple[Any, ...]] | None = None,
    wm_targets_by_shot: Mapping[int, WorldModelTargets] | Sequence[WorldModelTargets | None] | None = None,
    val_wm_targets_by_shot: Mapping[int, WorldModelTargets] | Sequence[WorldModelTargets | None] | None = None,
    source_spec: Any | None = None,
    checkpoint_path: str | Path | None = None,
) -> tuple[PhysTTWMModel, dict[str, Any]]:
    """Train `PhysTT-WM` Stage-A source model with dual-task + first-order Meta-TTT."""
    cfg = copy.deepcopy(config) if config is not None else PhysTTWMConfig()
    if horizon_ms is not None:
        cfg.horizon_ms = int(horizon_ms)
    if stride is not None:
        cfg.stride = int(stride)

    model = PhysTTWMModel(config=cfg, device_spec=source_spec)
    summary = model.fit_source(
        jtext_shots,
        val_shots=val_shots,
        wm_targets_by_shot=wm_targets_by_shot,
        val_wm_targets_by_shot=val_wm_targets_by_shot,
        source_spec=source_spec,
    )
    if checkpoint_path is not None:
        model.save(checkpoint_path)
    return model, summary


def build_phystt_wm_model(
    *,
    config: PhysTTWMConfig | None = None,
    ablation_mode: str | None = None,
    device_spec: Any | None = None,
) -> PhysTTWMModel:
    return PhysTTWMModel(config=config, ablation_mode=ablation_mode, device_spec=device_spec)


__all__ = [
    "N_WM_CHANNELS",
    "N_WM_GROUPS",
    "RAW_23_CHANNELS",
    "WM_ABLATION_MODES",
    "WM_GROUP_CHANNELS",
    "WM_GROUP_INDICES",
    "WM_GROUP_NAMES",
    "CausalTransformerV2",
    "DisruptionWMHead",
    "FTGroupTransformerV2",
    "PhysTTWMConfig",
    "PhysTTWMModel",
    "PhysTTWMNet",
    "PhysTTWMOOFScorer",
    "PhysTTWMRiskOutput",
    "RealMLPPLEV2",
    "ShotMILCausalTransformerAdapter",
    "WorldModelHead",
    "WorldModelIntraTTT",
    "build_phystt_wm_model",
    "compute_world_model_loss",
    "make_m0_frozen_config",
    "make_m1_intra_wm_ttt_only_config",
    "make_m2_inter_only_config",
    "make_m3_full_wm_dual_config",
    "phystt_wm_rsi_schedule",
    "train_phystt_wm_source",
]

"""SOTA-Pushing Interpretable Fast-Slow Physics Transformer (`PhysTT-v6`).

Upgrades `PhysTT-v5` (`L0`–`L4` on `phys65_v5`) to eliminate target inter-shot underfitting
(`gap ~ 0.008–0.012` in `v5c`) while strictly preserving 100% zero leakage, frozen Stage-A
foundation compatibility (`phystt_v5b` SHA-256 identity at Shot #1), exact 5-term glass-box
additivity (`< 1e-12`), universal any-tokamak invariance, strong dual Intra-Shot + Inter-Shot
gains, and RTX 3070 real-time speed (`< 12 ms / 300 steps`, `< 2.5 GB` VRAM, `< 3.0 s` OOF refit):

  - **Frozen Stage-A Foundation Parity (`L0 + L1 + L2 + Head_0`)**:
      * Reuses `UniversalTheoremTokenizer`, `CausalMultiScaleStemV5`, `DECAFGraphTransformerBlock`
        (`r_b1 = 0` permanently for cached-`H1` refits), `HighGainIntraShotEngine`, and `Head_0`.
      * Loads `phystt_v5b_jtext_phystt_foundation.pt` with strict frozen-backbone verification
        and zero-init slow blocks -> bit-identical Shot #1 `R1`/`R2` (`0.0` diff) and identical
        `W_0` SHA-256 fingerprint.

  - **Unlock 1 — Zero-Init Gated Cross-Pathway Bilinear + SwiGLU Slow Interaction Head**:
      * Expands Block-2 Nested Slow LoRA (`r_b2: 6 -> 24`, rsLoRA `alpha=8.0`, Kaiming `lora_A`
        preserved from zero-collapse) so Block-2 adapts EAST temporal & 6x6 DECAF causal chains.
      * Adds `SlowInteractionBlock` (`head.slow_int_*`, zero-init output projections) over
        `[h2_pool(192), x_asinh(65), universal_spline_enc(130), TempCtx(24), pathway_prior(5),
        theorem_prior(4), base_pathway_neu(5)]` plus an explicit quadratic Cross-Pathway ×
        Theorem × Regime Bilinear branch — learning sharp multiplicative conjunctions analogous
        to depth-4/5 physics trees with log-capacity annealing of L2 anchor, weight decay, and
        dropout (`N0=55 -> Nmax=950`).

  - **Unlock 2 — Shot-Level MIL Peak-Margin Loss & Causal Cross-Version Scale Alignment**:
      * Shot-grouped GPU minibatching computes exact vectorized per-shot LogMeanExp timely
        disruptive peaks `s_i^+` vs worst safe peaks `s_j^-` (including candidate hard-negative
        banks) and optimizes top-decile / `FP` / `low-Ip` peak-margin ranking + shot MIL BCE
        alongside calibrated window multi-horizon BCE.
      * OOF shot-peak utility gate `0.50*AUC + 0.35*pAUC10 + 0.15*OpTPR@15%FPR` + strictly
        causal OOF safe-peak `(scale, origin)` alignment keeps `v=0..K` score scales aligned
        for pooled `pAUC10` and rock-steady `T6_smooth_oof_logit_pid` calibration.

  - **Unlock 3 — Preserved & Amplified Dual Gain (Intra-Shot + Inter-Shot)**:
      * Exact `R2 > R1` (`low-Ip FPR` drop & `pAUC10` lift with 0 target labels) AND `R5 > R5a`
        (intra-shot adds clear gain atop the stronger `v6` inter-shot adapter).
"""
from __future__ import annotations

import copy
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn

from .models_fast_slow import (
    N_PATHWAYS,
    OnlineCausalNormalRCE,
    _balance_binary_weights,
    _sample_even_indices,
)
from .phys_transformer import (
    ABLATION_MODES,
    _compute_pauc_norm,
    _resolve_device,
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
    N_UNIVERSAL_BINS,
    PATHWAY_SIZES_V5,
    CausalMultiScaleStemV5,
    DECAFGraphTransformerBlock,
    HighGainIntraShotEngine,
    PhysTTv5Config,
    PhysTTv5Model,
    PhysTTv5Net,
    PhysTTv5OOFScorer,
    PhysTTv5RiskOutput,
    PhysTTv5WarmPrior,
    UniversalTheoremTokenizer,
    _V5WindowedCLSMemory,
    _V5WindowedShotRecord,
    compute_causal_temp_ctx_torch,
)
from .physics_theorems import MONOTONE_CONSTRAINTS_V5, ensure_phys65_np

# 10 universal dimensionless regime & coupling channels for explicit quadratic cross-pathway branch:
# vloop_excess, vde_runaway_power, n1_rms_burst, xuv_rad_burst, ne_prefix_dev,
# inv_qa_shift, qa_log_ratio, pathway_coherence, decaf_mhd_to_cqvde, decaf_rad_to_cqvde
REGIME_PAIR_FEATURE_INDICES_V6: tuple[int, ...] = (3, 15, 27, 34, 42, 45, 47, 48, 49, 50)


# ---------------------------------------------------------------------------
# Configuration & Log-Capacity Schedule (`PhysTTv6Config`)
# ---------------------------------------------------------------------------


@dataclass
class PhysTTv6Config(PhysTTv5Config):
    """Configuration for `PhysTT-v6` (inherits 100% `PhysTTv5Config` L0–L2 compatibility)."""

    # --- Upgraded Block-2 Nested Slow LoRA (`r_b1 = 0` permanently; `r_b2: 6 -> 24`) ---
    lora_rank_b1_max: int = 0
    lora_rank_b2_min: int = 6
    lora_rank: int = 24
    lora_alpha: float = 8.0

    # --- Unlock 1: Zero-Init Monotone Conjunction + Gated Bilinear SwiGLU Slow Interaction Head ---
    slow_spline_proj_dim: int = 2
    slow_int_dim: int = 64
    slow_pair_dim: int = 24
    slow_mono_conj_dim: int = 24
    slow_dropout_max: float = 0.30
    slow_dropout_min: float = 0.18
    slow_input_noise_std: float = 0.06
    slow_res_pos_cap_min: float = 4.00
    slow_res_pos_cap_max: float = 6.00
    slow_res_neg_cap: float = 6.50

    # --- Unlock 2: Shot-Level MIL Peak-Margin Loss + Log-Capacity Annealing ---
    rsi_cap_n0: int = 55
    rsi_cap_ns: float = 130.0
    rsi_cap_nmax: int = 950
    refit_epochs: int = 11
    refit_epochs_max: int = 15
    refit_batch_size: int = 384
    refit_shots_per_batch: int = 44
    refit_lr: float = 1.4e-3
    refit_lora_lr_mult: float = 0.85
    refit_lora_anchor_mult: float = 0.80
    refit_weight_decay: float = 2.8e-2
    refit_weight_decay_min: float = 1.0e-2
    refit_l2_anchor: float = 2.4e-2
    refit_l2_anchor_min: float = 6.0e-3
    refit_max_target_windows: int = 4600
    refit_max_target_windows_max: int = 7200
    max_neg_uniform_per_shot: int = 20
    cand_neg_bank_size: int = 32
    rsi_refit_temp: float = 1.65
    rsi_mil_rank_weight: float = 0.88
    rsi_mil_bce_weight: float = 0.12
    rsi_mil_margin: float = 2.75
    rsi_mil_temp: float = 1.35
    rsi_mil_beta_pos: float = 1.60
    rsi_mil_beta_neg: float = 2.90
    rsi_mil_hard_neg_frac: float = 0.22
    rsi_mil_cand_top_k: int = 8
    rsi_fp_shot_mult: float = 2.8
    rsi_low_ip_neg_mult: float = 1.80
    rsi_mix_half_shots: float = 5.0
    rsi_update_blend_alpha: float = 0.65
    rsi_shot_gate_tol: float = 0.012
    rsi_shot_pauc_drop_tol: float = 0.025
    use_oof_scale_align: bool = False
    oof_scale_min: float = 0.90
    oof_scale_max: float = 1.15
    oof_align_quantile: float = 0.50

    # --- Unlock 3: Post-Refit L2 Intra-Shot Calibration & Causal Upper-Tail Offset Alignment ---
    fast_v6_post_refit_cons_scale: float = 0.42
    fast_v6_post_refit_prefix_ref_r: float = -1.25
    live_oof_offset_quantile: float = 0.82
    live_oof_offset_window: int = 40

    @classmethod
    def for_ablation(cls, mode: str, **overrides: Any) -> PhysTTv6Config:
        """Construct canonical `PhysTT-v6` config for exact `R0..R5 + R5a` ablation matrix."""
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


PhysTTv6RiskOutput = PhysTTv5RiskOutput


def phystt_v6_rsi_schedule(n_target_shots: int, cfg: PhysTTv6Config) -> dict[str, Any]:
    """Smooth log-capacity schedule `s(N) in [0, 1]` with `r_b1 = 0` permanently & `r_b2: 6 -> 24`."""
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
    drop = float(cfg.slow_dropout_max) + s * float(cfg.slow_dropout_min - cfg.slow_dropout_max)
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
        "dropout": float(np.clip(drop, 0.0, 0.5)),
        "epochs": max(1, ep),
        "max_windows": max(256, mw),
    }


# ---------------------------------------------------------------------------
# Unlock 1: Zero-Init Gated Cross-Pathway Bilinear + SwiGLU Slow Interaction Head
# ---------------------------------------------------------------------------


class PhysV6AdditiveHead(nn.Module):
    """L4: Bit-identical Frozen `Head_0` + Zero-Init `SlowInteractionBlock` (`head.slow_*`).

    - Frozen `Head_0` parameters match `PhysV5AdditiveHead` key-for-key and shape-for-shape so
      `phystt_v5b_jtext_phystt_foundation.pt` loads with 0 missing frozen keys and exact SHA-256 parity.
    - All inter-shot slow parameters live strictly under `head.slow_*` and evaluate to exact `0.0`
      at Shot #1 (`slow_out_scale == 1.0`, `slow_logit_bias == 0.0`, zero-init output layers).
    """

    def __init__(self, cfg: PhysTTv6Config) -> None:
        super().__init__()
        d_model = int(cfg.d_model)
        self.d_model = d_model
        self.neural_logit_cap = float(max(0.5, cfg.neural_logit_cap))
        self.temp_ctx_logit_cap = float(max(0.25, cfg.temp_ctx_logit_cap))
        hw = torch.tensor((cfg.head_fls_weight, cfg.head_imm_weight, cfg.head_pre_weight), dtype=torch.float32)
        hw = hw / hw.sum().clamp_min(1e-6)
        self.register_buffer("horizon_weights", hw)
        self.register_buffer(
            "regime_pair_idx",
            torch.tensor(REGIME_PAIR_FEATURE_INDICES_V6, dtype=torch.long),
        )
        self.register_buffer(
            "mono_signs_v6",
            torch.tensor(MONOTONE_CONSTRAINTS_V5, dtype=torch.float32),
        )

        self.final_norm = RMSNorm(d_model)

        # --- Frozen Source Base Head (`Head_0` — bit-identical to `PhysV5AdditiveHead`) ---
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

        # --- Inter-Shot Slow Head (`head.slow_*`, exact 0.0 delta at Shot #1!) ---
        self.slow_mono_delta = nn.Parameter(torch.zeros(N_FEATURES_V5, int(cfg.n_spline_bins)))
        self.slow_path_w_delta = nn.Parameter(torch.zeros(N_PATHWAYS, 3, d_model))
        self.slow_path_b_delta = nn.Parameter(torch.zeros(N_PATHWAYS, 3))
        self.slow_global_w_delta = nn.Parameter(torch.zeros(3, 3 * d_model + N_TEMP_CTX_DIM))
        self.slow_global_b_delta = nn.Parameter(torch.zeros(3))
        self.slow_logit_bias = nn.Parameter(torch.zeros(1))
        # Causal OOF safe-peak scale alignment (calibrated strictly post-hoc on OOF safe shots, 1.0 at Shot #1!)
        self.slow_out_scale = nn.Parameter(torch.ones(1), requires_grad=False)

        # --- SlowInteractionBlock: Factorized Spline + 2-Stage SwiGLU + Pairwise Bilinear ---
        self.spline_k = max(1, int(cfg.slow_spline_proj_dim))
        self.slow_int_dim = max(32, int(cfg.slow_int_dim))
        self.slow_pair_dim = max(8, int(cfg.slow_pair_dim))

        # Per-feature 8-bin -> k-dim universal threshold encoder (only 65 * 8 * 2 = 1,040 params!)
        self.slow_int_ple_proj = nn.Parameter(torch.empty(N_FEATURES_V5, int(cfg.n_spline_bins), self.spline_k))

        # Joint input: [h_pool(3*d), x_asinh(65), ple_enc(65*k), tc(24), p_prior(5), thm_prior(4), p_neu0(5)]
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

        # Explicit Cross-Pathway × Theorem × Regime Quadratic Bilinear Branch
        # Input: [p_prior(5), thm_prior(4), tc_cur(6), regime_x(10)] = 25 dims
        pair_in_dim = N_PATHWAYS + N_THEOREM_GROUPS + 6 + len(REGIME_PAIR_FEATURE_INDICES_V6)
        self.slow_int_pair_norm = RMSNorm(pair_in_dim)
        self.slow_int_pair_u = nn.Linear(pair_in_dim, self.slow_pair_dim)
        self.slow_int_pair_v = nn.Linear(pair_in_dim, self.slow_pair_dim)
        self.slow_int_pair_out = nn.Linear(self.slow_pair_dim, 3)

        # Physics-Guided Strictly Monotone Conjunction Branch (smooth analog of monotone depth-3 trees!)
        # Input: [p_prior(5), thm_prior(4), signed_x_mono(65)] = 74 dims -> k_m soft-AND detectors -> 3 horizons
        self.slow_mono_conj_dim = max(8, int(cfg.slow_mono_conj_dim))
        mono_in_dim = N_PATHWAYS + N_THEOREM_GROUPS + N_FEATURES_V5
        self.slow_mono_conj_w1 = nn.Parameter(torch.empty(self.slow_mono_conj_dim, mono_in_dim))
        self.slow_mono_conj_b1 = nn.Parameter(torch.full((self.slow_mono_conj_dim,), -1.2))
        self.slow_mono_conj_w2 = nn.Parameter(torch.zeros(3, self.slow_mono_conj_dim))

        self.reset_slow_head()

    def set_slow_dropout(self, p: float) -> None:
        self.slow_int_drop.p = float(np.clip(p, 0.0, 0.5))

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

    @staticmethod
    def _asym_smooth_clamp(x: torch.Tensor, neg_cap: float, pos_cap: float) -> torch.Tensor:
        pos_c = max(float(pos_cap), 0.25)
        neg_c = max(float(neg_cap), 0.25)
        # C^1 smooth asymmetric clamp with exact derivative == 1.0 at x == 0.0 (avoids ReLU(0) dead-grad!)
        return torch.where(
            x >= 0.0,
            pos_c * torch.tanh(x / pos_c),
            neg_c * torch.tanh(x / neg_c),
        )

    def forward(
        self,
        h2: torch.Tensor,  # (B, L, 6, d)
        basis_dict: Mapping[str, torch.Tensor],
        temp_ctx: torch.Tensor,  # (B, L, 24)
        *,
        use_slow_head: bool = False,
        pos_res_cap: float = 5.5,
        neg_res_cap: float = 7.0,
    ) -> dict[str, torch.Tensor]:
        hn = self.final_norm(h2)
        h_phys = hn[:, :, :N_PATHWAYS, :]  # (B, L, 5, d)
        h_thm = hn[:, :, N_PATHWAYS, :]  # (B, L, d)
        tc = temp_ctx.to(dtype=hn.dtype).clamp(-10.0, 10.0)
        cap = self.neural_logit_cap
        hw = self.horizon_weights.to(dtype=hn.dtype)

        # 1. Pure Frozen Source Base Head (`Head_0`) on `h2`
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
        logits_3h = prior_s_3h + 0.5 * p_neu_s.mean(dim=2) + 0.5 * g_neu_s

        # 3. Zero-Init Gated Cross-Pathway Bilinear + SwiGLU Slow Interaction Block
        ple_c = basis_dict["ple_centered"].to(dtype=hn.dtype)  # (B, L, 65, 8)
        bsz, seq_len, n_f, _ = ple_c.shape
        ple_enc = torch.einsum("blfn,fnk->blfk", ple_c, self.slow_int_ple_proj.to(dtype=hn.dtype)).reshape(
            bsz, seq_len, n_f * self.spline_k
        )
        x_as = basis_dict["x_asinh"].to(dtype=hn.dtype)
        p_neu_0_w = (p_neu_0 * hw[None, None, None, :]).sum(dim=-1)  # (B, L, 5)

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

        # Explicit Cross-Pathway × Theorem × Regime Quadratic Bilinear Term
        x_reg = x_as.index_select(2, self.regime_pair_idx)  # (B, L, 10)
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

        # Strictly Monotone Conjunction Branch (cannot spike on calm safe steps; exact 0.0 at Shot #1!)
        x_signed_mono = x_as * self.mono_signs_v6.to(dtype=hn.dtype)[None, None, :]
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

        sr_clamped = self._asym_smooth_clamp(
            delta_swiglu + delta_pair + delta_mono, neg_cap=neg_res_cap, pos_cap=pos_res_cap
        )
        out_scale = self.slow_out_scale.to(dtype=hn.dtype)
        logits_3h = (logits_3h + sr_clamped) * out_scale + self.slow_logit_bias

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
            "thm_contrib": thm_s,
        }


# ---------------------------------------------------------------------------
# Unified `PhysTTv6Net` (Exact Frozen Foundation Parity with `PhysTTv5Net`)
# ---------------------------------------------------------------------------


class PhysTTv6Net(PhysTTv5Net):
    """`PhysTT-v6` network: bit-identical frozen Stage-A `W_0` + `r_b2: 6->24` + `PhysV6AdditiveHead`."""

    def __init__(self, cfg: PhysTTv6Config) -> None:
        nn.Module.__init__(self)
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
        self.intra_engine = HighGainIntraShotEngine(cfg)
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
        self.head: PhysV6AdditiveHead = PhysV6AdditiveHead(cfg)
        self._alibi_base_cache: dict[tuple[int, str], torch.Tensor] = {}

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
        for name, p in groups["slow_head"]:
            # `slow_out_scale` is calibrated strictly post-hoc on OOF safe peaks (never gradient-trained)
            if name.endswith("slow_out_scale"):
                p.requires_grad_(False)
                continue
            p.requires_grad_(train_head)
            if train_head:
                trainable.append(p)
        return trainable

    def load_foundation_compatible_state(self, state_dict: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        """Load either a native `v6` state dict OR a `v5b` Stage-A foundation state dict cleanly.

        Strictly guarantees ZERO missing or mismatched `frozen_backbone` parameters!
        """
        cur_sd = self.state_dict()
        frozen_names = {n for n, _ in self.parameter_groups()["frozen_backbone"]}
        filtered: dict[str, torch.Tensor] = {}
        skipped_slow: list[str] = []
        for k, v in state_dict.items():
            if k in cur_sd and tuple(cur_sd[k].shape) == tuple(v.shape):
                filtered[k] = v
            else:
                if k in frozen_names:
                    raise RuntimeError(
                        f"Frozen backbone key {k!r} shape mismatch: ckpt={tuple(v.shape)} vs net={tuple(cur_sd[k].shape)}"
                    )
                skipped_slow.append(k)
        incompatible = self.load_state_dict(filtered, strict=False)
        missing_frozen = [k for k in incompatible.missing_keys if k in frozen_names]
        if missing_frozen:
            raise RuntimeError(f"Missing frozen backbone keys when loading checkpoint: {missing_frozen}")
        return {
            "loaded_keys": len(filtered),
            "skipped_slow_keys": skipped_slow,
            "missing_slow_keys": list(incompatible.missing_keys),
        }


# ---------------------------------------------------------------------------
# Vectorized Shot-Level MIL Helpers & `OpTPR@15%FPR` Utility
# ---------------------------------------------------------------------------


def _segment_log_mean_exp(
    z: torch.Tensor,
    seg_ids: torch.Tensor,
    n_segs: int,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable length-invariant `LogMeanExp_beta` per shot segment (zero Python loops!).

    Returns `(lme_vals, seg_counts)` of shape `(n_segs,)`.
    """
    dev = z.device
    zf = z.float()
    b = max(0.25, float(beta))
    zb = zf * b

    seg_counts = torch.zeros((n_segs,), device=dev, dtype=torch.float32)
    seg_counts.index_add_(0, seg_ids, torch.ones_like(zf))

    seg_max = torch.full((n_segs,), -1e9, device=dev, dtype=torch.float32)
    seg_max.scatter_reduce_(0, seg_ids, zb.detach(), reduce="amax", include_self=True)
    seg_max = torch.where(seg_counts > 0.0, seg_max, torch.zeros_like(seg_max))

    exp_s = torch.exp((zb - seg_max[seg_ids]).clamp(-40.0, 20.0))
    seg_sum = torch.zeros((n_segs,), device=dev, dtype=torch.float32)
    seg_sum.index_add_(0, seg_ids, exp_s)
    mean_exp = seg_sum / seg_counts.clamp_min(1.0)
    lme = (seg_max + torch.log(mean_exp.clamp_min(1e-9))) / b
    return lme, seg_counts


def _compute_tpr_at_fpr_np(y_true: np.ndarray, scores: np.ndarray, alpha: float = 0.15) -> float:
    """Exact empirical `TPR @ alpha FPR` on shot peaks."""
    y_b = np.asarray(y_true, dtype=bool)
    sc = np.asarray(scores, dtype=np.float64)
    pos = sc[y_b]
    neg = sc[~y_b]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    thr = float(np.quantile(neg, float(np.clip(1.0 - alpha, 0.0, 1.0))))
    return float(np.mean(pos > thr))


# ---------------------------------------------------------------------------
# Strictly Out-Of-Fold Scorer (`PhysTTv6OOFScorer`)
# ---------------------------------------------------------------------------


class PhysTTv6OOFScorer(PhysTTv5OOFScorer):
    """Strictly Out-Of-Fold GPU-batched scorer for `T6_smooth_oof_logit_pid.recalibrate()`."""

    def __init__(self, model: PhysTTv6Model) -> None:
        super().__init__(model)


# ---------------------------------------------------------------------------
# Unified Online Model Wrapper: `PhysTTv6Model`
# ---------------------------------------------------------------------------


class PhysTTv6Model(PhysTTv5Model):
    """`PhysTT-v6` SOTA Interpretable Fast-Slow Physics Transformer."""

    def __init__(
        self,
        config: PhysTTv6Config | None = None,
        *,
        device_spec: Any | None = None,
        ablation_mode: str | None = None,
    ) -> None:
        if config is not None:
            cfg = copy.deepcopy(config)
        elif ablation_mode is not None:
            cfg = PhysTTv6Config.for_ablation(ablation_mode)
        else:
            cfg = PhysTTv6Config()

        if device_spec is not None and hasattr(device_spec, "timely_deadline_ms"):
            d_ms = float(device_spec.timely_deadline_ms)
            cfg.deadline_ms = d_ms
            cfg.east_fls_min_ms = max(5.0, d_ms + 5.0)

        self.cfg: PhysTTv6Config = cfg
        self.arch_name = "phystt_v6"
        self.device_spec = device_spec
        self.device = _resolve_device(cfg.device)
        self._compat_cfg = cfg.to_fast_slow_compat_cfg()

        self._seed_all(int(cfg.seed))
        self.net: PhysTTv6Net = PhysTTv6Net(cfg).to(self.device)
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
        self._cached_src_h1: tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, np.ndarray, np.ndarray] | None = (
            None
        )
        self._v0_safe_peaks: list[float] = []
        self._v0_dc_shift: float = 0.0
        self._init_slow_anchor_weights: dict[str, torch.Tensor] | None = None
        self._live_oof_deltas: deque[float] = deque(maxlen=max(8, int(cfg.live_oof_offset_window)))
        self._live_oof_era_ver: int = 0

    def make_oof_scorer(self) -> PhysTTv6OOFScorer:
        return PhysTTv6OOFScorer(self)

    def _source_peak_spread(self) -> float:
        """Reference upper spread `q85 - q50` of source safe-shot peaks (0 target data!)."""
        peaks = np.asarray(self.source_normal_peaks_, dtype=np.float64)
        if len(peaks) >= 4:
            sp = float(np.quantile(peaks, 0.85) - np.quantile(peaks, 0.50))
            if math.isfinite(sp) and sp >= 0.35:
                return float(np.clip(sp, 0.50, 3.00))
        return 1.25

    def _source_peak_quantile(self, q: float) -> float:
        """Reference quantile of source safe-shot peaks (0 target data!)."""
        peaks = np.asarray(self.source_normal_peaks_, dtype=np.float64)
        if len(peaks) >= 4:
            val = float(np.quantile(peaks, float(np.clip(q, 0.05, 0.98))))
            if math.isfinite(val):
                return float(np.clip(val, -2.0, 4.0))
        return 1.10

    def score_shot(
        self,
        shot_data: Any,
        *,
        ip_band: str | None = None,
        state_gate: np.ndarray | None = None,
        tau_watch: float | None = None,
        compute_shap: bool = False,
        return_attn: bool = False,
    ) -> PhysTTv6RiskOutput:
        """Strictly causal scoring: exact `v5c` L2 at `v == 0`, tempered post-refit L2 at `v >= 1`."""
        cfg = self.cfg
        if self._version > 0 and cfg.use_fast_intra and cfg.use_slow_inter:
            c_sc = float(cfg.fast_v6_post_refit_cons_scale)
            orig_p, orig_t, orig_ref = cfg.fast_pcons_w, cfg.fast_tcons_w, cfg.fast_prefix_ref_r
            cfg.fast_pcons_w = orig_p * c_sc
            cfg.fast_tcons_w = orig_t * c_sc
            cfg.fast_prefix_ref_r = float(cfg.fast_v6_post_refit_prefix_ref_r)
            try:
                return super().score_shot(
                    shot_data,
                    ip_band=ip_band,
                    state_gate=state_gate,
                    tau_watch=tau_watch,
                    compute_shap=compute_shap,
                    return_attn=return_attn,
                )
            finally:
                cfg.fast_pcons_w = orig_p
                cfg.fast_tcons_w = orig_t
                cfg.fast_prefix_ref_r = orig_ref
        return super().score_shot(
            shot_data,
            ip_band=ip_band,
            state_gate=state_gate,
            tau_watch=tau_watch,
            compute_shap=compute_shap,
            return_attn=return_attn,
        )

    def reveal_and_update(
        self,
        shot_data: Any,
        *,
        is_disrupt: bool,
        down_time: float | None = None,
        risk_out: Any | None = None,
        outcome_kind: str | None = None,
        alarm_idx: int | None = None,
        shot_id: int | None = None,
        rank: int | None = None,
        ip_band: str | None = None,
        era: str = "E_online",
    ) -> dict[str, Any]:
        """Post-shot causal reveal with era-aware upper-tail `live_vs_oof` alignment for `T6`."""
        prev_ver = int(self._version)
        if (
            (not is_disrupt)
            and self.cfg.use_fast_intra
            and self.cfg.use_slow_inter
            and risk_out is not None
            and getattr(risk_out, "slow_total_logit", None) is not None
            and len(risk_out.total_logit) >= 2
        ):
            era_cur = 1 if prev_ver > 0 else 0
            if era_cur != self._live_oof_era_ver:
                self._live_oof_deltas.clear()
                self._live_oof_era_ver = era_cur
            z_live = np.asarray(risk_out.total_logit, dtype=np.float64)
            z_slow = np.asarray(risk_out.slow_total_logit, dtype=np.float64)
            pk_live = float(np.max(np.minimum(z_live[:-1], z_live[1:])))
            pk_slow = float(np.max(np.minimum(z_slow[:-1], z_slow[1:])))
            if math.isfinite(pk_live) and math.isfinite(pk_slow):
                self._live_oof_deltas.append(float(np.clip(pk_live - pk_slow, -4.0, 4.0)))

        res = super().reveal_and_update(
            shot_data,
            is_disrupt=is_disrupt,
            down_time=down_time,
            risk_out=risk_out,
            outcome_kind=outcome_kind,
            alarm_idx=alarm_idx,
            shot_id=shot_id,
            rank=rank,
            ip_band=ip_band,
            era=era,
        )

        # Reset stale v0 live-vs-slow delta buffer when transitioning v0 -> v1!
        if prev_ver == 0 and int(self._version) > 0:
            self._live_oof_deltas.clear()
            self._live_oof_era_ver = 1
            self._live_vs_oof_offset_ema = 0.0
        elif self.cfg.use_fast_intra and self.cfg.use_slow_inter and len(self._live_oof_deltas) >= 1:
            arr_d = np.asarray(self._live_oof_deltas, dtype=np.float64)
            q_lo = float(np.clip(self.cfg.live_oof_offset_quantile, 0.50, 0.90))
            n_d = len(arr_d)
            shrink = float(n_d) / float(n_d + 2.0)
            self._live_vs_oof_offset_ema = float(np.clip(shrink * float(np.quantile(arr_d, q_lo)), -4.0, 4.0))
            res["live_vs_oof_offset_ema"] = self._live_vs_oof_offset_ema
        return res

    def _capture_init_slow_anchors(self, slow_state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Build L2 anchor state: zero-init output layers anchored to `0`, Kaiming layers anchored to init!"""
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

    # ------------------------------------------------------------------
    # Unlock 2: Shot-Grouped MIL Peak-Margin + Window BCE Refit on Cached H1
    # ------------------------------------------------------------------

    def _fit_slow_mil_on_h1(
        self,
        h1_tr: torch.Tensor,
        ple_tr: torch.Tensor,
        xas_tr: torch.Tensor,
        tc_tr: torch.Tensor,
        y3_tr: torch.Tensor,
        w3_tr: torch.Tensor,
        shot_groups: Sequence[tuple[np.ndarray, bool, float]],  # (win_indices, is_disrupt, shot_weight)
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
        # Ensure scale/bias start unscaled during gradient fitting (calibrated cleanly post-hoc on OOF!)
        with torch.no_grad():
            self.net.head.slow_out_scale.fill_(1.0)
        self.net.head.set_slow_dropout(float(sched["dropout"]))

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
        n_pos_s = len(pos_shots)
        n_neg_s = len(neg_shots)
        spb = max(8, int(cfg.refit_shots_per_batch))
        n_batches = max(1, math.ceil((n_pos_s + n_neg_s) / float(spb)))

        rng = np.random.default_rng(int(cfg.seed) + int(seed_offset))
        torch.manual_seed(int(cfg.seed) + int(seed_offset))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(cfg.seed) + int(seed_offset))
        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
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

        for _ in range(epochs):
            pos_perm = rng.permutation(n_pos_s) if n_pos_s > 0 else np.empty(0, dtype=np.int64)
            neg_perm = rng.permutation(n_neg_s) if n_neg_s > 0 else np.empty(0, dtype=np.int64)
            src_perm = rng.permutation(len(src_indices)) if len(src_indices) > 0 else np.empty(0, dtype=np.int64)

            for b_i in range(n_batches):
                # Stratified shot-grouped minibatch (ensuring rich pos + neg shot pairs in EVERY batch!)
                if n_pos_s > 0:
                    p_lo = (b_i * n_pos_s) // n_batches
                    p_hi = ((b_i + 1) * n_pos_s) // n_batches
                    p_sel = pos_perm[p_lo:p_hi]
                    if len(p_sel) < min(6, n_pos_s):
                        p_sel = rng.choice(n_pos_s, size=min(6, n_pos_s), replace=False)
                else:
                    p_sel = np.empty(0, dtype=np.int64)

                if n_neg_s > 0:
                    n_lo = (b_i * n_neg_s) // n_batches
                    n_hi = ((b_i + 1) * n_neg_s) // n_batches
                    n_sel = neg_perm[n_lo:n_hi]
                    if len(n_sel) < min(10, n_neg_s):
                        n_sel = rng.choice(n_neg_s, size=min(10, n_neg_s), replace=False)
                else:
                    n_sel = np.empty(0, dtype=np.int64)

                idx_parts: list[np.ndarray] = []
                seg_parts: list[np.ndarray] = []
                shot_is_pos_l: list[bool] = []
                shot_w_l: list[float] = []
                seg_cur = 0

                for pi in p_sel:
                    w_arr, sw = pos_shots[int(pi)]
                    idx_parts.append(w_arr)
                    seg_parts.append(np.full(len(w_arr), seg_cur, dtype=np.int64))
                    shot_is_pos_l.append(True)
                    shot_w_l.append(float(sw))
                    seg_cur += 1

                for ni in n_sel:
                    w_arr, sw = neg_shots[int(ni)]
                    idx_parts.append(w_arr)
                    seg_parts.append(np.full(len(w_arr), seg_cur, dtype=np.int64))
                    shot_is_pos_l.append(False)
                    shot_w_l.append(float(sw))
                    seg_cur += 1

                if len(src_indices) > 0:
                    s_lo = (b_i * len(src_indices)) // n_batches
                    s_hi = ((b_i + 1) * len(src_indices)) // n_batches
                    if s_hi > s_lo:
                        s_arr = src_indices[src_perm[s_lo:s_hi]]
                        idx_parts.append(s_arr)
                        seg_parts.append(np.full(len(s_arr), -1, dtype=np.int64))

                if not idx_parts:
                    continue

                b_idx = torch.from_numpy(np.concatenate(idx_parts, axis=0)).to(self.device)
                b_seg = torch.from_numpy(np.concatenate(seg_parts, axis=0)).to(self.device)
                n_pos_b = len(p_sel)
                n_neg_b = len(n_sel)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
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

                    # 1. Calibrated Multi-Horizon Window BCE
                    logits_last = out["logits_3h"][:, -1, :].float().clamp(-clip_v, clip_v)
                    y3_b = y3_tr[b_idx].float()
                    w3_b = w3_tr[b_idx].float()
                    bce_3h = F.binary_cross_entropy_with_logits(logits_last / refit_temp, y3_b, reduction="none")
                    loss = (bce_3h * w3_b * hw[None, :]).sum() / (w3_b * hw[None, :]).sum().clamp_min(1e-6)

                    # 2. Shot-Level MIL Peak-Margin Ranking + Shot-Level MIL BCE
                    if n_pos_b >= 2 and n_neg_b >= 2 and (w_mil_rank > 0.0 or w_mil_bce > 0.0):
                        z_win = out["total_logit"][:, -1].float().clamp(-clip_v, clip_v)

                        # Positive shots: LogMeanExp over timely positive windows (y_3h[:, 0] >= 0.5)
                        pos_win_m = (b_seg >= 0) & (b_seg < n_pos_b) & (y3_b[:, 0] >= 0.5)
                        neg_win_m = b_seg >= n_pos_b

                        if bool(pos_win_m.any().item()) and bool(neg_win_m.any().item()):
                            s_pos_all, c_pos = _segment_log_mean_exp(
                                z_win[pos_win_m], b_seg[pos_win_m], n_pos_b, beta=beta_pos
                            )
                            s_neg_all, c_neg = _segment_log_mean_exp(
                                z_win[neg_win_m], b_seg[neg_win_m] - n_pos_b, n_neg_b, beta=beta_neg
                            )
                            vp = c_pos > 0.0
                            vn = c_neg > 0.0
                            if int(vp.sum().item()) >= 2 and int(vn.sum().item()) >= 2:
                                sw_t = torch.tensor(shot_w_l, device=self.device, dtype=torch.float32)
                                s_pos = s_pos_all[vp]
                                w_pos = sw_t[:n_pos_b][vp]
                                w_pos = w_pos / w_pos.mean().clamp_min(1e-6)

                                s_neg = s_neg_all[vn]
                                w_neg = sw_t[n_pos_b : n_pos_b + n_neg_b][vn]
                                w_neg = w_neg / w_neg.mean().clamp_min(1e-6)

                                if w_mil_rank > 0.0:
                                    # All-pairs weighted MIL peak margin
                                    diff_all = s_pos[:, None] - s_neg[None, :]
                                    w_pair_all = w_pos[:, None] * w_neg[None, :]
                                    loss_rank_all = (
                                        F.softplus((mil_margin - diff_all) / mil_temp) * w_pair_all
                                    ).sum() / w_pair_all.sum().clamp_min(1e-6)

                                    # Top-decile / hardest-safe-peak MIL margin (directly optimizes pAUC10 & TPR@15%!)
                                    k_hard = max(2, min(len(s_neg), math.ceil(len(s_neg) * hn_frac)))
                                    hard_idx = torch.topk(s_neg, k=k_hard, largest=True).indices
                                    s_neg_h = s_neg[hard_idx]
                                    w_neg_h = w_neg[hard_idx]
                                    diff_h = s_pos[:, None] - s_neg_h[None, :]
                                    w_pair_h = w_pos[:, None] * w_neg_h[None, :]
                                    loss_rank_hard = (
                                        F.softplus((mil_margin - diff_h) / mil_temp) * w_pair_h
                                    ).sum() / w_pair_h.sum().clamp_min(1e-6)

                                    loss = loss + w_mil_rank * (0.65 * loss_rank_hard + 0.35 * loss_rank_all)

                                if w_mil_bce > 0.0:
                                    bce_p = (
                                        F.binary_cross_entropy_with_logits(
                                            s_pos / mil_temp, torch.ones_like(s_pos), reduction="none"
                                        )
                                        * w_pos
                                    ).sum() / w_pos.sum().clamp_min(1e-6)
                                    bce_n = (
                                        F.binary_cross_entropy_with_logits(
                                            s_neg / mil_temp, torch.zeros_like(s_neg), reduction="none"
                                        )
                                        * w_neg
                                    ).sum() / w_neg.sum().clamp_min(1e-6)
                                    loss = loss + w_mil_bce * (0.5 * bce_p + 0.5 * bce_n)

                    # 3. Log-Capacity Annealed L2 Anchor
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
                if train_head:
                    with torch.no_grad():
                        self.net.head.slow_mono_conj_w2.clamp_min_(0.0)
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
        fresh = PhysTTv6Net(cfg).to(self.device)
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

        sched = phystt_v6_rsi_schedule(self.memory.n_target_total, cfg)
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

        # R0_east_only negative control path (delegates cleanly to v5 logic with PhysTTv6Net!)
        if not cfg.use_jtext_core:
            return super()._consolidated_rsi_refit(current_rank)

        # --- True-Transfer Cached-H1 Block-2 Nested Slow LoRA + SlowInteractionBlock + MIL Refit ---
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

        cx_parts: list[np.ndarray] = []
        cand_spans: list[tuple[int, int, int, str, str, int]] = []
        ch1_all = cple_all = cxas_all = ctc_all = None
        if cfg.use_two_pass_hard_neg:
            cfm_parts: list[np.ndarray] = []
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
        anchor_state = self._capture_init_slow_anchors(cur_slow_state)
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
        sc_cand_all: np.ndarray | None = None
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
            for clo, chi, _, _, _, csid in cand_spans:
                cand_span_by_sid[csid] = (clo, chi)

        # Strictly Out-Of-Fold baseline `u_cur` (0.50*AUC + 0.35*pAUC10 + 0.15*OpTPR@15%FPR)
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
                if (
                    cur_oof_cand is not None
                    and cb_idx
                    and ch1_all is not None
                    and cple_all is not None
                    and cxas_all is not None
                    and ctc_all is not None
                ):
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
            if cur_oof_cand is not None and sc_cand_all is not None:
                cur_oof_cand[:] = sc_cand_all

        def _shot_peak_oof_metrics(
            win_preds: np.ndarray, cand_preds: np.ndarray | None
        ) -> tuple[float, float, float, float]:
            sy_l: list[int] = []
            sp_l: list[float] = []
            for lo, hi, _, rec_s, _ in shot_spans:
                if hi <= lo:
                    continue
                if rec_s.is_disrupt:
                    pos_m = rec_s.y_bin[: hi - lo] >= 0.5 if len(rec_s.y_bin) == (hi - lo) else (yb_tgt[lo:hi] >= 0.5)
                    pk_s = float(np.max(win_preds[lo:hi][pos_m])) if np.any(pos_m) else float(np.max(win_preds[lo:hi]))
                else:
                    pk_s = float(np.max(win_preds[lo:hi]))
                    if cand_preds is not None and rec_s.shot_id in cand_span_by_sid:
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
                s_tpr15 = _compute_tpr_at_fpr_np(sy_a, sp_a, 0.15)
                util = 0.50 * s_auc + 0.35 * s_p10 + 0.15 * s_tpr15
                return s_auc, s_p10, s_tpr15, util
            return 0.5, 0.0, 0.0, 0.25

        has_both_classes = len(np.unique(yb_tgt >= 0.5)) >= 2
        _cur_shot_auc, cur_shot_p10, _cur_tpr15, u_cur = _shot_peak_oof_metrics(cur_oof_preds, cur_oof_cand)

        def _build_fold_mil_tensors(
            exclude_fold: int | None,
        ) -> tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            list[tuple[np.ndarray, bool, float]],
            np.ndarray,
        ]:
            tr_mask = np.ones(len(X_tgt), dtype=bool)
            if exclude_fold is not None:
                for lo, hi, s_fk, _, _ in shot_spans:
                    if s_fk == exclude_fold:
                        tr_mask[lo:hi] = False

            tr_idx_np = np.flatnonzero(tr_mask)
            # Map original tgt row -> local row in tr_idx_np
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

            # Attach per-shot top-K hardest candidate negative windows directly to each safe shot for MIL!
            fp_mult = float(cfg.rsi_fp_shot_mult)
            lo_mult = float(cfg.rsi_low_ip_neg_mult)
            k_cand = max(0, int(cfg.rsi_mil_cand_top_k))
            cand_local_by_sid: dict[int, np.ndarray] = {}
            cur_offset = len(tr_idx_np)

            if (
                cfg.use_two_pass_hard_neg
                and k_cand > 0
                and ch1_all is not None
                and cple_all is not None
                and cxas_all is not None
                and ctc_all is not None
                and sc_cand_all is not None
            ):
                sel_c_global: list[np.ndarray] = []
                sel_c_mults: list[np.ndarray] = []
                for _, _, fk, rec_s, _ in shot_spans:
                    if rec_s.is_disrupt or (exclude_fold is not None and fk == exclude_fold):
                        continue
                    if rec_s.shot_id not in cand_span_by_sid:
                        continue
                    clo, chi = cand_span_by_sid[rec_s.shot_id]
                    if chi <= clo:
                        continue
                    sc_sub = sc_cand_all[clo:chi]
                    k_take = min(k_cand, len(sc_sub))
                    top_loc = np.argsort(sc_sub)[::-1][:k_take]
                    glob_idx = clo + top_loc
                    sel_c_global.append(glob_idx)
                    sm = (fp_mult if rec_s.outcome_kind == "FP" else 1.0) * (
                        lo_mult if rec_s.ip_band == "low" else 1.0
                    )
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

            # Build shot groups: (local_win_indices, is_disrupt, shot_weight)
            shot_groups: list[tuple[np.ndarray, bool, float]] = []
            for lo, hi, s_fk, rec_s, sw in shot_spans:
                if exclude_fold is not None and s_fk == exclude_fold:
                    continue
                if hi <= lo:
                    continue
                loc_main = orig_to_local[lo:hi]
                if (not rec_s.is_disrupt) and (rec_s.shot_id in cand_local_by_sid):
                    loc_all = np.concatenate([loc_main, cand_local_by_sid[rec_s.shot_id]], axis=0)
                else:
                    loc_all = loc_main
                s_weight = float(sw)
                if not rec_s.is_disrupt:
                    if rec_s.outcome_kind == "FP":
                        s_weight *= fp_mult
                    if rec_s.ip_band == "low":
                        s_weight *= lo_mult
                shot_groups.append((loc_all, bool(rec_s.is_disrupt), s_weight))

            src_local_idx = np.empty(0, dtype=np.int64)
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
                n_s_rows = int(h1_src.shape[0])
                src_local_idx = np.arange(cur_offset, cur_offset + n_s_rows, dtype=np.int64)
                cur_offset += n_s_rows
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
            h1_f, ple_f, xas_f, tc_f, y3_f, w3_f, sg_f, src_i_f = _build_fold_mil_tensors(exclude_fold=fk)
            st_f = self._fit_slow_mil_on_h1(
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
            if (
                new_oof_cand is not None
                and va_cidx_l
                and ch1_all is not None
                and cple_all is not None
                and cxas_all is not None
                and ctc_all is not None
            ):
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

        h1_all, ple_all, xas_all, tc_all, y3_all, w3_all, sg_all, src_i_all = _build_fold_mil_tensors(
            exclude_fold=None
        )
        cand_full_state = self._fit_slow_mil_on_h1(
            h1_all,
            ple_all,
            xas_all,
            tc_all,
            y3_all,
            w3_all,
            sg_all,
            src_i_all,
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
        new_shot_auc, new_shot_p10, new_shot_tpr15, u_new = _shot_peak_oof_metrics(oof_preds, new_oof_cand)
        oof_pauc = new_shot_p10

        min_cls = min(self.memory.n_target_d, self.memory.n_target_n)
        mix_alpha = float(min_cls) / float(min_cls + max(1.0, float(cfg.rsi_mix_half_shots)))

        def _blend_states(
            s_old: Mapping[str, torch.Tensor], s_new: Mapping[str, torch.Tensor], a: float
        ) -> dict[str, torch.Tensor]:
            out_s: dict[str, torch.Tensor] = {}
            for k in s_new:
                if k.endswith("slow_out_scale"):
                    out_s[k] = torch.ones_like(s_new[k])
                else:
                    out_s[k] = (1.0 - a) * s_old[k] + a * s_new[k]
            return out_s

        gate_tol = float(cfg.rsi_shot_gate_tol)
        p10_guard = float(cfg.rsi_shot_pauc_drop_tol)
        if (not cfg.use_rsi_accept_gate) or (
            (u_new >= u_cur - gate_tol) and (new_shot_p10 >= cur_shot_p10 - p10_guard)
        ):
            accepted = True
            blend_a = mix_alpha if self._version == 0 else float(np.clip(cfg.rsi_update_blend_alpha, 0.25, 1.0))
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

        # Strictly Causal OOF Safe-Peak Scale & Origin Alignment (matches `v=0..K` safe-peak spread!)
        oof_origin_shift = 0.0
        oof_scale_factor = 1.0
        if accepted and cfg.use_oof_origin_align and train_head and "head.slow_logit_bias" in final_state:
            oof_norm_peaks: list[float] = []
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
                    if (
                        rec_s.shot_id in cand_span_by_sid
                        and ch1_all is not None
                        and cple_all is not None
                        and cxas_all is not None
                        and ctc_all is not None
                    ):
                        clo, chi = cand_span_by_sid[rec_s.shot_id]
                        if chi > clo:
                            h1_c_l.append(ch1_all[clo:chi])
                            ple_c_l.append(cple_all[clo:chi])
                            xas_c_l.append(cxas_all[clo:chi])
                            tc_c_l.append(ctc_all[clo:chi])
                            nr += chi - clo
                    s_ranges.append((p_off, p_off + nr))
                    p_off += nr
                if h1_c_l:
                    # Evaluate with unscaled `slow_out_scale=1.0`, `slow_logit_bias` as-is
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
                pk_arr = np.asarray(oof_norm_peaks, dtype=np.float64)
                pk_med = float(np.median(pk_arr))
                q_align = float(np.clip(cfg.oof_align_quantile, 0.50, 0.95))
                if q_align > 0.52 and len(pk_arr) >= 6:
                    # Align exact upper-tail operating quantile (q85) to source reference q85 so pooled
                    # cross-version ROC (v=0..K) and pAUC10 stay tightly aligned at the 15% FPR boundary!
                    pk_ref_val = float(np.quantile(pk_arr, q_align)) - self._source_peak_quantile(q_align)
                else:
                    pk_ref_val = pk_med
                if cfg.use_oof_scale_align and len(pk_arr) >= 8 and "head.slow_out_scale" in final_state:
                    pk_spread = float(np.quantile(pk_arr, 0.85) - pk_med)
                    if pk_spread > 0.25:
                        raw_sc = self._source_peak_spread() / pk_spread
                        oof_scale_factor = float(
                            np.clip(raw_sc, float(cfg.oof_scale_min), float(cfg.oof_scale_max))
                        )
                oof_origin_shift = float(np.clip(pk_ref_val, -3.5, 3.5))
                final_state = dict(final_state)
                b0_full = final_state["head.slow_logit_bias"]
                if "head.slow_out_scale" in final_state:
                    final_state["head.slow_out_scale"] = torch.full_like(
                        final_state["head.slow_out_scale"], oof_scale_factor
                    )
                final_state["head.slow_logit_bias"] = (
                    b0_full * oof_scale_factor - oof_origin_shift * oof_scale_factor
                )
                scaled_oofs: list[dict[str, torch.Tensor]] = []
                for st_f in final_oof_states:
                    st_d = dict(st_f)
                    b0_f = st_d["head.slow_logit_bias"]
                    if "head.slow_out_scale" in st_d:
                        st_d["head.slow_out_scale"] = torch.full_like(
                            st_d["head.slow_out_scale"], oof_scale_factor
                        )
                    st_d["head.slow_logit_bias"] = b0_f * oof_scale_factor - oof_origin_shift * oof_scale_factor
                    scaled_oofs.append(st_d)
                final_oof_states = scaled_oofs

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
            "oof_shot_auc": float(new_shot_auc),
            "oof_pauc10": float(oof_pauc),
            "oof_tpr15": float(new_shot_tpr15),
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
            "oof_scale_factor": float(oof_scale_factor),
            "frozen_backbone_fingerprint": self.frozen_backbone_fingerprint(),
        }
        self._last_refit_telemetry = tel
        return tel

    # ------------------------------------------------------------------
    # Persistence & Clean Shot-0 Stream Cloning (Supports BOTH `v6` and `v5b` checkpoints!)
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": "phystt_v6",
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
        config: PhysTTv6Config | None = None,
        ablation_mode: str | None = None,
        config_overrides: Mapping[str, Any] | None = None,
        device_spec: Any | None = None,
    ) -> PhysTTv6Model:
        """Load a `PhysTT-v6` OR frozen `PhysTT-v5b` foundation checkpoint seamlessly."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        ckpt_arch = str(payload.get("arch", "phystt_v5"))
        is_v5_foundation = ckpt_arch != "phystt_v6"
        default_v6 = PhysTTv6Config().serialize()
        valid_keys = set(default_v6.keys())

        if config is not None:
            cfg = copy.deepcopy(config)
        else:
            if is_v5_foundation:
                # Preserve v6 slow-adapter / MIL defaults while inheriting Stage-A structural keys from v5b!
                raw_cfg = dict(default_v6)
                stage_a_keys = (
                    "n_features",
                    "n_spline_bins",
                    "d_model",
                    "n_heads",
                    "ffn_mult",
                    "window_len",
                    "conv_dilations",
                    "conv_kernel_size",
                    "fast_rank",
                    "decaf_prior_init",
                    "decaf_bias_cap",
                    "head_fls_weight",
                    "head_imm_weight",
                    "head_pre_weight",
                    "monotone_skip_scale",
                    "monotone_tail_scale",
                    "neural_logit_cap",
                    "temp_ctx_logit_cap",
                    "forecast_horizon_steps",
                    "deadline_ms",
                    "seed",
                )
                ckpt_cfg = dict(payload.get("cfg", {}))
                for k in stage_a_keys:
                    if k in ckpt_cfg and k in valid_keys:
                        raw_cfg[k] = ckpt_cfg[k]
            else:
                raw_cfg = {k: v for k, v in dict(payload["cfg"]).items() if k in valid_keys}

            if ablation_mode is not None:
                ab_cfg = PhysTTv6Config.for_ablation(ablation_mode).serialize()
                for k in (
                    "use_jtext_core",
                    "use_fast_intra",
                    "use_slow_inter",
                    "use_slow_lora",
                    "use_slow_head",
                    "use_rsi_warm_prior",
                ):
                    raw_cfg[k] = ab_cfg[k]
            cfg = PhysTTv6Config(**raw_cfg)

        if config_overrides:
            for k, v in config_overrides.items():
                if k in valid_keys:
                    setattr(cfg, k, v)

        model = cls(config=cfg, device_spec=device_spec)
        if cfg.use_jtext_core:
            model.net.load_foundation_compatible_state(payload["net_state_dict"])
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
    ) -> PhysTTv6Model:
        new_cfg = copy.deepcopy(self.cfg)
        if ablation_mode is not None:
            ab = PhysTTv6Config.for_ablation(ablation_mode)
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

        clone = PhysTTv6Model(
            config=new_cfg,
            device_spec=(self.device_spec if device_spec is None else device_spec),
        )
        if new_cfg.use_jtext_core:
            clone.net.load_foundation_compatible_state(self.net.extract_full_state_dict_cpu())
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
        clone._init_slow_anchor_weights = None
        return clone


def build_phystt_v6_model(
    *,
    config: PhysTTv6Config | None = None,
    ablation_mode: str | None = None,
    device_spec: Any | None = None,
) -> PhysTTv6Model:
    return PhysTTv6Model(config=config, ablation_mode=ablation_mode, device_spec=device_spec)


# 1-line drop-in compatibility aliases for `run_transformer_sota.py`
PhysTTConfig = PhysTTv6Config
PhysTTFastSlowModel = PhysTTv6Model
PhysTTNet = PhysTTv6Net
PhysTTOOFScorer = PhysTTv6OOFScorer
build_phystt_model = build_phystt_v6_model

__all__ = [
    "ABLATION_MODES",
    "BT_MASK_FEATURE_INDICES_V5",
    "CIII_MASK_FEATURE_INDICES_V5",
    "L2_Y_DIM",
    "MIR_MASK_FEATURE_INDICES_V5",
    "N_FEATURES_V5",
    "N_TEMP_CTX_DIM",
    "N_THEOREM_GROUPS",
    "N_TOKENS_V5",
    "N_UNIVERSAL_BINS",
    "PATHWAY_SIZES_V5",
    "REGIME_PAIR_FEATURE_INDICES_V6",
    "CausalMultiScaleStemV5",
    "DECAFGraphTransformerBlock",
    "HighGainIntraShotEngine",
    "PhysTTConfig",
    "PhysTTFastSlowModel",
    "PhysTTNet",
    "PhysTTOOFScorer",
    "PhysTTv5WarmPrior",
    "PhysTTv6Config",
    "PhysTTv6Model",
    "PhysTTv6Net",
    "PhysTTv6OOFScorer",
    "PhysTTv6RiskOutput",
    "PhysV6AdditiveHead",
    "UniversalTheoremTokenizer",
    "build_phystt_model",
    "build_phystt_v6_model",
    "compute_causal_temp_ctx_np",
    "compute_causal_temp_ctx_torch",
    "ensure_phys65_np",
    "phystt_v6_rsi_schedule",
]

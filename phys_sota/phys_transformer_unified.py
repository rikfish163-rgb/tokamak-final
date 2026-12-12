"""`PhysTT-WM-Unified` (v9): 6-Party Consensus Pure-Transformer Cross-Tokamak Disruption Predictor.

100% pure PyTorch neural architecture (ZERO GBDT / LightGBM / CatBoost / tree dependency) implementing
all 4 hardened clauses of `six_party_consensus_plan.md`:
  - **Clause A (Radical Subtraction & Bug Elimination)**:
      * Removes `v7` manual kernel, 3-branch `TriView`, `CausalMemoryCrossAttn`, `CausalRunningEFD`,
        synthetic-pulse Meta-TTT, extra bilinear gating, `MT-ACI`, historical K-Fold OOF, and M3
        output-side double counting of `group_scores`.
      * Fixes `unknown -> high` regime mismatch and `gate_ref_seq` stall bugs cleanly.
  - **Clause B (Intra-Shot World-Model Innovation — Multi-Horizon Heteroscedastic + `LCA-RLS`)**:
      * `MultiHorizonWorldModelHead` predicts 23-channel signed increments + diagonal `log_var`
        (and optional low-rank Woodbury factor `L_cov`, gated by J-TEXT leave-era validation)
        at fixed physical horizons `H in (5, 15, 40) ms` using origin-frozen scales & variances.
      * `LatentCoupledAnalyticRLS` (`LCA-RLS`): maintains a shot-local drift latent `delta_t in R^r`
        (`delta_0 = 0`, reset every shot) coupled via frozen source bases `(U, W)` with spectral norm
        `||U||_2 <= 1`:
          - Precursor gate reads strictly the **zero-drift reference innovation** (`delta = 0`) under
            the current slow snapshot so accumulated drift can never self-mask a real precursor.
          - Injects `U * clip_l2(delta_{t-1}, rho)` strictly **post-RMSNorm** into the WM branch only
            and feeds the unique risk head solely through a single read-only causal `[WM-RES]` token.
          - When the zero-drift precursor gate fires, enters/renews a `tau_hold` hold window that
            freezes RLS updates, disables negative calibration, and enforces the `delta=0` risk
            score as a strict lower bound (preventing `U*delta` or transient VDE dips from causing
            late alarms `<=30 ms`).
          - Performs closed-form heteroscedastic ridge RLS update after scoring; `delta_t` takes
            effect strictly on frame `t + 1`.
      * Also supports `intra_method="fast_lora"` for equal-budget J-TEXT source ablation vs `lca_rls`.
  - **Clause C (Unified Single-Backbone Sparse Interaction & Low-Rank Slow Evolution)**:
      * Fixed universal-knot PLE + monotone residual (`UniversalTheoremTokenizer`) + causal multi-scale
        summary (`[50, 200, 500, 1500] ms`) + 5-pathway causal Graph Transformer with zero-parameter
        exact `Entmax-1.5` attention (with `use_entmax15` switch for Gate-2 ablation) + unique risk head.
      * Frozen `Block-1` + single fixed `rank-4` slow LoRA in `Block-2` + lightweight L2-anchored
        monotone PLE slope delta (~520 params; forces `Block-1` cache invalidation if first-layer or
        tokenizer weights change). Supports `slow_adapt_site="first_layer_rank4"` for J-TEXT equal-budget
        ablation vs `"block2_lora_ple"`.
      * Truncated soft-tail `q80-q97` `pAUC10` pairwise ranking loss (downweighting extreme top-2%
        normal outliers + 25% global pairs, falling back to 100% global pairs if `<30` normals) with
        strictly `>deadline_ms` causal positive peaks + J-TEXT source logit distillation replay.
"""
from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn

try:
    from numba import njit as _njit
except ImportError:  # pragma: no cover
    _njit = None

from adaptive_transfer.data_io import IDX_MNM
from phys_sota.calibration_unified import (
    FORBIDS_HISTORICAL_KFOLD_OOF,
    ShotAlarmDecision,
    UnifiedCalibratorConfig,
    UnifiedTailPrequentialCalibrator,
    causal_persist_envelope,
    compute_adaptive_tail_block_split,
)
from phys_sota.physics_features import PATHWAY_NAMES
from phys_sota.physics_theorems import (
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
    PhysV5ShotData,
    ensure_phys65_np,
)
from phys_sota.world_model_unified import (
    DEFAULT_UNIFIED_HORIZONS_MS,
    DEFAULT_UNIFIED_STRIDE,
    N_WM_CHANNELS,
    MultiHorizonWMTargets,
    align_multihorizon_np_to_obs,
    align_multihorizon_tensor_to_obs,
)

N_PATHWAYS: int = len(PATHWAY_NAMES)
N_THEOREM_GROUPS: int = len(THEOREM_GROUP_NAMES)
N_TEMP_CTX_DIM: int = 24

UNIFIED_MODES: tuple[str, ...] = (
    "M0_frozen",
    "M1_intra_only",
    "M2_inter_only",
    "M3_full_unified",
)


# ---------------------------------------------------------------------------
# Self-Contained Pure-PyTorch Primitives (ZERO Transitive Tree/GBDT Imports!)
# ---------------------------------------------------------------------------


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_sq = x.float().pow(2).mean(dim=-1, keepdim=True)
        out = x.float() * torch.rsqrt(norm_sq + self.eps)
        return (out * self.weight.float()).to(dtype=x.dtype)


def build_alibi_slopes(n_heads: int) -> torch.Tensor:
    def _pow2_slopes(n: int) -> list[float]:
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3)))
        return [start * (start ** i) for i in range(n)]

    if math.log2(n_heads).is_integer():
        slopes = _pow2_slopes(n_heads)
    else:
        closest = 2 ** math.floor(math.log2(n_heads))
        slopes = _pow2_slopes(closest) + _pow2_slopes(2 * closest)[0::2][: n_heads - closest]
    return torch.tensor(slopes, dtype=torch.float32)


class SlowLoRALinear(nn.Module):
    """Frozen linear base + zero-initialized rank-r rsLoRA adapter."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int = 4,
        alpha: float = 8.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.rank = int(rank)
        self.scale = float(alpha) / math.sqrt(max(1.0, float(rank)))
        self.lora_A = nn.Parameter(torch.empty(self.rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, self.rank))
        self.reset_lora_parameters()

    def reset_lora_parameters(self) -> None:
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor, *, use_lora: bool = False) -> torch.Tensor:
        out = self.base(x)
        if use_lora and self.rank > 0:
            out = out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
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
    """Strictly causal fused-pooling `TempCtx (B, L, 24)` (`<= t` only)."""
    bsz, seq_len, _ = p_prior.shape
    if seq_len == 0:
        return torch.empty((bsz, 0, N_TEMP_CTX_DIM), dtype=p_prior.dtype, device=p_prior.device)

    S = torch.cat([p_prior.float(), g_prior.float().unsqueeze(-1)], dim=-1)
    d_lag = max(1, delta_steps)
    w_max = max(1, max_window_steps)
    w_s = max(1, short_mean_steps)
    w_l = max(w_s, long_mean_steps)

    cur = S
    if seq_len > d_lag:
        prev = torch.cat([S[:, :1, :].expand(bsz, d_lag, -1), S[:, :-d_lag, :]], dim=1)
    else:
        prev = S[:, :1, :].expand(bsz, seq_len, -1)
    delta_20 = cur - prev

    St = S.transpose(1, 2)
    if w_max == 1 or seq_len == 1:
        max_80 = cur
    else:
        max_80 = F.max_pool1d(F.pad(St, (w_max - 1, 0), mode="replicate"), kernel_size=w_max, stride=1).transpose(1, 2)

    if w_l == 1 or seq_len == 1:
        sust = torch.zeros_like(cur)
    else:
        mean_s = F.avg_pool1d(F.pad(St, (w_s - 1, 0), mode="replicate"), kernel_size=w_s, stride=1).transpose(1, 2)
        mean_l = F.avg_pool1d(F.pad(St, (w_l - 1, 0), mode="replicate"), kernel_size=w_l, stride=1).transpose(1, 2)
        sust = mean_s - mean_l

    return torch.cat([cur, delta_20, max_80, sust], dim=-1).to(dtype=p_prior.dtype)


class UniversalTheoremTokenizer(nn.Module):
    """Fixed universal-knot dimensionless spline + multi-scale `asinh` tokenizer (`phys65_v5`)."""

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
        self.pathway_idx_list: tuple[tuple[int, ...], ...] = tuple(PATHWAY_INDICES_V5[p] for p in PATHWAY_NAMES)
        self.theorem_group_idx_list: tuple[tuple[int, ...], ...] = tuple(
            THEOREM_GROUP_INDICES[g] for g in THEOREM_GROUP_NAMES
        )

        knots_1d = torch.tensor(UNIVERSAL_SPLINE_KNOTS, dtype=torch.float32)
        self.register_buffer("k_lo", knots_1d[:-1])
        self.register_buffer("k_widths", (knots_1d[1:] - knots_1d[:-1]).clamp_min(1e-3))
        self.register_buffer("ple_zero", ((-knots_1d[:-1]) / (knots_1d[1:] - knots_1d[:-1]).clamp_min(1e-3)).clamp(0.0, 1.0))

        mono_signs = torch.tensor(MONOTONE_CONSTRAINTS_V5, dtype=torch.float32)
        self.register_buffer("monotone_signs", mono_signs)
        self.register_buffer("monotone_active", (mono_signs != 0).to(torch.float32))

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
        self.pathway_perm_slices = tuple(p_slices)
        self.register_buffer("pathway_proj_mat", p_proj)
        self.register_buffer("pathway_mean_mat", p_mean)
        self.register_buffer("pathway_perm", torch.tensor(perm_list, dtype=torch.long))

        thm_proj = torch.zeros((N_FEATURES_V5, N_THEOREM_GROUPS), dtype=torch.float32)
        for g_idx, idxs in enumerate(self.theorem_group_idx_list):
            for fi in idxs:
                thm_proj[fi, g_idx] = 1.0
        self.register_buffer("thm_group_proj_mat", thm_proj)
        self.register_buffer("thm_tok_idx", torch.tensor(THEOREM_TOKEN_INDICES, dtype=torch.long))

        bin_profile = torch.linspace(0.35, 1.85, self.n_bins) * float(monotone_skip_scale)
        feat_boost = torch.ones((N_FEATURES_V5, 1), dtype=torch.float32)
        feat_boost[N_FEATURES_V5 - N_THEOREM_FEATURES :, :] = 1.25
        self.base_mono_raw = nn.Parameter(torch.log(torch.expm1((bin_profile[None, :] * feat_boost).clamp_min(1e-3))))
        tail_profile = torch.full((N_FEATURES_V5,), max(float(monotone_tail_scale), 1e-3), dtype=torch.float32)
        tail_profile[N_FEATURES_V5 - N_THEOREM_FEATURES :] *= 1.25
        self.base_tail_raw = nn.Parameter(torch.log(torch.expm1(tail_profile.clamp_min(1e-3))))

        self.pathway_nets = nn.ModuleList()
        self.pathway_rel_gates = nn.ModuleList()
        for d_p in PATHWAY_SIZES_V5:
            in_dim = d_p * (self.n_bins + 3)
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
        self, x: torch.Tensor, fault_masks: torch.Tensor | None = None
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
        ch_mask, fm = self.build_channel_health_mask(x, fault_masks)
        x_safe = torch.where(torch.isfinite(x), x, torch.zeros_like(x)).clamp(-10.0, 10.0)
        x_asinh = torch.asinh(x_safe) * ch_mask
        x_asinh_wide = torch.asinh(0.35 * x_safe) * ch_mask

        k_lo = self.k_lo.to(dtype=x.dtype)
        widths = self.k_widths.to(dtype=x.dtype)
        ple_zero = self.ple_zero.to(dtype=x.dtype)
        ple_raw = ((x_safe.unsqueeze(-1) - k_lo[None, None, None, :]) / widths[None, None, None, :]).clamp(0.0, 1.0)
        ple_centered = (ple_raw - ple_zero[None, None, None, :]) * ch_mask.unsqueeze(-1)

        n_act_sqrt = torch.sqrt(self.monotone_active.sum().clamp_min(1.0))
        signs = self.monotone_signs.to(dtype=x.dtype)
        active = self.monotone_active.to(dtype=x.dtype)

        p_mean_m = self.pathway_mean_mat.to(dtype=x.dtype)
        p_proj_m = self.pathway_proj_mat.to(dtype=x.dtype)

        s_path = torch.matmul(x_asinh * signs[None, None, :], p_mean_m)
        s_glob = s_path.mean(dim=-1)

        w_bin_0 = (F.softplus(self.base_mono_raw) * active[:, None]) / (n_act_sqrt * float(self.n_bins) * 0.55)
        w_tail_0 = (F.softplus(self.base_tail_raw) * active) / n_act_sqrt
        feat_c_0 = ((ple_centered * w_bin_0[None, None, :, :]).sum(dim=-1) + x_asinh * w_tail_0[None, None, :]) * signs[None, None, :]
        p_prior_0 = torch.matmul(feat_c_0, p_proj_m)
        g_prior_0 = p_prior_0.sum(dim=-1)

        if slow_mono_delta is not None:
            w_bin_s = (F.softplus(self.base_mono_raw + slow_mono_delta) * active[:, None]) / (n_act_sqrt * float(self.n_bins) * 0.55)
            feat_c_s = ((ple_centered * w_bin_s[None, None, :, :]).sum(dim=-1) + x_asinh * w_tail_0[None, None, :]) * signs[None, None, :]
            p_prior_s = torch.matmul(feat_c_s, p_proj_m)
            g_prior_s = p_prior_s.sum(dim=-1)
        else:
            p_prior_s, g_prior_s = p_prior_0, g_prior_0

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
        }

    def build_tokens(self, basis_dict: dict[str, torch.Tensor], temp_ctx: torch.Tensor) -> torch.Tensor:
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
        tokens: list[torch.Tensor] = []
        for p_idx, (lo, hi) in enumerate(self.pathway_perm_slices):
            fp = feat_perm[:, :, lo:hi, :]
            xp_in = fp.reshape(bsz, seq_len, (hi - lo) * (self.n_bins + 3))
            rel_p = fp[:, :, :, -1].mean(dim=-1, keepdim=True)
            tok = self.pathway_nets[p_idx](xp_in)
            rel_gate = rel_p * (0.5 + 0.5 * torch.sigmoid(self.pathway_rel_gates[p_idx](torch.cat([rel_p, fm], dim=-1))))
            tokens.append(tok * rel_gate + self.token_embed[p_idx][None, None, :])

        x_thm = x_as.index_select(2, self.thm_tok_idx).clamp(-8.0, 8.0)
        thm_in = torch.cat(
            [x_thm, p_0.clamp(-8.0, 8.0), g_0.clamp(-10.0, 10.0).unsqueeze(-1), temp_ctx.to(dtype=x_as.dtype).clamp(-10.0, 10.0), fm],
            dim=-1,
        )
        tokens.append(self.theorem_token_net(thm_in) + self.token_embed[N_PATHWAYS][None, None, :])
        return self.out_norm(torch.stack(tokens, dim=2))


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
        self.dilations = tuple(int(d) for d in dilations)
        self.kernel_size = int(kernel_size)
        self.in_norm = RMSNorm(d_model)
        self.dw_branches = nn.ModuleList(
            [
                nn.Conv1d(d_model, d_model, kernel_size=self.kernel_size, dilation=d, groups=d_model, bias=True)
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
        outs = [conv(F.pad(xc, ((self.kernel_size - 1) * d, 0), mode="replicate")) for conv, d in zip(self.dw_branches, self.dilations)]
        cat = torch.cat(outs, dim=1).transpose(1, 2).reshape(bsz, n_tok, seq_len, len(self.dilations) * dim)
        cat = cat.permute(0, 2, 1, 3).contiguous()
        fused = self.act(self.pw_fuse(cat))
        return self.out_norm(h0 + self.drop(fused * torch.sigmoid(self.gate_proj(x))))


# ---------------------------------------------------------------------------
# Zero-Parameter Exact Entmax-1.5 Sparse Attention Mapping (Peters et al. 2019)
# ---------------------------------------------------------------------------


class _Entmax15Function(torch.autograd.Function):
    """Exact differentiable 1.5-Entmax using Peters et al. (2019) closed-form Jacobian.

    Eliminates `SqrtBackward0` `0/0` singularities at support boundaries because backward uses
    `s = sqrt(p) = relu(z - tau*)` directly, whose denominator `sum(s) >= sqrt(sum(s^2)) = 1.0`
    is strictly bounded below by `1.0` for all finite inputs.
    """

    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, dim: int = -1, eps: float = 1e-9) -> torch.Tensor:
        d_norm = dim if dim >= 0 else logits.ndim + dim
        z = logits.float() * 0.5
        z = z - z.max(dim=d_norm, keepdim=True).values
        z_sorted, _ = torch.sort(z, dim=d_norm, descending=True)

        d = int(z.shape[d_norm])
        ks = torch.arange(1, d + 1, device=z.device, dtype=z.dtype)
        view_shape = [1] * z.ndim
        view_shape[d_norm] = d
        ks = ks.view(*view_shape)

        cumsum_z = torch.cumsum(z_sorted, dim=d_norm)
        cumsum_z2 = torch.cumsum(z_sorted * z_sorted, dim=d_norm)
        mean_k = cumsum_z / ks
        ss_k = (cumsum_z2 - ks * mean_k * mean_k).clamp_min(0.0)
        disc = (1.0 - ss_k).clamp_min(0.0)
        tau_k = mean_k - torch.sqrt(disc / ks)

        support = (z_sorted > tau_k).to(dtype=torch.long)
        k_star = support.sum(dim=d_norm, keepdim=True).clamp_min(1)
        tau_star = tau_k.gather(d_norm, k_star - 1)

        s = F.relu(z - tau_star)
        s_sq_sum = (s * s).sum(dim=d_norm, keepdim=True).clamp_min(eps)
        s = s / torch.sqrt(s_sq_sum)
        p = s * s
        ctx.save_for_backward(s)
        ctx.dim = d_norm
        return p.to(dtype=logits.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (s,) = ctx.saved_tensors
        dim = int(ctx.dim)
        g = grad_output.float()
        s_sum = s.sum(dim=dim, keepdim=True).clamp_min(1e-12)
        mean_g = (g * s).sum(dim=dim, keepdim=True) / s_sum
        grad_logits = s * (g - mean_g)
        return grad_logits.to(dtype=grad_output.dtype), None, None


def entmax15(logits: torch.Tensor, dim: int = -1, eps: float = 1e-9) -> torch.Tensor:
    """Exact differentiable 1.5-Entmax probability simplex mapping (ZERO extra hyperparameters).

    Solves `p_i = relu(z_i - tau)^2` with `sum_i p_i = 1` on scaled inputs `z = 0.5 * logits`
    using Peters et al. (2019) closed-form Jacobian (`sum(s) >= 1.0`, zero NaN boundary singularities).
    """
    return _Entmax15Function.apply(logits, int(dim), float(eps))


def causal_sliding_window_alibi_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slopes: torch.Tensor,
    window_len: int,
    *,
    scale: float,
    dropout_p: float = 0.0,
    training: bool = False,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Exact `O(L * W)` strictly causal sliding-window ALiBi attention (constant VRAM on long EAST shots).

    Mathematically identical to dense `L x L` `build_causal_alibi_bias` + SDPA (window outside
    `0 <= i - j < W` has exact zero attention weight), while chunking long shots (`L > 2048`)
    so even 60s+ EAST discharges (`L > 12,000`) consume < 40 MB VRAM.
    """
    _bn, _nh, seq_len, _hd = q.shape
    w = min(int(max(1, window_len)), seq_len)
    if seq_len <= 1 or w <= 1:
        return v

    dists = torch.arange(w - 1, -1, -1, device=q.device, dtype=torch.float32)
    dists_l = dists.to(torch.long)
    alibi_w = (-slopes.to(device=q.device, dtype=torch.float32)[:, None] * dists[None, :])[None, :, None, :].to(
        dtype=q.dtype
    )

    k_pad = F.pad(k, (0, 0, w - 1, 0))
    v_pad = F.pad(v, (0, 0, w - 1, 0))

    def _run_slice(q_s: torch.Tensor, k_p: torch.Tensor, v_p: torch.Tensor, pos_offset: int) -> torch.Tensor:
        s_len = int(q_s.shape[2])
        k_win = k_p.unfold(2, w, 1)  # (BN, H, s_len, hd, w)
        v_win = v_p.unfold(2, w, 1)
        scores = torch.einsum("bhld,bhldw->bhlw", q_s, k_win) * float(scale) + alibi_w
        if pos_offset < w - 1:
            pos_idx = torch.arange(pos_offset, pos_offset + s_len, device=q_s.device)
            valid_w = pos_idx[:, None] >= dists_l[None, :]
            scores = scores.masked_fill(~valid_w[None, None, :, :], -1e9)
        attn = F.softmax(scores, dim=-1)
        if training and dropout_p > 0.0:
            attn = F.dropout(attn, p=dropout_p, training=True)
        return torch.einsum("bhlw,bhldw->bhld", attn, v_win)

    if seq_len <= 2 * int(chunk_size):
        return _run_slice(q, k_pad, v_pad, 0)

    outs: list[torch.Tensor] = []
    cs = max(64, int(chunk_size))
    for c0 in range(0, seq_len, cs):
        c1 = min(seq_len, c0 + cs)
        outs.append(
            _run_slice(
                q[:, :, c0:c1, :],
                k_pad[:, :, c0 : c1 + w - 1, :],
                v_pad[:, :, c0 : c1 + w - 1, :],
                c0,
            )
        )
    return torch.cat(outs, dim=2)


def build_causal_alibi_bias(seq_len: int, slopes: torch.Tensor, window_len: int, device: torch.device) -> torch.Tensor:
    """Strictly causal sliding-window ALiBi attention bias of shape `(1, H, L, L)`."""
    idx = torch.arange(seq_len, device=device)
    dist = idx[:, None] - idx[None, :]  # >= 0 for causal j <= i
    valid = (dist >= 0) & (dist < int(max(1, window_len)))
    bias = -slopes.to(device=device, dtype=torch.float32)[:, None, None] * dist.clamp_min(0).to(torch.float32)[None, :, :]
    neg_inf = torch.tensor(-1e9, device=device, dtype=torch.float32)
    bias = torch.where(valid[None, :, :], bias, neg_inf)
    return bias.unsqueeze(0)


# ---------------------------------------------------------------------------
# Configuration & Outputs (<= 9 New Source-Locked Hyperparameters Total!)
# ---------------------------------------------------------------------------


@dataclass
class PhysTTUnifiedConfig:
    """Unified 6-party consensus configuration.

    Total new tunable degrees of freedom locked strictly on J-TEXT source leave-era validation:
      - Clause B (<= 3): `rls_ridge_lambda`, `precursor_gate_z`, `hold_window_steps`
      - Clause C (<= 4): `slow_lr`, `slow_lora_l2`, `slow_distill_weight`, `slow_refit_steps`
      - Clause D (2):    `cal_window_w`, `cal_aci_gamma`
    All architecture switches (`use_entmax15`, `intra_method`, `slow_adapt_site`, `use_lowrank_cov`)
    are selected strictly via J-TEXT leave-era equal-budget ablation (ZERO EAST tuning!).
    """

    # Backbone dimensions (compact single-backbone, no TriView bloat)
    d_model: int = 64
    n_heads: int = 4
    ffn_mult: float = 2.0
    window_len: int = 32
    dropout: float = 0.20
    horizons_ms: tuple[int, ...] = DEFAULT_UNIFIED_HORIZONS_MS
    stride: int = DEFAULT_UNIFIED_STRIDE
    multiscale_summary_ms: tuple[int, ...] = (50, 200, 500, 1500)

    # Clause C architecture switches (J-TEXT leave-era selection only)
    use_entmax15: bool = True
    slow_adapt_site: Literal["block2_lora_ple", "first_layer_rank4"] = "block2_lora_ple"
    slow_lora_rank: int = 4
    slow_lora_alpha: float = 8.0
    use_ple_slope_adapt: bool = True

    # Clause B intra-shot world model & LCA-RLS (<= 3 source-locked hyperparameters)
    intra_method: Literal["lca_rls", "fast_lora", "none"] = "lca_rls"
    use_lowrank_cov: bool = False
    cov_rank: int = 4
    rls_latent_dim: int = 8
    rls_ridge_lambda: float = 2.0        # B-param #1
    precursor_gate_z: float = 2.20       # B-param #2
    hold_window_steps: int = 10          # B-param #3 (50 ms at stride=5)
    rls_forgetting: float = 0.96         # fixed mild forgetting (effective ~25 steps = 125 ms)
    rls_delta_norm_cap: float = 3.0
    wm_hidden: int = 128
    wm_pred_clip: float = 8.0
    wm_log_var_min: float = -3.0
    wm_log_var_max: float = 3.0
    wm_signed_pos_cap: float = 1.60
    wm_signed_neg_cap: float = 0.30
    fast_lora_rank: int = 4
    fast_lora_lr: float = 5e-3
    fast_lora_steps: int = 1

    # Mode toggles for clean 2x2 ablation (M0..M3)
    use_intra_wm: bool = True
    use_slow_inter: bool = True

    # Source training (J-TEXT only)
    source_epochs: int = 18
    source_batch_shots: int = 16
    source_lr: float = 2.0e-3
    source_weight_decay: float = 1.5e-2
    source_wm_loss_weight: float = 0.45
    source_input_noise_std: float = 0.10
    source_feature_drop_prob: float = 0.12
    jtext_normal_rampdown_excl_ms: float = 120.0
    neural_logit_cap: float = 3.0
    temp_ctx_logit_cap: float = 0.85
    source_deadline_ms: float = 10.0
    target_deadline_ms: float = 30.0
    max_train_seq_len: int = 256

    # Clause C inter-shot slow evolution (<= 4 source-locked hyperparameters)
    slow_lr: float = 2.5e-3              # C-param #1
    slow_lora_l2: float = 8.0e-3         # C-param #2
    slow_distill_weight: float = 0.12    # C-param #3
    slow_refit_steps: int = 36           # C-param #4
    slow_ple_l2: float = 2.0e-2
    slow_res_hidden: int = 32
    slow_refit_every_early: int = 36
    slow_refit_every_mid: int = 64
    slow_refit_every_late: int = 96
    slow_mid_after_shots: int = 200
    slow_late_after_shots: int = 560
    slow_max_history_shots: int = 720
    slow_source_bank_shots: int = 96
    slow_soft_tail_q_lo: float = 0.80
    slow_soft_tail_q_hi: float = 0.97
    slow_global_pair_frac: float = 0.25
    slow_min_normals_for_tail: int = 30
    slow_max_update_norm: float = 8.0

    # Clause D calibration (only 2 source-locked hyperparameters: W, gamma)
    cal_alpha_target: float = 0.15
    cal_window_w: int = 160              # D-param #1
    cal_aci_gamma: float = 0.020         # D-param #2
    cal_persistence_steps: int = 2

    # Misc
    logit_clip: float = 12.0
    seed: int = 131
    device: str = "auto"

    def __post_init__(self) -> None:
        self.horizons_ms = tuple(int(h) for h in self.horizons_ms)
        if not self.horizons_ms or any(h < 1 for h in self.horizons_ms):
            raise ValueError(f"Invalid horizons_ms: {self.horizons_ms}")
        if self.stride < 1:
            raise ValueError(f"Invalid stride: {self.stride}")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

    @classmethod
    def for_mode(cls, mode: str, **overrides: Any) -> PhysTTUnifiedConfig:
        m = str(mode)
        if m == "M0_frozen":
            base = {"use_intra_wm": False, "use_slow_inter": False}
        elif m == "M1_intra_only":
            base = {"use_intra_wm": True, "use_slow_inter": False}
        elif m == "M2_inter_only":
            base = {"use_intra_wm": False, "use_slow_inter": True}
        elif m == "M3_full_unified":
            base = {"use_intra_wm": True, "use_slow_inter": True}
        else:
            raise ValueError(f"Unknown unified ablation mode {mode!r}; expected one of {UNIFIED_MODES}")
        base.update(overrides)
        return cls(**base)


@dataclass
class UnifiedShotScoreOutput:
    """Strictly causal per-shot risk trace and auditable telemetry."""

    total_logit: np.ndarray            # (G,) float64 final risk score
    zero_drift_logit: np.ndarray       # (G,) float64 delta=0 reference risk under same slow snapshot
    intra_delta_logit: np.ndarray      # (G,) float64 total_logit - zero_drift_logit
    ref_innovation_energy: np.ndarray  # (G,) float32 zero-drift reference innovation energy
    hold_window_mask: np.ndarray       # (G,) int8 1 inside precursor hold window else 0
    rls_steps: int
    hold_coverage_frac: float
    neg_calib_steps: int
    delta_l2_norm_peak: float
    rls_flops_per_step: int
    model_version: int
    slow_adapt_site: str


# ---------------------------------------------------------------------------
# Causal Multi-Scale Temporal Summary Module (`[50, 200, 500, 1500] ms`)
# ---------------------------------------------------------------------------


class CausalMultiScaleSummary(nn.Module):
    """Parameter-light strictly causal multi-scale temporal summary across 6 semantic tokens."""

    def __init__(self, d_model: int, scales_ms: tuple[int, ...], stride: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.windows = tuple(max(2, round(float(ms) / float(stride))) for ms in scales_ms)
        self.norm_in = RMSNorm(d_model)
        self.proj = nn.Linear(len(self.windows) * d_model, d_model, bias=False)
        self.gate = nn.Linear(d_model, d_model, bias=True)
        with torch.no_grad():
            self.proj.weight.mul_(0.15)
            nn.init.constant_(self.gate.bias, -1.5)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """`h`: `(B, L, N_tok, D)` -> strictly causal residual enriched `(B, L, N_tok, D)`."""
        bsz, seq_len, n_tok, dim = h.shape
        if seq_len <= 1:
            return h
        x = self.norm_in(h).permute(0, 2, 3, 1).contiguous().reshape(bsz * n_tok, dim, seq_len)
        outs: list[torch.Tensor] = []
        for w in self.windows:
            # Left-replicate padding guarantees output at t depends ONLY on <= t
            xp = F.pad(x, (w - 1, 0), mode="replicate")
            pooled = F.avg_pool1d(xp, kernel_size=w, stride=1)
            outs.append(pooled)
        cat = torch.cat(outs, dim=1).transpose(1, 2).reshape(bsz, n_tok, seq_len, len(self.windows) * dim)
        cat = cat.permute(0, 2, 1, 3).contiguous()
        delta = self.proj(cat) * torch.sigmoid(self.gate(h))
        return h + delta


# ---------------------------------------------------------------------------
# Unified Graph Transformer Block (Causal ALiBi + Zero-Param Entmax-1.5 6x6)
# ---------------------------------------------------------------------------


class UnifiedGraphTransformerBlock(nn.Module):
    """Factored causal temporal + DECAF cross-pathway Transformer block with exact Entmax-1.5."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        n_tokens: int = N_TOKENS_V5,
        ffn_mult: float = 2.0,
        window_len: int = 32,
        lora_rank: int = 0,
        lora_alpha: float = 8.0,
        use_entmax15: bool = True,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.n_tokens = int(n_tokens)
        self.window_len = int(window_len)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.lora_rank = int(max(0, lora_rank))
        self.use_entmax15 = bool(use_entmax15)

        # (a) Causal temporal self-attention per pathway token
        self.norm_t = RMSNorm(d_model)
        if self.lora_rank > 0:
            self.t_q: nn.Module = SlowLoRALinear(d_model, d_model, rank=self.lora_rank, alpha=lora_alpha, bias=False)
            self.t_v: nn.Module = SlowLoRALinear(d_model, d_model, rank=self.lora_rank, alpha=lora_alpha, bias=False)
        else:
            self.t_q = nn.Linear(d_model, d_model, bias=False)
            self.t_v = nn.Linear(d_model, d_model, bias=False)
        self.t_k = nn.Linear(d_model, d_model, bias=False)
        self.t_out = nn.Linear(d_model, d_model, bias=False)
        self.drop_t = nn.Dropout(dropout)

        # (b) DECAF-biased 6x6 cross-pathway attention with exact zero-param Entmax-1.5
        self.norm_p = RMSNorm(d_model)
        if self.lora_rank > 0:
            self.p_q: nn.Module = SlowLoRALinear(d_model, d_model, rank=self.lora_rank, alpha=lora_alpha, bias=False)
            self.p_v: nn.Module = SlowLoRALinear(d_model, d_model, rank=self.lora_rank, alpha=lora_alpha, bias=False)
        else:
            self.p_q = nn.Linear(d_model, d_model, bias=False)
            self.p_v = nn.Linear(d_model, d_model, bias=False)
        self.p_k = nn.Linear(d_model, d_model, bias=False)
        self.p_out = nn.Linear(d_model, d_model, bias=False)
        self.drop_p = nn.Dropout(dropout)

        self.register_buffer("decaf_prior_mat", torch.from_numpy(DECAF_CAUSAL_PRIOR_6X6.copy()))
        alpha_raw = math.log(math.expm1(0.80))
        self.decaf_prior_alpha = nn.Parameter(torch.full((n_heads,), alpha_raw))
        self.p_coupling_delta = nn.Parameter(torch.zeros(n_heads, n_tokens, n_tokens))

        # (c) SwiGLU FFN (native multiplicative gating -> no extra redundant bilinear gate!)
        d_ff = round(d_model * ffn_mult)
        self.norm_ff = RMSNorm(d_model)
        self.ff_w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        if self.lora_rank > 0:
            self.ff_w3: nn.Module = SlowLoRALinear(d_ff, d_model, rank=self.lora_rank, alpha=lora_alpha, bias=False)
        else:
            self.ff_w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop_ff = nn.Dropout(dropout)

    def _call_linear(self, mod: nn.Module, x: torch.Tensor, use_lora: bool) -> torch.Tensor:
        if isinstance(mod, SlowLoRALinear):
            return mod(x, use_lora=use_lora)
        return mod(x)

    def reset_slow_lora(self) -> None:
        for mod in (self.t_q, self.t_v, self.p_q, self.p_v, self.ff_w3):
            if isinstance(mod, SlowLoRALinear):
                mod.reset_lora_parameters()

    def slow_lora_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for mod in (self.t_q, self.t_v, self.p_q, self.p_v, self.ff_w3):
            if isinstance(mod, SlowLoRALinear):
                params.extend([mod.lora_A, mod.lora_B])
        return params

    def forward(
        self,
        h: torch.Tensor,
        alibi_bias: torch.Tensor,
        *,
        use_lora: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, n_tok, dim = h.shape
        nh, hd = self.n_heads, self.head_dim

        # (a) Causal temporal self-attention (O(L*W) sliding window when 1D slopes passed, else dense mask)
        ht = self.norm_t(h).permute(0, 2, 1, 3).contiguous().reshape(bsz * n_tok, seq_len, dim)
        q = self._call_linear(self.t_q, ht, use_lora).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)
        k = self.t_k(ht).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)
        v = self._call_linear(self.t_v, ht, use_lora).reshape(bsz * n_tok, seq_len, nh, hd).transpose(1, 2)
        if alibi_bias.ndim == 1:
            if seq_len <= 512:
                ab = build_causal_alibi_bias(seq_len, alibi_bias, self.window_len, q.device).to(dtype=q.dtype)
                out_t = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=ab, dropout_p=(self.drop_t.p if self.training else 0.0)
                )
            else:
                out_t = causal_sliding_window_alibi_attention(
                    q,
                    k,
                    v,
                    alibi_bias,
                    self.window_len,
                    scale=self.scale,
                    dropout_p=self.drop_t.p,
                    training=self.training,
                )
        else:
            ab = alibi_bias.to(dtype=q.dtype)
            out_t = F.scaled_dot_product_attention(
                q, k, v, attn_mask=ab, dropout_p=(self.drop_t.p if self.training else 0.0)
            )
        out_t = out_t.transpose(1, 2).reshape(bsz, n_tok, seq_len, dim)
        h = h + self.t_out(out_t).permute(0, 2, 1, 3).contiguous()

        # (b) Cross-pathway 6x6 attention (Entmax-1.5 or Softmax ablation)
        hp = self.norm_p(h).reshape(bsz * seq_len, n_tok, dim)
        qp = self._call_linear(self.p_q, hp, use_lora).reshape(bsz * seq_len, n_tok, nh, hd).transpose(1, 2)
        kp = self.p_k(hp).reshape(bsz * seq_len, n_tok, nh, hd).transpose(1, 2)
        vp = self._call_linear(self.p_v, hp, use_lora).reshape(bsz * seq_len, n_tok, nh, hd).transpose(1, 2)

        lam = F.softplus(self.decaf_prior_alpha).to(dtype=qp.dtype)
        decaf_b = lam[:, None, None] * self.decaf_prior_mat.to(dtype=qp.dtype)[None, :, :] + 1.5 * torch.tanh(
            self.p_coupling_delta
        ).to(dtype=qp.dtype)
        p_scores = torch.matmul(qp, kp.transpose(-1, -2)) * self.scale + decaf_b[None, :, :, :]
        attn_p = entmax15(p_scores, dim=-1) if self.use_entmax15 else F.softmax(p_scores, dim=-1)
        out_p = torch.matmul(self.drop_p(attn_p), vp).transpose(1, 2).reshape(bsz, seq_len, n_tok, dim)
        h = h + self.p_out(out_p)

        # (c) SwiGLU FFN
        hf = self.norm_ff(h)
        u_g, u_v = self.ff_w12(hf).chunk(2, dim=-1)
        h = h + self.drop_ff(self._call_linear(self.ff_w3, F.silu(u_g) * u_v, use_lora))
        return h


# ---------------------------------------------------------------------------
# Clause B: Multi-Horizon Heteroscedastic World Model + Frozen Bases (U, W)
# ---------------------------------------------------------------------------


class MultiHorizonWorldModelHead(nn.Module):
    """Multi-horizon (`H in (5, 15, 40) ms`) 23-channel heteroscedastic world model + LCA-RLS bases.

    Learns during J-TEXT source training and stays PERMANENTLY FROZEN during target deployment:
      - Predicts `(dx_hat, log_var)` of shape `(B, L, K, 23)` and optional low-rank factor
        `L_cov` of shape `(B, L, K, 23, cov_rank)`.
      - Learns coupled low-rank drift bases `(U, W)`:
          * `W in R^{(K*23) x r}`: maps shot-local drift latent `delta in R^r` to 23-ch multi-horizon
            increment shifts `W @ delta`.
          * `U in R^{d_model x r}` (spectral-norm bounded `||U||_2 <= 1`): injects `U @ clip(delta)`
            strictly post-RMSNorm into the world-model context branch only.
    """

    def __init__(self, cfg: PhysTTUnifiedConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_horizons = len(cfg.horizons_ms)
        self.out_dim = self.n_horizons * N_WM_CHANNELS
        self.latent_r = int(cfg.rls_latent_dim)
        self.use_lowrank_cov = bool(cfg.use_lowrank_cov)
        self.cov_rank = int(cfg.cov_rank)
        self.pred_clip = float(max(1.0, cfg.wm_pred_clip))
        self.lv_min = float(cfg.wm_log_var_min)
        self.lv_max = float(cfg.wm_log_var_max)
        self.lv_mid = 0.5 * (self.lv_min + self.lv_max)
        self.lv_half = max(0.5, 0.5 * (self.lv_max - self.lv_min))

        hid = max(64, int(cfg.wm_hidden))
        self.in_norm = RMSNorm(self.d_model)
        self.fc_in = nn.Linear(N_TOKENS_V5 * self.d_model, hid)
        self.norm1 = RMSNorm(hid)
        self.fc_gate = nn.Linear(hid, 2 * hid)
        self.fc_proj = nn.Linear(hid, hid)
        self.norm2 = RMSNorm(hid)
        self.drop = nn.Dropout(float(cfg.dropout))

        self.dx_head = nn.Linear(hid, self.out_dim)
        self.log_var_head = nn.Linear(hid, self.out_dim)
        if self.use_lowrank_cov:
            self.l_cov_head: nn.Linear | None = nn.Linear(hid, self.out_dim * self.cov_rank)
        else:
            self.l_cov_head = None

        # Coupled drift bases (U, W) trained on source episodes, frozen on target!
        # U maps R^r -> R^{d_model}, spectral-normalized so ||U||_2 <= 1 always holds.
        self.basis_W = nn.Parameter(torch.randn(self.out_dim, self.latent_r) * 0.15)
        self.basis_U_raw = nn.Parameter(torch.randn(self.d_model, self.latent_r) * 0.15)
        self.wm_ctx_proj = nn.Linear(N_TOKENS_V5 * self.d_model, self.d_model, bias=False)
        self.wm_ctx_norm = RMSNorm(self.d_model)

        with torch.no_grad():
            self.dx_head.weight.mul_(0.25)
            self.dx_head.bias.zero_()
            self.log_var_head.weight.mul_(0.10)
            self.log_var_head.bias.fill_(-0.3)
            if self.l_cov_head is not None:
                self.l_cov_head.weight.mul_(0.05)
                self.l_cov_head.bias.zero_()

    def spectral_normalized_U(self) -> torch.Tensor:
        """Return `U in R^{d_model x r}` strictly normalized so `||U||_2 <= 1` (Clause B/G2).

        Uses exact symmetric eigendecomposition on the tiny `(r x r)` Gram matrix `U^T U` (CPU LAPACK
        `syevd`, immune to CUDA cuSOLVER SVD convergence failures on close/repeated singular values)
        to extract detached top singular vectors `(u_1, v_1)`, followed by the smooth Rayleigh quotient
        `sigma_1 = |u_1^T U v_1|` (zero `1/(s_i^2 - s_j^2)` backward singularities).
        """
        u = self.basis_U_raw
        u_f = u.float()
        if not torch.isfinite(u_f).all():
            raise RuntimeError("Non-finite weights detected in MultiHorizonWorldModelHead.basis_U_raw")
        with torch.no_grad():
            gram = torch.matmul(u_f.T, u_f)
            gram_cpu = 0.5 * (gram + gram.T).detach().cpu().to(torch.float64)
            eigvals, eigvecs = torch.linalg.eigh(gram_cpu)
            top_ev = float(eigvals[-1].item())
            if top_ev <= 1e-24:
                return u
            v_vec = eigvecs[:, -1].to(device=u_f.device, dtype=torch.float32)
            w_vec = torch.matmul(u_f, v_vec)
            w_norm = w_vec.norm()
            if float(w_norm.item()) <= 1e-12:
                return u
            u_vec = w_vec / w_norm
        s_max = torch.dot(u_vec, torch.matmul(u_f, v_vec)).abs().clamp_min(1.0)
        return (u_f / s_max).to(dtype=u.dtype)

    def wm_context_post_rmsnorm(self, h2: torch.Tensor) -> torch.Tensor:
        """Compute `RMSNorm(wm_ctx(h2))` of shape `(B, L, d_model)` for post-RMSNorm LCA-RLS injection."""
        bsz, seq_len, n_tok, dim = h2.shape
        flat = self.in_norm(h2).reshape(bsz, seq_len, n_tok * dim)
        return self.wm_ctx_norm(self.wm_ctx_proj(flat))

    def forward(
        self, h2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Return `(dx_hat, log_var, l_cov_or_none, wm_ctx_normed)`.

        Shapes:
          - `dx_hat`, `log_var`: `(B, L, K, 23)`
          - `l_cov`: `(B, L, K, 23, cov_rank)` or `None`
          - `wm_ctx_normed`: `(B, L, d_model)` (already post-RMSNorm!)
        """
        bsz, seq_len, n_tok, dim = h2.shape
        flat = self.in_norm(h2).reshape(bsz, seq_len, n_tok * dim)
        wm_ctx = self.wm_ctx_norm(self.wm_ctx_proj(flat))

        z = F.silu(self.norm1(self.fc_in(flat)))
        g, v = self.fc_gate(z).chunk(2, dim=-1)
        proj = self.fc_proj(F.silu(g) * v)
        if self.training and self.drop.p > 0.0:
            proj = self.drop(proj)
        z = self.norm2(z + proj)

        dx_raw = self.dx_head(z)
        dx_hat = (self.pred_clip * torch.tanh(dx_raw / self.pred_clip)).view(
            bsz, seq_len, self.n_horizons, N_WM_CHANNELS
        )
        lv_raw = self.log_var_head(z)
        log_var = (self.lv_mid + self.lv_half * torch.tanh(lv_raw / self.lv_half)).view(
            bsz, seq_len, self.n_horizons, N_WM_CHANNELS
        )
        l_cov: torch.Tensor | None = None
        if self.l_cov_head is not None:
            l_cov = (0.5 * torch.tanh(self.l_cov_head(z))).view(
                bsz, seq_len, self.n_horizons, N_WM_CHANNELS, self.cov_rank
            )
        return dx_hat, log_var, l_cov, wm_ctx


def compute_multihorizon_wm_loss(
    dx_hat: torch.Tensor,
    log_var: torch.Tensor,
    dx_target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    l_cov: torch.Tensor | None = None,
    log_var_min: float = -3.0,
    huber_delta: float = 1.0,
) -> torch.Tensor:
    """Masked multi-horizon heteroscedastic NLL/Huber loss (supports optional Woodbury low-rank cov)."""
    m = valid_mask.float().clamp(0.0, 1.0)
    denom = m.sum()
    if float(denom.detach().item()) <= 0.0:
        return dx_hat.sum() * 0.0

    err = (dx_target.float() - dx_hat.float()) * m
    lv = log_var.float()
    if l_cov is None:
        huber = F.huber_loss(dx_hat.float(), dx_target.float(), delta=huber_delta, reduction="none")
        elem = torch.exp(-lv) * huber + 0.5 * (lv - float(log_var_min))
        return (elem * m).sum() / denom.clamp_min(1.0)

    # Woodbury low-rank precision NLL per (B, L, K): Sigma = diag(sigma^2) + L L^T
    # Computed cleanly on valid entries (masked rows of L zeroed so invalid channels decouple).
    _bsz, _seq_len, _n_h, _n_ch = err.shape
    r_cov = int(l_cov.shape[-1])
    inv_d = torch.exp(-lv) * m  # (B, L, K, C)
    Lm = l_cov.float() * m.unsqueeze(-1)  # (B, L, K, C, r)
    # M = I_r + L^T D^{-1} L  in R^{..., r, r}
    d_inv_L = inv_d.unsqueeze(-1) * Lm
    M_mat = torch.eye(r_cov, device=err.device, dtype=torch.float32).view(1, 1, 1, r_cov, r_cov) + torch.matmul(
        Lm.transpose(-1, -2), d_inv_L
    )
    M_mat = 0.5 * (M_mat + M_mat.transpose(-1, -2))
    # Solve M^{-1} (L^T D^{-1} e)
    d_inv_e = inv_d * err  # (B, L, K, C)
    rhs = torch.matmul(Lm.transpose(-1, -2), d_inv_e.unsqueeze(-1))  # (..., r, 1)
    chol = torch.linalg.cholesky(M_mat + 1e-5 * torch.eye(r_cov, device=err.device))
    sol = torch.cholesky_solve(rhs, chol)
    quad_diag = (err * d_inv_e).sum(dim=-1)
    quad_corr = (rhs * sol).sum(dim=(-1, -2))
    quad = (quad_diag - quad_corr).clamp_min(0.0)
    logdet_m = 2.0 * torch.diagonal(chol, dim1=-2, dim2=-1).clamp_min(1e-6).log().sum(dim=-1)
    logdet_d = ((lv - float(log_var_min)) * m).sum(dim=-1)
    nll_step = 0.5 * (quad + logdet_d + logdet_m)
    return nll_step.sum() / denom.clamp_min(1.0)


# ---------------------------------------------------------------------------
# Clause B + C: Single Read-Only [WM-RES] Token + Unique Unified Risk Head
# ---------------------------------------------------------------------------


class UnifiedRiskHead(nn.Module):
    """Unique risk head receiving `Block-2` 6 tokens + monotone prior + single `[WM-RES]` token.

    Strict isolation guarantee:
      - `forward_base(h2, p_prior, g_prior)` produces the exact `delta = 0` reference score (used by
        `M0_frozen`, `M2_inter_only`, AND as the hold-window lower bound for `M1/M3`).
      - `forward_wm_token(h2, wm_ctx_adapted, z_innov_summary)` builds the SINGLE read-only causal
        `[WM-RES]` token, cross-attends once to `h2`, and outputs a bounded signed adjustment
        `delta_wm in [-wm_signed_neg_cap, +wm_signed_pos_cap]`.
      - ZERO output-side double counting of `group_scores`!
    """

    def __init__(self, cfg: PhysTTUnifiedConfig) -> None:
        super().__init__()
        d = int(cfg.d_model)
        self.d_model = d
        self.n_horizons = len(cfg.horizons_ms)
        self.pos_cap = float(max(0.1, cfg.wm_signed_pos_cap))
        self.neg_cap = float(max(0.0, cfg.wm_signed_neg_cap))
        self.neural_cap = float(max(0.5, cfg.neural_logit_cap))
        self.tc_cap = float(max(0.25, cfg.temp_ctx_logit_cap))

        # Base unified decoder: unit-weight universal monotone prior + bounded TempCtx + bounded neural residual
        self.norm_h2 = RMSNorm(d)
        self.tok_pool_attn = nn.Linear(d, 1)
        self.base_temp_ctx_head = nn.Linear(N_TEMP_CTX_DIM, 1)
        with torch.no_grad():
            self.base_temp_ctx_head.weight.mul_(0.15)
            self.base_temp_ctx_head.bias.zero_()
        self.base_origin_shift = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.base_mlp = nn.Sequential(
            nn.Linear(d * 2 + N_PATHWAYS + 1, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(d, 1),
        )
        # Compact zero-init 2-layer bounded slow residual head inside the UNIQUE risk head
        # (~7.2k params; total slow params with Block-2 rank-4 LoRA + PLE < 10.5k < 12k budget!)
        slow_in_dim = d * 2 + N_FEATURES_V5 + N_PATHWAYS + N_TEMP_CTX_DIM
        s_hid = max(16, int(cfg.slow_res_hidden))
        self.slow_path_scale = nn.Parameter(torch.zeros(N_PATHWAYS, dtype=torch.float32))
        self.slow_res_fc1 = nn.Linear(slow_in_dim, s_hid)
        self.slow_res_norm = RMSNorm(s_hid)
        self.slow_res_drop = nn.Dropout(float(cfg.dropout))
        self.slow_res_fc2 = nn.Linear(s_hid, 1)
        self.reset_slow_head()

        # Single read-only [WM-RES] token encoder & cross-attention to [P1..P5, T6]
        # Inputs: signed innov summary (K*23), abs innov summary (K*23), horizon RMS energies (K),
        # plus post-RMSNorm adapted wm context (d_model).
        wm_in_dim = 2 * self.n_horizons * N_WM_CHANNELS + self.n_horizons + d
        self.wm_tok_enc = nn.Sequential(
            nn.Linear(wm_in_dim, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.wm_q = nn.Linear(d, d, bias=False)
        self.wm_k = nn.Linear(d, d, bias=False)
        self.wm_v = nn.Linear(d, d, bias=False)
        self.wm_out = nn.Sequential(
            RMSNorm(2 * d),
            nn.SiLU(),
            nn.Linear(2 * d, 1),
        )
        with torch.no_grad():
            # Small symmetric init (not exact 0.0) so wm_tok_enc / wm_q/k/v / basis_U_raw
            # all receive non-zero gradients from batch 1 step 1 while starting near zero-drift.
            nn.init.normal_(self.wm_out[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.wm_out[-1].bias)

    def reset_slow_head(self) -> None:
        with torch.no_grad():
            self.slow_path_scale.zero_()
            nn.init.kaiming_uniform_(self.slow_res_fc1.weight, a=math.sqrt(5.0))
            nn.init.zeros_(self.slow_res_fc1.bias)
            nn.init.ones_(self.slow_res_norm.weight)
            nn.init.zeros_(self.slow_res_fc2.weight)
            nn.init.zeros_(self.slow_res_fc2.bias)

    def slow_head_parameters(self) -> list[nn.Parameter]:
        return [
            self.slow_path_scale,
            self.slow_res_fc1.weight,
            self.slow_res_fc1.bias,
            self.slow_res_norm.weight,
            self.slow_res_fc2.weight,
            self.slow_res_fc2.bias,
        ]

    def forward_base(
        self,
        h2: torch.Tensor,
        p_prior: torch.Tensor,
        g_prior: torch.Tensor,
        temp_ctx: torch.Tensor | None = None,
        *,
        x_asinh: torch.Tensor | None = None,
        use_slow_head: bool = False,
        slow_alpha: float = 1.0,
    ) -> torch.Tensor:
        """Compute unique base logit `(B, L)` (unit-weight universal monotone prior + bounded neural residual)."""
        hn = self.norm_h2(h2)  # (B, L, 6, d)
        w = F.softmax(self.tok_pool_attn(hn).squeeze(-1), dim=-1)  # (B, L, 6)
        h_att = (hn * w.unsqueeze(-1)).sum(dim=2)  # (B, L, d)
        h_mean = hn.mean(dim=2)  # (B, L, d)
        p_cl = p_prior.clamp(-8.0, 8.0)
        g_cl = g_prior.clamp(-10.0, 10.0)
        feat = torch.cat([h_att, h_mean, p_cl, g_cl.unsqueeze(-1)], dim=-1)

        neural_raw = self.base_mlp(feat).squeeze(-1)
        neural = self.neural_cap * torch.tanh(neural_raw / self.neural_cap)

        if temp_ctx is not None:
            tc = temp_ctx.to(dtype=hn.dtype).clamp(-10.0, 10.0)
            tc_term = self.tc_cap * torch.tanh(self.base_temp_ctx_head(tc).squeeze(-1) / self.tc_cap)
        else:
            tc = torch.zeros((*h_att.shape[:2], N_TEMP_CTX_DIM), device=hn.device, dtype=hn.dtype)
            tc_term = torch.zeros_like(neural)

        base_logit = g_cl + tc_term + self.base_origin_shift + neural
        if not use_slow_head or float(slow_alpha) <= 0.0:
            return base_logit

        # Bounded zero-init 2-layer slow residual inside unique risk head (strictly 0.0 for M0/M1!)
        if x_asinh is not None:
            xa = x_asinh.to(dtype=hn.dtype).clamp(-10.0, 10.0)
        else:
            xa = torch.zeros((*h_att.shape[:2], N_FEATURES_V5), device=hn.device, dtype=hn.dtype)
        p_delta = (p_cl * self.slow_path_scale[None, None, :]).sum(dim=-1)
        s_in = torch.cat([h_att, h_mean, xa, p_cl, tc], dim=-1)
        s_h = F.silu(self.slow_res_norm(self.slow_res_fc1(s_in)))
        if self.training and self.slow_res_drop.p > 0.0:
            s_h = self.slow_res_drop(s_h)
        mlp_delta = self.slow_res_fc2(s_h).squeeze(-1)
        slow_delta = 4.5 * torch.tanh((p_delta + mlp_delta) / 4.5) * float(np.clip(slow_alpha, 0.0, 1.0))
        return base_logit + slow_delta

    def _wm_raw_score(
        self,
        hn: torch.Tensor,
        k_proj: torch.Tensor,
        v_proj: torch.Tensor,
        wm_ctx_in: torch.Tensor,
        z_s_flat: torch.Tensor,
        z_a_flat: torch.Tensor,
        e_flat: torch.Tensor,
    ) -> torch.Tensor:
        tok_wm = self.wm_tok_enc(torch.cat([z_s_flat, z_a_flat, e_flat, wm_ctx_in], dim=-1))  # (B, L, d)
        q = self.wm_q(tok_wm).unsqueeze(2)  # (B, L, 1, d)
        attn = F.softmax(torch.matmul(q, k_proj.transpose(-1, -2)) / math.sqrt(self.d_model), dim=-1)
        ctx = torch.matmul(attn, v_proj).squeeze(2)  # (B, L, d)
        return self.wm_out(torch.cat([tok_wm, ctx], dim=-1)).squeeze(-1)

    def forward_wm_signed_delta(
        self,
        h2: torch.Tensor,
        wm_ctx_adapted: torch.Tensor,
        z_signed: torch.Tensor,
        z_abs: torch.Tensor,
        h_energies: torch.Tensor,
        *,
        wm_ctx_base: torch.Tensor | None = None,
        allow_negative: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode single read-only causal `[WM-RES]` token -> zero-baseline-centered signed delta `(B, L)`.

        Subtracts the exact zero-innovation (`z=0, delta=0`) response under the same `h2`,
        guaranteeing `delta_wm == 0.0` strictly when no innovation or drift is present (eliminating
        constant cross-tokamak negative bias when channels such as EAST `MNM` are masked!).
        """
        bsz, seq_len, _n_tok, _dim = h2.shape
        z_s_flat = z_signed.reshape(bsz, seq_len, -1).clamp(-6.0, 6.0)
        z_a_flat = z_abs.reshape(bsz, seq_len, -1).clamp(0.0, 6.0)
        e_flat = h_energies.reshape(bsz, seq_len, -1).clamp(0.0, 8.0)

        hn = self.norm_h2(h2)  # (B, L, 6, d)
        k_proj = self.wm_k(hn)  # (B, L, 6, d)
        v_proj = self.wm_v(hn)  # (B, L, 6, d)

        raw_active = self._wm_raw_score(hn, k_proj, v_proj, wm_ctx_adapted, z_s_flat, z_a_flat, e_flat)
        wm_ctx_ref = wm_ctx_adapted if wm_ctx_base is None else wm_ctx_base
        raw_zero = self._wm_raw_score(
            hn,
            k_proj,
            v_proj,
            wm_ctx_ref,
            torch.zeros_like(z_s_flat),
            torch.zeros_like(z_a_flat),
            torch.zeros_like(e_flat),
        )
        raw = raw_active - raw_zero

        # C^1 smooth asymmetric saturation with exact unit slope `df/d(raw) = 1.0` at `raw = 0`
        is_pos = raw >= 0.0
        pos_branch = self.pos_cap * torch.tanh(raw / max(self.pos_cap, 1e-3))
        if self.neg_cap > 0.0:
            neg_branch = self.neg_cap * torch.tanh(raw / max(self.neg_cap, 1e-3))
        else:
            neg_branch = torch.zeros_like(raw)
        pos_part = torch.where(is_pos, pos_branch, torch.zeros_like(raw))
        neg_part = torch.where(is_pos, torch.zeros_like(raw), neg_branch)

        if allow_negative is not None:
            neg_part = neg_part * allow_negative.to(dtype=neg_part.dtype)
        return pos_part + neg_part


# ---------------------------------------------------------------------------
# Complete Single-Backbone Network (`PhysTTUnifiedNet`)
# ---------------------------------------------------------------------------


class PhysTTUnifiedNet(nn.Module):
    """Unified single-backbone pure-Transformer with frozen Block-1, Block-2 rank-4 LoRA, & MH-WM."""

    def __init__(self, cfg: PhysTTUnifiedConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_model)
        nh = int(cfg.n_heads)

        self.tokenizer = UniversalTheoremTokenizer(d_model=d, dropout=float(cfg.dropout))
        self.stem = CausalMultiScaleStemV5(d_model=d, n_heads=nh, dropout=float(cfg.dropout))
        self.ms_summary = CausalMultiScaleSummary(d, cfg.multiscale_summary_ms, cfg.stride)

        # Optional first-layer rank-4 adapter (strictly for J-TEXT equal-budget ablation vs block2_lora_ple)
        if cfg.slow_adapt_site == "first_layer_rank4":
            self.first_layer_lora: SlowLoRALinear | None = SlowLoRALinear(
                d, d, rank=int(cfg.slow_lora_rank), alpha=float(cfg.slow_lora_alpha), bias=False
            )
            # Identity base weight so use_lora=False is an exact pass-through!
            with torch.no_grad():
                nn.init.eye_(self.first_layer_lora.base.weight)
                self.first_layer_lora.base.weight.requires_grad_(False)
        else:
            self.first_layer_lora = None

        # L1: Block-1 ALWAYS lora_rank=0 (100% frozen J-TEXT geometry!)
        self.block1 = UnifiedGraphTransformerBlock(
            d,
            nh,
            ffn_mult=float(cfg.ffn_mult),
            window_len=int(cfg.window_len),
            lora_rank=0,
            use_entmax15=bool(cfg.use_entmax15),
            dropout=float(cfg.dropout),
        )
        # L2: Block-2 with single fixed rank-4 slow LoRA (active when slow_adapt_site == "block2_lora_ple")
        b2_rank = int(cfg.slow_lora_rank) if cfg.slow_adapt_site == "block2_lora_ple" else 0
        self.block2 = UnifiedGraphTransformerBlock(
            d,
            nh,
            ffn_mult=float(cfg.ffn_mult),
            window_len=int(cfg.window_len),
            lora_rank=b2_rank,
            lora_alpha=float(cfg.slow_lora_alpha),
            use_entmax15=bool(cfg.use_entmax15),
            dropout=float(cfg.dropout),
        )

        # Lightweight L2-anchored monotone PLE slope delta (~65 * 8 = 520 params)
        self.slow_ple_slope_delta = nn.Parameter(
            torch.zeros(N_FEATURES_V5, N_UNIVERSAL_BINS, dtype=torch.float32)
        )

        # L3 & L4: Multi-horizon heteroscedastic world model + unique risk head
        self.wm_head = MultiHorizonWorldModelHead(cfg)
        self.risk_head = UnifiedRiskHead(cfg)

    def encode_h1(
        self,
        x: torch.Tensor,
        fault_masks: torch.Tensor | None = None,
        *,
        use_slow_ple: bool = False,
        use_first_layer_lora: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Encode L0 + Stem + Frozen Block-1.

        Clause C2 cache invariant:
          - When `slow_adapt_site == "block2_lora_ple"`, `h0` uses frozen `p_prior_0`/`g_prior_0` and
            `slow_ple_slope_delta` only modulates `p_prior_active`/`g_prior_active` in `basis`, so `h1`
            is 100% invariant across slow versions!
          - When `slow_adapt_site == "first_layer_rank4"`, `first_layer_lora` acts before `Block-1`
            and callers MUST recompute `h1` on every version change!
        """
        ple_delta = self.slow_ple_slope_delta if (use_slow_ple and self.cfg.use_ple_slope_adapt) else None
        basis = self.tokenizer.encode_universal_basis_and_prior(
            x, fault_masks=fault_masks, slow_mono_delta=ple_delta
        )
        temp_ctx = compute_causal_temp_ctx_torch(basis["s_path"], basis["s_glob"])
        basis["temp_ctx"] = temp_ctx
        h0 = self.tokenizer.build_tokens(basis, temp_ctx)  # (B, L, 6, d)
        if self.first_layer_lora is not None and use_first_layer_lora:
            h0 = self.first_layer_lora(h0, use_lora=True)
        h_stem = self.stem(h0)
        h_stem = self.ms_summary(h_stem)
        h1 = self.block1(h_stem, self.stem.alibi_slopes, use_lora=False)
        return h1, basis

    def forward_block2(self, h1: torch.Tensor, *, use_slow_lora: bool = False) -> torch.Tensor:
        return self.block2(h1, self.stem.alibi_slopes, use_lora=use_slow_lora)

    def forward_full(
        self,
        x: torch.Tensor,
        fault_masks: torch.Tensor | None = None,
        *,
        use_slow: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        use_fl = bool(use_slow and self.cfg.slow_adapt_site == "first_layer_rank4")
        use_b2 = bool(use_slow and self.cfg.slow_adapt_site == "block2_lora_ple")
        use_ple = bool(use_slow and self.cfg.slow_adapt_site == "block2_lora_ple" and self.cfg.use_ple_slope_adapt)
        h1, basis = self.encode_h1(x, fault_masks=fault_masks, use_slow_ple=use_ple, use_first_layer_lora=use_fl)
        h2 = self.forward_block2(h1, use_slow_lora=use_b2)
        dx_hat, log_var, l_cov, wm_ctx = self.wm_head(h2)
        z_base = self.risk_head.forward_base(
            h2,
            basis["p_prior_active"],
            basis["g_prior_active"],
            basis.get("temp_ctx"),
            x_asinh=basis.get("x_asinh"),
            use_slow_head=bool(use_slow),
        )
        return {
            "h1": h1,
            "h2": h2,
            "basis": basis,
            "dx_hat": dx_hat,
            "log_var": log_var,
            "l_cov": l_cov,
            "wm_ctx": wm_ctx,
            "z_base": z_base,
        }

    def slow_parameters(self) -> list[nn.Parameter]:
        """Return ONLY the authorized low-rank slow parameters for inter-shot updates."""
        params: list[nn.Parameter] = []
        if self.cfg.slow_adapt_site == "first_layer_rank4":
            if self.first_layer_lora is not None:
                params.extend([self.first_layer_lora.lora_A, self.first_layer_lora.lora_B])
            params.extend(self.risk_head.slow_head_parameters())
        else:
            params.extend(self.block2.slow_lora_parameters())
            if self.cfg.use_ple_slope_adapt:
                params.append(self.slow_ple_slope_delta)
            params.extend(self.risk_head.slow_head_parameters())
        return params

    def reset_slow_parameters(self) -> None:
        self.block2.reset_slow_lora()
        if self.first_layer_lora is not None:
            self.first_layer_lora.reset_lora_parameters()
        with torch.no_grad():
            self.slow_ple_slope_delta.zero_()
        self.risk_head.reset_slow_head()

    def frozen_backbone_sha256(self) -> str:
        """SHA-256 over ALL permanently frozen source weights (Block-1, Stem, WMHead, bases U/W)."""
        h = hashlib.sha256()
        slow_ids = {id(p) for p in self.slow_parameters()}
        for name, p in sorted(self.named_parameters(), key=lambda kv: kv[0]):
            if id(p) in slow_ids:
                continue
            h.update(name.encode("utf-8"))
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def slow_state_dict(self) -> dict[str, torch.Tensor]:
        slow_ids = {id(p) for p in self.slow_parameters()}
        return {
            name: p.detach().cpu().clone()
            for name, p in self.named_parameters()
            if id(p) in slow_ids
        }

    def load_slow_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        param_map = dict(self.named_parameters())
        with torch.no_grad():
            for name, val in state.items():
                if name in param_map:
                    param_map[name].copy_(val.to(device=param_map[name].device, dtype=param_map[name].dtype))


# ---------------------------------------------------------------------------
# Clause B: Latent-Coupled Analytic RLS (`LCA-RLS`) Intra-Shot Engine
# ---------------------------------------------------------------------------


def _maybe_njit_rls(fn: Any) -> Any:
    if _njit is not None:
        return _njit(cache=False)(fn)
    return fn


@_maybe_njit_rls
def _lca_rls_loop_njit(
    dx_obs_np: np.ndarray,         # (G, K, 23) float64
    dx_pred_del: np.ndarray,       # (G, K, 23) float64
    std_origin: np.ndarray,        # (G, K, 23) float64
    inv_var_origin: np.ndarray,    # (G, K, 23) float64
    eff_v_f: np.ndarray,           # (G, K, 23) float64
    W_np: np.ndarray,              # (m, r) float64
    lam: float,
    beta: float,
    gate_z: float,
    hold_len: int,
    norm_cap: float,
    min_valid_ch: float,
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
    float,
]:
    """Strictly causal Numba-accelerated `LCA-RLS` + shot-relative calm-EMA excess surprise kernel."""
    g_len = dx_obs_np.shape[0]
    n_h = dx_obs_np.shape[1]
    n_ch = dx_obs_np.shape[2]
    m_dim = n_h * n_ch
    r = W_np.shape[1]

    A_mat = np.zeros((r, r), dtype=np.float64)
    for i in range(r):
        A_mat[i, i] = lam
    b_vec = np.zeros(r, dtype=np.float64)
    delta_prev = np.zeros(r, dtype=np.float64)
    d_used = np.zeros(r, dtype=np.float64)

    # Strictly causal shot-local calm EMA baseline of |z_pre| per (k, c) (absorbs cross-device steady offset!)
    e_base = np.zeros((n_h, n_ch), dtype=np.float64)
    e_base_init = np.zeros((n_h, n_ch), dtype=np.int8)
    ema_alpha = 0.06

    delta_seq = np.zeros((g_len, r), dtype=np.float32)
    z_signed_seq = np.zeros((g_len, n_h, n_ch), dtype=np.float32)
    z_abs_seq = np.zeros((g_len, n_h, n_ch), dtype=np.float32)
    h_energy_seq = np.zeros((g_len, n_h), dtype=np.float32)
    ref_energy_seq = np.zeros(g_len, dtype=np.float32)
    pre_energy_seq = np.zeros(g_len, dtype=np.float32)
    hold_mask = np.zeros(g_len, dtype=np.int8)
    rls_steps_seq = np.zeros(g_len, dtype=np.int32)

    e_ref_flat = np.zeros(m_dim, dtype=np.float64)
    omega_flat = np.zeros(m_dim, dtype=np.float64)
    drift_flat = np.zeros(m_dim, dtype=np.float64)

    hold_rem = 0
    rls_steps = 0
    delta_peak = 0.0

    for t in range(g_len):
        # 1. Zero-drift reference innovation (delta=0) -> immune to drift self-masking!
        n_v_tot = 0.0
        sum_zref_tot = 0.0
        max_eh_ref = 0.0
        for k in range(n_h):
            n_vh = 0.0
            s_zref_h = 0.0
            for c in range(n_ch):
                vt = eff_v_f[t, k, c]
                idx_m = k * n_ch + c
                if vt > 0.5:
                    er = dx_obs_np[t, k, c] - dx_pred_del[t, k, c]
                    zr = er / std_origin[t, k, c]
                    e_ref_flat[idx_m] = er
                    omega_flat[idx_m] = inv_var_origin[t, k, c]
                    n_vh += 1.0
                    s_zref_h += zr * zr
                else:
                    e_ref_flat[idx_m] = 0.0
                    omega_flat[idx_m] = 0.0
            n_v_tot += n_vh
            sum_zref_tot += s_zref_h
            if n_vh > 0.0:
                eh_r = math.sqrt(s_zref_h / n_vh)
                max_eh_ref = max(max_eh_ref, eh_r)

        ref_e = math.sqrt(sum_zref_tot / n_v_tot) if n_v_tot > 0.0 else 0.0
        ref_energy_seq[t] = np.float32(ref_e)

        # 2. Precursor gate strictly on zero-drift reference innovation -> trigger/renew tau_hold
        if n_v_tot >= min_valid_ch and (ref_e > gate_z or max_eh_ref > gate_z * 1.15):
            hold_rem = hold_len
        in_hold = hold_rem > 0
        if in_hold:
            hold_mask[t] = 1
            hold_rem -= 1

        # 3. Record strictly previous-step delta_{t-1} & rls_steps count for frame t
        d_sq = 0.0
        for j in range(r):
            d_sq += delta_prev[j] * delta_prev[j]
        d_norm = math.sqrt(d_sq)
        if d_norm > norm_cap and d_norm > 1e-12:
            sc = norm_cap / d_norm
            for j in range(r):
                d_used[j] = delta_prev[j] * sc
            d_norm = norm_cap
        else:
            for j in range(r):
                d_used[j] = delta_prev[j]
        for j in range(r):
            delta_seq[t, j] = np.float32(d_used[j])
        delta_peak = max(delta_peak, d_norm)
        rls_steps_seq[t] = rls_steps

        # Pre-update drift prediction W @ d_used and shot-relative excess surprise
        for idx_m in range(m_dim):
            acc = 0.0
            for j in range(r):
                acc += W_np[idx_m, j] * d_used[j]
            drift_flat[idx_m] = acc

        sum_zpre_tot = 0.0
        for k in range(n_h):
            n_vh = 0.0
            sum_ex_h = 0.0
            for c in range(n_ch):
                vt = eff_v_f[t, k, c]
                if vt > 0.5:
                    idx_m = k * n_ch + c
                    zp = (dx_obs_np[t, k, c] - (dx_pred_del[t, k, c] + drift_flat[idx_m])) / std_origin[t, k, c]
                    azp = abs(zp)
                    sum_zpre_tot += zp * zp
                    n_vh += 1.0
                    # Shot-relative excess surprise above causal calm EMA baseline!
                    base_val = e_base[k, c] if e_base_init[k, c] > 0 else 0.0
                    ex = min(max(azp - base_val, 0.0), 6.0)
                    sex = ex if zp >= 0.0 else -ex
                    z_signed_seq[t, k, c] = np.float32(sex)
                    z_abs_seq[t, k, c] = np.float32(ex)
                    sum_ex_h += ex * ex
                    # Update calm EMA strictly AFTER scoring frame t (only outside hold window!)
                    if not in_hold:
                        c_azp = min(3.0, azp)
                        if e_base_init[k, c] == 0:
                            e_base[k, c] = c_azp
                            e_base_init[k, c] = 1
                        else:
                            e_base[k, c] = (1.0 - ema_alpha) * e_base[k, c] + ema_alpha * c_azp
            h_energy_seq[t, k] = np.float32(math.sqrt(sum_ex_h / n_vh) if n_vh > 0.0 else 0.0)

        pre_e = math.sqrt(sum_zpre_tot / n_v_tot) if n_v_tot > 0.0 else 0.0
        pre_energy_seq[t] = np.float32(pre_e)

        # 4. Closed-form heteroscedastic ridge RLS update AFTER scoring -> effective on t + 1!
        if (not in_hold) and n_v_tot >= min_valid_ch:
            for i in range(r):
                b_acc = beta * b_vec[i]
                for idx_m in range(m_dim):
                    om = omega_flat[idx_m]
                    if om > 0.0:
                        b_acc += W_np[idx_m, i] * om * e_ref_flat[idx_m]
                b_vec[i] = b_acc
                for j in range(i, r):
                    a_acc = beta * A_mat[i, j]
                    if i == j:
                        a_acc += (1.0 - beta) * lam
                    for idx_m in range(m_dim):
                        om = omega_flat[idx_m]
                        if om > 0.0:
                            a_acc += W_np[idx_m, i] * om * W_np[idx_m, j]
                    A_mat[i, j] = a_acc
                    A_mat[j, i] = a_acc

            delta_next = np.linalg.solve(A_mat, b_vec)
            all_fin = True
            for j in range(r):
                if not np.isfinite(delta_next[j]):
                    all_fin = False
                    break
            if all_fin:
                for j in range(r):
                    delta_prev[j] = delta_next[j]
                rls_steps += 1

    return (
        delta_seq,
        z_signed_seq,
        z_abs_seq,
        h_energy_seq,
        ref_energy_seq,
        pre_energy_seq,
        hold_mask,
        rls_steps_seq,
        rls_steps,
        delta_peak,
    )


class LatentCoupledAnalyticRLS:
    """Closed-form heteroscedastic ridge RLS over shot-local drift latent `delta_t in R^r`.

    Hardened 6-party invariants:
      1. `delta_0 = 0` at frame 0; zero state persists across shots (`0.0` byte drift).
      2. Forecast mean AND variance are aligned strictly from forecast-origin step `<= t - H_k`.
      3. Precursor gate reads strictly the **zero-drift reference innovation** (`delta = 0`) under
         the active slow snapshot — completely cutting off self-masking drift feedback loops!
      4. Frame `t` scores strictly using `delta_{t-1}`; ridge update runs AFTER scoring and `delta_t`
         takes effect strictly on frame `t + 1`.
      5. Inside `tau_hold` hold window (renewed whenever zero-drift gate fires): updates freeze,
         negative `[WM-RES]` calibration is disabled, and `total_logit >= zero_drift_logit` is
         enforced strictly.
    """

    def __init__(self, cfg: PhysTTUnifiedConfig) -> None:
        self.cfg = cfg

    @torch.no_grad()
    def run_shot(
        self,
        net: PhysTTUnifiedNet,
        h2: torch.Tensor,            # (1, G, 6, d)
        dx_hat: torch.Tensor,        # (1, G, K, 23)
        log_var: torch.Tensor,       # (1, G, K, 23)
        wm_ctx: torch.Tensor,        # (1, G, d) post-RMSNorm!
        z_base: torch.Tensor,        # (1, G) zero-drift reference score
        wm_targets: MultiHorizonWMTargets,
    ) -> dict[str, Any]:
        cfg = self.cfg
        dev = h2.device
        g_len = int(h2.shape[1])
        n_h = len(cfg.horizons_ms)
        r = int(cfg.rls_latent_dim)
        m_dim = n_h * N_WM_CHANNELS  # 3 * 23 = 69

        if g_len == 0:
            empty_f64 = np.empty(0, dtype=np.float64)
            empty_f32 = np.empty(0, dtype=np.float32)
            return {
                "total_logit": empty_f64,
                "zero_drift_logit": empty_f64,
                "intra_delta_logit": empty_f64,
                "ref_innovation_energy": empty_f32,
                "hold_window_mask": np.empty(0, dtype=np.int8),
                "rls_steps": 0,
                "hold_coverage_frac": 0.0,
                "neg_calib_steps": 0,
                "delta_l2_norm_peak": 0.0,
                "rls_flops_per_step": 0,
            }

        # 1. Align forecast mean AND origin-frozen log_var strictly from `t_src <= t - H_k`
        dx_hat_np = dx_hat[0].detach().cpu().numpy().astype(np.float64)       # (G, K, 23)
        log_var_np = log_var[0].detach().cpu().numpy().astype(np.float64)     # (G, K, 23)
        dx_pred_del, arrived_m = align_multihorizon_np_to_obs(dx_hat_np, cfg.horizons_ms, cfg.stride)
        lv_pred_del, _ = align_multihorizon_np_to_obs(log_var_np, cfg.horizons_ms, cfg.stride)

        dx_obs_np = np.asarray(wm_targets.dx_obs[:g_len], dtype=np.float64)
        valid_obs_np = np.asarray(wm_targets.valid_obs[:g_len], dtype=np.float64)
        eff_valid = (valid_obs_np > 0.5) & (arrived_m > 0.5)
        eff_v_f = eff_valid.astype(np.float64)  # (G, K, 23)

        # Origin-frozen std & precision (exact variance at forecast issuance step!)
        var_origin = np.exp(np.clip(lv_pred_del, cfg.wm_log_var_min, cfg.wm_log_var_max))
        std_origin = np.sqrt(np.maximum(var_origin, 1e-4))
        inv_var_origin = eff_v_f / np.maximum(var_origin, 1e-4)  # (G, K, 23)

        # Frozen source bases W in R^{m x r} and spectral-normalized U in R^{d x r}
        W_np = net.wm_head.basis_W.detach().cpu().numpy().astype(np.float64)  # (m, r)
        U_t = net.wm_head.spectral_normalized_U().detach().to(device=dev, dtype=wm_ctx.dtype)  # (d, r)

        lam = float(max(1e-3, cfg.rls_ridge_lambda))
        beta = float(np.clip(cfg.rls_forgetting, 0.50, 0.999))
        gate_z = float(cfg.precursor_gate_z)
        hold_len = int(max(1, cfg.hold_window_steps))
        norm_cap = float(max(0.25, cfg.rls_delta_norm_cap))
        min_valid_ch = float(max(4, int(0.25 * N_WM_CHANNELS)))

        (
            delta_seq,
            z_signed_seq,
            z_abs_seq,
            h_energy_seq,
            ref_energy_seq,
            pre_energy_seq,
            hold_mask,
            rls_steps_seq,
            rls_steps,
            delta_peak,
        ) = _lca_rls_loop_njit(
            np.ascontiguousarray(dx_obs_np, dtype=np.float64),
            np.ascontiguousarray(dx_pred_del, dtype=np.float64),
            np.ascontiguousarray(std_origin, dtype=np.float64),
            np.ascontiguousarray(inv_var_origin, dtype=np.float64),
            np.ascontiguousarray(eff_v_f, dtype=np.float64),
            np.ascontiguousarray(W_np, dtype=np.float64),
            lam,
            beta,
            gate_z,
            hold_len,
            norm_cap,
            min_valid_ch,
        )

        # 5. Vectorized post-RMSNorm injection & zero-centered single read-only [WM-RES] token scoring
        delta_t = torch.from_numpy(delta_seq).to(device=dev, dtype=wm_ctx.dtype)  # (G, r)
        # U has ||U||_2 <= 1; wm_ctx is already post-RMSNorm!
        wm_ctx_adapted = wm_ctx + torch.matmul(delta_t, U_t.T).unsqueeze(0)  # (1, G, d)

        z_s_t = torch.from_numpy(z_signed_seq).unsqueeze(0).to(device=dev, dtype=wm_ctx.dtype)
        z_a_t = torch.from_numpy(z_abs_seq).unsqueeze(0).to(device=dev, dtype=wm_ctx.dtype)
        h_e_t = torch.from_numpy(h_energy_seq).unsqueeze(0).to(device=dev, dtype=wm_ctx.dtype)
        # Stationary-only negative gate: forbid negative calibration on ANY unverified/elevated frame!
        allow_neg_np = (
            (hold_mask == 0)
            & (rls_steps_seq >= 5)
            & (ref_energy_seq < 0.85)
            & (pre_energy_seq < 0.85)
        ).astype(np.float32)
        allow_neg_t = torch.from_numpy(allow_neg_np).unsqueeze(0).to(device=dev)

        delta_wm_t = net.risk_head.forward_wm_signed_delta(
            h2,
            wm_ctx_adapted,
            z_s_t,
            z_a_t,
            h_e_t,
            wm_ctx_base=wm_ctx,
            allow_negative=allow_neg_t,
        )

        z_zero_np = z_base[0].detach().cpu().numpy().astype(np.float64)
        d_wm_np = delta_wm_t[0].detach().cpu().numpy().astype(np.float64)
        total_np = np.clip(z_zero_np + d_wm_np, -cfg.logit_clip, cfg.logit_clip)

        # Hardened Clause B-3 lower bound: inside hold window, risk >= zero-drift risk ALWAYS!
        in_hold_b = hold_mask > 0
        total_np = np.where(in_hold_b, np.maximum(total_np, z_zero_np), total_np)
        intra_delta = total_np - z_zero_np

        # Exact reported FLOPs per heteroscedastic RLS step: O(m*r^2 + r^3)
        flops_per_step = int(2 * m_dim * r * r + (2 * r * r * r) // 3 + 2 * m_dim * r)
        return {
            "total_logit": total_np,
            "zero_drift_logit": z_zero_np,
            "intra_delta_logit": intra_delta,
            "ref_innovation_energy": ref_energy_seq,
            "hold_window_mask": hold_mask,
            "rls_steps": int(rls_steps),
            "hold_coverage_frac": float(in_hold_b.mean()),
            "neg_calib_steps": int((intra_delta < -1e-6).sum()),
            "delta_l2_norm_peak": float(delta_peak),
            "rls_flops_per_step": flops_per_step,
        }


# ---------------------------------------------------------------------------
# Clause B Competitor for J-TEXT Equal-Budget Ablation: Fast-LoRA Intra Adapter
# ---------------------------------------------------------------------------


class FastLoRAIntraAdapter:
    """Equal-budget J-TEXT ablation competitor (`intra_method='fast_lora'`) vs `LCA-RLS`.

    Uses a transient zero-initialized rank-4 LoRA on `Block-2` value projection updated only on
    zero-drift quiet chunks via world-model NLL, strictly byte-restored to zero in `finally:`.
    """

    def __init__(self, cfg: PhysTTUnifiedConfig) -> None:
        self.cfg = cfg

    def run_shot(
        self,
        net: PhysTTUnifiedNet,
        h1: torch.Tensor,
        basis: dict[str, torch.Tensor],
        wm_targets: MultiHorizonWMTargets,
        *,
        use_slow_lora: bool = False,
    ) -> dict[str, Any]:
        cfg = self.cfg
        dev = h1.device
        g_len = int(h1.shape[1])
        if g_len == 0:
            empty = np.empty(0, dtype=np.float64)
            return {
                "total_logit": empty,
                "zero_drift_logit": empty,
                "intra_delta_logit": empty,
                "ref_innovation_energy": np.empty(0, dtype=np.float32),
                "hold_window_mask": np.empty(0, dtype=np.int8),
                "rls_steps": 0,
                "hold_coverage_frac": 0.0,
                "neg_calib_steps": 0,
                "delta_l2_norm_peak": 0.0,
                "rls_flops_per_step": 0,
            }

        # Zero-drift reference pass (delta=0)
        with torch.no_grad():
            h2_0 = net.forward_block2(h1, use_slow_lora=use_slow_lora)
            dx_0, lv_0, _, _wm_ctx_0 = net.wm_head(h2_0)
            z_0 = net.risk_head.forward_base(
                h2_0,
                basis["p_prior_active"],
                basis["g_prior_active"],
                basis.get("temp_ctx"),
                x_asinh=basis.get("x_asinh"),
                use_slow_head=use_slow_lora,
            )

        dx_del, arr_m = align_multihorizon_tensor_to_obs(dx_0, cfg.horizons_ms, cfg.stride)
        lv_del, _ = align_multihorizon_tensor_to_obs(lv_0, cfg.horizons_ms, cfg.stride)
        dx_obs_t = torch.from_numpy(wm_targets.dx_obs[:g_len]).unsqueeze(0).to(device=dev, dtype=torch.float32)
        v_obs_t = torch.from_numpy(wm_targets.valid_obs[:g_len]).unsqueeze(0).to(device=dev, dtype=torch.float32)
        eff_v = v_obs_t * arr_m.float()
        std_0 = torch.exp(0.5 * lv_del.float().clamp(cfg.wm_log_var_min, cfg.wm_log_var_max)).clamp_min(1e-2)
        z_ref = ((dx_obs_t - dx_del.float()) * eff_v) / std_0
        n_v = eff_v.sum(dim=(-1, -2)).clamp_min(1.0)
        ref_e = torch.sqrt((z_ref * z_ref).sum(dim=(-1, -2)) / n_v)[0].detach().cpu().numpy()

        # Hold mask from zero-drift reference energy
        hold_mask = np.zeros(g_len, dtype=np.int8)
        rem = 0
        for t in range(g_len):
            if float(ref_e[t]) > float(cfg.precursor_gate_z):
                rem = int(cfg.hold_window_steps)
            if rem > 0:
                hold_mask[t] = 1
                rem -= 1

        # Transient shot-local Fast-LoRA over Block-2 output projection (strictly restored!)
        target_param = net.block2.t_out.weight
        snap = target_param.detach().clone()
        orig_rg = bool(target_param.requires_grad)
        r_f = int(cfg.fast_lora_rank)
        d_out, d_in = target_param.shape
        A_f = nn.Parameter(torch.randn(r_f, d_in, device=dev) * (1.0 / math.sqrt(d_in)))
        B_f = nn.Parameter(torch.zeros(d_out, r_f, device=dev))
        opt = torch.optim.SGD([A_f, B_f], lr=float(cfg.fast_lora_lr))

        chunk = 32
        steps_done = 0
        z_out = np.zeros(g_len, dtype=np.float64)
        z_zero_np = z_0[0].detach().cpu().numpy().astype(np.float64)
        delta_peak = 0.0
        try:
            target_param.requires_grad_(False)
            for s in range(0, g_len, chunk):
                e = min(g_len, s + chunk)
                with torch.no_grad():
                    delta_w = (B_f @ A_f) * (2.0 / float(r_f))
                    delta_peak = max(delta_peak, float(delta_w.norm().item()))
                    target_param.copy_(snap + delta_w)
                    h2_c = net.forward_block2(h1[:, :e], use_slow_lora=use_slow_lora)
                    tc_all = basis.get("temp_ctx")
                    xa_all = basis.get("x_asinh")
                    z_c = net.risk_head.forward_base(
                        h2_c[:, s:e],
                        basis["p_prior_active"][:, s:e],
                        basis["g_prior_active"][:, s:e],
                        (tc_all[:, s:e] if tc_all is not None else None),
                        x_asinh=(xa_all[:, s:e] if xa_all is not None else None),
                        use_slow_head=use_slow_lora,
                    )
                    z_out[s:e] = z_c[0].detach().cpu().numpy().astype(np.float64)

                # Update strictly on quiet frames <= e for next chunk
                q_mask = (hold_mask[s:e] == 0).astype(np.float32)
                if q_mask.sum() >= 4:
                    q_t = torch.from_numpy(q_mask).to(device=dev).view(1, e - s, 1, 1)
                    opt.zero_grad(set_to_none=True)
                    # Differentiable surrogate through h2 residual shift
                    h2_cur = h2_0[:, :e] + torch.matmul(h2_0[:, :e], (B_f @ A_f).T) * (0.25 / float(r_f))
                    dx_p, lv_p, _, _ = net.wm_head(h2_cur)
                    dx_p_del, arr_c = align_multihorizon_tensor_to_obs(dx_p, cfg.horizons_ms, cfg.stride)
                    lv_p_del, _ = align_multihorizon_tensor_to_obs(lv_p, cfg.horizons_ms, cfg.stride)
                    loss_wm = compute_multihorizon_wm_loss(
                        dx_p_del[:, s:e],
                        lv_p_del[:, s:e],
                        dx_obs_t[:, s:e],
                        v_obs_t[:, s:e] * arr_c[:, s:e] * q_t,
                        log_var_min=cfg.wm_log_var_min,
                    )
                    if loss_wm.requires_grad and torch.isfinite(loss_wm):
                        loss_wm.backward()
                        torch.nn.utils.clip_grad_norm_([A_f, B_f], 1.0)
                        opt.step()
                        steps_done += 1
        finally:
            with torch.no_grad():
                target_param.copy_(snap)
            target_param.requires_grad_(orig_rg)

        in_hold_b = hold_mask > 0
        z_out = np.clip(z_out, -cfg.logit_clip, cfg.logit_clip)
        z_out = np.where(in_hold_b, np.maximum(z_out, z_zero_np), z_out)
        intra_delta = z_out - z_zero_np
        return {
            "total_logit": z_out,
            "zero_drift_logit": z_zero_np,
            "intra_delta_logit": intra_delta,
            "ref_innovation_energy": ref_e.astype(np.float32),
            "hold_window_mask": hold_mask,
            "rls_steps": int(steps_done),
            "hold_coverage_frac": float(in_hold_b.mean()),
            "neg_calib_steps": int((intra_delta < -1e-6).sum()),
            "delta_l2_norm_peak": float(delta_peak),
            "rls_flops_per_step": 0,
        }


# ---------------------------------------------------------------------------
# Clause C-3: Truncated Soft-Tail `q80-q97` `pAUC10` Pairwise Ranking Loss
# ---------------------------------------------------------------------------


def truncated_soft_tail_pauc_loss(
    pos_peaks: torch.Tensor,
    neg_peaks: torch.Tensor,
    *,
    q_lo: float = 0.80,
    q_hi: float = 0.97,
    global_pair_frac: float = 0.25,
    min_normals_for_tail: int = 30,
    margin: float = 0.50,
    temp: float = 1.0,
) -> torch.Tensor:
    """Anti-outlier truncated soft-tail `pAUC10` pairwise ranking loss (Clause C-3).

    - Estimates `q80` and `q97` strictly from historical normal shots in the current fit window.
    - Focuses `(1 - global_pair_frac)` weight on hard negatives inside `[q80, q97]` while capping/
      downweighting extreme top-2% outliers (`> q97`) so sensor glitches/label noise cannot hijack
      gradients during cold start.
    - Blends `global_pair_frac` (25%) global pairwise ranking to preserve overall AUROC calibration.
    - Automatically falls back to 100% global pairwise ranking when `len(neg_peaks) < 30`.
    """
    if pos_peaks.numel() == 0 or neg_peaks.numel() == 0:
        return (pos_peaks.sum() + neg_peaks.sum()) * 0.0

    # Pairwise margin logistic loss: log(1 + exp(-(s_pos - s_neg - margin) / temp))
    diff = (pos_peaks[:, None] - neg_peaks[None, :] - float(margin)) / max(float(temp), 0.1)
    pair_loss = F.softplus(-diff)  # (N_pos, N_neg)

    n_neg = int(neg_peaks.numel())
    loss_global = pair_loss.mean()
    if n_neg < int(min_normals_for_tail):
        return loss_global

    with torch.no_grad():
        neg_det = neg_peaks.detach().float()
        v_lo = torch.quantile(neg_det, float(q_lo))
        v_hi = torch.quantile(neg_det, float(q_hi))
        spread = (v_hi - v_lo).clamp_min(0.25)
        # Soft ramp in [q80, q97], smoothly capped & downweighted (0.20x) above q97!
        w_ramp = torch.sigmoid((neg_det - v_lo) / (0.35 * spread))
        w_out = torch.where(neg_det > v_hi, torch.full_like(neg_det, 0.20), torch.ones_like(neg_det))
        w_tail = (w_ramp * w_out).clamp_min(1e-4)
        w_tail = w_tail / w_tail.sum()

    loss_tail = (pair_loss * w_tail[None, :]).sum(dim=1).mean()
    g_w = float(np.clip(global_pair_frac, 0.0, 1.0))
    return (1.0 - g_w) * loss_tail + g_w * loss_global


# ---------------------------------------------------------------------------
# Shot History Record & End-to-End Unified Online Model (`PhysTTUnifiedModel`)
# ---------------------------------------------------------------------------


@dataclass
class _UnifiedHistoryRecord:
    shot_id: int
    is_disrupt: bool
    down_time: float | None
    times: np.ndarray
    X: np.ndarray              # (G, 65) float32
    fm: np.ndarray             # (G, 3) float32
    stratum_seq: np.ndarray    # (G,) int8
    dominant_stratum: int
    wm_targets: MultiHorizonWMTargets
    cached_h1: np.ndarray | None = None  # (G, 6, d) float32 when Block-1 is invariant
    source_peak_logit: float = 0.0
    peak_idx: int = 0
    second_peak_idx: int = 0
    was_fp: bool = False


def _unbiased_smooth_peak(z: torch.Tensor, beta: float = 4.0) -> torch.Tensor:
    """Length-invariant smooth max matching deployed `max(z)` without `-log(L)` distortion."""
    if z.numel() <= 1:
        return z.squeeze()
    lse = torch.logsumexp(z * float(beta), dim=0) / float(beta)
    return 0.5 * z.max() + 0.5 * lse


def _trim_jtext_normal_rampdown_slice(
    X: np.ndarray,
    fm: np.ndarray,
    times: np.ndarray,
    wm: MultiHorizonWMTargets,
    excl_ms: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, MultiHorizonWMTargets]:
    """Exclude planned J-TEXT normal ramp-down tail (`last excl_ms`) ONLY during J-TEXT `fit_source`."""
    n = len(X)
    if n <= 6 or excl_ms <= 0.0:
        return X, fm, times, wm
    cutoff = float(times[-1]) - float(excl_ms) / 1000.0
    keep = np.flatnonzero(times <= cutoff)
    min_keep = min(n, max(6, math.ceil(0.60 * n)))
    end_idx = int(keep[-1]) + 1 if len(keep) >= min_keep else min_keep
    wm_tr = MultiHorizonWMTargets(
        horizons_ms=wm.horizons_ms,
        stride=wm.stride,
        dx_obs=wm.dx_obs[:end_idx],
        valid_obs=wm.valid_obs[:end_idx],
        dx_fut=wm.dx_fut[:end_idx],
        valid_fut=wm.valid_fut[:end_idx],
        t_grid_ms=wm.t_grid_ms[:end_idx],
        causal_ip_band_seq=wm.causal_ip_band_seq[:end_idx],
        causal_fault_any_seq=wm.causal_fault_any_seq[:end_idx],
        causal_stratum_seq=wm.causal_stratum_seq[:end_idx],
        causal_ip_rel_seq=wm.causal_ip_rel_seq[:end_idx],
    )
    return X[:end_idx], fm[:end_idx], times[:end_idx], wm_tr


def _timely_valid_mask(times: np.ndarray, down_time: float | None, deadline_ms: float) -> np.ndarray:
    """Strictly `t < down_time - deadline_ms / 1000.0` mask for training positive peaks."""
    n = len(times)
    if down_time is None or n == 0:
        return np.ones(n, dtype=bool)
    cutoff = float(down_time) - float(deadline_ms) * 1e-3 - 1e-9
    return np.asarray(times, dtype=np.float64) < cutoff


class PhysTTUnifiedModel:
    """End-to-end zero-leakage source training, intra-shot `LCA-RLS`, & tail-block slow evolution."""

    def __init__(self, cfg: PhysTTUnifiedConfig) -> None:
        self.cfg = cfg
        self.device = _resolve_device(cfg.device)
        torch.manual_seed(int(cfg.seed))
        np.random.seed(int(cfg.seed))
        self.net = PhysTTUnifiedNet(cfg).to(self.device)
        self.lca_rls = LatentCoupledAnalyticRLS(cfg)
        self.fast_lora = FastLoRAIntraAdapter(cfg)

        self._version: int = 0
        self._slow_alpha: float = 0.0
        self._shots_since_refit: int = 0
        self._total_revealed: int = 0
        self._frozen_sha256: str = ""
        self._history: list[_UnifiedHistoryRecord] = []
        self._source_bank: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = []  # (X, fm, z_src, is_dis)

        self.calibrator = UnifiedTailPrequentialCalibrator(
            UnifiedCalibratorConfig(
                alpha_target=float(cfg.cal_alpha_target),
                window_w=int(cfg.cal_window_w),
                aci_gamma=float(cfg.cal_aci_gamma),
                persistence_steps=int(cfg.cal_persistence_steps),
            )
        )

    @property
    def version(self) -> int:
        return self._version

    @property
    def frozen_backbone_sha256(self) -> str:
        return self._frozen_sha256

    def _window_slice_for_train(
        self,
        X: np.ndarray,
        fm: np.ndarray,
        times: np.ndarray,
        wm: MultiHorizonWMTargets,
        is_disrupt: bool,
        down_time: float | None,
        deadline_ms: float,
        *,
        anchor_idx: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
        """Select a bounded causal window `(<= max_train_seq_len)` preserving strictly timely tail.

        Clause C zero-leakage invariant: if a disruptive shot has ZERO frames strictly before
        `down_time - deadline_ms`, returns an empty slice `(0, 0)` so post-deadline frames are
        NEVER used as positive supervision!
        For long normal shots (`g_len > max_l`), when `anchor_idx` (e.g. historical FP peak) is
        provided, anchors the causal window around the true hard-negative peak!
        """
        g_len = len(X)
        max_l = int(self.cfg.max_train_seq_len)
        if is_disrupt and down_time is not None:
            valid_t = _timely_valid_mask(times, down_time, deadline_ms)
            if not valid_t.any():
                return (
                    X[:0],
                    fm[:0],
                    times[:0],
                    wm.dx_fut[:0],
                    wm.valid_fut[:0],
                    wm.dx_obs[:0],
                    wm.valid_obs[:0],
                    0,
                    0,
                )
            end = int(np.where(valid_t)[0][-1]) + 1
            start = max(0, end - max_l)
        else:
            if g_len <= max_l:
                start, end = 0, g_len
            elif anchor_idx is not None:
                a_i = int(np.clip(anchor_idx, 0, g_len - 1))
                end = min(g_len, max(max_l, a_i + 16))
                start = max(0, end - max_l)
            else:
                start, end = g_len - max_l, g_len

        return (
            X[start:end],
            fm[start:end],
            times[start:end],
            wm.dx_fut[start:end],
            wm.valid_fut[start:end],
            wm.dx_obs[start:end],
            wm.valid_obs[start:end],
            int(start),
            int(end),
        )

    def fit_source(
        self,
        shots: Sequence[tuple[int, PhysV5ShotData, MultiHorizonWMTargets, bool, float | None]],
        *,
        val_shots: Sequence[tuple[int, PhysV5ShotData, MultiHorizonWMTargets, bool, float | None]] | None = None,
        deadline_ms: float | None = None,
    ) -> dict[str, Any]:
        """Train unified single-backbone + MH-WM + coupled bases `(U, W)` strictly on source shots."""
        cfg = self.cfg
        dl_ms = float(cfg.source_deadline_ms if deadline_ms is None else deadline_ms)
        torch.manual_seed(int(cfg.seed))
        rng = np.random.default_rng(int(cfg.seed))

        # Freeze slow LoRA & slow PLE during source pretraining (they stay strictly 0 at Shot #1)
        self.net.reset_slow_parameters()
        slow_ids = {id(p) for p in self.net.slow_parameters()}
        train_params = [p for p in self.net.parameters() if p.requires_grad and id(p) not in slow_ids]
        for p in self.net.slow_parameters():
            p.requires_grad_(False)

        opt = torch.optim.AdamW(train_params, lr=float(cfg.source_lr), weight_decay=float(cfg.source_weight_decay))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(cfg.source_epochs)))

        # Pre-prepare source arrays
        prepared = []
        is_jtext_source = dl_ms <= 15.0
        for sid, sd, wm, is_dis, dt in shots:
            X = ensure_phys65_np(sd.X)
            fm = np.asarray(sd.fault_masks, dtype=np.float32)
            tm = np.asarray(sd.times_grid, dtype=np.float64)
            wm_use = wm
            # Exclude planned J-TEXT normal ramp-down tail (last 120 ms) ONLY on J-TEXT source training!
            if is_jtext_source and (not is_dis) and float(cfg.jtext_normal_rampdown_excl_ms) > 0.0:
                X, fm, tm, wm_use = _trim_jtext_normal_rampdown_slice(
                    X, fm, tm, wm, float(cfg.jtext_normal_rampdown_excl_ms)
                )
            if len(X) < 4:
                continue
            prepared.append((int(sid), X, fm, tm, wm_use, bool(is_dis), dt))

        best_val_score = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        history_log: list[dict[str, float]] = []

        for ep in range(int(cfg.source_epochs)):
            self.net.train()
            order = rng.permutation(len(prepared))
            ep_loss = 0.0
            ep_wm = 0.0
            ep_rank = 0.0
            n_batches = 0

            bs = max(4, int(cfg.source_batch_shots))
            for b0 in range(0, len(order), bs):
                batch_idx = order[b0 : b0 + bs]
                opt.zero_grad(set_to_none=True)

                pos_peaks: list[torch.Tensor] = []
                neg_peaks: list[torch.Tensor] = []
                wm_losses: list[torch.Tensor] = []
                bce_losses: list[torch.Tensor] = []
                U_mat = self.net.wm_head.spectral_normalized_U()
                W_mat = self.net.wm_head.basis_W

                for idx in batch_idx:
                    _sid, X, fm, tm, wm, is_dis, dt = prepared[int(idx)]
                    rand_anchor = (
                        int(rng.integers(0, len(X)))
                        if ((not is_dis) and len(X) > int(cfg.max_train_seq_len))
                        else None
                    )
                    Xw, fmw, tmw, dxf, vlf, dxo, vlo, _s0, _e0 = self._window_slice_for_train(
                        X, fm, tm, wm, is_dis, dt, dl_ms, anchor_idx=rand_anchor
                    )
                    if len(Xw) < 4:
                        continue
                    xt = torch.from_numpy(Xw).unsqueeze(0).to(self.device)
                    fmt = torch.from_numpy(fmw).unsqueeze(0).to(self.device)
                    # Cross-tokamak sensor robustness augmentation (Gaussian noise + random channel dropout)
                    if float(cfg.source_input_noise_std) > 0.0:
                        xt = xt + torch.randn_like(xt) * float(cfg.source_input_noise_std)
                    if float(cfg.source_feature_drop_prob) > 0.0:
                        keep_ch = (
                            torch.rand((1, 1, xt.shape[2]), device=self.device) >= float(cfg.source_feature_drop_prob)
                        ).to(xt.dtype)
                        xt = xt * keep_ch
                    out = self.net.forward_full(xt, fmt, use_slow=False)

                    h2 = out["h2"]
                    dx_hat = out["dx_hat"]
                    log_var = out["log_var"]
                    l_cov = out["l_cov"]
                    wm_ctx = out["wm_ctx"]
                    z_base = out["z_base"]
                    assert h2 is not None and dx_hat is not None and log_var is not None and wm_ctx is not None and z_base is not None

                    # 1. Multi-horizon heteroscedastic world-model future forecast loss
                    dxf_t = torch.from_numpy(dxf).unsqueeze(0).to(self.device)
                    vlf_t = torch.from_numpy(vlf).unsqueeze(0).to(self.device)
                    lw = compute_multihorizon_wm_loss(
                        dx_hat, log_var, dxf_t, vlf_t, l_cov=l_cov, log_var_min=cfg.wm_log_var_min
                    )
                    # Also regularize coupled basis (W, U) to align with observed residual covariance
                    dxo_t = torch.from_numpy(dxo).unsqueeze(0).to(self.device)
                    vlo_t = torch.from_numpy(vlo).unsqueeze(0).to(self.device)
                    dx_del, arr_m = align_multihorizon_tensor_to_obs(dx_hat.detach(), cfg.horizons_ms, cfg.stride)
                    lv_del, _ = align_multihorizon_tensor_to_obs(log_var.detach(), cfg.horizons_ms, cfg.stride)
                    eff_v = vlo_t * arr_m
                    std_del = torch.exp(0.5 * lv_del.clamp(cfg.wm_log_var_min, cfg.wm_log_var_max)).clamp_min(1e-2)
                    res_obs = (dxo_t - dx_del) * eff_v
                    # Project residual through W^T to train low-rank drift subspace W jointly with [WM-RES]
                    res_flat = res_obs.reshape(1, len(Xw), -1)  # (1, L, m)
                    delta_est = torch.matmul(res_flat, W_mat) / (W_mat.pow(2).sum(dim=0, keepdim=True) + 2.0)
                    delta_est = torch.cat([torch.zeros_like(delta_est[:, :1, :]), delta_est[:, :-1, :]], dim=1)
                    recon_res = torch.matmul(delta_est, W_mat.T).view_as(res_obs)
                    l_basis = ((res_obs - recon_res).pow(2) * eff_v).sum() / eff_v.sum().clamp_min(1.0)
                    wm_losses.append(lw + 0.25 * l_basis)

                    # 2. Train single zero-centered [WM-RES] token with causal excess surprise & channel-mask invariance!
                    # Randomly mask MNM (p=0.50) + 1-2 channels (p=0.25) so [WM-RES] is invariant to EAST missing sensors
                    eff_v_aug = eff_v
                    if rng.random() < 0.50:
                        eff_v_aug = eff_v_aug.clone()
                        eff_v_aug[:, :, :, IDX_MNM] = 0.0
                    if rng.random() < 0.25:
                        if eff_v_aug is eff_v:
                            eff_v_aug = eff_v_aug.clone()
                        drop_c = rng.integers(0, N_WM_CHANNELS, size=2)
                        for dc in drop_c:
                            eff_v_aug[:, :, :, int(dc)] = 0.0
                    res_post = (res_obs - recon_res.detach()) * eff_v_aug
                    z_pre = (res_post / std_del).clamp(-6.0, 6.0)
                    # Causal running baseline (16-step left-padded strictly past avg) matching test-time calm EMA!
                    z_abs_raw = z_pre.abs().clamp(0.0, 3.0)
                    b_s, l_s, k_s, c_s = z_abs_raw.shape
                    if l_s > 1:
                        za_flat = z_abs_raw.permute(0, 2, 3, 1).reshape(b_s * k_s * c_s, 1, l_s)
                        w_ema = min(16, l_s)
                        # Shift right by 1 so frame t baseline uses strictly <= t - 1!
                        za_prev = torch.cat([torch.zeros_like(za_flat[:, :, :1]), za_flat[:, :, :-1]], dim=2)
                        base_flat = F.avg_pool1d(F.pad(za_prev, (w_ema - 1, 0), mode="replicate"), kernel_size=w_ema, stride=1)
                        z_base_ema = base_flat.reshape(b_s, k_s, c_s, l_s).permute(0, 3, 1, 2)
                    else:
                        z_base_ema = torch.zeros_like(z_abs_raw)
                    z_abs = (z_pre.abs() - z_base_ema).clamp(0.0, 6.0) * eff_v_aug
                    z_signed = torch.sign(z_pre) * z_abs
                    h_e = torch.sqrt(
                        (z_abs * z_abs).sum(dim=-1) / eff_v_aug.sum(dim=-1).clamp_min(1.0)
                    )
                    wm_ctx_ad = wm_ctx + torch.matmul(delta_est.clamp(-3.0, 3.0), U_mat.T)
                    if rng.random() < 0.30:
                        z_tot = z_base
                    else:
                        d_wm = self.net.risk_head.forward_wm_signed_delta(
                            h2, wm_ctx_ad, z_signed, z_abs, h_e, wm_ctx_base=wm_ctx
                        )
                        z_tot = (z_base + d_wm).clamp(-cfg.logit_clip, cfg.logit_clip)

                    # Length-invariant smooth shot-level peak (no -log(L) distortion across short vs long shots!)
                    peak = _unbiased_smooth_peak(z_tot[0], beta=4.0)
                    if is_dis:
                        pos_peaks.append(peak)
                        # Step-level supervision on timely pre-disruption tail (last 300 ms before cutoff)
                        if dt is not None:
                            lead_s = float(dt) - tmw
                            near_m = (lead_s > dl_ms * 1e-3) & (lead_s <= 0.35)
                            if near_m.any():
                                near_idx = torch.from_numpy(np.where(near_m)[0]).to(self.device)
                                bce_losses.append(
                                    F.binary_cross_entropy_with_logits(
                                        z_tot[0].index_select(0, near_idx),
                                        torch.ones(len(near_idx), device=self.device),
                                    )
                                )
                    else:
                        neg_peaks.append(peak)
                        # Top-K step FP suppression on safe shots
                        k_top = min(8, len(Xw))
                        top_v = torch.topk(z_tot[0], k=k_top).values
                        bce_losses.append(
                            F.binary_cross_entropy_with_logits(top_v, torch.zeros_like(top_v))
                        )

                if not wm_losses:
                    continue
                l_wm_mean = torch.stack(wm_losses).mean()
                l_bce_mean = torch.stack(bce_losses).mean() if bce_losses else l_wm_mean * 0.0
                if pos_peaks and neg_peaks:
                    l_rank = truncated_soft_tail_pauc_loss(
                        torch.stack(pos_peaks),
                        torch.stack(neg_peaks),
                        q_lo=cfg.slow_soft_tail_q_lo,
                        q_hi=cfg.slow_soft_tail_q_hi,
                        global_pair_frac=cfg.slow_global_pair_frac,
                        min_normals_for_tail=cfg.slow_min_normals_for_tail,
                    )
                else:
                    l_rank = l_wm_mean * 0.0

                loss = l_rank + 0.50 * l_bce_mean + float(cfg.source_wm_loss_weight) * l_wm_mean
                loss.backward()
                torch.nn.utils.clip_grad_norm_(train_params, 1.5)
                opt.step()

                ep_loss += float(loss.detach().item())
                ep_wm += float(l_wm_mean.detach().item())
                ep_rank += float(l_rank.detach().item())
                n_batches += 1

            sched.step()
            row = {
                "epoch": float(ep + 1),
                "loss": ep_loss / max(1, n_batches),
                "wm_loss": ep_wm / max(1, n_batches),
                "rank_loss": ep_rank / max(1, n_batches),
            }
            if val_shots:
                v_auc = self._eval_auroc_quick(val_shots, deadline_ms=dl_ms)
                row["val_auroc"] = v_auc
                if v_auc >= best_val_score:
                    best_val_score = v_auc
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            history_log.append(row)

        if best_state is not None:
            self.net.load_state_dict(best_state, strict=True)

        # Permanently freeze all source backbone weights (except authorized slow adapters)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        for p in self.net.slow_parameters():
            p.requires_grad_(True)
        self._frozen_sha256 = self.net.frozen_backbone_sha256()

        # Populate source replay bank (for J-TEXT logit distillation) and source fallback threshold
        self._build_source_bank_and_fallback(prepared, dl_ms=dl_ms)
        return {
            "n_train_shots": len(prepared),
            "best_val_auroc": float(best_val_score),
            "frozen_backbone_sha256": self._frozen_sha256,
            "source_fallback_threshold": float(self.calibrator._source_fallback),
            "epochs": history_log,
        }

    @torch.no_grad()
    def _eval_auroc_quick(
        self,
        shots: Sequence[tuple[int, PhysV5ShotData, MultiHorizonWMTargets, bool, float | None]],
        *,
        deadline_ms: float,
    ) -> float:
        self.net.eval()
        ys: list[int] = []
        scs: list[float] = []
        for _sid, sd, wm, is_dis, dt in shots:
            if len(sd.X) == 0:
                continue
            out = self.score_shot(sd, wm)
            tm = np.asarray(sd.times_grid, dtype=np.float64)
            if is_dis and dt is not None:
                m = _timely_valid_mask(tm, dt, deadline_ms)
                pk = float(np.max(out.total_logit[m])) if m.any() else -12.0
            else:
                pk = float(np.max(out.total_logit))
            ys.append(1 if is_dis else 0)
            scs.append(pk)
        if len(set(ys)) < 2:
            return 0.5
        return float(roc_auc_score(ys, scs))

    @torch.no_grad()
    def _build_source_bank_and_fallback(
        self,
        prepared: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, MultiHorizonWMTargets, bool, float | None]],
        *,
        dl_ms: float,
    ) -> None:
        self.net.eval()
        self._source_bank.clear()
        n_bank = min(int(self.cfg.slow_source_bank_shots), len(prepared))
        step = max(1, len(prepared) // max(1, n_bank))
        safe_peaks: list[float] = []
        for item in prepared[::step][:n_bank]:
            _sid, X, fm, tm, wm, is_dis, dt = item
            Xw, fmw, _tmw, *_ = self._window_slice_for_train(X, fm, tm, wm, is_dis, dt, dl_ms)
            if len(Xw) < 4:
                continue
            xt = torch.from_numpy(Xw).unsqueeze(0).to(self.device)
            fmt = torch.from_numpy(fmw).unsqueeze(0).to(self.device)
            out = self.net.forward_full(xt, fmt, use_slow=False)
            z_src = out["z_base"][0].detach().cpu().numpy().astype(np.float32)  # type: ignore[index]
            self._source_bank.append((Xw.astype(np.float32), fmw.astype(np.float32), z_src, bool(is_dis)))
            if not is_dis:
                safe_peaks.append(self.calibrator.persistent_peak(z_src))
        if safe_peaks:
            q_fb = float(np.quantile(safe_peaks, 1.0 - float(self.cfg.cal_alpha_target)))
            self.calibrator.set_source_fallback(q_fb)

    def reset_target_stream(self) -> None:
        """Reset all target-stream online state cleanly to Shot #1 (zero target memory)."""
        self.net.reset_slow_parameters()
        self._version = 0
        self._slow_alpha = 0.0
        self._shots_since_refit = 0
        self._total_revealed = 0
        self._history.clear()
        fb = float(self.calibrator._source_fallback)
        self.calibrator = UnifiedTailPrequentialCalibrator(
            UnifiedCalibratorConfig(
                alpha_target=float(self.cfg.cal_alpha_target),
                window_w=int(self.cfg.cal_window_w),
                aci_gamma=float(self.cfg.cal_aci_gamma),
                source_fallback_threshold=fb,
                persistence_steps=int(self.cfg.cal_persistence_steps),
            )
        )

    def score_shot(
        self,
        sd: PhysV5ShotData,
        wm_targets: MultiHorizonWMTargets,
        *,
        _cached_h1: torch.Tensor | None = None,
    ) -> UnifiedShotScoreOutput:
        """Strictly causal per-shot scoring (`<= t` only; zero future peeking; zero state leak)."""
        cfg = self.cfg
        self.net.eval()
        X = ensure_phys65_np(sd.X)
        fm = np.asarray(sd.fault_masks, dtype=np.float32)
        g_len = len(X)
        if g_len == 0:
            empty64 = np.empty(0, dtype=np.float64)
            return UnifiedShotScoreOutput(
                total_logit=empty64,
                zero_drift_logit=empty64,
                intra_delta_logit=empty64,
                ref_innovation_energy=np.empty(0, dtype=np.float32),
                hold_window_mask=np.empty(0, dtype=np.int8),
                rls_steps=0,
                hold_coverage_frac=0.0,
                neg_calib_steps=0,
                delta_l2_norm_peak=0.0,
                rls_flops_per_step=0,
                model_version=int(self._version),
                slow_adapt_site=str(cfg.slow_adapt_site),
            )

        has_slow = bool(cfg.use_slow_inter and self._version > 0)
        use_fl = bool(has_slow and cfg.slow_adapt_site == "first_layer_rank4")
        use_b2 = bool(has_slow and cfg.slow_adapt_site == "block2_lora_ple")
        use_ple = bool(has_slow and cfg.slow_adapt_site == "block2_lora_ple" and cfg.use_ple_slope_adapt)

        with torch.no_grad():
            xt = torch.from_numpy(X).unsqueeze(0).to(self.device)
            fmt = torch.from_numpy(fm).unsqueeze(0).to(self.device)
            if _cached_h1 is not None and not use_fl:
                ple_delta = self.net.slow_ple_slope_delta if use_ple else None
                basis = self.net.tokenizer.encode_universal_basis_and_prior(
                    xt, fault_masks=fmt, slow_mono_delta=ple_delta
                )
                basis["temp_ctx"] = compute_causal_temp_ctx_torch(basis["s_path"], basis["s_glob"])
                h1 = _cached_h1.to(device=self.device, dtype=torch.float32)
            else:
                h1, basis = self.net.encode_h1(
                    xt, fault_masks=fmt, use_slow_ple=use_ple, use_first_layer_lora=use_fl
                )
            h2 = self.net.forward_block2(h1, use_slow_lora=use_b2)
            dx_hat, log_var, _l_cov, wm_ctx = self.net.wm_head(h2)
            z_base = self.net.risk_head.forward_base(
                h2,
                basis["p_prior_active"],
                basis["g_prior_active"],
                basis.get("temp_ctx"),
                x_asinh=basis.get("x_asinh"),
                use_slow_head=has_slow,
                slow_alpha=(self._slow_alpha if has_slow else 0.0),
            )

        if cfg.use_intra_wm and cfg.intra_method == "lca_rls":
            res = self.lca_rls.run_shot(self.net, h2, dx_hat, log_var, wm_ctx, z_base, wm_targets)
        elif cfg.use_intra_wm and cfg.intra_method == "fast_lora":
            res = self.fast_lora.run_shot(self.net, h1, basis, wm_targets, use_slow_lora=use_b2)
        else:
            z0 = np.clip(z_base[0].detach().cpu().numpy().astype(np.float64), -cfg.logit_clip, cfg.logit_clip)
            res = {
                "total_logit": z0,
                "zero_drift_logit": z0,
                "intra_delta_logit": np.zeros(g_len, dtype=np.float64),
                "ref_innovation_energy": np.zeros(g_len, dtype=np.float32),
                "hold_window_mask": np.zeros(g_len, dtype=np.int8),
                "rls_steps": 0,
                "hold_coverage_frac": 0.0,
                "neg_calib_steps": 0,
                "delta_l2_norm_peak": 0.0,
                "rls_flops_per_step": 0,
            }

        return UnifiedShotScoreOutput(
            total_logit=res["total_logit"],
            zero_drift_logit=res["zero_drift_logit"],
            intra_delta_logit=res["intra_delta_logit"],
            ref_innovation_energy=res["ref_innovation_energy"],
            hold_window_mask=res["hold_window_mask"],
            rls_steps=int(res["rls_steps"]),
            hold_coverage_frac=float(res["hold_coverage_frac"]),
            neg_calib_steps=int(res["neg_calib_steps"]),
            delta_l2_norm_peak=float(res["delta_l2_norm_peak"]),
            rls_flops_per_step=int(res["rls_flops_per_step"]),
            model_version=int(self._version),
            slow_adapt_site=str(cfg.slow_adapt_site),
        )

    def predict_and_decide(
        self,
        sd: PhysV5ShotData,
        wm_targets: MultiHorizonWMTargets,
    ) -> tuple[UnifiedShotScoreOutput, ShotAlarmDecision]:
        """Full pre-reveal causal inference: score shot + apply locked 6-stratum prequential threshold."""
        score_out = self.score_shot(sd, wm_targets)
        g_len = len(score_out.total_logit)
        times = np.asarray(sd.times_grid[:g_len], dtype=np.float64)
        strata = np.asarray(wm_targets.causal_stratum_seq[:g_len], dtype=np.int8)
        decision = self.calibrator.evaluate_shot(score_out.total_logit, times, strata)
        return score_out, decision

    def _refit_interval(self) -> int:
        cfg = self.cfg
        if self._total_revealed < int(cfg.slow_mid_after_shots):
            return int(cfg.slow_refit_every_early)
        if self._total_revealed < int(cfg.slow_late_after_shots):
            return int(cfg.slow_refit_every_mid)
        return int(cfg.slow_refit_every_late)

    def reveal_and_update(
        self,
        shot_id: int,
        sd: PhysV5ShotData,
        wm_targets: MultiHorizonWMTargets,
        *,
        is_disrupt: bool,
        down_time: float | None,
        score_out: UnifiedShotScoreOutput,
        decision: ShotAlarmDecision,
        deadline_ms: float | None = None,
    ) -> dict[str, Any]:
        """Strictly post-reveal update: Dual ACI -> prequential pool -> optional tail-block slow refit."""
        cfg = self.cfg
        dl_ms = float(cfg.target_deadline_ms if deadline_ms is None else deadline_ms)

        # 1. Update Dual ACI & same-version prequential pool (normal shots only!)
        self.calibrator.update_on_resolved_shot(
            is_disrupt=bool(is_disrupt),
            alarmed=bool(decision.alarmed),
            full_shot_peak_score=float(decision.timely_peak_all),
            stratum_id=int(decision.dominant_stratum),
            shot_model_version=int(score_out.model_version),
        )

        # 2. Append resolved shot to causal history buffer (with cached h1 if Block-1 is invariant)
        X = ensure_phys65_np(sd.X)
        fm = np.asarray(sd.fault_masks, dtype=np.float32)
        g_len = len(X)
        cached_h1_np: np.ndarray | None = None
        if cfg.use_slow_inter and cfg.slow_adapt_site == "block2_lora_ple" and g_len > 0:
            with torch.no_grad():
                xt = torch.from_numpy(X).unsqueeze(0).to(self.device)
                fmt = torch.from_numpy(fm).unsqueeze(0).to(self.device)
                h1, _ = self.net.encode_h1(xt, fault_masks=fmt, use_slow_ple=False, use_first_layer_lora=False)
                cached_h1_np = h1[0].detach().cpu().to(torch.float32).numpy()

        env_z = causal_persist_envelope(score_out.total_logit, int(cfg.cal_persistence_steps)) if g_len > 0 else np.empty(0)
        p1_idx = int(np.argmax(env_z)) if g_len > 0 else 0
        p2_idx = p1_idx
        if g_len > 160:
            masked_env = env_z.copy()
            lo_m = max(0, p1_idx - 128)
            hi_m = min(g_len, p1_idx + 128)
            masked_env[lo_m:hi_m] = -1e9
            if float(np.max(masked_env)) > -1e8:
                p2_idx = int(np.argmax(masked_env))
        rec = _UnifiedHistoryRecord(
            shot_id=int(shot_id),
            is_disrupt=bool(is_disrupt),
            down_time=(float(down_time) if (is_disrupt and down_time is not None) else None),
            times=np.asarray(sd.times_grid[:g_len], dtype=np.float64),
            X=X,
            fm=fm,
            stratum_seq=np.asarray(wm_targets.causal_stratum_seq[:g_len], dtype=np.int8),
            dominant_stratum=int(decision.dominant_stratum),
            wm_targets=wm_targets,
            cached_h1=cached_h1_np,
            source_peak_logit=float(np.max(score_out.zero_drift_logit)) if g_len > 0 else 0.0,
            peak_idx=p1_idx,
            second_peak_idx=p2_idx,
            was_fp=bool((not is_disrupt) and decision.alarmed),
        )
        self._history.append(rec)
        if len(self._history) > int(cfg.slow_max_history_shots):
            self._history.pop(0)

        self._total_revealed += 1
        self._shots_since_refit += 1

        if not cfg.use_slow_inter:
            return {"refit_happened": False, "version": int(self._version)}

        if self._shots_since_refit < self._refit_interval():
            return {"refit_happened": False, "version": int(self._version)}

        # 3. Clause D zero-hyperparameter adaptive tail-block split:
        #    Fit STRICTLY on `< fit_end_idx`, isolate `[fit_end_idx, k)` for same-version replay!
        can_refit, fit_end_idx, n_cal_normals = compute_adaptive_tail_block_split(
            [r.is_disrupt for r in self._history],
            alpha_target=float(cfg.cal_alpha_target),
            window_w=int(cfg.cal_window_w),
        )
        if not can_refit:
            return {"refit_happened": False, "version": int(self._version), "reason": "insufficient_normals"}

        fit_recs = self._history[:fit_end_idx]
        tail_recs = self._history[fit_end_idx:]
        if not any(r.is_disrupt for r in fit_recs) or not any(not r.is_disrupt for r in fit_recs):
            return {"refit_happened": False, "version": int(self._version), "reason": "single_class_fit_segment"}

        n_fit_normals = sum(1 for r in fit_recs if not r.is_disrupt)
        # Smooth sample-size confidence ramp prevents cold-start overfitting on tiny E1 fit segments!
        self._slow_alpha = float(np.clip((float(n_fit_normals) - 12.0) / 68.0, 0.12, 1.0))
        tel = self._run_slow_refit_on_segment(fit_recs, deadline_ms=dl_ms)
        self._version += 1
        self._shots_since_refit = 0

        # 4. Freeze candidate version & replay EXACT deployed model on isolated tail block `[k-B_k, k)`!
        tail_normal_peaks: list[float] = []
        tail_normal_strata: list[int] = []
        for tr in tail_recs:
            if tr.is_disrupt or len(tr.X) == 0:
                continue
            sd_tr = PhysV5ShotData(
                times_grid=tr.times,
                X=tr.X,
                vde_power=np.zeros(len(tr.X), dtype=np.float32),
                coherence=np.zeros(len(tr.X), dtype=np.float32),
                fault_masks=tr.fm,
                ip_init_A=0.0,
                ip_band="mid",
            )
            h1_cache_t = (
                torch.from_numpy(tr.cached_h1).unsqueeze(0)
                if (tr.cached_h1 is not None and cfg.slow_adapt_site == "block2_lora_ple")
                else None
            )
            out_tr = self.score_shot(sd_tr, tr.wm_targets, _cached_h1=h1_cache_t)
            env_tr = causal_persist_envelope(out_tr.total_logit, int(cfg.cal_persistence_steps))
            if len(env_tr) > 0:
                tr.peak_idx = int(np.argmax(env_tr))
            tail_normal_peaks.append(self.calibrator.persistent_peak(out_tr.total_logit))
            tail_normal_strata.append(int(tr.dominant_stratum))

        n_prefill = self.calibrator.reset_for_new_version(
            self._version,
            tail_normal_peaks,
            tail_normal_strata,
            is_kfold_oof=False,
        )
        tel.update(
            {
                "refit_happened": True,
                "version": int(self._version),
                "fit_shots": len(fit_recs),
                "tail_shots": len(tail_recs),
                "tail_normals_prefilled": int(n_prefill),
                "n_cal_normals_target": int(n_cal_normals),
                "forbids_historical_kfold_oof": bool(FORBIDS_HISTORICAL_KFOLD_OOF),
            }
        )
        return tel

    def _run_slow_refit_on_segment(
        self,
        fit_recs: Sequence[_UnifiedHistoryRecord],
        *,
        deadline_ms: float,
    ) -> dict[str, Any]:
        """Fixed-step warm-started low-rank slow update with truncated soft-tail pAUC10 + source distill."""
        cfg = self.cfg
        slow_params = self.net.slow_parameters()
        for p in self.net.parameters():
            p.requires_grad_(False)
        for p in slow_params:
            p.requires_grad_(True)

        prev_snap = [p.detach().clone() for p in slow_params]
        n_steps = max(1, int(cfg.slow_refit_steps))
        opt = torch.optim.AdamW(slow_params, lr=float(cfg.slow_lr), weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=n_steps, eta_min=float(cfg.slow_lr) * 0.15
        )
        rng = np.random.default_rng(int(cfg.seed) + 1009 * (self._version + 1))

        n_fit_all = len(fit_recs)
        pos_items = [(i, r) for i, r in enumerate(fit_recs) if r.is_disrupt and len(r.X) >= 4]
        neg_items = [(i, r) for i, r in enumerate(fit_recs) if (not r.is_disrupt) and len(r.X) >= 4]
        if not pos_items or not neg_items:
            return {"slow_loss": 0.0, "slow_param_l2": 0.0, "n_slow_params": sum(int(p.numel()) for p in slow_params)}

        pos_recs = [r for _i, r in pos_items]
        neg_recs = [r for _i, r in neg_items]
        # Recency-weighted + hard-FP sampling probabilities strictly inside `fit_recs` (< fit_end_idx)
        pos_w = np.asarray(
            [max(0.25, math.exp(-float(n_fit_all - 1 - i) / 360.0)) for i, _r in pos_items], dtype=np.float64
        )
        pos_p = pos_w / pos_w.sum()
        neg_w = np.asarray(
            [
                max(0.25, math.exp(-float(n_fit_all - 1 - i) / 360.0)) * (2.5 if r.was_fp else 1.0)
                for i, r in neg_items
            ],
            dtype=np.float64,
        )
        neg_p = neg_w / neg_w.sum()

        use_fl = cfg.slow_adapt_site == "first_layer_rank4"
        use_b2 = cfg.slow_adapt_site == "block2_lora_ple"
        use_ple = bool(use_b2 and cfg.use_ple_slope_adapt)
        s_alpha = float(max(0.12, self._slow_alpha))

        self.net.eval()  # Keep dropout deterministic/off for low-variance online updates
        last_loss = 0.0

        for _step in range(n_steps):
            opt.zero_grad(set_to_none=True)
            # Sample balanced recency/hard-FP weighted mini-batch strictly from fit_recs (< k - B_k)!
            n_p = min(24, len(pos_recs))
            n_n = min(48, len(neg_recs))
            sel_p = rng.choice(len(pos_recs), size=n_p, replace=(len(pos_recs) < n_p), p=pos_p)
            sel_n = rng.choice(len(neg_recs), size=n_n, replace=(len(neg_recs) < n_n), p=neg_p)

            pos_peaks: list[torch.Tensor] = []
            neg_peaks: list[torch.Tensor] = []
            bce_terms: list[torch.Tensor] = []

            for idx in sel_p:
                r = pos_recs[int(idx)]
                Xw, fmw, tmw, _dxf, _vlf, _dxo, _vlo, s0, e0 = self._window_slice_for_train(
                    r.X, r.fm, r.times, r.wm_targets, True, r.down_time, deadline_ms
                )
                if len(Xw) < 4:
                    continue
                xt = torch.from_numpy(Xw).unsqueeze(0).to(self.device)
                fmt = torch.from_numpy(fmw).unsqueeze(0).to(self.device)
                if r.cached_h1 is not None and not use_fl:
                    ple_d = self.net.slow_ple_slope_delta if use_ple else None
                    basis = self.net.tokenizer.encode_universal_basis_and_prior(xt, fmt, slow_mono_delta=ple_d)
                    basis["temp_ctx"] = compute_causal_temp_ctx_torch(basis["s_path"], basis["s_glob"])
                    h1 = torch.from_numpy(r.cached_h1[s0:e0]).unsqueeze(0).to(self.device, dtype=torch.float32)
                else:
                    h1, basis = self.net.encode_h1(xt, fmt, use_slow_ple=use_ple, use_first_layer_lora=use_fl)
                h2 = self.net.forward_block2(h1, use_slow_lora=use_b2)
                z = self.net.risk_head.forward_base(
                    h2,
                    basis["p_prior_active"],
                    basis["g_prior_active"],
                    basis.get("temp_ctx"),
                    x_asinh=basis.get("x_asinh"),
                    use_slow_head=True,
                    slow_alpha=s_alpha,
                )[0]
                pos_peaks.append(_unbiased_smooth_peak(z, beta=4.0))
                if r.down_time is not None:
                    lead_s = float(r.down_time) - tmw
                    near_m = (lead_s > deadline_ms * 1e-3) & (lead_s <= 0.45)
                    if near_m.any():
                        n_idx = torch.from_numpy(np.where(near_m)[0]).to(self.device)
                        bce_terms.append(
                            F.binary_cross_entropy_with_logits(
                                z.index_select(0, n_idx),
                                torch.ones(len(n_idx), device=self.device),
                            )
                        )

            for idx in sel_n:
                r = neg_recs[int(idx)]
                u_pick = rng.random()
                if len(r.X) <= int(cfg.max_train_seq_len):
                    anc: int | None = None
                elif u_pick < 0.60:
                    anc = r.peak_idx
                elif u_pick < 0.85:
                    anc = r.second_peak_idx
                else:
                    anc = int(rng.integers(0, len(r.X)))
                Xw, fmw, _tmw, _dxf, _vlf, _dxo, _vlo, s0, e0 = self._window_slice_for_train(
                    r.X, r.fm, r.times, r.wm_targets, False, None, deadline_ms, anchor_idx=anc
                )
                if len(Xw) < 4:
                    continue
                xt = torch.from_numpy(Xw).unsqueeze(0).to(self.device)
                fmt = torch.from_numpy(fmw).unsqueeze(0).to(self.device)
                if r.cached_h1 is not None and not use_fl:
                    ple_d = self.net.slow_ple_slope_delta if use_ple else None
                    basis = self.net.tokenizer.encode_universal_basis_and_prior(xt, fmt, slow_mono_delta=ple_d)
                    basis["temp_ctx"] = compute_causal_temp_ctx_torch(basis["s_path"], basis["s_glob"])
                    h1 = torch.from_numpy(r.cached_h1[s0:e0]).unsqueeze(0).to(self.device, dtype=torch.float32)
                else:
                    h1, basis = self.net.encode_h1(xt, fmt, use_slow_ple=use_ple, use_first_layer_lora=use_fl)
                h2 = self.net.forward_block2(h1, use_slow_lora=use_b2)
                z = self.net.risk_head.forward_base(
                    h2,
                    basis["p_prior_active"],
                    basis["g_prior_active"],
                    basis.get("temp_ctx"),
                    x_asinh=basis.get("x_asinh"),
                    use_slow_head=True,
                    slow_alpha=s_alpha,
                )[0]
                neg_peaks.append(_unbiased_smooth_peak(z, beta=4.0))
                k_top = min(8, len(z))
                top_v = torch.topk(z, k=k_top).values
                bce_terms.append(F.binary_cross_entropy_with_logits(top_v, torch.zeros_like(top_v)))

            if not pos_peaks or not neg_peaks:
                continue

            loss_rank = truncated_soft_tail_pauc_loss(
                torch.stack(pos_peaks),
                torch.stack(neg_peaks),
                q_lo=cfg.slow_soft_tail_q_lo,
                q_hi=cfg.slow_soft_tail_q_hi,
                global_pair_frac=cfg.slow_global_pair_frac,
                min_normals_for_tail=cfg.slow_min_normals_for_tail,
                margin=0.80,
            )
            loss_bce = torch.stack(bce_terms).mean() if bce_terms else loss_rank * 0.0

            # J-TEXT source logit distillation replay (prevents catastrophic forgetting!)
            loss_distill = loss_rank * 0.0
            if self._source_bank and float(cfg.slow_distill_weight) > 0.0:
                n_src = min(6, len(self._source_bank))
                src_sel = rng.choice(len(self._source_bank), size=n_src, replace=False)
                d_terms: list[torch.Tensor] = []
                for si in src_sel:
                    Xs, fms, z_ref_s, _ = self._source_bank[int(si)]
                    xst = torch.from_numpy(Xs).unsqueeze(0).to(self.device)
                    fmst = torch.from_numpy(fms).unsqueeze(0).to(self.device)
                    out_s = self.net.forward_full(xst, fmst, use_slow=True)
                    z_cur_s = out_s["z_base"][0]  # type: ignore[index]
                    z_ref_t = torch.from_numpy(z_ref_s).to(self.device)
                    d_terms.append(F.mse_loss(z_cur_s, z_ref_t))
                loss_distill = torch.stack(d_terms).mean()

            # L2 parameter anchor (stronger anchor on PLE slope delta)
            l2_reg = loss_rank * 0.0
            for p, p0 in zip(slow_params, prev_snap):
                coef = float(cfg.slow_ple_l2) if (p is self.net.slow_ple_slope_delta) else float(cfg.slow_lora_l2)
                l2_reg = l2_reg + coef * (p.pow(2).sum() + 0.5 * (p - p0).pow(2).sum())

            total_loss = loss_rank + 0.40 * loss_bce + float(cfg.slow_distill_weight) * loss_distill + l2_reg
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(slow_params, 1.5)
            opt.step()
            sched.step()
            last_loss = float(total_loss.detach().item())

        # Hard norm cap on slow parameters (prevents unbounded drift)
        with torch.no_grad():
            tot_sq = sum(float(p.pow(2).sum().item()) for p in slow_params)
            tot_norm = math.sqrt(max(tot_sq, 0.0))
            cap = float(cfg.slow_max_update_norm)
            if tot_norm > cap and tot_norm > 1e-9:
                scale = cap / tot_norm
                for p in slow_params:
                    p.mul_(scale)
                tot_norm = cap

        return {
            "slow_loss": float(last_loss),
            "slow_param_l2": float(tot_norm),
            "n_slow_params": sum(int(p.numel()) for p in slow_params),
            "frozen_backbone_immutable": (self.net.frozen_backbone_sha256() == self._frozen_sha256),
        }

    def save_checkpoint(self, path: str | Any) -> None:
        payload = {
            "cfg": copy.deepcopy(self.cfg),
            "state_dict": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
            "frozen_backbone_sha256": self._frozen_sha256,
            "source_bank": self._source_bank,
            "source_fallback_threshold": float(self.calibrator._source_fallback),
        }
        torch.save(payload, str(path))

    @classmethod
    def load_checkpoint(cls, path: str | Any, *, overrides: dict[str, Any] | None = None) -> PhysTTUnifiedModel:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        cfg: PhysTTUnifiedConfig = copy.deepcopy(payload["cfg"])
        if overrides:
            for k, v in overrides.items():
                setattr(cfg, k, v)
        model = cls(cfg)
        model.net.load_state_dict(payload["state_dict"], strict=True)
        model.net.eval()
        for p in model.net.parameters():
            p.requires_grad_(False)
        for p in model.net.slow_parameters():
            p.requires_grad_(True)
        model._frozen_sha256 = str(payload.get("frozen_backbone_sha256") or model.net.frozen_backbone_sha256())
        model._source_bank = list(payload.get("source_bank", []))
        model.calibrator.set_source_fallback(float(payload.get("source_fallback_threshold", 0.0)))
        model.reset_target_stream()
        return model


__all__ = [
    "UNIFIED_MODES",
    "FastLoRAIntraAdapter",
    "LatentCoupledAnalyticRLS",
    "MultiHorizonWorldModelHead",
    "PhysTTUnifiedConfig",
    "PhysTTUnifiedModel",
    "PhysTTUnifiedNet",
    "UnifiedGraphTransformerBlock",
    "UnifiedRiskHead",
    "UnifiedShotScoreOutput",
    "build_causal_alibi_bias",
    "compute_multihorizon_wm_loss",
    "entmax15",
    "truncated_soft_tail_pauc_loss",
]

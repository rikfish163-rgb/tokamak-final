"""Dual-Timescale Upgraded Physics Transformer (`PhysTT-v7`).

Upgrades `PhysTT-v6` while strictly preserving 100% zero target leakage, bit-identical frozen
Stage-A foundation `W_0` (`phystt_v5b`, SHA-256
`1b94509ba4775a172ce99d0c7d39df7b25b79bcf8de78da2f686a0443336d1b3`), exact 5-term and 3-term
glass-box additivity (`< 1e-12`), and strict prefix causality (`< 1e-6`):

  1. **`IntraShotV7Adapter` (Fixes `v6` Intra-Shot `OpTPR` `-0.87 pp` Bottleneck)**:
     - **2a. Quiet-Phase Safe-Anchored Baseline Subtraction**: Only tracks the steady-state
       offset baseline when delayed-arrival (`H = 20 ms`) risk is quiescent
       (`r_base(t - 20ms) < quiet_gate`) AND no multi-pathway sustained rising slope is present.
       As soon as `>= 2` pathways exhibit `slope > 0` for `>= 2` consecutive steps, the baseline
       anchor freezes immediately for the rest of the shot so slow disruption ramps are NEVER
       absorbed or flattened.
     - **2b. Causal Precursor Momentum & Delayed-Arrival Innovation Booster**: Computes strictly
       causal positive delayed innovation `relu((y(t) - y_hat(t|t-20ms)) / sigma - deadzone_low)`
       combined with multi-pathway/theorem coherence and `P1/P2/P5` fast derivative/acceleration
       channels (targeting `VDE_lt30ms`) to emit a bounded positive `+delta_intra_surge` (zero on
       calm stationary steps so FPR stays controlled).
     - Exports strictly causal traces (`intra_innov_trace`, `intra_ramp_coh_trace`,
       `intra_vde_rate_trace`) in `fast_state_trace` for downstream `IntraShotWeightModulator`.

  2. **`PhysTTv7Model` (Fixes `v6` Small-Sample Overfitting, High-Threshold `pAUC10`, & Late Drift)**:
     - **Sample-Size-Adaptive Regularization**: Smoothly gates effective Block-2 LoRA rank,
       weight decay, L2 anchor, dropout, and slow-head logit caps with revealed target shot count
       `n_target` (tight capacity & strong regularization for `n < 250`; smoothly opening to
       `r_b2 = 24` by `n >= 500`).
     - **Tail-Margin (`pAUC10`) & Short-Precursor (`VDE_lt30ms`) Weighting**: Adds a smooth
       upper-tail margin ranking & tail-suppression penalty targeting the top 15% hardest OOF
       safe peaks, plus `1.35x` upweighting of short-precursor fast-collapse disruptive shots.
     - **Long-Stream Recency Forgetting (`n > 600`)**: Applies gentle exponential recency
       weighting (half-life `450` shots, floor `0.35`) to adapt smoothly to late-campaign drift.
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
    compute_causal_temp_ctx_np,
    compute_causal_temp_ctx_torch,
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
    UniversalTheoremTokenizer,
    _joseph_spd_step,
    _maybe_njit,
    _V5WindowedCLSMemory,
    _V5WindowedShotRecord,
)
from .phys_transformer_v6 import (
    REGIME_PAIR_FEATURE_INDICES_V6,
    PhysTTv5WarmPrior,
    PhysTTv6Config,
    PhysTTv6Model,
    PhysTTv6Net,
    PhysTTv6OOFScorer,
    PhysTTv6RiskOutput,
    PhysV6AdditiveHead,
    _compute_tpr_at_fpr_np,
    _segment_log_mean_exp,
)
from .physics_features import IDX_FEAT_COHERENCE, IDX_FEAT_VDE_POWER
from .physics_theorems import FEATURE_INDEX_V5, ensure_phys65_np

# Fast derivative / acceleration channels across P1 (CQ/Resistive), P2 (VDE), P5 (Safety/Coherence)
V7_P1_FAST_INDICES: tuple[int, ...] = (
    FEATURE_INDEX_V5["ip_decay_accel"],
    FEATURE_INDEX_V5["Z_resistive_slope"],
    FEATURE_INDEX_V5["circuit_ramp_disc"],
    FEATURE_INDEX_V5["thm_spitzer_rp_surge"],
    FEATURE_INDEX_V5["micro_vloop_hf_surge"],
)
V7_P2_FAST_INDICES: tuple[int, ...] = (
    FEATURE_INDEX_V5["dy_speed"],
    FEATURE_INDEX_V5["vde_runaway_power"],
    FEATURE_INDEX_V5["dx_speed"],
    FEATURE_INDEX_V5["vde_gamma_growth"],
    FEATURE_INDEX_V5["thm_vde_accel_loc"],
    FEATURE_INDEX_V5["thm_vde_gamma_loc"],
    FEATURE_INDEX_V5["micro_dy_hf_surge"],
)
V7_P5_FAST_INDICES: tuple[int, ...] = (
    FEATURE_INDEX_V5["inv_qa_shift"],
    FEATURE_INDEX_V5["pathway_coherence"],
    FEATURE_INDEX_V5["decaf_mhd_to_cqvde"],
    FEATURE_INDEX_V5["decaf_rad_to_cqvde"],
)


# ---------------------------------------------------------------------------
# Configuration & Sample-Size-Adaptive Regularization Schedule (`PhysTTv7Config`)
# ---------------------------------------------------------------------------


@dataclass
class PhysTTv7Config(PhysTTv6Config):
    """Configuration for `PhysTT-v7` (100% compatible with `PhysTTv5/v6` Stage-A weights)."""

    # --- Sample-size-adaptive regularization (eliminates small-sample train-OOF gap) ---
    lora_rank_b2_min: int = 6
    lora_rank: int = 24
    rsi_cap_n0: int = 55
    rsi_cap_nmax: int = 950
    rsi_cap_power: float = 1.0
    refit_weight_decay: float = 0.028
    refit_weight_decay_min: float = 0.010
    refit_l2_anchor: float = 0.024
    refit_l2_anchor_min: float = 0.006
    slow_dropout_max: float = 0.30
    slow_dropout_min: float = 0.18
    slow_res_pos_cap_min: float = 4.0
    slow_res_pos_cap_max: float = 6.0
    slow_res_neg_cap_min: float = 4.00
    slow_res_neg_cap: float = 6.50

    # --- Tail-Margin (pAUC10) + Short-Precursor (VDE_lt30ms) Weighting ---
    rsi_mil_hard_neg_frac: float = 0.22
    rsi_tail_hard_frac: float = 0.15
    rsi_tail_margin_add: float = 0.65
    rsi_tail_weight: float = 0.08
    rsi_tail_safe_target: float = 0.40
    rsi_tail_supp_weight: float = 0.04
    rsi_oof_hard_safe_mult: float = 1.50
    rsi_short_precursor_onset_ms: float = 85.0
    rsi_short_precursor_mult: float = 1.15

    # --- Long-Stream Exponential Recency Forgetting (n > 1200) ---
    long_stream_forgetting_after: int = 1200
    long_stream_recency_halflife: float = 1200.0
    long_stream_recency_floor: float = 0.65

    # --- Chunked Causal Delayed-Arrival Test-Time Training (`ChunkedCausalTTT`) ---
    ttt_enabled: bool = True
    ttt_use_compile: bool = False
    ttt_chunk_steps: int = 12
    ttt_window_steps: int = 32
    ttt_max_updates: int = 8
    ttt_lr: float = 1.2e-3
    ttt_lambda_anchor: float = 0.12
    ttt_dyn_weight: float = 1.0
    ttt_quiet_weight: float = 0.25
    ttt_grad_clip: float = 1.0

    # --- IntraShotV7Adapter: Quiet-Phase Anchored Baseline + Precursor Momentum & Innovation Booster ---
    fast_v7_enabled: bool = True
    fast_v7_quiet_gate: float = 2.20
    fast_v7_slope_eps: float = 0.018
    fast_v7_slope_consec_min: int = 2
    fast_v7_slope_path_min: int = 2
    fast_v7_anchor_eta_early: float = 0.15
    fast_v7_anchor_eta_late: float = 0.05
    fast_v7_deadzone_low: float = 0.70
    fast_v7_p_cons_deadzone: float = 0.18
    fast_v7_t_cons_deadzone: float = 0.14
    fast_v7_vde_deadzone: float = 0.42
    fast_v7_vde_accel_deadzone: float = 0.22
    fast_v7_surge_ramp_w: float = 1.15
    fast_v7_surge_innov_w: float = 0.75
    fast_v7_surge_vde_w: float = 1.10
    fast_v7_surge_cap: float = 3.20
    fast_v7_post_refit_surge_scale: float = 0.25
    fast_v7_post_refit_surge_cap: float = 1.40
    fast_v7_post_refit_prefix_ref_r: float = -1.25
    fast_spike_damp_w: float = 0.65

    @classmethod
    def for_ablation(cls, mode: str, **overrides: Any) -> PhysTTv7Config:
        """Construct canonical `PhysTT-v7` config for exact `R0..R5 + R5a` ablation matrix."""
        base_v6 = PhysTTv6Config.for_ablation(mode)
        ab_flags = {
            "use_jtext_core": base_v6.use_jtext_core,
            "use_fast_intra": base_v6.use_fast_intra,
            "use_slow_inter": base_v6.use_slow_inter,
            "use_slow_lora": base_v6.use_slow_lora,
            "use_slow_head": base_v6.use_slow_head,
            "use_rsi_warm_prior": base_v6.use_rsi_warm_prior,
        }
        ab_flags.update(overrides)
        return cls(**ab_flags)


PhysTTv7RiskOutput = PhysTTv6RiskOutput


def phystt_v7_rsi_schedule(n_target_shots: int, cfg: PhysTTv7Config) -> dict[str, Any]:
    """Sample-size-adaptive capacity & regularization schedule (`n < 250` tight -> `n >= 500` full)."""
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
    nmax = max(n0 + 1, int(cfg.rsi_cap_nmax))
    if n_eff <= n0:
        s = 0.0
    elif n_eff >= nmax:
        s = 1.0
    else:
        u = float(n_eff - n0) / float(nmax - n0)
        s = float(np.clip(u ** max(0.5, float(cfg.rsi_cap_power)), 0.0, 1.0))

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
# IntraShotV7Adapter: Quiet-Phase Anchored Subtraction + Precursor Momentum & Surge
# ---------------------------------------------------------------------------


@_maybe_njit
def _v7_intrashot_kernel(
    X_seq: np.ndarray,             # (G, 65) float64
    fm_seq: np.ndarray,            # (G, 3) float64
    r_base_seq: np.ndarray,        # (G,) float64
    p_slow_seq: np.ndarray,        # (G, 5) float64
    thm_seq: np.ndarray,           # (G, 4) float64
    coh_seq: np.ndarray,           # (G,) float64
    u_seq: np.ndarray,             # (G, r) float64
    y_base_fcast: np.ndarray,      # (G, 6) float64
    u_base_fcast: np.ndarray,      # (G, r) float64
    ext_gate: np.ndarray,          # (G,) int8: -1 auto, 0 force freeze (S1-S3), 1 force safe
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
    W_y_prior: np.ndarray,         # (6, 6+r+1) float64
    W_u_prior: np.ndarray,         # (r, r+1) float64
    sigma_y_prior: np.ndarray,     # (6,) float64
    b_ref_p_prior: np.ndarray,     # (5,) float64
) -> tuple[
    np.ndarray,  # delta_path_calib (G,)
    np.ndarray,  # delta_intra_surge (G,)
    np.ndarray,  # intra_innov_trace (G,)
    np.ndarray,  # intra_ramp_coh_trace (G,)
    np.ndarray,  # intra_vde_rate_trace (G,)
    np.ndarray,  # anchor_frozen_trace (G,) int8
    np.ndarray,  # delta_u_out (G, r)
    np.ndarray,  # ramp_out (G,)
    np.ndarray,  # gamma_trace (G, 5)
    np.ndarray,  # beta_trace (G, 5)
    np.ndarray,  # gate_trace (G,) int8
    np.ndarray,  # w_y_delta_norm (G,)
    np.ndarray,  # w_u_delta_norm (G,)
    np.ndarray,  # b_f_delta_norm (G,)
    np.ndarray,  # b_p_delta_norm (G,)
    np.ndarray,  # W_y_final
    np.ndarray,  # W_u_final
    np.ndarray,  # sigma_y_final
    np.ndarray,  # b_p_final
    np.ndarray,  # P_y_final
    np.ndarray,  # P_u_final
    int,         # n_s0_updates
    bool,        # hot_start_bypass
]:
    """Strictly causal L2 kernel with quiet-phase safe-anchored baseline & positive precursor booster."""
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
    ramp_out = np.zeros(G, dtype=np.float64)
    gamma_trace = np.ones((G, 5), dtype=np.float64)
    beta_trace = np.zeros((G, 5), dtype=np.float64)
    gate_trace = np.zeros(G, dtype=np.int8)
    w_y_delta_norm = np.zeros(G, dtype=np.float64)
    w_u_delta_norm = np.zeros(G, dtype=np.float64)
    b_f_delta_norm = np.zeros(G, dtype=np.float64)
    b_p_delta_norm = np.zeros(G, dtype=np.float64)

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

    # Quiet-phase safe-anchored baselines (started_neutral=True!)
    b_r_anchor = prefix_ref_r
    ema12_r = r_base_seq[0] if (G > 0 and math.isfinite(r_base_seq[0])) else prefix_ref_r
    b_p_anchor = np.zeros(5, dtype=np.float64)
    b_t_anchor = np.zeros(4, dtype=np.float64)
    b_path = b_ref_p_prior.copy()
    beta_fast = np.zeros(5, dtype=np.float64)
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

    # Depth-H circular FIFO queues (strictly delayed arrival: t - H -> t)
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
        # Build pointwise fault-safe channel health mask at step t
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

        # P1 / P2 / P5 fast derivative & acceleration channel summaries (strictly pointwise & masked)
        p1_sum = 0.0
        for k in range(len(p1_fast_idx)):
            fi = p1_fast_idx[k]
            if ch_healthy[fi] != 0:
                xv = X_seq[t, fi]
                if math.isfinite(xv):
                    if xv > 10.0:
                        xv = 10.0
                    elif xv < -10.0:
                        xv = -10.0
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
                    if xv > 10.0:
                        xv = 10.0
                    elif xv < -10.0:
                        xv = -10.0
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
                    if xv > 10.0:
                        xv = 10.0
                    elif xv < -10.0:
                        xv = -10.0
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

        # 1. Assemble current coupled state y(t) = [p_1..p_5, r_base] and phi(t) = [y(t), u(t), 1]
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

        # Smooth causal ramp rho(t)
        if not use_fast_intra or t <= ramp_start:
            rho = 0.0
        else:
            rho = float(t - ramp_start) / float(ramp_steps if ramp_steps > 0 else 1)
            rho = min(rho, 1.0)
        ramp_out[t] = rho

        if t < 6 and (r_cur >= hot_start_gate and coh_seq[t] >= coh_guard):
            hot_start_bypass = True

        # Causal multi-pathway slope detection for Quiet-Phase Anchor Freeze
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

        coh_c = coh_seq[t]
        if coh_c < 0.0:
            coh_c = 0.0
        elif coh_c > 3.0:
            coh_c = 3.0
        coh_mult = 0.60 + 0.40 * (coh_c / 3.0)

        # 2. Delayed-arrival check: pop forecast pushed at t - H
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
                zp_dead = (zp_raw - deadzone_low) if zp_raw > deadzone_low else 0.0
                z_y_pos_dead[j] = zp_dead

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

        # 3. Stationarity Gate g_stat(t) in {0, 1}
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

        # 4. Update Fast States & Quiet-Phase Safe-Anchored Baseline ONLY when g_stat == 1
        if g_stat == 1:
            n_s0_updates += 1

            # 2a. Quiet-Phase Safe-Anchored Baseline Tracking:
            # ONLY update when H=20ms delayed arrival risk r_base(t-H) < quiet_gate,
            # NO pathway is actively climbing, and anchor is NOT frozen!
            if (not anchor_frozen) and (not hot_start_bypass) and has_arrival and n_ramping == 0:
                r_delayed = r_base_seq[t - horizon_H]
                if math.isfinite(r_delayed) and r_delayed < quiet_gate:
                    old_br = b_r_anchor
                    if n_anchor_updates == 0:
                        b_r_anchor = r_delayed
                        bp_sq = (b_r_anchor - old_br) * (b_r_anchor - old_br)
                        for p in range(5):
                            obp = b_p_anchor[p]
                            b_p_anchor[p] = p_slow_seq[t - horizon_H, p]
                            bp_sq += (b_p_anchor[p] - obp) * (b_p_anchor[p] - obp)
                        for g in range(4):
                            obt = b_t_anchor[g]
                            b_t_anchor[g] = thm_seq[t - horizon_H, g]
                            bp_sq += (b_t_anchor[g] - obt) * (b_t_anchor[g] - obt)
                        b_vde_anchor = vde_combo_hist[slot]
                    else:
                        eta_a = anchor_eta_early if t < prefix_steps else anchor_eta_late
                        b_r_anchor = (1.0 - eta_a) * old_br + eta_a * r_delayed
                        bp_sq = (b_r_anchor - old_br) * (b_r_anchor - old_br)
                        for p in range(5):
                            obp = b_p_anchor[p]
                            b_p_anchor[p] = (1.0 - eta_a) * obp + eta_a * p_slow_seq[t - horizon_H, p]
                            bp_sq += (b_p_anchor[p] - obp) * (b_p_anchor[p] - obp)
                        for g in range(4):
                            obt = b_t_anchor[g]
                            b_t_anchor[g] = (1.0 - eta_a) * obt + eta_a * thm_seq[t - horizon_H, g]
                            bp_sq += (b_t_anchor[g] - obt) * (b_t_anchor[g] - obt)
                        b_vde_anchor = (1.0 - eta_a) * b_vde_anchor + eta_a * vde_combo_hist[slot]
                    n_anchor_updates += 1
                    b_p_delta_norm[t] = math.sqrt(bp_sq)
                    for p in range(5):
                        b_path[p] = b_p_anchor[p]
                        b_pos = b_path[p] - b_ref_p_prior[p]
                        beta_fast[p] = min(3.0, max(0.0, b_pos))

            # Mechanism B: Joseph-SPD Forward-Dynamics TTT Updates (on delayed arrival!)
            if has_arrival:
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

                for j in range(d_y):
                    ns = 0.94 * sigma_y[j] + 0.06 * abs(e_y[j])
                    sigma_y[j] = min(6.0, max(sigma_floor, ns))

        # 5. Compute causal traces & apply bounded outputs
        if use_fast_intra:
            # (i) Multi-pathway & multi-theorem consensus above frozen quiet anchor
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

            # Top-2 causal slope momentum (only active when multi-pathway consensus or freeze engaged)
            for ii in range(1, 5):
                kv = vp_tmp[ii]
                jj = ii - 1
                while jj >= 0 and vp_tmp[jj] > kv:
                    vp_tmp[jj + 1] = vp_tmp[jj]
                    jj -= 1
                vp_tmp[jj + 1] = kv
            slope_cons = max(0.0, 0.5 * (vp_tmp[3] + vp_tmp[4]) - slope_eps)
            mom_gate = 1.0 if (anchor_frozen or p_cons > 0.0) else 0.0
            ramp_coh_inst = (p_cons + 0.65 * t_cons + 1.5 * mom_gate * slope_cons) * coh_mult
            ramp_coh_t = 0.45 * ramp_coh_prev + 0.55 * ramp_coh_inst
            ramp_coh_prev = ramp_coh_t

            # (ii) P1/P2/P5 fast derivative/acceleration trace for VDE_lt30ms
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
                # 2a. Quiet-Phase Anchored Baseline Subtraction (only if anchor updated cleanly!)
                if n_anchor_updates > 0:
                    b_exc = b_r_anchor - prefix_ref_r
                    if b_exc < 0.0:
                        b_exc = 0.0
                    elif b_exc > 4.5:
                        b_exc = 4.5
                    delta_cal = -prefix_alpha_r * b_exc
                else:
                    delta_cal = 0.0

                # Single-step isolated-spike self-damping (fades when multi-pathway consensus rises)
                sh12 = r_cur - ema12_r
                spike_exc = sh12 - spike_deadzone
                if spike_damp_w > 0.0 and spike_exc > 0.0:
                    spike_damp = -spike_damp_w * spike_exc / (1.0 + 0.8 * p_cons_raw)
                else:
                    spike_damp = 0.0
                delta_path_calib[t] = rho * (delta_cal + spike_damp)

                # 2b. Bounded Positive Causal Precursor Momentum & Delayed Innovation Surge
                surge_raw = surge_ramp_w * ramp_coh_t + surge_innov_w * innov_t + surge_vde_w * vde_rate_t
                if surge_raw > 0.0:
                    cap_s = max(surge_cap, 1e-3)
                    delta_intra_surge[t] = rho * surge_scale_mult * cap_s * math.tanh(surge_raw / cap_s)

        anchor_frozen_trace[t] = 1 if anchor_frozen else 0
        for p in range(5):
            beta_trace[t, p] = beta_fast[p]

        # 6. Compute fast-adapted latent residual & push forecasts for t + H into FIFO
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


class IntraShotV7Adapter(HighGainIntraShotEngine):
    """L2 (`PhysTT-v7`): Quiet-Phase Safe-Anchored Baseline + Precursor Momentum & Innovation Booster.

    Preserves 100% identical `named_parameters()` to `HighGainIntraShotEngine` so frozen Stage-A
    `W_0` SHA-256 (`phystt_v5b`) remains bit-identical!
    """

    def __init__(self, cfg: PhysTTv7Config) -> None:
        super().__init__(cfg)
        self._bt_mask_idx_np = np.asarray(BT_MASK_FEATURE_INDICES_V5, dtype=np.int64)
        self._ciii_mask_idx_np = np.asarray(CIII_MASK_FEATURE_INDICES_V5, dtype=np.int64)
        self._mir_mask_idx_np = np.asarray(MIR_MASK_FEATURE_INDICES_V5, dtype=np.int64)
        self._p1_fast_idx_np = np.asarray(V7_P1_FAST_INDICES, dtype=np.int64)
        self._p2_fast_idx_np = np.asarray(V7_P2_FAST_INDICES, dtype=np.int64)
        self._p5_fast_idx_np = np.asarray(V7_P5_FAST_INDICES, dtype=np.int64)

    def apply_online_shot(
        self,
        X_np: np.ndarray,
        h1: torch.Tensor,
        r_base_seq: np.ndarray,
        p_slow_seq: np.ndarray,
        thm_seq: np.ndarray,
        coh_seq: np.ndarray,
        cfg: Any,
        warm_prior: Mapping[str, Any],
        *,
        state_gate: np.ndarray | None = None,
        p_slow_t: torch.Tensor | None = None,
        r_base_t: torch.Tensor | None = None,
        fault_masks: np.ndarray | None = None,
        surge_scale_mult: float = 1.0,
        surge_cap: float | None = None,
    ) -> dict[str, Any]:
        if not bool(getattr(cfg, "fast_v7_enabled", True)):
            res_v6 = super().apply_online_shot(
                X_np,
                h1,
                r_base_seq,
                p_slow_seq,
                thm_seq,
                coh_seq,
                cfg,
                warm_prior,
                state_gate=state_gate,
                p_slow_t=p_slow_t,
                r_base_t=r_base_t,
            )
            seq_len = len(X_np)
            z_zero = np.zeros(seq_len, dtype=np.float32)
            ft = res_v6["fast_trace"]
            ft["intra_innov_trace"] = np.asarray(res_v6["surprise_tilde"], dtype=np.float32)
            ft["intra_ramp_coh_trace"] = z_zero.copy()
            ft["intra_vde_rate_trace"] = z_zero.copy()
            ft["delta_intra_surge"] = np.asarray(res_v6["delta_ttt_surprise"], dtype=np.float32)
            ft["anchor_frozen_trace"] = np.zeros(seq_len, dtype=np.int8)
            return res_v6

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

        if state_gate is None:
            ext_gate = np.full(seq_len, -1, dtype=np.int8)
        else:
            sg = np.asarray(state_gate, dtype=np.int8)
            if len(sg) != seq_len:
                raise ValueError(f"state_gate length {len(sg)} != shot length {seq_len}")
            ext_gate = np.where(sg > 0, 1, 0).astype(np.int8)

        if fault_masks is None:
            fm_np = np.ones((seq_len, 3), dtype=np.float64)
        else:
            fm_raw = np.asarray(fault_masks, dtype=np.float64)
            fm_np = np.where(np.isfinite(fm_raw), np.clip(fm_raw, 0.0, 1.0), 0.0)

        (
            delta_path_calib,
            delta_intra_surge,
            intra_innov_tr,
            intra_ramp_coh_tr,
            intra_vde_rate_tr,
            anchor_frozen_tr,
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
        ) = _v7_intrashot_kernel(
            np.ascontiguousarray(X_np, dtype=np.float64),
            np.ascontiguousarray(fm_np, dtype=np.float64),
            np.ascontiguousarray(r_base_seq, dtype=np.float64),
            np.ascontiguousarray(p_slow_seq, dtype=np.float64),
            np.ascontiguousarray(thm_seq, dtype=np.float64),
            np.ascontiguousarray(coh_seq, dtype=np.float64),
            u_np,
            y_fc_np,
            u_fc_np,
            ext_gate,
            self._bt_mask_idx_np,
            self._ciii_mask_idx_np,
            self._mir_mask_idx_np,
            self._p1_fast_idx_np,
            self._p2_fast_idx_np,
            self._p5_fast_idx_np,
            bool(cfg.use_fast_intra),
            int(cfg.forecast_horizon_steps),
            int(cfg.fast_prefix_steps),
            int(cfg.fast_ramp_start),
            int(cfg.fast_ramp_steps),
            float(getattr(cfg, "fast_v7_quiet_gate", 2.20)),
            float(getattr(cfg, "fast_v7_slope_eps", 0.018)),
            int(getattr(cfg, "fast_v7_slope_consec_min", 2)),
            int(getattr(cfg, "fast_v7_slope_path_min", 2)),
            float(getattr(cfg, "fast_prefix_alpha_r", 0.55)),
            float(getattr(cfg, "fast_prefix_ref_r", -0.80)),
            float(getattr(cfg, "fast_spike_damp_w", 0.65)),
            float(getattr(cfg, "fast_spike_deadzone", 1.00)),
            float(getattr(cfg, "fast_v7_anchor_eta_early", 0.15)),
            float(getattr(cfg, "fast_v7_anchor_eta_late", 0.05)),
            float(getattr(cfg, "fast_v7_deadzone_low", 0.70)),
            float(getattr(cfg, "fast_v7_p_cons_deadzone", 0.18)),
            float(getattr(cfg, "fast_v7_t_cons_deadzone", 0.14)),
            float(getattr(cfg, "fast_v7_vde_deadzone", 0.42)),
            float(getattr(cfg, "fast_v7_vde_accel_deadzone", 0.22)),
            float(getattr(cfg, "fast_v7_surge_ramp_w", 1.15)),
            float(getattr(cfg, "fast_v7_surge_innov_w", 0.75)),
            float(getattr(cfg, "fast_v7_surge_vde_w", 1.10)),
            float(surge_cap if surge_cap is not None else getattr(cfg, "fast_v7_surge_cap", 3.20)),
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

        use_v5c = bool(getattr(cfg, "fast_v5c_enabled", True))
        b_scale = float(getattr(cfg, "fast_ttt_bridge_v5c", 0.0)) if use_v5c else float(cfg.fast_bridge_scale)
        if cfg.use_fast_intra and b_scale > 0.0:
            du_t = torch.from_numpy(delta_u.astype(np.float32)).to(device=h1.device, dtype=h1.dtype)
            res_lat = b_scale * self.u_up(du_t)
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
            "surprise_trace": intra_innov_tr.astype(np.float32),
            "delta_path_calib": delta_path_calib.astype(np.float32),
            "delta_ttt_surprise": delta_intra_surge.astype(np.float32),
            "delta_intra_surge": delta_intra_surge.astype(np.float32),
            "intra_innov_trace": intra_innov_tr.astype(np.float32),
            "intra_ramp_coh_trace": intra_ramp_coh_tr.astype(np.float32),
            "intra_vde_rate_trace": intra_vde_rate_tr.astype(np.float32),
            "anchor_frozen_trace": anchor_frozen_tr,
            "min_eig_P_y": min_eig_py,
            "min_eig_P_u": min_eig_pu,
            "hot_start_bypass": bool(hot_bypass),
            "n_s0_updates": int(n_s0_upd),
            "shot_final_quiet_state": quiet_snap,
        }

        return {
            "X_cal": X_np.astype(np.float32, copy=False),
            "delta_path_calib": delta_path_calib,
            "delta_ttt_surprise": delta_intra_surge,
            "delta_intra_surge": delta_intra_surge,
            "surprise_tilde": intra_innov_tr,
            "res_lat": res_lat,
            "fast_trace": fast_trace,
        }


# ---------------------------------------------------------------------------
# Unified `PhysTTv7Net` (Exact Frozen Foundation Parity with `PhysTTv5/v6`)
# ---------------------------------------------------------------------------


class _PhysV7AdditiveHead(PhysV6AdditiveHead):
    """Parameter-identical `PhysV6AdditiveHead` supporting 0-D tensor caps in compiled TTT."""

    @staticmethod
    def _asym_smooth_clamp(
        x: torch.Tensor,
        neg_cap: float | torch.Tensor,
        pos_cap: float | torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(pos_cap, torch.Tensor) or isinstance(neg_cap, torch.Tensor):
            pos_c = (
                pos_cap.to(device=x.device, dtype=x.dtype).clamp_min(0.25)
                if isinstance(pos_cap, torch.Tensor)
                else max(float(pos_cap), 0.25)
            )
            neg_c = (
                neg_cap.to(device=x.device, dtype=x.dtype).clamp_min(0.25)
                if isinstance(neg_cap, torch.Tensor)
                else max(float(neg_cap), 0.25)
            )
            return torch.where(x >= 0.0, pos_c * torch.tanh(x / pos_c), neg_c * torch.tanh(x / neg_c))
        return PhysV6AdditiveHead._asym_smooth_clamp(x, neg_cap=neg_cap, pos_cap=pos_cap)


class PhysTTv7Net(PhysTTv6Net):
    """`PhysTT-v7` network: bit-identical frozen Stage-A `W_0` + `IntraShotV7Adapter` + `PhysV6AdditiveHead`."""

    def __init__(self, cfg: PhysTTv7Config) -> None:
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
        self.intra_engine: IntraShotV7Adapter = IntraShotV7Adapter(cfg)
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
        self.head: PhysV6AdditiveHead = _PhysV7AdditiveHead(cfg)
        self._alibi_base_cache: dict[tuple[int, str], torch.Tensor] = {}


_TTT_COMPILED_CACHE: dict[tuple[int, str, bool, int], Any] = {}


def _get_compiled_step_loss_fn(
    net: PhysTTv7Net,
    use_sh: bool,
    active_rank: int,
) -> Any:
    """Return a cached `torch.compile(mode='reduce-overhead')` wrapper for CUDA TTT.

    Marks ONLY sequence dimensions dynamic (`torch._dynamo.mark_dynamic`) so `active_rank` stays
    a static Python int in `LoRALinear` (preventing CPU scalar tensors that disable CUDAGraphs),
    and receives `pos_cap_t`/`neg_cap_t` as 0-D CUDA tensors so refits never trigger recompilation.
    """
    r_act = int(active_rank)
    sh = bool(use_sh)
    key = (id(net), str(next(net.parameters()).device), sh, r_act)
    fn = _TTT_COMPILED_CACHE.get(key)
    if fn is not None:
        return fn

    horizon_H = max(1, int(net.cfg.forecast_horizon_steps))

    def _step_loss_fn(
        h1_ctx: torch.Tensor,
        alibi: torch.Tensor,
        h1_w: torch.Tensor,
        bd_ple: torch.Tensor,
        bd_x: torch.Tensor,
        bd_p0: torch.Tensor,
        bd_g0: torch.Tensor,
        bd_pa: torch.Tensor,
        bd_ga: torch.Tensor,
        bd_t0: torch.Tensor,
        bd_ta: torch.Tensor,
        tc_w: torch.Tensor,
        qm_w: torch.Tensor,
        pos_cap_t: torch.Tensor,
        neg_cap_t: torch.Tensor,
        prefix_ref_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h2, _, _ = net.block2(
            h1_ctx, alibi, active_rank=r_act, use_slow_gate=sh, return_pathway_attn=False
        )
        h2_w = h2[:, -h1_w.shape[1] :]
        sub = {
            "ple_centered": bd_ple,
            "x_asinh": bd_x,
            "p_prior_0": bd_p0,
            "g_prior_0": bd_g0,
            "p_prior_active": bd_pa,
            "g_prior_active": bd_ga,
            "thm_prior_0": bd_t0,
            "thm_prior_active": bd_ta,
        }
        dec = net.head(h2_w, sub, tc_w, use_slow_head=sh, pos_res_cap=pos_cap_t, neg_res_cap=neg_cap_t)
        p_win = dec["p_logits"].float()
        r_win = dec["total_logit"].float()
        _, _, yw, yfc = net.intra_engine.extract_latent_and_forecasts(h1_w, p_win, r_win)
        qm_f = qm_w.float()
        dyn_len_t = torch.ones_like(qm_f).sum().clamp_min(1.0)
        l_dyn = (
            F.smooth_l1_loss(yw[:, horizon_H:, :], yfc[:, :-horizon_H, :].detach(), beta=0.5, reduction="none")
            .mean(dim=(0, 2))
            .sum()
            / dyn_len_t
        )
        r_q_exc = F.relu(r_win[0, horizon_H:] - prefix_ref_t) * qm_f
        l_quiet = r_q_exc.pow(2).sum() / qm_f.sum().clamp_min(1.0)
        return r_win, l_dyn, l_quiet

    if hasattr(torch, "compile"):
        try:
            if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
                torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
            compiled = torch.compile(_step_loss_fn, mode="reduce-overhead", dynamic=False)
        except (RuntimeError, TypeError):  # pragma: no cover
            compiled = _step_loss_fn
    else:  # pragma: no cover
        compiled = _step_loss_fn

    mark_dyn = getattr(getattr(torch, "_dynamo", None), "mark_dynamic", None)
    if callable(mark_dyn) and compiled is not _step_loss_fn:

        def _wrapped_step_loss_fn(
            h1_ctx: torch.Tensor,
            alibi: torch.Tensor,
            h1_w: torch.Tensor,
            bd_ple: torch.Tensor,
            bd_x: torch.Tensor,
            bd_p0: torch.Tensor,
            bd_g0: torch.Tensor,
            bd_pa: torch.Tensor,
            bd_ga: torch.Tensor,
            bd_t0: torch.Tensor,
            bd_ta: torch.Tensor,
            tc_w: torch.Tensor,
            qm_w: torch.Tensor,
            pos_cap_t: torch.Tensor,
            neg_cap_t: torch.Tensor,
            prefix_ref_t: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mark_dyn(h1_ctx, 1)
            mark_dyn(alibi, 2)
            mark_dyn(alibi, 3)
            for t in (h1_w, bd_ple, bd_x, bd_p0, bd_g0, bd_pa, bd_ga, bd_t0, bd_ta, tc_w):
                mark_dyn(t, 1)
            mark_dyn(qm_w, 0)
            return compiled(
                h1_ctx,
                alibi,
                h1_w,
                bd_ple,
                bd_x,
                bd_p0,
                bd_g0,
                bd_pa,
                bd_ga,
                bd_t0,
                bd_ta,
                tc_w,
                qm_w,
                pos_cap_t,
                neg_cap_t,
                prefix_ref_t,
            )

        wrapped: Any = _wrapped_step_loss_fn
    else:  # pragma: no cover
        wrapped = compiled

    if len(_TTT_COMPILED_CACHE) > 32:
        _TTT_COMPILED_CACHE.clear()
    _TTT_COMPILED_CACHE[key] = wrapped
    return wrapped


# ---------------------------------------------------------------------------
# Chunked Causal Delayed-Arrival Test-Time Training (`ChunkedCausalTTT`)
# ---------------------------------------------------------------------------


class ChunkedCausalTTT:
    """Strictly causal chunked online SGD adaptation of Block-2 + Head parameters (`>= 50k` params).

    - Runs in deterministic eval-mode float32 (no dropout, zero future leakage).
    - Snapshots `W_0 + Delta_Theta_slow(k)` before the shot and restores every byte in `finally:`.
    - Updates only on delayed-arrival pairs `(t - H) -> t` inside `[max(0, t1 - W_ttt), t1)` via:
        1. `L_dyn`: H=20ms forward-dynamics self-consistency loss
        2. `L_quiet`: quiet-phase safe-anchored baseline drift suppression (0.0 when ramp detected)
        3. `L_anchor`: elastic L2 anchor to `W_0 + Delta_Theta_slow(k)`
    """

    def __init__(self, cfg: PhysTTv7Config) -> None:
        self.cfg = cfg

    @staticmethod
    def select_ttt_params(net: PhysTTv7Net) -> list[nn.Parameter]:
        """Select real Block-2 + Head parameters (`slow_out_scale` and `slow_mono_delta` excluded)."""
        params: list[nn.Parameter] = []
        for name, p in net.named_parameters():
            if name.startswith("block2.") or (
                name.startswith("head.") and (not name.endswith(("slow_out_scale", "slow_mono_delta")))
            ):
                params.append(p)
        return params

    @staticmethod
    def _slice_basis(basis_dict: Mapping[str, torch.Tensor], lo: int, hi: int) -> dict[str, torch.Tensor]:
        return {
            "ple_centered": basis_dict["ple_centered"][:, lo:hi],
            "x_asinh": basis_dict["x_asinh"][:, lo:hi],
            "p_prior_0": basis_dict["p_prior_0"][:, lo:hi],
            "g_prior_0": basis_dict["g_prior_0"][:, lo:hi],
            "p_prior_active": basis_dict["p_prior_active"][:, lo:hi],
            "g_prior_active": basis_dict["g_prior_active"][:, lo:hi],
            "thm_prior_0": basis_dict["thm_prior_0"][:, lo:hi],
            "thm_prior_active": basis_dict["thm_prior_active"][:, lo:hi],
        }

    def run_shot(
        self,
        net: PhysTTv7Net,
        h1: torch.Tensor,                      # (1, G, 6, d)
        basis_dict: Mapping[str, torch.Tensor],
        tc_t: torch.Tensor,                    # (1, G, 24)
        r_base_seq: np.ndarray,                # (G,)
        anchor_frozen_trace: np.ndarray,       # (G,) int8
        ext_gate: np.ndarray | None,           # (G,) int8 or None
        *,
        r_b2_act: int,
        use_head_act: bool,
        pos_cap: float,
        neg_cap: float,
        clip_v: float,
        v0_shift: float = 0.0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        cfg = self.cfg
        seq_len = int(h1.shape[1])
        chunk_steps = max(4, int(getattr(cfg, "ttt_chunk_steps", 12)))
        w_ttt = max(8, int(getattr(cfg, "ttt_window_steps", 32)))
        max_updates = max(0, int(getattr(cfg, "ttt_max_updates", 8)))
        horizon_H = max(1, int(cfg.forecast_horizon_steps))
        ttt_lr = float(getattr(cfg, "ttt_lr", 1.2e-3))
        lam_anc = float(getattr(cfg, "ttt_lambda_anchor", 0.12))
        w_dyn = float(getattr(cfg, "ttt_dyn_weight", 1.0))
        w_quiet = float(getattr(cfg, "ttt_quiet_weight", 0.25))
        grad_clip = float(getattr(cfg, "ttt_grad_clip", 1.0))
        quiet_gate = float(getattr(cfg, "fast_v7_quiet_gate", 2.20))
        prefix_ref_r = float(getattr(cfg, "fast_prefix_ref_r", -0.80))
        win_len = int(cfg.window_len)
        overlap = max(0, win_len - 1)
        use_compile = bool(getattr(cfg, "ttt_use_compile", False)) and h1.device.type == "cuda"

        ttt_params = self.select_ttt_params(net)
        snapshot = [p.detach().clone() for p in ttt_params]
        orig_req_grad = [bool(p.requires_grad) for p in ttt_params]
        param_to_snap = {id(p): s for p, s in zip(ttt_params, snapshot)}

        net.eval()
        for p in ttt_params:
            p.requires_grad_(True)
            p.grad = None

        step_loss_fn = _get_compiled_step_loss_fn(net, use_head_act, r_b2_act) if use_compile else None
        pos_cap_t = torch.tensor(float(pos_cap), dtype=torch.float32, device=h1.device) if step_loss_fn is not None else None
        neg_cap_t = torch.tensor(float(neg_cap), dtype=torch.float32, device=h1.device) if step_loss_fn is not None else None
        prefix_ref_t = (
            torch.tensor(float(prefix_ref_r), dtype=torch.float32, device=h1.device)
            if step_loss_fn is not None
            else None
        )

        # Precompute strictly causal delayed-arrival quiet mask on GPU ONCE (zero H2D copies or syncs!)
        q_mask_np = np.zeros(seq_len, dtype=bool)
        if seq_len > horizon_H:
            q_mask_np[horizon_H:] = (r_base_seq[:-horizon_H] < quiet_gate) & (anchor_frozen_trace[horizon_H:] == 0)
            if ext_gate is not None:
                q_mask_np[horizon_H:] &= ext_gate[horizon_H:] != 0
        q_mask_gpu = torch.from_numpy(q_mask_np).to(device=h1.device)

        ttt_chunks_t: list[torch.Tensor] = []
        loss_tensors: list[torch.Tensor] = []
        updates_done = 0
        loss_init = 0.0
        loss_final = 0.0
        delta_l2_norm = 0.0
        updated_param_ids: set[int] = set()
        n_params_updated = 0

        try:
            t0 = 0
            while t0 < seq_len:
                if updates_done >= max_updates:
                    lo_rem = max(0, t0 - overlap)
                    with torch.no_grad():
                        dec_rem = net.run_block2_head_chunked(
                            h1[:, lo_rem:seq_len],
                            self._slice_basis(basis_dict, lo_rem, seq_len),
                            tc_t[:, lo_rem:seq_len],
                            active_rank_b2=r_b2_act,
                            use_slow_head=use_head_act,
                            pos_res_cap=pos_cap,
                            neg_res_cap=neg_cap,
                            return_pathway_attn=False,
                        )
                        z_rem = dec_rem["total_logit"][0, t0 - lo_rem :].clamp(-clip_v, clip_v)
                        if v0_shift != 0.0:
                            z_rem = (z_rem - v0_shift).clamp(-clip_v, clip_v)
                        ttt_chunks_t.append(z_rem.detach())
                    break

                t1 = min(seq_len, t0 + chunk_steps)
                w_lo = max(0, min(t0, t1 - w_ttt))
                lo_ctx = max(0, w_lo - overlap)
                keep = w_lo - lo_ctx
                gate_allows = ext_gate is None or int(ext_gate[t1 - 1]) != 0
                will_update = (
                    t1 < seq_len and updates_done < max_updates and (t1 - w_lo) >= (horizon_H + 2) and gate_allows
                )

                alibi_w = net._get_alibi_bias(t1 - lo_ctx, valid_mask=None)
                if will_update:
                    with torch.enable_grad():
                        h1_ctx = h1[:, lo_ctx:t1].float()
                        h1_w = h1[:, w_lo:t1].float()
                        qm_w = q_mask_gpu[w_lo + horizon_H : t1]
                        if step_loss_fn is not None:
                            assert pos_cap_t is not None and neg_cap_t is not None and prefix_ref_t is not None
                            if hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                                torch.compiler.cudagraph_mark_step_begin()
                            r_win, l_dyn_t, l_quiet_t = step_loss_fn(
                                h1_ctx,
                                alibi_w,
                                h1_w,
                                basis_dict["ple_centered"][:, w_lo:t1],
                                basis_dict["x_asinh"][:, w_lo:t1],
                                basis_dict["p_prior_0"][:, w_lo:t1],
                                basis_dict["g_prior_0"][:, w_lo:t1],
                                basis_dict["p_prior_active"][:, w_lo:t1],
                                basis_dict["g_prior_active"][:, w_lo:t1],
                                basis_dict["thm_prior_0"][:, w_lo:t1],
                                basis_dict["thm_prior_active"][:, w_lo:t1],
                                tc_t[:, w_lo:t1].float(),
                                qm_w,
                                pos_cap_t,
                                neg_cap_t,
                                prefix_ref_t,
                            )
                            r_win = r_win.detach().clone()
                            loss_dyn_q = w_dyn * l_dyn_t + w_quiet * l_quiet_t
                        else:
                            h2_w, _, _ = net.block2(
                                h1_ctx,
                                alibi_w,
                                active_rank=r_b2_act,
                                use_slow_gate=use_head_act,
                                return_pathway_attn=False,
                            )
                            dec_w = net.head(
                                h2_w[:, keep:],
                                self._slice_basis(basis_dict, w_lo, t1),
                                tc_t[:, w_lo:t1].float(),
                                use_slow_head=use_head_act,
                                pos_res_cap=pos_cap,
                                neg_res_cap=neg_cap,
                            )
                            p_win = dec_w["p_logits"].float()
                            r_win = dec_w["total_logit"].float()
                            _, _, y_win, y_fc_win = net.intra_engine.extract_latent_and_forecasts(h1_w, p_win, r_win)
                            l_dyn = F.smooth_l1_loss(
                                y_win[:, horizon_H:, :],
                                y_fc_win[:, :-horizon_H, :].detach(),
                                beta=0.5,
                            )
                            qm_f = qm_w.float()
                            r_q_exc = F.relu(r_win[0, horizon_H:] - prefix_ref_r) * qm_f
                            l_quiet = r_q_exc.pow(2).sum() / qm_f.sum().clamp_min(1.0)
                            loss_dyn_q = w_dyn * l_dyn + w_quiet * l_quiet

                        z_c = r_win[0, t0 - w_lo :].detach().clamp(-clip_v, clip_v)
                        if v0_shift != 0.0:
                            z_c = (z_c - v0_shift).clamp(-clip_v, clip_v)
                        ttt_chunks_t.append(z_c)

                        loss_tensors.append(loss_dyn_q.detach())
                        grads = torch.autograd.grad(loss_dyn_q, ttt_params, allow_unused=True)
                        act_p = [p for p, g in zip(ttt_params, grads) if g is not None]
                        act_g = [g for g in grads if g is not None]
                        if act_p:
                            with torch.no_grad():
                                if lam_anc > 0.0:
                                    act_s = [param_to_snap[id(p)] for p in act_p]
                                    diffs = torch._foreach_sub(act_p, act_s)
                                    torch._foreach_add_(act_g, diffs, alpha=lam_anc)
                                torch._foreach_clamp_min_(act_g, -grad_clip)
                                torch._foreach_clamp_max_(act_g, grad_clip)
                                torch._foreach_sub_(act_p, act_g, alpha=ttt_lr)
                            for p in act_p:
                                updated_param_ids.add(id(p))
                            updates_done += 1
                else:
                    with torch.no_grad():
                        h2_c, _, _ = net.block2(
                            h1[:, lo_ctx:t1],
                            alibi_w,
                            active_rank=r_b2_act,
                            use_slow_gate=use_head_act,
                            return_pathway_attn=False,
                        )
                        dec_c = net.head(
                            h2_c[:, keep:],
                            self._slice_basis(basis_dict, w_lo, t1),
                            tc_t[:, w_lo:t1],
                            use_slow_head=use_head_act,
                            pos_res_cap=pos_cap,
                            neg_res_cap=neg_cap,
                        )
                        z_c = dec_c["total_logit"][0, t0 - w_lo :].clamp(-clip_v, clip_v)
                        if v0_shift != 0.0:
                            z_c = (z_c - v0_shift).clamp(-clip_v, clip_v)
                        ttt_chunks_t.append(z_c.detach())

                t0 = t1

            if updates_done > 0:
                n_params_updated = sum(p.numel() for p in ttt_params if id(p) in updated_param_ids)
                with torch.no_grad():
                    diffs_fin = torch._foreach_sub(ttt_params, snapshot)
                    tot_sq = torch.stack([d.pow(2).sum() for d in diffs_fin]).sum()
                    delta_l2_norm = math.sqrt(max(0.0, float(tot_sq.item())))
                    if loss_tensors:
                        loss_init = float(loss_tensors[0].item())
                        loss_final = float(loss_tensors[-1].item())
            ttt_total = (
                torch.cat(ttt_chunks_t, dim=0).detach().cpu().numpy().astype(np.float64)
                if ttt_chunks_t
                else np.empty(0, dtype=np.float64)
            )
        finally:
            with torch.no_grad():
                torch._foreach_copy_(ttt_params, snapshot)
                for p, rg in zip(ttt_params, orig_req_grad):
                    p.requires_grad_(rg)
                    p.grad = None
            net.eval()

        return ttt_total, {
            "intra_ttt_n_params_updated": int(n_params_updated),
            "intra_ttt_n_steps": int(updates_done),
            "intra_ttt_delta_l2_norm": float(delta_l2_norm),
            "intra_ttt_loss_init": float(loss_init),
            "intra_ttt_loss_final": float(loss_final),
        }


# ---------------------------------------------------------------------------
# Windowed Memory with Long-Stream Exponential Recency Forgetting & Short-Precursor Tag
# ---------------------------------------------------------------------------


@dataclass
class _V7WindowedShotRecord(_V5WindowedShotRecord):
    fls_onset_ms: float = 0.0
    is_short_precursor: bool = False


class _V7WindowedCLSMemory(_V5WindowedCLSMemory):
    """CLS Dual Memory with gentle exponential recency forgetting (`n > 1200`, halflife ~1200, floor 0.65)."""

    def get_unique_target_records_with_weights(
        self, current_rank: int
    ) -> list[tuple[_V5WindowedShotRecord, float]]:
        cfg = self.cfg
        forget_after = int(getattr(cfg, "long_stream_forgetting_after", 1200))
        if self.n_target_total <= forget_after:
            return super().get_unique_target_records_with_weights(current_rank)

        halflife = max(1.0, float(getattr(cfg, "long_stream_recency_halflife", 1200.0)))
        rec_floor = float(np.clip(getattr(cfg, "long_stream_recency_floor", 0.65), 0.10, 1.0))

        recent_ids = {r.shot_id for r in self.recent}
        out: list[tuple[_V5WindowedShotRecord, float]] = []
        for rec in self.recent:
            age = max(0, int(current_rank) - int(rec.rank))
            w_exp = max(rec_floor, 0.5 ** (float(age) / halflife))
            if age <= int(cfg.recency_recent_shots):
                rw = float(cfg.recency_max_weight) * w_exp
            else:
                recent_boost = 1.0 + (float(cfg.recency_max_weight) - 1.0) * math.exp(
                    -float(age) / max(1.0, float(cfg.recency_recent_shots))
                )
                rw = max(rec_floor, recent_boost * w_exp)
            if rec.outcome_kind in ("FP", "Miss", "Late"):
                rw *= float(cfg.error_upweight)
            out.append((rec, rw))

        t3_list: list[tuple[_V5WindowedShotRecord, float]] = []
        for bucket in self.tier3.values():
            for rec in bucket:
                if rec.shot_id in recent_ids:
                    continue
                age = max(0, int(current_rank) - int(rec.rank))
                w_age = max(rec_floor, 0.5 ** (float(age) / halflife))
                if rec.outcome_kind in ("FP", "Miss", "Late"):
                    w_age *= float(cfg.error_upweight)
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
# Strictly Out-Of-Fold Scorer (`PhysTTv7OOFScorer`)
# ---------------------------------------------------------------------------


class PhysTTv7OOFScorer(PhysTTv6OOFScorer):
    """Strictly Out-Of-Fold GPU-batched scorer respecting sample-adaptive `neg_cap`."""

    def __init__(self, model: PhysTTv7Model) -> None:
        super().__init__(model)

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
        n_cap = float(getattr(self.model, "_active_neg_cap", cfg.slow_res_neg_cap))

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


# ---------------------------------------------------------------------------
# Unified Online Model Wrapper: `PhysTTv7Model`
# ---------------------------------------------------------------------------


class PhysTTv7Model(PhysTTv6Model):
    """`PhysTT-v7` Dual-Timescale Upgraded Physics Transformer."""

    def __init__(
        self,
        config: PhysTTv7Config | None = None,
        *,
        device_spec: Any | None = None,
        ablation_mode: str | None = None,
    ) -> None:
        if config is not None:
            cfg = copy.deepcopy(config)
        elif ablation_mode is not None:
            cfg = PhysTTv7Config.for_ablation(ablation_mode)
        else:
            cfg = PhysTTv7Config()

        if device_spec is not None and hasattr(device_spec, "timely_deadline_ms"):
            d_ms = float(device_spec.timely_deadline_ms)
            cfg.deadline_ms = d_ms
            cfg.east_fls_min_ms = max(5.0, d_ms + 5.0)

        self.cfg: PhysTTv7Config = cfg
        self.arch_name = "phystt_v7"
        self.device_spec = device_spec
        self.device = _resolve_device(cfg.device)
        self._compat_cfg = cfg.to_fast_slow_compat_cfg()

        self._seed_all(int(cfg.seed))
        self.net: PhysTTv7Net = PhysTTv7Net(cfg).to(self.device)
        self.warm_prior = PhysTTv5WarmPrior(cfg.fast_rank, cfg)
        self.memory = _V7WindowedCLSMemory(cfg)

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

    def make_oof_scorer(self) -> PhysTTv7OOFScorer:
        return PhysTTv7OOFScorer(self)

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
    ) -> _V7WindowedShotRecord | None:
        base_rec = super()._mine_shot_record(
            X,
            times,
            fm,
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
        )
        if base_rec is None:
            return None

        is_short_prec = False
        if is_disrupt:
            onset_thr = float(getattr(self.cfg, "rsi_short_precursor_onset_ms", 85.0))
            pos_m = base_rec.y_bin >= 0.5
            imm_frac = float(np.mean(base_rec.y_3h[pos_m, 1] >= 0.5)) if np.any(pos_m) else 0.0
            vde_tail = float(np.max(X[-min(len(X), 10) :, IDX_FEAT_VDE_POWER])) if len(X) > 0 else 0.0
            if float(fls_onset_ms) <= onset_thr or imm_frac >= 0.75 or (vde_tail >= 1.25 and imm_frac >= 0.50):
                is_short_prec = True

        return _V7WindowedShotRecord(
            shot_id=base_rec.shot_id,
            rank=base_rec.rank,
            is_disrupt=base_rec.is_disrupt,
            ip_band=base_rec.ip_band,
            era=base_rec.era,
            outcome_kind=base_rec.outcome_kind,
            X_wins=base_rec.X_wins,
            FM_wins=base_rec.FM_wins,
            y_3h=base_rec.y_3h,
            w_3h=base_rec.w_3h,
            y_bin=base_rec.y_bin,
            X_cand_wins=base_rec.X_cand_wins,
            FM_cand_wins=base_rec.FM_cand_wins,
            fls_onset_ms=float(fls_onset_ms),
            is_short_precursor=is_short_prec,
        )

    def score_shot(
        self,
        shot_data: Any,
        *,
        ip_band: str | None = None,
        state_gate: np.ndarray | None = None,
        tau_watch: float | None = None,
        compute_shap: bool = False,
        return_attn: bool = False,
    ) -> PhysTTv7RiskOutput:
        """Strictly causal scoring with `IntraShotV7Adapter` and exact 3-term / 5-term additivity."""
        _ = (tau_watch, compute_shap)
        X, _, fm, inferred_band = self._extract_shot_65(shot_data)
        band = inferred_band if ip_band is None else str(ip_band)
        n = len(X)
        cfg = self.cfg

        if n == 0:
            e1 = np.empty(0, dtype=np.float64)
            e1_f32 = np.empty(0, dtype=np.float32)
            e5 = np.empty((0, N_PATHWAYS), dtype=np.float64)
            return PhysTTv7RiskOutput(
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
                    "w_fast_delta_norm": e1_f32,
                    "b_fast_delta_norm": e1_f32,
                    "b_f_delta_norm": e1_f32,
                    "b_p_delta_norm": e1_f32,
                    "ttt_delta_norm": e1_f32,
                    "gamma_delta_norm": e1_f32,
                    "beta_delta_norm": e1_f32,
                    "surprise_trace": e1_f32,
                    "intra_innov_trace": e1_f32,
                    "intra_ramp_coh_trace": e1_f32,
                    "intra_vde_rate_trace": e1_f32,
                    "delta_intra_surge": e1_f32,
                    "anchor_frozen_trace": np.empty(0, dtype=np.int8),
                    "intra_ttt_n_params_updated": 0,
                    "intra_ttt_n_steps": 0,
                    "intra_ttt_delta_l2_norm": 0.0,
                    "intra_ttt_loss_init": 0.0,
                    "intra_ttt_loss_final": 0.0,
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
            z0_f32 = np.zeros(n, dtype=np.float32)
            p0 = np.zeros((n, N_PATHWAYS), dtype=np.float64)
            return PhysTTv7RiskOutput(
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
                    "w_fast_delta_norm": z0_f32,
                    "b_fast_delta_norm": z0_f32,
                    "b_f_delta_norm": z0_f32,
                    "b_p_delta_norm": z0_f32,
                    "ttt_delta_norm": z0_f32,
                    "gamma_delta_norm": z0_f32,
                    "beta_delta_norm": z0_f32,
                    "surprise_trace": z0_f32,
                    "intra_innov_trace": z0_f32,
                    "intra_ramp_coh_trace": z0_f32,
                    "intra_vde_rate_trace": z0_f32,
                    "delta_intra_surge": z0_f32,
                    "anchor_frozen_trace": np.zeros(n, dtype=np.int8),
                    "intra_ttt_n_params_updated": 0,
                    "intra_ttt_n_steps": 0,
                    "intra_ttt_delta_l2_norm": 0.0,
                    "intra_ttt_loss_init": 0.0,
                    "intra_ttt_loss_final": 0.0,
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
        n_cap = float(self._active_neg_cap)
        clip_v = float(cfg.logit_clip)

        v0_shift = (
            float(self._v0_dc_shift)
            if (cfg.use_jtext_core and cfg.use_slow_inter and self._version == 0 and cfg.use_v0_dc_align)
            else 0.0
        )

        orig_ref_r = cfg.fast_prefix_ref_r
        surge_mult = 1.0
        surge_cap_val = float(cfg.fast_v7_surge_cap)
        if has_slow and cfg.use_fast_intra:
            surge_mult = float(cfg.fast_v7_post_refit_surge_scale)
            surge_cap_val = float(cfg.fast_v7_post_refit_surge_cap)
            cfg.fast_prefix_ref_r = float(cfg.fast_v7_post_refit_prefix_ref_r)

        try:
            # 1. Frozen L0 + L1 (Stem + Frozen Block 1)
            with torch.no_grad():
                xt = torch.from_numpy(X[None, :, :]).to(self.device)
                fmt = torch.from_numpy(fm[None, :, :]).to(self.device)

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

                p1_cols = [
                    src_tot_t.unsqueeze(-1),
                    base_lora_t.unsqueeze(-1),
                    slow_tot_t.unsqueeze(-1),
                    slow_dec["p_monotone_skip"][0],
                    slow_dec["monotone_skip"][0].unsqueeze(-1),
                    slow_dec["thm_contrib"][0],
                    slow_dec["p_logits"][0],
                    slow_dec["g_logit"][0].unsqueeze(-1),
                    slow_dec["logits_3h"][0],
                ]
                p1_np = torch.cat(p1_cols, dim=-1).detach().cpu().numpy().astype(np.float64)
                source_core = np.ascontiguousarray(p1_np[:, 0])
                base_on_lora = p1_np[:, 1]
                slow_total = np.ascontiguousarray(p1_np[:, 2])
                p_slow_l2 = np.ascontiguousarray(p1_np[:, 3:8])
                mono_skip = np.ascontiguousarray(p1_np[:, 8])
                thm_contrib = np.ascontiguousarray(p1_np[:, 9:13])
                p_mod = np.ascontiguousarray(p1_np[:, 13:18])
                g_mod = np.ascontiguousarray(p1_np[:, 18])
                h3_mod = np.ascontiguousarray(p1_np[:, 19:22])

                if r_b2_act > 0 or use_head_act or (not cfg.use_jtext_core):
                    if not cfg.use_jtext_core:
                        inter_slow_lora = np.zeros(n, dtype=np.float64)
                        inter_head = slow_total.copy()
                    else:
                        inter_slow_lora = (
                            (base_on_lora - source_core) if r_b2_act > 0 else np.zeros(n, dtype=np.float64)
                        )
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

                # 3. L2 IntraShotV7Adapter (5ms Quiet-Phase Anchored Baseline + Innovation/Momentum/VDE)
                coh_seq = np.clip(np.asarray(X[:, IDX_FEAT_COHERENCE], dtype=np.float64), 0.0, 4.0)
                warm_p = self.warm_prior.get_prior(band, use_warm_prior=bool(cfg.use_rsi_warm_prior))
                r_for_l2_t = (
                    (slow_tot_t - v0_shift).clamp(-clip_v, clip_v).unsqueeze(0)
                    if v0_shift != 0.0
                    else slow_tot_t.unsqueeze(0)
                )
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
                    fault_masks=fm,
                    surge_scale_mult=surge_mult,
                    surge_cap=surge_cap_val,
                )
                fast_trace = l2_res["fast_trace"]
                surprise = np.asarray(l2_res["surprise_tilde"], dtype=np.float64)

            # 4. ChunkedCausalTTT: real online gradient adaptation on Block-2 + Head (outside no_grad!)
            if cfg.use_fast_intra and bool(getattr(cfg, "ttt_enabled", True)):
                ext_g = None if state_gate is None else np.where(np.asarray(state_gate, dtype=np.int8) > 0, 1, 0).astype(np.int8)
                ttt_runner = ChunkedCausalTTT(cfg)
                ttt_total, ttt_tel = ttt_runner.run_shot(
                    self.net,
                    h1,
                    basis_dict,
                    tc_t,
                    slow_total,
                    fast_trace["anchor_frozen_trace"],
                    ext_g,
                    r_b2_act=r_b2_act,
                    use_head_act=use_head_act,
                    pos_cap=p_cap,
                    neg_cap=n_cap,
                    clip_v=clip_v,
                    v0_shift=v0_shift,
                )
                fast_trace.update(ttt_tel)
                r_ttt_net_delta = ttt_total - slow_total
            else:
                fast_trace.update(
                    {
                        "intra_ttt_n_params_updated": 0,
                        "intra_ttt_n_steps": 0,
                        "intra_ttt_delta_l2_norm": 0.0,
                        "intra_ttt_loss_init": 0.0,
                        "intra_ttt_loss_final": 0.0,
                    }
                )
                r_ttt_net_delta = np.zeros(n, dtype=np.float64)

            if cfg.use_fast_intra:
                res_lat = l2_res["res_lat"]
                r_ttt_lat_delta = np.zeros(n, dtype=np.float64)
                if res_lat is not None:
                    with torch.no_grad():
                        h1_phys_ttt = h1[:, :, :N_PATHWAYS, :] + res_lat[None, :, None, :]
                        h1_ttt = torch.cat([h1_phys_ttt, h1[:, :, N_PATHWAYS:, :]], dim=2)
                        ttt_dec = self.net.run_block2_head_chunked(
                            h1_ttt,
                            basis_dict,
                            tc_t,
                            active_rank_b2=r_b2_act,
                            use_slow_head=use_head_act,
                            pos_res_cap=p_cap,
                            neg_res_cap=n_cap,
                            return_pathway_attn=return_attn,
                        )
                        r_ttt_h2 = (
                            ttt_dec["total_logit"][0].clamp(-clip_v, clip_v).detach().cpu().numpy().astype(np.float64)
                        )
                        if v0_shift != 0.0:
                            r_ttt_h2 = np.clip(r_ttt_h2 - v0_shift, -clip_v, clip_v)
                        r_ttt_lat_delta = r_ttt_h2 - slow_total

                after_calib = np.clip(slow_total + l2_res["delta_path_calib"], -clip_v, clip_v)
                intra_baseline_calib = after_calib - slow_total
                total_logit = np.clip(
                    after_calib + r_ttt_net_delta + r_ttt_lat_delta + l2_res["delta_ttt_surprise"],
                    -clip_v,
                    clip_v,
                )
                intra_ttt_surprise = total_logit - after_calib
            else:
                intra_baseline_calib = np.zeros(n, dtype=np.float64)
                intra_ttt_surprise = np.zeros(n, dtype=np.float64)
                total_logit = slow_total.copy()
        finally:
            cfg.fast_prefix_ref_r = orig_ref_r

        # Exact 3-term & 5-term decomposition parity (< 1e-12)
        inter_total_delta = inter_slow_lora + inter_head
        intra_total_delta = intra_baseline_calib + intra_ttt_surprise
        from .phys_transformer import _compute_phystt_component_shares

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
            slow_w16[:N_PATHWAYS] = (
                self.net.block2.slow_pathway_weights()[:N_PATHWAYS].detach().cpu().numpy().astype(np.float64)
            )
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

        return PhysTTv7RiskOutput(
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
    # Inter-Shot Refit with Sample-Adaptive Regularization, Tail-Margin, & Short-Precursor Weighting
    # ------------------------------------------------------------------

    def _fit_slow_mil_on_h1(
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
        tail_frac = float(np.clip(getattr(cfg, "rsi_tail_hard_frac", 0.15), 0.05, 0.40))
        tail_margin = mil_margin + float(getattr(cfg, "rsi_tail_margin_add", 0.65))
        tail_w = float(getattr(cfg, "rsi_tail_weight", 0.45))
        tail_safe_target = float(getattr(cfg, "rsi_tail_safe_target", 0.40))
        tail_supp_w = float(getattr(cfg, "rsi_tail_supp_weight", 0.18))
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

                    # 2. Shot-Level MIL Peak-Margin + Top-15% Tail-Margin Penalty (pAUC10)
                    if n_pos_b >= 2 and n_neg_b >= 2 and (w_mil_rank > 0.0 or w_mil_bce > 0.0):
                        z_win = out["total_logit"][:, -1].float().clamp(-clip_v, clip_v)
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
                                    diff_all = s_pos[:, None] - s_neg[None, :]
                                    w_pair_all = w_pos[:, None] * w_neg[None, :]
                                    loss_rank_all = (
                                        F.softplus((mil_margin - diff_all) / mil_temp) * w_pair_all
                                    ).sum() / w_pair_all.sum().clamp_min(1e-6)

                                    k_hard = max(2, min(len(s_neg), math.ceil(len(s_neg) * hn_frac)))
                                    hard_idx = torch.topk(s_neg, k=k_hard, largest=True).indices
                                    s_neg_h = s_neg[hard_idx]
                                    w_neg_h = w_neg[hard_idx]
                                    diff_h = s_pos[:, None] - s_neg_h[None, :]
                                    w_pair_h = w_pos[:, None] * w_neg_h[None, :]
                                    loss_rank_hard = (
                                        F.softplus((mil_margin - diff_h) / mil_temp) * w_pair_h
                                    ).sum() / w_pair_h.sum().clamp_min(1e-6)

                                    # Smooth upper-tail margin on top-15% hardest safe peaks
                                    k_tail = max(2, min(len(s_neg), math.ceil(len(s_neg) * tail_frac)))
                                    tail_idx = torch.topk(s_neg, k=k_tail, largest=True).indices
                                    s_neg_tail = s_neg[tail_idx]
                                    w_neg_tail = w_neg[tail_idx]
                                    diff_tail = s_pos[:, None] - s_neg_tail[None, :]
                                    w_pair_tail = w_pos[:, None] * w_neg_tail[None, :]
                                    loss_rank_tail = (
                                        F.softplus((tail_margin - diff_tail) / mil_temp) * w_pair_tail
                                    ).sum() / w_pair_tail.sum().clamp_min(1e-6)

                                    loss = loss + w_mil_rank * (
                                        0.30 * loss_rank_all
                                        + (0.70 - tail_w) * loss_rank_hard
                                        + tail_w * loss_rank_tail
                                    )

                                    if tail_supp_w > 0.0:
                                        loss_tail_supp = (
                                            F.softplus((s_neg_tail - tail_safe_target) / mil_temp) * w_neg_tail
                                        ).sum() / w_neg_tail.sum().clamp_min(1e-6)
                                        loss = loss + tail_supp_w * loss_tail_supp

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

                    # 3. Sample-Adaptive L2 Anchor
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
        fresh = PhysTTv7Net(cfg).to(self.device)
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

        sched = phystt_v7_rsi_schedule(self.memory.n_target_total, cfg)
        max_wins = int(sched["max_windows"])
        short_mult = float(getattr(cfg, "rsi_short_precursor_mult", 1.35))

        X_t_l, FM_t_l, Y3_t_l, W3_t_l, yb_t_l = [], [], [], [], []
        shot_spans: list[tuple[int, int, int, _V5WindowedShotRecord, float]] = []
        off = 0
        n_short_prec = 0
        for rec, sw_raw in tgt_weighted:
            sw = float(sw_raw)
            if rec.is_disrupt and getattr(rec, "is_short_precursor", False):
                sw *= short_mult
                n_short_prec += 1
            m = len(rec.y_bin)
            X_t_l.append(rec.X_wins)
            FM_t_l.append(rec.FM_wins)
            Y3_t_l.append(rec.y_3h)
            W3_t_l.append(rec.w_3h * sw)
            yb_t_l.append(rec.y_bin)
            shot_spans.append((off, off + m, fold_map[rec.shot_id], rec, sw))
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

        if not cfg.use_jtext_core:
            return PhysTTv6Model._consolidated_rsi_refit(self, current_rank)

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
            ncap: float,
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
                        neg_cap=ncap,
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
                ncap=self._active_neg_cap,
            )
            for clo, chi, _, _, _, csid in cand_spans:
                cand_span_by_sid[csid] = (clo, chi)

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
                        ncap=self._active_neg_cap,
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
                        ncap=self._active_neg_cap,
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
                ncap=self._active_neg_cap,
            )
            if cur_oof_cand is not None and sc_cand_all is not None:
                cur_oof_cand[:] = sc_cand_all

        # Identify top 15% hardest OOF safe peaks strictly from historical buffer (0..k-1)
        oof_safe_peaks_by_sid: dict[int, float] = {}
        for lo, hi, _, rec_s, _ in shot_spans:
            if (not rec_s.is_disrupt) and hi > lo:
                pk_s = float(np.max(cur_oof_preds[lo:hi]))
                if cur_oof_cand is not None and rec_s.shot_id in cand_span_by_sid:
                    clo, chi = cand_span_by_sid[rec_s.shot_id]
                    if chi > clo:
                        pk_s = max(pk_s, float(np.max(cur_oof_cand[clo:chi])))
                oof_safe_peaks_by_sid[rec_s.shot_id] = pk_s
        hard_safe_sids: set[int] = set()
        tail_frac_cfg = float(np.clip(getattr(cfg, "rsi_tail_hard_frac", 0.15), 0.05, 0.40))
        if len(oof_safe_peaks_by_sid) >= 6:
            q_cut = float(np.quantile(list(oof_safe_peaks_by_sid.values()), 1.0 - tail_frac_cfg))
            hard_safe_sids = {sid for sid, val in oof_safe_peaks_by_sid.items() if val >= q_cut}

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

        hard_safe_mult = float(getattr(cfg, "rsi_oof_hard_safe_mult", 1.50))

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
                    if rec_s.shot_id in hard_safe_sids:
                        sm *= hard_safe_mult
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
                    if rec_s.shot_id in hard_safe_sids:
                        s_weight *= hard_safe_mult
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
                ncap=neg_cap_new,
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
                    ncap=neg_cap_new,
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
            ncap=neg_cap_new,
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
            self._active_neg_cap = neg_cap_new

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
                    sc_fk = _eval_h1_logits(
                        final_oof_states[fk],
                        torch.cat(h1_c_l, dim=0),
                        torch.cat(ple_c_l, dim=0),
                        torch.cat(xas_c_l, dim=0),
                        torch.cat(tc_c_l, dim=0),
                        rb2=self._active_r_b2,
                        sh=train_head,
                        pcap=self._active_pos_cap,
                        ncap=self._active_neg_cap,
                    )
                    for slo, shi in s_ranges:
                        if shi > slo:
                            oof_norm_peaks.append(float(np.max(sc_fk[slo:shi])))
            if oof_norm_peaks:
                pk_arr = np.asarray(oof_norm_peaks, dtype=np.float64)
                pk_med = float(np.median(pk_arr))
                q_align = float(np.clip(cfg.oof_align_quantile, 0.50, 0.95))
                if q_align > 0.52 and len(pk_arr) >= 6:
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
            "active_pos_cap": float(self._active_pos_cap),
            "active_neg_cap": float(self._active_neg_cap),
            "n_short_precursor": int(n_short_prec),
            "n_oof_hard_safe": len(hard_safe_sids),
            "long_stream_forgetting_active": bool(
                self.memory.n_target_total > int(getattr(cfg, "long_stream_forgetting_after", 600))
            ),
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
    # Persistence & Clean Shot-0 Stream Cloning (`v7`, `v6`, and `v5b` checkpoints)
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": "phystt_v7",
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
        config: PhysTTv7Config | None = None,
        ablation_mode: str | None = None,
        config_overrides: Mapping[str, Any] | None = None,
        device_spec: Any | None = None,
    ) -> PhysTTv7Model:
        """Load a `PhysTT-v7`, `PhysTT-v6`, OR frozen `PhysTT-v5b` foundation checkpoint cleanly."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        ckpt_arch = str(payload.get("arch", "phystt_v5"))
        is_prior_ckpt = ckpt_arch != "phystt_v7"
        default_v7 = PhysTTv7Config().serialize()
        valid_keys = set(default_v7.keys())

        if config is not None:
            cfg = copy.deepcopy(config)
        else:
            if is_prior_ckpt:
                raw_cfg = dict(default_v7)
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
                ab_cfg = PhysTTv7Config.for_ablation(ablation_mode).serialize()
                for k in (
                    "use_jtext_core",
                    "use_fast_intra",
                    "use_slow_inter",
                    "use_slow_lora",
                    "use_slow_head",
                    "use_rsi_warm_prior",
                ):
                    raw_cfg[k] = ab_cfg[k]
            cfg = PhysTTv7Config(**raw_cfg)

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
    ) -> PhysTTv7Model:
        new_cfg = copy.deepcopy(self.cfg)
        if ablation_mode is not None:
            ab = PhysTTv7Config.for_ablation(ablation_mode)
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

        clone = PhysTTv7Model(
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


def build_phystt_v7_model(
    *,
    config: PhysTTv7Config | None = None,
    ablation_mode: str | None = None,
    device_spec: Any | None = None,
) -> PhysTTv7Model:
    return PhysTTv7Model(config=config, ablation_mode=ablation_mode, device_spec=device_spec)


# 1-line drop-in compatibility aliases
PhysTTConfig = PhysTTv7Config
PhysTTFastSlowModel = PhysTTv7Model
PhysTTNet = PhysTTv7Net
PhysTTOOFScorer = PhysTTv7OOFScorer
build_phystt_model = build_phystt_v7_model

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
    "V7_P1_FAST_INDICES",
    "V7_P2_FAST_INDICES",
    "V7_P5_FAST_INDICES",
    "CausalMultiScaleStemV5",
    "ChunkedCausalTTT",
    "DECAFGraphTransformerBlock",
    "HighGainIntraShotEngine",
    "IntraShotV7Adapter",
    "PhysTTConfig",
    "PhysTTFastSlowModel",
    "PhysTTNet",
    "PhysTTOOFScorer",
    "PhysTTv5WarmPrior",
    "PhysTTv7Config",
    "PhysTTv7Model",
    "PhysTTv7Net",
    "PhysTTv7OOFScorer",
    "PhysTTv7RiskOutput",
    "PhysV6AdditiveHead",
    "UniversalTheoremTokenizer",
    "build_phystt_model",
    "build_phystt_v7_model",
    "compute_causal_temp_ctx_np",
    "compute_causal_temp_ctx_torch",
    "ensure_phys65_np",
    "phystt_v7_rsi_schedule",
]

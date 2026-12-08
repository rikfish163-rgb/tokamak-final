"""True Parameter-Efficient Cross-Tokamak Transfer (`J-TEXT -> EAST`) with Delayed-Arrival Intra-Shot
Adaptation and Inter-Shot RSI Self-Evolution (`TrueTransferFastSlowModel`).

Core scientific architecture (4 strictly decoupled layers):
1. **Frozen J-TEXT Physics-Monotone Foundation (`JTextFoundation`)**:
   - Trained 100% on source device (J-TEXT `TRAIN1353`) with Shen 2026 FLS onset labeling,
     120 ms J-TEXT normal ramp-down exclusion, and strict physical `MONOTONE_CONSTRAINTS`
     (`phys43_transfer`).
   - 5 isolated monotone LightGBM-DART pathway encoders (`P1..P5`) + 3 multi-horizon monotone
     global interaction heads (`head_fls`, `head_imm`, `head_pre`) + `NormalStatePCARCE`.
   - **100% of J-TEXT tree splits stay FROZEN on the target tokamak** (verified by SHA-256
     `tree_structure_fingerprint()`). Exposes pathway logits, global logits, exact TreeSHAP,
     and frozen leaf indices (`pred_leaf=True`).
2. **Centerpiece #1 — Strictly Causal Delayed-Arrival Intra-Shot Adaptation
   (`DelayedArrivalIntraAdapter`)**:
   - Ephemeral fast weights (`delta_W`, `delta_b`, `gamma_fast`, `beta_fast`) start 100% neutral
     at `t = 0`, update ONLY in `S0: Safe`, freeze bit-identically in `S1/S2/S3` (plus hot-start
     safe bypass), and reset cleanly to neutral at shot end.
   - Uses an explicit **FIFO Delayed-Arrival Queue** (`forecast_horizon_steps = H`, default 4 steps
     = 20 ms at 5 ms stride): forecasts `u(t + H | t)` and `r(t + H | t)` at step `t`, and computes
     realized innovations `e_phys(t')`, `e_risk(t')` **ONLY when real clock reaches `t' = t + H`**
     (ZERO look-ahead, zero labels!).
   - Drives 3 intra-shot mechanisms from arrived innovations:
     (a) Closed-form forgetting-factor RLS / `TTT-Linear` update of `W_fast` & quiet innovation scales;
     (b) Positive **risk-directed multi-pathway prediction surprise** `S_surprise(t')` (suppresses
         benign E4/E5 oscillations while firing early on real instability breakaways);
     (c) Smooth 4-step ramped, baseline-centered per-pathway FiLM `(gamma_fast, beta_fast)` +
         precursor-gated quiet-baseline re-centering & contrast amplification.
3. **Centerpiece #2 — Inter-Shot RSI Self-Evolution Engine (`InterShotRSIEvolver`)**:
   - Strictly causal post-shot (`predict -> seal -> reveal -> RSI evolve`), backed by CLS Dual
     Memory (Ai 2026 recency + stratified Tier-3 capped <=30% + 2-pass hard-negative mining +
     online causal target FLS):
     (a) **RSI Intra-Shot Warm Prior (`RSIIntraPrior`)**: per-`Ip`-band safe dynamics prior
         `(W_prior, b_prior, sigma_prior, mu_ref)` accumulated from verified past safe shots;
     (b) **Transfer Layer 1 — Bayesian J-TEXT Leaf-Value Calibration (`JTextLeafCalibrator`)**:
         keeps 100% of J-TEXT's frozen tree splits and solves damped L2-regularized Newton-MM leaf
         offsets `Delta v_l` strictly in J-TEXT's leaf basis, with 3-Fold shot-grouped OOF tables;
     (c) **Transfer Layer 2 — Slow Pathway/Surprise RLS (`SlowRLSCombiner`) + Zero-Forgetting
         `PathwayPrototypeMemory`** (disabled during OOF recalibration) + optional causal input
         median-centering;
     (d) **Transfer Layer 3 — Optional Tiny Bounded Monotone Residual (`BoundedResidualAdapter`)**:
         <= 30 shallow depth-3 monotone LightGBM trees trained on top of calibrated J-TEXT margin
         (`init_score = f_JTEXT_cal`), hard-clamped `|Delta f_res| <= max_residual_logit`, 3-Fold OOF;
     (e) **RSI Self-Verification Acceptance Gate**: evaluates strict 3-Fold OOF utility
         (`pAUC10 + 0.5 * AUC`) before committing periodic updates, rejecting/damping regressions.
4. **Exact Glass-Box Decomposition & Negative Control Mode**:
   - Exact additivity to `< 1e-9`:
       `total_logit == jtext_core_logit + inter_leaf_delta + inter_residual_delta + proto_delta + intra_fast_delta`
   - Explicit `jtext_contribution_share` & `component_shares` telemetry.
   - `use_jtext_core=False` runs the exact apples-to-apples EAST-Only Negative Control (`R0`).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import warnings
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

try:
    import lightgbm as lgb

    HAS_LGBM = True
except Exception:  # pragma: no cover
    lgb = None
    HAS_LGBM = False

from .models_fast_slow import (
    N_COMBINER_WEIGHTS,
    N_PAIRWISE,
    N_PATHWAYS,
    PAIRWISE_INDEX_PAIRS,
    PATHWAY_NAMES,
    CLSDualMemory,
    FastSlowConfig,
    NormalStatePCARCE,
    OnlineCausalNormalRCE,
    PathwayRiskOutput,
    ShotWitnessRecord,
    SlowRLSCombiner,
    _balance_binary_weights,
    _build_combiner_features,
    _extract_outcome_fields,
    _extract_shot_fields,
    _logit_clip,
    _pathway_norm_embeddings,
    _predict_tree_logits,
    _predict_tree_pathway_shap,
    _resolve_pathway_slices,
    _sample_even_indices,
    _sigmoid,
    _trim_jtext_normal_rampdown,
    compute_fls_onsets,
    estimate_target_precursor_onset,
    mine_shot_witnesses,
)
from .thresholds_multi import IP_BANDS

# ---------------------------------------------------------------------------
# Dynamic Physics Feature & Monotonicity Contract Loader
# ---------------------------------------------------------------------------


def _load_physics_contract() -> Tuple[int, Dict[str, slice], Tuple[int, ...]]:
    """Dynamically load feature count, pathway slices, and physical monotonicity vector."""
    try:
        from . import physics_features as _pf  # noqa: PLC0415

        n_feat = int(_pf.N_FEATURES)
        slices = dict(_pf.PATHWAY_SLICES)
        mono = getattr(_pf, "MONOTONE_CONSTRAINTS", None)
        if mono is not None and len(mono) == n_feat:
            mono_t = tuple(int(m) for m in mono)
        else:
            mono_t = tuple([0] * n_feat)
        return n_feat, slices, mono_t
    except Exception:
        fallback_slices = {
            "P1": slice(0, 9),
            "P2": slice(9, 20),
            "P3": slice(20, 27),
            "P4": slice(27, 35),
            "P5": slice(35, 43),
        }
        return 43, fallback_slices, tuple([0] * 43)


def _resolve_monotone_vector(
    n_features: int,
    monotone_constraints: Optional[Sequence[int]] = None,
    use_monotone: bool = True,
) -> Tuple[int, ...]:
    if not use_monotone:
        return tuple([0] * int(n_features))
    if monotone_constraints is not None:
        if len(monotone_constraints) != int(n_features):
            raise ValueError(
                f"monotone_constraints length {len(monotone_constraints)} != n_features {n_features}"
            )
        return tuple(int(np.clip(int(v), -1, 1)) for v in monotone_constraints)
    n_def, _, mono_def = _load_physics_contract()
    if n_def == int(n_features):
        return mono_def
    return tuple([0] * int(n_features))


def _compute_pauc_norm(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.10) -> float:
    """Fast normalized partial AUC on [0, max_fpr] for RSI self-verification gate."""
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
        if idx < len(fpr) and idx > 0:
            f0, f1 = float(fpr[idx - 1]), float(fpr[idx])
            t0, t1 = float(tpr[idx - 1]), float(tpr[idx])
            t_interp = t0 + (t1 - t0) * (mf - f0) / max(f1 - f0, 1e-12)
        else:
            t_interp = float(ty[-1])
        fx = np.append(fx, mf)
        ty = np.append(ty, t_interp)
    trap_fn = getattr(np, "trapezoid", np.trapz)
    return float(max(0.0, min(1.0, float(trap_fn(ty, fx)) / mf)))


# ---------------------------------------------------------------------------
# Strictly Causal 24-Dim Temporal Trajectory Context (`TempCtx`, r6_sota)
# ---------------------------------------------------------------------------

N_TEMP_CTX_CHANNELS: int = N_PATHWAYS + 1  # [P1..P5, g_jtext]
N_TEMP_CTX: int = 4 * N_TEMP_CTX_CHANNELS  # 24 dims: cur, delta25ms, max100ms, sust50_vs_250ms


def compute_causal_temp_ctx(
    p_jtext: np.ndarray,
    g_jtext: np.ndarray,
    *,
    seg_slices: Optional[Sequence[Tuple[int, int]]] = None,
    delta_steps: int = 5,
    max_window_steps: int = 20,
    short_mean_steps: int = 10,
    long_mean_steps: int = 50,
) -> np.ndarray:
    """Compute strictly causal 24-dim temporal trajectory features from frozen J-TEXT logits.

    Channels (6): `[p_jtext[:, 0..4], g_jtext]`.
    Blocks (4 x 6 = 24 dims):
      0..5   : `cur` (current frozen J-TEXT logit)
      6..11  : `delta_25ms` (`s[t] - s[max(0, t - 5)]`, 25ms @ 5ms stride)
      12..17 : `max_100ms` (`max_{k in [max(0, t - 19), t]} s[k]`, 100ms causal max)
      18..23 : `sustained_50_vs_250ms` (`mean_10step - mean_50step`, sustained ramp vs baseline)

    Strictly zero-lookahead: for any prefix `0..t_cut`, output is bit-identical to running on
    the full shot and slicing `[:t_cut]`. When `seg_slices` is given, each contiguous segment is
    processed independently (zero cross-segment bleed during OOF recalibration).
    """
    p_arr = np.asarray(p_jtext, dtype=np.float64)
    g_arr = np.asarray(g_jtext, dtype=np.float64)
    n = len(p_arr)
    if n == 0:
        return np.empty((0, N_TEMP_CTX), dtype=np.float32)

    S = np.empty((n, N_TEMP_CTX_CHANNELS), dtype=np.float64)
    S[:, :N_PATHWAYS] = np.where(np.isfinite(p_arr), p_arr, 0.0)
    S[:, N_PATHWAYS] = np.where(np.isfinite(g_arr), g_arr, 0.0)

    out = np.empty((n, N_TEMP_CTX), dtype=np.float32)
    spans = list(seg_slices) if seg_slices else [(0, n)]
    d_lag = max(1, int(delta_steps))
    w_max = max(1, int(max_window_steps))
    w_short = max(1, int(short_mean_steps))
    w_long = max(w_short, int(long_mean_steps))
    c_dim = N_TEMP_CTX_CHANNELS

    for lo, hi in spans:
        if hi <= lo:
            continue
        sub = S[lo:hi]
        L = hi - lo

        # 1. Current value (6)
        cur = sub

        # 2. 25ms causal delta (6)
        if L > d_lag:
            prev = np.concatenate([np.repeat(sub[:1], d_lag, axis=0), sub[:-d_lag]], axis=0)
        else:
            prev = np.repeat(sub[:1], L, axis=0)
        delta_25 = cur - prev

        # 3. 100ms causal trailing max (6)
        if w_max == 1 or L == 1:
            max_100 = cur
        else:
            pad = np.repeat(sub[:1], w_max - 1, axis=0)
            padded = np.concatenate([pad, sub], axis=0)
            win = np.lib.stride_tricks.sliding_window_view(padded, window_shape=w_max, axis=0)
            # win has shape (L, c_dim, w_max)
            max_100 = np.max(win, axis=2)

        # 4. 50ms-vs-250ms causal sustained rise (6)
        cs = np.empty((L + 1, c_dim), dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(sub, axis=0, out=cs[1:])
        idx = np.arange(1, L + 1, dtype=np.int64)
        lo_s = np.maximum(0, idx - w_short)
        lo_l = np.maximum(0, idx - w_long)
        mean_s = (cs[idx] - cs[lo_s]) / (idx - lo_s)[:, None]
        mean_l = (cs[idx] - cs[lo_l]) / (idx - lo_l)[:, None]
        sust = mean_s - mean_l

        out[lo:hi, 0:c_dim] = cur
        out[lo:hi, c_dim : 2 * c_dim] = delta_25
        out[lo:hi, 2 * c_dim : 3 * c_dim] = max_100
        out[lo:hi, 3 * c_dim : 4 * c_dim] = sust

    return out


def _fallback_temp_ctx_from_jt(p_jtext: np.ndarray, g_jtext: np.ndarray) -> np.ndarray:
    """Pointwise fallback TempCtx `[cur, 0, cur, 0]` for legacy checkpoints lacking `_temp_ctx_w`."""
    n = len(p_jtext)
    if n == 0:
        return np.empty((0, N_TEMP_CTX), dtype=np.float32)
    c_dim = N_TEMP_CTX_CHANNELS
    cur = np.empty((n, c_dim), dtype=np.float32)
    cur[:, :N_PATHWAYS] = np.where(np.isfinite(p_jtext), p_jtext, 0.0)
    cur[:, N_PATHWAYS] = np.where(np.isfinite(g_jtext), g_jtext, 0.0)
    out = np.zeros((n, N_TEMP_CTX), dtype=np.float32)
    out[:, 0:c_dim] = cur
    out[:, 2 * c_dim : 3 * c_dim] = cur
    return out


def _match_cand_indices(X_full: np.ndarray, X_cand: np.ndarray) -> np.ndarray:
    """Match compact candidate rows `X_cand (M, D)` back to their exact grid indices in `X_full (G, D)`."""
    m = len(X_cand)
    g = len(X_full)
    if m == 0 or g == 0:
        return np.empty(0, dtype=np.int64)
    k_cols = min(8, X_full.shape[1])
    xf = np.where(np.isfinite(X_full[:, :k_cols]), X_full[:, :k_cols], 0.0).astype(np.float64, copy=False)
    xc = np.where(np.isfinite(X_cand[:, :k_cols]), X_cand[:, :k_cols], 0.0).astype(np.float64, copy=False)
    # (M, G) squared L2 distance on first k_cols; M <= 32 so tiny and exact
    diff = xc[:, None, :] - xf[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    return np.argmin(dist2, axis=1).astype(np.int64)


# ---------------------------------------------------------------------------
# Soft-Capped Pairwise Combiner (Prevents H-Mode Quadratic Blow-Ups!)
# ---------------------------------------------------------------------------


def _soft_cap_pairwise(
    r_pos_p: np.ndarray,
    r_pos_q: np.ndarray,
    cap: float = 2.0,
) -> np.ndarray:
    """Bounded smooth pairwise interaction: `cap * tanh((ReLU(r_p)*ReLU(r_q)) / cap)` <= cap."""
    prod = r_pos_p * r_pos_q
    c = float(cap)
    if c <= 0.0:
        return prod
    return c * np.tanh(prod / c)


def _build_transfer_combiner_features(
    pathway_logits: np.ndarray,
    fast_ood_logit: np.ndarray,
    *,
    pairwise_soft_cap: float = 2.0,
) -> np.ndarray:
    """Build exact 16-dim combiner feature matrix `[r_1..r_5, softcap(ReLU(r_p)*ReLU(r_q)) (10), r_ood]`."""
    r = np.asarray(pathway_logits, dtype=np.float64)
    ood = np.asarray(fast_ood_logit, dtype=np.float64)
    n = len(r)
    phi = np.empty((n, N_COMBINER_WEIGHTS), dtype=np.float64)
    phi[:, :N_PATHWAYS] = r
    r_pos = np.maximum(r, 0.0)
    for k, (p, q) in enumerate(PAIRWISE_INDEX_PAIRS):
        phi[:, N_PATHWAYS + k] = _soft_cap_pairwise(r_pos[:, p], r_pos[:, q], cap=pairwise_soft_cap)
    phi[:, N_PATHWAYS + N_PAIRWISE] = ood
    return phi


class SoftCappedSlowRLSCombiner(SlowRLSCombiner):
    """`SlowRLSCombiner` with bounded `cap * tanh(ReLU(r_p)*ReLU(r_q)/cap)` pairwise synergy."""

    def __init__(self, cfg: FastSlowConfig, *, pairwise_soft_cap: float = 2.0) -> None:
        super().__init__(cfg)
        self.pairwise_soft_cap: float = float(pairwise_soft_cap)

    def predict(
        self,
        pathway_logits: np.ndarray,
        fast_ood_logit: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact additive decomposition with soft-capped pairwise terms."""
        r = np.asarray(pathway_logits, dtype=np.float64)
        ood = np.asarray(fast_ood_logit, dtype=np.float64)
        w_p = self.w[:N_PATHWAYS]
        w_pair = self.w[N_PATHWAYS : N_PATHWAYS + N_PAIRWISE]
        w_ood = float(self.w[-1])

        pathway_contrib = r * w_p[None, :]
        r_pos = np.maximum(r, 0.0)
        pairwise_contrib = np.empty((len(r), N_PAIRWISE), dtype=np.float64)
        for k, (p, q) in enumerate(PAIRWISE_INDEX_PAIRS):
            pairwise_contrib[:, k] = w_pair[k] * _soft_cap_pairwise(
                r_pos[:, p], r_pos[:, q], cap=self.pairwise_soft_cap
            )

        total_core = (
            float(self.bias)
            + np.sum(pathway_contrib, axis=1)
            + np.sum(pairwise_contrib, axis=1)
            + w_ood * ood
        )
        return total_core, pathway_contrib, pairwise_contrib


# ---------------------------------------------------------------------------
# Configuration & Exact Attribution Output Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TransferConfig:
    """Configuration for `TrueTransferFastSlowModel` (4-layer J-TEXT -> EAST Transfer)."""

    # --- High-level ablation & mode toggles (R0..R5) ---
    use_jtext_core: bool = True  # False = EAST-Only Negative Control (R0)
    use_fast_intra: bool = True  # Delayed-Arrival Intra-Shot Fast Adaptation (Centerpiece #1)
    use_slow_inter: bool = True  # Inter-Shot RSI Self-Evolution (Centerpiece #2)
    use_leaf_calib: bool = True  # Transfer Layer 1: Bayesian J-TEXT leaf calibration (0 EAST trees)
    use_proto_memory: bool = False  # Off by default in r5_sota (zero live-vs-OOF positive bias!)
    use_residual_adapter: bool = True  # Transfer Layer 3: Asymmetric bounded 3-horizon EAST residual (R5)
    use_inter_input_align: bool = False  # Optional conservative causal safe-shot input centering
    use_monotone_constraints: bool = True  # Strict physical monotonicity on J-TEXT Foundation
    use_east_fls: bool = True
    use_global_interaction: bool = True
    use_two_pass_hard_neg: bool = True
    use_rsi_warm_prior: bool = True  # RSI intra-shot warm prior per dimensionless Ip-band
    use_rsi_accept_gate: bool = True  # Strict 3-Fold OOF self-verification gate before committing
    # r5_sota v0->v1 continuity & bounded pairwise synergy
    pairwise_soft_cap: float = 2.0  # Smooth cap `2*tanh(x/2)` preventing H-mode quadratic blow-ups
    use_v0_dc_align: bool = True  # Strictly causal v0 safe-only DC alignment (0 disruption labels!)
    v0_logit_scale: float = 0.78  # Scale-consistent v0 factor matching post-v1 logit dynamic range
    v0_dc_shrink_k: float = 4.0  # Empirical-Bayes shrinkage shots for causal v0 safe median shift
    v0_dc_max_shift: float = 2.50  # Hard bound on causal v0 safe DC shift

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

    # --- Frozen J-TEXT Monotone Foundation (`JTextFoundation`) ---
    jtext_boosting: str = "dart"
    jtext_n_estimators_p: int = 130
    jtext_n_estimators_g: int = 130
    jtext_max_depth: int = 4
    jtext_num_leaves: int = 11
    jtext_global_max_depth: int = 5
    jtext_global_num_leaves: int = 15
    jtext_learning_rate: float = 0.06
    jtext_min_child_samples: int = 28
    jtext_reg_alpha: float = 0.75
    jtext_reg_lambda: float = 5.5
    jtext_colsample_bytree: float = 0.80
    jtext_subsample: float = 0.82
    jtext_global_min_weight: float = 0.55
    jtext_global_max_weight: float = 1.45
    jtext_head_fls_weight: float = 0.45
    jtext_head_imm_weight: float = 0.30
    jtext_head_pre_weight: float = 0.25
    jtext_imm_horizon_ms: float = 80.0
    jtext_imm_tau_ms: float = 60.0
    jtext_pre_horizon_ms: float = 400.0

    # --- Centerpiece #1: Unified Residual-Aware Delayed-Arrival Intra-Shot Adapter ---
    forecast_horizon_steps: int = 4  # H = 4 steps = 20 ms at 5 ms stride (strictly causal!)
    fast_prefix_steps: int = 6  # 30 ms warmup before intra-shot ramp begins
    fast_ramp_steps: int = 4  # Smooth 4-step (20 ms) FiLM & surprise ramp handoff
    fast_hot_start_gate: float = 1.35
    fast_default_watch_tau: float = 0.0
    fast_dev_gate: float = 2.40
    # Unified residual-aware FiLM on z_base = f_JTEXT_cal + f_res (gamma <= 1.0 damp, beta >= 0.0!)
    fast_eta_beta: float = 0.05
    fast_eta_gamma: float = 0.05
    fast_beta_pull: float = 0.30  # One-sided damping of persistently elevated safe baselines
    fast_max_beta: float = 0.35
    fast_gamma_min: float = 0.62
    fast_gamma_max: float = 1.00  # Volatility damping ONLY (never amplify noisy jitter!)
    # Closed-form RLS / TTT-Linear dynamics predictor on arrived H-step innovations
    ttt_rls_lambda: float = 0.94
    ttt_rls_init_p: float = 0.35
    ttt_step_scale: float = 0.55
    ttt_decay_to_prior: float = 0.02
    ttt_max_fro_norm: float = 1.60
    ttt_max_bias_norm: float = 1.20
    # Positive risk-directed prediction surprise (unified z_base + 5-pathway innovations!)
    surprise_deadzone: float = 1.45  # Ignore benign <= 1.45 sigma oscillation residuals
    surprise_sigma_floor: float = 0.28
    fast_ood_init_weight: float = 0.24  # Prior weight on intra-shot risk-directed surprise
    fast_g_surprise_weight: float = 0.35  # Share of unified z_base innovation in S_surprise
    # Optional contrast/baseline terms (off by default to prevent double-subtraction!)
    fast_baseline_pull: float = 0.0
    fast_max_baseline_shift: float = 0.85
    fast_contrast_amp: float = 0.0
    fast_contrast_z_gate: float = 2.10
    fast_contrast_sigma_floor: float = 0.30

    # --- Centerpiece #2: Inter-Shot RSI Self-Evolution ---
    # Layer 0: RSI Intra-Shot Warm Prior per dimensionless Ip-band
    rsi_prior_ema: float = 0.14
    rsi_prior_shrink_k: float = 6.0  # Empirical-Bayes shrinkage shots toward J-TEXT prior
    rsi_prior_min_s0_steps: int = 8  # Only absorb quiet S0 stats from calm safe shots

    # Layer 1: Bayesian J-TEXT Leaf-Value Calibration (0 EAST trees!)
    leaf_lambda: float = 5.0  # Early Shot-1..55 prior pseudo-shot count (prevents 13k-leaf overfit!)
    leaf_lambda_min: float = 3.5  # Late-campaign leaf prior for crisp E4/E5 adaptation
    leaf_max_delta: float = 0.50  # Max single-tree leaf shift
    leaf_max_total_delta: float = 3.50  # Hard bound on summed leaf delta per pathway/head
    leaf_newton_iters: int = 6  # Relaxed MM-Newton passes in J-TEXT leaf space
    leaf_mm_relax: float = 0.65  # Relaxed MM Hessian factor (faster convergence, zero unseen mutation)
    leaf_mix_half_shots: float = 8.0  # Smooth ramp from 0 -> 1 protecting Shots 1..55

    # Layer 2a: Slow Combiner RLS (16 non-negative weights + bias + w_global; gated until min_support!)
    rls_lambda: float = 0.985
    rls_prior_anchor: float = 0.35
    rls_max_step: float = 0.025
    rls_min_pathway_w: float = 0.05
    rls_max_pathway_w: float = 2.50
    rls_max_pair_w: float = 0.80
    rls_max_ood_w: float = 0.95

    # Layer 2b: Zero-Forgetting Pathway Prototype Memory (disabled by default; FP-suppression-only if enabled!)
    proto_max_per_class: int = 96
    proto_max_logit: float = 0.45
    proto_sigma: float = 1.60
    proto_fp_weight: float = 0.55
    proto_fn_weight: float = 0.0  # 0.0 prevents live-only positive bias vs OOF recalibration!
    proto_min_sim: float = 0.25

    # Layer 2c: Optional Conservative Causal Safe-Shot Input Centering
    input_align_ema: float = 0.08
    input_align_max_shift: float = 0.75
    input_align_min_safe_shots: int = 6

    # Layer 3: Asymmetric Log-Capacity 3-Horizon Bounded Residual
    # (N<=55: 35t/d4/l10/[-5.0,+1.8] -> N>=950: 135t/d5/l15/[-5.0,+4.0])
    use_log_capacity_scaling: bool = True  # r5_sota smooth log-capacity scaling with N revealed shots
    rsi_cap_n0: int = 55  # Shot count below which capacity stays strictly at Shot-1..55 conservative base
    rsi_cap_ns: float = 130.0  # Log-scaling characteristic shot scale
    rsi_cap_nmax: int = 950  # Shot count at which full SOTA capacity is reached
    res_use_monotone: bool = False  # Independent of JTextFoundation monotonicity (lets Δf suppress benign H-mode!)
    res_n_estimators: int = 35  # Base (N <= 55) trees per horizon head
    res_n_estimators_max: int = 135  # Full (N >= 950) trees per horizon head
    res_max_depth: int = 4  # Base (N <= 55) depth
    res_max_depth_max: int = 5  # Full (N >= 950) depth
    res_num_leaves: int = 10  # Base (N <= 55) leaves
    res_num_leaves_max: int = 15  # Full (N >= 950) leaves
    res_learning_rate: float = 0.058
    res_min_child_samples: int = 28
    res_reg_alpha: float = 1.0
    res_reg_lambda: float = 11.0  # Base (N <= 55) L2 regularization
    res_reg_lambda_min: float = 5.0  # Full (N >= 950) L2 floor
    res_colsample_bytree: float = 0.76
    res_subsample: float = 0.80
    max_residual_logit: float = 1.80  # Base (N <= 55) positive upper residual clamp
    max_residual_logit_max: float = 4.00  # Full (N >= 950) positive upper residual clamp
    max_residual_neg_logit: float = 5.00  # Asymmetric negative suppression clamp (cancels H-mode/low-Ip FPs!)
    res_mix_half_shots: float = 6.0  # Exact alpha_oof == alpha_full = min_cls / (min_cls + 6.0)
    res_head_fls_weight: float = 0.45
    res_head_imm_weight: float = 0.30
    res_head_pre_weight: float = 0.25
    res_imm_horizon_ms: float = 90.0
    res_imm_tau_ms: float = 60.0
    res_pre_horizon_ms: float = 420.0
    # r6_sota: 24-dim Strictly Causal TempCtx + Pathway-Factored Monotone Residual EBM
    use_temp_ctx: bool = True  # Append 24-dim causal J-TEXT trajectory context to global residual
    use_pathway_residual: bool = True  # Blend 5 isolated monotone LightGBM pathway heads (P1..P5)
    res_pathway_weight: float = 0.45  # Blend weight on Pathway-Factored EBM (global gets 1 - w = 0.55)
    res_pathway_monotone: bool = True  # Strict physical monotonicity on isolated P1..P5 residual heads
    res_pathway_n_estimators_scale: float = 0.55  # Shallow per-pathway tree budget (~20..75 trees)
    res_pathway_max_depth: int = 3
    res_pathway_num_leaves: int = 7
    res_pathway_cyclic_rounds: int = 3  # Cyclic additive EBM passes across P1..P5
    res_source_replay_frac: float = 0.22  # Early J-TEXT anchor mass (decays smoothly to res_source_replay_min)
    res_source_replay_min: float = 0.03  # Late-campaign J-TEXT anchor floor
    res_source_replay_decay_shots: float = 180.0

    # Fold-Pure RSI Hard-Negative Self-Mining + Device-Agnostic Campaign Recency
    rsi_hn_weight: float = 2.1  # Calm upweight on mined false-alarm safe excursions (> safe q75)
    rsi_hn_q_floor: float = 0.75  # Quantile gate focusing self-mining on genuine near-FP/FP excursions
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
    max_pos_per_shot: int = 18
    max_neg_uniform_per_shot: int = 16
    hard_neg_top_k: int = 10
    hard_neg_min_gap: int = 6
    hard_neg_weight: float = 1.9
    fp_crossing_weight: float = 2.8
    cand_neg_bank_size: int = 40
    source_replay_max_shots: int = 120
    source_replay_init_weight: float = 0.35
    source_replay_min_weight: float = 0.05
    source_replay_decay_shots: float = 120.0
    refit_every_early: int = 12
    refit_every_late: int = 28
    refit_late_after_shots: int = 256
    min_support_per_class: int = 6
    n_oof_folds: int = 3
    rsi_gate_tol: float = 0.020  # Noise-tolerant OOF utility tolerance (0.60*AUC + 0.40*pAUC10)
    rsi_damp_alpha: float = 0.35  # Damped blend factor if slightly below gate

    n_jobs: int = 4
    seed: int = 137

    def serialize(self) -> Dict[str, Any]:
        return asdict(self)

    def to_fast_slow_compat_cfg(self) -> FastSlowConfig:
        """Build lightweight FastSlowConfig carrying shared CLS/RLS/witness parameters."""
        return FastSlowConfig(
            arch_name="phys_ebm",
            use_fast_intra=self.use_fast_intra,
            use_slow_inter=self.use_slow_inter,
            use_scoral=False,
            use_zhong_weights=False,
            use_east_fls=self.use_east_fls,
            use_global_interaction=self.use_global_interaction,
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
            fast_ood_init_weight=self.fast_ood_init_weight,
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
            rls_lambda=self.rls_lambda,
            rls_prior_anchor=self.rls_prior_anchor,
            rls_max_step=self.rls_max_step,
            rls_min_pathway_w=self.rls_min_pathway_w,
            rls_max_pathway_w=self.rls_max_pathway_w,
            rls_max_pair_w=self.rls_max_pair_w,
            rls_max_ood_w=self.rls_max_ood_w,
            ebm_imm_horizon_ms=self.jtext_imm_horizon_ms,
            ebm_imm_tau_ms=self.jtext_imm_tau_ms,
            ebm_pre_horizon_ms=self.jtext_pre_horizon_ms,
            n_jobs=self.n_jobs,
            seed=self.seed,
        )


def rsi_capacity_schedule(n_target_shots: int, cfg: TransferConfig) -> Dict[str, Any]:
    """Smooth log-capacity RSI scaling schedule `s(N)` driven strictly by revealed target shot count.

    - For `N <= rsi_cap_n0` (default 55): `s = 0.0` -> exact conservative Shot-1..55 behavior.
    - For `N >= rsi_cap_nmax` (default 950): `s = 1.0` -> full multi-campaign SOTA capacity
      while `JTextFoundation` splits stay 100% frozen and `init_score = f_JTEXT_cal(x)` stays at 1.0x!
    """
    n_eff = max(0, int(n_target_shots))
    max_neg = max(0.5, float(cfg.max_residual_neg_logit))
    if not cfg.use_log_capacity_scaling:
        return {
            "s": 0.0,
            "n_res_trees": int(cfg.res_n_estimators),
            "max_depth": int(cfg.res_max_depth),
            "num_leaves": int(cfg.res_num_leaves),
            "max_res_logit": float(cfg.max_residual_logit),
            "max_res_neg_logit": max_neg,
            "res_reg_lambda": float(cfg.res_reg_lambda),
            "leaf_lambda": float(cfg.leaf_lambda),
            "res_source_replay_frac": float(cfg.res_source_replay_frac),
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

    n_trees = int(round(float(cfg.res_n_estimators) + s * float(cfg.res_n_estimators_max - cfg.res_n_estimators)))
    max_d = int(round(float(cfg.res_max_depth) + s * float(cfg.res_max_depth_max - cfg.res_max_depth)))
    num_l = int(round(float(cfg.res_num_leaves) + s * float(cfg.res_num_leaves_max - cfg.res_num_leaves)))
    max_res = float(cfg.max_residual_logit) + s * float(cfg.max_residual_logit_max - cfg.max_residual_logit)
    reg_lam = float(cfg.res_reg_lambda) + s * float(cfg.res_reg_lambda_min - cfg.res_reg_lambda)
    leaf_lam = float(cfg.leaf_lambda) + s * float(cfg.leaf_lambda_min - cfg.leaf_lambda)

    src_lo = float(np.clip(cfg.res_source_replay_min, 0.0, 0.50))
    src_hi = max(src_lo, float(np.clip(cfg.res_source_replay_frac, 0.0, 0.50)))
    src_decay = max(1.0, float(cfg.res_source_replay_decay_shots))
    src_frac = float(src_lo + (src_hi - src_lo) * math.exp(-float(n_eff) / src_decay))

    return {
        "s": float(s),
        "n_res_trees": max(5, n_trees),
        "max_depth": max(2, max_d),
        "num_leaves": max(4, num_l),
        "max_res_logit": max(0.5, float(max_res)),
        "max_res_neg_logit": max(max_neg, float(max_res)),
        "res_reg_lambda": max(1.0, float(reg_lam)),
        "leaf_lambda": max(0.5, float(leaf_lam)),
        "res_source_replay_frac": src_frac,
    }


@dataclass
class TransferRiskOutput(PathwayRiskOutput):
    """Exact glass-box output extending `PathwayRiskOutput` with true transfer attribution.

    Exact additivity invariant (verified to < 1e-9):
      total_logit == jtext_core_logit + inter_leaf_delta + inter_residual_delta
                   + proto_delta + intra_fast_delta
    """

    jtext_core_logit: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    inter_leaf_delta: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    inter_residual_delta: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    proto_delta: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    intra_fast_delta: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    jtext_contribution_share: float = 1.0
    component_shares: Dict[str, float] = field(default_factory=dict)
    residual_pathway_contrib: Optional[np.ndarray] = None  # (G, 5) TreeSHAP of inter_residual_delta
    residual_bias_contrib: float = 0.0
    contrast_delta: Optional[np.ndarray] = None  # (G,) intra-shot quiet centering + contrast lift
    global_fast_delta: Optional[np.ndarray] = None  # (G,) w_global * (g_mod - g_cal) fast global FiLM delta

    @property
    def inter_proto_delta(self) -> np.ndarray:
        return self.proto_delta


# ---------------------------------------------------------------------------
# LightGBM Helpers (Monotone Constraints, Leaf Extraction, Tree Structure Hash)
# ---------------------------------------------------------------------------


def _fit_monotone_lgb(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    monotone_constraints: Optional[Sequence[int]],
    boosting_type: str,
    n_estimators: int,
    max_depth: int,
    num_leaves: int,
    learning_rate: float,
    min_child_samples: int,
    reg_lambda: float,
    reg_alpha: float,
    colsample_bytree: float,
    subsample: float,
    seed: int,
    n_jobs: int,
) -> Any:
    """Fit a LightGBM binary classifier with optional strict physical monotonicity."""
    y_bin = (np.asarray(y) >= 0.5).astype(np.int32)
    if len(np.unique(y_bin)) < 2:
        return None
    Xf = np.where(np.isfinite(X), np.asarray(X, dtype=np.float32), 0.0)
    wf = np.clip(np.asarray(w, dtype=np.float64), 1e-6, 1e6)

    if not HAS_LGBM:  # pragma: no cover
        raise RuntimeError("LightGBM is required for TrueTransferFastSlowModel")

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
    if monotone_constraints is not None and any(int(c) != 0 for c in monotone_constraints):
        params["monotone_constraints"] = [int(c) for c in monotone_constraints]
    if boosting_type == "dart":
        params["drop_rate"] = 0.10
        params["max_drop"] = 20
        params["xgboost_dart_mode"] = True

    clf = lgb.LGBMClassifier(**params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with threadpool_limits(limits=max(1, int(n_jobs))):
            clf.fit(Xf, y_bin, sample_weight=wf)
    return clf


def _predict_leaves_and_max(model: Any, X: np.ndarray) -> np.ndarray:
    """Return (G, T) int32 frozen leaf indices for a fitted LightGBM classifier."""
    n = len(X)
    if model is None or n == 0:
        return np.empty((n, 0), dtype=np.int32)
    Xf = np.where(np.isfinite(X), np.asarray(X, dtype=np.float32), 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        leaves = np.asarray(model.predict(Xf, pred_leaf=True), dtype=np.int32)
    if leaves.ndim == 1:
        leaves = leaves[:, None]
    return leaves


def _extract_tree_metadata(
    model: Any,
    pathway_cols: Optional[Sequence[Tuple[int, ...]]] = None,
) -> Tuple[int, int, Optional[np.ndarray], str]:
    """Extract (n_trees, max_leaves, per_tree_pathway_weights (T, 5), structure_sha256)."""
    if model is None or not HAS_LGBM:
        return 0, 0, None, "empty"
    booster = model.booster_ if hasattr(model, "booster_") else model
    dump = booster.dump_model()
    tree_info = dump.get("tree_info", [])
    n_trees = len(tree_info)
    max_leaves = max((int(t.get("num_leaves", 1)) for t in tree_info), default=1)

    # Canonical SHA-256 of full frozen tree structure (splits, thresholds, original leaves)
    raw = json.dumps(tree_info, sort_keys=True, separators=(",", ":"))
    fp = hashlib.sha256(raw.encode("utf-8")).hexdigest()

    # Optional per-tree pathway split-gain weights (T, 5) summing to 1 per tree
    tree_pw: Optional[np.ndarray] = None
    if pathway_cols is not None and n_trees > 0:
        feat_to_p: Dict[int, int] = {}
        for p, cols in enumerate(pathway_cols):
            for c in cols:
                feat_to_p[int(c)] = p
        tree_pw = np.zeros((n_trees, N_PATHWAYS), dtype=np.float64)
        for ti, tdict in enumerate(tree_info):
            gains = np.zeros(N_PATHWAYS, dtype=np.float64)
            stack = [tdict.get("tree_structure", {})]
            while stack:
                node = stack.pop()
                if "split_feature" in node:
                    fidx = int(node["split_feature"])
                    g = max(float(node.get("split_gain", 1.0)), 1e-6)
                    p = feat_to_p.get(fidx)
                    if p is not None:
                        gains[p] += g
                    if "left_child" in node:
                        stack.append(node["left_child"])
                    if "right_child" in node:
                        stack.append(node["right_child"])
            tot = float(np.sum(gains))
            if tot > 1e-12:
                tree_pw[ti] = gains / tot
            else:
                tree_pw[ti] = 1.0 / N_PATHWAYS
    return n_trees, max_leaves, tree_pw, fp


# ---------------------------------------------------------------------------
# Layer 1: Frozen J-TEXT Physics-Monotone Foundation (`JTextFoundation`)
# ---------------------------------------------------------------------------


class JTextFoundation:
    """Frozen source-tokamak foundation: 5 monotone pathway encoders + 3 multi-horizon heads.

    Trained strictly on source tokamak (J-TEXT `TRAIN1353`) ONLY. Once fitted, ALL tree splits
    and original leaf values remain 100% frozen forever on any target tokamak.
    """

    def __init__(
        self,
        pathway_idx: Dict[str, Tuple[int, ...]],
        monotone_constraints: Tuple[int, ...],
        cfg: TransferConfig,
    ) -> None:
        self.pathway_idx = pathway_idx
        self.pathway_cols: Tuple[Tuple[int, ...], ...] = tuple(pathway_idx[p] for p in PATHWAY_NAMES)
        self.n_features = sum(len(c) for c in self.pathway_cols)
        self.monotone_constraints = tuple(int(c) for c in monotone_constraints)
        self.cfg = cfg

        self.pathway_models: List[Any] = [None] * N_PATHWAYS
        self.head_fls: Any = None
        self.head_imm: Any = None
        self.head_pre: Any = None

        self.mean_: np.ndarray = np.zeros(self.n_features, dtype=np.float32)
        self.scale_: np.ndarray = np.ones(self.n_features, dtype=np.float32)
        self.source_rce: Optional[NormalStatePCARCE] = None

        # Frozen metadata extracted once at fit_source
        self.pathway_tree_shapes: List[Tuple[int, int]] = [(0, 0)] * N_PATHWAYS
        self.head_tree_shapes: Dict[str, Tuple[int, int]] = {}
        self.head_tree_pathway_weights: Dict[str, np.ndarray] = {}
        self._tree_fingerprint: str = "unfitted"

        # Quiet normal reference stats on source device (for centered FiLM on p_cal & unified z_base)
        self.source_pathway_ref_mean_: np.ndarray = np.zeros(N_PATHWAYS, dtype=np.float64)
        self.source_pathway_ref_std_: np.ndarray = np.ones(N_PATHWAYS, dtype=np.float64) * 0.65
        self.source_global_ref_mean_: float = -1.0
        self.source_global_ref_std_: float = 0.65
        self.source_total_ref_mean_: float = -1.2
        self.source_total_ref_std_: float = 0.65

    @property
    def ttt_state_dim(self) -> int:
        return N_PATHWAYS * 2 + 1  # 11-dim: [p_cal(5), z_base(1), pathway_rms(5)]

    def active_global_heads(self) -> List[Tuple[str, Any, float]]:
        raw = [
            ("fls", self.head_fls, float(self.cfg.jtext_head_fls_weight)),
            ("imm", self.head_imm, float(self.cfg.jtext_head_imm_weight)),
            ("pre", self.head_pre, float(self.cfg.jtext_head_pre_weight)),
        ]
        active = [(name, m, wt) for name, m, wt in raw if m is not None and wt > 0.0]
        if not active:
            return []
        tot = sum(wt for _, _, wt in active)
        return [(name, m, wt / tot) for name, m, wt in active]

    @property
    def param_count(self) -> int:
        cnt = 0
        for n_t, max_l in self.pathway_tree_shapes:
            cnt += n_t * max_l
        for name, _, _ in self.active_global_heads():
            n_t, max_l = self.head_tree_shapes.get(name, (0, 0))
            cnt += n_t * max_l
        return int(cnt)

    def tree_structure_fingerprint(self) -> str:
        """Compute live cryptographic SHA-256 over ALL frozen J-TEXT trees."""
        parts: List[str] = []
        for p, m in enumerate(self.pathway_models):
            _, _, _, fp = _extract_tree_metadata(m, None)
            parts.append(f"P{p+1}:{fp}")
        for hname, m in (("fls", self.head_fls), ("imm", self.head_imm), ("pre", self.head_pre)):
            _, _, _, fp = _extract_tree_metadata(m, None)
            parts.append(f"G_{hname}:{fp}")
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]

    def _refresh_tree_metadata(self) -> None:
        self.pathway_tree_shapes = []
        for m in self.pathway_models:
            nt, ml, _, _ = _extract_tree_metadata(m, None)
            self.pathway_tree_shapes.append((nt, ml))
        self.head_tree_shapes = {}
        self.head_tree_pathway_weights = {}
        for hname, m in (("fls", self.head_fls), ("imm", self.head_imm), ("pre", self.head_pre)):
            nt, ml, pw, _ = _extract_tree_metadata(m, self.pathway_cols)
            self.head_tree_shapes[hname] = (nt, ml)
            if pw is not None:
                self.head_tree_pathway_weights[hname] = pw
        self._tree_fingerprint = self.tree_structure_fingerprint()

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        *,
        lead_ms: Optional[np.ndarray] = None,
        fls_ms: Optional[np.ndarray] = None,
        seed_offset: int = 0,
    ) -> "JTextFoundation":
        Xf = np.where(np.isfinite(X), np.asarray(X, dtype=np.float32), 0.0)
        yf = np.asarray(y, dtype=np.float32)
        wf = np.asarray(w, dtype=np.float64)
        if len(Xf) > 0:
            self.mean_ = np.mean(Xf, axis=0).astype(np.float32)
            self.scale_ = np.maximum(np.std(Xf, axis=0), 0.15).astype(np.float32)

        cfg = self.cfg
        mono_all = self.monotone_constraints if cfg.use_monotone_constraints else tuple([0] * self.n_features)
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

        # 5 Isolated Monotone Pathway Encoders (P1..P5)
        self.pathway_models = []
        for p, cols in enumerate(self.pathway_cols):
            mono_p = [mono_all[c] for c in cols]
            m_p = _fit_monotone_lgb(
                X_fls[:, list(cols)],
                y_fls,
                w_fls,
                monotone_constraints=mono_p,
                boosting_type=cfg.jtext_boosting,
                n_estimators=cfg.jtext_n_estimators_p,
                max_depth=cfg.jtext_max_depth,
                num_leaves=cfg.jtext_num_leaves,
                learning_rate=cfg.jtext_learning_rate,
                min_child_samples=cfg.jtext_min_child_samples,
                reg_lambda=cfg.jtext_reg_lambda,
                reg_alpha=cfg.jtext_reg_alpha,
                colsample_bytree=min(0.88, max(cfg.jtext_colsample_bytree, 0.78)),
                subsample=cfg.jtext_subsample,
                seed=int(cfg.seed) + 17 * p + int(seed_offset),
                n_jobs=cfg.n_jobs,
            )
            self.pathway_models.append(m_p)

        # 3 Multi-Horizon Monotone Global Interaction Heads (FLS, Immediate, Precursor)
        if not cfg.use_global_interaction:
            self.head_fls = None
            self.head_imm = None
            self.head_pre = None
            self._refresh_tree_metadata()
            return self

        self.head_fls = _fit_monotone_lgb(
            X_fls,
            y_fls,
            w_fls,
            monotone_constraints=mono_all,
            boosting_type=cfg.jtext_boosting,
            n_estimators=cfg.jtext_n_estimators_g,
            max_depth=cfg.jtext_global_max_depth,
            num_leaves=cfg.jtext_global_num_leaves,
            learning_rate=cfg.jtext_learning_rate,
            min_child_samples=cfg.jtext_min_child_samples,
            reg_lambda=cfg.jtext_reg_lambda * 1.1,
            reg_alpha=cfg.jtext_reg_alpha,
            colsample_bytree=cfg.jtext_colsample_bytree,
            subsample=cfg.jtext_subsample,
            seed=int(cfg.seed) + 99 + int(seed_offset),
            n_jobs=cfg.n_jobs,
        )

        if has_horizons:
            lm = np.asarray(lead_ms, dtype=np.float64)
            eff_imm_h = max(float(cfg.deadline_ms) + 50.0, float(cfg.jtext_imm_horizon_ms))
            imm_pos = pos_mask & (lm >= 0.0) & (lm <= eff_imm_h)
            if int(np.sum(imm_pos)) < 8:
                imm_pos = pos_mask & (lm >= 0.0) & (lm <= max(eff_imm_h + 45.0, 125.0))
            if int(np.sum(imm_pos)) >= 6 and int(np.sum(neg_mask)) >= 6:
                imm_keep = neg_mask | imm_pos
                w_imm_raw = wf[imm_keep].copy()
                imm_is_pos = yf[imm_keep] >= 0.5
                tau_imm = max(10.0, float(cfg.jtext_imm_tau_ms))
                lead_sub = np.maximum(lm[imm_keep][imm_is_pos] - float(cfg.deadline_ms), 0.0)
                w_imm_raw[imm_is_pos] *= np.exp(-lead_sub / tau_imm)
                w_imm = _balance_binary_weights(yf[imm_keep], w_imm_raw)
                self.head_imm = _fit_monotone_lgb(
                    Xf[imm_keep],
                    yf[imm_keep],
                    w_imm,
                    monotone_constraints=mono_all,
                    boosting_type=cfg.jtext_boosting,
                    n_estimators=cfg.jtext_n_estimators_g,
                    max_depth=cfg.jtext_global_max_depth,
                    num_leaves=cfg.jtext_global_num_leaves,
                    learning_rate=cfg.jtext_learning_rate,
                    min_child_samples=cfg.jtext_min_child_samples,
                    reg_lambda=cfg.jtext_reg_lambda,
                    reg_alpha=cfg.jtext_reg_alpha,
                    colsample_bytree=cfg.jtext_colsample_bytree,
                    subsample=cfg.jtext_subsample,
                    seed=int(cfg.seed) + 199 + int(seed_offset),
                    n_jobs=cfg.n_jobs,
                )
            else:
                self.head_imm = None

            pre_pos = pos_mask & (lm >= 0.0) & (lm <= float(cfg.jtext_pre_horizon_ms))
            if int(np.sum(pre_pos)) < 8:
                pre_pos = pos_mask
            if int(np.sum(pre_pos)) >= 6 and int(np.sum(neg_mask)) >= 6:
                pre_keep = neg_mask | pre_pos
                w_pre = _balance_binary_weights(yf[pre_keep], wf[pre_keep])
                self.head_pre = _fit_monotone_lgb(
                    Xf[pre_keep],
                    yf[pre_keep],
                    w_pre,
                    monotone_constraints=mono_all,
                    boosting_type=cfg.jtext_boosting,
                    n_estimators=cfg.jtext_n_estimators_g,
                    max_depth=cfg.jtext_global_max_depth,
                    num_leaves=cfg.jtext_global_num_leaves,
                    learning_rate=cfg.jtext_learning_rate,
                    min_child_samples=cfg.jtext_min_child_samples,
                    reg_lambda=max(5.0, float(cfg.jtext_reg_lambda)),
                    reg_alpha=cfg.jtext_reg_alpha,
                    colsample_bytree=cfg.jtext_colsample_bytree,
                    subsample=cfg.jtext_subsample,
                    seed=int(cfg.seed) + 299 + int(seed_offset),
                    n_jobs=cfg.n_jobs,
                )
            else:
                self.head_pre = None
        else:
            self.head_imm = None
            self.head_pre = None

        self._refresh_tree_metadata()
        return self

    def predict_logits_and_leaves(
        self,
        X: np.ndarray,
        *,
        need_leaves: bool = True,
    ) -> Dict[str, Any]:
        """Return frozen J-TEXT pathway logits, head logits, normalized state RMS, and leaf indices."""
        n = len(X)
        if n == 0:
            return {
                "p_jtext": np.empty((0, N_PATHWAYS), dtype=np.float64),
                "g_jtext": np.empty(0, dtype=np.float64),
                "g_heads": {},
                "leaves_p": [np.empty((0, 0), dtype=np.int32) for _ in range(N_PATHWAYS)],
                "leaves_g": {},
                "Z": np.empty((0, self.n_features), dtype=np.float32),
            }
        Xf = np.where(np.isfinite(X), np.asarray(X, dtype=np.float32), 0.0)
        p_jtext = np.empty((n, N_PATHWAYS), dtype=np.float64)
        leaves_p: List[np.ndarray] = []
        for p, cols in enumerate(self.pathway_cols):
            Xp = Xf[:, list(cols)]
            m_p = self.pathway_models[p]
            p_jtext[:, p] = _predict_tree_logits(m_p, Xp)
            if need_leaves:
                leaves_p.append(_predict_leaves_and_max(m_p, Xp))

        g_heads: Dict[str, np.ndarray] = {}
        leaves_g: Dict[str, np.ndarray] = {}
        g_jtext = np.zeros(n, dtype=np.float64)
        if self.cfg.use_global_interaction:
            for hname, m_h, wt in self.active_global_heads():
                gh = _predict_tree_logits(m_h, Xf)
                g_heads[hname] = gh
                g_jtext += wt * gh
                if need_leaves:
                    leaves_g[hname] = _predict_leaves_and_max(m_h, Xf)

        Z = (Xf - self.mean_) / np.maximum(self.scale_, 0.15)
        return {
            "p_jtext": p_jtext,
            "g_jtext": g_jtext,
            "g_heads": g_heads,
            "leaves_p": leaves_p,
            "leaves_g": leaves_g,
            "Z": Z,
        }

    def build_state_embeddings(
        self,
        Z: np.ndarray,
        pathway_logits: np.ndarray,
        base_logit: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compact 11-dim physical state u(t) = [p_cal(5), z_base(1), pathway_rms(5)] for Delayed-Arrival RLS."""
        base10 = _pathway_norm_embeddings(Z, pathway_logits, self.pathway_cols)  # [p_cal(5), rms(5)]
        n = len(base10)
        out = np.empty((n, self.ttt_state_dim), dtype=np.float64)
        out[:, :N_PATHWAYS] = base10[:, :N_PATHWAYS]
        if base_logit is not None and len(base_logit) == n:
            out[:, N_PATHWAYS] = np.clip(np.where(np.isfinite(base_logit), base_logit, 0.0), -12.0, 12.0)
        else:
            out[:, N_PATHWAYS] = 0.0
        out[:, N_PATHWAYS + 1 :] = base10[:, N_PATHWAYS:]
        return out

    def predict_global_pathway_shap(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Exact TreeSHAP of frozen J-TEXT multi-horizon global heads summed into P1..P5."""
        n = len(X)
        heads = self.active_global_heads()
        if not self.cfg.use_global_interaction or not heads or n == 0:
            return np.zeros((n, N_PATHWAYS), dtype=np.float64), np.zeros(n, dtype=np.float64)
        p_tot = np.zeros((n, N_PATHWAYS), dtype=np.float64)
        b_tot = np.zeros(n, dtype=np.float64)
        for _, m_h, wt in heads:
            p_h, b_h = _predict_tree_pathway_shap(m_h, X, self.pathway_cols)
            p_tot += wt * p_h
            b_tot += wt * b_h
        return p_tot, b_tot

    def state_dict(self) -> Dict[str, Any]:
        return {
            "pathway_idx": self.pathway_idx,
            "monotone_constraints": self.monotone_constraints,
            "pathway_models": copy.deepcopy(self.pathway_models),
            "head_fls": copy.deepcopy(self.head_fls),
            "head_imm": copy.deepcopy(self.head_imm),
            "head_pre": copy.deepcopy(self.head_pre),
            "mean": self.mean_.copy(),
            "scale": self.scale_.copy(),
            "source_rce": copy.deepcopy(self.source_rce),
            "source_pathway_ref_mean": self.source_pathway_ref_mean_.copy(),
            "source_pathway_ref_std": self.source_pathway_ref_std_.copy(),
            "source_global_ref_mean": float(self.source_global_ref_mean_),
            "source_global_ref_std": float(self.source_global_ref_std_),
            "source_total_ref_mean": float(self.source_total_ref_mean_),
            "source_total_ref_std": float(self.source_total_ref_std_),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.pathway_models = copy.deepcopy(state["pathway_models"])
        self.head_fls = copy.deepcopy(state.get("head_fls"))
        self.head_imm = copy.deepcopy(state.get("head_imm"))
        self.head_pre = copy.deepcopy(state.get("head_pre"))
        self.mean_ = np.asarray(state["mean"], dtype=np.float32)
        self.scale_ = np.asarray(state["scale"], dtype=np.float32)
        self.source_rce = copy.deepcopy(state.get("source_rce"))
        self.source_pathway_ref_mean_ = np.asarray(
            state.get("source_pathway_ref_mean", np.zeros(N_PATHWAYS)), dtype=np.float64
        )
        self.source_pathway_ref_std_ = np.asarray(
            state.get("source_pathway_ref_std", np.ones(N_PATHWAYS) * 0.65), dtype=np.float64
        )
        self.source_global_ref_mean_ = float(state.get("source_global_ref_mean", -1.0))
        self.source_global_ref_std_ = float(max(0.25, state.get("source_global_ref_std", 0.65)))
        self.source_total_ref_mean_ = float(state.get("source_total_ref_mean", -1.2))
        self.source_total_ref_std_ = float(
            max(0.25, state.get("source_total_ref_std", self.source_global_ref_std_))
        )
        self._refresh_tree_metadata()


# ---------------------------------------------------------------------------
# Layer 2 (Centerpiece #1): Strictly Causal Delayed-Arrival Intra-Shot Adapter
# ---------------------------------------------------------------------------


@dataclass
class _BandWarmPrior:
    """Slow pre-shot locked RSI warm prior for one dimensionless Ip-band."""

    W_prior: np.ndarray  # (D_u, D_u)
    b_prior: np.ndarray  # (D_u,)
    sigma_risk: np.ndarray  # (5,)
    sigma_z_innov: float
    sigma_phys: np.ndarray  # (D_u,)
    err_base: float
    mu_ref_p: np.ndarray  # (5,)
    sigma_ref_p: np.ndarray  # (5,)
    mu_ref_z: float
    sigma_ref_z: float
    mu_ref_f: float
    n_safe: int = 0


class RSIIntraPrior:
    """Inter-shot RSI accumulator of per-Ip-band safe-shot intra-shot warm priors."""

    def __init__(self, state_dim: int, cfg: TransferConfig) -> None:
        self.state_dim = int(state_dim)
        self.cfg = cfg
        self._source_mu_p = np.zeros(N_PATHWAYS, dtype=np.float64)
        self._source_sigma_p = np.ones(N_PATHWAYS, dtype=np.float64) * 0.65
        self._source_mu_f = -1.2
        self._source_sigma_f = 0.65
        self._base_mu_z = -1.2
        self._base_sigma_z = 0.65
        self._bands: Dict[str, _BandWarmPrior] = {}
        self._global: _BandWarmPrior = self._make_neutral_prior()

    def _make_neutral_prior(self) -> _BandWarmPrior:
        return _BandWarmPrior(
            W_prior=np.eye(self.state_dim, dtype=np.float64),
            b_prior=np.zeros(self.state_dim, dtype=np.float64),
            sigma_risk=np.maximum(self._source_sigma_p.copy(), self.cfg.surprise_sigma_floor),
            sigma_z_innov=float(max(self._base_sigma_z, self.cfg.surprise_sigma_floor)),
            sigma_phys=np.full(self.state_dim, 0.55, dtype=np.float64),
            err_base=0.65,
            mu_ref_p=self._source_mu_p.copy(),
            sigma_ref_p=np.maximum(self._source_sigma_p.copy(), 0.30),
            mu_ref_z=float(self._base_mu_z),
            sigma_ref_z=float(max(self._base_sigma_z, 0.30)),
            mu_ref_f=float(self._base_mu_z),
            n_safe=0,
        )

    def set_source_reference(
        self,
        mu_p: np.ndarray,
        sigma_p: np.ndarray,
        mu_f: float,
        *,
        sigma_f: Optional[float] = None,
        mu_g: Optional[float] = None,
        sigma_g: Optional[float] = None,
    ) -> None:
        self._source_mu_p = np.asarray(mu_p, dtype=np.float64).copy()
        self._source_sigma_p = np.maximum(np.asarray(sigma_p, dtype=np.float64), 0.25).copy()
        self._source_mu_f = float(mu_f)
        if sigma_f is not None:
            self._source_sigma_f = float(max(0.25, sigma_f))
        elif sigma_g is not None:
            self._source_sigma_f = float(max(0.25, sigma_g))
        self._base_mu_z = float(self._source_mu_f)
        self._base_sigma_z = float(self._source_sigma_f)
        self._global = self._make_neutral_prior()
        self._bands.clear()

    def set_oof_z_reference(self, mu_z_oof: float, sigma_z_oof: float, n_safe_oof: int) -> None:
        """Update unified `z_base` quiet safe reference strictly from OOF safe shots on accepted RSI refits."""
        if n_safe_oof <= 0 or not (math.isfinite(mu_z_oof) and math.isfinite(sigma_z_oof)):
            return
        k_s = max(1.0, float(self.cfg.rsi_prior_shrink_k))
        a = float(n_safe_oof / (n_safe_oof + k_s))
        new_mu = float((1.0 - a) * self._source_mu_f + a * float(mu_z_oof))
        new_sig = float(max(0.30, (1.0 - a) * self._source_sigma_f + a * max(0.30, float(sigma_z_oof))))
        self._base_mu_z = new_mu
        self._base_sigma_z = new_sig
        # Re-anchor existing band priors smoothly to the new OOF z_base scale so stale pre-refit offsets vanish
        for target in [self._global, *self._bands.values()]:
            target.mu_ref_z = 0.50 * target.mu_ref_z + 0.50 * new_mu
            target.sigma_ref_z = max(0.30, 0.50 * target.sigma_ref_z + 0.50 * new_sig)
            target.mu_ref_f = target.mu_ref_z

    def get_prior(self, ip_band: str = "unknown") -> _BandWarmPrior:
        """Return pre-shot locked shrunk warm prior for `ip_band` (100% read-only during shot!)."""
        neutral = self._make_neutral_prior()
        if not (self.cfg.use_slow_inter and self.cfg.use_rsi_warm_prior):
            return neutral

        k_s = max(1.0, float(self.cfg.rsi_prior_shrink_k))
        g = self._global
        ag = float(g.n_safe / (g.n_safe + k_s)) if g.n_safe > 0 else 0.0
        b = self._bands.get(str(ip_band))
        if b is not None and b.n_safe > 0:
            ab = float(b.n_safe / (b.n_safe + k_s))
            w_b = ab
            w_g = (1.0 - ab) * ag
            w_0 = 1.0 - w_b - w_g
            return _BandWarmPrior(
                W_prior=w_0 * neutral.W_prior + w_g * g.W_prior + w_b * b.W_prior,
                b_prior=w_0 * neutral.b_prior + w_g * g.b_prior + w_b * b.b_prior,
                sigma_risk=w_0 * neutral.sigma_risk + w_g * g.sigma_risk + w_b * b.sigma_risk,
                sigma_z_innov=w_0 * neutral.sigma_z_innov + w_g * g.sigma_z_innov + w_b * b.sigma_z_innov,
                sigma_phys=w_0 * neutral.sigma_phys + w_g * g.sigma_phys + w_b * b.sigma_phys,
                err_base=w_0 * neutral.err_base + w_g * g.err_base + w_b * b.err_base,
                mu_ref_p=w_0 * neutral.mu_ref_p + w_g * g.mu_ref_p + w_b * b.mu_ref_p,
                sigma_ref_p=w_0 * neutral.sigma_ref_p + w_g * g.sigma_ref_p + w_b * b.sigma_ref_p,
                mu_ref_z=w_0 * neutral.mu_ref_z + w_g * g.mu_ref_z + w_b * b.mu_ref_z,
                sigma_ref_z=w_0 * neutral.sigma_ref_z + w_g * g.sigma_ref_z + w_b * b.sigma_ref_z,
                mu_ref_f=w_0 * neutral.mu_ref_f + w_g * g.mu_ref_f + w_b * b.mu_ref_f,
                n_safe=b.n_safe,
            )
        if ag <= 0.0:
            return neutral
        return _BandWarmPrior(
            W_prior=(1.0 - ag) * neutral.W_prior + ag * g.W_prior,
            b_prior=(1.0 - ag) * neutral.b_prior + ag * g.b_prior,
            sigma_risk=(1.0 - ag) * neutral.sigma_risk + ag * g.sigma_risk,
            sigma_z_innov=(1.0 - ag) * neutral.sigma_z_innov + ag * g.sigma_z_innov,
            sigma_phys=(1.0 - ag) * neutral.sigma_phys + ag * g.sigma_phys,
            err_base=(1.0 - ag) * neutral.err_base + ag * g.err_base,
            mu_ref_p=(1.0 - ag) * neutral.mu_ref_p + ag * g.mu_ref_p,
            sigma_ref_p=(1.0 - ag) * neutral.sigma_ref_p + ag * g.sigma_ref_p,
            mu_ref_z=(1.0 - ag) * neutral.mu_ref_z + ag * g.mu_ref_z,
            sigma_ref_z=(1.0 - ag) * neutral.sigma_ref_z + ag * g.sigma_ref_z,
            mu_ref_f=(1.0 - ag) * neutral.mu_ref_f + ag * g.mu_ref_f,
            n_safe=g.n_safe,
        )

    def update_from_safe_shot(self, ip_band: str, snapshot: Optional[Dict[str, Any]]) -> bool:
        """Strictly post-reveal update from a verified safe shot's quiet S0 snapshot."""
        if not (self.cfg.use_slow_inter and self.cfg.use_rsi_warm_prior) or not snapshot:
            return False
        if snapshot.get("hot_start_bypass", False):
            return False
        if int(snapshot.get("n_s0_updates", 0)) < int(self.cfg.rsi_prior_min_s0_steps):
            return False

        eta = float(np.clip(self.cfg.rsi_prior_ema, 0.02, 0.40))
        W_end = np.asarray(snapshot["W_end"], dtype=np.float64)
        b_end = np.asarray(snapshot["b_end"], dtype=np.float64)
        sr_end = np.asarray(snapshot["sigma_risk"], dtype=np.float64)
        sz_end = float(snapshot.get("sigma_z_innov", self._base_sigma_z))
        sp_end = np.asarray(snapshot["sigma_phys"], dtype=np.float64)
        eb_end = float(snapshot["err_base"])
        mup_end = np.asarray(snapshot["mu_shot_p"], dtype=np.float64)
        sigp_end = np.asarray(snapshot["sigma_local_p"], dtype=np.float64)
        muz_end = float(snapshot.get("mu_shot_z", self._base_mu_z))
        sigz_end = float(snapshot.get("sigma_local_z", self._base_sigma_z))
        muf_end = float(snapshot["mu_f0"])

        def _blend_into(target: _BandWarmPrior) -> None:
            a = max(eta, 1.0 / (target.n_safe + 2.0))
            target.W_prior = (1.0 - a) * target.W_prior + a * W_end
            target.b_prior = (1.0 - a) * target.b_prior + a * b_end
            target.sigma_risk = (1.0 - a) * target.sigma_risk + a * sr_end
            target.sigma_z_innov = (1.0 - a) * target.sigma_z_innov + a * sz_end
            target.sigma_phys = (1.0 - a) * target.sigma_phys + a * sp_end
            target.err_base = (1.0 - a) * target.err_base + a * eb_end
            target.mu_ref_p = (1.0 - a) * target.mu_ref_p + a * mup_end
            target.sigma_ref_p = (1.0 - a) * target.sigma_ref_p + a * sigp_end
            target.mu_ref_z = (1.0 - a) * target.mu_ref_z + a * muz_end
            target.sigma_ref_z = (1.0 - a) * target.sigma_ref_z + a * sigz_end
            target.mu_ref_f = (1.0 - a) * target.mu_ref_f + a * muf_end
            target.n_safe += 1

        _blend_into(self._global)
        bkey = str(ip_band)
        if bkey not in self._bands:
            self._bands[bkey] = self._make_neutral_prior()
        _blend_into(self._bands[bkey])
        return True


class DelayedArrivalIntraAdapter:
    """Centerpiece #1: Unified Residual-Aware Strictly Causal Delayed-Arrival Intra-Shot Adapter.

    Operates directly on unified `z_base(t) = f_JTEXT_cal(t) + f_res(t)` (plus 5-pathway
    diagnostics `p_cal(t)` and 11-dim physical state `U(t) = [p_cal(5), z_base(1), rms(5)]`):
    - Eliminates double-damping mathematically: when `f_res` has already quieted benign H-mode
      oscillations (`mu_shot_z <= mu_ref_z`, `sigma_local_z <= sigma_ref_z`), `gamma_z_fast == 1.0`
      and `beta_z_fast == 0.0` (exact zero damping of slow precursors!).
    - Reduces identically to pure J-TEXT intra-shot adaptation when `f_res == 0` (`R2`, `R4`).
    - Explicit FIFO Delayed-Arrival Queue (`H = forecast_horizon_steps`): ZERO look-ahead.
    - Ephemeral fast weights start neutral at t=0, update strictly in S0 Safe, freeze bit-identically
      in S1/S2/S3, bypass hot-starts, and cleanly reset to strictly neutral at shot end.
    """

    def __init__(self, state_dim: int, cfg: TransferConfig) -> None:
        self.state_dim = int(state_dim)
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.delta_W: np.ndarray = np.zeros((self.state_dim, self.state_dim), dtype=np.float64)
        self.delta_b: np.ndarray = np.zeros(self.state_dim, dtype=np.float64)
        self.gamma_fast: np.ndarray = np.ones(N_PATHWAYS, dtype=np.float64)
        self.beta_fast: np.ndarray = np.zeros(N_PATHWAYS, dtype=np.float64)
        self.gamma_z_fast: float = 1.0
        self.beta_z_fast: float = 0.0
        self.P_rls: np.ndarray = np.eye(self.state_dim + 1, dtype=np.float64) * float(self.cfg.ttt_rls_init_p)
        self._queue: deque[Tuple[int, np.ndarray, np.ndarray]] = deque()

    def is_neutral(self) -> bool:
        return bool(
            np.allclose(self.delta_W, 0.0, atol=1e-12)
            and np.allclose(self.delta_b, 0.0, atol=1e-12)
            and np.allclose(self.gamma_fast, 1.0, atol=1e-12)
            and np.allclose(self.beta_fast, 0.0, atol=1e-12)
            and abs(self.gamma_z_fast - 1.0) <= 1e-12
            and abs(self.beta_z_fast) <= 1e-12
            and len(self._queue) == 0
        )

    def run_shot(
        self,
        cal_pathway_logits: np.ndarray,
        z_base_logit: np.ndarray,
        state_embeddings: np.ndarray,
        slow_total_logit: np.ndarray,
        *,
        combiner_bias: float,
        combiner_weights: np.ndarray,
        w_global: float = 0.0,
        warm_prior: _BandWarmPrior,
        tau_watch: Optional[float] = None,
        state_gate: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """Run strictly causal unified delayed-arrival adaptation on `z_base` and reset at end.

        Returns:
          r_mod          : (G, 5) float64 diagnostic pathway FiLM logits
          z_mod          : (G,) float64 unified residual-aware FiLM logit on `z_base = f_JT_cal + f_res`
          r_surprise     : (G,) float64 positive risk-directed prediction surprise S_surprise(t)
          contrast_delta : (G,) float64 optional quiet centering + contrast lift (0 by default)
          trace          : full hygiene & telemetry dict
        """
        self.reset()
        started_neutral = self.is_neutral()

        r_raw = np.where(np.isfinite(cal_pathway_logits), np.asarray(cal_pathway_logits, dtype=np.float64), 0.0)
        z_raw = np.where(np.isfinite(z_base_logit), np.asarray(z_base_logit, dtype=np.float64), 0.0)
        U = np.clip(np.where(np.isfinite(state_embeddings), np.asarray(state_embeddings, dtype=np.float64), 0.0), -12.0, 12.0)
        f_slow = np.where(np.isfinite(slow_total_logit), np.asarray(slow_total_logit, dtype=np.float64), 0.0)
        n = len(r_raw)

        if n == 0 or not self.cfg.use_fast_intra:
            self.reset()
            ones_n = np.ones(n, dtype=np.float32)
            zeros_n = np.zeros(n, dtype=np.float32)
            return (
                r_raw.copy(),
                z_raw.copy(),
                np.zeros(n, dtype=np.float64),
                np.zeros(n, dtype=np.float64),
                {
                    "started_neutral": started_neutral,
                    "reset_at_end": self.is_neutral(),
                    "use_fast_intra": bool(self.cfg.use_fast_intra),
                    "forecast_horizon_steps": int(self.cfg.forecast_horizon_steps),
                    "gate_trace": np.zeros(n, dtype=np.int8),
                    "gamma_trace": np.ones((n, N_PATHWAYS), dtype=np.float32),
                    "beta_trace": np.zeros((n, N_PATHWAYS), dtype=np.float32),
                    "gamma_z_trace": ones_n,
                    "beta_z_trace": zeros_n,
                    "gamma_g_trace": ones_n,
                    "beta_g_trace": zeros_n,
                    "ttt_delta_norm": zeros_n.copy(),
                    "beta_delta_norm": zeros_n.copy(),
                    "gamma_delta_norm": zeros_n.copy(),
                    "surprise_trace": zeros_n.copy(),
                    "contrast_trace": zeros_n.copy(),
                    "hot_start_bypass": False,
                    "n_arrivals": 0,
                    "shot_final_quiet_state": None,
                },
            )

        cfg = self.cfg
        H = max(1, int(cfg.forecast_horizon_steps))
        prefix_k = max(2, int(cfg.fast_prefix_steps))
        ramp_steps = max(1, int(cfg.fast_ramp_steps))
        has_z = self.state_dim > N_PATHWAYS
        w_zs = float(np.clip(cfg.fast_g_surprise_weight, 0.0, 1.0)) if has_z else 0.0
        if not cfg.use_jtext_core:
            # In EAST-Only (R0) p_cal == 0, so route 100% of risk innovation through unified z_base!
            w_zs = 1.0 if has_z else 0.0

        w_p = np.maximum(np.asarray(combiner_weights[:N_PATHWAYS], dtype=np.float64), 0.0)
        w_p_sum = float(np.sum(w_p))
        w_p_norm = (w_p / w_p_sum) if w_p_sum > 1e-9 else np.full(N_PATHWAYS, 1.0 / N_PATHWAYS, dtype=np.float64)
        w_ood_cur = float(combiner_weights[-1])

        watch_thr = float(cfg.fast_default_watch_tau if tau_watch is None else tau_watch)
        hot_thr = float(cfg.fast_hot_start_gate) if tau_watch is None else float(watch_thr + 0.70)

        ext_gate: Optional[np.ndarray] = None
        if state_gate is not None:
            ext_gate = (np.asarray(state_gate) > 0).astype(np.int8)
            if len(ext_gate) != n:
                raise ValueError(f"state_gate length {len(ext_gate)} != shot length {n}")

        # Pre-shot locked RSI warm prior (100% read-only during shot!)
        W_prior = warm_prior.W_prior
        b_prior = warm_prior.b_prior
        mu_ref_p = warm_prior.mu_ref_p
        sigma_ref_p = np.maximum(warm_prior.sigma_ref_p, 0.30)
        mu_ref_z = float(warm_prior.mu_ref_z)
        sigma_ref_z = float(max(warm_prior.sigma_ref_z, 0.30))
        mu_ref_f = float(warm_prior.mu_ref_f)

        # Ephemeral local statistics (strictly reset at shot end!)
        sig_floor = float(cfg.surprise_sigma_floor)
        dz = float(cfg.surprise_deadzone)
        sigma_risk = np.maximum(warm_prior.sigma_risk.copy(), sig_floor)
        sigma_z_innov = float(max(warm_prior.sigma_z_innov, sig_floor))
        sigma_phys = np.maximum(warm_prior.sigma_phys.copy(), sig_floor)
        err_base = float(max(0.25, warm_prior.err_base))

        r_mod = np.empty((n, N_PATHWAYS), dtype=np.float64)
        z_mod = np.empty(n, dtype=np.float64)
        r_surprise = np.zeros(n, dtype=np.float64)
        contrast_delta = np.zeros(n, dtype=np.float64)

        gate_trace = np.zeros(n, dtype=np.int8)
        gamma_trace = np.empty((n, N_PATHWAYS), dtype=np.float32)
        beta_trace = np.empty((n, N_PATHWAYS), dtype=np.float32)
        gamma_z_trace = np.empty(n, dtype=np.float32)
        beta_z_trace = np.empty(n, dtype=np.float32)
        ttt_delta_norm = np.zeros(n, dtype=np.float32)
        beta_delta_norm = np.zeros(n, dtype=np.float32)
        gamma_delta_norm = np.zeros(n, dtype=np.float32)

        prefix_r: List[np.ndarray] = []
        prefix_z: List[float] = []
        prefix_f: List[float] = []
        prefix_er: List[np.ndarray] = []
        prefix_ez: List[float] = []
        prefix_ep: List[np.ndarray] = []
        mu_r0: Optional[np.ndarray] = None
        sigma_r0: Optional[np.ndarray] = None
        mu_shot_p: np.ndarray = mu_ref_p.copy()
        sigma_local_p: np.ndarray = sigma_ref_p.copy()
        mu_shot_z: float = mu_ref_z
        sigma_local_z: float = sigma_ref_z
        mu_f0: float = mu_ref_f
        sigma_f0: float = max(0.35, float(cfg.fast_contrast_sigma_floor))
        eff_watch_thr: float = watch_thr
        n_s0_updates: int = 0
        n_arrivals: int = 0
        hot_start_bypass: bool = False

        lam_rls = float(np.clip(cfg.ttt_rls_lambda, 0.80, 0.999))
        decay_p = float(np.clip(cfg.ttt_decay_to_prior, 0.0, 0.25))
        step_sc = float(np.clip(cfg.ttt_step_scale, 0.05, 1.5))
        eye_p = np.eye(self.state_dim + 1, dtype=np.float64)
        p_init_val = float(cfg.ttt_rls_init_p)
        max_p_trace = 2.0 * float(self.state_dim + 1)
        z_prev = np.empty(self.state_dim + 1, dtype=np.float64)
        z_prev[self.state_dim] = 1.0
        use_contrast = (abs(float(cfg.fast_baseline_pull)) > 1e-9) or (abs(float(cfg.fast_contrast_amp)) > 1e-9)
        g_min = float(cfg.fast_gamma_min)
        g_max = float(cfg.fast_gamma_max)
        b_max = float(cfg.fast_max_beta)
        b_pull = float(cfg.fast_beta_pull)
        eta_b = float(cfg.fast_eta_beta)
        eta_g = float(cfg.fast_eta_gamma)
        d_pull = max(decay_p, 0.02)

        for t in range(n):
            rt = r_raw[t]
            zt = float(z_raw[t])
            ut = U[t]
            ft = float(f_slow[t])

            # 1. Pop matured H-step-ahead forecast ONLY when real clock t >= t_q + H (ZERO look-ahead!)
            arrived: Optional[Tuple[int, np.ndarray, np.ndarray]] = None
            while self._queue and (self._queue[0][0] + H <= t):
                arrived = self._queue.popleft()

            if arrived is not None:
                n_arrivals += 1
                _, u_prev, pred_u_t = arrived
                e_phys = ut - pred_u_t
                e_risk = rt - pred_u_t[:N_PATHWAYS]
                e_z = zt - float(pred_u_t[N_PATHWAYS]) if has_z else 0.0
            else:
                u_prev = ut
                e_phys = np.zeros(self.state_dim, dtype=np.float64)
                e_risk = np.zeros(N_PATHWAYS, dtype=np.float64)
                e_z = 0.0

            # 2. Strictly causal PRE-UPDATE predictions at step t
            if t < prefix_k:
                ramp = 0.0
            else:
                ramp = float(min(1.0, (t - prefix_k + 1) / ramp_steps))

            # (a) Unified residual-aware FiLM on z_base = f_JTEXT_cal + f_res (ZERO double-damping!)
            #     gamma_z <= 1.0 (volatility damping ONLY), beta_z >= 0.0 (elevated-baseline damp ONLY!)
            gamma_eff = 1.0 + ramp * (self.gamma_fast - 1.0)
            beta_eff = ramp * self.beta_fast
            r_mod[t] = mu_ref_p + gamma_eff * (rt - mu_ref_p) - beta_eff

            gamma_z_eff = 1.0 + ramp * (self.gamma_z_fast - 1.0)
            beta_z_eff = ramp * self.beta_z_fast
            z_mod[t] = mu_ref_z + gamma_z_eff * (zt - mu_ref_z) - beta_z_eff

            # (b) Positive Risk-Directed Multi-Pathway + Unified z_base Prediction Surprise S_surprise(t)
            if arrived is not None and t >= prefix_k:
                z_risk_pos = np.maximum(
                    0.0,
                    (e_risk - dz * sigma_risk) / np.maximum(sigma_risk, sig_floor),
                )
                s_p = 0.60 * float(np.dot(w_p_norm, z_risk_pos)) + 0.40 * float(np.max(z_risk_pos))
                if has_z:
                    z_z_pos = max(0.0, (e_z - dz * sigma_z_innov) / max(sigma_z_innov, sig_floor))
                    s_risk = (1.0 - w_zs) * s_p + w_zs * z_z_pos
                else:
                    s_risk = s_p

                e_phys_pos = np.maximum(e_phys, 0.0)
                phys_ratio = float(
                    np.sqrt(np.mean((e_phys_pos / np.maximum(sigma_phys, sig_floor)) ** 2))
                )
                s_phys = float(np.clip(math.log((phys_ratio + 0.10) / (err_base + 0.10)), 0.0, 3.0))
                r_surprise[t] = float(np.clip(ramp * (0.75 * 3.0 * math.tanh(s_risk / 3.0) + 0.25 * s_phys), 0.0, 3.5))
            else:
                phys_ratio = 0.0
                r_surprise[t] = 0.0

            # (c) Optional contrast/baseline shift (0.0 by default — prevents double-subtraction!)
            if use_contrast and t >= prefix_k and (not hot_start_bypass):
                base_shift = float(
                    np.clip(max(0.0, mu_f0 - mu_ref_f), 0.0, float(cfg.fast_max_baseline_shift))
                )
                base_corr = -float(cfg.fast_baseline_pull) * ramp * base_shift
                z_rel = (ft - mu_f0) / max(sigma_f0, float(cfg.fast_contrast_sigma_floor))
                amp_lift = float(cfg.fast_contrast_amp) * ramp * math.tanh(
                    max(0.0, z_rel - float(cfg.fast_contrast_z_gate)) / 2.5
                )
                contrast_delta[t] = base_corr + amp_lift
            else:
                contrast_delta[t] = 0.0

            # 3. Queue new H-step-ahead forecast strictly from step t (uses only <= t state!)
            pred_u_next = (W_prior + self.delta_W) @ ut + (b_prior + self.delta_b)
            self._queue.append((t, ut.copy(), pred_u_next))

            # 4. Evaluate causal S0 Safe gate (using ONLY exact pre-update causal risk at step t!)
            z_film_d = float(z_mod[t]) - zt
            cur_est_logit = ft + z_film_d + w_ood_cur * float(r_surprise[t]) + float(contrast_delta[t])

            if t < prefix_k:
                if cur_est_logit >= hot_thr or ft >= hot_thr:
                    hot_start_bypass = True
                prefix_r.append(rt)
                prefix_z.append(zt)
                prefix_f.append(ft)
                if arrived is not None:
                    prefix_er.append(np.abs(e_risk))
                    prefix_ez.append(abs(e_z))
                    prefix_ep.append(np.abs(e_phys))
                gamma_trace[t] = self.gamma_fast.astype(np.float32)
                beta_trace[t] = self.beta_fast.astype(np.float32)
                gamma_z_trace[t] = np.float32(self.gamma_z_fast)
                beta_z_trace[t] = np.float32(self.beta_z_fast)
                if t == prefix_k - 1:
                    mat_r = np.stack(prefix_r, axis=0)
                    mu_r0 = np.median(mat_r, axis=0)
                    mad_r = 1.4826 * np.median(np.abs(mat_r - mu_r0[None, :]), axis=0)
                    sigma_r0 = np.maximum(mad_r, 0.35)
                    mu_shot_p = mu_r0.copy()
                    sigma_local_p = np.maximum(sigma_r0.copy(), 0.30)

                    arr_z = np.asarray(prefix_z, dtype=np.float64)
                    mu_shot_z = float(np.median(arr_z))
                    mad_z = float(1.4826 * np.median(np.abs(arr_z - mu_shot_z)))
                    sigma_local_z = max(mad_z, 0.30)

                    arr_f = np.asarray(prefix_f, dtype=np.float64)
                    mu_f0 = float(np.median(arr_f))
                    mad_f = float(1.4826 * np.median(np.abs(arr_f - mu_f0)))
                    sigma_f0 = max(mad_f, float(cfg.fast_contrast_sigma_floor))
                    prefix_rise = float(arr_f[-1] - arr_f[0]) if len(arr_f) >= 2 else 0.0
                    if prefix_rise >= 0.55 and float(arr_f[-1]) >= watch_thr:
                        hot_start_bypass = True
                    if (not hot_start_bypass) and prefix_rise < 0.25:
                        eff_watch_thr = float(
                            max(watch_thr, min(hot_thr - 0.10, mu_f0 + 1.35 * max(sigma_f0, 0.35)))
                        )
                    else:
                        eff_watch_thr = watch_thr
                    if prefix_er:
                        sr_pref = np.median(np.stack(prefix_er, axis=0), axis=0)
                        sigma_risk = np.maximum(0.65 * sigma_risk + 0.35 * sr_pref, sig_floor)
                    if prefix_ez:
                        sz_pref = float(np.median(prefix_ez))
                        sigma_z_innov = max(0.65 * sigma_z_innov + 0.35 * sz_pref, sig_floor)
                    if prefix_ep:
                        sp_pref = np.median(np.stack(prefix_ep, axis=0), axis=0)
                        sigma_phys = np.maximum(0.65 * sigma_phys + 0.35 * sp_pref, sig_floor)
                continue

            assert mu_r0 is not None and sigma_r0 is not None

            dev_norm = float(np.sqrt(np.mean(((rt - mu_r0) / sigma_r0) ** 2)))
            in_s0 = (
                (cur_est_logit < eff_watch_thr)
                and (ft < eff_watch_thr)
                and (not hot_start_bypass)
                and (dev_norm < float(cfg.fast_dev_gate))
            )
            if ext_gate is not None:
                in_s0 = in_s0 and (ext_gate[t] == 1)

            gate_trace[t] = 1 if in_s0 else 0

            # 5. Update ephemeral fast weights STRICTLY iff `in_s0` (BIT-IDENTICAL FREEZE in S1/S2/S3!)
            if in_s0:
                prev_dW = self.delta_W.copy()
                prev_beta = self.beta_fast.copy()
                prev_gamma = self.gamma_fast.copy()
                prev_bz = self.beta_z_fast
                prev_gz = self.gamma_z_fast
                n_s0_updates += 1

                # (a) Closed-form Joseph-form SPD forgetting-factor RLS update on matured H-step innovation
                if arrived is not None:
                    z_prev[: self.state_dim] = u_prev
                    e_clip = np.clip(e_phys, -4.0, 4.0)
                    Pz = self.P_rls @ z_prev
                    s_quad = max(0.0, float(np.dot(z_prev, Pz)))
                    denom = lam_rls + s_quad
                    inv_d = 1.0 / max(denom, 1e-6)
                    K_gain = Pz * inv_d
                    dTheta = np.outer(e_clip, K_gain)

                    cand_dW = (1.0 - decay_p) * self.delta_W + step_sc * dTheta[:, :-1]
                    cand_db = (1.0 - decay_p) * self.delta_b + step_sc * dTheta[:, -1]

                    frob = float(np.linalg.norm(cand_dW, ord="fro"))
                    if frob > float(cfg.ttt_max_fro_norm):
                        cand_dW *= float(cfg.ttt_max_fro_norm) / frob
                    bnorm = float(np.linalg.norm(cand_db))
                    if bnorm > float(cfg.ttt_max_bias_norm):
                        cand_db *= float(cfg.ttt_max_bias_norm) / bnorm
                    self.delta_W = cand_dW
                    self.delta_b = cand_db

                    coeff = (2.0 * denom - s_quad - 1.0) * (inv_d * inv_d)
                    P_new = (self.P_rls - coeff * np.outer(Pz, Pz)) / lam_rls
                    P_new = (1.0 - d_pull) * P_new + d_pull * (p_init_val * eye_p)
                    tr_p = float(np.trace(P_new))
                    if tr_p > max_p_trace:
                        P_new *= max_p_trace / tr_p
                    self.P_rls = P_new

                    sigma_risk = np.maximum(
                        0.93 * sigma_risk + 0.07 * np.maximum(np.abs(e_risk), sig_floor),
                        sig_floor,
                    )
                    if has_z:
                        sigma_z_innov = max(0.93 * sigma_z_innov + 0.07 * max(abs(e_z), sig_floor), sig_floor)
                    sigma_phys = np.maximum(
                        0.93 * sigma_phys + 0.07 * np.maximum(np.abs(e_phys), sig_floor),
                        sig_floor,
                    )
                    err_base = float(np.clip(0.94 * err_base + 0.06 * max(phys_ratio, 0.25), 0.25, 3.0))

                # (b) Quiet S0 diagnostic pathway FiLM + Unified residual-aware z_base FiLM
                #     ONE-SIDED beta >= 0.0, DAMPING gamma <= 1.0 -> ZERO double-damping when f_res quiets z_base!
                eta_mu = 0.06
                mu_shot_p = (1.0 - eta_mu) * mu_shot_p + eta_mu * rt
                abs_dev_p = np.abs(rt - mu_shot_p)
                sigma_local_p = 0.92 * sigma_local_p + 0.08 * np.maximum(abs_dev_p, 0.20)

                target_beta = np.clip(b_pull * np.maximum(0.0, mu_shot_p - mu_ref_p), 0.0, b_max)
                self.beta_fast = np.clip((1.0 - eta_b) * self.beta_fast + eta_b * target_beta, 0.0, b_max)

                target_gamma = np.clip((sigma_ref_p + 0.35) / (sigma_local_p + 0.35), g_min, g_max)
                self.gamma_fast = np.clip((1.0 - eta_g) * self.gamma_fast + eta_g * target_gamma, g_min, g_max)

                mu_shot_z = (1.0 - eta_mu) * mu_shot_z + eta_mu * zt
                sigma_local_z = 0.92 * sigma_local_z + 0.08 * max(abs(zt - mu_shot_z), 0.20)
                target_bz = float(np.clip(b_pull * max(0.0, mu_shot_z - mu_ref_z), 0.0, b_max))
                self.beta_z_fast = float(np.clip((1.0 - eta_b) * self.beta_z_fast + eta_b * target_bz, 0.0, b_max))
                target_gz = float(np.clip((sigma_ref_z + 0.35) / (sigma_local_z + 0.35), g_min, g_max))
                self.gamma_z_fast = float(
                    np.clip((1.0 - eta_g) * self.gamma_z_fast + eta_g * target_gz, g_min, g_max)
                )

                # (c) Quiet S0 slow-score baseline & spread
                mu_f0 = (1.0 - eta_mu) * mu_f0 + eta_mu * ft
                sigma_f0 = max(
                    0.92 * sigma_f0 + 0.08 * max(abs(ft - mu_f0), float(cfg.fast_contrast_sigma_floor)),
                    float(cfg.fast_contrast_sigma_floor),
                )

                ttt_delta_norm[t] = float(np.linalg.norm(self.delta_W - prev_dW, ord="fro"))
                beta_delta_norm[t] = float(
                    math.sqrt(float(np.sum((self.beta_fast - prev_beta) ** 2)) + (self.beta_z_fast - prev_bz) ** 2)
                )
                gamma_delta_norm[t] = float(
                    math.sqrt(float(np.sum((self.gamma_fast - prev_gamma) ** 2)) + (self.gamma_z_fast - prev_gz) ** 2)
                )
            else:
                ttt_delta_norm[t] = 0.0
                beta_delta_norm[t] = 0.0
                gamma_delta_norm[t] = 0.0

            gamma_trace[t] = self.gamma_fast.astype(np.float32)
            beta_trace[t] = self.beta_fast.astype(np.float32)
            gamma_z_trace[t] = np.float32(self.gamma_z_fast)
            beta_z_trace[t] = np.float32(self.beta_z_fast)

        # Capture read-only quiet snapshot BEFORE resetting ephemeral weights to neutral
        shot_snapshot = {
            "W_end": (W_prior + self.delta_W).copy(),
            "b_end": (b_prior + self.delta_b).copy(),
            "sigma_risk": sigma_risk.copy(),
            "sigma_z_innov": float(sigma_z_innov),
            "sigma_phys": sigma_phys.copy(),
            "err_base": float(err_base),
            "mu_shot_p": mu_shot_p.copy(),
            "sigma_local_p": sigma_local_p.copy(),
            "mu_shot_z": float(mu_shot_z),
            "sigma_local_z": float(sigma_local_z),
            "mu_f0": float(mu_f0),
            "n_s0_updates": int(n_s0_updates),
            "hot_start_bypass": bool(hot_start_bypass),
        }

        # 6. Cleanly reset ALL ephemeral fast weights & queue at shot end!
        self.reset()
        reset_at_end = self.is_neutral()

        trace = {
            "started_neutral": started_neutral,
            "reset_at_end": reset_at_end,
            "use_fast_intra": True,
            "forecast_horizon_steps": H,
            "gate_trace": gate_trace,
            "gamma_trace": gamma_trace,
            "beta_trace": beta_trace,
            "gamma_z_trace": gamma_z_trace,
            "beta_z_trace": beta_z_trace,
            "gamma_g_trace": gamma_z_trace,
            "beta_g_trace": beta_z_trace,
            "ttt_delta_norm": ttt_delta_norm,
            "beta_delta_norm": beta_delta_norm,
            "gamma_delta_norm": gamma_delta_norm,
            "surprise_trace": r_surprise.astype(np.float32),
            "contrast_trace": contrast_delta.astype(np.float32),
            "hot_start_bypass": bool(hot_start_bypass),
            "n_arrivals": int(n_arrivals),
            "shot_final_quiet_state": shot_snapshot,
        }
        return r_mod, z_mod, r_surprise, contrast_delta, trace


# Backward-compatible alias matching #144 brief naming
IntraShotTransferAdapter = DelayedArrivalIntraAdapter


# ---------------------------------------------------------------------------
# Layer 3a: Bayesian J-TEXT Leaf-Value Calibration (`JTextLeafCalibrator`, 0 EAST Trees!)
# ---------------------------------------------------------------------------


def _fit_leaf_delta_table(
    leaves: np.ndarray,
    f0: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    max_leaves: int,
    leaf_lambda: float,
    leaf_max_delta: float,
    leaf_max_total_delta: float,
    n_iters: int = 6,
    mm_relax: float = 0.65,
) -> np.ndarray:
    """Solve damped L2-regularized Newton-MM leaf offsets strictly on frozen J-TEXT leaves.

    Relaxed majorization-minimization step:
      Delta v_{t, l} <- clip(Delta v_{t, l} + G_{t, l} / (mm_relax * T * H_{t, l} + T * lambda_0),
                             -leaf_max_delta, +leaf_max_delta)
    where G_{t, l} = sum_{i in l_t} w_i (y_i - p_i) and H_{t, l} = sum_{i in l_t} w_i p_i (1 - p_i).
    Unseen leaves strictly keep Delta v_{t, l} == 0.0 (100% J-TEXT prior preserved!).
    """
    n_samples, n_trees = leaves.shape
    if n_trees == 0 or max_leaves <= 0 or n_samples < 4:
        return np.zeros((n_trees, max(1, max_leaves)), dtype=np.float64)

    table = np.zeros((n_trees, max_leaves), dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    wf = np.clip(np.asarray(w, dtype=np.float64), 0.0, 1e6)
    f0_arr = np.asarray(f0, dtype=np.float64)
    if float(np.sum(wf)) <= 1e-9:
        return table

    t_idx = np.arange(n_trees)[None, :]
    leaves_safe = np.clip(leaves, 0, max_leaves - 1)
    lam_eff = float(max(leaf_lambda, 0.5)) * float(n_trees)
    h_scale = float(np.clip(mm_relax, 0.25, 1.0)) * float(n_trees)
    dmax = float(max(0.01, leaf_max_delta))
    tot_max = float(max(0.25, leaf_max_total_delta))

    f_cur = f0_arr.copy()
    for _ in range(max(1, int(n_iters))):
        p_cur = _sigmoid(f_cur)
        grad = wf * (yf - p_cur)
        hess = wf * np.maximum(p_cur * (1.0 - p_cur), 0.02)
        for t in range(n_trees):
            lt = leaves_safe[:, t]
            g_l = np.bincount(lt, weights=grad, minlength=max_leaves)
            h_l = np.bincount(lt, weights=hess, minlength=max_leaves)
            step = g_l / (h_scale * h_l + lam_eff)
            # Only update leaves visited by target witnesses (unseen leaves remain EXACTLY 0.0!)
            visited = h_l > 1e-12
            if np.any(visited):
                table[t, visited] = np.clip(table[t, visited] + step[visited], -dmax, dmax)
        delta_sum = np.clip(np.sum(table[t_idx, leaves_safe], axis=1), -tot_max, tot_max)
        f_cur = np.clip(f0_arr + delta_sum, -12.0, 12.0)

    return table


def _apply_leaf_delta_table(
    leaves: np.ndarray,
    table: Optional[np.ndarray],
    *,
    alpha: float,
    max_total_delta: float,
) -> np.ndarray:
    n = len(leaves)
    if n == 0 or table is None or table.size == 0 or leaves.shape[1] == 0 or alpha <= 0.0:
        return np.zeros(n, dtype=np.float64)
    n_trees = min(leaves.shape[1], table.shape[0])
    max_l = table.shape[1]
    leaves_safe = np.clip(leaves[:, :n_trees], 0, max_l - 1)
    t_idx = np.arange(n_trees)[None, :]
    raw = np.sum(table[t_idx, leaves_safe], axis=1)
    return np.clip(float(alpha) * raw, -float(max_total_delta), float(max_total_delta))


def _apply_leaf_delta_pathway_contrib(
    leaves: np.ndarray,
    table: Optional[np.ndarray],
    tree_pw: Optional[np.ndarray],
    *,
    alpha: float,
    max_total_delta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return exact (delta (G,), pathway_contrib (G, 5)) with sum(pathway_contrib, axis=1) == delta."""
    n = len(leaves)
    if n == 0 or table is None or table.size == 0 or leaves.shape[1] == 0 or alpha <= 0.0:
        return np.zeros(n, dtype=np.float64), np.zeros((n, N_PATHWAYS), dtype=np.float64)
    n_trees = min(leaves.shape[1], table.shape[0])
    max_l = table.shape[1]
    leaves_safe = np.clip(leaves[:, :n_trees], 0, max_l - 1)
    t_idx = np.arange(n_trees)[None, :]
    per_tree = float(alpha) * table[t_idx, leaves_safe]  # (G, T)
    raw_sum = np.sum(per_tree, axis=1)
    clipped = np.clip(raw_sum, -float(max_total_delta), float(max_total_delta))
    if tree_pw is not None and len(tree_pw) >= n_trees:
        pw_c = per_tree @ tree_pw[:n_trees]  # (G, 5)
    else:
        pw_c = np.repeat((raw_sum / N_PATHWAYS)[:, None], N_PATHWAYS, axis=1)
    over = np.abs(raw_sum - clipped) > 1e-9
    if np.any(over):
        scale = np.where(np.abs(raw_sum[over]) > 1e-9, clipped[over] / raw_sum[over], 1.0)
        pw_c[over] *= scale[:, None]
    return clipped, pw_c


class JTextLeafCalibrator:
    """Bayesian L2-shrunk leaf-value calibration strictly on frozen J-TEXT tree splits."""

    def __init__(self, cfg: TransferConfig) -> None:
        self.cfg = cfg
        self.pathway_tables: List[Optional[np.ndarray]] = [None] * N_PATHWAYS
        self.head_tables: Dict[str, Optional[np.ndarray]] = {}
        self.alpha: float = 0.0
        self.calibrated_leaf_frac: float = 0.0

    def is_active(self) -> bool:
        return bool(self.alpha > 0.0 and any(t is not None for t in self.pathway_tables))

    def clone(self) -> "JTextLeafCalibrator":
        c = JTextLeafCalibrator(self.cfg)
        c.pathway_tables = [None if t is None else t.copy() for t in self.pathway_tables]
        c.head_tables = {k: (None if v is None else v.copy()) for k, v in self.head_tables.items()}
        c.alpha = float(self.alpha)
        c.calibrated_leaf_frac = float(self.calibrated_leaf_frac)
        return c

    def blend_with(self, other: "JTextLeafCalibrator", weight_other: float) -> "JTextLeafCalibrator":
        """Damped convex blend between incumbent and candidate leaf calibrator (for RSI gate)."""
        w = float(np.clip(weight_other, 0.0, 1.0))
        out = self.clone()
        out.alpha = (1.0 - w) * self.alpha + w * other.alpha
        for p in range(N_PATHWAYS):
            t0 = self.pathway_tables[p]
            t1 = other.pathway_tables[p]
            if t0 is None and t1 is None:
                out.pathway_tables[p] = None
            elif t0 is None:
                assert t1 is not None
                out.pathway_tables[p] = w * t1
            elif t1 is None:
                out.pathway_tables[p] = (1.0 - w) * t0
            elif t0.shape == t1.shape:
                out.pathway_tables[p] = (1.0 - w) * t0 + w * t1
            else:
                out.pathway_tables[p] = t1.copy()
        all_keys = set(self.head_tables) | set(other.head_tables)
        for k in all_keys:
            t0 = self.head_tables.get(k)
            t1 = other.head_tables.get(k)
            if t0 is None and t1 is None:
                out.head_tables[k] = None
            elif t0 is None:
                assert t1 is not None
                out.head_tables[k] = w * t1
            elif t1 is None:
                out.head_tables[k] = (1.0 - w) * t0
            elif t0.shape == t1.shape:
                out.head_tables[k] = (1.0 - w) * t0 + w * t1
            else:
                out.head_tables[k] = t1.copy()
        out.calibrated_leaf_frac = (1.0 - w) * self.calibrated_leaf_frac + w * other.calibrated_leaf_frac
        return out

    def fit_from_cached_jtext(
        self,
        foundation: JTextFoundation,
        jt_out: Dict[str, Any],
        y: np.ndarray,
        w: np.ndarray,
        *,
        lead_ms: Optional[np.ndarray],
        fls_ms: Optional[np.ndarray],
        min_cls_shots: int,
        leaf_lambda_override: Optional[float] = None,
    ) -> "JTextLeafCalibrator":
        """Fit leaf-value offsets on frozen J-TEXT leaves using precomputed J-TEXT outputs."""
        cfg = self.cfg
        eff_leaf_lambda = float(cfg.leaf_lambda if leaf_lambda_override is None else leaf_lambda_override)
        self.alpha = float(min_cls_shots / (min_cls_shots + max(cfg.leaf_mix_half_shots, 1.0)))
        yf = np.asarray(y, dtype=np.float32)
        wf = np.asarray(w, dtype=np.float64)
        pos_mask = yf >= 0.5
        neg_mask = ~pos_mask
        has_h = lead_ms is not None and fls_ms is not None and len(lead_ms) == len(yf)

        if has_h:
            lm = np.asarray(lead_ms, dtype=np.float64)
            fm = np.asarray(fls_ms, dtype=np.float64)
            fls_pos = pos_mask & (lm >= 0.0) & (lm <= np.maximum(fm, 45.0))
            if int(np.sum(fls_pos)) < 6:
                fls_pos = pos_mask
            fls_keep = neg_mask | fls_pos
        else:
            fls_keep = np.ones(len(yf), dtype=bool)
        w_fls = _balance_binary_weights(yf[fls_keep], wf[fls_keep])

        total_leaves = 0
        touched_leaves = 0
        self.pathway_tables = [None] * N_PATHWAYS
        for p in range(N_PATHWAYS):
            nt, ml = foundation.pathway_tree_shapes[p]
            lp = jt_out["leaves_p"][p]
            if nt == 0 or ml == 0 or lp.shape[1] == 0:
                continue
            tbl = _fit_leaf_delta_table(
                lp[fls_keep],
                jt_out["p_jtext"][fls_keep, p],
                yf[fls_keep],
                w_fls,
                max_leaves=ml,
                leaf_lambda=eff_leaf_lambda,
                leaf_max_delta=cfg.leaf_max_delta,
                leaf_max_total_delta=cfg.leaf_max_total_delta,
                n_iters=cfg.leaf_newton_iters,
                mm_relax=cfg.leaf_mm_relax,
            )
            self.pathway_tables[p] = tbl
            total_leaves += tbl.size
            touched_leaves += int(np.sum(np.abs(tbl) > 1e-6))

        self.head_tables = {}
        for hname, _, _ in foundation.active_global_heads():
            nt, ml = foundation.head_tree_shapes.get(hname, (0, 0))
            lg = jt_out["leaves_g"].get(hname)
            gh = jt_out["g_heads"].get(hname)
            if nt == 0 or ml == 0 or lg is None or gh is None or lg.shape[1] == 0:
                continue
            if hname == "imm" and has_h:
                lm = np.asarray(lead_ms, dtype=np.float64)
                eff_imm_h = max(float(cfg.deadline_ms) + 50.0, float(cfg.jtext_imm_horizon_ms))
                imm_pos = pos_mask & (lm >= 0.0) & (lm <= eff_imm_h)
                if int(np.sum(imm_pos)) < 6:
                    imm_pos = pos_mask
                h_keep = neg_mask | imm_pos
                wh_raw = wf[h_keep].copy()
                is_p = yf[h_keep] >= 0.5
                lead_sub = np.maximum(lm[h_keep][is_p] - float(cfg.deadline_ms), 0.0)
                wh_raw[is_p] *= np.exp(-lead_sub / max(10.0, float(cfg.jtext_imm_tau_ms)))
                wh = _balance_binary_weights(yf[h_keep], wh_raw)
            elif hname == "pre" and has_h:
                lm = np.asarray(lead_ms, dtype=np.float64)
                pre_pos = pos_mask & (lm >= 0.0) & (lm <= float(cfg.jtext_pre_horizon_ms))
                if int(np.sum(pre_pos)) < 6:
                    pre_pos = pos_mask
                h_keep = neg_mask | pre_pos
                wh = _balance_binary_weights(yf[h_keep], wf[h_keep])
            else:
                h_keep = fls_keep
                wh = w_fls

            tbl_h = _fit_leaf_delta_table(
                lg[h_keep],
                gh[h_keep],
                yf[h_keep],
                wh,
                max_leaves=ml,
                leaf_lambda=eff_leaf_lambda,
                leaf_max_delta=cfg.leaf_max_delta,
                leaf_max_total_delta=cfg.leaf_max_total_delta,
                n_iters=cfg.leaf_newton_iters,
                mm_relax=cfg.leaf_mm_relax,
            )
            self.head_tables[hname] = tbl_h
            total_leaves += tbl_h.size
            touched_leaves += int(np.sum(np.abs(tbl_h) > 1e-6))

        self.calibrated_leaf_frac = float(touched_leaves / max(total_leaves, 1))
        return self

    def apply(
        self,
        foundation: JTextFoundation,
        jt_out: Dict[str, Any],
        *,
        need_global_pathway_contrib: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (p_cal (G, 5), g_cal (G,), leaf_global_pathway_contrib (G, 5))."""
        p_jt = jt_out["p_jtext"]
        g_jt = jt_out["g_jtext"]
        n = len(p_jt)
        if n == 0 or not self.is_active():
            return p_jt.copy(), g_jt.copy(), np.zeros((n, N_PATHWAYS), dtype=np.float64)

        p_cal = p_jt.copy()
        for p in range(N_PATHWAYS):
            tbl = self.pathway_tables[p]
            if tbl is not None and p < len(jt_out["leaves_p"]):
                dp = _apply_leaf_delta_table(
                    jt_out["leaves_p"][p],
                    tbl,
                    alpha=self.alpha,
                    max_total_delta=self.cfg.leaf_max_total_delta,
                )
                p_cal[:, p] = np.clip(p_jt[:, p] + dp, -12.0, 12.0)

        g_cal = np.zeros(n, dtype=np.float64)
        g_leaf_pw = np.zeros((n, N_PATHWAYS), dtype=np.float64)
        heads = foundation.active_global_heads()
        if foundation.cfg.use_global_interaction and heads:
            for hname, _, wt in heads:
                gh = jt_out["g_heads"].get(hname)
                if gh is None:
                    continue
                tbl_h = self.head_tables.get(hname)
                lg = jt_out["leaves_g"].get(hname)
                if tbl_h is not None and lg is not None:
                    if need_global_pathway_contrib:
                        dg, pw_h = _apply_leaf_delta_pathway_contrib(
                            lg,
                            tbl_h,
                            foundation.head_tree_pathway_weights.get(hname),
                            alpha=self.alpha,
                            max_total_delta=self.cfg.leaf_max_total_delta,
                        )
                        g_leaf_pw += wt * pw_h
                    else:
                        dg = _apply_leaf_delta_table(
                            lg,
                            tbl_h,
                            alpha=self.alpha,
                            max_total_delta=self.cfg.leaf_max_total_delta,
                        )
                    g_cal += wt * np.clip(gh + dg, -12.0, 12.0)
                else:
                    g_cal += wt * gh
        else:
            g_cal = g_jt.copy()

        return p_cal, g_cal, g_leaf_pw


# ---------------------------------------------------------------------------
# Layer 3b: Zero-Forgetting Pathway Prototype Memory (Disabled in OOF Recal!)
# ---------------------------------------------------------------------------


class PathwayPrototypeMemory:
    """Compact zero-forgetting prototype bank in 10-dim J-TEXT pathway space.

    Suppresses recurring hard-FPs (e.g. benign H-mode MHD / vertical oscillations) and recalls
    recurring disruptions without overwriting any global parameter. Strictly disabled during OOF
    threshold recalibration to guarantee zero in-sample leakage.
    """

    def __init__(self, cfg: TransferConfig) -> None:
        self.cfg = cfg
        self._fp_vecs: deque[Tuple[int, np.ndarray]] = deque(maxlen=int(cfg.proto_max_per_class))
        self._pos_vecs: deque[Tuple[int, np.ndarray]] = deque(maxlen=int(cfg.proto_max_per_class))

    @property
    def n_fp(self) -> int:
        return len(self._fp_vecs)

    @property
    def n_pos(self) -> int:
        return len(self._pos_vecs)

    def add_prototype(self, shot_id: int, vec: np.ndarray, *, is_positive: bool) -> None:
        v = np.clip(np.where(np.isfinite(vec), np.asarray(vec, dtype=np.float64), 0.0), -10.0, 10.0)
        if is_positive:
            self._pos_vecs.append((int(shot_id), v))
        else:
            self._fp_vecs.append((int(shot_id), v))

    def score(self, U: np.ndarray, *, exclude_shot_id: Optional[int] = None) -> np.ndarray:
        n = len(U)
        if n == 0 or not (self.cfg.use_proto_memory and self.cfg.use_slow_inter):
            return np.zeros(n, dtype=np.float64)
        if not self._fp_vecs and not self._pos_vecs:
            return np.zeros(n, dtype=np.float64)

        Uf = np.clip(np.where(np.isfinite(U), np.asarray(U, dtype=np.float64), 0.0), -10.0, 10.0)
        inv_2s2 = 1.0 / max(2.0 * float(self.cfg.proto_sigma) ** 2, 0.25)
        min_sim = float(self.cfg.proto_min_sim)

        pos_push = np.zeros(n, dtype=np.float64)
        fp_push = np.zeros(n, dtype=np.float64)

        if self._pos_vecs:
            mats = [v for sid, v in self._pos_vecs if exclude_shot_id is None or sid != exclude_shot_id]
            if mats:
                P = np.stack(mats, axis=0)  # (M, D)
                diff = Uf[:, None, :] - P[None, :, :]
                d2 = np.mean(diff * diff, axis=2)
                sim = np.exp(-d2 * inv_2s2)
                max_sim = np.max(sim, axis=1)
                pos_push = np.where(max_sim >= min_sim, max_sim, 0.0)

        if self._fp_vecs:
            mats = [v for sid, v in self._fp_vecs if exclude_shot_id is None or sid != exclude_shot_id]
            if mats:
                F = np.stack(mats, axis=0)
                diff = Uf[:, None, :] - F[None, :, :]
                d2 = np.mean(diff * diff, axis=2)
                sim = np.exp(-d2 * inv_2s2)
                max_sim = np.max(sim, axis=1)
                fp_push = np.where(max_sim >= min_sim, max_sim, 0.0)

        raw = float(self.cfg.proto_fn_weight) * pos_push - float(self.cfg.proto_fp_weight) * fp_push
        return np.clip(raw, -float(self.cfg.proto_max_logit), float(self.cfg.proto_max_logit))


# ---------------------------------------------------------------------------
# Layer 3c: Tiny Bounded Monotone Residual Booster (`BoundedResidualAdapter`)
# ---------------------------------------------------------------------------


class BoundedResidualAdapter:
    """Blended Pathway-Factored Monotone EBM + 3-Horizon Global (+24-dim TempCtx) Bounded Residual.

    Fits strictly on top of calibrated J-TEXT margin (`init_score = f_JTEXT_cal`,
    `boost_from_average=False`) with asymmetric clamp `[-max_neg_logit, +max_pos_logit]`:
      1. **Global 3-Horizon Residual** (`head_fls`, `head_imm`, `head_pre`, weight `1 - w_path_res`,
         default `0.55`): runs on `X` + 24-dim strictly causal `TempCtx` (when enabled).
      2. **Pathway-Factored Monotone Residual EBM** (`pathway_heads[0..4]`, weight `w_path_res`,
         default `0.45`): 5 shallow isolated monotone LightGBM heads (one per `P1..P5`, seeing ONLY
         that pathway's features, fitted via cyclic additive EBM passes) preventing E1..E3
         cross-pathway shortcut overfitting into E4/E5 tungsten H-mode!
    """

    def __init__(
        self,
        pathway_cols: Tuple[Tuple[int, ...], ...],
        monotone_constraints: Tuple[int, ...],
        cfg: TransferConfig,
    ) -> None:
        self.pathway_cols = pathway_cols
        self.monotone_constraints = monotone_constraints
        self.cfg = cfg
        self.head_fls: Any = None
        self.head_imm: Any = None
        self.head_pre: Any = None
        self.pathway_heads: List[Any] = [None] * N_PATHWAYS
        self.booster: Any = None  # Alias to head_fls for compatibility
        self.alpha: float = 0.0
        self.uses_temp_ctx: bool = False
        self.temp_ctx_dim: int = 0
        self.n_feat_in: int = sum(len(c) for c in pathway_cols)
        self.max_logit: float = float(cfg.max_residual_logit)
        self.max_pos_logit: float = float(cfg.max_residual_logit)
        self.max_neg_logit: float = float(max(cfg.max_residual_neg_logit, cfg.max_residual_logit))
        self.n_estimators_eff: int = int(cfg.res_n_estimators)
        self.max_depth_eff: int = int(cfg.res_max_depth)
        self.num_leaves_eff: int = int(cfg.res_num_leaves)
        self.reg_lambda_eff: float = float(cfg.res_reg_lambda)
        self.pathway_n_estimators_eff: int = 0

    def active_heads(self) -> List[Tuple[str, Any, float]]:
        raw = [
            ("fls", self.head_fls, float(self.cfg.res_head_fls_weight)),
            ("imm", self.head_imm, float(self.cfg.res_head_imm_weight)),
            ("pre", self.head_pre, float(self.cfg.res_head_pre_weight)),
        ]
        act = [(name, b, wt) for name, b, wt in raw if b is not None and wt > 0.0]
        if not act:
            return []
        tot = sum(wt for _, _, wt in act)
        return [(name, b, wt / tot) for name, b, wt in act]

    def has_pathway_heads(self) -> bool:
        return any(b is not None for b in self.pathway_heads)

    def _blend_weights(self) -> Tuple[float, float]:
        has_g = len(self.active_heads()) > 0
        has_p = self.has_pathway_heads() and bool(self.cfg.use_pathway_residual)
        w_p = float(np.clip(self.cfg.res_pathway_weight, 0.0, 1.0)) if has_p else 0.0
        if has_g and w_p > 0.0:
            return 1.0 - w_p, w_p
        if has_g:
            return 1.0, 0.0
        if w_p > 0.0:
            return 0.0, 1.0
        return 0.0, 0.0

    def is_active(self) -> bool:
        w_g, w_p = self._blend_weights()
        return bool(self.alpha > 0.0 and (w_g > 0.0 or w_p > 0.0))

    def _build_global_input(self, Xf: np.ndarray, temp_ctx: Optional[np.ndarray]) -> np.ndarray:
        if not self.uses_temp_ctx or self.temp_ctx_dim <= 0:
            return Xf
        n = len(Xf)
        if temp_ctx is not None and len(temp_ctx) == n and temp_ctx.shape[1] == self.temp_ctx_dim:
            tc = np.where(np.isfinite(temp_ctx), np.asarray(temp_ctx, dtype=np.float32), 0.0)
        else:
            tc = np.zeros((n, self.temp_ctx_dim), dtype=np.float32)
        return np.concatenate([Xf, tc], axis=1)

    def _fit_one_head(
        self,
        Xf: np.ndarray,
        y_bin: np.ndarray,
        wf: np.ndarray,
        init_s: np.ndarray,
        *,
        seed_offset: int,
        n_estimators: int,
        max_depth: int,
        num_leaves: int,
        reg_lambda: float,
        monotone_vec: Optional[Sequence[int]] = None,
        colsample_bytree: Optional[float] = None,
        init_model: Any = None,
    ) -> Any:
        if len(Xf) < 16 or len(np.unique(y_bin)) < 2 or not HAS_LGBM or int(n_estimators) <= 0:
            return init_model
        cfg = self.cfg
        dtrain = lgb.Dataset(Xf, label=y_bin, weight=wf, init_score=init_s, free_raw_data=False)
        cs = float(cfg.res_colsample_bytree if colsample_bytree is None else colsample_bytree)
        params: Dict[str, Any] = {
            "objective": "binary",
            "boosting_type": "gbdt",
            "max_depth": int(max_depth),
            "num_leaves": int(num_leaves),
            "learning_rate": float(cfg.res_learning_rate),
            "min_child_samples": max(6, min(int(cfg.res_min_child_samples), max(6, len(y_bin) // 8))),
            "subsample": float(np.clip(cfg.res_subsample, 0.5, 1.0)),
            "subsample_freq": 1,
            "colsample_bytree": float(np.clip(cs, 0.4, 1.0)),
            "reg_alpha": float(cfg.res_reg_alpha),
            "reg_lambda": float(reg_lambda),
            "boost_from_average": False,
            "verbosity": -1,
            "force_col_wise": True,
            "seed": int(cfg.seed) + 700 + int(seed_offset),
            "n_jobs": int(cfg.n_jobs),
        }
        if monotone_vec is not None and any(int(c) != 0 for c in monotone_vec):
            params["monotone_constraints"] = [int(c) for c in monotone_vec]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with threadpool_limits(limits=max(1, int(cfg.n_jobs))):
                return lgb.train(params, dtrain, num_boost_round=int(n_estimators), init_model=init_model)

    def _fit_pathway_ebm_heads(
        self,
        Xf: np.ndarray,
        y_bin: np.ndarray,
        wf: np.ndarray,
        init_s: np.ndarray,
        *,
        seed_offset: int,
    ) -> List[Any]:
        """Fit 5 strictly isolated monotone LightGBM pathway residual heads via cyclic additive EBM."""
        cfg = self.cfg
        if (
            not cfg.use_pathway_residual
            or float(cfg.res_pathway_weight) <= 0.0
            or len(Xf) < 20
            or len(np.unique(y_bin)) < 2
            or not HAS_LGBM
        ):
            self.pathway_n_estimators_eff = 0
            return [None] * N_PATHWAYS

        n_rounds = max(1, int(cfg.res_pathway_cyclic_rounds))
        total_trees = max(n_rounds * 3, int(round(self.n_estimators_eff * float(cfg.res_pathway_n_estimators_scale))))
        base_per_round = total_trees // n_rounds
        rem = total_trees - base_per_round * n_rounds
        p_depth = max(2, int(cfg.res_pathway_max_depth))
        p_leaves = max(4, int(cfg.res_pathway_num_leaves))
        p_lambda = max(float(self.reg_lambda_eff), 6.0)

        X_paths = [Xf[:, list(cols)] for cols in self.pathway_cols]
        mono_paths: List[Optional[List[int]]] = []
        for cols in self.pathway_cols:
            if cfg.res_pathway_monotone:
                mv = [int(self.monotone_constraints[c]) for c in cols]
                mono_paths.append(mv if any(v != 0 for v in mv) else None)
            else:
                mono_paths.append(None)

        bsts: List[Any] = [None] * N_PATHWAYS
        preds = [np.zeros(len(Xf), dtype=np.float64) for _ in range(N_PATHWAYS)]
        sum_preds = np.zeros(len(Xf), dtype=np.float64)

        for r_idx in range(n_rounds):
            n_step = base_per_round + (1 if r_idx < rem else 0)
            if n_step <= 0:
                continue
            for p in range(N_PATHWAYS):
                if X_paths[p].shape[1] == 0:
                    continue
                other_init = init_s + (sum_preds - preds[p])
                bst_p = self._fit_one_head(
                    X_paths[p],
                    y_bin,
                    wf,
                    other_init,
                    seed_offset=seed_offset + 4000 + 37 * r_idx + p,
                    n_estimators=n_step,
                    max_depth=p_depth,
                    num_leaves=p_leaves,
                    reg_lambda=p_lambda,
                    monotone_vec=mono_paths[p],
                    colsample_bytree=0.85,
                    init_model=bsts[p],
                )
                if bst_p is not None:
                    bsts[p] = bst_p
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        new_p = np.asarray(bst_p.predict(X_paths[p], raw_score=True), dtype=np.float64)
                    sum_preds = sum_preds - preds[p] + new_p
                    preds[p] = new_p

        self.pathway_n_estimators_eff = int(total_trees)
        return bsts

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        init_score: np.ndarray,
        *,
        min_cls_shots: int,
        lead_ms: Optional[np.ndarray] = None,
        fls_ms: Optional[np.ndarray] = None,
        temp_ctx: Optional[np.ndarray] = None,
        seed_offset: int = 0,
        n_estimators: Optional[int] = None,
        max_depth: Optional[int] = None,
        num_leaves: Optional[int] = None,
        reg_lambda: Optional[float] = None,
        max_res_logit: Optional[float] = None,
        max_res_neg_logit: Optional[float] = None,
    ) -> "BoundedResidualAdapter":
        y_arr = np.asarray(y, dtype=np.float32)
        y_bin = (y_arr >= 0.5).astype(np.int32)
        if len(X) < 20 or len(np.unique(y_bin)) < 2 or not HAS_LGBM:
            self.head_fls = self.head_imm = self.head_pre = self.booster = None
            self.pathway_heads = [None] * N_PATHWAYS
            self.alpha = 0.0
            return self

        cfg = self.cfg
        self.n_estimators_eff = int(cfg.res_n_estimators if n_estimators is None else n_estimators)
        self.max_depth_eff = int(cfg.res_max_depth if max_depth is None else max_depth)
        self.num_leaves_eff = int(cfg.res_num_leaves if num_leaves is None else num_leaves)
        self.reg_lambda_eff = float(cfg.res_reg_lambda if reg_lambda is None else reg_lambda)
        self.max_pos_logit = float(cfg.max_residual_logit if max_res_logit is None else max_res_logit)
        self.max_logit = self.max_pos_logit
        raw_neg = float(cfg.max_residual_neg_logit if max_res_neg_logit is None else max_res_neg_logit)
        self.max_neg_logit = max(raw_neg, self.max_pos_logit)

        Xf = np.where(np.isfinite(X), np.asarray(X, dtype=np.float32), 0.0)
        self.n_feat_in = int(Xf.shape[1])
        self.uses_temp_ctx = bool(
            cfg.use_temp_ctx and temp_ctx is not None and len(temp_ctx) == len(Xf) and temp_ctx.shape[1] > 0
        )
        self.temp_ctx_dim = int(temp_ctx.shape[1]) if (self.uses_temp_ctx and temp_ctx is not None) else 0
        X_glob = self._build_global_input(Xf, temp_ctx)
        glob_mono = (
            list(self.monotone_constraints) + [0] * self.temp_ctx_dim
            if cfg.res_use_monotone
            else None
        )

        wf = np.clip(np.asarray(w, dtype=np.float64), 1e-6, 1e6)
        init_s = np.clip(np.where(np.isfinite(init_score), np.asarray(init_score, dtype=np.float64), 0.0), -12.0, 12.0)

        pos_mask = y_bin == 1
        neg_mask = ~pos_mask
        has_h = lead_ms is not None and fls_ms is not None and len(lead_ms) == len(y_bin)

        fit_kw = dict(
            n_estimators=self.n_estimators_eff,
            max_depth=self.max_depth_eff,
            num_leaves=self.num_leaves_eff,
            reg_lambda=self.reg_lambda_eff,
            monotone_vec=glob_mono,
        )

        # Head 1: FLS horizon (>deadline, fls_onset_ms]
        if has_h:
            lm = np.asarray(lead_ms, dtype=np.float64)
            fm = np.asarray(fls_ms, dtype=np.float64)
            fls_pos = pos_mask & (lm >= 0.0) & (lm <= np.maximum(fm, 45.0))
            if int(np.sum(fls_pos)) < 6:
                fls_pos = pos_mask
            fls_keep = neg_mask | fls_pos
            w_fls = _balance_binary_weights(y_arr[fls_keep], wf[fls_keep])
            self.head_fls = self._fit_one_head(
                X_glob[fls_keep], y_bin[fls_keep], w_fls, init_s[fls_keep], seed_offset=seed_offset, **fit_kw
            )
            self.pathway_heads = self._fit_pathway_ebm_heads(
                Xf[fls_keep], y_bin[fls_keep], w_fls, init_s[fls_keep], seed_offset=seed_offset
            )
        else:
            w_fls = _balance_binary_weights(y_arr, wf)
            self.head_fls = self._fit_one_head(X_glob, y_bin, w_fls, init_s, seed_offset=seed_offset, **fit_kw)
            self.pathway_heads = self._fit_pathway_ebm_heads(
                Xf, y_bin, w_fls, init_s, seed_offset=seed_offset
            )
        self.booster = self.head_fls

        # Head 2: Immediate horizon (>deadline, res_imm_horizon_ms] exp-weighted
        if has_h and cfg.res_head_imm_weight > 0.0:
            lm = np.asarray(lead_ms, dtype=np.float64)
            eff_imm = max(float(cfg.deadline_ms) + 50.0, float(cfg.res_imm_horizon_ms))
            imm_pos = pos_mask & (lm >= 0.0) & (lm <= eff_imm)
            if int(np.sum(imm_pos)) < 6:
                imm_pos = pos_mask & (lm >= 0.0) & (lm <= max(eff_imm + 45.0, 135.0))
            if int(np.sum(imm_pos)) >= 6:
                imm_keep = neg_mask | imm_pos
                w_imm_raw = wf[imm_keep].copy()
                is_p = y_bin[imm_keep] == 1
                tau_imm = max(10.0, float(cfg.res_imm_tau_ms))
                lead_sub = np.maximum(lm[imm_keep][is_p] - float(cfg.deadline_ms), 0.0)
                w_imm_raw[is_p] *= np.exp(-lead_sub / tau_imm)
                w_imm = _balance_binary_weights(y_arr[imm_keep], w_imm_raw)
                self.head_imm = self._fit_one_head(
                    X_glob[imm_keep], y_bin[imm_keep], w_imm, init_s[imm_keep], seed_offset=seed_offset + 1000, **fit_kw
                )
            else:
                self.head_imm = None
        else:
            self.head_imm = None

        # Head 3: Broad precursor horizon (>deadline, res_pre_horizon_ms]
        if has_h and cfg.res_head_pre_weight > 0.0:
            lm = np.asarray(lead_ms, dtype=np.float64)
            pre_pos = pos_mask & (lm >= 0.0) & (lm <= float(cfg.res_pre_horizon_ms))
            if int(np.sum(pre_pos)) < 6:
                pre_pos = pos_mask
            if int(np.sum(pre_pos)) >= 6:
                pre_keep = neg_mask | pre_pos
                w_pre = _balance_binary_weights(y_arr[pre_keep], wf[pre_keep])
                self.head_pre = self._fit_one_head(
                    X_glob[pre_keep], y_bin[pre_keep], w_pre, init_s[pre_keep], seed_offset=seed_offset + 2000, **fit_kw
                )
            else:
                self.head_pre = None
        else:
            self.head_pre = None

        self.alpha = float(min_cls_shots / (min_cls_shots + max(cfg.res_mix_half_shots, 1.0)))
        return self

    def predict(self, X: np.ndarray, *, temp_ctx: Optional[np.ndarray] = None) -> np.ndarray:
        n = len(X)
        w_g, w_p = self._blend_weights()
        if n == 0 or (w_g <= 0.0 and w_p <= 0.0) or self.alpha <= 0.0:
            return np.zeros(n, dtype=np.float64)
        Xf = np.where(np.isfinite(X), np.asarray(X, dtype=np.float32), 0.0)
        raw = np.zeros(n, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if w_g > 0.0:
                X_glob = self._build_global_input(Xf, temp_ctx)
                raw_g = np.zeros(n, dtype=np.float64)
                for _, bst, wt in self.active_heads():
                    raw_g += wt * np.asarray(bst.predict(X_glob, raw_score=True), dtype=np.float64)
                raw += w_g * raw_g
            if w_p > 0.0:
                raw_p = np.zeros(n, dtype=np.float64)
                for p, bst_p in enumerate(self.pathway_heads):
                    if bst_p is not None:
                        raw_p += np.asarray(bst_p.predict(Xf[:, list(self.pathway_cols[p])], raw_score=True), dtype=np.float64)
                raw += w_p * raw_p
        rmax_pos = float(self.max_pos_logit)
        rmax_neg = float(self.max_neg_logit)
        return np.clip(float(self.alpha) * raw, -rmax_neg, rmax_pos)

    def predict_pathway_shap(
        self, X: np.ndarray, *, temp_ctx: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (clamped_delta (G,), pathway_shap (G, 5), bias_shap (G,)) with exact additivity."""
        n = len(X)
        w_g, w_p = self._blend_weights()
        if n == 0 or (w_g <= 0.0 and w_p <= 0.0) or self.alpha <= 0.0:
            return (
                np.zeros(n, dtype=np.float64),
                np.zeros((n, N_PATHWAYS), dtype=np.float64),
                np.zeros(n, dtype=np.float64),
            )
        Xf = np.where(np.isfinite(X), np.asarray(X, dtype=np.float32), 0.0)
        d_feat = int(Xf.shape[1])
        p_s = np.zeros((n, N_PATHWAYS), dtype=np.float64)
        bias_s = np.zeros(n, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if w_g > 0.0:
                X_glob = self._build_global_input(Xf, temp_ctx)
                for _, bst, wt in self.active_heads():
                    contrib = np.asarray(bst.predict(X_glob, pred_contrib=True), dtype=np.float64)
                    scale_h = float(self.alpha) * w_g * wt
                    feat_h = scale_h * contrib[:, :-1]
                    bias_s += scale_h * contrib[:, -1]
                    for p, cols in enumerate(self.pathway_cols):
                        p_s[:, p] += np.sum(feat_h[:, list(cols)], axis=1)
                    if self.uses_temp_ctx and self.temp_ctx_dim == N_TEMP_CTX:
                        tc_h = feat_h[:, d_feat : d_feat + N_TEMP_CTX]
                        c_dim = N_TEMP_CTX_CHANNELS
                        for b_idx in range(4):
                            base_c = b_idx * c_dim
                            for p in range(N_PATHWAYS):
                                p_s[:, p] += tc_h[:, base_c + p]
                            # Distribute frozen g_jtext temporal context evenly across P1..P5
                            g_share = tc_h[:, base_c + N_PATHWAYS] / float(N_PATHWAYS)
                            p_s += g_share[:, None]
            if w_p > 0.0:
                scale_p = float(self.alpha) * w_p
                for p, bst_p in enumerate(self.pathway_heads):
                    if bst_p is None:
                        continue
                    contrib_p = np.asarray(
                        bst_p.predict(Xf[:, list(self.pathway_cols[p])], pred_contrib=True), dtype=np.float64
                    )
                    p_s[:, p] += scale_p * np.sum(contrib_p[:, :-1], axis=1)
                    bias_s += scale_p * contrib_p[:, -1]
        raw_sum = bias_s + np.sum(p_s, axis=1)
        rmax_pos = float(self.max_pos_logit)
        rmax_neg = float(self.max_neg_logit)
        clamped = np.clip(raw_sum, -rmax_neg, rmax_pos)
        over = np.abs(raw_sum - clamped) > 1e-9
        if np.any(over):
            scale = np.where(np.abs(raw_sum[over]) > 1e-9, clamped[over] / raw_sum[over], 1.0)
            p_s[over] *= scale[:, None]
            bias_s[over] *= scale
        return clamped, p_s, bias_s


# ---------------------------------------------------------------------------
# Layer 3d: Optional Conservative Causal Safe-Shot Input Aligner
# ---------------------------------------------------------------------------


class CausalSafeInputAligner:
    """Optional ablatable conservative causal median-centering updated strictly on safe shots."""

    def __init__(self, n_features: int, cfg: TransferConfig) -> None:
        self.n_features = int(n_features)
        self.cfg = cfg
        self.src_median_: np.ndarray = np.zeros(self.n_features, dtype=np.float32)
        self.tgt_median_: np.ndarray = np.zeros(self.n_features, dtype=np.float32)
        self.n_safe: int = 0

    def set_source_median(self, X_safe: np.ndarray) -> None:
        if len(X_safe) > 0:
            self.src_median_ = np.median(X_safe, axis=0).astype(np.float32)
            self.tgt_median_ = self.src_median_.copy()
            self.n_safe = 0

    def update_safe_shot(self, X: np.ndarray) -> None:
        if not (self.cfg.use_inter_input_align and self.cfg.use_slow_inter) or len(X) < 4:
            return
        med = np.median(X, axis=0).astype(np.float32)
        eta = max(float(self.cfg.input_align_ema), 1.0 / (self.n_safe + 2.0))
        if self.n_safe == 0:
            self.tgt_median_ = med
        else:
            self.tgt_median_ = ((1.0 - eta) * self.tgt_median_ + eta * med).astype(np.float32)
        self.n_safe += 1

    def transform(self, X: np.ndarray) -> np.ndarray:
        if (
            not (self.cfg.use_inter_input_align and self.cfg.use_slow_inter)
            or self.n_safe < int(self.cfg.input_align_min_safe_shots)
            or len(X) == 0
        ):
            return X
        shift = np.clip(
            self.tgt_median_ - self.src_median_,
            -float(self.cfg.input_align_max_shift),
            float(self.cfg.input_align_max_shift),
        )
        ramp = float(self.n_safe / (self.n_safe + 10.0))
        return (X - (ramp * shift)[None, :]).astype(np.float32)


# ---------------------------------------------------------------------------
# Layer 3 Unified: Inter-Shot RSI Self-Evolution Engine (`InterShotRSIEvolver`)
# ---------------------------------------------------------------------------


class InterShotRSIEvolver:
    """Centerpiece #2: Inter-Shot RSI Self-Evolution Engine on top of frozen `JTextFoundation`.

    Coordinates:
    - CLS Dual Memory + Online Causal Target FLS + 2-Pass Hard-Negative Mining
    - RSI Intra-Shot Warm Prior (`RSIIntraPrior`, per dimensionless `Ip`-band)
    - Bayesian J-TEXT Leaf Calibration (`JTextLeafCalibrator`, 3-Fold shot-grouped OOF)
    - Slow Pathway/Surprise Combiner (`SlowRLSCombiner`, shot-by-shot RLS + OOF refit)
    - Zero-Forgetting `PathwayPrototypeMemory` (disabled during OOF recal!)
    - Optional Tiny Bounded Monotone Residual (`BoundedResidualAdapter`, 3-Fold shot-grouped OOF)
    - RSI Self-Verification OOF Acceptance Gate (`rsi_accepted_count / rsi_rejected_count`)
    """

    def __init__(
        self,
        foundation: JTextFoundation,
        cfg: TransferConfig,
    ) -> None:
        self.foundation = foundation
        self.cfg = cfg
        self._compat_cfg = cfg.to_fast_slow_compat_cfg()

        self.memory = CLSDualMemory(self._compat_cfg)
        self.combiner = SoftCappedSlowRLSCombiner(
            self._compat_cfg, pairwise_soft_cap=float(cfg.pairwise_soft_cap)
        )
        self.warm_prior = RSIIntraPrior(foundation.ttt_state_dim, cfg)
        self.leaf_cal = JTextLeafCalibrator(cfg)
        self.proto_memory = PathwayPrototypeMemory(cfg)
        self.residual = BoundedResidualAdapter(
            foundation.pathway_cols, foundation.monotone_constraints, cfg
        )
        self.input_align = CausalSafeInputAligner(foundation.n_features, cfg)
        self.causal_target_rce: Optional[OnlineCausalNormalRCE] = None

        self.w_global: float = 0.0
        self.prior_w_global: float = 0.0

        # Strictly causal v0 (version==0) safe-only DC alignment (0 disruption labels, frozen during shot!)
        self.v0_align_enabled: bool = False
        self._v0_source_q50: float = -0.65
        self._v0_safe_peaks: List[float] = []
        self._v0_dc_shift: float = 0.0

        # Strictly shot-grouped persistent K-Fold OOF state for leak-free fold-pure RSI mining & recal
        self._oof_leaf_cals: List[JTextLeafCalibrator] = []
        self._oof_residuals: List[Optional[BoundedResidualAdapter]] = []
        self._oof_fold_map: Dict[int, int] = {}
        self._shot_fold_registry: Dict[int, int] = {}
        n_f = max(2, int(cfg.n_oof_folds))
        self._fold_d_counts: List[int] = [0] * n_f
        self._fold_n_counts: List[int] = [0] * n_f
        self._last_oof_mined_sids: Dict[int, set[int]] = {}
        self._last_oof_nested_inner_sids: Dict[int, set[int]] = {}

        self.version: int = 0
        self._shots_since_refit: int = 0
        self.rsi_accepted_count: int = 0
        self.rsi_rejected_count: int = 0
        self.last_refit_telemetry: Dict[str, Any] = {}

    def is_v0_align_active(self) -> bool:
        """True strictly during v0 (version==0) on target stream when causal v0 DC alignment is enabled."""
        return bool(
            self.v0_align_enabled
            and self.version == 0
            and self.cfg.use_jtext_core
            and self.cfg.use_slow_inter
            and self.cfg.use_v0_dc_align
        )

    def set_v0_source_q50(self, source_q50: float) -> None:
        self._v0_source_q50 = float(source_q50) if math.isfinite(source_q50) else -0.65
        self._v0_safe_peaks = []
        self._v0_dc_shift = 0.0

    def update_v0_safe_shot(self, jtext_core_logit: np.ndarray) -> float:
        """Strictly post-reveal causal v0 DC alignment using ONLY revealed safe shots (0 disruption labels!)."""
        if not self.is_v0_align_active() or len(jtext_core_logit) == 0:
            return float(self._v0_dc_shift)
        v0_sc = float(self.cfg.v0_logit_scale)
        scaled = v0_sc * np.asarray(jtext_core_logit, dtype=np.float64)
        pk = float(np.max(np.minimum(scaled[:-1], scaled[1:]))) if len(scaled) >= 2 else float(np.max(scaled))
        if math.isfinite(pk):
            self._v0_safe_peaks.append(pk)
        n_s = len(self._v0_safe_peaks)
        if n_s > 0:
            k_sh = max(1.0, float(self.cfg.v0_dc_shrink_k))
            shrink = float(n_s / (n_s + k_sh))
            target_q50 = v0_sc * self._v0_source_q50
            med_s = float(np.median(self._v0_safe_peaks))
            max_sh = max(0.0, float(self.cfg.v0_dc_max_shift))
            self._v0_dc_shift = float(np.clip(-shrink * (med_s - target_q50), -max_sh, max_sh))
        return float(self._v0_dc_shift)

    def _get_or_assign_persistent_fold(self, shot_id: int, is_disrupt: bool) -> int:
        """Assign each revealed target shot a permanent stratified OOF fold (NEVER drifts across refits!)."""
        sid = int(shot_id)
        if sid in self._shot_fold_registry:
            return self._shot_fold_registry[sid]
        n_f = max(2, int(self.cfg.n_oof_folds))
        if len(self._fold_d_counts) != n_f:
            self._fold_d_counts = [0] * n_f
            self._fold_n_counts = [0] * n_f
        counts = self._fold_d_counts if is_disrupt else self._fold_n_counts
        fk = int(np.argmin(counts))
        counts[fk] += 1
        self._shot_fold_registry[sid] = fk
        return fk

    def sync_cfg(self, cfg: TransferConfig) -> None:
        self.cfg = cfg
        self._compat_cfg = cfg.to_fast_slow_compat_cfg()
        self.memory.cfg = self._compat_cfg
        self.combiner.cfg = self._compat_cfg
        self.combiner.pairwise_soft_cap = float(cfg.pairwise_soft_cap)
        self.warm_prior.cfg = cfg
        self.leaf_cal.cfg = cfg
        self.proto_memory.cfg = cfg
        self.residual.cfg = cfg
        self.input_align.cfg = cfg

    def _record_temp_ctx_w(self, rec: ShotWitnessRecord) -> np.ndarray:
        """Retrieve cached 24-dim causal TempCtx for `rec.X_w`, with safe fallback for legacy checkpoints."""
        tc = getattr(rec, "_temp_ctx_w", None)
        if tc is not None and len(tc) == len(rec.X_w) and tc.shape[1] == N_TEMP_CTX:
            return np.asarray(tc, dtype=np.float32)
        if not self.cfg.use_jtext_core or len(rec.X_w) == 0:
            return np.zeros((len(rec.X_w), N_TEMP_CTX), dtype=np.float32)
        jt = self.foundation.predict_logits_and_leaves(self.input_align.transform(rec.X_w), need_leaves=False)
        return _fallback_temp_ctx_from_jt(jt["p_jtext"], jt["g_jtext"])

    def _record_temp_ctx_cand(self, rec: ShotWitnessRecord) -> np.ndarray:
        """Retrieve cached 24-dim causal TempCtx for `rec.X_cand`, with safe fallback."""
        assert rec.X_cand is not None
        tc = getattr(rec, "_temp_ctx_cand", None)
        if tc is not None and len(tc) == len(rec.X_cand) and tc.shape[1] == N_TEMP_CTX:
            return np.asarray(tc, dtype=np.float32)
        if not self.cfg.use_jtext_core or len(rec.X_cand) == 0:
            return np.zeros((len(rec.X_cand), N_TEMP_CTX), dtype=np.float32)
        jt = self.foundation.predict_logits_and_leaves(self.input_align.transform(rec.X_cand), need_leaves=False)
        return _fallback_temp_ctx_from_jt(jt["p_jtext"], jt["g_jtext"])

    def _assemble_batch_temp_ctx(self, n_tgt_expected: int, n_src_expected: int) -> Tuple[np.ndarray, np.ndarray]:
        """Assemble exact row-aligned 24-dim causal TempCtx arrays matching `CLSDualMemory.assemble_training_batch`."""
        mem = self.memory
        st_list = list(mem.short_term)
        st_ids = {r.shot_id for r in st_list}
        tgt_parts: List[np.ndarray] = [self._record_temp_ctx_w(rec) for rec in st_list]
        seen_t3: set[int] = set()
        for bucket in (mem.tier3_hard_fp, mem.tier3_hard_fn, mem.tier3_safe, mem.tier3_disrupt):
            for rec in bucket:
                if rec.shot_id in st_ids or rec.shot_id in seen_t3:
                    continue
                seen_t3.add(rec.shot_id)
                tgt_parts.append(self._record_temp_ctx_w(rec))
        tc_tgt = (
            np.concatenate(tgt_parts, axis=0).astype(np.float32, copy=False)
            if tgt_parts
            else np.empty((0, N_TEMP_CTX), dtype=np.float32)
        )
        if len(tc_tgt) != n_tgt_expected:
            tc_tgt = np.zeros((n_tgt_expected, N_TEMP_CTX), dtype=np.float32)

        if n_src_expected > 0 and mem.source_bank:
            src_parts = [self._record_temp_ctx_w(rec) for rec in mem.source_bank]
            tc_src = np.concatenate(src_parts, axis=0).astype(np.float32, copy=False)
            if len(tc_src) != n_src_expected:
                tc_src = np.zeros((n_src_expected, N_TEMP_CTX), dtype=np.float32)
        else:
            tc_src = np.empty((0, N_TEMP_CTX), dtype=np.float32)
        return tc_tgt, tc_src

    def score_slow_components(
        self,
        X: np.ndarray,
        *,
        leaf_cal_override: Optional[JTextLeafCalibrator] = None,
        res_override: Optional[BoundedResidualAdapter] = None,
        seg_slices: Optional[Sequence[Tuple[int, int]]] = None,
        temp_ctx_override: Optional[np.ndarray] = None,
        use_proto: bool = True,
        exclude_proto_shot_id: Optional[int] = None,
        need_shap: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate all frozen + inter-shot slow components on X with exact additivity."""
        n = len(X)
        cfg = self.cfg
        X_in = self.input_align.transform(X)
        v0_scale = 1.0
        v0_shift = 0.0

        if cfg.use_jtext_core:
            lcal = self.leaf_cal if leaf_cal_override is None else leaf_cal_override
            need_leaves = bool(cfg.use_slow_inter and cfg.use_leaf_calib and lcal.is_active())
            jt = self.foundation.predict_logits_and_leaves(X_in, need_leaves=need_leaves)
            p_jtext = jt["p_jtext"]
            g_jtext = jt["g_jtext"]
            Z_feat = jt["Z"]

            if temp_ctx_override is not None:
                temp_ctx = np.asarray(temp_ctx_override, dtype=np.float32)
            elif cfg.use_temp_ctx:
                temp_ctx = compute_causal_temp_ctx(p_jtext, g_jtext, seg_slices=seg_slices)
            else:
                temp_ctx = None

            # 1. Exact Frozen J-TEXT Core (J-TEXT trees + J-TEXT prior combiner weights, soft-capped pairwise)
            prior_core = (
                float(self.combiner.prior_bias)
                + p_jtext @ self.combiner.prior_w[:N_PATHWAYS]
            )
            r0_pos = np.maximum(p_jtext, 0.0)
            w0_pair = self.combiner.prior_w[N_PATHWAYS : N_PATHWAYS + N_PAIRWISE]
            pcap = float(cfg.pairwise_soft_cap)
            for k, (p, q) in enumerate(PAIRWISE_INDEX_PAIRS):
                prior_core = prior_core + w0_pair[k] * _soft_cap_pairwise(r0_pos[:, p], r0_pos[:, q], cap=pcap)
            jtext_core_logit = prior_core + float(self.prior_w_global) * g_jtext

            # 2. Layer 1 + Layer 2a: Bayesian J-TEXT Leaf Calibration + Slow Combiner
            if cfg.use_slow_inter and cfg.use_leaf_calib and lcal.is_active():
                p_cal, g_cal, g_leaf_pw = lcal.apply(
                    self.foundation, jt, need_global_pathway_contrib=need_shap
                )
            else:
                p_cal = p_jtext
                g_cal = g_jtext
                g_leaf_pw = np.zeros((n, N_PATHWAYS), dtype=np.float64)

            cal_core, _, _ = self.combiner.predict(p_cal, np.zeros(n, dtype=np.float64))
            jtext_cal_logit = cal_core + float(self.w_global) * g_cal

            if need_shap and self.w_global != 0.0:
                gs_jt, gb_jt = self.foundation.predict_global_pathway_shap(X_in)
                global_pathway_contrib = float(self.w_global) * (gs_jt + g_leaf_pw)
                global_bias_contrib = float(self.w_global) * (float(np.mean(gb_jt)) if n > 0 else 0.0)
            else:
                global_pathway_contrib = np.zeros((n, N_PATHWAYS), dtype=np.float64)
                global_bias_contrib = 0.0

            # Strictly causal v0 (version==0) safe-baseline DC & scale alignment (prevents v0->v1 cliff!)
            if self.is_v0_align_active() and (not lcal.is_active()):
                v0_scale = float(cfg.v0_logit_scale)
                v0_shift = float(self._v0_dc_shift)
                jtext_cal_logit = v0_scale * jtext_cal_logit + v0_shift
                global_pathway_contrib = v0_scale * global_pathway_contrib
                global_bias_contrib = v0_scale * global_bias_contrib

            inter_leaf_delta = jtext_cal_logit - jtext_core_logit
        else:
            # EAST-Only Negative Control (R0): J-TEXT Core & Leaf Calibration strictly zeroed!
            Z_feat = (X_in - self.foundation.mean_) / np.maximum(self.foundation.scale_, 0.15)
            p_cal = np.zeros((n, N_PATHWAYS), dtype=np.float64)
            g_cal = np.zeros(n, dtype=np.float64)
            jtext_core_logit = np.zeros(n, dtype=np.float64)
            inter_leaf_delta = np.zeros(n, dtype=np.float64)
            global_pathway_contrib = np.zeros((n, N_PATHWAYS), dtype=np.float64)
            global_bias_contrib = 0.0
            if temp_ctx_override is not None:
                temp_ctx = np.asarray(temp_ctx_override, dtype=np.float32)
            elif cfg.use_temp_ctx:
                temp_ctx = np.zeros((n, N_TEMP_CTX), dtype=np.float32)
            else:
                temp_ctx = None

        # 3. Layer 3: Blended Pathway-Factored Monotone EBM + 3-Horizon (+TempCtx) Bounded Residual
        res_mod = self.residual if res_override is None else res_override
        if cfg.use_slow_inter and cfg.use_residual_adapter and res_mod is not None and res_mod.is_active():
            if need_shap:
                res_delta, res_pw, res_b = res_mod.predict_pathway_shap(X_in, temp_ctx=temp_ctx)
                res_bias_contrib = float(np.mean(res_b)) if n > 0 else 0.0
            else:
                res_delta = res_mod.predict(X_in, temp_ctx=temp_ctx)
                res_pw = np.zeros((n, N_PATHWAYS), dtype=np.float64)
                res_bias_contrib = 0.0
        else:
            res_delta = np.zeros(n, dtype=np.float64)
            res_pw = np.zeros((n, N_PATHWAYS), dtype=np.float64)
            res_bias_contrib = 0.0

        # In R0 (use_jtext_core=False), include learned EAST base bias inside inter_residual_delta
        if not cfg.use_jtext_core and cfg.use_slow_inter:
            res_delta = res_delta + float(self.combiner.bias)
            res_bias_contrib = res_bias_contrib + float(self.combiner.bias)

        # Unified pre-prototype base risk logit `z_base = f_JTEXT_cal + f_res`
        z_base = jtext_core_logit + inter_leaf_delta + res_delta
        emb = self.foundation.build_state_embeddings(Z_feat, p_cal, z_base)

        # 4. Layer 2b: Zero-Forgetting Prototype Memory (disabled by default & during OOF recalibration!)
        if use_proto and cfg.use_slow_inter and cfg.use_proto_memory:
            proto_delta = self.proto_memory.score(emb, exclude_shot_id=exclude_proto_shot_id)
        else:
            proto_delta = np.zeros(n, dtype=np.float64)

        slow_total_logit = z_base + proto_delta
        return {
            "p_cal": p_cal,
            "g_cal": g_cal,
            "z_base": z_base,
            "emb": emb,
            "temp_ctx": temp_ctx,
            "jtext_core_logit": jtext_core_logit,
            "inter_leaf_delta": inter_leaf_delta,
            "inter_residual_delta": res_delta,
            "proto_delta": proto_delta,
            "slow_total_logit": slow_total_logit,
            "global_pathway_contrib": global_pathway_contrib,
            "global_bias_contrib": global_bias_contrib,
            "residual_pathway_contrib": res_pw,
            "residual_bias_contrib": res_bias_contrib,
            "v0_scale": v0_scale,
            "v0_shift": v0_shift,
        }

    def _mine_hard_negs_with_models(
        self,
        cand_records: Sequence[Tuple[ShotWitnessRecord, float]],
        *,
        leaf_cal: Optional[JTextLeafCalibrator] = None,
        res_mod: Optional[BoundedResidualAdapter] = None,
        allowed_sids: Optional[set[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Fold-pure RSI hard-negative self-mining over safe candidate excursion banks (with exact TempCtx)."""
        valid = [
            (r, float(m))
            for r, m in cand_records
            if r.X_cand is not None
            and len(r.X_cand) > 0
            and (allowed_sids is None or int(r.shot_id) in allowed_sids)
        ]
        if not valid:
            d = self.foundation.n_features
            ef = np.empty(0, dtype=np.float32)
            return (
                np.empty((0, d), dtype=np.float32),
                ef,
                np.empty(0, dtype=np.float64),
                ef,
                ef,
                np.empty(0, dtype=np.int64),
                np.empty((0, N_TEMP_CTX), dtype=np.float32),
            )

        X_cat = np.concatenate([r.X_cand for r, _ in valid], axis=0)
        TC_list = [self._record_temp_ctx_cand(r) for r, _ in valid]
        TC_cat = np.concatenate(TC_list, axis=0)
        sc_all = self.score_slow_components(
            X_cat,
            leaf_cal_override=leaf_cal,
            res_override=res_mod,
            temp_ctx_override=TC_cat if self.cfg.use_temp_ctx else None,
            use_proto=False,
            need_shap=False,
        )["slow_total_logit"]

        q_floor = float(np.clip(self.cfg.rsi_hn_q_floor, 0.0, 0.99))
        q_thr = float(np.quantile(sc_all, q_floor)) if len(sc_all) > 0 else 0.0
        k_top = max(2, int(self.cfg.hard_neg_top_k))
        hn_w = max(float(self.cfg.hard_neg_weight), 1e-6)
        rsi_boost = max(1.0, float(self.cfg.rsi_hn_weight) / hn_w)
        fp_boost = max(1.0, float(self.cfg.fp_crossing_weight) / hn_w)

        x_parts: List[np.ndarray] = []
        tc_parts: List[np.ndarray] = []
        w_parts: List[np.ndarray] = []
        sid_parts: List[np.ndarray] = []
        off = 0
        for (rec, mult), tc_rec in zip(valid, TC_list):
            assert rec.X_cand is not None
            m_len = len(rec.X_cand)
            sc_s = sc_all[off : off + m_len]
            off += m_len
            take_k = min(k_top, m_len)
            top_i = np.argsort(sc_s)[::-1][:take_k]
            x_parts.append(rec.X_cand[top_i])
            tc_parts.append(tc_rec[top_i])

            base_mass = 0.55 * hn_w * mult
            if rec.outcome_kind == "FP":
                base_mass *= fp_boost
            row_w = np.full(take_k, base_mass / take_k, dtype=np.float64)
            high_mask = sc_s[top_i] >= q_thr
            if np.any(high_mask):
                row_w[high_mask] *= rsi_boost
            w_parts.append(row_w)
            sid_parts.append(np.full(take_k, rec.shot_id, dtype=np.int64))

        X_hn = np.concatenate(x_parts, axis=0).astype(np.float32, copy=False)
        TC_hn = np.concatenate(tc_parts, axis=0).astype(np.float32, copy=False)
        n_hn = len(X_hn)
        return (
            X_hn,
            np.zeros(n_hn, dtype=np.float32),
            np.concatenate(w_parts, axis=0),
            np.full(n_hn, -1.0, dtype=np.float32),
            np.full(n_hn, -1.0, dtype=np.float32),
            np.concatenate(sid_parts, axis=0),
            TC_hn,
        )

    def _mine_two_pass_hard_negs(
        self,
        cand_records: Sequence[Tuple[ShotWitnessRecord, float]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self._mine_hard_negs_with_models(cand_records, leaf_cal=self.leaf_cal, res_mod=self.residual)

    def _eval_incumbent_oof_scores(
        self,
        X_tgt: np.ndarray,
        sids_tgt: np.ndarray,
        *,
        temp_ctx: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Score target replay rows strictly OOF using the incumbent model (for fair RSI gate)."""
        n = len(X_tgt)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        n_folds = len(self._oof_leaf_cals)
        has_oof = n_folds >= 2 and bool(self._oof_fold_map)
        if not has_oof:
            return self.score_slow_components(
                X_tgt,
                temp_ctx_override=temp_ctx if self.cfg.use_temp_ctx else None,
                use_proto=False,
                need_shap=False,
            )["slow_total_logit"]

        out = np.empty(n, dtype=np.float64)
        buckets: Dict[int, List[int]] = {}
        for i in range(n):
            sid = int(sids_tgt[i])
            fk = self._oof_fold_map.get(sid, -1)
            b = fk if (0 <= fk < n_folds) else n_folds
            buckets.setdefault(b, []).append(i)
        for b, idxs in buckets.items():
            idx_arr = np.asarray(idxs, dtype=np.int64)
            Xb = X_tgt[idx_arr]
            tc_b = temp_ctx[idx_arr] if (temp_ctx is not None and self.cfg.use_temp_ctx) else None
            if b < n_folds:
                lcal_b = self._oof_leaf_cals[b]
                res_b = self._oof_residuals[b] if b < len(self._oof_residuals) else None
                out[idx_arr] = self.score_slow_components(
                    Xb,
                    leaf_cal_override=lcal_b,
                    res_override=res_b,
                    temp_ctx_override=tc_b,
                    use_proto=False,
                    need_shap=False,
                )["slow_total_logit"]
            else:
                out[idx_arr] = self.score_slow_components(
                    Xb,
                    temp_ctx_override=tc_b,
                    use_proto=False,
                    need_shap=False,
                )["slow_total_logit"]
        return out

    def consolidated_rsi_evolve(self, *, current_rank: int) -> Dict[str, Any]:
        """Run 3-Fold shot-grouped OOF RSI evolution with log-capacity scaling & fold-pure self-mining."""
        cfg = self.cfg
        batch = self.memory.assemble_training_batch(
            current_rank=current_rank, use_scoral=False, use_zhong=False
        )
        X_tgt = batch["X_tgt"]
        y_tgt = batch["y_tgt"]
        w_tgt = batch["w_tgt"]
        lead_tgt = batch["lead_tgt"]
        fls_tgt = batch["fls_tgt"]
        sids_tgt = batch["sids_tgt"]
        cand_recs = batch["cand_safe_records"]
        n_d = int(batch["n_tgt_d_shots"])
        n_n = int(batch["n_tgt_n_shots"])
        min_cls = min(n_d, n_n)

        if len(X_tgt) < 16 or len(np.unique((y_tgt >= 0.5).astype(np.int32))) < 2:
            return {"refit_happened": False}

        # Pillar 1: Smooth Log-Capacity RSI Scaling driven strictly by revealed target shot count N
        cap = rsi_capacity_schedule(self.memory.n_target_total, cfg)

        # Build strictly shot-grouped PERSISTENT stratified K-Fold map (NEVER drifts across refits!)
        tgt_unique_sids = sorted({int(s) for s in sids_tgt if int(s) >= 0})
        d_sids: List[int] = []
        n_sids: List[int] = []
        for sid_u in tgt_unique_sids:
            m_s = sids_tgt == sid_u
            is_d_u = bool(np.any(y_tgt[m_s] >= 0.5))
            (d_sids if is_d_u else n_sids).append(sid_u)
            self._get_or_assign_persistent_fold(sid_u, is_d_u)

        eff_folds = max(2, min(max(2, int(cfg.n_oof_folds)), len(d_sids), len(n_sids)))
        fold_map: Dict[int, int] = {
            sid_u: int(self._shot_fold_registry[sid_u] % eff_folds) for sid_u in tgt_unique_sids
        }

        X_tgt_in = self.input_align.transform(X_tgt)
        jt_tgt = (
            self.foundation.predict_logits_and_leaves(X_tgt_in, need_leaves=True)
            if cfg.use_jtext_core
            else None
        )

        # --- Step 1: Candidate Bayesian J-TEXT Leaf Calibration (Full + Strictly Fold-Pure 3-Fold OOF!) ---
        # Assemble exact row-aligned 24-dim causal TempCtx for target & source anchor batches
        n_src_expected = int(np.sum(batch["shot_ids"] < 0)) if len(batch["X"]) > len(X_tgt) else 0
        TC_tgt, TC_src_r = (
            self._assemble_batch_temp_ctx(len(X_tgt), n_src_expected)
            if cfg.use_temp_ctx
            else (
                np.empty((len(X_tgt), 0), dtype=np.float32),
                np.empty((n_src_expected, 0), dtype=np.float32),
            )
        )

        # Mine full hard-negs for cand_leaf_full using incumbent full model
        if cfg.use_two_pass_hard_neg and cand_recs:
            X_hn_lf, y_hn_lf, w_hn_lf, l_hn_lf, f_hn_lf, sid_hn_lf, _ = self._mine_hard_negs_with_models(
                cand_recs, leaf_cal=self.leaf_cal, res_mod=self.residual, allowed_sids=None
            )
        else:
            X_hn_lf = np.empty((0, self.foundation.n_features), dtype=np.float32)
            y_hn_lf = l_hn_lf = f_hn_lf = np.empty(0, dtype=np.float32)
            w_hn_lf = np.empty(0, dtype=np.float64)
            sid_hn_lf = np.empty(0, dtype=np.int64)

        X_fit_lf = np.concatenate([X_tgt, X_hn_lf], axis=0) if len(X_hn_lf) > 0 else X_tgt
        y_fit_lf = np.concatenate([y_tgt, y_hn_lf], axis=0) if len(X_hn_lf) > 0 else y_tgt
        w_fit_lf = (
            _balance_binary_weights(y_fit_lf, np.concatenate([w_tgt, w_hn_lf], axis=0))
            if len(X_hn_lf) > 0
            else w_tgt
        )
        lead_fit_lf = np.concatenate([lead_tgt, l_hn_lf], axis=0) if len(X_hn_lf) > 0 else lead_tgt
        fls_fit_lf = np.concatenate([fls_tgt, f_hn_lf], axis=0) if len(X_hn_lf) > 0 else fls_tgt

        cand_leaf_full = JTextLeafCalibrator(cfg)
        cand_oof_leafs: List[JTextLeafCalibrator] = []
        oof_p_cal_tgt = np.zeros((len(X_tgt), N_PATHWAYS), dtype=np.float64)
        oof_g_cal_tgt = np.zeros(len(X_tgt), dtype=np.float64)

        if cfg.use_jtext_core:
            assert jt_tgt is not None
            if cfg.use_leaf_calib:
                jt_fit_lf = (
                    self.foundation.predict_logits_and_leaves(self.input_align.transform(X_fit_lf), need_leaves=True)
                    if len(X_hn_lf) > 0
                    else jt_tgt
                )
                cand_leaf_full.fit_from_cached_jtext(
                    self.foundation,
                    jt_fit_lf,
                    y_fit_lf,
                    w_fit_lf,
                    lead_ms=lead_fit_lf,
                    fls_ms=fls_fit_lf,
                    min_cls_shots=min_cls,
                    leaf_lambda_override=cap["leaf_lambda"],
                )
            for fold in range(eff_folds):
                tr_tgt_mask = np.array([fold_map.get(int(s), -1) != fold for s in sids_tgt], dtype=bool)
                va_tgt_mask = np.array([fold_map.get(int(s), -1) == fold for s in sids_tgt], dtype=bool)
                allowed_k = {s for s in tgt_unique_sids if fold_map[s] != fold}

                lcal_k = JTextLeafCalibrator(cfg)
                if (
                    cfg.use_leaf_calib
                    and int(np.sum(tr_tgt_mask)) >= 12
                    and len(np.unique((y_tgt[tr_tgt_mask] >= 0.5).astype(np.int32))) >= 2
                ):
                    inc_leaf_k = self._oof_leaf_cals[fold] if fold < len(self._oof_leaf_cals) else JTextLeafCalibrator(cfg)
                    inc_res_k = self._oof_residuals[fold] if fold < len(self._oof_residuals) else None
                    if cfg.use_two_pass_hard_neg and cand_recs:
                        X_hn_k, y_hn_k, w_hn_k, l_hn_k, f_hn_k, _, _ = self._mine_hard_negs_with_models(
                            cand_recs, leaf_cal=inc_leaf_k, res_mod=inc_res_k, allowed_sids=allowed_k
                        )
                    else:
                        X_hn_k = np.empty((0, self.foundation.n_features), dtype=np.float32)
                        y_hn_k = l_hn_k = f_hn_k = np.empty(0, dtype=np.float32)
                        w_hn_k = np.empty(0, dtype=np.float64)

                    if len(X_hn_k) > 0:
                        jt_hn_k = self.foundation.predict_logits_and_leaves(
                            self.input_align.transform(X_hn_k), need_leaves=True
                        )
                        jt_sub = {
                            "p_jtext": np.concatenate([jt_tgt["p_jtext"][tr_tgt_mask], jt_hn_k["p_jtext"]], axis=0),
                            "g_jtext": np.concatenate([jt_tgt["g_jtext"][tr_tgt_mask], jt_hn_k["g_jtext"]], axis=0),
                            "g_heads": {
                                k: np.concatenate([v[tr_tgt_mask], jt_hn_k["g_heads"][k]], axis=0)
                                for k, v in jt_tgt["g_heads"].items()
                            },
                            "leaves_p": [
                                np.concatenate([jt_tgt["leaves_p"][p][tr_tgt_mask], jt_hn_k["leaves_p"][p]], axis=0)
                                for p in range(len(jt_tgt["leaves_p"]))
                            ],
                            "leaves_g": {
                                k: np.concatenate([v[tr_tgt_mask], jt_hn_k["leaves_g"][k]], axis=0)
                                for k, v in jt_tgt["leaves_g"].items()
                            },
                        }
                        y_sub = np.concatenate([y_tgt[tr_tgt_mask], y_hn_k], axis=0)
                        w_sub = _balance_binary_weights(y_sub, np.concatenate([w_tgt[tr_tgt_mask], w_hn_k], axis=0))
                        l_sub = np.concatenate([lead_tgt[tr_tgt_mask], l_hn_k], axis=0)
                        f_sub = np.concatenate([fls_tgt[tr_tgt_mask], f_hn_k], axis=0)
                    else:
                        jt_sub = {
                            "p_jtext": jt_tgt["p_jtext"][tr_tgt_mask],
                            "g_jtext": jt_tgt["g_jtext"][tr_tgt_mask],
                            "g_heads": {k: v[tr_tgt_mask] for k, v in jt_tgt["g_heads"].items()},
                            "leaves_p": [lp[tr_tgt_mask] for lp in jt_tgt["leaves_p"]],
                            "leaves_g": {k: v[tr_tgt_mask] for k, v in jt_tgt["leaves_g"].items()},
                        }
                        y_sub = y_tgt[tr_tgt_mask]
                        w_sub = w_tgt[tr_tgt_mask]
                        l_sub = lead_tgt[tr_tgt_mask]
                        f_sub = fls_tgt[tr_tgt_mask]

                    # Exact alpha_oof == alpha_full: pass shared min_cls so OOF leaf magnitude matches live!
                    lcal_k.fit_from_cached_jtext(
                        self.foundation,
                        jt_sub,
                        y_sub,
                        w_sub,
                        lead_ms=l_sub,
                        fls_ms=f_sub,
                        min_cls_shots=min_cls,
                        leaf_lambda_override=cap["leaf_lambda"],
                    )
                cand_oof_leafs.append(lcal_k)

                if np.any(va_tgt_mask):
                    jt_va = {
                        "p_jtext": jt_tgt["p_jtext"][va_tgt_mask],
                        "g_jtext": jt_tgt["g_jtext"][va_tgt_mask],
                        "g_heads": {k: v[va_tgt_mask] for k, v in jt_tgt["g_heads"].items()},
                        "leaves_p": [lp[va_tgt_mask] for lp in jt_tgt["leaves_p"]],
                        "leaves_g": {k: v[va_tgt_mask] for k, v in jt_tgt["leaves_g"].items()},
                    }
                    pc_va, gc_va, _ = lcal_k.apply(self.foundation, jt_va)
                    oof_p_cal_tgt[va_tgt_mask] = pc_va
                    oof_g_cal_tgt[va_tgt_mask] = gc_va
        else:
            cand_oof_leafs = [JTextLeafCalibrator(cfg) for _ in range(eff_folds)]

        # --- Step 2: Candidate Slow Combiner Re-Calibration strictly on 3-Fold OOF Calibrated Logits ---
        pcap = float(cfg.pairwise_soft_cap)
        if cfg.use_jtext_core:
            phi_oof = _build_transfer_combiner_features(
                oof_p_cal_tgt, np.zeros(len(X_tgt), dtype=np.float64), pairwise_soft_cap=pcap
            )
            min_wg = float(cfg.jtext_global_min_weight) if cfg.use_global_interaction else 0.0
            max_wg = float(cfg.jtext_global_max_weight) if cfg.use_global_interaction else 0.0
            b_cand, w_cand, wg_cand = self.combiner.fit_offline_logistic_with_global(
                phi_oof,
                y_tgt,
                w_tgt,
                g_logit=oof_g_cal_tgt if max_wg > 0.0 else None,
                min_w_global=min_wg,
                max_w_global=max_wg,
                l2_reg=2.5,
                anchor_bias=self.combiner.prior_bias,
                anchor_w=self.combiner.prior_w,
                anchor_w_global=self.prior_w_global,
                anchor_strength=0.18,
            )
            w_cand[-1] = float(np.clip(self.combiner.w[-1], 0.15, cfg.rls_max_ood_w))
        else:
            # EAST-Only R0: calibrate scalar base bias only
            pos_rate = float(np.clip(np.average((y_tgt >= 0.5).astype(np.float64), weights=w_tgt), 0.05, 0.95))
            b_cand = float(math.log(pos_rate / (1.0 - pos_rate)))
            w_cand = self.combiner.w.copy()
            wg_cand = 0.0

        def _comb_score(p_mat: np.ndarray, g_vec: np.ndarray, b_v: float, w_v: np.ndarray, wg_v: float) -> np.ndarray:
            if not cfg.use_jtext_core:
                return np.full(len(p_mat), float(b_v), dtype=np.float64)
            r_pos = np.maximum(p_mat, 0.0)
            tot = np.full(len(p_mat), float(b_v), dtype=np.float64) + p_mat @ w_v[:N_PATHWAYS]
            wpair = w_v[N_PATHWAYS : N_PATHWAYS + N_PAIRWISE]
            for k, (p, q) in enumerate(PAIRWISE_INDEX_PAIRS):
                tot += wpair[k] * _soft_cap_pairwise(r_pos[:, p], r_pos[:, q], cap=pcap)
            if wg_v != 0.0:
                tot += float(wg_v) * g_vec
            return tot

        init_tgt_oof = _comb_score(oof_p_cal_tgt, oof_g_cal_tgt, b_cand, w_cand, wg_cand)

        # --- Step 3: Asymmetric Log-Capacity 3-Horizon Bounded Residual (Full + Nested-OOF Fold-Pure!) ---
        cand_res_full: Optional[BoundedResidualAdapter] = None
        cand_oof_res: List[Optional[BoundedResidualAdapter]] = [None] * eff_folds
        oof_res_tgt = np.zeros(len(X_tgt), dtype=np.float64)
        self._last_oof_mined_sids = {f: set() for f in range(eff_folds)}
        self._last_oof_nested_inner_sids = {f: set() for f in range(eff_folds)}

        if cfg.use_residual_adapter:
            res_cap_kw = dict(
                n_estimators=cap["n_res_trees"],
                max_depth=cap["max_depth"],
                num_leaves=cap["num_leaves"],
                reg_lambda=cap["res_reg_lambda"],
                max_res_logit=cap["max_res_logit"],
                max_res_neg_logit=cap["max_res_neg_logit"],
            )

            # Prepare decayed source replay anchor ONCE (shared read-only across full & folds)
            src_frac = float(np.clip(cap["res_source_replay_frac"], 0.0, 0.50))
            has_src_replay = False
            X_src_r = np.empty((0, self.foundation.n_features), dtype=np.float32)
            y_src_r = l_src_r = f_src_r = np.empty(0, dtype=np.float32)
            w_src_unit = np.empty(0, dtype=np.float64)
            init_src_r = np.empty(0, dtype=np.float64)
            if src_frac > 0.0 and cfg.use_jtext_core and len(batch["X"]) > len(X_tgt):
                src_mask = batch["shot_ids"] < 0
                if int(np.sum(src_mask)) >= 16:
                    has_src_replay = True
                    X_src_r = self.input_align.transform(batch["X"][src_mask])
                    y_src_r = batch["y"][src_mask]
                    w_src_raw = _balance_binary_weights(y_src_r, batch["w"][src_mask])
                    w_src_unit = w_src_raw / max(float(np.sum(w_src_raw)), 1e-6)
                    l_src_r = batch["lead_ms"][src_mask]
                    f_src_r = batch["fls_ms"][src_mask]
                    jt_src = self.foundation.predict_logits_and_leaves(X_src_r, need_leaves=False)
                    init_src_r = _comb_score(jt_src["p_jtext"], jt_src["g_jtext"], b_cand, w_cand, wg_cand)

            # 3a. Full residual: RSI hard-neg self-mining using updated (cand_leaf_full, incumbent residual)
            if cfg.use_two_pass_hard_neg and cand_recs:
                X_hn_rf, y_hn_rf, w_hn_rf, l_hn_rf, f_hn_rf, sid_hn_rf, TC_hn_rf = self._mine_hard_negs_with_models(
                    cand_recs, leaf_cal=cand_leaf_full, res_mod=self.residual, allowed_sids=None
                )
            else:
                X_hn_rf = np.empty((0, self.foundation.n_features), dtype=np.float32)
                y_hn_rf = l_hn_rf = f_hn_rf = np.empty(0, dtype=np.float32)
                w_hn_rf = np.empty(0, dtype=np.float64)
                sid_hn_rf = np.empty(0, dtype=np.int64)
                TC_hn_rf = np.empty((0, N_TEMP_CTX), dtype=np.float32)

            if len(X_hn_rf) > 0:
                X_hn_rf_in = self.input_align.transform(X_hn_rf)
                if cfg.use_jtext_core:
                    jt_hn_rf = self.foundation.predict_logits_and_leaves(X_hn_rf_in, need_leaves=True)
                    pc_hn_rf = np.empty((len(X_hn_rf), N_PATHWAYS), dtype=np.float64)
                    gc_hn_rf = np.empty(len(X_hn_rf), dtype=np.float64)
                    for f_i in range(eff_folds):
                        m_fi = np.array([fold_map.get(int(s), -1) == f_i for s in sid_hn_rf], dtype=bool)
                        if not np.any(m_fi):
                            continue
                        jt_fi = {
                            "p_jtext": jt_hn_rf["p_jtext"][m_fi],
                            "g_jtext": jt_hn_rf["g_jtext"][m_fi],
                            "g_heads": {k: v[m_fi] for k, v in jt_hn_rf["g_heads"].items()},
                            "leaves_p": [lp[m_fi] for lp in jt_hn_rf["leaves_p"]],
                            "leaves_g": {k: v[m_fi] for k, v in jt_hn_rf["leaves_g"].items()},
                        }
                        pc_fi, gc_fi, _ = cand_oof_leafs[f_i].apply(self.foundation, jt_fi)
                        pc_hn_rf[m_fi] = pc_fi
                        gc_hn_rf[m_fi] = gc_fi
                    m_un = np.array([int(s) not in fold_map for s in sid_hn_rf], dtype=bool)
                    if np.any(m_un):
                        jt_un = {
                            "p_jtext": jt_hn_rf["p_jtext"][m_un],
                            "g_jtext": jt_hn_rf["g_jtext"][m_un],
                            "g_heads": {k: v[m_un] for k, v in jt_hn_rf["g_heads"].items()},
                            "leaves_p": [lp[m_un] for lp in jt_hn_rf["leaves_p"]],
                            "leaves_g": {k: v[m_un] for k, v in jt_hn_rf["leaves_g"].items()},
                        }
                        pc_un, gc_un, _ = cand_leaf_full.apply(self.foundation, jt_un)
                        pc_hn_rf[m_un] = pc_un
                        gc_hn_rf[m_un] = gc_un
                    init_hn_rf = _comb_score(pc_hn_rf, gc_hn_rf, b_cand, w_cand, wg_cand)
                else:
                    init_hn_rf = np.full(len(X_hn_rf), float(b_cand), dtype=np.float64)

                X_rf = np.concatenate([X_tgt_in, X_hn_rf_in], axis=0)
                y_rf = np.concatenate([y_tgt, y_hn_rf], axis=0)
                w_rf = _balance_binary_weights(y_rf, np.concatenate([w_tgt, w_hn_rf], axis=0))
                l_rf = np.concatenate([lead_tgt, l_hn_rf], axis=0)
                f_rf = np.concatenate([fls_tgt, f_hn_rf], axis=0)
                init_rf = np.concatenate([init_tgt_oof, init_hn_rf], axis=0)
                TC_rf = np.concatenate([TC_tgt, TC_hn_rf], axis=0) if cfg.use_temp_ctx else None
            else:
                X_rf, y_rf, w_rf, l_rf, f_rf, init_rf = X_tgt_in, y_tgt, w_tgt, lead_tgt, fls_tgt, init_tgt_oof
                TC_rf = TC_tgt if cfg.use_temp_ctx else None

            if has_src_replay:
                tgt_mass_rf = max(float(np.sum(w_rf)), 1.0)
                w_src_rf = w_src_unit * (src_frac * tgt_mass_rf)
                X_rf_fit = np.concatenate([X_rf, X_src_r], axis=0)
                y_rf_fit = np.concatenate([y_rf, y_src_r], axis=0)
                w_rf_fit = np.concatenate([w_rf, w_src_rf], axis=0)
                l_rf_fit = np.concatenate([l_rf, l_src_r], axis=0)
                f_rf_fit = np.concatenate([f_rf, f_src_r], axis=0)
                init_rf_fit = np.concatenate([init_rf, init_src_r], axis=0)
                TC_rf_fit = (
                    np.concatenate([TC_rf, TC_src_r], axis=0)
                    if (cfg.use_temp_ctx and TC_rf is not None)
                    else None
                )
            else:
                X_rf_fit, y_rf_fit, w_rf_fit, l_rf_fit, f_rf_fit, init_rf_fit = X_rf, y_rf, w_rf, l_rf, f_rf, init_rf
                TC_rf_fit = TC_rf

            cand_res_full = BoundedResidualAdapter(
                self.foundation.pathway_cols, self.foundation.monotone_constraints, cfg
            ).fit(
                X_rf_fit,
                y_rf_fit,
                w_rf_fit,
                init_rf_fit,
                min_cls_shots=min_cls,
                lead_ms=l_rf_fit,
                fls_ms=f_rf_fit,
                temp_ctx=TC_rf_fit,
                seed_offset=10 * self.version,
                **res_cap_kw,
            )

            # 3b. Strictly Fold-Pure 3-Fold OOF Residuals with Nested 2-Fold OOF `lcal_k`
            #     (ZERO outer-fold leakage AND ZERO in-sample leaf gradient starvation!)
            for fold in range(eff_folds):
                tr_tgt_mask = np.array([fold_map.get(int(s), -1) != fold for s in sids_tgt], dtype=bool)
                va_tgt_mask = np.array([fold_map.get(int(s), -1) == fold for s in sids_tgt], dtype=bool)
                if int(np.sum(tr_tgt_mask)) < 16 or len(np.unique((y_tgt[tr_tgt_mask] >= 0.5).astype(np.int32))) < 2:
                    continue

                allowed_k = {s for s in tgt_unique_sids if fold_map[s] != fold}
                lcal_k = cand_oof_leafs[fold]
                inc_res_k = self._oof_residuals[fold] if fold < len(self._oof_residuals) else None

                # Build deterministic stratified inner 2-fold split strictly INSIDE allowed_k!
                d_allow = sorted(s for s in d_sids if s in allowed_k)
                n_allow = sorted(s for s in n_sids if s in allowed_k)
                inner_map: Dict[int, int] = {}
                for ii, s_u in enumerate(d_allow):
                    inner_map[s_u] = ii % 2
                for ii, s_u in enumerate(n_allow):
                    inner_map[s_u] = ii % 2
                self._last_oof_nested_inner_sids[fold] = set(inner_map.keys())

                inner_lcals: List[JTextLeafCalibrator] = [JTextLeafCalibrator(cfg), JTextLeafCalibrator(cfg)]
                if cfg.use_jtext_core:
                    assert jt_tgt is not None
                    tr_sids_arr = sids_tgt[tr_tgt_mask]
                    n_tr_k = len(tr_sids_arr)
                    pc_tr_k = np.empty((n_tr_k, N_PATHWAYS), dtype=np.float64)
                    gc_tr_k = np.empty(n_tr_k, dtype=np.float64)
                    if cfg.use_leaf_calib and len(d_allow) >= 2 and len(n_allow) >= 2:
                        for inf in (0, 1):
                            in_tr = tr_tgt_mask & np.array(
                                [inner_map.get(int(s), -1) != inf for s in sids_tgt], dtype=bool
                            )
                            in_va_local = np.array([inner_map.get(int(s), -1) == inf for s in tr_sids_arr], dtype=bool)
                            if (
                                int(np.sum(in_tr)) >= 12
                                and len(np.unique((y_tgt[in_tr] >= 0.5).astype(np.int32))) >= 2
                            ):
                                jt_in_tr = {
                                    "p_jtext": jt_tgt["p_jtext"][in_tr],
                                    "g_jtext": jt_tgt["g_jtext"][in_tr],
                                    "g_heads": {k: v[in_tr] for k, v in jt_tgt["g_heads"].items()},
                                    "leaves_p": [lp[in_tr] for lp in jt_tgt["leaves_p"]],
                                    "leaves_g": {k: v[in_tr] for k, v in jt_tgt["leaves_g"].items()},
                                }
                                inner_lcals[inf].fit_from_cached_jtext(
                                    self.foundation,
                                    jt_in_tr,
                                    y_tgt[in_tr],
                                    w_tgt[in_tr],
                                    lead_ms=lead_tgt[in_tr],
                                    fls_ms=fls_tgt[in_tr],
                                    min_cls_shots=min_cls,
                                    leaf_lambda_override=cap["leaf_lambda"],
                                )
                            if np.any(in_va_local):
                                va_global = np.flatnonzero(tr_tgt_mask)[in_va_local]
                                jt_in_va = {
                                    "p_jtext": jt_tgt["p_jtext"][va_global],
                                    "g_jtext": jt_tgt["g_jtext"][va_global],
                                    "g_heads": {k: v[va_global] for k, v in jt_tgt["g_heads"].items()},
                                    "leaves_p": [lp[va_global] for lp in jt_tgt["leaves_p"]],
                                    "leaves_g": {k: v[va_global] for k, v in jt_tgt["leaves_g"].items()},
                                }
                                pc_iv, gc_iv, _ = inner_lcals[inf].apply(self.foundation, jt_in_va)
                                pc_tr_k[in_va_local] = pc_iv
                                gc_tr_k[in_va_local] = gc_iv
                    else:
                        # Fallback to raw frozen J-TEXT (zero in-sample leaf leakage!)
                        pc_tr_k = jt_tgt["p_jtext"][tr_tgt_mask]
                        gc_tr_k = jt_tgt["g_jtext"][tr_tgt_mask]
                    init_tr_k = _comb_score(pc_tr_k, gc_tr_k, b_cand, w_cand, wg_cand)
                else:
                    init_tr_k = np.full(int(np.sum(tr_tgt_mask)), float(b_cand), dtype=np.float64)

                # Fold-pure hard-negative self-mining strictly on allowed_k with (lcal_k, inc_res_k)!
                if cfg.use_two_pass_hard_neg and cand_recs:
                    X_hn_rk, y_hn_rk, w_hn_rk, l_hn_rk, f_hn_rk, sid_hn_rk, TC_hn_rk = self._mine_hard_negs_with_models(
                        cand_recs, leaf_cal=lcal_k, res_mod=inc_res_k, allowed_sids=allowed_k
                    )
                else:
                    X_hn_rk = np.empty((0, self.foundation.n_features), dtype=np.float32)
                    y_hn_rk = l_hn_rk = f_hn_rk = np.empty(0, dtype=np.float32)
                    w_hn_rk = np.empty(0, dtype=np.float64)
                    sid_hn_rk = np.empty(0, dtype=np.int64)
                    TC_hn_rk = np.empty((0, N_TEMP_CTX), dtype=np.float32)

                self._last_oof_mined_sids[fold] = {int(s) for s in sid_hn_rk}

                if len(X_hn_rk) > 0:
                    X_hn_rk_in = self.input_align.transform(X_hn_rk)
                    if cfg.use_jtext_core:
                        jt_hn_rk = self.foundation.predict_logits_and_leaves(X_hn_rk_in, need_leaves=True)
                        pc_hn_rk = jt_hn_rk["p_jtext"].copy()
                        gc_hn_rk = jt_hn_rk["g_jtext"].copy()
                        if cfg.use_leaf_calib and len(d_allow) >= 2 and len(n_allow) >= 2:
                            for inf in (0, 1):
                                m_inf = np.array([inner_map.get(int(s), -1) == inf for s in sid_hn_rk], dtype=bool)
                                if not np.any(m_inf):
                                    continue
                                jt_inf = {
                                    "p_jtext": jt_hn_rk["p_jtext"][m_inf],
                                    "g_jtext": jt_hn_rk["g_jtext"][m_inf],
                                    "g_heads": {k: v[m_inf] for k, v in jt_hn_rk["g_heads"].items()},
                                    "leaves_p": [lp[m_inf] for lp in jt_hn_rk["leaves_p"]],
                                    "leaves_g": {k: v[m_inf] for k, v in jt_hn_rk["leaves_g"].items()},
                                }
                                pc_i, gc_i, _ = inner_lcals[inf].apply(self.foundation, jt_inf)
                                pc_hn_rk[m_inf] = pc_i
                                gc_hn_rk[m_inf] = gc_i
                        init_hn_rk = _comb_score(pc_hn_rk, gc_hn_rk, b_cand, w_cand, wg_cand)
                    else:
                        init_hn_rk = np.full(len(X_hn_rk), float(b_cand), dtype=np.float64)
                    X_k = np.concatenate([X_tgt_in[tr_tgt_mask], X_hn_rk_in], axis=0)
                    y_k = np.concatenate([y_tgt[tr_tgt_mask], y_hn_rk], axis=0)
                    w_k = _balance_binary_weights(y_k, np.concatenate([w_tgt[tr_tgt_mask], w_hn_rk], axis=0))
                    l_k = np.concatenate([lead_tgt[tr_tgt_mask], l_hn_rk], axis=0)
                    f_k = np.concatenate([fls_tgt[tr_tgt_mask], f_hn_rk], axis=0)
                    init_k = np.concatenate([init_tr_k, init_hn_rk], axis=0)
                    TC_k = np.concatenate([TC_tgt[tr_tgt_mask], TC_hn_rk], axis=0) if cfg.use_temp_ctx else None
                else:
                    X_k = X_tgt_in[tr_tgt_mask]
                    y_k = y_tgt[tr_tgt_mask]
                    w_k = w_tgt[tr_tgt_mask]
                    l_k = lead_tgt[tr_tgt_mask]
                    f_k = fls_tgt[tr_tgt_mask]
                    init_k = init_tr_k
                    TC_k = TC_tgt[tr_tgt_mask] if cfg.use_temp_ctx else None

                if has_src_replay:
                    tgt_mass_k = max(float(np.sum(w_k)), 1.0)
                    w_src_k = w_src_unit * (src_frac * tgt_mass_k)
                    X_k = np.concatenate([X_k, X_src_r], axis=0)
                    y_k = np.concatenate([y_k, y_src_r], axis=0)
                    w_k = np.concatenate([w_k, w_src_k], axis=0)
                    l_k = np.concatenate([l_k, l_src_r], axis=0)
                    f_k = np.concatenate([f_k, f_src_r], axis=0)
                    init_k = np.concatenate([init_k, init_src_r], axis=0)
                    if cfg.use_temp_ctx and TC_k is not None:
                        TC_k = np.concatenate([TC_k, TC_src_r], axis=0)

                # Exact alpha_oof == alpha_full: pass shared min_cls!
                res_k = BoundedResidualAdapter(
                    self.foundation.pathway_cols, self.foundation.monotone_constraints, cfg
                ).fit(
                    X_k,
                    y_k,
                    w_k,
                    init_k,
                    min_cls_shots=min_cls,
                    lead_ms=l_k,
                    fls_ms=f_k,
                    temp_ctx=TC_k,
                    seed_offset=100 + 10 * self.version + fold,
                    **res_cap_kw,
                )
                cand_oof_res[fold] = res_k
                if np.any(va_tgt_mask):
                    tc_va = TC_tgt[va_tgt_mask] if cfg.use_temp_ctx else None
                    oof_res_tgt[va_tgt_mask] = res_k.predict(X_tgt_in[va_tgt_mask], temp_ctx=tc_va)

        # --- Step 4: Noise-Tolerant RSI Self-Verification OOF Acceptance Gate ---
        s_oof_cand = init_tgt_oof + oof_res_tgt
        y_bin_t = (y_tgt >= 0.5).astype(np.int32)
        cand_oof_auc = float(roc_auc_score(y_bin_t, s_oof_cand))
        cand_oof_p10 = _compute_pauc_norm(y_bin_t, s_oof_cand, max_fpr=0.10)
        cand_utility = 0.60 * cand_oof_auc + 0.40 * cand_oof_p10

        s_oof_prev = self._eval_incumbent_oof_scores(
            X_tgt, sids_tgt, temp_ctx=TC_tgt if cfg.use_temp_ctx else None
        )
        prev_oof_auc = float(roc_auc_score(y_bin_t, s_oof_prev))
        prev_oof_p10 = _compute_pauc_norm(y_bin_t, s_oof_prev, max_fpr=0.10)
        prev_utility = 0.60 * prev_oof_auc + 0.40 * prev_oof_p10

        # In-sample vs OOF overfit telemetry for candidate
        if cfg.use_jtext_core:
            assert jt_tgt is not None
            pc_tr, gc_tr, _ = cand_leaf_full.apply(self.foundation, jt_tgt)
        else:
            pc_tr = np.zeros((len(X_tgt), N_PATHWAYS), dtype=np.float64)
            gc_tr = np.zeros(len(X_tgt), dtype=np.float64)
        s_tr_cand = _comb_score(pc_tr, gc_tr, b_cand, w_cand, wg_cand) + (
            cand_res_full.predict(X_tgt_in, temp_ctx=TC_tgt if cfg.use_temp_ctx else None)
            if cand_res_full is not None
            else 0.0
        )
        train_auc = float(roc_auc_score(y_bin_t, s_tr_cand))
        auc_gap = float(train_auc - cand_oof_auc)

        tol = float(cfg.rsi_gate_tol)
        gate_accepted = True
        if cfg.use_rsi_accept_gate and self.version > 0:
            if cand_utility < prev_utility - tol:
                gate_accepted = False

        if gate_accepted:
            self.leaf_cal = cand_leaf_full
            self._oof_leaf_cals = cand_oof_leafs
            if cand_res_full is not None:
                self.residual = cand_res_full
            self._oof_residuals = cand_oof_res
            self._oof_fold_map = fold_map
            self.combiner.bias = b_cand
            self.combiner.w = w_cand
            self.w_global = float(wg_cand)
            self.combiner.P = np.eye(N_COMBINER_WEIGHTS + 1, dtype=np.float64) * 0.25
            self.rsi_accepted_count += 1

            # Update unified `z_base` quiet safe reference strictly from OOF safe rows (zero leakage!)
            safe_oof_scores = s_oof_cand[y_bin_t == 0]
            if len(safe_oof_scores) >= 8:
                mu_z_oof = float(np.median(safe_oof_scores))
                mad_z_oof = float(1.4826 * np.median(np.abs(safe_oof_scores - mu_z_oof)))
                self.warm_prior.set_oof_z_reference(mu_z_oof, max(mad_z_oof, 0.30), n_n)
        else:
            # Soft-damped update if within 3*tol, otherwise strict rejection keeping incumbent!
            if cand_utility >= prev_utility - 3.0 * tol and len(self._oof_leaf_cals) == len(cand_oof_leafs):
                da = float(np.clip(cfg.rsi_damp_alpha, 0.10, 0.50))
                self.leaf_cal = self.leaf_cal.blend_with(cand_leaf_full, da)
                self._oof_leaf_cals = [
                    inc.blend_with(cnd, da) for inc, cnd in zip(self._oof_leaf_cals, cand_oof_leafs)
                ]
                self.combiner.bias = (1.0 - da) * self.combiner.bias + da * b_cand
                self.combiner.w = (1.0 - da) * self.combiner.w + da * w_cand
                self.w_global = (1.0 - da) * self.w_global + da * float(wg_cand)
                self._oof_fold_map = fold_map
            self.rsi_rejected_count += 1

        self.version += 1
        self.last_refit_telemetry = {
            "version": int(self.version),
            "n_oof_folds": int(eff_folds),
            "n_tgt_d": int(n_d),
            "n_tgt_n": int(n_n),
            "train_auc": float(train_auc),
            "oof_auc": float(cand_oof_auc),
            "oof_pauc10": float(cand_oof_p10),
            "train_vs_oof_auc_gap": float(auc_gap),
            "rsi_gate_accepted": bool(gate_accepted),
            "rsi_cand_utility": float(cand_utility),
            "rsi_prev_utility": float(prev_utility),
            "rsi_accepted_count": int(self.rsi_accepted_count),
            "rsi_rejected_count": int(self.rsi_rejected_count),
            "leaf_calibrated_frac": float(self.leaf_cal.calibrated_leaf_frac),
            "residual_active_alpha": float(self.residual.alpha if self.residual.is_active() else 0.0),
            "rsi_cap_s": float(cap["s"]),
            "res_n_trees_eff": int(cap["n_res_trees"]),
            "res_max_depth_eff": int(cap["max_depth"]),
            "res_num_leaves_eff": int(cap["num_leaves"]),
            "max_res_logit_eff": float(cap["max_res_logit"]),
            "res_reg_lambda_eff": float(cap["res_reg_lambda"]),
            "leaf_lambda_eff": float(cap["leaf_lambda"]),
            "res_source_replay_frac_eff": float(cap["res_source_replay_frac"]),
        }
        return dict(self.last_refit_telemetry)


# Backward-compatible alias matching #144 brief naming
InterShotTransferAdapter = InterShotRSIEvolver


# ---------------------------------------------------------------------------
# Strictly Out-Of-Fold Scorer for Unbiased Threshold Recalibration (T4 / T5)
# ---------------------------------------------------------------------------


class TrueTransferOOFScorer:
    """Strictly 3-Fold Out-Of-Fold scorer for unbiased T4/T5 Conformal PID recalibration.

    Guarantees:
    - Any buffered shot `sid` in `_oof_fold_map` is scored using ONLY fold `k = _oof_fold_map[sid]`'s
      leaf calibrator and residual booster (which NEVER trained on `sid`!).
    - `PrototypeMemory` is strictly DISABLED during OOF recalibration (zero in-sample leakage!).
    - When `use_fast_intra=True`, runs the exact same causal label-free `DelayedArrivalIntraAdapter`
      per OOF shot/segment so T5 OOF thresholds match live intra-shot score distributions cleanly!
    - Supports both vectorized `oof_scorer(X_all, shot_ids=..., seg_slices=...)` and single-shot
      `oof_scorer(shot_data, shot_id)`.
    """

    def __init__(self, model: "TrueTransferFastSlowModel") -> None:
        self._model = model
        self._oof_intra = DelayedArrivalIntraAdapter(model.foundation.ttt_state_dim, model.cfg)

    def _score_bucket(
        self,
        X: np.ndarray,
        *,
        seg_slices: Optional[Sequence[Tuple[int, int]]],
        leaf_cal_override: Optional[JTextLeafCalibrator],
        res_override: Optional[BoundedResidualAdapter],
    ) -> np.ndarray:
        m = self._model
        ia = m.inter_adapter
        n = len(X)
        spans = list(seg_slices) if seg_slices else [(0, n)]
        slow = ia.score_slow_components(
            X,
            leaf_cal_override=leaf_cal_override,
            res_override=res_override,
            seg_slices=spans,
            use_proto=False,  # Strictly disable prototype memory during OOF recalibration!
            need_shap=False,
        )
        if n == 0:
            return slow["slow_total_logit"]

        offset = float(m._live_vs_oof_offset_ema) if (m.cfg.use_fast_intra or m.cfg.use_proto_memory) else 0.0
        if not m.cfg.use_fast_intra:
            return slow["slow_total_logit"] + offset

        # Run exact same label-free causal unified DelayedArrivalIntraAdapter per contiguous segment/shot!
        warm_prior = ia.warm_prior.get_prior("unknown")
        out = slow["slow_total_logit"].copy()
        p_cal = slow["p_cal"]
        z_base = slow["z_base"]
        emb = slow["emb"]
        slow_tot = slow["slow_total_logit"]
        w_g = float(ia.w_global)
        w_ood = float(ia.combiner.w[-1])

        for lo, hi in spans:
            if hi - lo <= int(m.cfg.fast_prefix_steps):
                continue
            _, z_mod, r_surp, contrast_d, _ = self._oof_intra.run_shot(
                p_cal[lo:hi],
                z_base[lo:hi],
                emb[lo:hi],
                slow_tot[lo:hi],
                combiner_bias=ia.combiner.bias,
                combiner_weights=ia.combiner.w,
                w_global=w_g,
                warm_prior=warm_prior,
                tau_watch=m.cfg.fast_default_watch_tau,
            )
            out[lo:hi] = z_mod + w_ood * r_surp + contrast_d
        if offset != 0.0:
            out = out + offset
        return out

    def __call__(
        self,
        first_arg: Any,
        shot_ids: Optional[Any] = None,
        *,
        seg_slices: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> np.ndarray:
        m = self._model
        ia = m.inter_adapter

        # Mode A: single shot_data
        if not isinstance(first_arg, np.ndarray):
            X, _, _ = _extract_shot_fields(first_arg)
            sid = -1 if shot_ids is None else int(shot_ids)
            n_folds = len(ia._oof_leaf_cals)
            if sid in ia._oof_fold_map and n_folds >= 2:
                fk = int(ia._oof_fold_map[sid])
                if 0 <= fk < n_folds:
                    res_k = ia._oof_residuals[fk] if fk < len(ia._oof_residuals) else None
                    return self._score_bucket(
                        X, seg_slices=[(0, len(X))], leaf_cal_override=ia._oof_leaf_cals[fk], res_override=res_k
                    )
            return self._score_bucket(X, seg_slices=[(0, len(X))], leaf_cal_override=None, res_override=None)

        # Mode B: vectorized (X_all, shot_ids=..., seg_slices=...)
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

        spans = list(seg_slices) if seg_slices else [(0, n)]
        n_folds = len(ia._oof_leaf_cals)
        has_oof = n_folds >= 2 and bool(ia._oof_fold_map)
        if not has_oof:
            return self._score_bucket(X_all, seg_slices=spans, leaf_cal_override=None, res_override=None)

        out = np.empty(n, dtype=np.float64)
        unseen_bucket = n_folds
        bucket_spans: Dict[int, List[Tuple[int, int]]] = {k: [] for k in range(n_folds + 1)}

        for lo, hi in spans:
            if hi <= lo:
                continue
            sid0 = int(sids_arr[lo])
            if sid0 in ia._oof_fold_map:
                fk = int(ia._oof_fold_map[sid0])
                bid = fk if (0 <= fk < n_folds) else unseen_bucket
            else:
                bid = unseen_bucket
            bucket_spans[bid].append((lo, hi))

        for bid, b_spans in bucket_spans.items():
            if not b_spans:
                continue
            sub_X = np.concatenate([X_all[lo:hi] for lo, hi in b_spans], axis=0)
            sub_slices: List[Tuple[int, int]] = []
            off = 0
            for lo, hi in b_spans:
                L = hi - lo
                sub_slices.append((off, off + L))
                off += L
            if bid < n_folds:
                lcal_b = ia._oof_leaf_cals[bid]
                res_b = ia._oof_residuals[bid] if bid < len(ia._oof_residuals) else None
                sc_sub = self._score_bucket(sub_X, seg_slices=sub_slices, leaf_cal_override=lcal_b, res_override=res_b)
            else:
                sc_sub = self._score_bucket(sub_X, seg_slices=sub_slices, leaf_cal_override=None, res_override=None)
            pos = 0
            for lo, hi in b_spans:
                L = hi - lo
                out[lo:hi] = sc_sub[pos : pos + L]
                pos += L
        return out


# ---------------------------------------------------------------------------
# Unified TrueTransferFastSlowModel
# ---------------------------------------------------------------------------


def _compute_component_shares(
    jtext_core: np.ndarray,
    inter_leaf: np.ndarray,
    inter_res: np.ndarray,
    proto: np.ndarray,
    intra_fast: np.ndarray,
    *,
    use_jtext_core: bool,
) -> Tuple[float, Dict[str, float]]:
    """Compute honest RMS risk-energy share of each transfer layer over a shot."""
    if len(jtext_core) == 0:
        jt_s = 1.0 if use_jtext_core else 0.0
        return jt_s, {
            "jtext_core": jt_s,
            "inter_leaf": 0.0,
            "jtext_calibrated_total": jt_s,
            "inter_residual": 0.0,
            "proto": 0.0,
            "intra_fast": 0.0,
        }
    e_jt_core = float(np.sqrt(np.mean(jtext_core * jtext_core)))
    e_leaf = float(np.sqrt(np.mean(inter_leaf * inter_leaf)))
    jt_cal = jtext_core + inter_leaf
    e_jt_cal = float(np.sqrt(np.mean(jt_cal * jt_cal)))
    e_res = float(np.sqrt(np.mean(inter_res * inter_res)))
    e_proto = float(np.sqrt(np.mean(proto * proto)))
    e_intra = float(np.sqrt(np.mean(intra_fast * intra_fast)))

    denom = e_jt_cal + e_res + e_proto + e_intra
    if denom <= 1e-9:
        jt_share = 1.0 if use_jtext_core else 0.0
        return jt_share, {
            "jtext_core": jt_share,
            "inter_leaf": 0.0,
            "jtext_calibrated_total": jt_share,
            "inter_residual": 0.0,
            "proto": 0.0,
            "intra_fast": 0.0,
        }

    jt_share = float(e_jt_cal / denom) if use_jtext_core else 0.0
    sub_denom = max(e_jt_core + e_leaf, 1e-9)
    shares = {
        "jtext_core": float(jt_share * (e_jt_core / sub_denom)),
        "inter_leaf": float(jt_share * (e_leaf / sub_denom)),
        "jtext_calibrated_total": jt_share,
        "inter_residual": float(e_res / denom),
        "proto": float(e_proto / denom),
        "intra_fast": float(e_intra / denom),
    }
    return jt_share, shares


class TrueTransferFastSlowModel:
    """Unified 4-layer True Parameter-Efficient J-TEXT -> EAST Transfer Predictor."""

    def __init__(
        self,
        config: Optional[TransferConfig] = None,
        *,
        pathway_slices: Optional[Mapping[str, slice | Sequence[int]]] = None,
        monotone_constraints: Optional[Sequence[int]] = None,
        device_spec: Optional[Any] = None,
        use_jtext_core: Optional[bool] = None,
        use_fast_intra: Optional[bool] = None,
        use_slow_inter: Optional[bool] = None,
    ) -> None:
        cfg = copy.deepcopy(config) if config is not None else TransferConfig()
        if device_spec is not None and hasattr(device_spec, "timely_deadline_ms"):
            d_ms = float(device_spec.timely_deadline_ms)
            cfg.deadline_ms = d_ms
            cfg.east_fls_min_ms = max(5.0, d_ms + 5.0)
        if use_jtext_core is not None:
            cfg.use_jtext_core = bool(use_jtext_core)
        if use_fast_intra is not None:
            cfg.use_fast_intra = bool(use_fast_intra)
        if use_slow_inter is not None:
            cfg.use_slow_inter = bool(use_slow_inter)

        self.cfg = cfg
        self.arch_name = "true_transfer"
        self.device_spec = device_spec

        self.pathway_idx = _resolve_pathway_slices(pathway_slices)
        n_feat = sum(len(c) for c in self.pathway_idx.values())
        self.monotone_constraints = _resolve_monotone_vector(
            n_feat,
            monotone_constraints=monotone_constraints,
            use_monotone=True,
        )

        self.foundation = JTextFoundation(self.pathway_idx, self.monotone_constraints, self.cfg)
        self.intra_adapter = DelayedArrivalIntraAdapter(self.foundation.ttt_state_dim, self.cfg)
        self.inter_adapter = InterShotRSIEvolver(self.foundation, self.cfg)

        self._auto_rank: int = 0
        self._fast_peak_offset_ema: float = 0.0
        self._fast_offset_n: int = 0
        self._live_vs_oof_offset_ema: float = 0.0
        self._live_oof_offset_n: int = 0
        self._oof_align_intra = DelayedArrivalIntraAdapter(self.foundation.ttt_state_dim, self.cfg)
        self._jtext_share_ema: float = 1.0 if cfg.use_jtext_core else 0.0
        self._share_n: int = 0
        self._last_shot_temp_ctx_cache: Optional[Tuple[int, int, np.ndarray]] = None

        # Source calibration statistics for Shot-0 thresholding (T1..T6)
        self.source_normal_peaks_: np.ndarray = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        self.source_normal_q50_: float = 1.0
        self.source_normal_mean_: float = 0.5
        self.source_normal_std_: float = 0.25
        self.source_fls_onsets_: Dict[int, float] = {}
        self._source_fitted: bool = False

    def set_target_spec(self, device_spec: Any) -> None:
        self.device_spec = device_spec
        if device_spec is not None and hasattr(device_spec, "timely_deadline_ms"):
            d_ms = float(device_spec.timely_deadline_ms)
            self.cfg.deadline_ms = d_ms
            self.cfg.east_fls_min_ms = max(5.0, d_ms + 5.0)
            self.inter_adapter.sync_cfg(self.cfg)

    @property
    def version(self) -> int:
        return int(self.inter_adapter.version)

    @property
    def param_count(self) -> int:
        base = self.foundation.param_count if self.cfg.use_jtext_core else 0
        res_mod = self.inter_adapter.residual
        n_res_heads = len(res_mod.active_heads()) if res_mod.is_active() else 0
        res = n_res_heads * int(res_mod.n_estimators_eff) * int(res_mod.num_leaves_eff)
        n_path_heads = sum(1 for b in res_mod.pathway_heads if b is not None) if res_mod.is_active() else 0
        res_path = n_path_heads * int(res_mod.pathway_n_estimators_eff) * int(self.cfg.res_pathway_num_leaves)
        return int(base + res + res_path + N_COMBINER_WEIGHTS + 1)

    @property
    def target_mix(self) -> float:
        """Fractional target adapter ramp (leaf alpha or residual alpha) for telemetry parity."""
        if not self.cfg.use_slow_inter:
            return 0.0
        if self.cfg.use_jtext_core and self.inter_adapter.leaf_cal.is_active():
            return float(self.inter_adapter.leaf_cal.alpha)
        if self.inter_adapter.residual.is_active():
            return float(self.inter_adapter.residual.alpha)
        return 0.0

    @property
    def last_refit_telemetry(self) -> Dict[str, Any]:
        return dict(self.inter_adapter.last_refit_telemetry)

    @property
    def jtext_tree_fingerprint(self) -> str:
        return self.foundation.tree_structure_fingerprint()

    # ------------------------------------------------------------------
    # Offline Source-Tokamak Foundation Training (J-TEXT ONLY!)
    # ------------------------------------------------------------------

    def fit_source(
        self,
        jtext_shots: Sequence[Tuple[Any, Any]],
        *,
        val_shots: Optional[Sequence[Tuple[Any, Any]]] = None,
        source_spec: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Train frozen monotone `JTextFoundation` strictly on source tokamak (J-TEXT ONLY)."""
        cfg = self.cfg
        compat = self.inter_adapter._compat_cfg
        src_dead_ms = (
            float(source_spec.timely_deadline_ms)
            if (source_spec is not None and hasattr(source_spec, "timely_deadline_ms"))
            else float(cfg.deadline_ms)
        )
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
        self.foundation.source_rce = rce_model
        self.source_fls_onsets_ = onsets
        self.inter_adapter.causal_target_rce = OnlineCausalNormalRCE(
            source_rce=rce_model,
            n_components=cfg.fls_pca_components,
            quantile=cfg.fls_rce_quantile,
        )

        # Mine source witness records (exclude planned J-TEXT normal ramp-down tail ONLY on normal shots)
        records: List[ShotWitnessRecord] = []
        src_x_by_key: Dict[int, np.ndarray] = {}
        safe_x_parts: List[np.ndarray] = []
        for idx, (sd, out) in enumerate(jtext_shots):
            X, times, ip_band = _extract_shot_fields(sd)
            is_d, down_time, sid = _extract_outcome_fields(out)
            if not is_d:
                X, times = _trim_jtext_normal_rampdown(X, times, cfg.jtext_normal_rampdown_excl_ms)
                if len(X) > 0:
                    safe_x_parts.append(X[_sample_even_indices(len(X), 24)])
            key = idx if sid is None else int(sid)
            onset_ms = float(onsets.get(key, cfg.jtext_fls_fallback_ms))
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
                cfg=compat,
            )
            if rec is not None:
                records.append(rec)
                src_x_by_key[key] = X

        if not records:
            raise ValueError("No valid source shots provided to fit_source")

        self.inter_adapter.memory.set_source_bank(records)
        if safe_x_parts:
            self.inter_adapter.input_align.set_source_median(np.concatenate(safe_x_parts, axis=0))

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

        # 2-pass hard-negative refresh on source safe candidate excursion banks
        if cfg.use_two_pass_hard_neg:
            safe_cands = [r for r in records if (not r.is_disrupt) and r.X_cand is not None and len(r.X_cand) > 0]
            if safe_cands and len(X_all) >= 40:
                mono_sc = self.monotone_constraints if cfg.use_monotone_constraints else None
                scout = _fit_monotone_lgb(
                    X_all,
                    y_all,
                    w_all,
                    monotone_constraints=mono_sc,
                    boosting_type="gbdt",
                    n_estimators=50,
                    max_depth=4,
                    num_leaves=11,
                    learning_rate=0.08,
                    min_child_samples=20,
                    reg_lambda=4.0,
                    reg_alpha=0.5,
                    colsample_bytree=0.80,
                    subsample=0.82,
                    seed=int(cfg.seed) + 777,
                    n_jobs=cfg.n_jobs,
                )
                if scout is not None:
                    X_cat = np.concatenate([r.X_cand for r in safe_cands if r.X_cand is not None], axis=0)
                    sc_all = _predict_tree_logits(scout, X_cat)
                    x_hn_parts: List[np.ndarray] = []
                    w_hn_parts: List[np.ndarray] = []
                    off = 0
                    k_top = max(2, int(cfg.hard_neg_top_k))
                    for r in safe_cands:
                        assert r.X_cand is not None
                        m_len = len(r.X_cand)
                        sc_s = sc_all[off : off + m_len]
                        off += m_len
                        tk = min(k_top, m_len)
                        top_i = np.argsort(sc_s)[::-1][:tk]
                        x_hn_parts.append(r.X_cand[top_i])
                        w_hn_parts.append(np.full(tk, 0.55 * float(cfg.hard_neg_weight) / tk, dtype=np.float64))
                    if x_hn_parts:
                        X_hn = np.concatenate(x_hn_parts, axis=0)
                        n_hn = len(X_hn)
                        X_all = np.concatenate([X_all, X_hn], axis=0)
                        y_all = np.concatenate([y_all, np.zeros(n_hn, dtype=np.float32)], axis=0)
                        w_all = _balance_binary_weights(y_all, np.concatenate([w_all, np.concatenate(w_hn_parts)], axis=0))
                        lead_all = np.concatenate([lead_all, np.full(n_hn, -1.0, dtype=np.float32)], axis=0)
                        fls_all = np.concatenate([fls_all, np.full(n_hn, -1.0, dtype=np.float32)], axis=0)

        # Fit frozen J-TEXT Monotone Foundation!
        self.foundation.fit(X_all, y_all, w_all, lead_ms=lead_all, fls_ms=fls_all, seed_offset=0)

        # Populate exact 24-dim causal TempCtx on source_bank anchor records (for r6_sota residual replay)
        for rec_s in self.inter_adapter.memory.source_bank:
            X_full_s = src_x_by_key.get(int(rec_s.shot_id))
            if X_full_s is not None and len(X_full_s) > 0:
                jt_s = self.foundation.predict_logits_and_leaves(X_full_s, need_leaves=False)
                tc_full_s = compute_causal_temp_ctx(jt_s["p_jtext"], jt_s["g_jtext"])
                if rec_s.witness_indices is not None and len(rec_s.witness_indices) == len(rec_s.X_w):
                    rec_s._temp_ctx_w = tc_full_s[rec_s.witness_indices].copy()  # type: ignore[attr-defined]
                if rec_s.X_cand is not None and len(rec_s.X_cand) > 0:
                    c_idx = _match_cand_indices(X_full_s, rec_s.X_cand)
                    rec_s._temp_ctx_cand = tc_full_s[c_idx].copy()  # type: ignore[attr-defined]

        # Shot-grouped 2-Fold OOF on J-TEXT to calibrate frozen prior combiner [bias_0, w_0(16), w_g0]
        X_base = np.concatenate([r.X_w for r in records], axis=0)
        y_base = np.concatenate([r.y_w for r in records], axis=0)
        w_base = _balance_binary_weights(y_base, np.concatenate([r.w_w.astype(np.float64) for r in records], axis=0))
        oof_p = np.zeros((len(X_base), N_PATHWAYS), dtype=np.float64)
        oof_g = np.zeros(len(X_base), dtype=np.float64)

        row_spans: List[Tuple[int, int, int]] = []
        off = 0
        for i, rec in enumerate(records):
            L = len(rec.y_w)
            row_spans.append((off, off + L, i % 2))
            off += L

        for fold in (0, 1):
            tr_recs = [r for i, r in enumerate(records) if i % 2 == fold]
            va_spans = [(lo, hi) for lo, hi, f in row_spans if f != fold]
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
            fb = JTextFoundation(self.pathway_idx, self.monotone_constraints, cfg)
            fb.fit(X_tr, y_tr, w_tr, lead_ms=l_tr, fls_ms=f_tr, seed_offset=100 + fold)
            for lo, hi in va_spans:
                out_va = fb.predict_logits_and_leaves(X_base[lo:hi], need_leaves=False)
                oof_p[lo:hi] = out_va["p_jtext"]
                oof_g[lo:hi] = out_va["g_jtext"]

        phi_oof = _build_transfer_combiner_features(
            oof_p, np.zeros(len(X_base), dtype=np.float64), pairwise_soft_cap=float(cfg.pairwise_soft_cap)
        )
        min_wg = float(cfg.jtext_global_min_weight) if cfg.use_global_interaction else 0.0
        max_wg = float(cfg.jtext_global_max_weight) if cfg.use_global_interaction else 0.0
        b_src, w_src, wg_src = self.inter_adapter.combiner.fit_offline_logistic_with_global(
            phi_oof,
            y_base,
            w_base,
            g_logit=oof_g if max_wg > 0.0 else None,
            min_w_global=min_wg,
            max_w_global=max_wg,
            l2_reg=2.5,
        )
        w_src[-1] = float(cfg.fast_ood_init_weight)
        self.inter_adapter.combiner.set_prior(b_src, w_src)
        self.inter_adapter.w_global = float(wg_src)
        self.inter_adapter.prior_w_global = float(wg_src)

        # Compute clean J-TEXT quiet normal reference baseline (for centered FiLM on p_cal & g_cal!)
        cal_pool = val_shots if val_shots else jtext_shots
        safe_p_rows: List[np.ndarray] = []
        safe_g_rows: List[np.ndarray] = []
        safe_f_rows: List[np.ndarray] = []
        normal_peaks: List[float] = []
        normal_u_means: List[float] = []
        normal_u_stds: List[float] = []

        # First pass: collect frozen source quiet pathway, global-head & total baselines (with fast_intra off)
        prev_fast = self.cfg.use_fast_intra
        self.cfg.use_fast_intra = False
        try:
            for sd, out in cal_pool:
                is_d, _, _ = _extract_outcome_fields(out)
                if is_d:
                    continue
                X_c, t_c, b_c = _extract_shot_fields(sd)
                X_c, t_c = _trim_jtext_normal_rampdown(X_c, t_c, cfg.jtext_normal_rampdown_excl_ms)
                if len(X_c) < 2:
                    continue
                rout0 = self.score_shot({"X": X_c, "times_grid": t_c, "ip_band": b_c}, compute_shap=False)
                take = _sample_even_indices(len(X_c), 20)
                safe_p_rows.append(rout0.raw_pathway_logits[take])
                safe_g_rows.append(rout0.global_interaction_logit[take])
                safe_f_rows.append(rout0.total_logit[take])
        finally:
            self.cfg.use_fast_intra = prev_fast

        if safe_p_rows:
            p_cat = np.concatenate(safe_p_rows, axis=0)
            g_cat = np.concatenate(safe_g_rows, axis=0)
            f_cat = np.concatenate(safe_f_rows, axis=0)
            mu_p = np.median(p_cat, axis=0)
            mad_p = 1.4826 * np.median(np.abs(p_cat - mu_p[None, :]), axis=0)
            sig_p = np.maximum(mad_p, 0.35)
            mu_g = float(np.median(g_cat))
            sig_g = float(max(1.4826 * np.median(np.abs(g_cat - mu_g)), 0.35))
            mu_f = float(np.median(f_cat))
            sig_f = float(max(1.4826 * np.median(np.abs(f_cat - mu_f)), 0.35))
            self.foundation.source_pathway_ref_mean_ = mu_p
            self.foundation.source_pathway_ref_std_ = sig_p
            self.foundation.source_global_ref_mean_ = mu_g
            self.foundation.source_global_ref_std_ = sig_g
            self.foundation.source_total_ref_mean_ = mu_f
            self.foundation.source_total_ref_std_ = sig_f
            self.inter_adapter.warm_prior.set_source_reference(
                mu_p, sig_p, mu_f, sigma_f=sig_f, mu_g=mu_g, sigma_g=sig_g
            )

        # Second pass: compute Shot-0 normal peak distribution with active config
        for sd, out in cal_pool:
            is_d, _, _ = _extract_outcome_fields(out)
            if is_d:
                continue
            X_c, t_c, b_c = _extract_shot_fields(sd)
            X_c, t_c = _trim_jtext_normal_rampdown(X_c, t_c, cfg.jtext_normal_rampdown_excl_ms)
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
            self.source_normal_q50_ = float(np.median(self.source_normal_peaks_))
            self.source_normal_mean_ = float(np.median(normal_u_means))
            self.source_normal_std_ = float(max(0.05, np.median(normal_u_stds)))
            self.inter_adapter.set_v0_source_q50(self.source_normal_q50_)

        self._source_fitted = True
        self.inter_adapter.version = 0
        self._fast_peak_offset_ema = 0.0
        self._fast_offset_n = 0
        self._live_vs_oof_offset_ema = 0.0
        self._live_oof_offset_n = 0

        return {
            "arch_name": self.arch_name,
            "n_source_shots": len(records),
            "n_source_disrupt": sum(1 for r in records if r.is_disrupt),
            "n_source_normal": sum(1 for r in records if not r.is_disrupt),
            "fls_median_onset_ms": float(np.median(list(onsets.values()))) if onsets else cfg.jtext_fls_fallback_ms,
            "param_count": self.param_count,
            "jtext_tree_fingerprint": self.jtext_tree_fingerprint,
            "prior_bias": float(self.inter_adapter.combiner.bias),
            "prior_pathway_weights": self.inter_adapter.combiner.w[:N_PATHWAYS].tolist(),
            "w_global": float(self.inter_adapter.w_global),
        }

    # ------------------------------------------------------------------
    # Intra-Shot Causal Inference (Slow 100% Frozen; Fast Ephemeral & Delayed-Arrival!)
    # ------------------------------------------------------------------

    def score_shot(
        self,
        shot_data: Any,
        *,
        ip_band: Optional[str] = None,
        state_gate: Optional[np.ndarray] = None,
        tau_watch: Optional[float] = None,
        compute_shap: bool = True,
    ) -> TransferRiskOutput:
        """Strictly causal intra-shot scoring with exact component & 5-pathway decomposition."""
        X, _, inferred_band = _extract_shot_fields(shot_data)
        band = inferred_band if ip_band is None else str(ip_band)
        n = len(X)
        ia = self.inter_adapter

        if n == 0:
            empty_p = np.empty((0, N_PATHWAYS), dtype=np.float64)
            empty_1 = np.empty(0, dtype=np.float64)
            return TransferRiskOutput(
                pathway_logits=empty_p,
                fast_ood_logit=empty_1,
                total_logit=empty_1,
                fast_state_trace={
                    "started_neutral": True,
                    "reset_at_end": True,
                    "use_fast_intra": bool(self.cfg.use_fast_intra),
                    "forecast_horizon_steps": int(self.cfg.forecast_horizon_steps),
                    "gate_trace": np.empty(0, dtype=np.int8),
                    "gamma_trace": np.empty((0, N_PATHWAYS), dtype=np.float32),
                    "beta_trace": np.empty((0, N_PATHWAYS), dtype=np.float32),
                    "ttt_delta_norm": np.empty(0, dtype=np.float32),
                    "beta_delta_norm": np.empty(0, dtype=np.float32),
                    "gamma_delta_norm": np.empty(0, dtype=np.float32),
                    "hot_start_bypass": False,
                    "shot_final_quiet_state": None,
                },
                raw_pathway_logits=empty_p,
                pathway_contrib=empty_p,
                pairwise_contrib=np.empty((0, N_PAIRWISE), dtype=np.float64),
                global_interaction_logit=empty_1,
                bias=float(ia.combiner.bias),
                slow_weights=ia.combiner.w.copy(),
                w_global=float(ia.w_global),
                model_version=int(self.version),
                global_pathway_contrib=empty_p,
                global_bias_contrib=0.0,
                slow_total_logit=empty_1,
                jtext_core_logit=empty_1,
                inter_leaf_delta=empty_1,
                inter_residual_delta=empty_1,
                proto_delta=empty_1,
                intra_fast_delta=empty_1,
                jtext_contribution_share=1.0 if self.cfg.use_jtext_core else 0.0,
                component_shares={},
                residual_pathway_contrib=empty_p,
                residual_bias_contrib=0.0,
                contrast_delta=empty_1,
                global_fast_delta=empty_1,
            )

        # 1. Slow Frozen J-TEXT + Inter-Shot RSI Layers (100% FROZEN during shot!)
        slow = ia.score_slow_components(X, use_proto=True, need_shap=bool(compute_shap))
        if slow.get("temp_ctx") is not None:
            self._last_shot_temp_ctx_cache = (id(X), int(len(X)), slow["temp_ctx"])
        else:
            self._last_shot_temp_ctx_cache = None
        p_cal = slow["p_cal"]
        g_cal = slow["g_cal"]
        z_base = slow["z_base"]
        emb = slow["emb"]
        jtext_core = slow["jtext_core_logit"]
        inter_leaf = slow["inter_leaf_delta"]
        inter_res = slow["inter_residual_delta"]
        proto_d = slow["proto_delta"]
        slow_total = slow["slow_total_logit"]

        # 2. Ephemeral Unified Residual-Aware Delayed-Arrival Intra-Shot Adaptation on `z_base`!
        warm_prior = ia.warm_prior.get_prior(band)
        r_mod, z_mod, r_surprise, contrast_d, fast_trace = self.intra_adapter.run_shot(
            p_cal,
            z_base,
            emb,
            slow_total,
            combiner_bias=ia.combiner.bias,
            combiner_weights=ia.combiner.w,
            w_global=float(ia.w_global),
            warm_prior=warm_prior,
            tau_watch=tau_watch,
            state_gate=state_gate,
        )

        # 3. Exact Additive Assembly (verified to < 1e-12!)
        w_ood = float(ia.combiner.w[-1])
        z_film_d = z_mod - z_base
        total_logit = z_mod + w_ood * r_surprise + proto_d + contrast_d
        if self.cfg.use_jtext_core:
            _, pathway_contrib_base, pairwise_contrib = ia.combiner.predict(p_cal, np.zeros(n, dtype=np.float64))
            v0_sc = float(slow.get("v0_scale", 1.0))
            v0_sh = float(slow.get("v0_shift", 0.0))
            if v0_sc != 1.0 or v0_sh != 0.0:
                pathway_contrib_base = v0_sc * pathway_contrib_base
                pairwise_contrib = v0_sc * pairwise_contrib
            bias_out = v0_sc * float(ia.combiner.bias) + v0_sh
        else:
            pathway_contrib_base = np.zeros((n, N_PATHWAYS), dtype=np.float64)
            pairwise_contrib = np.zeros((n, N_PAIRWISE), dtype=np.float64)
            bias_out = 0.0

        intra_fast_delta = total_logit - slow_total
        pathway_contrib = (
            pathway_contrib_base
            + slow["global_pathway_contrib"]
            + slow["residual_pathway_contrib"]
        )

        jt_share, comp_shares = _compute_component_shares(
            jtext_core,
            inter_leaf,
            inter_res,
            proto_d,
            intra_fast_delta,
            use_jtext_core=self.cfg.use_jtext_core,
        )

        return TransferRiskOutput(
            pathway_logits=r_mod,
            fast_ood_logit=r_surprise,
            total_logit=total_logit,
            fast_state_trace=fast_trace,
            raw_pathway_logits=p_cal,
            pathway_contrib=pathway_contrib,
            pairwise_contrib=pairwise_contrib,
            global_interaction_logit=g_cal,
            bias=bias_out,
            slow_weights=ia.combiner.w.copy(),
            w_global=float(ia.w_global),
            model_version=int(self.version),
            global_pathway_contrib=slow["global_pathway_contrib"],
            global_bias_contrib=float(slow["global_bias_contrib"]),
            slow_total_logit=slow_total,
            jtext_core_logit=jtext_core,
            inter_leaf_delta=inter_leaf,
            inter_residual_delta=inter_res,
            proto_delta=proto_d,
            intra_fast_delta=intra_fast_delta,
            jtext_contribution_share=float(jt_share),
            component_shares=comp_shares,
            residual_pathway_contrib=slow["residual_pathway_contrib"],
            residual_bias_contrib=float(slow["residual_bias_contrib"]),
            contrast_delta=contrast_d,
            global_fast_delta=z_film_d,
        )

    # ------------------------------------------------------------------
    # Post-Shot Causal Inter-Shot RSI Update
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
        """Strictly post-shot RSI update. No-op when `use_slow_inter=False`."""
        ia = self.inter_adapter
        if risk_out is not None and isinstance(risk_out, TransferRiskOutput):
            self._share_n += 1
            eta_s = max(0.05, 1.0 / self._share_n)
            self._jtext_share_ema = (1.0 - eta_s) * self._jtext_share_ema + eta_s * float(
                risk_out.jtext_contribution_share
            )

        if not self.cfg.use_slow_inter:
            return {
                "refit_happened": False,
                "version": int(self.version),
                "slow_updated": False,
                "fls_onset_ms": None,
                "n_target_d": int(ia.memory.n_target_d),
                "n_target_n": int(ia.memory.n_target_n),
                "train_auc": None,
                "oof_auc": None,
                "train_vs_oof_auc_gap": None,
                "leaf_calibrated_frac": float(ia.leaf_cal.calibrated_leaf_frac),
                "residual_active_alpha": float(ia.residual.alpha if ia.residual.is_active() else 0.0),
                "jtext_contribution_share_ema": float(self._jtext_share_ema),
                "jtext_tree_fingerprint": self.jtext_tree_fingerprint,
                "rsi_gate_accepted": None,
                "rsi_accepted_count": int(ia.rsi_accepted_count),
                "rsi_rejected_count": int(ia.rsi_rejected_count),
                "proto_count_fp": int(ia.proto_memory.n_fp),
                "proto_count_d": int(ia.proto_memory.n_pos),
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

        if ia.causal_target_rce is None:
            ia.causal_target_rce = OnlineCausalNormalRCE(
                source_rce=self.foundation.source_rce,
                n_components=self.cfg.fls_pca_components,
                quantile=self.cfg.fls_rce_quantile,
            )

        # 1. Safe-shot updates (RCE + RSI Warm Prior + v0 DC Align + Input Aligner + Live-vs-OOF alignment)
        fls_onset_ms: Optional[float] = None
        if not is_disrupt:
            safe_end = alarm_idx if (kind == "FP" and alarm_idx is not None and alarm_idx >= 6) else None
            ia.causal_target_rce.update_safe_shot(X, safe_end_idx=safe_end)
            X_safe_slice = X[:safe_end] if safe_end is not None else X
            ia.input_align.update_safe_shot(X_safe_slice)
            onset_for_mine = float(self.cfg.east_fls_fallback_ms)

            # Strictly causal v0 safe-only DC alignment (0 disruption labels, frozen during shot!)
            if ia.is_v0_align_active() and len(X) > 0:
                if risk_out is not None and isinstance(risk_out, TransferRiskOutput) and len(risk_out.jtext_core_logit) == len(X):
                    jt_core_v0 = risk_out.jtext_core_logit
                else:
                    jt_core_v0 = ia.score_slow_components(X, use_proto=False, need_shap=False)["jtext_core_logit"]
                ia.update_v0_safe_shot(jt_core_v0)

            if risk_out is not None:
                snap = risk_out.fast_state_trace.get("shot_final_quiet_state")
                if kind == "TN":
                    ia.warm_prior.update_from_safe_shot(band, snap)

                if (
                    (self.cfg.use_fast_intra or self.cfg.use_proto_memory)
                    and risk_out.slow_total_logit is not None
                    and len(risk_out.total_logit) >= 2
                ):
                    z_live = risk_out.total_logit
                    z_slow = risk_out.slow_total_logit
                    pk_live = float(np.max(np.minimum(z_live[:-1], z_live[1:])))
                    pk_slow = float(np.max(np.minimum(z_slow[:-1], z_slow[1:])))
                    delta_pk = float(np.clip(pk_live - pk_slow, -0.75, 0.75))
                    self._fast_offset_n += 1
                    eta_off = max(0.12, 1.0 / self._fast_offset_n)
                    self._fast_peak_offset_ema = float(
                        np.clip((1.0 - eta_off) * self._fast_peak_offset_ema + eta_off * delta_pk, -0.75, 0.75)
                    )

                    # Exact causal (live_peak - oof_segment_peak) EMA alignment for TrueTransferOOFScorer!
                    n_s = len(X)
                    pk_idx = int(np.argmax(np.minimum(z_live[:-1], z_live[1:])))
                    win_half = 20
                    lo_w = max(0, pk_idx - win_half)
                    hi_w = min(n_s, max(lo_w + 2, pk_idx + win_half + 1))
                    slow_seg = ia.score_slow_components(X[lo_w:hi_w], use_proto=False, need_shap=False)
                    if self.cfg.use_fast_intra and (hi_w - lo_w) > int(self.cfg.fast_prefix_steps):
                        wp_u = ia.warm_prior.get_prior("unknown")
                        _, z_m_s, r_s_s, c_d_s, _ = self._oof_align_intra.run_shot(
                            slow_seg["p_cal"],
                            slow_seg["z_base"],
                            slow_seg["emb"],
                            slow_seg["slow_total_logit"],
                            combiner_bias=ia.combiner.bias,
                            combiner_weights=ia.combiner.w,
                            w_global=float(ia.w_global),
                            warm_prior=wp_u,
                            tau_watch=self.cfg.fast_default_watch_tau,
                        )
                        sc_seg = z_m_s + float(ia.combiner.w[-1]) * r_s_s + c_d_s
                    else:
                        sc_seg = slow_seg["slow_total_logit"]
                    pk_oof_seg = (
                        float(np.max(np.minimum(sc_seg[:-1], sc_seg[1:])))
                        if len(sc_seg) >= 2
                        else float(np.max(sc_seg))
                    )
                    delta_lo = float(np.clip(pk_live - pk_oof_seg, -0.75, 0.75))
                    self._live_oof_offset_n += 1
                    eta_lo = max(0.12, 1.0 / self._live_oof_offset_n)
                    self._live_vs_oof_offset_ema = float(
                        np.clip((1.0 - eta_lo) * self._live_vs_oof_offset_ema + eta_lo * delta_lo, -0.75, 0.75)
                    )
        else:
            if self.cfg.use_east_fls and down_time is not None:
                fls_onset_ms = estimate_target_precursor_onset(
                    X,
                    times,
                    float(down_time),
                    causal_rce=ia.causal_target_rce,
                    pathway_logits=(None if risk_out is None else risk_out.pathway_logits),
                    deadline_ms=self.cfg.deadline_ms,
                    min_lead_ms=self.cfg.east_fls_min_ms,
                    max_lead_ms=self.cfg.east_fls_max_ms,
                    fallback_lead_ms=self.cfg.east_fls_fallback_ms,
                )
            else:
                fls_onset_ms = float(self.cfg.east_fls_fallback_ms)
            onset_for_mine = fls_onset_ms

        # 2. Mine compact witnesses & push to CLS Dual Memory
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
            cfg=ia._compat_cfg,
        )
        if rec is None:
            return {
                "refit_happened": False,
                "version": int(self.version),
                "slow_updated": False,
                "fls_onset_ms": fls_onset_ms,
                "n_target_d": int(ia.memory.n_target_d),
                "n_target_n": int(ia.memory.n_target_n),
                "train_auc": None,
                "oof_auc": None,
                "train_vs_oof_auc_gap": None,
                "leaf_calibrated_frac": float(ia.leaf_cal.calibrated_leaf_frac),
                "residual_active_alpha": float(ia.residual.alpha if ia.residual.is_active() else 0.0),
                "jtext_contribution_share_ema": float(self._jtext_share_ema),
                "jtext_tree_fingerprint": self.jtext_tree_fingerprint,
                "rsi_gate_accepted": None,
                "rsi_accepted_count": int(ia.rsi_accepted_count),
                "rsi_rejected_count": int(ia.rsi_rejected_count),
                "proto_count_fp": int(ia.proto_memory.n_fp),
                "proto_count_d": int(ia.proto_memory.n_pos),
            }

        # Attach exact 24-dim strictly causal TempCtx to witness & candidate hard-neg records
        if self.cfg.use_temp_ctx and len(X) > 0:
            tc_full: Optional[np.ndarray] = None
            cache = self._last_shot_temp_ctx_cache
            if cache is not None and cache[0] == id(X) and cache[1] == len(X) and len(cache[2]) == len(X):
                tc_full = cache[2]
            elif self.cfg.use_jtext_core:
                jt_rev = self.foundation.predict_logits_and_leaves(ia.input_align.transform(X), need_leaves=False)
                tc_full = compute_causal_temp_ctx(jt_rev["p_jtext"], jt_rev["g_jtext"])
            else:
                tc_full = np.zeros((len(X), N_TEMP_CTX), dtype=np.float32)
            if tc_full is not None:
                if rec.witness_indices is not None and len(rec.witness_indices) == len(rec.X_w):
                    rec._temp_ctx_w = tc_full[rec.witness_indices].copy()  # type: ignore[attr-defined]
                if rec.X_cand is not None and len(rec.X_cand) > 0:
                    c_idx = _match_cand_indices(X, rec.X_cand)
                    rec._temp_ctx_cand = tc_full[c_idx].copy()  # type: ignore[attr-defined]

        ia.memory.add_target_shot(rec)
        ia._shots_since_refit += 1

        # 3. Update Zero-Forgetting Prototype Memory (hard FPs & disruptions!)
        if self.cfg.use_proto_memory and len(X) > 0:
            slow_w = ia.score_slow_components(rec.X_w, use_proto=False, need_shap=False)
            emb_w = slow_w["emb"]
            if (not is_disrupt) and kind == "FP":
                top_i = int(np.argmax(slow_w["slow_total_logit"]))
                ia.proto_memory.add_prototype(sid, emb_w[top_i], is_positive=False)
            elif is_disrupt and np.any(rec.y_w >= 0.5):
                pos_idx = np.flatnonzero(rec.y_w >= 0.5)
                ia.proto_memory.add_prototype(sid, np.mean(emb_w[pos_idx], axis=0), is_positive=True)

        # 4. Fast Shot-by-Shot Slow Combiner RLS (< 0.5 ms) — strictly gated until min_support_per_class
        #    so Shots 1..60 keep J-TEXT's exact calibrated prior intact!
        rls_ready = (
            self.cfg.use_jtext_core
            and ia.memory.n_target_d >= self.cfg.min_support_per_class
            and ia.memory.n_target_n >= self.cfg.min_support_per_class
            and float(self.cfg.rls_max_step) > 0.0
        )
        if rls_ready:
            if (
                risk_out is not None
                and rec.witness_indices is not None
                and len(risk_out.raw_pathway_logits) == len(X)
            ):
                p_w = risk_out.raw_pathway_logits[rec.witness_indices]
                g_w = risk_out.global_interaction_logit[rec.witness_indices]
                ood_w = risk_out.fast_ood_logit[rec.witness_indices] if self.cfg.use_fast_intra else np.zeros(len(p_w))
                res_w = (
                    risk_out.inter_residual_delta[rec.witness_indices]
                    if isinstance(risk_out, TransferRiskOutput)
                    else np.zeros(len(p_w))
                )
            else:
                sw = ia.score_slow_components(rec.X_w, use_proto=False, need_shap=False)
                p_w = sw["p_cal"]
                g_w = sw["g_cal"]
                ood_w = np.zeros(len(p_w), dtype=np.float64)
                res_w = sw["inter_residual_delta"]
            phi_w = _build_transfer_combiner_features(
                p_w, ood_w, pairwise_soft_cap=float(self.cfg.pairwise_soft_cap)
            )
            fixed_off = float(ia.w_global) * g_w + res_w
            ia.combiner.rls_step_shot(phi_w, rec.y_w, rec.w_w, fixed_offset=fixed_off)

        # 5. Periodic Consolidated RSI Evolution (3-Fold OOF Leaf Cal + Combiner + Residual + RSI Gate!)
        refit_every = (
            self.cfg.refit_every_early
            if ia.memory.n_target_total < self.cfg.refit_late_after_shots
            else self.cfg.refit_every_late
        )
        ready = (
            ia.memory.n_target_d >= self.cfg.min_support_per_class
            and ia.memory.n_target_n >= self.cfg.min_support_per_class
            and ia._shots_since_refit >= refit_every
        )
        refit_happened = False
        refit_tel: Dict[str, Any] = {}
        if ready:
            refit_tel = ia.consolidated_rsi_evolve(current_rank=r_idx)
            refit_happened = bool(refit_tel.get("version") is not None)
            ia._shots_since_refit = 0

        return {
            "refit_happened": bool(refit_happened),
            "version": int(self.version),
            "slow_updated": True,
            "fls_onset_ms": fls_onset_ms,
            "n_target_d": int(ia.memory.n_target_d),
            "n_target_n": int(ia.memory.n_target_n),
            "train_auc": refit_tel.get("train_auc"),
            "oof_auc": refit_tel.get("oof_auc"),
            "train_vs_oof_auc_gap": refit_tel.get("train_vs_oof_auc_gap"),
            "leaf_calibrated_frac": float(ia.leaf_cal.calibrated_leaf_frac),
            "residual_active_alpha": float(ia.residual.alpha if ia.residual.is_active() else 0.0),
            "rsi_cap_s": refit_tel.get("rsi_cap_s"),
            "res_n_trees_eff": int(ia.residual.n_estimators_eff),
            "max_res_logit_eff": float(ia.residual.max_logit),
            "max_res_neg_logit_eff": float(ia.residual.max_neg_logit),
            "v0_dc_shift": float(ia._v0_dc_shift),
            "live_vs_oof_offset_ema": float(self._live_vs_oof_offset_ema),
            "jtext_contribution_share_ema": float(self._jtext_share_ema),
            "jtext_tree_fingerprint": self.jtext_tree_fingerprint,
            "rsi_gate_accepted": refit_tel.get("rsi_gate_accepted"),
            "rsi_accepted_count": int(ia.rsi_accepted_count),
            "rsi_rejected_count": int(ia.rsi_rejected_count),
            "proto_count_fp": int(ia.proto_memory.n_fp),
            "proto_count_d": int(ia.proto_memory.n_pos),
        }

    def make_oof_scorer(self) -> TrueTransferOOFScorer:
        """Return strictly Out-Of-Fold scorer for unbiased T4/T5 threshold recalibration."""
        return TrueTransferOOFScorer(self)

    # ------------------------------------------------------------------
    # Persistence & Clean Shot-0 Stream Cloning (R0..R5 Ablations)
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ia = self.inter_adapter
        payload = {
            "cfg": self.cfg.serialize(),
            "pathway_idx": self.pathway_idx,
            "monotone_constraints": self.monotone_constraints,
            "foundation": self.foundation.state_dict(),
            "combiner": {
                "bias": ia.combiner.bias,
                "w": ia.combiner.w.copy(),
                "prior_bias": ia.combiner.prior_bias,
                "prior_w": ia.combiner.prior_w.copy(),
                "P": ia.combiner.P.copy(),
            },
            "w_global": ia.w_global,
            "prior_w_global": ia.prior_w_global,
            "source_bank": ia.memory.source_bank,
            "input_align_src_median": ia.input_align.src_median_.copy(),
            "source_normal_peaks": self.source_normal_peaks_.copy(),
            "source_normal_q50": float(self.source_normal_q50_),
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
        config: Optional[TransferConfig] = None,
        config_overrides: Optional[Mapping[str, Any]] = None,
        device_spec: Optional[Any] = None,
        use_jtext_core: Optional[bool] = None,
        use_fast_intra: Optional[bool] = None,
        use_slow_inter: Optional[bool] = None,
    ) -> "TrueTransferFastSlowModel":
        payload = joblib.load(Path(path))
        valid_keys = set(TransferConfig().serialize().keys())
        if config is not None:
            cfg = copy.deepcopy(config)
        else:
            raw_cfg = {k: v for k, v in dict(payload["cfg"]).items() if k in valid_keys}
            cfg = TransferConfig(**raw_cfg)
        if config_overrides:
            for k, v in config_overrides.items():
                if k in valid_keys:
                    setattr(cfg, k, v)
        model = cls(
            config=cfg,
            pathway_slices=payload["pathway_idx"],
            monotone_constraints=payload.get("monotone_constraints"),
            device_spec=device_spec,
            use_jtext_core=use_jtext_core,
            use_fast_intra=use_fast_intra,
            use_slow_inter=use_slow_inter,
        )
        model.foundation.load_state_dict(payload["foundation"])
        ia = model.inter_adapter
        comb = payload["combiner"]
        ia.combiner.bias = float(comb["bias"])
        ia.combiner.w = np.asarray(comb["w"], dtype=np.float64)
        ia.combiner.prior_bias = float(comb["prior_bias"])
        ia.combiner.prior_w = np.asarray(comb["prior_w"], dtype=np.float64)
        ia.combiner.P = np.asarray(comb["P"], dtype=np.float64)
        ia.w_global = float(payload["w_global"])
        ia.prior_w_global = float(payload["prior_w_global"])
        ia.memory.source_bank = list(payload.get("source_bank", []))
        ia.causal_target_rce = OnlineCausalNormalRCE(
            source_rce=model.foundation.source_rce,
            n_components=cfg.fls_pca_components,
            quantile=cfg.fls_rce_quantile,
        )
        ia.warm_prior.set_source_reference(
            model.foundation.source_pathway_ref_mean_,
            model.foundation.source_pathway_ref_std_,
            model.foundation.source_total_ref_mean_,
            sigma_f=model.foundation.source_total_ref_std_,
            mu_g=model.foundation.source_global_ref_mean_,
            sigma_g=model.foundation.source_global_ref_std_,
        )
        if "input_align_src_median" in payload:
            ia.input_align.src_median_ = np.asarray(payload["input_align_src_median"], dtype=np.float32)
            ia.input_align.tgt_median_ = ia.input_align.src_median_.copy()
        model.source_normal_peaks_ = np.asarray(payload["source_normal_peaks"], dtype=np.float64)
        model.source_normal_q50_ = float(
            payload.get("source_normal_q50", float(np.median(model.source_normal_peaks_)))
        )
        model.source_normal_mean_ = float(payload["source_normal_mean"])
        model.source_normal_std_ = float(payload["source_normal_std"])
        model.source_fls_onsets_ = dict(payload.get("source_fls_onsets", {}))
        model._source_fitted = bool(payload.get("source_fitted", True))
        ia.set_v0_source_q50(model.source_normal_q50_)
        ia.v0_align_enabled = False
        return model

    def clone_fresh_for_stream(
        self,
        *,
        device_spec: Optional[Any] = None,
        use_jtext_core: Optional[bool] = None,
        use_fast_intra: Optional[bool] = None,
        use_slow_inter: Optional[bool] = None,
        use_leaf_calib: Optional[bool] = None,
        use_residual_adapter: Optional[bool] = None,
        use_proto_memory: Optional[bool] = None,
        use_inter_input_align: Optional[bool] = None,
        config_overrides: Optional[Mapping[str, Any]] = None,
    ) -> "TrueTransferFastSlowModel":
        """Clone pretrained source foundation cleanly to Shot 0 of any target stream (R0..R5)."""
        new_cfg = copy.deepcopy(self.cfg)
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
        if use_leaf_calib is not None:
            new_cfg.use_leaf_calib = bool(use_leaf_calib)
        if use_residual_adapter is not None:
            new_cfg.use_residual_adapter = bool(use_residual_adapter)
        if use_proto_memory is not None:
            new_cfg.use_proto_memory = bool(use_proto_memory)
        if use_inter_input_align is not None:
            new_cfg.use_inter_input_align = bool(use_inter_input_align)

        clone = TrueTransferFastSlowModel(
            config=new_cfg,
            pathway_slices=self.pathway_idx,
            monotone_constraints=self.monotone_constraints,
            device_spec=(self.device_spec if device_spec is None else device_spec),
        )
        clone.foundation.load_state_dict(self.foundation.state_dict())
        ia = clone.inter_adapter
        ia.combiner.set_prior(
            self.inter_adapter.combiner.prior_bias,
            self.inter_adapter.combiner.prior_w.copy(),
        )
        ia.combiner.w[-1] = float(new_cfg.fast_ood_init_weight)
        ia.combiner.prior_w[-1] = float(new_cfg.fast_ood_init_weight)
        ia.w_global = float(self.inter_adapter.prior_w_global)
        ia.prior_w_global = float(self.inter_adapter.prior_w_global)
        ia.memory.source_bank = list(self.inter_adapter.memory.source_bank)
        ia.causal_target_rce = OnlineCausalNormalRCE(
            source_rce=clone.foundation.source_rce,
            n_components=new_cfg.fls_pca_components,
            quantile=new_cfg.fls_rce_quantile,
        )
        v0_on = bool(new_cfg.use_jtext_core and new_cfg.use_slow_inter and new_cfg.use_v0_dc_align)
        v0_sc = float(new_cfg.v0_logit_scale) if v0_on else 1.0
        ia.v0_align_enabled = v0_on
        src_q50 = float(self.source_normal_q50_) if math.isfinite(self.source_normal_q50_) else float(np.median(self.source_normal_peaks_))
        ia.set_v0_source_q50(src_q50)
        ia.warm_prior.set_source_reference(
            clone.foundation.source_pathway_ref_mean_,
            clone.foundation.source_pathway_ref_std_,
            v0_sc * clone.foundation.source_total_ref_mean_,
            sigma_f=max(0.30, v0_sc * clone.foundation.source_total_ref_std_),
            mu_g=clone.foundation.source_global_ref_mean_,
            sigma_g=clone.foundation.source_global_ref_std_,
        )
        ia.input_align.src_median_ = self.inter_adapter.input_align.src_median_.copy()
        ia.input_align.tgt_median_ = self.inter_adapter.input_align.src_median_.copy()
        if new_cfg.use_jtext_core:
            clone.source_normal_peaks_ = self.source_normal_peaks_.copy() * v0_sc
            clone.source_normal_q50_ = src_q50
            clone.source_normal_mean_ = float(self.source_normal_mean_)
            clone.source_normal_std_ = float(self.source_normal_std_)
        else:
            # R0 EAST-Only negative control starts with neutral zero-centered prior
            clone.source_normal_peaks_ = np.array([-0.5, -0.2, 0.0, 0.2, 0.5], dtype=np.float64)
            clone.source_normal_q50_ = 0.0
            clone.source_normal_mean_ = 0.25
            clone.source_normal_std_ = 0.25
        clone.source_fls_onsets_ = dict(self.source_fls_onsets_)
        clone._source_fitted = bool(self._source_fitted)
        return clone


def build_true_transfer_model(
    *,
    config: Optional[TransferConfig] = None,
    pathway_slices: Optional[Mapping[str, slice | Sequence[int]]] = None,
    monotone_constraints: Optional[Sequence[int]] = None,
    device_spec: Optional[Any] = None,
    use_jtext_core: Optional[bool] = None,
    use_fast_intra: Optional[bool] = None,
    use_slow_inter: Optional[bool] = None,
) -> TrueTransferFastSlowModel:
    """Factory helper for `TrueTransferFastSlowModel`."""
    return TrueTransferFastSlowModel(
        config=config,
        pathway_slices=pathway_slices,
        monotone_constraints=monotone_constraints,
        device_spec=device_spec,
        use_jtext_core=use_jtext_core,
        use_fast_intra=use_fast_intra,
        use_slow_inter=use_slow_inter,
    )


__all__ = [
    "BoundedResidualAdapter",
    "CausalSafeInputAligner",
    "DelayedArrivalIntraAdapter",
    "InterShotRSIEvolver",
    "InterShotTransferAdapter",
    "IntraShotTransferAdapter",
    "JTextFoundation",
    "JTextLeafCalibrator",
    "N_TEMP_CTX",
    "PathwayPrototypeMemory",
    "RSIIntraPrior",
    "SoftCappedSlowRLSCombiner",
    "TransferConfig",
    "TransferRiskOutput",
    "TrueTransferFastSlowModel",
    "TrueTransferOOFScorer",
    "build_true_transfer_model",
    "compute_causal_temp_ctx",
    "rsi_capacity_schedule",
]

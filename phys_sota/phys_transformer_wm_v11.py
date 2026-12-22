"""Pure-Transformer `PhysTT-WM v11` Upgrade (Consensus-Approved by Gemini + 3 Codex Agents).

Subclasses sealed `PhysTTWMv10Model` / `PhysTTWMv10Config` without mutating any sealed v8 or
v10_2 presets. Implements four root-cause `pAUC10` upgrades, physical-time-matched stride
scaling (`s5/s4/s2/s1`), common 5ms decision clock (Protocol A) + native persistence
(Protocol B), and C1 explicit-component J-TEXT weight decay:

  1. Strict `>30 ms` deadline eligibility (`v11_strict_deadline_mask`):
     - Uses `adaptive_transfer.protocol_eval.eligible_mask` with ZERO post-deadline fallback.
  2. Train/serve `Ip-band` parity (`v11_ip_band_mode`: `"legacy" | "neutral" | "causal_prefix"`):
     - Fixes `unknown -> high` aliasing bug; `"causal_prefix"` emits `[0, 0, 0]` until 100 ms
       of valid `Ip` samples are observed, then causal prefix-derived one-hot `[low, mid, high]`.
  3. Mixed-class smooth-2-step global-tail ranking (`v11_enable_tail_ranking`):
     - Guarantees both disruptive and normal shots in every TriView mini-batch (eliminating
       55.4% single-class batches where `pAUC10` ranking loss was skipped).
     - Uses smooth 2-step minimum `-logsumexp(-beta * [z_{t-1}, z_t]) / beta` during training
       and exact `min(z_{t-1}, z_t)` during OOF validation/eval; averages `RealMLP` ensemble
       members before pooling; density-normalizes logsumexp (`- log(L)`).
     - Detached fold-local global hard-negative tail bank partitioned into 1% / 5% / 10%
       tails (gracefully collapsing 1% into 5% when `N < 20`), re-evaluated with gradients.
  4. Per-version positive-affine calibration (`v11_enable_version_affine_calib`):
     - Removes cross-refit baseline & scale drift directly in raw logits using shrunk
       weighted median `m_v` and robust spread `s_v = max(s_min, IQR/1.349)` with
       `lambda = n_eff / (n_eff + 32)`.
  5. Physical-time stride scaling (`time_policy = "physical_v1"`):
     - Exact `horizon_ms % stride == 0`, physical-time-matched attention/conv/TTT/crop lengths,
       strict `validate_wm_grid`, and stride-scoped cache/checkpoint provenance.
  6. C1 Explicit-Component J-TEXT Decay (`v11_enable_c1_explicit_decay`):
     - Removes the `0.18` prior floor and decays `w_p`, `w_v1`, and `source_replay` to `0.0`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import argparse
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from adaptive_transfer.protocol_eval import eligible_mask
from phys_sota.engine import _two_step_envelope
from phys_sota.phys_transformer import _compute_pauc_norm
from phys_sota.phys_transformer_wm import (
    N_WM_CHANNELS,
    WM_ABLATION_MODES,
    PhysTTWMModel,
    _build_triview_features,
    _TriViewSlowRecord,
    _weighted_quantile_np,
)
from phys_sota.phys_transformer_wm_v10 import (
    COHORT_SPLIT_MAP,
    DEFAULT_V8_CKPT_PATH,
    V10_PRESET_EXTRA_OVERRIDES,
    V10_PRESET_FLAGS,
    CausalTransformerV10,
    PhysTTWMv10Config,
    PhysTTWMv10Engine,
    PhysTTWMv10Model,
    PhysTTWMv10OOFScorer,
    PhysTTWMv10StudyConfig,
    _build_provider_for_cohort,
    _TriViewV10SlowRecord,
    apply_shift_scale_alignment,
    build_v10_3horizon_step_targets,
    resolve_cohort_shots,
)
from phys_sota.physics_features import get_tokamak_spec
from phys_sota.run_wm_s2_study import (
    compact_line,
    file_sha256,
    save_json,
    verify_sealed_ledger_full,
)
from phys_sota.world_model_targets import WorldModelTargets

# ---------------------------------------------------------------------------
# Physical-Time Stride Scaling & Grid / Clock Helpers
# ---------------------------------------------------------------------------


def _round_half_up(x: float) -> int:
    return math.floor(float(x) + 0.5)


def resolve_physical_time_overrides(
    stride: int,
    horizon_ms: int = 20,
    *,
    time_policy: str = "physical_v1",
) -> dict[str, Any]:
    """Compute exact physical-time-matched token counts for `stride` in {5, 4, 2, 1}."""
    s = max(1, int(stride))
    h = int(horizon_ms)
    if time_policy == "legacy":
        return {
            "stride": s,
            "horizon_ms": h,
            "time_policy": "legacy",
            "v11_confirm_steps": 2,
            "v11_fp_topk": 16,
            "v11_causal_conv_dilations": (1, 3, 9),
        }
    if time_policy != "physical_v1":
        raise ValueError(f"Unknown time_policy: {time_policy}")
    if h < s or (h % s) != 0:
        raise ValueError(
            f"Controlled physical_v1 runs require integral WM delay (horizon_ms % stride == 0), "
            f"got horizon_ms={h}, stride={s}"
        )

    scale = 5.0 / float(s)

    def _sc(ms: float, minimum: int = 1) -> int:
        return max(minimum, _round_half_up(ms / float(s)))

    c_dils = (
        max(1, _round_half_up(1.0 * scale)),
        max(1, _round_half_up(3.0 * scale)),
        max(1, _round_half_up(9.0 * scale)),
    )
    stem_dils = (
        max(1, _round_half_up(1.0 * scale)),
        max(1, _round_half_up(2.0 * scale)),
        max(1, _round_half_up(4.0 * scale)),
    )
    confirm_steps = 1 + math.ceil(5.0 / float(s))  # s5->2, s4->3, s2->4, s1->6

    return {
        "stride": s,
        "horizon_ms": h,
        "time_policy": "physical_v1",
        "window_len": _sc(160.0, 4),
        "forecast_horizon_steps": _sc(20.0, 1),
        "meta_episode_len": _sc(240.0, 8),
        "ttt_chunk_steps": _sc(180.0, 8),
        "ttt_window_steps": _sc(180.0, 8),
        "ttt_warmup_steps": _sc(20.0, 1),
        "ttt_eb_prior_k": float(_sc(60.0, 2)),
        "fast_prefix_steps": _sc(100.0, 4),
        "fast_ramp_start": _sc(10.0, 1),
        "fast_ramp_steps": _sc(30.0, 2),
        "hard_neg_min_gap": _sc(30.0, 2),
        "triview_max_len": _sc(8000.0, 64),
        "shot_mil_window": _sc(160.0, 4),
        "shot_mil_max_len": _sc(4000.0, 32),
        "conv_dilations": stem_dils,
        "v11_causal_conv_dilations": c_dils,
        "v11_fp_topk": _sc(80.0, 4),
        "v11_confirm_steps": confirm_steps,
    }


def validate_wm_grid(wt: WorldModelTargets, cfg: Any, n_steps: int) -> None:
    """Strict boundary guard ensuring WM targets match `(horizon_ms, stride, n_steps, t_grid_ms)`."""
    if int(wt.horizon_ms) != int(cfg.horizon_ms) or int(wt.stride) != int(cfg.stride):
        raise ValueError(
            f"WM target config mismatch: target=(H={wt.horizon_ms}, s={wt.stride}) "
            f"!= cfg=(H={cfg.horizon_ms}, s={cfg.stride})"
        )
    for name, arr in (
        ("dx_obs", wt.dx_obs),
        ("valid_obs", wt.valid_obs),
        ("dx_fut", wt.dx_fut),
        ("valid_fut", wt.valid_fut),
    ):
        if arr.shape != (int(n_steps), N_WM_CHANNELS):
            raise ValueError(
                f"WM target '{name}' shape mismatch: got {arr.shape}, expected ({int(n_steps)}, {N_WM_CHANNELS})"
            )
    expected = np.arange(int(n_steps), dtype=np.int64) * int(cfg.stride)
    if not np.array_equal(np.asarray(wt.t_grid_ms, dtype=np.int64), expected):
        raise ValueError(
            f"WM target t_grid_ms mismatch: first={wt.t_grid_ms[:3] if len(wt.t_grid_ms) else []}, "
            f"expected stride={cfg.stride} over n_steps={n_steps}"
        )


def k_step_envelope(scores: np.ndarray, confirm_steps: int = 2) -> np.ndarray:
    """Causal trailing-minimum envelope over `confirm_steps` consecutive samples.

    For `confirm_steps == 2`, matches `_two_step_envelope` on `n >= 2` (and rejects
    incomplete prefixes `< confirm_steps` by returning `-inf` when `confirm_steps > 2`).
    """
    arr = np.asarray(scores, dtype=np.float64)
    k = max(1, int(confirm_steps))
    if k == 2:
        return _two_step_envelope(arr)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if k == 1:
        return arr.copy()
    out = np.full(n, -np.inf, dtype=np.float64)
    if n < k:
        return out
    # Vectorized sliding-window minimum via stride tricks
    from numpy.lib.stride_tricks import sliding_window_view

    out[k - 1 :] = np.min(sliding_window_view(arr, k), axis=1)
    return out


def project_to_common_5ms_clock(
    times_s: np.ndarray,
    values: np.ndarray,
    clock_step_ms: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal last-observation projection `i_d = max{i : t_i <= t_d}` onto common 5ms clock.

    Returns `(clock_times_s, projected_values, src_indices)` with ZERO future lookahead.
    """
    t = np.asarray(times_s, dtype=np.float64)
    v = np.asarray(values)
    n = len(t)
    if n == 0:
        return np.empty(0, dtype=np.float64), v[:0].copy(), np.empty(0, dtype=np.int64)
    dt = float(clock_step_ms) * 1e-3
    t0 = float(t[0])
    t_end = float(t[-1])
    n_ticks = math.floor((t_end - t0 + 1e-9) / dt) + 1
    clock_t = t0 + np.arange(n_ticks, dtype=np.float64) * dt
    # searchsorted(side='right') - 1 gives exact max{i : t[i] <= clock_t}
    idx = np.clip(np.searchsorted(t, clock_t + 1e-12, side="right") - 1, 0, n - 1).astype(np.int64)
    return clock_t, v[idx], idx


# ---------------------------------------------------------------------------
# Fix 1: Strict >30ms 3-Horizon Step Targets (Zero Post-Deadline Fallback)
# ---------------------------------------------------------------------------


@dataclass
class _TriViewV11SlowRecord(_TriViewV10SlowRecord):
    e3_hybrid_active: bool = False  # Explicitly tracks post-reveal E3_hybrid target activation


def _is_valid_e3_adv_time(adv_time_ms: float | None) -> bool:
    """Return True when post-reveal `adv_time_ms` is present, finite, and non-negative."""
    if adv_time_ms is None:
        return False
    val = float(adv_time_ms)
    return math.isfinite(val) and val >= 0.0


def build_v11_3horizon_step_targets(
    times: np.ndarray,
    *,
    is_disrupt: bool,
    down_time: float | None,
    fls_onset_ms: float | None,
    cfg: PhysTTWMv11Config,
    adv_time_ms: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict `>30ms` 3-horizon targets with ZERO post-deadline fallback and optional `E3_hybrid`."""
    if not bool(getattr(cfg, "v11_strict_deadline_mask", False)):
        return build_v10_3horizon_step_targets(
            times,
            is_disrupt=is_disrupt,
            down_time=down_time,
            fls_onset_ms=fls_onset_ms,
            cfg=cfg,
        )
    n = len(times)
    if n == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
        )
    pw = float(cfg.triview_step_pos_weight)
    deadline_ms = float(cfg.deadline_ms)

    if is_disrupt and down_time is not None:
        mask = eligible_mask(times, float(down_time), deadline_ms=deadline_ms)
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            # Codex Amendment 1: NEVER train timely heads on ineligible post-deadline steps!
            return (
                np.empty(0, dtype=np.int64),
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 3), dtype=np.float32),
            )
        L = len(idx)
        lead_ms = (float(down_time) - times[idx]) * 1000.0

        # v11_v6 E3_hybrid: when revealed adv_time_ms is present (>=0 and finite), label > eff_adv + buffer as 0,
        # keep (eff_adv, eff_adv + buffer] as neutral buffer (w=0), and <= eff_adv as 1 (w=pw).
        # Missing adv_time_ms falls through untouched to canonical v11_v5 3-horizon (early w=0).
        has_adv = _is_valid_e3_adv_time(adv_time_ms)
        if bool(getattr(cfg, "v11_enable_e3_hybrid_adv_label", False)) and has_adv:
            eff_adv = max(float(adv_time_ms), float(getattr(cfg, "v11_e3_safe_min_adv_ms", 50.0)))
            buf_ms = max(0.0, float(getattr(cfg, "v11_e3_buffer_ms", 20.0)))
            neg_w = max(0.0, float(getattr(cfg, "v11_e3_neg_weight", 1.0)))
            pos_m = lead_ms <= (eff_adv + 1e-6)
            neg_m = lead_ms > (eff_adv + buf_ms + 1e-6)
            y1 = pos_m.astype(np.float32)
            w1 = np.where(pos_m, pw, np.where(neg_m, neg_w, 0.0)).astype(np.float32)
            y_3h = np.stack([y1, y1, y1], axis=-1).astype(np.float32)
            w_3h = np.stack([w1, w1, w1], axis=-1).astype(np.float32)
            return idx, y_3h, w_3h

        fls_hi = (
            float(np.clip(fls_onset_ms, 45.0, float(cfg.triview_ignore_lead_ms)))
            if (fls_onset_ms is not None and math.isfinite(float(fls_onset_ms)))
            else float(cfg.triview_ignore_lead_ms)
        )
        y_fls = (lead_ms <= fls_hi).astype(np.float32)
        w_fls = np.where(lead_ms <= fls_hi, pw, 0.0).astype(np.float32)
        if float(y_fls.sum()) < 0.5:
            y_fls[-1] = 1.0
            w_fls[-1] = pw

        imm_hi = max(deadline_ms + 20.0, float(cfg.v10_imm_horizon_ms))
        tau_imm = max(10.0, float(cfg.v10_imm_tau_ms))
        imm_m = lead_ms <= imm_hi
        y_imm = imm_m.astype(np.float32)
        imm_decay = np.exp(-np.clip(lead_ms - deadline_ms, 0.0, imm_hi) / tau_imm)
        w_imm = np.where(imm_m, pw * (0.50 + 0.50 * imm_decay), 0.0).astype(np.float32)
        if float(y_imm.sum()) < 0.5:
            k_tail = min(L, 2)
            y_imm[-k_tail:] = 1.0
            w_imm[-k_tail:] = pw

        pre_lo = max(deadline_ms, float(cfg.v10_pre_lo_ms))
        pre_hi = max(pre_lo + 50.0, float(cfg.v10_pre_hi_ms))
        pre_band = (lead_ms >= pre_lo) & (lead_ms <= pre_hi)
        pre_all = lead_ms <= pre_hi
        y_pre = pre_all.astype(np.float32)
        w_pre = np.where(pre_band, pw, np.where(lead_ms < pre_lo, 0.50 * pw, 0.0)).astype(np.float32)
        if float(y_pre.sum()) < 0.5:
            y_pre[-1] = 1.0
            w_pre[-1] = pw

        y_3h = np.stack([y_fls, y_imm, y_pre], axis=-1).astype(np.float32)
        w_3h = np.stack([w_fls, w_imm, w_pre], axis=-1).astype(np.float32)
        return idx, y_3h, w_3h

    if is_disrupt:
        idx = np.arange(n, dtype=np.int64)
        y_3h = np.zeros((n, 3), dtype=np.float32)
        w_3h = np.zeros((n, 3), dtype=np.float32)
        k_tail = min(n, 6)
        y_3h[-k_tail:, :] = 1.0
        w_3h[-k_tail:, :] = pw
        return idx, y_3h, w_3h

    idx = np.arange(n, dtype=np.int64)
    return idx, np.zeros((n, 3), dtype=np.float32), np.ones((n, 3), dtype=np.float32)


# ---------------------------------------------------------------------------
# Fix 2: Strictly Causal Per-Timestep Ip-Band Encoding
# ---------------------------------------------------------------------------


def compute_causal_ip_band_encoding(
    X: np.ndarray,
    ip_band: str,
    *,
    mode: str = "legacy",
    stride: int = 5,
    prefix_ms: float = 100.0,
) -> str | np.ndarray:
    """Resolve `ip_band` input for `_build_triview_features` consistently across train/OOF/live.

    - `"legacy"`: passes `ip_band` unchanged (exact v10 parity).
    - `"neutral"`: returns `"neutral"` (`[0, 0, 0]` everywhere).
    - `"causal_prefix"`: returns `(T, 3)` array that is `[0, 0, 0]` until `prefix_ms` of
      valid samples (`ceil(prefix_ms / stride)` steps), then causally classifies `low/mid/high`
      strictly from the observed prefix of `X[:, 0]` (normalized `Ip` proxy). Identical
      computation in training, OOF replay, and live inference!
    """
    m = str(mode).lower()
    if m == "legacy":
        return ip_band
    if m == "neutral":
        return "neutral"
    if m == "causal_prefix":
        raise NotImplementedError(
            "v11_ip_band_mode='causal_prefix' is disabled: X[:, 0] is the nonnegative current-drop "
            "feature arcsinh(r_ip_drop100 / s0) (not a signed Ip magnitude proxy), and uncached interior "
            "segments lack shot-start offsets. Use v11_ip_band_mode='neutral' (v11_v5 mainline) or 'legacy'."
        )
    raise ValueError(f"Unknown v11_ip_band_mode: {mode}")


# ---------------------------------------------------------------------------
# Smooth Two-Step Pooling (Differentiable Training) & Exact Two-Step (Eval)
# ---------------------------------------------------------------------------


def smooth_two_step_min_torch(z: torch.Tensor, beta: float = 6.0) -> torch.Tensor:
    """Differentiable smooth `min(z_{t-1}, z_t)` along time dimension `dim=1`."""
    if z.shape[1] <= 1:
        return z
    pair = torch.stack([z[:, :-1], z[:, 1:]], dim=-1)  # (B, T-1, ..., 2)
    b = max(1.0, float(beta))
    return -torch.logsumexp(-b * pair, dim=-1) / b


def density_normalized_shot_pool_torch(
    z_2step: torch.Tensor,
    valid_mask_2step: torch.Tensor,
    *,
    max_weight: float = 0.70,
    lse_temp: float = 2.5,
) -> torch.Tensor:
    """Length- and stride-density-invariant shot score pooling over valid 2-step logits."""
    zm = z_2step.masked_fill(~valid_mask_2step, -1e4)
    mx = zm.max(dim=1).values
    counts = valid_mask_2step.float().sum(dim=1).clamp_min(1.0)
    lse_mean = (torch.logsumexp(zm * float(lse_temp), dim=1) - torch.log(counts)) / float(lse_temp)
    return float(max_weight) * mx + (1.0 - float(max_weight)) * lse_mean


# ---------------------------------------------------------------------------
# Configuration & Presets (`PhysTTWMv11Config`)
# ---------------------------------------------------------------------------

V11_PRESETS: tuple[str, ...] = (
    "v10_2_parity",
    "v11_fix1_deadline",
    "v11_fix2_ip_neutral",
    "v11_fix2_ip_causal",
    "v11_fix3_tail_rank",
    "v11_v6_e3_hybrid",
    "v11_sota_neutral",
    "v11_sota_causal",
    "v11_c1_explicit_decay",
)

DEFAULT_V11_OUT_ROOT: Path = (_THIS_DIR / "results_transformer_v11_sota").resolve()


@dataclass
class PhysTTWMv11Config(PhysTTWMv10Config):
    """Configuration for `PhysTT-WM v11` with consensus-approved surgical flags."""

    # Physical-time policy ("legacy" | "physical_v1")
    time_policy: str = "legacy"
    v11_causal_conv_dilations: tuple[int, int, int] = (1, 3, 9)
    v11_fp_topk: int = 16
    v11_confirm_steps: int = 2
    v11_use_common_5ms_clock: bool = False

    # Fix 1: Strict >30ms deadline eligibility (no 6-step post-deadline fallback)
    v11_strict_deadline_mask: bool = False

    # Fix 2: Train/serve Ip-band parity ("legacy" | "neutral" | "causal_prefix")
    v11_ip_band_mode: str = "legacy"

    # Fix 3: Mixed-class smooth-2-step global-tail ranking
    v11_enable_tail_ranking: bool = False
    v11_smooth_min_beta: float = 6.0
    v11_tail_rank_weight: float = 0.40
    v11_tail_step_weight: float = 0.25
    v11_tail_fp_weight: float = 0.20
    v11_tail_w1: float = 0.20
    v11_tail_w5: float = 0.45
    v11_tail_w10: float = 0.35
    v11_tail_margin: float = 1.0
    v11_tail_refresh_every: int = 4
    v11_use_exact_2step_oof: bool = False

    # Fix 4: Per-version positive-affine calibration on fold-clean post-blend OOF normals
    v11_enable_version_affine_calib: bool = False
    v11_affine_shrink_k: float = 32.0
    v11_affine_scale_min: float = 1.00
    v11_affine_scale_max: float = 1.60
    v11_affine_center_q: float = 0.90

    # C1 Explicit-component J-TEXT weight decay (zero floor + cosine V1/replay decay)
    v11_enable_c1_explicit_decay: bool = False
    v11_c1_decay_shots: float = 500.0

    # v11_v6 E3_hybrid: post-reveal adv_time_ms safe floor + 20ms neutral buffer (missing -> v11_v5 default)
    v11_enable_e3_hybrid_adv_label: bool = False
    v11_e3_safe_min_adv_ms: float = 50.0
    v11_e3_buffer_ms: float = 20.0
    v11_e3_neg_weight: float = 1.0


def build_v11_preset_overrides(
    preset: str,
    *,
    stride: int = 5,
    horizon_ms: int = 20,
    time_policy: str = "legacy",
) -> dict[str, Any]:
    """Assemble exact `model_overrides` for a named v11 preset + physical-time policy."""
    if preset not in V11_PRESETS:
        raise ValueError(f"Unknown v11 preset '{preset}'. Choose from {V11_PRESETS}")

    ov: dict[str, Any] = {}
    ov.update(V10_PRESET_FLAGS["v10_2_sota"])
    ov.update(V10_PRESET_EXTRA_OVERRIDES["v10_2_sota"])
    ov.update(resolve_physical_time_overrides(stride=stride, horizon_ms=horizon_ms, time_policy=time_policy))

    if preset == "v10_2_parity":
        return ov

    # All v11 presets include Fix 1 (strict >30ms eligibility)
    ov["v11_strict_deadline_mask"] = True
    if preset == "v11_fix1_deadline":
        return ov

    if preset == "v11_fix2_ip_neutral":
        ov["v11_ip_band_mode"] = "neutral"
        return ov

    if preset == "v11_fix2_ip_causal":
        ov["v11_ip_band_mode"] = "causal_prefix"
        return ov

    if preset in ("v11_fix3_tail_rank", "v11_v6_e3_hybrid"):
        ov["v11_ip_band_mode"] = "neutral"
        ov["v11_enable_tail_ranking"] = True
        ov["v11_use_exact_2step_oof"] = True
        if preset == "v11_v6_e3_hybrid":
            ov["v11_enable_e3_hybrid_adv_label"] = True
            ov["v11_e3_safe_min_adv_ms"] = 50.0
            ov["v11_e3_buffer_ms"] = 20.0
            ov["v11_e3_neg_weight"] = 1.0
        return ov

    if preset in ("v11_sota_neutral", "v11_sota_causal", "v11_c1_explicit_decay"):
        ov["v11_ip_band_mode"] = "causal_prefix" if preset == "v11_sota_causal" else "neutral"
        ov["v11_enable_tail_ranking"] = True
        ov["v11_use_exact_2step_oof"] = True
        ov["v11_enable_version_affine_calib"] = True
        if preset == "v11_c1_explicit_decay":
            ov["v11_enable_c1_explicit_decay"] = True
            ov["v10_triview_prior_w_floor"] = 0.0
            ov["v11_c1_decay_shots"] = 500.0
        return ov

    return ov


class PhysTTWMv11OOFScorer(PhysTTWMv10OOFScorer):
    """OOF scorer matching `PhysTTWMv11Model.score_shot` positive-affine calibration."""

    def __call__(self, *args: Any, **kwargs: Any) -> np.ndarray:
        out = super().__call__(*args, **kwargs)
        m11 = self.v10_model
        if (
            isinstance(m11, PhysTTWMv11Model)
            and bool(m11.cfg.v11_enable_version_affine_calib)
            and m11._v11_affine_initialized
        ):
            clip_v = float(m11.cfg.logit_clip)
            out = np.clip((out - m11._v11_affine_m) / max(m11._v11_affine_s, 1e-6), -clip_v, clip_v)
        return out


# ---------------------------------------------------------------------------
# Model (`PhysTTWMv11Model`)
# ---------------------------------------------------------------------------


def _validate_v11_config(cfg: PhysTTWMv11Config) -> None:
    ip_mode = str(cfg.v11_ip_band_mode).lower()
    if ip_mode == "causal_prefix":
        raise NotImplementedError(
            "v11_ip_band_mode='causal_prefix' is disabled; use 'neutral' (v11_v5 mainline) or 'legacy'."
        )
    if ip_mode not in ("legacy", "neutral"):
        raise ValueError(f"Unknown v11_ip_band_mode: {cfg.v11_ip_band_mode}")
    if bool(cfg.v11_enable_e3_hybrid_adv_label) and not (
        bool(cfg.v11_strict_deadline_mask) and bool(cfg.v11_enable_tail_ranking)
    ):
        raise ValueError(
            "v11_enable_e3_hybrid_adv_label requires both v11_strict_deadline_mask=True "
            "and v11_enable_tail_ranking=True so target construction and E3 pooling stay aligned."
        )


class PhysTTWMv11Model(PhysTTWMv10Model):
    """`PhysTT-WM v11` pure-neural model with Codex-approved pAUC10 & stride upgrades."""

    _accepts_reveal_adv_time: bool = True

    def __init__(
        self,
        config: PhysTTWMv11Config | None = None,
        *,
        device_spec: Any | None = None,
    ) -> None:
        cfg = PhysTTWMv11Config() if config is None else config
        _validate_v11_config(cfg)
        super().__init__(config=cfg, device_spec=device_spec)
        assert isinstance(self.cfg, PhysTTWMv11Config)
        self._v11_affine_m: float = 0.0
        self._v11_affine_s: float = 1.0
        self._v11_affine_initialized: bool = False
        self._v11_tail_diag: dict[str, Any] = {}
        self._v11_active_reveal_adv_ms: float | None = None

    def _encode_ip_band_for_triview(self, X: np.ndarray, ip_band: str) -> str | np.ndarray:
        """Route train, cached/uncached OOF replay, and live TriView features through one v11 Ip-band encoder."""
        return compute_causal_ip_band_encoding(
            X,
            str(ip_band),
            mode=str(self.cfg.v11_ip_band_mode),
            stride=int(self.cfg.stride),
        )

    def reveal_and_update(
        self,
        shot_data: Any,
        *,
        adv_time_ms: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Strictly post-reveal update plumbing revealed `adv_time_ms` to `E3_hybrid` targets."""
        self._v11_active_reveal_adv_ms = adv_time_ms
        try:
            return super().reveal_and_update(shot_data, **kwargs)
        finally:
            self._v11_active_reveal_adv_ms = None

    def make_oof_scorer(self) -> PhysTTWMv10OOFScorer:
        if self.cfg.enable_oof_parity_and_fast_refit:
            return PhysTTWMv11OOFScorer(self)
        return super().make_oof_scorer()

    def _v1_blend_weight(self, n_tot_revealed: int) -> float:
        base = super()._v1_blend_weight(n_tot_revealed)
        if not bool(self.cfg.v11_enable_c1_explicit_decay):
            return base
        t_dec = max(1.0, float(self.cfg.v11_c1_decay_shots))
        g = 0.5 * (1.0 + math.cos(math.pi * min(float(n_tot_revealed) / t_dec, 1.0)))
        return float(base * g)

    def _effective_triview_prior_w(self, n_tot: int) -> float:
        floor_w = 0.0 if bool(self.cfg.v11_enable_c1_explicit_decay) else float(self.cfg.v10_triview_prior_w_floor)
        return float(
            max(
                floor_w,
                float(self.cfg.triview_prior_w0)
                * math.exp(-float(n_tot) / max(1.0, float(self.cfg.triview_prior_decay_shots))),
            )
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
        if not cfg.enable_monotone_pathway_and_3horizon:
            return super()._make_triview_net(vname, d_in, med, iqr, knots)
        if vname == "causal_tf":
            hw = cfg.effective_horizon_weights()
            return CausalTransformerV10(
                d_in,
                med,
                iqr,
                knots,
                d_model=int(cfg.triview_d_model_causal),
                n_heads=4,
                dropout=0.25,
                horizon_weights=hw,
                window_len=int(cfg.window_len),
                conv_dilations=tuple(int(d) for d in cfg.v11_causal_conv_dilations),
            ).to(self.device)
        return super()._make_triview_net(vname, d_in, med, iqr, knots)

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
        fls_onset_ms: float | None = None,
    ) -> _TriViewSlowRecord | None:
        cfg = self.cfg
        if (
            (not cfg.v11_strict_deadline_mask)
            and str(cfg.v11_ip_band_mode).lower() == "legacy"
        ):
            return super()._build_triview_slow_record(
                X,
                times,
                fm,
                p_mod,
                thm_contrib,
                z_jtext,
                ip_band,
                group_scores,
                tc_precomp=tc_precomp,
                is_disrupt=is_disrupt,
                down_time=down_time,
                outcome_kind=outcome_kind,
                scores=scores,
                shot_id=shot_id,
                rank=rank,
                fls_onset_ms=fls_onset_ms,
            )
        n = len(X)
        if n == 0:
            return None
        tc_eff = (
            tc_precomp
            if (tc_precomp is not None and len(tc_precomp) == n)
            else self._compute_slow_temp_ctx(p_mod, z_jtext)
        )
        band_enc = self._encode_ip_band_for_triview(X, ip_band)
        feat_full = _build_triview_features(
            X,
            fm,
            p_mod,
            thm_contrib,
            z_jtext,
            band_enc,
            tc_precomp=tc_eff,
            group_scores=(group_scores if cfg.use_fast_intra else None),
            include_wm_groups=bool(cfg.use_fast_intra),
        )
        zj_full = np.asarray(z_jtext, dtype=np.float32)
        active_adv = getattr(self, "_v11_active_reveal_adv_ms", None)
        idx, y_3h, w_3h = build_v11_3horizon_step_targets(
            times,
            is_disrupt=bool(is_disrupt),
            down_time=down_time,
            fls_onset_ms=fls_onset_ms,
            cfg=cfg,
            adv_time_ms=active_adv,
        )
        if len(idx) == 0:
            return None
        e3_active = bool(
            is_disrupt
            and down_time is not None
            and bool(cfg.v11_strict_deadline_mask)
            and bool(getattr(cfg, "v11_enable_e3_hybrid_adv_label", False))
            and _is_valid_e3_adv_time(active_adv)
        )
        is_fp = False
        peak_idx = -1
        if not is_disrupt:
            if scores is not None and len(scores) > 0:
                sc_arr = np.asarray(scores, dtype=np.float64)
                sc_max = float(np.max(sc_arr))
                peak_idx = int(np.argmax(sc_arr))
            else:
                sc_max = -10.0
            is_fp = bool(outcome_kind == "FP" or (outcome_kind not in ("TN",) and sc_max >= 0.0))

        feat_sub = feat_full[idx].astype(np.float32, copy=True)
        zj_sub = zj_full[idx].astype(np.float32, copy=True)
        return _TriViewV11SlowRecord(
            shot_id=int(shot_id),
            rank=int(rank),
            is_disrupt=bool(is_disrupt),
            is_fp=is_fp,
            feat=feat_sub,
            z0=zj_sub,
            y_step=y_3h[:, 0].astype(np.float32, copy=True),
            st_w=w_3h[:, 0].astype(np.float32, copy=True),
            y_3h=y_3h,
            w_3h=w_3h,
            peak_idx=int(peak_idx),
            e3_hybrid_active=e3_active,
        )

    def _eval_triview_bundle_shots(
        self,
        bundle: Sequence[tuple[str, float, nn.Module]],
        recs: Sequence[_TriViewSlowRecord],
        wp: float,
    ) -> np.ndarray:
        """Evaluate shot-level OOF score using exact two-step / k-step confirmation when enabled."""
        if not bool(self.cfg.v11_use_exact_2step_oof):
            return super()._eval_triview_bundle_shots(bundle, recs, wp)
        if not recs:
            return np.empty(0, dtype=np.float64)
        dev = self.device
        confirm_k = int(self.cfg.v11_confirm_steps) if self.cfg.time_policy == "physical_v1" else 2
        out = np.zeros(len(recs), dtype=np.float64)
        # Token-budgeted batching to prevent OOM at stride=2 / stride=1
        tok_budget = 24000
        order = sorted(range(len(recs)), key=lambda i: len(recs[i].feat))
        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max = 0
        for idx_r in order:
            L = len(recs[idx_r].feat)
            nxt = max(cur_max, L)
            if cur and (len(cur) >= 12 or (len(cur) + 1) * nxt > tok_budget):
                batches.append(cur)
                cur, cur_max = [idx_r], L
            else:
                cur.append(idx_r)
                cur_max = nxt
        if cur:
            batches.append(cur)

        with torch.no_grad():
            for b_idx in batches:
                maxT = max(len(recs[i].feat) for i in b_idx)
                d_in = int(recs[b_idx[0]].feat.shape[1])
                B = len(b_idx)
                xb = torch.zeros((B, maxT, d_in), dtype=torch.float32, device=dev)
                for bi, ri in enumerate(b_idx):
                    f_s = recs[ri].feat
                    xb[bi, : len(f_s)] = torch.from_numpy(f_s)
                dm = torch.zeros((B, maxT), dtype=torch.float32, device=dev)
                for vname, vw, nn_m in bundle:
                    nn_m.eval()
                    vo = nn_m.forward_seq(xb)
                    if vname == "realmlp":
                        vo = vo.mean(dim=-1)
                    dm = dm + float(vw) * vo.float()
                dm_np = dm.detach().cpu().numpy().astype(np.float64)
                for bi, ri in enumerate(b_idx):
                    r = recs[ri]
                    L = len(r.feat)
                    z_seq = float(wp) * r.z0.astype(np.float64, copy=False) + dm_np[bi, :L]
                    env = k_step_envelope(z_seq, confirm_steps=confirm_k)
                    finite = env[np.isfinite(env)]
                    out[ri] = float(np.max(finite)) if len(finite) > 0 else float(np.max(z_seq))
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
        if not bool(self.cfg.v11_enable_tail_ranking):
            return super()._fit_triview_single_view(
                vname, tr_pairs, va_list, med, iqr, knots, pos_w, wp, n_ep, seed
            )

        cfg = self.cfg
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        rng = np.random.default_rng(seed)

        d_in = int(tr_pairs[0][0].feat.shape[1])
        model = self._make_triview_net(vname, d_in, med, iqr, knots)
        is_k = vname == "realmlp"
        lr = 3.0e-3 if (is_k or vname == "mono_pathway") else 2.5e-3
        wd = 1.5e-2 if vname == "mono_pathway" else 2.5e-2
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep))

        dev = self.device
        amp_enabled = dev.type == "cuda"
        use_bf16 = amp_enabled and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and not use_bf16))

        max_len = max(32, int(cfg.triview_max_len))
        tok_budget = (20000 if cfg.v10_fast_eval_chunks else 9500) if vname == "ft_group" else 16000
        max_bsz = (20 if cfg.v10_fast_eval_chunks else 14) if vname == "ft_group" else 24
        w_st_loss = float(cfg.v11_tail_step_weight)
        w_fp_loss = float(cfg.v11_tail_fp_weight)
        w_tail_loss = max(0.0, float(cfg.v11_tail_rank_weight))
        beta_min = float(cfg.v11_smooth_min_beta)
        margin_t = float(cfg.v11_tail_margin)
        fp_topk = max(4, int(cfg.v11_fp_topk))
        peak_crop_p = float(np.clip(cfg.v10_hard_neg_peak_crop_prob, 0.0, 1.0))
        hw_t = torch.tensor(cfg.effective_horizon_weights(), dtype=torch.float32, device=dev)

        pos_pairs = sorted([p for p in tr_pairs if p[0].is_disrupt], key=lambda p: len(p[0].feat))
        neg_pairs = sorted([p for p in tr_pairs if not p[0].is_disrupt], key=lambda p: len(p[0].feat))
        n_pos = len(pos_pairs)
        n_neg = len(neg_pairs)

        # Track detached fold-local normal hardness scores for global 1%/5%/10% tail mining
        neg_scores = np.zeros(n_neg, dtype=np.float64)
        neg_ranked = False

        bu = -1.0
        bst: dict[str, torch.Tensor] | None = None
        vy = np.array([1 if s.is_disrupt else 0 for s in va_list], dtype=np.int64)
        has_val = len(vy) >= 4 and len(np.unique(vy)) >= 2

        for ep in range(n_ep):
            # Detached refresh of fold-local hard-negative bank every `v11_tail_refresh_every` epochs
            if n_neg >= 4 and ep >= 1 and (ep % max(1, int(cfg.v11_tail_refresh_every)) == 0 or ep == 1):
                model.eval()
                neg_scores = self._eval_triview_bundle_shots([(vname, 1.0, model)], [p[0] for p in neg_pairs], wp)
                neg_ranked = True

            # Partition fold-local normals into nested 1% / 5% / 10% tails (detached!)
            if neg_ranked and n_neg >= 4:
                order_n = np.argsort(-neg_scores)
            else:
                order_n = rng.permutation(n_neg)
            k10 = max(2, math.ceil(0.10 * n_neg))
            k5 = max(2, math.ceil(0.05 * n_neg))
            k1 = max(2, math.ceil(0.01 * n_neg)) if n_neg >= 20 else 0
            tail1_set = {int(i) for i in order_n[:k1]} if k1 > 0 else set()
            tail5_set = {int(i) for i in order_n[:k5]}
            tail10_set = {int(i) for i in order_n[:k10]}

            # Build mixed-class batches: interleave positives & negatives + inject hard-tail normals
            model.train()
            batches: list[list[tuple[_TriViewSlowRecord, float, int]]] = []
            # Each item: (record, weight, tail_tier: 0=pos/bg, 1=top1%, 2=top5%, 3=top10%)
            if n_pos >= 2 and n_neg >= 2:
                p_ord = rng.permutation(n_pos)
                n_ord = rng.permutation(n_neg)
                # Number of mixed batches scaled to cover all shots with >=2 pos and >=2 neg each
                n_batches = max(1, min(n_pos // 2, n_neg // 2, max(1, (n_pos + n_neg) // max(4, max_bsz // 2))))
                p_chunks = np.array_split(p_ord, n_batches)
                n_chunks = np.array_split(n_ord, n_batches)
                hard_pool = list(order_n[:k10])
                for bi_i in range(n_batches):
                    b_items: list[tuple[_TriViewSlowRecord, float, int]] = []
                    for pi in p_chunks[bi_i]:
                        rec, wr = pos_pairs[int(pi)]
                        b_items.append((rec, wr, 0))
                    # Ensure at least 2 hard-tail normals per batch for direct 1%/5%/10% tail supervision
                    chosen_n: set[int] = set()
                    for ni in n_chunks[bi_i]:
                        ni_i = int(ni)
                        chosen_n.add(ni_i)
                        tier = 1 if ni_i in tail1_set else (2 if ni_i in tail5_set else (3 if ni_i in tail10_set else 0))
                        rec, wr = neg_pairs[ni_i]
                        b_items.append((rec, wr, tier))
                    if hard_pool:
                        n_inject = min(1, len(hard_pool))
                        inj = rng.choice(hard_pool, size=n_inject, replace=False)
                        for ni_i in inj:
                            ni_i = int(ni_i)
                            if ni_i not in chosen_n:
                                tier = 1 if ni_i in tail1_set else (2 if ni_i in tail5_set else 3)
                                rec, wr = neg_pairs[ni_i]
                                b_items.append((rec, wr, tier))
                    # Split by token budget while preserving mixed classes
                    if len(b_items) <= max_bsz:
                        batches.append(b_items)
                    else:
                        pos_sub = [it for it in b_items if it[0].is_disrupt]
                        neg_sub = [it for it in b_items if not it[0].is_disrupt]
                        n_sub = max(1, math.ceil(len(b_items) / float(max_bsz)))
                        for si in range(n_sub):
                            sub = pos_sub[si::n_sub] + neg_sub[si::n_sub]
                            if sub:
                                batches.append(sub)
            else:
                all_items = [(p[0], p[1], 0) for p in tr_pairs]
                batches.append(all_items)

            for b in batches:
                maxT = max(min(len(it[0].feat), max_len) for it in b)
                # Respect token budget by trimming maxT slightly only if needed
                B = len(b)
                if B * maxT > tok_budget * 2 and maxT > 128:
                    maxT = max(128, (tok_budget * 2) // max(1, B))
                xb = torch.zeros((B, maxT, d_in), dtype=torch.float32, device=dev)
                zjb = torch.zeros((B, maxT), dtype=torch.float32, device=dev)
                y3b = torch.zeros((B, maxT, 3), dtype=torch.float32, device=dev)
                w3b = torch.zeros((B, maxT, 3), dtype=torch.float32, device=dev)
                mb = torch.zeros((B, maxT), dtype=torch.bool, device=dev)
                pool_mb = torch.zeros((B, maxT), dtype=torch.bool, device=dev)
                is_e3_row = torch.zeros(B, dtype=torch.bool, device=dev)
                yd = torch.zeros(B, dtype=torch.float32, device=dev)
                rw = torch.zeros(B, dtype=torch.float32, device=dev)
                tiers = torch.zeros(B, dtype=torch.int64, device=dev)
                e3_hybrid_on = bool(getattr(cfg, "v11_enable_e3_hybrid_adv_label", False))

                for bi, (s, wr, tier) in enumerate(b):
                    Lf = len(s.feat)
                    if Lf <= maxT:
                        sl = slice(0, Lf)
                    elif s.is_disrupt:
                        sl = slice(Lf - maxT, Lf)
                    else:
                        pk_i = getattr(s, "peak_idx", -1)
                        if peak_crop_p > 0.0 and pk_i >= 0 and float(rng.random()) < peak_crop_p:
                            jitter = int(rng.integers(-maxT // 3, maxT // 3 + 1))
                            st0 = int(np.clip(pk_i - maxT // 2 + jitter, 0, Lf - maxT))
                        else:
                            st0 = int(rng.integers(0, Lf - maxT + 1))
                        sl = slice(st0, st0 + maxT)
                    f_s = s.feat[sl]
                    L = len(f_s)
                    xb[bi, :L] = torch.from_numpy(f_s)
                    zjb[bi, :L] = torch.from_numpy(s.z0[sl])
                    if isinstance(s, _TriViewV10SlowRecord) and s.y_3h is not None and s.w_3h is not None:
                        y3b[bi, :L] = torch.from_numpy(s.y_3h[sl])
                        w3b[bi, :L] = torch.from_numpy(s.w_3h[sl])
                    else:
                        ys_sl = torch.from_numpy(s.y_step[sl])
                        ws_sl = torch.from_numpy(s.st_w[sl])
                        y3b[bi, :L] = ys_sl.unsqueeze(-1).expand(L, 3)
                        w3b[bi, :L] = ws_sl.unsqueeze(-1).expand(L, 3)
                    mb[bi, :L] = True
                    row_e3 = bool(
                        e3_hybrid_on
                        and s.is_disrupt
                        and (
                            bool(getattr(s, "e3_hybrid_active", False))
                            or bool(((s.y_step < 0.5) & (s.st_w > 0.5)).any())
                        )
                    )
                    is_e3_row[bi] = row_e3
                    if row_e3:
                        # E3-annotated disruptive shot: restrict shot-level MIL & tail ranking
                        # strictly to verified positive precursor steps (zero gradient on early 0s / buffer!)
                        pool_mb[bi, :L] = torch.from_numpy(s.y_step[sl] > 0.5)
                    else:
                        pool_mb[bi, :L] = True
                    yd[bi] = 1.0 if s.is_disrupt else 0.0
                    rw[bi] = float(wr)
                    tiers[bi] = int(tier)

                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                    dm_3h = model.forward_seq_3h(xb)
                    if is_k:
                        # Average ensemble members BEFORE temporal pooling (parity with inference!)
                        lg_3h = (float(wp) * zjb[:, :, None, None] + dm_3h).float()  # (B, T, K, 3)
                        lg_blend_ens = (lg_3h * hw_t.view(1, 1, 1, 3)).sum(dim=-1).mean(dim=-1)  # (B, T)
                        y3_k = y3b.unsqueeze(2).expand_as(lg_3h)
                        w_st = (
                            rw[:, None, None, None]
                            * w3b.unsqueeze(2)
                            * mb[:, :, None, None].float()
                            * hw_t.view(1, 1, 1, 3)
                        ).expand_as(lg_3h)
                        loss_st = (
                            F.binary_cross_entropy_with_logits(lg_3h, y3_k, reduction="none") * w_st
                        ).sum() / w_st.sum().clamp_min(1e-6)
                    else:
                        lg_3h = (float(wp) * zjb.unsqueeze(-1) + dm_3h).float()  # (B, T, 3)
                        lg_blend_ens = (lg_3h * hw_t.view(1, 1, 3)).sum(dim=-1)  # (B, T)
                        w_st = rw[:, None, None] * w3b * mb.unsqueeze(-1).float() * hw_t.view(1, 1, 3)
                        loss_st = (
                            F.binary_cross_entropy_with_logits(lg_3h, y3b, reduction="none") * w_st
                        ).sum() / w_st.sum().clamp_min(1e-6)

                    # Smooth two-step confirmation pooling + density-normalized shot score
                    if lg_blend_ens.shape[1] >= 2:
                        z_2s = smooth_two_step_min_torch(lg_blend_ens, beta=beta_min)
                        mb_2s = mb[:, :-1] & mb[:, 1:]
                        pool_2s = pool_mb[:, :-1] & pool_mb[:, 1:]
                    else:
                        z_2s = lg_blend_ens
                        mb_2s = mb
                        pool_2s = pool_mb.clone()
                        # E3-annotated records ALWAYS require >=2 adjacent positive steps regardless of batch shape
                        if bool(is_e3_row.any().item()):
                            pool_2s[is_e3_row] = False
                    # Skip rows with zero valid 2-step pooling pairs cleanly (never fabricate dummy pairs!)
                    valid_pool_row = pool_2s.any(dim=1)
                    safe_pool_2s = pool_2s.clone()
                    if bool((~valid_pool_row).any().item()):
                        safe_pool_2s[~valid_pool_row, 0] = True

                    shot_sc = density_normalized_shot_pool_torch(z_2s, safe_pool_2s)
                    w_s = rw * torch.where(yd > 0.5, float(pos_w), 1.0) * valid_pool_row.float()
                    loss_mil = (
                        F.binary_cross_entropy_with_logits(shot_sc, yd, reduction="none") * w_s
                    ).sum() / w_s.sum().clamp_min(1e-6)

                    neg_m_all = yd < 0.5
                    if bool(neg_m_all.any().item()):
                        z_neg_m = z_2s[neg_m_all].masked_fill(~mb_2s[neg_m_all], -1e4)
                        tk = z_neg_m.topk(min(fp_topk, z_neg_m.shape[1]), dim=1).values
                        wn = rw[neg_m_all].view(-1, 1).expand_as(tk)
                        loss_fp = (
                            F.binary_cross_entropy_with_logits(tk, torch.zeros_like(tk), reduction="none") * wn
                        ).sum() / wn.sum().clamp_min(1e-6)
                    else:
                        loss_fp = shot_sc.sum() * 0.0

                    loss = loss_mil + w_st_loss * loss_st + w_fp_loss * loss_fp

                    # Global 1%/5%/10% tail pairwise margin ranking loss (requires >=2 valid pos & >=2 valid neg)
                    pos_m = (yd > 0.5) & valid_pool_row
                    neg_m = (yd < 0.5) & valid_pool_row
                    n_bp = int(pos_m.sum().item())
                    n_bn = int(neg_m.sum().item())
                    if w_tail_loss > 0.0 and n_bp >= 2 and n_bn >= 2:
                        pos_sc = shot_sc[pos_m]
                        pos_rw = rw[pos_m]
                        neg_sc = shot_sc[neg_m]
                        neg_rw = rw[neg_m]
                        neg_tiers = tiers[neg_m]

                        def _pair_loss(
                            sel_mask: torch.Tensor,
                            _neg_sc: torch.Tensor = neg_sc,
                            _neg_rw: torch.Tensor = neg_rw,
                            _pos_sc: torch.Tensor = pos_sc,
                            _pos_rw: torch.Tensor = pos_rw,
                        ) -> torch.Tensor | None:
                            if not bool(sel_mask.any().item()):
                                return None
                            ns = _neg_sc[sel_mask]
                            nw = _neg_rw[sel_mask]
                            diff = margin_t + ns[:, None] - _pos_sc[None, :]
                            pw_mat = nw[:, None] * _pos_rw[None, :]
                            return (F.softplus(diff) * pw_mat).sum() / pw_mat.sum().clamp_min(1e-6)

                        # Nested tails: tier 1 (top 1%), tier <= 2 (top 5%), tier <= 3 (top 10%)
                        m1 = (neg_tiers == 1) if k1 > 0 else torch.zeros_like(neg_tiers, dtype=torch.bool)
                        m5 = (neg_tiers >= 1) & (neg_tiers <= 2)
                        m10 = (neg_tiers >= 1) & (neg_tiers <= 3)

                        l1 = _pair_loss(m1)
                        l5 = _pair_loss(m5)
                        l10 = _pair_loss(m10)
                        if l10 is None:
                            # Fallback to top-25% batch normals if bank not yet ranked
                            kb = max(2, math.ceil(0.25 * n_bn))
                            top_idx = neg_sc.topk(min(kb, n_bn)).indices
                            fb = torch.zeros(n_bn, dtype=torch.bool, device=dev)
                            fb[top_idx] = True
                            l10 = _pair_loss(fb)

                        w1_eff = float(cfg.v11_tail_w1) if l1 is not None else 0.0
                        w5_eff = float(cfg.v11_tail_w5) + (float(cfg.v11_tail_w1) if l1 is None else 0.0)
                        w10_eff = float(cfg.v11_tail_w10)
                        num = shot_sc.sum() * 0.0
                        den = 0.0
                        if l1 is not None and w1_eff > 0.0:
                            num = num + w1_eff * l1
                            den += w1_eff
                        if l5 is not None and w5_eff > 0.0:
                            num = num + w5_eff * l5
                            den += w5_eff
                        if l10 is not None and w10_eff > 0.0:
                            num = num + w10_eff * l10
                            den += w10_eff
                        if den > 0.0:
                            loss = loss + w_tail_loss * (num / den)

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
                u = 0.45 * float(roc_auc_score(vy >= 1, vs)) + 0.55 * _compute_pauc_norm(vy >= 1, vs, 0.10)
                if u > bu:
                    bu = u
                    bst = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}

        if bst is not None:
            model.load_state_dict(bst)
        model.eval()
        return model

    def _consolidated_triview_rsi_refit(self, current_rank: int) -> dict[str, Any]:
        tel = super()._consolidated_triview_rsi_refit(current_rank)
        if not tel.get("refit_happened", False):
            return tel

        # Apply C1 explicit decay to stored prior weight if enabled
        if bool(self.cfg.v11_enable_c1_explicit_decay):
            self._triview_w_prior = self._effective_triview_prior_w(int(self.memory.n_target_total))
            tel["triview_w_prior"] = float(self._triview_w_prior)

        # Fix 4: Per-version positive-affine normalization (Codex Amendment 5)
        if bool(self.cfg.v11_enable_version_affine_calib):
            hist = self._triview_records[-max(16, int(self.cfg.triview_max_history_shots)) :]
            norm_recs = [r for r in hist if not r.is_disrupt]
            if len(norm_recs) >= 4 and len(self._triview_fold_bundles) > 0:
                n_h = len(norm_recs)
                hl = max(1.0, float(self.cfg.triview_recency_half_life))
                r_base = float(self.cfg.triview_recency_base)
                r_gain = float(self.cfg.triview_recency_gain)
                wts = np.array(
                    [r_base + r_gain * math.exp(-float(n_h - 1 - i) / hl) for i in range(n_h)],
                    dtype=np.float64,
                )
                # Fold-clean OOF normal two-step peaks using held-out fold bundle per normal shot
                oof_pks = np.zeros(n_h, dtype=np.float64)
                by_fk: dict[int, list[int]] = {}
                n_f = len(self._triview_fold_bundles)
                for idx_r, r in enumerate(norm_recs):
                    fk = int(self._oof_fold_map.get(r.shot_id, idx_r % n_f)) % n_f
                    by_fk.setdefault(fk, []).append(idx_r)
                for fk, idxs in by_fk.items():
                    sub_recs = [norm_recs[i] for i in idxs]
                    raw_pks = self._eval_triview_bundle_shots(
                        self._triview_fold_bundles[fk], sub_recs, float(self._triview_w_prior)
                    )
                    sc_mil = float(self._mil_scale_oof_n) if self.cfg.enable_iqr_scale_alignment else 1.0
                    oof_pks[idxs] = apply_shift_scale_alignment(
                        raw_pks, float(self._mil_q84_oof_n), sc_mil, float(self.cfg.logit_clip)
                    )
                w_sum = float(np.sum(wts))
                n_eff = float((w_sum * w_sum) / max(float(np.sum(wts * wts)), 1e-12))
                m_hat = _weighted_quantile_np(oof_pks, wts, float(self.cfg.v11_affine_center_q))
                q75 = _weighted_quantile_np(oof_pks, wts, 0.75)
                q25 = _weighted_quantile_np(oof_pks, wts, 0.25)
                s_min = float(self.cfg.v11_affine_scale_min)
                s_max = float(self.cfg.v11_affine_scale_max)
                s_hat = float(np.clip((q75 - q25) / 1.349, s_min, s_max))
                lam = float(n_eff / (n_eff + float(self.cfg.v11_affine_shrink_k)))
                if not self._v11_affine_initialized:
                    self._v11_affine_m = float(m_hat)
                    self._v11_affine_s = float(s_hat)
                    self._v11_affine_initialized = True
                else:
                    self._v11_affine_m = float(lam * m_hat + (1.0 - lam) * self._v11_affine_m)
                    log_s = lam * math.log(max(s_hat, 1e-6)) + (1.0 - lam) * math.log(max(self._v11_affine_s, 1e-6))
                    self._v11_affine_s = float(np.clip(math.exp(log_s), s_min, s_max))
                tel["v11_affine_m"] = float(self._v11_affine_m)
                tel["v11_affine_s"] = float(self._v11_affine_s)
                tel["v11_affine_neff"] = float(n_eff)
        return tel

    def score_shot(self, *args: Any, **kwargs: Any) -> Any:
        shot_arg = args[0] if len(args) > 0 else kwargs.get("shot_data", kwargs.get("X"))
        X_arr = shot_arg.X if hasattr(shot_arg, "X") else shot_arg
        # Strict WM grid validation if wm_targets provided
        wm_targets = kwargs.get("wm_targets", None)
        if wm_targets is not None and self.cfg.time_policy == "physical_v1" and X_arr is not None:
            validate_wm_grid(wm_targets, self.cfg, len(X_arr))

        # Fix 2: Apply consistent causal/neutral ip_band encoding during live scoring
        mode = str(self.cfg.v11_ip_band_mode).lower()
        if mode != "legacy" and X_arr is not None:
            raw_band = kwargs.get("ip_band", "unknown")
            kwargs["ip_band"] = compute_causal_ip_band_encoding(
                X_arr,
                str(raw_band),
                mode=mode,
                stride=int(self.cfg.stride),
            )

        out = super().score_shot(*args, **kwargs)

        # Fix 4: Apply per-version positive-affine calibration to live logits
        if bool(self.cfg.v11_enable_version_affine_calib) and self._v11_affine_initialized:
            clip_v = float(self.cfg.logit_clip)
            out.total_logit = np.clip(
                (np.asarray(out.total_logit, dtype=np.float64) - self._v11_affine_m) / max(self._v11_affine_s, 1e-6),
                -clip_v,
                clip_v,
            )
            out.probs = 1.0 / (1.0 + np.exp(-np.clip(out.total_logit, -30.0, 30.0)))
        return out


# ---------------------------------------------------------------------------
# Engine & Study Runner (`PhysTTWMv11Engine`, `run_v11_study`)
# ---------------------------------------------------------------------------


def _filter_valid_v11_overrides(overrides: dict[str, Any] | None) -> dict[str, Any]:
    if not overrides:
        return {}
    valid = set(PhysTTWMv11Config.__dataclass_fields__.keys())
    return {k: v for k, v in overrides.items() if k in valid}


class PhysTTWMv11Engine(PhysTTWMv10Engine):
    """Strict `predict -> seal -> reveal -> update` online engine for `PhysTT-WM v11`."""

    def _reset_state(self) -> None:
        super()._reset_state()
        cfg = self.v10_cfg
        ov = _filter_valid_v11_overrides(cfg.model_overrides)
        ov["deadline_ms"] = float(cfg.deadline_ms)
        ov["horizon_ms"] = int(cfg.horizon_ms)
        ov["stride"] = int(cfg.stride)
        ov["seed"] = int(cfg.seed)

        base_v10 = self.model
        base_fields = {
            k: getattr(base_v10.cfg, k)
            for k in PhysTTWMv10Config.__dataclass_fields__
            if hasattr(base_v10.cfg, k)
        }
        base_fields.update(ov)
        v11_cfg = PhysTTWMv11Config(**base_fields)
        _validate_v11_config(v11_cfg)
        base_v10.__class__ = PhysTTWMv11Model
        base_v10.cfg = v11_cfg
        base_v10._v11_affine_m = 0.0
        base_v10._v11_affine_s = 1.0
        base_v10._v11_affine_initialized = False
        base_v10._v11_tail_diag = {}
        base_v10._v11_active_reveal_adv_ms = None
        self.model = base_v10


def run_v11_study(
    *,
    preset: str = "v11_sota_neutral",
    ablation_mode: str = "M3_full_wm_dual",
    cohort: str = "dev",
    stride: int = 5,
    horizon_ms: int = 20,
    time_policy: str = "legacy",
    alpha_target: float = 0.158,
    alpha_ceiling: float = 0.182,
    seed: int = 137,
    device: str = "cuda",
    source_ckpt_path: Path | None = None,
    out_dir: Path | None = None,
    max_shots: int | None = None,
    use_cache_only: bool = False,
    deterministic: bool = False,
    progress_every: int = 60,
    extra_model_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a zero-leakage chronological `PhysTT-WM v11` study on `dev` (`balanced360`) or `s2` (`S2_ext2593`)."""
    t0 = time.perf_counter()
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if ablation_mode not in WM_ABLATION_MODES:
        raise ValueError(f"Unknown ablation_mode={ablation_mode}")
    if cohort not in COHORT_SPLIT_MAP:
        raise ValueError(f"Unknown cohort={cohort}")

    split_key, shot_ids = resolve_cohort_shots(cohort, max_shots=int(max_shots or 0))
    ckpt_path = Path(source_ckpt_path) if source_ckpt_path is not None else DEFAULT_V8_CKPT_PATH
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Source checkpoint not found: {ckpt_path}")

    ov = build_v11_preset_overrides(
        preset,
        stride=int(stride),
        horizon_ms=int(horizon_ms),
        time_policy=str(time_policy),
    )
    if extra_model_overrides:
        ov.update(extra_model_overrides)
    ov["seed"] = int(seed)
    ov["device"] = str(device)

    if out_dir is None:
        out_dir = DEFAULT_V11_OUT_ROOT / f"{cohort}_{preset}_{ablation_mode[:2]}_s{stride}_h{horizon_ms}_seed{seed}"
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    v10_ov = {
        k: v
        for k, v in ov.items()
        if k in PhysTTWMv10Config.__dataclass_fields__ and k not in ("horizon_ms", "stride", "seed", "device")
    }
    study_cfg = PhysTTWMv10StudyConfig.for_v10(
        preset="v10_2_sota",
        ablation_mode=ablation_mode,
        cohort=cohort,
        horizon_ms=int(horizon_ms),
        stride=int(stride),
        seed=int(seed),
        alpha_target=float(alpha_target),
        device=str(device),
        model_overrides=v10_ov,
        run_name=f"v11_{preset}_{ablation_mode}_{cohort}_s{stride}_h{horizon_ms}_seed{seed}",
    )
    study_cfg.model_overrides.update(ov)

    ea_spec = get_tokamak_spec("EAST")
    prov = _build_provider_for_cohort(cohort, use_cache_only=bool(use_cache_only))
    scales = prov.get_source_scales(stride=int(stride), source_device="J-TEXT")
    src_model = PhysTTWMModel.load(
        ckpt_path,
        ablation_mode=ablation_mode,
        config_overrides={"device": str(device)},
        device_spec=ea_spec,
    )

    print(
        f"\n=== PhysTT-WM v11 | preset={preset} mode={ablation_mode} cohort={split_key} ({len(shot_ids)} shots) "
        f"stride={stride} H={horizon_ms} policy={time_policy} seed={seed} device={src_model.device} ===",
        flush=True,
    )
    engine = PhysTTWMv11Engine(src_model, scales, study_cfg, provider=prov, target_spec=ea_spec)
    ledger_stem = out_dir / split_key
    res = engine.run_stream(
        shot_ids,
        ledger_stem=ledger_stem,
        progress_every=int(progress_every),
    )

    res["v11_preset"] = preset
    res["v11_time_policy"] = time_policy
    res["checkpoint_path"] = str(ckpt_path)
    res["checkpoint_sha256"] = file_sha256(ckpt_path)
    res["wall_sec"] = float(time.perf_counter() - t0)
    save_json(out_dir / "metrics.json", res)

    iss_path = ledger_stem.parent / f"{ledger_stem.name}_issued.jsonl.gz"
    sco_path = ledger_stem.parent / f"{ledger_stem.name}_scored.jsonl.gz"
    audit = verify_sealed_ledger_full(iss_path, sco_path)
    if not audit["verified"]:
        raise RuntimeError(f"Sealed ledger SHA-256 verification FAILED: {audit}")

    print("  " + compact_line(f"v11/{preset}/{ablation_mode}", res["metrics"], res["runtime"]), flush=True)
    return res


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run PhysTT-WM v11 Pure-Transformer SOTA study")
    p.add_argument("--preset", type=str, default="v11_sota_neutral", choices=list(V11_PRESETS))
    p.add_argument("--mode", type=str, default="M3_full_wm_dual", choices=list(WM_ABLATION_MODES))
    p.add_argument("--cohort", type=str, default="dev", choices=list(COHORT_SPLIT_MAP.keys()))
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--horizon-ms", type=int, default=20)
    p.add_argument("--time-policy", type=str, default="legacy", choices=["legacy", "physical_v1"])
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--ckpt", type=str, default=str(DEFAULT_V8_CKPT_PATH))
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--max-shots", type=int, default=0)
    p.add_argument("--use-cache-only", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_v11_study(
        preset=args.preset,
        ablation_mode=args.mode,
        cohort=args.cohort,
        stride=int(args.stride),
        horizon_ms=int(args.horizon_ms),
        time_policy=args.time_policy,
        seed=int(args.seed),
        device=args.device,
        source_ckpt_path=Path(args.ckpt),
        out_dir=(Path(args.out_dir) if args.out_dir else None),
        max_shots=(int(args.max_shots) if int(args.max_shots) > 0 else None),
        use_cache_only=bool(args.use_cache_only),
        deterministic=bool(args.deterministic),
    )

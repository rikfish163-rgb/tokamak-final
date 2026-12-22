"""Pure-Transformer / Pure-Neural `PhysTT-WM v10` Upgrade over Sealed v8 (`phys_transformer_wm.py`).

100% pure PyTorch `torch.nn.Module` (ZERO tree models, ZERO future leakage, cryptographic
SHA-256 `predict -> seal -> reveal -> update` ledger verification). Subclasses and wraps sealed
`PhysTTWMModel` & `PhysTTWMEngine` without mutating any sealed v8 file, exposing all 4 forensic
root-cause upgrades behind explicit boolean flags for clean 1-hypothesis-at-a-time Hillclimb:

  1. `enable_oof_parity_and_fast_refit` (H1):
     - Eliminates stale cached `delta_b2_ttt` / `wm_res_logit` replay and redundant
       `apply_wm_v7_intrashot` calls inside `PhysTTWMv10OOFScorer` during `T6.recalibrate()`.
     - Deduplicates OOF scoring per unique `shot_id` across T6's 6 segments (~6x OOF speedup)
       and enables faster late refit cadence (`refit_every_late = 32` vs v8 `75`).
     - Preserves exact OOF-to-live scale parity (`M2` exact `0.0` offset; `M3` causal scalar
       live-vs-slow normal peak offset, zero per-step stale replay).
  2. `enable_iqr_scale_alignment` (H2):
     - Replaces shift-only `z - q84_oof_n` with robust shift+scale alignment computed strictly
       from revealed past OOF normals: `(z - q84_oof_n) / clip(iqr_oof_n / iqr_ref, 0.70, 2.0)`.
     - Stabilizes cross-refit and cross-era (`E2 -> E3`) score amplitude and `T6` `tau` variance.
  3. `enable_monotone_pathway_and_3horizon` (H3):
     - Adds pure-neural `MonotonePathwayPLEHead`: 5 isolated physical pathway residual MLPs
       (`P1..P5` from `PATHWAY_INDICES_V5`) enforcing exact `MONOTONE=+1` (and `-1`) monotonicity
       via `F.softplus` non-negative weight constraints + monotone `tanh` activations + bounded
       output `bound * tanh(x / bound)`, weighted at `pathway_weight = 0.18`.
     - Upgrades slow views (`RealMLPPLEV10` `0.40`, `CausalTransformerV10` `0.35`, re-enabled
       `FTGroupTransformerV10` `0.25`, and `MonotonePathwayPLEHead` `0.18`) to 3-horizon
       multi-task heads (`fls=0.45`, `imm=0.35` on `0..100 ms`, `pre=0.20` on `100..400 ms`).
     - Uses multi-scale strictly causal `TempCtx` (`25 ms delta`, `100 ms max`, `50-vs-250 ms`
       sustained trajectory) inside the slow input.
  4. `enable_unstarved_wm_ttt_gate` (H4):
     - Drives `WorldModelIntraTTT` Quiet-Gate strictly from the SHA-256 frozen J-TEXT source
       backbone's calm-zone logit (`source_core`, `v0_scale=1.0, v0_shift=0.0`) + WM forecast
       innovation, eliminating post-refit TTT starvation (`8.55 -> 0.51` steps/shot in v8).
     - Applies a strictly causal Non-Negative Surge Guard (`delta_intra >= -0.05` soft floor
       during elevated hazard) so intra-shot WM-TTT never suppresses borderline `M2` catches.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import argparse
import copy
import math
import sys
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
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

from adaptive_transfer.data_io import load_east_splits
from adaptive_transfer.protocol_eval import eligible_mask
from phys_sota.engine import _two_step_envelope
from phys_sota.models_fast_slow import (
    N_PATHWAYS,
    OnlineCausalNormalRCE,
    PathwayRiskOutput,
    estimate_target_precursor_onset,
)
from phys_sota.phys_transformer import (
    PhysTTRiskOutput,
    _compute_pauc_norm,
    _compute_phystt_component_shares,
)
from phys_sota.phys_transformer_ple import N_TEMP_CTX_DIM, compute_causal_temp_ctx_np
from phys_sota.phys_transformer_v5 import (
    N_THEOREM_GROUPS,
    compute_causal_temp_ctx_torch,
)
from phys_sota.phys_transformer_v6 import _compute_tpr_at_fpr_np
from phys_sota.phys_transformer_wm import (
    N_WM_CHANNELS,
    N_WM_GROUPS,
    WM_ABLATION_MODES,
    CausalTransformerV2,
    FTGroupTransformerV2,
    PhysTTWMConfig,
    PhysTTWMModel,
    PhysTTWMOOFScorer,
    PhysTTWMRiskOutput,
    RealMLPPLEV2,
    WorldModelIntraTTT,
    _build_triview_features,
    _fit_triview_knots,
    _TriViewSlowRecord,
    _v1_rsi_schedule,
    _weighted_quantile_np,
    apply_wm_v7_intrashot,
    phystt_wm_rsi_schedule,
)
from phys_sota.physics_features import (
    IDX_FEAT_COHERENCE,
    PATHWAY_NAMES,
    PhysicsSourceScales,
    TokamakSpec,
    get_tokamak_spec,
)
from phys_sota.physics_theorems import (
    MONOTONE_CONSTRAINTS_V5,
    N_FEATURES_V5,
    PATHWAY_INDICES_V5,
)
from phys_sota.run_wm_s2_study import (
    PhysTTWMEngine,
    PhysTTWMStudyConfig,
    WMDataProvider,
    compact_line,
    file_sha256,
    save_json,
    verify_sealed_ledger_full,
)
from phys_sota.thresholds_multi import BaseThresholdPolicy, make_threshold_policy
from phys_sota.world_model_targets import WorldModelTargets

# ---------------------------------------------------------------------------
# Constants, Presets & Default Paths
# ---------------------------------------------------------------------------

V10_PRESETS: tuple[str, ...] = (
    "v8_parity",
    "h1_oof_refit",
    "h2_scale_align",
    "h3_mono_3h_ft",
    "v10_full",
    "v10_2_sota",
    "v10_3_sota",
)

V10_PRESET_FLAGS: dict[str, dict[str, bool]] = {
    "v8_parity": {
        "enable_oof_parity_and_fast_refit": False,
        "enable_iqr_scale_alignment": False,
        "enable_monotone_pathway_and_3horizon": False,
        "enable_unstarved_wm_ttt_gate": False,
    },
    "h1_oof_refit": {
        "enable_oof_parity_and_fast_refit": True,
        "enable_iqr_scale_alignment": False,
        "enable_monotone_pathway_and_3horizon": False,
        "enable_unstarved_wm_ttt_gate": False,
    },
    "h2_scale_align": {
        "enable_oof_parity_and_fast_refit": True,
        "enable_iqr_scale_alignment": True,
        "enable_monotone_pathway_and_3horizon": False,
        "enable_unstarved_wm_ttt_gate": False,
    },
    "h3_mono_3h_ft": {
        "enable_oof_parity_and_fast_refit": True,
        "enable_iqr_scale_alignment": True,
        "enable_monotone_pathway_and_3horizon": True,
        "enable_unstarved_wm_ttt_gate": False,
    },
    "v10_full": {
        "enable_oof_parity_and_fast_refit": True,
        "enable_iqr_scale_alignment": True,
        "enable_monotone_pathway_and_3horizon": True,
        "enable_unstarved_wm_ttt_gate": True,
    },
    "v10_2_sota": {
        "enable_oof_parity_and_fast_refit": True,
        "enable_iqr_scale_alignment": True,
        "enable_monotone_pathway_and_3horizon": True,
        "enable_unstarved_wm_ttt_gate": True,
    },
    "v10_3_sota": {
        "enable_oof_parity_and_fast_refit": True,
        "enable_iqr_scale_alignment": True,
        "enable_monotone_pathway_and_3horizon": True,
        "enable_unstarved_wm_ttt_gate": True,
    },
}

V10_PRESET_EXTRA_OVERRIDES: dict[str, dict[str, Any]] = {
    "v10_2_sota": {
        "v10_guard_preserve_calib": True,
        "v10_v1_skip_iqr_rescore": True,
        "v10_v1_fixed_scale": 1.65,
        "v10_v1_q84_ema": 0.45,
        "v1_early_blend_weight": 0.55,
        "v1_slow_blend_weight": 0.35,
        "v10_hard_neg_peak_crop_prob": 0.75,
        "v10_pauc_rank_weight": 0.25,
        "v10_pauc_hard_neg_frac": 0.35,
        "v10_triview_prior_w_floor": 0.18,
        "v10_oof_intra_offset_quantile": 0.78,
        "v10_ttt_surge_floor": -0.25,
        "v10_fast_eval_chunks": True,
        "min_support_per_class": 4,
        "v10_refit_every_early": 16,
        "v10_refit_every_mid": 32,
        "v10_refit_every_late": 50,
        "triview_epochs": 12,
        "triview_prior_decay_shots": 140.0,
    },
    "v10_3_sota": {
        "v10_guard_preserve_calib": True,
        "v10_v1_skip_iqr_rescore": True,
        "v10_v1_fixed_scale": 1.65,
        "v10_v1_q84_ema": 0.45,
        "v1_early_blend_weight": 0.55,
        "v1_slow_blend_weight": 0.35,
        "v10_hard_neg_peak_crop_prob": 0.75,
        "v10_pauc_rank_weight": 0.18,
        "v10_pauc_hard_neg_frac": 0.35,
        "v10_triview_prior_w_floor": 0.18,
        "v10_oof_intra_offset_quantile": 0.80,
        "v10_full_shot_oof_peak_parity": True,
        "v10_ttt_surge_floor": -0.25,
        "v10_fast_eval_chunks": True,
        "min_support_per_class": 4,
        "v10_refit_every_early": 16,
        "v10_refit_every_mid": 32,
        "v10_refit_every_late": 50,
        "triview_epochs": 12,
        "triview_max_history_shots": 1400,
        "triview_prior_decay_shots": 140.0,
    },
}

DEFAULT_V8_CKPT_PATH: Path = (
    _THIS_DIR / "results_transformer_v8_wm" / "checkpoints" / "phystt_wm_h20_jtext.pt"
).resolve()
DEFAULT_V10_OUT_ROOT: Path = (_THIS_DIR / "results_transformer_v10_sota").resolve()

COHORT_SPLIT_MAP: dict[str, str] = {
    "dev": "balanced360",
    "dev421": "dev421",
    "s2": "S2_ext2593",
}


# ---------------------------------------------------------------------------
# Configuration (`PhysTTWMv10Config`)
# ---------------------------------------------------------------------------


@dataclass
class PhysTTWMv10Config(PhysTTWMConfig):
    """Configuration for `PhysTT-WM v10` with 4 surgical Hillclimb flags."""

    # --- 4 Surgical Hillclimb Flags (all False == exact sealed v8 parity) ---
    enable_oof_parity_and_fast_refit: bool = False
    enable_iqr_scale_alignment: bool = False
    enable_monotone_pathway_and_3horizon: bool = False
    enable_unstarved_wm_ttt_gate: bool = False

    # --- Flag 1: Fast OOF Parity & Responsive Refit Cadence ---
    v10_refit_every_early: int = 22
    v10_refit_every_mid: int = 32
    v10_refit_mid_after_shots: int = 160
    v10_refit_every_late: int = 32
    v10_refit_late_after_shots: int = 400
    v10_oof_intra_offset_window: int = 32
    v10_oof_intra_offset_shrink_k: float = 6.0
    v10_oof_intra_offset_clip_lo: float = -0.50
    v10_oof_intra_offset_clip_hi: float = 1.00

    # --- Flag 2: Robust OOF Normal Shift + IQR Scale Alignment ---
    iqr_scale_clip_lo: float = 0.70
    iqr_scale_clip_hi: float = 2.00
    iqr_ref_floor: float = 0.35
    iqr_shrink_n: float = 16.0

    # --- Flag 3: Pure-Neural 3-Horizon + Monotone Pathway PLE + FTGroup + TempCtx ---
    v10_w_realmlp: float = 0.40
    v10_w_causal_tf: float = 0.35
    v10_w_ft_group: float = 0.25
    v10_pathway_weight: float = 0.18
    v10_pathway_hidden: int = 32
    v10_pathway_bound: float = 4.50
    v10_pathway_dropout: float = 0.20
    v10_head_fls_weight: float = 0.45
    v10_head_imm_weight: float = 0.35
    v10_head_pre_weight: float = 0.20
    v10_imm_horizon_ms: float = 100.0
    v10_imm_tau_ms: float = 45.0
    v10_pre_lo_ms: float = 100.0
    v10_pre_hi_ms: float = 400.0
    v10_use_r6_temp_ctx: bool = True

    # --- Flag 4: Unstarved Frozen-Backbone WM-TTT Quiet-Gate + Non-Neg Surge Guard ---
    v10_ttt_quiet_gate_source: float = 1.60
    v10_ttt_elevated_hazard_thr: float = -0.35
    v10_ttt_hazard_ramp_width: float = 0.50
    v10_ttt_surge_floor: float = -0.05

    # --- Hillclimb Iter 2 (`v10_2_sota`) Surgical Fixes & Throughput Levers ---
    v10_guard_preserve_calib: bool = False
    v10_v1_skip_iqr_rescore: bool = False
    v10_v1_fixed_scale: float = 1.0
    v10_v1_q84_ema: float = 1.0
    v10_hard_neg_peak_crop_prob: float = 0.0
    v10_pauc_rank_weight: float = 0.0
    v10_pauc_hard_neg_frac: float = 0.35
    v10_triview_prior_w_floor: float = 0.0
    v10_oof_intra_offset_quantile: float = 0.50
    v10_full_shot_oof_peak_parity: bool = False
    v10_fast_eval_chunks: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.iqr_scale_clip_lo <= 0.0 or self.iqr_scale_clip_lo > self.iqr_scale_clip_hi:
            raise ValueError(
                f"Invalid IQR scale clip range: [{self.iqr_scale_clip_lo}, {self.iqr_scale_clip_hi}]"
            )
        if not (0.0 <= float(self.v10_pathway_weight) <= 1.0):
            raise ValueError(f"v10_pathway_weight must be in [0, 1], got {self.v10_pathway_weight}")
        if float(self.v10_pathway_bound) <= 0.0:
            raise ValueError(f"v10_pathway_bound must be > 0, got {self.v10_pathway_bound}")

    def v10_flags_dict(self) -> dict[str, bool]:
        return {
            "enable_oof_parity_and_fast_refit": bool(self.enable_oof_parity_and_fast_refit),
            "enable_iqr_scale_alignment": bool(self.enable_iqr_scale_alignment),
            "enable_monotone_pathway_and_3horizon": bool(self.enable_monotone_pathway_and_3horizon),
            "enable_unstarved_wm_ttt_gate": bool(self.enable_unstarved_wm_ttt_gate),
        }

    def effective_horizon_weights(self) -> tuple[float, float, float]:
        w0 = max(0.0, float(self.v10_head_fls_weight))
        w1 = max(0.0, float(self.v10_head_imm_weight))
        w2 = max(0.0, float(self.v10_head_pre_weight))
        tot = w0 + w1 + w2
        if tot <= 1e-9:
            return (0.45, 0.35, 0.20)
        return (w0 / tot, w1 / tot, w2 / tot)

    def effective_refit_cadence(self, n_tot: int) -> int:
        if self.enable_oof_parity_and_fast_refit:
            if n_tot < int(self.v10_refit_mid_after_shots):
                return max(1, int(self.v10_refit_every_early))
            if n_tot < int(self.v10_refit_late_after_shots):
                return max(1, int(self.v10_refit_every_mid))
            return max(1, int(self.v10_refit_every_late))
        if n_tot < int(self.refit_mid_after_shots):
            return max(1, int(self.refit_every_early))
        if n_tot < int(self.refit_late_after_shots):
            return max(1, int(self.refit_every_mid))
        return max(1, int(self.refit_every_late))

    @classmethod
    def for_preset(
        cls,
        preset: str,
        *,
        mode: str = "M3_full_wm_dual",
        **overrides: Any,
    ) -> PhysTTWMv10Config:
        if preset not in V10_PRESET_FLAGS:
            raise ValueError(f"Unknown preset={preset!r}; expected one of {V10_PRESETS}")
        base = PhysTTWMConfig.for_ablation(mode)
        merged = asdict(base)
        merged.update(V10_PRESET_FLAGS[preset])
        merged.update(V10_PRESET_EXTRA_OVERRIDES.get(preset, {}))
        merged.update(overrides)
        return cls(**merged)


def _filter_valid_v10_overrides(overrides: Mapping[str, Any]) -> dict[str, Any]:
    valid_k = set(asdict(PhysTTWMv10Config()).keys())
    return {k: v for k, v in overrides.items() if k in valid_k}


# ---------------------------------------------------------------------------
# Strictly Causal Multi-Scale `TempCtx` (25ms delta, 100ms max, 50-vs-250ms)
# ---------------------------------------------------------------------------


def compute_causal_temp_ctx_v10_np(
    p_prior: np.ndarray,
    g_prior: np.ndarray,
    *,
    stride: int = 5,
) -> np.ndarray:
    """Strictly causal 24-dim `TempCtx`: `cur`, `25 ms delta`, `100 ms max`, `50-vs-250 ms` sustained.

    Uses left-edge `S[:1]` replication so prefix truncation `[:t_cut]` is bit-identical (`0.0` diff)
    for every `t_cut`.
    """
    s = max(1, int(stride))
    delta_steps = max(1, round(25.0 / float(s)))       # 5 @ stride=5
    max_window_steps = max(1, round(100.0 / float(s)))  # 20 @ stride=5
    short_mean_steps = max(1, round(50.0 / float(s)))   # 10 @ stride=5
    long_mean_steps = max(short_mean_steps, round(250.0 / float(s)))  # 50 @ stride=5
    return compute_causal_temp_ctx_np(
        p_prior,
        g_prior,
        delta_steps=delta_steps,
        max_window_steps=max_window_steps,
        short_mean_steps=short_mean_steps,
        long_mean_steps=long_mean_steps,
    )


# ---------------------------------------------------------------------------
# Flag 2: Robust Causal Shift + IQR Scale Alignment
# ---------------------------------------------------------------------------


def compute_weighted_iqr_alignment(
    norm_peaks: np.ndarray,
    norm_weights: np.ndarray,
    *,
    iqr_ref: float,
    clip_lo: float = 0.70,
    clip_hi: float = 2.00,
    iqr_floor: float = 0.35,
    shrink_n: float = 16.0,
) -> tuple[float, float, float]:
    """Compute `(q84_oof_n, iqr_oof_n, scale_factor)` strictly from revealed past OOF normals.

    `scale_factor = clip(iqr_eff / max(iqr_ref, iqr_floor), clip_lo, clip_hi)` where `iqr_eff`
    smoothly shrinks `iqr_oof_n = max(iqr_floor, q75 - q25)` toward `iqr_ref` for small `n < shrink_n`.
    """
    ref_iqr = max(float(iqr_floor), float(iqr_ref))
    vals = np.asarray(norm_peaks, dtype=np.float64)
    wts = np.asarray(norm_weights, dtype=np.float64)
    valid = np.isfinite(vals) & np.isfinite(wts) & (wts > 0.0)
    vals = vals[valid]
    wts = wts[valid]
    n = len(vals)
    if n == 0:
        return 0.0, ref_iqr, 1.0
    q84 = _weighted_quantile_np(vals, wts, 0.84)
    if n < 4:
        return float(q84), ref_iqr, 1.0
    q75 = _weighted_quantile_np(vals, wts, 0.75)
    q25 = _weighted_quantile_np(vals, wts, 0.25)
    iqr_raw = max(float(iqr_floor), float(q75 - q25))
    w_emp = min(1.0, float(n) / max(1.0, float(shrink_n)))
    iqr_eff = w_emp * iqr_raw + (1.0 - w_emp) * ref_iqr
    scale = float(np.clip(iqr_eff / ref_iqr, float(clip_lo), float(clip_hi)))
    return float(q84), float(iqr_raw), scale


def apply_shift_scale_alignment(
    z: np.ndarray,
    q84: float,
    scale: float,
    clip_v: float,
) -> np.ndarray:
    """Apply `(z - q84) / scale` with safe positive floor and symmetric logit clip."""
    sc = max(1e-3, float(scale))
    return np.clip((np.asarray(z, dtype=np.float64) - float(q84)) / sc, -float(clip_v), float(clip_v))


# ---------------------------------------------------------------------------
# Flag 3: Pure-Neural 3-Horizon Multi-Task Targets & Monotone Pathway PLE Head
# ---------------------------------------------------------------------------


def build_v10_3horizon_step_targets(
    times: np.ndarray,
    *,
    is_disrupt: bool,
    down_time: float | None,
    fls_onset_ms: float | None,
    cfg: PhysTTWMv10Config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal post-reveal `(idx, y_3h: (L,3), w_3h: (L,3))` for `[fls, imm, pre]`.

    - `fls` (0): standard FLS lead window `[0, max(fls_onset_ms, 45 ms)]` (fallback `300 ms`)
    - `imm` (1): immediate `0..100 ms` fast-rising VDE/disruption surge (exp-weighted toward onset)
    - `pre` (2): pre-cursor `100..400 ms` early trend
    """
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
        mask = times <= float(down_time) - deadline_ms * 1e-3
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            idx = np.arange(max(1, n - 6), dtype=np.int64)
        L = len(idx)
        lead_ms = (float(down_time) - times[idx]) * 1000.0

        # Head 0: FLS window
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

        # Head 1: Immediate 0..100 ms surge (exponentially up-weighted near disruption onset)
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

        # Head 2: Precursor 100..400 ms early trend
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


class _SingleMonotonePathwayMLP(nn.Module):
    """One strictly isolated monotone-constrained PLE residual MLP for a single physics pathway.

    Guarantees exact monotonicity wrt every `m_j == +1` (`d f / d x_j >= 0`) and `m_j == -1`
    (`d f / d x_j <= 0`) channel by:
      - Negating `-1` inputs so all monotone inputs share non-decreasing orientation;
      - Enforcing strictly positive linear weights via `F.softplus(W_raw)` on every layer
        touched by monotone channels;
      - Using strictly increasing smooth `torch.tanh` activations (never non-monotone SiLU/Mish
        and never variance-dividing LayerNorm/RMSNorm on the monotone path!).
    Unconstrained (`m_j == 0`) features enter ONLY the first hidden pre-activation via an
    unconstrained weight matrix, preserving exact partial-derivative signs on all monotone channels.
    """

    def __init__(
        self,
        pos_cols: Sequence[int],
        neg_cols: Sequence[int],
        free_cols: Sequence[int],
        n_basis: int,
        d_hid: int = 32,
        n_horizons: int = 3,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.register_buffer("pos_idx", torch.tensor(list(pos_cols), dtype=torch.long))
        self.register_buffer("neg_idx", torch.tensor(list(neg_cols), dtype=torch.long))
        self.register_buffer("free_idx", torch.tensor(list(free_cols), dtype=torch.long))
        self.n_basis = int(n_basis)
        self.d_hid = max(8, int(d_hid))
        self.n_horizons = int(n_horizons)
        self.drop_p = float(dropout)

        d_mono = (len(pos_cols) + len(neg_cols)) * self.n_basis
        d_free = len(free_cols) * self.n_basis
        self.d_mono = d_mono
        self.d_free = d_free

        if d_mono > 0:
            self.w1_mono_raw = nn.Parameter(torch.empty(self.d_hid, d_mono))
            self.w_skip_raw = nn.Parameter(torch.full((self.n_horizons, d_mono), -5.0))
            nn.init.normal_(self.w1_mono_raw, mean=-2.2, std=0.35)
        else:
            self.register_parameter("w1_mono_raw", None)
            self.register_parameter("w_skip_raw", None)

        if d_free > 0:
            self.w1_free = nn.Parameter(torch.empty(self.d_hid, d_free))
            nn.init.normal_(self.w1_free, mean=0.0, std=0.08)
        else:
            self.register_parameter("w1_free", None)

        self.b1 = nn.Parameter(torch.zeros(self.d_hid))
        self.w2_raw = nn.Parameter(torch.empty(self.d_hid, self.d_hid))
        nn.init.normal_(self.w2_raw, mean=-2.2, std=0.35)
        self.b2 = nn.Parameter(torch.zeros(self.d_hid))

        self.w_out_raw = nn.Parameter(torch.full((self.n_horizons, self.d_hid), -4.5))
        self.b_out = nn.Parameter(torch.zeros(self.n_horizons))

    def forward(self, u_all: torch.Tensor) -> torch.Tensor:
        """`u_all`: `(N, 65, n_basis)` non-decreasing PLE+tail basis -> `(N, n_horizons)`."""
        n = u_all.shape[0]
        parts_m: list[torch.Tensor] = []
        if self.pos_idx.numel() > 0:
            parts_m.append(u_all.index_select(1, self.pos_idx).reshape(n, -1))
        if self.neg_idx.numel() > 0:
            parts_m.append(-u_all.index_select(1, self.neg_idx).reshape(n, -1))

        pre1 = self.b1.unsqueeze(0).expand(n, -1)
        u_mono: torch.Tensor | None = None
        if parts_m and self.w1_mono_raw is not None:
            u_mono = torch.cat(parts_m, dim=-1)
            w1_m = F.softplus(self.w1_mono_raw) / math.sqrt(float(max(1, self.d_mono)))
            pre1 = pre1 + F.linear(u_mono, w1_m)
        if self.free_idx.numel() > 0 and self.w1_free is not None:
            u_free = u_all.index_select(1, self.free_idx).reshape(n, -1)
            pre1 = pre1 + F.linear(u_free, self.w1_free)

        h1 = torch.tanh(pre1)
        if self.training and self.drop_p > 0.0:
            h1 = F.dropout(h1, p=self.drop_p, training=True)

        w2 = F.softplus(self.w2_raw) / math.sqrt(float(self.d_hid))
        h2 = torch.tanh(F.linear(h1, w2, self.b2))
        if self.training and self.drop_p > 0.0:
            h2 = F.dropout(h2, p=self.drop_p, training=True)

        w_out = F.softplus(self.w_out_raw) / math.sqrt(float(self.d_hid))
        out = F.linear(h2, w_out, self.b_out)
        if u_mono is not None and self.w_skip_raw is not None:
            w_sk = F.softplus(self.w_skip_raw) / math.sqrt(float(max(1, self.d_mono)))
            out = out + F.linear(u_mono, w_sk)
        return out


class MonotonePathwayPLEHead(nn.Module):
    """5 Isolated Monotone-Bounded Physical Pathway Residual MLPs (`P1..P5`, pure PyTorch, 0 trees).

    - Reads strictly the first 65 `phys65_v5` channels (`x[..., :65]`) so it works seamlessly
      either standalone on `(B, T, 65)` or inside the TriView `(B, T, 105|110)` bundle.
    - Guarantees exact monotonicity (`x_hi >= x_lo => f(x_hi) >= f(x_lo)`) on ALL 60 `MONOTONE=+1`
      channels (including all 14 physics theorem & 1 kHz microstructure channels `51..64`) and
      exact non-increasing monotonicity on `MONOTONE=-1` (`idx=6`).
    - Smoothly bounded via `bound * tanh(x / bound)` with 3-horizon output `[fls, imm, pre]`.
    """

    def __init__(
        self,
        med: np.ndarray,
        iqr: np.ndarray,
        knots: np.ndarray,
        *,
        d_hid: int = 32,
        bound: float = 4.50,
        dropout: float = 0.20,
        horizon_weights: tuple[float, float, float] = (0.45, 0.35, 0.20),
    ) -> None:
        super().__init__()
        med_65 = np.asarray(med[:N_FEATURES_V5], dtype=np.float32)
        iqr_65 = np.maximum(np.asarray(iqr[:N_FEATURES_V5], dtype=np.float32), 0.25)
        kn_65 = np.asarray(knots[:N_FEATURES_V5], dtype=np.float32)

        self.register_buffer("med", torch.tensor(med_65, dtype=torch.float32))
        self.register_buffer("iqr", torch.tensor(iqr_65, dtype=torch.float32))
        self.register_buffer("k_lo", torch.tensor(kn_65[:, :-1], dtype=torch.float32))
        self.register_buffer(
            "k_w", torch.tensor(np.maximum(kn_65[:, 1:] - kn_65[:, :-1], 1e-3), dtype=torch.float32)
        )
        hw = np.asarray(horizon_weights, dtype=np.float32)
        hw = hw / max(float(hw.sum()), 1e-6)
        self.register_buffer("horizon_weights", torch.tensor(hw, dtype=torch.float32))
        self.bound = float(max(0.5, bound))
        n_basis = int(kn_65.shape[1])  # 1 (xs) + n_bins (8) = 9

        mlps: list[_SingleMonotonePathwayMLP] = []
        for p_name in PATHWAY_NAMES:
            cols = PATHWAY_INDICES_V5[p_name]
            pos_c = [c for c in cols if MONOTONE_CONSTRAINTS_V5[c] == 1]
            neg_c = [c for c in cols if MONOTONE_CONSTRAINTS_V5[c] == -1]
            free_c = [c for c in cols if MONOTONE_CONSTRAINTS_V5[c] == 0]
            mlps.append(
                _SingleMonotonePathwayMLP(
                    pos_c,
                    neg_c,
                    free_c,
                    n_basis=n_basis,
                    d_hid=d_hid,
                    n_horizons=3,
                    dropout=dropout,
                )
            )
        self.pathway_mlps = nn.ModuleList(mlps)
        self.pathway_scale_raw = nn.Parameter(torch.zeros(N_PATHWAYS, 3))
        self.global_bias = nn.Parameter(torch.zeros(3))

    def _forward_flat_3h(self, x65_flat: torch.Tensor) -> torch.Tensor:
        z = (x65_flat - self.med) / self.iqr
        xs = z / torch.sqrt(1.0 + (z / 3.0).pow(2))
        ple = ((xs.unsqueeze(-1) - self.k_lo) / self.k_w).clamp(0.0, 1.0) - 0.5
        u_all = torch.cat([xs.unsqueeze(-1), ple], dim=-1)  # (N, 65, n_basis)

        p_scales = F.softplus(self.pathway_scale_raw)  # (5, 3), strictly > 0
        raw_3h = self.global_bias.unsqueeze(0).expand(u_all.shape[0], -1)
        for p_idx, mlp in enumerate(self.pathway_mlps):
            raw_3h = raw_3h + mlp(u_all) * p_scales[p_idx].unsqueeze(0)
        return self.bound * torch.tanh(raw_3h / self.bound)

    def forward_seq_3h(self, x: torch.Tensor) -> torch.Tensor:
        """Return bounded monotone 3-horizon logits `(B, T, 3)` (strictly pointwise/causal)."""
        B, T, _ = x.shape
        if B == 0 or T == 0:
            return torch.empty((B, T, 3), dtype=x.dtype, device=x.device)
        x65 = x[..., :N_FEATURES_V5].reshape(B * T, N_FEATURES_V5)
        if self.training or B > 1:
            return self._forward_flat_3h(x65).reshape(B, T, 3)
        bt = B * T
        pad = (-bt) % 64
        xp = F.pad(x65, (0, 0, 0, pad)) if pad else x65
        parts = [self._forward_flat_3h(xp[i : i + 64]) for i in range(0, xp.shape[0], 64)]
        return torch.cat(parts, dim=0)[:bt].reshape(B, T, 3)

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        """Return 3-horizon blended monotone residual `(B, T)`."""
        h3 = self.forward_seq_3h(x)
        return (h3 * self.horizon_weights.view(1, 1, 3)).sum(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_seq(x)


class CausalTransformerV10(CausalTransformerV2):
    """3-Horizon Multi-Task Upgrade of `CausalTransformerV2` (`fls=0.45, imm=0.35, pre=0.20`)."""

    def __init__(
        self,
        d_in: int,
        med: np.ndarray,
        iqr: np.ndarray,
        knots: np.ndarray,
        d_model: int = 96,
        n_heads: int = 4,
        dropout: float = 0.25,
        horizon_weights: tuple[float, float, float] = (0.45, 0.35, 0.20),
        window_len: int = 32,
        conv_dilations: tuple[int, int, int] = (1, 3, 9),
    ) -> None:
        super().__init__(
            d_in,
            med,
            iqr,
            knots,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            window_len=window_len,
            conv_dilations=conv_dilations,
        )
        self.head = nn.Linear(d_model, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        hw = np.asarray(horizon_weights, dtype=np.float32)
        hw = hw / max(float(hw.sum()), 1e-6)
        self.register_buffer("horizon_weights", torch.tensor(hw, dtype=torch.float32))

    def forward_seq_3h(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.med) / self.iqr
        xs = z / torch.sqrt(1.0 + (z / 3.0).pow(2))
        ple = ((xs.unsqueeze(-1) - self.k_lo) / self.k_w).clamp(0.0, 1.0) - 0.5
        f = torch.cat([xs.unsqueeze(-1), ple], dim=-1).reshape(x.shape[0], x.shape[1], -1) * self.feat_scale
        T = x.shape[1]
        if not self.training:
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
        return 10.0 * torch.tanh(self.head(self.out_norm(h)) / 10.0)

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        h3 = self.forward_seq_3h(x)
        return (h3 * self.horizon_weights.view(1, 1, 3)).sum(dim=-1)


class FTGroupTransformerV10(FTGroupTransformerV2):
    """3-Horizon Multi-Task Upgrade of `FTGroupTransformerV2` (cross-physics-group Transformer)."""

    def __init__(
        self,
        d_in: int,
        med: np.ndarray,
        iqr: np.ndarray,
        knots: np.ndarray,
        d_tok: int = 48,
        n_heads: int = 4,
        dropout: float = 0.25,
        horizon_weights: tuple[float, float, float] = (0.45, 0.35, 0.20),
        eval_chunk_bt: int = 256,
    ) -> None:
        super().__init__(d_in, med, iqr, knots, d_tok=d_tok, n_heads=n_heads, dropout=dropout)
        self.eval_chunk_bt = max(64, int(eval_chunk_bt))
        self.head = nn.Linear(d_tok * 2, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        hw = np.asarray(horizon_weights, dtype=np.float32)
        hw = hw / max(float(hw.sum()), 1e-6)
        self.register_buffer("horizon_weights", torch.tensor(hw, dtype=torch.float32))

    def forward_seq_3h(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        z = (x - self.med) / self.iqr
        xs = z / torch.sqrt(1.0 + (z / 3.0).pow(2))
        ple = ((xs.unsqueeze(-1) - self.k_lo) / self.k_w).clamp(0.0, 1.0) - 0.5
        f_all = torch.cat([xs.unsqueeze(-1), ple], dim=-1).reshape(B * T, x.shape[2], -1)
        BT = B * T
        chunk_bt = 16384 if self.training else (4096 if B > 1 else self.eval_chunk_bt)
        pad = (-BT) % chunk_bt if (not self.training and B == 1 and BT > 0) else 0
        f_run = F.pad(f_all, (0, 0, 0, 0, 0, pad)) if pad else f_all
        pooled_chunks = []
        for i0 in range(0, f_run.shape[0], chunk_bt):
            fa = f_run[i0 : i0 + chunk_bt]
            nc = fa.shape[0]
            toks = [
                tok_fn(fa[:, a:b, :].reshape(nc, -1))
                for (a, b), tok_fn in zip(self.group_slices, self.tokenizers)
            ]
            seq = torch.cat([self.cls_tok.expand(nc, -1, -1), torch.stack(toks, dim=1)], dim=1) + self.pos_emb
            out = self.enc(seq)
            pooled_chunks.append(torch.cat([out[:, 0, :], out[:, 1:, :].mean(dim=1)], dim=-1))
        pooled = torch.cat(pooled_chunks, dim=0)[:BT].reshape(B, T, -1)
        ht = self.t_norm(pooled).transpose(1, 2)
        pooled = pooled + self.t_mix(torch.cat([self._cc(ht, self.c1), self._cc(ht, self.c2)], dim=1).transpose(1, 2))
        return 10.0 * torch.tanh(self.head(pooled) / 10.0)

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        h3 = self.forward_seq_3h(x)
        return (h3 * self.horizon_weights.view(1, 1, 3)).sum(dim=-1)


class RealMLPPLEV10(RealMLPPLEV2):
    """3-Horizon Multi-Task Upgrade of `RealMLPPLEV2` (BatchEnsemble `K=8` sharp PLE MLP)."""

    def __init__(
        self,
        d_in: int,
        med: np.ndarray,
        iqr: np.ndarray,
        knots: np.ndarray,
        k: int = 8,
        d_hid: int = 160,
        dropout: float = 0.28,
        horizon_weights: tuple[float, float, float] = (0.45, 0.35, 0.20),
    ) -> None:
        super().__init__(d_in, med, iqr, knots, k=k, d_hid=d_hid, dropout=dropout)
        self.head_w = nn.Parameter(torch.zeros(k, d_hid, 3))
        self.head_b = nn.Parameter(torch.zeros(k, 3))
        hw = np.asarray(horizon_weights, dtype=np.float32)
        hw = hw / max(float(hw.sum()), 1e-6)
        self.register_buffer("horizon_weights", torch.tensor(hw, dtype=torch.float32))

    def _forward_core_3h(self, f_bt: torch.Tensor) -> torch.Tensor:
        h0 = F.mish(self.in_n(self.in_w(f_bt)))
        h0 = F.dropout(h0, p=self.drop, training=self.training)
        h = h0.unsqueeze(1) + F.mish(
            self.n1(self.w1(h0.unsqueeze(1) * self.r1.unsqueeze(0)) * self.s1.unsqueeze(0))
        )
        h = F.dropout(h, p=self.drop, training=self.training)
        h = h + F.mish(self.n2(self.w2(h * self.r2.unsqueeze(0)) * self.s2.unsqueeze(0)))
        h = F.dropout(h, p=self.drop, training=self.training)
        lg = torch.einsum("nkd,kdh->nkh", h, self.head_w) + self.head_b.unsqueeze(0)
        return 10.0 * torch.tanh(lg / 10.0)

    def forward_seq_3h(self, x: torch.Tensor) -> torch.Tensor:
        """Return `(B, T, K, 3)` 3-horizon ensemble logits."""
        B, T, _ = x.shape
        z = (x - self.med) / self.iqr
        xs = z / torch.sqrt(1.0 + (z / 3.0).pow(2))
        ple = ((xs.unsqueeze(-1) - self.k_lo) / self.k_w).clamp(0.0, 1.0) - 0.5
        f = torch.cat([xs.unsqueeze(-1), ple], dim=-1).reshape(B * T, -1) * self.feat_scale
        if self.training or B > 1 or B * T == 0:
            return self._forward_core_3h(f).reshape(B, T, self.head_b.shape[0], 3)
        pad = (-(B * T)) % 64
        f_pad = F.pad(f, (0, 0, 0, pad)) if pad else f
        parts = [self._forward_core_3h(f_pad[i : i + 64]) for i in range(0, f_pad.shape[0], 64)]
        return torch.cat(parts, dim=0)[: B * T].reshape(B, T, self.head_b.shape[0], 3)

    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
        h3k = self.forward_seq_3h(x)  # (B, T, K, 3)
        return (h3k * self.horizon_weights.view(1, 1, 1, 3)).sum(dim=-1)


@dataclass
class _TriViewV10SlowRecord(_TriViewSlowRecord):
    y_3h: np.ndarray | None = None  # (L, 3) float32
    w_3h: np.ndarray | None = None  # (L, 3) float32
    peak_idx: int = -1              # Strictly revealed peak step index for hard-negative centering


# ---------------------------------------------------------------------------
# Flag 1: Fast OOF-Parity Scorer (`PhysTTWMv10OOFScorer`)
# ---------------------------------------------------------------------------


class PhysTTWMv10OOFScorer(PhysTTWMOOFScorer):
    """Fast, exact OOF-parity scorer for `T6_smooth_oof_logit_pid`.

    Fixes all 3 v8 OOF flaws when `enable_oof_parity_and_fast_refit=True`:
      1. ZERO `apply_wm_v7_intrashot` calls inside `T6.recalibrate()` (~4,036s saved!).
      2. ZERO stale per-shot `cached["delta_b2_ttt"]` / `cached["wm_res_logit"]` replay.
      3. Per-`shot_id` deduplication across T6's 6 candidate segments (evaluates each cached shot
         ONCE up to `max(s0 + L_seg)` instead of 6x separately!).
      4. Uses identical shift+scale alignment (`q84`, `scale`) and causal `TempCtx` as live `score_shot`.
    """

    def __init__(self, model: PhysTTWMv10Model) -> None:
        super().__init__(model)
        self.v10_model: PhysTTWMv10Model = model

    def _score_segments_batched(
        self,
        X_all: np.ndarray,
        seg_slices: Sequence[tuple[int, int]],
        *,
        shot_ids: np.ndarray | None = None,
        ensemble_states: Sequence[Mapping[str, torch.Tensor]] | None = None,
        triview_bundle_idx: int | None = None,
    ) -> np.ndarray:
        cfg = self.v10_model.cfg
        if not cfg.enable_oof_parity_and_fast_refit:
            return super()._score_segments_batched(
                X_all,
                seg_slices,
                shot_ids=shot_ids,
                ensemble_states=ensemble_states,
                triview_bundle_idx=triview_bundle_idx,
            )

        n_total = len(X_all)
        if n_total == 0:
            return np.empty(0, dtype=np.float64)
        out = np.zeros(n_total, dtype=np.float64)
        net = self.v10_model.net
        dev = self.v10_model.device
        clip_v = float(cfg.logit_clip)

        use_triview = bool(cfg.use_slow_inter and cfg.use_triview_slow)
        fold_bundles = self.v10_model._triview_fold_bundles if use_triview else []
        has_triview_trained = bool(use_triview and self.v10_model._version > 0 and len(fold_bundles) > 0)
        has_slow = bool(
            cfg.use_slow_inter
            and self.v10_model._version > 0
            and (has_triview_trained or (not use_triview and net.head.slow_shot_mil is not None))
        )

        n_tot_revealed = int(self.v10_model.memory.n_target_total)
        w_p_tv = float(self.v10_model._triview_w_prior) if has_triview_trained else float(cfg.triview_prior_w0)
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

        v1_states = self.v10_model._v1_oof_states if (use_triview and cfg.use_v1_pathway_slow) else []
        has_v1_trained = bool(has_slow and len(v1_states) > 0)
        q84_v0, sc_v0 = self.v10_model._current_v0_q84_and_scale()
        q84_mil = float(self.v10_model._mil_q84_oof_n) if has_triview_trained else 0.0
        sc_mil = float(self.v10_model._mil_scale_oof_n) if (has_triview_trained and cfg.enable_iqr_scale_alignment) else 1.0
        q84_v1 = float(self.v10_model._v1_q84_oof_n) if has_v1_trained else 0.0
        sc_v1 = float(self.v10_model._v1_scale_oof_n) if (has_v1_trained and cfg.enable_iqr_scale_alignment) else 1.0
        w_v1 = self.v10_model._v1_blend_weight(n_tot_revealed) if has_v1_trained else 0.0
        r_b2_v1 = int(self.v10_model._active_r_b2)
        pos_cap_v1 = float(self.v10_model._active_pos_cap)
        neg_cap_v1 = float(self.v10_model._active_neg_cap)
        m3_intra_offset = self.v10_model._current_m3_oof_intra_offset()

        if net.training:
            net.eval()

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

        def _eval_v1_from_h1(h1_in: torch.Tensor, xb_in: torch.Tensor, fmb_in: torch.Tensor) -> np.ndarray:
            if not has_v1_trained:
                return np.zeros(h1_in.shape[1], dtype=np.float64)
            if triview_bundle_idx is not None and 0 <= triview_bundle_idx < len(v1_states):
                sts_use = [v1_states[triview_bundle_idx]]
            else:
                sts_use = v1_states
            bd_v = net.tokenizer.encode_universal_basis_and_prior(xb_in, fault_masks=fmb_in, slow_mono_delta=None)
            tc_v = compute_causal_temp_ctx_torch(bd_v["s_path"], bd_v["s_glob"])
            return self.v10_model._eval_v1_seq(
                h1_in,
                bd_v,
                tc_v,
                sts_use,
                r_b2=r_b2_v1,
                pos_cap=pos_cap_v1,
                neg_cap=neg_cap_v1,
            )

        oof_cache = self.v10_model._oof_normal_cache

        # Deduplicate cached segments by shot_id -> evaluate each shot ONCE up to max(s0 + L_seg)!
        cached_by_sid: dict[int, list[tuple[int, int, int, int]]] = {}
        uncached_by_len: dict[int, list[tuple[int, int]]] = {}
        for lo, hi in seg_slices:
            L_seg = hi - lo
            if L_seg <= 0:
                continue
            sid = -1 if shot_ids is None else int(shot_ids[lo])
            cached = oof_cache.get(sid)
            s0 = None if cached is None else self._match_seg_in_shot(cached["X"], X_all[lo:hi])
            if cached is None or s0 is None:
                uncached_by_len.setdefault(L_seg, []).append((lo, hi))
            else:
                cached_by_sid.setdefault(sid, []).append((lo, hi, s0, s0 + L_seg))

        with torch.no_grad():
            for sid, seg_items in cached_by_sid.items():
                cached = oof_cache[sid]
                full_len = len(cached["X"])
                max_end = full_len if bool(cfg.v10_full_shot_oof_peak_parity) else max(end_i for _, _, _, end_i in seg_items)
                Xc = cached["X"][:max_end]
                fmc = cached["fm"][:max_end]
                zj = cached["z_jtext"][:max_end].astype(np.float64, copy=False)
                ps = cached["p_slow"][:max_end].astype(np.float64, copy=False)
                th = cached["thm"][:max_end].astype(np.float64, copy=False)

                if use_triview:
                    if has_triview_trained:
                        p_mod_c = cached.get("p_mod", ps)[:max_end]
                        tc_tv_c = cached.get("tc_triview")
                        if tc_tv_c is not None and len(tc_tv_c) >= max_end:
                            tc_tv_c = tc_tv_c[:max_end]
                        else:
                            tc_tv_c = self.v10_model._compute_slow_temp_ctx(p_mod_c, zj)
                        grp_c = cached.get("group_scores")
                        if grp_c is not None and len(grp_c) >= max_end:
                            grp_c = grp_c[:max_end]
                        else:
                            grp_c = np.zeros((max_end, N_WM_GROUPS), dtype=np.float32)
                        feat_c = _build_triview_features(
                            Xc,
                            fmc,
                            p_mod_c,
                            th,
                            zj,
                            self.v10_model._encode_ip_band_for_triview(Xc, str(cached.get("ip_band", "unknown"))),
                            tc_precomp=tc_tv_c,
                            group_scores=(grp_c if cfg.use_fast_intra else None),
                            include_wm_groups=bool(cfg.use_fast_intra),
                        )
                        dm_tv = _eval_triview_feat_np(feat_c)
                        z_mil_raw = np.clip(w_p_tv * zj + alpha_tv * dm_tv, -clip_v, clip_v)
                        z_mil_al = apply_shift_scale_alignment(z_mil_raw, q84_mil, sc_mil, clip_v)
                        if has_v1_trained:
                            h1_v1 = torch.from_numpy(cached["h1_prefix"][:max_end]).to(dev).unsqueeze(0)
                            xb_v1 = torch.from_numpy(Xc).to(dev).unsqueeze(0)
                            fm_v1 = torch.from_numpy(fmc).to(dev).unsqueeze(0)
                            z_v1_raw = _eval_v1_from_h1(h1_v1, xb_v1, fm_v1)
                            z_v1_al = apply_shift_scale_alignment(z_v1_raw, q84_v1, sc_v1, clip_v)
                            slow_seq = np.clip(w_v1 * z_v1_al + (1.0 - w_v1) * z_mil_al, -clip_v, clip_v)
                        else:
                            slow_seq = z_mil_al
                    else:
                        slow_seq = apply_shift_scale_alignment(zj, q84_v0, sc_v0, clip_v)
                else:
                    slow_seq = np.clip(zj, -clip_v, clip_v)

                if m3_intra_offset != 0.0:
                    slow_seq = np.clip(slow_seq + m3_intra_offset, -clip_v, clip_v)

                if bool(cfg.v10_full_shot_oof_peak_parity) and len(slow_seq) >= 2 and seg_items:
                    # Strictly causal full-shot OOF peak parity: eliminates T6's 6-segment peak underestimation
                    # when a new model refit shifts a normal shot's peak outside its old candidate segments.
                    full_pk = float(np.max(_two_step_envelope(slow_seq)))
                    best_seg_pk = -1e9
                    best_seg_idx = 0
                    for idx_s, (_, _, s0, end_i) in enumerate(seg_items):
                        seg_arr = slow_seq[s0:end_i]
                        pk_s = float(np.max(_two_step_envelope(seg_arr))) if len(seg_arr) >= 2 else float(np.max(seg_arr))
                        if pk_s > best_seg_pk:
                            best_seg_pk = pk_s
                            best_seg_idx = idx_s
                    gap_pk = max(0.0, full_pk - best_seg_pk)
                    for idx_s, (lo, hi, s0, end_i) in enumerate(seg_items):
                        if idx_s == best_seg_idx and gap_pk > 0.0:
                            out[lo:hi] = np.clip(slow_seq[s0:end_i] + gap_pk, -clip_v, clip_v)
                        else:
                            out[lo:hi] = slow_seq[s0:end_i]
                else:
                    for lo, hi, s0, end_i in seg_items:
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
                    pm_b = src_b["p_logits"].detach().cpu().numpy().astype(np.float64)
                    th_b = src_b["thm_contrib"].detach().cpu().numpy().astype(np.float64)

                    for k, (lo, hi) in enumerate(spans[b0:b1]):
                        if use_triview:
                            if has_triview_trained:
                                fm_u = np.ones((L_u, 3), dtype=np.float32)
                                tc_u = self.v10_model._compute_slow_temp_ctx(pm_b[k], zj_b[k])
                                feat_u = _build_triview_features(
                                    batch_np[b0 + k],
                                    fm_u,
                                    pm_b[k],
                                    th_b[k],
                                    zj_b[k],
                                    self.v10_model._encode_ip_band_for_triview(batch_np[b0 + k], "unknown"),
                                    tc_precomp=tc_u,
                                    group_scores=None,
                                    include_wm_groups=bool(cfg.use_fast_intra),
                                )
                                dm_u = _eval_triview_feat_np(feat_u)
                                z_mil_u = apply_shift_scale_alignment(
                                    np.clip(w_p_tv * zj_b[k] + alpha_tv * dm_u, -clip_v, clip_v),
                                    q84_mil,
                                    sc_mil,
                                    clip_v,
                                )
                                if has_v1_trained:
                                    z_v1_u = apply_shift_scale_alignment(
                                        _eval_v1_from_h1(h1_b[k : k + 1], xb[b0 + k : b0 + k + 1], fmb[k : k + 1]),
                                        q84_v1,
                                        sc_v1,
                                        clip_v,
                                    )
                                    s_k = np.clip(w_v1 * z_v1_u + (1.0 - w_v1) * z_mil_u, -clip_v, clip_v)
                                else:
                                    s_k = z_mil_u
                            else:
                                s_k = apply_shift_scale_alignment(zj_b[k], q84_v0, sc_v0, clip_v)
                        else:
                            s_k = np.clip(zj_b[k], -clip_v, clip_v)
                        if m3_intra_offset != 0.0:
                            s_k = np.clip(s_k + m3_intra_offset, -clip_v, clip_v)
                        out[lo:hi] = s_k
        return out


# ---------------------------------------------------------------------------
# Unified Pure-Neural `PhysTTWMv10Model`
# ---------------------------------------------------------------------------


class PhysTTWMv10Model(PhysTTWMModel):
    """`PhysTT-WM v10`: Pure-Transformer / Pure-Neural upgrade over sealed v8 (`PhysTTWMModel`)."""

    def __init__(
        self,
        config: PhysTTWMv10Config | None = None,
        *,
        device_spec: Any | None = None,
        ablation_mode: str | None = None,
        preset: str | None = None,
    ) -> None:
        if config is not None:
            cfg = copy.deepcopy(config)
        elif preset is not None:
            cfg = PhysTTWMv10Config.for_preset(preset, mode=(ablation_mode or "M3_full_wm_dual"))
        elif ablation_mode is not None:
            cfg = PhysTTWMv10Config.for_preset("v8_parity", mode=ablation_mode)
        else:
            cfg = PhysTTWMv10Config()

        super().__init__(config=cfg, device_spec=device_spec)
        self.cfg: PhysTTWMv10Config = cfg
        self.arch_name = "phystt_wm_v10"

        # Flag 2 (IQR Scale Alignment) state — strictly causal (revealed past normals only!)
        self._iqr_ref: float = self._compute_source_iqr_ref()
        self._mil_iqr_oof_n: float = self._iqr_ref
        self._mil_scale_oof_n: float = 1.0
        self._v1_iqr_oof_n: float = self._iqr_ref
        self._v1_scale_oof_n: float = 1.0

        # Flag 1 (OOF Parity) M3 live-vs-slow normal peak scalar offset (strictly causal post-reveal!)
        self._m3_intra_peak_deltas: deque[float] = deque(maxlen=max(8, int(cfg.v10_oof_intra_offset_window)))
        self._m3_intra_offset_regime: int = 0  # 0 for version==0, 1 for version>0
        self._v1_q84_ema_initialized: bool = False

    def _compute_source_iqr_ref(self) -> float:
        floor = float(self.cfg.iqr_ref_floor)
        pks = np.asarray(self.source_normal_peaks_, dtype=np.float64)
        pks = pks[np.isfinite(pks)]
        if len(pks) < 4:
            return max(floor, 1.0)
        q75 = float(np.quantile(pks, 0.75))
        q25 = float(np.quantile(pks, 0.25))
        return max(floor, q75 - q25)

    def _compute_slow_temp_ctx(self, p_mod: np.ndarray, z_jtext: np.ndarray) -> np.ndarray:
        if self.cfg.enable_monotone_pathway_and_3horizon and self.cfg.v10_use_r6_temp_ctx:
            return compute_causal_temp_ctx_v10_np(
                np.asarray(p_mod, dtype=np.float64),
                np.asarray(z_jtext, dtype=np.float64),
                stride=int(self.cfg.stride),
            ).astype(np.float32)
        return compute_causal_temp_ctx_np(
            np.asarray(p_mod, dtype=np.float64),
            np.asarray(z_jtext, dtype=np.float64),
        ).astype(np.float32)

    def _current_v0_q84_and_scale(self) -> tuple[float, float]:
        q84_v0 = self._current_v0_q84()
        if not self.cfg.enable_iqr_scale_alignment:
            return q84_v0, 1.0
        n_p = len(self._v0_norm_peaks)
        if n_p < 4:
            return q84_v0, 1.0
        arr = np.asarray(self._v0_norm_peaks, dtype=np.float64)
        wts = np.ones(n_p, dtype=np.float64)
        _, _, sc = compute_weighted_iqr_alignment(
            arr,
            wts,
            iqr_ref=self._iqr_ref,
            clip_lo=float(self.cfg.iqr_scale_clip_lo),
            clip_hi=float(self.cfg.iqr_scale_clip_hi),
            iqr_floor=float(self.cfg.iqr_ref_floor),
            shrink_n=float(self.cfg.iqr_shrink_n),
        )
        return q84_v0, sc

    def _current_m3_oof_intra_offset(self) -> float:
        """Strictly causal shrunk quantile `(peak_live - peak_slow)` on revealed M3 normal shots (`0.0` for M2)."""
        cfg = self.cfg
        if (not cfg.enable_oof_parity_and_fast_refit) or (not cfg.use_fast_intra) or (not cfg.use_slow_inter):
            return 0.0
        if not self._m3_intra_peak_deltas:
            return 0.0
        arr = np.asarray(self._m3_intra_peak_deltas, dtype=np.float64)
        n = len(arr)
        q = float(np.clip(cfg.v10_oof_intra_offset_quantile, 0.10, 0.95))
        stat = float(np.quantile(arr, q)) if abs(q - 0.50) > 1e-6 else float(np.median(arr))
        shrink = float(n) / float(n + max(1.0, float(cfg.v10_oof_intra_offset_shrink_k)))
        return float(
            np.clip(
                shrink * stat,
                float(cfg.v10_oof_intra_offset_clip_lo),
                float(cfg.v10_oof_intra_offset_clip_hi),
            )
        )

    def make_oof_scorer(self) -> PhysTTWMOOFScorer:
        if self.cfg.enable_oof_parity_and_fast_refit:
            return PhysTTWMv10OOFScorer(self)
        return super().make_oof_scorer()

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
        hw = cfg.effective_horizon_weights()
        if vname == "causal_tf":
            return CausalTransformerV10(
                d_in,
                med,
                iqr,
                knots,
                d_model=int(cfg.triview_d_model_causal),
                n_heads=4,
                dropout=0.25,
                horizon_weights=hw,
            ).to(self.device)
        if vname == "ft_group":
            return FTGroupTransformerV10(
                d_in,
                med,
                iqr,
                knots,
                d_tok=int(cfg.triview_d_tok_ft),
                n_heads=4,
                dropout=0.25,
                horizon_weights=hw,
                eval_chunk_bt=(2048 if cfg.v10_fast_eval_chunks else 256),
            ).to(self.device)
        if vname == "mono_pathway":
            return MonotonePathwayPLEHead(
                med,
                iqr,
                knots,
                d_hid=int(cfg.v10_pathway_hidden),
                bound=float(cfg.v10_pathway_bound),
                dropout=float(cfg.v10_pathway_dropout),
                horizon_weights=hw,
            ).to(self.device)
        return RealMLPPLEV10(
            d_in,
            med,
            iqr,
            knots,
            k=int(cfg.triview_realmlp_k),
            d_hid=int(cfg.triview_realmlp_d_hid),
            dropout=0.28,
            horizon_weights=hw,
        ).to(self.device)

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
        fls_onset_ms: float | None = None,
    ) -> _TriViewSlowRecord | None:
        if not self.cfg.enable_monotone_pathway_and_3horizon:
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
            )
        cfg = self.cfg
        n = len(X)
        if n == 0:
            return None
        tc_eff = tc_precomp if (tc_precomp is not None and len(tc_precomp) == n) else self._compute_slow_temp_ctx(p_mod, z_jtext)
        feat_full = _build_triview_features(
            X,
            fm,
            p_mod,
            thm_contrib,
            z_jtext,
            ip_band,
            tc_precomp=tc_eff,
            group_scores=(group_scores if cfg.use_fast_intra else None),
            include_wm_groups=bool(cfg.use_fast_intra),
        )
        zj_full = np.asarray(z_jtext, dtype=np.float32)
        idx, y_3h, w_3h = build_v10_3horizon_step_targets(
            times,
            is_disrupt=bool(is_disrupt),
            down_time=down_time,
            fls_onset_ms=fls_onset_ms,
            cfg=cfg,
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

        return _TriViewV10SlowRecord(
            shot_id=int(shot_id),
            rank=int(rank),
            is_disrupt=bool(is_disrupt),
            feat=feat_full[idx].astype(np.float32, copy=True),
            y_step=y_3h[:, 0].copy(),
            st_w=w_3h[:, 0].copy(),
            z0=zj_full[idx].astype(np.float32, copy=True),
            is_fp=is_fp,
            y_3h=y_3h,
            w_3h=w_3h,
            peak_idx=peak_idx,
        )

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
        if not self.cfg.enable_monotone_pathway_and_3horizon:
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
        max_bsz = (24 if cfg.v10_fast_eval_chunks else 16) if vname == "ft_group" else 24
        w_st_loss = float(cfg.triview_step_bce_weight)
        w_fp_loss = float(cfg.triview_fp_supp_weight)
        w_pauc_loss = max(0.0, float(cfg.v10_pauc_rank_weight))
        pauc_neg_frac = float(np.clip(cfg.v10_pauc_hard_neg_frac, 0.10, 1.0))
        peak_crop_p = float(np.clip(cfg.v10_hard_neg_peak_crop_prob, 0.0, 1.0))
        hw_t = torch.tensor(cfg.effective_horizon_weights(), dtype=torch.float32, device=dev)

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
                y3b = torch.zeros((B, maxT, 3), dtype=torch.float32, device=dev)
                w3b = torch.zeros((B, maxT, 3), dtype=torch.float32, device=dev)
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
                    yd[bi] = 1.0 if s.is_disrupt else 0.0
                    rw[bi] = float(wr)

                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                    dm_3h = model.forward_seq_3h(xb)  # (B, T, K, 3) for realmlp else (B, T, 3)
                    if is_k:
                        lg_3h = (float(wp) * zjb[:, :, None, None] + dm_3h).float()  # (B, T, K, 3)
                        lg_blend = (lg_3h * hw_t.view(1, 1, 1, 3)).sum(dim=-1)       # (B, T, K)
                        lg_m = lg_blend.masked_fill(~mb.unsqueeze(-1), -1e4)
                        shot_sc = 0.65 * lg_m.max(dim=1).values + 0.35 * (torch.logsumexp(lg_m * 2.5, dim=1) / 2.5)
                        yd_k = yd.unsqueeze(-1).expand_as(shot_sc)
                        w_s = (rw * torch.where(yd > 0.5, float(pos_w), 1.0)).unsqueeze(-1).expand_as(shot_sc)
                        loss_mil = (F.binary_cross_entropy_with_logits(shot_sc, yd_k, reduction="none") * w_s).sum() / w_s.sum().clamp_min(1e-6)

                        y3_k = y3b.unsqueeze(2).expand_as(lg_3h)
                        w_st = (
                            rw[:, None, None, None]
                            * w3b.unsqueeze(2)
                            * mb[:, :, None, None].float()
                            * hw_t.view(1, 1, 1, 3)
                        ).expand_as(lg_3h)
                        loss_st = (F.binary_cross_entropy_with_logits(lg_3h, y3_k, reduction="none") * w_st).sum() / w_st.sum().clamp_min(1e-6)

                        neg_m = yd < 0.5
                        if bool(neg_m.any().item()):
                            tk = lg_m[neg_m].topk(min(16, lg_m.shape[1]), dim=1).values
                            wn = rw[neg_m].view(-1, 1, 1).expand_as(tk)
                            loss_fp = (F.binary_cross_entropy_with_logits(tk, torch.zeros_like(tk), reduction="none") * wn).sum() / wn.sum().clamp_min(1e-6)
                        else:
                            loss_fp = lg_blend.sum() * 0.0
                    else:
                        lg_3h = (float(wp) * zjb.unsqueeze(-1) + dm_3h).float()      # (B, T, 3)
                        lg_blend = (lg_3h * hw_t.view(1, 1, 3)).sum(dim=-1)          # (B, T)
                        lg_m = lg_blend.masked_fill(~mb, -1e4)
                        shot_sc = 0.65 * lg_m.max(dim=1).values + 0.35 * (torch.logsumexp(lg_m * 2.5, dim=1) / 2.5)
                        w_s = rw * torch.where(yd > 0.5, float(pos_w), 1.0)
                        loss_mil = (F.binary_cross_entropy_with_logits(shot_sc, yd, reduction="none") * w_s).sum() / w_s.sum().clamp_min(1e-6)

                        w_st = rw[:, None, None] * w3b * mb.unsqueeze(-1).float() * hw_t.view(1, 1, 3)
                        loss_st = (F.binary_cross_entropy_with_logits(lg_3h, y3b, reduction="none") * w_st).sum() / w_st.sum().clamp_min(1e-6)

                        neg_m = yd < 0.5
                        if bool(neg_m.any().item()):
                            tk = lg_m[neg_m].topk(min(16, lg_m.shape[1]), dim=1).values
                            wn = rw[neg_m].view(-1, 1).expand_as(tk)
                            loss_fp = (F.binary_cross_entropy_with_logits(tk, torch.zeros_like(tk), reduction="none") * wn).sum() / wn.sum().clamp_min(1e-6)
                        else:
                            loss_fp = lg_blend.sum() * 0.0
                    loss = loss_mil + w_st_loss * loss_st + w_fp_loss * loss_fp
                    if w_pauc_loss > 0.0:
                        pos_m = yd > 0.5
                        if bool(pos_m.any().item()) and bool(neg_m.any().item()):
                            sc_shot_1d = shot_sc.mean(dim=-1) if is_k else shot_sc
                            pos_sc = sc_shot_1d[pos_m]
                            neg_sc = sc_shot_1d[neg_m]
                            k_hard = max(1, math.ceil(pauc_neg_frac * float(neg_sc.numel())))
                            neg_hard = neg_sc.topk(k_hard).values
                            # Direct low-FPR partial-AUC pairwise margin loss on top-35% hardest normals
                            diff_pn = 1.0 + neg_hard[:, None] - pos_sc[None, :]
                            loss = loss + w_pauc_loss * F.softplus(diff_pn).mean()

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

    def _consolidated_v1_refit(
        self,
        current_rank: int,
        *,
        fold_map: Mapping[int, int],
        n_folds: int,
    ) -> dict[str, Any]:
        """Extend v8 `V1_clean` refit to also compute strictly causal OOF normal IQR scale."""
        prev_v1_q84 = float(self._v1_q84_oof_n)
        v1_tel = super()._consolidated_v1_refit(current_rank, fold_map=fold_map, n_folds=n_folds)
        if not v1_tel.get("v1_fitted", False):
            return v1_tel
        cfg = self.cfg
        if (not cfg.enable_iqr_scale_alignment) or bool(cfg.v10_v1_skip_iqr_rescore):
            ema = float(np.clip(cfg.v10_v1_q84_ema, 0.05, 1.0))
            raw_q84 = float(self._v1_q84_oof_n)
            if self._v1_q84_ema_initialized and ema < 1.0:
                self._v1_q84_oof_n = float(ema * raw_q84 + (1.0 - ema) * prev_v1_q84)
            self._v1_q84_ema_initialized = True
            sc_fix = float(max(0.5, cfg.v10_v1_fixed_scale)) if cfg.enable_iqr_scale_alignment else 1.0
            self._v1_iqr_oof_n = self._iqr_ref * sc_fix
            self._v1_scale_oof_n = sc_fix
            v1_tel["v1_q84_oof_n"] = float(self._v1_q84_oof_n)
            v1_tel["v1_iqr_oof_n"] = float(self._v1_iqr_oof_n)
            v1_tel["v1_scale_oof_n"] = float(self._v1_scale_oof_n)
            return v1_tel

        # Compute V1 OOF normal peaks & IQR strictly from held-out folds on revealed target normals!
        cfg = self.cfg
        tgt_weighted = self.memory.get_unique_target_records_with_weights(current_rank)
        norm_pks: list[float] = []
        norm_ws: list[float] = []
        hl = max(1.0, float(cfg.triview_recency_half_life))
        r_base = float(cfg.triview_recency_base)
        r_gain = float(cfg.triview_recency_gain)
        n_v1 = len(self._v1_oof_states)
        if n_v1 > 0:
            by_fk: dict[int, list[tuple[Any, float]]] = {}
            for rec, _ in tgt_weighted:
                if rec.is_disrupt:
                    continue
                fk = fold_map.get(rec.shot_id, self._get_or_assign_persistent_fold(rec.shot_id, False, n_v1)) % n_v1
                age = max(0, int(current_rank) - int(rec.rank))
                w_rec = r_base + r_gain * math.exp(-float(age) / hl)
                by_fk.setdefault(fk, []).append((rec, w_rec))

            saved_slow = self.net.extract_slow_state_dict(to_cpu=False)
            alibi_last = self.net._get_alibi_bias(int(cfg.window_len), valid_mask=None)[:, :, -1:, :]
            try:
                self.net.eval()
                for fk, items in by_fk.items():
                    self.net.load_slow_state_dict(self._v1_oof_states[fk])
                    for chunk_start in range(0, len(items), 64):
                        chunk_items = items[chunk_start : chunk_start + 64]
                        x_parts: list[np.ndarray] = []
                        fm_parts: list[np.ndarray] = []
                        spans_fk: list[tuple[int, int, float]] = []
                        off = 0
                        for rec, w_rec in chunk_items:
                            if rec.X_cand_wins is not None and len(rec.X_cand_wins) > 0:
                                assert rec.FM_cand_wins is not None
                                xw = np.concatenate([rec.X_wins, rec.X_cand_wins], axis=0)
                                fmw = np.concatenate([rec.FM_wins, rec.FM_cand_wins], axis=0)
                            else:
                                xw = rec.X_wins
                                fmw = rec.FM_wins
                            m = len(xw)
                            if m == 0:
                                continue
                            x_parts.append(xw)
                            fm_parts.append(fmw)
                            spans_fk.append((off, off + m, w_rec))
                            off += m
                        if not x_parts:
                            continue
                        h1_e, ple_e, xas_e, tc_e, _ = self._precompute_h1_cache(
                            np.concatenate(x_parts, axis=0),
                            np.concatenate(fm_parts, axis=0),
                            apply_efd=False,
                        )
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
                                    r_b2=int(self._active_r_b2),
                                    use_slow_head=bool(cfg.use_slow_head),
                                    pos_cap=float(self._active_pos_cap),
                                    neg_cap=float(self._active_neg_cap),
                                )
                                preds_l.append(
                                    oe["total_logit"][:, -1].float().clamp(-cfg.logit_clip, cfg.logit_clip).detach().cpu().numpy()
                                )
                        p_all = np.concatenate(preds_l, axis=0)
                        for lo, hi, w_rec in spans_fk:
                            norm_pks.append(float(np.max(p_all[lo:hi])))
                            norm_ws.append(float(w_rec))
                        del h1_e, ple_e, xas_e, tc_e, preds_l, p_all
            finally:
                self.net.load_slow_state_dict(saved_slow)

        if norm_pks:
            q84_v1, iqr_v1, sc_v1 = compute_weighted_iqr_alignment(
                np.asarray(norm_pks, dtype=np.float64),
                np.asarray(norm_ws, dtype=np.float64),
                iqr_ref=self._iqr_ref,
                clip_lo=float(cfg.iqr_scale_clip_lo),
                clip_hi=float(cfg.iqr_scale_clip_hi),
                iqr_floor=float(cfg.iqr_ref_floor),
                shrink_n=float(cfg.iqr_shrink_n),
            )
            self._v1_q84_oof_n = float(q84_v1)
            self._v1_iqr_oof_n = float(iqr_v1)
            self._v1_scale_oof_n = float(sc_v1)
        else:
            self._v1_iqr_oof_n = self._iqr_ref
            self._v1_scale_oof_n = 1.0
        v1_tel["v1_q84_oof_n"] = float(self._v1_q84_oof_n)
        v1_tel["v1_iqr_oof_n"] = float(self._v1_iqr_oof_n)
        v1_tel["v1_scale_oof_n"] = float(self._v1_scale_oof_n)
        return v1_tel

    def _consolidated_triview_rsi_refit(self, current_rank: int) -> dict[str, Any]:
        cfg = self.cfg
        if (
            not cfg.enable_iqr_scale_alignment
            and not cfg.enable_monotone_pathway_and_3horizon
            and not cfg.enable_oof_parity_and_fast_refit
        ):
            return super()._consolidated_triview_rsi_refit(current_rank)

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
            max(
                float(cfg.v10_triview_prior_w_floor),
                float(cfg.triview_prior_w0)
                * math.exp(-float(n_tot) / max(1.0, float(cfg.triview_prior_decay_shots))),
            )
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

        if cfg.enable_monotone_pathway_and_3horizon:
            w_p = float(np.clip(cfg.v10_pathway_weight, 0.0, 1.0))
            base_specs = [
                ("realmlp", max(0.0, float(cfg.v10_w_realmlp))),
                ("causal_tf", max(0.0, float(cfg.v10_w_causal_tf))),
                ("ft_group", max(0.0, float(cfg.v10_w_ft_group))),
            ]
            base_specs = [(vn, vw) for vn, vw in base_specs if vw > 0.0]
            if not base_specs:
                base_specs = [("realmlp", 0.40), ("causal_tf", 0.35), ("ft_group", 0.25)]
            b_sum = sum(vw for _, vw in base_specs)
            view_specs = [(vn, (1.0 - w_p) * (vw / b_sum)) for vn, vw in base_specs]
            if w_p > 0.0:
                view_specs.append(("mono_pathway", w_p))
        else:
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
        if cfg.enable_iqr_scale_alignment:
            mil_q84_oof_n, mil_iqr_oof_n, mil_scale_oof_n = compute_weighted_iqr_alignment(
                oof_sc[nm_mil],
                rec_weights[nm_mil],
                iqr_ref=self._iqr_ref,
                clip_lo=float(cfg.iqr_scale_clip_lo),
                clip_hi=float(cfg.iqr_scale_clip_hi),
                iqr_floor=float(cfg.iqr_ref_floor),
                shrink_n=float(cfg.iqr_shrink_n),
            )
        else:
            mil_q84_oof_n = (
                _weighted_quantile_np(oof_sc[nm_mil], rec_weights[nm_mil], 0.84)
                if bool(np.any(nm_mil))
                else 0.0
            )
            mil_iqr_oof_n = self._iqr_ref
            mil_scale_oof_n = 1.0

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
        self._mil_iqr_oof_n = float(mil_iqr_oof_n)
        self._mil_scale_oof_n = float(mil_scale_oof_n)
        self._version += 1
        self._rsi_accepted_count += 1
        self._live_vs_oof_offset_ema = 0.0

        self.net.freeze_jtext_backbone()
        self.net.eval()
        if self._source_fitted:
            cur_fp = self.net.frozen_backbone_fingerprint()
            if cur_fp != self._initial_frozen_fp:  # pragma: no cover
                raise RuntimeError(
                    f"Frozen Source Backbone mutated during TriView v10 refit! {cur_fp} != {self._initial_frozen_fp}"
                )

        sched = (
            _v1_rsi_schedule(self.memory.n_target_total, cfg)
            if v1_tel.get("v1_fitted")
            else phystt_wm_rsi_schedule(self.memory.n_target_total, cfg)
        )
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
            "mil_iqr_oof_n": float(self._mil_iqr_oof_n),
            "mil_scale_oof_n": float(self._mil_scale_oof_n),
            "iqr_ref": float(self._iqr_ref),
            "v1_oof_auc": v1_tel.get("v1_oof_auc"),
            "v1_q84_oof_n": float(self._v1_q84_oof_n),
            "v1_iqr_oof_n": float(self._v1_iqr_oof_n),
            "v1_scale_oof_n": float(self._v1_scale_oof_n),
            "rsi_cap_s": float(sched["s"]),
            "active_r_b1": 0,
            "active_r_b2": int(self._active_r_b2),
            "active_pos_cap": float(self._active_pos_cap),
            "active_neg_cap": float(self._active_neg_cap),
            "rsi_gate_accepted": True,
            "rsi_accepted_count": int(self._rsi_accepted_count),
            "rsi_rejected_count": int(self._rsi_rejected_count),
            "oof_origin_shift": float(self._mil_q84_oof_n),
            "oof_scale_factor": float(self._mil_scale_oof_n),
            "view_weights": {vn: round(float(vw), 4) for vn, vw in view_specs},
            "frozen_backbone_fingerprint": self.frozen_backbone_fingerprint(),
        }
        self._last_refit_telemetry = tel
        return tel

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
        cfg = self.cfg
        if not any(cfg.v10_flags_dict().values()):
            return super().score_shot(
                shot_data,
                wm_targets=wm_targets,
                ip_band=ip_band,
                state_gate=state_gate,
                tau_watch=tau_watch,
                compute_shap=compute_shap,
                return_attn=return_attn,
            )

        _ = (tau_watch, compute_shap)
        X, _, fm, inferred_band = self._extract_shot_65(shot_data)
        n = len(X)
        if n == 0:
            return super().score_shot(
                shot_data,
                wm_targets=wm_targets,
                ip_band=ip_band,
                state_gate=state_gate,
                tau_watch=tau_watch,
                compute_shap=compute_shap,
                return_attn=return_attn,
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
        v0_scale = (
            float(cfg.v0_logit_scale)
            if ((not use_triview) and cfg.use_jtext_core and cfg.use_slow_inter and (has_slow or apply_v0_dc))
            else 1.0
        )
        v0_shift = float(self._v0_dc_shift) if apply_v0_dc else 0.0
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

        # 1. Frozen L0 + L1 + Base J-TEXT Core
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

        # Evaluate V1_clean cross-pathway LoRA branch BEFORE WorldModelIntraTTT (zero weight cross-talk)
        z_v1_aligned: np.ndarray | None = None
        if use_triview and has_slow and cfg.use_v1_pathway_slow and self._v1_oof_states:
            z_v1_raw = self._eval_v1_seq(
                h1,
                basis_dict,
                tc_t,
                self._v1_oof_states,
                r_b2=int(self._active_r_b2),
                pos_cap=float(self._active_pos_cap),
                neg_cap=float(self._active_neg_cap),
            )
            sc_v1 = float(self._v1_scale_oof_n) if cfg.enable_iqr_scale_alignment else 1.0
            z_v1_aligned = apply_shift_scale_alignment(z_v1_raw, float(self._v1_q84_oof_n), sc_v1, clip_v)

        attn_wm_paths: np.ndarray | None = None
        # 2. Stage B-1: 23-Channel World-Model Intra-Shot TTT
        if cfg.use_fast_intra and bool(cfg.ttt_enabled):
            ext_g = (
                None
                if state_gate is None
                else np.where(np.asarray(state_gate, dtype=np.int8) > 0, 1, 0).astype(np.int8)
            )
            if cfg.enable_unstarved_wm_ttt_gate:
                # Flag 4: Drive Quiet-Gate strictly from the SHA-256 frozen J-TEXT backbone's calm-zone logit!
                v0_sc_ttt = 1.0
                v0_sh_ttt = 0.0
                gate_ref_seq = np.clip(source_core, -clip_v, clip_v)
                r_base_m0_arg: np.ndarray | None = source_core
                ttt_cfg = copy.copy(cfg)
                ttt_cfg.ttt_quiet_gate = float(cfg.v10_ttt_quiet_gate_source)
            else:
                if use_triview:
                    v0_sc_ttt = 1.0 if self._version == 0 else w_p_tv
                    v0_sh_ttt = self._current_v0_q84() if self._version == 0 else float(self._mil_q84_oof_n)
                    gate_ref_seq = np.clip(v0_sc_ttt * source_core - v0_sh_ttt, -clip_v, clip_v)
                else:
                    v0_sc_ttt = v0_scale
                    v0_sh_ttt = v0_shift
                    gate_ref_seq = np.clip(source_core * v0_scale - v0_shift, -clip_v, clip_v)
                r_base_m0_arg = None
                ttt_cfg = cfg

            ttt_runner = WorldModelIntraTTT(ttt_cfg)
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
                r_base_m0_seq=r_base_m0_arg,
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

        # 3. Stage C: Slow Inter-Shot Evolution with Optional Shift+Scale Alignment + 3-Horizon Views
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
                tc_tv = self._compute_slow_temp_ctx(p_mod, source_core)
                feat_tv = _build_triview_features(
                    X,
                    fm,
                    p_mod,
                    thm_contrib,
                    source_core,
                    band_eff,
                    tc_precomp=tc_tv,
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
                z_mil_raw = np.clip(w_p_tv * source_core + alpha_tv * dm_step_np, -clip_v, clip_v)
                sc_mil = float(self._mil_scale_oof_n) if cfg.enable_iqr_scale_alignment else 1.0
                z_mil_aligned = apply_shift_scale_alignment(z_mil_raw, float(self._mil_q84_oof_n), sc_mil, clip_v)
                if z_v1_aligned is not None:
                    w_v1 = self._v1_blend_weight(n_tot_revealed)
                    slow_total = np.clip(w_v1 * z_v1_aligned + (1.0 - w_v1) * z_mil_aligned, -clip_v, clip_v)
                else:
                    slow_total = z_mil_aligned
            elif z_v1_aligned is not None:
                slow_total = np.clip(z_v1_aligned, -clip_v, clip_v)
            else:
                q84_v0, sc_v0 = self._current_v0_q84_and_scale()
                slow_total = apply_shift_scale_alignment(source_core, q84_v0, sc_v0, clip_v)
            inter_slow_lora = np.zeros(n, dtype=np.float64)
            inter_head = slow_total - source_core
            inter_slow = inter_head
        else:
            slow_total = source_core.copy()
            inter_slow_lora = np.zeros(n, dtype=np.float64)
            inter_head = np.zeros(n, dtype=np.float64)
            inter_slow = np.zeros(n, dtype=np.float64)

        # 4. Stage B-2: WM-Gated Quiet Anchor + Surge Kernel + Flag 4 Non-Negative Surge Guard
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

            if cfg.enable_unstarved_wm_ttt_gate and cfg.use_slow_inter:
                elev_hi = float(cfg.v10_ttt_elevated_hazard_thr)
                elev_lo = elev_hi - max(1e-3, float(cfg.v10_ttt_hazard_ramp_width))
                floor_v = float(cfg.v10_ttt_surge_floor)
                w_elev = np.clip((slow_total - elev_lo) / max(1e-6, elev_hi - elev_lo), 0.0, 1.0)
                if cfg.v10_guard_preserve_calib:
                    # Preserve full negative normal-shot baseline calibration (`d_calib_raw`),
                    # guarding ONLY the Block-2 WM-TTT + surge terms at elevated hazard.
                    after_calib = np.clip(slow_total + intra_scale * d_calib_raw, -clip_v, clip_v)
                    wm_term = intra_scale * (delta_b2_ttt + wm_res_logit + d_surge_raw)
                    guarded_wm = (1.0 - w_elev) * wm_term + w_elev * np.maximum(wm_term, floor_v)
                    total_logit = np.clip(after_calib + guarded_wm, -clip_v, clip_v)
                    intra_wm_ttt = total_logit - slow_total
                    intra_calib_arr = after_calib - slow_total
                    intra_surp_arr = total_logit - after_calib
                else:
                    raw_intra = intra_scale * (d_calib_raw + delta_b2_ttt + wm_res_logit + d_surge_raw)
                    guarded_intra = (1.0 - w_elev) * raw_intra + w_elev * np.maximum(raw_intra, floor_v)
                    total_logit = np.clip(slow_total + guarded_intra, -clip_v, clip_v)
                    intra_wm_ttt = total_logit - slow_total
                    after_calib = np.clip(slow_total + intra_scale * d_calib_raw, -clip_v, clip_v)
                    intra_calib_arr = np.where(
                        w_elev >= 1.0, np.maximum(after_calib - slow_total, floor_v), after_calib - slow_total
                    )
                    intra_surp_arr = intra_wm_ttt - intra_calib_arr
            else:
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
        """Strictly causal post-shot reveal wired with v10 cadence, TempCtx, 3-horizon & M3 offset."""
        cfg = self.cfg
        if not any(cfg.v10_flags_dict().values()):
            return super().reveal_and_update(
                shot_data,
                is_disrupt=is_disrupt,
                down_time=down_time,
                wm_targets=wm_targets,
                risk_out=risk_out,
                outcome_kind=outcome_kind,
                alarm_idx=alarm_idx,
                shot_id=shot_id,
                rank=rank,
                ip_band=ip_band,
                era=era,
            )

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

            # Track strictly causal M3 live-vs-slow 2-step confirmation peak offset on revealed normals
            if (
                cfg.enable_oof_parity_and_fast_refit
                and cfg.use_fast_intra
                and risk_out is not None
                and isinstance(risk_out, PhysTTRiskOutput)
                and len(risk_out.total_logit) >= 2
                and len(risk_out.slow_total_logit) == len(risk_out.total_logit)
            ):
                reg_cur = 1 if prev_ver > 0 else 0
                if reg_cur != self._m3_intra_offset_regime:
                    self._m3_intra_peak_deltas.clear()
                    self._m3_intra_offset_regime = reg_cur
                pk_tot = float(np.max(_two_step_envelope(np.asarray(risk_out.total_logit, dtype=np.float64))))
                pk_slow = float(np.max(_two_step_envelope(np.asarray(risk_out.slow_total_logit, dtype=np.float64))))
                if math.isfinite(pk_tot) and math.isfinite(pk_slow):
                    self._m3_intra_peak_deltas.append(float(np.clip(pk_tot - pk_slow, -1.5, 2.0)))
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
            self._compute_slow_temp_ctx(p_mod_seq, z_jtext_seq)
            if (cfg.use_triview_slow and len(X) > 0)
            else np.empty((0, N_TEMP_CTX_DIM), dtype=np.float32)
        )

        # Cache full-shot causal arrays for normal shots (no stale intra replay needed when Flag 1 is active)
        if (not is_disrupt) and len(X) >= 2:
            if len(z_jtext_seq) > 0:
                pk_v0_n = float(np.max(z_jtext_seq))
                if math.isfinite(pk_v0_n):
                    self._v0_norm_peaks.append(pk_v0_n)
                    if len(self._v0_norm_peaks) > 128:
                        self._v0_norm_peaks = self._v0_norm_peaks[-128:]
            grp_cache = (
                np.asarray(wm_grp_raw, dtype=np.float32)
                if (cfg.use_fast_intra and wm_grp_raw is not None and len(wm_grp_raw) == len(X))
                else np.zeros((len(X), N_WM_GROUPS), dtype=np.float32)
            )
            cache_entry: dict[str, Any] = {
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
            }
            if not cfg.enable_oof_parity_and_fast_refit:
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
                cache_entry["res_energy"] = res_e_seq
                cache_entry["wm_res_logit"] = wm_res_l_seq
                cache_entry["delta_b2_ttt"] = db2_seq
            self._oof_normal_cache[sid] = cache_entry
            max_oof_c = max(160, int(cfg.oof_normal_cache_size))
            if len(self._oof_normal_cache) > max_oof_c:
                oldest_k = next(iter(self._oof_normal_cache))
                del self._oof_normal_cache[oldest_k]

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
                fls_onset_ms=onset_for_mine,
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

        self.memory.add_target_shot(rec)
        self._shots_since_refit += 1

        n_tot = int(self.memory.n_target_total)
        refit_every = cfg.effective_refit_cadence(n_tot)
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
            if refit_happened and prev_ver == 0 and int(self._version) > 0:
                self._m3_intra_peak_deltas.clear()
                self._m3_intra_offset_regime = 1

        self._live_vs_oof_offset_ema = 0.0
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
            "oof_origin_shift": float(refit_tel.get("oof_origin_shift", self._mil_q84_oof_n)),
            "oof_scale_factor": float(refit_tel.get("oof_scale_factor", self._mil_scale_oof_n)),
            "mil_q84_oof_n": float(self._mil_q84_oof_n),
            "mil_iqr_oof_n": float(self._mil_iqr_oof_n),
            "mil_scale_oof_n": float(self._mil_scale_oof_n),
            "v1_q84_oof_n": float(self._v1_q84_oof_n),
            "v1_scale_oof_n": float(self._v1_scale_oof_n),
            "m3_oof_intra_offset": float(self._current_m3_oof_intra_offset()),
            "v0_dc_shift": float(self._v0_dc_shift),
            "frozen_backbone_fingerprint": self.frozen_backbone_fingerprint(),
            "jtext_contribution_share_ema": float(self._jtext_share_ema),
            "live_vs_oof_offset_ema": float(self._live_vs_oof_offset_ema),
        }

    @classmethod
    def from_v8_source_model(
        cls,
        source_model: PhysTTWMModel,
        *,
        preset: str = "v10_full",
        ablation_mode: str = "M3_full_wm_dual",
        device_spec: Any | None = None,
        config_overrides: Mapping[str, Any] | None = None,
    ) -> PhysTTWMv10Model:
        """Clone a sealed v8 `PhysTTWMModel` source checkpoint cleanly into a fresh `PhysTTWMv10Model`."""
        base_d = asdict(source_model.cfg)
        ab = asdict(PhysTTWMConfig.for_ablation(ablation_mode))
        for k in (
            "use_jtext_core",
            "use_fast_intra",
            "use_slow_inter",
            "use_slow_lora",
            "use_slow_head",
            "use_rsi_warm_prior",
        ):
            base_d[k] = ab[k]
        if preset not in V10_PRESET_FLAGS:
            raise ValueError(f"Unknown preset={preset!r}; expected one of {V10_PRESETS}")
        base_d.update(V10_PRESET_FLAGS[preset])
        base_d.update(V10_PRESET_EXTRA_OVERRIDES.get(preset, {}))
        if config_overrides:
            base_d.update(_filter_valid_v10_overrides(config_overrides))
        cfg = PhysTTWMv10Config(**base_d)
        clone = cls(
            config=cfg,
            device_spec=(source_model.device_spec if device_spec is None else device_spec),
        )
        if cfg.use_jtext_core:
            clone.net.load_state_dict(source_model.net.extract_full_state_dict_cpu())
            clone.net.reset_slow_adapters()
            clone.net.freeze_jtext_backbone()
            clone.net.eval()
            clone.warm_prior.load_state_dict(source_model.warm_prior.state_dict())
            clone.warm_prior.reset_target_bands()
            clone.efd.load_state_dict(source_model.efd.state_dict())
            clone.efd.reset_target()
            clone.proto_mem.clear()
            clone.memory.source_bank = list(source_model.memory.source_bank)
            clone.source_normal_peaks_ = source_model.source_normal_peaks_.copy()
            clone.source_normal_mean_ = float(source_model.source_normal_mean_)
            clone.source_normal_std_ = float(source_model.source_normal_std_)
            clone._source_fitted = bool(source_model._source_fitted)
        else:
            clone.source_normal_peaks_ = np.array([-0.5, -0.2, 0.0, 0.2, 0.5], dtype=np.float64)
            clone.source_normal_mean_ = 0.25
            clone.source_normal_std_ = 0.25
            clone._source_fitted = False

        clone.source_rce = source_model.source_rce
        clone.causal_target_rce = OnlineCausalNormalRCE(
            source_rce=clone.source_rce,
            n_components=cfg.fls_pca_components,
            quantile=cfg.fls_rce_quantile,
        )
        clone.source_fls_onsets_ = dict(source_model.source_fls_onsets_)
        clone._initial_frozen_fp = clone.net.frozen_backbone_fingerprint()
        clone._init_slow_anchor_weights = None
        clone._iqr_ref = clone._compute_source_iqr_ref()
        clone._mil_iqr_oof_n = clone._iqr_ref
        clone._v1_iqr_oof_n = clone._iqr_ref
        return clone

    @classmethod
    def load_v8_checkpoint(
        cls,
        path: str | Path,
        *,
        preset: str = "v10_full",
        ablation_mode: str = "M3_full_wm_dual",
        device_spec: Any | None = None,
        config_overrides: Mapping[str, Any] | None = None,
    ) -> PhysTTWMv10Model:
        base_ov = {}
        if config_overrides and "device" in config_overrides:
            base_ov["device"] = config_overrides["device"]
        src = PhysTTWMModel.load(path, ablation_mode=ablation_mode, config_overrides=base_ov, device_spec=device_spec)
        return cls.from_v8_source_model(
            src,
            preset=preset,
            ablation_mode=ablation_mode,
            device_spec=device_spec,
            config_overrides=config_overrides,
        )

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
    ) -> PhysTTWMv10Model:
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
            valid_fields = set(type(new_cfg).__dataclass_fields__.keys())
            for k, v in config_overrides.items():
                if k in valid_fields:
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

        clone = type(self)(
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
        clone._iqr_ref = clone._compute_source_iqr_ref()
        clone._mil_iqr_oof_n = clone._iqr_ref
        clone._v1_iqr_oof_n = clone._iqr_ref
        return clone


# ---------------------------------------------------------------------------
# Study Config & Strict Sealed-Ledger Engine (`PhysTTWMv10Engine`)
# ---------------------------------------------------------------------------


def build_v10_threshold_overrides(alpha_target: float = 0.158) -> dict[str, Any]:
    """Build `T6_smooth_oof_logit_pid` threshold overrides supporting both 0.158 and low-FPR 0.05."""
    a = float(np.clip(alpha_target, 0.01, 0.35))
    if abs(a - 0.158) < 1e-6:
        return {
            "alpha_target": 0.158,
            "alpha_ceiling": 0.182,
            "ewma_tau_ms": 0.0,
            "use_regime_bands": False,
        }
    t6_min = min(0.10, max(0.015, round(a * 0.50, 4)))
    t6_max = max(0.22 if a >= 0.12 else round(a + 0.045, 4), round(a + 0.045, 4))
    ceil = round(a + (0.018 if a < 0.10 else 0.024), 4)
    smooth_d = min(0.015, round(0.25 * a, 4))
    return {
        "alpha_target": a,
        "alpha_ceiling": ceil,
        "t6_alpha_min": t6_min,
        "t6_alpha_max": t6_max,
        "t6_quantile_smooth_delta": smooth_d,
        "ewma_tau_ms": 0.0,
        "use_regime_bands": False,
    }


@dataclass
class PhysTTWMv10StudyConfig(PhysTTWMStudyConfig):
    """Serializable, SHA-256 hashable run config for `PhysTT-WM v10`."""

    preset: str = "v10_full"
    cohort: str = "s2"

    @classmethod
    def for_v10(
        cls,
        *,
        preset: str = "v10_full",
        ablation_mode: str = "M3_full_wm_dual",
        cohort: str = "s2",
        horizon_ms: int = 20,
        stride: int = 5,
        seed: int = 137,
        alpha_target: float = 0.158,
        device: str = "auto",
        model_overrides: Mapping[str, Any] | None = None,
        run_name: str | None = None,
    ) -> PhysTTWMv10StudyConfig:
        v10_cfg = PhysTTWMv10Config.for_preset(
            preset,
            mode=ablation_mode,
            horizon_ms=int(horizon_ms),
            stride=int(stride),
            seed=int(seed),
            device=str(device),
            **_filter_valid_v10_overrides(model_overrides or {}),
        )
        ov: dict[str, Any] = {
            **v10_cfg.v10_flags_dict(),
            **V10_PRESET_EXTRA_OVERRIDES.get(preset, {}),
            "horizon_ms": int(horizon_ms),
            "stride": int(stride),
            "seed": int(seed),
            "device": str(device),
        }
        if model_overrides:
            ov.update(_filter_valid_v10_overrides(model_overrides))
        t_ov = build_v10_threshold_overrides(alpha_target)
        if preset == "v10_3_sota":
            # Faster cross-era campaign tracking (eliminates E2 conservative lag & E3/E5 overshoot)
            t_ov["t6_decay_halflife"] = 36.0
            t_ov["t6_logit_ki"] = 0.10
            t_ov["t6_logit_kp"] = 0.06
        return cls(
            name=run_name or f"phystt_wm_v10_{preset}_{ablation_mode}_{cohort}_s{int(seed)}",
            ablation_mode=ablation_mode,
            preset=preset,
            cohort=cohort,
            horizon_ms=int(horizon_ms),
            stride=int(stride),
            use_jtext_core=bool(v10_cfg.use_jtext_core),
            use_fast_intra=bool(v10_cfg.use_fast_intra),
            use_slow_inter=bool(v10_cfg.use_slow_inter),
            use_slow_lora=bool(v10_cfg.use_slow_lora),
            use_slow_head=bool(v10_cfg.use_slow_head),
            use_rsi_warm_prior=bool(v10_cfg.use_rsi_warm_prior),
            model_overrides=ov,
            threshold_overrides=t_ov,
            seed=int(seed),
        )


class PhysTTWMv10Engine(PhysTTWMEngine):
    """Strict `predict -> seal -> reveal -> update` online engine for `PhysTT-WM v10`."""

    def __init__(
        self,
        source_model: PhysTTWMModel,
        source_scales: PhysicsSourceScales,
        cfg: PhysTTWMv10StudyConfig,
        *,
        provider: WMDataProvider | None = None,
        target_spec: TokamakSpec | None = None,
    ) -> None:
        self.v10_cfg: PhysTTWMv10StudyConfig = cfg
        super().__init__(
            source_model,
            source_scales,
            cfg,
            provider=provider,
            target_spec=target_spec,
        )

    def _reset_state(self) -> None:
        cfg = self.v10_cfg
        ov = _filter_valid_v10_overrides(cfg.model_overrides)
        ov["deadline_ms"] = float(cfg.deadline_ms)
        ov["horizon_ms"] = int(cfg.horizon_ms)
        ov["stride"] = int(cfg.stride)
        ov["seed"] = int(cfg.seed)

        if isinstance(self.source_model, PhysTTWMv10Model):
            self.model: PhysTTWMv10Model = self.source_model.clone_fresh_for_stream(
                ablation_mode=cfg.ablation_mode,
                device_spec=self.target_spec,
                use_jtext_core=bool(cfg.use_jtext_core),
                use_fast_intra=bool(cfg.use_fast_intra),
                use_slow_inter=bool(cfg.use_slow_inter),
                use_slow_lora=bool(cfg.use_slow_lora),
                use_slow_head=bool(cfg.use_slow_head),
                use_rsi_warm_prior=bool(cfg.use_rsi_warm_prior),
                config_overrides=ov,
            )
        else:
            self.model = PhysTTWMv10Model.from_v8_source_model(
                self.source_model,
                preset=cfg.preset,
                ablation_mode=cfg.ablation_mode,
                device_spec=self.target_spec,
                config_overrides=ov,
            )
        self._initial_frozen_fp = self.model.frozen_backbone_fingerprint()

        self.tcfg = cfg.to_threshold_config()
        src_peaks = np.asarray(self.model.source_normal_peaks_, dtype=np.float64)
        src_mean = float(self.model.source_normal_mean_)
        src_std = float(self.model.source_normal_std_)

        self.policy: BaseThresholdPolicy = make_threshold_policy(
            cfg.policy_name,
            self.tcfg,
            source_peaks=src_peaks,
            source_normal_mean=src_mean,
            source_normal_std=src_std,
            device_spec=self.target_spec,
        )
        import inspect

        self._policy_accepts_vde_gamma = "vde_gamma" in inspect.signature(self.policy.score_shot).parameters
        self._policy_reveal_accepts_vde_gamma = (
            "vde_gamma" in inspect.signature(self.policy.reveal_and_update).parameters
        )

        self._rank = 0
        self._refit_count = 0
        self._recal_total = 0
        self._fast_hygiene_violations = 0
        self._additivity_max_err = 0.0
        self._isolation_violations = 0
        self._refit_oof_gaps = []
        self._refit_train_aucs = []
        self._refit_oof_aucs = []
        self._jt_shares = []
        self._comp_shares_accum = {}
        self._rsi_accepted = 0
        self._rsi_rejected = 0
        self._ttt_params_list = []
        self._ttt_steps_list = []
        self._ttt_l2_list = []
        from phys_sota.run_wm_s2_study import Residual23AttributionTracker

        self._wm_tracker = Residual23AttributionTracker(
            horizon_ms=cfg.horizon_ms, stride=cfg.stride, deadline_ms=cfg.deadline_ms
        )
        self._tau_history: list[float] = []
        self._q84_history: list[dict[str, Any]] = []
        self._oof_recal_sec_total: float = 0.0

    def _step_shot(self, sid: int) -> tuple[dict[str, Any], dict[str, Any]]:
        t_rec_before = self._recal_total
        t0_all = time.perf_counter()
        iss, sco = super()._step_shot(sid)
        thr = iss.get("threshold")
        if thr is not None and math.isfinite(float(thr)):
            self._tau_history.append(float(thr))
        if sco.get("refit_happened"):
            self._q84_history.append(
                {
                    "rank": int(sco["rank"]),
                    "shot": int(sid),
                    "version": int(sco["model_version"]),
                    "mil_q84_oof_n": round(float(self.model._mil_q84_oof_n), 4),
                    "mil_iqr_oof_n": round(float(self.model._mil_iqr_oof_n), 4),
                    "mil_scale_oof_n": round(float(self.model._mil_scale_oof_n), 4),
                    "v1_q84_oof_n": round(float(self.model._v1_q84_oof_n), 4),
                    "v1_scale_oof_n": round(float(self.model._v1_scale_oof_n), 4),
                    "m3_oof_intra_offset": round(float(self.model._current_m3_oof_intra_offset()), 4),
                }
            )
            if self._recal_total > t_rec_before:
                self._oof_recal_sec_total += max(0.0, time.perf_counter() - t0_all - float(iss["predict_ms"]) * 1e-3)
        return iss, sco

    def run_stream(
        self,
        shot_ids: Sequence[int],
        *,
        audit_meta: dict[int, dict[str, Any]] | None = None,
        ledger_stem: Path,
        progress_every: int = 250,
    ) -> dict[str, Any]:
        res = super().run_stream(
            shot_ids,
            audit_meta=audit_meta,
            ledger_stem=ledger_stem,
            progress_every=progress_every,
        )
        tau_arr = np.asarray(self._tau_history, dtype=np.float64)
        res["runtime"]["v10_preset"] = str(self.v10_cfg.preset)
        res["runtime"]["v10_cohort"] = str(self.v10_cfg.cohort)
        res["runtime"]["v10_flags"] = self.model.cfg.v10_flags_dict()
        res["runtime"]["tau_mean"] = float(np.mean(tau_arr)) if len(tau_arr) else None
        res["runtime"]["tau_std"] = float(np.std(tau_arr)) if len(tau_arr) else None
        res["runtime"]["tau_min"] = float(np.min(tau_arr)) if len(tau_arr) else None
        res["runtime"]["tau_max"] = float(np.max(tau_arr)) if len(tau_arr) else None
        res["runtime"]["iqr_ref"] = float(self.model._iqr_ref)
        res["runtime"]["refit_q84_iqr_trace"] = list(self._q84_history)
        save_json(ledger_stem.parent / f"{ledger_stem.name}_runtime.json", res["runtime"])
        return res


# ---------------------------------------------------------------------------
# Cohort Resolution & CLI Entrypoint
# ---------------------------------------------------------------------------


def resolve_cohort_shots(cohort: str, *, max_shots: int = 0) -> tuple[str, list[int]]:
    if cohort not in COHORT_SPLIT_MAP:
        raise ValueError(f"Unknown cohort={cohort!r}; expected one of {tuple(COHORT_SPLIT_MAP)}")
    split_key = COHORT_SPLIT_MAP[cohort]
    sids = [int(s) for s in load_east_splits()[split_key]]
    if max_shots > 0:
        sids = sids[: int(max_shots)]
    return split_key, sids


def _build_provider_for_cohort(cohort: str, *, use_cache_only: bool) -> WMDataProvider:
    if use_cache_only and cohort == "dev":
        # `balanced360` is disjoint from `east_s2_phys65_s5.npz`; transparently allow local disk cache/HDF5 if present.
        prov_try = WMDataProvider(use_cache_only=True)
        packed = prov_try._ensure_packed_phys("EAST", 5)
        b360_s0 = int(load_east_splits()["balanced360"][0])
        if packed is None or b360_s0 not in packed:
            print(
                "  [v10] Note: balanced360 is disjoint from S2 compact_cache; "
                "using local .cache_v5 + wm_target_cache for --cohort dev.",
                flush=True,
            )
            return WMDataProvider(use_cache_only=False)
        return prov_try
    return WMDataProvider(use_cache_only=bool(use_cache_only))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PhysTT-WM v10: Pure-Transformer/Pure-Neural Online Disruption Transfer Evaluation"
    )
    p.add_argument("--cohort", type=str, default="s2", choices=tuple(COHORT_SPLIT_MAP))
    p.add_argument("--mode", type=str, default="M3_full_wm_dual", choices=WM_ABLATION_MODES)
    p.add_argument("--preset", type=str, default="v10_full", choices=V10_PRESETS)
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--alpha-target", type=float, default=0.158)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--use-cache-only", action="store_true")
    p.add_argument("--ckpt", type=str, default=str(DEFAULT_V8_CKPT_PATH))
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--max-shots", type=int, default=0, help="Limit stream length for fast smoke runs (0 = full cohort)")
    p.add_argument("--progress-every", type=int, default=100)

    # Individual boolean flag overrides for fine-grained ablation
    p.add_argument("--enable-oof-parity-and-fast-refit", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--enable-iqr-scale-alignment", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--enable-monotone-pathway-and-3horizon", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--enable-unstarved-wm-ttt-gate", action=argparse.BooleanOptionalAction, default=None)

    # Optional hyperparameter overrides
    p.add_argument("--refit-every-late", type=int, default=None)
    p.add_argument("--pathway-weight", type=float, default=None)
    p.add_argument("--w-ft-group", type=float, default=None)
    p.add_argument("--triview-epochs", type=int, default=None)
    return p.parse_args(argv)


def run_cli(args: argparse.Namespace) -> dict[str, Any]:
    split_key, shot_ids = resolve_cohort_shots(args.cohort, max_shots=int(args.max_shots))
    ckpt_path = Path(args.ckpt).resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing sealed J-TEXT WM source checkpoint: {ckpt_path}")

    tag = f"{args.preset}_{args.mode}_{args.cohort}_a{round(args.alpha_target * 1000)}_s{args.seed}"
    if args.max_shots > 0:
        tag = f"{tag}_n{args.max_shots}"
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (DEFAULT_V10_OUT_ROOT / tag).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ov: dict[str, Any] = {}
    for flag_k in (
        "enable_oof_parity_and_fast_refit",
        "enable_iqr_scale_alignment",
        "enable_monotone_pathway_and_3horizon",
        "enable_unstarved_wm_ttt_gate",
    ):
        val = getattr(args, flag_k)
        if val is not None:
            ov[flag_k] = bool(val)
    if args.refit_every_late is not None:
        ov["v10_refit_every_late"] = int(args.refit_every_late)
    if args.pathway_weight is not None:
        ov["v10_pathway_weight"] = float(args.pathway_weight)
    if args.w_ft_group is not None:
        ov["v10_w_ft_group"] = float(args.w_ft_group)
    if args.triview_epochs is not None:
        ov["triview_epochs"] = int(args.triview_epochs)

    study_cfg = PhysTTWMv10StudyConfig.for_v10(
        preset=args.preset,
        ablation_mode=args.mode,
        cohort=args.cohort,
        horizon_ms=int(args.horizon),
        stride=int(args.stride),
        seed=int(args.seed),
        alpha_target=float(args.alpha_target),
        device=str(args.device),
        model_overrides=ov,
        run_name=f"v10_{tag}",
    )

    ea_spec = get_tokamak_spec("EAST")
    prov = _build_provider_for_cohort(args.cohort, use_cache_only=bool(args.use_cache_only))
    scales = prov.get_source_scales(stride=int(args.stride), source_device="J-TEXT")
    src_model = PhysTTWMModel.load(
        ckpt_path,
        ablation_mode=args.mode,
        config_overrides={"device": str(args.device)},
        device_spec=ea_spec,
    )

    print(
        f"\n=== PhysTT-WM v10 | preset={args.preset} mode={args.mode} cohort={split_key} ({len(shot_ids)} shots) "
        f"alpha={args.alpha_target} seed={args.seed} device={src_model.device} ===",
        flush=True,
    )
    print(f"  ckpt={ckpt_path.name} (sha256={file_sha256(ckpt_path)[:12]}) -> {out_dir}", flush=True)

    engine = PhysTTWMv10Engine(src_model, scales, study_cfg, provider=prov, target_spec=ea_spec)
    ledger_stem = out_dir / split_key
    result = engine.run_stream(
        shot_ids,
        ledger_stem=ledger_stem,
        progress_every=int(args.progress_every),
    )

    # Also write canonical root-level symlinks / JSON summary for ergonomic inspection
    result["checkpoint_path"] = str(ckpt_path)
    result["checkpoint_sha256"] = file_sha256(ckpt_path)
    save_json(out_dir / "metrics.json", result)

    # Automatic cryptographic ledger verification + ergonomic root aliases (`issued.jsonl.gz`, etc.)
    iss_path = ledger_stem.parent / f"{ledger_stem.name}_issued.jsonl.gz"
    sco_path = ledger_stem.parent / f"{ledger_stem.name}_scored.jsonl.gz"
    rt_path = ledger_stem.parent / f"{ledger_stem.name}_runtime.json"
    diag_path = ledger_stem.parent / f"{ledger_stem.name}_wm_diag.json"
    for alias_name, target_p in (
        ("issued.jsonl.gz", iss_path),
        ("scored.jsonl.gz", sco_path),
        ("runtime.json", rt_path),
        ("wm_diag.json", diag_path),
    ):
        alias_p = out_dir / alias_name
        if target_p.exists() and alias_p != target_p:
            if alias_p.exists() or alias_p.is_symlink():
                alias_p.unlink()
            alias_p.symlink_to(target_p.name)

    audit = verify_sealed_ledger_full(iss_path, sco_path)
    if not audit["verified"]:
        raise RuntimeError(f"Sealed ledger SHA-256 verification FAILED: {audit}")

    print("  " + compact_line(f"v10/{args.preset}/{args.mode}", result["metrics"], result["runtime"]), flush=True)
    print(
        f"  Ledger SHA-256 VERIFIED ({audit['n_shots']} shots, 0 forbidden keys) | "
        f"ttt_steps={result['runtime']['wm_ttt_n_steps_mean']:.2f} "
        f"tau_std={result['runtime']['tau_std'] or 0.0:.3f} "
        f"add_err={result['runtime']['component_additivity_max_err']:.2e}",
        flush=True,
    )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_cli(args)


__all__ = [
    "COHORT_SPLIT_MAP",
    "DEFAULT_V8_CKPT_PATH",
    "DEFAULT_V10_OUT_ROOT",
    "V10_PRESETS",
    "V10_PRESET_FLAGS",
    "CausalTransformerV10",
    "FTGroupTransformerV10",
    "MonotonePathwayPLEHead",
    "PhysTTWMv10Config",
    "PhysTTWMv10Engine",
    "PhysTTWMv10Model",
    "PhysTTWMv10OOFScorer",
    "PhysTTWMv10StudyConfig",
    "RealMLPPLEV10",
    "apply_shift_scale_alignment",
    "build_v10_3horizon_step_targets",
    "build_v10_threshold_overrides",
    "compute_causal_temp_ctx_v10_np",
    "compute_weighted_iqr_alignment",
    "parse_args",
    "resolve_cohort_shots",
    "run_cli",
]

if __name__ == "__main__":
    main()

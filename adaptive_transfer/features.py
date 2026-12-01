"""Strictly causal multiscale physics features, dual intra-shot baselines, DECAF, HL-3 detrending,
neural sequence builder, Tier-1 unlabeled online alignment, and low-RAM disk caching.
"""
from __future__ import annotations

import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import numpy as np

try:
    from numba import njit as _njit
except Exception:  # pragma: no cover
    _njit = None

from .data_io import (
    DEFAULT_CACHE_DIR,
    IDX_CIII,
    IDX_IP,
    IDX_MIR_AMP,
    IDX_MIR_FRE,
    IDX_MODE_N,
    IDX_QA_PROXY,
    RAW23_INDEX,
    ShotSignals,
    read_signals,
)

STRIDE: int = 5
START_SAMPLES: int = 32
SEQ_WINDOW_STEPS: int = 40  # 40 * 5 ms = 200 ms causal context

CORE17_CHANNELS: tuple[str, ...] = (
    "ip",
    "v_loop",
    "ne_nG",
    "qa_log_ratio",
    "dx_a",
    "dy_a",
    "Z_proxy",
    "n=1 amplitude",
    "Mir_VV",
    "sxr_mean",
    "sxr_var",
    "sxr_skew",
    "sxr_kurt",
    "xuv_ratio",
    "xuv_var",
    "xuv_skew",
    "xuv_kurt",
)
AUX4_CHANNELS: tuple[str, ...] = ("CIII", "Mir_avg_amp", "Mir_avg_fre", "mode_number_n")
WORK21_CHANNELS: tuple[str, ...] = CORE17_CHANNELS + AUX4_CHANNELS
WORK21_INDEX: dict[str, int] = {ch: i for i, ch in enumerate(WORK21_CHANNELS)}

# Indices within WORK21
W_IP = WORK21_INDEX["ip"]
W_VL = WORK21_INDEX["v_loop"]
W_NE = WORK21_INDEX["ne_nG"]
W_QA = WORK21_INDEX["qa_log_ratio"]
W_DX = WORK21_INDEX["dx_a"]
W_DY = WORK21_INDEX["dy_a"]
W_ZP = WORK21_INDEX["Z_proxy"]
W_N1 = WORK21_INDEX["n=1 amplitude"]
W_MV = WORK21_INDEX["Mir_VV"]
W_SXR_M = WORK21_INDEX["sxr_mean"]
W_SXR_V = WORK21_INDEX["sxr_var"]
W_SXR_S = WORK21_INDEX["sxr_skew"]
W_SXR_K = WORK21_INDEX["sxr_kurt"]
W_XUV_R = WORK21_INDEX["xuv_ratio"]
W_XUV_V = WORK21_INDEX["xuv_var"]
W_XUV_S = WORK21_INDEX["xuv_skew"]
W_XUV_K = WORK21_INDEX["xuv_kurt"]
W_CIII = WORK21_INDEX["CIII"]
W_MAMP = WORK21_INDEX["Mir_avg_amp"]
W_MFRE = WORK21_INDEX["Mir_avg_fre"]
W_MODN = WORK21_INDEX["mode_number_n"]

MULTISCALE_GROUPS: tuple[str, ...] = (
    "last",
    "mean8",
    "mean32",
    "mean128",
    "change8",
    "change16_48",
    "change32_96",
    "relative_slope8",
    "relative_slope16_48",
    "relative_slope32_96",
    "std8",
    "std32",
    "volatility_growth",
    "prefix_deviation",
)

DUAL_CHANNELS: tuple[str, ...] = (
    "ip",
    "v_loop",
    "ne_nG",
    "dx_a",
    "dy_a",
    "Z_proxy",
    "n=1 amplitude",
    "Mir_VV",
    "sxr_mean",
    "xuv_ratio",
    "xuv_var",
)
DUAL_WORK_IDX: np.ndarray = np.array([WORK21_INDEX[c] for c in DUAL_CHANNELS], dtype=np.int64)

DECAF_NAMES: tuple[str, ...] = (
    "decaf_dy_abs",
    "decaf_dx_abs",
    "decaf_dy_power",
    "decaf_dx_power",
    "decaf_dy_power32",
    "decaf_pos_runaway",
)

HL3_CHANNELS: tuple[str, ...] = ("n=1 amplitude", "dy_a", "v_loop", "ne_nG")
HL3_WORK_IDX: np.ndarray = np.array([WORK21_INDEX[c] for c in HL3_CHANNELS], dtype=np.int64)
HL3_FIT_WIN: int = 100
HL3_GAP: int = 20
# Fixed causal OLS extrapolation FIR weights: fits linear trend over [g-119, g-20] (u=0..99, mean=49.5)
# and extrapolates to the center of trailing m8 at g-3.5 (u_target = 115.5, offset = 66.0).
_HL3_U = np.arange(HL3_FIT_WIN, dtype=np.float64) - 0.5 * (HL3_FIT_WIN - 1)
_HL3_SUU = float(np.sum(_HL3_U ** 2))
HL3_FIR_WEIGHTS: np.ndarray = (1.0 / HL3_FIT_WIN) + (66.0 / _HL3_SUU) * _HL3_U  # shape (100,)

INTERACTION_NAMES: tuple[str, ...] = (
    "mag_rms_n1",
    "mag_rms_mir",
    "mag_growth_n1",
    "mag_growth_mir",
    "mag_joint_growth",
    "position_amplitude",
    "position_rate",
    "sxr_variance_growth",
    "xuv_variance_growth",
    "radiation_joint_growth",
    "radiation_shape_joint",
    "ip_drop127",
    "ip_drop_20_100",
    "radiation_collapse",
    "position_runaway",
    "resistive_thermal_surge",
)

TARGET_GATED_NAMES: tuple[str, ...] = (
    "ciii_valid",
    "ciii_prefix_dev",
    "ciii_d20_100",
    "mir_active",
    "mir_amp_log",
    "mir_amp_d20_100",
    "mir_fre_drop",
    "mode_locking_proxy",
    "mode_n_active",
    "bt_valid",
    "qa_log_ratio_d20_100",
)

# Sequence tensor layout (38 channels, strictly finite float32)
SEQ_LEVEL_CHANNELS: tuple[str, ...] = CORE17_CHANNELS + ("CIII", "Mir_avg_amp", "Mir_avg_fre")
SEQ_LEVEL_WORK_IDX: np.ndarray = np.array([WORK21_INDEX[c] for c in SEQ_LEVEL_CHANNELS], dtype=np.int64)
SEQ_DEV_CHANNELS: tuple[str, ...] = (
    "ip",
    "v_loop",
    "ne_nG",
    "dx_a",
    "dy_a",
    "Z_proxy",
    "n=1 amplitude",
    "Mir_VV",
    "sxr_mean",
    "sxr_var",
    "xuv_ratio",
    "xuv_var",
    "CIII",
    "Mir_avg_amp",
    "Mir_avg_fre",
)
SEQ_DEV_WORK_IDX: np.ndarray = np.array([WORK21_INDEX[c] for c in SEQ_DEV_CHANNELS], dtype=np.int64)
SEQ_MASK_NAMES: tuple[str, ...] = ("mask:bt_valid", "mask:ciii_valid", "mask:mir_active")
SEQ_CHANNEL_NAMES: tuple[str, ...] = (
    tuple(f"seq_lvl:{c}" for c in SEQ_LEVEL_CHANNELS)
    + tuple(f"seq_dev:{c}" for c in SEQ_DEV_CHANNELS)
    + SEQ_MASK_NAMES
)

# Mapping from WORK21 (excluding qa_log_ratio) to RAW23 indices
_WORK21_TO_RAW23: tuple[int, ...] = tuple(
    IDX_QA_PROXY if ch == "qa_log_ratio" else RAW23_INDEX[ch] for ch in WORK21_CHANNELS
)


@dataclass(frozen=True)
class FeatureSpec:
    """Self-describing tabular & sequence feature index partitions."""

    feature_names: tuple[str, ...]
    n_features: int
    source_safe_idx: np.ndarray
    all_target_idx: np.ndarray
    cand17_core_idx: np.ndarray
    group_slices: dict[str, np.ndarray]
    seq_channel_names: tuple[str, ...]
    n_seq_channels: int
    seq_source_safe_idx: np.ndarray
    work21_channels: tuple[str, ...]


class BatchExtractResult(NamedTuple):
    """5-field NamedTuple supporting both tuple unpacking and attribute access."""

    times_grid: np.ndarray  # float64 (G,)
    X: np.ndarray  # float32 (G, 301)
    seq: np.ndarray | None  # float32 (G, 38) or None
    prefix_summary: np.ndarray  # float64 (2, 21): [median, iqr] of first <=32 samples
    ip_init_A: float  # causal prefix median |Ip| in A


def get_feature_spec() -> FeatureSpec:
    """Return exact feature names and index masks (zero hardcoded column math needed)."""
    names_ms = tuple(f"{grp}:{ch}" for grp in MULTISCALE_GROUPS for ch in CORE17_CHANNELS)
    names_dual = tuple(f"rolling_dev_20_100:{ch}" for ch in DUAL_CHANNELS) + tuple(
        f"gated_dev:{ch}" for ch in DUAL_CHANNELS
    )
    names_decaf = DECAF_NAMES
    names_hl3 = tuple(f"hl3_resid:{ch}" for ch in HL3_CHANNELS) + tuple(
        f"hl3_abs_resid:{ch}" for ch in HL3_CHANNELS
    )
    names_inter = INTERACTION_NAMES
    names_tg = TARGET_GATED_NAMES

    all_names = names_ms + names_dual + names_decaf + names_hl3 + names_inter + names_tg
    n_feat = len(all_names)
    assert n_feat == 301, f"expected 301 features, got {n_feat}"

    o_ms = 0
    o_dual = o_ms + len(names_ms)
    o_decaf = o_dual + len(names_dual)
    o_hl3 = o_decaf + len(names_decaf)
    o_inter = o_hl3 + len(names_hl3)
    o_tg = o_inter + len(names_inter)

    group_slices = {
        "multiscale17": np.arange(o_ms, o_dual, dtype=np.int64),
        "dual_baseline": np.arange(o_dual, o_decaf, dtype=np.int64),
        "decaf_vde": np.arange(o_decaf, o_hl3, dtype=np.int64),
        "hl3_detrend": np.arange(o_hl3, o_inter, dtype=np.int64),
        "interactions": np.arange(o_inter, o_tg, dtype=np.int64),
        "target_gated": np.arange(o_tg, n_feat, dtype=np.int64),
    }

    # Exact cand17 core = 238 multiscale17 + first 12 interactions = 250 features
    cand17_core_idx = np.concatenate(
        [np.arange(o_ms, o_dual, dtype=np.int64), np.arange(o_inter, o_inter + 12, dtype=np.int64)]
    )

    # source_safe_idx: excludes raw static ip levels (Shen Fig. 11 scenario-ID trap),
    # all qa_log_ratio columns (100% immune to Q2 Bt blackout on source model),
    # and the 11 target_gated EAST-auxiliary columns.
    excluded_source = {
        "last:ip",
        "mean8:ip",
        "mean32:ip",
        "mean128:ip",
    }
    excluded_source.update(f"{grp}:qa_log_ratio" for grp in MULTISCALE_GROUPS)
    excluded_source.update(names_tg)
    source_safe_idx = np.array(
        [i for i, nm in enumerate(all_names) if nm not in excluded_source], dtype=np.int64
    )
    all_target_idx = np.arange(n_feat, dtype=np.int64)

    # Sequence source-safe subset: excludes raw static ip, qa_log_ratio, CIII/Mir_amp/fre levels & masks
    excluded_seq_src = {
        "seq_lvl:ip",
        "seq_lvl:qa_log_ratio",
        "seq_lvl:CIII",
        "seq_lvl:Mir_avg_amp",
        "seq_lvl:Mir_avg_fre",
        "seq_dev:CIII",
        "seq_dev:Mir_avg_amp",
        "seq_dev:Mir_avg_fre",
        "mask:bt_valid",
        "mask:ciii_valid",
        "mask:mir_active",
    }
    seq_source_safe_idx = np.array(
        [i for i, nm in enumerate(SEQ_CHANNEL_NAMES) if nm not in excluded_seq_src], dtype=np.int64
    )

    return FeatureSpec(
        feature_names=all_names,
        n_features=n_feat,
        source_safe_idx=source_safe_idx,
        all_target_idx=all_target_idx,
        cand17_core_idx=cand17_core_idx,
        group_slices=group_slices,
        seq_channel_names=SEQ_CHANNEL_NAMES,
        n_seq_channels=len(SEQ_CHANNEL_NAMES),
        seq_source_safe_idx=seq_source_safe_idx,
        work21_channels=WORK21_CHANNELS,
    )


def _nanquantiles(x: np.ndarray, q: Sequence[float] | float, axis: int = 0) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        return np.nanquantile(x, q, axis=axis)


def _safe_ratio(a: np.ndarray, b: np.ndarray, floor: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.abs(b), floor)


def _build_work21_matrix(
    raw23: np.ndarray,
    avail23: np.ndarray,
    masks: dict[str, np.ndarray],
) -> np.ndarray:
    """Build strictly causal (T, 21) float64 working matrix (NaN where unavailable).

    qa_log_ratio(t) = log(|qa_proxy(t)|) - median(valid log(|qa_proxy[:min(t+1, START_SAMPLES)]|)),
    strictly invariant to any positive multiplicative export/geometry scaling (e.g. 1.454x or 100x).
    """
    t_len = raw23.shape[0]
    work = np.full((t_len, len(WORK21_CHANNELS)), np.nan, dtype=np.float64)
    if t_len == 0:
        return work

    for w_idx, r_idx in enumerate(_WORK21_TO_RAW23):
        if w_idx == W_QA:
            continue
        ok = avail23[:, r_idx]
        work[ok, w_idx] = raw23[ok, r_idx].astype(np.float64)

    # Strictly causal export-invariant qa_log_ratio (only when bt_valid is True)
    qa_ok = masks["bt_valid"] & avail23[:, IDX_QA_PROXY] & (np.abs(raw23[:, IDX_QA_PROXY]) > 1e-12)
    log_qa = np.full(t_len, np.nan, dtype=np.float64)
    log_qa[qa_ok] = np.log(np.abs(raw23[qa_ok, IDX_QA_PROXY].astype(np.float64)))

    # Causal prefix median for t < START_SAMPLES, frozen thereafter
    p_lim = min(t_len, START_SAMPLES)
    valid_pref: list[float] = []
    for t in range(p_lim):
        if np.isfinite(log_qa[t]):
            valid_pref.append(float(log_qa[t]))
            ref = float(np.median(valid_pref))
            work[t, W_QA] = log_qa[t] - ref
    if t_len > START_SAMPLES and valid_pref:
        ref_fixed = float(np.median(valid_pref))
        tail_ok = np.isfinite(log_qa[START_SAMPLES:])
        work[START_SAMPLES:, W_QA] = np.where(tail_ok, log_qa[START_SAMPLES:] - ref_fixed, np.nan)

    return work


def prefix_summary_from_work21(work: np.ndarray) -> np.ndarray:
    """Compute (2, 21) [median, IQR] over first <= START_SAMPLES rows of work21."""
    if len(work) == 0:
        return np.full((2, len(WORK21_CHANNELS)), np.nan, dtype=np.float64)
    lo, med, hi = _nanquantiles(work[:START_SAMPLES], (0.25, 0.5, 0.75), axis=0)
    return np.stack([med, hi - lo], axis=0).astype(np.float64)


def compute_prefix_summary(sig: ShotSignals) -> np.ndarray:
    """Compute strictly causal (2, 21) [median, IQR] prefix summary from first <= 32 samples."""
    work = _build_work21_matrix(sig.values, sig.available, sig.masks)
    return prefix_summary_from_work21(work)


def compute_window_coordinates(
    prefixes: Sequence[np.ndarray],
    fallback: np.ndarray | None = None,
) -> np.ndarray:
    """Robust (3, 21) [center, scale, change] from a sequence of (2, 21) prefix summaries."""
    if not len(prefixes):
        if fallback is None:
            raise ValueError("prefixes cannot be empty without a fallback")
        return np.array(fallback, dtype=np.float64, copy=True)
    summaries = np.asarray(prefixes, dtype=np.float64)
    lo, loc, hi = _nanquantiles(summaries[:, 0, :], (0.25, 0.5, 0.75), axis=0)
    within = _nanquantiles(summaries[:, 1, :], 0.75, axis=0)
    scale = np.maximum.reduce([hi - lo, within, 0.02 * np.abs(loc), np.full_like(loc, 1e-6)])
    change = np.maximum(within, 0.01 * scale)
    stats = np.stack([loc, scale, change], axis=0)
    # Channel-level fallback when unsupported or all-zero (e.g. dormant Mir_avg_amp/fre or CIII blackout)
    unsupported = ~np.isfinite(stats).all(axis=0) | ((hi == lo) & (within == 0.0) & (loc == 0.0))
    if fallback is not None:
        stats[:, unsupported] = fallback[:, unsupported]
    else:
        # Source-fitting fallback for genuinely sparse/zero-prefix channels (like qa_log_ratio or mode_number_n)
        for c in np.flatnonzero(unsupported):
            stats[0, c] = 0.0
            stats[1, c] = 1.0
            stats[2, c] = 0.01
    # Guard qa_log_ratio floor so small prefix jitter doesn't explode log-ratios
    stats[1, W_QA] = max(float(stats[1, W_QA]), 0.01)
    stats[2, W_QA] = max(float(stats[2, W_QA]), 0.002)
    if not np.isfinite(stats).all():
        raise ValueError("non-finite coordinates encountered")
    return stats


# Channels whose J-TEXT -> EAST prefix scale/sign shift causes negative transfer when
# re-normalized against quiet EAST prefixes:
#   - Mir_VV: 14-29x quiet-prefix scale collapse turns routine EAST H-mode ELMs into +15sigma triggers.
#   - sxr_kurt: cross-device pre-disruption sign flip + 7.5x-164x era prefix-IQR jump.
DEFAULT_ALIGN_EXCLUDE_CHANNELS: tuple[str, ...] = ("Mir_VV", "sxr_kurt")


class OnlineAligner:
    """Tier-1 Unlabeled Causal Online Alignment State.

    Combines an equal-shot-weighted sliding window (maxlen=128) with an equal-shot EMA
    retaining exact between-shot variance:
        v_new = (1 - eta) * v_old + eta * v_s + eta * (1 - eta) * (m_s - mu_old)^2
    Updates strictly between shots (never uses labels or future samples).

    Protections against cross-device negative transfer:
      - `clip_sigma=3.0` + `hybrid_scale_cap=1.5` (once len(history) >= 16) prevent L2 EMA
        heavy-tail scale inflation (previously 1.8x-3.8x on xuv_var/n=1/sxr_var in E5).
      - `exclude_channels` (default `("Mir_VV", "sxr_kurt")`) keeps scale-collapsed /
        sign-flipped channels pinned to `source_coords`.
      - `freeze_after` (or `mode="hybrid_freeze32"`) optionally anchors coordinates after
        `N` target shots so downstream target memory and E-CAAD see a stationary frame.
    """

    def __init__(
        self,
        source_coords: np.ndarray,
        *,
        mode: str = "hybrid",
        window_size: int = 128,
        ema_eta: float = 1.0 / 32.0,
        clip_sigma: float = 3.0,
        warmup_shots: int = 8,
        hybrid_scale_cap: float | None = 1.5,
        exclude_channels: Sequence[str] = DEFAULT_ALIGN_EXCLUDE_CHANNELS,
        freeze_after: int | None = None,
    ) -> None:
        if mode not in ("hybrid", "hybrid_freeze32", "window128", "ema_between_var"):
            raise ValueError(f"unknown OnlineAligner mode: {mode!r}")
        sc = np.asarray(source_coords, dtype=np.float64)
        if sc.shape != (3, len(WORK21_CHANNELS)) or not np.isfinite(sc).all():
            raise ValueError(f"source_coords must be finite (3, {len(WORK21_CHANNELS)}), got {sc.shape}")
        self.source_coords: np.ndarray = sc.copy()
        self.mode = mode
        self._base_mode = "hybrid" if mode == "hybrid_freeze32" else mode
        self.window_size = int(window_size)
        self.ema_eta = float(ema_eta)
        self.clip_sigma = float(clip_sigma)
        self.warmup_shots = int(warmup_shots)
        self.hybrid_scale_cap: float | None = None if hybrid_scale_cap is None else float(hybrid_scale_cap)
        self.exclude_channels: tuple[str, ...] = tuple(str(c) for c in exclude_channels)
        for ch in self.exclude_channels:
            if ch not in WORK21_INDEX:
                raise ValueError(f"unknown channel in exclude_channels: {ch!r}")
        self._exclude_idx: np.ndarray = np.array(
            [WORK21_INDEX[c] for c in self.exclude_channels], dtype=np.int64
        )
        if freeze_after is None and mode == "hybrid_freeze32":
            self.freeze_after: int | None = 32
        else:
            self.freeze_after = None if freeze_after is None else int(freeze_after)

        self.history: deque[np.ndarray] = deque(maxlen=self.window_size)
        self._n_updates: int = 0
        n_c = len(WORK21_CHANNELS)
        self._ema_n: np.ndarray = np.zeros(n_c, dtype=np.int64)
        self._ema_mu: np.ndarray = sc[0].copy()
        self._ema_var: np.ndarray = (sc[1] ** 2).copy()
        self._ema_within: np.ndarray = sc[2].copy()
        self._cached_before: np.ndarray | None = sc.copy()

    @classmethod
    def fit_source(
        cls,
        prefix_summaries: Sequence[np.ndarray],
        *,
        mode: str = "hybrid",
        window_size: int = 128,
        ema_eta: float = 1.0 / 32.0,
        clip_sigma: float = 3.0,
        hybrid_scale_cap: float | None = 1.5,
        exclude_channels: Sequence[str] = DEFAULT_ALIGN_EXCLUDE_CHANNELS,
        freeze_after: int | None = None,
    ) -> "OnlineAligner":
        src_coords = compute_window_coordinates(prefix_summaries, fallback=None)
        return cls(
            src_coords,
            mode=mode,
            window_size=window_size,
            ema_eta=ema_eta,
            clip_sigma=clip_sigma,
            hybrid_scale_cap=hybrid_scale_cap,
            exclude_channels=exclude_channels,
            freeze_after=freeze_after,
        )

    def _ema_step_arrays(
        self,
        mu: np.ndarray,
        var: np.ndarray,
        within: np.ndarray,
        n_seen: np.ndarray,
        pref: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mu_o = mu.copy()
        var_o = var.copy()
        w_o = within.copy()
        n_o = n_seen.copy()
        eta = self.ema_eta

        for c in range(len(WORK21_CHANNELS)):
            m_s = float(pref[0, c])
            s_s = float(pref[1, c])
            if not (np.isfinite(m_s) and np.isfinite(s_s)):
                continue
            # Ignore completely dormant all-zero channels (e.g. Mir_avg_amp/fre when inactive)
            if c != W_QA and m_s == 0.0 and s_s == 0.0:
                continue
            v_s = s_s * s_s
            if n_o[c] == 0:
                mu_o[c] = m_s
                var_o[c] = max(v_s, (0.02 * abs(m_s)) ** 2, 1e-12)
                w_o[c] = max(s_s, 1e-6)
                n_o[c] = 1
            else:
                delta = m_s - mu_o[c]
                if n_o[c] >= self.warmup_shots:
                    sig = float(np.sqrt(max(var_o[c], 1e-12)))
                    lim = self.clip_sigma * sig
                    delta = float(np.clip(delta, -lim, lim))
                # Effective learning rate decays smoothly during early cold start (1/(n+1) down to eta)
                a = max(eta, 1.0 / float(n_o[c] + 1))
                var_o[c] = max(
                    (1.0 - a) * var_o[c] + a * v_s + a * (1.0 - a) * (delta * delta),
                    (0.02 * abs(mu_o[c])) ** 2,
                    1e-12,
                )
                mu_o[c] = mu_o[c] + a * delta
                w_o[c] = max((1.0 - a) * w_o[c] + a * s_s, 1e-6)
                n_o[c] += 1
        return mu_o, var_o, w_o, n_o

    def _assemble_coords(
        self,
        hist_list: list[np.ndarray],
        mu: np.ndarray,
        var: np.ndarray,
        within: np.ndarray,
        n_seen: np.ndarray,
    ) -> np.ndarray:
        if not hist_list:
            return self.source_coords.copy()
        win_coords = compute_window_coordinates(hist_list, fallback=self.source_coords)
        if self._base_mode == "window128":
            out = win_coords.copy()
        else:
            ema_scale = np.sqrt(np.maximum(var, 1e-12))
            ema_scale = np.maximum.reduce([ema_scale, within, 0.02 * np.abs(mu), np.full_like(mu, 1e-6)])
            ema_change = np.maximum(within, 0.01 * ema_scale)
            ema_coords = np.stack([mu, ema_scale, ema_change], axis=0)
            unseen = n_seen == 0
            ema_coords[:, unseen] = self.source_coords[:, unseen]
            ema_coords[1, W_QA] = max(float(ema_coords[1, W_QA]), 0.01)
            ema_coords[2, W_QA] = max(float(ema_coords[2, W_QA]), 0.002)

            if self._base_mode == "ema_between_var":
                out = ema_coords.copy()
            else:
                # hybrid: robust window median/IQR center & change, with bounded between-shot variance protection
                out = win_coords.copy()
                has_ema = n_seen >= 2
                hy_scale = np.maximum(win_coords[1, has_ema], 0.75 * ema_coords[1, has_ema])
                if self.hybrid_scale_cap is not None and len(hist_list) >= 16:
                    hy_scale = np.minimum(hy_scale, self.hybrid_scale_cap * win_coords[1, has_ema])
                out[1, has_ema] = hy_scale
                out[2, has_ema] = np.maximum(win_coords[2, has_ema], 0.01 * out[1, has_ema])

        if len(self._exclude_idx):
            out[:, self._exclude_idx] = self.source_coords[:, self._exclude_idx]
        return out

    def coords_for_shot(
        self,
        current_prefix: np.ndarray | None = None,
        *,
        align: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (before_32, after_32) each of shape (3, 21) strictly causally."""
        if not align:
            return self.source_coords.copy(), self.source_coords.copy()

        if self._cached_before is None:
            hist_before = list(self.history)
            self._cached_before = self._assemble_coords(
                hist_before, self._ema_mu, self._ema_var, self._ema_within, self._ema_n
            )
        before = self._cached_before.copy()
        if current_prefix is None:
            return before, before.copy()
        if self.freeze_after is not None and self._n_updates >= self.freeze_after:
            return before, before.copy()

        hist_before = list(self.history)

        hist_after = [*hist_before[-(self.window_size - 1) :], np.asarray(current_prefix, dtype=np.float64)] if self.window_size > 1 else [np.asarray(current_prefix, dtype=np.float64)]
        mu_a, var_a, w_a, n_a = self._ema_step_arrays(
            self._ema_mu, self._ema_var, self._ema_within, self._ema_n, np.asarray(current_prefix, dtype=np.float64)
        )
        after = self._assemble_coords(hist_after, mu_a, var_a, w_a, n_a)
        return before, after

    def update_after_shot(self, prefix_summary: np.ndarray) -> None:
        """Commit completed shot's causal prefix summary into Tier-1 memory."""
        pref = np.asarray(prefix_summary, dtype=np.float64)
        if pref.shape != (2, len(WORK21_CHANNELS)):
            raise ValueError(f"expected (2, {len(WORK21_CHANNELS)}) prefix_summary, got {pref.shape}")
        if self.freeze_after is not None and self._n_updates >= self.freeze_after:
            return
        self._n_updates += 1
        self.history.append(pref.copy())
        self._ema_mu, self._ema_var, self._ema_within, self._ema_n = self._ema_step_arrays(
            self._ema_mu, self._ema_var, self._ema_within, self._ema_n, pref
        )
        self._cached_before = None

    def clone(self) -> "OnlineAligner":
        obj = OnlineAligner(
            self.source_coords,
            mode=self.mode,
            window_size=self.window_size,
            ema_eta=self.ema_eta,
            clip_sigma=self.clip_sigma,
            warmup_shots=self.warmup_shots,
            hybrid_scale_cap=self.hybrid_scale_cap,
            exclude_channels=self.exclude_channels,
            freeze_after=self.freeze_after,
        )
        obj.load_state_dict(self.state_dict())
        return obj

    def state_dict(self) -> dict[str, Any]:
        return {
            "source_coords": self.source_coords.tolist(),
            "mode": self.mode,
            "window_size": self.window_size,
            "ema_eta": self.ema_eta,
            "clip_sigma": self.clip_sigma,
            "warmup_shots": self.warmup_shots,
            "hybrid_scale_cap": self.hybrid_scale_cap,
            "exclude_channels": list(self.exclude_channels),
            "freeze_after": self.freeze_after,
            "n_updates": self._n_updates,
            "history": [h.tolist() for h in self.history],
            "ema_n": self._ema_n.tolist(),
            "ema_mu": self._ema_mu.tolist(),
            "ema_var": self._ema_var.tolist(),
            "ema_within": self._ema_within.tolist(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.source_coords = np.asarray(state["source_coords"], dtype=np.float64)
        self.mode = str(state["mode"])
        self._base_mode = "hybrid" if self.mode == "hybrid_freeze32" else self.mode
        self.window_size = int(state["window_size"])
        self.ema_eta = float(state["ema_eta"])
        self.clip_sigma = float(state["clip_sigma"])
        self.warmup_shots = int(state["warmup_shots"])
        cap = state.get("hybrid_scale_cap", 1.5)
        self.hybrid_scale_cap = None if cap is None else float(cap)
        excl = state.get("exclude_channels", DEFAULT_ALIGN_EXCLUDE_CHANNELS)
        self.exclude_channels = tuple(str(c) for c in excl)
        self._exclude_idx = np.array([WORK21_INDEX[c] for c in self.exclude_channels], dtype=np.int64)
        frz = state.get("freeze_after", 32 if self.mode == "hybrid_freeze32" else None)
        self.freeze_after = None if frz is None else int(frz)
        self.history = deque(
            (np.asarray(h, dtype=np.float64) for h in state["history"]),
            maxlen=self.window_size,
        )
        self._n_updates = int(state.get("n_updates", len(self.history)))
        self._ema_n = np.asarray(state["ema_n"], dtype=np.int64)
        self._ema_mu = np.asarray(state["ema_mu"], dtype=np.float64)
        self._ema_var = np.asarray(state["ema_var"], dtype=np.float64)
        self._ema_within = np.asarray(state["ema_within"], dtype=np.float64)
        self._cached_before = None


def _compute_moments_batch(work: np.ndarray, grid: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorized exact sample-index trailing moments on `grid` (shape (G, 21))."""
    good = np.isfinite(work)
    clean = np.where(good, work, 0.0)
    n_c = work.shape[1]
    zeros = np.zeros((1, n_c), dtype=np.float64)
    counts = np.vstack([zeros, np.cumsum(good, axis=0, dtype=np.float64)])
    sums = np.vstack([zeros, np.cumsum(clean, axis=0, dtype=np.float64)])
    squares = np.vstack([zeros, np.cumsum(clean * clean, axis=0, dtype=np.float64)])

    def mean(width: int, offset: int = 0, squared: bool = False) -> np.ndarray:
        end = np.maximum(grid + 1 - offset, 0)
        start = np.maximum(end - width, 0)
        n = (end - start)[:, None].astype(np.float64)
        totals = squares if squared else sums
        ok = (n > 0) & ((counts[end] - counts[start]) == n)
        return np.where(ok, (totals[end] - totals[start]) / np.maximum(n, 1.0), np.nan)

    m5 = mean(5)
    m8 = mean(8)
    m16 = mean(16)
    m20 = mean(20)
    m32 = mean(32)
    m100 = mean(100)
    m128 = mean(128)
    p8 = mean(8, 8)
    p32 = mean(32, 32)
    p48 = mean(48, 16)
    p96 = mean(96, 32)

    s8 = np.sqrt(np.maximum(0.0, mean(8, squared=True) - m8 * m8))
    s32 = np.sqrt(np.maximum(0.0, mean(32, squared=True) - m32 * m32))
    ps32 = np.sqrt(np.maximum(0.0, mean(32, 32, squared=True) - p32 * p32))
    rms32 = np.sqrt(np.maximum(0.0, mean(32, squared=True)))
    prms32 = np.sqrt(np.maximum(0.0, mean(32, 32, squared=True)))

    # Old Ip 127 samples ago (exact cand17 parity)
    old_ip = np.full(len(grid), np.nan, dtype=np.float64)
    elig = grid >= 127
    old_idx = np.maximum(0, grid - 127)
    ok_ip = elig & ((counts[grid + 1, W_IP] - counts[old_idx, W_IP]) == 128.0)
    old_ip[ok_ip] = work[old_idx[ok_ip], W_IP]

    # Exact causal HL-3 100-sample linear extrapolation on 4 HL3 channels (vectorized FIR)
    hl3_pred = np.full((len(grid), len(HL3_WORK_IDX)), np.nan, dtype=np.float64)
    min_g = HL3_FIT_WIN + HL3_GAP - 1  # 119
    elig_hl3 = np.flatnonzero(grid >= min_g)
    if len(elig_hl3):
        sub_work = work[:, HL3_WORK_IDX]  # (T, 4)
        win_all = np.lib.stride_tricks.sliding_window_view(sub_work, HL3_FIT_WIN, axis=0)  # (T-99, 4, 100)
        wins = win_all[grid[elig_hl3] - min_g]  # (G_elig, 4, 100)
        ok_col = np.isfinite(wins).all(axis=2)  # (G_elig, 4)
        clean_w = np.where(np.isfinite(wins), wins, 0.0)
        pred = np.einsum("gcw,w->gc", clean_w, HL3_FIR_WEIGHTS)
        hl3_pred[elig_hl3] = np.where(ok_col, pred, np.nan)

    return {
        "m5": m5,
        "m8": m8,
        "m16": m16,
        "m20": m20,
        "m32": m32,
        "m100": m100,
        "m128": m128,
        "p8": p8,
        "p32": p32,
        "p48": p48,
        "p96": p96,
        "s8": s8,
        "s32": s32,
        "ps32": ps32,
        "rms32": rms32,
        "prms32": prms32,
        "old_ip": old_ip,
        "hl3_pred": hl3_pred,
    }


def _gated_baseline_step(
    b_prev: np.ndarray,
    last_d: np.ndarray,
    start_d: np.ndarray,
    scale_d: np.ndarray,
    roll_dev_d: np.ndarray,
    *,
    beta: float = 0.02,
    vol_med_lim: float = 1.2,
    vol_max_lim: float = 3.0,
    step_sigma: float = 3.0,
    bound_sigma: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Single causal update step for the gated slow flat-top baseline tracker (11 channels).

    Returns (gated_dev_current, b_next) using b_prev BEFORE incorporating last_d!
    """
    # Output uses b_prev (strictly prior state)
    gated_dev = (last_d - b_prev) / scale_d

    # Update b_next only if plasma is locally quiet across dynamic channels
    abs_r = np.abs(roll_dev_d)
    fin_r = abs_r[np.isfinite(abs_r)]
    if len(fin_r) == 0:
        is_quiet = True
    else:
        is_quiet = (float(np.median(fin_r)) < vol_med_lim) and (float(np.max(fin_r)) < vol_max_lim)

    b_next = b_prev.copy()
    # Initialize any still-NaN slots from last_d
    init_mask = (~np.isfinite(b_next)) & np.isfinite(last_d)
    b_next[init_mask] = last_d[init_mask]

    if is_quiet:
        ok = np.isfinite(last_d) & np.isfinite(b_next) & np.isfinite(scale_d)
        within_step = ok & (np.abs(last_d - b_next) <= step_sigma * scale_d)
        cand = (1.0 - beta) * b_next + beta * last_d
        # Bound relative to start32 so slow drift never runs away
        has_st = within_step & np.isfinite(start_d)
        lo = start_d - bound_sigma * scale_d
        hi = start_d + bound_sigma * scale_d
        cand_clamped = np.where(has_st, np.clip(cand, lo, hi), cand)
        b_next = np.where(within_step, cand_clamped, b_next)

    return gated_dev, b_next


if _njit is not None:

    @_njit(cache=True)
    def _run_gated_baseline_loop_njit(
        last_d: np.ndarray,
        start_d: np.ndarray,
        scale_d: np.ndarray,
        roll_dev: np.ndarray,
        beta: float,
        vol_med_lim: float,
        vol_max_lim: float,
        step_sigma: float,
        bound_sigma: float,
    ) -> np.ndarray:
        g_len, n_d = last_d.shape
        out = np.empty((g_len, n_d), dtype=np.float64)
        b_cur = np.empty(n_d, dtype=np.float64)
        for j in range(n_d):
            v = start_d[0, j]
            if not np.isfinite(v) and np.isfinite(last_d[0, j]):
                v = last_d[0, j]
            b_cur[j] = v
        buf = np.empty(n_d, dtype=np.float64)
        for k in range(g_len):
            cnt = 0
            max_r = 0.0
            for j in range(n_d):
                out[k, j] = (last_d[k, j] - b_cur[j]) / scale_d[k, j]
                rv = abs(roll_dev[k, j])
                if np.isfinite(rv):
                    buf[cnt] = rv
                    if rv > max_r:
                        max_r = rv
                    cnt += 1
            if cnt == 0:
                is_quiet = True
            else:
                med_r = float(np.median(buf[:cnt]))
                is_quiet = (med_r < vol_med_lim) and (max_r < vol_max_lim)
            for j in range(n_d):
                ld = last_d[k, j]
                if not np.isfinite(b_cur[j]) and np.isfinite(ld):
                    b_cur[j] = ld
                if is_quiet and np.isfinite(ld) and np.isfinite(b_cur[j]) and np.isfinite(scale_d[k, j]):
                    sc = scale_d[k, j]
                    if abs(ld - b_cur[j]) <= step_sigma * sc:
                        cand = (1.0 - beta) * b_cur[j] + beta * ld
                        sd = start_d[k, j]
                        if np.isfinite(sd):
                            lo = sd - bound_sigma * sc
                            hi = sd + bound_sigma * sc
                            if cand < lo:
                                cand = lo
                            elif cand > hi:
                                cand = hi
                        b_cur[j] = cand
        return out
else:
    _run_gated_baseline_loop_njit = None


def _assemble_features_and_seq(
    last: np.ndarray,  # (G, 21)
    start_ref: np.ndarray,  # (G, 21)
    coords: np.ndarray,  # (G, 3, 21)
    moments: dict[str, np.ndarray],
    gated_dev: np.ndarray,  # (G, 11)
    bt_valid_g: np.ndarray,  # (G,) bool
    ciii_valid_g: np.ndarray,  # (G,) bool
    mir_active_g: np.ndarray,  # (G,) bool
    *,
    return_seq: bool = True,
    include_dual_baseline: bool = True,
    include_decaf: bool = True,
    include_hl3: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Single source of truth for assembling the 301 tabular features and 38 sequence channels."""
    g_len = last.shape[0]
    center = coords[:, 0, :]  # (G, 21)
    scale = coords[:, 1, :]  # (G, 21)
    change = coords[:, 2, :]  # (G, 21)

    # Core 17 views
    c17 = slice(0, 17)
    last17 = last[:, c17]
    start17 = start_ref[:, c17]
    ctr17, scl17, chg17 = center[:, c17], scale[:, c17], change[:, c17]

    m8 = moments["m8"][:, c17]
    m16 = moments["m16"][:, c17]
    m20 = moments["m20"]
    m32 = moments["m32"][:, c17]
    m100 = moments["m100"]
    m128 = moments["m128"][:, c17]
    p8 = moments["p8"][:, c17]
    p32 = moments["p32"][:, c17]
    p48 = moments["p48"][:, c17]
    p96 = moments["p96"][:, c17]
    s8 = moments["s8"][:, c17]
    s32 = moments["s32"][:, c17]
    ps32 = moments["ps32"][:, c17]
    rms32 = moments["rms32"][:, c17]
    prms32 = moments["prms32"][:, c17]

    # 1. Multiscale 17 (238 cols)
    d8 = m8 - p8
    d16_48 = m16 - p48
    d32_96 = m32 - p96
    # For qa_log_ratio = log(qa/qa_ref), d(log qa)/dt IS already the physical relative slope (dqa/dt)/qa;
    # avoid dividing by ~0 log-ratio by using denominator floor 1.0 on W_QA.
    slope_floor = 0.02 * scl17
    slope_floor[:, W_QA] = 1.0
    p8_s = p8.copy()
    p48_s = p48.copy()
    p96_s = p96.copy()
    p8_s[:, W_QA] = 1.0
    p48_s[:, W_QA] = 1.0
    p96_s[:, W_QA] = 1.0
    slp8 = _safe_ratio(d8, p8_s, slope_floor) / 0.008
    slp16_48 = _safe_ratio(d16_48, p48_s, slope_floor) / 0.032
    slp32_96 = _safe_ratio(d32_96, p96_s, slope_floor) / 0.064
    vol_g = _safe_ratio(s32 - ps32, ps32, 0.01 * chg17)
    pref_dev17 = (last17 - start17) / scl17

    cols: list[np.ndarray] = [
        (last17 - ctr17) / scl17,
        (m8 - ctr17) / scl17,
        (m32 - ctr17) / scl17,
        (m128 - ctr17) / scl17,
        d8 / chg17,
        d16_48 / chg17,
        d32_96 / chg17,
        slp8,
        slp16_48,
        slp32_96,
        s8 / chg17,
        s32 / chg17,
        vol_g,
        pref_dev17,
    ]

    # 2. Dual intra-shot baseline (22 cols)
    roll_dev = (m20[:, DUAL_WORK_IDX] - m100[:, DUAL_WORK_IDX]) / change[:, DUAL_WORK_IDX]
    if include_dual_baseline:
        cols.extend([roll_dev, gated_dev])
    else:
        zeros_d = np.zeros((g_len, len(DUAL_WORK_IDX)), dtype=np.float64)
        cols.extend([zeros_d, zeros_d])

    # 3. DECAF runaway excursion power (6 cols)
    dy_dev = pref_dev17[:, W_DY]
    dx_dev = pref_dev17[:, W_DX]
    dy_vel8 = d8[:, W_DY] / chg17[:, W_DY]
    dx_vel8 = d8[:, W_DX] / chg17[:, W_DX]
    dy_vel32 = d32_96[:, W_DY] / chg17[:, W_DY]
    decaf_dy_abs = np.abs(dy_dev)
    decaf_dx_abs = np.abs(dx_dev)
    decaf_dy_pow = dy_dev * dy_vel8
    decaf_dx_pow = dx_dev * dx_vel8
    decaf_dy_pow32 = dy_dev * dy_vel32
    decaf_pos_run = np.maximum(0.0, np.nan_to_num(decaf_dy_pow, nan=0.0)) + np.maximum(
        0.0, np.nan_to_num(decaf_dx_pow, nan=0.0)
    )
    if include_decaf:
        cols.append(
            np.column_stack(
                [decaf_dy_abs, decaf_dx_abs, decaf_dy_pow, decaf_dx_pow, decaf_dy_pow32, decaf_pos_run]
            )
        )
    else:
        cols.append(np.zeros((g_len, len(DECAF_NAMES)), dtype=np.float64))

    # 4. HL-3 100ms causal linear detrend residual (8 cols)
    if include_hl3:
        hl3_res = (moments["m8"][:, HL3_WORK_IDX] - moments["hl3_pred"]) / change[:, HL3_WORK_IDX]
        cols.extend([hl3_res, np.abs(hl3_res)])
    else:
        cols.append(np.zeros((g_len, 2 * len(HL3_WORK_IDX)), dtype=np.float64))

    # 5. Cross-channel physics interactions (16 cols: 12 cand17 + 4 new)
    mag_idx = [W_N1, W_MV]
    mag_rms = rms32[:, mag_idx] / scl17[:, mag_idx]
    mag_growth = _safe_ratio(
        rms32[:, mag_idx] - prms32[:, mag_idx], prms32[:, mag_idx], 0.01 * scl17[:, mag_idx]
    )
    mag_joint = np.sqrt(np.maximum(0.0, mag_growth[:, 0]) * np.maximum(0.0, mag_growth[:, 1]))

    xy_idx = [W_DX, W_DY]
    xy_norm = np.sqrt(np.sum(scl17[:, xy_idx] ** 2, axis=1))
    pos_amp = np.sqrt(np.sum((last17[:, xy_idx] - start17[:, xy_idx]) ** 2, axis=1))
    prior_amp = np.sqrt(np.sum((p8[:, xy_idx] - start17[:, xy_idx]) ** 2, axis=1))
    pos_amp_norm = pos_amp / xy_norm
    pos_rate = (pos_amp - prior_amp) / xy_norm / 0.008

    rad_idx = [W_SXR_V, W_XUV_V]
    rad_growth = _safe_ratio(
        m32[:, rad_idx] - p32[:, rad_idx], p32[:, rad_idx], 0.01 * scl17[:, rad_idx]
    )
    rad_joint = np.sqrt(np.maximum(0.0, rad_growth[:, 0]) * np.maximum(0.0, rad_growth[:, 1]))

    sx_shape = np.sqrt(np.mean(pref_dev17[:, [W_SXR_S, W_SXR_K]] ** 2, axis=1))
    xu_shape = np.sqrt(np.mean(pref_dev17[:, [W_XUV_S, W_XUV_K]] ** 2, axis=1))
    rad_shape_joint = np.sqrt(sx_shape * xu_shape)

    old_ip = moments["old_ip"]
    ip_drop127 = np.full(g_len, np.nan, dtype=np.float64)
    ok_d127 = np.isfinite(old_ip) & (old_ip != 0.0) & np.isfinite(last17[:, W_IP])
    np.divide(old_ip - last17[:, W_IP], np.abs(old_ip), out=ip_drop127, where=ok_d127)

    m100_ip = m100[:, W_IP]
    m20_ip = m20[:, W_IP]
    ip_drop_20_100 = np.full(g_len, np.nan, dtype=np.float64)
    ok_d20 = np.isfinite(m100_ip) & np.isfinite(m20_ip) & (np.abs(m100_ip) > 1e3)
    np.divide(m100_ip - m20_ip, np.maximum(np.abs(m100_ip), 1e3), out=ip_drop_20_100, where=ok_d20)

    c32_vl = np.nan_to_num(d32_96[:, W_VL] / chg17[:, W_VL], nan=0.0)
    c32_sxrm = np.nan_to_num(d32_96[:, W_SXR_M] / chg17[:, W_SXR_M], nan=0.0)
    xuv_vg = np.nan_to_num(rad_growth[:, 1], nan=0.0)
    rad_collapse = np.arcsinh(
        np.maximum(0.0, c32_vl) * np.maximum(0.0, -c32_sxrm)
        + np.maximum(0.0, xuv_vg) * np.maximum(0.0, -c32_sxrm)
    )
    pos_runaway = np.arcsinh(
        np.sqrt(
            np.maximum(0.0, np.nan_to_num(decaf_dy_pow, nan=0.0)) ** 2
            + np.maximum(0.0, np.nan_to_num(decaf_dx_pow, nan=0.0)) ** 2
        )
    )
    vl_pd = np.nan_to_num(pref_dev17[:, W_VL], nan=0.0)
    zp_pd = np.nan_to_num(pref_dev17[:, W_ZP], nan=0.0)
    res_surge = np.arcsinh(np.maximum(0.0, vl_pd) * np.maximum(0.0, zp_pd))

    cols.append(
        np.column_stack(
            [
                mag_rms[:, 0],
                mag_rms[:, 1],
                mag_growth[:, 0],
                mag_growth[:, 1],
                mag_joint,
                pos_amp_norm,
                pos_rate,
                rad_growth[:, 0],
                rad_growth[:, 1],
                rad_joint,
                rad_shape_joint,
                ip_drop127,
                ip_drop_20_100,
                rad_collapse,
                pos_runaway,
                res_surge,
            ]
        )
    )

    # 6. Compact target-gated auxiliary block (11 cols)
    ciii_v_f = ciii_valid_g.astype(np.float64)
    ciii_p_dev = np.where(
        ciii_valid_g, (last[:, W_CIII] - start_ref[:, W_CIII]) / scale[:, W_CIII], np.nan
    )
    ciii_d20 = np.where(
        ciii_valid_g, (m20[:, W_CIII] - m100[:, W_CIII]) / change[:, W_CIII], np.nan
    )

    mir_a_f = mir_active_g.astype(np.float64)
    m8_mamp = moments["m8"][:, W_MAMP]
    mir_amp_log = np.where(
        mir_active_g & np.isfinite(m8_mamp),
        np.log1p(np.maximum(0.0, m8_mamp / np.maximum(scale[:, W_MAMP], 1e-6))),
        0.0,
    )
    mir_amp_d20 = (m20[:, W_MAMP] - m100[:, W_MAMP]) / change[:, W_MAMP]
    m8_mfre = moments["m8"][:, W_MFRE]
    p32_mfre = moments["p32"][:, W_MFRE]
    fre_ok = mir_active_g & np.isfinite(m8_mfre) & np.isfinite(p32_mfre) & (p32_mfre > 10.0)
    mir_fre_drop = np.where(fre_ok, (p32_mfre - m8_mfre) / np.maximum(np.abs(p32_mfre), 50.0), 0.0)
    mg_max = np.maximum(
        np.nan_to_num(mag_growth[:, 0], nan=0.0), np.nan_to_num(mag_growth[:, 1], nan=0.0)
    )
    mode_locking = mir_a_f * np.maximum(0.0, mg_max) * np.maximum(0.0, mir_fre_drop)
    m8_modn = moments["m8"][:, W_MODN]
    mode_n_act = np.where(np.isfinite(m8_modn), np.clip(m8_modn, 0.0, 5.0), 0.0)

    bt_v_f = bt_valid_g.astype(np.float64)
    qa_d20 = np.where(bt_valid_g, (m20[:, W_QA] - m100[:, W_QA]) / change[:, W_QA], np.nan)

    cols.append(
        np.column_stack(
            [
                ciii_v_f,
                ciii_p_dev,
                ciii_d20,
                mir_a_f,
                mir_amp_log,
                mir_amp_d20,
                mir_fre_drop,
                mode_locking,
                mode_n_act,
                bt_v_f,
                qa_d20,
            ]
        )
    )

    X = np.column_stack(cols).astype(np.float32)
    # Clip extreme numeric overflows while preserving NaN for tree missingness routing
    fin = np.isfinite(X)
    X = np.where(fin, np.clip(X, -1e5, 1e5), np.where(np.isnan(X), np.nan, np.sign(X) * 1e5)).astype(
        np.float32
    )

    seq: np.ndarray | None = None
    if return_seq:
        m5 = moments["m5"]  # (G, 21)
        lvl_raw = (m5[:, SEQ_LEVEL_WORK_IDX] - center[:, SEQ_LEVEL_WORK_IDX]) / scale[:, SEQ_LEVEL_WORK_IDX]
        lvl_seq = np.where(np.isfinite(lvl_raw), np.arcsinh(np.clip(lvl_raw, -50.0, 50.0)), 0.0)
        dev_raw = (m5[:, SEQ_DEV_WORK_IDX] - start_ref[:, SEQ_DEV_WORK_IDX]) / scale[:, SEQ_DEV_WORK_IDX]
        dev_seq = np.where(np.isfinite(dev_raw), np.arcsinh(np.clip(dev_raw, -50.0, 50.0)), 0.0)
        mask_seq = np.column_stack([bt_v_f, ciii_v_f, mir_a_f])
        seq = np.column_stack([lvl_seq, dev_seq, mask_seq]).astype(np.float32)

    return X, seq


def batch_extract(
    sig: ShotSignals,
    aligner: OnlineAligner | None = None,
    *,
    align: bool = True,
    stride: int = STRIDE,
    return_seq: bool = True,
    include_dual_baseline: bool = True,
    include_decaf: bool = True,
    include_hl3: bool = True,
) -> BatchExtractResult:
    """Strictly causal vectorized feature & sequence extraction for a single shot.

    Returns BatchExtractResult(times_grid, X, seq, prefix_summary, ip_init_A).
    """
    t_len = len(sig.times)
    spec = get_feature_spec()
    if t_len == 0:
        return BatchExtractResult(
            times_grid=np.empty(0, dtype=np.float64),
            X=np.empty((0, spec.n_features), dtype=np.float32),
            seq=np.empty((0, spec.n_seq_channels), dtype=np.float32) if return_seq else None,
            prefix_summary=np.full((2, len(WORK21_CHANNELS)), np.nan, dtype=np.float64),
            ip_init_A=float("nan"),
        )

    work = _build_work21_matrix(sig.values, sig.available, sig.masks)
    pref_sum = prefix_summary_from_work21(work)

    if aligner is None:
        # Standalone fallback: self-aligned only for testing/inspection when no aligner passed
        src_c = compute_window_coordinates([pref_sum], fallback=None)
        before_c, after_c = src_c, src_c
    else:
        before_c, after_c = aligner.coords_for_shot(pref_sum, align=align)

    grid = np.arange(0, t_len, int(stride), dtype=np.int64)
    g_len = len(grid)
    moments = _compute_moments_batch(work, grid)

    # Strictly causal coordinate switch: before_c for grid < 31, after_c for grid >= 31
    coords = np.repeat(before_c[None, :, :], g_len, axis=0)
    coords[grid >= START_SAMPLES - 1] = after_c

    # Strictly causal prefix reference: median(work[:g+1]) for g < 31, prefix(work[:32]) for g >= 31
    start_ref = np.repeat(pref_sum[0][None, :], g_len, axis=0)
    early_idx = np.flatnonzero(grid < START_SAMPLES - 1)
    if len(early_idx):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            for pos in early_idx:
                g = int(grid[pos])
                if g == 0:
                    start_ref[pos] = work[0]
                else:
                    start_ref[pos] = np.nanmedian(work[: g + 1], axis=0)

    last_g = work[grid]

    # Causal gated slow flat-top baseline tracker across grid points
    if include_dual_baseline:
        last_d = np.ascontiguousarray(last_g[:, DUAL_WORK_IDX], dtype=np.float64)
        start_d = np.ascontiguousarray(start_ref[:, DUAL_WORK_IDX], dtype=np.float64)
        scale_d = np.ascontiguousarray(coords[:, 1, :][:, DUAL_WORK_IDX], dtype=np.float64)
        roll_dev = np.ascontiguousarray(
            (moments["m20"][:, DUAL_WORK_IDX] - moments["m100"][:, DUAL_WORK_IDX])
            / coords[:, 2, :][:, DUAL_WORK_IDX],
            dtype=np.float64,
        )
        if _run_gated_baseline_loop_njit is not None:
            gated_dev = _run_gated_baseline_loop_njit(
                last_d, start_d, scale_d, roll_dev, 0.02, 1.2, 3.0, 3.0, 4.0
            )
        else:
            gated_dev = np.zeros((g_len, len(DUAL_WORK_IDX)), dtype=np.float64)
            b_cur = start_d[0].copy()
            for k in range(g_len):
                if k == 0:
                    init_m = (~np.isfinite(b_cur)) & np.isfinite(last_d[0])
                    b_cur[init_m] = last_d[0, init_m]
                gated_dev[k], b_cur = _gated_baseline_step(
                    b_cur, last_d[k], start_d[k], scale_d[k], roll_dev[k]
                )
    else:
        gated_dev = np.zeros((g_len, len(DUAL_WORK_IDX)), dtype=np.float64)

    bt_g = sig.masks["bt_valid"][grid]
    ciii_g = sig.masks["ciii_valid"][grid]
    mir_g = sig.masks["mir_active"][grid]

    X, seq = _assemble_features_and_seq(
        last_g,
        start_ref,
        coords,
        moments,
        gated_dev,
        bt_g,
        ciii_g,
        mir_g,
        return_seq=return_seq,
        include_dual_baseline=include_dual_baseline,
        include_decaf=include_decaf,
        include_hl3=include_hl3,
    )

    # Causal prefix-100 |Ip| init
    ip_init_A = float(sig.meta.get("ip_init_A", float("nan")))
    if not np.isfinite(ip_init_A):
        p_ip = sig.ip_A[: min(100, t_len)][sig.available[: min(100, t_len), IDX_IP]]
        ip_init_A = float(np.median(np.abs(p_ip))) if len(p_ip) else float("nan")

    return BatchExtractResult(
        times_grid=sig.times[grid].copy(),
        X=X,
        seq=seq,
        prefix_summary=pref_sum,
        ip_init_A=ip_init_A,
    )


class OnlineFeatureExtractor:
    """Sample-by-sample strictly causal streaming feature extractor (O(512 * 21) memory).

    Guaranteed numerical parity with `batch_extract()`.
    """

    def __init__(
        self,
        aligner: OnlineAligner,
        *,
        align: bool = True,
        stride: int = STRIDE,
        return_seq: bool = True,
        include_dual_baseline: bool = True,
        include_decaf: bool = True,
        include_hl3: bool = True,
    ) -> None:
        self.aligner = aligner
        self.align = bool(align)
        self.stride = int(stride)
        self.return_seq = bool(return_seq)
        self.include_dual_baseline = bool(include_dual_baseline)
        self.include_decaf = bool(include_decaf)
        self.include_hl3 = bool(include_hl3)

        n_c = len(WORK21_CHANNELS)
        self._before_coords, _ = self.aligner.coords_for_shot(None, align=self.align)
        self._after_coords: np.ndarray | None = None
        self._prefix_buf: list[np.ndarray] = []
        self._prefix_log_qa: list[float] = []
        self._fixed_log_qa_ref: float | None = None
        self._final_prefix_summary: np.ndarray | None = None

        # Ring buffer holds (work_row, cum_before) for last 512 samples
        self._ring_vals: deque[np.ndarray] = deque(maxlen=512)
        self._ring_cum: deque[np.ndarray] = deque(maxlen=512)
        self._total = np.zeros((3, n_c), dtype=np.float64)
        self._n = 0
        self._last_time: float | None = None
        self._b_gated: np.ndarray | None = None

    @property
    def prefix_summary(self) -> np.ndarray:
        if self._final_prefix_summary is not None:
            return self._final_prefix_summary.copy()
        if not self._prefix_buf:
            return np.full((2, len(WORK21_CHANNELS)), np.nan, dtype=np.float64)
        return prefix_summary_from_work21(np.asarray(self._prefix_buf, dtype=np.float64))

    def _convert_sample(
        self,
        raw23_row: np.ndarray,
        avail_row: np.ndarray,
        masks_row: dict[str, bool],
    ) -> np.ndarray:
        row = np.full(len(WORK21_CHANNELS), np.nan, dtype=np.float64)
        for w_idx, r_idx in enumerate(_WORK21_TO_RAW23):
            if w_idx == W_QA:
                continue
            if bool(avail_row[r_idx]):
                row[w_idx] = float(raw23_row[r_idx])

        qa_ok = (
            bool(masks_row["bt_valid"])
            and bool(avail_row[IDX_QA_PROXY])
            and abs(float(raw23_row[IDX_QA_PROXY])) > 1e-12
        )
        if qa_ok:
            lqa = float(np.log(abs(float(raw23_row[IDX_QA_PROXY]))))
            if self._n < START_SAMPLES:
                self._prefix_log_qa.append(lqa)
                ref = float(np.median(self._prefix_log_qa))
                row[W_QA] = lqa - ref
            else:
                if self._fixed_log_qa_ref is not None:
                    row[W_QA] = lqa - self._fixed_log_qa_ref
        if self._n == START_SAMPLES - 1 and self._prefix_log_qa:
            self._fixed_log_qa_ref = float(np.median(self._prefix_log_qa))
        return row

    def push(
        self,
        time: float,
        raw23_row: np.ndarray,
        avail_row: np.ndarray,
        masks_row: dict[str, bool],
    ) -> tuple[np.ndarray, np.ndarray | None] | None:
        if not np.isfinite(time):
            raise ValueError("non-finite timestamp")
        if self._last_time is not None and time <= self._last_time:
            raise ValueError("stream timestamp did not strictly increase")
        self._last_time = float(time)

        work_row = self._convert_sample(raw23_row, avail_row, masks_row)
        self._ring_vals.append(work_row)
        self._ring_cum.append(self._total.copy())

        good = np.isfinite(work_row)
        clean = np.where(good, work_row, 0.0)
        self._total[0] += good
        self._total[1] += clean
        self._total[2] += clean * clean

        if self._n < START_SAMPLES:
            self._prefix_buf.append(work_row.copy())
        endpoint = self._n
        self._n += 1

        if self._n == START_SAMPLES:
            self._final_prefix_summary = prefix_summary_from_work21(
                np.asarray(self._prefix_buf, dtype=np.float64)
            )
            _, self._after_coords = self.aligner.coords_for_shot(
                self._final_prefix_summary, align=self.align
            )

        if endpoint % self.stride != 0:
            return None

        start_med = self.prefix_summary[0]
        cur_coords = self._after_coords if self._after_coords is not None else self._before_coords

        # Compute exact trailing sample-index moments from ring buffer
        r_len = len(self._ring_vals)

        def mean(width: int, offset: int = 0, squared: bool = False) -> np.ndarray:
            end_rel = r_len - offset
            if end_rel <= 0:
                return np.full((1, len(WORK21_CHANNELS)), np.nan, dtype=np.float64)
            start_rel = max(0, end_rel - width)
            n_w = float(end_rel - start_rel)
            c_end = self._total if end_rel == r_len else self._ring_cum[end_rel]
            c_start = self._ring_cum[start_rel]
            cnt = c_end[0] - c_start[0]
            tot = (c_end[2] - c_start[2]) if squared else (c_end[1] - c_start[1])
            ok = (n_w > 0.0) & (cnt == n_w)
            return np.where(ok, tot / max(n_w, 1.0), np.nan)[None, :]

        m5 = mean(5)
        m8 = mean(8)
        m16 = mean(16)
        m20 = mean(20)
        m32 = mean(32)
        m100 = mean(100)
        m128 = mean(128)
        p8 = mean(8, 8)
        p32 = mean(32, 32)
        p48 = mean(48, 16)
        p96 = mean(96, 32)
        s8 = np.sqrt(np.maximum(0.0, mean(8, squared=True) - m8 * m8))
        s32 = np.sqrt(np.maximum(0.0, mean(32, squared=True) - m32 * m32))
        ps32 = np.sqrt(np.maximum(0.0, mean(32, 32, squared=True) - p32 * p32))
        rms32 = np.sqrt(np.maximum(0.0, mean(32, squared=True)))
        prms32 = np.sqrt(np.maximum(0.0, mean(32, 32, squared=True)))

        old_ip = np.array([np.nan], dtype=np.float64)
        if self._n >= 128:
            c_old = self._ring_cum[r_len - 128]
            if (self._total[0, W_IP] - c_old[0, W_IP]) == 128.0:
                old_ip[0] = self._ring_vals[r_len - 128][W_IP]

        hl3_pred = np.full((1, len(HL3_WORK_IDX)), np.nan, dtype=np.float64)
        min_req = HL3_FIT_WIN + HL3_GAP
        if self._n >= min_req:
            # Indices [r_len - 120 .. r_len - 21] (exact 100 samples ending 20 samples before endpoint)
            ring_list = list(self._ring_vals)
            win = np.asarray(ring_list[r_len - min_req : r_len - HL3_GAP], dtype=np.float64)[
                :, HL3_WORK_IDX
            ]
            ok_col = np.isfinite(win).all(axis=0)
            if ok_col.any():
                hl3_pred[0, ok_col] = HL3_FIR_WEIGHTS @ win[:, ok_col]

        moments = {
            "m5": m5,
            "m8": m8,
            "m16": m16,
            "m20": m20,
            "m32": m32,
            "m100": m100,
            "m128": m128,
            "p8": p8,
            "p32": p32,
            "p48": p48,
            "p96": p96,
            "s8": s8,
            "s32": s32,
            "ps32": ps32,
            "rms32": rms32,
            "prms32": prms32,
            "old_ip": old_ip,
            "hl3_pred": hl3_pred,
        }

        # Causal gated baseline update
        if self.include_dual_baseline:
            ld = work_row[DUAL_WORK_IDX]
            sd = start_med[DUAL_WORK_IDX]
            sc_d = cur_coords[1, DUAL_WORK_IDX]
            rd = (m20[0, DUAL_WORK_IDX] - m100[0, DUAL_WORK_IDX]) / cur_coords[2, DUAL_WORK_IDX]
            if self._b_gated is None:
                self._b_gated = sd.copy()
                init_m = (~np.isfinite(self._b_gated)) & np.isfinite(ld)
                self._b_gated[init_m] = ld[init_m]
            g_dev_row, self._b_gated = _gated_baseline_step(self._b_gated, ld, sd, sc_d, rd)
            gated_dev = g_dev_row[None, :]
        else:
            gated_dev = np.zeros((1, len(DUAL_WORK_IDX)), dtype=np.float64)

        X, seq = _assemble_features_and_seq(
            work_row[None, :],
            start_med[None, :],
            cur_coords[None, :, :],
            moments,
            gated_dev,
            np.array([bool(masks_row["bt_valid"])], dtype=bool),
            np.array([bool(masks_row["ciii_valid"])], dtype=bool),
            np.array([bool(masks_row["mir_active"])], dtype=bool),
            return_seq=self.return_seq,
            include_dual_baseline=self.include_dual_baseline,
            include_decaf=self.include_decaf,
            include_hl3=self.include_hl3,
        )
        return X[0], (None if seq is None else seq[0])


def build_causal_windows(
    seq: np.ndarray,
    window_steps: int = SEQ_WINDOW_STEPS,
) -> np.ndarray:
    """Build strictly causal left-replicated (G, window_steps, C_seq) float32 windows.

    NEVER peeks at future indices; short prefixes replicate step 0 on the left.
    """
    arr = np.asarray(seq, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D seq (G, C), got {arr.shape}")
    g_len, c_dim = arr.shape
    w = int(window_steps)
    if w <= 0:
        raise ValueError("window_steps must be positive")
    if g_len == 0:
        return np.empty((0, w, c_dim), dtype=np.float32)
    pad = np.repeat(arr[:1], w - 1, axis=0)
    padded = np.concatenate([pad, arr], axis=0)
    # sliding_window_view over axis 0 produces shape (G, C, w) -> transpose to (G, w, C)
    view = np.lib.stride_tricks.sliding_window_view(padded, window_shape=w, axis=0)
    return np.ascontiguousarray(np.swapaxes(view, 1, 2), dtype=np.float32)


class FeatureCache:
    """Low-RAM disk-backed float32 signal cache under `code/adaptive_transfer/.cache/`.

    Caches strictly causal sanitized ShotSignals (alignment-independent!) so chronological
    ablations run in seconds while keeping peak host RAM < 1.5 GiB.
    """

    CACHE_VERSION = "v1"

    def __init__(
        self,
        cache_dir: Path | None = None,
        *,
        data_root: Path | None = None,
        enabled: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self.data_root = data_root
        self.enabled = bool(enabled)

    def _entry_path(self, device: str, shot: int, trim_start_sec: float | None) -> Path:
        tag = "full" if trim_start_sec is None else f"trim_{trim_start_sec:g}"
        return self.cache_dir / f"signals_{self.CACHE_VERSION}" / device / tag / f"{int(shot)}.npz"

    def load_signals(
        self,
        device: str,
        shot: int,
        *,
        trim_start_sec: float | None = None,
    ) -> ShotSignals:
        if not self.enabled:
            return read_signals(device, shot, trim_start_sec=trim_start_sec, data_root=self.data_root)

        p = self._entry_path(device, shot, trim_start_sec)
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                meta_json = str(z["meta_json"].item())
                import json

                meta = json.loads(meta_json)
                masks = {
                    "bt_valid": z["m_bt"].astype(bool),
                    "ciii_valid": z["m_ciii"].astype(bool),
                    "mir_active": z["m_mir"].astype(bool),
                    "xuv_ratio_raw_valid": z["m_xr"].astype(bool),
                }
                return ShotSignals(
                    device=device,
                    shot=int(shot),
                    times=z["times"].astype(np.float64),
                    values=z["values"].astype(np.float32),
                    available=z["available"].astype(bool),
                    masks=masks,
                    ip_A=z["values"][:, IDX_IP].astype(np.float32, copy=True),
                    rate=float(z["rate"].item()),
                    start_time=float(z["start_time"].item()),
                    meta=meta,
                )

        sig = read_signals(device, shot, trim_start_sec=trim_start_sec, data_root=self.data_root)
        p.parent.mkdir(parents=True, exist_ok=True)
        import json
        import os
        import uuid

        tmp_p = p.with_suffix(f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}.npz")
        np.savez(
            tmp_p,
            times=sig.times.astype(np.float64),
            values=sig.values.astype(np.float32),
            available=sig.available.astype(bool),
            m_bt=sig.masks["bt_valid"].astype(bool),
            m_ciii=sig.masks["ciii_valid"].astype(bool),
            m_mir=sig.masks["mir_active"].astype(bool),
            m_xr=sig.masks["xuv_ratio_raw_valid"].astype(bool),
            rate=np.array(sig.rate, dtype=np.float64),
            start_time=np.array(sig.start_time, dtype=np.float64),
            meta_json=np.array(json.dumps(sig.meta, allow_nan=True)),
        )
        tmp_p.replace(p)
        return sig

    def extract(
        self,
        device: str,
        shot: int,
        aligner: OnlineAligner | None = None,
        *,
        trim_start_sec: float | None = None,
        align: bool = True,
        stride: int = STRIDE,
        return_seq: bool = True,
        include_dual_baseline: bool = True,
        include_decaf: bool = True,
        include_hl3: bool = True,
    ) -> BatchExtractResult:
        sig = self.load_signals(device, shot, trim_start_sec=trim_start_sec)
        return batch_extract(
            sig,
            aligner=aligner,
            align=align,
            stride=stride,
            return_seq=return_seq,
            include_dual_baseline=include_dual_baseline,
            include_decaf=include_decaf,
            include_hl3=include_hl3,
        )

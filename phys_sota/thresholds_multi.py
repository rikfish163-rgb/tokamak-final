"""Controlled 5-policy causal thresholding suite (T1-T5) with 2-Fold OOF Conformal PID.

Policies (all share one unified causal interface):
  - T1_prior_shot    : Ai et al. (2025/2026 Eq. 2 & Fig. 5) prior-shot anchored threshold +
                       bounded intra-shot first-slice proportional scaling.
  - T2_dual_hyst     : DPRF / FRNN / DisruptionBench dual-threshold hysteresis
                       (tau_high, tau_low = tau_high - delta_hyst) + leaky persistence counter.
  - T3_triple_phys   : Triple-Threshold Physics-Gated State Machine
                       (S0 Safe [fast weights unlocked] -> S1 Watch [freeze fast weights +
                       CUSUM slow-ramp] -> S2 Confirm [sustained persistence, floor=tau_watch]
                       -> S3 Fast-Emergency [0-2 step high-score or DECAF VDE P_z > 0 escape]).
  - T4_oof_pid       : Dynamic 2-Fold OOF Conformal PID (Angelopoulos et al. NeurIPS 2023)
                       with strictly out-of-fold normal-peak recalibration, supporting both
                       Neyman-Pearson global mode and Empirical-Bayes shrunk per-Ip-band mode.
  - T5_triple_oof_pid: Hybrid Triple-Threshold State Machine + 2-Fold OOF Conformal PID,
                       mapping S1 Watch-CUSUM, S2 Confirm, and S3 Fast-Emergency/VDE onto ONE
                       unified scalar composite margin M(t) whose exact peak M_s^max is
                       calibrated jointly inside the 2-Fold OOF Conformal PID loop (ZERO FPR
                       leakage across branches).

Strictly reuses exact Decimal operational predicates from `adaptive_transfer.decision_threshold`.
"""
from __future__ import annotations

import inspect
import math
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from adaptive_transfer.decision_threshold import (
    IP_BANDS,
    SENTINEL,
    classify_alarm,
    eligible_mask,
    ip_band_label,
    is_timely,
    weighted_conformal_quantile,
)

# Canonical 4-state codes shared with fast-slow models (gate == 1 iff state == STATE_S0_SAFE)
STATE_S0_SAFE: int = 0
STATE_S1_WATCH: int = 1
STATE_S2_CONFIRM: int = 2
STATE_S3_EMERGENCY: int = 3

POLICY_NAMES: Tuple[str, ...] = (
    "T1_prior_shot",
    "T2_dual_hyst",
    "T3_triple_phys",
    "T4_oof_pid",
    "T5_triple_oof_pid",
    "T6_smooth_oof_logit_pid",
)


class ThresholdResult(NamedTuple):
    """Unified return tuple of `policy.score_shot(...)`."""

    alarm_time: Optional[float]
    alarm_idx: Optional[int]
    state_trace: np.ndarray  # (G,) int8 in {0=S0_SAFE, 1=S1_WATCH, 2=S2_CONFIRM, 3=S3_EMERGENCY}
    peak_margin: float  # scalar peak margin (alarm fires iff peak_margin >= active_threshold for calibrated policies, or > 0 for excess margins)


@dataclass
class ThresholdConfig:
    """Hyperparameters for the controlled T1-T5 thresholding suite."""

    policy_name: str = "T5_triple_oof_pid"
    deadline_ms: float = 30.0  # Device-agnostic timely deadline (synced from TokamakSpec if provided)
    ewma_tau_ms: float = 2.0  # Causal score smoothing (2 ms preserves fast VDE rise!)
    alpha_target: float = 0.165  # Target normal-shot FPR (<0.20)
    alpha_ceiling: float = 0.190
    alpha_min: float = 0.05
    alpha_max: float = 0.30

    # T1: Ai 2025/2026 Prior-Shot Anchored
    t1_q_floor: float = -2.0
    t1_m_mult: float = 2.0
    t1_n_std: float = 5.5
    t1_k_band: float = 0.50
    t1_first_slice_steps: int = 6
    t1_scale_min: float = 0.65
    t1_scale_max: float = 1.80
    t1_ref_ema: float = 0.35
    t1_persist_steps: int = 2

    # T2: Dual-Threshold Hysteresis + Leaky Persistence
    t2_delta_hyst: float = 0.40
    t2_persist_steps: int = 2

    # T3 & T5: Triple-Threshold Physics-Gated State Machine
    delta_watch_sigma: float = 0.70  # tau_watch = tau_warn - delta_watch_sigma * sigma_oof
    delta_crit_sigma: float = 1.25  # tau_crit  = tau_warn + delta_crit_sigma  * sigma_oof
    cusum_h_steps: float = 14.0  # Normalized CUSUM horizon h_c in 5ms-equivalent steps
    cusum_decay: float = 0.90  # Soft decay factor in S0 Safe
    cusum_drift_k: float = 0.05  # Soft drift subtraction in S0 Safe (in sigma units)
    cusum_min_dwell: int = 4  # Min contiguous/active S1/S2 steps before S1 slow-ramp branch can fire
    cusum_max_excess_sigma: float = 2.50  # Cap M_cusum above tau_warn so 5s drifts never blow up conformal quantiles
    d_warn: int = 2  # Confirmation steps in S2 (floor = tau_watch)
    d_crit: int = 1  # Fast-Emergency confirmation steps in S3 (0-5 ms at stride=5)
    min_coh_emerg: float = 1.00  # Multi-pathway coherence required for S3 fast escape
    vde_power_floor: float = 0.85  # Standardized DECAF VDE power P_z threshold for fast VDE boost
    vde_power_scale: float = 2.00  # Soft saturation scale for DECAF VDE power boost
    vde_boost_gain: float = 0.95  # Max VDE fast-emergency lift in sigma units (when q >= tau_watch)
    vde_direct_crit: float = 3.00  # T3 direct physics VDE runaway trigger threshold
    vde_coh_min: float = 0.0  # Allow pure vertical VDEs to trigger S3_vde (jointly calibrated in M(t)!)
    vde_gamma_floor: float = 1.20  # Optional exponential VDE growth rate floor (opt-in via vde_gamma_gain > 0)
    vde_gamma_gain: float = 0.0  # Opt-in VDE gamma fast-escape lift in sigma units (0.0 = backward-compatible default)

    # T4 & T5: Dynamic 3-Fold OOF Conformal PID
    use_regime_bands: bool = True  # True = EB-shrunk per-Ip-band mode; False = NP global mode
    decay_halflife: float = 72.0  # Normal-shot exponential half-life for conformal window
    source_prior_weight: float = 4.0  # Smooth Shot-1..8 source-prior blending mass
    cold_start_smooth_n: int = 12  # Smooth outlier-protected cold-start conformal window for Shots 1..12
    cold_start_peak_cap_sigma: float = 3.50  # Winsorize single extreme normal outlier during cold-start only
    band_min_n: int = 12
    band_shrink_k: float = 18.0
    pid_kp: float = 0.040
    pid_ki: float = 0.035
    pid_kd: float = 0.025
    pid_gamma: float = 0.96
    pid_i_max: float = 4.0
    pid_band_kp: float = 0.025
    pid_band_ki: float = 0.010
    pid_band_i_max: float = 3.0
    vol_scorecaster_k: float = 0.0  # Off by default (prevents upward conservative bias; opt-in)
    use_logit_nudge: bool = False  # Off by default (matching unbiased smooth Conformal PID)
    logit_nudge_step: float = 0.12
    logit_nudge_max: float = 1.20
    refit_nudge_decay: float = 0.85  # Preserve PID steady-state correction across refits (never 0.25!)

    # Candidate segment cache for unbiased 2-Fold OOF recalibration (<5 MB for 192 shots)
    max_recal_normals: int = 192
    recal_n_segments: int = 6
    recal_seg_len: int = 24
    sigma_floor: float = 0.35

    # T6: Smooth 3-Point Kernel OOF Conformal + Bounded Logit-Space PI + Non-Refit Slew Clamp (r6_sota)
    t6_ewma_tau_ms: float = 0.0  # Zero smoothing lag preserving 5ms fast-VDE onset
    t6_delta_hyst: float = 0.35  # Leaky hysteresis floor (tau_warn - 0.35)
    t6_watch_sigma: float = 0.55  # S1_WATCH freeze band below tau_warn for intra-shot safety
    t6_d_warn: int = 2  # Sustained confirmation steps in S2
    t6_margin_fast: float = 2.00  # Single-step S3_fast_escape margin above tau_warn
    t6_min_coh_emerg: float = 0.0  # Unblocked single-pathway fast escape (no harsh coh>=1.0 lock)
    t6_s3_peak_cap_sigma: float = 0.65  # Cap S3 margin above tau_warn so conformal buffer has ZERO right tail
    t6_quantile_smooth_delta: float = 0.015  # 3-point kernel quantile 0.25*Q(a-d)+0.50*Q(a)+0.25*Q(a+d)
    t6_decay_halflife: float = 64.0  # Normal-shot exponential half-life
    t6_alpha_min: float = 0.10  # Narrow integral-only quantile floor (prevents sparse tail jumps!)
    t6_alpha_max: float = 0.22  # Narrow integral-only quantile ceiling
    t6_alpha_ki: float = 0.008  # Gentle integral quantile shift
    t6_logit_kp: float = 0.04  # Smooth proportional logit PI gain (kd=0.0!)
    t6_logit_ki: float = 0.07  # Smooth integral logit PI gain
    t6_logit_max: float = 1.20  # Hard bound on additive logit PI correction
    t6_pid_gamma: float = 0.95  # Integral leak factor
    t6_pid_i_max: float = 3.50  # Anti-windup saturation scale
    t6_ceil_mult: float = 1.25  # Gentle P-gain boost when 40-shot FPR > alpha_ceiling
    t6_max_step_dthr: float = 0.25  # Non-refit per-shot slew clamp (unrestricted after recalibrate!)
    t6_use_vde_escape: bool = True  # Clean bounded S3_vde fast-escape lift

    def serialize(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Causal smoothing & candidate segment extraction helpers
# ---------------------------------------------------------------------------


def causal_ewma_1d(times: np.ndarray, scores: np.ndarray, ewma_tau_ms: float) -> np.ndarray:
    """Strictly causal continuous-time EWMA on strictly increasing timestamps."""
    t = np.asarray(times, dtype=np.float64)
    z = np.asarray(scores, dtype=np.float64)
    if t.ndim != 1 or z.ndim != 1 or len(t) != len(z):
        raise ValueError("times and scores must be 1D arrays of equal length")
    n = len(z)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    z_clean = np.where(np.isfinite(z), z, SENTINEL)
    if ewma_tau_ms <= 0.0 or n == 1:
        return z_clean.copy()
    out = np.empty(n, dtype=np.float64)
    out[0] = z_clean[0]
    inv_tau = 1000.0 / float(ewma_tau_ms)
    for i in range(1, n):
        dt = max(0.0, float(t[i] - t[i - 1]))
        alpha = 1.0 - math.exp(-dt * inv_tau) if dt > 0.0 else 1.0
        out[i] = alpha * z_clean[i] + (1.0 - alpha) * out[i - 1]
    return out


def _sanitize_aux_1d(arr: Optional[np.ndarray], length: int) -> np.ndarray:
    if arr is None:
        return np.zeros(length, dtype=np.float64)
    a = np.asarray(arr, dtype=np.float64)
    if len(a) != length:
        raise ValueError(f"Aux signal length mismatch: {len(a)} != {length}")
    return np.where(np.isfinite(a), a, 0.0)


def _softplus(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(x_arr))) + np.maximum(x_arr, 0.0)


def _compute_dt_norm(times: np.ndarray, ref_step_ms: float = 5.0) -> np.ndarray:
    """Causal per-step duration normalized to ref_step_ms (clamped to [0.2, 4.0])."""
    n = len(times)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    dt_norm = np.ones(n, dtype=np.float64)
    if n > 1:
        dt_ms = np.diff(times) * 1000.0
        dt_norm[1:] = np.clip(dt_ms / max(ref_step_ms, 1e-3), 0.2, 4.0)
        dt_norm[0] = dt_norm[1]
    return dt_norm


def _running_min_window(x: np.ndarray, width: int) -> np.ndarray:
    """Strictly causal rolling minimum over trailing `width` steps."""
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    w = max(1, int(width))
    if w == 1:
        return x.copy()
    out = np.full(n, SENTINEL, dtype=np.float64)
    for i in range(w - 1, n):
        out[i] = float(np.min(x[i - w + 1 : i + 1]))
    return out


def _robust_spread(values: np.ndarray, floor: float = 0.35) -> float:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 4:
        return max(float(floor), float(np.std(v)) if len(v) >= 2 else float(floor))
    q75, q25 = np.percentile(v, [75.0, 25.0])
    iqr_sigma = float((q75 - q25) / 1.3489795)
    mad_sigma = float(1.4826 * np.median(np.abs(v - np.median(v))))
    return float(max(floor, iqr_sigma, mad_sigma))


def _hysteresis_first_alarm(
    z: np.ndarray,
    tau_high: float,
    delta_hyst: float,
    persist_steps: int,
) -> Tuple[Optional[int], np.ndarray]:
    """Causal dual-threshold leaky persistence counter."""
    n = len(z)
    states = np.zeros(n, dtype=np.int8)
    if n == 0:
        return None, states
    tau_low = float(tau_high) - max(0.0, float(delta_hyst))
    p_req = max(1, int(persist_steps))
    cnt = 0
    alarm_idx: Optional[int] = None
    for i in range(n):
        v = float(z[i])
        if v >= tau_high:
            cnt += 1
            states[i] = STATE_S2_CONFIRM
        elif v >= tau_low:
            states[i] = STATE_S1_WATCH
        else:
            cnt = max(0, cnt - 1)
            states[i] = STATE_S0_SAFE
        if alarm_idx is None and cnt >= p_req:
            alarm_idx = i
    return alarm_idx, states


def _hysteresis_critical_threshold(
    z: np.ndarray,
    delta_hyst: float,
    persist_steps: int,
    *,
    iters: int = 36,
) -> float:
    """Exact largest tau_high at which leaky hysteresis fires (monotone binary search)."""
    n = len(z)
    p_req = max(1, int(persist_steps))
    if n < p_req:
        return SENTINEL
    finite = z[np.isfinite(z)]
    if len(finite) < p_req:
        return SENTINEL
    if delta_hyst <= 0.0:
        # Exact M-consecutive minimum envelope
        return float(np.max(_running_min_window(z, p_req)))
    lo = float(np.min(finite)) - 1.0
    hi = float(np.max(finite)) + 1e-6
    if _hysteresis_first_alarm(z, lo, delta_hyst, p_req)[0] is None:
        return SENTINEL
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _hysteresis_first_alarm(z, mid, delta_hyst, p_req)[0] is not None:
            lo = mid
        else:
            hi = mid
    return float(lo)


@dataclass
class NormalRecalRecord:
    """Compact candidate-segment bundle for one revealed non-disruptive shot (~16 KB)."""

    rank: int
    shot_id: Optional[int]
    ip_band: str
    peak: float
    model_version: int
    X_concat: Optional[np.ndarray] = None  # (M, D) float32
    vde_concat: Optional[np.ndarray] = None  # (M,) float32
    coh_concat: Optional[np.ndarray] = None  # (M,) float32
    seg_times: Optional[List[np.ndarray]] = None
    seg_slices: Optional[List[Tuple[int, int]]] = None


def extract_candidate_segments(
    times: np.ndarray,
    scores: np.ndarray,
    X: np.ndarray,
    *,
    vde_power: Optional[np.ndarray] = None,
    coherence: Optional[np.ndarray] = None,
    n_segments: int = 6,
    seg_len: int = 24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray], List[Tuple[int, int]]]:
    """Select top non-overlapping contiguous high-risk + high-VDE segments from a normal shot."""
    t = np.asarray(times, dtype=np.float64)
    sc = np.asarray(scores, dtype=np.float64)
    Xf = np.asarray(X, dtype=np.float32)
    n = len(t)
    vde = _sanitize_aux_1d(vde_power, n).astype(np.float32)
    coh = _sanitize_aux_1d(coherence, n).astype(np.float32)

    if n == 0:
        return (
            np.empty((0, Xf.shape[1] if Xf.ndim == 2 else 0), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            [],
            [],
        )
    if n <= seg_len:
        return Xf.copy(), vde.copy(), coh.copy(), [t.copy()], [(0, n)]

    half = seg_len // 2
    # Primary priority: top risk peaks + VDE peaks + uniform coverage
    sc_fin = np.where(np.isfinite(sc), sc, SENTINEL)
    vde_z = (vde - float(np.median(vde))) / max(float(np.std(vde)), 1.0)
    priority = sc_fin + 0.35 * np.maximum(vde_z, 0.0)
    order = np.argsort(priority)[::-1]

    windows: List[Tuple[int, int]] = []
    # Reserve last slot for highest raw VDE peak if distinct, rest by priority
    max_pri_segs = max(1, int(n_segments) - 1)
    for idx in order:
        if len(windows) >= max_pri_segs:
            break
        lo = max(0, int(idx) - half)
        hi = min(n, lo + seg_len)
        lo = max(0, hi - seg_len)
        if any(not (hi <= w_lo or lo >= w_hi) for w_lo, w_hi in windows):
            continue
        windows.append((lo, hi))

    # Add top raw VDE segment (or second-pass high-coherence segment)
    if len(windows) < int(n_segments):
        for idx in np.argsort(vde)[::-1]:
            lo = max(0, int(idx) - half)
            hi = min(n, lo + seg_len)
            lo = max(0, hi - seg_len)
            if any(not (hi <= w_lo or lo >= w_hi) for w_lo, w_hi in windows):
                continue
            windows.append((lo, hi))
            break

    windows.sort(key=lambda w: w[0])
    x_parts: List[np.ndarray] = []
    v_parts: List[np.ndarray] = []
    c_parts: List[np.ndarray] = []
    seg_times: List[np.ndarray] = []
    seg_slices: List[Tuple[int, int]] = []
    offset = 0
    for lo, hi in windows:
        length = hi - lo
        x_parts.append(Xf[lo:hi])
        v_parts.append(vde[lo:hi])
        c_parts.append(coh[lo:hi])
        seg_times.append(t[lo:hi].copy())
        seg_slices.append((offset, offset + length))
        offset += length

    return (
        np.concatenate(x_parts, axis=0),
        np.concatenate(v_parts, axis=0),
        np.concatenate(c_parts, axis=0),
        seg_times,
        seg_slices,
    )


def _call_oof_scorer(
    oof_scorer: Callable[..., np.ndarray],
    X_all: np.ndarray,
    shot_ids_cat: Optional[np.ndarray],
    global_seg_slices: List[Tuple[int, int]],
) -> np.ndarray:
    """Invoke a model's 2-Fold OOF scorer with flexible signature introspection."""
    sig = inspect.signature(oof_scorer)
    params = sig.parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: Dict[str, Any] = {}
    if ("shot_ids" in params) or has_varkw:
        kwargs["shot_ids"] = shot_ids_cat
    if ("seg_slices" in params) or has_varkw:
        kwargs["seg_slices"] = global_seg_slices
    if kwargs:
        out = oof_scorer(X_all, **kwargs)
    else:
        n_pos = sum(
            1
            for p in params.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        if n_pos >= 2 and shot_ids_cat is not None:
            out = oof_scorer(X_all, shot_ids_cat)
        else:
            out = oof_scorer(X_all)
    arr = np.asarray(out, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != len(X_all):
        raise ValueError(f"oof_scorer returned shape {arr.shape}, expected ({len(X_all)},)")
    return arr


# ---------------------------------------------------------------------------
# Unified Base Policy Interface
# ---------------------------------------------------------------------------


class BaseThresholdPolicy:
    """Common interface for T1-T5 causal thresholding policies."""

    policy_name: str = "base"

    def __init__(
        self,
        source_peaks: Optional[Sequence[float]] = None,
        *,
        config: Optional[ThresholdConfig] = None,
    ) -> None:
        self.cfg = config or ThresholdConfig(policy_name=self.policy_name)
        self.source_peaks: np.ndarray = self._sanitize_source_peaks(source_peaks)
        self.current_version: int = 0
        self._last_rank: int = -1
        self._auto_rank: int = 0
        self.last_margin_series: np.ndarray = np.empty(0, dtype=np.float64)
        self.last_diagnostics: Dict[str, Any] = {}

    @staticmethod
    def _sanitize_source_peaks(source_peaks: Optional[Sequence[float]]) -> np.ndarray:
        if source_peaks is None:
            return np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        src = np.asarray(source_peaks, dtype=np.float64)
        src = src[np.isfinite(src)]
        if len(src) == 0:
            src = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        return np.sort(src)

    def fit_source_peaks(
        self,
        source_peaks: Sequence[float],
        *,
        source_normal_mean: Optional[float] = None,
        source_normal_std: Optional[float] = None,
    ) -> None:
        """Update source-device normal peaks prior (strictly before target stream starts)."""
        self.source_peaks = self._sanitize_source_peaks(source_peaks)

    def lock(self, rank: int, ip_band: str = "unknown") -> Dict[str, float]:
        """Lock strictly causal thresholds for shot `rank` using only revealed shots < `rank`."""
        if int(rank) <= self._last_rank:
            raise ValueError(f"Causality violation: lock rank {rank} <= last revealed rank {self._last_rank}")
        thr = self.get_thresholds(ip_band=ip_band)
        thr_out = dict(thr)
        thr_out.setdefault("line", float(thr_out.get("tau_warn", 0.0)))
        thr_out["rank"] = float(rank)
        thr_out["model_version"] = float(self.current_version)
        return thr_out

    def _resolve_rank(self, rank: Optional[int]) -> int:
        if rank is None:
            r = self._auto_rank
            self._auto_rank += 1
            return r
        r = int(rank)
        self._auto_rank = max(self._auto_rank, r + 1)
        return r

    def get_thresholds(self, ip_band: str = "unknown") -> Dict[str, float]:
        """Return pre-shot locked thresholds (tau_watch, tau_warn, tau_crit, sigma_oof)."""
        raise NotImplementedError

    def get_watch_threshold(self, ip_band: str = "unknown") -> float:
        """Return pre-shot locked S1 Watch threshold below which fast intra-shot weights unlock."""
        return float(self.get_thresholds(ip_band=ip_band)["tau_watch"])

    def score_shot(
        self,
        scores: np.ndarray,
        times: np.ndarray,
        *,
        vde_power: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        ip_band: str = "unknown",
        start_time: Optional[float] = None,
    ) -> ThresholdResult:
        """Strictly causal per-shot scoring returning (alarm_time, alarm_idx, state_trace, peak_margin)."""
        raise NotImplementedError

    def reveal_and_update(
        self,
        *,
        is_disrupt: bool,
        peak_margin: float,
        triggered: bool,
        ip_band: str = "unknown",
        rank: Optional[int] = None,
        shot_id: Optional[int] = None,
        times: Optional[np.ndarray] = None,
        scores: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
        vde_power: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        alarm_idx: Optional[int] = None,
        model_version: Optional[int] = None,
    ) -> None:
        """Post-seal causal update using ONLY revealed shot outcome."""
        raise NotImplementedError

    def recalibrate(
        self,
        oof_scorer: Callable[..., np.ndarray],
        version: int,
    ) -> int:
        """Re-score buffered normal shots strictly out-of-fold after a slow model refit."""
        self.current_version = int(version)
        return 0


# ---------------------------------------------------------------------------
# T1: Prior-Shot Anchored Adaptive Threshold (Ai et al. 2025/2026 Eq. 2)
# ---------------------------------------------------------------------------


class T1PriorShotPolicy(BaseThresholdPolicy):
    """Ai 2025/2026 Eq. 2 prior-shot anchored threshold + bounded first-slice scaling."""

    policy_name = "T1_prior_shot"

    def __init__(
        self,
        source_peaks: Optional[Sequence[float]] = None,
        *,
        source_normal_mean: Optional[float] = None,
        source_normal_std: Optional[float] = None,
        config: Optional[ThresholdConfig] = None,
    ) -> None:
        super().__init__(source_peaks, config=config)
        self._hot_offset: float = 0.0
        self._n_normal_seen: int = 0
        self._u_ref_mean: float = 0.5
        self._u_ref_std: float = 0.2
        self._last_u_fs: float = 0.5
        self._last_tau_r: float = 1.0
        self.fit_source_peaks(
            self.source_peaks,
            source_normal_mean=source_normal_mean,
            source_normal_std=source_normal_std,
        )

    def fit_source_peaks(
        self,
        source_peaks: Sequence[float],
        *,
        source_normal_mean: Optional[float] = None,
        source_normal_std: Optional[float] = None,
    ) -> None:
        super().fit_source_peaks(source_peaks)
        u_src = _softplus(self.source_peaks - self.cfg.t1_q_floor)
        if source_normal_mean is None or not math.isfinite(source_normal_mean):
            self._u_ref_mean = float(max(0.10, np.percentile(u_src, 35.0) * 0.55))
        else:
            self._u_ref_mean = float(max(0.10, source_normal_mean))
        if source_normal_std is None or not math.isfinite(source_normal_std):
            self._u_ref_std = float(max(0.05, _robust_spread(u_src, floor=0.12) * 0.45))
        else:
            self._u_ref_std = float(max(0.05, source_normal_std))
        self._last_u_fs = self._u_ref_mean
        self._last_tau_r = self._base_tau_r()

    def _base_tau_r(self) -> float:
        cfg = self.cfg
        tau_r = max(cfg.t1_m_mult * self._u_ref_mean, self._u_ref_mean + cfg.t1_n_std * self._u_ref_std)
        return float(max(0.25, tau_r + self._hot_offset))

    def _u_to_logit(self, u_val: float) -> float:
        # Inverse softplus: log(exp(u) - 1) + q_floor
        u_c = max(float(u_val), 1e-4)
        inv = u_c + math.log(-math.expm1(-u_c)) if u_c < 30.0 else u_c
        return float(inv + self.cfg.t1_q_floor)

    def get_thresholds(self, ip_band: str = "unknown") -> Dict[str, float]:
        tau_u = self._base_tau_r()
        tau_q = self._u_to_logit(tau_u)
        sigma = max(self.cfg.sigma_floor, self._u_ref_std * 2.0)
        return {
            "tau_watch": float(tau_q - self.cfg.delta_watch_sigma * sigma),
            "tau_warn": float(tau_q),
            "tau_crit": float(tau_q + self.cfg.delta_crit_sigma * sigma),
            "tau_u_base": float(tau_u),
            "sigma_oof": float(sigma),
        }

    def score_shot(
        self,
        scores: np.ndarray,
        times: np.ndarray,
        *,
        vde_power: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        ip_band: str = "unknown",
        start_time: Optional[float] = None,
    ) -> ThresholdResult:
        t = np.asarray(times, dtype=np.float64)
        n = len(t)
        if n == 0:
            return ThresholdResult(None, None, np.empty(0, dtype=np.int8), SENTINEL)
        q_s = causal_ewma_1d(t, scores, self.cfg.ewma_tau_ms)
        u = _softplus(q_s - self.cfg.t1_q_floor)

        cfg = self.cfg
        tau_r = self._base_tau_r()
        fs_len = max(1, min(int(cfg.t1_first_slice_steps), n))
        u_fs = float(np.median(u[:fs_len]))

        # Ai 2025/2026 Eq. 2 piecewise intra-shot first-slice scaling (strictly bounded)
        lo_band = (1.0 - cfg.t1_k_band) * self._u_ref_mean
        hi_band = (1.0 + cfg.t1_k_band) * self._u_ref_mean
        if lo_band < u_fs < hi_band:
            tau_eff = tau_r
            scale = 1.0
        elif u_fs < tau_r:
            scale = float(np.clip(u_fs / max(self._u_ref_mean, 0.05), cfg.t1_scale_min, cfg.t1_scale_max))
            tau_eff = scale * tau_r
        else:
            # Hot-start: never suppress threshold above tau_r; immediate alert enabled
            scale = 1.0
            tau_eff = tau_r

        # Strictly causal step-by-step evaluation: before fs_len completes, use running median u[:i+1]
        p_req = max(1, int(cfg.t1_persist_steps))
        states = np.zeros(n, dtype=np.int8)
        cnt = 0
        alarm_idx: Optional[int] = None
        margins = np.full(n, SENTINEL, dtype=np.float64)
        for i in range(n):
            if i < fs_len:
                # Before first slice is complete, use base tau_r (strictly causal: no peek into u[:fs_len])
                cur_tau = tau_r
            else:
                cur_tau = tau_eff
            margins[i] = float(u[i] - cur_tau)
            if u[i] >= cur_tau:
                cnt += 1
                states[i] = STATE_S3_EMERGENCY if u[i] >= 1.35 * cur_tau else STATE_S2_CONFIRM
            elif u[i] >= 0.75 * cur_tau:
                cnt = max(0, cnt)
                states[i] = STATE_S1_WATCH
            else:
                cnt = max(0, cnt - 1)
                states[i] = STATE_S0_SAFE
            if alarm_idx is None and cnt >= p_req:
                alarm_idx = i

        margin_series = _running_min_window(margins, p_req) if n >= p_req else margins.copy()
        peak_margin = float(np.max(margin_series))
        alarm_time = None if alarm_idx is None else float(t[alarm_idx])
        self._last_u_fs = u_fs
        self._last_tau_r = tau_r
        self.last_margin_series = margin_series
        self.last_diagnostics = {
            "policy": self.policy_name,
            "tau_r": float(tau_r),
            "tau_eff": float(tau_eff),
            "u_fs": float(u_fs),
            "scale": float(scale),
            "trigger_branch": "T1_prior" if alarm_idx is not None else "none",
            "margin_series": margin_series,
        }
        return ThresholdResult(alarm_time, alarm_idx, states, peak_margin)

    def reveal_and_update(
        self,
        *,
        is_disrupt: bool,
        peak_margin: float,
        triggered: bool,
        ip_band: str = "unknown",
        rank: Optional[int] = None,
        shot_id: Optional[int] = None,
        times: Optional[np.ndarray] = None,
        scores: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
        vde_power: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        alarm_idx: Optional[int] = None,
        model_version: Optional[int] = None,
    ) -> None:
        r = self._resolve_rank(rank)
        if r <= self._last_rank:
            raise ValueError(f"Non-increasing revelation rank: {r} <= {self._last_rank}")
        self._last_rank = r
        if is_disrupt or scores is None or times is None or len(scores) == 0:
            return

        # Ai 2026 mitigation-aware censoring: retain pre-alarm confirmed safe slice on FPs
        q_s = causal_ewma_1d(times, scores, self.cfg.ewma_tau_ms)
        u = _softplus(q_s - self.cfg.t1_q_floor)
        if triggered and alarm_idx is not None and alarm_idx >= 4:
            u_safe = u[:alarm_idx]
        else:
            u_safe = u
        if len(u_safe) < 2:
            u_safe = u

        # Trim extreme top 5% glitches for baseline reference
        cap = float(np.percentile(u_safe, 95.0))
        u_trim = u_safe[u_safe <= cap] if np.any(u_safe <= cap) else u_safe
        shot_mean = float(max(0.08, np.mean(u_trim)))
        shot_std = float(max(0.04, np.std(u_trim)))

        eta = float(np.clip(self.cfg.t1_ref_ema, 0.05, 1.0))
        if self._n_normal_seen == 0:
            self._u_ref_mean = 0.5 * self._u_ref_mean + 0.5 * shot_mean
            self._u_ref_std = 0.5 * self._u_ref_std + 0.5 * shot_std
        else:
            self._u_ref_mean = (1.0 - eta) * self._u_ref_mean + eta * shot_mean
            self._u_ref_std = (1.0 - eta) * self._u_ref_std + eta * shot_std

        # Ai 2026 Eq. 2 hot-start safe compensation
        if triggered and self._last_u_fs >= self._last_tau_r:
            bump = min(0.5 * self._last_tau_r, max(0.0, self._last_u_fs - self._u_ref_mean))
            self._hot_offset = min(1.5 * self._u_ref_mean, 0.7 * self._hot_offset + 0.3 * bump)
        else:
            self._hot_offset *= 0.85
        self._n_normal_seen += 1


# ---------------------------------------------------------------------------
# T2: Dual-Threshold Hysteresis + Leaky Persistence (DPRF / FRNN Baseline)
# ---------------------------------------------------------------------------


class T2DualHystPolicy(BaseThresholdPolicy):
    """Static source-anchored dual-threshold hysteresis + leaky persistence counter."""

    policy_name = "T2_dual_hyst"

    def __init__(
        self,
        source_peaks: Optional[Sequence[float]] = None,
        *,
        config: Optional[ThresholdConfig] = None,
    ) -> None:
        super().__init__(source_peaks, config=config)
        self.tau_high: float = 0.0
        self.sigma_ref: float = self.cfg.sigma_floor
        self.fit_source_peaks(self.source_peaks)

    def fit_source_peaks(
        self,
        source_peaks: Sequence[float],
        *,
        source_normal_mean: Optional[float] = None,
        source_normal_std: Optional[float] = None,
    ) -> None:
        super().fit_source_peaks(source_peaks)
        w = np.ones(len(self.source_peaks), dtype=np.float64)
        q_init, _ = weighted_conformal_quantile(self.source_peaks, w, self.cfg.alpha_target)
        self.tau_high = float(q_init)
        self.sigma_ref = _robust_spread(self.source_peaks, floor=self.cfg.sigma_floor)

    def get_thresholds(self, ip_band: str = "unknown") -> Dict[str, float]:
        tau_low = self.tau_high - max(0.0, float(self.cfg.t2_delta_hyst))
        return {
            "tau_watch": float(tau_low),
            "tau_warn": float(self.tau_high),
            "tau_crit": float(self.tau_high + self.cfg.delta_crit_sigma * self.sigma_ref),
            "tau_low": float(tau_low),
            "sigma_oof": float(self.sigma_ref),
        }

    def score_shot(
        self,
        scores: np.ndarray,
        times: np.ndarray,
        *,
        vde_power: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        ip_band: str = "unknown",
        start_time: Optional[float] = None,
    ) -> ThresholdResult:
        t = np.asarray(times, dtype=np.float64)
        n = len(t)
        if n == 0:
            return ThresholdResult(None, None, np.empty(0, dtype=np.int8), SENTINEL)
        q_s = causal_ewma_1d(t, scores, self.cfg.ewma_tau_ms)
        alarm_idx, states = _hysteresis_first_alarm(
            q_s,
            tau_high=self.tau_high,
            delta_hyst=self.cfg.t2_delta_hyst,
            persist_steps=self.cfg.t2_persist_steps,
        )
        crit_tau = _hysteresis_critical_threshold(
            q_s,
            delta_hyst=self.cfg.t2_delta_hyst,
            persist_steps=self.cfg.t2_persist_steps,
        )
        alarm_time = None if alarm_idx is None else float(t[alarm_idx])
        margin_series = _running_min_window(q_s, max(1, int(self.cfg.t2_persist_steps))) - self.tau_high
        self.last_margin_series = margin_series
        self.last_diagnostics = {
            "policy": self.policy_name,
            "tau_high": float(self.tau_high),
            "tau_low": float(self.tau_high - self.cfg.t2_delta_hyst),
            "crit_tau": float(crit_tau),
            "trigger_branch": "T2_hyst" if alarm_idx is not None else "none",
            "margin_series": margin_series,
        }
        return ThresholdResult(alarm_time, alarm_idx, states, float(crit_tau - self.tau_high))

    def reveal_and_update(
        self,
        *,
        is_disrupt: bool,
        peak_margin: float,
        triggered: bool,
        ip_band: str = "unknown",
        rank: Optional[int] = None,
        shot_id: Optional[int] = None,
        times: Optional[np.ndarray] = None,
        scores: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
        vde_power: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        alarm_idx: Optional[int] = None,
        model_version: Optional[int] = None,
    ) -> None:
        r = self._resolve_rank(rank)
        if r <= self._last_rank:
            raise ValueError(f"Non-increasing revelation rank: {r} <= {self._last_rank}")
        self._last_rank = r
        # T2 is intentionally static dual-threshold hysteresis for controlled ablation vs T4/T5.


# ---------------------------------------------------------------------------
# Shared Triple-Threshold State Machine Evaluator (used by T3 & T5)
# ---------------------------------------------------------------------------


def evaluate_triple_state_machine(
    times: np.ndarray,
    q_smooth: np.ndarray,
    vde_power: np.ndarray,
    coherence: np.ndarray,
    *,
    tau_warn: float,
    sigma_ref: float,
    cfg: ThresholdConfig,
    enable_direct_vde_trip: bool = False,
) -> Tuple[Optional[int], np.ndarray, np.ndarray, str]:
    """Strictly causal 4-state triple-threshold physics-gated machine.

    Returns:
      alarm_idx        : first step index where unified composite margin M(t) >= tau_warn
      state_trace      : (G,) int8 in {S0_SAFE, S1_WATCH, S2_CONFIRM, S3_EMERGENCY}
      composite_margin : (G,) float64 M(t) aligned to tau_warn (alarm iff M(t) >= tau_warn)
      trigger_branch   : "S1_cusum" | "S2_confirm" | "S3_emerg" | "S3_vde" | "none"
    """
    n = len(q_smooth)
    states = np.zeros(n, dtype=np.int8)
    margin = np.full(n, SENTINEL, dtype=np.float64)
    if n == 0:
        return None, states, margin, "none"

    sig = max(float(sigma_ref), float(cfg.sigma_floor))
    tau_watch = float(tau_warn) - float(cfg.delta_watch_sigma) * sig
    tau_crit = float(tau_warn) + float(cfg.delta_crit_sigma) * sig
    h_c = max(1.0, float(cfg.cusum_h_steps))
    dt_norm = _compute_dt_norm(times, ref_step_ms=5.0)

    # Precompute causal rolling envelopes for S2 (d_warn steps) and S3 (d_crit steps)
    d_warn = max(1, int(cfg.d_warn))
    d_crit = max(1, int(cfg.d_crit))
    q_confirm_env = _running_min_window(q_smooth, d_warn)
    q_emerg_env = _running_min_window(q_smooth, d_crit)

    cusum = 0.0
    cusum_dwell = 0
    confirm_cnt = 0
    alarm_idx: Optional[int] = None
    trigger_branch = "none"

    for i in range(n):
        qi = float(q_smooth[i])
        vdei = float(vde_power[i])
        cohi = float(coherence[i])
        dti = float(dt_norm[i])

        # --- S1 Watch-CUSUM state update ---
        if qi >= tau_watch:
            cusum = max(0.0, cusum + (qi - tau_watch) * dti)
            cusum_dwell += 1
        else:
            cusum = max(0.0, float(cfg.cusum_decay) * cusum - float(cfg.cusum_drift_k) * sig)
            if cusum <= 1e-9:
                cusum_dwell = 0

        if cusum_dwell >= int(cfg.cusum_min_dwell) and qi >= tau_watch:
            m_cusum_raw = tau_watch + cusum / h_c
            cap_sig = float(getattr(cfg, "cusum_max_excess_sigma", 2.50))
            m_cusum = min(m_cusum_raw, tau_warn + cap_sig * sig) if cap_sig > 0.0 else m_cusum_raw
        else:
            m_cusum = SENTINEL

        # --- S2 Confirm branch (hysteresis floor = tau_watch) ---
        if qi >= tau_warn:
            confirm_cnt += 1
        elif qi < tau_watch:
            confirm_cnt = max(0, confirm_cnt - 1)
        # Note: m_confirm uses exact monotone d_warn-step envelope PLUS hysteresis hold when confirm_cnt >= d_warn
        m_confirm = float(q_confirm_env[i])
        if confirm_cnt >= d_warn and m_confirm < tau_warn and qi >= tau_warn:
            m_confirm = qi

        # --- S3 Fast-Emergency + DECAF VDE Runaway branch ---
        qe = float(q_emerg_env[i])
        # Coherence gate suppresses single-channel ADC spikes unless score is overwhelmingly high
        coh_ok = (cohi >= float(cfg.min_coh_emerg)) or (qe >= tau_crit + 0.50 * sig)
        vde_excess = max(0.0, vdei - float(cfg.vde_power_floor))
        vde_active = (vde_excess > 0.0) and (qi >= tau_watch) and (cohi >= float(cfg.vde_coh_min) or qi >= tau_warn)
        vde_lift = (
            float(cfg.vde_boost_gain) * sig * math.tanh(vde_excess / max(float(cfg.vde_power_scale), 0.1))
            if vde_active
            else 0.0
        )
        if coh_ok or vde_active:
            m_emerg = qe + vde_lift - float(cfg.delta_crit_sigma) * sig
        else:
            m_emerg = SENTINEL

        # Optional direct physics VDE trip (T3 standalone physics escape)
        direct_vde_hit = (
            enable_direct_vde_trip
            and vdei >= float(cfg.vde_direct_crit)
            and (cohi >= float(cfg.vde_coh_min) or qi >= tau_watch)
        )
        if direct_vde_hit and m_emerg < tau_warn:
            m_emerg = tau_warn + 0.05 * sig

        # Unified composite margin M(t)
        m_tot = max(m_confirm, m_cusum, m_emerg)
        margin[i] = m_tot

        # Classify discrete state S0..S3 (fast intra-shot weights unlock ONLY in S0!)
        if (qi >= tau_crit and coh_ok) or direct_vde_hit or (m_emerg >= tau_warn):
            states[i] = STATE_S3_EMERGENCY
        elif qi >= tau_warn:
            states[i] = STATE_S2_CONFIRM
        elif qi >= tau_watch:
            states[i] = STATE_S1_WATCH
        else:
            states[i] = STATE_S0_SAFE

        if alarm_idx is None and m_tot >= tau_warn:
            alarm_idx = i
            if m_emerg >= m_confirm and m_emerg >= m_cusum:
                trigger_branch = "S3_vde" if (vde_lift > 0.0 or direct_vde_hit) else "S3_emerg"
            elif m_confirm >= m_cusum:
                trigger_branch = "S2_confirm"
            else:
                trigger_branch = "S1_cusum"

    return alarm_idx, states, margin, trigger_branch


# ---------------------------------------------------------------------------
# T3: Triple-Threshold Physics-Gated State Machine (Static Source-Anchored)
# ---------------------------------------------------------------------------


class T3TriplePhysPolicy(BaseThresholdPolicy):
    """Triple-Threshold Physics-Gated State Machine (S0/S1-CUSUM/S2-Confirm/S3-Emergency)."""

    policy_name = "T3_triple_phys"

    def __init__(
        self,
        source_peaks: Optional[Sequence[float]] = None,
        *,
        config: Optional[ThresholdConfig] = None,
    ) -> None:
        super().__init__(source_peaks, config=config)
        self.tau_warn: float = 0.0
        self.sigma_ref: float = self.cfg.sigma_floor
        self.fit_source_peaks(self.source_peaks)

    def fit_source_peaks(
        self,
        source_peaks: Sequence[float],
        *,
        source_normal_mean: Optional[float] = None,
        source_normal_std: Optional[float] = None,
    ) -> None:
        super().fit_source_peaks(source_peaks)
        w = np.ones(len(self.source_peaks), dtype=np.float64)
        q_init, _ = weighted_conformal_quantile(self.source_peaks, w, self.cfg.alpha_target)
        self.tau_warn = float(q_init)
        self.sigma_ref = _robust_spread(self.source_peaks, floor=self.cfg.sigma_floor)

    def get_thresholds(self, ip_band: str = "unknown") -> Dict[str, float]:
        sig = max(self.sigma_ref, self.cfg.sigma_floor)
        return {
            "tau_watch": float(self.tau_warn - self.cfg.delta_watch_sigma * sig),
            "tau_warn": float(self.tau_warn),
            "tau_crit": float(self.tau_warn + self.cfg.delta_crit_sigma * sig),
            "sigma_oof": float(sig),
        }

    def score_shot(
        self,
        scores: np.ndarray,
        times: np.ndarray,
        *,
        vde_power: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        ip_band: str = "unknown",
        start_time: Optional[float] = None,
    ) -> ThresholdResult:
        t = np.asarray(times, dtype=np.float64)
        n = len(t)
        if n == 0:
            return ThresholdResult(None, None, np.empty(0, dtype=np.int8), SENTINEL)
        q_s = causal_ewma_1d(t, scores, self.cfg.ewma_tau_ms)
        vde = _sanitize_aux_1d(vde_power, n)
        coh = _sanitize_aux_1d(coherence, n)

        alarm_idx, states, margin, branch = evaluate_triple_state_machine(
            t,
            q_s,
            vde,
            coh,
            tau_warn=self.tau_warn,
            sigma_ref=self.sigma_ref,
            cfg=self.cfg,
            enable_direct_vde_trip=True,
        )
        peak_margin = float(np.max(margin))
        alarm_time = None if alarm_idx is None else float(t[alarm_idx])
        thr = self.get_thresholds(ip_band=ip_band)
        margin_excess = margin - self.tau_warn
        self.last_margin_series = margin_excess
        self.last_diagnostics = {
            "policy": self.policy_name,
            **thr,
            "peak_composite": peak_margin,
            "trigger_branch": branch,
            "composite_margin": margin,
            "margin_series": margin_excess,
        }
        return ThresholdResult(alarm_time, alarm_idx, states, float(peak_margin - self.tau_warn))

    def reveal_and_update(
        self,
        *,
        is_disrupt: bool,
        peak_margin: float,
        triggered: bool,
        ip_band: str = "unknown",
        rank: Optional[int] = None,
        shot_id: Optional[int] = None,
        times: Optional[np.ndarray] = None,
        scores: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
        vde_power: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        alarm_idx: Optional[int] = None,
        model_version: Optional[int] = None,
    ) -> None:
        r = self._resolve_rank(rank)
        if r <= self._last_rank:
            raise ValueError(f"Non-increasing revelation rank: {r} <= {self._last_rank}")
        self._last_rank = r
        # T3 is static triple-threshold physics-gated for clean ablation vs T5 (+ OOF Conformal PID).


# ---------------------------------------------------------------------------
# Shared 2-Fold OOF Conformal PID Backbone (used by T4 & T5)
# ---------------------------------------------------------------------------


class _OOFConformalPIDMixin(BaseThresholdPolicy):
    """Dynamic 2-Fold OOF Conformal PID backbone with global or shrunk per-Ip-band mode."""

    def __init__(
        self,
        source_peaks: Optional[Sequence[float]] = None,
        *,
        config: Optional[ThresholdConfig] = None,
    ) -> None:
        super().__init__(source_peaks, config=config)
        self._normals: List[NormalRecalRecord] = []
        self._recent_fps: deque[float] = deque(maxlen=40)
        self._recent_fps_band: Dict[str, deque[float]] = {b: deque(maxlen=28) for b in IP_BANDS}

        # Smooth PID states
        self._last_e_global: float = 0.0
        self._i_global: float = 0.0
        self._e_ema_global: float = 0.0
        self._d_global: float = 0.0
        self._logit_nudge_global: float = 0.0

        self._last_e_band: Dict[str, float] = {b: 0.0 for b in IP_BANDS}
        self._i_band: Dict[str, float] = {b: 0.0 for b in IP_BANDS}
        self._logit_nudge_band: Dict[str, float] = {b: 0.0 for b in IP_BANDS}

        self._sigma_src: float = _robust_spread(self.source_peaks, floor=self.cfg.sigma_floor)

    def fit_source_peaks(
        self,
        source_peaks: Sequence[float],
        *,
        source_normal_mean: Optional[float] = None,
        source_normal_std: Optional[float] = None,
    ) -> None:
        super().fit_source_peaks(source_peaks)
        self._sigma_src = _robust_spread(self.source_peaks, floor=self.cfg.sigma_floor)

    def _effective_alpha_global(self) -> float:
        cfg = self.cfg
        gain_mult = 1.0
        if len(self._recent_fps) >= 12 and float(np.mean(self._recent_fps)) > cfg.alpha_ceiling:
            gain_mult = 1.5
        # Smooth anti-windup hyperbolic tangent integrator (Angelopoulos et al. NeurIPS 2023)
        i_sat = cfg.pid_i_max * math.tanh(self._i_global / max(cfg.pid_i_max, 0.5))
        ctrl = gain_mult * cfg.pid_kp * self._last_e_global + cfg.pid_ki * i_sat + cfg.pid_kd * self._d_global
        return float(np.clip(cfg.alpha_target - ctrl, cfg.alpha_min, cfg.alpha_max))

    def _effective_alpha_band(self, band: str, alpha_global: float) -> float:
        if not self.cfg.use_regime_bands or band not in IP_BANDS:
            return alpha_global
        cfg = self.cfg
        ib_sat = cfg.pid_band_i_max * math.tanh(self._i_band[band] / max(cfg.pid_band_i_max, 0.5))
        ctrl_b = cfg.pid_band_kp * self._last_e_band[band] + cfg.pid_band_ki * ib_sat
        return float(np.clip(alpha_global - ctrl_b, cfg.alpha_min, cfg.alpha_max))

    def _decay_weights(self, entries: Sequence[NormalRecalRecord]) -> np.ndarray:
        n = len(entries)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        hl = max(1.0, float(self.cfg.decay_halflife))
        ages = np.arange(n - 1, -1, -1, dtype=np.float64)
        return np.exp2(-ages / hl)

    def _volatility_drift_term(self) -> Tuple[float, float]:
        """Compute current OOF safe-shot spread sigma_oof and positive era-drift scorecaster delta."""
        if len(self._normals) < 8:
            return self._sigma_src, 0.0
        all_peaks = np.array([e.peak for e in self._normals[-self.cfg.max_recal_normals :]], dtype=np.float64)
        sigma_long = _robust_spread(all_peaks, floor=self.cfg.sigma_floor)
        if len(all_peaks) >= 24:
            sigma_recent = _robust_spread(all_peaks[-20:], floor=self.cfg.sigma_floor)
            drift = max(0.0, sigma_recent - sigma_long)
            return float(max(sigma_long, 0.5 * (sigma_long + sigma_recent))), float(drift)
        return sigma_long, 0.0

    def _global_quantile(self, alpha_eff: float) -> Tuple[float, float]:
        n_east = len(self._normals)
        has_src = (len(self.source_peaks) > 0) and (float(self.cfg.source_prior_weight) > 0.0)
        if n_east == 0:
            if not has_src:
                return float("inf"), 0.0
            w_src = np.ones(len(self.source_peaks), dtype=np.float64)
            q_src, n_eff = weighted_conformal_quantile(self.source_peaks, w_src, alpha_eff)
            return q_src, n_eff

        east_peaks = np.array([e.peak for e in self._normals], dtype=np.float64)
        east_w = self._decay_weights(self._normals)
        cs_n = max(0, int(getattr(self.cfg, "cold_start_smooth_n", 12)))
        cs_cap = float(getattr(self.cfg, "cold_start_peak_cap_sigma", 3.50))
        if n_east < cs_n and cs_cap > 0.0:
            # Cold-start outlier protection: prevent a single early outlier normal shot from
            # inflating the finite-sample conformal quantile to thr=5..60 on Shots 1..12!
            ref_vals = np.concatenate([self.source_peaks, east_peaks]) if has_src else east_peaks
            ref_med = float(np.median(ref_vals))
            ref_sig = max(self._sigma_src if has_src else self.cfg.sigma_floor, _robust_spread(east_peaks, floor=self.cfg.sigma_floor))
            east_peaks = np.minimum(east_peaks, ref_med + cs_cap * ref_sig)

        prior_mass = (
            self.cfg.source_prior_weight * math.exp(-n_east / max(4.0, float(self.cfg.source_prior_weight)))
            if has_src and self.cfg.source_prior_weight > 0.0
            else 0.0
        )
        if has_src and (prior_mass > 0.25 or n_east < cs_n) and self.current_version == 0 and self.cfg.source_prior_weight > 0.0:
            eff_prior_mass = max(prior_mass, 0.35 * max(0, cs_n - n_east) / max(cs_n, 1))
            w_src = np.full(len(self.source_peaks), eff_prior_mass / len(self.source_peaks), dtype=np.float64)
            vals = np.concatenate([self.source_peaks, east_peaks])
            wts = np.concatenate([w_src, east_w])
            q_val, n_eff = weighted_conformal_quantile(vals, wts, alpha_eff)
            return q_val, n_eff
        q_val, n_eff = weighted_conformal_quantile(east_peaks, east_w, alpha_eff)
        return q_val, n_eff

    def _lock_base_threshold(self, ip_band: str = "unknown") -> Dict[str, float]:
        alpha_g = self._effective_alpha_global()
        q_global, n_eff_g = self._global_quantile(alpha_g)
        sigma_oof, vol_drift = self._volatility_drift_term()
        vol_bump = float(self.cfg.vol_scorecaster_k) * vol_drift

        band = ip_band if ip_band in IP_BANDS else "unknown"
        if not self.cfg.use_regime_bands or band == "unknown":
            tau_base = float(q_global + self._logit_nudge_global + vol_bump)
            alpha_eff_active = alpha_g
            n_eff_b = n_eff_g
        else:
            a_b = self._effective_alpha_band(band, alpha_g)
            b_entries = [e for e in self._normals if e.ip_band == band]
            if len(b_entries) < self.cfg.band_min_n:
                tau_base = float(q_global + self._logit_nudge_global + self._logit_nudge_band[band] + vol_bump)
                n_eff_b = float(len(b_entries))
            else:
                b_peaks = np.array([e.peak for e in b_entries], dtype=np.float64)
                b_w = self._decay_weights(b_entries)
                q_b, n_eff_b = weighted_conformal_quantile(b_peaks, b_w, a_b, fallback=q_global)
                shrink = n_eff_b / (n_eff_b + max(1.0, float(self.cfg.band_shrink_k)))
                tau_base = float(
                    (1.0 - shrink) * q_global
                    + shrink * q_b
                    + self._logit_nudge_global
                    + self._logit_nudge_band[band]
                    + vol_bump
                )
            alpha_eff_active = a_b

        return {
            "tau_base": tau_base,
            "tau_watch": float(tau_base - self.cfg.delta_watch_sigma * sigma_oof),
            "tau_warn": tau_base,
            "tau_crit": float(tau_base + self.cfg.delta_crit_sigma * sigma_oof),
            "sigma_oof": float(sigma_oof),
            "vol_bump": float(vol_bump),
            "alpha_eff_global": float(alpha_g),
            "alpha_eff_band": float(alpha_eff_active),
            "n_normal": float(len(self._normals)),
            "n_eff_band": float(n_eff_b),
        }

    def get_thresholds(self, ip_band: str = "unknown") -> Dict[str, float]:
        return self._lock_base_threshold(ip_band=ip_band)

    def _compute_segment_peak_for_recal(
        self,
        seg_t: np.ndarray,
        seg_scores: np.ndarray,
        seg_vde: np.ndarray,
        seg_coh: np.ndarray,
        tau_ref: float,
        sigma_ref: float,
    ) -> float:
        raise NotImplementedError

    def _record_normal_and_pid(
        self,
        *,
        rank: int,
        shot_id: Optional[int],
        ip_band: str,
        peak: float,
        triggered: bool,
        times: Optional[np.ndarray],
        scores: Optional[np.ndarray],
        X: Optional[np.ndarray],
        vde_power: Optional[np.ndarray],
        coherence: Optional[np.ndarray],
        model_version: Optional[int],
    ) -> None:
        if not math.isfinite(peak):
            raise ValueError(f"Non-finite normal peak at rank {rank}: {peak}")

        ver = self.current_version if model_version is None else int(model_version)
        X_cat = vde_cat = coh_cat = None
        seg_times = seg_slices = None
        if times is not None and scores is not None and X is not None and len(times) > 0:
            X_cat, vde_cat, coh_cat, seg_times, seg_slices = extract_candidate_segments(
                times=times,
                scores=scores,
                X=X,
                vde_power=vde_power,
                coherence=coherence,
                n_segments=self.cfg.recal_n_segments,
                seg_len=self.cfg.recal_seg_len,
            )

        band_clean = ip_band if ip_band in IP_BANDS else "unknown"
        rec = NormalRecalRecord(
            rank=int(rank),
            shot_id=(None if shot_id is None else int(shot_id)),
            ip_band=band_clean,
            peak=float(peak),
            model_version=ver,
            X_concat=X_cat,
            vde_concat=vde_cat,
            coh_concat=coh_cat,
            seg_times=seg_times,
            seg_slices=seg_slices,
        )
        self._normals.append(rec)

        # Free raw segment arrays beyond max_recal_normals to keep RAM tiny (<5 MB)
        if len(self._normals) > self.cfg.max_recal_normals:
            old = self._normals[-(self.cfg.max_recal_normals + 1)]
            old.X_concat = None
            old.vde_concat = None
            old.coh_concat = None
            old.seg_times = None
            old.seg_slices = None

        # Conformal PID feedback strictly on revealed normal shots
        fp_val = 1.0 if triggered else 0.0
        err = fp_val - self.cfg.alpha_target
        self._recent_fps.append(fp_val)

        prev_ema = self._e_ema_global
        self._e_ema_global = 0.85 * self._e_ema_global + 0.15 * err
        self._d_global = self._e_ema_global - prev_ema
        self._last_e_global = err
        self._i_global = float(
            np.clip(self.cfg.pid_gamma * self._i_global + err, -self.cfg.pid_i_max, self.cfg.pid_i_max)
        )

        if self.cfg.use_logit_nudge:
            a_now = self._effective_alpha_global()
            if len(self._recent_fps) >= 12:
                roll_fpr = float(np.mean(self._recent_fps))
                if roll_fpr > self.cfg.alpha_ceiling and a_now <= self.cfg.alpha_min + 0.015:
                    self._logit_nudge_global = min(
                        self.cfg.logit_nudge_max,
                        self._logit_nudge_global + self.cfg.logit_nudge_step,
                    )
                elif roll_fpr < self.cfg.alpha_target - 0.02 and self._logit_nudge_global > 0.0:
                    self._logit_nudge_global = max(
                        0.0, self._logit_nudge_global - 0.5 * self.cfg.logit_nudge_step
                    )

        if band_clean in IP_BANDS and self.cfg.use_regime_bands:
            self._recent_fps_band[band_clean].append(fp_val)
            self._last_e_band[band_clean] = err
            self._i_band[band_clean] = float(
                np.clip(
                    self.cfg.pid_gamma * self._i_band[band_clean] + err,
                    -self.cfg.pid_band_i_max,
                    self.cfg.pid_band_i_max,
                )
            )
            if self.cfg.use_logit_nudge and len(self._recent_fps_band[band_clean]) >= 10:
                b_fpr = float(np.mean(self._recent_fps_band[band_clean]))
                if b_fpr > self.cfg.alpha_ceiling + 0.015:
                    self._logit_nudge_band[band_clean] = min(
                        self.cfg.logit_nudge_max,
                        self._logit_nudge_band[band_clean] + 0.5 * self.cfg.logit_nudge_step,
                    )
                elif b_fpr < self.cfg.alpha_target - 0.02 and self._logit_nudge_band[band_clean] > 0.0:
                    self._logit_nudge_band[band_clean] = max(
                        0.0, self._logit_nudge_band[band_clean] - 0.5 * self.cfg.logit_nudge_step
                    )

    def recalibrate(
        self,
        oof_scorer: Callable[..., np.ndarray],
        version: int,
    ) -> int:
        """Strictly 2-Fold Out-of-Fold recalibration of buffered past normal-shot peaks."""
        self.current_version = int(version)
        eligible = [
            e
            for e in self._normals[-self.cfg.max_recal_normals :]
            if e.X_concat is not None and len(e.X_concat) > 0 and e.seg_times and e.seg_slices
        ]
        if not eligible:
            return 0

        x_list: List[np.ndarray] = []
        sid_list: List[np.ndarray] = []
        global_seg_slices: List[Tuple[int, int]] = []
        offset = 0
        for e in eligible:
            assert e.X_concat is not None and e.seg_slices is not None
            n_rows = len(e.X_concat)
            x_list.append(e.X_concat)
            sid_val = -1 if e.shot_id is None else int(e.shot_id)
            sid_list.append(np.full(n_rows, sid_val, dtype=np.int64))
            for lo, hi in e.seg_slices:
                global_seg_slices.append((offset + lo, offset + hi))
            offset += n_rows

        X_all = np.concatenate(x_list, axis=0)
        shot_ids_cat = np.concatenate(sid_list, axis=0)
        all_scores = _call_oof_scorer(oof_scorer, X_all, shot_ids_cat, global_seg_slices)

        # Estimate OOF score scale & base reference strictly from newly scored OOF segments
        # Pass 1: compute raw confirm peaks to anchor tau_ref and sigma_ref on the new model's scale
        pass1_peaks: List[float] = []
        pos = 0
        for e in eligible:
            assert e.X_concat is not None and e.seg_times is not None and e.seg_slices is not None
            n_rows = len(e.X_concat)
            sc = all_scores[pos : pos + n_rows]
            pos += n_rows
            best_p1 = SENTINEL
            for st, (lo, hi) in zip(e.seg_times, e.seg_slices):
                q_s = causal_ewma_1d(st, sc[lo:hi], self.cfg.ewma_tau_ms)
                p1 = float(np.max(_running_min_window(q_s, max(1, int(self.cfg.d_warn)))))
                if p1 > best_p1:
                    best_p1 = p1
            if best_p1 > SENTINEL + 1.0:
                pass1_peaks.append(best_p1)

        if pass1_peaks:
            p1_arr = np.asarray(pass1_peaks, dtype=np.float64)
            sigma_new = _robust_spread(p1_arr, floor=self.cfg.sigma_floor)
            tau_new, _ = weighted_conformal_quantile(
                p1_arr, np.ones(len(p1_arr), dtype=np.float64), self.cfg.alpha_target
            )
        else:
            sigma_new = self._sigma_src
            tau_new = 0.0

        # Pass 2: compute exact policy-matched peak (T4 envelope/hyst or T5 unified 3-branch M_s^max)
        pos = 0
        updated = 0
        for e in eligible:
            assert e.X_concat is not None and e.seg_times is not None and e.seg_slices is not None
            n_rows = len(e.X_concat)
            sc = all_scores[pos : pos + n_rows]
            vde = e.vde_concat if e.vde_concat is not None else np.zeros(n_rows, dtype=np.float32)
            coh = e.coh_concat if e.coh_concat is not None else np.zeros(n_rows, dtype=np.float32)
            pos += n_rows

            best_peak = SENTINEL
            for st, (lo, hi) in zip(e.seg_times, e.seg_slices):
                p = self._compute_segment_peak_for_recal(
                    st, sc[lo:hi], vde[lo:hi], coh[lo:hi], tau_ref=tau_new, sigma_ref=sigma_new
                )
                if p > best_peak:
                    best_peak = p
            if best_peak > SENTINEL + 1.0:
                e.peak = float(best_peak)
                e.model_version = int(version)
                updated += 1

        # Preserve steady-state PID logit correction across refits (0.85 decay, never aggressive wipe!)
        decay = float(np.clip(self.cfg.refit_nudge_decay, 0.0, 1.0))
        self._logit_nudge_global *= decay
        for b in IP_BANDS:
            self._logit_nudge_band[b] *= decay
        return updated


# ---------------------------------------------------------------------------
# T4: Dynamic 2-Fold OOF Conformal PID (Single-Tier Confirmation)
# ---------------------------------------------------------------------------


class T4OOFConformalPIDPolicy(_OOFConformalPIDMixin):
    """Dynamic 2-Fold OOF Conformal PID with single-tier sustained persistence (global or per-Ip)."""

    policy_name = "T4_oof_pid"

    def _compute_segment_peak_for_recal(
        self,
        seg_t: np.ndarray,
        seg_scores: np.ndarray,
        seg_vde: np.ndarray,
        seg_coh: np.ndarray,
        tau_ref: float,
        sigma_ref: float,
    ) -> float:
        q_s = causal_ewma_1d(seg_t, seg_scores, self.cfg.ewma_tau_ms)
        return float(np.max(_running_min_window(q_s, max(1, int(self.cfg.d_warn)))))

    def score_shot(
        self,
        scores: np.ndarray,
        times: np.ndarray,
        *,
        vde_power: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        ip_band: str = "unknown",
        start_time: Optional[float] = None,
    ) -> ThresholdResult:
        t = np.asarray(times, dtype=np.float64)
        n = len(t)
        if n == 0:
            return ThresholdResult(None, None, np.empty(0, dtype=np.int8), SENTINEL)
        q_s = causal_ewma_1d(t, scores, self.cfg.ewma_tau_ms)
        thr = self._lock_base_threshold(ip_band=ip_band)
        tau_warn = thr["tau_warn"]
        tau_watch = thr["tau_watch"]
        d_warn = max(1, int(self.cfg.d_warn))

        env = _running_min_window(q_s, d_warn)
        hits = np.flatnonzero(env >= tau_warn)
        alarm_idx: Optional[int] = int(hits[0]) if len(hits) > 0 else None
        alarm_time = None if alarm_idx is None else float(t[alarm_idx])

        states = np.zeros(n, dtype=np.int8)
        states[q_s >= tau_watch] = STATE_S1_WATCH
        states[q_s >= tau_warn] = STATE_S2_CONFIRM

        peak_val = float(np.max(env))
        margin_series = env - tau_warn
        self.last_margin_series = margin_series
        self.last_diagnostics = {
            "policy": self.policy_name,
            **thr,
            "peak_raw": peak_val,
            "trigger_branch": "T4_pid_confirm" if alarm_idx is not None else "none",
            "margin_series": margin_series,
        }
        return ThresholdResult(alarm_time, alarm_idx, states, peak_val)

    def reveal_and_update(
        self,
        *,
        is_disrupt: bool,
        peak_margin: float,
        triggered: bool,
        ip_band: str = "unknown",
        rank: Optional[int] = None,
        shot_id: Optional[int] = None,
        times: Optional[np.ndarray] = None,
        scores: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
        vde_power: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        alarm_idx: Optional[int] = None,
        model_version: Optional[int] = None,
    ) -> None:
        r = self._resolve_rank(rank)
        if r <= self._last_rank:
            raise ValueError(f"Non-increasing revelation rank: {r} <= {self._last_rank}")
        self._last_rank = r
        if is_disrupt:
            return
        self._record_normal_and_pid(
            rank=r,
            shot_id=shot_id,
            ip_band=ip_band,
            peak=float(peak_margin),
            triggered=bool(triggered),
            times=times,
            scores=scores,
            X=X,
            vde_power=vde_power,
            coherence=coherence,
            model_version=model_version,
        )


# ---------------------------------------------------------------------------
# T5: Hybrid Triple-Threshold State Machine + 2-Fold OOF Conformal PID (SOTA)
# ---------------------------------------------------------------------------


class T5TripleOOFConformalPIDPolicy(_OOFConformalPIDMixin):
    """Unified 3-Branch Physics-Gated State Machine calibrated jointly by 2-Fold OOF Conformal PID.

    Exact composite margin M(t) = max(M_confirm(t), M_cusum(t), M_emerg(t)) guarantees:
      Alarm fires  <==>  M_s^max >= tau_base
    so all 3 branches (S1 slow-ramp CUSUM, S2 sustained confirm, S3 0-5ms fast-emergency/VDE)
    share ONE closed-loop 2-Fold OOF Conformal PID calibration with ZERO cross-branch FPR leakage!
    """

    policy_name = "T5_triple_oof_pid"

    def _compute_segment_peak_for_recal(
        self,
        seg_t: np.ndarray,
        seg_scores: np.ndarray,
        seg_vde: np.ndarray,
        seg_coh: np.ndarray,
        tau_ref: float,
        sigma_ref: float,
    ) -> float:
        q_s = causal_ewma_1d(seg_t, seg_scores, self.cfg.ewma_tau_ms)
        _, _, margin, _ = evaluate_triple_state_machine(
            seg_t,
            q_s,
            _sanitize_aux_1d(seg_vde, len(seg_t)),
            _sanitize_aux_1d(seg_coh, len(seg_t)),
            tau_warn=tau_ref,
            sigma_ref=sigma_ref,
            cfg=self.cfg,
            enable_direct_vde_trip=False,
        )
        return float(np.max(margin))

    def score_shot(
        self,
        scores: np.ndarray,
        times: np.ndarray,
        *,
        vde_power: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        ip_band: str = "unknown",
        start_time: Optional[float] = None,
    ) -> ThresholdResult:
        t = np.asarray(times, dtype=np.float64)
        n = len(t)
        if n == 0:
            return ThresholdResult(None, None, np.empty(0, dtype=np.int8), SENTINEL)
        q_s = causal_ewma_1d(t, scores, self.cfg.ewma_tau_ms)
        vde = _sanitize_aux_1d(vde_power, n)
        coh = _sanitize_aux_1d(coherence, n)

        thr = self._lock_base_threshold(ip_band=ip_band)
        tau_base = thr["tau_warn"]
        sigma_oof = thr["sigma_oof"]

        alarm_idx, states, margin, branch = evaluate_triple_state_machine(
            t,
            q_s,
            vde,
            coh,
            tau_warn=tau_base,
            sigma_ref=sigma_oof,
            cfg=self.cfg,
            enable_direct_vde_trip=False,
        )
        peak_composite = float(np.max(margin))
        alarm_time = None if alarm_idx is None else float(t[alarm_idx])
        margin_excess = margin - tau_base
        self.last_margin_series = margin_excess
        self.last_diagnostics = {
            "policy": self.policy_name,
            **thr,
            "peak_composite": peak_composite,
            "trigger_branch": branch,
            "composite_margin": margin,
            "margin_series": margin_excess,
        }
        return ThresholdResult(alarm_time, alarm_idx, states, peak_composite)

    def reveal_and_update(
        self,
        *,
        is_disrupt: bool,
        peak_margin: float,
        triggered: bool,
        ip_band: str = "unknown",
        rank: Optional[int] = None,
        shot_id: Optional[int] = None,
        times: Optional[np.ndarray] = None,
        scores: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
        vde_power: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        alarm_idx: Optional[int] = None,
        model_version: Optional[int] = None,
    ) -> None:
        r = self._resolve_rank(rank)
        if r <= self._last_rank:
            raise ValueError(f"Non-increasing revelation rank: {r} <= {self._last_rank}")
        self._last_rank = r
        if is_disrupt:
            return
        self._record_normal_and_pid(
            rank=r,
            shot_id=shot_id,
            ip_band=ip_band,
            peak=float(peak_margin),
            triggered=bool(triggered),
            times=times,
            scores=scores,
            X=X,
            vde_power=vde_power,
            coherence=coherence,
            model_version=model_version,
        )


# ---------------------------------------------------------------------------
# T6: Smooth 3-Point Kernel OOF Conformal + Bounded Logit-Space PI (r6_sota)
# ---------------------------------------------------------------------------


def evaluate_t6_state_machine(
    times: np.ndarray,
    q_smooth: np.ndarray,
    vde_power: np.ndarray,
    coherence: np.ndarray,
    *,
    tau_warn: float,
    sigma_ref: float,
    cfg: ThresholdConfig,
    vde_gamma: Optional[np.ndarray] = None,
) -> Tuple[Optional[int], np.ndarray, np.ndarray, str]:
    """Strictly causal T6 2-tier hysteresis + bounded S3 fast-escape state machine (NO S1_cusum!).

    Retains `S0_SAFE` / `S1_WATCH` strictly to freeze intra-shot fast weights (`state != S0_SAFE`)
    and hold the leaky hysteresis band (`delta_hyst = 0.35`, `d_warn = 2`), while removing `S1_cusum`
    false-alarm & right-tail inflation completely. `S3_emerg` / `S3_vde` provide 0-5ms fast escape
    capped at `tau_warn + t6_s3_peak_cap_sigma * sigma_ref` inside `composite_margin`.

    Exact parity guarantee: `alarm_idx is not None  <==>  max(composite_margin) >= tau_warn`.
    """
    n = len(q_smooth)
    states = np.zeros(n, dtype=np.int8)
    margin = np.full(n, SENTINEL, dtype=np.float64)
    if n == 0:
        return None, states, margin, "none"

    sig = max(float(sigma_ref), float(cfg.sigma_floor))
    delta_hyst = max(0.0, float(cfg.t6_delta_hyst))
    tau_hyst = float(tau_warn) - delta_hyst
    tau_watch = float(tau_warn) - max(delta_hyst, float(cfg.t6_watch_sigma) * sig)
    margin_fast = max(0.10, float(cfg.t6_margin_fast))
    tau_crit = float(tau_warn) + margin_fast
    cap_s3 = max(0.05, float(cfg.t6_s3_peak_cap_sigma) * sig)

    d_warn = max(1, int(cfg.t6_d_warn))
    q_confirm_env = _running_min_window(q_smooth, d_warn)
    vg_arr = _sanitize_aux_1d(vde_gamma, n) if vde_gamma is not None else None
    vg_gain = float(getattr(cfg, "vde_gamma_gain", 0.0))
    vg_floor = float(getattr(cfg, "vde_gamma_floor", 1.20))

    confirm_cnt = 0
    alarm_idx: Optional[int] = None
    trigger_branch = "none"

    for i in range(n):
        qi = float(q_smooth[i])
        vdei = float(vde_power[i])
        cohi = float(coherence[i])

        # --- S2 Confirm branch (leaky hysteresis with floor = tau_hyst, d_warn = 2) ---
        if qi >= tau_warn:
            confirm_cnt += 1
        elif qi < tau_hyst:
            confirm_cnt = max(0, confirm_cnt - 1)
        m_confirm = float(q_confirm_env[i])
        if confirm_cnt >= d_warn and m_confirm < tau_warn and qi >= tau_warn:
            m_confirm = qi

        # --- S3 Fast-Escape (`d_crit = 1`, 0-5ms) + Clean Bounded S3_vde ---
        coh_ok = (cohi >= float(cfg.t6_min_coh_emerg)) or (qi >= tau_crit + 0.50 * sig)
        vde_lift = 0.0
        if cfg.t6_use_vde_escape and qi >= tau_watch:
            vde_excess = max(0.0, vdei - float(cfg.vde_power_floor))
            if vde_excess > 0.0:
                vde_lift += float(cfg.vde_boost_gain) * sig * math.tanh(
                    vde_excess / max(float(cfg.vde_power_scale), 0.1)
                )
            if vg_arr is not None and vg_gain > 0.0:
                vg_excess = max(0.0, float(vg_arr[i]) - vg_floor)
                if vg_excess > 0.0:
                    vde_lift += vg_gain * sig * math.tanh(vg_excess / 1.5)

        if coh_ok or vde_lift > 0.0:
            m_emerg_raw = qi + vde_lift - margin_fast
            m_emerg = min(m_emerg_raw, float(tau_warn) + cap_s3)
        else:
            m_emerg = SENTINEL

        m_tot = max(m_confirm, m_emerg)
        margin[i] = m_tot

        # Discrete state S0..S3 (intra-shot fast weights unlock ONLY in STATE_S0_SAFE!)
        if (qi >= tau_crit and coh_ok) or (m_emerg >= tau_warn):
            states[i] = STATE_S3_EMERGENCY
        elif qi >= tau_warn:
            states[i] = STATE_S2_CONFIRM
        elif qi >= tau_watch:
            states[i] = STATE_S1_WATCH
        else:
            states[i] = STATE_S0_SAFE

        if alarm_idx is None and m_tot >= tau_warn:
            alarm_idx = i
            if m_emerg >= m_confirm:
                trigger_branch = "S3_vde" if vde_lift > 0.0 else "S3_emerg"
            else:
                trigger_branch = "S2_confirm"

    return alarm_idx, states, margin, trigger_branch


class T6SmoothOOFLogitPIDPolicy(_OOFConformalPIDMixin):
    """Smooth 3-Point Kernel OOF Conformal + Bounded Logit-Space PI + Non-Refit Slew Clamp.

    Eliminates T5's `-3.10 pp` ROC-to-OpTPR conversion gap by:
      1. Removing `S1_cusum` false-alarm & right-tail inflation (keeping `S0/S1` strictly for
         intra-shot freezing + leaky hysteresis `delta_hyst=0.35, d_warn=2, ewma=0.0`).
      2. Capping `S3_emerg` / `S3_vde` fast-escape margin at `tau_warn + 0.65 * sigma_oof` so the
         conformal calibration buffer never develops a heavy right tail.
      3. Evaluating a 3-point kernel-smoothed global (Neyman-Pearson optimal) conformal quantile
         `0.25*Q(a-0.015) + 0.50*Q(a) + 0.25*Q(a+0.015)` with narrow integral-only `a_eff in
         [0.10, 0.22]` plus bounded additive logit-space PI (`kp=0.04, ki=0.07, kd=0.0`) and a
         non-refit per-shot slew clamp (`|d_thr| <= 0.25` between refits; unrestricted across
         `recalibrate()` version switches).
    """

    policy_name = "T6_smooth_oof_logit_pid"

    def __init__(
        self,
        source_peaks: Optional[Sequence[float]] = None,
        *,
        config: Optional[ThresholdConfig] = None,
    ) -> None:
        super().__init__(source_peaks, config=config)
        self._t6_i_global: float = 0.0
        self._t6_last_e_global: float = 0.0
        self._committed_thr: Optional[float] = None
        self._allow_unrestricted_next_thr: bool = True

    def _decay_weights(self, entries: Sequence[NormalRecalRecord]) -> np.ndarray:
        n = len(entries)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        hl = max(1.0, float(self.cfg.t6_decay_halflife))
        ages = np.arange(n - 1, -1, -1, dtype=np.float64)
        return np.exp2(-ages / hl)

    def _t6_alpha_and_logit_nudge(self) -> Tuple[float, float]:
        cfg = self.cfg
        i_max = max(float(cfg.t6_pid_i_max), 0.5)
        i_sat = i_max * math.tanh(self._t6_i_global / i_max)
        ceil_mult = (
            float(cfg.t6_ceil_mult)
            if (len(self._recent_fps) >= 16 and float(np.mean(self._recent_fps)) > cfg.alpha_ceiling)
            else 1.0
        )
        a_eff = float(
            np.clip(
                float(cfg.alpha_target) - float(cfg.t6_alpha_ki) * i_sat,
                float(cfg.t6_alpha_min),
                float(cfg.t6_alpha_max),
            )
        )
        l_max = max(0.0, float(cfg.t6_logit_max))
        nudge = float(
            np.clip(
                ceil_mult * float(cfg.t6_logit_kp) * self._t6_last_e_global
                + float(cfg.t6_logit_ki) * i_sat,
                -l_max,
                l_max,
            )
        )
        return a_eff, nudge

    def _smooth_global_quantile(self, alpha_eff: float) -> Tuple[float, float]:
        d = max(0.0, float(self.cfg.t6_quantile_smooth_delta))
        if d <= 0.0:
            return self._global_quantile(alpha_eff)
        q_lo, _ = self._global_quantile(max(0.03, alpha_eff - d))
        q_mid, n_eff = self._global_quantile(alpha_eff)
        q_hi, _ = self._global_quantile(min(0.35, alpha_eff + d))
        return float(0.25 * q_lo + 0.50 * q_mid + 0.25 * q_hi), n_eff

    def _lock_base_threshold(self, ip_band: str = "unknown") -> Dict[str, float]:
        cfg = self.cfg
        a_eff, logit_nudge = self._t6_alpha_and_logit_nudge()
        q_smooth, n_eff_g = self._smooth_global_quantile(a_eff)
        sigma_oof, vol_drift = self._volatility_drift_term()
        vol_bump = float(cfg.vol_scorecaster_k) * vol_drift

        raw_thr = float(q_smooth + logit_nudge + vol_bump)
        max_step = float(cfg.t6_max_step_dthr)
        if (
            (not self._allow_unrestricted_next_thr)
            and (self._committed_thr is not None)
            and math.isfinite(self._committed_thr)
            and math.isfinite(raw_thr)
            and max_step > 0.0
        ):
            tau_base = float(np.clip(raw_thr, self._committed_thr - max_step, self._committed_thr + max_step))
        else:
            tau_base = raw_thr

        delta_hyst = max(0.0, float(cfg.t6_delta_hyst))
        tau_watch = float(tau_base - max(delta_hyst, float(cfg.t6_watch_sigma) * sigma_oof))
        tau_crit = float(tau_base + max(0.10, float(cfg.t6_margin_fast)))
        return {
            "tau_base": tau_base,
            "tau_watch": tau_watch,
            "tau_warn": tau_base,
            "tau_crit": tau_crit,
            "sigma_oof": float(sigma_oof),
            "vol_bump": float(vol_bump),
            "logit_nudge": float(logit_nudge),
            "alpha_eff_global": float(a_eff),
            "alpha_eff_band": float(a_eff),
            "n_normal": float(len(self._normals)),
            "n_eff_band": float(n_eff_g),
        }

    def _compute_segment_peak_for_recal(
        self,
        seg_t: np.ndarray,
        seg_scores: np.ndarray,
        seg_vde: np.ndarray,
        seg_coh: np.ndarray,
        tau_ref: float,
        sigma_ref: float,
    ) -> float:
        q_s = causal_ewma_1d(seg_t, seg_scores, self.cfg.t6_ewma_tau_ms)
        _, _, margin, _ = evaluate_t6_state_machine(
            seg_t,
            q_s,
            _sanitize_aux_1d(seg_vde, len(seg_t)),
            _sanitize_aux_1d(seg_coh, len(seg_t)),
            tau_warn=tau_ref,
            sigma_ref=sigma_ref,
            cfg=self.cfg,
        )
        return float(np.max(margin))

    def score_shot(
        self,
        scores: np.ndarray,
        times: np.ndarray,
        *,
        vde_power: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        vde_gamma: Optional[np.ndarray] = None,
        ip_band: str = "unknown",
        start_time: Optional[float] = None,
    ) -> ThresholdResult:
        t = np.asarray(times, dtype=np.float64)
        n = len(t)
        if n == 0:
            return ThresholdResult(None, None, np.empty(0, dtype=np.int8), SENTINEL)
        q_s = causal_ewma_1d(t, scores, self.cfg.t6_ewma_tau_ms)
        vde = _sanitize_aux_1d(vde_power, n)
        coh = _sanitize_aux_1d(coherence, n)

        thr = self._lock_base_threshold(ip_band=ip_band)
        tau_base = thr["tau_warn"]
        sigma_oof = thr["sigma_oof"]

        alarm_idx, states, margin, branch = evaluate_t6_state_machine(
            t,
            q_s,
            vde,
            coh,
            tau_warn=tau_base,
            sigma_ref=sigma_oof,
            cfg=self.cfg,
            vde_gamma=vde_gamma,
        )
        peak_composite = float(np.max(margin))
        alarm_time = None if alarm_idx is None else float(t[alarm_idx])
        margin_excess = margin - tau_base
        self.last_margin_series = margin_excess
        self.last_diagnostics = {
            "policy": self.policy_name,
            **thr,
            "peak_composite": peak_composite,
            "trigger_branch": branch,
            "composite_margin": margin,
            "margin_series": margin_excess,
        }
        return ThresholdResult(alarm_time, alarm_idx, states, peak_composite)

    def reveal_and_update(
        self,
        *,
        is_disrupt: bool,
        peak_margin: float,
        triggered: bool,
        ip_band: str = "unknown",
        rank: Optional[int] = None,
        shot_id: Optional[int] = None,
        times: Optional[np.ndarray] = None,
        scores: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
        vde_power: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        vde_gamma: Optional[np.ndarray] = None,
        alarm_idx: Optional[int] = None,
        model_version: Optional[int] = None,
    ) -> None:
        r = self._resolve_rank(rank)
        if r <= self._last_rank:
            raise ValueError(f"Non-increasing revelation rank: {r} <= {self._last_rank}")
        # Commit the exact threshold that was active for this shot BEFORE mutating state
        active_thr = self._lock_base_threshold(ip_band=ip_band)["tau_warn"]
        self._committed_thr = float(active_thr)
        self._allow_unrestricted_next_thr = False
        self._last_rank = r

        if is_disrupt:
            return

        self._record_normal_and_pid(
            rank=r,
            shot_id=shot_id,
            ip_band=ip_band,
            peak=float(peak_margin),
            triggered=bool(triggered),
            times=times,
            scores=scores,
            X=X,
            vde_power=vde_power,
            coherence=coherence,
            model_version=model_version,
        )
        # Update T6's clean logit-space PI state strictly on revealed normal shots (kd = 0.0!)
        err = (1.0 if triggered else 0.0) - float(self.cfg.alpha_target)
        self._t6_last_e_global = err
        i_max = max(float(self.cfg.t6_pid_i_max), 0.5)
        self._t6_i_global = float(
            np.clip(float(self.cfg.t6_pid_gamma) * self._t6_i_global + err, -i_max, i_max)
        )

    def recalibrate(
        self,
        oof_scorer: Callable[..., np.ndarray],
        version: int,
    ) -> int:
        """Exact 3-Fold OOF recalibration for T6 (matches `t6_d_warn=2, t6_ewma_tau_ms=0.0` + bounded S3)."""
        self.current_version = int(version)
        eligible = [
            e
            for e in self._normals[-self.cfg.max_recal_normals :]
            if e.X_concat is not None and len(e.X_concat) > 0 and e.seg_times and e.seg_slices
        ]
        if not eligible:
            self._allow_unrestricted_next_thr = True
            return 0

        x_list: List[np.ndarray] = []
        sid_list: List[np.ndarray] = []
        global_seg_slices: List[Tuple[int, int]] = []
        offset = 0
        for e in eligible:
            assert e.X_concat is not None and e.seg_slices is not None
            n_rows = len(e.X_concat)
            x_list.append(e.X_concat)
            sid_val = -1 if e.shot_id is None else int(e.shot_id)
            sid_list.append(np.full(n_rows, sid_val, dtype=np.int64))
            for lo, hi in e.seg_slices:
                global_seg_slices.append((offset + lo, offset + hi))
            offset += n_rows

        X_all = np.concatenate(x_list, axis=0)
        shot_ids_cat = np.concatenate(sid_list, axis=0)
        all_scores = _call_oof_scorer(oof_scorer, X_all, shot_ids_cat, global_seg_slices)

        # Pass 1: anchor tau_ref & sigma_ref on new model's OOF d_warn-step envelope
        pass1_peaks: List[float] = []
        pos = 0
        d_warn = max(1, int(self.cfg.t6_d_warn))
        for e in eligible:
            assert e.X_concat is not None and e.seg_times is not None and e.seg_slices is not None
            n_rows = len(e.X_concat)
            sc = all_scores[pos : pos + n_rows]
            pos += n_rows
            best_p1 = SENTINEL
            for st, (lo, hi) in zip(e.seg_times, e.seg_slices):
                q_s = causal_ewma_1d(st, sc[lo:hi], self.cfg.t6_ewma_tau_ms)
                p1 = float(np.max(_running_min_window(q_s, d_warn)))
                if p1 > best_p1:
                    best_p1 = p1
            if best_p1 > SENTINEL + 1.0:
                pass1_peaks.append(best_p1)

        if pass1_peaks:
            p1_arr = np.asarray(pass1_peaks, dtype=np.float64)
            sigma_new = _robust_spread(p1_arr, floor=self.cfg.sigma_floor)
            tau_new, _ = weighted_conformal_quantile(
                p1_arr, np.ones(len(p1_arr), dtype=np.float64), self.cfg.alpha_target
            )
        else:
            sigma_new = self._sigma_src
            tau_new = 0.0

        # Pass 2: exact T6 policy-matched peak (d_warn=2 hysteresis + capped S3)
        pos = 0
        updated = 0
        for e in eligible:
            assert e.X_concat is not None and e.seg_times is not None and e.seg_slices is not None
            n_rows = len(e.X_concat)
            sc = all_scores[pos : pos + n_rows]
            vde = e.vde_concat if e.vde_concat is not None else np.zeros(n_rows, dtype=np.float32)
            coh = e.coh_concat if e.coh_concat is not None else np.zeros(n_rows, dtype=np.float32)
            pos += n_rows

            best_peak = SENTINEL
            for st, (lo, hi) in zip(e.seg_times, e.seg_slices):
                p = self._compute_segment_peak_for_recal(
                    st, sc[lo:hi], vde[lo:hi], coh[lo:hi], tau_ref=tau_new, sigma_ref=sigma_new
                )
                if p > best_peak:
                    best_peak = p
            if best_peak > SENTINEL + 1.0:
                e.peak = float(best_peak)
                e.model_version = int(version)
                updated += 1

        # Unrestricted threshold snap on the immediate post-refit shot (slew clamp resumes thereafter!)
        self._allow_unrestricted_next_thr = True
        return updated


# ---------------------------------------------------------------------------
# Factory Helper
# ---------------------------------------------------------------------------


def ip_band_from_spec(
    ip_amp: Optional[float],
    device_spec: Optional[Any] = None,
) -> str:
    """Device-agnostic dimensionless relative plasma current band (`ip / nominal_ip_A`).

    Maps `< 0.85` -> "low", `[0.85, 1.12)` -> "mid", `>= 1.12` -> "high" for any TokamakSpec
    (recovers ~340/448 kA on EAST 400 kA and scales identically to J-TEXT, DIII-D, HL-3, ITER).
    Falls back to legacy `ip_band_label` only when `device_spec` is None.
    """
    if ip_amp is None or not math.isfinite(float(ip_amp)):
        return "unknown"
    if device_spec is None:
        return ip_band_label(ip_amp)
    nom_ip = float(getattr(device_spec, "nominal_ip_A", 0.0) or 0.0)
    if not math.isfinite(nom_ip) or nom_ip <= 0.0:
        return ip_band_label(ip_amp)
    rel = abs(float(ip_amp)) / nom_ip
    if rel < 0.85:
        return "low"
    if rel < 1.12:
        return "mid"
    return "high"


def build_threshold_policy(
    policy_name: str,
    source_peaks: Optional[Sequence[float]] = None,
    *,
    config: Optional[ThresholdConfig] = None,
    device_spec: Optional[Any] = None,
    source_normal_mean: Optional[float] = None,
    source_normal_std: Optional[float] = None,
) -> BaseThresholdPolicy:
    """Instantiate one of the 5 controlled threshold policies (T1-T5)."""
    cfg = config or ThresholdConfig(policy_name=policy_name)
    updates: Dict[str, Any] = {}
    if cfg.policy_name != policy_name:
        updates["policy_name"] = policy_name
    if device_spec is not None and hasattr(device_spec, "timely_deadline_ms"):
        updates["deadline_ms"] = float(device_spec.timely_deadline_ms)
    if updates:
        cfg = ThresholdConfig(**{**cfg.serialize(), **updates})
    if policy_name == "T1_prior_shot":
        return T1PriorShotPolicy(
            source_peaks,
            source_normal_mean=source_normal_mean,
            source_normal_std=source_normal_std,
            config=cfg,
        )
    if policy_name == "T2_dual_hyst":
        return T2DualHystPolicy(source_peaks, config=cfg)
    if policy_name == "T3_triple_phys":
        return T3TriplePhysPolicy(source_peaks, config=cfg)
    if policy_name == "T4_oof_pid":
        return T4OOFConformalPIDPolicy(source_peaks, config=cfg)
    if policy_name == "T5_triple_oof_pid":
        return T5TripleOOFConformalPIDPolicy(source_peaks, config=cfg)
    if policy_name == "T6_smooth_oof_logit_pid":
        return T6SmoothOOFLogitPIDPolicy(source_peaks, config=cfg)
    raise ValueError(f"Unknown policy_name={policy_name!r}; expected one of {POLICY_NAMES}")


def make_threshold_policy(
    name: str,
    cfg: Optional[ThresholdConfig] = None,
    *,
    source_peaks: Optional[Sequence[float]] = None,
    device_spec: Optional[Any] = None,
    source_normal_mean: Optional[float] = None,
    source_normal_std: Optional[float] = None,
) -> BaseThresholdPolicy:
    """Ergonomic factory matching `(name, cfg)` signature requested by engine/runner."""
    return build_threshold_policy(
        policy_name=name,
        source_peaks=source_peaks,
        config=cfg,
        device_spec=device_spec,
        source_normal_mean=source_normal_mean,
        source_normal_std=source_normal_std,
    )


__all__ = [
    "IP_BANDS",
    "POLICY_NAMES",
    "SENTINEL",
    "STATE_S0_SAFE",
    "STATE_S1_WATCH",
    "STATE_S2_CONFIRM",
    "STATE_S3_EMERGENCY",
    "BaseThresholdPolicy",
    "NormalRecalRecord",
    "T1PriorShotPolicy",
    "T2DualHystPolicy",
    "T3TriplePhysPolicy",
    "T4OOFConformalPIDPolicy",
    "T5TripleOOFConformalPIDPolicy",
    "T6SmoothOOFLogitPIDPolicy",
    "ThresholdConfig",
    "ThresholdResult",
    "build_threshold_policy",
    "causal_ewma_1d",
    "classify_alarm",
    "eligible_mask",
    "evaluate_t6_state_machine",
    "evaluate_triple_state_machine",
    "extract_candidate_segments",
    "ip_band_from_spec",
    "ip_band_label",
    "is_timely",
    "make_threshold_policy",
]

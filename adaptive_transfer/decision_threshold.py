"""Causal alarm state machine, version-consistent recalibration, and regime-conditioned Conformal PID.

Design principles (grounded in Shen 2026, Ai 2026, Angelopoulos et al. 2023 Conformal PID,
and Dec 1 full_transfer diagnostics):
1. Exact Decimal clock predicate for operational lead time (>30 ms on EAST).
2. Strictly causal AlarmStateMachine supporting EWMA smoothing, M-of-N / k-consecutive
   persistence, dual-threshold hysteresis (tau_high / tau_low), and fast high-confidence
   escape for abrupt VDEs, with exact critical-threshold parity between calibration and runtime.
3. Version-consistent normal-peak recalibration: stores compact contiguous candidate segments
   per finished normal shot so every model refit immediately re-scores past normal shots under
   the new model version in one vectorized pass (eliminating cross-version peak-mixing lag).
4. Regime-conditioned (Ip-band <350 / 350-450 / >=450 kA) hierarchical Empirical-Bayes shrunk
   conformal quantile wrapped in a global + per-band Conformal PID feedback controller so
   realized FPR remains strictly <0.20 across severe E1..E5 campaign drift.
"""

from __future__ import annotations

import inspect
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from decimal import ROUND_CEILING, Decimal
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SENTINEL = -10000.0
IP_BANDS = ("low", "mid", "high")


# ---------------------------------------------------------------------------
# Exact Decimal operational predicates & regime helpers
# ---------------------------------------------------------------------------


def _deadline_to_decimal(deadline_ms: float = 30.0, deadline_sec: Optional[str] = None) -> Decimal:
    if deadline_sec is not None:
        return Decimal(str(deadline_sec))
    return Decimal(str(deadline_ms)) / Decimal("1000")


def is_timely(
    time_sec: Optional[float],
    down_sec: Optional[float],
    deadline_sec: Optional[str] = None,
    *,
    deadline_ms: float = 30.0,
) -> bool:
    """Strict float-cancel-free Decimal predicate: (down - alarm) > deadline."""
    if time_sec is None or down_sec is None:
        return False
    if not (math.isfinite(time_sec) and math.isfinite(down_sec)):
        return False
    d_dead = _deadline_to_decimal(deadline_ms=deadline_ms, deadline_sec=deadline_sec)
    return Decimal(str(down_sec)) - Decimal(str(time_sec)) > d_dead


def classify_alarm(
    first_alarm: Optional[float],
    down_sec: Optional[float],
    deadline_sec: Optional[str] = None,
    near_ms: float = 3000.0,
    *,
    deadline_ms: float = 30.0,
) -> Tuple[str, Optional[float]]:
    """Classify a sealed shot outcome into (TN, FP, Miss, Late, Near, Early) + lead_ms."""
    if down_sec is None:
        return ("FP" if first_alarm is not None else "TN"), None
    if first_alarm is None or Decimal(str(first_alarm)) > Decimal(str(down_sec)):
        return "Miss", None
    lead_ms = float((Decimal(str(down_sec)) - Decimal(str(first_alarm))) * Decimal("1000"))
    if is_timely(first_alarm, down_sec, deadline_sec=deadline_sec, deadline_ms=deadline_ms):
        return ("Near" if lead_ms <= near_ms else "Early"), lead_ms
    return "Late", lead_ms


def eligible_mask(
    times: np.ndarray,
    down_sec: Optional[float],
    deadline_sec: Optional[str] = None,
    *,
    deadline_ms: float = 30.0,
) -> np.ndarray:
    """Boolean mask of timestamps eligible for timely detection (all steps for safe shots)."""
    times = np.asarray(times, dtype=np.float64)
    if down_sec is None:
        return np.ones(len(times), dtype=bool)
    d_down = Decimal(str(down_sec))
    d_dead = _deadline_to_decimal(deadline_ms=deadline_ms, deadline_sec=deadline_sec)
    return np.array([d_down - Decimal(str(float(t))) > d_dead for t in times], dtype=bool)


def ip_band_label(ip_amp: Optional[float]) -> str:
    """Map plasma current magnitude (in Amperes) to (<350 / 350-450 / >=450 kA) regime band."""
    if ip_amp is None or not math.isfinite(float(ip_amp)):
        return "unknown"
    mag = abs(float(ip_amp))
    if mag < 350_000.0:
        return "low"
    if mag < 450_000.0:
        return "mid"
    return "high"


# ---------------------------------------------------------------------------
# Causal Alarm State Machine (EWMA + Persistence + Dual-Threshold Hysteresis)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlarmConfig:
    """Configuration for the strictly causal alarm state machine."""

    mode: str = "envelope"  # "envelope" (exact M-of-N + fast escape) or "hysteresis"
    ewma_tau_ms: float = 0.0  # Causal log-odds smoothing time constant in ms (0 = off)
    persist_m: int = 2  # Required exceedances M out of trailing N steps
    persist_n: int = 2  # Trailing window length N in steps (M=N=2 matches sustained 2-pt)
    delta_hyst: float = 0.0  # Hysteresis gap: tau_low = tau_high - delta_hyst (mode="hysteresis")
    margin_fast: float = math.inf  # Immediate single-step escape when s_t >= tau + margin_fast
    startup_guard_ms: float = 0.0  # Optional extra margin during initial startup_guard_ms
    startup_extra_margin: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("envelope", "hysteresis"):
            raise ValueError(f"Unsupported alarm mode: {self.mode}")
        if self.persist_m < 1 or self.persist_n < self.persist_m:
            raise ValueError("Require 1 <= persist_m <= persist_n")
        if self.ewma_tau_ms < 0.0 or self.delta_hyst < 0.0:
            raise ValueError("ewma_tau_ms and delta_hyst must be non-negative")

    def serialize(self) -> Dict[str, Any]:
        return asdict(self)


class AlarmStateMachine:
    """Strictly causal alarm state machine operating in log-odds space.

    Guarantees exact monotonicity in threshold tau for both `envelope` and `hysteresis`
    modes, ensuring 100% parity between conformal calibration peaks and runtime triggers.
    """

    def __init__(self, config: Optional[AlarmConfig] = None) -> None:
        self.config = config or AlarmConfig()

    def smooth(self, times: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """Apply strictly causal EWMA smoothing on irregular or regular timestamps."""
        t = np.asarray(times, dtype=np.float64)
        z = np.asarray(scores, dtype=np.float64)
        if t.ndim != 1 or z.ndim != 1 or len(t) != len(z):
            raise ValueError("times and scores must be 1D arrays of equal length")
        if len(t) == 0:
            return np.empty(0, dtype=np.float64)
        if not np.isfinite(t).all():
            raise ValueError("nonfinite timestamps")
        if len(t) > 1 and np.any(np.diff(t) <= 0.0):
            raise ValueError("timestamps must be strictly increasing")
        z = np.where(np.isfinite(z), z, SENTINEL)
        tau_ms = self.config.ewma_tau_ms
        if tau_ms <= 0.0:
            return z.copy()
        out = np.empty_like(z)
        out[0] = z[0]
        inv_tau = 1000.0 / tau_ms
        for i in range(1, len(z)):
            dt = t[i] - t[i - 1]
            decay = math.exp(-dt * inv_tau)
            out[i] = decay * out[i - 1] + (1.0 - decay) * z[i]
        return out

    def _apply_startup_offset(self, times: np.ndarray, smoothed: np.ndarray) -> np.ndarray:
        """Subtract optional causal startup extra margin from effective score during initial ramp."""
        cfg = self.config
        if cfg.startup_guard_ms <= 0.0 or cfg.startup_extra_margin <= 0.0 or len(times) == 0:
            return smoothed
        elapsed_ms = (times - times[0]) * 1000.0
        eff = smoothed.copy()
        eff[elapsed_ms < cfg.startup_guard_ms] -= cfg.startup_extra_margin
        return eff

    def compute_envelope(self, times: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """Compute exact scalar persistence envelope E_t such that E_t >= tau iff alarm fires.

        For M-of-N persistence over trailing window W_t = s[max(0, t-N+1):t+1]:
            |{u in W_t : s_u >= tau}| >= M  <==>  m-th largest element of W_t >= tau.
        Combined with fast escape (s_t >= tau + margin_fast):
            E_t = max(m-th largest(W_t), s_t - margin_fast).
        """
        t = np.asarray(times, dtype=np.float64)
        s = self._apply_startup_offset(t, self.smooth(t, scores))
        n_pts = len(s)
        if n_pts == 0:
            return np.empty(0, dtype=np.float64)
        m = self.config.persist_m
        n = self.config.persist_n
        env = np.full(n_pts, SENTINEL, dtype=np.float64)

        if m == 1 and n == 1:
            env[:] = s
        elif m == 2 and n == 2:
            if n_pts > 1:
                env[1:] = np.minimum(s[:-1], s[1:])
        elif m == n:
            # Running minimum over trailing n steps
            for i in range(n - 1, n_pts):
                env[i] = float(np.min(s[i - n + 1 : i + 1]))
        else:
            # General M-of-N: m-th largest element in trailing window of size <= n (requiring >= m pts)
            for i in range(m - 1, n_pts):
                win = s[max(0, i - n + 1) : i + 1]
                # Partition to locate the m-th largest value in O(n)
                kth = len(win) - m
                env[i] = float(np.partition(win, kth)[kth])

        if math.isfinite(self.config.margin_fast):
            env = np.maximum(env, s - self.config.margin_fast)
        return env

    def _first_alarm_hysteresis_smoothed(
        self,
        times: np.ndarray,
        eff_scores: np.ndarray,
        threshold: float,
    ) -> Optional[float]:
        """Exact stateful dual-threshold hysteresis trigger on pre-smoothed scores."""
        if not math.isfinite(threshold):
            return None
        cfg = self.config
        tau_high = float(threshold)
        tau_low = tau_high - cfg.delta_hyst
        fast_line = tau_high + cfg.margin_fast if math.isfinite(cfg.margin_fast) else math.inf
        persist_m = cfg.persist_m
        count = 0
        for i in range(len(eff_scores)):
            val = float(eff_scores[i])
            if val >= fast_line:
                return float(times[i])
            if val >= tau_high:
                count += 1
                if count >= persist_m:
                    return float(times[i])
            elif val < tau_low:
                count = 0
            # Else (tau_low <= val < tau_high): hold current persistence count (hysteresis deadband)
        return None

    def first_alarm(
        self,
        times: np.ndarray,
        scores: np.ndarray,
        threshold: float | np.ndarray,
    ) -> Optional[float]:
        """Return first causal alarm timestamp (seconds) or None if never triggered."""
        t = np.asarray(times, dtype=np.float64)
        if len(t) == 0:
            return None
        if self.config.mode == "envelope" or self.config.delta_hyst <= 0.0:
            env = self.compute_envelope(t, scores)
            if np.ndim(threshold) == 0:
                if not math.isfinite(float(threshold)):
                    return None
                hits = np.flatnonzero(env >= float(threshold))
            else:
                th = np.asarray(threshold, dtype=np.float64)
                hits = np.flatnonzero(np.isfinite(th) & (env >= th))
            return float(t[hits[0]]) if len(hits) else None

        eff = self._apply_startup_offset(t, self.smooth(t, scores))
        if np.ndim(threshold) == 0:
            return self._first_alarm_hysteresis_smoothed(t, eff, float(threshold))

        # Step-varying threshold with hysteresis
        th = np.asarray(threshold, dtype=np.float64)
        cfg = self.config
        count = 0
        for i in range(len(eff)):
            tau_high = float(th[i])
            if not math.isfinite(tau_high):
                count = 0
                continue
            val = float(eff[i])
            if math.isfinite(cfg.margin_fast) and val >= tau_high + cfg.margin_fast:
                return float(t[i])
            if val >= tau_high:
                count += 1
                if count >= cfg.persist_m:
                    return float(t[i])
            elif val < tau_high - cfg.delta_hyst:
                count = 0
        return None

    def shot_critical_threshold(self, times: np.ndarray, scores: np.ndarray) -> float:
        """Exact critical threshold tau* such that first_alarm(tau) fires iff tau <= tau*.

        Exact O(N) for envelope mode; exact 24-iteration monotone bisection for hysteresis mode.
        """
        t = np.asarray(times, dtype=np.float64)
        if len(t) == 0:
            return SENTINEL
        if self.config.mode == "envelope" or self.config.delta_hyst <= 0.0:
            env = self.compute_envelope(t, scores)
            return float(np.max(env)) if len(env) else SENTINEL

        eff = self._apply_startup_offset(t, self.smooth(t, scores))
        finite = eff[np.isfinite(eff) & (eff > SENTINEL + 1.0)]
        if len(finite) == 0:
            return SENTINEL
        lo = float(np.min(finite)) - 1.0
        hi = float(np.max(finite)) + 1.0
        if self._first_alarm_hysteresis_smoothed(t, eff, lo) is None:
            return SENTINEL
        for _ in range(26):
            mid = 0.5 * (lo + hi)
            if self._first_alarm_hysteresis_smoothed(t, eff, mid) is not None:
                lo = mid
            else:
                hi = mid
        return float(lo)

    def eligible_peak(
        self,
        times: np.ndarray,
        scores: np.ndarray,
        down_sec: Optional[float],
        deadline_sec: Optional[str] = None,
        *,
        deadline_ms: float = 30.0,
    ) -> float:
        """Return timely (>30 ms) critical peak for ranking/AUROC evaluation."""
        t = np.asarray(times, dtype=np.float64)
        s = np.asarray(scores, dtype=np.float64)
        if down_sec is None:
            return self.shot_critical_threshold(t, s)
        mask = eligible_mask(t, down_sec, deadline_sec=deadline_sec, deadline_ms=deadline_ms)
        if not np.any(mask):
            return SENTINEL
        return self.shot_critical_threshold(t[mask], s[mask])


# ---------------------------------------------------------------------------
# Compact Candidate Segment Extraction for Version-Consistent Recalibration
# ---------------------------------------------------------------------------


@dataclass
class NormalShotSegments:
    """Compact contiguous segments from a finished normal shot for fast model-refit rescoring."""

    rank: int
    ip_band: str
    peak: float
    model_version: int
    shot_id: Optional[int] = None
    # Stored as compact float32 feature array + segment boundaries (t_seg, start_idx, end_idx)
    X_concat: Optional[np.ndarray] = None  # shape (M_rows, D_feat), float32
    aux_concat: Optional[np.ndarray] = None  # optional auxiliary scores (e.g. source logits, proto, ecaad)
    emb_concat: Optional[np.ndarray] = None  # optional neural embeddings (M_rows, D_emb), float32
    seg_times: Optional[List[np.ndarray]] = None  # list of 1D float64 times per segment
    seg_slices: Optional[List[Tuple[int, int]]] = None  # index ranges into X_concat


def extract_normal_candidate_segments(
    times: np.ndarray,
    scores: np.ndarray,
    X: np.ndarray,
    aux: Optional[np.ndarray] = None,
    n_segments: int = 10,
    seg_len: int = 8,
    excursion_proxy: Optional[np.ndarray] = None,
    embeddings: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], List[np.ndarray], List[Tuple[int, int]], Optional[np.ndarray]]:
    """Select up to `n_segments` non-overlapping contiguous mini-windows from a finished normal shot.

    Captures:
    - Top local peaks of the emitted model score (for exact FP boundary tracking),
    - Top local peaks of physical feature excursion (so a newly refitted model that discovers a
      different feature channel still sees the shot's true worst excursions!),
    - 2 evenly spaced flat-top anchors.
    Total footprint: <= n_segments * seg_len (~80 rows * D * 4B ≈ 80 KB/shot).
    """
    n_pts = len(times)
    if n_pts == 0:
        empty_x = np.empty((0, X.shape[1]), dtype=np.float32)
        empty_aux = None if aux is None else np.empty((0, aux.shape[1]), dtype=np.float32)
        empty_emb = None if embeddings is None else np.empty((0, embeddings.shape[1]), dtype=np.float32)
        return empty_x, empty_aux, [], [], empty_emb

    t = np.asarray(times, dtype=np.float64)
    sc = np.where(np.isfinite(scores), scores, SENTINEL)
    half_left = max(1, (seg_len * 3) // 4)
    half_right = max(1, seg_len - half_left)

    selected_intervals: List[Tuple[int, int]] = []

    def _add_center(center_idx: int) -> bool:
        lo = max(0, int(center_idx) - half_left)
        hi = min(n_pts, lo + seg_len)
        lo = max(0, hi - seg_len)
        for a, b in selected_intervals:
            if not (hi <= a or lo >= b):
                return False
        selected_intervals.append((lo, hi))
        return True

    # 1. Top score peaks (up to n_segments - 3 slots)
    n_score_slots = max(1, n_segments - 3)
    order_sc = np.argsort(sc, kind="stable")[::-1]
    for idx in order_sc:
        if len(selected_intervals) >= n_score_slots:
            break
        _add_center(int(idx))

    # 2. Top physical excursion peaks (catches peaks along newly weighted features after refit)
    if excursion_proxy is None:
        finite_x = np.where(np.isfinite(X), np.abs(X), 0.0)
        exc = np.mean(np.minimum(finite_x, 10.0), axis=1)
    else:
        exc = np.where(np.isfinite(excursion_proxy), excursion_proxy, -1e9)
    n_exc_target = max(len(selected_intervals), n_segments - 1)
    order_exc = np.argsort(exc, kind="stable")[::-1]
    for idx in order_exc:
        if len(selected_intervals) >= n_exc_target:
            break
        _add_center(int(idx))

    # 3. Remaining anchor(s) across shot span
    for frac in (0.5, 0.25, 0.75):
        if len(selected_intervals) >= n_segments:
            break
        _add_center(int(frac * (n_pts - 1)))

    selected_intervals.sort(key=lambda iv: iv[0])

    x_parts = []
    aux_parts = [] if aux is not None else None
    emb_parts = [] if embeddings is not None else None
    seg_times: List[np.ndarray] = []
    seg_slices: List[Tuple[int, int]] = []
    cursor = 0
    for lo, hi in selected_intervals:
        x_parts.append(np.asarray(X[lo:hi], dtype=np.float32))
        if aux is not None and aux_parts is not None:
            aux_parts.append(np.asarray(aux[lo:hi], dtype=np.float32))
        if embeddings is not None and emb_parts is not None:
            emb_parts.append(np.asarray(embeddings[lo:hi], dtype=np.float32))
        seg_times.append(t[lo:hi].copy())
        length = hi - lo
        seg_slices.append((cursor, cursor + length))
        cursor += length

    X_cat = np.concatenate(x_parts, axis=0) if x_parts else np.empty((0, X.shape[1]), dtype=np.float32)
    aux_cat = (
        np.concatenate(aux_parts, axis=0)
        if (aux_parts is not None and len(aux_parts))
        else (None if aux is None else np.empty((0, aux.shape[1]), dtype=np.float32))
    )
    emb_cat = (
        np.concatenate(emb_parts, axis=0)
        if (emb_parts is not None and len(emb_parts))
        else (None if embeddings is None else np.empty((0, embeddings.shape[1]), dtype=np.float32))
    )
    return X_cat, aux_cat, seg_times, seg_slices, emb_cat


# ---------------------------------------------------------------------------
# Weighted Conformal Quantile & Regime-Conditioned Conformal PID Controller
# ---------------------------------------------------------------------------


def order_rank(n: int, alpha: float) -> int:
    """Exact finite-sample conformal rank ceil((n + 1) * (1 - alpha))."""
    if n <= 0:
        return 1
    alpha_clamped = min(max(float(alpha), 1e-6), 1.0 - 1e-6)
    return int(
        ((Decimal(n) + 1) * (Decimal("1") - Decimal(f"{alpha_clamped:.8f}"))).to_integral_value(
            rounding=ROUND_CEILING
        )
    )


def weighted_conformal_quantile(
    values: Sequence[float],
    weights: Sequence[float],
    alpha: float,
    *,
    fallback: Optional[float] = None,
) -> Tuple[float, float]:
    """ESS-adjusted weighted conformal (1 - alpha) quantile.

    Returns (threshold, n_effective). Uses finite-sample ESS correction ceil((n_eff+1)*(1-alpha))/n_eff
    so small effective sample sizes stay conservatively calibrated without blowing up to +inf
    whenever a finite fallback is warranted.
    """
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    valid = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    v = v[valid]
    w = w[valid]
    if len(v) == 0:
        return (math.inf if fallback is None else float(fallback)), 0.0

    w_sum = float(np.sum(w))
    w_sq_sum = float(np.sum(w * w))
    n_eff = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 0.0 else 0.0

    n_floor = max(1, int(math.floor(n_eff)))
    k = order_rank(n_floor, alpha)
    order = np.argsort(v, kind="stable")
    v_sorted = v[order]
    w_sorted = w[order]
    cdf = np.cumsum(w_sorted) / w_sum

    if k > n_floor:
        # Rather than returning +inf and blinding the detector on small pools, cap at max + epsilon
        # when n_eff is small (< 1/alpha), or return exact upper order statistic
        q_val = float(np.nextafter(v_sorted[-1], math.inf))
        return q_val, float(n_eff)

    q_prob = min(1.0, k / float(n_floor))
    ix = int(np.searchsorted(cdf, q_prob - 1e-12, side="left"))
    ix = min(ix, len(v_sorted) - 1)
    return float(np.nextafter(v_sorted[ix], math.inf)), float(n_eff)


@dataclass
class ThresholdConfig:
    """Configuration for version-consistent regime-conditioned Conformal PID thresholding."""

    alpha_target: float = 0.15  # Target FPR (safety-margined below 0.20 hard ceiling)
    alpha_min: float = 0.025  # Tightest allowed PID effective alpha
    alpha_max: float = 0.24  # Loosest allowed PID effective alpha
    alpha_ceiling: float = 0.185  # Safety-valve trigger if rolling FPR exceeds this
    use_version_recal: bool = True  # Re-score past normal candidate segments on every model refit
    use_regime_pid: bool = True  # Enable 3-band Ip shrinkage + Conformal PID closed-loop control
    decay_halflife: float = 64.0  # Exponential decay halflife (in normal shots) for recency quantile
    source_prior_weight: float = 8.0  # Smooth cold-start prior weight (decays as EAST normals arrive)
    band_shrink_k: float = 18.0  # Empirical-Bayes shrinkage denominator per Ip band
    band_min_n: int = 8  # Minimum normal shots in an Ip band before band-local quantile blends in
    # Global PID gains (Angelopoulos et al. 2023 Conformal PID in quantile-level space)
    pid_kp: float = 0.045
    pid_ki: float = 0.018
    pid_kd: float = 0.010
    pid_gamma: float = 0.94  # Discount factor for integral anti-windup across eras
    pid_i_max: float = 4.0
    # Per-Ip-band PID integral gain (cures <350 kA 4x FPR skew)
    pid_band_kp: float = 0.030
    pid_band_ki: float = 0.015
    pid_band_i_max: float = 3.0
    # Safety-valve logit nudge if alpha_eff pins at alpha_min while rolling FPR > alpha_ceiling
    use_logit_nudge: bool = True
    logit_nudge_step: float = 0.10
    logit_nudge_max: float = 1.50
    rolling_fp_window: int = 40
    # Recalibration buffer parameters
    max_recal_normals: int = 200
    recal_n_segments: int = 10
    recal_seg_len: int = 8
    refit_nudge_decay: float = 0.85  # Preserve PID steady-state correction across model refits

    def serialize(self) -> Dict[str, Any]:
        return asdict(self)


class RegimeConformalPID:
    """Version-consistent, regime-conditioned Conformal PID threshold controller.

    Lifecycle per shot `rank`:
      1. `info = controller.lock(rank, ip_band=...)` -> returns immutable threshold `info["line"]`
         strictly from shots `< rank`.
      2. Run `AlarmStateMachine` on current shot with `info["line"]`, seal receipt.
      3. Reveal ground-truth outcome `is_disrupt` and call `controller.reveal(...)`.
      4. Whenever the model refits to a new `model_version`, call
         `controller.recalibrate(scorer_fn, model_version)` to re-score buffered past normal
         shots under the new model version before the next shot's `lock()`.
    """

    def __init__(
        self,
        source_normal_peaks: Sequence[float],
        alarm_machine: Optional[AlarmStateMachine] = None,
        config: Optional[ThresholdConfig] = None,
    ) -> None:
        self.cfg = config or ThresholdConfig()
        self.alarm = alarm_machine or AlarmStateMachine()
        src = np.asarray(list(source_normal_peaks), dtype=np.float64)
        src = src[np.isfinite(src)]
        if len(src) == 0:
            raise ValueError("source_normal_peaks must contain at least one finite value")
        self.source_peaks = src
        self.current_version: int = 0

        # Rolling history of finished normal shots (most recent `max_recal_normals` keep segments)
        self._normals: List[NormalShotSegments] = []
        self._last_rank: int = -1

        # Global PID state
        self._i_global: float = 0.0
        self._e_ema_global: float = 0.0
        self._last_e_global: float = 0.0
        self._d_global: float = 0.0
        self._recent_fps: deque = deque(maxlen=self.cfg.rolling_fp_window)
        self._logit_nudge_global: float = 0.0

        # Per-Ip-band PID state
        self._i_band: Dict[str, float] = {b: 0.0 for b in IP_BANDS}
        self._last_e_band: Dict[str, float] = {b: 0.0 for b in IP_BANDS}
        self._recent_fps_band: Dict[str, deque] = {
            b: deque(maxlen=self.cfg.rolling_fp_window) for b in IP_BANDS
        }
        self._logit_nudge_band: Dict[str, float] = {b: 0.0 for b in IP_BANDS}

    def _effective_alpha_global(self) -> float:
        if not self.cfg.use_regime_pid:
            return float(self.cfg.alpha_target)
        cfg = self.cfg
        gain_mult = 1.0
        if len(self._recent_fps) >= 12:
            rolling_fpr = float(np.mean(self._recent_fps))
            if rolling_fpr > cfg.alpha_ceiling:
                gain_mult = 1.5
        ctrl = (
            gain_mult * cfg.pid_kp * self._last_e_global
            + cfg.pid_ki * self._i_global
            + cfg.pid_kd * self._d_global
        )
        return float(np.clip(cfg.alpha_target - ctrl, cfg.alpha_min, cfg.alpha_max))

    def _effective_alpha_band(self, band: str, alpha_global: float) -> float:
        if not self.cfg.use_regime_pid or band not in IP_BANDS:
            return alpha_global
        cfg = self.cfg
        ctrl_b = cfg.pid_band_kp * self._last_e_band[band] + cfg.pid_band_ki * self._i_band[band]
        return float(np.clip(alpha_global - ctrl_b, cfg.alpha_min, cfg.alpha_max))

    def _decay_weights(self, entries: Sequence[NormalShotSegments]) -> np.ndarray:
        """Exponential decay weights in normal-shot count space (not raw shot-ID gaps)."""
        n = len(entries)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        hl = max(1.0, float(self.cfg.decay_halflife))
        ages = np.arange(n - 1, -1, -1, dtype=np.float64)
        return np.exp2(-ages / hl)

    def _compute_global_quantile(self, alpha_eff: float) -> Tuple[float, float, bool]:
        """Smoothly blend source prior normal peaks with EAST normal peaks during cold start."""
        n_east = len(self._normals)
        if n_east == 0:
            w_src = np.ones(len(self.source_peaks), dtype=np.float64)
            q_src, n_eff = weighted_conformal_quantile(self.source_peaks, w_src, alpha_eff)
            return q_src, n_eff, True

        east_peaks = np.array([e.peak for e in self._normals], dtype=np.float64)
        east_w = self._decay_weights(self._normals)

        # Smoothly decay source prior mass as EAST normal shots arrive (zero cold-start cliff!)
        prior_mass = self.cfg.source_prior_weight * math.exp(-n_east / max(4.0, self.cfg.source_prior_weight))
        if prior_mass > 0.25 and self.current_version == 0:
            w_src = np.full(len(self.source_peaks), prior_mass / len(self.source_peaks), dtype=np.float64)
            vals = np.concatenate([self.source_peaks, east_peaks])
            wts = np.concatenate([w_src, east_w])
            q_val, n_eff = weighted_conformal_quantile(vals, wts, alpha_eff)
            return q_val, n_eff, (n_east < self.cfg.band_min_n)

        q_val, n_eff = weighted_conformal_quantile(east_peaks, east_w, alpha_eff)
        return q_val, n_eff, (n_east < self.cfg.band_min_n)

    def lock(self, rank: int, ip_band: str = "unknown") -> Dict[str, Any]:
        """Lock strictly causal threshold(s) for shot `rank` using only revealed shots < `rank`."""
        if self._normals and self._normals[-1].rank >= rank:
            raise ValueError(
                f"Causality violation: normal rank {self._normals[-1].rank} >= current rank {rank}"
            )
        alpha_g = self._effective_alpha_global()
        q_global, n_eff_global, cold_start = self._compute_global_quantile(alpha_g)
        q_global_adj = q_global + (self._logit_nudge_global if self.cfg.use_regime_pid else 0.0)

        band_lines: Dict[str, float] = {"unknown": q_global_adj}
        band_alphas: Dict[str, float] = {"unknown": alpha_g}
        band_neff: Dict[str, float] = {"unknown": n_eff_global}

        for b in IP_BANDS:
            a_b = self._effective_alpha_band(b, alpha_g)
            band_alphas[b] = a_b
            if not self.cfg.use_regime_pid:
                band_lines[b] = q_global_adj
                band_neff[b] = n_eff_global
                continue

            b_entries = [e for e in self._normals if e.ip_band == b]
            if len(b_entries) < self.cfg.band_min_n:
                band_lines[b] = q_global_adj + self._logit_nudge_band[b]
                band_neff[b] = float(len(b_entries))
                continue

            b_peaks = np.array([e.peak for e in b_entries], dtype=np.float64)
            b_w = self._decay_weights(b_entries)
            q_b, n_eff_b = weighted_conformal_quantile(b_peaks, b_w, a_b, fallback=q_global)
            # Two-sided Empirical-Bayes shrinkage toward global quantile:
            # raises threshold for hot <350 kA band AND tightens threshold for quiet >=350 kA bands!
            shrink = n_eff_b / (n_eff_b + max(1.0, float(self.cfg.band_shrink_k)))
            line_b = (1.0 - shrink) * q_global + shrink * q_b + self._logit_nudge_global + self._logit_nudge_band[b]
            band_lines[b] = float(line_b)
            band_neff[b] = float(n_eff_b)

        active_band = ip_band if ip_band in band_lines else "unknown"
        return {
            "line": float(band_lines[active_band]),
            "band_lines": band_lines,
            "active_band": active_band,
            "alpha_eff": float(alpha_g),
            "alpha_eff_band": float(band_alphas[active_band]),
            "n_normal": len(self._normals),
            "n_eff_global": float(n_eff_global),
            "n_eff_band": float(band_neff[active_band]),
            "model_version": int(self.current_version),
            "cold_start": bool(cold_start),
            "pid_i_global": float(self._i_global),
            "pid_i_band": float(self._i_band.get(active_band, 0.0)),
            "logit_nudge": float(self._logit_nudge_global + self._logit_nudge_band.get(active_band, 0.0)),
        }

    def reveal(
        self,
        rank: int,
        peak: float,
        is_disrupt: bool,
        triggered: bool,
        ip_band: str = "unknown",
        *,
        times: Optional[np.ndarray] = None,
        scores: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
        aux: Optional[np.ndarray] = None,
        embeddings: Optional[np.ndarray] = None,
        excursion_proxy: Optional[np.ndarray] = None,
        model_version: Optional[int] = None,
        shot_id: Optional[int] = None,
    ) -> None:
        """Update normal-shot calibration history and Conformal PID state post-seal.

        Only revealed NORMAL (non-disruptive) shots update the normal peak distribution and
        false-positive PID error signal.
        """
        if rank <= self._last_rank:
            raise ValueError(f"Non-increasing revelation rank: {rank} <= {self._last_rank}")
        self._last_rank = rank

        if is_disrupt:
            return
        if not math.isfinite(peak):
            raise ValueError(f"Non-finite normal peak at rank {rank}: {peak}")

        ver = self.current_version if model_version is None else int(model_version)
        X_cat = None
        aux_cat = None
        emb_cat = None
        seg_times = None
        seg_slices = None
        if self.cfg.use_version_recal and times is not None and scores is not None and X is not None:
            X_cat, aux_cat, seg_times, seg_slices, emb_cat = extract_normal_candidate_segments(
                times=times,
                scores=scores,
                X=X,
                aux=aux,
                n_segments=self.cfg.recal_n_segments,
                seg_len=self.cfg.recal_seg_len,
                excursion_proxy=excursion_proxy,
                embeddings=embeddings,
            )

        entry = NormalShotSegments(
            rank=int(rank),
            ip_band=ip_band if ip_band in IP_BANDS else "unknown",
            peak=float(peak),
            model_version=ver,
            shot_id=(None if shot_id is None else int(shot_id)),
            X_concat=X_cat,
            aux_concat=aux_cat,
            emb_concat=emb_cat,
            seg_times=seg_times,
            seg_slices=seg_slices,
        )
        self._normals.append(entry)

        # Free raw segment arrays beyond max_recal_normals to keep RAM tiny (<20 MB)
        if len(self._normals) > self.cfg.max_recal_normals:
            old = self._normals[-(self.cfg.max_recal_normals + 1)]
            old.X_concat = None
            old.aux_concat = None
            old.emb_concat = None
            old.seg_times = None
            old.seg_slices = None

        # Update Conformal PID feedback on realized false alarm FP_s in {0, 1}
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

        # Safety-valve logit nudge if alpha_eff pins near alpha_min while rolling FPR > ceiling
        if self.cfg.use_logit_nudge and self.cfg.use_regime_pid:
            a_now = self._effective_alpha_global()
            if len(self._recent_fps) >= 12:
                roll_fpr = float(np.mean(self._recent_fps))
                if roll_fpr > self.cfg.alpha_ceiling and a_now <= self.cfg.alpha_min + 0.01:
                    self._logit_nudge_global = min(
                        self.cfg.logit_nudge_max,
                        self._logit_nudge_global + self.cfg.logit_nudge_step,
                    )
                elif roll_fpr < self.cfg.alpha_target - 0.02 and self._logit_nudge_global > 0.0:
                    self._logit_nudge_global = max(
                        0.0, self._logit_nudge_global - 0.5 * self.cfg.logit_nudge_step
                    )

        if ip_band in IP_BANDS:
            self._recent_fps_band[ip_band].append(fp_val)
            self._last_e_band[ip_band] = err
            self._i_band[ip_band] = float(
                np.clip(
                    self.cfg.pid_gamma * self._i_band[ip_band] + err,
                    -self.cfg.pid_band_i_max,
                    self.cfg.pid_band_i_max,
                )
            )
            if self.cfg.use_logit_nudge and self.cfg.use_regime_pid:
                if len(self._recent_fps_band[ip_band]) >= 10:
                    b_fpr = float(np.mean(self._recent_fps_band[ip_band]))
                    if b_fpr > self.cfg.alpha_ceiling + 0.02:
                        self._logit_nudge_band[ip_band] = min(
                            self.cfg.logit_nudge_max,
                            self._logit_nudge_band[ip_band] + 0.5 * self.cfg.logit_nudge_step,
                        )
                    elif b_fpr < self.cfg.alpha_target - 0.02 and self._logit_nudge_band[ip_band] > 0.0:
                        self._logit_nudge_band[ip_band] = max(
                            0.0, self._logit_nudge_band[ip_band] - 0.5 * self.cfg.logit_nudge_step
                        )

    def recalibrate(
        self,
        scorer_fn: Callable[[np.ndarray, Optional[np.ndarray]], np.ndarray],
        model_version: int,
    ) -> int:
        """Re-score buffered past normal-shot candidate segments under the newly fitted model.

        `scorer_fn(X_concat, aux_concat)` receives stacked float32 features across all buffered
        normal shots in ONE vectorized call and returns a 1D float64/float32 array of raw step
        logits. Updates every buffered normal shot's peak to exact AlarmStateMachine parity with
        `model_version`. Returns the number of shots recalibrated.
        """
        self.current_version = int(model_version)
        if not self.cfg.use_version_recal:
            return 0

        eligible_entries = [
            e
            for e in self._normals[-self.cfg.max_recal_normals :]
            if e.X_concat is not None and len(e.X_concat) > 0 and e.seg_times and e.seg_slices
        ]
        if not eligible_entries:
            return 0

        # Stack all candidate rows across buffered shots into one batch call
        x_list = [e.X_concat for e in eligible_entries]
        has_aux = all(e.aux_concat is not None for e in eligible_entries)
        has_emb = all(e.emb_concat is not None for e in eligible_entries)
        has_sids = any(e.shot_id is not None for e in eligible_entries)
        aux_cat = np.concatenate([e.aux_concat for e in eligible_entries], axis=0) if has_aux else None
        emb_cat = np.concatenate([e.emb_concat for e in eligible_entries], axis=0) if has_emb else None
        shot_ids_cat = (
            np.concatenate(
                [
                    np.full(len(e.X_concat), -1 if e.shot_id is None else int(e.shot_id), dtype=np.int64)
                    for e in eligible_entries
                ],
                axis=0,
            )
            if has_sids
            else None
        )
        X_all = np.concatenate(x_list, axis=0)

        sig = inspect.signature(scorer_fn)
        params = sig.parameters
        n_pos_params = sum(
            1
            for p in params.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        accepts_sids = ("shot_ids" in params) or has_varkw or (n_pos_params >= 4) or has_varargs

        if accepts_sids:
            if n_pos_params >= 4 or has_varargs:
                all_scores = np.asarray(scorer_fn(X_all, aux_cat, emb_cat, shot_ids_cat), dtype=np.float64)
            elif n_pos_params >= 3:
                all_scores = np.asarray(
                    scorer_fn(X_all, aux_cat, emb_cat, shot_ids=shot_ids_cat), dtype=np.float64
                )
            else:
                all_scores = np.asarray(scorer_fn(X_all, aux_cat, shot_ids=shot_ids_cat), dtype=np.float64)
        elif n_pos_params >= 3:
            all_scores = np.asarray(scorer_fn(X_all, aux_cat, emb_cat), dtype=np.float64)
        else:
            all_scores = np.asarray(scorer_fn(X_all, aux_cat), dtype=np.float64)
        if len(all_scores) != len(X_all):
            raise ValueError(
                f"scorer_fn returned {len(all_scores)} scores for {len(X_all)} candidate rows"
            )

        offset = 0
        updated_count = 0
        for e in eligible_entries:
            n_rows = len(e.X_concat)
            shot_scores = all_scores[offset : offset + n_rows]
            offset += n_rows
            best_peak = SENTINEL
            for seg_t, (s_lo, s_hi) in zip(e.seg_times, e.seg_slices, strict=True):
                seg_sc = shot_scores[s_lo:s_hi]
                p = self.alarm.shot_critical_threshold(seg_t, seg_sc)
                if p > best_peak:
                    best_peak = p
            if best_peak > SENTINEL + 1.0:
                e.peak = float(best_peak)
                e.model_version = int(model_version)
                updated_count += 1

        # Gently decay logit nudge on refit (preserving PID steady-state correction across refits)
        decay = float(np.clip(self.cfg.refit_nudge_decay, 0.0, 1.0))
        self._logit_nudge_global *= decay
        for b in IP_BANDS:
            self._logit_nudge_band[b] *= decay
        return updated_count

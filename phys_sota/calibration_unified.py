"""Zero-time-reversal causal prequential calibrator & block-bootstrap statistics (`PhysTT-WM-Unified`).

Implements Clause D of the 6-party consensus:
  1. STRICTLY FORBIDS historical K-Fold OOF recalibration (`FORBIDS_HISTORICAL_KFOLD_OOF = True`),
     eliminating intra-fold future-predicting-past leakage and single-fold vs ensemble variance shift.
  2. Zero-hyperparameter adaptive causal tail-block split:
       - Refit allowed only once revealed normal shots `N_<k >= 3 * ceil(1 / alpha_target)`
         (21 normal shots at `alpha_target = 0.15`; earlier shots stay on `v0` prequential).
       - Isolates the most recent `n_cal = min(N_<k // 3, W // 2)` revealed normal shots as a
         contiguous tail block `[k - B_k, k)` completely excluded from fitting and model selection.
       - Fits & freezes the candidate version strictly on `< k - B_k`, then replays the EXACT
         deployed model (full-shot, untruncated) on `[k - B_k, k)` to prefill a fresh same-version
         calibration pool; subsequent resolved normal shots append prequentially up to window `W`.
  3. 6-stratum zero-free-parameter Method-of-Moments (MoM) hierarchical Empirical-Bayes shrinkage
     `(ip_band x fault_any) -> ip_band -> global` finite-sample upper-rank thresholding
     (`3 ip_band x 2 fault_any = 6 strata`, updated causally per timestep from `t=0`).
  4. Single-step leak-free Dual ACI (`alpha_{t+1} = clip(alpha_t + gamma*(alpha - FP_t), a_min, a_max)`),
     updated strictly in arrival order of resolved normal shots. Only 2 calibration hyperparameters
     `(W, gamma)` are locked on the source domain.
  5. Whole-shot stratum-crossing alarm contract: any frame `t` where `score[t] >= tau_t(stratum[t])`
     triggers a single shot-level alarm (no reset on stratum switch; counted honestly as FP on safe shots).
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

FORBIDS_HISTORICAL_KFOLD_OOF: bool = True
N_STRATA: int = 6
N_BANDS: int = 3


@dataclass(frozen=True)
class UnifiedCalibratorConfig:
    """Minimal calibration config: only `(window_w, aci_gamma)` are source-locked degrees of freedom."""

    alpha_target: float = 0.15
    window_w: int = 128
    aci_gamma: float = 0.025
    alpha_min: float = 0.03
    alpha_max: float = 0.30
    source_fallback_threshold: float = 0.0
    min_stratum_samples: int = 6
    persistence_steps: int = 1

    def __post_init__(self) -> None:
        if not (0.01 <= self.alpha_target <= 0.50):
            raise ValueError(f"alpha_target out of bounds: {self.alpha_target}")
        if int(self.window_w) < 12:
            raise ValueError(f"window_w must be >= 12, got {self.window_w}")
        if not (0.0 <= self.aci_gamma <= 0.25):
            raise ValueError(f"aci_gamma out of bounds: {self.aci_gamma}")
        if int(self.persistence_steps) < 1:
            raise ValueError("persistence_steps must be >= 1")


@dataclass
class ShotAlarmDecision:
    """Strictly causal shot-level alarm decision produced before label reveal."""

    alarmed: bool
    alarm_idx: int | None
    alarm_time: float | None
    threshold_at_alarm: float
    threshold_seq_median: float
    timely_peak_all: float
    margin_peak_all: float
    dominant_stratum: int
    stratum_fallback_used: bool
    alpha_eff_used: float
    pool_size_global: int
    pool_size_stratum: int


def min_normals_for_refit(alpha_target: float) -> int:
    """Zero-hyperparameter minimum resolved normal shots `3 * ceil(1 / alpha)` before refit."""
    return 3 * math.ceil(1.0 / max(float(alpha_target), 1e-3))


def compute_adaptive_tail_block_split(
    is_disrupt_seq: Sequence[bool],
    *,
    alpha_target: float,
    window_w: int,
) -> tuple[bool, int, int]:
    """Zero-free-parameter split of revealed history `< k` into `(fit_end_idx, n_cal_normals)`.

    Guarantees:
      - Returns `(False, 0, 0)` if revealed normal shots `< 3 * ceil(1 / alpha_target)` so the
        engine stays on the previous/`v0` version with zero empty-pool thrashing.
      - Otherwise isolates the contiguous tail `[fit_end_idx, k)` containing exactly
        `n_cal = min(n_normals // 3, window_w // 2)` resolved normal shots, leaving `>= 2/3`
        of revealed normal shots strictly inside `< fit_end_idx` for fitting.
    """
    flags = [bool(x) for x in is_disrupt_seq]
    normal_indices = [i for i, d in enumerate(flags) if not d]
    n_norm = len(normal_indices)
    min_req = min_normals_for_refit(alpha_target)
    if n_norm < min_req:
        return False, 0, 0
    n_cal = min(n_norm // 3, max(1, int(window_w) // 2))
    n_cal = max(n_cal, math.ceil(1.0 / max(float(alpha_target), 1e-3)))
    if n_cal >= n_norm:
        return False, 0, 0
    # Contiguous tail starts at the first of the last `n_cal` normal shots.
    fit_end_idx = int(normal_indices[-n_cal])
    if fit_end_idx <= 0:
        return False, 0, 0
    return True, fit_end_idx, int(n_cal)


def causal_persist_envelope(scores: np.ndarray, persistence_steps: int) -> np.ndarray:
    """Strictly causal running minimum over `persistence_steps` (`<= t` only; exact anti-glitch envelope)."""
    sc = np.asarray(scores, dtype=np.float64)
    p = max(1, int(persistence_steps))
    n = len(sc)
    if p <= 1 or n <= 1:
        return sc
    env = sc.copy()
    for lag in range(1, p):
        shifted = np.empty_like(sc)
        shifted[:lag] = sc[0]
        shifted[lag:] = sc[:-lag]
        env = np.minimum(env, shifted)
    return env


def finite_sample_upper_rank_quantile(scores: Sequence[float] | np.ndarray, alpha_eff: float) -> float:
    """Exact finite-sample conformal upper-rank threshold: `ceil((1 - alpha) * (n + 1)) / n`."""
    arr = np.asarray(scores, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return float("nan")
    a = float(np.clip(alpha_eff, 1e-4, 0.9999))
    rank = math.ceil((1.0 - a) * float(n + 1))
    if rank <= 1:
        return float(np.min(arr))
    if rank >= n:
        return float(np.max(arr))
    part = np.partition(arr, rank - 1)
    return float(part[rank - 1])


def _mom_eb_shrinkage_weight(
    group_scores: np.ndarray,
    parent_scores: np.ndarray,
    group_list_all: list[np.ndarray],
) -> float:
    """Zero-free-parameter Method-of-Moments (MoM) Empirical-Bayes shrinkage weight in `[0, 1]`.

    Estimates within-group variance `sigma_w^2` and between-group mean variance `tau_b^2`
    directly from the current same-version pool:
      `w_g = n_g * tau_b^2 / (n_g * tau_b^2 + sigma_w^2)`
    Requires zero hand-tuned shrinkage strength `k`. Smoothly approaches `0` when `n_g` is small
    or between-group separation is negligible, and approaches `1` when `n_g` is large with genuine
    regime offset.
    """
    n_g = int(group_scores.size)
    if n_g < 2 or int(parent_scores.size) < 4:
        return 0.0

    # Pool within-group sample variance across populated sibling groups (size >= 2)
    ss_within = 0.0
    df_within = 0
    means: list[float] = []
    counts: list[int] = []
    for arr in group_list_all:
        m = int(arr.size)
        if m >= 2:
            mu = float(np.mean(arr))
            ss_within += float(np.sum((arr - mu) ** 2))
            df_within += m - 1
            means.append(mu)
            counts.append(m)
    if df_within <= 0:
        return 0.0
    sigma_w2 = max(ss_within / float(df_within), 1e-6)

    # Estimate between-group variance tau_b^2 using DerSimonian-Laird / one-way ANOVA MoM
    if len(means) >= 2:
        cnt_arr = np.asarray(counts, dtype=np.float64)
        mu_arr = np.asarray(means, dtype=np.float64)
        grand_mu = float(np.sum(cnt_arr * mu_arr) / np.sum(cnt_arr))
        ss_between = float(np.sum(cnt_arr * (mu_arr - grand_mu) ** 2))
        k_grp = float(len(means))
        ms_between = ss_between / max(k_grp - 1.0, 1.0)
        n_tot = float(np.sum(cnt_arr))
        n0 = (n_tot - float(np.sum(cnt_arr ** 2)) / max(n_tot, 1.0)) / max(k_grp - 1.0, 1.0)
        tau_b2 = max((ms_between - sigma_w2) / max(n0, 1.0), 0.0)
    else:
        # Single populated group vs parent mean: use excess squared shift over sampling variance
        mu_g = float(np.mean(group_scores))
        mu_p = float(np.mean(parent_scores))
        tau_b2 = max((mu_g - mu_p) ** 2 - sigma_w2 / float(n_g), 0.0)

    if tau_b2 <= 1e-12:
        return 0.0
    return float((float(n_g) * tau_b2) / (float(n_g) * tau_b2 + sigma_w2))


class UnifiedTailPrequentialCalibrator:
    """Same-version tail-block prequential calibrator with 6-stratum MoM shrinkage & Dual ACI.

    Strict invariants:
      - NEVER accepts K-Fold OOF scores; every score in the pool comes from forward evaluation
        of the EXACT currently deployed model version on strictly past resolved normal shots.
      - Rebuilds the same-version pool completely on every model version change from the
        isolated contiguous tail block `[k - B_k, k)`.
      - Updates `alpha_eff` strictly when a resolved normal shot label arrives.
    """

    forbids_historical_kfold_oof: bool = FORBIDS_HISTORICAL_KFOLD_OOF

    def __init__(self, cfg: UnifiedCalibratorConfig) -> None:
        self.cfg = cfg
        self._version: int = 0
        self._alpha_eff: float = float(cfg.alpha_target)
        self._source_fallback: float = float(cfg.source_fallback_threshold)
        self._global_pool: deque[tuple[float, int]] = deque(maxlen=int(cfg.window_w))
        self._stratum_pools: list[deque[float]] = [deque(maxlen=int(cfg.window_w)) for _ in range(N_STRATA)]
        self._band_pools: list[deque[float]] = [deque(maxlen=int(cfg.window_w)) for _ in range(N_BANDS)]

        # Telemetry counters
        self.n_normal_updates: int = 0
        self.n_version_rebuilds: int = 0
        self.n_shots_scored: int = 0
        self.n_fallback_shots: int = 0
        self.stratum_shot_counts: list[int] = [0] * N_STRATA
        self.stratum_fallback_counts: list[int] = [0] * N_STRATA

    @property
    def version(self) -> int:
        return self._version

    @property
    def alpha_eff(self) -> float:
        return self._alpha_eff

    def set_source_fallback(self, thr: float) -> None:
        if np.isfinite(thr):
            self._source_fallback = float(thr)

    def persistent_peak(self, scores: np.ndarray) -> float:
        """Exact persistent-envelope shot peak matching `evaluate_shot` alarm semantics."""
        sc = np.asarray(scores, dtype=np.float64)
        if len(sc) == 0:
            return float("-inf")
        env = causal_persist_envelope(sc, int(self.cfg.persistence_steps))
        return float(np.max(env))

    def _clear_pools(self) -> None:
        self._global_pool.clear()
        for q in self._stratum_pools:
            q.clear()
        for q in self._band_pools:
            q.clear()

    def _append_normal_peak(self, peak_score: float, stratum_id: int) -> None:
        if not np.isfinite(peak_score):
            return
        s = int(np.clip(stratum_id, 0, N_STRATA - 1))
        b = s // 2
        val = float(peak_score)
        self._global_pool.append((val, s))
        self._stratum_pools[s].append(val)
        self._band_pools[b].append(val)

    def reset_for_new_version(
        self,
        new_version: int,
        tail_normal_peaks: Sequence[float],
        tail_normal_strata: Sequence[int],
        *,
        is_kfold_oof: bool = False,
    ) -> int:
        """Rebuild same-version pool strictly from isolated tail-block `[k-B_k, k)` replays."""
        if is_kfold_oof:
            raise ValueError(
                "Clause D violation: historical K-Fold OOF scores are strictly forbidden in "
                "UnifiedTailPrequentialCalibrator. Supply exact deployed-model tail-block replays."
            )
        if len(tail_normal_peaks) != len(tail_normal_strata):
            raise ValueError("tail_normal_peaks and tail_normal_strata must have equal length")

        self._version = int(new_version)
        self._clear_pools()
        # Keep only up to window_w most recent tail-block normal shots (preserving time order)
        start = max(0, len(tail_normal_peaks) - int(self.cfg.window_w))
        count = 0
        for sc, st in zip(tail_normal_peaks[start:], tail_normal_strata[start:]):
            if np.isfinite(sc):
                self._append_normal_peak(float(sc), int(st))
                count += 1
        self.n_version_rebuilds += 1
        return count

    def threshold_for_stratum(self, stratum_id: int) -> tuple[float, bool, int]:
        """Compute hierarchical MoM-shrunk upper-rank threshold for stratum `s in {0..5}`.

        Returns `(threshold, fallback_used, stratum_pool_size)`.
        """
        s = int(np.clip(stratum_id, 0, N_STRATA - 1))
        b = s // 2
        g_arr = np.asarray([x[0] for x in self._global_pool], dtype=np.float64)
        n_g = int(g_arr.size)
        min_req = max(2, int(self.cfg.min_stratum_samples))
        s_arr = np.asarray(self._stratum_pools[s], dtype=np.float64)
        n_s = int(s_arr.size)

        if n_g < min_req:
            return float(self._source_fallback), True, n_s

        q_global = finite_sample_upper_rank_quantile(g_arr, self._alpha_eff)
        if not np.isfinite(q_global):
            return float(self._source_fallback), True, n_s

        # Level 1: ip_band -> global MoM EB shrinkage
        b_arr = np.asarray(self._band_pools[b], dtype=np.float64)
        all_bands = [np.asarray(q, dtype=np.float64) for q in self._band_pools]
        if int(b_arr.size) >= min_req:
            q_band_raw = finite_sample_upper_rank_quantile(b_arr, self._alpha_eff)
            w_b = _mom_eb_shrinkage_weight(b_arr, g_arr, all_bands)
            q_band = w_b * q_band_raw + (1.0 - w_b) * q_global
        else:
            q_band = q_global

        # Level 2: (ip_band x fault_any) -> ip_band MoM EB shrinkage
        sibling_strata = [
            np.asarray(self._stratum_pools[2 * b], dtype=np.float64),
            np.asarray(self._stratum_pools[2 * b + 1], dtype=np.float64),
        ]
        if n_s >= min_req:
            q_stratum_raw = finite_sample_upper_rank_quantile(s_arr, self._alpha_eff)
            w_s = _mom_eb_shrinkage_weight(s_arr, b_arr if int(b_arr.size) >= 2 else g_arr, sibling_strata)
            q_final = w_s * q_stratum_raw + (1.0 - w_s) * q_band
            fallback_used = False
        else:
            # Smooth fallback to band (if populated) else global
            q_final = q_band
            fallback_used = True

        return float(q_final), bool(fallback_used), n_s

    def evaluate_shot(
        self,
        scores: np.ndarray,
        times: np.ndarray,
        stratum_seq: np.ndarray,
    ) -> ShotAlarmDecision:
        """Apply strictly causal per-frame stratum threshold to score sequence `(G,)`.

        Whole-shot alarm contract (Clause D): any frame `t` where `scores[t] >= tau(stratum[t])`
        for `persistence_steps` consecutive steps triggers a shot alarm (no reset on stratum switch).
        """
        sc = np.asarray(scores, dtype=np.float64)
        tm = np.asarray(times, dtype=np.float64)
        st = np.asarray(stratum_seq, dtype=np.int64)
        n = len(sc)
        if n == 0:
            thr0, fb0, ns0 = self.threshold_for_stratum(2)
            return ShotAlarmDecision(
                alarmed=False,
                alarm_idx=None,
                alarm_time=None,
                threshold_at_alarm=thr0,
                threshold_seq_median=thr0,
                timely_peak_all=float("-inf"),
                margin_peak_all=float("-inf"),
                dominant_stratum=2,
                stratum_fallback_used=fb0,
                alpha_eff_used=float(self._alpha_eff),
                pool_size_global=len(self._global_pool),
                pool_size_stratum=ns0,
            )

        # Precompute lookup table for all 6 strata once (frozen before shot starts!)
        thr_lut = np.empty(N_STRATA, dtype=np.float64)
        fb_lut = np.zeros(N_STRATA, dtype=bool)
        ns_lut = np.zeros(N_STRATA, dtype=np.int64)
        for s_id in range(N_STRATA):
            t_s, fb_s, ns_s = self.threshold_for_stratum(s_id)
            thr_lut[s_id] = t_s
            fb_lut[s_id] = fb_s
            ns_lut[s_id] = ns_s

        st_clamped = np.clip(st, 0, N_STRATA - 1)
        thr_seq = thr_lut[st_clamped]
        persist = int(self.cfg.persistence_steps)
        env = causal_persist_envelope(sc, persist)
        margins = env - thr_seq

        alarm_idx: int | None = None
        run = 0
        for i in range(n):
            if np.isfinite(sc[i]) and (sc[i] >= thr_seq[i]):
                run += 1
                if run >= persist:
                    alarm_idx = i
                    break
            else:
                run = 0

        # Dominant stratum = mode over prefix/shot (audit summary only; decision used live st[i])
        counts = np.bincount(st_clamped, minlength=N_STRATA)
        dom_s = int(np.argmax(counts))
        fb_used = bool(fb_lut[st_clamped[alarm_idx]] if alarm_idx is not None else fb_lut[dom_s])

        self.n_shots_scored += 1
        self.stratum_shot_counts[dom_s] += 1
        if fb_used:
            self.n_fallback_shots += 1
            self.stratum_fallback_counts[dom_s] += 1

        return ShotAlarmDecision(
            alarmed=(alarm_idx is not None),
            alarm_idx=alarm_idx,
            alarm_time=(float(tm[alarm_idx]) if alarm_idx is not None else None),
            threshold_at_alarm=float(thr_seq[alarm_idx] if alarm_idx is not None else np.median(thr_seq)),
            threshold_seq_median=float(np.median(thr_seq)),
            timely_peak_all=float(np.max(env)),
            margin_peak_all=float(np.max(margins)),
            dominant_stratum=dom_s,
            stratum_fallback_used=fb_used,
            alpha_eff_used=float(self._alpha_eff),
            pool_size_global=len(self._global_pool),
            pool_size_stratum=int(ns_lut[dom_s]),
        )

    def update_on_resolved_shot(
        self,
        *,
        is_disrupt: bool,
        alarmed: bool,
        full_shot_peak_score: float,
        stratum_id: int,
        shot_model_version: int,
    ) -> None:
        """Update Dual ACI and same-version prequential pool strictly AFTER shot outcome reveal.

        Clause D invariants:
          - Dual ACI updates strictly on resolved normal shots in arrival order.
          - Prequential pool only appends scores evaluated by the EXACT current version.
        """
        if bool(is_disrupt):
            return
        fp_ind = 1.0 if bool(alarmed) else 0.0
        a_next = self._alpha_eff + float(self.cfg.aci_gamma) * (float(self.cfg.alpha_target) - fp_ind)
        self._alpha_eff = float(np.clip(a_next, float(self.cfg.alpha_min), float(self.cfg.alpha_max)))
        self.n_normal_updates += 1

        if int(shot_model_version) == int(self._version) and np.isfinite(full_shot_peak_score):
            self._append_normal_peak(float(full_shot_peak_score), int(stratum_id))

    def diagnostics(self) -> dict[str, Any]:
        return {
            "forbids_historical_kfold_oof": bool(self.forbids_historical_kfold_oof),
            "version": int(self._version),
            "alpha_eff": float(self._alpha_eff),
            "pool_size_global": len(self._global_pool),
            "pool_sizes_by_stratum": [len(q) for q in self._stratum_pools],
            "n_normal_updates": int(self.n_normal_updates),
            "n_version_rebuilds": int(self.n_version_rebuilds),
            "n_shots_scored": int(self.n_shots_scored),
            "fallback_rate": float(self.n_fallback_shots / max(1, self.n_shots_scored)),
            "stratum_fallback_rates": [
                float(self.stratum_fallback_counts[s] / max(1, self.stratum_shot_counts[s]))
                for s in range(N_STRATA)
            ],
        }


def paired_block_bootstrap_ci(
    is_disrupt: np.ndarray,
    hit_a: np.ndarray,
    hit_b: np.ndarray,
    *,
    block_size: int = 50,
    n_boot: int = 1000,
    seed: int = 131,
) -> dict[str, Any]:
    """Chronological moving/non-overlapping time-block bootstrap 95% CI for `(B - A)` OpTPR & FPR."""
    y = np.asarray(is_disrupt, dtype=bool)
    a = np.asarray(hit_a, dtype=bool)
    b = np.asarray(hit_b, dtype=bool)
    n = len(y)
    if n == 0 or len(a) != n or len(b) != n:
        raise ValueError("Aligned non-empty boolean arrays required for paired_block_bootstrap_ci")

    bs = max(5, min(int(block_size), n))
    n_blocks = max(1, math.ceil(n / bs))
    blocks = [np.arange(i * bs, min((i + 1) * bs, n)) for i in range(n_blocks)]

    rng = np.random.default_rng(int(seed))
    dtpr_list: list[float] = []
    dfpr_list: list[float] = []

    for _ in range(int(n_boot)):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([blocks[int(c)] for c in chosen])
        yb = y[idx]
        ab = a[idx]
        bb = b[idx]
        if yb.any():
            dtpr_list.append(float(bb[yb].mean() - ab[yb].mean()))
        if (~yb).any():
            dfpr_list.append(float(bb[~yb].mean() - ab[~yb].mean()))

    point_dtpr = float(b[y].mean() - a[y].mean()) if y.any() else float("nan")
    point_dfpr = float(b[~y].mean() - a[~y].mean()) if (~y).any() else float("nan")
    dtpr_arr = np.asarray(dtpr_list, dtype=np.float64)
    dfpr_arr = np.asarray(dfpr_list, dtype=np.float64)
    return {
        "block_size": int(bs),
        "n_boot": int(n_boot),
        "delta_tpr": point_dtpr,
        "delta_tpr_ci95": (
            [float(np.quantile(dtpr_arr, 0.025)), float(np.quantile(dtpr_arr, 0.975))]
            if dtpr_arr.size > 0
            else [float("nan"), float("nan")]
        ),
        "delta_fpr": point_dfpr,
        "delta_fpr_ci95": (
            [float(np.quantile(dfpr_arr, 0.025)), float(np.quantile(dfpr_arr, 0.975))]
            if dfpr_arr.size > 0
            else [float("nan"), float("nan")]
        ),
        "fpr_reduction_ci95": (
            [float(np.quantile(-dfpr_arr, 0.025)), float(np.quantile(-dfpr_arr, 0.975))]
            if dfpr_arr.size > 0
            else [float("nan"), float("nan")]
        ),
    }


__all__ = [
    "FORBIDS_HISTORICAL_KFOLD_OOF",
    "N_BANDS",
    "N_STRATA",
    "ShotAlarmDecision",
    "UnifiedCalibratorConfig",
    "UnifiedTailPrequentialCalibrator",
    "causal_persist_envelope",
    "compute_adaptive_tail_block_split",
    "finite_sample_upper_rank_quantile",
    "min_normals_for_refit",
    "paired_block_bootstrap_ci",
]

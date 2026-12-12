"""Intra-shot fast adaptation, dual-timescale episodic/prototype memory, and adaptive target refitter.

Implements:
1. IntraShotFastAdapter: strictly causal, ephemeral per-shot fast-state adapter tracking
   shot-local quiet normal statistics + gated 1-step RLS innovation with hot-start bypass
   (never blinds hot-start disruptions or absorbs slow precursors).
2. DualTimescaleMemory:
   - Tier 2: Recency-weighted short-term buffer (Ai 2026 Fig. 4 decay profile) tracking E1..E5 drift.
   - Tier 3: Long-term stratified episodic memory bank partitioned across (Ip_band x class x era)
     with dedicated non-evicting hard-negative FP crossing slots, hard FN/Late disruption witness
     slots, and S-CORAL-aligned + density-ratio-weighted J-TEXT source anchor replay slots.
3. PrototypeMemory (Tier 4): non-parametric zero-forgetting EMA safe-regime prototypes per Ip_band
   + diverse disruption prototypes + hard-FP prototypes outputting fast cosine/LSE risk contrast.
4. PerShotLinearCorrector: immediate bounded (||w|| <= max_norm) post-error linear residual
   targeting exact FP crossing pairs and best (30, 125] ms missed/tardy timely witness pairs,
   cleanly damped on full target refits to prevent double-counting.
5. TargetModelManager: adaptive-capacity target GBDT refitter (40/7 -> 80/15 -> 140/23),
   optional neural embedding residual adapter with L2 anchor, calibrated out-of-fold/regularized
   multi-branch meta-fusion, and vectorized recalibration scorer for version-consistent thresholding.
"""

from __future__ import annotations

import math
import warnings
from collections import deque
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .decision_threshold import IP_BANDS, SENTINEL, is_timely
from .source_models import (
    HAS_LGBM,
    DomainImportanceWeighter,
    SCoralAligner,
    _fit_single_gbdt,
    _gbdt_raw_logits,
    _normalize_class_shot_weights,
    _sample_even_indices,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class MemoryConfig:
    """Configuration for intra-shot adaptation, inter-shot/long-term memory, and target refitting."""

    # Core ablation flags (aligned with exp-runner A0..A5 contract)
    use_intra_fast: bool = True
    use_scoral: bool = True
    use_episodic_mem: bool = True
    use_proto_mem: bool = True
    use_per_shot_corr: bool = True
    use_neural_hybrid: bool = True

    # Ephemeral Intra-Shot Fast-State Adapter
    intra_prefix_steps: int = 7  # ~32 ms at stride=5
    intra_hot_start_gate: float = 1.5  # Base logit above which early prefix is treated as hot-start
    intra_update_gate: float = -0.1  # Strict gating: update nuisance mean only when well below alarm
    intra_dev_gate: float = 2.0  # Gate on local standardized deviation
    intra_eta: float = 0.03  # Slow gated nuisance tracking rate
    intra_max_drift: float = 1.25  # Max |mu_t - mu_0| / sigma_0 (prevents slow precursor absorption)
    intra_rls_lambda: float = 0.96  # Fast causal AR(1)/RLS innovation forgetting factor
    intra_strength: float = 0.20  # Scaling on emitted residual delta_intra(t)
    intra_min_boost: float = -0.25
    intra_max_boost: float = 1.25

    # Tier 2: Recency-Weighted Short-Term Buffer (Ai 2026 Fig. 4)
    short_term_cap: int = 200
    recency_recent_shots: int = 50
    recency_general_shots: int = 150
    recency_recent_max_weight: float = 2.0
    recency_old_min_weight: float = 0.30

    # Tier 3: Long-Term Stratified Episodic Memory Bank
    long_term_hard_fp_cap: int = 140
    long_term_hard_fn_cap: int = 140
    long_term_safe_cap: int = 120
    long_term_disrupt_cap: int = 120
    long_term_replay_weight: float = 0.40
    long_term_hard_mult: float = 1.25
    long_term_halflife: float = 250.0
    long_term_age_floor: float = 0.30
    long_term_max_mass_frac: float = 0.30  # Cap Tier-3-only mass <= 30% of Tier-2 recency mass

    # Witness mining & sample weighting
    target_deadline_ms: float = 30.0
    target_horizon_ms: float = 125.0
    max_pos_per_shot: int = 12
    max_neg_uniform_per_shot: int = 10
    hard_neg_top_k: int = 5
    error_upweight_fp: float = 2.5
    error_upweight_fn: float = 2.5
    late_pos_weight_frac: float = 0.15  # Small late-window fallback only if timely window is sparse

    # S-CORAL + Zhong 2024 source anchor replay into target refits
    source_replay_max_shots: int = 120
    source_replay_init_weight: float = 0.40
    source_replay_min_weight: float = 0.05
    source_replay_decay_shots: float = 100.0
    scoral_reg: float = 0.25
    scoral_shrink_k: float = 20.0
    scoral_max_cov_dim: int = 48

    # Tier 4: Non-Parametric Prototype & kNN Memory
    proto_max_dim: int = 48
    proto_safe_per_band: int = 8
    proto_dis_cap: int = 128
    proto_fp_cap: int = 96
    proto_ema_eta: float = 0.08
    proto_merge_cos: float = 0.94
    proto_temp: float = 6.0
    proto_fp_penalty: float = 1.25
    proto_weight: float = 0.18

    # Immediate Per-Shot Error Correction (proved +32 TP / +2 FP in source_retrain)
    per_shot_max_norm: float = 1.0
    per_shot_max_step: float = 0.22
    per_shot_margin: float = 0.10
    per_shot_refit_decay: float = 0.20  # Damps linear residual on full refits to avoid double-counting
    per_shot_max_dim: int = 64

    # Adaptive-Capacity Target Refitter & Meta-Fusion
    target_backend: str = "auto"  # "auto" (lgbm_gbdt if lightgbm available), "lgbm_gbdt", "lgbm_dart", "histgbt"
    refit_every_early: int = 16
    refit_every_late: int = 24
    refit_late_after_shots: int = 256
    min_support_per_class: int = 8
    max_mix: float = 0.90
    mix_half: float = 16.0
    meta_c: float = 0.50
    meta_tanh_scale: float = 3.0
    use_oof_stacking: bool = True  # 2-fold shot-grouped OOF logits for unbiased meta-stacker
    neural_adapter_c: float = 0.50
    neural_adapter_weight: float = 0.15
    n_jobs: int = 4
    seed: int = 137

    def serialize(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 1. Ephemeral Intra-Shot Fast-State Adapter (Strictly Causal, Reset Per Shot)
# ---------------------------------------------------------------------------


class IntraShotFastAdapter:
    """Strictly causal ephemeral per-shot fast-state adapter.

    Tracks shot-local normal-state statistics (frozen anchor mu_0 + strictly gated slow nuisance
    mu_t) and causal 1-step RLS prediction innovation on a compact core feature subspace.
    Key safeguards:
    - Reset cleanly at every shot start (zero cross-shot state leakage).
    - Hot-start bypass: if early base risk >= `intra_hot_start_gate`, marks prefix contaminated
      and disables negative baseline suppression so hot-start disruptions are NEVER blinded.
    - Strict precursor gating: mu_t and RLS weights update ONLY when base risk < `intra_update_gate`
      and local deviation < `intra_dev_gate`, with hard drift cap `|mu_t - mu_0| <= max_drift * sigma_0`,
      preventing slow precursor absorption.
    """

    def __init__(
        self,
        core_idx: Optional[Sequence[int]] = None,
        cfg: Optional[MemoryConfig] = None,
    ) -> None:
        self.cfg = cfg or MemoryConfig()
        self.core_idx = None if core_idx is None else np.asarray(core_idx, dtype=int)
        self.reset()

    def reset(self) -> None:
        self._step: int = 0
        self._prefix_buf: List[np.ndarray] = []
        self._mu0: Optional[np.ndarray] = None
        self._sigma0: Optional[np.ndarray] = None
        self._mu_t: Optional[np.ndarray] = None
        self._contaminated: bool = False
        # Per-channel scalar AR(1) RLS state (fast, O(D) per step, zero matrix inversions!)
        self._ar_a: Optional[np.ndarray] = None
        self._ar_p: Optional[np.ndarray] = None
        self._prev_z: Optional[np.ndarray] = None
        self._err_ema: float = 1.0

    def _select(self, row: np.ndarray) -> np.ndarray:
        x = np.asarray(row, dtype=np.float64)
        if self.core_idx is not None and len(x) != len(self.core_idx):
            x = x[self.core_idx]
        x = np.where(np.isfinite(x), x, 0.0)
        return np.clip(x, -12.0, 12.0)

    def push(self, x_row: np.ndarray, base_logit: float) -> float:
        """Process one causal step and return bounded ephemeral residual delta_intra(t)."""
        if not self.cfg.use_intra_fast:
            self._step += 1
            return 0.0

        z = self._select(x_row)
        D = len(z)
        cfg = self.cfg

        # Phase 1: Collect verified quiet early prefix
        if self._step < cfg.intra_prefix_steps:
            if math.isfinite(base_logit) and base_logit >= cfg.intra_hot_start_gate:
                self._contaminated = True
            self._prefix_buf.append(z)
            self._step += 1
            if self._step == cfg.intra_prefix_steps:
                mat = np.stack(self._prefix_buf, axis=0)
                self._mu0 = np.median(mat, axis=0)
                mad = 1.4826 * np.median(np.abs(mat - self._mu0[None, :]), axis=0)
                self._sigma0 = np.maximum(mad, 0.35)
                self._mu_t = self._mu0.copy()
                self._ar_a = np.full(D, 0.85, dtype=np.float64)
                self._ar_p = np.ones(D, dtype=np.float64)
                self._prev_z = (z - self._mu0) / self._sigma0
                self._err_ema = 1.0
            return 0.0

        self._step += 1
        assert self._mu0 is not None and self._sigma0 is not None and self._mu_t is not None
        assert self._ar_a is not None and self._ar_p is not None and self._prev_z is not None

        # Absolute danger bypass: never suppress a hot-start shot
        if self._contaminated:
            return 0.0

        # Compute frozen-anchor and gated-local deviations BEFORE any state update (strict causality!)
        dev_anchor = (z - self._mu0) / self._sigma0
        dev_local = (z - self._mu_t) / self._sigma0
        rms_anchor = float(np.sqrt(np.mean(dev_anchor * dev_anchor)))
        rms_local = float(np.sqrt(np.mean(dev_local * dev_local)))

        # Causal 1-step AR(1) RLS innovation relative to previous standardized state
        pred_z = self._ar_a * self._prev_z
        innov = dev_local - pred_z
        innov_rms = float(np.sqrt(np.mean(innov * innov)))
        innov_excess = float(np.clip((innov_rms / max(self._err_ema, 0.25)) - 1.0, 0.0, 3.0))

        # Combined excursion: max of frozen-anchor excess and gated-local excess + fast innovation
        # Subtract benign nominal baseline (~1.0 RMS) so quiet flat-tops stay near 0
        excursion = max(0.0, min(rms_anchor, rms_local) - 1.15) + 0.35 * innov_excess
        # Mild quiet-state negative damping ONLY when both anchor & local are very calm
        if rms_anchor < 0.75 and rms_local < 0.75 and innov_excess < 0.1:
            raw_delta = -0.20 * (0.75 - rms_anchor)
        else:
            raw_delta = excursion

        delta = float(
            np.clip(cfg.intra_strength * raw_delta, cfg.intra_min_boost, cfg.intra_max_boost)
        )

        # Strictly gated post-prediction state update (NEVER updates during elevated risk!)
        is_safe_gate = (
            math.isfinite(base_logit)
            and base_logit < cfg.intra_update_gate
            and rms_local < cfg.intra_dev_gate
        )
        if is_safe_gate:
            step_mu = np.clip(z - self._mu_t, -2.0 * self._sigma0, 2.0 * self._sigma0)
            cand_mu = self._mu_t + cfg.intra_eta * step_mu
            max_shift = cfg.intra_max_drift * self._sigma0
            self._mu_t = np.clip(cand_mu, self._mu0 - max_shift, self._mu0 + max_shift)

            # Diagonal RLS update for per-channel AR(1) coefficient a_j in [0, 0.99]
            lam = cfg.intra_rls_lambda
            pz = self._prev_z
            denom = lam + self._ar_p * (pz * pz)
            gain = (self._ar_p * pz) / np.maximum(denom, 1e-6)
            self._ar_a = np.clip(self._ar_a + gain * innov, 0.0, 0.99)
            self._ar_p = np.clip((self._ar_p - gain * pz * self._ar_p) / lam, 1e-3, 10.0)
            self._err_ema = 0.95 * self._err_ema + 0.05 * max(innov_rms, 0.25)

        self._prev_z = dev_local
        return delta

    def run_shot(self, X: np.ndarray, base_logits: np.ndarray) -> np.ndarray:
        """Reset and run strictly causally across all steps of one shot."""
        self.reset()
        n = len(X)
        if not self.cfg.use_intra_fast or n == 0:
            return np.zeros(n, dtype=np.float64)
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            out[i] = self.push(X[i], float(base_logits[i]))
        return out


# ---------------------------------------------------------------------------
# 2. Tier 2 + Tier 3: Dual-Timescale Inter-Shot & Long-Term Episodic Memory
# ---------------------------------------------------------------------------


@dataclass
class ShotMemoryEntry:
    """Compact witness representation of one revealed EAST shot (~20 KB in float32)."""

    shot_id: int
    rank: int
    is_disrupt: bool
    outcome_kind: str  # "TN", "FP", "Near", "Early", "Late", "Miss"
    ip_band: str
    era: str
    X_w: np.ndarray  # (K, D_all) float32 witness feature matrix
    y_w: np.ndarray  # (K,) float32 binary labels
    w_w: np.ndarray  # (K,) float32 base per-shot equalized weights (includes error upweighting)
    aux_w: Optional[np.ndarray] = None  # (K, D_aux) float32 source/neural scores at witness steps
    emb_w: Optional[np.ndarray] = None  # (K, D_emb) float32 neural embeddings at witness steps
    peak_score: float = 0.0
    margin_severity: float = 0.0  # Priority score for non-evicting hard-FP / hard-FN slots


def mine_shot_witnesses(
    shot_id: int,
    rank: int,
    times: np.ndarray,
    X: np.ndarray,
    down_time: Optional[float],
    issued_scores: np.ndarray,
    first_alarm: Optional[float],
    threshold: float,
    outcome_kind: str,
    ip_band: str,
    era: str,
    cfg: MemoryConfig,
    *,
    aux: Optional[np.ndarray] = None,
    embeddings: Optional[np.ndarray] = None,
) -> Optional[ShotMemoryEntry]:
    """Extract compact, error-aligned training witnesses from a single revealed EAST shot.

    Directly fixes `temporal_depth`'s bug where 18/25 FPs missed the replay bag:
    - On FP safe shots: explicitly mines the EXACT emitted alarm crossing index + neighbors
      AND top-K highest-scored points with `error_upweight_fp`!
    - On Miss/Late disruptive shots: explicitly mines best timely `(30, 125] ms` witness points
      with `error_upweight_fn`!
    """
    n_pts = len(times)
    if n_pts == 0 or len(X) == 0:
        return None
    t = np.asarray(times, dtype=np.float64)
    sc = np.where(np.isfinite(issued_scores), issued_scores, SENTINEL)
    is_disrupt = down_time is not None

    if not is_disrupt:
        neg_u = _sample_even_indices(np.ones(n_pts, dtype=bool), cfg.max_neg_uniform_per_shot)
        # Hard-negative mining: top-K highest observed scores
        k_hard = min(cfg.hard_neg_top_k, n_pts)
        hard_ix = np.argsort(sc, kind="stable")[-k_hard:]
        extra = [hard_ix]
        severity = float(np.max(sc) - threshold) if math.isfinite(threshold) else float(np.max(sc))
        if outcome_kind == "FP" and first_alarm is not None:
            cross_ix = int(np.searchsorted(t, first_alarm, side="left"))
            cross_ix = min(max(cross_ix, 0), n_pts - 1)
            fp_pair = np.unique(np.clip([cross_ix - 1, cross_ix, cross_ix + 1], 0, n_pts - 1))
            extra.append(fp_pair)
        pick = np.unique(np.concatenate([neg_u, *extra]))
        y_w = np.zeros(len(pick), dtype=np.float32)
        shot_mult = cfg.error_upweight_fp if outcome_kind == "FP" else 1.0
        w_w = np.full(len(pick), shot_mult / max(1, len(pick)), dtype=np.float32)
        # Give slightly higher internal share to exact FP crossing / hard negatives
        if outcome_kind == "FP" and first_alarm is not None:
            cross_ix = min(max(int(np.searchsorted(t, first_alarm, side="left")), 0), n_pts - 1)
            is_cross = np.isin(pick, [max(0, cross_ix - 1), cross_ix])
            if np.any(is_cross):
                w_w[is_cross] *= 2.0
                w_w *= shot_mult / float(w_w.sum())
    else:
        lead_ms = (float(down_time) - t) * 1000.0
        timely_mask = np.array(
            [is_timely(float(ti), float(down_time), f"{cfg.target_deadline_ms / 1000.0:.6f}") for ti in t],
            dtype=bool,
        )
        pos_early_mask = timely_mask & (lead_ms <= cfg.target_horizon_ms)
        pos_late_mask = (lead_ms > 0.0) & (~timely_mask)
        bg_mask = timely_mask & (lead_ms > cfg.target_horizon_ms + 25.0)

        pos_e = _sample_even_indices(pos_early_mask, cfg.max_pos_per_shot)
        # Ensure best timely witness points in (30, 125] ms are always included!
        cand_e = np.flatnonzero(pos_early_mask)
        if len(cand_e) > 0:
            top_e = cand_e[np.argsort(sc[cand_e], kind="stable")[-min(3, len(cand_e)) :]]
            pos_e = np.unique(np.r_[pos_e, top_e])

        pos_l = np.empty(0, dtype=int)
        if len(pos_e) < 3 and np.any(pos_late_mask):
            pos_l = _sample_even_indices(pos_late_mask, min(4, cfg.max_pos_per_shot))

        neg_bg = _sample_even_indices(bg_mask, max(4, cfg.max_neg_uniform_per_shot // 2))
        cand_bg = np.flatnonzero(bg_mask)
        if len(cand_bg) > 0:
            hard_bg = cand_bg[np.argsort(sc[cand_bg], kind="stable")[-min(2, len(cand_bg)) :]]
            neg_bg = np.unique(np.r_[neg_bg, hard_bg])

        if len(pos_e) == 0 and len(pos_l) == 0 and len(neg_bg) == 0:
            return None

        shot_mult = cfg.error_upweight_fn if outcome_kind in ("Miss", "Late") else 1.0
        pick_parts, y_parts, w_parts = [], [], []
        if len(neg_bg) > 0:
            pick_parts.append(neg_bg)
            y_parts.append(np.zeros(len(neg_bg), dtype=np.float32))
            w_parts.append(np.full(len(neg_bg), 0.75 / len(neg_bg), dtype=np.float32))
        if len(pos_e) > 0:
            w_e_total = shot_mult * (1.0 - cfg.late_pos_weight_frac if len(pos_l) > 0 else 1.0)
            pick_parts.append(pos_e)
            y_parts.append(np.ones(len(pos_e), dtype=np.float32))
            w_parts.append(np.full(len(pos_e), w_e_total / len(pos_e), dtype=np.float32))
        if len(pos_l) > 0:
            w_l_total = shot_mult * (cfg.late_pos_weight_frac if len(pos_e) > 0 else 0.5)
            pick_parts.append(pos_l)
            y_parts.append(np.ones(len(pos_l), dtype=np.float32))
            w_parts.append(np.full(len(pos_l), w_l_total / len(pos_l), dtype=np.float32))

        pick = np.concatenate(pick_parts)
        y_w = np.concatenate(y_parts)
        w_w = np.concatenate(w_parts)
        elig_sc = sc[timely_mask]
        best_elig = float(np.max(elig_sc)) if len(elig_sc) else SENTINEL
        severity = float(threshold - best_elig) if math.isfinite(threshold) else -best_elig

    return ShotMemoryEntry(
        shot_id=int(shot_id),
        rank=int(rank),
        is_disrupt=is_disrupt,
        outcome_kind=str(outcome_kind),
        ip_band=ip_band if ip_band in IP_BANDS else "unknown",
        era=str(era),
        X_w=np.asarray(X[pick], dtype=np.float32).copy(),
        y_w=y_w,
        w_w=w_w,
        aux_w=None if aux is None else np.asarray(aux[pick], dtype=np.float32).copy(),
        emb_w=None if embeddings is None else np.asarray(embeddings[pick], dtype=np.float32).copy(),
        peak_score=float(np.max(sc)),
        margin_severity=float(severity),
    )


class DualTimescaleMemory:
    """Tier 2 (Ai 2026 recency-weighted buffer) + Tier 3 (stratified long-term episodic bank).

    Prevents BOTH:
    - Slow adaptation to E1 -> E5 campaign drift (solved by Tier 2 recency decay);
    - Catastrophic forgetting of rare regimes / recurring FP modes / J-TEXT physics
      (solved by Tier 3 stratified non-evicting hard-FP/FN slots + J-TEXT S-CORAL anchor replay).
    """

    def __init__(
        self,
        cfg: Optional[MemoryConfig] = None,
        source_anchor_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        source_safe_idx: Optional[Sequence[int]] = None,
    ) -> None:
        self.cfg = cfg or MemoryConfig()
        self.source_safe_idx = (
            None if source_safe_idx is None else np.asarray(source_safe_idx, dtype=int)
        )
        # Tier 2: Recency-weighted short-term sliding buffer
        self.short_term: deque[ShotMemoryEntry] = deque(maxlen=self.cfg.short_term_cap)

        # Tier 3: Long-term stratified episodic pools (keyed by shot_id inside each stratum)
        self.hard_fp_pool: Dict[int, ShotMemoryEntry] = {}
        self.hard_fn_pool: Dict[int, ShotMemoryEntry] = {}
        self.diverse_safe_pool: Dict[int, ShotMemoryEntry] = {}
        self.diverse_disrupt_pool: Dict[int, ShotMemoryEntry] = {}

        # Optional J-TEXT source anchor replay samples (X_src_full_or_safe, y_src, w_src)
        self.source_anchor_X: Optional[np.ndarray] = None
        self.source_anchor_y: Optional[np.ndarray] = None
        self.source_anchor_w: Optional[np.ndarray] = None
        if source_anchor_data is not None:
            self.set_source_anchors(*source_anchor_data)

        self.total_shots: int = 0
        self.total_d: int = 0
        self.total_n: int = 0
        self._last_east_shot_ids: Optional[np.ndarray] = None
        self._rng = np.random.default_rng(self.cfg.seed)

    def set_source_anchors(
        self,
        X_src: np.ndarray,
        y_src: np.ndarray,
        w_src: np.ndarray,
        max_rows: int = 2400,
    ) -> None:
        """Store a compact balanced J-TEXT anchor subset for S-CORAL-aligned source replay."""
        X_a = np.asarray(X_src, dtype=np.float32)
        y_a = np.asarray(y_src, dtype=np.float32)
        w_a = np.asarray(w_src, dtype=np.float32)
        if len(X_a) > max_rows:
            half = max_rows // 2
            ix0 = np.flatnonzero(y_a == 0)
            ix1 = np.flatnonzero(y_a == 1)
            p0 = self._rng.choice(ix0, size=min(len(ix0), half), replace=False) if len(ix0) else np.empty(0, int)
            p1 = self._rng.choice(ix1, size=min(len(ix1), half), replace=False) if len(ix1) else np.empty(0, int)
            pick = np.r_[p0, p1]
            X_a, y_a, w_a = X_a[pick], y_a[pick], w_a[pick]
        self.source_anchor_X = X_a.copy()
        self.source_anchor_y = y_a.copy()
        self.source_anchor_w = w_a.copy()

    def _ai2026_recency_weight(self, age: int) -> float:
        """Ai 2026 Fig. 4 piecewise-linear recency weight for shot age >= 0."""
        cfg = self.cfg
        r_cut = max(1, cfg.recency_recent_shots)
        g_cut = max(r_cut + 1, cfg.recency_general_shots)
        cap = max(g_cut + 1, cfg.short_term_cap)
        if age <= r_cut:
            return cfg.recency_recent_max_weight - (cfg.recency_recent_max_weight - 1.0) * (age / r_cut)
        if age <= g_cut:
            return 1.0
        if age <= cap:
            frac = (age - g_cut) / float(cap - g_cut)
            return max(cfg.recency_old_min_weight, 1.0 - (1.0 - cfg.recency_old_min_weight) * frac)
        return cfg.recency_old_min_weight

    def _insert_stratified(
        self,
        pool: Dict[int, ShotMemoryEntry],
        entry: ShotMemoryEntry,
        cap: int,
        prefer_severity: bool,
    ) -> None:
        """Insert into a fixed-capacity pool preserving (ip_band, era) diversity."""
        pool[entry.shot_id] = entry
        if len(pool) <= cap:
            return
        # Find the most over-represented (ip_band, era) stratum and evict weakest/oldest within it
        stratum_members: Dict[Tuple[str, str], List[ShotMemoryEntry]] = {}
        for e in pool.values():
            key = (e.ip_band, e.era)
            stratum_members.setdefault(key, []).append(e)
        largest_key = max(stratum_members.keys(), key=lambda k: len(stratum_members[k]))
        candidates = stratum_members[largest_key]
        if prefer_severity:
            # Evict the member with lowest margin_severity (breaking ties by oldest rank)
            victim = min(candidates, key=lambda e: (e.margin_severity, e.rank))
        else:
            # Evict oldest within the largest stratum
            victim = min(candidates, key=lambda e: e.rank)
        pool.pop(victim.shot_id, None)

    def add(self, entry: Optional[ShotMemoryEntry]) -> None:
        """Add a revealed EAST shot to Tier 2 (and Tier 3 if episodic memory is enabled)."""
        if entry is None:
            return
        self.total_shots += 1
        if entry.is_disrupt and np.any(entry.y_w == 1):
            self.total_d += 1
        if not entry.is_disrupt:
            self.total_n += 1

        self.short_term.append(entry)
        if not self.cfg.use_episodic_mem:
            return

        if not entry.is_disrupt:
            if entry.outcome_kind == "FP":
                self._insert_stratified(
                    self.hard_fp_pool, entry, self.cfg.long_term_hard_fp_cap, prefer_severity=True
                )
            else:
                self._insert_stratified(
                    self.diverse_safe_pool, entry, self.cfg.long_term_safe_cap, prefer_severity=False
                )
        else:
            if entry.outcome_kind in ("Miss", "Late"):
                self._insert_stratified(
                    self.hard_fn_pool, entry, self.cfg.long_term_hard_fn_cap, prefer_severity=True
                )
            else:
                self._insert_stratified(
                    self.diverse_disrupt_pool,
                    entry,
                    self.cfg.long_term_disrupt_cap,
                    prefer_severity=False,
                )

    def build_training_batch(
        self,
        *,
        include_source_replay: bool = True,
        full_feature_dim: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
        """Assemble deduplicated Tier 2 + Tier 3 (+ optional S-CORAL source anchor) training batch.

        Returns `(X, y, weights, aux_or_None, emb_or_None, meta)`.
        """
        # 1. Tier 2 recency-weighted short-term buffer (Ai 2026 decay strictly preserved!)
        tier2_map: Dict[int, Tuple[ShotMemoryEntry, float]] = {}
        n_st = len(self.short_term)
        latest_rank = max((e.rank for e in self.short_term), default=0)
        for idx, entry in enumerate(self.short_term):
            age = (n_st - 1) - idx
            rec_w = self._ai2026_recency_weight(age)
            tier2_map[entry.shot_id] = (entry, rec_w)

        # 2. Tier 3 long-term stratified episodic memory:
        #    - Never overrides Tier-2 recency decay on aging diverse safe/disrupt shots!
        #    - Applies gentle age decay to older Tier-3-only shots AND caps total Tier-3-only
        #      mass at <= `long_term_max_mass_frac` of Tier-2 mass so E4/E5 stay dominant!
        tier3_only_map: Dict[int, Tuple[ShotMemoryEntry, float]] = {}
        if self.cfg.use_episodic_mem:
            lt_w = float(self.cfg.long_term_replay_weight)
            hard_w = float(self.cfg.long_term_hard_mult) * lt_w
            hl = max(1.0, float(self.cfg.long_term_halflife))
            age_floor = float(self.cfg.long_term_age_floor)

            for pool, base_mult, is_hard in (
                (self.hard_fp_pool, hard_w, True),
                (self.hard_fn_pool, hard_w, True),
                (self.diverse_safe_pool, lt_w, False),
                (self.diverse_disrupt_pool, lt_w, False),
            ):
                for sid, entry in pool.items():
                    if sid in tier2_map:
                        # Preserve Tier-2 recency curve; give only a bounded boost to recent hard errors
                        if is_hard:
                            prev_e, prev_w = tier2_map[sid]
                            tier2_map[sid] = (prev_e, max(prev_w, min(prev_w + 0.15, hard_w)))
                        continue
                    age_ranks = max(1, latest_rank - entry.rank)
                    decay = max(age_floor, math.pow(2.0, -age_ranks / hl))
                    w_lt = base_mult * decay
                    if sid in tier3_only_map:
                        prev_e, prev_w = tier3_only_map[sid]
                        tier3_only_map[sid] = (prev_e, max(prev_w, w_lt))
                    else:
                        tier3_only_map[sid] = (entry, w_lt)

        # Enforce pool-level mass cap on Tier-3-only replay shots
        tier2_mass = sum(w for _, w in tier2_map.values())
        tier3_only_mass = sum(w for _, w in tier3_only_map.values())
        max_t3_mass = float(self.cfg.long_term_max_mass_frac) * tier2_mass
        if tier2_mass > 0.0 and tier3_only_mass > max_t3_mass and max_t3_mass >= 0.0:
            scale_t3 = max_t3_mass / tier3_only_mass
            tier3_only_map = {sid: (e, w * scale_t3) for sid, (e, w) in tier3_only_map.items()}
            tier3_only_mass = max_t3_mass

        shot_map: Dict[int, Tuple[ShotMemoryEntry, float]] = {**tier2_map, **tier3_only_map}

        if not shot_map:
            raise ValueError("DualTimescaleMemory is empty")

        xs, ys, ws, sids_list = [], [], [], []
        aux_list, emb_list = [], []
        all_have_aux = all(e.aux_w is not None for e, _ in shot_map.values())
        all_have_emb = all(e.emb_w is not None for e, _ in shot_map.values())
        n_east_d_shots = 0
        n_east_n_shots = 0

        for entry, tier_w in shot_map.values():
            xs.append(entry.X_w)
            ys.append(entry.y_w)
            ws.append(entry.w_w * float(tier_w))
            sids_list.append(np.full(len(entry.y_w), entry.shot_id, dtype=np.int64))
            if all_have_aux and entry.aux_w is not None:
                aux_list.append(entry.aux_w)
            if all_have_emb and entry.emb_w is not None:
                emb_list.append(entry.emb_w)
            if entry.is_disrupt and np.any(entry.y_w == 1):
                n_east_d_shots += 1
            if not entry.is_disrupt:
                n_east_n_shots += 1

        X_east = np.concatenate(xs, axis=0).astype(np.float32)
        y_east = np.concatenate(ys, axis=0).astype(np.float64)
        w_east = _normalize_class_shot_weights(y_east, np.concatenate(ws, axis=0).astype(np.float64))
        self._last_east_shot_ids = np.concatenate(sids_list, axis=0)
        aux_east = np.concatenate(aux_list, axis=0).astype(np.float32) if all_have_aux else None
        emb_east = np.concatenate(emb_list, axis=0).astype(np.float32) if all_have_emb else None

        meta: Dict[str, Any] = {
            "n_unique_east_shots": len(shot_map),
            "n_short_term": len(self.short_term),
            "n_tier3_only": len(tier3_only_map),
            "tier3_only_mass_ratio": float(tier3_only_mass / max(tier2_mass, 1e-8)),
            "n_hard_fp": len(self.hard_fp_pool),
            "n_hard_fn": len(self.hard_fn_pool),
            "n_diverse_safe": len(self.diverse_safe_pool),
            "n_diverse_disrupt": len(self.diverse_disrupt_pool),
            "used_scoral_replay": False,
        }

        # 3. Optional Shen 2026 S-CORAL + Zhong 2024 density-ratio J-TEXT source anchor replay
        if (
            include_source_replay
            and self.cfg.use_scoral
            and self.source_anchor_X is not None
            and self.source_anchor_y is not None
            and self.source_anchor_w is not None
            and n_east_d_shots >= 4
            and n_east_n_shots >= 4
        ):
            D_tgt = X_east.shape[1]
            src_X_raw = self.source_anchor_X
            cols = self.source_safe_idx
            # Align strictly on shared columns; target-only columns left NaN for source anchors!
            if cols is not None and src_X_raw.shape[1] == len(cols):
                X_tgt_shared = X_east[:, cols]
                X_src_shared = src_X_raw
            elif src_X_raw.shape[1] == D_tgt:
                cols = np.arange(D_tgt, dtype=int)
                X_tgt_shared = X_east
                X_src_shared = src_X_raw
            else:
                cols = None
                X_tgt_shared = None
                X_src_shared = None

            if cols is not None and X_tgt_shared is not None and X_src_shared is not None:
                scoral = SCoralAligner(
                    reg=self.cfg.scoral_reg,
                    shrink_k=self.cfg.scoral_shrink_k,
                    max_cov_dim=self.cfg.scoral_max_cov_dim,
                ).fit(
                    X_src_shared,
                    self.source_anchor_y,
                    X_tgt_shared,
                    y_east,
                    tgt_shots_per_class={0: n_east_n_shots, 1: n_east_d_shots},
                    direction="source_to_target",
                )
                X_src_aligned_shared = scoral.transform(X_src_shared, self.source_anchor_y)

                # Zhong 2024 density-ratio instance weights (upweights EAST-like J-TEXT shots)
                iw = DomainImportanceWeighter(seed=self.cfg.seed).fit(
                    X_src_aligned_shared[self.source_anchor_y == 0],
                    X_tgt_shared[y_east == 0],
                )
                dom_w = iw.compute_weights(X_src_aligned_shared)

                # Embed aligned source anchors into full target feature width (NaN on EAST-private cols)
                X_src_full = np.full((len(X_src_aligned_shared), D_tgt), np.nan, dtype=np.float32)
                X_src_full[:, cols] = X_src_aligned_shared

                # Decay total source replay mass smoothly as EAST shots accumulate
                decay_frac = self.cfg.source_replay_init_weight / (
                    1.0 + self.total_shots / max(1.0, self.cfg.source_replay_decay_shots)
                )
                src_mass_ratio = max(self.cfg.source_replay_min_weight, decay_frac)
                w_src = _normalize_class_shot_weights(
                    self.source_anchor_y.astype(np.float64),
                    self.source_anchor_w.astype(np.float64) * dom_w,
                )
                w_src *= src_mass_ratio * (float(w_east.sum()) / max(float(w_src.sum()), 1e-8))

                X_comb = np.concatenate([X_east, X_src_full], axis=0)
                y_comb = np.concatenate([y_east, self.source_anchor_y.astype(np.float64)], axis=0)
                w_comb = _normalize_class_shot_weights(y_comb, np.concatenate([w_east, w_src], axis=0))
                meta["used_scoral_replay"] = True
                meta["source_replay_mass_ratio"] = float(src_mass_ratio)
                # Note: aux/emb stay EAST-only (returned separately for meta-stacker!)
                return X_comb, y_comb, w_comb, aux_east, emb_east, meta

        return X_east, y_east, w_east, aux_east, emb_east, meta


# ---------------------------------------------------------------------------
# 3. Tier 4: Non-Parametric Zero-Forgetting Prototype & kNN Memory
# ---------------------------------------------------------------------------


class PrototypeMemory:
    """Non-parametric prototype memory bank (per-Ip-band EMA safe + disruption + hard-FP).

    Updates instantaneously after every shot with zero gradient descent and zero catastrophic
    forgetting. Outputs a smooth cosine log-sum-exp risk contrast `s_proto(t)`.
    """

    def __init__(
        self,
        proto_idx: Optional[Sequence[int]] = None,
        cfg: Optional[MemoryConfig] = None,
    ) -> None:
        self.cfg = cfg or MemoryConfig()
        self.proto_idx = None if proto_idx is None else np.asarray(proto_idx, dtype=int)
        # Safe EMA prototypes per Ip_band: list of L2-normalized unit vectors
        self.safe_protos: Dict[str, List[np.ndarray]] = {b: [] for b in (*IP_BANDS, "unknown")}
        self.dis_protos: List[np.ndarray] = []
        self.fp_protos: List[np.ndarray] = []
        self.n_safe_updates: int = 0
        self.n_dis_updates: int = 0
        self._in_dim: Optional[int] = None
        self._uses_embeddings: Optional[bool] = None

    def _embed(self, X: np.ndarray, *, is_embedding: bool = False) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if not is_embedding:
            if self.proto_idx is not None and arr.shape[1] > int(np.max(self.proto_idx)):
                arr = arr[:, self.proto_idx]
            elif self.proto_idx is None and arr.shape[1] > self.cfg.proto_max_dim:
                arr = arr[:, : self.cfg.proto_max_dim]
        z = np.where(np.isfinite(arr), np.tanh(arr / 2.5), 0.0).astype(np.float32)
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        return z / np.maximum(norms, 1e-6)

    def _add_or_merge_ema(
        self,
        bank: List[np.ndarray],
        vec: np.ndarray,
        cap: int,
        ema_eta: float,
        merge_cos: float,
    ) -> None:
        if not bank:
            bank.append(vec.copy())
            return
        mat = np.stack(bank, axis=0)
        sims = mat @ vec
        best_i = int(np.argmax(sims))
        if float(sims[best_i]) >= merge_cos or len(bank) >= cap:
            updated = (1.0 - ema_eta) * bank[best_i] + ema_eta * vec
            bank[best_i] = (updated / max(float(np.linalg.norm(updated)), 1e-6)).astype(np.float32)
        else:
            bank.append(vec.copy())

    def update(self, entry: Optional[ShotMemoryEntry], use_embeddings: bool = False) -> None:
        """Update safe/disruption/hard-FP prototypes from a revealed shot's witnesses."""
        if not self.cfg.use_proto_mem or entry is None:
            return
        use_emb = bool(use_embeddings and entry.emb_w is not None)
        if self._uses_embeddings is None:
            self._uses_embeddings = use_emb
        elif self._uses_embeddings != use_emb:
            return
        src_mat = entry.emb_w if use_emb else entry.X_w
        if src_mat is None or len(src_mat) == 0:
            return
        vecs = self._embed(src_mat, is_embedding=use_emb)
        if self._in_dim is not None and vecs.shape[1] != self._in_dim:
            return
        self._in_dim = vecs.shape[1]

        if not entry.is_disrupt:
            band = entry.ip_band if entry.ip_band in self.safe_protos else "unknown"
            # Representative shot centroid + worst safe witness update per-band safe prototypes
            centroid = np.mean(vecs, axis=0)
            centroid = (centroid / max(float(np.linalg.norm(centroid)), 1e-6)).astype(np.float32)
            self._add_or_merge_ema(
                self.safe_protos[band],
                centroid,
                cap=self.cfg.proto_safe_per_band,
                ema_eta=self.cfg.proto_ema_eta,
                merge_cos=0.90,
            )
            self.n_safe_updates += 1
            if entry.outcome_kind == "FP":
                # Store exact hard-FP witness vector for immediate 1-shot suppression!
                hardest = vecs[int(np.argmax(entry.w_w))]
                self._add_or_merge_ema(
                    self.fp_protos,
                    hardest,
                    cap=self.cfg.proto_fp_cap,
                    ema_eta=0.20,
                    merge_cos=self.cfg.proto_merge_cos,
                )
        else:
            pos_mask = entry.y_w == 1
            if np.any(pos_mask):
                pos_vecs = vecs[pos_mask]
                # Store mean positive witness + highest-weight timely witness
                p_mean = np.mean(pos_vecs, axis=0)
                p_mean = (p_mean / max(float(np.linalg.norm(p_mean)), 1e-6)).astype(np.float32)
                self._add_or_merge_ema(
                    self.dis_protos,
                    p_mean,
                    cap=self.cfg.proto_dis_cap,
                    ema_eta=0.15,
                    merge_cos=self.cfg.proto_merge_cos,
                )
                self.n_dis_updates += 1

    def score(
        self,
        X: np.ndarray,
        ip_band: str = "unknown",
        *,
        is_embedding: bool = False,
        include_fp_penalty: bool = True,
    ) -> np.ndarray:
        """Compute fast zero-forgetting cosine LSE risk contrast s_proto(t) in [-4, +4]."""
        n = len(X)
        if (
            not self.cfg.use_proto_mem
            or n == 0
            or self.n_dis_updates < 2
            or self.n_safe_updates < 2
            or len(self.dis_protos) == 0
        ):
            return np.zeros(n, dtype=np.float64)
        if self._uses_embeddings is not None and self._uses_embeddings != is_embedding:
            return np.zeros(n, dtype=np.float64)

        # Combine band-specific safe prototypes with global safe pool for coverage
        safe_list = list(self.safe_protos.get(ip_band, []))
        if len(safe_list) < 2:
            for b_list in self.safe_protos.values():
                safe_list.extend(b_list)
        if len(safe_list) == 0:
            return np.zeros(n, dtype=np.float64)

        V = self._embed(X, is_embedding=is_embedding)
        P_dis = np.stack(self.dis_protos, axis=0)
        if V.shape[1] != P_dis.shape[1]:
            return np.zeros(n, dtype=np.float64)
        P_safe = np.stack(safe_list, axis=0)
        temp = float(self.cfg.proto_temp)

        sim_dis = (V @ P_dis.T).astype(np.float64)
        sim_safe = (V @ P_safe.T).astype(np.float64)

        # Numerically stable log-mean-exp contrast
        m_d = np.max(temp * sim_dis, axis=1)
        lme_dis = m_d + np.log(np.mean(np.exp(temp * sim_dis - m_d[:, None]), axis=1))
        m_s = np.max(temp * sim_safe, axis=1)
        lme_safe = m_s + np.log(np.mean(np.exp(temp * sim_safe - m_s[:, None]), axis=1))
        contrast = lme_dis - lme_safe

        # Immediate suppression if very close to a known historical hard-FP crossing prototype!
        # Disabled during conformal recalibration (`include_fp_penalty=False`) so past FP normal shots
        # are not artificially self-suppressed by their own memorized prototype.
        if include_fp_penalty and self.fp_protos:
            P_fp = np.stack(self.fp_protos, axis=0)
            max_fp_sim = np.max((V @ P_fp.T).astype(np.float64), axis=1)
            contrast = contrast - self.cfg.proto_fp_penalty * np.maximum(0.0, max_fp_sim - 0.88) / 0.12

        return np.clip(contrast, -4.0, 4.0)


# ---------------------------------------------------------------------------
# 4. Immediate Per-Shot Error-Driven Linear Corrector
# ---------------------------------------------------------------------------


class PerShotLinearCorrector:
    """Bounded immediate post-error linear residual corrector (proved +32 TP / +2 FP).

    Applies a bounded (||w||_2 <= max_norm) update immediately after every FP, Miss, or Late
    shot targeting the EXACT emitted FP crossing pair or best (30, 125] ms timely witness pair.
    Cleanly damped (`w *= refit_decay`) on full target refits so corrections never double-count.
    """

    def __init__(
        self,
        corr_idx: Optional[Sequence[int]] = None,
        cfg: Optional[MemoryConfig] = None,
    ) -> None:
        self.cfg = cfg or MemoryConfig()
        self.corr_idx = None if corr_idx is None else np.asarray(corr_idx, dtype=int)
        self.weights_: Optional[np.ndarray] = None

    def phi(self, X: np.ndarray) -> np.ndarray:
        """Map feature matrix X to unit-normalized bounded waveform basis [1, tanh(x_sub)]."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if self.corr_idx is not None and arr.shape[1] != len(self.corr_idx):
            arr = arr[:, self.corr_idx]
        elif self.corr_idx is None and arr.shape[1] > self.cfg.per_shot_max_dim:
            arr = arr[:, : self.cfg.per_shot_max_dim]
        bounded = np.where(np.isfinite(arr), np.tanh(arr / 2.0), 0.0)
        basis = np.column_stack([np.ones(len(bounded), dtype=np.float64), bounded])
        norms = np.linalg.norm(basis, axis=1, keepdims=True)
        return basis / np.maximum(norms, 1e-8)

    def _ensure_weights(self, dim: int) -> np.ndarray:
        if self.weights_ is None or len(self.weights_) != dim:
            self.weights_ = np.zeros(dim, dtype=np.float64)
        return self.weights_

    def score(self, X: np.ndarray) -> np.ndarray:
        if not self.cfg.use_per_shot_corr or len(X) == 0:
            return np.zeros(len(X), dtype=np.float64)
        p = self.phi(X)
        w = self._ensure_weights(p.shape[1])
        return p @ w

    def damp_on_refit(self) -> None:
        """Decay accumulated linear residual after a full target tree refit absorbs the errors."""
        if self.weights_ is not None:
            self.weights_ *= float(self.cfg.per_shot_refit_decay)

    def update_after_shot(
        self,
        X: np.ndarray,
        times: np.ndarray,
        emitted_envelope: np.ndarray,
        line: float,
        outcome_kind: str,
        down_time: Optional[float],
    ) -> Dict[str, Any]:
        """Update bounded residual weights strictly post-reveal on FP / Miss / Late shots."""
        if not self.cfg.use_per_shot_corr or len(X) < 2 or not math.isfinite(line):
            return {"direction": "hold", "step": 0.0, "norm": 0.0}

        p = self.phi(X)
        w = self._ensure_weights(p.shape[1])
        t = np.asarray(times, dtype=np.float64)
        sc = np.asarray(emitted_envelope, dtype=np.float64)

        row: Optional[int] = None
        direction = "hold"
        step = 0.0

        if outcome_kind == "FP":
            hits = np.flatnonzero(sc >= line)
            if len(hits) > 0:
                row = max(1, int(hits[0]))
                direction = "lower"
                step = min(self.cfg.per_shot_max_step, max(0.0, float(sc[row] - line) + self.cfg.per_shot_margin))
        elif outcome_kind in ("Miss", "Late") and down_time is not None:
            lead_ms = (float(down_time) - t) * 1000.0
            elig = np.array(
                [is_timely(float(ti), float(down_time), f"{self.cfg.target_deadline_ms / 1000.0:.6f}") for ti in t],
                dtype=bool,
            ) & (lead_ms <= self.cfg.target_horizon_ms)
            pairs = np.flatnonzero(elig[:-1] & elig[1:]) + 1
            if len(pairs) > 0:
                row = int(pairs[int(np.argmax(sc[pairs]))])
                direction = "raise"
                step = min(self.cfg.per_shot_max_step, max(0.0, float(line - sc[row]) + self.cfg.per_shot_margin))

        if row is not None and step > 0.0:
            delta = step * 0.5 * (p[row - 1] + p[row])
            w_new = (w - delta) if direction == "lower" else (w + delta)
            norm = float(np.linalg.norm(w_new))
            if norm > self.cfg.per_shot_max_norm:
                w_new = w_new * (self.cfg.per_shot_max_norm / norm)
            delta_norm = float(np.linalg.norm(w_new - w))
            self.weights_ = w_new
            return {
                "direction": direction,
                "endpoint": int(row),
                "step": float(step),
                "delta_norm": delta_norm,
                "norm": float(np.linalg.norm(w_new)),
                "w_sha256": sha256(w_new.tobytes()).hexdigest()[:12],
            }

        return {"direction": direction, "endpoint": row, "step": 0.0, "norm": float(np.linalg.norm(w))}


# ---------------------------------------------------------------------------
# 5. Non-Negative Logit Stacker & TargetModelManager
# ---------------------------------------------------------------------------


class NonNegativeLogitStacker:
    """Convex L2-regularized logistic regression constrained to non-negative branch weights (w >= 0).

    Prevents risk-branch sign inversions (e.g., assigning negative weight to a valid source or
    neural risk logit due to collinearity) while preserving sklearn-compatible `.coef_`,
    `.intercept_`, `.fit()`, and `.decision_function()` APIs.
    """

    def __init__(
        self,
        C: float = 0.50,
        max_iter: int = 300,
        max_coef: float = 5.0,
        bias_bound: float = 10.0,
    ) -> None:
        self.C = float(max(C, 1e-4))
        self.max_iter = int(max_iter)
        self.max_coef = float(max_coef)
        self.bias_bound = float(bias_bound)
        self.coef_: np.ndarray = np.zeros((1, 0), dtype=np.float64)
        self.intercept_: np.ndarray = np.zeros(1, dtype=np.float64)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "NonNegativeLogitStacker":
        Z = np.asarray(X, dtype=np.float64)
        Z = np.where(np.isfinite(Z), Z, 0.0)
        y_arr = np.asarray(y, dtype=np.float64)
        n, k = Z.shape
        w = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        w = np.maximum(np.where(np.isfinite(w), w, 0.0), 0.0)
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            self.coef_ = np.zeros((1, k), dtype=np.float64)
            self.intercept_ = np.zeros(1, dtype=np.float64)
            return self
        # Normalize weights to sum = N so C matches sklearn LogisticRegression regularization scale
        w_norm = w * (float(n) / w_sum)
        inv_c = 1.0 / self.C

        def _obj_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            beta = theta[:k]
            bias = theta[k]
            eta = np.clip(Z @ beta + bias, -30.0, 30.0)
            # Stable binary cross-entropy: log(1 + exp(eta)) - y * eta
            loss_vec = np.logaddexp(0.0, eta) - y_arr * eta
            loss = float(np.dot(w_norm, loss_vec) + 0.5 * inv_c * float(np.dot(beta, beta)))
            prob = 1.0 / (1.0 + np.exp(-eta))
            diff = w_norm * (prob - y_arr)
            grad_beta = Z.T @ diff + inv_c * beta
            grad_bias = float(np.sum(diff))
            return loss, np.append(grad_beta, grad_bias)

        theta0 = np.zeros(k + 1, dtype=np.float64)
        bounds = [(0.0, self.max_coef)] * k + [(-self.bias_bound, self.bias_bound)]
        res = minimize(
            _obj_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self.max_iter, "ftol": 1e-10},
        )
        sol = res.x
        self.coef_ = np.maximum(sol[:k], 0.0)[None, :].copy()
        self.intercept_ = np.array([float(sol[k])], dtype=np.float64)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        Z = np.asarray(X, dtype=np.float64)
        Z = np.where(np.isfinite(Z), Z, 0.0)
        return (Z @ self.coef_[0]) + float(self.intercept_[0])


class TargetModelManager:
    """Orchestrates adaptive-capacity EAST target refitting, episodic/prototype memory,
    intra-shot fast adapter, per-shot linear corrector, and calibrated multi-branch fusion.

    Provides exact `score_shot(...)` and vectorized `make_recal_scorer()` so
    `RegimeConformalPID.recalibrate(...)` re-scores buffered past normal shots under the exact
    new model version with zero drift lag.
    """

    def __init__(
        self,
        *,
        source_safe_idx: Optional[Sequence[int]] = None,
        core_idx: Optional[Sequence[int]] = None,
        source_anchor_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        cfg: Optional[MemoryConfig] = None,
    ) -> None:
        self.cfg = cfg or MemoryConfig()
        self.source_safe_idx = (
            None if source_safe_idx is None else np.asarray(source_safe_idx, dtype=int)
        )
        self.core_idx = None if core_idx is None else np.asarray(core_idx, dtype=int)

        self.intra_adapter = IntraShotFastAdapter(core_idx=self.core_idx, cfg=self.cfg)
        self.memory = DualTimescaleMemory(
            cfg=self.cfg,
            source_anchor_data=source_anchor_data,
            source_safe_idx=self.source_safe_idx,
        )
        self.proto_memory = PrototypeMemory(proto_idx=self.core_idx, cfg=self.cfg)
        self.per_shot_corr = PerShotLinearCorrector(corr_idx=self.core_idx, cfg=self.cfg)

        self.target_tree_: Optional[Any] = None
        self.neural_adapter_: Optional[Pipeline] = None
        self.meta_stacker_: Optional[NonNegativeLogitStacker] = None
        # Shot-grouped 2-fold OOF models + fold map for strictly unbiased conformal recalibration:
        # `_oof_trees[f]` and `_oof_neural[f]` NEVER saw any shot with `_oof_fold_map[sid] == f`.
        self._oof_trees: Optional[Tuple[Any, Any]] = None
        self._oof_neural: Optional[Tuple[Optional[Pipeline], Optional[Pipeline]]] = None
        self._oof_fold_map: Dict[int, int] = {}
        self.version: int = 0
        self.mix: float = 0.0
        self.last_refit_meta_: Dict[str, Any] = {}
        self._shots_since_refit: int = 0

    def _capacity_schedule(self, support: int) -> Tuple[int, int, int, float]:
        """Adaptive target tree capacity: scales smoothly from cold start to 300+ shots.

        Returns `(n_estimators, num_leaves, min_child_samples, reg_lambda)`.
        """
        if support < 30:
            return 40, 7, 18, 2.0
        if support < 100:
            return 80, 15, 20, 1.5
        return 140, 23, 24, 1.5

    def _resolve_target_backend(self) -> str:
        if self.cfg.target_backend == "auto":
            return "lgbm_gbdt" if HAS_LGBM else "histgbt"
        return self.cfg.target_backend

    def _build_stack_features(
        self,
        aux: Optional[np.ndarray],
        target_logit: np.ndarray,
        neural_adapter_logit: np.ndarray,
    ) -> np.ndarray:
        """Build bounded, strictly out-of-shot meta-stacking matrix from risk branch logits.

        Prototype risk (`proto_score`) is intentionally excluded here (added post-stacking) so
        in-sample prototype recall can never hijack stacker weights or invert valid risk heads.

        Expected `aux` columns (when provided):
          col 0: source_early
          col 1: source_fls
          col 2: source_late
          col 3: tcn_combined (0 if neural disabled)
          col 4: ecaad_rel_log_rce (0 if neural disabled)
        """
        n = len(target_logit)
        scale = max(0.5, float(self.cfg.meta_tanh_scale))
        if aux is None or aux.shape[1] == 0:
            cols = [target_logit, neural_adapter_logit]
        else:
            aux_arr = np.asarray(aux, dtype=np.float64)
            aux_arr = np.where(np.isfinite(aux_arr), aux_arr, 0.0)
            n_aux = min(aux_arr.shape[1], 5)
            cols = [aux_arr[:, j] for j in range(n_aux)]
            if not self.cfg.use_neural_hybrid and n_aux >= 5:
                cols[3] = np.zeros(n, dtype=np.float64)
                cols[4] = np.zeros(n, dtype=np.float64)
            cols.extend([target_logit, neural_adapter_logit])
        mat = np.column_stack(cols)
        return np.tanh(mat / scale)

    def _combine_scores(
        self,
        X: np.ndarray,
        aux: Optional[np.ndarray],
        embeddings: Optional[np.ndarray],
        ip_band: str,
        *,
        include_per_shot: bool = True,
        shot_ids: Optional[np.ndarray] = None,
        is_recal: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Vectorized branch evaluation & calibrated fusion (used by BOTH score_shot and recalibrate!).

        When `is_recal=True` and `shot_ids` is provided, any row whose `shot_id` participated in
        the latest `_refit()` is scored strictly with its held-out OOF fold model (`_oof_trees[f]`
        and `_oof_neural[f]`), eliminating in-sample peak depression in conformal calibration!
        """
        n = len(X)
        if n == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, {"source": empty, "target_gbdt": empty, "proto": empty, "neural_adapter": empty, "per_shot": empty}

        # 1. Source baseline score from aux[:, :3] (0.45*early + 0.35*fls + 0.20*late)
        if aux is not None and aux.shape[1] >= 3:
            a = np.where(np.isfinite(aux), aux, 0.0).astype(np.float64)
            src_score = 0.45 * a[:, 0] + 0.35 * a[:, 1] + 0.20 * a[:, 2]
            if self.cfg.use_neural_hybrid and a.shape[1] >= 5:
                # Blend in TCN + E-CAAD relative log-RCE gently even during cold start
                src_score = 0.78 * src_score + 0.14 * a[:, 3] + 0.08 * a[:, 4]
        elif aux is not None and aux.shape[1] >= 1:
            src_score = np.where(np.isfinite(aux[:, 0]), aux[:, 0], 0.0).astype(np.float64)
        else:
            src_score = np.zeros(n, dtype=np.float64)

        # Resolve per-row OOF fold routing if recalibrating with shot_ids
        oof_fold_idx: Optional[np.ndarray] = None
        if (
            is_recal
            and shot_ids is not None
            and len(shot_ids) == n
            and self._oof_trees is not None
            and self._oof_fold_map
        ):
            fmap = self._oof_fold_map
            oof_fold_idx = np.fromiter((fmap.get(int(s), -1) for s in shot_ids), dtype=np.int8, count=n)

        # 2. Target adaptive GBDT score (strictly OOF for training shots during recalibration!)
        if self.target_tree_ is not None:
            with threadpool_limits(limits=max(1, int(self.cfg.n_jobs))):
                if oof_fold_idx is None:
                    tgt_gbdt = _gbdt_raw_logits(self.target_tree_, X)
                else:
                    tgt_gbdt = np.empty(n, dtype=np.float64)
                    m_unseen = oof_fold_idx == -1
                    if np.any(m_unseen):
                        tgt_gbdt[m_unseen] = _gbdt_raw_logits(self.target_tree_, X[m_unseen])
                    for f_id in (0, 1):
                        mf = oof_fold_idx == f_id
                        if np.any(mf):
                            tgt_gbdt[mf] = _gbdt_raw_logits(self._oof_trees[f_id], X[mf])
        else:
            tgt_gbdt = src_score.copy()

        # 3. Tier 4 Prototype memory score (suppress in-sample FP self-penalty during recalibration)
        use_emb_proto = bool(self.cfg.use_neural_hybrid and embeddings is not None)
        proto_score = (
            self.proto_memory.score(
                embeddings if use_emb_proto else X,
                ip_band=ip_band,
                is_embedding=use_emb_proto,
                include_fp_penalty=(not is_recal),
            )
            if self.cfg.use_proto_mem
            else np.zeros(n, dtype=np.float64)
        )

        # 4. Optional lightweight neural embedding residual adapter (strictly OOF during recal!)
        if (
            self.cfg.use_neural_hybrid
            and self.neural_adapter_ is not None
            and embeddings is not None
            and len(embeddings) == n
        ):
            e_clean = np.where(np.isfinite(embeddings), embeddings, 0.0).astype(np.float64)
            if oof_fold_idx is None or self._oof_neural is None:
                neu_adapt = np.clip(self.neural_adapter_.decision_function(e_clean), -10.0, 10.0)
            else:
                neu_adapt = np.zeros(n, dtype=np.float64)
                m_unseen = oof_fold_idx == -1
                if np.any(m_unseen):
                    neu_adapt[m_unseen] = np.clip(
                        self.neural_adapter_.decision_function(e_clean[m_unseen]), -10.0, 10.0
                    )
                for f_id in (0, 1):
                    mf = oof_fold_idx == f_id
                    clf_f = self._oof_neural[f_id]
                    if np.any(mf) and clf_f is not None:
                        neu_adapt[mf] = np.clip(clf_f.decision_function(e_clean[mf]), -10.0, 10.0)
        else:
            neu_adapt = np.zeros(n, dtype=np.float64)

        # 5. Calibrated non-negative multi-branch fusion + additive post-stacking prototype contrast
        if self.target_tree_ is None:
            fused = src_score.copy()
        elif self.meta_stacker_ is not None:
            sf = self._build_stack_features(aux, tgt_gbdt, neu_adapt)
            stacked = np.clip(self.meta_stacker_.decision_function(sf), -15.0, 15.0)
            fused = (1.0 - self.mix) * src_score + self.mix * stacked
        else:
            tgt_blend = tgt_gbdt + (
                self.cfg.neural_adapter_weight * neu_adapt if self.neural_adapter_ is not None else 0.0
            )
            fused = (1.0 - self.mix) * src_score + self.mix * tgt_blend

        if self.cfg.use_proto_mem:
            fused = fused + self.cfg.proto_weight * proto_score

        # 6. Immediate per-shot linear correction residual
        ps_corr = self.per_shot_corr.score(X) if (include_per_shot and self.cfg.use_per_shot_corr) else np.zeros(n, dtype=np.float64)
        total = fused + ps_corr

        components = {
            "source": src_score,
            "target_gbdt": tgt_gbdt,
            "proto": proto_score,
            "neural_adapter": neu_adapt,
            "fused_base": fused,
            "per_shot": ps_corr,
        }
        return total, components

    def score_shot(
        self,
        X: np.ndarray,
        *,
        aux: Optional[np.ndarray] = None,
        embeddings: Optional[np.ndarray] = None,
        ip_band: str = "unknown",
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Score a full shot strictly causally (pre-reveal).

        Applies multi-branch fusion + immediate per-shot residual + ephemeral intra-shot fast adapter.
        """
        base_plus_ps, comps = self._combine_scores(
            X, aux=aux, embeddings=embeddings, ip_band=ip_band, include_per_shot=True
        )
        # Ephemeral intra-shot fast adapter gated strictly on `fused_base` (resets every shot!)
        intra_delta = self.intra_adapter.run_shot(X, comps["fused_base"])
        final_score = base_plus_ps + intra_delta
        comps["intra"] = intra_delta
        comps["final"] = final_score
        return final_score, comps

    def make_recal_scorer(
        self, ip_band: str = "unknown"
    ) -> Callable[
        [np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]], np.ndarray
    ]:
        """Return a fast vectorized OOF scorer matching `score_shot` for `RegimeConformalPID.recalibrate`.

        Expects `aux_concat` with columns `[src_early, src_fls, src_late, tcn_comb, ecaad_rel_rce, (optional intra_delta)]`.
        When `shot_ids` is passed, buffered training shots are scored strictly via their held-out
        2-fold OOF models (`_oof_trees` & `_oof_neural`), eliminating in-sample conformal bias!
        """
        def _scorer(
            X_all: np.ndarray,
            aux_all: Optional[np.ndarray],
            emb_all: Optional[np.ndarray] = None,
            shot_ids: Optional[np.ndarray] = None,
        ) -> np.ndarray:
            aux_branches = None
            intra_saved = None
            if aux_all is not None and aux_all.shape[1] >= 6:
                aux_branches = aux_all[:, :5]
                intra_saved = np.where(np.isfinite(aux_all[:, 5]), aux_all[:, 5], 0.0).astype(np.float64)
            else:
                aux_branches = aux_all
            total, _ = self._combine_scores(
                X_all,
                aux=aux_branches,
                embeddings=emb_all,
                ip_band=ip_band,
                include_per_shot=True,
                shot_ids=shot_ids,
                is_recal=True,
            )
            if intra_saved is not None and self.cfg.use_intra_fast:
                total = total + intra_saved
            return total

        return _scorer

    def _should_refit(self) -> bool:
        support = min(self.memory.total_d, self.memory.total_n)
        if support < self.cfg.min_support_per_class:
            return False
        if self.target_tree_ is None:
            return True
        cadence = (
            self.cfg.refit_every_early
            if self.memory.total_shots < self.cfg.refit_late_after_shots
            else self.cfg.refit_every_late
        )
        return self._shots_since_refit >= max(1, int(cadence))

    def reveal_and_update(
        self,
        *,
        shot_id: int,
        rank: int,
        times: np.ndarray,
        X: np.ndarray,
        down_time: Optional[float],
        issued_envelope: np.ndarray,
        first_alarm: Optional[float],
        threshold: float,
        outcome_kind: str,
        ip_band: str,
        era: str,
        aux: Optional[np.ndarray] = None,
        embeddings: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Strictly post-seal update: mine witnesses, update Tier 2/3/4 memories, apply immediate
        per-shot error correction, and trigger adaptive-capacity refit when cadence is reached.

        Returns update telemetry dict including `refit_happened: bool` and `version: int`.
        """
        # 1. Immediate per-shot linear error correction (acts immediately on shot rank+1!)
        corr_info = self.per_shot_corr.update_after_shot(
            X=X,
            times=times,
            emitted_envelope=issued_envelope,
            line=threshold,
            outcome_kind=outcome_kind,
            down_time=down_time,
        )

        # 2. Mine compact witnesses and insert into Tier 2/3 DualTimescaleMemory + Tier 4 PrototypeMemory
        entry = mine_shot_witnesses(
            shot_id=shot_id,
            rank=rank,
            times=times,
            X=X,
            down_time=down_time,
            issued_scores=issued_envelope,
            first_alarm=first_alarm,
            threshold=threshold,
            outcome_kind=outcome_kind,
            ip_band=ip_band,
            era=era,
            cfg=self.cfg,
            aux=aux,
            embeddings=embeddings,
        )
        self.memory.add(entry)
        self.proto_memory.update(entry, use_embeddings=bool(self.cfg.use_neural_hybrid and embeddings is not None))
        self._shots_since_refit += 1

        refit_happened = False
        if self._should_refit():
            self._refit(rank=rank)
            refit_happened = True

        return {
            "refit_happened": refit_happened,
            "version": int(self.version),
            "mix": float(self.mix),
            "per_shot_update": corr_info,
            "memory_d": int(self.memory.total_d),
            "memory_n": int(self.memory.total_n),
        }

    def _refit(self, rank: int) -> None:
        """Execute adaptive-capacity target GBDT refit + regularized meta-stacking."""
        X_train, y_train, w_train, aux_east, emb_east, meta = self.memory.build_training_batch(
            include_source_replay=self.cfg.use_scoral
        )
        if len(set(y_train.tolist())) < 2:
            return

        support = min(self.memory.total_d, self.memory.total_n)
        n_est, num_leaves, min_leaf, reg_l2 = self._capacity_schedule(support)
        backend = self._resolve_target_backend()

        self.target_tree_ = _fit_single_gbdt(
            X_train,
            y_train,
            w_train,
            backend=backend,
            n_estimators=n_est,
            num_leaves=num_leaves,
            min_child_samples=min_leaf,
            learning_rate=0.08,
            reg_lambda=reg_l2,
            colsample_bytree=0.80,
            subsample=0.85,
            dart_drop_rate=0.08,
            seed=self.cfg.seed + (rank % 17),
            n_jobs=self.cfg.n_jobs,
        )

        # Retrieve EAST-only batch (without source replay rows) for OOF fold models, neural adapter & stacker
        X_east, y_east, w_east, aux_e, emb_e, _ = self.memory.build_training_batch(
            include_source_replay=False
        )
        n_east = len(X_east)
        has_src_replay = bool(meta.get("used_scoral_replay", False) and len(X_train) > n_east)
        if has_src_replay:
            X_src_rep = X_train[n_east:]
            y_src_rep = y_train[n_east:]
            w_src_rep = w_train[n_east:]
            w_east_sum = max(float(w_east.sum()), 1e-8)
        else:
            X_src_rep = y_src_rep = w_src_rep = None
            w_east_sum = 1.0

        # Optional lightweight standardized L2-regularized linear residual adapter on TCN-GRU embeddings
        e_clean_all: Optional[np.ndarray] = None
        if self.cfg.use_neural_hybrid and emb_e is not None and len(set(y_east.tolist())) == 2:
            e_clean = np.where(np.isfinite(emb_e), emb_e, 0.0).astype(np.float64)
            if float(np.std(e_clean)) > 1e-5:
                clf_n = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=self.cfg.neural_adapter_c,
                        max_iter=500,
                        solver="lbfgs",
                        random_state=self.cfg.seed,
                    ),
                )
                clf_n.fit(e_clean, y_east.astype(np.int32), logisticregression__sample_weight=w_east)
                self.neural_adapter_ = clf_n
                e_clean_all = e_clean
            else:
                self.neural_adapter_ = None
        else:
            self.neural_adapter_ = None

        # Always build strictly SHOT-GROUPED 2-fold OOF models (`_oof_trees`, `_oof_neural`, `_oof_fold_map`)
        # with exact same capacity + S-CORAL source replay as `self.target_tree_`. Used for BOTH:
        #   (1) unbiased `meta_stacker_` fitting, AND
        #   (2) strictly out-of-sample conformal recalibration in `RegimeConformalPID.recalibrate()`!
        shot_ids_e = self.memory._last_east_shot_ids
        unique_sids = (
            np.unique(shot_ids_e)
            if (shot_ids_e is not None and len(shot_ids_e) == n_east)
            else np.empty(0, dtype=np.int64)
        )
        pos_sids = (
            np.array([sid for sid in unique_sids if np.any(y_east[shot_ids_e == sid] == 1)], dtype=np.int64)
            if len(unique_sids)
            else np.empty(0, dtype=np.int64)
        )
        neg_sids = (
            np.array([sid for sid in unique_sids if not np.any(y_east[shot_ids_e == sid] == 1)], dtype=np.int64)
            if len(unique_sids)
            else np.empty(0, dtype=np.int64)
        )

        tgt_logits_e = np.zeros(n_east, dtype=np.float64)
        neu_e = np.zeros(n_east, dtype=np.float64)
        oof_ok = False
        self._oof_trees = None
        self._oof_neural = None
        self._oof_fold_map = {}

        if len(pos_sids) >= 2 and len(neg_sids) >= 2 and len(unique_sids) >= 6:
            rng_oof = np.random.default_rng(self.cfg.seed + rank)
            fold1_sids = set(rng_oof.permutation(pos_sids)[: len(pos_sids) // 2].tolist()) | set(
                rng_oof.permutation(neg_sids)[: len(neg_sids) // 2].tolist()
            )
            fold = np.isin(shot_ids_e, list(fold1_sids)).astype(np.int32)
            oof_trees_pair: List[Any] = [None, None]
            oof_neural_pair: List[Optional[Pipeline]] = [None, None]
            oof_ok = True
            for f_id in (0, 1):
                tr = fold != f_id
                va = fold == f_id
                if len(set(y_east[tr].tolist())) < 2 or not np.any(va):
                    oof_ok = False
                    break
                if has_src_replay and X_src_rep is not None and y_src_rep is not None and w_src_rep is not None:
                    fold_ratio = float(w_east[tr].sum()) / w_east_sum
                    X_ftr = np.concatenate([X_east[tr], X_src_rep], axis=0)
                    y_ftr = np.concatenate([y_east[tr], y_src_rep], axis=0)
                    w_ftr = _normalize_class_shot_weights(
                        y_ftr, np.concatenate([w_east[tr], w_src_rep * fold_ratio], axis=0)
                    )
                else:
                    X_ftr, y_ftr, w_ftr = X_east[tr], y_east[tr], w_east[tr]

                m_oof = _fit_single_gbdt(
                    X_ftr,
                    y_ftr,
                    w_ftr,
                    backend=backend,
                    n_estimators=n_est,
                    num_leaves=num_leaves,
                    min_child_samples=min_leaf,
                    learning_rate=0.08,
                    reg_lambda=reg_l2,
                    colsample_bytree=0.80,
                    subsample=0.85,
                    dart_drop_rate=0.08,
                    seed=self.cfg.seed + (rank % 17) + f_id,
                    n_jobs=self.cfg.n_jobs,
                )
                oof_trees_pair[f_id] = m_oof
                with threadpool_limits(limits=max(1, int(self.cfg.n_jobs))):
                    tgt_logits_e[va] = _gbdt_raw_logits(m_oof, X_east[va])

                if e_clean_all is not None and float(np.std(e_clean_all[tr])) > 1e-5:
                    clf_oof = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(
                            C=self.cfg.neural_adapter_c,
                            max_iter=500,
                            solver="lbfgs",
                            random_state=self.cfg.seed + f_id,
                        ),
                    )
                    clf_oof.fit(
                        e_clean_all[tr],
                        y_east[tr].astype(np.int32),
                        logisticregression__sample_weight=w_east[tr],
                    )
                    oof_neural_pair[f_id] = clf_oof
                    neu_e[va] = np.clip(clf_oof.decision_function(e_clean_all[va]), -10.0, 10.0)

            if oof_ok:
                self._oof_trees = (oof_trees_pair[0], oof_trees_pair[1])
                self._oof_neural = (oof_neural_pair[0], oof_neural_pair[1])
                self._oof_fold_map = {
                    int(sid): (1 if int(sid) in fold1_sids else 0) for sid in unique_sids
                }

        # Fit non-negative multi-branch meta-stacker on strictly out-of-shot EAST logits
        if aux_e is not None and len(set(y_east.tolist())) == 2 and n_east >= 40:
            if not (self.cfg.use_oof_stacking and oof_ok):
                with threadpool_limits(limits=max(1, int(self.cfg.n_jobs))):
                    tgt_logits_e = _gbdt_raw_logits(self.target_tree_, X_east)
                if self.neural_adapter_ is not None and e_clean_all is not None:
                    neu_e = np.clip(self.neural_adapter_.decision_function(e_clean_all), -10.0, 10.0)

            sf = self._build_stack_features(
                aux_e[:, :5] if aux_e.shape[1] >= 5 else aux_e, tgt_logits_e, neu_e
            )
            stacker = NonNegativeLogitStacker(C=self.cfg.meta_c, max_iter=300)
            stacker.fit(sf, y_east.astype(np.int32), sample_weight=w_east)
            self.meta_stacker_ = stacker
        else:
            self.meta_stacker_ = None

        # Damp per-shot linear corrector cleanly now that full refit has absorbed recent errors
        self.per_shot_corr.damp_on_refit()

        self.version = int(rank)
        self.mix = float(min(self.cfg.max_mix, support / (support + max(1.0, self.cfg.mix_half))))
        self._shots_since_refit = 0
        self.last_refit_meta_ = {
            **meta,
            "rank": int(rank),
            "support": int(support),
            "n_estimators": int(n_est),
            "num_leaves": int(num_leaves),
            "backend": backend,
            "mix": float(self.mix),
        }

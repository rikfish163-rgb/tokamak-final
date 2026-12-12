"""Zero-Target-Tuning Strictly Causal Online Adaptive Fusion (`CausalOnlineHedgeWeighter`).

Eliminates ALL dependence on target-device tuning splits (such as `dev421`) when choosing the
heterogeneous fusion weight `w_tt` between `PhysTT` (Transformer) and `PhysTree` (GBDT):

1. **Zero target-device tuning**: Starts at Shot #1 with a clean target-free prior `w_init`
   (default `0.35`, configurable across `{0.10, 0.25, 0.35, 0.50, 0.75}` for prior-sensitivity proof).
2. **Pre-reveal lock**: Before scoring Shot `k`, locks `w_tt(k) = clip(w_curr, w_min, w_max)`
   using ONLY revealed outcomes from shots `1..k-1`. Shot `k` is fused step-by-step at 5 ms
   resolution:
       `z_f(t) = (1 - w_tt(k)) * (z_tr(t) - tau_tr) + w_tt(k) * (z_tt(t) - tau_tt)`
   and `w_tt_locked` is recorded in Shot `k`'s sealed pre-reveal `issued` ledger.
3. **Post-reveal discounted Hedge update**: After Shot `k` seals and reveals `(is_disrupt, down_time)`,
   evaluates each individual family's strictly causal pre-reveal timely margin `m_tr_k`, `m_tt_k`
   via a bounded asymmetric FP-penalized logistic+hinge loss (scaling safe-shot FP penalty with
   `(1 - alpha_target) / alpha_target`) with exponential forgetting `gamma` (~`0.985`) and smooth
   per-shot slew clamping (`|delta_w| <= 0.05/shot`).
4. **Asymptotic prior invariance & regime tracking**: Because the prior log-odds decays as
   `gamma^k`, arbitrary priors (`w_init in [0.10, 0.75]`) converge to the same steady-state optimal
   blend, while discounted loss accumulators smoothly track cold-start-to-mature transitions and
   multi-era regime shifts across 2,953+ shots.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import lfilter

from adaptive_transfer.protocol_eval import SENTINEL_SCORE, eligible_mask
from phys_sota.engine import _two_step_envelope
from phys_sota.thresholds_multi import causal_ewma_1d


@dataclass
class OnlineHedgeConfig:
    """Hyperparameters for strictly causal scale- & prevalence-balanced discounted Hedge fusion."""

    w_init: float = 0.35
    w_min: float = 0.06
    w_max: float = 0.75
    gamma: float = 0.985
    eta: float = 0.65
    max_delta_w: float = 0.05
    alpha_target: float = 0.158
    margin_clip: float = 4.0
    fp_cost_scale: float = 0.22
    init_margin_scale: float = 1.5
    min_margin_scale: float = 0.5
    init_pos_rate: float = 0.30
    min_class_rate: float = 0.15
    # v7 dual-timescale / anti-saturation options (default values preserve exact v6 behavior)
    use_scale_standardized_blend: bool = False
    entropy_pull: float = 0.0
    recall_miss_weight: float = 1.0
    op_risk_weight: float = 0.0
    init_margin_scale_tree: float | None = None
    init_margin_scale_tt: float | None = None

    def __post_init__(self) -> None:
        if not (0.0 < self.w_min < self.w_max < 1.0):
            raise ValueError(
                f"Require 0 < w_min < w_max < 1, got w_min={self.w_min}, w_max={self.w_max}"
            )
        if not (0.0 < self.w_init < 1.0):
            raise ValueError(f"Require 0 < w_init < 1, got w_init={self.w_init}")
        if not (0.5 <= self.gamma <= 1.0):
            raise ValueError(f"Require 0.5 <= gamma <= 1.0, got gamma={self.gamma}")
        if self.eta <= 0.0:
            raise ValueError(f"Require eta > 0, got eta={self.eta}")
        if self.max_delta_w <= 0.0:
            raise ValueError(f"Require max_delta_w > 0, got max_delta_w={self.max_delta_w}")
        if not (0.01 <= self.alpha_target <= 0.90):
            raise ValueError(f"Require 0.01 <= alpha_target <= 0.90, got {self.alpha_target}")
        if self.margin_clip <= 0.0 or self.init_margin_scale <= 0.0 or self.min_margin_scale <= 0.0:
            raise ValueError("Require margin_clip > 0, init_margin_scale > 0, min_margin_scale > 0")
        if not (0.0 <= self.entropy_pull < 1.0):
            raise ValueError(f"Require 0 <= entropy_pull < 1, got entropy_pull={self.entropy_pull}")
        if self.recall_miss_weight <= 0.0:
            raise ValueError(
                f"Require recall_miss_weight > 0, got recall_miss_weight={self.recall_miss_weight}"
            )
        if not (0.0 <= self.op_risk_weight <= 1.0):
            raise ValueError(f"Require 0 <= op_risk_weight <= 1, got op_risk_weight={self.op_risk_weight}")
        if self.init_margin_scale_tree is not None and self.init_margin_scale_tree <= 0.0:
            raise ValueError("Require init_margin_scale_tree > 0 when provided")
        if self.init_margin_scale_tt is not None and self.init_margin_scale_tt <= 0.0:
            raise ValueError("Require init_margin_scale_tt > 0 when provided")

    def serialize(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OnlineHedgeConfig:
        valid = set(cls().serialize().keys())
        return cls(**{k: v for k, v in data.items() if k in valid})

    @classmethod
    def v7_defaults(cls, **overrides: Any) -> OnlineHedgeConfig:
        """Return v7.1 anti-saturation & scale-standardized defaults with optional overrides."""
        params: dict[str, Any] = {
            "w_init": 0.30,
            "w_min": 0.06,
            "w_max": 0.55,
            "use_scale_standardized_blend": True,
            "entropy_pull": 0.03,
            "recall_miss_weight": 1.40,
            "op_risk_weight": 0.35,
        }
        params.update(overrides)
        return cls(**params)


def _sigmoid(x: float) -> float:
    xc = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


def compute_asymmetric_margin_loss(
    margin: float,
    *,
    is_disrupt: bool,
    alpha_target: float = 0.158,
    margin_scale: float = 1.5,
    min_margin_scale: float = 0.5,
    margin_clip: float = 4.0,
    fp_cost_scale: float = 0.22,
    pos_rate: float = 0.30,
    min_class_rate: float = 0.15,
    recall_miss_weight: float = 1.0,
    op_risk_weight: float = 0.0,
) -> float:
    """Strictly causal post-reveal bounded Neyman-Pearson asymmetric loss on one family's timely margin.

    Normalizes `margin` by the family's causal pre-shot scale `margin_scale` (so neural and GBDT
    families compete on an identical dimensionless scale without raw-logit-magnitude bias) and
    balances disruptive vs. safe shot frequency via causal `pos_rate`, so expected per-shot loss
    tracks `0.5 * (recall_miss_weight * MissRate + lambda_fp(alpha_target) * FPR)` across streams.
    When `op_risk_weight > 0`, mixes in a sharp smooth operating-point decision risk around `m = 0`
    so branches with higher timely TPR at the target FPR win weight over mere deep-safe tail bias.
    """
    sc = max(float(min_margin_scale), float(margin_scale))
    u = float(np.clip(float(margin) / sc, -float(margin_clip), float(margin_clip)))
    op_w = float(np.clip(float(op_risk_weight), 0.0, 1.0))
    if is_disrupt:
        w_cls = float(recall_miss_weight) * (0.5 / max(float(pos_rate), float(min_class_rate)))
        surrogate = 0.75 * _sigmoid(-u / 0.65) + 0.25 * _sigmoid(-(u - 0.5) / 1.0)
        if op_w > 0.0:
            op_miss_step = _sigmoid(-u / 0.15)
            surrogate = (1.0 - op_w) * surrogate + op_w * op_miss_step
        return float(w_cls * surrogate)

    lam_fp = float(fp_cost_scale) / max(float(alpha_target), 0.05)
    w_cls = (0.5 / max(1.0 - float(pos_rate), float(min_class_rate))) * lam_fp
    surrogate = 0.75 * _sigmoid(u / 0.55) + 0.25 * _sigmoid((u + 0.5) / 1.0)
    if op_w > 0.0:
        op_fp_step = _sigmoid(u / 0.15)
        surrogate = (1.0 - op_w) * surrogate + op_w * op_fp_step
    return float(w_cls * surrogate)


def compute_family_timely_margin(
    times_grid: np.ndarray,
    raw_logit: np.ndarray,
    tau: float,
    *,
    is_disrupt: bool,
    down_time: float | None,
    deadline_ms: float = 30.0,
    ewma_tau_ms: float = 0.0,
    margin_series: np.ndarray | None = None,
) -> float:
    """Compute one family's strictly causal pre-reveal timely margin on a revealed shot.

    - For disruptive shots: `max_{t <= t_down - deadline_ms} (margin(t))`.
    - For safe shots: `max_t (margin(t))`.
    Returns `SENTINEL_SCORE` if the shot has no eligible timestamps before the deadline.
    """
    t_arr = np.asarray(times_grid, dtype=np.float64)
    if len(t_arr) == 0:
        return float(SENTINEL_SCORE)
    elig = eligible_mask(t_arr, down_time if is_disrupt else None, deadline_ms=float(deadline_ms))
    if not np.any(elig):
        return float(SENTINEL_SCORE)

    if margin_series is not None and len(margin_series) == len(t_arr):
        m_arr = np.asarray(margin_series, dtype=np.float64)
        vals = m_arr[elig]
    else:
        z_arr = np.asarray(raw_logit, dtype=np.float64)
        if len(z_arr) != len(t_arr):
            return float(SENTINEL_SCORE)
        q_s = causal_ewma_1d(t_arr, z_arr, float(ewma_tau_ms))
        env2 = _two_step_envelope(q_s)
        vals = env2[elig] - float(tau)

    finite = vals[np.isfinite(vals)]
    if len(finite) == 0:
        return float(SENTINEL_SCORE)
    return float(np.max(finite))


class CausalOnlineHedgeWeighter:
    """Strictly causal discounted Hedge weight adapter for Dual-Family (`PhysTT + PhysTree`) fusion.

    Enforces a strict `lock(rank) -> score_shot -> seal -> reveal_and_update(...)` contract:
    - `lock(rank)` returns `w_tt(k) = clip(w_curr, w_min, w_max)` using ONLY outcomes from `1..k-1`.
    - `reveal_and_update(...)` consumes Shot `k`'s revealed label and each family's pre-reveal
      timely margins `(m_tree, m_tt)` to produce `w_tt(k+1)` for the next shot, applying
      exponential forgetting `gamma` and per-shot slew clamping `|delta_w| <= max_delta_w`.
    """

    def __init__(self, config: OnlineHedgeConfig | None = None, **overrides: Any) -> None:
        if config is None:
            self.cfg = OnlineHedgeConfig(**overrides)
        elif overrides:
            base = config.serialize()
            base.update(overrides)
            self.cfg = OnlineHedgeConfig(**base)
        else:
            self.cfg = OnlineHedgeConfig(**config.serialize())

        w0 = float(np.clip(self.cfg.w_init, self.cfg.w_min, self.cfg.w_max))
        self._w_curr: float = w0
        self._init_log_odds: float = math.log(self.cfg.w_init / (1.0 - self.cfg.w_init))
        self._prior_decay: float = 1.0
        self._loss_tree: float = 0.0
        self._loss_tt: float = 0.0
        s0_tr = (
            float(self.cfg.init_margin_scale_tree)
            if self.cfg.init_margin_scale_tree is not None
            else float(self.cfg.init_margin_scale)
        )
        s0_tt = (
            float(self.cfg.init_margin_scale_tt)
            if self.cfg.init_margin_scale_tt is not None
            else float(self.cfg.init_margin_scale)
        )
        self._scale_tree_sq: float = s0_tr**2
        self._scale_tt_sq: float = s0_tt**2
        self._pos_rate_ema: float = float(self.cfg.init_pos_rate)
        self._n_updates: int = 0
        self._n_scale_updates: int = 0
        self._n_skipped: int = 0
        self._locked_rank: int | None = None
        self._locked_weight: float | None = None
        self._locked_scales: tuple[float, float] | None = None
        self.history: list[dict[str, Any]] = []

    @property
    def current_weight(self) -> float:
        """Current weight `w_tt` ready to be locked for the next shot."""
        return float(np.clip(self._w_curr, self.cfg.w_min, self.cfg.w_max))

    @property
    def current_scales(self) -> tuple[float, float]:
        """Current strictly causal pre-shot margin scales `(sigma_tree_k, sigma_tt_k)`."""
        s_tr = max(float(self.cfg.min_margin_scale), math.sqrt(max(0.0, self._scale_tree_sq)))
        s_tt = max(float(self.cfg.min_margin_scale), math.sqrt(max(0.0, self._scale_tt_sq)))
        return (s_tr, s_tt)

    @property
    def locked_scales(self) -> tuple[float, float]:
        """Locked pre-shot margin scales `(sigma_tree_k, sigma_tt_k)` for the active shot."""
        if self._locked_scales is not None:
            return self._locked_scales
        return self.current_scales

    @property
    def n_updates(self) -> int:
        return int(self._n_updates)

    def lock(self, rank: int) -> float:
        """Lock pre-shot fusion weight `w_tt(k)` (and running scales) BEFORE scoring Shot `k`.

        Idempotent if called repeatedly for the same `rank` before reveal.
        """
        r = int(rank)
        if self._locked_rank is not None and self._locked_weight is not None and r == self._locked_rank:
            return float(self._locked_weight)
        w_locked = float(np.clip(self._w_curr, self.cfg.w_min, self.cfg.w_max))
        self._locked_rank = r
        self._locked_weight = w_locked
        self._locked_scales = self.current_scales
        return w_locked

    def lock_with_scales(self, rank: int) -> tuple[float, float, float]:
        """Lock and return `(w_inter_k, sigma_tree_k, sigma_tt_k)` BEFORE scoring Shot `k`."""
        w_locked = self.lock(rank)
        s_tr, s_tt = self.locked_scales
        return w_locked, s_tr, s_tt

    def reveal_and_update(
        self,
        *,
        m_tree: float,
        m_tt: float,
        is_disrupt: bool,
        rank: int | None = None,
        shot_id: int | None = None,
        update_weight: bool = True,
    ) -> dict[str, Any]:
        """Post-reveal discounted Hedge update using Shot `k`'s sealed family timely margins.

        Computes `w_tt(k+1)` strictly AFTER Shot `k` has been scored and sealed.
        When `update_weight=False` and `use_scale_standardized_blend=True`, keeps `w_inter`
        frozen at `w_init` (`n_updates` unchanged) while still causally updating safe-shot
        scales `(sigma_tree, sigma_tt)` so all ablation cells share one standardized basis.
        """
        w_used = float(self._locked_weight) if self._locked_weight is not None else self.current_weight
        scale_tr, scale_tt = self.locked_scales
        r_eff = int(rank) if rank is not None else (int(self._locked_rank) if self._locked_rank is not None else len(self.history) + 1)

        valid_tr = math.isfinite(float(m_tree)) and float(m_tree) > SENTINEL_SCORE + 1.0
        valid_tt = math.isfinite(float(m_tt)) and float(m_tt) > SENTINEL_SCORE + 1.0
        if not (valid_tr and valid_tt):
            self._n_skipped += 1
            self._locked_rank = None
            self._locked_weight = None
            self._locked_scales = None
            rec = {
                "rank": r_eff,
                "shot": None if shot_id is None else int(shot_id),
                "is_disrupt": bool(is_disrupt),
                "w_tt_locked": w_used,
                "w_tt_next": self._w_curr,
                "sigma_tree_locked": scale_tr,
                "sigma_tt_locked": scale_tt,
                "delta_w": 0.0,
                "m_tree": float(m_tree) if math.isfinite(float(m_tree)) else None,
                "m_tt": float(m_tt) if math.isfinite(float(m_tt)) else None,
                "l_tree": None,
                "l_tt": None,
                "skipped": True,
            }
            self.history.append(rec)
            return rec

        if not update_weight:
            if self.cfg.use_scale_standardized_blend and not is_disrupt:
                alpha_sc = max(1.0 - self.cfg.gamma, 1.0 / float(self._n_scale_updates + 8))
                self._n_scale_updates += 1
                self._scale_tree_sq = (1.0 - alpha_sc) * self._scale_tree_sq + alpha_sc * min(
                    abs(float(m_tree)), 4.0
                ) ** 2
                self._scale_tt_sq = (1.0 - alpha_sc) * self._scale_tt_sq + alpha_sc * min(
                    abs(float(m_tt)), 4.0
                ) ** 2
            self._locked_rank = None
            self._locked_weight = None
            self._locked_scales = None
            rec = {
                "rank": r_eff,
                "shot": None if shot_id is None else int(shot_id),
                "is_disrupt": bool(is_disrupt),
                "w_tt_locked": w_used,
                "w_tt_next": w_used,
                "sigma_tree_locked": scale_tr,
                "sigma_tt_locked": scale_tt,
                "delta_w": 0.0,
                "m_tree": float(m_tree),
                "m_tt": float(m_tt),
                "l_tree": None,
                "l_tt": None,
                "inter_frozen": True,
                "skipped": False,
            }
            self.history.append(rec)
            return rec

        # Evaluate using strictly pre-reveal causal running scales & prevalence (from shots 1..k-1)
        l_tr = compute_asymmetric_margin_loss(
            float(m_tree),
            is_disrupt=bool(is_disrupt),
            alpha_target=self.cfg.alpha_target,
            margin_scale=scale_tr,
            min_margin_scale=self.cfg.min_margin_scale,
            margin_clip=self.cfg.margin_clip,
            fp_cost_scale=self.cfg.fp_cost_scale,
            pos_rate=self._pos_rate_ema,
            min_class_rate=self.cfg.min_class_rate,
            recall_miss_weight=self.cfg.recall_miss_weight,
            op_risk_weight=self.cfg.op_risk_weight,
        )
        l_tt = compute_asymmetric_margin_loss(
            float(m_tt),
            is_disrupt=bool(is_disrupt),
            alpha_target=self.cfg.alpha_target,
            margin_scale=scale_tt,
            min_margin_scale=self.cfg.min_margin_scale,
            margin_clip=self.cfg.margin_clip,
            fp_cost_scale=self.cfg.fp_cost_scale,
            pos_rate=self._pos_rate_ema,
            min_class_rate=self.cfg.min_class_rate,
            recall_miss_weight=self.cfg.recall_miss_weight,
            op_risk_weight=self.cfg.op_risk_weight,
        )

        self._n_updates += 1
        ep = float(self.cfg.entropy_pull)
        if ep > 0.0:
            # Pull accumulated losses toward their midpoint (loss_diff decays faster) and anchor
            # log-odds prior to self._init_log_odds (w_init), never drifting toward 0.0 (w=0.50).
            loss_mid = 0.5 * (self._loss_tree + self._loss_tt)
            l_tr_acc = loss_mid + (1.0 - ep) * (self._loss_tree - loss_mid)
            l_tt_acc = loss_mid + (1.0 - ep) * (self._loss_tt - loss_mid)
            self._loss_tree = self.cfg.gamma * l_tr_acc + l_tr
            self._loss_tt = self.cfg.gamma * l_tt_acc + l_tt
            self._prior_decay = 1.0
            log_odds = self._init_log_odds + self.cfg.eta * (self._loss_tree - self._loss_tt)
        else:
            self._loss_tree = self.cfg.gamma * self._loss_tree + l_tr
            self._loss_tt = self.cfg.gamma * self._loss_tt + l_tt
            self._prior_decay *= self.cfg.gamma
            log_odds = self._prior_decay * self._init_log_odds + self.cfg.eta * (self._loss_tree - self._loss_tt)

        # Update causal running scales & class prevalence strictly AFTER computing Shot k's loss
        if self.cfg.use_scale_standardized_blend:
            if not is_disrupt:
                alpha_sc = max(1.0 - self.cfg.gamma, 1.0 / float(self._n_scale_updates + 8))
                self._n_scale_updates += 1
                self._scale_tree_sq = (1.0 - alpha_sc) * self._scale_tree_sq + alpha_sc * min(
                    abs(float(m_tree)), 4.0
                ) ** 2
                self._scale_tt_sq = (1.0 - alpha_sc) * self._scale_tt_sq + alpha_sc * min(
                    abs(float(m_tt)), 4.0
                ) ** 2
        else:
            self._scale_tree_sq = (
                self.cfg.gamma * self._scale_tree_sq + (1.0 - self.cfg.gamma) * min(abs(float(m_tree)), 6.0) ** 2
            )
            self._scale_tt_sq = (
                self.cfg.gamma * self._scale_tt_sq + (1.0 - self.cfg.gamma) * min(abs(float(m_tt)), 6.0) ** 2
            )
        self._pos_rate_ema = self.cfg.gamma * self._pos_rate_ema + (1.0 - self.cfg.gamma) * (1.0 if is_disrupt else 0.0)

        w_raw = _sigmoid(log_odds)
        w_target = float(np.clip(w_raw, self.cfg.w_min, self.cfg.w_max))

        delta_w = float(np.clip(w_target - w_used, -self.cfg.max_delta_w, self.cfg.max_delta_w))
        w_next = float(np.clip(w_used + delta_w, self.cfg.w_min, self.cfg.w_max))
        self._w_curr = w_next
        self._locked_rank = None
        self._locked_weight = None
        self._locked_scales = None

        rec = {
            "rank": r_eff,
            "shot": None if shot_id is None else int(shot_id),
            "is_disrupt": bool(is_disrupt),
            "w_tt_locked": w_used,
            "w_tt_next": w_next,
            "w_tt_target": w_target,
            "sigma_tree_locked": scale_tr,
            "sigma_tt_locked": scale_tt,
            "delta_w": float(w_next - w_used),
            "m_tree": float(m_tree),
            "m_tt": float(m_tt),
            "l_tree": float(l_tr),
            "l_tt": float(l_tt),
            "skipped": False,
        }
        self.history.append(rec)
        return rec

    def trajectory(self) -> list[tuple[int, float]]:
        """Return compact `[(rank, w_tt_locked), ...]` weight trajectory."""
        return [(int(h["rank"]), round(float(h["w_tt_locked"]), 6)) for h in self.history]

    def summary(self, *, max_traj_points: int = 300) -> dict[str, Any]:
        """Compact JSON-serializable summary of weight dynamics for runtime reports."""
        ws = np.asarray([float(h["w_tt_locked"]) for h in self.history], dtype=np.float64)
        traj_full = self.trajectory()
        if len(traj_full) > max_traj_points >= 4:
            idx = np.unique(np.linspace(0, len(traj_full) - 1, max_traj_points, dtype=int))
            traj_compact = [list(traj_full[int(i)]) for i in idx]
        else:
            traj_compact = [list(p) for p in traj_full]

        def _slice_mean(lo: int, hi: int) -> float | None:
            if len(ws) <= lo:
                return None
            sub = ws[lo : min(hi, len(ws))]
            return float(np.mean(sub)) if len(sub) > 0 else None

        cur_scales = self.current_scales
        return {
            "config": self.cfg.serialize(),
            "n_shots": len(self.history),
            "n_updates": int(self._n_updates),
            "n_skipped": int(self._n_skipped),
            "w_init": float(self.cfg.w_init),
            "w_start": float(ws[0]) if len(ws) > 0 else float(self.current_weight),
            "w_final": float(self.current_weight),
            "sigma_tree_final": float(cur_scales[0]),
            "sigma_tt_final": float(cur_scales[1]),
            "w_mean": float(np.mean(ws)) if len(ws) > 0 else float(self.current_weight),
            "w_std": float(np.std(ws)) if len(ws) > 0 else 0.0,
            "w_min_obs": float(np.min(ws)) if len(ws) > 0 else float(self.current_weight),
            "w_max_obs": float(np.max(ws)) if len(ws) > 0 else float(self.current_weight),
            "w_first_20_mean": _slice_mean(0, 20),
            "w_first_50_mean": _slice_mean(0, 50),
            "w_51_150_mean": _slice_mean(50, 150),
            "w_after_150_mean": _slice_mean(150, len(ws)),
            "trajectory_sampled": traj_compact,
        }


# ---------------------------------------------------------------------------
# Dual-Timescale (v7) Config, Intra-Shot 5 ms Weight Modulator & Unified Wrapper
# ---------------------------------------------------------------------------


@dataclass
class DualTimescaleWeightConfig:
    """Configuration for strictly causal dual-timescale fusion `w_tt(k, t)` (v7).

    Supports clean 2x2 ablation across:
      - `use_inter_weight`: inter-shot Hedge weight & scale adaptation across shots `1..k-1`
      - `use_intra_weight`: intra-shot 5 ms strictly causal weight modulation within shot `k`
    """

    # 2x2 ablation switches
    use_inter_weight: bool = True
    use_intra_weight: bool = True

    # Inter-shot Hedge defaults (v7.1 anti-saturation + scale-standardized calibration)
    w_init: float = 0.30
    w_min: float = 0.06
    w_max: float = 0.55
    gamma: float = 0.985
    eta: float = 0.65
    max_delta_w: float = 0.05
    alpha_target: float = 0.158
    margin_clip: float = 4.0
    fp_cost_scale: float = 0.22
    init_margin_scale: float = 1.5
    min_margin_scale: float = 0.5
    init_pos_rate: float = 0.30
    min_class_rate: float = 0.15
    use_scale_standardized_blend: bool = True
    entropy_pull: float = 0.03
    recall_miss_weight: float = 1.40
    op_risk_weight: float = 0.35
    init_margin_scale_tree: float | None = None
    init_margin_scale_tt: float | None = None

    # Intra-shot 5 ms causal modulator parameters
    cons_ewma_tau_ms: float = 25.0
    cons_eps: float = 0.25
    cons_horizon_steps: int = 4
    ramp_short_steps: int = 4
    ramp_long_steps: int = 8
    ramp_slope_thr: float = 0.05
    step_jump_thr: float = 0.25
    min_persist_steps: int = 3
    lead_quiet_gate: float = -0.25
    intra_smooth_tau_ms: float = 15.0
    max_delta_logit: float = 0.45
    coef_cons: float = 0.25
    coef_regime: float = 0.35
    coef_lead: float = 0.40
    step_dt_ms: float = 5.0

    def __post_init__(self) -> None:
        # Delegate inter-shot checks to OnlineHedgeConfig
        self.to_hedge_config()
        if self.cons_ewma_tau_ms < 0.0 or self.intra_smooth_tau_ms < 0.0:
            raise ValueError("Require cons_ewma_tau_ms >= 0 and intra_smooth_tau_ms >= 0")
        if self.cons_eps <= 0.0:
            raise ValueError("Require cons_eps > 0")
        if self.cons_horizon_steps < 1 or self.ramp_short_steps < 1 or self.ramp_long_steps < 1:
            raise ValueError("Require horizon/ramp step counts >= 1")
        if self.min_persist_steps < 1:
            raise ValueError("Require min_persist_steps >= 1")
        if self.max_delta_logit < 0.0:
            raise ValueError("Require max_delta_logit >= 0")
        if self.step_dt_ms <= 0.0:
            raise ValueError("Require step_dt_ms > 0")

    def to_hedge_config(self) -> OnlineHedgeConfig:
        """Build the inter-shot `OnlineHedgeConfig` matching these hyperparameters."""
        return OnlineHedgeConfig(
            w_init=self.w_init,
            w_min=self.w_min,
            w_max=self.w_max,
            gamma=self.gamma,
            eta=self.eta,
            max_delta_w=self.max_delta_w,
            alpha_target=self.alpha_target,
            margin_clip=self.margin_clip,
            fp_cost_scale=self.fp_cost_scale,
            init_margin_scale=self.init_margin_scale,
            min_margin_scale=self.min_margin_scale,
            init_pos_rate=self.init_pos_rate,
            min_class_rate=self.min_class_rate,
            use_scale_standardized_blend=self.use_scale_standardized_blend,
            entropy_pull=self.entropy_pull,
            recall_miss_weight=self.recall_miss_weight,
            op_risk_weight=self.op_risk_weight,
            init_margin_scale_tree=self.init_margin_scale_tree,
            init_margin_scale_tt=self.init_margin_scale_tt,
        )

    def serialize(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DualTimescaleWeightConfig:
        valid = set(cls().serialize().keys())
        return cls(**{k: v for k, v in data.items() if k in valid})


def _fast_causal_ewma_1d(
    times: np.ndarray | None,
    values: np.ndarray,
    tau_ms: float,
    *,
    default_dt_ms: float = 5.0,
) -> np.ndarray:
    """Strictly causal O(G) EWMA preserving bit-exact prefix invariance (`diff == 0.0`)."""
    n = len(values)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    x = np.where(np.isfinite(values), values, 0.0).astype(np.float64, copy=False)
    if tau_ms <= 0.0 or n == 1:
        return x.copy()
    if times is None:
        alpha = 1.0 - math.exp(-float(default_dt_ms) / float(tau_ms))
        zi = np.array([(1.0 - alpha) * float(x[0])], dtype=np.float64)
        out, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], x, zi=zi)
        out[0] = float(x[0])
        return out
    t_arr = np.asarray(times, dtype=np.float64)
    if len(t_arr) != n:
        raise ValueError(f"times length {len(t_arr)} != values length {n}")
    dt = np.maximum(0.0, np.diff(t_arr))
    alphas = np.where(dt > 0.0, 1.0 - np.exp(-dt * (1000.0 / float(tau_ms))), 1.0)
    out = np.empty(n, dtype=np.float64)
    cur = float(x[0])
    out[0] = cur
    for i, (xi, ai) in enumerate(zip(x.tolist()[1:], alphas.tolist()), 1):
        cur = ai * xi + (1.0 - ai) * cur
        out[i] = cur
    return out


def _extract_1d_aux_trace(
    trace_map: Mapping[str, Any] | None,
    key: str,
    length: int,
) -> np.ndarray | None:
    """Safely extract and sanitize a 1D causal auxiliary trace of exact length `length`."""
    if trace_map is None or key not in trace_map or trace_map[key] is None:
        return None
    arr = np.asarray(trace_map[key], dtype=np.float64)
    if arr.ndim != 1 or len(arr) != length:
        return None
    return np.where(np.isfinite(arr), arr, 0.0)


def _sanitize_pathway_matrix(p_mat: np.ndarray | None, length: int) -> np.ndarray | None:
    if p_mat is None:
        return None
    arr = np.asarray(p_mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != length or arr.shape[1] == 0:
        raise ValueError(f"Expected 2D pathway array ({length}, P), got shape {arr.shape}")
    return np.where(np.isfinite(arr), arr, 0.0)


class IntraShotWeightModulator:
    """Strictly causal 5 ms intra-shot weight modulator producing `w_tt(k, t)` in O(G) time.

    Combines three strictly `<= t` signals around the pre-shot locked `w_inter(k)` in log-odds space:
      1. `s_cons(t)`: `H=20ms` delayed-arrival linear extrapolation self-consistency ratio.
      2. `s_regime(t)`: multi-pathway coherent 20-40ms ramp (`PhysTT`) vs fast VDE/step jump (`PhysTree`).
      3. `s_lead(t)`: causal persistence counter (`>= 2` consecutive 5ms steps with positive margin
         and non-negative derivative), filtering single-step noise spikes.
    """

    def __init__(self, config: DualTimescaleWeightConfig | None = None, **overrides: Any) -> None:
        if config is None:
            self.cfg = DualTimescaleWeightConfig(**overrides)
        elif overrides:
            base = config.serialize()
            base.update(overrides)
            self.cfg = DualTimescaleWeightConfig(**base)
        else:
            self.cfg = DualTimescaleWeightConfig(**config.serialize())

    def modulate(
        self,
        *,
        w_inter: float,
        m_tr: np.ndarray,
        m_tt: np.ndarray,
        p_tr: np.ndarray | None = None,
        p_tt: np.ndarray | None = None,
        times_grid: np.ndarray | None = None,
        fast_state_trace: Mapping[str, Any] | None = None,
        fast_state_trace_tr: Mapping[str, Any] | None = None,
        fast_state_trace_tt: Mapping[str, Any] | None = None,
        use_intra_weight: bool | None = None,
    ) -> dict[str, Any]:
        """Compute strictly causal 5 ms `w_tt_trace`, `z_fused`, and audit statistics."""
        m_tr_raw = np.asarray(m_tr, dtype=np.float64)
        m_tt_raw = np.asarray(m_tt, dtype=np.float64)
        if m_tr_raw.ndim != 1 or m_tt_raw.ndim != 1 or len(m_tr_raw) != len(m_tt_raw):
            raise ValueError("m_tr and m_tt must be 1D arrays of equal length")
        g = len(m_tr_raw)
        w_base = float(np.clip(float(w_inter), self.cfg.w_min, self.cfg.w_max))

        if g == 0:
            empty_f = np.empty(0, dtype=np.float64)
            empty_i = np.empty(0, dtype=np.int64)
            return {
                "w_tt_trace": empty_f,
                "z_fused": empty_f.copy(),
                "audit": {
                    "w_inter_locked": w_base,
                    "w_intra_mean": w_base,
                    "w_intra_min": w_base,
                    "w_intra_max": w_base,
                    "w_intra_std": 0.0,
                    "w_intra_at_peak": w_base,
                },
                "signals": {
                    "s_cons": empty_f.copy(),
                    "s_regime": empty_f.copy(),
                    "s_lead": empty_f.copy(),
                    "delta_logit": empty_f.copy(),
                    "persist_tr": empty_i,
                    "persist_tt": empty_i.copy(),
                },
            }

        m_tr_s = np.where(np.isfinite(m_tr_raw), m_tr_raw, 0.0)
        m_tt_s = np.where(np.isfinite(m_tt_raw), m_tt_raw, 0.0)
        intra_active = self.cfg.use_intra_weight if use_intra_weight is None else bool(use_intra_weight)

        if not intra_active:
            w_trace = np.full(g, w_base, dtype=np.float64)
            z_fused = (1.0 - w_trace) * m_tr_s + w_trace * m_tt_s
            zeros_f = np.zeros(g, dtype=np.float64)
            zeros_i = np.zeros(g, dtype=np.int64)
            return {
                "w_tt_trace": w_trace,
                "z_fused": z_fused,
                "audit": {
                    "w_inter_locked": w_base,
                    "w_intra_mean": w_base,
                    "w_intra_min": w_base,
                    "w_intra_max": w_base,
                    "w_intra_std": 0.0,
                    "w_intra_at_peak": w_base,
                },
                "signals": {
                    "s_cons": zeros_f,
                    "s_regime": zeros_f.copy(),
                    "s_lead": zeros_f.copy(),
                    "delta_logit": zeros_f.copy(),
                    "persist_tr": zeros_i,
                    "persist_tt": zeros_i.copy(),
                },
            }

        p_tr_s = _sanitize_pathway_matrix(p_tr, g)
        p_tt_s = _sanitize_pathway_matrix(p_tt, g)

        # Optional strictly causal auxiliary traces (from fast_state_trace)
        aux_ramp_coh = _extract_1d_aux_trace(fast_state_trace, "intra_ramp_coh_trace", g)
        if aux_ramp_coh is None:
            aux_ramp_coh = _extract_1d_aux_trace(fast_state_trace_tt, "intra_ramp_coh_trace", g)
        aux_vde_rate = _extract_1d_aux_trace(fast_state_trace, "intra_vde_rate_trace", g)
        if aux_vde_rate is None:
            aux_vde_rate = _extract_1d_aux_trace(fast_state_trace_tt, "intra_vde_rate_trace", g)
        aux_res_tr = _extract_1d_aux_trace(fast_state_trace, "pred_residual_tr", g)
        if aux_res_tr is None:
            aux_res_tr = _extract_1d_aux_trace(fast_state_trace_tr, "pred_residual", g)
        aux_res_tt = _extract_1d_aux_trace(fast_state_trace, "pred_residual_tt", g)
        if aux_res_tt is None:
            aux_res_tt = _extract_1d_aux_trace(fast_state_trace_tt, "pred_residual", g)

        # 1) Delayed-arrival H=20ms extrapolation self-consistency ratio s_cons(t)
        h = int(self.cfg.cons_horizon_steps)
        h2 = 2 * h
        e_tr = np.zeros(g, dtype=np.float64)
        e_tt = np.zeros(g, dtype=np.float64)
        if g > h2:
            e_tr[h2:] = np.abs(m_tr_s[h2:] - (2.0 * m_tr_s[h:-h] - m_tr_s[:-h2]))
            e_tt[h2:] = np.abs(m_tt_s[h2:] - (2.0 * m_tt_s[h:-h] - m_tt_s[:-h2]))
        if aux_res_tr is not None:
            e_tr = e_tr + 0.5 * np.abs(aux_res_tr)
        if aux_res_tt is not None:
            e_tt = e_tt + 0.5 * np.abs(aux_res_tt)

        ema_e_tr = _fast_causal_ewma_1d(
            times_grid, e_tr, self.cfg.cons_ewma_tau_ms, default_dt_ms=self.cfg.step_dt_ms
        )
        ema_e_tt = _fast_causal_ewma_1d(
            times_grid, e_tt, self.cfg.cons_ewma_tau_ms, default_dt_ms=self.cfg.step_dt_ms
        )
        s_cons = np.tanh((ema_e_tr - ema_e_tt) / (ema_e_tr + ema_e_tt + float(self.cfg.cons_eps)))

        # 2) Multi-pathway coherent 20-40ms slow ramp (PhysTT) vs fast VDE/step jump (PhysTree)
        k_s = int(self.cfg.ramp_short_steps)
        k_l = int(self.cfg.ramp_long_steps)
        if p_tr_s is not None and p_tt_s is not None and p_tr_s.shape[1] == p_tt_s.shape[1]:
            p_avg = 0.5 * (p_tr_s + p_tt_s)
        elif p_tt_s is not None:
            p_avg = p_tt_s
        else:
            p_avg = p_tr_s

        if p_avg is not None:
            dp_s = np.zeros_like(p_avg)
            dp_l = np.zeros_like(p_avg)
            if g > k_s:
                dp_s[k_s:] = p_avg[k_s:] - p_avg[:-k_s]
            if g > k_l:
                dp_l[k_l:] = p_avg[k_l:] - p_avg[:-k_l]
            slope_j = np.clip(
                np.minimum(dp_s, 0.5 * dp_l) / max(1e-6, float(self.cfg.ramp_slope_thr)),
                0.0,
                1.0,
            )
            n_rising = np.sum(slope_j, axis=1)
            p_dim = max(2, p_avg.shape[1])
            coh_frac = np.clip((n_rising - 1.0) / float(p_dim - 1), 0.0, 1.0)
        else:
            coh_frac = np.zeros(g, dtype=np.float64)

        if aux_ramp_coh is not None:
            coh_frac = np.maximum(coh_frac, np.clip(aux_ramp_coh, 0.0, 1.0))

        dm_tt_s = np.zeros(g, dtype=np.float64)
        if g > k_s:
            dm_tt_s[k_s:] = np.clip((m_tt_s[k_s:] - m_tt_s[:-k_s]) / 0.20, 0.0, 1.0)
        ramp_drive = coh_frac * dm_tt_s

        dm_tr_1 = np.zeros(g, dtype=np.float64)
        if g > 1:
            dm_tr_1[1:] = np.abs(m_tr_s[1:] - m_tr_s[:-1])
        dp12_jump = np.zeros(g, dtype=np.float64)
        if p_tr_s is not None and p_tr_s.shape[1] >= 2 and g > 1:
            dp12_jump[1:] = np.maximum(0.0, np.max(p_tr_s[1:, :2] - p_tr_s[:-1, :2], axis=1))
        jump_mag = np.maximum(dm_tr_1, dp12_jump)
        if aux_vde_rate is not None:
            jump_mag = np.maximum(jump_mag, np.clip(aux_vde_rate, 0.0, 2.0))
        step_mag = np.clip((jump_mag - float(self.cfg.step_jump_thr)) / 0.55, 0.0, 1.0)
        tr_leads = np.clip((m_tr_s - m_tt_s + 0.05) / 0.45, 0.0, 1.0)
        step_drive = step_mag * tr_leads
        s_regime = np.clip(ramp_drive - step_drive, -1.0, 1.0)

        # 3) Strictly causal persistent precursor protective tilt (>= min_persist_steps consecutive 5ms steps)
        idx = np.arange(g, dtype=np.int64)
        nondec_tr = np.concatenate(([False], m_tr_s[1:] >= m_tr_s[:-1]))
        nondec_tt = np.concatenate(([False], m_tt_s[1:] >= m_tt_s[:-1]))
        cond_tr = (m_tr_s > 0.0) & nondec_tr
        cond_tt = (m_tt_s > 0.0) & nondec_tt
        persist_tr = idx - np.maximum.accumulate(np.where(~cond_tr, idx, -1))
        persist_tt = idx - np.maximum.accumulate(np.where(~cond_tt, idx, -1))

        min_p = int(self.cfg.min_persist_steps)
        lead_tr = np.where(
            persist_tr >= min_p,
            np.tanh(np.maximum(m_tr_s, 0.0)) * np.minimum(persist_tr.astype(np.float64) / 4.0, 1.0),
            0.0,
        )
        lead_tt = np.where(
            persist_tt >= min_p,
            np.tanh(np.maximum(m_tt_s, 0.0)) * np.minimum(persist_tt.astype(np.float64) / 4.0, 1.0),
            0.0,
        )
        # Strictly symmetric precursor tilt, gated off when both branches are deep in the quiet safe zone
        out_of_quiet = np.maximum(m_tr_s, m_tt_s) > float(self.cfg.lead_quiet_gate)
        s_lead = np.where(out_of_quiet, np.clip(lead_tt - lead_tr, -1.0, 1.0), 0.0)

        # Combine in log-odds space -> causal EWMA -> delta_logit clamp -> [w_min, w_max]
        raw_delta = (
            float(self.cfg.coef_cons) * s_cons
            + float(self.cfg.coef_regime) * s_regime
            + float(self.cfg.coef_lead) * s_lead
        )
        smooth_delta = _fast_causal_ewma_1d(
            times_grid, raw_delta, self.cfg.intra_smooth_tau_ms, default_dt_ms=self.cfg.step_dt_ms
        )
        delta_logit = np.clip(
            smooth_delta, -float(self.cfg.max_delta_logit), float(self.cfg.max_delta_logit)
        )
        logit_base = math.log(w_base / (1.0 - w_base))
        logit_t = np.clip(logit_base + delta_logit, -30.0, 30.0)
        w_trace = np.clip(1.0 / (1.0 + np.exp(-logit_t)), self.cfg.w_min, self.cfg.w_max)
        z_fused = (1.0 - w_trace) * m_tr_s + w_trace * m_tt_s

        peak_idx = int(np.argmax(z_fused))
        return {
            "w_tt_trace": w_trace,
            "z_fused": z_fused,
            "audit": {
                "w_inter_locked": w_base,
                "w_intra_mean": float(np.mean(w_trace)),
                "w_intra_min": float(np.min(w_trace)),
                "w_intra_max": float(np.max(w_trace)),
                "w_intra_std": float(np.std(w_trace)),
                "w_intra_at_peak": float(w_trace[peak_idx]),
            },
            "signals": {
                "s_cons": s_cons,
                "s_regime": s_regime,
                "s_lead": s_lead,
                "delta_logit": delta_logit,
                "persist_tr": persist_tr,
                "persist_tt": persist_tt,
            },
        }


class DualTimescaleFusionWeighter:
    """Unified strictly causal dual-timescale fusion weighter `w_tt(k, t)` (v7).

    Coordinates:
      - Inter-shot `CausalOnlineHedgeWeighter` (when `use_inter_weight=True`): locks `w_inter(k)`
        and causal scales `(sigma_tree_k, sigma_tt_k)` from revealed shots `1..k-1`.
      - Intra-shot `IntraShotWeightModulator` (when `use_intra_weight=True`): modulates `w_tt(k, t)`
        step-by-step at 5 ms resolution around `w_inter(k)` using strictly `<= t` signals.

    Supports exact 2x2 ablation quadrants:
      - `A0`: `use_inter_weight=False, use_intra_weight=False` (constant `w_init`)
      - `A1`: `use_inter_weight=False, use_intra_weight=True`  (`w_inter=w_init`, 0 reveals, intra varies)
      - `A2`: `use_inter_weight=True,  use_intra_weight=False` (inter adapts, intra constant `w_inter`)
      - `A3`: `use_inter_weight=True,  use_intra_weight=True`  (both inter & intra adapt)
    """

    def __init__(
        self,
        config: DualTimescaleWeightConfig | OnlineHedgeConfig | None = None,
        **overrides: Any,
    ) -> None:
        if config is None:
            self.cfg = DualTimescaleWeightConfig(**overrides)
        elif isinstance(config, OnlineHedgeConfig):
            base = config.serialize()
            base.update(overrides)
            self.cfg = DualTimescaleWeightConfig.from_dict(base)
        else:
            base = config.serialize()
            base.update(overrides)
            self.cfg = DualTimescaleWeightConfig(**base)

        self.inter_weighter = CausalOnlineHedgeWeighter(self.cfg.to_hedge_config())
        self.intra_modulator = IntraShotWeightModulator(self.cfg)

    @property
    def use_inter_weight(self) -> bool:
        return bool(self.cfg.use_inter_weight)

    @property
    def use_intra_weight(self) -> bool:
        return bool(self.cfg.use_intra_weight)

    @property
    def ablation_quadrant(self) -> str:
        if self.cfg.use_inter_weight and self.cfg.use_intra_weight:
            return "A3"
        if self.cfg.use_inter_weight and not self.cfg.use_intra_weight:
            return "A2"
        if not self.cfg.use_inter_weight and self.cfg.use_intra_weight:
            return "A1"
        return "A0"

    @property
    def current_weight(self) -> float:
        return self.inter_weighter.current_weight

    @property
    def current_scales(self) -> tuple[float, float]:
        return self.inter_weighter.current_scales

    @property
    def locked_scales(self) -> tuple[float, float]:
        return self.inter_weighter.locked_scales

    @property
    def n_updates(self) -> int:
        return self.inter_weighter.n_updates

    def lock(self, rank: int) -> float:
        """Lock pre-shot `w_inter(k)` and `(sigma_tree_k, sigma_tt_k)` BEFORE scoring Shot `k`."""
        return self.inter_weighter.lock(rank)

    def lock_with_scales(self, rank: int) -> tuple[float, float, float]:
        """Lock and return `(w_inter_k, sigma_tree_k, sigma_tt_k)` BEFORE scoring Shot `k`."""
        return self.inter_weighter.lock_with_scales(rank)

    def fuse_shot(
        self,
        *,
        z_tr: np.ndarray | None = None,
        z_tt: np.ndarray | None = None,
        tau_tr: float = 0.0,
        tau_tt: float = 0.0,
        m_tr: np.ndarray | None = None,
        m_tt: np.ndarray | None = None,
        p_tr: np.ndarray | None = None,
        p_tt: np.ndarray | None = None,
        times_grid: np.ndarray | None = None,
        fast_state_trace: Mapping[str, Any] | None = None,
        fast_state_trace_tr: Mapping[str, Any] | None = None,
        fast_state_trace_tt: Mapping[str, Any] | None = None,
        margins_already_standardized: bool = False,
        rank: int | None = None,
    ) -> dict[str, Any]:
        """Score Shot `k` strictly causally using locked `w_inter(k)` and `(sigma_tree_k, sigma_tt_k)`."""
        if rank is not None and self.inter_weighter._locked_rank is None:
            self.lock(rank)

        w_inter_k = (
            float(self.inter_weighter._locked_weight)
            if self.inter_weighter._locked_weight is not None
            else self.inter_weighter.current_weight
        )
        sigma_tr_k, sigma_tt_k = self.locked_scales

        if z_tr is not None and z_tt is not None:
            m_tr_arr = np.asarray(z_tr, dtype=np.float64) - float(tau_tr)
            m_tt_arr = np.asarray(z_tt, dtype=np.float64) - float(tau_tt)
        elif m_tr is not None and m_tt is not None:
            m_tr_arr = np.asarray(m_tr, dtype=np.float64)
            m_tt_arr = np.asarray(m_tt, dtype=np.float64)
        else:
            raise ValueError("Provide either (z_tr, z_tt) or (m_tr, m_tt)")

        if self.cfg.use_scale_standardized_blend and not margins_already_standardized:
            m_tr_eff = m_tr_arr / max(float(self.cfg.min_margin_scale), float(sigma_tr_k))
            m_tt_eff = m_tt_arr / max(float(self.cfg.min_margin_scale), float(sigma_tt_k))
        else:
            m_tr_eff = m_tr_arr
            m_tt_eff = m_tt_arr

        mod_res = self.intra_modulator.modulate(
            w_inter=w_inter_k,
            m_tr=m_tr_eff,
            m_tt=m_tt_eff,
            p_tr=p_tr,
            p_tt=p_tt,
            times_grid=times_grid,
            fast_state_trace=fast_state_trace,
            fast_state_trace_tr=fast_state_trace_tr,
            fast_state_trace_tt=fast_state_trace_tt,
            use_intra_weight=self.cfg.use_intra_weight,
        )
        audit = dict(mod_res["audit"])
        audit["sigma_tree_locked"] = float(sigma_tr_k)
        audit["sigma_tt_locked"] = float(sigma_tt_k)
        audit["ablation_quadrant"] = self.ablation_quadrant
        return {
            "w_tt_trace": mod_res["w_tt_trace"],
            "z_fused": mod_res["z_fused"],
            "m_tr_eff": m_tr_eff,
            "m_tt_eff": m_tt_eff,
            "w_inter_locked": float(w_inter_k),
            "sigma_tree_locked": float(sigma_tr_k),
            "sigma_tt_locked": float(sigma_tt_k),
            "audit": audit,
            "signals": mod_res["signals"],
        }

    def reveal_and_update(
        self,
        *,
        m_tree: float,
        m_tt: float,
        is_disrupt: bool,
        rank: int | None = None,
        shot_id: int | None = None,
    ) -> dict[str, Any]:
        """Post-reveal update; freezes `w_inter` when `use_inter_weight=False` while still updating safe-shot scales."""
        return self.inter_weighter.reveal_and_update(
            m_tree=m_tree,
            m_tt=m_tt,
            is_disrupt=is_disrupt,
            rank=rank,
            shot_id=shot_id,
            update_weight=bool(self.cfg.use_inter_weight),
        )

    def summary(self, *, max_traj_points: int = 300) -> dict[str, Any]:
        inter_sum = self.inter_weighter.summary(max_traj_points=max_traj_points)
        return {
            **inter_sum,
            "ablation_quadrant": self.ablation_quadrant,
            "use_inter_weight": bool(self.cfg.use_inter_weight),
            "use_intra_weight": bool(self.cfg.use_intra_weight),
            "dual_config": self.cfg.serialize(),
        }


# ---------------------------------------------------------------------------
# Robustness & Prior-Sensitivity Summary + Publication Plotting Helpers
# ---------------------------------------------------------------------------


def summarize_prior_sensitivity(adaptive_runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute max-minus-min spread across `w_init` priors for AUROC, pAUC10, OpTPR, FPR, and final w_tt."""
    if not adaptive_runs:
        return {}

    def _collect(getter: Any) -> list[float]:
        vals: list[float] = []
        for entry in adaptive_runs.values():
            v = getter(entry)
            if v is not None and math.isfinite(float(v)):
                vals.append(float(v))
        return vals

    def _stats(vals: list[float]) -> dict[str, float | None]:
        if not vals:
            return {"min": None, "max": None, "spread": None, "mean": None}
        return {
            "min": float(min(vals)),
            "max": float(max(vals)),
            "spread": float(max(vals) - min(vals)),
            "mean": float(np.mean(vals)),
        }

    return {
        "n_priors": len(adaptive_runs),
        "timely_auroc": _stats(_collect(lambda e: (e.get("metrics") or {}).get("timely_auroc"))),
        "pauc10_shen": _stats(_collect(lambda e: (e.get("metrics") or {}).get("pauc10_shen"))),
        "operational_tpr": _stats(_collect(lambda e: (e.get("metrics") or {}).get("operational_tpr"))),
        "fpr": _stats(_collect(lambda e: (e.get("metrics") or {}).get("fpr"))),
        "w_final": _stats(
            _collect(
                lambda e: ((e.get("runtime") or {}).get("adaptive_weight_summary") or {}).get("w_final")
            )
        ),
        "w_after_150_mean": _stats(
            _collect(
                lambda e: ((e.get("runtime") or {}).get("adaptive_weight_summary") or {}).get("w_after_150_mean")
            )
        ),
    }


def plot_robustness_weight_trajectory(
    robustness_payload: dict[str, Any],
    out_path: Path,
    *,
    title_prefix: str = "Zero-Target-Tuning Causal Adaptive Fusion w_tt(k)",
) -> Path:
    """Render publication 2x2 plot: adaptive `w_tt(k)` prior convergence & fixed-weight sensitivity."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    streams_map: dict[str, dict[str, Any]] = robustness_payload.get("streams") or {}
    stream_keys = [k for k in ("S4_test723_cold", "reverse_EAST_to_JTEXT_gt30ms") if k in streams_map]
    if not stream_keys:
        stream_keys = list(streams_map.keys())[:2]
    if not stream_keys:
        raise ValueError("robustness_payload contains no stream entries to plot")

    n_cols = len(stream_keys)
    fig, axes = plt.subplots(2, n_cols, figsize=(7.0 * n_cols, 8.6), dpi=160, squeeze=False)
    prior_colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]

    for col, skey in enumerate(stream_keys):
        sdata = streams_map[skey]
        adap_map: dict[str, dict[str, Any]] = sdata.get("adaptive_by_w_init") or {}
        fixed_map: dict[str, dict[str, Any]] = sdata.get("fixed_by_w_tt") or {}
        pretty = sdata.get("label", skey)

        # Top row: Adaptive w_tt(k) trajectories across w_init priors
        ax_top = axes[0, col]
        sorted_adap = sorted(
            adap_map.items(),
            key=lambda kv: float((kv[1].get("runtime") or {}).get("w_tt_init", 0.35)),
        )
        for idx, (_k, entry) in enumerate(sorted_adap):
            rt = entry.get("runtime") or {}
            wsum = rt.get("adaptive_weight_summary") or {}
            traj = wsum.get("trajectory_sampled") or []
            w0 = float(rt.get("w_tt_init", wsum.get("w_init", 0.35)))
            wf = float(wsum.get("w_final", w0))
            auc = (entry.get("metrics") or {}).get("timely_auroc")
            auc_s = f"{auc:.4f}" if auc is not None else "n/a"
            if traj:
                xs = [p[0] for p in traj]
                ys = [p[1] for p in traj]
                ax_top.plot(
                    xs,
                    ys,
                    lw=2.1,
                    color=prior_colors[idx % len(prior_colors)],
                    label=f"w_init={w0:.2f} -> {wf:.2f} (AUC={auc_s})",
                )
        ax_top.set_ylim(0.0, 0.82)
        ax_top.set_xlabel("Chronological Shot Index k")
        ax_top.set_ylabel("Locked Pre-Reveal Weight w_tt(k)")
        ax_top.set_title(f"{pretty}: Adaptive w_tt(k) Trajectory & Prior Convergence")
        ax_top.grid(alpha=0.3)
        ax_top.legend(fontsize=7.8, loc="upper right")

        # Bottom row: Fixed-weight sensitivity curve vs Adaptive prior-invariance band
        ax_bot = axes[1, col]
        sorted_fixed = sorted(
            fixed_map.items(),
            key=lambda kv: float((kv[1].get("runtime") or {}).get("weight_tt", 0.0)),
        )
        fx = [float((v.get("runtime") or {}).get("weight_tt", 0.0)) for _, v in sorted_fixed]
        f_auc = [(v.get("metrics") or {}).get("timely_auroc") or 0.0 for _, v in sorted_fixed]
        f_p10 = [(v.get("metrics") or {}).get("pauc10_shen") or 0.0 for _, v in sorted_fixed]
        f_tpr = [(v.get("metrics") or {}).get("operational_tpr") or 0.0 for _, v in sorted_fixed]
        if fx:
            ax_bot.plot(fx, f_auc, "o-", lw=2.0, color="#1f77b4", label="Fixed w_tt AUROC")
            ax_bot.plot(fx, f_tpr, "s--", lw=1.8, color="#2ca02c", label="Fixed w_tt OpTPR (>30ms)")
            ax_bot.plot(fx, f_p10, "^:", lw=1.8, color="#ff7f0e", label="Fixed w_tt pAUC10")

        if sorted_adap:
            a_aucs = [
                float((v.get("metrics") or {}).get("timely_auroc"))
                for _, v in sorted_adap
                if (v.get("metrics") or {}).get("timely_auroc") is not None
            ]
            a_tprs = [
                float((v.get("metrics") or {}).get("operational_tpr"))
                for _, v in sorted_adap
                if (v.get("metrics") or {}).get("operational_tpr") is not None
            ]
            a_p10s = [
                float((v.get("metrics") or {}).get("pauc10_shen"))
                for _, v in sorted_adap
                if (v.get("metrics") or {}).get("pauc10_shen") is not None
            ]
            x_lo = min(fx) if fx else 0.05
            x_hi = max(fx) if fx else 0.30
            if a_aucs:
                ax_bot.axhspan(min(a_aucs), max(a_aucs), color="#1f77b4", alpha=0.14)
                ax_bot.hlines(
                    float(np.mean(a_aucs)),
                    x_lo,
                    x_hi,
                    colors="#1f77b4",
                    linestyles="-.",
                    lw=2.0,
                    label=f"Adaptive AUROC mean={np.mean(a_aucs):.4f} (spread={max(a_aucs)-min(a_aucs):.4f})",
                )
            if a_tprs:
                ax_bot.axhspan(min(a_tprs), max(a_tprs), color="#2ca02c", alpha=0.12)
                ax_bot.hlines(
                    float(np.mean(a_tprs)),
                    x_lo,
                    x_hi,
                    colors="#2ca02c",
                    linestyles="-.",
                    lw=1.8,
                    label=f"Adaptive OpTPR mean={100*np.mean(a_tprs):.2f}%",
                )
            if a_p10s:
                ax_bot.axhspan(min(a_p10s), max(a_p10s), color="#ff7f0e", alpha=0.12)
                ax_bot.hlines(
                    float(np.mean(a_p10s)),
                    x_lo,
                    x_hi,
                    colors="#ff7f0e",
                    linestyles="-.",
                    lw=1.6,
                    label=f"Adaptive pAUC10 mean={np.mean(a_p10s):.4f}",
                )

        ax_bot.set_xlabel("Fixed Fusion Weight w_tt")
        ax_bot.set_ylabel("Metric Value")
        ax_bot.set_title(f"{pretty}: Fixed-Weight Sensitivity vs Adaptive Band")
        ax_bot.grid(alpha=0.3)
        ax_bot.legend(fontsize=7.2, loc="lower right")

    fig.suptitle(title_prefix, fontsize=12.5)
    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    return out_p


def evaluate_synthetic_coldstart_sequence(
    m_tree_seq: Sequence[float],
    m_tt_seq: Sequence[float],
    is_disrupt_seq: Sequence[bool],
    *,
    w_init: float = 0.35,
    hedge_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run strictly causal online adaptive fusion on a synthetic margin stream (for fast unit tests)."""
    cfg = OnlineHedgeConfig(w_init=w_init, **(hedge_overrides or {}))
    weighter = CausalOnlineHedgeWeighter(cfg)
    fused_margins: list[float] = []
    weights_locked: list[float] = []

    for idx, (m_tr, m_tt, is_d) in enumerate(zip(m_tree_seq, m_tt_seq, is_disrupt_seq), 1):
        w_k = weighter.lock(idx)
        m_f = (1.0 - w_k) * float(m_tr) + w_k * float(m_tt)
        fused_margins.append(m_f)
        weights_locked.append(w_k)
        weighter.reveal_and_update(m_tree=float(m_tr), m_tt=float(m_tt), is_disrupt=bool(is_d), rank=idx)

    return {
        "fused_margins": np.asarray(fused_margins, dtype=np.float64),
        "weights_locked": np.asarray(weights_locked, dtype=np.float64),
        "weighter": weighter,
        "summary": weighter.summary(),
    }

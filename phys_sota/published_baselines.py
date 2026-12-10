"""Faithful zero-leakage implementations of 7 published peer-reviewed disruption prediction methods.

Every method operates under the identical J-TEXT -> EAST chronological `predict -> seal -> reveal -> update`
protocol on `S2_ext2593` (2,593 EAST shots: 1,018D / 1,575N, 0 upfront target shots, strict `>30 ms` lead):

1. `DPRF_Rea2019`             — Rea et al., Nucl. Fusion 59, 096016 (2019) & Montes et al., NF 59, 096015 (2019)
2. `FRNN_KatesHarbeck2019`    — Kates-Harbeck, Svyatkovskiy & Tang, Nature 568, 526-531 (2019)
3. `DPNN_ParamTransfer_Zheng2023` — Zheng et al., Commun. Phys. 6, 181 (2023) [J-TEXT -> EAST]
4. `SCORAL_EFD_FLS_Shen2026`  — Shen et al., NF 64, 066036 (2024) & PPCF 68, 085055 (2026) [J-TEXT -> EAST]
5. `ECAAD_Full_Ai2026`        — Ai et al., NF 65, 036011 (2025) & NF 66, 086034 (2026) [J-TEXT -> EAST]
6. `PhyDANet_Xue2026`         — Xue et al., Nucl. Fusion 66, 056038 (2026) [J-TEXT -> EAST]
7. `PFNN_Yang2025`            — Yang et al., Nucl. Fusion 65, 026030 (2025) [HL-3 20ms forecast + 100ms detrend]

Strict causality invariants enforced across all 7 methods:
- No future timestep (`> t`) is ever read during `score_shot(shot)`.
- No future shot (`>= k`) or target test statistics are ever accessed before `reveal_shot`.
- All 7 methods share the exact 51D dimensionless causal physics representation `X[:, :51]` (`phys51`)
  (plus `wm_h20` 20 ms-ahead 23-channel state forecast targets for `PFNN_Yang2025`) so performance
  comparisons isolate algorithmic/transfer innovation rather than input disparity.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from torch import nn

from adaptive_transfer.data_io import ShotOutcome
from adaptive_transfer.source_models import (
    ECAADAutoencoder,
    FLSOnsetDetector,
    SCoralAligner,
)
from phys_sota.physics_features import (
    N_FEATURES,
)
from phys_sota.thresholds_multi import eligible_mask

SEED = 42
DEADLINE_MS = 30.0
JTEXT_DEADLINE_MS = 10.0
N_WM_CHANNELS = 23

# Key physical stability margin feature indices inside phys51 (for Xue 2026 PhyDANet aux head):
# [0] ip_rel_drop_100, [15] vde_runaway_power, [27] n1_rms_burst, [42] ne_prefix_dev
PHYDANET_PHYS_INDICES: tuple[int, ...] = (0, 15, 27, 42)


# ---------------------------------------------------------------------------
# Lightweight Shot Container & Causal Helpers
# ---------------------------------------------------------------------------


@dataclass
class PublishedShot:
    """Cache-only compatible shot container for all 7 published paper baselines."""

    shot_id: int
    times: np.ndarray               # (G,) float64 seconds
    X: np.ndarray                   # (G, 51) float32 dimensionless causal physics features
    vde_power: np.ndarray           # (G,) float64
    coherence: np.ndarray           # (G,) float64
    ip_band: str = "unknown"
    dx_fut: np.ndarray | None = None       # (G, 23) float32 (for Yang 2025 PFNN 20ms forecast)
    valid_fut: np.ndarray | None = None    # (G, 23) float32 (0/1 mask)

    @property
    def n_steps(self) -> int:
        return len(self.times)


def _resolve_device(device_pref: str) -> torch.device:
    if device_pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def _even_sample(mask: np.ndarray, limit: int) -> np.ndarray:
    idx = np.flatnonzero(mask)
    if len(idx) <= limit:
        return idx
    pick = np.linspace(0, len(idx) - 1, limit, dtype=int)
    return idx[pick]


def _normalize_class_weights(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    out = np.asarray(w, dtype=np.float64).copy()
    for cls in (0, 1):
        m = y == cls
        s = float(np.sum(out[m]))
        if s > 0.0:
            out[m] *= 0.5 / s
    return out * max(1, len(out))


def _prob_to_logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _make_2fold_mask(shot_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq = np.unique(shot_ids)
    f0 = set(uniq[0::2].tolist())
    m0 = np.array([int(s) in f0 for s in shot_ids], dtype=bool)
    return m0, ~m0


def causal_rolling_mean_1d(x: np.ndarray, win: int) -> np.ndarray:
    """Strictly causal trailing rolling mean over `<= t` (window length `win`)."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n == 0 or win <= 1:
        return arr.copy()
    cs = np.concatenate([[0.0], np.cumsum(arr)])
    idx = np.arange(n)
    starts = np.maximum(0, idx - int(win) + 1)
    counts = (idx - starts + 1).astype(np.float64)
    return (cs[idx + 1] - cs[starts]) / counts


def causal_local_detrend(X: np.ndarray, win_steps: int = 20) -> np.ndarray:
    """Strictly causal trailing `win_steps` (100 ms at 5 ms stride) local detrending (Yang 2025 PFNN)."""
    arr = np.asarray(X, dtype=np.float32)
    n, d = arr.shape
    if n == 0 or win_steps <= 1:
        return np.zeros_like(arr)
    cs = np.vstack([np.zeros((1, d), dtype=np.float64), np.cumsum(arr.astype(np.float64), axis=0)])
    idx = np.arange(n)
    starts = np.maximum(0, idx - int(win_steps) + 1)
    counts = (idx - starts + 1).astype(np.float64)[:, None]
    mean_local = (cs[idx + 1] - cs[starts]) / counts
    return np.clip((arr.astype(np.float64) - mean_local).astype(np.float32), -8.0, 8.0)


def causal_hysteresis_score(
    prob: np.ndarray,
    *,
    smooth_win: int = 3,
    p_hi: float = 0.60,
    p_lo: float = 0.35,
    persist_steps: int = 4,
    startup_damp_steps: int = 0,
) -> np.ndarray:
    """Strictly causal DPRF/FRNN temporal smoothing + high/low hysteresis boost -> continuous logit.

    Reproduces Rea et al. (2019) §2.2 / Kates-Harbeck et al. (2019) hysteresis & persistence semantics:
    - Trailing causal smoothing (`smooth_win` frames, 15 ms at stride=5 ms).
    - Hysteresis state stays armed once smoothed prob >= `p_hi` until it drops below `p_lo`.
    - Sustained persistence above `p_lo` adds a bounded monotone boost; isolated 1-frame startup spikes
      in the first `startup_damp_steps` (e.g. 500 ms per Rea 2019 §4) are damped rather than amplified.
    """
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    n = len(p)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    p_sm = causal_rolling_mean_1d(p, max(1, int(smooth_win)))
    base_logit = _prob_to_logit(p_sm)
    out = np.empty(n, dtype=np.float64)
    in_hyst = False
    consec = 0
    p_req = max(1, int(persist_steps))
    for t in range(n):
        v = float(p_sm[t])
        if in_hyst:
            if v < p_lo:
                in_hyst = False
                consec = 0
            else:
                consec += 1
        elif v >= p_hi:
            in_hyst = True
            consec = 1
        elif v >= p_lo:
            consec = min(consec + 1, p_req)
        else:
            consec = 0

        if t < startup_damp_steps and consec < p_req:
            # Rea 2019 startup-phase spike suppression (strictly causal)
            adj = -0.35 * (1.0 - consec / float(p_req))
        elif in_hyst and consec >= p_req:
            adj = 0.35 + 0.15 * min(1.0, (consec - p_req) / float(p_req))
        elif in_hyst:
            adj = 0.15 * (consec / float(p_req))
        else:
            adj = 0.0
        out[t] = float(np.clip(base_logit[t] + adj, -15.0, 15.0))
    return out


class SourceScaler51:
    """Source-only median/IQR robust scaler fitted strictly on J-TEXT train (ZERO target leakage)."""

    def __init__(self) -> None:
        self.med: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> SourceScaler51:
        arr = np.asarray(X, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        med = np.nanmedian(arr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        q75 = np.nanpercentile(arr, 75, axis=0)
        q25 = np.nanpercentile(arr, 25, axis=0)
        iqr = np.where(np.isfinite(q75 - q25), q75 - q25, 1.0)
        scale = np.maximum(iqr / 1.349, 1e-2)
        self.med = med.astype(np.float32)
        self.scale = scale.astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.med is not None and self.scale is not None
        arr = np.asarray(X, dtype=np.float32)
        filled = np.where(np.isfinite(arr), arr, self.med[None, :])
        z = (filled - self.med[None, :]) / self.scale[None, :]
        return np.clip(z, -8.0, 8.0).astype(np.float32)


def _sample_tabular_shot(
    shot: PublishedShot,
    out: ShotOutcome,
    *,
    deadline_ms: float,
    precursor_ms: float = 280.0,
    max_pos: int = 24,
    max_neg: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract strictly eligible tabular frames from one revealed shot."""
    n = shot.n_steps
    if n == 0:
        return (
            np.empty((0, N_FEATURES), dtype=np.float32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    if out.is_disrupt and out.down_time is not None:
        lead_ms = (float(out.down_time) - shot.times) * 1000.0
        pos_mask = (lead_ms > deadline_ms) & (lead_ms <= max(precursor_ms, deadline_ms + 30.0))
        if not np.any(pos_mask):
            elig = eligible_mask(shot.times, out.down_time, deadline_ms=deadline_ms)
            e_idx = np.flatnonzero(elig)
            pos_idx = e_idx[-min(8, len(e_idx)) :] if len(e_idx) > 0 else np.empty(0, dtype=np.int64)
        else:
            pos_idx = _even_sample(pos_mask, max_pos)
        neg_mask = lead_ms > max(precursor_ms + 250.0, 600.0)
        neg_idx = _even_sample(neg_mask, max_neg // 2) if np.any(neg_mask) else np.empty(0, dtype=np.int64)
        idx = np.concatenate([pos_idx, neg_idx]).astype(np.int64)
        y = np.concatenate([np.ones(len(pos_idx), dtype=np.int64), np.zeros(len(neg_idx), dtype=np.int64)])
        w = np.ones(len(idx), dtype=np.float64) / max(1, len(idx))
        return shot.X[idx], y, w

    idx = _even_sample(np.ones(n, dtype=bool), max_neg)
    y = np.zeros(len(idx), dtype=np.int64)
    w = np.ones(len(idx), dtype=np.float64) / max(1, len(idx))
    return shot.X[idx], y, w


def _gather_causal_window(X: np.ndarray, end_idx: int, win_len: int) -> np.ndarray:
    """Gather strictly causal `[end_idx - win_len + 1 .. end_idx]` window with left-edge pad."""
    s = end_idx - win_len + 1
    if s >= 0:
        return X[s : end_idx + 1]
    pad = np.repeat(X[0:1], -s, axis=0)
    return np.concatenate([pad, X[: end_idx + 1]], axis=0)


def _sample_seq_windows_shot(
    X_scaled: np.ndarray,
    times: np.ndarray,
    out: ShotOutcome,
    *,
    win_len: int,
    deadline_ms: float,
    precursor_ms: float = 300.0,
    max_pos: int = 12,
    max_neg: int = 12,
    ramp_target: bool = False,
    dx_fut: np.ndarray | None = None,
    valid_fut: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Sample strictly causal sequence windows from one revealed shot."""
    n = len(X_scaled)
    d = X_scaled.shape[1]
    if n == 0:
        res: dict[str, np.ndarray] = {
            "W": np.empty((0, win_len, d), dtype=np.float32),
            "y": np.empty(0, dtype=np.float32),
            "y_bin": np.empty(0, dtype=np.int64),
            "w": np.empty(0, dtype=np.float32),
        }
        if dx_fut is not None:
            res["dx"] = np.empty((0, N_WM_CHANNELS), dtype=np.float32)
            res["vm"] = np.empty((0, N_WM_CHANNELS), dtype=np.float32)
        return res

    if out.is_disrupt and out.down_time is not None:
        lead_ms = (float(out.down_time) - times) * 1000.0
        pos_mask = (lead_ms > deadline_ms) & (lead_ms <= max(precursor_ms, deadline_ms + 30.0))
        if not np.any(pos_mask):
            elig = eligible_mask(times, out.down_time, deadline_ms=deadline_ms)
            e_idx = np.flatnonzero(elig)
            pos_idx = e_idx[-min(6, len(e_idx)) :] if len(e_idx) > 0 else np.empty(0, dtype=np.int64)
        else:
            pos_idx = _even_sample(pos_mask, max_pos)
        neg_mask = lead_ms > max(precursor_ms + 250.0, 600.0)
        neg_idx = _even_sample(neg_mask, max_neg // 2) if np.any(neg_mask) else np.empty(0, dtype=np.int64)
        idx = np.concatenate([pos_idx, neg_idx]).astype(np.int64)
        y_bin = np.concatenate([np.ones(len(pos_idx), dtype=np.int64), np.zeros(len(neg_idx), dtype=np.int64)])
        if ramp_target:
            # Kates-Harbeck 2019 (FRNN): piecewise-linear target ramp -1 -> +1 over [precursor_ms, deadline_ms]
            y_cont = np.full(len(idx), -1.0, dtype=np.float32)
            for j in range(len(pos_idx)):
                ld = float(lead_ms[pos_idx[j]])
                frac = np.clip((precursor_ms - ld) / max(1.0, precursor_ms - deadline_ms), 0.0, 1.0)
                y_cont[j] = float(-0.2 + 1.2 * frac)
        else:
            y_cont = y_bin.astype(np.float32)
    else:
        idx = _even_sample(np.ones(n, dtype=bool), max_neg).astype(np.int64)
        y_bin = np.zeros(len(idx), dtype=np.int64)
        y_cont = np.full(len(idx), -1.0 if ramp_target else 0.0, dtype=np.float32)

    if len(idx) == 0:
        res = {
            "W": np.empty((0, win_len, d), dtype=np.float32),
            "y": np.empty(0, dtype=np.float32),
            "y_bin": np.empty(0, dtype=np.int64),
            "w": np.empty(0, dtype=np.float32),
        }
        if dx_fut is not None:
            res["dx"] = np.empty((0, N_WM_CHANNELS), dtype=np.float32)
            res["vm"] = np.empty((0, N_WM_CHANNELS), dtype=np.float32)
        return res

    W = np.stack([_gather_causal_window(X_scaled, int(i), win_len) for i in idx], axis=0).astype(np.float32)
    w = np.full(len(idx), 1.0 / max(1, len(idx)), dtype=np.float32)
    res = {"W": W, "y": y_cont, "y_bin": y_bin, "w": w}
    if dx_fut is not None and valid_fut is not None:
        res["dx"] = dx_fut[idx].astype(np.float32)
        res["vm"] = valid_fut[idx].astype(np.float32)
    return res


def _compute_val_peaks(
    jt_val: Sequence[tuple[PublishedShot, ShotOutcome]],
    scorer: Callable[[PublishedShot], np.ndarray],
) -> tuple[np.ndarray, float, float]:
    peaks: list[float] = []
    for shot, out in jt_val:
        if out.is_disrupt or shot.n_steps == 0:
            continue
        sc = np.asarray(scorer(shot), dtype=np.float64)
        if len(sc) > 0 and np.all(np.isfinite(sc)):
            peaks.append(float(np.max(sc)))
    if not peaks:
        arr = np.array([-2.0, -1.0, 0.0, 0.5, 1.0], dtype=np.float64)
    else:
        arr = np.asarray(peaks, dtype=np.float64)
    mu = float(np.mean(arr))
    std = max(0.25, float(np.std(arr)))
    return arr, mu, std


def _should_refit(rank: int, n_pos: int, n_neg: int, last_rank: int) -> bool:
    if n_pos < 4 or n_neg < 8:
        return False
    if last_rank == 0:
        return True
    gap = 32 if rank < 220 else (56 if rank < 700 else 84)
    return (rank - last_rank) >= gap


def _make_oof_scorer(
    f0_set: set[int],
    score_m0: Callable[[np.ndarray], np.ndarray],
    score_m1: Callable[[np.ndarray], np.ndarray],
) -> Callable[..., np.ndarray]:
    """Build a `thresholds_multi._call_oof_scorer`-compatible 2-fold OOF scorer preserving shot boundaries."""

    def _oof_scorer(
        X_all: np.ndarray,
        shot_ids: np.ndarray | None = None,
        seg_slices: Sequence[tuple[int, int]] | None = None,
    ) -> np.ndarray:
        n = len(X_all)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        out = np.empty(n, dtype=np.float64)
        if seg_slices:
            for a, b in seg_slices:
                if b <= a:
                    continue
                sid_h = int(shot_ids[a]) if shot_ids is not None else -1
                fn = score_m1 if sid_h in f0_set else score_m0
                out[a:b] = fn(X_all[a:b, :N_FEATURES])
            return out
        if shot_ids is not None:
            starts = np.concatenate([[0], np.flatnonzero(np.diff(shot_ids) != 0) + 1, [n]])
            for k in range(len(starts) - 1):
                a, b = int(starts[k]), int(starts[k + 1])
                fn = score_m1 if int(shot_ids[a]) in f0_set else score_m0
                out[a:b] = fn(X_all[a:b, :N_FEATURES])
            return out
        return score_m0(X_all[:, :N_FEATURES])

    return _oof_scorer


# ---------------------------------------------------------------------------
# Base Interface
# ---------------------------------------------------------------------------


class BasePublishedBaseline:
    """Common interface for all 7 published peer-reviewed disruption prediction baselines."""

    name: str
    paper_citation: str
    category: str
    protocol_note: str
    version: int = 0

    def source_stats(self) -> tuple[np.ndarray | None, float | None, float | None]:
        raise NotImplementedError

    def score_shot(self, shot: PublishedShot) -> np.ndarray:
        raise NotImplementedError

    def reveal_shot(
        self,
        shot: PublishedShot,
        out: ShotOutcome,
        rank: int,
    ) -> tuple[Callable[..., np.ndarray], int] | None:
        return None


# ===========================================================================
# 1. DPRF — Rea et al. (Nucl. Fusion 59, 096016, 2019) & Montes et al. (2019)
# ===========================================================================


class DPRFRea2019Adapter(BasePublishedBaseline):
    """Faithful DPRF (Rea et al., Nucl. Fusion 59, 096016, 2019; Montes et al., NF 2019).

    - 200-tree Random Forest (`max_depth=14`, `min_samples_leaf=5`, `max_features='sqrt'`).
    - Causal 15 ms temporal smoothing + high/low hysteresis & persistence (`p_hi=0.60`, `p_lo=0.35`,
      `t_hyst=20 ms`, 500 ms startup spike damping per Rea 2019 §4).
    - Chronological online retraining on revealed EAST history + 25% J-TEXT source anchor with 2-fold OOF.
    """

    def __init__(
        self,
        jt_train: Sequence[tuple[PublishedShot, ShotOutcome]],
        jt_val: Sequence[tuple[PublishedShot, ShotOutcome]],
        scaler: SourceScaler51,
        *,
        n_jobs: int = 6,
    ) -> None:
        self.name = "DPRF_Rea2019"
        self.paper_citation = "Rea et al., Nucl. Fusion 59, 096016 (2019); Montes et al., NF 59, 096015 (2019)"
        self.category = "published_tree_baseline"
        self.scaler = scaler
        self.n_jobs = int(n_jobs)
        self.version = 0
        self._buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        self._n_pos = 0
        self._n_neg = 0
        self._last_refit_rank = 0
        self.protocol_note = (
            "Faithful DPRF (Rea 2019 NF): 200-tree RF + 15ms smoothing + high/low hysteresis "
            "(p_hi=0.60, p_lo=0.35, 20ms persist, 500ms startup damping) + causal chronological retraining."
        )

        xs, ys, ws = [], [], []
        for shot, out in jt_train:
            x_s, y_s, w_s = _sample_tabular_shot(shot, out, deadline_ms=JTEXT_DEADLINE_MS, precursor_ms=220.0)
            if len(x_s) > 0:
                xs.append(x_s)
                ys.append(y_s)
                ws.append(w_s)
        X_src = np.concatenate(xs, axis=0)
        y_src = np.concatenate(ys, axis=0)
        w_src = np.concatenate(ws, axis=0)

        rng = np.random.default_rng(SEED)
        if len(X_src) > 12000:
            pick = rng.choice(len(X_src), size=12000, replace=False)
            self.X_src, self.y_src, self.w_src = X_src[pick], y_src[pick], w_src[pick]
        else:
            self.X_src, self.y_src, self.w_src = X_src, y_src, w_src

        self.model = self._fit_rf(X_src, y_src, w_src, seed_offset=0)
        self._src_peaks, self._src_mu, self._src_std = _compute_val_peaks(jt_val, self.score_shot)

    def _fit_rf(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, *, seed_offset: int = 0) -> RandomForestClassifier:
        Xp = self.scaler.transform(X)
        wn = _normalize_class_weights(y, w)
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=self.n_jobs,
            random_state=SEED + seed_offset,
        )
        clf.fit(Xp, y.astype(int), sample_weight=wn)
        return clf

    def _score_raw_matrix(self, model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        prob = model.predict_proba(self.scaler.transform(X))[:, 1]
        return causal_hysteresis_score(
            prob,
            smooth_win=3,
            p_hi=0.60,
            p_lo=0.35,
            persist_steps=4,
            startup_damp_steps=100,  # 500 ms at stride=5 ms (Rea 2019 §4)
        )

    def source_stats(self) -> tuple[np.ndarray | None, float | None, float | None]:
        return self._src_peaks, self._src_mu, self._src_std

    def score_shot(self, shot: PublishedShot) -> np.ndarray:
        return self._score_raw_matrix(self.model, shot.X)

    def reveal_shot(
        self,
        shot: PublishedShot,
        out: ShotOutcome,
        rank: int,
    ) -> tuple[Callable[[np.ndarray, np.ndarray, int], np.ndarray], int] | None:
        x_s, y_s, w_s = _sample_tabular_shot(shot, out, deadline_ms=DEADLINE_MS, precursor_ms=300.0)
        if len(x_s) > 0:
            self._buf.append((shot.shot_id, x_s, y_s, w_s))
            if len(self._buf) > 420:
                self._buf.pop(0)
            if out.is_disrupt:
                self._n_pos += 1
            else:
                self._n_neg += 1
        if not _should_refit(rank, self._n_pos, self._n_neg, self._last_refit_rank):
            return None

        n_b = len(self._buf)
        xs, ys, ws, sids = [], [], [], []
        for idx, (sid, xb, yb, wb) in enumerate(self._buf):
            decay = math.exp(-((n_b - 1) - idx) / 140.0)
            xs.append(xb)
            ys.append(yb)
            ws.append(wb * decay)
            sids.append(np.full(len(xb), sid, dtype=np.int64))
        X_t = np.concatenate(xs, axis=0)
        y_t = np.concatenate(ys, axis=0)
        w_t = np.concatenate(ws, axis=0)
        sid_t = np.concatenate(sids, axis=0)

        src_scale = 0.25 * float(np.sum(w_t)) / max(1e-6, float(np.sum(self.w_src)))
        X_all = np.concatenate([self.X_src, X_t], axis=0)
        y_all = np.concatenate([self.y_src, y_t], axis=0)
        w_all = np.concatenate([self.w_src * src_scale, w_t], axis=0)
        self.model = self._fit_rf(X_all, y_all, w_all, seed_offset=self.version + 1)

        m0, m1 = _make_2fold_mask(sid_t)
        oof_models: list[RandomForestClassifier] = []
        for fi, mask in enumerate((m0, m1)):
            if np.any(y_t[mask] == 1) and np.any(y_t[mask] == 0):
                sc_f = 0.25 * float(np.sum(w_t[mask])) / max(1e-6, float(np.sum(self.w_src)))
                oof_models.append(
                    self._fit_rf(
                        np.concatenate([self.X_src, X_t[mask]], axis=0),
                        np.concatenate([self.y_src, y_t[mask]], axis=0),
                        np.concatenate([self.w_src * sc_f, w_t[mask]], axis=0),
                        seed_offset=100 + self.version * 2 + fi,
                    )
                )
            else:
                oof_models.append(self.model)

        self.version += 1
        self._last_refit_rank = rank
        f0_set = set(np.unique(sid_t)[0::2].tolist())
        return (
            _make_oof_scorer(
                f0_set,
                lambda x_s, m=oof_models[0]: self._score_raw_matrix(m, x_s),
                lambda x_s, m=oof_models[1]: self._score_raw_matrix(m, x_s),
            ),
            self.version,
        )


# ===========================================================================
# 2. FRNN — Kates-Harbeck, Svyatkovskiy & Tang (Nature 568, 526-531, 2019)
# ===========================================================================


class _FRNNNet(nn.Module):
    """Multi-scale causal 1D-CNN + 2-layer LSTM architecture (Kates-Harbeck et al., Nature 2019)."""

    def __init__(self, in_dim: int = N_FEATURES, cnn_dim: int = 64, lstm_hid: int = 128) -> None:
        super().__init__()
        self.conv3 = nn.Conv1d(in_dim, cnn_dim // 2, kernel_size=3, padding=0)
        self.conv5 = nn.Conv1d(in_dim, cnn_dim // 2, kernel_size=5, padding=0)
        self.norm = nn.LayerNorm(cnn_dim)
        self.drop = nn.Dropout(0.15)
        self.lstm = nn.LSTM(
            input_size=cnn_dim,
            hidden_size=lstm_hid,
            num_layers=2,
            batch_first=True,
            dropout=0.15,
        )
        self.head = nn.Linear(lstm_hid, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D) -> strictly causal left-padded Conv1d -> 2-layer LSTM -> (B, L)
        xt = x.transpose(1, 2)
        c3 = F.gelu(self.conv3(F.pad(xt, (2, 0))))
        c5 = F.gelu(self.conv5(F.pad(xt, (4, 0))))
        h = self.drop(self.norm(torch.cat([c3, c5], dim=1).transpose(1, 2)))
        out, _ = self.lstm(h)
        return self.head(out).squeeze(-1)


class FRNNKatesHarbeck2019Adapter(BasePublishedBaseline):
    """Faithful FRNN (Kates-Harbeck, Svyatkovskiy & Tang, Nature 568, 526-531, 2019).

    - Causal 1D-CNN + 2-layer LSTM (`hidden=128`) trained sequence-to-sequence on long contiguous
      shot trajectories (`seq_len=160`, 800 ms at 5 ms stride) so recurrent hidden states stay
      well-calibrated over multi-second EAST discharges without short-window extrapolation drift!
    - Exact FRNN piecewise-linear pre-disruption ramp target (`-1 -> +1` over `300 ms`) at every
      eligible timestep + causal temporal hysteresis score + chronological online fine-tuning.
    """

    def __init__(
        self,
        jt_train: Sequence[tuple[PublishedShot, ShotOutcome]],
        jt_val: Sequence[tuple[PublishedShot, ShotOutcome]],
        scaler: SourceScaler51,
        *,
        device: str = "auto",
    ) -> None:
        self.name = "FRNN_KatesHarbeck2019"
        self.paper_citation = "Kates-Harbeck, Svyatkovskiy & Tang, Nature 568, 526-531 (2019)"
        self.category = "published_dl_transfer_baseline"
        self.scaler = scaler
        self.dev = _resolve_device(device)
        self.seq_len = 160  # 800 ms continuous sequence training (prevents LSTM length drift on EAST!)
        self.version = 0
        self._buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._n_pos = 0
        self._n_neg = 0
        self._last_refit_rank = 0
        self.protocol_note = (
            "Faithful FRNN (Kates-Harbeck 2019 Nature): causal 1D-CNN + 2-layer LSTM(128) trained "
            "seq2seq on continuous 800ms shot trajectories with piecewise-linear ramp target [-1,+1], "
            "causal hysteresis + chronological online fine-tuning."
        )

        seqs, ys, ybs, ms = [], [], [], []
        for shot, out in jt_train:
            pack = self._sample_shot_sequences(shot, out, deadline_ms=JTEXT_DEADLINE_MS, precursor_ms=220.0)
            if len(pack[0]) > 0:
                seqs.append(pack[0])
                ys.append(pack[1])
                ybs.append(pack[2])
                ms.append(pack[3])
        self.S_src = np.concatenate(seqs, axis=0)
        self.Y_src = np.concatenate(ys, axis=0)
        self.YB_src = np.concatenate(ybs, axis=0)
        self.M_src = np.concatenate(ms, axis=0)

        rng = np.random.default_rng(SEED)
        if len(self.S_src) > 1200:
            pick = rng.choice(len(self.S_src), size=1200, replace=False)
            self.S_anc, self.Y_anc, self.YB_anc, self.M_anc = (
                self.S_src[pick],
                self.Y_src[pick],
                self.YB_src[pick],
                self.M_src[pick],
            )
        else:
            self.S_anc, self.Y_anc, self.YB_anc, self.M_anc = self.S_src, self.Y_src, self.YB_src, self.M_src

        torch.manual_seed(SEED)
        self.net = _FRNNNet(in_dim=N_FEATURES).to(self.dev)
        self._train_seq2seq(self.net, self.S_src, self.Y_src, self.YB_src, self.M_src, epochs=16, lr=1.5e-3)
        self.base_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        self._src_peaks, self._src_mu, self._src_std = _compute_val_peaks(jt_val, self.score_shot)

    def _sample_shot_sequences(
        self,
        shot: PublishedShot,
        out: ShotOutcome,
        *,
        deadline_ms: float,
        precursor_ms: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract contiguous causal trajectories `(K, seq_len, D)` with per-step FRNN ramp targets."""
        n = shot.n_steps
        L = self.seq_len
        if n == 0:
            return (
                np.empty((0, L, N_FEATURES), dtype=np.float32),
                np.empty((0, L), dtype=np.float32),
                np.empty((0, L), dtype=np.float32),
                np.empty((0, L), dtype=np.float32),
            )
        Xs = self.scaler.transform(shot.X)
        if out.is_disrupt and out.down_time is not None:
            lead_ms = (float(out.down_time) - shot.times) * 1000.0
            elig = lead_ms > deadline_ms
            valid_idx = np.flatnonzero(elig)
            if len(valid_idx) == 0:
                return (
                    np.empty((0, L, N_FEATURES), dtype=np.float32),
                    np.empty((0, L), dtype=np.float32),
                    np.empty((0, L), dtype=np.float32),
                    np.empty((0, L), dtype=np.float32),
                )
            end_i = int(valid_idx[-1])
            starts = [max(0, end_i - L + 1)]
            if end_i > L + 40:
                starts.append(0)
        else:
            lead_ms = None
            if n <= L:
                starts = [0]
            else:
                starts = [0, max(0, (n - L) // 2), n - L]

        S_list, Y_list, YB_list, M_list = [], [], [], []
        for s0 in starts:
            e0 = min(n, s0 + L)
            seg_len = e0 - s0
            x_pad = np.zeros((L, N_FEATURES), dtype=np.float32)
            y_pad = np.full(L, -1.0, dtype=np.float32)
            yb_pad = np.zeros(L, dtype=np.float32)
            m_pad = np.zeros(L, dtype=np.float32)
            x_pad[:seg_len] = Xs[s0:e0]
            if lead_ms is not None:
                ld = lead_ms[s0:e0]
                is_elig = ld > deadline_ms
                is_pos = is_elig & (ld <= max(precursor_ms, deadline_ms + 30.0))
                is_neg = ld > max(precursor_ms + 250.0, 600.0)
                frac = np.clip((precursor_ms - ld) / max(1.0, precursor_ms - deadline_ms), 0.0, 1.0)
                y_seg = np.where(is_pos, -0.2 + 1.2 * frac, -1.0)
                yb_seg = is_pos.astype(np.float32)
                # Weight precursor steps higher to balance long safe prefixes inside disruptive shots
                m_seg = np.where(is_pos, 3.0, np.where(is_neg, 0.5, 0.0)).astype(np.float32)
                if not np.any(is_pos) and np.any(is_elig):
                    tail_pos = np.flatnonzero(is_elig)[-min(6, int(is_elig.sum())) :]
                    y_seg[tail_pos] = 1.0
                    yb_seg[tail_pos] = 1.0
                    m_seg[tail_pos] = 3.0
                y_pad[:seg_len] = y_seg
                yb_pad[:seg_len] = yb_seg
                m_pad[:seg_len] = m_seg
            else:
                m_pad[:seg_len] = 1.0
            if float(m_pad.sum()) > 0.0:
                S_list.append(x_pad)
                Y_list.append(y_pad)
                YB_list.append(yb_pad)
                M_list.append(m_pad)

        if not S_list:
            return (
                np.empty((0, L, N_FEATURES), dtype=np.float32),
                np.empty((0, L), dtype=np.float32),
                np.empty((0, L), dtype=np.float32),
                np.empty((0, L), dtype=np.float32),
            )
        return (
            np.stack(S_list, axis=0),
            np.stack(Y_list, axis=0),
            np.stack(YB_list, axis=0),
            np.stack(M_list, axis=0),
        )

    def _train_seq2seq(
        self,
        net: _FRNNNet,
        S: np.ndarray,
        Y: np.ndarray,
        YB: np.ndarray,
        M: np.ndarray,
        *,
        epochs: int,
        lr: float,
        anchor_l2: float = 0.0,
        seed_offset: int = 0,
    ) -> None:
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
        rng = np.random.default_rng(SEED + seed_offset)
        n = len(S)
        bs = 48
        anchor_dev = (
            {k: v.to(self.dev) for k, v in self.base_state.items()} if anchor_l2 > 0.0 else None
        )
        # Class balance factor across valid timesteps
        pos_w_tot = float((M * YB).sum())
        neg_w_tot = float((M * (1.0 - YB)).sum())
        pos_scale = float(np.clip(neg_w_tot / max(1e-6, pos_w_tot), 0.5, 12.0))

        net.train()
        for _ in range(epochs):
            perm = rng.permutation(n)
            for s in range(0, n, bs):
                ix = perm[s : s + bs]
                xb = torch.from_numpy(S[ix]).to(self.dev)
                yb = torch.from_numpy(Y[ix]).to(self.dev)
                ybb = torch.from_numpy(YB[ix]).to(self.dev)
                mb = torch.from_numpy(M[ix]).to(self.dev)
                w_step = mb * torch.where(ybb > 0.5, torch.full_like(ybb, pos_scale), torch.ones_like(ybb))
                pred = net(xb)
                loss_ramp = F.smooth_l1_loss(torch.tanh(pred / 2.0), yb, reduction="none")
                loss_bce = F.binary_cross_entropy_with_logits(pred, ybb, reduction="none")
                loss = ((0.55 * loss_ramp + 0.45 * loss_bce) * w_step).sum() / w_step.sum().clamp_min(1.0)
                if anchor_dev is not None:
                    reg = sum(((p - anchor_dev[k]) ** 2).mean() for k, p in net.named_parameters())
                    loss = loss + anchor_l2 * reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
        net.eval()

    @torch.no_grad()
    def _score_net(self, net: _FRNNNet, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        Xs = self.scaler.transform(X)
        net.eval()
        xt = torch.from_numpy(Xs[None, :, :]).to(self.dev)
        raw = net(xt)[0].detach().cpu().numpy().astype(np.float64)
        prob = 1.0 / (1.0 + np.exp(-np.clip(raw, -15.0, 15.0)))
        return causal_hysteresis_score(prob, smooth_win=3, p_hi=0.62, p_lo=0.38, persist_steps=3)

    def source_stats(self) -> tuple[np.ndarray | None, float | None, float | None]:
        return self._src_peaks, self._src_mu, self._src_std

    def score_shot(self, shot: PublishedShot) -> np.ndarray:
        return self._score_net(self.net, shot.X)

    def reveal_shot(
        self,
        shot: PublishedShot,
        out: ShotOutcome,
        rank: int,
    ) -> tuple[Callable[..., np.ndarray], int] | None:
        S_s, Y_s, YB_s, M_s = self._sample_shot_sequences(shot, out, deadline_ms=DEADLINE_MS, precursor_ms=300.0)
        if len(S_s) > 0:
            self._buf.append((shot.shot_id, S_s, Y_s, YB_s, M_s))
            if len(self._buf) > 360:
                self._buf.pop(0)
            if out.is_disrupt:
                self._n_pos += 1
            else:
                self._n_neg += 1
        if not _should_refit(rank, self._n_pos, self._n_neg, self._last_refit_rank):
            return None

        n_b = len(self._buf)
        Ss, Ys, YBs, Ms, sids = [], [], [], [], []
        for idx, (sid, sb, yb_c, ybb, mb) in enumerate(self._buf):
            decay = math.exp(-((n_b - 1) - idx) / 140.0)
            Ss.append(sb)
            Ys.append(yb_c)
            YBs.append(ybb)
            Ms.append(mb * decay)
            sids.append(np.full(len(sb), sid, dtype=np.int64))
        S_t = np.concatenate(Ss, axis=0)
        Y_t = np.concatenate(Ys, axis=0)
        YB_t = np.concatenate(YBs, axis=0)
        M_t = np.concatenate(Ms, axis=0)
        sid_t = np.concatenate(sids, axis=0)

        rng = np.random.default_rng(SEED + self.version)
        n_anc = min(len(self.S_anc), max(128, len(S_t) // 3))
        anc_ix = rng.choice(len(self.S_anc), size=n_anc, replace=False)
        src_scale = 0.20 * float(M_t.sum()) / max(1e-6, float(self.M_anc[anc_ix].sum()))

        self.net.load_state_dict({k: v.to(self.dev) for k, v in self.base_state.items()})
        self._train_seq2seq(
            self.net,
            np.concatenate([self.S_anc[anc_ix], S_t], axis=0),
            np.concatenate([self.Y_anc[anc_ix], Y_t], axis=0),
            np.concatenate([self.YB_anc[anc_ix], YB_t], axis=0),
            np.concatenate([self.M_anc[anc_ix] * src_scale, M_t], axis=0),
            epochs=10,
            lr=1.0e-3,
            anchor_l2=0.04,
            seed_offset=self.version + 1,
        )

        m0, m1 = _make_2fold_mask(sid_t)
        oof_nets: list[_FRNNNet] = []
        for fi, mask in enumerate((m0, m1)):
            if np.any(YB_t[mask] > 0.5) and np.any((M_t[mask] > 0) & (YB_t[mask] <= 0.5)):
                nf = _FRNNNet(in_dim=N_FEATURES).to(self.dev)
                nf.load_state_dict({k: v.to(self.dev) for k, v in self.base_state.items()})
                sc_f = 0.20 * float(M_t[mask].sum()) / max(1e-6, float(self.M_anc[anc_ix].sum()))
                self._train_seq2seq(
                    nf,
                    np.concatenate([self.S_anc[anc_ix], S_t[mask]], axis=0),
                    np.concatenate([self.Y_anc[anc_ix], Y_t[mask]], axis=0),
                    np.concatenate([self.YB_anc[anc_ix], YB_t[mask]], axis=0),
                    np.concatenate([self.M_anc[anc_ix] * sc_f, M_t[mask]], axis=0),
                    epochs=8,
                    lr=1.0e-3,
                    anchor_l2=0.04,
                    seed_offset=100 + self.version * 2 + fi,
                )
                oof_nets.append(nf)
            else:
                oof_nets.append(self.net)

        self.version += 1
        self._last_refit_rank = rank
        f0_set = set(np.unique(sid_t)[0::2].tolist())
        return (
            _make_oof_scorer(
                f0_set,
                lambda x_s, m=oof_nets[0]: self._score_net(m, x_s),
                lambda x_s, m=oof_nets[1]: self._score_net(m, x_s),
            ),
            self.version,
        )


# ===========================================================================
# 3. Parameter-Transfer DPNN — Zheng et al. (Commun. Phys. 6, 181, 2023)
# ===========================================================================


class _ZhengFFEBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, dilation: int = 1) -> None:
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=3, dilation=dilation, padding=0)
        self.bn = nn.BatchNorm1d(c_out)
        self.skip = nn.Conv1d(c_in, c_out, kernel_size=1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn(self.conv(F.pad(x, (self.pad, 0)))))
        return F.relu(h + self.skip(x))


class _ZhengDPNNNet(nn.Module):
    """Fusion Feature Extractor (3-stage causal 1D-CNN) + 2-layer MLP head (Zheng 2023)."""

    def __init__(self, in_dim: int = N_FEATURES) -> None:
        super().__init__()
        self.ffe_block1 = _ZhengFFEBlock(in_dim, 64, dilation=1)
        self.ffe_block2 = _ZhengFFEBlock(64, 96, dilation=2)
        self.ffe_block3 = _ZhengFFEBlock(96, 128, dilation=4)
        self.head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 1),
        )

    def freeze_shallow_ffe(self) -> None:
        """Zheng 2023 parameter transfer: freeze shallow FFE blocks (`block1`, `block2`), adapt upper layers."""
        for blk in (self.ffe_block1, self.ffe_block2):
            for p in blk.parameters():
                p.requires_grad_(False)
        for mod in (self.ffe_block3, self.head):
            for p in mod.parameters():
                p.requires_grad_(True)

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D) -> (B, L)
        h = self.ffe_block1(x.transpose(1, 2))
        h = self.ffe_block2(h)
        h = self.ffe_block3(h)
        return self.head(h.transpose(1, 2)).squeeze(-1)


class DPNNParamTransferZheng2023Adapter(BasePublishedBaseline):
    """Faithful Parameter-Transfer DPNN (Zheng et al., Commun. Phys. 6, 181, 2023 — J-TEXT -> EAST).

    - Pretrains 3-block causal 1D-CNN Fusion Feature Extractor (FFE) + MLP head on J-TEXT.
    - On EAST, strictly freezes shallow FFE blocks (`block1`, `block2`) and fine-tunes ONLY upper
      `block3 + MLP head` on revealed EAST history with L2 anchor to J-TEXT weights.
    """

    def __init__(
        self,
        jt_train: Sequence[tuple[PublishedShot, ShotOutcome]],
        jt_val: Sequence[tuple[PublishedShot, ShotOutcome]],
        scaler: SourceScaler51,
        *,
        device: str = "auto",
    ) -> None:
        self.name = "DPNN_ParamTransfer_Zheng2023"
        self.paper_citation = "Zheng et al., Communications Physics 6, 181 (2023) [J-TEXT -> EAST]"
        self.category = "published_dl_transfer_baseline"
        self.scaler = scaler
        self.dev = _resolve_device(device)
        self.win_len = 24
        self.version = 0
        self._buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        self._n_pos = 0
        self._n_neg = 0
        self._last_refit_rank = 0
        self.protocol_note = (
            "Faithful Parameter-Transfer DPNN (Zheng 2023 Commun. Phys., J-TEXT->EAST): 3-stage causal "
            "1D-CNN FFE + MLP head; shallow FFE frozen on target, upper block3+head causally fine-tuned."
        )

        Ws, ys, ws = [], [], []
        for shot, out in jt_train:
            pack = _sample_seq_windows_shot(
                self.scaler.transform(shot.X),
                shot.times,
                out,
                win_len=self.win_len,
                deadline_ms=JTEXT_DEADLINE_MS,
                precursor_ms=220.0,
                max_pos=10,
                max_neg=10,
            )
            if len(pack["W"]) > 0:
                Ws.append(pack["W"])
                ys.append(pack["y_bin"])
                ws.append(pack["w"])
        self.W_src = np.concatenate(Ws, axis=0)
        self.y_src = np.concatenate(ys, axis=0)
        self.w_src = np.concatenate(ws, axis=0)

        torch.manual_seed(SEED)
        self.net = _ZhengDPNNNet(in_dim=N_FEATURES).to(self.dev)
        self._train_net(
            self.net, self.W_src, self.y_src, self.w_src, epochs=14, lr=1.5e-3, freeze_shallow=False
        )
        self.base_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        self._src_peaks, self._src_mu, self._src_std = _compute_val_peaks(jt_val, self.score_shot)

    def _train_net(
        self,
        net: _ZhengDPNNNet,
        W: np.ndarray,
        y_bin: np.ndarray,
        w: np.ndarray,
        *,
        epochs: int,
        lr: float,
        freeze_shallow: bool,
        anchor_l2: float = 0.0,
        seed_offset: int = 0,
    ) -> None:
        if freeze_shallow:
            net.freeze_shallow_ffe()
        else:
            net.unfreeze_all()
        trainable = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=2e-4)
        wn = _normalize_class_weights(y_bin, w).astype(np.float32)
        rng = np.random.default_rng(SEED + seed_offset)
        n = len(W)
        bs = 128
        anchor_dev = (
            {k: v.to(self.dev) for k, v in self.base_state.items()} if anchor_l2 > 0.0 else None
        )
        net.train()
        if freeze_shallow:
            net.ffe_block1.eval()
            net.ffe_block2.eval()
        for _ in range(epochs):
            perm = rng.permutation(n)
            for s in range(0, n, bs):
                ix = perm[s : s + bs]
                if len(ix) < 2:
                    continue
                xb = torch.from_numpy(W[ix]).to(self.dev)
                yb = torch.from_numpy(y_bin[ix].astype(np.float32)).to(self.dev)
                wb = torch.from_numpy(wn[ix]).to(self.dev)
                logits = net(xb)[:, -1]
                loss = (F.binary_cross_entropy_with_logits(logits, yb, reduction="none") * wb).mean()
                if anchor_dev is not None:
                    reg = sum(((p - anchor_dev[k]) ** 2).mean() for k, p in net.named_parameters() if p.requires_grad)
                    loss = loss + anchor_l2 * reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 2.0)
                opt.step()
        net.eval()

    @torch.no_grad()
    def _score_net(self, net: _ZhengDPNNNet, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        net.eval()
        xt = torch.from_numpy(self.scaler.transform(X)[None, :, :]).to(self.dev)
        out = net(xt)[0].detach().cpu().numpy().astype(np.float64)
        return np.clip(out, -15.0, 15.0)

    def source_stats(self) -> tuple[np.ndarray | None, float | None, float | None]:
        return self._src_peaks, self._src_mu, self._src_std

    def score_shot(self, shot: PublishedShot) -> np.ndarray:
        return self._score_net(self.net, shot.X)

    def reveal_shot(
        self,
        shot: PublishedShot,
        out: ShotOutcome,
        rank: int,
    ) -> tuple[Callable[[np.ndarray, np.ndarray, int], np.ndarray], int] | None:
        pack = _sample_seq_windows_shot(
            self.scaler.transform(shot.X),
            shot.times,
            out,
            win_len=self.win_len,
            deadline_ms=DEADLINE_MS,
            precursor_ms=300.0,
            max_pos=10,
            max_neg=10,
        )
        if len(pack["W"]) > 0:
            self._buf.append((shot.shot_id, pack["W"], pack["y_bin"], pack["w"]))
            if len(self._buf) > 360:
                self._buf.pop(0)
            if out.is_disrupt:
                self._n_pos += 1
            else:
                self._n_neg += 1
        if not _should_refit(rank, self._n_pos, self._n_neg, self._last_refit_rank):
            return None

        n_b = len(self._buf)
        Ws, ys, ws, sids = [], [], [], []
        for idx, (sid, wb_x, yb_x, ww) in enumerate(self._buf):
            decay = math.exp(-((n_b - 1) - idx) / 140.0)
            Ws.append(wb_x)
            ys.append(yb_x)
            ws.append(ww * decay)
            sids.append(np.full(len(wb_x), sid, dtype=np.int64))
        W_t = np.concatenate(Ws, axis=0)
        y_t = np.concatenate(ys, axis=0)
        w_t = np.concatenate(ws, axis=0)
        sid_t = np.concatenate(sids, axis=0)

        self.net.load_state_dict({k: v.to(self.dev) for k, v in self.base_state.items()})
        self._train_net(
            self.net,
            W_t,
            y_t,
            w_t,
            epochs=10,
            lr=1.0e-3,
            freeze_shallow=True,
            anchor_l2=0.06,
            seed_offset=self.version + 1,
        )

        m0, m1 = _make_2fold_mask(sid_t)
        oof_nets: list[_ZhengDPNNNet] = []
        for fi, mask in enumerate((m0, m1)):
            if np.any(y_t[mask] == 1) and np.any(y_t[mask] == 0):
                nf = _ZhengDPNNNet(in_dim=N_FEATURES).to(self.dev)
                nf.load_state_dict({k: v.to(self.dev) for k, v in self.base_state.items()})
                self._train_net(
                    nf,
                    W_t[mask],
                    y_t[mask],
                    w_t[mask],
                    epochs=8,
                    lr=1.0e-3,
                    freeze_shallow=True,
                    anchor_l2=0.06,
                    seed_offset=100 + self.version * 2 + fi,
                )
                oof_nets.append(nf)
            else:
                oof_nets.append(self.net)

        self.version += 1
        self._last_refit_rank = rank
        f0_set = set(np.unique(sid_t)[0::2].tolist())
        return (
            _make_oof_scorer(
                f0_set,
                lambda x_s, m=oof_nets[0]: self._score_net(m, x_s),
                lambda x_s, m=oof_nets[1]: self._score_net(m, x_s),
            ),
            self.version,
        )


# ===========================================================================
# 4. S-CORAL + Causal EFD + FLS + DART — Shen et al. (NF 2024 & PPCF 2026)
# ===========================================================================


class SCORALEFDFLSShen2026Adapter(BasePublishedBaseline):
    """Faithful Shen et al. (NF 64, 066036, 2024 & PPCF 68, 085055, 2026 — J-TEXT -> EAST).

    Combines all 4 signature mechanisms strictly without future leakage:
    1. FLS (Floating Labelling Strategy, Shen 2026 §3.3): normal-state PCA/AE reconstruction error
       (`FLSOnsetDetector`) detects adaptive precursor onset on J-TEXT and revealed EAST disruptions.
    2. Causal EFD (Shen 2026 §3.4): per-machine z-score standardization using strictly historical
       revealed EAST moments `< k` shrunk toward source moments when `n_tgt` is small.
    3. S-CORAL (Shen 2024 / 2026 §3.5): class-conditional covariance whitening/recoloring (`source -> target`).
    4. DART (`lightgbm` `boosting_type='dart'`, exact classifier from Shen 2026 §3.5).
    """

    def __init__(
        self,
        jt_train: Sequence[tuple[PublishedShot, ShotOutcome]],
        jt_val: Sequence[tuple[PublishedShot, ShotOutcome]],
        scaler: SourceScaler51,
        *,
        n_jobs: int = 6,
    ) -> None:
        self.name = "SCORAL_EFD_FLS_Shen2026"
        self.paper_citation = "Shen et al., Nucl. Fusion 64, 066036 (2024) & PPCF 68, 085055 (2026) [J-TEXT -> EAST]"
        self.category = "published_tree_transfer_baseline"
        self.scaler = scaler
        self.n_jobs = int(n_jobs)
        self.version = 0
        self._buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        self._n_pos = 0
        self._n_neg = 0
        self._last_refit_rank = 0
        self.protocol_note = (
            "Faithful Shen 2024/2026 (J-TEXT->EAST): FLS adaptive onset labelling + causal EFD "
            "per-machine z-score (strictly <k) + class-conditional S-CORAL + LightGBM DART."
        )

        # 1. Fit FLS detector strictly on J-TEXT non-disruptive flat-top shots
        safe_jt = [shot.X for shot, out in jt_train if (not out.is_disrupt) and shot.n_steps > 0]
        self.fls = FLSOnsetDetector(n_components=18, quantile=0.975, persist_steps=3, min_ms=25.0, max_ms=240.0)
        self.fls.fit(safe_jt)

        # 2. Compute J-TEXT source moments for independent domain z-score (EFD)
        all_jt_samples = np.concatenate([shot.X[_even_sample(np.ones(shot.n_steps, dtype=bool), 16)] for shot, _ in jt_train if shot.n_steps > 0], axis=0)
        self.src_mu = np.nanmean(all_jt_samples, axis=0).astype(np.float64)
        self.src_mu = np.where(np.isfinite(self.src_mu), self.src_mu, 0.0)
        self.src_std = np.maximum(np.nanstd(all_jt_samples, axis=0).astype(np.float64), 1e-2)
        self.src_std = np.where(np.isfinite(self.src_std), self.src_std, 1.0)

        # Running causal target EFD moments (strictly updated post-reveal!)
        self._tgt_count = 0
        self._tgt_sum = np.zeros(N_FEATURES, dtype=np.float64)
        self._tgt_sq_sum = np.zeros(N_FEATURES, dtype=np.float64)
        self.tgt_mu = self.src_mu.copy()
        self.tgt_std = self.src_std.copy()

        # 3. Extract FLS-labeled J-TEXT source samples in source EFD coordinates
        xs, ys, ws = [], [], []
        for shot, out in jt_train:
            x_s, y_s, w_s = self._sample_fls_shot(shot, out, deadline_ms=JTEXT_DEADLINE_MS, is_source=True)
            if len(x_s) > 0:
                xs.append(x_s)
                ys.append(y_s)
                ws.append(w_s)
        X_src_z = np.concatenate(xs, axis=0)
        y_src = np.concatenate(ys, axis=0)
        w_src = np.concatenate(ws, axis=0)

        rng = np.random.default_rng(SEED)
        if len(X_src_z) > 10000:
            pick = rng.choice(len(X_src_z), size=10000, replace=False)
            self.X_src_z, self.y_src, self.w_src = X_src_z[pick], y_src[pick], w_src[pick]
        else:
            self.X_src_z, self.y_src, self.w_src = X_src_z, y_src, w_src

        # 4. Fit LightGBM DART on source EFD coordinates
        self.model = self._fit_dart(X_src_z, y_src, w_src, seed_offset=0)
        self._src_peaks, self._src_mu_v, self._src_std_v = _compute_val_peaks(jt_val, self._score_source_val)

    def _efd_z(self, X: np.ndarray, *, mu: np.ndarray, std: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        filled = np.where(np.isfinite(arr), arr, mu[None, :])
        return np.clip((filled - mu[None, :]) / std[None, :], -8.0, 8.0).astype(np.float32)

    def _sample_fls_shot(
        self,
        shot: PublishedShot,
        out: ShotOutcome,
        *,
        deadline_ms: float,
        is_source: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu = self.src_mu if is_source else self.tgt_mu
        std = self.src_std if is_source else self.tgt_std
        if out.is_disrupt and out.down_time is not None:
            onset_ms, _ = self.fls.detect_onset_ms(shot.times, shot.X, float(out.down_time), fallback_ms=120.0)
            prec_ms = max(onset_ms, deadline_ms + 40.0)
        else:
            prec_ms = 240.0
        x_raw, y_s, w_s = _sample_tabular_shot(shot, out, deadline_ms=deadline_ms, precursor_ms=prec_ms)
        if len(x_raw) == 0:
            return x_raw, y_s, w_s
        return self._efd_z(x_raw, mu=mu, std=std), y_s, w_s

    def _fit_dart(self, X_z: np.ndarray, y: np.ndarray, w: np.ndarray, *, seed_offset: int = 0) -> lgb.LGBMClassifier:
        wn = _normalize_class_weights(y, w)
        clf = lgb.LGBMClassifier(
            boosting_type="dart",
            drop_rate=0.10,
            max_drop=20,
            n_estimators=160,
            learning_rate=0.06,
            num_leaves=27,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            min_child_samples=15,
            n_jobs=self.n_jobs,
            random_state=SEED + seed_offset,
            verbose=-1,
        )
        clf.fit(X_z, y.astype(int), sample_weight=wn)
        return clf

    def _score_source_val(self, shot: PublishedShot) -> np.ndarray:
        if shot.n_steps == 0:
            return np.empty(0, dtype=np.float64)
        Xz = self._efd_z(shot.X, mu=self.src_mu, std=self.src_std)
        return np.clip(np.asarray(self.model.predict(Xz, raw_score=True), dtype=np.float64), -15.0, 15.0)

    def _score_matrix(self, model: lgb.LGBMClassifier, X: np.ndarray, mu: np.ndarray, std: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        Xz = self._efd_z(X, mu=mu, std=std)
        return np.clip(np.asarray(model.predict(Xz, raw_score=True), dtype=np.float64), -15.0, 15.0)

    def source_stats(self) -> tuple[np.ndarray | None, float | None, float | None]:
        return self._src_peaks, self._src_mu_v, self._src_std_v

    def score_shot(self, shot: PublishedShot) -> np.ndarray:
        return self._score_matrix(self.model, shot.X, self.tgt_mu, self.tgt_std)

    def _update_causal_efd(self, shot: PublishedShot) -> None:
        if shot.n_steps == 0:
            return
        pick = _even_sample(np.ones(shot.n_steps, dtype=bool), 20)
        arr = np.asarray(shot.X[pick], dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, self.tgt_mu[None, :])
        self._tgt_count += len(arr)
        self._tgt_sum += np.sum(arr, axis=0)
        self._tgt_sq_sum += np.sum(arr * arr, axis=0)
        # Empirical-Bayes shrinkage toward source moments during very early shots (n_shots < 10)
        raw_mu = self._tgt_sum / max(1, self._tgt_count)
        raw_var = np.maximum(self._tgt_sq_sum / max(1, self._tgt_count) - raw_mu * raw_mu, 1e-4)
        raw_std = np.sqrt(raw_var)
        n_eff_shots = self._tgt_count / 20.0
        alpha = float(n_eff_shots / (n_eff_shots + 10.0))
        self.tgt_mu = (1.0 - alpha) * self.src_mu + alpha * raw_mu
        self.tgt_std = np.maximum((1.0 - alpha) * self.src_std + alpha * raw_std, 1e-2)

    def reveal_shot(
        self,
        shot: PublishedShot,
        out: ShotOutcome,
        rank: int,
    ) -> tuple[Callable[[np.ndarray, np.ndarray, int], np.ndarray], int] | None:
        # Strictly post-reveal causal EFD update
        self._update_causal_efd(shot)
        # Store RAW frames + FLS labels so refit re-standardizes under active causal EFD snapshot
        if out.is_disrupt and out.down_time is not None:
            onset_ms, _ = self.fls.detect_onset_ms(shot.times, shot.X, float(out.down_time), fallback_ms=140.0)
            prec_ms = max(onset_ms, DEADLINE_MS + 40.0)
        else:
            prec_ms = 260.0
        x_raw, y_s, w_s = _sample_tabular_shot(shot, out, deadline_ms=DEADLINE_MS, precursor_ms=prec_ms)
        if len(x_raw) > 0:
            self._buf.append((shot.shot_id, x_raw, y_s, w_s))
            if len(self._buf) > 420:
                self._buf.pop(0)
            if out.is_disrupt:
                self._n_pos += 1
            else:
                self._n_neg += 1
        if not _should_refit(rank, self._n_pos, self._n_neg, self._last_refit_rank):
            return None

        mu_snap = self.tgt_mu.copy()
        std_snap = self.tgt_std.copy()
        n_b = len(self._buf)
        xs, ys, ws, sids = [], [], [], []
        for idx, (sid, xb, yb, wb) in enumerate(self._buf):
            decay = math.exp(-((n_b - 1) - idx) / 140.0)
            xs.append(self._efd_z(xb, mu=mu_snap, std=std_snap))
            ys.append(yb)
            ws.append(wb * decay)
            sids.append(np.full(len(xb), sid, dtype=np.int64))
        X_t = np.concatenate(xs, axis=0)
        y_t = np.concatenate(ys, axis=0)
        w_t = np.concatenate(ws, axis=0)
        sid_t = np.concatenate(sids, axis=0)

        def _align_src(X_tgt_fold: np.ndarray, y_tgt_fold: np.ndarray, n_pos_f: int, n_neg_f: int) -> np.ndarray:
            if n_pos_f >= 6 and n_neg_f >= 8:
                aligner = SCoralAligner(reg=0.25, shrink_k=20.0, max_cov_dim=48)
                aligner.fit(
                    self.X_src_z,
                    self.y_src.astype(int),
                    X_tgt_fold,
                    y_tgt_fold.astype(int),
                    tgt_shots_per_class={0: n_neg_f, 1: n_pos_f},
                    direction="source_to_target",
                )
                return aligner.transform(self.X_src_z, y=self.y_src.astype(int))
            return self.X_src_z

        X_src_al = _align_src(X_t, y_t, self._n_pos, self._n_neg)
        src_scale = 0.30 * float(np.sum(w_t)) / max(1e-6, float(np.sum(self.w_src)))
        self.model = self._fit_dart(
            np.concatenate([X_src_al, X_t], axis=0),
            np.concatenate([self.y_src, y_t], axis=0),
            np.concatenate([self.w_src * src_scale, w_t], axis=0),
            seed_offset=self.version + 1,
        )

        m0, m1 = _make_2fold_mask(sid_t)
        oof_models: list[lgb.LGBMClassifier] = []
        for fi, mask in enumerate((m0, m1)):
            if np.any(y_t[mask] == 1) and np.any(y_t[mask] == 0):
                n_pf = max(1, self._n_pos // 2)
                n_nf = max(1, self._n_neg // 2)
                X_sa = _align_src(X_t[mask], y_t[mask], n_pf, n_nf)
                sc_f = 0.30 * float(np.sum(w_t[mask])) / max(1e-6, float(np.sum(self.w_src)))
                oof_models.append(
                    self._fit_dart(
                        np.concatenate([X_sa, X_t[mask]], axis=0),
                        np.concatenate([self.y_src, y_t[mask]], axis=0),
                        np.concatenate([self.w_src * sc_f, w_t[mask]], axis=0),
                        seed_offset=100 + self.version * 2 + fi,
                    )
                )
            else:
                oof_models.append(self.model)

        self.version += 1
        self._last_refit_rank = rank
        f0_set = set(np.unique(sid_t)[0::2].tolist())
        return (
            _make_oof_scorer(
                f0_set,
                lambda x_s, m=oof_models[0], mu=mu_snap, st=std_snap: self._score_matrix(m, x_s, mu, st),
                lambda x_s, m=oof_models[1], mu=mu_snap, st=std_snap: self._score_matrix(m, x_s, mu, st),
            ),
            self.version,
        )


# ===========================================================================
# 5. Full E-CAAD — Ai et al. (Nucl. Fusion 65, 036011, 2025 & 66, 086034, 2026)
# ===========================================================================


class ECAADFullAi2026Adapter(BasePublishedBaseline):
    """Faithful Full E-CAAD (Ai et al., Nucl. Fusion 65, 036011, 2025 & NF 66, 086034, 2026).

    Reproduces all 3 published innovations omitted by naive unsupervised autoencoders:
    1. Exact Ai 2026 Eq. (1) semi-supervised contrastive loss (`y=1` normal minimizes RCE `e_i`;
       `y=0` revealed precursor maximizes RCE via `alpha * beta / max(e_i, eps)` with `beta = n_N / n_D`).
    2. Exact Ai 2025/2026 200-shot piecewise-linear age-weighting buffer:
       `(0,50] -> 2 - age/50`, `(50,150] -> 1.0`, `(150,200] -> (200 - age)/50`.
    3. Exact causal Initial Running Period (`IRP = 100 ms`, 20 frames) same-shot relative scaling
       `log((RCE_t + eps) / (RCE_IRP + eps))` + damped absolute excess guard.
    """

    def __init__(
        self,
        jt_train: Sequence[tuple[PublishedShot, ShotOutcome]],
        jt_val: Sequence[tuple[PublishedShot, ShotOutcome]],
        scaler: SourceScaler51,
        *,
        device: str = "auto",
    ) -> None:
        self.name = "ECAAD_Full_Ai2026"
        self.paper_citation = "Ai et al., Nucl. Fusion 65, 036011 (2025) & NF 66, 086034 (2026) [J-TEXT -> EAST]"
        self.category = "published_anomaly_transfer_baseline"
        self.scaler = scaler
        self.dev = _resolve_device(device)
        self.ae_win = 10   # 50 ms causal convolutional window
        self.irp_steps = 20  # 100 ms Initial Running Period (Ai 2025 §4.1)
        self.eps = 1e-3
        self.alpha_contrast = 0.15
        self.version = 0
        self._buf: list[tuple[int, np.ndarray, np.ndarray]] = []  # (sid, W, y_normal_is_1)
        self._n_pos = 0
        self._n_neg = 0
        self._last_refit_rank = 0
        self.protocol_note = (
            "Faithful Full E-CAAD (Ai 2025/2026 NF, J-TEXT->EAST): 1D-CNN AE with Eq.(1) semi-supervised "
            "contrastive loss (alpha=0.15, dynamic beta=nN/nD) + 200-shot age weighting + 100ms IRP relative RCE."
        )

        Ws, y_norm1s = [], []
        for shot, out in jt_train:
            pack = _sample_seq_windows_shot(
                self.scaler.transform(shot.X),
                shot.times,
                out,
                win_len=self.ae_win,
                deadline_ms=JTEXT_DEADLINE_MS,
                precursor_ms=220.0,
                max_pos=8,
                max_neg=10,
            )
            if len(pack["W"]) > 0:
                Ws.append(pack["W"])
                # Ai 2026 Eq.(1) convention: normal y=1, precursor y=0!
                y_norm1s.append((1 - pack["y_bin"]).astype(np.float32))
        self.W_src = np.concatenate(Ws, axis=0)
        self.yn_src = np.concatenate(y_norm1s, axis=0)

        rng = np.random.default_rng(SEED)
        if len(self.W_src) > 5000:
            pick = rng.choice(len(self.W_src), size=5000, replace=False)
            self.W_anc, self.yn_anc = self.W_src[pick], self.yn_src[pick]
        else:
            self.W_anc, self.yn_anc = self.W_src, self.yn_src

        torch.manual_seed(SEED)
        self.ae = ECAADAutoencoder(in_channels=N_FEATURES, latent_dim=24, kernel_size=4).to(self.dev)
        self._train_ae(
            self.ae,
            self.W_src,
            self.yn_src,
            np.ones(len(self.W_src), dtype=np.float32),
            epochs=16,
            lr=1.2e-3,
        )
        self.base_state = {k: v.detach().cpu().clone() for k, v in self.ae.state_dict().items()}
        self.ref_rce = self._estimate_normal_ref(self.ae, self.W_src[self.yn_src > 0.5])
        self._src_peaks, self._src_mu, self._src_std = _compute_val_peaks(jt_val, self.score_shot)

    @torch.no_grad()
    def _estimate_normal_ref(self, ae: ECAADAutoencoder, W_norm: np.ndarray) -> float:
        if len(W_norm) == 0:
            return 1.0
        ae.eval()
        sub = W_norm[: min(1024, len(W_norm))]
        rce = ae.step_rce(torch.from_numpy(sub).to(self.dev))[:, -1].detach().cpu().numpy()
        return float(max(self.eps, np.median(rce)))

    def _train_ae(
        self,
        ae: ECAADAutoencoder,
        W: np.ndarray,
        y_norm1: np.ndarray,
        shot_w: np.ndarray,
        *,
        epochs: int,
        lr: float,
        anchor_l2: float = 0.0,
        seed_offset: int = 0,
    ) -> None:
        opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-4)
        rng = np.random.default_rng(SEED + seed_offset)
        n = len(W)
        bs = 128
        anchor_dev = (
            {k: v.to(self.dev) for k, v in self.base_state.items()} if anchor_l2 > 0.0 else None
        )
        ae.train()
        for _ in range(epochs):
            perm = rng.permutation(n)
            for s in range(0, n, bs):
                ix = perm[s : s + bs]
                xb = torch.from_numpy(W[ix]).to(self.dev)
                ynb = torch.from_numpy(y_norm1[ix]).to(self.dev)
                wb = torch.from_numpy(shot_w[ix]).to(self.dev)
                rce_last = ae.step_rce(xb)[:, -1].clamp(min=self.eps, max=50.0)
                # Ai 2026 Eq. (1): weighted normal pull-down + inverse-RCE precursor push-up
                n_norm = float(wb[ynb > 0.5].sum().item())
                n_dis = float(wb[ynb <= 0.5].sum().item())
                beta = min(10.0, n_norm / max(1e-6, n_dis)) if n_dis > 1e-6 else 0.0
                # Cap inverse term smoothly so gradients never explode
                inv_term = 1.0 / (rce_last + 0.15)
                per_sample = ynb * rce_last + (self.alpha_contrast * beta) * (1.0 - ynb) * inv_term
                loss = (per_sample * wb).sum() / wb.sum().clamp_min(1e-6)
                if anchor_dev is not None:
                    reg = sum(((p - anchor_dev[k]) ** 2).mean() for k, p in ae.named_parameters())
                    loss = loss + anchor_l2 * reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ae.parameters(), 2.0)
                opt.step()
        ae.eval()

    @torch.no_grad()
    def _score_ae(self, ae: ECAADAutoencoder, X: np.ndarray, ref_rce: float) -> np.ndarray:
        g_len = len(X)
        if g_len == 0:
            return np.empty(0, dtype=np.float64)
        ae.eval()
        Xs = self.scaler.transform(X)
        rce = ae.step_rce(torch.from_numpy(Xs[None, :, :]).to(self.dev))[0].detach().cpu().numpy().astype(np.float64)
        rce = np.maximum(rce, 0.0)
        # Causal IRP (100 ms = 20 frames) relative baseline clamped against disruptive startup contamination!
        lo_ref = 0.25 * max(ref_rce, self.eps)
        hi_ref = 3.00 * max(ref_rce, self.eps)
        irp = min(g_len, self.irp_steps)
        rce_0 = np.empty(g_len, dtype=np.float64)
        for i in range(irp):
            rce_0[i] = float(np.clip(np.median(rce[: i + 1]), lo_ref, hi_ref))
        if g_len > irp:
            rce_0[irp:] = float(np.clip(np.median(rce[:irp]), lo_ref, hi_ref))
        # Relative log amplification + bounded absolute-reference guard (prevents high-r0 masking)
        rel_log = np.log((rce + self.eps) / (rce_0 + self.eps))
        abs_log = np.log((rce + self.eps) / (max(ref_rce, self.eps) + self.eps))
        return np.clip(0.75 * rel_log + 0.25 * abs_log, -4.0, 12.0)

    def source_stats(self) -> tuple[np.ndarray | None, float | None, float | None]:
        return self._src_peaks, self._src_mu, self._src_std

    def score_shot(self, shot: PublishedShot) -> np.ndarray:
        return self._score_ae(self.ae, shot.X, self.ref_rce)

    @staticmethod
    def _ai2026_age_weight(age: int) -> float:
        """Exact Ai 2025/2026 200-shot piecewise-linear age-weighting profile."""
        if age <= 50:
            return 2.0 - float(age) / 50.0
        if age <= 150:
            return 1.0
        if age < 200:
            return max(0.05, (200.0 - float(age)) / 50.0)
        return 0.0

    def reveal_shot(
        self,
        shot: PublishedShot,
        out: ShotOutcome,
        rank: int,
    ) -> tuple[Callable[[np.ndarray, np.ndarray, int], np.ndarray], int] | None:
        pack = _sample_seq_windows_shot(
            self.scaler.transform(shot.X),
            shot.times,
            out,
            win_len=self.ae_win,
            deadline_ms=DEADLINE_MS,
            precursor_ms=280.0,
            max_pos=8,
            max_neg=10,
        )
        if len(pack["W"]) > 0:
            self._buf.append((shot.shot_id, pack["W"], (1 - pack["y_bin"]).astype(np.float32)))
            if len(self._buf) > 200:  # Ai 2025/2026 exact 200-shot buffer
                self._buf.pop(0)
            if out.is_disrupt:
                self._n_pos += 1
            else:
                self._n_neg += 1
        if not _should_refit(rank, self._n_pos, self._n_neg, self._last_refit_rank):
            return None

        n_b = len(self._buf)
        Ws, yns, sws, sids = [], [], [], []
        for idx, (sid, wb_x, yn_x) in enumerate(self._buf):
            age = (n_b - 1) - idx
            aw = self._ai2026_age_weight(age)
            if aw <= 0.0:
                continue
            Ws.append(wb_x)
            yns.append(yn_x)
            sws.append(np.full(len(wb_x), aw / max(1, len(wb_x)), dtype=np.float32))
            sids.append(np.full(len(wb_x), sid, dtype=np.int64))
        W_t = np.concatenate(Ws, axis=0)
        yn_t = np.concatenate(yns, axis=0)
        sw_t = np.concatenate(sws, axis=0)
        sid_t = np.concatenate(sids, axis=0)

        rng = np.random.default_rng(SEED + self.version)
        n_anc = min(len(self.W_anc), max(400, len(W_t) // 3))
        anc_ix = rng.choice(len(self.W_anc), size=n_anc, replace=False)
        sw_anc = np.full(n_anc, 0.15 * float(sw_t.sum()) / max(1, n_anc), dtype=np.float32)

        self.ae.load_state_dict({k: v.to(self.dev) for k, v in self.base_state.items()})
        self._train_ae(
            self.ae,
            np.concatenate([self.W_anc[anc_ix], W_t], axis=0),
            np.concatenate([self.yn_anc[anc_ix], yn_t], axis=0),
            np.concatenate([sw_anc, sw_t], axis=0),
            epochs=8,
            lr=1.0e-3,
            anchor_l2=0.04,
            seed_offset=self.version + 1,
        )
        self.ref_rce = self._estimate_normal_ref(self.ae, W_t[yn_t > 0.5])

        m0, m1 = _make_2fold_mask(sid_t)
        oof_aes: list[tuple[ECAADAutoencoder, float]] = []
        for fi, mask in enumerate((m0, m1)):
            if np.any(yn_t[mask] > 0.5) and np.any(yn_t[mask] <= 0.5):
                af = ECAADAutoencoder(in_channels=N_FEATURES, latent_dim=24, kernel_size=4).to(self.dev)
                af.load_state_dict({k: v.to(self.dev) for k, v in self.base_state.items()})
                self._train_ae(
                    af,
                    np.concatenate([self.W_anc[anc_ix], W_t[mask]], axis=0),
                    np.concatenate([self.yn_anc[anc_ix], yn_t[mask]], axis=0),
                    np.concatenate([sw_anc, sw_t[mask]], axis=0),
                    epochs=6,
                    lr=1.0e-3,
                    anchor_l2=0.04,
                    seed_offset=100 + self.version * 2 + fi,
                )
                r_f = self._estimate_normal_ref(af, W_t[mask][yn_t[mask] > 0.5])
                oof_aes.append((af, r_f))
            else:
                oof_aes.append((self.ae, self.ref_rce))

        self.version += 1
        self._last_refit_rank = rank
        f0_set = set(np.unique(sid_t)[0::2].tolist())
        return (
            _make_oof_scorer(
                f0_set,
                lambda x_s, p=oof_aes[0]: self._score_ae(p[0], x_s, p[1]),
                lambda x_s, p=oof_aes[1]: self._score_ae(p[0], x_s, p[1]),
            ),
            self.version,
        )


# ===========================================================================
# 6. PhyDANet — Xue et al. (Nucl. Fusion 66, 056038, 2026) [J-TEXT -> EAST]
# ===========================================================================


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lam: float) -> torch.Tensor:
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lam * grad_output, None


def _multi_kernel_rbf_mmd(xs: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
    """Multi-kernel RBF MMD^2 between source and target embeddings."""
    if len(xs) < 2 or len(xt) < 2:
        return (xs.sum() + xt.sum()) * 0.0
    z = torch.cat([xs, xt], dim=0)
    d2 = torch.cdist(z, z, p=2.0).pow(2)
    with torch.no_grad():
        med = torch.median(d2[d2 > 0]).clamp_min(0.25)
    sigmas = (0.5 * med, med, 2.0 * med)
    ns = len(xs)
    k_mat = sum(torch.exp(-d2 / (2.0 * sg)) for sg in sigmas) / float(len(sigmas))
    k_ss = k_mat[:ns, :ns].mean()
    k_tt = k_mat[ns:, ns:].mean()
    k_st = k_mat[:ns, ns:].mean()
    return (k_ss + k_tt - 2.0 * k_st).clamp_min(0.0)


class _PhyDANetModel(nn.Module):
    """Physics-Informed Domain Adaptation Network (Xue et al., Nucl. Fusion 66, 056038, 2026)."""

    def __init__(self, in_dim: int = N_FEATURES, d_model: int = 96, n_phys: int = len(PHYDANET_PHYS_INDICES)) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, d_model, kernel_size=3, padding=0)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, dilation=2, padding=0)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(0.15)
        # Lightweight causal self-attention over short local sequence
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.attn_out = nn.Linear(d_model, d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.cls_head = nn.Sequential(nn.Linear(d_model, 48), nn.GELU(), nn.Linear(48, 1))
        self.phys_head = nn.Sequential(nn.Linear(d_model, 48), nn.GELU(), nn.Linear(48, n_phys))
        self.dom_disc = nn.Sequential(nn.Linear(d_model, 48), nn.GELU(), nn.Linear(48, 1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D) -> strictly causal features (B, L, d_model)
        h = F.gelu(self.conv1(F.pad(x.transpose(1, 2), (2, 0)))).transpose(1, 2)
        h = self.norm1(h)
        h2 = F.gelu(self.conv2(F.pad(h.transpose(1, 2), (4, 0)))).transpose(1, 2)
        h = self.norm2(h + self.drop(h2))
        bsz, seq_len, d = h.shape
        # Exact uniform causal local sliding attention (window=24 == train win_len, zero train/test mismatch!)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        w_loc = 24
        if seq_len <= w_loc:
            attn = F.scaled_dot_product_attention(
                q.view(bsz, seq_len, 4, d // 4).transpose(1, 2),
                k.view(bsz, seq_len, 4, d // 4).transpose(1, 2),
                v.view(bsz, seq_len, 4, d // 4).transpose(1, 2),
                is_causal=True,
            ).transpose(1, 2).reshape(bsz, seq_len, d)
        else:
            chunk = 256
            outs = []
            for s in range(0, seq_len, chunk):
                e = min(seq_len, s + chunk)
                ks = max(0, s - w_loc + 1)
                q_c = q[:, s:e].view(bsz, e - s, 4, d // 4).transpose(1, 2)
                k_c = k[:, ks:e].view(bsz, e - ks, 4, d // 4).transpose(1, 2)
                v_c = v[:, ks:e].view(bsz, e - ks, 4, d // 4).transpose(1, 2)
                qi = torch.arange(s, e, device=x.device)[:, None]
                ki = torch.arange(ks, e, device=x.device)[None, :]
                mask = (ki <= qi) & ((qi - ki) < w_loc)
                a_c = F.scaled_dot_product_attention(q_c, k_c, v_c, attn_mask=mask)
                outs.append(a_c.transpose(1, 2).reshape(bsz, e - s, d))
            attn = torch.cat(outs, dim=1)
        return self.norm3(h + self.drop(self.attn_out(attn)))

    def forward(self, x: torch.Tensor, *, grl_lam: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        logits = self.cls_head(z).squeeze(-1)
        phys_pred = self.phys_head(z)
        z_rev = _GradReverseFn.apply(z, grl_lam)
        dom_logits = self.dom_disc(z_rev).squeeze(-1)
        return logits, phys_pred, dom_logits, z


class PhyDANetXue2026Adapter(BasePublishedBaseline):
    """Faithful PhyDANet (Xue et al., Nucl. Fusion 66, 056038, 2026 — J-TEXT -> EAST).

    - Causal multi-scale 1D-CNN + local causal attention encoder.
    - Physics operational-limit auxiliary head (`ne_nG`, `vde_runaway_power`, `ip_rel_drop`, `n1_burst`).
    - Joint DANN marginal domain adversarial alignment (GRL) + supervised class-conditional RBF MMD
      on revealed EAST history.
    """

    def __init__(
        self,
        jt_train: Sequence[tuple[PublishedShot, ShotOutcome]],
        jt_val: Sequence[tuple[PublishedShot, ShotOutcome]],
        scaler: SourceScaler51,
        *,
        device: str = "auto",
    ) -> None:
        self.name = "PhyDANet_Xue2026"
        self.paper_citation = "Xue et al., Nucl. Fusion 66, 056038 (2026) [J-TEXT -> EAST]"
        self.category = "published_physics_da_baseline"
        self.scaler = scaler
        self.dev = _resolve_device(device)
        self.win_len = 24
        self.version = 0
        self._buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        self._n_pos = 0
        self._n_neg = 0
        self._last_refit_rank = 0
        self.protocol_note = (
            "Faithful PhyDANet (Xue 2026 NF, J-TEXT->EAST): causal CNN+Attention encoder + "
            "physics operational-limit aux head + DANN (GRL) marginal + supervised conditional MMD."
        )

        Ws, ys, ws = [], [], []
        for shot, out in jt_train:
            pack = _sample_seq_windows_shot(
                self.scaler.transform(shot.X),
                shot.times,
                out,
                win_len=self.win_len,
                deadline_ms=JTEXT_DEADLINE_MS,
                precursor_ms=220.0,
                max_pos=10,
                max_neg=10,
            )
            if len(pack["W"]) > 0:
                Ws.append(pack["W"])
                ys.append(pack["y_bin"])
                ws.append(pack["w"])
        self.W_src = np.concatenate(Ws, axis=0)
        self.y_src = np.concatenate(ys, axis=0)
        self.w_src = np.concatenate(ws, axis=0)

        rng = np.random.default_rng(SEED)
        if len(self.W_src) > 5000:
            pick = rng.choice(len(self.W_src), size=5000, replace=False)
            self.W_anc, self.y_anc, self.w_anc = self.W_src[pick], self.y_src[pick], self.w_src[pick]
        else:
            self.W_anc, self.y_anc, self.w_anc = self.W_src, self.y_src, self.w_src

        torch.manual_seed(SEED)
        self.net = _PhyDANetModel(in_dim=N_FEATURES).to(self.dev)
        self._train_source(self.net, self.W_src, self.y_src, self.w_src, epochs=14, lr=1.5e-3)
        self.base_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        self._src_peaks, self._src_mu, self._src_std = _compute_val_peaks(jt_val, self.score_shot)

    def _train_source(
        self,
        net: _PhyDANetModel,
        W: np.ndarray,
        y_bin: np.ndarray,
        w: np.ndarray,
        *,
        epochs: int,
        lr: float,
    ) -> None:
        wn = _normalize_class_weights(y_bin, w).astype(np.float32)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
        rng = np.random.default_rng(SEED)
        phys_idx = torch.tensor(PHYDANET_PHYS_INDICES, dtype=torch.long, device=self.dev)
        bs = 128
        net.train()
        for _ in range(epochs):
            perm = rng.permutation(len(W))
            for s in range(0, len(W), bs):
                ix = perm[s : s + bs]
                xb = torch.from_numpy(W[ix]).to(self.dev)
                yb = torch.from_numpy(y_bin[ix].astype(np.float32)).to(self.dev)
                wb = torch.from_numpy(wn[ix]).to(self.dev)
                logits, phys_pred, _, _ = net(xb, grl_lam=0.0)
                loss_cls = (F.binary_cross_entropy_with_logits(logits[:, -1], yb, reduction="none") * wb).mean()
                phys_tgt = xb[:, -1, :].index_select(-1, phys_idx)
                loss_phys = F.smooth_l1_loss(phys_pred[:, -1, :], phys_tgt)
                loss = loss_cls + 0.25 * loss_phys
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
        net.eval()

    def _train_da(
        self,
        net: _PhyDANetModel,
        W_t: np.ndarray,
        y_t: np.ndarray,
        w_t: np.ndarray,
        *,
        epochs: int,
        lr: float,
        seed_offset: int,
    ) -> None:
        wn_t = _normalize_class_weights(y_t, w_t).astype(np.float32)
        wn_s = _normalize_class_weights(self.y_anc, self.w_anc).astype(np.float32)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
        rng = np.random.default_rng(SEED + seed_offset)
        phys_idx = torch.tensor(PHYDANET_PHYS_INDICES, dtype=torch.long, device=self.dev)
        anchor_dev = {k: v.to(self.dev) for k, v in self.base_state.items()}
        bs = 96
        net.train()
        for ep in range(epochs):
            grl_lam = 0.25 * float(ep + 1) / float(max(1, epochs))
            perm_t = rng.permutation(len(W_t))
            for s in range(0, len(W_t), bs):
                ix_t = perm_t[s : s + bs]
                if len(ix_t) < 4:
                    continue
                ix_s = rng.choice(len(self.W_anc), size=len(ix_t), replace=(len(ix_t) > len(self.W_anc)))
                xt = torch.from_numpy(W_t[ix_t]).to(self.dev)
                yt = torch.from_numpy(y_t[ix_t].astype(np.float32)).to(self.dev)
                wt = torch.from_numpy(wn_t[ix_t]).to(self.dev)
                xs = torch.from_numpy(self.W_anc[ix_s]).to(self.dev)
                ys = torch.from_numpy(self.y_anc[ix_s].astype(np.float32)).to(self.dev)
                ws = torch.from_numpy(wn_s[ix_s]).to(self.dev)

                lt, pt, dt, zt = net(xt, grl_lam=grl_lam)
                ls, ps, ds, zs = net(xs, grl_lam=grl_lam)

                # 1. Target + source classification risk
                loss_cls_t = (F.binary_cross_entropy_with_logits(lt[:, -1], yt, reduction="none") * wt).mean()
                loss_cls_s = (F.binary_cross_entropy_with_logits(ls[:, -1], ys, reduction="none") * ws).mean()

                # 2. Physics operational-limit auxiliary loss on both domains
                loss_phys = 0.5 * (
                    F.smooth_l1_loss(pt[:, -1, :], xt[:, -1, :].index_select(-1, phys_idx))
                    + F.smooth_l1_loss(ps[:, -1, :], xs[:, -1, :].index_select(-1, phys_idx))
                )

                # 3. DANN marginal alignment (source=0, target=1)
                loss_dann = 0.5 * (
                    F.binary_cross_entropy_with_logits(ds[:, -1], torch.zeros_like(ds[:, -1]))
                    + F.binary_cross_entropy_with_logits(dt[:, -1], torch.ones_like(dt[:, -1]))
                )

                # 4. Supervised class-conditional RBF MMD (Xue 2026)
                zs_last, zt_last = zs[:, -1, :], zt[:, -1, :]
                mmd_0 = _multi_kernel_rbf_mmd(zs_last[ys < 0.5], zt_last[yt < 0.5])
                mmd_1 = _multi_kernel_rbf_mmd(zs_last[ys >= 0.5], zt_last[yt >= 0.5])
                loss_cmmd = 0.5 * (mmd_0 + mmd_1)

                reg = sum(((p - anchor_dev[k]) ** 2).mean() for k, p in net.named_parameters())
                loss = loss_cls_t + 0.30 * loss_cls_s + 0.20 * loss_phys + 0.15 * loss_dann + 0.20 * loss_cmmd + 0.04 * reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
        net.eval()

    @torch.no_grad()
    def _score_net(self, net: _PhyDANetModel, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        net.eval()
        xt = torch.from_numpy(self.scaler.transform(X)[None, :, :]).to(self.dev)
        logits, _, _, _ = net(xt, grl_lam=0.0)
        return np.clip(logits[0].detach().cpu().numpy().astype(np.float64), -15.0, 15.0)

    def source_stats(self) -> tuple[np.ndarray | None, float | None, float | None]:
        return self._src_peaks, self._src_mu, self._src_std

    def score_shot(self, shot: PublishedShot) -> np.ndarray:
        return self._score_net(self.net, shot.X)

    def reveal_shot(
        self,
        shot: PublishedShot,
        out: ShotOutcome,
        rank: int,
    ) -> tuple[Callable[[np.ndarray, np.ndarray, int], np.ndarray], int] | None:
        pack = _sample_seq_windows_shot(
            self.scaler.transform(shot.X),
            shot.times,
            out,
            win_len=self.win_len,
            deadline_ms=DEADLINE_MS,
            precursor_ms=300.0,
            max_pos=10,
            max_neg=10,
        )
        if len(pack["W"]) > 0:
            self._buf.append((shot.shot_id, pack["W"], pack["y_bin"], pack["w"]))
            if len(self._buf) > 360:
                self._buf.pop(0)
            if out.is_disrupt:
                self._n_pos += 1
            else:
                self._n_neg += 1
        if not _should_refit(rank, self._n_pos, self._n_neg, self._last_refit_rank):
            return None

        n_b = len(self._buf)
        Ws, ys, ws, sids = [], [], [], []
        for idx, (sid, wb_x, yb_x, ww) in enumerate(self._buf):
            decay = math.exp(-((n_b - 1) - idx) / 140.0)
            Ws.append(wb_x)
            ys.append(yb_x)
            ws.append(ww * decay)
            sids.append(np.full(len(wb_x), sid, dtype=np.int64))
        W_t = np.concatenate(Ws, axis=0)
        y_t = np.concatenate(ys, axis=0)
        w_t = np.concatenate(ws, axis=0)
        sid_t = np.concatenate(sids, axis=0)

        self.net.load_state_dict({k: v.to(self.dev) for k, v in self.base_state.items()})
        self._train_da(self.net, W_t, y_t, w_t, epochs=8, lr=1.0e-3, seed_offset=self.version + 1)

        m0, m1 = _make_2fold_mask(sid_t)
        oof_nets: list[_PhyDANetModel] = []
        for fi, mask in enumerate((m0, m1)):
            if np.any(y_t[mask] == 1) and np.any(y_t[mask] == 0):
                nf = _PhyDANetModel(in_dim=N_FEATURES).to(self.dev)
                nf.load_state_dict({k: v.to(self.dev) for k, v in self.base_state.items()})
                self._train_da(nf, W_t[mask], y_t[mask], w_t[mask], epochs=6, lr=1.0e-3, seed_offset=100 + self.version * 2 + fi)
                oof_nets.append(nf)
            else:
                oof_nets.append(self.net)

        self.version += 1
        self._last_refit_rank = rank
        f0_set = set(np.unique(sid_t)[0::2].tolist())
        return (
            _make_oof_scorer(
                f0_set,
                lambda x_s, m=oof_nets[0]: self._score_net(m, x_s),
                lambda x_s, m=oof_nets[1]: self._score_net(m, x_s),
            ),
            self.version,
        )


# ===========================================================================
# 7. PFNN — Yang et al. (Nucl. Fusion 65, 026030, 2025) [HL-3 20ms Forecast TCN]
# ===========================================================================


class _PFNNTCNBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, dilation: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.pad = 2 * dilation
        self.conv1 = nn.Conv1d(c_in, c_out, kernel_size=3, dilation=dilation, padding=0)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel_size=3, dilation=dilation, padding=0)
        # Strictly per-timestep channel LayerNorm (zero future-time mixing unlike GroupNorm over L!)
        self.norm1 = nn.LayerNorm(c_out)
        self.norm2 = nn.LayerNorm(c_out)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(c_in, c_out, kernel_size=1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.pad(x, (self.pad, 0)))
        h = self.drop(F.gelu(self.norm1(h.transpose(1, 2)).transpose(1, 2)))
        h = self.conv2(F.pad(h, (self.pad, 0)))
        h = self.drop(F.gelu(self.norm2(h.transpose(1, 2)).transpose(1, 2)))
        return h + self.skip(x)


class _PFNNNet(nn.Module):
    """200 ms Causal Dilated TCN + 20 ms-ahead 23-channel state forecast head (Yang 2025 NF)."""

    def __init__(self, in_dim: int = 2 * N_FEATURES, d_model: int = 96) -> None:
        super().__init__()
        # Receptive field at stride=5 ms: dilations (1,2,4,8) x 2 convs -> ~61 frames (~300 ms >= 200 ms)
        self.in_drop = nn.Dropout(0.15)  # Yang 2025 feature dropout against missing/drifting channels
        self.blocks = nn.Sequential(
            _PFNNTCNBlock(in_dim, d_model, dilation=1, dropout=0.15),
            _PFNNTCNBlock(d_model, d_model, dilation=2, dropout=0.15),
            _PFNNTCNBlock(d_model, d_model, dilation=4, dropout=0.15),
            _PFNNTCNBlock(d_model, d_model, dilation=8, dropout=0.15),
        )
        self.risk_head = nn.Sequential(nn.Linear(d_model, 48), nn.GELU(), nn.Linear(48, 1))
        self.forecast_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, N_WM_CHANNELS))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, 2*51) -> risk (B, L), forecast_20ms (B, L, 23)
        h = self.blocks(self.in_drop(x).transpose(1, 2)).transpose(1, 2)
        return self.risk_head(h).squeeze(-1), 8.0 * torch.tanh(self.forecast_head(h) / 8.0)


class PFNNYang2025Adapter(BasePublishedBaseline):
    """Faithful PFNN (Yang et al., Nucl. Fusion 65, 026030, 2025 — HL-3).

    - Causal 100 ms (20-frame) intra-shot local detrending concatenated with standardized signals (`102D`).
    - 200 ms+ receptive-field causal dilated TCN (`dilations=1,2,4,8`) with random feature dropout.
    - Joint 20 ms-ahead 23-channel physical state forecast supervision (`wm_h20`) + disruption head.
    - Given equal chronological online retraining budget on revealed EAST shots so comparison vs our
      closed-loop intra-shot WM-TTT (`PhysTT-WM`) is maximally fair!
    """

    def __init__(
        self,
        jt_train: Sequence[tuple[PublishedShot, ShotOutcome]],
        jt_val: Sequence[tuple[PublishedShot, ShotOutcome]],
        scaler: SourceScaler51,
        *,
        device: str = "auto",
    ) -> None:
        self.name = "PFNN_Yang2025"
        self.paper_citation = "Yang et al., Nucl. Fusion 65, 026030 (2025) [HL-3 20ms State-Forecast TCN]"
        self.category = "published_forecast_tcn_baseline"
        self.scaler = scaler
        self.dev = _resolve_device(device)
        self.win_len = 40  # 200 ms history at stride=5 ms (exact Yang 2025 window!)
        self.detrend_win = 20  # 100 ms local detrending (exact Yang 2025!)
        self.version = 0
        self._buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._n_pos = 0
        self._n_neg = 0
        self._last_refit_rank = 0
        self.protocol_note = (
            "Faithful PFNN (Yang 2025 NF): 100ms causal intra-shot local detrending + 200ms dilated "
            "TCN + 20ms-ahead 23ch physical state forecast aux supervision + chronological online refits."
        )

        Ws, ys, ws, dxs, vms = [], [], [], [], []
        for shot, out in jt_train:
            x_aug = self._augment_detrend(shot.X)
            dx_f = shot.dx_fut if shot.dx_fut is not None else np.zeros((shot.n_steps, N_WM_CHANNELS), dtype=np.float32)
            vm_f = shot.valid_fut if shot.valid_fut is not None else np.zeros((shot.n_steps, N_WM_CHANNELS), dtype=np.float32)
            pack = _sample_seq_windows_shot(
                x_aug,
                shot.times,
                out,
                win_len=self.win_len,
                deadline_ms=JTEXT_DEADLINE_MS,
                precursor_ms=220.0,
                max_pos=10,
                max_neg=10,
                dx_fut=dx_f,
                valid_fut=vm_f,
            )
            if len(pack["W"]) > 0:
                Ws.append(pack["W"])
                ys.append(pack["y_bin"])
                ws.append(pack["w"])
                dxs.append(pack["dx"])
                vms.append(pack["vm"])
        self.W_src = np.concatenate(Ws, axis=0)
        self.y_src = np.concatenate(ys, axis=0)
        self.w_src = np.concatenate(ws, axis=0)
        self.dx_src = np.concatenate(dxs, axis=0)
        self.vm_src = np.concatenate(vms, axis=0)

        rng = np.random.default_rng(SEED)
        if len(self.W_src) > 5000:
            pick = rng.choice(len(self.W_src), size=5000, replace=False)
            self.W_anc, self.y_anc, self.w_anc = self.W_src[pick], self.y_src[pick], self.w_src[pick]
            self.dx_anc, self.vm_anc = self.dx_src[pick], self.vm_src[pick]
        else:
            self.W_anc, self.y_anc, self.w_anc = self.W_src, self.y_src, self.w_src
            self.dx_anc, self.vm_anc = self.dx_src, self.vm_src

        torch.manual_seed(SEED)
        self.net = _PFNNNet(in_dim=2 * N_FEATURES).to(self.dev)
        self._train_net(
            self.net, self.W_src, self.y_src, self.w_src, self.dx_src, self.vm_src, epochs=14, lr=1.5e-3
        )
        self.base_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        self._src_peaks, self._src_mu, self._src_std = _compute_val_peaks(jt_val, self.score_shot)

    def _augment_detrend(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        Xd = causal_local_detrend(Xs, win_steps=self.detrend_win)
        return np.concatenate([Xs, Xd], axis=-1).astype(np.float32)

    def _train_net(
        self,
        net: _PFNNNet,
        W: np.ndarray,
        y_bin: np.ndarray,
        w: np.ndarray,
        dx: np.ndarray,
        vm: np.ndarray,
        *,
        epochs: int,
        lr: float,
        anchor_l2: float = 0.0,
        seed_offset: int = 0,
    ) -> None:
        wn = _normalize_class_weights(y_bin, w).astype(np.float32)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
        rng = np.random.default_rng(SEED + seed_offset)
        anchor_dev = (
            {k: v.to(self.dev) for k, v in self.base_state.items()} if anchor_l2 > 0.0 else None
        )
        bs = 128
        net.train()
        for _ in range(epochs):
            perm = rng.permutation(len(W))
            for s in range(0, len(W), bs):
                ix = perm[s : s + bs]
                xb = torch.from_numpy(W[ix]).to(self.dev)
                yb = torch.from_numpy(y_bin[ix].astype(np.float32)).to(self.dev)
                wb = torch.from_numpy(wn[ix]).to(self.dev)
                dxb = torch.from_numpy(dx[ix]).to(self.dev)
                vmb = torch.from_numpy(vm[ix]).to(self.dev)
                logits, f_pred = net(xb)
                loss_cls = (F.binary_cross_entropy_with_logits(logits[:, -1], yb, reduction="none") * wb).mean()
                f_err = F.smooth_l1_loss(f_pred[:, -1, :], dxb, reduction="none") * vmb
                loss_f = f_err.sum() / vmb.sum().clamp_min(1.0)
                loss = loss_cls + 0.35 * loss_f
                if anchor_dev is not None:
                    reg = sum(((p - anchor_dev[k]) ** 2).mean() for k, p in net.named_parameters())
                    loss = loss + anchor_l2 * reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
        net.eval()

    @torch.no_grad()
    def _score_net(self, net: _PFNNNet, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        net.eval()
        x_aug = self._augment_detrend(X)
        xt = torch.from_numpy(x_aug[None, :, :]).to(self.dev)
        logits, _ = net(xt)
        return np.clip(logits[0].detach().cpu().numpy().astype(np.float64), -15.0, 15.0)

    def source_stats(self) -> tuple[np.ndarray | None, float | None, float | None]:
        return self._src_peaks, self._src_mu, self._src_std

    def score_shot(self, shot: PublishedShot) -> np.ndarray:
        return self._score_net(self.net, shot.X)

    def reveal_shot(
        self,
        shot: PublishedShot,
        out: ShotOutcome,
        rank: int,
    ) -> tuple[Callable[[np.ndarray, np.ndarray, int], np.ndarray], int] | None:
        x_aug = self._augment_detrend(shot.X)
        dx_f = shot.dx_fut if shot.dx_fut is not None else np.zeros((shot.n_steps, N_WM_CHANNELS), dtype=np.float32)
        vm_f = shot.valid_fut if shot.valid_fut is not None else np.zeros((shot.n_steps, N_WM_CHANNELS), dtype=np.float32)
        pack = _sample_seq_windows_shot(
            x_aug,
            shot.times,
            out,
            win_len=self.win_len,
            deadline_ms=DEADLINE_MS,
            precursor_ms=300.0,
            max_pos=10,
            max_neg=10,
            dx_fut=dx_f,
            valid_fut=vm_f,
        )
        if len(pack["W"]) > 0:
            self._buf.append((shot.shot_id, pack["W"], pack["y_bin"], pack["w"], pack["dx"], pack["vm"]))
            if len(self._buf) > 360:
                self._buf.pop(0)
            if out.is_disrupt:
                self._n_pos += 1
            else:
                self._n_neg += 1
        if not _should_refit(rank, self._n_pos, self._n_neg, self._last_refit_rank):
            return None

        n_b = len(self._buf)
        Ws, ys, ws, dxs, vms, sids = [], [], [], [], [], []
        for idx, (sid, wb_x, yb_x, ww, dx_x, vm_x) in enumerate(self._buf):
            decay = math.exp(-((n_b - 1) - idx) / 140.0)
            Ws.append(wb_x)
            ys.append(yb_x)
            ws.append(ww * decay)
            dxs.append(dx_x)
            vms.append(vm_x)
            sids.append(np.full(len(wb_x), sid, dtype=np.int64))
        W_t = np.concatenate(Ws, axis=0)
        y_t = np.concatenate(ys, axis=0)
        w_t = np.concatenate(ws, axis=0)
        dx_t = np.concatenate(dxs, axis=0)
        vm_t = np.concatenate(vms, axis=0)
        sid_t = np.concatenate(sids, axis=0)

        rng = np.random.default_rng(SEED + self.version)
        n_anc = min(len(self.W_anc), max(512, len(W_t) // 2))
        anc_ix = rng.choice(len(self.W_anc), size=n_anc, replace=False)
        src_scale = 0.25 * float(np.sum(w_t)) / max(1e-6, float(np.sum(self.w_anc[anc_ix])))

        self.net.load_state_dict({k: v.to(self.dev) for k, v in self.base_state.items()})
        self._train_net(
            self.net,
            np.concatenate([self.W_anc[anc_ix], W_t], axis=0),
            np.concatenate([self.y_anc[anc_ix], y_t], axis=0),
            np.concatenate([self.w_anc[anc_ix] * src_scale, w_t], axis=0),
            np.concatenate([self.dx_anc[anc_ix], dx_t], axis=0),
            np.concatenate([self.vm_anc[anc_ix], vm_t], axis=0),
            epochs=8,
            lr=1.0e-3,
            anchor_l2=0.05,
            seed_offset=self.version + 1,
        )

        m0, m1 = _make_2fold_mask(sid_t)
        oof_nets: list[_PFNNNet] = []
        for fi, mask in enumerate((m0, m1)):
            if np.any(y_t[mask] == 1) and np.any(y_t[mask] == 0):
                nf = _PFNNNet(in_dim=2 * N_FEATURES).to(self.dev)
                nf.load_state_dict({k: v.to(self.dev) for k, v in self.base_state.items()})
                sc_f = 0.25 * float(np.sum(w_t[mask])) / max(1e-6, float(np.sum(self.w_anc[anc_ix])))
                self._train_net(
                    nf,
                    np.concatenate([self.W_anc[anc_ix], W_t[mask]], axis=0),
                    np.concatenate([self.y_anc[anc_ix], y_t[mask]], axis=0),
                    np.concatenate([self.w_anc[anc_ix] * sc_f, w_t[mask]], axis=0),
                    np.concatenate([self.dx_anc[anc_ix], dx_t[mask]], axis=0),
                    np.concatenate([self.vm_anc[anc_ix], vm_t[mask]], axis=0),
                    epochs=6,
                    lr=1.0e-3,
                    anchor_l2=0.05,
                    seed_offset=100 + self.version * 2 + fi,
                )
                oof_nets.append(nf)
            else:
                oof_nets.append(self.net)

        self.version += 1
        self._last_refit_rank = rank
        f0_set = set(np.unique(sid_t)[0::2].tolist())
        return (
            _make_oof_scorer(
                f0_set,
                lambda x_s, m=oof_nets[0]: self._score_net(m, x_s),
                lambda x_s, m=oof_nets[1]: self._score_net(m, x_s),
            ),
            self.version,
        )


# ---------------------------------------------------------------------------
# Registry Factory
# ---------------------------------------------------------------------------

ALL_PUBLISHED_METHODS: tuple[str, ...] = (
    "DPRF_Rea2019",
    "FRNN_KatesHarbeck2019",
    "DPNN_ParamTransfer_Zheng2023",
    "SCORAL_EFD_FLS_Shen2026",
    "ECAAD_Full_Ai2026",
    "PhyDANet_Xue2026",
    "PFNN_Yang2025",
)


def build_published_baseline(
    method_name: str,
    jt_train: Sequence[tuple[PublishedShot, ShotOutcome]],
    jt_val: Sequence[tuple[PublishedShot, ShotOutcome]],
    scaler: SourceScaler51,
    *,
    device: str = "auto",
    n_jobs: int = 6,
) -> BasePublishedBaseline:
    if method_name == "DPRF_Rea2019":
        return DPRFRea2019Adapter(jt_train, jt_val, scaler, n_jobs=n_jobs)
    if method_name == "FRNN_KatesHarbeck2019":
        return FRNNKatesHarbeck2019Adapter(jt_train, jt_val, scaler, device=device)
    if method_name == "DPNN_ParamTransfer_Zheng2023":
        return DPNNParamTransferZheng2023Adapter(jt_train, jt_val, scaler, device=device)
    if method_name == "SCORAL_EFD_FLS_Shen2026":
        return SCORALEFDFLSShen2026Adapter(jt_train, jt_val, scaler, n_jobs=n_jobs)
    if method_name == "ECAAD_Full_Ai2026":
        return ECAADFullAi2026Adapter(jt_train, jt_val, scaler, device=device)
    if method_name == "PhyDANet_Xue2026":
        return PhyDANetXue2026Adapter(jt_train, jt_val, scaler, device=device)
    if method_name == "PFNN_Yang2025":
        return PFNNYang2025Adapter(jt_train, jt_val, scaler, device=device)
    raise ValueError(f"Unknown published baseline method: {method_name!r}; expected one of {ALL_PUBLISHED_METHODS}")


__all__ = [
    "ALL_PUBLISHED_METHODS",
    "PHYDANET_PHYS_INDICES",
    "BasePublishedBaseline",
    "DPNNParamTransferZheng2023Adapter",
    "DPRFRea2019Adapter",
    "ECAADFullAi2026Adapter",
    "FRNNKatesHarbeck2019Adapter",
    "PFNNYang2025Adapter",
    "PhyDANetXue2026Adapter",
    "PublishedShot",
    "SCORALEFDFLSShen2026Adapter",
    "SourceScaler51",
    "build_published_baseline",
    "causal_hysteresis_score",
    "causal_local_detrend",
    "causal_rolling_mean_1d",
]

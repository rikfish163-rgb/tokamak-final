"""J-TEXT Foundation Models, Shen 2026 FLS & S-CORAL, Zhong 2024 Reweighting, and Neural Hybrid.

Implements:
1. FLSOnsetDetector (Shen 2026 PPCF §3.3): regularized normal-state PCA reconstruction anomaly
   detector estimating shot-dependent precursor onset t_onset on J-TEXT disruptive shots
   (with 25 ms fallback) + multi-horizon labeler curing the 29-shot >30 ms starvation bug.
2. TabularSourceFoundation (Branch A): multi-horizon LightGBM DART/GBDT (or multi-seed
   HistGradientBoostingClassifier fallback) trained strictly on `source_safe_idx` with
   equal-shot sample weighting.
3. TemporalNeuralFoundation (Branch B, PyTorch CUDA on RTX 3070 with clean no-torch fallback):
   - CausalTCNGRU: strictly causal 200 ms multi-scale dilated TCN + unidirectional GRU with
     20% channel-wise feature dropout (HL-3 PFNN), random left-prefix crop augmentation
     (curing v3c context-length shortcut), and auxiliary 20 ms state-forecast head.
   - ECAADAutoencoder (Ai 2026 NF Eq. 1): causal normal-state autoencoder with semi-supervised
     precursor repulsion and hot-start-safe relative log-RCE scoring.
4. SCoralAligner (Shen 2024/2026 class-conditional covariance alignment with small-N shrinkage
   and eigendecomposition stability) + DomainImportanceWeighter (Zhong 2024 density-ratio
   source sample reweighting).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

try:
    import lightgbm as lgb

    HAS_LGBM = True
except Exception:  # pragma: no cover
    lgb = None  # type: ignore[assignment]
    HAS_LGBM = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
    CUDA_AVAILABLE = bool(torch.cuda.is_available())
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False
    CUDA_AVAILABLE = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class SourceModelConfig:
    """Configuration for J-TEXT source foundation models and statistical transfer."""

    # Core ablation flags (aligned with exp-runner A0..A5 contract)
    use_fls: bool = True
    use_scoral: bool = True
    use_neural_hybrid: bool = True

    # FLS & multi-horizon J-TEXT labeling (fixes 29-shot >30 ms starvation)
    fls_pca_components: int = 20
    fls_quantile: float = 0.975
    fls_persist_steps: int = 3  # 15 ms at stride=5
    fls_min_ms: float = 25.0
    fls_max_ms: float = 220.0
    early_deadline_ms: float = 30.0
    late_deadline_ms: float = 30.0
    early_min_horizon_ms: float = 110.0
    early_max_horizon_ms: float = 180.0
    early_max_frac_of_shot: float = 0.55
    max_pos_per_shot: int = 14
    max_neg_per_shot: int = 14

    # Tabular Branch A (LightGBM DART / GBDT / HistGBT)
    tabular_backend: str = "auto"  # "auto" (lgbm_dart if available), "lgbm_dart", "lgbm_gbdt", "histgbt"
    n_estimators: int = 140
    num_leaves: int = 15
    min_child_samples: int = 25
    learning_rate: float = 0.06
    reg_lambda: float = 2.0
    colsample_bytree: float = 0.75
    subsample: float = 0.85
    dart_drop_rate: float = 0.10
    seeds: Tuple[int, ...] = (137, 271)
    head_weights: Tuple[float, float, float] = (0.45, 0.35, 0.20)  # (early, fls, late)
    n_jobs: int = 4

    # Neural Branch B (200 ms Causal TCN-GRU + E-CAAD Autoencoder)
    seq_window_steps: int = 40  # 200 ms @ 5 ms stride
    tcn_hidden: int = 64
    gru_hidden: int = 64
    emb_dim: int = 64
    channel_dropout_p: float = 0.20  # HL-3 PFNN sensor resilience
    min_crop_steps: int = 12  # Context-length invariance augmentation
    forecast_horizon_steps: int = 4  # 20 ms auxiliary state forecast
    forecast_loss_weight: float = 0.20
    tcn_epochs: int = 20
    tcn_batch_size: int = 128
    tcn_lr: float = 1.5e-3
    tcn_weight_decay: float = 1e-3
    ecaad_latent_dim: int = 16
    ecaad_epochs: int = 18
    ecaad_batch_size: int = 256
    ecaad_lr: float = 2e-3
    ecaad_alpha: float = 0.10  # Ai 2026 Eq. 1 precursor attention weight
    ecaad_eps: float = 1e-4
    ecaad_prefix_steps: int = 7  # ~32 ms early prefix for relative log-RCE
    device: str = "auto"  # "auto", "cuda", "cpu"

    # S-CORAL & Zhong 2024 Domain Importance Weighting
    scoral_reg: float = 0.25
    scoral_shrink_k: float = 20.0
    scoral_max_cov_dim: int = 48
    scoral_eig_floor: float = 1e-4
    importance_c: float = 0.20
    importance_clip: Tuple[float, float] = (0.25, 3.0)

    def serialize(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Numerical utilities
# ---------------------------------------------------------------------------


def _logit_clip(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def _sample_even_indices(mask: np.ndarray, limit: int) -> np.ndarray:
    ix = np.flatnonzero(mask)
    if len(ix) <= limit:
        return ix
    return ix[np.linspace(0, len(ix) - 1, limit, dtype=int)]


def _normalize_class_shot_weights(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Normalize sample weights so class 0 and class 1 each sum to 0.5 * N."""
    w_out = np.asarray(w, dtype=np.float64).copy()
    n = len(y)
    for cls in (0, 1):
        m = y == cls
        s = float(w_out[m].sum())
        if s > 0.0:
            w_out[m] *= 0.5 * n / s
    return w_out


def _resolve_torch_device(device_pref: str) -> str:
    if not HAS_TORCH:
        return "cpu"
    if device_pref == "auto":
        return "cuda" if CUDA_AVAILABLE else "cpu"
    if device_pref == "cuda" and not CUDA_AVAILABLE:
        return "cpu"
    return device_pref


# ---------------------------------------------------------------------------
# 1. Shen 2026 Floating Labelling Strategy (FLS) + Multi-Horizon Labeler
# ---------------------------------------------------------------------------


class FLSOnsetDetector:
    """Shen 2026 §3.3 Floating Labelling Strategy via regularized normal-state PCA RCE.

    Fits strictly on non-disruptive J-TEXT flat-top feature snapshots, computes
    reconstruction error RCE(t) on each disruptive shot, and identifies the earliest
    persistent precursor onset within [fls_min_ms, fls_max_ms] before DownTime.
    """

    def __init__(
        self,
        n_components: int = 20,
        quantile: float = 0.975,
        persist_steps: int = 3,
        min_ms: float = 25.0,
        max_ms: float = 220.0,
    ) -> None:
        self.n_components = int(n_components)
        self.quantile = float(quantile)
        self.persist_steps = int(max(1, persist_steps))
        self.min_ms = float(min_ms)
        self.max_ms = float(max_ms)

        self.median_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.tau_fls_: float = math.inf

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        assert self.median_ is not None and self.scale_ is not None
        x = np.asarray(X, dtype=np.float64)
        filled = np.where(np.isfinite(x), x, self.median_[None, :])
        z = (filled - self.median_[None, :]) / self.scale_[None, :]
        return np.clip(z, -8.0, 8.0)

    def fit(self, safe_feature_list: Sequence[np.ndarray]) -> "FLSOnsetDetector":
        """Fit normal-state PCA reconstruction model on non-disruptive J-TEXT shots."""
        subsampled = []
        for X in safe_feature_list:
            if len(X) == 0:
                continue
            pick = np.linspace(0, len(X) - 1, min(24, len(X)), dtype=int)
            subsampled.append(np.asarray(X[pick], dtype=np.float64))
        if not subsampled:
            raise ValueError("FLS requires non-empty safe J-TEXT feature arrays")
        X_all = np.concatenate(subsampled, axis=0)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            med = np.nanmedian(X_all, axis=0)
            q25 = np.nanpercentile(X_all, 25, axis=0)
            q75 = np.nanpercentile(X_all, 75, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        iqr = np.where(np.isfinite(q75 - q25), q75 - q25, 1.0)
        self.median_ = med
        self.scale_ = np.maximum(iqr / 1.349, 1e-3)

        Z = self._standardize(X_all)
        self.mean_ = np.mean(Z, axis=0)
        Zc = Z - self.mean_[None, :]
        # Compact SVD on covariance for speed & determinism
        cov = (Zc.T @ Zc) / max(1, len(Zc) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]
        k = min(self.n_components, max(1, X_all.shape[1] // 2), X_all.shape[1] - 1)
        if X_all.shape[1] <= 2:
            k = 1
        self.components_ = eigvecs[:, :k].copy()  # (D, k)

        safe_rce = self.score_rce(X_all)
        self.tau_fls_ = float(np.quantile(safe_rce, self.quantile))
        return self

    def score_rce(self, X: np.ndarray) -> np.ndarray:
        """Compute per-step normal-state reconstruction error (MSE in robust z-space)."""
        assert self.mean_ is not None and self.components_ is not None
        Z = self._standardize(X)
        Zc = Z - self.mean_[None, :]
        proj = (Zc @ self.components_) @ self.components_.T
        resid = Zc - proj
        return np.mean(resid * resid, axis=1)

    def detect_onset_ms(
        self,
        times: np.ndarray,
        X: np.ndarray,
        down_time: float,
        fallback_ms: float = 25.0,
    ) -> Tuple[float, bool]:
        """Return (onset_lead_ms, used_fallback) for a single disruptive training shot."""
        t = np.asarray(times, dtype=np.float64)
        if len(t) == 0:
            return max(self.min_ms, float(fallback_ms)), True
        lead_ms = (float(down_time) - t) * 1000.0
        valid = lead_ms >= -1e-6
        if not np.any(valid):
            return max(self.min_ms, float(fallback_ms)), True

        rce = self.score_rce(X[valid])
        leads = lead_ms[valid]
        in_search = (leads <= self.max_ms) & (leads >= 0.0)
        idx_search = np.flatnonzero(in_search)
        if len(idx_search) < self.persist_steps:
            return max(self.min_ms, float(fallback_ms)), True

        # Find earliest persistent exceedance (>= persist_steps consecutive steps > tau_fls)
        # inside the candidate pre-disruption window [0, max_ms] where anomaly persists
        # or dominates up to disruption.
        above = rce[idx_search] > self.tau_fls_
        p = self.persist_steps
        consec = 0
        onset_lead = None
        for local_i, flag in enumerate(above):
            consec = consec + 1 if flag else 0
            if consec >= p:
                start_local = local_i - p + 1
                # Guard against isolated early bump followed by long calm period:
                # require at least 35% of remaining points to stay above 0.75 * tau_fls
                rem = rce[idx_search[start_local:]]
                if float(np.mean(rem > 0.75 * self.tau_fls_)) >= 0.35:
                    onset_lead = float(leads[idx_search[start_local]])
                    break

        if onset_lead is None or onset_lead < self.min_ms:
            return float(np.clip(max(self.min_ms, float(fallback_ms)), self.min_ms, self.max_ms)), True
        return float(np.clip(onset_lead, self.min_ms, self.max_ms)), False


def compute_fls_onsets(
    train_shots: Sequence[Dict[str, Any]],
    source_safe_idx: Optional[Sequence[int]] = None,
    cfg: Optional[SourceModelConfig] = None,
) -> Tuple[Dict[int, float], FLSOnsetDetector, Dict[str, Any]]:
    """Compute Shen 2026 FLS precursor onset lead times (ms) for all J-TEXT training disruptions.

    Each item in `train_shots` must contain keys:
      `shot` (int), `times` (1D float64), `X` (2D float32), `down_time` (float|None),
      optional `adv_time_ms` (float|None).
    """
    cfg = cfg or SourceModelConfig()
    cols = None if source_safe_idx is None else np.asarray(source_safe_idx, dtype=int)

    safe_Xs = []
    for rec in train_shots:
        if rec["down_time"] is None and len(rec["X"]) > 0:
            Xm = rec["X"][:, cols] if cols is not None else rec["X"]
            safe_Xs.append(Xm)

    detector = FLSOnsetDetector(
        n_components=cfg.fls_pca_components,
        quantile=cfg.fls_quantile,
        persist_steps=cfg.fls_persist_steps,
        min_ms=cfg.fls_min_ms,
        max_ms=cfg.fls_max_ms,
    ).fit(safe_Xs)

    onsets: Dict[int, float] = {}
    n_fallback = 0
    n_disrupt = 0
    for rec in train_shots:
        down = rec["down_time"]
        if down is None:
            continue
        n_disrupt += 1
        sid = int(rec["shot"])
        adv = rec.get("adv_time_ms")
        fb = max(cfg.fls_min_ms, float(adv)) if (adv is not None and math.isfinite(float(adv))) else cfg.fls_min_ms
        Xm = rec["X"][:, cols] if cols is not None else rec["X"]
        if cfg.use_fls:
            lead_ms, used_fb = detector.detect_onset_ms(rec["times"], Xm, float(down), fallback_ms=fb)
        else:
            lead_ms, used_fb = float(fb), True
        onsets[sid] = float(lead_ms)
        n_fallback += int(used_fb)

    vals = np.array(list(onsets.values()), dtype=np.float64) if onsets else np.array([cfg.fls_min_ms])
    stats = {
        "n_disrupt": n_disrupt,
        "n_fallback": n_fallback,
        "fallback_rate": float(n_fallback / max(1, n_disrupt)),
        "tau_fls": float(detector.tau_fls_),
        "onset_ms_p25": float(np.percentile(vals, 25)),
        "onset_ms_p50": float(np.percentile(vals, 50)),
        "onset_ms_p75": float(np.percentile(vals, 75)),
        "n_gt_30ms": int(np.sum(vals > 30.0)),
    }
    return onsets, detector, stats


def build_jtext_multihorizon_samples(
    train_shots: Sequence[Dict[str, Any]],
    fls_onsets: Dict[int, float],
    source_safe_idx: Optional[Sequence[int]] = None,
    cfg: Optional[SourceModelConfig] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build equal-shot-balanced training matrices for `early`, `fls`, and `late` J-TEXT heads.

    Cures the 29-shot starvation bug by giving every J-TEXT disruption with sufficient duration
    soft proximity-weighted early (>30 ms) positives across (30, H_early] ms while keeping
    >=45% of each shot as clean background.
    Returns dict[head -> (X, y, weights, shot_ids)].
    """
    cfg = cfg or SourceModelConfig()
    cols = None if source_safe_idx is None else np.asarray(source_safe_idx, dtype=int)
    heads = ("early", "fls", "late")
    buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {
        h: [] for h in heads
    }

    for rec in train_shots:
        X_full = rec["X"]
        if len(X_full) == 0:
            continue
        X = np.asarray(X_full[:, cols] if cols is not None else X_full, dtype=np.float32)
        t = np.asarray(rec["times"], dtype=np.float64)
        down = rec["down_time"]
        sid = int(rec["shot"])

        if down is None:
            neg_ix = _sample_even_indices(np.ones(len(t), dtype=bool), cfg.max_neg_per_shot)
            if len(neg_ix) == 0:
                continue
            y_n = np.zeros(len(neg_ix), dtype=np.float64)
            w_n = np.full(len(neg_ix), 1.0 / len(neg_ix), dtype=np.float64)
            s_n = np.full(len(neg_ix), sid, dtype=np.int64)
            for h in heads:
                buckets[h].append((X[neg_ix], y_n, w_n, s_n))
            continue

        lead_ms = (float(down) - t) * 1000.0
        shot_dur_ms = max(0.0, float(t[-1] - t[0]) * 1000.0)
        adv = rec.get("adv_time_ms")
        adv_ms = float(adv) if (adv is not None and math.isfinite(float(adv))) else cfg.fls_min_ms
        fls_ms = float(fls_onsets.get(sid, max(cfg.fls_min_ms, adv_ms)))

        # --- Head 1: `early` (>30 ms, all-188 coverage with soft proximity weighting) ---
        h_early = max(fls_ms, adv_ms, cfg.early_min_horizon_ms)
        h_early = min(h_early, cfg.early_max_horizon_ms, max(35.0, cfg.early_max_frac_of_shot * shot_dur_ms))
        pos_mask_e = (lead_ms > cfg.early_deadline_ms) & (lead_ms <= h_early)
        bg_mask_e = lead_ms > max(h_early + 20.0, 140.0)
        pos_ix_e = _sample_even_indices(pos_mask_e, cfg.max_pos_per_shot)
        neg_ix_e = _sample_even_indices(bg_mask_e, cfg.max_neg_per_shot)
        if len(pos_ix_e) > 0:
            # Proximity-weighted positives: higher weight near 30 ms and inside FLS onset
            l_p = lead_ms[pos_ix_e]
            prox = 0.5 + 0.5 * np.exp(-np.maximum(0.0, l_p - cfg.early_deadline_ms) / 45.0)
            in_fls_bonus = np.where(l_p <= fls_ms, 1.35, 1.0)
            wp = prox * in_fls_bonus
            wp = wp / float(wp.sum())
            pick = np.r_[neg_ix_e, pos_ix_e]
            y_e = np.r_[np.zeros(len(neg_ix_e)), np.ones(len(pos_ix_e))]
            w_e = np.r_[
                np.full(len(neg_ix_e), 1.0 / max(1, len(neg_ix_e))) if len(neg_ix_e) else np.empty(0),
                wp,
            ]
            buckets["early"].append((X[pick], y_e, w_e, np.full(len(pick), sid, dtype=np.int64)))
        elif len(neg_ix_e) > 0:
            buckets["early"].append(
                (
                    X[neg_ix_e],
                    np.zeros(len(neg_ix_e)),
                    np.full(len(neg_ix_e), 1.0 / len(neg_ix_e)),
                    np.full(len(neg_ix_e), sid, dtype=np.int64),
                )
            )

        # --- Head 2: `fls` (Shen 2026 crisp precursor onset window) ---
        pos_mask_f = (lead_ms > 0.0) & (lead_ms <= fls_ms)
        bg_mask_f = lead_ms > (fls_ms + 25.0)
        pos_ix_f = _sample_even_indices(pos_mask_f, cfg.max_pos_per_shot)
        neg_ix_f = _sample_even_indices(bg_mask_f, cfg.max_neg_per_shot)
        pick_f = np.r_[neg_ix_f, pos_ix_f]
        if len(pick_f) > 0:
            y_f = np.r_[np.zeros(len(neg_ix_f)), np.ones(len(pos_ix_f))]
            w_f = np.r_[
                np.full(len(neg_ix_f), 1.0 / max(1, len(neg_ix_f))) if len(neg_ix_f) else np.empty(0),
                np.full(len(pos_ix_f), 1.0 / max(1, len(pos_ix_f))) if len(pos_ix_f) else np.empty(0),
            ]
            buckets["fls"].append((X[pick_f], y_f, w_f, np.full(len(pick_f), sid, dtype=np.int64)))

        # --- Head 3: `late` (0 < lead <= 30 ms terminal precursor) ---
        pos_mask_l = (lead_ms > 0.0) & (lead_ms <= cfg.late_deadline_ms)
        bg_mask_l = lead_ms > max(fls_ms + 20.0, 125.0)
        pos_ix_l = _sample_even_indices(pos_mask_l, cfg.max_pos_per_shot)
        neg_ix_l = _sample_even_indices(bg_mask_l, cfg.max_neg_per_shot)
        pick_l = np.r_[neg_ix_l, pos_ix_l]
        if len(pick_l) > 0:
            y_l = np.r_[np.zeros(len(neg_ix_l)), np.ones(len(pos_ix_l))]
            w_l = np.r_[
                np.full(len(neg_ix_l), 1.0 / max(1, len(neg_ix_l))) if len(neg_ix_l) else np.empty(0),
                np.full(len(pos_ix_l), 1.0 / max(1, len(pos_ix_l))) if len(pos_ix_l) else np.empty(0),
            ]
            buckets["late"].append((X[pick_l], y_l, w_l, np.full(len(pick_l), sid, dtype=np.int64)))

    out: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for h in heads:
        if not buckets[h]:
            raise ValueError(f"No training examples produced for J-TEXT head '{h}'")
        Xs, ys, ws, sids = zip(*buckets[h], strict=True)
        X_cat = np.concatenate(Xs, axis=0)
        y_cat = np.concatenate(ys, axis=0)
        w_cat = _normalize_class_shot_weights(y_cat, np.concatenate(ws, axis=0))
        sid_cat = np.concatenate(sids, axis=0)
        out[h] = (X_cat, y_cat, w_cat, sid_cat)
    return out


# ---------------------------------------------------------------------------
# 2. Branch A: Tabular J-TEXT Source Foundation (LightGBM DART / HistGBT)
# ---------------------------------------------------------------------------


def _fit_single_gbdt(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    backend: str,
    n_estimators: int,
    num_leaves: int,
    min_child_samples: int,
    learning_rate: float,
    reg_lambda: float,
    colsample_bytree: float,
    subsample: float,
    dart_drop_rate: float,
    seed: int,
    n_jobs: int,
) -> Any:
    """Fit one GBDT classifier (LightGBM DART/GBDT or sklearn HistGBT fallback)."""
    resolved = backend
    if resolved == "auto":
        resolved = "lgbm_dart" if HAS_LGBM else "histgbt"

    with threadpool_limits(limits=max(1, int(n_jobs))):
        if resolved in ("lgbm_dart", "lgbm_gbdt") and HAS_LGBM:
            boosting = "dart" if resolved == "lgbm_dart" else "gbdt"
            kwargs: Dict[str, Any] = dict(
                boosting_type=boosting,
                n_estimators=int(n_estimators),
                num_leaves=int(num_leaves),
                min_child_samples=int(min_child_samples),
                learning_rate=float(learning_rate),
                reg_lambda=float(reg_lambda),
                colsample_bytree=float(colsample_bytree),
                subsample=float(subsample),
                subsample_freq=1,
                max_bin=63,
                random_state=int(seed),
                n_jobs=int(n_jobs),
                verbose=-1,
                force_col_wise=True,
            )
            if boosting == "dart":
                kwargs["drop_rate"] = float(dart_drop_rate)
                kwargs["skip_drop"] = 0.5
            model = lgb.LGBMClassifier(**kwargs)
            model.fit(X, y.astype(np.int32), sample_weight=w)
            return model

        model = HistGradientBoostingClassifier(
            max_iter=int(n_estimators),
            max_leaf_nodes=int(num_leaves),
            min_samples_leaf=int(min_child_samples),
            max_bins=63,
            learning_rate=float(learning_rate),
            l2_regularization=float(reg_lambda),
            early_stopping=False,
            random_state=int(seed),
        )
        model.fit(X, y.astype(np.int32), sample_weight=w)
        return model


def _gbdt_raw_logits(model: Any, X: np.ndarray) -> np.ndarray:
    """Return clipped 1D float64 log-odds from LightGBM or sklearn HistGBT."""
    if HAS_LGBM and isinstance(model, lgb.LGBMClassifier):
        raw = model.predict(X, raw_score=True)
        return np.clip(np.asarray(raw, dtype=np.float64), -15.0, 15.0)
    if hasattr(model, "decision_function"):
        raw = model.decision_function(X)
        return np.clip(np.asarray(raw, dtype=np.float64), -15.0, 15.0)
    proba = model.predict_proba(X)[:, 1]
    return np.clip(_logit_clip(proba), -15.0, 15.0)


class TabularSourceFoundation:
    """Multi-horizon J-TEXT tabular foundation model (Shen 2026 LightGBM DART + FLS).

    Trains strictly on `source_safe_idx` (excluding raw Ip/Bt scenario traps) with
    equal-shot weighting and exposes `early`, `fls`, `late`, and `combined` logits.
    """

    def __init__(
        self,
        source_safe_idx: Sequence[int],
        cfg: Optional[SourceModelConfig] = None,
        full_feature_dim: Optional[int] = None,
    ) -> None:
        self.cfg = cfg or SourceModelConfig()
        self.source_safe_idx = np.asarray(source_safe_idx, dtype=int)
        self.full_feature_dim = full_feature_dim
        self.models_: Dict[str, List[Any]] = {}
        self.fls_detector_: Optional[FLSOnsetDetector] = None
        self.fls_stats_: Dict[str, Any] = {}
        self.train_summary_: Dict[str, Any] = {}
        self.source_background_median_: float = 0.0
        self.source_val_normal_peaks_: np.ndarray = np.array([0.0], dtype=np.float64)
        self.source_anchor_data_: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    def _slice_features(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] == len(self.source_safe_idx):
            return arr
        return arr[:, self.source_safe_idx]

    def fit(
        self,
        train_shots: Sequence[Dict[str, Any]],
        val_shots: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> "TabularSourceFoundation":
        """Fit FLS onsets + multi-horizon multi-seed DART/HistGBT heads on J-TEXT train shots."""
        if len(train_shots) > 0 and self.full_feature_dim is None:
            self.full_feature_dim = int(train_shots[0]["X"].shape[1])

        fls_onsets, fls_det, fls_stats = compute_fls_onsets(
            train_shots, source_safe_idx=self.source_safe_idx, cfg=self.cfg
        )
        self.fls_detector_ = fls_det
        self.fls_stats_ = fls_stats

        datasets = build_jtext_multihorizon_samples(
            train_shots, fls_onsets, source_safe_idx=self.source_safe_idx, cfg=self.cfg
        )

        self.models_ = {}
        head_info = {}
        for head, (Xh, yh, wh, sidh) in datasets.items():
            head_models = []
            for seed in self.cfg.seeds:
                m = _fit_single_gbdt(
                    Xh,
                    yh,
                    wh,
                    backend=self.cfg.tabular_backend,
                    n_estimators=self.cfg.n_estimators,
                    num_leaves=self.cfg.num_leaves,
                    min_child_samples=self.cfg.min_child_samples,
                    learning_rate=self.cfg.learning_rate,
                    reg_lambda=self.cfg.reg_lambda,
                    colsample_bytree=self.cfg.colsample_bytree,
                    subsample=self.cfg.subsample,
                    dart_drop_rate=self.cfg.dart_drop_rate,
                    seed=int(seed),
                    n_jobs=self.cfg.n_jobs,
                )
                head_models.append(m)
            self.models_[head] = head_models
            pos_shots = len(set(sidh[yh == 1.0].tolist()))
            head_info[head] = {
                "n_endpoints": int(len(yh)),
                "n_pos_endpoints": int(np.sum(yh == 1.0)),
                "n_pos_shots": int(pos_shots),
            }

        self.train_summary_ = {
            "backend": "lgbm_dart"
            if (self.cfg.tabular_backend == "auto" and HAS_LGBM)
            else self.cfg.tabular_backend,
            "n_features": int(len(self.source_safe_idx)),
            "fls": fls_stats,
            "heads": head_info,
        }

        # Cache compact balanced J-TEXT anchor dataset (early head in source_safe coords)
        # for downstream Shen 2026 S-CORAL + Zhong 2024 source replay in TargetModelManager
        Xe, ye, we, _ = datasets["early"]
        rng_a = np.random.default_rng(int(self.cfg.seeds[0]))
        max_anchor = 2400
        if len(Xe) > max_anchor:
            half = max_anchor // 2
            ix0 = np.flatnonzero(ye == 0)
            ix1 = np.flatnonzero(ye == 1)
            p0 = rng_a.choice(ix0, size=min(len(ix0), half), replace=False) if len(ix0) else np.empty(0, int)
            p1 = rng_a.choice(ix1, size=min(len(ix1), half), replace=False) if len(ix1) else np.empty(0, int)
            pick_a = np.r_[p0, p1]
            self.source_anchor_data_ = (
                Xe[pick_a].astype(np.float32).copy(),
                ye[pick_a].astype(np.float32).copy(),
                we[pick_a].astype(np.float32).copy(),
            )
        else:
            self.source_anchor_data_ = (
                Xe.astype(np.float32).copy(),
                ye.astype(np.float32).copy(),
                we.astype(np.float32).copy(),
            )

        if val_shots is not None:
            self.calibrate_source_val(val_shots)
        return self

    def get_source_anchors(self) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Return compact balanced J-TEXT (X_safe, y, w) anchors for S-CORAL target replay."""
        return self.source_anchor_data_

    def predict_logits(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """Predict per-step logits for `early`, `fls`, `late`, and weighted `combined`."""
        if not self.models_:
            raise RuntimeError("TabularSourceFoundation must be fit before calling predict_logits")
        Xs = self._slice_features(X)
        if len(Xs) == 0:
            empty = np.empty(0, dtype=np.float64)
            return {"early": empty, "fls": empty, "late": empty, "combined": empty}

        out: Dict[str, np.ndarray] = {}
        with threadpool_limits(limits=max(1, int(self.cfg.n_jobs))):
            for head, models in self.models_.items():
                preds = [_gbdt_raw_logits(m, Xs) for m in models]
                out[head] = np.mean(preds, axis=0)

        w_e, w_f, w_l = self.cfg.head_weights
        w_sum = w_e + w_f + w_l
        out["combined"] = (w_e * out["early"] + w_f * out["fls"] + w_l * out["late"]) / max(w_sum, 1e-8)
        return out

    def calibrate_source_val(self, val_shots: Sequence[Dict[str, Any]]) -> Tuple[float, np.ndarray]:
        """Compute J-TEXT validation normal-shot sustained 2-pt peaks and background median."""
        peaks = []
        bg_vals = []
        for rec in val_shots:
            if rec["down_time"] is not None or len(rec["X"]) == 0:
                continue
            z = self.predict_logits(rec["X"])["combined"]
            if len(z) > 1:
                sust = np.minimum(z[:-1], z[1:])
                peaks.append(float(np.max(sust)))
            else:
                peaks.append(float(z[0]))
            bg_vals.append(float(np.median(z[: min(7, len(z))])))
        if peaks:
            self.source_val_normal_peaks_ = np.asarray(peaks, dtype=np.float64)
            self.source_background_median_ = float(np.median(bg_vals))
        return self.source_background_median_, self.source_val_normal_peaks_

    def save(self, path: str | Path) -> None:
        joblib.dump(self, Path(path), compress=3)

    @classmethod
    def load(cls, path: str | Path) -> "TabularSourceFoundation":
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, loaded {type(obj).__name__}")
        return obj


# ---------------------------------------------------------------------------
# 3. Shen 2026 S-CORAL + Zhong 2024 Domain Importance Reweighting
# ---------------------------------------------------------------------------


def _sym_matrix_power(mat: np.ndarray, power: float, eig_floor: float = 1e-4) -> np.ndarray:
    """Stable symmetric real matrix power M^power via eigendecomposition."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, eig_floor)
    powered = np.power(eigvals, power)
    return (eigvecs * powered[None, :]) @ eigvecs.T


class SCoralAligner:
    """Shen 2024/2026 Supervised CORAL (class-conditional covariance alignment).

    Features:
    - Automatic small-N shrinkage toward diagonal covariance when target shot count is low
      (`N_eff < shrink_k`), preventing singular/noisy cold-start transforms!
    - Subspace/top-variance capping (`max_cov_dim=48`) + diagonal z-score alignment on the
      remaining features so covariance estimation stays well-conditioned & <10 ms even on
      301-dim multiscale feature matrices.
    - Explicit direction contract: `source_to_target` (aligns J-TEXT source samples onto EAST
      target geometry before joint refitting) or `target_to_source`.
    - Preserves original NaN masks so downstream GBDT missing-value splits remain intact.
    """

    def __init__(
        self,
        reg: float = 0.25,
        shrink_k: float = 20.0,
        max_cov_dim: int = 48,
        eig_floor: float = 1e-4,
    ) -> None:
        self.reg = float(reg)
        self.shrink_k = float(shrink_k)
        self.max_cov_dim = int(max_cov_dim)
        self.eig_floor = float(eig_floor)

        self.active_cols_: Optional[np.ndarray] = None
        self.diag_cols_: Optional[np.ndarray] = None
        self.src_stats_: Dict[int, Dict[str, np.ndarray]] = {}
        self.tgt_stats_: Dict[int, Dict[str, Any]] = {}
        self.transforms_: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.diag_transforms_: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self.fitted_: bool = False

    @staticmethod
    def _class_moments(
        X: np.ndarray,
        reg: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return robust NaN-safe (mean, std, regularized_cov) for 2D array X."""
        arr = np.asarray(X, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            med = np.nanmedian(arr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        filled = np.where(np.isfinite(arr), arr, med[None, :])
        filled = np.clip(filled, -20.0, 20.0)
        mu = np.mean(filled, axis=0)
        centered = filled - mu[None, :]
        std = np.maximum(np.std(centered, axis=0), 1e-3)
        z = centered / std[None, :]
        if len(z) >= 2:
            cov = (z.T @ z) / max(1, len(z) - 1)
        else:
            cov = np.eye(z.shape[1], dtype=np.float64)
        cov = 0.5 * (cov + cov.T) + reg * np.eye(z.shape[1], dtype=np.float64)
        return mu, std, cov

    def fit(
        self,
        X_src: np.ndarray,
        y_src: np.ndarray,
        X_tgt: np.ndarray,
        y_tgt: np.ndarray,
        *,
        tgt_shots_per_class: Optional[Dict[int, int]] = None,
        cov_cols: Optional[Sequence[int]] = None,
        direction: str = "source_to_target",
    ) -> "SCoralAligner":
        """Fit class-conditional S-CORAL matrices with small-N diagonal shrinkage."""
        if direction not in ("source_to_target", "target_to_source"):
            raise ValueError(f"Unsupported S-CORAL direction: {direction}")
        D = X_src.shape[1]
        if cov_cols is not None:
            active = np.asarray(cov_cols, dtype=int)
        elif D <= self.max_cov_dim:
            active = np.arange(D, dtype=int)
        else:
            # Select top-variance non-degenerate columns on source for full covariance;
            # remaining columns receive safe diagonal z-score alignment.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="All-NaN slice encountered")
                src_std = np.nanstd(np.clip(X_src.astype(np.float64), -20.0, 20.0), axis=0)
            src_std = np.where(np.isfinite(src_std), src_std, 0.0)
            active = np.sort(np.argsort(src_std)[::-1][: self.max_cov_dim])

        mask_active = np.zeros(D, dtype=bool)
        mask_active[active] = True
        diag_cols = np.flatnonzero(~mask_active)
        self.active_cols_ = active
        self.diag_cols_ = diag_cols

        self.transforms_ = {}
        self.diag_transforms_ = {}
        for cls in (0, 1):
            ms = y_src == cls
            mt = y_tgt == cls
            if not np.any(ms):
                continue
            Xs_c = X_src[ms]
            # Fallback to marginal target if target class is absent
            Xt_c = X_tgt[mt] if np.any(mt) else X_tgt
            n_shots_c = (
                int(tgt_shots_per_class.get(cls, 0))
                if tgt_shots_per_class is not None
                else max(1, int(np.sum(mt)) // 10)
            )

            # 1. Full covariance S-CORAL on active_cols with small-N shrinkage
            mu_s, std_s, cov_s = self._class_moments(Xs_c[:, active], self.reg)
            mu_t, std_t, cov_t_raw = self._class_moments(Xt_c[:, active], self.reg)

            # Shrink off-diagonals of target correlation toward identity when target shots are scarce
            gamma = float(n_shots_c) / float(n_shots_c + max(1.0, self.shrink_k))
            diag_t = np.diag(np.diag(cov_t_raw))
            cov_t = (1.0 - gamma) * diag_t + gamma * cov_t_raw
            # Also shrink target moments toward source when target class has very few shots
            mu_t_shrunk = (1.0 - gamma) * mu_s + gamma * mu_t
            std_t_shrunk = np.exp((1.0 - gamma) * np.log(std_s) + gamma * np.log(std_t))

            if direction == "source_to_target":
                A = _sym_matrix_power(cov_s, -0.5, self.eig_floor) @ _sym_matrix_power(
                    cov_t, 0.5, self.eig_floor
                )
                self.transforms_[cls] = (mu_s, std_s, A, mu_t_shrunk, std_t_shrunk)  # type: ignore[assignment]
            else:
                A = _sym_matrix_power(cov_t, -0.5, self.eig_floor) @ _sym_matrix_power(
                    cov_s, 0.5, self.eig_floor
                )
                self.transforms_[cls] = (mu_t_shrunk, std_t_shrunk, A, mu_s, std_s)  # type: ignore[assignment]

            # 2. Diagonal shrunk alignment on remaining columns
            if len(diag_cols) > 0:
                d_mu_s, d_std_s, _ = self._class_moments(Xs_c[:, diag_cols], self.reg)
                d_mu_t, d_std_t, _ = self._class_moments(Xt_c[:, diag_cols], self.reg)
                d_mu_t_s = (1.0 - gamma) * d_mu_s + gamma * d_mu_t
                d_std_t_s = np.exp((1.0 - gamma) * np.log(d_std_s) + gamma * np.log(d_std_t))
                if direction == "source_to_target":
                    self.diag_transforms_[cls] = (d_mu_s, d_std_s, d_mu_t_s, d_std_t_s)
                else:
                    self.diag_transforms_[cls] = (d_mu_t_s, d_std_t_s, d_mu_s, d_std_s)

        self.fitted_ = True
        return self

    def transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Transform feature matrix using fitted class-conditional S-CORAL (or class 0 if y is None)."""
        if not self.fitted_ or self.active_cols_ is None or self.diag_cols_ is None:
            return np.asarray(X, dtype=np.float32).copy()
        X_in = np.asarray(X, dtype=np.float64)
        out = X_in.copy()
        nan_mask = ~np.isfinite(X_in)
        active = self.active_cols_
        diag_cols = self.diag_cols_

        classes = (0,) if y is None else (0, 1)
        for cls in classes:
            if cls not in self.transforms_:
                continue
            rows = np.ones(len(X_in), dtype=bool) if y is None else (np.asarray(y) == cls)
            if not np.any(rows):
                continue
            mu_in, std_in, A, mu_out, std_out = self.transforms_[cls]  # type: ignore[misc]
            sub = X_in[rows][:, active]
            sub_filled = np.where(np.isfinite(sub), sub, mu_in[None, :])
            z = np.clip((sub_filled - mu_in[None, :]) / std_in[None, :], -15.0, 15.0)
            z_aligned = np.clip(z @ A, -15.0, 15.0)
            out_sub = z_aligned * std_out[None, :] + mu_out[None, :]
            out[np.ix_(np.flatnonzero(rows), active)] = out_sub

            if len(diag_cols) > 0 and cls in self.diag_transforms_:
                d_mu_in, d_std_in, d_mu_out, d_std_out = self.diag_transforms_[cls]
                dsub = X_in[rows][:, diag_cols]
                dsub_f = np.where(np.isfinite(dsub), dsub, d_mu_in[None, :])
                dz = np.clip((dsub_f - d_mu_in[None, :]) / d_std_in[None, :], -15.0, 15.0)
                out[np.ix_(np.flatnonzero(rows), diag_cols)] = dz * d_std_out[None, :] + d_mu_out[None, :]

        # Preserve original missingness masks for native GBDT NaN handling
        out[nan_mask] = np.nan
        return out.astype(np.float32)


class DomainImportanceWeighter:
    """Zhong 2024 density-ratio instance reweighting (J-TEXT normal vs EAST normal).

    Upweights EAST-like J-TEXT discharges and downweights mismatched J-TEXT regimes
    via a regularized L2 domain discriminator with strictly clipped importance weights.
    """

    def __init__(
        self,
        C: float = 0.20,
        clip_range: Tuple[float, float] = (0.25, 3.0),
        max_samples_per_domain: int = 4000,
        seed: int = 137,
    ) -> None:
        self.C = float(C)
        self.clip_range = (float(clip_range[0]), float(clip_range[1]))
        self.max_samples_per_domain = int(max_samples_per_domain)
        self.seed = int(seed)
        self.median_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.clf_: Optional[LogisticRegression] = None
        self.prior_ratio_: float = 1.0
        self.fitted_: bool = False

    def _prep(self, X: np.ndarray) -> np.ndarray:
        assert self.median_ is not None and self.scale_ is not None
        arr = np.asarray(X, dtype=np.float64)
        filled = np.where(np.isfinite(arr), arr, self.median_[None, :])
        return np.clip((filled - self.median_[None, :]) / self.scale_[None, :], -8.0, 8.0)

    def fit(self, X_src_normal: np.ndarray, X_tgt_normal: np.ndarray) -> "DomainImportanceWeighter":
        if len(X_src_normal) < 20 or len(X_tgt_normal) < 20:
            self.fitted_ = False
            return self
        rng = np.random.default_rng(self.seed)
        ix_s = rng.choice(
            len(X_src_normal), size=min(len(X_src_normal), self.max_samples_per_domain), replace=False
        )
        ix_t = rng.choice(
            len(X_tgt_normal), size=min(len(X_tgt_normal), self.max_samples_per_domain), replace=False
        )
        Xs = np.asarray(X_src_normal[ix_s], dtype=np.float64)
        Xt = np.asarray(X_tgt_normal[ix_t], dtype=np.float64)
        X_both = np.concatenate([Xs, Xt], axis=0)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            med = np.nanmedian(X_both, axis=0)
            q25 = np.nanpercentile(X_both, 25, axis=0)
            q75 = np.nanpercentile(X_both, 75, axis=0)
        self.median_ = np.where(np.isfinite(med), med, 0.0)
        self.scale_ = np.maximum(np.where(np.isfinite(q75 - q25), (q75 - q25) / 1.349, 1.0), 1e-3)

        Z = self._prep(X_both)
        y_dom = np.r_[np.zeros(len(Xs), dtype=np.int32), np.ones(len(Xt), dtype=np.int32)]
        self.prior_ratio_ = float(len(Xs)) / float(len(Xt))
        self.clf_ = LogisticRegression(C=self.C, max_iter=500, random_state=self.seed)
        self.clf_.fit(Z, y_dom)
        self.fitted_ = True
        return self

    def compute_weights(self, X_src: np.ndarray) -> np.ndarray:
        """Return clipped, mean-1.0 density-ratio importance weights for source samples."""
        if not self.fitted_ or self.clf_ is None:
            return np.ones(len(X_src), dtype=np.float64)
        Z = self._prep(X_src)
        p_t = np.clip(self.clf_.predict_proba(Z)[:, 1], 1e-3, 1.0 - 1e-3)
        ratio = (p_t / (1.0 - p_t)) * self.prior_ratio_
        w = np.clip(ratio, self.clip_range[0], self.clip_range[1])
        mean_w = float(np.mean(w))
        return w / max(mean_w, 1e-8)


# ---------------------------------------------------------------------------
# 4. Branch B: PyTorch 200 ms Causal TCN-GRU + Ai 2026 E-CAAD Autoencoder
# ---------------------------------------------------------------------------


if HAS_TORCH:

    class _CausalConvBlock(nn.Module):
        """Strictly left-padded causal 1D dilated convolution block with step-local LayerNorm."""

        def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float = 0.15) -> None:
            super().__init__()
            self.pad = (kernel_size - 1) * dilation
            self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
            self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
            self.norm1 = nn.LayerNorm(channels)
            self.norm2 = nn.LayerNorm(channels)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            # x: (B, T, C)
            h = F.pad(x.transpose(1, 2), (self.pad, 0))
            h = self.conv1(h).transpose(1, 2)
            h = self.drop(F.gelu(self.norm1(h)))
            h = F.pad(h.transpose(1, 2), (self.pad, 0))
            h = self.conv2(h).transpose(1, 2)
            h = self.drop(F.gelu(self.norm2(h)))
            return x + h

    class CausalTCNGRU(nn.Module):
        """200 ms Multi-Scale Causal TCN + Unidirectional GRU + Auxiliary 20 ms Forecast Head.

        Strictly causal: step t depends ONLY on steps <= t (left-only conv padding, step-local
        LayerNorm, unidirectional GRU). Supports channel-wise feature dropout during training
        for dead-sensor resilience (HL-3 PFNN) and variable-length inputs for context invariance.
        """

        def __init__(
            self,
            in_channels: int,
            hidden_dim: int = 64,
            gru_dim: int = 64,
            emb_dim: int = 64,
            channel_dropout_p: float = 0.20,
            forecast_dim: Optional[int] = None,
        ) -> None:
            super().__init__()
            self.in_channels = int(in_channels)
            self.channel_dropout_p = float(channel_dropout_p)
            self.forecast_dim = int(forecast_dim if forecast_dim is not None else in_channels)

            self.in_proj = nn.Sequential(
                nn.Linear(in_channels, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            # Dilations (1, 2, 4, 8) with k=3 cover ~61 steps > 40-step (200 ms) causal horizon
            self.tcn = nn.ModuleList(
                [_CausalConvBlock(hidden_dim, kernel_size=3, dilation=d, dropout=0.15) for d in (1, 2, 4, 8)]
            )
            self.gru = nn.GRU(hidden_dim, gru_dim, num_layers=1, batch_first=True, bidirectional=False)
            self.emb_proj = nn.Sequential(
                nn.Linear(gru_dim + hidden_dim, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.GELU(),
            )
            self.head_early = nn.Linear(emb_dim, 1)
            self.head_late = nn.Linear(emb_dim, 1)
            self.head_forecast = nn.Linear(emb_dim, self.forecast_dim)

        def _apply_channel_dropout(self, x: "torch.Tensor") -> "torch.Tensor":
            if not self.training or self.channel_dropout_p <= 0.0:
                return x
            # Drop entire channels across time per batch item (HL-3 PFNN sensor blackout invariance)
            keep_prob = 1.0 - self.channel_dropout_p
            mask = (torch.rand((x.size(0), 1, x.size(2)), device=x.device) < keep_prob).to(x.dtype)
            return x * mask

        def forward(
            self, x: "torch.Tensor"
        ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            """Forward pass over (B, T, C) causal sequence.

            Returns (early_logit (B, T), late_logit (B, T), forecast (B, T, F), emb (B, T, emb_dim)).
            """
            h0 = self._apply_channel_dropout(x)
            h = self.in_proj(h0)
            for block in self.tcn:
                h = block(h)
            g, _ = self.gru(h)
            emb = self.emb_proj(torch.cat([h, g], dim=-1))
            early = self.head_early(emb).squeeze(-1)
            late = self.head_late(emb).squeeze(-1)
            forecast = self.head_forecast(emb)
            return early, late, forecast, emb

    class ECAADAutoencoder(nn.Module):
        """Ai 2026 NF Eq. 1 Enhanced Causal Convolutional Autoencoder Anomaly Detector.

        Reconstructs the current step's clean channel vector from a short strictly causal
        trailing window (k=4, left-padded). Loss minimizes RCE on normal samples (y=1) and
        maximizes RCE (minimizes alpha*beta/max(RCE, eps)) on disruption precursors (y=0).
        """

        def __init__(self, in_channels: int, latent_dim: int = 16, kernel_size: int = 4) -> None:
            super().__init__()
            self.in_channels = int(in_channels)
            self.pad = int(kernel_size - 1)
            self.enc_conv = nn.Conv1d(in_channels, 48, kernel_size=kernel_size)
            self.enc_mlp = nn.Sequential(
                nn.LayerNorm(48),
                nn.GELU(),
                nn.Linear(48, 32),
                nn.GELU(),
                nn.Linear(32, latent_dim),
                nn.GELU(),
            )
            self.dec_mlp = nn.Sequential(
                nn.Linear(latent_dim, 32),
                nn.GELU(),
                nn.Linear(32, 48),
                nn.GELU(),
                nn.Linear(48, in_channels),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            """x: (B, T, C) -> reconstructed (B, T, C) causally."""
            h = F.pad(x.transpose(1, 2), (self.pad, 0))
            h = self.enc_conv(h).transpose(1, 2)
            z = self.enc_mlp(h)
            return self.dec_mlp(z)

        def step_rce(self, x: "torch.Tensor", recon: Optional["torch.Tensor"] = None) -> "torch.Tensor":
            """Per-step reconstruction MSE (B, T)."""
            if recon is None:
                recon = self.forward(x)
            diff = x - recon
            return torch.mean(diff * diff, dim=-1)


def ecaad_loss(
    rce: "torch.Tensor",
    y_normal: "torch.Tensor",
    alpha: float = 0.10,
    eps: float = 1e-4,
    sample_weight: Optional["torch.Tensor"] = None,
) -> "torch.Tensor":
    """Exact Ai 2026 Eq. (1) semi-supervised anomaly loss.

    y_normal: 1.0 for normal samples, 0.0 for disruption precursor samples.
    beta = n_N / n_D if n_D >= 1 else 0.0 (using effective weights if weighted).
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for ecaad_loss")
    y = y_normal.to(rce.dtype)
    w = torch.ones_like(rce) if sample_weight is None else sample_weight.to(rce.dtype)
    n_norm = torch.sum(w * y)
    n_dis = torch.sum(w * (1.0 - y))
    beta = (n_norm / torch.clamp(n_dis, min=1e-6)) if float(n_dis.item()) >= 1e-6 else torch.tensor(0.0, device=rce.device, dtype=rce.dtype)
    # Clamp reciprocal term softly to prevent gradient explosion when RCE is tiny
    inv_rce = 1.0 / torch.clamp(rce, min=eps)
    per_sample = y * rce + (alpha * beta) * (1.0 - y) * inv_rce
    return torch.sum(w * per_sample) / torch.clamp(torch.sum(w), min=1e-6)


class TemporalNeuralFoundation:
    """Wrapper managing CausalTCNGRU + ECAADAutoencoder training, inference, and online updates.

    Gracefully disables when PyTorch is unavailable or `cfg.use_neural_hybrid=False`.
    """

    def __init__(
        self,
        seq_source_safe_idx: Optional[Sequence[int]] = None,
        cfg: Optional[SourceModelConfig] = None,
    ) -> None:
        self.cfg = cfg or SourceModelConfig()
        self.seq_source_safe_idx = (
            None if seq_source_safe_idx is None else np.asarray(seq_source_safe_idx, dtype=int)
        )
        self.device_str = _resolve_torch_device(self.cfg.device)
        self.enabled: bool = bool(HAS_TORCH and self.cfg.use_neural_hybrid)

        self.in_channels_: int = 0
        self.tcn_gru_: Optional[Any] = None
        self.ecaad_: Optional[Any] = None
        self.ecaad_ref_rce_: float = 0.25
        self.ecaad_src_state_: Optional[Dict[str, Any]] = None
        self.fitted_: bool = False
        self.train_summary_: Dict[str, Any] = {}

    def _slice_seq(self, seq: np.ndarray) -> np.ndarray:
        arr = np.asarray(seq, dtype=np.float32)
        if arr.ndim == 2 and self.seq_source_safe_idx is not None:
            if arr.shape[1] != len(self.seq_source_safe_idx):
                arr = arr[:, self.seq_source_safe_idx]
        arr = np.where(np.isfinite(arr), arr, 0.0)
        return np.clip(arr, -10.0, 10.0)

    def _extract_training_windows(
        self,
        train_shots: Sequence[Dict[str, Any]],
        fls_onsets: Dict[int, float],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build balanced causal windows (N, T, C) with early/late labels, weights, and 20ms forecast targets."""
        W = self.cfg.seq_window_steps
        H_f = self.cfg.forecast_horizon_steps
        windows, y_early, y_late, weights, f_targets, f_valid = [], [], [], [], [], []

        for rec in train_shots:
            seq_raw = rec.get("seq")
            if seq_raw is None or len(seq_raw) < 4:
                continue
            seq = self._slice_seq(seq_raw)
            t = np.asarray(rec["times"], dtype=np.float64)
            down = rec["down_time"]
            sid = int(rec["shot"])
            G, C = seq.shape

            def _gather_window(idx: int) -> np.ndarray:
                start = idx - W + 1
                if start >= 0:
                    return seq[start : idx + 1]
                # Pad left with earliest available step (NEVER zero-pad artifact)
                pad_len = -start
                pad = np.repeat(seq[:1], pad_len, axis=0)
                return np.concatenate([pad, seq[: idx + 1]], axis=0)

            def _add_points(idxs: np.ndarray, ye: float, yl: float, base_w: float) -> None:
                if len(idxs) == 0:
                    return
                per_w = base_w / len(idxs)
                for i in idxs:
                    i_int = int(i)
                    windows.append(_gather_window(i_int))
                    y_early.append(ye)
                    y_late.append(yl)
                    weights.append(per_w)
                    if i_int + H_f < G:
                        f_targets.append(seq[i_int + H_f])
                        f_valid.append(1.0)
                    else:
                        f_targets.append(seq[i_int])
                        f_valid.append(0.0)

            if down is None:
                neg_ix = _sample_even_indices(np.ones(G, dtype=bool), 8)
                _add_points(neg_ix, 0.0, 0.0, 1.0)
            else:
                lead_ms = (float(down) - t) * 1000.0
                shot_dur_ms = max(0.0, float(t[-1] - t[0]) * 1000.0)
                adv = rec.get("adv_time_ms")
                adv_ms = float(adv) if (adv is not None and math.isfinite(float(adv))) else self.cfg.fls_min_ms
                fls_ms = float(fls_onsets.get(sid, max(self.cfg.fls_min_ms, adv_ms)))
                h_early = min(
                    self.cfg.early_max_horizon_ms,
                    max(fls_ms, adv_ms, self.cfg.early_min_horizon_ms),
                    max(35.0, self.cfg.early_max_frac_of_shot * shot_dur_ms),
                )
                pos_e = _sample_even_indices((lead_ms > 30.0) & (lead_ms <= h_early), 8)
                pos_l = _sample_even_indices((lead_ms > 0.0) & (lead_ms <= 30.0), 4)
                bg = _sample_even_indices(lead_ms > max(h_early + 20.0, 140.0), 6)
                _add_points(bg, 0.0, 0.0, 1.0)
                _add_points(pos_e, 1.0, 0.0, 1.0)
                _add_points(pos_l, 1.0, 1.0, 0.5)

        if not windows:
            raise ValueError("No valid sequence windows found for TemporalNeuralFoundation")
        W_arr = np.stack(windows, axis=0).astype(np.float32)
        ye_arr = np.asarray(y_early, dtype=np.float32)
        yl_arr = np.asarray(y_late, dtype=np.float32)
        w_arr = _normalize_class_shot_weights(ye_arr, np.asarray(weights, dtype=np.float64)).astype(np.float32)
        ft_arr = np.stack(f_targets, axis=0).astype(np.float32)
        fv_arr = np.asarray(f_valid, dtype=np.float32)
        return W_arr, ye_arr, yl_arr, w_arr, ft_arr, fv_arr

    def fit(
        self,
        train_shots: Sequence[Dict[str, Any]],
        fls_onsets: Optional[Dict[int, float]] = None,
    ) -> "TemporalNeuralFoundation":
        """Train CausalTCNGRU + ECAADAutoencoder on J-TEXT sequences (CUDA if available)."""
        if not self.enabled:
            self.fitted_ = False
            return self

        fls_map = fls_onsets or {}
        W_arr, ye_arr, yl_arr, w_arr, ft_arr, fv_arr = self._extract_training_windows(train_shots, fls_map)
        N, T_win, C = W_arr.shape
        self.in_channels_ = C
        dev = torch.device(self.device_str)
        torch.manual_seed(int(self.cfg.seeds[0]))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(self.cfg.seeds[0]))

        # --- 1. Train CausalTCNGRU with random left-prefix cropping (context-length invariance) ---
        tcn = CausalTCNGRU(
            in_channels=C,
            hidden_dim=self.cfg.tcn_hidden,
            gru_dim=self.cfg.gru_hidden,
            emb_dim=self.cfg.emb_dim,
            channel_dropout_p=self.cfg.channel_dropout_p,
            forecast_dim=C,
        ).to(dev)
        opt = torch.optim.AdamW(tcn.parameters(), lr=self.cfg.tcn_lr, weight_decay=self.cfg.tcn_weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.cfg.tcn_epochs))
        rng = np.random.default_rng(int(self.cfg.seeds[0]))

        tcn.train()
        last_tcn_loss = 0.0
        bs = self.cfg.tcn_batch_size
        min_crop = min(T_win, max(4, self.cfg.min_crop_steps))
        for _epoch in range(self.cfg.tcn_epochs):
            perm = rng.permutation(N)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, N, bs):
                idx = perm[start : start + bs]
                # Context-length invariance: randomly crop left prefix per batch!
                crop_len = int(rng.integers(min_crop, T_win + 1)) if min_crop < T_win else T_win
                xb = torch.from_numpy(W_arr[idx, T_win - crop_len :, :]).to(dev)
                yeb = torch.from_numpy(ye_arr[idx]).to(dev)
                ylb = torch.from_numpy(yl_arr[idx]).to(dev)
                wb = torch.from_numpy(w_arr[idx]).to(dev)
                ftb = torch.from_numpy(ft_arr[idx]).to(dev)
                fvb = torch.from_numpy(fv_arr[idx]).to(dev)

                early_seq, late_seq, f_seq, _ = tcn(xb)
                # Supervise final step of the causal window
                early_last = early_seq[:, -1]
                late_last = late_seq[:, -1]
                f_last = f_seq[:, -1, :]

                loss_e = F.binary_cross_entropy_with_logits(early_last, yeb, reduction="none")
                loss_l = F.binary_cross_entropy_with_logits(late_last, ylb, reduction="none")
                loss_cls = torch.sum(wb * (0.75 * loss_e + 0.25 * loss_l)) / torch.clamp(torch.sum(wb), min=1e-6)

                f_err = F.smooth_l1_loss(f_last, ftb, reduction="none").mean(dim=-1)
                loss_f = torch.sum(fvb * f_err) / torch.clamp(torch.sum(fvb), min=1e-6)
                loss = loss_cls + self.cfg.forecast_loss_weight * loss_f

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(tcn.parameters(), 2.0)
                opt.step()
                epoch_loss += float(loss.item())
                n_batches += 1
            sched.step()
            last_tcn_loss = epoch_loss / max(1, n_batches)

        tcn.eval()
        self.tcn_gru_ = tcn

        # --- 2. Train ECAADAutoencoder (Ai 2026 Eq. 1) on short 8-step causal windows ---
        ecaad = ECAADAutoencoder(
            in_channels=C, latent_dim=self.cfg.ecaad_latent_dim, kernel_size=4
        ).to(dev)
        opt_ae = torch.optim.AdamW(ecaad.parameters(), lr=self.cfg.ecaad_lr, weight_decay=1e-4)
        ae_win = min(8, T_win)
        W_ae = W_arr[:, T_win - ae_win :, :]
        y_normal = (1.0 - ye_arr).astype(np.float32)  # 1=normal, 0=precursor (Ai 2026 convention!)

        ecaad.train()
        last_ae_loss = 0.0
        bs_ae = self.cfg.ecaad_batch_size
        for _epoch in range(self.cfg.ecaad_epochs):
            perm = rng.permutation(N)
            ep_loss = 0.0
            n_b = 0
            for start in range(0, N, bs_ae):
                idx = perm[start : start + bs_ae]
                xb = torch.from_numpy(W_ae[idx]).to(dev)
                ynb = torch.from_numpy(y_normal[idx]).to(dev)
                rce_last = ecaad.step_rce(xb)[:, -1]
                loss = ecaad_loss(rce_last, ynb, alpha=self.cfg.ecaad_alpha, eps=self.cfg.ecaad_eps)
                opt_ae.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ecaad.parameters(), 2.0)
                opt_ae.step()
                ep_loss += float(loss.item())
                n_b += 1
            last_ae_loss = ep_loss / max(1, n_b)

        ecaad.eval()
        self.ecaad_ = ecaad
        self.ecaad_src_state_ = {k: v.detach().cpu().clone() for k, v in ecaad.state_dict().items()}

        # Calibrate global normal reference RCE from J-TEXT normal windows
        normal_idx = np.flatnonzero(y_normal > 0.5)
        with torch.no_grad():
            sample_ix = normal_idx[: min(2048, len(normal_idx))]
            xb = torch.from_numpy(W_ae[sample_ix]).to(dev)
            rce_n = ecaad.step_rce(xb)[:, -1].cpu().numpy()
        self.ecaad_ref_rce_ = float(max(self.cfg.ecaad_eps, np.median(rce_n)))
        self.fitted_ = True
        self.train_summary_ = {
            "device": self.device_str,
            "n_windows": int(N),
            "in_channels": int(C),
            "last_tcn_loss": float(last_tcn_loss),
            "last_ecaad_loss": float(last_ae_loss),
            "ecaad_ref_rce": float(self.ecaad_ref_rce_),
        }
        return self

    def score_sequence(self, seq: np.ndarray) -> Dict[str, np.ndarray]:
        """Run ONE strictly causal pass over a full shot sequence (G, C).

        Returns dict with float64 1D arrays: `tcn_early`, `tcn_late`, `tcn_combined`,
        `ecaad_rce`, `ecaad_rel_log_rce`, and float32 2D `embeddings` (G, emb_dim).
        """
        G = len(seq)
        if not self.enabled or not self.fitted_ or self.tcn_gru_ is None or self.ecaad_ is None or G == 0:
            zeros = np.zeros(G, dtype=np.float64)
            return {
                "tcn_early": zeros,
                "tcn_late": zeros,
                "tcn_combined": zeros,
                "ecaad_rce": zeros,
                "ecaad_rel_log_rce": zeros,
                "embeddings": np.zeros((G, self.cfg.emb_dim), dtype=np.float32),
            }

        arr = self._slice_seq(seq)
        dev = torch.device(self.device_str)
        self.tcn_gru_.eval()
        self.ecaad_.eval()
        with torch.no_grad():
            xb = torch.from_numpy(arr[None, :, :]).to(dev)
            early, late, _fc, emb = self.tcn_gru_(xb)
            rce = self.ecaad_.step_rce(xb)
            early_np = np.clip(early[0].cpu().numpy().astype(np.float64), -15.0, 15.0)
            late_np = np.clip(late[0].cpu().numpy().astype(np.float64), -15.0, 15.0)
            emb_np = emb[0].cpu().numpy().astype(np.float32)
            rce_np = np.maximum(rce[0].cpu().numpy().astype(np.float64), 0.0)

        # Strictly causal prefix-relative log-RCE with hot-start floor/ceiling safeguard:
        # Step t uses only median(rce[:min(t+1, prefix_steps)]) clamped around ecaad_ref_rce_
        # so a hot-start disruption with elevated initial RCE can NEVER inflate rce_0 and blind alarms!
        p_steps = max(1, int(self.cfg.ecaad_prefix_steps))
        eps = float(self.cfg.ecaad_eps)
        lo_ref = 0.25 * max(self.ecaad_ref_rce_, eps)
        hi_ref = 3.50 * max(self.ecaad_ref_rce_, eps)
        rce_0 = np.empty(G, dtype=np.float64)
        for i in range(min(G, p_steps)):
            med_i = float(np.median(rce_np[: i + 1]))
            rce_0[i] = float(np.clip(med_i, lo_ref, hi_ref))
        if G > p_steps:
            fixed_med = float(np.clip(np.median(rce_np[:p_steps]), lo_ref, hi_ref))
            rce_0[p_steps:] = fixed_med

        rel_log_rce = np.clip(np.log((rce_np + eps) / (rce_0 + eps)), -2.0, 8.0)
        tcn_comb = 0.70 * early_np + 0.30 * late_np
        return {
            "tcn_early": early_np,
            "tcn_late": late_np,
            "tcn_combined": tcn_comb,
            "ecaad_rce": rce_np,
            "ecaad_rel_log_rce": rel_log_rce,
            "embeddings": emb_np,
        }

    def update_ecaad_online(
        self,
        normal_windows: Sequence[np.ndarray],
        precursor_windows: Sequence[np.ndarray] = (),
        normal_weights: Optional[Sequence[float]] = None,
        precursor_weights: Optional[Sequence[float]] = None,
        *,
        steps: int = 12,
        lr: float = 5e-4,
        anchor_l2: float = 1e-2,
    ) -> float:
        """Continually adapt E-CAAD on recent EAST normal + precursor windows (Ai 2026 Eq. 1)
        with L2 anchor regularization toward J-TEXT source parameters to prevent forgetting."""
        if not self.enabled or not self.fitted_ or self.ecaad_ is None or not normal_windows:
            return 0.0
        dev = torch.device(self.device_str)
        X_n = np.stack([self._slice_seq(w) for w in normal_windows], axis=0).astype(np.float32)
        y_n = np.ones(len(X_n), dtype=np.float32)
        w_n = (
            np.ones(len(X_n), dtype=np.float32)
            if normal_weights is None
            else np.asarray(normal_weights, dtype=np.float32)
        )
        if precursor_windows:
            X_p = np.stack([self._slice_seq(w) for w in precursor_windows], axis=0).astype(np.float32)
            y_p = np.zeros(len(X_p), dtype=np.float32)
            w_p = (
                np.ones(len(X_p), dtype=np.float32)
                if precursor_weights is None
                else np.asarray(precursor_weights, dtype=np.float32)
            )
            X_all = np.concatenate([X_n, X_p], axis=0)
            y_all = np.concatenate([y_n, y_p], axis=0)
            w_all = np.concatenate([w_n, w_p], axis=0)
        else:
            X_all, y_all, w_all = X_n, y_n, w_n

        opt = torch.optim.AdamW(self.ecaad_.parameters(), lr=lr, weight_decay=1e-4)
        xb = torch.from_numpy(X_all).to(dev)
        yb = torch.from_numpy(y_all).to(dev)
        wb = torch.from_numpy(w_all).to(dev)

        src_params = None
        if self.ecaad_src_state_ is not None and anchor_l2 > 0.0:
            src_params = {k: v.to(dev) for k, v in self.ecaad_src_state_.items()}

        self.ecaad_.train()
        last_loss = 0.0
        for _ in range(max(1, int(steps))):
            rce_last = self.ecaad_.step_rce(xb)[:, -1]
            loss = ecaad_loss(
                rce_last, yb, alpha=self.cfg.ecaad_alpha, eps=self.cfg.ecaad_eps, sample_weight=wb
            )
            if src_params is not None:
                reg = torch.tensor(0.0, device=dev)
                for name, param in self.ecaad_.named_parameters():
                    if name in src_params:
                        reg = reg + torch.mean((param - src_params[name]) ** 2)
                loss = loss + anchor_l2 * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.ecaad_.parameters(), 1.5)
            opt.step()
            last_loss = float(loss.item())

        self.ecaad_.eval()
        with torch.no_grad():
            rce_n = self.ecaad_.step_rce(torch.from_numpy(X_n).to(dev))[:, -1].cpu().numpy()
        new_ref = float(max(self.cfg.ecaad_eps, np.median(rce_n)))
        self.ecaad_ref_rce_ = 0.7 * self.ecaad_ref_rce_ + 0.3 * new_ref
        return last_loss

    def save(self, path: str | Path) -> None:
        payload: Dict[str, Any] = {
            "cfg": self.cfg,
            "seq_source_safe_idx": self.seq_source_safe_idx,
            "enabled": self.enabled,
            "in_channels_": self.in_channels_,
            "ecaad_ref_rce_": self.ecaad_ref_rce_,
            "fitted_": self.fitted_,
            "train_summary_": self.train_summary_,
            "ecaad_src_state_": self.ecaad_src_state_,
            "tcn_state": None if self.tcn_gru_ is None else {k: v.cpu() for k, v in self.tcn_gru_.state_dict().items()},
            "ecaad_state": None if self.ecaad_ is None else {k: v.cpu() for k, v in self.ecaad_.state_dict().items()},
        }
        joblib.dump(payload, Path(path), compress=3)

    @classmethod
    def load(cls, path: str | Path, device: str = "auto") -> "TemporalNeuralFoundation":
        payload = joblib.load(Path(path))
        cfg: SourceModelConfig = payload["cfg"]
        cfg.device = device
        obj = cls(seq_source_safe_idx=payload["seq_source_safe_idx"], cfg=cfg)
        obj.enabled = bool(payload["enabled"] and HAS_TORCH and cfg.use_neural_hybrid)
        obj.in_channels_ = int(payload["in_channels_"])
        obj.ecaad_ref_rce_ = float(payload["ecaad_ref_rce_"])
        obj.fitted_ = bool(payload["fitted_"] and obj.enabled)
        obj.train_summary_ = dict(payload["train_summary_"])
        obj.ecaad_src_state_ = payload["ecaad_src_state_"]
        if obj.fitted_ and HAS_TORCH and obj.in_channels_ > 0:
            dev = torch.device(obj.device_str)
            obj.tcn_gru_ = CausalTCNGRU(
                in_channels=obj.in_channels_,
                hidden_dim=cfg.tcn_hidden,
                gru_dim=cfg.gru_hidden,
                emb_dim=cfg.emb_dim,
                channel_dropout_p=cfg.channel_dropout_p,
                forecast_dim=obj.in_channels_,
            ).to(dev)
            obj.tcn_gru_.load_state_dict(payload["tcn_state"])
            obj.tcn_gru_.eval()
            obj.ecaad_ = ECAADAutoencoder(
                in_channels=obj.in_channels_, latent_dim=cfg.ecaad_latent_dim, kernel_size=4
            ).to(dev)
            obj.ecaad_.load_state_dict(payload["ecaad_state"])
            obj.ecaad_.eval()
        return obj

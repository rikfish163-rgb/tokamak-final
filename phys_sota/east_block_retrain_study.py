"""Pure-EAST Block-Chronological From-Scratch Retraining & AdvancedTime Labeling Study.

Protocol (strictly zero-leakage, 100% J-TEXT-free):
  1. Partition chronological EAST `S2_ext2593` (2,593 shots) into blocks:
       - Cold-start accumulation `[0, t0)` (`t0=100`): no pure-EAST model yet (abstain).
       - Early fine blocks `[100, 200), [200, 300), [300, 400), [400, 500)` (`n=100`).
       - Steady blocks `[500, 700), [700, 900), ..., [2300, 2500), [2500, 2593)` (`n=200`).
  2. At each block boundary `T_k`:
       - Fit pure-EAST `PhysicsSourceScales` strictly on revealed shots `[0, T_k)` (`strict_jtext=False`).
       - Re-extract ALL training shots `[0, T_k)` AND test shots `[T_k, T_{k+1})` using this exact
         snapshot `scales_k` (eliminating stale-scale inconsistency).
       - Train a full-capacity 3-fold x 2-view Pure-EAST Transformer ensemble from scratch
         (`CausalTransformerV10` + `EASTGroupTransformer`, `D=68` pure EAST features, ZERO J-TEXT).
       - Compute 3-fold out-of-fold normal shot 2-step-confirmed `timely_peak` strictly inside `[0, T_k)`
         to lock block threshold `tau_k` (conformal quantile at `alpha_target=0.158`) and spread `iqr_k`.
       - Predict ALL shots in `[T_k, T_{k+1})` with frozen model + frozen `tau_k` (ZERO within-block
         label reveal), seal & flush pre-reveal SHA-256 receipts to disk BEFORE calling `read_outcome`.
       - Reveal all outcomes in `[T_k, T_{k+1})`, score under the immutable `>30ms` timely protocol,
         and advance to block `k + 1`.

Labeling arms tested identically:
  - `E0_baseline_v11`: v11 default (`>=30ms` 3-horizon positives; early steps on disruptives ignored `w=0`).
  - `E1_adv_hard`: `t < down_time - eff_adv` -> `0` (`w=1`); `t >= down_time - eff_adv` -> `1` (`w=pw`).
  - `E2_adv_buf20`: `t < down_time - eff_adv - 20ms` -> `0`; 20ms neutral buffer `w=0`; `>= down_time - eff_adv` -> `1`.
  - `E3_adv_safe50_buf20`: `eff_adv = max(adv_time, 50ms)` (fallback `150ms`), 20ms buffer, positives on `30ms <= lead <= eff_adv`.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from adaptive_transfer.data_io import load_east_splits, read_outcome, read_signals
from adaptive_transfer.protocol_eval import classify_alarm, eligible_mask
from phys_sota.phys_transformer_wm_v10 import (
    CausalTransformerV10,
    FTGroupTransformerV10,
)
from phys_sota.phys_transformer_wm_v11 import (
    DEFAULT_V11_OUT_ROOT,
    PhysTTWMv11Config,
    build_v11_3horizon_step_targets,
    density_normalized_shot_pool_torch,
    smooth_two_step_min_torch,
)
from phys_sota.physics_features import (
    PhysicsSourceScales,
    fit_source_scales,
    get_tokamak_spec,
)
from phys_sota.physics_theorems import extract_phys65_v5
from phys_sota.run_wm_s2_study import SENTINEL_SCORE, _two_step_envelope
from phys_sota.thresholds_multi import causal_ewma_1d, weighted_conformal_quantile

LABEL_MODES: tuple[str, ...] = (
    "E0_baseline_v11",
    "E1_adv_hard",
    "E2_adv_buf20",
    "E3_adv_safe50_buf20",
)

EAST_PURE_DIM: int = 65 + 3  # 65 phys65 + 3 fault masks = 68 (ZERO J-TEXT!)

EAST_PURE_GROUP_SLICES: tuple[tuple[int, int], ...] = (
    (0, 12),   # P1 Current & Resistive Collapse
    (12, 24),  # P2 VDE & Equilibrium Runaway
    (24, 32),  # P3 MHD Tearing & Mode Locking
    (32, 42),  # P4 Radiation & Core Hollowing
    (42, 51),  # P5 Density, Safety & Coherence
    (51, 65),  # V2 Tokamak-Invariant Physics
    (65, 68),  # Diagnostic Fault Masks
)


# ---------------------------------------------------------------------------
# Pure-EAST 7-Group Transformer (Zero J-TEXT Channels)
# ---------------------------------------------------------------------------


class EASTGroupTransformer(FTGroupTransformerV10):
    """Cross-physics-group Transformer over purely EAST `D=68` (7 groups, ZERO J-TEXT)."""

    GROUP_SLICES: tuple[tuple[int, int], ...] = EAST_PURE_GROUP_SLICES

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
        if int(d_in) != EAST_PURE_DIM:
            raise ValueError(f"EASTGroupTransformer requires d_in={EAST_PURE_DIM}, got {d_in}")
        super().__init__(
            d_in=d_in,
            med=med,
            iqr=iqr,
            knots=knots,
            d_tok=d_tok,
            n_heads=n_heads,
            dropout=dropout,
            horizon_weights=horizon_weights,
            eval_chunk_bt=eval_chunk_bt,
        )


# ---------------------------------------------------------------------------
# Labeling Schemes (E0 / E1 / E2 / E3)
# ---------------------------------------------------------------------------


def build_east_step_targets(
    times: np.ndarray,
    *,
    is_disrupt: bool,
    down_time: float | None,
    adv_time_ms: float | None,
    label_mode: str,
    pos_weight: float = 2.0,
    deadline_ms: float = 30.0,
    fallback_adv_ms: float = 150.0,
    buffer_ms: float = 20.0,
    safe_min_adv_ms: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(y_3h, w_3h, rank_pos_mask)` for a single shot under `label_mode`.

    - `y_3h`: `(T, 3)` float32 in `{0.0, 1.0}`
    - `w_3h`: `(T, 3)` float32 step weights (`0.0` = ignored / unlabeled buffer / post-disruption)
    - `rank_pos_mask`: `(T,)` bool mask indicating steps over which shot-level positive ranking peak is pooled.
    """
    if label_mode not in LABEL_MODES:
        raise ValueError(f"Unknown label_mode={label_mode!r}; expected one of {LABEL_MODES}")
    n = len(times)
    if n == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty(0, dtype=bool),
        )
    pw = float(pos_weight)

    if not is_disrupt:
        return (
            np.zeros((n, 3), dtype=np.float32),
            np.ones((n, 3), dtype=np.float32),
            np.ones(n, dtype=bool),
        )

    if down_time is None or not math.isfinite(float(down_time)):
        y3 = np.zeros((n, 3), dtype=np.float32)
        w3 = np.zeros((n, 3), dtype=np.float32)
        k_tail = min(n, 6)
        y3[-k_tail:, :] = 1.0
        w3[-k_tail:, :] = pw
        rm = np.zeros(n, dtype=bool)
        rm[-k_tail:] = True
        return y3, w3, rm

    dt = float(down_time)
    lead_ms = (dt - np.asarray(times, dtype=np.float64)) * 1000.0
    has_adv = adv_time_ms is not None and math.isfinite(float(adv_time_ms)) and float(adv_time_ms) > 0.0
    raw_adv = float(adv_time_ms) if has_adv else float(fallback_adv_ms)

    if label_mode == "E0_baseline_v11":
        # Reuse canonical v11 3-horizon target builder bit-for-bit (350/100/400ms, tau=45ms, strict >30ms)
        v11_cfg = PhysTTWMv11Config(
            deadline_ms=float(deadline_ms),
            triview_step_pos_weight=pw,
            v11_strict_deadline_mask=True,
        )
        idx, y_sub, w_sub = build_v11_3horizon_step_targets(
            times,
            is_disrupt=True,
            down_time=dt,
            fls_onset_ms=None,
            cfg=v11_cfg,
        )
        y3 = np.zeros((n, 3), dtype=np.float32)
        w3 = np.zeros((n, 3), dtype=np.float32)
        rm = np.zeros(n, dtype=bool)
        if len(idx) > 0:
            y3[idx] = y_sub
            w3[idx] = w_sub
            rm[idx] = True
        return y3, w3, rm

    if label_mode == "E1_adv_hard":
        # < down_time - eff_adv -> 0 (w=1); [down_time - eff_adv, down_time] -> 1 (w=pw); > down_time -> w=0
        valid_pre = lead_ms >= -1e-6
        pos_m = valid_pre & (lead_ms <= raw_adv + 1e-6)
        neg_m = lead_ms > raw_adv + 1e-6
        y1 = pos_m.astype(np.float32)
        w1 = np.where(pos_m, pw, np.where(neg_m, 1.0, 0.0)).astype(np.float32)
        return (
            np.stack([y1, y1, y1], axis=-1),
            np.stack([w1, w1, w1], axis=-1),
            pos_m,
        )

    if label_mode == "E2_adv_buf20":
        # < down_time - eff_adv - 20ms -> 0; [eff_adv, eff_adv + 20ms) -> ignored (w=0); [0, eff_adv] -> 1
        valid_pre = lead_ms >= -1e-6
        pos_m = valid_pre & (lead_ms <= raw_adv + 1e-6)
        neg_m = lead_ms > (raw_adv + float(buffer_ms) + 1e-6)
        y1 = pos_m.astype(np.float32)
        w1 = np.where(pos_m, pw, np.where(neg_m, 1.0, 0.0)).astype(np.float32)
        return (
            np.stack([y1, y1, y1], axis=-1),
            np.stack([w1, w1, w1], axis=-1),
            pos_m,
        )

    # E3_adv_safe50_buf20: floor eff_adv at safe_min_adv_ms (50ms), 20ms buffer, strict >30ms positives
    eff_adv = max(raw_adv, float(safe_min_adv_ms)) if has_adv else float(fallback_adv_ms)
    elig = eligible_mask(times, dt, deadline_ms=deadline_ms)
    pos_m = elig & (lead_ms <= eff_adv + 1e-6)
    neg_m = lead_ms > (eff_adv + float(buffer_ms) + 1e-6)
    y1 = pos_m.astype(np.float32)
    w1 = np.where(pos_m, pw, np.where(neg_m, 1.0, 0.0)).astype(np.float32)
    return (
        np.stack([y1, y1, y1], axis=-1),
        np.stack([w1, w1, w1], axis=-1),
        pos_m,
    )


# ---------------------------------------------------------------------------
# Block Schedule & Pure-EAST Data Cache
# ---------------------------------------------------------------------------


def build_block_schedule(
    n_total: int,
    *,
    t0: int = 100,
    early_step: int = 100,
    early_end: int = 500,
    late_step: int = 200,
) -> list[tuple[int, int]]:
    """Return list of `(start_rank, end_rank)` prediction blocks covering `[t0, n_total)`."""
    if n_total <= t0:
        return []
    blocks: list[tuple[int, int]] = []
    cur = int(t0)
    while cur < n_total:
        step = int(early_step) if cur < int(early_end) else int(late_step)
        nxt = min(n_total, cur + step)
        blocks.append((cur, nxt))
        cur = nxt
    return blocks


@dataclass
class _BlockShotRecord:
    shot_id: int
    rank: int
    feat: np.ndarray        # (T, 68) float32
    times: np.ndarray       # (T,) float64
    is_disrupt: bool
    down_time: float | None
    adv_time_ms: float | None
    y_3h: np.ndarray        # (T, 3) float32
    w_3h: np.ndarray        # (T, 3) float32
    rank_mask: np.ndarray   # (T,) bool


class PureEASTBlockProvider:
    """Strictly causal lazy raw-signal store + consistent per-block pure-EAST scale fitting."""

    def __init__(self, *, stride: int = 5) -> None:
        self.stride = int(stride)
        self.spec = get_tokamak_spec("EAST")
        self._raw_cache: dict[int, Any] = {}

    def get_raw(self, shot_id: int) -> Any:
        sid = int(shot_id)
        if sid not in self._raw_cache:
            self._raw_cache[sid] = read_signals("EAST", sid)
        return self._raw_cache[sid]

    def fit_block_scales(self, train_shot_ids: Sequence[int]) -> tuple[PhysicsSourceScales, str]:
        sigs = [self.get_raw(sid) for sid in train_shot_ids]
        sc = fit_source_scales(
            sigs,
            stride=self.stride,
            strict_jtext=False,
            source_device="EAST",
            device_spec=self.spec,
        )
        sc = replace(sc, source_device=f"EAST-block-n{len(train_shot_ids)}")
        fp = sha256(
            json.dumps(
                {k: round(float(v), 8) for k, v in sorted(sc.scales.items())},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        return sc, fp

    def extract_feat(self, shot_id: int, scales: PhysicsSourceScales) -> tuple[np.ndarray, np.ndarray, str]:
        raw = self.get_raw(shot_id)
        fo = extract_phys65_v5(
            raw,
            stride=self.stride,
            source_scales=scales,
            device_spec=self.spec,
        )
        X = np.nan_to_num(np.asarray(fo.X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        fm = np.nan_to_num(np.asarray(fo.fault_masks, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        feat = np.concatenate([X, fm], axis=1).astype(np.float32, copy=False)
        times = np.asarray(fo.times_grid, dtype=np.float64)
        return feat, times, str(fo.ip_band)


# ---------------------------------------------------------------------------
# Pure-EAST 3-Fold x 2-View Transformer Trainer & Scorer
# ---------------------------------------------------------------------------


def _fit_ple_stats(records: Sequence[_BlockShotRecord], n_bins: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit pure-EAST `(med, iqr, knots)` strictly on fold training shots."""
    chunks = []
    for r in records:
        if len(r.feat) == 0:
            continue
        step = max(1, len(r.feat) // 48)
        chunks.append(r.feat[::step])
    mat = np.concatenate(chunks, axis=0).astype(np.float64) if chunks else np.zeros((16, EAST_PURE_DIM))
    med = np.median(mat, axis=0)
    q75 = np.percentile(mat, 75, axis=0)
    q25 = np.percentile(mat, 25, axis=0)
    iqr = np.maximum((q75 - q25) / 1.349, 1e-2)
    z = (mat - med) / iqr
    xs = z / np.sqrt(1.0 + (z / 3.0) ** 2)
    qs = np.linspace(0.02, 0.98, n_bins + 1)
    knots = np.percentile(xs, qs * 100.0, axis=0).T  # (D, n_bins + 1)
    for d in range(knots.shape[0]):
        if float(knots[d, -1] - knots[d, 0]) < 1e-3:
            knots[d] = np.linspace(-1.0, 1.0, n_bins + 1)
    return med.astype(np.float32), iqr.astype(np.float32), knots.astype(np.float32)


def _score_shot_ensemble(
    nets: Sequence[nn.Module],
    feat: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    if len(feat) == 0:
        return np.empty(0, dtype=np.float64)
    x = torch.from_numpy(feat).unsqueeze(0).to(device)
    acc = np.zeros(len(feat), dtype=np.float64)
    with torch.no_grad():
        for m in nets:
            m.eval()
            out = m.forward_seq(x).squeeze(0).detach().float().cpu().numpy()
            acc += out
    return acc / max(1, len(nets))


def _eval_view_peaks(
    model: nn.Module,
    shots: Sequence[_BlockShotRecord],
    device: torch.device,
    ewma_tau_ms: float = 2.0,
) -> np.ndarray:
    model.eval()
    out = np.full(len(shots), SENTINEL_SCORE, dtype=np.float64)
    with torch.no_grad():
        for i, r in enumerate(shots):
            if len(r.feat) == 0:
                continue
            x = torch.from_numpy(r.feat).unsqueeze(0).to(device)
            lg = model.forward_seq(x).squeeze(0).detach().float().cpu().numpy().astype(np.float64)
            qs = causal_ewma_1d(r.times, lg, ewma_tau_ms)
            env2 = _two_step_envelope(qs)
            m = r.rank_mask if np.any(r.rank_mask) else np.ones(len(lg), dtype=bool)
            out[i] = float(np.max(env2[m]))
    return out


def _pauc10_raw(y: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, scores)
    mask = fpr <= 0.10
    fx = np.append(fpr[mask], 0.10)
    ty = np.append(tpr[mask], np.interp(0.10, fpr, tpr))
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(ty, fx) / 0.10)


def _train_single_view(
    view_name: str,
    tr_recs: Sequence[_BlockShotRecord],
    va_recs: Sequence[_BlockShotRecord],
    med: np.ndarray,
    iqr: np.ndarray,
    knots: np.ndarray,
    *,
    device: torch.device,
    n_epochs: int,
    seed: int,
    max_len: int = 256,
    w_tail_rank: float = 0.40,
    w_fp_topk: float = 0.25,
    tail_margin: float = 1.0,
) -> nn.Module:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    if view_name == "causal_tf":
        model: nn.Module = CausalTransformerV10(
            EAST_PURE_DIM, med, iqr, knots, d_model=128, n_heads=4, dropout=0.25
        ).to(device)
    else:
        model = EASTGroupTransformer(
            EAST_PURE_DIM, med, iqr, knots, d_tok=48, n_heads=4, dropout=0.25
        ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs))
    amp_enabled = device.type == "cuda"
    use_bf16 = amp_enabled and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and not use_bf16))

    hw_t = torch.tensor([0.45, 0.35, 0.20], dtype=torch.float32, device=device)
    pos_recs = [r for r in tr_recs if r.is_disrupt and len(r.feat) > 0]
    neg_recs = [r for r in tr_recs if (not r.is_disrupt) and len(r.feat) > 0]
    n_pos, n_neg = len(pos_recs), len(neg_recs)
    neg_scores = np.zeros(n_neg, dtype=np.float64)
    neg_ranked = False
    max_bsz = 16 if view_name == "east_group" else 24

    for ep in range(n_epochs):
        if n_neg >= 4 and ep >= 1 and (ep == 1 or ep % 4 == 0):
            neg_scores = _eval_view_peaks(model, neg_recs, device)
            neg_ranked = True

        order_n = np.argsort(-neg_scores) if (neg_ranked and n_neg >= 4) else rng.permutation(n_neg)
        k10 = max(2, math.ceil(0.10 * n_neg)) if n_neg > 0 else 0
        k5 = max(2, math.ceil(0.05 * n_neg)) if n_neg > 0 else 0
        k1 = max(2, math.ceil(0.01 * n_neg)) if n_neg >= 20 else 0
        t1_set = {int(i) for i in order_n[:k1]}
        t5_set = {int(i) for i in order_n[:k5]}
        t10_set = {int(i) for i in order_n[:k10]}

        model.train()
        batches: list[list[tuple[_BlockShotRecord, int]]] = []
        if n_pos >= 2 and n_neg >= 2:
            p_ord = rng.permutation(n_pos)
            n_ord = rng.permutation(n_neg)
            n_batches = max(1, min(n_pos // 2, n_neg // 2, max(1, (n_pos + n_neg) // max(4, max_bsz // 2))))
            p_chunks = np.array_split(p_ord, n_batches)
            n_chunks = np.array_split(n_ord, n_batches)
            hard_pool = list(order_n[:k10])
            for bi in range(n_batches):
                items: list[tuple[_BlockShotRecord, int]] = [(pos_recs[int(pi)], 0) for pi in p_chunks[bi]]
                chosen = set()
                for ni in n_chunks[bi]:
                    ni_i = int(ni)
                    chosen.add(ni_i)
                    tier = 1 if ni_i in t1_set else (2 if ni_i in t5_set else (3 if ni_i in t10_set else 0))
                    items.append((neg_recs[ni_i], tier))
                if hard_pool:
                    inj_i = int(rng.choice(hard_pool))
                    if inj_i not in chosen:
                        tier = 1 if inj_i in t1_set else (2 if inj_i in t5_set else 3)
                        items.append((neg_recs[inj_i], tier))
                if len(items) <= max_bsz:
                    batches.append(items)
                else:
                    ps = [it for it in items if it[0].is_disrupt]
                    ns = [it for it in items if not it[0].is_disrupt]
                    nsub = max(1, math.ceil(len(items) / float(max_bsz)))
                    for si in range(nsub):
                        sub = ps[si::nsub] + ns[si::nsub]
                        if sub:
                            batches.append(sub)
        else:
            batches.append([(r, 0) for r in tr_recs if len(r.feat) > 0])

        for b in batches:
            B = len(b)
            maxT = max(min(len(it[0].feat), max_len) for it in b)
            xb = torch.zeros((B, maxT, EAST_PURE_DIM), dtype=torch.float32, device=device)
            y3b = torch.zeros((B, maxT, 3), dtype=torch.float32, device=device)
            w3b = torch.zeros((B, maxT, 3), dtype=torch.float32, device=device)
            rmb = torch.zeros((B, maxT), dtype=torch.bool, device=device)
            yd = torch.zeros(B, dtype=torch.float32, device=device)
            tiers = torch.zeros(B, dtype=torch.int64, device=device)

            for bi, (r, tier) in enumerate(b):
                Lf = len(r.feat)
                if Lf <= maxT:
                    sl = slice(0, Lf)
                elif r.is_disrupt:
                    sl = slice(Lf - maxT, Lf)
                else:
                    st0 = int(rng.integers(0, Lf - maxT + 1))
                    sl = slice(st0, st0 + maxT)
                fs = r.feat[sl]
                L = len(fs)
                xb[bi, :L] = torch.from_numpy(fs)
                y3b[bi, :L] = torch.from_numpy(r.y_3h[sl])
                w3b[bi, :L] = torch.from_numpy(r.w_3h[sl])
                rm_sl = r.rank_mask[sl]
                rmb[bi, :L] = torch.from_numpy(rm_sl)
                yd[bi] = 1.0 if r.is_disrupt else 0.0
                tiers[bi] = int(tier)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                out3 = model.forward_seq_3h(xb)  # (B, T, 3)
                bce_raw = F.binary_cross_entropy_with_logits(out3, y3b, reduction="none")
                hw_b = hw_t.view(1, 1, 3)
                step_w = w3b * hw_b
                step_loss = (bce_raw * step_w).sum() / step_w.sum().clamp_min(1.0)

                lg = (out3 * hw_b).sum(dim=-1)  # (B, T)
                if lg.shape[1] > 1:
                    lg2 = smooth_two_step_min_torch(lg, beta=6.0)  # (B, T-1)
                    rmb_pair = rmb[:, :-1] & rmb[:, 1:]            # (B, T-1)
                    has_pair = rmb_pair.any(dim=1)
                else:
                    lg2 = lg
                    rmb_pair = rmb
                    # Disruptive shots require >=2 adjacent positive steps (no singleton 1-step pooling bypass)
                    has_pair = (yd < 0.5) & rmb.any(dim=1)
                safe_rmb_pair = rmb_pair.clone()
                if bool((~has_pair).any().item()):
                    safe_rmb_pair[~has_pair, 0] = True
                shot_pk = density_normalized_shot_pool_torch(lg2, safe_rmb_pair)

                pos_m = (yd > 0.5) & has_pair
                neg_m = (yd < 0.5) & has_pair
                fp_loss = torch.tensor(0.0, device=device)
                if torch.any(neg_m):
                    neg_lg = lg[neg_m].masked_fill(~rmb[neg_m], -1e4)
                    k_fp = min(8, neg_lg.shape[1])
                    top_neg = torch.topk(neg_lg, k=k_fp, dim=1).values
                    fp_loss = F.binary_cross_entropy_with_logits(top_neg, torch.zeros_like(top_neg))

                rank_loss = torch.tensor(0.0, device=device)
                if torch.any(pos_m) and torch.any(neg_m):
                    p_pk = shot_pk[pos_m]
                    n_pk = shot_pk[neg_m]
                    n_tr = tiers[neg_m]
                    nw = torch.where(
                        n_tr == 1,
                        torch.full_like(n_pk, 3.0),
                        torch.where(
                            n_tr == 2,
                            torch.full_like(n_pk, 2.0),
                            torch.where(n_tr == 3, torch.full_like(n_pk, 1.5), torch.ones_like(n_pk)),
                        ),
                    )
                    diff = tail_margin - (p_pk[:, None] - n_pk[None, :])
                    pair_l = F.softplus(diff) * nw[None, :]
                    rank_loss = pair_l.sum() / (float(len(p_pk)) * nw.sum().clamp_min(1.0))

                loss = step_loss + w_fp_topk * fp_loss + w_tail_rank * rank_loss

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

        sched.step()

    # Fixed-epoch cosine schedule keeps held-out va_recs 100% uncontaminated for OOF tau_k calibration
    model.eval()
    return model


def _fit_block_ensemble(
    train_recs: Sequence[_BlockShotRecord],
    *,
    device: torch.device,
    n_folds: int = 3,
    n_epochs: int = 12,
    seed: int = 137,
    ewma_tau_ms: float = 2.0,
) -> tuple[list[nn.Module], np.ndarray]:
    """Train 3-fold x 2-view Pure-EAST Transformer ensemble and return `(nets, oof_normal_peaks)`."""
    pos_idx = [i for i, r in enumerate(train_recs) if r.is_disrupt]
    neg_idx = [i for i, r in enumerate(train_recs) if not r.is_disrupt]
    fold_ids = np.zeros(len(train_recs), dtype=np.int32)
    for k, i in enumerate(pos_idx):
        fold_ids[i] = k % n_folds
    for k, i in enumerate(neg_idx):
        fold_ids[i] = k % n_folds

    all_nets: list[nn.Module] = []
    oof_norm_peaks: list[float] = []

    for f in range(n_folds):
        tr = [train_recs[i] for i in range(len(train_recs)) if fold_ids[i] != f]
        va = [train_recs[i] for i in range(len(train_recs)) if fold_ids[i] == f]
        if not tr or not va:
            continue
        med, iqr, knots = _fit_ple_stats(tr)
        fold_nets: list[nn.Module] = []
        for vi, vname in enumerate(("causal_tf", "east_group")):
            net = _train_single_view(
                vname,
                tr,
                va,
                med,
                iqr,
                knots,
                device=device,
                n_epochs=n_epochs,
                seed=seed + f * 31 + vi * 7,
            )
            fold_nets.append(net)
            all_nets.append(net)
        # Strict out-of-fold 2-step-confirmed normal peaks for threshold calibration
        for r in va:
            if r.is_disrupt or len(r.feat) == 0:
                continue
            lg = _score_shot_ensemble(fold_nets, r.feat, device)
            qs = causal_ewma_1d(r.times, lg, ewma_tau_ms)
            env2 = _two_step_envelope(qs)
            oof_norm_peaks.append(float(np.max(env2)))

    return all_nets, np.asarray(oof_norm_peaks, dtype=np.float64)


# ---------------------------------------------------------------------------
# Main Block-Chronological Runner
# ---------------------------------------------------------------------------


def _eval_stream_metrics(rows: Sequence[dict[str, Any]], score_key: str = "timely_peak") -> dict[str, float]:
    y = np.array([1 if r["is_disrupt"] else 0 for r in rows], dtype=np.int32)
    s = np.array([float(r[score_key]) for r in rows], dtype=np.float64)
    n_d = int(np.sum(y == 1))
    n_n = int(np.sum(y == 0))
    tp = sum(1 for r in rows if r["is_disrupt"] and r["outcome_kind"] in ("Near", "Early"))
    near = sum(1 for r in rows if r["is_disrupt"] and r["outcome_kind"] == "Near")
    fp = sum(1 for r in rows if (not r["is_disrupt"]) and r["alarm_time"] is not None)
    optpr = float(tp / max(1, n_d))
    neartpr = float(near / max(1, n_d))
    fpr_op = float(fp / max(1, n_n))
    prec = float(tp / max(1, tp + fp))
    f1 = float(2.0 * prec * optpr / max(1e-12, prec + optpr))
    auroc = float(roc_auc_score(y, s)) if len(np.unique(y)) >= 2 else float("nan")
    pauc10 = _pauc10_raw(y, s)
    if len(np.unique(y)) >= 2:
        fpr_c, tpr_c, _ = roc_curve(y, s)
        t1 = float(np.interp(0.01, fpr_c, tpr_c))
        t5 = float(np.interp(0.05, fpr_c, tpr_c))
        t10 = float(np.interp(0.10, fpr_c, tpr_c))
    else:
        t1 = t5 = t10 = float("nan")
    return {
        "n_shots": len(rows),
        "n_d": n_d,
        "n_n": n_n,
        "operational_tpr": optpr,
        "near_tpr": neartpr,
        "fpr": fpr_op,
        "timely_f1": f1,
        "auroc": auroc,
        "pauc10": pauc10,
        "tpr_at_1pct": t1,
        "tpr_at_5pct": t5,
        "tpr_at_10pct": t10,
    }


def run_east_block_retrain_study(
    *,
    label_mode: str = "E0_baseline_v11",
    cohort: str = "s2",
    stride: int = 5,
    t0: int = 100,
    early_step: int = 100,
    early_end: int = 500,
    late_step: int = 200,
    n_folds: int = 3,
    n_epochs: int = 12,
    alpha_target: float = 0.158,
    ewma_tau_ms: float = 2.0,
    deadline_ms: float = 30.0,
    near_upper_ms: float = 3000.0,
    seed: int = 137,
    device: str = "cuda",
    out_dir: Path | None = None,
    max_shots: int | None = None,
) -> dict[str, Any]:
    """Run strictly zero-leakage Pure-EAST block-chronological retraining across `S2_ext2593`."""
    t_start = time.perf_counter()
    if label_mode not in LABEL_MODES:
        raise ValueError(f"Invalid label_mode={label_mode!r}; expected {LABEL_MODES}")

    splits = load_east_splits()
    split_name = "S2_ext2593" if cohort == "s2" else "balanced360"
    roster = [int(s) for s in splits[split_name]]
    if max_shots is not None and max_shots > 0:
        roster = roster[: int(max_shots)]
    n_total = len(roster)

    if out_dir is None:
        out_dir = DEFAULT_V11_OUT_ROOT / f"{cohort}_east_block_{label_mode}_s{stride}_seed{seed}"
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    prov = PureEASTBlockProvider(stride=int(stride))
    blocks = build_block_schedule(
        n_total, t0=int(t0), early_step=int(early_step), early_end=int(early_end), late_step=int(late_step)
    )

    print(
        f"=== Pure-EAST Block Retrain | arm={label_mode} cohort={split_name} (n={n_total}) "
        f"t0={t0} blocks={len(blocks)} folds={n_folds} ep={n_epochs} device={dev} ===",
        flush=True,
    )

    issued_path = out_dir / f"{split_name}_issued.jsonl.gz"
    scored_path = out_dir / f"{split_name}_scored.jsonl.gz"

    issued_all: list[dict[str, Any]] = []
    scored_all: list[dict[str, Any]] = []
    revealed_outcomes: dict[int, Any] = {}
    block_summaries: list[dict[str, Any]] = []

    # Open appendable pre-reveal receipt stream (flushed BEFORE each block's reveal!)
    with gzip.open(issued_path, "wt", encoding="utf-8") as f_iss:
        # Phase 0: Cold-start accumulation [0, min(t0, n_total)) — abstain, then reveal
        n_cold = min(int(t0), n_total)
        for rank in range(n_cold):
            sid = roster[rank]
            prov.get_raw(sid)
            iss_rec = {
                "rank": rank,
                "shot": sid,
                "block_idx": -1,
                "train_n": 0,
                "scale_fp": "cold_start",
                "alarm_time": None,
                "threshold": None,
                "iqr_oof": None,
                "scores_sha256": "cold_start",
                "rank_scores_sha256": "cold_start",
            }
            f_iss.write(json.dumps(iss_rec) + "\n")
            issued_all.append(iss_rec)
        f_iss.flush()

        for rank in range(n_cold):
            sid = roster[rank]
            out = read_outcome("EAST", sid)
            revealed_outcomes[sid] = out
            down_time = out.down_time if out.is_disrupt else None
            kind, lead_ms = classify_alarm(None, down_time, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms)
            scored_all.append(
                {
                    "rank": rank,
                    "shot": sid,
                    "block_idx": -1,
                    "train_n": 0,
                    "is_disrupt": bool(out.is_disrupt),
                    "down_time": None if down_time is None else float(down_time),
                    "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
                    "alarm_time": None,
                    "threshold": None,
                    "iqr_oof": None,
                    "outcome_kind": str(kind),
                    "lead_ms": None if lead_ms is None else float(lead_ms),
                    "timely_peak": SENTINEL_SCORE,
                    "margin_peak": SENTINEL_SCORE,
                    "rank_timely_peak": SENTINEL_SCORE,
                }
            )

        # Phase 1..K: Block-chronological retrain on [0, start) -> predict & seal [start, end) -> reveal [start, end)
        for b_idx, (b_start, b_end) in enumerate(blocks):
            tb0 = time.perf_counter()
            tr_sids = roster[:b_start]
            scales_k, scale_fp = prov.fit_block_scales(tr_sids)

            # Build strictly consistent training records with block-k scales_k
            train_recs: list[_BlockShotRecord] = []
            for r_i, sid in enumerate(tr_sids):
                feat, times, _ = prov.extract_feat(sid, scales_k)
                oc = revealed_outcomes[sid]
                dt = oc.down_time if oc.is_disrupt else None
                y3, w3, rmask = build_east_step_targets(
                    times,
                    is_disrupt=bool(oc.is_disrupt),
                    down_time=dt,
                    adv_time_ms=oc.adv_time_ms,
                    label_mode=label_mode,
                    deadline_ms=deadline_ms,
                )
                train_recs.append(
                    _BlockShotRecord(
                        shot_id=sid,
                        rank=r_i,
                        feat=feat,
                        times=times,
                        is_disrupt=bool(oc.is_disrupt),
                        down_time=dt,
                        adv_time_ms=oc.adv_time_ms,
                        y_3h=y3,
                        w_3h=w3,
                        rank_mask=rmask,
                    )
                )

            nets, oof_norm_pks = _fit_block_ensemble(
                train_recs,
                device=dev,
                n_folds=int(n_folds),
                n_epochs=int(n_epochs),
                seed=int(seed) + b_idx * 97,
                ewma_tau_ms=ewma_tau_ms,
            )

            # Lock frozen block threshold tau_k & OOF spread strictly from EAST OOF normals
            if len(oof_norm_pks) >= 5:
                tau_k, _ = weighted_conformal_quantile(
                    oof_norm_pks, np.ones(len(oof_norm_pks), dtype=np.float64), float(alpha_target)
                )
                q75, q25 = np.percentile(oof_norm_pks, [75, 25])
                iqr_k = max(0.50, float(q75 - q25) / 1.349)
            else:
                tau_k = 0.0
                iqr_k = 1.0

            # Predict ENTIRE block [b_start, b_end) BEFORE revealing ANY outcome in [b_start, b_end)
            block_preds: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, float | None]] = []
            for rank in range(b_start, b_end):
                sid = roster[rank]
                feat, times, _ = prov.extract_feat(sid, scales_k)
                logits = _score_shot_ensemble(nets, feat, dev)
                rank_logits = (logits - float(tau_k)) / float(iqr_k)
                if len(times) > 0:
                    qs = causal_ewma_1d(times, logits, ewma_tau_ms)
                    env2 = _two_step_envelope(qs)
                    hits = np.flatnonzero(env2 >= float(tau_k))
                    alarm_t = float(times[int(hits[0])]) if len(hits) > 0 else None
                else:
                    alarm_t = None

                s_hash = sha256(np.asarray(logits, dtype=np.float64).tobytes()).hexdigest()
                r_hash = sha256(np.asarray(rank_logits, dtype=np.float64).tobytes()).hexdigest()
                iss_rec = {
                    "rank": rank,
                    "shot": sid,
                    "block_idx": b_idx,
                    "train_n": b_start,
                    "scale_fp": scale_fp,
                    "alarm_time": alarm_t,
                    "threshold": round(float(tau_k), 6),
                    "iqr_oof": round(float(iqr_k), 6),
                    "scores_sha256": s_hash,
                    "rank_scores_sha256": r_hash,
                }
                f_iss.write(json.dumps(iss_rec) + "\n")
                issued_all.append(iss_rec)
                block_preds.append((rank, sid, times, logits, rank_logits, alarm_t))

            # Persist immutable pre-reveal receipts BEFORE calling read_outcome for the block!
            f_iss.flush()

            # Now reveal all outcomes in [b_start, b_end) and score strictly under >30ms protocol
            block_scored: list[dict[str, Any]] = []
            for rank, sid, times, logits, rank_logits, alarm_t in block_preds:
                out = read_outcome("EAST", sid)
                revealed_outcomes[sid] = out
                dt = out.down_time if out.is_disrupt else None
                kind, lead_ms = classify_alarm(alarm_t, dt, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms)
                if len(times) > 0:
                    elig = eligible_mask(times, dt, deadline_ms=deadline_ms)
                    if np.any(elig):
                        env2 = _two_step_envelope(causal_ewma_1d(times, logits, ewma_tau_ms))
                        r_env2 = _two_step_envelope(causal_ewma_1d(times, rank_logits, ewma_tau_ms))
                        t_pk = float(np.max(env2[elig]))
                        m_pk = float(t_pk - float(tau_k))
                        r_pk = float(np.max(r_env2[elig]))
                    else:
                        t_pk = m_pk = r_pk = SENTINEL_SCORE
                else:
                    t_pk = m_pk = r_pk = SENTINEL_SCORE

                rec = {
                    "rank": rank,
                    "shot": sid,
                    "block_idx": b_idx,
                    "train_n": b_start,
                    "scale_fp": scale_fp,
                    "is_disrupt": bool(out.is_disrupt),
                    "down_time": None if dt is None else float(dt),
                    "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
                    "alarm_time": alarm_t,
                    "threshold": float(tau_k),
                    "iqr_oof": float(iqr_k),
                    "outcome_kind": str(kind),
                    "lead_ms": None if lead_ms is None else float(lead_ms),
                    "timely_peak": t_pk,
                    "margin_peak": m_pk,
                    "rank_timely_peak": r_pk,
                }
                block_scored.append(rec)
                scored_all.append(rec)

            bm = _eval_stream_metrics(block_scored, "timely_peak")
            bm["block_idx"] = b_idx
            bm["start_rank"] = b_start
            bm["end_rank"] = b_end
            bm["start_shot"] = roster[b_start]
            bm["end_shot"] = roster[b_end - 1]
            bm["tau_k"] = float(tau_k)
            bm["iqr_k"] = float(iqr_k)
            bm["scale_fp"] = scale_fp
            bm["wall_sec"] = round(float(time.perf_counter() - tb0), 2)
            block_summaries.append(bm)
            print(
                f"  [{label_mode}] blk={b_idx:02d} [{b_start:4d},{b_end:4d}) (#{roster[b_start]}-#{roster[b_end-1]}) "
                f"OpTPR={bm['operational_tpr']*100:5.2f}% FPR={bm['fpr']*100:5.2f}% "
                f"AUC={bm['auroc']:.4f} pAUC10={bm['pauc10']:.4f} tau={tau_k:+.3f} ({bm['wall_sec']:.1f}s)",
                flush=True,
            )

    with gzip.open(scored_path, "wt", encoding="utf-8") as f_sc:
        for r in scored_all:
            f_sc.write(json.dumps(r) + "\n")

    post_cold = [r for r in scored_all if r["rank"] >= n_cold]
    summary = {
        "label_mode": label_mode,
        "cohort": split_name,
        "n_shots": n_total,
        "t0_cold_start": n_cold,
        "n_blocks": len(blocks),
        "stride": int(stride),
        "n_folds": int(n_folds),
        "n_epochs": int(n_epochs),
        "alpha_target": float(alpha_target),
        "seed": int(seed),
        "zero_jtext_weights_and_priors": True,
        "oof_scales_shared_within_block": True,
        "wall_sec": round(float(time.perf_counter() - t_start), 2),
        "full_stream_raw": _eval_stream_metrics(scored_all, "timely_peak"),
        "full_stream_rank": _eval_stream_metrics(scored_all, "rank_timely_peak"),
        "post_cold_raw": _eval_stream_metrics(post_cold, "timely_peak") if post_cold else {},
        "post_cold_rank": _eval_stream_metrics(post_cold, "rank_timely_peak") if post_cold else {},
        "blocks": block_summaries,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fs_r = summary["full_stream_rank"]
    pc_r = summary["post_cold_rank"]
    print(
        f"=== DONE [{label_mode}] wall={summary['wall_sec']:.1f}s | "
        f"FULL(2593): OpTPR={fs_r['operational_tpr']*100:.2f}% FPR={fs_r['fpr']*100:.2f}% "
        f"AUC={fs_r['auroc']:.4f} pAUC10={fs_r['pauc10']:.4f} | "
        f"POST_COLD({n_cold}..{n_total}): OpTPR={pc_r.get('operational_tpr',0)*100:.2f}% "
        f"FPR={pc_r.get('fpr',0)*100:.2f}% AUC={pc_r.get('auroc',0):.4f} pAUC10={pc_r.get('pauc10',0):.4f} ===",
        flush=True,
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Pure-EAST Block-Chronological From-Scratch & AdvancedTime Labeling Study")
    p.add_argument("--label-mode", type=str, required=True, choices=list(LABEL_MODES))
    p.add_argument("--cohort", type=str, default="s2", choices=["s2", "dev"])
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--t0", type=int, default=100)
    p.add_argument("--early-step", type=int, default=100)
    p.add_argument("--early-end", type=int, default=500)
    p.add_argument("--late-step", type=int, default=200)
    p.add_argument("--n-folds", type=int, default=3)
    p.add_argument("--n-epochs", type=int, default=12)
    p.add_argument("--alpha-target", type=float, default=0.158)
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--max-shots", type=int, default=0)
    args = p.parse_args()

    run_east_block_retrain_study(
        label_mode=args.label_mode,
        cohort=args.cohort,
        stride=args.stride,
        t0=args.t0,
        early_step=args.early_step,
        early_end=args.early_end,
        late_step=args.late_step,
        n_folds=args.n_folds,
        n_epochs=args.n_epochs,
        alpha_target=args.alpha_target,
        seed=args.seed,
        device=args.device,
        out_dir=(Path(args.out_dir) if args.out_dir else None),
        max_shots=(int(args.max_shots) if int(args.max_shots) > 0 else None),
    )


if __name__ == "__main__":
    main()

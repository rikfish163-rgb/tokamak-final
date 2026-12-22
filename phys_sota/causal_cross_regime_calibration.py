"""Strictly Causal Cross-Regime Score Calibration (Exploratory Post-Handoff Replay).

Implements causal per-step rescaling evaluated with a post-reveal timely peak mask when
splicing Transfer Mainline (`T`, ranks `1..1900`) with 100% Pure-EAST (`H`, ranks `1901..2593`).

Hardened Input & Anti-Leakage Contracts (Codex 6.2sol Red-Team Audited):
  1. Strict boundary validation on all ledger inputs: ordered unique `(rank, shot)` keys
     (`1..N`), exact shot-roster parity across Transfer / Handoff / Shadow ledgers, optional
     strict per-row `pre_reveal_sha256` verification against canonical issued JSON bytes.
  2. Active `regime` is read strictly from the pre-reveal issued record (`source_arm`), and
     cross-checked against the scored record.
  3. Past shadow normal scores MUST be keyed as `(rank, shot, score)` and are rejected fail-closed
     if any entry has `rank > handoff_rank`.
  4. Per-step `verify_trace.npz` equivariance checks exact expected sampled trace coverage
     (`n_checked > 0`, finite residuals, zero silent skips).
  5. Persists exact `n_boot`, `seed`, and `calibration_code_sha256` provenance in JSON output,
     and reports BOTH the original `T` comparator AND the frozen-denominator `T_frozen_D_T`
     sensitivity comparator across the full 9-method grid.

Operational alarms (`alarm_time`, `OpTPR`, `NearTPR`, `FPR`, `MaxEraFPR`) are 100% UNCHANGED.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from phys_sota.engine import _two_step_envelope, compute_pauc_shen
from phys_sota.run_wm_s2_study import (
    SENTINEL_SCORE,
    expected_verify_trace_ranks,
    save_json,
    verify_trace_full,
)

DEFAULT_V11_OUT_ROOT = _THIS_DIR / "results_transformer_v11_sota"


def _is_valid_score(val: float) -> bool:
    return math.isfinite(float(val)) and float(val) > float(SENTINEL_SCORE) + 1.0


def compute_calibration_code_sha256() -> str:
    """SHA-256 digest of this calibration analysis script."""
    return sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def _norm_ppf(u: float) -> float:
    """Acklam rational approximation to standard normal inverse CDF `Phi^{-1}(u)`."""
    p = min(max(float(u), 1e-9), 1.0 - 1e-9)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
    )


def _require_exact_int(val: Any, *, field: str, label: str, ctx: str) -> int:
    """Reject booleans, floats (e.g. `41.9`), strings, or None where an exact integer key is required."""
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{label}: {field} must be an exact int at {ctx}, got {val!r} ({type(val).__name__})")
    return int(val)


def _validate_aligned_stream(
    iss_rows: Sequence[dict[str, Any]],
    sco_rows: Sequence[dict[str, Any]],
    *,
    raw_iss_lines: Sequence[str] | None = None,
    verify_digests: bool = False,
    label: str = "stream",
) -> None:
    """Fail-closed validation of strict `1..N` exact-int rank order, unique shots, and byte-bound digest links."""
    if len(iss_rows) != len(sco_rows):
        raise ValueError(f"{label}: issued/scored length mismatch ({len(iss_rows)} vs {len(sco_rows)})")
    if len(iss_rows) == 0:
        raise ValueError(f"{label}: empty ledger stream")
    if verify_digests and raw_iss_lines is not None and len(raw_iss_lines) != len(iss_rows):
        raise ValueError(f"{label}: raw issued line count mismatch")

    seen_shots: set[int] = set()
    for i, (ri, rs) in enumerate(zip(iss_rows, sco_rows)):
        expected_rank = i + 1
        ctx = f"idx={i}"
        r_i = _require_exact_int(ri.get("rank"), field="issued.rank", label=label, ctx=ctx)
        r_s = _require_exact_int(rs.get("rank"), field="scored.rank", label=label, ctx=ctx)
        if r_i != expected_rank or r_s != expected_rank:
            raise ValueError(
                f"{label}: rank alignment violation at idx={i} (expected {expected_rank}, got iss={r_i}, sco={r_s})"
            )
        if "shot" not in ri or "shot" not in rs:
            raise ValueError(f"{label}: missing shot key at rank={expected_rank}")
        s_i = _require_exact_int(ri["shot"], field="issued.shot", label=label, ctx=f"rank={expected_rank}")
        s_s = _require_exact_int(rs["shot"], field="scored.shot", label=label, ctx=f"rank={expected_rank}")
        if s_i != s_s:
            raise ValueError(f"{label}: shot mismatch at rank={expected_rank} (iss={s_i} vs sco={s_s})")
        if s_i in seen_shots:
            raise ValueError(f"{label}: duplicate shot={s_i} at rank={expected_rank}")
        seen_shots.add(s_i)

        if ("source_arm" in ri) != ("source_arm" in rs) or (
            "source_arm" in ri and str(ri["source_arm"]) != str(rs["source_arm"])
        ):
            raise ValueError(
                f"{label}: source_arm mismatch at rank={expected_rank} "
                f"(iss={ri.get('source_arm')!r} vs sco={rs.get('source_arm')!r})"
            )

        if verify_digests:
            saved_dig = str(rs.get("pre_reveal_sha256", ""))
            if len(saved_dig) != 64:
                raise ValueError(f"{label}: missing/invalid pre_reveal_sha256 at rank={expected_rank}")
            if raw_iss_lines is not None:
                parsed_raw = json.loads(raw_iss_lines[i])
                if parsed_raw != ri:
                    raise ValueError(
                        f"{label}: raw issued line bytes disagree with parsed receipt at rank={expected_rank}"
                    )
                calc_dig = sha256(raw_iss_lines[i].encode("utf-8")).hexdigest()
            else:
                calc_dig = sha256(json.dumps(ri, allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()
            if calc_dig != saved_dig:
                raise ValueError(
                    f"{label}: pre_reveal_sha256 mismatch at rank={expected_rank} ({calc_dig} != {saved_dig})"
                )


def _validate_past_shadow_records(
    past_records: Sequence[tuple[int, int, float]] | None,
    *,
    handoff_rank: int,
    expected_prefix_shots: dict[int, int] | None = None,
) -> list[float]:
    """Validate keyed `(rank, shot, score)` past shadow records; reject non-int keys or `rank > handoff_rank`."""
    if past_records is None:
        return []
    out: list[float] = []
    prev_rank = 0
    for j, rec in enumerate(past_records):
        if len(rec) != 3:
            raise ValueError("past_pe_shadow_records entries must be (rank, shot, score) tuples")
        rk = _require_exact_int(rec[0], field="shadow.rank", label="shadow", ctx=f"pos={j}")
        sid = _require_exact_int(rec[1], field="shadow.shot", label="shadow", ctx=f"pos={j}")
        sc = float(rec[2])
        if rk <= prev_rank:
            raise ValueError(f"Non-increasing shadow rank {rk} after {prev_rank}")
        if rk > int(handoff_rank):
            raise ValueError(f"Future shadow leakage rejected: shadow rank {rk} > handoff_rank {handoff_rank}")
        if expected_prefix_shots is not None and expected_prefix_shots.get(rk) != sid:
            raise ValueError(
                f"Shadow shot mismatch at rank={rk}: got shot={sid}, expected {expected_prefix_shots.get(rk)}"
            )
        prev_rank = rk
        if _is_valid_score(sc):
            out.append(sc)
    return out


@dataclass(frozen=True)
class CalibratedShotParams:
    """Pre-reveal locked calibration parameters for a single shot."""

    rank: int
    shot: int
    regime: str
    a: float
    b: float
    n_ref_normals: int
    score_cal: float


class CausalTailAffineCalibrator:
    """Causal upper-tail `(Q_lo, Q_hi)` affine cross-regime aligner."""

    def __init__(
        self,
        *,
        q_lo: float = 0.80,
        q_hi: float = 0.95,
        min_normals: int = 20,
        n_shrink: float = 50.0,
        max_window: int = 400,
        min_spread: float = 0.25,
        zero_shadow: bool = True,
        freeze_at_handoff: bool = False,
    ) -> None:
        self.q_lo = float(q_lo)
        self.q_hi = float(q_hi)
        self.min_normals = int(min_normals)
        self.n_shrink = float(n_shrink)
        self.max_window = int(max_window)
        self.min_spread = float(min_spread)
        self.zero_shadow = bool(zero_shadow)
        self.freeze_at_handoff = bool(freeze_at_handoff)

        self._transfer_normals: list[float] = []
        self._transfer_inv_scales: list[float] = []
        self._pe_normals: deque[float] = deque(maxlen=self.max_window)
        self._frozen_t_stats: tuple[float, float, float] | None = None

    def seed_past_pure_east_normals(self, past_scores: Sequence[float]) -> None:
        """Seed Pure-EAST reference buffer strictly from validated past (`rank <= handoff_rank`) normals."""
        if self.zero_shadow:
            raise RuntimeError("Cannot seed shadow normals when zero_shadow=True")
        for s in past_scores:
            if _is_valid_score(s):
                self._pe_normals.append(float(s))

    def _freeze_transfer_anchor(self) -> tuple[float, float, float]:
        if self._frozen_t_stats is None:
            if len(self._transfer_normals) < self.min_normals:
                raise RuntimeError(
                    f"Insufficient revealed transfer normals before handoff: {len(self._transfer_normals)}"
                )
            arr = np.asarray(self._transfer_normals, dtype=np.float64)
            q_lo_t = float(np.quantile(arr, self.q_lo))
            q_hi_t = float(np.quantile(arr, self.q_hi))
            iqr_t_ref = float(np.median(self._transfer_inv_scales)) if self._transfer_inv_scales else 1.0
            self._frozen_t_stats = (q_lo_t, q_hi_t, max(iqr_t_ref, 0.25))
        return self._frozen_t_stats

    def lock(self, *, regime: str, iqr_oof_pre_reveal: float | None = None) -> tuple[float, float, int]:
        """Lock strictly positive affine `(a, b)` BEFORE shot reveal."""
        if regime == "transfer":
            return 1.0, 0.0, len(self._transfer_normals)

        q_lo_t, q_hi_t, iqr_t_ref = self._freeze_transfer_anchor()
        span_t = max(q_hi_t - q_lo_t, self.min_spread)
        iqr_pe = (
            max(float(iqr_oof_pre_reveal), 0.50)
            if (iqr_oof_pre_reveal is not None and math.isfinite(float(iqr_oof_pre_reveal)))
            else iqr_t_ref
        )
        a_prior = max(iqr_pe / iqr_t_ref, 0.10)
        b_prior = 0.0

        n_ref = len(self._pe_normals)
        if n_ref < self.min_normals:
            return float(a_prior), float(b_prior), n_ref

        arr = np.asarray(self._pe_normals, dtype=np.float64)
        q_lo_p = float(np.quantile(arr, self.q_lo))
        q_hi_p = float(np.quantile(arr, self.q_hi))
        span_p = max(q_hi_p - q_lo_p, self.min_spread)
        a_emp = max(span_t / span_p, 0.10)
        b_emp = q_lo_t - a_emp * q_lo_p

        w = (float(n_ref) / (float(n_ref) + self.n_shrink)) if self.zero_shadow else 1.0
        a = max((1.0 - w) * a_prior + w * a_emp, 0.10)
        b = (1.0 - w) * b_prior + w * b_emp
        return float(a), float(b), n_ref

    def reveal(
        self,
        *,
        regime: str,
        is_disrupt: bool,
        score: float,
        mil_scale_pre_reveal: float | None = None,
    ) -> None:
        """Post-reveal state update (inverse scale logged from all qualifying prefix receipts)."""
        if regime == "transfer" and mil_scale_pre_reveal is not None:
            ms = float(mil_scale_pre_reveal)
            if math.isfinite(ms) and ms > 1e-6:
                self._transfer_inv_scales.append(1.0 / ms)
        if is_disrupt or (not _is_valid_score(score)):
            return
        if regime == "transfer":
            self._transfer_normals.append(float(score))
        elif not self.freeze_at_handoff:
            self._pe_normals.append(float(score))


class CausalSymmetricTailZCalibrator:
    """Symmetric, regime-free causal upper-tail Z-score `(s - Q_lo) / (Q_hi - Q_lo)`."""

    def __init__(
        self,
        *,
        q_lo: float = 0.80,
        q_hi: float = 0.95,
        min_normals: int = 20,
        n_shrink: float = 50.0,
        max_window: int = 400,
        min_spread: float = 0.25,
    ) -> None:
        self.q_lo = float(q_lo)
        self.q_hi = float(q_hi)
        self.min_normals = int(min_normals)
        self.n_shrink = float(n_shrink)
        self.max_window = int(max_window)
        self.min_spread = float(min_spread)
        self._buffers: dict[str, deque[float]] = {}
        self._transfer_inv_scales: list[float] = []
        self._frozen_t_params: tuple[float, float, float] | None = None

    def _buf(self, regime: str) -> deque[float]:
        if regime not in self._buffers:
            self._buffers[regime] = deque(maxlen=self.max_window)
        return self._buffers[regime]

    def seed_past_normals(self, regime: str, past_scores: Sequence[float]) -> None:
        buf = self._buf(regime)
        for s in past_scores:
            if _is_valid_score(s):
                buf.append(float(s))

    def lock(
        self,
        *,
        regime: str,
        iqr_oof_pre_reveal: float | None = None,
        zero_shadow_prior: bool = True,
    ) -> tuple[float, float, int]:
        buf = self._buf(regime)
        n_ref = len(buf)
        if regime == "transfer":
            if n_ref < self.min_normals:
                return 1.0, 0.0, n_ref
            arr = np.asarray(buf, dtype=np.float64)
            q_lo = float(np.quantile(arr, self.q_lo))
            q_hi = float(np.quantile(arr, self.q_hi))
            span = max(q_hi - q_lo, self.min_spread)
            return float(1.0 / span), float(-q_lo / span), n_ref

        if self._frozen_t_params is None:
            t_buf = self._buf("transfer")
            if len(t_buf) >= self.min_normals:
                t_arr = np.asarray(t_buf, dtype=np.float64)
                ql_t = float(np.quantile(t_arr, self.q_lo))
                qh_t = float(np.quantile(t_arr, self.q_hi))
                sp_t = max(qh_t - ql_t, self.min_spread)
                iqr_t = float(np.median(self._transfer_inv_scales)) if self._transfer_inv_scales else 1.0
                self._frozen_t_params = (1.0 / sp_t, -ql_t / sp_t, max(iqr_t, 0.25))
            else:
                self._frozen_t_params = (1.0, 0.0, 1.0)
        a_t, b_t, iqr_t_ref = self._frozen_t_params
        iqr_pe = (
            max(float(iqr_oof_pre_reveal), 0.50)
            if (iqr_oof_pre_reveal is not None and math.isfinite(float(iqr_oof_pre_reveal)))
            else iqr_t_ref
        )
        a_prior = max(a_t * (iqr_pe / iqr_t_ref), 0.05)
        b_prior = b_t

        if n_ref < self.min_normals:
            return float(a_prior), float(b_prior), n_ref

        arr = np.asarray(buf, dtype=np.float64)
        q_lo = float(np.quantile(arr, self.q_lo))
        q_hi = float(np.quantile(arr, self.q_hi))
        span = max(q_hi - q_lo, self.min_spread)
        a_emp = 1.0 / span
        b_emp = -q_lo / span
        w = (float(n_ref) / (float(n_ref) + self.n_shrink)) if zero_shadow_prior else 1.0
        a = max((1.0 - w) * a_prior + w * a_emp, 0.05)
        b = (1.0 - w) * b_prior + w * b_emp
        return float(a), float(b), n_ref

    def reveal(
        self,
        *,
        regime: str,
        is_disrupt: bool,
        score: float,
        mil_scale_pre_reveal: float | None = None,
    ) -> None:
        if regime == "transfer" and mil_scale_pre_reveal is not None:
            ms = float(mil_scale_pre_reveal)
            if math.isfinite(ms) and ms > 1e-6:
                self._transfer_inv_scales.append(1.0 / ms)
        if is_disrupt or (not _is_valid_score(score)):
            return
        self._buf(regime).append(float(score))


class CausalProbitECDFCalibrator:
    """Distribution-free causal Probit-ECDF with monotone linear upper-tail continuation above Q95.

    Note: Because the empirical CDF below `Q95` uses `(idx - 0.5 + frac) / (n + 1)` while the upper
    continuation anchors at `_norm_ppf(0.95)`, the mapping is monotone non-decreasing with a possible
    small upward jump at `Q95` on finite buffers (preserved as shipped for exact numerical parity).
    """

    def __init__(self, *, min_normals: int = 30, max_window: int = 400, min_spread: float = 0.25) -> None:
        self.min_normals = int(min_normals)
        self.max_window = int(max_window)
        self.min_spread = float(min_spread)
        self._buffers: dict[str, deque[float]] = {}
        self._z95 = _norm_ppf(0.95)

    def _buf(self, regime: str) -> deque[float]:
        if regime not in self._buffers:
            self._buffers[regime] = deque(maxlen=self.max_window)
        return self._buffers[regime]

    def seed_past_normals(self, regime: str, past_scores: Sequence[float]) -> None:
        buf = self._buf(regime)
        for s in past_scores:
            if _is_valid_score(s):
                buf.append(float(s))

    def transform_pre_reveal(self, *, regime: str, score: float) -> tuple[float, int]:
        if not _is_valid_score(score):
            return float(SENTINEL_SCORE), len(self._buf(regime))
        buf = self._buf(regime)
        n = len(buf)
        if n < self.min_normals:
            return float(score), n
        arr = np.sort(np.asarray(buf, dtype=np.float64))
        q95 = float(np.quantile(arr, 0.95))
        s = float(score)
        if s <= q95:
            idx = int(np.searchsorted(arr, s, side="right"))
            if idx <= 0:
                u = 0.5 / (n + 1.0)
            elif idx >= n:
                u = (n - 0.5) / (n + 1.0)
            else:
                lo_v, hi_v = float(arr[idx - 1]), float(arr[idx])
                frac = 0.0 if hi_v <= lo_v + 1e-12 else (s - lo_v) / (hi_v - lo_v)
                u = (idx - 0.5 + frac) / (n + 1.0)
            return float(_norm_ppf(min(u, 0.95))), n
        q90 = float(np.quantile(arr, 0.90))
        q98 = float(np.quantile(arr, 0.98))
        slope_den = max(q98 - q90, self.min_spread)
        return float(self._z95 + (s - q95) / slope_den), n

    def reveal(self, *, regime: str, is_disrupt: bool, score: float) -> None:
        if is_disrupt or (not _is_valid_score(score)):
            return
        self._buf(regime).append(float(score))


def _load_jsonl_gz_with_raw(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    raw_lines: list[str] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                raw_lines.append(s)
                rows.append(json.loads(s))
    return rows, raw_lines


def _paired_bootstrap_delta_pauc10(
    y: np.ndarray,
    s_ref: np.ndarray,
    s_cand: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 137,
) -> dict[str, float | None]:
    """Nominal paired class-stratified shot-bootstrap 95% CI (conditioned on fixed replayed scores)."""
    pos_i = np.flatnonzero(y)
    neg_i = np.flatnonzero(~y)
    if len(pos_i) < 2 or len(neg_i) < 2:
        return {"delta": None, "ci_lo": None, "ci_hi": None}
    pa = compute_pauc_shen(y, s_ref, max_fpr=0.10)
    pb = compute_pauc_shen(y, s_cand, max_fpr=0.10)
    if pa is None or pb is None:
        return {"delta": None, "ci_lo": None, "ci_hi": None}
    rng = np.random.default_rng(int(seed))
    deltas = np.empty(int(n_boot), dtype=np.float64)
    yy = np.concatenate([np.ones(len(pos_i), dtype=bool), np.zeros(len(neg_i), dtype=bool)])
    for bi in range(int(n_boot)):
        pi = rng.choice(pos_i, size=len(pos_i), replace=True)
        ni = rng.choice(neg_i, size=len(neg_i), replace=True)
        idx = np.concatenate([pi, ni])
        da = compute_pauc_shen(yy, s_ref[idx], max_fpr=0.10)
        db = compute_pauc_shen(yy, s_cand[idx], max_fpr=0.10)
        deltas[bi] = 0.0 if (da is None or db is None) else (db - da)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"delta": float(pb - pa), "ci_lo": float(lo), "ci_hi": float(hi)}


def _rank_metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    auc = float(roc_auc_score(y.astype(int), s))
    p10 = float(compute_pauc_shen(y, s, max_fpr=0.10) or 0.0)
    fpr, tpr, _ = roc_curve(y.astype(int), s)
    return {
        "auroc": auc,
        "pauc10_shen": p10,
        "tpr1": float(np.interp(0.01, fpr, tpr)),
        "tpr5": float(np.interp(0.05, fpr, tpr)),
        "tpr10": float(np.interp(0.10, fpr, tpr)),
    }


def _regime_from_issued(
    ri: dict[str, Any],
    handoff_rank: int,
    *,
    single_regime_transfer: bool = False,
) -> str:
    """Resolve and strictly validate active regime from pre-reveal issued receipt (`source_arm`)."""
    rank = _require_exact_int(ri.get("rank"), field="issued.rank", label="regime", ctx="issued")
    src = ri.get("source_arm")
    if single_regime_transfer:
        if src is None or str(src) == "transfer_mainline":
            return "transfer"
        raise ValueError(f"Unexpected source_arm={src!r} on single-regime transfer stream at rank={rank}")
    if not isinstance(src, str) or not src:
        raise ValueError(f"Missing or invalid source_arm={src!r} on handoff stream at rank={rank}")
    if rank <= int(handoff_rank):
        if src != "transfer_mainline":
            raise ValueError(f"Expected source_arm='transfer_mainline' at prefix rank={rank}, got {src!r}")
        return "transfer"
    if not src.startswith("pure_east"):
        raise ValueError(f"Expected pure_east* source_arm at suffix rank={rank} (> {handoff_rank}), got {src!r}")
    return "pure_east"


def apply_causal_tail_affine_stream(
    iss_rows: Sequence[dict[str, Any]],
    sco_rows: Sequence[dict[str, Any]],
    *,
    handoff_rank: int = 1900,
    score_key: str = "rank_timely_peak",
    zero_shadow: bool = True,
    freeze_at_handoff: bool = False,
    past_pe_shadow_records: Sequence[tuple[int, int, float]] | None = None,
    verify_digests: bool = False,
    raw_iss_lines: Sequence[str] | None = None,
    q_lo: float = 0.80,
    q_hi: float = 0.95,
    min_normals: int = 20,
    n_shrink: float = 50.0,
    max_window: int = 400,
) -> tuple[np.ndarray, list[CalibratedShotParams]]:
    """Run fail-closed causal `lock -> transform -> reveal` tail-affine calibration."""
    _validate_aligned_stream(
        iss_rows, sco_rows, raw_iss_lines=raw_iss_lines, verify_digests=verify_digests, label="tail_affine"
    )
    prefix_shots = {int(ri["rank"]): int(ri["shot"]) for ri in iss_rows[: int(handoff_rank)]}
    past_scores = _validate_past_shadow_records(
        past_pe_shadow_records, handoff_rank=handoff_rank, expected_prefix_shots=prefix_shots
    )

    cal = CausalTailAffineCalibrator(
        q_lo=q_lo,
        q_hi=q_hi,
        min_normals=min_normals,
        n_shrink=n_shrink,
        max_window=max_window,
        zero_shadow=zero_shadow,
        freeze_at_handoff=freeze_at_handoff,
    )
    out_scores = np.empty(len(sco_rows), dtype=np.float64)
    params: list[CalibratedShotParams] = []
    seeded = False

    single_regime_transfer = int(handoff_rank) > len(iss_rows)
    for i, (ri, rs) in enumerate(zip(iss_rows, sco_rows)):
        rank = int(ri["rank"])
        shot = int(ri["shot"])
        regime = _regime_from_issued(ri, handoff_rank, single_regime_transfer=single_regime_transfer)
        if (not zero_shadow) and (not seeded) and regime == "pure_east":
            if past_scores:
                cal.seed_past_pure_east_normals(past_scores)
            seeded = True

        a, b, n_ref = cal.lock(regime=regime, iqr_oof_pre_reveal=ri.get("iqr_oof"))
        raw_s = float(rs[score_key])
        s_cal = float(a * raw_s + b) if _is_valid_score(raw_s) else float(SENTINEL_SCORE)
        out_scores[i] = s_cal
        params.append(
            CalibratedShotParams(rank=rank, shot=shot, regime=regime, a=a, b=b, n_ref_normals=n_ref, score_cal=s_cal)
        )

        cal.reveal(
            regime=regime,
            is_disrupt=bool(rs["is_disrupt"]),
            score=raw_s,
            mil_scale_pre_reveal=ri.get("mil_scale_oof_n"),
        )
    return out_scores, params


def apply_causal_symmetric_tail_z_stream(
    iss_rows: Sequence[dict[str, Any]],
    sco_rows: Sequence[dict[str, Any]],
    *,
    handoff_rank: int = 1900,
    score_key: str = "rank_timely_peak",
    zero_shadow: bool = True,
    past_pe_shadow_records: Sequence[tuple[int, int, float]] | None = None,
    verify_digests: bool = False,
    raw_iss_lines: Sequence[str] | None = None,
    q_lo: float = 0.80,
    q_hi: float = 0.95,
    min_normals: int = 20,
    n_shrink: float = 50.0,
    max_window: int = 400,
) -> tuple[np.ndarray, list[CalibratedShotParams]]:
    """Run fail-closed symmetric causal upper-tail Z calibration on ANY arm."""
    _validate_aligned_stream(
        iss_rows, sco_rows, raw_iss_lines=raw_iss_lines, verify_digests=verify_digests, label="sym_tail_z"
    )
    prefix_shots = {int(ri["rank"]): int(ri["shot"]) for ri in iss_rows[: int(handoff_rank)]}
    past_scores = _validate_past_shadow_records(
        past_pe_shadow_records, handoff_rank=handoff_rank, expected_prefix_shots=prefix_shots
    )

    cal = CausalSymmetricTailZCalibrator(
        q_lo=q_lo,
        q_hi=q_hi,
        min_normals=min_normals,
        n_shrink=n_shrink,
        max_window=max_window,
    )
    out_scores = np.empty(len(sco_rows), dtype=np.float64)
    params: list[CalibratedShotParams] = []
    seeded = False

    single_regime_transfer = int(handoff_rank) > len(iss_rows)
    for i, (ri, rs) in enumerate(zip(iss_rows, sco_rows)):
        rank = int(ri["rank"])
        shot = int(ri["shot"])
        regime = _regime_from_issued(ri, handoff_rank, single_regime_transfer=single_regime_transfer)
        if (not zero_shadow) and (not seeded) and regime == "pure_east":
            if past_scores:
                cal.seed_past_normals("pure_east", past_scores)
            seeded = True

        a, b, n_ref = cal.lock(
            regime=regime,
            iqr_oof_pre_reveal=ri.get("iqr_oof"),
            zero_shadow_prior=zero_shadow,
        )
        raw_s = float(rs[score_key])
        s_cal = float(a * raw_s + b) if _is_valid_score(raw_s) else float(SENTINEL_SCORE)
        out_scores[i] = s_cal
        params.append(
            CalibratedShotParams(rank=rank, shot=shot, regime=regime, a=a, b=b, n_ref_normals=n_ref, score_cal=s_cal)
        )

        cal.reveal(
            regime=regime,
            is_disrupt=bool(rs["is_disrupt"]),
            score=raw_s,
            mil_scale_pre_reveal=ri.get("mil_scale_oof_n"),
        )
    return out_scores, params


def apply_causal_probit_ecdf_stream(
    iss_rows: Sequence[dict[str, Any]],
    sco_rows: Sequence[dict[str, Any]],
    *,
    handoff_rank: int = 1900,
    score_key: str = "rank_timely_peak",
    past_pe_shadow_records: Sequence[tuple[int, int, float]] | None = None,
    verify_digests: bool = False,
    raw_iss_lines: Sequence[str] | None = None,
    min_normals: int = 30,
    max_window: int = 400,
) -> np.ndarray:
    """Run fail-closed causal Probit-ECDF + monotone linear upper-tail calibration."""
    _validate_aligned_stream(
        iss_rows, sco_rows, raw_iss_lines=raw_iss_lines, verify_digests=verify_digests, label="probit_ecdf"
    )
    prefix_shots = {int(ri["rank"]): int(ri["shot"]) for ri in iss_rows[: int(handoff_rank)]}
    past_scores = _validate_past_shadow_records(
        past_pe_shadow_records, handoff_rank=handoff_rank, expected_prefix_shots=prefix_shots
    )

    cal = CausalProbitECDFCalibrator(min_normals=min_normals, max_window=max_window)
    out_scores = np.empty(len(sco_rows), dtype=np.float64)
    seeded = False
    single_regime_transfer = int(handoff_rank) > len(iss_rows)
    for i, (ri, rs) in enumerate(zip(iss_rows, sco_rows)):
        regime = _regime_from_issued(ri, handoff_rank, single_regime_transfer=single_regime_transfer)
        if (not seeded) and regime == "pure_east" and past_scores:
            cal.seed_past_normals("pure_east", past_scores)
            seeded = True
        raw_s = float(rs[score_key])
        s_cal, _ = cal.transform_pre_reveal(regime=regime, score=raw_s)
        out_scores[i] = s_cal
        cal.reveal(regime=regime, is_disrupt=bool(rs["is_disrupt"]), score=raw_s)
    return out_scores


def verify_per_step_trace_equivariance(
    trace_npz_path: Path,
    sco_rows: Sequence[dict[str, Any]],
    params: Sequence[CalibratedShotParams],
    *,
    deadline_ms: float = 30.0,
    iss_rows: Sequence[dict[str, Any]] | None = None,
    issued_path: Path | None = None,
    scored_path: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed per-step `verify_trace.npz` affine equivariance check under post-reveal timely mask.

    Runs full trace authentication (`verify_trace_full`) whenever `issued_path` & `scored_path` are
    supplied, and always enforces offset geometry, whole-array finiteness, strictly increasing `t_grid`,
    optional receipt hash authentication (`iss_rows`), and non-zero valid coverage before checking
    per-step affine equivariance.
    """
    from adaptive_transfer.protocol_eval import eligible_mask

    n_total = len(sco_rows)
    if issued_path is not None and scored_path is not None:
        verify_trace_full(trace_npz_path, issued_path, scored_path, expected_total_shots=n_total)

    exp_ranks = expected_verify_trace_ranks(n_total)
    by_rank_sco = {int(r["rank"]): r for r in sco_rows}
    by_rank_par = {int(p.rank): p for p in params}
    by_rank_iss = {int(r["rank"]): r for r in iss_rows} if iss_rows is not None else None
    max_err = 0.0
    checked = 0
    expected_valid = 0
    with np.load(trace_npz_path, allow_pickle=False) as z:
        ranks = z["ranks"].astype(np.int64)
        shots = z["shot_ids"].astype(np.int64)
        offs = z["offsets"].astype(np.int64)
        t_all = z["t_grid"].astype(np.float64)
        rk_all = z["rank_logit"].astype(np.float64)
        tot_all = z["total_logit"].astype(np.float64) if "total_logit" in z.files else None
        if ranks.tolist() != exp_ranks:
            raise RuntimeError(f"verify_trace rank schedule mismatch: got {len(ranks)}, expected {len(exp_ranks)}")
        if len(offs) != len(ranks) + 1 or int(offs[0]) != 0 or bool(np.any(np.diff(offs) < 0)):
            raise RuntimeError("verify_trace offsets are not monotonic starting at 0")
        total_len = int(offs[-1])
        if len(t_all) != total_len or len(rk_all) != total_len or (tot_all is not None and len(tot_all) != total_len):
            raise RuntimeError(
                f"verify_trace array length mismatch: offs[-1]={total_len}, t={len(t_all)}, rk={len(rk_all)}"
            )
        if not (
            np.all(np.isfinite(t_all))
            and np.all(np.isfinite(rk_all))
            and (tot_all is None or np.all(np.isfinite(tot_all)))
        ):
            raise RuntimeError("verify_trace contains non-finite values in t_grid/rank_logit/total_logit")
        for i, rk_val in enumerate(ranks.tolist()):
            lo, hi = int(offs[i]), int(offs[i + 1])
            rs = by_rank_sco[rk_val]
            par = by_rank_par[rk_val]
            if int(shots[i]) != int(rs["shot"]) or int(shots[i]) != int(par.shot):
                raise RuntimeError(f"verify_trace shot mismatch at rank={rk_val}")
            t_g = t_all[lo:hi]
            rk_g = rk_all[lo:hi]
            if len(t_g) >= 2 and bool(np.any(np.diff(t_g) <= 0.0)):
                raise RuntimeError(f"verify_trace non-increasing t_grid at rank={rk_val}")
            if by_rank_iss is not None:
                ri = by_rank_iss[rk_val]
                if "n_grid_steps" in ri and int(ri["n_grid_steps"]) != (hi - lo):
                    raise RuntimeError(f"verify_trace n_grid_steps mismatch at rank={rk_val}")
                if "rank_scores_sha256" in ri:
                    h_rk = sha256(rk_g.tobytes()).hexdigest()[:16]
                    if h_rk != ri["rank_scores_sha256"]:
                        raise RuntimeError(f"verify_trace rank_scores_sha256 mismatch at rank={rk_val}")
                if tot_all is not None and "scores_sha256" in ri:
                    h_tot = sha256(tot_all[lo:hi].tobytes()).hexdigest()[:16]
                    if h_tot != ri["scores_sha256"]:
                        raise RuntimeError(f"verify_trace scores_sha256 mismatch at rank={rk_val}")
            if not _is_valid_score(float(rs["rank_timely_peak"])):
                continue
            expected_valid += 1
            dt = float(rs["down_time"]) if (bool(rs["is_disrupt"]) and rs.get("down_time") is not None) else None
            elig = eligible_mask(t_g, dt, deadline_ms=deadline_ms)
            if len(elig) == 0 or not np.any(elig):
                raise RuntimeError(f"Empty eligible window on valid traced shot rank={rk_val}")
            rk_cal_stream = par.a * rk_g + par.b
            peak_from_stream = float(np.max(_two_step_envelope(rk_cal_stream)[elig]))
            err = abs(peak_from_stream - par.score_cal)
            if not math.isfinite(err):
                raise RuntimeError(f"Non-finite equivariance residual at rank={rk_val}")
            max_err = max(max_err, err)
            checked += 1
    if expected_valid == 0 or checked != expected_valid:
        raise RuntimeError(f"Incomplete trace equivariance coverage: checked={checked}/{expected_valid}")
    if max_err > 1e-11:
        raise RuntimeError(f"Per-step verify_trace equivariance failed: max_err={max_err}")
    return {
        "verified": True,
        "n_traced_shots_checked": checked,
        "expected_valid_traced_shots": expected_valid,
        "max_abs_err": float(max_err),
    }


def _compute_frozen_transfer_sensitivity(
    t_iss: Sequence[dict[str, Any]],
    t_sco: Sequence[dict[str, Any]],
    handoff_rank: int,
) -> tuple[np.ndarray, float]:
    """Counterfactual sensitivity: freeze Transfer's own suffix denominator at `D_T` from `ranks 1..handoff_rank`."""
    inv_scales = [
        1.0 / float(ri["mil_scale_oof_n"])
        for ri in t_iss[: int(handoff_rank)]
        if ri.get("mil_scale_oof_n") is not None
        and math.isfinite(float(ri["mil_scale_oof_n"]))
        and float(ri["mil_scale_oof_n"]) > 1e-6
    ]
    d_t = max(float(np.median(inv_scales)) if inv_scales else 1.0, 0.25)
    out = np.empty(len(t_sco), dtype=np.float64)
    for i, (ri, rs) in enumerate(zip(t_iss, t_sco)):
        if i < int(handoff_rank):
            out[i] = float(rs["rank_timely_peak"])
        else:
            tpk = float(rs["timely_peak"])
            thr = ri.get("threshold")
            if _is_valid_score(tpk) and thr is not None and math.isfinite(float(thr)):
                out[i] = (tpk - float(thr)) / d_t
            else:
                out[i] = float(SENTINEL_SCORE)
    return out, d_t


def evaluate_phase_b_causal_calibration(
    *,
    transfer_run_dir: Path,
    phase_b_run_dir: Path,
    handoff_rank: int = 1900,
    t0: int = 100,
    n_boot: int = 2000,
    seed: int = 137,
) -> dict[str, Any]:
    """Evaluate all exploratory causal cross-regime calibrators on a completed Phase B run."""
    h_iss_p = phase_b_run_dir / "arm_H_1900_t6pid/S2_ext2593_issued.jsonl.gz"
    h_sco_p = phase_b_run_dir / "arm_H_1900_t6pid/S2_ext2593_scored.jsonl.gz"
    t_iss, t_iss_raw = _load_jsonl_gz_with_raw(transfer_run_dir / "S2_ext2593_issued.jsonl.gz")
    t_sco, _ = _load_jsonl_gz_with_raw(transfer_run_dir / "S2_ext2593_scored.jsonl.gz")
    h_iss, h_iss_raw = _load_jsonl_gz_with_raw(h_iss_p)
    h_sco, _ = _load_jsonl_gz_with_raw(h_sco_p)
    a_iss, a_iss_raw = _load_jsonl_gz_with_raw(phase_b_run_dir / "arm_A_pure_east_t6pid/S2_ext2593_issued.jsonl.gz")
    a_sco, _ = _load_jsonl_gz_with_raw(phase_b_run_dir / "arm_A_pure_east_t6pid/S2_ext2593_scored.jsonl.gz")

    _validate_aligned_stream(t_iss, t_sco, raw_iss_lines=t_iss_raw, verify_digests=True, label="transfer")
    _validate_aligned_stream(h_iss, h_sco, raw_iss_lines=h_iss_raw, verify_digests=True, label="H_1900_t6pid")
    _validate_aligned_stream(a_iss, a_sco, raw_iss_lines=a_iss_raw, verify_digests=True, label="A_pure_east_t6pid")

    # Cross-arm equal-length and exact (rank, shot, is_disrupt, down_time) identity parity across T / H / A
    if not (len(t_sco) == len(h_sco) == len(a_sco)):
        raise RuntimeError(
            f"Cross-arm length mismatch: T={len(t_sco)}, H={len(h_sco)}, A={len(a_sco)}"
        )
    for i in range(len(t_sco)):
        if (
            int(t_sco[i]["shot"]) != int(h_sco[i]["shot"])
            or int(t_sco[i]["shot"]) != int(a_sco[i]["shot"])
            or bool(t_sco[i]["is_disrupt"]) != bool(h_sco[i]["is_disrupt"])
            or bool(t_sco[i]["is_disrupt"]) != bool(a_sco[i]["is_disrupt"])
            or t_sco[i].get("down_time") != h_sco[i].get("down_time")
            or t_sco[i].get("down_time") != a_sco[i].get("down_time")
        ):
            raise RuntimeError(f"Cross-arm roster/outcome/deadline mismatch at rank={i + 1}")

    y = np.array([bool(r["is_disrupt"]) for r in t_sco], dtype=bool)
    past_pe_records: list[tuple[int, int, float]] = [
        (int(r["rank"]), int(r["shot"]), float(r["rank_timely_peak"]))
        for r in a_sco[t0:handoff_rank]
        if (not bool(r["is_disrupt"])) and _is_valid_score(float(r["rank_timely_peak"]))
    ]

    t_rk_orig = np.array([float(r["rank_timely_peak"]) for r in t_sco], dtype=np.float64)
    h_rk_orig = np.array([float(r["rank_timely_peak"]) for r in h_sco], dtype=np.float64)
    t_mg_orig = np.array([float(r["margin_peak"]) for r in t_sco], dtype=np.float64)
    h_mg_orig = np.array([float(r["margin_peak"]) for r in h_sco], dtype=np.float64)
    t_frozen_dt, d_t_val = _compute_frozen_transfer_sensitivity(t_iss, t_sco, handoff_rank)

    trace_p = phase_b_run_dir / "arm_H_1900_t6pid/S2_ext2593_verify_trace.npz"

    h_c1_self, p_c1_self = apply_causal_tail_affine_stream(
        h_iss, h_sco, handoff_rank=handoff_rank, zero_shadow=True, raw_iss_lines=h_iss_raw, verify_digests=True
    )
    vt_c1_self = verify_per_step_trace_equivariance(
        trace_p, h_sco, p_c1_self, iss_rows=h_iss, issued_path=h_iss_p, scored_path=h_sco_p
    )

    h_c1_frozen_self, p_c1_frozen_self = apply_causal_tail_affine_stream(
        h_iss,
        h_sco,
        handoff_rank=handoff_rank,
        zero_shadow=True,
        freeze_at_handoff=True,
        raw_iss_lines=h_iss_raw,
        verify_digests=True,
    )
    vt_c1_frozen_self = verify_per_step_trace_equivariance(
        trace_p, h_sco, p_c1_frozen_self, iss_rows=h_iss, issued_path=h_iss_p, scored_path=h_sco_p
    )

    h_c1_past, p_c1_past = apply_causal_tail_affine_stream(
        h_iss,
        h_sco,
        handoff_rank=handoff_rank,
        zero_shadow=False,
        past_pe_shadow_records=past_pe_records,
        raw_iss_lines=h_iss_raw,
        verify_digests=True,
    )
    vt_c1_past = verify_per_step_trace_equivariance(
        trace_p, h_sco, p_c1_past, iss_rows=h_iss, issued_path=h_iss_p, scored_path=h_sco_p
    )

    h_c1_frozen_past, p_c1_frozen_past = apply_causal_tail_affine_stream(
        h_iss,
        h_sco,
        handoff_rank=handoff_rank,
        zero_shadow=False,
        freeze_at_handoff=True,
        past_pe_shadow_records=past_pe_records,
        raw_iss_lines=h_iss_raw,
        verify_digests=True,
    )
    vt_c1_frozen_past = verify_per_step_trace_equivariance(
        trace_p, h_sco, p_c1_frozen_past, iss_rows=h_iss, issued_path=h_iss_p, scored_path=h_sco_p
    )

    t_c2_sym, _ = apply_causal_symmetric_tail_z_stream(
        t_iss, t_sco, handoff_rank=len(t_sco) + 1, zero_shadow=True, raw_iss_lines=t_iss_raw, verify_digests=True
    )
    h_c2_self, p_c2_self = apply_causal_symmetric_tail_z_stream(
        h_iss, h_sco, handoff_rank=handoff_rank, zero_shadow=True, raw_iss_lines=h_iss_raw, verify_digests=True
    )
    h_c2_past, _ = apply_causal_symmetric_tail_z_stream(
        h_iss,
        h_sco,
        handoff_rank=handoff_rank,
        zero_shadow=False,
        past_pe_shadow_records=past_pe_records,
        raw_iss_lines=h_iss_raw,
        verify_digests=True,
    )
    vt_c2_self = verify_per_step_trace_equivariance(
        trace_p, h_sco, p_c2_self, iss_rows=h_iss, issued_path=h_iss_p, scored_path=h_sco_p
    )

    t_c3_ecdf = apply_causal_probit_ecdf_stream(
        t_iss, t_sco, handoff_rank=len(t_sco) + 1, raw_iss_lines=t_iss_raw, verify_digests=True
    )
    h_c3_ecdf_past = apply_causal_probit_ecdf_stream(
        h_iss,
        h_sco,
        handoff_rank=handoff_rank,
        past_pe_shadow_records=past_pe_records,
        raw_iss_lines=h_iss_raw,
        verify_digests=True,
    )

    windows = {
        "full_stream": slice(0, len(y)),
        "post_cold": slice(t0, len(y)),
        "post_handoff": slice(handoff_rank, len(y)),
    }

    series_map: dict[str, tuple[np.ndarray, np.ndarray, str]] = {
        "uncalibrated_rank_timely_peak": (t_rk_orig, h_rk_orig, "Uncalibrated baseline (`rank_timely_peak`)"),
        "uncalibrated_margin_peak": (t_mg_orig, h_mg_orig, "Uncalibrated `margin_peak` (T6 state-machine margin series)"),
        "C1_frozen_margin_prior_self": (
            t_rk_orig,
            h_c1_frozen_self,
            "Zero-shadow causal rescaling onto frozen prefix Transfer denominator `D_T`",
        ),
        "C1_tail_affine_self": (t_rk_orig, h_c1_self, "Zero-shadow rolling causal `(Q80, Q95)` affine"),
        "C1_frozen_at_handoff_past": (
            t_rk_orig,
            h_c1_frozen_past,
            "Past-anchored (`<=1900`) `(Q80, Q95)` affine frozen once at handoff",
        ),
        "C1_tail_affine_past_anchored": (t_rk_orig, h_c1_past, "Past-anchored (`<=1900`) rolling `(Q80, Q95)` affine"),
        "C2_symmetric_tail_z_self": (t_c2_sym, h_c2_self, "Symmetric causal `(Q80, Q95)` Z (zero-shadow)"),
        "C2_symmetric_tail_z_past": (t_c2_sym, h_c2_past, "Symmetric causal `(Q80, Q95)` Z (past-anchored)"),
        "C3_symmetric_probit_ecdf_past": (t_c3_ecdf, h_c3_ecdf_past, "Symmetric causal Probit-ECDF + tail continuation"),
    }

    results: dict[str, Any] = {}
    for name, (s_t, s_h, desc) in series_map.items():
        w_res: dict[str, Any] = {"description": desc}
        for wk, sl in windows.items():
            yw = y[sl]
            mt = _rank_metrics(yw, s_t[sl])
            mh = _rank_metrics(yw, s_h[sl])
            boot_vs_matched_t = _paired_bootstrap_delta_pauc10(yw, s_t[sl], s_h[sl], n_boot=n_boot, seed=seed)
            boot_vs_orig_t = _paired_bootstrap_delta_pauc10(yw, t_rk_orig[sl], s_h[sl], n_boot=n_boot, seed=seed)
            w_res[wk] = {
                "T_matched": mt,
                "H_1900_t6pid": mh,
                "delta_vs_matched_T_pauc10": boot_vs_matched_t,
                "delta_vs_orig_T_rank_pauc10": boot_vs_orig_t,
            }
        results[name] = w_res

    # Sensitivity: compare C1_frozen_margin_prior_self against T with the SAME frozen denominator D_T
    frozen_t_sensitivity: dict[str, Any] = {"D_T": d_t_val}
    for wk, sl in windows.items():
        yw = y[sl]
        frozen_t_sensitivity[wk] = {
            "T_frozen_D_T": _rank_metrics(yw, t_frozen_dt[sl]),
            "delta_C1_vs_T_frozen_D_T": _paired_bootstrap_delta_pauc10(
                yw, t_frozen_dt[sl], h_c1_frozen_self[sl], n_boot=n_boot, seed=seed
            ),
        }

    return {
        "phase_b_run_dir": str(phase_b_run_dir.resolve()),
        "transfer_run_dir": str(transfer_run_dir.resolve()),
        "handoff_rank": int(handoff_rank),
        "n_total": len(y),
        "n_past_pe_shadow_normals": len(past_pe_records),
        "bootstrap_config": {
            "n_boot": int(n_boot),
            "seed": int(seed),
            "kind": "nominal_paired_class_stratified_shot_bootstrap",
        },
        "calibration_code_sha256": compute_calibration_code_sha256(),
        "verify_trace_equivariance": {
            "C1_frozen_margin_prior_self": vt_c1_frozen_self,
            "C1_tail_affine_self": vt_c1_self,
            "C1_frozen_at_handoff_past": vt_c1_frozen_past,
            "C1_tail_affine_past_anchored": vt_c1_past,
            "C2_symmetric_tail_z_self": vt_c2_self,
        },
        "frozen_transfer_denominator_sensitivity": frozen_t_sensitivity,
        "methods": results,
    }


def _write_markdown(summary: dict[str, Any], out_md: Path) -> None:
    bc = summary["bootstrap_config"]
    fs = summary["frozen_transfer_denominator_sensitivity"]
    lines = [
        "# Exploratory Causal Cross-Regime Score Calibration Report",
        "",
        f"- Phase B run: `{Path(summary['phase_b_run_dir']).name}`",
        f"- Transfer baseline: `{Path(summary['transfer_run_dir']).name}` (`N={summary['n_total']}`, boundary 0-based=`{summary['handoff_rank']}`, fixed before Phase B and selected retrospectively on `S2_ext2593`)",
        f"- Evaluation contract: causal per-step rescaling evaluated with a post-reveal timely peak mask; sampled `verify_trace.npz` affine equivariance max error = `{max(v['max_abs_err'] for v in summary['verify_trace_equivariance'].values()):.2e}` (`verified=True`)",
        f"- Bootstrap: nominal paired class-stratified shot-bootstrap (`n_boot={bc['n_boot']}`, `seed={bc['seed']}`), conditioning on fixed models, boundary, and calibration history; `calibration_code_sha256={summary['calibration_code_sha256'][:12]}`",
        (
            f"- Frozen-Transfer denominator sensitivity (`D_T={fs['D_T']:.6f}` applied identically to T suffix): "
            f"Full `Δ(C1 − T_frozen) = {fs['full_stream']['delta_C1_vs_T_frozen_D_T']['delta']:+.5f}` "
            f"`[{fs['full_stream']['delta_C1_vs_T_frozen_D_T']['ci_lo']:+.5f}, {fs['full_stream']['delta_C1_vs_T_frozen_D_T']['ci_hi']:+.5f}]`; "
            f"Suffix `Δ = {fs['post_handoff']['delta_C1_vs_T_frozen_D_T']['delta']:+.5f}` "
            f"`[{fs['post_handoff']['delta_C1_vs_T_frozen_D_T']['ci_lo']:+.5f}, {fs['post_handoff']['delta_C1_vs_T_frozen_D_T']['ci_hi']:+.5f}]`"
        ),
        "",
    ]
    for wk, title in (
        ("full_stream", "1. Full Stream (`[0, 2593)`)"),
        ("post_handoff", "2. Post-Handoff (`[1900, 2593)`)"),
    ):
        lines.extend(
            [
                f"## {title}",
                "",
                "| Method | T AUROC | T pAUC10 | H AUROC | **H pAUC10** | `Δ(H − T_matched)` [95% CI] | `Δ(H − T_orig_rank)` [95% CI] |",
                "|---|---:|---:|---:|---:|---|---|",
            ]
        )
        for mname, mdata in summary["methods"].items():
            w = mdata[wk]
            tm, hm = w["T_matched"], w["H_1900_t6pid"]
            dm = w["delta_vs_matched_T_pauc10"]
            do = w["delta_vs_orig_T_rank_pauc10"]
            lines.append(
                f"| `{mname}` | {tm['auroc']:.4f} | {tm['pauc10_shen']:.5f} | {hm['auroc']:.4f} | **{hm['pauc10_shen']:.5f}** | "
                f"`{dm['delta']:+.5f}` `[{dm['ci_lo']:+.5f}, {dm['ci_hi']:+.5f}]` | "
                f"`{do['delta']:+.5f}` `[{do['ci_lo']:+.5f}, {do['ci_hi']:+.5f}]` |"
            )
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Exploratory causal cross-regime score calibration for Phase B handoff")
    p.add_argument(
        "--transfer-run-dir",
        type=str,
        default=str(DEFAULT_V11_OUT_ROOT / "phase_a2_3seed/s2_v5_seed137"),
    )
    p.add_argument("--phase-b-run-dir", type=str, required=True)
    p.add_argument("--handoff-rank", type=int, default=1900)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=137)
    args = p.parse_args()

    pb_dir = Path(args.phase_b_run_dir)
    res = evaluate_phase_b_causal_calibration(
        transfer_run_dir=Path(args.transfer_run_dir),
        phase_b_run_dir=pb_dir,
        handoff_rank=int(args.handoff_rank),
        n_boot=int(args.n_boot),
        seed=int(args.seed),
    )
    save_json(pb_dir / "causal_calibration_summary.json", res)
    _write_markdown(res, pb_dir / "CAUSAL_CALIBRATION_REPORT.md")
    print(f"Saved causal calibration report to {pb_dir / 'CAUSAL_CALIBRATION_REPORT.md'}")


if __name__ == "__main__":
    main()

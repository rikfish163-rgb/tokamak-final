"""Zero-Leakage Bidirectional Reverse-Transfer Benchmark (`EAST -> J-TEXT`, 1,733 chronological shots).

Evaluates Pure Transformer `PhysTT-WM` 2x2 factorial (`M0_frozen`, `M1_intra_wm_ttt_only`,
`M2_inter_only`, `M3_full_wm_dual`) head-to-head against comparable chronological Tree SOTA
baselines (`PhysTree_GBDT`, `DPRF_Rea2019`, `SCORAL_DART_Shen2026`) under the exact same
zero-leakage protocol:

  1. Source training (EAST ONLY, 0 J-TEXT shots):
     - Chronological EAST `S2_ext2593` split into first 80% train (2,074 shots) / last 20% val
       (519 shots).
     - `PhysicsSourceScales` fitted strictly on EAST train (`strict_jtext=False, source_device="EAST"`).
     - `jtext_normal_rampdown_excl_ms=0.0` so EAST normal discharges are never trimmed by the
       J-TEXT rampdown rule.
     - Zero J-TEXT shots touch scale fitting, model weights, horizon/stride selection, or source
       threshold calibration.
  2. Target deployment (1,733 chronological J-TEXT shots, 0 upfront J-TEXT shots):
     - Strict J-TEXT timely acceptance deadline: `deadline_ms = 10.0` (`Decimal('0.010')`),
       strict `>` (`Decimal(down_time) - Decimal(alarm_time) > Decimal('0.010')`).
     - Short-pulse J-TEXT WM-TTT chunking derived strictly from physical pulse-duration ratio
       (`~1/8` vs EAST: `ttt_chunk_steps=12` = 60 ms, `ttt_update_every_n_chunks=1`,
       `ttt_max_updates=20`), with byte-exact `max_reset_err == 0.0` verified on every shot.
     - Identical EAST-scaled `phys65` feature cache (`H=20 ms, stride=5 ms`) and `T6` PID policy.
     - SHA-256 `predict -> seal -> reveal -> update` ledgers (`issued.jsonl.gz` + `scored.jsonl.gz`)
       with 0 forbidden pre-reveal keys and optional Raw-HDF5 exact `Decimal('0.010')` verification.
  3. Reported cohorts & metrics:
     - Full 1,733 chronological J-TEXT stream (`378D / 1,355N`), `Cold-50`, `Cold-100`, and
       `TEST220` (`splits/test.txt`).
     - `OpTPR (>10ms)`, `FPR`, `TSS = OpTPR - FPR`, `AUROC`, `pAUC10`, `TPR@5% FPR`, `MedLead`.

CLI stages:
  `--stage cache|train_source|run_wm|run_baselines|all`
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import argparse
import gc
import gzip
import inspect
import json
import math
import resource
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

try:
    import lightgbm as lgb

    HAS_LGBM = True
except ImportError:  # pragma: no cover
    lgb = None
    HAS_LGBM = False

_torch_thr = int(os.environ.get("PHYSTT_TORCH_THREADS", "2"))
if _torch_thr > 0:
    torch.set_num_threads(_torch_thr)

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from adaptive_transfer.data_io import (
    ShotOutcome,
    ShotSignals,
    load_east_splits,
    load_jtext_splits,
    read_outcome,
    read_signals,
)
from adaptive_transfer.protocol_eval import (
    SENTINEL_SCORE,
    classify_alarm,
    eligible_mask,
    verify_sealed_ledger,
    write_sealed_ledger,
)
from adaptive_transfer.source_models import FLSOnsetDetector, SCoralAligner
from phys_sota.engine import _two_step_envelope, evaluate_stream_sota
from phys_sota.phys_transformer_wm import (
    WM_ABLATION_MODES,
    PhysTTWMConfig,
    PhysTTWMModel,
    PhysTTWMRiskOutput,
    WorldModelIntraTTT,
    train_phystt_wm_source,
)
from phys_sota.physics_features import (
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
    PhysicsSourceScales,
    TokamakSpec,
    fit_source_scales,
    get_tokamak_spec,
)
from phys_sota.physics_theorems import (
    CACHE_VERSION_V5,
    MONOTONE_CONSTRAINTS_V5,
    N_FEATURES_V5,
    PhysV5ShotData,
    extract_phys65_v5,
)
from phys_sota.published_baselines import causal_hysteresis_score
from phys_sota.run_wm_s2_study import (
    Residual23AttributionTracker,
    _assert_no_forbidden_issued_keys,
    _compute_pathway_attribution_at_idx,
    _eval_jtext_split,
    _filter_valid_wm_overrides,
    _pack_phys65_bundle,
    _pack_wm_bundle,
    file_sha256,
    save_json,
)
from phys_sota.thresholds_multi import (
    BaseThresholdPolicy,
    ThresholdConfig,
    causal_ewma_1d,
    make_threshold_policy,
)
from phys_sota.world_model_targets import WorldModelTargetCache, WorldModelTargets

# ---------------------------------------------------------------------------
# Protocol Constants & Paths
# ---------------------------------------------------------------------------

SOURCE_DEVICE: str = "EAST"
TARGET_DEVICE: str = "J-TEXT"
SOURCE_DEADLINE_MS: float = 30.0
TARGET_DEADLINE_MS: float = 10.0
TARGET_DEADLINE_DEC: Decimal = Decimal("0.010")
TARGET_NEAR_UPPER_MS: float = 3000.0

DEFAULT_HORIZON_MS: int = 20
DEFAULT_STRIDE: int = 5
DEFAULT_SEED: int = 137
EAST_TRAIN_FRAC: float = 0.80

EXPECTED_EAST_S2_TOTAL: int = 2593
EXPECTED_JTEXT_TOTAL: int = 1733
EXPECTED_JTEXT_D: int = 378
EXPECTED_JTEXT_N: int = 1355

NATURE_SUPP_DIR: Path = (_THIS_DIR / "results_nature_supp").resolve()
DEFAULT_CACHE_DIR: Path = (NATURE_SUPP_DIR / "east_to_jtext_cache").resolve()
DEFAULT_RESULTS_DIR: Path = (NATURE_SUPP_DIR / "east_to_jtext_results").resolve()
V8_COMPACT_CACHE_DIR: Path = (_THIS_DIR / "results_transformer_v8_wm" / "compact_cache").resolve()

WM_MODES: tuple[str, ...] = tuple(WM_ABLATION_MODES)
BASELINE_ARMS: tuple[str, ...] = (
    "PhysTree_GBDT",
    "DPRF_Rea2019",
    "SCORAL_DART_Shen2026",
)

# Derived strictly from physical pulse-duration ratio (~1/8 vs EAST: J-TEXT p50=70 steps vs EAST p50=1000)
JTEXT_SHORT_PULSE_TTT_OVERRIDES: dict[str, Any] = {
    "ttt_chunk_steps": 12,          # 60 ms at stride=5 ms
    "ttt_update_every_n_chunks": 1,
    "ttt_max_updates": 20,
}

JTEXT_T6_DEFAULTS: dict[str, Any] = {
    "policy_name": "T6_smooth_oof_logit_pid",
    "deadline_ms": TARGET_DEADLINE_MS,
    "alpha_target": 0.158,
    "alpha_ceiling": 0.182,
    "ewma_tau_ms": 0.0,
    "use_regime_bands": False,
}


# ---------------------------------------------------------------------------
# Pure Helpers: Splits, Exact Decimal Timely Gate, Telemetry & Formatting
# ---------------------------------------------------------------------------


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _vram_peak_mb() -> float:
    if torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    return 0.0


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _fmt_pct(v: float | None) -> str:
    return "  n/a " if v is None else f"{100.0 * float(v):5.2f}%"


def _fmt_f4(v: float | None) -> str:
    return "  n/a " if v is None else f"{float(v):.4f}"


def split_east_chronological_80_20(
    east_s2_ids: Sequence[int],
    *,
    train_frac: float = EAST_TRAIN_FRAC,
) -> tuple[list[int], list[int]]:
    """Split chronological EAST `S2_ext2593` into disjoint first-80% train and last-20% val."""
    if not (0.0 < float(train_frac) < 1.0):
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")
    ordered = sorted(int(s) for s in east_s2_ids)
    if len(ordered) != len(set(ordered)):
        raise ValueError("Duplicate shot IDs in EAST S2 roster")
    if len(ordered) < 2:
        raise ValueError(f"Need >= 2 EAST shots for train/val split, got {len(ordered)}")
    n_train = max(1, min(len(ordered) - 1, int(len(ordered) * float(train_frac))))
    east_train = ordered[:n_train]
    east_val = ordered[n_train:]
    if east_train[-1] >= east_val[0]:
        raise ValueError("Chronological split invariant violated: max(train) >= min(val)")
    return east_train, east_val


def load_east_source_splits(*, data_root: Path | None = None) -> tuple[list[int], list[int]]:
    """Load chronological EAST `S2_ext2593` train (first 80%, 2,074) and val (last 20%, 519)."""
    s2_ids = load_east_splits(data_root=data_root)["S2_ext2593"]
    return split_east_chronological_80_20(s2_ids, train_frac=EAST_TRAIN_FRAC)


def load_jtext_target_roster() -> tuple[list[int], list[int]]:
    """Load all 1,733 J-TEXT shots in chronological order + canonical `splits/test.txt` TEST220."""
    jt = load_jtext_splits()
    all_jt = sorted(int(s) for k in ("train", "val", "test") for s in jt[k])
    test220 = sorted(int(s) for s in jt["test"])
    return all_jt, test220


def is_timely_jtext_exact(
    alarm_time: float | None,
    down_time: float | None,
    *,
    deadline_ms: float = TARGET_DEADLINE_MS,
) -> bool:
    """Exact Decimal strict-greater timely check: `Decimal(down) - Decimal(alarm) > Decimal('0.010')`."""
    if alarm_time is None or down_time is None:
        return False
    a_f = float(alarm_time)
    d_f = float(down_time)
    if not (math.isfinite(a_f) and math.isfinite(d_f)):
        return False
    lead_s = Decimal(str(d_f)) - Decimal(str(a_f))
    cutoff_s = (
        TARGET_DEADLINE_DEC
        if abs(float(deadline_ms) - TARGET_DEADLINE_MS) < 1e-12
        else (Decimal(str(float(deadline_ms))) / Decimal(1000))
    )
    return bool(lead_s > cutoff_s)


def make_east_source_wm_config(
    *,
    horizon_ms: int = DEFAULT_HORIZON_MS,
    stride: int = DEFAULT_STRIDE,
    seed: int = DEFAULT_SEED,
    device: str = "auto",
    overrides: Mapping[str, Any] | None = None,
) -> PhysTTWMConfig:
    """Build EAST-source Stage-A config with `jtext_normal_rampdown_excl_ms=0.0` and `>30ms`."""
    ov = _filter_valid_wm_overrides(dict(overrides or {}))
    ov["horizon_ms"] = int(horizon_ms)
    ov["stride"] = int(stride)
    ov["deadline_ms"] = float(SOURCE_DEADLINE_MS)
    ov["jtext_normal_rampdown_excl_ms"] = 0.0
    ov["device"] = str(device)
    ov["seed"] = int(seed)
    return PhysTTWMConfig(**ov)


def make_jtext_target_wm_overrides(
    *,
    horizon_ms: int = DEFAULT_HORIZON_MS,
    stride: int = DEFAULT_STRIDE,
    seed: int = DEFAULT_SEED,
    device: str = "auto",
    extra_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build J-TEXT target deployment overrides (`>10 ms`, short-pulse WM-TTT `chunk=12`)."""
    ov: dict[str, Any] = {
        "horizon_ms": int(horizon_ms),
        "stride": int(stride),
        "deadline_ms": float(TARGET_DEADLINE_MS),
        "jtext_normal_rampdown_excl_ms": 0.0,
        "device": str(device),
        "seed": int(seed),
        **JTEXT_SHORT_PULSE_TTT_OVERRIDES,
    }
    if extra_overrides:
        ov.update(_filter_valid_wm_overrides(dict(extra_overrides)))
    return ov


def verify_sealed_ledger_jtext(
    issued_path: Path,
    scored_path: Path,
    *,
    verify_against_raw_hdf5: bool = False,
    deadline_ms: float = TARGET_DEADLINE_MS,
    near_upper_ms: float = TARGET_NEAR_UPPER_MS,
    expected_n_shots: int | None = None,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 1:1 receipt linkage, 0 forbidden keys, and exact `Decimal('0.010')` parity."""
    ok_crypto = bool(verify_sealed_ledger(issued_path, scored_path))
    n_rows = 0
    n_d = 0
    n_n = 0
    n_timely = 0
    n_fp = 0
    exact_mismatches = 0
    raw_hdf5_mismatches = 0

    with gzip.open(issued_path, "rt", encoding="utf-8") as fi, gzip.open(scored_path, "rt", encoding="utf-8") as fs:
        for idx, (li, ls) in enumerate(zip(fi, fs), 1):
            if not li.strip():
                continue
            ri = json.loads(li)
            rs = json.loads(ls)
            _assert_no_forbidden_issued_keys(ri, context=f"{issued_path.name}:L{idx}")
            alarm_t = ri.get("alarm_time")
            is_dis = bool(rs.get("is_disrupt"))
            down_t = rs.get("down_time") if is_dis else None

            if verify_against_raw_hdf5:
                sid = int(ri["shot"])
                out_raw = read_outcome(TARGET_DEVICE, sid, data_root=data_root)
                down_raw = out_raw.down_time if out_raw.is_disrupt else None
                kind_raw, lead_raw = classify_alarm(
                    alarm_t,
                    down_raw,
                    deadline_ms=deadline_ms,
                    near_upper_ms=near_upper_ms,
                )
                if (
                    bool(rs.get("is_disrupt")) != bool(out_raw.is_disrupt)
                    or str(rs.get("outcome_kind")) != str(kind_raw)
                    or (lead_raw is None) != (rs.get("lead_ms") is None)
                    or (lead_raw is not None and abs(float(lead_raw) - float(rs["lead_ms"])) > 1e-6)
                ):
                    raw_hdf5_mismatches += 1
                is_dis = bool(out_raw.is_disrupt)
                down_t = down_raw

            if is_dis:
                n_d += 1
                timely_dec = is_timely_jtext_exact(alarm_t, down_t, deadline_ms=deadline_ms)
                recorded_timely = str(rs.get("outcome_kind")) in ("Near", "Early")
                if timely_dec != recorded_timely:
                    exact_mismatches += 1
                if timely_dec:
                    n_timely += 1
            else:
                n_n += 1
                is_fp = alarm_t is not None
                if is_fp != (str(rs.get("outcome_kind")) == "FP"):
                    exact_mismatches += 1
                if is_fp:
                    n_fp += 1
            n_rows += 1

    if expected_n_shots is not None and n_rows != int(expected_n_shots):
        raise ValueError(
            f"Ledger shot count mismatch for {scored_path.name}: got {n_rows}, expected {expected_n_shots}"
        )
    if exact_mismatches > 0:
        raise ValueError(
            f"Exact Decimal('0.010') verification failed for {scored_path.name}: {exact_mismatches} mismatches"
        )
    if verify_against_raw_hdf5 and raw_hdf5_mismatches > 0:
        raise ValueError(
            f"Raw-HDF5 exact-Decimal verification failed for {scored_path.name}: {raw_hdf5_mismatches} mismatches"
        )

    return {
        "verified": bool(ok_crypto),
        "zero_forbidden_keys": True,
        "exact_decimal_verified": bool(exact_mismatches == 0),
        "raw_hdf5_exact_decimal_verified": bool(verify_against_raw_hdf5 and raw_hdf5_mismatches == 0),
        "deadline_ms": float(deadline_ms),
        "n_shots": int(n_rows),
        "D": int(n_d),
        "N": int(n_n),
        "exact_op_tpr": float(n_timely / n_d) if n_d > 0 else None,
        "exact_fpr": float(n_fp / n_n) if n_n > 0 else None,
        "issued_path": str(issued_path),
        "scored_path": str(scored_path),
        "issued_sha256": file_sha256(issued_path),
        "scored_sha256": file_sha256(scored_path),
    }


def _extract_subset_summary(
    records: Sequence[dict[str, Any]],
    *,
    deadline_ms: float = TARGET_DEADLINE_MS,
    near_upper_ms: float = TARGET_NEAR_UPPER_MS,
    include_full: bool = False,
) -> dict[str, Any]:
    if not records:
        return {
            "n_shots": 0,
            "D": 0,
            "N": 0,
            "op_tpr": None,
            "fpr": None,
            "tss": None,
            "auroc": None,
            "pauc10": None,
            "tpr_at_5pct": None,
            "tpr_at_10pct": None,
            "tpr_at_15pct": None,
            "med_lead_ms": None,
            "rolling_100_max_fpr": None,
        }
    m = evaluate_stream_sota(
        records,
        deadline_ms=deadline_ms,
        near_upper_ms=near_upper_ms,
        audit_meta=None,
        rolling_window=100,
    )
    op_tpr = None if m.get("operational_tpr") is None else float(m["operational_tpr"])
    fpr = None if m.get("fpr") is None else float(m["fpr"])
    tss = None if (op_tpr is None or fpr is None) else float(op_tpr - fpr)
    taf = m.get("tpr_at_fpr") or {}

    def _taf(key: str) -> float | None:
        e = taf.get(key)
        return None if not (isinstance(e, dict) and e.get("tpr") is not None) else float(e["tpr"])

    out: dict[str, Any] = {
        "n_shots": int(m["total"]),
        "D": int(m["D"]),
        "N": int(m["N"]),
        "op_tpr": op_tpr,
        "fpr": fpr,
        "tss": tss,
        "auroc": None if m.get("timely_auroc") is None else float(m["timely_auroc"]),
        "pauc10": None if m.get("pauc10_shen") is None else float(m["pauc10_shen"]),
        "tpr_at_5pct": _taf("5%"),
        "tpr_at_10pct": _taf("10%"),
        "tpr_at_15pct": _taf("15%"),
        "med_lead_ms": None if m.get("median_lead_ms") is None else float(m["median_lead_ms"]),
        "rolling_100_max_fpr": (
            None if m.get("rolling_100_max_fpr") is None else float(m["rolling_100_max_fpr"])
        ),
    }
    if include_full:
        out["metrics_full"] = m
    return out


def summarize_jtext_metrics(
    scored_records: Sequence[dict[str, Any]],
    *,
    test220_ids: Iterable[int],
    deadline_ms: float = TARGET_DEADLINE_MS,
    near_upper_ms: float = TARGET_NEAR_UPPER_MS,
) -> dict[str, Any]:
    """Compute exact full-stream, Cold-50, Cold-100, and TEST220 metrics (`>10 ms`)."""
    t220_set = {int(s) for s in test220_ids}
    cold50 = list(scored_records[: min(50, len(scored_records))])
    cold100 = list(scored_records[: min(100, len(scored_records))])
    test220 = [r for r in scored_records if int(r["shot"]) in t220_set]
    return {
        "deadline_ms": float(deadline_ms),
        "full_1733": _extract_subset_summary(
            scored_records, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms, include_full=True
        ),
        "cold_50": _extract_subset_summary(
            cold50, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms, include_full=False
        ),
        "cold_100": _extract_subset_summary(
            cold100, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms, include_full=False
        ),
        "test220": _extract_subset_summary(
            test220, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms, include_full=False
        ),
    }


def format_arm_line(label: str, metrics: dict[str, Any], runtime: Mapping[str, Any] | None = None) -> str:
    full = metrics["full_1733"]
    med = full.get("med_lead_ms")
    med_s = "n/a" if med is None else f"{float(med):.0f}ms"
    extra = ""
    if runtime:
        parts: list[str] = []
        if runtime.get("max_reset_err") is not None:
            parts.append(f"rst={float(runtime['max_reset_err']):.1e}")
        if runtime.get("wm_ttt_n_steps_mean") is not None:
            parts.append(f"tttSt={float(runtime['wm_ttt_n_steps_mean']):.1f}")
        if runtime.get("n_refits") is not None:
            parts.append(f"refit={int(runtime['n_refits'])}")
        if runtime.get("elapsed_sec") is not None:
            parts.append(f"{float(runtime['elapsed_sec']):.1f}s")
        if parts:
            extra = " | " + " ".join(parts)
    return (
        f"{label:24s} | OpTPR={_fmt_pct(full.get('op_tpr'))} | FPR={_fmt_pct(full.get('fpr'))} "
        f"| TSS={_fmt_f4(full.get('tss'))} | AUC={_fmt_f4(full.get('auroc'))} "
        f"| p10={_fmt_f4(full.get('pauc10'))} | @5%={_fmt_pct(full.get('tpr_at_5pct'))} "
        f"| med={med_s}{extra}"
    )


# ---------------------------------------------------------------------------
# Stage 1: Zero-Leakage EAST-Only Scale Fitting & Shared Feature/WM Cache
# ---------------------------------------------------------------------------


def fit_east_source_scales(
    east_train_ids: Sequence[int],
    *,
    stride: int = DEFAULT_STRIDE,
    data_root: Path | None = None,
    signal_loader: Callable[[str, int], ShotSignals] | None = None,
) -> PhysicsSourceScales:
    """Fit `PhysicsSourceScales` strictly on EAST train shots (ZERO J-TEXT shots ever read)."""
    if not east_train_ids:
        raise ValueError("east_train_ids must be non-empty")
    loader = (
        signal_loader
        if signal_loader is not None
        else (lambda dev, sid: read_signals(dev, int(sid), data_root=data_root))
    )
    east_spec = get_tokamak_spec(SOURCE_DEVICE)

    def _east_only_gen() -> Iterable[ShotSignals]:
        for sid in east_train_ids:
            sig = loader(SOURCE_DEVICE, int(sid))
            if sig.device != SOURCE_DEVICE:
                raise ValueError(
                    f"Zero-leakage violation: expected {SOURCE_DEVICE} signal for shot {sid}, "
                    f"got device={sig.device!r}"
                )
            yield sig

    return fit_source_scales(
        _east_only_gen(),
        stride=int(stride),
        strict_jtext=False,
        source_device=SOURCE_DEVICE,
        device_spec=east_spec,
    )


def _load_packed_phys65(path: Path) -> dict[int, PhysV5ShotData]:
    with np.load(path, allow_pickle=False) as z:
        sids = z["shot_ids"].astype(np.int64)
        offs = z["offsets"].astype(np.int64)
        t_all = z["times_grid"].astype(np.float64)
        X_all = z["X"].astype(np.float32)
        fm_all = z["fault_masks"].astype(np.float32)
        ip_all = z["ip_init_A"].astype(np.float64)
        bands = z["ip_bands"]
    table: dict[int, PhysV5ShotData] = {}
    for i, sid in enumerate(sids):
        lo, hi = int(offs[i]), int(offs[i + 1])
        X_s = X_all[lo:hi]
        table[int(sid)] = PhysV5ShotData(
            times_grid=t_all[lo:hi],
            X=X_s,
            vde_power=X_s[:, IDX_FEAT_VDE_POWER] if len(X_s) > 0 else np.empty(0, dtype=np.float32),
            coherence=X_s[:, IDX_FEAT_COHERENCE] if len(X_s) > 0 else np.empty(0, dtype=np.float32),
            fault_masks=fm_all[lo:hi],
            ip_init_A=float(ip_all[i]),
            ip_band=str(bands[i]),
        )
    return table


def _load_packed_wm(path: Path) -> dict[int, WorldModelTargets]:
    with np.load(path, allow_pickle=False) as z:
        h_ms = int(z["horizon_ms"].item())
        stride = int(z["stride"].item())
        sids = z["shot_ids"].astype(np.int64)
        offs = z["offsets"].astype(np.int64)
        dx_o = z["dx_obs"].astype(np.float32)
        vo = z["valid_obs_u8"]
        dx_f = z["dx_fut"].astype(np.float32)
        vf = z["valid_fut_u8"]
        tg = z["t_grid_ms"].astype(np.int64)
    table: dict[int, WorldModelTargets] = {}
    for i, sid in enumerate(sids):
        lo, hi = int(offs[i]), int(offs[i + 1])
        table[int(sid)] = WorldModelTargets(
            horizon_ms=h_ms,
            stride=stride,
            dx_obs=dx_o[lo:hi],
            valid_obs=vo[lo:hi].astype(np.float32),
            dx_fut=dx_f[lo:hi],
            valid_fut=vf[lo:hi].astype(np.float32),
            t_grid_ms=tg[lo:hi],
        )
    return table


def _try_reuse_v8_wm_pack(
    device: str,
    shot_ids: Sequence[int],
    *,
    horizon_ms: int,
    stride: int,
    v8_cache_dir: Path = V8_COMPACT_CACHE_DIR,
) -> list[WorldModelTargets] | None:
    """Reuse per-shot scale-free `WorldModelTargets` from v8 compact pack if all shots exist."""
    prefix = "east_s2" if device == SOURCE_DEVICE else "jtext"
    p = v8_cache_dir / f"{prefix}_wm_h{int(horizon_ms)}_s{int(stride)}.npz"
    if not p.exists():
        return None
    table = _load_packed_wm(p)
    if not all(int(s) in table for s in shot_ids):
        return None
    return [table[int(s)] for s in shot_ids]


def stage_build_cache(
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    horizon_ms: int = DEFAULT_HORIZON_MS,
    stride: int = DEFAULT_STRIDE,
    data_root: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Build shared EAST-scaled `phys65` + `wm_target` cache for EAST S2 (2,593) & J-TEXT (1,733)."""
    cdir = Path(cache_dir).resolve()
    cdir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    east_train_ids, east_val_ids = load_east_source_splits(data_root=data_root)
    east_all_ids = east_train_ids + east_val_ids
    jtext_all_ids, jtext_test220_ids = load_jtext_target_roster()
    east_spec = get_tokamak_spec(SOURCE_DEVICE)
    jt_spec = get_tokamak_spec(TARGET_DEVICE)

    print(
        f"\n=== Stage [cache]: EAST->J-TEXT Zero-Leakage Cache (H={horizon_ms}ms, s={stride}ms) ===\n"
        f"  EAST source: {len(east_train_ids)} train / {len(east_val_ids)} val (0 J-TEXT shots)\n"
        f"  J-TEXT target: {len(jtext_all_ids)} chronological ({len(jtext_test220_ids)} TEST220)",
        flush=True,
    )

    # 1. Fit EAST-only PhysicsSourceScales strictly on EAST train
    scales_path = cdir / f"east_source_scales_s{int(stride)}.json"
    if scales_path.exists() and not force:
        east_scales = PhysicsSourceScales.load(scales_path)
        if east_scales.source_device != SOURCE_DEVICE:
            raise ValueError(f"Cached scales have source_device={east_scales.source_device!r}, expected {SOURCE_DEVICE!r}")
        print(
            f"  [Cache RESUMED] {scales_path.name} (n={east_scales.n_shots}, fp={east_scales.fingerprint()})",
            flush=True,
        )
    else:
        t0 = time.perf_counter()
        east_scales = fit_east_source_scales(east_train_ids, stride=int(stride), data_root=data_root)
        east_scales.save(scales_path)
        print(
            f"  [Cache] Fitted EAST-only scales on {east_scales.n_shots} EAST train shots "
            f"(fp={east_scales.fingerprint()}) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    manifest: dict[str, Any] = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": "EAST_to_JTEXT_zero_leakage",
        "zero_jtext_in_scales": True,
        "cache_version": CACHE_VERSION_V5,
        "horizon_ms": int(horizon_ms),
        "stride": int(stride),
        "scales_fingerprint": east_scales.fingerprint(),
        "east_train_n": len(east_train_ids),
        "east_val_n": len(east_val_ids),
        "jtext_all_n": len(jtext_all_ids),
        "jtext_test220_n": len(jtext_test220_ids),
        "files": {},
    }

    # 2. Save authoritative outcomes + splits metadata
    meta_path = cdir / "outcomes_and_splits.json"
    if meta_path.exists() and not force:
        manifest["files"]["outcomes_and_splits.json"] = {
            "path": str(meta_path),
            "size_mb": round(meta_path.stat().st_size / (1024.0 * 1024.0), 2),
            "sha256": file_sha256(meta_path),
            "resumed": True,
        }
        print(f"  [Cache RESUMED] {meta_path.name}", flush=True)
    else:
        east_outcomes: dict[str, dict[str, Any]] = {}
        for sid in east_all_ids:
            oc = read_outcome(SOURCE_DEVICE, sid, data_root=data_root)
            east_outcomes[str(sid)] = {
                "shot": int(sid),
                "is_disrupt": bool(oc.is_disrupt),
                "down_time": None if oc.down_time is None else float(oc.down_time),
                "adv_time_ms": None if oc.adv_time_ms is None else float(oc.adv_time_ms),
            }
        jt_outcomes: dict[str, dict[str, Any]] = {}
        for sid in jtext_all_ids:
            oc = read_outcome(TARGET_DEVICE, sid, data_root=data_root)
            jt_outcomes[str(sid)] = {
                "shot": int(sid),
                "is_disrupt": bool(oc.is_disrupt),
                "down_time": None if oc.down_time is None else float(oc.down_time),
                "adv_time_ms": None if oc.adv_time_ms is None else float(oc.adv_time_ms),
            }
        meta_sha = save_json(
            meta_path,
            {
                "source_scales_EAST": east_scales.to_dict(),
                "scales_fingerprint": east_scales.fingerprint(),
                "east_train_ids": east_train_ids,
                "east_val_ids": east_val_ids,
                "jtext_all_ids": jtext_all_ids,
                "jtext_test220_ids": jtext_test220_ids,
                "outcomes": {SOURCE_DEVICE: east_outcomes, TARGET_DEVICE: jt_outcomes},
            },
        )
        manifest["files"]["outcomes_and_splits.json"] = {
            "path": str(meta_path),
            "size_mb": round(meta_path.stat().st_size / (1024.0 * 1024.0), 2),
            "sha256": meta_sha,
        }
        print(f"  [Cache] Saved {meta_path.name}", flush=True)

    # 3. Extract EAST-scaled phys65 bundles for BOTH EAST S2 (2,593) and J-TEXT (1,733)
    for dev, tag, sids, spec in (
        (SOURCE_DEVICE, "east_s2", east_all_ids, east_spec),
        (TARGET_DEVICE, "jtext_1733", jtext_all_ids, jt_spec),
    ):
        fname = f"{tag}_phys65_s{int(stride)}.npz"
        fpath = cdir / fname
        if fpath.exists() and not force:
            manifest["files"][fname] = {
                "path": str(fpath),
                "size_mb": round(fpath.stat().st_size / (1024.0 * 1024.0), 2),
                "sha256": file_sha256(fpath),
                "resumed": True,
            }
            print(f"  [Cache RESUMED] {fname}", flush=True)
            continue
        t0 = time.perf_counter()
        sds: list[PhysV5ShotData] = []
        for idx, sid in enumerate(sids, 1):
            sig = read_signals(dev, int(sid), data_root=data_root)
            sds.append(
                extract_phys65_v5(
                    sig,
                    stride=int(stride),
                    source_scales=east_scales,
                    device_spec=spec,
                )
            )
            if idx % 500 == 0 or idx == len(sids):
                print(
                    f"    [phys65 {dev}] {idx}/{len(sids)} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
        info = _pack_phys65_bundle(fpath, sids, sds)
        manifest["files"][fname] = info
        print(
            f"  [Cache] Built {fname}: {info['n_shots']} shots, {info['size_mb']} MB "
            f"in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    # 4. Extract 23-channel WorldModelTargets (H=20 ms, stride=5 ms) for EAST & J-TEXT
    wm_disk_cache = WorldModelTargetCache(cache_dir=cdir / "wm_raw_tmp", data_root=data_root)
    for dev, tag, sids in (
        (SOURCE_DEVICE, "east_s2", east_all_ids),
        (TARGET_DEVICE, "jtext_1733", jtext_all_ids),
    ):
        fname = f"{tag}_wm_h{int(horizon_ms)}_s{int(stride)}.npz"
        fpath = cdir / fname
        if fpath.exists() and not force:
            manifest["files"][fname] = {
                "path": str(fpath),
                "size_mb": round(fpath.stat().st_size / (1024.0 * 1024.0), 2),
                "sha256": file_sha256(fpath),
                "resumed": True,
            }
            print(f"  [Cache RESUMED] {fname}", flush=True)
            continue
        t0 = time.perf_counter()
        reused = _try_reuse_v8_wm_pack(dev, sids, horizon_ms=int(horizon_ms), stride=int(stride))
        if reused is not None:
            wts = reused
            src_note = "reused scale-free v8 WM targets"
        else:
            wts = [
                wm_disk_cache.get_or_extract(
                    dev, int(sid), horizon_ms=int(horizon_ms), stride=int(stride)
                )
                for sid in sids
            ]
            src_note = "extracted fresh from HDF5"
        info = _pack_wm_bundle(fpath, sids, wts, horizon_ms=int(horizon_ms), stride=int(stride))
        manifest["files"][fname] = info
        print(
            f"  [Cache] Built {fname} ({src_note}): {info['n_shots']} shots, "
            f"{info['size_mb']} MB in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    manifest["total_elapsed_sec"] = round(time.perf_counter() - t_all, 1)
    save_json(cdir / "cache_manifest.json", manifest)
    print(f"  [Cache DONE] {cdir} in {manifest['total_elapsed_sec']}s", flush=True)
    return manifest


@dataclass
class ReverseTransferDataStore:
    """In-memory view over the shared EAST-scaled `phys65` + `wm_target` cache."""

    east_scales: PhysicsSourceScales
    east_train_ids: list[int]
    east_val_ids: list[int]
    jtext_all_ids: list[int]
    jtext_test220_ids: list[int]
    east_phys: dict[int, PhysV5ShotData]
    jtext_phys: dict[int, PhysV5ShotData]
    east_wm: dict[int, WorldModelTargets]
    jtext_wm: dict[int, WorldModelTargets]
    east_outcomes: dict[int, ShotOutcome]
    jtext_outcomes: dict[int, ShotOutcome]
    horizon_ms: int = DEFAULT_HORIZON_MS
    stride: int = DEFAULT_STRIDE

    @classmethod
    def load(
        cls,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        *,
        horizon_ms: int = DEFAULT_HORIZON_MS,
        stride: int = DEFAULT_STRIDE,
        load_east: bool = True,
        load_jtext: bool = True,
        load_wm: bool = True,
    ) -> ReverseTransferDataStore:
        cdir = Path(cache_dir).resolve()
        meta_path = cdir / "outcomes_and_splits.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Missing reverse-transfer cache metadata {meta_path}; run `--stage cache` first."
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        east_scales = PhysicsSourceScales.from_dict(meta["source_scales_EAST"])
        if east_scales.source_device != SOURCE_DEVICE:
            raise ValueError(
                f"Expected EAST source scales, got source_device={east_scales.source_device!r}"
            )

        def _parse_outcomes(dev: str) -> dict[int, ShotOutcome]:
            raw = (meta.get("outcomes") or {}).get(dev, {})
            return {
                int(k): ShotOutcome(
                    device=dev,
                    shot=int(k),
                    is_disrupt=bool(v["is_disrupt"]),
                    down_time=None if v.get("down_time") is None else float(v["down_time"]),
                    adv_time_ms=None if v.get("adv_time_ms") is None else float(v["adv_time_ms"]),
                )
                for k, v in raw.items()
            }

        east_phys = (
            _load_packed_phys65(cdir / f"east_s2_phys65_s{int(stride)}.npz") if load_east else {}
        )
        jtext_phys = (
            _load_packed_phys65(cdir / f"jtext_1733_phys65_s{int(stride)}.npz") if load_jtext else {}
        )
        east_wm = (
            _load_packed_wm(cdir / f"east_s2_wm_h{int(horizon_ms)}_s{int(stride)}.npz")
            if (load_east and load_wm)
            else {}
        )
        jtext_wm = (
            _load_packed_wm(cdir / f"jtext_1733_wm_h{int(horizon_ms)}_s{int(stride)}.npz")
            if (load_jtext and load_wm)
            else {}
        )
        return cls(
            east_scales=east_scales,
            east_train_ids=[int(s) for s in meta["east_train_ids"]],
            east_val_ids=[int(s) for s in meta["east_val_ids"]],
            jtext_all_ids=[int(s) for s in meta["jtext_all_ids"]],
            jtext_test220_ids=[int(s) for s in meta["jtext_test220_ids"]],
            east_phys=east_phys,
            jtext_phys=jtext_phys,
            east_wm=east_wm,
            jtext_wm=jtext_wm,
            east_outcomes=_parse_outcomes(SOURCE_DEVICE),
            jtext_outcomes=_parse_outcomes(TARGET_DEVICE),
            horizon_ms=int(horizon_ms),
            stride=int(stride),
        )


# ---------------------------------------------------------------------------
# Stage 2: EAST-Only Source Foundation Training (`PhysTT-WM`, 0 J-TEXT Shots)
# ---------------------------------------------------------------------------


def source_checkpoint_paths(
    results_dir: Path,
    *,
    horizon_ms: int = DEFAULT_HORIZON_MS,
    stride: int = DEFAULT_STRIDE,
) -> tuple[Path, Path]:
    rdir = Path(results_dir).resolve()
    ckpt = rdir / "checkpoints" / f"phystt_wm_h{int(horizon_ms)}_s{int(stride)}_east_source.pt"
    val_json = rdir / f"source_east_val_h{int(horizon_ms)}_s{int(stride)}.json"
    return ckpt, val_json


def stage_train_source(
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    horizon_ms: int = DEFAULT_HORIZON_MS,
    stride: int = DEFAULT_STRIDE,
    seed: int = DEFAULT_SEED,
    device: str = "auto",
    model_overrides: Mapping[str, Any] | None = None,
    force: bool = False,
    store: ReverseTransferDataStore | None = None,
) -> tuple[PhysTTWMModel, dict[str, Any], Path]:
    """Train `PhysTT-WM` Stage-A source foundation strictly on EAST (0 J-TEXT shots)."""
    rdir = Path(results_dir).resolve()
    ckpt_path, val_json_path = source_checkpoint_paths(rdir, horizon_ms=horizon_ms, stride=stride)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    east_spec = get_tokamak_spec(SOURCE_DEVICE)

    if not force and ckpt_path.exists() and val_json_path.exists():
        meta = json.loads(val_json_path.read_text(encoding="utf-8"))
        model = PhysTTWMModel.load(
            ckpt_path,
            device_spec=east_spec,
            config_overrides={"device": str(device)},
        )
        print(
            f"  [EAST Source RESUMED] {ckpt_path.name} "
            f"(params={model.param_count}, fp={model.frozen_backbone_fingerprint()[:12]})",
            flush=True,
        )
        return model, meta, ckpt_path

    # Load ONLY EAST cache (load_jtext=False guarantees 0 J-TEXT tensors are even loaded!)
    ds = (
        store
        if store is not None
        else ReverseTransferDataStore.load(
            cache_dir,
            horizon_ms=horizon_ms,
            stride=stride,
            load_east=True,
            load_jtext=False,
            load_wm=True,
        )
    )
    train_pairs = [(ds.east_phys[s], ds.east_outcomes[s]) for s in ds.east_train_ids]
    val_pairs = [(ds.east_phys[s], ds.east_outcomes[s]) for s in ds.east_val_ids]
    wm_tr_map = {int(s): ds.east_wm[s] for s in ds.east_train_ids}
    wm_va_map = {int(s): ds.east_wm[s] for s in ds.east_val_ids}

    cfg = make_east_source_wm_config(
        horizon_ms=horizon_ms,
        stride=stride,
        seed=seed,
        device=device,
        overrides=model_overrides,
    )
    assert cfg.jtext_normal_rampdown_excl_ms == 0.0
    assert cfg.deadline_ms == SOURCE_DEADLINE_MS

    print(
        f"\n=== Stage [train_source]: EAST-Only PhysTT-WM Source (H={horizon_ms}ms, s={stride}ms) ===\n"
        f"  train={len(train_pairs)} EAST | val={len(val_pairs)} EAST | J-TEXT=0 | "
        f"jtext_normal_rampdown_excl_ms={cfg.jtext_normal_rampdown_excl_ms} | device={device}",
        flush=True,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model, fit_info = train_phystt_wm_source(
        train_pairs,
        config=cfg,
        horizon_ms=int(horizon_ms),
        stride=int(stride),
        val_shots=val_pairs,
        wm_targets_by_shot=wm_tr_map,
        val_wm_targets_by_shot=wm_va_map,
        source_spec=east_spec,
        checkpoint_path=ckpt_path,
    )
    train_sec = time.perf_counter() - t0

    # Evaluate M0 and M1 strictly on EAST val (>30 ms), zero J-TEXT peeking
    east_val_triples = [(ds.east_phys[s], ds.east_outcomes[s], ds.east_wm[s]) for s in ds.east_val_ids]
    m0_eval = model.clone_fresh_for_stream(ablation_mode="M0_frozen", device_spec=east_spec)
    m1_eval = model.clone_fresh_for_stream(ablation_mode="M1_intra_wm_ttt_only", device_spec=east_spec)
    tau_q85 = (
        float(np.quantile(m0_eval.source_normal_peaks_, 0.85))
        if len(m0_eval.source_normal_peaks_) > 0
        else 0.0
    )
    val_m0 = _eval_jtext_split(m0_eval, east_val_triples, tau_q85, deadline_ms=SOURCE_DEADLINE_MS, compute_wm_loss=False)
    val_m1 = _eval_jtext_split(m1_eval, east_val_triples, tau_q85, deadline_ms=SOURCE_DEADLINE_MS, compute_wm_loss=False)
    val_m0["wm_huber_loss"] = float(fit_info.get("best_val_wm_loss", float("nan")))
    val_m1["wm_huber_loss"] = val_m0["wm_huber_loss"]

    meta = {
        "protocol": "EAST_only_source_0_JTEXT_peeking",
        "source_device": SOURCE_DEVICE,
        "target_device": TARGET_DEVICE,
        "n_east_train": len(train_pairs),
        "n_east_val": len(val_pairs),
        "n_jtext_shots_seen": 0,
        "jtext_normal_rampdown_excl_ms": float(cfg.jtext_normal_rampdown_excl_ms),
        "source_deadline_ms": float(SOURCE_DEADLINE_MS),
        "horizon_ms": int(horizon_ms),
        "stride": int(stride),
        "seed": int(seed),
        "scales_fingerprint": ds.east_scales.fingerprint(),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": file_sha256(ckpt_path),
        "frozen_backbone_fingerprint": model.frozen_backbone_fingerprint(),
        "param_count": int(model.param_count),
        "param_audit": model.audit_parameter_disjointness(),
        "train_seconds": float(train_sec),
        "cuda_vram_peak_mb": _vram_peak_mb(),
        "tau_source_q85": float(tau_q85),
        "fit_info": fit_info,
        "east_val_m0_gt30ms": val_m0,
        "east_val_m1_gt30ms": val_m1,
    }
    save_json(val_json_path, meta)
    print(
        f"  [EAST Source DONE] train={train_sec:.1f}s VRAM={meta['cuda_vram_peak_mb']:.0f}MB | "
        f"EAST-val M0 AUC={_fmt_f4(val_m0['timely_auroc'])} | "
        f"EAST-val M1 AUC={_fmt_f4(val_m1['timely_auroc'])} -> {ckpt_path.name}",
        flush=True,
    )
    del m0_eval, m1_eval
    _clear_cuda()
    return model, meta, ckpt_path


# ---------------------------------------------------------------------------
# Stage 3: Pure Transformer `PhysTT-WM` Reverse-Transfer Engine (`EAST -> J-TEXT`)
# ---------------------------------------------------------------------------


class ReversePhysTTWMEngine:
    """Zero-leakage `EAST -> J-TEXT` online engine enforcing exact `>10 ms` & `0.0` reset error."""

    def __init__(
        self,
        source_model: PhysTTWMModel,
        store: ReverseTransferDataStore,
        *,
        ablation_mode: str,
        horizon_ms: int = DEFAULT_HORIZON_MS,
        stride: int = DEFAULT_STRIDE,
        seed: int = DEFAULT_SEED,
        device: str = "auto",
        deadline_ms: float = TARGET_DEADLINE_MS,
        near_upper_ms: float = TARGET_NEAR_UPPER_MS,
        extra_model_overrides: Mapping[str, Any] | None = None,
        threshold_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        if ablation_mode not in WM_MODES:
            raise ValueError(f"Unsupported ablation_mode={ablation_mode!r}; valid={WM_MODES}")
        self.source_model = source_model
        self.store = store
        self.ablation_mode = str(ablation_mode)
        self.horizon_ms = int(horizon_ms)
        self.stride = int(stride)
        self.seed = int(seed)
        self.device = str(device)
        self.deadline_ms = float(deadline_ms)
        self.near_upper_ms = float(near_upper_ms)
        self.extra_model_overrides = dict(extra_model_overrides or {})
        self.threshold_overrides = dict(threshold_overrides or {})

        base_spec = get_tokamak_spec(TARGET_DEVICE)
        if abs(float(base_spec.timely_deadline_ms) - self.deadline_ms) > 1e-6:
            base_spec = TokamakSpec(**{**base_spec.__dict__, "timely_deadline_ms": self.deadline_ms})
        self.target_spec: TokamakSpec = base_spec
        self._reset_state()

    def _reset_state(self) -> None:
        wm_ov = make_jtext_target_wm_overrides(
            horizon_ms=self.horizon_ms,
            stride=self.stride,
            seed=self.seed,
            device=self.device,
            extra_overrides=self.extra_model_overrides,
        )
        wm_ov["deadline_ms"] = self.deadline_ms
        self.wm_overrides = wm_ov

        self.model: PhysTTWMModel = self.source_model.clone_fresh_for_stream(
            ablation_mode=self.ablation_mode,
            device_spec=self.target_spec,
            config_overrides=wm_ov,
        )
        self._initial_frozen_fp = self.model.frozen_backbone_fingerprint()

        t_dict = dict(JTEXT_T6_DEFAULTS)
        t_dict.update(self.threshold_overrides)
        t_dict["deadline_ms"] = self.deadline_ms
        self.tcfg = ThresholdConfig(**t_dict)
        self.policy: BaseThresholdPolicy = make_threshold_policy(
            self.tcfg.policy_name,
            self.tcfg,
            source_peaks=np.asarray(self.model.source_normal_peaks_, dtype=np.float64),
            source_normal_mean=float(self.model.source_normal_mean_),
            source_normal_std=float(self.model.source_normal_std_),
            device_spec=self.target_spec,
        )
        self._policy_accepts_vde_gamma = "vde_gamma" in inspect.signature(self.policy.score_shot).parameters
        self._policy_reveal_accepts_vde_gamma = (
            "vde_gamma" in inspect.signature(self.policy.reveal_and_update).parameters
        )

        self._rank: int = 0
        self._refit_count: int = 0
        self._recal_total: int = 0
        self._fast_hygiene_violations: int = 0
        self._additivity_max_err: float = 0.0
        self._isolation_violations: int = 0
        self._max_reset_err: float = 0.0
        self._ttt_params_list: list[int] = []
        self._ttt_steps_list: list[int] = []
        self._ttt_l2_list: list[float] = []
        self._wm_tracker = Residual23AttributionTracker(
            horizon_ms=self.horizon_ms, stride=self.stride, deadline_ms=self.deadline_ms
        )

    def _step_shot(self, sid: int) -> tuple[dict[str, Any], dict[str, Any]]:
        self._rank += 1
        rank = self._rank
        t0 = time.perf_counter()

        # STAGE 1: Read cached features + WM targets (ZERO target outcome accessed!)
        sd = self.store.jtext_phys[int(sid)]
        wt = self.store.jtext_wm[int(sid)]
        t_grid = sd.times_grid
        band_for_lock = sd.ip_band if self.tcfg.use_regime_bands else "unknown"

        # STAGE 2: Pre-shot lock + causal prediction + per-shot byte-exact reset check
        lock_info = self.policy.lock(rank, ip_band=band_for_lock)
        tau_watch = float(lock_info.get("tau_watch", 0.0))
        tau_warn = float(lock_info.get("tau_warn", lock_info.get("line", 0.0)))
        tau_crit = float(lock_info.get("tau_crit", tau_warn + 1.0))

        ttt_params = WorldModelIntraTTT.select_ttt_params(self.model.net)
        ttt_snap = [p.detach().clone() for p in ttt_params]

        risk_out: PhysTTWMRiskOutput = self.model.score_shot(
            sd,
            wm_targets=wt,
            ip_band=band_for_lock,
            tau_watch=tau_watch,
            return_attn=False,
        )

        shot_reset_err = max(
            (float((p.detach() - snap).abs().max().item()) for p, snap in zip(ttt_params, ttt_snap)),
            default=0.0,
        )
        self._max_reset_err = max(self._max_reset_err, shot_reset_err)
        if shot_reset_err != 0.0:
            raise RuntimeError(
                f"WM-TTT byte-exact reset failed on J-TEXT shot {sid}: reset_err={shot_reset_err}"
            )

        ft = risk_out.fast_state_trace or {}
        if not (bool(ft.get("started_neutral", True)) and bool(ft.get("reset_at_end", True))):
            self._fast_hygiene_violations += 1

        use_fast = bool(self.model.cfg.use_fast_intra)
        use_slow = bool(self.model.cfg.use_slow_inter)
        if len(risk_out.total_logit) > 0:
            jt_arr = np.asarray(risk_out.jtext_core_logit, dtype=np.float64)
            intra_arr = np.asarray(risk_out.intra_wm_ttt, dtype=np.float64)
            inter_arr = np.asarray(risk_out.inter_slow, dtype=np.float64)
            tot_arr = np.asarray(risk_out.total_logit, dtype=np.float64)
            self._additivity_max_err = max(
                self._additivity_max_err,
                float(np.max(np.abs((jt_arr + intra_arr + inter_arr) - tot_arr))),
            )
            if (not use_fast) and float(np.max(np.abs(intra_arr))) > 1e-12:
                self._isolation_violations += 1
            if (not use_slow) and float(np.max(np.abs(inter_arr))) > 1e-12:
                self._isolation_violations += 1

        score_kwargs: dict[str, Any] = {
            "vde_power": sd.vde_power,
            "coherence": sd.coherence,
            "ip_band": band_for_lock,
            "start_time": float(t_grid[0]) if len(t_grid) > 0 else None,
        }
        if self._policy_accepts_vde_gamma:
            score_kwargs["vde_gamma"] = getattr(sd, "vde_gamma", None)
        tres = self.policy.score_shot(risk_out.total_logit, t_grid, **score_kwargs)
        pred_ms = (time.perf_counter() - t0) * 1000.0

        diag = dict(self.policy.last_diagnostics)
        margin_series = np.asarray(self.policy.last_margin_series, dtype=np.float64)
        comp_margin = (
            np.asarray(diag["composite_margin"], dtype=np.float64) if "composite_margin" in diag else None
        )
        alarm_time = tres.alarm_time
        alarm_idx = tres.alarm_idx
        peak_margin = float(tres.peak_margin)

        attr_idx = (
            int(alarm_idx)
            if alarm_idx is not None
            else (int(np.argmax(risk_out.total_logit)) if len(risk_out.total_logit) > 0 else 0)
        )
        dom_pathway, attrib_vec = _compute_pathway_attribution_at_idx(risk_out, attr_idx)

        ttt_n_params = int(ft.get("wm_ttt_n_params_updated", 0) or 0)
        ttt_n_steps = int(ft.get("wm_ttt_n_steps", 0) or 0)
        ttt_delta_l2 = float(ft.get("wm_ttt_delta_l2_norm", 0.0) or 0.0)
        ttt_loss_init = float(ft.get("wm_ttt_loss_init", 0.0) or 0.0)
        ttt_loss_final = float(ft.get("wm_ttt_loss_final", 0.0) or 0.0)
        res_energy_peak = float(ft.get("wm_residual_energy_peak", 0.0) or 0.0)

        if (not use_fast) and ttt_n_params != 0:
            self._isolation_violations += 1
        if len(t_grid) > 0:
            self._ttt_params_list.append(ttt_n_params)
            self._ttt_steps_list.append(ttt_n_steps)
            self._ttt_l2_list.append(ttt_delta_l2)

        # STAGE 3: Seal pre-reveal receipt strictly BEFORE reading target outcome
        scores_hash = sha256(np.asarray(risk_out.total_logit, dtype=np.float64).tobytes()).hexdigest()[:16]
        issued_record: dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
            "device": TARGET_DEVICE,
            "is_warmup": False,
            "alarm_time": None if alarm_time is None else float(alarm_time),
            "alarm_idx": None if alarm_idx is None else int(alarm_idx),
            "threshold": float(tau_warn) if math.isfinite(tau_warn) else None,
            "tau_watch": float(tau_watch) if math.isfinite(tau_watch) else None,
            "tau_crit": float(tau_crit) if math.isfinite(tau_crit) else None,
            "ip_band_causal": str(sd.ip_band),
            "shot_peak": float(peak_margin) if math.isfinite(peak_margin) else SENTINEL_SCORE,
            "trigger_branch": str(diag.get("trigger_branch", "none")),
            "dominant_pathway": str(dom_pathway),
            "pathway_attrib_at_alarm": [round(float(x), 4) for x in attrib_vec],
            "wm_ttt_n_params_updated": ttt_n_params,
            "wm_ttt_n_steps": ttt_n_steps,
            "wm_ttt_delta_l2_norm": round(ttt_delta_l2, 6),
            "wm_ttt_loss_init": round(ttt_loss_init, 6),
            "wm_ttt_loss_final": round(ttt_loss_final, 6),
            "wm_ttt_reset_err": float(shot_reset_err),
            "wm_residual_energy_peak": round(res_energy_peak, 5),
            "model_version": int(self.model.version),
            "n_grid_steps": len(t_grid),
            "scores_sha256": scores_hash,
            "predict_ms": float(pred_ms),
        }
        _assert_no_forbidden_issued_keys(issued_record, context=f"shot={sid}")

        # STAGE 4: Reveal authoritative J-TEXT outcome & exact >10ms Decimal classification
        out = self.store.jtext_outcomes[int(sid)]
        down_time = out.down_time if out.is_disrupt else None
        kind, lead_ms = classify_alarm(
            alarm_time,
            down_time,
            deadline_ms=self.deadline_ms,
            near_upper_ms=self.near_upper_ms,
        )
        if out.is_disrupt:
            exact_ok = is_timely_jtext_exact(alarm_time, down_time, deadline_ms=self.deadline_ms)
            if exact_ok != (kind in ("Near", "Early")):
                raise AssertionError(f"Decimal parity error on shot {sid}: {kind} vs {exact_ok}")

        self._wm_tracker.observe_post_reveal(
            t_grid=t_grid,
            is_disrupt=bool(out.is_disrupt),
            down_time=down_time,
            risk_out=risk_out,
            wm_targets=wt,
        )

        if len(t_grid) > 0:
            elig = eligible_mask(t_grid, down_time, deadline_ms=self.deadline_ms)
            if np.any(elig):
                q_s = causal_ewma_1d(t_grid, risk_out.total_logit, self.tcfg.ewma_tau_ms)
                env2 = _two_step_envelope(q_s)
                timely_peak = float(np.max(env2[elig]))
                margin_peak = (
                    float(np.max(margin_series[elig]))
                    if len(margin_series) == len(t_grid)
                    else (float(timely_peak - tau_warn) if math.isfinite(tau_warn) else SENTINEL_SCORE)
                )
                comp_peak = (
                    float(np.max(comp_margin[elig]))
                    if comp_margin is not None and len(comp_margin) == len(t_grid)
                    else timely_peak
                )
            else:
                timely_peak = margin_peak = comp_peak = SENTINEL_SCORE
        else:
            timely_peak = margin_peak = comp_peak = SENTINEL_SCORE

        # STAGE 5: Strictly post-reveal policy & slow inter-shot updates
        if len(t_grid) > 0 and math.isfinite(peak_margin) and peak_margin > SENTINEL_SCORE + 1.0:
            rev_kwargs: dict[str, Any] = {
                "is_disrupt": out.is_disrupt,
                "peak_margin": peak_margin,
                "triggered": (alarm_time is not None),
                "ip_band": sd.ip_band,
                "rank": rank,
                "shot_id": int(sid),
                "times": t_grid if not out.is_disrupt else None,
                "scores": risk_out.total_logit if not out.is_disrupt else None,
                "X": sd.X if not out.is_disrupt else None,
                "vde_power": sd.vde_power if not out.is_disrupt else None,
                "coherence": sd.coherence if not out.is_disrupt else None,
                "alarm_idx": alarm_idx,
                "model_version": int(self.model.version),
            }
            if self._policy_reveal_accepts_vde_gamma:
                rev_kwargs["vde_gamma"] = getattr(sd, "vde_gamma", None) if not out.is_disrupt else None
            self.policy.reveal_and_update(**rev_kwargs)
        else:
            self.policy.reveal_and_update(
                is_disrupt=True,
                peak_margin=0.0,
                triggered=False,
                ip_band=sd.ip_band,
                rank=rank,
            )

        refit_happened = False
        recal_n = 0
        if len(t_grid) > 0:
            upd = self.model.reveal_and_update(
                sd,
                is_disrupt=out.is_disrupt,
                down_time=down_time,
                wm_targets=wt,
                risk_out=risk_out,
                outcome_kind=kind,
                alarm_idx=alarm_idx,
                shot_id=int(sid),
                rank=rank,
                ip_band=sd.ip_band,
                era=TARGET_DEVICE,
            )
            refit_happened = bool(upd.get("refit_happened", False))
            if refit_happened:
                self._refit_count += 1
                recal_n = int(self.policy.recalibrate(self.model.make_oof_scorer(), int(upd["version"])))
                self._recal_total += recal_n

        scored_record: dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
            "device": TARGET_DEVICE,
            "is_warmup": False,
            "is_disrupt": bool(out.is_disrupt),
            "down_time": None if down_time is None else float(down_time),
            "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
            "alarm_time": None if alarm_time is None else float(alarm_time),
            "threshold": float(tau_warn) if math.isfinite(tau_warn) else None,
            "outcome_kind": str(kind),
            "lead_ms": None if lead_ms is None else float(lead_ms),
            "timely_peak": float(timely_peak) if math.isfinite(timely_peak) else SENTINEL_SCORE,
            "margin_peak": float(margin_peak) if math.isfinite(margin_peak) else SENTINEL_SCORE,
            "composite_timely_peak": float(comp_peak) if math.isfinite(comp_peak) else SENTINEL_SCORE,
            "trigger_branch": str(diag.get("trigger_branch", "none")),
            "dominant_pathway": str(dom_pathway),
            "ip_band_causal": str(sd.ip_band),
            "model_version": int(self.model.version),
            "refit_happened": bool(refit_happened),
            "recal_n": int(recal_n),
            "predict_ms": float(pred_ms),
        }
        return issued_record, scored_record

    def run_stream(
        self,
        shot_ids: Sequence[int] | None = None,
        *,
        ledger_dir: Path,
        verify_raw_hdf5: bool = False,
        data_root: Path | None = None,
        progress_every: int = 250,
    ) -> dict[str, Any]:
        eval_ids = [int(s) for s in (self.store.jtext_all_ids if shot_ids is None else shot_ids)]
        self._reset_state()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        issued_records: list[dict[str, Any]] = []
        scored_records: list[dict[str, Any]] = []
        pred_latencies: list[float] = []

        for idx, sid in enumerate(eval_ids, 1):
            iss, sco = self._step_shot(sid)
            issued_records.append(iss)
            scored_records.append(sco)
            pred_latencies.append(float(iss["predict_ms"]))
            if progress_every > 0 and (idx % progress_every == 0 or idx == len(eval_ids)):
                elapsed = time.perf_counter() - t0
                ttt_st = float(np.mean(self._ttt_steps_list)) if self._ttt_steps_list else 0.0
                print(
                    f"  [WM:{self.ablation_mode}] {idx}/{len(eval_ids)} ({elapsed:.1f}s) "
                    f"ver={self.model.version} refits={self._refit_count} "
                    f"tttSt={ttt_st:.1f} maxRst={self._max_reset_err:.1e}",
                    flush=True,
                )

        elapsed_total = time.perf_counter() - t0
        final_fp = self.model.frozen_backbone_fingerprint()
        fp_immutable = self._initial_frozen_fp == final_fp
        if not fp_immutable:
            raise RuntimeError("Frozen EAST source backbone fingerprint mutated during J-TEXT stream!")

        ldir = Path(ledger_dir).resolve()
        ldir.mkdir(parents=True, exist_ok=True)
        ledger_stem = ldir / "JTEXT_1733"
        write_sealed_ledger(ledger_stem, issued_records, scored_records)
        iss_path = ldir / "JTEXT_1733_issued.jsonl.gz"
        sco_path = ldir / "JTEXT_1733_scored.jsonl.gz"
        ledger_audit = verify_sealed_ledger_jtext(
            iss_path,
            sco_path,
            verify_against_raw_hdf5=verify_raw_hdf5,
            deadline_ms=self.deadline_ms,
            near_upper_ms=self.near_upper_ms,
            expected_n_shots=len(eval_ids),
            data_root=data_root,
        )

        metrics = summarize_jtext_metrics(
            scored_records,
            test220_ids=self.store.jtext_test220_ids,
            deadline_ms=self.deadline_ms,
            near_upper_ms=self.near_upper_ms,
        )
        wm_diag = self._wm_tracker.summarize()
        wm_diag["max_reset_err"] = float(self._max_reset_err)
        wm_diag["ttt_chunk_steps"] = int(self.model.cfg.ttt_chunk_steps)
        wm_diag["ttt_update_every_n_chunks"] = int(self.model.cfg.ttt_update_every_n_chunks)
        wm_diag["ttt_max_updates"] = int(self.model.cfg.ttt_max_updates)

        runtime_stats = {
            "arm": f"PhysTT-WM_{self.ablation_mode}",
            "ablation_mode": self.ablation_mode,
            "family": "pure_transformer_wm_ttt",
            "n_eval_shots": len(eval_ids),
            "horizon_ms": self.horizon_ms,
            "stride": self.stride,
            "deadline_ms": self.deadline_ms,
            "ttt_chunk_steps": int(self.model.cfg.ttt_chunk_steps),
            "ttt_update_every_n_chunks": int(self.model.cfg.ttt_update_every_n_chunks),
            "ttt_max_updates": int(self.model.cfg.ttt_max_updates),
            "param_count": int(self.model.param_count),
            "elapsed_sec": float(elapsed_total),
            "mean_predict_ms": float(np.mean(pred_latencies)) if pred_latencies else 0.0,
            "p95_predict_ms": float(np.percentile(pred_latencies, 95)) if pred_latencies else 0.0,
            "cuda_vram_peak_mb": _vram_peak_mb(),
            "rss_mb": _rss_mb(),
            "n_refits": int(self._refit_count),
            "recal_total_shots": int(self._recal_total),
            "final_version": int(self.model.version),
            "max_reset_err": float(self._max_reset_err),
            "fast_hygiene_violations": int(self._fast_hygiene_violations),
            "isolation_violations": int(self._isolation_violations),
            "component_additivity_max_err": float(self._additivity_max_err),
            "frozen_backbone_immutable": bool(fp_immutable),
            "frozen_backbone_fingerprint": final_fp,
            "wm_ttt_n_params_updated_max": int(max(self._ttt_params_list)) if self._ttt_params_list else 0,
            "wm_ttt_n_steps_mean": float(np.mean(self._ttt_steps_list)) if self._ttt_steps_list else 0.0,
            "wm_ttt_delta_l2_norm_mean": float(np.mean(self._ttt_l2_list)) if self._ttt_l2_list else 0.0,
        }

        save_json(ldir / "JTEXT_1733_wm_diag.json", wm_diag)
        save_json(ldir / "JTEXT_1733_runtime.json", runtime_stats)
        return {
            "arm": f"PhysTT-WM_{self.ablation_mode}",
            "mode": self.ablation_mode,
            "family": "pure_transformer_wm_ttt",
            "protocol": "EAST_to_JTEXT_zero_leakage_gt10ms",
            "scales_fingerprint": self.store.east_scales.fingerprint(),
            "wm_overrides": self.wm_overrides,
            "metrics": metrics,
            "runtime": runtime_stats,
            "ledger": ledger_audit,
            "wm_diagnostics": wm_diag,
        }


# ---------------------------------------------------------------------------
# Stage 4: Comparable Chronological Tree SOTA Baselines on EAST-Scaled phys65
# ---------------------------------------------------------------------------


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


def _make_2fold_mask(shot_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq = np.unique(shot_ids)
    f0 = set(uniq[0::2].tolist())
    m0 = np.array([int(s) in f0 for s in shot_ids], dtype=bool)
    return m0, ~m0


def _make_oof_scorer_65(
    f0_set: set[int],
    score_m0: Callable[[np.ndarray], np.ndarray],
    score_m1: Callable[[np.ndarray], np.ndarray],
) -> Callable[..., np.ndarray]:
    """2-fold OOF scorer compatible with `T6SmoothOOFLogitPIDPolicy.recalibrate` on full `phys65`."""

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
                out[a:b] = fn(X_all[a:b, :N_FEATURES_V5])
            return out
        if shot_ids is not None:
            starts = np.concatenate([[0], np.flatnonzero(np.diff(shot_ids) != 0) + 1, [n]])
            for k in range(len(starts) - 1):
                a, b = int(starts[k]), int(starts[k + 1])
                fn = score_m1 if int(shot_ids[a]) in f0_set else score_m0
                out[a:b] = fn(X_all[a:b, :N_FEATURES_V5])
            return out
        return score_m0(X_all[:, :N_FEATURES_V5])

    return _oof_scorer


def _sample_tabular_phys65_shot(
    sd: PhysV5ShotData,
    out: ShotOutcome,
    *,
    deadline_ms: float,
    precursor_ms: float,
    max_pos: int = 24,
    max_neg: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract strictly eligible `phys65` frames from one revealed shot."""
    n = len(sd.times_grid)
    if n == 0:
        return (
            np.empty((0, N_FEATURES_V5), dtype=np.float32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    X65 = sd.X[:, :N_FEATURES_V5]
    if out.is_disrupt and out.down_time is not None:
        lead_ms = (float(out.down_time) - sd.times_grid) * 1000.0
        pos_mask = (lead_ms > deadline_ms) & (lead_ms <= max(precursor_ms, deadline_ms + 30.0))
        if not np.any(pos_mask):
            elig = eligible_mask(sd.times_grid, out.down_time, deadline_ms=deadline_ms)
            e_idx = np.flatnonzero(elig)
            pos_idx = e_idx[-min(8, len(e_idx)) :] if len(e_idx) > 0 else np.empty(0, dtype=np.int64)
        else:
            pos_idx = _even_sample(pos_mask, max_pos)
        neg_mask = lead_ms > max(precursor_ms + 250.0, 500.0)
        neg_idx = _even_sample(neg_mask, max_neg // 2) if np.any(neg_mask) else np.empty(0, dtype=np.int64)
        idx = np.concatenate([pos_idx, neg_idx]).astype(np.int64)
        y = np.concatenate([np.ones(len(pos_idx), dtype=np.int64), np.zeros(len(neg_idx), dtype=np.int64)])
        w = np.ones(len(idx), dtype=np.float64) / max(1, len(idx))
        return X65[idx], y, w

    idx = _even_sample(np.ones(n, dtype=bool), max_neg)
    y = np.zeros(len(idx), dtype=np.int64)
    w = np.ones(len(idx), dtype=np.float64) / max(1, len(idx))
    return X65[idx], y, w


def _compute_val_peaks_65(
    east_val: Sequence[tuple[PhysV5ShotData, ShotOutcome]],
    scorer: Callable[[PhysV5ShotData], np.ndarray],
) -> tuple[np.ndarray, float, float]:
    peaks: list[float] = []
    for sd, out in east_val:
        if out.is_disrupt or len(sd.times_grid) == 0:
            continue
        sc = np.asarray(scorer(sd), dtype=np.float64)
        if len(sc) > 0 and np.all(np.isfinite(sc)):
            peaks.append(float(np.max(sc)))
    arr = np.asarray(peaks, dtype=np.float64) if peaks else np.array([-2.0, -1.0, 0.0, 0.5, 1.0])
    return arr, float(np.mean(arr)), max(0.25, float(np.std(arr)))


def _should_refit_reverse(rank: int, n_pos: int, n_neg: int, last_rank: int) -> bool:
    if n_pos < 4 or n_neg < 8:
        return False
    if last_rank == 0:
        return True
    gap = 32 if rank < 220 else (56 if rank < 700 else 84)
    return (rank - last_rank) >= gap


class SourceScaler65:
    """Source-only median/IQR robust scaler fitted strictly on EAST train `phys65` (0 J-TEXT)."""

    def __init__(self) -> None:
        self.med: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> SourceScaler65:
        arr = np.asarray(X[:, :N_FEATURES_V5], dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        med = np.nanmedian(arr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        q75 = np.nanpercentile(arr, 75, axis=0)
        q25 = np.nanpercentile(arr, 25, axis=0)
        iqr = np.where(np.isfinite(q75 - q25), q75 - q25, 1.0)
        self.med = med.astype(np.float32)
        self.scale = np.maximum(iqr / 1.349, 1e-2).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.med is not None and self.scale is not None
        arr = np.asarray(X[:, :N_FEATURES_V5], dtype=np.float32)
        filled = np.where(np.isfinite(arr), arr, self.med[None, :])
        return np.clip((filled - self.med[None, :]) / self.scale[None, :], -8.0, 8.0).astype(np.float32)


class BaseReverseTreeAdapter:
    """Common interface for EAST -> J-TEXT chronological Tree SOTA baselines on `phys65`."""

    name: str
    family: str
    version: int = 0

    def source_stats(self) -> tuple[np.ndarray, float, float]:
        raise NotImplementedError

    def score_shot(self, sd: PhysV5ShotData) -> np.ndarray:
        raise NotImplementedError

    def reveal_shot(
        self,
        sid: int,
        sd: PhysV5ShotData,
        out: ShotOutcome,
        rank: int,
    ) -> tuple[Callable[..., np.ndarray], int] | None:
        return None


class PhysTreeGBDTReverseAdapter(BaseReverseTreeAdapter):
    """Physics-monotone LightGBM/HistGBDT chronological adapter on EAST-scaled `phys65`."""

    def __init__(
        self,
        east_train: Sequence[tuple[PhysV5ShotData, ShotOutcome]],
        east_val: Sequence[tuple[PhysV5ShotData, ShotOutcome]],
        *,
        seed: int = DEFAULT_SEED,
        n_jobs: int = 6,
        source_deadline_ms: float = SOURCE_DEADLINE_MS,
        target_deadline_ms: float = TARGET_DEADLINE_MS,
        n_estimators: int = 180,
    ) -> None:
        self.name = "PhysTree_GBDT"
        self.family = "tree_sota_lgbm_monotone" if HAS_LGBM else "tree_sota_histgbdt_monotone"
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.source_deadline_ms = float(source_deadline_ms)
        self.target_deadline_ms = float(target_deadline_ms)
        self.n_estimators = int(n_estimators)
        self.version = 0
        self._buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        self._n_pos = 0
        self._n_neg = 0
        self._last_refit_rank = 0

        xs, ys, ws = [], [], []
        for sd, out in east_train:
            xb, yb, wb = _sample_tabular_phys65_shot(
                sd, out, deadline_ms=self.source_deadline_ms, precursor_ms=300.0
            )
            if len(xb) > 0:
                xs.append(xb)
                ys.append(yb)
                ws.append(wb)
        X_src = np.concatenate(xs, axis=0)
        y_src = np.concatenate(ys, axis=0)
        w_src = np.concatenate(ws, axis=0)

        rng = np.random.default_rng(self.seed)
        if len(X_src) > 12000:
            pick = rng.choice(len(X_src), size=12000, replace=False)
            self.X_src, self.y_src, self.w_src = X_src[pick], y_src[pick], w_src[pick]
        else:
            self.X_src, self.y_src, self.w_src = X_src, y_src, w_src

        self.model = self._fit_gbdt(X_src, y_src, w_src, seed_offset=0)
        self._src_peaks, self._src_mu, self._src_std = _compute_val_peaks_65(east_val, self.score_shot)

    def _fit_gbdt(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, *, seed_offset: int = 0) -> Any:
        wn = _normalize_class_weights(y, w)
        Xf = np.where(np.isfinite(X[:, :N_FEATURES_V5]), X[:, :N_FEATURES_V5], 0.0).astype(np.float32)
        if HAS_LGBM and lgb is not None:
            clf = lgb.LGBMClassifier(
                boosting_type="gbdt",
                n_estimators=self.n_estimators,
                learning_rate=0.05,
                num_leaves=23,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=5.5,
                min_child_samples=15,
                monotone_constraints=list(MONOTONE_CONSTRAINTS_V5),
                n_jobs=self.n_jobs,
                random_state=self.seed + seed_offset,
                verbose=-1,
            )
            clf.fit(Xf, y.astype(int), sample_weight=wn)
            return clf
        clf_h = HistGradientBoostingClassifier(
            max_iter=self.n_estimators,
            learning_rate=0.05,
            max_leaf_nodes=23,
            max_depth=6,
            l2_regularization=5.5,
            min_samples_leaf=15,
            monotonic_cst=list(MONOTONE_CONSTRAINTS_V5),
            random_state=self.seed + seed_offset,
        )
        clf_h.fit(Xf, y.astype(int), sample_weight=wn)
        return clf_h

    def _score_matrix(self, model: Any, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        Xf = np.where(np.isfinite(X[:, :N_FEATURES_V5]), X[:, :N_FEATURES_V5], 0.0).astype(np.float32)
        if HAS_LGBM and lgb is not None and isinstance(model, lgb.LGBMClassifier):
            raw = np.asarray(model.predict(Xf, raw_score=True), dtype=np.float64)
        else:
            raw = np.asarray(model.decision_function(Xf), dtype=np.float64)
        return np.clip(raw, -15.0, 15.0)

    def source_stats(self) -> tuple[np.ndarray, float, float]:
        return self._src_peaks, self._src_mu, self._src_std

    def score_shot(self, sd: PhysV5ShotData) -> np.ndarray:
        return self._score_matrix(self.model, sd.X)

    def reveal_shot(
        self,
        sid: int,
        sd: PhysV5ShotData,
        out: ShotOutcome,
        rank: int,
    ) -> tuple[Callable[..., np.ndarray], int] | None:
        xb, yb, wb = _sample_tabular_phys65_shot(
            sd, out, deadline_ms=self.target_deadline_ms, precursor_ms=220.0
        )
        if len(xb) > 0:
            self._buf.append((int(sid), xb, yb, wb))
            if len(self._buf) > 420:
                self._buf.pop(0)
            if out.is_disrupt:
                self._n_pos += 1
            else:
                self._n_neg += 1
        if not _should_refit_reverse(rank, self._n_pos, self._n_neg, self._last_refit_rank):
            return None

        n_b = len(self._buf)
        xs, ys, ws, sids = [], [], [], []
        for idx, (s_i, x_i, y_i, w_i) in enumerate(self._buf):
            decay = math.exp(-((n_b - 1) - idx) / 140.0)
            xs.append(x_i)
            ys.append(y_i)
            ws.append(w_i * decay)
            sids.append(np.full(len(x_i), s_i, dtype=np.int64))
        X_t = np.concatenate(xs, axis=0)
        y_t = np.concatenate(ys, axis=0)
        w_t = np.concatenate(ws, axis=0)
        sid_t = np.concatenate(sids, axis=0)

        src_scale = 0.25 * float(np.sum(w_t)) / max(1e-6, float(np.sum(self.w_src)))
        self.model = self._fit_gbdt(
            np.concatenate([self.X_src, X_t], axis=0),
            np.concatenate([self.y_src, y_t], axis=0),
            np.concatenate([self.w_src * src_scale, w_t], axis=0),
            seed_offset=self.version + 1,
        )

        m0, m1 = _make_2fold_mask(sid_t)
        oof_models: list[Any] = []
        for fi, mask in enumerate((m0, m1)):
            if np.any(y_t[mask] == 1) and np.any(y_t[mask] == 0):
                sc_f = 0.25 * float(np.sum(w_t[mask])) / max(1e-6, float(np.sum(self.w_src)))
                oof_models.append(
                    self._fit_gbdt(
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
            _make_oof_scorer_65(
                f0_set,
                lambda x_s, m=oof_models[0]: self._score_matrix(m, x_s),
                lambda x_s, m=oof_models[1]: self._score_matrix(m, x_s),
            ),
            self.version,
        )


class DPRFRea2019ReverseAdapter(BaseReverseTreeAdapter):
    """Faithful DPRF (Rea 2019 NF) adapted symmetrically for `EAST (>30ms) -> J-TEXT (>10ms)`."""

    def __init__(
        self,
        east_train: Sequence[tuple[PhysV5ShotData, ShotOutcome]],
        east_val: Sequence[tuple[PhysV5ShotData, ShotOutcome]],
        scaler: SourceScaler65,
        *,
        seed: int = DEFAULT_SEED,
        n_jobs: int = 6,
        source_deadline_ms: float = SOURCE_DEADLINE_MS,
        target_deadline_ms: float = TARGET_DEADLINE_MS,
        n_estimators: int = 200,
    ) -> None:
        self.name = "DPRF_Rea2019"
        self.family = "published_rf_baseline"
        self.scaler = scaler
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.source_deadline_ms = float(source_deadline_ms)
        self.target_deadline_ms = float(target_deadline_ms)
        self.n_estimators = int(n_estimators)
        self.version = 0
        self._buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        self._n_pos = 0
        self._n_neg = 0
        self._last_refit_rank = 0

        xs, ys, ws = [], [], []
        for sd, out in east_train:
            xb, yb, wb = _sample_tabular_phys65_shot(
                sd, out, deadline_ms=self.source_deadline_ms, precursor_ms=300.0
            )
            if len(xb) > 0:
                xs.append(xb)
                ys.append(yb)
                ws.append(wb)
        X_src = np.concatenate(xs, axis=0)
        y_src = np.concatenate(ys, axis=0)
        w_src = np.concatenate(ws, axis=0)

        rng = np.random.default_rng(self.seed)
        if len(X_src) > 12000:
            pick = rng.choice(len(X_src), size=12000, replace=False)
            self.X_src, self.y_src, self.w_src = X_src[pick], y_src[pick], w_src[pick]
        else:
            self.X_src, self.y_src, self.w_src = X_src, y_src, w_src

        self.model = self._fit_rf(X_src, y_src, w_src, seed_offset=0)
        self._src_peaks, self._src_mu, self._src_std = _compute_val_peaks_65(
            east_val, lambda sd: self._score_matrix(self.model, sd.X, startup_damp_steps=100)
        )

    def _fit_rf(
        self, X: np.ndarray, y: np.ndarray, w: np.ndarray, *, seed_offset: int = 0
    ) -> RandomForestClassifier:
        Xp = self.scaler.transform(X)
        wn = _normalize_class_weights(y, w)
        clf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=14,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=self.n_jobs,
            random_state=self.seed + seed_offset,
        )
        clf.fit(Xp, y.astype(int), sample_weight=wn)
        return clf

    def _score_matrix(
        self,
        model: RandomForestClassifier,
        X: np.ndarray,
        *,
        startup_damp_steps: int = 12,
    ) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        prob = model.predict_proba(self.scaler.transform(X))[:, 1]
        return causal_hysteresis_score(
            prob,
            smooth_win=3,
            p_hi=0.60,
            p_lo=0.35,
            persist_steps=4,
            startup_damp_steps=int(startup_damp_steps),
        )

    def source_stats(self) -> tuple[np.ndarray, float, float]:
        return self._src_peaks, self._src_mu, self._src_std

    def score_shot(self, sd: PhysV5ShotData) -> np.ndarray:
        # J-TEXT pulse duration is ~1/8 of EAST -> 60 ms startup damping (12 steps at stride=5 ms)
        return self._score_matrix(self.model, sd.X, startup_damp_steps=12)

    def reveal_shot(
        self,
        sid: int,
        sd: PhysV5ShotData,
        out: ShotOutcome,
        rank: int,
    ) -> tuple[Callable[..., np.ndarray], int] | None:
        xb, yb, wb = _sample_tabular_phys65_shot(
            sd, out, deadline_ms=self.target_deadline_ms, precursor_ms=220.0
        )
        if len(xb) > 0:
            self._buf.append((int(sid), xb, yb, wb))
            if len(self._buf) > 420:
                self._buf.pop(0)
            if out.is_disrupt:
                self._n_pos += 1
            else:
                self._n_neg += 1
        if not _should_refit_reverse(rank, self._n_pos, self._n_neg, self._last_refit_rank):
            return None

        n_b = len(self._buf)
        xs, ys, ws, sids = [], [], [], []
        for idx, (s_i, x_i, y_i, w_i) in enumerate(self._buf):
            decay = math.exp(-((n_b - 1) - idx) / 140.0)
            xs.append(x_i)
            ys.append(y_i)
            ws.append(w_i * decay)
            sids.append(np.full(len(x_i), s_i, dtype=np.int64))
        X_t = np.concatenate(xs, axis=0)
        y_t = np.concatenate(ys, axis=0)
        w_t = np.concatenate(ws, axis=0)
        sid_t = np.concatenate(sids, axis=0)

        src_scale = 0.25 * float(np.sum(w_t)) / max(1e-6, float(np.sum(self.w_src)))
        self.model = self._fit_rf(
            np.concatenate([self.X_src, X_t], axis=0),
            np.concatenate([self.y_src, y_t], axis=0),
            np.concatenate([self.w_src * src_scale, w_t], axis=0),
            seed_offset=self.version + 1,
        )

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
            _make_oof_scorer_65(
                f0_set,
                lambda x_s, m=oof_models[0]: self._score_matrix(m, x_s, startup_damp_steps=12),
                lambda x_s, m=oof_models[1]: self._score_matrix(m, x_s, startup_damp_steps=12),
            ),
            self.version,
        )


class SCORALDARTShen2026ReverseAdapter(BaseReverseTreeAdapter):
    """Faithful Shen 2024/2026 (FLS + Causal EFD + S-CORAL + LightGBM-DART) for `EAST -> J-TEXT`."""

    def __init__(
        self,
        east_train: Sequence[tuple[PhysV5ShotData, ShotOutcome]],
        east_val: Sequence[tuple[PhysV5ShotData, ShotOutcome]],
        *,
        seed: int = DEFAULT_SEED,
        n_jobs: int = 6,
        source_deadline_ms: float = SOURCE_DEADLINE_MS,
        target_deadline_ms: float = TARGET_DEADLINE_MS,
        n_estimators: int = 160,
    ) -> None:
        self.name = "SCORAL_DART_Shen2026"
        self.family = "published_scoral_dart_baseline"
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.source_deadline_ms = float(source_deadline_ms)
        self.target_deadline_ms = float(target_deadline_ms)
        self.n_estimators = int(n_estimators)
        self.version = 0
        self._buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        self._n_pos = 0
        self._n_neg = 0
        self._last_refit_rank = 0

        # 1. Fit FLS detector strictly on EAST train non-disruptive shots
        safe_east = [sd.X[:, :N_FEATURES_V5] for sd, out in east_train if (not out.is_disrupt) and len(sd.times_grid) > 0]
        self.fls = FLSOnsetDetector(n_components=18, quantile=0.975, persist_steps=3, min_ms=25.0, max_ms=300.0)
        self.fls.fit(safe_east)

        # 2. Compute EAST source EFD moments strictly on EAST train
        all_east_samples = np.concatenate(
            [sd.X[_even_sample(np.ones(len(sd.times_grid), dtype=bool), 16), :N_FEATURES_V5] for sd, _ in east_train if len(sd.times_grid) > 0],
            axis=0,
        )
        self.src_mu = np.nanmean(all_east_samples, axis=0).astype(np.float64)
        self.src_mu = np.where(np.isfinite(self.src_mu), self.src_mu, 0.0)
        self.src_std = np.maximum(np.nanstd(all_east_samples, axis=0).astype(np.float64), 1e-2)
        self.src_std = np.where(np.isfinite(self.src_std), self.src_std, 1.0)

        # Strictly causal running J-TEXT target EFD moments (updated post-reveal only)
        self._tgt_count = 0
        self._tgt_sum = np.zeros(N_FEATURES_V5, dtype=np.float64)
        self._tgt_sq_sum = np.zeros(N_FEATURES_V5, dtype=np.float64)
        self.tgt_mu = self.src_mu.copy()
        self.tgt_std = self.src_std.copy()

        # 3. Extract FLS-labeled EAST source frames in source EFD coordinates
        xs, ys, ws = [], [], []
        for sd, out in east_train:
            if out.is_disrupt and out.down_time is not None:
                onset_ms, _ = self.fls.detect_onset_ms(sd.times_grid, sd.X[:, :N_FEATURES_V5], float(out.down_time), fallback_ms=140.0)
                prec_ms = max(onset_ms, self.source_deadline_ms + 40.0)
            else:
                prec_ms = 280.0
            x_raw, y_s, w_s = _sample_tabular_phys65_shot(
                sd, out, deadline_ms=self.source_deadline_ms, precursor_ms=prec_ms
            )
            if len(x_raw) > 0:
                xs.append(self._efd_z(x_raw, mu=self.src_mu, std=self.src_std))
                ys.append(y_s)
                ws.append(w_s)
        X_src_z = np.concatenate(xs, axis=0)
        y_src = np.concatenate(ys, axis=0)
        w_src = np.concatenate(ws, axis=0)

        rng = np.random.default_rng(self.seed)
        if len(X_src_z) > 10000:
            pick = rng.choice(len(X_src_z), size=10000, replace=False)
            self.X_src_z, self.y_src, self.w_src = X_src_z[pick], y_src[pick], w_src[pick]
        else:
            self.X_src_z, self.y_src, self.w_src = X_src_z, y_src, w_src

        self.model = self._fit_dart(X_src_z, y_src, w_src, seed_offset=0)
        self._src_peaks, self._src_mu_v, self._src_std_v = _compute_val_peaks_65(
            east_val, lambda sd: self._score_matrix(self.model, sd.X, self.src_mu, self.src_std)
        )

    def _efd_z(self, X: np.ndarray, *, mu: np.ndarray, std: np.ndarray) -> np.ndarray:
        arr = np.asarray(X[:, :N_FEATURES_V5], dtype=np.float64)
        filled = np.where(np.isfinite(arr), arr, mu[None, :])
        return np.clip((filled - mu[None, :]) / std[None, :], -8.0, 8.0).astype(np.float32)

    def _fit_dart(self, X_z: np.ndarray, y: np.ndarray, w: np.ndarray, *, seed_offset: int = 0) -> Any:
        wn = _normalize_class_weights(y, w)
        if HAS_LGBM and lgb is not None:
            clf = lgb.LGBMClassifier(
                boosting_type="dart",
                drop_rate=0.10,
                max_drop=20,
                n_estimators=self.n_estimators,
                learning_rate=0.06,
                num_leaves=27,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                min_child_samples=15,
                n_jobs=self.n_jobs,
                random_state=self.seed + seed_offset,
                verbose=-1,
            )
            clf.fit(X_z, y.astype(int), sample_weight=wn)
            return clf
        clf_h = HistGradientBoostingClassifier(
            max_iter=self.n_estimators,
            learning_rate=0.06,
            max_leaf_nodes=27,
            max_depth=6,
            l2_regularization=5.0,
            min_samples_leaf=15,
            random_state=self.seed + seed_offset,
        )
        clf_h.fit(X_z, y.astype(int), sample_weight=wn)
        return clf_h

    def _score_matrix(self, model: Any, X: np.ndarray, mu: np.ndarray, std: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        Xz = self._efd_z(X, mu=mu, std=std)
        if HAS_LGBM and lgb is not None and isinstance(model, lgb.LGBMClassifier):
            raw = np.asarray(model.predict(Xz, raw_score=True), dtype=np.float64)
        else:
            raw = np.asarray(model.decision_function(Xz), dtype=np.float64)
        return np.clip(raw, -15.0, 15.0)

    def source_stats(self) -> tuple[np.ndarray, float, float]:
        return self._src_peaks, self._src_mu_v, self._src_std_v

    def score_shot(self, sd: PhysV5ShotData) -> np.ndarray:
        return self._score_matrix(self.model, sd.X, self.tgt_mu, self.tgt_std)

    def _update_causal_efd(self, sd: PhysV5ShotData) -> None:
        if len(sd.times_grid) == 0:
            return
        pick = _even_sample(np.ones(len(sd.times_grid), dtype=bool), 20)
        arr = np.asarray(sd.X[pick, :N_FEATURES_V5], dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, self.tgt_mu[None, :])
        self._tgt_count += len(arr)
        self._tgt_sum += np.sum(arr, axis=0)
        self._tgt_sq_sum += np.sum(arr * arr, axis=0)
        raw_mu = self._tgt_sum / max(1, self._tgt_count)
        raw_var = np.maximum(self._tgt_sq_sum / max(1, self._tgt_count) - raw_mu * raw_mu, 1e-4)
        raw_std = np.sqrt(raw_var)
        n_eff_shots = self._tgt_count / 20.0
        alpha = float(n_eff_shots / (n_eff_shots + 10.0))
        self.tgt_mu = (1.0 - alpha) * self.src_mu + alpha * raw_mu
        self.tgt_std = np.maximum((1.0 - alpha) * self.src_std + alpha * raw_std, 1e-2)

    def reveal_shot(
        self,
        sid: int,
        sd: PhysV5ShotData,
        out: ShotOutcome,
        rank: int,
    ) -> tuple[Callable[..., np.ndarray], int] | None:
        self._update_causal_efd(sd)
        if out.is_disrupt and out.down_time is not None:
            onset_ms, _ = self.fls.detect_onset_ms(
                sd.times_grid, sd.X[:, :N_FEATURES_V5], float(out.down_time), fallback_ms=110.0
            )
            prec_ms = max(onset_ms, self.target_deadline_ms + 30.0)
        else:
            prec_ms = 220.0
        x_raw, y_s, w_s = _sample_tabular_phys65_shot(
            sd, out, deadline_ms=self.target_deadline_ms, precursor_ms=prec_ms
        )
        if len(x_raw) > 0:
            self._buf.append((int(sid), x_raw, y_s, w_s))
            if len(self._buf) > 420:
                self._buf.pop(0)
            if out.is_disrupt:
                self._n_pos += 1
            else:
                self._n_neg += 1
        if not _should_refit_reverse(rank, self._n_pos, self._n_neg, self._last_refit_rank):
            return None

        mu_snap = self.tgt_mu.copy()
        std_snap = self.tgt_std.copy()
        n_b = len(self._buf)
        xs, ys, ws, sids = [], [], [], []
        for idx, (s_i, x_i, y_i, w_i) in enumerate(self._buf):
            decay = math.exp(-((n_b - 1) - idx) / 140.0)
            xs.append(self._efd_z(x_i, mu=mu_snap, std=std_snap))
            ys.append(y_i)
            ws.append(w_i * decay)
            sids.append(np.full(len(x_i), s_i, dtype=np.int64))
        X_t = np.concatenate(xs, axis=0)
        y_t = np.concatenate(ys, axis=0)
        w_t = np.concatenate(ws, axis=0)
        sid_t = np.concatenate(sids, axis=0)

        def _align_src(X_tgt_f: np.ndarray, y_tgt_f: np.ndarray, n_pf: int, n_nf: int) -> np.ndarray:
            if n_pf >= 6 and n_nf >= 8:
                aligner = SCoralAligner(reg=0.25, shrink_k=20.0, max_cov_dim=48)
                aligner.fit(
                    self.X_src_z,
                    self.y_src.astype(int),
                    X_tgt_f,
                    y_tgt_f.astype(int),
                    tgt_shots_per_class={0: n_nf, 1: n_pf},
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
        oof_models: list[Any] = []
        for fi, mask in enumerate((m0, m1)):
            if np.any(y_t[mask] == 1) and np.any(y_t[mask] == 0):
                X_sa = _align_src(X_t[mask], y_t[mask], max(1, self._n_pos // 2), max(1, self._n_neg // 2))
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
            _make_oof_scorer_65(
                f0_set,
                lambda x_s, m=oof_models[0], mu=mu_snap, st=std_snap: self._score_matrix(m, x_s, mu, st),
                lambda x_s, m=oof_models[1], mu=mu_snap, st=std_snap: self._score_matrix(m, x_s, mu, st),
            ),
            self.version,
        )


def build_reverse_tree_baseline(
    arm_name: str,
    east_train: Sequence[tuple[PhysV5ShotData, ShotOutcome]],
    east_val: Sequence[tuple[PhysV5ShotData, ShotOutcome]],
    scaler: SourceScaler65,
    *,
    seed: int = DEFAULT_SEED,
    n_jobs: int = 6,
    n_estimators: int | None = None,
) -> BaseReverseTreeAdapter:
    if arm_name == "PhysTree_GBDT":
        kw: dict[str, Any] = {"seed": seed, "n_jobs": n_jobs}
        if n_estimators is not None:
            kw["n_estimators"] = int(n_estimators)
        return PhysTreeGBDTReverseAdapter(east_train, east_val, **kw)
    if arm_name == "DPRF_Rea2019":
        kw = {"seed": seed, "n_jobs": n_jobs}
        if n_estimators is not None:
            kw["n_estimators"] = int(n_estimators)
        return DPRFRea2019ReverseAdapter(east_train, east_val, scaler, **kw)
    if arm_name == "SCORAL_DART_Shen2026":
        kw = {"seed": seed, "n_jobs": n_jobs}
        if n_estimators is not None:
            kw["n_estimators"] = int(n_estimators)
        return SCORALDARTShen2026ReverseAdapter(east_train, east_val, **kw)
    raise ValueError(f"Unknown baseline arm={arm_name!r}; valid={BASELINE_ARMS}")


def run_reverse_baseline_stream(
    adapter: BaseReverseTreeAdapter,
    store: ReverseTransferDataStore,
    *,
    ledger_dir: Path,
    shot_ids: Sequence[int] | None = None,
    deadline_ms: float = TARGET_DEADLINE_MS,
    near_upper_ms: float = TARGET_NEAR_UPPER_MS,
    verify_raw_hdf5: bool = False,
    data_root: Path | None = None,
    progress_every: int = 500,
) -> dict[str, Any]:
    """Run one Tree SOTA baseline chronologically on J-TEXT with identical T6 PID & SHA-256 ledger."""
    eval_ids = [int(s) for s in (store.jtext_all_ids if shot_ids is None else shot_ids)]
    t0 = time.perf_counter()
    jt_spec = get_tokamak_spec(TARGET_DEVICE)
    if abs(float(jt_spec.timely_deadline_ms) - float(deadline_ms)) > 1e-6:
        jt_spec = TokamakSpec(**{**jt_spec.__dict__, "timely_deadline_ms": float(deadline_ms)})

    tcfg = ThresholdConfig(**{**JTEXT_T6_DEFAULTS, "deadline_ms": float(deadline_ms)})
    src_peaks, src_mu, src_std = adapter.source_stats()
    policy = make_threshold_policy(
        tcfg.policy_name,
        tcfg,
        source_peaks=src_peaks,
        source_normal_mean=src_mu,
        source_normal_std=src_std,
        device_spec=jt_spec,
    )

    issued_records: list[dict[str, Any]] = []
    scored_records: list[dict[str, Any]] = []
    pred_latencies: list[float] = []
    refit_count = 0
    recal_total = 0

    for rank, sid in enumerate(eval_ids, 1):
        t_shot = time.perf_counter()
        sd = store.jtext_phys[int(sid)]
        t_grid = sd.times_grid

        lock_info = policy.lock(rank, ip_band="unknown")
        tau_warn = float(lock_info.get("tau_warn", lock_info.get("line", 0.0)))
        raw_scores = np.asarray(adapter.score_shot(sd), dtype=np.float64)

        if len(t_grid) > 0:
            tres = policy.score_shot(
                raw_scores,
                t_grid,
                vde_power=sd.vde_power,
                coherence=sd.coherence,
                ip_band="unknown",
                start_time=float(t_grid[0]),
            )
            diag = dict(policy.last_diagnostics)
            margin_series = np.asarray(policy.last_margin_series, dtype=np.float64)
            comp_margin = (
                np.asarray(diag["composite_margin"], dtype=np.float64) if "composite_margin" in diag else None
            )
            alarm_time = tres.alarm_time
            alarm_idx = tres.alarm_idx
            peak_margin = float(tres.peak_margin)
            trig_branch = str(diag.get("trigger_branch", "none"))
        else:
            alarm_time = None
            alarm_idx = None
            peak_margin = SENTINEL_SCORE
            margin_series = np.empty(0, dtype=np.float64)
            comp_margin = None
            trig_branch = "none"

        pred_ms = (time.perf_counter() - t_shot) * 1000.0
        pred_latencies.append(pred_ms)
        scores_hash = sha256(raw_scores.tobytes()).hexdigest()[:16]

        # Seal pre-reveal receipt strictly BEFORE accessing outcome
        issued_rec: dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
            "device": TARGET_DEVICE,
            "is_warmup": False,
            "alarm_time": None if alarm_time is None else float(alarm_time),
            "alarm_idx": None if alarm_idx is None else int(alarm_idx),
            "threshold": float(tau_warn) if math.isfinite(tau_warn) else None,
            "ip_band_causal": str(sd.ip_band),
            "shot_peak": float(peak_margin) if math.isfinite(peak_margin) else SENTINEL_SCORE,
            "trigger_branch": trig_branch,
            "model_version": int(adapter.version),
            "n_grid_steps": len(t_grid),
            "scores_sha256": scores_hash,
            "predict_ms": float(pred_ms),
        }
        _assert_no_forbidden_issued_keys(issued_rec, context=f"{adapter.name}:shot={sid}")

        # Reveal ground truth outcome & exact >10ms Decimal classification
        out = store.jtext_outcomes[int(sid)]
        down_time = out.down_time if out.is_disrupt else None
        kind, lead_ms = classify_alarm(
            alarm_time,
            down_time,
            deadline_ms=deadline_ms,
            near_upper_ms=near_upper_ms,
        )

        if len(t_grid) > 0:
            elig = eligible_mask(t_grid, down_time, deadline_ms=deadline_ms)
            if np.any(elig):
                q_s = causal_ewma_1d(t_grid, raw_scores, tcfg.ewma_tau_ms)
                env2 = _two_step_envelope(q_s)
                timely_peak = float(np.max(env2[elig]))
                margin_peak = (
                    float(np.max(margin_series[elig]))
                    if len(margin_series) == len(t_grid)
                    else (float(timely_peak - tau_warn) if math.isfinite(tau_warn) else SENTINEL_SCORE)
                )
                comp_peak = (
                    float(np.max(comp_margin[elig]))
                    if comp_margin is not None and len(comp_margin) == len(t_grid)
                    else timely_peak
                )
            else:
                timely_peak = margin_peak = comp_peak = SENTINEL_SCORE
        else:
            timely_peak = margin_peak = comp_peak = SENTINEL_SCORE

        # Strictly post-reveal policy & model updates
        if len(t_grid) > 0 and math.isfinite(peak_margin) and peak_margin > SENTINEL_SCORE + 1.0:
            policy.reveal_and_update(
                is_disrupt=out.is_disrupt,
                peak_margin=peak_margin,
                triggered=(alarm_time is not None),
                ip_band="unknown",
                rank=rank,
                shot_id=int(sid),
                times=t_grid if not out.is_disrupt else None,
                scores=raw_scores if not out.is_disrupt else None,
                X=sd.X if not out.is_disrupt else None,
                vde_power=sd.vde_power if not out.is_disrupt else None,
                coherence=sd.coherence if not out.is_disrupt else None,
                alarm_idx=alarm_idx,
            )
        else:
            policy.reveal_and_update(
                is_disrupt=True,
                peak_margin=0.0,
                triggered=False,
                ip_band="unknown",
                rank=rank,
            )

        refit_happened = False
        recal_n = 0
        refit_res = adapter.reveal_shot(int(sid), sd, out, rank)
        if refit_res is not None:
            oof_scorer, ver = refit_res
            recal_n = int(policy.recalibrate(oof_scorer, int(ver)))
            recal_total += recal_n
            refit_happened = True
            refit_count += 1

        scored_rec: dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
            "device": TARGET_DEVICE,
            "is_warmup": False,
            "is_disrupt": bool(out.is_disrupt),
            "down_time": None if down_time is None else float(down_time),
            "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
            "alarm_time": None if alarm_time is None else float(alarm_time),
            "threshold": float(tau_warn) if math.isfinite(tau_warn) else None,
            "outcome_kind": str(kind),
            "lead_ms": None if lead_ms is None else float(lead_ms),
            "timely_peak": float(timely_peak) if math.isfinite(timely_peak) else SENTINEL_SCORE,
            "margin_peak": float(margin_peak) if math.isfinite(margin_peak) else SENTINEL_SCORE,
            "composite_timely_peak": float(comp_peak) if math.isfinite(comp_peak) else SENTINEL_SCORE,
            "trigger_branch": trig_branch,
            "ip_band_causal": str(sd.ip_band),
            "model_version": int(adapter.version),
            "refit_happened": bool(refit_happened),
            "recal_n": int(recal_n),
            "predict_ms": float(pred_ms),
        }
        issued_records.append(issued_rec)
        scored_records.append(scored_rec)

        if progress_every > 0 and (rank % progress_every == 0 or rank == len(eval_ids)):
            print(
                f"  [Baseline:{adapter.name}] {rank}/{len(eval_ids)} "
                f"refits={refit_count} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    ldir = Path(ledger_dir).resolve()
    ldir.mkdir(parents=True, exist_ok=True)
    stem = ldir / "JTEXT_1733"
    write_sealed_ledger(stem, issued_records, scored_records)
    iss_path = ldir / "JTEXT_1733_issued.jsonl.gz"
    sco_path = ldir / "JTEXT_1733_scored.jsonl.gz"
    ledger_audit = verify_sealed_ledger_jtext(
        iss_path,
        sco_path,
        verify_against_raw_hdf5=verify_raw_hdf5,
        deadline_ms=deadline_ms,
        near_upper_ms=near_upper_ms,
        expected_n_shots=len(eval_ids),
        data_root=data_root,
    )

    metrics = summarize_jtext_metrics(
        scored_records,
        test220_ids=store.jtext_test220_ids,
        deadline_ms=deadline_ms,
        near_upper_ms=near_upper_ms,
    )
    runtime_stats = {
        "arm": adapter.name,
        "family": adapter.family,
        "n_eval_shots": len(eval_ids),
        "deadline_ms": float(deadline_ms),
        "elapsed_sec": float(elapsed),
        "mean_predict_ms": float(np.mean(pred_latencies)) if pred_latencies else 0.0,
        "p95_predict_ms": float(np.percentile(pred_latencies, 95)) if pred_latencies else 0.0,
        "rss_mb": _rss_mb(),
        "n_refits": int(refit_count),
        "recal_total_shots": int(recal_total),
        "final_version": int(adapter.version),
    }
    save_json(ldir / "JTEXT_1733_runtime.json", runtime_stats)
    return {
        "arm": adapter.name,
        "family": adapter.family,
        "protocol": "EAST_to_JTEXT_zero_leakage_gt10ms",
        "scales_fingerprint": store.east_scales.fingerprint(),
        "metrics": metrics,
        "runtime": runtime_stats,
        "ledger": ledger_audit,
    }


# ---------------------------------------------------------------------------
# Stage Runners & Summary / Report Aggregator
# ---------------------------------------------------------------------------


def _parse_csv_selection(raw: str, valid: Sequence[str], *, label: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(valid)
    chosen = [x.strip() for x in raw.split(",") if x.strip()]
    bad = [x for x in chosen if x not in valid]
    if bad:
        raise ValueError(f"Unknown {label}: {bad}; valid={list(valid)}")
    return chosen


def aggregate_reverse_benchmark(results_dir: Path = DEFAULT_RESULTS_DIR) -> dict[str, Any]:
    """Merge all completed WM and Tree baseline JSON artifacts into summary JSON & Markdown report."""
    rdir = Path(results_dir).resolve()
    rdir.mkdir(parents=True, exist_ok=True)
    ordered_keys = [f"PhysTT-WM_{m}" for m in WM_MODES] + list(BASELINE_ARMS)
    arms: dict[str, Any] = {}
    for key in ordered_keys:
        p = rdir / f"metrics_{key}.json"
        if p.exists():
            arms[key] = json.loads(p.read_text(encoding="utf-8"))

    all_verified = bool(arms) and all(
        bool((a.get("ledger") or {}).get("verified"))
        and bool((a.get("ledger") or {}).get("zero_forbidden_keys"))
        and bool((a.get("ledger") or {}).get("exact_decimal_verified"))
        for a in arms.values()
    )
    summary = {
        "benchmark": "Bidirectional Reverse Transfer: EAST (2074/519) -> J-TEXT (1733 chrono, 0 upfront, >10ms)",
        "deadline_ms": TARGET_DEADLINE_MS,
        "all_verified": all_verified,
        "n_arms": len(arms),
        "arms": arms,
    }
    save_json(rdir / "reverse_east_to_jtext_summary.json", summary)

    lines: list[str] = [
        "# Bidirectional Reverse-Transfer Benchmark (`EAST -> J-TEXT`, 1,733 Shots, `>10 ms` Exact Decimal)",
        "",
        "- **Source**: EAST `S2_ext2593` chronological 80/20 (`2,074` train / `519` val, `0` J-TEXT shots, `jtext_normal_rampdown_excl_ms=0.0`)",
        "- **Target**: J-TEXT 1,733 chronological discharges (`378D / 1,355N`, `0` upfront, strict `lead_s > Decimal('0.010')`)",
        "- **Short-pulse WM-TTT**: `ttt_chunk_steps=12` (60 ms), `ttt_update_every_n_chunks=1`, `ttt_max_updates=20`, `max_reset_err == 0.0`",
        f"- **All SHA-256 & Exact-Decimal Ledgers Verified**: `{all_verified}`",
        "",
    ]
    for cohort_key, title in (
        ("full_1733", "Full Chronological J-TEXT Stream (1,733 shots: 378D / 1,355N)"),
        ("cold_50", "Cold-50 (First 50 Chronological J-TEXT Shots)"),
        ("cold_100", "Cold-100 (First 100 Chronological J-TEXT Shots)"),
        ("test220", "TEST220 Subset (`splits/test.txt`, 220 shots)"),
    ):
        lines.extend(
            [
                f"## {title}",
                "",
                "| Arm | D / N | OpTPR (>10ms) | FPR | TSS | AUROC | pAUC10 | TPR@5% | MedLead | SHA256 | MaxResetErr |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|",
            ]
        )
        for key, entry in arms.items():
            sub = (entry.get("metrics") or {}).get(cohort_key) or {}
            led = entry.get("ledger") or {}
            rt = entry.get("runtime") or {}
            med = sub.get("med_lead_ms")
            med_s = "n/a" if med is None else f"{float(med):.0f} ms"
            rst = rt.get("max_reset_err")
            rst_s = "—" if rst is None else f"{float(rst):.1e}"
            ok_s = "PASS" if (led.get("verified") and led.get("exact_decimal_verified")) else "FAIL"
            lines.append(
                f"| `{key}` | {sub.get('D', 0)}/{sub.get('N', 0)} | {_fmt_pct(sub.get('op_tpr'))} "
                f"| {_fmt_pct(sub.get('fpr'))} | {_fmt_f4(sub.get('tss'))} | {_fmt_f4(sub.get('auroc'))} "
                f"| {_fmt_f4(sub.get('pauc10'))} | {_fmt_pct(sub.get('tpr_at_5pct'))} | {med_s} "
                f"| {ok_s} | {rst_s} |"
            )
        lines.append("")

    (rdir / "REVERSE_EAST_TO_JTEXT_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def stage_run_wm(
    *,
    modes: Sequence[str] = WM_MODES,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    horizon_ms: int = DEFAULT_HORIZON_MS,
    stride: int = DEFAULT_STRIDE,
    seed: int = DEFAULT_SEED,
    device: str = "auto",
    verify_raw_hdf5: bool = True,
    data_root: Path | None = None,
    force: bool = False,
    progress_every: int = 250,
    store: ReverseTransferDataStore | None = None,
    source_model: PhysTTWMModel | None = None,
) -> dict[str, Any]:
    """Run selected `PhysTT-WM` modes chronologically on J-TEXT 1,733 (`>10 ms`)."""
    rdir = Path(results_dir).resolve()
    rdir.mkdir(parents=True, exist_ok=True)
    ds = (
        store
        if store is not None
        else ReverseTransferDataStore.load(
            cache_dir,
            horizon_ms=horizon_ms,
            stride=stride,
            load_east=False,
            load_jtext=True,
            load_wm=True,
        )
    )
    if source_model is None:
        ckpt_path, _ = source_checkpoint_paths(rdir, horizon_ms=horizon_ms, stride=stride)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Missing EAST source checkpoint {ckpt_path}; run `--stage train_source` first."
            )
        source_model = PhysTTWMModel.load(
            ckpt_path,
            device_spec=get_tokamak_spec(SOURCE_DEVICE),
            config_overrides={"device": str(device)},
        )

    out: dict[str, Any] = {}
    for mode in modes:
        arm_key = f"PhysTT-WM_{mode}"
        mpath = rdir / f"metrics_{arm_key}.json"
        ldir = rdir / "ledgers" / arm_key
        iss_p = ldir / "JTEXT_1733_issued.jsonl.gz"
        sco_p = ldir / "JTEXT_1733_scored.jsonl.gz"
        if not force and mpath.exists() and iss_p.exists() and sco_p.exists():
            try:
                audit = verify_sealed_ledger_jtext(
                    iss_p,
                    sco_p,
                    verify_against_raw_hdf5=verify_raw_hdf5,
                    expected_n_shots=len(ds.jtext_all_ids),
                    data_root=data_root,
                )
                entry = json.loads(mpath.read_text(encoding="utf-8"))
                entry["ledger"] = audit
                out[arm_key] = entry
                print(f"  [WM RESUMED] {format_arm_line(arm_key, entry['metrics'], entry['runtime'])}", flush=True)
                continue
            except (OSError, ValueError, AssertionError):
                pass

        print(f"\n=== Stage [run_wm]: {arm_key} (EAST -> J-TEXT 1,733, >10 ms) ===", flush=True)
        eng = ReversePhysTTWMEngine(
            source_model,
            ds,
            ablation_mode=mode,
            horizon_ms=horizon_ms,
            stride=stride,
            seed=seed,
            device=device,
        )
        entry = eng.run_stream(
            ledger_dir=ldir,
            verify_raw_hdf5=verify_raw_hdf5,
            data_root=data_root,
            progress_every=progress_every,
        )
        save_json(mpath, entry)
        out[arm_key] = entry
        print("  ==> " + format_arm_line(arm_key, entry["metrics"], entry["runtime"]), flush=True)
        _clear_cuda()

    aggregate_reverse_benchmark(rdir)
    return out


def stage_run_baselines(
    *,
    baselines: Sequence[str] = BASELINE_ARMS,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    horizon_ms: int = DEFAULT_HORIZON_MS,
    stride: int = DEFAULT_STRIDE,
    seed: int = DEFAULT_SEED,
    n_jobs: int = 6,
    verify_raw_hdf5: bool = True,
    data_root: Path | None = None,
    force: bool = False,
    progress_every: int = 500,
    store: ReverseTransferDataStore | None = None,
) -> dict[str, Any]:
    """Run Tree SOTA baselines chronologically on the exact same EAST-scaled `phys65` stream."""
    rdir = Path(results_dir).resolve()
    rdir.mkdir(parents=True, exist_ok=True)
    ds = (
        store
        if store is not None
        else ReverseTransferDataStore.load(
            cache_dir,
            horizon_ms=horizon_ms,
            stride=stride,
            load_east=True,
            load_jtext=True,
            load_wm=False,
        )
    )
    east_train = [(ds.east_phys[s], ds.east_outcomes[s]) for s in ds.east_train_ids]
    east_val = [(ds.east_phys[s], ds.east_outcomes[s]) for s in ds.east_val_ids]

    # Fit shared SourceScaler65 strictly on EAST train (0 J-TEXT shots)
    src_xs = [sd.X[::4, :N_FEATURES_V5] for sd, _ in east_train if len(sd.times_grid) > 0]
    scaler = SourceScaler65().fit(np.concatenate(src_xs, axis=0))

    out: dict[str, Any] = {}
    for arm in baselines:
        mpath = rdir / f"metrics_{arm}.json"
        ldir = rdir / "ledgers" / arm
        iss_p = ldir / "JTEXT_1733_issued.jsonl.gz"
        sco_p = ldir / "JTEXT_1733_scored.jsonl.gz"
        if not force and mpath.exists() and iss_p.exists() and sco_p.exists():
            try:
                audit = verify_sealed_ledger_jtext(
                    iss_p,
                    sco_p,
                    verify_against_raw_hdf5=verify_raw_hdf5,
                    expected_n_shots=len(ds.jtext_all_ids),
                    data_root=data_root,
                )
                entry = json.loads(mpath.read_text(encoding="utf-8"))
                entry["ledger"] = audit
                out[arm] = entry
                print(f"  [Baseline RESUMED] {format_arm_line(arm, entry['metrics'], entry['runtime'])}", flush=True)
                continue
            except (OSError, ValueError, AssertionError):
                pass

        print(f"\n=== Stage [run_baselines]: {arm} (EAST -> J-TEXT 1,733, >10 ms) ===", flush=True)
        t_init = time.perf_counter()
        adapter = build_reverse_tree_baseline(
            arm, east_train, east_val, scaler, seed=seed, n_jobs=n_jobs
        )
        print(f"  [{arm}] EAST source fit finished in {time.perf_counter() - t_init:.1f}s", flush=True)
        entry = run_reverse_baseline_stream(
            adapter,
            ds,
            ledger_dir=ldir,
            verify_raw_hdf5=verify_raw_hdf5,
            data_root=data_root,
            progress_every=progress_every,
        )
        save_json(mpath, entry)
        out[arm] = entry
        print("  ==> " + format_arm_line(arm, entry["metrics"], entry["runtime"]), flush=True)

    aggregate_reverse_benchmark(rdir)
    return out


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Zero-leakage Bidirectional Reverse-Transfer Benchmark (EAST -> J-TEXT 1,733, >10ms)."
    )
    p.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=("cache", "train_source", "run_wm", "run_baselines", "all"),
        help="Pipeline stage to execute.",
    )
    p.add_argument(
        "--modes",
        type=str,
        default=",".join(WM_MODES),
        help=f"Comma-separated PhysTT-WM modes or 'all' (valid: {','.join(WM_MODES)}).",
    )
    p.add_argument(
        "--baselines",
        type=str,
        default=",".join(BASELINE_ARMS),
        help=f"Comma-separated Tree SOTA baselines or 'all' (valid: {','.join(BASELINE_ARMS)}).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="PyTorch compute device for PhysTT-WM.",
    )
    p.add_argument("--horizon-ms", type=int, default=DEFAULT_HORIZON_MS)
    p.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--n-jobs", type=int, default=6)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--verify-raw-hdf5", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--force", action="store_true", default=False)
    p.add_argument("--progress-every", type=int, default=250)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    modes = _parse_csv_selection(args.modes, WM_MODES, label="modes")
    baselines = _parse_csv_selection(args.baselines, BASELINE_ARMS, label="baselines")

    if args.stage in ("cache", "all"):
        stage_build_cache(
            cache_dir=args.cache_dir,
            horizon_ms=int(args.horizon_ms),
            stride=int(args.stride),
            force=bool(args.force),
        )
    if args.stage in ("train_source", "all"):
        stage_train_source(
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
            horizon_ms=int(args.horizon_ms),
            stride=int(args.stride),
            seed=int(args.seed),
            device=str(args.device),
            force=bool(args.force),
        )
    if args.stage in ("run_wm", "all"):
        stage_run_wm(
            modes=modes,
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
            horizon_ms=int(args.horizon_ms),
            stride=int(args.stride),
            seed=int(args.seed),
            device=str(args.device),
            verify_raw_hdf5=bool(args.verify_raw_hdf5),
            force=bool(args.force),
            progress_every=int(args.progress_every),
        )
    if args.stage in ("run_baselines", "all"):
        stage_run_baselines(
            baselines=baselines,
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
            horizon_ms=int(args.horizon_ms),
            stride=int(args.stride),
            seed=int(args.seed),
            n_jobs=int(args.n_jobs),
            verify_raw_hdf5=bool(args.verify_raw_hdf5),
            force=bool(args.force),
            progress_every=int(args.progress_every),
        )


__all__ = [
    "BASELINE_ARMS",
    "DEFAULT_CACHE_DIR",
    "DEFAULT_HORIZON_MS",
    "DEFAULT_RESULTS_DIR",
    "DEFAULT_SEED",
    "DEFAULT_STRIDE",
    "EAST_TRAIN_FRAC",
    "JTEXT_SHORT_PULSE_TTT_OVERRIDES",
    "JTEXT_T6_DEFAULTS",
    "SOURCE_DEADLINE_MS",
    "SOURCE_DEVICE",
    "TARGET_DEADLINE_DEC",
    "TARGET_DEADLINE_MS",
    "TARGET_DEVICE",
    "WM_MODES",
    "BaseReverseTreeAdapter",
    "DPRFRea2019ReverseAdapter",
    "PhysTreeGBDTReverseAdapter",
    "ReversePhysTTWMEngine",
    "ReverseTransferDataStore",
    "SCORALDARTShen2026ReverseAdapter",
    "SourceScaler65",
    "aggregate_reverse_benchmark",
    "build_arg_parser",
    "build_reverse_tree_baseline",
    "fit_east_source_scales",
    "format_arm_line",
    "is_timely_jtext_exact",
    "load_east_source_splits",
    "load_jtext_target_roster",
    "main",
    "make_east_source_wm_config",
    "make_jtext_target_wm_overrides",
    "run_reverse_baseline_stream",
    "source_checkpoint_paths",
    "split_east_chronological_80_20",
    "stage_build_cache",
    "stage_run_baselines",
    "stage_run_wm",
    "stage_train_source",
    "summarize_jtext_metrics",
    "verify_sealed_ledger_jtext",
]


if __name__ == "__main__":
    main()

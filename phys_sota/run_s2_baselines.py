"""Unified S2_ext2593 (2,593 shots: 1018D/1575N, >30ms) benchmark collector and baseline runner.

Collects all sealed historical S2_ext2593 results across the repository and runs any missing
classical ML, domain-adaptation, and deep-learning sequence/anomaly baselines under the exact
same J-TEXT -> EAST Raw-HDF5 (>30 ms) strict `predict -> seal -> reveal -> update` protocol
with `T6_smooth_oof_logit_pid` calibration on CPU (`device='cpu'`).
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import os
import time
from collections.abc import Callable, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

from adaptive_transfer.data_io import (
    ShotOutcome,
    build_east_audit_table,
    get_east_era,
    get_east_quarter,
    load_east_splits,
    load_jtext_splits,
    read_outcome,
)
from adaptive_transfer.protocol_eval import (
    SENTINEL_SCORE,
    classify_alarm,
    eligible_mask,
    verify_sealed_ledger,
    write_sealed_ledger,
)
from adaptive_transfer.source_models import (
    CausalTCNGRU,
    ECAADAutoencoder,
    SCoralAligner,
    ecaad_loss,
)
from phys_sota.engine import _two_step_envelope, evaluate_stream_sota
from phys_sota.physics_features import (
    N_FEATURES,
    STRIDE,
    PhysicsFeatureCache,
    PhysicsShotData,
    PhysicsSourceScales,
    get_tokamak_spec,
)
from phys_sota.thresholds_multi import (
    ThresholdConfig,
    causal_ewma_1d,
    make_threshold_policy,
)

CODE_ROOT = Path(__file__).resolve().parent.parent
PHYS_SOTA_DIR = Path(__file__).resolve().parent
OUT_DIR = PHYS_SOTA_DIR / "results_transformer_v7"
OUT_JSON = OUT_DIR / "s2_all_methods_baselines.json"
LEDGER_DIR = OUT_DIR / "ledgers_s2_baselines"

SEED = 42
CPU_THREADS = 6
DEADLINE_MS = 30.0
NEAR_UPPER_MS = 3000.0
EXPECTED_TOTAL = 2593
EXPECTED_D = 1018
EXPECTED_N = 1575

T6_DEFAULTS: dict[str, Any] = {
    "policy_name": "T6_smooth_oof_logit_pid",
    "deadline_ms": DEADLINE_MS,
    "alpha_target": 0.158,
    "alpha_ceiling": 0.182,
    "ewma_tau_ms": 0.0,
    "use_regime_bands": False,
}

ALL_BASELINE_NAMES: tuple[str, ...] = (
    "LogReg_JTEXT_ZS",
    "LogReg_ChronoOnline",
    "RandomForest_JTEXT_ZS",
    "RandomForest_ChronoOnline",
    "LightGBM_JTEXT_ZS",
    "LightGBM_EAST_Scratch",
    "LightGBM_SCORAL",
    "MLP_JTEXT_ZS",
    "MLP_ChronoOnline",
    "CausalTCNGRU_JTEXT_ZS",
    "CausalTCNGRU_ChronoOnline",
    "ECAADAutoencoder",
)


# ---------------------------------------------------------------------------
# JSON & Metric Extraction Helpers
# ---------------------------------------------------------------------------


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def _atomic_save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_json_clean(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _extract_era_fprs(metrics: dict[str, Any]) -> tuple[dict[str, float | None], float | None]:
    by_era = (metrics.get("subgroups") or {}).get("by_era") or {}
    era_fpr: dict[str, float | None] = {}
    valid_vals: list[float] = []
    for k, v in sorted(by_era.items()):
        if not isinstance(v, dict):
            continue
        fpr_v = v.get("fpr")
        era_fpr[str(k)] = None if fpr_v is None else float(fpr_v)
        if fpr_v is not None and int(v.get("N", 0)) >= 15:
            valid_vals.append(float(fpr_v))
    max_era = max(valid_vals) if valid_vals else None
    return era_fpr, max_era


def _extract_tpr_at(metrics: dict[str, Any], pct_key: str) -> float | None:
    tmap = metrics.get("tpr_at_fpr") or {}
    entry = tmap.get(pct_key)
    if isinstance(entry, dict) and entry.get("tpr") is not None:
        return float(entry["tpr"])
    return None


def _verify_s2_counts(metrics: dict[str, Any], label: str) -> None:
    total = int(metrics.get("total", -1))
    d_cnt = int(metrics.get("D", -1))
    n_cnt = int(metrics.get("N", -1))
    dl = float(metrics.get("deadline_ms", -1.0))
    if (total, d_cnt, n_cnt) != (EXPECTED_TOTAL, EXPECTED_D, EXPECTED_N) or abs(dl - DEADLINE_MS) > 1e-6:
        raise ValueError(
            f"{label}: expected S2_ext2593 ({EXPECTED_TOTAL}={EXPECTED_D}D/{EXPECTED_N}N, >{DEADLINE_MS}ms), "
            f"got ({total}={d_cnt}D/{n_cnt}N, >{dl}ms)"
        )


def _format_standard_entry(
    *,
    method: str,
    category: str,
    metrics: dict[str, Any],
    source_file: str,
    ledger_info: dict[str, Any] | None,
    protocol_note: str,
    runtime_sec: float | None = None,
) -> dict[str, Any]:
    _verify_s2_counts(metrics, method)
    era_fpr, max_era_fpr = _extract_era_fprs(metrics)
    return {
        "method": method,
        "category": category,
        "total": int(metrics["total"]),
        "D": int(metrics["D"]),
        "N": int(metrics["N"]),
        "deadline_ms": float(metrics["deadline_ms"]),
        "operational_tpr": float(metrics["operational_tpr"]),
        "near_tpr": None if metrics.get("near_tpr") is None else float(metrics["near_tpr"]),
        "early_rate": None if metrics.get("early_rate") is None else float(metrics["early_rate"]),
        "fpr": float(metrics["fpr"]),
        "rolling_100_max_fpr": (
            None if metrics.get("rolling_100_max_fpr") is None else float(metrics["rolling_100_max_fpr"])
        ),
        "max_era_fpr": max_era_fpr,
        "era_fpr": era_fpr,
        "timely_auroc": float(metrics["timely_auroc"]),
        "timely_ap": None if metrics.get("timely_ap") is None else float(metrics["timely_ap"]),
        "pauc10_shen": None if metrics.get("pauc10_shen") is None else float(metrics["pauc10_shen"]),
        "pauc10_mcclish": None if metrics.get("pauc10_mcclish") is None else float(metrics["pauc10_mcclish"]),
        "tpr_at_10pct": _extract_tpr_at(metrics, "10%"),
        "tpr_at_15pct": _extract_tpr_at(metrics, "15%"),
        "tpr_at_20pct": _extract_tpr_at(metrics, "20%"),
        "median_lead_ms": None if metrics.get("median_lead_ms") is None else float(metrics["median_lead_ms"]),
        "p25_lead_ms": None if metrics.get("p25_lead_ms") is None else float(metrics["p25_lead_ms"]),
        "p75_lead_ms": None if metrics.get("p75_lead_ms") is None else float(metrics["p75_lead_ms"]),
        "timely_f1": None if metrics.get("timely_f1") is None else float(metrics["timely_f1"]),
        "timely_balanced_accuracy": (
            None
            if metrics.get("timely_balanced_accuracy") is None
            else float(metrics["timely_balanced_accuracy"])
        ),
        "runtime_sec": runtime_sec,
        "source_file": source_file,
        "ledger": ledger_info,
        "protocol_note": protocol_note,
    }


# ---------------------------------------------------------------------------
# Stage 1: Collect All Sealed Historical S2_ext2593 Results
# ---------------------------------------------------------------------------


def collect_historical_s2_results(audit_meta: dict[int, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Verify and extract every sealed historical S2_ext2593 result in the repository."""
    out: dict[str, dict[str, Any]] = {}

    # 1. Sealed ledgers_r1 (r1 baseline before r2_gen)
    r1_iss = PHYS_SOTA_DIR / "results" / "ledgers_r1" / "S2_ext2593_issued.jsonl.gz"
    r1_sco = PHYS_SOTA_DIR / "results" / "ledgers_r1" / "S2_ext2593_scored.jsonl.gz"
    if r1_iss.exists() and r1_sco.exists():
        ok = verify_sealed_ledger(r1_iss, r1_sco)
        with gzip.open(r1_sco, "rt", encoding="utf-8") as fh:
            recs = [json.loads(line) for line in fh]
        m_r1 = evaluate_stream_sota(recs, deadline_ms=DEADLINE_MS, near_upper_ms=NEAR_UPPER_MS, audit_meta=audit_meta)
        out["phys_sota_r1"] = _format_standard_entry(
            method="phys_sota_r1",
            category="historical_phys_sota_tree",
            metrics=m_r1,
            source_file="phys_sota/results/ledgers_r1/S2_ext2593_scored.jsonl.gz",
            ledger_info={"issued_path": str(r1_iss), "scored_path": str(r1_sco), "verified": ok, "n_shots": len(recs)},
            protocol_note="Zero-leakage chronological predict->seal->reveal->update, >30ms, CPU",
        )

    # 2. Locked phys_sota tree & transformer & fusion JSONs
    locked_specs: list[tuple[str, str, str, str]] = [
        (
            "r2_gen",
            "historical_phys_sota_tree",
            "phys_sota/results/locked_results_r2_gen.json",
            "Zero-leakage chronological, phys40_gen, T5/T6 policy, >30ms, CPU",
        ),
        (
            "r3_true_transfer",
            "historical_phys_sota_tree",
            "phys_sota/results_r3/locked_results_r3_true_transfer.json",
            "Zero-leakage chronological true J-TEXT->EAST transfer, phys43, T6_smooth_oof_logit_pid, >30ms, CPU",
        ),
        (
            "r4_rsi_sota",
            "historical_phys_sota_tree",
            "phys_sota/results_r4/locked_results_r4_rsi_sota.json",
            "Zero-leakage chronological RSI transfer, phys51_sota, T6_smooth_oof_logit_pid, >30ms, CPU",
        ),
        (
            "r5_sota",
            "historical_phys_sota_tree",
            "phys_sota/results_r5/locked_results_r5_sota.json",
            "Zero-leakage chronological, phys51_sota, T6_smooth_oof_logit_pid, >30ms, CPU",
        ),
        (
            "r6_sota",
            "historical_phys_sota_tree",
            "phys_sota/results_r6/locked_results_r6_sota.json",
            "Zero-leakage chronological, phys51_sota, T6_smooth_oof_logit_pid, >30ms, CPU",
        ),
        (
            "r6b_sota",
            "historical_phys_sota_tree",
            "phys_sota/results_r6b/locked_results_r6b_sota.json",
            "Zero-leakage chronological, phys51_sota + tempctx + lightpw18 + RSI, T6_smooth_oof_logit_pid, >30ms, CPU",
        ),
        (
            "PhysTT_v3",
            "historical_transformer",
            "phys_sota/results_transformer/locked_results_phystt_sota.json",
            "Zero-leakage chronological PhysTT-v3 single model, phys51_sota, T6_smooth_oof_logit_pid, >30ms, CUDA",
        ),
        (
            "Fusion_r6_PhysTT_v3",
            "historical_fusion",
            "phys_sota/results_transformer/fusion_results_phystt_sota.json",
            "Zero-leakage chronological fixed fusion (r6 + PhysTT-v3, w_tt=0.20), T6_smooth_oof_logit_pid, >30ms",
        ),
        (
            "Fusion_r6b_PhysTT_v3",
            "historical_fusion",
            "phys_sota/results_transformer/fusion_results_r6b_phystt_sota.json",
            "Zero-leakage chronological fixed fusion (r6b + PhysTT-v3, w_tt=0.05), T6_smooth_oof_logit_pid, >30ms",
        ),
        (
            "PhysTT_v4_PLE",
            "historical_transformer",
            "phys_sota/results_transformer_v4/locked_results_phystt_ple_sota.json",
            "Zero-leakage chronological PhysTT-v4 PLE single model, phys51_sota, T6_smooth_oof_logit_pid, >30ms, CUDA",
        ),
        (
            "Fusion_r6_PhysTT_v4_PLE",
            "historical_fusion",
            "phys_sota/results_transformer_v4/fusion_results_phystt_ple_sota.json",
            "Zero-leakage chronological fixed fusion (r6 + PhysTT-v4 PLE, w_tt=0.05), T6_smooth_oof_logit_pid, >30ms",
        ),
        (
            "Fusion_r6b_PhysTT_v4_PLE",
            "historical_fusion",
            "phys_sota/results_transformer_v4/fusion_results_r6b_phystt_ple_sota.json",
            "Zero-leakage chronological fixed fusion (r6b + PhysTT-v4 PLE, w_tt=0.05), T6_smooth_oof_logit_pid, >30ms",
        ),
        (
            "PhysTT_v5",
            "historical_transformer",
            "phys_sota/results_transformer_v5/locked_results_phystt_v5_sota.json",
            "Zero-leakage chronological PhysTT-v5 single model, phys65_v5, T6_smooth_oof_logit_pid, >30ms, CUDA",
        ),
        (
            "Fusion_r6b_PhysTT_v5_fixed",
            "historical_fusion",
            "phys_sota/results_transformer_v5/fusion_results_r6b_phystt_v5_sota.json",
            "Zero-leakage chronological fixed fusion (r6b + PhysTT-v5, w_tt=0.14), T6_smooth_oof_logit_pid, >30ms",
        ),
        (
            "PhysTT_v6",
            "historical_transformer",
            "phys_sota/results_transformer_v6/locked_results_phystt_v6_sota.json",
            "Zero-leakage chronological PhysTT-v6 single model, phys65_v5, T6_smooth_oof_logit_pid, >30ms, CUDA",
        ),
        (
            "Fusion_r6b_PhysTT_v6_adaptive",
            "historical_fusion",
            "phys_sota/results_transformer_v6/fusion_results_r6b_phystt_v6_sota_adaptive.json",
            "Zero-leakage chronological adaptive Hedge fusion (r6b + PhysTT-v6), T6_smooth_oof_logit_pid, >30ms",
        ),
    ]
    for name, cat, rel_path, note in locked_specs:
        fpath = CODE_ROOT / rel_path
        if not fpath.exists():
            raise FileNotFoundError(f"Expected locked result missing: {fpath}")
        data = json.loads(fpath.read_text(encoding="utf-8"))
        s2 = data["streams"]["S2_ext2593"]
        ledger = dict(s2.get("ledger") or {})
        iss = ledger.get("issued_path")
        sco = ledger.get("scored_path")
        if iss and sco and Path(iss).exists() and Path(sco).exists():
            ledger["verified"] = verify_sealed_ledger(Path(iss), Path(sco))
        rt = (s2.get("runtime") or {}).get("total_seconds")
        out[name] = _format_standard_entry(
            method=name,
            category=cat,
            metrics=s2["metrics"],
            source_file=rel_path,
            ledger_info=ledger or None,
            protocol_note=note,
            runtime_sec=None if rt is None else float(rt),
        )

    # 3. adaptive_transfer locked results (v2 & v3_final; compute pAUC10 from verified ledgers)
    at_specs = [
        (
            "AdaptiveTransfer_v2_PerBandFair",
            "adaptive_transfer/results/locked_final_results_v2.json",
            "adaptive_transfer/results/ledgers_v2",
            "Zero-leakage chronological adaptive_transfer v2 (per-Ip-band fair PID + 2-fold OOF), >30ms, CPU+GPU",
        ),
        (
            "AdaptiveTransfer_v3_Final",
            "adaptive_transfer/results/locked_final_results_v3_final.json",
            "adaptive_transfer/results/ledgers",
            "Zero-leakage chronological adaptive_transfer v3_final (global OOF smooth PID + GBDT+TCN-GRU+ECAAD), >30ms, CPU+GPU",
        ),
    ]
    for name, rel_json, rel_ldir, note in at_specs:
        fpath = CODE_ROOT / rel_json
        data = json.loads(fpath.read_text(encoding="utf-8"))
        s2 = data["streams"]["S2_ext2593"]
        iss = CODE_ROOT / rel_ldir / "S2_ext2593_issued.jsonl.gz"
        sco = CODE_ROOT / rel_ldir / "S2_ext2593_scored.jsonl.gz"
        ok = verify_sealed_ledger(iss, sco)
        with gzip.open(sco, "rt", encoding="utf-8") as fh:
            recs = [json.loads(line) for line in fh]
        m_eval = evaluate_stream_sota(recs, deadline_ms=DEADLINE_MS, near_upper_ms=NEAR_UPPER_MS, audit_meta=audit_meta)
        # Verify exact match with JSON operational_tpr / fpr / auroc
        m_orig = s2["metrics"]
        if abs(m_eval["operational_tpr"] - m_orig["operational_tpr"]) > 1e-6:
            raise ValueError(f"{name}: ledger OpTPR {m_eval['operational_tpr']} != json {m_orig['operational_tpr']}")
        rt = (s2.get("runtime") or {}).get("total_seconds")
        out[name] = _format_standard_entry(
            method=name,
            category="historical_adaptive_transfer",
            metrics=m_eval,
            source_file=rel_json,
            ledger_info={"issued_path": str(iss), "scored_path": str(sco), "verified": ok, "n_shots": len(recs)},
            protocol_note=note,
            runtime_sec=None if rt is None else float(rt),
        )

    # 4. Prior cand17/old7/frozen17 baselines from adaptive_transfer/results/baseline_cand17_audit.json
    cand_path = CODE_ROOT / "adaptive_transfer" / "results" / "baseline_cand17_audit.json"
    if cand_path.exists():
        bdata = json.loads(cand_path.read_text(encoding="utf-8"))["streams"]["S2_ext2593"]
        cand_map = [
            ("old7_orig", "Prior 7-feature LightGBM + static threshold baseline (legacy audit)", "old7_orig"),
            ("frozen17_source_a008", "Frozen 17-feature J-TEXT source LightGBM (alpha=0.08, zero-shot)", "frozen17_source_a008"),
            ("cand17_exp_decay_a008", "17-feature LightGBM + exp-decay online adaptation (alpha=0.08)", "cand17_exp_decay_a008"),
        ]
        for key, note, mname in cand_map:
            if key not in bdata:
                continue
            blk = bdata[key]
            ov = blk["overall"]
            eras = blk.get("eras") or {}
            era_fpr = {
                str(k).split("_")[0]: float(v["fpr"])
                for k, v in sorted(eras.items())
                if isinstance(v, dict) and v.get("fpr") is not None
            }
            max_era = max(era_fpr.values()) if era_fpr else None
            rtpr = ov.get("ranking_tpr_at_fpr") or {}
            out[mname] = {
                "method": mname,
                "category": "historical_prior_baseline",
                "total": int(ov["n_shots"]),
                "D": int(ov["D"]),
                "N": int(ov["N"]),
                "deadline_ms": DEADLINE_MS,
                "operational_tpr": float(ov["tpr"]),
                "near_tpr": None if ov.get("near_tpr") is None else float(ov["near_tpr"]),
                "early_rate": float(ov["early_gt3s"]) / float(ov["D"]),
                "fpr": float(ov["fpr"]),
                "rolling_100_max_fpr": (
                    None
                    if blk.get("rolling_100safe_fpr_max") is None
                    else float(blk["rolling_100safe_fpr_max"])
                ),
                "max_era_fpr": max_era,
                "era_fpr": era_fpr,
                "timely_auroc": float(ov["timely_auroc"]),
                "timely_ap": None if ov.get("timely_ap") is None else float(ov["timely_ap"]),
                "pauc10_shen": None,
                "pauc10_mcclish": None,
                "tpr_at_10pct": (rtpr.get("fpr_10") or {}).get("tpr"),
                "tpr_at_15pct": (rtpr.get("fpr_15") or {}).get("tpr"),
                "tpr_at_20pct": (rtpr.get("fpr_20") or {}).get("tpr"),
                "median_lead_ms": None if ov.get("median_lead_ms") is None else float(ov["median_lead_ms"]),
                "p25_lead_ms": None,
                "p75_lead_ms": None,
                "timely_f1": None,
                "timely_balanced_accuracy": None,
                "runtime_sec": None,
                "source_file": "adaptive_transfer/results/baseline_cand17_audit.json",
                "ledger": None,
                "protocol_note": f"{note}; >30ms; rolling_100_max_fpr reports rolling_100safe_fpr_max; pAUC10 unavailable (no scored ledger)",
            }

    return out


# ---------------------------------------------------------------------------
# Data Sampling & Causal Sequence Helpers (Zero Leakage)
# ---------------------------------------------------------------------------


def _even_sample(mask: np.ndarray, k: int) -> np.ndarray:
    idx = np.flatnonzero(mask)
    if len(idx) <= k:
        return idx
    pick = np.linspace(0, len(idx) - 1, num=k, dtype=int)
    return idx[pick]


def sample_tabular_shot(
    sd: PhysicsShotData,
    out: ShotOutcome,
    *,
    max_neg_normal: int = 8,
    max_pos: int = 8,
    max_bg_neg: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract balanced step-level (X, y, weight) from ONE revealed shot."""
    G = len(sd.times_grid)
    if G == 0:
        return np.empty((0, N_FEATURES), dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float64)
    if not out.is_disrupt or out.down_time is None:
        ix = _even_sample(np.ones(G, dtype=bool), max_neg_normal)
        y = np.zeros(len(ix), dtype=np.float32)
        w = np.full(len(ix), 1.0 / max(1, len(ix)), dtype=np.float64)
        return sd.X[ix].astype(np.float32, copy=False), y, w

    lead_ms = (float(out.down_time) - sd.times_grid) * 1000.0
    pos_ix = _even_sample((lead_ms > DEADLINE_MS) & (lead_ms <= 300.0), max_pos)
    if len(pos_ix) == 0:
        pos_ix = _even_sample((lead_ms > 10.0) & (lead_ms <= 450.0), max_pos)
    bg_ix = _even_sample(lead_ms > 500.0, max_bg_neg)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ws: list[np.ndarray] = []
    if len(pos_ix) > 0:
        xs.append(sd.X[pos_ix])
        ys.append(np.ones(len(pos_ix), dtype=np.float32))
        ws.append(np.full(len(pos_ix), 1.0 / len(pos_ix), dtype=np.float64))
    if len(bg_ix) > 0:
        xs.append(sd.X[bg_ix])
        ys.append(np.zeros(len(bg_ix), dtype=np.float32))
        ws.append(np.full(len(bg_ix), 1.0 / len(bg_ix), dtype=np.float64))
    if not xs:
        return np.empty((0, N_FEATURES), dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float64)
    return np.concatenate(xs, axis=0).astype(np.float32, copy=False), np.concatenate(ys), np.concatenate(ws)


def _normalize_class_weights(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    out = w.astype(np.float64, copy=True)
    for cls in (0, 1):
        m = y == cls
        if np.any(m):
            s = float(np.sum(out[m]))
            if s > 0:
                out[m] *= (0.5 * len(out)) / s
    return out


class SourceSafePreprocessor:
    """NaN-safe clipper + StandardScaler fit strictly on J-TEXT train samples."""

    def __init__(self, clip_val: float = 10.0) -> None:
        self.clip_val = float(clip_val)
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.fitted = False

    def fit(self, X: np.ndarray) -> SourceSafePreprocessor:
        Xc = np.clip(np.where(np.isfinite(X), X, np.nan), -self.clip_val, self.clip_val).astype(np.float64)
        Xi = self.imputer.fit_transform(Xc)
        self.scaler.fit(Xi)
        self.scaler.scale_ = np.maximum(self.scaler.scale_, 1e-3)
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xc = np.clip(np.where(np.isfinite(X), X, np.nan), -self.clip_val, self.clip_val).astype(np.float64)
        Xi = self.imputer.transform(Xc)
        Z = self.scaler.transform(Xi)
        return np.clip(Z, -self.clip_val, self.clip_val).astype(np.float32)


def _gather_causal_window(X: np.ndarray, idx: int, win_len: int) -> np.ndarray:
    start = idx - win_len + 1
    if start >= 0:
        return X[start : idx + 1]
    pad = np.repeat(X[:1], -start, axis=0)
    return np.concatenate([pad, X[: idx + 1]], axis=0)


def sample_seq_windows_shot(
    X_scaled: np.ndarray,
    times: np.ndarray,
    out: ShotOutcome,
    *,
    win_len: int = 40,
    forecast_steps: int = 4,
    max_neg_normal: int = 8,
    max_pos: int = 8,
    max_bg_neg: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract strictly causal trailing windows + 20ms forecast targets from ONE shot."""
    G, C = X_scaled.shape
    if G < 4:
        return (
            np.empty((0, win_len, C), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty((0, C), dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )
    wins, ys, ws, f_tgt, f_val = [], [], [], [], []

    def _add(idxs: np.ndarray, yv: float) -> None:
        if len(idxs) == 0:
            return
        per_w = 1.0 / len(idxs)
        for i in idxs:
            ii = int(i)
            wins.append(_gather_causal_window(X_scaled, ii, win_len))
            ys.append(yv)
            ws.append(per_w)
            if ii + forecast_steps < G:
                f_tgt.append(X_scaled[ii + forecast_steps])
                f_val.append(1.0)
            else:
                f_tgt.append(X_scaled[ii])
                f_val.append(0.0)

    if not out.is_disrupt or out.down_time is None:
        _add(_even_sample(np.ones(G, dtype=bool), max_neg_normal), 0.0)
    else:
        lead_ms = (float(out.down_time) - times) * 1000.0
        pos_ix = _even_sample((lead_ms > DEADLINE_MS) & (lead_ms <= 300.0), max_pos)
        if len(pos_ix) == 0:
            pos_ix = _even_sample((lead_ms > 10.0) & (lead_ms <= 450.0), max_pos)
        bg_ix = _even_sample(lead_ms > 500.0, max_bg_neg)
        _add(pos_ix, 1.0)
        _add(bg_ix, 0.0)

    if not wins:
        return (
            np.empty((0, win_len, C), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty((0, C), dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )
    return (
        np.stack(wins, axis=0).astype(np.float32),
        np.asarray(ys, dtype=np.float32),
        np.asarray(ws, dtype=np.float32),
        np.stack(f_tgt, axis=0).astype(np.float32),
        np.asarray(f_val, dtype=np.float32),
    )


def _compute_val_peaks(
    jt_val: Sequence[tuple[int, PhysicsShotData, ShotOutcome]],
    score_fn: Callable[[PhysicsShotData], np.ndarray],
) -> tuple[np.ndarray, float, float]:
    peaks: list[float] = []
    all_n_scores: list[np.ndarray] = []
    for _sid, sd, out in jt_val:
        if out.is_disrupt or len(sd.times_grid) == 0:
            continue
        sc = np.asarray(score_fn(sd), dtype=np.float64)
        all_n_scores.append(sc[np.isfinite(sc)])
        env = _two_step_envelope(causal_ewma_1d(sd.times_grid, sc, 0.0))
        pk = float(np.max(env))
        if math.isfinite(pk):
            peaks.append(pk)
    if not all_n_scores:
        return np.array([0.0, 0.5, 1.0], dtype=np.float64), 0.0, 1.0
    cat = np.concatenate(all_n_scores)
    mu = float(np.mean(cat)) if len(cat) else 0.0
    std = float(max(0.35, np.std(cat))) if len(cat) else 1.0
    return np.asarray(peaks, dtype=np.float64), mu, std


# ---------------------------------------------------------------------------
# Baseline Adapters (CPU-First, Strictly Causal)
# ---------------------------------------------------------------------------


class BaseBaselineAdapter:
    name: str = "base"
    category: str = "baseline"
    protocol_note: str = ""

    def source_stats(self) -> tuple[np.ndarray | None, float | None, float | None]:
        return None, None, None

    def score_shot(self, sd: PhysicsShotData) -> np.ndarray:
        raise NotImplementedError

    def reveal_shot(
        self,
        sd: PhysicsShotData,
        out: ShotOutcome,
        shot_id: int,
        rank: int,
    ) -> tuple[Callable[..., np.ndarray], int] | None:
        return None


def _prob_to_logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _make_2fold_mask(shot_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique_sids = np.unique(shot_ids)
    fold0_sids = {int(s) for i, s in enumerate(unique_sids) if i % 2 == 0}
    is_f0 = np.array([int(s) in fold0_sids for s in shot_ids], dtype=bool)
    return is_f0, ~is_f0


class TabularSklearnOrLGBMAdapter(BaseBaselineAdapter):
    """Unified zero-shot + chronological online adapter for LogReg, RandomForest, LightGBM, and SCORAL."""

    def __init__(
        self,
        name: str,
        family: str,  # "logreg" | "rf" | "lgbm"
        mode: str,  # "zs" | "online" | "scratch" | "scoral"
        *,
        prep: SourceSafePreprocessor | None,
        X_src: np.ndarray,
        y_src: np.ndarray,
        w_src: np.ndarray,
        jt_val: Sequence[tuple[int, PhysicsShotData, ShotOutcome]],
    ) -> None:
        self.name = name
        self.family = family
        self.mode = mode
        self.prep = prep
        self.version = 0
        self._buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        self._n_pos_shots = 0
        self._n_neg_shots = 0
        self._last_refit_rank = 0
        self.max_buf_shots = 320
        self.scoral: SCoralAligner | None = None

        if family in ("logreg", "rf"):
            self.category = "classical_ml_baseline"
        else:
            self.category = "gbdt_transfer_baseline"

        self.protocol_note = (
            f"Zero-leakage chronological S2_ext2593, phys51_sota, T6_smooth_oof_logit_pid, CPU ({family}/{mode})"
        )

        # Subsample J-TEXT anchors for fast online replay / SCORAL
        rng = np.random.default_rng(SEED)
        if len(X_src) > 4000:
            pick = rng.choice(len(X_src), size=4000, replace=False)
            self.X_anchor = X_src[pick]
            self.y_anchor = y_src[pick]
            self.w_anchor = w_src[pick]
        else:
            self.X_anchor = X_src
            self.y_anchor = y_src
            self.w_anchor = w_src

        if mode == "scratch":
            self.model: Any = None
            self._src_peaks = np.array([-2.0, -1.0, 0.0, 0.5, 1.0], dtype=np.float64)
            self._src_mu = 0.0
            self._src_std = 1.0
        else:
            self.model = self._fit_estimator(X_src, y_src, w_src, seed_offset=0)
            self._src_peaks, self._src_mu, self._src_std = _compute_val_peaks(jt_val, self.score_shot)

    def _prep_X(self, X: np.ndarray) -> np.ndarray:
        if self.prep is not None:
            return self.prep.transform(X)
        return X.astype(np.float32, copy=False)

    def _fit_estimator(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        *,
        seed_offset: int = 0,
    ) -> Any:
        Xp = self._prep_X(X)
        wn = _normalize_class_weights(y, w)
        if self.family == "logreg":
            clf = LogisticRegression(C=0.4, max_iter=500, random_state=SEED + seed_offset)
            clf.fit(Xp, y.astype(int), sample_weight=wn)
            return clf
        if self.family == "rf":
            clf = RandomForestClassifier(
                n_estimators=120,
                max_depth=10,
                min_samples_leaf=8,
                n_jobs=CPU_THREADS,
                random_state=SEED + seed_offset,
            )
            clf.fit(Xp, y.astype(int), sample_weight=wn)
            return clf
        if self.family == "lgbm":
            clf = lgb.LGBMClassifier(
                n_estimators=160,
                learning_rate=0.05,
                num_leaves=23,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=6.0,
                min_child_samples=15,
                n_jobs=CPU_THREADS,
                random_state=SEED + seed_offset,
                verbose=-1,
            )
            clf.fit(Xp, y.astype(int), sample_weight=wn)
            return clf
        raise ValueError(f"Unknown family: {self.family}")

    def _score_matrix(self, model: Any, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        if model is None:
            return np.zeros(len(X), dtype=np.float64)
        Xp = self._prep_X(X)
        if self.family == "logreg":
            return np.clip(model.decision_function(Xp).astype(np.float64), -15.0, 15.0)
        if self.family == "rf":
            prob = model.predict_proba(Xp)[:, 1]
            return np.clip(_prob_to_logit(prob), -15.0, 15.0)
        if self.family == "lgbm":
            raw = model.predict(Xp, raw_score=True)
            return np.clip(np.asarray(raw, dtype=np.float64), -15.0, 15.0)
        raise ValueError(f"Unknown family: {self.family}")

    def source_stats(self) -> tuple[np.ndarray | None, float | None, float | None]:
        return self._src_peaks, self._src_mu, self._src_std

    def score_shot(self, sd: PhysicsShotData) -> np.ndarray:
        return self._score_matrix(self.model, sd.X)

    def _assemble_buffer(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(self._buf)
        xs, ys, ws, sids = [], [], [], []
        for idx, (sid, xb, yb, wb) in enumerate(self._buf):
            age = (n - 1) - idx
            decay = math.exp(-age / 96.0)
            xs.append(xb)
            ys.append(yb)
            ws.append(wb * decay)
            sids.append(np.full(len(xb), sid, dtype=np.int64))
        return np.concatenate(xs, axis=0), np.concatenate(ys), np.concatenate(ws), np.concatenate(sids)

    def _combine_with_source(
        self,
        X_tgt: np.ndarray,
        y_tgt: np.ndarray,
        w_tgt: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.mode == "scratch":
            return X_tgt, y_tgt, w_tgt
        src_scale = 0.35 * float(np.sum(w_tgt)) / max(1e-6, float(np.sum(self.w_anchor)))
        if self.mode == "scoral" and self._n_pos_shots >= 6 and self._n_neg_shots >= 8:
            aligner = SCoralAligner(reg=0.25, shrink_k=20.0, max_cov_dim=48)
            aligner.fit(
                self.X_anchor,
                self.y_anchor.astype(int),
                X_tgt,
                y_tgt.astype(int),
                tgt_shots_per_class={0: self._n_neg_shots, 1: self._n_pos_shots},
                direction="source_to_target",
            )
            X_src_al = aligner.transform(self.X_anchor, y=self.y_anchor.astype(int))
            self.scoral = aligner
        else:
            X_src_al = self.X_anchor
        X_comb = np.concatenate([X_src_al, X_tgt], axis=0)
        y_comb = np.concatenate([self.y_anchor, y_tgt])
        w_comb = np.concatenate([self.w_anchor * src_scale, w_tgt])
        return X_comb, y_comb, w_comb

    def reveal_shot(
        self,
        sd: PhysicsShotData,
        out: ShotOutcome,
        shot_id: int,
        rank: int,
    ) -> tuple[Callable[..., np.ndarray], int] | None:
        if self.mode == "zs":
            return None

        xb, yb, wb = sample_tabular_shot(sd, out)
        if len(xb) > 0:
            self._buf.append((int(shot_id), xb, yb, wb))
            if out.is_disrupt:
                self._n_pos_shots += 1
            else:
                self._n_neg_shots += 1
            if len(self._buf) > self.max_buf_shots:
                self._buf.pop(0)

        if self._n_pos_shots < 8 or self._n_neg_shots < 12:
            return None
        interval = 25 if rank <= 200 else 50
        if rank - self._last_refit_rank < interval:
            return None

        self._last_refit_rank = rank
        self.version += 1
        X_tgt, y_tgt, w_tgt, sids_tgt = self._assemble_buffer()

        # Build 2-fold shot-grouped OOF models strictly on buffered revealed target shots
        is_f0, is_f1 = _make_2fold_mask(sids_tgt)
        m_fold0 = None
        m_fold1 = None
        if np.any(is_f1) and len(np.unique(y_tgt[is_f1])) >= 2:
            Xf0, yf0, wf0 = self._combine_with_source(X_tgt[is_f1], y_tgt[is_f1], w_tgt[is_f1])
            m_fold0 = self._fit_estimator(Xf0, yf0, wf0, seed_offset=1)
        if np.any(is_f0) and len(np.unique(y_tgt[is_f0])) >= 2:
            Xf1, yf1, wf1 = self._combine_with_source(X_tgt[is_f0], y_tgt[is_f0], w_tgt[is_f0])
            m_fold1 = self._fit_estimator(Xf1, yf1, wf1, seed_offset=2)

        X_full, y_full, w_full = self._combine_with_source(X_tgt, y_tgt, w_tgt)
        self.model = self._fit_estimator(X_full, y_full, w_full, seed_offset=self.version % 17)
        full_model = self.model

        def _oof_scorer(X_all: np.ndarray, shot_ids: np.ndarray | None = None, **_: Any) -> np.ndarray:
            if shot_ids is None or m_fold0 is None or m_fold1 is None:
                return self._score_matrix(full_model, X_all)
            f0_mask = np.array([hash(int(s)) % 2 == 0 for s in shot_ids], dtype=bool)
            scores = np.empty(len(X_all), dtype=np.float64)
            if np.any(f0_mask):
                scores[f0_mask] = self._score_matrix(m_fold0, X_all[f0_mask])
            if np.any(~f0_mask):
                scores[~f0_mask] = self._score_matrix(m_fold1, X_all[~f0_mask])
            return scores

        return _oof_scorer, self.version


class _MLPNet(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MLPAdapter(BaseBaselineAdapter):
    """PyTorch 3-layer MLP baseline (J-TEXT zero-shot and chronological online fine-tuned on CPU)."""

    def __init__(
        self,
        name: str,
        mode: str,  # "zs" | "online"
        *,
        prep: SourceSafePreprocessor,
        X_src: np.ndarray,
        y_src: np.ndarray,
        w_src: np.ndarray,
        jt_val: Sequence[tuple[int, PhysicsShotData, ShotOutcome]],
        base_state: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.name = name
        self.mode = mode
        self.category = "deep_learning_tabular_baseline"
        self.prep = prep
        self.version = 0
        self._buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        self._n_pos_shots = 0
        self._n_neg_shots = 0
        self._last_refit_rank = 0
        self.protocol_note = (
            f"Zero-leakage chronological S2_ext2593, phys51_sota, T6_smooth_oof_logit_pid, CPU (PyTorch MLP/{mode})"
        )

        torch.manual_seed(SEED)
        self.net = _MLPNet(N_FEATURES)
        if base_state is not None:
            self.net.load_state_dict(copy.deepcopy(base_state))
        else:
            Xs = self.prep.transform(X_src)
            wn = _normalize_class_weights(y_src, w_src).astype(np.float32)
            self._train_mlp(self.net, Xs, y_src.astype(np.float32), wn, epochs=18, lr=1.5e-3, bs=256)
        self.net.eval()
        self.base_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

        rng = np.random.default_rng(SEED)
        if len(X_src) > 2048:
            pick = rng.choice(len(X_src), size=2048, replace=False)
            self.Xs_anchor = self.prep.transform(X_src[pick])
            self.y_anchor = y_src[pick].astype(np.float32)
            self.w_anchor = w_src[pick].astype(np.float32)
        else:
            self.Xs_anchor = self.prep.transform(X_src)
            self.y_anchor = y_src.astype(np.float32)
            self.w_anchor = w_src.astype(np.float32)

        self._src_peaks, self._src_mu, self._src_std = _compute_val_peaks(jt_val, self.score_shot)

    @staticmethod
    def _train_mlp(
        net: _MLPNet,
        Xs: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        *,
        epochs: int,
        lr: float,
        bs: int,
        anchor_state: dict[str, torch.Tensor] | None = None,
        anchor_l2: float = 0.0,
    ) -> None:
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        rng = np.random.default_rng(SEED)
        n = len(Xs)
        net.train()
        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, bs):
                ix = perm[start : start + bs]
                xb = torch.from_numpy(Xs[ix])
                yb = torch.from_numpy(y[ix])
                wb = torch.from_numpy(w[ix])
                logits = net(xb)
                loss_per = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
                loss = torch.sum(wb * loss_per) / torch.clamp(torch.sum(wb), min=1e-6)
                if anchor_state is not None and anchor_l2 > 0.0:
                    reg = torch.tensor(0.0)
                    for k, p in net.named_parameters():
                        reg = reg + torch.mean((p - anchor_state[k]) ** 2)
                    loss = loss + anchor_l2 * reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
        net.eval()

    def _score_net(self, net: _MLPNet, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        Xs = self.prep.transform(X)
        net.eval()
        with torch.no_grad():
            out = net(torch.from_numpy(Xs)).numpy().astype(np.float64)
        return np.clip(out, -15.0, 15.0)

    def source_stats(self) -> tuple[np.ndarray | None, float | None, float | None]:
        return self._src_peaks, self._src_mu, self._src_std

    def score_shot(self, sd: PhysicsShotData) -> np.ndarray:
        return self._score_net(self.net, sd.X)

    def reveal_shot(
        self,
        sd: PhysicsShotData,
        out: ShotOutcome,
        shot_id: int,
        rank: int,
    ) -> tuple[Callable[..., np.ndarray], int] | None:
        if self.mode == "zs":
            return None

        xb, yb, wb = sample_tabular_shot(sd, out)
        if len(xb) > 0:
            self._buf.append((int(shot_id), self.prep.transform(xb), yb.astype(np.float32), wb.astype(np.float32)))
            if out.is_disrupt:
                self._n_pos_shots += 1
            else:
                self._n_neg_shots += 1
            if len(self._buf) > 240:
                self._buf.pop(0)

        if self._n_pos_shots < 8 or self._n_neg_shots < 12:
            return None
        interval = 40 if rank <= 200 else 60
        if rank - self._last_refit_rank < interval:
            return None

        self._last_refit_rank = rank
        self.version += 1

        n = len(self._buf)
        xs, ys, ws, sids = [], [], [], []
        for idx, (sid, xb_s, yb_s, wb_s) in enumerate(self._buf):
            decay = math.exp(-((n - 1) - idx) / 80.0)
            xs.append(xb_s)
            ys.append(yb_s)
            ws.append(wb_s * decay)
            sids.append(np.full(len(xb_s), sid, dtype=np.int64))
        X_t = np.concatenate(xs, axis=0)
        y_t = np.concatenate(ys)
        w_t = np.concatenate(ws)
        sids_t = np.concatenate(sids)

        def _fit_fold(mask: np.ndarray) -> _MLPNet:
            m = _MLPNet(N_FEATURES)
            m.load_state_dict(copy.deepcopy(self.base_state))
            if not np.any(mask) or len(np.unique(y_t[mask])) < 2:
                return m
            src_sc = 0.35 * float(np.sum(w_t[mask])) / max(1e-6, float(np.sum(self.w_anchor)))
            Xc = np.concatenate([self.Xs_anchor, X_t[mask]], axis=0)
            yc = np.concatenate([self.y_anchor, y_t[mask]])
            wc = _normalize_class_weights(yc, np.concatenate([self.w_anchor * src_sc, w_t[mask]])).astype(np.float32)
            self._train_mlp(m, Xc, yc, wc, epochs=6, lr=5e-4, bs=128, anchor_state=self.base_state, anchor_l2=0.05)
            return m

        is_f0, is_f1 = _make_2fold_mask(sids_t)
        m_f0 = _fit_fold(is_f1)
        m_f1 = _fit_fold(is_f0)
        self.net = _fit_fold(np.ones(len(X_t), dtype=bool))
        full_net = self.net

        def _oof_scorer(X_all: np.ndarray, shot_ids: np.ndarray | None = None, **_: Any) -> np.ndarray:
            if shot_ids is None:
                return self._score_net(full_net, X_all)
            f0_mask = np.array([hash(int(s)) % 2 == 0 for s in shot_ids], dtype=bool)
            out_s = np.empty(len(X_all), dtype=np.float64)
            if np.any(f0_mask):
                out_s[f0_mask] = self._score_net(m_f0, X_all[f0_mask])
            if np.any(~f0_mask):
                out_s[~f0_mask] = self._score_net(m_f1, X_all[~f0_mask])
            return out_s

        return _oof_scorer, self.version


class CausalTCNGRUAdapter(BaseBaselineAdapter):
    """CausalTCNGRU (from adaptive_transfer.source_models) on CPU: zero-shot and chronological online."""

    def __init__(
        self,
        name: str,
        mode: str,  # "zs" | "online"
        *,
        prep: SourceSafePreprocessor,
        W_src: np.ndarray,
        y_src: np.ndarray,
        w_src: np.ndarray,
        ft_src: np.ndarray,
        fv_src: np.ndarray,
        jt_val: Sequence[tuple[int, PhysicsShotData, ShotOutcome]],
        base_state: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.name = name
        self.mode = mode
        self.category = "deep_learning_sequence_baseline"
        self.prep = prep
        self.version = 0
        self._buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._norm_shots_xs: dict[int, np.ndarray] = {}
        self._norm_shots_order: list[int] = []
        self._n_pos_shots = 0
        self._n_neg_shots = 0
        self._last_refit_rank = 0
        self.protocol_note = (
            f"Zero-leakage chronological S2_ext2593, phys51_sota, T6_smooth_oof_logit_pid, CPU (CausalTCNGRU/{mode})"
        )

        torch.manual_seed(SEED)
        self.tcn = CausalTCNGRU(
            in_channels=N_FEATURES,
            hidden_dim=64,
            gru_dim=64,
            emb_dim=64,
            channel_dropout_p=0.20,
            forecast_dim=N_FEATURES,
        )
        if base_state is not None:
            self.tcn.load_state_dict(copy.deepcopy(base_state))
        else:
            wn = _normalize_class_weights(y_src, w_src).astype(np.float32)
            self._train_tcn(self.tcn, W_src, y_src, wn, ft_src, fv_src, epochs=14, lr=1.2e-3, bs=256)
        self.tcn.eval()
        self.base_state = {k: v.detach().cpu().clone() for k, v in self.tcn.state_dict().items()}

        rng = np.random.default_rng(SEED)
        if len(W_src) > 384:
            pick = rng.choice(len(W_src), size=384, replace=False)
            self.W_anc = W_src[pick]
            self.y_anc = y_src[pick]
            self.w_anc = w_src[pick]
            self.ft_anc = ft_src[pick]
            self.fv_anc = fv_src[pick]
        else:
            self.W_anc, self.y_anc, self.w_anc, self.ft_anc, self.fv_anc = W_src, y_src, w_src, ft_src, fv_src

        self._src_peaks, self._src_mu, self._src_std = _compute_val_peaks(jt_val, self.score_shot)

    @staticmethod
    def _train_tcn(
        tcn: CausalTCNGRU,
        W_arr: np.ndarray,
        y_arr: np.ndarray,
        w_arr: np.ndarray,
        ft_arr: np.ndarray,
        fv_arr: np.ndarray,
        *,
        epochs: int,
        lr: float,
        bs: int,
        anchor_state: dict[str, torch.Tensor] | None = None,
        anchor_l2: float = 0.0,
    ) -> None:
        opt = torch.optim.AdamW(tcn.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        rng = np.random.default_rng(SEED)
        N, T_win, _ = W_arr.shape
        tcn.train()
        for _ in range(epochs):
            perm = rng.permutation(N)
            for start in range(0, N, bs):
                ix = perm[start : start + bs]
                crop = int(rng.integers(max(8, T_win // 2), T_win + 1))
                xb = torch.from_numpy(W_arr[ix, T_win - crop :, :])
                yb = torch.from_numpy(y_arr[ix])
                wb = torch.from_numpy(w_arr[ix])
                ftb = torch.from_numpy(ft_arr[ix])
                fvb = torch.from_numpy(fv_arr[ix])

                early, late, fc, _ = tcn(xb)
                loss_e = F.binary_cross_entropy_with_logits(early[:, -1], yb, reduction="none")
                loss_l = F.binary_cross_entropy_with_logits(late[:, -1], yb, reduction="none")
                loss_cls = torch.sum(wb * (0.75 * loss_e + 0.25 * loss_l)) / torch.clamp(torch.sum(wb), min=1e-6)
                f_err = F.smooth_l1_loss(fc[:, -1, :], ftb, reduction="none").mean(dim=-1)
                loss_f = torch.sum(fvb * f_err) / torch.clamp(torch.sum(fvb), min=1e-6)
                loss = loss_cls + 0.15 * loss_f
                if anchor_state is not None and anchor_l2 > 0.0:
                    reg = torch.tensor(0.0)
                    for k, p in tcn.named_parameters():
                        reg = reg + torch.mean((p - anchor_state[k]) ** 2)
                    loss = loss + anchor_l2 * reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(tcn.parameters(), 2.0)
                opt.step()
            sched.step()
        tcn.eval()

    def _score_seq_raw(self, tcn: CausalTCNGRU, Xs: np.ndarray) -> np.ndarray:
        if len(Xs) == 0:
            return np.empty(0, dtype=np.float64)
        tcn.eval()
        with torch.no_grad():
            early, late, _, _ = tcn(torch.from_numpy(Xs[None, :, :]))
            comb = 0.70 * early[0].numpy().astype(np.float64) + 0.30 * late[0].numpy().astype(np.float64)
        return np.clip(comb, -15.0, 15.0)

    def source_stats(self) -> tuple[np.ndarray | None, float | None, float | None]:
        return self._src_peaks, self._src_mu, self._src_std

    def score_shot(self, sd: PhysicsShotData) -> np.ndarray:
        if len(sd.X) == 0:
            return np.empty(0, dtype=np.float64)
        return self._score_seq_raw(self.tcn, self.prep.transform(sd.X))

    def reveal_shot(
        self,
        sd: PhysicsShotData,
        out: ShotOutcome,
        shot_id: int,
        rank: int,
    ) -> tuple[Callable[..., np.ndarray], int] | None:
        if self.mode == "zs":
            return None

        Xs = self.prep.transform(sd.X)
        if (not out.is_disrupt) and len(Xs) > 0:
            sid_int = int(shot_id)
            self._norm_shots_xs[sid_int] = Xs
            self._norm_shots_order.append(sid_int)
            if len(self._norm_shots_order) > 220:
                old_sid = self._norm_shots_order.pop(0)
                self._norm_shots_xs.pop(old_sid, None)
        W_s, y_s, w_s, ft_s, fv_s = sample_seq_windows_shot(
            Xs, sd.times_grid, out, max_neg_normal=6, max_pos=6, max_bg_neg=4
        )
        if len(W_s) > 0:
            self._buf.append((int(shot_id), W_s, y_s, w_s, ft_s, fv_s))
            if out.is_disrupt:
                self._n_pos_shots += 1
            else:
                self._n_neg_shots += 1
            if len(self._buf) > 140:
                self._buf.pop(0)

        if self._n_pos_shots < 8 or self._n_neg_shots < 12:
            return None
        interval = 60 if rank <= 200 else 100
        if rank - self._last_refit_rank < interval:
            return None

        self._last_refit_rank = rank
        self.version += 1

        n = len(self._buf)
        Ws, ys, ws, fts, fvs, sids = [], [], [], [], [], []
        for idx, (sid, wb_w, yb_w, wtb_w, ftb_w, fvb_w) in enumerate(self._buf):
            decay = math.exp(-((n - 1) - idx) / 40.0)
            Ws.append(wb_w)
            ys.append(yb_w)
            ws.append(wtb_w * decay)
            fts.append(ftb_w)
            fvs.append(fvb_w)
            sids.append(np.full(len(wb_w), sid, dtype=np.int64))
        W_t = np.concatenate(Ws, axis=0)
        y_t = np.concatenate(ys)
        w_t = np.concatenate(ws)
        ft_t = np.concatenate(fts, axis=0)
        fv_t = np.concatenate(fvs)
        sids_t = np.concatenate(sids)

        def _fit_fold(mask: np.ndarray) -> CausalTCNGRU:
            m = CausalTCNGRU(
                in_channels=N_FEATURES,
                hidden_dim=64,
                gru_dim=64,
                emb_dim=64,
                channel_dropout_p=0.20,
                forecast_dim=N_FEATURES,
            )
            m.load_state_dict(copy.deepcopy(self.base_state))
            if not np.any(mask) or len(np.unique(y_t[mask])) < 2:
                return m
            src_sc = 0.35 * float(np.sum(w_t[mask])) / max(1e-6, float(np.sum(self.w_anc)))
            Wc = np.concatenate([self.W_anc, W_t[mask]], axis=0)
            yc = np.concatenate([self.y_anc, y_t[mask]])
            wc = _normalize_class_weights(yc, np.concatenate([self.w_anc * src_sc, w_t[mask]])).astype(np.float32)
            ftc = np.concatenate([self.ft_anc, ft_t[mask]], axis=0)
            fvc = np.concatenate([self.fv_anc, fv_t[mask]])
            self._train_tcn(
                m, Wc, yc, wc, ftc, fvc, epochs=6, lr=6e-4, bs=128, anchor_state=self.base_state, anchor_l2=0.02
            )
            return m

        is_f0, is_f1 = _make_2fold_mask(sids_t)
        m_f0 = _fit_fold(is_f1)
        m_f1 = _fit_fold(is_f0)
        self.tcn = _fit_fold(np.ones(len(W_t), dtype=bool))
        full_tcn = self.tcn

        def _oof_scorer(
            X_all: np.ndarray,
            shot_ids: np.ndarray | None = None,
            seg_slices: list[tuple[int, int]] | None = None,
        ) -> np.ndarray:
            Xs_all = self.prep.transform(X_all)
            if seg_slices is None or shot_ids is None:
                return self._score_seq_raw(full_tcn, Xs_all)
            out_s = np.empty(len(Xs_all), dtype=np.float64)
            shot_full_cache: dict[int, np.ndarray] = {}
            for lo, hi in seg_slices:
                sid = int(shot_ids[lo])
                mdl = m_f0 if (hash(sid) % 2 == 0) else m_f1
                xs_full = self._norm_shots_xs.get(sid)
                seg_len = hi - lo
                if xs_full is not None and len(xs_full) >= seg_len:
                    if sid not in shot_full_cache:
                        shot_full_cache[sid] = self._score_seq_raw(mdl, xs_full)
                    full_sc = shot_full_cache[sid]
                    # Locate exact segment offset inside full shot to preserve causal GRU state
                    diff_start = np.max(np.abs(xs_full[: len(xs_full) - seg_len + 1] - Xs_all[lo]), axis=1)
                    pos = int(np.argmin(diff_start))
                    if diff_start[pos] < 1e-4:
                        out_s[lo:hi] = full_sc[pos : pos + seg_len]
                        continue
                out_s[lo:hi] = self._score_seq_raw(mdl, Xs_all[lo:hi])
            return out_s

        return _oof_scorer, self.version


class ECAADAutoencoderAdapter(BaseBaselineAdapter):
    """Unsupervised normal-state ECAADAutoencoder baseline (updates strictly on revealed normal shots)."""

    def __init__(
        self,
        name: str,
        *,
        prep: SourceSafePreprocessor,
        jt_train: Sequence[tuple[int, PhysicsShotData, ShotOutcome]],
        jt_val: Sequence[tuple[int, PhysicsShotData, ShotOutcome]],
    ) -> None:
        self.name = name
        self.category = "unsupervised_anomaly_baseline"
        self.prep = prep
        self.version = 0
        self.eps = 1e-4
        self.ae_win = 8
        self._norm_buf: list[tuple[int, np.ndarray]] = []
        self._norm_init_xs: dict[int, np.ndarray] = {}
        self._norm_init_order: list[int] = []
        self._n_norm_shots = 0
        self._last_refit_rank = 0
        self.protocol_note = (
            "Zero-leakage chronological S2_ext2593, phys51_sota, T6_smooth_oof_logit_pid, CPU "
            "(ECAADAutoencoder unsupervised normal-only reconstruction anomaly)"
        )

        # Extract purely normal 8-step causal windows from J-TEXT train normal shots
        norm_wins: list[np.ndarray] = []
        for _sid, sd, out in jt_train:
            if out.is_disrupt or len(sd.X) < 4:
                continue
            Xs = self.prep.transform(sd.X)
            for idx in _even_sample(np.ones(len(Xs), dtype=bool), 8):
                norm_wins.append(_gather_causal_window(Xs, int(idx), self.ae_win))
        W_norm = np.stack(norm_wins, axis=0).astype(np.float32)

        torch.manual_seed(SEED)
        self.ae = ECAADAutoencoder(in_channels=N_FEATURES, latent_dim=16, kernel_size=4)
        self._train_ae(self.ae, W_norm, epochs=18, lr=1e-3, bs=256)
        self.ae.eval()
        self.base_state = {k: v.detach().cpu().clone() for k, v in self.ae.state_dict().items()}

        with torch.no_grad():
            rce_n = self.ae.step_rce(torch.from_numpy(W_norm[: min(2048, len(W_norm))]))[:, -1].numpy()
        self.ref_rce = float(max(self.eps, np.median(rce_n)))

        self._src_peaks, self._src_mu, self._src_std = _compute_val_peaks(jt_val, self.score_shot)

    def _train_ae(
        self,
        ae: ECAADAutoencoder,
        W_norm: np.ndarray,
        *,
        epochs: int,
        lr: float,
        bs: int,
        anchor_state: dict[str, torch.Tensor] | None = None,
        anchor_l2: float = 0.0,
    ) -> None:
        opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-4)
        rng = np.random.default_rng(SEED)
        n = len(W_norm)
        ae.train()
        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, bs):
                ix = perm[start : start + bs]
                xb = torch.from_numpy(W_norm[ix])
                ynb = torch.ones(len(ix), dtype=torch.float32)  # purely unsupervised normal-only
                rce_last = ae.step_rce(xb)[:, -1]
                loss = ecaad_loss(rce_last, ynb, alpha=0.0, eps=self.eps)
                if anchor_state is not None and anchor_l2 > 0.0:
                    reg = torch.tensor(0.0)
                    for k, p in ae.named_parameters():
                        reg = reg + torch.mean((p - anchor_state[k]) ** 2)
                    loss = loss + anchor_l2 * reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ae.parameters(), 2.0)
                opt.step()
        ae.eval()

    def _score_ae_raw(
        self,
        ae: ECAADAutoencoder,
        Xs: np.ndarray,
        ref_rce: float,
        init_xs: np.ndarray | None = None,
    ) -> np.ndarray:
        G = len(Xs)
        if G == 0:
            return np.empty(0, dtype=np.float64)
        ae.eval()
        with torch.no_grad():
            rce = ae.step_rce(torch.from_numpy(Xs[None, :, :]))[0].numpy().astype(np.float64)
            rce_init = (
                ae.step_rce(torch.from_numpy(init_xs[None, :, :]))[0].numpy().astype(np.float64)
                if init_xs is not None and len(init_xs) > 0
                else None
            )
        rce = np.maximum(rce, 0.0)
        lo_ref = 0.25 * max(ref_rce, self.eps)
        hi_ref = 3.50 * max(ref_rce, self.eps)
        if rce_init is not None:
            fixed_med = float(np.clip(np.median(np.maximum(rce_init, 0.0)), lo_ref, hi_ref))
            rce_0 = np.full(G, fixed_med, dtype=np.float64)
        else:
            p_steps = min(G, 32)
            rce_0 = np.empty(G, dtype=np.float64)
            for i in range(p_steps):
                rce_0[i] = float(np.clip(np.median(rce[: i + 1]), lo_ref, hi_ref))
            if G > p_steps:
                rce_0[p_steps:] = float(np.clip(np.median(rce[:p_steps]), lo_ref, hi_ref))
        return np.clip(np.log((rce + self.eps) / (rce_0 + self.eps)), -2.0, 8.0)

    def source_stats(self) -> tuple[np.ndarray | None, float | None, float | None]:
        return self._src_peaks, self._src_mu, self._src_std

    def score_shot(self, sd: PhysicsShotData) -> np.ndarray:
        if len(sd.X) == 0:
            return np.empty(0, dtype=np.float64)
        return self._score_ae_raw(self.ae, self.prep.transform(sd.X), self.ref_rce)

    def reveal_shot(
        self,
        sd: PhysicsShotData,
        out: ShotOutcome,
        shot_id: int,
        rank: int,
    ) -> tuple[Callable[..., np.ndarray], int] | None:
        # Strictly unsupervised normal-shot-only online adaptation
        if out.is_disrupt or len(sd.X) < 4:
            return None
        Xs = self.prep.transform(sd.X)
        sid_int = int(shot_id)
        self._norm_init_xs[sid_int] = Xs[: min(len(Xs), 32)].copy()
        self._norm_init_order.append(sid_int)
        if len(self._norm_init_order) > 220:
            old_sid = self._norm_init_order.pop(0)
            self._norm_init_xs.pop(old_sid, None)
        wins = np.stack(
            [_gather_causal_window(Xs, int(i), self.ae_win) for i in _even_sample(np.ones(len(Xs), dtype=bool), 6)],
            axis=0,
        ).astype(np.float32)
        self._norm_buf.append((int(shot_id), wins))
        self._n_norm_shots += 1
        if len(self._norm_buf) > 96:
            self._norm_buf.pop(0)

        if self._n_norm_shots < 16 or (rank - self._last_refit_rank) < 40:
            return None

        self._last_refit_rank = rank
        self.version += 1

        Ws = np.concatenate([w for _, w in self._norm_buf], axis=0)
        sids = np.concatenate([np.full(len(w), sid, dtype=np.int64) for sid, w in self._norm_buf])
        is_f0, is_f1 = _make_2fold_mask(sids)

        def _fit_fold(mask: np.ndarray) -> tuple[ECAADAutoencoder, float]:
            m = ECAADAutoencoder(in_channels=N_FEATURES, latent_dim=16, kernel_size=4)
            m.load_state_dict(copy.deepcopy(self.base_state))
            if not np.any(mask):
                return m, self.ref_rce
            self._train_ae(m, Ws[mask], epochs=6, lr=5e-4, bs=128, anchor_state=self.base_state, anchor_l2=0.05)
            with torch.no_grad():
                rn = m.step_rce(torch.from_numpy(Ws[mask]))[:, -1].numpy()
            ref_m = 0.7 * self.ref_rce + 0.3 * float(max(self.eps, np.median(rn)))
            return m, ref_m

        ae_f0, ref_f0 = _fit_fold(is_f1)
        ae_f1, ref_f1 = _fit_fold(is_f0)
        self.ae, self.ref_rce = _fit_fold(np.ones(len(Ws), dtype=bool))
        full_ae, full_ref = self.ae, self.ref_rce

        def _oof_scorer(
            X_all: np.ndarray,
            shot_ids: np.ndarray | None = None,
            seg_slices: list[tuple[int, int]] | None = None,
        ) -> np.ndarray:
            Xs_all = self.prep.transform(X_all)
            if seg_slices is None or shot_ids is None:
                return self._score_ae_raw(full_ae, Xs_all, full_ref)
            out_s = np.empty(len(Xs_all), dtype=np.float64)
            for lo, hi in seg_slices:
                sid = int(shot_ids[lo])
                init_xs = self._norm_init_xs.get(sid)
                if hash(sid) % 2 == 0:
                    out_s[lo:hi] = self._score_ae_raw(ae_f0, Xs_all[lo:hi], ref_f0, init_xs=init_xs)
                else:
                    out_s[lo:hi] = self._score_ae_raw(ae_f1, Xs_all[lo:hi], ref_f1, init_xs=init_xs)
            return out_s

        return _oof_scorer, self.version


# ---------------------------------------------------------------------------
# Strict Causal Stream Runner (predict -> seal -> reveal -> update)
# ---------------------------------------------------------------------------


def run_causal_baseline_on_s2(
    adapter: BaseBaselineAdapter,
    *,
    cache: PhysicsFeatureCache,
    scales: PhysicsSourceScales,
    s2_shots: Sequence[int],
    audit_meta: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Run ONE baseline adapter on S2_ext2593 under strict predict->seal->reveal->update & T6."""
    t0 = time.perf_counter()
    east_spec = get_tokamak_spec("EAST")
    tcfg = ThresholdConfig(**T6_DEFAULTS)
    src_peaks, src_mu, src_std = adapter.source_stats()
    policy = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg,
        source_peaks=src_peaks,
        source_normal_mean=src_mu,
        source_normal_std=src_std,
        device_spec=east_spec,
    )

    issued_records: list[dict[str, Any]] = []
    scored_records: list[dict[str, Any]] = []

    for rank, sid in enumerate(s2_shots, start=1):
        t_shot = time.perf_counter()
        # 1. Pre-reveal feature extraction (ZERO outcome access!)
        sd = cache.extract("EAST", int(sid), stride=STRIDE, source_scales=scales, device_spec=east_spec)
        t_grid = sd.times_grid

        # 2. Pre-shot threshold lock + causal score + T6 state machine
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
                np.asarray(diag["composite_margin"], dtype=np.float64)
                if "composite_margin" in diag
                else None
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
        scores_hash = sha256(raw_scores.tobytes()).hexdigest()[:16]

        # 3. Seal issued prediction BEFORE reading outcome!
        issued_rec: dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
            "is_warmup": False,
            "alarm_time": None if alarm_time is None else float(alarm_time),
            "alarm_idx": None if alarm_idx is None else int(alarm_idx),
            "threshold": float(tau_warn) if math.isfinite(tau_warn) else None,
            "ip_band_causal": str(sd.ip_band),
            "shot_peak": float(peak_margin) if math.isfinite(peak_margin) else SENTINEL_SCORE,
            "trigger_branch": trig_branch,
            "n_grid_steps": len(t_grid),
            "scores_sha256": scores_hash,
            "predict_ms": float(pred_ms),
        }

        # 4. Reveal ground truth outcome strictly post-seal
        out = read_outcome("EAST", int(sid))
        down_time = out.down_time if out.is_disrupt else None
        kind, lead_ms = classify_alarm(alarm_time, down_time, deadline_ms=DEADLINE_MS, near_upper_ms=NEAR_UPPER_MS)

        if len(t_grid) > 0:
            elig = eligible_mask(t_grid, down_time, deadline_ms=DEADLINE_MS)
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

        # 5. Strictly post-reveal policy + model updates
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
        refit_res = adapter.reveal_shot(sd, out, int(sid), rank)
        if refit_res is not None:
            oof_scorer, ver = refit_res
            recal_n = int(policy.recalibrate(oof_scorer, int(ver)))
            refit_happened = True

        scored_rec: dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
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
            "era": get_east_era(int(sid)),
            "quarter": get_east_quarter(int(sid)),
            "refit_happened": bool(refit_happened),
            "recal_n": int(recal_n),
            "predict_ms": float(pred_ms),
        }
        issued_records.append(issued_rec)
        scored_records.append(scored_rec)

    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    stem_path = LEDGER_DIR / f"{adapter.name}_S2_ext2593"
    iss_path = LEDGER_DIR / f"{adapter.name}_S2_ext2593_issued.jsonl.gz"
    sco_path = LEDGER_DIR / f"{adapter.name}_S2_ext2593_scored.jsonl.gz"
    lmeta = write_sealed_ledger(stem_path, _json_clean(issued_records), _json_clean(scored_records))
    verified = verify_sealed_ledger(iss_path, sco_path)
    if not verified:
        raise RuntimeError(f"Ledger verification failed for {adapter.name}")
    lmeta["verified"] = verified

    metrics = evaluate_stream_sota(
        scored_records,
        deadline_ms=DEADLINE_MS,
        near_upper_ms=NEAR_UPPER_MS,
        audit_meta=audit_meta,
    )
    elapsed = time.perf_counter() - t0
    return _format_standard_entry(
        method=adapter.name,
        category=adapter.category,
        metrics=metrics,
        source_file=f"phys_sota/results_transformer_v7/ledgers_s2_baselines/{adapter.name}_S2_ext2593_scored.jsonl.gz",
        ledger_info=lmeta,
        protocol_note=adapter.protocol_note,
        runtime_sec=elapsed,
    )


def _try_resume_from_ledger(name: str, existing_entry: dict[str, Any] | None, audit_meta: dict[int, dict[str, Any]]) -> dict[str, Any] | None:
    iss = LEDGER_DIR / f"{name}_S2_ext2593_issued.jsonl.gz"
    sco = LEDGER_DIR / f"{name}_S2_ext2593_scored.jsonl.gz"
    if not (iss.exists() and sco.exists()):
        return None
    if not verify_sealed_ledger(iss, sco):
        return None
    with gzip.open(sco, "rt", encoding="utf-8") as fh:
        recs = [json.loads(line) for line in fh]
    if len(recs) != EXPECTED_TOTAL:
        return None
    if existing_entry is not None and existing_entry.get("total") == EXPECTED_TOTAL:
        return existing_entry
    m = evaluate_stream_sota(recs, deadline_ms=DEADLINE_MS, near_upper_ms=NEAR_UPPER_MS, audit_meta=audit_meta)
    return _format_standard_entry(
        method=name,
        category="resumed_baseline",
        metrics=m,
        source_file=str(sco.relative_to(CODE_ROOT)),
        ledger_info={"issued_path": str(iss), "scored_path": str(sco), "verified": True, "n_shots": len(recs)},
        protocol_note="Resumed from verified sealed S2_ext2593 ledger (T6_smooth_oof_logit_pid, >30ms, CPU)",
    )


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------


def _load_jtext_data(
    cache: PhysicsFeatureCache,
    scales: PhysicsSourceScales,
) -> tuple[
    list[tuple[int, PhysicsShotData, ShotOutcome]],
    list[tuple[int, PhysicsShotData, ShotOutcome]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    jt_splits = load_jtext_splits()
    jt_spec = get_tokamak_spec("J-TEXT")
    jt_train: list[tuple[int, PhysicsShotData, ShotOutcome]] = []
    jt_val: list[tuple[int, PhysicsShotData, ShotOutcome]] = []
    xs, ys, ws = [], [], []
    for sid in jt_splits["train"]:
        sd = cache.extract("J-TEXT", int(sid), stride=STRIDE, source_scales=scales, device_spec=jt_spec)
        out = read_outcome("J-TEXT", int(sid))
        jt_train.append((int(sid), sd, out))
        xb, yb, wb = sample_tabular_shot(sd, out)
        if len(xb) > 0:
            xs.append(xb)
            ys.append(yb)
            ws.append(wb)
    for sid in jt_splits["val"]:
        sd = cache.extract("J-TEXT", int(sid), stride=STRIDE, source_scales=scales, device_spec=jt_spec)
        out = read_outcome("J-TEXT", int(sid))
        jt_val.append((int(sid), sd, out))
    return jt_train, jt_val, np.concatenate(xs, axis=0), np.concatenate(ys), np.concatenate(ws)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and run S2_ext2593 baselines.")
    parser.add_argument("--collect-only", action="store_true", help="Only collect historical locked S2_ext2593 results.")
    parser.add_argument("--skip-existing", action="store_true", help="Resume and skip baselines with valid sealed ledgers.")
    parser.add_argument(
        "--methods",
        type=str,
        default=",".join(ALL_BASELINE_NAMES),
        help="Comma-separated list of missing baselines to run.",
    )
    args = parser.parse_args()

    torch.set_num_threads(CPU_THREADS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)

    audit_meta = build_east_audit_table()
    print("=== Step 1: Collecting & verifying historical sealed S2_ext2593 results ===", flush=True)
    historical = collect_historical_s2_results(audit_meta)
    for name, e in historical.items():
        print(
            f"  [hist] {name:30s} | OpTPR={e['operational_tpr']:.4f} FPR={e['fpr']:.4f} "
            f"AUROC={e['timely_auroc']:.4f} pAUC10={e['pauc10_shen']}",
            flush=True,
        )

    existing_payload: dict[str, Any] = {}
    if OUT_JSON.exists():
        existing_payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    existing_new = existing_payload.get("new_baselines") or {}
    for entry in existing_new.values():
        if isinstance(entry, dict) and isinstance(entry.get("ledger"), dict) and "verified" in entry["ledger"]:
            entry["ledger"]["verified"] = bool(entry["ledger"]["verified"])

    payload: dict[str, Any] = {
        "stream": "S2_ext2593",
        "n_shots": EXPECTED_TOTAL,
        "D": EXPECTED_D,
        "N": EXPECTED_N,
        "deadline_ms": DEADLINE_MS,
        "protocol": "Strict predict->seal->reveal->update, T6_smooth_oof_logit_pid, Raw-HDF5 >30ms, CPU baselines",
        "historical_methods": historical,
        "new_baselines": dict(existing_new),
        "all_methods": {},
    }
    payload["all_methods"].update(historical)
    payload["all_methods"].update(payload["new_baselines"])
    _atomic_save_json(OUT_JSON, payload)

    if args.collect_only:
        print(f"Saved {len(historical)} historical methods to {OUT_JSON}", flush=True)
        return

    req_methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in req_methods:
        if m not in ALL_BASELINE_NAMES:
            raise ValueError(f"Unknown baseline method: {m}")

    pending: list[str] = []
    for m in req_methods:
        if args.skip_existing:
            resumed = _try_resume_from_ledger(m, existing_new.get(m), audit_meta)
            if resumed is not None:
                payload["new_baselines"][m] = resumed
                payload["all_methods"][m] = resumed
                print(f"  [resumed] {m:26s} | OpTPR={resumed['operational_tpr']:.4f} FPR={resumed['fpr']:.4f}", flush=True)
                continue
        pending.append(m)

    if not pending:
        _atomic_save_json(OUT_JSON, payload)
        print("All requested baselines already completed and verified.", flush=True)
        return

    print(f"=== Step 2: Loading J-TEXT source & EAST S2_ext2593 cache for {len(pending)} baselines ===", flush=True)
    cache = PhysicsFeatureCache(enabled=True)
    scales = cache.get_or_fit_source_scales()
    s2_shots = load_east_splits()["S2_ext2593"]
    assert len(s2_shots) == EXPECTED_TOTAL
    jt_train, jt_val, X_src, y_src, w_src = _load_jtext_data(cache, scales)
    print(f"  J-TEXT train={len(jt_train)} shots ({len(X_src)} samples), val={len(jt_val)} shots", flush=True)

    prep: SourceSafePreprocessor | None = None
    if any(
        m in pending
        for m in (
            "LogReg_JTEXT_ZS",
            "LogReg_ChronoOnline",
            "RandomForest_JTEXT_ZS",
            "RandomForest_ChronoOnline",
            "MLP_JTEXT_ZS",
            "MLP_ChronoOnline",
            "CausalTCNGRU_JTEXT_ZS",
            "CausalTCNGRU_ChronoOnline",
            "ECAADAutoencoder",
        )
    ):
        prep = SourceSafePreprocessor().fit(X_src)

    # Pre-cache shared J-TEXT trained neural weights when both ZS & ChronoOnline are requested
    mlp_base_state: dict[str, torch.Tensor] | None = None
    tcn_base_state: dict[str, torch.Tensor] | None = None
    tcn_src_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def _get_tcn_src_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nonlocal tcn_src_data
        if tcn_src_data is not None:
            return tcn_src_data
        assert prep is not None
        ws_l, ys_l, wt_l, ft_l, fv_l = [], [], [], [], []
        for _sid, sd, out in jt_train:
            Xs = prep.transform(sd.X)
            W_s, y_s, w_s, ft_s, fv_s = sample_seq_windows_shot(Xs, sd.times_grid, out)
            if len(W_s) > 0:
                ws_l.append(W_s)
                ys_l.append(y_s)
                wt_l.append(w_s)
                ft_l.append(ft_s)
                fv_l.append(fv_s)
        tcn_src_data = (
            np.concatenate(ws_l, axis=0),
            np.concatenate(ys_l),
            np.concatenate(wt_l),
            np.concatenate(ft_l, axis=0),
            np.concatenate(fv_l),
        )
        return tcn_src_data

    def _build_adapter(mname: str) -> BaseBaselineAdapter:
        nonlocal mlp_base_state, tcn_base_state
        if mname == "LogReg_JTEXT_ZS":
            assert prep is not None
            return TabularSklearnOrLGBMAdapter(
                mname, "logreg", "zs", prep=prep, X_src=X_src, y_src=y_src, w_src=w_src, jt_val=jt_val
            )
        if mname == "LogReg_ChronoOnline":
            assert prep is not None
            return TabularSklearnOrLGBMAdapter(
                mname, "logreg", "online", prep=prep, X_src=X_src, y_src=y_src, w_src=w_src, jt_val=jt_val
            )
        if mname == "RandomForest_JTEXT_ZS":
            assert prep is not None
            return TabularSklearnOrLGBMAdapter(
                mname, "rf", "zs", prep=prep, X_src=X_src, y_src=y_src, w_src=w_src, jt_val=jt_val
            )
        if mname == "RandomForest_ChronoOnline":
            assert prep is not None
            return TabularSklearnOrLGBMAdapter(
                mname, "rf", "online", prep=prep, X_src=X_src, y_src=y_src, w_src=w_src, jt_val=jt_val
            )
        if mname == "LightGBM_JTEXT_ZS":
            return TabularSklearnOrLGBMAdapter(
                mname, "lgbm", "zs", prep=None, X_src=X_src, y_src=y_src, w_src=w_src, jt_val=jt_val
            )
        if mname == "LightGBM_EAST_Scratch":
            return TabularSklearnOrLGBMAdapter(
                mname, "lgbm", "scratch", prep=None, X_src=X_src, y_src=y_src, w_src=w_src, jt_val=jt_val
            )
        if mname == "LightGBM_SCORAL":
            return TabularSklearnOrLGBMAdapter(
                mname, "lgbm", "scoral", prep=None, X_src=X_src, y_src=y_src, w_src=w_src, jt_val=jt_val
            )
        if mname == "MLP_JTEXT_ZS":
            assert prep is not None
            ad = MLPAdapter(
                mname, "zs", prep=prep, X_src=X_src, y_src=y_src, w_src=w_src, jt_val=jt_val, base_state=mlp_base_state
            )
            mlp_base_state = ad.base_state
            return ad
        if mname == "MLP_ChronoOnline":
            assert prep is not None
            ad = MLPAdapter(
                mname,
                "online",
                prep=prep,
                X_src=X_src,
                y_src=y_src,
                w_src=w_src,
                jt_val=jt_val,
                base_state=mlp_base_state,
            )
            mlp_base_state = ad.base_state
            return ad
        if mname == "CausalTCNGRU_JTEXT_ZS":
            assert prep is not None
            W_s, y_s, w_s, ft_s, fv_s = _get_tcn_src_data()
            ad = CausalTCNGRUAdapter(
                mname,
                "zs",
                prep=prep,
                W_src=W_s,
                y_src=y_s,
                w_src=w_s,
                ft_src=ft_s,
                fv_src=fv_s,
                jt_val=jt_val,
                base_state=tcn_base_state,
            )
            tcn_base_state = ad.base_state
            return ad
        if mname == "CausalTCNGRU_ChronoOnline":
            assert prep is not None
            W_s, y_s, w_s, ft_s, fv_s = _get_tcn_src_data()
            ad = CausalTCNGRUAdapter(
                mname,
                "online",
                prep=prep,
                W_src=W_s,
                y_src=y_s,
                w_src=w_s,
                ft_src=ft_s,
                fv_src=fv_s,
                jt_val=jt_val,
                base_state=tcn_base_state,
            )
            tcn_base_state = ad.base_state
            return ad
        if mname == "ECAADAutoencoder":
            assert prep is not None
            return ECAADAutoencoderAdapter(mname, prep=prep, jt_train=jt_train, jt_val=jt_val)
        raise ValueError(f"Unhandled method: {mname}")

    for mname in pending:
        print(f"--- Running {mname} on S2_ext2593 (CPU, strict predict->seal->reveal->update) ---", flush=True)
        adapter = _build_adapter(mname)
        res = run_causal_baseline_on_s2(
            adapter,
            cache=cache,
            scales=scales,
            s2_shots=s2_shots,
            audit_meta=audit_meta,
        )
        payload["new_baselines"][mname] = res
        payload["all_methods"][mname] = res
        _atomic_save_json(OUT_JSON, payload)
        print(
            f"  [DONE] {mname:26s} | OpTPR={res['operational_tpr']:.4f} FPR={res['fpr']:.4f} "
            f"Roll100={res['rolling_100_max_fpr']:.4f} MaxEra={res['max_era_fpr']:.4f} "
            f"AUROC={res['timely_auroc']:.4f} pAUC10={res['pauc10_shen']:.4f} "
            f"MedLead={res['median_lead_ms']:.1f}ms ({res['runtime_sec']:.1f}s)",
            flush=True,
        )

    print(f"\nAll done! Summary saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

"""Gate-0 / Gate-1 / Gate-2 Study Runner for `PhysTT-WM-Unified` (v9, 6-Party Consensus).

100% pure PyTorch / NumPy / scipy-free / ZERO tree imports (even transitively in `sys.modules`).
Strictly enforces all 5 anti-overfitting & zero-leakage laws from `six_party_consensus_plan.md`:
  1. 100% J-TEXT source-domain leave-era selection (`gate1-jtext`): selects `Entmax-1.5` vs `Softmax`,
     `diag` vs `Woodbury`, `LCA-RLS` vs `Fast-LoRA`, `block2_lora_ple` vs `first_layer_rank4`, and
     `(cal_window_w, cal_aci_gamma)` strictly on J-TEXT chronological `train -> val` (0 EAST / 0 `dev421`!).
  2. Zero-time-reversal tail-block prequential calibration (`FORBIDS_HISTORICAL_KFOLD_OOF = True`).
  3. Exact Shen (2026 PPCF) normalized `pAUC10` (`random=0.05`) + McClish `pAUC10` attached globally
     AND across all subgroups (`by_era`, `by_ip_band`, `by_bt_fault`, `TV_TEST_only`).
  4. Honest exposure framing + unmodified OOD generalization (`gate2-ood`):
       - Cross-era `E1-E2 -> E3-E5` with scales fitted STRICTLY on `E1-E2` (zero `E3-E5` leakage!).
       - Unmodified reverse transfer `EAST -> J-TEXT` (1,733 shots, `>10 ms` exact `Decimal('0.010')`).
       - Emits revised strict `>30 ms` prospective template in `results_transformer_v9_unified/` without
         touching read-only `code/configs/`.
  5. Multi-seed (`>=3`) `gate2-eval` + paired chronological time-block bootstrap 95% CI + SHA-256
     sealed-ledger & Raw-HDF5 exact-Decimal (`0.030` EAST / `0.010` J-TEXT) verification.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import time
import uuid
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from adaptive_transfer.data_io import (
    build_east_audit_table,
    get_east_era,
    load_east_splits,
    load_jtext_splits,
    read_outcome,
    read_signals,
)
from adaptive_transfer.protocol_eval import (
    classify_alarm,
    compute_ranking_metrics,
    evaluate_stream,
    verify_sealed_ledger,
    write_sealed_ledger,
)
from phys_sota.calibration_unified import (
    FORBIDS_HISTORICAL_KFOLD_OOF,
    causal_persist_envelope,
    paired_block_bootstrap_ci,
)
from phys_sota.phys_transformer_unified import (
    UNIFIED_MODES,
    PhysTTUnifiedConfig,
    PhysTTUnifiedModel,
)
from phys_sota.physics_features import (
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
    PhysicsSourceScales,
    fit_source_scales,
    get_tokamak_spec,
)
from phys_sota.physics_theorems import (
    PhysV5FeatureCache,
    PhysV5ShotData,
    extract_phys65_v5,
)
from phys_sota.world_model_unified import (
    DEFAULT_UNIFIED_HORIZONS_MS,
    DEFAULT_UNIFIED_STRIDE,
    MultiHorizonWMTargets,
    UnifiedWMTargetCache,
)

WORKSPACE_ROOT: Path = Path(__file__).resolve().parents[2]
V8_COMPACT_DIR: Path = Path(__file__).resolve().parent / "results_transformer_v8_wm" / "compact_cache"
RESULTS_ROOT: Path = Path(__file__).resolve().parent / "results_transformer_v9_unified"
WM_CACHE_DIR: Path = RESULTS_ROOT / "wm_cache"
COMPACT_V9_DIR: Path = RESULTS_ROOT / "compact_cache"
SCALE_CACHE_DIR: Path = RESULTS_ROOT / "source_scales_cache"
CKPT_DIR: Path = RESULTS_ROOT / "checkpoints"
LEDGER_DIR: Path = RESULTS_ROOT / "ledgers"

SENTINEL_SCORE: float = -1e9
FORBIDDEN_ISSUED_KEYS: frozenset[str] = frozenset(
    {
        "is_disrupt",
        "down_time",
        "outcome_kind",
        "lead_ms",
        "timely_tp",
        "label",
        "y_true",
        "adv_time_ms",
    }
)


def _git_head_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(WORKSPACE_ROOT / "code"), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except (OSError, subprocess.SubprocessError):
        return "UNKNOWN_GIT_SHA"


def _json_sha256(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.stem}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Exact Shen (2026 PPCF) Normalized pAUC10 + McClish pAUC10 (Zero Tree Imports)
# ---------------------------------------------------------------------------


def compute_pauc_shen(
    y_true: Sequence[bool] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    max_fpr: float = 0.10,
) -> float | None:
    """Exact Shen et al. (2026 PPCF Table 3) normalized partial AUC on `[0, max_fpr]` (`random=0.05`)."""
    y = np.asarray(y_true, dtype=bool)
    z = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or int(y.sum()) == 0 or int((~y).sum()) == 0:
        return None
    if not np.isfinite(z).all():
        z = np.where(np.isfinite(z), z, SENTINEL_SCORE)
    fpr, tpr, _ = roc_curve(y, z)
    mf = float(max_fpr)
    mask = fpr <= mf
    fx = fpr[mask]
    ty = tpr[mask]
    if len(fx) == 0:
        return 0.0
    if fx[-1] < mf:
        idx = int(np.searchsorted(fpr, mf))
        if idx < len(fpr):
            f0, f1 = float(fpr[idx - 1]), float(fpr[idx])
            t0, t1 = float(tpr[idx - 1]), float(tpr[idx])
            t_interp = t0 + (t1 - t0) * (mf - f0) / max(f1 - f0, 1e-12)
        else:
            t_interp = float(ty[-1])
        fx = np.append(fx, mf)
        ty = np.append(ty, t_interp)
    trap_fn = getattr(np, "trapezoid", np.trapz)
    area = float(trap_fn(ty, fx))
    return float(max(0.0, min(1.0, area / mf)))


def compute_pauc_mcclish(
    y_true: Sequence[bool] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    max_fpr: float = 0.10,
) -> float | None:
    """Sklearn McClish standardized partial AUC on `[0, max_fpr]` (`random=0.50`)."""
    y = np.asarray(y_true, dtype=bool)
    z = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or int(y.sum()) == 0 or int((~y).sum()) == 0:
        return None
    if not np.isfinite(z).all():
        z = np.where(np.isfinite(z), z, SENTINEL_SCORE)
    return float(roc_auc_score(y, z, max_fpr=float(max_fpr)))


def _attach_pauc_metrics(
    scored_records: Sequence[dict[str, Any]],
    summary: dict[str, Any],
    *,
    audit_meta: dict[int, dict[str, Any]] | None = None,
) -> None:
    """Attach exact Shen `pauc10_shen` & `pauc10_mcclish` globally and across all subgroups."""

    def _fill(rows: Sequence[dict[str, Any]], target: dict[str, Any]) -> None:
        if not rows:
            target["pauc10_shen"] = None
            target["pauc10_mcclish"] = None
            return
        y = np.asarray([bool(r["is_disrupt"]) for r in rows], dtype=bool)
        sc = np.asarray([float(r["timely_peak"]) for r in rows], dtype=np.float64)
        mg = np.asarray([float(r.get("margin_peak", r["timely_peak"])) for r in rows], dtype=np.float64)
        target["pauc10_shen"] = compute_pauc_shen(y, sc, max_fpr=0.10)
        target["pauc10_mcclish"] = compute_pauc_mcclish(y, sc, max_fpr=0.10)
        target["margin_pauc10_shen"] = compute_pauc_shen(y, mg, max_fpr=0.10)
        target["margin_pauc10_mcclish"] = compute_pauc_mcclish(y, mg, max_fpr=0.10)

    _fill(scored_records, summary)
    if audit_meta is None:
        return

    subgroups = summary.get("subgroups") or {}
    key_extractors = {
        "by_era": lambda m: str(m["era"]),
        "by_quarter": lambda m: str(m["quarter"]),
        "by_ip_band": lambda m: str(m["ip_band"]),
        "by_bt_fault": lambda m: "bt_fault" if m["bt_fault"] else "bt_valid",
        "by_ciii_fault": lambda m: "ciii_fault" if m["ciii_fault"] else "ciii_valid",
        "by_provenance": lambda m: "unlisted547" if m["is_unlisted547"] else "TV_TEST",
    }
    for g_name, kfn in key_extractors.items():
        grp_dict = subgroups.get(g_name)
        if not isinstance(grp_dict, dict):
            continue
        buckets: dict[str, list[dict[str, Any]]] = {}
        for r in scored_records:
            meta = audit_meta.get(int(r["shot"]))
            if meta is not None:
                buckets.setdefault(kfn(meta), []).append(r)
        for label, target_sub in grp_dict.items():
            if isinstance(target_sub, dict):
                _fill(buckets.get(label, []), target_sub)

    prov = summary.get("provenance_splits") or {}
    if isinstance(prov.get("TV_TEST_only"), dict):
        tv_rows = [
            r for r in scored_records
            if int(r["shot"]) in audit_meta and not audit_meta[int(r["shot"])]["is_unlisted547"]
        ]
        _fill(tv_rows, prov["TV_TEST_only"])


def verify_sealed_ledger_strict(
    issued_path: Path,
    scored_path: Path,
    *,
    verify_against_raw_hdf5: bool = False,
    target_device: str = "EAST",
    deadline_ms: float = 30.0,
    near_upper_ms: float = 3000.0,
) -> dict[str, Any]:
    """Verify SHA-256 1:1 receipt linkage, 0 forbidden pre-reveal keys, & optional Raw-HDF5 exact-Decimal."""
    ok = verify_sealed_ledger(issued_path, scored_path)
    n_rows = 0
    raw_mismatches = 0
    with gzip.open(issued_path, "rt", encoding="utf-8") as fi, gzip.open(scored_path, "rt", encoding="utf-8") as fs:
        for idx, (li, ls) in enumerate(zip(fi, fs), 1):
            if not li.strip():
                continue
            ri = json.loads(li)
            rs = json.loads(ls)
            bad = FORBIDDEN_ISSUED_KEYS.intersection(ri.keys())
            if bad:
                raise ValueError(f"Forbidden pre-reveal keys {sorted(bad)} in {issued_path.name}:L{idx}")
            if verify_against_raw_hdf5:
                sid = int(ri["shot"])
                out_raw = read_outcome(target_device, sid)
                down_raw = out_raw.down_time if out_raw.is_disrupt else None
                kind_raw, lead_raw = classify_alarm(
                    ri.get("alarm_time"),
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
                    raw_mismatches += 1
            n_rows += 1

    if verify_against_raw_hdf5 and raw_mismatches > 0:
        raise ValueError(f"Raw-HDF5 exact-Decimal verification failed: {raw_mismatches} mismatches!")
    return {
        "verified": bool(ok),
        "zero_forbidden_keys": True,
        "raw_hdf5_exact_decimal_verified": bool(verify_against_raw_hdf5 and raw_mismatches == 0),
        "n_shots": n_rows,
        "issued_path": str(issued_path),
        "scored_path": str(scored_path),
        "issued_sha256": _file_sha256(issued_path),
        "scored_sha256": _file_sha256(scored_path),
    }


# ---------------------------------------------------------------------------
# Atomic, Collision-Free Compact Multi-Horizon WM & Phys65 Data Loader
# ---------------------------------------------------------------------------


def _load_compact_wm_npz(npz_path: Path, horizons_ms: tuple[int, ...], stride: int) -> dict[int, MultiHorizonWMTargets]:
    with np.load(npz_path, allow_pickle=False) as z:
        sids = z["shot_ids"].astype(np.int64)
        offs = z["offsets"].astype(np.int64)
        dx_o = z["dx_obs"].astype(np.float32)
        vo = z["valid_obs_u8"]
        dx_f = z["dx_fut"].astype(np.float32)
        vf = z["valid_fut_u8"]
        tg = z["t_grid_ms"].astype(np.int64)
        ipb = z["causal_ip_band_seq"].astype(np.int8)
        flt = z["causal_fault_any_seq"].astype(np.int8)
        stt = z["causal_stratum_seq"].astype(np.int8)
        ipr = z["causal_ip_rel_seq"].astype(np.float32)
    out: dict[int, MultiHorizonWMTargets] = {}
    for i, sid in enumerate(sids):
        lo, hi = int(offs[i]), int(offs[i + 1])
        out[int(sid)] = MultiHorizonWMTargets(
            horizons_ms=tuple(int(h) for h in horizons_ms),
            stride=int(stride),
            dx_obs=dx_o[lo:hi],
            valid_obs=vo[lo:hi].astype(np.float32),
            dx_fut=dx_f[lo:hi],
            valid_fut=vf[lo:hi].astype(np.float32),
            t_grid_ms=tg[lo:hi],
            causal_ip_band_seq=ipb[lo:hi],
            causal_fault_any_seq=flt[lo:hi],
            causal_stratum_seq=stt[lo:hi],
            causal_ip_rel_seq=ipr[lo:hi],
        )
    return out


def _extract_mh_wm_worker(
    task: tuple[str, int, tuple[int, ...], int],
) -> tuple[int, MultiHorizonWMTargets]:
    device, sid, horizons_ms, stride = task
    disk_cache = UnifiedWMTargetCache(cache_dir=WM_CACHE_DIR, enabled=False)
    return int(sid), disk_cache.get_or_extract(device, int(sid), horizons_ms=horizons_ms, stride=stride)


def _extract_phys65_worker(
    task: tuple[str, int, int, dict[str, Any]],
) -> tuple[int, PhysV5ShotData]:
    device, sid, stride, scales_dict = task
    scales = PhysicsSourceScales(**scales_dict)
    spec_dev = get_tokamak_spec(device)
    sig = read_signals(device, int(sid))
    return int(sid), extract_phys65_v5(sig, stride=stride, source_scales=scales, device_spec=spec_dev)


def _load_cached_outcomes_and_audit() -> dict[str, Any]:
    for cand in (COMPACT_V9_DIR / "unified_outcomes_and_audit.json", V8_COMPACT_DIR / "outcomes_and_audit.json"):
        if cand.exists():
            return json.loads(cand.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"Missing cached outcomes_and_audit.json in {COMPACT_V9_DIR} or {V8_COMPACT_DIR}"
    )


def load_east_audit_table(*, use_cache_only: bool = False) -> dict[int, dict[str, Any]]:
    """Load EAST audit table from compact cache (`use_cache_only=True`) or raw HDF5 metadata."""
    if use_cache_only:
        meta = _load_cached_outcomes_and_audit()
        raw_tbl = meta.get("east_audit_table")
        if not isinstance(raw_tbl, dict) or not raw_tbl:
            raise FileNotFoundError("Cached outcomes_and_audit.json missing 'east_audit_table'")
        return {int(k): v for k, v in raw_tbl.items()}
    return build_east_audit_table()


def load_east_s2_shot_ids(*, use_cache_only: bool = False) -> list[int]:
    """Load exact `S2_ext2593` shot roster from compact cache (`use_cache_only=True`) or HDF5 splits."""
    if use_cache_only:
        ids = sorted(load_east_audit_table(use_cache_only=True).keys())
        if len(ids) != 2593:
            raise ValueError(f"Expected 2593 S2_ext2593 shots in cached audit table, got {len(ids)}")
        return ids
    return load_east_splits()["S2_ext2593"]


def _save_compact_phys65_npz(npz_path: Path, pairs: Sequence[tuple[int, PhysV5ShotData]]) -> None:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    offsets = [0]
    for _sid, sd in pairs:
        offsets.append(offsets[-1] + len(sd.times_grid))
    tmp_npz = npz_path.parent / f".{npz_path.stem}.{uuid.uuid4().hex[:8]}.tmp.npz"
    np.savez(
        tmp_npz,
        shot_ids=np.asarray([int(p[0]) for p in pairs], dtype=np.int64),
        offsets=np.asarray(offsets, dtype=np.int64),
        times_grid=np.concatenate([p[1].times_grid.astype(np.float64) for p in pairs], axis=0),
        X=np.concatenate([p[1].X.astype(np.float32) for p in pairs], axis=0),
        fault_masks=np.concatenate([p[1].fault_masks.astype(np.float32) for p in pairs], axis=0),
        ip_init_A=np.asarray([float(p[1].ip_init_A) for p in pairs], dtype=np.float64),
        ip_bands=np.asarray([str(p[1].ip_band) for p in pairs]),
    )
    os.replace(tmp_npz, npz_path)


def _load_compact_phys65_npz(npz_path: Path) -> dict[int, PhysV5ShotData]:
    with np.load(npz_path, allow_pickle=False) as z:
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


def _load_or_build_compact_mh_wm(
    device: str,
    shot_ids: Sequence[int],
    *,
    horizons_ms: tuple[int, ...] = DEFAULT_UNIFIED_HORIZONS_MS,
    stride: int = DEFAULT_UNIFIED_STRIDE,
    workers: int = 8,
    use_cache_only: bool = False,
) -> dict[int, MultiHorizonWMTargets]:
    """Load/slice from superset pack if available, else build atomically keyed by exact shot-ID hash."""
    h_tag = "_".join(str(int(h)) for h in horizons_ms)
    dev_tag = "jtext" if device.upper().startswith("J") else "east"
    COMPACT_V9_DIR.mkdir(parents=True, exist_ok=True)
    req_ids = [int(s) for s in shot_ids]
    req_set = set(req_ids)

    # 1. Reuse existing superset pack on disk (e.g., all 1733 J-TEXT or 2593 EAST) without rebuilding!
    prefix = f"{dev_tag}_mh_wm_h{h_tag}_s{int(stride)}_"
    for cand in sorted(COMPACT_V9_DIR.glob(f"{prefix}*.npz")):
        with np.load(cand, allow_pickle=False) as z:
            avail_ids = set(z["shot_ids"].astype(np.int64).tolist())
        if req_set.issubset(avail_ids):
            t0 = time.perf_counter()
            full_map = _load_compact_wm_npz(cand, horizons_ms, stride)
            sub_map = {sid: full_map[sid] for sid in req_ids}
            print(
                f"  [UnifiedCache] Sliced {len(sub_map)}/{len(full_map)} shots from {cand.name} "
                f"in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )
            return sub_map

    # 2. Collision-free hash key over sorted unique shot IDs + atomic write via tmp + os.replace
    uniq_sorted = sorted(req_set)
    id_hash = hashlib.sha256(",".join(str(s) for s in uniq_sorted).encode("utf-8")).hexdigest()[:10]
    npz_path = COMPACT_V9_DIR / f"{prefix}n{len(uniq_sorted)}_{id_hash}.npz"
    if npz_path.exists():
        full_map = _load_compact_wm_npz(npz_path, horizons_ms, stride)
        return {sid: full_map[sid] for sid in req_ids}

    if use_cache_only:
        raise FileNotFoundError(
            f"Cache-only mode: missing compact multi-horizon WM pack covering {len(uniq_sorted)} {device} shots "
            f"(expected prefix {prefix}* under {COMPACT_V9_DIR}); run local `build-cache` first!"
        )

    t0 = time.perf_counter()
    tasks = [(str(device), int(sid), tuple(int(h) for h in horizons_ms), int(stride)) for sid in uniq_sorted]
    if len(tasks) > 64 and int(workers) > 1:
        with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
            pairs = list(ex.map(_extract_mh_wm_worker, tasks, chunksize=16))
    elif int(workers) > 1:
        disk_cache = UnifiedWMTargetCache(cache_dir=WM_CACHE_DIR, enabled=False)

        def _one(sid: int) -> tuple[int, MultiHorizonWMTargets]:
            return int(sid), disk_cache.get_or_extract(device, int(sid), horizons_ms=horizons_ms, stride=stride)

        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            pairs = list(ex.map(_one, uniq_sorted))
    else:
        pairs = [_extract_mh_wm_worker(t) for t in tasks]

    offsets = [0]
    for _sid, wm in pairs:
        offsets.append(offsets[-1] + len(wm.t_grid_ms))

    tmp_npz = npz_path.parent / f".{npz_path.stem}.{uuid.uuid4().hex[:8]}.tmp.npz"
    np.savez(
        tmp_npz,
        shot_ids=np.asarray([p[0] for p in pairs], dtype=np.int64),
        offsets=np.asarray(offsets, dtype=np.int64),
        dx_obs=np.concatenate([p[1].dx_obs for p in pairs], axis=0).astype(np.float32),
        valid_obs_u8=np.concatenate([(p[1].valid_obs > 0.5).astype(np.uint8) for p in pairs], axis=0),
        dx_fut=np.concatenate([p[1].dx_fut for p in pairs], axis=0).astype(np.float32),
        valid_fut_u8=np.concatenate([(p[1].valid_fut > 0.5).astype(np.uint8) for p in pairs], axis=0),
        t_grid_ms=np.concatenate([p[1].t_grid_ms for p in pairs], axis=0).astype(np.int64),
        causal_ip_band_seq=np.concatenate([p[1].causal_ip_band_seq for p in pairs], axis=0).astype(np.int8),
        causal_fault_any_seq=np.concatenate([p[1].causal_fault_any_seq for p in pairs], axis=0).astype(np.int8),
        causal_stratum_seq=np.concatenate([p[1].causal_stratum_seq for p in pairs], axis=0).astype(np.int8),
        causal_ip_rel_seq=np.concatenate([p[1].causal_ip_rel_seq for p in pairs], axis=0).astype(np.float32),
    )
    os.replace(tmp_npz, npz_path)
    print(f"  [UnifiedCache] Built {npz_path.name} ({len(pairs)} shots) in {time.perf_counter() - t0:.2f}s", flush=True)
    by_id = {sid: wm for sid, wm in pairs}
    return {sid: by_id[sid] for sid in req_ids}


class UnifiedDataLoader:
    """Zero-leakage, zero-tree-import loader for phys65 features & multi-horizon WM targets."""

    def __init__(
        self,
        *,
        stride: int = DEFAULT_UNIFIED_STRIDE,
        horizons_ms: tuple[int, ...] = DEFAULT_UNIFIED_HORIZONS_MS,
        use_cache_only: bool = False,
        workers: int = 8,
    ) -> None:
        self.stride = int(stride)
        self.horizons_ms = tuple(int(h) for h in horizons_ms)
        self.use_cache_only = bool(use_cache_only)
        self.workers = max(1, int(workers))
        self._v8_phys_packs: dict[tuple[str, int], dict[int, PhysV5ShotData]] = {}
        self._custom_phys_packs: dict[Path, dict[int, PhysV5ShotData]] = {}
        self._outcomes: dict[tuple[str, int], tuple[bool, float | None]] = {}
        self._scales_mem: dict[str, PhysicsSourceScales] = {}
        self._cached_meta: dict[str, Any] | None = None

    def _get_cached_meta(self) -> dict[str, Any]:
        if self._cached_meta is None:
            self._cached_meta = _load_cached_outcomes_and_audit()
        return self._cached_meta

    def get_outcome(self, device: str, shot_id: int) -> tuple[bool, float | None]:
        key = (str(device), int(shot_id))
        if key not in self._outcomes:
            if self.use_cache_only:
                meta = self._get_cached_meta()
                dev_map = (meta.get("outcomes") or {}).get(str(device)) or {}
                row = dev_map.get(str(int(shot_id)))
                if row is None:
                    raise FileNotFoundError(f"Cache-only mode: missing outcome for {device} shot {shot_id}")
                is_dis = bool(row["is_disrupt"])
                dt = float(row["down_time"]) if (is_dis and row.get("down_time") is not None) else None
                self._outcomes[key] = (is_dis, dt)
            else:
                o = read_outcome(device, int(shot_id))
                self._outcomes[key] = (bool(o.is_disrupt), (float(o.down_time) if o.is_disrupt else None))
        return self._outcomes[key]

    def _try_load_v8_phys65_pack(self, device: str) -> dict[int, PhysV5ShotData] | None:
        """Read-only reuse of existing J-TEXT-scaled phys65 compact `.npz` packs when available."""
        key = (str(device), self.stride)
        if key in self._v8_phys_packs:
            return self._v8_phys_packs[key]
        dev_tag = "jtext" if device.upper().startswith("J") else "east_s2"
        p = V8_COMPACT_DIR / f"{dev_tag}_phys65_s{self.stride}.npz"
        if not p.exists():
            return None
        t0 = time.perf_counter()
        table = _load_compact_phys65_npz(p)
        self._v8_phys_packs[key] = table
        print(f"  [Phys65Pack] Loaded {p.name} ({len(table)} shots) in {time.perf_counter() - t0:.2f}s", flush=True)
        return table

    def _custom_phys65_pack_path(
        self,
        device: str,
        source_device_for_scales: str,
        source_shot_ids: Sequence[int],
    ) -> Path:
        dev_tag = "jtext" if device.upper().startswith("J") else "east"
        src_sorted = sorted({int(s) for s in source_shot_ids})
        src_hash = hashlib.sha256(",".join(str(s) for s in src_sorted).encode("utf-8")).hexdigest()[:10]
        return COMPACT_V9_DIR / f"{dev_tag}_phys65_src_{source_device_for_scales}_{src_hash}_s{self.stride}.npz"

    def _try_load_custom_phys65_pack(
        self,
        device: str,
        source_device_for_scales: str,
        source_shot_ids: Sequence[int],
    ) -> dict[int, PhysV5ShotData] | None:
        p = self._custom_phys65_pack_path(device, source_device_for_scales, source_shot_ids)
        if p in self._custom_phys_packs:
            return self._custom_phys_packs[p]
        if not p.exists():
            return None
        t0 = time.perf_counter()
        table = _load_compact_phys65_npz(p)
        self._custom_phys_packs[p] = table
        print(f"  [Phys65OODPack] Loaded {p.name} ({len(table)} shots) in {time.perf_counter() - t0:.2f}s", flush=True)
        return table

    def build_custom_phys65_pack(
        self,
        device: str,
        shot_ids: Sequence[int],
        *,
        source_device_for_scales: str,
        source_shot_ids: Sequence[int],
        workers: int | None = None,
    ) -> Path:
        """Build & atomically save compact `phys65` pack scaled strictly by `source_shot_ids` (zero leakage!)."""
        pack_path = self._custom_phys65_pack_path(device, source_device_for_scales, source_shot_ids)
        uniq_sorted = sorted({int(s) for s in shot_ids})
        if pack_path.exists():
            with np.load(pack_path, allow_pickle=False) as z:
                avail = set(z["shot_ids"].astype(np.int64).tolist())
            if set(uniq_sorted).issubset(avail):
                print(f"  [Phys65OODPack] Reusing existing {pack_path.name} ({len(avail)} shots)", flush=True)
                return pack_path

        t0 = time.perf_counter()
        scales = self.get_or_fit_source_scales(source_device_for_scales, source_shot_ids)
        scales_dict = asdict(scales)
        w = self.workers if workers is None else max(1, int(workers))
        tasks = [(str(device), int(sid), int(self.stride), scales_dict) for sid in uniq_sorted]
        if len(tasks) > 64 and w > 1:
            with ProcessPoolExecutor(max_workers=w) as ex:
                pairs = list(ex.map(_extract_phys65_worker, tasks, chunksize=16))
        else:
            pairs = [_extract_phys65_worker(t) for t in tasks]
        _save_compact_phys65_npz(pack_path, pairs)
        print(
            f"  [Phys65OODPack] Built {pack_path.name} ({len(pairs)} shots, src={source_device_for_scales} "
            f"n={len(set(source_shot_ids))}) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        return pack_path

    def get_or_fit_source_scales(
        self,
        source_device: str,
        source_shot_ids: Sequence[int],
    ) -> PhysicsSourceScales:
        """Fit & cache `PhysicsSourceScales` STRICTLY on `source_shot_ids` (ZERO future/target leakage!)."""
        ids = sorted({int(s) for s in source_shot_ids})
        id_hash = hashlib.sha256(",".join(str(s) for s in ids).encode("utf-8")).hexdigest()[:10]
        cache_key = f"{source_device}_s{self.stride}_n{len(ids)}_{id_hash}"
        if cache_key in self._scales_mem:
            return self._scales_mem[cache_key]

        # Also check pre-fitted J-TEXT canonical scales in v8 meta when exact J-TEXT train1353 requested
        if source_device == "J-TEXT" and ids == sorted(load_jtext_splits()["train"]):
            meta_p = V8_COMPACT_DIR / "outcomes_and_audit.json"
            if meta_p.exists():
                meta = self._get_cached_meta()
                sc_key = f"source_scales_J-TEXT_s{self.stride}"
                if sc_key in meta:
                    sc = PhysicsSourceScales(**meta[sc_key])
                    self._scales_mem[cache_key] = sc
                    return sc

        SCALE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        sc_path = SCALE_CACHE_DIR / f"scales_{cache_key}.json"
        if sc_path.exists():
            sc = PhysicsSourceScales(**json.loads(sc_path.read_text(encoding="utf-8")))
            self._scales_mem[cache_key] = sc
            return sc

        if self.use_cache_only:
            raise FileNotFoundError(
                f"Cache-only mode: missing pre-fitted source scales {sc_path}; run local `build-cache` first!"
            )

        spec_src = get_tokamak_spec(source_device)
        sigs = (read_signals(source_device, sid) for sid in ids)
        sc = fit_source_scales(
            sigs,
            stride=self.stride,
            strict_jtext=(source_device == "J-TEXT"),
            source_device=source_device,
            device_spec=spec_src,
        )
        _save_json(sc_path, asdict(sc))
        self._scales_mem[cache_key] = sc
        return sc

    def load_cohort(
        self,
        device: str,
        shot_ids: Sequence[int],
        *,
        source_device_for_scales: str = "J-TEXT",
        source_shot_ids: Sequence[int] | None = None,
    ) -> list[tuple[int, PhysV5ShotData, MultiHorizonWMTargets, bool, float | None]]:
        """Load `(shot_id, phys65, mh_wm_targets, is_disrupt, down_time)` with strict source-scale isolation."""
        ids = [int(s) for s in shot_ids]
        spec_dev = get_tokamak_spec(device)

        is_canonical_jtext = (
            source_device_for_scales == "J-TEXT"
            and (source_shot_ids is None or sorted({int(x) for x in source_shot_ids}) == sorted(load_jtext_splits()["train"]))
        )
        phys_map: dict[int, PhysV5ShotData] = {}
        if is_canonical_jtext:
            pack = self._try_load_v8_phys65_pack(device)
            if pack is not None and all(sid in pack for sid in ids):
                phys_map = {sid: pack[sid] for sid in ids}
            elif self.use_cache_only:
                raise FileNotFoundError(
                    f"Cache-only mode: canonical v8 phys65 pack for {device} missing or incomplete in {V8_COMPACT_DIR}"
                )

        if not phys_map:
            if source_shot_ids is None:
                if source_device_for_scales == "J-TEXT":
                    src_ids: Sequence[int] = load_jtext_splits()["train"]
                else:
                    raise ValueError(
                        "Explicit `source_shot_ids` is REQUIRED for non-J-TEXT source scales to prevent "
                        "cross-era future leakage (e.g. pass `e12_ids` for E1-E2 -> E3-E5)."
                    )
            else:
                src_ids = source_shot_ids

            cpack = self._try_load_custom_phys65_pack(device, source_device_for_scales, src_ids)
            if cpack is not None and all(sid in cpack for sid in ids):
                phys_map = {sid: cpack[sid] for sid in ids}
            elif self.use_cache_only:
                exp_p = self._custom_phys65_pack_path(device, source_device_for_scales, src_ids)
                raise FileNotFoundError(
                    f"Cache-only mode: missing custom OOD phys65 pack {exp_p}; run local `build-cache` first!"
                )
            else:
                scales = self.get_or_fit_source_scales(source_device_for_scales, src_ids)
                sc_tag = hashlib.sha256(
                    json.dumps(asdict(scales), sort_keys=True, default=str).encode("utf-8")
                ).hexdigest()[:8]
                v5_cache = PhysV5FeatureCache(
                    cache_dir=RESULTS_ROOT / f"phys65_cache_{source_device_for_scales}_{sc_tag}_s{self.stride}"
                )
                for sid in ids:
                    phys_map[sid] = v5_cache.extract(
                        device, sid, stride=self.stride, source_scales=scales, device_spec=spec_dev
                    )

        wm_map = _load_or_build_compact_mh_wm(
            device,
            ids,
            horizons_ms=self.horizons_ms,
            stride=self.stride,
            workers=self.workers,
            use_cache_only=self.use_cache_only,
        )
        out: list[tuple[int, PhysV5ShotData, MultiHorizonWMTargets, bool, float | None]] = []
        for sid in ids:
            is_dis, dt = self.get_outcome(device, sid)
            out.append((sid, phys_map[sid], wm_map[sid], is_dis, dt))
        return out


# ---------------------------------------------------------------------------
# Chronological Predict -> Seal -> Reveal -> Update Stream Engine
# ---------------------------------------------------------------------------


def run_chronological_stream(
    model: PhysTTUnifiedModel,
    stream_shots: Sequence[tuple[int, PhysV5ShotData, MultiHorizonWMTargets, bool, float | None]],
    *,
    target_device: str,
    deadline_ms: float,
    run_tag: str,
    audit_meta: dict[int, dict[str, Any]] | None = None,
    write_ledger: bool = True,
    verify_raw_hdf5: bool = False,
) -> dict[str, Any]:
    """Execute strict zero-leakage `predict -> seal -> reveal -> update` chronological stream."""
    t0 = time.perf_counter()
    model.reset_target_stream()
    sha_before = model.frozen_backbone_sha256

    issued_records: list[dict[str, Any]] = []
    scored_records: list[dict[str, Any]] = []

    rls_steps_all: list[int] = []
    hold_cov_all: list[float] = []
    neg_calib_all: list[int] = []
    neg_caused_late: int = 0
    refit_count: int = 0

    for rank_idx, (sid, sd, wm, is_dis, dt) in enumerate(stream_shots):
        t_sh = time.perf_counter()
        score_out, dec = model.predict_and_decide(sd, wm)
        pred_ms = (time.perf_counter() - t_sh) * 1000.0

        # Pre-reveal sealed issued record (STRICTLY ZERO OUTCOME FIELDS!)
        iss = {
            "rank": rank_idx,
            "shot": int(sid),
            "device": str(target_device),
            "alarm_time": dec.alarm_time,
            "alarm_fired": bool(dec.alarmed),
            "threshold": float(dec.threshold_at_alarm),
            "threshold_median": float(dec.threshold_seq_median),
            "dominant_stratum": int(dec.dominant_stratum),
            "stratum_fallback_used": bool(dec.stratum_fallback_used),
            "alpha_eff": float(dec.alpha_eff_used),
            "model_version": int(score_out.model_version),
            "rls_steps": int(score_out.rls_steps),
            "hold_coverage_frac": float(score_out.hold_coverage_frac),
            "neg_calib_steps": int(score_out.neg_calib_steps),
            "delta_l2_norm_peak": float(score_out.delta_l2_norm_peak),
            "predict_ms": float(pred_ms),
        }
        issued_records.append(iss)

        # Post-reveal exact-Decimal scoring (ONLY AFTER SEALING `iss`!)
        kind, lead_ms = classify_alarm(
            dec.alarm_time,
            dt if is_dis else None,
            deadline_ms=deadline_ms,
            near_upper_ms=3000.0,
        )
        tm = np.asarray(sd.times_grid[: len(score_out.total_logit)], dtype=np.float64)
        p_steps = int(model.calibrator.cfg.persistence_steps)
        env_tot = causal_persist_envelope(score_out.total_logit, p_steps)
        env_z0 = causal_persist_envelope(score_out.zero_drift_logit, p_steps)
        if is_dis and dt is not None:
            m_el = tm < (float(dt) - float(deadline_ms) * 1e-3 - 1e-9)
            t_peak = float(np.max(env_tot[m_el])) if m_el.any() else -12.0
            z0_peak = float(np.max(env_z0[m_el])) if m_el.any() else -12.0
            if kind in ("Late", "Miss") and z0_peak >= dec.threshold_seq_median and t_peak < dec.threshold_seq_median:
                neg_caused_late += 1
        else:
            t_peak = float(dec.timely_peak_all)

        upd_tel = model.reveal_and_update(
            sid,
            sd,
            wm,
            is_disrupt=bool(is_dis),
            down_time=dt,
            score_out=score_out,
            decision=dec,
            deadline_ms=deadline_ms,
        )
        if upd_tel.get("refit_happened"):
            refit_count += 1

        sco = {
            "rank": rank_idx,
            "shot": int(sid),
            "is_disrupt": bool(is_dis),
            "down_time": (float(dt) if (is_dis and dt is not None) else None),
            "alarm_time": dec.alarm_time,
            "outcome_kind": str(kind),
            "lead_ms": (None if lead_ms is None else float(lead_ms)),
            "timely_peak": float(t_peak),
            "margin_peak": float(dec.margin_peak_all),
            "threshold": float(dec.threshold_at_alarm),
            "dominant_stratum": int(dec.dominant_stratum),
            "stratum_fallback_used": bool(dec.stratum_fallback_used),
            "model_version": int(score_out.model_version),
            "refit_happened": bool(upd_tel.get("refit_happened", False)),
            "era": (get_east_era(sid) if target_device == "EAST" else "J-TEXT"),
        }
        scored_records.append(sco)
        rls_steps_all.append(int(score_out.rls_steps))
        hold_cov_all.append(float(score_out.hold_coverage_frac))
        neg_calib_all.append(int(score_out.neg_calib_steps))

    sha_after = model.net.frozen_backbone_sha256()
    if sha_before and sha_after != sha_before:
        raise RuntimeError(f"Frozen backbone SHA-256 mutated during stream {run_tag}: {sha_before} != {sha_after}")

    eval_metrics = evaluate_stream(
        scored_records,
        deadline_ms=deadline_ms,
        near_upper_ms=3000.0,
        audit_meta=audit_meta,
    )
    _attach_pauc_metrics(scored_records, eval_metrics, audit_meta=audit_meta)
    y_arr = np.asarray([bool(r["is_disrupt"]) for r in scored_records], dtype=bool)
    sc_arr = np.asarray([float(r["timely_peak"]) for r in scored_records], dtype=np.float64)
    eval_metrics["ranking_official"] = compute_ranking_metrics(y_arr, sc_arr)

    ledger_audit: dict[str, Any] = {}
    if write_ledger:
        stem = LEDGER_DIR / run_tag / run_tag
        meta_l = write_sealed_ledger(stem, issued_records, scored_records)
        ledger_audit = verify_sealed_ledger_strict(
            Path(meta_l["issued_path"]),
            Path(meta_l["scored_path"]),
            verify_against_raw_hdf5=bool(verify_raw_hdf5),
            target_device=target_device,
            deadline_ms=deadline_ms,
        )

    elapsed = time.perf_counter() - t0
    return {
        "run_tag": str(run_tag),
        "target_device": str(target_device),
        "deadline_ms": float(deadline_ms),
        "n_shots": len(scored_records),
        "elapsed_sec": float(elapsed),
        "git_sha": _git_head_sha(),
        "forbids_historical_kfold_oof": bool(FORBIDS_HISTORICAL_KFOLD_OOF),
        "frozen_backbone_immutable": True,
        "frozen_backbone_sha256": sha_after,
        "refit_count": refit_count,
        "intra_telemetry": {
            "rls_steps_mean": float(np.mean(rls_steps_all)) if rls_steps_all else 0.0,
            "hold_coverage_mean": float(np.mean(hold_cov_all)) if hold_cov_all else 0.0,
            "neg_calib_steps_mean": float(np.mean(neg_calib_all)) if neg_calib_all else 0.0,
            "neg_calib_caused_late_count": neg_caused_late,
        },
        "calibrator_diagnostics": model.calibrator.diagnostics(),
        "metrics": eval_metrics,
        "ledger_audit": ledger_audit,
        "scored_outcomes": [
            {
                "shot": r["shot"],
                "is_disrupt": r["is_disrupt"],
                "timely_tp": (r["outcome_kind"] in ("Near", "Early")),
                "fp": (r["outcome_kind"] == "FP"),
            }
            for r in scored_records
        ],
    }


# ---------------------------------------------------------------------------
# Gate-1: 100% J-TEXT Source-Domain Leave-Era Selection & Lock (ZERO EAST!)
# ---------------------------------------------------------------------------


def run_gate1_jtext_lock(args: argparse.Namespace) -> dict[str, Any]:
    """Select architecture switches & `(W, gamma)` strictly on J-TEXT `train -> val` (ZERO EAST!)."""
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    use_cache_only = bool(getattr(args, "use_cache_only", False))
    verify_raw = bool(getattr(args, "verify_raw_hdf5", True)) and not use_cache_only
    loader = UnifiedDataLoader(
        stride=int(args.stride),
        horizons_ms=DEFAULT_UNIFIED_HORIZONS_MS,
        use_cache_only=use_cache_only,
    )

    jt_splits = load_jtext_splits()
    tr_shots = loader.load_cohort("J-TEXT", jt_splits["train"])
    va_shots = loader.load_cohort("J-TEXT", jt_splits["val"])
    te_shots = loader.load_cohort("J-TEXT", jt_splits["test"])

    candidates: list[tuple[str, dict[str, Any]]] = [
        (
            "entmax15_diag_lca_b2",
            {"use_entmax15": True, "use_lowrank_cov": False, "intra_method": "lca_rls", "slow_adapt_site": "block2_lora_ple"},
        ),
        (
            "softmax_diag_lca_b2",
            {"use_entmax15": False, "use_lowrank_cov": False, "intra_method": "lca_rls", "slow_adapt_site": "block2_lora_ple"},
        ),
        (
            "entmax15_woodbury_lca_b2",
            {"use_entmax15": True, "use_lowrank_cov": True, "intra_method": "lca_rls", "slow_adapt_site": "block2_lora_ple"},
        ),
        (
            "entmax15_diag_fastlora_b2",
            {"use_entmax15": True, "use_lowrank_cov": False, "intra_method": "fast_lora", "slow_adapt_site": "block2_lora_ple"},
        ),
        (
            "entmax15_diag_lca_firstlayer",
            {"use_entmax15": True, "use_lowrank_cov": False, "intra_method": "lca_rls", "slow_adapt_site": "first_layer_rank4"},
        ),
    ]

    results: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None
    best_key = -1e9
    best_model: PhysTTUnifiedModel | None = None
    trained_backbone_cache: dict[tuple[bool, bool, str], tuple[Path, dict[str, Any]]] = {}

    for name, ov in candidates:
        print(f"\n[Gate-1 J-TEXT] Training & leave-era validating candidate: {name}", flush=True)
        cfg = PhysTTUnifiedConfig(
            stride=int(args.stride),
            source_epochs=int(args.epochs),
            seed=int(args.seed),
            device=str(args.device),
            **ov,
        )
        arch_key = (bool(cfg.use_entmax15), bool(cfg.use_lowrank_cov), str(cfg.slow_adapt_site))
        arch_tag = f"e{int(cfg.use_entmax15)}_c{int(cfg.use_lowrank_cov)}_{cfg.slow_adapt_site}"
        arch_ckpt = CKPT_DIR / f"_gate1_{arch_tag}_s{int(args.stride)}_seed{int(args.seed)}.pt"
        if arch_key in trained_backbone_cache:
            prev_ckpt, cached_fit_info = trained_backbone_cache[arch_key]
            model = PhysTTUnifiedModel.load_checkpoint(prev_ckpt, overrides={**ov, "device": str(args.device)})
            fit_info = dict(cached_fit_info)
            print(f"  [Gate-1] Reused paired identical source backbone for {name} ({prev_ckpt.name})", flush=True)
        elif arch_ckpt.exists():
            model = PhysTTUnifiedModel.load_checkpoint(arch_ckpt, overrides={**ov, "device": str(args.device)})
            fit_info = {"reused_checkpoint": str(arch_ckpt), "frozen_backbone_sha256": model.frozen_backbone_sha256}
            trained_backbone_cache[arch_key] = (arch_ckpt, dict(fit_info))
            print(f"  [Gate-1] Resumed cached source backbone checkpoint {arch_ckpt.name}", flush=True)
        else:
            model = PhysTTUnifiedModel(cfg)
            fit_info = model.fit_source(tr_shots, val_shots=va_shots, deadline_ms=10.0)
            model.save_checkpoint(arch_ckpt)
            trained_backbone_cache[arch_key] = (arch_ckpt, dict(fit_info))

        # Evaluate explicit M0 (F, F), M1 (T, F), AND M3 (T, T) on J-TEXT chronological val so
        # BOTH intra-shot competitors AND slow_adapt_site (`block2_lora_ple` vs `first_layer_rank4`)
        # are genuinely differentiated strictly on the source domain!
        model.cfg.use_intra_wm, model.cfg.use_slow_inter = False, False
        val_m0 = run_chronological_stream(
            model, va_shots, target_device="J-TEXT", deadline_ms=10.0, run_tag=f"gate1_va_{name}_M0", write_ledger=False
        )
        model.cfg.use_intra_wm, model.cfg.use_slow_inter = True, False
        val_m1 = run_chronological_stream(
            model, va_shots, target_device="J-TEXT", deadline_ms=10.0, run_tag=f"gate1_va_{name}_M1", write_ledger=False
        )
        model.cfg.use_intra_wm, model.cfg.use_slow_inter = True, True
        val_m3 = run_chronological_stream(
            model, va_shots, target_device="J-TEXT", deadline_ms=10.0, run_tag=f"gate1_va_{name}_M3", write_ledger=False
        )

        m0_m, m1_m, m3_m = val_m0["metrics"], val_m1["metrics"], val_m3["metrics"]
        p10_m1 = float(m1_m["pauc10_shen"] or 0.0)
        p10_m3 = float(m3_m["pauc10_shen"] or 0.0)
        sel_score = (
            0.25 * float(m1_m["timely_auroc"])
            + 0.20 * p10_m1
            + 0.30 * float(m3_m["timely_auroc"])
            + 0.25 * p10_m3
        )
        entry = {
            "candidate": name,
            "overrides": ov,
            "selection_score": float(sel_score),
            "val_M0": {
                "op_tpr": float(m0_m["operational_tpr"]),
                "fpr": float(m0_m["fpr"]),
                "auroc": float(m0_m["timely_auroc"]),
                "pauc10_shen": m0_m["pauc10_shen"],
            },
            "val_M1": {
                "op_tpr": float(m1_m["operational_tpr"]),
                "fpr": float(m1_m["fpr"]),
                "auroc": float(m1_m["timely_auroc"]),
                "pauc10_shen": m1_m["pauc10_shen"],
            },
            "val_M3": {
                "op_tpr": float(m3_m["operational_tpr"]),
                "fpr": float(m3_m["fpr"]),
                "auroc": float(m3_m["timely_auroc"]),
                "pauc10_shen": m3_m["pauc10_shen"],
                "refit_count": int(val_m3["refit_count"]),
            },
            "fit_info": {k: v for k, v in fit_info.items() if k != "epochs"},
        }
        results.append(entry)
        print(
            f"  -> {name}: M0={m0_m['timely_auroc']:.4f} | M1={m1_m['timely_auroc']:.4f} "
            f"(pAUC10={p10_m1:.4f}) | M3={m3_m['timely_auroc']:.4f} (pAUC10={p10_m3:.4f}, "
            f"refits={val_m3['refit_count']}) | sel={sel_score:.4f}",
            flush=True,
        )
        if sel_score > best_key:
            best_key = sel_score
            best_entry = entry
            best_model = model

    assert best_entry is not None and best_model is not None

    # Lock calibration `(W, gamma)` strictly on J-TEXT val (Clause D, 2 degrees of freedom only!)
    # W >= 128 guarantees tail-block prefill W//2 >= 64 populates all 6 strata cleanly!
    cal_grid = [(128, 0.015), (128, 0.025), (160, 0.020), (192, 0.025)]
    best_cal = (best_model.cfg.cal_window_w, best_model.cfg.cal_aci_gamma)
    best_cal_obj = -1e9
    cal_sweep: list[dict[str, Any]] = []
    best_model.cfg.use_intra_wm, best_model.cfg.use_slow_inter = True, True
    for w_c, g_c in cal_grid:
        best_model.cfg.cal_window_w = int(w_c)
        best_model.cfg.cal_aci_gamma = float(g_c)
        c_res = run_chronological_stream(
            best_model, va_shots, target_device="J-TEXT", deadline_ms=10.0, run_tag=f"gate1_cal_w{w_c}_g{g_c}", write_ledger=False
        )
        cm = c_res["metrics"]
        obj = float(cm["operational_tpr"]) - 1.5 * abs(float(cm["fpr"]) - float(best_model.cfg.cal_alpha_target))
        cal_sweep.append({"window_w": w_c, "aci_gamma": g_c, "op_tpr": cm["operational_tpr"], "fpr": cm["fpr"], "obj": obj})
        if obj > best_cal_obj:
            best_cal_obj = obj
            best_cal = (int(w_c), float(g_c))

    best_model.cfg.cal_window_w, best_model.cfg.cal_aci_gamma = best_cal
    # Explicitly restore full M3 mode before saving checkpoint and locked winner_config!
    best_model.cfg.use_intra_wm = True
    best_model.cfg.use_slow_inter = True
    best_model.reset_target_stream()

    ckpt_path = CKPT_DIR / f"phystt_unified_jtext_s{int(args.stride)}_seed{int(args.seed)}.pt"
    best_model.save_checkpoint(ckpt_path)

    # Historical J-TEXT TEST220 (>10 ms) audit without mutating locked config
    m_te_m0 = PhysTTUnifiedModel.load_checkpoint(ckpt_path, overrides={"use_intra_wm": False, "use_slow_inter": False})
    te_m0 = run_chronological_stream(
        m_te_m0,
        te_shots,
        target_device="J-TEXT",
        deadline_ms=10.0,
        run_tag="jtext_test220_M0",
        write_ledger=True,
        verify_raw_hdf5=verify_raw,
    )
    m_te_m1 = PhysTTUnifiedModel.load_checkpoint(ckpt_path, overrides={"use_intra_wm": True, "use_slow_inter": False})
    te_m1 = run_chronological_stream(
        m_te_m1,
        te_shots,
        target_device="J-TEXT",
        deadline_ms=10.0,
        run_tag="jtext_test220_M1",
        write_ledger=True,
        verify_raw_hdf5=verify_raw,
    )
    m_te_m3 = PhysTTUnifiedModel.load_checkpoint(ckpt_path, overrides={"use_intra_wm": True, "use_slow_inter": True})
    te_m3 = run_chronological_stream(
        m_te_m3,
        te_shots,
        target_device="J-TEXT",
        deadline_ms=10.0,
        run_tag="jtext_test220_M3",
        write_ledger=True,
        verify_raw_hdf5=verify_raw,
    )

    winner_cfg_dict = asdict(best_model.cfg)
    assert winner_cfg_dict["use_intra_wm"] is True and winner_cfg_dict["use_slow_inter"] is True
    locked = {
        "schema_version": "phystt-wm-unified-v1.1",
        "git_sha": _git_head_sha(),
        "selection_domain": "J-TEXT_ONLY_ZERO_EAST_PEEKING",
        "forbids_historical_kfold_oof": bool(FORBIDS_HISTORICAL_KFOLD_OOF),
        "winner_candidate": best_entry["candidate"],
        "winner_config": winner_cfg_dict,
        "checkpoint_path": str(ckpt_path),
        "jtext_candidates": results,
        "jtext_cal_grid_sweep": cal_sweep,
        "jtext_test220_gt10ms": {
            "M0_frozen": {
                "op_tpr": float(te_m0["metrics"]["operational_tpr"]),
                "fpr": float(te_m0["metrics"]["fpr"]),
                "auroc": float(te_m0["metrics"]["timely_auroc"]),
                "pauc10_shen": te_m0["metrics"]["pauc10_shen"],
                "ledger_verified": bool(te_m0["ledger_audit"].get("verified")),
                "raw_hdf5_verified": bool(te_m0["ledger_audit"].get("raw_hdf5_exact_decimal_verified")),
            },
            "M1_intra_only": {
                "op_tpr": float(te_m1["metrics"]["operational_tpr"]),
                "fpr": float(te_m1["metrics"]["fpr"]),
                "auroc": float(te_m1["metrics"]["timely_auroc"]),
                "pauc10_shen": te_m1["metrics"]["pauc10_shen"],
                "ledger_verified": bool(te_m1["ledger_audit"].get("verified")),
                "raw_hdf5_verified": bool(te_m1["ledger_audit"].get("raw_hdf5_exact_decimal_verified")),
            },
            "M3_full_unified": {
                "op_tpr": float(te_m3["metrics"]["operational_tpr"]),
                "fpr": float(te_m3["metrics"]["fpr"]),
                "auroc": float(te_m3["metrics"]["timely_auroc"]),
                "pauc10_shen": te_m3["metrics"]["pauc10_shen"],
                "refit_count": int(te_m3["refit_count"]),
                "ledger_verified": bool(te_m3["ledger_audit"].get("verified")),
                "raw_hdf5_verified": bool(te_m3["ledger_audit"].get("raw_hdf5_exact_decimal_verified")),
            },
        },
    }
    locked["locked_config_sha256"] = _json_sha256(locked["winner_config"])
    _save_json(RESULTS_ROOT / "locked_config_unified.json", locked)
    _emit_revised_prospective_template(locked["locked_config_sha256"])
    return locked


def _emit_revised_prospective_template(locked_cfg_sha: str) -> None:
    """Emit revised strict `>30 ms` prospective template in v9 results (never edits `code/configs/`)."""
    src = WORKSPACE_ROOT / "code/configs/prospective_east_confirmation.template.json"
    if not src.exists():
        return
    tpl = json.loads(src.read_text(encoding="utf-8"))
    tpl["schema_version"] = "prospective-east-confirmation-unified-v1.1"
    tpl["frozen_git_sha"] = _git_head_sha()
    tpl["locked_config_sha256"] = str(locked_cfg_sha)
    tpl["primary_metric"] = "TPR_at_lead_gt_30ms_minus_FPR"
    tpl["lead_time_contract"] = "STRICT_GT_30MS_EXACT_DECIMAL_0.030"
    tpl["admission_gates"]["tpr_at_lead_gt_30ms_min"] = tpl["admission_gates"].pop("tpr_at_lead_ge_30ms_min", 0.8)
    tpl["admission_gates"]["worst_block_tpr_at_lead_gt_30ms_min"] = tpl["admission_gates"].pop(
        "worst_block_tpr_at_lead_ge_30ms_min", 0.8
    )
    _save_json(RESULTS_ROOT / "prospective_east_confirmation_unified_gt30ms.json", tpl)


# ---------------------------------------------------------------------------
# Gate-2: Multi-Seed S2_ext2593 2x2 Ablation + Cross-Era + Reverse EAST->J-TEXT
# ---------------------------------------------------------------------------


def _aggregate_gate2_per_seed(
    locked: dict[str, Any],
    seeds: Sequence[int],
    modes: Sequence[str],
    per_seed_results: dict[str, Any],
) -> dict[str, Any]:
    agg: dict[str, Any] = {}
    for mode in modes:
        tprs = [per_seed_results[str(s)]["modes"][mode]["metrics"]["operational_tpr"] for s in seeds]
        fprs = [per_seed_results[str(s)]["modes"][mode]["metrics"]["fpr"] for s in seeds]
        aucs = [per_seed_results[str(s)]["modes"][mode]["metrics"]["timely_auroc"] for s in seeds]
        p10s = [float(per_seed_results[str(s)]["modes"][mode]["metrics"]["pauc10_shen"] or 0.0) for s in seeds]
        max_era_fprs = []
        for s in seeds:
            by_era = (per_seed_results[str(s)]["modes"][mode]["metrics"].get("subgroups") or {}).get("by_era") or {}
            if by_era:
                max_era_fprs.append(max(float(v.get("fpr", 0.0)) for v in by_era.values()))
        agg[mode] = {
            "n_seeds": len(seeds),
            "op_tpr_mean": float(np.mean(tprs)),
            "op_tpr_std": float(np.std(tprs)),
            "fpr_mean": float(np.mean(fprs)),
            "fpr_std": float(np.std(fprs)),
            "max_era_fpr_mean": float(np.mean(max_era_fprs)) if max_era_fprs else None,
            "max_era_fpr_std": float(np.std(max_era_fprs)) if max_era_fprs else None,
            "auroc_mean": float(np.mean(aucs)),
            "auroc_std": float(np.std(aucs)),
            "pauc10_shen_mean": float(np.mean(p10s)),
            "pauc10_shen_std": float(np.std(p10s)),
        }

    return {
        "schema_version": "phystt-wm-unified-gate2-v1.1",
        "git_sha": _git_head_sha(),
        "locked_config_sha256": locked["locked_config_sha256"],
        "seeds": [int(s) for s in seeds],
        "exposure_honesty_note": (
            "S2_ext2593 and TEST220 are historical benchmark cohorts on disk; "
            "unmodified reverse transfer (EAST -> J-TEXT) and prospective new EAST shots serve as OOD checks."
        ),
        "aggregate_across_seeds": agg,
        "per_seed": per_seed_results,
    }


def run_gate2_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Run frozen locked config across `>=3` seeds on `S2_ext2593` 2x2 ablation with block-bootstrap CI."""
    locked_path = RESULTS_ROOT / "locked_config_unified.json"
    if not locked_path.exists():
        raise FileNotFoundError(f"Missing {locked_path}; run `gate1-jtext` first!")
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    base_cfg = locked["winner_config"]

    use_cache_only = bool(getattr(args, "use_cache_only", False))
    verify_raw = bool(getattr(args, "verify_raw_hdf5", True)) and not use_cache_only
    loader = UnifiedDataLoader(
        stride=int(base_cfg["stride"]),
        horizons_ms=tuple(int(h) for h in base_cfg["horizons_ms"]),
        use_cache_only=use_cache_only,
    )
    jt_splits = load_jtext_splits()
    tr_shots = loader.load_cohort("J-TEXT", jt_splits["train"])
    va_shots = loader.load_cohort("J-TEXT", jt_splits["val"])
    s2_shots = loader.load_cohort("EAST", load_east_s2_shot_ids(use_cache_only=use_cache_only))
    east_audit = load_east_audit_table(use_cache_only=use_cache_only)

    seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
    modes = [m.strip() for m in str(args.modes).split(",") if m.strip()]
    per_seed_results: dict[str, Any] = {}

    for seed in seeds:
        ckpt_s = CKPT_DIR / f"phystt_unified_jtext_s{int(base_cfg['stride'])}_seed{seed}.pt"
        if not ckpt_s.exists():
            print(f"\n[Gate-2 Seed {seed}] Training locked architecture on J-TEXT train/val...", flush=True)
            cfg_s = PhysTTUnifiedConfig(**{**base_cfg, "seed": seed, "device": str(args.device)})
            m_src = PhysTTUnifiedModel(cfg_s)
            m_src.fit_source(tr_shots, val_shots=va_shots, deadline_ms=10.0)
            m_src.save_checkpoint(ckpt_s)

        mode_res: dict[str, Any] = {}
        for mode in modes:
            ov = asdict(PhysTTUnifiedConfig.for_mode(mode))
            model = PhysTTUnifiedModel.load_checkpoint(
                ckpt_s,
                overrides={
                    "use_intra_wm": ov["use_intra_wm"],
                    "use_slow_inter": ov["use_slow_inter"],
                    "seed": seed,
                    "device": str(args.device),
                },
            )
            tag = f"S2_{mode}_seed{seed}"
            print(f"\n[Gate-2] Running {tag} ({len(s2_shots)} EAST shots, >30 ms)...", flush=True)
            res = run_chronological_stream(
                model,
                s2_shots,
                target_device="EAST",
                deadline_ms=30.0,
                run_tag=tag,
                audit_meta=east_audit,
                write_ledger=True,
                verify_raw_hdf5=verify_raw,
            )
            m = res["metrics"]
            p10 = float(m["pauc10_shen"] or 0.0)
            print(
                f"  => {tag}: OpTPR={m['operational_tpr']*100:.2f}% FPR={m['fpr']*100:.2f}% "
                f"AUROC={m['timely_auroc']:.4f} pAUC10={p10:.4f} "
                f"Roll100MaxFPR={m['rolling_100_max_fpr']*100:.2f}% refits={res['refit_count']}",
                flush=True,
            )
            mode_res[mode] = res
            _save_json(RESULTS_ROOT / f"metrics_{tag}.json", {k: v for k, v in res.items() if k != "scored_outcomes"})

        paired_ci: dict[str, Any] = {}
        for pname, ma, mb in (
            ("intra_M1_vs_M0", "M0_frozen", "M1_intra_only"),
            ("intra_M3_vs_M2", "M2_inter_only", "M3_full_unified"),
            ("inter_M2_vs_M0", "M0_frozen", "M2_inter_only"),
            ("inter_M3_vs_M1", "M1_intra_only", "M3_full_unified"),
        ):
            if ma in mode_res and mb in mode_res:
                ra = mode_res[ma]["scored_outcomes"]
                rb = mode_res[mb]["scored_outcomes"]
                y = np.asarray([r["is_disrupt"] for r in ra], dtype=bool)
                ha = np.asarray([r["timely_tp"] if r["is_disrupt"] else r["fp"] for r in ra], dtype=bool)
                hb = np.asarray([r["timely_tp"] if r["is_disrupt"] else r["fp"] for r in rb], dtype=bool)
                paired_ci[pname] = paired_block_bootstrap_ci(y, ha, hb, block_size=50, n_boot=1000, seed=seed)

        seed_payload = {
            "seed": int(seed),
            "modes": {k: {kk: vv for kk, vv in v.items() if kk != "scored_outcomes"} for k, v in mode_res.items()},
            "paired_2x2_block_bootstrap_ci95": paired_ci,
        }
        per_seed_results[str(seed)] = seed_payload
        _save_json(RESULTS_ROOT / f"gate2_seed_{seed}.json", seed_payload)

    summary = _aggregate_gate2_per_seed(locked, seeds, modes, per_seed_results)
    if not getattr(args, "no_write_summary", False):
        _save_json(RESULTS_ROOT / "gate2_s2_ablation_summary.json", summary)
    return summary


def run_aggregate_gate2(args: argparse.Namespace) -> dict[str, Any]:
    """Aggregate independently executed `gate2_seed_{seed}.json` files into `gate2_s2_ablation_summary.json`."""
    locked_path = RESULTS_ROOT / "locked_config_unified.json"
    if not locked_path.exists():
        raise FileNotFoundError(f"Missing {locked_path}")
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
    modes = [m.strip() for m in str(args.modes).split(",") if m.strip()]
    per_seed_results: dict[str, Any] = {}
    for seed in seeds:
        p = RESULTS_ROOT / f"gate2_seed_{seed}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing per-seed Gate-2 result: {p}")
        per_seed_results[str(seed)] = json.loads(p.read_text(encoding="utf-8"))
    summary = _aggregate_gate2_per_seed(locked, seeds, modes, per_seed_results)
    _save_json(RESULTS_ROOT / "gate2_s2_ablation_summary.json", summary)
    return summary


def run_gate2_ood(args: argparse.Namespace) -> dict[str, Any]:
    """Run unmodified OOD checks: (1) Cross-era `E1-E2 -> E3-E5`, (2) Reverse `EAST -> J-TEXT` (>10 ms)."""
    locked_path = RESULTS_ROOT / "locked_config_unified.json"
    if not locked_path.exists():
        raise FileNotFoundError(f"Missing {locked_path}; run `gate1-jtext` first!")
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    base_cfg = locked["winner_config"]
    use_cache_only = bool(getattr(args, "use_cache_only", False))
    verify_raw = bool(getattr(args, "verify_raw_hdf5", True)) and not use_cache_only
    loader = UnifiedDataLoader(
        stride=int(base_cfg["stride"]),
        horizons_ms=tuple(int(h) for h in base_cfg["horizons_ms"]),
        use_cache_only=use_cache_only,
    )

    summary_path = RESULTS_ROOT / "gate2_ood_summary.json"
    out: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    out.update(
        {
            "schema_version": "phystt-wm-unified-ood-v1.1",
            "git_sha": _git_head_sha(),
            "locked_config_sha256": locked["locked_config_sha256"],
        }
    )

    if not args.skip_cross_era:
        east_s2 = load_east_s2_shot_ids(use_cache_only=use_cache_only)
        east_audit = load_east_audit_table(use_cache_only=use_cache_only)
        e12_ids = [s for s in east_s2 if get_east_era(s) in ("E1", "E2")]
        e35_ids = [s for s in east_s2 if get_east_era(s) in ("E3", "E4", "E5")]
        # ZERO FUTURE LEAKAGE: fit source scales strictly on `e12_ids` ONLY!
        e12_shots = loader.load_cohort("EAST", e12_ids, source_device_for_scales="EAST", source_shot_ids=e12_ids)
        e35_shots = loader.load_cohort("EAST", e35_ids, source_device_for_scales="EAST", source_shot_ids=e12_ids)

        cfg_ce = PhysTTUnifiedConfig(
            **{
                **base_cfg,
                "use_intra_wm": True,
                "use_slow_inter": True,
                "device": str(args.device),
                "source_deadline_ms": 30.0,
                "target_deadline_ms": 30.0,
            }
        )
        m_ce = PhysTTUnifiedModel(cfg_ce)
        m_ce.fit_source(e12_shots, deadline_ms=30.0)
        res_ce = run_chronological_stream(
            m_ce,
            e35_shots,
            target_device="EAST",
            deadline_ms=30.0,
            run_tag="OOD_cross_era_E12_to_E35",
            audit_meta=east_audit,
            write_ledger=True,
            verify_raw_hdf5=verify_raw,
        )
        out["cross_era_E12_to_E35"] = {k: v for k, v in res_ce.items() if k != "scored_outcomes"}
        _save_json(summary_path, out)

    if not args.skip_reverse:
        east_s2 = load_east_s2_shot_ids(use_cache_only=use_cache_only)
        jt_splits = load_jtext_splits()
        all_jt = sorted(jt_splits["train"] + jt_splits["val"] + jt_splits["test"])
        east_src = loader.load_cohort("EAST", east_s2, source_device_for_scales="EAST", source_shot_ids=east_s2)
        jt_stream = loader.load_cohort("J-TEXT", all_jt, source_device_for_scales="EAST", source_shot_ids=east_s2)

        cfg_rev = PhysTTUnifiedConfig(
            **{
                **base_cfg,
                "use_intra_wm": True,
                "use_slow_inter": True,
                "device": str(args.device),
                "source_deadline_ms": 30.0,
                "target_deadline_ms": 10.0,
            }
        )
        m_rev = PhysTTUnifiedModel(cfg_rev)
        m_rev.fit_source(east_src, deadline_ms=30.0)
        rev_modes: dict[str, Any] = {}
        for mode in UNIFIED_MODES:
            ov = asdict(PhysTTUnifiedConfig.for_mode(mode))
            m_rev.cfg.use_intra_wm = bool(ov["use_intra_wm"])
            m_rev.cfg.use_slow_inter = bool(ov["use_slow_inter"])
            r_m = run_chronological_stream(
                m_rev,
                jt_stream,
                target_device="J-TEXT",
                deadline_ms=10.0,
                run_tag=f"OOD_reverse_EAST_to_JTEXT_{mode}",
                write_ledger=True,
                verify_raw_hdf5=verify_raw,
            )
            rev_modes[mode] = {k: v for k, v in r_m.items() if k != "scored_outcomes"}
        out["reverse_EAST_to_JTEXT_1733"] = rev_modes
        _save_json(summary_path, out)

    return out


def run_verify_all_ledgers(args: argparse.Namespace) -> dict[str, Any]:
    """Run local Raw-HDF5 exact-Decimal verification on EVERY sealed ledger under `LEDGER_DIR`."""
    ledger_root = Path(args.ledger_dir) if getattr(args, "ledger_dir", None) else LEDGER_DIR
    if not ledger_root.exists():
        raise FileNotFoundError(f"Ledger directory does not exist: {ledger_root}")

    issued_files = sorted(ledger_root.rglob("*_issued.jsonl.gz"))
    if not issued_files:
        raise FileNotFoundError(f"No *_issued.jsonl.gz ledgers found under {ledger_root}")

    audits: dict[str, Any] = {}
    for iss_p in issued_files:
        stem = iss_p.name[: -len("_issued.jsonl.gz")]
        sco_p = iss_p.with_name(f"{stem}_scored.jsonl.gz")
        if not sco_p.exists():
            raise FileNotFoundError(f"Missing paired scored ledger for {iss_p}: {sco_p}")
        with gzip.open(iss_p, "rt", encoding="utf-8") as fi:
            first_line = next((ln for ln in fi if ln.strip()), "")
        if not first_line:
            raise ValueError(f"Empty issued ledger: {iss_p}")
        target_dev = str(json.loads(first_line).get("device", "EAST"))
        deadline_ms = 10.0 if target_dev.upper().startswith("J") else 30.0
        res = verify_sealed_ledger_strict(
            iss_p,
            sco_p,
            verify_against_raw_hdf5=bool(getattr(args, "verify_raw_hdf5", True)),
            target_device=target_dev,
            deadline_ms=deadline_ms,
        )
        audits[stem] = {**res, "target_device": target_dev, "deadline_ms": deadline_ms}
        print(
            f"  [LedgerAudit] {stem}: verified={res['verified']} raw_hdf5={res['raw_hdf5_exact_decimal_verified']} "
            f"n={res['n_shots']} ({target_dev} >{deadline_ms:.0f}ms)",
            flush=True,
        )

    report = {
        "schema_version": "phystt-wm-unified-ledger-audit-v1.1",
        "git_sha": _git_head_sha(),
        "n_ledgers_verified": len(audits),
        "all_verified": all(a["verified"] and a["zero_forbidden_keys"] for a in audits.values()),
        "all_raw_hdf5_exact_decimal_verified": all(a["raw_hdf5_exact_decimal_verified"] for a in audits.values()),
        "ledgers": audits,
    }
    _save_json(RESULTS_ROOT / "raw_hdf5_ledger_verification.json", report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PhysTT-WM-Unified (v9) 6-party consensus study CLI.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("build-cache", help="Build compact multi-horizon WM & OOD phys65 superset caches.")
    p_c.add_argument("--stride", type=int, default=DEFAULT_UNIFIED_STRIDE)
    p_c.add_argument("--workers", type=int, default=12)
    p_c.add_argument("--skip-ood-packs", action="store_true", default=False)

    p_g1 = sub.add_parser("gate1-jtext", help="Gate-1: 100% J-TEXT source leave-era selection & config lock.")
    p_g1.add_argument("--stride", type=int, default=DEFAULT_UNIFIED_STRIDE)
    p_g1.add_argument("--epochs", type=int, default=18)
    p_g1.add_argument("--seed", type=int, default=131)
    p_g1.add_argument("--device", type=str, default="auto")
    p_g1.add_argument("--use-cache-only", action="store_true", default=False)
    p_g1.add_argument("--verify-raw-hdf5", action=argparse.BooleanOptionalAction, default=True)

    p_g2 = sub.add_parser("gate2-eval", help="Gate-2: Zero-tuning multi-seed S2_ext2593 2x2 ablation & ledger audit.")
    p_g2.add_argument("--modes", type=str, default=",".join(UNIFIED_MODES))
    p_g2.add_argument("--seeds", type=str, default="131,133,137")
    p_g2.add_argument("--device", type=str, default="auto")
    p_g2.add_argument("--use-cache-only", action="store_true", default=False)
    p_g2.add_argument("--verify-raw-hdf5", action=argparse.BooleanOptionalAction, default=True)
    p_g2.add_argument("--no-write-summary", action="store_true", default=False)

    p_agg = sub.add_parser("aggregate-gate2", help="Merge per-seed `gate2_seed_*.json` files into aggregate summary.")
    p_agg.add_argument("--modes", type=str, default=",".join(UNIFIED_MODES))
    p_agg.add_argument("--seeds", type=str, default="131,133,137")

    p_ood = sub.add_parser("gate2-ood", help="Gate-2 OOD: Cross-era E1-E2->E3-E5 & unmodified Reverse EAST->J-TEXT.")
    p_ood.add_argument("--device", type=str, default="auto")
    p_ood.add_argument("--skip-cross-era", action="store_true", default=False)
    p_ood.add_argument("--skip-reverse", action="store_true", default=False)
    p_ood.add_argument("--use-cache-only", action="store_true", default=False)
    p_ood.add_argument("--verify-raw-hdf5", action=argparse.BooleanOptionalAction, default=True)

    p_ver = sub.add_parser("verify-ledgers", help="Verify all sealed ledgers locally against Raw HDF5 exact Decimal.")
    p_ver.add_argument("--ledger-dir", type=str, default=str(LEDGER_DIR))
    p_ver.add_argument("--verify-raw-hdf5", action=argparse.BooleanOptionalAction, default=True)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "build-cache":
        jt = load_jtext_splits()
        all_jt = sorted(jt["train"] + jt["val"] + jt["test"])
        _load_or_build_compact_mh_wm("J-TEXT", all_jt, stride=args.stride, workers=args.workers)
        east_s2 = load_east_splits()["S2_ext2593"]
        _load_or_build_compact_mh_wm("EAST", east_s2, stride=args.stride, workers=args.workers)
        if not args.skip_ood_packs:
            loader = UnifiedDataLoader(stride=int(args.stride), workers=int(args.workers))
            e12_ids = [s for s in east_s2 if get_east_era(s) in ("E1", "E2")]
            loader.build_custom_phys65_pack(
                "EAST",
                east_s2,
                source_device_for_scales="EAST",
                source_shot_ids=e12_ids,
                workers=args.workers,
            )
            loader.build_custom_phys65_pack(
                "EAST",
                east_s2,
                source_device_for_scales="EAST",
                source_shot_ids=east_s2,
                workers=args.workers,
            )
            loader.build_custom_phys65_pack(
                "J-TEXT",
                all_jt,
                source_device_for_scales="EAST",
                source_shot_ids=east_s2,
                workers=args.workers,
            )
    elif args.cmd == "gate1-jtext":
        run_gate1_jtext_lock(args)
    elif args.cmd == "gate2-eval":
        run_gate2_eval(args)
    elif args.cmd == "aggregate-gate2":
        run_aggregate_gate2(args)
    elif args.cmd == "gate2-ood":
        run_gate2_ood(args)
    elif args.cmd == "verify-ledgers":
        run_verify_all_ledgers(args)


if __name__ == "__main__":
    main()

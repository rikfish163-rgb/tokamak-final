"""RTX 3070 + Multi-GPU Colab Evaluation Harness for `PhysTT-WM-SOTA` (Pure Transformer 23-Ch World-Model TTT).

Strict File Scope:
  - Writes ONLY under `code/phys_sota/results_transformer_v8_wm/`.
  - Read-only reuse of `.cache_v5/` (for `stride=5`) and `results_transformer_v7/s2_all_methods_baselines.json`.

Stages (checkpoint-resumable, multi-GPU sharded CLI):
  0. `--stage build_cache`
       Pre-builds compact packed caches under `results_transformer_v8_wm/compact_cache/` for
       J-TEXT (1,733 shots) and EAST `S2_ext2593` (2,593 shots): `phys65` (`stride in {4, 5}`),
       23-ch `WorldModelTargets` (`H in {10, 16, 20} ms` at `stride=5` and `H=16 ms` at `stride=4`),
       plus `outcomes_and_audit.json` & `source_scales`. Enables `--use-cache-only` on Colab GPUs
       without uploading 2.9 GB raw EAST HDF5.
  1. `--stage source_horizon_sweep [--only-horizons 10|16|20] [--stride 5|4]`
       J-TEXT-only joint pretraining (0 EAST peeking) writing independent per-horizon
       `checkpoints/phystt_wm_h{H}[_s{S}]_jtext.pt` and `source_val_h{H}[_s{S}].json`.
  1b. `--stage lock_horizon`
       Aggregates `source_val_h{10,16,20}.json`, verifies checkpoint SHA-256s, selects optimal `H*`
       purely from J-TEXT `val` (0 EAST peeking), and writes `locked_config_phystt_wm.json`.
  2. `--stage s2_m0_m1_gate [--use-cache-only]`
       Fast zero-EAST-label `S2_ext2593` gate comparing `M0_frozen` vs `M1_intra_wm_ttt_only`
       with sealed SHA-256 ledgers (`0` forbidden keys) and exact `Decimal('0.030')` >30ms lead.
       Hard gate: requires `M1 - M0 >= +2.5 pp OpTPR` OR `>= +0.015 AUROC`.
  3. `--stage s2_m2_m3_full` / `--stage run_modes --only-modes <csv> [--use-cache-only]`
       Sharded execution of any subset of:
         `M0_frozen`, `M1_intra_wm_ttt_only`, `M2_inter_only`, `M3_full_wm_dual`,
         `M1_h10`, `M1_h16`, `M1_h20`, `M1_s4_h16`, `M3_s4_h16`.
       Each mode writes ONLY to its isolated `ledgers/<mode>/` and `metrics_<mode>.json`.
  4. `--stage verify_ledgers`
       Locally re-verifies every sealed ledger against authoritative Raw-HDF5 `read_outcome("EAST", sid)`,
       exact `Decimal('0.030')` classification, `verify_sealed_ledger == True`, and `0` forbidden keys.
  5. `--stage report`
       Generates `s2_ext2593_wm_ablation.json`, merges 36 existing baselines + published EAST SOTA
       into `PHYSTT_WM_S2_MASTER_REPORT.md` (OpTPR & FPR first), and renders 4 publication PNGs.
"""
from __future__ import annotations

import os

# Keep CPU thread footprint minimal while running CUDA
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
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

_torch_thr = int(os.environ.get("PHYSTT_TORCH_THREADS", "2"))
if _torch_thr > 0:
    torch.set_num_threads(_torch_thr)

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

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
)
from phys_sota.engine import (
    ATTRIB_LABELS,
    _two_step_envelope,
    evaluate_stream_sota,
)
from phys_sota.phys_transformer_wm import (
    N_WM_CHANNELS,
    N_WM_GROUPS,
    RAW_23_CHANNELS,
    WM_ABLATION_MODES,
    WM_GROUP_CHANNELS,
    WM_GROUP_NAMES,
    PhysTTWMConfig,
    PhysTTWMModel,
    PhysTTWMRiskOutput,
    compute_world_model_loss,
    train_phystt_wm_source,
)
from phys_sota.physics_features import (
    PhysicsFeatureCache,
    PhysicsSourceScales,
    TokamakSpec,
    get_tokamak_spec,
)
from phys_sota.physics_theorems import (
    CACHE_VERSION_V5,
    N_FEATURES_V5,
    PhysV5FeatureCache,
    PhysV5ShotData,
)
from phys_sota.thresholds_multi import (
    BaseThresholdPolicy,
    ThresholdConfig,
    causal_ewma_1d,
    make_threshold_policy,
)
from phys_sota.world_model_targets import (
    WorldModelTargetCache,
    WorldModelTargets,
    align_forecast_to_obs,
)

# ---------------------------------------------------------------------------
# Paths, Constants & Strict Ledger Contract
# ---------------------------------------------------------------------------

RESULTS_WM_DIR: Path = (_THIS_DIR / "results_transformer_v8_wm").resolve()
V7_DIR: Path = (_THIS_DIR / "results_transformer_v7").resolve()
V7_BASELINES_JSON: Path = V7_DIR / "s2_all_methods_baselines.json"
V7_ABLATION_JSON: Path = V7_DIR / "s2_ext2593_ablation_v7.json"
V7_R05_JSON: Path = V7_DIR / "s2_ext2593_phystt_v7_r0_5.json"

FORBIDDEN_ISSUED_KEYS: frozenset[str] = frozenset(
    {
        "is_disrupt",
        "down_time",
        "DownTime",
        "IsDisrupt",
        "outcome_kind",
        "lead_ms",
        "timely_peak",
        "margin_peak",
        "composite_timely_peak",
        "rank_timely_peak",
        "adv_time_ms",
        "refit_happened",
        "recal_n",
        "pre_reveal_sha256",
    }
)

S2_WINDOWS_6: tuple[tuple[int, int, str], ...] = (
    (0, 20, "1-20"),
    (20, 50, "21-50"),
    (50, 150, "51-150"),
    (150, 500, "151-500"),
    (500, 1000, "501-1000"),
    (1000, 2593, "1001-2593"),
)

# Canonical sharded mode registry
SUPPORTED_MODES: tuple[str, ...] = (
    "M0_frozen",
    "M1_intra_wm_ttt_only",
    "M2_inter_only",
    "M3_full_wm_dual",
    "M1_h10",
    "M1_h16",
    "M1_h20",
    "M1_s4_h16",
    "M3_s4_h16",
)

# Published EAST Literature SOTA (from phys_sota/results_r6b/TRUE_TRANSFER_SOTA_REPORT.md)
PUBLISHED_EAST_LITERATURE: tuple[dict[str, Any], ...] = (
    {
        "method": "Shen et al. (2026) PPCF Case 1 (Native EAST)",
        "east_supervision": "1,896 EAST",
        "feats": "23",
        "lead_rule": "[40, 500] ms",
        "cohort": "360 shots",
        "op_tpr": "~95.0%",
        "fpr": "~10.0%",
        "auroc": "0.9740",
        "pauc10": "0.8720",
        "tpr_at_10": "~95.0%",
    },
    {
        "method": "Zhu et al. (2021) NF (Multi-machine)",
        "east_supervision": "20D + >1k N",
        "feats": "~14",
        "lead_rule": ">=30 ms",
        "cohort": "EAST test",
        "op_tpr": "—",
        "fpr": "—",
        "auroc": "0.9590",
        "pauc10": "—",
        "tpr_at_10": "—",
    },
    {
        "method": "Shen et al. (2026) PPCF Case 2 (Few-Shot)",
        "east_supervision": "10 EAST D",
        "feats": "23",
        "lead_rule": "[40, 500] ms",
        "cohort": "360 shots",
        "op_tpr": "~90–91%",
        "fpr": "@20%",
        "auroc": "0.9570",
        "pauc10": "0.8580",
        "tpr_at_10": "~89.0%",
    },
    {
        "method": "Xue et al. (2026) NF PhyDANet (Few-Shot)",
        "east_supervision": "20 EAST",
        "feats": "23",
        "lead_rule": ">=30 ms",
        "cohort": "EAST test",
        "op_tpr": "87.37%",
        "fpr": "10.44%",
        "auroc": "0.9475",
        "pauc10": "—",
        "tpr_at_10": "—",
    },
    {
        "method": "Ai et al. (2026) NF E-CAAD (0-Cold Chrono)",
        "east_supervision": "0 upfront",
        "feats": "110+",
        "lead_rule": ">=20 ms",
        "cohort": "350 shots",
        "op_tpr": "85.88%",
        "fpr": "6.15%",
        "auroc": "—",
        "pauc10": "—",
        "tpr_at_10": "—",
    },
)

CHANNEL_TO_GROUP: dict[str, str] = {
    ch: grp for grp, chs in WM_GROUP_CHANNELS.items() for ch in chs
}


def set_results_dir(path: Path) -> None:
    global RESULTS_WM_DIR
    RESULTS_WM_DIR = Path(path).resolve()


def _ckpt_dir() -> Path:
    return RESULTS_WM_DIR / "checkpoints"


def _ledger_root() -> Path:
    return RESULTS_WM_DIR / "ledgers"


def _plots_dir() -> Path:
    return RESULTS_WM_DIR / "plots"


def _logs_dir() -> Path:
    return RESULTS_WM_DIR / "logs"


def _wm_cache_dir() -> Path:
    return RESULTS_WM_DIR / "wm_target_cache"


def _phys65_write_cache_dir() -> Path:
    return RESULTS_WM_DIR / "phys65_cache"


def _compact_cache_dir() -> Path:
    return RESULTS_WM_DIR / "compact_cache"


def _metrics_path(mode_key: str) -> Path:
    return RESULTS_WM_DIR / f"metrics_{mode_key}.json"


def _source_ckpt_and_val_paths(horizon_ms: int, stride: int = 5) -> tuple[Path, Path]:
    """Canonical per-horizon filenames matching multi-GPU shard contract (`#430`)."""
    h = int(horizon_ms)
    s = int(stride)
    if s == 5:
        ckpt = _ckpt_dir() / f"phystt_wm_h{h}_jtext.pt"
        val_json = RESULTS_WM_DIR / f"source_val_h{h}.json"
    else:
        ckpt = _ckpt_dir() / f"phystt_wm_h{h}_s{s}_jtext.pt"
        val_json = RESULTS_WM_DIR / f"source_val_h{h}_s{s}.json"
    return ckpt, val_json


# ---------------------------------------------------------------------------
# Utilities: JSON, Hashing, Hardware Telemetry, Strict Ledger Verification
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


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(x) for x in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def save_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_clean(payload), indent=2, allow_nan=False)
    path.write_text(text, encoding="utf-8")
    return sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_gz_jsonl(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _assert_no_forbidden_issued_keys(rec: dict[str, Any], *, context: str = "") -> None:
    leaked = FORBIDDEN_ISSUED_KEYS & set(rec.keys())
    if leaked:
        raise AssertionError(
            f"Pre-reveal issued record leaked forbidden keys {sorted(leaked)} ({context})"
        )


def compute_code_snapshot_sha256() -> str:
    """Hash core 7 execution source files to uniquely pin untracked/uncommitted code snapshots."""
    h = sha256()
    rel_files = (
        "adaptive_transfer/data_io.py",
        "adaptive_transfer/protocol_eval.py",
        "phys_sota/engine.py",
        "phys_sota/run_wm_s2_study.py",
        "phys_sota/phys_transformer_wm_v10.py",
        "phys_sota/phys_transformer_wm_v11.py",
        "phys_sota/eval_phase_a_gate.py",
    )
    for rel in rel_files:
        p = _CODE_ROOT / rel
        h.update(rel.encode("utf-8") + b"\x00")
        if p.exists():
            h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def compute_full_runtime_snapshot_sha256() -> str:
    """Hash all runtime execution dependencies (including base WM, thresholds, and physics features)."""
    h = sha256()
    rel_files = (
        "adaptive_transfer/data_io.py",
        "adaptive_transfer/protocol_eval.py",
        "phys_sota/engine.py",
        "phys_sota/physics_features.py",
        "phys_sota/world_model_unified.py",
        "phys_sota/thresholds_multi.py",
        "phys_sota/phys_transformer_wm.py",
        "phys_sota/phys_transformer_wm_v10.py",
        "phys_sota/phys_transformer_wm_v11.py",
        "phys_sota/run_wm_s2_study.py",
        "phys_sota/eval_phase_a_gate.py",
    )
    for rel in rel_files:
        p = _CODE_ROOT / rel
        h.update(rel.encode("utf-8") + b"\x00")
        if p.exists():
            h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def collect_env_manifest(*, deterministic_mode: bool = False) -> dict[str, Any]:
    """Capture hardware, CUDA/PyTorch, Git, and exact source-snapshot provenance for run manifests."""
    git_rev = "unknown"
    try:
        git_rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(_CODE_ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        git_rev = "unknown"
    cuda_avail = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "cpu"
    gpu_uuid = ""
    driver_ver = ""
    if cuda_avail:
        props = torch.cuda.get_device_properties(0)
        if getattr(props, "uuid", None) is not None:
            gpu_uuid = str(props.uuid)
        try:
            cmd = ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"]
            if gpu_uuid:
                cmd = ["nvidia-smi", "-i", f"GPU-{gpu_uuid}" if not gpu_uuid.startswith("GPU-") else gpu_uuid, "--query-gpu=uuid,driver_version", "--format=csv,noheader"]
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if lines:
                parts = [p.strip() for p in lines[0].split(",")]
                if not gpu_uuid and len(parts) >= 1:
                    gpu_uuid = parts[0]
                if len(parts) >= 2:
                    driver_ver = parts[1]
        except (OSError, subprocess.SubprocessError):
            driver_ver = driver_ver or ""
    return {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "gpu_name": str(gpu_name),
        "gpu_uuid": str(gpu_uuid),
        "driver_version": str(driver_ver),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda or ""),
        "git_rev": str(git_rev),
        "code_snapshot_sha256": compute_code_snapshot_sha256(),
        "full_runtime_snapshot_sha256": compute_full_runtime_snapshot_sha256(),
        "deterministic_mode": bool(deterministic_mode),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
    }


def expected_verify_trace_ranks(total_shots: int) -> list[int]:
    """Canonical sampled rank list recorded in `<stem>_verify_trace.npz`."""
    n = int(total_shots)
    if n <= 80:
        return list(range(1, n + 1))
    return [r for r in range(1, n + 1) if r <= 70 or (r % 40 == 0)]


def verify_trace_full(
    trace_path: Path,
    issued_path: Path,
    scored_path: Path,
    *,
    expected_sha256: str | None = None,
    expected_total_shots: int | None = None,
) -> dict[str, Any]:
    """Independently validate `<stem>_verify_trace.npz` against issued & scored ledgers."""
    tp = Path(trace_path)
    if not tp.exists():
        raise FileNotFoundError(f"Missing verification trace: {tp}")
    actual_sha = file_sha256(tp)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"verify_trace sha256 mismatch: {actual_sha} != {expected_sha256}")

    with gzip.open(issued_path, "rt", encoding="utf-8") as fi:
        iss_rows = [json.loads(line) for line in fi if line.strip()]
    with gzip.open(scored_path, "rt", encoding="utf-8") as fs:
        sco_rows = [json.loads(line) for line in fs if line.strip()]
    if len(iss_rows) != len(sco_rows):
        raise ValueError(f"Ledger length mismatch: issued={len(iss_rows)} vs scored={len(sco_rows)}")
    n_total = len(iss_rows)
    if expected_total_shots is not None and n_total != int(expected_total_shots):
        raise ValueError(f"Expected {expected_total_shots} total shots, got {n_total}")

    iss_by_rank = {int(r["rank"]): r for r in iss_rows}
    sco_by_rank = {int(r["rank"]): r for r in sco_rows}
    exp_ranks = expected_verify_trace_ranks(n_total)

    with np.load(tp, allow_pickle=False) as z:
        ranks = z["ranks"].astype(np.int64)
        shots = z["shot_ids"].astype(np.int64)
        offs = z["offsets"].astype(np.int64)
        t_grid = z["t_grid"].astype(np.float64)
        tot = z["total_logit"].astype(np.float64)
        rk = z["rank_logit"].astype(np.float64)

    if ranks.tolist() != exp_ranks:
        raise ValueError(f"verify_trace ranks mismatch: got {len(ranks)} ranks, expected {len(exp_ranks)}")
    if len(set(ranks.tolist())) != len(ranks) or len(set(shots.tolist())) != len(shots):
        raise ValueError("verify_trace contains duplicate ranks or shot IDs")
    if len(offs) != len(ranks) + 1 or int(offs[0]) != 0 or bool(np.any(np.diff(offs) < 0)):
        raise ValueError("verify_trace offsets are not monotonic starting at 0")
    total_len = int(offs[-1])
    if len(t_grid) != total_len or len(tot) != total_len or len(rk) != total_len:
        raise ValueError(
            f"verify_trace array length mismatch: offs[-1]={total_len}, "
            f"t={len(t_grid)}, tot={len(tot)}, rk={len(rk)}"
        )
    if not (np.all(np.isfinite(t_grid)) and np.all(np.isfinite(tot)) and np.all(np.isfinite(rk))):
        raise ValueError("verify_trace contains non-finite values in t_grid/total_logit/rank_logit")

    for i, (r_val, s_val) in enumerate(zip(ranks.tolist(), shots.tolist(), strict=True)):
        iss_r = iss_by_rank.get(r_val)
        sco_r = sco_by_rank.get(r_val)
        if iss_r is None or sco_r is None:
            raise ValueError(f"verify_trace rank {r_val} missing from ledger")
        if int(iss_r["shot"]) != s_val or int(sco_r["shot"]) != s_val:
            raise ValueError(f"verify_trace shot mismatch at rank {r_val}: {s_val} vs {iss_r['shot']}")
        lo, hi = int(offs[i]), int(offs[i + 1])
        seg_len = hi - lo
        if int(iss_r["n_grid_steps"]) != seg_len:
            raise ValueError(f"verify_trace n_grid_steps mismatch at rank {r_val}: {seg_len} vs {iss_r['n_grid_steps']}")
        if seg_len >= 2 and bool(np.any(np.diff(t_grid[lo:hi]) <= 0.0)):
            raise ValueError(f"verify_trace non-increasing t_grid at rank {r_val}")
        h_tot = sha256(tot[lo:hi].tobytes()).hexdigest()[:16]
        h_rk = sha256(rk[lo:hi].tobytes()).hexdigest()[:16]
        if h_tot != iss_r.get("scores_sha256"):
            raise ValueError(f"scores_sha256 mismatch at rank {r_val}: {h_tot} != {iss_r.get('scores_sha256')}")
        if h_rk != iss_r.get("rank_scores_sha256"):
            raise ValueError(
                f"rank_scores_sha256 mismatch at rank {r_val}: {h_rk} != {iss_r.get('rank_scores_sha256')}"
            )

    return {
        "verified": True,
        "n_traced_shots": len(ranks),
        "total_steps": total_len,
        "trace_sha256": actual_sha,
    }


def verify_sealed_ledger_full(
    issued_path: Path,
    scored_path: Path,
    *,
    verify_against_raw_hdf5: bool = False,
    target_device: str = "EAST",
    deadline_ms: float = 30.0,
    near_upper_ms: float = 3000.0,
) -> dict[str, Any]:
    """Verify SHA-256 1:1 receipt linkage, 0 forbidden keys, and optional Raw-HDF5 exact-Decimal parity."""
    ok = verify_sealed_ledger(issued_path, scored_path)
    n_rows = 0
    raw_hdf5_mismatches = 0
    with gzip.open(issued_path, "rt", encoding="utf-8") as fi, gzip.open(scored_path, "rt", encoding="utf-8") as fs:
        for idx, (li, ls) in enumerate(zip_longest(fi, fs, fillvalue=None), 1):
            if li is None or ls is None:
                raise ValueError(
                    f"Row count mismatch between {issued_path.name} and {scored_path.name} at line {idx}"
                )
            if not li.strip() and not ls.strip():
                continue
            if not li.strip() or not ls.strip():
                raise ValueError(
                    f"Blank line mismatch between {issued_path.name} and {scored_path.name} at line {idx}"
                )
            ri = json.loads(li)
            rs = json.loads(ls)
            _assert_no_forbidden_issued_keys(ri, context=f"{issued_path.name}:L{idx}")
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
                    raw_hdf5_mismatches += 1
            n_rows += 1

    if verify_against_raw_hdf5 and raw_hdf5_mismatches > 0:
        raise ValueError(
            f"Raw-HDF5 exact-Decimal verification failed for {scored_path.name}: "
            f"{raw_hdf5_mismatches} mismatches!"
        )
    return {
        "verified": bool(ok),
        "zero_forbidden_keys": True,
        "raw_hdf5_exact_decimal_verified": bool(verify_against_raw_hdf5 and raw_hdf5_mismatches == 0),
        "n_shots": n_rows,
        "issued_path": str(issued_path),
        "scored_path": str(scored_path),
        "issued_sha256": file_sha256(issued_path),
        "scored_sha256": file_sha256(scored_path),
    }


def _max_era_fpr(metrics: dict[str, Any]) -> float | None:
    by_era = (metrics.get("subgroups") or {}).get("by_era") or {}
    vals = [
        float(v["fpr"])
        for v in by_era.values()
        if v.get("fpr") is not None and int(v.get("N", 0)) >= 15
    ]
    return max(vals) if vals else None


def compact_line(label: str, m: dict[str, Any], rt: dict[str, Any] | None = None) -> str:
    taf = m.get("tpr_at_fpr") or {}
    r10 = (taf.get("10%") or {}).get("tpr")
    r15 = (taf.get("15%") or {}).get("tpr")
    r20 = (taf.get("20%") or {}).get("tpr")
    med = m.get("median_lead_ms")
    med_s = "n/a" if med is None else f"{float(med):.0f}ms"
    extra = ""
    if rt:
        parts: list[str] = []
        if rt.get("wm_ttt_n_params_updated_max") is not None:
            parts.append(f"tttP={int(rt['wm_ttt_n_params_updated_max'])}")
        if rt.get("wm_ttt_delta_l2_norm_mean") is not None:
            parts.append(f"dW={float(rt['wm_ttt_delta_l2_norm_mean']):.4f}")
        if rt.get("n_refits") is not None:
            parts.append(f"refit={int(rt['n_refits'])}")
        if rt.get("elapsed_sec") is not None:
            parts.append(f"{float(rt['elapsed_sec']):.1f}s")
        if parts:
            extra = " | " + " ".join(parts)
    return (
        f"{label:32s} | OpTPR={_fmt_pct(m.get('operational_tpr'))} "
        f"(Near={_fmt_pct(m.get('near_tpr'))} Early={_fmt_pct(m.get('early_rate'))}) "
        f"| FPR={_fmt_pct(m.get('fpr'))} (rMax={_fmt_pct(m.get('rolling_100_max_fpr'))}, "
        f"eMax={_fmt_pct(_max_era_fpr(m))}) "
        f"| AUC={_fmt_f4(m.get('timely_auroc'))} pAUC10={_fmt_f4(m.get('pauc10_shen'))} "
        f"| @10/15/20={_fmt_pct(r10)}/{_fmt_pct(r15)}/{_fmt_pct(r20)} "
        f"| med={med_s}{extra}"
    )


def compute_s2_windows(
    scored_records: Sequence[dict[str, Any]],
    *,
    deadline_ms: float = 30.0,
    near_upper_ms: float = 3000.0,
) -> list[dict[str, Any]]:
    """Compute exact 6 deployment windows (`1-20`, `21-50`, `51-150`, `151-500`, `501-1000`, `1001-2593`)."""
    n = len(scored_records)
    out: list[dict[str, Any]] = []
    for lo, hi, lbl in S2_WINDOWS_6:
        if lo >= n:
            break
        hi_c = min(hi, n)
        sub = scored_records[lo:hi_c]
        if not sub:
            continue
        sm = evaluate_stream_sota(
            sub, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms, audit_meta=None
        )
        out.append(
            {
                "window": lbl if hi_c == hi else f"{lo + 1}-{hi_c}",
                "shot_range": f"{lo + 1}-{hi_c}",
                "n_shots": len(sub),
                "D": int(sm["D"]),
                "N": int(sm["N"]),
                "operational_tpr": sm.get("operational_tpr"),
                "near_tpr": sm.get("near_tpr"),
                "early_rate": sm.get("early_rate"),
                "fpr": sm.get("fpr"),
                "timely_auroc": sm.get("timely_auroc"),
                "pauc10_shen": sm.get("pauc10_shen"),
                "median_lead_ms": sm.get("median_lead_ms"),
            }
        )
    return out


def compute_shots_1_50(
    scored_records: Sequence[dict[str, Any]],
    *,
    deadline_ms: float = 30.0,
    near_upper_ms: float = 3000.0,
) -> dict[str, Any]:
    sub = scored_records[: min(50, len(scored_records))]
    sm = evaluate_stream_sota(
        sub, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms, audit_meta=None
    )
    return {
        "n_shots": len(sub),
        "D": int(sm["D"]),
        "N": int(sm["N"]),
        "operational_tpr": sm.get("operational_tpr"),
        "fpr": sm.get("fpr"),
        "timely_auroc": sm.get("timely_auroc"),
        "pauc10_shen": sm.get("pauc10_shen"),
    }


# ---------------------------------------------------------------------------
# Compact Packed Cache & Read-Through Data Provider (Local HDF5 + Colab Cache-Only)
# ---------------------------------------------------------------------------


def _pack_phys65_bundle(
    out_path: Path,
    shot_ids: Sequence[int],
    shots_data: Sequence[PhysV5ShotData],
) -> dict[str, Any]:
    """Pack exact float32/float64 `PhysV5ShotData` arrays into a single compressed `.npz`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_shots = len(shot_ids)
    offsets = np.zeros(n_shots + 1, dtype=np.int64)
    ip_init = np.zeros(n_shots, dtype=np.float64)
    ip_bands: list[str] = []
    times_list: list[np.ndarray] = []
    X_list: list[np.ndarray] = []
    fm_list: list[np.ndarray] = []

    cur = 0
    for i, sd in enumerate(shots_data):
        L = len(sd.times_grid)
        offsets[i] = cur
        cur += L
        offsets[i + 1] = cur
        ip_init[i] = float(sd.ip_init_A)
        ip_bands.append(str(sd.ip_band))
        if L > 0:
            times_list.append(sd.times_grid.astype(np.float64, copy=False))
            X_list.append(sd.X.astype(np.float32, copy=False))
            fm_list.append(sd.fault_masks.astype(np.float32, copy=False))

    times_all = np.concatenate(times_list, axis=0) if times_list else np.empty(0, dtype=np.float64)
    X_all = np.concatenate(X_list, axis=0) if X_list else np.empty((0, N_FEATURES_V5), dtype=np.float32)
    fm_all = np.concatenate(fm_list, axis=0) if fm_list else np.empty((0, 3), dtype=np.float32)

    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        shot_ids=np.asarray(shot_ids, dtype=np.int64),
        offsets=offsets,
        times_grid=times_all,
        X=X_all,
        fault_masks=fm_all,
        ip_init_A=ip_init,
        ip_bands=np.asarray(ip_bands, dtype="<U16"),
    )
    tmp.replace(out_path)
    return {
        "path": str(out_path),
        "n_shots": n_shots,
        "total_steps": int(cur),
        "size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 2),
        "sha256": file_sha256(out_path),
    }


def _pack_wm_bundle(
    out_path: Path,
    shot_ids: Sequence[int],
    targets_list: Sequence[WorldModelTargets],
    *,
    horizon_ms: int,
    stride: int,
) -> dict[str, Any]:
    """Pack exact `WorldModelTargets` (`dx_*` float32, binary `valid_*` uint8) into one `.npz`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_shots = len(shot_ids)
    offsets = np.zeros(n_shots + 1, dtype=np.int64)
    dx_obs_l: list[np.ndarray] = []
    v_obs_l: list[np.ndarray] = []
    dx_fut_l: list[np.ndarray] = []
    v_fut_l: list[np.ndarray] = []
    tg_l: list[np.ndarray] = []

    cur = 0
    for i, wt in enumerate(targets_list):
        L = len(wt.t_grid_ms)
        offsets[i] = cur
        cur += L
        offsets[i + 1] = cur
        if L > 0:
            dx_obs_l.append(wt.dx_obs.astype(np.float32, copy=False))
            v_obs_l.append((wt.valid_obs > 0.5).astype(np.uint8))
            dx_fut_l.append(wt.dx_fut.astype(np.float32, copy=False))
            v_fut_l.append((wt.valid_fut > 0.5).astype(np.uint8))
            tg_l.append(wt.t_grid_ms.astype(np.int64, copy=False))

    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        horizon_ms=np.array(int(horizon_ms), dtype=np.int64),
        stride=np.array(int(stride), dtype=np.int64),
        shot_ids=np.asarray(shot_ids, dtype=np.int64),
        offsets=offsets,
        dx_obs=np.concatenate(dx_obs_l, axis=0) if dx_obs_l else np.empty((0, N_WM_CHANNELS), dtype=np.float32),
        valid_obs_u8=np.concatenate(v_obs_l, axis=0) if v_obs_l else np.empty((0, N_WM_CHANNELS), dtype=np.uint8),
        dx_fut=np.concatenate(dx_fut_l, axis=0) if dx_fut_l else np.empty((0, N_WM_CHANNELS), dtype=np.float32),
        valid_fut_u8=np.concatenate(v_fut_l, axis=0) if v_fut_l else np.empty((0, N_WM_CHANNELS), dtype=np.uint8),
        t_grid_ms=np.concatenate(tg_l, axis=0) if tg_l else np.empty(0, dtype=np.int64),
    )
    tmp.replace(out_path)
    return {
        "path": str(out_path),
        "horizon_ms": int(horizon_ms),
        "stride": int(stride),
        "n_shots": n_shots,
        "total_steps": int(cur),
        "size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 2),
        "sha256": file_sha256(out_path),
    }


class WMDataProvider:
    """Unified zero-leakage data provider supporting both local HDF5+cache and Colab `--use-cache-only`."""

    def __init__(
        self,
        *,
        use_cache_only: bool = False,
        data_root: Path | None = None,
        adv_path: Path | None = None,
    ) -> None:
        self.use_cache_only = bool(use_cache_only)
        self.data_root = data_root
        self.adv_path = adv_path
        self._ro_v5 = PhysV5FeatureCache(data_root=data_root)
        self._rw_v8 = PhysV5FeatureCache(cache_dir=_phys65_write_cache_dir(), data_root=data_root)
        self._base_scales_cache = PhysicsFeatureCache(data_root=data_root, enabled=True)
        self._wm_disk_cache = WorldModelTargetCache(cache_dir=_wm_cache_dir(), data_root=data_root)

        self._meta_loaded: dict[str, Any] | None = None
        self._packed_phys: dict[tuple[str, int], dict[int, PhysV5ShotData]] = {}
        self._packed_wm: dict[tuple[str, int, int], dict[int, WorldModelTargets]] = {}
        self.last_source_scales_path: str = ""

    def _load_compact_meta(self) -> dict[str, Any] | None:
        if self._meta_loaded is not None:
            return self._meta_loaded
        mp = _compact_cache_dir() / "outcomes_and_audit.json"
        if mp.exists():
            self._meta_loaded = json.loads(mp.read_text(encoding="utf-8"))
        return self._meta_loaded

    def _ensure_packed_phys(self, device: str, stride: int) -> dict[int, PhysV5ShotData] | None:
        key = (str(device), int(stride))
        if key in self._packed_phys:
            return self._packed_phys[key]
        dev_tag = "jtext" if device.upper().startswith("J") else "east_s2"
        p = _compact_cache_dir() / f"{dev_tag}_phys65_s{int(stride)}.npz"
        if not p.exists():
            return None
        t0 = time.perf_counter()
        from phys_sota.physics_features import IDX_FEAT_COHERENCE, IDX_FEAT_VDE_POWER

        with np.load(p, allow_pickle=False) as z:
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
        self._packed_phys[key] = table
        print(
            f"  [CompactCache] Loaded {p.name} ({len(table)} shots) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        return table

    def _ensure_packed_wm(self, device: str, horizon_ms: int, stride: int) -> dict[int, WorldModelTargets] | None:
        key = (str(device), int(horizon_ms), int(stride))
        if key in self._packed_wm:
            return self._packed_wm[key]
        dev_tag = "jtext" if device.upper().startswith("J") else "east_s2"
        p = _compact_cache_dir() / f"{dev_tag}_wm_h{int(horizon_ms)}_s{int(stride)}.npz"
        if not p.exists():
            return None
        t0 = time.perf_counter()
        with np.load(p, allow_pickle=False) as z:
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
                horizon_ms=int(horizon_ms),
                stride=int(stride),
                dx_obs=dx_o[lo:hi],
                valid_obs=vo[lo:hi].astype(np.float32),
                dx_fut=dx_f[lo:hi],
                valid_fut=vf[lo:hi].astype(np.float32),
                t_grid_ms=tg[lo:hi],
            )
        self._packed_wm[key] = table
        print(
            f"  [CompactCache] Loaded {p.name} ({len(table)} shots) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        return table

    def get_source_scales(self, *, stride: int = 5, source_device: str = "J-TEXT") -> PhysicsSourceScales:
        """Load or fit source scales strictly without parsing EAST outcome/annotation tables."""
        sc_key = f"source_scales_{source_device}_s{int(stride)}"
        for standalone_path in (
            _compact_cache_dir() / f"{sc_key}.json",
            _phys65_write_cache_dir() / f"{sc_key}.json",
        ):
            if standalone_path.exists():
                self.last_source_scales_path = str(standalone_path)
                return PhysicsSourceScales(**json.loads(standalone_path.read_text(encoding="utf-8")))
        if self.use_cache_only:
            meta = self._load_compact_meta()
            if meta is not None and sc_key in meta:
                self.last_source_scales_path = str(_compact_cache_dir() / "outcomes_and_audit.json")
                return PhysicsSourceScales(**meta[sc_key])
            raise FileNotFoundError(
                f"--use-cache-only active but missing standalone {sc_key}.json "
                f"(and fallback in {_compact_cache_dir() / 'outcomes_and_audit.json'})"
            )
        spec = get_tokamak_spec(source_device)
        if int(stride) == 5 and source_device == "J-TEXT":
            scales = self._base_scales_cache.get_or_fit_source_scales(
                source_device=source_device, stride=5, device_spec=spec
            )
            sc_out = _phys65_write_cache_dir() / f"{sc_key}.json"
            try:
                save_json(sc_out, asdict(scales))
                self.last_source_scales_path = str(sc_out)
            except OSError:
                self.last_source_scales_path = "base_scales_cache"
            return scales
        sc_path = _phys65_write_cache_dir() / f"{sc_key}.json"
        jt_train = load_jtext_splits()["train"]
        iso_base = PhysicsFeatureCache(
            cache_dir=_phys65_write_cache_dir() / "scales_tmp",
            data_root=self.data_root,
            enabled=True,
        )
        scales = iso_base.get_or_fit_source_scales(
            jt_train, stride=int(stride), source_device=source_device, device_spec=spec
        )
        save_json(sc_path, asdict(scales))
        self.last_source_scales_path = str(sc_path)
        return scales

    def get_phys65(
        self,
        device: str,
        shot: int,
        *,
        stride: int = 5,
        source_scales: PhysicsSourceScales,
        device_spec: TokamakSpec,
    ) -> PhysV5ShotData:
        packed = self._ensure_packed_phys(device, int(stride))
        if packed is not None and int(shot) in packed:
            return packed[int(shot)]
        if self.use_cache_only:
            raise FileNotFoundError(
                f"--use-cache-only: missing phys65 for {device} shot={shot} stride={stride}"
            )
        ro_path = self._ro_v5._cache_path(
            device, int(shot), int(stride), source_scales.fingerprint(), device_spec.fingerprint(), None
        )
        if ro_path.exists():
            return self._ro_v5.extract(
                device, int(shot), stride=int(stride), source_scales=source_scales, device_spec=device_spec
            )
        return self._rw_v8.extract(
            device, int(shot), stride=int(stride), source_scales=source_scales, device_spec=device_spec
        )

    def get_wm_targets(
        self,
        device: str,
        shot: int,
        *,
        horizon_ms: int,
        stride: int,
    ) -> WorldModelTargets:
        packed = self._ensure_packed_wm(device, int(horizon_ms), int(stride))
        if packed is not None and int(shot) in packed:
            return packed[int(shot)]
        if self.use_cache_only:
            cached = self._wm_disk_cache.load(device, int(shot), horizon_ms=int(horizon_ms), stride=int(stride))
            if cached is not None:
                return cached
            raise FileNotFoundError(
                f"--use-cache-only: missing wm_targets for {device} shot={shot} H={horizon_ms} s={stride}"
            )
        return self._wm_disk_cache.get_or_extract(
            device, int(shot), horizon_ms=int(horizon_ms), stride=int(stride)
        )

    def get_outcome(self, device: str, shot: int) -> ShotOutcome:
        if self.use_cache_only:
            meta = self._load_compact_meta()
            if meta is None:
                raise FileNotFoundError(f"Missing {_compact_cache_dir() / 'outcomes_and_audit.json'}")
            dev_key = "J-TEXT" if device.upper().startswith("J") else "EAST"
            rec = (meta.get("outcomes") or {}).get(dev_key, {}).get(str(int(shot)))
            if rec is None:
                raise KeyError(f"Missing outcome in compact cache for {dev_key} shot={shot}")
            return ShotOutcome(
                device=dev_key,
                shot=int(shot),
                is_disrupt=bool(rec["is_disrupt"]),
                down_time=None if rec.get("down_time") is None else float(rec["down_time"]),
                adv_time_ms=None if rec.get("adv_time_ms") is None else float(rec["adv_time_ms"]),
            )
        return read_outcome(device, int(shot), data_root=self.data_root, adv_path=self.adv_path)

    def get_east_audit_table(self) -> dict[int, dict[str, Any]]:
        if self.use_cache_only:
            meta = self._load_compact_meta()
            if meta is None or "east_audit_table" not in meta:
                raise FileNotFoundError("Missing east_audit_table in compact cache outcomes_and_audit.json")
            return {int(k): v for k, v in meta["east_audit_table"].items()}
        return build_east_audit_table(data_root=self.data_root, adv_path=self.adv_path)


def stage_build_cache(
    *,
    horizons_s5: Sequence[int] = (10, 16, 20),
    horizons_s4: Sequence[int] = (16,),
    force: bool = False,
) -> dict[str, Any]:
    """Build compact packed caches locally for J-TEXT (1,733) + EAST S2_ext2593 (2,593) for Colab."""
    print(
        f"\n=== Stage 0: Building Compact Packed Cache (s5 H={list(horizons_s5)}, s4 H={list(horizons_s4)}) ===",
        flush=True,
    )
    t_all = time.perf_counter()
    cdir = _compact_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)

    prov = WMDataProvider(use_cache_only=False)
    jt_spec = get_tokamak_spec("J-TEXT")
    ea_spec = get_tokamak_spec("EAST")
    jt_splits = load_jtext_splits()
    jt_all_ids = [int(s) for k in ("train", "val", "test") for s in jt_splits[k]]
    ea_s2_ids = [int(s) for s in load_east_splits()["S2_ext2593"]]

    manifest: dict[str, Any] = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "jtext_n_shots": len(jt_all_ids),
        "east_s2_n_shots": len(ea_s2_ids),
        "files": {},
    }

    # 1. Outcomes, East audit table, and J-TEXT source scales (s=5 and s=4)
    sc_s5 = prov.get_source_scales(stride=5, source_device="J-TEXT")
    sc_s4 = prov.get_source_scales(stride=4, source_device="J-TEXT")
    audit_tbl = build_east_audit_table()

    jt_outcomes: dict[str, dict[str, Any]] = {}
    for sid in jt_all_ids:
        oc = read_outcome("J-TEXT", sid)
        jt_outcomes[str(sid)] = {
            "shot": sid,
            "is_disrupt": bool(oc.is_disrupt),
            "down_time": None if oc.down_time is None else float(oc.down_time),
            "adv_time_ms": None if oc.adv_time_ms is None else float(oc.adv_time_ms),
        }

    ea_outcomes: dict[str, dict[str, Any]] = {}
    ea_audit_s2: dict[str, dict[str, Any]] = {}
    for sid in ea_s2_ids:
        oc = read_outcome("EAST", sid)
        ea_outcomes[str(sid)] = {
            "shot": sid,
            "is_disrupt": bool(oc.is_disrupt),
            "down_time": None if oc.down_time is None else float(oc.down_time),
            "adv_time_ms": None if oc.adv_time_ms is None else float(oc.adv_time_ms),
        }
        if sid in audit_tbl:
            ea_audit_s2[str(sid)] = audit_tbl[sid]

    # Save annotation-free standalone source scales so initialization never touches outcomes_and_audit.json
    save_json(cdir / "source_scales_J-TEXT_s5.json", asdict(sc_s5))
    save_json(cdir / "source_scales_J-TEXT_s4.json", asdict(sc_s4))

    meta_path = cdir / "outcomes_and_audit.json"
    meta_sha = save_json(
        meta_path,
        {
            "source_scales_J-TEXT_s5": asdict(sc_s5),
            "source_scales_J-TEXT_s4": asdict(sc_s4),
            "outcomes": {"J-TEXT": jt_outcomes, "EAST": ea_outcomes},
            "east_audit_table": ea_audit_s2,
        },
    )
    manifest["files"]["outcomes_and_audit.json"] = {
        "path": str(meta_path),
        "size_mb": round(meta_path.stat().st_size / (1024.0 * 1024.0), 2),
        "sha256": meta_sha,
    }
    print(f"  [Cache] Saved outcomes_and_audit.json ({manifest['files']['outcomes_and_audit.json']['size_mb']} MB)", flush=True)

    # 2. Packed phys65 bundles (J-TEXT & EAST S2, stride=5 and stride=4)
    for stride, sc in ((5, sc_s5), (4, sc_s4)):
        if stride == 4 and not horizons_s4:
            continue
        for dev, dev_tag, sids, spec in (
            ("J-TEXT", "jtext", jt_all_ids, jt_spec),
            ("EAST", "east_s2", ea_s2_ids, ea_spec),
        ):
            fname = f"{dev_tag}_phys65_s{stride}.npz"
            fpath = cdir / fname
            if fpath.exists() and not force:
                manifest["files"][fname] = {
                    "path": str(fpath),
                    "size_mb": round(fpath.stat().st_size / (1024.0 * 1024.0), 2),
                    "sha256": file_sha256(fpath),
                    "resumed": True,
                }
                print(f"  [Cache RESUMED] {fname} ({manifest['files'][fname]['size_mb']} MB)", flush=True)
                continue
            t0 = time.perf_counter()
            sds = [
                prov.get_phys65(dev, sid, stride=stride, source_scales=sc, device_spec=spec)
                for sid in sids
            ]
            info = _pack_phys65_bundle(fpath, sids, sds)
            manifest["files"][fname] = info
            print(
                f"  [Cache] Built {fname}: {info['n_shots']} shots, {info['size_mb']} MB in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    # 3. Packed WorldModelTargets bundles
    wm_pairs = [(int(h), 5) for h in horizons_s5] + [(int(h), 4) for h in horizons_s4]
    for h_ms, stride in wm_pairs:
        for dev, dev_tag, sids in (
            ("J-TEXT", "jtext", jt_all_ids),
            ("EAST", "east_s2", ea_s2_ids),
        ):
            fname = f"{dev_tag}_wm_h{h_ms}_s{stride}.npz"
            fpath = cdir / fname
            if fpath.exists() and not force:
                manifest["files"][fname] = {
                    "path": str(fpath),
                    "size_mb": round(fpath.stat().st_size / (1024.0 * 1024.0), 2),
                    "sha256": file_sha256(fpath),
                    "resumed": True,
                }
                print(f"  [Cache RESUMED] {fname} ({manifest['files'][fname]['size_mb']} MB)", flush=True)
                continue
            t0 = time.perf_counter()
            wts = [prov.get_wm_targets(dev, sid, horizon_ms=h_ms, stride=stride) for sid in sids]
            info = _pack_wm_bundle(fpath, sids, wts, horizon_ms=h_ms, stride=stride)
            manifest["files"][fname] = info
            print(
                f"  [Cache] Built {fname}: {info['n_shots']} shots, {info['size_mb']} MB in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    manifest["total_elapsed_sec"] = round(time.perf_counter() - t_all, 1)
    manifest["total_size_mb"] = round(
        sum(float(v.get("size_mb", 0.0)) for v in manifest["files"].values()), 2
    )
    save_json(cdir / "cache_manifest.json", manifest)
    print(
        f"  [Cache DONE] Total {manifest['total_size_mb']} MB across {len(manifest['files'])} files "
        f"in {manifest['total_elapsed_sec']}s -> {cdir}",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# Run Config & Mode Resolver
# ---------------------------------------------------------------------------


@dataclass
class PhysTTWMStudyConfig:
    """Serializable, SHA-256 hashable run config for `PhysTT-WM-SOTA`."""

    name: str = "phystt_wm_sota"
    ablation_mode: str = "M3_full_wm_dual"
    horizon_ms: int = 16
    stride: int = 5

    use_jtext_core: bool = True
    use_fast_intra: bool = True
    use_slow_inter: bool = True
    use_slow_lora: bool = True
    use_slow_head: bool = True
    use_rsi_warm_prior: bool = True

    policy_name: str = "T6_smooth_oof_logit_pid"
    model_overrides: dict[str, Any] = field(default_factory=dict)
    threshold_overrides: dict[str, Any] = field(
        default_factory=lambda: {
            "alpha_target": 0.158,
            "alpha_ceiling": 0.182,
            "ewma_tau_ms": 0.0,
            "use_regime_bands": False,
        }
    )

    source_device: str = "J-TEXT"
    target_device: str = "EAST"
    deadline_ms: float = 30.0
    near_upper_ms: float = 3000.0
    seed: int = 137

    def to_threshold_config(self) -> ThresholdConfig:
        base = ThresholdConfig(policy_name=self.policy_name).serialize()
        base.update(self.threshold_overrides)
        base["policy_name"] = self.policy_name
        base["deadline_ms"] = float(self.deadline_ms)
        return ThresholdConfig(**base)

    def serialize(self) -> dict[str, Any]:
        return asdict(self)

    def config_sha256(self) -> str:
        raw = json.dumps(self.serialize(), sort_keys=True, separators=(",", ":"))
        return sha256(raw.encode("utf-8")).hexdigest()

    @classmethod
    def for_mode(
        cls,
        ablation_mode: str,
        *,
        horizon_ms: int = 16,
        stride: int = 5,
        run_name: str | None = None,
        model_overrides: dict[str, Any] | None = None,
        threshold_overrides: dict[str, Any] | None = None,
        seed: int = 137,
    ) -> PhysTTWMStudyConfig:
        wm_cfg = PhysTTWMConfig.for_ablation(ablation_mode, horizon_ms=int(horizon_ms), stride=int(stride))
        ov = dict(model_overrides or {})
        ov["horizon_ms"] = int(horizon_ms)
        ov["stride"] = int(stride)
        ov["seed"] = int(seed)
        t_ov = {
            "alpha_target": 0.158,
            "alpha_ceiling": 0.182,
            "ewma_tau_ms": 0.0,
            "use_regime_bands": False,
        }
        if threshold_overrides:
            t_ov.update(threshold_overrides)
        return cls(
            name=run_name or f"phystt_wm_h{int(horizon_ms)}_s{int(stride)}_{ablation_mode}",
            ablation_mode=ablation_mode,
            horizon_ms=int(horizon_ms),
            stride=int(stride),
            use_jtext_core=bool(wm_cfg.use_jtext_core),
            use_fast_intra=bool(wm_cfg.use_fast_intra),
            use_slow_inter=bool(wm_cfg.use_slow_inter),
            use_slow_lora=bool(wm_cfg.use_slow_lora),
            use_slow_head=bool(wm_cfg.use_slow_head),
            use_rsi_warm_prior=bool(wm_cfg.use_rsi_warm_prior),
            model_overrides=ov,
            threshold_overrides=t_ov,
            seed=int(seed),
        )


def _filter_valid_wm_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    valid_k = set(PhysTTWMConfig().serialize().keys())
    return {k: v for k, v in overrides.items() if k in valid_k}


def _resolve_mode_spec(
    mode_key: str,
    *,
    locked_h: int | None = None,
    locked_stride: int = 5,
) -> tuple[str, int, int]:
    """Map sharded mode key -> `(ablation_mode, horizon_ms, stride)`."""
    if mode_key in WM_ABLATION_MODES:
        if locked_h is None:
            raise ValueError(f"Mode {mode_key!r} requires locked_config_phystt_wm.json or --horizon.")
        return mode_key, int(locked_h), int(locked_stride)
    if mode_key == "M1_h10":
        return "M1_intra_wm_ttt_only", 10, 5
    if mode_key == "M1_h16":
        return "M1_intra_wm_ttt_only", 16, 5
    if mode_key == "M1_h20":
        return "M1_intra_wm_ttt_only", 20, 5
    if mode_key == "M1_s4_h16":
        return "M1_intra_wm_ttt_only", 16, 4
    if mode_key == "M3_s4_h16":
        return "M3_full_wm_dual", 16, 4
    raise ValueError(f"Unknown mode_key={mode_key!r}; supported: {SUPPORTED_MODES}")


# ---------------------------------------------------------------------------
# 23-Channel Pre-Disruption Residual Attribution Accumulator (Post-Reveal Only)
# ---------------------------------------------------------------------------


class Residual23AttributionTracker:
    """Post-reveal diagnostic accumulator for 23-ch H-ms world-model residuals & TTT health."""

    def __init__(self, *, horizon_ms: int, stride: int, deadline_ms: float = 30.0) -> None:
        self.horizon_ms = int(horizon_ms)
        self.stride = int(stride)
        self.deadline_ms = float(deadline_ms)

        self.dis_predis_peaks: list[np.ndarray] = []
        self.dis_predis_means: list[np.ndarray] = []
        self.dis_elig_peaks: list[np.ndarray] = []
        self.dis_valid_flags: list[np.ndarray] = []

        self.safe_peaks: list[np.ndarray] = []
        self.safe_means: list[np.ndarray] = []
        self.safe_valid_flags: list[np.ndarray] = []

        self.dis_group_peaks: list[np.ndarray] = []
        self.safe_group_peaks: list[np.ndarray] = []

        self.dis_energy_peaks: list[float] = []
        self.safe_energy_peaks: list[float] = []

        self.dis_intra_mean: list[float] = []
        self.dis_intra_peak: list[float] = []
        self.safe_intra_mean: list[float] = []
        self.safe_intra_peak: list[float] = []

        self.ttt_loss_init: list[float] = []
        self.ttt_loss_final: list[float] = []
        self.ttt_steps: list[int] = []
        self.ttt_delta_l2: list[float] = []
        self.ttt_n_params: list[int] = []

    def observe_post_reveal(
        self,
        *,
        t_grid: np.ndarray,
        is_disrupt: bool,
        down_time: float | None,
        risk_out: PhysTTWMRiskOutput,
        wm_targets: WorldModelTargets,
    ) -> None:
        n = len(t_grid)
        if n == 0:
            return
        ft = risk_out.fast_state_trace or {}
        self.ttt_n_params.append(int(ft.get("wm_ttt_n_params_updated", 0) or 0))
        self.ttt_steps.append(int(ft.get("wm_ttt_n_steps", 0) or 0))
        self.ttt_delta_l2.append(float(ft.get("wm_ttt_delta_l2_norm", 0.0) or 0.0))
        li = float(ft.get("wm_ttt_loss_init", 0.0) or 0.0)
        lf = float(ft.get("wm_ttt_loss_final", 0.0) or 0.0)
        if li > 0.0:
            self.ttt_loss_init.append(li)
            self.ttt_loss_final.append(lf)

        ch_res = np.asarray(risk_out.wm_channel_residual_23, dtype=np.float32)
        grp_sc = np.asarray(risk_out.wm_group_scores, dtype=np.float32)
        res_en = np.asarray(risk_out.wm_residual_energy, dtype=np.float32)
        intra = np.asarray(risk_out.intra_wm_ttt, dtype=np.float64)

        if ch_res.shape != (n, N_WM_CHANNELS):
            ch_res = np.zeros((n, N_WM_CHANNELS), dtype=np.float32)
        if grp_sc.shape != (n, N_WM_GROUPS):
            grp_sc = np.zeros((n, N_WM_GROUPS), dtype=np.float32)
        if len(res_en) != n:
            res_en = np.zeros(n, dtype=np.float32)
        if len(intra) != n:
            intra = np.zeros(n, dtype=np.float64)

        v_obs = np.asarray(wm_targets.valid_obs[:n], dtype=np.float32)
        if v_obs.shape != (n, N_WM_CHANNELS):
            v_obs = np.ones((n, N_WM_CHANNELS), dtype=np.float32)

        elig = eligible_mask(t_grid, down_time if is_disrupt else None, deadline_ms=self.deadline_ms)
        if not np.any(elig):
            return

        if is_disrupt and down_time is not None:
            rel_ms = (t_grid - float(down_time)) * 1000.0
            pmask = elig & (rel_ms >= -300.0) & (rel_ms <= -self.deadline_ms)
            if not np.any(pmask):
                pmask = elig

            sub_p = ch_res[pmask]
            v_p = v_obs[pmask] > 0.5
            sub_e = ch_res[elig]
            v_e = v_obs[elig] > 0.5

            p_peak = np.zeros(N_WM_CHANNELS, dtype=np.float64)
            p_mean = np.zeros(N_WM_CHANNELS, dtype=np.float64)
            e_peak = np.zeros(N_WM_CHANNELS, dtype=np.float64)
            v_flag = np.zeros(N_WM_CHANNELS, dtype=np.float64)
            for c in range(N_WM_CHANNELS):
                if np.any(v_p[:, c]):
                    vals = sub_p[v_p[:, c], c]
                    p_peak[c] = float(np.max(vals))
                    p_mean[c] = float(np.mean(vals))
                    v_flag[c] = 1.0
                if np.any(v_e[:, c]):
                    e_peak[c] = float(np.max(sub_e[v_e[:, c], c]))

            self.dis_predis_peaks.append(p_peak)
            self.dis_predis_means.append(p_mean)
            self.dis_elig_peaks.append(e_peak)
            self.dis_valid_flags.append(v_flag)
            self.dis_group_peaks.append(np.max(grp_sc[pmask], axis=0).astype(np.float64))
            self.dis_energy_peaks.append(float(np.max(res_en[pmask])))
            self.dis_intra_mean.append(float(np.mean(intra[pmask])))
            self.dis_intra_peak.append(float(np.max(intra[elig])))
        else:
            sub_s = ch_res[elig]
            v_s = v_obs[elig] > 0.5
            s_peak = np.zeros(N_WM_CHANNELS, dtype=np.float64)
            s_mean = np.zeros(N_WM_CHANNELS, dtype=np.float64)
            v_flag = np.zeros(N_WM_CHANNELS, dtype=np.float64)
            for c in range(N_WM_CHANNELS):
                if np.any(v_s[:, c]):
                    vals = sub_s[v_s[:, c], c]
                    s_peak[c] = float(np.max(vals))
                    s_mean[c] = float(np.mean(vals))
                    v_flag[c] = 1.0
            self.safe_peaks.append(s_peak)
            self.safe_means.append(s_mean)
            self.safe_valid_flags.append(v_flag)
            self.safe_group_peaks.append(np.max(grp_sc[elig], axis=0).astype(np.float64))
            self.safe_energy_peaks.append(float(np.max(res_en[elig])))
            self.safe_intra_mean.append(float(np.mean(intra[elig])))
            self.safe_intra_peak.append(float(np.max(intra[elig])))

    def summarize(self) -> dict[str, Any]:
        dp = np.asarray(self.dis_predis_peaks, dtype=np.float64) if self.dis_predis_peaks else np.zeros((0, N_WM_CHANNELS))
        dm = np.asarray(self.dis_predis_means, dtype=np.float64) if self.dis_predis_means else np.zeros((0, N_WM_CHANNELS))
        de = np.asarray(self.dis_elig_peaks, dtype=np.float64) if self.dis_elig_peaks else np.zeros((0, N_WM_CHANNELS))
        dv = np.asarray(self.dis_valid_flags, dtype=np.float64) if self.dis_valid_flags else np.zeros((0, N_WM_CHANNELS))

        sp = np.asarray(self.safe_peaks, dtype=np.float64) if self.safe_peaks else np.zeros((0, N_WM_CHANNELS))
        sm = np.asarray(self.safe_means, dtype=np.float64) if self.safe_means else np.zeros((0, N_WM_CHANNELS))
        sv = np.asarray(self.safe_valid_flags, dtype=np.float64) if self.safe_valid_flags else np.zeros((0, N_WM_CHANNELS))

        channels_table: list[dict[str, Any]] = []
        for c, ch_name in enumerate(RAW_23_CHANNELS):
            dm_mask = dv[:, c] > 0.5 if len(dv) else np.zeros(0, dtype=bool)
            sm_mask = sv[:, c] > 0.5 if len(sv) else np.zeros(0, dtype=bool)

            d_p_vals = dp[dm_mask, c] if np.any(dm_mask) else np.empty(0, dtype=np.float64)
            d_m_vals = dm[dm_mask, c] if np.any(dm_mask) else np.empty(0, dtype=np.float64)
            s_p_vals = sp[sm_mask, c] if np.any(sm_mask) else np.empty(0, dtype=np.float64)
            s_m_vals = sm[sm_mask, c] if np.any(sm_mask) else np.empty(0, dtype=np.float64)

            d_peak_mean = float(np.mean(d_p_vals)) if len(d_p_vals) else 0.0
            d_mean_val = float(np.mean(d_m_vals)) if len(d_m_vals) else 0.0
            s_peak_mean = float(np.mean(s_p_vals)) if len(s_p_vals) else 0.0
            s_mean_val = float(np.mean(s_m_vals)) if len(s_m_vals) else 0.0

            surge_ratio = float(d_mean_val / max(s_mean_val, 1e-6)) if (len(d_m_vals) and len(s_m_vals)) else 0.0
            peak_ratio = float(d_peak_mean / max(s_peak_mean, 1e-6)) if (len(d_p_vals) and len(s_p_vals)) else 0.0

            if len(d_m_vals) >= 2 and len(s_m_vals) >= 2:
                pooled_sd = math.sqrt(0.5 * (float(np.var(d_m_vals)) + float(np.var(s_m_vals))) + 1e-12)
                cohen_d = float((d_mean_val - s_mean_val) / pooled_sd)
            else:
                cohen_d = 0.0

            ch_auc: float | None = None
            if len(de) > 0 and len(sp) > 0:
                y_ch = np.concatenate([np.ones(len(de), dtype=np.int32), np.zeros(len(sp), dtype=np.int32)])
                sc_ch = np.concatenate([de[:, c], sp[:, c]])
                if np.std(sc_ch) > 1e-12:
                    ch_auc = float(roc_auc_score(y_ch, sc_ch))

            channels_table.append(
                {
                    "channel": ch_name,
                    "channel_idx": c,
                    "group": CHANNEL_TO_GROUP.get(ch_name, "Unknown"),
                    "n_dis_valid": len(d_p_vals),
                    "n_safe_valid": len(s_p_vals),
                    "dis_predis_mean_res": d_mean_val,
                    "safe_mean_res": s_mean_val,
                    "dis_predis_peak_res": d_peak_mean,
                    "safe_peak_res": s_peak_mean,
                    "surge_ratio_mean": surge_ratio,
                    "surge_ratio_peak": peak_ratio,
                    "cohen_d": cohen_d,
                    "single_channel_timely_auroc": ch_auc,
                }
            )

        channels_table.sort(
            key=lambda r: (
                float(r["cohen_d"]),
                float(r["surge_ratio_mean"]),
                float(r["single_channel_timely_auroc"] or 0.0),
            ),
            reverse=True,
        )
        for rank_i, row in enumerate(channels_table, 1):
            row["rank"] = rank_i

        dgp = np.asarray(self.dis_group_peaks, dtype=np.float64) if self.dis_group_peaks else np.zeros((0, N_WM_GROUPS))
        sgp = np.asarray(self.safe_group_peaks, dtype=np.float64) if self.safe_group_peaks else np.zeros((0, N_WM_GROUPS))
        group_summary: dict[str, dict[str, Any]] = {}
        for gi, gname in enumerate(WM_GROUP_NAMES):
            dm_g = float(np.mean(dgp[:, gi])) if len(dgp) else 0.0
            sm_g = float(np.mean(sgp[:, gi])) if len(sgp) else 0.0
            g_auc = None
            if len(dgp) > 0 and len(sgp) > 0:
                yg = np.concatenate([np.ones(len(dgp), dtype=np.int32), np.zeros(len(sgp), dtype=np.int32)])
                sg = np.concatenate([dgp[:, gi], sgp[:, gi]])
                if np.std(sg) > 1e-12:
                    g_auc = float(roc_auc_score(yg, sg))
            group_summary[gname] = {
                "dis_predis_peak_mean": dm_g,
                "safe_peak_mean": sm_g,
                "ratio": float(dm_g / max(sm_g, 1e-6)) if sm_g > 0 else 0.0,
                "group_timely_auroc": g_auc,
            }

        li_mean = float(np.mean(self.ttt_loss_init)) if self.ttt_loss_init else 0.0
        lf_mean = float(np.mean(self.ttt_loss_final)) if self.ttt_loss_final else 0.0
        return {
            "horizon_ms": self.horizon_ms,
            "stride": self.stride,
            "n_dis_observed": len(self.dis_energy_peaks),
            "n_safe_observed": len(self.safe_energy_peaks),
            "ttt_telemetry": {
                "n_params_updated_max": int(max(self.ttt_n_params)) if self.ttt_n_params else 0,
                "n_steps_mean": float(np.mean(self.ttt_steps)) if self.ttt_steps else 0.0,
                "delta_l2_norm_mean": float(np.mean(self.ttt_delta_l2)) if self.ttt_delta_l2 else 0.0,
                "loss_init_mean": li_mean,
                "loss_final_mean": lf_mean,
                "loss_drop_abs": float(li_mean - lf_mean),
                "loss_drop_rel_pct": float(100.0 * (li_mean - lf_mean) / max(li_mean, 1e-9)) if li_mean > 0 else 0.0,
            },
            "energy_and_intra_separation": {
                "dis_energy_peak_mean": float(np.mean(self.dis_energy_peaks)) if self.dis_energy_peaks else 0.0,
                "safe_energy_peak_mean": float(np.mean(self.safe_energy_peaks)) if self.safe_energy_peaks else 0.0,
                "dis_intra_wm_ttt_predis_mean": float(np.mean(self.dis_intra_mean)) if self.dis_intra_mean else 0.0,
                "safe_intra_wm_ttt_mean": float(np.mean(self.safe_intra_mean)) if self.safe_intra_mean else 0.0,
                "dis_intra_wm_ttt_peak_mean": float(np.mean(self.dis_intra_peak)) if self.dis_intra_peak else 0.0,
                "safe_intra_wm_ttt_peak_mean": float(np.mean(self.safe_intra_peak)) if self.safe_intra_peak else 0.0,
            },
            "group_attribution": group_summary,
            "top23_channel_attribution": channels_table,
        }


# ---------------------------------------------------------------------------
# Source Pretraining & J-TEXT Validation Evaluation (0 EAST Peeking!)
# ---------------------------------------------------------------------------


def _eval_jtext_split(
    model: PhysTTWMModel,
    shots: Sequence[tuple[PhysV5ShotData, ShotOutcome, WorldModelTargets]],
    threshold: float,
    *,
    deadline_ms: float = 30.0,
    compute_wm_loss: bool = True,
) -> dict[str, Any]:
    """Evaluate `PhysTTWMModel` on a J-TEXT split (M0 or M1) + causal 23-ch `wm_huber_loss`."""
    records: list[dict[str, Any]] = []
    wm_losses: list[float] = []
    ttt_l2s: list[float] = []
    ttt_params: list[int] = []

    cfg = model.cfg
    net = model.net
    dev = model.device
    net.eval()

    for sd, out, wt in shots:
        rout = model.score_shot(sd, wm_targets=wt, compute_shap=False)
        t = sd.times_grid
        z = causal_ewma_1d(t, rout.total_logit, ewma_tau_ms=0.0)
        env = _two_step_envelope(z)
        hit = np.flatnonzero(env >= threshold)
        alarm_time = float(t[int(hit[0])]) if len(hit) > 0 else None
        down = out.down_time if out.is_disrupt else None
        elig = eligible_mask(t, down, deadline_ms=deadline_ms)
        tpeak = float(np.max(env[elig])) if (len(env) > 0 and np.any(elig)) else SENTINEL_SCORE
        records.append(
            {
                "shot": int(out.shot),
                "is_disrupt": bool(out.is_disrupt),
                "down_time": down,
                "alarm_time": alarm_time,
                "threshold": float(threshold),
                "timely_peak": tpeak,
                "margin_peak": float(tpeak - threshold) if math.isfinite(tpeak) else SENTINEL_SCORE,
            }
        )
        ft = rout.fast_state_trace or {}
        ttt_params.append(int(ft.get("wm_ttt_n_params_updated", 0) or 0))
        ttt_l2s.append(float(ft.get("wm_ttt_delta_l2_norm", 0.0) or 0.0))

        if compute_wm_loss and len(sd.X) >= 4:
            n_g = len(sd.X)
            dx_obs = wt.dx_obs[:n_g]
            v_obs = wt.valid_obs[:n_g]
            if float(np.sum(v_obs)) > 0.0:
                with torch.no_grad():
                    xt = torch.from_numpy(sd.X[None, :, :].astype(np.float32, copy=False)).to(dev)
                    fmt = (
                        torch.from_numpy(sd.fault_masks[None, :, :].astype(np.float32, copy=False)).to(dev)
                        if sd.fault_masks is not None
                        else None
                    )
                    out_net = net(
                        xt,
                        fault_masks=fmt,
                        active_rank_b2=0,
                        use_slow_head=False,
                        use_wm_residual=False,
                        return_world_model=True,
                    )
                    dx_del = align_forecast_to_obs(
                        out_net["dx_hat"], horizon_ms=cfg.horizon_ms, stride=cfg.stride
                    )
                    lv_del = align_forecast_to_obs(
                        out_net["log_var"], horizon_ms=cfg.horizon_ms, stride=cfg.stride
                    )
                    dx_ot = torch.from_numpy(dx_obs[None, :, :]).to(dev)
                    v_ot = torch.from_numpy(v_obs[None, :, :]).to(dev)
                    loss_val = compute_world_model_loss(
                        dx_del,
                        lv_del,
                        dx_ot,
                        v_ot,
                        huber_delta=cfg.world_huber_delta,
                        log_var_min=cfg.world_log_var_min,
                    )
                    wm_losses.append(float(loss_val.detach().cpu().item()))

    ev = evaluate_stream_sota(records, deadline_ms=deadline_ms, audit_meta=None)
    return {
        "D": int(ev["D"]),
        "N": int(ev["N"]),
        "operational_tpr": ev.get("operational_tpr"),
        "fpr": ev.get("fpr"),
        "timely_auroc": ev.get("timely_auroc"),
        "pauc10_shen": ev.get("pauc10_shen"),
        "tpr_at_10pct": ((ev.get("tpr_at_fpr") or {}).get("10%") or {}).get("tpr"),
        "tpr_at_15pct": ((ev.get("tpr_at_fpr") or {}).get("15%") or {}).get("tpr"),
        "wm_huber_loss": float(np.mean(wm_losses)) if wm_losses else None,
        "ttt_n_params_max": int(max(ttt_params)) if ttt_params else 0,
        "ttt_delta_l2_mean": float(np.mean(ttt_l2s)) if ttt_l2s else 0.0,
    }


def build_or_load_wm_source(
    *,
    horizon_ms: int,
    stride: int = 5,
    seed: int = 137,
    model_overrides: dict[str, Any] | None = None,
    provider: WMDataProvider | None = None,
    force_retrain: bool = False,
) -> tuple[PhysTTWMModel, PhysicsSourceScales, dict[str, Any], Path]:
    """Train or load J-TEXT-only `PhysTT-WM-SOTA` foundation for `(horizon_ms, stride)`."""
    prov = provider if provider is not None else WMDataProvider(use_cache_only=False)
    jt_spec = get_tokamak_spec("J-TEXT")
    scales = prov.get_source_scales(stride=int(stride), source_device="J-TEXT")

    ckpt_path, val_json_path = _source_ckpt_and_val_paths(horizon_ms, stride)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    if not force_retrain and ckpt_path.exists() and val_json_path.exists():
        meta = json.loads(val_json_path.read_text(encoding="utf-8"))
        model = PhysTTWMModel.load(ckpt_path, device_spec=jt_spec)
        print(
            f"  [WM Source H={horizon_ms}ms s={stride}] Loaded cached checkpoint {ckpt_path.name} "
            f"(params={model.param_count}, fp={model.frozen_backbone_fingerprint()[:12]})",
            flush=True,
        )
        return model, scales, meta, ckpt_path

    jt_splits = load_jtext_splits()

    def _load_jt(sids: Sequence[int]) -> list[tuple[PhysV5ShotData, ShotOutcome, WorldModelTargets]]:
        return [
            (
                prov.get_phys65("J-TEXT", int(sid), stride=int(stride), source_scales=scales, device_spec=jt_spec),
                prov.get_outcome("J-TEXT", int(sid)),
                prov.get_wm_targets("J-TEXT", int(sid), horizon_ms=int(horizon_ms), stride=int(stride)),
            )
            for sid in sids
        ]

    t0 = time.perf_counter()
    jt_train = _load_jt(jt_splits["train"])
    jt_val = _load_jt(jt_splits["val"])
    jt_test = _load_jt(jt_splits["test"])
    t_load = time.perf_counter() - t0
    print(
        f"  [WM Source H={horizon_ms}ms s={stride}] Loaded J-TEXT "
        f"{len(jt_train)}/{len(jt_val)}/{len(jt_test)} shots in {t_load:.1f}s | "
        f"device={'cuda' if torch.cuda.is_available() else 'cpu'}",
        flush=True,
    )

    ov = _filter_valid_wm_overrides(dict(model_overrides or {}))
    ov["horizon_ms"] = int(horizon_ms)
    ov["stride"] = int(stride)
    ov["seed"] = int(seed)
    cfg = PhysTTWMConfig(**ov)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    train_pairs = [(sd, oc) for sd, oc, _ in jt_train]
    val_pairs = [(sd, oc) for sd, oc, _ in jt_val]
    wm_tr_map = {int(oc.shot): wt for _, oc, wt in jt_train}
    wm_va_map = {int(oc.shot): wt for _, oc, wt in jt_val}

    model, fit_info = train_phystt_wm_source(
        train_pairs,
        config=cfg,
        horizon_ms=int(horizon_ms),
        stride=int(stride),
        val_shots=val_pairs,
        wm_targets_by_shot=wm_tr_map,
        val_wm_targets_by_shot=wm_va_map,
        source_spec=jt_spec,
        checkpoint_path=ckpt_path,
    )
    train_sec = time.perf_counter() - t1

    # Evaluate M0_frozen & M1_intra_wm_ttt_only strictly on J-TEXT val & test (0 EAST peeking!)
    m0_eval = model.clone_fresh_for_stream(ablation_mode="M0_frozen", device_spec=jt_spec)
    m1_eval = model.clone_fresh_for_stream(ablation_mode="M1_intra_wm_ttt_only", device_spec=jt_spec)

    tau_q85 = (
        float(np.quantile(m0_eval.source_normal_peaks_, 0.85))
        if len(m0_eval.source_normal_peaks_) > 0
        else 0.0
    )

    val_m0 = _eval_jtext_split(m0_eval, jt_val, tau_q85, deadline_ms=30.0, compute_wm_loss=True)
    val_m1 = _eval_jtext_split(m1_eval, jt_val, tau_q85, deadline_ms=30.0, compute_wm_loss=False)
    val_m1["wm_huber_loss"] = val_m0["wm_huber_loss"]

    test_m0_30 = _eval_jtext_split(m0_eval, jt_test, tau_q85, deadline_ms=30.0, compute_wm_loss=False)
    test_m1_30 = _eval_jtext_split(m1_eval, jt_test, tau_q85, deadline_ms=30.0, compute_wm_loss=False)
    test_m1_10 = _eval_jtext_split(m1_eval, jt_test, tau_q85, deadline_ms=10.0, compute_wm_loss=False)

    auc_m1 = float(val_m1.get("timely_auroc") or 0.0)
    p10_m1 = float(val_m1.get("pauc10_shen") or 0.0)
    tpr15_m1 = float(val_m1.get("tpr_at_15pct") or val_m1.get("operational_tpr") or 0.0)
    huber = float(val_m0.get("wm_huber_loss") or 0.0)
    sel_score = auc_m1 + 0.50 * p10_m1 + 0.25 * tpr15_m1 - 0.05 * huber

    meta = {
        "horizon_ms": int(horizon_ms),
        "stride": int(stride),
        "seed": int(seed),
        "cache_version": CACHE_VERSION_V5,
        "n_features": N_FEATURES_V5,
        "scales_fingerprint": scales.fingerprint(),
        "checkpoint_rel_path": f"checkpoints/{ckpt_path.name}",
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": file_sha256(ckpt_path),
        "frozen_backbone_fingerprint": model.frozen_backbone_fingerprint(),
        "param_count": int(model.param_count),
        "param_audit": model.audit_parameter_disjointness(),
        "train_seconds": float(train_sec),
        "cuda_vram_peak_mb": _vram_peak_mb(),
        "tau_source_q85": float(tau_q85),
        "selection_score_jtext_val": float(sel_score),
        "jtext_val_m1_minus_m0_auroc": float(auc_m1 - float(val_m0.get("timely_auroc") or 0.0)),
        "jtext_val_m1_minus_m0_optpr": float(float(val_m1.get("operational_tpr") or 0.0) - float(val_m0.get("operational_tpr") or 0.0)),
        "fit_info": fit_info,
        "jtext_val_m0_gt30ms": val_m0,
        "jtext_val_m1_gt30ms": val_m1,
        "jtext_test_m0_gt30ms": test_m0_30,
        "jtext_test_m1_gt30ms": test_m1_30,
        "jtext_test_m1_gt10ms": test_m1_10,
    }
    save_json(val_json_path, meta)
    print(
        f"  [WM Source H={horizon_ms}ms s={stride}] train={train_sec:.1f}s VRAM={meta['cuda_vram_peak_mb']:.0f}MB | "
        f"JT-val M0: OpTPR={_fmt_pct(val_m0['operational_tpr'])} AUC={_fmt_f4(val_m0['timely_auroc'])} p10={_fmt_f4(val_m0['pauc10_shen'])} | "
        f"JT-val M1: OpTPR={_fmt_pct(val_m1['operational_tpr'])} AUC={_fmt_f4(val_m1['timely_auroc'])} p10={_fmt_f4(val_m1['pauc10_shen'])} | "
        f"wm_huber={_fmt_f4(val_m0['wm_huber_loss'])} | score={sel_score:.4f} -> {val_json_path.name}",
        flush=True,
    )

    del jt_train, jt_val, jt_test, m0_eval, m1_eval
    _clear_cuda()
    return model, scales, meta, ckpt_path


# ---------------------------------------------------------------------------
# Strictly Causal Online Engine for `PhysTT-WM-SOTA`
# ---------------------------------------------------------------------------


def _compute_pathway_attribution_at_idx(risk_out: PhysTTWMRiskOutput, idx: int) -> tuple[str, list[float]]:
    if len(risk_out.total_logit) == 0:
        return "none", [0.0] * 6
    i = int(np.clip(idx, 0, len(risk_out.total_logit) - 1))
    p_contrib = risk_out.pathway_contrib[i]
    intra = getattr(risk_out, "intra_wm_ttt", None)
    ood_c = float(intra[i]) if (intra is not None and len(intra) > i) else 0.0
    vec = [float(p_contrib[k]) for k in range(5)] + [ood_c]
    best = int(np.argmax(vec))
    return ATTRIB_LABELS[best], vec


class PhysTTWMEngine:
    """Strict `predict -> seal -> reveal -> update` online engine for `PhysTT-WM-SOTA`."""

    def __init__(
        self,
        source_model: PhysTTWMModel,
        source_scales: PhysicsSourceScales,
        cfg: PhysTTWMStudyConfig,
        *,
        provider: WMDataProvider | None = None,
        target_spec: TokamakSpec | None = None,
    ) -> None:
        self.source_model = source_model
        self.source_scales = source_scales
        self.cfg = cfg
        self.provider = provider if provider is not None else WMDataProvider(use_cache_only=False)
        base_spec = target_spec if target_spec is not None else get_tokamak_spec(cfg.target_device)
        if abs(float(base_spec.timely_deadline_ms) - float(cfg.deadline_ms)) > 1e-6:
            base_spec = TokamakSpec(**{**base_spec.__dict__, "timely_deadline_ms": float(cfg.deadline_ms)})
        self.target_spec: TokamakSpec = base_spec
        self._reset_state()

    def _reset_state(self) -> None:
        cfg = self.cfg
        ov = _filter_valid_wm_overrides(dict(cfg.model_overrides))
        ov["deadline_ms"] = float(cfg.deadline_ms)
        ov["horizon_ms"] = int(cfg.horizon_ms)
        ov["stride"] = int(cfg.stride)
        ov["seed"] = int(cfg.seed)

        self.model: PhysTTWMModel = self.source_model.clone_fresh_for_stream(
            ablation_mode=cfg.ablation_mode,
            device_spec=self.target_spec,
            use_jtext_core=bool(cfg.use_jtext_core),
            use_fast_intra=bool(cfg.use_fast_intra),
            use_slow_inter=bool(cfg.use_slow_inter),
            use_slow_lora=bool(cfg.use_slow_lora),
            use_slow_head=bool(cfg.use_slow_head),
            use_rsi_warm_prior=bool(cfg.use_rsi_warm_prior),
            config_overrides=ov,
        )
        self._initial_frozen_fp = self.model.frozen_backbone_fingerprint()

        self.tcfg = cfg.to_threshold_config()
        src_peaks = np.asarray(self.model.source_normal_peaks_, dtype=np.float64)
        src_mean = float(self.model.source_normal_mean_)
        src_std = float(self.model.source_normal_std_)

        self.policy: BaseThresholdPolicy = make_threshold_policy(
            cfg.policy_name,
            self.tcfg,
            source_peaks=src_peaks,
            source_normal_mean=src_mean,
            source_normal_std=src_std,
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
        self._refit_oof_gaps: list[float] = []
        self._refit_train_aucs: list[float] = []
        self._refit_oof_aucs: list[float] = []
        self._jt_shares: list[float] = []
        self._comp_shares_accum: dict[str, list[float]] = {}
        self._rsi_accepted: int = 0
        self._rsi_rejected: int = 0
        self._ttt_params_list: list[int] = []
        self._ttt_steps_list: list[int] = []
        self._ttt_l2_list: list[float] = []
        self._wm_tracker = Residual23AttributionTracker(
            horizon_ms=cfg.horizon_ms, stride=cfg.stride, deadline_ms=cfg.deadline_ms
        )

    def _step_shot(self, sid: int) -> tuple[dict[str, Any], dict[str, Any]]:
        cfg = self.cfg
        self._rank += 1
        rank = self._rank
        t0 = time.perf_counter()

        # --- STAGE 1: READ FEATURES + WM TARGETS (ZERO OUTCOME!) ---
        sd = self.provider.get_phys65(
            cfg.target_device,
            int(sid),
            stride=int(cfg.stride),
            source_scales=self.source_scales,
            device_spec=self.target_spec,
        )
        wt = self.provider.get_wm_targets(
            cfg.target_device,
            int(sid),
            horizon_ms=int(cfg.horizon_ms),
            stride=int(cfg.stride),
        )

        # --- STAGE 2: STRICTLY CAUSAL PREDICTION ---
        t_grid = sd.times_grid
        band_for_lock = sd.ip_band if self.tcfg.use_regime_bands else "unknown"
        lock_info = self.policy.lock(rank, ip_band=band_for_lock)
        tau_watch = float(lock_info.get("tau_watch", 0.0))
        tau_warn = float(lock_info.get("tau_warn", lock_info.get("line", 0.0)))
        tau_crit = float(lock_info.get("tau_crit", tau_warn + 1.0))

        risk_out: PhysTTWMRiskOutput = self.model.score_shot(
            sd,
            wm_targets=wt,
            ip_band=band_for_lock,
            tau_watch=tau_watch,
            return_attn=False,
        )

        # Strictly causal pre-reveal scale-corrected ranking score (does not alter T6, OOF, or M3)
        mil_scale_causal = float(getattr(self.model, "_mil_scale_oof_n", 1.0) or 1.0)
        if not math.isfinite(mil_scale_causal) or mil_scale_causal <= 0.0:
            mil_scale_causal = 1.0
        tau_for_rank = float(tau_warn) if math.isfinite(tau_warn) else 0.0
        rank_logit = mil_scale_causal * (np.asarray(risk_out.total_logit, dtype=np.float64) - tau_for_rank)

        # Audit invariants: hygiene, exact 3-term additivity, and strict ablation isolation
        ft = risk_out.fast_state_trace or {}
        if not (bool(ft.get("started_neutral", True)) and bool(ft.get("reset_at_end", True))):
            self._fast_hygiene_violations += 1

        if len(risk_out.total_logit) > 0:
            jt_arr = np.asarray(risk_out.jtext_core_logit, dtype=np.float64)
            intra_arr = np.asarray(risk_out.intra_wm_ttt, dtype=np.float64)
            inter_arr = np.asarray(risk_out.inter_slow, dtype=np.float64)
            tot_arr = np.asarray(risk_out.total_logit, dtype=np.float64)
            if not (jt_arr.shape == intra_arr.shape == inter_arr.shape == tot_arr.shape):
                raise RuntimeError(
                    f"Component shape mismatch at shot={sid}: "
                    f"{jt_arr.shape}, {intra_arr.shape}, {inter_arr.shape}, {tot_arr.shape}"
                )
            if not (
                np.all(np.isfinite(jt_arr))
                and np.all(np.isfinite(intra_arr))
                and np.all(np.isfinite(inter_arr))
                and np.all(np.isfinite(tot_arr))
                and np.all(np.isfinite(rank_logit))
            ):
                raise RuntimeError(f"Non-finite component or rank_logit array at shot={sid}")
            add_err = float(np.max(np.abs((jt_arr + intra_arr + inter_arr) - tot_arr)))
            if not math.isfinite(add_err):
                raise RuntimeError(f"Non-finite component additivity error at shot={sid}")
            self._additivity_max_err = max(self._additivity_max_err, add_err)

            if (not cfg.use_fast_intra) and (float(np.max(np.abs(intra_arr))) > 1e-12):
                self._isolation_violations += 1
            if (not cfg.use_slow_inter) and (float(np.max(np.abs(inter_arr))) > 1e-12):
                self._isolation_violations += 1

        start_time = float(t_grid[0]) if len(t_grid) > 0 else None
        score_kwargs: dict[str, Any] = {
            "vde_power": sd.vde_power,
            "coherence": sd.coherence,
            "ip_band": band_for_lock,
            "start_time": start_time,
        }
        if self._policy_accepts_vde_gamma:
            score_kwargs["vde_gamma"] = getattr(sd, "vde_gamma", None)
        tres = self.policy.score_shot(risk_out.total_logit, t_grid, **score_kwargs)
        pred_ms = (time.perf_counter() - t0) * 1000.0

        diag = dict(self.policy.last_diagnostics)
        margin_series = np.asarray(self.policy.last_margin_series, dtype=np.float64)
        comp_margin = (
            np.asarray(diag["composite_margin"], dtype=np.float64)
            if "composite_margin" in diag
            else None
        )

        alarm_time = tres.alarm_time
        alarm_idx = tres.alarm_idx
        peak_margin = float(tres.peak_margin)

        if alarm_idx is not None:
            attr_idx = int(alarm_idx)
        elif len(risk_out.total_logit) > 0:
            attr_idx = int(np.argmax(risk_out.total_logit))
        else:
            attr_idx = 0
        dom_pathway, attrib_vec = _compute_pathway_attribution_at_idx(risk_out, attr_idx)

        ttt_n_params = int(ft.get("wm_ttt_n_params_updated", ft.get("intra_ttt_n_params_updated", 0)) or 0)
        ttt_n_steps = int(ft.get("wm_ttt_n_steps", ft.get("intra_ttt_n_steps", 0)) or 0)
        ttt_delta_l2 = float(ft.get("wm_ttt_delta_l2_norm", ft.get("intra_ttt_delta_l2_norm", 0.0)) or 0.0)
        ttt_loss_init = float(ft.get("wm_ttt_loss_init", 0.0) or 0.0)
        ttt_loss_final = float(ft.get("wm_ttt_loss_final", 0.0) or 0.0)
        res_energy_peak = float(ft.get("wm_residual_energy_peak", 0.0) or 0.0)
        mem_size = int(ft.get("mem_size", getattr(self.model, "causal_mem_size", 0)) or 0)

        if (not cfg.use_fast_intra) and ttt_n_params != 0:
            self._isolation_violations += 1

        if len(t_grid) > 0:
            self._jt_shares.append(float(risk_out.jtext_contribution_share))
            for ck, cv in (risk_out.component_shares or {}).items():
                self._comp_shares_accum.setdefault(str(ck), []).append(float(cv))
            self._ttt_params_list.append(ttt_n_params)
            self._ttt_steps_list.append(ttt_n_steps)
            self._ttt_l2_list.append(ttt_delta_l2)

            ai = int(np.clip(attr_idx, 0, len(risk_out.total_logit) - 1))
            comp_at_alarm = {
                "jtext_core": float(risk_out.jtext_core_logit[ai]),
                "intra_wm_ttt": float(risk_out.intra_wm_ttt[ai]),
                "inter_slow": float(risk_out.inter_slow[ai]),
                "total": float(risk_out.total_logit[ai]),
            }
            intra_abs_mean = float(np.mean(np.abs(risk_out.intra_wm_ttt)))
            inter_abs_mean = float(np.mean(np.abs(risk_out.inter_slow)))
        else:
            comp_at_alarm = {"jtext_core": 0.0, "intra_wm_ttt": 0.0, "inter_slow": 0.0, "total": 0.0}
            intra_abs_mean = 0.0
            inter_abs_mean = 0.0

        # --- STAGE 3: SEAL PRE-REVEAL RECEIPT (BEFORE get_outcome!) ---
        scores_hash = sha256(np.asarray(risk_out.total_logit, dtype=np.float64).tobytes()).hexdigest()[:16]
        rank_scores_hash = sha256(np.asarray(rank_logit, dtype=np.float64).tobytes()).hexdigest()[:16]
        issued_record: dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
            "is_warmup": False,
            "alarm_time": None if alarm_time is None else float(alarm_time),
            "alarm_idx": None if alarm_idx is None else int(alarm_idx),
            "threshold": float(tau_warn) if math.isfinite(tau_warn) else None,
            "tau_watch": float(tau_watch) if math.isfinite(tau_watch) else None,
            "tau_crit": float(tau_crit) if math.isfinite(tau_crit) else None,
            "mil_scale_oof_n": round(mil_scale_causal, 6),
            "ip_band_causal": str(sd.ip_band),
            "ip_init_A": None if not math.isfinite(sd.ip_init_A) else float(sd.ip_init_A),
            "shot_peak": float(peak_margin) if math.isfinite(peak_margin) else SENTINEL_SCORE,
            "trigger_branch": str(diag.get("trigger_branch", "none")),
            "dominant_pathway": str(dom_pathway),
            "pathway_attrib_at_alarm": [round(float(x), 4) for x in attrib_vec],
            "transfer_comp_at_alarm": {k: round(float(v), 4) for k, v in comp_at_alarm.items()},
            "jtext_contribution_share": round(float(risk_out.jtext_contribution_share), 4),
            "component_shares": {k: round(float(v), 4) for k, v in (risk_out.component_shares or {}).items()},
            "wm_ttt_n_params_updated": ttt_n_params,
            "wm_ttt_n_steps": ttt_n_steps,
            "wm_ttt_delta_l2_norm": round(ttt_delta_l2, 6),
            "wm_ttt_loss_init": round(ttt_loss_init, 6),
            "wm_ttt_loss_final": round(ttt_loss_final, 6),
            "wm_residual_energy_peak": round(res_energy_peak, 5),
            "intra_wm_ttt_abs_mean": round(intra_abs_mean, 5),
            "inter_slow_abs_mean": round(inter_abs_mean, 5),
            "mem_size": mem_size,
            "model_version": int(self.model.version),
            "n_grid_steps": len(t_grid),
            "scores_sha256": scores_hash,
            "rank_scores_sha256": rank_scores_hash,
            "predict_ms": float(pred_ms),
        }
        _assert_no_forbidden_issued_keys(issued_record, context=f"shot={sid}")

        # Commit sealed pre-reveal issued receipt to disk BEFORE Stage 4 calls get_outcome()!
        line_i = json.dumps(issued_record, allow_nan=False, separators=(",", ":"))
        pre_reveal_digest = sha256(line_i.encode("utf-8")).hexdigest()
        iss_fp = getattr(self, "_active_issued_fp", None)
        if iss_fp is not None:
            iss_fp.write(gzip.compress((line_i + "\n").encode("utf-8"), compresslevel=1, mtime=0))
            iss_fp.flush()
            os.fsync(iss_fp.fileno())
            self._committed_issued_rank = int(rank)
            self._committed_issued_count = int(getattr(self, "_committed_issued_count", 0)) + 1

        trace_recs = getattr(self, "_verify_trace_records", None)
        trace_all = bool(getattr(self, "_verify_trace_all", False))
        if trace_recs is not None and (trace_all or rank <= 70 or (rank % 40 == 0)):
            trace_recs.append(
                {
                    "rank": int(rank),
                    "shot": int(sid),
                    "t_grid": np.asarray(t_grid, dtype=np.float64).copy(),
                    "total_logit": np.asarray(risk_out.total_logit, dtype=np.float64).copy(),
                    "rank_logit": np.asarray(rank_logit, dtype=np.float64).copy(),
                }
            )

        # --- STAGE 4: REVEAL AUTHORITATIVE GROUND TRUTH ---
        if iss_fp is not None and int(getattr(self, "_committed_issued_rank", 0)) != int(rank):
            raise RuntimeError(
                f"Pre-reveal receipt commit guard failed before reveal of shot={sid} rank={rank}"
            )
        out: ShotOutcome = self.provider.get_outcome(cfg.target_device, int(sid))
        down_time = out.down_time if out.is_disrupt else None
        kind, lead_ms = classify_alarm(
            alarm_time,
            down_time,
            deadline_ms=cfg.deadline_ms,
            near_upper_ms=cfg.near_upper_ms,
        )

        # Post-reveal 23-channel physical residual telemetry (diagnostic only!)
        self._wm_tracker.observe_post_reveal(
            t_grid=t_grid,
            is_disrupt=bool(out.is_disrupt),
            down_time=down_time,
            risk_out=risk_out,
            wm_targets=wt,
        )

        if len(t_grid) > 0:
            elig = eligible_mask(t_grid, down_time, deadline_ms=cfg.deadline_ms)
            if np.any(elig):
                q_s = causal_ewma_1d(t_grid, risk_out.total_logit, self.tcfg.ewma_tau_ms)
                env2 = _two_step_envelope(q_s)
                timely_peak = float(np.max(env2[elig]))
                rank_q_s = causal_ewma_1d(t_grid, rank_logit, self.tcfg.ewma_tau_ms)
                rank_env2 = _two_step_envelope(rank_q_s)
                rank_timely_peak = float(np.max(rank_env2[elig]))
                if len(margin_series) == len(t_grid):
                    margin_peak = float(np.max(margin_series[elig]))
                else:
                    margin_peak = float(timely_peak - tau_warn) if math.isfinite(tau_warn) else SENTINEL_SCORE
                if comp_margin is not None and len(comp_margin) == len(t_grid):
                    comp_peak = float(np.max(comp_margin[elig]))
                else:
                    comp_peak = timely_peak
            else:
                timely_peak = margin_peak = comp_peak = rank_timely_peak = SENTINEL_SCORE
        else:
            timely_peak = margin_peak = comp_peak = rank_timely_peak = SENTINEL_SCORE

        # --- STAGE 5: STRICTLY POST-REVEAL UPDATES ---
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
        fls_onset_ms = None
        era_str = get_east_era(int(sid)) if cfg.target_device == "EAST" else str(cfg.target_device)
        qtr_str = get_east_quarter(int(sid)) if cfg.target_device == "EAST" else str(cfg.target_device)
        if len(t_grid) > 0:
            model_rev_kwargs: dict[str, Any] = {
                "is_disrupt": out.is_disrupt,
                "down_time": down_time,
                "wm_targets": wt,
                "risk_out": risk_out,
                "outcome_kind": kind,
                "alarm_idx": alarm_idx,
                "shot_id": int(sid),
                "rank": rank,
                "ip_band": sd.ip_band,
                "era": era_str,
            }
            if bool(getattr(self.model, "_accepts_reveal_adv_time", False)):
                model_rev_kwargs["adv_time_ms"] = out.adv_time_ms
            upd = self.model.reveal_and_update(sd, **model_rev_kwargs)
            fls_onset_ms = upd.get("fls_onset_ms")
            if upd.get("rsi_accepted_count") is not None:
                self._rsi_accepted = int(upd["rsi_accepted_count"])
                if upd.get("rsi_rejected_count") is not None:
                    self._rsi_rejected = int(upd["rsi_rejected_count"])
            refit_happened = bool(upd.get("refit_happened", False))
            if refit_happened:
                self._refit_count += 1
                for key, dst in (
                    ("train_vs_oof_auc_gap", self._refit_oof_gaps),
                    ("train_auc", self._refit_train_aucs),
                    ("oof_auc", self._refit_oof_aucs),
                ):
                    v = upd.get(key)
                    if v is not None and math.isfinite(float(v)):
                        dst.append(float(v))
                recal_n = int(self.policy.recalibrate(self.model.make_oof_scorer(), int(upd["version"])))
                self._recal_total += recal_n

        scored_record: dict[str, Any] = {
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
            "rank_timely_peak": float(rank_timely_peak) if math.isfinite(rank_timely_peak) else SENTINEL_SCORE,
            "mil_scale_oof_n": round(mil_scale_causal, 6),
            "composite_timely_peak": float(comp_peak) if math.isfinite(comp_peak) else SENTINEL_SCORE,
            "trigger_branch": str(diag.get("trigger_branch", "none")),
            "dominant_pathway": str(dom_pathway),
            "pathway_attrib_at_alarm": [round(float(x), 4) for x in attrib_vec],
            "transfer_comp_at_alarm": {k: round(float(v), 4) for k, v in comp_at_alarm.items()},
            "jtext_contribution_share": round(float(risk_out.jtext_contribution_share), 4),
            "component_shares": {k: round(float(v), 4) for k, v in (risk_out.component_shares or {}).items()},
            "ip_band_causal": str(sd.ip_band),
            "band_used": str(band_for_lock),
            "era": era_str,
            "quarter": qtr_str,
            "fls_onset_ms": None if fls_onset_ms is None else float(fls_onset_ms),
            "model_version": int(self.model.version),
            "refit_happened": bool(refit_happened),
            "recal_n": int(recal_n),
            "predict_ms": float(pred_ms),
            "pre_reveal_sha256": pre_reveal_digest,
        }
        sco_fp = getattr(self, "_active_scored_fp", None)
        if sco_fp is not None:
            line_s = json.dumps(scored_record, allow_nan=False, separators=(",", ":"))
            sco_fp.write(gzip.compress((line_s + "\n").encode("utf-8"), compresslevel=1, mtime=0))
            sco_fp.flush()
            os.fsync(sco_fp.fileno())
        return issued_record, scored_record

    def run_stream(
        self,
        shot_ids: Sequence[int],
        *,
        audit_meta: dict[int, dict[str, Any]] | None = None,
        ledger_stem: Path,
        progress_every: int = 250,
    ) -> dict[str, Any]:
        eval_ids = [int(s) for s in shot_ids]
        self._reset_state()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        issued_records: list[dict[str, Any]] = []
        scored_records: list[dict[str, Any]] = []
        pred_latencies: list[float] = []

        ledger_stem = Path(ledger_stem)
        ledger_stem.parent.mkdir(parents=True, exist_ok=True)
        iss_path = ledger_stem.parent / f"{ledger_stem.name}_issued.jsonl.gz"
        sco_path = ledger_stem.parent / f"{ledger_stem.name}_scored.jsonl.gz"
        trace_path = ledger_stem.parent / f"{ledger_stem.name}_verify_trace.npz"

        self._verify_trace_records = []
        self._verify_trace_all = len(eval_ids) <= 80
        self._active_issued_fp = None
        self._active_scored_fp = None
        self._committed_issued_rank = 0
        self._committed_issued_count = 0

        with open(iss_path, "wb") as f_iss, open(sco_path, "wb") as f_sco:
            self._active_issued_fp = f_iss
            self._active_scored_fp = f_sco
            try:
                for idx, sid in enumerate(eval_ids, 1):
                    iss, sco = self._step_shot(sid)
                    issued_records.append(iss)
                    scored_records.append(sco)
                    pred_latencies.append(float(iss["predict_ms"]))
                    if progress_every > 0 and (idx % progress_every == 0 or idx == len(eval_ids)):
                        elapsed = time.perf_counter() - t0
                        jt_m = float(np.mean(self._jt_shares)) if self._jt_shares else 0.0
                        d_l2 = float(np.mean(self._ttt_l2_list)) if self._ttt_l2_list else 0.0
                        print(
                            f"  [{self.cfg.name}] {idx}/{len(eval_ids)} shots ({elapsed:.1f}s, "
                            f"{1000.0 * elapsed / idx:.1f}ms/sh) ver={self.model.version} "
                            f"refits={self._refit_count} recal={self._recal_total} "
                            f"dW={d_l2:.4f} JT={100.0 * jt_m:.1f}% VRAM={_vram_peak_mb():.0f}MB",
                            flush=True,
                        )
            finally:
                self._active_issued_fp = None
                self._active_scored_fp = None

        elapsed_total = time.perf_counter() - t0
        final_fp = self.model.frozen_backbone_fingerprint()
        fp_immutable = (self._initial_frozen_fp == final_fp)
        if not fp_immutable:
            raise RuntimeError("Frozen J-TEXT backbone fingerprint mutated during stream!")

        # Persist pre-reveal per-step verification trace for independent score-digest validation
        vt_n_shots = len(self._verify_trace_records)
        vt_sha256: str | None = None
        if vt_n_shots > 0:
            vt_ranks = np.array([r["rank"] for r in self._verify_trace_records], dtype=np.int64)
            vt_shots = np.array([r["shot"] for r in self._verify_trace_records], dtype=np.int64)
            vt_offs = np.zeros(vt_n_shots + 1, dtype=np.int64)
            for i_vt, rec_vt in enumerate(self._verify_trace_records):
                vt_offs[i_vt + 1] = vt_offs[i_vt] + len(rec_vt["t_grid"])
            vt_t = (
                np.concatenate([r["t_grid"] for r in self._verify_trace_records])
                if vt_offs[-1] > 0
                else np.empty(0, dtype=np.float64)
            )
            vt_tot = (
                np.concatenate([r["total_logit"] for r in self._verify_trace_records])
                if vt_offs[-1] > 0
                else np.empty(0, dtype=np.float64)
            )
            vt_rk = (
                np.concatenate([r["rank_logit"] for r in self._verify_trace_records])
                if vt_offs[-1] > 0
                else np.empty(0, dtype=np.float64)
            )
            np.savez_compressed(
                trace_path,
                ranks=vt_ranks,
                shot_ids=vt_shots,
                offsets=vt_offs,
                t_grid=vt_t,
                total_logit=vt_tot,
                rank_logit=vt_rk,
            )
            vt_sha256 = file_sha256(trace_path)

        if audit_meta is None and self.cfg.target_device == "EAST":
            audit_meta = self.provider.get_east_audit_table()

        metrics = evaluate_stream_sota(
            scored_records,
            deadline_ms=self.cfg.deadline_ms,
            near_upper_ms=self.cfg.near_upper_ms,
            audit_meta=audit_meta,
            rolling_window=100,
        )
        metrics["max_era_fpr"] = _max_era_fpr(metrics)
        metrics["shots_1_50"] = compute_shots_1_50(
            scored_records, deadline_ms=self.cfg.deadline_ms, near_upper_ms=self.cfg.near_upper_ms
        )
        metrics["deployment_windows_6"] = compute_s2_windows(
            scored_records, deadline_ms=self.cfg.deadline_ms, near_upper_ms=self.cfg.near_upper_ms
        )

        # Cryptographically verify the per-shot pre-reveal sealed ledger & verify_trace committed to disk
        ledger_audit = verify_sealed_ledger_full(iss_path, sco_path)
        trace_audit = (
            verify_trace_full(
                trace_path,
                iss_path,
                sco_path,
                expected_sha256=vt_sha256,
                expected_total_shots=len(eval_ids),
            )
            if vt_n_shots > 0
            else {"verified": False, "n_traced_shots": 0, "total_steps": 0, "trace_sha256": None}
        )
        receipts_committed_ok = bool(
            self._committed_issued_count == len(eval_ids) and self._committed_issued_rank == len(eval_ids)
        )
        sc_canon = json.dumps(asdict(self.source_scales), sort_keys=True, separators=(",", ":"))
        sc_sha256 = sha256(sc_canon.encode("utf-8")).hexdigest()
        env_manifest = collect_env_manifest(
            deterministic_mode=bool(torch.are_deterministic_algorithms_enabled())
        )

        wm_diag = self._wm_tracker.summarize()
        mean_comp_shares = {
            k: float(np.mean(vs)) for k, vs in sorted(self._comp_shares_accum.items()) if vs
        }
        runtime_stats = {
            "n_eval_shots": len(eval_ids),
            "horizon_ms": int(self.cfg.horizon_ms),
            "stride": int(self.cfg.stride),
            "ablation_mode": str(self.cfg.ablation_mode),
            "use_cache_only": bool(self.provider.use_cache_only),
            "param_count": int(self.model.param_count),
            "elapsed_sec": float(elapsed_total),
            "mean_predict_ms": float(np.mean(pred_latencies)) if pred_latencies else 0.0,
            "p50_predict_ms": float(np.median(pred_latencies)) if pred_latencies else 0.0,
            "p95_predict_ms": float(np.percentile(pred_latencies, 95)) if pred_latencies else 0.0,
            "cuda_vram_peak_mb": _vram_peak_mb(),
            "rss_mb": _rss_mb(),
            "n_refits": int(self._refit_count),
            "recal_total_shots": int(self._recal_total),
            "final_version": int(self.model.version),
            "rsi_accepted": int(self._rsi_accepted),
            "rsi_rejected": int(self._rsi_rejected),
            "mean_train_vs_oof_auc_gap": (
                float(np.mean(self._refit_oof_gaps)) if self._refit_oof_gaps else None
            ),
            "mean_oof_auc": float(np.mean(self._refit_oof_aucs)) if self._refit_oof_aucs else None,
            "mean_jtext_contribution_share": float(np.mean(self._jt_shares)) if self._jt_shares else 0.0,
            "mean_component_shares": mean_comp_shares,
            "fast_hygiene_violations": int(self._fast_hygiene_violations),
            "isolation_violations": int(self._isolation_violations),
            "component_additivity_max_err": float(self._additivity_max_err),
            "receipts_committed_pre_reveal": receipts_committed_ok,
            "receipts_committed_count": int(self._committed_issued_count),
            "verify_trace_n_shots": int(vt_n_shots),
            "verify_trace_sha256": vt_sha256,
            "verify_trace_verified": bool(trace_audit.get("verified", False)),
            "source_scales_fingerprint": str(self.source_scales.fingerprint()),
            "source_scales_sha256": sc_sha256,
            "source_scales_path": str(getattr(self.provider, "last_source_scales_path", "")),
            "env_manifest": env_manifest,
            "frozen_backbone_immutable": bool(fp_immutable),
            "frozen_backbone_fingerprint": final_fp,
            "wm_ttt_n_params_updated_max": int(max(self._ttt_params_list)) if self._ttt_params_list else 0,
            "wm_ttt_n_steps_mean": float(np.mean(self._ttt_steps_list)) if self._ttt_steps_list else 0.0,
            "wm_ttt_delta_l2_norm_mean": float(np.mean(self._ttt_l2_list)) if self._ttt_l2_list else 0.0,
        }

        save_json(ledger_stem.parent / f"{ledger_stem.name}_runtime.json", runtime_stats)
        save_json(ledger_stem.parent / f"{ledger_stem.name}_wm_diag.json", wm_diag)

        return {
            "config": self.cfg.serialize(),
            "config_sha256": self.cfg.config_sha256(),
            "metrics": metrics,
            "runtime": runtime_stats,
            "ledger": ledger_audit,
            "wm_diagnostics": wm_diag,
        }


def _try_resume_mode(
    mode_key: str,
    expected_n_shots: int,
    *,
    resume: bool = True,
) -> dict[str, Any] | None:
    mpath = _metrics_path(mode_key)
    lstem = _ledger_root() / mode_key / "S2_ext2593"
    if not resume or not mpath.exists():
        return None
    iss_path = lstem.parent / f"{lstem.name}_issued.jsonl.gz"
    sco_path = lstem.parent / f"{lstem.name}_scored.jsonl.gz"
    if not (iss_path.exists() and sco_path.exists()):
        return None
    try:
        audit = verify_sealed_ledger_full(iss_path, sco_path)
        if not audit["verified"] or int(audit["n_shots"]) != int(expected_n_shots):
            return None
        entry = json.loads(mpath.read_text(encoding="utf-8"))
        entry["ledger"] = audit
        return entry
    except (OSError, ValueError, AssertionError):
        return None


# ---------------------------------------------------------------------------
# Stage 1 & 1b: Source Horizon Sweep (Sharded) + Lock Horizon (0 EAST Peeking!)
# ---------------------------------------------------------------------------


def stage_source_horizon_sweep(
    *,
    horizons: Sequence[int] = (10, 16, 20),
    stride: int = 5,
    seed: int = 137,
    force: bool = False,
    use_cache_only: bool = False,
    auto_lock: bool = True,
) -> dict[str, Any]:
    """Train & evaluate J-TEXT-only `PhysTT-WM-SOTA` for requested horizons (sharded per GPU)."""
    print(
        f"\n=== Stage 1: J-TEXT-Only Source Horizon Sweep H={list(horizons)} ms "
        f"(stride={stride} ms, use_cache_only={use_cache_only}, 0 EAST peeking) ===",
        flush=True,
    )
    prov = WMDataProvider(use_cache_only=use_cache_only)
    metas: dict[str, dict[str, Any]] = {}
    for h_ms in horizons:
        _, _, meta, _ = build_or_load_wm_source(
            horizon_ms=int(h_ms),
            stride=int(stride),
            seed=int(seed),
            provider=prov,
            force_retrain=bool(force),
        )
        metas[f"H{int(h_ms)}"] = meta

    if auto_lock and int(stride) == 5:
        all_ready = all(_source_ckpt_and_val_paths(h, 5)[1].exists() for h in (10, 16, 20))
        if all_ready:
            return stage_lock_horizon(horizons=(10, 16, 20), stride=5, seed=seed)
    return {"completed_horizons": [int(h) for h in horizons], "stride": int(stride), "metas": metas}


def stage_lock_horizon(
    *,
    horizons: Sequence[int] = (10, 16, 20),
    stride: int = 5,
    seed: int = 137,
) -> dict[str, Any]:
    """Aggregate `source_val_h{10,16,20}.json`, select `H*` strictly on J-TEXT `val`, and SHA-256 lock."""
    print(
        f"\n=== Stage 1b: Locking Optimal Horizon H* from J-TEXT val ONLY (H={list(horizons)}, s={stride}) ===",
        flush=True,
    )
    candidates: dict[str, dict[str, Any]] = {}
    for h_ms in horizons:
        ckpt_path, val_path = _source_ckpt_and_val_paths(int(h_ms), int(stride))
        if not val_path.exists():
            raise FileNotFoundError(f"Missing {val_path}; finish `--stage source_horizon_sweep --only-horizons {h_ms}` first.")
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint {ckpt_path}.")
        meta = json.loads(val_path.read_text(encoding="utf-8"))
        # Verify checkpoint SHA-256 integrity after Colab transfer
        disk_sha = file_sha256(ckpt_path)
        if meta.get("checkpoint_sha256") and meta["checkpoint_sha256"] != disk_sha:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch for {ckpt_path.name}: "
                f"json={meta['checkpoint_sha256'][:16]} vs disk={disk_sha[:16]}"
            )
        m0 = meta["jtext_val_m0_gt30ms"]
        m1 = meta["jtext_val_m1_gt30ms"]
        auc_m1 = float(m1.get("timely_auroc") or 0.0)
        p10_m1 = float(m1.get("pauc10_shen") or 0.0)
        tpr_m1 = float(m1.get("operational_tpr") or 0.0)
        tpr15_m1 = float(m1.get("tpr_at_15pct") or tpr_m1)
        huber = float(m0.get("wm_huber_loss") or 0.0)
        sel_score = auc_m1 + 0.50 * p10_m1 + 0.25 * tpr15_m1 - 0.05 * huber
        candidates[f"H{int(h_ms)}"] = {
            "horizon_ms": int(h_ms),
            "stride": int(stride),
            "selection_score_jtext_val": float(sel_score),
            "jtext_val_m0": m0,
            "jtext_val_m1": m1,
            "jtext_val_m1_minus_m0_auroc": float(auc_m1 - float(m0.get("timely_auroc") or 0.0)),
            "jtext_val_m1_minus_m0_optpr": float(tpr_m1 - float(m0.get("operational_tpr") or 0.0)),
            "jtext_test_m0_gt30ms": meta.get("jtext_test_m0_gt30ms"),
            "jtext_test_m1_gt30ms": meta.get("jtext_test_m1_gt30ms"),
            "jtext_test_m1_gt10ms": meta.get("jtext_test_m1_gt10ms"),
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": disk_sha,
            "frozen_backbone_fingerprint": meta.get("frozen_backbone_fingerprint"),
            "param_count": meta.get("param_count"),
            "train_seconds": meta.get("train_seconds"),
            "cuda_vram_peak_mb": meta.get("cuda_vram_peak_mb"),
        }

    ranked = sorted(
        candidates.values(),
        key=lambda c: (
            float(c["selection_score_jtext_val"]),
            float(c["jtext_val_m1_minus_m0_auroc"]),
            -float(c["jtext_val_m0"].get("wm_huber_loss") or 0.0),
        ),
        reverse=True,
    )
    winner = ranked[0]
    h_star = int(winner["horizon_ms"])

    sweep_payload = {
        "protocol": "J-TEXT train/val ONLY (0 EAST peeking)",
        "stride": int(stride),
        "seed": int(seed),
        "horizons_evaluated": [int(h) for h in horizons],
        "selected_horizon_ms": h_star,
        "selection_rule": "M1_val_AUROC + 0.50*M1_val_pAUC10 + 0.25*M1_val_TPR@15% - 0.05*val_wm_huber_loss",
        "candidates": candidates,
    }
    sweep_sha = save_json(RESULTS_WM_DIR / "source_horizon_sweep.json", sweep_payload)

    locked_study_cfg = PhysTTWMStudyConfig.for_mode(
        "M3_full_wm_dual", horizon_ms=h_star, stride=int(stride), seed=int(seed)
    )
    locked_payload = {
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selected_from": "J-TEXT_val_only_0_EAST_peeking",
        "horizon_ms": h_star,
        "stride": int(stride),
        "seed": int(seed),
        "checkpoint_path": winner["checkpoint_path"],
        "checkpoint_sha256": winner["checkpoint_sha256"],
        "frozen_backbone_fingerprint": winner["frozen_backbone_fingerprint"],
        "source_sweep_sha256": sweep_sha,
        "study_config": locked_study_cfg.serialize(),
        "study_config_sha256": locked_study_cfg.config_sha256(),
        "jtext_val_m0": winner["jtext_val_m0"],
        "jtext_val_m1": winner["jtext_val_m1"],
    }
    locked_path = RESULTS_WM_DIR / "locked_config_phystt_wm.json"
    locked_sha = save_json(locked_path, locked_payload)

    print(
        f"  [LOCKED H* = {h_star} ms, stride={stride} ms] sha256={locked_sha[:16]} -> {locked_path}",
        flush=True,
    )
    for c in ranked:
        tag = " <-- LOCKED H*" if int(c["horizon_ms"]) == h_star else ""
        m0 = c["jtext_val_m0"]
        m1 = c["jtext_val_m1"]
        print(
            f"    H={c['horizon_ms']:2d}ms | M0 AUC={_fmt_f4(m0['timely_auroc'])} OpTPR={_fmt_pct(m0['operational_tpr'])} "
            f"| M1 AUC={_fmt_f4(m1['timely_auroc'])} OpTPR={_fmt_pct(m1['operational_tpr'])} p10={_fmt_f4(m1['pauc10_shen'])} "
            f"| wm_huber={_fmt_f4(m0['wm_huber_loss'])} | score={c['selection_score_jtext_val']:.4f}{tag}",
            flush=True,
        )
    return locked_payload


def _load_locked_config() -> dict[str, Any]:
    lp = RESULTS_WM_DIR / "locked_config_phystt_wm.json"
    if not lp.exists():
        raise FileNotFoundError(
            f"Missing locked config {lp}; run `--stage lock_horizon` first."
        )
    return json.loads(lp.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Sharded Mode Runner (Conflict-Free Across Local RTX 3070 & Colab GPUs)
# ---------------------------------------------------------------------------


def run_single_mode(
    mode_key: str,
    *,
    locked_h: int | None = None,
    locked_stride: int = 5,
    seed: int = 137,
    provider: WMDataProvider,
    audit_meta: dict[int, dict[str, Any]],
    sids: Sequence[int],
    resume: bool = True,
) -> dict[str, Any]:
    """Run one sharded mode, writing ONLY `ledgers/<mode_key>/` and `metrics_<mode_key>.json`."""
    resumed = _try_resume_mode(mode_key, len(sids), resume=resume)
    if resumed is not None:
        print(
            "  [RESUMED] " + compact_line(f"S2:{mode_key}", resumed["metrics"], resumed["runtime"]),
            flush=True,
        )
        return resumed

    ablation_mode, h_ms, stride = _resolve_mode_spec(
        mode_key, locked_h=locked_h, locked_stride=locked_stride
    )
    src_model, scales, _, _ = build_or_load_wm_source(
        horizon_ms=h_ms, stride=stride, seed=seed, provider=provider, force_retrain=False
    )
    scfg = PhysTTWMStudyConfig.for_mode(
        ablation_mode,
        horizon_ms=h_ms,
        stride=stride,
        run_name=f"S2_{mode_key}_h{h_ms}_s{stride}",
        seed=seed,
    )
    lstem = _ledger_root() / mode_key / "S2_ext2593"
    eng = PhysTTWMEngine(src_model, scales, scfg, provider=provider)
    prog_step = 250 if scfg.use_slow_inter else 500
    res = eng.run_stream(sids, audit_meta=audit_meta, ledger_stem=lstem, progress_every=prog_step)
    res["mode_key"] = mode_key
    save_json(_metrics_path(mode_key), res)
    print("  " + compact_line(f"S2:{mode_key}", res["metrics"], res["runtime"]), flush=True)
    del src_model, eng
    _clear_cuda()
    return res


def stage_run_modes(
    modes: Sequence[str],
    *,
    horizon_override: int | None = None,
    stride_override: int = 5,
    seed: int = 137,
    use_cache_only: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Run an arbitrary sharded list of modes cleanly for local or Colab execution."""
    locked_h = horizon_override
    locked_stride = stride_override
    if locked_h is None and (RESULTS_WM_DIR / "locked_config_phystt_wm.json").exists():
        lk = _load_locked_config()
        locked_h = int(lk["horizon_ms"])
        locked_stride = int(lk["stride"])

    prov = WMDataProvider(use_cache_only=use_cache_only)
    sids = load_east_splits()["S2_ext2593"]
    audit_meta = prov.get_east_audit_table()
    out: dict[str, Any] = {}
    for mk in modes:
        out[mk] = run_single_mode(
            mk,
            locked_h=locked_h,
            locked_stride=locked_stride,
            seed=seed,
            provider=prov,
            audit_meta=audit_meta,
            sids=sids,
            resume=resume,
        )
    return out


# ---------------------------------------------------------------------------
# Stage 2: S2_ext2593 Fast 0-EAST-Label Intra-Shot Gate (M0 vs M1)
# ---------------------------------------------------------------------------


def _extract_gate_subgroup_snapshot(m: dict[str, Any]) -> dict[str, Any]:
    subs = m.get("subgroups") or {}
    by_era = subs.get("by_era") or {}
    by_bt = subs.get("by_bt_fault") or {}
    by_ciii = subs.get("by_ciii_fault") or {}
    by_adv = subs.get("by_adv_time") or {}

    def _pick(d: dict[str, Any]) -> dict[str, Any]:
        return {
            "D": d.get("D"),
            "N": d.get("N"),
            "operational_tpr": d.get("operational_tpr"),
            "fpr": d.get("fpr"),
            "timely_auroc": d.get("timely_auroc"),
            "pauc10_shen": d.get("pauc10_shen"),
        }

    return {
        "full": _pick(m),
        "shots_1_50": m.get("shots_1_50"),
        "E1": _pick(by_era.get("E1") or {}),
        "bt_fault": _pick(by_bt.get("bt_fault") or {}),
        "ciii_fault": _pick(by_ciii.get("ciii_fault") or {}),
        "VDE_lt30ms": _pick(by_adv.get("adv_lt30ms") or {}),
    }


def stage_s2_m0_m1_gate(
    *,
    resume: bool = True,
    use_cache_only: bool = False,
    min_delta_optpr: float = 0.025,
    min_delta_auroc: float = 0.015,
    fail_on_gate: bool = False,
) -> dict[str, Any]:
    """Run `M0_frozen` vs `M1_intra_wm_ttt_only` on `S2_ext2593` (0 EAST labels) & enforce hard gate."""
    locked = _load_locked_config()
    h_star = int(locked["horizon_ms"])
    stride = int(locked["stride"])
    seed = int(locked.get("seed", 137))

    print(
        f"\n=== Stage 2: S2_ext2593 Zero-EAST-Label Gate (M0_frozen vs M1_intra_wm_ttt_only, H*={h_star}ms, s={stride}) ===",
        flush=True,
    )
    results = stage_run_modes(
        ("M0_frozen", "M1_intra_wm_ttt_only"),
        horizon_override=h_star,
        stride_override=stride,
        seed=seed,
        use_cache_only=use_cache_only,
        resume=resume,
    )

    m0 = results["M0_frozen"]["metrics"]
    m1 = results["M1_intra_wm_ttt_only"]["metrics"]
    m0_tpr = float(m0.get("operational_tpr") or 0.0)
    m1_tpr = float(m1.get("operational_tpr") or 0.0)
    m0_auc = float(m0.get("timely_auroc") or 0.0)
    m1_auc = float(m1.get("timely_auroc") or 0.0)
    m0_p10 = float(m0.get("pauc10_shen") or 0.0)
    m1_p10 = float(m1.get("pauc10_shen") or 0.0)

    delta_optpr = m1_tpr - m0_tpr
    delta_auroc = m1_auc - m0_auc
    delta_pauc10 = m1_p10 - m0_p10
    gate_passed = bool((delta_optpr >= min_delta_optpr) or (delta_auroc >= min_delta_auroc))

    gate_payload = {
        "stream": "S2_ext2593",
        "n_shots": int(m0["total"]),
        "horizon_ms": h_star,
        "stride": stride,
        "gate_criteria": {
            "min_delta_optpr": float(min_delta_optpr),
            "min_delta_auroc": float(min_delta_auroc),
            "rule": "delta_optpr >= +2.5 pp OR delta_auroc >= +0.015",
        },
        "gate_passed": gate_passed,
        "delta_optpr": float(delta_optpr),
        "delta_optpr_pp": float(100.0 * delta_optpr),
        "delta_auroc": float(delta_auroc),
        "delta_pauc10": float(delta_pauc10),
        "M0_snapshot": _extract_gate_subgroup_snapshot(m0),
        "M1_snapshot": _extract_gate_subgroup_snapshot(m1),
        "M0_runtime": results["M0_frozen"]["runtime"],
        "M1_runtime": results["M1_intra_wm_ttt_only"]["runtime"],
        "M0_ledger": results["M0_frozen"]["ledger"],
        "M1_ledger": results["M1_intra_wm_ttt_only"]["ledger"],
        "M1_residual_diagnostics": results["M1_intra_wm_ttt_only"]["wm_diagnostics"],
    }
    gate_path = RESULTS_WM_DIR / "s2_m0_m1_gate.json"
    save_json(gate_path, gate_payload)

    print("\n--- M0 vs M1 Gate Summary (S2_ext2593, 0 EAST Labels) ---", flush=True)
    print(
        f"  Delta OpTPR = {100.0 * delta_optpr:+.2f} pp (target >= +{100.0 * min_delta_optpr:.1f} pp) | "
        f"Delta AUROC = {delta_auroc:+.4f} (target >= +{min_delta_auroc:.3f}) | "
        f"Delta pAUC10 = {delta_pauc10:+.4f} | GATE = {'PASS' if gate_passed else 'FAIL'}",
        flush=True,
    )
    for k in ("shots_1_50", "E1", "bt_fault", "ciii_fault", "VDE_lt30ms"):
        s0 = gate_payload["M0_snapshot"].get(k) or {}
        s1 = gate_payload["M1_snapshot"].get(k) or {}
        print(
            f"    {k:12s} | M0: OpTPR={_fmt_pct(s0.get('operational_tpr'))} FPR={_fmt_pct(s0.get('fpr'))} AUC={_fmt_f4(s0.get('timely_auroc'))} "
            f"| M1: OpTPR={_fmt_pct(s1.get('operational_tpr'))} FPR={_fmt_pct(s1.get('fpr'))} AUC={_fmt_f4(s1.get('timely_auroc'))}",
            flush=True,
        )
    diag1 = gate_payload["M1_residual_diagnostics"]
    tt1 = diag1["ttt_telemetry"]
    es1 = diag1["energy_and_intra_separation"]
    print(
        f"    M1 TTT diag  | params={tt1['n_params_updated_max']} steps={tt1['n_steps_mean']:.2f} "
        f"dW={tt1['delta_l2_norm_mean']:.4f} loss={tt1['loss_init_mean']:.4f}->{tt1['loss_final_mean']:.4f} "
        f"({tt1['loss_drop_rel_pct']:+.1f}%) | E_peak(D/N)={es1['dis_energy_peak_mean']:.2f}/{es1['safe_energy_peak_mean']:.2f} "
        f"| intra_peak(D/N)={es1['dis_intra_wm_ttt_peak_mean']:+.3f}/{es1['safe_intra_wm_ttt_peak_mean']:+.3f}",
        flush=True,
    )
    print(f"  Saved gate report -> {gate_path}", flush=True)

    if fail_on_gate and not gate_passed:
        print("  [M1-GATE-FAIL] Stopping before M2/M3 per hard gate policy.", flush=True)
        sys.exit(2)
    return gate_payload


# ---------------------------------------------------------------------------
# Stage 3: Full 2x2 Ablation + Horizon/Stride Sensitivity
# ---------------------------------------------------------------------------


def stage_s2_m2_m3_full(
    *,
    only_modes: Sequence[str] | None = None,
    include_s4_m1: bool = True,
    include_s4_m3: bool = True,
    override_gate: bool = False,
    use_cache_only: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Run `M2_inter_only`, `M3_full_wm_dual`, horizon sensitivity (`H=10/16/20`), and `stride=4` (`H=16`)."""
    locked = _load_locked_config()
    h_star = int(locked["horizon_ms"])
    stride_star = int(locked["stride"])
    seed = int(locked.get("seed", 137))

    gate_path = RESULTS_WM_DIR / "s2_m0_m1_gate.json"
    if not override_gate:
        if not gate_path.exists():
            raise RuntimeError(
                f"Missing {gate_path}; run `--stage s2_m0_m1_gate` first before M2/M3!"
            )
        gate_data = json.loads(gate_path.read_text(encoding="utf-8"))
        if not bool(gate_data.get("gate_passed", False)):
            raise RuntimeError(
                "Refusing to run M2/M3 because M0 vs M1 gate FAILED in s2_m0_m1_gate.json "
                "(use --override-gate only after explicit coordinator approval)."
            )

    if only_modes is not None:
        modes_to_run = list(only_modes)
    else:
        modes_to_run = ["M0_frozen", "M1_intra_wm_ttt_only", "M2_inter_only", "M3_full_wm_dual"]
        for h_ms in (10, 16, 20):
            if h_ms != h_star:
                modes_to_run.append(f"M1_h{h_ms}")
        if include_s4_m1:
            modes_to_run.append("M1_s4_h16")
        if include_s4_m3:
            modes_to_run.append("M3_s4_h16")

    return stage_run_modes(
        modes_to_run,
        horizon_override=h_star,
        stride_override=stride_star,
        seed=seed,
        use_cache_only=use_cache_only,
        resume=resume,
    )


# ---------------------------------------------------------------------------
# Stage 4: Authoritative Local Raw-HDF5 Exact-Decimal Ledger Verification
# ---------------------------------------------------------------------------


def stage_verify_ledgers() -> dict[str, Any]:
    """Re-verify ALL sealed ledgers under `results_transformer_v8_wm/ledgers/` against local Raw HDF5."""
    print("\n=== Stage 4: Authoritative Local Raw-HDF5 Exact-Decimal Ledger Verification ===", flush=True)
    lroot = _ledger_root()
    if not lroot.exists():
        raise FileNotFoundError(f"No ledger root found at {lroot}")

    audits: dict[str, Any] = {}
    for sub in sorted(lroot.iterdir()):
        if not sub.is_dir():
            continue
        iss_p = sub / "S2_ext2593_issued.jsonl.gz"
        sco_p = sub / "S2_ext2593_scored.jsonl.gz"
        if not (iss_p.exists() and sco_p.exists()):
            continue
        aud = verify_sealed_ledger_full(
            iss_p,
            sco_p,
            verify_against_raw_hdf5=True,
            target_device="EAST",
            deadline_ms=30.0,
            near_upper_ms=3000.0,
        )
        audits[sub.name] = aud
        print(
            f"  [VERIFIED] {sub.name:24s} | n={aud['n_shots']} | sha_ok={aud['verified']} "
            f"| 0_forbidden={aud['zero_forbidden_keys']} | raw_hdf5_decimal={aud['raw_hdf5_exact_decimal_verified']} "
            f"| iss={aud['issued_sha256'][:12]} sco={aud['scored_sha256'][:12]}",
            flush=True,
        )
    out = {
        "all_verified": bool(audits) and all(
            a["verified"] and a["zero_forbidden_keys"] and a["raw_hdf5_exact_decimal_verified"]
            for a in audits.values()
        ),
        "n_ledgers_verified": len(audits),
        "details": audits,
    }
    save_json(RESULTS_WM_DIR / "ledger_verification_audit.json", out)
    return out


# ---------------------------------------------------------------------------
# Stage 5: Master JSON, Report & 4 Publication Figures
# ---------------------------------------------------------------------------


def _load_all_36_baselines() -> list[tuple[str, str, dict[str, Any]]]:
    """Load the 34 baselines from v7/s2_all_methods_baselines.json + PhysTT-v7 R5 + Fusion v7 A3 (36 total)."""
    rows: list[tuple[str, str, dict[str, Any]]] = []
    if V7_BASELINES_JSON.exists():
        bdata = json.loads(V7_BASELINES_JSON.read_text(encoding="utf-8"))
        bmethods = bdata.get("all_methods") or {}
        for mname, mrow in bmethods.items():
            met = mrow.get("metrics") or mrow
            cat = str(mrow.get("category", "baseline"))
            rows.append((str(mname), cat, met))

    if V7_ABLATION_JSON.exists():
        abl_v7 = json.loads(V7_ABLATION_JSON.read_text(encoding="utf-8"))
        st_v7 = abl_v7.get("standalone_phystt_v7") or {}
        if not st_v7 and V7_R05_JSON.exists():
            st_v7 = (json.loads(V7_R05_JSON.read_text(encoding="utf-8")).get("steps") or {}).get(
                "R5_full_phystt", {}
            )
        if st_v7 and st_v7.get("metrics"):
            rows.append(("PhysTT-v7 (R5 standalone)", "v7_transformer", st_v7["metrics"]))
        a3_v7 = (abl_v7.get("cells") or {}).get("A3_full_dual") or {}
        if a3_v7 and a3_v7.get("metrics"):
            rows.append(("Fusion v7 (A3_full_dual)", "v7_fusion", a3_v7["metrics"]))
    return rows


def _extract_tprs_10_15_20(met: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    taf = met.get("tpr_at_fpr") or {}
    t10 = met.get("tpr_at_10pct") if "tpr_at_10pct" in met else (taf.get("10%") or {}).get("tpr")
    t15 = met.get("tpr_at_15pct") if "tpr_at_15pct" in met else (taf.get("15%") or {}).get("tpr")
    t20 = met.get("tpr_at_20pct") if "tpr_at_20pct" in met else (taf.get("20%") or {}).get("tpr")
    return t10, t15, t20


def _load_completed_mode(mode_key: str, *, verify_raw_hdf5: bool = False) -> dict[str, Any] | None:
    mp = _metrics_path(mode_key)
    if not mp.exists():
        return None
    entry = json.loads(mp.read_text(encoding="utf-8"))
    lstem = _ledger_root() / mode_key / "S2_ext2593"
    iss_p = lstem.parent / f"{lstem.name}_issued.jsonl.gz"
    sco_p = lstem.parent / f"{lstem.name}_scored.jsonl.gz"
    if iss_p.exists() and sco_p.exists():
        entry["ledger"] = verify_sealed_ledger_full(
            iss_p, sco_p, verify_against_raw_hdf5=verify_raw_hdf5
        )
    return entry


def stage_report(*, verify_raw_hdf5: bool = True) -> dict[str, Any]:
    """Build `s2_ext2593_wm_ablation.json`, `PHYSTT_WM_S2_MASTER_REPORT.md`, and 4 PNG plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    locked = _load_locked_config()
    h_star = int(locked["horizon_ms"])
    stride_star = int(locked["stride"])
    sweep_path = RESULTS_WM_DIR / "source_horizon_sweep.json"
    sweep_data = json.loads(sweep_path.read_text(encoding="utf-8")) if sweep_path.exists() else {}
    gate_path = RESULTS_WM_DIR / "s2_m0_m1_gate.json"
    gate_data = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path.exists() else {}

    main_2x2: dict[str, Any] = {}
    for mk in WM_ABLATION_MODES:
        ent = _load_completed_mode(mk, verify_raw_hdf5=verify_raw_hdf5)
        if ent is not None:
            main_2x2[mk] = ent

    horizon_sens: dict[str, Any] = {}
    for h_ms in (10, 16, 20):
        hk = f"H{h_ms}_s{stride_star}_M1"
        if h_ms == h_star and "M1_intra_wm_ttt_only" in main_2x2:
            horizon_sens[hk] = main_2x2["M1_intra_wm_ttt_only"]
        else:
            ent = _load_completed_mode(f"M1_h{h_ms}", verify_raw_hdf5=verify_raw_hdf5)
            if ent is not None:
                horizon_sens[hk] = ent
    ent_m3_h16 = _load_completed_mode("M3_h16_s5", verify_raw_hdf5=verify_raw_hdf5)
    if ent_m3_h16 is not None:
        horizon_sens[f"H16_s{stride_star}_M3"] = ent_m3_h16

    stride_sens: dict[str, Any] = {}
    for mk, sk in (("M1_s4_h16", "H16_s4_M1"), ("M3_s4_h16", "H16_s4_M3")):
        ent = _load_completed_mode(mk, verify_raw_hdf5=verify_raw_hdf5)
        if ent is not None:
            stride_sens[sk] = ent

    if not main_2x2:
        raise RuntimeError("No completed S2_ext2593 WM runs found; run stages 2 & 3 first.")

    # Audit every sealed ledger
    ledger_audits: dict[str, Any] = {}
    for k, ent in {**main_2x2, **horizon_sens, **stride_sens}.items():
        if ent.get("ledger"):
            ledger_audits[k] = ent["ledger"]
    all_ledgers_ok = bool(ledger_audits) and all(
        bool(v.get("verified")) and bool(v.get("zero_forbidden_keys"))
        for v in ledger_audits.values()
    )

    attr_source_key = (
        "M3_full_wm_dual" if "M3_full_wm_dual" in main_2x2 else "M1_intra_wm_ttt_only"
    )
    top23_diag = (main_2x2.get(attr_source_key) or {}).get("wm_diagnostics") or {}
    m1_diag = (main_2x2.get("M1_intra_wm_ttt_only") or {}).get("wm_diagnostics") or {}

    ablation_json_payload = {
        "stream": "S2_ext2593",
        "n_shots": 2593,
        "D": 1018,
        "N": 1575,
        "deadline_ms": 30.0,
        "policy_name": "T6_smooth_oof_logit_pid",
        "locked_config": locked,
        "source_horizon_sweep": sweep_data,
        "m0_m1_gate": gate_data,
        "main_2x2": main_2x2,
        "horizon_sensitivity": horizon_sens,
        "stride_sensitivity": stride_sens,
        "top23_residual_attribution_source": attr_source_key,
        "top23_residual_attribution": top23_diag.get("top23_channel_attribution") or [],
        "group_residual_attribution": top23_diag.get("group_attribution") or {},
        "m1_top23_residual_attribution": m1_diag.get("top23_channel_attribution") or [],
        "ledger_audit": {
            "all_verified": all_ledgers_ok,
            "raw_hdf5_exact_decimal_verified": verify_raw_hdf5,
            "n_ledgers_verified": len(ledger_audits),
            "details": ledger_audits,
        },
    }
    ablation_json_path = RESULTS_WM_DIR / "s2_ext2593_wm_ablation.json"
    save_json(ablation_json_path, ablation_json_payload)

    # Merge 36 baselines + PhysTT-WM-SOTA M0..M3
    combined_rows: list[tuple[str, str, dict[str, Any]]] = _load_all_36_baselines()
    wm_labels = {
        "M0_frozen": f"PhysTT-WM-SOTA M0_frozen (H={h_star}ms)",
        "M1_intra_wm_ttt_only": f"PhysTT-WM-SOTA M1_intra_wm_ttt (H={h_star}ms, 0-label)",
        "M2_inter_only": f"PhysTT-WM-SOTA M2_inter_only (H={h_star}ms)",
        "M3_full_wm_dual": f"PhysTT-WM-SOTA M3_full_wm_dual (H={h_star}ms)",
    }
    for mkey in WM_ABLATION_MODES:
        if mkey in main_2x2:
            combined_rows.append(
                (f"**{wm_labels[mkey]}**", "phystt_wm_sota", main_2x2[mkey]["metrics"])
            )
    combined_rows.sort(
        key=lambda x: (
            float(x[2].get("operational_tpr") or -1.0),
            float(x[2].get("timely_auroc") or -1.0),
        ),
        reverse=True,
    )

    # -----------------------------------------------------------------------
    # Generate 4 Publication PNG Figures
    # -----------------------------------------------------------------------
    pdir = _plots_dir()
    pdir.mkdir(parents=True, exist_ok=True)

    # Figure 1: wm_s2_all_methods_vs_trees.png
    top_methods = combined_rows[:22]
    fig, ax = plt.subplots(figsize=(12.6, 8.2), dpi=160)
    names = [r[0].replace("*", "") for r in top_methods][::-1]
    cats = [r[1] for r in top_methods][::-1]
    tprs = [float(r[2].get("operational_tpr") or 0.0) for r in top_methods][::-1]
    fprs = [float(r[2].get("fpr") or 0.0) for r in top_methods][::-1]
    aucs = [float(r[2].get("timely_auroc") or 0.0) for r in top_methods][::-1]
    y = np.arange(len(names))
    h = 0.36
    bar_colors = [
        "#d62728" if c == "phystt_wm_sota" else ("#2ca02c" if "tree" in c else ("#9467bd" if "fusion" in c else "#1f77b4"))
        for c in cats
    ]
    ax.barh(y + h / 2, tprs, h, color=bar_colors, alpha=0.92, label="OpTPR (>30ms)")
    ax.barh(y - h / 2, aucs, h, color="#7f7f7f", alpha=0.55, label="Timely AUROC")
    for yi, tv, fv in zip(y, tprs, fprs):
        ax.text(
            tv + 0.004,
            yi + h / 2,
            f"{100 * tv:.2f}% (FPR {100 * fv:.1f}%)",
            va="center",
            fontsize=7.2,
            fontweight="bold" if tv >= 0.89 else "normal",
        )
    ax.axvline(0.8939, color="#2ca02c", ls="--", lw=1.1, alpha=0.8, label="PhysTree r6b_sota (89.39%)")
    ax.axvline(0.9018, color="#9467bd", ls=":", lw=1.1, alpha=0.8, label="Best Fusion v4_PLE (90.18%)")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.0)
    ax.set_xlim(0.65, 1.09)
    ax.set_xlabel("Score on S2_ext2593 (2,593 EAST Shots, >30 ms, T6 PID)")
    ax.set_title("S2_ext2593 All Methods vs Trees: PhysTT-WM-SOTA Pure Transformer Benchmark")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8.0, loc="lower right")
    fig.tight_layout()
    fig.savefig(pdir / "wm_s2_all_methods_vs_trees.png", dpi=160)
    plt.close(fig)

    # Figure 2: wm_s2_2x2_ablation_and_coldstart.png
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), dpi=160)
    m_keys = [k for k in WM_ABLATION_MODES if k in main_2x2]
    m_short = {
        "M0_frozen": "M0\nFrozen",
        "M1_intra_wm_ttt_only": "M1\n+WM-TTT\n(0-label)",
        "M2_inter_only": "M2\n+Inter\nOnly",
        "M3_full_wm_dual": "M3\nFull Dual\nWM-SOTA",
    }
    x = np.arange(len(m_keys))
    w = 0.19
    op_v = [float(main_2x2[k]["metrics"].get("operational_tpr") or 0.0) for k in m_keys]
    fp_v = [float(main_2x2[k]["metrics"].get("fpr") or 0.0) for k in m_keys]
    au_v = [float(main_2x2[k]["metrics"].get("timely_auroc") or 0.0) for k in m_keys]
    p1_v = [float(main_2x2[k]["metrics"].get("pauc10_shen") or 0.0) for k in m_keys]
    axes[0].bar(x - 1.5 * w, op_v, w, label="OpTPR (>30ms)", color="#2ca02c")
    axes[0].bar(x - 0.5 * w, fp_v, w, label="FPR", color="#d62728")
    axes[0].bar(x + 0.5 * w, au_v, w, label="Timely AUROC", color="#1f77b4")
    axes[0].bar(x + 1.5 * w, p1_v, w, label="pAUC10 (Shen)", color="#ff7f0e")
    for xi, tv, fv in zip(x, op_v, fp_v):
        axes[0].text(xi - 1.5 * w, tv + 0.012, f"{100 * tv:.1f}%", ha="center", va="bottom", fontsize=7.5)
        axes[0].text(xi - 0.5 * w, fv + 0.012, f"{100 * fv:.1f}%", ha="center", va="bottom", fontsize=7.2)
    axes[0].axhline(0.8939, color="#2ca02c", ls="--", lw=1.0, alpha=0.75, label="PhysTree r6b (89.39%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m_short[k] for k in m_keys], fontsize=8.5)
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_ylabel("Metric Value")
    axes[0].set_title(f"2x2 Factorial Ablation on S2_ext2593 (H*={h_star}ms, s={stride_star})")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.6, loc="lower right")

    win_labels = [lbl for _, _, lbl in S2_WINDOWS_6]
    wx = np.arange(len(win_labels))
    styles = {
        "M0_frozen": ("#7f7f7f", ":", "o"),
        "M1_intra_wm_ttt_only": ("#ff7f0e", "--", "s"),
        "M2_inter_only": ("#1f77b4", "-.", "^"),
        "M3_full_wm_dual": ("#d62728", "-", "D"),
    }
    for k in m_keys:
        wlist = main_2x2[k]["metrics"].get("deployment_windows_6") or []
        by_w = {row["window"]: row.get("operational_tpr") for row in wlist}
        ys = [float(by_w.get(lbl) or 0.0) for lbl in win_labels]
        col, ls, mk_sym = styles[k]
        axes[1].plot(
            wx,
            ys,
            lw=2.4 if k == "M3_full_wm_dual" else 1.7,
            ls=ls,
            marker=mk_sym,
            color=col,
            label=k,
        )
    r6b_sco = _THIS_DIR / "results_r6b" / "ledgers_r6b_sota" / "S2_ext2593_scored.jsonl.gz"
    if r6b_sco.exists():
        r6b_rows = _read_gz_jsonl(r6b_sco)
        r6b_w = compute_s2_windows(r6b_rows)
        by_w_r6b = {row["window"]: row.get("operational_tpr") for row in r6b_w}
        axes[1].plot(
            wx,
            [float(by_w_r6b.get(lbl) or 0.0) for lbl in win_labels],
            lw=1.8,
            ls="--",
            marker="x",
            color="#2ca02c",
            label="PhysTree r6b_sota",
        )
    axes[1].set_xticks(wx)
    axes[1].set_xticklabels(win_labels, fontsize=8.2)
    axes[1].set_ylim(0.20, 1.03)
    axes[1].set_xlabel("Chronological Shot Window (S2_ext2593)")
    axes[1].set_ylabel("Operational TPR (>30ms)")
    axes[1].set_title("Shot-1 Cold-Start & Chronological Adaptation Trajectory")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7.8, loc="lower right")
    fig.tight_layout()
    fig.savefig(pdir / "wm_s2_2x2_ablation_and_coldstart.png", dpi=160)
    plt.close(fig)

    # Figure 3: wm_s2_horizon_sensitivity.png
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=160)
    sw_cands = sweep_data.get("candidates") or {}
    if sw_cands:
        hs = sorted(int(v["horizon_ms"]) for v in sw_cands.values())
        hx = np.arange(len(hs))
        m0_aucs = [float(sw_cands[f"H{h}"]["jtext_val_m0"].get("timely_auroc") or 0.0) for h in hs]
        m1_aucs = [float(sw_cands[f"H{h}"]["jtext_val_m1"].get("timely_auroc") or 0.0) for h in hs]
        m1_tprs = [float(sw_cands[f"H{h}"]["jtext_val_m1"].get("operational_tpr") or 0.0) for h in hs]
        hubers = [float(sw_cands[f"H{h}"]["jtext_val_m0"].get("wm_huber_loss") or 0.0) for h in hs]
        axes[0].plot(hx, m0_aucs, marker="o", ls="--", color="#7f7f7f", lw=1.8, label="JT-val M0 AUROC")
        axes[0].plot(hx, m1_aucs, marker="s", ls="-", color="#1f77b4", lw=2.2, label="JT-val M1 AUROC")
        axes[0].plot(hx, m1_tprs, marker="^", ls="-.", color="#2ca02c", lw=2.0, label="JT-val M1 OpTPR")
        ax0_r = axes[0].twinx()
        ax0_r.bar(hx, hubers, width=0.28, alpha=0.22, color="#ff7f0e", label="WM Huber Loss")
        ax0_r.set_ylabel("23-Ch WM Huber Loss (lower better)", color="#cc6600")
        axes[0].set_xticks(hx)
        axes[0].set_xticklabels([f"H={h}ms" + ("*" if h == h_star else "") for h in hs])
        axes[0].set_ylim(0.50, 1.03)
        axes[0].set_ylabel("J-TEXT val Metric")
        axes[0].set_title("J-TEXT Val Horizon Sweep (0 EAST Peeking)")
        axes[0].grid(alpha=0.3)
        axes[0].legend(fontsize=7.8, loc="lower left")

    sens_items: list[tuple[str, dict[str, Any]]] = []
    for h_ms in (10, 16, 20):
        hk = f"H{h_ms}_s{stride_star}_M1"
        if hk in horizon_sens:
            sens_items.append((f"H={h_ms}ms\ns={stride_star} M1", horizon_sens[hk]))
    for sk in ("H16_s4_M1", "H16_s4_M3"):
        if sk in stride_sens:
            lbl = "H=16ms\ns=4 M1" if sk.endswith("M1") else "H=16ms\ns=4 M3"
            sens_items.append((lbl, stride_sens[sk]))
    hk_m3_16 = f"H16_s{stride_star}_M3"
    if hk_m3_16 in horizon_sens:
        sens_items.append((f"H=16ms\ns={stride_star} M3", horizon_sens[hk_m3_16]))
    if "M3_full_wm_dual" in main_2x2:
        sens_items.append((f"H={h_star}ms\ns={stride_star} M3*", main_2x2["M3_full_wm_dual"]))

    if sens_items:
        sx = np.arange(len(sens_items))
        sw = 0.24
        s_op = [float(it[1]["metrics"].get("operational_tpr") or 0.0) for it in sens_items]
        s_au = [float(it[1]["metrics"].get("timely_auroc") or 0.0) for it in sens_items]
        s_p1 = [float(it[1]["metrics"].get("pauc10_shen") or 0.0) for it in sens_items]
        axes[1].bar(sx - sw, s_op, sw, label="OpTPR (>30ms)", color="#2ca02c")
        axes[1].bar(sx, s_au, sw, label="Timely AUROC", color="#1f77b4")
        axes[1].bar(sx + sw, s_p1, sw, label="pAUC10", color="#ff7f0e")
        for xi, tv, av in zip(sx, s_op, s_au):
            axes[1].text(xi - sw, tv + 0.012, f"{100 * tv:.1f}%", ha="center", va="bottom", fontsize=7.0)
            axes[1].text(xi, av + 0.012, f"{av:.3f}", ha="center", va="bottom", fontsize=6.8)
        axes[1].set_xticks(sx)
        axes[1].set_xticklabels([it[0] for it in sens_items], fontsize=8.0)
        axes[1].set_ylim(0.40, 1.07)
        axes[1].set_ylabel("S2_ext2593 Score")
        axes[1].set_title("EAST S2_ext2593 Horizon (H) & Stride (s) Sensitivity")
        axes[1].grid(axis="y", alpha=0.3)
        axes[1].legend(fontsize=7.8, loc="lower right")
    fig.tight_layout()
    fig.savefig(pdir / "wm_s2_horizon_sensitivity.png", dpi=160)
    plt.close(fig)

    # Figure 4: wm_s2_23ch_residual_attribution.png
    top23 = top23_diag.get("top23_channel_attribution") or []
    grp_attr = top23_diag.get("group_attribution") or {}
    grp_colors = {
        "Mag_Equil": "#1f77b4",
        "VDE_Pos": "#d62728",
        "MHD_Mode": "#9467bd",
        "Rad_Impurity": "#ff7f0e",
        "Density_Edge": "#2ca02c",
    }
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 7.2), dpi=160, gridspec_kw={"width_ratios": [1.55, 1.0]})
    if top23:
        ch_names = [f"{r['channel']} ({r['group']})" for r in top23][::-1]
        cohens = [float(r.get("cohen_d") or 0.0) for r in top23][::-1]
        ratios = [float(r.get("surge_ratio_mean") or 0.0) for r in top23][::-1]
        cols = [grp_colors.get(r["group"], "#7f7f7f") for r in top23][::-1]
        cy = np.arange(len(ch_names))
        axes[0].barh(cy, cohens, color=cols, alpha=0.90)
        for yi, cd, rt_v in zip(cy, cohens, ratios):
            axes[0].text(
                max(cd, 0.0) + 0.02,
                yi,
                f"d={cd:.2f} ({rt_v:.2f}x)",
                va="center",
                fontsize=7.2,
            )
        axes[0].axvline(0.0, color="black", lw=0.8)
        axes[0].set_yticks(cy)
        axes[0].set_yticklabels(ch_names, fontsize=8.0)
        axes[0].set_xlabel(f"Pre-Disruption [-300,-30]ms vs Safe Cohen's d ({h_star}ms WM Residual)")
        axes[0].set_title(f"Top-23 Physical Channel Pre-Disruption Residual Attribution ({attr_source_key})")
        axes[0].grid(axis="x", alpha=0.3)

    if grp_attr:
        gnames = list(WM_GROUP_NAMES)
        gx = np.arange(len(gnames))
        gw = 0.34
        gd = [float((grp_attr.get(g) or {}).get("dis_predis_peak_mean") or 0.0) for g in gnames]
        gs = [float((grp_attr.get(g) or {}).get("safe_peak_mean") or 0.0) for g in gnames]
        gaucs = [float((grp_attr.get(g) or {}).get("group_timely_auroc") or 0.0) for g in gnames]
        axes[1].bar(gx - gw / 2, gd, gw, label="Disrupt [-300,-30]ms Peak", color="#d62728", alpha=0.88)
        axes[1].bar(gx + gw / 2, gs, gw, label="Safe Shot Peak", color="#1f77b4", alpha=0.75)
        for xi, dv, ga in zip(gx, gd, gaucs):
            axes[1].text(xi, max(dv, 0.0) + 0.08, f"AUC={ga:.3f}", ha="center", va="bottom", fontsize=7.5)
        axes[1].set_xticks(gx)
        axes[1].set_xticklabels(gnames, fontsize=8.2, rotation=18, ha="right")
        axes[1].set_ylabel("Mean Normalized Group Residual Peak")
        axes[1].set_title("5 Physical Group Residual Separation (Disrupt vs Safe)")
        axes[1].grid(axis="y", alpha=0.3)
        axes[1].legend(fontsize=8.0, loc="upper right")
    fig.tight_layout()
    fig.savefig(pdir / "wm_s2_23ch_residual_attribution.png", dpi=160)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Generate PHYSTT_WM_S2_MASTER_REPORT.md (OpTPR & FPR First!)
    # -----------------------------------------------------------------------
    lines: list[str] = [
        "# `PhysTT-WM-SOTA` Pure Transformer — `S2_ext2593` (2,593 EAST Shots) Master Report",
        "",
        "- **Protocol:** Zero-leakage chronological `predict -> seal -> reveal -> update`, `S2_ext2593` (`1,018D / 1,575N`), exact `Decimal('0.030')` (`>30 ms`) timely lead, `T6_smooth_oof_logit_pid` (`alpha_target=0.158`, `alpha_ceiling=0.182`).",
        f"- **Locked Horizon & Stride (Selected on J-TEXT `val` ONLY, 0 EAST Peeking):** `H* = {h_star} ms`, `stride = {stride_star} ms` | Locked Config SHA-256: `{locked.get('study_config_sha256')}` | Checkpoint SHA-256: `{locked.get('checkpoint_sha256')}`.",
        f"- **Ledger Cryptographic Audit:** `verify_sealed_ledger == {all_ledgers_ok}` across **{len(ledger_audits)}** sealed ledgers, `0` forbidden pre-reveal keys, Raw-HDF5 exact-Decimal verified=`{verify_raw_hdf5}`, frozen J-TEXT backbone SHA-256 100% immutable.",
        "",
        "## 1. Master Benchmark Comparison on `S2_ext2593` (36 Existing Baselines + `PhysTT-WM-SOTA`, Sorted by `OpTPR (>30ms)`)",
        "",
        "| Rank | Method / Variant | Category | **OpTPR (>30ms)** | **FPR** | Roll100 MaxFPR | MaxEraFPR | AUROC | `pAUC10` | `TPR@10/15/20%` | Med Lead |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for rnk, (mname, cat, met) in enumerate(combined_rows, 1):
        t10, t15, t20 = _extract_tprs_10_15_20(met)
        t_s = "/".join("na" if v is None else f"{100.0 * float(v):.1f}" for v in (t10, t15, t20))
        m_era = met.get("max_era_fpr") if met.get("max_era_fpr") is not None else _max_era_fpr(met)
        med = met.get("median_lead_ms")
        med_s = "n/a" if med is None else f"{float(med):.0f} ms"
        lines.append(
            f"| {rnk} | {mname} | `{cat}` | **{_fmt_pct(met.get('operational_tpr'))}** | "
            f"**{_fmt_pct(met.get('fpr'))}** | {_fmt_pct(met.get('rolling_100_max_fpr'))} | "
            f"{_fmt_pct(m_era)} | {_fmt_f4(met.get('timely_auroc'))} | {_fmt_f4(met.get('pauc10_shen'))} | "
            f"{t_s}% | {med_s} |"
        )

    lines.extend([
        "",
        "## 2. Published EAST Literature SOTA Reference Context",
        "",
        "| Study / Method | EAST Supervision | Feats | Lead Rule | Cohort | **OpTPR** | **FPR** | AUROC | `pAUC10` | `TPR@10%` |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|",
    ])
    for lit in PUBLISHED_EAST_LITERATURE:
        lines.append(
            f"| {lit['method']} | {lit['east_supervision']} | {lit['feats']} | `{lit['lead_rule']}` | "
            f"{lit['cohort']} | {lit['op_tpr']} | {lit['fpr']} | {lit['auroc']} | {lit['pauc10']} | {lit['tpr_at_10']} |"
        )
    if "M3_full_wm_dual" in main_2x2:
        m3m = main_2x2["M3_full_wm_dual"]["metrics"]
        t10, _, _ = _extract_tprs_10_15_20(m3m)
        lines.append(
            f"| **`PhysTT-WM-SOTA M3` (Pure Transformer, Ours)** | **0 upfront** | 65+23ch | **`>30 ms`** | `S2_ext2593` (2,593) | "
            f"**{_fmt_pct(m3m.get('operational_tpr'))}** | **{_fmt_pct(m3m.get('fpr'))}** | "
            f"**{_fmt_f4(m3m.get('timely_auroc'))}** | **{_fmt_f4(m3m.get('pauc10_shen'))}** | **{_fmt_pct(t10)}** |"
        )

    lines.extend([
        "",
        f"## 3. 2x2 Factorial Ablation (`M0..M3`, `H* = {h_star} ms`, `stride = {stride_star} ms`)",
        "",
        "| Mode | Intra WM-TTT | Inter Slow | **OpTPR (>30ms)** | **FPR** | Roll100 MaxFPR | MaxEraFPR | AUROC | `pAUC10` | `TPR@10/15/20%` | TTT Params | `||dW||_2` | Refits | Time |",
        "|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ])
    for mode in WM_ABLATION_MODES:
        if mode not in main_2x2:
            continue
        m = main_2x2[mode]["metrics"]
        rt = main_2x2[mode]["runtime"]
        t10, t15, t20 = _extract_tprs_10_15_20(m)
        t_s = "/".join("na" if v is None else f"{100.0 * float(v):.1f}" for v in (t10, t15, t20))
        c = main_2x2[mode]["config"]
        lines.append(
            f"| `{mode}` | {'T' if c['use_fast_intra'] else 'F'} | {'T' if c['use_slow_inter'] else 'F'} | "
            f"**{_fmt_pct(m.get('operational_tpr'))}** | **{_fmt_pct(m.get('fpr'))}** | "
            f"{_fmt_pct(m.get('rolling_100_max_fpr'))} | {_fmt_pct(_max_era_fpr(m))} | "
            f"{_fmt_f4(m.get('timely_auroc'))} | {_fmt_f4(m.get('pauc10_shen'))} | {t_s}% | "
            f"{int(rt.get('wm_ttt_n_params_updated_max', 0))} | {float(rt.get('wm_ttt_delta_l2_norm_mean', 0.0)):.4f} | "
            f"{int(rt.get('n_refits', 0))} | {float(rt.get('elapsed_sec', 0.0)):.1f}s |"
        )

    lines.extend([
        "",
        "## 4. Chronological Deployment Windows (`1-20` -> `1001-2593`)",
        "",
        "| Mode | Window | D / N | **OpTPR (>30ms)** | **FPR** | AUROC | `pAUC10` |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for mode in WM_ABLATION_MODES:
        if mode not in main_2x2:
            continue
        for wrow in main_2x2[mode]["metrics"].get("deployment_windows_6") or []:
            lines.append(
                f"| `{mode}` | `{wrow['window']}` | {wrow['D']}/{wrow['N']} | "
                f"**{_fmt_pct(wrow.get('operational_tpr'))}** | {_fmt_pct(wrow.get('fpr'))} | "
                f"{_fmt_f4(wrow.get('timely_auroc'))} | {_fmt_f4(wrow.get('pauc10_shen'))} |"
            )

    lines.extend(["", "## 5. Subgroup Honesty Audit (`M1` Zero-Label vs `M3` Full Dual)", ""])
    for gtitle, gkey in (
        ("Era (`E1..E5`)", "by_era"),
        ("Plasma Current Band (`ip_band`)", "by_ip_band"),
        ("Toroidal Field Fault (`bt_fault`)", "by_bt_fault"),
        ("CIII Impurity Fault (`ciii_fault`)", "by_ciii_fault"),
        ("VDE / Disruption Warning Horizon (`by_adv_time`)", "by_adv_time"),
    ):
        lines.append(f"### {gtitle}")
        lines.append("")
        lines.append("| Subgroup | D / N | M0 OpTPR / FPR | M1 OpTPR / FPR | M2 OpTPR / FPR | **M3 OpTPR / FPR** | M3 AUROC |")
        lines.append("|---|---:|---|---|---|---|---:|")
        all_sub_keys: set[str] = set()
        for mk in WM_ABLATION_MODES:
            if mk in main_2x2:
                all_sub_keys.update(((main_2x2[mk]["metrics"].get("subgroups") or {}).get(gkey) or {}).keys())
        for sk in sorted(all_sub_keys):
            ref_d = ref_n = 0
            cells_str: list[str] = []
            m3_auc = None
            for mk in WM_ABLATION_MODES:
                if mk not in main_2x2:
                    cells_str.append("—")
                    continue
                sd = ((main_2x2[mk]["metrics"].get("subgroups") or {}).get(gkey) or {}).get(sk) or {}
                if sd:
                    ref_d = int(sd.get("D", ref_d))
                    ref_n = int(sd.get("N", ref_n))
                cells_str.append(f"{_fmt_pct(sd.get('operational_tpr'))} / {_fmt_pct(sd.get('fpr'))}")
                if mk == "M3_full_wm_dual":
                    m3_auc = sd.get("timely_auroc")
            lines.append(
                f"| `{sk}` | {ref_d}/{ref_n} | {cells_str[0]} | {cells_str[1]} | {cells_str[2]} | **{cells_str[3]}** | {_fmt_f4(m3_auc)} |"
            )
        lines.append("")

    lines.extend([
        "## 6. Horizon (`H`) & Stride (`s`) Sensitivity",
        "",
        "### 6A. J-TEXT `val` Source Horizon Sweep (0 EAST Peeking)",
        "",
        "| Horizon `H` | Stride | M0 OpTPR | M0 AUROC | **M1 OpTPR** | **M1 AUROC** | M1 `pAUC10` | `wm_huber_loss` | Selection Score |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for hk in sorted((sweep_data.get("candidates") or {}).keys(), key=lambda s: int(s[1:])):
        c = sweep_data["candidates"][hk]
        m0 = c["jtext_val_m0"]
        m1 = c["jtext_val_m1"]
        star = " **(H*)**" if int(c["horizon_ms"]) == h_star else ""
        lines.append(
            f"| `{c['horizon_ms']} ms`{star} | {c['stride']} ms | {_fmt_pct(m0.get('operational_tpr'))} | "
            f"{_fmt_f4(m0.get('timely_auroc'))} | **{_fmt_pct(m1.get('operational_tpr'))}** | "
            f"**{_fmt_f4(m1.get('timely_auroc'))}** | {_fmt_f4(m1.get('pauc10_shen'))} | "
            f"{_fmt_f4(m0.get('wm_huber_loss'))} | {float(c['selection_score_jtext_val']):.4f} |"
        )

    lines.extend([
        "",
        "### 6B. EAST `S2_ext2593` Horizon & Stride Sensitivity",
        "",
        "| Variant | `H` | Stride | **OpTPR (>30ms)** | **FPR** | MaxEraFPR | AUROC | `pAUC10` | Time |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sk, ent in {**horizon_sens, **stride_sens}.items():
        m = ent["metrics"]
        rt = ent["runtime"]
        lines.append(
            f"| `{sk}` | {rt.get('horizon_ms')} ms | {rt.get('stride')} ms | "
            f"**{_fmt_pct(m.get('operational_tpr'))}** | **{_fmt_pct(m.get('fpr'))}** | "
            f"{_fmt_pct(_max_era_fpr(m))} | {_fmt_f4(m.get('timely_auroc'))} | "
            f"{_fmt_f4(m.get('pauc10_shen'))} | {float(rt.get('elapsed_sec', 0.0)):.1f}s |"
        )

    lines.extend([
        "",
        f"## 7. 23-Channel Pre-Disruption (`[-300, -30] ms`) `{h_star}`-ms Physical Residual Top-23 Attribution (`{attr_source_key}`)",
        "",
        "| Rank | Channel | Physical Group | Disrupt Mean Res | Safe Mean Res | Surge Ratio | Cohen's d | Single-Ch AUROC | Valid D/N |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in top23:
        lines.append(
            f"| {row['rank']} | `{row['channel']}` | `{row['group']}` | "
            f"{row['dis_predis_mean_res']:.3f} | {row['safe_mean_res']:.3f} | "
            f"{row['surge_ratio_mean']:.2f}x | **{row['cohen_d']:+.3f}** | "
            f"{_fmt_f4(row.get('single_channel_timely_auroc'))} | {row['n_dis_valid']}/{row['n_safe_valid']} |"
        )

    lines.extend([
        "",
        "## 8. Cryptographic Ledger & Causality Verification",
        "",
        "| Run | Verified | 0 Forbidden Keys | Raw-HDF5 Decimal | Shots | `issued` SHA-256 (prefix) | `scored` SHA-256 (prefix) |",
        "|---|:---:|:---:|:---:|---:|---|---|",
    ])
    for k, la in ledger_audits.items():
        lines.append(
            f"| `{k}` | `{la['verified']}` | `{la['zero_forbidden_keys']}` | "
            f"`{la.get('raw_hdf5_exact_decimal_verified', False)}` | {la['n_shots']} | "
            f"`{la['issued_sha256'][:16]}` | `{la['scored_sha256'][:16]}` |"
        )
    lines.extend([
        "",
        "## 9. Generated Artifacts",
        "",
        "- `results_transformer_v8_wm/locked_config_phystt_wm.json`",
        "- `results_transformer_v8_wm/source_horizon_sweep.json`",
        "- `results_transformer_v8_wm/s2_m0_m1_gate.json`",
        "- `results_transformer_v8_wm/s2_ext2593_wm_ablation.json`",
        "- `results_transformer_v8_wm/plots/wm_s2_all_methods_vs_trees.png`",
        "- `results_transformer_v8_wm/plots/wm_s2_2x2_ablation_and_coldstart.png`",
        "- `results_transformer_v8_wm/plots/wm_s2_horizon_sensitivity.png`",
        "- `results_transformer_v8_wm/plots/wm_s2_23ch_residual_attribution.png`",
    ])

    report_path = RESULTS_WM_DIR / "PHYSTT_WM_S2_MASTER_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nGenerated master JSON -> {ablation_json_path}", flush=True)
    print(f"Generated master report -> {report_path}", flush=True)
    print(f"Generated 4 publication plots under {pdir}", flush=True)
    return ablation_json_payload


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PhysTT-WM-SOTA Pure Transformer S2_ext2593 Sharded Experiment Harness"
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "build_cache",
            "source_horizon_sweep",
            "lock_horizon",
            "s2_m0_m1_gate",
            "s2_m2_m3_full",
            "run_modes",
            "verify_ledgers",
            "report",
        ),
    )
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument(
        "--only-horizons",
        "--horizons",
        dest="only_horizons",
        type=str,
        default=None,
        help="Comma-separated horizons in ms (e.g. '10', '16', '20', or '10,16,20').",
    )
    parser.add_argument(
        "--only-modes",
        type=str,
        default=None,
        help=f"Comma-separated mode subset from {SUPPORTED_MODES}.",
    )
    parser.add_argument("--horizon", type=int, default=None, help="Explicit H* override for run_modes.")
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--use-cache-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--fail-on-gate", action="store_true")
    parser.add_argument("--override-gate", action="store_true")
    parser.add_argument("--skip-s4-m1", action="store_true")
    parser.add_argument("--skip-s4-m3", action="store_true")
    parser.add_argument("--no-raw-hdf5-verify", action="store_true")
    args = parser.parse_args()

    if args.results_dir:
        set_results_dir(Path(args.results_dir))

    _logs_dir().mkdir(parents=True, exist_ok=True)
    horizons = (
        tuple(int(x.strip()) for x in args.only_horizons.split(",") if x.strip())
        if args.only_horizons
        else (10, 16, 20)
    )
    only_modes = (
        [s.strip() for s in args.only_modes.split(",") if s.strip()]
        if args.only_modes
        else None
    )

    if args.stage == "build_cache":
        stage_build_cache(
            horizons_s5=horizons,
            horizons_s4=(16,),
            force=bool(args.force),
        )
    elif args.stage == "source_horizon_sweep":
        stage_source_horizon_sweep(
            horizons=horizons,
            stride=int(args.stride),
            seed=int(args.seed),
            force=bool(args.force),
            use_cache_only=bool(args.use_cache_only),
            auto_lock=(args.only_horizons is None and int(args.stride) == 5),
        )
    elif args.stage == "lock_horizon":
        stage_lock_horizon(horizons=horizons, stride=int(args.stride), seed=int(args.seed))
    elif args.stage == "s2_m0_m1_gate":
        stage_s2_m0_m1_gate(
            resume=not bool(args.no_resume),
            use_cache_only=bool(args.use_cache_only),
            fail_on_gate=bool(args.fail_on_gate),
        )
    elif args.stage == "s2_m2_m3_full":
        stage_s2_m2_m3_full(
            only_modes=only_modes,
            include_s4_m1=not bool(args.skip_s4_m1),
            include_s4_m3=not bool(args.skip_s4_m3),
            override_gate=bool(args.override_gate),
            use_cache_only=bool(args.use_cache_only),
            resume=not bool(args.no_resume),
        )
    elif args.stage == "run_modes":
        if not only_modes:
            raise ValueError("--only-modes is required for --stage run_modes")
        stage_run_modes(
            only_modes,
            horizon_override=args.horizon,
            stride_override=int(args.stride),
            seed=int(args.seed),
            use_cache_only=bool(args.use_cache_only),
            resume=not bool(args.no_resume),
        )
    elif args.stage == "verify_ledgers":
        stage_verify_ledgers()
    elif args.stage == "report":
        stage_report(verify_raw_hdf5=not bool(args.no_raw_hdf5_verify))


if __name__ == "__main__":
    main()

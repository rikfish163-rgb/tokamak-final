"""Authoritative HDF5 signal I/O, causal sanitization, split loaders, and audit metadata."""
from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import h5py
import numpy as np

CODE_ROOT: Path = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT: Path = Path(__file__).resolve().parents[2]
PACKAGE_ROOT: Path = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR: Path = PACKAGE_ROOT / ".cache"

RAW23: tuple[str, ...] = (
    "Bt",
    "CIII",
    "MNM",
    "Mir_VV",
    "Mir_avg_amp",
    "Mir_avg_fre",
    "Z_proxy",
    "dx_a",
    "dy_a",
    "ip",
    "mode_number_n",
    "n=1 amplitude",
    "ne_nG",
    "qa_proxy",
    "sxr_kurt",
    "sxr_mean",
    "sxr_skew",
    "sxr_var",
    "v_loop",
    "xuv_kurt",
    "xuv_ratio",
    "xuv_skew",
    "xuv_var",
)
RAW23_INDEX: dict[str, int] = {name: i for i, name in enumerate(RAW23)}

IDX_BT = RAW23_INDEX["Bt"]
IDX_CIII = RAW23_INDEX["CIII"]
IDX_MNM = RAW23_INDEX["MNM"]
IDX_MIR_VV = RAW23_INDEX["Mir_VV"]
IDX_MIR_AMP = RAW23_INDEX["Mir_avg_amp"]
IDX_MIR_FRE = RAW23_INDEX["Mir_avg_fre"]
IDX_Z_PROXY = RAW23_INDEX["Z_proxy"]
IDX_DX = RAW23_INDEX["dx_a"]
IDX_DY = RAW23_INDEX["dy_a"]
IDX_IP = RAW23_INDEX["ip"]
IDX_MODE_N = RAW23_INDEX["mode_number_n"]
IDX_N1_AMP = RAW23_INDEX["n=1 amplitude"]
IDX_NE_NG = RAW23_INDEX["ne_nG"]
IDX_QA_PROXY = RAW23_INDEX["qa_proxy"]
IDX_V_LOOP = RAW23_INDEX["v_loop"]
IDX_XUV_RATIO = RAW23_INDEX["xuv_ratio"]

DEVICE_GEOM: dict[str, tuple[float, float]] = {
    "J-TEXT": (0.25, 1.05),
    "EAST": (0.45, 1.85),
}


@dataclass
class ShotSignals:
    """Strictly causal sanitized waveform bundle for a single shot (NO outcomes)."""

    device: str
    shot: int
    times: np.ndarray  # float64 (T,), strictly attr_StartTime + arange(T) / SampleRate
    values: np.ndarray  # float32 (T, 23), finite sanitized RAW23 (J-TEXT ip in A)
    available: np.ndarray  # bool (T, 23), strictly causal per-sample validity
    masks: dict[str, np.ndarray]  # bool (T,): bt_valid, ciii_valid, mir_active, xuv_ratio_raw_valid
    ip_A: np.ndarray  # float32 (T,)
    rate: float  # audit-only
    start_time: float  # audit-only
    meta: dict[str, Any]  # causal-safe/audit metadata (NEVER contains outcome/DownTime!)


@dataclass(frozen=True)
class ShotOutcome:
    """Authoritative HDF5 outcome label (separate from inputs)."""

    device: str
    shot: int
    is_disrupt: bool
    down_time: float | None
    adv_time_ms: float | None = None


def resolve_data_root(data_root: Path | None = None) -> Path:
    if data_root is not None:
        return Path(data_root)
    env = os.environ.get("FUSION_DATA_ROOT")
    if env:
        return Path(env)
    return WORKSPACE_ROOT / "data"


def _check_device(device: str) -> None:
    if device not in ("J-TEXT", "EAST"):
        raise ValueError(f"device must be 'J-TEXT' or 'EAST', got {device!r}")


def shot_hdf5_path(device: str, shot: int, *, data_root: Path | None = None) -> Path:
    _check_device(device)
    s = int(shot)
    root = resolve_data_root(data_root)
    return root / device / "unified_hdf5" / str((s // 100) * 100) / f"{s}.hdf5"


def _scalar(value: Any) -> float:
    arr = np.asarray(value)
    if arr.size != 1:
        raise ValueError(f"expected scalar HDF5 value, got shape {arr.shape}")
    return float(arr.reshape(-1)[0])


def get_ip_band(ip_A: float) -> str:
    """Classify plasma current (in Amperes) into regime band."""
    if ip_A is None or not np.isfinite(ip_A):
        return "unknown"
    val = abs(float(ip_A))
    if val < 350_000.0:
        return "low"
    if val < 450_000.0:
        return "mid"
    return "high"


def get_east_era(shot: int) -> str:
    """Map EAST shot ID to its 5 natural campaign clusters from data_audit.md."""
    s = int(shot)
    if s <= 58_000:
        return "E1"
    if s <= 65_300:
        return "E2"
    if s <= 76_000:
        return "E3"
    if s <= 82_000:
        return "E4"
    return "E5"


def get_east_quarter(shot: int) -> str:
    """Map EAST shot ID to the 4 equal-count quarters of all 2,953 shots."""
    s = int(shot)
    if s <= 67_625:
        return "Q1"
    if s <= 77_758:
        return "Q2"
    if s <= 87_249:
        return "Q3"
    return "Q4"


def causal_forward_fill(
    arr: np.ndarray,
    valid: np.ndarray,
    *,
    init_val: float = 0.0,
    clip_lo: float | None = None,
    clip_hi: float | None = None,
) -> np.ndarray:
    """O(T) strictly causal forward-fill of invalid samples (0.0 before first valid)."""
    x = np.asarray(arr, dtype=np.float64)
    v = np.asarray(valid, dtype=bool)
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    if v.all():
        out = x.copy()
    else:
        idx = np.where(v, np.arange(n, dtype=np.int64), 0)
        np.maximum.accumulate(idx, out=idx)
        seen = np.maximum.accumulate(v)
        out = np.where(seen, x[idx], float(init_val))
    if clip_lo is not None or clip_hi is not None:
        lo = -np.inf if clip_lo is None else float(clip_lo)
        hi = np.inf if clip_hi is None else float(clip_hi)
        np.clip(out, lo, hi, out=out)
    return out.astype(np.float32, copy=False)


def _causal_flatline_mask(arr: np.ndarray, run_threshold: int = 32, tol: float = 1e-12) -> np.ndarray:
    """Return True at sample t iff the last `run_threshold` consecutive samples <= t are identical."""
    n = len(arr)
    if n < run_threshold:
        return np.zeros(n, dtype=bool)
    eq = np.zeros(n, dtype=bool)
    eq[1:] = np.isfinite(arr[1:]) & np.isfinite(arr[:-1]) & (np.abs(arr[1:] - arr[:-1]) <= tol)
    last_change = np.where(~eq, np.arange(n, dtype=np.int64), 0)
    np.maximum.accumulate(last_change, out=last_change)
    run_len = np.arange(n, dtype=np.int64) - last_change + 1
    return run_len >= int(run_threshold)


def sanitize_raw23(
    device: str,
    raw_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Strictly causal sanitization of a (T, 23) raw signal matrix.

    - Converts J-TEXT ip (kA) -> A (* 1000.0).
    - Computes live causal fault masks: bt_valid, ciii_valid, mir_active.
    - Recomputes Z_proxy consistently as v_loop / max(|ip_A|, 1e3).
    - Forward-fills xuv_ratio NaN/Inf causally (+ clips to [-100, 100]).
    - Forward-fills any stray non-finite samples so `values` is strictly finite float32.
    - Masks MNM as unavailable on EAST.
    """
    _check_device(device)
    raw = np.asarray(raw_values, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != len(RAW23):
        raise ValueError(f"expected (T, 23) raw array, got {raw.shape}")
    t_len = raw.shape[0]
    if t_len == 0:
        empty_v = np.empty((0, len(RAW23)), dtype=np.float32)
        empty_a = np.empty((0, len(RAW23)), dtype=bool)
        empty_m = {
            "bt_valid": np.empty(0, dtype=bool),
            "ciii_valid": np.empty(0, dtype=bool),
            "mir_active": np.empty(0, dtype=bool),
            "xuv_ratio_raw_valid": np.empty(0, dtype=bool),
        }
        return empty_v, empty_a, empty_m

    values = np.empty((t_len, len(RAW23)), dtype=np.float32)
    available = np.isfinite(raw)

    # Convert J-TEXT ip kA -> A
    ip_raw = raw[:, IDX_IP] * (1000.0 if device == "J-TEXT" else 1.0)
    ip_valid = np.isfinite(ip_raw)
    ip_clean = causal_forward_fill(ip_raw, ip_valid, init_val=0.0)

    # Live causal fault masks
    bt_raw = raw[:, IDX_BT]
    bt_valid = np.isfinite(bt_raw) & (np.abs(bt_raw) > 0.5) & (np.abs(bt_raw) < 5.0)

    ciii_raw = raw[:, IDX_CIII]
    ciii_flat = _causal_flatline_mask(ciii_raw, run_threshold=32)
    ciii_valid = (
        np.isfinite(ciii_raw)
        & (ciii_raw > -9.5)
        & (~np.isclose(ciii_raw, 10.0, atol=0.05, rtol=0.0))
        & (~ciii_flat)
    )

    mir_amp_raw = raw[:, IDX_MIR_AMP]
    mir_fre_raw = raw[:, IDX_MIR_FRE]
    mir_active = (
        (np.isfinite(mir_amp_raw) & (mir_amp_raw > 0.0))
        | (np.isfinite(mir_fre_raw) & (mir_fre_raw > 0.0))
    )

    xuv_ratio_raw = raw[:, IDX_XUV_RATIO]
    xuv_ratio_raw_valid = np.isfinite(xuv_ratio_raw)

    # Fill all 23 channels causally with finite float32 values
    for c in range(len(RAW23)):
        if c == IDX_IP:
            values[:, c] = ip_clean
            available[:, c] = ip_valid
        elif c == IDX_XUV_RATIO:
            values[:, c] = causal_forward_fill(
                xuv_ratio_raw, xuv_ratio_raw_valid, init_val=0.0, clip_lo=-100.0, clip_hi=100.0
            )
            # After causal forward-fill, xuv_ratio is usable everywhere finite
            available[:, c] = np.isfinite(values[:, c])
        elif c == IDX_BT:
            available[:, c] = bt_valid
            values[:, c] = np.where(bt_valid, bt_raw, 0.0).astype(np.float32)
        elif c == IDX_CIII:
            available[:, c] = ciii_valid
            values[:, c] = np.where(ciii_valid, ciii_raw, 0.0).astype(np.float32)
        elif c == IDX_DX or c == IDX_DY:
            pos_ok = np.isfinite(raw[:, c]) & (np.abs(raw[:, c]) <= 1000.0)
            available[:, c] = pos_ok
            values[:, c] = causal_forward_fill(raw[:, c], pos_ok, init_val=0.0, clip_lo=-1000.0, clip_hi=1000.0)
        elif c == IDX_MNM:
            if device == "EAST":
                available[:, c] = False
                values[:, c] = 0.0
            else:
                values[:, c] = causal_forward_fill(raw[:, c], available[:, c], init_val=0.0)
        else:
            values[:, c] = causal_forward_fill(raw[:, c], available[:, c], init_val=0.0)

    # Recompute Z_proxy consistently: v_loop / max(|ip_A|, 1e3)
    vl_valid = available[:, IDX_V_LOOP]
    both_valid = vl_valid & ip_valid
    z_recomp = values[:, IDX_V_LOOP].astype(np.float64) / np.maximum(np.abs(ip_clean.astype(np.float64)), 1e3)
    values[:, IDX_Z_PROXY] = np.where(both_valid, z_recomp, values[:, IDX_Z_PROXY]).astype(np.float32)
    available[:, IDX_Z_PROXY] = both_valid | available[:, IDX_Z_PROXY]

    # qa_proxy inherits bt_valid & ip_valid (export-invariant qa_log_ratio is built in features.py)
    available[:, IDX_QA_PROXY] = bt_valid & ip_valid & np.isfinite(raw[:, IDX_QA_PROXY]) & (np.abs(raw[:, IDX_QA_PROXY]) > 1e-12)

    masks = {
        "bt_valid": bt_valid,
        "ciii_valid": ciii_valid,
        "mir_active": mir_active,
        "xuv_ratio_raw_valid": xuv_ratio_raw_valid,
    }
    return values, available, masks


@lru_cache(maxsize=4)
def _east_membership_sets(data_root_str: str) -> dict[str, frozenset[int]]:
    root = Path(data_root_str)
    tv_dir = CODE_ROOT / "shot_list/EAST"
    if not tv_dir.exists():
        tv_dir = WORKSPACE_ROOT / "shot_list/EAST"
    tv_ids: set[int] = set()
    for name in ("Disruption", "Non-disruption"):
        tv_ids.update(map(int, json.loads((tv_dir / f"{name}_EAST_TV.json").read_text())))

    test_dir = CODE_ROOT / "shot_list/TEST"
    if not test_dir.exists():
        test_dir = WORKSPACE_ROOT / "shot_list/TEST"
    test_ids: set[int] = set()
    for name in ("Disruption", "Non-disruption"):
        test_ids.update(map(int, json.loads((test_dir / f"{name}_EAST_Test.json").read_text())))

    bal_json = json.loads(
        (CODE_ROOT / "config/splits/east_hdf5_authoritative_balanced360_v1.json").read_text()
    )
    bal_ids = set(map(int, bal_json["test"]["disruption_shots"])) | set(
        map(int, bal_json["test"]["non_disruption_shots"])
    )

    sup_json = json.loads(
        (CODE_ROOT / "config/splits/east_paper131_split_all_in.json").read_text()
    )
    sup_ids = set(map(int, sup_json["train"]["disruption_shots"])) | set(
        map(int, sup_json["train"]["non_disruption_shots"])
    )

    all_ids = sorted(int(p.stem) for p in (root / "EAST/unified_hdf5").rglob("*.hdf5"))
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("duplicate EAST HDF5 shot IDs found")
    all_set = frozenset(all_ids)
    tv_clean = sorted(tv_ids - test_ids)
    dev421 = frozenset(tv_clean[::4])
    unlisted547 = all_set - frozenset(tv_ids) - frozenset(test_ids)
    return {
        "all": all_set,
        "tv": frozenset(tv_ids),
        "test": frozenset(test_ids),
        "bal360": frozenset(bal_ids),
        "sup110": frozenset(sup_ids),
        "dev421": dev421,
        "unlisted547": unlisted547,
    }


def load_jtext_splits() -> dict[str, list[int]]:
    """Load exact canonical J-TEXT train/val/test shot lists (1353/160/220)."""
    splits_dir = CODE_ROOT / "splits"
    out: dict[str, list[int]] = {}
    for role in ("train", "val", "test"):
        lines = (splits_dir / f"{role}.txt").read_text().splitlines()
        out[role] = sorted(int(ln.strip().split()[0]) for ln in lines if ln.strip())
    if {k: len(v) for k, v in out.items()} != {"train": 1353, "val": 160, "test": 220}:
        raise ValueError(f"unexpected J-TEXT split counts: { {k: len(v) for k, v in out.items()} }")
    if len(set(out["train"]) | set(out["val"]) | set(out["test"])) != 1733:
        raise ValueError("overlapping J-TEXT splits")
    return out


def load_east_splits(*, data_root: Path | None = None) -> dict[str, list[int]]:
    """Load all locked EAST cohort rosters (strictly sorted by shot ID)."""
    root = resolve_data_root(data_root)
    sets = _east_membership_sets(str(root))
    all_set = sets["all"]
    bal = sets["bal360"]
    sup = sets["sup110"]
    dev421 = sets["dev421"]
    test723 = sets["test"]
    tv = sets["tv"]
    u547 = sets["unlisted547"]

    splits = {
        "dev421": sorted(dev421),
        "balanced360": sorted(bal),
        "support110": sorted(sup),
        "S1_unseen2172": sorted(all_set - bal - dev421),
        "S2_ext2593": sorted(all_set - bal),
        "S3_all2953": sorted(all_set),
        "S4_test723_cold": sorted(test723),
        "unlisted547": sorted(u547),
        "tv_test_2406": sorted(tv | test723),
        "S2_ext2593_no_sup110": sorted(all_set - bal - sup),
        "S2_ext2593_tv_test_only": sorted((all_set - bal) - u547),
    }

    expected = {
        "dev421": 421,
        "balanced360": 360,
        "support110": 110,
        "S1_unseen2172": 2172,
        "S2_ext2593": 2593,
        "S3_all2953": 2953,
        "S4_test723_cold": 723,
        "unlisted547": 547,
        "tv_test_2406": 2406,
        "S2_ext2593_no_sup110": 2483,
        "S2_ext2593_tv_test_only": 2046,
    }
    for k, exp_n in expected.items():
        if len(splits[k]) != exp_n:
            raise ValueError(f"EAST split {k}: expected {exp_n}, got {len(splits[k])}")
    if dev421 & test723:
        raise ValueError("dev421 must be disjoint from TEST723")
    if dev421 & bal:
        raise ValueError("dev421 must be disjoint from balanced360")
    return splits


@lru_cache(maxsize=4)
def _read_advanced_time_cached(device: str) -> dict[int, float]:
    _check_device(device)
    p = WORKSPACE_ROOT / "shot_list" / device / f"AdvancedTime_{device}.json"
    raw = json.loads(p.read_text())
    out = {int(k): float(v) for k, v in raw.items()}
    if any((not np.isfinite(v)) or v < 0.0 for v in out.values()):
        raise ValueError(f"invalid AdvancedTime entries for {device}")
    return out


def read_advanced_time(device: str) -> dict[int, float]:
    """Return copy of {shot_id: advanced_time_ms} for device."""
    return dict(_read_advanced_time_cached(device))


def read_shot_advanced_time(
    device: str,
    shot: int,
    *,
    adv_path: Path | None = None,
) -> float | None:
    """Stateless single-shot lookup of `adv_time_ms` with zero cross-shot caching.

    Reads only the requested shot's entry from `AdvancedTime_{device}.json` (or `adv_path`)
    so unrevealed future shots are never parsed into a cached whole-cohort dictionary.
    """
    _check_device(device)
    s_id = int(shot)
    p = Path(adv_path) if adv_path is not None else (WORKSPACE_ROOT / "shot_list" / device / f"AdvancedTime_{device}.json")
    if not p.exists():
        return None
    pat = re.compile(rf'"{s_id}"\s*:\s*([^,\}}\r\n]+)')
    with open(p, encoding="utf-8") as f:
        for line in f:
            if f'"{s_id}"' not in line:
                continue
            m = pat.search(line)
            if m is None:
                continue
            tok = m.group(1).strip()
            if tok.lower() == "null":
                return None
            val = float(tok)
            if (not np.isfinite(val)) or val < 0.0:
                raise ValueError(f"invalid AdvancedTime entry for {device} shot {s_id}: {tok!r}")
            return val
    return None


def read_signals(
    device: str,
    shot: int,
    *,
    trim_start_sec: float | None = None,
    data_root: Path | None = None,
) -> ShotSignals:
    """Read /data only from authoritative HDF5, using data/<ch>.attrs['StartTime'] + SampleRate.

    NEVER reads /meta/StartTime, /meta/length, /meta/IsDisrupt, or /meta/DownTime.
    """
    _check_device(device)
    s_id = int(shot)
    root = resolve_data_root(data_root)
    path = shot_hdf5_path(device, s_id, data_root=root)
    with h5py.File(path, "r") as f:
        data_grp = f["data"]
        ip_ds = data_grp["ip"]
        rate = _scalar(ip_ds.attrs["SampleRate"])
        start = _scalar(ip_ds.attrs["StartTime"])
        tol = 0.5 if device == "EAST" else 1e-9
        if not (np.isfinite(start) and np.isfinite(rate) and abs(rate - 1000.0) <= tol):
            raise ValueError(f"invalid 1 kHz contract on {device} shot {s_id}: start={start}, rate={rate}")
        n_raw = int(ip_ds.shape[0])
        raw = np.empty((n_raw, len(RAW23)), dtype=np.float64)
        for c, key in enumerate(RAW23):
            ds = data_grp[key]
            if ds.ndim != 1 or int(ds.shape[0]) != n_raw:
                raise ValueError(f"unaligned channel {key} on {device} shot {s_id}")
            ch_rate = _scalar(ds.attrs["SampleRate"])
            ch_start = _scalar(ds.attrs["StartTime"])
            if abs(ch_rate - rate) > 1e-9 or abs(ch_start - start) > 1e-9:
                raise ValueError(f"channel attr mismatch on {device} shot {s_id} {key}")
            raw[:, c] = ds[:]

    times = start + np.arange(n_raw, dtype=np.float64) / rate
    values, available, masks = sanitize_raw23(device, raw)

    if trim_start_sec is not None:
        keep = times >= (float(trim_start_sec) - 1e-9)
        times = times[keep]
        values = values[keep]
        available = available[keep]
        masks = {k: v[keep] for k, v in masks.items()}

    ip_A = values[:, IDX_IP].copy()

    # Causal prefix-100 metadata (NEVER uses whole-shot stats or outcomes)
    n_cur = len(times)
    p_len = min(100, n_cur)
    if p_len > 0:
        ip_pref = ip_A[:p_len][available[:p_len, IDX_IP]]
        ip_init_A = float(np.median(np.abs(ip_pref))) if len(ip_pref) else float("nan")
        bt_fault = bool(not np.any(masks["bt_valid"][:p_len]))
        ciii_fault = bool(not np.any(masks["ciii_valid"][:p_len]))
    else:
        ip_init_A = float("nan")
        bt_fault = True
        ciii_fault = True

    meta: dict[str, Any] = {
        "ip_init_A": ip_init_A,
        "ip_band": get_ip_band(ip_init_A),
        "bt_fault": bt_fault,
        "ciii_fault": ciii_fault,
        "start_time": float(times[0]) if n_cur > 0 else float(start),
        "n_samples": int(n_cur),
        "trimmed_from_sec": None if trim_start_sec is None else float(trim_start_sec),
    }
    if device == "EAST":
        sets = _east_membership_sets(str(root))
        meta.update(
            {
                "era": get_east_era(s_id),
                "quarter": get_east_quarter(s_id),
                "is_tv_test": bool((s_id in sets["tv"]) or (s_id in sets["test"])),
                "is_unlisted547": bool(s_id in sets["unlisted547"]),
                "in_bal360": bool(s_id in sets["bal360"]),
                "in_sup110": bool(s_id in sets["sup110"]),
                "in_dev421": bool(s_id in sets["dev421"]),
            }
        )
    else:
        meta.update(
            {
                "era": "J-TEXT",
                "quarter": "J-TEXT",
                "is_tv_test": True,
                "is_unlisted547": False,
            }
        )

    return ShotSignals(
        device=device,
        shot=s_id,
        times=times,
        values=values,
        available=available,
        masks=masks,
        ip_A=ip_A,
        rate=float(rate),
        start_time=float(start),
        meta=meta,
    )


def read_outcome(
    device: str,
    shot: int,
    *,
    data_root: Path | None = None,
    adv_path: Path | None = None,
) -> ShotOutcome:
    """Read authoritative /meta/IsDisrupt and /meta/DownTime directly from HDF5.

    Uses stateless single-shot `read_shot_advanced_time` so unrevealed shots' annotations
    are never preloaded into an in-memory side-table cache.
    """
    _check_device(device)
    s_id = int(shot)
    path = shot_hdf5_path(device, s_id, data_root=data_root)
    with h5py.File(path, "r") as f:
        flag = _scalar(f["meta/IsDisrupt"][()])
        if flag not in (0.0, 1.0):
            raise ValueError(f"non-binary IsDisrupt on {device} shot {s_id}: {flag}")
        is_dis = bool(int(flag) == 1)
        if is_dis:
            down = _scalar(f["meta/DownTime"][()])
            if not np.isfinite(down):
                raise ValueError(f"non-finite DownTime on {device} shot {s_id}")
        else:
            down = None
    adv_ms = read_shot_advanced_time(device, s_id, adv_path=adv_path)
    return ShotOutcome(
        device=device,
        shot=s_id,
        is_disrupt=is_dis,
        down_time=down,
        adv_time_ms=adv_ms,
    )


def build_east_audit_table(
    *,
    cache_path: Path | None = None,
    force: bool = False,
    data_root: Path | None = None,
    adv_path: Path | None = None,
) -> dict[int, dict[str, Any]]:
    """Build or load audit-only metadata for all 2,953 EAST shots.

    NEVER pass this outcome-containing dictionary into a predictor or feature extractor!
    """
    cpath = Path(cache_path) if cache_path is not None else (DEFAULT_CACHE_DIR / "east_audit_meta.json")
    if adv_path is None and cpath.exists() and not force:
        raw = json.loads(cpath.read_text(encoding="utf-8"))
        return {int(k): v for k, v in raw.items()}

    root = resolve_data_root(data_root)
    sets = _east_membership_sets(str(root))
    all_ids = sorted(sets["all"])
    if adv_path is not None:
        raw_adv = json.loads(Path(adv_path).read_text(encoding="utf-8"))
        adv = {int(k): float(v) for k, v in raw_adv.items() if v is not None}
    else:
        adv = _read_advanced_time_cached("EAST")

    def _inspect_one(sid: int) -> tuple[int, dict[str, Any]]:
        path = shot_hdf5_path("EAST", sid, data_root=root)
        with h5py.File(path, "r") as f:
            flag = int(_scalar(f["meta/IsDisrupt"][()]))
            is_dis = flag == 1
            down = _scalar(f["meta/DownTime"][()]) if is_dis else None
            ip_ds = f["data/ip"]
            n_samples = int(ip_ds.shape[0])
            start = _scalar(ip_ds.attrs["StartTime"])
            p_len = min(100, n_samples)
            ip_pref = np.asarray(ip_ds[:p_len], dtype=np.float64)
            bt_pref = np.asarray(f["data/Bt"][:p_len], dtype=np.float64)
            ciii_pref = np.asarray(f["data/CIII"][:p_len], dtype=np.float64)

        ip_fin = ip_pref[np.isfinite(ip_pref)]
        ip_init_A = float(np.median(np.abs(ip_fin))) if len(ip_fin) else None
        bt_fault = bool(not np.any(np.isfinite(bt_pref) & (np.abs(bt_pref) > 0.5) & (np.abs(bt_pref) < 5.0)))
        ciii_fault = bool(not np.any(np.isfinite(ciii_pref) & (ciii_pref > -9.5)))
        return sid, {
            "shot": sid,
            "is_disrupt": is_dis,
            "down_time": down,
            "adv_time_ms": adv.get(sid),
            "era": get_east_era(sid),
            "quarter": get_east_quarter(sid),
            "ip_init_A": ip_init_A,
            "ip_band": get_ip_band(ip_init_A) if ip_init_A is not None else "unknown",
            "bt_fault": bt_fault,
            "ciii_fault": ciii_fault,
            "in_tv": sid in sets["tv"],
            "in_test": sid in sets["test"],
            "in_bal360": sid in sets["bal360"],
            "in_sup110": sid in sets["sup110"],
            "in_dev421": sid in sets["dev421"],
            "is_unlisted547": sid in sets["unlisted547"],
            "is_tv_test": (sid in sets["tv"]) or (sid in sets["test"]),
            "start_time": float(start),
            "n_samples": n_samples,
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_inspect_one, all_ids))

    table = {sid: info for sid, info in rows}
    if adv_path is None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(table, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    return table

"""Multi-horizon strictly causal 23-channel world-model targets & t=0 prefix regime stratification.

Implements Clause B-1 & Clause A-2 of the 6-party consensus (`PhysTT-WM-Unified`):
  - Multi-horizon fixed physical targets `H in (5, 15, 40) ms` covering both J-TEXT (`>10 ms`)
    and EAST (`>30 ms`) lead-time regimes with ZERO target-domain horizon tuning.
  - Anchored origin-scale normalization: each increment `(x(t) - x(t - H)) / s_ref(t - H)` uses
    strictly the lagged scale `s_ref(t0)` frozen at forecast-origin `t0 = t - H` so sustained
    precursors are never absorbed by instantaneous EWMA drift.
  - Joint causal alignment of BOTH forecast mean `dx_hat` and forecast-origin variance `log_var`
    (and optional low-rank factor `L_cov`) from `t_src <= t_dst - H` (`max_src_idx < dst_idx`).
  - Zero-delay `t=0` causal prefix regime stratification (`3 ip_band x 2 fault_any = 6 strata`),
    eliminating the `ip_band="unknown" -> high` online/OOF mismatch bug. Note `Bt` is available
    at frame 0 while `CIII` flatline requires 32 causal samples per `data_io.py:190`.
"""
from __future__ import annotations

import math
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import torch

from adaptive_transfer.data_io import (
    IDX_BT,
    IDX_CIII,
    IDX_IP,
    RAW23,
    sanitize_raw23,
    shot_hdf5_path,
)
from phys_sota.physics_features import TokamakSpec, get_tokamak_spec
from phys_sota.world_model_targets import (
    _ACTIVE_STD_TOL,
    _ALPHA_ABS,
    _ALPHA_DX,
    _EPS_DENOM,
    _REL_ABS_COEF,
    _SCALE_FLOOR,
    _WM_CLIP,
    N_WM_CHANNELS,
    RAW_23_CHANNELS,
    _compute_alignment_plan,
    _extract_wm_targets_kernel,
    _read_raw_23_group,
)

DEFAULT_UNIFIED_HORIZONS_MS: tuple[int, ...] = (5, 15, 40)
DEFAULT_UNIFIED_STRIDE: int = 5
N_UNIFIED_STRATA: int = 6  # 3 ip_band (0=low, 1=mid, 2=high) x 2 fault_any (0=ok, 1=fault)
DEFAULT_UNIFIED_CACHE_DIR: Path = (
    Path(__file__).resolve().parent / "results_transformer_v9_unified" / "wm_cache"
)

try:
    from numba import njit as _njit
except ImportError:  # pragma: no cover
    _njit = None


def _maybe_njit(fn):
    if _njit is not None:
        return _njit(cache=False)(fn)
    return fn


@dataclass
class MultiHorizonWMTargets:
    """Strictly causal multi-horizon 23-ch world-model targets & t=0 prefix regime strata."""

    horizons_ms: tuple[int, ...] = DEFAULT_UNIFIED_HORIZONS_MS
    stride: int = DEFAULT_UNIFIED_STRIDE
    dx_obs: np.ndarray = field(
        default_factory=lambda: np.empty((0, len(DEFAULT_UNIFIED_HORIZONS_MS), N_WM_CHANNELS), dtype=np.float32)
    )
    valid_obs: np.ndarray = field(
        default_factory=lambda: np.empty((0, len(DEFAULT_UNIFIED_HORIZONS_MS), N_WM_CHANNELS), dtype=np.float32)
    )
    dx_fut: np.ndarray = field(
        default_factory=lambda: np.empty((0, len(DEFAULT_UNIFIED_HORIZONS_MS), N_WM_CHANNELS), dtype=np.float32)
    )
    valid_fut: np.ndarray = field(
        default_factory=lambda: np.empty((0, len(DEFAULT_UNIFIED_HORIZONS_MS), N_WM_CHANNELS), dtype=np.float32)
    )
    t_grid_ms: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.int64))
    # Strictly causal t=0 prefix regime strata on the stride grid:
    # ip_band_seq: 0=low (<0.85 Ip_nom), 1=mid ([0.85, 1.12)), 2=high (>=1.12)
    # fault_any_seq: 0=both bt & ciii valid in prefix, 1=bt_fault or ciii_fault observed
    # stratum_seq: 2 * ip_band_seq + fault_any_seq in {0..5}
    causal_ip_band_seq: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.int8))
    causal_fault_any_seq: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.int8))
    causal_stratum_seq: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.int8))
    causal_ip_rel_seq: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))


@_maybe_njit
def _causal_prefix_regime_kernel(
    ip_A: np.ndarray,
    ip_valid: np.ndarray,
    bt_valid: np.ndarray,
    ciii_valid: np.ndarray,
    nominal_ip_A: float,
    stride: int,
    prefix_cap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """O(T) strictly causal t=0 prefix regime stratification (0 ms wait, <=t only).

    Uses running finite-prefix mean (capped at `prefix_cap=100` samples, matching causal prefix
    regime definition without looking ahead past t) to classify dimensionless `|Ip| / nominal_ip_A`
    into `{0: low, 1: mid, 2: high}`, and tracks causal fault status `bt_fault | ciii_fault`.
    """
    t_len = ip_A.shape[0]
    g_len = (t_len + stride - 1) // stride if t_len > 0 else 0
    ip_band = np.ones(g_len, dtype=np.int8)  # neutral mid fallback if ip never valid yet
    fault_any = np.zeros(g_len, dtype=np.int8)
    stratum = np.zeros(g_len, dtype=np.int8)
    ip_rel_out = np.ones(g_len, dtype=np.float32)

    if t_len == 0 or g_len == 0:
        return ip_band, fault_any, stratum, ip_rel_out

    inv_nom = 1.0 / max(nominal_ip_A, 1.0)
    ip_sum = 0.0
    ip_cnt = 0
    seen_bt_ok = 0
    seen_ciii_ok = 0
    cur_rel = 1.0

    for t in range(t_len):
        if t < prefix_cap:
            if ip_valid[t] and math.isfinite(ip_A[t]):
                ip_sum += abs(ip_A[t])
                ip_cnt += 1
            if bt_valid[t]:
                seen_bt_ok = 1
            if ciii_valid[t]:
                seen_ciii_ok = 1
            if ip_cnt > 0:
                cur_rel = (ip_sum / float(ip_cnt)) * inv_nom
            else:
                cur_rel = 1.0
        else:
            # After prefix_cap (100 ms), keep prefix ip_band locked while allowing live causal
            # sensor fault transitions if bt_valid or ciii_valid drops out at frame t.
            pass

        if (t % stride) == 0:
            g = t // stride
            if cur_rel < 0.85:
                b = 0
            elif cur_rel < 1.12:
                b = 1
            else:
                b = 2
            # Live causal fault: either never valid in prefix or currently faulty at frame t
            f_bt = (seen_bt_ok == 0) or (not bt_valid[t])
            f_ciii = (seen_ciii_ok == 0) or (not ciii_valid[t])
            f = 1 if (f_bt or f_ciii) else 0
            ip_band[g] = b
            fault_any[g] = f
            stratum[g] = 2 * b + f
            ip_rel_out[g] = np.float32(min(max(cur_rel, 0.0), 4.0))

    return ip_band, fault_any, stratum, ip_rel_out


def compute_causal_prefix_regime_from_raw(
    device: str,
    raw_23: np.ndarray,
    *,
    stride: int = DEFAULT_UNIFIED_STRIDE,
    prefix_cap: int = 100,
    device_spec: TokamakSpec | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal t=0 prefix `(ip_band, fault_any, stratum, ip_rel)` on stride grid."""
    spec = device_spec if device_spec is not None else get_tokamak_spec(device)
    values, available, masks = sanitize_raw23(device, raw_23)
    ip_A = np.ascontiguousarray(values[:, IDX_IP], dtype=np.float64)
    ip_valid = np.ascontiguousarray(available[:, IDX_IP], dtype=bool)
    bt_valid = np.ascontiguousarray(masks["bt_valid"], dtype=bool)
    ciii_valid = np.ascontiguousarray(masks["ciii_valid"], dtype=bool)
    return _causal_prefix_regime_kernel(
        ip_A,
        ip_valid,
        bt_valid,
        ciii_valid,
        float(spec.nominal_ip_A),
        int(stride),
        int(prefix_cap),
    )


def extract_multihorizon_wm_targets_from_raw(
    device: str,
    raw_23: np.ndarray,
    *,
    horizons_ms: tuple[int, ...] = DEFAULT_UNIFIED_HORIZONS_MS,
    stride: int = DEFAULT_UNIFIED_STRIDE,
    device_spec: TokamakSpec | None = None,
) -> MultiHorizonWMTargets:
    """Extract strictly causal multi-horizon 23-ch targets & t=0 prefix regime strata from raw `(T, 23)`.

    Each horizon `H_k` freezes its normalizing scale at forecast-origin `t0 = t - H_k`
    (`s_ref_hist[t0, c]`), and strictly masks inactive/missing channels (e.g. `MNM` on EAST).
    """
    hs = tuple(int(h) for h in horizons_ms)
    if not hs or any(h < 1 for h in hs):
        raise ValueError(f"horizons_ms must be non-empty positive ints, got {horizons_ms}")
    st = int(stride)
    if st < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    arr = np.ascontiguousarray(raw_23, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != N_WM_CHANNELS:
        raise ValueError(f"expected raw_23 of shape (T, {N_WM_CHANNELS}), got {arr.shape}")

    t_len = int(arr.shape[0])
    t_grid_ms = np.arange(0, t_len, st, dtype=np.int64)
    g_len = len(t_grid_ms)
    n_h = len(hs)

    # Strictly causal sanitization FIRST: ensures EAST MNM (available=False), faulted Bt/CIII
    # rails/flatlines, and non-finite samples are masked as NaN so they NEVER leak into WM targets
    # or LCA-RLS residuals, while converting J-TEXT ip (kA -> A) consistently.
    spec = device_spec if device_spec is not None else get_tokamak_spec(device)
    values, available, masks = sanitize_raw23(device, arr)
    wm_sanitized = np.ascontiguousarray(np.where(available, values.astype(np.float64), np.nan), dtype=np.float64)

    dx_obs = np.zeros((g_len, n_h, N_WM_CHANNELS), dtype=np.float32)
    valid_obs = np.zeros((g_len, n_h, N_WM_CHANNELS), dtype=np.float32)
    dx_fut = np.zeros((g_len, n_h, N_WM_CHANNELS), dtype=np.float32)
    valid_fut = np.zeros((g_len, n_h, N_WM_CHANNELS), dtype=np.float32)

    for k, h_ms in enumerate(hs):
        do_k, vo_k, df_k, vf_k = _extract_wm_targets_kernel(
            wm_sanitized,
            int(h_ms),
            st,
            _ALPHA_ABS,
            _ALPHA_DX,
            _REL_ABS_COEF,
            _ACTIVE_STD_TOL,
            _SCALE_FLOOR,
            _EPS_DENOM,
            _WM_CLIP,
        )
        dx_obs[:, k, :] = do_k
        valid_obs[:, k, :] = vo_k
        dx_fut[:, k, :] = df_k
        valid_fut[:, k, :] = vf_k

    ip_band, fault_any, stratum, ip_rel = _causal_prefix_regime_kernel(
        np.ascontiguousarray(values[:, IDX_IP], dtype=np.float64),
        np.ascontiguousarray(available[:, IDX_IP], dtype=bool),
        np.ascontiguousarray(masks["bt_valid"], dtype=bool),
        np.ascontiguousarray(masks["ciii_valid"], dtype=bool),
        float(spec.nominal_ip_A),
        st,
        100,
    )
    return MultiHorizonWMTargets(
        horizons_ms=hs,
        stride=st,
        dx_obs=dx_obs,
        valid_obs=valid_obs,
        dx_fut=dx_fut,
        valid_fut=valid_fut,
        t_grid_ms=t_grid_ms,
        causal_ip_band_seq=ip_band,
        causal_fault_any_seq=fault_any,
        causal_stratum_seq=stratum,
        causal_ip_rel_seq=ip_rel,
    )


def align_multihorizon_tensor_to_obs(
    tensor: torch.Tensor,
    horizons_ms: tuple[int, ...] = DEFAULT_UNIFIED_HORIZONS_MS,
    stride: int = DEFAULT_UNIFIED_STRIDE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causally align a multi-horizon forecast tensor `(B, G, K, ...)` to arrival grid step `G`.

    For each horizon `H_k`, interpolates ONLY from origin steps `<= t_g - H_k` (`max_src_idx < dst_idx`),
    ensuring both forecast mean `dx_hat` AND origin-frozen variance `var_hat` (or `log_var`) are
    evaluated strictly at the forecast issuance step.

    Returns:
        aligned: tensor of same shape `(B, G, K, ...)`
        arrived_mask: float32 mask of shape `(1, G, K, 1...)` indicating `t_g >= H_k` and `g > 0`.
    """
    if tensor.ndim < 3:
        raise ValueError(f"Expected tensor of shape (B, G, K, ...), got {tuple(tensor.shape)}")
    _bsz, g_len, n_h = int(tensor.shape[0]), int(tensor.shape[1]), int(tensor.shape[2])
    if n_h != len(horizons_ms):
        raise ValueError(f"Horizon axis mismatch: tensor has {n_h}, horizons_ms={horizons_ms}")
    if g_len == 0:
        mask_shape = (1, 0, n_h) + (1,) * (tensor.ndim - 3)
        return tensor.clone(), torch.zeros(mask_shape, dtype=tensor.dtype, device=tensor.device)

    dev = tensor.device
    dtype = tensor.dtype
    extra_ones = (1,) * (tensor.ndim - 3)
    out_slices: list[torch.Tensor] = []
    mask_slices: list[torch.Tensor] = []

    for k, h_ms in enumerate(horizons_ms):
        g_lo_np, g_hi_np, w_lo_np, w_hi_np, valid_np = _compute_alignment_plan(g_len, int(h_ms), int(stride))
        idx_lo = torch.as_tensor(g_lo_np, dtype=torch.long, device=dev)
        idx_hi = torch.as_tensor(g_hi_np, dtype=torch.long, device=dev)
        w_lo = torch.as_tensor(w_lo_np, dtype=dtype, device=dev).view((1, g_len) + extra_ones)
        w_hi = torch.as_tensor(w_hi_np, dtype=dtype, device=dev).view((1, g_len) + extra_ones)
        v_m = torch.as_tensor(valid_np, dtype=torch.bool, device=dev).view((1, g_len) + extra_ones)

        sub = tensor[:, :, k]  # (B, G, ...)
        blended = sub.index_select(1, idx_lo) * w_lo + sub.index_select(1, idx_hi) * w_hi
        out_slices.append(torch.where(v_m, blended, torch.zeros_like(blended)))
        mask_slices.append(v_m.to(dtype=dtype))

    aligned = torch.stack(out_slices, dim=2)
    arrived = torch.stack(mask_slices, dim=2)
    return aligned, arrived


def align_multihorizon_np_to_obs(
    arr: np.ndarray,
    horizons_ms: tuple[int, ...] = DEFAULT_UNIFIED_HORIZONS_MS,
    stride: int = DEFAULT_UNIFIED_STRIDE,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy mirror of `align_multihorizon_tensor_to_obs` for shape `(G, K, ...)`."""
    if arr.ndim < 2:
        raise ValueError(f"Expected arr of shape (G, K, ...), got {arr.shape}")
    g_len, n_h = int(arr.shape[0]), int(arr.shape[1])
    if n_h != len(horizons_ms):
        raise ValueError(f"Horizon axis mismatch: arr has {n_h}, horizons_ms={horizons_ms}")
    if g_len == 0:
        mask_shape = (0, n_h) + (1,) * (arr.ndim - 2)
        return arr.copy(), np.zeros(mask_shape, dtype=np.float32)

    extra_ones = (1,) * (arr.ndim - 2)
    out = np.zeros_like(arr)
    arrived = np.zeros((g_len, n_h) + extra_ones, dtype=np.float32)

    for k, h_ms in enumerate(horizons_ms):
        g_lo, g_hi, w_lo, w_hi, valid = _compute_alignment_plan(g_len, int(h_ms), int(stride))
        w_lo_v = w_lo.astype(arr.dtype, copy=False).reshape((g_len,) + extra_ones)
        w_hi_v = w_hi.astype(arr.dtype, copy=False).reshape((g_len,) + extra_ones)
        v_v = valid.reshape((g_len,) + extra_ones)
        sub = arr[:, k]
        blended = sub[g_lo] * w_lo_v + sub[g_hi] * w_hi_v
        out[:, k] = np.where(v_v, blended, np.zeros((), dtype=arr.dtype))
        arrived[:, k] = v_v.astype(np.float32)
    return out, arrived


class UnifiedWMTargetCache:
    """Atomic disk cache for `MultiHorizonWMTargets` keyed by `(device, shot_id, horizons, stride)`."""

    CACHE_VERSION: str = "wm23_mh_v1"

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        data_root: str | Path | None = None,
        enabled: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_UNIFIED_CACHE_DIR
        self.data_root = Path(data_root) if data_root is not None else None
        self.enabled = bool(enabled)

    def _entry_path(
        self,
        device: str,
        shot_id: int,
        horizons_ms: tuple[int, ...],
        stride: int,
        *,
        trim_start_sec: float | None = None,
    ) -> Path:
        h_tag = "_".join(str(int(h)) for h in horizons_ms)
        cfg_tag = f"{self.CACHE_VERSION}_h{h_tag}_s{int(stride)}"
        dev_tag = str(device).replace("/", "_")
        if trim_start_sec is None:
            return self.cache_dir / cfg_tag / dev_tag / f"{int(shot_id)}.npz"
        return self.cache_dir / cfg_tag / dev_tag / f"trim_{float(trim_start_sec):g}" / f"{int(shot_id)}.npz"

    def load(
        self,
        device: str,
        shot_id: int,
        *,
        horizons_ms: tuple[int, ...] = DEFAULT_UNIFIED_HORIZONS_MS,
        stride: int = DEFAULT_UNIFIED_STRIDE,
        trim_start_sec: float | None = None,
    ) -> MultiHorizonWMTargets | None:
        if not self.enabled:
            return None
        path = self._entry_path(device, shot_id, horizons_ms, stride, trim_start_sec=trim_start_sec)
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as z:
            return MultiHorizonWMTargets(
                horizons_ms=tuple(int(x) for x in z["horizons_ms"].tolist()),
                stride=int(z["stride"].item()),
                dx_obs=z["dx_obs"].astype(np.float32, copy=False),
                valid_obs=z["valid_obs"].astype(np.float32, copy=False),
                dx_fut=z["dx_fut"].astype(np.float32, copy=False),
                valid_fut=z["valid_fut"].astype(np.float32, copy=False),
                t_grid_ms=z["t_grid_ms"].astype(np.int64, copy=False),
                causal_ip_band_seq=z["causal_ip_band_seq"].astype(np.int8, copy=False),
                causal_fault_any_seq=z["causal_fault_any_seq"].astype(np.int8, copy=False),
                causal_stratum_seq=z["causal_stratum_seq"].astype(np.int8, copy=False),
                causal_ip_rel_seq=z["causal_ip_rel_seq"].astype(np.float32, copy=False),
            )

    def save(
        self,
        device: str,
        shot_id: int,
        targets: MultiHorizonWMTargets,
        *,
        trim_start_sec: float | None = None,
    ) -> Path:
        path = self._entry_path(
            device, shot_id, targets.horizons_ms, targets.stride, trim_start_sec=trim_start_sec
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".{path.stem}.{uuid.uuid4().hex[:8]}.tmp.npz"
        np.savez_compressed(
            tmp,
            horizons_ms=np.asarray(targets.horizons_ms, dtype=np.int64),
            stride=np.int64(targets.stride),
            dx_obs=targets.dx_obs.astype(np.float32, copy=False),
            valid_obs=targets.valid_obs.astype(np.float32, copy=False),
            dx_fut=targets.dx_fut.astype(np.float32, copy=False),
            valid_fut=targets.valid_fut.astype(np.float32, copy=False),
            t_grid_ms=targets.t_grid_ms.astype(np.int64, copy=False),
            causal_ip_band_seq=targets.causal_ip_band_seq.astype(np.int8, copy=False),
            causal_fault_any_seq=targets.causal_fault_any_seq.astype(np.int8, copy=False),
            causal_stratum_seq=targets.causal_stratum_seq.astype(np.int8, copy=False),
            causal_ip_rel_seq=targets.causal_ip_rel_seq.astype(np.float32, copy=False),
        )
        os.replace(tmp, path)
        return path

    def get_or_extract(
        self,
        device: str,
        shot_id: int,
        *,
        horizons_ms: tuple[int, ...] = DEFAULT_UNIFIED_HORIZONS_MS,
        stride: int = DEFAULT_UNIFIED_STRIDE,
        trim_start_sec: float | None = None,
    ) -> MultiHorizonWMTargets:
        cached = self.load(
            device, shot_id, horizons_ms=horizons_ms, stride=stride, trim_start_sec=trim_start_sec
        )
        if cached is not None:
            return cached
        hdf5_path = shot_hdf5_path(device, int(shot_id), data_root=self.data_root)
        with h5py.File(hdf5_path, "r") as f:
            raw_23 = _read_raw_23_group(f["data"], hdf5_path, trim_start_sec=trim_start_sec)
        targets = extract_multihorizon_wm_targets_from_raw(
            device, raw_23, horizons_ms=horizons_ms, stride=stride
        )
        if self.enabled:
            self.save(device, shot_id, targets, trim_start_sec=trim_start_sec)
        return targets


__all__ = [
    "DEFAULT_UNIFIED_CACHE_DIR",
    "DEFAULT_UNIFIED_HORIZONS_MS",
    "DEFAULT_UNIFIED_STRIDE",
    "IDX_BT",
    "IDX_CIII",
    "IDX_IP",
    "N_UNIFIED_STRATA",
    "N_WM_CHANNELS",
    "RAW23",
    "RAW_23_CHANNELS",
    "MultiHorizonWMTargets",
    "UnifiedWMTargetCache",
    "align_multihorizon_np_to_obs",
    "align_multihorizon_tensor_to_obs",
    "compute_causal_prefix_regime_from_raw",
    "extract_multihorizon_wm_targets_from_raw",
]

"""23-channel strictly causal physical world-model targets & alignment utilities.

Provides:
  - `RAW_23_CHANNELS` & `N_WM_CHANNELS` (shared across J-TEXT and EAST 1 kHz HDF5)
  - `WorldModelTargets` dataclass holding causal delayed observations (`dx_obs`,
    `valid_obs`) and training-only future increments (`dx_fut`, `valid_fut`)
  - `align_forecast_to_obs` (and alias `align_causal_grid_forecast`) supporting both
    NumPy arrays and PyTorch tensors with strict causality (`max_src_idx < dst_idx`)
  - `load_raw_23_from_hdf5` and `@njit`-accelerated `extract_world_model_targets_from_raw`
  - `WorldModelTargetCache` for atomic `.npz` caching per `(device, shot_id, horizon_ms, stride)`
"""
from __future__ import annotations

import math
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import overload

import h5py
import numpy as np
import torch

from adaptive_transfer.data_io import RAW23, shot_hdf5_path

try:
    from numba import njit as _njit
except ImportError:  # pragma: no cover
    _njit = None

RAW_23_CHANNELS: tuple[str, ...] = tuple(RAW23)
N_WM_CHANNELS: int = len(RAW_23_CHANNELS)

DEFAULT_HORIZON_MS: int = 16
DEFAULT_STRIDE: int = 5
DEFAULT_WM_CACHE_DIR: Path = (
    Path(__file__).resolve().parent / "results_transformer_v8_wm" / "wm_target_cache"
)

_WM_CLIP: float = 8.0
_ALPHA_ABS: float = 0.005
_ALPHA_DX: float = 0.005
_REL_ABS_COEF: float = 0.015
_ACTIVE_STD_TOL: float = 1e-12
_SCALE_FLOOR: float = 1e-12
_EPS_DENOM: float = 1e-15


def _maybe_njit(fn):
    if _njit is not None:
        return _njit(cache=False)(fn)
    return fn


@dataclass
class WorldModelTargets:
    """Strictly causal 23-channel H-ms physical world-model targets on the stride grid."""

    horizon_ms: int = DEFAULT_HORIZON_MS
    stride: int = DEFAULT_STRIDE
    dx_obs: np.ndarray = field(default_factory=lambda: np.empty((0, N_WM_CHANNELS), dtype=np.float32))
    valid_obs: np.ndarray = field(
        default_factory=lambda: np.empty((0, N_WM_CHANNELS), dtype=np.float32)
    )
    dx_fut: np.ndarray = field(default_factory=lambda: np.empty((0, N_WM_CHANNELS), dtype=np.float32))
    valid_fut: np.ndarray = field(
        default_factory=lambda: np.empty((0, N_WM_CHANNELS), dtype=np.float32)
    )
    t_grid_ms: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.int64))


def _compute_alignment_plan(
    g_len: int,
    horizon_ms: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal grid interpolation indices & weights (`max_src_idx < dst_idx`).

    For destination grid step `dst` at `t_dst = dst * stride`:
      - If `t_dst < horizon_ms` (or `dst == 0`), `valid_dst[dst] = False` and weights are 0.
      - Otherwise `t_target = t_dst - horizon_ms >= 0`, bracketed by
        `g_lo = floor(t_target / stride)` and `g_hi = ceil(t_target / stride)`.
        When `horizon_ms >= stride`, `g_hi <= dst - floor(horizon_ms / stride) < dst` holds
        strictly. If `0 < horizon_ms < stride`, `g_hi` is clamped causally to `g_lo` (< dst)
        so `max_src_idx < dst_idx` is never violated.
    """
    if horizon_ms < 1:
        raise ValueError(f"horizon_ms must be >= 1, got {horizon_ms}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    dst = np.arange(g_len, dtype=np.int64)
    t_dst = dst * int(stride)
    t_target = t_dst - int(horizon_ms)
    valid_dst = (t_target >= 0) & (dst > 0)

    t_safe = np.maximum(t_target, 0)
    g_lo = t_safe // int(stride)
    rem = t_safe % int(stride)
    g_hi = np.where(rem == 0, g_lo, g_lo + 1)

    alpha = rem.astype(np.float64) / float(stride)
    # Enforce strict causality max_src_idx < dst_idx even if horizon_ms < stride
    need_clamp = valid_dst & (g_hi >= dst)
    g_hi = np.where(need_clamp, g_lo, g_hi)
    alpha = np.where(need_clamp, 0.0, alpha)

    # Ensure non-valid positions index safely at 0 with zero weight
    g_lo = np.where(valid_dst, np.minimum(g_lo, np.maximum(dst - 1, 0)), 0)
    g_hi = np.where(valid_dst, np.minimum(g_hi, np.maximum(dst - 1, 0)), 0)
    w_hi = np.where(valid_dst, alpha, 0.0)
    w_lo = np.where(valid_dst, 1.0 - alpha, 0.0)
    return g_lo, g_hi, w_lo, w_hi, valid_dst


@overload
def align_forecast_to_obs(
    dx_hat: np.ndarray,
    horizon_ms: int = DEFAULT_HORIZON_MS,
    stride: int = DEFAULT_STRIDE,
) -> np.ndarray: ...


@overload
def align_forecast_to_obs(
    dx_hat: torch.Tensor,
    horizon_ms: int = DEFAULT_HORIZON_MS,
    stride: int = DEFAULT_STRIDE,
) -> torch.Tensor: ...


def align_forecast_to_obs(
    dx_hat: torch.Tensor | np.ndarray,
    horizon_ms: int = DEFAULT_HORIZON_MS,
    stride: int = DEFAULT_STRIDE,
) -> torch.Tensor | np.ndarray:
    """Causally align past forecasts `dx_hat` (issued at `<= t_g - H`) to `dx_obs[g]`.

    Supports both NumPy arrays and PyTorch tensors of shape `(G, C)`, `(B, G, C)`,
    `(..., G, C)`, or `(G,)`. Guarantees `max_src_idx < dst_idx` and zero-fills
    positions where `t_g < horizon_ms`.
    """
    is_torch = isinstance(dx_hat, torch.Tensor)
    ndim = dx_hat.ndim
    if ndim == 0:
        raise ValueError("dx_hat must have at least 1 dimension")
    seq_axis = 0 if ndim == 1 else -2
    g_len = int(dx_hat.shape[seq_axis])
    if g_len == 0:
        return dx_hat.clone() if is_torch else dx_hat.copy()

    g_lo_np, g_hi_np, w_lo_np, w_hi_np, valid_np = _compute_alignment_plan(
        g_len, int(horizon_ms), int(stride)
    )

    if is_torch:
        device = dx_hat.device
        dtype = dx_hat.dtype
        idx_lo = torch.as_tensor(g_lo_np, dtype=torch.long, device=device)
        idx_hi = torch.as_tensor(g_hi_np, dtype=torch.long, device=device)
        w_shape = (g_len,) if ndim == 1 else (g_len, 1)
        w_lo = torch.as_tensor(w_lo_np, dtype=dtype, device=device).view(w_shape)
        w_hi = torch.as_tensor(w_hi_np, dtype=dtype, device=device).view(w_shape)
        valid_mask = torch.as_tensor(valid_np, dtype=torch.bool, device=device).view(w_shape)

        pos_axis = seq_axis if seq_axis >= 0 else ndim + seq_axis
        lo_vals = dx_hat.index_select(pos_axis, idx_lo)
        hi_vals = dx_hat.index_select(pos_axis, idx_hi)
        blended = lo_vals * w_lo + hi_vals * w_hi
        return torch.where(valid_mask, blended, torch.zeros_like(blended))

    arr = np.asarray(dx_hat)
    w_shape = (g_len,) if ndim == 1 else (g_len, 1)
    w_lo_arr = w_lo_np.astype(arr.dtype, copy=False).reshape(w_shape)
    w_hi_arr = w_hi_np.astype(arr.dtype, copy=False).reshape(w_shape)
    valid_arr = valid_np.reshape(w_shape)

    lo_vals = np.take(arr, g_lo_np, axis=seq_axis)
    hi_vals = np.take(arr, g_hi_np, axis=seq_axis)
    blended = lo_vals * w_lo_arr + hi_vals * w_hi_arr
    return np.where(valid_arr, blended, np.zeros((), dtype=arr.dtype))


align_causal_grid_forecast = align_forecast_to_obs


def _read_raw_23_group(
    data_grp: h5py.Group,
    hdf5_path: Path,
    *,
    trim_start_sec: float | None = None,
) -> np.ndarray:
    if "ip" not in data_grp:
        raise KeyError(f"Missing 'ip' channel in {hdf5_path}")
    ip_ds = data_grp["ip"]
    n_raw = int(ip_ds.shape[0])
    raw = np.empty((n_raw, N_WM_CHANNELS), dtype=np.float64)
    for c, key in enumerate(RAW_23_CHANNELS):
        if key not in data_grp:
            raise KeyError(f"Missing channel {key!r} in {hdf5_path}")
        ds = data_grp[key]
        if ds.ndim != 1 or int(ds.shape[0]) != n_raw:
            raise ValueError(
                f"Unaligned channel {key!r} in {hdf5_path}: shape={ds.shape}, expected=({n_raw},)"
            )
        raw[:, c] = ds[:]

    if trim_start_sec is not None and n_raw > 0:
        rate = float(np.asarray(ip_ds.attrs["SampleRate"]).reshape(-1)[0])
        start = float(np.asarray(ip_ds.attrs["StartTime"]).reshape(-1)[0])
        times = start + np.arange(n_raw, dtype=np.float64) / rate
        keep = times >= (float(trim_start_sec) - 1e-9)
        raw = raw[keep]
    return raw


def load_raw_23_from_hdf5(hdf5_path: str | Path) -> np.ndarray:
    """Load raw `(T, 23)` float64 diagnostics from an HDF5 shot file (`/data` only)."""
    path = Path(hdf5_path)
    with h5py.File(path, "r") as f:
        if "data" not in f:
            raise KeyError(f"Missing '/data' group in {path}")
        return _read_raw_23_group(f["data"], path)


@_maybe_njit
def _extract_wm_targets_kernel(
    raw_23: np.ndarray,
    horizon_ms: int,
    stride: int,
    alpha_abs: float,
    alpha_dx: float,
    rel_abs_coef: float,
    active_std_tol: float,
    scale_floor: float,
    eps_denom: float,
    clip_val: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal 1 kHz single-pass kernel for `dx_obs`, `valid_obs`, `dx_fut`, `valid_fut`."""
    t_len = raw_23.shape[0]
    n_ch = raw_23.shape[1]
    g_len = (t_len + stride - 1) // stride if t_len > 0 else 0

    dx_obs = np.zeros((g_len, n_ch), dtype=np.float32)
    valid_obs = np.zeros((g_len, n_ch), dtype=np.float32)
    dx_fut = np.zeros((g_len, n_ch), dtype=np.float32)
    valid_fut = np.zeros((g_len, n_ch), dtype=np.float32)

    if t_len == 0 or g_len == 0:
        return dx_obs, valid_obs, dx_fut, valid_fut

    n_fin = np.zeros(n_ch, dtype=np.int64)
    w_mean = np.zeros(n_ch, dtype=np.float64)
    w_m2 = np.zeros(n_ch, dtype=np.float64)
    x_min = np.zeros(n_ch, dtype=np.float64)
    x_max = np.zeros(n_ch, dtype=np.float64)
    has_x2 = np.zeros(n_ch, dtype=np.int8)
    ewma_x2 = np.zeros(n_ch, dtype=np.float64)
    has_dx2 = np.zeros(n_ch, dtype=np.int8)
    ewma_dx2 = np.zeros(n_ch, dtype=np.float64)

    s_ref_hist = np.empty((t_len, n_ch), dtype=np.float64)
    active_hist = np.zeros((t_len, n_ch), dtype=np.int8)

    for t in range(t_len):
        for c in range(n_ch):
            x = raw_23[t, c]
            if math.isfinite(x):
                n = n_fin[c] + 1
                n_fin[c] = n
                if n == 1:
                    w_mean[c] = x
                    w_m2[c] = 0.0
                    x_min[c] = x
                    x_max[c] = x
                    ewma_x2[c] = x * x
                    has_x2[c] = 1
                else:
                    delta = x - w_mean[c]
                    mean_new = w_mean[c] + delta / float(n)
                    w_mean[c] = mean_new
                    w_m2[c] += delta * (x - mean_new)
                    x_min[c] = min(x_min[c], x)
                    x_max[c] = max(x_max[c], x)
                    ewma_x2[c] = (1.0 - alpha_abs) * ewma_x2[c] + alpha_abs * (x * x)

                if t >= horizon_ms:
                    x_prev = raw_23[t - horizon_ms, c]
                    if math.isfinite(x_prev):
                        d = x - x_prev
                        d2 = d * d
                        if has_dx2[c] == 0:
                            ewma_dx2[c] = d2
                            has_dx2[c] = 1
                        else:
                            ewma_dx2[c] = (1.0 - alpha_dx) * ewma_dx2[c] + alpha_dx * d2

            is_act = 0
            if n_fin[c] >= 2:
                var_val = max(w_m2[c] / float(n_fin[c]), 0.0)
                std_val = math.sqrt(var_val)
                if std_val > active_std_tol or (x_max[c] - x_min[c]) > active_std_tol:
                    is_act = 1
            active_hist[t, c] = is_act

            s_abs = math.sqrt(ewma_x2[c]) if (has_x2[c] == 1 and ewma_x2[c] > 0.0) else 0.0
            s_dx = math.sqrt(ewma_dx2[c]) if (has_dx2[c] == 1 and ewma_dx2[c] > 0.0) else 0.0
            s_ref = max(s_dx, rel_abs_coef * s_abs, scale_floor)
            s_ref_hist[t, c] = s_ref

        if t >= horizon_ms:
            t0 = t - horizon_ms
            obs_on_grid = (t % stride) == 0
            fut_on_grid = (t0 % stride) == 0
            if obs_on_grid or fut_on_grid:
                g_obs = t // stride
                g_fut = t0 // stride
                for c in range(n_ch):
                    if active_hist[t0, c] == 1:
                        x1 = raw_23[t, c]
                        x0 = raw_23[t0, c]
                        if math.isfinite(x1) and math.isfinite(x0):
                            z = (x1 - x0) / (s_ref_hist[t0, c] + eps_denom)
                            val = min(max(math.asinh(z), -clip_val), clip_val)
                            val_f32 = np.float32(val)
                            if obs_on_grid:
                                dx_obs[g_obs, c] = val_f32
                                valid_obs[g_obs, c] = np.float32(1.0)
                            if fut_on_grid:
                                dx_fut[g_fut, c] = val_f32
                                valid_fut[g_fut, c] = np.float32(1.0)

    return dx_obs, valid_obs, dx_fut, valid_fut


def extract_world_model_targets_from_raw(
    raw_23: np.ndarray,
    *,
    horizon_ms: int = DEFAULT_HORIZON_MS,
    stride: int = DEFAULT_STRIDE,
) -> WorldModelTargets:
    """Extract strictly causal 23-channel H-ms physical world-model targets from `(T, 23)` raw."""
    h_ms = int(horizon_ms)
    st = int(stride)
    if h_ms < 1:
        raise ValueError(f"horizon_ms must be >= 1, got {horizon_ms}")
    if st < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    arr = np.ascontiguousarray(raw_23, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != N_WM_CHANNELS:
        raise ValueError(f"expected raw_23 of shape (T, {N_WM_CHANNELS}), got {arr.shape}")

    t_len = int(arr.shape[0])
    t_grid_ms = np.arange(0, t_len, st, dtype=np.int64)
    dx_obs, valid_obs, dx_fut, valid_fut = _extract_wm_targets_kernel(
        arr,
        h_ms,
        st,
        _ALPHA_ABS,
        _ALPHA_DX,
        _REL_ABS_COEF,
        _ACTIVE_STD_TOL,
        _SCALE_FLOOR,
        _EPS_DENOM,
        _WM_CLIP,
    )
    return WorldModelTargets(
        horizon_ms=h_ms,
        stride=st,
        dx_obs=dx_obs,
        valid_obs=valid_obs,
        dx_fut=dx_fut,
        valid_fut=valid_fut,
        t_grid_ms=t_grid_ms,
    )


class WorldModelTargetCache:
    """Lightweight disk cache for `WorldModelTargets` keyed by `(device, shot_id, horizon_ms, stride)`."""

    CACHE_VERSION: str = "wm23_v1"

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        data_root: str | Path | None = None,
        enabled: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_WM_CACHE_DIR
        self.data_root = Path(data_root) if data_root is not None else None
        self.enabled = bool(enabled)

    def _entry_path(
        self,
        device: str,
        shot_id: int,
        horizon_ms: int,
        stride: int,
        *,
        trim_start_sec: float | None = None,
    ) -> Path:
        dev_tag = str(device).replace("/", "_")
        cfg_tag = f"{self.CACHE_VERSION}_h{int(horizon_ms)}_s{int(stride)}"
        if trim_start_sec is None:
            return self.cache_dir / cfg_tag / dev_tag / f"{int(shot_id)}.npz"
        trim_tag = f"trim_{float(trim_start_sec):g}"
        return self.cache_dir / cfg_tag / dev_tag / trim_tag / f"{int(shot_id)}.npz"

    def load(
        self,
        device: str,
        shot_id: int,
        *,
        horizon_ms: int = DEFAULT_HORIZON_MS,
        stride: int = DEFAULT_STRIDE,
        trim_start_sec: float | None = None,
    ) -> WorldModelTargets | None:
        """Load cached `WorldModelTargets` from `.npz` if present, else return `None`."""
        if not self.enabled:
            return None
        path = self._entry_path(
            device, shot_id, horizon_ms, stride, trim_start_sec=trim_start_sec
        )
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as z:
            return WorldModelTargets(
                horizon_ms=int(z["horizon_ms"].item()),
                stride=int(z["stride"].item()),
                dx_obs=z["dx_obs"].astype(np.float32, copy=False),
                valid_obs=z["valid_obs"].astype(np.float32, copy=False),
                dx_fut=z["dx_fut"].astype(np.float32, copy=False),
                valid_fut=z["valid_fut"].astype(np.float32, copy=False),
                t_grid_ms=z["t_grid_ms"].astype(np.int64, copy=False),
            )

    def save(
        self,
        device: str,
        shot_id: int,
        targets: WorldModelTargets,
        *,
        trim_start_sec: float | None = None,
    ) -> Path:
        """Atomically persist `WorldModelTargets` as compressed `.npz`."""
        path = self._entry_path(
            device,
            shot_id,
            targets.horizon_ms,
            targets.stride,
            trim_start_sec=trim_start_sec,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}.npz")
        np.savez(
            tmp,
            horizon_ms=np.array(int(targets.horizon_ms), dtype=np.int64),
            stride=np.array(int(targets.stride), dtype=np.int64),
            dx_obs=targets.dx_obs.astype(np.float32, copy=False),
            valid_obs=targets.valid_obs.astype(np.float32, copy=False),
            dx_fut=targets.dx_fut.astype(np.float32, copy=False),
            valid_fut=targets.valid_fut.astype(np.float32, copy=False),
            t_grid_ms=targets.t_grid_ms.astype(np.int64, copy=False),
        )
        tmp.replace(path)
        return path

    def get_or_extract(
        self,
        device: str,
        shot_id: int,
        *,
        horizon_ms: int = DEFAULT_HORIZON_MS,
        stride: int = DEFAULT_STRIDE,
        trim_start_sec: float | None = None,
        force: bool = False,
    ) -> WorldModelTargets:
        """Return cached `WorldModelTargets`, or extract from HDF5 and cache to disk."""
        if self.enabled and not force:
            cached = self.load(
                device,
                shot_id,
                horizon_ms=horizon_ms,
                stride=stride,
                trim_start_sec=trim_start_sec,
            )
            if cached is not None:
                return cached

        hdf5_path = shot_hdf5_path(device, int(shot_id), data_root=self.data_root)
        if trim_start_sec is None:
            raw_23 = load_raw_23_from_hdf5(hdf5_path)
        else:
            with h5py.File(hdf5_path, "r") as f:
                raw_23 = _read_raw_23_group(
                    f["data"], hdf5_path, trim_start_sec=trim_start_sec
                )

        targets = extract_world_model_targets_from_raw(
            raw_23,
            horizon_ms=horizon_ms,
            stride=stride,
        )
        if self.enabled:
            self.save(device, shot_id, targets, trim_start_sec=trim_start_sec)
        return targets

    def extract(
        self,
        device: str,
        shot_id: int,
        *,
        horizon_ms: int = DEFAULT_HORIZON_MS,
        stride: int = DEFAULT_STRIDE,
        trim_start_sec: float | None = None,
        force: bool = False,
    ) -> WorldModelTargets:
        """Alias for `get_or_extract`, matching `PhysicsFeatureCache.extract`."""
        return self.get_or_extract(
            device,
            shot_id,
            horizon_ms=horizon_ms,
            stride=stride,
            trim_start_sec=trim_start_sec,
            force=force,
        )

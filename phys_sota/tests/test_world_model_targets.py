"""Tests for 23-channel causal world-model targets & alignment utilities."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_transfer.data_io import (
    IDX_IP,
    IDX_MIR_AMP,
    IDX_MIR_FRE,
    IDX_MNM,
    IDX_MODE_N,
    IDX_NE_NG,
    load_east_splits,
    load_jtext_splits,
    shot_hdf5_path,
)
from phys_sota.world_model_targets import (
    N_WM_CHANNELS,
    RAW_23_CHANNELS,
    WorldModelTargetCache,
    WorldModelTargets,
    align_causal_grid_forecast,
    align_forecast_to_obs,
    extract_world_model_targets_from_raw,
    load_raw_23_from_hdf5,
)


def _make_synthetic_raw23(t_len: int = 300, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(t_len, dtype=np.float64)
    raw = np.zeros((t_len, N_WM_CHANNELS), dtype=np.float64)
    for c in range(N_WM_CHANNELS):
        scale = 10.0 ** ((c % 5) - 2)
        base = scale * (1.0 + 0.1 * np.sin(0.03 * t + c))
        noise = 0.02 * scale * rng.standard_normal(t_len)
        raw[:, c] = base + noise
    # Realistic tokamak scales on ip and ne_nG
    raw[:, IDX_IP] = 180.0 + 1.5 * np.sin(0.05 * t) + 0.5 * rng.standard_normal(t_len)
    raw[:, IDX_NE_NG] = 1.5e-3 + 1.0e-4 * np.cos(0.04 * t) + 2.0e-5 * rng.standard_normal(t_len)
    return raw


def test_exports_and_shapes() -> None:
    assert N_WM_CHANNELS == 23
    assert len(RAW_23_CHANNELS) == 23
    assert RAW_23_CHANNELS[IDX_IP] == "ip"
    assert RAW_23_CHANNELS[IDX_NE_NG] == "ne_nG"
    assert align_causal_grid_forecast is align_forecast_to_obs

    raw = _make_synthetic_raw23(t_len=123)
    tgt = extract_world_model_targets_from_raw(raw, horizon_ms=16, stride=5)
    assert isinstance(tgt, WorldModelTargets)
    assert tgt.horizon_ms == 16
    assert tgt.stride == 5
    expected_g = (123 + 5 - 1) // 5
    assert tgt.dx_obs.shape == (expected_g, 23)
    assert tgt.valid_obs.shape == (expected_g, 23)
    assert tgt.dx_fut.shape == (expected_g, 23)
    assert tgt.valid_fut.shape == (expected_g, 23)
    assert tgt.t_grid_ms.shape == (expected_g,)
    assert tgt.dx_obs.dtype == np.float32
    assert tgt.valid_obs.dtype == np.float32
    assert tgt.dx_fut.dtype == np.float32
    assert tgt.valid_fut.dtype == np.float32
    assert tgt.t_grid_ms.dtype == np.int64
    assert np.array_equal(tgt.t_grid_ms, np.arange(0, 123, 5, dtype=np.int64))
    assert np.all(np.isin(tgt.valid_obs, (0.0, 1.0)))
    assert np.all(np.isin(tgt.valid_fut, (0.0, 1.0)))
    assert np.all(np.abs(tgt.dx_obs) <= 8.0)
    assert np.all(np.abs(tgt.dx_fut) <= 8.0)

    # Empty input handled cleanly
    empty = extract_world_model_targets_from_raw(np.empty((0, 23), dtype=np.float64))
    assert empty.dx_obs.shape == (0, 23)
    assert empty.t_grid_ms.shape == (0,)


@pytest.mark.parametrize("horizon_ms", [10, 16, 20])
@pytest.mark.parametrize("stride", [4, 5])
@pytest.mark.parametrize("t_cut", [10, 20, 25, 65, 180])
def test_strict_truncation_zero_leakage(horizon_ms: int, stride: int, t_cut: int) -> None:
    raw = _make_synthetic_raw23(t_len=240, seed=19)
    raw_tampered = raw.copy()
    raw_tampered[t_cut + 1 :] = 1.0e7

    tgt_orig = extract_world_model_targets_from_raw(raw, horizon_ms=horizon_ms, stride=stride)
    tgt_tamp = extract_world_model_targets_from_raw(
        raw_tampered, horizon_ms=horizon_ms, stride=stride
    )

    g_cut = t_cut // stride
    assert float(np.max(np.abs(tgt_orig.dx_obs[: g_cut + 1] - tgt_tamp.dx_obs[: g_cut + 1]))) == 0.0
    assert (
        float(np.max(np.abs(tgt_orig.valid_obs[: g_cut + 1] - tgt_tamp.valid_obs[: g_cut + 1])))
        == 0.0
    )

    # Also test forecast alignment zero leakage on both NumPy and PyTorch (2D & 3D)
    rng = np.random.default_rng(123)
    g_len = tgt_orig.dx_obs.shape[0]
    dx_hat_np = rng.standard_normal((2, g_len, N_WM_CHANNELS)).astype(np.float32)
    dx_hat_tamp_np = dx_hat_np.copy()
    dx_hat_tamp_np[:, g_cut + 1 :, :] = 999.0

    aligned_np_orig = align_forecast_to_obs(dx_hat_np, horizon_ms=horizon_ms, stride=stride)
    aligned_np_tamp = align_forecast_to_obs(dx_hat_tamp_np, horizon_ms=horizon_ms, stride=stride)
    assert (
        float(np.max(np.abs(aligned_np_orig[:, : g_cut + 1, :] - aligned_np_tamp[:, : g_cut + 1, :])))
        == 0.0
    )

    dx_hat_t = torch.from_numpy(dx_hat_np).requires_grad_(True)
    dx_hat_tamp_t = torch.from_numpy(dx_hat_tamp_np)
    aligned_t_orig = align_forecast_to_obs(dx_hat_t, horizon_ms=horizon_ms, stride=stride)
    aligned_t_tamp = align_forecast_to_obs(dx_hat_tamp_t, horizon_ms=horizon_ms, stride=stride)
    assert (
        float(
            torch.max(torch.abs(aligned_t_orig[:, : g_cut + 1, :] - aligned_t_tamp[:, : g_cut + 1, :]))
        )
        == 0.0
    )
    # 2D single-shot parity and differentiability
    aligned_2d = align_forecast_to_obs(dx_hat_t[0], horizon_ms=horizon_ms, stride=stride)
    assert aligned_2d.shape == (g_len, N_WM_CHANNELS)
    assert float(torch.max(torch.abs(aligned_2d - aligned_t_orig[0]))) == 0.0
    aligned_2d.sum().backward()
    assert dx_hat_t.grad is not None


def test_align_forecast_exact_interpolation_and_pairing() -> None:
    # H=16, stride=5 at dst=4 (t=20): t_target = 4ms -> 0.2 * g=0 + 0.8 * g=1
    g_len = 8
    dx_hat = np.zeros((g_len, N_WM_CHANNELS), dtype=np.float32)
    dx_hat[0, :] = 1.0
    dx_hat[1, :] = 2.0
    dx_hat[2, :] = 5.0
    aligned = align_forecast_to_obs(dx_hat, horizon_ms=16, stride=5)
    assert np.allclose(aligned[:4], 0.0, atol=0.0)
    assert np.allclose(aligned[4], 0.2 * 1.0 + 0.8 * 2.0, atol=1e-6)
    assert np.allclose(aligned[5], 0.2 * 2.0 + 0.8 * 5.0, atol=1e-6)

    # Exact grid alignment (H=20, stride=5): dx_fut[g] must equal dx_obs[g + 4]
    raw = _make_synthetic_raw23(t_len=150, seed=5)
    tgt = extract_world_model_targets_from_raw(raw, horizon_ms=20, stride=5)
    aligned_exact = align_forecast_to_obs(tgt.dx_fut, horizon_ms=20, stride=5)
    assert np.array_equal(tgt.valid_obs[4:], tgt.valid_fut[:-4])
    assert float(np.max(np.abs(aligned_exact[4:] - tgt.dx_obs[4:]))) == 0.0


def test_scale_invariance() -> None:
    # Synthetic shot
    raw = _make_synthetic_raw23(t_len=300, seed=42)
    raw_scaled = raw.copy()
    raw_scaled[:, IDX_IP] *= 1650.0
    raw_scaled[:, IDX_NE_NG] *= 3880.0

    t1 = extract_world_model_targets_from_raw(raw, horizon_ms=16, stride=5)
    t2 = extract_world_model_targets_from_raw(raw_scaled, horizon_ms=16, stride=5)
    assert np.array_equal(t1.valid_obs, t2.valid_obs)
    assert float(np.max(np.abs(t1.dx_obs - t2.dx_obs))) < 1e-5
    assert float(np.max(np.abs(t1.dx_fut - t2.dx_fut))) < 1e-5

    # Real J-TEXT shot with small ne_nG (~1e-3) and ip (~180 kA)
    jt_shot = load_jtext_splits()["train"][0]
    raw_jt = load_raw_23_from_hdf5(shot_hdf5_path("J-TEXT", jt_shot))
    raw_jt_scaled = raw_jt.copy()
    raw_jt_scaled[:, IDX_IP] *= 1650.0
    raw_jt_scaled[:, IDX_NE_NG] *= 3880.0

    tj1 = extract_world_model_targets_from_raw(raw_jt, horizon_ms=16, stride=5)
    tj2 = extract_world_model_targets_from_raw(raw_jt_scaled, horizon_ms=16, stride=5)
    assert np.array_equal(tj1.valid_obs, tj2.valid_obs)
    assert float(np.max(np.abs(tj1.dx_obs - tj2.dx_obs))) < 1e-5
    assert float(np.max(np.abs(tj1.dx_fut - tj2.dx_fut))) < 1e-5


def test_dead_zero_and_nan_channel_masks() -> None:
    raw = _make_synthetic_raw23(t_len=200, seed=99)
    # Dead all-zero channel (e.g., mode_number_n)
    raw[:, IDX_MODE_N] = 0.0
    # Dead constant non-zero channel
    raw[:, IDX_MNM] = -9.9
    # All-NaN channel
    raw[:, IDX_MIR_AMP] = np.nan
    # Partial NaN/Inf window in Mir_avg_fre
    raw[60:80, IDX_MIR_FRE] = np.nan
    raw[90, IDX_MIR_FRE] = np.inf
    # Delayed activation channel (all zeros for t < 100, active for t >= 100)
    raw[:100, 0] = 0.0
    raw[100:, 0] = 1.0 + 0.1 * np.sin(np.arange(100))

    tgt = extract_world_model_targets_from_raw(raw, horizon_ms=16, stride=5)
    assert np.all(tgt.valid_obs[:, IDX_MODE_N] == 0.0)
    assert np.all(tgt.valid_obs[:, IDX_MNM] == 0.0)
    assert np.all(tgt.valid_obs[:, IDX_MIR_AMP] == 0.0)
    assert np.all(tgt.dx_obs[:, IDX_MODE_N] == 0.0)
    assert np.all(tgt.dx_obs[:, IDX_MNM] == 0.0)
    assert np.all(tgt.dx_obs[:, IDX_MIR_AMP] == 0.0)
    assert np.all(tgt.valid_fut[:, IDX_MODE_N] == 0.0)
    assert np.all(tgt.valid_fut[:, IDX_MIR_AMP] == 0.0)

    # Whenever t_g or t_g - 16 hits NaN/Inf in Mir_avg_fre, valid_obs must be 0
    for g, tg in enumerate(tgt.t_grid_ms):
        if tg < 16 or (60 <= tg < 80) or (60 <= tg - 16 < 80) or tg == 90 or tg - 16 == 90:
            assert tgt.valid_obs[g, IDX_MIR_FRE] == 0.0
            assert tgt.dx_obs[g, IDX_MIR_FRE] == 0.0
        # Delayed channel 0 was constant 0 up to t=99, so for tg - 16 <= 99 it must be masked
        if tg - 16 <= 99:
            assert tgt.valid_obs[g, 0] == 0.0
            assert tgt.dx_obs[g, 0] == 0.0
        else:
            assert tgt.valid_obs[g, 0] == 1.0


def test_real_hdf5_smoke_and_cache(tmp_path: Path) -> None:
    jt_shots = load_jtext_splits()["train"][:3]
    ea_shots = load_east_splits()["balanced360"][:3]

    # Warm up numba JIT once before timing
    warm_raw = load_raw_23_from_hdf5(shot_hdf5_path("J-TEXT", jt_shots[0]))
    _ = extract_world_model_targets_from_raw(warm_raw, horizon_ms=16, stride=5)

    cache = WorldModelTargetCache(cache_dir=tmp_path / "wm_cache")
    extract_ms_list: list[float] = []

    for device, sids in (("J-TEXT", jt_shots), ("EAST", ea_shots)):
        for sid in sids:
            p = shot_hdf5_path(device, sid)
            raw = load_raw_23_from_hdf5(p)
            assert raw.ndim == 2 and raw.shape[1] == 23 and raw.dtype == np.float64

            t0 = time.perf_counter()
            tgt = extract_world_model_targets_from_raw(raw, horizon_ms=16, stride=5)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            extract_ms_list.append(elapsed_ms)

            assert np.all(np.isfinite(tgt.dx_obs))
            assert np.all(np.isfinite(tgt.dx_fut))
            assert np.any(tgt.valid_obs > 0.5)
            assert np.any(tgt.valid_fut > 0.5)

            cached1 = cache.get_or_extract(device, sid, horizon_ms=16, stride=5)
            cached2 = cache.extract(device, sid, horizon_ms=16, stride=5)
            assert np.array_equal(cached1.dx_obs, tgt.dx_obs)
            assert np.array_equal(cached1.valid_obs, tgt.valid_obs)
            assert np.array_equal(cached2.dx_fut, tgt.dx_fut)
            assert np.array_equal(cached2.valid_fut, tgt.valid_fut)
            assert np.array_equal(cached2.t_grid_ms, tgt.t_grid_ms)

    assert max(extract_ms_list) < 5.0, f"slow extraction: {extract_ms_list}"

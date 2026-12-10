"""Comprehensive unit and RTX 3070 CUDA verification tests for `PhysTT-WM`."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from phys_sota.phys_transformer_wm import (
    N_TOKENS_V5,
    N_TRIVIEW_M2_DIM,
    N_TRIVIEW_M3_DIM,
    N_WM_CHANNELS,
    N_WM_GROUPS,
    WM_ABLATION_MODES,
    CausalTransformerV2,
    FTGroupTransformerV2,
    PhysTTWMConfig,
    PhysTTWMModel,
    PLRPhysicsTokenizer,
    RealMLPPLEV2,
    ShotMILCausalTransformerAdapter,
    WorldModelIntraTTT,
    build_phystt_wm_model,
    compute_causal_multiscale_ctx_torch,
    compute_world_model_loss,
    make_m0_frozen_config,
    make_m1_intra_wm_ttt_only_config,
    make_m2_inter_only_config,
    make_m3_full_wm_dual_config,
    train_phystt_wm_source,
)
from phys_sota.physics_features import IDX_FEAT_COHERENCE, IDX_FEAT_VDE_POWER
from phys_sota.physics_theorems import (
    MONOTONE_CONSTRAINTS_V5,
    N_FEATURES_V5,
    PhysV5ShotData,
)
from phys_sota.thresholds_multi import ThresholdConfig, make_threshold_policy
from phys_sota.world_model_targets import WorldModelTargets


def _make_synthetic_wm_shot(
    rng: np.random.Generator,
    *,
    n_steps: int = 120,
    is_disrupt: bool = False,
    start_time: float = 0.20,
    horizon_ms: int = 16,
    stride: int = 5,
    ip_band: str = "mid",
    dx_offset: float = 0.0,
) -> tuple[PhysV5ShotData, WorldModelTargets, dict[str, Any]]:
    dt_sec = float(stride) * 1e-3
    times = start_time + np.arange(n_steps, dtype=np.float64) * dt_sec
    X = rng.normal(0.0, 0.24, size=(n_steps, N_FEATURES_V5)).astype(np.float32)
    mono = np.asarray(MONOTONE_CONSTRAINTS_V5, dtype=np.float32)
    X[:, mono > 0] = np.abs(X[:, mono > 0]) * 0.28

    dx_obs = rng.normal(dx_offset, 0.18, size=(n_steps, N_WM_CHANNELS)).astype(np.float32)
    valid_obs = np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32)
    d_steps = max(1, (int(horizon_ms) + int(stride) - 1) // int(stride))
    valid_obs[:d_steps, :] = 0.0
    dx_obs[:d_steps, :] = 0.0

    dx_fut = rng.normal(dx_offset, 0.18, size=(n_steps, N_WM_CHANNELS)).astype(np.float32)
    valid_fut = np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32)
    if n_steps > d_steps:
        valid_fut[-d_steps:, :] = 0.0
        dx_fut[-d_steps:, :] = 0.0

    down_time = None
    if is_disrupt:
        ramp_len = min(36, max(12, n_steps // 3))
        ramp = np.linspace(0.0, 3.6, ramp_len, dtype=np.float32)
        for j, m in enumerate(MONOTONE_CONSTRAINTS_V5):
            if m == 1:
                X[-ramp_len:, j] += ramp * (0.8 + 0.3 * rng.random())
            elif m == -1:
                X[-ramp_len:, j] -= ramp * (0.8 + 0.3 * rng.random())
        # Physics-law breakdown in 23 channels at precursor onset
        dx_obs[-ramp_len:, :] += (ramp[:, None] * 1.15).astype(np.float32)
        dx_fut[-ramp_len:, :] += (ramp[:, None] * 1.15).astype(np.float32)
        dx_fut[-d_steps:, :] = 0.0
        down_time = float(times[-1] + 0.010)

    vde = np.maximum(X[:, IDX_FEAT_VDE_POWER], 0.0).astype(np.float32)
    coh = np.clip(np.abs(X[:, IDX_FEAT_COHERENCE]), 0.0, 4.0).astype(np.float32)
    fm = np.ones((n_steps, 3), dtype=np.float32)
    sd = PhysV5ShotData(
        times_grid=times,
        X=X,
        vde_power=vde,
        coherence=coh,
        fault_masks=fm,
        ip_init_A=400_000.0,
        ip_band=ip_band,
    )
    wt = WorldModelTargets(
        horizon_ms=int(horizon_ms),
        stride=int(stride),
        dx_obs=dx_obs,
        valid_obs=valid_obs,
        dx_fut=dx_fut,
        valid_fut=valid_fut,
        t_grid_ms=np.arange(n_steps, dtype=np.int64) * int(stride),
    )
    out = {
        "is_disrupt": bool(is_disrupt),
        "down_time": down_time,
        "shot": int(rng.integers(10000, 999999)),
    }
    return sd, wt, out


def _make_synthetic_wm_dataset(
    n_disrupt: int = 8,
    n_normal: int = 12,
    *,
    n_steps: int = 72,
    horizon_ms: int = 16,
    stride: int = 5,
    seed: int = 42,
) -> list[tuple[PhysV5ShotData, WorldModelTargets, dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    bands = ("low", "mid", "high")
    shots: list[tuple[PhysV5ShotData, WorldModelTargets, dict[str, Any]]] = []
    for i in range(n_disrupt + n_normal):
        sd, wt, out = _make_synthetic_wm_shot(
            rng,
            n_steps=n_steps,
            is_disrupt=(i < n_disrupt),
            start_time=0.10 + 0.02 * i,
            horizon_ms=horizon_ms,
            stride=stride,
            ip_band=bands[i % 3],
        )
        out["shot"] = 7000 + i
        shots.append((sd, wt, out))
    rng.shuffle(shots)
    return shots


@pytest.fixture(scope="module")
def source_wm_model() -> PhysTTWMModel:
    train_shots = _make_synthetic_wm_dataset(n_disrupt=8, n_normal=12, n_steps=72, seed=101)
    val_shots = _make_synthetic_wm_dataset(n_disrupt=4, n_normal=6, n_steps=72, seed=202)
    cfg = PhysTTWMConfig(
        horizon_ms=16,
        stride=5,
        pretrain_epochs=4,
        pretrain_batch_size=32,
        pretrain_max_windows=512,
        meta_episode_len=48,
        meta_episodes_per_batch=8,
    )
    model, summary = train_phystt_wm_source(train_shots, config=cfg, val_shots=val_shots)
    assert summary["n_source_shots"] == 20
    assert summary["horizon_ms"] == 16
    assert summary["stride"] == 5
    return model


# ---------------------------------------------------------------------------
# 1. Config Constructors, Multi-Horizon Training & Masked World Loss
# ---------------------------------------------------------------------------


def test_wm_configs_and_multi_horizon_training() -> None:
    assert set(WM_ABLATION_MODES) == {
        "M0_frozen",
        "M1_intra_wm_ttt_only",
        "M2_inter_only",
        "M3_full_wm_dual",
    }
    m0 = make_m0_frozen_config()
    m1 = make_m1_intra_wm_ttt_only_config()
    m2 = make_m2_inter_only_config()
    m3 = make_m3_full_wm_dual_config()

    assert (m0.use_fast_intra, m0.use_slow_inter) == (False, False)
    assert (m1.use_fast_intra, m1.use_slow_inter) == (True, False)
    assert (m2.use_fast_intra, m2.use_slow_inter) == (False, True)
    assert (m3.use_fast_intra, m3.use_slow_inter) == (True, True)
    assert m3.lora_rank == 24 and m3.lora_rank_b1_max == 0
    assert m2.use_v1_pathway_slow is True and m3.use_v1_pathway_slow is True
    assert m2.v1_use_rsi_accept_gate is False and m3.v1_use_rsi_accept_gate is False
    assert m2.triview_w_ft_group == 0.0 and m3.triview_w_ft_group == 0.0
    assert abs(m3.triview_w_realmlp - 0.60) < 1e-9 and abs(m3.triview_w_causal_tf - 0.40) < 1e-9
    assert abs(m3.m3_intra_late_scale - 0.38) < 1e-9

    # Masked heteroscedastic Huber loss ignores invalid entries cleanly
    dx_hat = torch.zeros((2, 5, N_WM_CHANNELS))
    log_var = torch.zeros((2, 5, N_WM_CHANNELS))
    dx_tgt = torch.ones((2, 5, N_WM_CHANNELS)) * 10.0
    v_zero = torch.zeros((2, 5, N_WM_CHANNELS))
    assert float(compute_world_model_loss(dx_hat, log_var, dx_tgt, v_zero).item()) == 0.0

    # Support horizon_ms in {10, 16, 20}
    for h_ms in (10, 20):
        shots_h = _make_synthetic_wm_dataset(n_disrupt=3, n_normal=4, n_steps=56, horizon_ms=h_ms, stride=5, seed=h_ms)
        cfg_h = PhysTTWMConfig(
            horizon_ms=h_ms,
            stride=5,
            pretrain_epochs=2,
            pretrain_batch_size=32,
            meta_episode_len=40,
            meta_episodes_per_batch=4,
        )
        mod_h, sum_h = train_phystt_wm_source(shots_h, config=cfg_h)
        assert sum_h["horizon_ms"] == h_ms
        sd_t, wt_t, _ = shots_h[0]
        ro = mod_h.score_shot(sd_t, wm_targets=wt_t)
        assert ro.total_logit.shape == (56,)
        assert np.all(np.isfinite(ro.total_logit))


# ---------------------------------------------------------------------------
# 2. Strict Prefix Truncation Zero-Leakage Causality (M1 & M3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ablation_mode", ["M1_intra_wm_ttt_only", "M3_full_wm_dual"])
def test_wm_strict_prefix_truncation_causality(
    source_wm_model: PhysTTWMModel,
    ablation_mode: str,
) -> None:
    model = source_wm_model.clone_fresh_for_stream(
        ablation_mode=ablation_mode,
        config_overrides={
            "min_support_per_class": 3,
            "refit_every_early": 6,
            "triview_epochs": 3,
            "refit_epochs": 3,
            "refit_epochs_max": 4,
            "shot_mil_cold_epochs": 4,
            "shot_mil_oof_epochs": 3,
            "shot_mil_ens_epochs": 3,
            "use_rsi_accept_gate": False,
        },
    )
    if ablation_mode == "M3_full_wm_dual":
        stream = _make_synthetic_wm_dataset(n_disrupt=4, n_normal=6, n_steps=64, seed=333)
        for rk, (sd_s, wt_s, out_s) in enumerate(stream, start=1):
            ro = model.score_shot(sd_s, wm_targets=wt_s)
            model.reveal_and_update(
                sd_s,
                wm_targets=wt_s,
                is_disrupt=out_s["is_disrupt"],
                down_time=out_s["down_time"],
                risk_out=ro,
                shot_id=out_s["shot"],
                rank=rk,
            )
        assert model.version >= 1

    rng = np.random.default_rng(888)
    sd_full, wt_full, _ = _make_synthetic_wm_shot(rng, n_steps=220, is_disrupt=True)
    out_full = model.score_shot(sd_full, wm_targets=wt_full)
    ft_full = out_full.fast_state_trace
    assert ft_full["started_neutral"] is True
    assert ft_full["reset_at_end"] is True
    assert ft_full["wm_ttt_n_params_updated"] >= 50_000
    assert ft_full["wm_ttt_n_steps"] >= 1
    assert ft_full["wm_ttt_delta_l2_norm"] > 0.0
    assert ft_full["wm_ttt_loss_init"] > 0.0
    assert ft_full["wm_ttt_loss_final"] > 0.0
    assert ft_full["wm_channel_residual_peak_23"].shape == (N_WM_CHANNELS,)

    for t_cut in (10, 20, 25, 65, 180):
        sd_pref = PhysV5ShotData(
            sd_full.times_grid[:t_cut],
            sd_full.X[:t_cut],
            sd_full.vde_power[:t_cut],
            sd_full.coherence[:t_cut],
            sd_full.fault_masks[:t_cut],
            sd_full.ip_init_A,
            sd_full.ip_band,
        )
        wt_pref = WorldModelTargets(
            horizon_ms=wt_full.horizon_ms,
            stride=wt_full.stride,
            dx_obs=wt_full.dx_obs[:t_cut],
            valid_obs=wt_full.valid_obs[:t_cut],
            dx_fut=np.zeros((t_cut, N_WM_CHANNELS), dtype=np.float32),
            valid_fut=np.zeros((t_cut, N_WM_CHANNELS), dtype=np.float32),
            t_grid_ms=wt_full.t_grid_ms[:t_cut],
        )
        out_pref = model.score_shot(sd_pref, wm_targets=wt_pref)
        assert float(np.max(np.abs(out_pref.total_logit - out_full.total_logit[:t_cut]))) < 1e-6
        assert float(np.max(np.abs(out_pref.intra_wm_ttt - out_full.intra_wm_ttt[:t_cut]))) < 1e-6
        assert float(np.max(np.abs(out_pref.wm_residual_energy - out_full.wm_residual_energy[:t_cut]))) < 1e-6
        assert float(np.max(np.abs(out_pref.wm_group_scores - out_full.wm_group_scores[:t_cut]))) < 1e-6

    # Long shot (> 512 chunk boundary) prefix causality check
    sd_long, wt_long, _ = _make_synthetic_wm_shot(rng, n_steps=600, is_disrupt=False)
    out_long = model.score_shot(sd_long, wm_targets=wt_long)
    for t_cut in (180, 512, 545):
        sd_p = PhysV5ShotData(
            sd_long.times_grid[:t_cut],
            sd_long.X[:t_cut],
            sd_long.vde_power[:t_cut],
            sd_long.coherence[:t_cut],
            sd_long.fault_masks[:t_cut],
            sd_long.ip_init_A,
            sd_long.ip_band,
        )
        wt_p = WorldModelTargets(
            horizon_ms=wt_long.horizon_ms,
            stride=wt_long.stride,
            dx_obs=wt_long.dx_obs[:t_cut],
            valid_obs=wt_long.valid_obs[:t_cut],
            dx_fut=np.zeros((t_cut, N_WM_CHANNELS), dtype=np.float32),
            valid_fut=np.zeros((t_cut, N_WM_CHANNELS), dtype=np.float32),
            t_grid_ms=wt_long.t_grid_ms[:t_cut],
        )
        out_p = model.score_shot(sd_p, wm_targets=wt_p)
        assert float(np.max(np.abs(out_p.total_logit - out_long.total_logit[:t_cut]))) < 1e-6


# ---------------------------------------------------------------------------
# 3. Byte-Exact Restoration, W_0 Immutability, & M0..M3 Zeroing / Additivity
# ---------------------------------------------------------------------------


def test_wm_m0_to_m3_zeroing_additivity_and_weight_restoration(
    source_wm_model: PhysTTWMModel,
) -> None:
    rng = np.random.default_rng(505)
    sd, wt, _ = _make_synthetic_wm_shot(rng, n_steps=110, is_disrupt=True)
    fp_init = source_wm_model.frozen_backbone_fingerprint()

    # Check shared Block-2 adaptable parameter count >= 65,000 and wm_head is frozen
    ttt_params = WorldModelIntraTTT.select_ttt_params(source_wm_model.net)
    assert sum(p.numel() for p in ttt_params) >= 65_000
    wm_head_ptrs = {p.data_ptr() for p in source_wm_model.net.wm_head.parameters()}
    assert all(p.data_ptr() not in wm_head_ptrs for p in ttt_params)

    # M0 & M2: use_fast_intra=False -> wm_ttt_n_params_updated == 0 & intra_wm_ttt == 0.0
    for mode in ("M0_frozen", "M2_inter_only"):
        m = source_wm_model.clone_fresh_for_stream(
            ablation_mode=mode,
            config_overrides={
                "min_support_per_class": 3,
                "refit_every_early": 6,
                "triview_epochs": 3,
                "refit_epochs": 3,
                "refit_epochs_max": 4,
                "shot_mil_cold_epochs": 4,
                "shot_mil_oof_epochs": 3,
                "shot_mil_ens_epochs": 3,
                "use_rsi_accept_gate": False,
            },
        )
        if mode == "M2_inter_only":
            stream = _make_synthetic_wm_dataset(n_disrupt=4, n_normal=6, n_steps=64, seed=506)
            for rk, (sd_s, wt_s, out_s) in enumerate(stream, start=1):
                ro_s = m.score_shot(sd_s, wm_targets=wt_s)
                m.reveal_and_update(
                    sd_s,
                    wm_targets=wt_s,
                    is_disrupt=out_s["is_disrupt"],
                    down_time=out_s["down_time"],
                    risk_out=ro_s,
                    shot_id=out_s["shot"],
                    rank=rk,
                )
            assert m.version >= 1
            assert m.proto_mem.size > 0
            assert m.efd.n_normal_shots == 6

        out = m.score_shot(sd, wm_targets=wt)
        ft = out.fast_state_trace
        assert ft["wm_ttt_n_params_updated"] == 0
        assert ft["wm_ttt_n_steps"] == 0
        assert ft["wm_ttt_delta_l2_norm"] == 0.0
        assert float(np.max(np.abs(out.intra_wm_ttt))) == 0.0
        assert float(np.max(np.abs(out.intra_fast_delta))) == 0.0
        assert out.attn_wm_to_paths is None
        if mode == "M0_frozen":
            assert float(np.max(np.abs(out.inter_slow))) == 0.0
            assert ft["mem_size"] == 0
            assert ft["efd_n_normal_shots"] == 0
        sum3 = out.jtext_core_logit + out.intra_wm_ttt + out.inter_slow
        assert float(np.max(np.abs(sum3 - out.total_logit))) < 1e-12
        assert m.frozen_backbone_fingerprint() == fp_init

    # M1 & M3: active TTT -> >= 50k updated params, delta_l2_norm > 0, byte-exact 0.0 restore
    for mode in ("M1_intra_wm_ttt_only", "M3_full_wm_dual"):
        m = source_wm_model.clone_fresh_for_stream(
            ablation_mode=mode,
            config_overrides={
                "min_support_per_class": 3,
                "refit_every_early": 6,
                "triview_epochs": 3,
                "refit_epochs": 3,
                "refit_epochs_max": 4,
                "shot_mil_cold_epochs": 4,
                "shot_mil_oof_epochs": 3,
                "shot_mil_ens_epochs": 3,
                "use_rsi_accept_gate": False,
            },
        )
        if mode == "M3_full_wm_dual":
            stream = _make_synthetic_wm_dataset(n_disrupt=4, n_normal=6, n_steps=64, seed=507)
            for rk, (sd_s, wt_s, out_s) in enumerate(stream, start=1):
                ro_s = m.score_shot(sd_s, wm_targets=wt_s)
                m.reveal_and_update(
                    sd_s,
                    wm_targets=wt_s,
                    is_disrupt=out_s["is_disrupt"],
                    down_time=out_s["down_time"],
                    risk_out=ro_s,
                    shot_id=out_s["shot"],
                    rank=rk,
                )
            assert m.version >= 1
        else:
            # M1 use_slow_inter=False: reveal_and_update must keep inter_slow == 0.0
            stream = _make_synthetic_wm_dataset(n_disrupt=3, n_normal=4, n_steps=64, seed=508)
            for rk, (sd_s, wt_s, out_s) in enumerate(stream, start=1):
                ro_s = m.score_shot(sd_s, wm_targets=wt_s)
                upd = m.reveal_and_update(
                    sd_s,
                    wm_targets=wt_s,
                    is_disrupt=out_s["is_disrupt"],
                    down_time=out_s["down_time"],
                    risk_out=ro_s,
                    shot_id=out_s["shot"],
                    rank=rk,
                )
                assert upd["refit_happened"] is False
            assert m.version == 0

        theta_before = {n: p.detach().clone() for n, p in m.net.named_parameters()}
        req_before = {n: bool(p.requires_grad) for n, p in m.net.named_parameters()}

        out = m.score_shot(sd, wm_targets=wt)
        ft = out.fast_state_trace
        assert ft["wm_ttt_n_params_updated"] >= 65_000
        assert ft["wm_ttt_n_steps"] >= 1
        assert ft["wm_ttt_delta_l2_norm"] > 0.0
        assert ft["wm_residual_energy_peak"] > 0.0
        assert out.wm_group_scores.shape == (110, N_WM_GROUPS)
        assert out.wm_channel_residual_23.shape == (110, N_WM_CHANNELS)
        assert out.attn_wm_to_paths is not None
        assert out.attn_wm_to_paths.shape == (110, N_TOKENS_V5)
        np.testing.assert_allclose(out.attn_wm_to_paths.sum(axis=-1), 1.0, atol=1e-5)

        max_drift = max(
            float((p.detach() - theta_before[n]).abs().max().item()) for n, p in m.net.named_parameters()
        )
        assert max_drift == 0.0
        for n, p in m.net.named_parameters():
            assert bool(p.requires_grad) == req_before[n]
        assert m.frozen_backbone_fingerprint() == fp_init

        if mode == "M1_intra_wm_ttt_only":
            assert float(np.max(np.abs(out.inter_slow))) == 0.0
            assert ft["mem_size"] == 0
            assert ft["efd_n_normal_shots"] == 0
            assert out.mem_delta_logit is not None
            assert float(np.max(np.abs(out.mem_delta_logit))) == 0.0
        sum3 = out.jtext_core_logit + out.intra_wm_ttt + out.inter_slow
        assert float(np.max(np.abs(sum3 - out.total_logit))) < 1e-12


def test_wm_cross_shot_prefix_causality_and_module_a_b_c_d(
    source_wm_model: PhysTTWMModel,
) -> None:
    """Verify Module A (PLR + MultiScaleCtx), Module C (EFD + TabR Memory), and Module D (FLS + FP-Crossing)."""
    # 1. Module A: J-TEXT knots strictly monotonic + multi-scale context prefix truncation invariance
    tok = source_wm_model.net.tokenizer
    assert isinstance(tok, PLRPhysicsTokenizer)
    knots = tok.jtext_feature_knots.detach().cpu().numpy()
    assert knots.shape == (N_FEATURES_V5, tok.n_bins + 1)
    assert np.all(np.isfinite(knots))
    assert np.all(np.diff(knots, axis=1) > 0.0)

    torch.manual_seed(11)
    s_path = torch.randn(2, 180, 5, device=source_wm_model.device)
    s_glob = torch.randn(2, 180, device=source_wm_model.device)
    x_as = torch.randn(2, 180, N_FEATURES_V5, device=source_wm_model.device)
    ms_full = compute_causal_multiscale_ctx_torch(s_path, s_glob, x_as)
    for t_cut in (10, 25, 65, 140):
        ms_pref = compute_causal_multiscale_ctx_torch(s_path[:, :t_cut], s_glob[:, :t_cut], x_as[:, :t_cut])
        assert float((ms_pref - ms_full[:, :t_cut]).abs().max().item()) < 1e-6

    # 2. Cross-shot prefix invariance + Module C/D verification across two diverging M3 streams
    overrides = {
        "min_support_per_class": 3,
        "refit_every_early": 6,
        "triview_epochs": 3,
        "refit_epochs": 3,
        "refit_epochs_max": 4,
        "shot_mil_cold_epochs": 4,
        "shot_mil_oof_epochs": 3,
        "shot_mil_ens_epochs": 3,
        "use_rsi_accept_gate": False,
    }
    m_a = source_wm_model.clone_fresh_for_stream(ablation_mode="M3_full_wm_dual", config_overrides=overrides)
    m_b = source_wm_model.clone_fresh_for_stream(ablation_mode="M3_full_wm_dual", config_overrides=overrides)

    prefix_shots = _make_synthetic_wm_dataset(n_disrupt=5, n_normal=6, n_steps=64, seed=701)
    probe_sd, probe_wt, _ = _make_synthetic_wm_shot(np.random.default_rng(702), n_steps=96, is_disrupt=True)

    fls_leads: list[float] = []
    for rk, (sd_s, wt_s, out_s) in enumerate(prefix_shots, start=1):
        ro_a = m_a.score_shot(sd_s, wm_targets=wt_s)
        ro_b = m_b.score_shot(sd_s, wm_targets=wt_s)
        kind_s = "FP" if (not out_s["is_disrupt"] and rk == 2) else None
        alarm_s = 12 if kind_s == "FP" else None
        up_a = m_a.reveal_and_update(
            sd_s,
            wm_targets=wt_s,
            is_disrupt=out_s["is_disrupt"],
            down_time=out_s["down_time"],
            risk_out=ro_a,
            outcome_kind=kind_s,
            alarm_idx=alarm_s,
            shot_id=out_s["shot"],
            rank=rk,
        )
        up_b = m_b.reveal_and_update(
            sd_s,
            wm_targets=wt_s,
            is_disrupt=out_s["is_disrupt"],
            down_time=out_s["down_time"],
            risk_out=ro_b,
            outcome_kind=kind_s,
            alarm_idx=alarm_s,
            shot_id=out_s["shot"],
            rank=rk,
        )
        if up_a["fls_onset_ms"] is not None:
            fls_leads.append(float(up_a["fls_onset_ms"]))
        assert up_a["mem_size"] == up_b["mem_size"]
        assert up_a["efd_n_normal_shots"] == up_b["efd_n_normal_shots"]

    # Score probe at identical prefix k before stream B continues with distinct future shots
    out_probe_a = m_a.score_shot(probe_sd, wm_targets=probe_wt)
    out_probe_b = m_b.score_shot(probe_sd, wm_targets=probe_wt)
    np.testing.assert_allclose(out_probe_a.total_logit, out_probe_b.total_logit, atol=1e-6)
    np.testing.assert_allclose(out_probe_a.inter_slow, out_probe_b.inter_slow, atol=1e-6)
    assert m_a.proto_mem.size > 0 and m_a.proto_mem.size <= 4096
    assert m_a.efd.n_normal_shots == 6
    assert all(25.0 <= v <= 300.0 for v in fls_leads)
    # Check FP-crossing shot received fp_crossing_weight (2.0x) and TriView FP flag
    assert abs(float(m_a.cfg.fp_crossing_weight) - 2.0) < 1e-6
    fp_recs = [r for r in m_a._triview_records if getattr(r, "is_fp", False)]
    assert len(fp_recs) >= 1
    assert len(m_a._triview_fold_bundles) >= 2
    assert len(m_b._triview_fold_bundles) == len(m_a._triview_fold_bundles)
    assert len(m_a._triview_fold_bundles[0]) == 2
    assert len(m_a._v1_oof_states) >= 2
    assert len(m_b._v1_oof_states) == len(m_a._v1_oof_states)
    assert abs(float(m_a._v1_q84_oof_n) - float(m_b._v1_q84_oof_n)) < 1e-6
    assert abs(float(m_a._mil_q84_oof_n) - float(m_b._mil_q84_oof_n)) < 1e-6
    # Every view in Tri-View slow ensemble has strictly positive k_w & < 1e-6 prefix truncation causality
    x_long_tv = torch.randn(1, 600, N_TRIVIEW_M3_DIM, device=m_a.device)
    for (vn_a, _, net_a), (vn_b, _, net_b) in zip(m_a._triview_fold_bundles[0], m_b._triview_fold_bundles[0]):
        assert vn_a == vn_b
        assert float(net_a.k_w.min().item()) > 0.0
        np.testing.assert_allclose(
            net_a.k_w.detach().cpu().numpy(),
            net_b.k_w.detach().cpu().numpy(),
            atol=1e-6,
        )
        net_a.eval()
        with torch.no_grad():
            y_full_v = net_a.forward_seq(x_long_tv)
            for tc_m in (10, 20, 25, 65, 180, 512, 545):
                y_pref_v = net_a.forward_seq(x_long_tv[:, :tc_m])
                assert float((y_pref_v - y_full_v[:, :tc_m]).abs().max().item()) < 1e-6
    # Legacy ShotMILCausalTransformerAdapter keeps < 1e-6 prefix causality too
    assert m_a.net.head.slow_shot_mil is not None
    mil_mod: ShotMILCausalTransformerAdapter = m_a.net.head.slow_shot_mil
    mil_mod.eval()
    x_long = torch.randn(1, 600, N_FEATURES_V5 + 3 + N_WM_CHANNELS, device=m_a.device)
    with torch.no_grad():
        y_long = mil_mod(x_long)
        for tc_m in (10, 20, 25, 65, 180, 512, 545):
            y_pref = mil_mod(x_long[:, :tc_m])
            assert float((y_pref - y_long[:, :tc_m]).abs().max().item()) < 1e-6

    # Diverge stream B with future shots AFTER probe -> stream A probe result remains unaffected
    fut_shots = _make_synthetic_wm_dataset(n_disrupt=3, n_normal=4, n_steps=64, seed=703)
    for rk, (sd_s, wt_s, out_s) in enumerate(fut_shots, start=len(prefix_shots) + 1):
        ro_b = m_b.score_shot(sd_s, wm_targets=wt_s)
        m_b.reveal_and_update(
            sd_s,
            wm_targets=wt_s,
            is_disrupt=out_s["is_disrupt"],
            down_time=out_s["down_time"],
            risk_out=ro_b,
            shot_id=out_s["shot"] + 5000,
            rank=rk,
        )
    out_probe_a_after = m_a.score_shot(probe_sd, wm_targets=probe_wt)
    np.testing.assert_allclose(out_probe_a.total_logit, out_probe_a_after.total_logit, atol=1e-7)


# ---------------------------------------------------------------------------
# 4. Synthetic Physics Controls: Calibration Drift vs Breakdown Disruption
# ---------------------------------------------------------------------------


def test_wm_synthetic_calibration_drift_vs_physics_breakdown(
    source_wm_model: PhysTTWMModel,
) -> None:
    m0 = source_wm_model.clone_fresh_for_stream(ablation_mode="M0_frozen")
    m1 = source_wm_model.clone_fresh_for_stream(
        ablation_mode="M1_intra_wm_ttt_only",
        config_overrides={"ttt_lr": 0.01, "ttt_lambda_anchor": 0.01, "ttt_max_updates": 10},
    )

    # (A) Safe steady-state calibration drift shot: moderate constant offset in dx_obs, calm X_65
    rng_a = np.random.default_rng(2027)
    n_s = 160
    sd_drift, wt_drift, _ = _make_synthetic_wm_shot(
        rng_a, n_steps=n_s, is_disrupt=False, dx_offset=1.05, ip_band="low"
    )
    o_drift_m0 = m0.score_shot(sd_drift, wm_targets=wt_drift)
    o_drift_m1 = m1.score_shot(sd_drift, wm_targets=wt_drift)
    ft_a = o_drift_m1.fast_state_trace
    assert ft_a["wm_ttt_n_steps"] >= 2
    assert ft_a["wm_ttt_loss_final"] < ft_a["wm_ttt_loss_init"]
    # Late-shot residual energy drops after TTT adaptation on steady drift
    assert float(np.mean(o_drift_m1.wm_residual_energy[80:])) < float(np.mean(o_drift_m1.wm_residual_energy[5:20]))
    # Does not trigger spurious false alarm relative to M0
    assert float(np.max(o_drift_m1.total_logit[80:])) <= float(np.max(o_drift_m0.total_logit[80:])) + 0.35

    # (B) Sudden 16ms physics-law breakdown shot: calm early phase [0..70), sudden breakdown [70..160)
    rng_b = np.random.default_rng(2028)
    sd_brk, wt_brk, _ = _make_synthetic_wm_shot(rng_b, n_steps=n_s, is_disrupt=False, dx_offset=0.0)
    mono = np.asarray(MONOTONE_CONSTRAINTS_V5, dtype=np.float32)
    X_b = sd_brk.X.copy()
    ramp_b = np.linspace(0.4, 3.6, n_s - 70, dtype=np.float32)
    X_b[70:, mono > 0] += ramp_b[:, None] * 0.85
    sd_brk = PhysV5ShotData(
        times_grid=sd_brk.times_grid,
        X=X_b,
        vde_power=np.maximum(X_b[:, IDX_FEAT_VDE_POWER], 0.0),
        coherence=np.where(np.arange(n_s) >= 70, 2.5, sd_brk.coherence).astype(np.float32),
        fault_masks=sd_brk.fault_masks,
        ip_init_A=sd_brk.ip_init_A,
        ip_band="mid",
    )
    dx_b = wt_brk.dx_obs.copy()
    dx_b[70:, :] += 4.5
    wt_brk = WorldModelTargets(
        horizon_ms=wt_brk.horizon_ms,
        stride=wt_brk.stride,
        dx_obs=dx_b,
        valid_obs=wt_brk.valid_obs,
        dx_fut=wt_brk.dx_fut,
        valid_fut=wt_brk.valid_fut,
        t_grid_ms=wt_brk.t_grid_ms,
    )

    o_brk_m0 = m0.score_shot(sd_brk, wm_targets=wt_brk)
    o_brk_m1 = m1.score_shot(sd_brk, wm_targets=wt_brk)
    ft_b = o_brk_m1.fast_state_trace

    # Quiet-phase anti-absorption freeze activates at breakdown
    assert int(np.max(ft_b["anchor_frozen_trace"][70:])) == 1
    assert float(np.max(o_brk_m1.wm_residual_energy[75:])) > float(np.max(o_drift_m1.wm_residual_energy[75:])) * 1.5
    assert float(np.max(o_brk_m1.wm_channel_residual_23[75:])) > float(
        np.max(o_drift_m1.wm_channel_residual_23[75:])
    ) * 1.5
    # Residual precursor lifts breakdown logit above M0 AND well above steady calibration drift
    assert float(np.mean(o_brk_m1.total_logit[75:])) > float(np.mean(o_brk_m0.total_logit[75:])) + 0.35
    assert float(np.max(o_brk_m1.total_logit[75:])) > float(np.max(o_drift_m1.total_logit[75:])) + 0.8

    # (C) Extreme 1-step 20x sensor glitch immunity on a calm normal shot
    rng_c = np.random.default_rng(2029)
    sd_glitch, wt_glitch, _ = _make_synthetic_wm_shot(rng_c, n_steps=n_s, is_disrupt=False, dx_offset=0.0)
    dx_g = wt_glitch.dx_obs.copy()
    glitch_chs = [11, 12, 13, 14]
    dx_g[28, glitch_chs] += 20.0
    dx_g[72, glitch_chs] -= 20.0
    wt_glitch = WorldModelTargets(
        horizon_ms=wt_glitch.horizon_ms,
        stride=wt_glitch.stride,
        dx_obs=dx_g,
        valid_obs=wt_glitch.valid_obs,
        dx_fut=wt_glitch.dx_fut,
        valid_fut=wt_glitch.valid_fut,
        t_grid_ms=wt_glitch.t_grid_ms,
    )
    o_glitch_m0 = m0.score_shot(sd_glitch, wm_targets=wt_glitch)
    o_glitch_m1 = m1.score_shot(sd_glitch, wm_targets=wt_glitch)
    ft_g = o_glitch_m1.fast_state_trace
    # Persistence EWMA + soft saturation keep glitch residual peak strictly below sustained breakdown
    assert ft_g["wm_residual_energy_peak"] < ft_b["wm_residual_energy_peak"] * 0.85
    # Isolated 1-step glitch must not permanently latch anchor_frozen_trace on later calm chunks
    assert int(np.min(ft_g["anchor_frozen_trace"][90:])) == 0
    assert ft_g["wm_ttt_n_steps"] >= 2
    # Device-invariant non-negative [WM-RES] never goes negative
    assert np.all(o_brk_m1.fast_ood_logit >= -1e-6)
    assert np.all(o_glitch_m1.fast_ood_logit >= -1e-6)
    # Must not produce spurious false alarm spike relative to M0 or sustained breakdown
    assert float(np.max(o_glitch_m1.total_logit[25:])) <= float(np.max(o_glitch_m0.total_logit[25:])) + 0.45
    assert float(np.mean(o_brk_m1.total_logit[75:])) > float(np.max(o_glitch_m1.total_logit[25:])) + 0.5


# ---------------------------------------------------------------------------
# 5. RTX 3070 CUDA Verification: Meta-TTT + Forward TTT + Dual-Task Refit + Save/Load
# ---------------------------------------------------------------------------


def test_wm_cuda_meta_ttt_forward_ttt_dual_refit_oof_and_save_load(
    source_wm_model: PhysTTWMModel,
    tmp_path: Path,
) -> None:
    assert torch.cuda.is_available(), "CUDA GPU is required for PhysTT-WM verification"
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # 1. Explicit CUDA Meta-TTT step check
    model = source_wm_model.clone_fresh_for_stream(
        ablation_mode="M3_full_wm_dual",
        config_overrides={
            "rsi_cap_n0": 6,
            "rsi_cap_nmax": 20,
            "min_support_per_class": 3,
            "refit_every_early": 8,
            "triview_epochs": 3,
            "refit_epochs": 3,
            "refit_epochs_max": 4,
            "shot_mil_cold_epochs": 4,
            "shot_mil_oof_epochs": 3,
            "shot_mil_ens_epochs": 3,
            "use_rsi_accept_gate": False,
        },
    )
    assert model.device.type == "cuda"
    fp_init = model.frozen_backbone_fingerprint()

    # Verify first-order Meta-TTT step runs cleanly on CUDA with finite grads
    ep_shots = _make_synthetic_wm_dataset(n_disrupt=3, n_normal=3, n_steps=56, seed=901)
    eps = [
        model._build_shot_meta_episode(
            sd.X,
            sd.fault_masks,
            wt.dx_obs,
            wt.valid_obs,
            wt.dx_fut,
            wt.valid_fut,
            sd.times_grid,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            fls_onset_ms=120.0,
            ep_len=48,
            cfg=model.cfg,
        )
        for sd, wt, out in ep_shots
    ]
    ep_batch = {k: torch.from_numpy(np.stack([e[k] for e in eps], axis=0)).to(model.device) for k in eps[0]}
    model.net.unfreeze_all_for_pretraining()
    l_meta, m_pre, m_post = model._compute_first_order_meta_ttt_loss(ep_batch)
    assert torch.isfinite(l_meta)
    assert math.isfinite(m_pre) and math.isfinite(m_post)
    l_meta.backward()
    model.net.zero_grad(set_to_none=True)
    # Reload pristine state & freeze backbone before online stream
    model = source_wm_model.clone_fresh_for_stream(
        ablation_mode="M3_full_wm_dual",
        config_overrides={
            "rsi_cap_n0": 6,
            "rsi_cap_nmax": 20,
            "min_support_per_class": 3,
            "refit_every_early": 8,
            "triview_epochs": 3,
            "refit_epochs": 3,
            "refit_epochs_max": 4,
            "shot_mil_cold_epochs": 4,
            "shot_mil_oof_epochs": 3,
            "shot_mil_ens_epochs": 3,
            "use_rsi_accept_gate": False,
        },
    )

    # 2. Online chronological stream + T6_smooth_oof_logit_pid + dual-task slow refit
    tcfg = ThresholdConfig(policy_name="T6_smooth_oof_logit_pid", use_regime_bands=False)
    policy = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg,
        source_peaks=model.source_normal_peaks_,
        source_normal_mean=model.source_normal_mean_,
        source_normal_std=model.source_normal_std_,
    )
    stream = _make_synthetic_wm_dataset(n_disrupt=8, n_normal=12, n_steps=68, seed=902)
    refit_tels: list[dict[str, Any]] = []
    recal_total = 0

    for rank, (sd, wt, out) in enumerate(stream, start=1):
        lock_info = policy.lock(rank, ip_band="unknown")
        rout = model.score_shot(sd, wm_targets=wt, ip_band="unknown", tau_watch=float(lock_info.get("tau_watch", 0.0)))
        tres = policy.score_shot(
            rout.total_logit, sd.times_grid, vde_power=sd.vde_power, coherence=sd.coherence, ip_band="unknown"
        )
        policy.reveal_and_update(
            is_disrupt=out["is_disrupt"],
            peak_margin=tres.peak_margin,
            triggered=(tres.alarm_time is not None),
            ip_band="unknown",
            rank=rank,
            shot_id=out["shot"],
            times=sd.times_grid if not out["is_disrupt"] else None,
            scores=rout.total_logit if not out["is_disrupt"] else None,
            X=sd.X if not out["is_disrupt"] else None,
            vde_power=sd.vde_power if not out["is_disrupt"] else None,
            coherence=sd.coherence if not out["is_disrupt"] else None,
            alarm_idx=tres.alarm_idx,
            model_version=model.version,
        )
        upd = model.reveal_and_update(
            sd,
            wm_targets=wt,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            alarm_idx=tres.alarm_idx,
            shot_id=out["shot"],
            rank=rank,
            ip_band="unknown",
        )
        if upd["refit_happened"]:
            refit_tels.append(model.last_refit_telemetry)
            recal_total += int(policy.recalibrate(model.make_oof_scorer(), int(upd["version"])))

    torch.cuda.synchronize()
    assert model.version >= 1
    assert len(refit_tels) >= 1
    assert len(model._triview_fold_bundles) == 3
    assert all(len(b) == 2 for b in model._triview_fold_bundles)
    assert len(model._v1_oof_states) == 3
    assert math.isfinite(float(model._v1_q84_oof_n))
    assert math.isfinite(float(model._mil_q84_oof_n))
    assert recal_total > 0
    assert model.frozen_backbone_fingerprint() == fp_init

    # 2b. Causal OOF gate (`use_rsi_accept_gate=True`) + persistent fold consistency
    m_gate = source_wm_model.clone_fresh_for_stream(
        ablation_mode="M3_full_wm_dual",
        config_overrides={
            "rsi_cap_n0": 6,
            "rsi_cap_nmax": 20,
            "min_support_per_class": 3,
            "refit_every_early": 8,
            "triview_epochs": 3,
            "refit_epochs": 3,
            "refit_epochs_max": 4,
            "shot_mil_cold_epochs": 4,
            "shot_mil_oof_epochs": 3,
            "shot_mil_ens_epochs": 3,
            "use_rsi_accept_gate": True,
        },
    )
    for rank, (sd, wt, out) in enumerate(stream[:12], start=1):
        rout_g = m_gate.score_shot(sd, wm_targets=wt, ip_band="unknown")
        m_gate.reveal_and_update(
            sd,
            wm_targets=wt,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout_g,
            shot_id=out["shot"],
            rank=rank,
            ip_band="unknown",
        )
    assert m_gate.frozen_backbone_fingerprint() == fp_init

    # 3. Forward TTT latency (M3 full V1+DualView+TTT < 70 ms, M1 150-step < 30 ms) & peak VRAM (< 4.5 GB)
    sd_300, wt_300, _ = _make_synthetic_wm_shot(np.random.default_rng(300), n_steps=300, is_disrupt=True)
    for _ in range(3):
        model.score_shot(sd_300, wm_targets=wt_300)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(8):
        out_300 = model.score_shot(sd_300, wm_targets=wt_300)
    torch.cuda.synchronize()
    ms_per_shot = (time.perf_counter() - t0) * 1000.0 / 8.0
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024.0**3))
    assert ms_per_shot < 70.0, f"300-step M3 (V1+DualView+TTT) CUDA inference too slow: {ms_per_shot:.2f} ms"
    assert peak_vram_gb < 4.5, f"Peak VRAM exceeded 4.5 GB: {peak_vram_gb:.2f} GB"
    assert np.all(np.isfinite(out_300.total_logit))
    assert out_300.fast_state_trace["wm_ttt_n_params_updated"] >= 65_000
    assert out_300.fast_state_trace["wm_ttt_delta_l2_norm"] > 0.0

    m1_lat = source_wm_model.clone_fresh_for_stream(ablation_mode="M1_intra_wm_ttt_only")
    sd_150, wt_150, _ = _make_synthetic_wm_shot(np.random.default_rng(150), n_steps=150, is_disrupt=True)
    for _ in range(2):
        m1_lat.score_shot(sd_150, wm_targets=wt_150)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(8):
        m1_lat.score_shot(sd_150, wm_targets=wt_150)
    torch.cuda.synchronize()
    ms_m1_150 = (time.perf_counter() - t1) * 1000.0 / 8.0
    assert ms_m1_150 < 30.0, f"150-step M1 WM-TTT CUDA inference too slow: {ms_m1_150:.2f} ms"

    # 4. Save / Load parity
    ckpt_wm = tmp_path / "phystt_wm.pt"
    source_wm_model.save(ckpt_wm)
    reloaded_fresh = build_phystt_wm_model()
    assert reloaded_fresh.frozen_backbone_fingerprint() != ""
    loaded_wm = PhysTTWMModel.load(ckpt_wm, ablation_mode="M3_full_wm_dual")
    assert loaded_wm.frozen_backbone_fingerprint() == fp_init

    m3_src = source_wm_model.clone_fresh_for_stream(ablation_mode="M3_full_wm_dual")
    o_a = m3_src.score_shot(sd_300, wm_targets=wt_300)
    o_b = loaded_wm.score_shot(sd_300, wm_targets=wt_300)
    np.testing.assert_allclose(o_a.total_logit, o_b.total_logit, atol=1e-6)

    # 5. Standalone Tri-View Modules (D=105 M2 & D=110 M3) strict < 1e-6 prefix truncation causality
    for d_tv in (N_TRIVIEW_M2_DIM, N_TRIVIEW_M3_DIM):
        med_t = np.zeros(d_tv, dtype=np.float32)
        iqr_t = np.ones(d_tv, dtype=np.float32)
        knots_t = np.linspace(-2.5, 2.5, 9, dtype=np.float32)[None, :].repeat(d_tv, axis=0)
        x_tv = torch.randn(1, 600, d_tv, device=model.device)
        for mod_cls in (CausalTransformerV2, FTGroupTransformerV2, RealMLPPLEV2):
            tv_m = mod_cls(d_tv, med_t, iqr_t, knots_t).to(model.device).eval()
            with torch.no_grad():
                for p in tv_m.parameters():
                    if float(p.abs().max().item()) == 0.0:
                        p.normal_(0.0, 0.05)
                y_f = tv_m.forward_seq(x_tv)
                for tc_tv in (10, 20, 25, 65, 180, 512, 545):
                    y_p = tv_m.forward_seq(x_tv[:, :tc_tv])
                    assert float((y_p - y_f[:, :tc_tv]).abs().max().item()) < 1e-6


def test_wm_existing_v4_checkpoints_strict_load_and_isolation() -> None:
    """Verify all 4 saved v4 checkpoints load with `strict=True` and preserve `M0/M1/M2/M3` invariants."""
    ckpt_dir = Path(__file__).resolve().parents[1] / "results_transformer_v8_wm" / "checkpoints"
    ckpts = [
        ckpt_dir / "phystt_wm_h10_jtext.pt",
        ckpt_dir / "phystt_wm_h16_jtext.pt",
        ckpt_dir / "phystt_wm_h16_s4_jtext.pt",
        ckpt_dir / "phystt_wm_h20_jtext.pt",
    ]
    present = [p for p in ckpts if p.exists()]
    if not present:
        pytest.skip("v4 checkpoints not present locally")

    rng = np.random.default_rng(1234)
    sd, wt, _ = _make_synthetic_wm_shot(rng, n_steps=120, is_disrupt=True, horizon_ms=20, stride=5)
    for p in present:
        m0 = PhysTTWMModel.load(p, ablation_mode="M0_frozen")
        m1 = PhysTTWMModel.load(p, ablation_mode="M1_intra_wm_ttt_only")
        m2 = PhysTTWMModel.load(p, ablation_mode="M2_inter_only")
        m3 = PhysTTWMModel.load(p, ablation_mode="M3_full_wm_dual")
        assert m2.cfg.use_v1_pathway_slow is True and m3.cfg.use_v1_pathway_slow is True
        assert m3.cfg.triview_w_ft_group == 0.0 and abs(m3.cfg.m3_intra_late_scale - 0.38) < 1e-9
        assert m3.frozen_backbone_fingerprint() == m0.frozen_backbone_fingerprint()
        o0 = m0.score_shot(sd, wm_targets=wt)
        o1 = m1.score_shot(sd, wm_targets=wt)
        o2 = m2.score_shot(sd, wm_targets=wt)
        o3 = m3.score_shot(sd, wm_targets=wt)
        assert float(np.max(np.abs(o0.intra_wm_ttt))) == 0.0
        assert float(np.max(np.abs(o0.inter_slow))) == 0.0
        assert float(np.max(np.abs(o1.inter_slow))) == 0.0
        assert float(np.max(np.abs(o2.intra_wm_ttt))) == 0.0
        assert o1.fast_state_trace["wm_ttt_n_params_updated"] >= 65_000
        assert o3.fast_state_trace["wm_ttt_n_params_updated"] >= 65_000
        for oo in (o0, o1, o2, o3):
            assert float(np.max(np.abs((oo.jtext_core_logit + oo.intra_wm_ttt + oo.inter_slow) - oo.total_logit))) < 1e-12

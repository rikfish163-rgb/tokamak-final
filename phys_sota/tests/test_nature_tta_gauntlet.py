"""Unit and behavioral verification tests for `phys_sota.nature_tta_gauntlet`."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from adaptive_transfer.data_io import ShotOutcome
from phys_sota.nature_tta_gauntlet import (
    CANONICAL_ARMS,
    TTA_ARM_SPECS,
    BifurcationBenchmarkConfig,
    TTAGauntletConfig,
    _score_bifurcation_trajectory,
    _train_bifurcation_source_model,
    compute_precursor_absorption_metrics,
    compute_source_fisher_diagonal,
    run_bifurcation_benchmark,
    score_shot_tta_arm,
    select_arm_named_params,
    simulate_fold_bifurcation_dataset,
)
from phys_sota.phys_transformer_wm import (
    N_WM_CHANNELS,
    PhysTTWMConfig,
    PhysTTWMModel,
    train_phystt_wm_source,
)
from phys_sota.physics_features import IDX_FEAT_COHERENCE, IDX_FEAT_VDE_POWER
from phys_sota.physics_theorems import (
    MONOTONE_CONSTRAINTS_V5,
    N_FEATURES_V5,
    PhysV5ShotData,
)
from phys_sota.world_model_targets import WorldModelTargets


def _make_synthetic_shot(
    rng: np.random.Generator,
    *,
    n_steps: int = 144,
    is_disrupt: bool = True,
    start_time: float = 0.20,
    horizon_ms: int = 20,
    stride: int = 5,
    dx_offset: float = 0.25,
) -> tuple[PhysV5ShotData, WorldModelTargets, dict[str, Any]]:
    dt_sec = float(stride) * 1e-3
    times = start_time + np.arange(n_steps, dtype=np.float64) * dt_sec
    X = rng.normal(0.0, 0.22, size=(n_steps, N_FEATURES_V5)).astype(np.float32)
    mono = np.asarray(MONOTONE_CONSTRAINTS_V5, dtype=np.float32)
    # Give a clear quiet flat-top followed by a precursor ramp so both quiet-gated and entropy arms trigger
    X[:, mono > 0] = -np.abs(X[:, mono > 0]) * 0.45 - 0.35
    X[:, mono < 0] = np.abs(X[:, mono < 0]) * 0.45 + 0.35

    d_steps = max(1, (int(horizon_ms) + int(stride) - 1) // int(stride))
    dx_obs = rng.normal(dx_offset, 0.20, size=(n_steps, N_WM_CHANNELS)).astype(np.float32)
    valid_obs = np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32)
    valid_obs[:d_steps, :] = 0.0
    dx_obs[:d_steps, :] = 0.0

    dx_fut = rng.normal(dx_offset, 0.20, size=(n_steps, N_WM_CHANNELS)).astype(np.float32)
    valid_fut = np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32)
    if n_steps > d_steps:
        valid_fut[-d_steps:, :] = 0.0
        dx_fut[-d_steps:, :] = 0.0

    down_time = None
    if is_disrupt:
        ramp_len = min(40, max(16, n_steps // 3))
        ramp = np.linspace(0.0, 4.2, ramp_len, dtype=np.float32)
        for j, m in enumerate(MONOTONE_CONSTRAINTS_V5):
            if m == 1:
                X[-ramp_len:, j] += ramp * (0.9 + 0.2 * rng.random())
            elif m == -1:
                X[-ramp_len:, j] -= ramp * (0.9 + 0.2 * rng.random())
        dx_obs[-ramp_len:, :] += (ramp[:, None] * 1.25).astype(np.float32)
        dx_fut[-ramp_len:, :] += (ramp[:, None] * 1.25).astype(np.float32)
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
        ip_init_A=420_000.0,
        ip_band="mid",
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
    return sd, wt, {"is_disrupt": bool(is_disrupt), "down_time": down_time, "shot": int(rng.integers(1000, 99999))}


def _slice_shot(sd: PhysV5ShotData, wt: WorldModelTargets, n: int) -> tuple[PhysV5ShotData, WorldModelTargets]:
    sd_t = PhysV5ShotData(
        times_grid=sd.times_grid[:n].copy(),
        X=sd.X[:n].copy(),
        vde_power=sd.vde_power[:n].copy(),
        coherence=sd.coherence[:n].copy(),
        fault_masks=sd.fault_masks[:n].copy(),
        ip_init_A=sd.ip_init_A,
        ip_band=sd.ip_band,
    )
    wt_t = WorldModelTargets(
        horizon_ms=wt.horizon_ms,
        stride=wt.stride,
        dx_obs=wt.dx_obs[:n].copy(),
        valid_obs=wt.valid_obs[:n].copy(),
        dx_fut=wt.dx_fut[:n].copy(),
        valid_fut=wt.valid_fut[:n].copy(),
        t_grid_ms=wt.t_grid_ms[:n].copy(),
    )
    return sd_t, wt_t


def _mutate_future_suffix(
    sd: PhysV5ShotData, wt: WorldModelTargets, t_cut: int
) -> tuple[PhysV5ShotData, WorldModelTargets]:
    X_m = sd.X.copy()
    X_m[t_cut:] += 45.0
    dx_m = wt.dx_obs.copy()
    dx_m[t_cut:] -= 35.0
    sd_m = PhysV5ShotData(
        times_grid=sd.times_grid.copy(),
        X=X_m,
        vde_power=np.maximum(X_m[:, IDX_FEAT_VDE_POWER], 0.0).astype(np.float32),
        coherence=np.clip(np.abs(X_m[:, IDX_FEAT_COHERENCE]), 0.0, 4.0).astype(np.float32),
        fault_masks=sd.fault_masks.copy(),
        ip_init_A=sd.ip_init_A,
        ip_band=sd.ip_band,
    )
    wt_m = WorldModelTargets(
        horizon_ms=wt.horizon_ms,
        stride=wt.stride,
        dx_obs=dx_m,
        valid_obs=wt.valid_obs.copy(),
        dx_fut=wt.dx_fut.copy(),
        valid_fut=wt.valid_fut.copy(),
        t_grid_ms=wt.t_grid_ms.copy(),
    )
    return sd_m, wt_m


@pytest.fixture(scope="module")
def synthetic_models() -> tuple[PhysTTWMModel, PhysTTWMModel, list[PhysV5ShotData]]:
    rng = np.random.default_rng(77)
    train_shots = [_make_synthetic_shot(rng, n_steps=80, is_disrupt=(i < 6), dx_offset=0.0) for i in range(14)]
    val_shots = [_make_synthetic_shot(rng, n_steps=80, is_disrupt=(i < 3), dx_offset=0.0) for i in range(6)]
    cfg = PhysTTWMConfig(
        horizon_ms=20,
        stride=5,
        pretrain_epochs=4,
        pretrain_batch_size=32,
        pretrain_max_windows=256,
        meta_episode_len=48,
        meta_episodes_per_batch=6,
    )
    base, _ = train_phystt_wm_source(train_shots, config=cfg, val_shots=val_shots)
    m0 = base.clone_fresh_for_stream(ablation_mode="M0_frozen", config_overrides={"horizon_ms": 20, "stride": 5})
    m1 = base.clone_fresh_for_stream(
        ablation_mode="M1_intra_wm_ttt_only", config_overrides={"horizon_ms": 20, "stride": 5}
    )
    return m0, m1, [sd for sd, _, _ in val_shots]


# ---------------------------------------------------------------------------
# 1. Registry & Parameter Scope Invariants
# ---------------------------------------------------------------------------


def test_registry_and_param_scopes(synthetic_models: tuple[PhysTTWMModel, PhysTTWMModel, list[PhysV5ShotData]]) -> None:
    m0, _, _ = synthetic_models
    assert len(CANONICAL_ARMS) == 8
    assert set(CANONICAL_ARMS) == set(TTA_ARM_SPECS.keys())

    n_none = sum(p.numel() for _, p in select_arm_named_params(m0.net, "none"))
    n_norm = sum(p.numel() for _, p in select_arm_named_params(m0.net, "norm"))
    n_b2 = sum(p.numel() for _, p in select_arm_named_params(m0.net, "block2"))
    n_all = sum(p.numel() for _, p in select_arm_named_params(m0.net, "block2_plus_heads"))

    assert n_none == 0
    assert n_norm == 3 * int(m0.cfg.d_model)  # block2.norm_t, norm_p, norm_ff
    assert n_b2 > 60_000
    assert n_all > n_b2 + sum(p.numel() for p in m0.net.wm_head.parameters())


# ---------------------------------------------------------------------------
# 2. Strict Causality (Prefix Truncation + Future-Suffix Invariance) — ALL 8 ARMS
# ---------------------------------------------------------------------------


_CAUSALITY_CASES: list[tuple[str, str]] = [
    (arm, "norm") for arm in CANONICAL_ARMS
] + [
    (arm, "block2") for arm in ("Tent_ICLR21", "SAR_ICLR23", "EATA_ICML22")
]


@pytest.mark.parametrize(("arm", "tent_scope"), _CAUSALITY_CASES)
def test_strict_causality_all_arms(
    synthetic_models: tuple[PhysTTWMModel, PhysTTWMModel, list[PhysV5ShotData]],
    arm: str,
    tent_scope: str,
) -> None:

    m0, m1, src_shots = synthetic_models
    rng = np.random.default_rng(2026)
    sd_full, wt_full, _ = _make_synthetic_shot(rng, n_steps=144, is_disrupt=True, dx_offset=0.35)
    t_cut = 100  # Deliberately mid-chunk AFTER 2 update boundaries (36, 72)

    sd_mut, wt_mut = _mutate_future_suffix(sd_full, wt_full, t_cut)
    sd_trunc, wt_trunc = _slice_shot(sd_full, wt_full, t_cut)

    tta_cfg = TTAGauntletConfig(tent_scope=tent_scope, seed=137)
    fisher = (
        compute_source_fisher_diagonal(m0, src_shots, scope=tent_scope) if arm == "EATA_ICML22" else None
    )

    res_full = score_shot_tta_arm(arm, m0, m1, sd_full, wt_full, tta_cfg=tta_cfg, fisher_diag=fisher, shot_seed=501)
    res_mut = score_shot_tta_arm(arm, m0, m1, sd_mut, wt_mut, tta_cfg=tta_cfg, fisher_diag=fisher, shot_seed=501)
    res_trunc = score_shot_tta_arm(arm, m0, m1, sd_trunc, wt_trunc, tta_cfg=tta_cfg, fisher_diag=fisher, shot_seed=501)

    assert res_full.total_logit.shape == (144,)
    assert res_trunc.total_logit.shape == (t_cut,)
    assert np.all(np.isfinite(res_full.total_logit))

    err_mut = float(np.max(np.abs(res_full.total_logit[:t_cut] - res_mut.total_logit[:t_cut])))
    err_trunc = float(np.max(np.abs(res_full.total_logit[:t_cut] - res_trunc.total_logit)))
    assert err_mut < 1e-4, f"{arm} ({tent_scope}) leaked future suffix: max_err={err_mut}"
    assert err_trunc < 1e-4, f"{arm} ({tent_scope}) violated prefix causality: max_err={err_trunc}"


# ---------------------------------------------------------------------------
# 3. Exact 0.0 Byte-Exact Shot-End Parameter Reset & Non-Zero In-Shot Updates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", CANONICAL_ARMS)
def test_exact_zero_reset_and_nonzero_adaptation_all_arms(
    synthetic_models: tuple[PhysTTWMModel, PhysTTWMModel, list[PhysV5ShotData]],
    arm: str,
) -> None:
    m0, m1, src_shots = synthetic_models
    rng = np.random.default_rng(909)
    sd, wt, _ = _make_synthetic_shot(rng, n_steps=160, is_disrupt=True, dx_offset=0.40)

    tta_cfg = TTAGauntletConfig(tent_scope="norm", seed=137)
    fisher = compute_source_fisher_diagonal(m0, src_shots, scope="norm") if arm == "EATA_ICML22" else None

    target_model = m1 if arm == "PhysTT_WM_M1" else m0
    fp_before = target_model.frozen_backbone_fingerprint()
    all_params = list(target_model.net.parameters())
    all_snap = [p.detach().clone() for p in all_params]

    res = score_shot_tta_arm(arm, m0, m1, sd, wt, tta_cfg=tta_cfg, fisher_diag=fisher, shot_seed=777)

    # Exact 0.0 byte-exact shot-end parameter reset across the ENTIRE network
    assert res.reset_err == 0.0
    assert target_model.frozen_backbone_fingerprint() == fp_before
    for p, p0 in zip(all_params, all_snap):
        assert torch.equal(p.detach(), p0), f"{arm} mutated a parameter permanently!"
        assert p.grad is None, f"{arm} left stale gradient on a parameter!"

    if arm == "M0_frozen":
        assert res.n_updates == 0
        assert res.delta_l2_norm == 0.0
        assert res.n_params_adapted == 0
    else:
        assert res.n_params_adapted > 0, f"{arm} reported 0 adapted params"
        assert res.n_updates > 0, f"{arm} performed 0 gradient updates inside shot!"
        assert res.delta_l2_norm > 0.0, f"{arm} had ||dW||_2 == 0 inside shot!"


# ---------------------------------------------------------------------------
# 4. Direct Precursor Absorption Metric Calculator Verification
# ---------------------------------------------------------------------------


def test_precursor_absorption_metrics_exact_values() -> None:
    t_grid = np.arange(0, 100, dtype=np.float64) * 0.005  # [0.000, 0.495] s
    down_t = 0.500  # Timely eligible: t < 0.470; precursor window [0.350, 0.470)
    z_m0 = np.zeros_like(t_grid)
    z_m0[t_grid >= 0.350] = 4.0

    # Shot 1: arm drops precursor by +1.5 (absorbed)
    z_arm_1 = z_m0.copy()
    z_arm_1[t_grid >= 0.350] = 2.5
    # Shot 2: arm drops precursor by +0.5 (absorbed)
    z_arm_2 = z_m0.copy()
    z_arm_2[t_grid >= 0.350] = 3.5
    # Shot 3: arm elevates precursor by +1.0 (NOT absorbed)
    z_arm_3 = z_m0.copy()
    z_arm_3[t_grid >= 0.350] = 5.0
    # Shot 4: normal shot
    z_m0_n = np.zeros_like(t_grid)
    z_arm_n = np.full_like(t_grid, -0.25)

    pa = compute_precursor_absorption_metrics(
        arm_logits_by_shot={1: z_arm_1, 2: z_arm_2, 3: z_arm_3, 4: z_arm_n},
        m0_logits_by_shot={1: z_m0, 2: z_m0, 3: z_m0, 4: z_m0_n},
        times_by_shot={1: t_grid, 2: t_grid, 3: t_grid, 4: t_grid},
        outcomes_by_shot={
            1: ShotOutcome("EAST", 1, True, down_t, None),
            2: ShotOutcome("EAST", 2, True, down_t, None),
            3: ShotOutcome("EAST", 3, True, down_t, None),
            4: ShotOutcome("EAST", 4, False, None, None),
        },
        deadline_ms=30.0,
        precursor_window_ms=150.0,
    )
    assert pa["precursor_window_n_shots"] == 3
    assert pa["disrupt_eligible_n_shots"] == 3
    # Mean drop across (+1.5, +0.5, -1.0) == +1.0 / 3.0
    assert abs(pa["precursor_window_logit_drop_mean"] - (1.0 / 3.0)) < 1e-9
    assert abs(pa["frac_disrupt_timely_peak_reduced"] - (2.0 / 3.0)) < 1e-9
    assert abs(pa["normal_shots_mean_delta_logit"] - (-0.25)) < 1e-9


# ---------------------------------------------------------------------------
# 5. Part 2 Controllable Fold-Bifurcation Benchmark: Causality, Reset & E2E Smoke
# ---------------------------------------------------------------------------


def test_bifurcation_causality_reset_and_smoke(tmp_path: Path) -> None:
    bcfg = BifurcationBenchmarkConfig(
        n_steps=96,
        d_model=24,
        n_heads=4,
        source_train_traj=24,
        source_val_traj=12,
        train_epochs=3,
        train_batch_size=8,
        chunk_steps=12,
        n_eval_traj_per_cell=12,
        drift_grid=(0.4, 1.0),
        precursor_len_grid=(15, 30),
        seed=42,
    )
    dev = torch.device("cpu")
    model, _ = _train_bifurcation_source_model(bcfg, dev)
    trajs = simulate_fold_bifurcation_dataset(6, drift_magnitude=0.8, precursor_len=25, cfg=bcfg, seed=99)
    tr = next(t for t in trajs if t.is_tipping)

    # Check strict future-suffix invariance & exact 0.0 reset for all 4 bifurcation methods
    t_cut = min(len(tr.obs) - 4, 42)
    tr_mut = type(tr)(
        obs=tr.obs.copy(),
        dx_obs=tr.dx_obs.copy(),
        valid_obs=tr.valid_obs.copy(),
        dx_fut=tr.dx_fut.copy(),
        valid_fut=tr.valid_fut.copy(),
        is_tipping=tr.is_tipping,
        onset_step=tr.onset_step,
        tip_step=tr.tip_step,
        horizon_steps=tr.horizon_steps,
    )
    tr_mut.obs[t_cut:] += 20.0
    tr_mut.dx_obs[t_cut:] -= 15.0

    all_p = list(model.parameters())
    snap_all = [p.detach().clone() for p in all_p]
    for method in ("Static", "Tent", "Naive_WM_TTT", "Quiet_Gated_WM_TTT"):
        z1, n_u, dw, r_err = _score_bifurcation_trajectory(model, tr, method, bcfg, dev)
        z2, _, _, _ = _score_bifurcation_trajectory(model, tr_mut, method, bcfg, dev)
        assert r_err == 0.0
        for p, p0 in zip(all_p, snap_all):
            assert torch.equal(p.detach(), p0), f"Bifurcation {method} leaked weight state!"
        err = float(np.max(np.abs(z1[:t_cut] - z2[:t_cut])))
        assert err < 1e-4, f"Bifurcation {method} leaked future suffix: max_err={err}"
        if method != "Static":
            assert n_u > 0 and dw > 0.0, f"Bifurcation {method} failed to adapt: n_u={n_u}, dw={dw}"

    # End-to-end smoke run saving JSON artifact
    out = run_bifurcation_benchmark(cfg=bcfg, device="cpu", out_dir=tmp_path)
    out_file = tmp_path / "bifurcation_precursor_absorption.json"
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(loaded["phase_diagram"]) == 4  # 2 drifts x 2 precursors
    for cell in loaded["phase_diagram"]:
        for m in ("Static", "Tent", "Naive_WM_TTT", "Quiet_Gated_WM_TTT"):
            cm = cell["methods"][m]
            assert 0.0 <= cm["OpTPR"] <= 1.0
            assert 0.0 <= cm["FPR"] <= 1.0
            assert 0.0 <= cm["AUROC"] <= 1.0
            assert 0.0 <= cm["precursor_absorption_rate"] <= 1.0
            assert cm["max_reset_err"] == 0.0
            if m != "Static":
                assert cm["mean_dW_l2"] > 0.0
    assert out["output_path"] == str(out_file)

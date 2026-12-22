"""Unit tests for `phys_sota.nature_pcs_latency_and_stress`.

Verifies:
  1. Exact numerical parity (`max_abs_diff < 1e-4`) between stateful `PCSStreamingRunner`
     (Stage A 1 kHz extractor + Stage B mirrored O(1) causal ring buffers + single-step
     `v7` intrashot kernel) and offline `PhysTTWMNet` full-sequence forward pass.
  2. Exact `69,972` Block-2 TTT parameter count, non-zero gradient update, frozen `wm_head`,
     and byte-exact `0.0` weight restoration in Stage C (`step_stage_c_ttt_update`).
  3. Strict causal invariance (future perturbation & prefix truncation) and constant-tail-Neff
     scaling of the reactor-grade multi-FPR online Conformal PID evaluator.
  4. Leak-free physical diagnostic blackout masking and `pathway_coherence` recomputation
     for all 5 sensor-dropout groups (`drop_CIII`, `drop_Mirnov`, `drop_SXR`, `drop_XUV`,
     `drop_radiation`), plus non-mutation of cached inputs.
  5. End-to-end mini latency harness execution and `benchmark-checklist` artifact schema.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from adaptive_transfer.data_io import ShotSignals
from phys_sota.nature_pcs_latency_and_stress import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_LEDGER_PATHS,
    EXPECTED_TTT_PARAM_COUNT,
    SENSOR_DROPOUT_SPECS,
    TTT_CHUNK_STEPS,
    TTT_WINDOW_TOTAL_STEPS,
    PCSStreamingRunner,
    apply_sensor_dropout_to_shot,
    build_scaled_t6_config,
    load_scored_ledger,
    recompute_pathway_coherence_np,
    replay_t6_conformal_pid_on_ledger,
    run_latency_benchmark,
    verify_reactor_pid_causality,
)
from phys_sota.phys_transformer_wm import (
    N_WM_CHANNELS,
    WM_GROUP_CHANNELS,
    PhysTTWMConfig,
    PhysTTWMNet,
)
from phys_sota.physics_features import (
    DEFAULT_SOURCE_SCALES,
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
)
from phys_sota.physics_theorems import (
    MONOTONE_CONSTRAINTS_V5,
    N_FEATURES_V5,
    PhysV5ShotData,
    extract_phys65_v5,
)
from phys_sota.world_model_targets import WorldModelTargets


def _make_deterministic_sequence(
    n_steps: int = 96,
    *,
    horizon_ms: int = 20,
    stride: int = 5,
    seed: int = 77,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.35, size=(n_steps, N_FEATURES_V5)).astype(np.float32)
    mono = np.asarray(MONOTONE_CONSTRAINTS_V5, dtype=np.float32)
    X[:, mono > 0] = np.abs(X[:, mono > 0]) * 0.40
    # Inject a realistic multi-pathway precursor ramp in the final third
    ramp_len = max(12, n_steps // 3)
    ramp = np.linspace(0.0, 3.0, ramp_len, dtype=np.float32)
    X[-ramp_len:, mono > 0] += ramp[:, None] * 0.5
    X[:, IDX_FEAT_COHERENCE] = recompute_pathway_coherence_np(X)

    fm = np.ones((n_steps, 3), dtype=np.float32)
    fm[10:20, 1] = 0.0  # transient CIII blackout
    fm[40:50, 2] = 0.0  # transient Mirnov dropout

    d_steps = max(1, (horizon_ms + stride - 1) // stride)
    dx_obs = rng.normal(0.0, 0.30, size=(n_steps, N_WM_CHANNELS)).astype(np.float32)
    valid_obs = np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32)
    valid_obs[:d_steps] = 0.0
    dx_obs[:d_steps] = 0.0
    dx_obs[-ramp_len:] += ramp[:, None] * 0.8
    return X, fm, dx_obs, valid_obs


def _make_synthetic_ledger(n_shots: int = 320, *, seed: int = 123) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    eras = ("E1", "E2", "E3", "E4", "E5")
    for i in range(n_shots):
        is_d = bool(rng.random() < 0.38)
        # Clear separation between disruptive and safe margin peaks with mild era drift
        era_idx = min(4, (i * 5) // n_shots)
        drift = 0.15 * era_idx
        if is_d:
            margin = float(rng.normal(2.2 + drift, 1.1))
        else:
            margin = float(rng.normal(-1.0 + drift, 0.85))
        thr_orig = 1.2 + drift
        rows.append(
            {
                "rank": i + 1,
                "shot": 60000 + i,
                "is_disrupt": is_d,
                "era": eras[era_idx],
                "model_version": i // 40,
                "threshold": thr_orig,
                "margin_peak": margin,
                "composite_timely_peak": margin + thr_orig,
                "timely_peak": margin + thr_orig,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 1. Exact Numerical Parity: PCSStreamingRunner vs Offline PhysTTWMNet
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device_str",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_pcs_streaming_runner_numerical_parity(device_str: str) -> None:
    """Streaming step-by-step logits must match offline `PhysTTWMNet` to `< 1e-4` across L>32."""
    torch.manual_seed(137)
    cfg = PhysTTWMConfig(horizon_ms=20, stride=5, seed=137)
    net = PhysTTWMNet(cfg).to(device_str).eval()

    X_seq, fm_seq, dx_obs_seq, valid_obs_seq = _make_deterministic_sequence(
        n_steps=96, horizon_ms=20, stride=5, seed=91
    )
    runner = PCSStreamingRunner(net, device=device_str)

    # Parity WITH world-model residual & single-step v7 intrashot update
    parity_wm = runner.verify_numerical_parity(
        X_seq, fm_seq, dx_obs_seq=dx_obs_seq, valid_obs_seq=valid_obs_seq, tol=1e-4
    )
    assert parity_wm["passed"] is True, f"Parity failed on {device_str}: {parity_wm}"
    assert parity_wm["max_abs_diff_base_logit"] < 1e-4
    assert parity_wm["max_abs_diff_wm_res_logit"] < 1e-4
    assert parity_wm["max_abs_diff_dx_hat_mean"] < 1e-4
    assert parity_wm["max_abs_diff_v7_total_logit"] < 1e-4

    # Parity WITHOUT world-model residual (`M0`-style base path)
    parity_base = runner.verify_numerical_parity(
        X_seq, fm_seq, dx_obs_seq=None, valid_obs_seq=None, tol=1e-4
    )
    assert parity_base["passed"] is True
    assert parity_base["max_abs_diff_base_logit"] < 1e-4

    # Negative control: mutating an earlier step within the causal window L=32 MUST alter later logit
    X_pert = X_seq.copy()
    X_pert[45] += 2.5
    runner.reset()
    logits_orig = [
        runner.step_stage_b(X_seq[t], fm_seq[t], use_wm_residual=False, apply_v7_intrashot=False).base_total_logit
        for t in range(60)
    ]
    runner.reset()
    logits_pert = [
        runner.step_stage_b(X_pert[t], fm_seq[t], use_wm_residual=False, apply_v7_intrashot=False).base_total_logit
        for t in range(60)
    ]
    # Steps strictly before step 45 remain bit-identical; steps 45..59 reflect causal history
    assert max(abs(logits_orig[t] - logits_pert[t]) for t in range(45)) == 0.0
    assert max(abs(logits_orig[t] - logits_pert[t]) for t in range(46, 60)) > 1e-3


def test_stage_a_streaming_extractor_matches_batch_extract() -> None:
    """5x 1 kHz `step_stage_a` calls must match batch `extract_phys65_v5` to `< 1e-5`."""
    rng = np.random.default_rng(55)
    n_grid = 25
    stride = 5
    n_raw = n_grid * stride
    times = 0.5 + np.arange(n_raw, dtype=np.float64) * 1e-3
    values = np.full((n_raw, N_WM_CHANNELS), 1.0, dtype=np.float64) + rng.normal(0.0, 0.05, (n_raw, N_WM_CHANNELS))
    values[:, 9] = 400_000.0 + rng.normal(0.0, 1_500.0, n_raw)  # ip
    values[:, 0] = 2.4 + rng.normal(0.0, 0.02, n_raw)  # Bt
    avail = np.ones((n_raw, N_WM_CHANNELS), dtype=np.bool_)
    masks_dict = {
        "bt_valid": np.ones(n_raw, dtype=np.bool_),
        "ciii_valid": np.ones(n_raw, dtype=np.bool_),
        "mir_active": np.ones(n_raw, dtype=np.bool_),
    }
    sig = ShotSignals(
        device="EAST",
        shot=99999,
        times=times,
        values=values,
        available=avail,
        masks=masks_dict,
        ip_A=values[:, 9],
        rate=1000.0,
        start_time=float(times[0]),
        meta={},
    )
    batch_sd = extract_phys65_v5(sig, stride=stride, source_scales=DEFAULT_SOURCE_SCALES, device_spec="EAST")

    cfg = PhysTTWMConfig(horizon_ms=20, stride=stride)
    runner = PCSStreamingRunner(PhysTTWMNet(cfg), device="cpu", source_scales=DEFAULT_SOURCE_SCALES)
    masks_tuples = [(True, True, True)] * n_raw
    stream_X = []
    for g in range(n_grid):
        s0, s1 = g * stride, (g + 1) * stride
        so = runner.step_stage_a(times[s0:s1], values[s0:s1], avail[s0:s1], masks_tuples[s0:s1])
        stream_X.append(so.x)
    stream_X_arr = np.stack(stream_X, axis=0)
    assert stream_X_arr.shape == batch_sd.X.shape == (n_grid, N_FEATURES_V5)
    assert float(np.max(np.abs(stream_X_arr - batch_sd.X))) < 1e-5


# ---------------------------------------------------------------------------
# 2. Exact 69,972 Block-2 TTT Parameter Count & Byte-Exact 0.0 Reset
# ---------------------------------------------------------------------------


def test_stage_c_exact_69972_ttt_params_and_zero_reset() -> None:
    """Stage C TTT must update exact `69,972` Block-2 params, freeze `wm_head`, and reset to `0.0`."""
    torch.manual_seed(137)
    cfg = PhysTTWMConfig(horizon_ms=20, stride=5, seed=137)
    net = PhysTTWMNet(cfg).eval()
    fp_before = net.frozen_backbone_fingerprint()
    wm_head_before = [p.detach().clone() for p in net.wm_head.parameters()]
    block1_before = [p.detach().clone() for p in net.block1.parameters()]

    runner = PCSStreamingRunner(net, device="cpu")
    assert runner.ttt_param_count == EXPECTED_TTT_PARAM_COUNT == 69_972

    rng = np.random.default_rng(7)
    h1_win67 = torch.from_numpy(rng.normal(0.0, 0.5, size=(1, TTT_WINDOW_TOTAL_STEPS, 6, cfg.d_model)).astype(np.float32))
    n_obs = TTT_CHUNK_STEPS - runner.d_steps  # 32
    dx_obs_win = torch.from_numpy(rng.normal(0.0, 0.6, size=(1, n_obs, N_WM_CHANNELS)).astype(np.float32))
    valid_obs_win = torch.ones((1, n_obs, N_WM_CHANNELS), dtype=torch.float32)

    # Restore=True: verifies exact 69,972 params updated + real gradient step + 0.0 byte-exact restore
    res = runner.step_stage_c_ttt_update(h1_win67, dx_obs_win, valid_obs_win, restore_weights=True)
    assert res.n_params_updated == EXPECTED_TTT_PARAM_COUNT == 69_972
    assert res.loss_val > 0.0
    assert res.delta_l2_norm > 0.0
    assert res.reset_max_abs_diff == 0.0
    assert net.frozen_backbone_fingerprint() == fp_before

    # Restore=False: confirms wm_head and block1 stay bit-identical while Block-2 TTT params actually moved
    res_keep = runner.step_stage_c_ttt_update(h1_win67, dx_obs_win, valid_obs_win, restore_weights=False)
    assert res_keep.n_params_updated == EXPECTED_TTT_PARAM_COUNT
    assert res_keep.delta_l2_norm > 0.0
    assert net.frozen_backbone_fingerprint() != fp_before
    for p_after, p_ref in zip(net.wm_head.parameters(), wm_head_before):
        assert float((p_after.detach() - p_ref).abs().max().item()) == 0.0
    for p_after, p_ref in zip(net.block1.parameters(), block1_before):
        assert float((p_after.detach() - p_ref).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 3. Causal Invariance & Scaling of Reactor-Grade Multi-FPR Conformal PID
# ---------------------------------------------------------------------------


def test_reactor_pid_scaling_and_strict_causal_invariance() -> None:
    """Multi-FPR T6 Conformal PID must be strictly causal (0.0 future leakage) and monotone in alpha."""
    # Exact recovery of locked production T6 config at alpha=0.158
    cfg_158 = build_scaled_t6_config(0.158)
    assert cfg_158.t6_decay_halflife == pytest.approx(64.0, abs=1e-6)
    assert cfg_158.t6_alpha_min == pytest.approx(0.10, abs=1e-6)
    assert cfg_158.t6_alpha_max == pytest.approx(0.22, abs=1e-6)
    assert cfg_158.alpha_ceiling == pytest.approx(0.182, abs=1e-6)
    assert cfg_158.t6_quantile_smooth_delta == pytest.approx(0.015, abs=1e-6)

    # Low reactor FPR targets must NOT be clamped to 0.10
    cfg_005 = build_scaled_t6_config(0.05)
    assert cfg_005.t6_alpha_min < 0.05 < cfg_005.t6_alpha_max
    assert cfg_005.t6_decay_halflife > 150.0  # constant tail Neff scaling

    # Future-perturbation & prefix-truncation causal invariance across reactor targets
    synth_rows = _make_synthetic_ledger(n_shots=320, seed=42)
    for alpha in (0.03, 0.05, 0.158):
        audit = verify_reactor_pid_causality(synth_rows, alpha, cut_indices=(20, 100, 240))
        assert audit["strictly_causal"] is True
        assert audit["max_prefix_threshold_diff"] == 0.0
        assert audit["prefix_decision_mismatches"] == 0

    # Realized FPR increases monotonically with alpha_target on well-separated stream
    r03 = replay_t6_conformal_pid_on_ledger(synth_rows, 0.03)
    r05 = replay_t6_conformal_pid_on_ledger(synth_rows, 0.05)
    r158 = replay_t6_conformal_pid_on_ledger(synth_rows, 0.158)
    assert r03["fpr"] <= r05["fpr"] + 0.015
    assert r05["fpr"] < r158["fpr"]
    assert r05["fpr"] <= 0.08


def test_reactor_pid_causality_on_real_m3_ledger_if_present() -> None:
    """If sealed M3 ledger exists on disk, verify strict causal invariance on real EAST S2 prefix."""
    m3_path = DEFAULT_LEDGER_PATHS["M3_full_wm_dual"]
    if not m3_path.exists():
        pytest.skip("Sealed M3_full_wm_dual ledger not present on disk")
    rows = load_scored_ledger(m3_path)[:300]
    audit = verify_reactor_pid_causality(rows, alpha_target=0.05, cut_indices=(40, 150))
    assert audit["strictly_causal"] is True
    assert audit["max_prefix_threshold_diff"] == 0.0
    assert audit["prefix_decision_mismatches"] == 0


# ---------------------------------------------------------------------------
# 4. Sensor-Dropout Masking & Leak-Free Coherence Recomputation
# ---------------------------------------------------------------------------


def test_sensor_dropout_masking_invariants_and_coherence_recomputation() -> None:
    """Dropout masks must zero exact features/WM channels, leave inputs unmutated, and recompute coherence."""
    # drop_radiation must equal exact Rad_Impurity 9-channel WM group & union of CIII+SXR+XUV
    rad_spec = SENSOR_DROPOUT_SPECS["drop_radiation"]
    assert set(rad_spec.wm23_channels) == set(WM_GROUP_CHANNELS["Rad_Impurity"])
    union_wm = (
        set(SENSOR_DROPOUT_SPECS["drop_CIII"].wm23_channels)
        | set(SENSOR_DROPOUT_SPECS["drop_SXR"].wm23_channels)
        | set(SENSOR_DROPOUT_SPECS["drop_XUV"].wm23_channels)
    )
    assert set(rad_spec.wm23_channels) == union_wm

    n_steps = 40
    X = np.zeros((n_steps, N_FEATURES_V5), dtype=np.float32)
    # Elevate ONLY P3 (Mirnov) and P4 (SXR/XUV/CIII) features
    X[:, 24:42] = 4.0
    X[:, 49:54] = 3.0
    X[:, 56:58] = 3.0
    X[:, 61] = 3.0
    X[:, 63:65] = 3.0
    X[:, IDX_FEAT_COHERENCE] = recompute_pathway_coherence_np(X)
    orig_coh = float(np.mean(X[:, IDX_FEAT_COHERENCE]))
    assert orig_coh > 1.8  # P3 & P4 both saturated near ~1.0 each

    sd = PhysV5ShotData(
        times_grid=np.arange(n_steps, dtype=np.float64) * 0.005,
        X=X,
        vde_power=X[:, IDX_FEAT_VDE_POWER],
        coherence=X[:, IDX_FEAT_COHERENCE],
        fault_masks=np.ones((n_steps, 3), dtype=np.float32),
        ip_init_A=400_000.0,
        ip_band="mid",
    )
    wt = WorldModelTargets(
        horizon_ms=20,
        stride=5,
        dx_obs=np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32),
        valid_obs=np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32),
        dx_fut=np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32),
        valid_fut=np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32),
        t_grid_ms=np.arange(n_steps, dtype=np.int64) * 5,
    )

    X_snap = sd.X.copy()
    v_obs_snap = wt.valid_obs.copy()

    for sc_name in ("drop_CIII", "drop_Mirnov", "drop_SXR", "drop_XUV", "drop_radiation"):
        spec = SENSOR_DROPOUT_SPECS[sc_name]
        sd_m, wt_m = apply_sensor_dropout_to_shot(sd, wt, spec)
        # Original cached arrays untouched
        assert np.array_equal(sd.X, X_snap)
        assert np.array_equal(wt.valid_obs, v_obs_snap)
        # Masked phys65 features & WM channels are identically 0
        assert float(np.max(np.abs(sd_m.X[:, list(spec.phys65_indices)]))) == 0.0
        assert float(np.max(np.abs(wt_m.valid_obs[:, list(spec.wm23_indices)]))) == 0.0
        assert float(np.max(np.abs(wt_m.dx_obs[:, list(spec.wm23_indices)]))) == 0.0
        if spec.fault_mask_indices:
            assert float(np.max(np.abs(sd_m.fault_masks[:, list(spec.fault_mask_indices)]))) == 0.0

    # Dropping entire P3 (Mirnov) or entire P4 (radiation) must strictly lower recomputed pathway_coherence
    sd_mir, _ = apply_sensor_dropout_to_shot(sd, wt, SENSOR_DROPOUT_SPECS["drop_Mirnov"])
    sd_rad, _ = apply_sensor_dropout_to_shot(sd, wt, SENSOR_DROPOUT_SPECS["drop_radiation"])
    assert float(np.mean(sd_mir.coherence)) < orig_coh - 0.8
    assert float(np.mean(sd_rad.coherence)) < orig_coh - 0.8


# ---------------------------------------------------------------------------
# 5. End-to-End Mini Latency Benchmark Smoke Test
# ---------------------------------------------------------------------------


def test_mini_latency_benchmark_end_to_end(tmp_path: Path) -> None:
    """End-to-end mini latency run writes checklist-compliant JSON with 0 errors and 69,972 TTT params."""
    out_json = tmp_path / "pcs_latency_smoke.json"
    res = run_latency_benchmark(
        checkpoint_path=DEFAULT_CHECKPOINT_PATH if DEFAULT_CHECKPOINT_PATH.exists() else tmp_path / "missing.pt",
        output_path=out_json,
        n_trials=2,
        n_steps=12,
        n_warmup=10,
        modes=["cpu_1thread"],
    )
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["numerical_parity"]["cpu_fp32"]["passed"] is True
    assert loaded["numerical_parity"]["cpu_fp32"]["max_abs_diff"] < 1e-4

    m = loaded["modes"]["cpu_1thread"]
    assert m["error_count"] == 0
    assert m["executed_steps_total"] == 24
    assert m["ttt_audit"]["param_count_min"] == EXPECTED_TTT_PARAM_COUNT == 69_972
    assert m["ttt_audit"]["param_count_max"] == EXPECTED_TTT_PARAM_COUNT == 69_972
    assert m["ttt_audit"]["reset_max_abs_diff"] == 0.0
    assert m["ttt_audit"]["loss_mean"] > 0.0
    assert m["ttt_audit"]["delta_l2_norm_mean"] > 0.0
    assert len(m["limiter_profile"]["identified_limiter"]) > 10
    assert loaded["host_before"]["nproc"] >= 1
    assert res["artifact_sha256"] is not None

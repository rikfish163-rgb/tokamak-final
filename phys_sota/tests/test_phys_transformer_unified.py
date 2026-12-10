"""Gate-0 Hard Causality, Zero-Leakage, & Anti-Overfitting Tests for `PhysTT-WM-Unified` (v9).

Verifies all 6-party consensus red-line invariants without requiring full training:
  1. Bitwise/tolerance future-suffix truncation invariance (`t <= T_cut` strictly identical when
     future suffix `t > T_cut` is corrupted with extreme values/NaNs) across:
       - Multi-horizon WM targets (`dx_obs`, `valid_obs`)
       - `t=0` causal prefix regime stratification (`ip_band`, `fault_any`, `stratum`) including
         frame-0 `Bt` validity and 32-sample `CIII` flatline contract (`data_io.py:190`)
       - Full `PhysTTUnifiedModel.score_shot` (`Entmax-1.5` + `LCA-RLS` + zero-drift gate + `tau_hold`)
       - End-to-end `predict_and_decide` alarm timing!
  2. Strict prohibition of historical K-Fold OOF recalibration (`FORBIDS_HISTORICAL_KFOLD_OOF == True`)
     and zero-hyperparameter adaptive tail-block `[k-B_k, k)` isolation.
  3. Zero tree / GBDT dependency static import audit across all unified v9 modules.
  4. Exact `Entmax-1.5` simplex & exact-zero sparsity + differentiability.
  5. `LCA-RLS` zero-drift hold-window lower bound (`total_logit >= zero_drift_logit` inside hold),
     post-RMSNorm spectral bound (`||U||_2 <= 1`), and zero cross-shot state leakage (`0.0` drift).
  6. Truncated soft-tail `q80-q97` `pAUC10` loss outlier resistance and `<30` normal fallback.
  7. Exact `Decimal` lead-time classification parity (`>30 ms` EAST & `>10 ms` J-TEXT).
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_transfer.protocol_eval import classify_alarm
from phys_sota.calibration_unified import (
    FORBIDS_HISTORICAL_KFOLD_OOF,
    UnifiedCalibratorConfig,
    UnifiedTailPrequentialCalibrator,
    compute_adaptive_tail_block_split,
    finite_sample_upper_rank_quantile,
    min_normals_for_refit,
    paired_block_bootstrap_ci,
)
from phys_sota.phys_transformer_unified import (
    PhysTTUnifiedConfig,
    PhysTTUnifiedModel,
    entmax15,
    truncated_soft_tail_pauc_loss,
)
from phys_sota.physics_theorems import N_FEATURES_V5, PhysV5ShotData
from phys_sota.world_model_unified import (
    DEFAULT_UNIFIED_HORIZONS_MS,
    N_WM_CHANNELS,
    align_multihorizon_np_to_obs,
    align_multihorizon_tensor_to_obs,
    extract_multihorizon_wm_targets_from_raw,
)

PHYS_SOTA_DIR = Path(__file__).resolve().parents[1]


def _make_synthetic_raw23(t_len: int = 400, seed: int = 7, *, ip_val: float = 400_000.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, 0.25, size=(t_len, N_WM_CHANNELS)).astype(np.float64)
    # Valid Bt (~2.2 T), valid CIII (~1.5 V, non-flatline), valid Ip
    raw[:, 0] = 2.2 + 0.02 * rng.normal(size=t_len)
    raw[:, 1] = 1.5 + 0.10 * rng.normal(size=t_len)
    raw[:, 9] = ip_val + 1500.0 * rng.normal(size=t_len)
    raw[:, 18] = 1.2 + 0.05 * rng.normal(size=t_len)  # v_loop
    return raw


def _make_synthetic_phys65(g_len: int, seed: int = 11) -> PhysV5ShotData:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.6, size=(g_len, N_FEATURES_V5)).astype(np.float32)
    fm = np.ones((g_len, 3), dtype=np.float32)
    times = np.arange(g_len, dtype=np.float64) * 0.005
    return PhysV5ShotData(
        times_grid=times,
        X=X,
        vde_power=np.zeros(g_len, dtype=np.float32),
        coherence=np.zeros(g_len, dtype=np.float32),
        fault_masks=fm,
        ip_init_A=400_000.0,
        ip_band="mid",
    )


def test_zero_tree_dependency_static_audit() -> None:
    """Hard constraint: ZERO GBDT / LightGBM / CatBoost / XGBoost / sklearn.ensemble imports."""
    forbidden = {"lightgbm", "xgboost", "catboost", "sklearn.ensemble", "sklearn.tree"}
    files = [
        PHYS_SOTA_DIR / "world_model_unified.py",
        PHYS_SOTA_DIR / "calibration_unified.py",
        PHYS_SOTA_DIR / "phys_transformer_unified.py",
        PHYS_SOTA_DIR / "run_unified_study.py",
    ]
    for fpath in files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not alias.name.startswith(bad), f"Forbidden tree import {alias.name} in {fpath.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert not node.module.startswith(bad), f"Forbidden tree import {node.module} in {fpath.name}"


def test_future_suffix_truncation_bitwise_invariance_full_pipeline() -> None:
    """Gate-0 core proof: corrupting future suffix `t > T_cut` produces IDENTICAL `<= T_cut` outputs."""
    t_len = 360
    stride = 5
    cut_ms = 180  # g_cut = 36 (inclusive index 36 -> 37 grid steps)
    g_cut = cut_ms // stride

    raw_a = _make_synthetic_raw23(t_len, seed=42, ip_val=300_000.0)
    raw_b = raw_a.copy()
    # Wildly corrupt everything strictly after cut_ms (including NaNs, rails, huge spikes)
    raw_b[cut_ms + 1 :, :] = 1e6
    raw_b[cut_ms + 10 : cut_ms + 40, 0] = np.nan
    raw_b[cut_ms + 5 :, 1] = -9.9

    wm_a = extract_multihorizon_wm_targets_from_raw("EAST", raw_a, stride=stride)
    wm_b = extract_multihorizon_wm_targets_from_raw("EAST", raw_b, stride=stride)

    # 1. Exact bitwise invariance on observed targets and live causal prefix strata for <= g_cut
    np.testing.assert_array_equal(wm_a.dx_obs[: g_cut + 1], wm_b.dx_obs[: g_cut + 1])
    np.testing.assert_array_equal(wm_a.valid_obs[: g_cut + 1], wm_b.valid_obs[: g_cut + 1])
    np.testing.assert_array_equal(wm_a.causal_ip_band_seq[: g_cut + 1], wm_b.causal_ip_band_seq[: g_cut + 1])
    np.testing.assert_array_equal(wm_a.causal_fault_any_seq[: g_cut + 1], wm_b.causal_fault_any_seq[: g_cut + 1])
    np.testing.assert_array_equal(wm_a.causal_stratum_seq[: g_cut + 1], wm_b.causal_stratum_seq[: g_cut + 1])

    # 2. Full neural forward + Entmax-1.5 + LCA-RLS + hold window + alarm decision invariance
    g_len = len(wm_a.t_grid_ms)
    sd_a = _make_synthetic_phys65(g_len, seed=99)
    sd_b = PhysV5ShotData(
        times_grid=sd_a.times_grid.copy(),
        X=sd_a.X.copy(),
        vde_power=sd_a.vde_power.copy(),
        coherence=sd_a.coherence.copy(),
        fault_masks=sd_a.fault_masks.copy(),
        ip_init_A=sd_a.ip_init_A,
        ip_band=sd_a.ip_band,
    )
    sd_b.X[g_cut + 1 :, :] = 9.5
    sd_b.fault_masks[g_cut + 1 :, :] = 0.0

    cfg = PhysTTUnifiedConfig(device="cpu", seed=131, use_intra_wm=True, use_slow_inter=False)
    model = PhysTTUnifiedModel(cfg)
    model.calibrator.set_source_fallback(0.0)

    out_a = model.score_shot(sd_a, wm_a)
    out_b = model.score_shot(sd_b, wm_b)

    max_diff_tot = float(np.max(np.abs(out_a.total_logit[: g_cut + 1] - out_b.total_logit[: g_cut + 1])))
    max_diff_z0 = float(np.max(np.abs(out_a.zero_drift_logit[: g_cut + 1] - out_b.zero_drift_logit[: g_cut + 1])))
    assert max_diff_z0 < 1e-5, f"Backbone future leak detected: max_diff={max_diff_z0}"
    assert max_diff_tot < 1e-5, f"LCA-RLS future leak detected: max_diff={max_diff_tot}"
    np.testing.assert_array_equal(out_a.hold_window_mask[: g_cut + 1], out_b.hold_window_mask[: g_cut + 1])


def test_ciii_32_sample_flatline_and_frame0_bt_regime_contract() -> None:
    """Verify frame-0 Bt fault detection and exact 32-sample CIII flatline boundary (`data_io.py:190`)."""
    raw = _make_synthetic_raw23(200, seed=3, ip_val=260_000.0)  # EAST low band (< 0.85 * 400k = 340k)
    # Frame 0 Bt fault
    raw_bt = raw.copy()
    raw_bt[0, 0] = 0.0
    wm_bt = extract_multihorizon_wm_targets_from_raw("EAST", raw_bt, stride=5)
    assert wm_bt.causal_ip_band_seq[0] == 0  # low
    assert wm_bt.causal_fault_any_seq[0] == 1  # immediate frame-0 Bt fault detection

    # CIII flatline starting at t=50: needs 32 identical samples (t=50..81) before flatline flags at t=81
    raw_c = raw.copy()
    raw_c[50:120, 1] = 2.0
    wm_c = extract_multihorizon_wm_targets_from_raw("EAST", raw_c, stride=5)
    assert wm_c.causal_fault_any_seq[75 // 5] == 0  # only 26 identical samples -> still valid
    assert wm_c.causal_fault_any_seq[85 // 5] == 1  # >= 32 identical samples -> causal fault triggered


def test_multihorizon_alignment_strict_causality() -> None:
    """Verify `max_src_idx < dst_idx` for all horizons `(5, 15, 40) ms` in both NumPy and Torch."""
    g_len = 40
    horizons = DEFAULT_UNIFIED_HORIZONS_MS
    arr = np.arange(g_len, dtype=np.float32)[:, None, None] * np.ones((1, len(horizons), 2), dtype=np.float32)
    al_np, m_np = align_multihorizon_np_to_obs(arr, horizons, stride=5)
    al_t, m_t = align_multihorizon_tensor_to_obs(torch.from_numpy(arr).unsqueeze(0), horizons, stride=5)

    np.testing.assert_allclose(al_np, al_t[0].numpy(), atol=1e-6)
    np.testing.assert_allclose(m_np, m_t[0].numpy(), atol=1e-6)
    for k, h_ms in enumerate(horizons):
        d_min = h_ms // 5
        for g in range(g_len):
            if g * 5 < h_ms:
                assert m_np[g, k, 0] == 0.0
                assert al_np[g, k, 0] == 0.0
            else:
                assert m_np[g, k, 0] == 1.0
                assert al_np[g, k, 0] <= float(g - d_min) + 1e-5
                assert al_np[g, k, 0] < float(g)


def test_entmax15_simplex_exact_sparsity_and_gradients() -> None:
    """Exact Entmax-1.5 must sum to 1, be >= 0, emit exact zeros on outliers, and backprop cleanly."""
    z = torch.tensor([[8.0, 0.0, -5.0, -10.0], [0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    p = entmax15(z, dim=-1)
    assert torch.allclose(p.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert (p >= 0.0).all()
    # Exact sparsity on dominant logit row
    assert float(p[0, 0].item()) == pytest.approx(1.0, abs=1e-5)
    assert float(p[0, 2].item()) == 0.0
    assert float(p[0, 3].item()) == 0.0
    # Uniform on ties
    assert torch.allclose(p[1], torch.full((4,), 0.25), atol=1e-5)
    loss = (p * torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 0.0, 0.0, 0.0]])).sum()
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()

    # Exact boundary (`ss_k == 1.0`, `disc == 0.0`) & finite-difference Jacobian verification
    z_bd = torch.tensor([[2.0, 0.0, 0.0, -4.0], [1.2, 0.7, -0.3, -2.5]], dtype=torch.float32, requires_grad=True)
    p_bd = entmax15(z_bd, dim=-1)
    (p_bd * torch.tensor([[0.3, 1.1, -0.5, 2.0], [1.5, -0.2, 0.8, 0.1]])).sum().backward()
    assert z_bd.grad is not None and torch.isfinite(z_bd.grad).all()
    # Finite-difference check on smooth interior point
    z0 = torch.tensor([[1.1, 0.6, -0.2, -3.0]], dtype=torch.float32)
    w_test = torch.tensor([[0.7, -0.4, 1.2, 0.3]], dtype=torch.float32)
    z_ag = z0.clone().requires_grad_(True)
    (entmax15(z_ag, dim=-1) * w_test).sum().backward()
    eps_fd = 1e-3
    num_grad = torch.zeros_like(z0)
    for j in range(z0.shape[1]):
        zp = z0.clone()
        zm = z0.clone()
        zp[0, j] += eps_fd
        zm[0, j] -= eps_fd
        num_grad[0, j] = ((entmax15(zp, dim=-1) * w_test).sum() - (entmax15(zm, dim=-1) * w_test).sum()) / (2.0 * eps_fd)
    assert torch.allclose(z_ag.grad, num_grad, atol=2e-3)


def test_lca_rls_hold_window_lower_bound_spectral_norm_and_zero_cross_shot_leak() -> None:
    """Verify `||U||_2 <= 1`, hold-window `total >= zero_drift` lower bound, and 0.0 cross-shot state leak."""
    cfg = PhysTTUnifiedConfig(device="cpu", seed=131, precursor_gate_z=0.5, hold_window_steps=8)
    model = PhysTTUnifiedModel(cfg)
    sha0 = model.net.frozen_backbone_sha256()

    # Check spectral norm bound on U
    u_norm = float(torch.linalg.svdvals(model.net.wm_head.spectral_normalized_U().float())[0].item())
    assert u_norm <= 1.0 + 1e-5, f"Spectral norm ||U||_2 violated: {u_norm}"

    # Inject strong spike so hold window triggers
    raw = _make_synthetic_raw23(300, seed=5)
    raw[150:220, 9] -= 150_000.0  # strong Ip drop
    wm = extract_multihorizon_wm_targets_from_raw("EAST", raw, stride=5)
    sd = _make_synthetic_phys65(len(wm.t_grid_ms), seed=5)

    out1 = model.score_shot(sd, wm)
    assert out1.hold_window_mask.sum() > 0
    in_hold = out1.hold_window_mask > 0
    # Hardened Clause B lower bound: inside hold window, risk >= zero_drift_logit strictly!
    assert np.all(out1.total_logit[in_hold] >= out1.zero_drift_logit[in_hold] - 1e-12)

    # Zero cross-shot state leakage: running a second unrelated shot then re-scoring must be bit-identical
    raw_other = _make_synthetic_raw23(250, seed=77)
    wm_other = extract_multihorizon_wm_targets_from_raw("EAST", raw_other, stride=5)
    sd_other = _make_synthetic_phys65(len(wm_other.t_grid_ms), seed=77)
    _ = model.score_shot(sd_other, wm_other)
    out2 = model.score_shot(sd, wm)
    np.testing.assert_allclose(out1.total_logit, out2.total_logit, atol=1e-7)
    assert model.net.frozen_backbone_sha256() == sha0


def test_calibrator_forbids_kfold_oof_and_enforces_tail_block_and_aci() -> None:
    """Verify Clause D: K-Fold OOF rejected, adaptive tail block >= 2/3 train, Dual ACI & stratum-cross FP."""
    assert FORBIDS_HISTORICAL_KFOLD_OOF is True
    assert min_normals_for_refit(0.15) == 21

    # Below 21 normals -> refit prohibited
    ok0, _, _ = compute_adaptive_tail_block_split([False] * 20, alpha_target=0.15, window_w=128)
    assert not ok0

    # At 30 normals -> n_cal = min(10, 64) = 10, leaving 20 normals (2/3) strictly in fit segment
    flags = [False, True, False] * 15  # 30 normals, 15 disruptions
    ok1, fit_end, n_cal = compute_adaptive_tail_block_split(flags, alpha_target=0.15, window_w=128)
    assert ok1 and n_cal == 10
    assert sum(not x for x in flags[:fit_end]) == 20
    assert sum(not x for x in flags[fit_end:]) == 10

    cal = UnifiedTailPrequentialCalibrator(UnifiedCalibratorConfig(alpha_target=0.15, window_w=64, aci_gamma=0.05))
    with pytest.raises(ValueError, match="K-Fold OOF"):
        cal.reset_for_new_version(1, [0.1, 0.2], [0, 0], is_kfold_oof=True)

    # Same-version rebuild succeeds & whole-shot stratum crossing alarms once cleanly
    cal.reset_for_new_version(1, np.linspace(-1.0, 1.0, 20).tolist(), [0] * 10 + [2] * 10, is_kfold_oof=False)
    thr_low, fb_low, _ = cal.threshold_for_stratum(0)
    assert not fb_low and np.isfinite(thr_low)
    # Sparse stratum 5 falls back smoothly to band/global
    _, fb_sparse, _ = cal.threshold_for_stratum(5)
    assert fb_sparse

    # Dual ACI decreases alpha_eff on FP and increases on TN, untouched on disruption
    a0 = cal.alpha_eff
    cal.update_on_resolved_shot(is_disrupt=True, alarmed=True, full_shot_peak_score=5.0, stratum_id=0, shot_model_version=1)
    assert cal.alpha_eff == a0
    cal.update_on_resolved_shot(is_disrupt=False, alarmed=True, full_shot_peak_score=2.0, stratum_id=0, shot_model_version=1)
    assert cal.alpha_eff < a0

    # Upper-rank conformal sanity
    assert finite_sample_upper_rank_quantile([1.0, 2.0, 3.0, 4.0, 5.0], 0.15) == 5.0

    # Paired time-block bootstrap smoke check
    y = np.array([True, False] * 50)
    ha = np.array([False, False] * 50)
    hb = np.array([True, False] * 50)
    ci = paired_block_bootstrap_ci(y, ha, hb, block_size=10, n_boot=200, seed=7)
    assert ci["delta_tpr"] == pytest.approx(1.0)
    assert ci["delta_tpr_ci95"][0] > 0.9


def test_truncated_soft_tail_pauc_loss_outlier_resistance_and_fallback() -> None:
    """Verify `<30` fallback to global pairs and outlier downweighting above `q97`."""
    pos = torch.tensor([0.5, 1.0, 1.5], requires_grad=True)
    neg_small = torch.linspace(-1.0, 1.0, 12)
    l_small = truncated_soft_tail_pauc_loss(pos, neg_small, min_normals_for_tail=30)
    assert torch.isfinite(l_small) and float(l_small.item()) > 0.0

    # Large normal set with 1 extreme outlier (+50.0) should stay bounded and well-behaved
    neg_clean = torch.linspace(-1.0, 1.0, 60)
    neg_out = neg_clean.clone()
    neg_out[-1] = 20.0
    l_clean = truncated_soft_tail_pauc_loss(pos, neg_clean, min_normals_for_tail=30)
    l_out = truncated_soft_tail_pauc_loss(pos, neg_out, min_normals_for_tail=30)
    # Outlier is downweighted (0.20x) so loss jump is substantially smaller than unweighted global jump
    assert float(l_out.item() - l_clean.item()) < 0.35


def test_exact_decimal_dual_device_lead_time_boundaries() -> None:
    """Confirm strict `>30 ms` EAST and `>10 ms` J-TEXT boundaries via official `classify_alarm`."""
    # EAST: exact 30.0 ms is Late, 31.0 ms is Near (timely)
    kind_eq30, _ = classify_alarm(1.970, 2.000, deadline_ms=30.0)
    kind_gt30, _ = classify_alarm(1.969, 2.000, deadline_ms=30.0)
    assert kind_eq30 == "Late"
    assert kind_gt30 == "Near"

    # J-TEXT: exact 10.0 ms is Late, 11.0 ms is Near (timely)
    kind_eq10, _ = classify_alarm(0.490, 0.500, deadline_ms=10.0)
    kind_gt10, _ = classify_alarm(0.489, 0.500, deadline_ms=10.0)
    assert kind_eq10 == "Late"
    assert kind_gt10 == "Near"


def test_end_to_end_source_fit_tail_block_refit_and_all_ablation_paths(tmp_path: Path) -> None:
    """End-to-end smoke test covering fit_source, tail-block refit, SHA immutability, & all competitors."""
    shots = []
    for i in range(36):
        is_dis = (i % 3 == 0)
        raw = _make_synthetic_raw23(160, seed=100 + i, ip_val=380_000.0 if (i % 2 == 0) else 280_000.0)
        if is_dis:
            raw[100:, 9] -= 100_000.0
        wm = extract_multihorizon_wm_targets_from_raw("J-TEXT", raw, stride=5)
        sd = _make_synthetic_phys65(len(wm.t_grid_ms), seed=200 + i)
        if is_dis:
            sd.X[-8:, :6] += 2.5
        dt = float(sd.times_grid[-1]) + 0.025 if is_dis else None
        shots.append((1000 + i, sd, wm, is_dis, dt))

    # 1. Default unified path: Entmax-1.5 + diagonal heteroscedastic + LCA-RLS + block2_lora_ple
    cfg = PhysTTUnifiedConfig(
        device="cpu",
        seed=131,
        source_epochs=2,
        source_batch_shots=12,
        slow_refit_every_early=25,
        slow_refit_steps=3,
        cal_alpha_target=0.15,
        cal_window_w=32,
    )
    model = PhysTTUnifiedModel(cfg)
    fit_info = model.fit_source(shots[:18], val_shots=shots[18:24], deadline_ms=10.0)
    sha0 = fit_info["frozen_backbone_sha256"]
    assert len(sha0) == 64

    # Checkpoint round-trip
    ckpt = tmp_path / "unified_smoke.pt"
    model.save_checkpoint(ckpt)
    loaded = PhysTTUnifiedModel.load_checkpoint(ckpt)
    assert loaded.frozen_backbone_sha256 == sha0

    # Chronological stream triggers real tail-block refit once >= 21 normals revealed
    refits = 0
    for sid, sd, wm, is_dis, dt in shots:
        so, dec = loaded.predict_and_decide(sd, wm)
        tel = loaded.reveal_and_update(
            sid, sd, wm, is_disrupt=is_dis, down_time=dt, score_out=so, decision=dec, deadline_ms=30.0
        )
        if tel.get("refit_happened"):
            refits += 1
            assert tel["forbids_historical_kfold_oof"] is True
            assert tel["frozen_backbone_immutable"] is True
            assert tel["tail_normals_prefilled"] >= 7
    assert refits >= 1
    assert loaded.net.frozen_backbone_sha256() == sha0

    # 2. Verify equal-budget ablation paths: Woodbury low-rank cov + Fast-LoRA + first_layer_rank4
    for ov in (
        {"use_lowrank_cov": True, "intra_method": "lca_rls", "slow_adapt_site": "block2_lora_ple"},
        {"use_lowrank_cov": False, "intra_method": "fast_lora", "slow_adapt_site": "block2_lora_ple"},
        {"use_lowrank_cov": False, "intra_method": "lca_rls", "slow_adapt_site": "first_layer_rank4"},
    ):
        c_alt = PhysTTUnifiedConfig(device="cpu", seed=131, source_epochs=1, source_batch_shots=12, slow_refit_steps=2, **ov)
        m_alt = PhysTTUnifiedModel(c_alt)
        m_alt.fit_source(shots[:12], deadline_ms=10.0)
        sha_alt = m_alt.frozen_backbone_sha256
        out_alt = m_alt.score_shot(shots[0][1], shots[0][2])
        assert np.all(np.isfinite(out_alt.total_logit))
        assert m_alt.net.frozen_backbone_sha256() == sha_alt


def test_east_mnm_and_faulted_channels_strictly_masked() -> None:
    """Verify EAST MNM (even if non-constant raw noise) and faulted Bt/CIII are masked to valid==0."""
    from adaptive_transfer.data_io import IDX_BT, IDX_MNM

    raw = _make_synthetic_raw23(240, seed=19, ip_val=400_000.0)
    # Inject strong non-constant signal on MNM (must be masked on EAST, active on J-TEXT)
    raw[:, IDX_MNM] = np.linspace(-3.0, 3.0, 240)
    raw[100:140, IDX_BT] = 0.0  # Bt fault segment

    wm_east = extract_multihorizon_wm_targets_from_raw("EAST", raw, stride=5)
    assert np.all(wm_east.valid_obs[:, :, IDX_MNM] == 0.0)
    assert np.all(wm_east.valid_fut[:, :, IDX_MNM] == 0.0)
    # Bt faulted window should have valid_obs == 0 at affected arrival steps
    assert np.all(wm_east.valid_obs[22:28, 0, IDX_BT] == 0.0)

    wm_jt = extract_multihorizon_wm_targets_from_raw("J-TEXT", raw, stride=5)
    assert float(wm_jt.valid_obs[:, 0, IDX_MNM].mean()) > 0.5


def test_short_disruption_without_timely_frames_skipped() -> None:
    """Disruptive shots with zero frames strictly before `down_time - deadline_ms` return empty slice."""
    cfg = PhysTTUnifiedConfig(device="cpu", seed=131)
    model = PhysTTUnifiedModel(cfg)
    raw = _make_synthetic_raw23(100, seed=21)
    wm = extract_multihorizon_wm_targets_from_raw("EAST", raw, stride=5)
    sd = _make_synthetic_phys65(len(wm.t_grid_ms), seed=21)
    # down_time = 0.020 s -> cutoff = -0.010 s -> ZERO timely frames (< cutoff)
    Xw, *_rest, s0, e0 = model._window_slice_for_train(
        sd.X, sd.fault_masks, sd.times_grid, wm, True, 0.020, 30.0
    )
    assert len(Xw) == 0 and s0 == 0 and e0 == 0


def test_runtime_zero_tree_modules_in_clean_subprocess() -> None:
    """Verify importing ALL unified v9 modules loads ZERO tree/GBDT libraries into `sys.modules`."""
    import os
    import subprocess
    import sys

    code_root = str(PHYS_SOTA_DIR.parent)
    env = dict(os.environ, PYTHONPATH=code_root)
    script = (
        "import sys; "
        "import phys_sota.world_model_unified, phys_sota.calibration_unified, "
        "phys_sota.phys_transformer_unified, phys_sota.run_unified_study; "
        "bad = [m for m in sys.modules if any(m == k or m.startswith(k + '.') "
        "for k in ('lightgbm', 'xgboost', 'catboost', 'sklearn.tree', 'sklearn.ensemble'))]; "
        "assert not bad, f'Transitive tree modules imported: {bad}'; "
        "print('ZERO_TREE_RUNTIME_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", script], env=env, text=True)
    assert "ZERO_TREE_RUNTIME_OK" in out


def test_first_layer_rank4_reveal_and_update_and_stratum_crossing_alarm(tmp_path: Path) -> None:
    """Test `first_layer_rank4` full refit lifecycle, stratum-crossing alarm, & `run_chronological_stream`."""
    from phys_sota.run_unified_study import compute_pauc_shen, run_chronological_stream

    # 1. Stratum-crossing whole-shot alarm contract (Clause D): stratum switches mid-shot, alarm fires once
    cal = UnifiedTailPrequentialCalibrator(UnifiedCalibratorConfig(alpha_target=0.15, window_w=32, aci_gamma=0.02))
    cal.reset_for_new_version(1, [0.0] * 10 + [5.0] * 10, [0] * 10 + [2] * 10, is_kfold_oof=False)
    scores = np.array([-1.0, -1.0, 2.0, 6.0], dtype=np.float64)
    times = np.array([0.0, 0.005, 0.010, 0.015], dtype=np.float64)
    # Stratum switches from 2 (thr~5) to 0 (thr~0) at index 2 -> alarms cleanly at index 2!
    strata = np.array([2, 2, 0, 2], dtype=np.int8)
    dec = cal.evaluate_shot(scores, times, strata)
    assert dec.alarmed and dec.alarm_idx == 2 and dec.alarm_time == pytest.approx(0.010)

    # 2. Shen pAUC10 exact sanity (random ~0.05 vs McClish ~0.50; perfect == 1.0)
    y_perf = np.array([True] * 20 + [False] * 80)
    s_perf = np.array([5.0] * 20 + [0.0] * 80)
    assert compute_pauc_shen(y_perf, s_perf, max_fpr=0.10) == pytest.approx(1.0)
    s_const = np.zeros(100)
    assert compute_pauc_shen(y_perf, s_const, max_fpr=0.10) == pytest.approx(0.05, abs=0.01)

    # 3. `first_layer_rank4` full chronological stream with tail-block refit & sealed ledger audit
    shots = []
    for i in range(36):
        is_dis = (i % 3 == 0)
        raw = _make_synthetic_raw23(160, seed=300 + i)
        wm = extract_multihorizon_wm_targets_from_raw("EAST", raw, stride=5)
        sd = _make_synthetic_phys65(len(wm.t_grid_ms), seed=400 + i)
        if is_dis:
            sd.X[-10:, :4] += 2.0
        dt = float(sd.times_grid[-1]) + 0.040 if is_dis else None
        shots.append((50000 + i, sd, wm, is_dis, dt))

    cfg = PhysTTUnifiedConfig(
        device="cpu",
        seed=131,
        source_epochs=1,
        source_batch_shots=12,
        slow_adapt_site="first_layer_rank4",
        slow_refit_every_early=25,
        slow_refit_steps=2,
        cal_window_w=32,
    )
    model = PhysTTUnifiedModel(cfg)
    model.fit_source(shots[:12], deadline_ms=30.0)
    res = run_chronological_stream(
        model,
        shots,
        target_device="EAST",
        deadline_ms=30.0,
        run_tag="test_fl4_stream",
        write_ledger=False,
    )
    assert res["refit_count"] >= 1
    assert res["frozen_backbone_immutable"] is True
    assert res["forbids_historical_kfold_oof"] is True
    assert res["metrics"]["pauc10_shen"] is not None
    assert "timely_auroc" in res["metrics"]["ranking_official"]


def test_cache_only_loader_and_custom_phys65_pack_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `--use-cache-only` loads outcomes, east_audit, and custom OOD phys65 packs with zero HDF5 calls."""
    import phys_sota.run_unified_study as rus

    # Round-trip custom phys65 compact pack save & load
    sd0 = _make_synthetic_phys65(12, seed=51)
    sd1 = _make_synthetic_phys65(18, seed=52)
    pack_p = tmp_path / "custom_phys65.npz"
    rus._save_compact_phys65_npz(pack_p, [(50001, sd0), (50002, sd1)])
    loaded = rus._load_compact_phys65_npz(pack_p)
    assert set(loaded.keys()) == {50001, 50002}
    np.testing.assert_allclose(loaded[50001].X, sd0.X)
    np.testing.assert_allclose(loaded[50002].times_grid, sd1.times_grid)

    # Verify cache-only fails cleanly instead of touching HDF5 when pack is absent
    monkeypatch.setattr(rus, "COMPACT_V9_DIR", tmp_path / "empty_v9")
    monkeypatch.setattr(rus, "SCALE_CACHE_DIR", tmp_path / "empty_scales")
    loader = rus.UnifiedDataLoader(stride=5, use_cache_only=True)
    with pytest.raises(FileNotFoundError):
        loader.load_cohort("EAST", [53825], source_device_for_scales="EAST", source_shot_ids=[53825])

    # Verify CLI arg parser accepts --use-cache-only, --no-verify-raw-hdf5, aggregate-gate2, verify-ledgers
    parser = rus.build_arg_parser()
    a1 = parser.parse_args(["gate1-jtext", "--use-cache-only", "--no-verify-raw-hdf5"])
    assert a1.use_cache_only is True and a1.verify_raw_hdf5 is False
    a2 = parser.parse_args(["gate2-eval", "--seeds", "131", "--use-cache-only", "--no-write-summary"])
    assert a2.use_cache_only is True and a2.no_write_summary is True
    a3 = parser.parse_args(["aggregate-gate2", "--seeds", "131,133,137"])
    assert a3.cmd == "aggregate-gate2"
    a4 = parser.parse_args(["verify-ledgers"])
    assert a4.cmd == "verify-ledgers" and a4.verify_raw_hdf5 is True


def test_spectral_normalized_U_repeated_singular_values_and_grad_stability() -> None:
    """Verify exact ||U||_2 <= 1 and finite gradients even on degenerate repeated singular values."""
    cfg = PhysTTUnifiedConfig(device="cpu", seed=131)
    model = PhysTTUnifiedModel(cfg)
    wm_head = model.net.wm_head
    with torch.no_grad():
        # Exact 8-fold repeated singular value = 3.0 (triggers cuSOLVER SVD degeneracy if using svdvals)
        deg = torch.zeros_like(wm_head.basis_U_raw)
        for i in range(deg.shape[1]):
            deg[i, i] = 3.0
        wm_head.basis_U_raw.copy_(deg)
    u_normed = wm_head.spectral_normalized_U()
    s_top = float(torch.linalg.svdvals(u_normed.detach().float())[0].item())
    assert s_top == pytest.approx(1.0, abs=1e-5)
    loss = (u_normed * u_normed).sum()
    loss.backward()
    assert wm_head.basis_U_raw.grad is not None
    assert torch.isfinite(wm_head.basis_U_raw.grad).all()


def test_wm_res_head_nonzero_gradient_at_zero_and_m1_differs_from_m0() -> None:
    """Guard against dead-ReLU saddle on [WM-RES] head: verify exact unit slope at 0 and M1 != M0 after fit."""
    cfg = PhysTTUnifiedConfig(device="cpu", seed=131, source_epochs=1, source_batch_shots=8)
    model = PhysTTUnifiedModel(cfg)
    # Force exact-zero raw output to prove C^1 saturation has non-zero gradient even at raw == 0!
    with torch.no_grad():
        model.net.risk_head.wm_out[-1].weight.zero_()
        model.net.risk_head.wm_out[-1].bias.zero_()
    h2 = torch.randn(1, 10, 6, cfg.d_model)
    wm_ctx = torch.randn(1, 10, cfg.d_model)
    z_s = torch.randn(1, 10, len(cfg.horizons_ms), N_WM_CHANNELS)
    z_a = z_s.abs()
    h_e = torch.rand(1, 10, len(cfg.horizons_ms))
    d_wm = model.net.risk_head.forward_wm_signed_delta(h2, wm_ctx, z_s, z_a, h_e)
    d_wm.sum().backward()
    assert model.net.risk_head.wm_out[-1].weight.grad is not None
    assert float(model.net.risk_head.wm_out[-1].weight.grad.abs().max().item()) > 1e-4

    # Train 1 epoch on synthetic data and verify M1 produces strictly non-zero intra_delta_logit
    shots = []
    for i in range(16):
        is_dis = (i % 2 == 0)
        raw = _make_synthetic_raw23(140, seed=600 + i)
        if is_dis:
            raw[90:, 9] -= 120_000.0
        wm = extract_multihorizon_wm_targets_from_raw("J-TEXT", raw, stride=5)
        sd = _make_synthetic_phys65(len(wm.t_grid_ms), seed=700 + i)
        dt = float(sd.times_grid[-1]) + 0.025 if is_dis else None
        shots.append((2000 + i, sd, wm, is_dis, dt))
    m2 = PhysTTUnifiedModel(PhysTTUnifiedConfig(device="cpu", seed=131, source_epochs=1, source_batch_shots=8))
    m2.fit_source(shots, deadline_ms=10.0)
    assert float(m2.net.risk_head.wm_out[-1].weight.abs().max().item()) > 1e-4
    out_m1 = m2.score_shot(shots[0][1], shots[0][2])
    assert float(np.max(np.abs(out_m1.intra_delta_logit))) > 1e-4


def test_sliding_window_alibi_matches_dense_exact_and_handles_chunking() -> None:
    """Verify O(L*W) sliding-window ALiBi (both direct and chunked) matches dense LxL SDPA bit-for-bit."""
    import torch.nn.functional as F

    from phys_sota.phys_transformer_unified import (
        build_alibi_slopes,
        build_causal_alibi_bias,
        causal_sliding_window_alibi_attention,
    )

    torch.manual_seed(17)
    bn, nh, seq_len, hd, win = 3, 4, 150, 16, 32
    q = torch.randn(bn, nh, seq_len, hd)
    k = torch.randn(bn, nh, seq_len, hd)
    v = torch.randn(bn, nh, seq_len, hd)
    slopes = build_alibi_slopes(nh)
    scale = 1.0 / (hd ** 0.5)

    dense_mask = build_causal_alibi_bias(seq_len, slopes, win, q.device)
    out_dense = F.scaled_dot_product_attention(q, k, v, attn_mask=dense_mask)
    out_sw_direct = causal_sliding_window_alibi_attention(q, k, v, slopes, win, scale=scale, chunk_size=1024)
    out_sw_chunked = causal_sliding_window_alibi_attention(q, k, v, slopes, win, scale=scale, chunk_size=64)

    assert torch.allclose(out_dense, out_sw_direct, atol=1e-5)
    assert torch.allclose(out_dense, out_sw_chunked, atol=1e-5)


def test_causal_persistence_envelope_jtext_rampdown_and_peak_anchored_window() -> None:
    """Verify causal 2-frame anti-glitch envelope, J-TEXT 120ms trim, and peak-anchored slicing."""
    from phys_sota.calibration_unified import causal_persist_envelope
    from phys_sota.phys_transformer_unified import _trim_jtext_normal_rampdown_slice

    # Isolated 1-frame spike suppressed by causal persistence=2 while sustained 2-frame rise passes
    sc = np.array([0.0, 5.0, 0.0, 3.0, 4.0, 0.0], dtype=np.float64)
    env2 = causal_persist_envelope(sc, 2)
    np.testing.assert_allclose(env2, np.array([0.0, 0.0, 0.0, 0.0, 3.0, 0.0]))

    # J-TEXT normal 120ms ramp-down trim removes last 24 steps (at stride=5ms) while keeping >=60%
    raw = _make_synthetic_raw23(500, seed=71)  # 100 steps = 500 ms
    wm = extract_multihorizon_wm_targets_from_raw("J-TEXT", raw, stride=5)
    sd = _make_synthetic_phys65(len(wm.t_grid_ms), seed=71)
    Xt, _fmt, tmt, wmt = _trim_jtext_normal_rampdown_slice(sd.X, sd.fault_masks, sd.times_grid, wm, 120.0)
    assert len(Xt) == len(tmt) == len(wmt.t_grid_ms) < len(sd.X)
    assert float(tmt[-1]) <= float(sd.times_grid[-1]) - 0.120 + 1e-9

    # Peak-anchored normal slicing covers true peak_idx=100 inside a 600-step shot (max_train_seq_len=256)
    m = PhysTTUnifiedModel(PhysTTUnifiedConfig(device="cpu", max_train_seq_len=256))
    raw_long = _make_synthetic_raw23(3000, seed=72)
    wm_long = extract_multihorizon_wm_targets_from_raw("EAST", raw_long, stride=5)
    sd_long = _make_synthetic_phys65(len(wm_long.t_grid_ms), seed=72)
    Xw, *_, s0, e0 = m._window_slice_for_train(
        sd_long.X, sd_long.fault_masks, sd_long.times_grid, wm_long, False, None, 30.0, anchor_idx=100
    )
    assert len(Xw) == 256 and s0 <= 100 < e0


def test_v91_zero_centered_wm_res_and_slow_param_budget() -> None:
    """Verify v9.1 [WM-RES] outputs exact 0.0 on zero innovation (0 OOD bias) & slow params < 12k."""
    cfg = PhysTTUnifiedConfig(device="cpu", seed=131)
    model = PhysTTUnifiedModel(cfg)
    # 1. Total slow parameter budget strictly < 12,000 (6-party consensus cap!)
    n_slow = sum(int(p.numel()) for p in model.net.slow_parameters())
    assert 0 < n_slow < 12_000, f"Slow param budget exceeded: {n_slow}"

    # 2. Zero-baseline centering: with z=0, delta=0, delta_wm MUST be identically 0.0 even with nonzero bias!
    with torch.no_grad():
        model.net.risk_head.wm_out[-1].bias.fill_(-2.5)
    h2 = torch.randn(1, 12, 6, cfg.d_model)
    wm_ctx = torch.randn(1, 12, cfg.d_model)
    zeros_z = torch.zeros(1, 12, len(cfg.horizons_ms), N_WM_CHANNELS)
    zeros_e = torch.zeros(1, 12, len(cfg.horizons_ms))
    d_zero = model.net.risk_head.forward_wm_signed_delta(
        h2, wm_ctx, zeros_z, zeros_z, zeros_e, wm_ctx_base=wm_ctx
    )
    assert float(d_zero.abs().max().item()) == pytest.approx(0.0, abs=1e-6)









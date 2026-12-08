"""Comprehensive tests for compact 51-feature, 5-pathway strictly causal physics feature bank (`phys51_sota`)."""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from adaptive_transfer.data_io import (
    IDX_BT,
    IDX_CIII,
    IDX_DY,
    IDX_IP,
    IDX_MIR_AMP,
    IDX_MIR_FRE,
    IDX_MNM,
    IDX_N1_AMP,
    IDX_QA_PROXY,
    IDX_V_LOOP,
    IDX_XUV_RATIO,
    RAW23,
    ShotSignals,
    load_jtext_splits,
    read_signals,
    sanitize_raw23,
)
from phys_sota.physics_features import (
    CACHE_VERSION,
    DEFAULT_SOURCE_SCALES,
    FAULT_MASK_NAMES,
    FEATURE_INDEX,
    FEATURE_NAMES,
    IDX_FEAT_CIRCUIT_RAMP,
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_GAMMA,
    IDX_FEAT_VDE_POWER,
    MONOTONE_CONSTRAINTS,
    N_FEATURES,
    PATHWAY_DESCRIPTIONS,
    PATHWAY_FEATURES,
    PATHWAY_INDEX_MAP,
    PATHWAY_INDICES,
    PATHWAY_MONOTONE_CONSTRAINTS,
    PATHWAY_NAMES,
    PATHWAY_SLICES,
    STRIDE,
    TOKAMAK_SPECS,
    OnlinePhysicsExtractor,
    PhysicsFeatureCache,
    PhysicsShotData,
    PhysicsSourceScales,
    TokamakSpec,
    batch_extract,
    classify_ip_band,
    fit_source_scales,
    get_tokamak_spec,
)


@pytest.fixture(scope="module")
def jtext_scales() -> PhysicsSourceScales:
    """Fit source scales strictly on 40 representative J-TEXT train shots (fast & realistic)."""
    jt_train = load_jtext_splits()["train"][::33][:40]
    sigs = [read_signals("J-TEXT", s) for s in jt_train]
    return fit_source_scales(sigs)


def _make_synthetic_shot(
    t_len: int = 400,
    device: str = "EAST",
    start_time: float = 3.0,
) -> ShotSignals:
    """Build a clean quiet flat-top synthetic shot for deterministic physics unit tests."""
    times = start_time + np.arange(t_len, dtype=np.float64) * 0.001
    raw = np.zeros((t_len, len(RAW23)), dtype=np.float64)
    rng = np.random.default_rng(42)

    raw[:, IDX_BT] = 2.4 + 0.001 * rng.standard_normal(t_len)
    raw[:, IDX_IP] = (400_000.0 if device == "EAST" else 160.0) + 200.0 * rng.standard_normal(t_len)
    raw[:, IDX_V_LOOP] = 0.30 + 0.005 * rng.standard_normal(t_len)
    raw[:, IDX_CIII] = 0.05 + 0.002 * rng.standard_normal(t_len)
    raw[:, IDX_DY] = 5.0 + 0.01 * rng.standard_normal(t_len)
    raw[:, IDX_N1_AMP] = 800.0 + 2.0 * rng.standard_normal(t_len)
    raw[:, IDX_XUV_RATIO] = 1.0 + 0.01 * rng.standard_normal(t_len)
    raw[:, RAW23.index("Mir_VV")] = 0.01 + 0.0005 * rng.standard_normal(t_len)
    raw[:, RAW23.index("ne_nG")] = 8.0 + 0.05 * rng.standard_normal(t_len)
    raw[:, RAW23.index("sxr_mean")] = 0.20 + 0.002 * rng.standard_normal(t_len)
    raw[:, RAW23.index("sxr_var")] = 0.01 + 0.0002 * rng.standard_normal(t_len)
    raw[:, RAW23.index("xuv_var")] = 0.02 + 0.0005 * rng.standard_normal(t_len)

    values, avail, masks = sanitize_raw23(device, raw)
    return ShotSignals(
        device=device,
        shot=999999,
        times=times,
        values=values,
        available=avail,
        masks=masks,
        ip_A=values[:, IDX_IP].copy(),
        rate=1000.0,
        start_time=start_time,
        meta={"ip_init_A": float(np.median(np.abs(values[:100, IDX_IP])))},
    )


def test_pathway_contract_and_no_raw_ip_bt() -> None:
    assert CACHE_VERSION == "phys51_sota"
    assert PhysicsFeatureCache.CACHE_VERSION == "phys51_sota"
    assert N_FEATURES == 51
    assert len(FEATURE_NAMES) == 51
    assert len(set(FEATURE_NAMES)) == 51
    assert PATHWAY_NAMES == ("P1", "P2", "P3", "P4", "P5")
    assert set(PATHWAY_DESCRIPTIONS) == set(PATHWAY_NAMES)
    assert FAULT_MASK_NAMES == ("m_Bt", "m_CIII", "m_mir")
    assert PATHWAY_INDEX_MAP == PATHWAY_INDICES

    # Contiguous partition 0..51 with exact pathway sizes (12, 12, 8, 10, 9)
    expected_sizes = {"P1": 12, "P2": 12, "P3": 8, "P4": 10, "P5": 9}
    covered: list[int] = []
    for p in PATHWAY_NAMES:
        sl = PATHWAY_SLICES[p]
        idxs = list(range(sl.start, sl.stop))
        assert tuple(idxs) == PATHWAY_INDICES[p]
        assert len(idxs) == expected_sizes[p]
        assert tuple(FEATURE_NAMES[i] for i in idxs) == PATHWAY_FEATURES[p]
        assert PATHWAY_MONOTONE_CONSTRAINTS[p] == MONOTONE_CONSTRAINTS[sl]
        covered.extend(idxs)
    assert covered == list(range(51))

    # Index constants match exact feature positions
    assert IDX_FEAT_CIRCUIT_RAMP == FEATURE_INDEX["circuit_ramp_disc"]
    assert IDX_FEAT_VDE_POWER == FEATURE_INDEX["vde_runaway_power"]
    assert IDX_FEAT_VDE_GAMMA == FEATURE_INDEX["vde_gamma_growth"]
    assert IDX_FEAT_COHERENCE == FEATURE_INDEX["pathway_coherence"]

    # Dead/inverted features cleanly pruned; 5 phys43 + 8 phys51 proven invariants present
    assert "sxr_var_collapse" not in FEATURE_INDEX
    assert "xuv_kurt_shift" not in FEATURE_INDEX
    for feat in (
        "circuit_ramp_disc",
        "neg_dx_jump15",
        "vde_gamma_growth",
        "sxr_over_ne2_drop",
        "decaf_mhd_to_cqvde",
        "std32_ip_rel",
        "ip_drop_128",
        "z_unabs_start",
        "dy_gated_abs",
        "mir_amp_growth_20_100",
        "xuv_over_sxr_hollow",
        "std32_log_xuv",
        "decaf_rad_to_cqvde",
    ):
        assert feat in FEATURE_INDEX
        assert MONOTONE_CONSTRAINTS[FEATURE_INDEX[feat]] == 1

    # Monotonicity vector contract
    assert len(MONOTONE_CONSTRAINTS) == 51
    assert set(MONOTONE_CONSTRAINTS) <= {-1, 0, 1}
    assert MONOTONE_CONSTRAINTS[FEATURE_INDEX["ip_gated_dev"]] == -1
    assert MONOTONE_CONSTRAINTS[FEATURE_INDEX["sxr_kurt_level"]] == 0
    assert MONOTONE_CONSTRAINTS[FEATURE_INDEX["sxr_skew_level"]] == 0
    assert MONOTONE_CONSTRAINTS[FEATURE_INDEX["ne_gated_dev"]] == 0
    assert MONOTONE_CONSTRAINTS[FEATURE_INDEX["qa_log_ratio"]] == 0

    # Raw Ip, raw Bt, MNM, qa_proxy, and elapsed time must never appear in FEATURE_NAMES
    forbidden = {"ip", "Ip", "ip_MA", "Bt", "MNM", "qa_proxy", "StartTime", "elapsed_time"}
    assert not (set(FEATURE_NAMES) & forbidden)


def test_empty_shot_handling(jtext_scales: PhysicsSourceScales) -> None:
    empty_sig = ShotSignals(
        device="EAST",
        shot=0,
        times=np.empty(0, dtype=np.float64),
        values=np.empty((0, 23), dtype=np.float32),
        available=np.empty((0, 23), dtype=bool),
        masks={
            "bt_valid": np.empty(0, dtype=bool),
            "ciii_valid": np.empty(0, dtype=bool),
            "mir_active": np.empty(0, dtype=bool),
            "xuv_ratio_raw_valid": np.empty(0, dtype=bool),
        },
        ip_A=np.empty(0, dtype=np.float32),
        rate=1000.0,
        start_time=3.0,
        meta={},
    )
    res = batch_extract(empty_sig, source_scales=jtext_scales)
    assert isinstance(res, PhysicsShotData)
    assert res.times_grid.shape == (0,)
    assert res.X.shape == (0, 51) and res.X.dtype == np.float32
    assert res.vde_power.shape == (0,)
    assert res.vde_gamma.shape == (0,)
    assert res.circuit_ramp_disc.shape == (0,)
    assert res.coherence.shape == (0,)
    assert res.fault_masks.shape == (0, 3)
    assert np.isnan(res.ip_init_A)
    assert res.ip_band == "unknown"


def test_strict_prefix_truncation_causality(jtext_scales: PhysicsSourceScales) -> None:
    """Mutating ANY sample strictly after index K must produce ZERO change for grid <= K."""
    sig = read_signals("EAST", 82847)
    n_test = 600
    sig_base = replace(
        sig,
        times=sig.times[:n_test],
        values=sig.values[:n_test],
        available=sig.available[:n_test],
        masks={k: v[:n_test] for k, v in sig.masks.items()},
        ip_A=sig.ip_A[:n_test],
    )
    res_base = batch_extract(sig_base, stride=STRIDE, source_scales=jtext_scales)
    assert np.isfinite(res_base.X).all()

    for cut in (0, 5, 19, 31, 32, 120, 250):
        raw_mut = sig_base.values.astype(np.float64).copy()
        raw_mut[cut + 1 :, :] = 9.9e6
        raw_mut[cut + 1 :, IDX_CIII] = -10.0
        raw_mut[cut + 1 :, IDX_BT] = 0.01
        raw_mut[cut + 1 :, IDX_XUV_RATIO] = np.nan
        if cut + 2 < n_test:
            raw_mut[cut + 2, IDX_XUV_RATIO] = np.inf
        vals_m, avail_m, masks_m = sanitize_raw23("EAST", raw_mut)
        sig_mut = replace(
            sig_base,
            values=vals_m,
            available=avail_m,
            masks=masks_m,
            ip_A=vals_m[:, IDX_IP].copy(),
        )
        res_mut = batch_extract(sig_mut, stride=STRIDE, source_scales=jtext_scales)
        assert np.isfinite(res_mut.X).all()

        n_grid_ok = (cut // STRIDE) + 1
        np.testing.assert_array_equal(res_mut.X[:n_grid_ok], res_base.X[:n_grid_ok])
        np.testing.assert_array_equal(res_mut.vde_power[:n_grid_ok], res_base.vde_power[:n_grid_ok])
        np.testing.assert_array_equal(res_mut.coherence[:n_grid_ok], res_base.coherence[:n_grid_ok])
        np.testing.assert_array_equal(res_mut.fault_masks[:n_grid_ok], res_base.fault_masks[:n_grid_ok])
        if cut >= 99:
            assert res_mut.ip_init_A == res_base.ip_init_A
            assert res_mut.ip_band == res_base.ip_band


def test_qa_proxy_1_454x_and_mnm_exact_invariance(jtext_scales: PhysicsSourceScales) -> None:
    """Scaling qa_proxy (unlisted547 1.454x bug) or mutating MNM must change outputs by exact 0.0."""
    sig_orig = read_signals("EAST", 53825)
    assert sig_orig.masks["bt_valid"].all()
    res_orig = batch_extract(sig_orig, source_scales=jtext_scales)

    for factor in (1.454007, 0.687754, 100.0, 0.0):
        vals = sig_orig.values.copy()
        vals[:, IDX_QA_PROXY] = (vals[:, IDX_QA_PROXY].astype(np.float64) * factor).astype(np.float32)
        vals[:, IDX_MNM] = 9999.0
        sig_mod = replace(sig_orig, values=vals)
        res_mod = batch_extract(sig_mod, source_scales=jtext_scales)
        np.testing.assert_array_equal(res_mod.X, res_orig.X)
        np.testing.assert_array_equal(res_mod.vde_power, res_orig.vde_power)
        np.testing.assert_array_equal(res_mod.coherence, res_orig.coherence)
        np.testing.assert_array_equal(res_mod.fault_masks, res_orig.fault_masks)


def test_starttime_shift_17_5s_exact_invariance(jtext_scales: PhysicsSourceScales) -> None:
    """Shifting StartTime by +17.5 s (or -2.5 s) must produce exact 0.0 feature change."""
    sig_orig = read_signals("EAST", 54006)  # unlisted547 early StartTime shot
    res_orig = batch_extract(sig_orig, source_scales=jtext_scales)

    for shift in (17.5, -2.5):
        sig_shift = replace(
            sig_orig,
            times=sig_orig.times + shift,
            start_time=sig_orig.start_time + shift,
        )
        res_shift = batch_extract(sig_shift, source_scales=jtext_scales)
        np.testing.assert_allclose(res_shift.times_grid, res_orig.times_grid + shift, rtol=0.0, atol=1e-9)
        np.testing.assert_array_equal(res_shift.X, res_orig.X)
        np.testing.assert_array_equal(res_shift.vde_power, res_orig.vde_power)
        np.testing.assert_array_equal(res_shift.coherence, res_orig.coherence)
        np.testing.assert_array_equal(res_shift.fault_masks, res_orig.fault_masks)
        assert res_shift.ip_init_A == res_orig.ip_init_A
        assert res_shift.ip_band == res_orig.ip_band


def test_real_sensor_faults_and_xuv_nan_inf_handling(jtext_scales: PhysicsSourceScales) -> None:
    """Verify real EAST xuv_ratio NaN/Inf shots, Bt<0.5T blackout, CIII -10V rail, and flatline CIII."""
    # 1. Real EAST xuv_ratio NaN/Inf shots
    for sid in (66723, 82847, 84370):
        sig = read_signals("EAST", sid)
        assert not sig.masks["xuv_ratio_raw_valid"].all()
        res = batch_extract(sig, source_scales=jtext_scales)
        assert np.isfinite(res.X).all()
        assert np.isfinite(res.vde_power).all()
        assert np.isfinite(res.coherence).all()
        assert np.all((res.coherence >= 0.0) & (res.coherence <= 4.0 + 1e-6))
        assert np.all(res.vde_power >= 0.0)

    # 2. Real EAST shot 71203: BOTH Bt < 0.5 T (~0.026 T) AND CIII stuck at -9.9997 V rail
    sig_bad = read_signals("EAST", 71203)
    res_bad = batch_extract(sig_bad, source_scales=jtext_scales)
    assert np.isfinite(res_bad.X).all()
    assert np.all(res_bad.fault_masks[:, 0] == 0.0)  # m_Bt == 0
    assert np.all(res_bad.fault_masks[:, 1] == 0.0)  # m_CIII == 0
    assert np.all(res_bad.X[:, FEATURE_INDEX["inv_qa_shift"]] == 0.0)
    assert np.all(res_bad.X[:, FEATURE_INDEX["qa_log_ratio"]] == 0.0)
    assert np.all(res_bad.X[:, FEATURE_INDEX["ciii_impurity_jump"]] == 0.0)

    # 3. Synthetic non-rail frozen CIII flatline (+2.5 V constant) caught by rolling_std20 <= 1e-6
    sig_flat = _make_synthetic_shot(t_len=200, device="EAST")
    vals = sig_flat.values.copy()
    vals[:, IDX_CIII] = 2.5
    avail = sig_flat.available.copy()
    avail[:, IDX_CIII] = True
    masks = dict(sig_flat.masks)
    masks["ciii_valid"] = np.ones(200, dtype=bool)
    sig_flat = replace(sig_flat, values=vals, available=avail, masks=masks)
    res_flat = batch_extract(sig_flat, stride=5, source_scales=jtext_scales)
    # After 20 samples (grid idx >= 4, t >= 20), rolling_std20 == 0 -> m_CIII == 0
    assert np.all(res_flat.fault_masks[4:, 1] == 0.0)
    assert np.all(res_flat.X[4:, FEATURE_INDEX["ciii_impurity_jump"]] == 0.0)


def test_physics_vde_runaway_gated_baseline_and_mode_lock(jtext_scales: PhysicsSourceScales) -> None:
    """Verify DECAF VDE runaway sign logic, gated baseline freezing, and mode-lock duality."""
    # 1. VDE runaway (moving AWAY from baseline) vs recovery (moving BACK toward baseline)
    sig = _make_synthetic_shot(t_len=400, device="EAST")
    vals = sig.values.copy()
    # Quiet until t=150 (dy=5.0), runaway upward t=150..220 (5.0 -> 15.0), recovery t=230..300 (15.0 -> 5.0)
    vals[150:220, IDX_DY] = np.linspace(5.0, 15.0, 70)
    vals[220:230, IDX_DY] = 15.0
    vals[230:300, IDX_DY] = np.linspace(15.0, 5.0, 70)
    sig_vde = replace(sig, values=vals)
    res_vde = batch_extract(sig_vde, stride=5, source_scales=jtext_scales)
    # During runaway (t=180..215 -> grid 36..43): vde_power strongly positive
    assert float(np.max(res_vde.vde_power[36:44])) > 1.0
    # During recovery (t=255..285 -> grid 51..57): dy > base but dy_dot < 0 -> vde_power == 0!
    assert float(np.max(res_vde.vde_power[51:57])) == 0.0
    # Speed is still non-zero during recovery, proving vde_runaway_power specifically filters direction!
    assert float(np.max(res_vde.X[51:57, FEATURE_INDEX["dy_speed"]])) > 1.0

    # 2. n1_rms_burst & n1_level_dev respond to BOTH active MHD freq spin-down AND n=1 surge
    sig_mhd = _make_synthetic_shot(t_len=400, device="EAST")
    vals_m = sig_mhd.values.copy()
    masks_m = {k: v.copy() for k, v in sig_mhd.masks.items()}
    # Active rotating MHD at t=100..200 with frequency spinning down 500 Hz -> 50 Hz
    vals_m[100:200, IDX_MIR_AMP] = 5.0
    vals_m[100:150, IDX_MIR_FRE] = 500.0
    vals_m[150:200, IDX_MIR_FRE] = np.linspace(500.0, 50.0, 50)
    masks_m["mir_active"][100:200] = True
    # Silent STFT at t=250..380 with sudden nonlinear n=1 locked-mode surge
    vals_m[250:380, IDX_MIR_AMP] = 0.0
    vals_m[250:380, IDX_MIR_FRE] = 0.0
    masks_m["mir_active"][250:380] = False
    vals_m[300:380, IDX_N1_AMP] = 800.0 + np.linspace(0.0, 600.0, 80)
    sig_mhd = replace(sig_mhd, values=vals_m, masks=masks_m)
    res_mhd = batch_extract(sig_mhd, stride=5, source_scales=jtext_scales)
    rms_idx = FEATURE_INDEX["n1_rms_burst"]
    lvl_idx = FEATURE_INDEX["n1_level_dev"]
    # Active spin-down lifts n1_rms_burst at t=180..195 (grid 36..39) above steady 500 Hz (grid 22..29)
    assert float(np.max(res_mhd.X[36:40, rms_idx])) > float(np.max(res_mhd.X[22:30, rms_idx])) + 0.1
    # n=1 RMS burst & level dev strongly positive during n=1 surge (grid 70..75)
    assert float(np.max(res_mhd.X[70:76, rms_idx])) > 0.7
    assert float(np.max(res_mhd.X[70:76, lvl_idx])) > 0.5

    # 3. dy_osc_std32 catches vertical oscillation, mir_vv_std32 catches persistent MHD activity,
    #    sxr_kurt_level/sxr_skew_level track dimensionless spatial moments, and ne_vol_ratio spikes positively
    sig_osc = _make_synthetic_shot(t_len=350, device="EAST")
    vals_o = sig_osc.values.copy()
    t_osc = np.arange(150, dtype=np.float64)
    vals_o[200:350, IDX_DY] = 5.0 + 2.5 * np.sin(2.0 * np.pi * t_osc / 12.0)
    vals_o[200:350, RAW23.index("dx_a")] = 3.0 * np.sin(2.0 * np.pi * t_osc / 10.0)
    vals_o[200:350, IDX_V_LOOP] = 0.30 + 0.6 * np.sin(2.0 * np.pi * t_osc / 8.0)
    vals_o[200:350, RAW23.index("Mir_VV")] = 0.5 * np.sin(2.0 * np.pi * t_osc / 8.0)
    vals_o[200:350, RAW23.index("sxr_mean")] = 0.20 + 0.08 * np.sin(2.0 * np.pi * t_osc / 8.0)
    vals_o[200:350, RAW23.index("sxr_kurt")] = 3.0
    vals_o[200:350, RAW23.index("sxr_skew")] = 1.5
    vals_o[200:350, RAW23.index("xuv_kurt")] = 3.0
    vals_o[200:350, RAW23.index("xuv_skew")] = 1.5 * np.sin(2.0 * np.pi * t_osc / 8.0)
    vals_o[200:350, RAW23.index("ne_nG")] = 8.0 + 1.5 * np.sin(2.0 * np.pi * t_osc / 6.0)
    vals_o[200:350, IDX_IP] = 320_000.0  # 20% Ip drop -> ip_gated_dev < 0, qa_log_ratio > 0
    sig_osc = replace(sig_osc, values=vals_o)
    res_osc = batch_extract(sig_osc, stride=5, source_scales=jtext_scales)
    assert float(np.max(res_osc.X[50:, FEATURE_INDEX["dy_osc_std32"]])) > 2.0
    assert float(np.max(res_osc.X[50:, FEATURE_INDEX["dx_osc_std32"]])) > 1.0
    assert float(np.max(res_osc.X[50:, FEATURE_INDEX["vloop_std32"]])) > 0.7
    assert float(np.min(res_osc.X[50:, FEATURE_INDEX["ip_gated_dev"]])) < -1.0
    assert float(np.max(res_osc.X[50:, FEATURE_INDEX["qa_log_ratio"]])) > 0.1
    assert float(np.max(res_osc.X[50:, FEATURE_INDEX["mir_vv_std32"]])) > 0.5
    assert float(np.max(res_osc.X[50:, FEATURE_INDEX["sxr_core_osc"]])) > 1.0
    assert float(np.max(res_osc.X[50:, FEATURE_INDEX["sxr_kurt_level"]])) > 0.5
    assert float(np.max(res_osc.X[50:, FEATURE_INDEX["sxr_skew_level"]])) > 0.8
    assert float(np.max(res_osc.X[50:, FEATURE_INDEX["xuv_skew_std32"]])) > 1.0
    assert np.all(res_osc.X[:, FEATURE_INDEX["ne_vol_ratio"]] >= 0.0)
    assert float(np.max(res_osc.X[50:, FEATURE_INDEX["ne_vol_ratio"]])) > 1.0
    # pos_amp_dev == hypot(dy_prefix_dev, dx_prefix_dev)
    np.testing.assert_allclose(
        res_osc.X[:, FEATURE_INDEX["pos_amp_dev"]],
        np.hypot(res_osc.X[:, FEATURE_INDEX["dy_prefix_dev"]], res_osc.X[:, FEATURE_INDEX["dx_prefix_dev"]]),
        rtol=1e-5,
        atol=1e-5,
    )

    # 4. Precursor-gated slow baseline freezes on sustained 300 ms ramp (never absorbed!)
    sig_ramp = _make_synthetic_shot(t_len=500, device="EAST")
    vals_r = sig_ramp.values.copy()
    vals_r[150:450, IDX_V_LOOP] = 0.30 + np.linspace(0.0, 2.0, 300)
    vals_r[450:500, IDX_V_LOOP] = 2.30
    sig_ramp = replace(sig_ramp, values=vals_r)
    res_ramp = batch_extract(sig_ramp, stride=5, source_scales=jtext_scales)
    vl_idx = FEATURE_INDEX["vloop_excess"]
    assert float(res_ramp.X[25, vl_idx]) < 0.3  # quiet flat-top at t=125 ms
    assert float(res_ramp.X[98, vl_idx]) > 1.5  # still strongly elevated at t=490 ms

    # 5. Multi-pathway coherence: low on quiet flat-top, high when P1..P4 surge simultaneously
    sig_coh = _make_synthetic_shot(t_len=350, device="EAST")
    vals_c = sig_coh.values.copy()
    masks_c = {k: v.copy() for k, v in sig_coh.masks.items()}
    vals_c[200:350, IDX_V_LOOP] = 2.5                 # P1 surge
    vals_c[200:350, IDX_DY] = np.linspace(5.0, 20.0, 150)  # P2 VDE runaway
    vals_c[200:350, IDX_MIR_AMP] = 25.0               # P3 active MHD
    masks_c["mir_active"][200:350] = True
    vals_c[200:350, RAW23.index("xuv_var")] = 0.5     # P4 XUV radiation burst
    sig_coh = replace(sig_coh, values=vals_c, masks=masks_c)
    res_coh = batch_extract(sig_coh, stride=5, source_scales=jtext_scales)
    assert float(np.median(res_coh.coherence[10:35])) < 0.8
    assert float(np.max(res_coh.coherence[50:])) > 2.8


def test_phys43_transfer_five_new_invariants(jtext_scales: PhysicsSourceScales) -> None:
    """Verify exact physical directionality & causality of all 5 added phys43_transfer invariants."""
    # 1. F7 circuit_ramp_disc: positive on resistive collapse [Ip↓, V_loop↑], negative on ramp-down [Ip↓, V_loop↓]
    sig_cq = _make_synthetic_shot(t_len=350, device="EAST")
    vals_cq = sig_cq.values.copy()
    vals_cq[200:350, IDX_IP] = np.linspace(400_000.0, 300_000.0, 150)
    vals_cq[200:350, IDX_V_LOOP] = 1.8
    res_cq = batch_extract(replace(sig_cq, values=vals_cq), stride=5, source_scales=jtext_scales)
    assert float(np.max(res_cq.circuit_ramp_disc[45:])) > 1.5

    sig_rd = _make_synthetic_shot(t_len=350, device="EAST")
    vals_rd = sig_rd.values.copy()
    vals_rd[200:350, IDX_IP] = np.linspace(400_000.0, 300_000.0, 150)
    vals_rd[200:350, IDX_V_LOOP] = -0.5
    res_rd = batch_extract(replace(sig_rd, values=vals_rd), stride=5, source_scales=jtext_scales)
    assert float(np.min(res_rd.circuit_ramp_disc[45:])) < -1.5

    # 2. F9 neg_dx_jump15: fires ONLY on inward Shafranov collapse (dx_a dropping), zero on outward motion
    sig_dx_in = _make_synthetic_shot(t_len=300, device="EAST")
    vals_in = sig_dx_in.values.copy()
    vals_in[150:220, RAW23.index("dx_a")] = np.linspace(0.0, -8.0, 70)
    res_dx_in = batch_extract(replace(sig_dx_in, values=vals_in), stride=5, source_scales=jtext_scales)
    assert float(np.max(res_dx_in.X[32:45, FEATURE_INDEX["neg_dx_jump15"]])) > 1.0

    sig_dx_out = _make_synthetic_shot(t_len=300, device="EAST")
    vals_out = sig_dx_out.values.copy()
    vals_out[150:220, RAW23.index("dx_a")] = np.linspace(0.0, +8.0, 70)
    res_dx_out = batch_extract(replace(sig_dx_out, values=vals_out), stride=5, source_scales=jtext_scales)
    assert float(np.max(res_dx_out.X[32:45, FEATURE_INDEX["neg_dx_jump15"]])) < 0.15

    # 3. F10 vde_gamma_growth: fires strongly at small early VDE runaway, strictly 0 during recovery
    sig_vg = _make_synthetic_shot(t_len=350, device="EAST")
    vals_vg = sig_vg.values.copy()
    vals_vg[150:210, IDX_DY] = 5.0 + np.linspace(0.0, 2.5, 60)   # small ~5.5% a runaway
    vals_vg[210:220, IDX_DY] = 7.5
    vals_vg[220:280, IDX_DY] = 7.5 - np.linspace(0.0, 2.5, 60)   # recovery toward baseline
    res_vg = batch_extract(replace(sig_vg, values=vals_vg), stride=5, source_scales=jtext_scales)
    assert float(np.max(res_vg.vde_gamma[34:43])) > 1.0
    assert float(np.max(res_vg.vde_gamma[49:56])) == 0.0

    # 4. F2 sxr_over_ne2_drop: isolates core Te drop even when sxr_mean is flat and ne rises; safe on <=0
    sig_te = _make_synthetic_shot(t_len=350, device="EAST")
    vals_te = sig_te.values.copy()
    vals_te[200:350, RAW23.index("ne_nG")] = 16.0  # 2x density rise at constant sxr_mean -> 4x Te drop!
    res_te = batch_extract(replace(sig_te, values=vals_te), stride=5, source_scales=jtext_scales)
    assert float(np.max(res_te.X[50:, FEATURE_INDEX["sxr_over_ne2_drop"]])) > 1.0

    # Pure density rise at constant Te (sxr_mean ~ ne^2 = 4x) -> sxr_over_ne2_drop stays ~0!
    vals_const_te = sig_te.values.copy()
    vals_const_te[200:350, RAW23.index("ne_nG")] = 16.0
    vals_const_te[200:350, RAW23.index("sxr_mean")] = 0.80
    res_const_te = batch_extract(replace(sig_te, values=vals_const_te), stride=5, source_scales=jtext_scales)
    assert float(np.max(res_const_te.X[55:, FEATURE_INDEX["sxr_over_ne2_drop"]])) < 0.2

    # Safe when sxr_mean <= 0 or ne_nG <= 0
    vals_neg = sig_te.values.copy()
    vals_neg[:, RAW23.index("sxr_mean")] = -0.05
    res_neg = batch_extract(replace(sig_te, values=vals_neg), stride=5, source_scales=jtext_scales)
    assert np.isfinite(res_neg.X).all()
    assert np.all(res_neg.X[:, FEATURE_INDEX["sxr_over_ne2_drop"]] == 0.0)

    # 5. F14 decaf_mhd_to_cqvde: asymmetric causal precedence (MHD -> CQ/VDE fires; CQ/VDE -> MHD stays low)
    sig_fwd = _make_synthetic_shot(t_len=400, device="EAST")
    vals_f = sig_fwd.values.copy()
    masks_f = {k: v.copy() for k, v in sig_fwd.masks.items()}
    vals_f[180:230, IDX_MIR_AMP] = 20.0             # P3 MHD burst at t=180..230 ms
    masks_f["mir_active"][180:230] = True
    vals_f[240:320, IDX_V_LOOP] = 2.2               # P1 resistive surge 10..90 ms AFTER P3!
    res_fwd = batch_extract(replace(sig_fwd, values=vals_f, masks=masks_f), stride=5, source_scales=jtext_scales)

    sig_rev = _make_synthetic_shot(t_len=400, device="EAST")
    vals_rv = sig_rev.values.copy()
    masks_rv = {k: v.copy() for k, v in sig_rev.masks.items()}
    vals_rv[180:230, IDX_V_LOOP] = 2.2              # P1 surge FIRST (before P3!)
    vals_rv[280:330, IDX_MIR_AMP] = 20.0            # P3 burst 50 ms AFTER P1 finished
    masks_rv["mir_active"][280:330] = True
    res_rev = batch_extract(replace(sig_rev, values=vals_rv, masks=masks_rv), stride=5, source_scales=jtext_scales)

    decaf_idx = FEATURE_INDEX["decaf_mhd_to_cqvde"]
    assert float(np.max(res_fwd.X[48:64, decaf_idx])) > 1.0
    assert float(np.max(res_rev.X[36:46, decaf_idx])) < 0.4
    assert float(np.max(res_fwd.X[48:64, decaf_idx])) > 2.5 * float(np.max(res_rev.X[36:46, decaf_idx]))


def test_phys51_sota_eight_new_invariants(jtext_scales: PhysicsSourceScales) -> None:
    """Verify exact physical directionality & causality of all 8 added phys51_sota invariants."""
    # 1. std32_ip_rel, ip_drop_128, z_unabs_start, dy_gated_abs, xuv_over_sxr_hollow, std32_log_xuv
    sig = _make_synthetic_shot(t_len=450, device="EAST")
    vals = sig.values.copy()
    t_osc = np.arange(200, dtype=np.float64)
    vals[250:450, IDX_IP] = np.linspace(400_000.0, 320_000.0, 200) + 8_000.0 * np.sin(2.0 * np.pi * t_osc / 8.0)
    vals[250:450, IDX_V_LOOP] = 0.30 + np.linspace(0.0, 1.5, 200)
    vals[250:450, IDX_DY] = 5.0 + np.linspace(0.0, 6.0, 200)
    vals[250:450, RAW23.index("xuv_var")] = 0.02 * np.exp(1.5 + 0.8 * np.sin(2.0 * np.pi * t_osc / 8.0))
    vals[250:450, RAW23.index("sxr_mean")] = 0.08
    res = batch_extract(replace(sig, values=vals), stride=5, source_scales=jtext_scales)
    assert float(np.max(res.X[55:, FEATURE_INDEX["std32_ip_rel"]])) > 1.0
    assert float(np.max(res.X[75:, FEATURE_INDEX["ip_drop_128"]])) > 1.0
    assert float(np.max(res.X[70:, FEATURE_INDEX["z_unabs_start"]])) > 1.5
    assert float(np.max(res.X[70:, FEATURE_INDEX["dy_gated_abs"]])) > 1.0
    assert float(np.max(res.X[60:, FEATURE_INDEX["xuv_over_sxr_hollow"]])) > 1.5
    assert float(np.max(res.X[60:, FEATURE_INDEX["std32_log_xuv"]])) > 1.0

    # 2. mir_amp_growth_20_100: spikes when STFT amplitude grows, decays back near 0 on steady saturated MHD
    sig_m = _make_synthetic_shot(t_len=450, device="EAST")
    vals_m = sig_m.values.copy()
    masks_m = {k: v.copy() for k, v in sig_m.masks.items()}
    vals_m[50:250, IDX_MIR_AMP] = 4.0                           # steady saturated MHD for 200 ms
    vals_m[250:320, IDX_MIR_AMP] = np.linspace(4.0, 24.0, 70)   # active tearing mode growth
    vals_m[50:320, IDX_MIR_FRE] = 300.0
    masks_m["mir_active"][50:320] = True
    res_m = batch_extract(replace(sig_m, values=vals_m, masks=masks_m), stride=5, source_scales=jtext_scales)
    mg_idx = FEATURE_INDEX["mir_amp_growth_20_100"]
    assert float(np.max(res_m.X[35:50, mg_idx])) < 0.05   # saturated steady MHD -> ~0
    assert float(np.max(res_m.X[55:65, mg_idx])) > 0.5    # active growth -> strongly positive
    assert np.all(res_m.X[66:, mg_idx] == 0.0)            # m_mir == 0 -> exact 0.0

    # 3. decaf_rad_to_cqvde: asymmetric causal precedence (P4 radiation -> P1/P2 surge fires; reversed stays low)
    sig_rf = _make_synthetic_shot(t_len=450, device="EAST")
    vals_rf = sig_rf.values.copy()
    vals_rf[160:220, RAW23.index("xuv_var")] = 0.6        # P4 radiation burst at t=160..220 ms
    vals_rf[240:320, IDX_V_LOOP] = 2.2                    # P1 resistive surge 20..100 ms AFTER P4!
    res_rf = batch_extract(replace(sig_rf, values=vals_rf), stride=5, source_scales=jtext_scales)

    sig_rr = _make_synthetic_shot(t_len=450, device="EAST")
    vals_rr = sig_rr.values.copy()
    vals_rr[160:220, IDX_V_LOOP] = 2.2                    # P1 surge FIRST (before P4!)
    vals_rr[290:350, RAW23.index("xuv_var")] = 0.6        # P4 burst 70 ms AFTER P1 finished
    res_rr = batch_extract(replace(sig_rr, values=vals_rr), stride=5, source_scales=jtext_scales)

    dr_idx = FEATURE_INDEX["decaf_rad_to_cqvde"]
    assert float(np.max(res_rf.X[48:64, dr_idx])) > 1.8
    assert float(np.max(res_rr.X[32:44, dr_idx])) < 0.8
    assert float(np.max(res_rf.X[48:64, dr_idx])) > 2.5 * float(np.max(res_rr.X[32:44, dr_idx]))


def test_batch_vs_online_exact_parity_across_real_shots(jtext_scales: PhysicsSourceScales) -> None:
    """Verify bit-level / 1e-6 parity between batch_extract and OnlinePhysicsExtractor."""
    test_cases = [
        ("J-TEXT", 1051500),
        ("EAST", 53825),  # Long shot (> 1,200 steps wraps all rings 6x-80x)
        ("EAST", 71203),  # Bt < 0.5 T + CIII -10 V rail
        ("EAST", 82847),  # xuv_ratio NaN/Inf
        ("EAST", 54006),  # unlisted547 early StartTime
    ]
    for dev, sid in test_cases:
        sig = read_signals(dev, sid)
        n_test = min(len(sig.times), 1200)
        sig_sub = replace(
            sig,
            times=sig.times[:n_test],
            values=sig.values[:n_test],
            available=sig.available[:n_test],
            masks={k: v[:n_test] for k, v in sig.masks.items()},
            ip_A=sig.ip_A[:n_test],
        )
        res_b = batch_extract(sig_sub, stride=STRIDE, source_scales=jtext_scales)

        ext = OnlinePhysicsExtractor(source_scales=jtext_scales, stride=STRIDE, device=dev)
        xs, vdes, cohs, fms, ts = [], [], [], [], []
        for i in range(n_test):
            mrow = {
                "bt_valid": bool(sig_sub.masks["bt_valid"][i]),
                "ciii_valid": bool(sig_sub.masks["ciii_valid"][i]),
                "mir_active": bool(sig_sub.masks["mir_active"][i]),
            }
            out = ext.push(float(sig_sub.times[i]), sig_sub.values[i], sig_sub.available[i], mrow)
            if out is not None:
                ts.append(out.time)
                xs.append(out.x)
                vdes.append(out.vde_power)
                cohs.append(out.coherence)
                fms.append(out.fault_masks)

        X_on = np.stack(xs, axis=0)
        fm_on = np.stack(fms, axis=0)
        np.testing.assert_allclose(np.asarray(ts), res_b.times_grid, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(X_on, res_b.X, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(vdes, dtype=np.float32), res_b.vde_power, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(cohs, dtype=np.float32), res_b.coherence, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(fm_on, res_b.fault_masks)
        assert abs(ext.ip_init_A - res_b.ip_init_A) < 1e-6
        assert ext.ip_band == res_b.ip_band


def test_online_defensive_nan_inf_and_monotonic_time(jtext_scales: PhysicsSourceScales) -> None:
    """OnlinePhysicsExtractor handles raw NaN/Inf in xuv_ratio and rejects non-monotonic timestamps."""
    ext = OnlinePhysicsExtractor(source_scales=jtext_scales, stride=5, device="EAST")
    sig = _make_synthetic_shot(t_len=30, device="EAST")
    vals = sig.values.copy()
    vals[5, IDX_XUV_RATIO] = np.nan
    vals[10, IDX_XUV_RATIO] = np.inf
    vals[15, IDX_XUV_RATIO] = -np.inf
    for i in range(30):
        out = ext.push(float(sig.times[i]), vals[i], sig.available[i])
        if out is not None:
            assert np.isfinite(out.x).all()
            assert np.isfinite(out.vde_power)
            assert np.isfinite(out.coherence)

    with pytest.raises(ValueError, match="strictly increase"):
        ext.push(float(sig.times[-1]), vals[-1], sig.available[-1])


def test_source_scales_anti_leakage_serialization_and_disk_cache(
    tmp_path: Path,
    jtext_scales: PhysicsSourceScales,
) -> None:
    """fit_source_scales strictly refuses EAST shots; cache round-trips identically."""
    east_sig = read_signals("EAST", 53825)
    with pytest.raises(ValueError, match="non-J-TEXT"):
        fit_source_scales([east_sig])

    # Save / load round-trip
    sc_path = tmp_path / "scales.json"
    jtext_scales.save(sc_path)
    loaded = PhysicsSourceScales.load(sc_path)
    assert loaded.fingerprint() == jtext_scales.fingerprint()
    assert loaded.scales == jtext_scales.scales

    # Disk cache round-trip (cold write + hot reload + trim_start_sec)
    cache = PhysicsFeatureCache(cache_dir=tmp_path / "cache")
    d_cold = cache.extract("EAST", 54006, source_scales=jtext_scales)
    d_hot = cache.extract("EAST", 54006, source_scales=jtext_scales)
    np.testing.assert_array_equal(d_hot.times_grid, d_cold.times_grid)
    np.testing.assert_array_equal(d_hot.X, d_cold.X)
    np.testing.assert_array_equal(d_hot.vde_power, d_cold.vde_power)
    np.testing.assert_array_equal(d_hot.coherence, d_cold.coherence)
    np.testing.assert_array_equal(d_hot.fault_masks, d_cold.fault_masks)
    assert d_hot.ip_init_A == d_cold.ip_init_A
    assert d_hot.ip_band == d_cold.ip_band

    d_trim = cache.extract("EAST", 54006, source_scales=jtext_scales, trim_start_sec=3.0)
    assert len(d_trim.times_grid) > 20
    assert d_trim.times_grid[0] >= 3.0 - 1e-9
    assert np.isfinite(d_trim.X).all()


def test_online_extractor_latency_under_0_5ms_per_step(jtext_scales: PhysicsSourceScales) -> None:
    """Steady-state OnlinePhysicsExtractor.push() must run well under 0.5 ms/step."""
    sig = read_signals("EAST", 53825)
    n_bench = min(len(sig.times), 1500)
    vals = sig.values[:n_bench]
    avail = sig.available[:n_bench]
    times = sig.times[:n_bench]
    bt_m = sig.masks["bt_valid"][:n_bench]
    ciii_m = sig.masks["ciii_valid"][:n_bench]
    mir_m = sig.masks["mir_active"][:n_bench]

    # Warm up Numba JIT
    ext_warm = OnlinePhysicsExtractor(source_scales=jtext_scales, stride=STRIDE, device="EAST")
    for i in range(50):
        ext_warm.push(float(times[i]), vals[i], avail[i], (bool(bt_m[i]), bool(ciii_m[i]), bool(mir_m[i])))

    ext = OnlinePhysicsExtractor(source_scales=jtext_scales, stride=STRIDE, device="EAST")
    t0 = time.perf_counter()
    for i in range(n_bench):
        ext.push(float(times[i]), vals[i], avail[i], (bool(bt_m[i]), bool(ciii_m[i]), bool(mir_m[i])))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_step = elapsed_ms / n_bench
    assert ms_per_step < 0.5, f"Online push latency too slow: {ms_per_step:.4f} ms/step (>= 0.5 ms)"


def test_tokamak_spec_registry_and_relative_ip_bands() -> None:
    """Verify TokamakSpec presets and dimensionless relative-current regime classification."""
    for name in ("J-TEXT", "EAST", "HL-3", "DIII-D", "ITER"):
        spec = get_tokamak_spec(name)
        assert isinstance(spec, TokamakSpec)
        assert spec.name == name
        assert spec.minor_radius_m > 0.0 and spec.major_radius_m > spec.minor_radius_m
        assert spec.qa_geom > 0.0
        # Dimensionless relative-Ip thresholds (<0.85 low, [0.85, 1.12) mid, >=1.12 high)
        assert classify_ip_band(0.70 * spec.nominal_ip_A, spec) == "low"
        assert classify_ip_band(1.00 * spec.nominal_ip_A, spec) == "mid"
        assert classify_ip_band(1.25 * spec.nominal_ip_A, spec) == "high"
        assert classify_ip_band(float("nan"), spec) == "unknown"

    assert set(TOKAMAK_SPECS) >= {"J-TEXT", "EAST", "HL-3", "DIII-D", "ITER"}


def test_synthetic_third_tokamak_invariance(jtext_scales: PhysicsSourceScales) -> None:
    """Mandatory cross-tokamak generalization test on an unseen synthetic 3rd tokamak.

    Applies simultaneous geometry, gain, and offset transforms:
      a=1.2 m, R0=4.0 m, Ip * 3.5, Bt * 1.8, v_loop * 0.15, Mir_VV * 50, n1 * 50,
      sxr * 0.05, xuv_var * 0.05, xuv_kurt + 4.0, CIII * 0.05, ne_nG * 10,
      dy_a -> (a_new/a_old)*dy_a + 15 cm, dx_a -> (a_new/a_old)*dx_a + 10 cm,
    and asserts:
      1) ALL 40 features are finite with tight gain/offset invariance on every dimensionless feature
         (batch AND online parity on custom TokamakSpec!).
      2) Dropping Bt, CIII, and Mir diagnostics (100% faulted/missing) yields 100% finite features
         with zero leakage and clean fault masks.
    """
    east_spec = get_tokamak_spec("EAST")
    third_spec = TokamakSpec(
        name="TOKAMAK-3",
        minor_radius_m=1.20,
        major_radius_m=4.00,
        ip_unit_to_A=1.0,
        nominal_ip_A=east_spec.nominal_ip_A * 3.5,
        nominal_bt_T=east_spec.nominal_bt_T * 1.8,
        bt_fault_frac=0.20,
        bt_max_T=12.0,
        ciii_rail_v=-9.5,
        timely_deadline_ms=35.0,
        sample_rate_hz=1000.0,
    )

    # Build a rich non-trivial synthetic waveform with multi-pathway precursor activity
    t_len = 500
    sig_ref = _make_synthetic_shot(t_len=t_len, device="EAST", start_time=3.0)
    vals_ref = sig_ref.values.astype(np.float64).copy()
    t_arr = np.arange(t_len, dtype=np.float64)
    vals_ref[:, IDX_V_LOOP] = 0.40 + 0.05 * np.sin(t_arr / 9.0) + np.where(t_arr > 250, 0.8 * (t_arr - 250) / 250.0, 0.0)
    vals_ref[:, IDX_IP] = 400_000.0 - np.where(t_arr > 300, 35_000.0 * (t_arr - 300) / 200.0, 0.0)
    vals_ref[:, IDX_DY] = 3.0 + 0.2 * np.sin(t_arr / 7.0) + np.where(t_arr > 280, 6.0 * (t_arr - 280) / 220.0, 0.0)
    vals_ref[:, RAW23.index("dx_a")] = 12.0 + 0.3 * np.cos(t_arr / 11.0) - np.where(t_arr > 280, 4.0 * (t_arr - 280) / 220.0, 0.0)
    vals_ref[:, RAW23.index("Mir_VV")] = 0.015 + 0.005 * np.sin(t_arr / 3.0) * (1.0 + np.where(t_arr > 260, 4.0, 0.0))
    vals_ref[:, IDX_N1_AMP] = 600.0 + 20.0 * np.sin(t_arr / 15.0) + np.where(t_arr > 270, 500.0 * (t_arr - 270) / 230.0, 0.0)
    vals_ref[:, RAW23.index("sxr_mean")] = 0.25 + 0.01 * np.sin(t_arr / 5.0) - np.where(t_arr > 280, 0.12 * (t_arr - 280) / 220.0, 0.0)
    vals_ref[:, RAW23.index("sxr_var")] = 0.02 * np.exp(-np.where(t_arr > 280, 1.2 * (t_arr - 280) / 220.0, 0.0))
    vals_ref[:, RAW23.index("xuv_var")] = 0.03 * np.exp(np.where(t_arr > 280, 1.5 * (t_arr - 280) / 220.0, 0.0))
    vals_ref[:, RAW23.index("xuv_kurt")] = 1.0 + np.where(t_arr > 280, 1.2 * (t_arr - 280) / 220.0, 0.0)
    vals_ref[:, RAW23.index("xuv_skew")] = 0.4 + 0.2 * np.sin(t_arr / 6.0)
    vals_ref[:, IDX_XUV_RATIO] = 1.1 - np.where(t_arr > 280, 0.35 * (t_arr - 280) / 220.0, 0.0)
    vals_ref[:, IDX_CIII] = 0.08 + 0.005 * np.sin(t_arr / 5.0) + np.where(t_arr > 280, 0.09 * (t_arr - 280) / 220.0, 0.0)
    vals_ref[:, RAW23.index("ne_nG")] = 8.0 + 0.1 * np.sin(t_arr / 4.0) + np.where(t_arr > 260, 2.5 * (t_arr - 260) / 240.0, 0.0)
    vals_ref[:, IDX_MIR_AMP] = 0.0
    vals_ref[:, IDX_MIR_FRE] = 0.0
    v_ref, a_ref, m_ref = sanitize_raw23("EAST", vals_ref)
    sig_east = replace(sig_ref, values=v_ref, available=a_ref, masks=m_ref, ip_A=v_ref[:, IDX_IP].copy())

    # Construct exact transformed 3rd-tokamak shot
    vals_3 = vals_ref.copy()
    a_ratio = third_spec.minor_radius_m / east_spec.minor_radius_m
    vals_3[:, IDX_IP] *= 3.5
    vals_3[:, IDX_BT] *= 1.8
    vals_3[:, IDX_V_LOOP] *= 0.15
    vals_3[:, RAW23.index("Mir_VV")] *= 50.0
    vals_3[:, IDX_N1_AMP] *= 50.0
    vals_3[:, RAW23.index("sxr_mean")] *= 0.05
    vals_3[:, RAW23.index("sxr_var")] *= 0.05
    vals_3[:, RAW23.index("xuv_var")] *= 0.05
    vals_3[:, RAW23.index("xuv_kurt")] += 4.0  # detector array offset/swap
    vals_3[:, IDX_CIII] *= 0.05
    vals_3[:, RAW23.index("ne_nG")] *= 10.0
    vals_3[:, IDX_DY] = vals_3[:, IDX_DY] * a_ratio + 15.0
    vals_3[:, RAW23.index("dx_a")] = vals_3[:, RAW23.index("dx_a")] * a_ratio + 10.0

    # Sanitize with valid masks for TOKAMAK-3 (Bt = 2.4*1.8 = 4.32 T, valid under third_spec)
    sig_third = ShotSignals(
        device="TOKAMAK-3",
        shot=300001,
        times=sig_east.times.copy(),
        values=vals_3.astype(np.float32),
        available=np.ones_like(a_ref, dtype=bool),
        masks={
            "bt_valid": np.ones(t_len, dtype=bool),
            "ciii_valid": np.ones(t_len, dtype=bool),
            "mir_active": np.zeros(t_len, dtype=bool),
            "xuv_ratio_raw_valid": np.ones(t_len, dtype=bool),
        },
        ip_A=vals_3[:, IDX_IP].astype(np.float32),
        rate=1000.0,
        start_time=3.0,
        meta={},
    )

    res_e = batch_extract(sig_east, stride=STRIDE, source_scales=jtext_scales, device_spec=east_spec)
    res_3 = batch_extract(sig_third, stride=STRIDE, source_scales=jtext_scales, device_spec=third_spec)

    assert np.isfinite(res_3.X).all()
    assert res_3.ip_band == res_e.ip_band == "mid"  # dimensionless Ip band preserved under Ip * 3.5!
    # ALL 51 features must match tightly under simultaneous 3.5x..50x gains & +15cm/+4.0 offsets!
    assert res_3.X.shape[1] == 51
    max_diff = float(np.max(np.abs(res_3.X - res_e.X)))
    assert max_diff < 5e-3, f"3rd-tokamak invariance violated: max_diff={max_diff:.6f}"

    # Verify OnlinePhysicsExtractor parity on the unseen 3rd TokamakSpec
    ext_3 = OnlinePhysicsExtractor(source_scales=jtext_scales, stride=STRIDE, device_spec=third_spec)
    on_rows = []
    for i in range(t_len):
        out = ext_3.push(
            float(sig_third.times[i]),
            sig_third.values[i],
            sig_third.available[i],
            (True, True, False),
        )
        if out is not None:
            on_rows.append(out.x)
    np.testing.assert_allclose(np.stack(on_rows, axis=0), res_3.X, rtol=1e-6, atol=1e-6)
    assert ext_3.ip_band == "mid"

    # Stress-test stripped diagnostics (100% missing Bt, CIII, Mir on unseen 3rd tokamak)
    vals_drop = vals_3.copy()
    vals_drop[:, IDX_BT] = 0.01  # < bt_min_valid_T (0.20 * 4.32 = 0.864 T)
    vals_drop[:, IDX_CIII] = -10.0  # ADC rail
    vals_drop[:, IDX_MIR_AMP] = 0.0
    vals_drop[:, IDX_MIR_FRE] = 0.0
    sig_drop = replace(
        sig_third,
        values=vals_drop.astype(np.float32),
        masks={
            "bt_valid": np.zeros(t_len, dtype=bool),
            "ciii_valid": np.zeros(t_len, dtype=bool),
            "mir_active": np.zeros(t_len, dtype=bool),
            "xuv_ratio_raw_valid": np.ones(t_len, dtype=bool),
        },
    )
    res_drop = batch_extract(sig_drop, stride=STRIDE, source_scales=jtext_scales, device_spec=third_spec)
    assert np.isfinite(res_drop.X).all()
    assert np.all(res_drop.fault_masks == 0.0)
    assert np.all(res_drop.X[:, FEATURE_INDEX["mir_amp_log"]] == 0.0)
    assert np.all(res_drop.X[:, FEATURE_INDEX["ciii_impurity_jump"]] == 0.0)
    assert np.all(res_drop.X[:, FEATURE_INDEX["inv_qa_shift"]] == 0.0)
    assert np.all(res_drop.X[:, FEATURE_INDEX["qa_log_ratio"]] == 0.0)

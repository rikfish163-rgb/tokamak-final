"""Comprehensive unit, causality, invariance, parity, and performance tests for data_io, features, and protocol_eval."""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from adaptive_transfer.data_io import (
    IDX_BT,
    IDX_CIII,
    IDX_IP,
    IDX_QA_PROXY,
    IDX_XUV_RATIO,
    RAW23,
    build_east_audit_table,
    get_east_era,
    get_east_quarter,
    get_ip_band,
    load_east_splits,
    load_jtext_splits,
    read_outcome,
    read_signals,
    sanitize_raw23,
)
from adaptive_transfer.features import (
    HL3_CHANNELS,
    SEQ_WINDOW_STEPS,
    START_SAMPLES,
    STRIDE,
    FeatureCache,
    OnlineAligner,
    OnlineFeatureExtractor,
    batch_extract,
    build_causal_windows,
    compute_prefix_summary,
    get_feature_spec,
)
from adaptive_transfer.protocol_eval import (
    classify_alarm,
    compute_ranking_metrics,
    eligible_mask,
    evaluate_stream,
    is_timely,
    verify_sealed_ledger,
    write_sealed_ledger,
)


@pytest.fixture(scope="module")
def jtext_aligner() -> OnlineAligner:
    jt_splits = load_jtext_splits()
    # Fit source aligner on 40 representative J-TEXT train shots (fast & realistic)
    sample_ids = jt_splits["train"][::33][:40]
    prefs = [compute_prefix_summary(read_signals("J-TEXT", s)) for s in sample_ids]
    return OnlineAligner.fit_source(prefs, mode="hybrid")


def test_splits_exact_counts_and_disjointness() -> None:
    jt = load_jtext_splits()
    assert {k: len(v) for k, v in jt.items()} == {"train": 1353, "val": 160, "test": 220}
    assert not (set(jt["train"]) & set(jt["val"]))
    assert not (set(jt["train"]) & set(jt["test"]))
    assert not (set(jt["val"]) & set(jt["test"]))

    ea = load_east_splits()
    assert len(ea["dev421"]) == 421
    assert len(ea["balanced360"]) == 360
    assert len(ea["support110"]) == 110
    assert len(ea["S1_unseen2172"]) == 2172
    assert len(ea["S2_ext2593"]) == 2593
    assert len(ea["S3_all2953"]) == 2953
    assert len(ea["S4_test723_cold"]) == 723
    assert len(ea["unlisted547"]) == 547
    assert not (set(ea["dev421"]) & set(ea["S4_test723_cold"]))
    assert not (set(ea["dev421"]) & set(ea["balanced360"]))
    assert not (set(ea["dev421"]) & set(ea["S1_unseen2172"]))
    assert set(ea["balanced360"]) < set(ea["S4_test723_cold"])

    # Verify authoritative HDF5 labels on support110, balanced360, dev421
    audit = build_east_audit_table()
    assert len(audit) == 2953
    assert sum(audit[s]["is_disrupt"] for s in ea["support110"]) == 15
    assert sum(audit[s]["is_disrupt"] for s in ea["balanced360"]) == 180
    assert sum(audit[s]["is_disrupt"] for s in ea["dev421"]) == 115
    assert sum(audit[s]["is_disrupt"] for s in ea["S1_unseen2172"]) == 903
    assert sum(audit[s]["is_disrupt"] for s in ea["S2_ext2593"]) == 1018
    assert sum(audit[s]["is_disrupt"] for s in ea["S3_all2953"]) == 1198
    assert sum(audit[s]["is_disrupt"] for s in ea["S4_test723_cold"]) == 191
    assert sum(audit[s]["is_disrupt"] for s in ea["unlisted547"]) == 547


def test_time_axis_uses_attr_start_time_not_meta_and_trimming() -> None:
    # Shot 53825 has meta/StartTime=1.001 but attr StartTime=3.0, N=5997, DownTime=8.998
    sig = read_signals("EAST", 53825)
    assert abs(sig.times[0] - 3.0) < 1e-6
    assert abs(sig.times[-1] - 8.996) < 0.002
    assert sig.meta["era"] == "E1"
    assert sig.meta["quarter"] == "Q1"

    # Shot 54006 is unlisted547 with attr_StartTime < 3.0 and DownTime > 3.0
    sig_u = read_signals("EAST", 54006)
    assert sig_u.meta["is_unlisted547"] is True
    assert sig_u.times[0] < 3.0
    sig_u_trim = read_signals("EAST", 54006, trim_start_sec=3.0)
    assert len(sig_u_trim.times) > 100
    assert sig_u_trim.times[0] >= 3.0 - 1e-9

    # J-TEXT ip unit conversion kA -> A
    sig_jt = read_signals("J-TEXT", 1051500)
    assert abs(sig_jt.times[0] - 0.15) < 1e-9
    assert 50_000.0 < float(np.median(sig_jt.ip_A)) < 400_000.0


def test_xuv_ratio_nan_inf_and_fault_masks_on_real_corrupted_shots(jtext_aligner: OnlineAligner) -> None:
    spec = get_feature_spec()
    # 66723 & 82847 & 84370 have real NaN & Inf in xuv_ratio
    for sid in (66723, 82847, 84370):
        sig = read_signals("EAST", sid)
        assert not sig.masks["xuv_ratio_raw_valid"].all(), f"expected raw NaN/Inf on shot {sid}"
        assert np.isfinite(sig.values).all(), f"sanitized values had non-finite on shot {sid}"
        res = batch_extract(sig, jtext_aligner, return_seq=True)
        assert res.seq is not None and np.isfinite(res.seq).all()
        assert not np.isinf(res.X).any()

    # 71203 has BOTH Bt < 0.5 T (~0.026 T) AND CIII stuck at -9.9997 V ADC rail
    sig_bad = read_signals("EAST", 71203)
    assert not sig_bad.masks["bt_valid"].any()
    assert not sig_bad.masks["ciii_valid"].any()
    assert sig_bad.meta["bt_fault"] is True
    assert sig_bad.meta["ciii_fault"] is True
    res_bad = batch_extract(sig_bad, jtext_aligner, return_seq=True)
    # qa_log_ratio columns should be NaN (never 100x garbage), bt_valid & ciii_valid features == 0
    bt_col = spec.feature_names.index("bt_valid")
    ciii_col = spec.feature_names.index("ciii_valid")
    assert np.all(res_bad.X[:, bt_col] == 0.0)
    assert np.all(res_bad.X[:, ciii_col] == 0.0)
    qa_last_col = spec.feature_names.index("last:qa_log_ratio")
    assert np.all(np.isnan(res_bad.X[:, qa_last_col]))
    # Sequence tensor remains 100% finite
    assert res_bad.seq is not None and np.isfinite(res_bad.seq).all()
    # source_safe_idx never includes qa_log_ratio, raw ip levels, or target_gated cols
    src_names = {spec.feature_names[i] for i in spec.source_safe_idx}
    assert "last:ip" not in src_names
    assert "last:qa_log_ratio" not in src_names
    assert "ciii_valid" not in src_names
    assert "bt_valid" not in src_names


def test_qa_log_ratio_invariance_to_1_454x_and_100x_scaling(jtext_aligner: OnlineAligner) -> None:
    sig_orig = read_signals("EAST", 53825)
    assert sig_orig.masks["bt_valid"].all()
    res_orig = batch_extract(sig_orig, jtext_aligner, return_seq=True)

    for factor in (1.454007, 0.687754, 100.0):
        vals_scaled = sig_orig.values.copy()
        vals_scaled[:, IDX_QA_PROXY] = (vals_scaled[:, IDX_QA_PROXY].astype(np.float64) * factor).astype(np.float32)
        sig_scaled = replace(sig_orig, values=vals_scaled)
        res_scaled = batch_extract(sig_scaled, jtext_aligner, return_seq=True)

        assert np.array_equal(np.isnan(res_orig.X), np.isnan(res_scaled.X))
        fin = np.isfinite(res_orig.X)
        max_diff_x = float(np.max(np.abs(res_orig.X[fin] - res_scaled.X[fin])))
        max_diff_seq = float(np.max(np.abs(res_orig.seq - res_scaled.seq)))
        # float32 input quantization on qa_proxy introduces ~1e-7 log jitter * 1/change ~ 1e-4
        assert max_diff_x < 5e-4, f"factor {factor}: X max_diff={max_diff_x}"
        assert max_diff_seq < 1e-5, f"factor {factor}: seq max_diff={max_diff_seq}"


def test_batch_vs_online_exact_parity_across_real_and_long_shots(jtext_aligner: OnlineAligner) -> None:
    # Warm aligner on 5 real EAST shots spanning E1..E5 to exercise non-trivial alignment state
    ea_all = load_east_splits()["S3_all2953"]
    aligner = jtext_aligner.clone()
    for s in (53825, 61475, 71203, 82847, ea_all[-1]):
        aligner.update_after_shot(compute_prefix_summary(read_signals("EAST", s)))

    # Test across J-TEXT, clean EAST, faulted EAST (Bt+CIII), xuv_ratio NaN/Inf, unlisted547
    # Using shots > 600 samples so OnlineFeatureExtractor exercises ring-buffer wraparound past 512!
    test_cases = [
        ("J-TEXT", 1051500),
        ("EAST", 53825),  # 5,997 samples (wraps ring buffer > 11x)
        ("EAST", 71203),  # Bt + CIII faults
        ("EAST", 82847),  # xuv_ratio NaN/Inf
        ("EAST", 54006),  # unlisted547 early StartTime
    ]
    for dev, sid in test_cases:
        sig = read_signals(dev, sid)
        # Take up to 1,200 samples for fast full-ring-wraparound test
        n_test = min(len(sig.times), 1200)
        sig_sub = replace(
            sig,
            times=sig.times[:n_test],
            values=sig.values[:n_test],
            available=sig.available[:n_test],
            masks={k: v[:n_test] for k, v in sig.masks.items()},
            ip_A=sig.ip_A[:n_test],
        )
        res_batch = batch_extract(sig_sub, aligner, align=True, return_seq=True)

        ext = OnlineFeatureExtractor(aligner, align=True, return_seq=True)
        out_x = []
        out_seq = []
        for t_idx in range(n_test):
            mrow = {k: bool(v[t_idx]) for k, v in sig_sub.masks.items()}
            out = ext.push(float(sig_sub.times[t_idx]), sig_sub.values[t_idx], sig_sub.available[t_idx], mrow)
            if out is not None:
                out_x.append(out[0])
                out_seq.append(out[1])

        X_on = np.stack(out_x, axis=0)
        seq_on = np.stack(out_seq, axis=0)

        assert X_on.shape == res_batch.X.shape
        assert seq_on.shape == res_batch.seq.shape
        assert np.array_equal(np.isnan(X_on), np.isnan(res_batch.X)), f"NaN mask mismatch on {dev} {sid}"
        fin = np.isfinite(X_on)
        np.testing.assert_allclose(X_on[fin], res_batch.X[fin], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(seq_on, res_batch.seq, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(ext.prefix_summary, res_batch.prefix_summary, rtol=1e-6, atol=1e-6, equal_nan=True)


def test_strict_prefix_truncation_causality(jtext_aligner: OnlineAligner) -> None:
    """Mutating ANY sample strictly after index K must NEVER alter features or sequences at grid <= K."""
    aligner = jtext_aligner.clone()
    aligner.update_after_shot(compute_prefix_summary(read_signals("EAST", 53825)))

    sig = read_signals("EAST", 82847)
    # Build raw 23-ch array for mutation before sanitization AND after sanitization
    n_test = 600
    sig_base = replace(
        sig,
        times=sig.times[:n_test],
        values=sig.values[:n_test],
        available=sig.available[:n_test],
        masks={k: v[:n_test] for k, v in sig.masks.items()},
        ip_A=sig.ip_A[:n_test],
    )
    res_base = batch_extract(sig_base, aligner, align=True, return_seq=True)
    win_base = build_causal_windows(res_base.seq, window_steps=SEQ_WINDOW_STEPS)

    for cut in (20, 31, 32, 125, 300):
        raw_mut = sig_base.values.astype(np.float64).copy()
        # Inject extreme garbage, NaNs, -10V rail, and Inf strictly AFTER `cut`
        raw_mut[cut + 1 :, :] = 9.9e6
        raw_mut[cut + 1 :, IDX_CIII] = -10.0
        raw_mut[cut + 1 :, IDX_BT] = 0.01
        raw_mut[cut + 1 :, IDX_XUV_RATIO] = np.nan
        if cut + 2 < n_test:
            raw_mut[cut + 2 :, IDX_XUV_RATIO] = np.inf

        val_m, avail_m, masks_m = sanitize_raw23("EAST", raw_mut)
        sig_mut = replace(sig_base, values=val_m, available=avail_m, masks=masks_m, ip_A=val_m[:, IDX_IP])
        res_mut = batch_extract(sig_mut, aligner, align=True, return_seq=True)
        win_mut = build_causal_windows(res_mut.seq, window_steps=SEQ_WINDOW_STEPS)

        # Grid indices <= cut
        grid = np.arange(0, n_test, STRIDE)
        keep_g = grid <= cut
        assert np.array_equal(np.isnan(res_base.X[keep_g]), np.isnan(res_mut.X[keep_g]))
        fin = np.isfinite(res_base.X[keep_g])
        np.testing.assert_array_equal(res_base.X[keep_g][fin], res_mut.X[keep_g][fin])
        np.testing.assert_array_equal(res_base.seq[keep_g], res_mut.seq[keep_g])
        np.testing.assert_array_equal(win_base[keep_g], win_mut[keep_g])


def test_hl3_detrend_and_decaf_physics_semantics(jtext_aligner: OnlineAligner) -> None:
    spec = get_feature_spec()
    t_len = 300
    times = 3.0 + np.arange(t_len, dtype=np.float64) / 1000.0
    raw = np.zeros((t_len, len(RAW23)), dtype=np.float64)
    raw[:, IDX_IP] = 400_000.0
    raw[:, IDX_BT] = 2.5
    raw[:, IDX_QA_PROXY] = 4e-6
    raw[:, IDX_CIII] = 0.03 + 1e-4 * np.sin(np.arange(t_len))

    # Inject exact linear ramps on all 4 HL-3 channels: residual must be ~0!
    t_idx = np.arange(t_len, dtype=np.float64)
    for k, ch in enumerate(HL3_CHANNELS):
        from adaptive_transfer.data_io import RAW23_INDEX

        if ch == "ne_nG":
            raw[:, RAW23_INDEX[ch]] = 0.002 + 1e-5 * t_idx
        else:
            raw[:, RAW23_INDEX[ch]] = 10.0 + (0.05 + 0.02 * k) * t_idx

    vals, avail, masks = sanitize_raw23("EAST", raw)
    sig_lin = type(read_signals("EAST", 53825))(
        device="EAST",
        shot=999999,
        times=times,
        values=vals,
        available=avail,
        masks=masks,
        ip_A=vals[:, IDX_IP],
        rate=1000.0,
        start_time=3.0,
        meta={"ip_init_A": 400_000.0},
    )
    res_lin = batch_extract(sig_lin, jtext_aligner, align=False, return_seq=False)
    hl3_slice = spec.group_slices["hl3_detrend"]
    # For grid >= 120, linear ramp residual must vanish identically
    valid_rows = np.arange(0, t_len, STRIDE) >= 120
    assert float(np.max(np.abs(res_lin.X[valid_rows][:, hl3_slice]))) < 1e-4

    # Now add sudden quadratic VDE runaway on dy_a starting at t=200 -> HL-3 & DECAF power must jump positive!
    from adaptive_transfer.data_io import RAW23_INDEX

    raw_vde = raw.copy()
    raw_vde[200:, RAW23_INDEX["dy_a"]] += 0.01 * ((t_idx[200:] - 200.0) ** 2)
    vals_v, avail_v, masks_v = sanitize_raw23("EAST", raw_vde)
    sig_vde = replace(sig_lin, values=vals_v, available=avail_v, masks=masks_v)
    res_vde = batch_extract(sig_vde, jtext_aligner, align=False, return_seq=False)
    col_hl3_dy = spec.feature_names.index("hl3_resid:dy_a")
    col_decaf_dy = spec.feature_names.index("decaf_dy_power")
    assert float(res_vde.X[-1, col_hl3_dy]) > 10.0
    assert float(res_vde.X[-1, col_decaf_dy]) > 10.0


def test_online_aligner_no_ip_boot_clip_and_between_var(jtext_aligner: OnlineAligner) -> None:
    aligner = jtext_aligner.clone()
    # Feed 20 EAST shots (~400 kA): must converge to ~400 kA, NEVER clamp to 100 kA!
    east_ids = load_east_splits()["dev421"][:20]
    for s in east_ids:
        aligner.update_after_shot(compute_prefix_summary(read_signals("EAST", s)))
    before, _ = aligner.coords_for_shot(None, align=True)
    assert 250_000.0 < before[0, 0] < 600_000.0, f"Ip center corrupted: {before[0, 0]}"
    assert before[1, 0] > 1_000.0, f"Ip scale collapsed: {before[1, 0]}"
    # State dict round-trip exactness
    cloned = OnlineAligner(jtext_aligner.source_coords)
    cloned.load_state_dict(aligner.state_dict())
    b2, _ = cloned.coords_for_shot(None, align=True)
    np.testing.assert_allclose(before, b2, rtol=1e-12, atol=1e-12)


def test_online_aligner_bounded_hybrid_exclude_and_freeze(jtext_aligner: OnlineAligner) -> None:
    from adaptive_transfer.features import WORK21_INDEX, compute_window_coordinates

    sc = jtext_aligner.source_coords
    hy = OnlineAligner(sc, mode="hybrid")
    w128 = OnlineAligner(sc, mode="window128")
    frz = OnlineAligner(sc, mode="hybrid_freeze32")
    assert hy.clip_sigma == 3.0
    assert hy.hybrid_scale_cap == 1.5
    assert hy.exclude_channels == ("Mir_VV", "sxr_kurt")
    assert frz.freeze_after == 32

    # Inject 36 synthetic prefixes including heavy-tail spikes on xuv_var and n=1 amplitude
    rng = np.random.default_rng(7)
    base_pref = np.vstack([sc[0].copy(), sc[2].copy()])
    base_pref[0, WORK21_INDEX["Mir_VV"]] = 0.006
    base_pref[1, WORK21_INDEX["Mir_VV"]] = 0.007
    base_pref[0, WORK21_INDEX["sxr_kurt"]] = -0.9
    base_pref[1, WORK21_INDEX["sxr_kurt"]] = 0.8
    base_pref[0, WORK21_INDEX["ne_nG"]] = 8.0
    base_pref[1, WORK21_INDEX["ne_nG"]] = 1.5

    saved_at_32 = None
    for k in range(36):
        p = base_pref.copy()
        p[0] += rng.normal(0.0, 0.05 * np.maximum(np.abs(base_pref[0]), 1.0))
        if k in (10, 18, 25):
            # Heavy-tail burst on xuv_var and n=1 amplitude
            p[0, WORK21_INDEX["xuv_var"]] *= 25.0
            p[0, WORK21_INDEX["n=1 amplitude"]] *= 30.0
        hy.update_after_shot(p)
        w128.update_after_shot(p)
        frz.update_after_shot(p)
        if k == 31:
            saved_at_32, _ = frz.coords_for_shot(None, align=True)

    c_hy, _ = hy.coords_for_shot(None, align=True)
    c_w1, _ = w128.coords_for_shot(None, align=True)
    # 1. Excluded channels strictly pinned to source_coords
    for ch in ("Mir_VV", "sxr_kurt"):
        idx = WORK21_INDEX[ch]
        np.testing.assert_array_equal(c_hy[:, idx], sc[:, idx])
        np.testing.assert_array_equal(c_w1[:, idx], sc[:, idx])
    # 2. Non-excluded channels (e.g. ne_nG) still align cleanly
    assert c_hy[0, WORK21_INDEX["ne_nG"]] > 5.0
    # 3. Hybrid scale cap strictly bounds heavy-tail inflation <= 1.5x window128
    ratios = c_hy[1] / np.maximum(c_w1[1], 1e-12)
    assert float(np.max(ratios)) <= 1.5 + 1e-9, f"hybrid scale cap violated: {ratios}"
    # 4. Freeze-after-32 stays strictly stationary past shot 32 (both before & after)
    c_frz_before, c_frz_after = frz.coords_for_shot(base_pref * 5.0, align=True)
    np.testing.assert_array_equal(c_frz_before, saved_at_32)
    np.testing.assert_array_equal(c_frz_after, saved_at_32)
    # 5. State dict round-trip preserves new fields identically
    frz2 = OnlineAligner(sc)
    frz2.load_state_dict(frz.state_dict())
    assert frz2.freeze_after == 32 and frz2.exclude_channels == ("Mir_VV", "sxr_kurt")
    c_rt, _ = frz2.coords_for_shot(None, align=True)
    np.testing.assert_allclose(c_rt, c_frz_before, rtol=1e-12, atol=1e-12)


def test_protocol_eval_decimal_boundary_subgroups_and_ledger(tmp_path: Path) -> None:
    # Exact 30 ms boundary: down - alarm == 0.030 is NOT timely!
    assert is_timely(5.000, 5.030, deadline_ms=30.0) is False
    assert classify_alarm(5.000, 5.030, deadline_ms=30.0) == ("Late", 30.0)
    assert is_timely(4.9999, 5.030, deadline_ms=30.0) is True
    assert classify_alarm(4.9999, 5.030, deadline_ms=30.0)[0] == "Near"
    assert classify_alarm(1.999, 5.030, deadline_ms=30.0)[0] == "Early"
    assert classify_alarm(None, None) == ("TN", None)
    assert classify_alarm(4.0, None) == ("FP", None)
    assert classify_alarm(None, 5.030) == ("Miss", None)

    times = np.array([4.995, 5.000, 5.005], dtype=np.float64)
    np.testing.assert_array_equal(eligible_mask(times, 5.030, 30.0), np.array([True, False, False]))

    # End-to-end evaluate_stream + sealed ledger integrity check
    records = [
        {"shot": 53825, "is_disrupt": False, "down_time": None, "alarm_time": None, "timely_peak": -1.2, "threshold": 0.0},
        {"shot": 54003, "is_disrupt": False, "down_time": None, "alarm_time": 4.5, "timely_peak": 0.8, "threshold": 0.0},
        {"shot": 54006, "is_disrupt": True, "down_time": 5.0, "alarm_time": 4.8, "timely_peak": 2.5, "threshold": 0.0},
        {"shot": 54098, "is_disrupt": True, "down_time": 5.0, "alarm_time": 4.98, "timely_peak": -0.5, "threshold": 0.0},
    ]
    audit = build_east_audit_table()
    res = evaluate_stream(records, deadline_ms=30.0, audit_meta=audit)
    assert res["D"] == 2 and res["N"] == 2
    assert res["timely_tp"] == 1 and res["late"] == 1 and res["fp"] == 1 and res["tn"] == 1
    assert "by_era" in res["subgroups"] and "by_ip_band" in res["subgroups"]

    issued = [{"shot": r["shot"], "alarm_time": r["alarm_time"], "threshold": r["threshold"]} for r in records]
    scored = [{"shot": r["shot"], "is_disrupt": r["is_disrupt"], "timely_peak": r["timely_peak"]} for r in records]
    info = write_sealed_ledger(tmp_path / "test_stream", issued, scored)
    assert verify_sealed_ledger(Path(info["issued_path"]), Path(info["scored_path"])) is True


def test_feature_cache_and_latency_budget(tmp_path: Path, jtext_aligner: OnlineAligner) -> None:
    cache = FeatureCache(cache_dir=tmp_path / "cache", enabled=True)
    shots = load_east_splits()["dev421"][:15]
    # Cold pass (populates disk cache)
    r1 = [cache.extract("EAST", s, jtext_aligner, return_seq=True) for s in shots]
    # Warm pass (from cache)
    t0 = time.perf_counter()
    r2 = [cache.extract("EAST", s, jtext_aligner, return_seq=True) for s in shots]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(shots)
    for a, b in zip(r1, r2):
        np.testing.assert_array_equal(a.times_grid, b.times_grid)
        np.testing.assert_array_equal(a.X, b.X)
        np.testing.assert_array_equal(a.seq, b.seq)
    # Fast enough for 2,953-shot streaming ablations (< 40 ms/shot even under concurrent CPU load)
    assert elapsed_ms < 40.0, f"feature extraction too slow: {elapsed_ms:.2f} ms/shot"

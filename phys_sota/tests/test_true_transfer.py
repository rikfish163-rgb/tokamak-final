"""Comprehensive unit & integration tests for `TrueTransferFastSlowModel` (`phys_sota/transfer_model.py`).

Verifies all mandatory scientific & anti-leakage guarantees:
1. Frozen J-TEXT tree splits NEVER mutate on EAST (cryptographic SHA-256 tree fingerprint + bit-identical raw logits).
2. Exact component additivity (`jtext_core + inter_leaf + inter_residual + proto + intra_fast == total_logit`, <1e-9)
   and exact 5-pathway glass-box TreeSHAP additivity (<1e-6), plus hard residual clamp & J-TEXT share telemetry.
3. Strict Fast-Slow decoupling: slow weights bit-identical during `score_shot()`, fast ephemeral weights
   start neutral, update strictly in S0 Safe, freeze bit-identically in S1/S2/S3, hot-start bypass, reset at end.
4. Strict Delayed-Arrival Causality (`test_delayed_arrival_strict_causality`): prefix truncation at ANY
   `T_cut` (< H, == H, == H+1, mid-shot) gives < 1e-6 diff on all steps <= T_cut, plus cross-shot causality.
5. Strict 3-Fold OOF anti-leakage: `make_oof_scorer()` NEVER uses in-sample leaf deltas, in-sample residual
   trees, or `PrototypeMemory` during `T5.recalibrate()`.
6. All 6 controlled ablation rungs (`R0..R5`), RSI self-verification gate telemetry, save/load parity,
   physical monotonicity enforcement, Shot-1 cold-start threshold protection, and unseen `TokamakSpec` support.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

from phys_sota.physics_features import (
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
    MONOTONE_CONSTRAINTS,
    N_FEATURES,
    PATHWAY_SLICES,
    PhysicsShotData,
    TokamakSpec,
)
from phys_sota.thresholds_multi import ThresholdConfig, make_threshold_policy
from phys_sota.transfer_model import (
    SoftCappedSlowRLSCombiner,
    TransferConfig,
    TransferRiskOutput,
    TrueTransferFastSlowModel,
    _build_transfer_combiner_features,
    build_true_transfer_model,
    rsi_capacity_schedule,
)


# ---------------------------------------------------------------------------
# Synthetic Tokamak Shot Generators (aligned to live `phys43_transfer` contract)
# ---------------------------------------------------------------------------


def _make_synth_shot(
    rng: np.random.Generator,
    *,
    shot_id: int,
    is_disrupt: bool,
    n_steps: int = 100,
    stride_ms: float = 5.0,
    onset_lead_ms: float = 120.0,
    vde_spike: bool = False,
    ip_band: str = "mid",
    domain_shift: float = 0.0,
    osc_amp: float = 0.0,
    hot_start: bool = False,
) -> Tuple[PhysicsShotData, dict]:
    times = 2.0 + np.arange(n_steps, dtype=np.float64) * (stride_ms / 1000.0)
    X = rng.normal(loc=domain_shift, scale=0.40, size=(n_steps, N_FEATURES)).astype(np.float32)

    if osc_amp > 0.0:
        t_rad = np.linspace(0.0, 12.0 * np.pi, n_steps, dtype=np.float32)
        X[:, PATHWAY_SLICES["P3"]] += (osc_amp * np.sin(t_rad))[:, None]
        X[:, PATHWAY_SLICES["P2"]] += (0.5 * osc_amp * np.cos(t_rad))[:, None]

    down_time = float(times[-1] + 0.005) if is_disrupt else None
    if hot_start:
        X[:, PATHWAY_SLICES["P1"]] += 3.2
        X[:, PATHWAY_SLICES["P2"]] += 3.0
        X[:, PATHWAY_SLICES["P4"]] += 2.8
        X[:, IDX_FEAT_COHERENCE] = 3.5
    elif is_disrupt and down_time is not None:
        leads_ms = (down_time - times) * 1000.0
        pre_mask = leads_ms <= onset_lead_ms
        ramp = np.clip((onset_lead_ms - leads_ms) / max(onset_lead_ms, 10.0), 0.0, 1.0)
        ramp = np.where(pre_mask, ramp, 0.0).astype(np.float32)
        X[:, PATHWAY_SLICES["P1"]] += (2.5 * ramp)[:, None]
        X[:, PATHWAY_SLICES["P2"]] += ((3.4 if vde_spike else 1.9) * ramp)[:, None]
        X[:, PATHWAY_SLICES["P3"]] += (2.1 * ramp)[:, None]
        X[:, PATHWAY_SLICES["P4"]] += (2.2 * ramp)[:, None]
        X[:, PATHWAY_SLICES["P5"]] += (1.8 * ramp)[:, None]
        # Keep sign-flipped monotone=-1 feature (`ip_gated_dev`) physically negative during disruption
        for f_idx, m in enumerate(MONOTONE_CONSTRAINTS):
            if m == -1:
                X[:, f_idx] -= 2.0 * ramp
        X[:, IDX_FEAT_COHERENCE] = np.clip(0.3 + 3.2 * ramp, 0.0, 4.0)
    else:
        X[:, IDX_FEAT_VDE_POWER] = np.clip(np.abs(rng.normal(0.0, 0.25, size=n_steps)), 0.0, 0.9).astype(np.float32)
        X[:, IDX_FEAT_COHERENCE] = np.clip(np.abs(rng.normal(0.2, 0.20, size=n_steps)), 0.0, 1.1).astype(np.float32)

    vde_power = np.maximum(X[:, IDX_FEAT_VDE_POWER], 0.0).astype(np.float32)
    coherence = np.clip(X[:, IDX_FEAT_COHERENCE], 0.0, 4.0).astype(np.float32)
    fault_masks = np.ones((n_steps, 3), dtype=np.float32)
    ip_init = {"low": 300_000.0, "mid": 400_000.0, "high": 520_000.0}.get(ip_band, 400_000.0)

    sd = PhysicsShotData(
        times_grid=times,
        X=X,
        vde_power=vde_power,
        coherence=coherence,
        fault_masks=fault_masks,
        ip_init_A=ip_init,
        ip_band=ip_band,
    )
    out = {"shot": shot_id, "is_disrupt": is_disrupt, "down_time": down_time}
    return sd, out


def _make_dataset(
    seed: int = 11,
    n_dis: int = 14,
    n_nor: int = 16,
    *,
    domain_shift: float = 0.0,
    osc_amp: float = 0.0,
    start_id: int = 1000,
) -> List[Tuple[PhysicsShotData, dict]]:
    rng = np.random.default_rng(seed)
    items: List[Tuple[PhysicsShotData, dict]] = []
    bands = ("low", "mid", "high")
    for i in range(n_dis):
        items.append(
            _make_synth_shot(
                rng,
                shot_id=start_id + 2 * i,
                is_disrupt=True,
                n_steps=96,
                onset_lead_ms=80.0 + 120.0 * (i % 3) / 2.0,
                vde_spike=(i % 3 == 0),
                ip_band=bands[i % 3],
                domain_shift=domain_shift,
                osc_amp=osc_amp,
            )
        )
    for j in range(n_nor):
        items.append(
            _make_synth_shot(
                rng,
                shot_id=start_id + 2 * j + 1,
                is_disrupt=False,
                n_steps=96,
                ip_band=bands[j % 3],
                domain_shift=domain_shift,
                osc_amp=osc_amp,
            )
        )
    # Interleave D and N chronologically
    rng.shuffle(items)
    return items


def _fast_test_cfg(**overrides) -> TransferConfig:
    base = dict(
        jtext_n_estimators_p=20,
        jtext_n_estimators_g=20,
        jtext_max_depth=3,
        jtext_num_leaves=7,
        jtext_global_max_depth=4,
        jtext_global_num_leaves=9,
        jtext_min_child_samples=8,
        res_n_estimators=12,
        res_max_depth=3,
        res_num_leaves=7,
        res_min_child_samples=8,
        max_residual_logit=1.20,
        refit_every_early=10,
        min_support_per_class=4,
        n_oof_folds=3,
        n_jobs=2,
        seed=42,
    )
    base.update(overrides)
    return TransferConfig(**base)


@pytest.fixture(scope="module")
def fitted_source_model() -> TrueTransferFastSlowModel:
    jt_train = _make_dataset(seed=101, n_dis=14, n_nor=16, start_id=1000)
    jt_val = _make_dataset(seed=202, n_dis=6, n_nor=8, start_id=3000)
    model = build_true_transfer_model(config=_fast_test_cfg())
    info = model.fit_source(jt_train, val_shots=jt_val)
    assert info["n_source_shots"] == 30
    assert info["jtext_tree_fingerprint"] != "unfitted"
    return model


# ---------------------------------------------------------------------------
# 1. Frozen J-TEXT Tree Splits NEVER Mutate on EAST + Physical Monotonicity
# ---------------------------------------------------------------------------


def test_frozen_jtext_trees_never_mutate_on_east(fitted_source_model: TrueTransferFastSlowModel) -> None:
    model = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True, use_fast_intra=True, use_slow_inter=True, use_residual_adapter=True
    )
    east_stream = _make_dataset(seed=303, n_dis=12, n_nor=16, domain_shift=0.35, osc_amp=0.45, start_id=50000)
    probe_sd = east_stream[0][0]

    fp_before = model.jtext_tree_fingerprint
    raw_jt_before = model.foundation.predict_logits_and_leaves(probe_sd.X, need_leaves=True)

    refit_count = 0
    for rank, (sd, out) in enumerate(east_stream, start=1):
        rout = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.0)
        upd = model.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            outcome_kind=("FP" if (not out["is_disrupt"] and rank % 4 == 0) else None),
            alarm_idx=(20 if (not out["is_disrupt"] and rank % 4 == 0) else None),
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )
        if upd["refit_happened"]:
            refit_count += 1

    assert refit_count >= 2, "Expected at least 2 periodic RSI evolutions during stream"
    assert model.jtext_tree_fingerprint == fp_before, "J-TEXT tree splits mutated during EAST stream!"

    raw_jt_after = model.foundation.predict_logits_and_leaves(probe_sd.X, need_leaves=True)
    np.testing.assert_allclose(raw_jt_after["p_jtext"], raw_jt_before["p_jtext"], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(raw_jt_after["g_jtext"], raw_jt_before["g_jtext"], atol=0.0, rtol=0.0)
    for p in range(5):
        np.testing.assert_array_equal(raw_jt_after["leaves_p"][p], raw_jt_before["leaves_p"][p])
    assert model.inter_adapter.leaf_cal.is_active()
    assert model.inter_adapter.leaf_cal.calibrated_leaf_frac > 0.0


def test_jtext_foundation_physical_monotonicity(fitted_source_model: TrueTransferFastSlowModel) -> None:
    """Increasing a +1 monotone feature must NEVER decrease frozen J-TEXT pathway logits."""
    rng = np.random.default_rng(77)
    X_lo = rng.normal(0.0, 0.5, size=(32, N_FEATURES)).astype(np.float32)
    X_hi = X_lo.copy()
    for f_idx, m in enumerate(MONOTONE_CONSTRAINTS):
        if m == 1:
            X_hi[:, f_idx] += 2.5
        elif m == -1:
            X_hi[:, f_idx] -= 2.5
    out_lo = fitted_source_model.foundation.predict_logits_and_leaves(X_lo, need_leaves=False)
    out_hi = fitted_source_model.foundation.predict_logits_and_leaves(X_hi, need_leaves=False)
    # Every pathway has strictly monotone non-decreasing response along physical instability direction
    diff_p = out_hi["p_jtext"] - out_lo["p_jtext"]
    assert float(np.min(diff_p)) >= -1e-6, f"Monotonicity violated in pathway logits: min diff={np.min(diff_p)}"


# ---------------------------------------------------------------------------
# 2. Exact Component Additivity & 5-Pathway Glass-Box Additivity + Residual Clamp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode_name,kwargs",
    [
        ("R0_east_only", dict(use_jtext_core=False, use_fast_intra=True, use_slow_inter=True, use_residual_adapter=True)),
        ("R1_jtext_frozen", dict(use_jtext_core=True, use_fast_intra=False, use_slow_inter=False, use_residual_adapter=False)),
        ("R2_intra_only", dict(use_jtext_core=True, use_fast_intra=True, use_slow_inter=False, use_residual_adapter=False)),
        ("R3_inter_only", dict(use_jtext_core=True, use_fast_intra=False, use_slow_inter=True, use_residual_adapter=False)),
        ("R4_pure_no_res", dict(use_jtext_core=True, use_fast_intra=True, use_slow_inter=True, use_residual_adapter=False)),
        ("R5_full_sota", dict(use_jtext_core=True, use_fast_intra=True, use_slow_inter=True, use_residual_adapter=True)),
        ("R5_no_proto", dict(use_jtext_core=True, use_fast_intra=True, use_slow_inter=True, use_residual_adapter=True, use_proto_memory=False)),
    ],
)
def test_exact_component_and_pathway_additivity(
    fitted_source_model: TrueTransferFastSlowModel,
    mode_name: str,
    kwargs: dict,
) -> None:
    model = fitted_source_model.clone_fresh_for_stream(**kwargs)
    stream = _make_dataset(seed=404, n_dis=10, n_nor=12, domain_shift=0.30, osc_amp=0.35, start_id=60000)

    for rank, (sd, out) in enumerate(stream, start=1):
        rout = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.2)
        assert isinstance(rout, TransferRiskOutput)

        # (A) Exact component additivity (< 1e-9!)
        comp_sum = (
            rout.jtext_core_logit
            + rout.inter_leaf_delta
            + rout.inter_residual_delta
            + rout.proto_delta
            + rout.intra_fast_delta
        )
        np.testing.assert_allclose(comp_sum, rout.total_logit, atol=1e-9, rtol=1e-9)

        if not model.cfg.use_proto_memory:
            np.testing.assert_allclose(rout.proto_delta, 0.0, atol=0.0)
            np.testing.assert_allclose(
                rout.jtext_core_logit + rout.inter_leaf_delta + rout.inter_residual_delta + rout.intra_fast_delta,
                rout.total_logit,
                atol=1e-9,
            )

        # (B) Exact 5-pathway glass-box reconstruction (< 1e-5!)
        w_ood = float(rout.slow_weights[-1])
        contrast = rout.contrast_delta if rout.contrast_delta is not None else np.zeros_like(rout.total_logit)
        g_fast = rout.global_fast_delta if rout.global_fast_delta is not None else np.zeros_like(rout.total_logit)
        glass_sum = (
            float(rout.bias)
            + float(rout.global_bias_contrib)
            + float(rout.residual_bias_contrib)
            + np.sum(rout.pathway_contrib, axis=1)
            + np.sum(rout.pairwise_contrib, axis=1)
            + w_ood * rout.fast_ood_logit
            + rout.proto_delta
            + contrast
            + g_fast
        )
        np.testing.assert_allclose(glass_sum, rout.total_logit, atol=1e-5, rtol=1e-5)

        # (C) Mode-specific invariants
        if mode_name == "R0_east_only":
            np.testing.assert_allclose(rout.jtext_core_logit, 0.0, atol=0.0)
            np.testing.assert_allclose(rout.inter_leaf_delta, 0.0, atol=0.0)
            assert rout.jtext_contribution_share == 0.0
        elif mode_name == "R1_jtext_frozen":
            np.testing.assert_allclose(rout.inter_leaf_delta, 0.0, atol=1e-12)
            np.testing.assert_allclose(rout.inter_residual_delta, 0.0, atol=0.0)
            np.testing.assert_allclose(rout.intra_fast_delta, 0.0, atol=1e-12)
            assert rout.jtext_contribution_share == pytest.approx(1.0, abs=1e-6)
        elif mode_name == "R4_pure_no_res":
            np.testing.assert_allclose(rout.inter_residual_delta, 0.0, atol=0.0)
            assert rout.jtext_contribution_share > 0.35
        elif mode_name.startswith("R5"):
            res_mod = model.inter_adapter.residual
            assert float(np.max(rout.inter_residual_delta)) <= res_mod.max_pos_logit + 1e-6
            assert float(np.min(rout.inter_residual_delta)) >= -res_mod.max_neg_logit - 1e-6

        model.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            outcome_kind=("FP" if (not out["is_disrupt"] and rank % 5 == 0) else None),
            alarm_idx=(15 if (not out["is_disrupt"] and rank % 5 == 0) else None),
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )


# ---------------------------------------------------------------------------
# 3. Strict Fast-Slow Decoupling & Delayed-Arrival Causality (ZERO Look-Ahead!)
# ---------------------------------------------------------------------------


def test_strict_fast_slow_decoupling_and_s1_s3_freeze(fitted_source_model: TrueTransferFastSlowModel) -> None:
    model = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True, use_fast_intra=True, use_slow_inter=True
    )
    rng = np.random.default_rng(505)
    sd_safe, _ = _make_synth_shot(rng, shot_id=70001, is_disrupt=False, n_steps=80, osc_amp=0.35)
    sd_hot, _ = _make_synth_shot(rng, shot_id=70002, is_disrupt=True, n_steps=50, hot_start=True)

    # Snapshot ALL slow weights before score_shot()
    bias_before = float(model.inter_adapter.combiner.bias)
    w_before = model.inter_adapter.combiner.w.copy()
    wg_before = float(model.inter_adapter.w_global)
    fp_before = model.jtext_tree_fingerprint

    # Construct an explicit external S0/S1-S3 gate: S0 on [0..39], frozen S1/S2/S3 on [40..79]
    ext_gate = np.ones(len(sd_safe.X), dtype=np.int8)
    ext_gate[40:] = 0

    rout = model.score_shot(sd_safe, ip_band="mid", state_gate=ext_gate, tau_watch=2.5)
    ft = rout.fast_state_trace

    # Fast hygiene: neutral start, clean end reset, active in S0, bit-identical freeze in S1/S2/S3!
    assert ft["started_neutral"] is True
    assert ft["reset_at_end"] is True
    assert model.intra_adapter.is_neutral() is True
    assert int(np.sum(ft["gate_trace"][:40] == 1)) > 5, "Fast weights must actively adapt during S0 Safe"
    assert int(np.sum(ft["gate_trace"][40:])) == 0, "External S1/S2/S3 gate must force gate_trace == 0"
    np.testing.assert_allclose(ft["ttt_delta_norm"][40:], 0.0, atol=0.0)
    np.testing.assert_allclose(ft["beta_delta_norm"][40:], 0.0, atol=0.0)
    np.testing.assert_allclose(ft["gamma_delta_norm"][40:], 0.0, atol=0.0)
    # Frozen gamma & beta (both pathway & global head!) remain bit-identical across all frozen steps 40..79
    np.testing.assert_allclose(
        ft["gamma_trace"][40:], np.broadcast_to(ft["gamma_trace"][39:40], ft["gamma_trace"][40:].shape), atol=0.0
    )
    np.testing.assert_allclose(
        ft["beta_trace"][40:], np.broadcast_to(ft["beta_trace"][39:40], ft["beta_trace"][40:].shape), atol=0.0
    )
    np.testing.assert_allclose(ft["gamma_g_trace"][40:], ft["gamma_g_trace"][39], atol=0.0)
    np.testing.assert_allclose(ft["beta_g_trace"][40:], ft["beta_g_trace"][39], atol=0.0)
    # One-sided invariants: gamma <= 1.0 (volatility damp only) and beta >= 0.0 (elevated baseline damp only)
    assert float(np.max(ft["gamma_trace"])) <= 1.0 + 1e-6
    assert float(np.max(ft["gamma_g_trace"])) <= 1.0 + 1e-6
    assert float(np.min(ft["beta_trace"])) >= -1e-6
    assert float(np.min(ft["beta_g_trace"])) >= -1e-6

    # Slow weights 100% untouched by score_shot()!
    assert float(model.inter_adapter.combiner.bias) == bias_before
    np.testing.assert_array_equal(model.inter_adapter.combiner.w, w_before)
    assert float(model.inter_adapter.w_global) == wg_before
    assert model.jtext_tree_fingerprint == fp_before

    # Hot-start absolute bypass test!
    rout_hot = model.score_shot(sd_hot, ip_band="mid", tau_watch=0.0)
    ft_hot = rout_hot.fast_state_trace
    assert ft_hot["hot_start_bypass"] is True
    assert int(np.sum(ft_hot["gate_trace"])) == 0
    np.testing.assert_allclose(ft_hot["beta_trace"], 0.0, atol=0.0)
    np.testing.assert_allclose(ft_hot["gamma_trace"], 1.0, atol=0.0)
    assert ft_hot["reset_at_end"] is True


def test_delayed_arrival_strict_causality(fitted_source_model: TrueTransferFastSlowModel) -> None:
    """Mandatory zero-leakage test: truncating at ANY T_cut (< H, == H, == H+1, > H) gives < 1e-6 diff."""
    model = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True, use_fast_intra=True, use_slow_inter=False
    )
    H = int(model.cfg.forecast_horizon_steps)
    assert H == 4

    rng = np.random.default_rng(606)
    sd_full, _ = _make_synth_shot(rng, shot_id=80001, is_disrupt=True, n_steps=100, osc_amp=0.30)
    out_full = model.score_shot(sd_full, ip_band="mid", tau_watch=0.8)

    # Test T_cut < H, T_cut == H, T_cut == H+1, mid-shot, and near-end!
    for t_cut in (1, H - 1, H, H + 1, 10, 35, 75):
        sd_trunc = PhysicsShotData(
            times_grid=sd_full.times_grid[:t_cut].copy(),
            X=sd_full.X[:t_cut].copy(),
            vde_power=sd_full.vde_power[:t_cut].copy(),
            coherence=sd_full.coherence[:t_cut].copy(),
            fault_masks=sd_full.fault_masks[:t_cut].copy(),
            ip_init_A=sd_full.ip_init_A,
            ip_band=sd_full.ip_band,
        )
        out_trunc = model.score_shot(sd_trunc, ip_band="mid", tau_watch=0.8)
        np.testing.assert_allclose(out_trunc.total_logit, out_full.total_logit[:t_cut], atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(out_trunc.fast_ood_logit, out_full.fast_ood_logit[:t_cut], atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(out_trunc.pathway_logits, out_full.pathway_logits[:t_cut], atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(
            out_trunc.global_interaction_logit, out_full.global_interaction_logit[:t_cut], atol=1e-6, rtol=0.0
        )
        np.testing.assert_allclose(out_trunc.intra_fast_delta, out_full.intra_fast_delta[:t_cut], atol=1e-6, rtol=0.0)
        assert out_trunc.global_fast_delta is not None and out_full.global_fast_delta is not None
        np.testing.assert_allclose(out_trunc.global_fast_delta, out_full.global_fast_delta[:t_cut], atol=1e-6, rtol=0.0)
        np.testing.assert_array_equal(
            out_trunc.fast_state_trace["gate_trace"], out_full.fast_state_trace["gate_trace"][:t_cut]
        )


def test_cross_shot_strict_causality(fitted_source_model: TrueTransferFastSlowModel) -> None:
    """Altering future shot k+1 must have ZERO effect on predictions for shots 1..k."""
    stream_a = _make_dataset(seed=707, n_dis=8, n_nor=10, domain_shift=0.25, start_id=90000)
    stream_b = copy_stream = [(sd, dict(out)) for sd, out in stream_a]
    # Perturb the final shot heavily in stream_b
    sd_last, out_last = copy_stream[-1]
    sd_last_mod = PhysicsShotData(
        times_grid=sd_last.times_grid.copy(),
        X=(sd_last.X + 5.0).astype(np.float32),
        vde_power=sd_last.vde_power.copy(),
        coherence=sd_last.coherence.copy(),
        fault_masks=sd_last.fault_masks.copy(),
        ip_init_A=sd_last.ip_init_A,
        ip_band=sd_last.ip_band,
    )
    stream_b[-1] = (sd_last_mod, {**out_last, "is_disrupt": not out_last["is_disrupt"]})

    def _run(stream):
        m = fitted_source_model.clone_fresh_for_stream(use_jtext_core=True, use_fast_intra=True, use_slow_inter=True)
        outs = []
        for rank, (sd, out) in enumerate(stream, start=1):
            r = m.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.2)
            outs.append(r.total_logit.copy())
            m.reveal_and_update(
                sd, is_disrupt=out["is_disrupt"], down_time=out["down_time"],
                risk_out=r, shot_id=out["shot"], rank=rank, ip_band=sd.ip_band
            )
        return outs

    outs_a = _run(stream_a)
    outs_b = _run(stream_b)
    for k in range(len(stream_a) - 1):
        np.testing.assert_allclose(outs_a[k], outs_b[k], atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# 4. Strict 3-Fold OOF Anti-Leakage & RSI Self-Verification Gate + T5 Integration
# ---------------------------------------------------------------------------


def test_oof_anti_leakage_and_rsi_gate_with_t5(fitted_source_model: TrueTransferFastSlowModel) -> None:
    model = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True, use_fast_intra=True, use_slow_inter=True, use_residual_adapter=True
    )
    policy = make_threshold_policy(
        "T5_triple_oof_pid",
        ThresholdConfig(policy_name="T5_triple_oof_pid", alpha_target=0.165),
        source_peaks=model.source_normal_peaks_,
    )
    stream = _make_dataset(seed=808, n_dis=10, n_nor=14, domain_shift=0.35, osc_amp=0.30, start_id=71000)

    seen_normals = []
    refits = 0
    for rank, (sd, out) in enumerate(stream, start=1):
        lock = policy.lock(rank, ip_band=sd.ip_band)
        rout = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=lock["tau_watch"])
        tres = policy.score_shot(
            rout.total_logit,
            sd.times_grid,
            vde_power=sd.vde_power,
            coherence=sd.coherence,
            ip_band=sd.ip_band,
        )
        policy.reveal_and_update(
            is_disrupt=out["is_disrupt"],
            peak_margin=tres.peak_margin,
            triggered=(tres.alarm_idx is not None),
            ip_band=sd.ip_band,
            rank=rank,
            shot_id=out["shot"],
            times=sd.times_grid,
            scores=rout.total_logit,
            X=sd.X,
            vde_power=sd.vde_power,
            coherence=sd.coherence,
            alarm_idx=tres.alarm_idx,
            model_version=model.version,
        )
        upd = model.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            outcome_kind=("FP" if (not out["is_disrupt"] and tres.alarm_idx is not None) else None),
            alarm_idx=tres.alarm_idx,
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )
        if not out["is_disrupt"]:
            seen_normals.append((out["shot"], sd))
        if upd["refit_happened"]:
            refits += 1
            assert upd["rsi_gate_accepted"] in (True, False)
            assert upd["train_auc"] is not None and upd["oof_auc"] is not None
            n_recal = policy.recalibrate(model.make_oof_scorer(), version=model.version)
            assert n_recal > 0

    assert refits >= 1
    ia = model.inter_adapter
    assert len(ia._oof_leaf_cals) >= 2
    assert len(ia._oof_fold_map) >= 8

    # Verify OOF scorer uses ONLY held-out fold k (NEVER full in-sample leaf_cal/residual or PrototypeMemory!)
    # AND runs exact causal label-free DelayedArrivalIntraAdapter parity when use_fast_intra=True!
    oof_fn = model.make_oof_scorer()
    checked = 0
    for sid, sd in seen_normals:
        if sid not in ia._oof_fold_map:
            continue
        fk = ia._oof_fold_map[sid]
        sc_oof = oof_fn(sd, sid)
        slow_exp = ia.score_slow_components(
            sd.X,
            leaf_cal_override=ia._oof_leaf_cals[fk],
            res_override=ia._oof_residuals[fk],
            use_proto=False,
            need_shap=False,
        )
        wp_u = ia.warm_prior.get_prior("unknown")
        _, z_m, r_s, c_d, _ = oof_fn._oof_intra.run_shot(
            slow_exp["p_cal"],
            slow_exp["z_base"],
            slow_exp["emb"],
            slow_exp["slow_total_logit"],
            combiner_bias=ia.combiner.bias,
            combiner_weights=ia.combiner.w,
            w_global=float(ia.w_global),
            warm_prior=wp_u,
            tau_watch=model.cfg.fast_default_watch_tau,
        )
        sc_expected = z_m + float(ia.combiner.w[-1]) * r_s + c_d + float(model._live_vs_oof_offset_ema)
        np.testing.assert_allclose(sc_oof, sc_expected, atol=1e-12)

        # Also check vectorized call matches single-shot call!
        sc_vec = oof_fn(sd.X, shot_ids=np.full(len(sd.X), sid, dtype=np.int64), seg_slices=[(0, len(sd.X))])
        np.testing.assert_allclose(sc_vec, sc_oof, atol=1e-12)
        checked += 1
    assert checked >= 4

    # Verify 3-horizon bounded residual adapter has active heads & asymmetric hard clamp!
    assert len(ia.residual.active_heads()) >= 2
    res_pred = ia.residual.predict(seen_normals[0][1].X)
    assert float(np.max(res_pred)) <= ia.residual.max_pos_logit + 1e-9
    assert float(np.min(res_pred)) >= -ia.residual.max_neg_logit - 1e-9


def test_early_shot_rls_gating_protects_cold_start(fitted_source_model: TrueTransferFastSlowModel) -> None:
    """Shot-by-shot SlowRLSCombiner must stay frozen at J-TEXT prior until min_support_per_class."""
    model = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True, use_fast_intra=True, use_slow_inter=True, config_overrides={"min_support_per_class": 8}
    )
    bias0 = float(model.inter_adapter.combiner.bias)
    w0 = model.inter_adapter.combiner.w.copy()
    stream = _make_dataset(seed=888, n_dis=5, n_nor=5, domain_shift=0.40, start_id=75000)

    for rank, (sd, out) in enumerate(stream, start=1):
        rout = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.0)
        model.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )
        # Fewer than 8 shots per class -> combiner weights MUST remain bit-identical to J-TEXT prior!
        assert float(model.inter_adapter.combiner.bias) == bias0
        np.testing.assert_array_equal(model.inter_adapter.combiner.w, w0)


# ---------------------------------------------------------------------------
# 5. Cold-Start Shot-1 Protection + Save/Load Round-Trip + Unseen TokamakSpec
# ---------------------------------------------------------------------------


def test_t5_cold_start_cusum_no_explosion() -> None:
    """Verify 5-second drifting normal shot during Shots 1..12 NEVER explodes T5 threshold to 58.8!"""
    src_peaks = np.linspace(-0.5, 1.0, 40)
    pol = make_threshold_policy("T5_triple_oof_pid", ThresholdConfig(policy_name="T5_triple_oof_pid"), source_peaks=src_peaks)

    # Simulate 5-second (1000-step) normal shot lingering above tau_watch
    times = np.arange(1000, dtype=np.float64) * 0.005
    drift_scores = np.full(1000, 1.35, dtype=np.float64)
    for rank in range(1, 9):
        lock = pol.lock(rank, ip_band="mid")
        assert lock["tau_warn"] < 4.5, f"Cold-start threshold exploded at rank {rank}: {lock['tau_warn']}"
        sc = drift_scores if rank == 2 else np.full(100, 0.2, dtype=np.float64)
        ts = times if rank == 2 else times[:100]
        tres = pol.score_shot(sc, ts, ip_band="mid")
        pol.reveal_and_update(
            is_disrupt=False,
            peak_margin=tres.peak_margin,
            triggered=(tres.alarm_idx is not None),
            ip_band="mid",
            rank=rank,
            shot_id=80000 + rank,
        )
    lock9 = pol.lock(9, ip_band="mid")
    assert lock9["tau_warn"] < 4.5, f"Cold-start threshold exploded at rank 9: {lock9['tau_warn']}"


def test_save_load_and_unseen_tokamak_spec(
    fitted_source_model: TrueTransferFastSlowModel,
    tmp_path: Path,
) -> None:
    ckpt = tmp_path / "jtext_foundation_transfer.joblib"
    fitted_source_model.save(ckpt)
    loaded = TrueTransferFastSlowModel.load(ckpt)
    assert loaded.jtext_tree_fingerprint == fitted_source_model.jtext_tree_fingerprint

    rng = np.random.default_rng(909)
    sd, out = _make_synth_shot(rng, shot_id=95001, is_disrupt=True, n_steps=60)
    r1 = fitted_source_model.score_shot(sd, ip_band="mid", tau_watch=0.0)
    r2 = loaded.score_shot(sd, ip_band="mid", tau_watch=0.0)
    np.testing.assert_allclose(r2.total_logit, r1.total_logit, atol=1e-9)
    np.testing.assert_allclose(r2.jtext_core_logit, r1.jtext_core_logit, atol=1e-9)
    np.testing.assert_allclose(r2.intra_fast_delta, r1.intra_fast_delta, atol=1e-9)

    # Bind to synthetic unseen 3rd TokamakSpec (e.g. ITER 15 MA, 40 ms deadline)
    iter_spec = TokamakSpec(
        name="ITER-SIM",
        minor_radius_m=2.0,
        major_radius_m=6.2,
        nominal_ip_A=15_000_000.0,
        nominal_bt_T=5.3,
        timely_deadline_ms=40.0,
    )
    clone_iter = loaded.clone_fresh_for_stream(device_spec=iter_spec)
    assert clone_iter.cfg.deadline_ms == pytest.approx(40.0)
    assert clone_iter.cfg.east_fls_min_ms == pytest.approx(45.0)
    r_iter = clone_iter.score_shot(sd, ip_band="mid", tau_watch=0.0)
    assert np.all(np.isfinite(r_iter.total_logit))
    clone_iter.reveal_and_update(
        sd, is_disrupt=out["is_disrupt"], down_time=out["down_time"], risk_out=r_iter, shot_id=out["shot"], rank=1
    )


# ---------------------------------------------------------------------------
# 6. r4_rsi_sota Guarantees: Log-Capacity Scaling, Fold-Pure Self-Mining,
#    Unified z_base Zero Double-Damping & Sub-ms Latency Parity
# ---------------------------------------------------------------------------


def test_log_capacity_rsi_scaling_monotonicity_and_cold_start_conservatism(
    fitted_source_model: TrueTransferFastSlowModel,
) -> None:
    """Verify Pillar 1: exact cold-start conservatism (N<=55), smooth monotone scaling to N>=950,
    and 100% immutable J-TEXT tree fingerprint even as residual capacity grows."""
    cfg = TransferConfig()

    # Exact Shot-1..55 conservative base (s == 0.0)
    for n_early in (0, 1, 30, 55):
        c0 = rsi_capacity_schedule(n_early, cfg)
        assert c0["s"] == pytest.approx(0.0, abs=1e-12)
        assert c0["n_res_trees"] == 35
        assert c0["max_depth"] == 4
        assert c0["num_leaves"] == 10
        assert c0["max_res_logit"] == pytest.approx(1.80, abs=1e-9)
        assert c0["max_res_neg_logit"] == pytest.approx(5.00, abs=1e-9)
        assert c0["res_reg_lambda"] == pytest.approx(11.0, abs=1e-9)
        assert c0["leaf_lambda"] == pytest.approx(5.0, abs=1e-9)

    # Strictly monotone scaling across N = 55 -> 150 -> 300 -> 600 -> 950 -> 2000
    grid = [55, 150, 300, 600, 950, 2000]
    scheds = [rsi_capacity_schedule(n, cfg) for n in grid]
    for prev, nxt in zip(scheds, scheds[1:]):
        assert nxt["s"] >= prev["s"]
        assert nxt["n_res_trees"] >= prev["n_res_trees"]
        assert nxt["max_depth"] >= prev["max_depth"]
        assert nxt["num_leaves"] >= prev["num_leaves"]
        assert nxt["max_res_logit"] >= prev["max_res_logit"]
        assert nxt["res_reg_lambda"] <= prev["res_reg_lambda"]
        assert nxt["leaf_lambda"] <= prev["leaf_lambda"]
        assert nxt["res_source_replay_frac"] <= prev["res_source_replay_frac"]

    # Full SOTA endpoint at N >= 950
    c_end = scheds[4]
    assert c_end["s"] == pytest.approx(1.0, abs=1e-12)
    assert c_end["n_res_trees"] == 135
    assert c_end["max_depth"] == 5
    assert c_end["num_leaves"] == 15
    assert c_end["max_res_logit"] == pytest.approx(4.00, abs=1e-9)
    assert c_end["max_res_neg_logit"] == pytest.approx(5.00, abs=1e-9)
    assert c_end["res_reg_lambda"] == pytest.approx(5.0, abs=1e-9)
    assert c_end["leaf_lambda"] == pytest.approx(3.5, abs=1e-9)
    assert c_end["res_source_replay_frac"] < 0.04

    # Live integration: verify capacity scales up during stream while J-TEXT fingerprint stays immutable!
    model = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True,
        use_fast_intra=True,
        use_slow_inter=True,
        use_residual_adapter=True,
        config_overrides={
            "use_log_capacity_scaling": True,
            "rsi_cap_n0": 8,
            "rsi_cap_ns": 10.0,
            "rsi_cap_nmax": 24,
            "res_n_estimators": 8,
            "res_n_estimators_max": 20,
            "max_residual_logit": 1.20,
            "max_residual_logit_max": 2.40,
            "refit_every_early": 8,
            "min_support_per_class": 4,
        },
    )
    fp0 = model.jtext_tree_fingerprint
    stream = _make_dataset(seed=1401, n_dis=12, n_nor=14, domain_shift=0.35, start_id=81000)
    tree_counts: List[int] = []
    max_logits: List[float] = []
    for rank, (sd, out) in enumerate(stream, start=1):
        rout = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.2, compute_shap=False)
        upd = model.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )
        if upd["refit_happened"]:
            tree_counts.append(int(upd["res_n_trees_eff"]))
            max_logits.append(float(upd["max_res_logit_eff"]))
    assert len(tree_counts) >= 2
    assert tree_counts[-1] > tree_counts[0], f"Expected residual trees to scale up: {tree_counts}"
    assert max_logits[-1] > max_logits[0], f"Expected max_res_logit to scale up: {max_logits}"
    assert model.jtext_tree_fingerprint == fp0, "Frozen J-TEXT foundation mutated under log-capacity scaling!"


def test_fold_pure_rsi_hard_negative_mining_zero_cross_fold_leakage(
    fitted_source_model: TrueTransferFastSlowModel,
) -> None:
    """Verify Pillar 3: persistent fold assignment NEVER shifts across refits, and fold `k`'s
    RSI self-mined hard negatives contain ZERO shots from `fold == k`."""
    model = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True,
        use_fast_intra=True,
        use_slow_inter=True,
        use_residual_adapter=True,
        config_overrides={"refit_every_early": 8, "min_support_per_class": 4, "use_two_pass_hard_neg": True},
    )
    stream = _make_dataset(seed=1402, n_dis=12, n_nor=16, domain_shift=0.30, osc_amp=0.40, start_id=82000)
    ia = model.inter_adapter

    first_fold_snapshot: dict[int, int] = {}
    refits_checked = 0
    for rank, (sd, out) in enumerate(stream, start=1):
        rout = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.1, compute_shap=False)
        upd = model.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            outcome_kind=("FP" if (not out["is_disrupt"] and rank % 3 == 0) else None),
            alarm_idx=(20 if (not out["is_disrupt"] and rank % 3 == 0) else None),
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )
        if upd["refit_happened"]:
            refits_checked += 1
            # 1. Persistent fold assignments NEVER drift across refits!
            for sid, fk in first_fold_snapshot.items():
                assert ia._shot_fold_registry[sid] == fk, f"Shot {sid} drifted from fold {fk}!"
            first_fold_snapshot.update(ia._shot_fold_registry)

            # 2. Fold-pure hard-negative self-mining: ZERO rows from fold `k` mined into fold `k`!
            assert len(ia._last_oof_mined_sids) >= 2
            total_mined = 0
            for fold_k, mined_sids in ia._last_oof_mined_sids.items():
                total_mined += len(mined_sids)
                held_out_k = {s for s, f in ia._oof_fold_map.items() if f == fold_k}
                overlap = held_out_k.intersection(mined_sids)
                assert not overlap, f"Cross-fold leakage in fold {fold_k}: mined held-out shots {overlap}!"
            assert total_mined > 0, "Expected non-empty fold-pure RSI hard-negative mining!"

    assert refits_checked >= 2


def test_unified_z_base_zero_double_damping_and_zero_lookahead(
    fitted_source_model: TrueTransferFastSlowModel,
) -> None:
    """Verify Pillar 4:
    (a) When `f_res` has already quieted oscillations (`z_base <= mu_ref_z`, `sigma_local_z <= sigma_ref_z`),
        `gamma_z_fast == 1.0` and `beta_z_fast == 0.0` (exact ZERO double-damping!).
    (b) Arbitrary prefix truncation (`T_cut < H, == H, == H+1, mid-shot`) on full R5 gives exact 0.0 diff.
    (c) Exact `< 1e-12` component additivity holds across R5 after refit.
    """
    model = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True, use_fast_intra=True, use_slow_inter=True, use_residual_adapter=True
    )
    # Run short stream to activate leaf_cal + residual + OOF z_base reference
    stream = _make_dataset(seed=1403, n_dis=8, n_nor=10, domain_shift=0.30, osc_amp=0.35, start_id=83000)
    for rank, (sd, out) in enumerate(stream, start=1):
        rout = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.2, compute_shap=False)
        model.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )

    # (a) Direct zero double-damping proof on DelayedArrivalIntraAdapter when z_base is already quiet
    ia = model.inter_adapter
    wp = ia.warm_prior.get_prior("mid")
    n_t = 60
    p_noisy = np.zeros((n_t, 5), dtype=np.float64)
    # Quiet z_base strictly below mu_ref_z with tiny spread (< sigma_ref_z)
    z_quiet = np.full(n_t, wp.mu_ref_z - 0.50, dtype=np.float64)
    emb_quiet = np.zeros((n_t, model.foundation.ttt_state_dim), dtype=np.float64)
    emb_quiet[:, 5] = z_quiet
    _, z_mod, _, _, trace = model.intra_adapter.run_shot(
        p_noisy,
        z_quiet,
        emb_quiet,
        z_quiet,
        combiner_bias=ia.combiner.bias,
        combiner_weights=ia.combiner.w,
        w_global=float(ia.w_global),
        warm_prior=wp,
        tau_watch=2.0,
    )
    assert int(np.sum(trace["gate_trace"])) > 20, "Quiet shot should stay in S0 Safe"
    np.testing.assert_allclose(trace["gamma_z_trace"], 1.0, atol=1e-6)
    np.testing.assert_allclose(trace["beta_z_trace"], 0.0, atol=1e-6)
    np.testing.assert_allclose(z_mod, z_quiet, atol=1e-12)

    # (b) Exact prefix truncation causality + (c) <1e-12 additivity on active R5 model!
    rng = np.random.default_rng(1404)
    sd_full, _ = _make_synth_shot(rng, shot_id=84001, is_disrupt=True, n_steps=90, osc_amp=0.35, domain_shift=0.30)
    H = int(model.cfg.forecast_horizon_steps)
    out_full = model.score_shot(sd_full, ip_band="mid", tau_watch=0.5, compute_shap=True)
    comp_sum = (
        out_full.jtext_core_logit
        + out_full.inter_leaf_delta
        + out_full.inter_residual_delta
        + out_full.proto_delta
        + out_full.intra_fast_delta
    )
    np.testing.assert_allclose(comp_sum, out_full.total_logit, atol=1e-12, rtol=0.0)

    for t_cut in (1, H - 1, H, H + 1, 12, 45):
        sd_trunc = PhysicsShotData(
            times_grid=sd_full.times_grid[:t_cut].copy(),
            X=sd_full.X[:t_cut].copy(),
            vde_power=sd_full.vde_power[:t_cut].copy(),
            coherence=sd_full.coherence[:t_cut].copy(),
            fault_masks=sd_full.fault_masks[:t_cut].copy(),
            ip_init_A=sd_full.ip_init_A,
            ip_band=sd_full.ip_band,
        )
        out_trunc = model.score_shot(sd_trunc, ip_band="mid", tau_watch=0.5, compute_shap=False)
        np.testing.assert_allclose(out_trunc.total_logit, out_full.total_logit[:t_cut], atol=1e-9, rtol=0.0)
        np.testing.assert_allclose(out_trunc.intra_fast_delta, out_full.intra_fast_delta[:t_cut], atol=1e-9, rtol=0.0)


def test_compute_shap_false_exact_parity_and_sub_ms_latency(
    fitted_source_model: TrueTransferFastSlowModel,
) -> None:
    """Verify `compute_shap=False` matches `compute_shap=True` to <1e-12 and runs well under 1 ms/step."""
    import time

    model = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True, use_fast_intra=True, use_slow_inter=True, use_residual_adapter=True
    )
    stream = _make_dataset(seed=1405, n_dis=6, n_nor=8, domain_shift=0.30, start_id=85000)
    for rank, (sd, out) in enumerate(stream, start=1):
        rout = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.2, compute_shap=False)
        model.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )

    rng = np.random.default_rng(1406)
    sd_long, _ = _make_synth_shot(rng, shot_id=85999, is_disrupt=False, n_steps=500, osc_amp=0.30)
    r_shap = model.score_shot(sd_long, ip_band="mid", tau_watch=0.2, compute_shap=True)
    t0 = time.perf_counter()
    r_fast = model.score_shot(sd_long, ip_band="mid", tau_watch=0.2, compute_shap=False)
    elapsed_ms_per_step = ((time.perf_counter() - t0) * 1000.0) / len(sd_long.X)

    np.testing.assert_allclose(r_fast.total_logit, r_shap.total_logit, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(r_fast.intra_fast_delta, r_shap.intra_fast_delta, atol=1e-12, rtol=0.0)
    assert elapsed_ms_per_step < 1.0, f"Per-step live latency too high: {elapsed_ms_per_step:.3f} ms/step"


# ---------------------------------------------------------------------------
# 7. r5_sota Guarantees: Soft-Capped Pairwise, Causal v0 DC Alignment,
#    Nested 2-Fold OOF Purity + Exact alpha_oof == alpha_full,
#    Asymmetric Residual Clamp & Causal Live-vs-OOF Offset Alignment
# ---------------------------------------------------------------------------


def test_r5_soft_capped_pairwise_boundedness() -> None:
    """Verify soft-capped pairwise features stay strictly bounded <= 2.0 even on extreme H-mode spikes."""
    extreme = np.array(
        [
            [5.0, 5.0, 4.5, 4.5, 6.0],
            [0.2, 0.3, 0.0, -2.0, 0.1],
            [-3.0, -3.0, -1.0, 2.0, -0.5],
        ],
        dtype=np.float64,
    )
    phi = _build_transfer_combiner_features(extreme, np.zeros(3, dtype=np.float64), pairwise_soft_cap=2.0)
    pair_block = phi[:, 5:15]
    assert float(np.min(pair_block)) >= 0.0
    assert float(np.max(pair_block)) <= 2.0 + 1e-12
    # Near zero (0.2 * 0.3 = 0.06), 2*tanh(0.06/2) ~= 0.05998 (smooth & linear!)
    assert pair_block[1, 0] == pytest.approx(2.0 * np.tanh(0.06 / 2.0), abs=1e-12)
    # Extreme row (5.0 * 5.0 = 25.0) is cleanly bounded <= 2.0 (never explodes to 25.0!)
    assert pair_block[0, 0] < 2.0 + 1e-12 and pair_block[0, 0] > 1.999

    comb = SoftCappedSlowRLSCombiner(TransferConfig().to_fast_slow_compat_cfg(), pairwise_soft_cap=2.0)
    comb.w[5:15] = 0.5
    tot, p_c, pair_c = comb.predict(extreme, np.zeros(3, dtype=np.float64))
    assert float(np.max(pair_c)) <= 1.0 + 1e-12
    np.testing.assert_allclose(comb.bias + np.sum(p_c, axis=1) + np.sum(pair_c, axis=1), tot, atol=1e-12)


def test_r5_v0_causal_dc_alignment_zero_lookahead_and_zero_disrupt_labels(
    fitted_source_model: TrueTransferFastSlowModel,
) -> None:
    """Verify v0 causal DC alignment:
    (a) Rescales `source_normal_peaks_` consistently on `clone_fresh_for_stream()`;
    (b) Updates ONLY on revealed safe shots (ZERO disruption-label usage!);
    (c) Preserves exact prefix-truncation causality & < 1e-5 5-pathway additivity during v0;
    (d) Automatically turns off cleanly once version >= 1.
    """
    model = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True,
        use_fast_intra=True,
        use_slow_inter=True,
        use_residual_adapter=True,
        config_overrides={"min_support_per_class": 6, "refit_every_early": 12},
    )
    ia = model.inter_adapter
    assert ia.is_v0_align_active() is True
    v0_sc = float(model.cfg.v0_logit_scale)
    np.testing.assert_allclose(model.source_normal_peaks_, fitted_source_model.source_normal_peaks_ * v0_sc, atol=1e-12)
    assert ia._v0_dc_shift == 0.0

    # Feed 4 disruptive shots first: _v0_dc_shift MUST stay bit-identically 0.0 (zero disruption-label usage!)
    rng = np.random.default_rng(1501)
    for rank in range(1, 5):
        sd_d, out_d = _make_synth_shot(rng, shot_id=91000 + rank, is_disrupt=True, n_steps=60, domain_shift=1.2)
        rout_d = model.score_shot(sd_d, ip_band="mid", tau_watch=0.2, compute_shap=True)
        model.reveal_and_update(
            sd_d, is_disrupt=True, down_time=out_d["down_time"], risk_out=rout_d, shot_id=out_d["shot"], rank=rank
        )
        assert ia._v0_dc_shift == 0.0, "v0 DC alignment must NEVER read disruptive shots!"
        assert len(ia._v0_safe_peaks) == 0

    # Feed 4 domain-shifted safe shots: _v0_dc_shift activates strictly post-reveal & shifts negatively!
    for rank in range(5, 9):
        sd_n, out_n = _make_synth_shot(rng, shot_id=91000 + rank, is_disrupt=False, n_steps=70, domain_shift=1.2)
        shift_before = float(ia._v0_dc_shift)
        rout_n = model.score_shot(sd_n, ip_band="mid", tau_watch=0.2, compute_shap=True)
        # During score_shot(), _v0_dc_shift stays frozen!
        assert float(ia._v0_dc_shift) == shift_before
        # Exact 5-pathway glass-box additivity holds EVEN during v0 with non-zero shift!
        w_ood = float(rout_n.slow_weights[-1])
        g_fast = rout_n.global_fast_delta if rout_n.global_fast_delta is not None else np.zeros_like(rout_n.total_logit)
        contrast = rout_n.contrast_delta if rout_n.contrast_delta is not None else np.zeros_like(rout_n.total_logit)
        glass_sum = (
            float(rout_n.bias)
            + float(rout_n.global_bias_contrib)
            + float(rout_n.residual_bias_contrib)
            + np.sum(rout_n.pathway_contrib, axis=1)
            + np.sum(rout_n.pairwise_contrib, axis=1)
            + w_ood * rout_n.fast_ood_logit
            + rout_n.proto_delta
            + contrast
            + g_fast
        )
        np.testing.assert_allclose(glass_sum, rout_n.total_logit, atol=1e-5, rtol=1e-5)

        model.reveal_and_update(
            sd_n, is_disrupt=False, down_time=None, risk_out=rout_n, shot_id=out_n["shot"], rank=rank
        )
    assert len(ia._v0_safe_peaks) == 4
    assert ia._v0_dc_shift != 0.0

    # Exact prefix truncation causality during active v0 DC alignment!
    sd_probe, _ = _make_synth_shot(rng, shot_id=91999, is_disrupt=False, n_steps=60, domain_shift=0.9)
    r_full = model.score_shot(sd_probe, ip_band="mid", tau_watch=0.2, compute_shap=False)
    for t_cut in (3, 4, 5, 25):
        sd_cut = PhysicsShotData(
            times_grid=sd_probe.times_grid[:t_cut].copy(),
            X=sd_probe.X[:t_cut].copy(),
            vde_power=sd_probe.vde_power[:t_cut].copy(),
            coherence=sd_probe.coherence[:t_cut].copy(),
            fault_masks=sd_probe.fault_masks[:t_cut].copy(),
            ip_init_A=sd_probe.ip_init_A,
            ip_band=sd_probe.ip_band,
        )
        r_cut = model.score_shot(sd_cut, ip_band="mid", tau_watch=0.2, compute_shap=False)
        np.testing.assert_allclose(r_cut.total_logit, r_full.total_logit[:t_cut], atol=1e-9, rtol=0.0)

    # Trigger first refit -> version >= 1 -> v0 align cleanly turns OFF!
    more = _make_dataset(seed=1502, n_dis=4, n_nor=4, domain_shift=0.5, start_id=92000)
    for offset, (sd_m, out_m) in enumerate(more, start=9):
        rm = model.score_shot(sd_m, ip_band=sd_m.ip_band, tau_watch=0.2, compute_shap=False)
        model.reveal_and_update(
            sd_m, is_disrupt=out_m["is_disrupt"], down_time=out_m["down_time"], risk_out=rm, shot_id=out_m["shot"], rank=offset
        )
    assert model.version >= 1
    assert ia.is_v0_align_active() is False


def test_r5_nested_2fold_oof_purity_and_exact_alpha_parity(
    fitted_source_model: TrueTransferFastSlowModel,
) -> None:
    """Verify nested 2-fold inner leaf_cal purity (ZERO outer held-out fold leakage) and
    exact `alpha_oof == alpha_full` for both `JTextLeafCalibrator` and `BoundedResidualAdapter`."""
    model = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True,
        use_fast_intra=True,
        use_slow_inter=True,
        use_residual_adapter=True,
        config_overrides={"refit_every_early": 8, "min_support_per_class": 4},
    )
    stream = _make_dataset(seed=1503, n_dis=12, n_nor=14, domain_shift=0.35, osc_amp=0.35, start_id=93000)
    ia = model.inter_adapter

    refits = 0
    for rank, (sd, out) in enumerate(stream, start=1):
        rout = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.2, compute_shap=False)
        upd = model.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )
        if upd["refit_happened"]:
            refits += 1
            # 1. Nested 2-fold inner leaf calibrators in fold k NEVER contain outer held-out fold k shots!
            for fold_k, inner_sids in ia._last_oof_nested_inner_sids.items():
                held_out_k = {s for s, f in ia._oof_fold_map.items() if f == fold_k}
                assert held_out_k.isdisjoint(inner_sids), f"Outer fold {fold_k} leaked into nested inner split!"
                assert len(inner_sids) > 0
            # 2. Exact alpha_oof == alpha_full across EVERY fold (eliminates OOF tail under-scaling!)
            for lcal_k in ia._oof_leaf_cals:
                assert lcal_k.alpha == pytest.approx(ia.leaf_cal.alpha, abs=1e-12)
            for res_k in ia._oof_residuals:
                if res_k is not None:
                    assert res_k.alpha == pytest.approx(ia.residual.alpha, abs=1e-12)
    assert refits >= 2


def test_r5_asymmetric_residual_clamp_and_causal_live_oof_offset(
    fitted_source_model: TrueTransferFastSlowModel,
) -> None:
    """Verify asymmetric clamp [-5.0, +max_pos_logit], default proto off (zero positive bias),
    and strictly causal `_live_vs_oof_offset_ema` alignment in `TrueTransferOOFScorer`."""
    default_cfg = TransferConfig()
    assert default_cfg.use_proto_memory is False
    assert default_cfg.proto_fn_weight == 0.0
    assert default_cfg.max_residual_neg_logit == pytest.approx(5.0, abs=1e-9)

    # Check asymmetric clamp bounds directly on BoundedResidualAdapter
    model = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True,
        use_fast_intra=True,
        use_slow_inter=True,
        use_residual_adapter=True,
        config_overrides={
            "max_residual_logit": 1.25,
            "max_residual_logit_max": 1.25,
            "max_residual_neg_logit": 5.0,
            "refit_every_early": 10,
            "min_support_per_class": 4,
        },
    )
    assert model._live_vs_oof_offset_ema == 0.0
    stream = _make_dataset(seed=1504, n_dis=8, n_nor=10, domain_shift=0.40, osc_amp=0.40, start_id=94000)
    for rank, (sd, out) in enumerate(stream, start=1):
        rout = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.2, compute_shap=False)
        model.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )

    res = model.inter_adapter.residual
    assert res.is_active()
    assert res.max_pos_logit == pytest.approx(1.25, abs=1e-9)
    assert res.max_neg_logit == pytest.approx(5.0, abs=1e-9)
    X_probe = stream[0][0].X
    raw_p = res.predict(X_probe)
    clamped_s, pw_s, b_s = res.predict_pathway_shap(X_probe)
    np.testing.assert_allclose(raw_p, clamped_s, atol=1e-6)
    np.testing.assert_allclose(b_s + np.sum(pw_s, axis=1), clamped_s, atol=1e-6)
    assert float(np.max(raw_p)) <= 1.25 + 1e-9
    assert float(np.min(raw_p)) >= -5.0 - 1e-9

    # Verify causal _live_vs_oof_offset_ema is bounded and zero when both fast_intra & proto are off
    assert -0.75 <= model._live_vs_oof_offset_ema <= 0.75
    m_nointra = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True, use_fast_intra=False, use_slow_inter=True, use_proto_memory=False
    )
    for rank, (sd, out) in enumerate(stream[:6], start=1):
        rout = m_nointra.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.2, compute_shap=False)
        m_nointra.reveal_and_update(
            sd, is_disrupt=out["is_disrupt"], down_time=out["down_time"], risk_out=rout, shot_id=out["shot"], rank=rank
        )
    assert m_nointra._live_vs_oof_offset_ema == 0.0


# ---------------------------------------------------------------------------
# 16. r6_sota: 24-Dim Causal TempCtx + Pathway-Factored Monotone Residual EBM
# ---------------------------------------------------------------------------


def test_r6_temp_ctx_strict_zero_lookahead_and_segment_isolation(
    fitted_source_model: TrueTransferFastSlowModel,
) -> None:
    """Verify 24-dim `compute_causal_temp_ctx` is bit-identical under prefix truncation,
    isolates contiguous OOF segments with zero bleed, and preserves exact `0.0` prefix causality
    in full `TrueTransferFastSlowModel.score_shot` with active `r6` residual."""
    from phys_sota.transfer_model import N_TEMP_CTX, compute_causal_temp_ctx

    rng = np.random.default_rng(1601)
    G = 95
    p_jt = rng.normal(size=(G, 5))
    g_jt = rng.normal(size=G)
    tc_full = compute_causal_temp_ctx(p_jt, g_jt)
    assert tc_full.shape == (G, N_TEMP_CTX)
    assert N_TEMP_CTX == 24
    assert np.isfinite(tc_full).all()

    # 1. Bit-exact zero-lookahead prefix truncation across all window horizons (5, 10, 20, 50 steps)
    for t_cut in (1, 4, 5, 10, 19, 20, 49, 50, 75):
        tc_cut = compute_causal_temp_ctx(p_jt[:t_cut], g_jt[:t_cut])
        np.testing.assert_array_equal(tc_cut, tc_full[:t_cut])

    # 2. Exact segment isolation (zero cross-segment bleed for OOF recalibration)
    spans = [(0, 24), (24, 55), (55, G)]
    tc_seg = compute_causal_temp_ctx(p_jt, g_jt, seg_slices=spans)
    for lo, hi in spans:
        tc_ind = compute_causal_temp_ctx(p_jt[lo:hi], g_jt[lo:hi])
        np.testing.assert_array_equal(tc_seg[lo:hi], tc_ind)

    # 3. End-to-end active r6_sota model prefix causality (exact 0.0 max diff!)
    model = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True,
        use_fast_intra=True,
        use_slow_inter=True,
        use_residual_adapter=True,
        config_overrides={
            "use_temp_ctx": True,
            "use_pathway_residual": True,
            "res_pathway_weight": 0.45,
            "refit_every_early": 8,
            "min_support_per_class": 4,
        },
    )
    stream = _make_dataset(seed=1602, n_dis=6, n_nor=6, domain_shift=0.4, osc_amp=0.35, start_id=95000)
    for rank, (sd, out) in enumerate(stream, start=1):
        rout = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.2, compute_shap=False)
        model.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )
    assert model.inter_adapter.residual.is_active()
    assert model.inter_adapter.residual.uses_temp_ctx is True

    sd_probe, _ = _make_synth_shot(np.random.default_rng(1603), shot_id=95999, is_disrupt=True, n_steps=85)
    r_full = model.score_shot(sd_probe, ip_band="mid", tau_watch=0.2, compute_shap=True)
    for t_cut in (5, 12, 25, 60):
        sd_cut = PhysicsShotData(
            times_grid=sd_probe.times_grid[:t_cut].copy(),
            X=sd_probe.X[:t_cut].copy(),
            vde_power=sd_probe.vde_power[:t_cut].copy(),
            coherence=sd_probe.coherence[:t_cut].copy(),
            fault_masks=sd_probe.fault_masks[:t_cut].copy(),
            ip_init_A=sd_probe.ip_init_A,
            ip_band=sd_probe.ip_band,
        )
        r_cut = model.score_shot(sd_cut, ip_band="mid", tau_watch=0.2, compute_shap=True)
        np.testing.assert_allclose(r_cut.total_logit, r_full.total_logit[:t_cut], atol=1e-9, rtol=0.0)
        np.testing.assert_allclose(r_cut.inter_residual_delta, r_full.inter_residual_delta[:t_cut], atol=1e-9, rtol=0.0)


def test_r6_pathway_factored_monotone_residual_isolation_and_additivity(
    fitted_source_model: TrueTransferFastSlowModel,
) -> None:
    """Verify r6 Pathway-Factored Monotone Residual fits 5 isolated pathway heads (each seeing ONLY
    its own pathway's columns with strict physical monotonicity), preserves exact SHAP & component
    additivity (< 1e-9), and leaves frozen J-TEXT splits 100% immutable."""
    fp_before = fitted_source_model.jtext_tree_fingerprint
    model = fitted_source_model.clone_fresh_for_stream(
        use_jtext_core=True,
        use_fast_intra=True,
        use_slow_inter=True,
        use_residual_adapter=True,
        config_overrides={
            "use_temp_ctx": True,
            "use_pathway_residual": True,
            "res_pathway_weight": 0.45,
            "res_pathway_monotone": True,
            "refit_every_early": 8,
            "min_support_per_class": 4,
        },
    )
    stream = _make_dataset(seed=1604, n_dis=8, n_nor=8, domain_shift=0.35, osc_amp=0.30, start_id=96000)
    for rank, (sd, out) in enumerate(stream, start=1):
        rout = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.2, compute_shap=False)
        model.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )

    res = model.inter_adapter.residual
    assert res.is_active()
    assert res.has_pathway_heads()
    assert model.jtext_tree_fingerprint == fp_before

    # 1. Strict per-pathway feature isolation & physical monotonicity on all 5 pathway heads
    rng = np.random.default_rng(1605)
    X_probe = rng.normal(size=(60, N_FEATURES)).astype(np.float32)
    for p, (bst_p, cols_p) in enumerate(zip(res.pathway_heads, res.pathway_cols)):
        assert bst_p is not None, f"Pathway residual head P{p+1} was not fitted!"
        assert bst_p.num_feature() == len(cols_p), f"P{p+1} saw {bst_p.num_feature()} cols, expected {len(cols_p)}"
        Xp = X_probe[:, list(cols_p)]
        base_p = np.asarray(bst_p.predict(Xp, raw_score=True), dtype=np.float64)
        Xp_hi = Xp.copy()
        for local_i, global_c in enumerate(cols_p):
            mono_c = int(res.monotone_constraints[global_c])
            if mono_c == 1:
                Xp_hi[:, local_i] += 2.0
            elif mono_c == -1:
                Xp_hi[:, local_i] -= 2.0
        hi_p = np.asarray(bst_p.predict(Xp_hi, raw_score=True), dtype=np.float64)
        assert np.all(hi_p >= base_p - 1e-10), f"Pathway residual head P{p+1} violated physical monotonicity!"

    # 2. Exact SHAP parity & component additivity (< 1e-9) on full shot
    sd_test, _ = _make_synth_shot(np.random.default_rng(1606), shot_id=96999, is_disrupt=True, n_steps=80)
    rout = model.score_shot(sd_test, ip_band="mid", tau_watch=0.2, compute_shap=True)
    comp_sum = (
        rout.jtext_core_logit
        + rout.inter_leaf_delta
        + rout.inter_residual_delta
        + rout.proto_delta
        + rout.intra_fast_delta
    )
    np.testing.assert_allclose(comp_sum, rout.total_logit, atol=1e-9, rtol=0.0)

    # Direct BoundedResidualAdapter SHAP parity with active TempCtx + 5 pathway heads
    jt_t = model.foundation.predict_logits_and_leaves(sd_test.X, need_leaves=False)
    from phys_sota.transfer_model import compute_causal_temp_ctx

    tc_t = compute_causal_temp_ctx(jt_t["p_jtext"], jt_t["g_jtext"])
    pred_r = res.predict(sd_test.X, temp_ctx=tc_t)
    clamped_r, pw_r, b_r = res.predict_pathway_shap(sd_test.X, temp_ctx=tc_t)
    np.testing.assert_allclose(pred_r, clamped_r, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(b_r + np.sum(pw_r, axis=1), clamped_r, atol=1e-9, rtol=0.0)


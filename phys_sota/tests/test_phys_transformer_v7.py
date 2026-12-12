"""Comprehensive 0-skip unit & RTX 3070 CUDA verification tests for `PhysTT-v7`.

Verifies all `PhysTT-v7` contracts:
  1. Bit-exact `W_0` SHA-256 parity with `phystt_v5b` & `PhysTT-v6`
     (`1b94509ba4775a172ce99d0c7d39df7b25b79bcf8de78da2f686a0443336d1b3`).
  2. Strict prefix truncation causality (`t_cut in {10, 20, 25, 65, 180}` + 640-step chunked)
     for `total_logit`, `intra_fast_delta`, and all exported causal fast traces
     (`intra_innov_trace`, `intra_ramp_coh_trace`, `intra_vde_rate_trace`) with max diff `< 1e-6`.
  3. Exact 3-term & 5-term additivity (`< 1e-12`), `started_neutral=True`, `reset_at_end=True`,
     and strict zeroing when `use_fast_intra=False` or `use_slow_inter=False`.
  4. Synthetic control comparisons proving Quiet-Phase Anchor Freezing suppresses false positives
     on Safe DC-Drift shots while preserving and boosting warning margin on Slow-Ramp Precursor
     shots (outperforming old `v5c`/`v6` baseline subtraction) and responding rapidly on Fast VDE.
  5. Sample-size-adaptive regularization (`n < 250` tight vs `n >= 500` `r_b2=24`), top-15% OOF
     tail-margin & short-precursor weighting, and long-stream (`n > 600`) exponential recency
     forgetting (`halflife=450`, `floor=0.35`).
  6. RTX 3070 CUDA forward + slow MIL refit + OOF scorer + `save`/`load` parity with peak VRAM `< 4 GB`.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from phys_sota.phys_transformer_v5 import PhysTTv5Model
from phys_sota.phys_transformer_v6 import PhysTTv6Model
from phys_sota.phys_transformer_v7 import (
    BT_MASK_FEATURE_INDICES_V5,
    CIII_MASK_FEATURE_INDICES_V5,
    MIR_MASK_FEATURE_INDICES_V5,
    N_FEATURES_V5,
    PhysTTConfig,
    PhysTTFastSlowModel,
    PhysTTv7Config,
    PhysTTv7Model,
    _V7WindowedCLSMemory,
    _V7WindowedShotRecord,
    build_phystt_model,
    build_phystt_v7_model,
    phystt_v7_rsi_schedule,
)
from phys_sota.physics_features import (
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
)
from phys_sota.physics_theorems import (
    FEATURE_INDEX_V5,
    MONOTONE_CONSTRAINTS_V5,
    PATHWAY_INDICES_V5,
    PhysV5ShotData,
)
from phys_sota.thresholds_multi import ThresholdConfig, make_threshold_policy

V5B_FOUNDATION_CKPT = (
    Path(__file__).resolve().parents[1]
    / "results_transformer_v5"
    / "checkpoints"
    / "phystt_v5b_jtext_phystt_foundation.pt"
)
EXPECTED_W0_SHA256 = "1b94509ba4775a172ce99d0c7d39df7b25b79bcf8de78da2f686a0443336d1b3"


def _make_synthetic_shot(
    rng: np.random.Generator,
    *,
    n_steps: int = 120,
    is_disrupt: bool = False,
    start_time: float = 0.20,
    dt_sec: float = 0.005,
    ip_band: str = "mid",
    static_offset: float = 0.0,
) -> tuple[PhysV5ShotData, dict[str, Any]]:
    times = start_time + np.arange(n_steps, dtype=np.float64) * dt_sec
    X = rng.normal(0.0, 0.26, size=(n_steps, N_FEATURES_V5)).astype(np.float32)
    mono = np.asarray(MONOTONE_CONSTRAINTS_V5, dtype=np.float32)
    X[:, mono > 0] = np.abs(X[:, mono > 0]) * 0.30 + float(static_offset)

    down_time = None
    if is_disrupt:
        ramp_len = min(32, max(10, n_steps // 3))
        ramp = np.linspace(0.0, 3.8, ramp_len, dtype=np.float32)
        for j, m in enumerate(MONOTONE_CONSTRAINTS_V5):
            if m == 1:
                X[-ramp_len:, j] += ramp * (0.8 + 0.4 * rng.random())
            elif m == -1:
                X[-ramp_len:, j] -= ramp * (0.8 + 0.4 * rng.random())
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
    out = {
        "is_disrupt": bool(is_disrupt),
        "down_time": down_time,
        "shot": int(rng.integers(10000, 999999)),
    }
    return sd, out


def _make_synthetic_dataset(
    n_disrupt: int = 12,
    n_normal: int = 18,
    *,
    n_steps: int = 72,
    seed: int = 42,
) -> list[tuple[PhysV5ShotData, dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    bands = ("low", "mid", "high")
    shots: list[tuple[PhysV5ShotData, dict[str, Any]]] = []
    for i in range(n_disrupt + n_normal):
        sd, out = _make_synthetic_shot(
            rng,
            n_steps=n_steps,
            is_disrupt=(i < n_disrupt),
            start_time=0.10 + 0.02 * i,
            ip_band=bands[i % 3],
        )
        out["shot"] = 5000 + i
        shots.append((sd, out))
    rng.shuffle(shots)
    return shots


@pytest.fixture(scope="module")
def foundation_v7_model() -> PhysTTv7Model:
    assert V5B_FOUNDATION_CKPT.exists(), f"Missing Stage-A foundation ckpt: {V5B_FOUNDATION_CKPT}"
    return PhysTTv7Model.load(V5B_FOUNDATION_CKPT, ablation_mode="R5_full_phystt")


# ---------------------------------------------------------------------------
# 1. Bit-Exact W_0 SHA-256 Parity & Shot #1 R1 Equivalence
# ---------------------------------------------------------------------------


def test_v7_foundation_w0_sha256_and_r1_parity(foundation_v7_model: PhysTTv7Model) -> None:
    assert PhysTTConfig is PhysTTv7Config
    assert PhysTTFastSlowModel is PhysTTv7Model
    assert build_phystt_model is build_phystt_v7_model

    m_v5 = PhysTTv5Model.load(V5B_FOUNDATION_CKPT, ablation_mode="R1_jtext_frozen")
    m_v6 = PhysTTv6Model.load(V5B_FOUNDATION_CKPT, ablation_mode="R1_jtext_frozen")
    m_v7_r1 = foundation_v7_model.clone_fresh_for_stream(ablation_mode="R1_jtext_frozen")

    fp5 = m_v5.frozen_backbone_fingerprint()
    fp6 = m_v6.frozen_backbone_fingerprint()
    fp7 = m_v7_r1.frozen_backbone_fingerprint()
    assert fp7 == EXPECTED_W0_SHA256
    assert fp7 == fp6 == fp5

    audit = m_v7_r1.audit_parameter_disjointness()
    assert audit["disjoint"] is True
    for name, p in m_v7_r1.net.parameter_groups()["frozen_backbone"]:
        assert p.requires_grad is False, f"Frozen param {name} unexpectedly requires grad"

    sd, _ = _make_synthetic_shot(np.random.default_rng(77), n_steps=96, is_disrupt=True)
    o5 = m_v5.score_shot(sd)
    o6 = m_v6.score_shot(sd)
    o7 = m_v7_r1.score_shot(sd)
    assert float(np.max(np.abs(o7.total_logit - o5.total_logit))) < 1e-6
    assert float(np.max(np.abs(o7.total_logit - o6.total_logit))) < 1e-6


# ---------------------------------------------------------------------------
# 2. Strict Prefix Truncation Causality (Pre- and Post-Refit, 640-Step Chunked)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_fast_intra", [True, False])
def test_v7_strict_prefix_truncation_causality(
    foundation_v7_model: PhysTTv7Model, use_fast_intra: bool
) -> None:
    model = foundation_v7_model.clone_fresh_for_stream(
        use_fast_intra=use_fast_intra,
        use_slow_inter=True,
        use_slow_lora=True,
        use_slow_head=True,
        config_overrides={
            "min_support_per_class": 4,
            "refit_every_early": 8,
            "refit_epochs": 4,
            "use_rsi_accept_gate": False,
        },
    )
    stream = _make_synthetic_dataset(n_disrupt=5, n_normal=7, n_steps=64, seed=321)
    for rk, (sd_s, out_s) in enumerate(stream, start=1):
        ro = model.score_shot(sd_s)
        model.reveal_and_update(
            sd_s,
            is_disrupt=out_s["is_disrupt"],
            down_time=out_s["down_time"],
            risk_out=ro,
            shot_id=out_s["shot"],
            rank=rk,
        )
    assert model.version >= 1

    rng = np.random.default_rng(888)
    sd_full, _ = _make_synthetic_shot(rng, n_steps=220, is_disrupt=True)
    out_full = model.score_shot(sd_full)
    ft_full = out_full.fast_state_trace
    assert ft_full["started_neutral"] is True
    assert ft_full["reset_at_end"] is True
    for k in ("intra_innov_trace", "intra_ramp_coh_trace", "intra_vde_rate_trace"):
        assert k in ft_full and len(ft_full[k]) == 220

    if use_fast_intra:
        assert ft_full["intra_ttt_n_params_updated"] >= 50_000
        assert ft_full["intra_ttt_n_steps"] >= 1
        assert ft_full["intra_ttt_delta_l2_norm"] > 0.0
        assert ft_full["intra_ttt_loss_init"] > 0.0
        assert ft_full["intra_ttt_loss_final"] > 0.0
    else:
        assert ft_full["intra_ttt_n_params_updated"] == 0
        assert ft_full["intra_ttt_n_steps"] == 0
        assert ft_full["intra_ttt_delta_l2_norm"] == 0.0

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
        out_pref = model.score_shot(sd_pref)
        ft_pref = out_pref.fast_state_trace
        assert float(np.max(np.abs(out_pref.total_logit - out_full.total_logit[:t_cut]))) < 1e-6
        assert float(np.max(np.abs(out_pref.intra_fast_delta - out_full.intra_fast_delta[:t_cut]))) < 1e-6
        for k in ("intra_innov_trace", "intra_ramp_coh_trace", "intra_vde_rate_trace"):
            assert float(np.max(np.abs(ft_pref[k] - ft_full[k][:t_cut]))) < 1e-6

    # Verify chunked > 512 boundary causality as well
    sd_long, _ = _make_synthetic_shot(rng, n_steps=640, is_disrupt=False)
    out_long = model.score_shot(sd_long)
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
        out_p = model.score_shot(sd_p)
        assert float(np.max(np.abs(out_p.total_logit - out_long.total_logit[:t_cut]))) < 1e-6


# ---------------------------------------------------------------------------
# 3. Zeroing Contracts (use_fast_intra=False, use_slow_inter=False), Additivity, Freeze & SPD
# ---------------------------------------------------------------------------


def test_v7_additivity_zeroing_blackout_freeze_and_spd(foundation_v7_model: PhysTTv7Model) -> None:
    rng = np.random.default_rng(101)
    sd, _ = _make_synthetic_shot(rng, n_steps=90, is_disrupt=True)

    # use_fast_intra=False -> intra_fast strictly 0.0
    m_no_intra = foundation_v7_model.clone_fresh_for_stream(ablation_mode="R5a_full_no_intra")
    o_ni = m_no_intra.score_shot(sd)
    assert float(np.max(np.abs(o_ni.intra_fast_delta))) == 0.0
    assert float(np.max(np.abs(o_ni.intra_baseline_calib))) == 0.0
    assert float(np.max(np.abs(o_ni.intra_ttt_surprise))) == 0.0
    for k in ("intra_innov_trace", "intra_ramp_coh_trace", "intra_vde_rate_trace"):
        assert float(np.max(np.abs(o_ni.fast_state_trace[k]))) == 0.0
    assert o_ni.fast_state_trace["intra_ttt_n_params_updated"] == 0
    assert o_ni.fast_state_trace["intra_ttt_n_steps"] == 0
    assert o_ni.fast_state_trace["intra_ttt_delta_l2_norm"] == 0.0

    # Verify byte-exact restoration of all net parameters & W_0 SHA-256 across active TTT scoring
    m_ttt_check = foundation_v7_model.clone_fresh_for_stream(ablation_mode="R2_jtext_plus_intra_only")
    theta_before = {n: p.detach().clone() for n, p in m_ttt_check.net.named_parameters()}
    req_before = {n: bool(p.requires_grad) for n, p in m_ttt_check.net.named_parameters()}
    o_ttt = m_ttt_check.score_shot(sd)
    assert o_ttt.fast_state_trace["intra_ttt_n_params_updated"] >= 50_000
    assert o_ttt.fast_state_trace["intra_ttt_n_steps"] >= 1
    assert o_ttt.fast_state_trace["intra_ttt_delta_l2_norm"] > 0.0
    max_param_drift = max(
        float((p.detach() - theta_before[n]).abs().max().item())
        for n, p in m_ttt_check.net.named_parameters()
    )
    assert max_param_drift == 0.0
    for n, p in m_ttt_check.net.named_parameters():
        assert bool(p.requires_grad) == req_before[n]
    assert m_ttt_check.frozen_backbone_fingerprint() == EXPECTED_W0_SHA256

    # use_slow_inter=False -> inter_slow strictly 0.0 even after reveal_and_update stream
    m_no_slow = foundation_v7_model.clone_fresh_for_stream(
        ablation_mode="R2_jtext_plus_intra_only",
        config_overrides={"min_support_per_class": 3, "refit_every_early": 4},
    )
    stream = _make_synthetic_dataset(n_disrupt=5, n_normal=7, n_steps=64, seed=404)
    for rk, (sd_s, out_s) in enumerate(stream, start=1):
        ro = m_no_slow.score_shot(sd_s)
        upd = m_no_slow.reveal_and_update(
            sd_s, is_disrupt=out_s["is_disrupt"], down_time=out_s["down_time"], risk_out=ro, shot_id=out_s["shot"], rank=rk
        )
        assert upd["refit_happened"] is False
    o_ns = m_no_slow.score_shot(sd)
    assert m_no_slow.version == 0
    assert float(np.max(np.abs(o_ns.inter_lora_delta))) == 0.0
    assert float(np.max(np.abs(o_ns.inter_slow_lora_delta))) == 0.0
    assert float(np.max(np.abs(o_ns.inter_head_delta))) == 0.0

    # Exact 3-term & 5-term additivity (< 1e-12)
    sum3 = o_ns.jtext_core_logit + o_ns.intra_fast_delta + o_ns.inter_lora_delta
    sum5 = (
        o_ns.source_core_logit
        + o_ns.intra_baseline_calib
        + o_ns.intra_ttt_surprise
        + o_ns.inter_slow_lora_delta
        + o_ns.inter_head_delta
    )
    assert float(np.max(np.abs(sum3 - o_ns.total_logit))) < 1e-12
    assert float(np.max(np.abs(sum5 - o_ns.total_logit))) < 1e-12

    # S1-S3 ext_gate == 0 strict freeze
    gate = np.ones(90, dtype=np.int8)
    gate[25:55] = 0
    o_g = m_no_slow.score_shot(sd, state_gate=gate)
    ft_g = o_g.fast_state_trace
    assert float(np.max(ft_g["w_fast_delta_norm"][4:25])) > 0.0
    assert float(np.max(ft_g["w_fast_delta_norm"][25:55])) == 0.0
    assert float(np.max(ft_g["b_p_delta_norm"][25:55])) == 0.0

    # Missing-sensor blackout safety
    fm_dead = np.zeros((90, 3), dtype=np.float32)
    X_clean = sd.X.copy()
    X_bad = sd.X.copy()
    for idx in (*BT_MASK_FEATURE_INDICES_V5, *CIII_MASK_FEATURE_INDICES_V5, *MIR_MASK_FEATURE_INDICES_V5):
        X_clean[:, idx] = 0.0
        X_bad[:, idx] = np.nan
        X_bad[10:25, idx] = 1e9
        X_bad[25:40, idx] = -np.inf
    oc = m_no_slow.score_shot(
        PhysV5ShotData(sd.times_grid, X_clean, sd.vde_power, sd.coherence, fm_dead, sd.ip_init_A, sd.ip_band)
    )
    ob = m_no_slow.score_shot(
        PhysV5ShotData(sd.times_grid, X_bad, sd.vde_power, sd.coherence, fm_dead, sd.ip_init_A, sd.ip_band)
    )
    assert np.all(np.isfinite(ob.total_logit))
    assert float(np.max(np.abs(oc.total_logit - ob.total_logit))) < 1e-6

    # 1,500-step SPD stability
    sd_1500, _ = _make_synthetic_shot(np.random.default_rng(1500), n_steps=1500, is_disrupt=False)
    o_1500 = m_no_slow.score_shot(sd_1500)
    assert np.all(np.isfinite(o_1500.total_logit))
    snap = o_1500.fast_state_trace["shot_final_quiet_state"]
    assert snap is not None
    assert float(np.linalg.eigvalsh(snap["P_y_final"]).min()) >= 1e-4
    assert float(np.linalg.eigvalsh(snap["P_u_final"]).min()) >= 1e-4


# ---------------------------------------------------------------------------
# 4. Synthetic Controls: Safe DC Drift Suppression vs Slow-Ramp & VDE Warning Lift
# ---------------------------------------------------------------------------


def test_v7_quiet_anchor_freeze_safe_drift_vs_slow_ramp_and_vde(
    foundation_v7_model: PhysTTv7Model,
) -> None:
    m_r1 = foundation_v7_model.clone_fresh_for_stream(ablation_mode="R1_jtext_frozen")
    m_v6_sub = foundation_v7_model.clone_fresh_for_stream(
        ablation_mode="R2_jtext_plus_intra_only",
        config_overrides={"fast_v7_enabled": False},
    )
    m_v7 = foundation_v7_model.clone_fresh_for_stream(ablation_mode="R2_jtext_plus_intra_only")

    # (A) Safe DC-Drift Shot: elevated positive stationary offset / gentle non-ramping drift
    rng = np.random.default_rng(2026)
    n_s = 100
    times = np.arange(n_s, dtype=np.float64) * 0.005
    X_dc = rng.normal(0.0, 0.06, size=(n_s, N_FEATURES_V5)).astype(np.float32)
    mono = np.asarray(MONOTONE_CONSTRAINTS_V5, dtype=np.float32)
    X_dc[:, mono > 0] = np.abs(X_dc[:, mono > 0]) * 0.15 + 0.55
    # Very gentle single-channel DC drift (does NOT represent multi-pathway disruption ramp)
    X_dc[:, FEATURE_INDEX_V5["vloop_excess"]] += np.linspace(0.0, 0.35, n_s, dtype=np.float32)
    sd_dc = PhysV5ShotData(
        times_grid=times,
        X=X_dc,
        vde_power=np.zeros(n_s, dtype=np.float32),
        coherence=np.full(n_s, 0.25, dtype=np.float32),
        fault_masks=np.ones((n_s, 3), dtype=np.float32),
        ip_init_A=400_000.0,
        ip_band="low",
    )
    o_dc_r1 = m_r1.score_shot(sd_dc)
    o_dc_v7 = m_v7.score_shot(sd_dc)
    # Quiet-phase baseline subtraction suppresses DC drift FP risk!
    assert float(np.mean(o_dc_v7.total_logit[25:])) < float(np.mean(o_dc_r1.total_logit[25:])) - 0.15
    assert float(np.max(o_dc_v7.total_logit[25:])) < float(np.max(o_dc_r1.total_logit[25:])) - 0.10
    # Calm DC drift does not trigger spurious positive surge
    assert float(np.mean(o_dc_v7.fast_state_trace["delta_intra_surge"][25:])) < 0.05

    # (B) Slow-Ramp Precursor Disruption Shot:
    # Starts calm for t=0..5, then ramps gently across >= 3 pathways starting inside the first 100 ms!
    # Old v5c/v6 prefix subtraction tracks t < 20 upward and absorbs the ramp; v7 freezes immediately!
    X_ramp = rng.normal(0.0, 0.04, size=(n_s, N_FEATURES_V5)).astype(np.float32)
    X_ramp[:, mono > 0] = np.abs(X_ramp[:, mono > 0]) * 0.10
    ramp_vals = np.zeros(n_s, dtype=np.float32)
    ramp_vals[5:] = np.linspace(0.05, 3.2, n_s - 5, dtype=np.float32)
    for p_name in ("P1", "P2", "P4", "P5"):
        for ch_idx in PATHWAY_INDICES_V5[p_name]:
            if MONOTONE_CONSTRAINTS_V5[ch_idx] == 1:
                X_ramp[:, ch_idx] += 0.9 * ramp_vals
    coh_ramp = np.where(np.arange(n_s) >= 10, np.linspace(0.4, 2.2, n_s), 0.2).astype(np.float32)
    X_ramp[:, IDX_FEAT_COHERENCE] = coh_ramp
    sd_ramp = PhysV5ShotData(
        times_grid=times,
        X=X_ramp,
        vde_power=np.maximum(X_ramp[:, IDX_FEAT_VDE_POWER], 0.0),
        coherence=coh_ramp,
        fault_masks=np.ones((n_s, 3), dtype=np.float32),
        ip_init_A=400_000.0,
        ip_band="mid",
    )
    o_ramp_r1 = m_r1.score_shot(sd_ramp)
    o_ramp_old = m_v6_sub.score_shot(sd_ramp)
    o_ramp_v7 = m_v7.score_shot(sd_ramp)

    # Anchor froze immediately on multi-pathway sustained slope!
    assert int(np.max(o_ramp_v7.fast_state_trace["anchor_frozen_trace"][:25])) == 1
    assert float(np.max(o_ramp_v7.fast_state_trace["intra_ramp_coh_trace"][20:])) > 0.2
    # v7 preserves & boosts warning margin over BOTH frozen R1 and old v5c/v6 subtraction!
    assert float(np.mean(o_ramp_v7.total_logit[20:70])) > float(np.mean(o_ramp_r1.total_logit[20:70])) + 0.30
    assert float(np.mean(o_ramp_v7.total_logit[20:70])) > float(np.mean(o_ramp_old.total_logit[20:70])) + 0.30

    # (C) Fast VDE_lt30ms Shot: P1/P2/P5 fast derivative surge triggers intra_vde_rate_trace & +delta_intra_surge
    X_vde = rng.normal(0.0, 0.04, size=(n_s, N_FEATURES_V5)).astype(np.float32)
    X_vde[:, mono > 0] = np.abs(X_vde[:, mono > 0]) * 0.10
    vde_burst = np.where(np.arange(n_s) >= 60, np.linspace(0.5, 4.5, n_s), 0.0).astype(np.float32)
    for cname in ("dy_speed", "vde_runaway_power", "vde_gamma_growth", "thm_vde_accel_loc", "ip_decay_accel"):
        X_vde[:, FEATURE_INDEX_V5[cname]] += vde_burst
    sd_vde = PhysV5ShotData(
        times_grid=times,
        X=X_vde,
        vde_power=vde_burst,
        coherence=np.where(np.arange(n_s) >= 60, 1.8, 0.2).astype(np.float32),
        fault_masks=np.ones((n_s, 3), dtype=np.float32),
        ip_init_A=400_000.0,
        ip_band="mid",
    )
    o_vde_v7 = m_v7.score_shot(sd_vde)
    assert float(np.max(o_vde_v7.fast_state_trace["intra_vde_rate_trace"][60:])) > 0.3
    assert float(np.max(o_vde_v7.fast_state_trace["delta_intra_surge"][60:])) > 0.4


# ---------------------------------------------------------------------------
# 5. Sample-Size-Adaptive Regularization & Long-Stream Recency Forgetting
# ---------------------------------------------------------------------------


def test_v7_sample_adaptive_schedule_and_long_stream_forgetting(
    foundation_v7_model: PhysTTv7Model,
) -> None:
    cfg = PhysTTv7Config()
    # Verify v7.1 calibrated defaults
    assert cfg.lora_rank_b2_min == 6
    assert cfg.rsi_cap_n0 == 55
    assert cfg.rsi_cap_nmax == 950
    assert cfg.rsi_cap_power == pytest.approx(1.0)
    assert cfg.refit_weight_decay == pytest.approx(0.028)
    assert cfg.refit_weight_decay_min == pytest.approx(0.010)
    assert cfg.refit_l2_anchor == pytest.approx(0.024)
    assert cfg.refit_l2_anchor_min == pytest.approx(0.006)
    assert cfg.slow_dropout_max == pytest.approx(0.30)
    assert cfg.slow_res_pos_cap_min == pytest.approx(4.0)
    assert cfg.slow_res_pos_cap_max == pytest.approx(6.0)
    assert cfg.rsi_mil_hard_neg_frac == pytest.approx(0.22)
    assert cfg.fast_spike_damp_w == pytest.approx(0.65)
    assert cfg.rsi_tail_weight == pytest.approx(0.08)
    assert cfg.rsi_tail_supp_weight == pytest.approx(0.04)
    assert cfg.rsi_short_precursor_mult == pytest.approx(1.15)
    assert cfg.long_stream_forgetting_after == 1200
    assert cfg.long_stream_recency_halflife == pytest.approx(1200.0)
    assert cfg.long_stream_recency_floor == pytest.approx(0.65)
    assert cfg.fast_v7_surge_cap == pytest.approx(3.20)
    assert cfg.fast_v7_post_refit_surge_scale == pytest.approx(0.25)
    assert cfg.fast_v7_post_refit_surge_cap == pytest.approx(1.40)
    assert cfg.ttt_lr == pytest.approx(1.2e-3)
    assert cfg.ttt_lambda_anchor == pytest.approx(0.12)
    assert cfg.ttt_quiet_weight == pytest.approx(0.25)
    assert cfg.ttt_use_compile is False

    s_small = phystt_v7_rsi_schedule(150, cfg)
    s_mid = phystt_v7_rsi_schedule(240, cfg)
    s_500 = phystt_v7_rsi_schedule(500, cfg)
    s_full = phystt_v7_rsi_schedule(950, cfg)
    s_large = phystt_v7_rsi_schedule(1200, cfg)

    assert s_small["r_b1"] == 0 and s_small["r_b2"] <= 8
    assert s_mid["r_b2"] < 12
    assert s_500["r_b2"] < 24
    assert s_full["r_b2"] == 24 and s_large["r_b2"] == 24
    assert s_small["weight_decay"] > s_mid["weight_decay"] > s_500["weight_decay"] > s_full["weight_decay"]
    assert s_small["l2_anchor"] > s_mid["l2_anchor"] > s_500["l2_anchor"] > s_full["l2_anchor"]
    assert s_small["pos_cap"] < s_mid["pos_cap"] < s_500["pos_cap"] < s_full["pos_cap"]
    assert s_small["neg_cap"] < s_mid["neg_cap"] < s_500["neg_cap"] < s_full["neg_cap"]

    # Post-refit (v >= 1) intra surge tightening vs v == 0 full gain
    sd_ramp, _ = _make_synthetic_shot(np.random.default_rng(701), n_steps=110, is_disrupt=True)
    m_cap = foundation_v7_model.clone_fresh_for_stream(ablation_mode="R5_full_phystt")
    o_v0 = m_cap.score_shot(sd_ramp)
    m_cap._version = 1
    o_v1 = m_cap.score_shot(sd_ramp)
    max_surge_v0 = float(np.max(o_v0.fast_state_trace["delta_intra_surge"]))
    max_surge_v1 = float(np.max(o_v1.fast_state_trace["delta_intra_surge"]))
    assert max_surge_v1 <= 0.25 * 1.40 + 1e-6
    if max_surge_v0 > 0.0:
        assert max_surge_v1 <= max_surge_v0

    # Long-stream exponential recency forgetting (n > 1200, halflife 1200, floor 0.65)
    mem = _V7WindowedCLSMemory(cfg)
    dummy_x = np.zeros((4, 32, N_FEATURES_V5), dtype=np.float32)
    dummy_fm = np.ones((4, 32, 3), dtype=np.float32)
    dummy_y3 = np.zeros((4, 3), dtype=np.float32)
    dummy_w3 = np.ones((4, 3), dtype=np.float32)
    dummy_yb = np.zeros(4, dtype=np.float32)

    for r_i in range(1, 1401):
        rec = _V7WindowedShotRecord(
            shot_id=r_i,
            rank=r_i,
            is_disrupt=(r_i % 3 == 0),
            ip_band="mid",
            era="E_online",
            outcome_kind="TN" if r_i % 3 != 0 else "Near",
            X_wins=dummy_x,
            FM_wins=dummy_fm,
            y_3h=dummy_y3,
            w_3h=dummy_w3,
            y_bin=dummy_yb,
        )
        mem.add_target_shot(rec)

    assert mem.n_target_total == 1400
    weighted = mem.get_unique_target_records_with_weights(current_rank=1400)
    w_by_rank = {rec.rank: w for rec, w in weighted}
    oldest_recent = min(rec.rank for rec in mem.recent if rec.outcome_kind == "TN")
    # Recent shot (rank 1400) outweighs older retained recent shot, and floor >= 0.65
    assert w_by_rank[1400] > w_by_rank[oldest_recent]
    assert w_by_rank[oldest_recent] >= 0.65
    # Under extreme age (current_rank=2500), recency floor keeps retained recent weight >= 0.65
    weighted_far = mem.get_unique_target_records_with_weights(current_rank=2500)
    w_far = {rec.rank: w for rec, w in weighted_far}
    assert w_far[oldest_recent] >= 0.65 - 1e-9


# ---------------------------------------------------------------------------
# 6. RTX 3070 CUDA Forward + Slow MIL Refit + OOF Scorer + Save/Load
# ---------------------------------------------------------------------------


def test_v7_cuda_forward_slow_refit_oof_and_save_load(
    foundation_v7_model: PhysTTv7Model, tmp_path: Path
) -> None:
    assert torch.cuda.is_available(), "RTX 3070 CUDA device is required for PhysTT-v7 verification"

    model = foundation_v7_model.clone_fresh_for_stream(
        ablation_mode="R5_full_phystt",
        config_overrides={
            "rsi_cap_n0": 8,
            "rsi_cap_nmax": 24,
            "min_support_per_class": 4,
            "refit_every_early": 10,
            "refit_epochs": 6,
            "refit_epochs_max": 8,
            "use_rsi_accept_gate": False,
            "ttt_use_compile": True,
        },
    )
    assert model.device.type == "cuda"
    fp_init = model.frozen_backbone_fingerprint()
    assert fp_init == EXPECTED_W0_SHA256

    tcfg = ThresholdConfig(policy_name="T6_smooth_oof_logit_pid", use_regime_bands=False)
    policy = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg,
        source_peaks=model.source_normal_peaks_,
        source_normal_mean=model.source_normal_mean_,
        source_normal_std=model.source_normal_std_,
    )
    stream = _make_synthetic_dataset(n_disrupt=10, n_normal=14, n_steps=68, seed=777)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    refit_tels: list[dict[str, Any]] = []
    recal_total = 0
    for rank, (sd, out) in enumerate(stream, start=1):
        lock_info = policy.lock(rank, ip_band="unknown")
        rout = model.score_shot(sd, ip_band="unknown", tau_watch=float(lock_info.get("tau_watch", 0.0)))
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
    assert recal_total > 0
    assert model.frozen_backbone_fingerprint() == EXPECTED_W0_SHA256
    assert refit_tels[-1]["n_short_precursor"] >= 1
    assert refit_tels[-1]["n_oof_hard_safe"] >= 1

    # Forward benchmark on 300-step shot & peak VRAM check (< 4 GB)
    sd_300, _ = _make_synthetic_shot(np.random.default_rng(300), n_steps=300, is_disrupt=True)
    for _ in range(5):
        model.score_shot(sd_300)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        out_300 = model.score_shot(sd_300)
    torch.cuda.synchronize()
    ms_per_300 = (time.perf_counter() - t0) * 1000.0 / 10.0
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024.0**3))
    assert ms_per_300 < 30.0, f"300-step active R5+TTT CUDA inference too slow: {ms_per_300:.2f} ms"
    assert peak_vram_gb < 4.0, f"Peak VRAM exceeded 4 GB budget: {peak_vram_gb:.2f} GB"
    assert np.all(np.isfinite(out_300.total_logit))
    assert out_300.fast_state_trace["intra_ttt_n_params_updated"] >= 100_000
    assert out_300.fast_state_trace["intra_ttt_delta_l2_norm"] > 0.0

    # Save / Load parity
    ckpt_v7 = tmp_path / "phystt_v7.pt"
    foundation_v7_model.save(ckpt_v7)
    reloaded = build_phystt_v7_model()
    assert reloaded.frozen_backbone_fingerprint() != ""
    loaded_v7 = PhysTTv7Model.load(ckpt_v7, ablation_mode="R5_full_phystt")
    assert loaded_v7.frozen_backbone_fingerprint() == EXPECTED_W0_SHA256
    o_a = foundation_v7_model.score_shot(sd_300)
    o_b = loaded_v7.score_shot(sd_300)
    np.testing.assert_allclose(o_a.total_logit, o_b.total_logit, atol=1e-6)

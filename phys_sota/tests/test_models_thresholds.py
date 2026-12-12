"""Comprehensive unit & integration tests for phys_sota models_fast_slow & thresholds_multi."""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

from phys_sota.models_fast_slow import (
    DEFAULT_PATHWAY_SLICES,
    N_COMBINER_WEIGHTS,
    N_PATHWAYS,
    PAIRWISE_INDEX_PAIRS,
    FastSlowConfig,
    FastSlowModel,
    FullSCoralAligner,
    OnlineCausalNormalRCE,
    ZhongDensityRatioWeighter,
    build_fast_slow_model,
    compute_fls_onsets,
    estimate_east_precursor_onset,
)
from phys_sota.physics_features import (
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
    N_FEATURES,
    PATHWAY_SLICES,
    PhysicsShotData,
)
from phys_sota.thresholds_multi import (
    POLICY_NAMES,
    STATE_S0_SAFE,
    STATE_S1_WATCH,
    STATE_S2_CONFIRM,
    STATE_S3_EMERGENCY,
    ThresholdConfig,
    make_threshold_policy,
)


# ---------------------------------------------------------------------------
# Synthetic PhysicsShotData helpers
# ---------------------------------------------------------------------------


def _make_synth_shot(
    rng: np.random.Generator,
    *,
    shot_id: int,
    is_disrupt: bool,
    n_steps: int = 120,
    stride_ms: float = 5.0,
    onset_lead_ms: float = 120.0,
    vde_spike: bool = False,
    ip_band: str = "mid",
    shift: float = 0.0,
) -> Tuple[PhysicsShotData, dict]:
    times = 2.0 + np.arange(n_steps, dtype=np.float64) * (stride_ms / 1000.0)
    X = rng.normal(loc=shift, scale=0.45, size=(n_steps, N_FEATURES)).astype(np.float32)
    down_time = float(times[-1] + 0.005) if is_disrupt else None

    if is_disrupt and down_time is not None:
        leads_ms = (down_time - times) * 1000.0
        pre_mask = leads_ms <= onset_lead_ms
        ramp = np.clip((onset_lead_ms - leads_ms) / max(onset_lead_ms, 10.0), 0.0, 1.0)
        ramp = np.where(pre_mask, ramp, 0.0).astype(np.float32)
        # Inject coherent multi-pathway precursors across P1..P5 using dynamic PATHWAY_SLICES
        X[:, PATHWAY_SLICES["P1"]] += (2.4 * ramp)[:, None]
        X[:, PATHWAY_SLICES["P2"]] += ((3.5 if vde_spike else 1.8) * ramp)[:, None]
        X[:, PATHWAY_SLICES["P3"]] += (2.0 * ramp)[:, None]
        X[:, PATHWAY_SLICES["P4"]] += (2.1 * ramp)[:, None]
        X[:, PATHWAY_SLICES["P5"]] += (1.7 * ramp)[:, None]
        X[:, IDX_FEAT_COHERENCE] = np.clip(0.3 + 3.2 * ramp, 0.0, 4.0)
    else:
        X[:, IDX_FEAT_VDE_POWER] = np.clip(np.abs(rng.normal(0.0, 0.25, size=n_steps)), 0.0, 1.0).astype(np.float32)
        X[:, IDX_FEAT_COHERENCE] = np.clip(np.abs(rng.normal(0.2, 0.2, size=n_steps)), 0.0, 1.2).astype(np.float32)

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


def _make_jtext_dataset(seed: int = 42, n_dis: int = 14, n_nor: int = 16) -> List[Tuple[PhysicsShotData, dict]]:
    rng = np.random.default_rng(seed)
    items: List[Tuple[PhysicsShotData, dict]] = []
    bands = ("low", "mid", "high")
    for i in range(n_dis):
        onset = 80.0 + 140.0 * (i % 3) / 2.0
        items.append(
            _make_synth_shot(
                rng,
                shot_id=1000 + i,
                is_disrupt=True,
                n_steps=110,
                onset_lead_ms=onset,
                vde_spike=(i % 3 == 0),
                ip_band=bands[i % 3],
            )
        )
    for j in range(n_nor):
        items.append(
            _make_synth_shot(
                rng,
                shot_id=2000 + j,
                is_disrupt=False,
                n_steps=110,
                ip_band=bands[j % 3],
            )
        )
    return items


def _fast_cfg(arch_name: str, **overrides) -> FastSlowConfig:
    base = dict(
        arch_name=arch_name,
        gam_epochs_src=8,
        gam_epochs_refit=4,
        tcn_epochs_src=6,
        tcn_epochs_refit=3,
        ebm_n_estimators_src=25,
        ebm_n_estimators_refit=20,
        ebm_global_n_estimators=20,
        refit_every_early=12,
        min_support_per_class=4,
        device="cpu",  # deterministic & fast for unit tests; CUDA tested separately if available
        n_jobs=2,
        seed=137,
    )
    base.update(overrides)
    return FastSlowConfig(**base)


# ---------------------------------------------------------------------------
# 1. Pathway Contract & Exact Additive Glass-Box Fidelity across Arch-1/2/3
# ---------------------------------------------------------------------------


def test_pathway_slices_match_physics_features() -> None:
    assert PATHWAY_SLICES == DEFAULT_PATHWAY_SLICES
    assert N_FEATURES >= 40
    assert sum(s.stop - s.start for s in PATHWAY_SLICES.values()) == N_FEATURES


@pytest.mark.parametrize("arch_name", ["phys_gam", "causal_phys_net", "phys_ebm"])
def test_exact_additive_contract_and_save_load(arch_name: str, tmp_path: Path) -> None:
    jtext = _make_jtext_dataset(seed=7)
    cfg = _fast_cfg(arch_name)
    model = build_fast_slow_model(arch_name, config=cfg, pathway_slices=PATHWAY_SLICES)
    info = model.fit_source(jtext)
    assert info["n_jtext_disrupt"] == 14
    assert info["n_jtext_normal"] == 16

    if arch_name == "phys_gam":
        assert 800 <= model.param_count <= 4000
    elif arch_name == "causal_phys_net":
        assert 2000 <= model.param_count <= 10000

    sd, _ = jtext[0]
    out = model.score_shot(sd, ip_band=sd.ip_band)
    G = len(sd.times_grid)
    assert out.pathway_logits.shape == (G, N_PATHWAYS)
    assert out.fast_ood_logit.shape == (G,)
    assert out.total_logit.shape == (G,)
    assert out.slow_weights.shape == (N_COMBINER_WEIGHTS,)

    # Verify exact mathematical additive decomposition to machine precision!
    w_p = out.slow_weights[:N_PATHWAYS]
    w_pair = out.slow_weights[N_PATHWAYS : N_PATHWAYS + len(PAIRWISE_INDEX_PAIRS)]
    w_ood = out.slow_weights[-1]
    r = out.pathway_logits
    r_pos = np.maximum(r, 0.0)
    reconstructed = np.full(G, out.bias, dtype=np.float64) + r @ w_p + w_ood * out.fast_ood_logit
    for k, (p, q) in enumerate(PAIRWISE_INDEX_PAIRS):
        reconstructed += w_pair[k] * (r_pos[:, p] * r_pos[:, q])
    reconstructed += out.w_global * out.global_interaction_logit

    assert np.max(np.abs(out.total_logit - reconstructed)) < 1e-9
    assert out.fast_state_trace["started_neutral"] is True
    assert out.fast_state_trace["reset_at_end"] is True

    # Verify save/load exact parity
    ckpt = tmp_path / f"{arch_name}.joblib"
    model.save(ckpt)
    loaded = FastSlowModel.load(ckpt, device="cpu")
    out2 = loaded.score_shot(sd, ip_band=sd.ip_band)
    assert np.max(np.abs(out.total_logit - out2.total_logit)) < 1e-6
    assert np.max(np.abs(out.pathway_logits - out2.pathway_logits)) < 1e-6


# ---------------------------------------------------------------------------
# 2. Fast-Slow Decoupling Invariance, S1 Freeze & Hot-Start Bypass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch_name", ["phys_gam", "causal_phys_net", "phys_ebm"])
def test_fast_slow_decoupling_ablation_modes(arch_name: str) -> None:
    jtext = _make_jtext_dataset(seed=11)
    base_model = build_fast_slow_model(arch_name, config=_fast_cfg(arch_name))
    base_model.fit_source(jtext)

    rng = np.random.default_rng(123)
    test_sd, test_out = _make_synth_shot(rng, shot_id=9001, is_disrupt=True, onset_lead_ms=130.0)

    # (a) Frozen Slow (use_fast_intra=False, use_slow_inter=False)
    m_frozen = base_model.clone_fresh_for_stream(use_fast_intra=False, use_slow_inter=False)
    o_f1 = m_frozen.score_shot(test_sd)
    assert np.all(o_f1.fast_ood_logit == 0.0)
    assert np.allclose(o_f1.pathway_logits, o_f1.raw_pathway_logits)
    w_before = m_frozen.combiner.w.copy()
    b_before = m_frozen.combiner.bias
    upd = m_frozen.reveal_and_update(
        test_sd, is_disrupt=True, down_time=test_out["down_time"], risk_out=o_f1, shot_id=9001, rank=0
    )
    assert upd["slow_updated"] is False
    assert upd["refit_happened"] is False
    assert np.allclose(m_frozen.combiner.w, w_before)
    assert m_frozen.combiner.bias == b_before

    # (b) Fast Only (use_fast_intra=True, use_slow_inter=False): ephemeral reset & frozen slow!
    m_fast = base_model.clone_fresh_for_stream(use_fast_intra=True, use_slow_inter=False)
    o_a = m_fast.score_shot(test_sd)
    o_b = m_fast.score_shot(test_sd)
    # Ephemeral reset guarantee: scoring the same shot twice produces IDENTICAL output!
    assert np.allclose(o_a.total_logit, o_b.total_logit, atol=1e-12)
    assert np.allclose(o_a.fast_ood_logit, o_b.fast_ood_logit, atol=1e-12)
    assert o_a.fast_state_trace["started_neutral"] is True
    assert o_a.fast_state_trace["reset_at_end"] is True
    w_before = m_fast.combiner.w.copy()
    m_fast.reveal_and_update(
        test_sd, is_disrupt=True, down_time=test_out["down_time"], risk_out=o_a, shot_id=9001, rank=0
    )
    assert np.allclose(m_fast.combiner.w, w_before)

    # (c) Slow Only (use_fast_intra=False, use_slow_inter=True): slow RLS updates, fast stays off
    m_slow = base_model.clone_fresh_for_stream(use_fast_intra=False, use_slow_inter=True)
    o_s = m_slow.score_shot(test_sd)
    assert np.all(o_s.fast_ood_logit == 0.0)
    w_before = m_slow.combiner.w.copy()
    upd_s = m_slow.reveal_and_update(
        test_sd, is_disrupt=True, down_time=test_out["down_time"], risk_out=o_s, shot_id=9001, rank=0
    )
    assert upd_s["slow_updated"] is True
    assert not np.allclose(m_slow.combiner.w, w_before) or m_slow.combiner.bias != b_before


def test_fast_weights_freeze_in_s1_s2_s3_and_hot_start_bypass() -> None:
    jtext = _make_jtext_dataset(seed=19)
    model = build_fast_slow_model("causal_phys_net", config=_fast_cfg("causal_phys_net"))
    model.fit_source(jtext)

    rng = np.random.default_rng(77)
    sd, _ = _make_synth_shot(rng, shot_id=7001, is_disrupt=False, n_steps=90)
    # External state gate: S0 Safe on first 45 steps, then S1/S2/S3 frozen on last 45 steps!
    ext_gate = np.ones(90, dtype=np.int8)
    ext_gate[45:] = 0

    out = model.score_shot(sd, state_gate=ext_gate, tau_watch=10.0)
    tr = out.fast_state_trace
    # Must update during S0 safe window
    assert np.any(tr["gate_trace"][6:45] == 1)
    assert np.any(tr["ttt_delta_norm"][6:45] > 0.0)
    # Must be STRICTLY FROZEN whenever gate_trace == 0 (S1/S2/S3)!
    frozen_idx = np.flatnonzero(tr["gate_trace"] == 0)
    assert np.all(tr["ttt_delta_norm"][frozen_idx] == 0.0)
    assert np.all(tr["beta_delta_norm"][frozen_idx] == 0.0)
    assert np.all(tr["gate_trace"][45:] == 0)
    assert np.allclose(tr["gamma_trace"][45:], tr["gamma_trace"][44:45])
    assert np.allclose(tr["beta_trace"][45:], tr["beta_trace"][44:45])

    # Hot-start absolute bypass: high risk right at t=0 must NEVER be subtracted away!
    sd_hot, _ = _make_synth_shot(rng, shot_id=7002, is_disrupt=True, n_steps=60, onset_lead_ms=500.0)
    out_hot = model.score_shot(sd_hot, tau_watch=-5.0)
    tr_hot = out_hot.fast_state_trace
    assert tr_hot["hot_start_bypass"] is True
    assert np.all(tr_hot["beta_trace"] == 0.0)
    assert np.all(tr_hot["gate_trace"] == 0)


# ---------------------------------------------------------------------------
# 3. Strict Temporal Causality (TCN + TTT-Linear + Fast FiLM)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch_name", ["phys_gam", "causal_phys_net", "phys_ebm"])
def test_prefix_truncation_causality(arch_name: str) -> None:
    jtext = _make_jtext_dataset(seed=23)
    model = build_fast_slow_model(arch_name, config=_fast_cfg(arch_name))
    model.fit_source(jtext)

    rng = np.random.default_rng(55)
    sd_full, _ = _make_synth_shot(rng, shot_id=8001, is_disrupt=True, n_steps=100, onset_lead_ms=140.0)
    out_full = model.score_shot(sd_full, tau_watch=0.5)

    for cut in (12, 30, 55):
        sd_pref = PhysicsShotData(
            times_grid=sd_full.times_grid[:cut].copy(),
            X=sd_full.X[:cut].copy(),
            vde_power=sd_full.vde_power[:cut].copy(),
            coherence=sd_full.coherence[:cut].copy(),
            fault_masks=sd_full.fault_masks[:cut].copy(),
            ip_init_A=sd_full.ip_init_A,
            ip_band=sd_full.ip_band,
        )
        out_pref = model.score_shot(sd_pref, tau_watch=0.5)
        assert np.max(np.abs(out_pref.pathway_logits - out_full.pathway_logits[:cut])) < 1e-5
        assert np.max(np.abs(out_pref.fast_ood_logit - out_full.fast_ood_logit[:cut])) < 1e-5
        assert np.max(np.abs(out_pref.total_logit - out_full.total_logit[:cut])) < 1e-5


# ---------------------------------------------------------------------------
# 4. Shen 2026 Offline J-TEXT FLS + Online Causal EAST FLS + 28x28 S-CORAL + Zhong
# ---------------------------------------------------------------------------


def test_jtext_and_online_causal_east_fls() -> None:
    jtext = _make_jtext_dataset(seed=31, n_dis=12, n_nor=14)
    onsets, rce_model = compute_fls_onsets(
        jtext, min_lead_ms=65.0, max_lead_ms=300.0, fallback_lead_ms=125.0
    )
    assert len(onsets) == 12
    for v in onsets.values():
        # Anti-NF-1 guarantee: all J-TEXT disruptions retain >30 ms timely precursor window
        assert 65.0 <= v <= 300.0

    # Online causal EAST FLS: train ONLY on past safe EAST shots
    east_rce = OnlineCausalNormalRCE(source_rce=rce_model)
    rng = np.random.default_rng(99)
    for k in range(10):
        sd_n, _ = _make_synth_shot(rng, shot_id=5000 + k, is_disrupt=False, n_steps=120)
        east_rce.update_safe_shot(sd_n.X)

    # Slow 280 ms precursor vs sudden 45 ms fast VDE
    sd_slow, out_slow = _make_synth_shot(rng, shot_id=5100, is_disrupt=True, n_steps=160, onset_lead_ms=280.0)
    sd_fast, out_fast = _make_synth_shot(rng, shot_id=5101, is_disrupt=True, n_steps=160, onset_lead_ms=45.0, vde_spike=True)

    lead_slow = estimate_east_precursor_onset(
        sd_slow.X, sd_slow.times_grid, out_slow["down_time"], causal_rce=east_rce
    )
    lead_fast = estimate_east_precursor_onset(
        sd_fast.X, sd_fast.times_grid, out_fast["down_time"], causal_rce=east_rce
    )
    assert 35.0 <= lead_fast <= 450.0
    assert 35.0 <= lead_slow <= 450.0
    assert lead_slow > lead_fast + 40.0


def test_exact_28x28_scoral_and_zhong_weights() -> None:
    rng = np.random.default_rng(101)
    D = N_FEATURES  # Dynamic exact 40x40 S-CORAL!
    X_src = rng.normal(0.0, 1.0, size=(300, D))
    y_src = np.array([0] * 180 + [1] * 120)
    # Shift target class 0 & class 1 differently
    X_tgt = rng.normal(0.0, 1.0, size=(240, D))
    y_tgt = np.array([0] * 140 + [1] * 100)
    X_tgt[y_tgt == 0] = X_tgt[y_tgt == 0] * 1.3 + 1.5
    X_tgt[y_tgt == 1] = X_tgt[y_tgt == 1] * 0.8 - 1.0

    # Small target count (< 15) -> automatic diagonal shrinkage
    sc_small = FullSCoralAligner(diag_threshold=15).fit(
        X_src, y_src, X_tgt, y_tgt, n_tgt_shots_by_class={0: 8, 1: 6}
    )
    assert sc_small.class_diagnostics[0]["diag_mode"] is True
    assert sc_small.class_diagnostics[1]["diag_mode"] is True
    X_al_small = sc_small.transform(X_src, y_src)
    assert X_al_small.shape == (300, D)
    assert np.isfinite(X_al_small).all()

    # Larger target count (>= 15) -> full-rank DxD alignment
    sc_full = FullSCoralAligner(diag_threshold=15).fit(
        X_src, y_src, X_tgt, y_tgt, n_tgt_shots_by_class={0: 40, 1: 30}
    )
    assert sc_full.class_diagnostics[0]["diag_mode"] is False
    assert sc_full.class_diagnostics[1]["diag_mode"] is False
    X_al_full = sc_full.transform(X_src, y_src)
    assert X_al_full.shape == (300, D)
    # Source class-0 mean should move closer to target class-0 mean (+1.5)
    assert np.mean(X_al_full[y_src == 0]) > np.mean(X_src[y_src == 0]) + 0.5
    # Source class-1 mean should move closer to target class-1 mean (-1.0)
    assert np.mean(X_al_full[y_src == 1]) < np.mean(X_src[y_src == 1]) - 0.3

    # Zhong 2024 density-ratio weights strictly in [0.25, 3.0]
    zw = ZhongDensityRatioWeighter(w_min=0.25, w_max=3.0).fit(X_src, X_tgt)
    w = zw.weights(X_src)
    assert w.shape == (300,)
    assert float(np.min(w)) >= 0.25 - 1e-9
    assert float(np.max(w)) <= 3.0 + 1e-9


# ---------------------------------------------------------------------------
# 5. All 5 Thresholding Policies (T1-T5) + Multi-Branch + Causality + OOF Recal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy_name", POLICY_NAMES)
def test_all_five_policies_api_and_causality(policy_name: str) -> None:
    src_peaks = np.linspace(-0.5, 1.5, 40)
    cfg = ThresholdConfig(policy_name=policy_name, alpha_target=0.16)
    pol = make_threshold_policy(policy_name, cfg, source_peaks=src_peaks)

    times = 2.0 + np.arange(80, dtype=np.float64) * 0.005
    scores = np.full(80, -0.5, dtype=np.float64)
    scores[30:40] = 3.5  # strong excursion
    vde = np.zeros(80, dtype=np.float64)
    coh = np.full(80, 2.0, dtype=np.float64)

    lock_info = pol.lock(rank=0, ip_band="mid")
    assert "tau_watch" in lock_info and "tau_warn" in lock_info

    t_alarm, idx_alarm, states, peak_m = pol.score_shot(
        scores, times, vde_power=vde, coherence=coh, ip_band="mid", start_time=2.0
    )
    assert idx_alarm is not None and 30 <= idx_alarm <= 35
    assert t_alarm == pytest.approx(times[idx_alarm])
    assert states.shape == (80,)
    assert pol.last_margin_series.shape == (80,)
    assert math.isfinite(peak_m)

    # Strict causality: mutating future scores AFTER alarm_idx must NOT change alarm_idx/alarm_time!
    scores_mut = scores.copy()
    scores_mut[idx_alarm + 1 :] = -10.0
    t_mut, idx_mut, _, _ = pol.score_shot(
        scores_mut, times, vde_power=vde, coherence=coh, ip_band="mid", start_time=2.0
    )
    assert idx_mut == idx_alarm
    assert t_mut == t_alarm

    # Reveal normal & disruptive without crashing
    pol.reveal_and_update(
        is_disrupt=True,
        peak_margin=peak_m,
        triggered=True,
        ip_band="mid",
        rank=0,
        shot_id=101,
        times=times,
        scores=scores,
        alarm_idx=idx_alarm,
    )
    pol.reveal_and_update(
        is_disrupt=False,
        peak_margin=-0.5,
        triggered=False,
        ip_band="mid",
        rank=1,
        shot_id=102,
        times=times,
        scores=np.full(80, -0.8),
        X=np.zeros((80, N_FEATURES), dtype=np.float32),
        vde_power=vde,
        coherence=coh,
    )


def test_t2_hysteresis_rejects_single_glitch_and_holds_band() -> None:
    src_peaks = np.full(30, 1.0)
    cfg = ThresholdConfig(policy_name="T2_dual_hyst", ewma_tau_ms=0.0, t2_delta_hyst=0.5, t2_persist_steps=2)
    pol = make_threshold_policy("T2_dual_hyst", cfg, source_peaks=src_peaks)
    times = np.arange(20, dtype=np.float64) * 0.005

    # Single-step spike should NOT trigger
    s_spike = np.full(20, 0.0)
    s_spike[5] = 2.5
    _, idx_spike, _, _ = pol.score_shot(s_spike, times)
    assert idx_spike is None

    # Spike -> dip inside hysteresis band [tau_low=0.5, tau_high=1.0) -> second exceedance triggers!
    s_hold = np.full(20, 0.0)
    s_hold[5] = 1.2
    s_hold[6] = 0.7  # inside [0.5, 1.0) -> holds counter at 1
    s_hold[7] = 1.2  # increments counter to 2 -> triggers at idx=7!
    _, idx_hold, st_hold, _ = pol.score_shot(s_hold, times)
    assert idx_hold == 7
    assert st_hold[6] == STATE_S1_WATCH
    assert st_hold[7] == STATE_S2_CONFIRM


def test_t5_triple_branches_and_exact_composite_parity() -> None:
    src_peaks = np.linspace(0.2, 1.4, 50)
    cfg = ThresholdConfig(
        policy_name="T5_triple_oof_pid",
        ewma_tau_ms=0.0,
        alpha_target=0.16,
        d_warn=2,
        d_crit=1,
        cusum_h_steps=6.0,
        cusum_min_dwell=4,
    )
    pol = make_threshold_policy("T5_triple_oof_pid", cfg, source_peaks=src_peaks)
    thr = pol.get_thresholds(ip_band="mid")
    tau_warn = thr["tau_warn"]
    tau_watch = thr["tau_watch"]
    sigma = thr["sigma_oof"]
    times = np.arange(60, dtype=np.float64) * 0.005

    # Branch 1 (S1 Watch-CUSUM): sustained gentle ramp strictly BELOW tau_warn fires via S1_cusum!
    s_slow = np.full(60, tau_watch - 0.5)
    s_slow[10:45] = tau_watch + 0.65 * (tau_warn - tau_watch)  # strictly < tau_warn!
    _, idx_s1, st_s1, peak_s1 = pol.score_shot(s_slow, times, vde_power=np.zeros(60), coherence=np.zeros(60))
    assert idx_s1 is not None
    assert pol.last_diagnostics["trigger_branch"] == "S1_cusum"
    assert peak_s1 >= tau_warn
    assert np.any(st_s1 == STATE_S1_WATCH)

    # Branch 3 (S3 Fast-Emergency / DECAF VDE): 1-step sudden VDE runaway fires immediately!
    s_vde = np.full(60, tau_watch - 0.5)
    s_vde[25] = tau_warn + 0.9 * sigma  # below tau_crit alone, but boosted by strong DECAF VDE P_z!
    vde_p = np.zeros(60)
    vde_p[25] = 4.5
    coh = np.full(60, 2.0)
    _, idx_vde, st_vde, peak_vde = pol.score_shot(s_vde, times, vde_power=vde_p, coherence=coh)
    assert idx_vde == 25
    assert pol.last_diagnostics["trigger_branch"] == "S3_vde"
    assert st_vde[25] == STATE_S3_EMERGENCY
    assert peak_vde >= tau_warn

    # Safe calm shot: peak_margin < tau_warn and alarm_idx is None (exact parity!)
    s_calm = np.full(60, tau_watch - 0.8)
    _, idx_calm, st_calm, peak_calm = pol.score_shot(s_calm, times, vde_power=np.zeros(60), coherence=np.zeros(60))
    assert idx_calm is None
    assert peak_calm < tau_warn
    assert np.all(st_calm == STATE_S0_SAFE)


# ---------------------------------------------------------------------------
# 6. Unbiased 2-Fold OOF Recalibration End-to-End Integration (All 3 Archs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch_name", ["phys_gam", "causal_phys_net", "phys_ebm"])
def test_unbiased_2fold_oof_refit_and_t5_recalibration(arch_name: str) -> None:
    jtext = _make_jtext_dataset(seed=73, n_dis=10, n_nor=12)
    model = build_fast_slow_model(
        arch_name,
        config=_fast_cfg(arch_name, refit_every_early=12, min_support_per_class=5),
    )
    model.fit_source(jtext)

    pol_cfg = ThresholdConfig(policy_name="T5_triple_oof_pid", alpha_target=0.165, use_regime_bands=True)
    policy = make_threshold_policy(
        "T5_triple_oof_pid", pol_cfg, source_peaks=model.source_normal_peaks_
    )

    rng = np.random.default_rng(2026)
    refit_count = 0
    recal_shots = 0
    bands = ("low", "mid", "high")

    for step in range(14):
        is_d = (step % 2 == 0)
        band = bands[step % 3]
        sd, out = _make_synth_shot(
            rng,
            shot_id=60000 + step,
            is_disrupt=is_d,
            n_steps=70,
            onset_lead_ms=110.0,
            ip_band=band,
            shift=0.35,  # mild target domain shift
        )
        lock = policy.lock(rank=step, ip_band=band)
        risk = model.score_shot(sd, ip_band=band, tau_watch=lock["tau_watch"])
        t_al, idx_al, st_tr, peak_m = policy.score_shot(
            risk.total_logit,
            sd.times_grid,
            vde_power=sd.vde_power,
            coherence=sd.coherence,
            ip_band=band,
        )

        # Reveal to threshold policy (normal shots store candidate segments for OOF recal)
        policy.reveal_and_update(
            is_disrupt=is_d,
            peak_margin=peak_m,
            triggered=(idx_al is not None),
            ip_band=band,
            rank=step,
            shot_id=60000 + step,
            times=sd.times_grid,
            scores=risk.total_logit,
            X=sd.X,
            vde_power=sd.vde_power,
            coherence=sd.coherence,
            alarm_idx=idx_al,
            model_version=model.version,
        )

        # Reveal to model (updates RLS every shot, triggers consolidated refit + 2-Fold OOF at step 11)
        upd = model.reveal_and_update(
            sd,
            is_disrupt=is_d,
            down_time=out["down_time"],
            risk_out=risk,
            alarm_idx=idx_al,
            shot_id=60000 + step,
            rank=step,
            ip_band=band,
            era="E1",
        )
        if upd["refit_happened"]:
            refit_count += 1
            assert model.version == refit_count
            # Round-2 Fix 4: 3-Fold OOF models (67% train each, fold k NEVER saw fold_map[sid]==k!)
            assert len(model._oof_models) == 3
            assert all(m_f is not None for m_f in model._oof_models)
            assert len(model._oof_fold_map) >= 10

            # Verify OOFScorer uses held-out fold model (NOT in-sample target_backbone)
            oof_scorer = model.make_oof_scorer()
            sample_sid = next(iter(model._oof_fold_map.keys()))
            held_fold = model._oof_fold_map[sample_sid]
            oof_scores_a = oof_scorer(sd, sample_sid)
            oof_scores_b = oof_scorer._score_blended_oof(model._oof_models[held_fold], sd.X, [(0, len(sd.X))])
            assert np.allclose(oof_scores_a, oof_scores_b, atol=1e-9)

            # Recalibrate T5 strictly out-of-fold!
            recal_shots = policy.recalibrate(oof_scorer, model.version)
            assert recal_shots >= 5

    assert refit_count >= 1
    assert recal_shots >= 5
    # Verify global mode of T4 also works cleanly
    pol_t4_global = make_threshold_policy(
        "T4_oof_pid",
        ThresholdConfig(policy_name="T4_oof_pid", use_regime_bands=False),
        source_peaks=model.source_normal_peaks_,
    )
    assert pol_t4_global.lock(rank=0, ip_band="low")["tau_warn"] == pol_t4_global.lock(rank=0, ip_band="high")["tau_warn"]


@pytest.mark.parametrize("arch_name", ["phys_gam", "causal_phys_net"])
def test_cuda_training_and_inference_smoke(arch_name: str, tmp_path: Path) -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    jtext = _make_jtext_dataset(seed=88, n_dis=8, n_nor=8)
    model = build_fast_slow_model(arch_name, config=_fast_cfg(arch_name, device="cuda"))
    model.fit_source(jtext)
    sd, _ = jtext[0]
    out = model.score_shot(sd)
    assert np.isfinite(out.total_logit).all()
    ckpt = tmp_path / f"{arch_name}_cuda.joblib"
    model.save(ckpt)
    loaded = FastSlowModel.load(ckpt, device="cuda")
    out2 = loaded.score_shot(sd)
    assert np.max(np.abs(out.total_logit - out2.total_logit)) < 1e-5


# ---------------------------------------------------------------------------
# 7. Round-1 Regression Tests (Bugs A, B, C from #89)
# ---------------------------------------------------------------------------


def test_bug_a_causal_phys_net_normal_sequence_mining_and_auc() -> None:
    from sklearn.metrics import roc_auc_score
    from phys_sota.models_fast_slow import mine_shot_witnesses

    rng = np.random.default_rng(314)
    sd_n, _ = _make_synth_shot(rng, shot_id=4001, is_disrupt=False, n_steps=150)
    # Place a distinct activity spike at step 105 so ||X||_2 hard-negative miner must find it
    sd_n.X[105] = 4.0
    cfg = _fast_cfg("causal_phys_net")
    rec = mine_shot_witnesses(
        sd_n.X,
        sd_n.times_grid,
        is_disrupt=False,
        down_time=None,
        fls_onset_ms=125.0,
        scores=None,
        outcome_kind="TN",
        alarm_idx=None,
        shot_id=4001,
        rank=0,
        ip_band="mid",
        era="JTEXT",
        cfg=cfg,
    )
    assert rec is not None
    assert len(rec.seq_windows) >= 2
    assert all(len(xs) == cfg.tcn_seq_len for xs, _, _ in rec.seq_windows)
    assert rec.witness_indices is not None and 105 in set(map(int, rec.witness_indices))

    # Train CausalPhysNet-TTT on synthetic J-TEXT and verify strong separation (AUROC > 0.90)
    jtext = _make_jtext_dataset(seed=91, n_dis=16, n_nor=16)
    model = build_fast_slow_model("causal_phys_net", config=_fast_cfg("causal_phys_net", tcn_epochs_src=12))
    model.fit_source(jtext)
    y_true = []
    peaks = []
    for sd, out in jtext:
        rout = model.score_shot(sd)
        y_true.append(1 if out["is_disrupt"] else 0)
        peaks.append(float(np.max(rout.total_logit)))
    auc = float(roc_auc_score(y_true, peaks))
    assert auc > 0.90, f"CausalPhysNet-TTT synthetic J-TEXT AUC too low: {auc:.4f}"


def test_bug_b_oof_live_scale_alignment_and_t5_defaults() -> None:
    tcfg = ThresholdConfig()
    assert tcfg.ewma_tau_ms == pytest.approx(2.0)
    assert tcfg.source_prior_weight == pytest.approx(4.0)
    assert tcfg.vol_scorecaster_k == pytest.approx(0.0)
    assert tcfg.use_logit_nudge is False
    assert tcfg.cusum_h_steps == pytest.approx(14.0)
    assert tcfg.delta_crit_sigma == pytest.approx(1.25)
    assert tcfg.min_coh_emerg == pytest.approx(1.00)
    assert tcfg.vde_power_floor == pytest.approx(0.85)
    assert tcfg.vde_boost_gain == pytest.approx(0.95)
    assert tcfg.vde_coh_min == pytest.approx(0.0)
    assert tcfg.pid_kp == pytest.approx(0.040)
    assert tcfg.pid_ki == pytest.approx(0.035)
    assert tcfg.alpha_max == pytest.approx(0.30)

    mcfg = FastSlowConfig()
    assert mcfg.fast_max_beta == pytest.approx(0.15)
    assert mcfg.rls_prior_anchor == pytest.approx(0.15)
    assert mcfg.rls_max_step == pytest.approx(0.08)
    assert mcfg.n_oof_folds == 3
    assert mcfg.jtext_normal_rampdown_excl_ms == pytest.approx(120.0)

    # Verify causal fast-vs-slow peak offset tracks live scale cleanly
    jtext = _make_jtext_dataset(seed=44, n_dis=10, n_nor=12)
    model = build_fast_slow_model("phys_ebm", config=_fast_cfg("phys_ebm"))
    model.fit_source(jtext)
    rng = np.random.default_rng(777)
    live_pks = []
    oof_pks = []
    for i in range(6):
        sd, _ = _make_synth_shot(rng, shot_id=75000 + i, is_disrupt=False, n_steps=80)
        rout = model.score_shot(sd)
        model.reveal_and_update(sd, is_disrupt=False, risk_out=rout, shot_id=75000 + i, rank=i)
        live_pks.append(float(np.max(np.minimum(rout.total_logit[:-1], rout.total_logit[1:]))))
        oof_sc = model.make_oof_scorer()(sd, 75000 + i)
        oof_pks.append(float(np.max(np.minimum(oof_sc[:-1], oof_sc[1:]))))
    assert abs(float(np.mean(live_pks)) - float(np.mean(oof_pks))) < 0.25


def test_bug_c_physebm_capacity_and_exact_treeshap_pathway_additivity() -> None:
    default_cfg = FastSlowConfig(arch_name="phys_ebm")
    assert default_cfg.ebm_max_depth == 4
    assert default_cfg.ebm_num_leaves == 11
    assert default_cfg.ebm_n_estimators_src == 140
    assert default_cfg.ebm_n_estimators_refit == 110
    assert default_cfg.ebm_min_child_samples >= 25
    assert default_cfg.ebm_reg_lambda >= 5.0
    assert default_cfg.ebm_colsample_bytree <= 0.80
    assert default_cfg.ebm_subsample <= 0.85
    assert default_cfg.ebm_global_max_depth == 5
    assert default_cfg.ebm_global_num_leaves == 15
    assert default_cfg.ebm_global_n_estimators == 130
    assert default_cfg.ebm_global_min_weight == pytest.approx(0.60)
    assert default_cfg.ebm_global_max_weight == pytest.approx(1.50)
    assert default_cfg.mix_half_shots == pytest.approx(8.0)
    assert default_cfg.max_target_mix == pytest.approx(0.94)
    assert default_cfg.refit_every_early == 12
    assert default_cfg.source_replay_min_weight == pytest.approx(0.03)

    jtext = _make_jtext_dataset(seed=55, n_dis=14, n_nor=16)
    model = build_fast_slow_model("phys_ebm", config=_fast_cfg("phys_ebm", use_global_interaction=True))
    model.fit_source(jtext)
    assert model.w_global >= 0.60 - 1e-9
    # Round-2 Fix 2: ALL pairwise interaction weights MUST be >= 0.0 (non-negative synergy!)
    pair_w = model.combiner.w[N_PATHWAYS : N_PATHWAYS + len(PAIRWISE_INDEX_PAIRS)]
    assert np.all(pair_w >= 0.0)

    sd, _ = jtext[0]
    out = model.score_shot(sd)
    assert out.global_pathway_contrib is not None
    assert out.global_pathway_contrib.shape == (len(sd.times_grid), N_PATHWAYS)

    # Exact full 5-pathway TreeSHAP additivity:
    # bias + global_bias_contrib + sum(pathway_contrib) + sum(pairwise_contrib) + w_ood * fast_ood_logit == total_logit
    w_ood = float(out.slow_weights[-1])
    recon_shap = (
        out.bias
        + out.global_bias_contrib
        + np.sum(out.pathway_contrib, axis=1)
        + np.sum(out.pairwise_contrib, axis=1)
        + w_ood * out.fast_ood_logit
    )
    assert np.max(np.abs(out.total_logit - recon_shap)) < 1e-5


def test_round2_jtext_normal_rampdown_exclusion_and_nonneg_pairwise() -> None:
    rng = np.random.default_rng(2027)
    jtext = _make_jtext_dataset(seed=61, n_dis=12, n_nor=14)
    # Inject massive planned ramp-down in the last 100 ms of EVERY J-TEXT normal shot!
    jtext_ramp: List[Tuple[PhysicsShotData, dict]] = []
    for sd, out in jtext:
        X = sd.X.copy()
        if not out["is_disrupt"]:
            X[-20:, PATHWAY_SLICES["P1"]] += 2.5  # realistic planned current ramp-down tail in last 100 ms
        sd2 = PhysicsShotData(
            times_grid=sd.times_grid.copy(),
            X=X,
            vde_power=sd.vde_power.copy(),
            coherence=sd.coherence.copy(),
            fault_masks=sd.fault_masks.copy(),
            ip_init_A=sd.ip_init_A,
            ip_band=sd.ip_band,
        )
        jtext_ramp.append((sd2, out))

    m_trim = build_fast_slow_model(
        "phys_ebm", config=_fast_cfg("phys_ebm", jtext_normal_rampdown_excl_ms=120.0)
    )
    m_trim.fit_source(jtext_ramp)
    m_notrim = build_fast_slow_model(
        "phys_ebm", config=_fast_cfg("phys_ebm", jtext_normal_rampdown_excl_ms=0.0)
    )
    m_notrim.fit_source(jtext_ramp)

    # 1. Without trimming, J-TEXT normal ramp-down in P1 suppresses/inverts P1!
    #    Verify m_trim scores a P1 current-collapse disruption MUCH higher on P1 than m_notrim!
    sd_p1, _ = _make_synth_shot(rng, shot_id=88000, is_disrupt=False, n_steps=60)
    sd_p1.X[-15:, PATHWAY_SLICES["P1"]] += 2.5
    p1_trim = float(np.mean(m_trim.score_shot(sd_p1).raw_pathway_logits[-15:, 0]))
    p1_notrim = float(np.mean(m_notrim.score_shot(sd_p1).raw_pathway_logits[-15:, 0]))
    assert p1_trim > p1_notrim + 0.5

    # 2. On m_trim, trimming the last 120 ms strictly prevents ramp-down from inflating source_normal_peaks_!
    untrimmed_peaks = [
        float(np.max(m_trim.score_shot(sd).total_logit))
        for sd, out in jtext_ramp
        if not out["is_disrupt"]
    ]
    assert float(np.quantile(m_trim.source_normal_peaks_, 0.85)) < float(np.quantile(untrimmed_peaks, 0.85))
    # 3. After RLS step, pairwise weights MUST remain strictly >= 0.0
    sd_t, out_t = _make_synth_shot(rng, shot_id=88001, is_disrupt=False, n_steps=80)
    rout = m_trim.score_shot(sd_t)
    m_trim.reveal_and_update(sd_t, is_disrupt=False, risk_out=rout, outcome_kind="FP", alarm_idx=40, shot_id=88001, rank=0)
    assert np.all(m_trim.combiner.w[N_PATHWAYS : N_PATHWAYS + len(PAIRWISE_INDEX_PAIRS)] >= 0.0)


def test_round2_sota_hard_neg_3head_ebm_and_pure_vde_s3_gate() -> None:
    from phys_sota.models_fast_slow import PhysEBMBackbone, mine_shot_witnesses

    rng = np.random.default_rng(2028)
    # 1. Verify temporally-separated hard-negative tail mining (min_gap >= 6) + X_cand <= 32 rows
    sd_n, _ = _make_synth_shot(rng, shot_id=91001, is_disrupt=False, n_steps=200)
    # Place 5 adjacent spikes at 50..54 and a second peak at 120 -> temporal gap must keep them separated!
    scores_n = np.zeros(200, dtype=np.float64)
    scores_n[50:55] = 5.0
    scores_n[120] = 4.5
    cfg_r2 = FastSlowConfig(arch_name="phys_ebm")
    rec_n = mine_shot_witnesses(
        sd_n.X,
        sd_n.times_grid,
        is_disrupt=False,
        down_time=None,
        fls_onset_ms=125.0,
        scores=scores_n,
        outcome_kind="TN",
        alarm_idx=None,
        shot_id=91001,
        rank=0,
        ip_band="mid",
        era="E1",
        cfg=cfg_r2,
    )
    assert rec_n is not None
    assert rec_n.X_cand is not None and 8 <= len(rec_n.X_cand) <= 32
    assert rec_n.witness_indices is not None and 120 in set(map(int, rec_n.witness_indices))

    # 2. Verify PhysEBM 3-horizon heads (head_fls, head_imm, head_pre) all fitted & TreeSHAP exact <1e-5
    jtext = _make_jtext_dataset(seed=71, n_dis=16, n_nor=16)
    model = build_fast_slow_model(
        "phys_ebm",
        config=_fast_cfg("phys_ebm", use_global_interaction=True, use_two_pass_hard_neg=True),
    )
    model.fit_source(jtext)
    assert isinstance(model.source_backbone, PhysEBMBackbone)
    assert model.source_backbone.head_fls is not None
    assert model.source_backbone.head_imm is not None
    assert model.source_backbone.head_pre is not None

    sd0, _ = jtext[0]
    out0 = model.score_shot(sd0)
    w_ood = float(out0.slow_weights[-1])
    recon = (
        out0.bias
        + out0.global_bias_contrib
        + np.sum(out0.pathway_contrib, axis=1)
        + np.sum(out0.pairwise_contrib, axis=1)
        + w_ood * out0.fast_ood_logit
    )
    assert np.max(np.abs(out0.total_logit - recon)) < 1e-5

    # 3. Verify T5 pure vertical VDE S3_vde trigger (coherence == 0.0, vde_power > 0.85, q >= tau_watch!)
    pol = make_threshold_policy("T5_triple_oof_pid", ThresholdConfig(ewma_tau_ms=0.0), source_peaks=np.linspace(0.0, 1.2, 40))
    thr = pol.get_thresholds(ip_band="mid")
    tau_warn = thr["tau_warn"]
    tau_watch = thr["tau_watch"]
    sig = thr["sigma_oof"]
    times = np.arange(40, dtype=np.float64) * 0.005
    sc_vde = np.full(40, tau_watch - 0.5)
    sc_vde[20] = tau_warn + 0.65 * sig  # below tau_crit alone, pure vertical VDE lifts it over tau_warn!
    vde_p = np.zeros(40)
    vde_p[20] = 3.0
    coh_zero = np.zeros(40)  # pure vertical VDE (zero coherence!)
    _, idx_vde, st_vde, peak_vde = pol.score_shot(sc_vde, times, vde_power=vde_p, coherence=coh_zero)
    assert idx_vde == 20
    assert pol.last_diagnostics["trigger_branch"] == "S3_vde"
    assert st_vde[20] == STATE_S3_EMERGENCY
    assert peak_vde >= tau_warn


# ---------------------------------------------------------------------------
# 8. Cross-Tokamak Generalization & Anti-Overfitting Tests (#113)
# ---------------------------------------------------------------------------


def test_third_tokamak_spec_and_overfit_telemetry() -> None:
    from dataclasses import dataclass as _dc
    from phys_sota.models_fast_slow import estimate_target_precursor_onset
    from phys_sota.thresholds_multi import ip_band_from_spec

    try:
        from phys_sota.physics_features import TokamakSpec

        spec3 = TokamakSpec(
            name="SYNTH-3",
            minor_radius_m=1.1,
            major_radius_m=3.8,
            ip_unit_to_A=1.0,
            nominal_ip_A=1.5e6,
            nominal_bt_T=3.5,
            timely_deadline_ms=20.0,
        )
    except Exception:
        @_dc(frozen=True)
        class _FallbackSpec:
            name: str = "SYNTH-3"
            minor_radius_m: float = 1.1
            major_radius_m: float = 3.8
            ip_unit_to_A: float = 1.0
            nominal_ip_A: float = 1.5e6
            nominal_bt_T: float = 3.5
            timely_deadline_ms: float = 20.0

        spec3 = _FallbackSpec()

    # Dimensionless relative-current banding on 1.5 MA 3rd tokamak (NOT hardcoded EAST 350/450 kA!)
    assert ip_band_from_spec(1.1e6, spec3) == "low"
    assert ip_band_from_spec(1.5e6, spec3) == "mid"
    assert ip_band_from_spec(1.8e6, spec3) == "high"

    # Full FastSlowModel + T5_triple_oof_pid bound to custom 3rd TokamakSpec (deadline_ms=20.0)
    src_data = _make_jtext_dataset(seed=109, n_dis=10, n_nor=12)
    model = build_fast_slow_model(
        "phys_ebm",
        config=_fast_cfg("phys_ebm", refit_every_early=12, min_support_per_class=5),
        device_spec=spec3,
    )
    assert model.cfg.deadline_ms == pytest.approx(20.0)
    assert model.cfg.east_fls_min_ms == pytest.approx(25.0)
    model.fit_source(src_data, source_spec=spec3)

    pol = make_threshold_policy(
        "T5_triple_oof_pid",
        ThresholdConfig(policy_name="T5_triple_oof_pid"),
        source_peaks=model.source_normal_peaks_,
        device_spec=spec3,
    )
    assert pol.cfg.deadline_ms == pytest.approx(20.0)

    rng = np.random.default_rng(303)
    saw_telemetry = False
    for step in range(14):
        is_d = (step % 2 == 0)
        ip_a = (1.1e6, 1.5e6, 1.8e6)[step % 3]
        band = ip_band_from_spec(ip_a, spec3)
        sd, out = _make_synth_shot(rng, shot_id=95000 + step, is_disrupt=is_d, n_steps=80, ip_band=band)
        lock = pol.lock(rank=step, ip_band=band)
        risk = model.score_shot(sd, ip_band=band, tau_watch=lock["tau_watch"])
        _, idx_al, _, peak_m = pol.score_shot(
            risk.total_logit, sd.times_grid, vde_power=sd.vde_power, coherence=sd.coherence, ip_band=band
        )
        pol.reveal_and_update(
            is_disrupt=is_d,
            peak_margin=peak_m,
            triggered=(idx_al is not None),
            ip_band=band,
            rank=step,
            shot_id=95000 + step,
            times=sd.times_grid,
            scores=risk.total_logit,
            X=sd.X,
            vde_power=sd.vde_power,
            coherence=sd.coherence,
            alarm_idx=idx_al,
            model_version=model.version,
        )
        upd = model.reveal_and_update(
            sd,
            is_disrupt=is_d,
            down_time=out["down_time"],
            risk_out=risk,
            alarm_idx=idx_al,
            shot_id=95000 + step,
            rank=step,
            ip_band=band,
            era="SYNTH3",
        )
        if upd["refit_happened"]:
            saw_telemetry = True
            assert upd["train_auc"] is not None and math.isfinite(upd["train_auc"])
            assert upd["oof_auc"] is not None and math.isfinite(upd["oof_auc"])
            assert upd["train_vs_oof_auc_gap"] is not None and math.isfinite(upd["train_vs_oof_auc_gap"])
            pol.recalibrate(model.make_oof_scorer(), model.version)
    assert saw_telemetry is True

    # Also verify device-agnostic onset estimator at 10 ms J-TEXT reverse-transfer deadline
    sd_j, out_j = _make_synth_shot(rng, shot_id=95999, is_disrupt=True, n_steps=100, onset_lead_ms=90.0)
    lead_10 = estimate_target_precursor_onset(
        sd_j.X, sd_j.times_grid, out_j["down_time"], causal_rce=model.causal_east_rce, deadline_ms=10.0
    )
    assert 15.0 <= lead_10 <= 450.0


def test_dropped_diagnostic_channels_graceful_degradation() -> None:
    """100% dropped Bt, CIII, and Mir channels must degrade cleanly with zero NaN/Inf or collapse."""
    from phys_sota.physics_features import FEATURE_NAMES

    drop_names = {
        "inv_qa_shift",
        "qa_log_ratio",
        "ciii_impurity_jump",
        "mir_amp_log",
        "mir_vv_burst",
        "mir_vv_std32",
    }
    drop_cols = [i for i, name in enumerate(FEATURE_NAMES) if name in drop_names]
    assert len(drop_cols) >= 4

    src_data = _make_jtext_dataset(seed=115, n_dis=10, n_nor=12)
    model = build_fast_slow_model(
        "phys_ebm",
        config=_fast_cfg("phys_ebm", refit_every_early=12, min_support_per_class=5),
    )
    model.fit_source(src_data)
    pol = make_threshold_policy(
        "T5_triple_oof_pid", ThresholdConfig(policy_name="T5_triple_oof_pid"), source_peaks=model.source_normal_peaks_
    )

    rng = np.random.default_rng(404)
    for step in range(14):
        is_d = (step % 2 == 0)
        sd, out = _make_synth_shot(rng, shot_id=97000 + step, is_disrupt=is_d, n_steps=70)
        # Simulate a target tokamak completely lacking Bt, CIII, and Mir diagnostics!
        X_drop = sd.X.copy()
        X_drop[:, drop_cols] = 0.0
        sd_drop = PhysicsShotData(
            times_grid=sd.times_grid,
            X=X_drop,
            vde_power=sd.vde_power,
            coherence=sd.coherence,
            fault_masks=np.zeros_like(sd.fault_masks),
            ip_init_A=sd.ip_init_A,
            ip_band=sd.ip_band,
        )
        lock = pol.lock(rank=step, ip_band=sd_drop.ip_band)
        assert math.isfinite(lock["tau_warn"]) and math.isfinite(lock["sigma_oof"])
        risk = model.score_shot(sd_drop, ip_band=sd_drop.ip_band, tau_watch=lock["tau_watch"])
        assert np.isfinite(risk.total_logit).all()
        assert np.isfinite(risk.pathway_contrib).all()
        _, idx_al, _, peak_m = pol.score_shot(
            risk.total_logit, sd_drop.times_grid, vde_power=sd_drop.vde_power, coherence=sd_drop.coherence, ip_band=sd_drop.ip_band
        )
        assert math.isfinite(peak_m)
        pol.reveal_and_update(
            is_disrupt=is_d,
            peak_margin=peak_m,
            triggered=(idx_al is not None),
            ip_band=sd_drop.ip_band,
            rank=step,
            shot_id=97000 + step,
            times=sd_drop.times_grid,
            scores=risk.total_logit,
            X=sd_drop.X,
            vde_power=sd_drop.vde_power,
            coherence=sd_drop.coherence,
            alarm_idx=idx_al,
            model_version=model.version,
        )
        upd = model.reveal_and_update(
            sd_drop,
            is_disrupt=is_d,
            down_time=out["down_time"],
            risk_out=risk,
            alarm_idx=idx_al,
            shot_id=97000 + step,
            rank=step,
            ip_band=sd_drop.ip_band,
            era="DROP3",
        )
        if upd["refit_happened"]:
            recal_n = pol.recalibrate(model.make_oof_scorer(), model.version)
            assert recal_n >= 5
            thr_post = pol.get_thresholds(ip_band=sd_drop.ip_band)
            assert math.isfinite(thr_post["tau_warn"]) and thr_post["sigma_oof"] >= pol.cfg.sigma_floor


# ---------------------------------------------------------------------------
# 10. T6 Smooth 3-Point Kernel OOF Conformal + Bounded Logit-Space PI (r6_sota)
# ---------------------------------------------------------------------------


def test_t6_no_s1_cusum_fp_and_s3_capped_fast_escape() -> None:
    """Verify T6 eliminates S1_cusum false alarms while retaining S1_WATCH intra-shot freeze,
    2-step hysteresis confirmation (`ewma=0.0`), and tail-capped S3 fast-escape (`<= tau_warn + 0.65*sigma`)."""
    src_peaks = np.linspace(0.2, 1.4, 50)
    cfg = ThresholdConfig(
        policy_name="T6_smooth_oof_logit_pid",
        alpha_target=0.16,
        t6_ewma_tau_ms=0.0,
        t6_delta_hyst=0.35,
        t6_d_warn=2,
        t6_margin_fast=2.0,
        t6_min_coh_emerg=0.0,
        t6_s3_peak_cap_sigma=0.65,
    )
    pol = make_threshold_policy("T6_smooth_oof_logit_pid", cfg, source_peaks=src_peaks)
    thr = pol.get_thresholds(ip_band="mid")
    tau_warn = thr["tau_warn"]
    tau_watch = thr["tau_watch"]
    sigma = thr["sigma_oof"]
    times = np.arange(80, dtype=np.float64) * 0.005

    # 1. Sustained watch-band hover strictly BELOW tau_warn must NEVER fire an S1_cusum FP!
    s_hover = np.full(80, tau_watch - 0.5)
    s_hover[10:70] = tau_warn - 0.05  # strictly in S1_WATCH for 60 steps (300ms)!
    al_t, al_i, states_h, pk_h = pol.score_shot(
        s_hover, times, vde_power=np.zeros(80), coherence=np.zeros(80)
    )
    assert al_i is None and al_t is None
    assert pol.last_diagnostics["trigger_branch"] == "none"
    assert pk_h < tau_warn
    assert np.all(states_h[10:70] == STATE_S1_WATCH), "S1_WATCH must still engage to freeze intra-shot fast weights!"

    # 2. Leaky hysteresis: hit -> dip in [tau_warn - 0.35, tau_warn) -> second hit confirms at S2_confirm!
    s_hyst = np.full(80, tau_watch - 0.5)
    s_hyst[20] = tau_warn + 0.15
    s_hyst[21] = tau_warn - 0.20  # holds counter inside delta_hyst=0.35 band
    s_hyst[22] = tau_warn + 0.15  # confirms on step 22!
    _, idx_hyst, _, pk_hyst = pol.score_shot(
        s_hyst, times, vde_power=np.zeros(80), coherence=np.zeros(80)
    )
    assert idx_hyst == 22
    assert pol.last_diagnostics["trigger_branch"] == "S2_confirm"
    assert pk_hyst >= tau_warn

    # 3. Single-step S3_emerg fires immediately even with coherence=0.0, AND peak_margin is capped!
    s_spike = np.full(80, tau_watch - 0.5)
    s_spike[30] = tau_warn + 6.0  # huge single-step spike!
    _, idx_s3, st_s3, pk_s3 = pol.score_shot(
        s_spike, times, vde_power=np.zeros(80), coherence=np.zeros(80)
    )
    assert idx_s3 == 30
    assert st_s3[30] == STATE_S3_EMERGENCY
    assert pol.last_diagnostics["trigger_branch"] == "S3_emerg"
    assert tau_warn <= pk_s3 <= tau_warn + cfg.t6_s3_peak_cap_sigma * sigma + 1e-9

    # 4. Single-step S3_vde fast-escape also fires immediately & stays tail-capped!
    s_vde = np.full(80, tau_watch - 0.5)
    s_vde[25] = tau_warn + cfg.t6_margin_fast - 0.25 * sigma
    vde_arr = np.zeros(80)
    vde_arr[25] = 4.0
    _, idx_vde, st_vde, pk_vde = pol.score_shot(
        s_vde, times, vde_power=vde_arr, coherence=np.zeros(80)
    )
    assert idx_vde == 25
    assert st_vde[25] == STATE_S3_EMERGENCY
    assert pol.last_diagnostics["trigger_branch"] == "S3_vde"
    assert tau_warn <= pk_vde <= tau_warn + cfg.t6_s3_peak_cap_sigma * sigma + 1e-9


def test_t6_non_refit_slew_clamp_and_unrestricted_recalibrate_snap() -> None:
    """Verify T6 clamps non-refit single-shot threshold jumps to <= t6_max_step_dthr (0.25)
    even after extreme FP bursts, while snapping unrestrictedly right after `recalibrate()`."""
    rng = np.random.default_rng(606)
    src_peaks = np.linspace(-0.2, 1.2, 40)
    cfg = ThresholdConfig(
        policy_name="T6_smooth_oof_logit_pid",
        alpha_target=0.16,
        t6_max_step_dthr=0.25,
    )
    pol = make_threshold_policy("T6_smooth_oof_logit_pid", cfg, source_peaks=src_peaks)
    times = np.arange(30, dtype=np.float64) * 0.005

    # Feed 25 normal shots with alternating extreme FPs (+6.0) and calm TNs (-1.0)
    prev_thr: float | None = None
    for rank in range(25):
        # Verify lock() is pure / idempotent when called repeatedly before reveal
        t1 = pol.lock(rank=rank, ip_band="mid")["tau_warn"]
        t2 = pol.lock(rank=rank, ip_band="mid")["tau_warn"]
        assert t1 == pytest.approx(t2, abs=1e-12)
        if prev_thr is not None:
            assert abs(t1 - prev_thr) <= cfg.t6_max_step_dthr + 1e-9, (
                f"Non-refit slew violated at rank={rank}: |{t1:.4f} - {prev_thr:.4f}| > {cfg.t6_max_step_dthr}"
            )
        prev_thr = t1
        is_fp = (rank % 3 == 0)
        sc = np.full(30, 5.5 if is_fp else -0.8, dtype=np.float64)
        X_s = rng.normal(size=(30, N_FEATURES)).astype(np.float32)
        _, al_i, _, pk_m = pol.score_shot(sc, times, vde_power=np.zeros(30), coherence=np.zeros(30))
        pol.reveal_and_update(
            is_disrupt=False,
            peak_margin=pk_m,
            triggered=(al_i is not None),
            ip_band="mid",
            rank=rank,
            shot_id=80000 + rank,
            times=times,
            scores=sc,
            X=X_s,
            vde_power=np.zeros(30),
            coherence=np.zeros(30),
            alarm_idx=al_i,
            model_version=0,
        )

    assert prev_thr is not None
    # Simulate a +2.5-logit model scale shift via recalibrate() -> MUST snap unrestrictedly!
    shift_target = prev_thr + 2.5

    def _shifted_oof_scorer(X_all: np.ndarray, shot_ids=None, seg_slices=None) -> np.ndarray:
        return np.full(len(X_all), shift_target, dtype=np.float64)

    n_recal = pol.recalibrate(_shifted_oof_scorer, version=1)
    assert n_recal == 25
    thr_post_refit = pol.lock(rank=25, ip_band="mid")["tau_warn"]
    assert abs(thr_post_refit - prev_thr) > 1.0, (
        f"Expected unrestricted recalibrate snap (>1.0), got {prev_thr:.3f} -> {thr_post_refit:.3f}"
    )

    # Reveal shot 25 -> shot 26 MUST resume the <= 0.25 non-refit slew clamp!
    pol.reveal_and_update(
        is_disrupt=False,
        peak_margin=shift_target + 4.0,
        triggered=True,
        ip_band="mid",
        rank=25,
        shot_id=80025,
        times=times,
        scores=np.full(30, shift_target + 4.0),
        X=rng.normal(size=(30, N_FEATURES)).astype(np.float32),
        vde_power=np.zeros(30),
        coherence=np.zeros(30),
        model_version=1,
    )
    thr_after = pol.lock(rank=26, ip_band="mid")["tau_warn"]
    assert abs(thr_after - thr_post_refit) <= cfg.t6_max_step_dthr + 1e-9


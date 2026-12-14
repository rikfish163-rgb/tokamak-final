"""Unit and integration tests for zero-leakage Bidirectional Reverse-Transfer (`EAST -> J-TEXT`).

Verifies all 4 mandatory behavioral contracts plus end-to-end sealed-ledger parity:
  1. `fit_east_source_scales` strictly reads ONLY EAST train shots (0 J-TEXT shots, 0 EAST val)
     and hard-rejects any J-TEXT `ShotSignals` passed into scale fitting.
  2. Strict J-TEXT `>10 ms` exact `Decimal('0.010')` boundary (`10.0 ms` is NOT timely -> `"Late"`,
     `11.0 ms` IS timely -> `"Near"`, including IEEE-754 float-drift cases like `0.310 - 0.300`).
  3. Short J-TEXT shot (`G=60` steps = 300 ms) executes `>= 2` WM-TTT updates under
     `ttt_chunk_steps=12, ttt_update_every_n_chunks=1, ttt_max_updates=20` and restores Block-2
     parameters with `0.0` byte-exact error (`max_reset_err == 0.0`).
  4. `jtext_normal_rampdown_excl_ms=0.0` preserves 100% of EAST normal-shot timesteps during
     source preparation (never trimmed by J-TEXT's 120 ms rampdown rule).
  5. End-to-end mini-stream integration across `PhysTT-WM` (`M0`, `M1`, `M3`) and Tree SOTA
     baselines (`PhysTree_GBDT`, `DPRF_Rea2019`, `SCORAL_DART_Shen2026`), verifying SHA-256
     sealed ledgers (`0` forbidden keys), `Cold-50`/`Cold-100`/`TEST220` subsets, `TSS`, `pAUC10`,
     `TPR@5%`, and CLI argument parsing.
"""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from adaptive_transfer.data_io import RAW23, ShotOutcome, ShotSignals
from adaptive_transfer.protocol_eval import (
    classify_alarm,
    eligible_mask,
    write_sealed_ledger,
)
from phys_sota.models_fast_slow import _trim_jtext_normal_rampdown
from phys_sota.nature_bidirectional_east_to_jtext import (
    BASELINE_ARMS,
    SOURCE_DEADLINE_MS,
    SOURCE_DEVICE,
    TARGET_DEADLINE_DEC,
    TARGET_DEADLINE_MS,
    TARGET_DEVICE,
    ReversePhysTTWMEngine,
    ReverseTransferDataStore,
    SourceScaler65,
    aggregate_reverse_benchmark,
    build_arg_parser,
    build_reverse_tree_baseline,
    fit_east_source_scales,
    is_timely_jtext_exact,
    make_east_source_wm_config,
    make_jtext_target_wm_overrides,
    run_reverse_baseline_stream,
    split_east_chronological_80_20,
    stage_run_wm,
    stage_train_source,
    verify_sealed_ledger_jtext,
)
from phys_sota.phys_transformer_wm import (
    N_WM_CHANNELS,
    PhysTTWMModel,
    WorldModelIntraTTT,
    train_phystt_wm_source,
)
from phys_sota.physics_features import (
    DEFAULT_SOURCE_SCALES,
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
    get_tokamak_spec,
)
from phys_sota.physics_theorems import (
    MONOTONE_CONSTRAINTS_V5,
    N_FEATURES_V5,
    PhysV5ShotData,
)
from phys_sota.world_model_targets import WorldModelTargets

# ---------------------------------------------------------------------------
# Synthetic Fixtures (Zero Raw HDF5 I/O Required for Fast Deterministic Tests)
# ---------------------------------------------------------------------------


def _make_synthetic_raw_signal(
    device: str,
    shot_id: int,
    *,
    n_samples: int = 400,
    seed: int = 0,
) -> ShotSignals:
    rng = np.random.default_rng(seed + shot_id)
    times = 0.20 + np.arange(n_samples, dtype=np.float64) * 1e-3
    values = rng.normal(0.0, 0.2, size=(n_samples, len(RAW23))).astype(np.float32)
    ip_nom = 400_000.0 if device == "EAST" else 160_000.0
    bt_nom = 2.4 if device == "EAST" else 1.8
    idx = {name: i for i, name in enumerate(RAW23)}
    values[:, idx["ip"]] = (ip_nom + rng.normal(0.0, 2000.0, size=n_samples)).astype(np.float32)
    values[:, idx["Bt"]] = (bt_nom + rng.normal(0.0, 0.02, size=n_samples)).astype(np.float32)
    values[:, idx["v_loop"]] = (1.2 + rng.normal(0.0, 0.1, size=n_samples)).astype(np.float32)
    values[:, idx["ne_nG"]] = (0.45 + rng.normal(0.0, 0.03, size=n_samples)).astype(np.float32)
    values[:, idx["dx_a"]] = rng.normal(0.0, 0.4, size=n_samples).astype(np.float32)
    values[:, idx["dy_a"]] = rng.normal(0.0, 0.4, size=n_samples).astype(np.float32)
    values[:, idx["CIII"]] = (0.8 + rng.normal(0.0, 0.1, size=n_samples)).astype(np.float32)
    values[:, idx["Mir_avg_amp"]] = (2.0 + np.abs(rng.normal(0.0, 0.3, size=n_samples))).astype(np.float32)
    values[:, idx["Mir_avg_fre"]] = (3.0 + np.abs(rng.normal(0.0, 0.2, size=n_samples))).astype(np.float32)
    values[:, idx["xuv_var"]] = (0.5 + np.abs(rng.normal(0.0, 0.1, size=n_samples))).astype(np.float32)
    values[:, idx["sxr_mean"]] = (1.5 + np.abs(rng.normal(0.0, 0.1, size=n_samples))).astype(np.float32)
    values[:, idx["qa_proxy"]] = (3.8 + rng.normal(0.0, 0.1, size=n_samples)).astype(np.float32)
    available = np.ones((n_samples, len(RAW23)), dtype=bool)
    masks = {
        "bt_valid": np.ones(n_samples, dtype=bool),
        "ciii_valid": np.ones(n_samples, dtype=bool),
        "mir_active": np.ones(n_samples, dtype=bool),
        "xuv_ratio_raw_valid": np.ones(n_samples, dtype=bool),
    }
    return ShotSignals(
        device=device,
        shot=int(shot_id),
        times=times,
        values=values,
        available=available,
        masks=masks,
        ip_A=values[:, idx["ip"]].astype(np.float64),
        rate=1000.0,
        start_time=float(times[0]),
        meta={},
    )


def _make_synthetic_phys65_wm_shot(
    rng: np.random.Generator,
    *,
    device: str,
    shot_id: int,
    n_steps: int,
    is_disrupt: bool,
    horizon_ms: int = 20,
    stride: int = 5,
    start_time: float = 0.20,
    ip_band: str = "mid",
) -> tuple[PhysV5ShotData, WorldModelTargets, ShotOutcome]:
    dt_sec = float(stride) * 1e-3
    times = start_time + np.arange(n_steps, dtype=np.float64) * dt_sec
    X = rng.normal(0.0, 0.22, size=(n_steps, N_FEATURES_V5)).astype(np.float32)
    mono = np.asarray(MONOTONE_CONSTRAINTS_V5, dtype=np.float32)
    X[:, mono > 0] = np.abs(X[:, mono > 0]) * 0.25

    d_steps = max(1, (int(horizon_ms) + int(stride) - 1) // int(stride))
    dx_obs = rng.normal(0.0, 0.18, size=(n_steps, N_WM_CHANNELS)).astype(np.float32)
    valid_obs = np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32)
    valid_obs[:d_steps, :] = 0.0
    dx_obs[:d_steps, :] = 0.0

    dx_fut = rng.normal(0.0, 0.18, size=(n_steps, N_WM_CHANNELS)).astype(np.float32)
    valid_fut = np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32)
    if n_steps > d_steps:
        valid_fut[-d_steps:, :] = 0.0
        dx_fut[-d_steps:, :] = 0.0

    down_time: float | None = None
    if is_disrupt:
        ramp_len = min(24, max(8, n_steps // 3))
        ramp = np.linspace(0.0, 3.4, ramp_len, dtype=np.float32)
        for j, m in enumerate(MONOTONE_CONSTRAINTS_V5):
            if m == 1:
                X[-ramp_len:, j] += ramp * (0.8 + 0.2 * rng.random())
            elif m == -1:
                X[-ramp_len:, j] -= ramp * (0.8 + 0.2 * rng.random())
        dx_obs[-ramp_len:, :] += (ramp[:, None] * 1.1).astype(np.float32)
        dx_fut[-ramp_len:, :] += (ramp[:, None] * 1.1).astype(np.float32)
        dx_fut[-d_steps:, :] = 0.0
        down_time = float(times[-1] + (0.035 if device == SOURCE_DEVICE else 0.015))

    sd = PhysV5ShotData(
        times_grid=times,
        X=X,
        vde_power=np.maximum(X[:, IDX_FEAT_VDE_POWER], 0.0).astype(np.float32),
        coherence=np.clip(np.abs(X[:, IDX_FEAT_COHERENCE]), 0.0, 4.0).astype(np.float32),
        fault_masks=np.ones((n_steps, 3), dtype=np.float32),
        ip_init_A=400_000.0 if device == SOURCE_DEVICE else 160_000.0,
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
    out = ShotOutcome(
        device=device,
        shot=int(shot_id),
        is_disrupt=bool(is_disrupt),
        down_time=down_time,
        adv_time_ms=None,
    )
    return sd, wt, out


@pytest.fixture(scope="module")
def synthetic_store_and_source() -> tuple[ReverseTransferDataStore, PhysTTWMModel]:
    rng = np.random.default_rng(2026)
    east_train_ids = list(range(60000, 60016))  # 16 EAST train shots
    east_val_ids = list(range(70000, 70008))    # 8 EAST val shots
    jtext_all_ids = list(range(1050000, 1050024))  # 24 J-TEXT chronological shots
    jtext_test220_ids = jtext_all_ids[-8:]

    east_phys: dict[int, PhysV5ShotData] = {}
    east_wm: dict[int, WorldModelTargets] = {}
    east_outcomes: dict[int, ShotOutcome] = {}
    for i, sid in enumerate(east_train_ids + east_val_ids):
        sd, wt, oc = _make_synthetic_phys65_wm_shot(
            rng,
            device=SOURCE_DEVICE,
            shot_id=sid,
            n_steps=96,
            is_disrupt=(i % 3 == 0),
            horizon_ms=20,
            stride=5,
        )
        east_phys[sid] = sd
        east_wm[sid] = wt
        east_outcomes[sid] = oc

    jtext_phys: dict[int, PhysV5ShotData] = {}
    jtext_wm: dict[int, WorldModelTargets] = {}
    jtext_outcomes: dict[int, ShotOutcome] = {}
    for i, sid in enumerate(jtext_all_ids):
        sd, wt, oc = _make_synthetic_phys65_wm_shot(
            rng,
            device=TARGET_DEVICE,
            shot_id=sid,
            n_steps=60,  # Short J-TEXT pulse (300 ms)
            is_disrupt=(i % 3 == 0),
            horizon_ms=20,
            stride=5,
        )
        jtext_phys[sid] = sd
        jtext_wm[sid] = wt
        jtext_outcomes[sid] = oc

    store = ReverseTransferDataStore(
        east_scales=DEFAULT_SOURCE_SCALES,
        east_train_ids=east_train_ids,
        east_val_ids=east_val_ids,
        jtext_all_ids=jtext_all_ids,
        jtext_test220_ids=jtext_test220_ids,
        east_phys=east_phys,
        jtext_phys=jtext_phys,
        east_wm=east_wm,
        jtext_wm=jtext_wm,
        east_outcomes=east_outcomes,
        jtext_outcomes=jtext_outcomes,
        horizon_ms=20,
        stride=5,
    )

    cfg = make_east_source_wm_config(
        horizon_ms=20,
        stride=5,
        seed=137,
        device="cpu",
        overrides={
            "pretrain_epochs": 2,
            "pretrain_batch_size": 32,
            "pretrain_max_windows": 256,
            "meta_episode_len": 48,
            "meta_episodes_per_batch": 6,
        },
    )
    train_pairs = [(east_phys[s], east_outcomes[s]) for s in east_train_ids]
    val_pairs = [(east_phys[s], east_outcomes[s]) for s in east_val_ids]
    model, summary = train_phystt_wm_source(
        train_pairs,
        config=cfg,
        horizon_ms=20,
        stride=5,
        val_shots=val_pairs,
        wm_targets_by_shot={s: east_wm[s] for s in east_train_ids},
        val_wm_targets_by_shot={s: east_wm[s] for s in east_val_ids},
        source_spec=get_tokamak_spec(SOURCE_DEVICE),
    )
    assert summary["n_source_shots"] == len(east_train_ids)
    return store, model


# ---------------------------------------------------------------------------
# Test 1: Zero J-TEXT Peeking in EAST Source Scales & Chronological 80/20 Split
# ---------------------------------------------------------------------------


def test_fit_east_source_scales_never_reads_jtext_and_rejects_jtext_signals() -> None:
    s2_fake = list(range(40000, 42593))  # 2,593 shots
    east_train, east_val = split_east_chronological_80_20(s2_fake)
    assert len(east_train) == 2074
    assert len(east_val) == 519
    assert max(east_train) < min(east_val)
    assert set(east_train).isdisjoint(set(east_val))

    accessed: list[tuple[str, int]] = []
    sample_east_train = east_train[:5]

    def _recording_loader(dev: str, sid: int) -> ShotSignals:
        accessed.append((dev, int(sid)))
        return _make_synthetic_raw_signal(dev, int(sid), n_samples=350, seed=11)

    scales = fit_east_source_scales(sample_east_train, stride=5, signal_loader=_recording_loader)
    assert scales.source_device == SOURCE_DEVICE
    assert scales.n_shots == len(sample_east_train)
    assert all(dev == SOURCE_DEVICE for dev, _ in accessed)
    assert [sid for _, sid in accessed] == sample_east_train
    assert not any(dev == TARGET_DEVICE for dev, _ in accessed)
    assert not any(sid in set(east_val) for _, sid in accessed)

    # Negative case: smuggling a J-TEXT ShotSignals must immediately fail with ValueError
    def _leaking_loader(_dev: str, sid: int) -> ShotSignals:
        return _make_synthetic_raw_signal(TARGET_DEVICE, int(sid), n_samples=350, seed=19)

    with pytest.raises(ValueError, match="Zero-leakage|refuses non-EAST"):
        fit_east_source_scales([1050001], stride=5, signal_loader=_leaking_loader)


# ---------------------------------------------------------------------------
# Test 2: Exact Decimal('0.010') Strict `>10 ms` Boundary
# ---------------------------------------------------------------------------


def test_jtext_exact_decimal_10ms_strict_boundary() -> None:
    assert TARGET_DEADLINE_MS == 10.0
    assert TARGET_DEADLINE_DEC == Decimal("0.010")

    # Exact 10.0 ms lead is NOT timely (strict `>`)
    assert is_timely_jtext_exact(0.500, 0.510, deadline_ms=10.0) is False
    kind_10, lead_10 = classify_alarm(0.500, 0.510, deadline_ms=10.0)
    assert kind_10 == "Late"
    assert lead_10 == pytest.approx(10.0, abs=1e-9)

    # Exact 11.0 ms lead IS timely
    assert is_timely_jtext_exact(0.499, 0.510, deadline_ms=10.0) is True
    kind_11, lead_11 = classify_alarm(0.499, 0.510, deadline_ms=10.0)
    assert kind_11 == "Near"
    assert lead_11 == pytest.approx(11.0, abs=1e-9)

    # IEEE-754 float-drift trap: in binary float, 0.310 - 0.300 == 0.010000000000000009 > 0.010!
    # Exact Decimal('0.310') - Decimal('0.300') == Decimal('0.010'), NOT strictly > Decimal('0.010').
    assert (0.310 - 0.300) > 0.010
    assert is_timely_jtext_exact(0.300, 0.310, deadline_ms=10.0) is False
    kind_trap, lead_trap = classify_alarm(0.300, 0.310, deadline_ms=10.0)
    assert kind_trap == "Late"
    assert lead_trap == pytest.approx(10.0, abs=1e-9)

    assert is_timely_jtext_exact(0.299, 0.310, deadline_ms=10.0) is True
    kind_ok, lead_ok = classify_alarm(0.299, 0.310, deadline_ms=10.0)
    assert kind_ok == "Near"
    assert lead_ok == pytest.approx(11.0, abs=1e-9)

    # eligible_mask must strictly exclude t=0.300 and include t=0.295 / t=0.299
    grid = np.array([0.290, 0.295, 0.299, 0.300, 0.305, 0.310], dtype=np.float64)
    mask = eligible_mask(grid, down_time=0.310, deadline_ms=10.0)
    assert mask.tolist() == [True, True, True, False, False, False]


# ---------------------------------------------------------------------------
# Test 3: Short J-TEXT Shot (`G=60`) Runs >= 2 WM-TTT Updates & `0.0` Reset Error
# ---------------------------------------------------------------------------


def test_short_jtext_shot_g60_wm_ttt_updates_and_exact_zero_reset(
    synthetic_store_and_source: tuple[ReverseTransferDataStore, PhysTTWMModel],
) -> None:
    store, source_model = synthetic_store_and_source
    jt_spec = get_tokamak_spec(TARGET_DEVICE)
    ov = make_jtext_target_wm_overrides(horizon_ms=20, stride=5, seed=137, device="cpu")
    assert ov["ttt_chunk_steps"] == 12
    assert ov["ttt_update_every_n_chunks"] == 1
    assert ov["ttt_max_updates"] == 20
    assert ov["deadline_ms"] == 10.0

    # Pick a G=60 synthetic J-TEXT shot
    sid = store.jtext_all_ids[1]  # normal shot (G=60)
    sd = store.jtext_phys[sid]
    wt = store.jtext_wm[sid]
    assert len(sd.times_grid) == 60

    # M1_intra_wm_ttt_only must execute >= 2 WM-TTT updates and restore byte-exact 0.0
    m1 = source_model.clone_fresh_for_stream(
        ablation_mode="M1_intra_wm_ttt_only",
        device_spec=jt_spec,
        config_overrides=ov,
    )
    fp_before = m1.frozen_backbone_fingerprint()
    params_before = {n: p.detach().clone() for n, p in m1.net.named_parameters()}
    ttt_before = [p.detach().clone() for p in WorldModelIntraTTT.select_ttt_params(m1.net)]

    ro_m1 = m1.score_shot(sd, wm_targets=wt)
    ft_m1 = ro_m1.fast_state_trace
    assert ft_m1["wm_ttt_n_steps"] >= 2
    assert ft_m1["wm_ttt_n_params_updated"] >= 65_000
    assert ft_m1["wm_ttt_delta_l2_norm"] > 0.0
    assert ft_m1["started_neutral"] is True
    assert ft_m1["reset_at_end"] is True

    # Byte-exact 0.0 reset across ALL parameters and specifically Block-2 TTT params
    max_all_err = max(
        float((p.detach() - params_before[n]).abs().max().item())
        for n, p in m1.net.named_parameters()
    )
    max_ttt_err = max(
        float((p.detach() - snap).abs().max().item())
        for p, snap in zip(WorldModelIntraTTT.select_ttt_params(m1.net), ttt_before)
    )
    assert max_all_err == 0.0
    assert max_ttt_err == 0.0
    assert m1.frozen_backbone_fingerprint() == fp_before

    # Control: M0_frozen must execute 0 WM-TTT updates and 0.0 intra_wm_ttt
    m0 = source_model.clone_fresh_for_stream(
        ablation_mode="M0_frozen",
        device_spec=jt_spec,
        config_overrides=ov,
    )
    ro_m0 = m0.score_shot(sd, wm_targets=wt)
    assert ro_m0.fast_state_trace["wm_ttt_n_steps"] == 0
    assert ro_m0.fast_state_trace["wm_ttt_n_params_updated"] == 0
    assert float(np.max(np.abs(ro_m0.intra_wm_ttt))) == 0.0


# ---------------------------------------------------------------------------
# Test 4: `jtext_normal_rampdown_excl_ms=0.0` Preserves Full EAST Normal Shots
# ---------------------------------------------------------------------------


def test_east_source_config_preserves_full_normal_shots_without_rampdown_trim() -> None:
    cfg = make_east_source_wm_config(horizon_ms=20, stride=5, seed=137, device="cpu")
    assert cfg.jtext_normal_rampdown_excl_ms == 0.0
    assert cfg.deadline_ms == SOURCE_DEADLINE_MS == 30.0
    assert cfg.horizon_ms == 20
    assert cfg.stride == 5

    # Construct a 200-step (1,000 ms) EAST safe shot
    n_steps = 200
    times = 0.500 + np.arange(n_steps, dtype=np.float64) * 0.005
    X = np.ones((n_steps, N_FEATURES_V5), dtype=np.float32)

    # With EAST config (excl_ms=0.0), 100% of timesteps are preserved
    X_keep, t_keep = _trim_jtext_normal_rampdown(X, times, cfg.jtext_normal_rampdown_excl_ms)
    assert len(X_keep) == n_steps
    assert float(t_keep[-1]) == pytest.approx(float(times[-1]), abs=1e-12)

    # Contrast with J-TEXT's default 120 ms exclusion rule: trims 24 steps (120 ms) off the tail
    X_trim, t_trim = _trim_jtext_normal_rampdown(X, times, 120.0)
    assert len(X_trim) < n_steps
    assert float(t_trim[-1]) <= float(times[-1]) - 0.120 + 1e-9

    # End-to-end check inside `PhysTTWMModel.fit_source`: a salient feature ONLY in the final
    # 50 ms of an EAST normal shot must survive into `memory.source_bank` when excl_ms=0.0
    rng = np.random.default_rng(77)
    train_items: list[tuple[PhysV5ShotData, WorldModelTargets, ShotOutcome]] = []
    for i in range(10):
        sd, wt, oc = _make_synthetic_phys65_wm_shot(
            rng,
            device=SOURCE_DEVICE,
            shot_id=90000 + i,
            n_steps=80,
            is_disrupt=(i < 4),
            horizon_ms=20,
            stride=5,
        )
        if not oc.is_disrupt:
            # Plant a distinct tail marker ONLY in the last 10 steps (last 50 ms < 120 ms)
            sd.X[-10:, 0] = 9.5
        train_items.append((sd, wt, oc))

    east_cfg = make_east_source_wm_config(
        horizon_ms=20,
        stride=5,
        seed=77,
        device="cpu",
        overrides={
            "pretrain_epochs": 1,
            "pretrain_batch_size": 32,
            "pretrain_max_windows": 128,
            "meta_episode_len": 40,
            "meta_episodes_per_batch": 4,
        },
    )
    model, _ = train_phystt_wm_source(
        [(sd, oc) for sd, _, oc in train_items],
        config=east_cfg,
        horizon_ms=20,
        stride=5,
        wm_targets_by_shot={oc.shot: wt for _, wt, oc in train_items},
        source_spec=get_tokamak_spec(SOURCE_DEVICE),
    )
    normal_bank = [r for r in model.memory.source_bank if not r.is_disrupt]
    assert len(normal_bank) > 0
    # Because excl_ms=0.0 preserved the final 50 ms, cand_neg_wins (top-excursion bank) sees 9.5!
    max_tail_seen = max(float(np.max(r.X_cand_wins[:, -1, 0])) for r in normal_bank if r.X_cand_wins is not None)
    assert max_tail_seen == pytest.approx(9.5, abs=1e-4)


# ---------------------------------------------------------------------------
# Test 5: End-to-End Sealed Ledgers, All Arms, Cohorts, Metrics & CLI
# ---------------------------------------------------------------------------


def test_end_to_end_wm_and_tree_baselines_sealed_ledgers_and_metrics(
    synthetic_store_and_source: tuple[ReverseTransferDataStore, PhysTTWMModel],
    tmp_path: Path,
) -> None:
    store, source_model = synthetic_store_and_source
    results_dir = tmp_path / "results"

    # 1. Run PhysTT-WM M0, M1, and M3 through stage_run_wm & ReversePhysTTWMEngine
    m3_eng = ReversePhysTTWMEngine(
        source_model,
        store,
        ablation_mode="M3_full_wm_dual",
        horizon_ms=20,
        stride=5,
        seed=137,
        device="cpu",
        extra_model_overrides={
            "min_support_per_class": 3,
            "refit_every_early": 8,
            "triview_epochs": 2,
            "refit_epochs": 2,
            "refit_epochs_max": 2,
            "shot_mil_cold_epochs": 2,
            "shot_mil_oof_epochs": 2,
            "shot_mil_ens_epochs": 2,
        },
    )
    m3_res = m3_eng.run_stream(
        ledger_dir=results_dir / "ledgers" / "PhysTT-WM_M3_full_wm_dual",
        verify_raw_hdf5=False,
        progress_every=0,
    )
    assert m3_res["ledger"]["verified"] is True
    assert m3_res["ledger"]["zero_forbidden_keys"] is True
    assert m3_res["ledger"]["exact_decimal_verified"] is True
    assert m3_res["runtime"]["max_reset_err"] == 0.0
    assert m3_res["runtime"]["wm_ttt_n_steps_mean"] >= 2.0
    assert m3_res["runtime"]["frozen_backbone_immutable"] is True
    assert (results_dir / "ledgers" / "PhysTT-WM_M3_full_wm_dual" / "JTEXT_1733_issued.jsonl.gz").exists()
    assert (results_dir / "ledgers" / "PhysTT-WM_M3_full_wm_dual" / "JTEXT_1733_scored.jsonl.gz").exists()
    assert (results_dir / "ledgers" / "PhysTT-WM_M3_full_wm_dual" / "JTEXT_1733_wm_diag.json").exists()
    assert (results_dir / "ledgers" / "PhysTT-WM_M3_full_wm_dual" / "JTEXT_1733_runtime.json").exists()

    # Check M0 & M1 via stage_run_wm
    wm_out = stage_run_wm(
        modes=("M0_frozen", "M1_intra_wm_ttt_only"),
        results_dir=results_dir,
        horizon_ms=20,
        stride=5,
        seed=137,
        device="cpu",
        verify_raw_hdf5=False,
        progress_every=0,
        store=store,
        source_model=source_model,
    )
    assert set(wm_out.keys()) == {"PhysTT-WM_M0_frozen", "PhysTT-WM_M1_intra_wm_ttt_only"}
    assert wm_out["PhysTT-WM_M0_frozen"]["runtime"]["wm_ttt_n_params_updated_max"] == 0
    assert wm_out["PhysTT-WM_M1_intra_wm_ttt_only"]["runtime"]["wm_ttt_n_steps_mean"] >= 2.0
    assert wm_out["PhysTT-WM_M1_intra_wm_ttt_only"]["runtime"]["max_reset_err"] == 0.0

    # 2. Run all 3 Tree SOTA baselines on the exact same EAST-scaled phys65 stream & T6 PID
    east_train = [(store.east_phys[s], store.east_outcomes[s]) for s in store.east_train_ids]
    east_val = [(store.east_phys[s], store.east_outcomes[s]) for s in store.east_val_ids]
    scaler = SourceScaler65().fit(np.concatenate([sd.X[:, :N_FEATURES_V5] for sd, _ in east_train], axis=0))

    for arm in BASELINE_ARMS:
        adapter = build_reverse_tree_baseline(
            arm, east_train, east_val, scaler, seed=137, n_jobs=2, n_estimators=20
        )
        res = run_reverse_baseline_stream(
            adapter,
            store,
            ledger_dir=results_dir / "ledgers" / arm,
            verify_raw_hdf5=False,
            progress_every=0,
        )
        assert res["ledger"]["verified"] is True
        assert res["ledger"]["zero_forbidden_keys"] is True
        assert res["ledger"]["exact_decimal_verified"] is True
        for subset_k in ("full_1733", "cold_50", "cold_100", "test220"):
            sub = res["metrics"][subset_k]
            assert {"op_tpr", "fpr", "tss", "auroc", "pauc10", "tpr_at_5pct", "med_lead_ms"} <= set(sub.keys())
            if sub["op_tpr"] is not None and sub["fpr"] is not None:
                assert sub["tss"] == pytest.approx(sub["op_tpr"] - sub["fpr"], abs=1e-12)
        assert res["metrics"]["test220"]["n_shots"] == len(store.jtext_test220_ids)

    # 3. Verify aggregator + Markdown report generation
    summary = aggregate_reverse_benchmark(results_dir)
    assert summary["all_verified"] is True
    assert (results_dir / "reverse_east_to_jtext_summary.json").exists()
    assert (results_dir / "REVERSE_EAST_TO_JTEXT_REPORT.md").exists()

    # 4. Verify CLI argument parser supports every required stage, modes, and device
    parser = build_arg_parser()
    for st in ("cache", "train_source", "run_wm", "run_baselines", "all"):
        ns = parser.parse_args(["--stage", st, "--modes", "M0_frozen,M1_intra_wm_ttt_only", "--device", "cpu"])
        assert ns.stage == st
        assert ns.device == "cpu"
        assert ns.horizon_ms == 20
        assert ns.stride == 5


# ---------------------------------------------------------------------------
# Test 6: Sealed-Ledger Negative Gates & EAST-Only Stage-2 Checkpoint Metadata
# ---------------------------------------------------------------------------


def test_sealed_ledger_rejects_forbidden_keys_and_10ms_tampering(
    synthetic_store_and_source: tuple[ReverseTransferDataStore, PhysTTWMModel],
    tmp_path: Path,
) -> None:
    store, _ = synthetic_store_and_source

    # 1. Forbidden pre-reveal key inside issued.jsonl.gz must raise AssertionError
    bad_iss = [{"rank": 1, "shot": 1050001, "alarm_time": 0.499, "is_disrupt": True}]
    bad_sco = [{"rank": 1, "shot": 1050001, "is_disrupt": True, "down_time": 0.510, "alarm_time": 0.499, "outcome_kind": "Near", "lead_ms": 11.0}]
    stem_forb = tmp_path / "forb"
    write_sealed_ledger(stem_forb, bad_iss, bad_sco)
    with pytest.raises(AssertionError, match="forbidden keys"):
        verify_sealed_ledger_jtext(
            tmp_path / "forb_issued.jsonl.gz",
            tmp_path / "forb_scored.jsonl.gz",
            verify_against_raw_hdf5=False,
        )

    # 2. Tampering a 10.0 ms lead (0.310 - 0.300) into "Near" must fail exact Decimal('0.010') check
    tamp_iss = [{"rank": 1, "shot": 1050002, "alarm_time": 0.300}]
    tamp_sco = [{"rank": 1, "shot": 1050002, "is_disrupt": True, "down_time": 0.310, "alarm_time": 0.300, "outcome_kind": "Near", "lead_ms": 10.0}]
    stem_tamp = tmp_path / "tamp"
    write_sealed_ledger(stem_tamp, tamp_iss, tamp_sco)
    with pytest.raises(ValueError, match="Exact Decimal"):
        verify_sealed_ledger_jtext(
            tmp_path / "tamp_issued.jsonl.gz",
            tmp_path / "tamp_scored.jsonl.gz",
            verify_against_raw_hdf5=False,
        )

    # 3. stage_train_source persists checkpoint + EAST-only val metadata with 0 J-TEXT shots seen
    res_dir = tmp_path / "src_stage"
    _, meta, ckpt_path = stage_train_source(
        results_dir=res_dir,
        horizon_ms=20,
        stride=5,
        seed=137,
        device="cpu",
        model_overrides={
            "pretrain_epochs": 1,
            "pretrain_batch_size": 32,
            "pretrain_max_windows": 128,
            "meta_episode_len": 40,
            "meta_episodes_per_batch": 4,
        },
        store=store,
    )
    assert ckpt_path.exists()
    assert meta["n_jtext_shots_seen"] == 0
    assert meta["jtext_normal_rampdown_excl_ms"] == 0.0
    assert meta["source_deadline_ms"] == SOURCE_DEADLINE_MS


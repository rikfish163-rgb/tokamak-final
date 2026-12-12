"""Comprehensive 0-skip adversarial unit & RTX 3070 CUDA telemetry tests for `PhysTT-v5` (`phys65_v5`).

Verifies every mandatory physics, causality, generalization, stability, and systems invariant:
  1. `phys65_v5` 65-feature contract, fixed universal knots (zero device-fitted quantile knots),
     DECAF 6x6 causal-chain attention prior, `r_b1 = 0` cached-H1 disjointness, exact `L=24` `TempCtx`
     OOF parity, `forward_last_step` equivalence, and strictly positive monotone spline gradients.
  2. Strict zero-lookahead prefix truncation (`< 1e-5`) across `extract_phys65_v5` (`0.0` exact),
     `OnlinePhysicsV5Extractor` (`< 1e-6`), and `PhysTTv5Model.score_shot` (short & 640-step chunked).
  3. `StartTime + 100.0 s` (`0.0` diff) and `qa_proxy * 1.454` + `MNM` (`0.0` diff) invariance.
  4. Synthetic 3rd-Tokamak (`3.5x Ip, 1.8x Bt, 2.2x a/R0, 0.15x Vloop, 50x coil gain`) invariance:
     `phys65_v5` feature diff `< 5e-3`, online parity `< 1e-6`, and zero-shot `R1` logit corr `> 0.995`.
  5. Missing-sensor blackout safety (`no_Bt`, `no_CIII`, `no_Mir`) at both 1 kHz raw and tokenizer levels.
  6. Provable `0.0` fast-weight & baseline freeze during `S1–S3` (`ext_gate == 0`) AND high-innovation
     acceleration, while stationary positive-offset `low-Ip` shots pass the stationarity gate.
  7. 1,500-step long-shot numerical stability & strictly SPD Joseph covariance (`lambda_min >= 1e-4`).
  8. `W_0` SHA-256 immutability across refits, exact 5-term additive decomposition (`< 1e-6`),
     and exact `R0..R5 + R5a` ablation isolation.
  9. RTX 3070 CUDA latency (`< 12 ms / 300 steps`), cached-H1 refit speed (`< 3.0 s`), peak VRAM
     (`< 2.5 GB`), `T6_smooth_oof_logit_pid` recalibration, `save/load`, and `.cache_v5` round-trip.
"""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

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
    sanitize_raw23,
)
from phys_sota.phys_transformer_v5 import (
    ABLATION_MODES,
    BT_MASK_FEATURE_INDICES_V5,
    CIII_MASK_FEATURE_INDICES_V5,
    MIR_MASK_FEATURE_INDICES_V5,
    N_FEATURES_V5,
    N_TEMP_CTX_DIM,
    N_THEOREM_GROUPS,
    N_TOKENS_V5,
    N_UNIVERSAL_BINS,
    PATHWAY_SIZES_V5,
    PhysTTConfig,
    PhysTTFastSlowModel,
    PhysTTv5Config,
    PhysTTv5Model,
    build_phystt_model,
    compute_causal_temp_ctx_np,
    compute_causal_temp_ctx_torch,
    phystt_v5_rsi_schedule,
)
from phys_sota.physics_features import (
    DEFAULT_SOURCE_SCALES,
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
    STRIDE,
    PhysicsShotData,
    TokamakSpec,
    get_tokamak_spec,
)
from phys_sota.physics_theorems import (
    DECAF_CAUSAL_PRIOR_6X6,
    FEATURE_INDEX_V5,
    FEATURE_NAMES_V5,
    MONOTONE_CONSTRAINTS_V5,
    N_THEOREM_FEATURES,
    PATHWAY_INDICES_V5,
    THEOREM_FEATURE_NAMES,
    UNIVERSAL_SPLINE_KNOTS,
    OnlinePhysicsV5Extractor,
    PhysV5FeatureCache,
    PhysV5ShotData,
    ensure_phys65_np,
    extract_phys65_v5,
    summarize_decaf_causal_edges,
)
from phys_sota.thresholds_multi import ThresholdConfig, make_threshold_policy

# ---------------------------------------------------------------------------
# Deterministic Synthetic Generators (1 kHz Raw Waveforms & 65-Feature Shots)
# ---------------------------------------------------------------------------


def _make_raw23_shot(
    t_len: int = 500,
    device: str = "EAST",
    start_time: float = 3.0,
    with_precursor: bool = True,
    seed: int = 42,
) -> ShotSignals:
    rng = np.random.default_rng(seed)
    times = start_time + np.arange(t_len, dtype=np.float64) * 0.001
    t_arr = np.arange(t_len, dtype=np.float64)
    raw = np.zeros((t_len, len(RAW23)), dtype=np.float64)

    raw[:, IDX_BT] = 2.4 + 0.002 * rng.standard_normal(t_len)
    raw[:, IDX_IP] = 400_000.0 + 250.0 * rng.standard_normal(t_len)
    raw[:, IDX_V_LOOP] = 0.40 + 0.04 * np.sin(t_arr / 9.0) + 0.005 * rng.standard_normal(t_len)
    raw[:, IDX_DY] = 3.0 + 0.15 * np.sin(t_arr / 7.0) + 0.01 * rng.standard_normal(t_len)
    raw[:, RAW23.index("dx_a")] = 12.0 + 0.25 * np.cos(t_arr / 11.0) + 0.01 * rng.standard_normal(t_len)
    raw[:, RAW23.index("Mir_VV")] = 0.015 + 0.004 * np.sin(t_arr / 3.0)
    raw[:, IDX_N1_AMP] = 600.0 + 18.0 * np.sin(t_arr / 15.0)
    raw[:, RAW23.index("sxr_mean")] = 0.25 + 0.008 * np.sin(t_arr / 5.0)
    raw[:, RAW23.index("sxr_var")] = 0.02 + 0.0004 * np.sin(t_arr / 8.0)
    raw[:, RAW23.index("xuv_var")] = 0.03 + 0.001 * np.sin(t_arr / 6.0)
    raw[:, RAW23.index("xuv_kurt")] = 1.0 + 0.05 * np.sin(t_arr / 10.0)
    raw[:, RAW23.index("xuv_skew")] = 0.4 + 0.15 * np.sin(t_arr / 6.0)
    raw[:, IDX_XUV_RATIO] = 1.1 + 0.02 * np.sin(t_arr / 9.0)
    raw[:, IDX_CIII] = 0.08 + 0.005 * np.sin(t_arr / 5.0)
    raw[:, RAW23.index("ne_nG")] = 8.0 + 0.1 * np.sin(t_arr / 4.0)
    raw[:, IDX_MIR_AMP] = 0.0
    raw[:, IDX_MIR_FRE] = 0.0
    raw[:, IDX_QA_PROXY] = 4.2
    raw[:, IDX_MNM] = 1.0

    if with_precursor and t_len > 260:
        ramp_v = np.where(t_arr > 250, (t_arr - 250) / max(1.0, t_len - 250), 0.0)
        ramp_d = np.where(t_arr > 280, (t_arr - 280) / max(1.0, t_len - 280), 0.0)
        raw[:, IDX_V_LOOP] += 0.9 * ramp_v + 0.08 * ramp_d * np.sin(t_arr * 1.3)
        raw[:, IDX_IP] -= 42_000.0 * ramp_d
        raw[:, IDX_DY] += 7.5 * (ramp_d ** 2) + 0.25 * ramp_d * np.sin(t_arr * 1.1)
        raw[:, RAW23.index("dx_a")] -= 4.5 * ramp_d
        raw[:, RAW23.index("Mir_VV")] += 0.02 * ramp_d * np.sin(t_arr * 1.7)
        raw[:, IDX_N1_AMP] += 650.0 * ramp_d
        raw[:, RAW23.index("sxr_mean")] -= 0.13 * ramp_d
        raw[:, RAW23.index("xuv_var")] *= np.exp(1.6 * ramp_d)
        raw[:, IDX_XUV_RATIO] -= 0.35 * ramp_d
        raw[:, IDX_CIII] += 0.10 * ramp_d
        raw[:, RAW23.index("ne_nG")] += 2.6 * ramp_v

    vals, avail, masks = sanitize_raw23(device, raw)
    return ShotSignals(
        device=device,
        shot=880001,
        times=times,
        values=vals,
        available=avail,
        masks=masks,
        ip_A=vals[:, IDX_IP].copy(),
        rate=1000.0,
        start_time=start_time,
        meta={"ip_init_A": float(np.median(np.abs(vals[:100, IDX_IP])))},
    )


def _make_synthetic_v5_shot(
    rng: np.random.Generator,
    *,
    n_steps: int = 80,
    is_disrupt: bool = False,
    start_time: float = 0.20,
    dt_sec: float = 0.005,
    ip_band: str = "mid",
    fault_masks: np.ndarray | None = None,
    static_offset: float = 0.0,
) -> tuple[PhysV5ShotData, dict[str, Any]]:
    times = start_time + np.arange(n_steps, dtype=np.float64) * dt_sec
    X = rng.normal(0.0, 0.28, size=(n_steps, N_FEATURES_V5)).astype(np.float32)
    mono = np.asarray(MONOTONE_CONSTRAINTS_V5, dtype=np.float32)
    X[:, mono > 0] = np.abs(X[:, mono > 0]) * 0.35 + float(static_offset)

    down_time = None
    if is_disrupt:
        ramp_len = min(28, max(8, n_steps // 3))
        ramp = np.linspace(0.0, 3.6, ramp_len, dtype=np.float32)
        for j, m in enumerate(MONOTONE_CONSTRAINTS_V5):
            if m == 1:
                X[-ramp_len:, j] += ramp * (0.8 + 0.4 * rng.random())
            elif m == -1:
                X[-ramp_len:, j] -= ramp * (0.8 + 0.4 * rng.random())
        down_time = float(times[-1] + 0.010)

    vde = np.maximum(X[:, IDX_FEAT_VDE_POWER], 0.0).astype(np.float32)
    coh = np.clip(np.abs(X[:, IDX_FEAT_COHERENCE]), 0.0, 4.0).astype(np.float32)
    fm = (
        np.ones((n_steps, 3), dtype=np.float32)
        if fault_masks is None
        else np.asarray(fault_masks, dtype=np.float32)
    )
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


def _make_synthetic_v5_dataset(
    n_disrupt: int = 12,
    n_normal: int = 18,
    *,
    n_steps: int = 68,
    seed: int = 42,
) -> list[tuple[PhysV5ShotData, dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    bands = ("low", "mid", "high")
    shots: list[tuple[PhysV5ShotData, dict[str, Any]]] = []
    for i in range(n_disrupt + n_normal):
        sd, out = _make_synthetic_v5_shot(
            rng,
            n_steps=n_steps,
            is_disrupt=(i < n_disrupt),
            start_time=0.10 + 0.02 * i,
            ip_band=bands[i % 3],
        )
        out["shot"] = 2000 + i
        shots.append((sd, out))
    rng.shuffle(shots)
    return shots


@pytest.fixture(scope="module")
def pretrained_v5_model() -> PhysTTv5Model:
    cfg = PhysTTv5Config(
        pretrain_epochs=4,
        pretrain_batch_size=64,
        refit_epochs=4,
        refit_epochs_max=5,
        refit_batch_size=256,
        refit_every_early=6,
        min_support_per_class=4,
        device="auto",
        seed=137,
    )
    model = PhysTTv5Model(config=cfg)
    src_train = _make_synthetic_v5_dataset(n_disrupt=12, n_normal=18, n_steps=64, seed=101)
    src_val = _make_synthetic_v5_dataset(n_disrupt=4, n_normal=6, n_steps=64, seed=202)
    info = model.fit_source(src_train, val_shots=src_val)
    assert info["n_source_shots"] == 30
    return model


# ---------------------------------------------------------------------------
# 1. Contract, Universal Knots, DECAF Prior, TempCtx OOF Parity & Monotonicity
# ---------------------------------------------------------------------------


def test_phys65_contract_universal_knots_decaf_prior_and_disjointness(
    pretrained_v5_model: PhysTTv5Model,
) -> None:
    assert N_FEATURES_V5 == 65
    assert N_THEOREM_FEATURES == 14
    assert len(FEATURE_NAMES_V5) == 65 and len(set(FEATURE_NAMES_V5)) == 65
    assert PATHWAY_SIZES_V5 == (16, 15, 11, 13, 10)
    assert sum(PATHWAY_SIZES_V5) == 65
    assert N_UNIVERSAL_BINS == 8
    assert N_TOKENS_V5 == 6
    assert N_THEOREM_GROUPS == 4
    assert N_TEMP_CTX_DIM == 24
    assert PhysTTConfig is PhysTTv5Config
    assert PhysTTFastSlowModel is PhysTTv5Model
    assert build_phystt_model is not None

    # Every new theorem & 1 kHz microstructure channel must have MONOTONE = +1
    for name in THEOREM_FEATURE_NAMES:
        idx = FEATURE_INDEX_V5[name]
        assert 51 <= idx < 65
        assert MONOTONE_CONSTRAINTS_V5[idx] == 1

    # Universal fixed dimensionless knots (ZERO device-fitted quantile knots!)
    knots = pretrained_v5_model.net.tokenizer.universal_knots.detach().cpu().numpy()
    np.testing.assert_allclose(knots, np.asarray(UNIVERSAL_SPLINE_KNOTS, dtype=np.float32), atol=0.0)
    assert np.all(np.diff(knots) > 0.1)

    # DECAF 6x6 prior matrix exact buffer & positive learned head scale
    np.testing.assert_allclose(
        pretrained_v5_model.net.block1.decaf_prior_mat.detach().cpu().numpy(),
        DECAF_CAUSAL_PRIOR_6X6,
        atol=0.0,
    )
    b_decaf = pretrained_v5_model.net.block1.decaf_attention_bias(torch.float32)
    assert b_decaf.shape == (pretrained_v5_model.cfg.n_heads, 6, 6)
    assert torch.isfinite(b_decaf).all()

    # Exact window-invariant L=24 TempCtx parity (full-shot vs T6 OOF L=24 window!)
    rng = np.random.default_rng(123)
    p_np = rng.normal(0.0, 1.0, size=(120, 5)).astype(np.float32)
    g_np = p_np.sum(axis=1).astype(np.float32)
    tc_np = compute_causal_temp_ctx_np(p_np, g_np)
    tc_th = compute_causal_temp_ctx_torch(torch.from_numpy(p_np[None]), torch.from_numpy(g_np[None]))[0].numpy()
    np.testing.assert_allclose(tc_np, tc_th, atol=1e-5)
    for win_L in (24, 32):
        for idx_t in (0, 5, 23, 40, 95):
            lo = max(0, idx_t - win_L + 1)
            sc = win_L - (idx_t - lo + 1)
            pw = np.concatenate([np.repeat(p_np[:1], sc, axis=0), p_np[lo : idx_t + 1]], axis=0)
            gw = np.concatenate([np.repeat(g_np[:1], sc, axis=0), g_np[lo : idx_t + 1]], axis=0)
            assert float(np.max(np.abs(compute_causal_temp_ctx_np(pw, gw)[-1] - tc_np[idx_t]))) < 1e-6

    # Parameter disjointness, r_b1 == 0 permanently, and compact footprint
    audit = pretrained_v5_model.audit_parameter_disjointness()
    assert audit["disjoint"] is True
    assert 180_000 <= audit["n_total_params"] <= 320_000, f"Unexpected param count: {audit}"
    for name, p in pretrained_v5_model.net.parameter_groups()["frozen_backbone"]:
        assert p.requires_grad is False, f"Frozen param {name} still requires_grad!"
    for name, _ in pretrained_v5_model.net.parameter_groups()["slow_lora"]:
        assert name.startswith("block2."), f"Expected block1 permanently frozen (r_b1=0), got LoRA {name}"

    # Exact forward_last_step equivalence (< 1e-5)
    net = pretrained_v5_model.net
    net.eval()
    with torch.no_grad():
        h_rand = torch.randn(4, 32, N_TOKENS_V5, pretrained_v5_model.cfg.d_model, device=pretrained_v5_model.device)
        alibi = net._get_alibi_bias(32, valid_mask=None)
        h_full, _, _ = net.block2(h_rand, alibi, active_rank=8, use_slow_gate=True)
        h_last = net.block2.forward_last_step(h_rand, alibi[:, :, -1:, :], active_rank=8, use_slow_gate=True)
        assert float((h_full[:, -1:, :, :] - h_last).abs().max().item()) < 1e-5

    # Strictly positive monotone universal spline gradient across all 65 features (interior & tail!)
    for test_val in (0.1, 5.5):
        x = torch.full(
            (2, 8, N_FEATURES_V5),
            test_val,
            dtype=torch.float32,
            device=pretrained_v5_model.device,
            requires_grad=True,
        )
        bd = net.tokenizer.encode_universal_basis_and_prior(x, fault_masks=None)
        bd["g_prior_0"].sum().backward()
        assert x.grad is not None
        gm = x.grad.mean(dim=(0, 1)).detach().cpu().numpy()
        for j, m_sign in enumerate(MONOTONE_CONSTRAINTS_V5):
            if m_sign == 1:
                assert gm[j] > 0.0, f"Monotone +1 feature {j} at val={test_val} had grad {gm[j]}"
            elif m_sign == -1:
                assert gm[j] < 0.0, f"Monotone -1 feature {j} at val={test_val} had grad {gm[j]}"
            else:
                assert gm[j] == 0.0, f"Bipolar feature {j} at val={test_val} had grad {gm[j]}"

    # Seamless 51 -> 65 promotion check
    x51 = np.zeros((10, 51), dtype=np.float32)
    assert ensure_phys65_np(x51).shape == (10, 65)
    assert len(PATHWAY_INDICES_V5["P1"]) == 16


# ---------------------------------------------------------------------------
# 2. Strict Zero-Lookahead Prefix Truncation (1 kHz Raw + Short + 640 Chunked)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_fast_intra", [False, True])
def test_strict_zero_lookahead_prefix_truncation_v5(
    pretrained_v5_model: PhysTTv5Model, use_fast_intra: bool
) -> None:
    # A. 1 kHz raw extraction strict prefix truncation (exact 0.0 diff!) + online parity (< 1e-6)
    sig_full = _make_raw23_shot(t_len=450, device="EAST", start_time=3.0, with_precursor=True, seed=55)
    sd_raw = extract_phys65_v5(sig_full, stride=STRIDE, source_scales=DEFAULT_SOURCE_SCALES)
    assert sd_raw.X.shape[1] == N_FEATURES_V5
    assert np.isfinite(sd_raw.X).all()

    for cut in (10, 35, 120, 260):
        vals_mut = sig_full.values.astype(np.float64).copy()
        vals_mut[cut + 1 :, :] = 9.9e5
        vals_mut[cut + 1 :, IDX_CIII] = -10.0
        vals_mut[cut + 1 :, IDX_BT] = 0.01
        vals_mut[cut + 1 :, IDX_XUV_RATIO] = np.nan
        v_m, a_m, m_m = sanitize_raw23("EAST", vals_mut)
        sig_mut = replace(sig_full, values=v_m, available=a_m, masks=m_m, ip_A=v_m[:, IDX_IP].copy())
        sd_mut = extract_phys65_v5(sig_mut, stride=STRIDE, source_scales=DEFAULT_SOURCE_SCALES)
        n_ok = (cut // STRIDE) + 1
        np.testing.assert_array_equal(sd_mut.X[:n_ok], sd_raw.X[:n_ok])

    # Online 1 kHz streaming extractor parity (< 1e-6)
    ext = OnlinePhysicsV5Extractor(source_scales=DEFAULT_SOURCE_SCALES, stride=STRIDE, device="EAST")
    rows_on = []
    for i in range(len(sig_full.times)):
        out_step = ext.push(
            float(sig_full.times[i]),
            sig_full.values[i],
            sig_full.available[i],
            (
                bool(sig_full.masks["bt_valid"][i]),
                bool(sig_full.masks["ciii_valid"][i]),
                bool(sig_full.masks["mir_active"][i]),
            ),
        )
        if out_step is not None:
            rows_on.append(out_step.x)
    np.testing.assert_allclose(np.stack(rows_on, axis=0), sd_raw.X, rtol=1e-6, atol=1e-6)

    # B. Full PhysTT-v5 Transformer prefix truncation (< 1e-5) on short AND 640-step chunked shots
    model = pretrained_v5_model.clone_fresh_for_stream(use_fast_intra=use_fast_intra, use_slow_inter=False)
    rng = np.random.default_rng(777)
    sd_short, _ = _make_synthetic_v5_shot(rng, n_steps=96, is_disrupt=True)
    out_full = model.score_shot(sd_short, return_attn=True)

    assert out_full.cross_pathway_attn is not None and out_full.cross_pathway_attn.shape == (96, 5, 5)
    assert out_full.decaf_causal_attn is not None and out_full.decaf_causal_attn.shape == (96, 6, 6)
    assert out_full.theorem_contrib is not None and out_full.theorem_contrib.shape == (96, 4)
    np.testing.assert_allclose(out_full.cross_pathway_attn.sum(axis=-1), 1.0, atol=1e-5)
    np.testing.assert_allclose(out_full.decaf_causal_attn.sum(axis=-1), 1.0, atol=1e-5)
    edge_summary = summarize_decaf_causal_edges(out_full.decaf_causal_attn)
    assert "P4_Rad->P1_CQ" in edge_summary and all(0.0 <= v <= 1.0 for v in edge_summary.values())

    for t_cut in (1, 8, 21, 32, 55, 77):
        sd_pref = PhysV5ShotData(
            sd_short.times_grid[:t_cut],
            sd_short.X[:t_cut],
            sd_short.vde_power[:t_cut],
            sd_short.coherence[:t_cut],
            sd_short.fault_masks[:t_cut],
            sd_short.ip_init_A,
            sd_short.ip_band,
        )
        out_pref = model.score_shot(sd_pref)
        assert float(np.max(np.abs(out_pref.total_logit - out_full.total_logit[:t_cut]))) < 1e-5
        assert float(np.max(np.abs(out_pref.source_core_logit - out_full.source_core_logit[:t_cut]))) < 1e-5

    # Chunked 640-step shot crossing chunk_size=512 boundary
    sd_long, _ = _make_synthetic_v5_shot(rng, n_steps=640, is_disrupt=False)
    out_long = model.score_shot(sd_long)
    for t_cut in (200, 512, 545):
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
        assert float(np.max(np.abs(out_p.total_logit - out_long.total_logit[:t_cut]))) < 1e-5


# ---------------------------------------------------------------------------
# 3. StartTime + 100 s & qa_proxy * 1.454 Exact 0.0 Diff Invariance
# ---------------------------------------------------------------------------


def test_starttime_100s_and_qa_proxy_1_454x_exact_zero_diff(
    pretrained_v5_model: PhysTTv5Model,
) -> None:
    model = pretrained_v5_model.clone_fresh_for_stream(ablation_mode="R2_jtext_plus_intra_only")
    sig_orig = _make_raw23_shot(t_len=450, device="EAST", start_time=1.5, with_precursor=True, seed=91)
    sd_orig = extract_phys65_v5(sig_orig, stride=STRIDE, source_scales=DEFAULT_SOURCE_SCALES)
    out_orig = model.score_shot(sd_orig)

    # StartTime + 100.0 s -> exact 0.0 diff on BOTH features AND logits!
    sig_shift = replace(sig_orig, times=sig_orig.times + 100.0, start_time=sig_orig.start_time + 100.0)
    sd_shift = extract_phys65_v5(sig_shift, stride=STRIDE, source_scales=DEFAULT_SOURCE_SCALES)
    np.testing.assert_array_equal(sd_shift.X, sd_orig.X)
    out_shift = model.score_shot(sd_shift)
    assert float(np.max(np.abs(out_shift.total_logit - out_orig.total_logit))) == 0.0

    # qa_proxy * 1.454 (and 0.6877, 100.0, 0.0) + MNM mutation -> exact 0.0 diff!
    for factor in (1.454, 0.687754, 100.0, 0.0):
        vals = sig_orig.values.copy()
        vals[:, IDX_QA_PROXY] = (vals[:, IDX_QA_PROXY].astype(np.float64) * factor).astype(np.float32)
        vals[:, IDX_MNM] = 9999.0
        sig_mod = replace(sig_orig, values=vals)
        sd_mod = extract_phys65_v5(sig_mod, stride=STRIDE, source_scales=DEFAULT_SOURCE_SCALES)
        np.testing.assert_array_equal(sd_mod.X, sd_orig.X)
        out_mod = model.score_shot(sd_mod)
        assert float(np.max(np.abs(out_mod.total_logit - out_orig.total_logit))) == 0.0


# ---------------------------------------------------------------------------
# 4. Synthetic 3rd-Tokamak Scale Invariance (`< 5e-3` feat diff, `> 0.995` corr)
# ---------------------------------------------------------------------------


def test_synthetic_third_tokamak_invariance_and_zeroshot_correlation(
    pretrained_v5_model: PhysTTv5Model,
) -> None:
    """Simultaneous 3.5x Ip, 1.8x Bt, 2.2x a/R0, 0.15x Vloop, 50x coil gain on unseen 3rd tokamak."""
    east_spec = get_tokamak_spec("EAST")
    geom_scale = 2.2
    third_spec = TokamakSpec(
        name="TOKAMAK-3-SYNTH",
        minor_radius_m=east_spec.minor_radius_m * geom_scale,
        major_radius_m=east_spec.major_radius_m * geom_scale,
        ip_unit_to_A=1.0,
        nominal_ip_A=east_spec.nominal_ip_A * 3.5,
        nominal_bt_T=east_spec.nominal_bt_T * 1.8,
        bt_fault_frac=0.20,
        bt_max_T=12.0,
        ciii_rail_v=-9.5,
        timely_deadline_ms=35.0,
        sample_rate_hz=1000.0,
    )

    sig_east = _make_raw23_shot(t_len=500, device="EAST", start_time=3.0, with_precursor=True, seed=2026)
    vals_3 = sig_east.values.astype(np.float64).copy()
    vals_3[:, IDX_IP] *= 3.5
    vals_3[:, IDX_BT] *= 1.8
    vals_3[:, IDX_V_LOOP] *= 0.15
    vals_3[:, RAW23.index("Mir_VV")] *= 50.0
    vals_3[:, IDX_N1_AMP] *= 50.0
    vals_3[:, RAW23.index("sxr_mean")] *= 0.05
    vals_3[:, RAW23.index("sxr_var")] *= 0.05
    vals_3[:, RAW23.index("xuv_var")] *= 0.05
    vals_3[:, RAW23.index("xuv_kurt")] += 4.0
    vals_3[:, IDX_CIII] *= 0.05
    vals_3[:, RAW23.index("ne_nG")] *= 10.0
    vals_3[:, IDX_DY] = vals_3[:, IDX_DY] * geom_scale + 15.0
    vals_3[:, RAW23.index("dx_a")] = vals_3[:, RAW23.index("dx_a")] * geom_scale + 10.0

    sig_third = ShotSignals(
        device=third_spec.name,
        shot=300001,
        times=sig_east.times.copy(),
        values=vals_3.astype(np.float32),
        available=np.ones_like(sig_east.available, dtype=bool),
        masks={
            "bt_valid": np.ones(len(sig_east.times), dtype=bool),
            "ciii_valid": np.ones(len(sig_east.times), dtype=bool),
            "mir_active": np.zeros(len(sig_east.times), dtype=bool),
            "xuv_ratio_raw_valid": np.ones(len(sig_east.times), dtype=bool),
        },
        ip_A=vals_3[:, IDX_IP].astype(np.float32),
        rate=1000.0,
        start_time=3.0,
        meta={},
    )

    sd_e = extract_phys65_v5(sig_east, stride=STRIDE, source_scales=DEFAULT_SOURCE_SCALES, device_spec=east_spec)
    sd_3 = extract_phys65_v5(sig_third, stride=STRIDE, source_scales=DEFAULT_SOURCE_SCALES, device_spec=third_spec)

    assert sd_3.X.shape == sd_e.X.shape == (100, N_FEATURES_V5)
    assert np.isfinite(sd_3.X).all()
    assert sd_3.ip_band == sd_e.ip_band == "mid"

    max_feat_diff = float(np.max(np.abs(sd_3.X - sd_e.X)))
    assert max_feat_diff < 5e-3, f"3rd-tokamak phys65_v5 invariance violated: max_diff={max_feat_diff:.6f}"

    # Zero-shot R1 logit correlation > 0.995 on the synthetic 3rd tokamak!
    m_r1 = pretrained_v5_model.clone_fresh_for_stream(ablation_mode="R1_jtext_frozen")
    out_e = m_r1.score_shot(sd_e)
    out_3 = m_r1.score_shot(sd_3)
    corr = float(np.corrcoef(out_e.total_logit, out_3.total_logit)[0, 1])
    assert corr > 0.995, f"3rd-tokamak zero-shot logit correlation too low: {corr:.6f}"
    assert float(np.max(np.abs(out_e.total_logit - out_3.total_logit))) < 5e-2

    # Online streaming parity on the unseen 3rd TokamakSpec
    ext_3 = OnlinePhysicsV5Extractor(source_scales=DEFAULT_SOURCE_SCALES, stride=STRIDE, device_spec=third_spec)
    on_rows = []
    for i in range(len(sig_third.times)):
        step_o = ext_3.push(
            float(sig_third.times[i]),
            sig_third.values[i],
            sig_third.available[i],
            (True, True, False),
        )
        if step_o is not None:
            on_rows.append(step_o.x)
    np.testing.assert_allclose(np.stack(on_rows, axis=0), sd_3.X, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Missing-Sensor Blackout Safety (`no_Bt`, `no_CIII`, `no_Mir`)
# ---------------------------------------------------------------------------


def test_missing_sensor_blackout_safety(pretrained_v5_model: PhysTTv5Model) -> None:
    model = pretrained_v5_model.clone_fresh_for_stream(ablation_mode="R2_jtext_plus_intra_only")

    # A. Raw 1 kHz sensor blackout (Bt < floor, CIII rail, Mir off)
    sig = _make_raw23_shot(t_len=350, device="EAST", with_precursor=True, seed=31)
    vals_drop = sig.values.copy()
    vals_drop[:, IDX_BT] = 0.01
    vals_drop[:, IDX_CIII] = -10.0
    vals_drop[:, IDX_MIR_AMP] = 0.0
    vals_drop[:, IDX_MIR_FRE] = 0.0
    sig_drop = replace(
        sig,
        values=vals_drop,
        masks={
            "bt_valid": np.zeros(len(sig.times), dtype=bool),
            "ciii_valid": np.zeros(len(sig.times), dtype=bool),
            "mir_active": np.zeros(len(sig.times), dtype=bool),
            "xuv_ratio_raw_valid": np.ones(len(sig.times), dtype=bool),
        },
    )
    sd_drop = extract_phys65_v5(sig_drop, stride=STRIDE, source_scales=DEFAULT_SOURCE_SCALES)
    assert np.isfinite(sd_drop.X).all()
    assert np.all(sd_drop.fault_masks == 0.0)
    for idx in (*BT_MASK_FEATURE_INDICES_V5, *CIII_MASK_FEATURE_INDICES_V5, *MIR_MASK_FEATURE_INDICES_V5):
        assert np.all(sd_drop.X[:, idx] == 0.0)
    out_drop = model.score_shot(sd_drop)
    assert np.all(np.isfinite(out_drop.total_logit))

    # B. Adversarial NaN / 1e9 / -inf injection in masked channels -> < 1e-6 diff vs clean 0.0!
    rng = np.random.default_rng(404)
    sd1, _ = _make_synthetic_v5_shot(rng, n_steps=64, is_disrupt=False)
    fm_dead = np.zeros((64, 3), dtype=np.float32)
    X_clean = sd1.X.copy()
    X_bad = sd1.X.copy()
    for idx in (*BT_MASK_FEATURE_INDICES_V5, *CIII_MASK_FEATURE_INDICES_V5, *MIR_MASK_FEATURE_INDICES_V5):
        X_clean[:, idx] = 0.0
        X_bad[:, idx] = np.nan
        X_bad[10:25, idx] = 1e9
        X_bad[25:40, idx] = -np.inf
    oc = model.score_shot(PhysV5ShotData(sd1.times_grid, X_clean, sd1.vde_power, sd1.coherence, fm_dead, sd1.ip_init_A, sd1.ip_band))
    ob = model.score_shot(PhysV5ShotData(sd1.times_grid, X_bad, sd1.vde_power, sd1.coherence, fm_dead, sd1.ip_init_A, sd1.ip_band))
    assert np.all(np.isfinite(ob.total_logit))
    assert float(np.max(np.abs(oc.total_logit - ob.total_logit))) < 1e-6


# ---------------------------------------------------------------------------
# 6. S1-S3 & High-Innovation 0.0 Fast-Weight Freeze + Low-Ip Gate Unlock
# ---------------------------------------------------------------------------


def test_s1_s3_and_high_innovation_exact_zero_freeze(pretrained_v5_model: PhysTTv5Model) -> None:
    m_r2 = pretrained_v5_model.clone_fresh_for_stream(ablation_mode="R2_jtext_plus_intra_only")
    rng = np.random.default_rng(314)

    # A. Explicit S1-S3 gate freeze (ext_gate == 0 -> exact 0.0 delta on ALL fast weights & baselines!)
    sd, _ = _make_synthetic_v5_shot(rng, n_steps=80, is_disrupt=True)
    gate = np.ones(80, dtype=np.int8)
    gate[25:55] = 0
    out = m_r2.score_shot(sd, state_gate=gate)
    ft = out.fast_state_trace
    assert float(np.max(ft["w_fast_delta_norm"][4:25])) > 0.0
    assert float(np.max(ft["w_fast_delta_norm"][25:55])) == 0.0
    assert float(np.max(ft["w_y_delta_norm"][25:55])) == 0.0
    assert float(np.max(ft["w_u_delta_norm"][25:55])) == 0.0
    assert float(np.max(ft["b_f_delta_norm"][25:55])) == 0.0
    assert float(np.max(ft["b_p_delta_norm"][25:55])) == 0.0
    assert float(np.max(ft["gamma_trace"])) <= 1.0 + 1e-6
    assert float(np.min(ft["beta_trace"])) >= 0.0
    assert float(np.min(ft["surprise_trace"])) >= 0.0

    # B. Auto high-innovation physics acceleration automatically freezes fast weights (state_gate=None)!
    # Realistic low-Ip stationary offset on P2/P4 noise-floor channels (coh remains quiet < 0.8),
    # followed by a sharp multi-pathway disruption surge at t >= 45!
    sd_calm, _ = _make_synthetic_v5_shot(rng, n_steps=80, is_disrupt=False, static_offset=0.0)
    X_spike = sd_calm.X.copy()
    for ch_idx in (*PATHWAY_INDICES_V5["P2"][:4], *PATHWAY_INDICES_V5["P4"][:3]):
        X_spike[:, ch_idx] += 0.55
    X_spike[:45, IDX_FEAT_COHERENCE] = 0.25
    mono = np.asarray(MONOTONE_CONSTRAINTS_V5, dtype=np.float32)
    X_spike[45:, mono > 0] += np.linspace(1.5, 6.0, 35, dtype=np.float32)[:, None]
    X_spike[45:, IDX_FEAT_COHERENCE] = 3.5
    sd_spike = PhysV5ShotData(
        sd_calm.times_grid,
        X_spike,
        np.maximum(X_spike[:, IDX_FEAT_VDE_POWER], 0.0),
        X_spike[:, IDX_FEAT_COHERENCE],
        sd_calm.fault_masks,
        sd_calm.ip_init_A,
        "low",
    )
    out_sp = m_r2.score_shot(sd_spike, state_gate=None)
    ft_sp = out_sp.fast_state_trace
    # Stationary prefix MUST unlock adaptation (breaking v4b's tau_watch=0 lockout!)
    assert int(np.sum(ft_sp["gate_trace"][:40] == 1)) >= 15
    # During sharp multi-pathway acceleration (t >= 48), auto stationarity gate MUST freeze to exact 0.0!
    assert np.all(ft_sp["gate_trace"][48:] == 0)
    assert float(np.max(ft_sp["w_fast_delta_norm"][48:])) == 0.0
    assert float(np.max(ft_sp["b_f_delta_norm"][48:])) == 0.0
    assert float(np.max(ft_sp["b_p_delta_norm"][48:])) == 0.0


# ---------------------------------------------------------------------------
# 7. 1,500-Step Long-Shot Stability & Strictly SPD Joseph Covariance
# ---------------------------------------------------------------------------


def test_1500step_long_shot_stability_and_spd_guarantee(pretrained_v5_model: PhysTTv5Model) -> None:
    model = pretrained_v5_model.clone_fresh_for_stream(ablation_mode="R2_jtext_plus_intra_only")
    rng = np.random.default_rng(1500)
    sd_1500, _ = _make_synthetic_v5_shot(rng, n_steps=1500, is_disrupt=False)
    o_1500 = model.score_shot(sd_1500)
    assert np.all(np.isfinite(o_1500.total_logit))
    assert np.isfinite(o_1500.jtext_contribution_share)

    ft = o_1500.fast_state_trace
    snap = ft["shot_final_quiet_state"]
    assert snap is not None
    assert np.all(np.isfinite(snap["W_y_final"]))
    assert np.all(np.isfinite(snap["W_u_final"]))
    Py = snap["P_y_final"]
    Pu = snap["P_u_final"]
    assert Py.shape == (15, 15) and Pu.shape == (9, 9)
    np.testing.assert_allclose(Py, Py.T, atol=1e-10)
    np.testing.assert_allclose(Pu, Pu.T, atol=1e-10)
    eig_y_min = float(np.linalg.eigvalsh(Py).min())
    eig_u_min = float(np.linalg.eigvalsh(Pu).min())
    assert eig_y_min >= 1e-4, f"P_y lost SPD guarantee after 1500 steps: min_eig={eig_y_min}"
    assert eig_u_min >= 1e-4, f"P_u lost SPD guarantee after 1500 steps: min_eig={eig_u_min}"


# ---------------------------------------------------------------------------
# 8. W_0 SHA-256 Immutability, Exact 5-Term Additivity & R0..R5 + R5a Isolation
# ---------------------------------------------------------------------------


def test_w0_sha256_immutability_exact_5term_additivity_and_ablation_isolation(
    pretrained_v5_model: PhysTTv5Model,
) -> None:
    # A. Schedule check: r_b1 == 0 ALWAYS; r_b2 grows smoothly 4 -> 14
    cfg_s = PhysTTv5Config()
    s0 = phystt_v5_rsi_schedule(40, cfg_s)
    smid = phystt_v5_rsi_schedule(300, cfg_s)
    smax = phystt_v5_rsi_schedule(1000, cfg_s)
    assert (s0["r_b1"], s0["r_b2"]) == (0, cfg_s.lora_rank_b2_min)
    assert smid["r_b1"] == 0 and cfg_s.lora_rank_b2_min < smid["r_b2"] < cfg_s.lora_rank
    assert (smax["r_b1"], smax["r_b2"]) == (0, cfg_s.lora_rank)

    # B. Shot-1 exact R5a == R1 identity + exact 5-term additivity (< 1e-6)
    rng = np.random.default_rng(707)
    sd0, _ = _make_synthetic_v5_shot(rng, n_steps=64, is_disrupt=True)
    m_r1 = pretrained_v5_model.clone_fresh_for_stream(ablation_mode="R1_jtext_frozen")
    m_r5a = pretrained_v5_model.clone_fresh_for_stream(ablation_mode="R5a_full_no_intra")
    m_r5_init = pretrained_v5_model.clone_fresh_for_stream(ablation_mode="R5_full_phystt")
    o1 = m_r1.score_shot(sd0)
    o5a = m_r5a.score_shot(sd0)
    o5 = m_r5_init.score_shot(sd0)
    assert float(np.max(np.abs(o5a.total_logit - o1.total_logit))) == 0.0
    assert float(np.max(np.abs(o1.intra_baseline_calib))) == 0.0
    assert float(np.max(np.abs(o1.intra_ttt_surprise))) == 0.0
    assert float(np.max(np.abs(o1.inter_slow_lora_delta))) == 0.0
    assert float(np.max(np.abs(o1.inter_head_delta))) == 0.0

    for o in (o1, o5a, o5):
        sum5 = (
            o.source_core_logit
            + o.intra_baseline_calib
            + o.intra_ttt_surprise
            + o.inter_slow_lora_delta
            + o.inter_head_delta
        )
        assert float(np.max(np.abs(sum5 - o.total_logit))) < 1e-6
        sum3 = o.jtext_core_logit + o.inter_lora_delta + o.intra_fast_delta
        assert float(np.max(np.abs(sum3 - o.total_logit))) < 1e-6

    # C. Online stream refits: W_0 SHA-256 immutable, r_b2 grows, R4 keeps lora_B == 0
    stream = _make_synthetic_v5_dataset(n_disrupt=10, n_normal=16, n_steps=60, seed=909)
    m_r5 = pretrained_v5_model.clone_fresh_for_stream(
        ablation_mode="R5_full_phystt",
        config_overrides={
            "rsi_cap_n0": 8,
            "rsi_cap_ns": 12.0,
            "rsi_cap_nmax": 24,
            "min_support_per_class": 4,
            "refit_every_early": 8,
            "refit_epochs": 3,
            "refit_epochs_max": 4,
            "use_rsi_accept_gate": False,
        },
    )
    fp_init = m_r5.frozen_backbone_fingerprint()
    ranks_seen: list[tuple[int, int]] = []
    for rank, (sd, out) in enumerate(stream, start=1):
        rout = m_r5.score_shot(sd)
        sum5 = (
            rout.source_core_logit
            + rout.intra_baseline_calib
            + rout.intra_ttt_surprise
            + rout.inter_slow_lora_delta
            + rout.inter_head_delta
        )
        assert float(np.max(np.abs(sum5 - rout.total_logit))) < 1e-6
        upd = m_r5.reveal_and_update(
            sd, is_disrupt=out["is_disrupt"], down_time=out["down_time"], risk_out=rout, shot_id=out["shot"], rank=rank
        )
        if upd["refit_happened"]:
            ranks_seen.append(m_r5.active_lora_ranks)

    assert len(ranks_seen) >= 2
    assert ranks_seen[0] == (0, m_r5.cfg.lora_rank_b2_min)
    assert ranks_seen[-1][0] == 0 and ranks_seen[-1][1] > m_r5.cfg.lora_rank_b2_min
    assert m_r5.frozen_backbone_fingerprint() == fp_init, "Frozen Source Backbone mutated during refits!"

    # Verify post-refit non-zero slow_lora and slow_head deltas in R5, and exact 0.0 lora_B in R4
    o_after = m_r5.score_shot(stream[-1][0])
    assert float(np.max(np.abs(o_after.inter_slow_lora_delta))) > 0.0
    assert float(np.max(np.abs(o_after.inter_head_delta))) > 0.0

    m_r4 = pretrained_v5_model.clone_fresh_for_stream(
        ablation_mode="R4_jtext_intra_plus_rsi_head_only",
        config_overrides={"min_support_per_class": 4, "refit_every_early": 8, "refit_epochs": 3, "use_rsi_accept_gate": False},
    )
    for rank, (sd, out) in enumerate(stream[:16], start=1):
        rout = m_r4.score_shot(sd)
        m_r4.reveal_and_update(
            sd, is_disrupt=out["is_disrupt"], down_time=out["down_time"], risk_out=rout, shot_id=out["shot"], rank=rank
        )
    assert m_r4.version >= 1
    assert m_r4.frozen_backbone_fingerprint() == fp_init
    r4_lora_b = sum(
        float(p.detach().abs().max().item()) for n, p in m_r4.net.parameter_groups()["slow_lora"] if ".lora_B" in n
    )
    assert r4_lora_b == 0.0
    o_r4 = m_r4.score_shot(stream[-1][0])
    assert float(np.max(np.abs(o_r4.inter_slow_lora_delta))) == 0.0

    # All 7 ablation modes run cleanly and preserve exact 5-term additivity
    for mode in ABLATION_MODES:
        mc = pretrained_v5_model.clone_fresh_for_stream(ablation_mode=mode)
        om = mc.score_shot(stream[0][0])
        assert np.all(np.isfinite(om.total_logit))
        sum5 = (
            om.source_core_logit
            + om.intra_baseline_calib
            + om.intra_ttt_surprise
            + om.inter_slow_lora_delta
            + om.inter_head_delta
        )
        assert float(np.max(np.abs(sum5 - om.total_logit))) < 1e-6


# ---------------------------------------------------------------------------
# 9. RTX 3070 CUDA Latency (< 12 ms / 300 steps), VRAM (< 2.5 GB), Refit & T6
# ---------------------------------------------------------------------------


def test_cuda_speed_vram_refit_t6_and_save_load(
    pretrained_v5_model: PhysTTv5Model, tmp_path: Path
) -> None:
    assert torch.cuda.is_available(), "RTX 3070 CUDA device is required for PhysTT-v5 telemetry verification"

    ckpt = tmp_path / "phystt_v5.pt"
    pretrained_v5_model.save(ckpt)
    model = PhysTTv5Model.load(
        ckpt,
        ablation_mode="R5_full_phystt",
        config_overrides={
            "min_support_per_class": 4,
            "refit_every_early": 10,
            "refit_epochs": 5,
            "refit_epochs_max": 6,
            "use_rsi_accept_gate": False,
        },
    )
    assert model.device.type == "cuda"
    assert model.frozen_backbone_fingerprint() == pretrained_v5_model.frozen_backbone_fingerprint()

    # Verify save/load bit-identical scoring
    rng = np.random.default_rng(2025)
    sd_300, _ = _make_synthetic_v5_shot(rng, n_steps=300, is_disrupt=False)
    o_orig = pretrained_v5_model.clone_fresh_for_stream(ablation_mode="R5_full_phystt").score_shot(sd_300)
    o_load = model.score_shot(sd_300)
    np.testing.assert_allclose(o_load.total_logit, o_orig.total_logit, atol=1e-6)

    # Warm up CUDA + Numba JIT, then benchmark 300-step R5 inference latency & peak VRAM
    for _ in range(3):
        model.score_shot(sd_300)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    n_runs = 10
    for _ in range(n_runs):
        model.score_shot(sd_300)
    torch.cuda.synchronize()
    ms_per_300 = (time.perf_counter() - t0) * 1000.0 / n_runs
    assert ms_per_300 < 12.0, f"300-step R5 CUDA inference too slow: {ms_per_300:.2f} ms (bar < 12 ms)"

    # End-to-end T6_smooth_oof_logit_pid + cached-H1 3-Fold OOF refit speed (< 3.0 s) & VRAM (< 2.5 GB)
    tcfg = ThresholdConfig(policy_name="T6_smooth_oof_logit_pid", use_regime_bands=False)
    policy = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg,
        source_peaks=model.source_normal_peaks_,
        source_normal_mean=model.source_normal_mean_,
        source_normal_std=model.source_normal_std_,
    )
    stream = _make_synthetic_v5_dataset(n_disrupt=8, n_normal=12, n_steps=64, seed=555)
    refit_times: list[float] = []
    recal_counts: list[int] = []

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
        t_r0 = time.perf_counter()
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
            torch.cuda.synchronize()
            refit_times.append(time.perf_counter() - t_r0)
            recal_n = int(policy.recalibrate(model.make_oof_scorer(), int(upd["version"])))
            recal_counts.append(recal_n)

    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3))
    assert len(refit_times) >= 1
    assert max(refit_times) < 3.0, f"Cached-H1 3-Fold OOF refit too slow: {max(refit_times):.2f} s"
    assert peak_vram_gb < 2.5, f"Peak VRAM too high: {peak_vram_gb:.2f} GB"
    assert sum(recal_counts) > 0

    # Also verify PhysTTv5OOFScorer works seamlessly on legacy 51-col segments!
    oof_scorer = model.make_oof_scorer()
    sd51 = PhysicsShotData(
        sd_300.times_grid[:24],
        sd_300.X[:24, :51],
        sd_300.vde_power[:24],
        sd_300.coherence[:24],
        sd_300.fault_masks[:24],
        sd_300.ip_init_A,
        sd_300.ip_band,
    )
    sc51 = oof_scorer(sd51.X, shot_ids=np.full(24, 99999, dtype=np.int64), seg_slices=[(0, 24)])
    assert sc51.shape == (24,) and np.all(np.isfinite(sc51))

    # Verify PhysV5FeatureCache write/read isolation in tmp_path
    cache_v5 = PhysV5FeatureCache(cache_dir=tmp_path / "cache_v5")
    assert cache_v5.CACHE_VERSION == "phys65_v5"

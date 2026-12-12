"""Comprehensive 0-skip adversarial unit & RTX 3070 CUDA telemetry tests for `PhysTT-v6`.

Verifies every mandatory physics, causality, generalization, stability, MIL, and systems invariant:
  1. `phys65_v5` contract, fixed universal knots, DECAF 6x6 causal prior, `r_b1 = 0` permanently,
     `r_b2: 6 -> 24` log-capacity schedule (anchor & dropout annealing), `TempCtx` OOF parity,
     `forward_last_step` equivalence, strictly positive monotone spline gradients, and seamless
     `phystt_v5b` Stage-A foundation SHA-256 + Shot #1 `R1`/`R2` exact parity.
  2. Strict zero-lookahead prefix truncation (`< 1e-5`) across `extract_phys65_v5` (`0.0`),
     `OnlinePhysicsV5Extractor` (`< 1e-6`), and `PhysTTv6Model.score_shot` (short & 640-step
     chunked, BOTH before and after MIL inter-shot refit with active `SlowInteractionBlock`).
  3. `StartTime + 100.0 s` (`0.0` diff) and `qa_proxy * 1.454` + `MNM` (`0.0` diff) invariance.
  4. Synthetic 3rd-Tokamak (`3.5x Ip, 1.8x Bt, 2.2x a/R0, 0.15x Vloop, 50x coil gain`) invariance:
     `phys65_v5` feature diff `< 5e-3`, online parity `< 1e-6`, and zero-shot `R1` corr `> 0.995`.
  5. Missing-sensor blackout safety (`no_Bt`, `no_CIII`, `no_Mir`) at 1 kHz raw and tokenizer levels.
  6. Provable `0.0` fast-weight & baseline freeze during `S1–S3` (`ext_gate == 0`) AND high-innovation
     acceleration, while stationary positive-offset `low-Ip` shots pass the stationarity gate.
  7. 1,500-step long-shot numerical stability & strictly SPD Joseph covariance (`lambda_min >= 1e-4`).
  8. `W_0` SHA-256 immutability across MIL refits, exact 5-term additive decomposition (`< 1e-6`),
     zero-init `SlowInteractionBlock` Shot #1 identity, `R4` `lora_B == 0.0`, and `R0..R5 + R5a`.
  9. Vectorized Shot-Level MIL `LogMeanExp` mathematical exactness, `OpTPR@15%FPR` utility helper,
     and gradient flow into BOTH `block2.*.lora_*` AND `head.slow_int_*`.
 10. RTX 3070 CUDA latency (`< 12 ms / 300 steps`), cached-H1 3-Fold OOF MIL refit speed (`< 3.0 s`),
     peak VRAM (`< 2.5 GB`), `T6_smooth_oof_logit_pid` recalibration, and `save/load` parity.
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
from phys_sota.phys_transformer_v5 import PhysTTv5Model
from phys_sota.phys_transformer_v6 import (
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
    PhysTTv6Config,
    PhysTTv6Model,
    _compute_tpr_at_fpr_np,
    _segment_log_mean_exp,
    build_phystt_model,
    build_phystt_v6_model,
    compute_causal_temp_ctx_np,
    compute_causal_temp_ctx_torch,
    phystt_v6_rsi_schedule,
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
    PhysV5ShotData,
    ensure_phys65_np,
    extract_phys65_v5,
    summarize_decaf_causal_edges,
)
from phys_sota.thresholds_multi import ThresholdConfig, make_threshold_policy

V5B_FOUNDATION_CKPT = (
    Path(__file__).resolve().parents[1]
    / "results_transformer_v5"
    / "checkpoints"
    / "phystt_v5b_jtext_phystt_foundation.pt"
)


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
        raw[:, IDX_DY] += 7.5 * (ramp_d**2) + 0.25 * ramp_d * np.sin(t_arr * 1.1)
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


def _make_synthetic_v6_shot(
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


def _make_synthetic_v6_dataset(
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
        sd, out = _make_synthetic_v6_shot(
            rng,
            n_steps=n_steps,
            is_disrupt=(i < n_disrupt),
            start_time=0.10 + 0.02 * i,
            ip_band=bands[i % 3],
        )
        out["shot"] = 3000 + i
        shots.append((sd, out))
    rng.shuffle(shots)
    return shots


@pytest.fixture(scope="module")
def pretrained_v6_model() -> PhysTTv6Model:
    cfg = PhysTTv6Config(
        pretrain_epochs=4,
        pretrain_batch_size=64,
        refit_epochs=6,
        refit_epochs_max=8,
        refit_batch_size=256,
        refit_every_early=6,
        min_support_per_class=4,
        device="auto",
        seed=137,
    )
    model = PhysTTv6Model(config=cfg)
    src_train = _make_synthetic_v6_dataset(n_disrupt=12, n_normal=18, n_steps=64, seed=101)
    src_val = _make_synthetic_v6_dataset(n_disrupt=4, n_normal=6, n_steps=64, seed=202)
    info = model.fit_source(src_train, val_shots=src_val)
    assert info["n_source_shots"] == 30
    return model


# ---------------------------------------------------------------------------
# 1. Contract, Universal Knots, DECAF Prior, Disjointness & v5b Foundation Parity
# ---------------------------------------------------------------------------


def test_v6_contract_universal_knots_disjointness_and_v5b_foundation_parity(
    pretrained_v6_model: PhysTTv6Model,
) -> None:
    assert N_FEATURES_V5 == 65
    assert N_THEOREM_FEATURES == 14
    assert len(FEATURE_NAMES_V5) == 65 and len(set(FEATURE_NAMES_V5)) == 65
    assert PATHWAY_SIZES_V5 == (16, 15, 11, 13, 10)
    assert N_UNIVERSAL_BINS == 8
    assert N_TOKENS_V5 == 6
    assert N_THEOREM_GROUPS == 4
    assert N_TEMP_CTX_DIM == 24
    assert PhysTTConfig is PhysTTv6Config
    assert PhysTTFastSlowModel is PhysTTv6Model
    assert build_phystt_model is build_phystt_v6_model

    for name in THEOREM_FEATURE_NAMES:
        idx = FEATURE_INDEX_V5[name]
        assert 51 <= idx < 65
        assert MONOTONE_CONSTRAINTS_V5[idx] == 1

    # Universal fixed dimensionless knots & DECAF 6x6 prior
    knots = pretrained_v6_model.net.tokenizer.universal_knots.detach().cpu().numpy()
    np.testing.assert_allclose(knots, np.asarray(UNIVERSAL_SPLINE_KNOTS, dtype=np.float32), atol=0.0)
    np.testing.assert_allclose(
        pretrained_v6_model.net.block1.decaf_prior_mat.detach().cpu().numpy(),
        DECAF_CAUSAL_PRIOR_6X6,
        atol=0.0,
    )

    # Exact TempCtx window-invariance parity
    rng = np.random.default_rng(123)
    p_np = rng.normal(0.0, 1.0, size=(120, 5)).astype(np.float32)
    g_np = p_np.sum(axis=1).astype(np.float32)
    tc_np = compute_causal_temp_ctx_np(p_np, g_np)
    tc_th = compute_causal_temp_ctx_torch(torch.from_numpy(p_np[None]), torch.from_numpy(g_np[None]))[0].numpy()
    np.testing.assert_allclose(tc_np, tc_th, atol=1e-5)

    # Disjointness, r_b1 == 0 permanently, r_b2 up to 24, compact param budget
    audit = pretrained_v6_model.audit_parameter_disjointness()
    assert audit["disjoint"] is True
    assert 270_000 <= audit["n_total_params"] <= 480_000, f"Unexpected v6 param count: {audit}"
    for name, p in pretrained_v6_model.net.parameter_groups()["frozen_backbone"]:
        assert p.requires_grad is False, f"Frozen param {name} still requires_grad!"
    for name, _ in pretrained_v6_model.net.parameter_groups()["slow_lora"]:
        assert name.startswith("block2."), f"Expected block1 permanently frozen (r_b1=0), got {name}"

    # Log-capacity schedule check (r_b2: 6 -> 24, anchor & dropout anneal down monotonically)
    cfg_s = PhysTTv6Config()
    s0 = phystt_v6_rsi_schedule(40, cfg_s)
    smid = phystt_v6_rsi_schedule(300, cfg_s)
    smax = phystt_v6_rsi_schedule(1000, cfg_s)
    assert (s0["r_b1"], s0["r_b2"]) == (0, cfg_s.lora_rank_b2_min)
    assert smid["r_b1"] == 0 and cfg_s.lora_rank_b2_min < smid["r_b2"] < cfg_s.lora_rank
    assert (smax["r_b1"], smax["r_b2"]) == (0, cfg_s.lora_rank)
    assert s0["l2_anchor"] > smid["l2_anchor"] > smax["l2_anchor"]
    assert s0["dropout"] > smid["dropout"] > smax["dropout"]

    # Exact forward_last_step equivalence (< 1e-5)
    net = pretrained_v6_model.net
    net.eval()
    with torch.no_grad():
        h_rand = torch.randn(4, 32, N_TOKENS_V5, pretrained_v6_model.cfg.d_model, device=pretrained_v6_model.device)
        alibi = net._get_alibi_bias(32, valid_mask=None)
        h_full, _, _ = net.block2(h_rand, alibi, active_rank=16, use_slow_gate=True)
        h_last = net.block2.forward_last_step(h_rand, alibi[:, :, -1:, :], active_rank=16, use_slow_gate=True)
        assert float((h_full[:, -1:, :, :] - h_last).abs().max().item()) < 1e-5

    # Strictly positive monotone universal spline gradients
    for test_val in (0.1, 5.5):
        x = torch.full(
            (2, 8, N_FEATURES_V5),
            test_val,
            dtype=torch.float32,
            device=pretrained_v6_model.device,
            requires_grad=True,
        )
        bd = net.tokenizer.encode_universal_basis_and_prior(x, fault_masks=None)
        bd["g_prior_0"].sum().backward()
        assert x.grad is not None
        gm = x.grad.mean(dim=(0, 1)).detach().cpu().numpy()
        for j, m_sign in enumerate(MONOTONE_CONSTRAINTS_V5):
            if m_sign == 1:
                assert gm[j] > 0.0
            elif m_sign == -1:
                assert gm[j] < 0.0
            else:
                assert gm[j] == 0.0

    # Seamless phystt_v5b Stage-A Foundation loading -> IDENTICAL SHA-256 & bit-identical Shot #1 R1/R2!
    assert V5B_FOUNDATION_CKPT.exists(), f"Expected v5b foundation ckpt at {V5B_FOUNDATION_CKPT}"
    m_v5 = PhysTTv5Model.load(V5B_FOUNDATION_CKPT, ablation_mode="R2_jtext_plus_intra_only")
    m_v6 = PhysTTv6Model.load(V5B_FOUNDATION_CKPT, ablation_mode="R2_jtext_plus_intra_only")
    assert m_v6.frozen_backbone_fingerprint() == m_v5.frozen_backbone_fingerprint()
    sd_check, _ = _make_synthetic_v6_shot(np.random.default_rng(77), n_steps=64, is_disrupt=True)
    o_v5 = m_v5.score_shot(sd_check)
    o_v6 = m_v6.score_shot(sd_check)
    assert float(np.max(np.abs(o_v6.total_logit - o_v5.total_logit))) < 1e-6
    assert float(np.max(np.abs(o_v6.source_core_logit - o_v5.source_core_logit))) < 1e-6
    assert ensure_phys65_np(np.zeros((8, 51), dtype=np.float32)).shape == (8, 65)


# ---------------------------------------------------------------------------
# 2. Strict Zero-Lookahead Prefix Truncation (Pre- AND Post-Refit + 640 Chunked)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_fast_intra", [False, True])
def test_strict_zero_lookahead_prefix_truncation_v6(
    pretrained_v6_model: PhysTTv6Model, use_fast_intra: bool
) -> None:
    sig_full = _make_raw23_shot(t_len=450, device="EAST", start_time=3.0, with_precursor=True, seed=55)
    sd_raw = extract_phys65_v5(sig_full, stride=STRIDE, source_scales=DEFAULT_SOURCE_SCALES)
    for cut in (10, 35, 120, 260):
        vals_mut = sig_full.values.astype(np.float64).copy()
        vals_mut[cut + 1 :, :] = 9.9e5
        vals_mut[cut + 1 :, IDX_CIII] = -10.0
        vals_mut[cut + 1 :, IDX_BT] = 0.01
        v_m, a_m, m_m = sanitize_raw23("EAST", vals_mut)
        sig_mut = replace(sig_full, values=v_m, available=a_m, masks=m_m, ip_A=v_m[:, IDX_IP].copy())
        sd_mut = extract_phys65_v5(sig_mut, stride=STRIDE, source_scales=DEFAULT_SOURCE_SCALES)
        np.testing.assert_array_equal(sd_mut.X[: (cut // STRIDE) + 1], sd_raw.X[: (cut // STRIDE) + 1])

    ext = OnlinePhysicsV5Extractor(source_scales=DEFAULT_SOURCE_SCALES, stride=STRIDE, device="EAST")
    rows_on = []
    for i in range(len(sig_full.times)):
        step = ext.push(
            float(sig_full.times[i]),
            sig_full.values[i],
            sig_full.available[i],
            (
                bool(sig_full.masks["bt_valid"][i]),
                bool(sig_full.masks["ciii_valid"][i]),
                bool(sig_full.masks["mir_active"][i]),
            ),
        )
        if step is not None:
            rows_on.append(step.x)
    np.testing.assert_allclose(np.stack(rows_on, axis=0), sd_raw.X, rtol=1e-6, atol=1e-6)

    # Test prefix truncation AFTER an active MIL inter-shot refit (so SlowInteractionBlock + LoRA are active!)
    model = pretrained_v6_model.clone_fresh_for_stream(
        use_fast_intra=use_fast_intra,
        use_slow_inter=True,
        use_slow_lora=True,
        use_slow_head=True,
        config_overrides={"min_support_per_class": 4, "refit_every_early": 8, "refit_epochs": 4, "use_rsi_accept_gate": False},
    )
    stream = _make_synthetic_v6_dataset(n_disrupt=5, n_normal=7, n_steps=56, seed=321)
    for rk, (sd_s, out_s) in enumerate(stream, start=1):
        ro = model.score_shot(sd_s)
        model.reveal_and_update(
            sd_s, is_disrupt=out_s["is_disrupt"], down_time=out_s["down_time"], risk_out=ro, shot_id=out_s["shot"], rank=rk
        )
    assert model.version >= 1

    rng = np.random.default_rng(777)
    sd_short, _ = _make_synthetic_v6_shot(rng, n_steps=96, is_disrupt=True)
    out_full = model.score_shot(sd_short, return_attn=True)
    assert out_full.cross_pathway_attn is not None and out_full.cross_pathway_attn.shape == (96, 5, 5)
    assert out_full.decaf_causal_attn is not None and out_full.decaf_causal_attn.shape == (96, 6, 6)
    edge_summary = summarize_decaf_causal_edges(out_full.decaf_causal_attn)
    assert "P4_Rad->P1_CQ" in edge_summary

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
        assert float(np.max(np.abs(out_pref.inter_head_delta - out_full.inter_head_delta[:t_cut]))) < 1e-5

    # Chunked 640-step shot crossing chunk_size=512 boundary with active SlowInteractionBlock!
    sd_long, _ = _make_synthetic_v6_shot(rng, n_steps=640, is_disrupt=False)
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


def test_starttime_100s_and_qa_proxy_exact_zero_diff_v6(
    pretrained_v6_model: PhysTTv6Model,
) -> None:
    model = pretrained_v6_model.clone_fresh_for_stream(ablation_mode="R2_jtext_plus_intra_only")
    sig_orig = _make_raw23_shot(t_len=450, device="EAST", start_time=1.5, with_precursor=True, seed=91)
    sd_orig = extract_phys65_v5(sig_orig, stride=STRIDE, source_scales=DEFAULT_SOURCE_SCALES)
    out_orig = model.score_shot(sd_orig)

    sig_shift = replace(sig_orig, times=sig_orig.times + 100.0, start_time=sig_orig.start_time + 100.0)
    sd_shift = extract_phys65_v5(sig_shift, stride=STRIDE, source_scales=DEFAULT_SOURCE_SCALES)
    np.testing.assert_array_equal(sd_shift.X, sd_orig.X)
    assert float(np.max(np.abs(model.score_shot(sd_shift).total_logit - out_orig.total_logit))) == 0.0

    for factor in (1.454, 0.687754, 100.0, 0.0):
        vals = sig_orig.values.copy()
        vals[:, IDX_QA_PROXY] = (vals[:, IDX_QA_PROXY].astype(np.float64) * factor).astype(np.float32)
        vals[:, IDX_MNM] = 9999.0
        sig_mod = replace(sig_orig, values=vals)
        sd_mod = extract_phys65_v5(sig_mod, stride=STRIDE, source_scales=DEFAULT_SOURCE_SCALES)
        np.testing.assert_array_equal(sd_mod.X, sd_orig.X)
        assert float(np.max(np.abs(model.score_shot(sd_mod).total_logit - out_orig.total_logit))) == 0.0


# ---------------------------------------------------------------------------
# 4. Synthetic 3rd-Tokamak Scale Invariance (`< 5e-3` feat diff, `> 0.995` corr)
# ---------------------------------------------------------------------------


def test_synthetic_third_tokamak_invariance_v6(pretrained_v6_model: PhysTTv6Model) -> None:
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
    assert float(np.max(np.abs(sd_3.X - sd_e.X))) < 5e-3

    m_r1 = pretrained_v6_model.clone_fresh_for_stream(ablation_mode="R1_jtext_frozen")
    out_e = m_r1.score_shot(sd_e)
    out_3 = m_r1.score_shot(sd_3)
    corr = float(np.corrcoef(out_e.total_logit, out_3.total_logit)[0, 1])
    assert corr > 0.995, f"3rd-tokamak zero-shot logit corr too low: {corr:.6f}"
    assert float(np.max(np.abs(out_e.total_logit - out_3.total_logit))) < 5e-2


# ---------------------------------------------------------------------------
# 5. Missing-Sensor Blackout Safety (`no_Bt`, `no_CIII`, `no_Mir`)
# ---------------------------------------------------------------------------


def test_missing_sensor_blackout_safety_v6(pretrained_v6_model: PhysTTv6Model) -> None:
    model = pretrained_v6_model.clone_fresh_for_stream(ablation_mode="R2_jtext_plus_intra_only")
    rng = np.random.default_rng(404)
    sd1, _ = _make_synthetic_v6_shot(rng, n_steps=64, is_disrupt=False)
    fm_dead = np.zeros((64, 3), dtype=np.float32)
    X_clean = sd1.X.copy()
    X_bad = sd1.X.copy()
    for idx in (*BT_MASK_FEATURE_INDICES_V5, *CIII_MASK_FEATURE_INDICES_V5, *MIR_MASK_FEATURE_INDICES_V5):
        X_clean[:, idx] = 0.0
        X_bad[:, idx] = np.nan
        X_bad[10:25, idx] = 1e9
        X_bad[25:40, idx] = -np.inf
    oc = model.score_shot(
        PhysV5ShotData(sd1.times_grid, X_clean, sd1.vde_power, sd1.coherence, fm_dead, sd1.ip_init_A, sd1.ip_band)
    )
    ob = model.score_shot(
        PhysV5ShotData(sd1.times_grid, X_bad, sd1.vde_power, sd1.coherence, fm_dead, sd1.ip_init_A, sd1.ip_band)
    )
    assert np.all(np.isfinite(ob.total_logit))
    assert float(np.max(np.abs(oc.total_logit - ob.total_logit))) < 1e-6


# ---------------------------------------------------------------------------
# 6 & 7. S1-S3 0.0 Fast Freeze + 1,500-Step Joseph-SPD Stability
# ---------------------------------------------------------------------------


def test_s1_s3_freeze_and_1500step_spd_stability_v6(pretrained_v6_model: PhysTTv6Model) -> None:
    m_r2 = pretrained_v6_model.clone_fresh_for_stream(ablation_mode="R2_jtext_plus_intra_only")
    rng = np.random.default_rng(314)

    sd, _ = _make_synthetic_v6_shot(rng, n_steps=80, is_disrupt=True)
    gate = np.ones(80, dtype=np.int8)
    gate[25:55] = 0
    out = m_r2.score_shot(sd, state_gate=gate)
    ft = out.fast_state_trace
    assert float(np.max(ft["w_fast_delta_norm"][4:25])) > 0.0
    assert float(np.max(ft["w_fast_delta_norm"][25:55])) == 0.0
    assert float(np.max(ft["b_f_delta_norm"][25:55])) == 0.0
    assert float(np.max(ft["b_p_delta_norm"][25:55])) == 0.0

    # Auto high-innovation acceleration freeze + stationary low-Ip unlock
    sd_calm, _ = _make_synthetic_v6_shot(rng, n_steps=80, is_disrupt=False)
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
    ft_sp = m_r2.score_shot(sd_spike, state_gate=None).fast_state_trace
    assert int(np.sum(ft_sp["gate_trace"][:40] == 1)) >= 15
    assert np.all(ft_sp["gate_trace"][48:] == 0)
    assert float(np.max(ft_sp["w_fast_delta_norm"][48:])) == 0.0

    # 1,500-step Joseph-SPD covariance stability (lambda_min >= 1e-4)
    sd_1500, _ = _make_synthetic_v6_shot(np.random.default_rng(1500), n_steps=1500, is_disrupt=False)
    o_1500 = m_r2.score_shot(sd_1500)
    assert np.all(np.isfinite(o_1500.total_logit))
    snap = o_1500.fast_state_trace["shot_final_quiet_state"]
    assert snap is not None
    Py, Pu = snap["P_y_final"], snap["P_u_final"]
    np.testing.assert_allclose(Py, Py.T, atol=1e-10)
    np.testing.assert_allclose(Pu, Pu.T, atol=1e-10)
    assert float(np.linalg.eigvalsh(Py).min()) >= 1e-4
    assert float(np.linalg.eigvalsh(Pu).min()) >= 1e-4


# ---------------------------------------------------------------------------
# 8. W_0 SHA-256 Immutability, Exact 5-Term Additivity & R0..R5 + R5a Isolation
# ---------------------------------------------------------------------------


def test_w0_immutability_5term_additivity_and_ablation_isolation_v6(
    pretrained_v6_model: PhysTTv6Model,
) -> None:
    rng = np.random.default_rng(707)
    sd0, _ = _make_synthetic_v6_shot(rng, n_steps=64, is_disrupt=True)
    m_r1 = pretrained_v6_model.clone_fresh_for_stream(ablation_mode="R1_jtext_frozen")
    m_r5a = pretrained_v6_model.clone_fresh_for_stream(ablation_mode="R5a_full_no_intra")
    m_r5_init = pretrained_v6_model.clone_fresh_for_stream(ablation_mode="R5_full_phystt")
    o1 = m_r1.score_shot(sd0)
    o5a = m_r5a.score_shot(sd0)
    o5 = m_r5_init.score_shot(sd0)
    assert float(np.max(np.abs(o5a.total_logit - o1.total_logit))) == 0.0
    assert float(np.max(np.abs(o1.inter_slow_lora_delta))) == 0.0
    assert float(np.max(np.abs(o1.inter_head_delta))) == 0.0
    assert float(np.max(np.abs(o5.inter_slow_lora_delta))) == 0.0
    assert float(np.max(np.abs(o5.inter_head_delta))) == 0.0

    # Online MIL stream refits: W_0 SHA-256 immutable, r_b2 grows, SlowInteractionBlock & LoRA learn!
    stream = _make_synthetic_v6_dataset(n_disrupt=10, n_normal=16, n_steps=60, seed=909)
    m_r5 = pretrained_v6_model.clone_fresh_for_stream(
        ablation_mode="R5_full_phystt",
        config_overrides={
            "rsi_cap_n0": 8,
            "rsi_cap_ns": 12.0,
            "rsi_cap_nmax": 24,
            "min_support_per_class": 4,
            "refit_every_early": 8,
            "refit_epochs": 5,
            "refit_epochs_max": 7,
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
        sum3 = rout.jtext_core_logit + rout.inter_lora_delta + rout.intra_fast_delta
        assert float(np.max(np.abs(sum3 - rout.total_logit))) < 1e-6
        upd = m_r5.reveal_and_update(
            sd, is_disrupt=out["is_disrupt"], down_time=out["down_time"], risk_out=rout, shot_id=out["shot"], rank=rank
        )
        if upd["refit_happened"]:
            ranks_seen.append(m_r5.active_lora_ranks)

    assert len(ranks_seen) >= 2
    assert ranks_seen[0] == (0, m_r5.cfg.lora_rank_b2_min)
    assert ranks_seen[-1][0] == 0 and ranks_seen[-1][1] > m_r5.cfg.lora_rank_b2_min
    assert m_r5.frozen_backbone_fingerprint() == fp_init

    # Verify BOTH LoRA AND SlowInteractionBlock moved off zero & produce non-zero deltas!
    o_after = m_r5.score_shot(stream[-1][0])
    assert float(np.max(np.abs(o_after.inter_slow_lora_delta))) > 0.0
    assert float(np.max(np.abs(o_after.inter_head_delta))) > 0.0
    assert float(m_r5.net.head.slow_int_out.weight.detach().abs().max().item()) > 0.0
    assert float(m_r5.net.head.slow_int_pair_out.weight.detach().abs().max().item()) > 0.0

    # Verify R4 keeps lora_B == 0.0 bit-identically
    m_r4 = pretrained_v6_model.clone_fresh_for_stream(
        ablation_mode="R4_jtext_intra_plus_rsi_head_only",
        config_overrides={"min_support_per_class": 4, "refit_every_early": 8, "refit_epochs": 4, "use_rsi_accept_gate": False},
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
    assert float(np.max(np.abs(m_r4.score_shot(stream[-1][0]).inter_slow_lora_delta))) == 0.0

    # All 7 ablation modes preserve exact 5-term additivity
    for mode in ABLATION_MODES:
        mc = pretrained_v6_model.clone_fresh_for_stream(ablation_mode=mode)
        om = mc.score_shot(stream[0][0])
        sum5 = (
            om.source_core_logit
            + om.intra_baseline_calib
            + om.intra_ttt_surprise
            + om.inter_slow_lora_delta
            + om.inter_head_delta
        )
        assert float(np.max(np.abs(sum5 - om.total_logit))) < 1e-6


# ---------------------------------------------------------------------------
# 9. Shot-Level MIL LogMeanExp & OpTPR@15%FPR Mathematical Verification
# ---------------------------------------------------------------------------


def test_shot_level_mil_helpers_and_gradient_flow() -> None:
    z = torch.tensor([-2.0, -2.0, -2.0, 4.0, -1.5, -1.5], dtype=torch.float32, requires_grad=True)
    seg = torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.long)
    lme, cnt = _segment_log_mean_exp(z, seg, n_segs=2, beta=2.5)
    assert cnt.tolist() == [4.0, 2.0]
    # Constant segment returns exact value regardless of window count!
    assert abs(float(lme[1].item()) - (-1.5)) < 1e-5
    # Spike-dominated segment sits strictly between mean and max, with highest gradient on the spike!
    assert -0.5 < float(lme[0].item()) < 4.0
    lme.sum().backward()
    assert z.grad is not None
    assert float(z.grad[3].item()) > 0.99
    assert float(z.grad[0].item()) < 0.01

    # Exact OpTPR@15%FPR check
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    sc = np.array([5.0, 4.0, 3.0, 0.5, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0])
    tpr15 = _compute_tpr_at_fpr_np(y, sc, alpha=0.15)
    assert 0.70 <= tpr15 <= 0.80


# ---------------------------------------------------------------------------
# 10. RTX 3070 CUDA Latency (< 12 ms / 300 steps), VRAM (< 2.5 GB), Refit (< 3 s) & T6
# ---------------------------------------------------------------------------


def test_cuda_speed_vram_mil_refit_t6_and_save_load_v6(
    pretrained_v6_model: PhysTTv6Model, tmp_path: Path
) -> None:
    assert torch.cuda.is_available(), "RTX 3070 CUDA device is required for PhysTT-v6 telemetry verification"

    ckpt = tmp_path / "phystt_v6.pt"
    pretrained_v6_model.save(ckpt)
    model = PhysTTv6Model.load(
        ckpt,
        ablation_mode="R5_full_phystt",
        config_overrides={
            "min_support_per_class": 4,
            "refit_every_early": 10,
            "refit_epochs": 14,
            "refit_epochs_max": 18,
            "use_rsi_accept_gate": False,
        },
    )
    assert model.device.type == "cuda"
    assert model.frozen_backbone_fingerprint() == pretrained_v6_model.frozen_backbone_fingerprint()

    rng = np.random.default_rng(2025)
    sd_300, _ = _make_synthetic_v6_shot(rng, n_steps=300, is_disrupt=False)
    o_orig = pretrained_v6_model.clone_fresh_for_stream(ablation_mode="R5_full_phystt").score_shot(sd_300)
    o_load = model.score_shot(sd_300)
    np.testing.assert_allclose(o_load.total_logit, o_orig.total_logit, atol=1e-6)

    # Trigger 1 MIL refit first so latency benchmark measures ACTIVE SlowInteractionBlock + Block-2 LoRA!
    tcfg = ThresholdConfig(policy_name="T6_smooth_oof_logit_pid", use_regime_bands=False)
    policy = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg,
        source_peaks=model.source_normal_peaks_,
        source_normal_mean=model.source_normal_mean_,
        source_normal_std=model.source_normal_std_,
    )
    stream = _make_synthetic_v6_dataset(n_disrupt=10, n_normal=14, n_steps=64, seed=555)
    refit_times: list[float] = []
    recal_counts: list[int] = []

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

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

    assert model.version >= 1
    assert len(refit_times) >= 1
    assert max(refit_times) < 3.0, f"Cached-H1 3-Fold OOF MIL refit too slow: {max(refit_times):.2f} s"
    assert sum(recal_counts) > 0

    # Benchmark 300-step ACTIVE R5 (LoRA + SlowInteractionBlock + L2) CUDA latency & peak VRAM!
    for _ in range(3):
        model.score_shot(sd_300)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_runs = 10
    for _ in range(n_runs):
        model.score_shot(sd_300)
    torch.cuda.synchronize()
    ms_per_300 = (time.perf_counter() - t0) * 1000.0 / n_runs
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024.0**3))
    assert ms_per_300 < 12.0, f"300-step active R5 CUDA inference too slow: {ms_per_300:.2f} ms (bar < 12 ms)"
    assert peak_vram_gb < 2.5, f"Peak VRAM too high: {peak_vram_gb:.2f} GB"

    # Legacy 51-col OOF scorer parity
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

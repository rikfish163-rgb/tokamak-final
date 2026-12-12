"""Comprehensive unit & RTX 3070 CUDA benchmark tests for `PhysTT-PLE` (`phys_transformer_ple.py`, v4).

Verifies all mandatory scientific, architectural, and systems invariants:
  1. Tail-focused J-TEXT `PhysPLE` quantile knots (`51 x 9`, strictly increasing), 6th `[PHYS_PRIOR]`
     token, exact `24-dim TempCtx` (`250 ms` horizon) numpy-vs-torch & prefix parity, and exact
     parameter disjointness across `frozen_backbone` / `slow_lora` / `slow_head`.
  2. Strict zero-lookahead prefix truncation (`< 1e-5`) across all 6 layers (short & 640-step chunked).
  3. `+100 s` `StartTime` invariance (`0.0` diff) + `no_Bt/no_CIII/no_Mir` NaN/Inf blackout safety.
  4. 1,500-step long-shot Kalman Joseph-SPD covariance stability + zero left-pad shortcut.
  5. `S1–S3` bit-identical freeze of Layer 3 fast weights (`0.0` delta) + `gamma <= 1, beta >= 0`.
  6. Shot-1 `B=0` Nested LoRA & `fc2=0` Slow Head exact identity (`0.0` diff) + exact additivity.
  7. 100% SHA-256 immutability of `ple_knots` + Block 1 & Block 2 `W_0` across Inter-Shot RSI refits,
     `R0..R5 + R5a` ablation isolation, and nested rank growth `r_b1: 0 -> 16`, `r_b2: 6 -> 24`.
  8. Strictly positive `MonotonePLESpline` gradient (`> 0` for `+1`, `< 0` for `-1`, `0.0` for `0`).
  9. RTX 3070 CUDA latency (`< 30 ms` / 300-step shot), 3-Fold OOF refit speed (`< 3.0 s`), and
     peak VRAM (`< 1.2 GB`).
  10. Full `T6_smooth_oof_logit_pid` end-to-end recalibration + `save/load` + drop-in `v3` API parity.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import torch

from phys_sota.phys_transformer_ple import (
    ABLATION_MODES,
    BT_MASK_FEATURE_INDICES,
    CIII_MASK_FEATURE_INDICES,
    MIR_MASK_FEATURE_INDICES,
    N_PLE_BINS,
    N_TEMP_CTX_DIM,
    N_TOKENS_PLE,
    PATHWAY_SIZES,
    PhysTTConfig,
    PhysTTFastSlowModel,
    PhysTTPLEConfig,
    PhysTTPLEModel,
    build_phystt_model,
    compute_causal_temp_ctx_np,
    compute_causal_temp_ctx_torch,
    phystt_rsi_schedule,
)
from phys_sota.physics_features import (
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
    MONOTONE_CONSTRAINTS,
    N_FEATURES,
    PhysicsShotData,
)
from phys_sota.thresholds_multi import ThresholdConfig, make_threshold_policy


def _make_synthetic_shot(
    rng: np.random.Generator,
    *,
    n_steps: int = 80,
    is_disrupt: bool = False,
    start_time: float = 0.20,
    dt_sec: float = 0.005,
    ip_band: str = "mid",
    fault_masks: np.ndarray | None = None,
) -> Tuple[PhysicsShotData, Dict[str, Any]]:
    times = start_time + np.arange(n_steps, dtype=np.float64) * dt_sec
    X = rng.normal(0.0, 0.30, size=(n_steps, N_FEATURES)).astype(np.float32)
    mono = np.asarray(MONOTONE_CONSTRAINTS, dtype=np.float32)
    X[:, mono > 0] = np.abs(X[:, mono > 0]) * 0.4

    down_time = None
    if is_disrupt:
        ramp_len = min(28, max(8, n_steps // 3))
        ramp = np.linspace(0.0, 3.6, ramp_len, dtype=np.float32)
        for j, m in enumerate(MONOTONE_CONSTRAINTS):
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
    sd = PhysicsShotData(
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
    n_steps: int = 70,
    seed: int = 42,
) -> List[Tuple[PhysicsShotData, Dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    bands = ("low", "mid", "high")
    shots: List[Tuple[PhysicsShotData, Dict[str, Any]]] = []
    for i in range(n_disrupt + n_normal):
        sd, out = _make_synthetic_shot(
            rng,
            n_steps=n_steps,
            is_disrupt=(i < n_disrupt),
            start_time=0.10 + 0.02 * i,
            ip_band=bands[i % 3],
        )
        out["shot"] = 1000 + i
        shots.append((sd, out))
    rng.shuffle(shots)
    return shots


@pytest.fixture(scope="module")
def pretrained_ple_model() -> PhysTTPLEModel:
    cfg = PhysTTPLEConfig(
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
    model = PhysTTPLEModel(config=cfg)
    jtext_train = _make_synthetic_dataset(n_disrupt=12, n_normal=18, n_steps=65, seed=101)
    jtext_val = _make_synthetic_dataset(n_disrupt=4, n_normal=6, n_steps=65, seed=202)
    info = model.fit_source(jtext_train, val_shots=jtext_val)
    assert info["n_source_shots"] == 30
    return model


def test_ple_knots_6tokens_tempctx_and_disjointness(pretrained_ple_model: PhysTTPLEModel) -> None:
    assert N_FEATURES == 51
    assert PATHWAY_SIZES == (12, 12, 8, 10, 9)
    assert N_PLE_BINS == 8
    assert N_TOKENS_PLE == 6
    assert N_TEMP_CTX_DIM == 24
    assert PhysTTConfig is PhysTTPLEConfig
    assert PhysTTFastSlowModel is PhysTTPLEModel

    # Verify J-TEXT PLE knots are strictly increasing along all 9 quantile knots for all 51 features
    knots = pretrained_ple_model.net.tokenizer.ple_knots.detach().cpu().numpy()
    assert knots.shape == (51, 9)
    assert np.all(np.diff(knots, axis=1) >= 0.019)

    # Verify TempCtx numpy vs torch equivalence and exact prefix truncation (0.0 diff!)
    rng = np.random.default_rng(123)
    p_np = rng.normal(0.0, 1.0, size=(120, 5)).astype(np.float32)
    g_np = p_np.sum(axis=1).astype(np.float32)
    tc_np = compute_causal_temp_ctx_np(p_np, g_np)
    tc_th = compute_causal_temp_ctx_torch(
        torch.from_numpy(p_np[None]), torch.from_numpy(g_np[None])
    )[0].numpy()
    assert tc_np.shape == (120, 24)
    np.testing.assert_allclose(tc_np, tc_th, atol=1e-5)
    for cut in (1, 7, 25, 55, 90):
        tc_sub = compute_causal_temp_ctx_np(p_np[:cut], g_np[:cut])
        assert float(np.max(np.abs(tc_sub - tc_np[:cut]))) == 0.0
    # Verify exact window-invariance (`0.0` diff!) on `L=24` (T6 OOF segment) & `L=32` windows!
    for win_L in (24, 32):
        for idx_t in (0, 5, 23, 40, 95):
            lo = max(0, idx_t - win_L + 1)
            sc = win_L - (idx_t - lo + 1)
            pw = np.concatenate([np.repeat(p_np[:1], sc, axis=0), p_np[lo : idx_t + 1]], axis=0)
            gw = np.concatenate([np.repeat(g_np[:1], sc, axis=0), g_np[lo : idx_t + 1]], axis=0)
            tc_win_last = compute_causal_temp_ctx_np(pw, gw)[-1]
            assert float(np.max(np.abs(tc_win_last - tc_np[idx_t]))) < 1e-6

    audit = pretrained_ple_model.audit_parameter_disjointness()
    assert audit["disjoint"] is True
    assert 150_000 <= audit["n_total_params"] <= 280_000, f"Unexpected param count: {audit}"
    for name, p in pretrained_ple_model.net.parameter_groups()["frozen_backbone"]:
        assert p.requires_grad is False, f"Frozen param {name} still requires_grad!"

    # Verify exact mathematical equivalence of `forward_last_step` vs full `forward[:, -1:]`!
    pretrained_ple_model.net.eval()
    with torch.no_grad():
        h_rand = torch.randn(4, 32, N_TOKENS_PLE, pretrained_ple_model.cfg.d_model, device=pretrained_ple_model.device)
        alibi = pretrained_ple_model.net._get_alibi_bias(32, valid_mask=None)
        h_full, _ = pretrained_ple_model.net.block2(h_rand, alibi, active_rank=8, use_slow_gate=True)
        h_last = pretrained_ple_model.net.block2.forward_last_step(
            h_rand, alibi[:, :, -1:, :], active_rank=8, use_slow_gate=True
        )
        assert float((h_full[:, -1:, :, :] - h_last).abs().max().item()) < 1e-5


@pytest.mark.parametrize("use_fast_intra", [False, True])
def test_strict_zero_lookahead_prefix_truncation_ple(
    pretrained_ple_model: PhysTTPLEModel, use_fast_intra: bool
) -> None:
    model = pretrained_ple_model.clone_fresh_for_stream(
        use_fast_intra=use_fast_intra,
        use_slow_inter=False,
    )
    rng = np.random.default_rng(777)
    sd_full, _ = _make_synthetic_shot(rng, n_steps=96, is_disrupt=True)
    out_full = model.score_shot(sd_full, tau_watch=0.5, return_attn=True)
    assert out_full.cross_pathway_attn is not None
    assert out_full.cross_pathway_attn.shape == (96, 5, 5)
    np.testing.assert_allclose(out_full.cross_pathway_attn.sum(axis=-1), 1.0, atol=1e-5)

    for t_cut in (1, 8, 21, 32, 55, 77):
        sd_pref = PhysicsShotData(
            sd_full.times_grid[:t_cut],
            sd_full.X[:t_cut],
            sd_full.vde_power[:t_cut],
            sd_full.coherence[:t_cut],
            sd_full.fault_masks[:t_cut],
            sd_full.ip_init_A,
            sd_full.ip_band,
        )
        out_pref = model.score_shot(sd_pref, tau_watch=0.5)
        assert float(np.max(np.abs(out_pref.total_logit - out_full.total_logit[:t_cut]))) < 1e-5
        assert float(np.max(np.abs(out_pref.jtext_core_logit - out_full.jtext_core_logit[:t_cut]))) < 1e-5

    # Chunked long-shot prefix parity across chunk_size=512 boundary
    sd_long, _ = _make_synthetic_shot(rng, n_steps=640, is_disrupt=False)
    out_long = model.score_shot(sd_long, tau_watch=0.5)
    for t_cut in (200, 512, 545):
        sd_p = PhysicsShotData(
            sd_long.times_grid[:t_cut],
            sd_long.X[:t_cut],
            sd_long.vde_power[:t_cut],
            sd_long.coherence[:t_cut],
            sd_long.fault_masks[:t_cut],
            sd_long.ip_init_A,
            sd_long.ip_band,
        )
        out_p = model.score_shot(sd_p, tau_watch=0.5)
        assert float(np.max(np.abs(out_p.total_logit - out_long.total_logit[:t_cut]))) < 1e-5


def test_starttime_invariance_blackout_and_1500step_stability(
    pretrained_ple_model: PhysTTPLEModel,
) -> None:
    model = pretrained_ple_model.clone_fresh_for_stream(ablation_mode="R2_jtext_plus_intra_only")
    rng = np.random.default_rng(888)
    sd1, _ = _make_synthetic_shot(rng, n_steps=64, is_disrupt=False, start_time=0.10)
    sd2 = PhysicsShotData(
        sd1.times_grid + 100.0,
        sd1.X.copy(),
        sd1.vde_power.copy(),
        sd1.coherence.copy(),
        sd1.fault_masks.copy(),
        sd1.ip_init_A,
        sd1.ip_band,
    )
    assert float(np.max(np.abs(model.score_shot(sd1).total_logit - model.score_shot(sd2).total_logit))) == 0.0

    # Blackout safety (NaN/Inf/1e9 in dead Bt/CIII/Mir channels)
    fm_dead = np.zeros((64, 3), dtype=np.float32)
    X_clean = sd1.X.copy()
    X_bad = sd1.X.copy()
    for idx in (*BT_MASK_FEATURE_INDICES, *CIII_MASK_FEATURE_INDICES, *MIR_MASK_FEATURE_INDICES):
        X_clean[:, idx] = 0.0
        X_bad[:, idx] = np.nan
        X_bad[10:25, idx] = 1e9
        X_bad[25:40, idx] = -np.inf
    oc = model.score_shot(PhysicsShotData(sd1.times_grid, X_clean, sd1.vde_power, sd1.coherence, fm_dead, sd1.ip_init_A, sd1.ip_band))
    ob = model.score_shot(PhysicsShotData(sd1.times_grid, X_bad, sd1.vde_power, sd1.coherence, fm_dead, sd1.ip_init_A, sd1.ip_band))
    assert np.all(np.isfinite(ob.total_logit))
    assert float(np.max(np.abs(oc.total_logit - ob.total_logit))) < 1e-6

    # 1,500-step long-shot Joseph-SPD stability
    sd_1500, _ = _make_synthetic_shot(rng, n_steps=1500, is_disrupt=False)
    o_1500 = model.score_shot(sd_1500, tau_watch=5.0)
    assert np.all(np.isfinite(o_1500.total_logit))
    assert np.isfinite(o_1500.jtext_contribution_share)
    snap = o_1500.fast_state_trace["shot_final_quiet_state"]
    assert snap is not None and np.all(np.isfinite(snap["W_final"]))


def test_s1_s3_freeze_shot1_identity_and_monotone_ple_gradient(
    pretrained_ple_model: PhysTTPLEModel,
) -> None:
    # 1. S1-S3 bit-identical freeze
    m_r2 = pretrained_ple_model.clone_fresh_for_stream(ablation_mode="R2_jtext_plus_intra_only")
    rng = np.random.default_rng(314)
    sd, _ = _make_synthetic_shot(rng, n_steps=80, is_disrupt=True)
    gate = np.ones(80, dtype=np.int8)
    gate[25:55] = 0
    out = m_r2.score_shot(sd, state_gate=gate, tau_watch=0.0)
    ft = out.fast_state_trace
    assert float(np.max(ft["w_fast_delta_norm"][4:25])) > 0.0
    assert float(np.max(ft["w_fast_delta_norm"][25:55])) == 0.0
    assert float(np.max(ft["b_fast_delta_norm"][25:55])) == 0.0
    assert float(np.max(ft["gamma_delta_norm"][25:55])) == 0.0
    assert float(np.max(ft["beta_delta_norm"][25:55])) == 0.0
    assert float(np.max(ft["gamma_trace"])) <= 1.0 + 1e-6
    assert float(np.min(ft["beta_trace"])) >= 0.0
    assert float(np.min(ft["surprise_trace"])) >= 0.0

    # 2. Shot-1 exact identity + additivity
    m_r1 = pretrained_ple_model.clone_fresh_for_stream(ablation_mode="R1_jtext_frozen")
    m_r5a = pretrained_ple_model.clone_fresh_for_stream(ablation_mode="R5a_full_no_intra")
    m_r5 = pretrained_ple_model.clone_fresh_for_stream(ablation_mode="R5_full_phystt")
    o1 = m_r1.score_shot(sd, tau_watch=1.0)
    o5a = m_r5a.score_shot(sd, tau_watch=1.0)
    o5 = m_r5.score_shot(sd, tau_watch=1.0)
    assert float(np.max(np.abs(o5a.total_logit - o1.total_logit))) == 0.0
    assert float(np.max(np.abs(o5a.inter_lora_delta))) == 0.0
    for o in (o1, o5a, o5):
        assert float(np.max(np.abs((o.jtext_core_logit + o.inter_lora_delta + o.intra_fast_delta) - o.total_logit))) < 1e-10

    # 3. Strictly positive MonotonePLESpline gradient (both inside PLE bins AND in extreme tail!)
    net = pretrained_ple_model.net
    net.eval()
    for test_val in (0.0, 5.5):  # 0.0 = interior PLE bins; 5.5 = beyond q99 unbounded tail!
        x = torch.full((2, 8, N_FEATURES), test_val, dtype=torch.float32, device=pretrained_ple_model.device, requires_grad=True)
        pd = net.tokenizer.encode_ple_and_monotone_prior(x, fault_masks=None)
        pd["g_ple_0"].sum().backward()
        assert x.grad is not None
        gm = x.grad.mean(dim=(0, 1)).detach().cpu().numpy()
        for j, m_sign in enumerate(MONOTONE_CONSTRAINTS):
            if m_sign == 1:
                assert gm[j] > 0.0, f"Monotone +1 feature {j} at val={test_val} had grad {gm[j]}"
            elif m_sign == -1:
                assert gm[j] < 0.0, f"Monotone -1 feature {j} at val={test_val} had grad {gm[j]}"
            else:
                assert gm[j] == 0.0, f"Bipolar feature {j} at val={test_val} had non-zero grad {gm[j]}"


def test_nested_rank_growth_sha256_immutability_and_ablation_isolation(
    pretrained_ple_model: PhysTTPLEModel,
) -> None:
    # 1. Verify schedule curve: N<=55 -> (0, 6); N=300 -> intermediate; N>=950 -> (16, 24)
    cfg_s = PhysTTPLEConfig()
    s0 = phystt_rsi_schedule(40, cfg_s)
    smid = phystt_rsi_schedule(300, cfg_s)
    smax = phystt_rsi_schedule(1000, cfg_s)
    assert (s0["r_b1"], s0["r_b2"]) == (0, 6)
    assert 4 <= smid["r_b1"] < 16 and 6 < smid["r_b2"] < 24
    assert (smax["r_b1"], smax["r_b2"]) == (16, 24)

    # 2. Verify online stream crosses N > rsi_cap_n0 (set n0=10 in test) so Block 1 + Block 2 LoRA BOTH unlock,
    #    while Frozen J-TEXT Backbone + PLE knots remain 100% SHA-256 immutable!
    stream = _make_synthetic_dataset(n_disrupt=10, n_normal=16, n_steps=60, seed=909)
    m_r5 = pretrained_ple_model.clone_fresh_for_stream(
        ablation_mode="R5_full_phystt",
        config_overrides=dict(
            rsi_cap_n0=8,
            rsi_cap_ns=12.0,
            rsi_cap_nmax=24,
            min_support_per_class=4,
            refit_every_early=8,
            refit_epochs=3,
            refit_epochs_max=4,
            use_rsi_accept_gate=False,
        ),
    )
    fp_init = m_r5.frozen_backbone_fingerprint()
    ranks_seen: List[Tuple[int, int]] = []
    for rank, (sd, out) in enumerate(stream, start=1):
        rout = m_r5.score_shot(sd, tau_watch=0.5)
        assert float(np.max(np.abs((rout.jtext_core_logit + rout.inter_lora_delta + rout.intra_fast_delta) - rout.total_logit))) < 1e-10
        upd = m_r5.reveal_and_update(
            sd, is_disrupt=out["is_disrupt"], down_time=out["down_time"], risk_out=rout, shot_id=out["shot"], rank=rank
        )
        if upd["refit_happened"]:
            ranks_seen.append(m_r5.active_lora_ranks)

    assert len(ranks_seen) >= 2
    assert ranks_seen[0][0] == 0 and ranks_seen[0][1] == 6, f"Expected N<=8 refit at (0, 6), got {ranks_seen[0]}"
    assert ranks_seen[-1][0] > 0 and ranks_seen[-1][1] > 6, f"Expected N>8 refit to grow nested ranks, got {ranks_seen}"
    assert m_r5.frozen_backbone_fingerprint() == fp_init, "Frozen J-TEXT Backbone or PLE knots mutated!"

    # Verify BOTH Block 1 and Block 2 LoRA B weights moved from 0, AND R4 keeps ALL LoRA B == 0!
    g_r5 = m_r5.net.parameter_groups()
    b1_norm = sum(float(p.detach().abs().max().item()) for n, p in g_r5["slow_lora"] if n.startswith("block1.") and ".lora_B" in n)
    b2_norm = sum(float(p.detach().abs().max().item()) for n, p in g_r5["slow_lora"] if n.startswith("block2.") and ".lora_B" in n)
    assert b1_norm > 0.0 and b2_norm > 0.0

    m_r4 = pretrained_ple_model.clone_fresh_for_stream(
        ablation_mode="R4_jtext_intra_plus_rsi_head_only",
        config_overrides=dict(min_support_per_class=4, refit_every_early=8, refit_epochs=3, use_rsi_accept_gate=False),
    )
    for rank, (sd, out) in enumerate(stream[:16], start=1):
        rout = m_r4.score_shot(sd, tau_watch=0.5)
        m_r4.reveal_and_update(sd, is_disrupt=out["is_disrupt"], down_time=out["down_time"], risk_out=rout, shot_id=out["shot"], rank=rank)
    assert m_r4.version >= 1
    assert m_r4.frozen_backbone_fingerprint() == fp_init
    r4_lora_b = sum(float(p.detach().abs().max().item()) for n, p in m_r4.net.parameter_groups()["slow_lora"] if ".lora_B" in n)
    assert r4_lora_b == 0.0

    for mode in ABLATION_MODES:
        mc = pretrained_ple_model.clone_fresh_for_stream(ablation_mode=mode)
        om = mc.score_shot(stream[0][0], tau_watch=0.5)
        assert np.all(np.isfinite(om.total_logit))


def test_cuda_latency_refit_speed_vram_and_t6_recalibration(
    pretrained_ple_model: PhysTTPLEModel, tmp_path
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")

    ckpt = tmp_path / "phystt_ple_v4.pt"
    pretrained_ple_model.save(ckpt)
    model = PhysTTPLEModel.load(
        ckpt,
        ablation_mode="R5_full_phystt",
        config_overrides=dict(
            device="cuda",
            rsi_cap_n0=12,  # Ensure active Block 1 + Block 2 LoRA is benchmarked!
            min_support_per_class=6,
            refit_every_early=24,
            refit_epochs=10,
            refit_epochs_max=10,
            refit_batch_size=512,
        ),
    )
    assert model.frozen_backbone_fingerprint() == pretrained_ple_model.frozen_backbone_fingerprint()

    rng = np.random.default_rng(2026)
    sd300, _ = _make_synthetic_shot(rng, n_steps=300, is_disrupt=False)
    _ = model.score_shot(sd300, tau_watch=1.0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(10):
        _ = model.score_shot(sd300, tau_watch=1.0)
    torch.cuda.synchronize()
    ms_per_shot = ((time.perf_counter() - t0) * 1000.0) / 10.0
    vram_score_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    assert ms_per_shot < 30.0, f"300-step score_shot too slow: {ms_per_shot:.2f} ms"
    assert vram_score_mb < 1200.0, f"Inference VRAM too high: {vram_score_mb:.1f} MB"

    tcfg = ThresholdConfig(policy_name="T6_smooth_oof_logit_pid")
    policy = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg,
        source_peaks=model.source_normal_peaks_,
        source_normal_mean=model.source_normal_mean_,
        source_normal_std=model.source_normal_std_,
    )

    stream30 = _make_synthetic_dataset(n_disrupt=12, n_normal=18, n_steps=80, seed=404)
    torch.cuda.reset_peak_memory_stats()
    refit_ms = None
    recal_total = 0
    for rank, (sd, out) in enumerate(stream30, start=1):
        lock_info = policy.lock(rank, ip_band=sd.ip_band)
        rout = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=float(lock_info["tau_watch"]))
        tres = policy.score_shot(
            rout.total_logit,
            sd.times_grid,
            vde_power=sd.vde_power,
            coherence=sd.coherence,
            vde_gamma=sd.vde_gamma,
            ip_band=sd.ip_band,
            start_time=float(sd.times_grid[0]),
        )
        policy.reveal_and_update(
            is_disrupt=out["is_disrupt"],
            peak_margin=float(tres.peak_margin),
            triggered=(tres.alarm_time is not None),
            ip_band=sd.ip_band,
            rank=rank,
            shot_id=out["shot"],
            times=sd.times_grid if not out["is_disrupt"] else None,
            scores=rout.total_logit if not out["is_disrupt"] else None,
            X=sd.X if not out["is_disrupt"] else None,
            vde_power=sd.vde_power if not out["is_disrupt"] else None,
            coherence=sd.coherence if not out["is_disrupt"] else None,
            vde_gamma=sd.vde_gamma if not out["is_disrupt"] else None,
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
            ip_band=sd.ip_band,
        )
        if upd["refit_happened"] or upd.get("rsi_gate_accepted") is not None:
            torch.cuda.synchronize()
            refit_ms = (time.perf_counter() - t_r0) * 1000.0
            if upd["refit_happened"]:
                recal_total += int(policy.recalibrate(model.make_oof_scorer(), int(upd["version"])))
    vram_refit_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    assert refit_ms is not None
    assert refit_ms < 3000.0, f"3-Fold OOF refit exceeded 3.0s limit: {refit_ms:.1f} ms"
    assert vram_refit_mb < 1200.0, f"Refit VRAM exceeded 1.2 GB limit: {vram_refit_mb:.1f} MB"
    assert recal_total > 0
    assert model.frozen_backbone_fingerprint() == pretrained_ple_model.frozen_backbone_fingerprint()


def test_r0_east_only_ple_runs_cleanly_under_vram_budget() -> None:
    cfg = PhysTTPLEConfig.for_ablation(
        "R0_east_only",
        min_support_per_class=3,
        refit_every_early=8,
        refit_epochs=3,
    )
    m_r0 = build_phystt_model(config=cfg)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    stream = _make_synthetic_dataset(n_disrupt=6, n_normal=8, n_steps=50, seed=707)
    for rank, (sd, out) in enumerate(stream, start=1):
        rout = m_r0.score_shot(sd, tau_watch=0.0)
        m_r0.reveal_and_update(sd, is_disrupt=out["is_disrupt"], down_time=out["down_time"], risk_out=rout, shot_id=out["shot"], rank=rank)
    assert m_r0.version >= 1
    if torch.cuda.is_available():
        assert (torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) < 1000.0

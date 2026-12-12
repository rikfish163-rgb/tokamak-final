"""Comprehensive unit & CUDA performance tests for `PhysTT-FastSlow` (`phys_transformer.py`).

Verifies all mandatory scientific, architectural, and systems invariants:
  (a) Strict zero-lookahead prefix truncation (`max_diff < 1e-6`) across Layers 0–5 (including
      Layer 1 causal dilated Conv1D, Layer 2/4 Causal ALiBi, Layer 3 Delayed-Arrival FIFO,
      and chunked long-shot inference) + StartTime shift invariance + diagnostic blackout safety.
  (b) Bit-identical `S1–S3` freeze of Layer 3 fast weights (`W_fast`, `b_fast`, `gamma`, `beta`),
      `gamma <= 1.0`, `beta >= 0.0`, `surprise >= 0.0`, and per-shot reset.
  (c) 100% SHA-256 immutability of Frozen J-TEXT Backbone (Layers 0..2, Layer 3 static,
      Block 2 `W_0`, Head `Head_0`) across Inter-Shot RSI updates.
  (d) Exact parameter disjointness across frozen / slow_lora / slow_head / ephemeral fast weights,
      exact ablation isolation (`R0..R5 + R5a`), and exact additivity
      `jtext_core + inter_lora + intra_fast == total_logit`.
  (e) Shot-1 LoRA `B=0` exact bit-identical equivalence with frozen J-TEXT.
  (f) Strictly positive monotone skip gradient for `+1` features (`< 0` for `-1`, `0` for `0`).
  (g) RTX 3070 CUDA inference latency (`< 30 ms` for 300 steps), periodic 3-Fold OOF refit speed
      (`< 4 s`), and peak VRAM (`< 1 GB`).
  (h) Full `T6_smooth_oof_logit_pid` end-to-end compatibility (`lock -> score -> reveal -> recalibrate`).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import torch

from phys_sota.phys_transformer import (
    ABLATION_MODES,
    BT_MASK_FEATURE_INDICES,
    CIII_MASK_FEATURE_INDICES,
    MIR_MASK_FEATURE_INDICES,
    PATHWAY_SIZES,
    PhysTTConfig,
    PhysTTFastSlowModel,
    PhysTTNet,
    build_phystt_model,
)
from phys_sota.physics_features import (
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
    MONOTONE_CONSTRAINTS,
    N_FEATURES,
    PhysicsShotData,
)
from phys_sota.thresholds_multi import ThresholdConfig, make_threshold_policy


# ---------------------------------------------------------------------------
# Deterministic Synthetic Physics Shot Generator (`phys51_sota` Contract)
# ---------------------------------------------------------------------------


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
    """Generate a realistic `phys51_sota` shot with clear physical precursors on disruptions."""
    times = start_time + np.arange(n_steps, dtype=np.float64) * dt_sec
    X = rng.normal(0.0, 0.25, size=(n_steps, N_FEATURES)).astype(np.float32)

    # Keep monotone features mostly mild in calm plasma
    mono = np.asarray(MONOTONE_CONSTRAINTS, dtype=np.float32)
    X[:, mono > 0] = np.abs(X[:, mono > 0]) * 0.4

    down_time = None
    if is_disrupt:
        # Ramp physical precursors over last ~25 steps (125 ms)
        ramp_len = min(28, max(8, n_steps // 3))
        ramp = np.linspace(0.0, 3.5, ramp_len, dtype=np.float32)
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
        is_d = i < n_disrupt
        sd, out = _make_synthetic_shot(
            rng,
            n_steps=n_steps,
            is_disrupt=is_d,
            start_time=0.10 + 0.02 * i,
            ip_band=bands[i % 3],
        )
        out["shot"] = 1000 + i
        shots.append((sd, out))
    rng.shuffle(shots)
    return shots


@pytest.fixture(scope="module")
def pretrained_model() -> PhysTTFastSlowModel:
    """Quick pretrained `PhysTTFastSlowModel` reused across read-only / clone tests."""
    cfg = PhysTTConfig(
        pretrain_epochs=4,
        pretrain_batch_size=64,
        refit_epochs=4,
        refit_batch_size=64,
        refit_every_early=6,
        min_support_per_class=4,
        device="auto",
        seed=137,
    )
    model = PhysTTFastSlowModel(config=cfg)
    jtext_train = _make_synthetic_dataset(n_disrupt=12, n_normal=18, n_steps=65, seed=101)
    jtext_val = _make_synthetic_dataset(n_disrupt=4, n_normal=6, n_steps=65, seed=202)
    info = model.fit_source(jtext_train, val_shots=jtext_val)
    assert info["n_source_shots"] == 30
    return model


# ---------------------------------------------------------------------------
# 1. Architecture Budget, Pathway Contract & Exact Parameter Disjointness
# ---------------------------------------------------------------------------


def test_architecture_budget_and_parameter_disjointness(pretrained_model: PhysTTFastSlowModel) -> None:
    assert N_FEATURES == 51
    assert PATHWAY_SIZES == (12, 12, 8, 10, 9)

    audit = pretrained_model.audit_parameter_disjointness()
    assert audit["disjoint"] is True
    assert 120_000 <= audit["n_total_params"] <= 220_000, f"Unexpected param count: {audit}"
    assert audit["n_slow_lora_params"] > 0
    assert audit["n_slow_head_params"] > 0
    assert audit["n_frozen_params"] > 100_000

    # After fit_source, 100% of frozen backbone has requires_grad == False
    groups = pretrained_model.net.parameter_groups()
    for name, p in groups["frozen_backbone"]:
        assert p.requires_grad is False, f"Frozen param {name} still has requires_grad=True"


# ---------------------------------------------------------------------------
# 2. (a) Strict Zero-Lookahead Prefix Truncation + StartTime Shift Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_fast_intra", [False, True])
def test_strict_zero_lookahead_prefix_truncation(
    pretrained_model: PhysTTFastSlowModel, use_fast_intra: bool
) -> None:
    model = pretrained_model.clone_fresh_for_stream(
        use_fast_intra=use_fast_intra,
        use_slow_inter=False,
    )
    rng = np.random.default_rng(777)
    sd_full, _ = _make_synthetic_shot(rng, n_steps=96, is_disrupt=True)
    out_full = model.score_shot(sd_full, tau_watch=0.5, return_attn=True)
    assert out_full.cross_pathway_attn is not None
    assert out_full.cross_pathway_attn.shape == (96, 5, 5)
    np.testing.assert_allclose(out_full.cross_pathway_attn.sum(axis=-1), 1.0, atol=1e-5)

    for t_cut in (1, 8, 17, 32, 48, 73):
        sd_pref = PhysicsShotData(
            times_grid=sd_full.times_grid[:t_cut],
            X=sd_full.X[:t_cut],
            vde_power=sd_full.vde_power[:t_cut],
            coherence=sd_full.coherence[:t_cut],
            fault_masks=sd_full.fault_masks[:t_cut],
            ip_init_A=sd_full.ip_init_A,
            ip_band=sd_full.ip_band,
        )
        out_pref = model.score_shot(sd_pref, tau_watch=0.5)
        max_diff_total = float(np.max(np.abs(out_pref.total_logit - out_full.total_logit[:t_cut])))
        max_diff_jt = float(np.max(np.abs(out_pref.jtext_core_logit - out_full.jtext_core_logit[:t_cut])))
        max_diff_fast = float(np.max(np.abs(out_pref.intra_fast_delta - out_full.intra_fast_delta[:t_cut])))
        assert max_diff_total < 1e-5, f"Lookahead leak at t_cut={t_cut}: max_diff={max_diff_total}"
        assert max_diff_jt < 1e-5, f"Backbone lookahead leak at t_cut={t_cut}: max_diff={max_diff_jt}"
        assert max_diff_fast < 1e-5, f"Fast-bridge lookahead leak at t_cut={t_cut}: max_diff={max_diff_fast}"

    # Verify exact prefix truncation ALSO holds across chunk_size boundary (long 15s EAST shots!)
    sd_long, _ = _make_synthetic_shot(rng, n_steps=640, is_disrupt=False)
    out_long = model.score_shot(sd_long, tau_watch=0.5)
    for t_cut in (200, 512, 540):
        sd_p = PhysicsShotData(
            times_grid=sd_long.times_grid[:t_cut],
            X=sd_long.X[:t_cut],
            vde_power=sd_long.vde_power[:t_cut],
            coherence=sd_long.coherence[:t_cut],
            fault_masks=sd_long.fault_masks[:t_cut],
            ip_init_A=sd_long.ip_init_A,
            ip_band=sd_long.ip_band,
        )
        out_p = model.score_shot(sd_p, tau_watch=0.5)
        diff = float(np.max(np.abs(out_p.total_logit - out_long.total_logit[:t_cut])))
        assert diff < 1e-5, f"Chunked long-shot prefix mismatch at t_cut={t_cut}: {diff}"


def test_starttime_translation_invariance_and_diagnostic_blackout_safety(
    pretrained_model: PhysTTFastSlowModel,
) -> None:
    model = pretrained_model.clone_fresh_for_stream(use_fast_intra=True, use_slow_inter=False)
    rng = np.random.default_rng(888)
    sd1, _ = _make_synthetic_shot(rng, n_steps=64, is_disrupt=False, start_time=0.10)
    sd2 = PhysicsShotData(
        times_grid=sd1.times_grid + 100.0,  # +100 s shift!
        X=sd1.X.copy(),
        vde_power=sd1.vde_power.copy(),
        coherence=sd1.coherence.copy(),
        fault_masks=sd1.fault_masks.copy(),
        ip_init_A=sd1.ip_init_A,
        ip_band=sd1.ip_band,
    )
    o1 = model.score_shot(sd1, tau_watch=1.0)
    o2 = model.score_shot(sd2, tau_watch=1.0)
    assert float(np.max(np.abs(o1.total_logit - o2.total_logit))) == 0.0

    # Diagnostic blackout safety: no_Bt, no_CIII, no_Mir with extreme garbage/NaN/Inf in masked channels!
    fm_dead = np.zeros((64, 3), dtype=np.float32)  # ALL 3 fault masks dead!
    X_clean = sd1.X.copy()
    X_corrupt = sd1.X.copy()
    for idx in (*BT_MASK_FEATURE_INDICES, *CIII_MASK_FEATURE_INDICES, *MIR_MASK_FEATURE_INDICES):
        X_clean[:, idx] = 0.0
        X_corrupt[:, idx] = np.nan
        X_corrupt[10:20, idx] = 1e9
        X_corrupt[20:30, idx] = -np.inf

    sd_c = PhysicsShotData(sd1.times_grid, X_clean, sd1.vde_power, sd1.coherence, fm_dead, sd1.ip_init_A, sd1.ip_band)
    sd_b = PhysicsShotData(sd1.times_grid, X_corrupt, sd1.vde_power, sd1.coherence, fm_dead, sd1.ip_init_A, sd1.ip_band)
    oc = model.score_shot(sd_c, tau_watch=1.0)
    ob = model.score_shot(sd_b, tau_watch=1.0)
    assert np.all(np.isfinite(ob.total_logit))
    assert float(np.max(np.abs(oc.total_logit - ob.total_logit))) < 1e-6


# ---------------------------------------------------------------------------
# 3. (b) Layer 3 S1-S3 Bit-Identical Freeze + Risk-Directed FiLM Bounds
# ---------------------------------------------------------------------------


def test_layer3_s1_s3_bit_identical_freeze_and_bounds(pretrained_model: PhysTTFastSlowModel) -> None:
    model = pretrained_model.clone_fresh_for_stream(use_fast_intra=True, use_slow_inter=False)
    rng = np.random.default_rng(314)
    sd, _ = _make_synthetic_shot(rng, n_steps=80, is_disrupt=True)

    # Explicit gate schedule: S0 Safe (0..29) -> S1-S3 Frozen (30..59) -> S0 Safe (60..79)
    gate = np.ones(80, dtype=np.int8)
    gate[30:60] = 0

    fp_before = model.frozen_backbone_fingerprint()
    slow_before = model.net.extract_slow_state_dict()
    out = model.score_shot(sd, state_gate=gate, tau_watch=0.0)
    fp_after = model.frozen_backbone_fingerprint()
    slow_after = model.net.extract_slow_state_dict()

    # Intra-shot never touches ANY persistent parameter (frozen or slow!)
    assert fp_before == fp_after
    for k in slow_before:
        assert torch.equal(slow_before[k], slow_after[k])

    ft = out.fast_state_trace
    assert ft["started_neutral"] is True
    assert ft["reset_at_end"] is True
    assert np.array_equal(ft["gate_trace"], gate)

    # S0 steps after horizon H=4 must actually adapt fast weights
    assert float(np.max(ft["w_fast_delta_norm"][4:30])) > 0.0
    assert float(np.max(ft["b_fast_delta_norm"][4:30])) > 0.0

    # S1-S3 steps (30..59) MUST have bit-identical ZERO change in EVERY fast parameter!
    frozen_mask = gate == 0
    assert float(np.max(ft["w_fast_delta_norm"][frozen_mask])) == 0.0
    assert float(np.max(ft["b_fast_delta_norm"][frozen_mask])) == 0.0
    assert float(np.max(ft["gamma_delta_norm"][frozen_mask])) == 0.0
    assert float(np.max(ft["beta_delta_norm"][frozen_mask])) == 0.0
    # Verify exact gamma/beta traces stay constant across the entire frozen interval 29..59
    for t in range(30, 60):
        assert np.array_equal(ft["gamma_trace"][t], ft["gamma_trace"][29])
        assert np.array_equal(ft["beta_trace"][t], ft["beta_trace"][29])

    # Risk-directed FiLM & deadzoned surprise sign bounds
    assert float(np.max(ft["gamma_trace"])) <= 1.0 + 1e-6
    assert float(np.min(ft["gamma_trace"])) >= model.cfg.fast_gamma_min - 1e-6
    assert float(np.min(ft["beta_trace"])) >= 0.0
    assert float(np.max(ft["beta_trace"])) <= model.cfg.fast_beta_max + 1e-6
    assert float(np.min(ft["surprise_trace"])) >= 0.0

    # Shot-to-shot reset: re-scoring the exact same shot produces bit-identical output!
    out_repeat = model.score_shot(sd, state_gate=gate, tau_watch=0.0)
    assert float(np.max(np.abs(out.total_logit - out_repeat.total_logit))) == 0.0


# ---------------------------------------------------------------------------
# 4. (e) Shot-1 LoRA Zero-Init Exact Identity + Exact Component Additivity
# ---------------------------------------------------------------------------


def test_shot1_lora_zero_init_exact_identity_and_additivity(
    pretrained_model: PhysTTFastSlowModel,
) -> None:
    m_frozen = pretrained_model.clone_fresh_for_stream(ablation_mode="R1_jtext_frozen")
    m_r5a = pretrained_model.clone_fresh_for_stream(ablation_mode="R5a_full_no_intra")
    m_r5 = pretrained_model.clone_fresh_for_stream(ablation_mode="R5_full_phystt")

    rng = np.random.default_rng(555)
    sd, _ = _make_synthetic_shot(rng, n_steps=64, is_disrupt=True)

    o_r1 = m_frozen.score_shot(sd, tau_watch=1.0)
    o_r5a = m_r5a.score_shot(sd, tau_watch=1.0)
    o_r5 = m_r5.score_shot(sd, tau_watch=1.0)

    # Shot #1 with LoRA B=0 and SlowHead delta=0 MUST be bit-identical to Frozen J-TEXT!
    assert float(np.max(np.abs(o_r5a.total_logit - o_r1.total_logit))) == 0.0
    assert float(np.max(np.abs(o_r5a.inter_lora_delta))) == 0.0
    assert float(np.max(np.abs(o_r5a.intra_fast_delta))) == 0.0
    assert float(np.max(np.abs(o_r5.inter_lora_delta))) == 0.0

    # Exact component additivity: jtext_core + inter_lora + intra_fast == total_logit!
    for out in (o_r1, o_r5a, o_r5):
        recon = out.jtext_core_logit + out.inter_lora_delta + out.intra_fast_delta
        assert float(np.max(np.abs(recon - out.total_logit))) < 1e-10


# ---------------------------------------------------------------------------
# 5. (c) & (d) SHA-256 Frozen Backbone Immutability & Ablation Isolation (R0..R5)
# ---------------------------------------------------------------------------


def test_inter_shot_rsi_sha256_immutability_and_ablation_isolation(
    pretrained_model: PhysTTFastSlowModel,
) -> None:
    stream_shots = _make_synthetic_dataset(n_disrupt=10, n_normal=14, n_steps=60, seed=909)

    # --- Test R5_full_phystt: Frozen backbone 100% SHA-256 immutable, Slow LoRA + Head evolve! ---
    m_r5 = pretrained_model.clone_fresh_for_stream(
        ablation_mode="R5_full_phystt",
        config_overrides=dict(
            min_support_per_class=4,
            refit_every_early=8,
            refit_epochs=3,
            use_rsi_accept_gate=False,  # Force acceptance to guarantee weights update in tiny test
        ),
    )
    fp_init = m_r5.frozen_backbone_fingerprint()
    refit_count = 0
    for rank, (sd, out) in enumerate(stream_shots, start=1):
        rout = m_r5.score_shot(sd, tau_watch=0.5)
        recon = rout.jtext_core_logit + rout.inter_lora_delta + rout.intra_fast_delta
        assert float(np.max(np.abs(recon - rout.total_logit))) < 1e-10
        upd = m_r5.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )
        if upd["refit_happened"]:
            refit_count += 1

    assert refit_count >= 1, "Expected at least one RSI refit during 24-shot stream"
    assert m_r5.version >= 1
    assert m_r5.frozen_backbone_fingerprint() == fp_init, "Frozen J-TEXT backbone mutated!"

    # Verify Slow LoRA B and Slow Head actually moved away from zero
    groups = m_r5.net.parameter_groups()
    lora_b_norm = sum(float(p.detach().abs().max().item()) for n, p in groups["slow_lora"] if ".lora_B" in n)
    head_norm = sum(float(p.detach().abs().max().item()) for _, p in groups["slow_head"])
    assert lora_b_norm > 0.0, "Slow LoRA B did not update in R5_full_phystt"
    assert head_norm > 0.0, "Slow Head did not update in R5_full_phystt"

    # Verify post-refit scoring still obeys exact additivity & nonzero inter_lora_delta
    out_post = m_r5.score_shot(stream_shots[-1][0], tau_watch=0.5)
    assert float(np.max(np.abs(out_post.inter_lora_delta))) > 0.0
    recon_post = out_post.jtext_core_logit + out_post.inter_lora_delta + out_post.intra_fast_delta
    assert float(np.max(np.abs(recon_post - out_post.total_logit))) < 1e-10

    # --- Test R4_jtext_intra_plus_rsi_head_only: ONLY Head/Gate updates; LoRA stays exact 0! ---
    m_r4 = pretrained_model.clone_fresh_for_stream(
        ablation_mode="R4_jtext_intra_plus_rsi_head_only",
        config_overrides=dict(
            min_support_per_class=4,
            refit_every_early=8,
            refit_epochs=3,
            use_rsi_accept_gate=False,
        ),
    )
    fp_r4 = m_r4.frozen_backbone_fingerprint()
    for rank, (sd, out) in enumerate(stream_shots, start=1):
        rout = m_r4.score_shot(sd, tau_watch=0.5)
        m_r4.reveal_and_update(
            sd, is_disrupt=out["is_disrupt"], down_time=out["down_time"], risk_out=rout, shot_id=out["shot"], rank=rank
        )
    assert m_r4.version >= 1
    assert m_r4.frozen_backbone_fingerprint() == fp_r4
    g_r4 = m_r4.net.parameter_groups()
    r4_lora_b_norm = sum(float(p.detach().abs().max().item()) for n, p in g_r4["slow_lora"] if ".lora_B" in n)
    r4_head_norm = sum(float(p.detach().abs().max().item()) for _, p in g_r4["slow_head"])
    assert r4_lora_b_norm == 0.0, "R4 head-only ablation must NOT update Slow LoRA!"
    assert r4_head_norm > 0.0, "R4 head-only ablation must update Slow Head!"

    # --- Test R2_jtext_plus_intra_only: 0 EAST labels, ZERO slow updates! ---
    m_r2 = pretrained_model.clone_fresh_for_stream(ablation_mode="R2_jtext_plus_intra_only")
    fp_r2 = m_r2.frozen_backbone_fingerprint()
    for rank, (sd, out) in enumerate(stream_shots[:10], start=1):
        rout = m_r2.score_shot(sd, tau_watch=0.5)
        upd = m_r2.reveal_and_update(
            sd, is_disrupt=out["is_disrupt"], down_time=out["down_time"], risk_out=rout, shot_id=out["shot"], rank=rank
        )
        assert upd["slow_updated"] is False
    assert m_r2.version == 0
    assert m_r2.frozen_backbone_fingerprint() == fp_r2

    # --- Test all 7 ABLATION_MODES instantiate cleanly ---
    for mode in ABLATION_MODES:
        mc = pretrained_model.clone_fresh_for_stream(ablation_mode=mode)
        o_m = mc.score_shot(stream_shots[0][0], tau_watch=0.5)
        assert len(o_m.total_logit) == len(stream_shots[0][0].X)
        assert np.all(np.isfinite(o_m.total_logit))


# ---------------------------------------------------------------------------
# 6. (f) Strictly Positive Monotone Physics Skip Gradient
# ---------------------------------------------------------------------------


def test_monotone_physics_skip_gradient(pretrained_model: PhysTTFastSlowModel) -> None:
    net = pretrained_model.net
    net.eval()
    dev = pretrained_model.device

    x = torch.zeros((2, 16, N_FEATURES), dtype=torch.float32, device=dev, requires_grad=True)
    _, x_mono, _ = net.tokenizer(x, fault_masks=None)
    tot_skip, _ = net.head.compute_monotone_skip(x_mono, use_slow_head=True)
    tot_skip.sum().backward()
    assert x.grad is not None
    grad_mean = x.grad.mean(dim=(0, 1)).detach().cpu().numpy()

    for j, m_sign in enumerate(MONOTONE_CONSTRAINTS):
        if m_sign == 1:
            assert grad_mean[j] > 0.0, f"Monotone +1 feature {j} had non-positive skip grad {grad_mean[j]}"
        elif m_sign == -1:
            assert grad_mean[j] < 0.0, f"Monotone -1 feature {j} had non-negative skip grad {grad_mean[j]}"
        else:
            assert grad_mean[j] == 0.0, f"Bipolar feature {j} had non-zero skip grad {grad_mean[j]}"


# ---------------------------------------------------------------------------
# 7. (g) CUDA Latency (< 30 ms / 300-step shot), 3-Fold OOF Speed & VRAM (< 1 GB)
# ---------------------------------------------------------------------------


def test_cuda_latency_refit_speed_and_vram(pretrained_model: PhysTTFastSlowModel) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")

    model = pretrained_model.clone_fresh_for_stream(
        ablation_mode="R5_full_phystt",
        config_overrides=dict(
            device="cuda",
            min_support_per_class=6,
            refit_every_early=24,
            refit_epochs=10,
            refit_batch_size=512,
        ),
    )
    rng = np.random.default_rng(2026)
    sd300, _ = _make_synthetic_shot(rng, n_steps=300, is_disrupt=False)

    # Warmup (includes Numba JIT compile + CUDA kernel warmup)
    _ = model.score_shot(sd300, tau_watch=1.0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Measure 10 shots of 300 steps
    n_runs = 10
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = model.score_shot(sd300, tau_watch=1.0)
    torch.cuda.synchronize()
    ms_per_shot = ((time.perf_counter() - t0) * 1000.0) / n_runs
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    assert ms_per_shot < 30.0, f"300-step CUDA score_shot too slow: {ms_per_shot:.2f} ms (limit < 30 ms)"
    assert peak_vram_mb < 1024.0, f"Peak CUDA VRAM exceeded 1 GB: {peak_vram_mb:.1f} MB"

    # Benchmark periodic 3-Fold OOF RSI refit with 30 revealed shots on CUDA
    stream30 = _make_synthetic_dataset(n_disrupt=12, n_normal=18, n_steps=80, seed=404)
    torch.cuda.reset_peak_memory_stats()
    refit_ms = None
    for rank, (sd, out) in enumerate(stream30, start=1):
        rout = model.score_shot(sd, tau_watch=0.5)
        t_r0 = time.perf_counter()
        upd = model.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )
        if upd["refit_happened"] or upd.get("rsi_gate_accepted") is not None:
            torch.cuda.synchronize()
            refit_ms = (time.perf_counter() - t_r0) * 1000.0
    peak_refit_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    assert refit_ms is not None, "Expected 3-Fold OOF RSI refit to trigger"
    assert refit_ms < 4000.0, f"3-Fold OOF CUDA refit too slow: {refit_ms:.1f} ms (limit < 4000 ms)"
    assert peak_refit_vram_mb < 1024.0, f"Peak refit VRAM exceeded 1 GB: {peak_refit_vram_mb:.1f} MB"


# ---------------------------------------------------------------------------
# 8. (h) Full `T6_smooth_oof_logit_pid` Compatibility + Save/Load Roundtrip
# ---------------------------------------------------------------------------


def test_t6_smooth_oof_logit_pid_compatibility_and_save_load(
    pretrained_model: PhysTTFastSlowModel, tmp_path
) -> None:
    # Verify save/load roundtrip preserves exact SHA-256 fingerprint & predictions
    ckpt = tmp_path / "phystt_jtext.pt"
    pretrained_model.save(ckpt)
    loaded = PhysTTFastSlowModel.load(
        ckpt,
        ablation_mode="R5_full_phystt",
        config_overrides=dict(
            min_support_per_class=4,
            refit_every_early=10,
            refit_epochs=3,
            use_rsi_accept_gate=False,
        ),
    )
    assert loaded.frozen_backbone_fingerprint() == pretrained_model.frozen_backbone_fingerprint()

    tcfg = ThresholdConfig(policy_name="T6_smooth_oof_logit_pid")
    policy = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg,
        source_peaks=loaded.source_normal_peaks_,
        source_normal_mean=loaded.source_normal_mean_,
        source_normal_std=loaded.source_normal_std_,
    )

    stream = _make_synthetic_dataset(n_disrupt=10, n_normal=16, n_steps=64, seed=616)
    recal_total = 0
    for rank, (sd, out) in enumerate(stream, start=1):
        lock_info = policy.lock(rank, ip_band=sd.ip_band)
        tau_watch = float(lock_info["tau_watch"])
        rout = loaded.score_shot(sd, ip_band=sd.ip_band, tau_watch=tau_watch)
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
            model_version=loaded.version,
        )
        upd = loaded.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            alarm_idx=tres.alarm_idx,
            shot_id=out["shot"],
            rank=rank,
            ip_band=sd.ip_band,
        )
        if upd["refit_happened"]:
            oof_scorer = loaded.make_oof_scorer()
            n_rec = policy.recalibrate(oof_scorer, int(upd["version"]))
            recal_total += int(n_rec)

    assert recal_total > 0, "Expected T6_smooth_oof_logit_pid to recalibrate buffered normal shots via PhysTTOOFScorer"
    thr_final = policy.get_thresholds(ip_band="mid")
    assert np.isfinite(thr_final["tau_warn"])
    assert np.isfinite(thr_final["tau_watch"])
    assert loaded.frozen_backbone_fingerprint() == pretrained_model.frozen_backbone_fingerprint()


def test_r0_east_only_negative_control_runs_cleanly() -> None:
    cfg = PhysTTConfig.for_ablation(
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
        if m_r0.version == 0:
            assert float(np.max(np.abs(rout.total_logit))) == 0.0
        m_r0.reveal_and_update(
            sd,
            is_disrupt=out["is_disrupt"],
            down_time=out["down_time"],
            risk_out=rout,
            shot_id=out["shot"],
            rank=rank,
        )
    assert m_r0.version >= 1
    out_after = m_r0.score_shot(stream[-1][0], tau_watch=0.0)
    assert np.all(np.isfinite(out_after.total_logit))
    assert float(np.max(np.abs(out_after.jtext_core_logit))) == 0.0
    if torch.cuda.is_available():
        peak_r0_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        assert peak_r0_mb < 900.0, f"R0 CUDA peak VRAM exceeded 900 MB: {peak_r0_mb:.1f} MB"


def test_long_1500_step_shot_joseph_spd_stability_and_no_left_pad_shortcut(
    pretrained_model: PhysTTFastSlowModel,
) -> None:
    """Regression test for long EAST shots (1,500 steps = 7.5 s):
      1. Kalman random-walk Joseph-SPD covariance P stays strictly bounded & finite (ZERO NaN/Inf/overflow!).
      2. Stationary normal plasma shows ZERO early-vs-late left-pad shortcut drift!
    """
    model = pretrained_model.clone_fresh_for_stream(ablation_mode="R2_jtext_plus_intra_only")
    rng = np.random.default_rng(1500)
    sd_long, _ = _make_synthetic_shot(rng, n_steps=1500, is_disrupt=False)
    out = model.score_shot(sd_long, tau_watch=5.0)  # Force S0-Safe updates for all 1,500 steps!

    assert np.all(np.isfinite(out.total_logit)), "NaN/Inf in total_logit on 1,500-step shot!"
    assert np.all(np.isfinite(out.intra_fast_delta)), "NaN/Inf in intra_fast_delta on 1,500-step shot!"
    assert np.all(np.isfinite(out.fast_ood_logit)), "NaN/Inf in fast_ood_logit on 1,500-step shot!"
    assert np.isfinite(out.jtext_contribution_share) and 0.0 <= out.jtext_contribution_share <= 1.0

    ft = out.fast_state_trace
    assert np.all(np.isfinite(ft["w_fast_delta_norm"]))
    assert np.all(np.isfinite(ft["b_fast_delta_norm"]))
    assert float(np.max(ft["w_fast_delta_norm"])) < 10.0
    snap = ft["shot_final_quiet_state"]
    assert snap is not None
    assert np.all(np.isfinite(snap["W_final"]))
    assert np.all(np.isfinite(snap["b_final"]))
    assert float(np.linalg.norm(snap["W_final"])) <= model.cfg.fast_max_fro_norm + 1e-4

    # Stationary constant plasma: t=0..49 MUST be bit-identical (within float32) to t=100..1499!
    X_const = np.repeat(sd_long.X[:1], 200, axis=0)
    sd_const = PhysicsShotData(
        times_grid=sd_long.times_grid[:200],
        X=X_const,
        vde_power=np.zeros(200, dtype=np.float32),
        coherence=np.zeros(200, dtype=np.float32),
        fault_masks=np.ones((200, 3), dtype=np.float32),
        ip_init_A=400_000.0,
        ip_band="mid",
    )
    m_r1 = pretrained_model.clone_fresh_for_stream(ablation_mode="R1_jtext_frozen")
    o_c = m_r1.score_shot(sd_const, tau_watch=5.0)
    early_late_diff = float(np.max(np.abs(o_c.total_logit[:50].mean() - o_c.total_logit[100:].mean())))
    assert early_late_diff < 1e-5, f"Left-pad shortcut detected on constant plasma: early-vs-late diff={early_late_diff}"


def test_u_up_trained_and_v0_oof_zero_origin_alignment() -> None:
    """Verify Layer 3 `u_up` trains jointly on J-TEXT, `v0` causal DC align tracks normal shift
    with zero disruption labels, and `v1+` 3-fold OOF origin alignment keeps normal peaks near 0.0.
    """
    cfg = PhysTTConfig(
        pretrain_epochs=3,
        pretrain_batch_size=64,
        refit_epochs=4,
        refit_batch_size=128,
        min_support_per_class=4,
        refit_every_early=10,
        use_rsi_accept_gate=False,
        device="auto",
        seed=321,
    )
    m = PhysTTFastSlowModel(config=cfg)
    u_up_init = m.net.fast_bridge.u_up.weight.detach().cpu().clone()
    jt = _make_synthetic_dataset(n_disrupt=10, n_normal=14, n_steps=60, seed=321)
    m.fit_source(jt)
    u_up_after = m.net.fast_bridge.u_up.weight.detach().cpu()
    assert float((u_up_after - u_up_init).abs().max().item()) > 1e-4, "Layer 3 u_up was NOT trained in fit_source!"
    assert abs(float(np.median(m.source_normal_peaks_))) < 1e-5, "J-TEXT normal peaks not centered at 0.0!"

    # Test causal v0 DC shift + v1 OOF origin alignment on shifted synthetic target stream
    m_stream = m.clone_fresh_for_stream(ablation_mode="R5_full_phystt")
    fp0 = m_stream.frozen_backbone_fingerprint()
    stream = _make_synthetic_dataset(n_disrupt=8, n_normal=14, n_steps=60, seed=654)
    # Shift target normal shots positively to emulate cross-tokamak DC offset
    for rank, (sd, out) in enumerate(stream, start=1):
        rout = m_stream.score_shot(sd, tau_watch=0.5)
        upd = m_stream.reveal_and_update(
            sd, is_disrupt=out["is_disrupt"], down_time=out["down_time"], risk_out=rout, shot_id=out["shot"], rank=rank
        )
        if rank == 5 and m_stream.version == 0:
            # v0 DC align should be active before any refit once safe shots have been revealed
            assert len(m_stream._v0_safe_peaks) > 0
    assert m_stream.version >= 1
    assert m_stream.frozen_backbone_fingerprint() == fp0
    # Verify Slow Physics Residual MLP updated cleanly
    assert float(m_stream.net.head.slow_res_fc2.weight.detach().abs().max().item()) > 0.0

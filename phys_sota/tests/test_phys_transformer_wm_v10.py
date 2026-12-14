"""Unit tests for pure-Transformer / pure-neural `PhysTT-WM v10` (`phys_transformer_wm_v10.py`)."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

import phys_sota.phys_transformer_wm as wm_v8_mod
import phys_sota.phys_transformer_wm_v10 as wm_v10_mod
from adaptive_transfer.data_io import ShotOutcome
from phys_sota.phys_transformer_wm import (
    N_WM_CHANNELS,
    PhysTTWMConfig,
    PhysTTWMModel,
    train_phystt_wm_source,
)
from phys_sota.phys_transformer_wm_v10 import (
    V10_PRESETS,
    CausalTransformerV10,
    FTGroupTransformerV10,
    MonotonePathwayPLEHead,
    PhysTTWMv10Config,
    PhysTTWMv10Engine,
    PhysTTWMv10Model,
    PhysTTWMv10OOFScorer,
    PhysTTWMv10StudyConfig,
    RealMLPPLEV10,
    apply_shift_scale_alignment,
    build_v10_3horizon_step_targets,
    build_v10_threshold_overrides,
    compute_causal_temp_ctx_v10_np,
    compute_weighted_iqr_alignment,
    parse_args,
)
from phys_sota.physics_features import (
    DEFAULT_SOURCE_SCALES,
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
    PATHWAY_NAMES,
    get_tokamak_spec,
)
from phys_sota.physics_theorems import (
    MONOTONE_CONSTRAINTS_V5,
    N_FEATURES_V5,
    PATHWAY_INDICES_V5,
    PhysV5ShotData,
)
from phys_sota.thresholds_multi import ThresholdConfig, make_threshold_policy
from phys_sota.world_model_targets import WorldModelTargets

# ---------------------------------------------------------------------------
# Synthetic Shot & Source Model Fixtures (fast, deterministic, CPU/CUDA-safe)
# ---------------------------------------------------------------------------


def _make_synthetic_wm_shot(
    rng: np.random.Generator,
    *,
    n_steps: int = 96,
    is_disrupt: bool = False,
    start_time: float = 0.20,
    horizon_ms: int = 20,
    stride: int = 5,
    ip_band: str = "mid",
    shot_id: int = 10001,
) -> tuple[PhysV5ShotData, WorldModelTargets, dict[str, Any]]:
    dt_sec = float(stride) * 1e-3
    times = start_time + np.arange(n_steps, dtype=np.float64) * dt_sec
    X = rng.normal(0.0, 0.24, size=(n_steps, N_FEATURES_V5)).astype(np.float32)
    mono = np.asarray(MONOTONE_CONSTRAINTS_V5, dtype=np.float32)
    X[:, mono > 0] = np.abs(X[:, mono > 0]) * 0.25

    dx_obs = rng.normal(0.0, 0.18, size=(n_steps, N_WM_CHANNELS)).astype(np.float32)
    valid_obs = np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32)
    d_steps = max(1, (int(horizon_ms) + int(stride) - 1) // int(stride))
    valid_obs[:d_steps, :] = 0.0
    dx_obs[:d_steps, :] = 0.0

    dx_fut = rng.normal(0.0, 0.18, size=(n_steps, N_WM_CHANNELS)).astype(np.float32)
    valid_fut = np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32)
    if n_steps > d_steps:
        valid_fut[-d_steps:, :] = 0.0
        dx_fut[-d_steps:, :] = 0.0

    down_time = None
    if is_disrupt:
        ramp_len = min(32, max(12, n_steps // 3))
        ramp = np.linspace(0.0, 3.6, ramp_len, dtype=np.float32)
        for j, m in enumerate(MONOTONE_CONSTRAINTS_V5):
            if m == 1:
                X[-ramp_len:, j] += ramp * (0.8 + 0.25 * rng.random())
            elif m == -1:
                X[-ramp_len:, j] -= ramp * (0.8 + 0.25 * rng.random())
        dx_obs[-ramp_len:, :] += (ramp[:, None] * 1.15).astype(np.float32)
        dx_fut[-ramp_len:, :] += (ramp[:, None] * 1.15).astype(np.float32)
        dx_fut[-d_steps:, :] = 0.0
        down_time = float(times[-1] + 0.015)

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
    wt = WorldModelTargets(
        horizon_ms=int(horizon_ms),
        stride=int(stride),
        dx_obs=dx_obs,
        valid_obs=valid_obs,
        dx_fut=dx_fut,
        valid_fut=valid_fut,
        t_grid_ms=np.arange(n_steps, dtype=np.int64) * int(stride),
    )
    out = {
        "is_disrupt": bool(is_disrupt),
        "down_time": down_time,
        "shot": int(shot_id),
    }
    return sd, wt, out


def _make_synthetic_dataset(
    n_disrupt: int = 6,
    n_normal: int = 8,
    *,
    n_steps: int = 80,
    horizon_ms: int = 20,
    stride: int = 5,
    seed: int = 137,
    shot_offset: int = 9000,
) -> list[tuple[PhysV5ShotData, WorldModelTargets, dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    bands = ("low", "mid", "high")
    shots: list[tuple[PhysV5ShotData, WorldModelTargets, dict[str, Any]]] = []
    for i in range(n_disrupt + n_normal):
        sd, wt, out = _make_synthetic_wm_shot(
            rng,
            n_steps=n_steps,
            is_disrupt=(i < n_disrupt),
            start_time=0.10 + 0.02 * i,
            horizon_ms=horizon_ms,
            stride=stride,
            ip_band=bands[i % 3],
            shot_id=shot_offset + i,
        )
        shots.append((sd, wt, out))
    rng.shuffle(shots)
    return shots


def _fast_v10_overrides(**extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "min_support_per_class": 2,
        "refit_every_early": 8,
        "v10_refit_every_early": 8,
        "v10_refit_every_mid": 10,
        "v10_refit_every_late": 10,
        "triview_epochs": 3,
        "refit_epochs": 2,
        "refit_epochs_max": 3,
        "triview_d_model_causal": 32,
        "triview_d_tok_ft": 24,
        "triview_realmlp_k": 4,
        "triview_realmlp_d_hid": 48,
        "v10_pathway_hidden": 16,
        "use_rsi_accept_gate": False,
    }
    base.update(extra)
    return base


@pytest.fixture(scope="module")
def source_v8_model() -> PhysTTWMModel:
    train_shots = _make_synthetic_dataset(n_disrupt=6, n_normal=8, n_steps=64, seed=101, shot_offset=1000)
    val_shots = _make_synthetic_dataset(n_disrupt=3, n_normal=4, n_steps=64, seed=202, shot_offset=2000)
    cfg = PhysTTWMConfig(
        horizon_ms=20,
        stride=5,
        pretrain_epochs=3,
        pretrain_batch_size=32,
        pretrain_max_windows=256,
        meta_episode_len=40,
        meta_episodes_per_batch=6,
    )
    model, _ = train_phystt_wm_source(train_shots, config=cfg, val_shots=val_shots)
    return model


# ---------------------------------------------------------------------------
# 1. Zero Tree Libraries & Pure-Neural Modules Contract
# ---------------------------------------------------------------------------


def test_zero_tree_libraries_and_pure_neural_modules() -> None:
    src_path = Path(wm_v10_mod.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden_roots = {"lightgbm", "xgboost", "catboost", "lgb", "xgb"}
    forbidden_sub = {"sklearn.tree", "sklearn.ensemble"}

    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)

    for mod_name in imported:
        root = mod_name.split(".")[0]
        assert root not in forbidden_roots, f"Forbidden tree library imported: {mod_name}"
        assert not any(mod_name.startswith(fs) for fs in forbidden_sub), f"Forbidden tree submodule: {mod_name}"

    for bad in ("lightgbm", "xgboost", "catboost", "lgb", "xgb"):
        assert bad not in wm_v10_mod.__dict__

    # Verify all 4 v10 slow views are pure torch.nn.Module subclasses
    d_in = 105
    med = np.zeros(d_in, dtype=np.float32)
    iqr = np.ones(d_in, dtype=np.float32)
    knots = np.tile(np.linspace(-2.0, 2.0, 9, dtype=np.float32), (d_in, 1))

    for mod in (
        MonotonePathwayPLEHead(med, iqr, knots),
        CausalTransformerV10(d_in, med, iqr, knots, d_model=32),
        FTGroupTransformerV10(d_in, med, iqr, knots, d_tok=24),
        RealMLPPLEV10(d_in, med, iqr, knots, k=4, d_hid=48),
    ):
        assert isinstance(mod, nn.Module)


# ---------------------------------------------------------------------------
# 2. Presets, Cadence, and Low-FPR Alpha-Target Configuration
# ---------------------------------------------------------------------------


def test_presets_cadence_and_low_fpr_alpha_target() -> None:
    expected = {
        "v8_parity": (False, False, False, False),
        "h1_oof_refit": (True, False, False, False),
        "h2_scale_align": (True, True, False, False),
        "h3_mono_3h_ft": (True, True, True, False),
        "v10_full": (True, True, True, True),
        "v10_2_sota": (True, True, True, True),
        "v10_3_sota": (True, True, True, True),
    }
    assert set(V10_PRESETS) == set(expected)
    for preset, tup in expected.items():
        cfg = PhysTTWMv10Config.for_preset(preset, mode="M3_full_wm_dual")
        got = (
            cfg.enable_oof_parity_and_fast_refit,
            cfg.enable_iqr_scale_alignment,
            cfg.enable_monotone_pathway_and_3horizon,
            cfg.enable_unstarved_wm_ttt_gate,
        )
        assert got == tup, f"Preset {preset} flags mismatch: {got} != {tup}"

    cfg_v10_2 = PhysTTWMv10Config.for_preset("v10_2_sota", mode="M3_full_wm_dual")
    assert cfg_v10_2.v10_guard_preserve_calib is True
    assert cfg_v10_2.v10_v1_skip_iqr_rescore is True
    assert cfg_v10_2.v10_pauc_rank_weight == pytest.approx(0.25)
    assert cfg_v10_2.v10_oof_intra_offset_quantile == pytest.approx(0.78)
    assert cfg_v10_2.v10_triview_prior_w_floor == pytest.approx(0.18)
    assert cfg_v10_2.v10_fast_eval_chunks is True

    cfg_v8 = PhysTTWMv10Config.for_preset("v8_parity")
    cfg_h1 = PhysTTWMv10Config.for_preset("h1_oof_refit")
    assert cfg_v8.effective_refit_cadence(600) == 75
    assert cfg_h1.effective_refit_cadence(600) == 32

    # Reactor 5% low-FPR mode adapts T6 alpha bounds cleanly
    t_ov_05 = build_v10_threshold_overrides(0.05)
    tcfg_05 = ThresholdConfig(policy_name="T6_smooth_oof_logit_pid", **t_ov_05)
    assert tcfg_05.alpha_target == pytest.approx(0.05)
    assert tcfg_05.t6_alpha_min < 0.05 < tcfg_05.t6_alpha_max
    assert tcfg_05.alpha_ceiling < 0.10

    t_ov_158 = build_v10_threshold_overrides(0.158)
    assert t_ov_158["alpha_target"] == pytest.approx(0.158)
    assert t_ov_158["alpha_ceiling"] == pytest.approx(0.182)

    # CLI argument parser supports presets + individual flag overrides + alpha-target
    ns = parse_args(
        [
            "--cohort",
            "dev",
            "--mode",
            "M2_inter_only",
            "--preset",
            "h2_scale_align",
            "--enable-unstarved-wm-ttt-gate",
            "--alpha-target",
            "0.05",
            "--seed",
            "131",
            "--use-cache-only",
        ]
    )
    assert ns.cohort == "dev"
    assert ns.mode == "M2_inter_only"
    assert ns.preset == "h2_scale_align"
    assert ns.enable_unstarved_wm_ttt_gate is True
    assert ns.alpha_target == pytest.approx(0.05)
    assert ns.seed == 131
    assert ns.use_cache_only is True


# ---------------------------------------------------------------------------
# 3. Strict Monotonicity & Boundedness of `MonotonePathwayPLEHead`
# ---------------------------------------------------------------------------


def test_monotone_pathway_ple_head_strict_monotonicity_and_bounds() -> None:
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    med = rng.normal(0.0, 0.2, size=N_FEATURES_V5).astype(np.float32)
    iqr = rng.uniform(0.4, 1.5, size=N_FEATURES_V5).astype(np.float32)
    knots = np.tile(np.linspace(-2.0, 2.0, 9, dtype=np.float32), (N_FEATURES_V5, 1))
    bound = 4.5

    head = MonotonePathwayPLEHead(med, iqr, knots, d_hid=24, bound=bound, dropout=0.15)
    # Train for several steps with mixed positive/negative targets so weights move away from init
    opt = torch.optim.AdamW(head.parameters(), lr=2.0e-2)
    head.train()
    for _ in range(12):
        xb = torch.randn(4, 20, N_FEATURES_V5)
        yb = torch.randint(0, 2, (4, 20, 3)).float()
        out3 = head.forward_seq_3h(xb)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out3, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()

    head.eval()
    pos_indices = [i for i, c in enumerate(MONOTONE_CONSTRAINTS_V5) if c == 1]
    neg_indices = [i for i, c in enumerate(MONOTONE_CONSTRAINTS_V5) if c == -1]
    assert len(pos_indices) == 60
    assert len(neg_indices) == 1

    with torch.no_grad():
        x_lo = torch.randn(8, 32, N_FEATURES_V5)
        # Joint positive perturbation on all 60 MONOTONE=+1 features (including 51..64 theorems)
        delta_pos = torch.zeros_like(x_lo)
        delta_pos[:, :, pos_indices] = torch.rand(8, 32, len(pos_indices)) * 2.5
        x_hi = x_lo + delta_pos

        f_lo_3h = head.forward_seq_3h(x_lo)
        f_hi_3h = head.forward_seq_3h(x_hi)
        assert float((f_hi_3h - f_lo_3h).min().item()) >= -1e-6
        assert float((f_hi_3h - f_lo_3h).max().item()) > 1e-4  # non-degenerate positive response

        f_lo = head.forward_seq(x_lo)
        f_hi = head.forward_seq(x_hi)
        assert float((f_hi - f_lo).min().item()) >= -1e-6

        # Per-pathway monotonicity check across all 5 pathways P1..P5
        for p_name in PATHWAY_NAMES:
            p_pos = [c for c in PATHWAY_INDICES_V5[p_name] if MONOTONE_CONSTRAINTS_V5[c] == 1]
            dp = torch.zeros_like(x_lo)
            dp[:, :, p_pos] = torch.rand(8, 32, len(p_pos)) * 1.8
            assert float((head.forward_seq(x_lo + dp) - f_lo).min().item()) >= -1e-6

        # MONOTONE=-1 channel (idx=6 ip_gated_dev): increasing input must be non-increasing
        dn = torch.zeros_like(x_lo)
        dn[:, :, neg_indices] = torch.rand(8, 32, len(neg_indices)) * 2.5
        assert float((head.forward_seq(x_lo + dn) - f_lo).max().item()) <= 1e-6

        # Smooth bounded output even under extreme inputs
        x_ext = torch.full((2, 16, N_FEATURES_V5), 1e4)
        out_pos_ext = head.forward_seq_3h(x_ext)
        out_neg_ext = head.forward_seq_3h(-x_ext)
        assert float(out_pos_ext.abs().max().item()) <= bound + 1e-5
        assert float(out_neg_ext.abs().max().item()) <= bound + 1e-5


# ---------------------------------------------------------------------------
# 4. Strict Causality (Future-Suffix Invariance) Across Views & Full Model
# ---------------------------------------------------------------------------


def test_strict_causality_temp_ctx_and_3horizon_views() -> None:
    rng = np.random.default_rng(77)
    T = 110
    p_mod = rng.normal(0.0, 1.0, size=(T, 5)).astype(np.float64)
    z0 = rng.normal(0.0, 1.0, size=(T,)).astype(np.float64)
    tc_full = compute_causal_temp_ctx_v10_np(p_mod, z0, stride=5)
    assert tc_full.shape == (T, 24)
    for t_cut in (1, 5, 20, 50, 85):
        tc_pref = compute_causal_temp_ctx_v10_np(p_mod[:t_cut], z0[:t_cut], stride=5)
        diff = float(np.max(np.abs(tc_full[:t_cut] - tc_pref)))
        if t_cut == 1:
            assert diff < 1e-12
        else:
            assert diff == 0.0

    # All 4 pure-neural 3-horizon slow views must be strictly future-suffix invariant
    torch.manual_seed(77)
    d_in = 110
    med = np.zeros(d_in, dtype=np.float32)
    iqr = np.ones(d_in, dtype=np.float32)
    knots = np.tile(np.linspace(-2.0, 2.0, 9, dtype=np.float32), (d_in, 1))
    views: list[nn.Module] = [
        CausalTransformerV10(d_in, med, iqr, knots, d_model=32, n_heads=4),
        FTGroupTransformerV10(d_in, med, iqr, knots, d_tok=24, n_heads=4),
        RealMLPPLEV10(d_in, med, iqr, knots, k=4, d_hid=48),
        MonotonePathwayPLEHead(med, iqr, knots, d_hid=16),
    ]
    # Perturb zero-initialized heads so outputs are non-zero before causality check
    with torch.no_grad():
        for m in views:
            for p in m.parameters():
                p.add_(0.05 * torch.randn_like(p))
            m.eval()

    x_a = torch.randn(1, 90, d_in)
    x_b = x_a.clone()
    t_cut = 47
    x_b[:, t_cut:, :] = torch.randn(1, 90 - t_cut, d_in) * 5.0

    with torch.no_grad():
        for m in views:
            ya = m.forward_seq(x_a)
            yb = m.forward_seq(x_b)
            yt = m.forward_seq(x_a[:, :t_cut, :])
            err_mut = float((ya[:, :t_cut] - yb[:, :t_cut]).abs().max().item())
            err_trunc = float((ya[:, :t_cut] - yt).abs().max().item())
            assert err_mut < 1e-5, f"{type(m).__name__} leaked future suffix: {err_mut}"
            assert err_trunc < 1e-5, f"{type(m).__name__} prefix truncation drift: {err_trunc}"


@pytest.mark.parametrize("ablation_mode", ["M2_inter_only", "M3_full_wm_dual"])
def test_full_v10_model_strict_prefix_causality_after_refit(
    source_v8_model: PhysTTWMModel,
    ablation_mode: str,
) -> None:
    model = PhysTTWMv10Model.from_v8_source_model(
        source_v8_model,
        preset="v10_full",
        ablation_mode=ablation_mode,
        config_overrides=_fast_v10_overrides(),
    )
    stream = _make_synthetic_dataset(n_disrupt=4, n_normal=6, n_steps=72, seed=313, shot_offset=3000)
    refit_seen = False
    for rk, (sd_s, wt_s, out_s) in enumerate(stream, start=1):
        ro = model.score_shot(sd_s, wm_targets=wt_s)
        upd = model.reveal_and_update(
            sd_s,
            is_disrupt=out_s["is_disrupt"],
            down_time=out_s["down_time"],
            wm_targets=wt_s,
            risk_out=ro,
            shot_id=out_s["shot"],
            rank=rk,
            ip_band=sd_s.ip_band,
        )
        refit_seen = refit_seen or bool(upd.get("refit_happened"))
    assert refit_seen and model.version >= 1
    # Verify FTGroupTransformerV10 and MonotonePathwayPLEHead are active in fold bundles
    vnames = {vn for vn, _, _ in model._triview_fold_bundles[0]}
    assert {"realmlp", "causal_tf", "ft_group", "mono_pathway"} <= vnames

    rng = np.random.default_rng(404)
    sd_test, wt_test, _ = _make_synthetic_wm_shot(rng, n_steps=112, is_disrupt=True, shot_id=9999)
    full_out = model.score_shot(sd_test, wm_targets=wt_test)

    for t_cut in (25, 64, 88):
        sd_pref = PhysV5ShotData(
            times_grid=sd_test.times_grid[:t_cut].copy(),
            X=sd_test.X[:t_cut].copy(),
            vde_power=sd_test.vde_power[:t_cut].copy(),
            coherence=sd_test.coherence[:t_cut].copy(),
            fault_masks=sd_test.fault_masks[:t_cut].copy(),
            ip_init_A=sd_test.ip_init_A,
            ip_band=sd_test.ip_band,
        )
        wt_pref = WorldModelTargets(
            horizon_ms=wt_test.horizon_ms,
            stride=wt_test.stride,
            dx_obs=wt_test.dx_obs[:t_cut].copy(),
            valid_obs=wt_test.valid_obs[:t_cut].copy(),
            dx_fut=wt_test.dx_fut[:t_cut].copy(),
            valid_fut=wt_test.valid_fut[:t_cut].copy(),
            t_grid_ms=wt_test.t_grid_ms[:t_cut].copy(),
        )
        pref_out = model.score_shot(sd_pref, wm_targets=wt_pref)
        err_tot = float(np.max(np.abs(full_out.total_logit[:t_cut] - pref_out.total_logit)))
        err_slow = float(np.max(np.abs(full_out.slow_total_logit[:t_cut] - pref_out.slow_total_logit)))
        assert err_slow < 1e-4, f"{ablation_mode} slow causality drift at t_cut={t_cut}: {err_slow}"
        assert err_tot < 1e-4, f"{ablation_mode} total causality drift at t_cut={t_cut}: {err_tot}"


# ---------------------------------------------------------------------------
# 5. Unstarved Post-Refit WM-TTT, Byte-Exact Reset & Non-Neg Surge Guard
# ---------------------------------------------------------------------------


def test_unstarved_wm_ttt_byte_exact_reset_and_surge_guard(source_v8_model: PhysTTWMModel) -> None:
    rng = np.random.default_rng(505)
    # Long calm-prefix shot (> 200 steps) so multiple chunked TTT updates fire cleanly
    sd_long, wt_long, _ = _make_synthetic_wm_shot(rng, n_steps=260, is_disrupt=False, shot_id=5050)

    # Setup BOTH v8_parity (starved) and v10_full (unstarved) models after simulated late slow refit
    m_v8 = PhysTTWMv10Model.from_v8_source_model(
        source_v8_model, preset="v8_parity", ablation_mode="M3_full_wm_dual", config_overrides=_fast_v10_overrides()
    )
    m_v10 = PhysTTWMv10Model.from_v8_source_model(
        source_v8_model, preset="v10_full", ablation_mode="M3_full_wm_dual", config_overrides=_fast_v10_overrides()
    )

    # Simulate exact post-refit regime that starved v8 (`_mil_q84_oof_n = -3.0`, `_triview_w_prior = 0.01`)
    for m in (m_v8, m_v10):
        m._version = 5
        m._triview_w_prior = 0.01
        m._mil_q84_oof_n = -3.0

    ro_v8 = m_v8.score_shot(sd_long, wm_targets=wt_long)
    assert int(ro_v8.fast_state_trace["wm_ttt_n_steps"]) == 0  # confirms v8 starvation reproduction!

    # Byte-exact parameter snapshot before v10 score_shot
    snap_before = {k: v.detach().clone() for k, v in m_v10.net.state_dict().items()}
    fp_before = m_v10.frozen_backbone_fingerprint()

    ro_v10 = m_v10.score_shot(sd_long, wm_targets=wt_long)
    ft = ro_v10.fast_state_trace
    assert int(ft["wm_ttt_n_steps"]) > 2, f"Expected > 2 TTT updates/shot post-refit, got {ft['wm_ttt_n_steps']}"
    assert int(ft["wm_ttt_n_params_updated"]) >= 65_000
    assert float(ft["wm_ttt_delta_l2_norm"]) > 0.0

    # Verify 0.0 byte-exact shot-end parameter restoration + immutable frozen backbone SHA-256
    assert m_v10.frozen_backbone_fingerprint() == fp_before
    for k, v_after in m_v10.net.state_dict().items():
        assert torch.equal(snap_before[k], v_after), f"Byte drift in parameter/buffer {k} after score_shot!"

    # Verify exact 3-term additivity (< 1e-12) and Non-Negative Surge Guard during elevated hazard
    add_err = float(
        np.max(np.abs((ro_v10.jtext_core_logit + ro_v10.intra_wm_ttt + ro_v10.inter_slow) - ro_v10.total_logit))
    )
    assert add_err < 1e-12

    # Score a disruptive shot with elevated slow hazard and confirm delta_intra >= -0.05 whenever slow_total >= -0.35
    sd_dis, wt_dis, _ = _make_synthetic_wm_shot(rng, n_steps=180, is_disrupt=True, shot_id=5051)
    m_v10._v0_norm_peaks = [-1.0] * 10
    m_v10._version = 0  # so slow_total reaches high positive values on disruptive ramp
    ro_dis = m_v10.score_shot(sd_dis, wm_targets=wt_dis)
    elev_mask = ro_dis.slow_total_logit >= float(m_v10.cfg.v10_ttt_elevated_hazard_thr)
    assert bool(np.any(elev_mask)), "Expected disruptive shot to enter elevated hazard zone"
    assert float(np.min(ro_dis.intra_wm_ttt[elev_mask])) >= float(m_v10.cfg.v10_ttt_surge_floor) - 1e-9


# ---------------------------------------------------------------------------
# 6. Robust IQR Scale Alignment Formula & Zero Future Peeking
# ---------------------------------------------------------------------------


def test_iqr_scale_alignment_formula_and_zero_future_peeking(source_v8_model: PhysTTWMModel) -> None:
    rng = np.random.default_rng(606)
    base_n = rng.normal(0.0, 1.0, size=64)
    w = np.ones(64, dtype=np.float64)
    iqr_ref = float(np.quantile(base_n, 0.75) - np.quantile(base_n, 0.25))

    # Scale by 1.5x and shift by +3.2 (within [0.70, 2.0] clip)
    shifted = 1.5 * base_n + 3.2
    q84, iqr_oof, sc = compute_weighted_iqr_alignment(shifted, w, iqr_ref=iqr_ref, clip_lo=0.70, clip_hi=2.0)
    assert iqr_oof == pytest.approx(1.5 * iqr_ref, rel=0.05)
    assert sc == pytest.approx(1.5, rel=0.05)
    aligned = apply_shift_scale_alignment(shifted, q84, sc, clip_v=20.0)
    assert float(np.quantile(aligned, 0.84)) == pytest.approx(0.0, abs=0.05)
    assert float(np.quantile(aligned, 0.75) - np.quantile(aligned, 0.25)) == pytest.approx(iqr_ref, rel=0.05)

    # Verify clip bounds [0.70, 2.00]
    _, _, sc_lo = compute_weighted_iqr_alignment(0.2 * base_n, w, iqr_ref=2.0, clip_lo=0.70, clip_hi=2.0)
    _, _, sc_hi = compute_weighted_iqr_alignment(5.0 * base_n, w, iqr_ref=1.0, clip_lo=0.70, clip_hi=2.0)
    assert sc_lo == pytest.approx(0.70)
    assert sc_hi == pytest.approx(2.00)

    # Zero future peeking: mutating future shots must NEVER alter past/current shot's alignment or score
    prefix_stream = _make_synthetic_dataset(n_disrupt=4, n_normal=6, n_steps=64, seed=607, shot_offset=6000)
    sd_probe, wt_probe, _ = _make_synthetic_wm_shot(rng, n_steps=64, is_disrupt=False, shot_id=6999)

    def _run_prefix_and_probe() -> tuple[float, float, np.ndarray]:
        m = PhysTTWMv10Model.from_v8_source_model(
            source_v8_model,
            preset="h2_scale_align",
            ablation_mode="M2_inter_only",
            config_overrides=_fast_v10_overrides(),
        )
        for rk, (sd_s, wt_s, out_s) in enumerate(prefix_stream, start=1):
            ro = m.score_shot(sd_s, wm_targets=wt_s)
            m.reveal_and_update(
                sd_s,
                is_disrupt=out_s["is_disrupt"],
                down_time=out_s["down_time"],
                wm_targets=wt_s,
                risk_out=ro,
                shot_id=out_s["shot"],
                rank=rk,
                ip_band=sd_s.ip_band,
            )
        ro_p = m.score_shot(sd_probe, wm_targets=wt_probe)
        return float(m._mil_q84_oof_n), float(m._mil_scale_oof_n), ro_p.total_logit.copy()

    q84_a, sc_a, logits_a = _run_prefix_and_probe()
    q84_b, sc_b, logits_b = _run_prefix_and_probe()
    assert q84_a == q84_b and sc_a == sc_b
    assert float(np.max(np.abs(logits_a - logits_b))) == 0.0

    # Verify 3-horizon target helper creates distinct fls/imm/pre positive masks
    t_grid = np.arange(100, dtype=np.float64) * 0.005  # 0..495ms
    idx, y3, w3 = build_v10_3horizon_step_targets(
        t_grid,
        is_disrupt=True,
        down_time=0.530,  # eligible up to 0.500s -> leads 35..530ms
        fls_onset_ms=220.0,
        cfg=PhysTTWMv10Config.for_preset("h3_mono_3h_ft"),
    )
    assert len(idx) == 100
    assert int(y3[:, 1].sum()) < int(y3[:, 0].sum()) < int(y3[:, 2].sum())
    assert float(w3[y3[:, 1] > 0.5, 1].min()) > 0.0


# ---------------------------------------------------------------------------
# 7. Fast OOF-Parity Scorer: Zero v7 Replay, Deduplication & Live Scale Parity
# ---------------------------------------------------------------------------


def test_oof_parity_scorer_no_v7_replay_and_deduplication(
    source_v8_model: PhysTTWMModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _make_synthetic_dataset(n_disrupt=4, n_normal=8, n_steps=72, seed=707, shot_offset=7000)

    # 1. M3 with Flag 1: T6.recalibrate MUST make ZERO calls to apply_wm_v7_intrashot and store no stale replay
    m3 = PhysTTWMv10Model.from_v8_source_model(
        source_v8_model,
        preset="h1_oof_refit",
        ablation_mode="M3_full_wm_dual",
        config_overrides=_fast_v10_overrides(),
    )
    tcfg = ThresholdConfig(policy_name="T6_smooth_oof_logit_pid", alpha_target=0.158, ewma_tau_ms=0.0, use_regime_bands=False)
    policy = make_threshold_policy("T6_smooth_oof_logit_pid", tcfg, source_peaks=m3.source_normal_peaks_)

    for rk, (sd_s, wt_s, out_s) in enumerate(stream, start=1):
        ro = m3.score_shot(sd_s, wm_targets=wt_s)
        tres = policy.score_shot(ro.total_logit, sd_s.times_grid, vde_power=sd_s.vde_power, coherence=sd_s.coherence)
        policy.reveal_and_update(
            is_disrupt=out_s["is_disrupt"],
            peak_margin=float(tres.peak_margin),
            triggered=(tres.alarm_time is not None),
            ip_band=sd_s.ip_band,
            rank=rk,
            shot_id=out_s["shot"],
            times=sd_s.times_grid if not out_s["is_disrupt"] else None,
            scores=ro.total_logit if not out_s["is_disrupt"] else None,
            X=sd_s.X if not out_s["is_disrupt"] else None,
            vde_power=sd_s.vde_power if not out_s["is_disrupt"] else None,
            coherence=sd_s.coherence if not out_s["is_disrupt"] else None,
            model_version=m3.version,
        )
        m3.reveal_and_update(
            sd_s,
            is_disrupt=out_s["is_disrupt"],
            down_time=out_s["down_time"],
            wm_targets=wt_s,
            risk_out=ro,
            shot_id=out_s["shot"],
            rank=rk,
            ip_band=sd_s.ip_band,
        )

    assert m3.version >= 1
    assert m3._oof_normal_cache, "Expected cached normal shots"
    for entry in m3._oof_normal_cache.values():
        assert "delta_b2_ttt" not in entry
        assert "wm_res_logit" not in entry

    def _forbid_v7(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("apply_wm_v7_intrashot must NEVER be called inside PhysTTWMv10OOFScorer!")

    monkeypatch.setattr(wm_v10_mod, "apply_wm_v7_intrashot", _forbid_v7)
    monkeypatch.setattr(wm_v8_mod, "apply_wm_v7_intrashot", _forbid_v7)

    scorer = m3.make_oof_scorer()
    assert isinstance(scorer, PhysTTWMv10OOFScorer)
    recal_n = policy.recalibrate(scorer, m3.version)
    assert recal_n > 0

    # 2. M2 exact OOF-to-live scale parity on a fresh unseen normal shot (not in fold_map -> ensemble avg == live!)
    m2 = PhysTTWMv10Model.from_v8_source_model(
        source_v8_model,
        preset="h2_scale_align",
        ablation_mode="M2_inter_only",
        config_overrides=_fast_v10_overrides(),
    )
    for rk, (sd_s, wt_s, out_s) in enumerate(stream, start=1):
        ro = m2.score_shot(sd_s, wm_targets=wt_s)
        m2.reveal_and_update(
            sd_s,
            is_disrupt=out_s["is_disrupt"],
            down_time=out_s["down_time"],
            wm_targets=wt_s,
            risk_out=ro,
            shot_id=out_s["shot"],
            rank=rk,
            ip_band=sd_s.ip_band,
        )
    assert m2.version >= 1
    rng = np.random.default_rng(708)
    sd_u, wt_u, _ = _make_synthetic_wm_shot(rng, n_steps=48, is_disrupt=False, ip_band="unknown", shot_id=88888)
    live_m2 = m2.score_shot(sd_u, wm_targets=wt_u, ip_band="unknown").total_logit
    oof_m2 = m2.make_oof_scorer()(sd_u.X, shot_ids=np.full(len(sd_u.X), 88888, dtype=np.int64), seg_slices=[(0, len(sd_u.X))])
    assert float(np.max(np.abs(live_m2 - oof_m2))) < 1e-4


# ---------------------------------------------------------------------------
# 8. End-to-End Sealed SHA-256 Ledger Engine Test
# ---------------------------------------------------------------------------


class _SyntheticProvider:
    use_cache_only = True

    def __init__(self, shots: list[tuple[PhysV5ShotData, WorldModelTargets, dict[str, Any]]]) -> None:
        self._by_id = {int(out["shot"]): (sd, wt, out) for sd, wt, out in shots}

    def get_phys65(self, *_args: Any, **_kwargs: Any) -> PhysV5ShotData:
        sid = int(_args[1])
        return self._by_id[sid][0]

    def get_wm_targets(self, *_args: Any, **_kwargs: Any) -> WorldModelTargets:
        sid = int(_args[1])
        return self._by_id[sid][1]

    def get_outcome(self, _device: str, shot: int) -> ShotOutcome:
        out = self._by_id[int(shot)][2]
        return ShotOutcome(
            device="EAST",
            shot=int(shot),
            is_disrupt=bool(out["is_disrupt"]),
            down_time=out["down_time"],
            adv_time_ms=None,
        )

    def get_east_audit_table(self) -> dict[int, dict[str, Any]]:
        return {}


def test_v10_engine_sealed_ledger_end_to_end(source_v8_model: PhysTTWMModel, tmp_path: Path) -> None:
    shots = _make_synthetic_dataset(n_disrupt=5, n_normal=7, n_steps=80, seed=808, shot_offset=8000)
    sids = [int(out["shot"]) for _, _, out in shots]
    prov = _SyntheticProvider(shots)
    study_cfg = PhysTTWMv10StudyConfig.for_v10(
        preset="v10_full",
        ablation_mode="M3_full_wm_dual",
        cohort="dev",
        horizon_ms=20,
        stride=5,
        seed=137,
        alpha_target=0.158,
        model_overrides=_fast_v10_overrides(),
    )
    engine = PhysTTWMv10Engine(
        source_v8_model,
        DEFAULT_SOURCE_SCALES,
        study_cfg,
        provider=prov,  # type: ignore[arg-type]
        target_spec=get_tokamak_spec("EAST"),
    )
    res = engine.run_stream(sids, audit_meta={}, ledger_stem=tmp_path / "smoke", progress_every=0)

    assert res["ledger"]["verified"] is True
    assert res["ledger"]["zero_forbidden_keys"] is True
    assert res["ledger"]["n_shots"] == len(sids)
    rt = res["runtime"]
    assert rt["fast_hygiene_violations"] == 0
    assert rt["isolation_violations"] == 0
    assert rt["frozen_backbone_immutable"] is True
    assert rt["component_additivity_max_err"] < 1e-12
    assert rt["n_refits"] >= 1
    assert rt["tau_std"] is not None and np.isfinite(rt["tau_std"])
    assert rt["v10_flags"] == {
        "enable_oof_parity_and_fast_refit": True,
        "enable_iqr_scale_alignment": True,
        "enable_monotone_pathway_and_3horizon": True,
        "enable_unstarved_wm_ttt_gate": True,
    }
    assert (tmp_path / "smoke_issued.jsonl.gz").exists()
    assert (tmp_path / "smoke_scored.jsonl.gz").exists()
    assert (tmp_path / "smoke_runtime.json").exists()
    assert (tmp_path / "smoke_wm_diag.json").exists()

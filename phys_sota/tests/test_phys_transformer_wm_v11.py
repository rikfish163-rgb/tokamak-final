"""Regression & Invariant Tests for `PhysTT-WM v11` and `east_scratch_crossover`.

Covers every consensus-mandated invariant from Gemini + Codex Agents 1, 2, 3:
  1. Strict >30ms deadline eligibility with ZERO post-deadline 6-step fallback.
  2. Neutral & strictly causal per-timestep Ip-band encoding (zero future lookahead).
  3. Physical-time stride scaling (`s5/s4/s2/s1`), integral delay check, and `validate_wm_grid`.
  4. `CausalTransformerV10` parameterized `window_len` & `conv_dilations` chunk parity.
  5. Common 5ms causal decision clock (Protocol A) & `k_step_envelope` (Protocol B) against 4ms transient.
  6. Smooth 2-step pooling + density-normalized shot score invariance to sequence length.
  7. Source-free `T6` startup determinism & `CausalEASTFeatureProvider` J-TEXT isolation.
  8. Pre-registered causal crossover `N*` & hard handoff strictly at `N* + 1`.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_transfer.data_io import (
    ShotOutcome,
    read_advanced_time,
    read_shot_advanced_time,
)
from adaptive_transfer.protocol_eval import verify_sealed_ledger, write_sealed_ledger
from phys_sota.east_scratch_crossover import (
    evaluate_crossover_and_c2,
    make_unit_east_scales,
)
from phys_sota.eval_phase_a_gate import evaluate_phase_a_gate_from_records
from phys_sota.phys_transformer_wm import (
    N_WM_CHANNELS,
    PhysTTWMConfig,
    _ip_band_to_onehot,
    train_phystt_wm_source,
)
from phys_sota.phys_transformer_wm_v10 import (
    CausalTransformerV10,
    PhysTTWMv10StudyConfig,
)
from phys_sota.phys_transformer_wm_v11 import (
    PhysTTWMv11Config,
    PhysTTWMv11Engine,
    PhysTTWMv11Model,
    PhysTTWMv11OOFScorer,
    _TriViewV11SlowRecord,
    build_v11_3horizon_step_targets,
    build_v11_preset_overrides,
    compute_causal_ip_band_encoding,
    density_normalized_shot_pool_torch,
    k_step_envelope,
    project_to_common_5ms_clock,
    resolve_physical_time_overrides,
    smooth_two_step_min_torch,
    validate_wm_grid,
)
from phys_sota.physics_features import DEFAULT_SOURCE_SCALES, get_tokamak_spec
from phys_sota.physics_theorems import (
    MONOTONE_CONSTRAINTS_V5,
    N_FEATURES_V5,
    PhysV5ShotData,
)
from phys_sota.run_wm_s2_study import (
    WMDataProvider,
    expected_verify_trace_ranks,
    verify_sealed_ledger_full,
    verify_trace_full,
)
from phys_sota.thresholds_multi import ThresholdConfig, make_threshold_policy
from phys_sota.world_model_targets import WorldModelTargets


def test_v11_strict_deadline_no_post_deadline_fallback() -> None:
    cfg = PhysTTWMv11Config(v11_strict_deadline_mask=True, deadline_ms=30.0)
    # All timestamps are within <= 30ms of down_time=1.000 -> must return EMPTY timely set!
    times = np.array([0.970, 0.975, 0.980, 0.985, 0.990, 0.995], dtype=np.float64)
    idx, y3, w3 = build_v11_3horizon_step_targets(
        times, is_disrupt=True, down_time=1.000, fls_onset_ms=100.0, cfg=cfg
    )
    assert len(idx) == 0
    assert y3.shape == (0, 3)
    assert w3.shape == (0, 3)

    # Exact boundary: 0.970 is 30.0ms before 1.000 -> excluded under strict >30ms!
    times2 = np.array([0.960, 0.965, 0.970, 0.975], dtype=np.float64)
    idx2, _, _ = build_v11_3horizon_step_targets(
        times2, is_disrupt=True, down_time=1.000, fls_onset_ms=100.0, cfg=cfg
    )
    assert list(idx2) == [0, 1]


def test_v11_ip_band_neutral_and_causal_prefix_fail_closed() -> None:
    # Neutral produces exact zeros (no unknown->high aliasing!)
    oh_n = _ip_band_to_onehot("neutral", 10)
    assert oh_n.shape == (10, 3)
    assert float(np.abs(oh_n).sum()) == 0.0
    rng = np.random.default_rng(42)
    X1 = rng.normal(0.0, 0.1, size=(60, 65)).astype(np.float32)
    assert compute_causal_ip_band_encoding(X1, "high", mode="neutral", stride=5) == "neutral"
    assert compute_causal_ip_band_encoding(X1, "low", mode="legacy", stride=5) == "low"

    # Disabled causal_prefix MUST fail closed (X[:,0] is nonnegative current-drop, not signed Ip!)
    with pytest.raises(NotImplementedError, match="causal_prefix"):
        compute_causal_ip_band_encoding(X1, "unknown", mode="causal_prefix", stride=5, prefix_ms=100.0)
    with pytest.raises(NotImplementedError, match="causal_prefix"):
        PhysTTWMv11Model(PhysTTWMv11Config(device="cpu", v11_ip_band_mode="causal_prefix"))


def test_physical_time_stride_scaling_and_wm_grid_validation() -> None:
    s5 = resolve_physical_time_overrides(stride=5, horizon_ms=20, time_policy="physical_v1")
    s2 = resolve_physical_time_overrides(stride=2, horizon_ms=20, time_policy="physical_v1")
    s1 = resolve_physical_time_overrides(stride=1, horizon_ms=20, time_policy="physical_v1")
    assert s5["window_len"] == 32 and s2["window_len"] == 80 and s1["window_len"] == 160
    assert s5["v11_confirm_steps"] == 2 and s2["v11_confirm_steps"] == 4 and s1["v11_confirm_steps"] == 6

    with pytest.raises(ValueError, match="integral WM delay"):
        resolve_physical_time_overrides(stride=3, horizon_ms=20, time_policy="physical_v1")

    cfg_s2 = PhysTTWMv11Config(horizon_ms=20, stride=2, time_policy="physical_v1")
    wt_good = WorldModelTargets(
        t_grid_ms=np.arange(10, dtype=np.int64) * 2,
        dx_obs=np.zeros((10, 23), dtype=np.float32),
        valid_obs=np.ones((10, 23), dtype=np.float32),
        dx_fut=np.zeros((10, 23), dtype=np.float32),
        valid_fut=np.ones((10, 23), dtype=np.float32),
        horizon_ms=20,
        stride=2,
    )
    validate_wm_grid(wt_good, cfg_s2, 10)

    wt_bad_stride = WorldModelTargets(
        t_grid_ms=np.arange(10, dtype=np.int64) * 5,
        dx_obs=np.zeros((10, 23), dtype=np.float32),
        valid_obs=np.ones((10, 23), dtype=np.float32),
        dx_fut=np.zeros((10, 23), dtype=np.float32),
        valid_fut=np.ones((10, 23), dtype=np.float32),
        horizon_ms=20,
        stride=5,
    )
    with pytest.raises(ValueError, match="WM target config mismatch"):
        validate_wm_grid(wt_bad_stride, cfg_s2, 10)


def test_causal_transformer_v10_parameterized_window_and_causality() -> None:
    torch.manual_seed(0)
    d_in = 16
    med = np.zeros(d_in, dtype=np.float32)
    iqr = np.ones(d_in, dtype=np.float32)
    knots = np.tile(np.linspace(-2.0, 2.0, 5, dtype=np.float32), (d_in, 1))
    net = CausalTransformerV10(
        d_in, med, iqr, knots, d_model=32, n_heads=4, dropout=0.0, window_len=80, conv_dilations=(2, 6, 18)
    )
    net.eval()
    x1 = torch.randn(1, 300, d_in)
    x2 = x1.clone()
    x2[:, 150:, :] += 5.0
    with torch.no_grad():
        y1 = net.forward_seq(x1)
        y2 = net.forward_seq(x2)
    # Strictly causal: prefix [0..149] must be identical despite future perturbation at t>=150
    assert torch.allclose(y1[:, :150], y2[:, :150], atol=1e-5)


def test_protocol_a_common_5ms_clock_and_protocol_b_4ms_transient() -> None:
    # 4ms transient pulse at s1 (samples at 10,11,12,13 ms = 4 samples)
    t_s1 = np.arange(50, dtype=np.float64) * 0.001
    z_s1 = np.zeros(50, dtype=np.float64)
    z_s1[10:14] = 1.5  # 4ms pulse

    # Protocol B at s1 requires confirm_steps=6 -> 4ms pulse MUST NOT trigger!
    env_b = k_step_envelope(z_s1, confirm_steps=6)
    assert float(np.max(env_b[np.isfinite(env_b)])) == 0.0

    # Protocol A common 5ms clock: at t=0,5,10,15ms only t=10ms sees 1.5 -> 2-step min is 0.0!
    ct, zv, _ = project_to_common_5ms_clock(t_s1, z_s1, clock_step_ms=5.0)
    env_a = k_step_envelope(zv, confirm_steps=2)
    assert len(ct) == 10
    assert float(np.max(env_a)) == 0.0


def test_density_normalized_shot_pool_is_length_invariant() -> None:
    # Constant logit c=2.0 must yield exact c=2.0 regardless of length L=100 vs L=500!
    z_short = torch.full((1, 100), 2.0)
    z_long = torch.full((1, 500), 2.0)
    m_short = torch.ones((1, 99), dtype=torch.bool)
    m_long = torch.ones((1, 499), dtype=torch.bool)
    s_short = density_normalized_shot_pool_torch(smooth_two_step_min_torch(z_short), m_short)
    s_long = density_normalized_shot_pool_torch(smooth_two_step_min_torch(z_long), m_long)
    assert abs(float(s_short.item()) - float(s_long.item())) < 1e-4


def test_source_free_t6_and_crossover_handoff(tmp_path: Path) -> None:
    # Source-free T6 startup: empty source_peaks must return inf threshold without crashing
    tcfg = ThresholdConfig(alpha_target=0.158, alpha_ceiling=0.182, source_prior_weight=0.0, use_regime_bands=False)
    pol = make_threshold_policy("T6_smooth_oof_logit_pid", source_peaks=np.empty(0, dtype=np.float64), cfg=tcfg)
    q0, neff0 = pol._global_quantile(0.158)
    assert math.isinf(q0) and neff0 == 0.0

    # Unit EAST scales have zero J-TEXT tag
    sc = make_unit_east_scales()
    assert "J-TEXT" not in sc.source_device

    # Synthetic crossover test: A beats T starting from rank 51 -> crossover confirmed at rank 250!
    p_t = tmp_path / "t.jsonl"
    p_a = tmp_path / "a.jsonl"
    with open(p_t, "w") as ft, open(p_a, "w") as fa:
        for i in range(1, 301):
            is_d = (i % 3 == 0)
            rt = {
                "rank": i,
                "shot_id": 50000 + i,
                "is_disrupt": is_d,
                "is_ready": True,
                "timely_peak": (1.0 if (is_d and i % 6 == 0) else (0.2 if is_d else (0.8 if i % 10 == 0 else 0.1))),
                "outcome_kind": ("Near" if (is_d and i % 6 == 0) else ("Miss" if is_d else ("FP" if i % 10 == 0 else "TN"))),
            }
            ra = {
                "rank": i,
                "shot_id": 50000 + i,
                "is_disrupt": is_d,
                "is_ready": (i >= 17),
                "timely_peak": (3.0 if is_d else -2.0),
                "outcome_kind": ("Near" if is_d else "TN"),
            }
            ft.write(json.dumps(rt) + "\n")
            fa.write(json.dumps(ra) + "\n")
    cx = evaluate_crossover_and_c2(p_t, p_a, window_size=200, step_size=25, min_d=40, min_n=80, consecutive_wins=3)
    assert cx["crossover_observed"] is True
    assert cx["n_star_rank"] == 250
    assert cx["first_deployed_pure_east_rank"] == 251


def test_v11_presets_build_cleanly() -> None:
    ov = build_v11_preset_overrides("v11_c1_explicit_decay", stride=2, horizon_ms=20, time_policy="physical_v1")
    assert ov["v11_strict_deadline_mask"] is True
    assert ov["v11_enable_tail_ranking"] is True
    assert ov["v11_enable_version_affine_calib"] is True
    assert ov["v11_enable_c1_explicit_decay"] is True
    assert ov["v10_triview_prior_w_floor"] == 0.0
    assert ov["window_len"] == 80

    ov6 = build_v11_preset_overrides("v11_v6_e3_hybrid", stride=5, horizon_ms=20, time_policy="legacy")
    assert ov6["v11_strict_deadline_mask"] is True
    assert ov6["v11_ip_band_mode"] == "neutral"
    assert ov6["v11_enable_tail_ranking"] is True
    assert ov6["v11_use_exact_2step_oof"] is True
    assert ov6.get("v11_enable_version_affine_calib", False) is False
    assert ov6["v11_enable_e3_hybrid_adv_label"] is True


def test_v11_v6_e3_hybrid_targets() -> None:
    times = np.arange(0.0, 1.005, 0.005, dtype=np.float64)
    cfg_v5 = PhysTTWMv11Config(v11_strict_deadline_mask=True, v11_enable_e3_hybrid_adv_label=False)
    cfg_v6 = PhysTTWMv11Config(
        v11_strict_deadline_mask=True,
        v11_enable_e3_hybrid_adv_label=True,
        v11_e3_safe_min_adv_ms=50.0,
        v11_e3_buffer_ms=20.0,
        v11_e3_neg_weight=1.0,
    )

    # 1. Missing adv_time_ms -> bit-for-bit identical to v11_v5 (early steps ignored w=0)
    idx5, y5, w5 = build_v11_3horizon_step_targets(
        times, is_disrupt=True, down_time=1.0, fls_onset_ms=150.0, cfg=cfg_v5, adv_time_ms=None
    )
    idx6, y6, w6 = build_v11_3horizon_step_targets(
        times, is_disrupt=True, down_time=1.0, fls_onset_ms=150.0, cfg=cfg_v6, adv_time_ms=None
    )
    assert np.array_equal(idx5, idx6) and np.array_equal(y5, y6) and np.array_equal(w5, w6)

    # 2. Fast VDE adv_time=15ms (<30ms) -> floored at 50ms, buffer (50, 70] w=0, >70ms explicit y=0 w=1
    idx_f, y_f, w_f = build_v11_3horizon_step_targets(
        times, is_disrupt=True, down_time=1.0, fls_onset_ms=150.0, cfg=cfg_v6, adv_time_ms=15.0
    )
    lead_f = (1.0 - times[idx_f]) * 1000.0
    assert np.all(lead_f > 30.0)  # zero post-deadline steps
    assert np.all(y_f[lead_f <= 50.0 + 1e-6] == 1.0)
    assert np.all(w_f[(lead_f > 50.0 + 1e-6) & (lead_f <= 70.0 + 1e-6)] == 0.0)
    assert np.all(y_f[lead_f > 70.0 + 1e-6] == 0.0)
    assert np.all(w_f[lead_f > 70.0 + 1e-6] == 1.0)

    # 3. Annotated adv_time=120ms -> <=120ms y=1, (120, 140] w=0, >140ms y=0 w=1
    idx_a, y_a, w_a = build_v11_3horizon_step_targets(
        times, is_disrupt=True, down_time=1.0, fls_onset_ms=150.0, cfg=cfg_v6, adv_time_ms=120.0
    )
    lead_a = (1.0 - times[idx_a]) * 1000.0
    assert np.all(y_a[lead_a <= 120.0 + 1e-6] == 1.0)
    assert np.all(w_a[(lead_a > 120.0 + 1e-6) & (lead_a <= 140.0 + 1e-6)] == 0.0)
    assert np.all(y_a[lead_a > 140.0 + 1e-6] == 0.0)
    assert np.all(w_a[lead_a > 140.0 + 1e-6] == 1.0)

    # 4. Zero adv_time_ms=0.0 is accepted (matching data_io.py) and floored at 50ms
    idx_z, y_z, w_z = build_v11_3horizon_step_targets(
        times, is_disrupt=True, down_time=1.0, fls_onset_ms=150.0, cfg=cfg_v6, adv_time_ms=0.0
    )
    assert np.array_equal(idx_z, idx_f) and np.array_equal(y_z, y_f) and np.array_equal(w_z, w_f)

    # 5. Invalid custom override combinations (E3 without strict deadline or tail ranking) fail fast
    with pytest.raises(ValueError, match="v11_enable_e3_hybrid_adv_label"):
        PhysTTWMv11Model(
            PhysTTWMv11Config(
                device="cpu",
                v11_enable_e3_hybrid_adv_label=True,
                v11_strict_deadline_mask=False,
                v11_enable_tail_ranking=True,
            )
        )
    with pytest.raises(ValueError, match="v11_enable_e3_hybrid_adv_label"):
        PhysTTWMv11Model(
            PhysTTWMv11Config(
                device="cpu",
                v11_enable_e3_hybrid_adv_label=True,
                v11_strict_deadline_mask=True,
                v11_enable_tail_ranking=False,
            )
        )


def test_v11_v6_e3_hybrid_fit_triview_buffer_only_and_singleton_zero_grad() -> None:
    """End-to-end `_fit_triview_single_view` regression for Codex 6.2sol's two pool_mb edge cases."""
    cfg_v6 = PhysTTWMv11Config(
        device="cpu",
        v11_strict_deadline_mask=True,
        v11_enable_tail_ranking=True,
        v11_enable_e3_hybrid_adv_label=True,
        v11_e3_safe_min_adv_ms=50.0,
        v11_e3_buffer_ms=20.0,
        v11_e3_neg_weight=1.0,
    )
    m = PhysTTWMv11Model(cfg_v6)
    grads_captured: list[torch.Tensor] = []

    class _ProbeNet(torch.nn.Module):
        def __init__(self, d_in: int) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(d_in, 3, bias=True)
            torch.nn.init.zeros_(self.lin.weight)
            torch.nn.init.constant_(self.lin.bias, 0.25)

        def forward_seq_3h(self, x: torch.Tensor) -> torch.Tensor:
            out = self.lin(x)
            if out.requires_grad:
                out.register_hook(lambda g: grads_captured.append(g.detach().clone()))
            return out

    m._make_triview_net = lambda vname, d_in, med, iqr, knots: _ProbeNet(d_in)  # type: ignore[method-assign]
    d_in = 4
    med = np.zeros(d_in, dtype=np.float32)
    iqr = np.ones(d_in, dtype=np.float32)
    knots = np.zeros((d_in, 3), dtype=np.float32)

    # Case A: Buffer-only + positive E3 disruptive shots (NO explicit y=0, w=1 negative steps!)
    # Leads: [65, 60, 55, 50, 45, 40, 35] ms -> first 3 are 20ms neutral buffer (y=0, w=0), last 4 are positive.
    times_buf = np.array([0.935, 0.940, 0.945, 0.950, 0.955, 0.960, 0.965], dtype=np.float64)
    idx_b, y3_b, w3_b = build_v11_3horizon_step_targets(
        times_buf, is_disrupt=True, down_time=1.0, fls_onset_ms=100.0, cfg=cfg_v6, adv_time_ms=50.0
    )
    assert len(idx_b) == 7
    assert np.all(w3_b[:3] == 0.0) and np.all(y3_b[:3] == 0.0)
    assert np.all(y3_b[3:] == 1.0) and np.all(w3_b[3:] > 0.0)
    assert not bool(((y3_b[:, 0] < 0.5) & (w3_b[:, 0] > 0.5)).any())  # zero explicit negatives!

    def _mk_rec(shot_id: int, is_d: bool, y3: np.ndarray, w3: np.ndarray, e3_active: bool) -> _TriViewV11SlowRecord:
        L = len(y3)
        return _TriViewV11SlowRecord(
            shot_id=shot_id,
            rank=shot_id,
            is_disrupt=is_d,
            is_fp=False,
            feat=np.ones((L, d_in), dtype=np.float32) * (0.5 if is_d else -0.5),
            z0=np.zeros(L, dtype=np.float32),
            y_step=y3[:, 0].astype(np.float32, copy=True),
            st_w=w3[:, 0].astype(np.float32, copy=True),
            y_3h=y3.astype(np.float32, copy=True),
            w_3h=w3.astype(np.float32, copy=True),
            peak_idx=0,
            e3_hybrid_active=e3_active,
        )

    y3_n = np.zeros((7, 3), dtype=np.float32)
    w3_n = np.ones((7, 3), dtype=np.float32)
    tr_buf = [
        (_mk_rec(1, True, y3_b, w3_b, e3_active=True), 1.0),
        (_mk_rec(2, True, y3_b, w3_b, e3_active=True), 1.0),
        (_mk_rec(3, False, y3_n, w3_n, e3_active=False), 1.0),
        (_mk_rec(4, False, y3_n, w3_n, e3_active=False), 1.0),
    ]
    grads_captured.clear()
    m._fit_triview_single_view("mono_pathway", tr_buf, [], wp=0.0, med=med, iqr=iqr, knots=knots, n_ep=1, pos_w=2.0, seed=137)
    assert len(grads_captured) == 1
    g_buf = grads_captured[0]  # (4, 7, 3), first 2 rows are disruptive (pos chunks precede neg chunks)
    # Buffer steps [:3] on both E3 disruptive rows MUST receive exact 0.0 gradient across all 3 horizons!
    assert float(g_buf[:2, :3, :].abs().max().item()) == 0.0
    assert float(g_buf[:2, 3:, :].abs().max().item()) > 0.0

    # Case B: Singleton timestep (T == 1) E3 disruptive record must NOT enter 1-step MIL/ranking pooling!
    y3_1p = np.ones((1, 3), dtype=np.float32)
    w3_1p_zero = np.zeros((1, 3), dtype=np.float32)  # zero step loss -> any gradient must come from MIL/tail!
    y3_1n = np.zeros((1, 3), dtype=np.float32)
    w3_1n = np.ones((1, 3), dtype=np.float32)
    tr_one = [
        (_mk_rec(11, True, y3_1p, w3_1p_zero, e3_active=True), 1.0),
        (_mk_rec(12, True, y3_1p, w3_1p_zero, e3_active=True), 1.0),
        (_mk_rec(13, False, y3_1n, w3_1n, e3_active=False), 1.0),
        (_mk_rec(14, False, y3_1n, w3_1n, e3_active=False), 1.0),
    ]
    grads_captured.clear()
    m._fit_triview_single_view("mono_pathway", tr_one, [], wp=0.0, med=med, iqr=iqr, knots=knots, n_ep=1, pos_w=2.0, seed=137)
    assert len(grads_captured) == 1
    g_one = grads_captured[0]  # (4, 1, 3)
    assert float(g_one[:2, :, :].abs().max().item()) == 0.0


def test_sealed_ledger_rejects_unmatched_trailing_rows(tmp_path: Path) -> None:
    stem = tmp_path / "ledger"
    issued = [{"rank": 1, "shot": 1001, "alarm_time": None}, {"rank": 2, "shot": 1002, "alarm_time": 0.5}]
    scored = [{"rank": 1, "shot": 1001, "is_disrupt": False}, {"rank": 2, "shot": 1002, "is_disrupt": True}]
    write_sealed_ledger(stem, issued, scored)
    iss_p = tmp_path / "ledger_issued.jsonl.gz"
    sco_p = tmp_path / "ledger_scored.jsonl.gz"
    assert verify_sealed_ledger(iss_p, sco_p) is True
    assert verify_sealed_ledger_full(iss_p, sco_p)["n_shots"] == 2

    # Append an unmatched trailing row to issued -> both verifiers must fail!
    with open(iss_p, "ab") as f:
        f.write(gzip.compress((json.dumps({"rank": 3, "shot": 1003, "alarm_time": None}) + "\n").encode("utf-8")))
    with pytest.raises(ValueError, match="row count mismatch"):
        verify_sealed_ledger(iss_p, sco_p)
    with pytest.raises(ValueError, match="(?i)row count mismatch"):
        verify_sealed_ledger_full(iss_p, sco_p)


def test_read_shot_advanced_time_stateless_no_cache(tmp_path: Path) -> None:
    adv_p = tmp_path / "AdvancedTime_EAST.json"
    adv_p.write_text('{\n    "100": 45.0,\n    "200": 80.0,\n    "300": null\n}\n', encoding="utf-8")
    assert read_shot_advanced_time("EAST", 100, adv_path=adv_p) == 45.0
    assert read_shot_advanced_time("EAST", 300, adv_path=adv_p) is None
    assert read_shot_advanced_time("EAST", 999, adv_path=adv_p) is None

    # Mutate shot 200 on disk AFTER reading shot 100 -> must observe new value (zero cross-shot cache!)
    adv_p.write_text('{\n    "100": 45.0,\n    "200": 125.5\n}\n', encoding="utf-8")
    assert read_shot_advanced_time("EAST", 200, adv_path=adv_p) == 125.5

    # Invalid negative entry raises ValueError
    adv_p.write_text('{"400": -3.0}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid AdvancedTime"):
        read_shot_advanced_time("EAST", 400, adv_path=adv_p)


def test_read_shot_advanced_time_real_east_parity() -> None:
    # Exact parity on real external EAST table for a sample of present & absent shots
    full_east = read_advanced_time("EAST")
    sample_ids = list(full_east.keys())[:10]
    for sid in sample_ids:
        assert read_shot_advanced_time("EAST", sid) == full_east[sid]
    assert read_shot_advanced_time("EAST", 99999999) is None


def test_v11_prereveal_disk_commit_verify_trace_and_counterfactual_invariance(tmp_path: Path) -> None:
    """Verify: (1) issued receipt is flushed to disk BEFORE get_outcome(), (2) verify_trace reproduces
    per-step SHA-256 digests, and (3) altering current/future adv_time_ms & labels produces bit-for-bit
    identical issued receipts up to and including the altered shot's pre-reveal prediction."""

    def _mk_syn_shot(rng: np.random.Generator, shot_id: int, is_disrupt: bool) -> tuple[PhysV5ShotData, WorldModelTargets, dict]:
        n_steps = 64
        times = 0.20 + np.arange(n_steps, dtype=np.float64) * 0.005
        X = rng.normal(0.0, 0.22, size=(n_steps, N_FEATURES_V5)).astype(np.float32)
        dx_obs = rng.normal(0.0, 0.16, size=(n_steps, N_WM_CHANNELS)).astype(np.float32)
        valid_obs = np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32)
        valid_obs[:4] = 0.0
        dx_obs[:4] = 0.0
        dx_fut = rng.normal(0.0, 0.16, size=(n_steps, N_WM_CHANNELS)).astype(np.float32)
        valid_fut = np.ones((n_steps, N_WM_CHANNELS), dtype=np.float32)
        valid_fut[-4:] = 0.0
        dx_fut[-4:] = 0.0
        down_time = None
        if is_disrupt:
            ramp = np.linspace(0.0, 3.0, 20, dtype=np.float32)
            for j, mc in enumerate(MONOTONE_CONSTRAINTS_V5):
                if mc == 1:
                    X[-20:, j] += ramp * 0.8
                elif mc == -1:
                    X[-20:, j] -= ramp * 0.8
            down_time = float(times[-1] + 0.015)
        sd = PhysV5ShotData(
            times_grid=times,
            X=X,
            vde_power=np.maximum(X[:, 0], 0.0).astype(np.float32),
            coherence=np.abs(X[:, 1]).astype(np.float32),
            fault_masks=np.ones((n_steps, 3), dtype=np.float32),
            ip_init_A=400_000.0,
            ip_band="mid",
        )
        wt = WorldModelTargets(
            horizon_ms=20,
            stride=5,
            dx_obs=dx_obs,
            valid_obs=valid_obs,
            dx_fut=dx_fut,
            valid_fut=valid_fut,
            t_grid_ms=np.arange(n_steps, dtype=np.int64) * 5,
        )
        return sd, wt, {"shot": shot_id, "is_disrupt": is_disrupt, "down_time": down_time}

    rng_src = np.random.default_rng(101)
    src_tr = [_mk_syn_shot(rng_src, 1000 + i, i < 4) for i in range(8)]
    src_va = [_mk_syn_shot(rng_src, 2000 + i, i < 2) for i in range(4)]
    src_cfg = PhysTTWMConfig(
        device="cpu",
        horizon_ms=20,
        stride=5,
        pretrain_epochs=2,
        pretrain_batch_size=32,
        pretrain_max_windows=128,
        meta_episode_len=32,
        meta_episodes_per_batch=4,
    )
    src_model, _ = train_phystt_wm_source(src_tr, config=src_cfg, val_shots=src_va)

    rng_ev = np.random.default_rng(2026)
    shot_ids = [50000 + i for i in range(12)]
    base_data: dict[int, tuple[PhysV5ShotData, WorldModelTargets, ShotOutcome]] = {}
    for i, sid in enumerate(shot_ids):
        is_d = (i % 2 == 0)
        sd, wt, meta = _mk_syn_shot(rng_ev, sid, is_d)
        adv_ms = (60.0 if is_d else None)
        base_data[sid] = (
            sd,
            wt,
            ShotOutcome(device="EAST", shot=sid, is_disrupt=is_d, down_time=meta["down_time"], adv_time_ms=adv_ms),
        )

    # Counterfactual stream B alters shot rank=7 (index 6)'s label, down_time, AND adv_time_ms,
    # plus flips/alters all future shots (>6)
    cf_data: dict[int, tuple[PhysV5ShotData, WorldModelTargets, ShotOutcome]] = dict(base_data)
    k_idx = 6  # rank 7 (after first refit at rank 4/6!)
    sid_k = shot_ids[k_idx]
    sd_k, wt_k, oc_k = base_data[sid_k]
    flipped_k = not oc_k.is_disrupt
    cf_data[sid_k] = (
        sd_k,
        wt_k,
        ShotOutcome(
            device="EAST",
            shot=sid_k,
            is_disrupt=flipped_k,
            down_time=(float(sd_k.times_grid[-1] + 0.015) if flipped_k else None),
            adv_time_ms=(220.0 if flipped_k else None),
        ),
    )
    for j in range(k_idx + 1, len(shot_ids)):
        sj = shot_ids[j]
        sd_j, wt_j, oc_j = base_data[sj]
        flipped_d = not oc_j.is_disrupt
        cf_data[sj] = (
            sd_j,
            wt_j,
            ShotOutcome(
                device="EAST",
                shot=sj,
                is_disrupt=flipped_d,
                down_time=(float(sd_j.times_grid[-1] + 0.015) if flipped_d else None),
                adv_time_ms=(180.0 if flipped_d else None),
            ),
        )

    class _SpyProvider:
        use_cache_only = False

        def __init__(self, table: dict, issued_path: Path) -> None:
            self._table = table
            self._issued_path = issued_path
            self.disk_verified_shots: list[int] = []

        def get_phys65(self, device: str, shot: int, **kwargs) -> PhysV5ShotData:
            return self._table[int(shot)][0]

        def get_wm_targets(self, device: str, shot: int, **kwargs) -> WorldModelTargets:
            return self._table[int(shot)][1]

        def get_outcome(self, device: str, shot: int) -> ShotOutcome:
            # STRICT PRE-REVEAL DISK CHECK: shot's issued receipt MUST ALREADY be flushed to disk!
            assert self._issued_path.exists(), f"Issued ledger missing before reveal of shot {shot}"
            with gzip.open(self._issued_path, "rt", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            assert len(rows) == len(self.disk_verified_shots) + 1
            assert int(rows[-1]["shot"]) == int(shot)
            assert "is_disrupt" not in rows[-1] and "down_time" not in rows[-1] and "adv_time_ms" not in rows[-1]
            self.disk_verified_shots.append(int(shot))
            return self._table[int(shot)][2]

        def get_east_audit_table(self) -> dict[int, dict]:
            return {}

    def _run_one(tag: str, table: dict) -> tuple[list[dict], Path, dict]:
        ov = build_v11_preset_overrides("v11_v6_e3_hybrid", stride=5, horizon_ms=20, time_policy="legacy")
        ov.update(
            {
                "min_support_per_class": 2,
                "v10_refit_every_early": 4,
                "v10_refit_every_mid": 4,
                "v10_refit_every_late": 4,
                "triview_epochs": 2,
                "triview_d_model_causal": 16,
                "triview_d_tok_ft": 16,
                "triview_realmlp_k": 2,
                "triview_realmlp_d_hid": 24,
                "v10_pathway_hidden": 8,
                "use_rsi_accept_gate": False,
                "device": "cpu",
            }
        )
        v10_ov = {
            k: v
            for k, v in ov.items()
            if k in PhysTTWMv11Config.__dataclass_fields__ and k not in ("horizon_ms", "stride", "seed", "device")
        }
        scfg = PhysTTWMv10StudyConfig.for_v10(
            preset="v10_2_sota",
            ablation_mode="M3_full_wm_dual",
            cohort="dev",
            horizon_ms=20,
            stride=5,
            seed=137,
            device="cpu",
            model_overrides=v10_ov,
            run_name=f"test_{tag}",
        )
        scfg.model_overrides.update(ov)
        stem = tmp_path / tag / "syn"
        iss_p = stem.parent / "syn_issued.jsonl.gz"
        spy = _SpyProvider(table, iss_p)
        torch.manual_seed(137)
        np.random.seed(137)
        eng = PhysTTWMv11Engine(src_model, DEFAULT_SOURCE_SCALES, scfg, provider=spy, target_spec=get_tokamak_spec("EAST"))
        res = eng.run_stream(shot_ids, audit_meta={}, ledger_stem=stem, progress_every=0)
        assert spy.disk_verified_shots == shot_ids
        assert res["runtime"]["receipts_committed_pre_reveal"] is True
        with gzip.open(iss_p, "rt", encoding="utf-8") as f:
            iss_rows = [json.loads(line) for line in f if line.strip()]
        return iss_rows, stem, res

    iss_a, stem_a, res_a = _run_one("stream_a", base_data)
    iss_b, _stem_b, _res_b = _run_one("stream_b", cf_data)

    # Complete issued_record counterfactual invariance up to AND INCLUDING shot k_idx (rank 7),
    # excluding ONLY timing-sensitive `predict_ms`!
    for r_i in range(k_idx + 1):
        rec_a = {k: v for k, v in iss_a[r_i].items() if k != "predict_ms"}
        rec_b = {k: v for k, v in iss_b[r_i].items() if k != "predict_ms"}
        assert rec_a == rec_b, f"Issued record mismatch at rank {r_i + 1}:\nA={rec_a}\nB={rec_b}"

    # Verify tracked commit count & independent `verify_trace_full` validator + rank_pauc10 in metrics
    assert res_a["runtime"]["receipts_committed_pre_reveal"] is True
    assert res_a["runtime"]["receipts_committed_count"] == len(shot_ids)
    assert res_a["runtime"]["verify_trace_verified"] is True
    assert res_a["metrics"]["rank_pauc10_shen"] is not None
    assert res_a["runtime"]["source_scales_fingerprint"] == DEFAULT_SOURCE_SCALES.fingerprint()
    assert len(res_a["runtime"]["source_scales_sha256"]) == 64

    trace_p = stem_a.parent / "syn_verify_trace.npz"
    iss_p_a = stem_a.parent / "syn_issued.jsonl.gz"
    sco_p_a = stem_a.parent / "syn_scored.jsonl.gz"
    vt_res = verify_trace_full(
        trace_p,
        iss_p_a,
        sco_p_a,
        expected_sha256=res_a["runtime"]["verify_trace_sha256"],
        expected_total_shots=len(shot_ids),
    )
    assert vt_res["verified"] is True and vt_res["n_traced_shots"] == len(shot_ids)

    # Tampered trace (wrong score byte) MUST be rejected by `verify_trace_full`
    bad_trace_p = tmp_path / "bad_verify_trace.npz"
    with np.load(trace_p, allow_pickle=False) as z:
        bad_tot = z["total_logit"].copy()
        bad_tot[0] += 0.5
        np.savez_compressed(
            bad_trace_p,
            ranks=z["ranks"],
            shot_ids=z["shot_ids"],
            offsets=z["offsets"],
            t_grid=z["t_grid"],
            total_logit=bad_tot,
            rank_logit=z["rank_logit"],
        )
    with pytest.raises(ValueError, match="scores_sha256 mismatch"):
        verify_trace_full(bad_trace_p, iss_p_a, sco_p_a, expected_total_shots=len(shot_ids))

    # Sampled rank list contract for large cohorts (360 dev & 2593 S2)
    assert expected_verify_trace_ranks(360) == [r for r in range(1, 361) if r <= 70 or r % 40 == 0]
    assert expected_verify_trace_ranks(2593)[:70] == list(range(1, 71))
    assert 80 in expected_verify_trace_ranks(2593) and 2560 in expected_verify_trace_ranks(2593)

    # Annotation-independent source scales init check (must not load outcomes_and_audit.json)
    prov = WMDataProvider(use_cache_only=False)
    _ = prov.get_source_scales(stride=5, source_device="J-TEXT")
    assert prov._meta_loaded is None


def test_phase_a_gate_strict_win_worst_seed_floor_and_provenance() -> None:
    def _mk(
        optpr: float,
        near: float,
        fpr: float,
        era: float,
        raw_p: float,
        rk_p: float,
        gpu: str = "GPU-2-UUID",
        det: bool = True,
        snap: str = "snap_abc",
    ) -> dict:
        return {
            "optpr": optpr,
            "neartpr": near,
            "fpr": fpr,
            "max_era_fpr": era,
            "raw_pauc10": raw_p,
            "rank_pauc10": rk_p,
            "checkpoint_sha256": "ckpt_abc",
            "config_sha256": "cfg_abc",
            "source_scales_fingerprint": "fp_abc",
            "source_scales_sha256": "sc_abc",
            "code_snapshot_sha256": snap,
            "torch_version": "2.6.0",
            "cuda_version": "12.4",
            "driver_version": "550.54",
            "gpu_uuid": gpu,
            "deterministic_mode": det,
        }

    # Passing 3-seed scenario
    s2_ok = {
        137: (_mk(0.90, 0.63, 0.17, 0.21, 0.715, 0.730, "GPU-2-UUID"), _mk(0.901, 0.630, 0.171, 0.212, 0.716, 0.735, "GPU-2-UUID")),
        2025: (_mk(0.90, 0.63, 0.17, 0.21, 0.715, 0.730, "GPU-4-UUID"), _mk(0.900, 0.629, 0.172, 0.215, 0.715, 0.733, "GPU-4-UUID")),
        777: (_mk(0.90, 0.63, 0.17, 0.21, 0.715, 0.730, "GPU-2-UUID"), _mk(0.899, 0.628, 0.173, 0.214, 0.714, 0.729, "GPU-2-UUID")),
    }
    dev_ok = {
        137: (_mk(0.86, 0.81, 0.16, 0.20, 0.630, 0.635, "GPU-2-UUID"), _mk(0.855, 0.81, 0.15, 0.19, 0.628, 0.633, "GPU-2-UUID")),
        2025: (_mk(0.86, 0.81, 0.16, 0.20, 0.630, 0.635, "GPU-4-UUID"), _mk(0.860, 0.81, 0.15, 0.19, 0.631, 0.636, "GPU-4-UUID")),
        777: (_mk(0.86, 0.81, 0.16, 0.20, 0.630, 0.635, "GPU-2-UUID"), _mk(0.855, 0.81, 0.15, 0.19, 0.629, 0.632, "GPU-2-UUID")),
    }
    r_ok = evaluate_phase_a_gate_from_records(s2_ok, dev_ok)
    assert r_ok["promote_v6"] is True and r_ok["failed_checks"] == []

    # Worst-seed floor failure even when 3-seed mean still passes
    s2_bad_floor = dict(s2_ok)
    s2_bad_floor[777] = (
        _mk(0.90, 0.63, 0.17, 0.21, 0.715, 0.730, "GPU-2-UUID"),
        _mk(0.885, 0.628, 0.173, 0.214, 0.714, 0.729, "GPU-2-UUID"),
    )
    r_floor = evaluate_phase_a_gate_from_records(s2_bad_floor, dev_ok)
    assert r_floor["promote_v6"] is False and "s2_optpr_worst_delta" in r_floor["failed_checks"]

    # Cross-GPU UUID pairing failure
    s2_bad_gpu = dict(s2_ok)
    s2_bad_gpu[777] = (s2_ok[777][0], _mk(0.899, 0.628, 0.173, 0.214, 0.714, 0.729, "GPU-4-UUID"))
    r_gpu = evaluate_phase_a_gate_from_records(s2_bad_gpu, dev_ok)
    assert r_gpu["promote_v6"] is False and "same_gpu_uuid_s2_seed777" in r_gpu["failed_checks"]

    # Non-deterministic or mismatched source snapshot must fail closed
    s2_bad_det = dict(s2_ok)
    s2_bad_det[137] = (s2_ok[137][0], _mk(0.901, 0.630, 0.171, 0.212, 0.716, 0.735, "GPU-2-UUID", det=False))
    r_det = evaluate_phase_a_gate_from_records(s2_bad_det, dev_ok)
    assert r_det["promote_v6"] is False and "provenance_all_deterministic_mode" in r_det["failed_checks"]

    s2_bad_snap = dict(s2_ok)
    s2_bad_snap[137] = (s2_ok[137][0], _mk(0.901, 0.630, 0.171, 0.212, 0.716, 0.735, "GPU-2-UUID", snap="other_snap"))
    r_snap = evaluate_phase_a_gate_from_records(s2_bad_snap, dev_ok)
    assert r_snap["promote_v6"] is False and "provenance_unique_code_snapshot_sha256" in r_snap["failed_checks"]


def test_phase_a_gate_independent_auroc_check_and_json_norm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hashlib import sha256

    import phys_sota.eval_phase_a_gate as gate_mod
    from phys_sota.two_stage_handoff_study import _ArmLedgerWriter

    assert gate_mod._json_norm((1, 3, 9)) == [1, 3, 9]

    shots = [60001 + i for i in range(22)]
    monkeypatch.setattr(gate_mod, "load_east_splits", lambda: {"balanced360": shots})

    run_dir = tmp_path / "dev_v5_seed137"
    w = _ArmLedgerWriter(run_dir, "balanced360", total_shots=22)
    for i, sid in enumerate(shots):
        r1 = i + 1
        t = 0.2 + np.arange(6, dtype=np.float64) * 0.005
        lg = np.full(6, float(i) - 10.0, dtype=np.float64)
        rk = lg - 0.1
        is_d = i >= 20
        is_hit = i == 21
        dig = w.commit_pre_reveal(
            {
                "rank": r1,
                "shot": sid,
                "alarm_time": (0.21 if is_hit else None),
                "n_grid_steps": 6,
                "scores_sha256": sha256(lg.tobytes()).hexdigest()[:16],
                "rank_scores_sha256": sha256(rk.tobytes()).hexdigest()[:16],
            },
            t_grid=t,
            total_logit=lg,
            rank_logit=rk,
        )
        w.commit_post_reveal(
            {
                "rank": r1,
                "shot": sid,
                "is_disrupt": is_d,
                "down_time": (1.0 if is_d else None),
                "alarm_time": (0.21 if is_hit else None),
                "outcome_kind": ("Near" if is_hit else ("Miss" if is_d else "TN")),
                "lead_ms": (790.0 if is_hit else None),
                "timely_peak": float(np.max(lg)),
                "margin_peak": float(np.max(lg)),
                "rank_timely_peak": float(np.max(rk)),
                "era": "E2",
            },
            dig,
        )
    audit = w.close_and_verify()

    ov_raw = build_v11_preset_overrides("v11_fix3_tail_rank", stride=5, horizon_ms=20, time_policy="legacy")
    ov_json = json.loads(json.dumps(ov_raw))
    base_meta = {
        "v11_preset": "v11_fix3_tail_rank",
        "config_sha256": "c" * 64,
        "checkpoint_sha256": "k" * 64,
        "config": {"seed": 137, "model_overrides": ov_json},
        "metrics": {
            "operational_tpr": 0.5,
            "near_tpr": 0.5,
            "fpr": 0.0,
            "timely_auroc": 1.0,
            "rank_auroc": 1.0,
            "pauc10_shen": 1.0,
            "rank_pauc10_shen": 1.0,
        },
        "runtime": {
            "n_eval_shots": 22,
            "use_cache_only": False,
            "receipts_committed_pre_reveal": True,
            "receipts_committed_count": 22,
            "fast_hygiene_violations": 0,
            "isolation_violations": 0,
            "frozen_backbone_immutable": True,
            "component_additivity_max_err": 0.0,
            "verify_trace_sha256": audit["verify_trace_sha256"],
            "source_scales_fingerprint": "fp",
            "source_scales_sha256": "s" * 64,
            "env_manifest": {
                "git_rev": "rev",
                "code_snapshot_sha256": "d" * 64,
                "torch_version": "2.6",
                "cuda_version": "12.4",
                "driver_version": "550",
                "gpu_uuid": "GPU-1",
                "gpu_name": "4090",
                "cuda_visible_devices": "0",
                "deterministic_mode": True,
            },
        },
    }
    (run_dir / "metrics.json").write_text(json.dumps(base_meta), encoding="utf-8")
    rec = gate_mod._audit_single_run(
        run_dir, expected_n=22, expected_split="balanced360", expected_preset="v11_fix3_tail_rank", expected_seed=137
    )
    assert rec["raw_auroc"] == 1.0 and rec["rank_auroc"] == 1.0

    # Tampering saved rank_auroc MUST fail closed!
    bad_meta = json.loads(json.dumps(base_meta))
    bad_meta["metrics"]["rank_auroc"] = 0.99
    (run_dir / "metrics.json").write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="saved rank AUROC"):
        gate_mod._audit_single_run(
            run_dir, expected_n=22, expected_split="balanced360", expected_preset="v11_fix3_tail_rank", expected_seed=137
        )


def test_v11_oof_scorer_neutral_parity_fast_and_fallback_and_clone() -> None:
    """Codex P0 + Round-2 regressions: cached/uncached OOF (fast & fallback), live ndarray, clone, and v11_v5 invariance."""

    class _IpBandProbe(torch.nn.Module):
        def forward_seq(self, x: torch.Tensor) -> torch.Tensor:
            # Columns 102:105 are `_ip_band_to_onehot` in `_build_triview_features` (both M2 D=105 & M3 D=110)
            weights = torch.tensor([1.0, 2.0, 4.0], dtype=x.dtype, device=x.device)
            return (x[:, :, 102:105] * weights).sum(dim=-1)

    rng = np.random.default_rng(123)
    T = 40
    X_shot = np.abs(rng.normal(0.0, 0.1, size=(T, N_FEATURES_V5))).astype(np.float32)
    X_uncached = np.abs(rng.normal(0.0, 0.1, size=(25, N_FEATURES_V5))).astype(np.float32)

    def _make_probe_model(mode: str, *, fast_oof: bool) -> PhysTTWMv11Model:
        torch.manual_seed(7)
        cfg = PhysTTWMv11Config(
            device="cpu",
            use_fast_intra=False,
            use_slow_inter=True,
            use_triview_slow=True,
            enable_oof_parity_and_fast_refit=fast_oof,
            enable_iqr_scale_alignment=False,
            v10_full_shot_oof_peak_parity=False,
            triview_alpha_start_shots=-100.0,
            v11_ip_band_mode=mode,
            stride=5,
        )
        model = PhysTTWMv11Model(cfg)
        model._triview_fold_bundles = [[("probe", 1.0, _IpBandProbe())]]
        model._v1_fold_states = []
        model._version = 2
        model._mil_q84_oof_n = 0.0
        model._mil_scale_oof_n = 1.0
        return model

    def _run_oof_for_mode(mode: str, cached_band: str, *, fast_oof: bool) -> tuple[np.ndarray, np.ndarray]:
        model = _make_probe_model(mode, fast_oof=fast_oof)
        model._oof_normal_cache[90001] = {
            "X": X_shot.copy(),
            "fm": np.ones((T, 3), dtype=np.float32),
            "ip_band": cached_band,
            "z_jtext": np.zeros(T, dtype=np.float32),
            "p_slow": np.zeros((T, 5), dtype=np.float32),
            "p_mod": np.zeros((T, 5), dtype=np.float32),
            "thm": np.zeros((T, 4), dtype=np.float32),
            "group_scores": np.zeros((T, 5), dtype=np.float32),
        }
        scorer = PhysTTWMv11OOFScorer(model)
        s_cached = scorer(X_shot, shot_ids=np.full(T, 90001, dtype=np.int64))
        s_uncached = scorer(X_uncached, shot_ids=np.full(len(X_uncached), 99999, dtype=np.int64))
        assert model._oof_normal_cache[90001]["ip_band"] == cached_band  # metadata preserved
        return s_cached, s_uncached

    # 1) Both enable_oof_parity_and_fast_refit=True AND False MUST obey neutral mode on cached & uncached OOF!
    for fast_oof in (True, False):
        c_low, u_neutral = _run_oof_for_mode("neutral", "low", fast_oof=fast_oof)
        c_mid, _ = _run_oof_for_mode("neutral", "mid", fast_oof=fast_oof)
        c_high, _ = _run_oof_for_mode("neutral", "high", fast_oof=fast_oof)
        np.testing.assert_allclose(c_low, 0.0, atol=1e-6)
        np.testing.assert_array_equal(c_low, c_mid)
        np.testing.assert_array_equal(c_low, c_high)

        l_low, u_legacy = _run_oof_for_mode("legacy", "low", fast_oof=fast_oof)
        l_mid, _ = _run_oof_for_mode("legacy", "mid", fast_oof=fast_oof)
        l_high, _ = _run_oof_for_mode("legacy", "high", fast_oof=fast_oof)
        assert float(np.mean(l_high)) > float(np.mean(l_mid)) > float(np.mean(l_low)) > 0.0
        # Uncached neutral stays lower than legacy "unknown"->high (+4.0 probe) on both OOF paths
        assert float(np.mean(u_legacy - u_neutral)) > 1.0

    # 2) Live score_shot MUST NOT stringify ndarray ip_band (v10.py:2043 / wm.py:6073 regression)
    live_model = _make_probe_model("legacy", fast_oof=True)
    times = np.arange(T, dtype=np.float64) * 0.005
    shot_dict = {"X": X_shot, "times": times, "ip_band": "unknown"}
    low_oh = np.zeros((T, 3), dtype=np.float32)
    low_oh[:, 0] = 1.0
    out_arr = live_model.score_shot(shot_dict, ip_band=low_oh)
    out_low = live_model.score_shot(shot_dict, ip_band="low")
    out_high = live_model.score_shot(shot_dict, ip_band="high")
    np.testing.assert_allclose(out_arr.total_logit, out_low.total_logit, atol=1e-6)
    assert float(np.mean(out_high.total_logit - out_arr.total_logit)) > 1.0

    # 3) clone_fresh_for_stream MUST preserve PhysTTWMv11Model subclass and v11 config overrides
    src_v11 = _make_probe_model("legacy", fast_oof=True)
    cloned = src_v11.clone_fresh_for_stream(
        config_overrides={"v11_ip_band_mode": "neutral", "v11_enable_tail_ranking": True}
    )
    assert isinstance(cloned, PhysTTWMv11Model)
    assert cloned.cfg.v11_ip_band_mode == "neutral"
    assert cloned.cfg.v11_enable_tail_ranking is True
    assert cloned._encode_ip_band_for_triview(X_shot, "high") == "neutral"

    # 4) v11_v5 mainline preset (`v11_fix3_tail_rank`) stays strictly invariant to ip_band across live & OOF
    ov_v5 = build_v11_preset_overrides("v11_fix3_tail_rank")
    assert ov_v5["v11_ip_band_mode"] == "neutral"
    assert ov_v5["enable_oof_parity_and_fast_refit"] is True
    v5_live = _make_probe_model("neutral", fast_oof=True)
    out_v5_low = v5_live.score_shot(shot_dict, ip_band="low")
    out_v5_high = v5_live.score_shot(shot_dict, ip_band="high")
    out_v5_unk = v5_live.score_shot(shot_dict, ip_band="unknown")
    np.testing.assert_array_equal(out_v5_low.total_logit, out_v5_high.total_logit)
    np.testing.assert_array_equal(out_v5_low.total_logit, out_v5_unk.total_logit)


def test_full_runtime_snapshot_sha256_manifest_coverage() -> None:
    """Ensure collect_env_manifest records both 7-file legacy hash and full runtime dependency hash."""
    from phys_sota.run_wm_s2_study import (
        collect_env_manifest,
        compute_code_snapshot_sha256,
        compute_full_runtime_snapshot_sha256,
    )

    h7 = compute_code_snapshot_sha256()
    h_full = compute_full_runtime_snapshot_sha256()
    assert len(h7) == 64 and len(h_full) == 64
    assert h7 != h_full
    assert h_full == compute_full_runtime_snapshot_sha256()
    manifest = collect_env_manifest(deterministic_mode=True)
    assert manifest["code_snapshot_sha256"] == h7
    assert manifest["full_runtime_snapshot_sha256"] == h_full

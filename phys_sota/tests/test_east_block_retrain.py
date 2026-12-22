"""Unit tests for Pure-EAST block-chronological retraining & AdvancedTime labeling arms."""
from __future__ import annotations

import itertools

import numpy as np
import torch

from adaptive_transfer.protocol_eval import classify_alarm
from phys_sota.east_block_retrain_study import (
    EAST_PURE_DIM,
    EASTGroupTransformer,
    _BlockShotRecord,
    _eval_stream_metrics,
    _fit_ple_stats,
    _train_single_view,
    build_block_schedule,
    build_east_step_targets,
)


def test_block_schedule_exact_partition() -> None:
    blocks = build_block_schedule(2593, t0=100, early_step=100, early_end=500, late_step=200)
    assert blocks[0] == (100, 200)
    assert blocks[3] == (400, 500)
    assert blocks[4] == (500, 700)
    assert blocks[-1][1] == 2593
    assert len(blocks) == 15
    for (s0, e0), (s1, _e1) in itertools.pairwise(blocks):
        assert e0 == s1
        assert s0 < e0


def test_labeling_e1_adv_hard_vs_e2_buf20_vs_e3_safe50() -> None:
    # 5ms grid from 0.000s to 1.000s (down_time = 1.000s, adv_time_ms = 20ms < 30ms)
    times = np.arange(0.0, 1.005, 0.005, dtype=np.float64)
    lead_ms = (1.0 - times) * 1000.0

    # E1: < down_time - 20ms -> y=0, w=1; [down_time - 20ms, down_time] -> y=1, w=2
    y1, w1, rm1 = build_east_step_targets(
        times, is_disrupt=True, down_time=1.0, adv_time_ms=20.0, label_mode="E1_adv_hard", pos_weight=2.0
    )
    assert np.all(y1[lead_ms > 20.0 + 1e-6, 0] == 0.0)
    assert np.all(w1[lead_ms > 20.0 + 1e-6, 0] == 1.0)
    assert np.all(y1[(lead_ms >= 0.0) & (lead_ms <= 20.0 + 1e-6), 0] == 1.0)
    assert np.all(w1[(lead_ms >= 0.0) & (lead_ms <= 20.0 + 1e-6), 0] == 2.0)
    assert np.array_equal(rm1, (lead_ms >= -1e-6) & (lead_ms <= 20.0 + 1e-6))

    # E2: 20ms neutral buffer in (20ms, 40ms] MUST have w == 0.0!
    y2, w2, _ = build_east_step_targets(
        times, is_disrupt=True, down_time=1.0, adv_time_ms=20.0, label_mode="E2_adv_buf20", pos_weight=2.0
    )
    buf_mask = (lead_ms > 20.0 + 1e-6) & (lead_ms <= 40.0 + 1e-6)
    assert np.any(buf_mask)
    assert np.all(w2[buf_mask, 0] == 0.0)
    assert np.all(w2[lead_ms > 40.0 + 1e-6, 0] == 1.0)
    assert np.all(y2[lead_ms > 40.0 + 1e-6, 0] == 0.0)

    # E3: safe floor 50ms + 20ms buffer -> positives strictly in [30ms, 50ms], buffer in (50ms, 70ms], neg > 70ms
    y3, w3, rm3 = build_east_step_targets(
        times, is_disrupt=True, down_time=1.0, adv_time_ms=20.0, label_mode="E3_adv_safe50_buf20", pos_weight=2.0
    )
    assert np.all(w3[lead_ms <= 30.0 + 1e-6, 0] == 0.0)  # post-deadline excluded (strict >30ms)!
    assert np.all(y3[(lead_ms > 30.0 + 1e-6) & (lead_ms <= 50.0 + 1e-6), 0] == 1.0)
    assert np.all(w3[(lead_ms > 50.0 + 1e-6) & (lead_ms <= 70.0 + 1e-6), 0] == 0.0)
    assert np.all(y3[lead_ms > 70.0 + 1e-6, 0] == 0.0)
    assert np.all(w3[lead_ms > 70.0 + 1e-6, 0] == 1.0)
    assert not np.any(rm3[lead_ms < 30.0 - 1e-6])


def test_missing_adv_time_fallback_150ms() -> None:
    times = np.arange(0.0, 1.005, 0.005, dtype=np.float64)
    lead_ms = (1.0 - times) * 1000.0
    y2, w2, _ = build_east_step_targets(
        times, is_disrupt=True, down_time=1.0, adv_time_ms=None, label_mode="E2_adv_buf20", pos_weight=2.0
    )
    assert np.all(y2[(lead_ms >= 0.0) & (lead_ms <= 150.0 + 1e-6), 0] == 1.0)
    assert np.all(w2[(lead_ms > 150.0 + 1e-6) & (lead_ms <= 170.0 + 1e-6), 0] == 0.0)
    assert np.all(w2[lead_ms > 170.0 + 1e-6, 0] == 1.0)


def test_east_group_transformer_pure_68d_forward() -> None:
    med = np.zeros(EAST_PURE_DIM, dtype=np.float32)
    iqr = np.ones(EAST_PURE_DIM, dtype=np.float32)
    knots = np.tile(np.linspace(-1.0, 1.0, 9, dtype=np.float32), (EAST_PURE_DIM, 1))
    model = EASTGroupTransformer(EAST_PURE_DIM, med, iqr, knots)
    x = torch.randn(2, 40, EAST_PURE_DIM)
    out3 = model.forward_seq_3h(x)
    out1 = model.forward_seq(x)
    assert out3.shape == (2, 40, 3)
    assert out1.shape == (2, 40)
    assert torch.isfinite(out3).all()


def test_p0_regression_2step_mask_and_optpr_kind() -> None:
    # P0 #1: Both views train cleanly with T vs T-1 smooth 2-step pair mask
    rng = np.random.default_rng(7)
    recs = []
    times = np.arange(0.0, 0.30, 0.005, dtype=np.float64)
    for i in range(6):
        is_d = i < 3
        y3, w3, rm = build_east_step_targets(
            times,
            is_disrupt=is_d,
            down_time=(0.295 if is_d else None),
            adv_time_ms=(40.0 if is_d else None),
            label_mode="E2_adv_buf20",
        )
        recs.append(
            _BlockShotRecord(
                shot_id=1000 + i,
                rank=i,
                feat=rng.standard_normal((len(times), EAST_PURE_DIM)).astype(np.float32),
                times=times,
                is_disrupt=is_d,
                down_time=(0.295 if is_d else None),
                adv_time_ms=(40.0 if is_d else None),
                y_3h=y3,
                w_3h=w3,
                rank_mask=rm,
            )
        )
    med, iqr, knots = _fit_ple_stats(recs)
    for vname in ("causal_tf", "east_group"):
        net = _train_single_view(
            vname, recs, recs[:2], med, iqr, knots, device=torch.device("cpu"), n_epochs=1, seed=137
        )
        out = net.forward_seq(torch.from_numpy(recs[0].feat).unsqueeze(0))
        assert torch.isfinite(out).all()

    # P0 #2: classify_alarm returns "Near"/"Early" and _eval_stream_metrics scores OpTPR == 1.0
    k_near, _ = classify_alarm(0.80, 1.00, deadline_ms=30.0, near_upper_ms=3000.0)
    k_early, _ = classify_alarm(0.50, 5.00, deadline_ms=30.0, near_upper_ms=3000.0)
    assert k_near == "Near" and k_early == "Early"
    rows = [
        {"is_disrupt": True, "outcome_kind": k_near, "alarm_time": 0.80, "timely_peak": 2.0},
        {"is_disrupt": True, "outcome_kind": k_early, "alarm_time": 0.50, "timely_peak": 1.5},
        {"is_disrupt": False, "outcome_kind": "TN", "alarm_time": None, "timely_peak": -1.0},
    ]
    m = _eval_stream_metrics(rows, "timely_peak")
    assert m["operational_tpr"] == 1.0
    assert m["near_tpr"] == 0.5
    assert m["fpr"] == 0.0

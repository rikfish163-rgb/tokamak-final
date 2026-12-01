"""Observable routing boundaries and strictly causal low-current training examples."""
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def band(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    return import_module("low_band")


def test_band_requires_completed_current_prefix_and_uses_its_absolute_median(band):
    ip = np.r_[-np.full(100, 349999.), np.full(30, 900000.)]
    grid = np.arange(0, len(ip), 5)
    assert band.route_current(ip[:99], grid[:20]) == (None, 20)
    assert band.route_current(ip, grid) == (349.999, 20)
    ip[:100] = 350000.
    assert band.route_current(ip, grid) == (350., 20)
    ip[:100] = np.nan
    assert band.route_current(ip, grid) == (None, 20)


def test_shot_relative_windows_equal_the_prefix_and_require_a_full_past_window(band):
    rng = np.random.default_rng(4)
    raw = rng.normal(size=(850, 3))
    raw[210, 1] = np.nan
    grid = np.arange(100, len(raw), 5)
    full = band.shot_changes(raw, grid)
    for n in (101, 129, 161, 212, 640, 807):
        np.testing.assert_array_equal(band.shot_changes(raw[:n], grid[grid < n]), full[grid < n])
    assert np.isnan(full[0, -3:]).all()
    np.testing.assert_array_equal(np.isfinite(full[-1, -3:]), [True, False, True])
    with pytest.raises(ValueError):
        band.shot_changes(raw, np.array([95]))


def test_hard_negative_and_actionable_training_stay_within_their_windows(band):
    t = np.arange(201) / 200.
    x = np.arange(len(t))[:, None]
    score = np.sin(np.arange(len(t)) / 9.)
    rows, y, w = band.actionable_examples(x, t, .9, 125., 30., "MISS", score, None)
    lead = np.round(1000 * (.9 - t[rows[:, 0]]), 6)
    assert np.all((lead[y == 1] > 30.) & (lead[y == 1] <= 125.))
    assert (lead[y == 0] > 125.).all()
    np.testing.assert_allclose([w[y == 0].sum(), w[y == 1].sum()], [1., 2.])
    rows, y, w = band.actionable_examples(x, t, None, 125., 30., "FP", score, t[13])
    assert {12, 13}.issubset(set(rows[:, 0])) and not y.any()
    np.testing.assert_allclose(w.sum(), 2.)


def test_mined_pairs_are_spaced_and_smoothed_corrections_are_causal(band):
    t = np.arange(160) * .005
    score = np.zeros(len(t))
    score[[10, 11, 60, 90, 130]] = [5., 4., 3., 2., 1.]
    rows = band.hard_negative_rows(t, score, np.ones(len(t), bool), pair_required=True)
    assert rows == {9, 10, 59, 60, 89, 90, 129, 130}
    x = np.column_stack([np.sin(t), np.cos(t)])
    smoothed = band.smooth_risk(x, t)
    np.testing.assert_allclose(smoothed[0], x[0])
    np.testing.assert_array_equal(smoothed[:81], band.smooth_risk(x[:81], t[:81]))
    w = np.array([.2, -.3])
    np.testing.assert_allclose(smoothed @ w, band.smooth_risk(x @ w, t), atol=1e-15)


def test_isolated_route_ignores_parent_scores_after_routing_and_keeps_issued_early_alarm(band, monkeypatch):
    rng = np.random.default_rng(9)
    raw = rng.normal(size=(820, 7))
    raw[:, 0] += 300000.
    grid, parts = band.windows(raw)
    times = np.arange(len(raw)) / 1000.
    t = times[grid]
    aux = rng.normal(size=(len(times), len(band.AUX_COLS)))
    monkeypatch.setattr(band, "read", lambda *args: (times, aux))
    coords = np.ones((3, 7))
    coords[0] = 0.
    global_x = band.features(parts, coords)

    class LastFeature:
        def decision_function(self, x):
            return np.nan_to_num(x[:, -1]).astype(float)

    bundle = {"tree": LastFeature(), "peaks": {"relative": [-1., 0., 1.]}, "background": 0., "coordinates": coords}
    model = band.LowCurrent(isolated=True)
    for state in model.states.values():
        state.history.tree = LastFeature()
        state.history.mix = .8
    inputs = (bundle, 1, grid, t, raw, parts, global_x)
    ref, _ = model.issue(*inputs, np.zeros(len(grid)), None)
    shifted, _ = model.issue(*inputs, np.full(len(grid), 100.), None)
    assert ref["arms"]["extra_15"]["score_sha256"] != shifted["arms"]["extra_15"]["score_sha256"]
    for name in ("solo_band", "solo_mined", "solo_context"):
        assert ref["arms"][name] == shifted["arms"][name]
    early, pending = model.issue(*inputs, np.zeros(len(grid)), float(t[1]))
    assert all(a["first"] == t[1] for a in early["arms"].values()) and model.low_count == 0
    outcomes = model.learn(pending, early, None, 1)
    assert all(a["kind"] == "FP" and a["update"]["direction"] == "before_gate" for a in outcomes.values())
    assert model.low_count == 1


def test_context_calibration_retains_total_normal_weight_and_handles_missing_fields(band):
    history = np.c_[np.arange(40.), np.full(40, np.nan)]
    w = band.context_weights(history, [39., np.nan])
    assert w.sum() == 40. and np.all(w[:8] == .5) and np.all(w[8:] > 1.)
    np.testing.assert_array_equal(band.context_weights(history, [np.nan, 8.]), np.ones(40))

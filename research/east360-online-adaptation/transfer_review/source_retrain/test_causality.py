"""Regression checks for start-up, statistical alignment and first-alarm timing."""
import numpy as np

from .model import (
    aligned_features,
    classify,
    coordinates,
    correct_after_shot,
    cutoff,
    examples,
    first_time,
    prefix,
    preserve_units,
    relative,
    sustained,
    unit_waveforms,
    windows,
)


def test_adding_future_samples_cannot_change_issued_scores():
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(257, 7))
    raw[112:119, 4] = np.nan
    raw[200:] *= 1e4
    source = coordinates([prefix(rng.normal(size=(60, 7))) for _ in range(9)])

    def output(x):
        grid, parts = windows(x)
        target = coordinates([prefix(x)], source)
        feat = aligned_features(grid, parts, source, target)
        z = np.nan_to_num(feat).sum(axis=1)
        return grid, feat, relative(z, grid / 999.7, 0.)

    grid, all_features, all_scores = output(raw)
    for count in (1, 7, 16, 31, 32, 33, 36, 63, 100, 127, 128, 129, 201):
        g, x, z = output(raw[:count])
        np.testing.assert_array_equal(g, grid[grid < count])
        np.testing.assert_allclose(x, all_features[:len(g)], rtol=0., atol=0., equal_nan=True)
        np.testing.assert_allclose(z, all_scores[:len(g)], rtol=0., atol=1e-12)


def test_error_labels_are_post_shot_and_exclude_post_disruption_samples():
    t = np.arange(60) / 200.
    x = np.arange(len(t))[:, None]
    rows, labels, weights = examples(x, t, .22, 125, 30, "MISS", np.arange(len(t)))
    lead = np.round(1000. * (.22 - t[rows[:, 0]]), 6)
    assert np.all(lead > 0) and np.all((lead <= 125) == (labels == 1))
    assert np.isclose(weights[labels == 1].sum(), 2.) and np.isclose(weights[labels == 0].sum(), 1.)
    assert np.isclose(weights[(labels == 1) & (lead > 30)].sum(), 1.5)
    line = cutoff([1.] * 80)
    assert first_time(t[:3], sustained([1., 1., 2.]), line) is None
    assert first_time(t[:3], sustained([1., 2., 2.]), line) == t[2]
    assert classify(.19, .22, 30.) == ("TARDY", 30.)
    assert classify(.185, .22, 30.) == ("TP_timely", 35.)
    assert classify(.225, .22, 30.) == ("MISS", None)


def test_selective_transform_retains_current_and_magnetic_zero():
    source = np.array([[10., 2., 3., 4., 8., 2., 4.], [4., 3., 5., 4., 1., 2., 3.],
                       [2., 1., 1., 2., 3., 2., 1.]])
    target = source * 10 + 4
    transformed = preserve_units(target, source)
    np.testing.assert_array_equal(transformed[:, 0], source[:, 0])
    np.testing.assert_array_equal(transformed[:, [1, 4, 5, 6]], target[:, [1, 4, 5, 6]])
    np.testing.assert_allclose(-transformed[0, 2:4] / transformed[1, 2:4], -source[0, 2:4] / source[1, 2:4])


def test_next_shot_correction_uses_issued_pairs_and_caps_later_effect():
    t = np.array([.020, .025, .030, .115, .120, .125])
    phi = unit_waveforms(np.array([[np.nan, 1.]] * len(t)))
    np.testing.assert_allclose(np.linalg.norm(phi, axis=1), 1.)
    assert not phi[:, 1].any()
    w = np.zeros(phi.shape[1])
    fp_scores = sustained(np.array([.3, .2, .1, .9, .8, .7]))
    lower, feedback = correct_after_shot(w, phi, t, fp_scores, .5, "FP", None)
    assert feedback["endpoint"] == 4 and feedback["direction"] == "lower"
    assert np.all(phi @ lower < 0.) and np.all(w == 0.)
    assert first_time(t, fp_scores, .5) == t[4]
    # At DownTime=.150, indices 1..3 are eligible, index 4 is exactly 30 ms early.
    issued = np.array([-1e4, 4., -.1, .4, 3., -1.])
    up, change = correct_after_shot(w, phi, t, issued, .5, "TARDY", .150)
    assert change["endpoint"] == 3 and np.isclose(change["step"], .2)
    assert np.all(phi @ up > 0.) and np.all(w == 0.)
    for outcome, down, direction in (("MISS", .035, "no_pair"), ("TN", None, "hold"), ("TP_timely", .150, "hold")):
        same, record = correct_after_shot(up, phi, t, issued, .5, outcome, down)
        assert record["direction"] == direction and record["delta_norm"] == 0.
        np.testing.assert_array_equal(same, up)
    for _ in range(20):
        up, record = correct_after_shot(up, phi, t, issued, 1., "MISS", .150)
    assert record["step"] == .25 and np.isclose(np.linalg.norm(up), 1.)
    assert np.max(np.abs(phi @ up)) <= 1. + 1e-12

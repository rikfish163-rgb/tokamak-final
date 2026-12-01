"""Behavioral invariants for Track 1, without any protected cohort access."""
import copy
import pickle

import numpy as np
import pytest

import features_align as f


@pytest.fixture(scope="module")
def signals():
    rng = np.random.default_rng(137)
    x = rng.normal(size=(720, 22))
    x[:, 0] += 200000
    x[110:117, 4] = np.nan
    x[90:130, 20] = np.nan
    t = 3. + np.arange(len(x)) * .001
    source = f.coordinates([f.prefix(x)])
    history = [f.prefix(x * (1 + .003 * i)) for i in range(128)]
    return t, x, source, history


OPTIONS = [
    {}, {"aligned": True}, {"aligned": True, "extra": True},
    {"aligned": True, "extra": True, "mask_only": True},
    {"aligned": True, "extra": True, "physical_evolution": True},
    {"extra": True}, {"physical_evolution": True},
]


@pytest.mark.parametrize("options", OPTIONS)
@pytest.mark.parametrize("endpoint", [0, 30, 35, 125, 515, 700])
@pytest.mark.parametrize("replacement", [np.nan, 1e12])
def test_future_suffix_and_prefix(signals, options, endpoint, replacement):
    t, x, source, history = signals
    grid, full = f.batch(t, x, source, history, **options)
    changed = x.copy()
    changed[endpoint + 1:] = replacement
    _, altered = f.batch(t, changed, source, history, **options)
    _, truncated = f.batch(t[:endpoint + 1], x[:endpoint + 1], source, history, **options)
    np.testing.assert_array_equal(full[grid <= endpoint], altered[grid <= endpoint])
    np.testing.assert_array_equal(full[grid <= endpoint], truncated)


@pytest.mark.parametrize("options", OPTIONS)
def test_stream_batch_reset_and_version_replay(signals, options):
    t, x, source, history = signals
    _, expected = f.batch(t, x, source, history, **options)
    engine = f.OnlineFeatures(source, history, **options)
    actual = []
    for i, (time, value) in enumerate(zip(t, x, strict=True)):
        row = engine.push(time, value)
        if row is not None:
            actual.append(row)
        if i == 300:
            replay = pickle.loads(pickle.dumps(engine))
        if i > 300:
            other = replay.push(time, value)
            if row is not None:
                np.testing.assert_array_equal(row, other)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6, equal_nan=True)
    reset = f.OnlineFeatures(source, history, **options)
    np.testing.assert_array_equal(reset.push(t[0], x[0]), expected[0])
    np.testing.assert_array_equal(source, signals[2])
    assert len(engine.times) <= 512


def test_exact_thirty_ms_boundary_and_empty_window():
    down = 1.
    boundary = down - .030
    t = np.array([np.nextafter(boundary, -np.inf), boundary,
                  np.nextafter(boundary, np.inf)])
    assert f.is_timely(t, down).tolist() == [True, False, False]
    for time in t:
        assert bool(f.is_timely(time, down)) == bool(f.is_timely([time], down)[0])
    assert not f.is_timely(np.array([boundary, 1.]), down).any()
    assert not f.is_timely(np.array([]), down).any()


def test_current_or_future_labels_cannot_enter_feature_interface(signals):
    t, x, source, history = signals
    before = copy.deepcopy(history)
    _, first = f.batch(t, x, source, history, aligned=True, extra=True)
    for labels in ([True, False], [False, True]):
        assert len(labels) == 2
        _, again = f.batch(t, x, source, history, aligned=True, extra=True)
        np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(history, before)


def test_signed_negative_density_and_mask_only(signals):
    t, x, source, history = signals
    altered = x.copy()
    altered[:, 2] = -np.abs(altered[:, 2])
    _, matrix = f.batch(t, altered, source, history, aligned=True, extra=True, mask_only=True)
    assert np.isnan(matrix[:, 250:265]).all()
    assert np.isfinite(matrix[:, :250]).any()
    assert np.all((matrix[:, 265:] >= 0) & (matrix[:, 265:] <= 1))


def test_source_baseline_matches_original_wp2(signals):
    t, x, source, _ = signals
    _, expected = f.wp2.batch(t, x[:, :17], source[:, :17], align=False)
    _, actual = f.batch(t, x, source, source_domain=True)
    np.testing.assert_array_equal(expected, actual)


def test_actual_issued_scores_labels_reset_and_versions(signals):
    from run_track1 import TargetHistory, issue, new_state, wp2_train

    t, x, source, history = signals
    options = {"aligned": True, "extra": True}
    _, matrix = f.batch(t, x, source, history, **options)
    labels = np.arange(len(matrix)) % 3 == 0
    examples = [(matrix, labels.astype(float), np.ones(len(labels)))]
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        early = wp2_train.fit_tree(examples, 137, True)
        bundle = {"coordinates": source, "options": options, "early": early, "late": early,
                  "normal_peaks": [0., 1.]}
        state = new_state()
        state["prefixes"].extend(history)
        original = issue(bundle, state, t, x)
        cloned = pickle.loads(pickle.dumps(state))
        repeat = issue(bundle, cloned, t, x)
        assert original[-1] == repeat[-1]
        for down in (None, t[-1]):
            future = copy.deepcopy(state)
            future["target"].reveal(original[2], t[original[0]], down, original[3]["B"], 1)
            # Current/future reveals affect only this separate next-shot state.
            assert issue(bundle, state, t, x)[-1] == original[-1]
        changed = x.copy()
        changed[126:] = np.nan
        altered = issue(bundle, state, t, changed)
        truncated = issue(bundle, state, t[:126], x[:126])
        for mode in ("A", "B"):
            np.testing.assert_array_equal(original[3][mode][original[0] <= 125],
                                          altered[3][mode][altered[0] <= 125])
            np.testing.assert_array_equal(original[3][mode][original[0] <= 125], truncated[3][mode])
        assert state["target"].version == 0
        assert isinstance(state["target"], TargetHistory)


def test_approved_data_guard():
    from run_track1 import ApprovedData

    data = ApprovedData()
    with pytest.raises(ValueError, match="unapproved"):
        data.check("EAST", data.dev[210])
    with pytest.raises(ValueError, match="unapproved"):
        data.check("J-TEXT", -1)


def test_saved_real_models_and_history_stream_scores(signals):
    from threadpoolctl import threadpool_limits

    from run_track1 import issue, load_checkpoint
    if not (f.ROOT / "final_model.joblib").exists():
        pytest.skip("experiment artifacts not produced yet")
    checkpoint = load_checkpoint(f.ROOT / "final_model.joblib")
    bundle, state = checkpoint["bundle"], checkpoint["state"]
    t, x, _, _ = signals
    with threadpool_limits(limits=1):
        original = issue(bundle, state, t, x)
        changed = x.copy()
        changed[126:] = 1e12
        altered = issue(bundle, state, t, changed)
        for mode in ("A", "B"):
            np.testing.assert_array_equal(original[3][mode][original[0] <= 125],
                                          altered[3][mode][altered[0] <= 125])
        engine = f.OnlineFeatures(bundle["coordinates"], state["prefixes"], **bundle["options"])
        streamed_a, streamed_b = [], []
        from run_track1 import reference, source_scores

        for time, value in zip(t, x, strict=True):
            row = engine.push(time, value)
            if row is not None:
                a, target_x = source_scores(bundle, row[None])
                streamed_a.append(a[0])
                streamed_b.append(state["target"].issue(target_x, a)[0])
        np.testing.assert_array_equal(reference.sustained(np.asarray(streamed_a)), original[3]["A"])
        np.testing.assert_array_equal(reference.sustained(np.asarray(streamed_b)), original[3]["B"])


def test_empty_scoring_floor_and_first_alarm_consistency():
    from metrics import classify, ranking

    boundary = 1. - .030
    assert classify(boundary, 1.) == "Late"
    assert classify(np.nextafter(boundary, -np.inf), 1.) == "Near"
    result = ranking([{"down": 1., "eligible": -1e4, "line": 0.},
                      {"down": None, "eligible": -2., "line": 0.}])
    assert result["timely_auroc"] == 0.

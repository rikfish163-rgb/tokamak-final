"""Preflight tests use synthetic data, J-TEXT validation and approved dev421 only."""
import copy
import json

import joblib
import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

import evaluate_wp3 as wp
from evaluate_wp3 import SENTINEL, mask
from summarize_wp3 import (
    block_counts,
    bootstrap_metrics,
    category,
    common_ip,
    group_mask,
    quartiles,
    stats,
)

Calibration = wp.established.Calibration


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="module")
def setup():
    return wp.source_setup()


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(137)
    t = 3 + np.arange(720) * .001
    x = rng.normal(size=(720, 22))
    x[:, 0] = 220000 + 2000 * x[:, 0]
    x[100:115, 4] = np.nan
    return t, x


def receipts(pending):
    return {k: v[0] for k, v in pending.items()}


def test_round2_b1_exact_all421(setup):
    """Fresh full closed loops, no dev state: thresholds/first/scores equal R2."""
    expected = json.loads((wp.R2 / "selected_scored.json").read_text())
    track = wp.established.TrackEngine(setup[0], setup[2], ["exp_decay"])
    olds = {f"old7/exp_decay/{alpha}": wp.established.OldEngine(
        setup[1], setup[3], "exp_decay", alpha) for alpha in (.08, .05)}
    for rank, sid in enumerate(wp.r2.ids(), 1):
        t, x = wp.established.f.read("EAST", sid)
        issued = wp.r2.run_shot(track, olds, t, x)
        for key, (record, times, scores, _) in issued.items():
            row = expected[key][rank - 1]
            assert row["shot"] == sid and row["rank"] == rank
            for field, value in wp.safe(record).items():
                assert value == row[field], (rank, key, field, value, row[field])
            assert float(scores[mask(times, row["down"])].max(initial=SENTINEL)) == row["eligible"]
        wp.r2.reveal(track, olds, issued, expected["track1/exp_decay/0.08"][rank - 1]["down"])
        if rank % 100 == 0:
            print(f"preflight Round2 bitwise {rank}/421", flush=True)
    assert track.rank == 421 and all(e.rank == 421 for e in olds.values())


def test_decimal_boundary_and_empty_window():
    row = {"first": .97, "down": 1.}
    assert category(row) == "Late"
    assert category({**row, "first": .969999}) == "Near"
    assert category({"first": 1., "down": 4.}) == "Near"
    assert category({"first": .999999, "down": 4.}) == "Early"
    assert category({"first": 1.000001, "down": 1.}) == "Miss"
    assert np.array([4., 7.])[mask([.97, .99], 1.)].max(initial=SENTINEL) == SENTINEL


@pytest.mark.parametrize("alpha", [.08, .05])
def test_normal19_to20_source_disappears(alpha):
    cal = Calibration("exp_decay", list(np.arange(100) + 1000))
    for rank in range(1, 20):
        cal.reveal(rank, rank / 10, None)
    before = cal.lock(20, alpha)
    assert before["cold_start"] and before["line"] > 1000
    cal.reveal(20, 2., None)
    after = cal.lock(21, alpha)
    assert not after["cold_start"] and after["line"] <= np.nextafter(2., np.inf)
    changed_source = copy.deepcopy(cal)
    changed_source.source = [-100000.] * 100
    assert after == changed_source.lock(21, alpha)
    # Shifting all ranks by48 halves every weight and preserves ESS/CDF/line.
    aged = cal.lock(69, alpha)
    assert aged == after


def test_stream_members_and_slices():
    streams = wp.memberships()
    assert len(streams["S1"]) == 2172
    assert set(streams["S1"]) <= set(streams["S2"])
    assert set(streams["S4"]) <= set(streams["S3"])
    assert quartiles(2593).tolist().count(1) == 649
    assert quartiles(2593).tolist().count(4) == 648
    assert quartiles(723).tolist().count(4) == 180


def test_full_state_restore_and_shared_candidate_update(setup, synthetic, tmp_path):
    engines = wp.new_engines(setup)
    independent = [wp.established.TrackEngine(setup[0], setup[2], ["exp_decay"])
                   for _ in (.08, .05)]
    t, x = synthetic
    for rank in range(1, 36):
        raw = x * (1 + rank / 100)
        issued = wp.issue(engines, t, raw)
        for engine, (suffix, alpha) in zip(independent, wp.ALPHAS.items(), strict=True):
            times, scores, payload = engine.issue(t, raw)
            expected = wp.established.receipt(
                times, scores, engine.cal["exp_decay"].lock(rank, alpha))
            actual = issued[f"cand17_exp_decay_{suffix}"]
            assert all(actual[0][k] == v for k, v in expected.items())
            np.testing.assert_array_equal(actual[1], times)
            np.testing.assert_array_equal(actual[2], scores)
            down = None if rank % 2 else t[-1]
            engine.reveal(times, scores, payload, down)
        down = None if rank % 2 else t[-1]
        wp.reveal(engines, issued, down)
        if rank == 32:
            path = tmp_path / "state.joblib"
            joblib.dump(engines, path)
            restored = joblib.load(path)
            assert engines["cand17"].target.version == 32
            assert engines["old7_exp_decay_a008"].history.version == 32
        elif rank > 32:
            again = wp.issue(restored, t, raw)
            assert receipts(again) == receipts(issued)
            for arm in wp.ARMS:
                np.testing.assert_array_equal(again[arm][2], issued[arm][2])
            wp.reveal(restored, again, down)
            assert wp.r2.checkpoint_signature(engines, {}) == wp.r2.checkpoint_signature(restored, {})
    assert engines["frozen17"].target.version == 0
    assert not engines["frozen17"].target.samples
    assert independent[0].target.version == independent[1].target.version == 32
    assert independent[0].cal is not independent[1].cal
    assert engines["old7_exp_decay_a008"].history is not engines["old7_exp_decay_a005"].history


def test_current_future_labels_and_signals_causal(setup, synthetic):
    engines = wp.new_engines(setup)
    t, x = synthetic
    issued = wp.issue(engines, t, x)
    sealed = wp.encoded(receipts(issued))
    for labels in ((None, None), (t[-1], t[-1] + 2)):
        changed = copy.deepcopy(engines)
        wp.reveal(changed, issued, labels[0])
        later = wp.issue(changed, t + 2, x)
        wp.reveal(changed, later, labels[1])
        assert wp.encoded(receipts(issued)) == sealed
        assert wp.encoded(receipts(wp.issue(engines, t, x))) == sealed
    for endpoint in (30, 35, 125, 515):
        altered = x.copy()
        altered[endpoint + 1:] = 1e12
        changed = wp.issue(engines, t, altered)
        for arm in wp.ARMS:
            keep = issued[arm][1] <= t[endpoint]
            np.testing.assert_array_equal(issued[arm][2][keep], changed[arm][2][keep])


def test_original_old_reuses_parent(setup, synthetic):
    old = wp.OriginalOld(setup[1], setup[3], "exp_decay", .15)
    t, x = synthetic
    times, scores, payload = old.issue(t, x)
    line = wp.established.reference.cutoff(setup[3], old.history.peaks)
    assert old.lock()["line"] == line
    first = wp.established.reference.first_time(times, scores, line)
    kind, _ = wp.established.reference.classify(first, None, 30.)
    weights, _ = wp.established.reference.correct_after_shot(
        old.weights, payload[1], times, scores, line, kind, None)
    history = copy.deepcopy(old.history)
    history.update(payload[0], times, None, kind, scores, first, 1)
    old.reveal(times, scores, payload, None, line, first)
    np.testing.assert_array_equal(old.weights, weights)
    for a, b in zip(old.history.samples[0], history.samples[0], strict=True):
        np.testing.assert_array_equal(a, b)
    assert list(old.history.peaks) == [float(scores.max())]


def test_bootstrap_exact_ties_and_common_ip():
    rows = [{"shot": i, "down": 1. if i % 2 else None,
             "first": .95 if i % 3 else None, "eligible": float(i // 2)}
            for i in range(8)]
    weights = np.array([[1] * 8, [0, 2, 3, 0, 1, 1, 1, 0]])
    result = bootstrap_metrics(rows, weights)
    for j, w in enumerate(weights):
        sample = [r for r, n in zip(rows, w, strict=True) for _ in range(n)]
        y = [r["down"] is not None for r in sample]
        scores = [r["eligible"] for r in sample]
        np.testing.assert_allclose(result[j], [
            stats(sample)["timely_tpr"], stats(sample)["fpr"], stats(sample)["timely_accuracy"],
            roc_auc_score(y, scores), average_precision_score(y, scores)], atol=1e-14)
    a, h1 = block_counts(100, repeats=20)
    b, h2 = block_counts(100, repeats=20)
    np.testing.assert_array_equal(a, b)
    assert np.all(a.sum(axis=1) == 100) and h1 == h2
    row = {"ip_window": {"time": [0., .01, .02], "abs_ip_ka": [400., 100., 100.]},
           "arms": {"a": {"first": .01, "ip_ka": 400.},
                    "b": {"first": .03, "ip_ka": 100.}}}
    assert common_ip(row, "a", "b") == 400.
    assert group_mask([row], [0], "Ip>=350kA", "a", "b").tolist() == [True]
    assert group_mask([row], [0], "Ip<350kA", "b").tolist() == [True]


def test_deterministic_gzip(tmp_path):
    paths = [tmp_path / "a.gz", tmp_path / "b.gz"]
    for path in paths:
        with wp.deterministic_gzip(path) as handle:
            handle.write(wp.encoded({"x": 1, "y": [2, 3]}))
    assert paths[0].read_bytes() == paths[1].read_bytes()

"""Real engine behavior under future mutations, labels, reset and restoration."""
import copy
import json
import pickle

import joblib
import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from engine import (
    BASE,
    ROOT,
    OldEngine,
    Stream,
    TrackEngine,
    exact_sample,
    old_sample,
    receipt,
)
from run_experiment import Gate, checkpoint_signature, reveal, run_shot
from threshold import ALPHAS, RULES, Calibration, conformal, mask, order_rank, timely


@pytest.fixture(scope="module")
def signals():
    rng = np.random.default_rng(137)
    t = 3. + np.arange(720) * .001
    x = rng.normal(size=(720, 22))
    x[:, 0] = 220000 + 2000 * x[:, 0]
    x[100:115, 4] = np.nan
    return t, x


@pytest.fixture(scope="module")
def engines():
    original = joblib.load(BASE / "jtext_dual.joblib")
    coords = np.column_stack([
        original["coordinates"], np.stack([np.zeros(5), np.ones(5), np.ones(5)])])
    bundle = {"coordinates": coords, "options": {},
              "early": original["trees"]["multi17", "early"],
              "late": original["trees"]["multi17", "late"]}
    old = joblib.load(BASE.parent / "source_retrain/jtext_histogram.joblib")
    track = TrackEngine(bundle, list(np.arange(100) / 10), RULES)
    old_engine = OldEngine(old, old["peaks"]["relative"], "win64", .08)
    return track, {"old7/win64/0.08": old_engine}


def test_exact_decimal_boundary():
    assert timely(.9699999999999999, 1.)
    assert not timely(.97, 1.)
    assert not timely(.9700000000000001, 1.)
    assert timely(3.37, 3.4000000000000004)
    assert not timely(None, 1.)
    assert mask([.969, .97, .971], 1.).tolist() == [True, False, False]
    assert order_rank(24, .08) == 23
    assert conformal([1.] * 10, .05) == float("inf")
    assert conformal(list(range(19)), .05) == np.nextafter(18., np.inf)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("alpha", ALPHAS)
def test_lock_before_reveal_and_current_future_labels(rule, alpha):
    cal = Calibration(rule, list(np.arange(100) / 10))
    for rank in range(1, 111):
        cal.reveal(rank, rank / 10, None if rank % 3 else 1.)
    before = cal.lock(111, alpha)
    for down in (None, 9.):
        changed = copy.deepcopy(cal)
        changed.reveal(111, 1e6, down)
        assert before == cal.lock(111, alpha)
        if down is None:
            with pytest.raises(ValueError, match="current/future"):
                changed.lock(111, alpha)
    if rule in ("win64", "win96"):
        assert before["n_normal"] == min(int(rule[3:]), len(cal.normals))
    assert before["n_effective"] <= before["n_normal"] + 1e-10


def test_one_normal_peak_per_shot_and_window_drift():
    cal = Calibration("win64", [1.] * 100)
    for rank in range(1, 129):
        cal.reveal(rank, 1. if rank <= 64 else 9., None)
    assert cal.lock(129, .08)["line"] == np.nextafter(9., np.inf)
    assert cal.lock(129, .08)["n_normal"] == 64
    with pytest.raises(ValueError):
        cal.reveal(128, 10., None)
    before = len(cal.normals)
    cal.reveal(129, 100., 1.)
    assert len(cal.normals) == before


@pytest.mark.parametrize("endpoint", [0, 30, 35, 125, 515])
@pytest.mark.parametrize("replacement", [np.nan, 1e12])
def test_real_engines_future_suffix_and_prefix(signals, engines, endpoint, replacement):
    t, x = signals
    track, olds = copy.deepcopy(engines)
    for engine in (track, *olds.values()):
        with threadpool_limits(limits=1):
            times, scores, _ = engine.issue(t, x)
            changed = x.copy()
            changed[endpoint + 1:] = replacement
            at, altered, _ = engine.issue(t, changed)
            pt, truncated, _ = engine.issue(t[:endpoint + 1], x[:endpoint + 1])
        keep = times <= t[endpoint]
        np.testing.assert_array_equal(times[keep], at[keep])
        np.testing.assert_array_equal(times[keep], pt)
        np.testing.assert_array_equal(scores[keep], altered[keep])
        np.testing.assert_array_equal(scores[keep], truncated)
        # Earlier first alarms cannot be revoked by a suffix mutation.
        cal = next(iter(engine.cal.values())) if isinstance(engine, TrackEngine) else engine.cal
        line = cal.lock(1, .08)
        assert receipt(times[keep], scores[keep], line)["first"] == receipt(
            pt, truncated, line)["first"]


def test_stream_batch_reset_and_in_shot_restore(signals, engines):
    t, x = signals
    track, olds = copy.deepcopy(engines)
    for engine in (track, *olds.values()):
        with threadpool_limits(limits=1):
            _, expected, _ = engine.issue(t, x)
            stream = Stream(engine)
            actual = []
            for index, (time, value) in enumerate(zip(t, x, strict=True)):
                score = stream.push(float(time), value)
                if score is not None:
                    actual.append(score)
                if index == 300:
                    restored = pickle.loads(pickle.dumps(stream))
                elif index > 300:
                    other = restored.push(float(time), value)
                    assert score == other
            reset = Stream(engine)
            again = [s for time, value in zip(t, x, strict=True)
                     if (s := reset.push(float(time), value)) is not None]
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
        np.testing.assert_array_equal(actual, again)
        assert engine.rank == 0


def test_changed_current_and_future_labels_leave_sealed_receipts(signals, engines):
    t, x = signals
    track, olds = copy.deepcopy(engines)
    with threadpool_limits(limits=1):
        issued = run_shot(track, olds, t, x)
        sealed = {key: copy.deepcopy(value[0]) for key, value in issued.items()}
        for labels in ((None, None), (t[-1], t[-1])):
            ct, co = copy.deepcopy((track, olds))
            reveal(ct, co, issued, labels[0])
            future = run_shot(ct, co, t + 2, x * 1.01)
            reveal(ct, co, future, None if labels[1] is None else labels[1] + 2)
            assert sealed == {key: value[0] for key, value in issued.items()}
            assert sealed == {key: value[0] for key, value in run_shot(
                track, olds, t, x).items()}


def test_exact_boundary_also_controls_supervision():
    t = np.array([.875, .9699999999999999, .97, .999, 1.])
    x = np.arange(10).reshape(5, 2)
    selected, labels, _ = exact_sample(x, t, 1.)
    assert labels.tolist() == [1., 1.]
    np.testing.assert_array_equal(selected, x[:2])
    selected, labels, _ = old_sample(x, t, 1., 125., 30.)
    assert labels.tolist() == [1., 1., 1., 1.]
    np.testing.assert_array_equal(selected, x[:4])


def test_gate_rejects_suffix_and_other_cohorts():
    gate = Gate()
    with pytest.raises(ValueError, match="outside approved"):
        gate.check(gate.members[210])
    with pytest.raises(ValueError, match="outside approved"):
        gate.check(-1)


def test_full_state_save_restore_across_shots(signals, engines, tmp_path):
    t, x = signals
    track, olds = copy.deepcopy(engines)
    with threadpool_limits(limits=1):
        for rank in range(1, 33):
            issued = run_shot(track, olds, t, x * (1 + .01 * rank))
            reveal(track, olds, issued, None if rank % 2 else t[-1])
        path = tmp_path / "state.joblib"
        joblib.dump({"track": track, "olds": olds}, path)
        saved = joblib.load(path)
        assert checkpoint_signature(track, olds) == checkpoint_signature(
            saved["track"], saved["olds"])
        assert track.target.version == 32
        assert next(iter(olds.values())).history.version == 32
        for rank in range(33, 36):
            a = run_shot(track, olds, t, x)
            b = run_shot(saved["track"], saved["olds"], t, x)
            assert {key: v[0] for key, v in a.items()} == {key: v[0] for key, v in b.items()}
            reveal(track, olds, a, None)
            reveal(saved["track"], saved["olds"], b, None)
            assert checkpoint_signature(track, olds) == checkpoint_signature(
                saved["track"], saved["olds"])
        for engine in (track, *olds.values()):
            _, expected, _ = engine.issue(t, x)
            stream = Stream(engine)
            actual = [s for time, value in zip(t, x, strict=True)
                      if (s := stream.push(float(time), value)) is not None]
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)


def test_real_rank210_restore_and_full_suffix_audit(signals):
    if not (ROOT / "rank210.joblib").exists():
        pytest.skip("pre-experiment synthetic check; real rank210 not yet produced")
    checkpoint = joblib.load(ROOT / "rank210.joblib")
    track, olds = checkpoint["track"], checkpoint["olds"]
    assert track.rank == 210 and len(track.prefixes) == 128
    assert len(track.target.samples) == 210
    for old in olds.values():
        assert old.rank == 210 and len(old.prefixes) == 128
        assert len(old.history.samples) == 210
    t, x = signals
    ct, co = copy.deepcopy((track, olds))
    with threadpool_limits(limits=1):
        a, b = run_shot(track, olds, t, x), run_shot(ct, co, t, x)
        assert {k: v[0] for k, v in a.items()} == {k: v[0] for k, v in b.items()}
        for engine in (track, *olds.values()):
            _, expected, _ = engine.issue(t, x)
            stream = Stream(engine)
            actual = [s for time, value in zip(t, x, strict=True)
                      if (s := stream.push(float(time), value)) is not None]
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    if (ROOT / "restore_audit.json").exists():
        audit = json.loads((ROOT / "restore_audit.json").read_text())
        assert [entry["rank"] for entry in audit] == list(range(211, 422))
        assert all(entry["issued_bitwise_equal"] and entry["complete_state_equal"]
                   for entry in audit)

"""Behavioral causal invariants, protocol boundaries and measured one-stream latency."""
import gzip
import json
from hashlib import sha256
from time import perf_counter_ns

import joblib
import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from . import features as f
from .protocol import cohorts, ranking, wilson
from .shared import ROOT
from .train import TargetHistory, sample, source_window_ms


@pytest.mark.parametrize(
    ("shot", "early", "late"),
    [(1, [], [5]), (2, [1, 2, 3], [4, 5]), (3, [], [5])],
)
def test_jtext_heads_respect_each_shots_positive_window(shot, early, late):
    times = np.array([3.50, 3.52, 3.54, 3.62, 3.63, 3.635, 3.66])
    points = np.arange(len(times))[:, None]
    horizon = source_window_ms({2: 140, 3: 20}, shot)
    for head, expected in (("early", early), ("late", late)):
        x, labels, _ = sample(points, times, 3.66, head, horizon_ms=horizon)
        assert x[labels == 1, 0].tolist() == expected
        background = [0] if shot == 2 else [0, 1, 2, 3, 4]
        assert x[labels == 0, 0].tolist() == background


@pytest.fixture(scope="module")
def fixture():
    rng = np.random.default_rng(137)
    x = rng.normal(size=(720, 17))
    x[:, 0] = 200000 + 5000 * x[:, 0]
    x[110:117, 4] = np.nan
    t = 3. + np.cumsum(rng.uniform(.0008, .0012, len(x)))
    source = f.coordinates([f.prefix(x)])
    history = [f.prefix(x * (1 + .003 * i)) for i in range(128)]
    _, matrix = f.batch(t, x, source, history)
    with threadpool_limits(limits=1):
        tree = HistGradientBoostingClassifier(max_iter=8, max_leaf_nodes=7,
                                             min_samples_leaf=5, early_stopping=False,
                                             random_state=137).fit(matrix, np.arange(len(matrix)) % 3 == 0)
    return t, x, source, history, tree


@pytest.mark.parametrize("endpoint", [0, 5, 20, 30, 35, 125, 255, 515, 700])
@pytest.mark.parametrize("replacement", [np.nan, 1e12])
def test_future_and_truncation_bitwise(fixture, endpoint, replacement):
    t, x, source, history, tree = fixture
    grid, full = f.batch(t, x, source, history)
    altered = x.copy()
    altered[endpoint + 1:] = replacement
    _, changed = f.batch(t, altered, source, history)
    _, truncated = f.batch(t[:endpoint + 1], x[:endpoint + 1], source, history)
    valid = grid <= endpoint
    np.testing.assert_array_equal(full[valid], changed[valid], strict=True)
    np.testing.assert_array_equal(full[valid], truncated, strict=True)
    with threadpool_limits(limits=1):
        np.testing.assert_array_equal(tree.decision_function(full[valid]),
                                      tree.decision_function(changed[valid]), strict=True)
        np.testing.assert_array_equal(tree.decision_function(full[valid]),
                                      tree.decision_function(truncated), strict=True)


@pytest.mark.parametrize("align", [False, True])
def test_online_matches_batch_and_every_prefix(fixture, align):
    t, x, source, history, tree = fixture
    _, expected = f.batch(t, x, source, history, align=align)
    online = f.OnlineFeatures(source, history, align=align)
    issued = []
    with threadpool_limits(limits=1):
        for i, (time, value) in enumerate(zip(t, x, strict=True)):
            row = online.push(time, value)
            if row is None:
                continue
            np.testing.assert_array_equal(row, expected[len(issued)], strict=True)
            if i in (0, 30, 35, 125, 515, 700):
                _, prefix = f.batch(t[:i + 1], x[:i + 1], source, history, align=align)
                np.testing.assert_array_equal(row, prefix[-1], strict=True)
            issued.append(row)
        np.testing.assert_array_equal(tree.decision_function(np.asarray(issued)),
                                      tree.decision_function(expected), strict=True)


def test_current_32_sample_reference_is_not_read_early(fixture):
    t, x, source, history, _ = fixture
    changed = x.copy()
    changed[31:] = -1e8
    grid, a = f.batch(t, x, source, history)
    _, b = f.batch(t, changed, source, history)
    np.testing.assert_array_equal(a[grid < 31], b[grid < 31], strict=True)


def test_timestamp_windows_and_no_absolute_time_feature(fixture):
    t, x, source, _, _ = fixture
    grid, a = f.batch(t, x, source, align=False)
    _, b = f.batch(t + 1000, x, source, align=False)
    np.testing.assert_array_equal(a, b, strict=True)
    _, stretched = f.batch(t * 2, x, source, align=False)
    assert not np.array_equal(a[:, 17:34], stretched[:, 17:34], equal_nan=True)
    assert len(f.FEATURE_NAMES) == a.shape[1] == 250
    assert np.array_equal(a[:, :17], ((x[grid] - source[0]) / source[1]).astype(np.float32),
                          equal_nan=True)


def test_online_rejects_misaligned_time(fixture):
    t, x, source, _, _ = fixture
    engine = f.OnlineFeatures(source)
    engine.push(t[0], x[0])
    with pytest.raises(ValueError, match="increase"):
        engine.push(t[0], x[1])


def test_locked_members_and_zero_test_overlap():
    groups, _ = cohorts()
    assert not groups["dev_only"]
    assert len(groups["dev_cohort"]) == 421
    assert not set(groups["dev_cohort"]) & set(groups["test723"])
    assert set(groups["dev_cohort"]) <= set(groups["extension2593"])
    assert len(groups["extension_remaining"]) == 2172


def test_exact_fpr_budget_and_indivisible_ties():
    result = ranking([True, True] + [False] * 20, [1.1, .9] + [1.] * 2 + [0.] * 18)
    assert result["upper_at_fpr"]["5"]["FP"] == 0
    assert result["upper_at_fpr"]["5"]["timely"] == 1
    assert result["upper_at_fpr"]["10"]["FP"] == 2
    assert result["upper_at_fpr"]["10"]["timely"] == 2
    assert ranking([], [])["timely_auroc"] is None
    lo, hi = wilson(0, 20)
    assert lo == pytest.approx(0., abs=1e-15)
    assert hi == pytest.approx(.161125158, abs=1e-8)


def measure_latency(t, x, source, history, scorer):
    samples = []
    engine = f.OnlineFeatures(source, history)
    with threadpool_limits(limits=1):
        for i, (time, value) in enumerate(zip(t, x, strict=True)):
            before = perf_counter_ns()
            row = engine.push(time, value)
            if row is not None:
                scorer(row[None])
            duration = (perf_counter_ns() - before) / 1e6
            if row is not None and i >= 35:
                samples.append(duration)
    return {"n_steps": len(samples), "p50_ms": float(np.quantile(samples, .5)),
                "p95_ms": float(np.quantile(samples, .95)), "max_ms": float(np.max(samples)),
                "thread_limit": 1, "includes": "ingest, timestamp features, model scoring",
                "cold_prefix_steps_reported_separately": True}


def test_single_stream_latency(fixture):
    t, x, source, history, tree = fixture
    measurement = measure_latency(t, x, source, history, tree.decision_function)
    (ROOT / "causality_latency.json").write_text(json.dumps(measurement, indent=2) + "\n")
    assert measurement["p95_ms"] <= 5., measurement


def test_real_dual_source_and_target_scores_are_bitwise_causal(fixture):
    t, x, _, history, _ = fixture
    bundle = joblib.load(ROOT / "jtext_dual.joblib")
    checkpoint = joblib.load(ROOT / "dev421_target.joblib")
    model = TargetHistory(checkpoint["seed"], fusion=True)
    for key, value in checkpoint.items():
        setattr(model, key, value)
    source = bundle["coordinates"]

    def scores(matrix):
        early = bundle["trees"]["multi17", "early"].decision_function(matrix)
        late = bundle["trees"]["multi17", "late"].decision_function(matrix)
        return model.issue(np.column_stack([matrix, early, late]), (early + late) / 2)

    with threadpool_limits(limits=1):
        grid, full = f.batch(t, x, source, history)
        issued = scores(full)
        for endpoint in (0, 30, 35, 125, 515, 700):
            changed = x.copy()
            changed[endpoint + 1:] = np.nan if endpoint % 2 else 1e12
            _, altered = f.batch(t, changed, source, history)
            _, prefix = f.batch(t[:endpoint + 1], x[:endpoint + 1], source, history)
            np.testing.assert_array_equal(issued[grid <= endpoint], scores(altered)[grid <= endpoint], strict=True)
            np.testing.assert_array_equal(issued[grid <= endpoint], scores(prefix), strict=True)
        engine = f.OnlineFeatures(source, history)
        stream = []
        for time, value in zip(t, x, strict=True):
            row = engine.push(time, value)
            if row is not None:
                stream.append(scores(row[None])[0])
        np.testing.assert_array_equal(issued, np.array(stream), strict=True)


def test_real_issued_ledger_and_model_versions():
    groups, _ = cohorts()
    seen = []
    with gzip.open(ROOT / "dev421_issued.jsonl.gz", "rt") as issued, gzip.open(
            ROOT / "dev421_scored.jsonl.gz", "rt") as graded:
        for receipt, record in zip(issued, graded, strict=True):
            a, b = json.loads(receipt), json.loads(record)
            assert a["shot"] == b["shot"] and a["rank"] == b["rank"]
            assert "down" not in a
            assert sha256(receipt.rstrip("\n").encode()).hexdigest() == b["pre_reveal_sha256"]
            assert all(arm["fit_to_rank"] < a["rank"] for mode in a["arms"].values()
                       for arm in mode.values())
            seen.append(a["shot"])
    assert seen == groups["dev_cohort"]
    assert not set(seen) & set(groups["test723"])


def test_real_fusion_single_stream_latency():
    result = json.loads((ROOT / "wp2_dev_results.json").read_text())
    assert result["latency"]["meets_5ms"]
    assert result["latency"]["thread_limit"] == 1

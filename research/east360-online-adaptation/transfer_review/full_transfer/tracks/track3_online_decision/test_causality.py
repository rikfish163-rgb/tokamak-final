"""Behavioral checks without opening any EAST outcome or signal."""
import copy
import inspect

import numpy as np
import pytest

from common import DataGate, f
from decision import (
    SENTINEL,
    Calibration,
    Evidence,
    EvidenceConfig,
    band,
    candidates,
    classify,
    decide,
    eligible_mask,
    is_timely,
)
from learning import LearningConfig, Model


@pytest.mark.parametrize("time,expected", [
    (0.969999999999, True), (0.97, False), (0.970000000001, False),
])
def test_decimal_boundary(time, expected):
    assert is_timely(time, 1.0) is expected
    assert eligible_mask([time], 1.0)[0] == expected
    assert (classify(time, 1.0)[0] in ("Near", "Early")) is expected


def test_empty_window_and_after_down():
    mask = eligible_mask([0.97, 0.98, 1.01], 1.0)
    assert not mask.any()
    assert np.array([2., 3., 4.])[mask].max(initial=SENTINEL) == SENTINEL
    assert classify(1.01, 1.) == ("Miss", None)


@pytest.mark.parametrize("config", candidates())
def test_evidence_suffix_truncation_stream_and_snapshot(config):
    t = np.arange(120) * .005
    z = np.sin(np.arange(120) / 3) + 2
    full = Evidence(config).batch(t, z)
    for end in (1, 4, 9, 40, 90):
        prefix = Evidence(config).batch(t[:end], z[:end])
        np.testing.assert_array_equal(prefix, full[:end])
        for replacement in (1e12, np.nan):
            changed = z.copy()
            changed[end:] = replacement
            stream = Evidence(config)
            issued = [stream.push(a, b) for a, b in zip(t[:end], changed[:end], strict=True)]
            np.testing.assert_array_equal(issued, full[:end])
            snapshot = copy.deepcopy(stream)
            np.testing.assert_array_equal(
                stream.batch(t[end:], z[end:]), snapshot.batch(t[end:], z[end:]),
            )
    stream = Evidence(config)
    np.testing.assert_array_equal([stream.push(a, b) for a, b in zip(t, z, strict=True)], full)
    np.testing.assert_array_equal(Evidence(config).batch(t, z), full)


@pytest.mark.parametrize("kind", ["ema", "cusum"])
def test_confirmation_is_actual_issue_time(kind):
    config = EvidenceConfig(kind=kind, confirm_ms=25)
    t = np.arange(20) * .005
    evidence = Evidence(config).batch(t, np.full(len(t), 8.))
    first, _ = decide(t, evidence, np.full(len(t), 200000.), dict.fromkeys(
        ("low", "high", "unknown"), .1,
    ))
    assert first is not None and first >= .025
    assert (evidence[t < .025] == SENTINEL).all()


@pytest.fixture
def waveform():
    rng = np.random.default_rng(137)
    x = rng.normal(size=(540, 17))
    x[:, 0] = 200000 + x[:, 0] * 1000
    x[110:116, 3] = np.nan
    t = np.arange(len(x)) * .001 + 2.
    source = f.coordinates([f.prefix(x)])
    history = [f.prefix(x * (1 + i * .001)) for i in range(128)]
    return t, x, source, history


def test_features_future_and_stream_reset(waveform):
    t, x, source, history = waveform
    grid, expected = f.batch(t, x, source, history)
    for end in (1, 31, 36, 131, 516):
        _, prefix = f.batch(t[:end], x[:end], source, history)
        np.testing.assert_array_equal(prefix, expected[grid < end])
        for value in (np.nan, 1e12):
            changed = x.copy()
            changed[end:] = value
            _, matrix = f.batch(t, changed, source, history)
            np.testing.assert_array_equal(matrix[grid < end], prefix)
    for _ in range(2):
        stream = f.OnlineFeatures(source, history)
        rows = [row for a, b in zip(t, x, strict=True) if (row := stream.push(a, b)) is not None]
        np.testing.assert_array_equal(rows, expected)


def test_label_reveal_cannot_change_issued_and_locked_lines():
    x = np.ones((12, 253))[:, :252]
    source = np.linspace(0, 3, len(x))
    model = Model(LearningConfig(correction=True))
    calibration = Calibration(np.linspace(0, 4, 80), "band")
    lines = calibration.lock()
    issued = model.issue(x, source).copy()
    t = np.arange(len(x)) * .005
    evidence = Evidence(EvidenceConfig()).batch(t, issued)
    first, thresholds = decide(t, evidence, np.full(len(t), 200000.), lines[.08])
    for outcome in (None, .06, 9.):
        changed = copy.deepcopy(model)
        changed.reveal(x, t, source, outcome, evidence, evidence, first, 1)
        cal = copy.deepcopy(calibration)
        cal.reveal(evidence.max(), outcome, band(200000.))
        np.testing.assert_array_equal(model.issue(x, source), issued)
        np.testing.assert_array_equal(
            decide(t, evidence, np.full(len(t), 200000.), lines[.08])[1], thresholds,
        )
    assert "down" not in inspect.signature(Model.issue).parameters
    assert "down" not in inspect.signature(Evidence.push).parameters


def test_version_snapshot_and_affine_replay():
    model = Model(LearningConfig(align=True))
    model.scale, model.shift, model.version = 1.7, -.3, 16
    x, source = np.zeros((8, 252)), np.arange(8, dtype=float)
    snapshot = copy.deepcopy(model)
    np.testing.assert_array_equal(model.issue(x, source), snapshot.issue(x, source))
    first = Evidence(EvidenceConfig()).batch(np.arange(8) * .005, model.issue(x, source))
    model.version, model.scale = 32, .7
    np.testing.assert_array_equal(
        first, Evidence(EvidenceConfig()).batch(np.arange(8) * .005, snapshot.issue(x, source)),
    )


def test_data_gate_rejects_suffix_and_unregistered_members():
    gate = DataGate()
    for sid in (gate.ids[210], -1):
        with pytest.raises(ValueError):
            gate.signals(sid)
        with pytest.raises(ValueError):
            gate.outcome(sid)


def test_calibration_small_sample_and_band_fallback():
    cal = Calibration(np.arange(80.), "band")
    locked = cal.lock()
    cal.reveal(10, None, "low")
    assert np.isinf(cal.lock()[.08]["low"])
    assert np.isfinite(locked[.08]["low"])
    for _ in range(40):
        cal.reveal(10, None, "low")
    assert cal.lock()[.08]["low"] >= cal.lock()[.08]["unknown"]

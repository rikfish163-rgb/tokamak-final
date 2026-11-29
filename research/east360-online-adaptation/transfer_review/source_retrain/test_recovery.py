"""Verify asynchronous confirmation, immutable receipts and own-error weight updates."""
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def recovery(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    return import_module("recover_low")


def test_second_expert_must_arrive_and_cannot_confirm_an_expired_crossing(recovery):
    t = .100 + np.arange(20) * .005
    margins = np.full((len(t), 3), -2.)
    margins[4, 0], margins[9, 1], margins[16, 2] = .2, .5, .3
    scores = recovery.confirmation_scores(t, margins)
    assert recovery.first_time(t, scores["async"], 0.) == t[9]
    assert np.flatnonzero(scores["async"] >= 0.).tolist() == [9]
    for end in range(2, len(t)):
        short = recovery.confirmation_scores(t[:end], margins[:end])
        for name, curve in scores.items():
            np.testing.assert_array_equal(short[name], curve[:end])
    t_slow = np.arange(len(t)) * .0050025
    assert recovery.first_time(t_slow, recovery.confirmation_scores(t_slow, margins)["async"], 0.) is None


def test_own_mistake_changes_next_decision_and_keeps_first_alarm_sealed(recovery):
    t = .1 + np.arange(16) * .005
    margins = np.zeros((len(t), 3))
    basis = recovery.unit_waveforms(np.ones((len(t), 2)))
    policy = recovery.CONFIRMATION["async_step"]
    state = recovery.BandMemory()
    base = np.full(len(t), -.03)
    rec, score = state.issue(policy, basis, t, margins, base, None)
    assert rec["first"] is None
    change = state.learn(policy, basis, t, score, rec, None, .22, False)
    assert change["kind"] == "MISS" and change["update"]["direction"] == "raise"
    assert rec["first"] is None
    next_rec, next_score = state.issue(policy, basis, t, margins, base, None)
    assert next_rec["w_in"] == change["update"]["w_out_sha256"] and next_rec["first"] == t[1]
    fp = state.learn(policy, basis, t, next_score, next_rec, None, None, False)
    assert fp["kind"] == "FP" and fp["update"]["direction"] == "lower"
    latest, _ = state.issue(policy, basis, t, margins, base, None)
    assert latest["first"] is None and latest["prior_fp"] == 1 and next_rec["first"] == t[1]


def test_protection_keeps_specialist_alarm_with_a_closed_parent_opportunity(recovery):
    t = np.arange(10) * .005 + .1
    margins = np.full((10, 3), -2.)
    margins[3, 1] = .01
    phi = recovery.unit_waveforms(np.zeros((10, 5)))
    state = recovery.BandMemory()
    base = np.full(10, 7.)
    policy = recovery.POLICIES["protect27"]
    before, _ = state.issue(policy, phi, t, margins, base, .055)
    after, _ = state.issue(policy, phi, t, margins, base, None)
    assert before["first"] == .055 and after["first"] == t[3]

"""Reissue the three original expert predictions and cache their causal inputs locally."""
import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from low_band import LowCurrent
from model import ROOT, sustained
from replay import run


class ExpertTraces:
    suffix = "recovery_experts"

    def __init__(self, directory):
        self.directory = directory
        self.solo = LowCurrent(isolated=True, only=["solo_mined"])
        self.mined = LowCurrent(hard_negatives=True, only=["mined_15"])
        self.states = {**self.solo.states, **self.mined.states}

    def issue(self, bundle, sid, grid, t, raw, parts, global_features, parent_margin, parent_first):
        args = (bundle, sid, grid, t, raw, parts, global_features, parent_margin, parent_first)
        solo, local = self.solo.issue(*args)
        mined, shared = self.mined.issue(*args)
        assert solo["low"] == mined["low"] and solo["before_gate_first"] == mined["before_gate_first"]
        solo["arms"].update(mined["arms"])
        if local is not None:
            times, inputs, _, scores = local[3:]
            start = len(t) - len(times)
            margins = np.column_stack((
                sustained(parent_margin)[start:],
                scores["solo_mined"] - solo["arms"]["solo_mined"]["line"],
                shared[-1]["mined_15"] - mined["arms"]["mined_15"]["line"],
            ))
            # Seven physical diagnostics and the low-band normalized changes and levels
            # of the auxiliary diagnostics. Do not cache any outcomes or future durations.
            wave = inputs["solo_levels"][:, :-2]
            with (self.directory / f"{sid}.npz").open("xb") as f:
                np.savez(f, t=times, margins=margins, wave=wave, start=t[0])
        return solo, (local, shared)

    def learn(self, pending, receipt, down, rank):
        return {**self.solo.learn(pending[0], receipt, down, rank),
                **self.mined.learn(pending[1], receipt, down, rank)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("dev360", "extension2593", "all2953"))
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    directory = args.cache / args.cohort
    directory.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        run(ROOT / "jtext_histogram.joblib", args.cohort, directory, each_shot=True,
            low_study=ExpertTraces(directory))

"""Chronological low-current arbitration with next-shot updates from each policy's own alarms."""
import argparse
import gzip
import json
from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

from low_band import hard_negative_rows
from model import (
    ROOT,
    classify,
    correct_after_shot,
    cutoff,
    data,
    first_time,
    fit,
    sample_indices,
    unit_waveforms,
)
from replay import ids_for, write_record

CONTROLS = ("union", "confirm25", "majority", "majority_or_long")
EXPERTS = ("per_shot", "solo_mined", "mined_15")
OUTPUT = ROOT / "low_current/recovery"


@dataclass(frozen=True)
class Policy:
    score: str
    alpha: float
    correct: bool = True
    calibration: str = "normal"
    radius: float = 1.


POLICIES = {f"{family}{pct}": Policy(family, pct / 100.)
            for family in ("vote", "tree") for pct in (12, 15, 25)}
POLICIES.update({f"{family}{pct}_hold": Policy(family, pct / 100., False)
                 for family in ("vote", "tree") for pct in (15, 25)})
POLICIES.update({f"protect{pct}": Policy("protect", pct / 100.) for pct in (15, 27)})

CONFIRMATION = {
    f"{family}_{mode}": Policy(family, .14, mode != "hold", "bounded" if mode == "budget" else "fixed", .25)
    for family in ("sync", "async", "solo3", "mined3", "either3", "support", "soft_pair")
    for mode in ("hold", "step", "budget")
}
PROTECTION = {f"protect{pct}_hold": Policy("protect", pct / 100., False) for pct in (15, 27)}
RUNS = {"main": ("", POLICIES), "confirmation": ("_confirmation", CONFIRMATION),
        "protection": ("_protection", PROTECTION)}


def trailing_min(z, length):
    return minimum_filter1d(z, size=length, origin=(length - 1) // 2, mode="constant", cval=-1e4)


def confirmation_scores(t, margins):
    p, s, m = margins.T
    vote = np.median(margins, axis=1)
    span = 1 + int(np.floor(.025 / (t[1] - t[0]) + 1e-8)) if len(t) > 1 else 1
    recent = maximum_filter1d(margins, size=span, axis=0, origin=(span - 1) // 2, mode="constant", cval=-1e4)
    solo, mined = trailing_min(s, 3), trailing_min(m, 3)
    return {"sync": vote, "async": np.median(recent, axis=1),
            "solo3": np.maximum(vote, solo), "mined3": np.maximum(vote, mined),
            "either3": np.maximum(vote, np.minimum(p + 1., np.maximum(solo, mined))),
            "support": m + .5 * np.tanh(p) + .25 * np.tanh(s),
            "soft_pair": np.minimum(np.maximum(s, m), .5 + np.maximum(p, np.minimum(s, m)))}


def input_matrix(t, start, current, margins, wave):
    clipped = np.clip(margins, -6., 6.)
    history = [clipped]
    for tau in (.025, .100, .300):
        decay = np.exp(-(t[1] - t[0]) / tau) if len(t) > 1 else 0.
        smoothed, _ = lfilter([1. - decay], [1., -decay], clipped, axis=0, zi=decay * clipped[:1])
        history.append(smoothed)
    return np.column_stack([*history, np.log1p(t - start), np.full(len(t), current / 350.), wave]).astype(np.float32)


class OpportunityModel:
    def __init__(self):
        self.samples = []
        self.d = self.n = self.version = 0
        self.mix = 0.
        self.tree = None

    def predict(self, x, median):
        if self.tree is None:
            return median.copy()
        return (1. - self.mix) * median + self.mix * self.tree.decision_function(x)

    def learn(self, x, t, margins, down, rank):
        opportunity = np.max(margins, axis=1)
        if down is None:
            valid = np.ones(len(t), dtype=bool)
            # Include hard normal events as well as uniformly spaced quiet endpoints.
            rows = np.array(sorted(set(sample_indices(valid)) | hard_negative_rows(t, opportunity, valid)))
            batch = x[rows], np.zeros(len(rows)), np.full(len(rows), 1. / len(rows))
            self.n += 1
        else:
            lead = np.round((down - t) * 1000., 6)
            close = (lead > 30.) & (lead <= 125.)
            near = (lead > 125.) & (lead <= 3000.)
            short = sorted(set(sample_indices(close)) | hard_negative_rows(t, opportunity, close))
            broad = sorted(hard_negative_rows(t, opportunity, near))
            w = np.r_[np.full(len(short), 1. / max(1, len(short))), np.full(len(broad), 1. / max(1, len(broad)))]
            rows = np.array(short + broad, dtype=int)
            batch = x[rows], np.ones(len(rows)), w / w.sum() if len(w) else w
            self.d += int(len(rows) > 0)
        self.samples.append(batch)
        support = min(self.d, self.n)
        if len(self.samples) % 16 == 0 and support >= 8:
            self.tree = fit(self.samples, source=True)
            self.mix = min(.85, support / (support + 16.))
            self.version = rank


def fingerprint(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@dataclass
class BandMemory:
    # Each closed normal contributes (issued peak, actual FP, specialist FP).
    normal: deque = field(default_factory=lambda: deque(maxlen=128))
    weights: np.ndarray | None = None

    def threshold(self, policy):
        n = len(self.normal)
        f = sum(fp for _, fp, _ in self.normal)
        if policy.calibration == "fixed":
            return 0., None, f
        target = policy.alpha
        peaks = [pk for pk, _, _ in self.normal]
        if policy.score == "protect":
            base_fp = sum(solo for _, _, solo in self.normal)
            peaks = [pk for pk, _, solo in self.normal if not solo]
            target = (policy.alpha * (n + 16.) - base_fp - .15 * 16.) / (len(peaks) + 16.)
        effective = float(np.clip(target + (policy.alpha * n - f) / 32., .02, .40))
        line = cutoff([0.], peaks, effective)
        if policy.calibration == "bounded":
            line = float(np.clip(line, 0., .25))
        return line, effective, f

    def issue(self, policy, phi, t, margins, base, locked):
        line, effective, past_fp = self.threshold(policy)
        if self.weights is None:
            self.weights = np.zeros(phi.shape[1])
        if policy.correct:
            correction = phi @ self.weights
            base = base + np.r_[0., np.minimum(correction[1:], correction[:-1])]
        if policy.score == "protect":
            base = np.where(margins[:, 0] >= 0., base, -1e4)
        base = base.copy()
        base[0] = -1e4  # Require two low-routed endpoints for a new decision.
        score = base - line
        if policy.score == "protect":
            score = np.maximum(margins[:, 1], score)
        first = locked if locked is not None else first_time(t, score, 0.)
        rec = {"first": first, "line": line, "alpha": effective, "prior_normals": len(self.normal),
               "prior_fp": past_fp, "peak": float(base.max()), "w_in": fingerprint(self.weights),
               "score_sha256": fingerprint(score)}
        return rec, score

    def learn(self, policy, phi, t, score, rec, locked, down, solo_fp):
        kind, lead = classify(rec["first"], down, 30.)
        if locked is None and policy.correct:
            self.weights, change = correct_after_shot(self.weights, phi, t, score, 0., kind, down, max_norm=policy.radius)
        else:
            change = {"direction": "before_gate" if locked is not None else "disabled",
                      "w_out_sha256": fingerprint(self.weights)}
        if down is None:
            self.normal.append((rec["peak"], int(kind == "FP"), int(solo_fp)))
        return {"kind": kind, "lead_ms": lead, "update": change}


def control_first(t, margins, locked):
    p, s, _ = margins.T
    median = np.median(margins, axis=1)
    scores = {"union": np.maximum(p, s), "confirm25": np.maximum(s, trailing_min(p, 5)),
              "majority": median, "majority_or_long": np.maximum(median, trailing_min(p, 8))}
    return {name: {"first": locked if locked is not None else first_time(t, score, 0.)} for name, score in scores.items()}


def run_recovery(cohort, cache, out, study="main"):
    directory = cache / cohort
    model = OpportunityModel()
    suffix, variants = RUNS[study]
    stem = cohort + suffix
    states = {name: BandMemory() for name in variants}
    n_low = 0
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(directory / f"{cohort}_recovery_experts_issued.jsonl.gz", "rt") as experts, \
         gzip.open(out / f"{stem}_issued.jsonl.gz", "xt") as receipts, \
         gzip.open(out / f"{stem}_scored.jsonl.gz", "xt") as ledger:
        for rank, (sid, raw) in enumerate(zip(ids_for(cohort), experts, strict=True), 1):
            expert = json.loads(raw)
            assert (sid, rank) == (expert["shot"], expert["rank"])
            local = expert["low_current"]
            parent = expert["arms"]["per_shot"]["first"]
            locked = local["before_gate_first"]
            arms = {"per_shot": {"first": parent}}
            for name in EXPERTS[1:]:
                arms[name] = {"first": local["arms"][name]["first"] if local["low"] else parent}
            scores = {}
            if local["low"]:
                with np.load(directory / f"{sid}.npz") as trace:
                    t, margins = trace["t"], trace["margins"]
                    x = input_matrix(t, trace["start"].item(), local["ip0_ka"], margins, trace["wave"])
                for j, name in enumerate(EXPERTS):
                    first = locked if locked is not None else first_time(t, margins[:, j], 0.)
                    assert first == arms[name]["first"], (sid, name)
                if study == "confirmation":
                    bases = confirmation_scores(t, margins)
                else:
                    vote = np.median(margins, axis=1)
                    tree = model.predict(x, vote)
                    bases = {"vote": vote, "tree": tree, "protect": np.minimum(margins[:, 0], tree)}
                phi = unit_waveforms(x)
                arms.update(control_first(t, margins, locked))
                for name, policy in variants.items():
                    arms[name], scores[name] = states[name].issue(policy, phi, t, margins, bases[policy.score], locked)
            else:
                arms.update({name: {"first": parent} for name in (*CONTROLS, *variants)})
            record = {"rank": rank, "shot": sid, "low": local["low"], "before_gate_first": locked,
                      "fit_to_rank": model.version, "previous_low": n_low, "arms": arms}
            assert model.version < rank
            sealed = write_record(receipts, record)
            receipts.flush()
            _, down = data.read_outcome("EAST", sid)
            outcomes = {}
            if local["low"]:
                solo_fp = down is None and arms["solo_mined"]["first"] is not None
                for name, policy in variants.items():
                    outcomes[name] = states[name].learn(policy, phi, t, scores[name], arms[name], locked, down, solo_fp)
                if study != "confirmation":
                    model.learn(x, t, margins, down, rank)
                n_low += 1
            write_record(ledger, {"rank": rank, "shot": sid, "down": down, "pre_reveal_sha256": sha256(sealed.encode()).hexdigest(),
                                  "outcomes": outcomes})
    print(f"{stem} finished, {n_low} low-current shots", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", choices=("dev360", "extension2593", "all2953"))
    p.add_argument("cache", type=Path)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--study", choices=RUNS, default="main")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run_recovery(args.cohort, args.cache, args.output, args.study)

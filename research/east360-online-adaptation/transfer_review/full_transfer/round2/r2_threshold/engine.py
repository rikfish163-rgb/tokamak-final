"""Read-only established models, with exact boundary and complete closed-loop state."""
import sys
from collections import deque
from decimal import Decimal
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from threshold import Calibration, first_time, mask, timely

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]
TRACK1 = BASE / "tracks/track1_alignment"
sys.dont_write_bytecode = True
sys.path.insert(0, str(TRACK1))
import run_track1 as track1

f, reference, data = track1.f, track1.reference, track1.f.data
OLD_COLS = [f.CHANNELS.index(c) for c in reference.CHANNELS]
# The established loader binds its own model imports without touching shared files.
old_replay = track1.wp2_train.replay_reference()


def exact_sample(x, times, down, head="target", score=None):
    lead = (np.array([float((Decimal(str(down))
                            - Decimal(str(t))) * 1000) for t in times])
            if down is not None else np.full(len(times), np.inf))
    valid = mask(times, down) if down is not None else np.zeros(len(times), bool)
    horizon = 125. if head == "target" else 120.
    positive = ((lead > 0) & ~valid) if head == "late" else (valid & (lead <= horizon))
    background = lead > horizon
    neg = reference.sample_indices(background)
    if score is not None and len(neg):
        candidates = np.flatnonzero(background)
        hard = candidates[np.argsort(score[candidates], kind="stable")[-4:]]
        neg = np.unique(np.r_[neg, hard])
    pos = reference.sample_indices(positive)
    pick = np.r_[neg, pos]
    return (x[pick], np.r_[np.zeros(len(neg)), np.ones(len(pos))],
            np.r_[np.full(len(neg), 1 / max(1, len(neg))),
                  np.full(len(pos), 1 / max(1, len(pos)))])


class TargetHistory(track1.TargetHistory):
    def reveal(self, x, t, down, issued, rank):
        batch = exact_sample(x, t, down, score=issued)
        self.samples.append(batch)
        self.d += int(np.any(batch[1] == 1))
        self.n += int(down is None and len(batch[1]) > 0)
        support = min(self.d, self.n)
        if rank % 16 == 0 and support >= 8:
            self.tree = track1.wp2_train.fit_tree(self.samples, self.seed, False)
            train_x, y, w = track1.wp2_train.combine(self.samples)
            target_score = self.tree.decision_function(train_x)
            fusion_input = np.column_stack([train_x[:, -2:], target_score])
            self.logistic = LogisticRegression(C=1., max_iter=300, random_state=self.seed)
            self.logistic.fit(np.tanh(fusion_input / 3.), y, sample_weight=w)
            self.version = rank
            self.mix = min(.85, support / (support + 16.))


def old_sample(x, t, down, horizon, deadline, kind=None, score=None, first=None):
    valid = mask(t, down) if down is not None else np.zeros(len(t), bool)
    lead = (np.array([float((Decimal(str(down))
                            - Decimal(str(time))) * 1000) for time in t])
            if down is not None else np.full(len(t), np.inf))
    neg = reference.sample_indices(lead > horizon)
    if len(neg) and score is not None:
        hardest = int(np.argmax(np.where(lead > horizon, score, -np.inf)))
        extra = [hardest]
        if kind == "FP":
            crossing = int(np.searchsorted(t, first))
            extra.extend([max(0, crossing - 1), crossing])
        neg = np.unique(np.r_[neg, extra])
    early = reference.sample_indices(valid & (lead <= horizon))
    late = reference.sample_indices((lead > 0) & ~valid)
    weight_early = .75 if len(late) else 1.
    weight_late = .25 if len(early) else 1.
    positive_weight = 2. if kind in ("MISS", "TARDY") else 1.
    pick = np.r_[neg, early, late]
    return (x[pick], np.r_[np.zeros(len(neg)), np.ones(len(early) + len(late))],
            np.r_[np.full(len(neg), (2. if kind == "FP" else 1.) / max(1, len(neg))),
                  np.full(len(early), positive_weight * weight_early / max(1, len(early))),
                  np.full(len(late), positive_weight * weight_late / max(1, len(late)))])


def old_kind(first, down):
    if down is None:
        return "FP" if first is not None else "TN"
    if first is None or first > down:
        return "MISS"
    return "TP_timely" if timely(first, down) else "TARDY"


def correction(weights, phi, times, score, line, first, down):
    kind = old_kind(first, down)
    row = None
    if kind == "FP":
        row = int(np.flatnonzero(score >= line)[0])
        step = min(.25, max(0., score[row] - line + .1))
    elif kind in ("MISS", "TARDY"):
        valid = mask(times, down) & np.array([
            Decimal(str(down)) - Decimal(str(t)) <= Decimal(".125") for t in times])
        pairs = np.flatnonzero(valid[:-1] & valid[1:]) + 1
        if len(pairs):
            row = int(pairs[np.argmax(score[pairs])])
            step = min(.25, max(0., line - score[row] + .1))
    if row is None:
        return weights.copy()
    delta = step * (phi[row - 1] + phi[row]) / 2.
    updated = weights - delta if kind == "FP" else weights + delta
    return updated / max(1., np.linalg.norm(updated))


class TrackEngine:
    def __init__(self, bundle, sources, rules):
        self.bundle = bundle
        self.prefixes = deque(maxlen=128)
        self.target = TargetHistory()
        self.cal = {rule: Calibration(rule, sources) for rule in rules}
        self.rank = 0

    def issue(self, t, x):
        grid, matrix = f.batch(t, x, self.bundle["coordinates"], self.prefixes)
        raw, inputs = track1.source_scores(self.bundle, matrix)
        z = self.target.issue(inputs, raw)
        scores = reference.sustained(z)
        return t[grid], scores, (inputs, f.prefix(x))

    def reveal(self, times, scores, payload, down):
        rank = self.rank + 1
        inputs, prefix = payload
        self.target.reveal(inputs, times, down, scores, rank)
        for cal in self.cal.values():
            cal.reveal(rank, float(scores.max()), down)
        self.prefixes.append(prefix)
        self.rank = rank


class OldEngine:
    def __init__(self, bundle, sources, rule, alpha):
        self.bundle, self.alpha = bundle, alpha
        self.cal = Calibration(rule, sources)
        self.prefixes = deque(maxlen=128)
        self.before = bundle["coordinates"].copy()
        self.history = old_replay.History()
        self.weights = np.zeros(30)
        self.rank = 0

    def issue(self, t, x):
        raw = x[:, OLD_COLS]
        grid, parts = reference.windows(raw)
        present = reference.prefix(raw)
        after = reference.coordinates([*list(self.prefixes)[-127:], present],
                                      self.bundle["coordinates"])
        matrix = reference.aligned_features(grid, parts, self.before, after)
        z = self.bundle["tree"].decision_function(matrix)
        inputs = np.column_stack([matrix, z]).astype(np.float32)
        phi = reference.unit_waveforms(matrix)
        if self.history.tree is not None:
            z = ((1 - self.history.mix) * z
                 + self.history.mix * self.history.tree.decision_function(inputs))
        z = reference.relative(z, t[grid], self.bundle["background"]) + phi @ self.weights
        return t[grid], reference.sustained(z), (inputs, phi, present, after)

    def reveal(self, times, scores, payload, down, line, first):
        rank = self.rank + 1
        inputs, phi, present, after = payload
        self.weights = correction(self.weights, phi, times, scores, line, first, down)
        self.history.update(inputs, times, down, old_kind(first, down), scores, first,
                            rank, sampler=old_sample)
        self.cal.reveal(rank, float(scores.max()), down)
        self.prefixes.append(present)
        self.before = after
        self.rank = rank


def receipt(times, scores, locked):
    from hashlib import sha256
    return {**locked, "first": first_time(times, scores, locked["line"]),
            "peak": float(scores.max()), "score_sha256": sha256(scores.tobytes()).hexdigest()}


class Stream:
    """Bounded ingestion for latency and independent stream/batch verification."""
    def __init__(self, engine):
        self.engine = engine
        self.index = 0
        self.previous = -10000.
        if isinstance(engine, TrackEngine):
            self.features = f.OnlineFeatures(engine.bundle["coordinates"], engine.prefixes)
        else:
            self.raw = deque(maxlen=128)
            self.initial = []
            self.initial_devs = []
            self.start = self.previous_time = self.track = None
            self.after = None
            self.decay = None

    def push(self, time, value):
        engine = self.engine
        if isinstance(engine, TrackEngine):
            row = self.features.push(time, value)
            if row is None:
                return None
            source, inputs = track1.source_scores(engine.bundle, row[None])
            z = float(engine.target.issue(inputs, source)[0])
        else:
            raw = value[OLD_COLS]
            self.raw.append(raw.copy())
            if len(self.initial) < 32:
                self.initial.append(raw.copy())
            index = self.index
            self.index += 1
            if index % 5:
                return None
            arr = np.asarray(self.raw)
            grid, parts = reference.windows(arr)
            # A trailing local grid can differ from the global stride.
            if grid[-1] != len(arr) - 1:
                # Windows operate on endpoint index, with no future values.
                offset = (len(arr) - 1) % 5
                padded = np.vstack([np.full((5 - offset, 7), np.nan), arr])
                _, parts = reference.windows(padded)
            parts = [p[-1:] for p in parts]
            if index < 31:
                coords = engine.before
            else:
                if self.after is None:
                    present = reference.prefix(np.asarray(self.initial))
                    self.after = reference.coordinates(
                        [*list(engine.prefixes)[-127:], present], engine.bundle["coordinates"])
                coords = self.after
            matrix = reference.features(parts, coords)
            source = engine.bundle["tree"].decision_function(matrix)
            inputs = np.column_stack([matrix, source]).astype(np.float32)
            phi = reference.unit_waveforms(matrix)
            z = float(source[0])
            if engine.history.tree is not None:
                z = ((1 - engine.history.mix) * z
                     + engine.history.mix * float(engine.history.tree.decision_function(inputs)[0]))
            dev = float(np.clip(z - engine.bundle["background"], -2., 2.))
            if self.start is None:
                self.start = time
            if time - self.start < .032:
                self.initial_devs.append(dev)
            else:
                if self.track is None:
                    self.track = float(np.median(self.initial_devs))
                else:
                    if self.decay is None:
                        self.decay = float(np.exp(-(time - self.previous_time) / .2))
                    self.track = self.decay * self.track + (1 - self.decay) * self.previous_dev
                z -= .5 * self.track
            self.previous_time, self.previous_dev = time, dev
            z += float((phi @ engine.weights)[0])
        score = min(self.previous, z)
        self.previous = z
        return score

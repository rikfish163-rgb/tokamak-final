"""WP2 scorer skeleton with registered shot-end learning changes."""
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from common import train
from decision import classify, eligible_mask


@dataclass(frozen=True)
class LearningConfig:
    every: int = 16
    support: int = 8
    separated: bool = False
    correction: bool = False
    align: bool = False

    def serialize(self):
        return asdict(self)


def hard_indices(times, scores, mask, separated):
    candidates = np.flatnonzero(mask)
    order = candidates[np.argsort(scores[candidates], kind="stable")[::-1]]
    picked = []
    for idx in order:
        if not separated or all(abs(times[idx] - times[j]) >= 0.05 - 1e-12 for j in picked):
            picked.append(int(idx))
        if len(picked) == 4:
            break
    return np.array(picked, dtype=int)


def sample(x, times, down, score, separated):
    if not separated:
        return train.sample(x, times, down, "target", score=score)
    lead = np.full(len(times), np.inf) if down is None else (down - times) * 1000
    positive = eligible_mask(times, down) & (lead <= 125) if down is not None else np.zeros(len(times), bool)
    background = lead > 125
    neg = np.unique(
        np.r_[train.indices(background), hard_indices(times, score, background, True)]
    )
    pos = train.indices(positive)
    pick = np.r_[neg, pos]
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    weights = np.r_[
        np.full(len(neg), 1 / max(1, len(neg))),
        np.full(len(pos), 1 / max(1, len(pos))),
    ]
    return x[pick], y, weights


def phi(x):
    bounded = np.where(np.isfinite(x), np.tanh(x), 0.0)
    matrix = np.column_stack([np.ones(len(x)), bounded])
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


class Model:
    def __init__(self, config, seed=137):
        self.config, self.seed = config, seed
        self.samples = []
        self.tree = self.logistic = None
        self.d = self.n = self.version = self.correction_version = 0
        self.mix = 0.0
        self.weights = np.zeros(253)
        self.scale, self.shift = 1.0, 0.0
        self.references = deque(maxlen=128)
        self.transitions = []

    def raw(self, x, source):
        if self.tree is None:
            z = source.copy()
        else:
            target = self.tree.decision_function(x)
            fusion = np.column_stack([x[:, -2:], target])
            target = self.logistic.decision_function(np.tanh(fusion / 3))
            z = (1 - self.mix) * source + self.mix * target
        return z + phi(x) @ self.weights if self.config.correction else z

    def issue(self, x, source):
        return self.raw(x, source) * self.scale + self.shift

    def reference_peaks(self, aligned=True):
        return np.array([
            (self.issue(x, source) if aligned else self.raw(x, source)).max()
            for x, source in self.references
        ])

    def reveal(self, x, times, source, down, issued_raw, evidence, first, rank):
        batch = sample(x, times, down, issued_raw, self.config.separated)
        self.samples.append(batch)
        self.d += int(np.any(batch[1] == 1))
        self.n += int(down is None and len(batch[1]))
        if down is None:
            pick = np.linspace(0, len(x) - 1, min(64, len(x)), dtype=int)
            self.references.append((x[pick].copy(), source[pick].copy()))
        support = min(self.d, self.n)
        refit = rank % self.config.every == 0 and support >= self.config.support
        old = self.reference_peaks() if refit and len(self.references) >= 8 else None
        if self.config.correction:
            kind, _ = classify(first, down)
            idx, direction = None, 0
            if kind == "FP":
                idx = int(np.flatnonzero(times == first)[0])
                direction = -1
            elif kind in ("Late", "Miss"):
                lead = (down - times) * 1000
                eligible = np.flatnonzero(eligible_mask(times, down) & (lead <= 125))
                if len(eligible):
                    idx = int(eligible[np.argmax(evidence[eligible])])
                    direction = 1
            if idx is not None:
                self.weights += direction * 0.1 * phi(x[idx:idx + 1])[0]
                norm = np.linalg.norm(self.weights)
                if norm > 0.5:
                    self.weights *= 0.5 / norm
                self.correction_version = rank
        if refit:
            self.tree = train.fit_tree(self.samples, self.seed, False)
            train_x, y, weights = train.combine(self.samples)
            target = self.tree.decision_function(train_x)
            fusion = np.column_stack([train_x[:, -2:], target])
            self.logistic = LogisticRegression(C=1, max_iter=300, random_state=self.seed)
            self.logistic.fit(np.tanh(fusion / 3), y, sample_weight=weights)
            self.version = rank
            self.mix = min(0.85, support / (support + 16))
            if old is not None:
                new = self.reference_peaks(aligned=False)
                old_q, new_q = np.quantile(old, [0.5, 0.9]), np.quantile(new, [0.5, 0.9])
                old_map = (self.scale, self.shift)
                if self.config.align:
                    if new_q[1] - new_q[0] > 1e-6 and old_q[1] - old_q[0] > 1e-6:
                        self.scale = float((old_q[1] - old_q[0]) / (new_q[1] - new_q[0]))
                    self.shift = float(old_q[0] - self.scale * new_q[0])
                aligned_q = np.quantile(self.reference_peaks(), [0.5, 0.9])
                self.transitions.append({
                    "after_rank": rank, "normal_reference_shots": len(old),
                    "old_q50_q90": old_q.tolist(), "new_raw_q50_q90": new_q.tolist(),
                    "new_aligned_q50_q90": aligned_q.tolist(),
                    "before_affine": list(old_map), "scale": self.scale, "shift": self.shift,
                })

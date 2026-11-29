"""Run the predeclared low-current specialists alongside the original causal parent."""
import argparse
from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

from model import (
    ROOT,
    classify,
    coordinates,
    correct_after_shot,
    cutoff,
    data,
    examples,
    features,
    first_time,
    fit,
    prefix,
    quantiles,
    read,
    relative,
    sample_indices,
    sustained,
    unit_waveforms,
    windows,
)
from replay import History, run


class Variant(NamedTuple):
    view: str
    correct: bool
    alpha: float = .12
    mine: bool = False
    smooth: bool = False
    isolated: bool = False
    contextual: bool = False

    @property
    def input_key(self):
        return "solo_" + self.view if self.isolated else self.view


VARIANTS = {
    "conditional_line": Variant("parent", False),
    "global_step": Variant("global", True),
    "band_no_step": Variant("band", False),
    "band_step": Variant("band", True),
    "shape_step": Variant("shape", True),
    "extra_step": Variant("extra", True),
    "extra_15": Variant("extra", True, .15),
}
FOLLOWUP = {
    "extra_15": VARIANTS["extra_15"],
    "all_levels": Variant("levels", True, .15),
    "mined_12": Variant("levels", True, .12, mine=True),
    "mined_15": Variant("levels", True, .15, mine=True),
    "mined_smooth": Variant("levels", True, .15, mine=True, smooth=True),
}
ISOLATED = {
    "extra_15": VARIANTS["extra_15"],
    "solo_band": Variant("band", True, .15, isolated=True),
    "solo_mined": Variant("levels", True, .15, mine=True, isolated=True),
    "solo_context": Variant("levels", True, .15, mine=True, isolated=True, contextual=True),
}
AUXILIARY = ("Bt", "Mir_VV", "Mir_avg_fre", "dx_a", "dy_a", "ne_nG", "CIII",
             "sxr_var", "sxr_kurt", "sxr_skew", "xuv_kurt", "xuv_skew")
AUX_COLS = [data.RAW23.index(c) for c in AUXILIARY]


def route_current(ip, grid):
    if len(ip) < 100:
        return None, len(grid)
    valid = ip[:100][np.isfinite(ip[:100])]
    current = float(np.median(np.abs(valid)) / 1000.) if len(valid) else None
    return current, int(np.searchsorted(grid, 99))


def shot_changes(raw, grid):
    """Only callable for endpoints at or after receipt of the entire 100-point reference."""
    if len(raw) < 100 or (len(grid) and grid[0] < 99):
        raise ValueError("the low-current opening reference has not arrived")
    lo, center, hi = quantiles(raw[:100], [.25, .5, .75])
    scale = np.maximum.reduce([hi - lo, .02 * np.abs(center), np.full_like(center, 1e-6)])
    ok = np.isfinite(raw)
    zeros = np.zeros(raw.shape[1])
    total = np.vstack([zeros, np.cumsum(np.where(ok, raw, 0.), axis=0)])
    count = np.vstack([zeros, np.cumsum(ok, axis=0)])

    def trailing(width, lag=0):
        stop = np.maximum(grid + 1 - lag, 0)
        start = np.maximum(stop - width, 0)
        return np.where(count[stop] - count[start] == width, (total[stop] - total[start]) / width, np.nan)

    fast, medium, slow = trailing(8), trailing(32), trailing(128)
    changes = (fast - center, fast - trailing(32, 8), medium - trailing(128, 32), slow - trailing(512, 128))
    return np.column_stack([np.arcsinh(c / scale) for c in changes]).astype(np.float32)


def hard_negative_rows(t, score, valid, *, pair_required=False):
    available = valid.copy()
    if pair_required:
        available[0] = False
        available[1:] &= valid[:-1]
    rows = set()
    for _ in range(4):
        if not available.any():
            break
        row = int(np.argmax(np.where(available, score, -np.inf)))
        rows.add(row)
        if row > 0 and valid[row - 1]:
            rows.add(row - 1)
        available &= np.abs(t - t[row]) >= .125
    return rows


def actionable_examples(x, t, down, horizon, deadline, kind, score, first):
    lead = np.round((down - t) * 1000, 6) if down is not None else np.full(len(t), np.inf)
    valid = lead > horizon
    negatives = set(sample_indices(valid).tolist()) | hard_negative_rows(t, score, valid)
    if kind == "FP":
        row = int(np.searchsorted(t, first))
        negatives.update((row - 1, row))
    positives = sample_indices((lead > deadline) & (lead <= horizon))
    neg = np.array(sorted(negatives), dtype=int)
    ix = np.r_[neg, positives]
    labels = np.r_[np.zeros(len(neg)), np.ones(len(positives))]
    weights = np.r_[np.full(len(neg), (2. if kind == "FP" else 1.) / max(1, len(neg))),
                    np.full(len(positives), (2. if kind in ("TARDY", "MISS") else 1.) / max(1, len(positives)))]
    return x[ix], labels, weights


def refit_with_whole_normals(hist, normals):
    samples = list(hist.samples)
    for ordinal, t, x in normals:
        if len(t) < 2:
            continue
        score = sustained(hist.tree.decision_function(x))
        indices = sorted(hard_negative_rows(t, score, np.ones(len(t), bool), pair_required=True))
        old_x, _, weight = samples[ordinal]
        augmented = np.vstack([old_x, x[indices]])
        samples[ordinal] = (augmented, np.zeros(len(augmented)), np.full(len(augmented), weight.sum() / len(augmented)))
    hist.tree = fit(samples, source=True)


def smooth_risk(x, t):
    if len(t) < 2:
        return x
    decay = np.exp(-(t[1] - t[0]) / .020)
    filtered, _ = lfilter([1. - decay], [1., -decay], x, axis=0, zi=decay * x[:1])
    return filtered


def context_weights(history, current):
    n = len(history)
    if n <= 32:
        return np.ones(n)
    past = np.asarray(history)
    lo, center, hi = quantiles(past, [.25, .5, .75])
    scale = np.maximum.reduce([hi - lo, .02 * np.abs(center), np.full_like(center, 1e-6)])
    differences = np.clip((past - current) / scale, -4., 4.)
    counts = np.isfinite(differences).sum(axis=1)
    distances = np.full(n, np.inf)
    np.divide(np.nansum(differences**2, axis=1), counts, where=counts > 0, out=distances)
    k = min(32, int((counts > 0).sum()))
    if k == 0:
        return np.ones(n)
    nearest = np.argsort(distances, kind="stable")[:k]
    weights = np.full(n, .5)
    weights[nearest] += .5 * n / k
    return weights


@dataclass
class State:
    history: History = field(default_factory=History)
    normal_errors: deque = field(default_factory=lambda: deque(maxlen=128))
    weights: np.ndarray | None = None


class LowCurrent:
    def __init__(self, hard_negatives=False, isolated=False, only=None):
        if hard_negatives and isolated:
            raise ValueError("choose one set of low-current variants")
        self.variants, self.suffix = VARIANTS, "low"
        if hard_negatives:
            self.variants, self.suffix = FOLLOWUP, "low_mined"
        if isolated:
            self.variants, self.suffix = ISOLATED, "low_solo"
        self.prefixes = deque(maxlen=128)
        self.aux_prefixes = deque(maxlen=128)
        self.normal_windows = deque(maxlen=128)
        self.normal_contexts = deque(maxlen=128)
        self.low_count = 0
        names = self.variants if only is None else only
        if not names or any(name not in self.variants for name in names):
            raise ValueError("unknown or empty low-current variant selection")
        self.states = {name: State() for name in names}

    def issue(self, bundle, sid, grid, t, raw, parts, global_features, parent_margin, parent_first):
        current, gate = route_current(raw[:, 0], grid)
        low = current is not None and current < 350.
        pending = None
        gate_time = float(t[gate]) if gate < len(t) else None
        locked = parent_first if gate_time is None or (parent_first is not None and parent_first < gate_time) else None
        receipt = {"low": low, "ip0_ka": current, "gate_time": gate_time, "before_gate_first": locked,
                   "previous_low": self.low_count, "arms": {}}
        if not low or gate == len(t):
            return receipt, pending

        present = prefix(raw)
        coords = coordinates([*list(self.prefixes)[-127:], present], bundle["coordinates"])
        receipt["coordinate_sha256"] = sha256(coords.tobytes()).hexdigest()
        local = features([p[gate:] for p in parts], coords)
        waves = {"global": global_features[gate:], "band": local}
        waves["shape"] = np.column_stack([local, shot_changes(raw, grid[gate:])])
        aux_times, aux = read("EAST", sid, AUX_COLS)
        if not np.array_equal(aux_times[grid], t):
            raise ValueError("low-current auxiliary clock differs")
        waves["extra"] = np.column_stack([waves["shape"], shot_changes(aux, grid[gate:])])
        aux_present = None
        if self.variants is not VARIANTS:
            aux_present = prefix(aux)
            fallback = np.ones((3, aux.shape[1]))
            fallback[0] = 0.
            aux_coords = coordinates([*list(self.aux_prefixes)[-127:], aux_present], fallback)
            receipt["aux_coordinate_sha256"] = sha256(aux_coords.tobytes()).hexdigest()
            _, aux_parts = windows(aux)
            aux_levels = features([p[gate:] for p in aux_parts], aux_coords)[:, :-1]
            waves["levels"] = np.column_stack([waves["extra"], aux_levels])
        t = t[gate:]
        margin = parent_margin[gate:]
        source_logits = {k: bundle["tree"].decision_function(waves[k]) for k in ("global", "band")}
        inputs = {k: np.column_stack([w, source_logits["global" if k == "global" else "band"], margin]).astype(np.float32)
                  for k, w in waves.items()}
        phi = {k: unit_waveforms(w) for k, w in waves.items()}
        if self.variants is FOLLOWUP:
            phi["smooth"] = smooth_risk(phi["levels"], t)
        ref = np.asarray(bundle["peaks"]["relative"])
        prior = ref - cutoff(ref)
        context = None
        if self.variants is ISOLATED:
            context = quantiles(np.column_stack((raw[:100, [0, 1, 4, 5]], aux[:100, [0, 3, 4, 5]])), .5)
            receipt["context_sha256"] = sha256(context.tobytes()).hexdigest()
            local_margin = relative(source_logits["band"], t, bundle["background"]) - cutoff(ref)
            for key in ("band", "levels"):
                inputs["solo_" + key] = np.column_stack((waves[key], source_logits["band"], local_margin)).astype(np.float32)
        scores = {}
        for name, state in self.states.items():
            variant = self.variants[name]
            hist = state.history
            effective_alpha = float(np.clip(variant.alpha + (variant.alpha * len(state.normal_errors)
                                                              - sum(state.normal_errors)) / 32., .02, .25))
            normal_weights = context_weights(self.normal_contexts, context) if variant.contextual else None
            line = cutoff(prior, hist.peaks, effective_alpha, normal_weights=normal_weights)
            z = local_margin if variant.isolated else margin
            if hist.tree is not None:
                z = (1. - hist.mix) * z + hist.mix * hist.tree.decision_function(inputs[variant.input_key])
            if variant.smooth:
                z = smooth_risk(z, t)
            if variant.correct:
                basis = phi["smooth" if variant.smooth else variant.view]
                if state.weights is None:
                    state.weights = np.zeros(basis.shape[1])
                z = z + basis @ state.weights
            score = sustained(z)
            scores[name] = score
            candidate = first_time(t, score, line)
            receipt["arms"][name] = {
                "first": locked if locked is not None else candidate, "post_first": candidate,
                "line": line, "peak": float(np.max(score)), "alpha": effective_alpha,
                "prior_normals": len(state.normal_errors), "prior_fp": sum(state.normal_errors),
                "fit_to_rank": hist.version, "training_shots": len(hist.samples), "target_weight": hist.mix,
                "w_in_sha256": sha256(state.weights.tobytes()).hexdigest() if variant.correct else None,
                "score_sha256": sha256(score.tobytes()).hexdigest()}
        pending = present, aux_present, context, t, inputs, phi, scores
        return receipt, pending

    def learn(self, pending, receipt, down, rank):
        if pending is None:
            return {}
        present, aux_present, context, t, inputs, phi, scores = pending
        out = {}
        eligible = np.round((down - t) * 1000, 6) > 30. if down is not None else np.ones(len(t), bool)
        locked = receipt["before_gate_first"] is not None
        if aux_present is not None and down is None:
            key = "solo_levels" if self.variants is ISOLATED else "levels"
            self.normal_windows.append((self.low_count, t, inputs[key]))
            if context is not None:
                self.normal_contexts.append(context)
        for name, state in self.states.items():
            variant = self.variants[name]
            a = receipt["arms"][name]
            score = scores[name]
            kind, lead = classify(a["first"], down, 30.)
            update = None
            if variant.correct:
                if locked:
                    update = {"direction": "before_gate", "w_out_sha256": a["w_in_sha256"]}
                else:
                    basis = phi["smooth" if variant.smooth else variant.view]
                    state.weights, update = correct_after_shot(state.weights, basis, t, score, a["line"], kind, down)
            if down is None:
                state.normal_errors.append(int(kind == "FP"))
                state.history.peaks.append(a["peak"])
            if variant.view != "parent":
                sampler = actionable_examples if variant.view in ("shape", "extra", "levels") else examples
                training_kind = "TN" if locked and kind == "FP" else kind
                state.history.update(inputs[variant.input_key], t, down, training_kind, score, a["post_first"],
                                     rank, every=16, sampler=sampler)
                if variant.mine and state.history.version == rank:
                    refit_with_whole_normals(state.history, self.normal_windows)
            out[name] = {"kind": kind, "lead_ms": lead, "eligible": float(score[eligible].max(initial=-1e4)),
                         "update": update}
        self.prefixes.append(present)
        if aux_present is not None:
            self.aux_prefixes.append(aux_present)
        self.low_count += 1
        return out

    def export(self):
        return {"prefixes": list(self.prefixes), "aux_prefixes": list(self.aux_prefixes),
                "normal_windows": list(self.normal_windows), "normal_contexts": list(self.normal_contexts), "low_count": self.low_count,
                "states": {name: {"history": vars(s.history), "normal_errors": list(s.normal_errors), "weights": s.weights}
                           for name, s in self.states.items()}}

    def restore(self, saved):
        if list(saved["states"]) != list(self.states):
            raise ValueError("saved low-current variants differ")
        self.prefixes.extend(saved["prefixes"])
        self.aux_prefixes.extend(saved.get("aux_prefixes", []))
        self.normal_windows.extend(saved.get("normal_windows", []))
        self.normal_contexts.extend(saved.get("normal_contexts", []))
        self.low_count = saved["low_count"]
        self.states = {name: State(History(**s["history"]), deque(s["normal_errors"], maxlen=128), s["weights"])
                       for name, s in saved["states"].items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", choices=("dev360", "extension2593", "all2953"))
    p.add_argument("--output", type=Path, default=ROOT / "low_current")
    p.add_argument("--source", type=Path, default=ROOT / "jtext_histogram.joblib")
    p.add_argument("--memory-out", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--shots", type=int, nargs="+")
    extra = p.add_mutually_exclusive_group()
    extra.add_argument("--hard-negatives", action="store_true", help="Run the locked whole-normal-shot follow-up")
    extra.add_argument("--isolated", action="store_true", help="Use only the source prior and low-current history after routing")
    args = p.parse_args()
    if bool(args.resume) != bool(args.shots):
        p.error("--resume and --shots must be used together")
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        run(args.source, args.cohort, args.output, each_shot=True, memory_out=args.memory_out,
            resume=args.resume, shots=args.shots, low_study=LowCurrent(args.hard_negatives, args.isolated))

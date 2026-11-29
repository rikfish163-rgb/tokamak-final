"""Replay each EAST shot before revealing its label and updating its own policy."""
import argparse
import gzip
import json
from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
from model import (
    CHANNELS,
    ROOT,
    aligned_features,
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
    preserve_units,
    read,
    relative,
    sustained,
    unit_waveforms,
    windows,
)
from threadpoolctl import threadpool_limits


class Switches(NamedTuple):
    align: bool
    intra: bool
    peak_history: bool
    supervised: bool


ARMS = {
    "raw_source": Switches(False, False, False, False),
    "aligned_source": Switches(True, False, False, False),
    "intra": Switches(True, True, False, False),
    "normal_history": Switches(True, True, True, False),
    "experience": Switches(True, False, True, True),
    "full": Switches(True, True, True, True),
    "raw_full": Switches(False, True, True, True),
    "reset_full": Switches(True, True, True, True),
}
CONTROLS = {"selective_full": ARMS["full"], "old_full": ARMS["raw_full"], "raw_full": ARMS["raw_full"]}


@dataclass
class History:
    peaks: deque = field(default_factory=lambda: deque(maxlen=128))
    samples: list = field(default_factory=list)
    d: int = 0
    n: int = 0
    version: int = 0
    mix: float = 0.
    tree: object = None

    def update(self, x, t, down, kind, score, first, rank, *, every=32, sampler=examples):
        batch = sampler(x, t, down, 125., 30., kind, score, first)
        self.samples.append(batch)
        self.d += int(down is not None and np.any(batch[1] == 1))
        self.n += int(down is None and len(batch[1]) > 0)
        support = min(self.d, self.n)
        if len(self.samples) % every == 0 and support >= 8:
            self.tree = fit(self.samples)
            self.version = rank
            self.mix = min(.85, support / (support + 16.))


def ids_for(cohort):
    dev = data._east360()
    all_ids = sorted(int(p.stem) for p in (data.ROOT / "data/EAST/unified_hdf5").rglob("*.hdf5"))
    extension = sorted(set(all_ids) - set(dev))
    assert len(set(all_ids)) == len(all_ids) == 2953 and len(extension) == 2593
    return {"dev360": dev, "extension2593": extension, "all2953": all_ids}[cohort]


def write_record(stream, record):
    line = json.dumps(record, allow_nan=False, separators=(",", ":"))
    stream.write(line + "\n")
    return line


def run(bundle_path, cohort, out, old_cache=None, *, each_shot=False, memory_out=None, resume=None, shots=None, low_study=None):
    bundle = joblib.load(bundle_path)
    assert tuple(bundle["channels"]) == CHANNELS
    source = bundle["coordinates"]
    past_prefixes = deque(maxlen=128)
    before = source
    policies = ARMS if old_cache is None else CONTROLS
    old_calibration = json.loads((old_cache / "calibration.json").read_bytes()) if old_cache is not None else None
    model_sha = sha256(bundle_path.read_bytes()).hexdigest()
    origin = 0
    stem = cohort if old_cache is None else f"{cohort}_mechanism"
    if each_shot:
        policies = {name: ARMS["full"] for name in ("full", "per_shot")}
        weights = np.zeros(4 * len(CHANNELS) + 2)
        stem = f"{cohort}_immediate"
    if low_study is not None:
        if not each_shot or old_cache is not None:
            raise ValueError("the low-current route uses the original per-shot parent")
        stem = f"{cohort}_{low_study.suffix}"
    history = {name: History() for name in policies}
    if resume is None:
        ids = ids_for(cohort)
        suffix = int(np.array_split(np.arange(len(ids)), 4)[-1][0])
    else:
        memory = joblib.load(resume)
        ids = list(shots or [])
        if not ids or sorted(set(ids)) != ids or ids[0] <= memory["last_shot"]:
            raise ValueError("continuation requires unique increasing shot IDs after the saved last shot")
        if memory["source_sha256"] != model_sha or tuple(memory["channels"]) != CHANNELS:
            raise ValueError("continuation source model or feature contract differs")
        if ("low_current" in memory) != (low_study is not None):
            raise ValueError("use the matching low-current or original replay entry point for this checkpoint")
        if low_study is not None:
            low_study.restore(memory["low_current"])
        history = {name: History(**fields) for name, fields in memory["states"].items()}
        if each_shot and "per_shot" not in history:
            raise ValueError("next-shot correction requires its own saved history and weights")
        each_shot = "per_shot" in history
        if each_shot:
            weights = memory["waveform_correction"]
            if weights.shape != (4 * len(CHANNELS) + 2,) or not np.isfinite(weights).all() or np.linalg.norm(weights) > 1. + 1e-12:
                raise ValueError("invalid saved waveform correction")
        policies = {name: ARMS["full" if name == "per_shot" else name] for name in history}
        past_prefixes.extend(memory["prefixes"])
        before = coordinates(past_prefixes, source)
        origin, suffix = memory["rank"], 0
        stem = f"continue_{ids[0]}_{ids[-1]}" + ("_immediate" if each_shot else "")
        if low_study is not None:
            stem += "_" + low_study.suffix
    advanced = data.read_advanced_time("EAST")
    records = {"cohort": cohort, "order_sha256": sha256(",".join(map(str, ids)).encode()).hexdigest(),
               "source_sha256": model_sha, "suffix_starts_at_rank": suffix + 1, "shots": len(ids)}
    if resume is not None:
        records["previous_rank"] = origin
    if low_study is not None:
        records["variants"] = list(low_study.states)
    with (out / f"{stem}_protocol.json").open("x") as stream:
        write_record(stream, records)
    with gzip.open(out / f"{stem}_issued.jsonl.gz", "xt") as receipts, gzip.open(
            out / f"{stem}_scored.jsonl.gz", "xt") as ledger:
        for rank, sid in enumerate(ids, origin + 1):
            times, raw = read("EAST", sid)
            grid, parts = windows(raw)
            t = times[grid]
            present = prefix(raw)
            # For a short record its incomplete prefix is available only to later shots.
            next_prefixes = [*list(past_prefixes)[-127:], present]
            after = coordinates(next_prefixes, source)
            pre, post = (before, after) if old_cache is None else (preserve_units(before, source), preserve_units(after, source))
            matrices = {False: features(parts, source), True: aligned_features(grid, parts, pre, post)}
            if each_shot:
                phi = unit_waveforms(matrices[True])
            source_z = {k: bundle["tree"].decision_function(m) for k, m in matrices.items()}
            inputs = {k: np.column_stack([matrices[k], z]).astype(np.float32) for k, z in source_z.items()}
            if old_cache is not None:
                source_z["old"] = np.load(old_cache / f"{sid}.npy").astype(float)
                inputs["old"] = np.column_stack([matrices[False], source_z["old"]]).astype(np.float32)
            issued, curves = {}, {}
            for name, mode in policies.items():
                if name == "reset_full" and rank <= suffix:
                    continue
                hist = history[name]
                view = "old" if name == "old_full" else mode.align
                cal = old_calibration if name == "old_full" else bundle
                z = source_z[view]
                if hist.tree is not None:
                    z = z * (1. - hist.mix) + hist.mix * hist.tree.decision_function(inputs[view])
                if mode.intra:
                    z = relative(z, t, cal["background"])
                if name == "per_shot":
                    z = z + phi @ weights
                score = sustained(z)
                ref = cal["peaks"]["relative" if mode.intra else "absolute"]
                line = cutoff(ref, hist.peaks)
                first = first_time(t, score, line)
                issued[name] = {"first": first, "line": line, "peak": float(score.max()), "fit_to_rank": hist.version,
                                "history_d": hist.d, "history_n": hist.n, "normal_peaks": len(hist.peaks),
                                "target_weight": hist.mix, "score_sha256": sha256(score.tobytes()).hexdigest()}
                if name == "per_shot":
                    issued[name]["w_in_sha256"] = sha256(weights.tobytes()).hexdigest()
                    if low_study is not None:
                        parent_margin = z - line
                curves[name] = score
            receipt = {"rank": rank, "shot": sid, "arms": issued}
            if low_study is not None:
                receipt["low_current"], low_pending = low_study.issue(
                    bundle, sid, grid, t, raw, parts, matrices[True], parent_margin, issued["per_shot"]["first"])
            sealed = write_record(receipts, receipt)
            receipts.flush()
            _, down = data.read_outcome("EAST", sid)
            out_arms = {}
            valid = np.round((down - t) * 1000, 6) > 30. if down is not None else np.ones(len(t), bool)
            for name, a in issued.items():
                score, hist, mode = curves[name], history[name], policies[name]
                kind, lead = classify(a["first"], down, 30.)
                out_arms[name] = {"kind": kind, "lead_ms": lead, "eligible": float(score[valid].max(initial=-1e4))}
                if name == "per_shot":
                    weights, change = correct_after_shot(weights, phi, t, score, a["line"], kind, down)
                    out_arms[name]["update"] = change
                if mode.peak_history and down is None:
                    hist.peaks.append(a["peak"])
                if mode.supervised:
                    view = "old" if name == "old_full" else mode.align
                    hist.update(inputs[view], t, down, kind, score, a["first"], rank)
            ip = raw[:100, 0]
            ip = ip[np.isfinite(ip)]
            ip_ka = float(np.median(np.abs(ip)) / 1000.) if len(ip) else None
            off = np.abs((present[0] - source[0]) / source[1])
            aligned = np.abs((present[0] - post[0]) / post[1])
            graded = {"rank": rank, "shot": sid, "down": down, "ip0_ka": ip_ka,
                      "duration_ms": float((times[-1] - times[0]) * 1000), "raw_points": len(times),
                      "advanced_ms": advanced.get(sid) if down is not None else None,
                      "prefix_abs_source_z": [float(v) if np.isfinite(v) else None for v in off],
                      "prefix_abs_aligned_z": [float(v) if np.isfinite(v) else None for v in aligned],
                      "pre_reveal_sha256": sha256(sealed.encode()).hexdigest(), "arms": out_arms}
            if low_study is not None:
                graded["low_current"] = low_study.learn(low_pending, receipt["low_current"], down, rank)
            write_record(ledger, graded)
            past_prefixes.append(present)
            before = after
            if rank % 256 == 0 or rank == origin + len(ids):
                print(f"{stem} {rank - origin}/{len(ids)}", flush=True)
    if memory_out is not None:
        states = {n: vars(history[n]) for n in ("full", "per_shot" if each_shot else "raw_full")}
        payload = {"source_sha256": model_sha, "channels": CHANNELS, "last_shot": ids[-1],
                   "rank": origin + len(ids), "prefixes": list(past_prefixes), "states": states}
        if each_shot:
            payload["waveform_correction"] = weights
        if low_study is not None:
            payload["low_current"] = low_study.export()
        with memory_out.open("xb") as stream:
            joblib.dump(payload, stream, compress=3)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", choices=("dev360", "extension2593", "all2953"))
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=ROOT / "jtext_histogram.joblib")
    extra = p.add_mutually_exclusive_group()
    extra.add_argument("--old-cache", type=Path, help="Run the locked mechanism controls using raw Simple23 logits")
    extra.add_argument("--each-shot", action="store_true", help="Compare the full policy with next-shot waveform correction")
    p.add_argument("--memory-out", type=Path, help="Save learned histories after the final shot")
    p.add_argument("--resume", type=Path, help="Continue saved histories on later EAST HDF5 shots")
    p.add_argument("--shots", type=int, nargs="+", help="Ordered genuinely later shot IDs for --resume")
    args = p.parse_args()
    if bool(args.shots) != bool(args.resume) or (args.old_cache and (args.resume or args.memory_out)):
        p.error("use --resume together with --shots; the legacy-source comparison does not save a continuation")
    with threadpool_limits(limits=1):
        run(args.source, args.cohort, args.output, args.old_cache, each_shot=args.each_shot, memory_out=args.memory_out,
            resume=args.resume, shots=args.shots)

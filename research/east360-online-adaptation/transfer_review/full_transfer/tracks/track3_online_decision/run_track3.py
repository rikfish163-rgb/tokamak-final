"""Execute registered prefix selection, then exactly one locked suffix replay."""
import gzip
import json
import os
from dataclasses import replace
from time import perf_counter

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from common import SHARED, TRACK, DataGate, data, f, file_hash, members, write_json
from decision import Evidence, candidates
from learning import LearningConfig
from metrics import summary
from replay import Arm, choose, replay, source_score
from reporting import finish


def source_validation(bundle):
    curves = []
    for sid in data.load_jtext_splits()["val"]:
        t, raw = f.read("J-TEXT", sid)
        grid, matrix = f.batch(t, raw, bundle["coordinates"], align=False)
        _, scores = source_score(bundle, matrix)
        _, down = data.read_outcome("J-TEXT", sid)
        if down is None:
            curves.append((t[grid], scores))
    baseline = float(np.median([np.median(z) for _, z in curves]))
    peaks = {config.name: [
        float(Evidence(config, baseline).batch(t, z).max()) for t, z in curves
    ] for config in candidates()}
    return baseline, peaks


def sealed_baseline(ids):
    issued, scored, old = {}, {}, {}
    allowed = set(ids)
    with gzip.open(SHARED / "dev421_issued.jsonl.gz", "rt") as handle:
        for line in handle:
            row = json.loads(line)
            if row["shot"] not in allowed:
                break
            issued[row["shot"]] = row["arms"]["B_postshot_learning"]["multi17_dual_fusion"]
    with gzip.open(SHARED / "dev421_scored.jsonl.gz", "rt") as handle:
        for line in handle:
            row = json.loads(line)
            if row["shot"] not in allowed:
                break
            scored[row["shot"]] = row["arms"]["B_postshot_learning"]["multi17_dual_fusion"]
            old[row["shot"]] = row["arms"]["B_postshot_learning"]["old7"]
    return issued, scored, old


def stage_result(arms, winner):
    return {"winner": winner.name, "candidates": {
        arm.name: {"evidence": arm.config.serialize(), "learning": arm.model.config.serialize(),
                   "calibration": arm.cal.mode, "summary": summary(arm.rows),
                   "scale_transitions": arm.model.transitions}
        for arm in arms}}


def run():
    if (TRACK / "suffix_started.json").exists():
        raise RuntimeError("Suffix already started: refusing a second replay; audit existing receipts.")
    start = perf_counter()
    ids = members()
    bundle = joblib.load(SHARED / "jtext_dual.joblib")
    baseline, peaks = source_validation(bundle)
    fixed = json.loads((SHARED / "source_validation.json").read_text())[
        "source_val_thresholds"]["multi17_dual_fusion"]
    fixed = {.08: fixed["8"], .05: fixed["5"]}
    gate = DataGate()
    configs = candidates()
    arms = [Arm(c.name, c, LearningConfig(), peaks[c.name], baseline,
                fixed=fixed if c.kind == "two" else None) for c in configs]
    cache, _ = replay(gate, bundle, arms, ids[:210], "step1", traces=True)
    winner1 = choose(arms, raw=True)
    issued, _, _ = sealed_baseline(ids[:210])
    mismatches = []
    for row in arms[0].rows:
        sealed = issued[row["shot"]]
        if (row["evidence_sha256"] != sealed["score_sha256"]
                or row["first"]["0.08"] != sealed["first"]
                or row["fit_to_rank"] != sealed["fit_to_rank"]):
            mismatches.append(row["shot"])
    results = {
        "protocol": {"members_sha256": file_hash(SHARED / "wp1_protocol.json"),
                     "selection_ranks": [1, 210], "continuation_ranks": [211, 421],
                     "normal_source_median_baseline": baseline, "source_normal_shots": len(peaks["two"]),
                     "CPU_only": True, "forbidden_cohorts_accessed": False},
        "step0_diagnose": {"WP2_receipt_mismatches": mismatches,
                           "summary": summary(arms[0].rows),
                           "scale_transitions": arms[0].model.transitions,
                           "per_shot": [{"shot": r["shot"], "down": r["down"], **r["diagnostic"]}
                                        for r in arms[0].rows]},
        "step1_evidence_accum": stage_result(arms, winner1),
    }
    write_json("prefix_step1.json", results)
    if mismatches:
        raise RuntimeError(f"WP2 reconstruction differs on {len(mismatches)} prefix shots")
    c = winner1.config
    arms2 = [
        Arm("fixed", c, LearningConfig(), peaks[c.name], baseline,
            fixed=fixed if c.kind == "two" else None),
        Arm("causal", c, LearningConfig(), peaks[c.name], baseline, "causal"),
        Arm("aligned", c, LearningConfig(align=True), peaks[c.name], baseline, "causal"),
        Arm("band", c, LearningConfig(align=True), peaks[c.name], baseline, "band"),
    ]
    replay(gate, bundle, arms2, ids[:210], "step2", cache)
    winner2 = choose(arms2)
    results["step2_causal_calibration"] = stage_result(arms2, winner2)
    write_json("prefix_step2.json", results)
    learn = winner2.model.config
    configs3 = [
        learn, replace(learn, every=4, support=4),
        replace(learn, every=4, support=4, separated=True),
        replace(learn, every=4, support=4, separated=True, correction=True),
    ]
    arms3 = [Arm(name, c, learning, peaks[c.name], baseline, winner2.cal.mode,
                 fixed=winner2.cal.source_lines if winner2.cal.mode == "fixed" else None)
             for name, learning in zip(("every16", "every4", "hard4", "correct4"), configs3, strict=True)]
    _, history = replay(gate, bundle, arms3, ids[:210], "step3", cache, traces=True)
    winner = choose(arms3)
    results["step3_faster_smarter_online"] = stage_result(arms3, winner)
    write_json("prefix_selection.json", results)
    # Persist the sole selected continuation state before authorizing suffix reads.
    joblib.dump({"arm": winner, "history": history}, TRACK / "prefix_state.joblib", compress=3)
    hashes = {p.name: file_hash(p) for p in TRACK.glob("*.py")}
    write_json("locked_config.json", {
        "name": winner.name, "evidence": c.serialize(), "learning": winner.model.config.serialize(),
        "calibration": winner.cal.mode, "code_sha256": hashes,
        "prefix_state_sha256": file_hash(TRACK / "prefix_state.joblib"),
    })
    for arm in arms:
        (TRACK / f"step1_{arm.name}_trace.jsonl.gz").unlink()
    for arm in arms3:
        if arm is not winner and arm.name != "correct4":
            (TRACK / f"step3_{arm.name}_trace.jsonl.gz").unlink()
    write_json("suffix_started.json", {"locked_config_sha256": file_hash(TRACK / "locked_config.json"),
                                      "first_rank": 211, "last_rank": 421})
    del cache
    suffix_gate = DataGate("suffix")
    replay(suffix_gate, bundle, [winner], ids[210:], "suffix", history=history,
           start_rank=211, traces=True)
    joblib.dump({"arm": winner, "history": history}, TRACK / "final_state.joblib", compress=3)
    _, baseline_rows, old = sealed_baseline(ids)
    finish(results, winner, baseline_rows, old, bundle, history, suffix_gate)
    results["wall_seconds"] = perf_counter() - start
    results["audit"] = {
        "prefix_signal_reads": gate.signal_reads, "prefix_outcome_reads": gate.outcome_reads,
        "suffix_signal_reads": suffix_gate.signal_reads, "suffix_outcome_reads": suffix_gate.outcome_reads,
        "single_suffix_shots": len(suffix_gate.outcome_reads) == len(set(suffix_gate.outcome_reads)) == 211,
        "code_sha256": hashes,
    }
    write_json("results.json", results)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

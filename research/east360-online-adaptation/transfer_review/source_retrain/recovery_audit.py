"""Regrade the releases from original HDF5 and independently rebuild their weight increments."""
import argparse
import csv
import gzip
import json
from collections import Counter, deque
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np

from evaluate import compare, describe, scored
from model import ROOT, cutoff, data, unit_waveforms
from recover_low import CONTROLS, EXPERTS, OUTPUT, RUNS, fingerprint, input_matrix
from replay import ids_for


def paired_records(root, stem):
    with gzip.open(root / f"{stem}_issued.jsonl.gz", "rb") as issued, gzip.open(root / f"{stem}_scored.jsonl.gz", "rb") as ledger:
        for raw, grade in zip(issued, ledger, strict=True):
            before, after = json.loads(raw), json.loads(grade)
            assert sha256(raw.rstrip(b"\n")).hexdigest() == after["pre_reveal_sha256"]
            assert (before["rank"], before["shot"]) == (after["rank"], after["shot"])
            yield before, after


def check_policy(policy, name, memory, phi, t, issued, outcome, down, locked, solo_fp):
    rec = issued["arms"][name]
    normal, weights = memory
    assert (len(normal), sum(fp for _, fp, _ in normal)) == (rec["prior_normals"], rec["prior_fp"])
    if policy.calibration != "fixed":
        target = policy.alpha
        population = [p for p, _, _ in normal]
        if policy.score == "protect":
            solo_count = sum(s for _, _, s in normal)
            population = [p for p, _, s in normal if not s]
            target = (policy.alpha * (len(normal) + 16.) - solo_count - 2.4) / (len(population) + 16.)
        alpha = float(np.clip(target + (policy.alpha * len(normal) - rec["prior_fp"]) / 32., .02, .40))
        line = cutoff([0.], population, alpha)
        if policy.calibration == "bounded":
            line = float(np.clip(line, 0., .25))
        assert (rec["alpha"], rec["line"]) == (alpha, line)
    else:
        assert rec["alpha"] is None and rec["line"] == 0.
    if weights is None:
        weights = np.zeros(phi.shape[1])
    assert fingerprint(weights) == rec["w_in"]
    grade = scored(rec["first"], down)
    kind = grade["kind"]
    assert (kind, grade["lead"]) == (outcome["kind"], outcome["lead_ms"])
    change = outcome["update"]
    direction = change["direction"]
    if locked is not None or not policy.correct:
        assert direction == ("before_gate" if locked is not None else "disabled")
    elif kind == "FP" or kind in ("MISS", "TARDY"):
        row = change["endpoint"]
        if kind == "FP":
            assert direction == "lower" and 1 <= row < len(t) and t[row] == rec["first"]
        else:
            leads = np.round((down - t) * 1000., 6)
            valid = (30. < leads) & (leads <= 125.)
            if (valid[1:] & valid[:-1]).any():
                assert direction == "raise" and row >= 1 and valid[row - 1] and valid[row]
            else:
                assert direction == "no_pair" and row is None
        if row is not None:
            sign = -1. if kind == "FP" else 1.
            step = min(.25, max(0., .1 - sign * change["score_at_pair"]))
            assert step == change["step"]
            delta = step * (phi[row - 1] + phi[row]) / 2.
            updated = weights + sign * delta
            updated /= max(1., np.linalg.norm(updated) / policy.radius)
            assert np.linalg.norm(updated - weights) == change["delta_norm"]
            weights = updated
    else:
        assert direction == "hold"
    assert fingerprint(weights) == change["w_out_sha256"]
    if down is None:
        normal.append((rec["peak"], int(grade["kind"] == "FP"), int(solo_fp)))
    return (normal, weights), direction


def audit(cohort, cache, out):
    ids = ids_for(cohort)
    q = {sid: k for k, shots in enumerate(np.array_split(ids, 4)) for sid in shots}
    adv = data.read_advanced_time("EAST")
    nlow = 0
    locked_counts = Counter()
    waves = {name: (deque(maxlen=128), None) for _, policies in RUNS.values() for name in policies}
    changes = {name: Counter() for name in waves}
    rows = []
    source_hash = sha256((ROOT / "jtext_histogram.joblib").read_bytes()).hexdigest()
    order_hash = sha256(",".join(map(str, ids)).encode()).hexdigest()
    expert_dir = cache / cohort
    with ExitStack() as stack:
        archives = []
        for folder, stem in ((expert_dir, cohort + "_recovery_experts"), (ROOT, cohort + "_immediate"),
                             (ROOT / "low_current", cohort + "_low_solo"), (ROOT / "low_current", cohort + "_low_mined")):
            cfg = json.loads((folder / f"{stem}_protocol.json").read_bytes())
            assert (cfg["shots"], cfg["order_sha256"], cfg["source_sha256"]) == (len(ids), order_hash, source_hash)
            records = paired_records(folder, stem)
            stack.callback(records.close)
            archives.append(records)
        streams = [paired_records(out, cohort + suffix) for suffix, _ in RUNS.values()]
        for stream in streams:
            stack.callback(stream.close)
        for rank, (sid, rebuilt, parent, solo, mined, *studies) in enumerate(zip(ids, *archives, *streams, strict=True), 1):
            before, after = rebuilt
            assert all((a["rank"], a["shot"]) == (rank, sid) for a, _ in (rebuilt, parent, solo, mined, *studies))
            assert before["arms"] == parent[0]["arms"] and after["arms"] == parent[1]["arms"]
            with h5py.File(data._path("EAST", sid)) as h:
                flag = int(h["meta/IsDisrupt"][()].item())
                assert flag in (0, 1)
                down = float(h["meta/DownTime"][()].item()) if flag else None
                ip = h["data/ip"]
                current = np.asarray(ip[:100], dtype=np.float32).astype(float)
                valid = current[np.isfinite(current)]
                low = len(current) == 100 and len(valid) > 0 and np.median(abs(valid)) < 350000.
                start, rate = [float(np.asarray(ip.attrs[k]).item()) for k in ("StartTime", "SampleRate")]
            assert after["down"] == down
            local = before["low_current"]
            assert local["low"] == low and local["previous_low"] == nlow
            assert abs(local["gate_time"] - (start + 100 / rate)) < 1e-10
            parent_first = before["arms"]["per_shot"]["first"]
            locked = parent_first if parent_first is not None and parent_first < local["gate_time"] else None
            assert locked == local["before_gate_first"]
            grade = {"per_shot": scored(parent_first, down)}
            for name, (old_before, old_after) in zip(EXPERTS[1:], [solo, mined], strict=True):
                old = old_before["low_current"]
                if low:
                    for k in ("low", "ip0_ka", "previous_low", "before_gate_first", "gate_time", "coordinate_sha256", "aux_coordinate_sha256"):
                        assert local[k] == old[k]
                    assert local["arms"][name] == old["arms"][name] and after["low_current"][name] == old_after["low_current"][name]
                grade[name] = scored(old["arms"][name]["first"] if low else parent_first, down)
            if low:
                with np.load(expert_dir / f"{sid}.npz") as file:
                    t, margins = file["t"], file["margins"]
                    phi = unit_waveforms(input_matrix(t, file["start"].item(), local["ip0_ka"], margins, file["wave"]))
                if locked is not None:
                    locked_counts[grade["per_shot"]["kind"]] += 1
            for (_, variants), (issued, ledger) in zip(RUNS.values(), studies, strict=True):
                assert ledger["down"] == down and issued["low"] == low and issued["previous_low"] == nlow
                assert issued["fit_to_rank"] < rank and issued["before_gate_first"] == locked
                assert set(issued["arms"]) == {*EXPERTS, *CONTROLS, *variants}
                for name, rec in issued["arms"].items():
                    obs = scored(rec["first"], down)
                    if name in grade:
                        assert grade[name] == obs
                    grade[name] = obs
                    if not low or locked is not None:
                        assert rec["first"] == parent_first
                    elif rec["first"] is not None:
                        idx = np.searchsorted(t, rec["first"])
                        assert idx < len(t) and t[idx] == rec["first"]
                    if low and name in variants:
                        waves[name], direction = check_policy(variants[name], name, waves[name], phi, t, issued,
                                                             ledger["outcomes"][name], down, locked, grade["solo_mined"]["kind"] == "FP")
                        changes[name][direction] += 1
            nlow += int(low)
            rows.append({"shot": sid, "quarter": q[sid], "low": bool(low), "down": down,
                         "advanced": adv.get(sid) if flag else None, "arms": grade})
    low = [r for r in rows if r["low"]]
    groups = {"all": rows, "low": low, **{f"low_Q{k+1}": [r for r in low if r["quarter"] == k] for k in range(4)}}
    names = list(rows[0]["arms"])
    scores = {key: {name: describe(subset, name) for name in names} for key, subset in groups.items()}
    versus = {name: {ref: compare(low, ref, name) for ref in ("per_shot", "solo_mined")} for name in names}
    lost = set(versus["solo_mined"]["per_shot"]["timely"]["lost"])
    gains = set(versus["solo_mined"]["per_shot"]["timely"]["gained"])
    recovery = {}
    for name in names:
        tp = {r["shot"] for r in low if r["arms"][name]["kind"] == "TP_timely"}
        near = {r["shot"] for r in low if r["arms"][name]["near"]}
        recovered = tp & lost
        originally_near = [r["shot"] for r in low if r["shot"] in recovered and r["arms"]["per_shot"]["near"]]
        recovery[name] = {"recovered": sorted(recovered), "recovered_originally_near": originally_near,
                          "recovered_now_near": sorted(recovered & near), "solo_only_retained": sorted(gains & tp),
                          "extra_beyond_both": sorted(set(versus[name]["solo_mined"]["timely"]["gained"]) - lost)}
    report = {"cohort": cohort, "source_sha256": source_hash, "order_sha256": order_hash, "locked": locked_counts,
              "n": len(rows), "low_n": nlow, "verified_expert_arms_per_low_shot": 2, "previous_weight_updates": changes,
              "scores": scores, "paired_low": versus, "loss_recovery": recovery,
              "paired_ablation": {k: compare(low, ref, k) for k, ref in (("async_step", "async_hold"), ("protect27", "protect27_hold"),
                                                                        ("vote25", "vote25_hold"))}}
    if cohort == "extension2593":
        archive = json.loads((ROOT / "low_current/extension2593_low_solo_results.json").read_bytes())
        assert lost == set(archive["paired_low"]["solo_mined"]["timely"]["lost"])
        assert len(gains) == 24
    (out / f"{cohort}_results.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    with (out / f"{cohort}_comparison.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["policy", "full_timely", "full_near", "full_early", "full_late", "full_miss", "full_FP", "full_TN",
                         "low_timely", "low_near", "low_early", "low_late", "low_miss", "low_FP", "low_TN", "lost_set_recovered",
                         "solo_timely_new_losses", "new_timely_beyond_both", "strict_full_15", "strict_low_15"])
        for name in names:
            full, band = scores["all"][name], scores["low"][name]
            counts = [s[k] for s in (full, band) for k in ("timely", "near", "early", "late", "miss", "FP", "TN")]
            writer.writerow([name, *counts, len(recovery[name]["recovered"]), len(versus[name]["solo_mined"]["timely"]["lost"]),
                             len(recovery[name]["extra_beyond_both"]), 100 * full["FP"] < 15 * full["N"], 100 * band["FP"] < 15 * band["N"]])
    print(cohort, "verified", len(rows), nlow, len(waves) * nlow, "low-policy weight chains", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", choices=("dev360", "extension2593", "all2953"))
    p.add_argument("cache", type=Path)
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args()
    audit(args.cohort, args.cache, args.output)

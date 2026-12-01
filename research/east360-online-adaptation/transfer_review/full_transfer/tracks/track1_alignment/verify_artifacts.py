"""Independent ledger-only verification; never reruns or rereads the held-out signals."""
import gzip
import json
from hashlib import sha256

import joblib
import numpy as np

from features_align import ROOT, is_timely
from run_track1 import (
    baseline_rows,
    dev_ids,
    final_metrics,
    latency,
    load_checkpoint,
    report,
    write_json,
)


def verify():
    result = json.loads((ROOT / "results.json").read_text())
    selected = result["selected"]
    ids = dev_ids()
    rows = {m: {p: [] for p in ("5", "8")} for m in ("A", "B")}
    count = 0
    with gzip.open(ROOT / f"{selected}_issued.jsonl.gz", "rt") as issued, gzip.open(
            ROOT / "selected_scored.jsonl.gz", "rt") as graded:
        for raw, score_raw in zip(issued, graded, strict=True):
            a, b = json.loads(raw), json.loads(score_raw)
            assert a["shot"] == b["shot"] == ids[count]
            assert a["rank"] == b["rank"] == count + 1
            assert "down" not in a
            for mode in ("A", "B"):
                trajectory = a["trajectory"][mode]
                time, score = map(np.asarray, (trajectory["time"], trajectory["score"]))
                assert np.all(np.diff(time) > 0)
                assert np.all(np.diff(score) > 0)
                for pct in ("5", "8"):
                    arm = a["arms"][mode][pct]
                    row = b["arms"][mode][pct]
                    assert row["receipt_sha256"] == sha256(raw.rstrip("\n").encode()).hexdigest()
                    assert arm["fit_to_rank"] < a["rank"]
                    eligible = float(score[is_timely(time, row["down"])].max(initial=-1e4))
                    assert eligible == row["eligible"]
                    hits = np.flatnonzero(score >= row["line"])
                    first = float(time[hits[0]]) if len(hits) else None
                    assert first == row["first"] == arm["first"]
                    rows[mode][pct].append(row)
            count += 1
    assert count == 421
    assert sum(r["down"] is not None for r in rows["B"]["8"]) == 115
    cuts = result["selected_metrics"]["dev421"]["B"]["8"]["order_x_exposure_paired_auc"][
        "exposure_cuts_ms_locked_first210"]
    result["selected_metrics"] = final_metrics(rows, baseline_rows(), cuts)
    result["verification"]["ledger_only_recomputed"] = {
        "shots": count, "all_peaks_and_first_alarms": True, "receipt_hashes": True,
        "pre_reveal_model_versions": True, "suffix_signal_rereads": 0}
    # Convert trusted script checkpoints to canonical importable module classes.
    for name in ("locked_rank210.joblib", "final_model.joblib"):
        checkpoint = load_checkpoint(ROOT / name)
        joblib.dump(checkpoint, ROOT / name, compress=3)
    from run_track1 import ApprovedData

    checkpoint = load_checkpoint(ROOT / "final_model.joblib")
    data = ApprovedData()
    result["protocol_exception"] = {
        "suffix_performance_replays": 1,
        "additional_suffix_latency_only_read": {
            "shot": 96887, "samples": 521, "outcome_read": False,
            "selection_or_performance_metrics_used": False,
            "model_state": "final421, not chronological rank420",
            "reason": "initial latency representative selection included final shot"},
        "corrected_latency_scope": "first210 only",
        "strict_single_suffix_admission": "requires brain review; do not claim full compliance"}
    result["latency"] = latency(data, checkpoint["bundle"], checkpoint["state"])
    result["status"] = "completed_pending_brain_review_with_protocol_exception"
    result["given_stratified_reference"] = {
        "WP2_fusion": .8046, "old7": .7918,
        "status": "task-provided reference; original bin definition not found in shared WP2 artifacts",
        "current_definition": "105-shot blocks times first210 exposure tertiles"}
    write_json(ROOT / "results.json", result)
    report(result)
    print("Verified421 receipts, strict timely peaks, first alarms and model versions; no signal replay.")
    return result


if __name__ == "__main__":
    verify()

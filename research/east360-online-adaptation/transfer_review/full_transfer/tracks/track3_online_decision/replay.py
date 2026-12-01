"""Small replay primitives; outcome reads follow flushed receipts."""
import gzip
import json
from collections import deque
from contextlib import ExitStack
from time import perf_counter

import numpy as np

from common import TRACK, f
from decision import (
    SENTINEL,
    Calibration,
    Evidence,
    EvidenceConfig,
    band,
    decide,
    eligible_mask,
)
from learning import Model
from metrics import summary


def source_score(bundle, matrix):
    early = bundle["trees"]["multi17", "early"].decision_function(matrix)
    late = bundle["trees"]["multi17", "late"].decision_function(matrix)
    return np.column_stack([matrix, early, late]), (early + late) / 2


class Arm:
    def __init__(self, name, evidence, learning, peaks, baseline, mode="fixed", fixed=None):
        self.name, self.config, self.baseline = name, evidence, baseline
        self.model = Model(learning)
        self.cal = Calibration(peaks, mode)
        if fixed is not None:
            self.cal.source_lines = fixed
        self.rows = []
        self.last_trace = None

    def issue(self, times, x, source, ips):
        lines = self.cal.lock()
        z = self.model.issue(x, source)
        evidence = Evidence(self.config, self.baseline).batch(times, z)
        first, thresholds = {}, {}
        for alpha in (.08, .05):
            first[str(alpha)], thresholds[str(alpha)] = decide(times, evidence, ips, lines[alpha])
        self.last_trace = times, evidence, ips, thresholds
        return {
            "first": first, "peak": float(evidence.max()),
            "fit_to_rank": self.model.version, "correction_version": self.model.correction_version,
            "evidence_sha256": file_hash_bytes(evidence),
        }, z

    def reveal(self, rank, sid, x, source, z, down, receipt):
        times, evidence, ips, thresholds = self.last_trace
        mask = eligible_mask(times, down)
        eligible = float(evidence[mask].max(initial=SENTINEL))
        margin = {}
        for alpha in (.08, .05):
            values = evidence[mask] - thresholds[str(alpha)][mask]
            margin[str(alpha)] = float(values.max(initial=SENTINEL)) if np.isfinite(values).all() else None
        row = dict(receipt, rank=rank, shot=sid, down=down, eligible=eligible,
                   margin=margin, first_band=band(ips[0]), empty_timely=not mask.any(),
                   exposure_s=float(times[-1] - times[0]))
        hits = evidence >= thresholds["0.08"]
        edges = np.diff(np.r_[False, hits, False].astype(int))
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        durations = [float((times[min(stop, len(times) - 1)] - times[start]) * 1000)
                     for start, stop in zip(starts, stops, strict=True)]
        peak_indices = []
        for start, stop in zip(starts, stops, strict=True):
            idx = start + int(np.argmax(evidence[start:stop]))
            if not peak_indices or times[idx] - times[peak_indices[-1]] >= .05:
                peak_indices.append(idx)
        row["diagnostic"] = {
            "above_line_segment_ms": durations, "independent_peaks_50ms": len(peak_indices),
            "timely_margin": margin["0.08"],
            "closest_timely_lead_ms": (
                float((down - times[np.flatnonzero(mask)[np.argmax(evidence[mask])]]) * 1000)
                if down is not None and mask.any() else None),
        }
        self.rows.append(row)
        self.cal.reveal(receipt["peak"], down, row["first_band"])
        # The shared WP2 mines its issued two-point score, independent of the decision arm.
        training_score = Evidence(EvidenceConfig()).batch(times, z)
        self.model.reveal(x, times, source, down, training_score, evidence,
                          receipt["first"]["0.08"], rank)
        return row


def file_hash_bytes(array):
    from hashlib import sha256
    return sha256(array.tobytes()).hexdigest()


def trace_record(arm, rank, sid):
    times, evidence, ips, thresholds = arm.last_trace
    return {
        "rank": rank, "shot": sid, "time": times.tolist(), "evidence": evidence.tolist(),
        "ip": [float(v) if np.isfinite(v) else None for v in ips],
        "lines": {key: [float(v) if np.isfinite(v) else None for v in value]
                  for key, value in thresholds.items()},
    }


def replay(gate, bundle, arms, ids, stage, cache=None, history=None, start_rank=1,
           traces=False):
    history = deque(history or (), maxlen=128)
    cache = {} if cache is None else cache
    started = perf_counter()
    trace_files = {}
    with ExitStack() as stack, (TRACK / f"{stage}_issued.jsonl").open("a") as receipt_file:
        if traces:
            trace_files = {a.name: stack.enter_context(gzip.open(
                TRACK / f"{stage}_{a.name}_trace.jsonl.gz", "wt")) for a in arms}
        try:
            for rank, sid in enumerate(ids, start_rank):
                if sid not in cache:
                    t, raw = gate.signals(sid)
                    grid, matrix = f.batch(t, raw, bundle["coordinates"], history)
                    x, source = source_score(bundle, matrix)
                    cache[sid] = (t[grid], x, source, raw[grid, 0], f.prefix(raw))
                times, x, source, ips, prefix = cache[sid]
                issued = {}
                scores = {}
                for arm in arms:
                    issued[arm.name], scores[arm.name] = arm.issue(times, x, source, ips)
                    assert issued[arm.name]["fit_to_rank"] < rank
                    if traces:
                        trace_files[arm.name].write(json.dumps(trace_record(arm, rank, sid), allow_nan=False) + "\n")
                        trace_files[arm.name].flush()
                receipt_file.write(json.dumps({"rank": rank, "shot": sid, "arms": issued}, allow_nan=False) + "\n")
                receipt_file.flush()
                down = gate.outcome(sid)
                for arm in arms:
                    arm.reveal(rank, sid, x, source, scores[arm.name], down, issued[arm.name])
                history.append(prefix)
                if rank % 20 == 0 or sid == ids[-1]:
                    print(f"{stage}: sealed rank {rank}; {perf_counter() - started:.1f}s", flush=True)
        finally:
            for handle in trace_files.values():
                handle.close()
    return cache, history


def choose(arms, raw=False):
    def key(arm):
        s = summary(arm.rows)
        ranking = s["ranking_raw"]
        r8 = ranking["upper_at_fpr"]["8"]["timely"]
        r5 = ranking["upper_at_fpr"]["5"]["timely"]
        if raw:
            return r8, r5, ranking["timely_auroc"], -arms.index(arm)
        o8, o5 = s["online"]["0.08"], s["online"]["0.05"]
        feasible = o8["fpr"] is not None and o8["fpr"] <= .08
        return (feasible, o8["timely"] if feasible else -o8["FP"],
                o8["timely"] if not feasible else o5["timely"], -arms.index(arm))
    return max(arms, key=key)

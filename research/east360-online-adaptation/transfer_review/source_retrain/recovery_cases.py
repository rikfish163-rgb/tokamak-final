"""Audit the specific lost timely alarms and suppressed false positives at their issued clocks."""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate import scored
from model import ROOT, data


def waveform(signal, point):
    changes = {}
    for key in ("ip", "v_loop", "xuv_ratio", "xuv_kurt", "xuv_var", "Mir_avg_amp", "n=1 amplitude"):
        col = data.RAW23.index(key)
        start = max(0, point - 63)
        n = int(signal["available"][start:point + 1, col].sum())
        v = signal["values"][start:point + 1, col].astype(float)
        delta = None
        if n == 64:
            prior, recent = v[:32].mean(), v[32:].mean()
            if key == "ip":
                delta = 100. * (prior - recent) / abs(prior) if prior != 0 else None
            else:
                delta = recent - prior
        name = "ip_drop32_pct" if key == "ip" else key.replace(" ", "_") + "_delta"
        changes[name] = delta
        changes[name + "_valid_points"] = n
    ch = data.RAW23.index("ip")
    start = max(0, point - 127)
    ok = int(signal["available"][start:point + 1, ch].sum())
    ip0, ip1 = signal["values"][[start, point], ch].astype(float)
    changes["ip_drop127_pct"] = float(100. * (ip0 - ip1) / abs(ip0)) if ok == 128 and ip0 else None
    changes["ip_drop127_pct_valid_points"] = ok
    return changes


def matched_controls(cases, controls):
    # Each case can take a unique control or a dummy. Maximizing coverage takes priority.
    cost = np.full((len(cases), len(controls) + len(cases)), 1000.)
    for i, a in enumerate(cases):
        for j, b in enumerate(controls):
            ip = abs(np.log(a["ip_ka"] / b["ip_ka"]))
            age = abs(np.log(a["age_ms"] / b["age_ms"]))
            if a["quarter"] == b["quarter"] and ip <= np.log(1.25) and age <= np.log(2.):
                cost[i, j] = ip / np.log(1.25) + age / np.log(2.)
            else:
                cost[i, j] = 2000.
    left, right = linear_sum_assignment(cost)
    pairs = [(cases[i], controls[j]) for i, j in zip(left, right) if j < len(controls)]
    for a, b in pairs:
        a["matched_shot"], b["matched_shot"] = b["shot"], a["shot"]
    return pairs


def collect(cache=None, issued=()):
    stem = ROOT / "low_current/extension2593_low_solo"
    paired = json.loads(Path(f"{stem}_results.json").read_bytes())["paired_low"]["solo_mined"]
    lost, removed = set(paired["timely"]["lost"]), set(paired["FP"]["lost"])
    assert len(lost) == 60 and len(removed) == 38 and lost.isdisjoint(removed)
    extra = {}
    for path in issued:
        with gzip.open(path, "rt") as f:
            for entry in map(json.loads, f):
                if entry["shot"] in lost | removed:
                    arms = extra.setdefault(entry["shot"], {})
                    for name in ("async_step", "async_hold", "protect27", "protect27_hold"):
                        if name in entry["arms"]:
                            arms[name] = entry["arms"][name]
    rows = []
    quarters = np.concatenate([np.full(len(x), k + 1) for k, x in enumerate(np.array_split(np.arange(2593), 4))])
    with gzip.open(f"{stem}_issued.jsonl.gz", "rt") as f, gzip.open(f"{stem}_scored.jsonl.gz", "rt") as g:
        for before, after in zip(map(json.loads, f), map(json.loads, g), strict=True):
            sid, rank = before["shot"], before["rank"]
            if sid not in lost | removed:
                continue
            signal = data.read_signals("EAST", sid)
            _, down = data.read_outcome("EAST", sid)
            local = before["low_current"]
            parent, solo = before["arms"]["per_shot"], local["arms"]["solo_mined"]
            p, s = scored(parent["first"], down), scored(solo["first"], down)
            assert down == after["down"] and local["low"] and local["before_gate_first"] is None
            assert (p["kind"], p["lead"]) == (after["arms"]["per_shot"]["kind"], after["arms"]["per_shot"]["lead_ms"])
            obs = after["low_current"]["solo_mined"]
            assert (s["kind"], s["lead"]) == (obs["kind"], obs["lead_ms"])
            assert (p["kind"] == "TP_timely" and s["kind"] in ("MISS", "TARDY")) if sid in lost else (p["kind"], s["kind"]) == ("FP", "TN")
            point = round((p["first"] - signal["start"]) * signal["rate"])
            assert abs(signal["times"][point] - p["first"]) < 1e-9
            lead = p["lead"]
            interval = None if lead is None else ["30-65", "65-125", "125-500", "500-3000", ">3000"][np.searchsorted([65, 125, 500, 3000], lead)]
            row = {"group": "lost_timely" if sid in lost else "suppressed_FP", "shot": sid, "rank": rank,
                   "quarter": int(quarters[rank - 1]), "ip_ka": local["ip0_ka"], "down_s": down,
                   "parent_first_s": p["first"], "parent_lead_ms": lead, "original_lead_bin_ms": interval,
                   "solo_kind": s["kind"], "solo_first_s": s["first"], "solo_lead_ms": s["lead"],
                   "age_ms": 1000 * (p["first"] - signal["start"]),
                   "parent_eligible_margin": after["arms"]["per_shot"]["eligible"] - parent["line"],
                   "solo_eligible_margin": obs["eligible"] - solo["line"],
                   "matched_shot": None, **waveform(signal, point)}
            if cache is not None:
                with np.load(cache / "extension2593" / f"{sid}.npz") as payload:
                    t, m = payload["t"], payload["margins"]
                i = int(np.searchsorted(t, p["first"]))
                assert t[i] == p["first"] and m[i, 0] >= 0
                end = next((j for j in range(i + 1, len(t)) if m[j, 0] < 0), len(t))
                for k, name in enumerate(("parent", "solo", "mined")):
                    row[name + "_at_parent"] = float(m[i, k]) if i or k == 0 else None
                row["parent_initial_run_endpoints"] = end - i
            if sid in extra:
                for name in ("async_hold", "async_step", "protect27_hold", "protect27"):
                    if name not in extra[sid]:
                        continue
                    rec = scored(extra[sid][name]["first"], down)
                    row[name + "_lead_ms"] = rec["lead"]
                    row[name + "_kind"] = rec["kind"]
            rows.append(row)
    cases = [r for r in rows if r["group"] == "lost_timely"]
    controls = [r for r in rows if r["group"] == "suppressed_FP"]
    pairs = matched_controls(cases, controls)
    numeric = ["age_ms", "ip_ka", "solo_eligible_margin", "parent_eligible_margin", *[k for k in rows[0] if k.endswith(("_pct", "_delta", "_at_parent", "_run_endpoints"))]]

    def summary(values):
        values = [x for x in values if x is not None]
        return {"n": len(values), "q25_median_q75": np.quantile(values, [.25, .5, .75]).tolist() if values else [],
                "positive": int(sum(x > 0 for x in values)), "negative": int(sum(x < 0 for x in values))}

    stats = {"lost_timely": len(cases), "suppressed_FP": len(controls), "pairs": len(pairs),
             "by_lead": dict(Counter(r["original_lead_bin_ms"] for r in cases)),
             "outcomes_by_lead": {b: dict(Counter(r["solo_kind"] for r in cases if r["original_lead_bin_ms"] == b))
                                  for b in sorted({r["original_lead_bin_ms"] for r in cases})},
             "by_quarter": dict(Counter(r["quarter"] for r in cases)),
             "wave_at_parent": {k: {"lost": summary([r[k] for r in cases]), "controls": summary([r[k] for r in controls]),
                                    "matched_difference": summary([a[k] - b[k] for a, b in pairs if a[k] is not None and b[k] is not None])}
                                for k in numeric}}
    return rows, stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--issued", type=Path, nargs="*", default=[])
    args = p.parse_args()
    rows, stats = collect(args.cache, args.issued)
    with (args.output / "lost60_and_controls.tsv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "case_summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")

"""Regrade sealed first alarms against original HDF5 and compare policies on the same shots."""
import argparse
import gzip
import json
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[4]
OLD = "old_raw"
PRIOR = "previous_drop_fixed"


def grade(first, down):
    if down is None:
        return ("FP" if first is not None else "TN"), None
    if first is None or first > down + 1e-9:
        return "MISS", None
    lead = round(1000. * (down - first), 6)
    return ("TP_timely" if lead > 30. else "TARDY"), lead


def scored(first, down, peak=None, line=None):
    kind, lead = grade(first, down)
    return {"first": first, "kind": kind, "lead": lead, "near": kind == "TP_timely" and lead <= 3000.,
            "eligible": peak, "margin": peak - line if line is not None else None}


def describe(rows, name):
    obs = [(r, r["arms"][name]) for r in rows if name in r["arms"]]
    tp, late, miss, fp, tn = [sum(a["kind"] == k for _, a in obs) for k in ("TP_timely", "TARDY", "MISS", "FP", "TN")]
    near = sum(a["near"] for _, a in obs)
    ds, ns = tp + late + miss, fp + tn
    covered = [(r, a) for r, a in obs if r["advanced"] is not None]
    eligible_auc = None
    if ds and ns and all(a["eligible"] is not None for _, a in obs):
        eligible_auc = float(roc_auc_score([r["down"] is not None for r, _ in obs], [a["eligible"] for _, a in obs]))
    matched = {}
    if ds and ns and all(a["margin"] is not None for _, a in obs):
        normals = sorted((a["margin"] for r, a in obs if r["down"] is None), reverse=True)
        for pct in (10, 15, 20):
            boundary = normals[(pct * ns - 1) // 100]
            matched[str(pct)] = {"TP": sum(a["margin"] > boundary for r, a in obs if r["down"] is not None),
                                 "FP": sum(v > boundary for v in normals)}
    return {"D": ds, "N": ns, "timely": tp, "near": near, "early": tp - near, "late": late, "miss": miss,
            "FP": fp, "TN": tn, "tpr": tp / ds if ds else None, "fpr": fp / ns if ns else None,
            "near_tpr": near / ds if ds else None, "eligible_peak_auc": eligible_auc,
            "posthoc_margin_at_strict_fpr": matched,
            "shotlist_covered": len(covered),
            "shotlist_met": sum(a["lead"] is not None and a["lead"] > r["advanced"] for r, a in covered)}


def compare(rows, reference, name):
    flips = {}
    for label in ("timely", "near", "FP"):
        gained, lost, blocks = [], [], Counter()
        for r in rows:
            if reference not in r["arms"] or name not in r["arms"]:
                continue
            a, b = r["arms"][reference], r["arms"][name]
            expected = "TP_timely" if label == "timely" else "FP"
            prev, cur = (a["near"], b["near"]) if label == "near" else (a["kind"] == expected, b["kind"] == expected)
            if cur != prev:
                (gained if cur else lost).append(r["shot"])
                blocks[r["quarter"]] += 1 if cur else -1
        diff = len(gained) - len(lost)
        p = binomtest(len(gained), len(gained) + len(lost)).pvalue if gained or lost else 1.
        flips[label] = {"gained": gained, "lost": lost, "net": diff, "net_by_quarter": [blocks[k] for k in range(4)],
                        "paired_exact_p_descriptive": p}
    return flips


def read_cohort(out, cohort, mechanism=False, each_shot=False):
    archive = WORKSPACE / "data/EAST/unified_hdf5"
    adv_map = json.loads((WORKSPACE / "shot_list/EAST/AdvancedTime_EAST.json").read_bytes())
    dev = set(json.loads((WORKSPACE / "code/zero_cold_start/artifacts/manifests.json").read_bytes())["east360"])
    all_ids = {int(p.stem) for p in archive.rglob("*.hdf5")}
    ids = sorted({"dev360": dev, "extension2593": all_ids - dev, "all2953": all_ids}[cohort])
    assert len(ids) == {"dev360": 360, "extension2593": 2593, "all2953": 2953}[cohort]
    cfg = json.loads((out / f"{cohort}_protocol.json").read_bytes())
    assert cfg["order_sha256"] == sha256(",".join(map(str, ids)).encode()).hexdigest()
    assert cfg["source_sha256"] == sha256((out / "jtext_histogram.joblib").read_bytes()).hexdigest()
    quarters = np.array_split(np.arange(len(ids)), 4)
    quarter = np.concatenate([np.full(len(ix), i) for i, ix in enumerate(quarters)])
    prev_source = {}
    prior_path = HERE.parent / "low_current_2593.json"
    if cohort == "extension2593" and prior_path.is_file():
        prev = json.loads(prior_path.read_bytes())
        prev_source = {r["shot"]: r["arms"]["first_fixed"]["first"] for r in prev["rows"]}
        assert sorted(prev_source) == ids
    with gzip.open(out / "old_raw_issued.jsonl.gz", "rt") as f:
        old = {r["shot"]: r["first"] for r in map(json.loads, f)}
    with gzip.open(out / "old_raw_scored.jsonl.gz", "rt") as f:
        old_peaks = {r["shot"]: r["eligible"] for r in map(json.loads, f)}
    assert set(old) == set(old_peaks) == all_ids
    rows = []
    last_n = {}
    next_weight_hash = sha256(np.zeros(30, dtype=np.float64).tobytes()).hexdigest()
    with ExitStack() as stack:
        def streams(stem):
            first = stack.enter_context(gzip.open(out / f"{stem}_issued.jsonl.gz", "rb"))
            second = stack.enter_context(gzip.open(out / f"{stem}_scored.jsonl.gz", "rt"))
            return first, map(json.loads, second)
        files = list(streams(cohort))
        controls = []
        if mechanism:
            controls.append(("mechanism", "raw_full"))
        if each_shot:
            controls.append(("immediate", "full"))
        for suffix, _ in controls:
            stem = f"{cohort}_{suffix}"
            assert json.loads((out / f"{stem}_protocol.json").read_bytes()) == cfg
            files.extend(streams(stem))
        for idx, (sid, raw, post, *extra) in enumerate(zip(ids, *files, strict=True)):
            receipt = json.loads(raw)
            assert receipt["rank"] == post["rank"] == idx + 1 and receipt["shot"] == post["shot"] == sid
            assert sha256(raw.rstrip(b"\n")).hexdigest() == post["pre_reveal_sha256"]
            for (_, control), other_raw, other_post in zip(controls, extra[::2], extra[1::2], strict=True):
                other = json.loads(other_raw)
                assert sha256(other_raw.rstrip(b"\n")).hexdigest() == other_post["pre_reveal_sha256"]
                assert other["shot"] == other_post["shot"] == sid and other["rank"] == other_post["rank"] == idx + 1
                assert all(post[k] == other_post[k] for k in ("down", "raw_points", "ip0_ka", "advanced_ms"))
                assert receipt["arms"][control] == other["arms"][control]
                assert post["arms"][control] == other_post["arms"][control]
                receipt["arms"].update(other["arms"])
                post["arms"].update(other_post["arms"])
            with h5py.File(archive / str(sid // 100 * 100) / f"{sid}.hdf5") as h:
                y = np.asarray(h["meta/IsDisrupt"][()]).item()
                assert y in (0, 1)
                down = float(np.asarray(h["meta/DownTime"][()]).item()) if y else None
                ip = h["data/ip"]
                start, rate = (float(np.asarray(ip.attrs[k]).item()) for k in ("StartTime", "SampleRate"))
                n = len(ip)
                ip0 = np.asarray(ip[:100], dtype=np.float32).astype(float)
                ip0 = ip0[np.isfinite(ip0)]
                ip_ka = float(np.median(np.abs(ip0)) / 1000.) if len(ip0) else None
            adv = adv_map.get(str(sid)) if down is not None else None
            assert (post["down"], post["advanced_ms"], post["raw_points"], post["ip0_ka"]) == (down, adv, n, ip_ka)
            arms = {}
            for name, a in receipt["arms"].items():
                prev_d, prev_n = last_n.get(name, (0, 0))
                assert prev_d <= a["history_d"] <= prev_d + 1 and prev_n <= a["history_n"] <= prev_n + 1
                assert 0 <= a["fit_to_rank"] <= idx and len(a["score_sha256"]) == 64
                last_n[name] = a["history_d"], a["history_n"]
                first = a["first"]
                if first is not None:
                    sample = (first - start) * rate
                    assert abs(sample - round(sample)) < 1e-5 and 5 <= round(sample) < n and round(sample) % 5 == 0
                record = scored(first, down, post["arms"][name]["eligible"], a["line"])
                assert (record["kind"], record["lead"]) == (post["arms"][name]["kind"], post["arms"][name]["lead_ms"])
                if name == "per_shot":
                    assert a["w_in_sha256"] == next_weight_hash
                    change = post["arms"][name]["update"]
                    next_weight_hash = change["w_out_sha256"]
                    assert change["norm"] <= 1. + 1e-12 and change["delta_norm"] <= .25 + 1e-12
                    direction, endpoint = change["direction"], change["endpoint"]
                    if record["kind"] == "FP":
                        assert direction == "lower" and round((first - start) * rate) == endpoint * 5
                        gap = change["score_at_pair"] - a["line"]
                        assert gap >= 0. and change["step"] == min(.25, gap + .1)
                    elif record["kind"] in ("TARDY", "MISS"):
                        if endpoint is None:
                            leads = np.round(1000. * (down - (start + np.arange(0, n, 5) / rate)), 6)
                            window = (leads > 30.) & (leads <= 125.)
                            assert direction == "no_pair" and not np.any(window[:-1] & window[1:])
                        else:
                            assert direction == "raise" and 1 <= endpoint < (n + 4) // 5
                            for row in (endpoint - 1, endpoint):
                                assert 30. < round((down - (start + 5 * row / rate)) * 1000., 6) <= 125.
                            gap = a["line"] - change["score_at_pair"]
                            assert change["step"] == min(.25, max(0., gap + .1))
                    else:
                        assert direction == "hold"
                    if direction in ("hold", "no_pair"):
                        assert change["step"] == change["delta_norm"] == 0. and a["w_in_sha256"] == next_weight_hash
                    record["update"] = direction
                    record["weights_changed"] = change["delta_norm"] > 0.
                arms[name] = record
            assert ("reset_full" in arms) == (idx >= quarters[-1][0])
            if idx == quarters[-1][0]:
                reset = receipt["arms"]["reset_full"]
                assert reset["history_n"] == reset["history_d"] == reset["normal_peaks"] == reset["fit_to_rank"] == 0
            arms[OLD] = scored(old[sid], down, old_peaks[sid])
            if prev_source:
                arms[PRIOR] = scored(prev_source[sid], down)
            rows.append({"shot": sid, "down": down, "ip": ip_ka, "advanced": adv, "quarter": int(quarter[idx]),
                         "latency_ms": post["duration_ms"], "prefix_raw": post["prefix_abs_source_z"],
                         "prefix_aligned": post["prefix_abs_aligned_z"], "arms": arms})
    return rows


def audit(out, cohort, mechanism=False, each_shot=False):
    rows = read_cohort(out, cohort, mechanism, each_shot)
    names = list(rows[-1]["arms"])
    groups = {"all": rows, **{f"Q{i + 1}": [r for r in rows if r["quarter"] == i] for i in range(4)},
              "low_current": [r for r in rows if r["ip"] is not None and r["ip"] < 350],
              "middle_current": [r for r in rows if r["ip"] is not None and 350 <= r["ip"] < 450],
              "high_current": [r for r in rows if r["ip"] is not None and r["ip"] >= 450]}
    stats = {k: {n: describe(sub, n) for n in names if any(n in r["arms"] for r in sub)} for k, sub in groups.items()}
    pairs = [(OLD, "raw_source"), ("raw_source", "aligned_source"), ("aligned_source", "intra"),
             ("intra", "normal_history"), ("normal_history", "full"), ("intra", "full"),
             ("experience", "full"), ("raw_full", "full"), ("reset_full", "full")]
    if PRIOR in names:
        pairs.append((PRIOR, "full"))
    if mechanism:
        pairs.extend([("old_full", "raw_full"), ("full", "selective_full"), ("raw_full", "selective_full")])
    if each_shot:
        pairs.append(("full", "per_shot"))
    flips = {f"{x}_to_{y}": compare(rows, x, y) for x, y in pairs}
    coords = {k: np.nanmedian(np.array([r[k] for r in rows], dtype=float), axis=0).tolist()
              for k in ("prefix_raw", "prefix_aligned")}
    result = {"cohort": cohort, "scores": stats, "paired": flips, "median_prefix_location_distance": coords}
    if each_shot:
        result["immediate_updates"] = {}
        for group, sub in groups.items():
            issued = [r["arms"]["per_shot"] for r in sub]
            counts = Counter(a["update"] for a in issued)
            counts["weights_changed"] = sum(a["weights_changed"] for a in issued)
            counts["different_first_from_full"] = sum(r["arms"]["full"]["first"] != r["arms"]["per_shot"]["first"] for r in sub)
            result["immediate_updates"][group] = dict(counts)
    (out / f"{cohort}_results.json").write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(cohort, {k: (v["timely"], v["near"], v["FP"]) for k, v in stats["all"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", choices=("dev360", "extension2593", "all2953"))
    p.add_argument("--output", type=Path, default=HERE)
    p.add_argument("--mechanism", action="store_true")
    p.add_argument("--each-shot", action="store_true")
    args = p.parse_args()
    audit(args.output, args.cohort, args.mechanism, args.each_shot)

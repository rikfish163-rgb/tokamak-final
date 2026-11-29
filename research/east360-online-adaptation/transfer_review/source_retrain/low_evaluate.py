"""Independently regrade the routed alarms, their inherited state and the true low-current denominators."""
import argparse
import gzip
import json
from collections import Counter, deque
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import h5py
import joblib
import numpy as np
from evaluate import compare, describe, scored
from low_band import AUXILIARY, FOLLOWUP, ISOLATED, VARIANTS, context_weights
from model import CHANNELS, ROOT, coordinates, cutoff, data, prefix, quantiles
from replay import ids_for
from scipy.stats import binomtest

PARENT = "per_shot"


def matched_offsets(rows, name):
    """Keep early issued parent alarms fixed. Move only the specialist's post-routing line."""
    normals = sorted((r["post_margin"][name] for r in rows if r["down"] is None and not r["locked"]), reverse=True)
    free_d = [r["post_margin"][name] for r in rows if r["down"] is not None and not r["locked"]]
    fixed_fp = sum(r["down"] is None and r["locked"] for r in rows)
    fixed_tp = sum(r["down"] is not None and r["locked"] and r["arms"][name]["kind"] == "TP_timely" for r in rows)
    ans = {}
    for pct in (10, 15, 20):
        limit = (pct * (len(normals) + fixed_fp) - 1) // 100
        room = limit - fixed_fp
        if 0 <= room < len(normals):
            boundary = normals[room]
            ans[str(pct)] = {"FP": fixed_fp + sum(v > boundary for v in normals),
                             "timely": fixed_tp + sum(v > boundary for v in free_d)}
    return ans


def audit(cohort, out, archive=ROOT, hard_negatives=False, isolated=False):
    ids = ids_for(cohort)
    assert list(ids) == sorted(set(ids))
    stem = cohort + ("_low_solo" if isolated else "_low_mined" if hard_negatives else "_low")
    variants = ISOLATED if isolated else FOLLOWUP if hard_negatives else VARIANTS
    cfg = json.loads((out / f"{stem}_protocol.json").read_bytes())
    bundle_file = archive / "jtext_histogram.joblib"
    assert cfg["order_sha256"] == sha256(",".join(map(str, ids)).encode()).hexdigest()
    assert cfg["source_sha256"] == sha256(bundle_file.read_bytes()).hexdigest()
    names = cfg["variants"]
    assert names == list(variants)
    bundle = joblib.load(bundle_file)
    source = bundle["coordinates"]
    ref = np.asarray(bundle["peaks"]["relative"])
    prior = ref - cutoff(ref)
    low_prefixes = deque(maxlen=128)
    aux_prefixes = deque(maxlen=128)
    contexts = deque(maxlen=128)
    normal = {name: deque(maxlen=128) for name in names}
    w_next = {}
    first_fit = {}
    changes = {name: Counter() for name in names}
    quarters = np.concatenate([np.full(len(ix), i) for i, ix in enumerate(np.array_split(np.arange(len(ids)), 4))])
    adv = data.read_advanced_time("EAST")
    rows, n_low = [], 0
    with ExitStack() as stack:
        def stream(path):
            return stack.enter_context(gzip.open(path, "rb"))
        issued = stream(out / f"{stem}_issued.jsonl.gz")
        ledger = stream(out / f"{stem}_scored.jsonl.gz")
        old = stream(archive / f"{cohort}_immediate_issued.jsonl.gz")
        old_out = stream(archive / f"{cohort}_immediate_scored.jsonl.gz")
        controls = [stream(out / f"{cohort}_low_{part}.jsonl.gz") for part in ("issued", "scored")] if variants is not VARIANTS else []
        for rank, (sid, raw, post_raw, parent_raw, parent_out, *previous) in enumerate(
                zip(ids, issued, ledger, old, old_out, *controls, strict=True), 1):
            before, after, parent, original = map(json.loads, (raw, post_raw, parent_raw, parent_out))
            assert all((m["rank"], m["shot"]) == (rank, sid) for m in (before, after, parent, original))
            assert sha256(raw.rstrip(b"\n")).hexdigest() == after["pre_reveal_sha256"]
            assert sha256(parent_raw.rstrip(b"\n")).hexdigest() == original["pre_reveal_sha256"]
            assert before["arms"] == parent["arms"] and after["arms"] == original["arms"]
            if previous:
                prior_receipt, prior_out = map(json.loads, previous)
                assert sha256(previous[0].rstrip(b"\n")).hexdigest() == prior_out["pre_reveal_sha256"]
                assert prior_receipt["shot"] == prior_out["shot"] == sid
                for a, b in ((before["low_current"]["arms"], prior_receipt["low_current"]["arms"]),
                             (after["low_current"], prior_out["low_current"])):
                    assert a.get("extra_15") == b.get("extra_15")
            with h5py.File(data.ROOT / "data/EAST/unified_hdf5" / str(sid // 100 * 100) / f"{sid}.hdf5") as h:
                flag = np.asarray(h["meta/IsDisrupt"][()]).item()
                assert flag in (0, 1)
                down = float(np.asarray(h["meta/DownTime"][()]).item()) if flag else None
                ip = h["data/ip"]
                n = len(ip)
                start, rate = [float(np.asarray(ip.attrs[k]).item()) for k in ("StartTime", "SampleRate")]
                prefix_ip = np.array(ip[:100], dtype=np.float32).astype(float)
                valid_ip = prefix_ip[np.isfinite(prefix_ip)]
                current = float(np.median(np.abs(valid_ip)) / 1000.) if n >= 100 and len(valid_ip) else None
                low = current is not None and current < 350.
                if low:
                    p = np.column_stack([np.array(h["data"][k][:100], dtype=np.float32) for k in CHANNELS]).astype(float)
                    p[~np.isfinite(p)] = np.nan
                    low_prefixes.append(prefix(p))
                    if variants is not VARIANTS:
                        aux = np.column_stack([np.array(h["data"][k][:100], dtype=np.float32) for k in AUXILIARY]).astype(float)
                        aux[~np.isfinite(aux)] = np.nan
                        bt = aux[:, AUXILIARY.index("Bt")]
                        bt[(np.abs(bt) <= .5) | (np.abs(bt) >= 5.)] = np.nan
                        ciii = aux[:, AUXILIARY.index("CIII")]
                        ciii[np.isclose(ciii, -10., atol=.01, rtol=0.)] = np.nan
                        for k in ("dx_a", "dy_a"):
                            col = aux[:, AUXILIARY.index(k)]
                            col[np.abs(col) > 1000.] = np.nan
                        aux_prefixes.append(prefix(aux))
                        if isolated:
                            context = quantiles(np.column_stack((p[:, [0, 1, 4, 5]], aux[:, [0, 3, 4, 5]])), .5)
            b = before["low_current"]
            assert after["down"] == down and b["low"] == low and b["ip0_ka"] == current
            assert b["previous_low"] == n_low and n > 105
            assert abs(b["gate_time"] - (start + 100 / rate)) < 1e-10
            parent_first = parent["arms"][PARENT]["first"]
            locked = parent_first is not None and parent_first < b["gate_time"]
            assert b["before_gate_first"] == (parent_first if locked else None)
            parent_score = scored(parent_first, down)
            arms = {PARENT: parent_score}
            margins = {}
            post = after["low_current"]
            if not low:
                assert not b["arms"] and not post
                arms.update(dict.fromkeys(names, parent_score))
            else:
                assert b["coordinate_sha256"] == sha256(coordinates(low_prefixes, source).tobytes()).hexdigest()
                if variants is not VARIANTS:
                    fallback = np.ones((3, len(AUXILIARY)))
                    fallback[0] = 0.
                    assert b["aux_coordinate_sha256"] == sha256(coordinates(aux_prefixes, fallback).tobytes()).hexdigest()
                    if isolated:
                        assert b["context_sha256"] == sha256(context.tobytes()).hexdigest()
                assert list(b["arms"]) == list(post) == names
                for name, v in variants.items():
                    a, obs = b["arms"][name], post[name]
                    normal_count, fp_count = len(normal[name]), sum(fp for _, fp in normal[name])
                    prob = float(np.clip(v.alpha + (v.alpha * normal_count - fp_count) / 32., .02, .25))
                    assert (a["alpha"], a["prior_normals"], a["prior_fp"]) == (prob, normal_count, fp_count)
                    weights = context_weights(contexts, context) if v.contextual else None
                    assert a["line"] == cutoff(prior, [pk for pk, _ in normal[name]], prob, normal_weights=weights)
                    assert a["training_shots"] == (0 if v.view == "parent" else n_low)
                    assert 0 <= a["fit_to_rank"] < rank
                    if a["fit_to_rank"]:
                        first_fit.setdefault(name, {"first_use_rank": rank, "low_rank": n_low + 1, "shot": sid})
                    candidate = a["post_first"]
                    if candidate is not None:
                        sample = (candidate - start) * rate
                        assert abs(sample - round(sample)) < 1e-5 and 105 <= round(sample) < n and round(sample) % 5 == 0
                    assert a["first"] == (parent_first if locked else candidate)
                    rec = scored(a["first"], down)
                    assert (rec["kind"], rec["lead"]) == (obs["kind"], obs["lead_ms"])
                    arms[name] = rec
                    margins[name] = obs["eligible"] - a["line"]
                    if down is None:
                        assert obs["eligible"] == a["peak"]
                        normal[name].append((a["peak"], int(rec["kind"] == "FP")))
                    if v.correct:
                        update = obs["update"]
                        if name not in w_next:
                            dim = {"band": 30, "global": 30, "shape": 58, "extra": 106, "levels": 154}[v.view]
                            w_next[name] = sha256(np.zeros(dim).tobytes()).hexdigest()
                        assert a["w_in_sha256"] == w_next[name]
                        dr = update["direction"]
                        if locked:
                            assert dr == "before_gate"
                        elif rec["kind"] == "FP":
                            assert dr == "lower" and round((candidate - start) * rate) == 100 + update["endpoint"] * 5
                        elif rec["kind"] in ("TARDY", "MISS"):
                            leads = np.round((down - (start + np.arange(100, n, 5) / rate)) * 1000, 6)
                            ok = (leads > 30.) & (leads <= 125.)
                            if np.any(ok[1:] & ok[:-1]):
                                i = update["endpoint"]
                                assert dr == "raise" and i >= 1 and ok[i] and ok[i - 1]
                            else:
                                assert dr == "no_pair"
                        else:
                            assert dr == "hold"
                        if dr in ("hold", "before_gate", "no_pair"):
                            assert update["w_out_sha256"] == w_next[name]
                        else:
                            assert update["norm"] <= 1. + 1e-12 and update["step"] <= .25
                        w_next[name] = update["w_out_sha256"]
                        changes[name][dr] += 1
                n_low += 1
                if isolated and down is None:
                    contexts.append(context)
            rows.append({"shot": sid, "down": down, "low": low, "locked": locked, "quarter": int(quarters[rank - 1]),
                         "advanced": adv.get(sid) if down is not None else None, "arms": arms, "post_margin": margins})
    low = [r for r in rows if r["low"]]
    groups = {"all": rows, "low": low, "other": [r for r in rows if not r["low"]],
              **{f"low_Q{i + 1}": [r for r in low if r["quarter"] == i] for i in range(4)}}
    stats = {group: {name: describe(sub, name) for name in [PARENT, *names]} for group, sub in groups.items()}
    flips = {name: compare(low, PARENT, name) for name in names}
    targets = {}
    for name in names:
        s = stats["low"][name]
        retained = stats["low"][PARENT]["timely"] - len(flips[name]["timely"]["lost"])
        ci = binomtest(s["FP"], s["N"]).proportion_ci(method="wilson")
        targets[name] = {"retained_parent_timely": retained, "fpr_95_wilson": [ci.low, ci.high],
                         "no_net_timely_loss": s["timely"] >= stats["low"][PARENT]["timely"],
                         "strict_low_fpr": 100 * s["FP"] < 15 * s["N"],
                         "strict_total_fpr": 100 * stats["all"][name]["FP"] < 15 * stats["all"][name]["N"]}
    res = {"cohort": cohort, "scores": stats, "paired_low": flips, "target_checks": targets,
           "starts_before_gate": dict(Counter(r["arms"][PARENT]["kind"] for r in low if r["locked"])),
           "past_low_updates": changes, "first_fit": first_fit, "source_sha256": cfg["source_sha256"],
           "order_sha256": cfg["order_sha256"], "posthoc_low_post_gate": {n: matched_offsets(low, n) for n in names}}
    (out / f"{stem}_results.json").write_text(json.dumps(res, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(cohort, {n: (s["timely"], s["near"], s["FP"]) for n, s in stats["low"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", choices=("dev360", "extension2593", "all2953"))
    p.add_argument("--output", type=Path, default=ROOT / "low_current")
    extra = p.add_mutually_exclusive_group()
    extra.add_argument("--hard-negatives", action="store_true")
    extra.add_argument("--isolated", action="store_true")
    args = p.parse_args()
    audit(args.cohort, args.output, hard_negatives=args.hard_negatives, isolated=args.isolated)

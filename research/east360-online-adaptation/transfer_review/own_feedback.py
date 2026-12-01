"""Chronological EAST replay. Each policy releases, predicts, and learns from its own first alarms."""
import argparse
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from error_profiles import choose_band, current_bands, current_evidence, first_time
from external_prefix5 import ORDER, multifeature_summary, paired_flips
from shot_memory import ARM, contract, digest, pack
from temporal_verify import grade

from zero_cold_start import backbone, data, engine, experiments

ROOT = Path(__file__).resolve().parent
ARMS = ("parent", "common", "voltage", "lagged_voltage")


def state_hash(state):
    return sha256(json.dumps(pack(state), sort_keys=True, allow_nan=False).encode()).hexdigest()


def release(rows, name):
    """Fit a drop cutoff on remaining historical FP allowance; compare bands on this arm's clocks."""
    normal = [r for r in rows if not r["disruptive"]]
    fp = sum(r["arms"][name]["kind"] == "FP" for r in normal)
    room = (len(normal) - 1) // 5 - fp
    policy = {"band": "parent", "cut": None, "past_shots": len(rows), "normal": len(normal),
              "actual_fp": fp, "room": room}
    if name == "parent" or not rows:
        return policy
    if room >= 0:
        peaks = [r["drop_peak"] if r["drop_peak"] is not None else -np.inf
                 for r in normal if r["arms"][name]["kind"] == "TN"]
        policy["cut"] = float(np.nextafter(sorted(peaks, reverse=True)[room], np.inf))
    past = pd.DataFrame([
        (r["down"], r["ip_band_kA"], r["arms"][name]["network_first"],
         r["arms"][name]["voltage_candidate_first"]) for r in rows
    ], columns=["down_s", "ip_band_kA", "first_s", "voltage_first_s"])
    policy["band"] = choose_band(past)
    return policy


def issued_prediction(base, extra, cfg):
    """Encode a threshold-independent OR for both the actual first and every multiplier counterfactual."""
    if not extra.any():
        return base
    assert not extra[(base.times - base.times[0]) * 1000 < cfg.ref_ms].any()
    effective = np.where(extra, 1., base.risk_curve)
    effective.flags.writeable = False
    index = engine._persistence(effective, base.threshold_curve, base.times, cfg)
    assert index is not None
    return replace(base, risk_curve=effective, alarm=True, alarm_idx=index,
                   alarm_time=float(base.times[index]), max_risk=float(effective.max()))


def infer(shot, signals, net, state, cfg, center, scale, name, band, release_info, fraction, masks):
    t, x, mask = (signals[k] for k in ("times", "values", "available"))
    before = state_hash(state)
    base = engine.run_shot_causal(shot, t, x, mask, lambda v, a: backbone.predict_shot_proba(net, v, a),
                                  state, cfg, center, scale)
    cut = release_info["cut"]
    drops = fraction >= (cut if cut is not None else np.inf)
    voltage = drops & masks["voltage"]
    enabled = name != "parent" and band == release_info["band"] and cut is not None
    extra = drops & masks[name] if enabled else np.zeros(len(t), bool)
    issued = issued_prediction(base, extra, cfg)
    net_hits = base.risk_curve >= base.threshold_curve
    first = first_time(t, net_hits | extra)
    assert first == issued.alarm_time and state_hash(state) == before
    receipt = {
        "network_first": base.alarm_time, "extra_first": first_time(t, extra), "first": first,
        "voltage_candidate_first": first_time(t, net_hits | voltage),
        "extra_points": int(extra.sum()), "enabled": enabled, "before_state_sha256": before,
        "network_seal": sha256(t.tobytes() + base.risk_curve.tobytes() + base.threshold_curve.tobytes()).hexdigest(),
        "issued_seal": sha256(t.tobytes() + issued.risk_curve.tobytes() + base.threshold_curve.tobytes()).hexdigest(),
        "aligned_sha256": sha256(base.aligned_features.tobytes()).hexdigest(),
    }
    return issued, base.risk_curve, receipt


def replay(names, traces=None):
    torch.manual_seed(133)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ids = data._east360()
    assert sha256(",".join(map(str, ids)).encode()).hexdigest() == ORDER
    net, checkpoint = backbone.load_source_model()
    cfg = experiments.locked_configs(float(checkpoint["val_threshold_fpr5"]))[ARM]
    provenance = contract(cfg)
    assert provenance["source_sha256"] == "45b17a4d56b710c8ba349af53778c175a46112776ed1525dcd508953bb1d51e7"
    assert (cfg.hold_ms, cfg.ref_ms, cfg.min_lead_ms) == (1, 100, 30.) and cfg.tau_max < 1
    center, scale = experiments.source_coords(checkpoint, cfg.align_mode)
    states = {name: engine.InterShotState.from_source(center, scale, cfg) for name in names}
    advanced = data.read_advanced_time("EAST")
    rows, blocks = [], []
    for rank, shot in enumerate(ids, 1):
        if (rank - 1) % 90 == 0:
            policies = {name: release(rows, name) for name in names}
            blocks.append({"from_rank": rank, "policies": policies})
        signals = data.read_signals("EAST", shot)
        t, x, mask = (signals[k] for k in ("times", "values", "available"))
        assert signals["rate"] == 1000.
        initial = np.abs(x[:100, 9][mask[:100, 9]].astype(float))
        ip = float(np.median(initial) / 1000.) if len(initial) else None
        band = str(current_bands([ip])[0]) if ip is not None else None
        fraction, masks = current_evidence(x, mask)
        peak = float(fraction.max())
        decisions, receipts, curves = {}, {}, {"t": t}
        for name in names:
            assert states[name].shots_seen == rank - 1
            pred, risk, receipt = infer(shot, signals, net, states[name], cfg, center, scale, name,
                                        band, policies[name], fraction, masks)
            decisions[name], receipts[name] = pred, receipt
            if traces is not None:
                curves[f"{name}_risk"], curves[f"{name}_line"] = risk, pred.threshold_curve
        sealed = json.dumps(receipts, ensure_ascii=True, allow_nan=False, sort_keys=True)
        if traces is not None:
            np.savez(traces / f"{shot}.npz", **curves, receipt=np.array(sealed))
        # No current HDF5 outcome is opened before all branch clocks and curve hashes are sealed.
        disruptive, down = data.read_outcome("EAST", shot)
        for name, pred in decisions.items():
            record = engine.reflect_and_update(pred, x, mask, disruptive, down, states[name], cfg, center, scale)
            assert record.outcome == grade(receipts[name]["first"], down)
            receipts[name].update({
                "kind": record.outcome, "lead_ms": record.lead_ms, "cause": record.root_cause,
                "critical_multiplier": record.counterfactual_multiplier, "multiplier_applied": record.applied,
                "m_in": record.before["multiplier"], "m_out": record.after["multiplier"],
                "consecutive_fp": states[name].consecutive_fp, "consecutive_fn": states[name].consecutive_fn,
                "after_state_sha256": state_hash(states[name]),
            })
        rows.append({
            "rank": rank, "shot": shot, "ip0_kA": ip, "ip_band_kA": band,
            "drop_peak": peak if np.isfinite(peak) else None, "disruptive": disruptive, "down": down,
            "advanced_ms": advanced.get(shot) if disruptive else None,
            "pre_reveal_sha256": sha256(sealed.encode()).hexdigest(), "arms": receipts,
        })
        if rank % 90 == 0:
            counts = {name: multifeature_summary(rows[-90:], name) for name in names}
            blocks[-1]["scores"] = counts
            print(f"{rank}/360 verified: " + str({n: (c["TP_timely"], c["near"], c["FP"])
                                                   for n, c in counts.items()}), flush=True)
    return {
        "source": provenance, "order_sha256": ORDER, "arms": list(names),
        "code_sha256": {f: digest(ROOT / f) for f in ("own_feedback.py", "error_profiles.py")},
        "overall": {n: multifeature_summary(rows, n) for n in names}, "blocks": blocks,
        "flips_from_parent": {n: paired_flips(rows, "parent", n) for n in names if n != "parent" and "parent" in names},
        "final_states": {n: pack(states[n]) for n in names}, "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, help="Run one isolated policy from the source initialization")
    parser.add_argument("--traces", type=Path, help="Existing empty private directory for pre-outcome traces")
    args = parser.parse_args()
    if args.traces is not None and (not args.traces.is_dir() or any(args.traces.iterdir())):
        parser.error("--traces requires an empty directory")
    result = replay((args.arm,) if args.arm else ARMS, args.traces)
    contents = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    if args.out.exists():
        assert args.out.read_text() == contents, "refuse to replace different evidence"
    else:
        tmp = args.out.with_suffix(".pending")
        tmp.write_text(contents)
        tmp.replace(args.out)
    for name, metrics in result["overall"].items():
        print(name, metrics)


if __name__ == "__main__":
    main()

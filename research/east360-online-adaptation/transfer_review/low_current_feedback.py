"""Chronological, paired EAST replays of low-current drop-threshold feedback."""
import argparse
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from error_profiles import current_bands, current_evidence, first_time
from external_prefix5 import ORDER, multifeature_summary, paired_flips
from own_feedback import issued_prediction, release, state_hash
from shot_memory import ARM, contract, digest, pack
from temporal_verify import grade

from zero_cold_start import backbone, data, engine, experiments

ROOT = Path(__file__).resolve().parent
LOW = "<350"
EXTENSION_ORDER = "8df1b3c89b9dd6d5ea7e13185355496583308ca95759f4ebf209a0f5931400a6"
DEVELOPMENT_CUT = 0.014145093498777054  # first deployed cut of blend_half_fixed on the 360 shots


@dataclass(frozen=True)
class Rule:
    update: str
    seed: str = "local_q90"
    from_first: bool = False
    local_weight: float = 1.
    omit_quiet: int | None = None


class PastLowShot(NamedTuple):
    disruptive: bool
    network_alarm: bool
    network_timely: bool
    network_early: bool
    peak: float
    timely_peak: float
    early_peak: float


RULES = {m: Rule(m) for m in ("fixed", "half", "full", "fp_fast", "fp_floor",
                                "preserve", "cost1", "cost2")}
RULES.update({f"inherited_{m}": Rule(m, "control") for m in ("fixed", "half", "preserve")})
for method in ("bounded", "background"):
    RULES[method] = Rule(method)
for method in ("half", "preserve", "bounded", "background", "fixed", "fp_floor"):
    RULES[f"onepct_{method}"] = Rule(method, "one_percent")
    RULES[f"early_{method}"] = Rule(method, "one_percent", True)
for method in ("fixed", "bounded", "background"):
    RULES[f"quiet_{method}"] = Rule(method, "quiet_budget")
for label, weight in (("third", 1 / 3), ("half", .5), ("twothirds", 2 / 3)):
    for method in ("fixed", "background_half", "background"):
        RULES[f"blend_{label}_{method}"] = Rule(method, "quiet_budget", local_weight=weight)
for index in range(6):
    RULES[f"omit_quiet_{index + 1}"] = Rule("background_half", "quiet_budget", local_weight=.5,
                                           omit_quiet=index)

EXTENSION_RULES = {
    "fixed": Rule("fixed", "development_360"),
    "feedback": Rule("background_half", "development_360"),
    "first_fixed": Rule("fixed", "development_360", from_first=True),
    "first_feedback": Rule("background_half", "development_360", from_first=True),
}


def cohort(extension):
    development = data._east360()
    assert sha256(",".join(map(str, development)).encode()).hexdigest() == ORDER
    if not extension:
        return development, ORDER
    paths = (data.ROOT / "data/EAST/unified_hdf5").rglob("*.hdf5")
    all_shots = [int(p.stem) for p in paths]
    assert len(all_shots) == len(set(all_shots)) == 2953 and set(development) <= set(all_shots)
    ids = sorted(set(all_shots).difference(development))
    order = sha256(",".join(map(str, ids)).encode()).hexdigest()
    assert len(ids) == 2593 and order == EXTENSION_ORDER
    return ids, order


def quiet_peaks(history):
    return [s.peak for s in history if not s.disruptive and not s.network_alarm and s.peak > 0.]


def initial_cut(rule, normal_peaks, control_cut, history):
    if rule.seed == "control":
        return control_cut
    if rule.seed == "one_percent":
        return .01
    if rule.seed == "quiet_budget":
        quiet = quiet_peaks(history)
        if rule.omit_quiet is not None:
            if not 0 <= rule.omit_quiet < len(quiet):
                raise ValueError("requested calibration observation is absent")
            quiet.pop(rule.omit_quiet)
        if not quiet:
            return None
        quiet.sort(reverse=True)
        local = float(np.nextafter(quiet[(len(quiet) - 1) // 5], np.inf))
        if rule.local_weight == 1.:
            return local
        return float(.01 * (local / .01) ** rule.local_weight)
    if normal_peaks:
        return float(np.quantile(normal_peaks, .9, method="higher"))
    return None


def positive_peak(fraction, available):
    peaks = fraction[available & (fraction > 0)]
    return float(peaks.max()) if len(peaks) else 0.


def historical_cut(method, cut, direction, history):
    """Only past endpoints can change a shot's timely, near or FP classification."""
    disrupt, network_alarm, network_timely, network_early, whole, timely, early = np.asarray(history).T
    bounds = np.unique(np.concatenate((whole, timely, early)))
    bounds = bounds[bounds > 0]
    candidates = np.unique(np.r_[cut, bounds, np.nextafter(bounds, np.inf)])
    candidates = candidates[candidates >= cut] if direction == "up" else candidates[candidates <= cut]
    lines = candidates[:, None]
    tp = (disrupt == 1) & ((network_timely == 1) | (timely >= lines))
    near = tp & (network_early == 0) & (early < lines)
    fp = ((disrupt == 0) & ((network_alarm == 1) | (whole >= lines))).sum(axis=1)
    now = int(np.flatnonzero(candidates == cut)[0])
    allowed = np.ones(len(candidates), bool)
    if method == "preserve":
        allowed = ~((tp[now] & ~tp) | (near[now] & ~near)).any(axis=1)
        cost = fp
    else:
        cost = int(method[-1]) * fp - tp.sum(axis=1)
    distance = np.abs(np.log(candidates / cut))
    order = np.lexsort((distance, fp, -tp.sum(axis=1), -near.sum(axis=1), cost))
    return float(candidates[next(i for i in order if allowed[i])])


def correct(method, cut, floor, record, history, cfg):
    """Apply feedback once, after an enabled low-current shot has ended."""
    whole, timely = history[-1].peak, history[-1].timely_peak
    if record["kind"] == "FP" and record["network_first"] is None:
        assert record["extra_first"] is not None and whole >= cut
        direction, target = "up", float(np.nextafter(whole, np.inf))
    elif record["kind"] in ("MISS", "TARDY") and 0 < timely < cut:
        direction, target = "down", timely
    else:
        return cut, floor, None
    if method == "fixed":
        return cut, floor, None
    if method in ("preserve", "cost1", "cost2"):
        return historical_cut(method, cut, direction, history), floor, direction
    if method == "bounded":
        step = np.clip(.5 * np.log(target / cut), -cfg.max_log_mult_step * cfg.fn_weight,
                       cfg.max_log_mult_step * cfg.fp_weight)
        return float(cut * np.exp(step)), floor, direction
    if method in ("background", "background_half"):
        if direction == "up" and method == "background":
            return target, floor, direction
        if direction == "down":
            quiet = quiet_peaks(history[:-1])
            if not quiet or 5 * sum(p >= target for p in quiet) >= len(quiet):
                return cut, floor, direction
        return float(cut * np.exp(.5 * np.log(target / cut))), floor, direction
    if method == "fp_floor" and direction == "up":
        floor = max(floor, target)
    gain = {"half": .5, "full": 1., "fp_fast": 1. if direction == "up" else .25,
            "fp_floor": 1. if direction == "up" else .5}[method]
    updated = target if gain == 1. else cut * np.exp(gain * np.log(target / cut))
    return max(floor, float(updated)), floor, direction


def replay(methods, witness=None, *, extension=False):
    rules = EXTENSION_RULES if extension else {name: RULES[name] for name in methods}
    methods = list(rules)
    names = ("common", *methods)
    torch.manual_seed(133)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, checkpoint = backbone.load_source_model()
    cfg = experiments.locked_configs(float(checkpoint["val_threshold_fpr5"]))[ARM]
    provenance = contract(cfg)
    assert provenance["source_sha256"] == "45b17a4d56b710c8ba349af53778c175a46112776ed1525dcd508953bb1d51e7"
    assert (cfg.hold_ms, cfg.min_lead_ms) == (1, 30.) and cfg.tau_max < 1
    center, scale = experiments.source_coords(checkpoint, cfg.align_mode)
    states = {n: engine.InterShotState.from_source(center, scale, cfg) for n in names}
    cuts = dict.fromkeys(methods, DEVELOPMENT_CUT if extension else None)
    floors = dict.fromkeys(methods, 0.)
    histories = {n: [] for n in methods}
    rows, blocks, normal_peaks = [], [], []
    ids, order = cohort(extension)
    advanced = data.read_advanced_time("EAST")
    scores = {}

    def score(values, available):
        # Reuse a forward pass only within this shot, for identical aligned input and mask.
        key = sha256(values.tobytes() + available.tobytes()).hexdigest()
        if key not in scores:
            scores[key] = backbone.predict_shot_proba(model, values, available)
        return scores[key]

    for rank, shot in enumerate(ids, 1):
        if (rank - 1) % 90 == 0:
            control = release(rows, "common")
            blocks.append({"from_rank": rank, "control_policy": control})
        signals = data.read_signals("EAST", shot)
        t, x, mask = (signals[k] for k in ("times", "values", "available"))
        # The HDF5 reader validates the 1 kHz acquisition tolerance and supplies the measured clock.
        ip = np.abs(x[:100, 9][mask[:100, 9]].astype(float))
        band = str(current_bands([float(np.median(ip)) / 1000])[0]) if len(ip) else None
        fraction, masks = current_evidence(x, mask)
        low, valid = band == LOW, masks["common"]
        eligible = positive_peak(fraction, valid) if low else None
        control_enabled = control["band"] == band and control["cut"] is not None
        scores.clear()
        bases, decisions, arms = {}, {}, {}
        for name in names:
            state = states[name]
            assert state.shots_seen == rank - 1
            before = state_hash(state)
            if before not in bases:
                bases[before] = engine.run_shot_causal(shot, t, x, mask, score, state, cfg, center, scale)
            base = bases[before]
            if name == "common":
                enabled, cut = control_enabled, control["cut"]
            else:
                rule = rules[name]
                scheduled = low and (rule.from_first or control_enabled)
                if scheduled and cuts[name] is None:
                    cuts[name] = initial_cut(rule, normal_peaks, control["cut"], histories[name])
                cut = cuts[name]
                enabled = scheduled and cut is not None
            hits = valid & (fraction >= cut) if enabled else np.zeros(len(t), bool)
            issued = issued_prediction(base, hits, cfg)
            net_hits = base.risk_curve >= base.threshold_curve
            assert issued.alarm_time == first_time(t, net_hits | hits)
            decisions[name] = issued
            arms[name] = {
                "enabled": enabled, "cut": cut, "network_first": base.alarm_time,
                "extra_first": first_time(t, hits), "first": issued.alarm_time,
                "m_in": state.multiplier, "before": before,
                "line_sha256": sha256(base.threshold_curve.tobytes()).hexdigest(),
                "risk_sha256": sha256(base.risk_curve.tobytes()).hexdigest(),
            }
            if name == "common":
                voltage = masks["voltage"] & (fraction >= (cut if cut is not None else np.inf))
                arms[name]["voltage_candidate_first"] = first_time(t, net_hits | voltage)
        receipt = json.dumps({"shot": shot, "arms": arms}, allow_nan=False, sort_keys=True)
        if witness is not None:
            witness.write(receipt + "\n")
            witness.flush()
        disruptive, down = data.read_outcome("EAST", shot)
        timely = early = 0.
        if low and disruptive:
            lead = np.round((down - t) * 1000, 6)
            timely = positive_peak(fraction, valid & (lead > 30.))
            early = positive_peak(fraction, valid & (lead > 3000.))
        for name, pred in decisions.items():
            a = arms[name]
            feedback = engine.reflect_and_update(pred, x, mask, disruptive, down, states[name], cfg, center, scale)
            assert feedback.outcome == grade(a["first"], down)
            a.update(kind=feedback.outcome, lead_ms=feedback.lead_ms, m_out=states[name].multiplier,
                     after=state_hash(states[name]))
            if name == "common":
                continue
            if low:
                net = a["network_first"]
                net_lead = round((down - net) * 1000, 6) if disruptive and net is not None else -np.inf
                histories[name].append(PastLowShot(disruptive, net is not None, net_lead > 30.,
                                                   net_lead > 3000., eligible, timely, early))
            reason = None
            if a["enabled"]:
                cuts[name], floors[name], reason = correct(rules[name].update, cuts[name], floors[name],
                                                          a, histories[name], cfg)
            a.update(next_cut=cuts[name], error_direction=reason)
        if low and not disruptive and eligible > 0:
            normal_peaks.append(eligible)
        peak = float(fraction.max())
        rows.append({"shot": shot, "rank": rank, "ip_band_kA": band, "disruptive": disruptive,
                     "down": down, "advanced_ms": advanced.get(shot) if disruptive else None,
                     "drop_peak": peak if np.isfinite(peak) else None, "eligible_peak": eligible,
                     "timely_peak": timely if low and disruptive else None,
                     "early_peak": early if low and disruptive else None,
                     "pre_reveal_sha256": sha256(receipt.encode()).hexdigest(), "arms": arms})
        if rank % 90 == 0 or rank == len(ids):
            this_block = rows[blocks[-1]["from_rank"] - 1:]
            blocks[-1]["scores"] = {n: multifeature_summary(this_block, n) for n in names}
            print(f"{rank}/{len(ids)} complete", flush=True)
    low_rows = [r for r in rows if r["ip_band_kA"] == LOW]
    common_scope = [r for r in low_rows if r["arms"]["common"]["enabled"]]
    scopes = {"all": rows, "low": low_rows, "control_active_low": common_scope}
    result = {"order_sha256": order, "source": provenance,
            "code_sha256": {f: digest(ROOT / f) for f in ("low_current_feedback.py", "own_feedback.py", "error_profiles.py")},
            "rules": {n: vars(rules[n]) for n in methods},
            "scores": {k: {n: multifeature_summary(v, n) for n in names} for k, v in scopes.items()},
            "flips_from_common": {n: paired_flips(rows, "common", n) for n in methods},
            "blocks": blocks, "final_states": {n: pack(s) for n, s in states.items()}, "rows": rows}
    if extension:
        result["development_cut"] = DEVELOPMENT_CUT
        result["paired_fixed_to_feedback"] = {
            name: paired_flips(rows, fixed, name)
            for fixed, name in (("fixed", "feedback"), ("first_fixed", "first_feedback"))
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only", nargs="+", choices=RULES, help="Development rules on the original 360 shots")
    group.add_argument("--extension", action="store_true", help="Locked fixed/feedback pairs on the 2593-shot complement")
    parser.add_argument("--witness", type=Path, help="New private JSONL for receipts sealed before HDF5 outcome")
    args = parser.parse_args()
    if args.only and len(set(args.only)) != len(args.only):
        parser.error("each method must appear once")
    if args.extension and not args.witness:
        parser.error("--extension requires --witness for the pre-outcome receipts")
    if args.witness:
        with args.witness.open("x") as stream:
            result = replay(args.only or RULES, stream, extension=args.extension)
    else:
        result = replay(args.only or RULES)
    contents = json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
    if args.out.exists():
        assert args.out.read_text() == contents, "existing result differs"
    else:
        tmp = args.out.with_suffix(".pending")
        with tmp.open("x") as stream:
            stream.write(contents)
        tmp.replace(args.out)


if __name__ == "__main__":
    main()

"""Audit the locked extension against the original EAST currents, clocks and labels on CPU."""
import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
NAMES = ("common", "fixed", "feedback", "first_fixed", "first_feedback")
BANDS = ("<350", "350-450", ">=450")
START = 0.014145093498777054


def valid_windows(signal, width):
    invalid = np.r_[0, np.cumsum(~np.isfinite(signal))]
    valid = np.zeros(len(signal), bool)
    valid[width - 1:] = invalid[width:] == invalid[:-width]
    return valid


def observations(path):
    with h5py.File(path) as f:
        channel = f["data/ip"]
        ip = channel[:].astype(np.float32).astype(float)
        voltage = f["data/v_loop"][:].astype(np.float32)
        t = float(np.asarray(channel.attrs["StartTime"]).item()) + (
            np.arange(len(ip)) / float(np.asarray(channel.attrs["SampleRate"]).item()))
        flag = np.asarray(f["meta/IsDisrupt"][()]).item()
        assert flag in (0, 1)
        down = float(np.asarray(f["meta/DownTime"][()]).item()) if flag else None
    prefix = np.abs(ip[:100][np.isfinite(ip[:100])])
    band = None
    if len(prefix):
        band = BANDS[np.searchsorted([350000, 450000], np.median(prefix), side="right")]
    ip_ok = valid_windows(ip, 128)
    whole = np.full(len(ip), -np.inf)
    ends = np.flatnonzero(ip_ok)
    ends = ends[ip[ends - 127] != 0.]
    whole[ends] = (ip[ends - 127] - ip[ends]) / np.abs(ip[ends - 127])
    comparable = np.zeros(len(ip), bool)
    voltage_hit = np.zeros(len(ip), bool)
    if len(ip) > 200 and np.isfinite(voltage[:200]).all():
        v_ok = valid_windows(voltage, 64)
        comparable[200:] = v_ok[200:] & v_ok[72:-128]
        clean = np.where(np.isfinite(voltage), voltage, 0.).astype(float)
        means = np.lib.stride_tricks.sliding_window_view(clean, 32).mean(axis=1)
        change = np.abs(means[32:] - means[:-32])
        voltage_hit[63:] = change > np.quantile(change[:137], .95)
    return down, t, band, whole.max(), np.where(comparable, whole, -np.inf), voltage_hit


def gate_points(first, down):
    lead = round((down - first) * 1000, 6) if first is not None and down is not None else 0.
    return np.array([int(lead > 30.), int(30. < lead <= 3000.), int(down is None and first is not None)])


def verify_releases(rows, blocks):
    normal = actual_fp = network_fp = 0
    tn_peaks = []
    changes = {b: np.zeros(3, int) for b in BANDS}
    for index, row in enumerate(rows):
        if index % 90 == 0:
            gate = blocks[index // 90]["control_policy"]
            room = (normal - 1) // 5 - actual_fp
            cut = math.nextafter(sorted(tn_peaks, reverse=True)[room], math.inf) if room >= 0 else None
            qualified = {b: (near, -fp, timely) for b, (timely, near, fp) in changes.items()
                         if timely > 0 and near > 0 and 5 * (network_fp + fp) < normal}
            chosen = max(qualified, key=qualified.get) if qualified else "parent"
            assert (normal, actual_fp, room, chosen, cut) == tuple(
                gate[k] for k in ("normal", "actual_fp", "room", "band", "cut"))
        a, down = row["arms"]["common"], row["down"]
        net = gate_points(a["network_first"], down)
        network_fp += net[2]
        if row["ip_band_kA"] in changes:
            changes[row["ip_band_kA"]] += gate_points(a["voltage_candidate_first"], down) - net
        if down is None:
            normal += 1
            actual_fp += a["kind"] == "FP"
            if a["kind"] == "TN":
                tn_peaks.append(row["drop_peak"] if row["drop_peak"] is not None else -math.inf)


def verify(ledger, receipts):
    rows = ledger["rows"]
    hdf = ROOT / "data/EAST/unified_hdf5"
    paths = sorted(hdf.rglob("*.hdf5"))
    development = json.loads((ROOT / "code/zero_cold_start/artifacts/manifests.json").read_text())["east360"]
    ids = sorted({int(p.stem) for p in paths} - set(development))
    assert len(paths) == 2953 and len(set(development)) == 360 and len(ids) == len(rows) == 2593
    assert ids == [r["shot"] for r in rows]
    assert sha256(",".join(map(str, ids)).encode()).hexdigest() == ledger["order_sha256"]
    blocks = ledger["blocks"]
    assert [b["from_rank"] for b in blocks] == list(range(1, 2594, 90))
    advanced = json.loads((ROOT / "shot_list/EAST/AdvancedTime_EAST.json").read_text())
    quiet, previous = defaultdict(list), {}
    counts, updates = defaultdict(Counter), defaultdict(Counter)
    for rank, (r, raw_line) in enumerate(zip(rows, receipts, strict=True), 1):
        shot = r["shot"]
        assert rank == r["rank"] and sha256(raw_line.rstrip(b"\n")).hexdigest() == r["pre_reveal_sha256"]
        issued = json.loads(raw_line)
        block = (rank - 1) // 90
        gate = blocks[block]["control_policy"]
        assert gate["past_shots"] == block * 90 and issued["shot"] == shot
        assert issued["arms"].keys() == r["arms"].keys() == set(NAMES)
        down, t, band, peak, drop, voltage_hit = observations(hdf / str(shot // 100 * 100) / f"{shot}.hdf5")
        assert (down, band, down is not None) == (r["down"], r["ip_band_kA"], r["disruptive"])
        assert r["drop_peak"] == (peak if np.isfinite(peak) else None)
        low = band == "<350"
        ref = advanced.get(str(shot)) if down is not None else None
        assert ref == r["advanced_ms"]
        raw_peak = drop.max(initial=0.)
        timely_peak = drop[np.round((down - t) * 1000, 6) > 30].max(initial=0.) if down is not None else None
        assert r["eligible_peak"] == (raw_peak if low else None)
        assert r["timely_peak"] == (timely_peak if low else None)
        common_on = gate["band"] == band and gate["cut"] is not None
        for name, a in r["arms"].items():
            receipt = issued["arms"][name]
            assert "kind" not in receipt and all(a[k] == v for k, v in receipt.items())
            assert a["enabled"] == (common_on if name == "common" else low and (common_on or name.startswith("first_")))
            cut = a["cut"]
            if rank == 1:
                assert a["m_in"] == 100. and a["before"] == r["arms"]["common"]["before"]
                if name != "common":
                    assert cut == START
            else:
                prev = previous[name]
                assert (prev["after"], prev["m_out"]) == (a["before"], a["m_in"])
                if name != "common":
                    assert prev["next_cut"] == cut
            if name == "common":
                assert cut == gate["cut"]
            crossings = np.flatnonzero(drop >= cut) if a["enabled"] else []
            extra = float(t[crossings[0]]) if len(crossings) else None
            net = receipt["network_first"]
            if name == "common":
                candidates = np.flatnonzero(voltage_hit & (drop >= cut)) if cut is not None else []
                voltage_first = float(t[candidates[0]]) if len(candidates) else None
                assert a["voltage_candidate_first"] == min(
                    (v for v in (voltage_first, net) if v is not None), default=None)
            first = min((stamp for stamp in (extra, net) if stamp is not None), default=None)
            lead = None
            if down is None:
                kind = "TN" if first is None else "FP"
            elif first is None or first > down + 1e-9:
                kind = "MISS"
            else:
                lead = round((down - first) * 1000., 6)
                kind = "TP_timely" if lead > 30. else "TARDY"
            assert (extra, first, kind, lead) == (a["extra_first"], a["first"], a["kind"], a["lead_ms"])
            scopes = ["all", block]
            if low:
                scopes.append("low")
                if common_on:
                    scopes.append("control_active_low")
            for scope in scopes:
                c = counts[scope, name]
                c[kind] += 1
                c["near"] += kind == "TP_timely" and lead <= 3000.
                c["advanced_covered"] += ref is not None
                c["advanced_met"] += ref is not None and lead is not None and lead > ref
            if name != "common":
                target, direction = cut, None
                if name.endswith("feedback") and a["enabled"]:
                    if kind == "FP" and net is None:
                        direction, target = "up", math.nextafter(raw_peak, math.inf)
                    elif kind in ("MISS", "TARDY") and 0. < timely_peak < cut:
                        direction = "down"
                        if quiet[name] and 5 * sum(p >= timely_peak for p in quiet[name]) < len(quiet[name]):
                            target = timely_peak
                assert a["error_direction"] == direction
                assert math.isclose(a["next_cut"], math.sqrt(cut * target), rel_tol=2e-14)
                if a["next_cut"] != cut:
                    updates[name][direction] += 1
                if low and down is None and net is None and raw_peak > 0:
                    quiet[name].append(raw_peak)
            previous[name] = a
    verify_releases(rows, blocks)
    scopes = {**ledger["scores"], **{i: b["scores"] for i, b in enumerate(blocks)}}
    for scope, scores in scopes.items():
        for name, score in scores.items():
            c = counts[scope, name]
            for key in ("TN", "FP", "TP_timely", "TARDY", "MISS", "near", "advanced_covered", "advanced_met"):
                assert c[key] == score[key], (scope, name, key)
            assert c["TP_timely"] - c["near"] == score["beyond_3s"]
            assert c["TN"] + c["FP"] == score["n_normal"]
            assert c["TP_timely"] + c["TARDY"] + c["MISS"] == score["n_disruptive"]
    return {"shots": len(rows), "decisions": len(rows) * len(NAMES), "blocks": len(blocks),
            "last_block_shots": len(rows) - blocks[-1]["from_rank"] + 1, "cut_updates": updates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("receipts", type=Path)
    args = parser.parse_args()
    opener = gzip.open if args.receipts.suffix == ".gz" else open
    with opener(args.receipts, "rb") as stream:
        print(json.dumps(verify(json.loads(args.ledger.read_bytes()), stream)))

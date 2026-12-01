"""Describe the sealed EAST 360 first alarms and compare one conditional alarm on the same curves."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.special import expit
from scipy.stats import binomtest
from temporal_verify import grade

from zero_cold_start import data

ROOT = Path(__file__).resolve().parent
CURRENT_BANDS = ("<350", "350-450", ">=450")
DISRUPTION_GRID = np.arange(-250, -1)
ALARM_GRID = np.arange(-125, 1)
PAIR_VIEWS = (
    ("Derror_TP", "65"), ("Derror_N", "65"), ("Derror_N", "31"),
    ("FP_TN", "500"), ("FP_TN", "first_FP"), ("FP_TP", "own_first"),
)


def current_evidence(values, available):
    """Return causal drop fractions and comparable endpoint masks, including short prefixes."""
    n = len(values)
    fraction = np.full(n, -np.inf)
    comparable = np.zeros(n, bool)
    if n < 128:
        return fraction, dict.fromkeys(("common", "voltage", "lagged_voltage"), comparable)
    ip = values[:, 9].astype(float)
    ip_windows = np.lib.stride_tricks.sliding_window_view(available[:, 9], 128)
    use = ip_windows.all(axis=1) & (ip[:-127] != 0)
    start = np.flatnonzero(use)
    fraction[start + 127] = (ip[start] - ip[start + 127]) / np.abs(ip[start])
    if n <= 200:
        return fraction, dict.fromkeys(("common", "voltage", "lagged_voltage"), comparable)
    voltage = values[:, 18].astype(float)
    means = np.convolve(voltage, np.ones(32) / 32, mode="valid")
    change = np.full(n, np.nan)
    valid = np.lib.stride_tricks.sliding_window_view(available[:, 18], 64).all(axis=1)
    change[63:] = np.where(valid, np.abs(means[32:] - means[:-32]), np.nan)
    past = np.full(n, np.nan)
    past[128:] = change[:-128]
    comparable = (np.arange(n) >= 200) & np.isfinite(change) & np.isfinite(past)
    if np.isfinite(change[63:200]).all():
        reference = np.quantile(change[63:200], .95)
    else:
        comparable[:] = False
        reference = np.nan
    return fraction, {"common": comparable, "voltage": comparable & (change > reference),
                      "lagged_voltage": comparable & (past > reference)}


def conditional_hits(values, available, cut):
    fraction, masks = current_evidence(values, available)
    drops = fraction >= (np.inf if cut is None else cut)
    return {"drop": drops, **{k: drops & v for k, v in masks.items()}}, int(masks["common"].sum())


def first_time(t, hit):
    crossings = np.flatnonzero(hit)
    return float(t[crossings[0]]) if len(crossings) else None


def asof(t, targets):
    # HDF5 times are in seconds. Tolerance only handles an exactly coincident grid point.
    indices = np.searchsorted(t, targets + 1e-10, side="right") - 1
    assert np.all(indices >= 0) and np.all(targets - t[indices] < .001 + 1e-9)
    return indices


def collect(cache, reference, drop_reference):
    rows = reference["rows"]
    index = json.loads((cache / "index.json").read_text())
    assert index["rows"] == rows and index["order_hash"] == reference["order_sha256"]
    assert index["contract"] == reference["contract"]
    assert [r["shot"] for r in rows] == data._east360()
    advanced = data.read_advanced_time("EAST")
    by_shot = {r["shot"]: r for r in rows}
    points = defaultdict(set)
    pairs = {}
    for group, clock in PAIR_VIEWS:
        pairs[group, clock] = []
        for pair in reference["paired"][group]["details"]:
            ids = pair["pair"]
            times = ([by_shot[s]["first"] for s in ids] if clock == "own_first"
                     else [x["t"] for x in pair["points"][clock]])
            keys = list(zip(ids, times, strict=True))
            pairs[group, clock].append(keys)
            for s, time in keys:
                points[s].add(time)

    wave = defaultdict(list)
    windows = {}
    normal_clocks = {key: side for keys in pairs["FP_TN", "first_FP"]
                     for side, key in zip(("FP", "TN"), keys, strict=True)}
    records = []
    for row in rows:
        shot = row["shot"]
        raw = data.read_signals("EAST", shot)
        t, x, mask = (raw[k] for k in ("times", "values", "available"))
        with np.load(cache / f"{shot}.npz", allow_pickle=False) as arch:
            assert all(np.array_equal(ar, arch[k]) for ar, k in ((t, "t"), (x, "v"), (mask, "a")))
            z, line = arch["z"].astype(float), arch["line"]
        assert raw["rate"] == 1000 and (t[0], t[-1], len(t)) == (row["start"], row["end"], row["n"])
        assert np.isfinite(z).all() and np.isfinite(line).all()
        margin = z - line
        hits = margin >= 0
        first = first_time(t, hits)
        assert first == row["first"]
        masks, n_common = conditional_hits(x, mask, drop_reference["blocks"][row["block"]]["cut"])
        alternative = {k: first_time(t, hits | m) for k, m in masks.items()}
        assert alternative["drop"] == drop_reference["rows"][str(shot)]["union_first"]
        for delta in (-1., -.5, .5, 1., reference["global_offset_posthoc"]["20"]["cut_margin"]):
            alt = f"shift_{delta:g}" if delta in (-1., -.5, .5, 1.) else "budget35"
            alternative[alt] = first_time(t, margin >= delta)

        disrupt, down = data.read_outcome("EAST", shot)
        kind = grade(first, down)
        assert disrupt == (row["down"] is not None) and down == row["down"] and kind == row["kind"]
        with h5py.File(data._path("EAST", shot), "r") as archive:
            meta = archive["meta"]
            archive_start = float(meta["StartTime"][()])
            assert ("length" in meta) == ("time_interval" in meta)
            archive_length = int(meta["length"][()]) if "length" in meta else None
            archive_interval = float(meta["time_interval"][()]) if archive_length is not None else None
        archive_span = float(t[-1] - archive_start)
        assert archive_start <= t[0] + 1e-9
        if archive_length is not None:
            assert abs((archive_length - 1) * archive_interval - archive_span) <= .0010001
        eligible = np.round((down - t) * 1000, 6) > 30 if disrupt else np.ones(len(t), bool)
        assert abs(np.max(margin[eligible]) - row["timely_peak_margin"]) < 1e-8
        on = hits & eligible
        edges = np.flatnonzero(np.diff(np.r_[False, on, False]))
        runs = edges[1::2] - edges[::2]
        initial = x[:100, 9][mask[:100, 9]]
        record = {
            "shot": shot, "block": row["block"] + 1, "kind": kind, "start_s": t[0], "end_s": t[-1],
            "duration_s": round(t[-1] - t[0], 6), "down_s": down, "first_s": first,
            "archive_start_s": archive_start, "archive_span_s": archive_span,
            "archive_samples": archive_length, "archive_interval_s": archive_interval,
            "first_age_ms": row["first_age"], "lead_ms": row["lead"],
            "advanced_ms": advanced.get(shot) if disrupt else None,
            "ip0_kA": np.median(np.abs(initial).astype(float)) / 1000,
            "ref_pct": 100 * row["ref_risk"], "line_pct": 100 * expit(row["post_line"]),
            "eligible_peak_pct": 100 * expit(z[eligible].max()),
            "eligible_peak_margin": margin[eligible].max(), "eligible_runs": len(runs),
            "longest_run_ms": int(max(runs, default=0)), "comparable_points": n_common,
        }
        if first is not None:
            i = asof(t, first)
            record.update(first_pct=100 * expit(z[i]), first_line_pct=100 * expit(line[i]))
        if disrupt:
            trace = 100 * expit(z[asof(t, down + DISRUPTION_GRID / 1000)])
            wave[kind].append(trace)
            for lead in (250, 125, 65, 31, 10, 2):
                record[f"p_minus{lead}_pct"] = trace[-lead - DISRUPTION_GRID[0]]
        for name, time in alternative.items():
            record[f"{name}_first_s"] = time
        records.append(record)

        for time in points[shot]:
            i = int(asof(t, time))
            assert abs(t[i] - time) < 1e-9 and i >= 63
            now = x[i-31:i+1].mean(axis=0, dtype=float)
            prev = x[i-63:i-31].mean(axis=0, dtype=float)
            level = np.where(mask[i-31:i+1].all(axis=0), now, np.nan)
            change = np.where(mask[i-63:i+1].all(axis=0), np.abs(now - prev), np.nan)
            windows[shot, time] = np.stack((level, change))
            if (shot, time) in normal_clocks:
                assert i >= -ALARM_GRID[0]
                wave[normal_clocks[shot, time]].append(100 * expit(z[i + ALARM_GRID]))
    return pd.DataFrame(records), pairs, windows, wave, by_shot


def feature_table(pairs, windows, by_shot):
    out = []
    for (group, clock), keys in pairs.items():
        differences = np.array([windows[a] - windows[b] for a, b in keys])
        blocks = np.array([by_shot[a[0]]["block"] for a, _ in keys])
        for form, vals in zip(("level", "abs_change"), differences.transpose(1, 2, 0), strict=True):
            for channel, v in zip(data.RAW23, vals, strict=True):
                good = np.isfinite(v)
                r = {
                    "pair": group, "clock": clock, "feature": channel, "measure": form,
                    "valid": good.sum(), "higher": (v > 0).sum(), "ties": (v == 0).sum(),
                    "lower": (v < 0).sum(), "median_difference": np.median(v[good]) if good.any() else None,
                }
                for b in range(4):
                    d = v[good & (blocks == b)]
                    r[f"block{b+1}_higher_ties_n"] = f"{sum(d > 0)}/{sum(d == 0)}/{len(d)}"
                out.append(r)
    table = pd.DataFrame(out)
    tests = table[table.higher + table.lower > 0]
    p = pd.Series({r.Index: binomtest(r.higher, r.higher + r.lower).pvalue
                   for r in tests.itertuples()}).sort_values()
    table["sign_p"] = p
    table["holm_p"] = (p * np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    return table


def score_counts(rows, first):
    lead = ((rows.down_s - first) * 1000).round(6)
    timely = lead > 30
    return np.array([timely.sum(), (timely & (lead <= 3000)).sum(),
                     (rows.down_s.isna() & first.notna()).sum()])


def current_bands(ip0_kA):
    return pd.cut(ip0_kA, [-np.inf, 350, 450, np.inf], right=False, labels=CURRENT_BANDS)


def choose_band(past):
    parent = score_counts(past, past.first_s)
    normal = past.down_s.isna().sum()
    choices = {}
    for band in CURRENT_BANDS:
        first = past.first_s.where(past.ip_band_kA != band, past.voltage_first_s)
        totals = score_counts(past, first)
        timely, near, extra_fp = totals - parent
        if timely > 0 and near > 0 and 5 * totals[2] < normal:
            choices[band] = (near, -extra_fp, timely)
    return max(choices, key=choices.get) if choices else "parent"


def choose_past_band(records):
    """Additional retrospective diagnostic: decide each block's one band using only earlier blocks."""
    records["ip_band_kA"] = current_bands(records.ip0_kA)
    records["past_choice"] = "parent"
    for name in ("voltage", "lagged_voltage", "common"):
        records[f"past_{name}_first_s"] = records.first_s
    for block in (2, 3, 4):
        past = records.loc[records.block < block]
        chosen = choose_band(past)
        if chosen != "parent":
            records.loc[records.block == block, "past_choice"] = chosen
            active = (records.block == block) & (records.ip_band_kA == chosen)
            for name in ("voltage", "lagged_voltage", "common"):
                records.loc[active, f"past_{name}_first_s"] = records.loc[active, f"{name}_first_s"]


def plot(wave, output):
    matplotlib.rcParams.update({"font.family": "sans-serif",
                                "font.sans-serif": ["WenQuanYi Micro Hei", "Noto Sans CJK SC", "Noto Sans CJK JP"],
                                "axes.unicode_minus": False, "font.size": 10})
    labels = {"TP_timely": "及时", "TARDY": "迟报", "MISS": "漏报", "FP": "误报", "TN": "配对正确不报"}
    colors = {"TP_timely": "#116b78", "TARDY": "#ba5823", "MISS": "#6f5195",
              "FP": "#ad423e", "TN": "#416890"}
    fig = Figure(figsize=(7.9, 6.5), layout="constrained")
    axes = fig.subplots(2, 1)
    for ax, groups, grid, title, xlabel in (
        (axes[0], ("TP_timely", "TARDY", "MISS"), DISRUPTION_GRID, "破裂炮按各自的破裂时刻对齐",
         "距 HDF5 破裂时刻（ms）"),
        (axes[1], ("FP", "TN"), ALARM_GRID, "正常炮按配对中的误报时刻对齐",
         "距误报炮首次报警（ms），配对正常炮取相同录波年龄"),
    ):
        for k in groups:
            lo, med, hi = np.percentile(wave[k], [25, 50, 75], axis=0)
            ax.fill_between(grid, lo, hi, color=colors[k], alpha=.12, linewidth=0)
            ax.plot(grid, med, lw=2, color=colors[k], label=f"{labels[k]}  {len(wave[k])} 炮")
        ax.set(yscale="log", ylim=(.01, 110), xlim=(grid[0], grid[-1]), xlabel=xlabel,
               ylabel="模型输出（%，对数轴）", yticks=[.01, .1, 1, 10, 100],
               yticklabels=["0.01", "0.1", "1", "10", "100"])
        ax.set_title(title, loc="left", fontsize=13)
        ax.grid(axis="y", which="major", color="#d4dbe1", lw=.6)
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(loc="upper left", frameon=False, ncol=len(groups), fontsize=9)
    axes[0].set_xticks([-250, -200, -150, -100, -65, -30, -2])
    axes[0].axvline(-30, lw=1, ls="--", color="#515b63")
    axes[0].text(-32, .013, "及时截止", ha="right", va="bottom", color="#39454b", fontsize=9)
    fig.supxlabel("实线为各时刻的跨炮中位数，阴影为第 25 至 75 百分位。", fontsize=9)
    fig.savefig(output, dpi=155, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path, help="Existing directory for the two tables and the figure")
    args = parser.parse_args()
    reference = json.loads((ROOT / "paired_forensics.json").read_text())
    drop_reference = json.loads((ROOT / "current_drop_check.json").read_text())
    records, pairs, windows, wave, by_shot = collect(args.cache, reference, drop_reference)
    choose_past_band(records)
    records.to_csv(args.out / "error_profiles_shots.tsv", sep="\t", index=False, float_format="%.17g")
    feature_table(pairs, windows, by_shot).to_csv(args.out / "error_profiles_features.tsv", sep="\t",
                                                 index=False, float_format="%.10g")
    plot(wave, args.out / "error_profiles_waves.png")
    print(records.groupby("kind").size().to_string())


if __name__ == "__main__":
    main()

"""Independent deterministic summaries from sealed WP3 ledgers, never inference."""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import csv
import gzip
import json
import sys
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_wp3 import ARMS, ROOT, digest, ip_before, memberships, write_json

sys.path.insert(0, str(ROOT.parent / "round2/r2_threshold"))
from score_metrics import paired, wilson

GROUPS = ("overall", "Q1", "Q2", "Q3", "Q4", "Ip>=350kA", "Ip<350kA", "unknown")
METRICS = ("timely_tpr", "fpr", "timely_accuracy", "timely_auroc", "timely_auprc")
VIEWS = (
    ("S1_unseen2172", "S1", "S1"),
    ("S2_ext2593_full", "S2", "S2"),
    ("S2_ext2593_slice2172", "S2", "S1"),
    ("S3_all2953_full", "S3", "S3"),
    ("S3_all2953_slice_test723", "S3", "S4"),
    ("S4_test723_cold", "S4", "S4"),
)


def category(row):
    first, down = row["first"], row["down"]
    if down is None:
        return "FP" if first is not None else "TN"
    if first is None or first > down:
        return "Miss"
    lead = Decimal(str(down)) - Decimal(str(first))
    if lead > Decimal(3):
        return "Early"
    return "Near" if lead > Decimal(".030") else "Late"


def ratio(a, b):
    return float(a / b) if b else None


def stats(rows):
    c = Counter(category(r) for r in rows)
    d = sum(r["down"] is not None for r in rows)
    n, total = len(rows) - d, len(rows)
    timely = c["Near"] + c["Early"]
    tp = timely + c["Late"]
    assert timely + c["Late"] + c["Miss"] == d and c["FP"] + c["TN"] == n
    lead = [float((Decimal(str(r["down"])) - Decimal(str(r["first"]))) * 1000)
            for r in rows if category(r) in ("Near", "Early")]
    y = np.array([r["down"] is not None for r in rows], dtype=int)
    score = np.array([r["eligible"] for r in rows])
    return {
        "Total": total, "D": d, "N": n, **{k: c[k] for k in (
            "Near", "Early", "Late", "Miss", "FP", "TN")}, "Timely": timely,
        "timely_tpr": ratio(timely, d), "fpr": ratio(c["FP"], n),
        "tpr_wilson95": wilson(timely, d), "fpr_wilson95": wilson(c["FP"], n),
        "lead_timely_p25_p50_p75_ms": np.quantile(lead, [.25, .5, .75]).tolist()
        if lead else None,
        "accuracy": ratio(tp + c["TN"], total),
        "balanced_accuracy": (tp / d + c["TN"] / n) / 2 if d and n else None,
        "f1": ratio(2 * tp, 2 * tp + c["FP"] + c["Miss"]),
        "timely_accuracy": ratio(timely + c["TN"], total),
        "timely_balanced_accuracy": (timely / d + c["TN"] / n) / 2 if d and n else None,
        "timely_auroc": float(roc_auc_score(y, score)) if d and n else None,
        "timely_auprc": float(average_precision_score(y, score)) if d else None,
    }


def quartiles(size):
    return np.repeat(np.arange(1, 5), [size // 4 + int(i < size % 4) for i in range(4)])


def ip_group(value):
    return "unknown" if value is None else "Ip>=350kA" if value >= 350 else "Ip<350kA"


def load_stream(name):
    folder = ROOT / name
    sealed = json.loads((folder / "SEALED.json").read_text())
    assert sealed["frozen_sha256"] == digest(ROOT / "WP3_FROZEN.json")
    for file, expected in sealed["sha256"].items():
        assert digest(folder / file) == expected
    with gzip.open(folder / "scored.jsonl.gz", "rt") as handle:
        rows = [json.loads(line) for line in handle]
    assert [r["shot"] for r in rows] == memberships()[name] == sealed["members"]
    assert [r["rank"] for r in rows] == list(range(1, len(rows) + 1))
    # Reconcile scored records with independently sealed pre-outcome receipts.
    with gzip.open(folder / "issued.jsonl.gz", "rb") as handle:
        for row, line in zip(rows, handle, strict=True):
            receipt = json.loads(line)
            assert sha256(line).hexdigest() == row["receipt_sha256"]
            assert receipt["shot"] == row["shot"]
            for arm in ARMS:
                assert all(row["arms"][arm][k] == v
                           for k, v in receipt["arms"][arm].items())
    return rows


def block_counts(n, repeats=5000, seed=137, length=48):
    """Noncircular overlapping moving blocks; draw mother stream before slicing."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - length + 1, size=(repeats, (n + length - 1) // length))
    indices = (starts[:, :, None] + np.arange(length)).reshape(repeats, -1)[:, :n]
    counts = np.zeros((repeats, n), dtype=np.int16)
    for i, row in enumerate(indices):
        counts[i] = np.bincount(row, minlength=n)
    return counts, sha256(indices.astype("<i4").tobytes()).hexdigest()


def bootstrap_metrics(rows, weights):
    """Exact frequency-weighted AUROC/AP with ties, vectorized across replicates."""
    b = len(weights)
    if not rows:
        return np.full((b, len(METRICS)), np.nan)
    y = np.array([r["down"] is not None for r in rows])
    timely = np.array([category(r) in ("Near", "Early") for r in rows])
    fp = np.array([category(r) == "FP" for r in rows])
    tn = np.array([category(r) == "TN" for r in rows])
    scores = np.array([r["eligible"] for r in rows])
    order = np.argsort(-scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    out = np.full((b, len(METRICS)), np.nan)
    for start in range(0, b, 200):
        w = weights[start:start + 200].astype(float)
        d, n, total = w @ y, w @ ~y, w.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[start:start + len(w), 0] = (w @ timely) / d
            out[start:start + len(w), 1] = (w @ fp) / n
            out[start:start + len(w), 2] = (w @ (timely | tn)) / total
            positive = np.add.reduceat(w[:, order] * y[order], starts, axis=1)
            negative = np.add.reduceat(w[:, order] * ~y[order], starts, axis=1)
            cum_pos, cum_neg = positive.cumsum(axis=1), negative.cumsum(axis=1)
            auc = (positive * (n[:, None] - cum_neg + .5 * negative)).sum(axis=1) / (d * n)
            precision = np.divide(cum_pos, cum_pos + cum_neg,
                                  out=np.zeros_like(cum_pos), where=(cum_pos + cum_neg) != 0)
            ap = (positive * precision).sum(axis=1) / d
        out[start:start + len(w), 3] = auc
        out[start:start + len(w), 4] = ap
    return out


def common_ip(row, a, b):
    alarms = [row["arms"][arm]["first"] for arm in (a, b)
              if row["arms"][arm]["first"] is not None]
    return ip_before(row["ip_window"], min(alarms) if alarms else None)


def group_mask(rows, positions, group, arm=None, other=None):
    keep = np.zeros(len(rows), dtype=bool)
    qs = quartiles(len(positions))
    for rank, pos in enumerate(positions):
        row = rows[pos]
        keep[pos] = (
            group == "overall"
            or group == f"Q{qs[rank]}"
            or (group in GROUPS[5:] and ip_group(
                common_ip(row, arm, other) if other else row["arms"][arm]["ip_ka"]) == group)
        )
    return keep


def pair_stats(rows, keep, arm, other, weights):
    positions = np.flatnonzero(keep)
    a = [rows[i]["arms"][arm] for i in positions]
    b = [rows[i]["arms"][other] for i in positions]
    sa, sb = stats(a), stats(b)
    boot = bootstrap_metrics(a, weights[:, positions]) - bootstrap_metrics(b, weights[:, positions])
    intervals = {}
    for j, metric in enumerate(METRICS):
        values = boot[:, j]
        values = values[np.isfinite(values)]
        intervals[metric] = {
            "difference": sa[metric] - sb[metric] if sa[metric] is not None
            and sb[metric] is not None else None,
            "ci95": np.quantile(values, [.025, .975]).tolist() if len(values) else None,
            "valid_replicates": len(values),
        }
    return {"n": len(a), "D": sa["D"], "N": sa["N"],
            "shots": [r["shot"] for r in a], "changes": paired(a, b),
            "differences": intervals, "candidate": sa, "baseline": sb}


def build():
    sources = {name: load_stream(name) for name in ("S1", "S2", "S3", "S4")}
    members = memberships()
    views, pair_results, table, sample_hashes = {}, {}, [], {}
    for mother, rows in sources.items():
        weights, sample_hashes[mother] = block_counts(len(rows))
        for view, stream, slice_name in VIEWS:
            if stream != mother:
                continue
            selected = set(members[slice_name])
            positions = [i for i, r in enumerate(rows) if r["shot"] in selected]
            assert [rows[i]["shot"] for i in positions] == members[slice_name]
            views[view], pair_results[view] = {}, {}
            for arm in ARMS:
                views[view][arm] = {}
                for group in GROUPS:
                    keep = group_mask(rows, positions, group, arm)
                    sub = [r["arms"][arm] for i, r in enumerate(rows) if keep[i]]
                    s = stats(sub)
                    views[view][arm][group] = {
                        **s, "shots": [r["shot"] for r in sub],
                        "mother_ranks": [r["rank"] for r in sub],
                        "slice_ranks": [j + 1 for j, i in enumerate(positions) if keep[i]]}
                    table.append({"view": view, "arm": arm, "group": group, **s})
            for suffix in ("a008", "a005"):
                arm = f"cand17_exp_decay_{suffix}"
                for other in ("old7_orig", f"old7_exp_decay_{suffix}",
                              f"frozen17_source_{suffix}"):
                    key = f"{arm}__minus__{other}"
                    pair_results[view][key] = {}
                    for group in GROUPS:
                        keep = group_mask(rows, positions, group, arm, other)
                        pair_results[view][key][group] = pair_stats(
                            rows, keep, arm, other, weights)
                    print(f"summarized {view} {key}", flush=True)
    result = {
        "views": views, "paired": pair_results,
        "protocol": {
            "frozen_sha256": digest(ROOT / "WP3_FROZEN.json"),
            "bootstrap": {"block_length": 48, "repeats": 5000, "seed": 137,
                          "method": "noncircular moving blocks; truncate to mother n",
                          "shared_mother_indices_sha256": sample_hashes,
                          "filter": "after block draw; quarters belong to each view",
                          "ci": "percentile 95%; undefined draws excluded with count"},
            "ip": "visible |Ip| median within first100ms and strictly before first alarm; "
                  "paired uses earlier common first alarm",
            "ranking": "eligible peak of issued sustained score in strict >30ms window; "
                       "empty timely window sentinel=-10000; AUPRC=average precision",
            "lead_quantiles": "Timely alarms (Near+Early) only, milliseconds",
        },
    }
    return result, table


def write_table(path, rows):
    fields = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(",", ":"), allow_nan=False)
                             if isinstance(v, list) else "" if v is None else v
                             for k, v in row.items()})


def plot(result, out):
    fig, axes = plt.subplots(2, 6, figsize=(23, 8), sharex=True, sharey=True)
    colors = ("#777777", "#cd9049", "#a86924", "#66a7ba", "#277f95", "#c64248", "#842c52")
    for column, (view, _, _) in enumerate(VIEWS):
        for row, group in enumerate(("overall", "Ip>=350kA")):
            ax = axes[row, column]
            if column == 0:
                ax.set_facecolor("#fff3ed")
            for arm, color in zip(ARMS, colors, strict=True):
                s = result["views"][view][arm][group]
                if s["fpr"] is None or s["timely_tpr"] is None:
                    continue
                x, y = s["fpr"], s["timely_tpr"]
                ax.errorbar(x, y, xerr=np.array([[x - s["fpr_wilson95"][0]],
                                               [s["fpr_wilson95"][1] - x]]),
                            yerr=np.array([[y - s["tpr_wilson95"][0]],
                                           [s["tpr_wilson95"][1] - y]]),
                            color=color, fmt="D" if arm.startswith("cand") else "o",
                            markersize=6 if arm.startswith("cand") else 4, capsize=2,
                            label=arm)
            title = ("S1 unseen2172\nIndependent cold start", "S2 ext2593\nIndependent cold start",
                     "S2 slice2172\nMother history", "S3 all2953\nIndependent cold start",
                     "S3 test723 slice\nMother history", "S4 test723\nIndependent cold start")[column]
            ax.set_title(title + ("\nAll currents" if row == 0 else "\nIp >= 350kA"))
            ax.grid(alpha=.2)
            ax.set_xlim(0, .5)
            ax.set_ylim(0, 1)
            ax.set_xlabel("False positive rate")
            if column == 0:
                ax.set_ylabel("Timely true positive rate")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("WP3 frozen evaluation | Wilson 95% intervals | S1 primary validation", fontsize=17)
    fig.tight_layout(rect=(0, .11, 1, .95))
    fig.savefig(out / "wp3_comparison.png", dpi=170, metadata={"Software": "WP3"})
    plt.close(fig)


def report(result, out):
    lines = [
        "# WP3 冻结评估",
        "",
        ("七个工作点与四个初态在读取正式流之前固定，四条流各由独立进程从源域模型及空 EAST "
        "历史启动。候选两档共享与阈值无关的模型更新；old7 两档纠错与状态完全独立。"
        "正常炮峰一炮一更新，冷启动未满20个正常峰仅用源验证峰，随后仅用目标 exp_decay 历史。"),
        "",
        ("**历史暴露披露**：S1 排除了 dev421，但 extension2593、all2953、test723 在历史研究中"
        "存在回放或结果暴露；S1 的 unseen 仅指本轮开发集成员排除，不代表从未被任何研究使用。"
        "S2 含 dev421；S3 含原360及 dev421。S2/S3 切片继承母流之前的信号尺度及监督历史，"
        "不能当作独立冷启动。S4 独立冷启动，与 S3 的相同 test723 成员视图并列。"),
        "",
        "|视图|工作点|及时/D|FP/N|Late/Miss|Timely Accuracy|AUROC|AP|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for view, _, _ in VIEWS:
        for arm in ARMS:
            s = result["views"][view][arm]["overall"]
            lines.append(f"|{view}|{arm}|{s['Timely']}/{s['D']}|{s['FP']}/{s['N']}|"
                         f"{s['Late']}/{s['Miss']}|{s['timely_accuracy']:.4f}|"
                         f"{s['timely_auroc']:.4f}|{s['timely_auprc']:.4f}|")
    lines += ["", ("S1 主候选与三种参照的配对差值（百分点；区间为母流连续48炮块、"
              "5000次共享抽样的95%百分位区间）："), "",
              "|候选减参照|新增/丢失及时|消除/新增FP|ΔTPR [95%]|ΔFPR [95%]|ΔTimely Acc [95%]|",
              "|---|---:|---:|---:|---:|---:|"]
    for key, groups in result["paired"]["S1_unseen2172"].items():
        p = groups["overall"]
        change = p["changes"]
        cells = []
        for metric in METRICS[:3]:
            s = p["differences"][metric]
            cells.append(f"{s['difference'] * 100:.2f} "
                         f"[{s['ci95'][0] * 100:.2f}, {s['ci95'][1] * 100:.2f}]")
        lines.append(f"|{key}|{change['new_timely']['count']}/{change['lost_timely']['count']}|"
                     f"{change['removed_FP']['count']}/{change['new_FP']['count']}|"
                     + "|".join(cells) + "|")
    s = result["views"]["S1_unseen2172"]["cand17_exp_decay_a008"]["overall"]
    lines += ["", (f"S1 主工作点实测及时率 {s['timely_tpr']:.2%}、误报率 {s['fpr']:.2%}；"
              "结论以这两个实际工作点指标及配对区间为准，未按本轮结果重选阈值或工作点。"),
              "",
              ("完整总表包含总体、四个连续等分段（三个可能的余数从Q1起分配）及三档电流。"
              "单臂电流用各自首报前首100ms可见中位数；配对用双方更早首报共同截窗，"
              "因此配对电流组与单臂电流组可能不同。unknown独列，不删炮。"),
              "",
              ("Near=(30ms,3s]，Early>3s，Late=[0,30ms]。常规TP=Timely+Late。"
              "AUROC/AP对真实已发双点持续分数的及时窗峰排序，不对阈值后处理；"
              "空及时窗沿用-10000哨兵。提前量分位数只统计Timely首报。"),
              "",
              ("自举先从母流抽连续移动块，再切片与分层；只估计已封存账本的配对不确定性，"
              "不重新拟合模型，不是现场独立重复实验。exp_decay为ESS秩加权CDF漂移启发式，"
              "无严格共形覆盖保证。数值炮号升序尚未认证为真实采集时间顺序；"
              "除Ip外的通道单位、上游计算和现场到达因果性仍需现场核验。"),
              "",
              ("耗时与真实逐样本、逐发分端点单线程延迟见 timing_latency.json；"
              "短/长代表炮按每条流实测样本数最小/最大选取，仅作计时且不再读取标签。"
              "候选与旧模型训练节奏不同（16/32炮），未声称训练算力相等。"
              "新增随机流程与候选种子137；原old7拟合器硬编码133，为逐位复现原工作点和Round2"
              "保留133，未将这一兼容例外隐瞒为全臂统一137。"),
              "",
              "工程验收与字节一致记录见 WP3_MANIFEST.json；最终交第四关独立审核。",
              "", "![WP3 comparison](wp3_comparison.png)", ""]
    (out / "WP3_REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result, table = build()
    write_json(args.output_dir / "wp3_summary.json", result)
    write_table(args.output_dir / "wp3_master_table.tsv", table)
    if not args.tables_only:
        write_json(args.output_dir / "timing_latency.json", {
            name: json.loads((ROOT / name / "timing.json").read_text())
            for name in ("S1", "S2", "S3", "S4")})
        plot(result, args.output_dir)
        report(result, args.output_dir)
    print("summary sealed", digest(args.output_dir / "wp3_summary.json"), flush=True)


if __name__ == "__main__":
    main()

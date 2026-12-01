"""CPU-only preregistered Track 1 ablation and one-shot chronological continuation."""
import gzip
import importlib.util
import json
import sys
from collections import deque
from hashlib import sha256
from time import perf_counter

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import features_align as f
from metrics import block_ci, describe, stratified_auc

ROOT, BASE = f.ROOT, f.BASE
EXPECTED_HASH = "3495cf27a8ec6c8aabf1e7a3427d1f781c4def0febd862faaa9444b4523ddf88"
spec = importlib.util.spec_from_file_location("track1_wp2_train", BASE / "train.py")
wp2_train = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = wp2_train
spec.loader.exec_module(wp2_train)
reference = f.wp2.reference


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def dev_ids():
    members = json.loads((BASE / "wp1_protocol.json").read_text())["memberships"]["dev_cohort"]
    ids = members["members"]
    digest = sha256(",".join(map(str, sorted(ids))).encode()).hexdigest()
    if len(ids) != 421 or ids != sorted(set(ids)) or digest != EXPECTED_HASH:
        raise ValueError("dev421 locked membership changed")
    return ids


class ApprovedData:
    def __init__(self):
        self.dev = dev_ids()
        self.source = {k: f.data.load_jtext_splits()[k] for k in ("train", "val")}
        self.suffix_open = False

    def check(self, device, sid):
        allowed = self.source["train"] + self.source["val"] if device == "J-TEXT" else (
            self.dev if self.suffix_open else self.dev[:210])
        if sid not in allowed:
            raise ValueError(f"unapproved data access: {device} {sid}")

    def read(self, device, sid):
        self.check(device, sid)
        return f.read(device, sid)

    def outcome(self, device, sid):
        self.check(device, sid)
        return f.data.read_outcome(device, sid)[1]

    def unlock(self):
        if not (ROOT / "LOCK.json").exists():
            raise ValueError("suffix requires a written selection lock")
        self.suffix_open = True


def sample(x, t, down, head, score=None):
    lead = (down - t) * 1000 if down is not None else np.full(len(t), np.inf)
    horizon = 125. if head == "target" else 120.
    timely = f.is_timely(t, down) if down is not None else np.zeros(len(t), bool)
    positive = ((lead > 0) & ~timely) if head == "late" else (timely & (lead <= horizon))
    background = lead > horizon
    neg = reference.sample_indices(background)
    if score is not None and len(neg):
        candidates = np.flatnonzero(background)
        hard = candidates[np.argsort(score[candidates], kind="stable")[-4:]]
        neg = np.unique(np.r_[neg, hard])
    pos = reference.sample_indices(positive)
    pick = np.r_[neg, pos]
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    w = np.r_[np.full(len(neg), 1 / max(1, len(neg))),
              np.full(len(pos), 1 / max(1, len(pos)))]
    return x[pick], y, w


class TargetHistory(wp2_train.TargetHistory):
    """Identical WP2 learner; the shared strict boundary also controls sampling."""

    def __init__(self):
        super().__init__(137, fusion=True)

    def reveal(self, x, t, down, issued, rank):
        batch = sample(x, t, down, "target", score=issued)
        self.samples.append(batch)
        self.d += int(np.any(batch[1] == 1))
        self.n += int(down is None and len(batch[1]) > 0)
        support = min(self.d, self.n)
        if rank % 16 == 0 and support >= 8:
            self.tree = wp2_train.fit_tree(self.samples, self.seed, False)
            train_x, y, w = wp2_train.combine(self.samples)
            target_score = self.tree.decision_function(train_x)
            fusion_input = np.column_stack([train_x[:, -2:], target_score])
            self.logistic = LogisticRegression(C=1., max_iter=300, random_state=self.seed)
            self.logistic.fit(np.tanh(fusion_input / 3.), y, sample_weight=w)
            self.version = rank
            self.mix = min(.85, support / (support + 16.))


def load_checkpoint(path):
    """Load trusted local script checkpoints as importable Track 1 model classes."""
    import __main__

    if not hasattr(__main__, "TargetHistory"):
        __main__.TargetHistory = TargetHistory
    return joblib.load(path)


def source_scores(bundle, matrix):
    early = bundle["early"].decision_function(matrix)
    late = bundle["late"].decision_function(matrix)
    return (early + late) / 2, np.column_stack([matrix, early, late]).astype(np.float32)


def train_source(data, options, coords):
    batches = {"early": [], "late": []}
    for rank, sid in enumerate(data.source["train"], 1):
        t, x = data.read("J-TEXT", sid)
        grid, matrix = f.batch(t, x, coords, source_domain=True, **options)
        down = data.outcome("J-TEXT", sid)
        for head, examples in batches.items():
            examples.append(sample(matrix, t[grid], down, head))
        if rank % 400 == 0:
            print(f"source feature pass {rank}/1353", flush=True)
    bundle = {"coordinates": coords, "options": options}
    for head, examples in batches.items():
        bundle[head] = wp2_train.fit_tree(examples, 137, True)
    return bundle


def source_validation(data, bundle):
    rows, normal_peaks = [], []
    for sid in data.source["val"]:
        t, x = data.read("J-TEXT", sid)
        grid, matrix = f.batch(t, x, bundle["coordinates"], source_domain=True, **bundle["options"])
        z, _ = source_scores(bundle, matrix)
        score = reference.sustained(z)
        down = data.outcome("J-TEXT", sid)
        valid = f.is_timely(t[grid], down)
        rows.append({"shot": sid, "down": down, "first": None, "line": 0.,
                     "eligible": float(score[valid].max(initial=-1e4))})
        if down is None:
            normal_peaks.append(float(score.max()))
    bundle["normal_peaks"] = normal_peaks
    return describe(rows)["ranking_raw"]


def new_state():
    return {"prefixes": deque(maxlen=128), "target": TargetHistory(),
            "normal_peaks": {mode: deque(maxlen=128) for mode in ("A", "B")}, "rank": 0}


def issue(bundle, state, t, x):
    grid, matrix = f.batch(t, x, bundle["coordinates"], state["prefixes"], **bundle["options"])
    raw_a, target_input = source_scores(bundle, matrix)
    raw_b = state["target"].issue(target_input, raw_a)
    curves = {mode: reference.sustained(z) for mode, z in (("A", raw_a), ("B", raw_b))}
    receipts = {}
    for mode, score in curves.items():
        receipts[mode] = {}
        for pct in (5, 8):
            line = reference.cutoff(bundle["normal_peaks"], state["normal_peaks"][mode], alpha=pct / 100)
            receipts[mode][str(pct)] = {
                "line": line, "first": reference.first_time(t[grid], score, line),
                "peak": float(score.max()),
                "fit_to_rank": 0 if mode == "A" else state["target"].version,
                "score_sha256": sha256(score.tobytes()).hexdigest()}
    return grid, matrix, target_input, curves, receipts


def record_highs(time, score):
    """Minimal complete prefix-max trajectory; any later eligible peak is recomputable."""
    keep = np.r_[True, score[1:] > np.maximum.accumulate(score)[:-1]]
    return {"time": time[keep].tolist(), "score": score[keep].tolist(),
            "n_issued_endpoints": len(score), "encoding": "strict prefix record highs, initial included"}


def replay(data, ids, bundle, state, name, *, append=False, audit=None):
    rows = {mode: {str(pct): [] for pct in (5, 8)} for mode in ("A", "B")}
    path = ROOT / f"{name}_issued.jsonl.gz"
    with gzip.open(path, "at" if append else "wt") as stream:
        for sid in ids:
            rank = state["rank"] + 1
            t, x = data.read("EAST", sid)
            grid, _matrix, target_input, curves, receipts = issue(bundle, state, t, x)
            record = {"rank": rank, "shot": sid, "arms": receipts,
                      "trajectory": {m: record_highs(t[grid], z) for m, z in curves.items()},
                      "ip_before_first_score_ka": float(abs(x[0, 0]) / 1000)}
            sealed = json.dumps(record, separators=(",", ":"), allow_nan=False)
            stream.write(sealed + "\n")
            stream.flush()
            # The first label access for this shot happens after the receipt is sealed.
            down = data.outcome("EAST", sid)
            timely = f.is_timely(t[grid], down)
            eligible_time = t[grid][timely]
            exposure = float(1000 * (eligible_time[-1] - eligible_time[0])) if len(eligible_time) else 0.
            for mode, mode_rows in rows.items():
                for pct in mode_rows:
                    arm = receipts[mode][pct]
                    mode_rows[pct].append({
                        **arm, "rank": rank, "shot": sid, "down": down,
                        "eligible": float(curves[mode][timely].max(initial=-1e4)),
                        "exposure_ms": exposure, "ip_ka": record["ip_before_first_score_ka"],
                        "receipt_sha256": sha256(sealed.encode()).hexdigest()})
            state["target"].reveal(target_input, t[grid], down, curves["B"], rank)
            for mode in curves:
                if down is None:
                    state["normal_peaks"][mode].append(float(curves[mode].max()))
            state["prefixes"].append(f.prefix(x))
            state["rank"] = rank
            if audit is not None:
                audit.add("EAST_dev421", x)
            if rank % 50 == 0 or rank in (210, 421):
                print(f"{name}: sealed rank {rank}", flush=True)
    return rows


class Audit:
    def __init__(self):
        self.stats = {}

    def add(self, domain, x):
        s = self.stats.setdefault(domain, {"points": 0, "valid": np.zeros(22),
                                          "shots": 0, "any": np.zeros(22),
                                          "prefix_valid": np.zeros(22), "prefix_points": 0,
                                          "samples": []})
        good = np.isfinite(x)
        s["points"] += len(x)
        s["valid"] += good.sum(axis=0)
        s["shots"] += 1
        s["any"] += good.any(axis=0)
        s["prefix_valid"] += good[:32].sum(axis=0)
        s["prefix_points"] += min(len(x), 32)
        pick = np.linspace(0, len(x) - 1, min(64, len(x)), dtype=int)
        s["samples"].append(x[pick])

    def report(self):
        result = {}
        for domain, s in self.stats.items():
            sampled = np.concatenate(s["samples"])
            quantiles = reference.quantiles(sampled, [.1, .5, .9])
            result[domain] = {
                "shots": s["shots"], "points": s["points"],
                "coverage": {c: {"sample": float(s["valid"][i] / s["points"]),
                                 "shot_any": float(s["any"][i] / s["shots"]),
                                 "first32": float(s["prefix_valid"][i] / s["prefix_points"])}
                             for i, c in enumerate(f.CHANNELS)},
                "q10_q50_q90": [[float(v) if np.isfinite(v) else None for v in row] for row in quantiles],
                "quantile_sampling": "up to64 evenly spaced points per shot; audit only, never scaling"}
        if "EAST_dev421" in result:
            a, b = result["JTEXT_train"]["q10_q50_q90"][1], result["EAST_dev421"]["q10_q50_q90"][1]
            result["median_EAST_over_JTEXT"] = {
                c: y / z if y is not None and z not in (None, 0) else None
                for c, y, z in zip(f.CHANNELS, b, a, strict=True)}
        result["unit_contract"] = {
            "ip": "J-TEXT raw kA multiplied1000 to A; EAST raw A; no sign change",
            "all_other_fields": "stored numeric coordinates; formulas/units/zero/polarity not certified",
            "attributes": "SampleRate/StartTime only on inspected source and approved dev first shot",
            "ne_nG": "finite negative values retained; no assertion of certified Greenwald fraction",
            "dx_a_dy_a": "no sign flip or inward/outward interpretation",
            "Z_proxy_qa_proxy": "numeric proxy derivatives, not certified physical quantities",
            "radiation": "relative stored shape proxies, no certification of upstream arrival causality"}
        return result


def value(summary):
    return np.mean([summary[m]["8"]["ranking_raw"]["timely_auroc"] for m in ("A", "B")])


def summary(rows):
    return {m: {p: describe(r) for p, r in by_pct.items()} for m, by_pct in rows.items()}


def accept(candidate, previous):
    delta = float(value(candidate) - value(previous))
    b_delta = candidate["B"]["8"]["ranking_raw"]["timely_auroc"] - previous["B"]["8"]["ranking_raw"]["timely_auroc"]
    tp_delta = sum(candidate[m]["8"]["ranking_raw"]["upper_at_fpr"]["8"]["timely"]
                   - previous[m]["8"]["ranking_raw"]["upper_at_fpr"]["8"]["timely"] for m in ("A", "B"))
    return delta >= .002 and b_delta >= -.02 and tp_delta >= 0, {
        "mean_AB_auc_delta": delta, "B_auc_delta": b_delta, "sum_AB_upper8_timely_delta": tp_delta}


def baseline_rows(variant="multi17_dual_fusion"):
    out = {mode: [] for mode in ("A", "B")}
    with gzip.open(BASE / "dev421_scored.jsonl.gz", "rt") as stream:
        for line in stream:
            record = json.loads(line)
            for mode, key in (("A", "A_frozen_source"), ("B", "B_postshot_learning")):
                row = record["arms"][key][variant]
                out[mode].append({**row, "rank": record["rank"]})
    return out


def latency(data, bundle, state):
    # Choose representative lengths after selection; latency never enters selection.
    ids = [data.dev[0], data.dev[209], data.dev[1]]
    measurements = []
    with threadpool_limits(limits=1):
        for sid in ids:
            t, x = data.read("EAST", sid)
            engine = f.OnlineFeatures(bundle["coordinates"], state["prefixes"], **bundle["options"])
            durations = []
            previous = -1e4
            lines = [reference.cutoff(bundle["normal_peaks"], state["normal_peaks"]["B"], alpha=a)
                     for a in (.05, .08)]
            for time, value in zip(t, x, strict=True):
                start = perf_counter()
                row = engine.push(time, value)
                if row is not None:
                    a, target_x = source_scores(bundle, row[None])
                    score = state["target"].issue(target_x, a)[0]
                    sustained = min(previous, score)
                    previous = score
                    _ = [sustained >= line for line in lines]
                durations.append((perf_counter() - start) * 1000)
            measurements.append({
                "shot": sid, "samples": len(t), "duration_ms": float((t[-1] - t[0]) * 1000),
                "p50_ms": float(np.quantile(durations, .5)),
                "p95_ms": float(np.quantile(durations, .95)), "max_ms": float(np.max(durations)),
                "thread_limit": 1, "completed_prefixes": len(state["prefixes"]),
                "includes": "sample ingestion, transform, features, dual source, target fusion, sustain, threshold",
                "excludes": "HDF5 I/O and postshot refitting"})
    return measurements


def final_metrics(rows, baseline, cuts):
    out = {}
    old7 = baseline_rows("old7")
    filters = {
        "dev421": lambda r: True, "first210": lambda r: r["rank"] <= 210,
        "last211": lambda r: r["rank"] > 210, "Q4_last105": lambda r: r["rank"] > 316,
        "ip_lt350kA": lambda r: r["ip_ka"] < 350,
        "ip_ge350kA": lambda r: r["ip_ka"] >= 350}
    for name, predicate in filters.items():
        out[name] = {}
        for mode in rows:
            out[name][mode] = {}
            for pct in rows[mode]:
                group = [r for r in rows[mode][pct] if predicate(r)]
                metric = describe(group)
                metric["paired_WP2"] = block_ci(group, baseline[mode])
                metric["order_x_exposure_paired_auc"] = stratified_auc(group, baseline[mode], cuts)
                metric["order_x_exposure_old7_paired_auc"] = stratified_auc(group, old7[mode], cuts)
                out[name][mode][pct] = metric
    return out


def report(result):
    lines = [
        "# Track 1：输入对齐与缺失感知消融",
        "",
        f"锁定配置：`{result['selected']}`。只用前210炮选型，后211炮从rank210状态单次延续。",
        "A/B共用输入；WP2树、融合、更新节奏、两点持续报警固定。5%/8%阈值统一使用此前已揭盲正常炮。",
        "",
        "|前210炮消融|A AUROC|B AUROC|A @8及时|B @8及时|准入|",
        "|---|---:|---:|---:|---:|---|"]
    for name, entry in result["ablations_first210"].items():
        s = entry["metrics"]
        a, b = s["A"]["8"]["ranking_raw"], s["B"]["8"]["ranking_raw"]
        lines.append(f"|{name}|{a['timely_auroc']:.4f}|{b['timely_auroc']:.4f}|"
                     f"{a['upper_at_fpr']['8']['timely']}/{a['D']}|"
                     f"{b['upper_at_fpr']['8']['timely']}/{b['D']}|{entry['decision']}|")
    lines += ["", "|锁定配置分层|A AUROC|B AUROC|B真实8%及时|B真实FP/N|B Timely Accuracy|",
              "|---|---:|---:|---:|---:|---:|"]
    for name, group in result["selected_metrics"].items():
        a, b = group["A"]["8"], group["B"]["8"]
        aa, ba = a["ranking_raw"]["timely_auroc"], b["ranking_raw"]["timely_auroc"]
        lines.append(f"|{name}|{aa if aa is None else round(aa, 4)}|"
                     f"{ba if ba is None else round(ba, 4)}|{b['Timely_D']}/{b['D']}|"
                     f"{b['FP']}/{b['N']}|{b['timely_accuracy']:.4f}|")
    lines += ["", "|新增通道|J-TEXT样本覆盖|EAST样本覆盖|EAST炮级覆盖|",
              "|---|---:|---:|---:|"]
    for channel in f.CHANNELS[17:]:
        source = result["channel_audit"]["JTEXT_train"]["coverage"][channel]
        target = result["channel_audit"]["EAST_dev421"]["coverage"][channel]
        lines.append(f"|{channel}|{source['sample']:.2%}|{target['sample']:.2%}|{target['shot_any']:.2%}|")
    lines += ["", "|前210炮单线程延迟样本|样本数|p50 ms|p95 ms|max ms|",
              "|---|---:|---:|---:|---:|"]
    for row in result["latency"]:
        lines.append(f"|{row['shot']}|{row['samples']}|{row['p50_ms']:.3f}|"
                     f"{row['p95_ms']:.3f}|{row['max_ms']:.3f}|")
    lines += [
        "", "各5%/8%排序上限、Wilson区间、首报Near/Early/Late/Miss、常规/及时Accuracy、",
        "提前量分位数、margin偏移诊断、配对翻转与连续21炮自举区间、顺序×暴露分层AUROC均见results.json。",
        "", "单位核查：ip转换到A可核对；其余通道只有数值坐标，ne_nG/dx_a等上游公式、零位和极性未认证。",
        "因此step1保留符号并用起段相对asinh代理，没有宣称物理单位换算或真实锁模认证。",
        "五路缺失覆盖率和双域分布在channel_audit；mask-only用于筛查缺失伪信号。",
        "", "原WP2融合账本使用固定源阈值；本轨道采用历史正常炮因果阈值。",
        "配对首报差异同时含校准差异，不能全部归因于输入；原始分排序是输入消融的主要证据。",
        "", "逐炮轨迹保存严格前缀记录高点，足以重算任意破裂时刻前的峰值；逐炮评分摘要保存真实首报。",
        "端到端单流延迟包括已到样本处理与模型/决策，不含磁盘读HDF5或炮后训练。",
        "", "后211炮只运行锁定候选。其余消融仅报告前210；不为补齐表格再次使用后211进行选型。",
        "",
        "协议偏差：首次延迟基准额外读取末炮96887并用最终模型仅计时（521样本），未读取该炮结局、",
        "未用于选型或性能指标。该计时不属于合法延续状态，严格单次后211回放准入应由大脑判定。",
        "已将正式延迟基准限定到前210炮；此偏差保留在results.json，不宣称完全满足严格准入。",
        "",
        "任务给定原分层参考0.8046/0.7918；本轨道按预注册105炮块×前210暴露三分位重新同层配对，",
        "分层定义不同，未将参考数值冒充重现。融合与old7均在同一新分层重算。",
        "", "状态：完成后交回大脑审核，未启动WP3。"]
    lines += ["", (f"验证：{result['verification'].get('pytest', 'pending')}；"
                   f"{result['verification'].get('ruff', 'pending')}。共享文件哈希不变。"),
              "", ("初次实验命令：`PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 "
                   "OPENBLAS_NUM_THREADS=1 python run_track1.py`。LOCK.json存在时拒绝重跑。"),
              ("独立重算：`PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python verify_artifacts.py`；"
               "只读已发账本，无后211性能重放。"),
              ("测试：`PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 "
               "OPENBLAS_NUM_THREADS=1 pytest -q test_causality.py`；`ruff check .`。")]
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")


def run():
    if (ROOT / "LOCK.json").exists():
        raise FileExistsError("selection already locked; refuse a second suffix experiment")
    start = perf_counter()
    data, audit = ApprovedData(), Audit()
    shared_files = ("features.py", "train.py", "protocol.py", "shared.py", "wp1_protocol.json",
                    "wp2_dev_results.json", "dev421_scored.jsonl.gz", "jtext_dual.joblib")
    original_hashes = {name: sha256((BASE / name).read_bytes()).hexdigest() for name in shared_files}
    prefixes = []
    for sid in data.source["train"]:
        _, x = data.read("J-TEXT", sid)
        audit.add("JTEXT_train", x)
        prefixes.append(f.prefix(x))
    coords = f.coordinates(prefixes)
    for sid in data.dev[:210]:
        _, x = data.read("EAST", sid)
        audit.add("EAST_dev421", x)
    ablations = {}
    best = None

    def candidate(name, options, prior=None):
        print(f"START {name} {options}", flush=True)
        if name == "step0_base17":
            original = joblib.load(BASE / "jtext_dual.joblib")
            bundle = {"coordinates": np.column_stack([original["coordinates"], coords[:, 17:]]),
                      "early": original["trees"]["multi17", "early"],
                      "late": original["trees"]["multi17", "late"], "options": options}
        else:
            bundle = train_source(data, options, coords)
        validation = source_validation(data, bundle)
        state = new_state()
        rows = replay(data, data.dev[:210], bundle, state, name)
        metrics = summary(rows)
        passed, reason = (True, {"baseline": True}) if prior is None else accept(metrics, prior["metrics"])
        entry = {"metrics": metrics, "source_val160": validation,
                 "options": options, "decision": "accepted" if passed else "rejected",
                 "reason": reason}
        ablations[name] = entry
        write_json(ROOT / "selection_progress.json", ablations)
        print(f"END {name} AUC A={metrics['A']['8']['ranking_raw']['timely_auroc']:.4f} "
              f"B={metrics['B']['8']['ranking_raw']['timely_auroc']:.4f} {entry['decision']}", flush=True)
        return {"name": name, "bundle": bundle, "state": state, "rows": rows, "metrics": metrics,
                "passed": passed}

    best = candidate("step0_base17", {})
    physical = candidate("step1_phys_aligned17", {"aligned": True}, best)
    if physical["passed"]:
        best = physical
    aligned_best = best
    extra_options = {**best["bundle"]["options"], "extra": True}
    extra = candidate("step2_missing_aware22", extra_options, best)
    mask = candidate("step2_mask_only", {**extra_options, "mask_only": True}, best)
    mask_delta = float(value(extra["metrics"]) - value(mask["metrics"]))
    extra["passed"] = extra["passed"] and mask_delta >= .002
    ablations[extra["name"]]["reason"]["mean_AB_auc_above_mask_only"] = mask_delta
    ablations[extra["name"]]["decision"] = "accepted" if extra["passed"] else "rejected"
    ablations[mask["name"]]["decision"] = "negative_control_only"
    if extra["passed"]:
        best = extra
    evolution = candidate("step3_phys_evolution",
                          {**best["bundle"]["options"], "physical_evolution": True}, best)
    if evolution["passed"]:
        best = evolution
    lock = {"selected": best["name"], "options": best["bundle"]["options"], "rank": 210,
            "dev421_sha256": EXPECTED_HASH, "selection_rule": "PREREGISTRATION.md",
            "preregistration_sha256": sha256((ROOT / "PREREGISTRATION.md").read_bytes()).hexdigest(),
            "first210_metrics": best["metrics"],
            "aligned17_predecessor": aligned_best["name"]}
    with (ROOT / "LOCK.json").open("x") as stream:
        json.dump(lock, stream, indent=2, allow_nan=False)
    joblib.dump({"bundle": best["bundle"], "state": best["state"]}, ROOT / "locked_rank210.joblib", compress=3)
    print(f"LOCKED {best['name']}; opening suffix once", flush=True)
    data.unlock()
    suffix = replay(data, data.dev[210:], best["bundle"], best["state"], best["name"], append=True, audit=audit)
    rows = {m: {p: best["rows"][m][p] + suffix[m][p] for p in ("5", "8")} for m in ("A", "B")}
    baseline = baseline_rows()
    cuts = np.quantile([r["exposure_ms"] for r in rows["B"]["8"][:210]], [1 / 3, 2 / 3]).tolist()
    metrics = final_metrics(rows, baseline, cuts)
    with gzip.open(ROOT / "selected_scored.jsonl.gz", "wt") as stream:
        for i in range(421):
            record = {"rank": i + 1, "shot": data.dev[i],
                      "arms": {m: {p: rows[m][p][i] for p in ("5", "8")} for m in ("A", "B")}}
            stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    result = {
        "status": "completed_pending_brain_review", "selected": best["name"],
        "dev421_sha256": EXPECTED_HASH, "dev421_D_N": [115, 306],
        "selection": lock, "ablations_first210": ablations, "selected_metrics": metrics,
        "channel_audit": audit.report(), "latency": latency(data, best["bundle"], best["state"]),
        "shared_files_unchanged": all(sha256((BASE / n).read_bytes()).hexdigest() == h
                                      for n, h in original_hashes.items()),
        "shared_file_sha256": original_hashes,
        "verification": {"pytest": "pending", "ruff": "pending"},
        "limitations": ["upstream feature extraction and physical units unverified",
                        "WP2 paired issued thresholds differ from current causal calibration",
                        "recorded signals replay, not certified live diagnostic arrival"],
        "wall_seconds": perf_counter() - start}
    joblib.dump({"bundle": best["bundle"], "state": best["state"]}, ROOT / "final_model.joblib", compress=3)
    write_json(ROOT / "results.json", result)
    report(result)
    # Retain compact scored summaries in results; discard rejected experiment trajectories.
    for name in ablations:
        if name != best["name"]:
            (ROOT / f"{name}_issued.jsonl.gz").unlink()
    print(f"COMPLETE {best['name']} wall={result['wall_seconds']:.1f}s", flush=True)
    return result


if __name__ == "__main__":
    sys.modules["run_track1"] = sys.modules[__name__]
    TargetHistory.__module__ = "run_track1"
    with threadpool_limits(limits=4):
        run()

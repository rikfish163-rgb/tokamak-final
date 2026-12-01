"""Frozen prefix experiment, unique lock, and one suffix with paired restore audit."""
import gzip
import importlib.util
import json
import os
import pickle
import subprocess
import sys
from collections import deque
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from engine import (
    BASE,
    ROOT,
    TRACK1,
    OldEngine,
    Stream,
    TrackEngine,
    data,
    f,
    receipt,
    reference,
)
from score_metrics import paired, summary
from threshold import ALPHAS, RULES, Calibration, mask

EXPECTED = "3495cf27a8ec6c8aabf1e7a3427d1f781c4def0febd862faaa9444b4523ddf88"


def write(name, value):
    (ROOT / name).write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n")


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return "Infinity" if value > 0 else "-Infinity" if value < 0 else "NaN"
    return value


def digest(path):
    with path.open("rb") as handle:
        h = sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ids():
    members = json.loads((BASE / "wp1_protocol.json").read_text())[
        "memberships"]["dev_cohort"]["members"]
    assert len(members) == 421 and members == sorted(set(members))
    assert sha256(",".join(map(str, members)).encode()).hexdigest() == EXPECTED
    return members


class Gate:
    def __init__(self):
        self.members = ids()
        self.suffix = False
        self.signals_read = []
        self.outcomes_read = []

    def check(self, sid):
        if sid not in (self.members if self.suffix else self.members[:210]):
            raise ValueError("outside approved data phase")

    def signals(self, sid):
        self.check(sid)
        self.signals_read.append(sid)
        return f.read("EAST", sid)

    def outcome(self, sid):
        self.check(sid)
        self.outcomes_read.append(sid)
        return data.read_outcome("EAST", sid)[1]

    def unlock(self):
        lock = json.loads((ROOT / "LOCK.json").read_text())
        assert lock["rank"] == 210 and lock["state_sha256"] == digest(ROOT / "rank210.joblib")
        verify_freeze()
        self.suffix = True


def freeze():
    if (ROOT / "FROZEN.json").exists():
        raise FileExistsError("source/input already frozen; refuse experiment restart")
    paths = set(ROOT.glob("*.py")) | {ROOT / "PREREGISTRATION.md"}
    # Freeze all imported established source; output files from other workers excluded.
    paths.update(BASE.glob("*.py"))
    paths.update(TRACK1.glob("*.py"))
    paths.update((BASE.parent / "source_retrain").glob("*.py"))
    paths.add(Path(data.__file__))
    paths.update((BASE / "tracks/track3_online_decision").glob("*.py"))
    paths.update([
        BASE / "wp1_protocol.json", BASE / "jtext_dual.joblib",
        BASE.parent / "source_retrain/jtext_histogram.joblib",
        BASE / "source_validation.json", BASE / "dev421_scored.jsonl.gz",
        TRACK1 / "step0_base17_issued.jsonl.gz", TRACK1 / "selected_scored.jsonl.gz",
        BASE / "tracks/track3_online_decision/step3_correct4_trace.jsonl.gz",
        BASE / "tracks/track3_online_decision/locked_config.json",
        data.ROOT / "code/splits/train.txt", data.ROOT / "code/splits/val.txt",
        data.ROOT / "shot_list/J-TEXT/AdvancedTime_J-TEXT.json",
    ])
    val = [int(s) for s in (data.ROOT / "code/splits/val.txt").read_text().split()]
    assert len(val) == 160
    # Raw suffix bytes are fingerprinted only; no signals/outcomes are parsed before lock.
    paths.update(data._path("EAST", sid) for sid in ids())
    paths.update(data._path("J-TEXT", sid) for sid in val)
    write("FROZEN.json", {"sha256": {str(p.relative_to(data.ROOT)): digest(p) for p in sorted(paths)},
                          "dev421_members_sha256": EXPECTED,
                          "input_hash_only_suffix": True, "source_validation_ids": val,
                          "environment": {"OMP_NUM_THREADS": 4, "OPENBLAS_NUM_THREADS": 1,
                                          "CUDA_VISIBLE_DEVICES": ""}})
    print(f"FROZEN {len(paths)} source/config/input files", flush=True)


def verify_freeze():
    frozen = json.loads((ROOT / "FROZEN.json").read_text())
    changed = [path for path, value in frozen["sha256"].items()
               if digest(data.ROOT / path) != value]
    if changed:
        raise ValueError(f"frozen sources/inputs changed: {changed}")
    return True


def load_prefix(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return [json.loads(line) for line in islice(handle, 210)]


def source_setup():
    old = joblib.load(BASE.parent / "source_retrain/jtext_histogram.joblib")
    original = joblib.load(BASE / "jtext_dual.joblib")
    extra_coords = np.stack([np.zeros(5), np.ones(5), np.ones(5)])
    bundle = {"coordinates": np.column_stack([original["coordinates"], extra_coords]),
              "early": original["trees"]["multi17", "early"],
              "late": original["trees"]["multi17", "late"], "options": {}}
    spec = importlib.util.spec_from_file_location(
        "r2_track3_decision", BASE / "tracks/track3_online_decision/decision.py")
    decision = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = decision
    spec.loader.exec_module(decision)
    config = json.loads((BASE / "tracks/track3_online_decision/locked_config.json").read_text())
    curves = []
    val = json.loads((ROOT / "FROZEN.json").read_text())["source_validation_ids"]
    for sid in val:
        t, raw = f.read("J-TEXT", sid)
        grid, matrix = f.batch(t, raw, bundle["coordinates"], source_domain=True)
        z = (bundle["early"].decision_function(matrix)
             + bundle["late"].decision_function(matrix)) / 2
        down = data.read_outcome("J-TEXT", sid)[1]
        if down is None:
            curves.append((t[grid], z))
    track_peaks = [float(reference.sustained(z).max()) for _, z in curves]
    baseline = float(np.median([np.median(z) for _, z in curves]))
    evidence_config = decision.EvidenceConfig(**config["evidence"])
    track3_peaks = [float(decision.Evidence(evidence_config, baseline).batch(t, z).max())
                    for t, z in curves]
    return bundle, old, track_peaks, old["peaks"]["relative"], track3_peaks


def diagnostics(source1, source3):
    traces = {
        "track1_step0": load_prefix(TRACK1 / "step0_base17_issued.jsonl.gz"),
        "track3_correct4": load_prefix(
            BASE / "tracks/track3_online_decision/step3_correct4_trace.jsonl.gz"),
    }
    scored = load_prefix(BASE / "dev421_scored.jsonl.gz")
    outcome = {r["shot"]: r["down"] for r in scored}
    output = {}
    for name, trace in traces.items():
        output[name] = {}
        for rule in RULES:
            cal = Calibration(rule, source1 if name == "track1_step0" else source3)
            rows = {str(a): [] for a in ALPHAS}
            for record in trace:
                if name == "track1_step0":
                    time = np.array(record["trajectory"]["B"]["time"])
                    scores = np.array(record["trajectory"]["B"]["score"])
                else:
                    time, scores = np.array(record["time"]), np.array(record["evidence"])
                down = outcome[record["shot"]]
                for a in ALPHAS:
                    locked = cal.lock(record["rank"], a)
                    row = {**receipt(time, scores, locked), "rank": record["rank"],
                           "shot": record["shot"], "down": down,
                           "eligible": float(scores[mask(time, down)].max(initial=-10000.))}
                    rows[str(a)].append(row)
                cal.reveal(record["rank"], float(scores.max()), down)
            output[name][rule] = {a: {"metrics": summary(r), "rows": r} for a, r in rows.items()}
    write("diagnostics_prefix210.json", output)
    return {name: {rule: {a: value["metrics"] for a, value in by_a.items()}
                   for rule, by_a in candidates.items()} for name, candidates in output.items()}


def ip_before_alarm(t, x, first):
    end = min(t[0] + .1, first) if first is not None else t[0] + .1
    values = np.abs(x[(t <= end) & ((t < first) if first is not None else True), 0])
    values = values[np.isfinite(values)]
    return float(np.median(values) / 1000) if len(values) else None


def grade(record, time, scores, t, x, down, rank, sid):
    return {**record, "rank": rank, "shot": sid, "down": down,
            "eligible": float(scores[mask(time, down)].max(initial=-10000.)),
            "ip_ka": ip_before_alarm(t, x, record["first"])}


def run_shot(track, olds, t, x):
    time, scores, payload = track.issue(t, x)
    issued = {}
    for rule, cal in track.cal.items():
        for alpha in ALPHAS:
            key = f"track1/{rule}/{alpha}"
            issued[key] = (receipt(time, scores, cal.lock(track.rank + 1, alpha)),
                           time, scores, payload)
    for key, old in olds.items():
        ot, oscore, opayload = old.issue(t, x)
        issued[key] = (receipt(ot, oscore, old.cal.lock(old.rank + 1, old.alpha)),
                       ot, oscore, opayload)
    return issued


def reveal(track, olds, issued, down):
    key = next(k for k in issued if k.startswith("track1/"))
    _, time, scores, payload = issued[key]
    track.reveal(time, scores, payload, down)
    for key, old in olds.items():
        record, time, scores, payload = issued[key]
        old.reveal(time, scores, payload, down, record["line"], record["first"])


def closed_prefix(gate, bundle, old_bundle, source1, source_old):
    track = TrackEngine(bundle, source1, RULES)
    olds = {f"old7/{rule}/{a}": OldEngine(old_bundle, source_old, rule, a)
            for rule in RULES for a in ALPHAS}
    rows = {}
    lengths = []
    with gzip.open(ROOT / "prefix210_issued.jsonl.gz", "xt") as stream:
        for rank, sid in enumerate(gate.members[:210], 1):
            t, x = gate.signals(sid)
            lengths.append((len(t), sid))
            issued = run_shot(track, olds, t, x)
            stream.write(json.dumps(json_safe({"rank": rank, "shot": sid,
                                     "arms": {key: v[0] for key, v in issued.items()}}),
                                    allow_nan=False) + "\n")
            stream.flush()
            down = gate.outcome(sid)
            for key, (record, time, scores, _) in issued.items():
                rows.setdefault(key, []).append(grade(record, time, scores, t, x, down, rank, sid))
            reveal(track, olds, issued, down)
            if rank % 20 == 0 or rank == 210:
                print(f"closed prefix sealed {rank}/210", flush=True)
                write("prefix_progress.json", {key: summary(r) for key, r in rows.items()})
    write("prefix210_scored.json", rows)
    near = ("win64", "win96", "exp_decay")

    def selection(rule):
        m = summary(rows[f"track1/{rule}/0.08"])
        feasible = m["FP"] <= 12
        return (feasible, m["Timely"] if feasible else -m["FP"],
                m["timely_accuracy"] if feasible else m["Timely"],
                m["timely_auroc"], -near.index(rule))

    best = max(near, key=selection)
    track.cal = {best: track.cal[best]}
    olds = {key: engine for key, engine in olds.items() if f"/{best}/" in key}
    return best, track, olds, rows, [min(lengths)[1], max(lengths)[1], gate.members[0]]


def checkpoint_signature(track, olds):
    # Value/byte comparison must not depend on pickle memoization or array aliasing.
    h = sha256()

    def visit(value):
        tag = f"{type(value).__module__}.{type(value).__qualname__}"
        h.update(tag.encode() + b"\0")
        if isinstance(value, np.ndarray):
            h.update(str(value.dtype).encode() + str(value.shape).encode())
            h.update(value.tobytes(order="C"))
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                visit(key)
                visit(value[key])
        elif isinstance(value, np.random.Generator):
            visit(value.bit_generator.state)
        elif isinstance(value, (list, tuple, deque)):
            h.update(str(len(value)).encode())
            if isinstance(value, deque):
                visit(value.maxlen)
            for item in value:
                visit(item)
        elif hasattr(value, "__dict__"):
            visit(vars(value))
        else:
            h.update(pickle.dumps(value, protocol=5))
        h.update(b"\xff")

    visit({"track": track, "olds": olds})
    return h.hexdigest()


def suffix(gate, track, olds, rows):
    restored = joblib.load(ROOT / "rank210.joblib")
    rtrack, rolds = restored["track"], restored["olds"]
    assert checkpoint_signature(track, olds) == checkpoint_signature(rtrack, rolds)
    checks = []
    with gzip.open(ROOT / "suffix211_issued.jsonl.gz", "xt") as stream:
        for rank, sid in enumerate(gate.members[210:], 211):
            t, x = gate.signals(sid)
            issued = run_shot(track, olds, t, x)
            restored_issued = run_shot(rtrack, rolds, t, x)
            for key in issued:
                assert issued[key][0] == restored_issued[key][0], (rank, key, "receipt")
                np.testing.assert_array_equal(issued[key][1], restored_issued[key][1])
                np.testing.assert_array_equal(issued[key][2], restored_issued[key][2])
            stream.write(json.dumps(json_safe({"rank": rank, "shot": sid,
                                     "arms": {key: v[0] for key, v in issued.items()}}),
                                    allow_nan=False) + "\n")
            stream.flush()
            down = gate.outcome(sid)
            for key, (record, time, scores, _) in issued.items():
                rows[key].append(grade(record, time, scores, t, x, down, rank, sid))
            reveal(track, olds, issued, down)
            reveal(rtrack, rolds, restored_issued, down)
            a, b = checkpoint_signature(track, olds), checkpoint_signature(rtrack, rolds)
            assert a == b, (rank, "full postshot state")
            checks.append({"rank": rank, "shot": sid, "state_hash": a,
                           "issued_bitwise_equal": True, "complete_state_equal": True})
            if rank % 20 == 0 or rank == 421:
                print(f"single suffix sealed {rank}/421; disk-restore bitwise equal", flush=True)
    write("restore_audit.json", checks)
    return rows


def latency(gate, track, olds, chosen_ids):
    measurements = {}
    for key, engine in [(f"track1/{next(iter(track.cal))}", track), *olds.items()]:
        measurements[key] = []
        for sid in dict.fromkeys(chosen_ids):
            t, x = gate.signals(sid)
            online = Stream(engine)
            durations = []
            cal = next(iter(engine.cal.values())) if isinstance(engine, TrackEngine) else engine.cal
            line = cal.lock(engine.rank + 1, .08 if isinstance(engine, TrackEngine) else engine.alpha)["line"]
            for time, value in zip(t, x, strict=True):
                start = perf_counter()
                emitted = online.push(float(time), value)
                if emitted is not None:
                    _ = emitted >= line
                durations.append((perf_counter() - start) * 1000)
            measurements[key].append({
                "shot": sid, "samples": len(t), "p50_ms": float(np.quantile(durations, .5)),
                "p95_ms": float(np.quantile(durations, .95)), "max_ms": float(max(durations)),
                "includes": "ingestion, trailing features, source/target, sustain, alarm",
                "excludes": "HDF5 I/O, postshot updates, per-shot lock"})
    return measurements


def baselines():
    track = []
    with gzip.open(TRACK1 / "selected_scored.jsonl.gz", "rt") as handle:
        for line in handle:
            record = json.loads(line)
            track.append({**record["arms"]["B"]["8"], "shot": record["shot"]})
    wp2, old = [], []
    with gzip.open(BASE / "dev421_scored.jsonl.gz", "rt") as handle:
        for line in handle:
            record = json.loads(line)
            wp2.append(record["arms"]["B_postshot_learning"]["multi17_dual_fusion"])
            old.append(record["arms"]["B_postshot_learning"]["old7"])
    return track, wp2, old


def final_metrics(rows, best, timings):
    track, wp2, old = baselines()
    groups = {
        "prefix210": lambda r: r["rank"] <= 210,
        "suffix211": lambda r: r["rank"] > 210,
        "Q4_last105": lambda r: r["rank"] >= 317,
        "all421": lambda r: True,
        "ip_lt350kA": lambda r: r["ip_ka"] is not None and r["ip_ka"] < 350,
        "ip_ge350kA": lambda r: r["ip_ka"] is not None and r["ip_ka"] >= 350,
        "ip_unknown": lambda r: r["ip_ka"] is None,
    }
    result = {}
    for key, values in rows.items():
        if f"/{best}/" not in key:
            continue
        result[key] = {}
        for group, keep in groups.items():
            subset = [r for r in values if keep(r)]
            stats = summary(subset)
            stats.update({"shots": [r["shot"] for r in subset],
                          "paired_Track1_original8": paired(subset, track),
                          "paired_WP2_original8": paired(subset, wp2),
                          "paired_old7_original": paired(subset, old),
                          "paired_same_rule_other_model": paired(
                              subset, rows[key.replace("track1/", "old7/") if key.startswith(
                                  "track1/") else key.replace("old7/", "track1/")]),
                          "latency_prefix210_only": timings[f"track1/{best}" if key.startswith(
                              "track1/") else key]})
            result[key][group] = stats
    return result


def report(result):
    lines = [
        "# Round 2 B1：滚动阈值与同规则 old7",
        "", f"唯一锁定规则 `{result['selected_rule']}`；仅按前210真实首报选型。",
        "两个alpha共同锁定规则；后211信号/标签各读取一次，同次逐位验证磁盘恢复与连续状态。",
        "", "|闭环模型/alpha|范围|及时/D|FP/N|Late/Miss|Accuracy|Timely Accuracy|Timely AUROC|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, groups in result["selected_metrics"].items():
        for group in ("prefix210", "suffix211", "Q4_last105", "all421",
                      "ip_lt350kA", "ip_ge350kA"):
            s = groups[group]
            auc = s["timely_auroc"]
            lines.append(f"|{key}|{group}|{s['Timely_D']}|{s['FP_N']}|"
                         f"{s['Late']}/{s['Miss']}|{s['accuracy']:.4f}|"
                         f"{s['timely_accuracy']:.4f}|{auc:.4f}|")
    lines += ["", "Wilson 95% CI、统一末105炮号、逐炮阈值/有效样本数/首报、",
              "相对Track1/WP2/old7原工作点及同规则另一模型翻转，见results.json及scored账本。",
              "原工作点配对是与其既有8%/old7默认阈值比较；5%行也标明该参照，没有伪造旧5%闭环。",
              "", "冷启动前20个正常炮只用源验证峰，随后只用目标正常历史。源峰在各模型评分空间",
              "计算；标签预算相同，原模型训练节奏不同（Track1=16、old7=32），未声称FLOPs相同。",
              "exp_decay使用ESS秩到加权CDF的近似，无严格共形覆盖保证；滚窗在漂移下也不能保证FPR。",
              "样本不足时的无穷阈值在JSON写作字符串Infinity；运行时按数学无穷处理。",
              "ip分层只用起段首100ms、且截断在各模型当前首报之前；缺失另列unknown。",
              "Timely AUROC由真实已发分在严格30ms及时窗内的峰计算；margin AUROC另列。",
              "", "|单流CPU延迟（仅前210代表炮；rank210模型）|炮号|p50 ms|p95 ms|max ms|",
              "|---|---:|---:|---:|---:|"]
    for key, measurements in result["latency"].items():
        for m in measurements:
            lines.append(f"|{key}|{m['shot']}|{m['p50_ms']:.3f}|{m['p95_ms']:.3f}|"
                         f"{m['max_ms']:.3f}|")
    lines += ["", f"验证：{result['verification']}。源码/配置/输入冻结哈希复核一致。",
              (f"前缀8%预算准入：{result['prefix_feasible']}；"
               f"主模型全421/Q4误报预算：{result['target_checks']}。"),
              "完整rank210状态及211个恢复一致记录均保存；完成后停手，未进入WP3。",
              "", ("命令：`PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 "
              "CUDA_VISIBLE_DEVICES='' python run_experiment.py`；"
              "`PYTHONPATH=. pytest -q test_causality.py`；`ruff check .`。"
              "FROZEN/LOCK已存在时拒绝重复实验。")]
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    started = perf_counter()
    freeze()
    gate = Gate()
    with threadpool_limits(limits=1):
        bundle, old_bundle, source1, source_old, source3 = source_setup()
        diag = diagnostics(source1, source3)
        best, track, olds, prefix_rows, timing_ids = closed_prefix(
            gate, bundle, old_bundle, source1, source_old)
        timings = latency(gate, track, olds, timing_ids)
        verify_freeze()
        joblib.dump({"track": track, "olds": olds}, ROOT / "rank210.joblib", compress=3)
        restored = joblib.load(ROOT / "rank210.joblib")
        assert checkpoint_signature(track, olds) == checkpoint_signature(
            restored["track"], restored["olds"])
        lock = {"rank": 210, "rule": best, "alphas": list(ALPHAS),
                "dev421_sha256": EXPECTED, "state_sha256": digest(ROOT / "rank210.joblib"),
                "frozen_manifest_sha256": digest(ROOT / "FROZEN.json"),
                "prefix_metrics": {key: summary(r) for key, r in prefix_rows.items()},
                "source_hashes_reverified": True,
                "complete_feature_history": {"track1": len(track.prefixes),
                                            "old7": {key: len(v.prefixes) for key, v in olds.items()}}}
        with (ROOT / "LOCK.json").open("x") as handle:
            json.dump(json_safe(lock), handle, indent=2, allow_nan=False)
        gate.unlock()
        print(f"LOCK {best}; opening suffix once", flush=True)
        rows = {key: value for key, value in prefix_rows.items() if f"/{best}/" in key}
        rows = suffix(gate, track, olds, rows)
        write("selected_scored.json", rows)
        joblib.dump({"track": track, "olds": olds}, ROOT / "final_state.joblib", compress=3)
        metrics = final_metrics(rows, best, timings)
        for groups in metrics.values():
            for group, expected in (
                ("prefix210", (58, 152)), ("suffix211", (57, 154)),
                ("Q4_last105", (28, 77)), ("all421", (115, 306)),
            ):
                assert (groups[group]["D"], groups[group]["N"]) == expected
    verify_freeze()
    checks = {}
    for name, command in (
        ("pytest", [sys.executable, "-m", "pytest", "-q", "test_causality.py"]),
        ("ruff", ["ruff", "check", "."]),
    ):
        completed = subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
                                   text=True, capture_output=True, check=False)
        (ROOT / f"{name}.log").write_text(completed.stdout + completed.stderr)
        checks[name] = {"exit_code": completed.returncode,
                        "output": (completed.stdout + completed.stderr).strip()}
        print(name, checks[name], flush=True)
    main_metrics = metrics[f"track1/{best}/0.08"]
    result = {
        "selected_rule": best, "dev421_sha256": EXPECTED, "diagnostics_prefix210": diag,
        "prefix_selection": lock["prefix_metrics"], "selected_metrics": metrics,
        "prefix_feasible": main_metrics["prefix210"]["FP"] <= 12,
        "target_checks": {"all421_FP_le24": main_metrics["all421"]["FP"] <= 24,
                          "Q4_FP_le8": main_metrics["Q4_last105"]["FP"] <= 8,
                          "Q4_FP_le6": main_metrics["Q4_last105"]["FP"] <= 6},
        "latency": timings, "verification": checks,
        "frozen_verified_at_start_lock_finish": True,
        "suffix_bitwise_restore_equal_all211": True,
        "suffix_signal_reads": [sid for sid in gate.signals_read if sid in gate.members[210:]],
        "outcome_reads": gate.outcomes_read,
        "wall_seconds": perf_counter() - started,
        "status": "completed; awaiting brain review; WP3 not started",
    }
    assert len(result["suffix_signal_reads"]) == len(set(result["suffix_signal_reads"])) == 211
    assert gate.outcomes_read == gate.members
    write("results.json", result)
    report(result)
    if any(value["exit_code"] for value in checks.values()):
        raise RuntimeError("verification failed; source remains frozen; audit before any rerun")


if __name__ == "__main__":
    main()

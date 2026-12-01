"""Paired summaries and actual single-sample latency measurements."""
from time import perf_counter

import numpy as np

from common import TRACK, f
from decision import Evidence, band
from metrics import paired, stratified, summary
from replay import source_score


def latency(arm, bundle, history, gate):
    rows = arm.rows[:210]
    chosen = [min(rows, key=lambda r: r["exposure_s"]), max(rows, key=lambda r: r["exposure_s"])]
    result = {}
    for label, shot in zip(("short", "long"), chosen, strict=True):
        t, raw = gate.signals(shot["shot"])
        start = perf_counter()
        lines = arm.cal.lock()
        engine = f.OnlineFeatures(bundle["coordinates"], history)
        accumulator = Evidence(arm.config, arm.baseline)
        lock_ms = (perf_counter() - start) * 1000
        samples, endpoints = [], []
        for time, value in zip(t, raw, strict=True):
            start = perf_counter()
            row = engine.push(time, value)
            if row is not None:
                x, source = source_score(bundle, row[None])
                score = arm.model.issue(x, source)[0]
                emitted = accumulator.push(float(time), float(score))
                _ = emitted >= lines[.08][band(value[0])]
            elapsed = (perf_counter() - start) * 1000
            samples.append(elapsed)
            if row is not None:
                endpoints.append(elapsed)
        result[label] = {
            "shot": shot["shot"], "samples": len(samples), "scored_endpoints": len(endpoints),
            "sample_p50_p95_max_ms": [*np.quantile(samples, [.5, .95]).tolist(), max(samples)],
            "endpoint_p50_p95_max_ms": [*np.quantile(endpoints, [.5, .95]).tolist(), max(endpoints)],
            "shot_start_lock_ms": lock_ms, "historical_prefixes": len(history),
            "historical_normal_references": len(arm.model.references), "threads": 1,
        }
    return result


def finish(results, arm, baseline, old, bundle, history, gate):
    rows = arm.rows
    groups = {
        "all421": rows, "prefix210": rows[:210], "suffix211": rows[210:],
        "Q4_last105_rank317": rows[-105:], "Q4_compat106_rank316": rows[-106:],
        "low_ip": [r for r in rows if r["first_band"] == "low"],
        "nonlow_ip": [r for r in rows if r["first_band"] != "low"],
    }
    results["selected"] = {
        "name": arm.name, "groups": {key: summary(value) for key, value in groups.items()},
        "paired_WP2": {key: {str(a): paired(value, baseline, a) for a in (.08, .05)}
                       for key, value in groups.items()},
        "stratified_AUROC": stratified(rows, baseline, old),
        "latency": latency(arm, bundle, history, gate),
        "scale_transitions": arm.model.transitions,
        "rows": rows,
    }
    text = [
        "# Track 3 首版审核报告", "",
        f"仅前210炮选型；锁定 `{arm.name}` 后对后211炮单次延续回放。仅CPU，未读取禁用队列。",
        "开发回放不属于独立测试。排序8%/5%线是事后诊断，真实因果工作点另列。",
        "", "|队列|D/N|及时|Late/Miss|FP|真实FPR|及时AUROC|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, value in results["selected"]["groups"].items():
        o = value["online"]["0.08"]
        auc = value["ranking_raw"]["timely_auroc"]
        text.append(f"|{key}|{o['D']}/{o['N']}|{o['timely']}|{o['Late']}/{o['Miss']}|"
                    f"{o['FP']}|{o['fpr']:.4f}|{auc:.4f}|" if auc is not None else f"|{key}|无双类|")
    text += ["", "所有候选、失败结果、5%工作点、逐炮翻转、连续16炮块2000次自举95%区间、",
             "顺序块×暴露时长分层AUROC、尺度转移及长短炮单流延迟详见 results.json。",
             "完整float64证据轨迹保存在选中 step3 与 suffix 的 gzip 文件；issued回执均先flush后揭盲。",
             "", "选择顺序："]
    for stage in ("step1_evidence_accum", "step2_causal_calibration", "step3_faster_smarter_online"):
        text.append(f"- {stage}: {results[stage]['winner']}")
    text += ["", "边界统一采用 Decimal(str(time)) 严格 >30ms；空及时窗 sentinel=-10000。",
             "ip仅首次可评分端点判档；unknown归入非低流。Q4分别列105与兼容106炮。",
             "尺度对齐参考属于历史重放，不是独立OOF。置信区间不参与选型。",
             "待大脑审核；不开展WP3。"]
    (TRACK / "REPORT.md").write_text("\n".join(text) + "\n")

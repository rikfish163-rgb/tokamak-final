"""Independent adversarial verification audit suite for J-TEXT -> EAST adaptive transfer.

Tests every protocol, integrity, anti-leakage, split-hygiene, export-invariance,
and OOF-recalibration invariant without trusting cached summaries or self-tests.
"""
from __future__ import annotations

import copy
import dataclasses
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from adaptive_transfer.data_io import (
    IDX_QA_PROXY,
    RAW23,
    ShotOutcome,
    ShotSignals,
    load_east_splits,
    read_outcome,
    read_signals,
    sanitize_raw23,
    shot_hdf5_path,
)
from adaptive_transfer.decision_threshold import AlarmConfig, AlarmStateMachine, RegimeConformalPID, ThresholdConfig
from adaptive_transfer.features import OnlineAligner, OnlineFeatureExtractor, STRIDE, batch_extract, get_feature_spec
from adaptive_transfer.memory_bank import MemoryConfig, TargetModelManager, _gbdt_raw_logits
from adaptive_transfer.online_engine import CausalOnlineEngine, EngineConfig, build_or_load_source_bundle

WORKSPACE_ROOT = Path("/home/dianrobot/Fuison-final")
RESULTS_DIR = WORKSPACE_ROOT / "code/adaptive_transfer/results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
EAST_H5_ROOT = WORKSPACE_ROOT / "data/EAST/unified_hdf5"

FORBIDDEN_ISSUED_KEYS = frozenset(
    {
        "is_disrupt",
        "down_time",
        "DownTime",
        "IsDisrupt",
        "outcome_kind",
        "lead_ms",
        "timely_peak",
        "margin_peak",
        "adv_time_ms",
        "refit_happened",
        "recal_n",
        "pre_reveal_sha256",
    }
)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_cfg_sha256(cfg_dict: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _load_v3_final_engine_config() -> EngineConfig:
    raw = json.loads((RESULTS_DIR / "locked_config_v3_final.json").read_text(encoding="utf-8"))
    d = dict(raw["config"])
    d["source_seeds"] = tuple(d["source_seeds"])
    d["source_head_weights"] = tuple(d["source_head_weights"])
    if d.get("margin_fast") is None:
        d["margin_fast"] = float("inf")
    return EngineConfig(**d)


@pytest.fixture(scope="module")
def v3_bundle():
    cfg = _load_v3_final_engine_config()
    return build_or_load_source_bundle(CKPT_DIR, tag="jtext_full_physics_fls", cfg=cfg, force_retrain=False)


@pytest.fixture(scope="module")
def raw_east_hdf5_truth() -> dict[int, dict[str, Any]]:
    """Independently open every raw EAST HDF5 file directly from disk (zero cache)."""
    all_h5 = sorted(EAST_H5_ROOT.rglob("*.hdf5"), key=lambda p: int(p.stem))
    assert len(all_h5) == 2953

    tv_ids = set(map(int, json.loads((WORKSPACE_ROOT / "shot_list/EAST/Disruption_EAST_TV.json").read_text()))) | set(
        map(int, json.loads((WORKSPACE_ROOT / "shot_list/EAST/Non-disruption_EAST_TV.json").read_text()))
    )
    test_ids = set(
        map(int, json.loads((WORKSPACE_ROOT / "code/shot_list/TEST/Disruption_EAST_Test.json").read_text()))
    ) | set(map(int, json.loads((WORKSPACE_ROOT / "code/shot_list/TEST/Non-disruption_EAST_Test.json").read_text())))
    all_ids = {int(p.stem) for p in all_h5}
    unlisted547 = all_ids - tv_ids - test_ids

    def _read_one(p: Path) -> tuple[int, dict[str, Any]]:
        sid = int(p.stem)
        with h5py.File(p, "r") as f:
            is_dis = int(np.asarray(f["meta/IsDisrupt"][()]).reshape(-1)[0]) == 1
            down = float(np.asarray(f["meta/DownTime"][()]).reshape(-1)[0]) if is_dis else None
            ip_ds = f["data/ip"]
            p_len = min(100, int(ip_ds.shape[0]))
            ip_pref = np.asarray(ip_ds[:p_len], dtype=np.float64)
            bt_pref = np.asarray(f["data/Bt"][:p_len], dtype=np.float64)
            ciii_pref = np.asarray(f["data/CIII"][:p_len], dtype=np.float64)
        ip_fin = ip_pref[np.isfinite(ip_pref)]
        ip_init = float(np.median(np.abs(ip_fin))) if len(ip_fin) else float("nan")
        ip_band = "low" if ip_init < 350_000.0 else ("mid" if ip_init < 450_000.0 else "high")
        bt_fault = bool(not np.any(np.isfinite(bt_pref) & (np.abs(bt_pref) > 0.5) & (np.abs(bt_pref) < 5.0)))
        ciii_fault = bool(not np.any(np.isfinite(ciii_pref) & (ciii_pref > -9.5)))
        era = (
            "E1"
            if sid <= 58000
            else ("E2" if sid <= 65300 else ("E3" if sid <= 76000 else ("E4" if sid <= 82000 else "E5")))
        )
        quarter = "Q1" if sid <= 67625 else ("Q2" if sid <= 77758 else ("Q3" if sid <= 87249 else "Q4"))
        return sid, {
            "is_disrupt": is_dis,
            "down_time": down,
            "ip_band": ip_band,
            "bt_fault": bt_fault,
            "ciii_fault": ciii_fault,
            "era": era,
            "quarter": quarter,
            "is_unlisted547": sid in unlisted547,
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        return dict(ex.map(_read_one, all_h5))


# ---------------------------------------------------------------------------
# 1. SHA-256 Ledger Integrity & Seal-Before-Reveal Audit
# ---------------------------------------------------------------------------


def test_manifest_and_sealed_ledgers_integrity():
    """Verify SHA-256 hashes, 1:1 receipt linkage, chronological order, and zero future outcomes in issued files."""
    # Check primary v3_final manifest and archived v2 manifest
    checks = [
        ("MANIFEST.json", "locked_final_results.json", None),
        ("MANIFEST_v2.json", "locked_final_results_v2.json", RESULTS_DIR / "ledgers_v2"),
    ]
    for manifest_name, results_name, ledger_dir_override in checks:
        manifest = json.loads((RESULTS_DIR / manifest_name).read_text(encoding="utf-8"))
        cfg_wrapper = json.loads(Path(manifest["locked_config_path"]).read_text(encoding="utf-8"))
        assert _canonical_cfg_sha256(cfg_wrapper["config"]) == manifest["locked_config_sha256"]

        res_path = RESULTS_DIR / results_name
        assert _file_sha256(res_path) == manifest["locked_final_results_sha256"]
        if manifest_name == "MANIFEST.json":
            assert _file_sha256(res_path) == _file_sha256(RESULTS_DIR / "locked_final_results_v3_final.json")

        assert len(manifest["ledgers"]) == 10
        for sname, info in manifest["ledgers"].items():
            ip = (
                ledger_dir_override / Path(info["issued_path"]).name
                if ledger_dir_override is not None
                else Path(info["issued_path"])
            )
            sp = (
                ledger_dir_override / Path(info["scored_path"]).name
                if ledger_dir_override is not None
                else Path(info["scored_path"])
            )
            assert ip.exists() and sp.exists(), f"missing ledger files for {sname}"
            assert _file_sha256(ip) == info["issued_sha256"], f"issued SHA-256 mismatch on {manifest_name}:{sname}"
            assert _file_sha256(sp) == info["scored_sha256"], f"scored SHA-256 mismatch on {manifest_name}:{sname}"

            with gzip.open(ip, "rt", encoding="utf-8") as fi, gzip.open(sp, "rt", encoding="utf-8") as fs:
                i_lines = fi.readlines()
                s_lines = fs.readlines()

            assert len(i_lines) == len(s_lines) == int(info["n_shots"])
            prev_rank = 0
            prev_shot = -1
            for raw_i, raw_s in zip(i_lines, s_lines, strict=True):
                ri = json.loads(raw_i)
                rs = json.loads(raw_s)
                assert not (FORBIDDEN_ISSUED_KEYS & set(ri.keys())), f"Forbidden future key in issued {sname}: {ri.keys()}"
                assert ri["shot"] == rs["shot"]
                assert ri["rank"] == rs["rank"]
                assert ri["rank"] > prev_rank
                assert ri["shot"] > prev_shot
                prev_rank = ri["rank"]
                prev_shot = ri["shot"]
                assert ri["alarm_time"] == rs["alarm_time"]
                assert ri["threshold"] == rs["threshold"]
                assert ri["is_warmup"] is False and rs["is_warmup"] is False
                expected_hash = hashlib.sha256(raw_i.rstrip("\n").encode("utf-8")).hexdigest()
                assert rs["pre_reveal_sha256"] == expected_hash

    # Verify per-stream config_sha256 in locked_final_results.json matches locked_config_v3_final.json exactly
    locked_res = json.loads((RESULTS_DIR / "locked_final_results.json").read_text(encoding="utf-8"))
    base_cfg = _load_v3_final_engine_config()
    for sname, sdata in locked_res["streams"].items():
        stream_cfg = dataclasses.replace(
            base_cfg,
            name=f"{base_cfg.name}__{sname}",
            trim_start_sec=sdata["trim_start_sec"],
        )
        assert stream_cfg.config_sha256() == sdata["config_sha256"], f"Config drift on stream {sname}"


# ---------------------------------------------------------------------------
# 2. Independent Raw-HDF5 Exact-Decimal Metric Recomputation
# ---------------------------------------------------------------------------


def _independent_classify(alarm_time: float | None, is_dis: bool, down_time: float | None) -> tuple[str, float | None]:
    if not is_dis:
        return ("FP" if alarm_time is not None else "TN"), None
    if alarm_time is None:
        return "Miss", None
    da = Decimal(str(float(alarm_time)))
    dd = Decimal(str(float(down_time)))
    if da > dd:
        return "Miss", None
    lead_sec = dd - da
    lead_ms = float(lead_sec * Decimal("1000"))
    if lead_sec > Decimal("0.030"):
        return ("Near" if lead_ms <= 3000.0 else "Early"), lead_ms
    return "Late", lead_ms


def _independent_summarize(rows: list[dict[str, Any]], truth: dict[int, dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    y, peaks, margins, leads = [], [], [], []
    for r in rows:
        rm = truth[r["shot"]]
        knd, lms = _independent_classify(r["alarm_time"], rm["is_disrupt"], rm["down_time"])
        counts[knd] += 1
        y.append(rm["is_disrupt"])
        peaks.append(float(r["timely_peak"]))
        margins.append(float(r["margin_peak"]))
        if knd in ("Near", "Early") and lms is not None:
            leads.append(lms)
    d = counts["Near"] + counts["Early"] + counts["Late"] + counts["Miss"]
    n = counts["FP"] + counts["TN"]
    tp = counts["Near"] + counts["Early"]
    return {
        "total": d + n,
        "D": d,
        "N": n,
        "timely_tp": tp,
        "near_tp": counts["Near"],
        "early_tp": counts["Early"],
        "late": counts["Late"],
        "miss": counts["Miss"],
        "fp": counts["FP"],
        "tn": counts["TN"],
        "operational_tpr": (tp / d) if d else None,
        "near_tpr": (counts["Near"] / d) if d else None,
        "early_rate": (counts["Early"] / d) if d else None,
        "fpr": (counts["FP"] / n) if n else None,
        "timely_auroc": float(roc_auc_score(y, peaks)) if (d > 0 and n > 0) else None,
        "timely_ap": float(average_precision_score(y, peaks)) if (d > 0 and n > 0) else None,
        "margin_auroc": float(roc_auc_score(y, margins)) if (d > 0 and n > 0) else None,
        "median_lead_ms": float(np.median(leads)) if leads else None,
    }


def _assert_metric_close(actual: Any, expected: Any, label: str, tol: float = 1e-12) -> None:
    if actual is None and expected is None:
        return
    assert actual is not None and expected is not None, f"None mismatch on {label}: {actual} vs {expected}"
    if isinstance(actual, int) and isinstance(expected, int):
        assert actual == expected, f"Int mismatch on {label}: {actual} vs {expected}"
    else:
        assert abs(float(actual) - float(expected)) <= tol, f"Float mismatch on {label}: {actual} vs {expected}"


def test_independent_raw_hdf5_metric_recomputation(raw_east_hdf5_truth):
    """Recompute every metric across all 10 streams directly from raw HDF5 + pre-reveal issued ledgers."""
    locked = json.loads((RESULTS_DIR / "locked_final_results.json").read_text(encoding="utf-8"))
    manifest = json.loads((RESULTS_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    splits = load_east_splits()

    expected_rosters = {
        "dev421": splits["dev421"],
        "balanced360": splits["balanced360"],
        "S4_test723_cold": splits["S4_test723_cold"],
        "S1_unseen2172": splits["S1_unseen2172"],
        "S2_ext2593": splits["S2_ext2593"],
        "S3_all2953": splits["S3_all2953"],
        "S1_unseen2172_trim3s": splits["S1_unseen2172"],
        "S2_ext2593_trim3s": splits["S2_ext2593"],
        "S2_ext2593_no_sup110_warm": splits["S2_ext2593_no_sup110"],
        "balanced360_warm_sup110": splits["balanced360"],
    }
    assert set(locked["streams"].keys()) == set(expected_rosters.keys())

    for sname, sdata in locked["streams"].items():
        ip = Path(manifest["ledgers"][sname]["issued_path"])
        sp = Path(manifest["ledgers"][sname]["scored_path"])
        rows: list[dict[str, Any]] = []
        with gzip.open(ip, "rt", encoding="utf-8") as fi, gzip.open(sp, "rt", encoding="utf-8") as fs:
            for raw_i, raw_s in zip(fi, fs, strict=True):
                ri = json.loads(raw_i)
                rs = json.loads(raw_s)
                sid = int(ri["shot"])
                rm = raw_east_hdf5_truth[sid]
                assert rs["is_disrupt"] == rm["is_disrupt"]
                if rm["is_disrupt"]:
                    assert float(rs["down_time"]) == float(rm["down_time"])
                else:
                    assert rs["down_time"] is None
                knd, _ = _independent_classify(ri["alarm_time"], rm["is_disrupt"], rm["down_time"])
                assert rs["outcome_kind"] == knd
                rows.append(
                    {
                        "shot": sid,
                        "alarm_time": ri["alarm_time"],
                        "timely_peak": rs["timely_peak"],
                        "margin_peak": rs["margin_peak"],
                    }
                )

        assert [r["shot"] for r in rows] == expected_rosters[sname]

        ind = _independent_summarize(rows, raw_east_hdf5_truth)
        rep = sdata["metrics"]
        for k in (
            "total",
            "D",
            "N",
            "timely_tp",
            "near_tp",
            "early_tp",
            "late",
            "miss",
            "fp",
            "tn",
            "operational_tpr",
            "near_tpr",
            "early_rate",
            "fpr",
            "timely_auroc",
            "timely_ap",
            "median_lead_ms",
        ):
            _assert_metric_close(ind[k], rep[k], f"{sname}.{k}")
        _assert_metric_close(ind["margin_auroc"], rep["margin_ranking"]["timely_auroc"], f"{sname}.margin_auroc")

        if "trim3s" in sname:
            det_rows = [
                r
                for r in rows
                if (not raw_east_hdf5_truth[r["shot"]]["is_disrupt"])
                or (raw_east_hdf5_truth[r["shot"]]["down_time"] > 3.030)
            ]
            ind_det = _independent_summarize(det_rows, raw_east_hdf5_truth)
            rep_det = sdata["trimmed_detectable_metrics"]
            for k in ("total", "D", "N", "timely_tp", "near_tp", "early_tp", "late", "miss", "fp", "tn", "operational_tpr", "fpr", "timely_auroc"):
                _assert_metric_close(ind_det[k], rep_det[k], f"{sname}.det.{k}")

        # Verify all required subgroups
        for sg_name, fn in (
            ("by_era", lambda m: m["era"]),
            ("by_ip_band", lambda m: m["ip_band"]),
            ("by_bt_fault", lambda m: "bt_fault" if m["bt_fault"] else "bt_valid"),
            ("by_ciii_fault", lambda m: "ciii_fault" if m["ciii_fault"] else "ciii_valid"),
        ):
            buckets: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                buckets.setdefault(fn(raw_east_hdf5_truth[r["shot"]]), []).append(r)
            assert set(buckets.keys()) == set(rep["subgroups"][sg_name].keys())
            for g, g_rows in buckets.items():
                ig = _independent_summarize(g_rows, raw_east_hdf5_truth)
                rg = rep["subgroups"][sg_name][g]
                for k in ("total", "D", "N", "timely_tp", "near_tp", "early_tp", "late", "miss", "fp", "tn", "operational_tpr", "fpr", "timely_auroc"):
                    _assert_metric_close(ig[k], rg[k], f"{sname}.{sg_name}.{g}.{k}")

        # Verify TV/TEST-only clean cohort
        tv_test_rows = [r for r in rows if not raw_east_hdf5_truth[r["shot"]]["is_unlisted547"]]
        itvt = _independent_summarize(tv_test_rows, raw_east_hdf5_truth)
        rtvt = rep["provenance_splits"]["TV_TEST_only"]
        for k in ("total", "D", "N", "timely_tp", "near_tp", "early_tp", "late", "miss", "fp", "tn", "operational_tpr", "fpr", "timely_auroc"):
            _assert_metric_close(itvt[k], rtvt[k], f"{sname}.TV_TEST_only.{k}")


# ---------------------------------------------------------------------------
# 3. Split-Disjointness Hygiene Audit
# ---------------------------------------------------------------------------


def test_split_disjointness_strict():
    """Verify every required split disjointness invariant on both split loaders and sealed ledgers."""
    splits = load_east_splits()
    dev421 = set(splits["dev421"])
    s1 = set(splits["S1_unseen2172"])
    test723 = set(splits["S4_test723_cold"])
    bal360 = set(splits["balanced360"])
    sup110 = set(splits["support110"])
    s2_no_sup = set(splits["S2_ext2593_no_sup110"])
    all2953 = set(splits["S3_all2953"])

    assert dev421.isdisjoint(s1)
    assert dev421.isdisjoint(test723)
    assert dev421.isdisjoint(bal360)
    assert sup110.isdisjoint(bal360)
    assert sup110.isdisjoint(s2_no_sup)
    assert bal360.isdisjoint(s1)
    assert (s1 | dev421 | bal360) == all2953
    assert len(s1) + len(dev421) + len(bal360) == len(all2953) == 2953

    # Also verify directly from the sealed S2_ext2593_no_sup110_warm and balanced360_warm_sup110 ledgers
    manifest = json.loads((RESULTS_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    for key in ("S2_ext2593_no_sup110_warm", "balanced360_warm_sup110"):
        ip = Path(manifest["ledgers"][key]["issued_path"])
        with gzip.open(ip, "rt", encoding="utf-8") as fi:
            ledger_shots = {int(json.loads(line)["shot"]) for line in fi}
        assert ledger_shots.isdisjoint(sup110), f"Warm-start support110 leaked into evaluated ledger {key}!"


# ---------------------------------------------------------------------------
# 4. Cross-Shot Future-Tamper Invariance on Full v3_final CausalOnlineEngine
# ---------------------------------------------------------------------------


def test_cross_shot_future_tamper_invariance_v3_final(monkeypatch):
    """Mutate shot k+1's waveforms AND outcome; assert all shots <= k are bit-identical."""
    cfg = _load_v3_final_engine_config()
    # Select 26 chronological dev421 shots containing >= 8 disruptions & >= 8 normals to trigger real refit + recal
    splits = load_east_splits()
    dev = splits["dev421"]
    dis_s, norm_s = [], []
    for sid in dev:
        out = read_outcome("EAST", sid)
        if out.is_disrupt and len(dis_s) < 10:
            dis_s.append(sid)
        elif (not out.is_disrupt) and len(norm_s) < 16:
            norm_s.append(sid)
        if len(dis_s) == 10 and len(norm_s) == 16:
            break
    mini_stream = sorted(dis_s + norm_s)
    k_idx = 22  # 0-based: mutate shot k+1 (index 23) AFTER a refit has already occurred!
    tamper_sid = mini_stream[k_idx + 1]

    # Run clean baseline with a fresh SourceBundle (matching stage_locked_eval per-stream isolation)
    bundle_clean = build_or_load_source_bundle(
        CKPT_DIR, tag="jtext_full_physics_fls", cfg=cfg, force_retrain=False
    )
    eng_clean = CausalOnlineEngine(bundle_clean, cfg)
    res_clean = eng_clean.run_stream(mini_stream)
    assert res_clean["runtime"]["n_refits"] >= 1, "Mini-stream must trigger at least one real refit!"

    # Build adversarial tampered cache & outcome reader that corrupts shot k+1 (index 23)
    orig_load_signals = eng_clean.cache.load_signals

    class _TamperedCache:
        def load_signals(self, device: str, shot: int, *, trim_start_sec=None):
            sig = orig_load_signals(device, shot, trim_start_sec=trim_start_sec)
            if int(shot) == tamper_sid:
                sig_mut = copy.deepcopy(sig)
                sig_mut.values = sig_mut.values * 50.0 + 999.0
                sig_mut.ip_A = sig_mut.ip_A * 0.1
                return sig_mut
            return sig

    import adaptive_transfer.online_engine as oe_mod

    orig_read_outcome = oe_mod.read_outcome

    def _tampered_read_outcome(device: str, shot: int, *, data_root=None) -> ShotOutcome:
        out = orig_read_outcome(device, shot, data_root=data_root)
        if int(shot) == tamper_sid:
            if out.is_disrupt:
                return ShotOutcome(device=device, shot=int(shot), is_disrupt=False, down_time=None, adv_time_ms=None)
            return ShotOutcome(device=device, shot=int(shot), is_disrupt=True, down_time=2.5, adv_time_ms=50.0)
        return out

    monkeypatch.setattr(oe_mod, "read_outcome", _tampered_read_outcome)
    bundle_tampered = build_or_load_source_bundle(
        CKPT_DIR, tag="jtext_full_physics_fls", cfg=cfg, force_retrain=False
    )
    eng_tampered = CausalOnlineEngine(bundle_tampered, cfg, cache=_TamperedCache())
    res_tampered = eng_tampered.run_stream(mini_stream)

    # Every shot <= k (indices 0..k_idx) MUST have bit-identical sealed predictions!
    for i in range(k_idx + 1):
        ic = res_clean["issued_records"][i]
        it = res_tampered["issued_records"][i]
        for field in (
            "rank",
            "shot",
            "alarm_time",
            "threshold",
            "ip_band_causal",
            "shot_peak",
            "alpha_eff",
            "alpha_eff_band",
            "model_version",
            "mix",
            "scores_sha256",
        ):
            assert ic[field] == it[field], f"Future tamper leaked into shot index {i} ({ic['shot']}) field {field}!"

    # Sanity check: tampering shot k+1 DID change shot k+1's scores_sha256!
    assert (
        res_clean["issued_records"][k_idx + 1]["scores_sha256"]
        != res_tampered["issued_records"][k_idx + 1]["scores_sha256"]
    )


# ---------------------------------------------------------------------------
# 5. Intra-Shot Prefix-Truncation Invariance on Real EAST Fault Shots
# ---------------------------------------------------------------------------


def _read_raw_hdf5_truncated(shot: int, t_cut: int | None) -> ShotSignals:
    """Read raw HDF5 channels, truncate BEFORE sanitize_raw23, and build ShotSignals."""
    path = shot_hdf5_path("EAST", shot)
    with h5py.File(path, "r") as f:
        data_grp = f["data"]
        rate = float(np.asarray(data_grp["ip"].attrs["SampleRate"]).reshape(-1)[0])
        start = float(np.asarray(data_grp["ip"].attrs["StartTime"]).reshape(-1)[0])
        n_raw = int(data_grp["ip"].shape[0])
        n_use = n_raw if t_cut is None else min(n_raw, int(t_cut))
        raw = np.empty((n_use, len(RAW23)), dtype=np.float64)
        for c, key in enumerate(RAW23):
            raw[:, c] = data_grp[key][:n_use]

    times = start + np.arange(n_use, dtype=np.float64) / rate
    values, available, masks = sanitize_raw23("EAST", raw)
    ip_A = values[:, RAW23.index("ip")].copy()
    return ShotSignals(
        device="EAST",
        shot=int(shot),
        times=times,
        values=values,
        available=available,
        masks=masks,
        ip_A=ip_A,
        rate=rate,
        start_time=start,
        meta={},
    )


def test_intra_shot_prefix_truncation_invariance_real_fault_shots(v3_bundle):
    """Truncate real CIII=-10V, Bt<0.5T, xuv_ratio NaN/Inf, and clean shots at T_cut; assert max_abs_diff < 1e-5."""
    cfg = _load_v3_final_engine_config()
    eng = CausalOnlineEngine(v3_bundle, cfg)
    # Warm up engine with 24 dev421 shots so target GBDT + neural adapter + proto + per-shot + intra are ALL active!
    splits = load_east_splits()
    dis_s, norm_s = [], []
    for sid in splits["dev421"]:
        out = read_outcome("EAST", sid)
        if out.is_disrupt and len(dis_s) < 10:
            dis_s.append(sid)
        elif (not out.is_disrupt) and len(norm_s) < 14:
            norm_s.append(sid)
        if len(dis_s) == 10 and len(norm_s) == 14:
            break
    warm_res = eng.run_stream(sorted(dis_s + norm_s))
    assert warm_res["runtime"]["n_refits"] >= 1

    # Real EAST fault shots verified directly in HDF5:
    #   64773, 64775 -> CIII = -10V fault
    #   55061, 55197 -> Bt < 0.5T fault
    #   55093        -> Bt < 0.5T fault + xuv_ratio NaN/Inf
    #   55854        -> xuv_ratio NaN/Inf
    #   54094        -> clean mid-Ip disruptive shot
    fault_shots = [64773, 64775, 55061, 55197, 55093, 55854, 54094]
    lock_info = eng.thresh.lock(eng._rank + 1, ip_band="unknown")

    for sid in fault_shots:
        sig_full = _read_raw_hdf5_truncated(sid, None)
        pred_full = eng._score_single_shot_causal(sig_full, lock_info)
        for t_cut in (20, 150, 600):
            sig_cut = _read_raw_hdf5_truncated(sid, t_cut)
            pred_cut = eng._score_single_shot_causal(sig_cut, lock_info)
            n_g = len(pred_cut["times_grid"])
            assert n_g > 0
            assert np.array_equal(pred_cut["times_grid"], pred_full["times_grid"][:n_g])
            diff = float(np.max(np.abs(pred_cut["final_scores"] - pred_full["final_scores"][:n_g])))
            assert diff < 1e-5, f"Prefix-truncation leak on shot {sid} at T_cut={t_cut}: max_abs_diff={diff:.2e}"
            # Verify alarm agreement for alarms occurring <= T_cut
            t_last = float(pred_cut["times_grid"][-1])
            fa_full = pred_full["first_alarm"]
            fa_cut = pred_cut["first_alarm"]
            if fa_full is not None and fa_full <= t_last + 1e-12:
                assert fa_cut == pytest.approx(fa_full, abs=1e-12), f"Alarm mismatch on shot {sid} T_cut={t_cut}"
            else:
                assert fa_cut is None, f"Spurious truncated alarm on shot {sid} T_cut={t_cut}: {fa_cut}"


# ---------------------------------------------------------------------------
# 6. Export-Artifact Invariance (1.454x qa_proxy scale + StartTime shift)
# ---------------------------------------------------------------------------


def test_export_artifact_invariance_qa_scale_and_start_time():
    """Scale qa_proxy by 1.454x AND shift StartTime by +17.5s; assert identical model predictions."""
    cfg = _load_v3_final_engine_config()
    spec = get_feature_spec()
    non_qa_mask = np.array(["qa_log_ratio" not in nm for nm in spec.feature_names], dtype=bool)
    bundle = build_or_load_source_bundle(CKPT_DIR, tag="jtext_full_physics_fls", cfg=cfg, force_retrain=False)
    eng = CausalOnlineEngine(bundle, cfg)
    # Test both cold-start (source+neural) and post-refit (full target stack)
    splits = load_east_splits()
    dis_s, norm_s = [], []
    for sid in splits["dev421"]:
        out = read_outcome("EAST", sid)
        if out.is_disrupt and len(dis_s) < 9:
            dis_s.append(sid)
        elif (not out.is_disrupt) and len(norm_s) < 13:
            norm_s.append(sid)
        if len(dis_s) == 9 and len(norm_s) == 13:
            break

    test_shots = [54094, 64773, 55854]
    shift_sec = 17.5
    qa_scale = 1.454
    # Use a 1e-6 ms epsilon-guarded copy of AlarmStateMachine to check exact alarm invariance
    # independent of IEEE-754 1.7e-12 ms mantissa rounding right at elapsed_ms == 40.0 ms.
    alarm_eps = AlarmStateMachine(
        dataclasses.replace(cfg.to_alarm_config(), startup_guard_ms=cfg.startup_guard_ms - 1e-6)
    )

    for phase in ("cold_start", "post_refit"):
        if phase == "post_refit":
            res = eng.run_stream(sorted(dis_s + norm_s))
            assert res["runtime"]["n_refits"] >= 1
        lock_info = eng.thresh.lock(eng._rank + 1, ip_band="unknown")

        for sid in test_shots:
            sig_base = read_signals("EAST", sid)
            sig_mod = copy.deepcopy(sig_base)
            sig_mod.values[:, IDX_QA_PROXY] = (sig_mod.values[:, IDX_QA_PROXY].astype(np.float64) * qa_scale).astype(
                np.float32
            )
            sig_mod.times = sig_mod.times + shift_sec
            sig_mod.start_time = sig_mod.start_time + shift_sec
            sig_mod.meta["start_time"] = sig_mod.meta["start_time"] + shift_sec

            p_base = eng._score_single_shot_causal(sig_base, lock_info)
            p_mod = eng._score_single_shot_causal(sig_mod, lock_info)

            # Non-qa features must be bit-identical (zero StartTime or cross-channel leak)
            nan_b = np.isnan(p_base["X"])
            nan_m = np.isnan(p_mod["X"])
            assert np.array_equal(nan_b, nan_m)
            non_qa_valid = (~nan_b) & non_qa_mask[None, :]
            assert float(np.max(np.abs(p_base["X"][non_qa_valid] - p_mod["X"][non_qa_valid]))) == 0.0
            # qa_log_ratio features invariant up to float32 scaling rounding amplified by volatility ratio
            qa_valid = (~nan_b) & (~non_qa_mask[None, :])
            if np.any(qa_valid):
                assert float(np.max(np.abs(p_base["X"][qa_valid] - p_mod["X"][qa_valid]))) < 1e-3

            # Model predictions (final_scores & shot_peak) must be invariant!
            sc_diff = float(np.max(np.abs(p_base["final_scores"] - p_mod["final_scores"])))
            assert sc_diff < 1e-4, f"{phase} shot {sid} score diff={sc_diff}"
            assert abs(p_base["shot_peak"] - p_mod["shot_peak"]) < 1e-4

            # Relative alarm time (alarm - start_time) must be identical under epsilon-safe startup boundary
            fa_b = alarm_eps.first_alarm(p_base["times_grid"], p_base["final_scores"], p_base["thresh_vec"])
            fa_m = alarm_eps.first_alarm(p_mod["times_grid"], p_mod["final_scores"], p_mod["thresh_vec"])
            if fa_b is None:
                assert fa_m is None
            else:
                assert fa_m is not None
                rel_b = fa_b - sig_base.times[0]
                rel_m = fa_m - sig_mod.times[0]
                assert abs(rel_b - rel_m) < 1e-9


# ---------------------------------------------------------------------------
# 7. OOF Recalibration Verification (Never Score Buffered Training Shots In-Sample)
# ---------------------------------------------------------------------------


def test_oof_recalibration_never_scores_training_shots_in_sample():
    """Verify RegimeConformalPID.recalibrate() scores every buffered training shot strictly via held-out OOF fold."""
    rng = np.random.default_rng(42)
    n_feat = 20
    n_emb = 8
    src_idx = np.arange(n_feat, dtype=int)
    core_idx = np.arange(10, dtype=int)

    mem_cfg = MemoryConfig(
        min_support_per_class=8,
        refit_every_early=16,
        use_scoral=False,
        use_proto_mem=True,
        use_per_shot_corr=True,
        use_neural_hybrid=True,
        use_oof_stacking=True,
        n_jobs=1,
        seed=137,
    )
    mgr = TargetModelManager(source_safe_idx=src_idx, core_idx=core_idx, source_anchor_data=None, cfg=mem_cfg)
    alarm = AlarmStateMachine(AlarmConfig(mode="envelope", persist_m=2, persist_n=2))
    pid = RegimeConformalPID(
        source_normal_peaks=np.linspace(-1.0, 1.0, 20),
        alarm_machine=alarm,
        config=ThresholdConfig(use_version_recal=True, recal_n_segments=3, recal_seg_len=6),
    )

    # Feed 24 synthetic shots (12 disruptive, 12 normal) with distinct per-shot offsets to trigger refit
    for rank in range(1, 25):
        sid = 90000 + rank
        is_dis = (rank % 2 == 0)
        t = np.arange(40, dtype=np.float64) * 0.005
        # Give each shot a unique learnable signature so in-sample tree != OOF fold tree!
        X = rng.normal(0.0, 1.0, size=(40, n_feat)).astype(np.float32)
        if is_dis:
            X[-15:, :5] += 2.5
        else:
            X[:, :5] -= 0.5
            X[15:25, rank % n_feat] += 3.0  # shot-specific normal artifact
        aux5 = rng.normal(0.0, 0.5, size=(40, 5)).astype(np.float32)
        emb = rng.normal(1.0 if is_dis else -1.0, 0.8, size=(40, n_emb)).astype(np.float32)
        scores, comps = mgr.score_shot(X, aux=aux5, embeddings=emb, ip_band="mid")
        aux6 = np.column_stack([aux5, comps["intra"].astype(np.float32)])
        env = alarm.compute_envelope(t, scores)
        peak = alarm.shot_critical_threshold(t, scores)

        pid.reveal(
            rank=rank,
            peak=peak,
            is_disrupt=is_dis,
            triggered=False,
            ip_band="mid",
            shot_id=sid,
            times=t if not is_dis else None,
            scores=scores if not is_dis else None,
            X=X if not is_dis else None,
            aux=aux6 if not is_dis else None,
            embeddings=emb if not is_dis else None,
        )
        upd = mgr.reveal_and_update(
            shot_id=sid,
            rank=rank,
            times=t,
            X=X,
            down_time=(float(t[-1]) + 0.05 if is_dis else None),
            issued_envelope=env,
            first_alarm=None,
            threshold=2.0,
            outcome_kind=("Miss" if is_dis else "TN"),
            ip_band="mid",
            era="E5",
            aux=aux5,
            embeddings=emb,
        )

    assert mgr.target_tree_ is not None
    assert mgr._oof_trees is not None and len(mgr._oof_fold_map) >= 16

    # Spy on which tree is called when RegimeConformalPID.recalibrate() runs!
    orig_full_tree = mgr.target_tree_
    orig_oof_0, orig_oof_1 = mgr._oof_trees

    full_tree_called_on_training_shots = False
    oof_fold_calls = {0: 0, 1: 0}
    recal_scorer = mgr.make_recal_scorer(ip_band="unknown")

    # Instrument recalibration directly to verify every training shot is routed to its held-out OOF fold
    buffered_entries = [e for e in pid._normals if e.X_concat is not None and len(e.X_concat) > 0]
    assert len(buffered_entries) >= 8

    seen_training_normals = [e for e in buffered_entries if e.shot_id in mgr._oof_fold_map]
    assert len(seen_training_normals) >= 8

    # Check 1: Verify full tree is NOT called if all recalibration shots are in _oof_fold_map
    class _ForbiddenTreeProxy:
        def __getattr__(self, item):
            nonlocal full_tree_called_on_training_shots
            if item in ("predict", "predict_proba", "decision_function"):
                full_tree_called_on_training_shots = True
                raise AssertionError("IN-SAMPLE LEAK: full target_tree_ was invoked on buffered training shots!")
            return getattr(orig_full_tree, item)

    mgr.target_tree_ = _ForbiddenTreeProxy()
    try:
        # Restrict test check to buffered entries that are in _oof_fold_map
        X_tr = np.concatenate([e.X_concat for e in seen_training_normals], axis=0)
        aux_tr = np.concatenate([e.aux_concat for e in seen_training_normals], axis=0)
        emb_tr = np.concatenate([e.emb_concat for e in seen_training_normals], axis=0)
        sids_tr = np.concatenate(
            [np.full(len(e.X_concat), int(e.shot_id), dtype=np.int64) for e in seen_training_normals], axis=0
        )
        # Calling recal_scorer MUST NOT touch full target_tree_ at all!
        oof_recal_scores = recal_scorer(X_tr, aux_tr, emb_tr, sids_tr)
        assert not full_tree_called_on_training_shots
    finally:
        mgr.target_tree_ = orig_full_tree

    # Check 2: Verify exact OOF fold routing produces DIFFERENT GBDT logits from in-sample target_tree_
    # and EXACTLY matches _oof_trees[fold] for every shot!
    in_sample_gbdt = _gbdt_raw_logits(orig_full_tree, X_tr)
    expected_oof_gbdt = np.empty(len(X_tr), dtype=np.float64)
    for i, sid in enumerate(sids_tr):
        f_id = mgr._oof_fold_map[int(sid)]
        oof_fold_calls[f_id] += 1
        expected_oof_gbdt[i] = _gbdt_raw_logits(mgr._oof_trees[f_id], X_tr[i : i + 1])[0]

    _, comps_recal = mgr._combine_scores(
        X_tr, aux=aux_tr[:, :5], embeddings=emb_tr, ip_band="unknown", shot_ids=sids_tr, is_recal=True
    )
    assert np.allclose(comps_recal["target_gbdt"], expected_oof_gbdt, atol=1e-12)
    assert not np.allclose(comps_recal["target_gbdt"], in_sample_gbdt, atol=1e-6)
    assert oof_fold_calls[0] > 0 and oof_fold_calls[1] > 0

    # Check 3: Full RegimeConformalPID.recalibrate() succeeds and updates all buffered entries cleanly
    n_updated = pid.recalibrate(recal_scorer, model_version=mgr.version)
    assert n_updated == len(buffered_entries)
    assert len(oof_recal_scores) == len(X_tr)


# ---------------------------------------------------------------------------
# 8. Streaming OnlineFeatureExtractor vs batch_extract Parity on Fault Shots
# ---------------------------------------------------------------------------


def test_online_feature_extractor_batch_parity_real_fault_shots(v3_bundle):
    """Verify sample-by-sample OnlineFeatureExtractor matches batch_extract on real fault shots."""
    cfg = _load_v3_final_engine_config()
    aligner = v3_bundle.make_aligner(cfg)

    for sid in (64775, 55093, 54094):
        sig = read_signals("EAST", sid)
        # Check first 400 ms (80 grid steps) for fast exact streaming parity
        n_steps = min(400, len(sig.times))
        sig_sub = ShotSignals(
            device=sig.device,
            shot=sig.shot,
            times=sig.times[:n_steps],
            values=sig.values[:n_steps],
            available=sig.available[:n_steps],
            masks={k: v[:n_steps] for k, v in sig.masks.items()},
            ip_A=sig.ip_A[:n_steps],
            rate=sig.rate,
            start_time=sig.start_time,
            meta=sig.meta,
        )
        res_batch = batch_extract(sig_sub, aligner=aligner, align=cfg.use_align, stride=STRIDE, return_seq=True)
        ext = OnlineFeatureExtractor(aligner=aligner, align=cfg.use_align, stride=STRIDE, return_seq=True)

        x_rows, seq_rows = [], []
        for i in range(n_steps):
            masks_row = {k: bool(v[i]) for k, v in sig_sub.masks.items()}
            out = ext.push(float(sig_sub.times[i]), sig_sub.values[i], sig_sub.available[i], masks_row)
            if out is not None:
                x_rows.append(out[0])
                seq_rows.append(out[1])

        X_stream = np.vstack(x_rows)
        seq_stream = np.vstack(seq_rows)
        assert X_stream.shape == res_batch.X.shape
        assert seq_stream.shape == res_batch.seq.shape

        nan_b = np.isnan(res_batch.X)
        nan_s = np.isnan(X_stream)
        assert np.array_equal(nan_b, nan_s), f"NaN mask mismatch on shot {sid}"
        max_x_diff = float(np.max(np.abs(res_batch.X[~nan_b] - X_stream[~nan_s])))
        max_seq_diff = float(np.max(np.abs(res_batch.seq - seq_stream)))
        assert max_x_diff < 1e-4, f"Streaming X parity error on shot {sid}: {max_x_diff}"
        assert max_seq_diff < 1e-4, f"Streaming seq parity error on shot {sid}: {max_seq_diff}"

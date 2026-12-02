"""Independent adversarial verification suite for `phys_sota` (`r2_gen` locked SOTA).

Covers every requirement of the adversarial verification checklist:
1. SHA-256 Ledger Integrity & Raw-HDF5 Exact-Decimal Recomputation (zero cache, all 2,953 raw EAST HDF5s).
2. Cross-shot future-tamper test on locked `r2_gen` `PhysSotaEngine` (waveform + outcome tamper on shot k+1).
3. Intra-shot prefix-truncation test on real EAST fault shots (`CIII=-10V`, `Bt<0.5T`, `xuv_ratio` NaN/Inf).
4. Fast-Slow decoupling (frozen slow weights, neutral start, S1/S2/S3 freeze, reset at end) & exact
   5-pathway glass-box additivity on real EAST shots.
5. 3-Fold OOF anti-leakage proxy test proving `T5_triple_oof_pid.recalibrate()` NEVER calls the
   in-sample full `target_backbone` on any buffered training `shot_id`.
6. End-to-end cross-tokamak invariance (`qa_proxy * 1.454`, `StartTime + 17.5s`, synthetic 3rd
   `TokamakSpec` with `3.5x Ip, 1.8x Bt, 2.2x a/R0, 0.15x Vloop, 50x coil gain`) & split disjointness.
7. Real-time single-step streaming parity (`OnlinePhysicsExtractor` vs `batch_extract`) and latency.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

import phys_sota.engine as engine_mod
from adaptive_transfer.data_io import (
    IDX_BT,
    IDX_CIII,
    IDX_DX,
    IDX_DY,
    IDX_IP,
    IDX_MIR_AMP,
    IDX_MIR_FRE,
    IDX_MIR_VV,
    IDX_N1_AMP,
    IDX_NE_NG,
    IDX_QA_PROXY,
    IDX_V_LOOP,
    IDX_XUV_RATIO,
    RAW23,
    ShotOutcome,
    ShotSignals,
    get_east_era,
    load_east_splits,
    load_jtext_splits,
    read_outcome,
    read_signals,
    sanitize_raw23,
)
from phys_sota.engine import (
    PhysSotaConfig,
    PhysSotaEngine,
    PhysSourceBundle,
    build_or_load_source_bundle,
    compute_pauc_shen,
)
from phys_sota.models_fast_slow import (
    N_PATHWAYS,
    PAIRWISE_INDEX_PAIRS,
    FastSlowModel,
    OOFScorer,
)
from phys_sota.physics_features import (
    N_FEATURES,
    STRIDE,
    OnlinePhysicsExtractor,
    PhysicsFeatureCache,
    PhysicsShotData,
    TokamakSpec,
    batch_extract,
    get_tokamak_spec,
)
from phys_sota.run_sota_study import CKPT_DIR, RESULTS_DIR, config_from_dict

REPO_ROOT = Path(__file__).resolve().parents[3]
EAST_H5_DIR = REPO_ROOT / "data" / "EAST" / "unified_hdf5"
LOCKED_CONFIG_PATH = RESULTS_DIR / "locked_config_r2_gen.json"
LOCKED_RESULTS_PATH = RESULTS_DIR / "locked_results_r2_gen.json"
GEN_PROOFS_PATH = RESULTS_DIR / "gen_proofs_r2_gen.json"
MANIFEST_PATH = RESULTS_DIR / "MANIFEST_r2_gen.json"
SOTA_REPORT_PATH = RESULTS_DIR / "SOTA_REPORT.md"

EXPECTED_LOCKED_CONFIG_SHA256 = "a277f96ef2bdce88740781628e3d5a636a4e90a8993754f8d6f2a6cec93a479b"
FORBIDDEN_ISSUED_KEYS = frozenset(
    {
        "is_disrupt",
        "down_time",
        "adv_time_ms",
        "outcome_kind",
        "lead_ms",
        "timely_peak",
        "margin_peak",
        "composite_timely_peak",
        "IsDisrupt",
        "DownTime",
    }
)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _exact_classify_decimal(
    alarm_time: Optional[float],
    is_disrupt: bool,
    down_time: Optional[float],
) -> Tuple[str, Optional[float]]:
    """Independent Decimal(str(down)) - Decimal(str(alarm)) > Decimal('0.030') classifier."""
    if not is_disrupt:
        return ("FP" if alarm_time is not None else "TN"), None
    if alarm_time is None:
        return "Miss", None
    assert down_time is not None
    d_alarm = Decimal(str(float(alarm_time)))
    d_down = Decimal(str(float(down_time)))
    if d_alarm > d_down:
        return "Miss", None
    diff_sec = d_down - d_alarm
    lead_ms = float(diff_sec * Decimal("1000"))
    if diff_sec > Decimal("0.030"):
        return ("Near" if lead_ms <= 3000.0 else "Early"), lead_ms
    return "Late", lead_ms


@pytest.fixture(scope="module")
def locked_r2_cfg() -> PhysSotaConfig:
    raw = json.loads(LOCKED_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg = config_from_dict(raw)
    assert cfg.config_sha256() == EXPECTED_LOCKED_CONFIG_SHA256
    return cfg


@pytest.fixture(scope="module")
def locked_gen1_bundle(locked_r2_cfg: PhysSotaConfig) -> PhysSourceBundle:
    cache = PhysicsFeatureCache(enabled=True)
    return build_or_load_source_bundle(
        CKPT_DIR,
        tag=locked_r2_cfg.source_tag,
        archs=("phys_ebm",),
        cache=cache,
    )


@pytest.fixture(scope="module")
def shared_cache() -> PhysicsFeatureCache:
    return PhysicsFeatureCache(enabled=True)


# ---------------------------------------------------------------------------
# 1. SHA-256 Ledger Integrity & Raw-HDF5 Exact-Decimal Recomputation
# ---------------------------------------------------------------------------


def test_manifest_and_ledger_sha256_integrity(locked_r2_cfg: PhysSotaConfig) -> None:
    """Verify all 9 streams (18 .jsonl.gz files) against MANIFEST_r2_gen.json and strict pre-reveal rules."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    locked_res = json.loads(LOCKED_RESULTS_PATH.read_text(encoding="utf-8"))
    gen_proofs = json.loads(GEN_PROOFS_PATH.read_text(encoding="utf-8"))

    # Top-level config & results SHA-256
    cfg_sha = locked_r2_cfg.config_sha256()
    assert cfg_sha == EXPECTED_LOCKED_CONFIG_SHA256
    assert manifest["locked_config_sha256"] == cfg_sha
    assert locked_res["locked_config_sha256"] == cfg_sha
    assert gen_proofs["locked_config_sha256"] == cfg_sha
    assert manifest["results_json_sha256"] == _file_sha256(LOCKED_RESULTS_PATH)

    # Every stream's config_sha256 matches exact base locked config (+stream name & trim_start_sec)
    assert len(manifest["ledgers"]) == 9
    assert set(manifest["ledgers"].keys()) == set(locked_res["streams"].keys())
    for sname, sdata in locked_res["streams"].items():
        d = locked_r2_cfg.serialize()
        d["name"] = f"{locked_r2_cfg.name}__{sname}"
        d["trim_start_sec"] = 3.0 if sname.endswith("_trim3s") else None
        assert sdata["config_sha256"] == config_from_dict(d).config_sha256()

    # All 18 .jsonl.gz files: SHA-256, 1:1 pre_reveal_sha256 linkage, 0 outcome keys, chronological order
    for sname, linfo in manifest["ledgers"].items():
        iss_path = Path(linfo["issued_path"])
        sco_path = Path(linfo["scored_path"])
        assert iss_path.exists() and sco_path.exists()
        assert _file_sha256(iss_path) == linfo["issued_sha256"]
        assert _file_sha256(sco_path) == linfo["scored_sha256"]

        with gzip.open(iss_path, "rt", encoding="utf-8") as fi, gzip.open(sco_path, "rt", encoding="utf-8") as fs:
            iss_lines = [ln.rstrip("\n") for ln in fi]
            sco_lines = [ln.rstrip("\n") for ln in fs]

        assert len(iss_lines) == len(sco_lines) == int(linfo["n_shots"])
        prev_shot = -1
        prev_rank = 0
        for idx, (iln, sln) in enumerate(zip(iss_lines, sco_lines)):
            ir = json.loads(iln)
            sr = json.loads(sln)
            assert not (FORBIDDEN_ISSUED_KEYS & set(ir.keys())), f"{sname} row {idx} leaked outcome keys"
            expected_pre = hashlib.sha256(iln.encode("utf-8")).hexdigest()
            assert sr["pre_reveal_sha256"] == expected_pre, f"{sname} row {idx} pre_reveal_sha256 mismatch"
            assert ir["shot"] == sr["shot"]
            assert ir["rank"] == sr["rank"]
            assert ir["alarm_time"] == sr["alarm_time"]
            assert ir["threshold"] == sr["threshold"]
            assert int(ir["shot"]) > prev_shot, f"{sname} non-chronological shot at row {idx}"
            assert int(ir["rank"]) > prev_rank, f"{sname} non-increasing rank at row {idx}"
            prev_shot = int(ir["shot"])
            prev_rank = int(ir["rank"])


def test_raw_hdf5_exact_decimal_recomputation_and_report_consistency() -> None:
    """Open ALL 2,953 raw EAST HDF5s directly (zero cache!) and assert exact match vs JSON & SOTA_REPORT.md."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    locked_res = json.loads(LOCKED_RESULTS_PATH.read_text(encoding="utf-8"))
    gen_proofs = json.loads(GEN_PROOFS_PATH.read_text(encoding="utf-8"))
    report_text = SOTA_REPORT_PATH.read_text(encoding="utf-8")

    # Directly open all 2,953 raw EAST HDF5 files with h5py (zero cache!)
    h5_files = sorted(p for p in EAST_H5_DIR.rglob("*") if p.is_file() and p.suffix.lower() in (".h5", ".hdf5"))
    assert len(h5_files) == 2953

    raw_gt: Dict[int, Tuple[bool, Optional[float]]] = {}
    for fp in h5_files:
        sid = int(fp.stem)
        with h5py.File(fp, "r") as hf:
            is_dis = bool(int(np.asarray(hf["/meta/IsDisrupt"])[()]))
            dt_val = float(np.asarray(hf["/meta/DownTime"])[()])
            raw_gt[sid] = (is_dis, dt_val if is_dis else None)

    splits = load_east_splits()
    tv_test_set = set(splits["tv_test_2406"])

    def _recompute(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        counts: Counter[str] = Counter()
        y_true: List[bool] = []
        peaks: List[float] = []
        for r in rows:
            sid = int(r["shot"])
            gt_dis, gt_down = raw_gt[sid]
            assert bool(r["is_disrupt"]) == gt_dis
            if gt_dis:
                assert abs(float(r["down_time"]) - float(gt_down)) < 1e-12
            else:
                assert r["down_time"] is None
            knd, _ = _exact_classify_decimal(r["alarm_time"], gt_dis, gt_down)
            assert knd == r["outcome_kind"]
            counts[knd] += 1
            y_true.append(gt_dis)
            peaks.append(float(r["timely_peak"]))
        d_cnt = counts["Near"] + counts["Early"] + counts["Late"] + counts["Miss"]
        n_cnt = counts["FP"] + counts["TN"]
        tp = counts["Near"] + counts["Early"]
        return {
            "D": d_cnt,
            "N": n_cnt,
            "timely_tp": tp,
            "near_tp": counts["Near"],
            "early_tp": counts["Early"],
            "late": counts["Late"],
            "miss": counts["Miss"],
            "fp": counts["FP"],
            "tn": counts["TN"],
            "operational_tpr": (tp / d_cnt) if d_cnt else None,
            "near_tpr": (counts["Near"] / d_cnt) if d_cnt else None,
            "early_rate": (counts["Early"] / d_cnt) if d_cnt else None,
            "fpr": (counts["FP"] / n_cnt) if n_cnt else None,
            "timely_auroc": float(roc_auc_score(y_true, peaks)) if (d_cnt > 0 and n_cnt > 0) else None,
            "pauc10_shen": compute_pauc_shen(y_true, peaks, max_fpr=0.10) if (d_cnt > 0 and n_cnt > 0) else None,
        }

    def _assert_exact(got: Dict[str, Any], ref: Dict[str, Any]) -> None:
        for k in ("D", "N", "timely_tp", "near_tp", "early_tp", "late", "miss", "fp", "tn"):
            assert got[k] == ref[k]
        for k in ("operational_tpr", "near_tpr", "early_rate", "fpr", "timely_auroc", "pauc10_shen"):
            if ref.get(k) is None:
                assert got[k] is None
            else:
                assert abs(float(got[k]) - float(ref[k])) <= 1e-12

    for sname, linfo in manifest["ledgers"].items():
        with gzip.open(linfo["scored_path"], "rt", encoding="utf-8") as fs:
            sco_rows = [json.loads(ln) for ln in fs]

        ref_m = locked_res["streams"][sname]["metrics"]
        got_m = _recompute(sco_rows)
        _assert_exact(got_m, ref_m)

        # Per-era E1..E5
        era_buckets: Dict[str, List[Dict[str, Any]]] = {}
        for r in sco_rows:
            era_buckets.setdefault(get_east_era(int(r["shot"])), []).append(r)
        for era, erows in era_buckets.items():
            _assert_exact(_recompute(erows), ref_m["subgroups"]["by_era"][era])

        # TV/TEST-only clean cohort
        tv_ref = ref_m["provenance_splits"]["TV_TEST_only"]
        if tv_ref is not None:
            tv_rows = [r for r in sco_rows if int(r["shot"]) in tv_test_set]
            _assert_exact(_recompute(tv_rows), tv_ref)

        # trim3s [det>3.03s]
        if sname.endswith("_trim3s"):
            det_rows = [
                r
                for r in sco_rows
                if (not raw_gt[int(r["shot"])][0])
                or (Decimal(str(float(raw_gt[int(r["shot"])][1]))) > Decimal("3.030"))
            ]
            got_det = _recompute(det_rows)
            ref_det = locked_res["streams"][sname]["trimmed_detectable_metrics"]
            _assert_exact(got_det, ref_det)
            assert f"| `{sname} [det>3.03s]` | {got_det['D']}/{got_det['N']} | **{got_det['operational_tpr']*100:.2f}%**" in report_text

        # Report transcription consistency
        assert f"| `{sname}` | {got_m['D']}/{got_m['N']} | **{got_m['operational_tpr']*100:.2f}%**" in report_text
        assert f"**{got_m['fpr']*100:.2f}%**" in report_text
        assert f"{got_m['timely_auroc']:.4f}" in report_text
        assert f"{got_m['pauc10_shen']:.4f}" in report_text

    # Spot-check gen_proofs_r2_gen.json vs SOTA_REPORT.md
    for rule in ("gt10ms", "gt30ms"):
        gm = gen_proofs["reverse_EAST_to_JTEXT_TEST220"][rule]["metrics"]
        snippet = (
            f"| `EAST -> J-TEXT TEST220 ({rule})` | {gm['D']}/{gm['N']} | "
            f"**{gm['operational_tpr']*100:.2f}%** | **{gm['fpr']*100:.2f}%** | "
            f"**{gm['timely_auroc']:.4f}** | {gm['pauc10_shen']:.4f}"
        )
        assert snippet in report_text

    for cfg_name in ("full_diagnostics", "no_CIII_100pct", "no_Bt_100pct", "no_Mir_avg_100pct"):
        sm = gen_proofs["stripped_diagnostics_balanced360"][cfg_name]["metrics"]
        snippet = (
            f"| `{cfg_name}` | **{sm['operational_tpr']*100:.2f}%** | "
            f"**{sm['fpr']*100:.2f}%** | {sm['timely_auroc']:.4f} | {sm['pauc10_shen']:.4f}"
        )
        assert snippet in report_text


# ---------------------------------------------------------------------------
# 2. Adversarial Cross-Shot Future-Tamper Test
# ---------------------------------------------------------------------------


def test_cross_shot_future_tamper_invariance(
    locked_r2_cfg: PhysSotaConfig,
    locked_gen1_bundle: PhysSourceBundle,
    shared_cache: PhysicsFeatureCache,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutating shot k+1's waveforms AND outcome must leave shots 0..k bit-identical."""
    dev421 = load_east_splits()["dev421"]
    mini_stream = list(dev421[:12])
    k = 6  # 0-based index k -> shot k+1 is mini_stream[7]
    tamper_sid = int(mini_stream[k + 1])

    # Run 1: untouched chronological mini-stream with locked r2_gen config
    eng_clean = PhysSotaEngine(locked_gen1_bundle, locked_r2_cfg, cache=shared_cache)
    res_clean = eng_clean.run_stream(mini_stream)

    # Run 2: adversarially tamper with shot k+1's waveforms AND revealed outcome
    class _TamperingCache:
        def __init__(self, base: PhysicsFeatureCache, target_sid: int) -> None:
            self._base = base
            self._target_sid = target_sid
            self.tampered_waveform = False

        def extract(self, device: str, sid: int, **kwargs: Any) -> PhysicsShotData:
            sd = self._base.extract(device, sid, **kwargs)
            if int(sid) == self._target_sid:
                self.tampered_waveform = True
                rng = np.random.default_rng(9999)
                X_bad = (sd.X + rng.normal(loc=25.0, scale=15.0, size=sd.X.shape)).astype(np.float32)
                return sd._replace(
                    X=X_bad,
                    vde_power=np.full_like(sd.vde_power, 50.0),
                    coherence=np.full_like(sd.coherence, 4.0),
                )
            return sd

        def load_signals(self, device: str, sid: int, **kwargs: Any) -> ShotSignals:
            return self._base.load_signals(device, sid, **kwargs)

    orig_read_outcome = engine_mod.read_outcome
    outcome_tampered = {"hit": False}

    def _tampered_read_outcome(device: str, sid: int, data_root: Optional[Path] = None) -> ShotOutcome:
        out = orig_read_outcome(device, sid, data_root=data_root)
        if int(sid) == tamper_sid:
            outcome_tampered["hit"] = True
            flipped_dis = not out.is_disrupt
            fake_down = (out.down_time - 0.5) if (flipped_dis and out.down_time is not None) else (4.2 if flipped_dis else None)
            return replace(
                out,
                is_disrupt=flipped_dis,
                down_time=fake_down,
            )
        return out

    tamper_cache = _TamperingCache(shared_cache, tamper_sid)
    monkeypatch.setattr(engine_mod, "read_outcome", _tampered_read_outcome)

    eng_tamper = PhysSotaEngine(locked_gen1_bundle, locked_r2_cfg, cache=tamper_cache)  # type: ignore[arg-type]
    res_tamper = eng_tamper.run_stream(mini_stream)

    assert tamper_cache.tampered_waveform is True
    assert outcome_tampered["hit"] is True

    # Shots 0..k MUST be bit-identical across every pre-reveal sealed field!
    strict_keys = (
        "rank",
        "shot",
        "alarm_time",
        "alarm_idx",
        "threshold",
        "tau_watch",
        "tau_crit",
        "shot_peak",
        "scores_sha256",
        "trigger_branch",
        "dominant_pathway",
        "pathway_attrib_at_alarm",
        "n_frozen_fast_steps",
        "model_version",
        "target_mix",
    )
    for i in range(k + 1):
        a = res_clean["issued_records"][i]
        b = res_tamper["issued_records"][i]
        for key in strict_keys:
            assert a[key] == b[key], f"Cross-shot causality violated at idx={i} (shot {a['shot']}) key={key}: {a[key]} vs {b[key]}"

    # Sanity check: tampered shot k+1 actually differed in scores_sha256!
    assert res_clean["issued_records"][k + 1]["scores_sha256"] != res_tamper["issued_records"][k + 1]["scores_sha256"]


# ---------------------------------------------------------------------------
# 3. Adversarial Intra-Shot Prefix-Truncation Test on Real Fault Shots
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shot_id,desc",
    [
        (71203, "CIII=-10V rail & Bt<0.5T blackout"),
        (66723, "xuv_ratio NaN/Inf fault"),
        (82847, "xuv_ratio NaN/Inf fault"),
        (53825, "clean EAST shot"),
    ],
)
def test_intra_shot_prefix_truncation_real_fault_shots(
    shot_id: int,
    desc: str,
    locked_r2_cfg: PhysSotaConfig,
    locked_gen1_bundle: PhysSourceBundle,
    shared_cache: PhysicsFeatureCache,
) -> None:
    """Truncating real EAST fault shots at T_cut must match full-shot scores/alarms for t <= T_cut (<1e-5)."""
    eng = PhysSotaEngine(locked_gen1_bundle, locked_r2_cfg, cache=shared_cache)
    # Warm engine slightly so policy & fast-slow module are in realistic online state
    dev421 = load_east_splits()["dev421"]
    for sid in dev421[:6]:
        eng._step_shot(sid, is_warmup=False, capture_trace=False)

    sig_full = read_signals("EAST", shot_id)
    sd_full = batch_extract(
        sig_full,
        stride=locked_r2_cfg.stride,
        source_scales=locked_gen1_bundle.source_scales,
        device_spec=eng.target_spec,
    )
    assert np.isfinite(sd_full.X).all(), f"Non-finite features on {shot_id} ({desc})"

    rank = eng._rank + 1
    pred_full = eng._score_single_shot_causal(sd_full, rank)
    assert np.isfinite(pred_full["risk_out"].total_logit).all()

    n_raw = len(sig_full.times)
    cuts = [c for c in (25, 65, 180, 400, n_raw // 2) if 10 < c < n_raw]
    assert len(cuts) >= 3

    for t_cut in cuts:
        sig_trunc = ShotSignals(
            device=sig_full.device,
            shot=sig_full.shot,
            times=sig_full.times[:t_cut].copy(),
            values=sig_full.values[:t_cut].copy(),
            available=sig_full.available[:t_cut].copy(),
            masks={mk: mv[:t_cut].copy() for mk, mv in sig_full.masks.items()},
            ip_A=sig_full.ip_A[:t_cut].copy(),
            rate=sig_full.rate,
            start_time=sig_full.start_time,
            meta=dict(sig_full.meta),
        )
        sd_trunc = batch_extract(
            sig_trunc,
            stride=locked_r2_cfg.stride,
            source_scales=locked_gen1_bundle.source_scales,
            device_spec=eng.target_spec,
        )
        pred_trunc = eng._score_single_shot_causal(sd_trunc, rank)
        g_cut = len(sd_trunc.times_grid)
        assert g_cut > 0

        score_diff = float(np.max(np.abs(pred_full["risk_out"].total_logit[:g_cut] - pred_trunc["risk_out"].total_logit)))
        pw_diff = float(np.max(np.abs(pred_full["risk_out"].pathway_logits[:g_cut] - pred_trunc["risk_out"].pathway_logits)))
        assert score_diff < 1e-5, f"Shot {shot_id} ({desc}) t_cut={t_cut}: score_diff={score_diff}"
        assert pw_diff < 1e-5, f"Shot {shot_id} ({desc}) t_cut={t_cut}: pw_diff={pw_diff}"

        # Alarm causality consistency for t <= T_cut
        full_aidx = pred_full["alarm_idx"]
        trunc_aidx = pred_trunc["alarm_idx"]
        if full_aidx is not None and full_aidx < g_cut:
            assert trunc_aidx == full_aidx
            assert pred_trunc["alarm_time"] == pred_full["alarm_time"]
        else:
            assert trunc_aidx is None and pred_trunc["alarm_time"] is None


# ---------------------------------------------------------------------------
# 4. Fast-Slow Decoupling & 5-Pathway Glass-Box Additivity on Real EAST Shots
# ---------------------------------------------------------------------------


def test_fast_slow_decoupling_and_5pathway_additivity_real_east(
    locked_r2_cfg: PhysSotaConfig,
    locked_gen1_bundle: PhysSourceBundle,
    shared_cache: PhysicsFeatureCache,
) -> None:
    """Verify slow-weight freeze during score_shot, fast neutral/S1-S3 freeze/reset, and exact 5-pathway sum."""
    # Trigger a real target refit on dev421 so BOTH source_backbone AND target_backbone are active!
    d = locked_r2_cfg.serialize()
    d["fast_slow_overrides"] = {"min_support_per_class": 4, "refit_every_early": 10}
    cfg = config_from_dict(d)
    eng = PhysSotaEngine(locked_gen1_bundle, cfg, cache=shared_cache)
    dev421 = load_east_splits()["dev421"]

    for sid in dev421[:22]:
        eng._step_shot(sid, is_warmup=False, capture_trace=False)

    model: FastSlowModel = eng.model
    assert model.version >= 1 and model.target_backbone is not None and model.target_mix > 0.0

    # Pick real EAST disruptive + safe shots (unseen by this mini-stream)
    test_sids = list(dev421[22:26])
    for sid in test_sids:
        sd = shared_cache.extract("EAST", sid, source_scales=locked_gen1_bundle.source_scales, device_spec=eng.target_spec)
        assert len(sd.times_grid) > 20

        # Snapshot slow weights BEFORE score_shot()
        w_before = model.combiner.w.copy()
        b_before = float(model.combiner.bias)
        wg_before = float(model.w_global)
        src_hash_before = hashlib.sha256(
            model.source_backbone.predict_shot(sd.X[:10])[0].tobytes()
        ).hexdigest()
        tgt_hash_before = hashlib.sha256(
            model.target_backbone.predict_shot(sd.X[:10])[0].tobytes()
        ).hexdigest()

        # Run score_shot with realistic tau_watch
        out1 = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.25)
        out2 = model.score_shot(sd, ip_band=sd.ip_band, tau_watch=0.25)

        # (a) Slow weights MUST be bit-identical across score_shot()
        np.testing.assert_array_equal(model.combiner.w, w_before)
        assert float(model.combiner.bias) == b_before
        assert float(model.w_global) == wg_before
        assert hashlib.sha256(model.source_backbone.predict_shot(sd.X[:10])[0].tobytes()).hexdigest() == src_hash_before
        assert hashlib.sha256(model.target_backbone.predict_shot(sd.X[:10])[0].tobytes()).hexdigest() == tgt_hash_before

        # (b) Fast weights start neutral, reset cleanly at shot end, and are reproducible across repeated calls
        ft = out1.fast_state_trace
        assert ft["started_neutral"] is True
        assert ft["reset_at_end"] is True
        assert model.fast_module.is_neutral() is True
        np.testing.assert_array_equal(out1.total_logit, out2.total_logit)
        np.testing.assert_array_equal(out1.fast_ood_logit, out2.fast_ood_logit)

        # (c) Fast weights freeze strictly during S1/S2/S3 (gate_trace == 0)
        gate_trace = np.asarray(ft["gate_trace"])
        ttt_dn = np.asarray(ft["ttt_delta_norm"])
        beta_dn = np.asarray(ft["beta_delta_norm"])
        frozen_mask = gate_trace == 0
        if np.any(frozen_mask):
            assert float(np.max(ttt_dn[frozen_mask])) == 0.0
            assert float(np.max(beta_dn[frozen_mask])) == 0.0

        # Explicit S0 -> S1/S2/S3 external state_gate freeze check
        G = len(sd.times_grid)
        explicit_gate = np.zeros(G, dtype=np.int8)
        explicit_gate[: min(15, G // 2)] = 1  # S0 Safe for first 15 steps, then S1/S2/S3 frozen!
        out_gated = model.score_shot(sd, ip_band=sd.ip_band, state_gate=explicit_gate)
        ft_g = out_gated.fast_state_trace
        gt_g = np.asarray(ft_g["gate_trace"])
        s123_idx = np.flatnonzero(explicit_gate == 0)
        assert np.all(gt_g[s123_idx] == 0)
        assert float(np.max(np.asarray(ft_g["ttt_delta_norm"])[s123_idx])) == 0.0
        assert float(np.max(np.asarray(ft_g["beta_delta_norm"])[s123_idx])) == 0.0
        # Verify gamma_trace and beta_trace are strictly constant across all frozen steps after S0 ends
        first_frozen = int(s123_idx[0])
        if first_frozen + 1 < G:
            np.testing.assert_array_equal(
                ft_g["gamma_trace"][first_frozen + 1 :],
                np.broadcast_to(ft_g["gamma_trace"][first_frozen], (G - first_frozen - 1, N_PATHWAYS)),
            )
            np.testing.assert_array_equal(
                ft_g["beta_trace"][first_frozen + 1 :],
                np.broadcast_to(ft_g["beta_trace"][first_frozen], (G - first_frozen - 1, N_PATHWAYS)),
            )

        # (d) Exact additive 5-pathway glass-box decomposition matches total_logit (<1e-4)
        w_p = out1.slow_weights[:N_PATHWAYS]
        w_pair = out1.slow_weights[N_PATHWAYS : N_PATHWAYS + len(PAIRWISE_INDEX_PAIRS)]
        w_ood = float(out1.slow_weights[-1])
        r = out1.pathway_logits
        r_pos = np.maximum(r, 0.0)
        reconstructed_core = np.full(G, out1.bias, dtype=np.float64) + r @ w_p + w_ood * out1.fast_ood_logit
        for idx_p, (p, q) in enumerate(PAIRWISE_INDEX_PAIRS):
            reconstructed_core += w_pair[idx_p] * (r_pos[:, p] * r_pos[:, q])
        reconstructed_core += out1.w_global * out1.global_interaction_logit
        assert float(np.max(np.abs(out1.total_logit - reconstructed_core))) < 1e-9

        # TreeSHAP 5-pathway attribution sum: bias + global_bias_contrib + sum(pathway_contrib) + sum(pairwise_contrib) + w_ood*fast_ood
        reconstructed_shap = (
            float(out1.bias)
            + float(out1.global_bias_contrib)
            + np.sum(out1.pathway_contrib, axis=1)
            + np.sum(out1.pairwise_contrib, axis=1)
            + w_ood * out1.fast_ood_logit
        )
        shap_err = float(np.max(np.abs(out1.total_logit - reconstructed_shap)))
        assert shap_err < 1e-4, f"Shot {sid}: 5-pathway TreeSHAP additivity error = {shap_err:.2e} (>= 1e-4)"


# ---------------------------------------------------------------------------
# 5. 3-Fold OOF Anti-Leakage Proxy Test
# ---------------------------------------------------------------------------


def test_three_fold_oof_anti_leakage_proxy(
    locked_r2_cfg: PhysSotaConfig,
    locked_gen1_bundle: PhysSourceBundle,
    shared_cache: PhysicsFeatureCache,
) -> None:
    """Instrument target_backbone & OOFScorer to prove recalibrate() NEVER scores training shots in-sample."""
    d = locked_r2_cfg.serialize()
    d["fast_slow_overrides"] = {"min_support_per_class": 4, "refit_every_early": 10}
    cfg = config_from_dict(d)
    eng = PhysSotaEngine(locked_gen1_bundle, cfg, cache=shared_cache)

    dev421 = load_east_splits()["dev421"]
    # Run enough real EAST shots to trigger a 3-fold OOF refit with buffered normals
    refit_seen = False
    for sid in dev421[:26]:
        _, sco, _ = eng._step_shot(sid, is_warmup=False, capture_trace=False)
        if sco["refit_happened"]:
            refit_seen = True
            if len(eng.model._oof_models) == 3 and len(eng.policy._normals) >= 6:
                break

    model: FastSlowModel = eng.model
    assert refit_seen, "Expected at least one periodic refit"
    assert model.target_backbone is not None
    assert len(model._oof_models) == 3, f"Expected 3-fold OOF models, got {len(model._oof_models)}"
    for k, fm in enumerate(model._oof_models):
        assert fm is not None
        assert fm is not model.target_backbone, f"OOF fold {k} aliased full target_backbone!"

    # Verify buffered normals have training shot_ids present in _oof_fold_map
    buffered_sids = [int(e.shot_id) for e in eng.policy._normals if e.shot_id is not None]
    training_sids_in_buffer = [s for s in buffered_sids if s in model._oof_fold_map]
    assert len(training_sids_in_buffer) >= 5, "Need buffered training normal shots to test OOF routing"

    # Spy on full target_backbone AND OOFScorer._score_blended_oof
    oof_scorer: OOFScorer = model.make_oof_scorer()
    in_sample_calls: List[str] = []
    oof_fold_calls: List[int] = []
    unseen_full_calls: List[int] = []

    orig_tgt_seg = model.target_backbone.predict_segments
    orig_tgt_shot = model.target_backbone.predict_shot

    def _spy_tgt_seg(*args: Any, **kwargs: Any) -> Any:
        in_sample_calls.append("predict_segments")
        return orig_tgt_seg(*args, **kwargs)

    def _spy_tgt_shot(*args: Any, **kwargs: Any) -> Any:
        in_sample_calls.append("predict_shot")
        return orig_tgt_shot(*args, **kwargs)

    orig_blend = oof_scorer._score_blended_oof

    def _spy_blend(tgt_backbone: Any, X: np.ndarray, seg_slices: Any) -> np.ndarray:
        if tgt_backbone is model.target_backbone:
            unseen_full_calls.append(len(X))
        else:
            fold_idx = [i for i, fm in enumerate(model._oof_models) if fm is tgt_backbone]
            assert len(fold_idx) == 1, "Expected exact OOF fold model instance"
            oof_fold_calls.append(fold_idx[0])
        return orig_blend(tgt_backbone, X, seg_slices)

    model.target_backbone.predict_segments = _spy_tgt_seg  # type: ignore[method-assign]
    model.target_backbone.predict_shot = _spy_tgt_shot  # type: ignore[method-assign]
    oof_scorer._score_blended_oof = _spy_blend  # type: ignore[method-assign]

    try:
        # Execute T5_triple_oof_pid.recalibrate()!
        n_updated = eng.policy.recalibrate(oof_scorer, int(model.version))
        assert n_updated == len(buffered_sids)
        # ZERO calls to in-sample full target_backbone on buffered training shots!
        assert len(in_sample_calls) == 0, f"OOF LEAK: target_backbone called during recalibrate(): {in_sample_calls}"
        assert len(unseen_full_calls) == 0, f"OOF LEAK: full target_backbone routed during recalibrate(): {unseen_full_calls}"
        assert len(oof_fold_calls) >= 2, "Expected buffered normals routed across multiple OOF folds"

        # Mode A single-shot check: buffered training shot_id MUST NOT hit target_backbone
        sample_train_sid = training_sids_in_buffer[0]
        sd_tr = shared_cache.extract("EAST", sample_train_sid, source_scales=locked_gen1_bundle.source_scales, device_spec=eng.target_spec)
        _ = oof_scorer(sd_tr, sample_train_sid)
        assert len(in_sample_calls) == 0, "OOF LEAK in Mode A for buffered training shot_id!"

        # Control check: a genuinely UNSEEN shot_id (-999999) DOES use full target_backbone
        _ = oof_scorer(sd_tr, -999999)
        assert "predict_segments" in in_sample_calls and len(unseen_full_calls) == 1
    finally:
        model.target_backbone.predict_segments = orig_tgt_seg  # type: ignore[method-assign]
        model.target_backbone.predict_shot = orig_tgt_shot  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 6. Cross-Tokamak Invariance & Split Anti-Leakage Test
# ---------------------------------------------------------------------------


def test_cross_tokamak_invariance_and_split_disjointness(
    locked_r2_cfg: PhysSotaConfig,
    locked_gen1_bundle: PhysSourceBundle,
    shared_cache: PhysicsFeatureCache,
) -> None:
    """Verify end-to-end invariance to qa_proxy*1.454, StartTime+17.5s, 3rd TokamakSpec, and split disjointness."""
    # (a) Split disjointness across ALL EAST & J-TEXT splits
    east_splits = load_east_splits()
    dev421 = set(east_splits["dev421"])
    s1 = set(east_splits["S1_unseen2172"])
    bal360 = set(east_splits["balanced360"])
    sup110 = set(east_splits["support110"])
    s2 = set(east_splits["S2_ext2593"])
    s3 = set(east_splits["S3_all2953"])

    assert dev421.isdisjoint(s1)
    assert dev421.isdisjoint(bal360)
    assert sup110.isdisjoint(bal360)
    assert s1 | dev421 == s2
    assert s2 | bal360 == s3
    assert len(s3) == 2953

    jt_splits = load_jtext_splits()
    jt_tr, jt_va, jt_te = set(jt_splits["train"]), set(jt_splits["val"]), set(jt_splits["test"])
    assert jt_tr.isdisjoint(jt_va) and jt_tr.isdisjoint(jt_te) and jt_va.isdisjoint(jt_te)

    # (b) End-to-end qa_proxy * 1.454 & StartTime + 17.5s exact invariance through locked r2_gen engine
    eng = PhysSotaEngine(locked_gen1_bundle, locked_r2_cfg, cache=shared_cache)
    sig_orig = read_signals("EAST", 54006)
    sd_orig = batch_extract(sig_orig, stride=STRIDE, source_scales=locked_gen1_bundle.source_scales, device_spec=eng.target_spec)
    pred_orig = eng._score_single_shot_causal(sd_orig, rank=1)

    # 1.454x qa_proxy scaling -> bit-identical predictions
    vals_qa = sig_orig.values.copy()
    vals_qa[:, IDX_QA_PROXY] = (vals_qa[:, IDX_QA_PROXY].astype(np.float64) * 1.454).astype(np.float32)
    sig_qa = replace(sig_orig, values=vals_qa)
    sd_qa = batch_extract(sig_qa, stride=STRIDE, source_scales=locked_gen1_bundle.source_scales, device_spec=eng.target_spec)
    pred_qa = eng._score_single_shot_causal(sd_qa, rank=1)
    np.testing.assert_array_equal(pred_qa["risk_out"].total_logit, pred_orig["risk_out"].total_logit)
    assert pred_qa["alarm_time"] == pred_orig["alarm_time"]
    assert pred_qa["alarm_idx"] == pred_orig["alarm_idx"]

    # +17.5s attr StartTime shift -> bit-identical logits & exact +17.5s alarm_time
    shift_s = 17.5
    sig_shift = replace(sig_orig, times=sig_orig.times + shift_s, start_time=sig_orig.start_time + shift_s)
    sd_shift = batch_extract(sig_shift, stride=STRIDE, source_scales=locked_gen1_bundle.source_scales, device_spec=eng.target_spec)
    pred_shift = eng._score_single_shot_causal(sd_shift, rank=1)
    np.testing.assert_array_equal(pred_shift["risk_out"].total_logit, pred_orig["risk_out"].total_logit)
    assert pred_shift["alarm_idx"] == pred_orig["alarm_idx"]
    if pred_orig["alarm_time"] is not None:
        assert abs((pred_shift["alarm_time"] - pred_orig["alarm_time"]) - shift_s) < 1e-9
    else:
        assert pred_shift["alarm_time"] is None

    # (c) Synthetic 3rd TokamakSpec (3.5x Ip, 1.8x Bt, 2.2x a & R0, 0.15x Vloop, 50x coil gain) end-to-end
    east_spec = get_tokamak_spec("EAST")
    third_spec = TokamakSpec(
        name="SYNTH-TOK3",
        minor_radius_m=east_spec.minor_radius_m * 2.2,
        major_radius_m=east_spec.major_radius_m * 2.2,
        ip_unit_to_A=1.0,
        nominal_ip_A=east_spec.nominal_ip_A * 3.5,
        nominal_bt_T=east_spec.nominal_bt_T * 1.8,
        bt_fault_frac=0.20,
        bt_max_T=12.0,
        ciii_rail_v=-9.5,
        timely_deadline_ms=30.0,
        sample_rate_hz=1000.0,
    )

    t_len = 500
    t_arr = np.arange(t_len, dtype=np.float64)
    times = 3.0 + t_arr * 0.001
    raw_e = np.zeros((t_len, len(RAW23)), dtype=np.float64)
    raw_e[:, IDX_BT] = 2.4
    raw_e[:, IDX_IP] = 400_000.0 - np.where(t_arr > 300, 40_000.0 * (t_arr - 300) / 200.0, 0.0)
    raw_e[:, IDX_V_LOOP] = 0.40 + 0.04 * np.sin(t_arr / 9.0) + np.where(t_arr > 260, 0.9 * (t_arr - 260) / 240.0, 0.0)
    raw_e[:, IDX_DY] = 3.0 + 0.2 * np.sin(t_arr / 7.0) + np.where(t_arr > 280, 6.0 * (t_arr - 280) / 220.0, 0.0)
    raw_e[:, IDX_DX] = 10.0 + 0.2 * np.cos(t_arr / 11.0) - np.where(t_arr > 280, 3.5 * (t_arr - 280) / 220.0, 0.0)
    raw_e[:, IDX_MIR_VV] = 0.015 + 0.005 * np.sin(t_arr / 3.0) * (1.0 + np.where(t_arr > 260, 4.0, 0.0))
    raw_e[:, IDX_N1_AMP] = 600.0 + 20.0 * np.sin(t_arr / 15.0) + np.where(t_arr > 270, 500.0 * (t_arr - 270) / 230.0, 0.0)
    raw_e[:, RAW23.index("sxr_mean")] = 0.25 + 0.01 * np.sin(t_arr / 5.0) - np.where(t_arr > 280, 0.12 * (t_arr - 280) / 220.0, 0.0)
    raw_e[:, RAW23.index("sxr_var")] = 0.02 * np.exp(-np.where(t_arr > 280, 1.2 * (t_arr - 280) / 220.0, 0.0))
    raw_e[:, RAW23.index("xuv_var")] = 0.03 * np.exp(np.where(t_arr > 280, 1.5 * (t_arr - 280) / 220.0, 0.0))
    raw_e[:, RAW23.index("xuv_kurt")] = 1.0 + np.where(t_arr > 280, 1.2 * (t_arr - 280) / 220.0, 0.0)
    raw_e[:, RAW23.index("xuv_skew")] = 0.4 + 0.2 * np.sin(t_arr / 6.0)
    raw_e[:, IDX_XUV_RATIO] = 1.1 - np.where(t_arr > 280, 0.35 * (t_arr - 280) / 220.0, 0.0)
    raw_e[:, IDX_CIII] = 0.08 + 0.005 * np.sin(t_arr / 5.0) + np.where(t_arr > 280, 0.09 * (t_arr - 280) / 220.0, 0.0)
    raw_e[:, IDX_NE_NG] = 8.0 + 0.1 * np.sin(t_arr / 4.0) + np.where(t_arr > 260, 2.5 * (t_arr - 260) / 240.0, 0.0)
    v_e, a_e, m_e = sanitize_raw23("EAST", raw_e)
    sig_e = ShotSignals("EAST", 800001, times, v_e, a_e, m_e, v_e[:, IDX_IP].copy(), 1000.0, 3.0, {})

    raw_3 = raw_e.copy()
    raw_3[:, IDX_IP] *= 3.5
    raw_3[:, IDX_BT] *= 1.8
    raw_3[:, IDX_V_LOOP] *= 0.15
    raw_3[:, IDX_MIR_VV] *= 50.0
    raw_3[:, IDX_N1_AMP] *= 50.0
    raw_3[:, IDX_DY] = raw_3[:, IDX_DY] * 2.2 + 12.0
    raw_3[:, IDX_DX] = raw_3[:, IDX_DX] * 2.2 - 8.0
    sig_3 = ShotSignals(
        device="SYNTH-TOK3",
        shot=800002,
        times=times.copy(),
        values=raw_3.astype(np.float32),
        available=np.ones_like(a_e, dtype=bool),
        masks={
            "bt_valid": np.ones(t_len, dtype=bool),
            "ciii_valid": np.ones(t_len, dtype=bool),
            "mir_active": np.zeros(t_len, dtype=bool),
            "xuv_ratio_raw_valid": np.ones(t_len, dtype=bool),
        },
        ip_A=raw_3[:, IDX_IP].astype(np.float32),
        rate=1000.0,
        start_time=3.0,
        meta={},
    )

    sd_e = batch_extract(sig_e, stride=STRIDE, source_scales=locked_gen1_bundle.source_scales, device_spec=east_spec)
    sd_3 = batch_extract(sig_3, stride=STRIDE, source_scales=locked_gen1_bundle.source_scales, device_spec=third_spec)
    assert np.isfinite(sd_3.X).all()
    assert sd_3.ip_band == sd_e.ip_band == "mid"
    assert float(np.max(np.abs(sd_3.X - sd_e.X))) < 5e-3

    # End-to-end locked r2_gen model inference on 3rd TokamakSpec
    eng_3 = PhysSotaEngine(locked_gen1_bundle, locked_r2_cfg, cache=shared_cache, target_spec=third_spec)
    p_e = eng._score_single_shot_causal(sd_e, rank=1)
    p_3 = eng_3._score_single_shot_causal(sd_3, rank=1)
    assert np.isfinite(p_3["risk_out"].total_logit).all()
    # Predictions must remain tightly correlated & invariant on the unseen 3rd tokamak!
    corr = float(np.corrcoef(p_e["risk_out"].total_logit, p_3["risk_out"].total_logit)[0, 1])
    max_logit_diff = float(np.max(np.abs(p_e["risk_out"].total_logit - p_3["risk_out"].total_logit)))
    assert corr > 0.999, f"3rd-tokamak end-to-end logit correlation dropped: {corr:.6f}"
    assert max_logit_diff < 0.15, f"3rd-tokamak end-to-end max logit diff too large: {max_logit_diff:.4f}"


# ---------------------------------------------------------------------------
# 7. Real-Time Streaming Parity & Latency Benchmark
# ---------------------------------------------------------------------------


def test_realtime_streaming_parity_and_latency(
    locked_r2_cfg: PhysSotaConfig,
    locked_gen1_bundle: PhysSourceBundle,
    shared_cache: PhysicsFeatureCache,
) -> None:
    """Verify 1 kHz OnlinePhysicsExtractor parity and real-time single-step scoring latency."""
    sig = read_signals("EAST", 53825)
    n_bench = min(len(sig.times), 1000)
    scales = locked_gen1_bundle.source_scales
    spec = get_tokamak_spec("EAST")

    # Warm up Numba JIT & LightGBM model
    eng = PhysSotaEngine(locked_gen1_bundle, locked_r2_cfg, cache=shared_cache)
    model: FastSlowModel = eng.model
    ext_warm = OnlinePhysicsExtractor(source_scales=scales, stride=STRIDE, device_spec=spec)
    for i in range(40):
        ext_warm.push(
            float(sig.times[i]),
            sig.values[i],
            sig.available[i],
            (bool(sig.masks["bt_valid"][i]), bool(sig.masks["ciii_valid"][i]), bool(sig.masks["mir_active"][i])),
        )
    _ = model.source_backbone.predict_shot(np.zeros((1, N_FEATURES), dtype=np.float32))

    # Measure sample-by-sample OnlinePhysicsExtractor latency & collect grid vectors
    ext = OnlinePhysicsExtractor(source_scales=scales, stride=STRIDE, device_spec=spec)
    step_ms: List[float] = []
    grid_rows: List[np.ndarray] = []
    for i in range(n_bench):
        t0 = time.perf_counter()
        out = ext.push(
            float(sig.times[i]),
            sig.values[i],
            sig.available[i],
            (bool(sig.masks["bt_valid"][i]), bool(sig.masks["ciii_valid"][i]), bool(sig.masks["mir_active"][i])),
        )
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        if out is not None:
            grid_rows.append(out.x)

    # Exact parity vs batch_extract on prefix
    sig_sub = replace(
        sig,
        times=sig.times[:n_bench],
        values=sig.values[:n_bench],
        available=sig.available[:n_bench],
        masks={k: v[:n_bench] for k, v in sig.masks.items()},
        ip_A=sig.ip_A[:n_bench],
    )
    sd_batch = batch_extract(sig_sub, stride=STRIDE, source_scales=scales, device_spec=spec)
    X_online = np.stack(grid_rows, axis=0)
    np.testing.assert_allclose(X_online, sd_batch.X, rtol=1e-6, atol=1e-6)

    # Single-step locked r2_gen model scoring latency (on grid steps, every 5 ms)
    score_step_ms: List[float] = []
    for g in range(len(X_online)):
        t0 = time.perf_counter()
        raw_p, _, g_l = model.source_backbone.predict_shot(X_online[g : g + 1])
        _, _, _ = model.combiner.predict(raw_p, np.zeros(1, dtype=np.float64))
        _ = float(model.w_global) * g_l
        score_step_ms.append((time.perf_counter() - t0) * 1000.0)

    ext_p50 = float(np.median(step_ms))
    ext_p95 = float(np.percentile(step_ms, 95))
    sc_p50 = float(np.median(score_step_ms))
    sc_p95 = float(np.percentile(score_step_ms, 95))

    # Strict real-time bounds (1 kHz sample extraction < 0.5 ms; single-row Python LightGBM < 10 ms)
    assert ext_p50 < 0.25 and ext_p95 < 0.50, f"Online extractor too slow: p50={ext_p50:.4f}ms p95={ext_p95:.4f}ms"
    assert sc_p50 < 5.0 and sc_p95 < 10.0, f"Locked single-step scoring too slow: p50={sc_p50:.4f}ms p95={sc_p95:.4f}ms"

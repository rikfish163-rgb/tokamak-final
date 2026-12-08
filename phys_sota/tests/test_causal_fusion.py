"""Adversarial intra-shot & cross-shot causality tests for Dual-Family Causal Fusion & sealed ledgers.

Verifies:
  1. Step-by-step 5 ms causal waveform fusion `z_f(t) = w_tr*(z_tr(t) - tau_tr) + w_tt*(z_tt(t) - tau_tt)`
     has exact `< 1e-5` intra-shot prefix-truncation error on real EAST shots INCLUDING shot `54818`
     (the exact shot where whole-shot ledger fusion leaked `r6b`'s future 6.040 s peak back to 3.135 s).
  2. Exact 0 cross-shot future-tamper error on shots `0..k` when mutating shot `k+1`'s waveforms AND outcome.
  3. Zero forbidden keys in sealed `issued` receipts, exact SHA-256 ledger linkage, and exact
     `Decimal(str(down)) - Decimal(str(alarm)) > Decimal('0.030')` raw-HDF5 parity.
  4. `stage_ledger_fusion` and `_run_single_causal_ledger_fusion` refuse to run without explicit
     `--allow-noncausal-ledger-approx` opt-in (both Python API and CLI).
  5. Sealed `r6b_sota` reverse `EAST -> J-TEXT TEST220` ledgers pass SHA-256, forbidden-key,
     and exact `Decimal` raw-HDF5 parity against `results_r6b/gen_proofs_r6b_sota.json`.
"""
from __future__ import annotations

import dataclasses
import gzip
import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_PHYS_SOTA_DIR = _TESTS_DIR.parent
_CODE_ROOT = _PHYS_SOTA_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from adaptive_transfer.data_io import (
    ShotOutcome,
    ShotSignals,
    load_east_splits,
    load_jtext_splits,
    read_outcome,
    read_signals,
)
from adaptive_transfer.protocol_eval import (
    classify_alarm,
    verify_sealed_ledger,
)
from phys_sota.online_fusion import (
    DualTimescaleFusionWeighter,
    DualTimescaleWeightConfig,
    OnlineHedgeConfig,
)
from phys_sota.phys_transformer_ple import PhysTTPLEModel
from phys_sota.phys_transformer_v7 import PhysTTv7Model
from phys_sota.physics_features import (
    PhysicsFeatureCache,
    batch_extract,
    get_tokamak_spec,
)
from phys_sota.physics_theorems import extract_phys65_v5
from phys_sota.run_transformer_sota import (
    FORBIDDEN_ISSUED_KEYS,
    FUSION_V7_ABLATION_CELLS,
    DualFamilyPhysTTTreeModel,
    PhysTTSourceBundle,
    _PhysV5CacheAdapter,
    _run_fusion_stream,
    _run_single_causal_ledger_fusion,
    config_from_dict,
    stage_ledger_fusion,
)
from phys_sota.thresholds_multi import ThresholdConfig, make_threshold_policy
from phys_sota.transfer_model import TrueTransferFastSlowModel

R6B_DIR = _PHYS_SOTA_DIR / "results_r6b"
R6B_CFG_PATH = R6B_DIR / "locked_config_r6b.json"
R6B_CKPT_PATH = R6B_DIR / "checkpoints" / "r6_v1_jtext_transfer_foundation.joblib"
R6B_GEN_PROOFS_PATH = R6B_DIR / "gen_proofs_r6b_sota.json"
R6B_REV_LEDGER_DIR = R6B_DIR / "ledgers_reverse_r6b_sota"

V4_DIR = _PHYS_SOTA_DIR / "results_transformer_v4"
V4_CFG_PATH = V4_DIR / "locked_config_phystt_ple.json"
V4_CKPT_PATH = V4_DIR / "checkpoints" / "phystt_ple_v4b_jtext_phystt_foundation.pt"

V6_DIR = _PHYS_SOTA_DIR / "results_transformer_v6"
V6_CFG_PATH = V6_DIR / "locked_config_phystt_v6.json"
V5B_CKPT_PATH = V6_DIR / "checkpoints" / "phystt_v5b_jtext_phystt_foundation.pt"


def _truncate_signals(sig: ShotSignals, n_samples: int) -> ShotSignals:
    n = int(min(max(1, n_samples), len(sig.times)))
    return dataclasses.replace(
        sig,
        times=sig.times[:n].copy(),
        values=sig.values[:n].copy(),
        available=sig.available[:n].copy(),
        masks={k: v[:n].copy() for k, v in sig.masks.items()},
        meta=dict(sig.meta),
    )


def _mutate_signals_after(sig: ShotSignals, cut_sample: int) -> ShotSignals:
    """Keep samples `[0:cut_sample]` bit-identical and corrupt `[cut_sample:]` heavily."""
    vals = sig.values.copy()
    if cut_sample < len(vals):
        vals[cut_sample:] = vals[cut_sample:] * 4.5 + 12.0
    return dataclasses.replace(
        sig,
        times=sig.times.copy(),
        values=vals,
        available=sig.available.copy(),
        masks={k: v.copy() for k, v in sig.masks.items()},
        meta=dict(sig.meta),
    )


def _read_gz_jsonl(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.fixture(scope="module")
def fusion_assets() -> dict[str, Any]:
    assert R6B_CFG_PATH.exists(), f"Missing {R6B_CFG_PATH}"
    assert R6B_CKPT_PATH.exists(), f"Missing {R6B_CKPT_PATH}"
    assert V4_CFG_PATH.exists(), f"Missing {V4_CFG_PATH}"
    assert V4_CKPT_PATH.exists(), f"Missing {V4_CKPT_PATH}"

    cache = PhysicsFeatureCache(enabled=True)
    jt_spec = get_tokamak_spec("J-TEXT")
    east_spec = get_tokamak_spec("EAST")
    scales = cache.get_or_fit_source_scales(source_device="J-TEXT", device_spec=jt_spec)

    tree_cfg_raw = json.loads(R6B_CFG_PATH.read_text(encoding="utf-8"))
    tree_foundation = TrueTransferFastSlowModel.load(R6B_CKPT_PATH)

    tt_cfg = config_from_dict(json.loads(V4_CFG_PATH.read_text(encoding="utf-8")))
    tt_model_base = PhysTTPLEModel.load(V4_CKPT_PATH, device_spec=east_spec)
    tt_bundle = PhysTTSourceBundle(
        tag=tt_cfg.source_tag,
        source_scales=scales,
        model=tt_model_base,
        source_summary={},
    )
    return {
        "cache": cache,
        "scales": scales,
        "east_spec": east_spec,
        "tree_cfg_raw": tree_cfg_raw,
        "tree_foundation": tree_foundation,
        "tt_cfg": tt_cfg,
        "tt_bundle": tt_bundle,
    }


def _build_fresh_fused_pair(assets: dict[str, Any], weight_tt: float = 0.15) -> tuple[DualFamilyPhysTTTreeModel, Any, float, float]:
    east_spec = assets["east_spec"]
    tree_cfg_raw = assets["tree_cfg_raw"]
    tt_cfg = assets["tt_cfg"]

    t_ov = dict(tree_cfg_raw.get("transfer_overrides") or {})
    t_ov["use_monotone_constraints"] = bool(tree_cfg_raw.get("use_monotone_constraints", True))
    t_ov["use_east_fls"] = bool(tree_cfg_raw.get("use_east_fls", True))
    t_ov["use_global_interaction"] = bool(tree_cfg_raw.get("use_global_interaction", True))
    t_ov["deadline_ms"] = 30.0
    t_ov["n_jobs"] = 4
    tree_model = assets["tree_foundation"].clone_fresh_for_stream(
        device_spec=east_spec,
        use_jtext_core=True,
        use_fast_intra=True,
        use_slow_inter=True,
        use_leaf_calib=True,
        use_residual_adapter=True,
        use_proto_memory=False,
        use_inter_input_align=False,
        config_overrides=t_ov,
    )
    tt_ov = dict(tt_cfg.model_overrides)
    tt_ov["deadline_ms"] = 30.0
    tt_model = assets["tt_bundle"].model.clone_fresh_for_stream(
        device_spec=east_spec,
        use_jtext_core=True,
        use_fast_intra=True,
        use_slow_inter=True,
        use_slow_lora=True,
        use_slow_head=True,
        use_rsi_warm_prior=True,
        config_overrides=tt_ov,
    )
    tcfg_dict = ThresholdConfig(policy_name="T6_smooth_oof_logit_pid").serialize()
    tcfg_dict.update(dict(tree_cfg_raw.get("threshold_overrides") or {}))
    tcfg_dict["policy_name"] = "T6_smooth_oof_logit_pid"
    tcfg_dict["deadline_ms"] = 30.0
    tcfg = ThresholdConfig(**tcfg_dict)

    pol_tr = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg,
        source_peaks=tree_model.source_normal_peaks_,
        source_normal_mean=tree_model.source_normal_mean_,
        source_normal_std=tree_model.source_normal_std_,
        device_spec=east_spec,
    )
    pol_tt = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tt_cfg.to_threshold_config(),
        source_peaks=tt_model.source_normal_peaks_,
        source_normal_mean=tt_model.source_normal_mean_,
        source_normal_std=tt_model.source_normal_std_,
        device_spec=east_spec,
    )
    tau_tr = float(pol_tr.get_thresholds("unknown")["tau_warn"])
    tau_tt = float(pol_tt.get_thresholds("unknown")["tau_warn"])

    fused = DualFamilyPhysTTTreeModel(
        tree_model,
        tt_model,
        weight_tt=weight_tt,
        tau_tree_init=tau_tr,
        tau_tt_init=tau_tt,
    )
    pol_f = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg,
        source_peaks=fused.source_normal_peaks_,
        source_normal_mean=fused.source_normal_mean_,
        source_normal_std=fused.source_normal_std_,
        device_spec=east_spec,
    )
    return fused, pol_f, tau_tr, tau_tt


def test_intrashot_prefix_truncation_causality_including_shot_54818(fusion_assets: dict[str, Any]) -> None:
    """Exact `< 1e-5` intra-shot prefix-truncation causality on real EAST shots INCLUDING 54818."""
    splits_east = load_east_splits()
    s1_shots = splits_east["S1_unseen2172"]
    assert 54818 in s1_shots

    # Pick shot 54818 (the exact shot leaked by whole-shot ledger fusion!) + 1 safe + 1 disruptive EAST shot
    extra_safe = next(s for s in s1_shots[:40] if s != 54818 and not read_outcome("EAST", s).is_disrupt)
    extra_dis = next(s for s in s1_shots[:40] if s != 54818 and read_outcome("EAST", s).is_disrupt)
    test_shots = [54818, extra_safe, extra_dis]

    fused, pol_f, tau_tr, tau_tt = _build_fresh_fused_pair(fusion_assets, weight_tt=0.15)
    east_spec = fusion_assets["east_spec"]
    scales = fusion_assets["scales"]
    stride = int(fusion_assets["tt_cfg"].stride)

    for sid in test_shots:
        sig_full = read_signals("EAST", sid)
        sd_full = batch_extract(sig_full, stride=stride, source_scales=scales, device_spec=east_spec)
        pb_full = fused.score_shot(
            sd_full,
            ip_band="unknown",
            tau_tree=tau_tr,
            tau_tt=tau_tt,
            tau_watch_tree=tau_tr - 0.5,
            tau_watch_tt=tau_tt - 0.5,
        )
        assert pb_full["started_neutral"] and pb_full["reset_at_end"]

        # Verify exact 5 ms margin-fusion identity: z_f(t) == w_tr*(z_tr(t)-tau_tr) + w_tt*(z_tt(t)-tau_tt)
        z_expected = fused.w_tree * (pb_full["tree_logit"] - tau_tr) + fused.w_tt * (pb_full["tt_logit"] - tau_tt)
        assert float(np.max(np.abs(pb_full["total_logit"] - z_expected))) < 1e-12

        tres_full = pol_f.score_shot(
            pb_full["total_logit"],
            sd_full.times_grid,
            vde_power=sd_full.vde_power,
            coherence=sd_full.coherence,
            ip_band="unknown",
        )

        # For shot 54818, explicitly cut right after 3.135s (BEFORE r6b's 6.040s peak!) AND at 6.000s
        if sid == 54818:
            t0 = float(sig_full.times[0])
            cut_samples = [
                round((3.200 - t0) * 1000.0),  # right after v4b's 3.135s alarm, long before r6b's 6.040s peak!
                round((4.500 - t0) * 1000.0),
                round((6.000 - t0) * 1000.0),  # 40 ms before r6b's 6.040s alarm!
            ]
            cut_samples = [c for c in cut_samples if 150 <= c < len(sig_full.times) - 20]
            assert len(cut_samples) >= 2
        else:
            n_tot = len(sig_full.times)
            cut_samples = [max(150, n_tot // 3), max(250, (2 * n_tot) // 3)]

        for cut_n in cut_samples:
            # 1) Hard prefix truncation
            sig_tr = _truncate_signals(sig_full, cut_n)
            sd_tr = batch_extract(sig_tr, stride=stride, source_scales=scales, device_spec=east_spec)
            pb_tr = fused.score_shot(
                sd_tr,
                ip_band="unknown",
                tau_tree=tau_tr,
                tau_tt=tau_tt,
                tau_watch_tree=tau_tr - 0.5,
                tau_watch_tt=tau_tt - 0.5,
            )
            m = len(sd_tr.times_grid)
            diff_trunc = float(np.max(np.abs(pb_tr["total_logit"] - pb_full["total_logit"][:m])))
            assert diff_trunc < 1e-5, f"Shot {sid} cut={cut_n}: prefix-truncation diff={diff_trunc:.3e} >= 1e-5"

            # Verify causal T6 alarm decision on prefix agrees with full shot for all timestamps <= t_cut
            tres_tr = pol_f.score_shot(
                pb_tr["total_logit"],
                sd_tr.times_grid,
                vde_power=sd_tr.vde_power,
                coherence=sd_tr.coherence,
                ip_band="unknown",
            )
            t_cut = float(sd_tr.times_grid[-1])
            if tres_full.alarm_time is not None and tres_full.alarm_time <= t_cut:
                assert tres_tr.alarm_time == pytest.approx(tres_full.alarm_time, abs=1e-9)
                assert tres_tr.alarm_idx == tres_full.alarm_idx
            else:
                assert tres_tr.alarm_time is None

            # 2) Future-tail corruption after cut_n (guarantees zero future peeking from samples > cut_n!)
            sig_mut = _mutate_signals_after(sig_full, cut_n)
            sd_mut = batch_extract(sig_mut, stride=stride, source_scales=scales, device_spec=east_spec)
            pb_mut = fused.score_shot(
                sd_mut,
                ip_band="unknown",
                tau_tree=tau_tr,
                tau_tt=tau_tt,
                tau_watch_tree=tau_tr - 0.5,
                tau_watch_tt=tau_tt - 0.5,
            )
            # Only compare strictly prior grid indices whose 1 kHz sample index < cut_n
            m_strict = int(np.sum(np.arange(0, len(sig_full.times), stride) < cut_n))
            diff_mut = float(np.max(np.abs(pb_mut["total_logit"][:m_strict] - pb_full["total_logit"][:m_strict])))
            assert diff_mut < 1e-5, f"Shot {sid} cut={cut_n}: future-tail tamper diff={diff_mut:.3e} >= 1e-5"


def test_cross_shot_future_tamper_zero_error(fusion_assets: dict[str, Any]) -> None:
    """Exact 0 error on shots `0..k` when mutating shot `k+1`'s waveforms AND outcome."""
    splits_east = load_east_splits()
    # Short chronological EAST stream including shot 54818 at index 5, with shot k+1 at index 6 mutated
    s1 = splits_east["S1_unseen2172"]
    idx_54818 = s1.index(54818)
    seq = list(s1[idx_54818 - 5 : idx_54818 + 3])  # 8 real chronological EAST shots; 54818 is index 5 (k=5)
    assert seq[5] == 54818
    k_idx = 5
    tamper_sid = seq[k_idx + 1]

    sig_orig = read_signals("EAST", tamper_sid)
    sig_tampered = _mutate_signals_after(sig_orig, 0)  # corrupt ENTIRE waveform of shot k+1
    out_orig = read_outcome("EAST", tamper_sid)
    flipped_disrupt = not out_orig.is_disrupt
    out_tampered = ShotOutcome(
        device=out_orig.device,
        shot=out_orig.shot,
        is_disrupt=flipped_disrupt,
        down_time=(float(sig_orig.times[-1]) - 0.25) if flipped_disrupt else None,
        adv_time_ms=None,
    )

    res_a = _run_fusion_stream(
        fusion_assets["tree_foundation"],
        fusion_assets["tree_cfg_raw"],
        fusion_assets["tt_bundle"],
        fusion_assets["tt_cfg"],
        seq,
        stream_name="tamper_clean",
        weight_tt=0.15,
        cache=fusion_assets["cache"],
        progress_every=0,
        return_records=True,
    )
    res_b = _run_fusion_stream(
        fusion_assets["tree_foundation"],
        fusion_assets["tree_cfg_raw"],
        fusion_assets["tt_bundle"],
        fusion_assets["tt_cfg"],
        seq,
        stream_name="tamper_mutated",
        weight_tt=0.15,
        cache=fusion_assets["cache"],
        progress_every=0,
        signal_overrides={tamper_sid: sig_tampered},
        outcome_overrides={tamper_sid: out_tampered},
        return_records=True,
    )

    iss_a, sco_a = res_a["issued_records"], res_a["scored_records"]
    iss_b, sco_b = res_b["issued_records"], res_b["scored_records"]

    # Shots 0..k MUST be bit-identically unaffected by mutating shot k+1's waveform & outcome!
    issued_keys = (
        "rank",
        "shot",
        "alarm_time",
        "alarm_idx",
        "threshold",
        "tau_tree",
        "tau_tt",
        "shot_peak",
        "trigger_branch",
        "fusion_mode",
        "jtext_contribution_share",
        "model_version",
        "scores_sha256",
    )
    scored_keys = (
        "rank",
        "shot",
        "is_disrupt",
        "down_time",
        "alarm_time",
        "threshold",
        "tau_tree",
        "tau_tt",
        "outcome_kind",
        "lead_ms",
        "timely_peak",
        "margin_peak",
        "trigger_branch",
        "model_version",
        "refit_happened",
        "recal_n",
    )
    for i in range(k_idx + 1):
        for key in issued_keys:
            assert iss_a[i][key] == iss_b[i][key], f"Cross-shot leak on shot {seq[i]} issued[{key}]"
        for key in scored_keys:
            assert sco_a[i][key] == sco_b[i][key], f"Cross-shot leak on shot {seq[i]} scored[{key}]"

    # Confirm the tamper on shot k+1 was non-trivial (actually altered shot k+1's scores & outcome!)
    assert iss_a[k_idx + 1]["scores_sha256"] != iss_b[k_idx + 1]["scores_sha256"]
    assert sco_a[k_idx + 1]["is_disrupt"] != sco_b[k_idx + 1]["is_disrupt"]


def test_sealed_fusion_ledger_forbidden_keys_and_decimal_parity(
    fusion_assets: dict[str, Any], tmp_path: Path
) -> None:
    """Zero forbidden keys in issued records, valid SHA-256 receipts, and exact Decimal > 0.030 parity."""
    splits_east = load_east_splits()
    s1 = splits_east["S1_unseen2172"]
    idx_54818 = s1.index(54818)
    seq = list(s1[idx_54818 - 4 : idx_54818 + 6])  # 10 real shots including 54818

    ledger_stem = tmp_path / "causal_fusion_r6b_v4b"
    res = _run_fusion_stream(
        fusion_assets["tree_foundation"],
        fusion_assets["tree_cfg_raw"],
        fusion_assets["tt_bundle"],
        fusion_assets["tt_cfg"],
        seq,
        stream_name="ledger_parity",
        weight_tt=0.15,
        cache=fusion_assets["cache"],
        ledger_stem=ledger_stem,
        progress_every=0,
    )

    assert res["runtime"]["intra_shot_strictly_causal"] is True
    assert res["runtime"]["cross_shot_strictly_causal"] is True
    assert res["runtime"]["both_frozen_immutable"] is True
    assert res["runtime"]["fast_hygiene_violations"] == 0

    iss_path = Path(res["ledger"]["issued_path"])
    sco_path = Path(res["ledger"]["scored_path"])
    assert verify_sealed_ledger(iss_path, sco_path) is True

    iss_rows = _read_gz_jsonl(iss_path)
    sco_rows = _read_gz_jsonl(sco_path)
    assert len(iss_rows) == len(seq) == len(sco_rows)

    tp_dec = fp_dec = 0
    for ir, sr in zip(iss_rows, sco_rows):
        leaked = FORBIDDEN_ISSUED_KEYS & set(ir.keys())
        assert not leaked, f"Shot {ir.get('shot')} issued record leaked forbidden keys: {leaked}"
        assert ir["fusion_mode"] == "stepwise_5ms_causal_margin_waveform"
        assert ir["alarm_time"] == sr["alarm_time"]
        assert ir["threshold"] == sr["threshold"]

        sid = int(ir["shot"])
        raw_out = read_outcome("EAST", sid)
        assert bool(sr["is_disrupt"]) == bool(raw_out.is_disrupt)
        at = ir["alarm_time"]
        if raw_out.is_disrupt:
            assert raw_out.down_time is not None
            assert float(sr["down_time"]) == pytest.approx(float(raw_out.down_time), abs=1e-9)
            if at is not None:
                lead_dec = Decimal(str(float(raw_out.down_time))) - Decimal(str(float(at)))
                expected_timely = lead_dec > Decimal("0.030")
                actual_timely = sr["outcome_kind"] in ("Near", "Early")
                assert actual_timely == expected_timely, f"Decimal parity mismatch on shot {sid}"
                if expected_timely:
                    tp_dec += 1
        else:
            if at is not None:
                assert sr["outcome_kind"] == "FP"
                fp_dec += 1
            else:
                assert sr["outcome_kind"] == "TN"

    assert tp_dec == int(res["metrics"]["timely_tp"])
    assert fp_dec == int(res["metrics"]["fp"])

    # Exact Decimal boundary edge checks: > 0.030 strictly (0.030000 is Late, 0.030001 is Near)
    k_eq, _ = classify_alarm(5.000, 5.030, deadline_ms=30.0)
    k_gt, _ = classify_alarm(4.999999, 5.030, deadline_ms=30.0)
    k_5ms, _ = classify_alarm(4.995, 5.030, deadline_ms=30.0)
    assert k_eq == "Late"
    assert k_gt == "Near"
    assert k_5ms == "Near"


def test_stage_ledger_fusion_refuses_without_explicit_opt_in() -> None:
    """Non-causal whole-shot ledger fusion MUST refuse silently running via both API and CLI."""
    with pytest.raises(RuntimeError, match="allow-noncausal-ledger-approx"):
        stage_ledger_fusion(round_name="phystt_ple_sota", tree_partner="r6b")

    with pytest.raises(RuntimeError, match="allow-noncausal-ledger-approx"):
        _run_single_causal_ledger_fusion(
            R6B_DIR / "ledgers_r6b_sota",
            V4_DIR / "ledgers_phystt_ple_sota",
            "dev421",
            0.15,
        )

    proc = subprocess.run(
        [
            sys.executable,
            str(_PHYS_SOTA_DIR / "run_transformer_sota.py"),
            "--stage",
            "ledger_fusion",
            "--tree-partner",
            "r6b",
        ],
        cwd=str(_CODE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "allow-noncausal-ledger-approx" in (proc.stderr + proc.stdout)


def test_sealed_r6b_reverse_ledgers_raw_hdf5_decimal_parity() -> None:
    """Verify sealed `r6b_sota` reverse `EAST -> J-TEXT TEST220` ledgers against raw J-TEXT HDF5."""
    assert R6B_REV_LEDGER_DIR.exists(), f"Missing sealed reverse ledger dir {R6B_REV_LEDGER_DIR}"
    assert R6B_GEN_PROOFS_PATH.exists(), f"Missing {R6B_GEN_PROOFS_PATH}"

    gen_proofs = json.loads(R6B_GEN_PROOFS_PATH.read_text(encoding="utf-8"))
    ref_rev = gen_proofs["reverse_EAST_to_JTEXT_TEST220"]
    jt_test220 = load_jtext_splits()["test"]

    for dl_ms in (10.0, 30.0):
        dl_key = f"gt{int(dl_ms)}ms"
        cutoff_dec = Decimal(str(float(dl_ms))) / Decimal(1000)
        for run_key in (dl_key, f"{dl_key}_frozen_zs"):
            iss_p = R6B_REV_LEDGER_DIR / f"reverse_EAST_to_JTEXT_{run_key}_issued.jsonl.gz"
            sco_p = R6B_REV_LEDGER_DIR / f"reverse_EAST_to_JTEXT_{run_key}_scored.jsonl.gz"
            assert iss_p.exists() and sco_p.exists(), f"Missing sealed reverse ledger for {run_key}"
            assert verify_sealed_ledger(iss_p, sco_p) is True

            iss_rows = _read_gz_jsonl(iss_p)
            sco_rows = _read_gz_jsonl(sco_p)
            assert [int(r["shot"]) for r in iss_rows] == [int(s) for s in jt_test220]

            tp_dec = fp_dec = d_dec = n_dec = 0
            for ir, sr in zip(iss_rows, sco_rows):
                assert not (FORBIDDEN_ISSUED_KEYS & set(ir.keys()))
                assert ir["alarm_time"] == sr["alarm_time"]
                sid = int(ir["shot"])
                raw_out = read_outcome("J-TEXT", sid)
                assert bool(sr["is_disrupt"]) == bool(raw_out.is_disrupt)
                at = ir["alarm_time"]
                if raw_out.is_disrupt:
                    d_dec += 1
                    assert raw_out.down_time is not None
                    assert float(sr["down_time"]) == pytest.approx(float(raw_out.down_time), abs=1e-9)
                    if at is not None:
                        lead_dec = Decimal(str(float(raw_out.down_time))) - Decimal(str(float(at)))
                        if lead_dec > cutoff_dec:
                            tp_dec += 1
                else:
                    n_dec += 1
                    if at is not None:
                        fp_dec += 1

            ref_m = ref_rev[run_key]["metrics"]
            assert d_dec == int(ref_m["D"]) == 110
            assert n_dec == int(ref_m["N"]) == 110
            assert tp_dec == int(ref_m["timely_tp"]), f"{run_key}: TP {tp_dec} != {ref_m['timely_tp']}"
            assert fp_dec == int(ref_m["fp"]), f"{run_key}: FP {fp_dec} != {ref_m['fp']}"


@pytest.fixture(scope="module")
def v7_fusion_assets() -> dict[str, Any]:
    assert R6B_CFG_PATH.exists(), f"Missing {R6B_CFG_PATH}"
    assert R6B_CKPT_PATH.exists(), f"Missing {R6B_CKPT_PATH}"
    assert V5B_CKPT_PATH.exists(), f"Missing {V5B_CKPT_PATH}"

    cache = _PhysV5CacheAdapter(enabled=True)
    jt_spec = get_tokamak_spec("J-TEXT")
    east_spec = get_tokamak_spec("EAST")
    scales = cache.get_or_fit_source_scales(source_device="J-TEXT", device_spec=jt_spec)

    tree_cfg_raw = json.loads(R6B_CFG_PATH.read_text(encoding="utf-8"))
    tree_foundation = TrueTransferFastSlowModel.load(R6B_CKPT_PATH)

    raw_v6 = json.loads(V6_CFG_PATH.read_text(encoding="utf-8"))
    raw_v6["name"] = "phystt_v7_test"
    tt_cfg = config_from_dict(raw_v6)
    tt_model_base = PhysTTv7Model.load(V5B_CKPT_PATH, device_spec=east_spec)
    tt_bundle = PhysTTSourceBundle(
        tag=tt_cfg.source_tag,
        source_scales=scales,
        model=tt_model_base,
        source_summary={},
    )
    return {
        "cache": cache,
        "scales": scales,
        "east_spec": east_spec,
        "tree_cfg_raw": tree_cfg_raw,
        "tree_foundation": tree_foundation,
        "tt_cfg": tt_cfg,
        "tt_bundle": tt_bundle,
    }


def _build_v7_fused_pair(v7_assets: dict[str, Any]) -> tuple[DualFamilyPhysTTTreeModel, float, float]:
    east_spec = v7_assets["east_spec"]
    tree_cfg_raw = v7_assets["tree_cfg_raw"]
    tt_cfg = v7_assets["tt_cfg"]

    t_ov = dict(tree_cfg_raw.get("transfer_overrides") or {})
    t_ov["use_monotone_constraints"] = bool(tree_cfg_raw.get("use_monotone_constraints", True))
    t_ov["use_east_fls"] = bool(tree_cfg_raw.get("use_east_fls", True))
    t_ov["use_global_interaction"] = bool(tree_cfg_raw.get("use_global_interaction", True))
    t_ov["deadline_ms"] = 30.0
    t_ov["n_jobs"] = 4
    tree_model = v7_assets["tree_foundation"].clone_fresh_for_stream(
        device_spec=east_spec,
        use_jtext_core=True,
        use_fast_intra=True,
        use_slow_inter=True,
        use_leaf_calib=True,
        use_residual_adapter=True,
        use_proto_memory=False,
        use_inter_input_align=False,
        config_overrides=t_ov,
    )
    tt_ov = dict(tt_cfg.model_overrides)
    tt_ov["deadline_ms"] = 30.0
    tt_model = v7_assets["tt_bundle"].model.clone_fresh_for_stream(
        device_spec=east_spec,
        use_jtext_core=True,
        use_fast_intra=True,
        use_slow_inter=True,
        use_slow_lora=True,
        use_slow_head=True,
        use_rsi_warm_prior=True,
        config_overrides=tt_ov,
    )

    tcfg_dict = ThresholdConfig(policy_name="T6_smooth_oof_logit_pid").serialize()
    tcfg_dict.update(dict(tree_cfg_raw.get("threshold_overrides") or {}))
    tcfg_dict["policy_name"] = "T6_smooth_oof_logit_pid"
    tcfg_dict["deadline_ms"] = 30.0
    tcfg = ThresholdConfig(**tcfg_dict)
    pol_tr = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg,
        source_peaks=tree_model.source_normal_peaks_,
        source_normal_mean=tree_model.source_normal_mean_,
        source_normal_std=tree_model.source_normal_std_,
        device_spec=east_spec,
    )
    pol_tt = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tt_cfg.to_threshold_config(),
        source_peaks=tt_model.source_normal_peaks_,
        source_normal_mean=tt_model.source_normal_mean_,
        source_normal_std=tt_model.source_normal_std_,
        device_spec=east_spec,
    )
    tau_tr = float(pol_tr.get_thresholds("unknown")["tau_warn"])
    tau_tt = float(pol_tt.get_thresholds("unknown")["tau_warn"])

    dual_cfg = DualTimescaleWeightConfig.from_dict(OnlineHedgeConfig.v7_defaults().serialize())
    dual_weighter = DualTimescaleFusionWeighter(dual_cfg)
    fused = DualFamilyPhysTTTreeModel(
        tree_model,
        tt_model,
        tau_tree_init=tau_tr,
        tau_tt_init=tau_tt,
        dual_weighter=dual_weighter,
    )
    return fused, tau_tr, tau_tt


def test_v7_dual_timescale_truncation_causality(v7_fusion_assets: dict[str, Any]) -> None:
    """v7 DualFamilyPhysTTTreeModel strict `< 1e-6` truncation causality on `z_fused` and `w_tt_trace`."""
    splits_east = load_east_splits()
    s2_shots = splits_east["S2_ext2593"]
    safe_sid = next(s for s in s2_shots[:60] if not read_outcome("EAST", s).is_disrupt)
    dis_sid = next(s for s in s2_shots[:60] if read_outcome("EAST", s).is_disrupt)
    test_shots = [54818, safe_sid, dis_sid]

    fused, tau_tr, tau_tt = _build_v7_fused_pair(v7_fusion_assets)
    east_spec = v7_fusion_assets["east_spec"]
    scales = v7_fusion_assets["scales"]
    stride = int(v7_fusion_assets["tt_cfg"].stride)
    cuts = (10, 20, 25, 65, 180)

    for rank_i, sid in enumerate(test_shots, 1):
        sig_full = read_signals("EAST", sid)
        sd_full = extract_phys65_v5(sig_full, stride=stride, source_scales=scales, device_spec=east_spec)
        pb_full = fused.score_shot(
            sd_full,
            ip_band="unknown",
            tau_tree=tau_tr,
            tau_tt=tau_tt,
            tau_watch_tree=tau_tr - 0.5,
            tau_watch_tt=tau_tt - 0.5,
            rank=rank_i,
        )
        assert pb_full["started_neutral"] and pb_full["reset_at_end"]
        assert pb_full["intra_ttt_n_params_updated"] >= 50_000
        assert pb_full["intra_ttt_delta_l2_norm"] > 0.0
        assert len(pb_full["w_tt_trace"]) == len(pb_full["total_logit"])

        for t_cut in cuts:
            if len(sig_full.times) <= t_cut:
                continue
            sig_tr = _truncate_signals(sig_full, t_cut)
            sd_tr = extract_phys65_v5(sig_tr, stride=stride, source_scales=scales, device_spec=east_spec)
            pb_tr = fused.score_shot(
                sd_tr,
                ip_band="unknown",
                tau_tree=tau_tr,
                tau_tt=tau_tt,
                tau_watch_tree=tau_tr - 0.5,
                tau_watch_tt=tau_tt - 0.5,
                rank=rank_i,
            )
            g_cut = len(sd_tr.times_grid)
            diff_z = float(np.max(np.abs(pb_tr["total_logit"] - pb_full["total_logit"][:g_cut])))
            diff_w = float(np.max(np.abs(pb_tr["w_tt_trace"] - pb_full["w_tt_trace"][:g_cut])))
            assert diff_z < 1e-6, f"v7 truncation z_fused diff={diff_z:.3e} >= 1e-6 (shot={sid}, cut={t_cut})"
            assert diff_w < 1e-6, f"v7 truncation w_tt_trace diff={diff_w:.3e} >= 1e-6 (shot={sid}, cut={t_cut})"

            sig_mut = _mutate_signals_after(sig_full, t_cut)
            sd_mut = extract_phys65_v5(sig_mut, stride=stride, source_scales=scales, device_spec=east_spec)
            pb_mut = fused.score_shot(
                sd_mut,
                ip_band="unknown",
                tau_tree=tau_tr,
                tau_tt=tau_tt,
                tau_watch_tree=tau_tr - 0.5,
                tau_watch_tt=tau_tt - 0.5,
                rank=rank_i,
            )
            m_strict = int(np.sum(np.arange(0, len(sig_full.times), stride) < t_cut))
            if m_strict > 0:
                diff_mz = float(np.max(np.abs(pb_mut["total_logit"][:m_strict] - pb_full["total_logit"][:m_strict])))
                diff_mw = float(np.max(np.abs(pb_mut["w_tt_trace"][:m_strict] - pb_full["w_tt_trace"][:m_strict])))
                assert diff_mz < 1e-6, f"v7 tamper z_fused diff={diff_mz:.3e} >= 1e-6 (shot={sid}, cut={t_cut})"
                assert diff_mw < 1e-6, f"v7 tamper w_tt_trace diff={diff_mw:.3e} >= 1e-6 (shot={sid}, cut={t_cut})"


def test_v7_ablation_cells_a0_to_a5_contract(v7_fusion_assets: dict[str, Any], tmp_path: Path) -> None:
    """Contract test for all 8 decoupling ablation cells (`A0..A5`) and pre-reveal ledger schema."""
    splits_east = load_east_splits()
    s2 = splits_east["S2_ext2593"]
    safe_4 = [s for s in s2[:120] if not read_outcome("EAST", s).is_disrupt][:4]
    dis_2 = [s for s in s2[:120] if read_outcome("EAST", s).is_disrupt][:2]
    mini_seq = [safe_4[0], dis_2[0], safe_4[1], safe_4[2], dis_2[1], safe_4[3]]

    tree_cfg_fast_refit = json.loads(json.dumps(v7_fusion_assets["tree_cfg_raw"]))
    tree_cfg_fast_refit["transfer_overrides"]["min_support_per_class"] = 1
    tree_cfg_fast_refit["transfer_overrides"]["refit_every_early"] = 2

    tt_cfg_fast_refit = config_from_dict(
        {
            **v7_fusion_assets["tt_cfg"].serialize(),
            "model_overrides": {
                **v7_fusion_assets["tt_cfg"].model_overrides,
                "min_support_per_class": 1,
                "refit_every_early": 2,
                "refit_epochs": 1,
                "refit_epochs_max": 1,
                "refit_max_target_windows": 256,
            },
        }
    )

    required_prereveal_keys = {
        "w_tt_inter_locked",
        "w_tt_intra_mean",
        "w_tt_intra_min",
        "w_tt_intra_max",
        "w_tt_intra_std",
        "w_tt_at_alarm",
        "intra_ttt_n_params_updated",
        "intra_ttt_delta_l2_norm",
    }

    for cname, sw in FUSION_V7_ABLATION_CELLS.items():
        stem = tmp_path / f"cell_{cname}"
        res = _run_fusion_stream(
            v7_fusion_assets["tree_foundation"],
            tree_cfg_fast_refit,
            v7_fusion_assets["tt_bundle"],
            tt_cfg_fast_refit,
            mini_seq,
            stream_name=f"contract_{cname}",
            weight_mode="dual_timescale_intra_inter",
            ablation_cell=cname,
            cache=v7_fusion_assets["cache"],
            ledger_stem=stem,
            progress_every=0,
            return_records=True,
        )
        rt = res["runtime"]
        iss_rows = _read_gz_jsonl(Path(res["ledger"]["issued_path"]))
        assert verify_sealed_ledger(Path(res["ledger"]["issued_path"]), Path(res["ledger"]["scored_path"])) is True
        assert rt["weight_mode"] == "dual_timescale_intra_inter"
        assert rt["tree_use_fast_intra"] is False
        assert rt["w_tt_init"] == pytest.approx(0.30, abs=1e-12)
        assert rt["fast_hygiene_violations"] == 0
        assert rt["both_frozen_immutable"] is True

        # Safe-shot causal scale standardization runs across ALL cells (even use_inter_weight=False)
        assert float(iss_rows[0]["sigma_tree_locked"]) == pytest.approx(1.5, abs=1e-12)
        assert any(abs(float(r["sigma_tree_locked"]) - 1.5) > 1e-6 for r in iss_rows[1:])

        for ir in iss_rows:
            assert not (FORBIDDEN_ISSUED_KEYS & set(ir.keys()))
            assert required_prereveal_keys.issubset(set(ir.keys()))

        if sw["force_use_fast_intra"]:
            assert max(int(r["intra_ttt_n_params_updated"]) for r in iss_rows) >= 50_000
            assert max(float(r["intra_ttt_delta_l2_norm"]) for r in iss_rows) > 0.0
        else:
            assert all(int(r["intra_ttt_n_params_updated"]) == 0 for r in iss_rows)
            assert all(float(r["intra_ttt_delta_l2_norm"]) == 0.0 for r in iss_rows)

        if sw["force_use_slow_inter"]:
            assert rt["n_refits"] >= 1
            assert max(int(r["model_version"]) for r in iss_rows) >= 1
        else:
            assert rt["n_refits"] == 0
            assert all(int(r["model_version"]) == 0 for r in iss_rows)

        if sw["use_intra_weight"]:
            assert max(float(r["w_tt_intra_std"]) for r in iss_rows) > 0.0
        else:
            assert all(float(r["w_tt_intra_std"]) == pytest.approx(0.0, abs=1e-12) for r in iss_rows)

        if not sw["use_inter_weight"]:
            assert all(float(r["w_tt_inter_locked"]) == pytest.approx(0.30, abs=1e-12) for r in iss_rows)
        else:
            # Post-reveal updates occur when use_inter_weight=True (weights evolve away from 0.30 across reveals)
            assert any(abs(float(r["w_tt_inter_locked"]) - 0.30) > 1e-6 for r in iss_rows)

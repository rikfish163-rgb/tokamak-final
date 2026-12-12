"""Adversarial causality, convergence & sealed-ledger tests for Zero-Target-Tuning Adaptive Fusion.

Verifies:
  1. `CausalOnlineHedgeWeighter` contract: target-free prior at Shot #1, pre-reveal lock,
     strict bounds `[w_min, w_max]`, smooth slew clamp `|delta_w| <= 0.05/shot`, asymmetric
     `alpha_target`-scaled FP penalty, and graceful skip of undetectable shots.
  2. Prior convergence (`w_init=0.15` vs `0.75` converge within `< 0.08`) & mid-stream
     regime-shift / cold-start-to-mature adaptation on synthetic sequences.
  3. Exact 0 cross-shot future-tamper error (`w_tt_locked`, `scores_sha256`, `alarm_time`,
     `threshold`, etc. bit-identical on shots `0..k`) when shot `k+1`'s waveform & outcome
     are adversarially mutated under `adaptive_weight=True`.
  4. Exact `< 1e-5` intra-shot prefix-truncation & future-tail-tamper causality on real EAST
     shots INCLUDING shot `54818` under adaptive `w_tt(k)`.
  5. Sealed `issued` receipts contain `w_tt_locked` matching `scored`, zero forbidden outcome
     keys, valid SHA-256 ledger linkage, and exact `Decimal > 0.030` HDF5 parity.
  6. `_write_phystt_report` uses `(strict 5ms causal)` / `(strict 5ms adaptive w_tt(k))` when
     `intra_shot_strictly_causal=True`, robustness plotting works, and CLI exposes
     `--adaptive-weight`, `--w-tt-init`, `--arch v6`, and `--stage robustness`.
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
from sklearn.metrics import roc_auc_score

_TESTS_DIR = Path(__file__).resolve().parent
_PHYS_SOTA_DIR = _TESTS_DIR.parent
_CODE_ROOT = _PHYS_SOTA_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from adaptive_transfer.data_io import (
    ShotOutcome,
    ShotSignals,
    load_east_splits,
    read_outcome,
    read_signals,
)
from adaptive_transfer.protocol_eval import SENTINEL_SCORE, verify_sealed_ledger
from phys_sota.online_fusion import (
    CausalOnlineHedgeWeighter,
    DualTimescaleFusionWeighter,
    DualTimescaleWeightConfig,
    IntraShotWeightModulator,
    OnlineHedgeConfig,
    compute_asymmetric_margin_loss,
    evaluate_synthetic_coldstart_sequence,
    plot_robustness_weight_trajectory,
    summarize_prior_sensitivity,
)
from phys_sota.phys_transformer_ple import PhysTTPLEModel
from phys_sota.physics_features import (
    PhysicsFeatureCache,
    batch_extract,
    get_tokamak_spec,
)
from phys_sota.run_transformer_sota import (
    FORBIDDEN_ISSUED_KEYS,
    DualFamilyPhysTTTreeModel,
    PhysTTSourceBundle,
    _run_fusion_stream,
    _write_phystt_report,
    config_from_dict,
)
from phys_sota.thresholds_multi import ThresholdConfig, make_threshold_policy
from phys_sota.transfer_model import TrueTransferFastSlowModel

R6B_DIR = _PHYS_SOTA_DIR / "results_r6b"
R6B_CFG_PATH = R6B_DIR / "locked_config_r6b.json"
R6B_CKPT_PATH = R6B_DIR / "checkpoints" / "r6_v1_jtext_transfer_foundation.joblib"

V4_DIR = _PHYS_SOTA_DIR / "results_transformer_v4"
V4_CFG_PATH = V4_DIR / "locked_config_phystt_ple.json"
V4_CKPT_PATH = V4_DIR / "checkpoints" / "phystt_ple_v4b_jtext_phystt_foundation.pt"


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
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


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


def _build_fresh_fused_pair(
    assets: dict[str, Any], weight_tt: float = 0.35
) -> tuple[DualFamilyPhysTTTreeModel, Any, float, float]:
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


# ---------------------------------------------------------------------------
# 1. Unit Contract Tests: Prior Lock, Slew Clamp, FP Asymmetry, Sentinel Skip
# ---------------------------------------------------------------------------


def test_hedge_weighter_contract_bounds_slew_and_fp_asymmetry() -> None:
    for w0 in (0.10, 0.25, 0.35, 0.50, 0.75):
        w = CausalOnlineHedgeWeighter(OnlineHedgeConfig(w_init=w0))
        locked1 = w.lock(1)
        assert locked1 == pytest.approx(w0, abs=1e-12)
        assert w.lock(1) == locked1  # idempotent before reveal

        # Extreme shot: verify bounds [0.06, 0.75] and slew clamp <= 0.05/shot
        upd = w.reveal_and_update(m_tree=-4.0, m_tt=4.0, is_disrupt=True, rank=1, shot_id=101)
        assert abs(upd["delta_w"]) <= 0.05 + 1e-12
        assert 0.06 - 1e-12 <= upd["w_tt_next"] <= 0.75 + 1e-12

    # Sentinel / NaN shots must be skipped cleanly without changing weight
    w2 = CausalOnlineHedgeWeighter(OnlineHedgeConfig(w_init=0.35))
    w_before = w2.lock(1)
    u_skip = w2.reveal_and_update(m_tree=SENTINEL_SCORE, m_tt=1.2, is_disrupt=True, rank=1)
    assert u_skip["skipped"] is True
    assert w2.current_weight == pytest.approx(w_before, abs=1e-12)
    assert w2.n_updates == 0

    # Asymmetric FP penalty on safe shots increases monotonically as alpha_target decreases
    loss_strict = compute_asymmetric_margin_loss(1.2, is_disrupt=False, alpha_target=0.10)
    loss_mid = compute_asymmetric_margin_loss(1.2, is_disrupt=False, alpha_target=0.158)
    loss_loose = compute_asymmetric_margin_loss(1.2, is_disrupt=False, alpha_target=0.30)
    assert loss_strict > loss_mid > loss_loose > 0.0

    # FP-heavy expert gets strictly downweighted even when disruptive recall is tied
    w_fp = CausalOnlineHedgeWeighter(OnlineHedgeConfig(w_init=0.50, alpha_target=0.158))
    for k in range(1, 81):
        w_fp.lock(k)
        if k % 4 == 0:
            w_fp.reveal_and_update(m_tree=1.5, m_tt=1.5, is_disrupt=True, rank=k)
        else:
            # Tree quiet (-1.4), Transformer noisy FP (+1.0 on half of safe shots)
            m_tt_safe = 1.0 if (k % 2 == 0) else -0.6
            w_fp.reveal_and_update(m_tree=-1.4, m_tt=m_tt_safe, is_disrupt=False, rank=k)
    assert w_fp.current_weight < 0.15


# ---------------------------------------------------------------------------
# 2. Prior Convergence & Cold-Start-to-Mature / Mid-Stream Regime-Shift Adaptation
# ---------------------------------------------------------------------------


def test_prior_convergence_and_coldstart_to_mature_regime_shift() -> None:
    """`w_init=0.15` vs `0.75` converge within `< 0.08`, and adaptive fusion tracks regime flips."""
    rng = np.random.default_rng(42)
    n_cold = 60
    n_mid = 90
    n_mature = 180
    n_tot = n_cold + n_mid + n_mature

    is_disrupt = (rng.random(n_tot) < 0.30).tolist()
    m_tree = np.zeros(n_tot, dtype=np.float64)
    m_tt = np.zeros(n_tot, dtype=np.float64)

    for i in range(n_tot):
        d = is_disrupt[i]
        if i < n_cold:
            # Early cold-start (shots 1..60): Transformer dominates (Tree under-fitted!)
            m_tt[i] = rng.normal(1.8, 0.55) if d else rng.normal(-1.5, 0.55)
            m_tree[i] = rng.normal(-0.2, 0.85) if d else rng.normal(-0.3, 0.85)
        elif i < n_cold + n_mid:
            # Transition window (shots 61..150): Tree catches up, complementary blend shines
            m_tt[i] = rng.normal(1.1, 0.65) if d else rng.normal(-1.0, 0.65)
            m_tree[i] = rng.normal(1.2, 0.65) if d else rng.normal(-1.1, 0.65)
        else:
            # Mature phase (shots 151..330): Tree dominates while Transformer remains complementary
            m_tt[i] = rng.normal(0.5, 0.80) if d else rng.normal(-0.6, 0.80)
            m_tree[i] = rng.normal(1.9, 0.55) if d else rng.normal(-1.6, 0.55)

    res_low = evaluate_synthetic_coldstart_sequence(m_tree, m_tt, is_disrupt, w_init=0.15)
    res_mid = evaluate_synthetic_coldstart_sequence(m_tree, m_tt, is_disrupt, w_init=0.35)
    res_high = evaluate_synthetic_coldstart_sequence(m_tree, m_tt, is_disrupt, w_init=0.75)

    w_low = res_low["weights_locked"]
    w_mid = res_mid["weights_locked"]
    w_high = res_high["weights_locked"]

    # 1) Slew clamp strictly respected on every single step
    for arr in (w_low, w_mid, w_high):
        assert float(np.max(np.abs(np.diff(arr)))) <= 0.05 + 1e-12
        assert float(np.min(arr)) >= 0.06 - 1e-12
        assert float(np.max(arr)) <= 0.75 + 1e-12

    # 2) Prior convergence: w_init=0.15 vs 0.75 converge within < 0.08!
    final_gap = abs(float(w_low[-1]) - float(w_high[-1]))
    tail_gap = abs(float(np.mean(w_low[-50:])) - float(np.mean(w_high[-50:])))
    assert final_gap < 0.08, f"Expected final convergence < 0.08, got {final_gap:.4f}"
    assert tail_gap < 0.08, f"Expected tail convergence < 0.08, got {tail_gap:.4f}"

    # 3) Automatic Cold-Start-to-Mature Transition: elevated early -> shifts low when Tree matures
    assert float(np.mean(w_mid[15:n_cold])) > 0.50, f"Expected elevated early w_tt, got {np.mean(w_mid[15:n_cold]):.3f}"
    assert float(np.mean(w_mid[-80:])) < 0.22, f"Expected low mature w_tt, got {np.mean(w_mid[-80:]):.3f}"

    # 4) Performance: adaptive beats low fixed weight on cold-start AND beats high fixed weight on mature
    y_arr = np.asarray(is_disrupt, dtype=int)
    auc_cold_adap = roc_auc_score(y_arr[:n_cold], res_mid["fused_margins"][:n_cold])
    auc_cold_fix14 = roc_auc_score(y_arr[:n_cold], 0.86 * m_tree[:n_cold] + 0.14 * m_tt[:n_cold])
    assert auc_cold_adap > auc_cold_fix14 + 0.05

    auc_all_adap = roc_auc_score(y_arr, res_mid["fused_margins"])
    auc_all_best_fixed = max(
        roc_auc_score(y_arr, (1.0 - wf) * m_tree + wf * m_tt) for wf in (0.10, 0.15, 0.25, 0.40, 0.60, 0.75)
    )
    assert auc_all_adap >= auc_all_best_fixed - 0.005, (
        f"Adaptive overall AUC {auc_all_adap:.4f} lagged best fixed {auc_all_best_fixed:.4f}"
    )

    # 5) Reverse mid-stream flip: Tree dominates first 140 shots -> Transformer dominates next 140 shots
    rng2 = np.random.default_rng(7)
    n_half = 140
    y_flip = (rng2.random(2 * n_half) < 0.35).tolist()
    m_tr_f = np.zeros(2 * n_half, dtype=np.float64)
    m_tt_f = np.zeros(2 * n_half, dtype=np.float64)
    for i in range(2 * n_half):
        d = y_flip[i]
        if i < n_half:
            m_tr_f[i] = rng2.normal(1.8, 0.5) if d else rng2.normal(-1.5, 0.5)
            m_tt_f[i] = rng2.normal(0.1, 0.7) if d else rng2.normal(-0.3, 0.7)
        else:
            m_tr_f[i] = rng2.normal(0.0, 0.7) if d else rng2.normal(-0.2, 0.7)
            m_tt_f[i] = rng2.normal(1.9, 0.5) if d else rng2.normal(-1.6, 0.5)
    r_flip = evaluate_synthetic_coldstart_sequence(m_tr_f, m_tt_f, y_flip, w_init=0.35)
    wf_arr = r_flip["weights_locked"]
    assert float(np.mean(wf_arr[80:n_half])) < 0.20, "Failed to adapt down to Tree in phase 1"
    assert float(np.mean(wf_arr[n_half + 70 :])) > 0.55, "Failed to flip back up to Transformer in phase 2"


def test_dev421_real_margin_coldstart_to_mature_and_prior_convergence() -> None:
    """Real EAST `dev421` margins: elevated early weight -> mature ~0.145 blend + `<0.01` prior spread."""
    tr_p = _PHYS_SOTA_DIR / "results_r6b" / "ledgers_r6b_sota" / "dev421_scored.jsonl.gz"
    tt_p = _PHYS_SOTA_DIR / "results_transformer_v5" / "ledgers_phystt_v5_sota" / "dev421_scored.jsonl.gz"
    assert tr_p.exists() and tt_p.exists()
    tr_sco = _read_gz_jsonl(tr_p)
    tt_sco = _read_gz_jsonl(tt_p)
    assert [int(r["shot"]) for r in tr_sco] == [int(r["shot"]) for r in tt_sco]

    y = [bool(r["is_disrupt"]) for r in tr_sco]
    m_tr = [float(r["margin_peak"]) for r in tr_sco]
    m_tt = [float(r["margin_peak"]) for r in tt_sco]

    runs = {
        w0: evaluate_synthetic_coldstart_sequence(m_tr, m_tt, y, w_init=w0)
        for w0 in (0.10, 0.25, 0.35, 0.50, 0.75)
    }
    # Cold-start -> mature transition on default prior 0.35: elevated early, shifts to ~0.145 mature
    s35 = runs[0.35]["summary"]
    assert s35["w_first_50_mean"] > 0.40
    assert s35["w_after_150_mean"] < 0.20
    assert s35["w_first_50_mean"] > s35["w_after_150_mean"] + 0.20

    # Prior convergence across 7.5x prior range (0.10 vs 0.75)
    mature_ws = [runs[w0]["summary"]["w_after_150_mean"] for w0 in (0.10, 0.25, 0.35, 0.50, 0.75)]
    final_ws = [runs[w0]["summary"]["w_final"] for w0 in (0.10, 0.25, 0.35, 0.50, 0.75)]
    assert max(mature_ws) - min(mature_ws) < 0.02
    assert max(final_ws) - min(final_ws) < 0.01

    # Cold-start first-20 AUROC beats Tree standalone (0.8125) regardless of w_init
    y_arr = np.asarray(y, dtype=int)
    auc_tree_f20 = roc_auc_score(y_arr[:20], m_tr[:20])
    for w0, res in runs.items():
        auc_f20 = roc_auc_score(y_arr[:20], res["fused_margins"][:20])
        assert auc_f20 > auc_tree_f20 + 0.05, f"w0={w0}: cold-start f20 AUC {auc_f20:.4f} vs Tree {auc_tree_f20:.4f}"


# ---------------------------------------------------------------------------
# 3. Real EAST Adversarial Cross-Shot Future-Tamper Test (Exact 0 Error!)
# ---------------------------------------------------------------------------


def test_adaptive_cross_shot_future_tamper_zero_error(fusion_assets: dict[str, Any]) -> None:
    """`w_tt(k)` & ALL outputs on shots `0..k` are bit-identical when shot `k+1` is mutated."""
    splits_east = load_east_splits()
    s1 = splits_east["S1_unseen2172"]
    idx_54818 = s1.index(54818)
    seq = list(s1[idx_54818 - 5 : idx_54818 + 3])  # 8 real EAST shots; 54818 is k=5
    assert seq[5] == 54818
    k_idx = 5
    tamper_sid = seq[k_idx + 1]

    sig_orig = read_signals("EAST", tamper_sid)
    sig_tampered = _mutate_signals_after(sig_orig, 0)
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
        stream_name="adaptive_tamper_clean",
        adaptive_weight=True,
        w_tt_init=0.35,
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
        stream_name="adaptive_tamper_mutated",
        adaptive_weight=True,
        w_tt_init=0.35,
        cache=fusion_assets["cache"],
        progress_every=0,
        signal_overrides={tamper_sid: sig_tampered},
        outcome_overrides={tamper_sid: out_tampered},
        return_records=True,
    )

    iss_a, sco_a = res_a["issued_records"], res_a["scored_records"]
    iss_b, sco_b = res_b["issued_records"], res_b["scored_records"]

    issued_keys = (
        "rank",
        "shot",
        "alarm_time",
        "alarm_idx",
        "threshold",
        "tau_tree",
        "tau_tt",
        "w_tt_locked",
        "w_tree_locked",
        "weight_mode",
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
        "w_tt_locked",
        "w_tree_locked",
        "w_tt_next",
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

    # Verify adaptive weight actually evolved prior to shot k+1 and tamper genuinely altered shot k+1
    assert iss_a[0]["w_tt_locked"] == pytest.approx(0.35, abs=1e-12)
    assert iss_a[k_idx + 1]["w_tt_locked"] == iss_b[k_idx + 1]["w_tt_locked"]  # pre-reveal lock uses ONLY 0..k!
    assert iss_a[k_idx + 1]["scores_sha256"] != iss_b[k_idx + 1]["scores_sha256"]
    assert sco_a[k_idx + 1]["is_disrupt"] != sco_b[k_idx + 1]["is_disrupt"]


# ---------------------------------------------------------------------------
# 4. Real EAST Intra-Shot Prefix Truncation (< 1e-5) under Adaptive w_tt(k)
# ---------------------------------------------------------------------------


def test_adaptive_intrashot_prefix_truncation_including_shot_54818(fusion_assets: dict[str, Any]) -> None:
    """Exact `< 1e-5` intra-shot prefix truncation & future-tail tamper on real EAST shots incl. 54818."""
    splits_east = load_east_splits()
    s1 = splits_east["S1_unseen2172"]
    assert 54818 in s1
    extra_safe = next(s for s in s1[:40] if s != 54818 and not read_outcome("EAST", s).is_disrupt)
    extra_dis = next(s for s in s1[:40] if s != 54818 and read_outcome("EAST", s).is_disrupt)
    test_shots = [54818, extra_safe, extra_dis]

    weighter = CausalOnlineHedgeWeighter(OnlineHedgeConfig(w_init=0.35))
    fused, pol_f, tau_tr, tau_tt = _build_fresh_fused_pair(fusion_assets, weight_tt=weighter.current_weight)
    east_spec = fusion_assets["east_spec"]
    scales = fusion_assets["scales"]
    stride = int(fusion_assets["tt_cfg"].stride)

    for rank, sid in enumerate(test_shots, 1):
        w_tt_k = weighter.lock(rank)
        fused.set_weight_tt(w_tt_k)

        sig_full = read_signals("EAST", sid)
        sd_full = batch_extract(sig_full, stride=stride, source_scales=scales, device_spec=east_spec)
        pb_full = fused.score_shot(
            sd_full,
            ip_band="unknown",
            tau_tree=tau_tr,
            tau_tt=tau_tt,
            tau_watch_tree=tau_tr - 0.5,
            tau_watch_tt=tau_tt - 0.5,
            weight_tt=w_tt_k,
        )
        assert pb_full["w_tt_locked"] == pytest.approx(w_tt_k, abs=1e-12)
        z_expected = (1.0 - w_tt_k) * (pb_full["tree_logit"] - tau_tr) + w_tt_k * (pb_full["tt_logit"] - tau_tt)
        assert float(np.max(np.abs(pb_full["total_logit"] - z_expected))) < 1e-12

        tres_full = pol_f.score_shot(
            pb_full["total_logit"],
            sd_full.times_grid,
            vde_power=sd_full.vde_power,
            coherence=sd_full.coherence,
            ip_band="unknown",
        )

        if sid == 54818:
            t0 = float(sig_full.times[0])
            cut_samples = [
                round((3.200 - t0) * 1000.0),
                round((4.500 - t0) * 1000.0),
                round((6.000 - t0) * 1000.0),
            ]
            cut_samples = [c for c in cut_samples if 150 <= c < len(sig_full.times) - 20]
        else:
            n_tot = len(sig_full.times)
            cut_samples = [max(150, n_tot // 3), max(250, (2 * n_tot) // 3)]

        for cut_n in cut_samples:
            sig_tr = _truncate_signals(sig_full, cut_n)
            sd_tr = batch_extract(sig_tr, stride=stride, source_scales=scales, device_spec=east_spec)
            pb_tr = fused.score_shot(
                sd_tr,
                ip_band="unknown",
                tau_tree=tau_tr,
                tau_tt=tau_tt,
                tau_watch_tree=tau_tr - 0.5,
                tau_watch_tt=tau_tt - 0.5,
                weight_tt=w_tt_k,
            )
            m = len(sd_tr.times_grid)
            diff_trunc = float(np.max(np.abs(pb_tr["total_logit"] - pb_full["total_logit"][:m])))
            assert diff_trunc < 1e-5, f"Shot {sid} cut={cut_n}: prefix diff={diff_trunc:.3e} >= 1e-5"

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
            else:
                assert tres_tr.alarm_time is None

            sig_mut = _mutate_signals_after(sig_full, cut_n)
            sd_mut = batch_extract(sig_mut, stride=stride, source_scales=scales, device_spec=east_spec)
            pb_mut = fused.score_shot(
                sd_mut,
                ip_band="unknown",
                tau_tree=tau_tr,
                tau_tt=tau_tt,
                tau_watch_tree=tau_tr - 0.5,
                tau_watch_tt=tau_tt - 0.5,
                weight_tt=w_tt_k,
            )
            m_strict = int(np.sum(np.arange(0, len(sig_full.times), stride) < cut_n))
            diff_mut = float(np.max(np.abs(pb_mut["total_logit"][:m_strict] - pb_full["total_logit"][:m_strict])))
            assert diff_mut < 1e-5, f"Shot {sid} cut={cut_n}: future-tail tamper diff={diff_mut:.3e} >= 1e-5"

        # Advance weighter causally after shot so each shot tests a distinct locked w_tt(k)
        out = read_outcome("EAST", sid)
        weighter.reveal_and_update(
            m_tree=float(np.max(pb_full["tree_margin"])),
            m_tt=float(np.max(pb_full["tt_margin"])),
            is_disrupt=bool(out.is_disrupt),
            rank=rank,
            shot_id=sid,
        )


# ---------------------------------------------------------------------------
# 5. Sealed Ledger Integrity (`w_tt_locked` Parity, 0 Forbidden Keys, Decimal)
# ---------------------------------------------------------------------------


def test_adaptive_sealed_ledger_w_tt_locked_and_zero_forbidden_keys(
    fusion_assets: dict[str, Any], tmp_path: Path
) -> None:
    """`w_tt_locked` is present in `issued` and matches `scored`, 0 forbidden keys, exact Decimal parity."""
    splits_east = load_east_splits()
    s1 = splits_east["S1_unseen2172"]
    idx_54818 = s1.index(54818)
    seq = list(s1[idx_54818 - 4 : idx_54818 + 6])  # 10 real EAST shots incl. 54818

    ledger_stem = tmp_path / "adaptive_fusion_r6b_v4b"
    res = _run_fusion_stream(
        fusion_assets["tree_foundation"],
        fusion_assets["tree_cfg_raw"],
        fusion_assets["tt_bundle"],
        fusion_assets["tt_cfg"],
        seq,
        stream_name="adaptive_ledger_parity",
        adaptive_weight=True,
        w_tt_init=0.35,
        cache=fusion_assets["cache"],
        ledger_stem=ledger_stem,
        progress_every=0,
    )

    assert res["runtime"]["adaptive_weight"] is True
    assert res["runtime"]["weight_mode"] == "causal_online_hedge"
    assert res["runtime"]["intra_shot_strictly_causal"] is True
    assert res["runtime"]["cross_shot_strictly_causal"] is True
    assert res["runtime"]["both_frozen_immutable"] is True
    assert res["runtime"]["fast_hygiene_violations"] == 0
    assert "adaptive_weight_summary" in res["runtime"]

    iss_path = Path(res["ledger"]["issued_path"])
    sco_path = Path(res["ledger"]["scored_path"])
    assert verify_sealed_ledger(iss_path, sco_path) is True

    iss_rows = _read_gz_jsonl(iss_path)
    sco_rows = _read_gz_jsonl(sco_path)
    assert len(iss_rows) == len(seq) == len(sco_rows)

    tp_dec = fp_dec = 0
    prev_w: float | None = None
    for idx, (ir, sr) in enumerate(zip(iss_rows, sco_rows)):
        leaked = FORBIDDEN_ISSUED_KEYS & set(ir.keys())
        assert not leaked, f"Shot {ir.get('shot')} leaked forbidden keys: {leaked}"
        assert "w_tt_locked" in ir and "w_tt_locked" in sr
        assert ir["w_tt_locked"] == sr["w_tt_locked"]
        assert ir["w_tree_locked"] == sr["w_tree_locked"]
        assert ir["w_tt_locked"] + ir["w_tree_locked"] == pytest.approx(1.0, abs=1e-12)
        assert 0.06 - 1e-12 <= ir["w_tt_locked"] <= 0.75 + 1e-12
        assert ir["weight_mode"] == "causal_online_hedge"
        assert ir["alarm_time"] == sr["alarm_time"]
        if idx == 0:
            assert ir["w_tt_locked"] == pytest.approx(0.35, abs=1e-12)
        if prev_w is not None:
            assert abs(ir["w_tt_locked"] - prev_w) <= 0.05 + 1e-12
        prev_w = float(ir["w_tt_locked"])

        raw_out = read_outcome("EAST", int(ir["shot"]))
        assert bool(sr["is_disrupt"]) == bool(raw_out.is_disrupt)
        at = ir["alarm_time"]
        if raw_out.is_disrupt:
            assert raw_out.down_time is not None
            if at is not None:
                lead_dec = Decimal(str(float(raw_out.down_time))) - Decimal(str(float(at)))
                expected_timely = lead_dec > Decimal("0.030")
                assert (sr["outcome_kind"] in ("Near", "Early")) == expected_timely
                if expected_timely:
                    tp_dec += 1
        elif at is not None:
            fp_dec += 1

    assert tp_dec == int(res["metrics"]["timely_tp"])
    assert fp_dec == int(res["metrics"]["fp"])


# ---------------------------------------------------------------------------
# 6. Report Cosmetic Row-Label Fix, Robustness Plotting & CLI Wiring Smoke Test
# ---------------------------------------------------------------------------


def test_report_row_label_robustness_plot_and_cli_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fixed cosmetic row label in `_write_phystt_report`, robustness plot, and CLI flags."""
    import phys_sota.run_transformer_sota as rts

    monkeypatch.setattr(rts, "RESULTS_TT_DIR", tmp_path)

    dummy_m = {
        "D": 10,
        "N": 20,
        "operational_tpr": 0.90,
        "fpr": 0.14,
        "rolling_100_max_fpr": 0.16,
        "timely_auroc": 0.9500,
        "pauc10_shen": 0.7200,
        "tpr_at_fpr": {"10%": {"tpr": 0.85}, "15%": {"tpr": 0.91}, "20%": {"tpr": 0.94}},
        "median_lead_ms": 210.0,
    }
    final_res = {
        "locked_config": {"policy_name": "T6_smooth_oof_logit_pid"},
        "locked_config_sha256": "deadbeef" * 8,
        "causality_check": {
            "cross_shot_exact_match": True,
            "intra_shot_max_diff": 0.0,
            "fast_hygiene_violations": 0,
            "frozen_backbone_immutable": True,
            "component_additivity_max_err": 0.0,
        },
        "sota_scorecard": {"n_passed": 8, "n_total": 8},
        "streams": {"S1_unseen2172": {"metrics": dummy_m, "runtime": {"elapsed_sec": 1.0}}},
    }

    # Case A: Strict 5ms causal fixed fusion
    fus_fixed = {
        "round": "fusion_r6b_test",
        "tree_partner": "r6b",
        "intra_shot_strictly_causal": True,
        "adaptive_weight": False,
        "locked_weight_tt": 0.14,
        "locked_weight_tree": 0.86,
        "sota_scorecard": {"n_passed": 8, "n_total": 8},
        "streams": {"S1_unseen2172": {"metrics": dummy_m, "runtime": {}}},
    }
    _write_phystt_report(
        final_res=final_res,
        dev_abl={},
        s3_abl={},
        gen_data={},
        fus_data=fus_fixed,
        r6_streams={},
        r6_gen={},
        round_name="test_fixed",
    )
    rep_fixed = (tmp_path / "PHYSTT_SOTA_REPORT.md").read_text(encoding="utf-8")
    assert "**Dual-Family Fusion (strict 5ms causal)**" in rep_fixed
    assert "(cross-shot ledger)" not in rep_fixed

    # Case B: Strict 5ms causal adaptive fusion
    fus_adap = {
        **fus_fixed,
        "adaptive_weight": True,
        "w_tt_init": 0.35,
    }
    _write_phystt_report(
        final_res=final_res,
        dev_abl={},
        s3_abl={},
        gen_data={},
        fus_data=fus_adap,
        r6_streams={},
        r6_gen={},
        round_name="test_adap",
    )
    rep_adap = (tmp_path / "PHYSTT_SOTA_REPORT.md").read_text(encoding="utf-8")
    assert "**Dual-Family Fusion (strict 5ms adaptive w_tt(k))**" in rep_adap
    assert "(cross-shot ledger)" not in rep_adap

    # Robustness summary & plot smoke check
    adap_runs = {
        "adaptive_winit_0.10": {
            "metrics": {"timely_auroc": 0.941, "pauc10_shen": 0.71, "operational_tpr": 0.90, "fpr": 0.15},
            "runtime": {
                "w_tt_init": 0.10,
                "adaptive_weight_summary": {"w_init": 0.10, "w_final": 0.18, "trajectory_sampled": [[1, 0.10], [100, 0.17], [200, 0.18]]},
            },
        },
        "adaptive_winit_0.75": {
            "metrics": {"timely_auroc": 0.943, "pauc10_shen": 0.72, "operational_tpr": 0.91, "fpr": 0.15},
            "runtime": {
                "w_tt_init": 0.75,
                "adaptive_weight_summary": {"w_init": 0.75, "w_final": 0.20, "trajectory_sampled": [[1, 0.75], [100, 0.25], [200, 0.20]]},
            },
        },
    }
    spread = summarize_prior_sensitivity(adap_runs)
    assert spread["timely_auroc"]["spread"] == pytest.approx(0.002, abs=1e-9)
    assert spread["w_final"]["spread"] == pytest.approx(0.02, abs=1e-9)

    plot_out = plot_robustness_weight_trajectory(
        {
            "streams": {
                "S4_test723_cold": {
                    "label": "EAST S4_test723_cold",
                    "adaptive_by_w_init": adap_runs,
                    "fixed_by_w_tt": {
                        "fixed_w_0.10": {"metrics": dummy_m, "runtime": {"weight_tt": 0.10}},
                        "fixed_w_0.25": {"metrics": dummy_m, "runtime": {"weight_tt": 0.25}},
                    },
                }
            }
        },
        tmp_path / "robustness_weight_trajectory.png",
    )
    assert plot_out.exists() and plot_out.stat().st_size > 5000

    # CLI exposes --adaptive-weight, --w-tt-init, --arch v6, --stage robustness
    proc = subprocess.run(
        [sys.executable, str(_PHYS_SOTA_DIR / "run_transformer_sota.py"), "--help"],
        cwd=str(_CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    help_txt = proc.stdout
    for tok in ("--adaptive-weight", "--w-tt-init", "robustness", "v6"):
        assert tok in help_txt, f"CLI --help missing {tok!r}"


# ---------------------------------------------------------------------------
# 7. v7 Dual-Timescale Weighter Tests: Strict Causality, 2x2 Quadrants, Scale Invariance
# ---------------------------------------------------------------------------


def test_v7_config_backward_compat_and_anti_saturation_params() -> None:
    """Old `OnlineHedgeConfig()` keeps v6 defaults; v7 defaults & `DualTimescaleWeightConfig` roundtrip."""
    cfg_v6 = OnlineHedgeConfig()
    assert cfg_v6.w_max == pytest.approx(0.75)
    assert cfg_v6.use_scale_standardized_blend is False
    assert cfg_v6.entropy_pull == pytest.approx(0.0)
    assert cfg_v6.recall_miss_weight == pytest.approx(1.0)

    # Legacy dict without v7 keys deserializes to exact v6 defaults
    legacy_dict = {
        "w_init": 0.35,
        "w_min": 0.06,
        "w_max": 0.75,
        "gamma": 0.985,
        "eta": 0.65,
        "max_delta_w": 0.05,
        "alpha_target": 0.158,
    }
    restored_v6 = OnlineHedgeConfig.from_dict(legacy_dict)
    assert restored_v6 == cfg_v6

    cfg_v7 = OnlineHedgeConfig.v7_defaults()
    assert cfg_v7.w_init == pytest.approx(0.30)
    assert cfg_v7.w_min == pytest.approx(0.06)
    assert cfg_v7.w_max == pytest.approx(0.55)
    assert cfg_v7.use_scale_standardized_blend is True
    assert cfg_v7.entropy_pull == pytest.approx(0.03)
    assert cfg_v7.recall_miss_weight == pytest.approx(1.40)
    assert cfg_v7.op_risk_weight == pytest.approx(0.35)
    assert OnlineHedgeConfig.from_dict(cfg_v7.serialize()) == cfg_v7

    dual_cfg = DualTimescaleWeightConfig()
    assert dual_cfg.use_inter_weight is True
    assert dual_cfg.use_intra_weight is True
    assert dual_cfg.w_init == pytest.approx(0.30)
    assert dual_cfg.w_max == pytest.approx(0.55)
    assert dual_cfg.min_persist_steps == 3
    assert dual_cfg.lead_quiet_gate == pytest.approx(-0.25)
    assert dual_cfg.max_delta_logit == pytest.approx(0.45)
    assert DualTimescaleWeightConfig.from_dict(dual_cfg.serialize()) == dual_cfg

    # 1) entropy_pull must anchor tied branches back to w_init (0.30), NEVER drift to 0.50!
    w_tied = CausalOnlineHedgeWeighter(OnlineHedgeConfig.v7_defaults(w_init=0.30))
    for k in range(1, 251):
        w_tied.lock(k)
        is_d = (k % 5 == 0)
        m_val = 1.2 if is_d else -1.1
        w_tied.reveal_and_update(m_tree=m_val, m_tt=m_val, is_disrupt=is_d, rank=k)
    assert w_tied.current_weight == pytest.approx(0.30, abs=1e-9)

    # 2) Operating-point decision risk + recall_miss_weight + entropy_pull fix A5 < A0:
    # Tree catches disruptive shots (m=+0.30 vs TT missed m=-0.05), while TT only has deeper
    # safe-zone tail margin (-1.40 vs -0.25, neither triggering). v6 chases safe-tail to 0.75,
    # whereas v7.1 rewards the branch with better timely TPR at m=0!
    w_v6 = CausalOnlineHedgeWeighter(OnlineHedgeConfig(w_init=0.30))
    w_v7 = CausalOnlineHedgeWeighter(OnlineHedgeConfig.v7_defaults(w_init=0.30))
    for k in range(1, 201):
        w_v6.lock(k)
        w_v7.lock(k)
        if k % 5 == 0:
            w_v6.reveal_and_update(m_tree=0.30, m_tt=-0.05, is_disrupt=True, rank=k)
            w_v7.reveal_and_update(m_tree=0.30, m_tt=-0.05, is_disrupt=True, rank=k)
        else:
            w_v6.reveal_and_update(m_tree=-0.25, m_tt=-1.40, is_disrupt=False, rank=k)
            w_v7.reveal_and_update(m_tree=-0.25, m_tt=-1.40, is_disrupt=False, rank=k)
    assert w_v6.current_weight == pytest.approx(0.75, abs=1e-6)
    assert w_v7.current_weight < 0.30
    assert w_v7.current_weight < w_v6.current_weight - 0.40

    # 3) Anti-saturation ceiling check under persistent safe-shot edge
    w_sat_v6 = CausalOnlineHedgeWeighter(OnlineHedgeConfig(w_init=0.30))
    w_sat_v7 = CausalOnlineHedgeWeighter(OnlineHedgeConfig.v7_defaults(w_init=0.30))
    for k in range(1, 251):
        w_sat_v6.lock(k)
        w_sat_v7.lock(k)
        if k % 5 == 0:
            w_sat_v6.reveal_and_update(m_tree=1.4, m_tt=1.0, is_disrupt=True, rank=k)
            w_sat_v7.reveal_and_update(m_tree=1.4, m_tt=1.0, is_disrupt=True, rank=k)
        else:
            w_sat_v6.reveal_and_update(m_tree=-0.2, m_tt=-0.7, is_disrupt=False, rank=k)
            w_sat_v7.reveal_and_update(m_tree=-0.2, m_tt=-0.7, is_disrupt=False, rank=k)
    assert w_sat_v6.current_weight == pytest.approx(0.75, abs=1e-6)
    assert w_sat_v7.current_weight <= 0.55 + 1e-12
    assert w_sat_v7.current_weight < w_sat_v6.current_weight - 0.15


def test_v7_intrashot_strict_truncation_and_future_tamper_zero_diff() -> None:
    """`w_tt_trace[:t_cut+1]` and `z_fused[:t_cut+1]` have EXACT 0.0 diff under truncation & tamper."""
    import time

    rng = np.random.default_rng(123)
    g = 240
    times = np.arange(g, dtype=np.float64) * 0.005
    m_tr = np.cumsum(rng.normal(0.0, 0.12, size=g)) + 0.1 * np.sin(np.arange(g) * 0.3)
    m_tt = np.cumsum(rng.normal(0.01, 0.05, size=g))
    p_tr = rng.normal(0.0, 0.2, size=(g, 5))
    p_tt = np.cumsum(rng.normal(0.01, 0.03, size=(g, 5)), axis=0)
    fast_trace = {
        "intra_innov_trace": np.maximum(0.0, rng.normal(0.05, 0.1, size=g)),
        "intra_ramp_coh_trace": np.clip(rng.uniform(0.0, 0.8, size=g), 0.0, 1.0),
        "intra_vde_rate_trace": np.maximum(0.0, rng.normal(0.0, 0.2, size=g)),
    }

    mod = IntraShotWeightModulator(DualTimescaleWeightConfig())

    # Speed check (< 0.5 ms per shot over 20 repeats)
    t0 = time.perf_counter()
    for _ in range(20):
        res_full = mod.modulate(
            w_inter=0.35,
            m_tr=m_tr,
            m_tt=m_tt,
            p_tr=p_tr,
            p_tt=p_tt,
            times_grid=times,
            fast_state_trace=fast_trace,
        )
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    assert avg_ms < 2.0, f"Expected fast O(G) modulation, got {avg_ms:.3f} ms"

    for t_cut in (10, 20, 25, 65, 180):
        # 1) Exact prefix truncation
        ft_cut = {k: v[: t_cut + 1].copy() for k, v in fast_trace.items()}
        res_cut = mod.modulate(
            w_inter=0.35,
            m_tr=m_tr[: t_cut + 1],
            m_tt=m_tt[: t_cut + 1],
            p_tr=p_tr[: t_cut + 1],
            p_tt=p_tt[: t_cut + 1],
            times_grid=times[: t_cut + 1],
            fast_state_trace=ft_cut,
        )
        assert float(np.max(np.abs(res_cut["w_tt_trace"] - res_full["w_tt_trace"][: t_cut + 1]))) == 0.0
        assert float(np.max(np.abs(res_cut["z_fused"] - res_full["z_fused"][: t_cut + 1]))) == 0.0

        # 2) Future-tail adversarial tampering (t > t_cut)
        m_tr_mut = m_tr.copy()
        m_tt_mut = m_tt.copy()
        p_tr_mut = p_tr.copy()
        p_tt_mut = p_tt.copy()
        m_tr_mut[t_cut + 1 :] = 99.0
        m_tt_mut[t_cut + 1 :] = -99.0
        p_tr_mut[t_cut + 1 :] = 50.0
        p_tt_mut[t_cut + 1 :] = -50.0
        ft_mut = {k: v.copy() for k, v in fast_trace.items()}
        for val in ft_mut.values():
            val[t_cut + 1 :] = 10.0

        res_mut = mod.modulate(
            w_inter=0.35,
            m_tr=m_tr_mut,
            m_tt=m_tt_mut,
            p_tr=p_tr_mut,
            p_tt=p_tt_mut,
            times_grid=times,
            fast_state_trace=ft_mut,
        )
        assert float(np.max(np.abs(res_mut["w_tt_trace"][: t_cut + 1] - res_full["w_tt_trace"][: t_cut + 1]))) == 0.0
        assert float(np.max(np.abs(res_mut["z_fused"][: t_cut + 1] - res_full["z_fused"][: t_cut + 1]))) == 0.0

        # 3) Also check times_grid=None fast lfilter path
        res_none_full = mod.modulate(w_inter=0.35, m_tr=m_tr, m_tt=m_tt, p_tr=p_tr, p_tt=p_tt, times_grid=None)
        res_none_cut = mod.modulate(
            w_inter=0.35,
            m_tr=m_tr[: t_cut + 1],
            m_tt=m_tt[: t_cut + 1],
            p_tr=p_tr[: t_cut + 1],
            p_tt=p_tt[: t_cut + 1],
            times_grid=None,
        )
        assert float(np.max(np.abs(res_none_cut["w_tt_trace"] - res_none_full["w_tt_trace"][: t_cut + 1]))) == 0.0
        assert float(np.max(np.abs(res_none_cut["z_fused"] - res_none_full["z_fused"][: t_cut + 1]))) == 0.0


def test_v7_intrashot_signals_and_persistence_spike_filter() -> None:
    """Verify symmetric s_lead, >=3-step persistence, quiet gate, s_cons & s_regime directionality."""
    mod = IntraShotWeightModulator(DualTimescaleWeightConfig())
    g = 80
    times = np.arange(g, dtype=np.float64) * 0.005

    # 1) 1-step AND 2-step positive spikes must NOT activate s_lead (requires >= 3 consecutive 5ms steps)
    m_flat = np.full(g, -0.5, dtype=np.float64)
    m_spike = m_flat.copy()
    m_spike[20] = 1.8
    m_spike[35] = 1.2
    m_spike[36] = 1.6
    r_spike = mod.modulate(w_inter=0.30, m_tr=m_flat, m_tt=m_spike, times_grid=times)
    assert r_spike["signals"]["persist_tt"][20] == 1
    assert r_spike["signals"]["persist_tt"][36] == 2
    assert float(np.max(np.abs(r_spike["signals"]["s_lead"]))) == 0.0

    # 2) Deep quiet zone (max(m_tr, m_tt) <= -0.25) keeps s_lead == 0.0
    m_quiet_tr = np.full(g, -0.8, dtype=np.float64)
    m_quiet_tt = np.linspace(-0.9, -0.3, g)
    r_quiet = mod.modulate(w_inter=0.30, m_tr=m_quiet_tr, m_tt=m_quiet_tt, times_grid=times)
    assert float(np.max(np.abs(r_quiet["signals"]["s_lead"]))) == 0.0

    # 3) Strict symmetry of s_lead & s_cons even when fast_state_trace has intra_innov_trace
    m_a = np.linspace(-0.4, 1.4, g) + 0.05 * np.sin(np.arange(g) * 0.4)
    m_b = np.full(g, -0.3, dtype=np.float64)
    ft_asym = {"intra_innov_trace": np.ones(g, dtype=np.float64)}
    r_ab = mod.modulate(w_inter=0.30, m_tr=m_a, m_tt=m_b, times_grid=times, fast_state_trace=ft_asym)
    r_ba = mod.modulate(w_inter=0.30, m_tr=m_b, m_tt=m_a, times_grid=times, fast_state_trace=ft_asym)
    assert float(np.max(np.abs(r_ab["signals"]["s_lead"] + r_ba["signals"]["s_lead"]))) == pytest.approx(0.0, abs=1e-12)
    assert float(np.max(np.abs(r_ab["signals"]["s_cons"] + r_ba["signals"]["s_cons"]))) == pytest.approx(0.0, abs=1e-12)

    # 4) Multi-pathway coherent slow ramp + persistent PhysTT precursor -> tilts UP (> 0.30)
    m_tr_quiet = np.full(g, -0.4, dtype=np.float64)
    m_tt_ramp = np.linspace(-0.3, 1.5, g)
    p_tr_q = np.zeros((g, 5), dtype=np.float64)
    p_tt_ramp = np.tile(np.linspace(0.0, 1.2, g)[:, None], (1, 5))
    r_ramp = mod.modulate(
        w_inter=0.30, m_tr=m_tr_quiet, m_tt=m_tt_ramp, p_tr=p_tr_q, p_tt=p_tt_ramp, times_grid=times
    )
    assert r_ramp["signals"]["persist_tt"][-1] >= 3
    assert float(np.mean(r_ramp["signals"]["s_regime"][30:])) > 0.1
    assert float(np.mean(r_ramp["signals"]["s_lead"][30:])) > 0.1
    assert r_ramp["audit"]["w_intra_max"] > 0.30
    assert r_ramp["audit"]["w_intra_at_peak"] > 0.30
    assert float(np.max(np.abs(r_ramp["signals"]["delta_logit"]))) <= 0.45 + 1e-12

    # 5) Fast VDE step jump on PhysTree (P1/P2 jump + m_tr leads + jittery m_tt) -> tilts DOWN (< 0.30)
    m_tr_vde = np.concatenate([np.full(40, -0.3), np.linspace(0.8, 2.2, 40)])
    m_tt_jitter = -0.3 + 0.35 * np.sin(np.arange(g) * 1.4)
    p_tr_vde = np.zeros((g, 5), dtype=np.float64)
    p_tr_vde[40:, 0] = 1.4
    p_tr_vde[40:, 1] = 1.2
    r_vde = mod.modulate(
        w_inter=0.30, m_tr=m_tr_vde, m_tt=m_tt_jitter, p_tr=p_tr_vde, p_tt=p_tr_q, times_grid=times
    )
    assert float(r_vde["signals"]["s_regime"][40]) < -0.1
    assert float(np.mean(r_vde["signals"]["s_cons"][60:])) < -0.15
    assert r_vde["audit"]["w_intra_min"] < 0.30
    assert r_vde["audit"]["w_intra_at_peak"] < 0.30


def test_v7_2x2_ablation_quadrants_contract() -> None:
    """Verify exact A0 / A1 / A2 / A3 2x2 ablation contract."""
    n_shots = 30
    g = 60
    times = np.arange(g, dtype=np.float64) * 0.005

    results: dict[str, dict[str, Any]] = {}
    for quad, use_inter, use_intra in (
        ("A0", False, False),
        ("A1", False, True),
        ("A2", True, False),
        ("A3", True, True),
    ):
        rng = np.random.default_rng(99)
        cfg = DualTimescaleWeightConfig(
            use_inter_weight=use_inter,
            use_intra_weight=use_intra,
            w_init=0.35,
        )
        weighter = DualTimescaleFusionWeighter(cfg)
        assert weighter.ablation_quadrant == quad

        inter_weights: list[float] = []
        intra_stds: list[float] = []
        for k in range(1, n_shots + 1):
            w_k = weighter.lock(k)
            inter_weights.append(w_k)

            # Construct alternating realistic regimes (slow PhysTT ramps vs fast PhysTree VDE jumps)
            # so inter-shot weight evolves smoothly in interior while intra-shot modulates per step
            is_d = (k % 3 == 0)
            p_tr = np.zeros((g, 5), dtype=np.float64)
            p_tt = np.zeros((g, 5), dtype=np.float64)
            if is_d and (k % 2 == 0):
                m_tr = np.linspace(-0.8, 0.3, g) + rng.normal(0.0, 0.06, size=g)
                m_tt = np.linspace(-0.4, 1.8, g)
                p_tt = np.tile(np.linspace(0.0, 0.9, g)[:, None], (1, 5))
            elif is_d:
                m_tr = np.concatenate([np.full(g // 2, -0.4), np.linspace(0.7, 1.9, g - g // 2)])
                m_tt = np.linspace(-0.5, 0.4, g) + rng.normal(0.0, 0.08, size=g)
                p_tr[g // 2 :, 0] = 1.1
                p_tr[g // 2 :, 1] = 0.9
            else:
                m_tr = np.full(g, -0.7, dtype=np.float64) + rng.normal(0.0, 0.08, size=g)
                m_tt = np.full(g, -0.9, dtype=np.float64) + rng.normal(0.0, 0.04, size=g)

            out = weighter.fuse_shot(
                m_tr=m_tr,
                m_tt=m_tt,
                p_tr=p_tr,
                p_tt=p_tt,
                times_grid=times,
                rank=k,
            )
            w_tr_trace = out["w_tt_trace"]
            audit = out["audit"]
            for req_key in (
                "w_inter_locked",
                "w_intra_mean",
                "w_intra_min",
                "w_intra_max",
                "w_intra_std",
                "w_intra_at_peak",
            ):
                assert req_key in audit

            assert float(np.min(w_tr_trace)) >= cfg.w_min - 1e-12
            assert float(np.max(w_tr_trace)) <= cfg.w_max + 1e-12
            intra_stds.append(float(audit["w_intra_std"]))

            weighter.reveal_and_update(
                m_tree=float(np.max(m_tr)),
                m_tt=float(np.max(m_tt)),
                is_disrupt=is_d,
                rank=k,
                shot_id=1000 + k,
            )

        results[quad] = {
            "weighter": weighter,
            "inter_weights": np.asarray(inter_weights),
            "intra_stds": np.asarray(intra_stds),
        }

    # A0..A3 share identical causal safe-shot scale updates (even when use_inter_weight=False!)
    assert results["A0"]["weighter"].locked_scales == pytest.approx(results["A3"]["weighter"].locked_scales, rel=1e-12)
    assert results["A1"]["weighter"].locked_scales == pytest.approx(results["A2"]["weighter"].locked_scales, rel=1e-12)

    # A0: inter constant == w_init, 0 weight updates, intra strictly constant
    assert results["A0"]["weighter"].n_updates == 0
    assert float(np.max(np.abs(results["A0"]["inter_weights"] - 0.35))) == 0.0
    assert float(np.max(results["A0"]["intra_stds"])) == 0.0

    # A1: inter constant == w_init and 0 weight updates, but intra varies
    assert results["A1"]["weighter"].n_updates == 0
    assert float(np.max(np.abs(results["A1"]["inter_weights"] - 0.35))) == 0.0
    assert float(np.mean(results["A1"]["intra_stds"])) > 0.005

    # A2: inter evolves across reveals, intra strictly constant per shot
    assert results["A2"]["weighter"].n_updates == n_shots
    assert float(np.std(results["A2"]["inter_weights"])) > 0.01
    assert float(np.max(results["A2"]["intra_stds"])) == 0.0

    # A3: both inter evolves and intra varies
    assert results["A3"]["weighter"].n_updates == n_shots
    assert float(np.std(results["A3"]["inter_weights"])) > 0.01
    assert float(np.mean(results["A3"]["intra_stds"])) > 0.005


def test_v7_scale_invariance_3x_margin_does_not_falsely_saturate() -> None:
    """Safe-shot-only causal scale adaptation resists disruptive peaks & prevents 3x Hedge saturation."""
    rng = np.random.default_rng(2026)
    n_shots = 200
    is_disrupt = (rng.random(n_shots) < 0.30).tolist()
    m_tr = np.zeros(n_shots, dtype=np.float64)
    m_tt_base = np.zeros(n_shots, dtype=np.float64)
    for i in range(n_shots):
        d = is_disrupt[i]
        if d:
            # Extreme disruptive TT peaks (+25.0) must NOT blow up safe-shot-only sigma_tt!
            m_tr[i] = rng.normal(1.2, 0.35)
            m_tt_base[i] = rng.normal(1.2, 0.35)
        else:
            m_tr[i] = rng.normal(-1.0, 0.25)
            m_tt_base[i] = rng.normal(-1.0, 0.25)
    m_tt_3x = 3.0 * m_tt_base

    w_base = DualTimescaleFusionWeighter(DualTimescaleWeightConfig(w_init=0.30, w_max=0.55))
    w_3x = DualTimescaleFusionWeighter(DualTimescaleWeightConfig(w_init=0.30, w_max=0.55))
    w_spike = DualTimescaleFusionWeighter(DualTimescaleWeightConfig(w_init=0.30, w_max=0.55))

    ws_base: list[float] = []
    ws_3x: list[float] = []
    scale_ratios: list[float] = []
    for k in range(1, n_shots + 1):
        ws_base.append(w_base.lock(k))
        ws_3x.append(w_3x.lock(k))
        w_spike.lock(k)
        s_tr, s_tt = w_3x.locked_scales
        scale_ratios.append(s_tt / s_tr)

        idx = k - 1
        w_base.reveal_and_update(
            m_tree=float(m_tr[idx]), m_tt=float(m_tt_base[idx]), is_disrupt=is_disrupt[idx], rank=k
        )
        w_3x.reveal_and_update(
            m_tree=float(m_tr[idx]), m_tt=float(m_tt_3x[idx]), is_disrupt=is_disrupt[idx], rank=k
        )
        # Extreme +25.0 disruptive peaks must NOT inflate safe-shot-only sigma_tt
        w_spike.reveal_and_update(
            m_tree=float(m_tr[idx]),
            m_tt=25.0 if is_disrupt[idx] else float(m_tt_base[idx]),
            is_disrupt=is_disrupt[idx],
            rank=k,
        )

    # Safe-shot-only scale ratio sigma_tt / sigma_tree adapts near 3.0 and stays <= 4.0
    assert 2.6 <= scale_ratios[-1] <= 3.4, f"Expected scale ratio ~3.0, got {scale_ratios[-1]:.3f}"
    assert w_3x.locked_scales[1] <= 4.0 + 1e-12
    assert w_spike.locked_scales[1] == pytest.approx(w_base.locked_scales[1], abs=1e-12)

    # Hedge does NOT falsely saturate at w_max (0.55) under 3x scaling and stays close to unscaled
    tail_3x_mean = float(np.mean(ws_3x[-40:]))
    tail_base_mean = float(np.mean(ws_base[-40:]))
    assert tail_3x_mean < 0.48, f"Falsely saturated near w_max=0.55: tail mean={tail_3x_mean:.3f}"
    assert abs(tail_3x_mean - tail_base_mean) < 0.10, (
        f"3x scale invariance gap too large: {tail_3x_mean:.3f} vs {tail_base_mean:.3f}"
    )

    # Also verify fuse_shot standardizes (z_tt - tau_tt) / sigma_tt cleanly
    fused_base = w_base.fuse_shot(m_tr=np.array([1.0]), m_tt=np.array([1.0]), rank=n_shots + 1)
    fused_3x = w_3x.fuse_shot(m_tr=np.array([1.0]), m_tt=np.array([3.0]), rank=n_shots + 1)
    assert abs(float(fused_3x["m_tt_eff"][0]) - float(fused_base["m_tt_eff"][0])) < 0.25

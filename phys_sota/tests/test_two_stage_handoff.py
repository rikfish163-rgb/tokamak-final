"""Unit & Adversarial Invariant Tests for Phase B (`two_stage_handoff_study.py`)."""
from __future__ import annotations

import json
import math
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import phys_sota.two_stage_handoff_study as pb_mod
from phys_sota.two_stage_handoff_study import (
    SourceFreeBlockT6Controller,
    _ArmLedgerWriter,
    _OOFNormalEntry,
    build_phase_b_step_targets,
    check_block_qualifying_win,
    collect_phase_b_env_manifest,
    compute_phase_b_code_snapshot_sha256,
    run_phase_b_handoff_study,
)


def test_phase_b_e3_hybrid_and_zero_adv_time_targets() -> None:
    times = np.arange(0.0, 1.005, 0.005, dtype=np.float64)
    _y_m, w_m, rm_m = build_phase_b_step_targets(
        times, is_disrupt=True, down_time=1.0, adv_time_ms=None, label_mode="E3_hybrid"
    )
    lead = (1.0 - times) * 1000.0
    assert np.all(w_m[lead > 450.0] == 0.0)
    assert np.all(w_m[lead <= 30.0] == 0.0)
    assert bool(np.any(rm_m))

    for mode in ("E3_hybrid", "E3_adv_safe50_buf20"):
        y0, w0, rm0 = build_phase_b_step_targets(
            times, is_disrupt=True, down_time=1.0, adv_time_ms=0.0, label_mode=mode
        )
        assert np.all(y0[(lead > 30.0 + 1e-6) & (lead <= 50.0 + 1e-6)] == 1.0)
        assert np.all(w0[(lead > 50.0 + 1e-6) & (lead <= 70.0 + 1e-6)] == 0.0)
        assert np.all(y0[lead > 70.0 + 1e-6] == 0.0)
        assert np.all(w0[lead > 70.0 + 1e-6] == 1.0)
        assert np.all(~rm0[lead > 50.0 + 1e-6])


def test_source_free_block_t6_full_shot_calibration_and_empty_shot_hygiene() -> None:
    """Patched T6 PID calibrated on full-shot OOF streams has finite thresholds & clean empty-shot hygiene."""
    ctrl = SourceFreeBlockT6Controller(alpha_target=0.158, alpha_ceiling=0.182)
    rng = np.random.default_rng(137)

    oof_normals: list[_OOFNormalEntry] = []
    for i in range(24):
        L = 60
        times = 0.2 + np.arange(L, dtype=np.float64) * 0.005
        lg = rng.normal(-0.6, 0.25, size=L).astype(np.float64)
        vde = np.zeros(L, dtype=np.float32)
        coh = np.zeros(L, dtype=np.float32)
        oof_normals.append(
            _OOFNormalEntry(
                shot_id=60000 + i,
                rank_0based=i,
                times=times,
                oof_logits=lg,
                vde_power=vde,
                coherence=coh,
                env2_peak=float(np.max(np.minimum(lg[:-1], lg[1:]))),
            )
        )

    n_recal = ctrl.sync_block_oof_full_shot(oof_normals=oof_normals, version=1)
    assert n_recal == 24
    assert math.isfinite(ctrl.iqr_oof) and ctrl.iqr_oof >= 0.50

    # High-logit disruptive shot MUST fire alarm with finite thresholds
    L = 60
    times = 0.2 + np.arange(L, dtype=np.float64) * 0.005
    vde = np.zeros(L, dtype=np.float32)
    coh = np.zeros(L, dtype=np.float32)
    logits = np.linspace(-2.0, 4.0, L, dtype=np.float64)
    tau, tw, tc, alarm_t, alarm_i, pm, br, ms = ctrl.lock_and_score(
        rank_1based=101, logits=logits, vde_power=vde, coherence=coh, times=times
    )
    assert math.isfinite(tau) and math.isfinite(tw) and math.isfinite(tc)
    assert alarm_t is not None and alarm_i is not None and br != "none"
    assert len(ms) == L

    ctrl.reveal(
        rank_1based=101,
        shot_id=70001,
        is_disrupt=False,
        peak_margin=pm,
        triggered=True,
        n_steps=L,
        alarm_idx=alarm_i,
        version=1,
    )
    n_normals_before_empty = len(ctrl.policy._normals)

    # Empty shot right after an alarming shot MUST NOT leak stale branch/margin or pollute _normals!
    tau_e, _, _, alarm_e, idx_e, pm_e, br_e, ms_e = ctrl.lock_and_score(
        rank_1based=102,
        logits=np.empty(0, dtype=np.float64),
        vde_power=np.empty(0, dtype=np.float32),
        coherence=np.empty(0, dtype=np.float32),
        times=np.empty(0, dtype=np.float64),
    )
    assert math.isfinite(tau_e) and alarm_e is None and idx_e is None
    assert br_e == "none" and len(ms_e) == 0
    ctrl.reveal(
        rank_1based=102,
        shot_id=70002,
        is_disrupt=False,
        peak_margin=pm_e,
        triggered=False,
        n_steps=0,
        alarm_idx=None,
        version=1,
    )
    assert len(ctrl.policy._normals) == n_normals_before_empty


def test_arm_ledger_writer_fail_closed_trace_and_spliced_prefix(tmp_path: Path) -> None:
    writer = _ArmLedgerWriter(tmp_path / "arm_test", "S2_ext2593", total_shots=4)
    for r in range(1, 5):
        t = 0.2 + np.arange(10, dtype=np.float64) * 0.005
        lg = np.linspace(-1.0, 1.0, 10, dtype=np.float64) + 0.1 * r
        rk = lg - 0.5
        iss = {
            "rank": r,
            "shot": 50000 + r,
            "alarm_time": None,
            "n_grid_steps": 10,
            "scores_sha256": sha256(lg.tobytes()).hexdigest()[:16],
            "rank_scores_sha256": sha256(rk.tobytes()).hexdigest()[:16],
            "source_arm": ("transfer_mainline" if r <= 2 else "pure_east_t6pid"),
        }
        dig = writer.commit_pre_reveal(iss, t_grid=t, total_logit=lg, rank_logit=rk)
        assert writer.committed_rank == r
        writer.commit_post_reveal(
            {"rank": r, "shot": 50000 + r, "is_disrupt": (r % 2 == 0), "outcome_kind": "TN"},
            dig,
        )
    res = writer.close_and_verify()
    assert res["ledger_verified"] is True and res["verify_trace_verified"] is True

    # Missing required trace array on a sampled rank MUST fail closed!
    bad_w = _ArmLedgerWriter(tmp_path / "arm_bad", "S2_ext2593", total_shots=2)
    with pytest.raises(RuntimeError, match="Missing required verify_trace arrays"):
        bad_w.commit_pre_reveal(
            {"rank": 1, "shot": 50001, "alarm_time": None, "n_grid_steps": 10, "scores_sha256": "0" * 16, "rank_scores_sha256": "0" * 16}
        )
    bad_w._stack.close()


def test_phase_b_manifest_and_qualifying_win_rules() -> None:
    snap = compute_phase_b_code_snapshot_sha256()
    assert len(snap) == 64
    env_cpu = collect_phase_b_env_manifest(torch.device("cpu"), deterministic_mode=False)
    assert env_cpu["resolved_device"] == "cpu" and env_cpu["gpu_name"] == "cpu" and env_cpu["gpu_uuid"] == ""
    assert env_cpu["phase_b_code_snapshot_sha256"] == snap

    t = {"n_d": 40, "n_n": 80, "operational_tpr": 0.88, "fpr": 0.17, "rank_auroc": 0.92, "rank_pauc10_shen": 0.70}
    a_win = {"n_d": 40, "n_n": 80, "operational_tpr": 0.89, "fpr": 0.175, "rank_auroc": 0.93, "rank_pauc10_shen": 0.72}
    assert check_block_qualifying_win(a_win, t) is True
    assert check_block_qualifying_win({**a_win, "fpr": 0.21}, t) is False
    assert check_block_qualifying_win({**a_win, "rank_pauc10_shen": 0.69}, t) is False


def _make_fake_transfer_dir(
    t_dir: Path,
    shots: list[int],
    *,
    preset: str = "v11_fix3_tail_rank",
    seed: int = 137,
    flip_disrupt_at_idx: int | None = None,
    corrupt_saved_issued_sha: bool = False,
) -> dict[str, str]:
    writer = _ArmLedgerWriter(t_dir, "S2_ext2593", total_shots=len(shots))
    for i, sid in enumerate(shots):
        rank_1 = i + 1
        t = 0.2 + np.arange(8, dtype=np.float64) * 0.005
        lg = np.linspace(-1.0, 0.5, 8, dtype=np.float64) + 0.05 * i
        rk = lg - 0.2
        dig = writer.commit_pre_reveal(
            {
                "rank": rank_1,
                "shot": sid,
                "alarm_time": None,
                "n_grid_steps": 8,
                "scores_sha256": sha256(lg.tobytes()).hexdigest()[:16],
                "rank_scores_sha256": sha256(rk.tobytes()).hexdigest()[:16],
            },
            t_grid=t,
            total_logit=lg,
            rank_logit=rk,
        )
        is_d = (i % 2 == 1)
        if flip_disrupt_at_idx == i:
            is_d = not is_d
        writer.commit_post_reveal(
            {
                "rank": rank_1,
                "shot": sid,
                "is_disrupt": is_d,
                "down_time": (1.0 if is_d else None),
                "alarm_time": None,
                "outcome_kind": ("FN" if is_d else "TN"),
                "lead_ms": None,
                "timely_peak": float(np.max(lg)),
                "margin_peak": float(np.max(lg)),
                "rank_timely_peak": float(np.max(rk)),
                "era": "E2",
            },
            dig,
        )
    audit = writer.close_and_verify()
    cfg_sha = "a" * 64
    ckpt_sha = "b" * 64
    meta = {
        "v11_preset": preset,
        "config": {"seed": seed},
        "config_sha256": cfg_sha,
        "checkpoint_sha256": ckpt_sha,
        "runtime": {"verify_trace_sha256": audit["verify_trace_sha256"]},
        "ledger_audit": {
            "issued_sha256": ("0" * 64 if corrupt_saved_issued_sha else audit["issued_sha256"]),
            "scored_sha256": audit["scored_sha256"],
        },
    }
    (t_dir / "metrics.json").write_text(json.dumps(meta), encoding="utf-8")
    return {"config_sha256": cfg_sha, "checkpoint_sha256": ckpt_sha}


def test_phase_b_gate_provenance_sha_and_outcome_parity_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shots = [60001, 60002, 60003, 60004]
    monkeypatch.setattr(pb_mod, "load_east_splits", lambda: {"S2_ext2593": shots})
    monkeypatch.setattr(
        pb_mod,
        "read_outcome",
        lambda _dev, sid: SimpleNamespace(
            is_disrupt=(shots.index(int(sid)) % 2 == 1),
            down_time=(1.0 if (shots.index(int(sid)) % 2 == 1) else None),
            adv_time_ms=None,
        ),
    )

    class _StubProvider:
        def __init__(self, stride: int = 5) -> None:
            self.stride = stride

        def get_raw(self, _sid: int) -> None:
            return None

    monkeypatch.setattr(pb_mod, "PureEASTBlockProvider", _StubProvider)

    # 1) Saved issued_sha256 mismatch vs metrics.json MUST fail closed
    t_bad_sha = tmp_path / "t_bad_sha"
    _make_fake_transfer_dir(t_bad_sha, shots, corrupt_saved_issued_sha=True)
    with pytest.raises(ValueError, match="Transfer issued_sha256 mismatch"):
        run_phase_b_handoff_study(
            transfer_run_dir=t_bad_sha,
            t0=4,
            handoff_rank=4,
            device="cpu",
            deterministic=False,
            out_dir=tmp_path / "out_bad_sha",
        )

    # 2) Phase A gate verdict mismatch MUST fail closed
    t_v6 = tmp_path / "t_v6"
    ids = _make_fake_transfer_dir(t_v6, shots, preset="v11_v6_e3_hybrid", seed=137)
    gate_p = tmp_path / "gate_keep_v5.json"
    gate_p.write_text(
        json.dumps(
            {
                "promote_v6": False,
                "verdict": "KEEP_V11_V5",
                "s2_pairs": {"137": {"v5": ids, "v6": ids}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="violates Phase A gate verdict"):
        run_phase_b_handoff_study(
            transfer_run_dir=t_v6,
            phase_a_gate_json=gate_p,
            t0=4,
            handoff_rank=4,
            device="cpu",
            deterministic=False,
            out_dir=tmp_path / "out_bad_gate",
        )

    # 3) Outcome parity mismatch on Transfer scored ledger MUST fail closed
    t_bad_out = tmp_path / "t_bad_out"
    _make_fake_transfer_dir(t_bad_out, shots, flip_disrupt_at_idx=2)
    with pytest.raises(RuntimeError, match="Transfer comparator outcome mismatch"):
        run_phase_b_handoff_study(
            transfer_run_dir=t_bad_out,
            t0=4,
            handoff_rank=4,
            device="cpu",
            deterministic=False,
            out_dir=tmp_path / "out_bad_out",
        )

    # 4) Valid gate + --handoff-only succeeds and omits skipped Arm A & H_online from arms summary
    t_ok = tmp_path / "t_ok"
    ids_ok = _make_fake_transfer_dir(t_ok, shots, preset="v11_fix3_tail_rank", seed=137)
    gate_ok = tmp_path / "gate_ok.json"
    gate_ok.write_text(
        json.dumps(
            {
                "promote_v6": False,
                "verdict": "KEEP_V11_V5",
                "s2_pairs": {"137": {"v5": ids_ok, "v6": ids_ok}},
            }
        ),
        encoding="utf-8",
    )
    summary = run_phase_b_handoff_study(
        transfer_run_dir=t_ok,
        phase_a_gate_json=gate_ok,
        t0=4,
        handoff_rank=4,
        device="cpu",
        deterministic=False,
        handoff_only=True,
        out_dir=tmp_path / "out_ok",
    )
    assert set(summary["arms"].keys()) == {"T_transfer_mainline", "H_1900_t6pid", "H_1900_static"}
    assert summary["transfer_provenance"]["phase_a_gate"]["verdict"] == "KEEP_V11_V5"
    assert all(a["verify_trace_verified"] for a in summary["audits"].values())

"""Adversarial Zero-Leakage, Misalignment & Equivariance Tests for `causal_cross_regime_calibration.py`."""
from __future__ import annotations

import copy
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from phys_sota.causal_cross_regime_calibration import (
    CalibratedShotParams,
    CausalTailAffineCalibrator,
    apply_causal_probit_ecdf_stream,
    apply_causal_symmetric_tail_z_stream,
    apply_causal_tail_affine_stream,
    verify_per_step_trace_equivariance,
)
from phys_sota.run_wm_s2_study import SENTINEL_SCORE


def _make_synthetic_stream(n_pre: int = 80, n_post: int = 80, seed: int = 42) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    iss_rows: list[dict] = []
    sco_rows: list[dict] = []
    for i in range(n_pre + n_post):
        rank = i + 1
        shot = 60000 + rank
        is_post = i >= n_pre
        is_d = (i % 3 == 0)
        if not is_post:
            rk = float(rng.normal(4.5, 1.0) if is_d else rng.exponential(1.2) - 1.0)
            ri = {"rank": rank, "shot": shot, "mil_scale_oof_n": 1.15, "source_arm": "transfer_mainline"}
        else:
            rk = float(rng.normal(2.0, 0.5) if is_d else 0.5 * (rng.exponential(1.2) - 1.0))
            ri = {"rank": rank, "shot": shot, "iqr_oof": 1.95, "source_arm": "pure_east_t6pid"}
        dig = sha256(json.dumps(ri, allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()
        rs = {
            "rank": rank,
            "shot": shot,
            "is_disrupt": is_d,
            "down_time": (1.0 if is_d else None),
            "rank_timely_peak": rk,
            "source_arm": ri["source_arm"],
            "pre_reveal_sha256": dig,
        }
        iss_rows.append(ri)
        sco_rows.append(rs)
    return iss_rows, sco_rows


def test_strict_counterfactual_zero_future_leakage_all_calibrators() -> None:
    """Mutating shot k's label/down_time AND all future shots > k MUST yield 0.0 diff on shots <= k."""
    n_pre, n_post = 60, 60
    iss_a, sco_a = _make_synthetic_stream(n_pre=n_pre, n_post=n_post, seed=7)
    k_idx = n_pre + 25

    iss_b = copy.deepcopy(iss_a)
    sco_b = copy.deepcopy(sco_a)
    # Flip current shot k's outcome & deadline AND corrupt all future shots > k
    sco_b[k_idx]["is_disrupt"] = not bool(sco_b[k_idx]["is_disrupt"])
    sco_b[k_idx]["down_time"] = 0.5 if sco_b[k_idx]["is_disrupt"] else None
    for j in range(k_idx + 1, len(sco_b)):
        sco_b[j]["is_disrupt"] = not bool(sco_b[j]["is_disrupt"])
        sco_b[j]["down_time"] = 0.4 if sco_b[j]["is_disrupt"] else None
        sco_b[j]["rank_timely_peak"] = 999.0 if (j % 2 == 0) else -50.0
        iss_b[j]["iqr_oof"] = 9.99
        sco_b[j]["pre_reveal_sha256"] = sha256(
            json.dumps(iss_b[j], allow_nan=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    past_shadow = [
        (int(r["rank"]), int(r["shot"]), float(r["rank_timely_peak"]) * 0.5)
        for r in sco_a[:n_pre]
        if not r["is_disrupt"]
    ]

    for zero_shadow in (True, False):
        for freeze in (False, True):
            sa, pa = apply_causal_tail_affine_stream(
                iss_a,
                sco_a,
                handoff_rank=n_pre,
                zero_shadow=zero_shadow,
                freeze_at_handoff=freeze,
                past_pe_shadow_records=(None if zero_shadow else past_shadow),
                verify_digests=True,
            )
            sb, pb = apply_causal_tail_affine_stream(
                iss_b,
                sco_b,
                handoff_rank=n_pre,
                zero_shadow=zero_shadow,
                freeze_at_handoff=freeze,
                past_pe_shadow_records=(None if zero_shadow else past_shadow),
                verify_digests=True,
            )
            np.testing.assert_array_equal(sa[: k_idx + 1], sb[: k_idx + 1])
            for idx in range(k_idx + 1):
                assert pa[idx].a == pb[idx].a and pa[idx].b == pb[idx].b and pa[idx].n_ref_normals == pb[idx].n_ref_normals
                assert pa[idx].a > 0.0
            if (not zero_shadow) and freeze:
                assert len({p.a for p in pa[n_pre:]}) == 1 and len({p.b for p in pa[n_pre:]}) == 1

    for zero_shadow in (True, False):
        sa2, pa2 = apply_causal_symmetric_tail_z_stream(
            iss_a,
            sco_a,
            handoff_rank=n_pre,
            zero_shadow=zero_shadow,
            past_pe_shadow_records=(None if zero_shadow else past_shadow),
            verify_digests=True,
        )
        sb2, pb2 = apply_causal_symmetric_tail_z_stream(
            iss_b,
            sco_b,
            handoff_rank=n_pre,
            zero_shadow=zero_shadow,
            past_pe_shadow_records=(None if zero_shadow else past_shadow),
            verify_digests=True,
        )
        np.testing.assert_array_equal(sa2[: k_idx + 1], sb2[: k_idx + 1])
        for idx in range(k_idx + 1):
            assert pa2[idx].a == pb2[idx].a and pa2[idx].b == pb2[idx].b and pa2[idx].a > 0.0

    sa3 = apply_causal_probit_ecdf_stream(
        iss_a, sco_a, handoff_rank=n_pre, past_pe_shadow_records=past_shadow, verify_digests=True
    )
    sb3 = apply_causal_probit_ecdf_stream(
        iss_b, sco_b, handoff_rank=n_pre, past_pe_shadow_records=past_shadow, verify_digests=True
    )
    np.testing.assert_array_equal(sa3[: k_idx + 1], sb3[: k_idx + 1])


def test_fail_closed_misaligned_order_wrong_shot_digest_future_shadow_and_empty_trace(tmp_path: Path) -> None:
    """Codex Red-Team P1 regressions: reject misaligned rows, wrong shots, bad digests, future shadow, skipped traces."""
    iss_a, sco_a = _make_synthetic_stream(n_pre=40, n_post=40, seed=19)

    # 1) Misaligned rank (putting rank 42's receipt at rank 41) MUST fail closed
    iss_swap = copy.deepcopy(iss_a)
    iss_swap[40] = copy.deepcopy(iss_a[41])
    with pytest.raises(ValueError, match="rank alignment violation"):
        apply_causal_tail_affine_stream(iss_swap, sco_a, handoff_rank=40, zero_shadow=True)

    # 2) Shot mismatch between issued & scored MUST fail closed
    iss_shot = copy.deepcopy(iss_a)
    iss_shot[40]["shot"] = 999999
    with pytest.raises(ValueError, match="shot mismatch"):
        apply_causal_tail_affine_stream(iss_shot, sco_a, handoff_rank=40, zero_shadow=True)

    # 3) Tampered issued receipt violating pre_reveal_sha256 MUST fail closed
    iss_dig = copy.deepcopy(iss_a)
    iss_dig[40]["iqr_oof"] = 5.0
    with pytest.raises(ValueError, match="pre_reveal_sha256 mismatch"):
        apply_causal_tail_affine_stream(iss_dig, sco_a, handoff_rank=40, zero_shadow=True, verify_digests=True)

    # 4) Future shadow score (`rank > handoff_rank`) MUST fail closed
    bad_shadow = [(41, int(sco_a[40]["shot"]), 0.2)]
    with pytest.raises(ValueError, match="Future shadow leakage rejected"):
        apply_causal_tail_affine_stream(
            iss_a, sco_a, handoff_rank=40, zero_shadow=False, past_pe_shadow_records=bad_shadow
        )

    # 5) All-sentinel / zero-valid trace equivariance MUST fail closed (never silently pass with checked=0)
    sco_sent = copy.deepcopy(sco_a[:4])
    for r in sco_sent:
        r["rank_timely_peak"] = float(SENTINEL_SCORE)
    pars = [
        CalibratedShotParams(rank=i + 1, shot=int(sco_sent[i]["shot"]), regime="transfer", a=1.0, b=0.0, n_ref_normals=0, score_cal=float(SENTINEL_SCORE))
        for i in range(4)
    ]
    tr_p = tmp_path / "empty_trace.npz"
    np.savez_compressed(
        tr_p,
        ranks=np.array([1, 2, 3, 4], dtype=np.int64),
        shot_ids=np.array([int(r["shot"]) for r in sco_sent], dtype=np.int64),
        offsets=np.array([0, 0, 0, 0, 0], dtype=np.int64),
        t_grid=np.empty(0, dtype=np.float64),
        rank_logit=np.empty(0, dtype=np.float64),
    )
    with pytest.raises(RuntimeError, match="Incomplete trace equivariance coverage"):
        verify_per_step_trace_equivariance(tr_p, sco_sent, pars)


def test_codex_round2_byte_binding_exact_int_regime_and_malformed_trace(tmp_path: Path) -> None:
    """Codex Round-2 P0/P1 regressions: raw/parsed mismatch, deleted source_arm, float rank, +inf trace."""
    iss_a, sco_a = _make_synthetic_stream(n_pre=40, n_post=40, seed=23)
    raw_lines = [json.dumps(r, allow_nan=False, separators=(",", ":")) for r in iss_a]

    # 1) P0: Genuine raw lines + tampered parsed receipt (`iqr_oof` changed) MUST fail closed
    iss_tampered = copy.deepcopy(iss_a)
    iss_tampered[40]["iqr_oof"] = 5.0
    with pytest.raises(ValueError, match="raw issued line bytes disagree with parsed receipt"):
        apply_causal_tail_affine_stream(
            iss_tampered, sco_a, handoff_rank=40, zero_shadow=True, raw_iss_lines=raw_lines, verify_digests=True
        )

    # 2) P1: Deleting first suffix receipt's `source_arm` (even with recomputed digest) MUST fail closed
    iss_nosrc = copy.deepcopy(iss_a)
    sco_nosrc = copy.deepcopy(sco_a)
    del iss_nosrc[40]["source_arm"]
    del sco_nosrc[40]["source_arm"]
    sco_nosrc[40]["pre_reveal_sha256"] = sha256(
        json.dumps(iss_nosrc[40], allow_nan=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    with pytest.raises(ValueError, match="Missing or invalid source_arm"):
        apply_causal_tail_affine_stream(iss_nosrc, sco_nosrc, handoff_rank=40, zero_shadow=True, verify_digests=True)

    # 3) P1: Fractional rank (e.g. `41.9`) MUST be rejected instead of coerced to `41`
    iss_flt = copy.deepcopy(iss_a)
    sco_flt = copy.deepcopy(sco_a)
    iss_flt[40]["rank"] = 41.9
    sco_flt[40]["rank"] = 41.9
    with pytest.raises(TypeError, match="must be an exact int"):
        apply_causal_tail_affine_stream(iss_flt, sco_flt, handoff_rank=40, zero_shadow=True)

    # 4) P1: Malformed trace containing `+inf` logits AFTER the eligible window MUST fail closed
    sco_1 = [
        {
            "rank": 1,
            "shot": 60001,
            "is_disrupt": True,
            "down_time": 0.10,
            "rank_timely_peak": 1.0,
        }
    ]
    pars_1 = [CalibratedShotParams(rank=1, shot=60001, regime="transfer", a=1.0, b=0.0, n_ref_normals=0, score_cal=1.0)]
    tr_inf = tmp_path / "inf_after_elig.npz"
    np.savez_compressed(
        tr_inf,
        ranks=np.array([1], dtype=np.int64),
        shot_ids=np.array([60001], dtype=np.int64),
        offsets=np.array([0, 4], dtype=np.int64),
        t_grid=np.array([0.01, 0.02, 0.05, 0.09], dtype=np.float64),
        rank_logit=np.array([1.0, 1.0, 1.0, float("inf")], dtype=np.float64),
    )
    with pytest.raises(RuntimeError, match="non-finite values"):
        verify_per_step_trace_equivariance(tr_inf, sco_1, pars_1)


def test_sentinel_preservation_and_zero_shadow_guard() -> None:
    iss_a, sco_a = _make_synthetic_stream(n_pre=40, n_post=40, seed=13)
    sco_a[50]["rank_timely_peak"] = float(SENTINEL_SCORE)
    s_cal, _ = apply_causal_tail_affine_stream(iss_a, sco_a, handoff_rank=40, zero_shadow=True, verify_digests=True)
    assert s_cal[50] == float(SENTINEL_SCORE)

    cal = CausalTailAffineCalibrator(zero_shadow=True)
    with pytest.raises(RuntimeError, match="Cannot seed shadow normals"):
        cal.seed_past_pure_east_normals([0.1, 0.2])

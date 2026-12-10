"""Causality, zero-leakage, and mechanism fidelity tests for all 7 published paper baselines."""

from __future__ import annotations

import numpy as np
import pytest

from adaptive_transfer.data_io import ShotOutcome
from phys_sota.physics_features import (
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
    N_FEATURES,
)
from phys_sota.published_baselines import (
    ALL_PUBLISHED_METHODS,
    N_WM_CHANNELS,
    PublishedShot,
    SourceScaler51,
    build_published_baseline,
    causal_hysteresis_score,
    causal_local_detrend,
)


def _make_synthetic_cohort(n_shots: int = 24, seed: int = 7) -> list[tuple[PublishedShot, ShotOutcome]]:
    rng = np.random.default_rng(seed)
    out: list[tuple[PublishedShot, ShotOutcome]] = []
    for i in range(n_shots):
        is_dis = (i % 3) == 0
        g_len = 80
        times = np.arange(g_len, dtype=np.float64) * 0.005
        X = rng.normal(0.0, 0.4, size=(g_len, N_FEATURES)).astype(np.float32)
        dx_fut = rng.normal(0.0, 0.3, size=(g_len, N_WM_CHANNELS)).astype(np.float32)
        valid_fut = np.ones((g_len, N_WM_CHANNELS), dtype=np.float32)
        if is_dis:
            # Clear causal precursor ramp in final 25 steps
            X[-25:, :6] += np.linspace(0.5, 3.0, 25, dtype=np.float32)[:, None]
            dx_fut[-25:, :4] += 1.5
            down_t = float(times[-1] + 0.005)
        else:
            down_t = None
        shot = PublishedShot(
            shot_id=1000 + i,
            times=times,
            X=X,
            vde_power=X[:, IDX_FEAT_VDE_POWER].astype(np.float64),
            coherence=X[:, IDX_FEAT_COHERENCE].astype(np.float64),
            ip_band="mid",
            dx_fut=dx_fut,
            valid_fut=valid_fut,
        )
        outcome = ShotOutcome(
            device="J-TEXT",
            shot=1000 + i,
            is_disrupt=is_dis,
            down_time=down_t,
            adv_time_ms=None,
        )
        out.append((shot, outcome))
    return out


def test_causal_local_detrend_and_hysteresis_future_invariance() -> None:
    rng = np.random.default_rng(123)
    X = rng.normal(0.0, 1.0, size=(90, N_FEATURES)).astype(np.float32)
    X_mod = X.copy()
    X_mod[45:] += 25.0  # Extreme perturbation strictly in future (> 44)

    d1 = causal_local_detrend(X, win_steps=20)
    d2 = causal_local_detrend(X_mod, win_steps=20)
    np.testing.assert_allclose(d1[:45], d2[:45], atol=0.0, rtol=0.0)

    p = np.linspace(0.1, 0.9, 90)
    p_mod = p.copy()
    p_mod[45:] = 0.01
    h1 = causal_hysteresis_score(p, smooth_win=3, p_hi=0.60, p_lo=0.35, persist_steps=4, startup_damp_steps=20)
    h2 = causal_hysteresis_score(p_mod, smooth_win=3, p_hi=0.60, p_lo=0.35, persist_steps=4, startup_damp_steps=20)
    np.testing.assert_allclose(h1[:45], h2[:45], atol=0.0, rtol=0.0)


@pytest.mark.parametrize("method_name", ALL_PUBLISHED_METHODS)
def test_published_baseline_future_suffix_invariance_and_online_refit(method_name: str) -> None:
    """Every published baseline must be strictly causal (prefix identical under extreme future mutation)
    and successfully execute online post-reveal refit + OOF recalibration without NaN/Inf."""
    cohort = _make_synthetic_cohort(n_shots=24, seed=19)
    jt_train = cohort[:18]
    jt_val = cohort[18:]
    scaler = SourceScaler51().fit(np.concatenate([sh.X for sh, _ in jt_train], axis=0))

    adapter = build_published_baseline(method_name, jt_train, jt_val, scaler, device="cpu", n_jobs=2)

    # 1. Strict within-shot future-suffix invariance test at cut=40
    probe_shot = jt_val[0][0]
    cut = 40
    X_mut = probe_shot.X.copy()
    X_mut[cut:] = 9.0
    mut_shot = PublishedShot(
        shot_id=probe_shot.shot_id,
        times=probe_shot.times,
        X=X_mut,
        vde_power=X_mut[:, IDX_FEAT_VDE_POWER].astype(np.float64),
        coherence=X_mut[:, IDX_FEAT_COHERENCE].astype(np.float64),
        ip_band=probe_shot.ip_band,
        dx_fut=probe_shot.dx_fut,
        valid_fut=probe_shot.valid_fut,
    )
    s_orig = adapter.score_shot(probe_shot)
    s_mut = adapter.score_shot(mut_shot)
    assert len(s_orig) == probe_shot.n_steps
    assert np.all(np.isfinite(s_orig))
    np.testing.assert_allclose(s_orig[:cut], s_mut[:cut], atol=1e-5, rtol=1e-5)

    # 2. Verify Zheng 2023 keeps shallow FFE frozen after target refit
    shallow_before = None
    if method_name == "DPNN_ParamTransfer_Zheng2023":
        shallow_before = {
            k: v.detach().clone()
            for k, v in adapter.net.named_parameters()
            if k.startswith(("ffe_block1.", "ffe_block2."))
        }

    # 3. Trigger chronological online refit + verify exact T6.recalibrate() integration!
    from phys_sota.physics_features import get_tokamak_spec
    from phys_sota.thresholds_multi import ThresholdConfig, make_threshold_policy

    src_peaks, src_mu, src_std = adapter.source_stats()
    policy = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        ThresholdConfig(policy_name="T6_smooth_oof_logit_pid", deadline_ms=30.0, use_regime_bands=False),
        source_peaks=src_peaks,
        source_normal_mean=src_mu,
        source_normal_std=src_std,
        device_spec=get_tokamak_spec("EAST"),
    )
    refit_out = None
    for rank, (sh, out) in enumerate(cohort[:16], start=1):
        policy.lock(rank, ip_band="unknown")
        sc = adapter.score_shot(sh)
        tres = policy.score_shot(sc, sh.times, vde_power=sh.vde_power, coherence=sh.coherence, ip_band="unknown", start_time=float(sh.times[0]))
        policy.reveal_and_update(
            is_disrupt=out.is_disrupt,
            peak_margin=float(tres.peak_margin),
            triggered=(tres.alarm_time is not None),
            ip_band="unknown",
            rank=rank,
            shot_id=sh.shot_id,
            times=sh.times if not out.is_disrupt else None,
            scores=sc if not out.is_disrupt else None,
            X=sh.X if not out.is_disrupt else None,
            vde_power=sh.vde_power if not out.is_disrupt else None,
            coherence=sh.coherence if not out.is_disrupt else None,
            alarm_idx=tres.alarm_idx,
        )
        res = adapter.reveal_shot(sh, out, rank)
        if res is not None:
            refit_out = res
            oof_scorer, ver = res
            recal_n = policy.recalibrate(oof_scorer, ver)
            assert recal_n >= 1
    assert refit_out is not None, f"{method_name} failed to trigger causal refit"
    oof_scorer, ver = refit_out
    assert ver >= 1
    s_oof = oof_scorer(probe_shot.X, shot_ids=np.full(probe_shot.n_steps, probe_shot.shot_id, dtype=np.int64), seg_slices=[(0, probe_shot.n_steps)])
    assert len(s_oof) == probe_shot.n_steps and np.all(np.isfinite(s_oof))

    if shallow_before is not None:
        for k, v_prev in shallow_before.items():
            v_now = dict(adapter.net.named_parameters())[k]
            np.testing.assert_allclose(v_now.detach().numpy(), v_prev.numpy(), atol=0.0, rtol=0.0)

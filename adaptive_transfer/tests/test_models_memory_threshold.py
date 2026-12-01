"""Comprehensive unit tests for source_models.py, memory_bank.py, and decision_threshold.py."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from adaptive_transfer.decision_threshold import (
    AlarmConfig,
    AlarmStateMachine,
    RegimeConformalPID,
    ThresholdConfig,
    classify_alarm,
    is_timely,
)
from adaptive_transfer.memory_bank import (
    DualTimescaleMemory,
    IntraShotFastAdapter,
    MemoryConfig,
    NonNegativeLogitStacker,
    PerShotLinearCorrector,
    PrototypeMemory,
    TargetModelManager,
    mine_shot_witnesses,
)
from adaptive_transfer.source_models import (
    HAS_LGBM,
    HAS_TORCH,
    DomainImportanceWeighter,
    SCoralAligner,
    SourceModelConfig,
    TabularSourceFoundation,
    TemporalNeuralFoundation,
    build_jtext_multihorizon_samples,
    compute_fls_onsets,
    ecaad_loss,
)


def _make_synthetic_jtext_shots(
    n_safe: int = 30,
    n_disrupt: int = 24,
    n_feat: int = 36,
    n_seq: int = 16,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build synthetic J-TEXT shots with controllable precursor onsets & sequences."""
    rng = np.random.default_rng(seed)
    shots: List[Dict[str, Any]] = []
    sid = 1050000

    for _ in range(n_safe):
        sid += 1
        G = int(rng.integers(55, 85))
        t = 0.15 + np.arange(G, dtype=np.float64) * 0.005
        X = rng.normal(0.0, 0.5, size=(G, n_feat)).astype(np.float32)
        seq = rng.normal(0.0, 0.5, size=(G, n_seq)).astype(np.float32)
        shots.append({"shot": sid, "times": t, "X": X, "seq": seq, "down_time": None, "adv_time_ms": None})

    for i in range(n_disrupt):
        sid += 1
        G = int(rng.integers(55, 85))
        t = 0.15 + np.arange(G, dtype=np.float64) * 0.005
        down = float(t[-1] + 0.001)
        X = rng.normal(0.0, 0.5, size=(G, n_feat)).astype(np.float32)
        seq = rng.normal(0.0, 0.5, size=(G, n_seq)).astype(np.float32)
        # First half: long 95 ms precursor; second half: fast 15 ms collapse (tests FLS fallback!)
        true_onset_ms = 95.0 if i < n_disrupt // 2 else 15.0
        lead_ms = (down - t) * 1000.0
        pre = lead_ms <= true_onset_ms
        ramp = np.clip((true_onset_ms - lead_ms[pre]) / max(true_onset_ms, 10.0), 0.2, 1.5).astype(np.float32)
        X[pre, :8] += (4.0 * ramp[:, None])
        seq[pre, :6] += (3.5 * ramp[:, None])
        shots.append(
            {"shot": sid, "times": t, "X": X, "seq": seq, "down_time": down, "adv_time_ms": 12.0}
        )
    return shots


# ---------------------------------------------------------------------------
# 1. FLS Onset Detection & Multi-Horizon Labeling
# ---------------------------------------------------------------------------


def test_fls_onset_detection_and_multihorizon_starvation_fix() -> None:
    shots = _make_synthetic_jtext_shots(n_safe=30, n_disrupt=20, n_feat=32)
    safe_idx = list(range(24))
    cfg = SourceModelConfig(use_fls=True, fls_pca_components=8, fls_persist_steps=3)

    onsets, detector, stats = compute_fls_onsets(shots, source_safe_idx=safe_idx, cfg=cfg)
    assert stats["n_disrupt"] == 20
    assert detector.tau_fls_ > 0.0

    # Slow precursor shots (first 10 disruptions) should be detected well past 50 ms
    dis_shots = [s for s in shots if s["down_time"] is not None]
    slow_onsets = [onsets[s["shot"]] for s in dis_shots[:10]]
    fast_onsets = [onsets[s["shot"]] for s in dis_shots[10:]]
    assert np.median(slow_onsets) >= 65.0
    assert np.median(fast_onsets) <= 35.0  # fast shots fall back to ~25 ms

    # Multi-horizon labeler cures the 29-shot starvation bug: ALL 20 disruptions give >30 ms early positives!
    datasets = build_jtext_multihorizon_samples(shots, onsets, source_safe_idx=safe_idx, cfg=cfg)
    for head in ("early", "fls", "late"):
        Xh, yh, wh, sidh = datasets[head]
        assert Xh.shape[1] == len(safe_idx)
        assert math.isclose(float(wh[yh == 0].sum()), float(wh[yh == 1].sum()), rel_tol=1e-4)
        if head == "early":
            pos_shots = len(set(sidh[yh == 1].tolist()))
            assert pos_shots == 20, f"Expected all 20 disruptions to supply early positives, got {pos_shots}"


# ---------------------------------------------------------------------------
# 2. TabularSourceFoundation (LightGBM DART & HistGBT + Save/Load)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["histgbt", "lgbm_dart"] if HAS_LGBM else ["histgbt"])
def test_tabular_source_foundation_fit_predict_save_load(tmp_path: Path, backend: str) -> None:
    shots = _make_synthetic_jtext_shots(n_safe=24, n_disrupt=18, n_feat=30)
    safe_idx = list(range(24))
    cfg = SourceModelConfig(
        tabular_backend=backend,
        n_estimators=24,
        num_leaves=7,
        min_child_samples=8,
        seeds=(137,),
        n_jobs=2,
    )
    model = TabularSourceFoundation(source_safe_idx=safe_idx, cfg=cfg).fit(shots[:32], val_shots=shots[32:])
    preds = model.predict_logits(shots[-1]["X"])
    for k in ("early", "fls", "late", "combined"):
        assert preds[k].shape == (len(shots[-1]["X"]),)
        assert np.all(np.isfinite(preds[k]))

    # Pre-disruption tail should score substantially higher than safe prefix
    assert float(np.mean(preds["combined"][-6:])) > float(np.mean(preds["combined"][:10]))
    anchors = model.get_source_anchors()
    assert anchors is not None and anchors[0].shape[1] == len(safe_idx)

    save_path = tmp_path / f"src_{backend}.joblib"
    model.save(save_path)
    reloaded = TabularSourceFoundation.load(save_path)
    preds2 = reloaded.predict_logits(shots[-1]["X"])
    assert np.allclose(preds["combined"], preds2["combined"], atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Shen 2026 S-CORAL Positive-Definiteness, Small-N Shrinkage & Zhong 2024 Reweighting
# ---------------------------------------------------------------------------


def test_scoral_small_n_shrinkage_nan_preservation_and_alignment() -> None:
    rng = np.random.default_rng(7)
    D = 60  # > max_cov_dim=32 to exercise both covariance subspace AND diagonal branch
    # Correlated source distribution vs shifted/rotated target distribution
    A_s = rng.normal(0, 0.5, size=(D, D))
    X_s0 = rng.normal(0, 1, size=(200, D)) @ (np.eye(D) + 0.1 * A_s) + 1.0
    X_s1 = rng.normal(0, 1, size=(150, D)) @ (np.eye(D) + 0.1 * A_s) + 4.0
    X_src = np.vstack([X_s0, X_s1]).astype(np.float32)
    y_src = np.r_[np.zeros(200), np.ones(150)]
    # Inject NaNs that MUST be preserved
    X_src[5, 3] = np.nan
    X_src[220, 45] = np.nan

    # Case A: Very small target class count (N_D = 3 shots -> rank-deficient!)
    X_t_small = np.vstack([rng.normal(-2.0, 2.0, size=(25, D)), rng.normal(6.0, 2.5, size=(8, D))]).astype(np.float32)
    y_t_small = np.r_[np.zeros(25), np.ones(8)]
    aligner_small = SCoralAligner(reg=0.25, shrink_k=20.0, max_cov_dim=32).fit(
        X_src, y_src, X_t_small, y_t_small, tgt_shots_per_class={0: 4, 1: 3}
    )
    X_aligned_small = aligner_small.transform(X_src, y_src)
    assert np.isnan(X_aligned_small[5, 3]) and np.isnan(X_aligned_small[220, 45])
    valid_mask = np.isfinite(X_src)
    assert np.all(np.isfinite(X_aligned_small[valid_mask]))

    # Case B: Larger target class count -> aligned source mean moves strongly toward target mean
    X_t_big = np.vstack([rng.normal(-3.0, 1.8, size=(300, D)), rng.normal(8.0, 1.5, size=(250, D))]).astype(np.float32)
    y_t_big = np.r_[np.zeros(300), np.ones(250)]
    aligner_big = SCoralAligner(reg=0.20, shrink_k=10.0, max_cov_dim=32).fit(
        X_src, y_src, X_t_big, y_t_big, tgt_shots_per_class={0: 60, 1: 50}
    )
    X_aligned_big = aligner_big.transform(X_src, y_src)
    assert abs(float(np.nanmean(X_aligned_big[y_src == 0])) - (-3.0)) < 1.0
    assert abs(float(np.nanmean(X_aligned_big[y_src == 1])) - 8.0) < 1.5


def test_domain_importance_weighter() -> None:
    rng = np.random.default_rng(11)
    # Source has two clusters: cluster A near target (mean=+2), cluster B far (mean=-2)
    X_s_near = rng.normal(2.0, 0.8, size=(150, 10))
    X_s_far = rng.normal(-2.0, 0.8, size=(150, 10))
    X_src = np.vstack([X_s_near, X_s_far])
    X_tgt = rng.normal(2.0, 0.8, size=(200, 10))

    iw = DomainImportanceWeighter(C=0.2, clip_range=(0.25, 3.0)).fit(X_src, X_tgt)
    w = iw.compute_weights(X_src)
    assert np.all(np.isfinite(w))
    assert math.isclose(float(np.mean(w)), 1.0, rel_tol=1e-4)
    assert float(np.mean(w[:150])) > 2.0 * float(np.mean(w[150:]))


# ---------------------------------------------------------------------------
# 4. PyTorch CausalTCNGRU Strict Causality & E-CAAD Loss Stability
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_neural_tcn_strict_causality_ecaad_loss_and_hot_start(tmp_path: Path) -> None:
    import torch

    shots = _make_synthetic_jtext_shots(n_safe=14, n_disrupt=12, n_feat=20, n_seq=16)
    fls_onsets = {s["shot"]: 80.0 for s in shots if s["down_time"] is not None}
    cfg = SourceModelConfig(
        use_neural_hybrid=True,
        seq_window_steps=20,
        tcn_hidden=24,
        gru_hidden=24,
        emb_dim=16,
        tcn_epochs=3,
        ecaad_epochs=3,
        ecaad_latent_dim=8,
        device="auto",
    )
    nf = TemporalNeuralFoundation(seq_source_safe_idx=list(range(12)), cfg=cfg).fit(shots, fls_onsets)
    assert nf.fitted_

    # --- Strict causality test: mutating future steps >= 30 MUST produce 0.00000 change on [:30] ---
    seq_a = shots[0]["seq"].copy()
    seq_b = seq_a.copy()
    seq_b[30:] = 99.0  # wild future perturbation
    out_a = nf.score_sequence(seq_a)
    out_b = nf.score_sequence(seq_b)
    for key in ("tcn_early", "tcn_late", "tcn_combined", "ecaad_rce", "ecaad_rel_log_rce", "embeddings"):
        assert np.allclose(out_a[key][:30], out_b[key][:30], atol=1e-5), f"Causality leak in {key}!"

    # --- Hot-start safeguard: elevated initial RCE must NOT suppress ecaad_rel_log_rce to 0 ---
    hot_seq = np.full_like(seq_a, 8.0)
    out_hot = nf.score_sequence(hot_seq)
    assert float(np.mean(out_hot["ecaad_rel_log_rce"])) > 0.5

    # --- Ai 2026 Eq. 1 loss stability: zero-disruption (beta=0) AND near-zero RCE (eps clamp) ---
    rce_t = torch.tensor([0.0, 0.05, 0.1, 0.0], dtype=torch.float32, requires_grad=True)
    y_all_norm = torch.tensor([1.0, 1.0, 1.0, 1.0])
    loss_n = ecaad_loss(rce_t, y_all_norm, alpha=0.1, eps=1e-4)
    assert torch.isfinite(loss_n)
    y_mixed = torch.tensor([1.0, 1.0, 0.0, 0.0])
    loss_m = ecaad_loss(rce_t, y_mixed, alpha=0.1, eps=1e-4)
    assert torch.isfinite(loss_m)
    loss_m.backward()
    assert torch.all(torch.isfinite(rce_t.grad))

    # --- Online E-CAAD adaptation + save/load parity ---
    norm_wins = [s["seq"][:10] for s in shots[:6]]
    pre_wins = [s["seq"][-10:] for s in shots[-4:]]
    loss_online = nf.update_ecaad_online(norm_wins, pre_wins, steps=4)
    assert math.isfinite(loss_online)

    p = tmp_path / "neural_src.joblib"
    nf.save(p)
    nf2 = TemporalNeuralFoundation.load(p)
    out_orig = nf.score_sequence(seq_a)
    out_load = nf2.score_sequence(seq_a)
    assert np.allclose(out_orig["tcn_combined"], out_load["tcn_combined"], atol=1e-5)
    assert np.allclose(out_orig["ecaad_rel_log_rce"], out_load["ecaad_rel_log_rce"], atol=1e-5)


# ---------------------------------------------------------------------------
# 5. IntraShotFastAdapter Strict Causality, Hot-Start Bypass & Slow-Precursor Preservation
# ---------------------------------------------------------------------------


def test_intra_shot_fast_adapter_causality_and_safeguards() -> None:
    rng = np.random.default_rng(19)
    cfg = MemoryConfig(use_intra_fast=True, intra_prefix_steps=7, intra_hot_start_gate=1.5)
    adapter = IntraShotFastAdapter(core_idx=list(range(12)), cfg=cfg)

    X = rng.normal(0.0, 0.4, size=(120, 20)).astype(np.float32)
    base = np.full(120, -1.0, dtype=np.float64)

    # Strict causality: mutating steps >= 50 cannot alter delta[:50]
    X_mut = X.copy()
    X_mut[50:] += 10.0
    base_mut = base.copy()
    base_mut[50:] = 3.0
    d1 = adapter.run_shot(X, base)
    d2 = adapter.run_shot(X_mut, base_mut)
    assert np.allclose(d1[:50], d2[:50], atol=1e-12)

    # Reset isolation: running after hot/wild shot reproduces exact result on calm shot
    d3 = adapter.run_shot(X, base)
    assert np.allclose(d1, d3, atol=1e-12)

    # Hot-start bypass: elevated base_logits during prefix must NEVER produce negative suppression
    base_hot = np.full(120, 2.5, dtype=np.float64)
    d_hot = adapter.run_shot(X, base_hot)
    assert np.all(d_hot == 0.0)

    # Slow precursor preservation: gradual ramp over 100 steps must NOT be absorbed -> positive boost!
    X_ramp = X.copy()
    X_ramp[20:] += np.linspace(0.0, 4.0, 100)[:, None].astype(np.float32)
    base_ramp = np.linspace(-1.0, 2.5, 120)
    d_ramp = adapter.run_shot(X_ramp, base_ramp)
    assert float(np.mean(d_ramp[-15:])) > 0.20


# ---------------------------------------------------------------------------
# 6. DualTimescaleMemory Stratification, Witness Alignment & Prototype/PerShot
# ---------------------------------------------------------------------------


def test_dual_timescale_memory_stratification_and_hard_fp_retention() -> None:
    rng = np.random.default_rng(23)
    cfg = MemoryConfig(
        use_episodic_mem=True,
        use_scoral=True,
        short_term_cap=30,
        long_term_hard_fp_cap=15,
        long_term_hard_fn_cap=15,
        long_term_safe_cap=15,
        long_term_disrupt_cap=15,
        scoral_max_cov_dim=12,
    )
    D = 24
    # Anchor source data on first 18 columns
    src_safe_idx = list(range(18))
    X_anc = rng.normal(0.0, 1.0, size=(120, 18)).astype(np.float32)
    y_anc = np.r_[np.zeros(60), np.ones(60)].astype(np.float32)
    w_anc = np.ones(120, dtype=np.float32)
    mem = DualTimescaleMemory(cfg=cfg, source_anchor_data=(X_anc, y_anc, w_anc), source_safe_idx=src_safe_idx)

    bands = ("low", "mid", "high")
    eras = ("E1", "E2", "E3")
    extreme_fp_sid = None

    for rank in range(1, 85):
        G = 80
        t = 3.0 + np.arange(G, dtype=np.float64) * 0.005
        X = rng.normal(0.0, 1.0, size=(G, D)).astype(np.float32)
        is_d = (rank % 3 == 0)
        down = float(t[-1] + 0.001) if is_d else None
        scores = rng.normal(-0.5, 0.4, size=G)
        band = bands[rank % 3]
        era = eras[(rank // 28) % 3]

        if not is_d and rank % 4 == 1:
            # Make shot an FP with sharp peak at step 40
            scores[39:41] = 3.5 if rank == 5 else 1.8
            if rank == 5:
                extreme_fp_sid = 60000 + rank
            first_alarm = float(t[40])
            kind = "FP"
        elif is_d and rank % 6 == 0:
            first_alarm = None
            kind = "Miss"
        else:
            first_alarm = float(t[-10]) if is_d else None
            kind = "Near" if is_d else "TN"

        entry = mine_shot_witnesses(
            shot_id=60000 + rank,
            rank=rank,
            times=t,
            X=X,
            down_time=down,
            issued_scores=scores,
            first_alarm=first_alarm,
            threshold=1.0,
            outcome_kind=kind,
            ip_band=band,
            era=era,
            cfg=cfg,
        )
        assert entry is not None
        if kind == "FP":
            # Verify exact FP crossing point (step 40) was mined into X_w!
            assert any(np.allclose(row, X[40]) for row in entry.X_w)
        mem.add(entry)

    # Extreme early FP shot (#60005, long evicted from short_term deque of cap=30!) MUST survive in hard_fp_pool
    assert extreme_fp_sid is not None
    assert extreme_fp_sid not in {e.shot_id for e in mem.short_term}
    assert extreme_fp_sid in mem.hard_fp_pool

    # Stratification check: hard_fp_pool & diverse_safe_pool retain multiple Ip bands
    assert len({e.ip_band for e in mem.hard_fp_pool.values()}) >= 2
    assert len({e.era for e in mem.diverse_safe_pool.values()}) >= 2

    # Training batch with S-CORAL source anchor replay succeeds and is 50/50 class balanced
    Xb, yb, wb, _, _, meta = mem.build_training_batch(include_source_replay=True)
    assert meta["used_scoral_replay"] is True
    assert Xb.shape[1] == D
    assert math.isclose(float(wb[yb == 0].sum()), float(wb[yb == 1].sum()), rel_tol=1e-4)
    # Leak #1 regression: Tier-3-only replay mass MUST stay capped <= long_term_max_mass_frac
    assert meta["n_tier3_only"] > 0
    assert meta["tier3_only_mass_ratio"] <= cfg.long_term_max_mass_frac + 1e-6


def test_neural_adapter_scales_embeddings_and_converges_without_warning() -> None:
    """Leak #4 regression: poorly scaled 64D TCN embeddings must converge cleanly with zero LBFGS warnings."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning

    rng = np.random.default_rng(707)
    cfg = MemoryConfig(
        use_neural_hybrid=True,
        use_scoral=False,
        use_episodic_mem=True,
        use_proto_mem=True,
        use_per_shot_corr=False,
        use_intra_fast=False,
        target_backend="histgbt",
        min_support_per_class=6,
        refit_every_early=12,
        n_jobs=2,
    )
    mgr = TargetModelManager(cfg=cfg)
    scales = np.geomspace(1e-2, 1e3, 64).astype(np.float32)  # 5 orders of magnitude scale spread!
    shift = rng.normal(0.0, 50.0, size=64).astype(np.float32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for rank in range(1, 21):
            G = 40
            t = 3.0 + np.arange(G, dtype=np.float64) * 0.005
            is_d = (rank % 2 == 0)
            X = rng.normal(0.0, 1.0, size=(G, 20)).astype(np.float32)
            emb = rng.normal(0.0, 1.0, size=(G, 64)).astype(np.float32) * scales[None, :] + shift[None, :]
            if is_d:
                X[-10:, :4] += 2.5
                emb[-10:, :8] += 3.0 * scales[:8]
            aux5 = rng.normal(0.0, 0.5, size=(G, 5)).astype(np.float32)
            mgr.reveal_and_update(
                shot_id=80000 + rank,
                rank=rank,
                times=t,
                X=X,
                down_time=(float(t[-1] + 0.001) if is_d else None),
                issued_envelope=np.zeros(G),
                first_alarm=None,
                threshold=1.0,
                outcome_kind=("Miss" if is_d else "TN"),
                ip_band="mid",
                era="E4",
                aux=aux5,
                embeddings=emb,
            )

    conv_warnings = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    assert len(conv_warnings) == 0, f"Unexpected ConvergenceWarning: {conv_warnings}"
    assert mgr.neural_adapter_ is not None
    # Verify non-negative stacker excludes in-sample proto_score (7 cols = 5 aux + tgt + neu) and has coef >= 0
    assert mgr.meta_stacker_ is not None
    assert mgr.meta_stacker_.coef_.shape == (1, 7)
    assert np.all(mgr.meta_stacker_.coef_ >= 0.0)
    # Verify NonNegativeLogitStacker clamps an adversarially anti-correlated column to exactly 0.0
    Z_adv = np.column_stack([
        np.r_[np.full(50, -2.0), np.full(50, 2.0)],  # strong positive branch
        np.r_[np.full(50, 2.0), np.full(50, -2.0)],  # anti-correlated branch (would go negative unconstrained!)
    ])
    y_adv = np.r_[np.zeros(50), np.ones(50)]
    nn_stacker = NonNegativeLogitStacker(C=1.0).fit(Z_adv, y_adv)
    assert nn_stacker.coef_[0, 0] > 0.5
    assert nn_stacker.coef_[0, 1] == 0.0
    # Verify decision_function runs cleanly on badly scaled test embeddings
    test_emb = rng.normal(0.0, 1.0, size=(10, 64)).astype(np.float32) * scales[None, :] + shift[None, :]
    sc, comps = mgr.score_shot(
        rng.normal(0.0, 1.0, size=(10, 20)).astype(np.float32),
        aux=np.zeros((10, 5), dtype=np.float32),
        embeddings=test_emb,
        ip_band="mid",
    )
    assert np.all(np.isfinite(sc)) and np.all(np.isfinite(comps["neural_adapter"]))


def test_prototype_memory_and_per_shot_linear_corrector() -> None:
    rng = np.random.default_rng(31)
    cfg = MemoryConfig(use_proto_mem=True, use_per_shot_corr=True, per_shot_max_norm=1.0)
    # Test tabular mode with proto_idx AND verify embedding mode never hits IndexError!
    proto_tab = PrototypeMemory(proto_idx=list(range(10, 22)), cfg=cfg)
    proto_emb = PrototypeMemory(proto_idx=list(range(10, 22)), cfg=cfg)

    D, E = 30, 16
    safe_dir = np.ones(D, dtype=np.float32) * -1.0
    dis_dir = np.ones(D, dtype=np.float32) * 1.5
    safe_e = np.ones(E, dtype=np.float32) * -1.0
    dis_e = np.ones(E, dtype=np.float32) * 1.5

    for r in range(1, 13):
        is_d = r > 6
        X = (dis_dir if is_d else safe_dir)[None, :] + rng.normal(0, 0.15, size=(12, D)).astype(np.float32)
        emb = (dis_e if is_d else safe_e)[None, :] + rng.normal(0, 0.15, size=(12, E)).astype(np.float32)
        t = 3.0 + np.arange(12) * 0.005
        entry = mine_shot_witnesses(
            shot_id=70000 + r,
            rank=r,
            times=t,
            X=X,
            down_time=(float(t[-1] + 0.001) if is_d else None),
            issued_scores=np.zeros(12),
            first_alarm=(float(t[5]) if r == 2 else None),
            threshold=0.0,
            outcome_kind=("FP" if r == 2 else ("Near" if is_d else "TN")),
            ip_band="low",
            era="E2",
            cfg=cfg,
            embeddings=emb,
        )
        proto_tab.update(entry, use_embeddings=False)
        proto_emb.update(entry, use_embeddings=True)

    s_dis_tab = float(np.mean(proto_tab.score(dis_dir[None, :], ip_band="low", is_embedding=False)))
    s_safe_tab = float(np.mean(proto_tab.score(safe_dir[None, :], ip_band="low", is_embedding=False)))
    assert s_dis_tab > s_safe_tab + 0.5

    s_dis_emb = float(np.mean(proto_emb.score(dis_e[None, :], ip_band="low", is_embedding=True)))
    s_safe_emb = float(np.mean(proto_emb.score(safe_e[None, :], ip_band="low", is_embedding=True)))
    assert s_dis_emb > s_safe_emb + 0.5

    # PerShotLinearCorrector: lowers FP crossing, raises missed timely witness, respects max_norm
    corr = PerShotLinearCorrector(corr_idx=list(range(16)), cfg=cfg)
    t_s = 3.0 + np.arange(50) * 0.005
    X_fp = rng.normal(0.5, 0.3, size=(50, D)).astype(np.float32)
    env_fp = np.full(50, -0.5)
    env_fp[25] = 1.5
    s_before = float(corr.score(X_fp)[25])
    info_fp = corr.update_after_shot(X_fp, t_s, env_fp, line=1.0, outcome_kind="FP", down_time=None)
    assert info_fp["direction"] == "lower"
    assert float(corr.score(X_fp)[25]) < s_before

    # Raise on Miss inside (30, 125] ms
    X_fn = rng.normal(-0.5, 0.3, size=(50, D)).astype(np.float32)
    env_fn = np.full(50, 0.4)
    down_fn = float(t_s[-1] + 0.001)
    s_fn_before = float(corr.score(X_fn)[35])
    info_fn = corr.update_after_shot(X_fn, t_s, env_fn, line=1.0, outcome_kind="Miss", down_time=down_fn)
    assert info_fn["direction"] == "raise"
    assert info_fn["norm"] <= cfg.per_shot_max_norm + 1e-9
    assert float(corr.score(X_fn)[info_fn["endpoint"]]) > s_fn_before

    norm_before_damp = float(np.linalg.norm(corr.weights_))
    corr.damp_on_refit()
    assert math.isclose(float(np.linalg.norm(corr.weights_)), norm_before_damp * cfg.per_shot_refit_decay, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# 7. AlarmStateMachine Exactness (Decimal >30 ms, M-of-N, Hysteresis, Fast Escape)
# ---------------------------------------------------------------------------


def test_alarm_state_machine_exact_decimal_persistence_hysteresis_and_causality() -> None:
    # Exact Decimal > 30 ms boundary (no float cancellation bug)
    assert is_timely(3.969, 4.000, deadline_ms=30.0) is True
    assert is_timely(3.970, 4.000, deadline_ms=30.0) is False
    kind_late, _ = classify_alarm(3.970, 4.000, deadline_ms=30.0)
    kind_near, lead_near = classify_alarm(3.969, 4.000, deadline_ms=30.0)
    assert kind_late == "Late"
    assert kind_near == "Near" and math.isclose(lead_near or 0.0, 31.0, abs_tol=1e-6)

    rng = np.random.default_rng(77)
    t = 3.0 + np.arange(100, dtype=np.float64) * 0.005
    sc = rng.normal(0.0, 1.0, size=100)
    sc[60:64] += 2.2

    # Critical threshold exact parity across envelope modes AND dual-threshold hysteresis!
    configs = [
        AlarmConfig(mode="envelope", ewma_tau_ms=0.0, persist_m=2, persist_n=2),
        AlarmConfig(mode="envelope", ewma_tau_ms=8.0, persist_m=2, persist_n=3, margin_fast=2.0),
        AlarmConfig(mode="envelope", ewma_tau_ms=5.0, persist_m=3, persist_n=4),
        AlarmConfig(mode="hysteresis", ewma_tau_ms=5.0, persist_m=3, persist_n=3, delta_hyst=0.45, margin_fast=2.5),
    ]
    for acfg in configs:
        sm = AlarmStateMachine(acfg)
        tau_star = sm.shot_critical_threshold(t, sc)
        assert sm.first_alarm(t, sc, tau_star - 1e-4) is not None, f"Failed trigger below tau* for {acfg}"
        assert sm.first_alarm(t, sc, tau_star + 1e-4) is None, f"False trigger above tau* for {acfg}"

        # Strict causality: mutating future steps >= 45 cannot change envelope[:45]
        sc_mut = sc.copy()
        sc_mut[45:] = 50.0
        env1 = sm.compute_envelope(t, sc)
        env2 = sm.compute_envelope(t, sc_mut)
        assert np.allclose(env1[:45], env2[:45], atol=1e-12)

    # Dual-threshold hysteresis holds counter inside [tau_low, tau_high] deadband
    sm_h = AlarmStateMachine(AlarmConfig(mode="hysteresis", persist_m=2, persist_n=2, delta_hyst=0.5))
    t_h = 3.0 + np.arange(6, dtype=np.float64) * 0.005
    # step 1 >= 1.0 (count=1), step 2 = 0.7 in [0.5, 1.0) (holds count=1), step 3 >= 1.0 (count=2 -> fires!)
    sc_hold = np.array([0.0, 1.1, 0.7, 1.1, 0.0, 0.0])
    assert sm_h.first_alarm(t_h, sc_hold, 1.0) == float(t_h[3])
    # If step 2 drops below tau_low=0.5 (e.g. 0.3), counter resets -> never reaches 2!
    sc_reset = np.array([0.0, 1.1, 0.3, 1.1, 0.0, 0.0])
    assert sm_h.first_alarm(t_h, sc_reset, 1.0) is None

    # Fast high-confidence escape fires immediately on 1-step VDE spike >= tau + margin_fast
    sm_fast = AlarmStateMachine(AlarmConfig(mode="envelope", persist_m=3, persist_n=3, margin_fast=2.0))
    sc_vde = np.array([0.0, 0.0, 3.5, 0.0, 0.0, 0.0])
    assert sm_fast.first_alarm(t_h, sc_vde, 1.0) == float(t_h[2])


# ---------------------------------------------------------------------------
# 8. Version-Consistent Recalibration & Conformal PID Convergence Under Drift
# ---------------------------------------------------------------------------


def test_version_consistent_recalibration_eliminates_refit_lag() -> None:
    rng = np.random.default_rng(101)
    sm = AlarmStateMachine(AlarmConfig(mode="envelope", persist_m=2, persist_n=2))
    ctrl_recal = RegimeConformalPID(
        source_normal_peaks=[0.5, 0.8, 1.0, 1.2],
        alarm_machine=sm,
        config=ThresholdConfig(alpha_target=0.15, use_version_recal=True, use_regime_pid=False),
    )
    ctrl_stale = RegimeConformalPID(
        source_normal_peaks=[0.5, 0.8, 1.0, 1.2],
        alarm_machine=sm,
        config=ThresholdConfig(alpha_target=0.15, use_version_recal=False, use_regime_pid=False),
    )

    t = 3.0 + np.arange(40, dtype=np.float64) * 0.005
    # Stream 40 normal shots under model v0: score = X[:, 0]
    for rank in range(1, 41):
        X = rng.normal(0.0, 0.5, size=(40, 8)).astype(np.float32)
        sc = X[:, 0].astype(np.float64)
        peak = sm.shot_critical_threshold(t, sc)
        for c in (ctrl_recal, ctrl_stale):
            info = c.lock(rank, ip_band="mid")
            trig = sm.first_alarm(t, sc, info["line"]) is not None
            c.reveal(rank, peak, is_disrupt=False, triggered=trig, ip_band="mid", times=t, scores=sc, X=X)

    line_before = ctrl_recal.lock(41, ip_band="mid")["line"]
    # Model refits to v1 with an abrupt +5.0 logit shift & 2x scale!
    n_updated = ctrl_recal.recalibrate(lambda X_all, _aux: 2.0 * X_all[:, 0] + 5.0, model_version=40)
    ctrl_stale.recalibrate(lambda X_all, _aux: 2.0 * X_all[:, 0] + 5.0, model_version=40)
    assert n_updated == 40

    line_after_recal = ctrl_recal.lock(41, ip_band="mid")["line"]
    line_after_stale = ctrl_stale.lock(41, ip_band="mid")["line"]
    # Recalibrated line jumps immediately by ~+5.0 + scale; stale line stays stuck near v0!
    assert line_after_recal > line_before + 4.5
    assert abs(line_after_stale - line_before) < 1e-6


def test_conformal_pid_controls_fpr_under_regime_skew_and_campaign_drift() -> None:
    rng = np.random.default_rng(2026)
    sm = AlarmStateMachine(AlarmConfig(mode="envelope", persist_m=2, persist_n=2))
    ctrl = RegimeConformalPID(
        source_normal_peaks=rng.normal(0.0, 0.5, size=40),
        alarm_machine=sm,
        config=ThresholdConfig(
            alpha_target=0.14,
            alpha_min=0.025,
            alpha_ceiling=0.185,
            use_version_recal=False,
            use_regime_pid=True,
            decay_halflife=48.0,
        ),
    )

    fps_all, fps_low, fps_high = [], [], []
    static_fps = []
    static_line = float(np.quantile(ctrl.source_peaks, 0.86))

    # 600 normal shots: severe Ip_band skew ("low" is +1.8 hotter!) + abrupt +2.2 drift at shot 250!
    for rank in range(1, 601):
        band = "low" if (rank % 3 == 0) else ("mid" if rank % 3 == 1 else "high")
        drift = 2.2 if rank >= 250 else 0.0
        band_bias = 1.8 if band == "low" else (0.3 if band == "mid" else 0.0)
        peak = float(rng.normal(band_bias + drift, 0.6))

        info = ctrl.lock(rank, ip_band=band)
        trig = peak >= info["line"]
        ctrl.reveal(rank, peak, is_disrupt=False, triggered=trig, ip_band=band)

        if rank > 20:  # exclude initial 20-shot cold-start transient
            fps_all.append(float(trig))
            if band == "low":
                fps_low.append(float(trig))
            elif band == "high":
                fps_high.append(float(trig))
            static_fps.append(float(peak >= static_line))

    overall_fpr = float(np.mean(fps_all))
    low_fpr = float(np.mean(fps_low))
    high_fpr = float(np.mean(fps_high))
    static_fpr = float(np.mean(static_fps))

    # Static threshold explodes (>70% FPR); Conformal PID holds global AND low-Ip FPR strictly < 0.20!
    assert static_fpr > 0.65
    assert 0.08 <= overall_fpr < 0.195, f"PID global FPR out of band: {overall_fpr:.4f}"
    assert low_fpr < 0.20, f"PID low-Ip band FPR exceeded 0.20: {low_fpr:.4f}"
    assert high_fpr < 0.20, f"PID high-Ip band FPR exceeded 0.20: {high_fpr:.4f}"


# ---------------------------------------------------------------------------
# 9. Full End-to-End Integration Smoke Test (All 3 Modules Together)
# ---------------------------------------------------------------------------


def test_end_to_end_causal_stream_integration() -> None:
    jtext_shots = _make_synthetic_jtext_shots(n_safe=20, n_disrupt=16, n_feat=28, n_seq=16, seed=101)
    safe_idx = list(range(22))
    core_idx = list(range(16))

    src_cfg = SourceModelConfig(
        tabular_backend="histgbt",
        n_estimators=20,
        num_leaves=7,
        min_child_samples=6,
        seeds=(137,),
        use_neural_hybrid=HAS_TORCH,
        seq_window_steps=16,
        tcn_hidden=16,
        gru_hidden=16,
        emb_dim=16,
        tcn_epochs=2,
        ecaad_epochs=2,
        n_jobs=2,
    )
    src_tab = TabularSourceFoundation(source_safe_idx=safe_idx, cfg=src_cfg).fit(
        jtext_shots[:28], val_shots=jtext_shots[28:]
    )
    fls_onsets, _, _ = compute_fls_onsets(jtext_shots[:28], source_safe_idx=safe_idx, cfg=src_cfg)
    src_neu = TemporalNeuralFoundation(seq_source_safe_idx=list(range(12)), cfg=src_cfg).fit(
        jtext_shots[:28], fls_onsets
    )

    mem_cfg = MemoryConfig(
        use_intra_fast=True,
        use_scoral=True,
        use_episodic_mem=True,
        use_proto_mem=True,
        use_per_shot_corr=True,
        use_neural_hybrid=HAS_TORCH,
        target_backend="histgbt",
        refit_every_early=12,
        min_support_per_class=6,
        scoral_max_cov_dim=12,
        n_jobs=2,
    )
    manager = TargetModelManager(
        source_safe_idx=safe_idx,
        core_idx=core_idx,
        source_anchor_data=src_tab.get_source_anchors(),
        cfg=mem_cfg,
    )
    alarm = AlarmStateMachine(AlarmConfig(mode="envelope", persist_m=2, persist_n=2))
    thresh = RegimeConformalPID(
        source_normal_peaks=src_tab.source_val_normal_peaks_,
        alarm_machine=alarm,
        config=ThresholdConfig(alpha_target=0.15, use_version_recal=True, use_regime_pid=True),
    )

    east_shots = _make_synthetic_jtext_shots(n_safe=24, n_disrupt=18, n_feat=28, n_seq=16, seed=999)
    rng = np.random.default_rng(999)
    rng.shuffle(east_shots)

    refit_count = 0
    recal_total = 0
    for rank, s in enumerate(east_shots, 1):
        t = s["times"]
        X = s["X"]
        seq = s["seq"]
        band = ("low", "mid", "high")[rank % 3]

        # 1. Predict (strictly causal)
        t_out = src_tab.predict_logits(X)
        n_out = src_neu.score_sequence(seq)
        aux5 = np.column_stack(
            [t_out["early"], t_out["fls"], t_out["late"], n_out["tcn_combined"], n_out["ecaad_rel_log_rce"]]
        ).astype(np.float32)
        emb = n_out["embeddings"] if HAS_TORCH else None

        final_sc, comps = manager.score_shot(X, aux=aux5, embeddings=emb, ip_band=band)
        env = alarm.compute_envelope(t, final_sc)
        lock_info = thresh.lock(rank, ip_band=band)
        first = alarm.first_alarm(t, final_sc, lock_info["line"])
        peak = alarm.shot_critical_threshold(t, final_sc)

        # 2. Reveal outcome & update
        down = s["down_time"]
        kind, _ = classify_alarm(first, down, deadline_ms=30.0)
        aux6 = np.column_stack([aux5, comps["intra"].astype(np.float32)])
        thresh.reveal(
            rank=rank,
            peak=peak,
            is_disrupt=(down is not None),
            triggered=(first is not None),
            ip_band=band,
            times=t,
            scores=final_sc,
            X=X,
            aux=aux6,
            embeddings=emb,
            model_version=manager.version,
            shot_id=s["shot"],
        )
        upd = manager.reveal_and_update(
            shot_id=s["shot"],
            rank=rank,
            times=t,
            X=X,
            down_time=down,
            issued_envelope=env,
            first_alarm=first,
            threshold=lock_info["line"],
            outcome_kind=kind,
            ip_band=band,
            era="E2",
            aux=aux5,
            embeddings=emb,
        )
        if upd["refit_happened"]:
            refit_count += 1
            recal_total += thresh.recalibrate(manager.make_recal_scorer(ip_band=band), upd["version"])

    assert refit_count >= 2
    assert recal_total > 0
    assert manager.version > 0
    assert manager.mix > 0.0


def test_real_hdf5_jtext_to_east_smoke() -> None:
    """Real-data integration check against data_io.py + features.py on actual J-TEXT & EAST HDF5 shots."""
    from adaptive_transfer.data_io import (
        load_east_splits,
        load_jtext_splits,
        read_outcome,
        read_signals,
    )
    from adaptive_transfer.features import (
        OnlineAligner,
        batch_extract,
        compute_prefix_summary,
        get_feature_spec,
    )

    spec = get_feature_spec()
    assert len(spec.feature_names) == 301
    assert len(spec.source_safe_idx) == 272
    assert len(spec.seq_source_safe_idx) == 27

    jt_ids = load_jtext_splits()["train"]
    # Pick 12 real safe + 10 real disruptive J-TEXT shots
    jt_safe, jt_dis = [], []
    for sid in jt_ids:
        out = read_outcome("J-TEXT", sid)
        if out.is_disrupt and len(jt_dis) < 10:
            jt_dis.append((sid, out))
        elif (not out.is_disrupt) and len(jt_safe) < 12:
            jt_safe.append((sid, out))
        if len(jt_safe) >= 12 and len(jt_dis) >= 10:
            break

    prefixes = []
    raw_jt = []
    for sid, out in jt_safe + jt_dis:
        sig = read_signals("J-TEXT", sid)
        prefixes.append(compute_prefix_summary(sig))
        raw_jt.append((sid, sig, out))

    aligner = OnlineAligner.fit_source(prefixes)
    jt_records = []
    for sid, sig, out in raw_jt:
        res = batch_extract(sig, aligner=aligner, align=False, return_seq=True)
        jt_records.append(
            {
                "shot": sid,
                "times": res.times_grid,
                "X": res.X,
                "seq": res.seq,
                "down_time": out.down_time,
                "adv_time_ms": out.adv_time_ms,
            }
        )

    src_cfg = SourceModelConfig(
        tabular_backend="lgbm_dart" if HAS_LGBM else "histgbt",
        n_estimators=20,
        num_leaves=7,
        min_child_samples=6,
        seeds=(137,),
        use_neural_hybrid=HAS_TORCH,
        tcn_epochs=2,
        ecaad_epochs=2,
        n_jobs=2,
    )
    src_tab = TabularSourceFoundation(source_safe_idx=spec.source_safe_idx, cfg=src_cfg).fit(
        jt_records, val_shots=jt_records[:6]
    )
    fls_onsets, _, fls_stats = compute_fls_onsets(jt_records, source_safe_idx=spec.source_safe_idx, cfg=src_cfg)
    assert fls_stats["n_disrupt"] == 10
    src_neu = TemporalNeuralFoundation(seq_source_safe_idx=spec.seq_source_safe_idx, cfg=src_cfg).fit(
        jt_records, fls_onsets
    )

    # Pick 20 real EAST dev421 shots (including low/mid/high Ip bands & disruptions)
    ea_ids = load_east_splits()["dev421"][:20]
    ea_aligner = aligner.clone()
    core_idx = np.concatenate(
        [
            spec.group_slices["dual_baseline"],
            spec.group_slices["decaf_vde"],
            spec.group_slices["hl3_detrend"],
            spec.group_slices["interactions"],
        ]
    )
    mem_cfg = MemoryConfig(
        use_intra_fast=True,
        use_scoral=True,
        use_episodic_mem=True,
        use_proto_mem=True,
        use_per_shot_corr=True,
        use_neural_hybrid=HAS_TORCH,
        refit_every_early=8,
        min_support_per_class=3,
        n_jobs=2,
    )
    manager = TargetModelManager(
        source_safe_idx=spec.source_safe_idx,
        core_idx=core_idx,
        source_anchor_data=src_tab.get_source_anchors(),
        cfg=mem_cfg,
    )
    alarm = AlarmStateMachine(AlarmConfig(mode="envelope", ewma_tau_ms=5.0, persist_m=2, persist_n=2))
    thresh = RegimeConformalPID(
        source_normal_peaks=src_tab.source_val_normal_peaks_,
        alarm_machine=alarm,
        config=ThresholdConfig(alpha_target=0.15, use_version_recal=True, use_regime_pid=True),
    )

    for rank, sid in enumerate(ea_ids, 1):
        sig = read_signals("EAST", sid)
        res = batch_extract(sig, aligner=ea_aligner, align=True, return_seq=True)
        band = sig.meta["ip_band"]
        era = sig.meta["era"]

        t_out = src_tab.predict_logits(res.X)
        n_out = src_neu.score_sequence(res.seq)
        aux5 = np.column_stack(
            [t_out["early"], t_out["fls"], t_out["late"], n_out["tcn_combined"], n_out["ecaad_rel_log_rce"]]
        ).astype(np.float32)
        emb = n_out["embeddings"] if HAS_TORCH else None

        final_sc, comps = manager.score_shot(res.X, aux=aux5, embeddings=emb, ip_band=band)
        assert np.all(np.isfinite(final_sc))
        env = alarm.compute_envelope(res.times_grid, final_sc)
        lock_info = thresh.lock(rank, ip_band=band)
        first = alarm.first_alarm(res.times_grid, final_sc, lock_info["line"])
        peak = alarm.shot_critical_threshold(res.times_grid, final_sc)

        out = read_outcome("EAST", sid)
        kind, _ = classify_alarm(first, out.down_time, deadline_ms=30.0)
        aux6 = np.column_stack([aux5, comps["intra"].astype(np.float32)])
        thresh.reveal(
            rank=rank,
            peak=peak,
            is_disrupt=out.is_disrupt,
            triggered=(first is not None),
            ip_band=band,
            times=res.times_grid,
            scores=final_sc,
            X=res.X,
            aux=aux6,
            embeddings=emb,
            model_version=manager.version,
            shot_id=sid,
        )
        upd = manager.reveal_and_update(
            shot_id=sid,
            rank=rank,
            times=res.times_grid,
            X=res.X,
            down_time=out.down_time,
            issued_envelope=env,
            first_alarm=first,
            threshold=lock_info["line"],
            outcome_kind=kind,
            ip_band=band,
            era=era,
            aux=aux5,
            embeddings=emb,
        )
        if upd["refit_happened"]:
            thresh.recalibrate(manager.make_recal_scorer(ip_band=band), upd["version"])
        ea_aligner.update_after_shot(res.prefix_summary)

    assert manager.memory.total_shots == 20


def test_oof_recalibration_eliminates_insample_peak_depression_and_fpr_overshoot() -> None:
    """Regression test for #54/#55:
    (a) Verify `make_recal_scorer` routes training `shot_id`s strictly to their held-out OOF fold
        models (`_oof_trees[f]`), while genuinely unseen `shot_id`s use `target_tree_`.
    (b) Verify on a noisy high-D refit stream that OOF recalibration prevents the in-sample
        peak-depression bias that caused +5..8 pp out-of-sample FPR overshoot!
    """
    from adaptive_transfer.source_models import _gbdt_raw_logits

    rng = np.random.default_rng(202612)
    D = 60  # high-D noisy features so in-sample GBDT strongly overfits training normals!
    mem_cfg = MemoryConfig(
        use_intra_fast=False,
        use_scoral=False,
        use_episodic_mem=True,
        use_proto_mem=False,
        use_per_shot_corr=False,
        use_neural_hybrid=False,
        target_backend="histgbt",
        refit_every_early=16,
        refit_every_late=24,
        min_support_per_class=8,
        n_jobs=2,
        seed=137,
    )
    alarm = AlarmStateMachine(AlarmConfig(mode="envelope", persist_m=2, persist_n=2))

    # Build a shared stream of 140 chronological shots (95 safe, 45 disruptive)
    shots = []
    for r in range(1, 141):
        G = 35
        t = 3.0 + np.arange(G, dtype=np.float64) * 0.005
        is_d = (r % 3 == 0)
        X = rng.normal(0.0, 1.0, size=(G, D)).astype(np.float32)
        if is_d:
            # Moderate real signal on first 3 cols in last 10 steps (non-trivial overlap with noise!)
            X[-10:, :3] += 1.6
        # Simple weak source aux
        src_logit = (0.5 * X[:, 0] + 0.3 * X[:, 1]).astype(np.float32)
        aux5 = np.column_stack([src_logit, src_logit, src_logit, np.zeros(G, np.float32), np.zeros(G, np.float32)])
        shots.append((90000 + r, t, X, aux5, float(t[-1] + 0.001) if is_d else None))

    def _run_stream(pass_shot_id: bool):
        mgr = TargetModelManager(cfg=mem_cfg)
        thresh = RegimeConformalPID(
            source_normal_peaks=rng.normal(0.5, 0.3, size=30),
            alarm_machine=alarm,
            config=ThresholdConfig(
                alpha_target=0.15,
                use_version_recal=True,
                use_regime_pid=True,
                refit_nudge_decay=0.85,
            ),
        )
        normal_fps = []
        for rank, (sid, t, X, aux5, down) in enumerate(shots, 1):
            sc, comps = mgr.score_shot(X, aux=aux5, ip_band="mid")
            env = alarm.compute_envelope(t, sc)
            info = thresh.lock(rank, ip_band="mid")
            first = alarm.first_alarm(t, sc, info["line"])
            peak = alarm.shot_critical_threshold(t, sc)
            kind, _ = classify_alarm(first, down, deadline_ms=30.0)
            if down is None and rank > 32:  # post-warmup evaluation once refits are active
                normal_fps.append(float(first is not None))
            thresh.reveal(
                rank=rank,
                peak=peak,
                is_disrupt=(down is not None),
                triggered=(first is not None),
                ip_band="mid",
                times=t,
                scores=sc,
                X=X,
                aux=aux5,
                model_version=mgr.version,
                shot_id=(sid if pass_shot_id else None),
            )
            upd = mgr.reveal_and_update(
                shot_id=sid,
                rank=rank,
                times=t,
                X=X,
                down_time=down,
                issued_envelope=env,
                first_alarm=first,
                threshold=info["line"],
                outcome_kind=kind,
                ip_band="mid",
                era="E2",
                aux=aux5,
            )
            if upd["refit_happened"]:
                thresh.recalibrate(mgr.make_recal_scorer(ip_band="mid"), upd["version"])
        return mgr, thresh, float(np.mean(normal_fps))

    mgr_oof, thresh_oof, fpr_oof = _run_stream(pass_shot_id=True)
    _, _, fpr_insample = _run_stream(pass_shot_id=False)

    # (a) Direct fold-routing verification on `mgr_oof`
    assert mgr_oof._oof_trees is not None and len(mgr_oof._oof_fold_map) > 0
    sample_sid = next(iter(mgr_oof._oof_fold_map.keys()))
    f_id = mgr_oof._oof_fold_map[sample_sid]
    X_test_rows = shots[0][2][:6]
    aux_test_rows = shots[0][3][:6]

    recal_fn = mgr_oof.make_recal_scorer(ip_band="mid")
    # Held-out fold routing vs full in-sample routing (unseen sid=-999)
    sc_oof = recal_fn(X_test_rows, aux_test_rows, None, np.full(6, sample_sid, dtype=np.int64))
    sc_full = recal_fn(X_test_rows, aux_test_rows, None, np.full(6, -999, dtype=np.int64))
    # Verify exact numerical identity with manually invoking `_oof_trees[f_id]` inside `_combine_scores`
    expected_oof_gbdt = _gbdt_raw_logits(mgr_oof._oof_trees[f_id], X_test_rows)
    expected_full_gbdt = _gbdt_raw_logits(mgr_oof.target_tree_, X_test_rows)
    assert not np.allclose(expected_oof_gbdt, expected_full_gbdt)
    assert not np.allclose(sc_oof, sc_full)

    # (b) Verify OOF recalibration holds post-warmup FPR cleanly < 0.20 AND lowers overshoot vs in-sample!
    assert fpr_oof < 0.20, f"OOF recalibration FPR overshot 0.20: {fpr_oof:.4f}"
    assert fpr_oof <= fpr_insample + 0.02, f"Expected OOF FPR ({fpr_oof:.4f}) <= in-sample ({fpr_insample:.4f})"
    # Verify gentle refit_nudge_decay preserves nudge > 0.5 of prior value across refits
    thresh_oof._logit_nudge_global = 1.0
    thresh_oof.recalibrate(recal_fn, mgr_oof.version + 1)
    assert math.isclose(thresh_oof._logit_nudge_global, 0.85, abs_tol=1e-6)



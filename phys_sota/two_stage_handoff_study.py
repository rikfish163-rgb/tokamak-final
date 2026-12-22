"""Phase B: Pure-EAST + Patched T6 PID & Two-Stage `#86873` Handoff Study.

Closes the operational Pure-EAST & dynamic-handoff research loop under strict zero-leakage
Phase-A1 protocol rigor:
  1. `Arm A_t6pid`: Full-capacity 15-block Pure-EAST (`D=68`, 0% fitted J-TEXT weights/scales/priors)
     with **Patched `T6_smooth_oof_logit_pid`** (resolving the historical `+inf` slew-clamp
     deadlock and controlling operational FPR shot-by-shot inside every block).
  2. `Arm H_1900_t6pid`: Pre-registered Two-Stage `#86873` (`rank 1900`, 1-based rank `1901`)
     hard handoff — uses the verified Transfer Mainline (`T`) untouched on `[0, 1900)`, then
     permanently drops 100% of fitted J-TEXT weights/scales/priors and runs Pure-EAST + fresh
     source-free Patched T6 PID on `[1900, 2593)`.
  3. `Arm H_1900_static`: Matched `#86873` ablation using static conformal block threshold `tau_k`.
  4. `Arm H_online_t6pid`: Strictly causal online self-triggering handoff (zero hardcoded `1900`) —
     triggers permanent J-TEXT drop on the next block strictly after 3 consecutive revealed past
     blocks (starting at `b_start >= 500`) where `Arm A_t6pid` surpasses `Arm T`.

Strict OOF & Protocol Guarantees (Codex 6.2sol P1-hardened):
  - Fold-isolated OOF preprocessing: each fold `f` fits its own `scales_f`, PLE stats, and weights
    strictly on `tr_f` (held-out `va_f` raw signals NEVER contribute to `scales_f` or PLE).
  - Full-shot OOF T6 calibration: Pass 1 (`d_warn=2` anchor) and Pass 2 (`evaluate_t6_state_machine`)
    run over the FULL held-out OOF score stream of each normal shot (preserving temporal context and
    continuous hysteresis state — zero cropped-segment distortion).
  - Fail-closed `verify_trace_full` across ALL 4 arms: H-arms splice verified Transfer prefix trace
    slices with Pure-EAST suffix trace slices and fail closed on any missing/mismatched rank.
  - Launch-time `phase_b_code_snapshot_sha256`, resolved execution device UUID, and pinned Transfer
    comparator provenance (`checkpoint_sha256`, `config_sha256`, `issued_sha256`, `scored_sha256`,
    `verify_trace_sha256`, optional Phase A gate verdict).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import argparse
import gzip
import json
import math
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from adaptive_transfer.data_io import get_east_era, load_east_splits, read_outcome
from adaptive_transfer.protocol_eval import classify_alarm, eligible_mask
from phys_sota.east_block_retrain_study import (
    PureEASTBlockProvider,
    _BlockShotRecord,
    _fit_ple_stats,
    _score_shot_ensemble,
    _train_single_view,
    build_block_schedule,
    build_east_step_targets,
)
from phys_sota.engine import _two_step_envelope, compute_pauc_shen
from phys_sota.phys_transformer_wm_v11 import (
    DEFAULT_V11_OUT_ROOT,
    PhysTTWMv11Config,
    _is_valid_e3_adv_time,
    build_v11_3horizon_step_targets,
)
from phys_sota.physics_features import (
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
    PhysicsSourceScales,
    get_tokamak_spec,
)
from phys_sota.run_wm_s2_study import (
    FORBIDDEN_ISSUED_KEYS,
    SENTINEL_SCORE,
    expected_verify_trace_ranks,
    file_sha256,
    save_json,
    verify_sealed_ledger_full,
    verify_trace_full,
)
from phys_sota.thresholds_multi import (
    NormalRecalRecord,
    T6SmoothOOFLogitPIDPolicy,
    ThresholdConfig,
    _robust_spread,
    _running_min_window,
    causal_ewma_1d,
    evaluate_t6_state_machine,
    make_threshold_policy,
    weighted_conformal_quantile,
)

PHASE_B_LABEL_MODES: tuple[str, ...] = (
    "E3_adv_safe50_buf20",
    "E3_hybrid",
    "E0_baseline_v11",
)

PHASE_B_SNAPSHOT_FILES: tuple[str, ...] = (
    "adaptive_transfer/data_io.py",
    "adaptive_transfer/decision_threshold.py",
    "adaptive_transfer/protocol_eval.py",
    "phys_sota/engine.py",
    "phys_sota/physics_features.py",
    "phys_sota/physics_theorems.py",
    "phys_sota/thresholds_multi.py",
    "phys_sota/run_wm_s2_study.py",
    "phys_sota/phys_transformer_wm.py",
    "phys_sota/phys_transformer_wm_v10.py",
    "phys_sota/phys_transformer_wm_v11.py",
    "phys_sota/east_block_retrain_study.py",
    "phys_sota/two_stage_handoff_study.py",
)


def compute_phase_b_code_snapshot_sha256() -> str:
    """Hash all Phase B execution source files at launch time."""
    h = sha256()
    for rel in PHASE_B_SNAPSHOT_FILES:
        p = _CODE_ROOT / rel
        h.update(rel.encode("utf-8") + b"\x00")
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase B snapshot file: {p}")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def collect_phase_b_env_manifest(
    exec_device: torch.device,
    *,
    deterministic_mode: bool = True,
) -> dict[str, Any]:
    """Capture launch-time code snapshot and resolved execution device provenance."""
    git_rev = "unknown"
    try:
        git_rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(_CODE_ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        git_rev = "unknown"

    is_cuda = exec_device.type == "cuda" and torch.cuda.is_available()
    dev_idx = torch.cuda.current_device() if (is_cuda and exec_device.index is None) else (int(exec_device.index) if exec_device.index is not None else 0)
    gpu_name = torch.cuda.get_device_name(dev_idx) if is_cuda else "cpu"
    gpu_uuid = ""
    driver_ver = ""
    if is_cuda:
        props = torch.cuda.get_device_properties(dev_idx)
        if getattr(props, "uuid", None) is not None:
            gpu_uuid = str(props.uuid)
        if gpu_uuid:
            try:
                q_id = gpu_uuid if gpu_uuid.startswith("GPU-") else f"GPU-{gpu_uuid}"
                out = subprocess.check_output(
                    ["nvidia-smi", "-i", q_id, "--query-gpu=uuid,driver_version", "--format=csv,noheader"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
                if lines:
                    parts = [p.strip() for p in lines[0].split(",")]
                    if len(parts) >= 2:
                        driver_ver = parts[1]
            except (OSError, subprocess.SubprocessError):
                driver_ver = ""

    return {
        "resolved_device": str(exec_device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "gpu_name": str(gpu_name),
        "gpu_uuid": str(gpu_uuid),
        "driver_version": str(driver_ver),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda or "") if is_cuda else "",
        "git_rev": str(git_rev),
        "phase_b_code_snapshot_sha256": compute_phase_b_code_snapshot_sha256(),
        "deterministic_mode": bool(deterministic_mode),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
    }


def build_phase_b_step_targets(
    times: np.ndarray,
    *,
    is_disrupt: bool,
    down_time: float | None,
    adv_time_ms: float | None,
    label_mode: str,
    pos_weight: float = 2.0,
    deadline_ms: float = 30.0,
    buffer_ms: float = 20.0,
    safe_min_adv_ms: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step targets for Pure-EAST Phase B (`E3_adv_safe50_buf20`, `E3_hybrid`, or `E0_baseline_v11`)."""
    if label_mode not in PHASE_B_LABEL_MODES:
        raise ValueError(f"Unknown label_mode={label_mode!r}; expected {PHASE_B_LABEL_MODES}")
    n = len(times)
    if n == 0 or not is_disrupt or down_time is None or not math.isfinite(float(down_time)):
        return build_east_step_targets(
            times,
            is_disrupt=is_disrupt,
            down_time=down_time,
            adv_time_ms=adv_time_ms,
            label_mode=("E0_baseline_v11" if label_mode == "E3_hybrid" else label_mode),
            pos_weight=pos_weight,
            deadline_ms=deadline_ms,
            buffer_ms=buffer_ms,
            safe_min_adv_ms=safe_min_adv_ms,
        )

    has_adv = _is_valid_e3_adv_time(adv_time_ms)
    if label_mode == "E3_hybrid":
        if not has_adv:
            v11_cfg = PhysTTWMv11Config(
                deadline_ms=float(deadline_ms),
                triview_step_pos_weight=float(pos_weight),
                v11_strict_deadline_mask=True,
            )
            idx, y_sub, w_sub = build_v11_3horizon_step_targets(
                times,
                is_disrupt=True,
                down_time=float(down_time),
                fls_onset_ms=None,
                cfg=v11_cfg,
            )
            y3 = np.zeros((n, 3), dtype=np.float32)
            w3 = np.zeros((n, 3), dtype=np.float32)
            rm = np.zeros(n, dtype=bool)
            if len(idx) > 0:
                y3[idx] = y_sub
                w3[idx] = w_sub
                rm[idx] = True
            return y3, w3, rm
        eff_adv = max(float(adv_time_ms), float(safe_min_adv_ms))  # type: ignore[arg-type]
        dt = float(down_time)
        lead_ms = (dt - np.asarray(times, dtype=np.float64)) * 1000.0
        elig = eligible_mask(times, dt, deadline_ms=deadline_ms)
        pos_m = elig & (lead_ms <= eff_adv + 1e-6)
        neg_m = lead_ms > (eff_adv + float(buffer_ms) + 1e-6)
        y1 = pos_m.astype(np.float32)
        w1 = np.where(pos_m, float(pos_weight), np.where(neg_m, 1.0, 0.0)).astype(np.float32)
        return np.stack([y1, y1, y1], axis=-1), np.stack([w1, w1, w1], axis=-1), pos_m

    if label_mode == "E3_adv_safe50_buf20" and has_adv and float(adv_time_ms) == 0.0:  # type: ignore[arg-type]
        return build_phase_b_step_targets(
            times,
            is_disrupt=is_disrupt,
            down_time=down_time,
            adv_time_ms=0.0,
            label_mode="E3_hybrid",
            pos_weight=pos_weight,
            deadline_ms=deadline_ms,
            buffer_ms=buffer_ms,
            safe_min_adv_ms=safe_min_adv_ms,
        )

    return build_east_step_targets(
        times,
        is_disrupt=is_disrupt,
        down_time=down_time,
        adv_time_ms=adv_time_ms,
        label_mode=label_mode,
        pos_weight=pos_weight,
        deadline_ms=deadline_ms,
        buffer_ms=buffer_ms,
        safe_min_adv_ms=safe_min_adv_ms,
    )


@dataclass
class _FoldModelBundle:
    """Self-contained fold bundle: `scales_f` and `nets` were BOTH fit strictly on `tr_f`."""

    fold_idx: int
    scales: PhysicsSourceScales
    scale_fp: str
    nets: list[nn.Module]


@dataclass
class _OOFNormalEntry:
    """Strictly held-out full-shot OOF normal record (scored by held-out fold bundle ONLY)."""

    shot_id: int
    rank_0based: int
    times: np.ndarray
    oof_logits: np.ndarray
    vde_power: np.ndarray
    coherence: np.ndarray
    env2_peak: float


def _fit_strict_fold_isolated_ensemble(
    *,
    tr_sids: Sequence[int],
    revealed_outcomes: dict[int, Any],
    prov: PureEASTBlockProvider,
    label_mode: str,
    deadline_ms: float,
    device: torch.device,
    n_folds: int = 3,
    n_epochs: int = 12,
    seed: int = 137,
) -> tuple[list[_FoldModelBundle], list[_OOFNormalEntry], str]:
    """Train 3-fold x 2-view Pure-EAST ensemble with STRICT fold-isolated preprocessing (`scales_f`).

    Held-out fold `va_f` shots NEVER enter `fit_block_scales`, PLE statistics, or gradient updates
    of fold `f`. Live inference averages each fold's prediction under its own `scales_f`, guaranteeing
    exact train/OOF/test preprocessing parity.
    """
    pos_idx = [i for i, sid in enumerate(tr_sids) if bool(revealed_outcomes[sid].is_disrupt)]
    neg_idx = [i for i, sid in enumerate(tr_sids) if not bool(revealed_outcomes[sid].is_disrupt)]
    fold_ids = np.zeros(len(tr_sids), dtype=np.int32)
    for k, i in enumerate(pos_idx):
        fold_ids[i] = k % n_folds
    for k, i in enumerate(neg_idx):
        fold_ids[i] = k % n_folds

    bundles: list[_FoldModelBundle] = []
    oof_normals: list[_OOFNormalEntry] = []

    def _build_rec(r_i: int, sid: int, sc: PhysicsSourceScales) -> _BlockShotRecord:
        feat, times, _ = prov.extract_feat(sid, sc)
        oc = revealed_outcomes[sid]
        dt = oc.down_time if oc.is_disrupt else None
        y3, w3, rmask = build_phase_b_step_targets(
            times,
            is_disrupt=bool(oc.is_disrupt),
            down_time=dt,
            adv_time_ms=oc.adv_time_ms,
            label_mode=label_mode,
            deadline_ms=deadline_ms,
        )
        return _BlockShotRecord(
            shot_id=sid,
            rank=r_i,
            feat=feat,
            times=times,
            is_disrupt=bool(oc.is_disrupt),
            down_time=dt,
            adv_time_ms=oc.adv_time_ms,
            y_3h=y3,
            w_3h=w3,
            rank_mask=rmask,
        )

    for f in range(n_folds):
        tr_idx = [i for i in range(len(tr_sids)) if fold_ids[i] != f]
        va_idx = [i for i in range(len(tr_sids)) if fold_ids[i] == f]
        if not tr_idx or not va_idx:
            continue
        # STRICT FOLD-ISOLATED SCALES: fit scales_f ONLY on tr_idx (zero va_idx leakage!)
        scales_f, fp_f = prov.fit_block_scales([tr_sids[i] for i in tr_idx])
        tr_recs = [_build_rec(i, tr_sids[i], scales_f) for i in tr_idx]
        va_recs = [_build_rec(i, tr_sids[i], scales_f) for i in va_idx]

        med, iqr, knots = _fit_ple_stats(tr_recs)
        fold_nets: list[nn.Module] = []
        for vi, vname in enumerate(("causal_tf", "east_group")):
            net = _train_single_view(
                vname,
                tr_recs,
                va_recs,
                med,
                iqr,
                knots,
                device=device,
                n_epochs=n_epochs,
                seed=seed + f * 31 + vi * 7,
            )
            fold_nets.append(net)

        bundles.append(_FoldModelBundle(fold_idx=f, scales=scales_f, scale_fp=fp_f, nets=fold_nets))

        # Strictly held-out FULL-SHOT OOF normal scoring under fold f's exact scales_f & fold_nets
        for r in va_recs:
            if r.is_disrupt or len(r.feat) == 0:
                continue
            oof_lg = _score_shot_ensemble(fold_nets, r.feat, device).astype(np.float64)
            vde = np.maximum(r.feat[:, IDX_FEAT_VDE_POWER], 0.0).astype(np.float32)
            coh = np.clip(np.abs(r.feat[:, IDX_FEAT_COHERENCE]), 0.0, 4.0).astype(np.float32)
            oof_normals.append(
                _OOFNormalEntry(
                    shot_id=int(r.shot_id),
                    rank_0based=int(r.rank),
                    times=r.times.copy(),
                    oof_logits=oof_lg,
                    vde_power=vde,
                    coherence=coh,
                    env2_peak=float(np.max(_two_step_envelope(oof_lg))),
                )
            )

    if not bundles:
        raise RuntimeError("No valid fold bundles trained in _fit_strict_fold_isolated_ensemble")
    # Sort OOF normals back into chronological revelation order
    oof_normals.sort(key=lambda e: e.rank_0based)
    combo_fp = sha256(",".join(b.scale_fp for b in bundles).encode("utf-8")).hexdigest()[:16]
    return bundles, oof_normals, combo_fp


def _score_shot_fold_bundles(
    bundles: Sequence[_FoldModelBundle],
    sid: int,
    prov: PureEASTBlockProvider,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score live test shot by averaging fold bundles under their exact respective `scales_f`."""
    logits_sum: np.ndarray | None = None
    times_ref: np.ndarray | None = None
    vde_acc: np.ndarray | None = None
    coh_acc: np.ndarray | None = None
    for b in bundles:
        feat, times, _ = prov.extract_feat(sid, b.scales)
        if len(feat) == 0:
            return (
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.float32),
            )
        lg = _score_shot_ensemble(b.nets, feat, device).astype(np.float64)
        vde = np.maximum(feat[:, IDX_FEAT_VDE_POWER], 0.0).astype(np.float32)
        coh = np.clip(np.abs(feat[:, IDX_FEAT_COHERENCE]), 0.0, 4.0).astype(np.float32)
        if logits_sum is None:
            logits_sum = lg.copy()
            times_ref = times.copy()
            vde_acc = vde.copy()
            coh_acc = coh.copy()
        else:
            if len(lg) != len(logits_sum):
                raise RuntimeError(f"Fold time-grid length mismatch at shot={sid}: {len(lg)} vs {len(logits_sum)}")
            logits_sum += lg
            assert vde_acc is not None and coh_acc is not None
            vde_acc += vde
            coh_acc += coh
    inv = 1.0 / float(len(bundles))
    assert logits_sum is not None and times_ref is not None and vde_acc is not None and coh_acc is not None
    return logits_sum * inv, times_ref, (vde_acc * inv).astype(np.float32), (coh_acc * inv).astype(np.float32)


class SourceFreeBlockT6Controller:
    """Patched `T6_smooth_oof_logit_pid` calibrated on FULL-SHOT strictly held-out Pure-EAST OOF normals.

    - Zero fitted J-TEXT peaks (`source_prior_weight=0.0`); explicitly zeroes out fallback synthetic
      source peaks once Pure-EAST OOF normals populate `_normals`.
    - Pass 1 & Pass 2 evaluate T6's exact state machine over each normal shot's FULL held-out OOF
      logit stream (preserving full temporal context and continuous hysteresis state — zero
      cropped-segment truncation!).
    - Preserves causal live operational PID state (`_recent_fps`, `_t6_i_global`, `_t6_last_e_global`,
      `_last_rank`) across consecutive blocks and handles empty shots cleanly without stale diagnostics.
    """

    def __init__(
        self,
        *,
        alpha_target: float = 0.158,
        alpha_ceiling: float = 0.182,
    ) -> None:
        self.tcfg = ThresholdConfig(
            alpha_target=float(alpha_target),
            alpha_ceiling=float(alpha_ceiling),
            source_prior_weight=0.0,
            use_regime_bands=False,
            ewma_tau_ms=0.0,
        )
        pol = make_threshold_policy(
            "T6_smooth_oof_logit_pid",
            self.tcfg,
            source_peaks=np.empty(0, dtype=np.float64),
            device_spec=get_tokamak_spec("EAST"),
        )
        assert isinstance(pol, T6SmoothOOFLogitPIDPolicy)
        self.policy: T6SmoothOOFLogitPIDPolicy = pol
        self.iqr_oof: float = 1.0

    def sync_block_oof_full_shot(
        self,
        *,
        oof_normals: Sequence[_OOFNormalEntry],
        version: int,
    ) -> int:
        """2-pass FULL-SHOT OOF T6 calibration (zero segment truncation, zero J-TEXT prior)."""
        max_n = int(self.tcfg.max_recal_normals)
        recent = [e for e in oof_normals if len(e.oof_logits) > 0][-max_n:]
        if not recent:
            raise RuntimeError(f"Cannot calibrate source-free T6 at version={version} with zero OOF normals")

        # Pass 1: anchor tau_new & sigma_new on FULL-SHOT d_warn-step running-min envelope
        d_warn = max(1, int(self.tcfg.t6_d_warn))
        pass1_peaks: list[float] = []
        for e in recent:
            q_s = causal_ewma_1d(e.times, e.oof_logits, self.tcfg.t6_ewma_tau_ms)
            p1 = float(np.max(_running_min_window(q_s, d_warn)))
            if math.isfinite(p1) and p1 > SENTINEL_SCORE + 1.0:
                pass1_peaks.append(p1)
        if not pass1_peaks:
            raise RuntimeError(f"All Pass-1 OOF normal peaks were non-finite at version={version}")

        p1_arr = np.asarray(pass1_peaks, dtype=np.float64)
        sigma_new = _robust_spread(p1_arr, floor=self.tcfg.sigma_floor)
        tau_new, _ = weighted_conformal_quantile(
            p1_arr, np.ones(len(p1_arr), dtype=np.float64), self.tcfg.alpha_target
        )
        if len(p1_arr) >= 4:
            q75, q25 = np.percentile(p1_arr, [75, 25])
            self.iqr_oof = max(0.50, float(q75 - q25) / 1.349)
        else:
            self.iqr_oof = max(0.50, float(sigma_new))

        # Pass 2: FULL-SHOT T6 state-machine composite peak (exact parity with live `score_shot`!)
        rebuilt: list[NormalRecalRecord] = []
        for e in recent:
            q_s = causal_ewma_1d(e.times, e.oof_logits, self.tcfg.t6_ewma_tau_ms)
            _, _, margin, _ = evaluate_t6_state_machine(
                e.times,
                q_s,
                e.vde_power,
                e.coherence,
                tau_warn=tau_new,
                sigma_ref=sigma_new,
                cfg=self.tcfg,
            )
            full_peak = float(np.max(margin))
            rebuilt.append(
                NormalRecalRecord(
                    rank=int(e.rank_0based) + 1,
                    shot_id=int(e.shot_id),
                    ip_band="unknown",
                    peak=full_peak,
                    model_version=int(version),
                    X_concat=None,
                    vde_concat=None,
                    coh_concat=None,
                    seg_times=None,
                    seg_slices=None,
                )
            )

        self.policy.current_version = int(version)
        self.policy._sigma_src = float(sigma_new)
        self.policy._normals = rebuilt
        self.policy._band_normals = {"unknown": list(rebuilt)}
        self.policy._allow_unrestricted_next_thr = True
        return len(rebuilt)

    def lock_and_score(
        self,
        *,
        rank_1based: int,
        logits: np.ndarray,
        vde_power: np.ndarray,
        coherence: np.ndarray,
        times: np.ndarray,
    ) -> tuple[float, float, float, float | None, int | None, float, str, np.ndarray]:
        lock_info = self.policy.lock(int(rank_1based), ip_band="unknown")
        tau_warn = float(lock_info.get("tau_warn", lock_info.get("line", float("inf"))))
        tau_watch = float(lock_info.get("tau_watch", tau_warn))
        tau_crit = float(lock_info.get("tau_crit", tau_warn + 1.0))
        if not math.isfinite(tau_warn):
            raise RuntimeError(
                f"Patched T6 PID produced non-finite tau_warn={tau_warn} at rank={rank_1based} "
                f"(n_normals={len(self.policy._normals)})"
            )
        if len(logits) == 0 or len(times) == 0:
            # Explicit empty-shot hygiene: never read stale diagnostics from previous shot
            return tau_warn, tau_watch, tau_crit, None, None, SENTINEL_SCORE, "none", np.empty(0, dtype=np.float64)

        tres = self.policy.score_shot(
            logits,
            times,
            vde_power=vde_power,
            coherence=coherence,
            ip_band="unknown",
            start_time=float(times[0]),
        )
        branch = str(self.policy.last_diagnostics.get("trigger_branch", "none"))
        margin_series = np.asarray(self.policy.last_margin_series, dtype=np.float64).copy()
        return (
            tau_warn,
            tau_watch,
            tau_crit,
            (None if tres.alarm_time is None else float(tres.alarm_time)),
            (None if tres.alarm_idx is None else int(tres.alarm_idx)),
            float(tres.peak_margin),
            branch,
            margin_series,
        )

    def reveal(
        self,
        *,
        rank_1based: int,
        shot_id: int,
        is_disrupt: bool,
        peak_margin: float,
        triggered: bool,
        n_steps: int,
        alarm_idx: int | None,
        version: int,
    ) -> None:
        if n_steps <= 0 or (not math.isfinite(peak_margin)) or peak_margin <= SENTINEL_SCORE + 1.0:
            # Empty shot: advance rank cleanly without polluting PID normal buffer with sentinel peak
            self.policy.reveal_and_update(
                is_disrupt=True,
                peak_margin=0.0,
                triggered=False,
                ip_band="unknown",
                rank=int(rank_1based),
            )
            return
        self.policy.reveal_and_update(
            is_disrupt=bool(is_disrupt),
            peak_margin=float(peak_margin),
            triggered=bool(triggered),
            ip_band="unknown",
            rank=int(rank_1based),
            shot_id=int(shot_id),
            times=None,
            scores=None,
            X=None,
            vde_power=None,
            coherence=None,
            alarm_idx=alarm_idx,
            model_version=int(version),
        )


def _summarize_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute pinned operational & ranking metrics using `compute_pauc_shen`."""
    if not rows:
        return {"n_shots": 0}
    y = np.array([bool(r["is_disrupt"]) for r in rows], dtype=bool)
    n_d = int(np.sum(y))
    n_n = int(np.sum(~y))
    tp = sum(1 for r in rows if bool(r["is_disrupt"]) and str(r.get("outcome_kind")) in ("Near", "Early"))
    near = sum(1 for r in rows if bool(r["is_disrupt"]) and str(r.get("outcome_kind")) == "Near")
    fp = sum(1 for r in rows if (not bool(r["is_disrupt"])) and str(r.get("outcome_kind")) == "FP")
    optpr = float(tp / max(1, n_d))
    neartpr = float(near / max(1, n_d))
    fpr_op = float(fp / max(1, n_n))
    prec = float(tp / max(1, tp + fp))
    f1 = float(2.0 * prec * optpr / max(1e-12, prec + optpr))
    n_pure_east = sum(1 for r in rows if str(r.get("source_arm", "")).startswith("pure_east"))

    by_era_n: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if not bool(r["is_disrupt"]):
            era = str(r.get("era") or get_east_era(int(r["shot"])))
            by_era_n.setdefault(era, []).append(r)
    era_fprs = [
        sum(1 for r in erows if str(r.get("outcome_kind")) == "FP") / len(erows)
        for erows in by_era_n.values()
        if len(erows) >= 20
    ]
    max_era_fpr = float(max(era_fprs)) if era_fprs else None

    out: dict[str, Any] = {
        "n_shots": len(rows),
        "n_d": n_d,
        "n_n": n_n,
        "pure_east_fraction": float(n_pure_east / len(rows)),
        "operational_tpr": optpr,
        "near_tpr": neartpr,
        "fpr": fpr_op,
        "timely_f1": f1,
        "max_era_fpr_n20": max_era_fpr,
    }
    for prefix, key in (("raw", "timely_peak"), ("rank", "rank_timely_peak")):
        s = np.array([float(r.get(key, SENTINEL_SCORE)) for r in rows], dtype=np.float64)
        if n_d > 0 and n_n > 0:
            auc = float(roc_auc_score(y, s))
            p10 = compute_pauc_shen(y, s, max_fpr=0.10)
            fpr_c, tpr_c, _ = roc_curve(y, s)
            out[f"{prefix}_auroc"] = auc
            out[f"{prefix}_pauc10_shen"] = p10
            out[f"{prefix}_tpr1"] = float(np.interp(0.01, fpr_c, tpr_c))
            out[f"{prefix}_tpr5"] = float(np.interp(0.05, fpr_c, tpr_c))
            out[f"{prefix}_tpr10"] = float(np.interp(0.10, fpr_c, tpr_c))
        else:
            out[f"{prefix}_auroc"] = None
            out[f"{prefix}_pauc10_shen"] = None
    return out


def _paired_bootstrap_delta_pauc10(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    *,
    score_key: str = "rank_timely_peak",
    n_boot: int = 4000,
    seed: int = 137,
) -> dict[str, float | None]:
    if len(rows_a) != len(rows_b) or len(rows_a) == 0:
        return {"delta": None, "ci_lo": None, "ci_hi": None}
    y = np.array([bool(r["is_disrupt"]) for r in rows_a], dtype=bool)
    sa = np.array([float(r[score_key]) for r in rows_a], dtype=np.float64)
    sb = np.array([float(r[score_key]) for r in rows_b], dtype=np.float64)
    pos_i = np.flatnonzero(y)
    neg_i = np.flatnonzero(~y)
    if len(pos_i) < 2 or len(neg_i) < 2:
        return {"delta": None, "ci_lo": None, "ci_hi": None}
    pa = compute_pauc_shen(y, sa, max_fpr=0.10)
    pb = compute_pauc_shen(y, sb, max_fpr=0.10)
    if pa is None or pb is None:
        return {"delta": None, "ci_lo": None, "ci_hi": None}
    rng = np.random.default_rng(int(seed))
    deltas = np.empty(int(n_boot), dtype=np.float64)
    yy = np.concatenate([np.ones(len(pos_i), dtype=bool), np.zeros(len(neg_i), dtype=bool)])
    for bi in range(int(n_boot)):
        pi = rng.choice(pos_i, size=len(pos_i), replace=True)
        ni = rng.choice(neg_i, size=len(neg_i), replace=True)
        idx = np.concatenate([pi, ni])
        da = compute_pauc_shen(yy, sa[idx], max_fpr=0.10)
        db = compute_pauc_shen(yy, sb[idx], max_fpr=0.10)
        deltas[bi] = 0.0 if (da is None or db is None) else (db - da)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"delta": float(pb - pa), "ci_lo": float(lo), "ci_hi": float(hi)}


def check_block_qualifying_win(
    blk_a: dict[str, Any],
    blk_t: dict[str, Any],
    *,
    min_d: int = 20,
    min_n: int = 40,
    fpr_ceiling: float = 0.182,
) -> bool:
    """Strictly causal block-level crossover check (evaluated ONLY on already-revealed blocks)."""
    if int(blk_a.get("n_d", 0)) < min_d or int(blk_a.get("n_n", 0)) < min_n:
        return False
    if blk_a.get("rank_auroc") is None or blk_t.get("rank_auroc") is None:
        return False
    if blk_a.get("rank_pauc10_shen") is None or blk_t.get("rank_pauc10_shen") is None:
        return False
    return bool(
        float(blk_a["operational_tpr"]) >= float(blk_t["operational_tpr"]) - 0.005
        and float(blk_a["rank_auroc"]) > float(blk_t["rank_auroc"])
        and float(blk_a["rank_pauc10_shen"]) > float(blk_t["rank_pauc10_shen"])
        and float(blk_a["fpr"]) <= max(float(fpr_ceiling), float(blk_t["fpr"]) + 0.01)
    )


def _load_verified_transfer_trace_map(
    trace_path: Path,
    iss_path: Path,
    sco_path: Path,
    *,
    expected_sha256: str,
    expected_total_shots: int,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Verify Transfer Mainline's `<split>_verify_trace.npz` and index arrays by 1-based rank."""
    verify_trace_full(
        trace_path,
        iss_path,
        sco_path,
        expected_sha256=expected_sha256,
        expected_total_shots=expected_total_shots,
    )
    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    with np.load(trace_path, allow_pickle=False) as z:
        ranks = z["ranks"].astype(np.int64)
        offs = z["offsets"].astype(np.int64)
        t_all = z["t_grid"].astype(np.float64)
        tot_all = z["total_logit"].astype(np.float64)
        rk_all = z["rank_logit"].astype(np.float64)
        for i, r_val in enumerate(ranks.tolist()):
            lo, hi = int(offs[i]), int(offs[i + 1])
            out[int(r_val)] = (t_all[lo:hi].copy(), tot_all[lo:hi].copy(), rk_all[lo:hi].copy())
    return out


class _ArmLedgerWriter:
    """Fail-closed per-shot pre-reveal `mtime=0` gzip + `fsync` ledger & verify_trace writer."""

    def __init__(self, out_dir: Path, split_name: str, total_shots: int) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.split_name = split_name
        self.total_shots = int(total_shots)
        self.iss_path = self.out_dir / f"{split_name}_issued.jsonl.gz"
        self.sco_path = self.out_dir / f"{split_name}_scored.jsonl.gz"
        self.trace_path = self.out_dir / f"{split_name}_verify_trace.npz"
        self._stack = ExitStack()
        self._f_iss = self._stack.enter_context(self.iss_path.open("wb"))
        self._f_sco = self._stack.enter_context(self.sco_path.open("wb"))
        self.committed_rank = 0
        self.committed_count = 0
        self.issued_rows: list[dict[str, Any]] = []
        self.scored_rows: list[dict[str, Any]] = []
        self._trace_ranks_set = set(expected_verify_trace_ranks(self.total_shots))
        self._trace_recs: list[dict[str, Any]] = []

    def commit_pre_reveal(
        self,
        issued_rec: dict[str, Any],
        *,
        t_grid: np.ndarray | None = None,
        total_logit: np.ndarray | None = None,
        rank_logit: np.ndarray | None = None,
    ) -> str:
        bad_keys = FORBIDDEN_ISSUED_KEYS.intersection(issued_rec.keys())
        if bad_keys:
            raise AssertionError(f"Forbidden keys in issued receipt: {sorted(bad_keys)}")
        rank = int(issued_rec["rank"])
        if rank != self.committed_rank + 1:
            raise RuntimeError(f"Non-sequential issued rank {rank} after {self.committed_rank}")
        line_i = json.dumps(issued_rec, allow_nan=False, separators=(",", ":"))
        digest = sha256(line_i.encode("utf-8")).hexdigest()
        self._f_iss.write(gzip.compress((line_i + "\n").encode("utf-8"), compresslevel=1, mtime=0))
        self._f_iss.flush()
        os.fsync(self._f_iss.fileno())
        self.committed_rank = rank
        self.committed_count += 1
        self.issued_rows.append(issued_rec)

        if rank in self._trace_ranks_set:
            if t_grid is None or total_logit is None or rank_logit is None:
                raise RuntimeError(f"Missing required verify_trace arrays for sampled rank={rank} in {self.out_dir.name}")
            self._trace_recs.append(
                {
                    "rank": rank,
                    "shot": int(issued_rec["shot"]),
                    "t_grid": np.asarray(t_grid, dtype=np.float64).copy(),
                    "total_logit": np.asarray(total_logit, dtype=np.float64).copy(),
                    "rank_logit": np.asarray(rank_logit, dtype=np.float64).copy(),
                }
            )
        return digest

    def commit_post_reveal(self, scored_rec: dict[str, Any], pre_reveal_digest: str) -> None:
        rank = int(scored_rec["rank"])
        if rank != self.committed_rank:
            raise RuntimeError(f"Scored rank {rank} != committed issued rank {self.committed_rank}")
        rec = dict(scored_rec)
        rec["pre_reveal_sha256"] = pre_reveal_digest
        line_s = json.dumps(rec, allow_nan=False, separators=(",", ":"))
        self._f_sco.write(gzip.compress((line_s + "\n").encode("utf-8"), compresslevel=1, mtime=0))
        self._f_sco.flush()
        os.fsync(self._f_sco.fileno())
        self.scored_rows.append(rec)

    def close_and_verify(self) -> dict[str, Any]:
        """Fail-closed close, ledger SHA-256 verification, and full verify_trace validation."""
        self._stack.close()
        if self.committed_count != self.total_shots or self.committed_rank != self.total_shots:
            raise RuntimeError(
                f"{self.out_dir.name}: incomplete commit count {self.committed_count}/{self.total_shots}"
            )
        ledger_audit = verify_sealed_ledger_full(self.iss_path, self.sco_path)
        if not ledger_audit["verified"] or int(ledger_audit["n_shots"]) != self.total_shots:
            raise RuntimeError(f"{self.out_dir.name}: ledger verification failed: {ledger_audit}")

        vt_n = len(self._trace_recs)
        if vt_n != len(self._trace_ranks_set):
            raise RuntimeError(
                f"{self.out_dir.name}: incomplete verify_trace coverage {vt_n}/{len(self._trace_ranks_set)}"
            )
        ranks = np.array([r["rank"] for r in self._trace_recs], dtype=np.int64)
        shots = np.array([r["shot"] for r in self._trace_recs], dtype=np.int64)
        offs = np.zeros(vt_n + 1, dtype=np.int64)
        for i, rec in enumerate(self._trace_recs):
            offs[i + 1] = offs[i] + len(rec["t_grid"])
        t_all = np.concatenate([r["t_grid"] for r in self._trace_recs]) if offs[-1] > 0 else np.empty(0, dtype=np.float64)
        tot_all = np.concatenate([r["total_logit"] for r in self._trace_recs]) if offs[-1] > 0 else np.empty(0, dtype=np.float64)
        rk_all = np.concatenate([r["rank_logit"] for r in self._trace_recs]) if offs[-1] > 0 else np.empty(0, dtype=np.float64)
        np.savez_compressed(
            self.trace_path,
            ranks=ranks,
            shot_ids=shots,
            offsets=offs,
            t_grid=t_all,
            total_logit=tot_all,
            rank_logit=rk_all,
        )
        vt_sha = file_sha256(self.trace_path)
        vt_res = verify_trace_full(
            self.trace_path,
            self.iss_path,
            self.sco_path,
            expected_sha256=vt_sha,
            expected_total_shots=self.total_shots,
        )
        if not vt_res["verified"]:
            raise RuntimeError(f"{self.out_dir.name}: verify_trace_full failed: {vt_res}")
        return {
            "ledger_verified": True,
            "n_shots": int(ledger_audit["n_shots"]),
            "issued_sha256": str(ledger_audit["issued_sha256"]),
            "scored_sha256": str(ledger_audit["scored_sha256"]),
            "receipts_committed_pre_reveal": True,
            "receipts_committed_count": int(self.committed_count),
            "verify_trace_n_shots": int(vt_n),
            "verify_trace_sha256": vt_sha,
            "verify_trace_verified": True,
        }


def run_phase_b_handoff_study(
    *,
    transfer_run_dir: Path,
    phase_a_gate_json: Path | None = None,
    label_mode: str = "E3_adv_safe50_buf20",
    handoff_rank: int = 1900,
    online_min_start_rank: int = 500,
    cohort: str = "s2",
    stride: int = 5,
    t0: int = 100,
    early_step: int = 100,
    early_end: int = 500,
    late_step: int = 200,
    n_folds: int = 3,
    n_epochs: int = 12,
    alpha_target: float = 0.158,
    alpha_ceiling: float = 0.182,
    deadline_ms: float = 30.0,
    near_upper_ms: float = 3000.0,
    seed: int = 137,
    device: str = "cuda",
    deterministic: bool = True,
    out_dir: Path | None = None,
    max_shots: int | None = None,
    handoff_only: bool = False,
) -> dict[str, Any]:
    """Run Phase B Pure-EAST + Patched T6 PID & Two-Stage `#86873` Handoff study."""
    t_wall0 = time.perf_counter()
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    # Capture launch-time Phase B code snapshot & resolved device BEFORE running any shot
    env_manifest = collect_phase_b_env_manifest(dev, deterministic_mode=bool(torch.are_deterministic_algorithms_enabled()))

    split_name = "S2_ext2593" if cohort == "s2" else "balanced360"
    roster = [int(s) for s in load_east_splits()[split_name]]
    if max_shots is not None and int(max_shots) > 0:
        roster = roster[: int(max_shots)]
    n_total = len(roster)

    blocks = build_block_schedule(
        n_total,
        t0=int(t0),
        early_step=int(early_step),
        early_end=int(early_end),
        late_step=int(late_step),
    )
    valid_boundaries = {b_start for b_start, _ in blocks}
    if handoff_rank < n_total and int(handoff_rank) not in valid_boundaries:
        raise ValueError(
            f"handoff_rank={handoff_rank} must align with an exact block boundary in {sorted(valid_boundaries)}"
        )

    # Verify & pin Transfer Mainline (`T`) provenance + verify_trace BEFORE stream starts
    t_dir = Path(transfer_run_dir).resolve()
    t_metrics_p = t_dir / "metrics.json"
    if not t_metrics_p.exists():
        raise FileNotFoundError(f"Missing metrics.json in transfer_run_dir: {t_dir}")
    t_meta = json.loads(t_metrics_p.read_text(encoding="utf-8"))
    t_rt = t_meta.get("runtime") or {}
    t_iss_p = t_dir / f"{split_name}_issued.jsonl.gz"
    t_sco_p = t_dir / f"{split_name}_scored.jsonl.gz"
    t_trace_p = t_dir / f"{split_name}_verify_trace.npz"
    t_ledger_audit = verify_sealed_ledger_full(t_iss_p, t_sco_p)
    saved_la = t_meta.get("ledger_audit") or {}
    if saved_la.get("issued_sha256") and str(saved_la["issued_sha256"]) != str(t_ledger_audit["issued_sha256"]):
        raise ValueError(
            f"Transfer issued_sha256 mismatch vs metrics.json: "
            f"{t_ledger_audit['issued_sha256']} != {saved_la['issued_sha256']}"
        )
    if saved_la.get("scored_sha256") and str(saved_la["scored_sha256"]) != str(t_ledger_audit["scored_sha256"]):
        raise ValueError(
            f"Transfer scored_sha256 mismatch vs metrics.json: "
            f"{t_ledger_audit['scored_sha256']} != {saved_la['scored_sha256']}"
        )
    t_vt_sha = str(t_rt.get("verify_trace_sha256") or "")
    if len(t_vt_sha) != 64:
        raise ValueError(f"Transfer run {t_dir} missing valid 64-hex verify_trace_sha256 (run Phase A first)")
    t_trace_map = _load_verified_transfer_trace_map(
        t_trace_p,
        t_iss_p,
        t_sco_p,
        expected_sha256=t_vt_sha,
        expected_total_shots=int(t_ledger_audit["n_shots"]),
    )
    req_prefix_ranks = [r for r in expected_verify_trace_ranks(n_total) if r <= int(handoff_rank)]
    missing_prefix_ranks = [r for r in req_prefix_ranks if r not in t_trace_map]
    if missing_prefix_ranks:
        raise ValueError(
            f"Transfer verify_trace lacks sampled prefix ranks required for n_total={n_total}: "
            f"{missing_prefix_ranks[:10]} (avoid --max-shots in 71..80 against a >80-shot ledger)"
        )

    gate_provenance: dict[str, Any] | None = None
    if phase_a_gate_json is not None:
        gp = Path(phase_a_gate_json).resolve()
        gdata = json.loads(gp.read_text(encoding="utf-8"))
        promote_v6 = bool(gdata.get("promote_v6", False))
        expected_winner_preset = "v11_v6_e3_hybrid" if promote_v6 else "v11_fix3_tail_rank"
        winner_key = "v6" if promote_v6 else "v5"
        actual_preset = str(t_meta.get("v11_preset", ""))
        if actual_preset != expected_winner_preset:
            raise ValueError(
                f"Transfer comparator preset {actual_preset!r} violates Phase A gate verdict "
                f"{gdata.get('verdict')!r} (expected {expected_winner_preset!r})"
            )
        t_seed_str = str(int((t_meta.get("config") or {}).get("seed", -1)))
        pair_group = (gdata.get("s2_pairs") if cohort == "s2" else gdata.get("dev_pairs")) or {}
        if t_seed_str not in pair_group or winner_key not in pair_group[t_seed_str]:
            raise ValueError(f"Phase A gate missing entry for cohort={cohort} seed={t_seed_str} arm={winner_key}")
        gate_entry = pair_group[t_seed_str][winner_key]
        if str(gate_entry.get("config_sha256", "")) != str(t_meta.get("config_sha256", "")):
            raise ValueError("Transfer comparator config_sha256 does not match Phase A gate winner entry")
        if str(gate_entry.get("checkpoint_sha256", "")) != str(t_meta.get("checkpoint_sha256", "")):
            raise ValueError("Transfer comparator checkpoint_sha256 does not match Phase A gate winner entry")
        gate_provenance = {
            "path": str(gp),
            "sha256": file_sha256(gp),
            "verdict": gdata.get("verdict"),
            "promote_v6": promote_v6,
            "expected_winner_preset": expected_winner_preset,
        }

    transfer_provenance = {
        "run_dir": str(t_dir),
        "v11_preset": str(t_meta.get("v11_preset", "")),
        "seed": int((t_meta.get("config") or {}).get("seed", -1)),
        "config_sha256": str(t_meta.get("config_sha256", "")),
        "checkpoint_sha256": str(t_meta.get("checkpoint_sha256", "")),
        "issued_sha256": str(t_ledger_audit["issued_sha256"]),
        "scored_sha256": str(t_ledger_audit["scored_sha256"]),
        "verify_trace_sha256": t_vt_sha,
        "phase_a_gate": gate_provenance,
    }

    if out_dir is None:
        out_dir = DEFAULT_V11_OUT_ROOT / f"phase_b_handoff_{label_mode}_h{handoff_rank}_seed{seed}"
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    prov = PureEASTBlockProvider(stride=int(stride))

    arm_a = _ArmLedgerWriter(out_dir / "arm_A_pure_east_t6pid", split_name, n_total)
    arm_h1900 = _ArmLedgerWriter(out_dir / "arm_H_1900_t6pid", split_name, n_total)
    arm_h1900_st = _ArmLedgerWriter(out_dir / "arm_H_1900_static", split_name, n_total)
    arm_honline = _ArmLedgerWriter(out_dir / "arm_H_online_t6pid", split_name, n_total)

    ctrl_a = SourceFreeBlockT6Controller(alpha_target=alpha_target, alpha_ceiling=alpha_ceiling)
    ctrl_h1900 = SourceFreeBlockT6Controller(alpha_target=alpha_target, alpha_ceiling=alpha_ceiling)
    ctrl_honline = SourceFreeBlockT6Controller(alpha_target=alpha_target, alpha_ceiling=alpha_ceiling)

    revealed_outcomes: dict[int, Any] = {}
    t_sco_revealed: list[dict[str, Any]] = []
    block_reports: list[dict[str, Any]] = []
    online_win_streak = 0
    online_handoff_rank: int | None = None
    online_handoff_shot: int | None = None

    print(
        f"=== Phase B Handoff Study | label={label_mode} cohort={split_name} (n={n_total}) "
        f"handoff_rank={handoff_rank} blocks={len(blocks)} handoff_only={handoff_only} "
        f"det={deterministic} device={dev} ===",
        flush=True,
    )

    with (
        gzip.open(t_iss_p, "rt", encoding="utf-8") as f_t_iss,
        gzip.open(t_sco_p, "rt", encoding="utf-8") as f_t_sco,
    ):
        def _next_t_issued(expected_rank: int, expected_shot: int) -> dict[str, Any]:
            raw = f_t_iss.readline()
            if not raw:
                raise RuntimeError(f"Transfer issued ledger ended early before rank={expected_rank}")
            rec = json.loads(raw)
            if int(rec["rank"]) != expected_rank or int(rec["shot"]) != expected_shot:
                raise ValueError(
                    f"Transfer issued roster mismatch at rank={expected_rank}: "
                    f"got rank={rec.get('rank')} shot={rec.get('shot')} vs expected shot={expected_shot}"
                )
            return rec

        def _next_t_scored_verified(expected_rank: int, expected_shot: int, revealed_out: Any) -> dict[str, Any]:
            """Read Transfer scored row strictly AFTER reveal and verify outcome parity on EVERY shot."""
            raw = f_t_sco.readline()
            if not raw:
                raise RuntimeError(f"Transfer scored ledger ended early before rank={expected_rank}")
            rec = json.loads(raw)
            if int(rec["rank"]) != expected_rank or int(rec["shot"]) != expected_shot:
                raise ValueError(
                    f"Transfer scored roster mismatch at rank={expected_rank}: "
                    f"got rank={rec.get('rank')} shot={rec.get('shot')} vs expected shot={expected_shot}"
                )
            if bool(rec["is_disrupt"]) != bool(revealed_out.is_disrupt):
                raise RuntimeError(
                    f"Transfer comparator outcome mismatch at shot={expected_shot} rank={expected_rank}: "
                    f"transfer is_disrupt={rec['is_disrupt']} vs authoritative={revealed_out.is_disrupt}"
                )
            dt_auth = revealed_out.down_time if revealed_out.is_disrupt else None
            dt_rec = rec.get("down_time")
            if (dt_auth is None) != (dt_rec is None) or (
                dt_auth is not None and abs(float(dt_auth) - float(dt_rec)) > 1e-6
            ):
                raise RuntimeError(
                    f"Transfer comparator down_time mismatch at shot={expected_shot}: {dt_rec} vs {dt_auth}"
                )
            t_sco_revealed.append(rec)
            return rec

        def _commit_transfer_pre(writer: _ArmLedgerWriter, t_iss_row: dict[str, Any], arm_tag: str) -> str:
            rank_1 = int(t_iss_row["rank"])
            ri = dict(t_iss_row)
            ri["source_arm"] = "transfer_mainline"
            ri["handoff_arm"] = arm_tag
            tr_tuple = t_trace_map.get(rank_1)
            if tr_tuple is not None:
                return writer.commit_pre_reveal(ri, t_grid=tr_tuple[0], total_logit=tr_tuple[1], rank_logit=tr_tuple[2])
            return writer.commit_pre_reveal(ri)

        def _commit_transfer_post(writer: _ArmLedgerWriter, t_sco_row: dict[str, Any], arm_tag: str, pre_dig: str) -> None:
            rs = dict(t_sco_row)
            rs["source_arm"] = "transfer_mainline"
            rs["handoff_arm"] = arm_tag
            writer.commit_post_reveal(rs, pre_dig)

        # Phase 0: Cold-start [0, min(t0, n_total)) — strict pre-reveal commit -> reveal -> post-reveal commit
        n_cold = min(int(t0), n_total)
        for idx0 in range(n_cold):
            rank_1 = idx0 + 1
            sid = roster[idx0]
            prov.get_raw(sid)
            t_iss_row = _next_t_issued(rank_1, sid)
            zero_arr = np.empty(0, dtype=np.float64)
            z_hash = sha256(zero_arr.tobytes()).hexdigest()[:16]
            iss_cold = {
                "rank": rank_1,
                "shot": sid,
                "is_warmup": True,
                "block_idx": -1,
                "train_n": 0,
                "scale_fp": "cold_start",
                "alarm_time": None,
                "alarm_idx": None,
                "threshold": None,
                "iqr_oof": None,
                "model_version": 0,
                "n_grid_steps": 0,
                "scores_sha256": z_hash,
                "rank_scores_sha256": z_hash,
                "source_arm": "pure_east_cold_abstain",
            }
            d_a = arm_a.commit_pre_reveal(iss_cold, t_grid=zero_arr, total_logit=zero_arr, rank_logit=zero_arr)
            d_h1900 = _commit_transfer_pre(arm_h1900, t_iss_row, "H_1900_t6pid")
            d_h1900_st = _commit_transfer_pre(arm_h1900_st, t_iss_row, "H_1900_static")
            d_ho = _commit_transfer_pre(arm_honline, t_iss_row, "H_online_t6pid")

            out = read_outcome("EAST", sid)
            revealed_outcomes[sid] = out
            t_sco_row = _next_t_scored_verified(rank_1, sid, out)
            dt = out.down_time if out.is_disrupt else None
            kind, lead_ms = classify_alarm(None, dt, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms)
            arm_a.commit_post_reveal(
                {
                    "rank": rank_1,
                    "shot": sid,
                    "is_warmup": True,
                    "block_idx": -1,
                    "train_n": 0,
                    "is_disrupt": bool(out.is_disrupt),
                    "down_time": None if dt is None else float(dt),
                    "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
                    "alarm_time": None,
                    "threshold": None,
                    "iqr_oof": None,
                    "outcome_kind": str(kind),
                    "lead_ms": None if lead_ms is None else float(lead_ms),
                    "timely_peak": SENTINEL_SCORE,
                    "margin_peak": SENTINEL_SCORE,
                    "rank_timely_peak": SENTINEL_SCORE,
                    "era": get_east_era(sid),
                    "model_version": 0,
                    "source_arm": "pure_east_cold_abstain",
                },
                d_a,
            )
            _commit_transfer_post(arm_h1900, t_sco_row, "H_1900_t6pid", d_h1900)
            _commit_transfer_post(arm_h1900_st, t_sco_row, "H_1900_static", d_h1900_st)
            _commit_transfer_post(arm_honline, t_sco_row, "H_online_t6pid", d_ho)

        # Phase 1..K: Strict fold-isolated retraining + shot-by-shot Patched T6 PID
        for b_idx, (b_start, b_end) in enumerate(blocks):
            tb0 = time.perf_counter()
            ver = b_idx + 1
            in_h1900_zone = b_start >= int(handoff_rank)
            in_honline_zone = online_handoff_rank is not None and b_start >= int(online_handoff_rank)

            if handoff_only and not in_h1900_zone:
                for idx0 in range(b_start, b_end):
                    rank_1 = idx0 + 1
                    sid = roster[idx0]
                    prov.get_raw(sid)
                    t_iss_row = _next_t_issued(rank_1, sid)
                    zero_arr = np.empty(0, dtype=np.float64)
                    z_hash = sha256(zero_arr.tobytes()).hexdigest()[:16]
                    d_a = arm_a.commit_pre_reveal(
                        {
                            "rank": rank_1,
                            "shot": sid,
                            "is_warmup": True,
                            "block_idx": b_idx,
                            "train_n": b_start,
                            "scale_fp": "skipped_handoff_only",
                            "alarm_time": None,
                            "alarm_idx": None,
                            "threshold": None,
                            "iqr_oof": None,
                            "model_version": 0,
                            "n_grid_steps": 0,
                            "scores_sha256": z_hash,
                            "rank_scores_sha256": z_hash,
                            "source_arm": "skipped_handoff_only",
                        },
                        t_grid=zero_arr,
                        total_logit=zero_arr,
                        rank_logit=zero_arr,
                    )
                    d_h1900 = _commit_transfer_pre(arm_h1900, t_iss_row, "H_1900_t6pid")
                    d_h1900_st = _commit_transfer_pre(arm_h1900_st, t_iss_row, "H_1900_static")
                    d_ho = _commit_transfer_pre(arm_honline, t_iss_row, "H_online_t6pid")

                    out = read_outcome("EAST", sid)
                    revealed_outcomes[sid] = out
                    t_sco_row = _next_t_scored_verified(rank_1, sid, out)
                    dt = out.down_time if out.is_disrupt else None
                    kind, lead_ms = classify_alarm(None, dt, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms)
                    arm_a.commit_post_reveal(
                        {
                            "rank": rank_1,
                            "shot": sid,
                            "is_warmup": True,
                            "block_idx": b_idx,
                            "train_n": b_start,
                            "is_disrupt": bool(out.is_disrupt),
                            "down_time": None if dt is None else float(dt),
                            "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
                            "alarm_time": None,
                            "threshold": None,
                            "iqr_oof": None,
                            "outcome_kind": str(kind),
                            "lead_ms": None if lead_ms is None else float(lead_ms),
                            "timely_peak": SENTINEL_SCORE,
                            "margin_peak": SENTINEL_SCORE,
                            "rank_timely_peak": SENTINEL_SCORE,
                            "era": get_east_era(sid),
                            "model_version": 0,
                            "source_arm": "skipped_handoff_only",
                        },
                        d_a,
                    )
                    _commit_transfer_post(arm_h1900, t_sco_row, "H_1900_t6pid", d_h1900)
                    _commit_transfer_post(arm_h1900_st, t_sco_row, "H_1900_static", d_h1900_st)
                    _commit_transfer_post(arm_honline, t_sco_row, "H_online_t6pid", d_ho)
                continue

            tr_sids = roster[:b_start]
            bundles, oof_normals, scale_fp = _fit_strict_fold_isolated_ensemble(
                tr_sids=tr_sids,
                revealed_outcomes=revealed_outcomes,
                prov=prov,
                label_mode=label_mode,
                deadline_ms=deadline_ms,
                device=dev,
                n_folds=int(n_folds),
                n_epochs=int(n_epochs),
                seed=int(seed) + b_idx * 97,
            )

            oof_pks = np.array([e.env2_peak for e in oof_normals], dtype=np.float64)
            if len(oof_pks) >= 5:
                tau_static_k, _ = weighted_conformal_quantile(
                    oof_pks, np.ones(len(oof_pks), dtype=np.float64), float(alpha_target)
                )
                q75, q25 = np.percentile(oof_pks, [75, 25])
                iqr_static_k = max(0.50, float(q75 - q25) / 1.349)
            else:
                tau_static_k = 0.0
                iqr_static_k = 1.0

            recal_a = ctrl_a.sync_block_oof_full_shot(oof_normals=oof_normals, version=ver)
            if in_h1900_zone:
                ctrl_h1900.sync_block_oof_full_shot(oof_normals=oof_normals, version=ver)
            if in_honline_zone:
                ctrl_honline.sync_block_oof_full_shot(oof_normals=oof_normals, version=ver)

            blk_a_rows: list[dict[str, Any]] = []
            blk_t_rows: list[dict[str, Any]] = []
            for idx0 in range(b_start, b_end):
                rank_1 = idx0 + 1
                sid = roster[idx0]
                t_iss_row = _next_t_issued(rank_1, sid)
                logits, times, vde, coh = _score_shot_fold_bundles(bundles, sid, prov, dev)
                if len(logits) > 0 and not np.all(np.isfinite(logits)):
                    raise RuntimeError(f"Non-finite Pure-EAST logits at shot={sid} rank={rank_1}")
                env2 = _two_step_envelope(logits) if len(logits) > 0 else np.empty(0, dtype=np.float64)
                scores_sha = sha256(logits.tobytes()).hexdigest()[:16]

                # 1) Arm A_t6pid pre-reveal predict & commit
                tau_a, tw_a, tc_a, at_a, ai_a, pm_a, br_a, ms_a = ctrl_a.lock_and_score(
                    rank_1based=rank_1, logits=logits, vde_power=vde, coherence=coh, times=times
                )
                rk_a = (logits - tau_a) / max(ctrl_a.iqr_oof, 0.50)
                rk_sha_a = sha256(rk_a.tobytes()).hexdigest()[:16]
                d_a = arm_a.commit_pre_reveal(
                    {
                        "rank": rank_1,
                        "shot": sid,
                        "is_warmup": False,
                        "block_idx": b_idx,
                        "train_n": b_start,
                        "scale_fp": scale_fp,
                        "alarm_time": at_a,
                        "alarm_idx": ai_a,
                        "threshold": float(tau_a),
                        "tau_watch": float(tw_a),
                        "tau_crit": float(tc_a),
                        "iqr_oof": round(float(ctrl_a.iqr_oof), 6),
                        "trigger_branch": br_a,
                        "model_version": ver,
                        "n_grid_steps": len(times),
                        "scores_sha256": scores_sha,
                        "rank_scores_sha256": rk_sha_a,
                        "source_arm": "pure_east_t6pid",
                    },
                    t_grid=times,
                    total_logit=logits,
                    rank_logit=rk_a,
                )

                # 2) Arm H_1900_t6pid & H_1900_static pre-reveal predict & commit
                if in_h1900_zone:
                    tau_h, tw_h, tc_h, at_h, ai_h, pm_h, br_h, ms_h = ctrl_h1900.lock_and_score(
                        rank_1based=rank_1, logits=logits, vde_power=vde, coherence=coh, times=times
                    )
                    rk_h = (logits - tau_h) / max(ctrl_h1900.iqr_oof, 0.50)
                    rk_sha_h = sha256(rk_h.tobytes()).hexdigest()[:16]
                    d_h1900 = arm_h1900.commit_pre_reveal(
                        {
                            "rank": rank_1,
                            "shot": sid,
                            "is_warmup": False,
                            "block_idx": b_idx,
                            "train_n": b_start,
                            "scale_fp": scale_fp,
                            "alarm_time": at_h,
                            "alarm_idx": ai_h,
                            "threshold": float(tau_h),
                            "tau_watch": float(tw_h),
                            "tau_crit": float(tc_h),
                            "iqr_oof": round(float(ctrl_h1900.iqr_oof), 6),
                            "trigger_branch": br_h,
                            "model_version": ver,
                            "n_grid_steps": len(times),
                            "scores_sha256": scores_sha,
                            "rank_scores_sha256": rk_sha_h,
                            "source_arm": "pure_east_t6pid",
                            "handoff_arm": "H_1900_t6pid",
                        },
                        t_grid=times,
                        total_logit=logits,
                        rank_logit=rk_h,
                    )
                    hits_st = np.flatnonzero(env2 >= float(tau_static_k)) if len(env2) > 0 else np.empty(0, dtype=np.int64)
                    ai_st = int(hits_st[0]) if len(hits_st) > 0 else None
                    at_st = float(times[ai_st]) if ai_st is not None else None
                    rk_st = (logits - float(tau_static_k)) / max(iqr_static_k, 0.50)
                    rk_sha_st = sha256(rk_st.tobytes()).hexdigest()[:16]
                    d_h1900_st = arm_h1900_st.commit_pre_reveal(
                        {
                            "rank": rank_1,
                            "shot": sid,
                            "is_warmup": False,
                            "block_idx": b_idx,
                            "train_n": b_start,
                            "scale_fp": scale_fp,
                            "alarm_time": at_st,
                            "alarm_idx": ai_st,
                            "threshold": float(tau_static_k),
                            "iqr_oof": round(float(iqr_static_k), 6),
                            "trigger_branch": ("S2_static" if ai_st is not None else "none"),
                            "model_version": ver,
                            "n_grid_steps": len(times),
                            "scores_sha256": scores_sha,
                            "rank_scores_sha256": rk_sha_st,
                            "source_arm": "pure_east_static",
                            "handoff_arm": "H_1900_static",
                        },
                        t_grid=times,
                        total_logit=logits,
                        rank_logit=rk_st,
                    )
                else:
                    d_h1900 = _commit_transfer_pre(arm_h1900, t_iss_row, "H_1900_t6pid")
                    d_h1900_st = _commit_transfer_pre(arm_h1900_st, t_iss_row, "H_1900_static")

                # 3) Arm H_online_t6pid pre-reveal predict & commit
                if in_honline_zone:
                    tau_o, tw_o, tc_o, at_o, ai_o, pm_o, br_o, ms_o = ctrl_honline.lock_and_score(
                        rank_1based=rank_1, logits=logits, vde_power=vde, coherence=coh, times=times
                    )
                    rk_o = (logits - tau_o) / max(ctrl_honline.iqr_oof, 0.50)
                    rk_sha_o = sha256(rk_o.tobytes()).hexdigest()[:16]
                    d_ho = arm_honline.commit_pre_reveal(
                        {
                            "rank": rank_1,
                            "shot": sid,
                            "is_warmup": False,
                            "block_idx": b_idx,
                            "train_n": b_start,
                            "scale_fp": scale_fp,
                            "alarm_time": at_o,
                            "alarm_idx": ai_o,
                            "threshold": float(tau_o),
                            "tau_watch": float(tw_o),
                            "tau_crit": float(tc_o),
                            "iqr_oof": round(float(ctrl_honline.iqr_oof), 6),
                            "trigger_branch": br_o,
                            "model_version": ver,
                            "n_grid_steps": len(times),
                            "scores_sha256": scores_sha,
                            "rank_scores_sha256": rk_sha_o,
                            "source_arm": "pure_east_t6pid",
                            "handoff_arm": "H_online_t6pid",
                        },
                        t_grid=times,
                        total_logit=logits,
                        rank_logit=rk_o,
                    )
                else:
                    d_ho = _commit_transfer_pre(arm_honline, t_iss_row, "H_online_t6pid")

                # ---- STAGE 4: STRICTLY POST-COMMIT REVEAL & UNIVERSAL OUTCOME PARITY ----
                if (
                    arm_a.committed_rank != rank_1
                    or arm_h1900.committed_rank != rank_1
                    or arm_h1900_st.committed_rank != rank_1
                    or arm_honline.committed_rank != rank_1
                ):
                    raise RuntimeError(f"Pre-reveal commit guard failed across arms at rank={rank_1}")
                out = read_outcome("EAST", sid)
                revealed_outcomes[sid] = out
                t_sco_row = _next_t_scored_verified(rank_1, sid, out)
                dt = out.down_time if out.is_disrupt else None
                elig = eligible_mask(times, dt, deadline_ms=deadline_ms) if len(times) > 0 else np.empty(0, dtype=bool)
                has_elig = bool(len(elig) > 0 and np.any(elig))
                raw_tpk = float(np.max(env2[elig])) if has_elig else SENTINEL_SCORE

                # Post-reveal for Arm A
                k_a, l_a = classify_alarm(at_a, dt, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms)
                rk_env_a = _two_step_envelope(rk_a) if len(rk_a) > 0 else np.empty(0, dtype=np.float64)
                rk_tpk_a = float(np.max(rk_env_a[elig])) if has_elig else SENTINEL_SCORE
                m_tpk_a = float(np.max(ms_a[elig])) if (has_elig and len(ms_a) == len(times)) else (raw_tpk - tau_a)
                ctrl_a.reveal(
                    rank_1based=rank_1,
                    shot_id=sid,
                    is_disrupt=bool(out.is_disrupt),
                    peak_margin=pm_a,
                    triggered=(at_a is not None),
                    n_steps=len(times),
                    alarm_idx=ai_a,
                    version=ver,
                )
                sco_a = {
                    "rank": rank_1,
                    "shot": sid,
                    "is_warmup": False,
                    "block_idx": b_idx,
                    "train_n": b_start,
                    "is_disrupt": bool(out.is_disrupt),
                    "down_time": None if dt is None else float(dt),
                    "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
                    "alarm_time": at_a,
                    "threshold": float(tau_a),
                    "iqr_oof": round(float(ctrl_a.iqr_oof), 6),
                    "outcome_kind": str(k_a),
                    "lead_ms": None if l_a is None else float(l_a),
                    "timely_peak": raw_tpk,
                    "margin_peak": m_tpk_a,
                    "rank_timely_peak": rk_tpk_a,
                    "era": get_east_era(sid),
                    "model_version": ver,
                    "source_arm": "pure_east_t6pid",
                }
                arm_a.commit_post_reveal(sco_a, d_a)
                blk_a_rows.append(sco_a)
                blk_t_rows.append(t_sco_row)

                # Post-reveal for H_1900 arms
                if in_h1900_zone:
                    k_h, l_h = classify_alarm(at_h, dt, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms)
                    rk_env_h = _two_step_envelope(rk_h) if len(rk_h) > 0 else np.empty(0, dtype=np.float64)
                    rk_tpk_h = float(np.max(rk_env_h[elig])) if has_elig else SENTINEL_SCORE
                    m_tpk_h = float(np.max(ms_h[elig])) if (has_elig and len(ms_h) == len(times)) else (raw_tpk - tau_h)
                    ctrl_h1900.reveal(
                        rank_1based=rank_1,
                        shot_id=sid,
                        is_disrupt=bool(out.is_disrupt),
                        peak_margin=pm_h,
                        triggered=(at_h is not None),
                        n_steps=len(times),
                        alarm_idx=ai_h,
                        version=ver,
                    )
                    arm_h1900.commit_post_reveal(
                        {
                            "rank": rank_1,
                            "shot": sid,
                            "is_warmup": False,
                            "block_idx": b_idx,
                            "train_n": b_start,
                            "is_disrupt": bool(out.is_disrupt),
                            "down_time": None if dt is None else float(dt),
                            "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
                            "alarm_time": at_h,
                            "threshold": float(tau_h),
                            "iqr_oof": round(float(ctrl_h1900.iqr_oof), 6),
                            "outcome_kind": str(k_h),
                            "lead_ms": None if l_h is None else float(l_h),
                            "timely_peak": raw_tpk,
                            "margin_peak": m_tpk_h,
                            "rank_timely_peak": rk_tpk_h,
                            "era": get_east_era(sid),
                            "model_version": ver,
                            "source_arm": "pure_east_t6pid",
                            "handoff_arm": "H_1900_t6pid",
                        },
                        d_h1900,
                    )

                    k_st, l_st = classify_alarm(at_st, dt, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms)
                    rk_env_st = _two_step_envelope(rk_st) if len(rk_st) > 0 else np.empty(0, dtype=np.float64)
                    rk_tpk_st = float(np.max(rk_env_st[elig])) if has_elig else SENTINEL_SCORE
                    arm_h1900_st.commit_post_reveal(
                        {
                            "rank": rank_1,
                            "shot": sid,
                            "is_warmup": False,
                            "block_idx": b_idx,
                            "train_n": b_start,
                            "is_disrupt": bool(out.is_disrupt),
                            "down_time": None if dt is None else float(dt),
                            "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
                            "alarm_time": at_st,
                            "threshold": float(tau_static_k),
                            "iqr_oof": round(float(iqr_static_k), 6),
                            "outcome_kind": str(k_st),
                            "lead_ms": None if l_st is None else float(l_st),
                            "timely_peak": raw_tpk,
                            "margin_peak": raw_tpk - float(tau_static_k),
                            "rank_timely_peak": rk_tpk_st,
                            "era": get_east_era(sid),
                            "model_version": ver,
                            "source_arm": "pure_east_static",
                            "handoff_arm": "H_1900_static",
                        },
                        d_h1900_st,
                    )
                else:
                    _commit_transfer_post(arm_h1900, t_sco_row, "H_1900_t6pid", d_h1900)
                    _commit_transfer_post(arm_h1900_st, t_sco_row, "H_1900_static", d_h1900_st)

                if in_honline_zone:
                    k_o, l_o = classify_alarm(at_o, dt, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms)
                    rk_env_o = _two_step_envelope(rk_o) if len(rk_o) > 0 else np.empty(0, dtype=np.float64)
                    rk_tpk_o = float(np.max(rk_env_o[elig])) if has_elig else SENTINEL_SCORE
                    m_tpk_o = float(np.max(ms_o[elig])) if (has_elig and len(ms_o) == len(times)) else (raw_tpk - tau_o)
                    ctrl_honline.reveal(
                        rank_1based=rank_1,
                        shot_id=sid,
                        is_disrupt=bool(out.is_disrupt),
                        peak_margin=pm_o,
                        triggered=(at_o is not None),
                        n_steps=len(times),
                        alarm_idx=ai_o,
                        version=ver,
                    )
                    arm_honline.commit_post_reveal(
                        {
                            "rank": rank_1,
                            "shot": sid,
                            "is_warmup": False,
                            "block_idx": b_idx,
                            "train_n": b_start,
                            "is_disrupt": bool(out.is_disrupt),
                            "down_time": None if dt is None else float(dt),
                            "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
                            "alarm_time": at_o,
                            "threshold": float(tau_o),
                            "iqr_oof": round(float(ctrl_honline.iqr_oof), 6),
                            "outcome_kind": str(k_o),
                            "lead_ms": None if l_o is None else float(l_o),
                            "timely_peak": raw_tpk,
                            "margin_peak": m_tpk_o,
                            "rank_timely_peak": rk_tpk_o,
                            "era": get_east_era(sid),
                            "model_version": ver,
                            "source_arm": "pure_east_t6pid",
                            "handoff_arm": "H_online_t6pid",
                        },
                        d_ho,
                    )
                else:
                    _commit_transfer_post(arm_honline, t_sco_row, "H_online_t6pid", d_ho)

            # End-of-block strictly causal crossover check on JUST-REVEALED block [b_start, b_end)
            ma = _summarize_rows(blk_a_rows)
            mt = _summarize_rows(blk_t_rows)
            q_win = check_block_qualifying_win(ma, mt, fpr_ceiling=alpha_ceiling)
            if b_start >= int(online_min_start_rank):
                online_win_streak = (online_win_streak + 1) if q_win else 0
                if online_handoff_rank is None and online_win_streak >= 3 and b_end < n_total:
                    online_handoff_rank = int(b_end)
                    online_handoff_shot = int(roster[b_end])

            blk_info = {
                "block_idx": b_idx,
                "start_rank": b_start,
                "end_rank": b_end,
                "start_shot": roster[b_start],
                "end_shot": roster[b_end - 1],
                "scale_fp": scale_fp,
                "recal_n": recal_a,
                "tau_static": float(tau_static_k),
                "iqr_oof": float(ctrl_a.iqr_oof),
                "qualifying_win": bool(q_win),
                "online_win_streak": int(online_win_streak),
                "wall_sec": round(time.perf_counter() - tb0, 2),
                "pure_east_t6pid": ma,
                "transfer_mainline": mt,
            }
            block_reports.append(blk_info)
            print(
                f"  [PhaseB blk={b_idx:02d} [{b_start:4d},{b_end:4d}) #{roster[b_start]}-#{roster[b_end-1]}] "
                f"A_t6: OpTPR={ma['operational_tpr']*100:.2f}% FPR={ma['fpr']*100:.2f}% "
                f"rkAUC={ma['rank_auroc'] or 0:.4f} rkP10={ma['rank_pauc10_shen'] or 0:.4f} | "
                f"T: OpTPR={mt['operational_tpr']*100:.2f}% FPR={mt['fpr']*100:.2f}% "
                f"rkP10={mt['rank_pauc10_shen'] or 0:.4f} | win={q_win} ({blk_info['wall_sec']}s)",
                flush=True,
            )

    # Fail-closed verification of ALL 4 arms (including full spliced verify_trace_full on every H arm!)
    audits = {
        "arm_A_pure_east_t6pid": arm_a.close_and_verify(),
        "arm_H_1900_t6pid": arm_h1900.close_and_verify(),
        "arm_H_1900_static": arm_h1900_st.close_and_verify(),
        "arm_H_online_t6pid": arm_honline.close_and_verify(),
    }

    def _window_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "full_stream": _summarize_rows(rows),
            "post_cold": _summarize_rows(rows[n_cold:]) if n_total > n_cold else {},
            "post_handoff": _summarize_rows(rows[handoff_rank:]) if n_total > handoff_rank else {},
        }

    arms_dict: dict[str, Any] = {
        "T_transfer_mainline": _window_summary(t_sco_revealed),
        "H_1900_t6pid": _window_summary(arm_h1900.scored_rows),
        "H_1900_static": _window_summary(arm_h1900_st.scored_rows),
    }
    if not handoff_only:
        arms_dict["A_pure_east_t6pid"] = _window_summary(arm_a.scored_rows)
        arms_dict["H_online_t6pid"] = _window_summary(arm_honline.scored_rows)

    summary = {
        "study": "phase_b_two_stage_handoff_patched_t6pid",
        "label_mode": label_mode,
        "cohort": split_name,
        "n_total": n_total,
        "handoff_rank": int(handoff_rank),
        "handoff_shot": (int(roster[handoff_rank]) if handoff_rank < n_total else None),
        "online_min_start_rank": int(online_min_start_rank),
        "handoff_only": bool(handoff_only),
        "online_handoff_triggered": online_handoff_rank is not None,
        "online_handoff_rank": online_handoff_rank,
        "online_handoff_shot": online_handoff_shot,
        "transfer_provenance": transfer_provenance,
        "seed": int(seed),
        "wall_sec": float(time.perf_counter() - t_wall0),
        "env_manifest": env_manifest,
        "audits": audits,
        "arms": arms_dict,
        "paired_bootstrap_vs_transfer": {
            "full_H_1900_t6pid_rank_pauc10": _paired_bootstrap_delta_pauc10(t_sco_revealed, arm_h1900.scored_rows, score_key="rank_timely_peak"),
            "post_handoff_H_1900_t6pid_rank_pauc10": (
                _paired_bootstrap_delta_pauc10(t_sco_revealed[handoff_rank:], arm_h1900.scored_rows[handoff_rank:], score_key="rank_timely_peak")
                if n_total > handoff_rank
                else {}
            ),
            "post_handoff_H_1900_t6pid_raw_pauc10": (
                _paired_bootstrap_delta_pauc10(t_sco_revealed[handoff_rank:], arm_h1900.scored_rows[handoff_rank:], score_key="timely_peak")
                if n_total > handoff_rank
                else {}
            ),
            "post_handoff_H_1900_static_rank_pauc10": (
                _paired_bootstrap_delta_pauc10(t_sco_revealed[handoff_rank:], arm_h1900_st.scored_rows[handoff_rank:], score_key="rank_timely_peak")
                if n_total > handoff_rank
                else {}
            ),
        },
        "blocks": block_reports,
    }
    save_json(out_dir / "phase_b_summary.json", summary)
    _write_phase_b_markdown(summary, out_dir / "PHASE_B_HANDOFF_REPORT.md")
    return summary


def _write_phase_b_markdown(summary: dict[str, Any], out_md: Path) -> None:
    def _p(v: Any) -> str:
        return "—" if v is None else f"{float(v) * 100.0:.2f}%"

    def _f4(v: Any) -> str:
        return "—" if v is None else f"{float(v):.4f}"

    tp = summary.get("transfer_provenance") or {}
    lines = [
        "# Phase B: Pure-EAST + Patched T6 PID & Two-Stage `#86873` Handoff Report",
        "",
        f"- Cohort: `{summary['cohort']}` (`N={summary['n_total']}`), label mode: `{summary['label_mode']}`, seed: `{summary['seed']}`, handoff_only: `{summary['handoff_only']}`",
        f"- Transfer comparator: `{tp.get('v11_preset')}` (seed=`{tp.get('seed')}`, issued=`{str(tp.get('issued_sha256'))[:12]}`, trace=`{str(tp.get('verify_trace_sha256'))[:12]}`)",
        f"- Pre-registered handoff boundary: 0-based index `{summary['handoff_rank']}` (1-based ledger rank `{int(summary['handoff_rank']) + 1}`, EAST `#{summary['handoff_shot']}`)",
        (
            f"- Strictly causal online handoff (`b_start >= {summary['online_min_start_rank']}`, 3 consecutive qualifying blocks): "
            f"triggered=`{summary['online_handoff_triggered']}` (0-based=`{summary['online_handoff_rank']}`, shot=`#{summary['online_handoff_shot']}`)"
        ),
        (
            "> **Audit disclosures**: Pure-EAST arms use zero fitted J-TEXT weights/scales/priors (channel-fallback default constants "
            "and T6 source-peak sanitizer defaults are disclosed as non-fitted code defaults). If Phase A2 selected the Transfer comparator "
            "using full `S2_ext2593`, full-stream comparisons against `T` are conditional on that selection; `H_1900_*` post-handoff rows "
            "use 100% Pure-EAST while `H_online_t6pid` reports its actual Pure-EAST share explicitly in every table."
        ),
        "",
    ]
    for win_key, title in (
        ("full_stream", "1. Full Stream (`[0, N)`)"),
        ("post_handoff", f"2. Fixed Post-Handoff Window (`[{summary['handoff_rank']}, N)`)"),
        ("post_cold", "3. Post-Cold Stream (`[t0, N)`)"),
    ):
        lines.extend(
            [
                f"## {title}",
                "",
                "| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm_name, wdict in summary["arms"].items():
            m = wdict.get(win_key) or {}
            if not m or int(m.get("n_shots", 0)) == 0:
                continue
            lines.append(
                f"| `{arm_name}` | {_p(m.get('pure_east_fraction'))} | {_p(m.get('operational_tpr'))} | {_p(m.get('near_tpr'))} | "
                f"{_p(m.get('fpr'))} | {_f4(m.get('timely_f1'))} | {_p(m.get('max_era_fpr_n20'))} | "
                f"{_f4(m.get('raw_auroc'))} | {_f4(m.get('raw_pauc10_shen'))} | "
                f"{_f4(m.get('rank_auroc'))} | **{_f4(m.get('rank_pauc10_shen'))}** |"
            )
        lines.append("")

    pb = summary.get("paired_bootstrap_vs_transfer") or {}
    lines.extend(["## 4. Paired Bootstrap Deltas vs Transfer Mainline (`H − T`)", ""])
    for k, v in pb.items():
        if v and v.get("delta") is not None:
            lines.append(f"- `{k}`: `Δ = {v['delta']:+.5f}`, 95% CI `[{v['ci_lo']:+.5f}, {v['ci_hi']:+.5f}]`")
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase B: Pure-EAST + Patched T6 PID & Two-Stage #86873 Handoff Study")
    p.add_argument("--transfer-run-dir", type=str, required=True)
    p.add_argument("--phase-a-gate-json", type=str, default="")
    p.add_argument("--label-mode", type=str, default="E3_adv_safe50_buf20", choices=list(PHASE_B_LABEL_MODES))
    p.add_argument("--handoff-rank", type=int, default=1900)
    p.add_argument("--online-min-start-rank", type=int, default=500)
    p.add_argument("--cohort", type=str, default="s2", choices=["s2", "dev"])
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--t0", type=int, default=100)
    p.add_argument("--early-step", type=int, default=100)
    p.add_argument("--early-end", type=int, default=500)
    p.add_argument("--late-step", type=int, default=200)
    p.add_argument("--n-folds", type=int, default=3)
    p.add_argument("--n-epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--handoff-only", action="store_true")
    p.add_argument("--max-shots", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_phase_b_handoff_study(
        transfer_run_dir=Path(args.transfer_run_dir),
        phase_a_gate_json=(Path(args.phase_a_gate_json) if args.phase_a_gate_json else None),
        label_mode=args.label_mode,
        handoff_rank=int(args.handoff_rank),
        online_min_start_rank=int(args.online_min_start_rank),
        cohort=args.cohort,
        stride=int(args.stride),
        t0=int(args.t0),
        early_step=int(args.early_step),
        early_end=int(args.early_end),
        late_step=int(args.late_step),
        n_folds=int(args.n_folds),
        n_epochs=int(args.n_epochs),
        seed=int(args.seed),
        device=args.device,
        deterministic=bool(args.deterministic),
        out_dir=(Path(args.out_dir) if args.out_dir else None),
        max_shots=(int(args.max_shots) if int(args.max_shots) > 0 else None),
        handoff_only=bool(args.handoff_only),
    )

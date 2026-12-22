"""Nature-grade Real-Time PCS Latency Profiler, Reactor-Grade Multi-FPR Conformal PID,
and New-Device Sensor-Dropout Stress Suite for `PhysTT-WM`.

Three standalone, reproducible benchmarks writing JSON artifacts to
`phys_sota/results_nature_supp/`:

  1. `--run-latency` -> `pcs_latency_benchmark.json`
     True stateful per-5ms-step PCS hardware-in-the-loop profiler (`PCSStreamingRunner`)
     with mirrored O(1) causal ring buffers (`L=32`), numerical parity verification
     (`< 1e-4` vs offline `PhysTTWMNet`), Stage A (5x 1 kHz `OnlinePhysicsV5Extractor`),
     Stage B (single-step `PhysTTWMNet` + `v7` intrashot residual), Stage C (worst-case
     `(1, 67, 6, 64)` `WorldModelIntraTTT` chunk update over exact `69,972` Block-2
     params, per-update & amortized over `180 ms`, plus CUDA dual-stream overlap),
     and full `benchmark-checklist` reporting across GPU FP32, GPU BF16/FP16 AMP,
     CPU 1-thread, and CPU 4-thread.

  2. `--run-reactor-fpr` -> `reactor_fpr_operating_curve.json`
     Strictly causal pre-shot Conformal PID (`T6_smooth_oof_logit_pid`) replay across
     reactor-grade targets `alpha_target in [0.03, 0.05, 0.08, 0.10, 0.158]` on all 7
     sealed chronological `EAST S2_ext2593` ledgers (`M3_full_wm_dual`, `r6b_sota`,
     `DPRF_Rea2019`, `SCORAL_EFD_FLS_Shen2026`, `ECAAD_Full_Ai2026`, `PFNN_Yang2025`,
     `FRNN_KatesHarbeck2019`), with paired chronological block-bootstrap 95% CIs and
     explicit future-perturbation causal invariance proof.

  3. `--run-sensor-dropout` -> `sensor_dropout_stress.json`
     Zero-EAST-label test-time missing-diagnostic stress suite on `EAST S2_ext2593`
     (`compact_cache`), masking entire physical diagnostic groups (`drop_CIII`,
     `drop_Mirnov`, `drop_SXR`, `drop_XUV`, `drop_radiation`) across both `phys65_v5`
     features (including leak-free recomputed `pathway_coherence`), `fault_masks`, and
     23-ch `WorldModelTargets`, comparing `M0_frozen` vs `M1_intra_wm_ttt_only`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import gzip
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from adaptive_transfer.data_io import load_east_splits, read_signals
from adaptive_transfer.protocol_eval import (
    SENTINEL_SCORE,
    classify_alarm,
    eligible_mask,
)
from phys_sota.calibration_unified import paired_block_bootstrap_ci
from phys_sota.engine import _two_step_envelope, evaluate_stream_sota
from phys_sota.models_fast_slow import N_PATHWAYS
from phys_sota.phys_transformer import build_causal_alibi_bias
from phys_sota.phys_transformer_v5 import (
    BT_MASK_FEATURE_INDICES_V5,
    CIII_MASK_FEATURE_INDICES_V5,
    L2_Y_DIM,
    MIR_MASK_FEATURE_INDICES_V5,
    N_FEATURES_V5,
    N_THEOREM_GROUPS,
    N_TOKENS_V5,
    _joseph_spd_step,
    _maybe_njit,
)
from phys_sota.phys_transformer_v7 import (
    V7_P1_FAST_INDICES,
    V7_P2_FAST_INDICES,
    V7_P5_FAST_INDICES,
)
from phys_sota.phys_transformer_wm import (
    N_WM_CHANNELS,
    RAW_23_CHANNELS,
    PhysTTWMConfig,
    PhysTTWMModel,
    PhysTTWMNet,
    WorldModelIntraTTT,
    _align_tail_fast_torch,
    apply_wm_v7_intrashot,
    compute_world_model_loss,
)
from phys_sota.physics_features import (
    DEFAULT_SOURCE_SCALES,
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
    PhysicsSourceScales,
    get_tokamak_spec,
)
from phys_sota.physics_theorems import (
    FEATURE_INDEX_V5,
    OnlinePhysicsV5Extractor,
    PhysV5ShotData,
    PhysV5StepOutput,
)
from phys_sota.run_wm_s2_study import WMDataProvider
from phys_sota.thresholds_multi import (
    T6SmoothOOFLogitPIDPolicy,
    ThresholdConfig,
    causal_ewma_1d,
    make_threshold_policy,
)
from phys_sota.world_model_targets import WorldModelTargets

# ---------------------------------------------------------------------------
# Constants, Default Paths & Registries
# ---------------------------------------------------------------------------

RESULTS_NATURE_SUPP_DIR: Path = (_THIS_DIR / "results_nature_supp").resolve()
V8_WM_DIR: Path = (_THIS_DIR / "results_transformer_v8_wm").resolve()
DEFAULT_CHECKPOINT_PATH: Path = V8_WM_DIR / "checkpoints" / "phystt_wm_h20_jtext.pt"
DEFAULT_LOCKED_CONFIG_PATH: Path = V8_WM_DIR / "locked_config_phystt_wm.json"

EXPECTED_TTT_PARAM_COUNT: int = 69_972
PCS_CYCLE_BUDGET_MS: float = 5.0
TTT_CHUNK_STEPS: int = 36
TTT_OVERLAP_STEPS: int = 31
TTT_WINDOW_TOTAL_STEPS: int = TTT_OVERLAP_STEPS + TTT_CHUNK_STEPS  # 67
TTT_CADENCE_MS: float = float(TTT_CHUNK_STEPS) * PCS_CYCLE_BUDGET_MS  # 180.0 ms

REACTOR_ALPHA_TARGETS: tuple[float, ...] = (0.03, 0.05, 0.08, 0.10, 0.158)
REFERENCE_ALPHA_T6: float = 0.158

DEFAULT_LEDGER_PATHS: dict[str, Path] = {
    "M3_full_wm_dual": V8_WM_DIR / "ledgers" / "M3_full_wm_dual" / "S2_ext2593_scored.jsonl.gz",
    "r6b_sota": _THIS_DIR / "results_r6b" / "ledgers_r6b_sota" / "S2_ext2593_scored.jsonl.gz",
    "DPRF_Rea2019": _THIS_DIR / "results_published_baselines_s2" / "ledgers" / "DPRF_Rea2019_S2_ext2593_scored.jsonl.gz",
    "SCORAL_EFD_FLS_Shen2026": (
        _THIS_DIR / "results_published_baselines_s2" / "ledgers" / "SCORAL_EFD_FLS_Shen2026_S2_ext2593_scored.jsonl.gz"
    ),
    "ECAAD_Full_Ai2026": (
        _THIS_DIR / "results_published_baselines_s2" / "ledgers" / "ECAAD_Full_Ai2026_S2_ext2593_scored.jsonl.gz"
    ),
    "PFNN_Yang2025": (
        _THIS_DIR / "results_published_baselines_s2" / "ledgers" / "PFNN_Yang2025_S2_ext2593_scored.jsonl.gz"
    ),
    "FRNN_KatesHarbeck2019": (
        _THIS_DIR / "results_published_baselines_s2" / "ledgers" / "FRNN_KatesHarbeck2019_S2_ext2593_scored.jsonl.gz"
    ),
}

_RAW23_TO_IDX: dict[str, int] = {ch: i for i, ch in enumerate(RAW_23_CHANNELS)}
_BT_MASK_IDX_NP = np.asarray(BT_MASK_FEATURE_INDICES_V5, dtype=np.int64)
_CIII_MASK_IDX_NP = np.asarray(CIII_MASK_FEATURE_INDICES_V5, dtype=np.int64)
_MIR_MASK_IDX_NP = np.asarray(MIR_MASK_FEATURE_INDICES_V5, dtype=np.int64)
_V7_P1_IDX_NP = np.asarray(V7_P1_FAST_INDICES, dtype=np.int64)
_V7_P2_IDX_NP = np.asarray(V7_P2_FAST_INDICES, dtype=np.int64)
_V7_P5_IDX_NP = np.asarray(V7_P5_FAST_INDICES, dtype=np.int64)


# ---------------------------------------------------------------------------
# Shared JSON / Telemetry Helpers
# ---------------------------------------------------------------------------


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(x) for x in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json_atomic(path: Path, payload: Any) -> str:
    """Write strictly finite JSON atomically and return its SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_clean(payload), indent=2, allow_nan=False)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.json")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return sha256(text.encode("utf-8")).hexdigest()


def collect_host_telemetry() -> dict[str, Any]:
    """Capture host load average (`uptime`), core count (`nproc`), CPU/GPU specs, and versions."""
    try:
        load1, load5, load15 = os.getloadavg()
        load_avg = [round(load1, 3), round(load5, 3), round(load15, 3)]
    except OSError:
        load_avg = None
    try:
        uptime_str = subprocess.check_output(["uptime"], text=True, timeout=3).strip()
    except (OSError, subprocess.SubprocessError):
        uptime_str = ""
    gpu_info: dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "name": str(props.name),
                "total_memory_mb": round(float(props.total_memory) / (1024.0 * 1024.0), 1),
                "multi_processor_count": int(props.multi_processor_count),
                "compute_capability": f"{props.major}.{props.minor}",
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                "cuda_version": str(torch.version.cuda),
            }
        )
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "nproc": int(os.cpu_count() or 1),
        "load_average_1_5_15": load_avg,
        "uptime": uptime_str,
        "gpu": gpu_info,
    }


def _summarize_latencies_ms(samples_ms: Sequence[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "p99_9": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50.0)),
        "p95": float(np.percentile(arr, 95.0)),
        "p99": float(np.percentile(arr, 99.0)),
        "p99_9": float(np.percentile(arr, 99.9)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


# ---------------------------------------------------------------------------
# PART 1: True Stateful Per-5ms-Step PCS Streaming Runner & Latency Profiler
# ---------------------------------------------------------------------------


@_maybe_njit
def _wm_v7_intrashot_step(
    t: int,
    x_row: np.ndarray,           # (65,) float64
    fm_row: np.ndarray,          # (3,) float64
    r_base_t: float,
    p_slow_row: np.ndarray,      # (5,) float64
    thm_row: np.ndarray,         # (4,) float64
    coh_t: float,
    u_row: np.ndarray,           # (r,) float64
    y_fcast_row: np.ndarray,     # (6,) float64
    u_fcast_row: np.ndarray,     # (r,) float64
    wm_res_energy_t: float,
    ext_gate_t: int,
    bt_mask_idx: np.ndarray,
    ciii_mask_idx: np.ndarray,
    mir_mask_idx: np.ndarray,
    p1_fast_idx: np.ndarray,
    p2_fast_idx: np.ndarray,
    p5_fast_idx: np.ndarray,
    use_fast_intra: bool,
    horizon_H: int,
    prefix_steps: int,
    ramp_start: int,
    ramp_steps: int,
    quiet_gate: float,
    wm_anchor_freeze_thr: float,
    slope_eps: float,
    slope_consec_min: int,
    slope_path_min: int,
    prefix_alpha_r: float,
    prefix_ref_r: float,
    spike_damp_w: float,
    spike_deadzone: float,
    anchor_eta_early: float,
    anchor_eta_late: float,
    deadzone_low: float,
    p_cons_deadzone: float,
    t_cons_deadzone: float,
    vde_deadzone: float,
    vde_accel_deadzone: float,
    surge_ramp_w: float,
    surge_innov_w: float,
    surge_vde_w: float,
    surge_cap: float,
    surge_scale_mult: float,
    r_guard: float,
    hot_start_gate: float,
    coh_guard: float,
    tau_stat: float,
    delta_r_stat: float,
    rls_lambda: float,
    rls_init_p: float,
    rls_obs_noise: float,
    step_scale: float,
    decay_to_prior: float,
    max_fro_norm: float,
    sigma_floor: float,
    surprise_ema_alpha: float,
    # Frozen prior arrays:
    W_y_prior: np.ndarray,
    W_u_prior: np.ndarray,
    # Mutable persistent per-shot state arrays (updated IN-PLACE!):
    W_y: np.ndarray,             # (6, d_phi)
    W_u: np.ndarray,             # (r, r+1)
    sigma_y: np.ndarray,         # (6,)
    P_y: np.ndarray,             # (d_phi, d_phi)
    P_u: np.ndarray,             # (r+1, r+1)
    b_p_anchor: np.ndarray,      # (5,)
    b_t_anchor: np.ndarray,      # (4,)
    p_s_ema: np.ndarray,         # (5,)
    consec_slope: np.ndarray,    # (5,) int32
    p_slow_prev: np.ndarray,     # (5,)
    r_hist: np.ndarray,          # (H,)
    p_slow_hist: np.ndarray,     # (H, 5)
    thm_hist: np.ndarray,        # (H, 4)
    vde_combo_hist: np.ndarray,  # (H,)
    q_y_hat: np.ndarray,         # (H, 6)
    q_u_hat: np.ndarray,         # (H, r)
    q_phi: np.ndarray,           # (H, d_phi)
    q_u1: np.ndarray,            # (H, r+1)
    state_f64: np.ndarray,       # (9,): [b_r_anchor, ema12_r, b_vde_anchor, p1_prev, p2_prev, p5_prev, innov_prev, ramp_coh_prev, vde_rate_prev]
    state_i64: np.ndarray,       # (4,): [n_anchor_updates, anchor_frozen, hot_start_bypass, n_s0_updates]
    # Scratch buffers (zero per-step allocation):
    ch_healthy: np.ndarray,      # (65,) int8
    dp_tmp: np.ndarray,          # (5,)
    dt_tmp: np.ndarray,          # (4,)
    vp_tmp: np.ndarray,          # (5,)
    Py_x: np.ndarray,            # (d_phi,)
    ky: np.ndarray,              # (d_phi,)
    Pu_x: np.ndarray,            # (r+1,)
    ku: np.ndarray,              # (r+1,)
    y_cur: np.ndarray,           # (6,)
    phi_cur: np.ndarray,         # (d_phi,)
    u1_cur: np.ndarray,          # (r+1,)
    e_y: np.ndarray,             # (6,)
    e_u: np.ndarray,             # (r,)
    z_y_pos_dead: np.ndarray,    # (6,)
) -> tuple[float, float, int, int]:
    """Exact single-step causal mirror of `_wm_v7_intrashot_kernel` (`phys_transformer_wm.py:2875`)."""
    F_dim = x_row.shape[0]
    r = u_row.shape[0]
    d_y = L2_Y_DIM
    d_phi = d_y + r + 1
    d_u1 = r + 1
    q_proc = max((1.0 - rls_lambda) * rls_init_p, 1e-5)
    obs_r = max(0.0001, rls_obs_noise)

    b_r_anchor = state_f64[0]
    ema12_r = state_f64[1]
    b_vde_anchor = state_f64[2]
    p1_prev = state_f64[3]
    p2_prev = state_f64[4]
    p5_prev = state_f64[5]
    innov_prev = state_f64[6]
    ramp_coh_prev = state_f64[7]
    vde_rate_prev = state_f64[8]

    n_anchor_updates = int(state_i64[0])
    anchor_frozen = state_i64[1] != 0
    hot_start_bypass = state_i64[2] != 0
    n_s0_updates = int(state_i64[3])

    if t == 0:
        b_r_anchor = prefix_ref_r
        ema12_r = r_base_t if math.isfinite(r_base_t) else prefix_ref_r
        for p in range(5):
            b_p_anchor[p] = p_slow_row[p]
            p_s_ema[p] = p_slow_row[p]
            p_slow_prev[p] = p_slow_row[p]
        for g in range(4):
            b_t_anchor[g] = thm_row[g]

    for j in range(F_dim):
        ch_healthy[j] = 1
    if fm_row[0] < 0.5:
        for k in range(len(bt_mask_idx)):
            ch_healthy[bt_mask_idx[k]] = 0
    if fm_row[1] < 0.5:
        for k in range(len(ciii_mask_idx)):
            ch_healthy[ciii_mask_idx[k]] = 0
    if fm_row[2] < 0.5:
        for k in range(len(mir_mask_idx)):
            ch_healthy[mir_mask_idx[k]] = 0

    p1_sum = 0.0
    for k in range(len(p1_fast_idx)):
        fi = p1_fast_idx[k]
        if ch_healthy[fi] != 0:
            xv = x_row[fi]
            if math.isfinite(xv):
                xv = min(10.0, max(-10.0, xv))
                av = math.asinh(xv)
                if av > 0.0:
                    p1_sum += av
    p1_fast = p1_sum / float(max(1, len(p1_fast_idx)))

    p2_sum = 0.0
    for k in range(len(p2_fast_idx)):
        fi = p2_fast_idx[k]
        if ch_healthy[fi] != 0:
            xv = x_row[fi]
            if math.isfinite(xv):
                xv = min(10.0, max(-10.0, xv))
                av = math.asinh(xv)
                if av > 0.0:
                    p2_sum += av
    p2_fast = p2_sum / float(max(1, len(p2_fast_idx)))

    p5_sum = 0.0
    for k in range(len(p5_fast_idx)):
        fi = p5_fast_idx[k]
        if ch_healthy[fi] != 0:
            xv = x_row[fi]
            if math.isfinite(xv):
                xv = min(10.0, max(-10.0, xv))
                av = math.asinh(xv)
                if av > 0.0:
                    p5_sum += av
    p5_fast = p5_sum / float(max(1, len(p5_fast_idx)))

    vde_combo_cur = 0.50 * p2_fast + 0.30 * p1_fast + 0.20 * p5_fast
    if t == 0:
        b_vde_anchor = vde_combo_cur
        p1_prev = p1_fast
        p2_prev = p2_fast
        p5_prev = p5_fast

    for p in range(5):
        y_cur[p] = p_slow_row[p]
        phi_cur[p] = p_slow_row[p]
    r_cur = r_base_t if math.isfinite(r_base_t) else 0.0
    if t > 0:
        ema12_r = (11.0 / 13.0) * ema12_r + (2.0 / 13.0) * r_cur
    y_cur[5] = r_cur
    phi_cur[5] = r_cur
    for j in range(r):
        phi_cur[d_y + j] = u_row[j]
        u1_cur[j] = u_row[j]
    phi_cur[d_y + r] = 1.0
    u1_cur[r] = 1.0

    if not use_fast_intra or t <= ramp_start:
        rho = 0.0
    else:
        rho = float(t - ramp_start) / float(ramp_steps if ramp_steps > 0 else 1)
        rho = min(rho, 1.0)

    if t < 6 and (r_cur >= hot_start_gate and coh_t >= coh_guard):
        hot_start_bypass = True

    n_ramping = 0
    for p in range(5):
        vp_tmp[p] = 0.0
    if t > 0:
        for p in range(5):
            old_ema = p_s_ema[p]
            new_ema = 0.60 * old_ema + 0.40 * p_slow_row[p]
            p_s_ema[p] = new_ema
            dp_ema = new_ema - old_ema
            dp_raw = p_slow_row[p] - p_slow_prev[p]
            vp_tmp[p] = max(0.0, dp_ema)
            above_anc = (p_slow_row[p] - b_p_anchor[p]) > 0.02
            if dp_ema > slope_eps and dp_raw > 0.0 and above_anc:
                consec_slope[p] += 1
            else:
                consec_slope[p] = 0
            if consec_slope[p] >= slope_consec_min:
                n_ramping += 1
        if n_ramping >= slope_path_min:
            anchor_frozen = True

    wm_freeze_t = wm_res_energy_t >= wm_anchor_freeze_thr

    coh_c = min(3.0, max(0.0, coh_t))
    coh_mult = 0.60 + 0.40 * (coh_c / 3.0)

    has_arrival = t >= horizon_H
    slot = t % horizon_H
    s_raw_unshifted = 0.0
    s_innov_dead = 0.0
    dyn_innov_t = 0.0

    if has_arrival:
        for j in range(d_y):
            ej = y_cur[j] - q_y_hat[slot, j]
            if not math.isfinite(ej):
                ej = 0.0
            elif ej > 12.0:
                ej = 12.0
            elif ej < -12.0:
                ej = -12.0
            e_y[j] = ej
            sj = max(sigma_floor, sigma_y[j])
            zp_raw = (ej / sj) if ej > 0.0 else 0.0
            z_y_pos_dead[j] = (zp_raw - deadzone_low) if zp_raw > deadzone_low else 0.0

        for j in range(r):
            eu = u_row[j] - q_u_hat[slot, j]
            if not math.isfinite(eu):
                eu = 0.0
            elif eu > 10.0:
                eu = 10.0
            elif eu < -10.0:
                eu = -10.0
            e_u[j] = eu

        top1_d = 0.0
        top2_d = 0.0
        top1_r = 0.0
        top2_r = 0.0
        for p in range(5):
            zpd = z_y_pos_dead[p]
            if zpd >= top1_d:
                top2_d = top1_d
                top1_d = zpd
            elif zpd > top2_d:
                top2_d = zpd
            zpr = max(0.0, e_y[p]) / max(sigma_floor, sigma_y[p])
            if zpr >= top1_r:
                top2_r = top1_r
                top1_r = zpr
            elif zpr > top2_r:
                top2_r = zpr

        zr5 = max(0.0, e_y[5]) / max(sigma_floor, sigma_y[5])
        s_raw_unshifted = (0.55 * zr5 + 0.45 * 0.5 * (top1_r + top2_r)) * coh_mult
        s_innov_dead = (0.55 * z_y_pos_dead[5] + 0.45 * 0.5 * (top1_d + top2_d)) * coh_mult
        dyn_innov_t = max(s_raw_unshifted, abs(e_y[5]) / max(sigma_floor, sigma_y[5]))
        innov_t = (1.0 - surprise_ema_alpha) * innov_prev + surprise_ema_alpha * math.log1p(s_innov_dead)
        innov_prev = innov_t
    else:
        innov_t = (1.0 - surprise_ema_alpha) * innov_prev
        innov_prev = innov_t

    if not use_fast_intra or ext_gate_t == 0:
        g_stat = 0
    elif ext_gate_t == 1:
        g_stat = 1
    else:
        r_lag = r_hist[slot] if has_arrival else r_cur
        dr_loc = abs(r_cur - r_lag)
        coh_lim = max(coh_guard, 2.20) if t < prefix_steps else coh_guard
        dr_lim = max(delta_r_stat, 1.20) if t < prefix_steps else delta_r_stat
        if (
            hot_start_bypass
            or (coh_t >= coh_lim)
            or (dr_loc > dr_lim)
            or (t >= prefix_steps and ((r_cur >= max(r_guard, 4.20)) or (dyn_innov_t >= tau_stat)))
        ):
            g_stat = 0
        else:
            g_stat = 1

    if g_stat == 1:
        n_s0_updates += 1
        if (not anchor_frozen) and (not wm_freeze_t) and (not hot_start_bypass) and has_arrival and n_ramping == 0:
            r_delayed = r_hist[slot]
            if math.isfinite(r_delayed) and r_delayed < quiet_gate:
                old_br = b_r_anchor
                if n_anchor_updates == 0:
                    b_r_anchor = r_delayed
                    for p in range(5):
                        b_p_anchor[p] = p_slow_hist[slot, p]
                    for g in range(4):
                        b_t_anchor[g] = thm_hist[slot, g]
                    b_vde_anchor = vde_combo_hist[slot]
                else:
                    eta_a = anchor_eta_early if t < prefix_steps else anchor_eta_late
                    b_r_anchor = (1.0 - eta_a) * old_br + eta_a * r_delayed
                    for p in range(5):
                        b_p_anchor[p] = (1.0 - eta_a) * b_p_anchor[p] + eta_a * p_slow_hist[slot, p]
                    for g in range(4):
                        b_t_anchor[g] = (1.0 - eta_a) * b_t_anchor[g] + eta_a * thm_hist[slot, g]
                    b_vde_anchor = (1.0 - eta_a) * b_vde_anchor + eta_a * vde_combo_hist[slot]
                n_anchor_updates += 1

        if has_arrival:
            _joseph_spd_step(P_y, q_phi[slot], q_proc, obs_r, rls_init_p, 10.0, Py_x, ky)
            wy_fro_sq = 0.0
            for i in range(d_y):
                ei = e_y[i]
                for j in range(d_phi):
                    dw = step_scale * ei * ky[j]
                    nw = (1.0 - decay_to_prior) * (W_y[i, j] + dw) + decay_to_prior * W_y_prior[i, j]
                    W_y[i, j] = nw
                    dp = nw - W_y_prior[i, j]
                    wy_fro_sq += dp * dp
            if wy_fro_sq > max_fro_norm * max_fro_norm:
                sc_y = max_fro_norm / math.sqrt(wy_fro_sq)
                for i in range(d_y):
                    for j in range(d_phi):
                        W_y[i, j] = W_y_prior[i, j] + sc_y * (W_y[i, j] - W_y_prior[i, j])

            _joseph_spd_step(P_u, q_u1[slot], q_proc, obs_r, rls_init_p, 10.0, Pu_x, ku)
            wu_fro_sq = 0.0
            for i in range(r):
                eui = e_u[i]
                for j in range(d_u1):
                    dwu = step_scale * eui * ku[j]
                    nwu = (1.0 - decay_to_prior) * (W_u[i, j] + dwu) + decay_to_prior * W_u_prior[i, j]
                    W_u[i, j] = nwu
                    dpu = nwu - W_u_prior[i, j]
                    wu_fro_sq += dpu * dpu
            if wu_fro_sq > max_fro_norm * max_fro_norm:
                sc_u = max_fro_norm / math.sqrt(wu_fro_sq)
                for i in range(r):
                    for j in range(d_u1):
                        W_u[i, j] = W_u_prior[i, j] + sc_u * (W_u[i, j] - W_u_prior[i, j])

            for j in range(d_y):
                ns = 0.94 * sigma_y[j] + 0.06 * abs(e_y[j])
                sigma_y[j] = min(6.0, max(sigma_floor, ns))

    d_calib_t = 0.0
    d_surge_t = 0.0
    if use_fast_intra:
        for p in range(5):
            dp_tmp[p] = max(0.0, p_slow_row[p] - b_p_anchor[p])
        for ii in range(1, 5):
            kv = dp_tmp[ii]
            jj = ii - 1
            while jj >= 0 and dp_tmp[jj] > kv:
                dp_tmp[jj + 1] = dp_tmp[jj]
                jj -= 1
            dp_tmp[jj + 1] = kv
        p_cons_raw = 0.5 * (dp_tmp[2] + dp_tmp[3])
        p_cons = max(0.0, p_cons_raw - p_cons_deadzone)

        for g in range(4):
            dt_tmp[g] = max(0.0, thm_row[g] - b_t_anchor[g])
        for ii in range(1, 4):
            kv = dt_tmp[ii]
            jj = ii - 1
            while jj >= 0 and dt_tmp[jj] > kv:
                dt_tmp[jj + 1] = dt_tmp[jj]
                jj -= 1
            dt_tmp[jj + 1] = kv
        t_cons = max(0.0, 0.5 * (dt_tmp[1] + dt_tmp[2]) - t_cons_deadzone)

        for ii in range(1, 5):
            kv = vp_tmp[ii]
            jj = ii - 1
            while jj >= 0 and vp_tmp[jj] > kv:
                vp_tmp[jj + 1] = vp_tmp[jj]
                jj -= 1
            vp_tmp[jj + 1] = kv
        slope_cons = max(0.0, 0.5 * (vp_tmp[3] + vp_tmp[4]) - slope_eps)
        mom_gate = 1.0 if (anchor_frozen or wm_freeze_t or p_cons > 0.0) else 0.0
        ramp_coh_inst = (p_cons + 0.65 * t_cons + 1.5 * mom_gate * slope_cons) * coh_mult
        ramp_coh_t = 0.45 * ramp_coh_prev + 0.55 * ramp_coh_inst
        ramp_coh_prev = ramp_coh_t

        vde_exc = max(0.0, vde_combo_cur - b_vde_anchor - vde_deadzone)
        vde_acc_raw = (
            0.50 * max(0.0, p2_fast - p2_prev)
            + 0.30 * max(0.0, p1_fast - p1_prev)
            + 0.20 * max(0.0, p5_fast - p5_prev)
        )
        vde_acc = max(0.0, vde_acc_raw - vde_accel_deadzone)
        vde_rate_t = 0.45 * vde_rate_prev + 0.55 * (vde_exc + 1.4 * vde_acc)
        vde_rate_prev = vde_rate_t

        if rho > 0.0:
            if n_anchor_updates > 0:
                b_exc = min(4.5, max(0.0, b_r_anchor - prefix_ref_r))
                delta_cal = -prefix_alpha_r * b_exc
            else:
                delta_cal = 0.0
            sh12 = r_cur - ema12_r
            spike_exc = sh12 - spike_deadzone
            spike_damp = (
                (-spike_damp_w * spike_exc / (1.0 + 0.8 * p_cons_raw))
                if (spike_damp_w > 0.0 and spike_exc > 0.0)
                else 0.0
            )
            d_calib_t = rho * (delta_cal + spike_damp)

            surge_raw = surge_ramp_w * ramp_coh_t + surge_innov_w * innov_t + surge_vde_w * vde_rate_t
            if surge_raw > 0.0:
                cap_s = max(surge_cap, 1e-3)
                d_surge_t = rho * surge_scale_mult * cap_s * math.tanh(surge_raw / cap_s)

    # Push forecasts & history into depth-H circular FIFO
    for i in range(r):
        du_i = 0.0
        for j in range(d_u1):
            du_i += W_u[i, j] * u1_cur[j]
        du_i = min(3.0, max(-3.0, du_i))
        q_u_hat[slot, i] = u_fcast_row[i] + du_i

    for i in range(d_y):
        dy_i = 0.0
        for j in range(d_phi):
            dy_i += W_y[i, j] * phi_cur[j]
        dy_i = min(6.0, max(-6.0, dy_i))
        q_y_hat[slot, i] = y_fcast_row[i] + dy_i

    for j in range(d_phi):
        q_phi[slot, j] = phi_cur[j]
    for j in range(d_u1):
        q_u1[slot, j] = u1_cur[j]
    r_hist[slot] = r_base_t
    for p in range(5):
        p_slow_hist[slot, p] = p_slow_row[p]
        p_slow_prev[p] = p_slow_row[p]
    for g in range(4):
        thm_hist[slot, g] = thm_row[g]
    vde_combo_hist[slot] = vde_combo_cur

    state_f64[0] = b_r_anchor
    state_f64[1] = ema12_r
    state_f64[2] = b_vde_anchor
    state_f64[3] = p1_fast
    state_f64[4] = p2_fast
    state_f64[5] = p5_fast
    state_f64[6] = innov_prev
    state_f64[7] = ramp_coh_prev
    state_f64[8] = vde_rate_prev
    state_i64[0] = n_anchor_updates
    state_i64[1] = 1 if anchor_frozen else 0
    state_i64[2] = 1 if hot_start_bypass else 0
    state_i64[3] = n_s0_updates

    frozen_flag = 1 if (anchor_frozen or wm_freeze_t) else 0
    return d_calib_t, d_surge_t, frozen_flag, g_stat


@dataclass
class PCSGridStepResult:
    """Observable scalar outputs emitted for one 5 ms PCS grid cycle."""

    step_idx: int
    base_total_logit: float
    wm_res_logit: float
    v7_delta_calib: float
    v7_delta_surge: float
    total_logit: float
    res_energy: float
    dx_hat_mean: float
    anchor_frozen: int
    gate_stat: int


@dataclass
class PCSTTTStepResult:
    """Observable outputs & invariants for one Stage-C `WorldModelIntraTTT` chunk update."""

    n_params_updated: int
    delta_l2_norm: float
    loss_val: float
    reset_max_abs_diff: float


class _SingleStepV7State:
    """Pre-allocated persistent state for the single-step `v7` intrashot kernel."""

    def __init__(self, cfg: PhysTTWMConfig, warm_prior: Mapping[str, Any] | None = None) -> None:
        self.cfg = cfg
        r = int(cfg.fast_rank)
        d_y = L2_Y_DIM
        d_phi = d_y + r + 1
        d_u1 = r + 1
        h_steps = int(cfg.forecast_horizon_steps)

        if warm_prior is not None:
            self.W_y_prior = np.ascontiguousarray(warm_prior["W_y_prior"], dtype=np.float64)
            self.W_u_prior = np.ascontiguousarray(warm_prior["W_u_prior"], dtype=np.float64)
            self.sigma_y_prior = np.ascontiguousarray(warm_prior["sigma_y_prior"], dtype=np.float64)
        else:
            self.W_y_prior = np.zeros((d_y, d_phi), dtype=np.float64)
            self.W_u_prior = np.zeros((r, d_u1), dtype=np.float64)
            self.sigma_y_prior = np.full(d_y, max(float(cfg.surprise_sigma_floor), 0.35), dtype=np.float64)

        self.W_y = np.empty_like(self.W_y_prior)
        self.W_u = np.empty_like(self.W_u_prior)
        self.sigma_y = np.empty_like(self.sigma_y_prior)
        self.P_y = np.zeros((d_phi, d_phi), dtype=np.float64)
        self.P_u = np.zeros((d_u1, d_u1), dtype=np.float64)
        self.b_p_anchor = np.zeros(5, dtype=np.float64)
        self.b_t_anchor = np.zeros(4, dtype=np.float64)
        self.p_s_ema = np.zeros(5, dtype=np.float64)
        self.consec_slope = np.zeros(5, dtype=np.int32)
        self.p_slow_prev = np.zeros(5, dtype=np.float64)
        self.r_hist = np.zeros(h_steps, dtype=np.float64)
        self.p_slow_hist = np.zeros((h_steps, 5), dtype=np.float64)
        self.thm_hist = np.zeros((h_steps, 4), dtype=np.float64)
        self.vde_combo_hist = np.zeros(h_steps, dtype=np.float64)
        self.q_y_hat = np.zeros((h_steps, d_y), dtype=np.float64)
        self.q_u_hat = np.zeros((h_steps, r), dtype=np.float64)
        self.q_phi = np.zeros((h_steps, d_phi), dtype=np.float64)
        self.q_u1 = np.zeros((h_steps, d_u1), dtype=np.float64)
        self.state_f64 = np.zeros(9, dtype=np.float64)
        self.state_i64 = np.zeros(4, dtype=np.int64)

        # Reusable scratch buffers
        self.ch_healthy = np.ones(N_FEATURES_V5, dtype=np.int8)
        self.dp_tmp = np.zeros(5, dtype=np.float64)
        self.dt_tmp = np.zeros(4, dtype=np.float64)
        self.vp_tmp = np.zeros(5, dtype=np.float64)
        self.Py_x = np.zeros(d_phi, dtype=np.float64)
        self.ky = np.zeros(d_phi, dtype=np.float64)
        self.Pu_x = np.zeros(d_u1, dtype=np.float64)
        self.ku = np.zeros(d_u1, dtype=np.float64)
        self.y_cur = np.zeros(d_y, dtype=np.float64)
        self.phi_cur = np.zeros(d_phi, dtype=np.float64)
        self.u1_cur = np.zeros(d_u1, dtype=np.float64)
        self.e_y = np.zeros(d_y, dtype=np.float64)
        self.e_u = np.zeros(r, dtype=np.float64)
        self.z_y_pos_dead = np.zeros(d_y, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        cfg = self.cfg
        self.W_y[:] = self.W_y_prior
        self.W_u[:] = self.W_u_prior
        self.sigma_y[:] = np.maximum(self.sigma_y_prior, float(cfg.surprise_sigma_floor))
        self.P_y.fill(0.0)
        np.fill_diagonal(self.P_y, float(cfg.fast_rls_init_p))
        self.P_u.fill(0.0)
        np.fill_diagonal(self.P_u, float(cfg.fast_rls_init_p))
        self.b_p_anchor.fill(0.0)
        self.b_t_anchor.fill(0.0)
        self.p_s_ema.fill(0.0)
        self.consec_slope.fill(0)
        self.p_slow_prev.fill(0.0)
        self.r_hist.fill(0.0)
        self.p_slow_hist.fill(0.0)
        self.thm_hist.fill(0.0)
        self.vde_combo_hist.fill(0.0)
        self.q_y_hat.fill(0.0)
        self.q_u_hat.fill(0.0)
        self.q_phi.fill(0.0)
        self.q_u1.fill(0.0)
        self.state_f64.fill(0.0)
        self.state_i64.fill(0)


class PCSStreamingRunner:
    """True stateful per-5ms-step PCS wrapper around `PhysTTWMNet` + `OnlinePhysicsV5Extractor`.

    Maintains O(1) mirrored causal ring buffers (`L=24` TempCtx, `rf=9` multi-scale stem,
    `L=32` Block-1 & Block-2 attention windows, `L=67` Stage-C TTT window) and achieves
    `< 1e-4` numerical parity with offline `PhysTTWMNet` full-sequence evaluation.
    """

    def __init__(
        self,
        net: PhysTTWMNet,
        *,
        device: torch.device | str | None = None,
        source_scales: PhysicsSourceScales | None = None,
        tokamak_device: str = "EAST",
        warm_prior: Mapping[str, Any] | None = None,
    ) -> None:
        if getattr(net.tokenizer, "use_multiscale_ctx", False):
            raise NotImplementedError("PCSStreamingRunner requires use_multiscale_ctx=False")

        self.cfg: PhysTTWMConfig = net.cfg
        self.device: torch.device = (
            next(net.parameters()).device if device is None else torch.device(device)
        )
        self.net: PhysTTWMNet = net.to(self.device)
        self.net.eval()

        self.window_len: int = int(self.cfg.window_len)
        self.d_model: int = int(self.cfg.d_model)
        self.stride: int = int(self.cfg.stride)
        self.horizon_ms: int = int(self.cfg.horizon_ms)
        self.d_steps: int = max(1, math.ceil(float(self.horizon_ms) / float(self.stride)))
        self.tc_len: int = 24
        self.stem_rf: int = (int(self.net.stem.kernel_size) - 1) * max(self.net.stem.dilations) + 1
        self.ttt_overlap: int = self.window_len - 1
        self.ttt_chunk_steps: int = int(self.cfg.ttt_chunk_steps)
        self.ttt_total_len: int = self.ttt_overlap + self.ttt_chunk_steps  # 67

        # Exact delayed-forecast linear blend plan matching `_compute_alignment_plan`
        self._k_back_hi: int = (self.horizon_ms + self.stride - 1) // self.stride
        self._k_back_lo: int = self.horizon_ms // self.stride
        rem = (-self.horizon_ms) % self.stride
        self._w_hi: float = float(rem) / float(self.stride) if rem != 0 else 0.0
        self._w_lo: float = 1.0 - self._w_hi
        self._fifo_cap: int = max(self._k_back_hi + 2, 8)
        self._alpha_p: float = 1.0 - math.exp(-float(self.stride) / float(max(1.0, self.cfg.wm_persist_half_life_ms)))

        # Pre-cached last-step ALiBi biases for lengths 1..window_len (zero per-step alloc)
        slopes = self.net.stem.alibi_slopes.to(self.device)
        self._alibi_last: dict[int, torch.Tensor] = {
            L: build_causal_alibi_bias(L, self.window_len, slopes)[:, :, -1:, :].contiguous()
            for L in range(1, self.window_len + 1)
        }
        self._alibi_ttt_full: torch.Tensor = build_causal_alibi_bias(
            self.ttt_total_len, self.window_len, slopes
        ).contiguous()

        # Stage A: 1 kHz causal feature extractor
        self.extractor = OnlinePhysicsV5Extractor(
            source_scales=DEFAULT_SOURCE_SCALES if source_scales is None else source_scales,
            stride=self.stride,
            device=tokamak_device,
        )

        # Stage B: mirrored O(1) ring buffers (zero per-step shift/concat)
        self._s_ring = torch.zeros((1, 2 * self.tc_len, 6), dtype=torch.float32, device=self.device)
        self._stem_ring = torch.zeros(
            (N_TOKENS_V5, self.d_model, 2 * self.stem_rf), dtype=torch.float32, device=self.device
        )
        self._h_stem_ring = torch.zeros(
            (1, 2 * self.window_len, N_TOKENS_V5, self.d_model), dtype=torch.float32, device=self.device
        )
        self._h1_ring = torch.zeros(
            (1, 2 * self.window_len, N_TOKENS_V5, self.d_model), dtype=torch.float32, device=self.device
        )
        self._h1_ttt_ring = torch.zeros(
            (1, 2 * self.ttt_total_len, N_TOKENS_V5, self.d_model), dtype=torch.float32, device=self.device
        )
        self._dx_hat_fifo = torch.zeros(
            (1, self._fifo_cap, N_WM_CHANNELS), dtype=torch.float32, device=self.device
        )
        self._u_signed_p = torch.zeros((1, 1, N_WM_CHANNELS), dtype=torch.float32, device=self.device)
        self._u_abs_p = torch.zeros((1, 1, N_WM_CHANNELS), dtype=torch.float32, device=self.device)

        # Pre-allocated single-step input buffers
        self._x_in = torch.zeros((1, 1, N_FEATURES_V5), dtype=torch.float32, device=self.device)
        self._fm_in = torch.ones((1, 1, 3), dtype=torch.float32, device=self.device)
        self._dx_obs_in = torch.zeros((1, 1, N_WM_CHANNELS), dtype=torch.float32, device=self.device)
        self._valid_obs_in = torch.zeros((1, 1, N_WM_CHANNELS), dtype=torch.float32, device=self.device)

        # Stage B v7 single-step intrashot state
        self._v7_state = _SingleStepV7State(self.cfg, warm_prior=warm_prior)
        self._step_count: int = 0

        # Stage C TTT parameter handle & strict freeze of non-TTT weights
        self._ttt_params: list[torch.nn.Parameter] = WorldModelIntraTTT.select_ttt_params(self.net)
        self._ttt_param_count: int = int(sum(p.numel() for p in self._ttt_params))
        self.reset()

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def ttt_param_count(self) -> int:
        return self._ttt_param_count

    def reset(self) -> None:
        self.extractor.reset()
        self._s_ring.zero_()
        self._stem_ring.zero_()
        self._h_stem_ring.zero_()
        self._h1_ring.zero_()
        self._h1_ttt_ring.zero_()
        self._dx_hat_fifo.zero_()
        self._u_signed_p.zero_()
        self._u_abs_p.zero_()
        self._v7_state.reset()
        self._step_count = 0

    def get_h1_ttt_window(self) -> torch.Tensor:
        """Return contiguous `(1, 67, 6, d_model)` `Block-1` window for Stage C."""
        w = self.ttt_total_len
        if self._step_count < w:
            if self._step_count == 0:
                return self._h1_ttt_ring[:, :w].contiguous()
            # Left-pad with first available step if called before 67 steps
            valid = self._h1_ttt_ring[:, : self._step_count]
            pad = valid[:, :1].expand(1, w - self._step_count, N_TOKENS_V5, self.d_model)
            return torch.cat([pad, valid], dim=1).contiguous()
        last_idx = (self._step_count - 1) % w
        return self._h1_ttt_ring[:, last_idx + 1 : last_idx + 1 + w].contiguous()

    def step_stage_a(
        self,
        times_5: np.ndarray,
        raw23_5: np.ndarray,
        avail_5: np.ndarray | None = None,
        masks_5: Sequence[tuple[bool, bool, bool]] | None = None,
    ) -> PhysV5StepOutput:
        """Execute 5x 1 kHz `OnlinePhysicsV5Extractor.push()` ticks (one 5 ms PCS cycle)."""
        emitted: PhysV5StepOutput | None = None
        n_ticks = int(raw23_5.shape[0])
        for k in range(n_ticks):
            av_k = None if avail_5 is None else avail_5[k]
            mk_k = None if masks_5 is None else masks_5[k]
            out = self.extractor.push(float(times_5[k]), raw23_5[k], av_k, mk_k)
            if out is not None:
                emitted = out
        if emitted is None:
            raise RuntimeError(f"Expected 1 emitted PhysV5StepOutput over {n_ticks} 1 kHz ticks, got None")
        return emitted

    def _step_temp_ctx(self, s_path: torch.Tensor, s_glob: torch.Tensor, t: int, out_dtype: torch.dtype) -> torch.Tensor:
        """O(1) exact mirrored ring-buffer update matching `compute_causal_temp_ctx_torch`."""
        s_t = torch.cat([s_path.float(), s_glob.float().unsqueeze(-1)], dim=-1)  # (1, 1, 6)
        w = self.tc_len
        if t == 0:
            self._s_ring.copy_(s_t.expand(1, 2 * w, 6))
            win = self._s_ring[:, :w]
        else:
            idx = (t - 1) % w
            self._s_ring[:, idx : idx + 1] = s_t
            self._s_ring[:, idx + w : idx + w + 1] = s_t
            win = self._s_ring[:, idx + 1 : idx + 1 + w]

        cur = s_t[:, 0, :]
        delta_20 = cur - win[:, -5, :]  # d_lag = 4 -> index -1 - 4 = -5
        max_80 = win[:, -16:, :].amax(dim=1)
        mean_s = win[:, -6:, :].mean(dim=1)
        mean_l = win.mean(dim=1)
        sust = mean_s - mean_l
        return torch.cat([cur, delta_20, max_80, sust], dim=-1).unsqueeze(1).to(dtype=out_dtype)

    def _step_stem(self, h0_t: torch.Tensor, t: int) -> torch.Tensor:
        """O(1) exact single-step `CausalMultiScaleStemV5` matching offline `stem(h0)`."""
        stem = self.net.stem
        x_norm = stem.in_norm(h0_t)  # (1, 1, 6, d)
        xc_t = x_norm[0, 0].float().unsqueeze(-1)  # (6, d, 1)
        rf = self.stem_rf
        if t == 0:
            self._stem_ring.copy_(xc_t.expand(N_TOKENS_V5, self.d_model, 2 * rf))
            win = self._stem_ring[:, :, :rf]
        else:
            idx = (t - 1) % rf
            self._stem_ring[:, :, idx : idx + 1] = xc_t
            self._stem_ring[:, :, idx + rf : idx + rf + 1] = xc_t
            win = self._stem_ring[:, :, idx + 1 : idx + 1 + rf]

        win_dt = win.to(dtype=x_norm.dtype)
        k_sz = int(stem.kernel_size)
        branch_outs: list[torch.Tensor] = []
        for conv, dil in zip(stem.dw_branches, stem.dilations):
            span = (k_sz - 1) * int(dil) + 1
            branch_outs.append(conv(win_dt[:, :, -span:]))  # (6, d, 1)

        cat = torch.cat(branch_outs, dim=1).squeeze(-1).unsqueeze(0).unsqueeze(0)  # (1, 1, 6, 3*d)
        fused = stem.act(stem.pw_fuse(cat))
        gated = fused * torch.sigmoid(stem.gate_proj(x_norm))
        return stem.out_norm(h0_t + gated)

    def _push_and_view(self, ring: torch.Tensor, val_t: torch.Tensor, w: int, t: int) -> torch.Tensor:
        idx = t % w
        ring[:, idx : idx + 1] = val_t.float()
        ring[:, idx + w : idx + w + 1] = val_t.float()
        if t < w:
            return ring[:, : t + 1]
        return ring[:, idx + 1 : idx + 1 + w]

    def _compute_delayed_dx_hat(self, dx_hat_t: torch.Tensor, t: int) -> torch.Tensor:
        cap = self._fifo_cap
        self._dx_hat_fifo[:, t % cap] = dx_hat_t[:, 0].float()
        if t < self.d_steps:
            return torch.zeros((1, 1, N_WM_CHANNELS), dtype=dx_hat_t.dtype, device=self.device)
        lo_val = self._dx_hat_fifo[:, (t - self._k_back_hi) % cap : (t - self._k_back_hi) % cap + 1]
        if self._k_back_hi == self._k_back_lo or self._w_hi == 0.0:
            return lo_val.to(dtype=dx_hat_t.dtype)
        hi_val = self._dx_hat_fifo[:, (t - self._k_back_lo) % cap : (t - self._k_back_lo) % cap + 1]
        return (self._w_lo * lo_val + self._w_hi * hi_val).to(dtype=dx_hat_t.dtype)

    def _step_wm_residual_diag(
        self,
        dx_obs_t: torch.Tensor,
        valid_obs_t: torch.Tensor,
        dx_hat_del_t: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        head = self.net.head
        v_m = valid_obs_t.float().clamp(0.0, 1.0)
        e_wm = v_m * (dx_obs_t.float() - dx_hat_del_t.float())
        sc = head.wm_scale_quiet.to(device=self.device, dtype=torch.float32).clamp_min(head.wm_scale_floor)
        sat = float(head.wm_sat_cap)
        u_signed = v_m * (sat * torch.tanh(e_wm / (sat * sc[None, None, :])))
        u_abs = u_signed.abs()

        ap = self._alpha_p
        self._u_signed_p.mul_(1.0 - ap).add_(u_signed, alpha=ap)
        self._u_abs_p.mul_(1.0 - ap).add_(u_abs, alpha=ap)

        mu_q = head.wm_u_quiet_mean.to(device=self.device, dtype=torch.float32)[None, None, :]
        excess_c = v_m * F.relu(self._u_abs_p - mu_q)
        n_valid = v_m.sum(dim=-1)
        has_obs = (n_valid > 0.0).to(dtype=torch.float32)
        res_energy = has_obs * torch.sqrt((excess_c.pow(2).sum(dim=-1) / n_valid.clamp_min(1.0)).clamp_min(0.0) + 1e-8)

        gmat = head.wm_group_mat.to(device=self.device, dtype=torch.float32)
        g_counts = torch.matmul(v_m, gmat)
        g_has = (g_counts > 0.0).to(dtype=torch.float32)
        group_scores = g_has * (torch.matmul(excess_c, gmat) / g_counts.clamp_min(1.0))

        return {
            "e_wm": e_wm,
            "u_signed_persist": self._u_signed_p.clone(),
            "u_abs_persist": self._u_abs_p.clone(),
            "e_signed_norm": self._u_signed_p.clone(),
            "e_abs_norm": excess_c,
            "res_energy": res_energy,
            "group_scores": group_scores,
            "has_obs": has_obs,
        }

    def step_stage_b(
        self,
        x65: np.ndarray,
        fault_masks: np.ndarray,
        *,
        dx_obs: np.ndarray | None = None,
        valid_obs: np.ndarray | None = None,
        use_wm_residual: bool = False,
        apply_v7_intrashot: bool = True,
        amp_dtype: torch.dtype | None = None,
    ) -> PCSGridStepResult:
        """Execute ONE 5 ms stateful neural forward + single-step `v7` intrashot update."""
        t = self._step_count
        self._x_in[0, 0].copy_(torch.as_tensor(x65, dtype=torch.float32))
        self._fm_in[0, 0].copy_(torch.as_tensor(fault_masks, dtype=torch.float32))

        has_wm_obs = use_wm_residual and (dx_obs is not None) and (valid_obs is not None)
        if has_wm_obs:
            assert dx_obs is not None and valid_obs is not None
            self._dx_obs_in[0, 0].copy_(torch.as_tensor(dx_obs, dtype=torch.float32))
            self._valid_obs_in[0, 0].copy_(torch.as_tensor(valid_obs, dtype=torch.float32))

        use_amp = (amp_dtype is not None) and (self.device.type == "cuda")
        with (
            torch.inference_mode(),
            torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp),
        ):
            basis_dict = self.net.tokenizer.encode_universal_basis_and_prior(
                self._x_in, fault_masks=self._fm_in, slow_mono_delta=None
            )
            tc_t = self._step_temp_ctx(basis_dict["s_path"], basis_dict["s_glob"], t, self._x_in.dtype)
            h0_t = self.net.tokenizer.build_tokens(basis_dict, tc_t)
            h_stem_t = self._step_stem(h0_t, t)

            h_stem_win = self._push_and_view(self._h_stem_ring, h_stem_t, self.window_len, t)
            cur_len = int(h_stem_win.shape[1])
            alibi_last = self._alibi_last[cur_len]

            h1_t = self.net.block1.forward_last_step(
                h_stem_win.to(dtype=h_stem_t.dtype), alibi_last, active_rank=0, use_slow_gate=False
            )
            h1_win = self._push_and_view(self._h1_ring, h1_t, self.window_len, t)
            self._push_and_view(self._h1_ttt_ring, h1_t, self.ttt_total_len, t)

            h2_t = self.net.block2.forward_last_step(
                h1_win.to(dtype=h1_t.dtype), alibi_last, active_rank=0, use_slow_gate=False
            )
            dx_hat_t, _ = self.net.wm_head(h2_t)
            dx_hat_del_t = self._compute_delayed_dx_hat(dx_hat_t, t)

            if has_wm_obs:
                pre_diag = self._step_wm_residual_diag(self._dx_obs_in, self._valid_obs_in, dx_hat_del_t)
                dec = self.net.head(
                    h2_t,
                    basis_dict,
                    tc_t,
                    dx_obs=self._dx_obs_in,
                    valid_obs=self._valid_obs_in,
                    dx_hat_delayed=dx_hat_del_t,
                    precomputed_res_diag=pre_diag,
                    use_slow_head=False,
                    use_wm_residual=True,
                )
            else:
                dec = self.net.head(
                    h2_t,
                    basis_dict,
                    tc_t,
                    use_slow_head=False,
                    use_wm_residual=False,
                )

            clip_v = float(self.cfg.logit_clip)
            base_logit_t = dec["base_total_logit"][0, 0].float().clamp(-clip_v, clip_v)
            wm_res_t = dec["wm_res_logit"][0, 0].float()
            res_energy_t = dec["res_energy"][0, 0].float()
            dx_hat_mean_t = dx_hat_t.float().mean()

            if apply_v7_intrashot:
                p_slow_t = dec["p_monotone_skip"].float()
                r_t = base_logit_t.view(1, 1)
                u_t, u_fc_t, _, y_fc_t = self.net.intra_engine.extract_latent_and_forecasts(
                    h1_t.float(), p_slow_t, r_t
                )
                # Single packed host transfer instead of 6 separate `.item()` syncs!
                packed_host = (
                    torch.cat(
                        [
                            base_logit_t.view(1),
                            wm_res_t.view(1),
                            res_energy_t.view(1),
                            dx_hat_mean_t.view(1),
                            p_slow_t[0, 0],
                            dec["thm_contrib"][0, 0].float(),
                            u_t[0, 0].float(),
                            u_fc_t[0, 0].float(),
                            y_fc_t[0, 0].float(),
                        ],
                        dim=0,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
            else:
                packed_host = (
                    torch.stack([base_logit_t, wm_res_t, res_energy_t, dx_hat_mean_t])
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )

        base_logit = float(packed_host[0])
        wm_res_logit = float(packed_host[1])
        res_energy = float(packed_host[2])
        dx_hat_mean = float(packed_host[3])

        d_calib = 0.0
        d_surge = 0.0
        anchor_frz = 0
        gate_stat = 0

        if apply_v7_intrashot:
            r_dim = int(self.net.intra_engine.fast_rank)
            off = 4
            p_slow_np = np.ascontiguousarray(packed_host[off : off + N_PATHWAYS])
            off += N_PATHWAYS
            thm_np = np.ascontiguousarray(packed_host[off : off + N_THEOREM_GROUPS])
            off += N_THEOREM_GROUPS
            u_np = np.ascontiguousarray(packed_host[off : off + r_dim])
            off += r_dim
            u_fc_np = np.ascontiguousarray(packed_host[off : off + r_dim])
            off += r_dim
            y_fc_np = np.ascontiguousarray(packed_host[off : off + L2_Y_DIM])

            x_f64 = np.ascontiguousarray(x65, dtype=np.float64)
            fm_f64 = np.ascontiguousarray(np.clip(np.where(np.isfinite(fault_masks), fault_masks, 0.0), 0.0, 1.0), dtype=np.float64)
            coh_val = float(np.clip(x_f64[IDX_FEAT_COHERENCE], 0.0, 4.0))
            st = self._v7_state
            cfg = self.cfg
            d_calib, d_surge, anchor_frz, gate_stat = _wm_v7_intrashot_step(
                t,
                x_f64,
                fm_f64,
                base_logit,
                p_slow_np,
                thm_np,
                coh_val,
                u_np,
                y_fc_np,
                u_fc_np,
                res_energy,
                -1,
                _BT_MASK_IDX_NP,
                _CIII_MASK_IDX_NP,
                _MIR_MASK_IDX_NP,
                _V7_P1_IDX_NP,
                _V7_P2_IDX_NP,
                _V7_P5_IDX_NP,
                True,
                int(cfg.forecast_horizon_steps),
                int(cfg.fast_prefix_steps),
                int(cfg.fast_ramp_start),
                int(cfg.fast_ramp_steps),
                float(cfg.fast_v7_quiet_gate),
                float(cfg.wm_anchor_freeze_thr),
                float(cfg.fast_v7_slope_eps),
                int(cfg.fast_v7_slope_consec_min),
                int(cfg.fast_v7_slope_path_min),
                float(cfg.fast_prefix_alpha_r),
                float(cfg.fast_prefix_ref_r),
                float(cfg.fast_spike_damp_w),
                float(cfg.fast_spike_deadzone),
                float(cfg.fast_v7_anchor_eta_early),
                float(cfg.fast_v7_anchor_eta_late),
                float(cfg.fast_v7_deadzone_low),
                float(cfg.fast_v7_p_cons_deadzone),
                float(cfg.fast_v7_t_cons_deadzone),
                float(cfg.fast_v7_vde_deadzone),
                float(cfg.fast_v7_vde_accel_deadzone),
                float(cfg.fast_v7_surge_ramp_w),
                float(cfg.fast_v7_surge_innov_w),
                float(cfg.fast_v7_surge_vde_w),
                float(cfg.fast_v7_surge_cap),
                1.0,
                float(cfg.fast_r_guard),
                float(cfg.fast_hot_start_gate),
                float(cfg.fast_coh_guard),
                float(cfg.fast_tau_stat),
                float(cfg.fast_delta_r_stat),
                float(cfg.fast_rls_lambda),
                float(cfg.fast_rls_init_p),
                float(cfg.fast_rls_obs_noise),
                float(cfg.fast_step_scale),
                float(cfg.fast_decay_to_prior),
                float(cfg.fast_max_fro_norm),
                float(cfg.surprise_sigma_floor),
                float(cfg.surprise_ema_alpha),
                st.W_y_prior,
                st.W_u_prior,
                st.W_y,
                st.W_u,
                st.sigma_y,
                st.P_y,
                st.P_u,
                st.b_p_anchor,
                st.b_t_anchor,
                st.p_s_ema,
                st.consec_slope,
                st.p_slow_prev,
                st.r_hist,
                st.p_slow_hist,
                st.thm_hist,
                st.vde_combo_hist,
                st.q_y_hat,
                st.q_u_hat,
                st.q_phi,
                st.q_u1,
                st.state_f64,
                st.state_i64,
                st.ch_healthy,
                st.dp_tmp,
                st.dt_tmp,
                st.vp_tmp,
                st.Py_x,
                st.ky,
                st.Pu_x,
                st.ku,
                st.y_cur,
                st.phi_cur,
                st.u1_cur,
                st.e_y,
                st.e_u,
                st.z_y_pos_dead,
            )

        clip_v = float(self.cfg.logit_clip)
        after_calib = float(np.clip(base_logit + d_calib, -clip_v, clip_v))
        total_logit = float(np.clip(after_calib + wm_res_logit + d_surge, -clip_v, clip_v))
        self._step_count += 1

        return PCSGridStepResult(
            step_idx=t,
            base_total_logit=base_logit,
            wm_res_logit=wm_res_logit,
            v7_delta_calib=float(d_calib),
            v7_delta_surge=float(d_surge),
            total_logit=total_logit,
            res_energy=res_energy,
            dx_hat_mean=dx_hat_mean,
            anchor_frozen=int(anchor_frz),
            gate_stat=int(gate_stat),
        )

    def step_stage_c_ttt_update(
        self,
        h1_win67: torch.Tensor,
        dx_obs_win: torch.Tensor,
        valid_obs_win: torch.Tensor,
        *,
        amp_dtype: torch.dtype | None = None,
        restore_weights: bool = True,
    ) -> PCSTTTStepResult:
        """Execute worst-case `WorldModelIntraTTT` chunk update over exact `69,972` Block-2 params.

        Matches `WorldModelIntraTTT.run_shot` (`phys_transformer_wm.py:3828-3882`):
          `(1, 67, 6, 64)` -> `block2` -> slice `[:, 31:]` (`36` steps) -> `wm_head` ->
          `_align_tail_fast_torch` -> masked heteroscedastic Huber loss -> `.backward()` ->
          `_foreach` L2-anchored clipped SGD -> byte-exact `0.0` restoration in `finally:`.
        """
        cfg = self.cfg
        ttt_params = self._ttt_params
        ttt_ids = {id(p) for p in ttt_params}

        # Freeze everything except the exact 69,972 shared Block-2 TTT params (wm_head stays frozen!)
        saved_req_grad: list[tuple[torch.nn.Parameter, bool]] = []
        for p in self.net.parameters():
            saved_req_grad.append((p, bool(p.requires_grad)))
            is_ttt = id(p) in ttt_ids
            p.requires_grad_(is_ttt)
            if is_ttt:
                p.grad = None

        snapshot = [p.detach().clone() for p in ttt_params]
        self.net.eval()

        h1_in = h1_win67.to(device=self.device, dtype=torch.float32)
        dx_in = dx_obs_win.to(device=self.device, dtype=torch.float32)
        val_in = valid_obs_win.to(device=self.device, dtype=torch.float32)
        seq_total = int(h1_in.shape[1])
        alibi = (
            self._alibi_ttt_full
            if seq_total == self.ttt_total_len
            else build_causal_alibi_bias(seq_total, self.window_len, self.net.stem.alibi_slopes.to(self.device))
        )
        n_obs_steps = int(dx_in.shape[1])
        qm = torch.ones((1, n_obs_steps), dtype=torch.float32, device=self.device)
        use_amp = (amp_dtype is not None) and (self.device.type == "cuda")

        n_params_updated = 0
        delta_l2_norm = 0.0
        loss_val = 0.0
        reset_max_abs_diff = 0.0

        try:
            with torch.enable_grad():
                with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                    h2_ctx, _, _ = self.net.block2(
                        h1_in, alibi, active_rank=0, use_slow_gate=False, return_pathway_attn=False
                    )
                    h2_win = h2_ctx[:, self.ttt_overlap :]
                    dx_w, lv_w = self.net.wm_head(h2_win)

                dxlv_del = _align_tail_fast_torch(
                    torch.cat([dx_w.float(), lv_w.float()], dim=-1),
                    int(cfg.horizon_ms),
                    int(cfg.stride),
                    self.d_steps,
                )
                dx_del_t, lv_del_t = dxlv_del.split(N_WM_CHANNELS, dim=-1)
                l_world = compute_world_model_loss(
                    dx_del_t[:, :n_obs_steps],
                    lv_del_t[:, :n_obs_steps],
                    dx_in,
                    val_in,
                    huber_delta=float(cfg.world_huber_delta),
                    log_var_min=float(cfg.world_log_var_min),
                    step_weights=qm,
                    check_empty=False,
                )
                loss_val = float(l_world.detach().item())
                l_world.backward()

                act_p = [p for p in ttt_params if p.grad is not None]
                act_g = [p.grad for p in act_p if p.grad is not None]
                if act_p:
                    lam_anc = float(cfg.ttt_lambda_anchor)
                    grad_clip = float(cfg.ttt_grad_clip)
                    ttt_lr = float(cfg.ttt_lr)
                    snap_map = {id(p): s for p, s in zip(ttt_params, snapshot)}
                    with torch.no_grad():
                        if lam_anc > 0.0:
                            act_s = [snap_map[id(p)] for p in act_p]
                            diffs = torch._foreach_sub(act_p, act_s)
                            torch._foreach_add_(act_g, diffs, alpha=lam_anc)
                        torch._foreach_clamp_min_(act_g, -grad_clip)
                        torch._foreach_clamp_max_(act_g, grad_clip)
                        torch._foreach_sub_(act_p, act_g, alpha=ttt_lr)
                        torch._foreach_zero_(act_g)
                        diffs_fin = torch._foreach_sub(ttt_params, snapshot)
                        tot_sq = torch.stack([d.pow(2).sum() for d in diffs_fin]).sum()
                        delta_l2_norm = math.sqrt(max(0.0, float(tot_sq.item())))
                    n_params_updated = int(sum(p.numel() for p in act_p))
        finally:
            with torch.no_grad():
                if restore_weights:
                    torch._foreach_copy_(ttt_params, snapshot)
                    diffs_rst = torch._foreach_sub(ttt_params, snapshot)
                    reset_max_abs_diff = float(max(float(d.abs().max().item()) for d in diffs_rst))
                for p, orig_rg in saved_req_grad:
                    p.requires_grad_(orig_rg)
                    p.grad = None

        return PCSTTTStepResult(
            n_params_updated=n_params_updated,
            delta_l2_norm=delta_l2_norm,
            loss_val=loss_val,
            reset_max_abs_diff=reset_max_abs_diff,
        )

    def verify_numerical_parity(
        self,
        X_seq: np.ndarray,
        fm_seq: np.ndarray,
        *,
        dx_obs_seq: np.ndarray | None = None,
        valid_obs_seq: np.ndarray | None = None,
        tol: float = 1e-4,
    ) -> dict[str, Any]:
        """Verify step-by-step streaming parity (`max_abs_diff < tol`) vs offline `PhysTTWMNet`."""
        seq_len = int(X_seq.shape[0])
        if seq_len == 0:
            raise ValueError("X_seq must be non-empty")

        self.net.eval()
        self.reset()
        use_wm = (dx_obs_seq is not None) and (valid_obs_seq is not None)

        xt = torch.from_numpy(np.asarray(X_seq, dtype=np.float32)[None, :, :]).to(self.device)
        fmt = torch.from_numpy(np.asarray(fm_seq, dtype=np.float32)[None, :, :]).to(self.device)
        dx_ot = (
            torch.from_numpy(np.asarray(dx_obs_seq, dtype=np.float32)[None, :, :]).to(self.device)
            if use_wm
            else None
        )
        v_ot = (
            torch.from_numpy(np.asarray(valid_obs_seq, dtype=np.float32)[None, :, :]).to(self.device)
            if use_wm
            else None
        )

        # Offline full-sequence forward pass
        with torch.inference_mode():
            off_out = self.net(
                xt,
                fault_masks=fmt,
                dx_obs=dx_ot,
                valid_obs=v_ot,
                active_rank_b2=0,
                use_slow_head=False,
                use_wm_residual=use_wm,
                return_world_model=True,
            )
            clip_v = float(self.cfg.logit_clip)
            off_base = off_out["base_total_logit"][0].float().clamp(-clip_v, clip_v).cpu().numpy().astype(np.float64)
            off_wm_res = off_out["wm_res_logit"][0].float().cpu().numpy().astype(np.float64)
            off_res_e = off_out["res_energy"][0].float().cpu().numpy().astype(np.float64)
            off_dx_mean = off_out["dx_hat"][0].float().mean(dim=-1).cpu().numpy().astype(np.float64)
            off_p_slow = off_out["p_monotone_skip"][0].float().cpu().numpy().astype(np.float64)
            off_thm = off_out["thm_contrib"][0].float().cpu().numpy().astype(np.float64)
            h1_off = off_out["h1"]

        warm_prior_dict = {
            "W_y_prior": self._v7_state.W_y_prior,
            "W_u_prior": self._v7_state.W_u_prior,
            "sigma_y_prior": self._v7_state.sigma_y_prior,
            "b_ref_p_prior": np.zeros(N_PATHWAYS, dtype=np.float64),
        }
        coh_arr = np.clip(np.asarray(X_seq[:, IDX_FEAT_COHERENCE], dtype=np.float64), 0.0, 4.0)
        cfg_v7 = copy.deepcopy(self.cfg)
        cfg_v7.use_fast_intra = True
        off_v7 = apply_wm_v7_intrashot(
            self.net,
            np.asarray(X_seq, dtype=np.float32),
            np.asarray(fm_seq, dtype=np.float32),
            h1_off,
            off_base,
            off_p_slow,
            off_thm,
            coh_arr,
            off_res_e,
            cfg_v7,
            warm_prior_dict,
            p_slow_t=off_out["p_monotone_skip"],
            r_base_t=off_out["base_total_logit"].clamp(-clip_v, clip_v),
        )
        off_after_calib = np.clip(off_base + np.asarray(off_v7["delta_path_calib"], dtype=np.float64), -clip_v, clip_v)
        off_total_v7 = np.clip(
            off_after_calib + off_wm_res + np.asarray(off_v7["delta_intra_surge"], dtype=np.float64),
            -clip_v,
            clip_v,
        )

        # Streaming step-by-step pass
        self.reset()
        st_base = np.empty(seq_len, dtype=np.float64)
        st_wm_res = np.empty(seq_len, dtype=np.float64)
        st_dx_mean = np.empty(seq_len, dtype=np.float64)
        st_total_v7 = np.empty(seq_len, dtype=np.float64)
        for t in range(seq_len):
            res = self.step_stage_b(
                X_seq[t],
                fm_seq[t],
                dx_obs=(None if dx_obs_seq is None else dx_obs_seq[t]),
                valid_obs=(None if valid_obs_seq is None else valid_obs_seq[t]),
                use_wm_residual=use_wm,
                apply_v7_intrashot=True,
                amp_dtype=None,
            )
            st_base[t] = res.base_total_logit
            st_wm_res[t] = res.wm_res_logit
            st_dx_mean[t] = res.dx_hat_mean
            st_total_v7[t] = res.total_logit

        diff_base = float(np.max(np.abs(st_base - off_base)))
        diff_wm_res = float(np.max(np.abs(st_wm_res - off_wm_res)))
        diff_dx_mean = float(np.max(np.abs(st_dx_mean - off_dx_mean)))
        diff_total_v7 = float(np.max(np.abs(st_total_v7 - off_total_v7)))
        max_all = max(diff_base, diff_wm_res, diff_dx_mean, diff_total_v7)
        return {
            "seq_len": seq_len,
            "tol": float(tol),
            "max_abs_diff_base_logit": diff_base,
            "max_abs_diff_wm_res_logit": diff_wm_res,
            "max_abs_diff_dx_hat_mean": diff_dx_mean,
            "max_abs_diff_v7_total_logit": diff_total_v7,
            "max_abs_diff": max_all,
            "passed": bool(max_all < tol),
        }


def _load_real_or_synthetic_1khz_stream(
    n_grid_steps: int,
    *,
    stride: int = 5,
    seed: int = 137,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[bool, bool, bool]], str]:
    """Load real 1 kHz 23-channel EAST HDF5 signal (tiled smoothly if needed), with deterministic fallback."""
    n_raw_req = int(n_grid_steps) * int(stride)
    fallback_tag = "no_eligible_shot"
    try:
        s2_ids = load_east_splits()["S2_ext2593"]
        for sid in s2_ids[:8]:
            sig = read_signals("EAST", int(sid))
            if len(sig.times) >= 1000:
                raw_base = np.asarray(sig.values, dtype=np.float64)
                av_base = np.asarray(sig.available, dtype=np.bool_)
                bt_m = np.asarray(sig.masks["bt_valid"], dtype=np.bool_)
                ci_m = np.asarray(sig.masks["ciii_valid"], dtype=np.bool_)
                mi_m = np.asarray(sig.masks["mir_active"], dtype=np.bool_)
                n_src = len(raw_base)
                reps = (n_raw_req + n_src - 1) // n_src
                raw = np.tile(raw_base, (reps, 1))[:n_raw_req].copy()
                avail = np.tile(av_base, (reps, 1))[:n_raw_req].copy()
                bt_t = np.tile(bt_m, reps)[:n_raw_req]
                ci_t = np.tile(ci_m, reps)[:n_raw_req]
                mi_t = np.tile(mi_m, reps)[:n_raw_req]
                times = float(sig.times[0]) + np.arange(n_raw_req, dtype=np.float64) * 1e-3
                masks = [(bool(bt_t[i]), bool(ci_t[i]), bool(mi_t[i])) for i in range(n_raw_req)]
                return times, raw, avail, masks, f"EAST_HDF5_shot_{int(sid)}_1kHz"
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        fallback_tag = type(exc).__name__

    rng = np.random.default_rng(int(seed))
    times = 1.0 + np.arange(n_raw_req, dtype=np.float64) * 1e-3
    raw = np.zeros((n_raw_req, N_WM_CHANNELS), dtype=np.float64)
    raw[:, _RAW23_TO_IDX["Bt"]] = 2.4 + rng.normal(0.0, 0.01, n_raw_req)
    raw[:, _RAW23_TO_IDX["ip"]] = 400_000.0 + rng.normal(0.0, 2_000.0, n_raw_req)
    raw[:, _RAW23_TO_IDX["v_loop"]] = 0.8 + rng.normal(0.0, 0.05, n_raw_req)
    raw[:, _RAW23_TO_IDX["ne_nG"]] = 0.45 + rng.normal(0.0, 0.02, n_raw_req)
    raw[:, _RAW23_TO_IDX["qa_proxy"]] = 4.2 + rng.normal(0.0, 0.05, n_raw_req)
    raw[:, _RAW23_TO_IDX["sxr_mean"]] = 1.5 + rng.normal(0.0, 0.05, n_raw_req)
    raw[:, _RAW23_TO_IDX["xuv_var"]] = 0.25 + np.abs(rng.normal(0.0, 0.02, n_raw_req))
    raw[:, _RAW23_TO_IDX["xuv_ratio"]] = 1.1 + rng.normal(0.0, 0.05, n_raw_req)
    raw[:, _RAW23_TO_IDX["CIII"]] = 0.6 + rng.normal(0.0, 0.03, n_raw_req)
    raw[:, _RAW23_TO_IDX["Mir_VV"]] = rng.normal(0.0, 0.05, n_raw_req)
    raw[:, _RAW23_TO_IDX["Mir_avg_amp"]] = 1.0 + np.abs(rng.normal(0.0, 0.1, n_raw_req))
    raw[:, _RAW23_TO_IDX["Mir_avg_fre"]] = 3000.0 + rng.normal(0.0, 100.0, n_raw_req)
    raw[:, _RAW23_TO_IDX["n=1 amplitude"]] = 0.05 + np.abs(rng.normal(0.0, 0.005, n_raw_req))
    raw[:, _RAW23_TO_IDX["dy_a"]] = rng.normal(0.0, 0.2, n_raw_req)
    raw[:, _RAW23_TO_IDX["dx_a"]] = rng.normal(0.0, 0.2, n_raw_req)
    avail = np.ones((n_raw_req, N_WM_CHANNELS), dtype=np.bool_)
    masks = [(True, True, True)] * n_raw_req
    return times, raw, avail, masks, f"synthetic_1kHz_fallback({fallback_tag})"


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _profile_mode_limiter(
    runner: PCSStreamingRunner,
    times_raw: np.ndarray,
    raw23: np.ndarray,
    avail: np.ndarray,
    masks: Sequence[tuple[bool, bool, bool]],
    dx_obs_sample: np.ndarray,
    valid_obs_sample: np.ndarray,
    *,
    amp_dtype: torch.dtype | None,
    n_profile_steps: int = 80,
) -> dict[str, Any]:
    """Unreported profiling pass to name the true resource/code-path limiter (`benchmark-checklist` Q1)."""
    stride = runner.stride
    runner.reset()
    # Warmup to fill L=32 ring buffer
    for i in range(40):
        s0, s1 = i * stride, (i + 1) * stride
        so = runner.step_stage_a(times_raw[s0:s1], raw23[s0:s1], avail[s0:s1], masks[s0:s1])
        runner.step_stage_b(
            so.x,
            so.fault_masks,
            dx_obs=dx_obs_sample,
            valid_obs=valid_obs_sample,
            use_wm_residual=True,
            apply_v7_intrashot=True,
            amp_dtype=amp_dtype,
        )

    _sync_device(runner.device)
    t_a_ms: list[float] = []
    t_b_host_ms: list[float] = []
    t_b_gpu_kernel_ms: list[float] = []

    for j in range(n_profile_steps):
        idx = 40 + j
        s0, s1 = idx * stride, (idx + 1) * stride
        ta0 = time.perf_counter()
        so = runner.step_stage_a(times_raw[s0:s1], raw23[s0:s1], avail[s0:s1], masks[s0:s1])
        ta1 = time.perf_counter()
        t_a_ms.append((ta1 - ta0) * 1000.0)

        if runner.device.type == "cuda":
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            _sync_device(runner.device)
            tb0 = time.perf_counter()
            ev_s.record()
            runner.step_stage_b(
                so.x,
                so.fault_masks,
                dx_obs=dx_obs_sample,
                valid_obs=valid_obs_sample,
                use_wm_residual=True,
                apply_v7_intrashot=True,
                amp_dtype=amp_dtype,
            )
            ev_e.record()
            _sync_device(runner.device)
            tb1 = time.perf_counter()
            t_b_host_ms.append((tb1 - tb0) * 1000.0)
            t_b_gpu_kernel_ms.append(float(ev_s.elapsed_time(ev_e)))
        else:
            tb0 = time.perf_counter()
            runner.step_stage_b(
                so.x,
                so.fault_masks,
                dx_obs=dx_obs_sample,
                valid_obs=valid_obs_sample,
                use_wm_residual=True,
                apply_v7_intrashot=True,
                amp_dtype=None,
            )
            tb1 = time.perf_counter()
            t_b_host_ms.append((tb1 - tb0) * 1000.0)

    a_med = float(np.median(t_a_ms))
    b_med = float(np.median(t_b_host_ms))
    if runner.device.type == "cuda":
        k_med = float(np.median(t_b_gpu_kernel_ms))
        gpu_busy_frac = min(1.0, k_med / max(b_med, 1e-6))
        if b_med > 2.0 * a_med and k_med <= b_med:
            limiter = (
                "Python/PyTorch eager small-kernel launch & host-sync overhead on batch=1 L=32 d=64 "
                f"(Stage B wall p50={b_med:.3f} ms, CUDA event span={k_med:.3f} ms, "
                f"Stage A Numba p50={a_med:.3f} ms; ~69.9K Block-2 weights = 280 KB fit inside GPU L2)"
            )
        else:
            limiter = f"Mixed CPU Stage A ({a_med:.3f} ms) + GPU Stage B ({b_med:.3f} ms)"
        return {
            "stage_a_profile_p50_ms": a_med,
            "stage_b_profile_wall_p50_ms": b_med,
            "stage_b_cuda_event_p50_ms": k_med,
            "gpu_event_to_wall_ratio": gpu_busy_frac,
            "identified_limiter": limiter,
        }

    limiter = (
        f"CPU PyTorch eager small-GEMM/attention dispatch in Stage B (p50={b_med:.3f} ms) vs "
        f"Stage A Numba 1 kHz extractor (p50={a_med:.3f} ms); tiny (1, 32, 6, 64) tensors stay L1/L2-resident"
    )
    return {
        "stage_a_profile_p50_ms": a_med,
        "stage_b_profile_wall_p50_ms": b_med,
        "identified_limiter": limiter,
    }


def benchmark_dual_stream_cuda(
    net_gpu: PhysTTWMNet,
    X_sample: np.ndarray,
    fm_sample: np.ndarray,
    dx_obs_seq: np.ndarray,
    valid_obs_seq: np.ndarray,
    *,
    amp_dtype: torch.dtype | None = None,
    n_cycles: int = 5,
) -> dict[str, Any]:
    """Measure asynchronous CUDA dual-stream feasibility (high-priority inference + background TTT).

    Uses an isolated shadow copy of `PhysTTWMNet` on `stream_ttt` (eliminating shared-weight races
    while matching atomic double-buffered shadow-weight swap at the 180 ms chunk boundary).
    """
    if not torch.cuda.is_available():
        return {"available": False, "reason": "CUDA not available"}

    dev = torch.device("cuda")
    runner_inf = PCSStreamingRunner(copy.deepcopy(net_gpu).to(dev), device=dev)
    runner_ttt = PCSStreamingRunner(copy.deepcopy(net_gpu).to(dev), device=dev)

    # Fill runner_inf ring buffers to steady state (L=32, TTT L=67)
    for t in range(TTT_WINDOW_TOTAL_STEPS):
        i = t % len(X_sample)
        runner_inf.step_stage_b(
            X_sample[i],
            fm_sample[i],
            dx_obs=dx_obs_seq[i],
            valid_obs=valid_obs_seq[i],
            use_wm_residual=True,
            apply_v7_intrashot=True,
            amp_dtype=amp_dtype,
        )

    h1_win67 = runner_inf.get_h1_ttt_window().detach().clone()
    n_obs = TTT_CHUNK_STEPS - runner_ttt.d_steps
    dx_w = torch.from_numpy(dx_obs_seq[:n_obs][None, :, :].astype(np.float32)).to(dev)
    val_w = torch.from_numpy(valid_obs_seq[:n_obs][None, :, :].astype(np.float32)).to(dev)

    stream_inf = torch.cuda.Stream(device=dev, priority=-1)
    stream_ttt = torch.cuda.Stream(device=dev, priority=0)

    # Warmup both streams
    with torch.cuda.stream(stream_ttt):
        runner_ttt.step_stage_c_ttt_update(h1_win67, dx_w, val_w, amp_dtype=amp_dtype, restore_weights=True)
    with torch.cuda.stream(stream_inf):
        runner_inf.step_stage_b(
            X_sample[0],
            fm_sample[0],
            dx_obs=dx_obs_seq[0],
            valid_obs=valid_obs_seq[0],
            use_wm_residual=True,
            apply_v7_intrashot=True,
            amp_dtype=amp_dtype,
        )
    torch.cuda.synchronize(dev)

    inf_step_ms_all: list[float] = []
    ttt_bg_ms_all: list[float] = []
    cycle_wall_ms_all: list[float] = []
    ttt_n_params_last = 0
    ttt_reset_err_max = 0.0

    for cyc in range(int(n_cycles)):
        torch.cuda.synchronize(dev)
        ev_ttt_start = torch.cuda.Event(enable_timing=True)
        ev_ttt_end = torch.cuda.Event(enable_timing=True)
        t_cyc0 = time.perf_counter()

        # Enqueue 1 background Stage-C TTT chunk update asynchronously on stream_ttt
        with torch.cuda.stream(stream_ttt):
            ev_ttt_start.record(stream_ttt)
            ttt_res = runner_ttt.step_stage_c_ttt_update(
                h1_win67, dx_w, val_w, amp_dtype=amp_dtype, restore_weights=True
            )
            ev_ttt_end.record(stream_ttt)
            ttt_n_params_last = int(ttt_res.n_params_updated)
            ttt_reset_err_max = max(ttt_reset_err_max, float(ttt_res.reset_max_abs_diff))

        # Concurrently run 36 real-time inference steps (180 ms cadence) on high-priority stream_inf
        with torch.cuda.stream(stream_inf):
            for s in range(TTT_CHUNK_STEPS):
                idx = (cyc * TTT_CHUNK_STEPS + s) % len(X_sample)
                t0 = time.perf_counter()
                out = runner_inf.step_stage_b(
                    X_sample[idx],
                    fm_sample[idx],
                    dx_obs=dx_obs_seq[idx],
                    valid_obs=valid_obs_seq[idx],
                    use_wm_residual=True,
                    apply_v7_intrashot=True,
                    amp_dtype=amp_dtype,
                )
                stream_inf.synchronize()
                t1 = time.perf_counter()
                if not math.isfinite(out.total_logit):
                    raise RuntimeError("Non-finite logit in dual-stream benchmark")
                inf_step_ms_all.append((t1 - t0) * 1000.0)

        torch.cuda.synchronize(dev)
        t_cyc1 = time.perf_counter()
        ttt_bg_ms_all.append(float(ev_ttt_start.elapsed_time(ev_ttt_end)))
        cycle_wall_ms_all.append((t_cyc1 - t_cyc0) * 1000.0)

    inf_stats = _summarize_latencies_ms(inf_step_ms_all)
    ttt_stats = _summarize_latencies_ms(ttt_bg_ms_all)
    return {
        "available": True,
        "amp_dtype": "fp32" if amp_dtype is None else str(amp_dtype).replace("torch.", ""),
        "n_cadence_cycles": int(n_cycles),
        "steps_per_cadence_cycle": int(TTT_CHUNK_STEPS),
        "cadence_budget_ms": float(TTT_CADENCE_MS),
        "step_budget_ms": float(PCS_CYCLE_BUDGET_MS),
        "concurrent_stage_b_ms": inf_stats,
        "background_stage_c_ms": ttt_stats,
        "cadence_36step_wall_ms": _summarize_latencies_ms(cycle_wall_ms_all),
        "ttt_n_params_updated": ttt_n_params_last,
        "ttt_reset_max_abs_diff": ttt_reset_err_max,
        "stage_b_p99_within_5ms_budget": bool(inf_stats["p99"] < PCS_CYCLE_BUDGET_MS),
        "stage_c_max_within_180ms_cadence": bool(ttt_stats["max"] < TTT_CADENCE_MS),
        "dual_stream_feasible": bool(
            (inf_stats["p99"] < PCS_CYCLE_BUDGET_MS) and (ttt_stats["max"] < TTT_CADENCE_MS)
        ),
    }


def _benchmark_single_mode(
    mode_name: str,
    base_net_cpu: PhysTTWMNet,
    times_raw: np.ndarray,
    raw23: np.ndarray,
    avail: np.ndarray,
    masks: Sequence[tuple[bool, bool, bool]],
    dx_obs_stream: np.ndarray,
    valid_obs_stream: np.ndarray,
    *,
    device_str: str,
    amp_dtype: torch.dtype | None,
    cpu_threads: int | None,
    n_trials: int,
    n_steps: int,
    n_warmup: int,
    n_ttt_per_trial: int = 15,
    source_scales: PhysicsSourceScales,
) -> dict[str, Any]:
    """Run one complete `benchmark-checklist`-compliant execution mode (5 trials x N=500 steps)."""
    orig_threads = torch.get_num_threads()
    if cpu_threads is not None:
        torch.set_num_threads(int(cpu_threads))

    dev = torch.device(device_str)
    if dev.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    net_copy = copy.deepcopy(base_net_cpu).to(dev)
    net_copy.eval()
    runner = PCSStreamingRunner(net_copy, device=dev, source_scales=source_scales, tokamak_device="EAST")
    stride = runner.stride

    # Unreported profiling pass to establish empirical limiter
    limiter_profile = _profile_mode_limiter(
        runner,
        times_raw,
        raw23,
        avail,
        masks,
        dx_obs_stream[0],
        valid_obs_stream[0],
        amp_dtype=amp_dtype,
        n_profile_steps=min(60, n_steps),
    )

    # Warmup Stage A + Stage B (fills ring buffers & warms Numba/CUDA allocators)
    runner.reset()
    n_warm_eff = max(int(n_warmup), TTT_WINDOW_TOTAL_STEPS)
    for w_i in range(n_warm_eff):
        s0, s1 = w_i * stride, (w_i + 1) * stride
        so = runner.step_stage_a(times_raw[s0:s1], raw23[s0:s1], avail[s0:s1], masks[s0:s1])
        runner.step_stage_b(
            so.x,
            so.fault_masks,
            dx_obs=dx_obs_stream[w_i % len(dx_obs_stream)],
            valid_obs=valid_obs_stream[w_i % len(valid_obs_stream)],
            use_wm_residual=True,
            apply_v7_intrashot=True,
            amp_dtype=amp_dtype,
        )
    h1_win67 = runner.get_h1_ttt_window().detach().clone()
    n_obs = TTT_CHUNK_STEPS - runner.d_steps
    dx_ttt_t = torch.from_numpy(dx_obs_stream[:n_obs][None, :, :].astype(np.float32)).to(dev)
    val_ttt_t = torch.from_numpy(valid_obs_stream[:n_obs][None, :, :].astype(np.float32)).to(dev)
    for _ in range(3):
        runner.step_stage_c_ttt_update(h1_win67, dx_ttt_t, val_ttt_t, amp_dtype=amp_dtype, restore_weights=True)
    _sync_device(dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    trial_summaries: list[dict[str, Any]] = []
    all_a_ms: list[float] = []
    all_b_ms: list[float] = []
    all_ab_ms: list[float] = []
    all_c_ms: list[float] = []
    total_errors = 0
    total_executed_steps = 0
    total_ttt_updates = 0
    ttt_params_seen: list[int] = []
    ttt_reset_max_err = 0.0
    ttt_loss_samples: list[float] = []
    ttt_delta_l2_samples: list[float] = []
    output_checksum_sum = 0.0

    for tr in range(int(n_trials)):
        # Re-prime ring buffers cleanly so every trial measures steady-state L=32 causal window
        runner.reset()
        for w_i in range(TTT_WINDOW_TOTAL_STEPS):
            s0, s1 = w_i * stride, (w_i + 1) * stride
            so = runner.step_stage_a(times_raw[s0:s1], raw23[s0:s1], avail[s0:s1], masks[s0:s1])
            runner.step_stage_b(
                so.x,
                so.fault_masks,
                dx_obs=dx_obs_stream[w_i % len(dx_obs_stream)],
                valid_obs=valid_obs_stream[w_i % len(valid_obs_stream)],
                use_wm_residual=True,
                apply_v7_intrashot=True,
                amp_dtype=amp_dtype,
            )
        _sync_device(dev)

        tr_a: list[float] = []
        tr_b: list[float] = []
        tr_ab: list[float] = []
        tr_c: list[float] = []
        tr_errors = 0
        tr_checksum = 0.0

        for step_i in range(int(n_steps)):
            g_idx = TTT_WINDOW_TOTAL_STEPS + step_i
            s0, s1 = g_idx * stride, (g_idx + 1) * stride
            obs_idx = g_idx % len(dx_obs_stream)

            t0 = time.perf_counter()
            so = runner.step_stage_a(times_raw[s0:s1], raw23[s0:s1], avail[s0:s1], masks[s0:s1])
            t1 = time.perf_counter()
            out = runner.step_stage_b(
                so.x,
                so.fault_masks,
                dx_obs=dx_obs_stream[obs_idx],
                valid_obs=valid_obs_stream[obs_idx],
                use_wm_residual=True,
                apply_v7_intrashot=True,
                amp_dtype=amp_dtype,
            )
            _sync_device(dev)
            t2 = time.perf_counter()

            a_ms = (t1 - t0) * 1000.0
            b_ms = (t2 - t1) * 1000.0
            ab_ms = (t2 - t0) * 1000.0
            tr_a.append(a_ms)
            tr_b.append(b_ms)
            tr_ab.append(ab_ms)

            if not (math.isfinite(out.total_logit) and math.isfinite(out.base_total_logit)):
                tr_errors += 1
            else:
                tr_checksum += float(out.total_logit)
            total_executed_steps += 1

        # Stage C worst-case (1, 67, 6, 64) TTT chunk updates
        h1_tr = runner.get_h1_ttt_window().detach().clone()
        _sync_device(dev)
        for _ in range(int(n_ttt_per_trial)):
            tc0 = time.perf_counter()
            ttt_out = runner.step_stage_c_ttt_update(
                h1_tr, dx_ttt_t, val_ttt_t, amp_dtype=amp_dtype, restore_weights=True
            )
            _sync_device(dev)
            tc1 = time.perf_counter()
            tr_c.append((tc1 - tc0) * 1000.0)
            total_ttt_updates += 1
            ttt_params_seen.append(int(ttt_out.n_params_updated))
            ttt_reset_max_err = max(ttt_reset_max_err, float(ttt_out.reset_max_abs_diff))
            ttt_loss_samples.append(float(ttt_out.loss_val))
            ttt_delta_l2_samples.append(float(ttt_out.delta_l2_norm))
            if (
                ttt_out.n_params_updated != EXPECTED_TTT_PARAM_COUNT
                or not math.isfinite(ttt_out.loss_val)
                or ttt_out.loss_val <= 0.0
                or ttt_out.delta_l2_norm <= 0.0
                or ttt_out.reset_max_abs_diff > 0.0
            ):
                tr_errors += 1

        total_errors += tr_errors
        output_checksum_sum += tr_checksum
        all_a_ms.extend(tr_a)
        all_b_ms.extend(tr_b)
        all_ab_ms.extend(tr_ab)
        all_c_ms.extend(tr_c)

        sa = _summarize_latencies_ms(tr_a)
        sb = _summarize_latencies_ms(tr_b)
        sab = _summarize_latencies_ms(tr_ab)
        sc = _summarize_latencies_ms(tr_c)
        trial_summaries.append(
            {
                "trial": tr + 1,
                "executed_steps": int(n_steps),
                "ttt_updates_measured": int(n_ttt_per_trial),
                "errors": int(tr_errors),
                "stage_a_p50_ms": sa["p50"],
                "stage_b_p50_ms": sb["p50"],
                "stage_ab_p50_ms": sab["p50"],
                "stage_ab_p95_ms": sab["p95"],
                "stage_ab_p99_ms": sab["p99"],
                "stage_c_p50_ms": sc["p50"],
                "stage_c_amortized_p50_ms": sc["p50"] / float(TTT_CHUNK_STEPS),
                "e2e_amortized_p50_ms": sab["p50"] + sc["p50"] / float(TTT_CHUNK_STEPS),
                "e2e_sync_worst_p50_ms": sab["p50"] + sc["p50"],
            }
        )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if dev.type == "cuda" else 0.0
    )
    if cpu_threads is not None:
        torch.set_num_threads(orig_threads)

    # Cross-trial median & min-max ranges (`benchmark-checklist` Q5)
    def _across_trials(key: str) -> dict[str, float]:
        vals = [float(t[key]) for t in trial_summaries]
        return {
            "median": float(np.median(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    pooled_a = _summarize_latencies_ms(all_a_ms)
    pooled_b = _summarize_latencies_ms(all_b_ms)
    pooled_ab = _summarize_latencies_ms(all_ab_ms)
    pooled_c = _summarize_latencies_ms(all_c_ms)
    c_amort_p50 = pooled_c["p50"] / float(TTT_CHUNK_STEPS)
    e2e_amort_p50 = pooled_ab["p50"] + c_amort_p50
    e2e_amort_p99 = pooled_ab["p99"] + pooled_c["p99"] / float(TTT_CHUNK_STEPS)
    e2e_sync_peak_p99 = pooled_ab["p99"] + pooled_c["p99"]

    return {
        "mode": mode_name,
        "device": str(dev),
        "amp_dtype": "fp32" if amp_dtype is None else str(amp_dtype).replace("torch.", ""),
        "cpu_threads": cpu_threads,
        "n_trials": int(n_trials),
        "steps_per_trial": int(n_steps),
        "executed_steps_total": int(total_executed_steps),
        "ttt_updates_total": int(total_ttt_updates),
        "error_count": int(total_errors),
        "output_logit_mean_checksum": float(output_checksum_sum / max(1, total_executed_steps)),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "stage_a_ms": pooled_a,
        "stage_b_ms": pooled_b,
        "stage_ab_5ms_cycle_ms": pooled_ab,
        "stage_c_ttt_update_ms": pooled_c,
        "stage_c_amortized_per_5ms_ms": {
            "p50": pooled_c["p50"] / float(TTT_CHUNK_STEPS),
            "p95": pooled_c["p95"] / float(TTT_CHUNK_STEPS),
            "p99": pooled_c["p99"] / float(TTT_CHUNK_STEPS),
            "cadence_steps": int(TTT_CHUNK_STEPS),
            "cadence_ms": float(TTT_CADENCE_MS),
        },
        "end_to_end_cycle_ms": {
            "stage_ab_p50_ms": pooled_ab["p50"],
            "stage_ab_p95_ms": pooled_ab["p95"],
            "stage_ab_p99_ms": pooled_ab["p99"],
            "stage_ab_p99_9_ms": pooled_ab["p99_9"],
            "amortized_total_p50_ms": e2e_amort_p50,
            "amortized_total_p99_ms": e2e_amort_p99,
            "sync_chunk_boundary_p99_ms": e2e_sync_peak_p99,
            "budget_ms": float(PCS_CYCLE_BUDGET_MS),
            "headroom_vs_5ms_pct_at_p99": round(100.0 * (1.0 - pooled_ab["p99"] / PCS_CYCLE_BUDGET_MS), 2),
            "meets_5ms_realtime_p99": bool(pooled_ab["p99"] < PCS_CYCLE_BUDGET_MS),
            "stage_shares_pct_of_amortized_p50": {
                "stage_a_pct": round(100.0 * pooled_a["p50"] / max(e2e_amort_p50, 1e-9), 2),
                "stage_b_pct": round(100.0 * pooled_b["p50"] / max(e2e_amort_p50, 1e-9), 2),
                "stage_c_amortized_pct": round(100.0 * c_amort_p50 / max(e2e_amort_p50, 1e-9), 2),
            },
        },
        "across_trials": {
            "stage_a_p50_ms": _across_trials("stage_a_p50_ms"),
            "stage_b_p50_ms": _across_trials("stage_b_p50_ms"),
            "stage_ab_p50_ms": _across_trials("stage_ab_p50_ms"),
            "stage_ab_p99_ms": _across_trials("stage_ab_p99_ms"),
            "stage_c_p50_ms": _across_trials("stage_c_p50_ms"),
            "e2e_amortized_p50_ms": _across_trials("e2e_amortized_p50_ms"),
        },
        "ttt_audit": {
            "exact_param_count_expected": int(EXPECTED_TTT_PARAM_COUNT),
            "param_count_min": int(min(ttt_params_seen)) if ttt_params_seen else 0,
            "param_count_max": int(max(ttt_params_seen)) if ttt_params_seen else 0,
            "reset_max_abs_diff": float(ttt_reset_max_err),
            "loss_mean": float(np.mean(ttt_loss_samples)) if ttt_loss_samples else 0.0,
            "delta_l2_norm_mean": float(np.mean(ttt_delta_l2_samples)) if ttt_delta_l2_samples else 0.0,
        },
        "limiter_profile": limiter_profile,
        "trials": trial_summaries,
    }


def run_latency_benchmark(
    *,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    output_path: Path = RESULTS_NATURE_SUPP_DIR / "pcs_latency_benchmark.json",
    n_trials: int = 5,
    n_steps: int = 500,
    n_warmup: int = 67,
    modes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute Part 1: True Stateful Per-5ms-Step PCS Latency Profiler (`--run-latency`)."""
    t_start = time.perf_counter()
    host_before = collect_host_telemetry()

    if checkpoint_path.exists():
        model = PhysTTWMModel.load(checkpoint_path, device_spec=get_tokamak_spec("EAST"))
        ckpt_used = str(checkpoint_path)
    else:
        cfg_fb = PhysTTWMConfig(horizon_ms=20, stride=5, device="cpu")
        model = PhysTTWMModel(cfg_fb, device_spec=get_tokamak_spec("EAST"))
        ckpt_used = "fresh_init_fallback"

    base_net_cpu = copy.deepcopy(model.net).to("cpu").eval()
    total_params = int(sum(p.numel() for p in base_net_cpu.parameters()))
    ttt_params_n = int(sum(p.numel() for p in WorldModelIntraTTT.select_ttt_params(base_net_cpu)))

    # Load source scales if available
    scales = DEFAULT_SOURCE_SCALES
    scales_source = "J-TEXT_compact_cache"
    try:
        prov = WMDataProvider(use_cache_only=True)
        scales = prov.get_source_scales(stride=int(base_net_cpu.cfg.stride), source_device="J-TEXT")
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        scales_source = f"DEFAULT_SOURCE_SCALES({type(exc).__name__})"

    n_grid_needed = max(int(n_warmup), TTT_WINDOW_TOTAL_STEPS) + int(n_steps) + 16
    times_raw, raw23, avail, masks, data_src = _load_real_or_synthetic_1khz_stream(
        n_grid_needed, stride=int(base_net_cpu.cfg.stride)
    )

    # Extract realistic 65-dim physics sequence for parity & dual-stream checks
    ext = OnlinePhysicsV5Extractor(source_scales=scales, stride=int(base_net_cpu.cfg.stride), device="EAST")
    X_list: list[np.ndarray] = []
    fm_list: list[np.ndarray] = []
    for k in range(min(len(times_raw), 120 * int(base_net_cpu.cfg.stride))):
        so = ext.push(float(times_raw[k]), raw23[k], avail[k], masks[k])
        if so is not None:
            X_list.append(so.x)
            fm_list.append(so.fault_masks)
    X_parity = np.stack(X_list, axis=0).astype(np.float32)
    fm_parity = np.stack(fm_list, axis=0).astype(np.float32)

    rng = np.random.default_rng(137)
    dx_obs_stream = rng.normal(0.0, 0.25, size=(len(X_parity), N_WM_CHANNELS)).astype(np.float32)
    valid_obs_stream = np.ones((len(X_parity), N_WM_CHANNELS), dtype=np.float32)
    d_steps = max(1, math.ceil(float(base_net_cpu.cfg.horizon_ms) / float(base_net_cpu.cfg.stride)))
    valid_obs_stream[:d_steps] = 0.0
    dx_obs_stream[:d_steps] = 0.0

    # Verify numerical parity (< 1e-4) on both CPU and GPU (if CUDA available)
    parity_checks: dict[str, Any] = {}
    runner_cpu_par = PCSStreamingRunner(copy.deepcopy(base_net_cpu), device="cpu", source_scales=scales)
    parity_checks["cpu_fp32"] = runner_cpu_par.verify_numerical_parity(
        X_parity, fm_parity, dx_obs_seq=dx_obs_stream, valid_obs_seq=valid_obs_stream, tol=1e-4
    )
    if torch.cuda.is_available():
        runner_gpu_par = PCSStreamingRunner(copy.deepcopy(base_net_cpu).to("cuda"), device="cuda", source_scales=scales)
        parity_checks["gpu_fp32"] = runner_gpu_par.verify_numerical_parity(
            X_parity, fm_parity, dx_obs_seq=dx_obs_stream, valid_obs_seq=valid_obs_stream, tol=1e-4
        )
    for k_par, v_par in parity_checks.items():
        if not v_par["passed"]:
            raise AssertionError(f"Numerical parity failed on {k_par}: max_abs_diff={v_par['max_abs_diff']:.3e}")

    # Mode plan
    default_modes: list[str] = []
    if torch.cuda.is_available():
        default_modes.append("gpu_fp32")
        default_modes.append("gpu_amp_bf16" if torch.cuda.is_bf16_supported() else "gpu_amp_fp16")
    default_modes.extend(["cpu_1thread", "cpu_4thread"])
    selected_modes = list(default_modes if modes is None else modes)

    mode_specs: dict[str, tuple[str, torch.dtype | None, int | None]] = {
        "gpu_fp32": ("cuda", None, None),
        "gpu_amp_bf16": ("cuda", torch.bfloat16, None),
        "gpu_amp_fp16": ("cuda", torch.float16, None),
        "cpu_1thread": ("cpu", None, 1),
        "cpu_4thread": ("cpu", None, 4),
    }

    mode_results: dict[str, Any] = {}
    for m_name in selected_modes:
        if m_name not in mode_specs:
            raise ValueError(f"Unknown latency mode {m_name!r}; expected one of {tuple(mode_specs)}")
        dev_s, amp_dt, thr = mode_specs[m_name]
        if dev_s == "cuda" and not torch.cuda.is_available():
            mode_results[m_name] = {"skipped": True, "reason": "CUDA unavailable"}
            continue
        print(f"  [Latency] Benchmarking {m_name} ({n_trials} trials x {n_steps} steps)...", flush=True)
        res = _benchmark_single_mode(
            m_name,
            base_net_cpu,
            times_raw,
            raw23,
            avail,
            masks,
            dx_obs_stream,
            valid_obs_stream,
            device_str=dev_s,
            amp_dtype=amp_dt,
            cpu_threads=thr,
            n_trials=int(n_trials),
            n_steps=int(n_steps),
            n_warmup=int(n_warmup),
            source_scales=scales,
        )
        mode_results[m_name] = res
        e2e = res["end_to_end_cycle_ms"]
        print(
            f"    -> {m_name:14s}: StageA+B p50={e2e['stage_ab_p50_ms']:.3f}ms "
            f"p99={e2e['stage_ab_p99_ms']:.3f}ms | StageC p50={res['stage_c_ttt_update_ms']['p50']:.3f}ms "
            f"(amort={res['stage_c_amortized_per_5ms_ms']['p50']:.3f}ms) | "
            f"VRAM={res['peak_vram_mb']:.1f}MB | err={res['error_count']}",
            flush=True,
        )

    dual_stream: dict[str, Any] = {}
    if torch.cuda.is_available():
        net_gpu_ds = copy.deepcopy(base_net_cpu).to("cuda").eval()
        dual_stream["gpu_fp32"] = benchmark_dual_stream_cuda(
            net_gpu_ds, X_parity, fm_parity, dx_obs_stream, valid_obs_stream, amp_dtype=None, n_cycles=5
        )
        amp_ds_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        amp_ds_key = "gpu_amp_bf16" if amp_ds_dt == torch.bfloat16 else "gpu_amp_fp16"
        dual_stream[amp_ds_key] = benchmark_dual_stream_cuda(
            net_gpu_ds, X_parity, fm_parity, dx_obs_stream, valid_obs_stream, amp_dtype=amp_ds_dt, n_cycles=5
        )

    host_after = collect_host_telemetry()
    payload = {
        "benchmark": "PhysTT-WM Real-Time PCS Hardware-in-the-Loop Latency Profiler",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "checkpoint": ckpt_used,
        "signal_source": data_src,
        "scales_source": scales_source,
        "pcs_budget": {
            "grid_cycle_ms": float(PCS_CYCLE_BUDGET_MS),
            "sample_rate_hz": 1000.0,
            "attention_window_steps": int(base_net_cpu.cfg.window_len),
            "ttt_chunk_steps": int(TTT_CHUNK_STEPS),
            "ttt_window_total_steps": int(TTT_WINDOW_TOTAL_STEPS),
            "ttt_cadence_ms": float(TTT_CADENCE_MS),
            "total_model_params": total_params,
            "ttt_block2_params": ttt_params_n,
            "ttt_block2_weight_bytes_fp32": int(ttt_params_n * 4),
        },
        "numerical_parity": parity_checks,
        "modes": mode_results,
        "dual_stream_async_cuda": dual_stream,
        "host_before": host_before,
        "host_after": host_after,
    }
    sha = save_json_atomic(output_path, payload)
    payload["artifact_sha256"] = sha
    print(f"  [Latency DONE] Saved {output_path} (sha256={sha[:12]})", flush=True)
    return payload


# ---------------------------------------------------------------------------
# PART 2: Reactor-Grade Multi-FPR Conformal PID Safety Curve (`--run-reactor-fpr`)
# ---------------------------------------------------------------------------


def load_scored_ledger(path: str | Path) -> list[dict[str, Any]]:
    """Load a sealed chronological `*_scored.jsonl.gz` ledger strictly in arrival order."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing sealed ledger: {p}")
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        rows = [json.loads(ln) for ln in fh if ln.strip()]
    return rows


def build_scaled_t6_config(alpha_target: float) -> ThresholdConfig:
    """Construct principled constant-tail-Neff `T6_smooth_oof_logit_pid` config for any `alpha_target`.

    Scales `t6_decay_halflife = 64.0 * (0.158 / alpha_target)` so expected false-alarm tail
    sample size per half-life (`alpha_target * halflife == 10.11`) remains invariant from
    `alpha=0.158` down to reactor-grade `alpha=0.03`, while recovering the exact locked
    production `T6` parameters at `alpha_target = 0.158`.
    """
    a = float(alpha_target)
    if not (0.005 <= a <= 0.40):
        raise ValueError(f"alpha_target out of bounds [0.005, 0.40]: {a}")
    ratio = a / REFERENCE_ALPHA_T6
    a_min = max(0.005, round(0.10 * ratio, 5))
    a_max = min(0.35, round(0.22 * ratio, 5))
    a_ceil = min(0.35, round(0.182 * ratio, 5))
    hl = round(64.0 / ratio, 2)
    q_delta = round(0.015 * ratio, 5)
    return ThresholdConfig(
        policy_name="T6_smooth_oof_logit_pid",
        deadline_ms=30.0,
        ewma_tau_ms=0.0,
        alpha_target=a,
        alpha_ceiling=a_ceil,
        alpha_min=a_min,
        alpha_max=a_max,
        use_regime_bands=False,
        t6_decay_halflife=hl,
        t6_alpha_min=a_min,
        t6_alpha_max=a_max,
        t6_quantile_smooth_delta=q_delta,
    )


def replay_t6_conformal_pid_on_ledger(
    records: Sequence[Mapping[str, Any]],
    alpha_target: float,
    *,
    score_field: str = "margin_peak",
    return_per_shot: bool = False,
) -> dict[str, Any]:
    """Replay strictly causal pre-shot `T6_smooth_oof_logit_pid` across a sealed ledger.

    At every chronological shot `k`:
      1. Lock pre-shot threshold `tau_k` strictly from revealed shots `< k` (`pol.lock(rank)`).
      2. Evaluate binary alarm `triggered_k = (score_k >= tau_k)` BEFORE inspecting `is_disrupt_k`.
      3. Reveal `is_disrupt_k` and update `pol.reveal_and_update(...)` strictly post-decision.

    When `score_field == "margin_peak"`, `score_k = composite_timely_peak_k - threshold_orig_k`
    is 100% pre-shot causal (both terms sealed before shot `k` reveal) while preserving
    exact cross-version OOF recalibration across model refits.
    """
    if len(records) == 0:
        raise ValueError("records must be non-empty")

    cfg = build_scaled_t6_config(alpha_target)
    init_ref = float(records[0]["threshold"]) if score_field == "composite_timely_peak" else 0.0
    src_peaks = np.linspace(init_ref - 1.0, init_ref + 0.2, 20, dtype=np.float64)
    pol = T6SmoothOOFLogitPIDPolicy(source_peaks=src_peaks, config=cfg)

    n_shots = len(records)
    is_dis_arr = np.zeros(n_shots, dtype=bool)
    hit_arr = np.zeros(n_shots, dtype=bool)
    thr_arr = np.zeros(n_shots, dtype=np.float64)
    score_arr = np.zeros(n_shots, dtype=np.float64)

    era_counts: dict[str, list[int]] = {}
    normal_fp_history: list[int] = []

    for i, rec in enumerate(records):
        rank = int(rec.get("rank", i + 1))
        # 1. Pre-shot strictly causal threshold lock
        tau_k = float(pol.lock(rank, ip_band="unknown")["tau_warn"])
        sc_k = float(rec[score_field])
        # 2. Seal binary alarm decision BEFORE revealing outcome
        triggered = bool(math.isfinite(sc_k) and (sc_k >= tau_k))

        # 3. Reveal ground truth & update post-decision
        is_d = bool(rec["is_disrupt"])
        is_dis_arr[i] = is_d
        hit_arr[i] = triggered
        thr_arr[i] = tau_k
        score_arr[i] = sc_k

        era = str(rec.get("era", "unknown"))
        if era not in era_counts:
            era_counts[era] = [0, 0, 0, 0]  # [D, TP, N, FP]
        if is_d:
            era_counts[era][0] += 1
            if triggered:
                era_counts[era][1] += 1
        else:
            era_counts[era][2] += 1
            if triggered:
                era_counts[era][3] += 1
            normal_fp_history.append(1 if triggered else 0)

        pol.reveal_and_update(
            is_disrupt=is_d,
            peak_margin=sc_k,
            triggered=triggered,
            ip_band="unknown",
            rank=rank,
            shot_id=int(rec.get("shot", i)),
            model_version=int(rec.get("model_version", 0)),
        )

    d_tot = int(np.sum(is_dis_arr))
    n_tot = int(np.sum(~is_dis_arr))
    tp = int(np.sum(hit_arr & is_dis_arr))
    fp = int(np.sum(hit_arr & (~is_dis_arr)))
    fn = d_tot - tp
    tn = n_tot - fp
    op_tpr = float(tp / max(1, d_tot))
    fpr = float(fp / max(1, n_tot))

    # Rolling 100-shot max FPR over normal shots (matching engine convention)
    roll_max_fpr: float | None = None
    if n_shots >= 100:
        r_vals: list[float] = []
        for end in range(100, n_shots + 1):
            w_n = ~is_dis_arr[end - 100 : end]
            n_w = int(np.sum(w_n))
            if n_w >= 10:
                r_vals.append(float(np.sum(hit_arr[end - 100 : end] & w_n) / n_w))
        if r_vals:
            roll_max_fpr = float(max(r_vals))

    by_era: dict[str, dict[str, Any]] = {}
    era_fprs: list[float] = []
    for e_key in sorted(era_counts):
        d_e, tp_e, n_e, fp_e = era_counts[e_key]
        fpr_e = float(fp_e / n_e) if n_e > 0 else None
        if fpr_e is not None and n_e >= 15:
            era_fprs.append(fpr_e)
        by_era[e_key] = {
            "D": d_e,
            "N": n_e,
            "operational_tpr": float(tp_e / d_e) if d_e > 0 else None,
            "fpr": fpr_e,
        }

    # Offline ROC reference at exact alpha_target on the same score field
    fpr_curve, tpr_curve, _ = roc_curve(is_dis_arr.astype(np.int32), score_arr)
    offline_tpr_at_alpha = float(np.interp(float(alpha_target), fpr_curve, tpr_curve))
    auroc = float(roc_auc_score(is_dis_arr.astype(np.int32), score_arr))

    res: dict[str, Any] = {
        "alpha_target": float(alpha_target),
        "score_field": score_field,
        "t6_decay_halflife": float(cfg.t6_decay_halflife),
        "n_shots": n_shots,
        "D": d_tot,
        "N": n_tot,
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "operational_tpr": op_tpr,
        "fpr": fpr,
        "fpr_minus_target_pp": round(100.0 * (fpr - float(alpha_target)), 3),
        "rolling_100_max_fpr": roll_max_fpr,
        "max_era_fpr": max(era_fprs) if era_fprs else None,
        "offline_roc_tpr_at_alpha": offline_tpr_at_alpha,
        "score_auroc": auroc,
        "by_era": by_era,
    }
    if return_per_shot:
        res["_is_disrupt"] = is_dis_arr
        res["_hit"] = hit_arr
        res["_thresholds"] = thr_arr
    return res


def verify_reactor_pid_causality(
    records: Sequence[Mapping[str, Any]],
    alpha_target: float,
    *,
    cut_indices: Sequence[int] = (25, 100, 300),
    score_field: str = "margin_peak",
) -> dict[str, Any]:
    """Prove strict causality: mutating all shots `>= k_cut` causes exact `0.0` prefix change."""
    n = len(records)
    base = replay_t6_conformal_pid_on_ledger(records, alpha_target, score_field=score_field, return_per_shot=True)
    base_thr = base["_thresholds"]
    base_hit = base["_hit"]

    max_thr_diff = 0.0
    decision_mismatches = 0
    cuts_tested: list[int] = []

    for k in cut_indices:
        if k <= 0 or k >= n:
            continue
        cuts_tested.append(int(k))
        perturbed = [dict(r) for r in records]
        for j in range(k, n):
            perturbed[j][score_field] = 999.0 if (j % 2 == 0) else -999.0
            perturbed[j]["is_disrupt"] = not bool(perturbed[j]["is_disrupt"])
        pert = replay_t6_conformal_pid_on_ledger(
            perturbed, alpha_target, score_field=score_field, return_per_shot=True
        )
        max_thr_diff = max(max_thr_diff, float(np.max(np.abs(pert["_thresholds"][:k] - base_thr[:k]))))
        decision_mismatches += int(np.sum(pert["_hit"][:k] != base_hit[:k]))

        # Prefix truncation check (`records[:k]`)
        pref = replay_t6_conformal_pid_on_ledger(
            records[:k], alpha_target, score_field=score_field, return_per_shot=True
        )
        max_thr_diff = max(max_thr_diff, float(np.max(np.abs(pref["_thresholds"] - base_thr[:k]))))
        decision_mismatches += int(np.sum(pref["_hit"] != base_hit[:k]))

    return {
        "cuts_tested": cuts_tested,
        "max_prefix_threshold_diff": max_thr_diff,
        "prefix_decision_mismatches": decision_mismatches,
        "strictly_causal": bool(max_thr_diff == 0.0 and decision_mismatches == 0),
    }


def run_reactor_fpr_curve(
    *,
    ledger_paths: Mapping[str, Path] = DEFAULT_LEDGER_PATHS,
    alphas: Sequence[float] = REACTOR_ALPHA_TARGETS,
    output_path: Path = RESULTS_NATURE_SUPP_DIR / "reactor_fpr_operating_curve.json",
    score_field: str = "margin_peak",
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Execute Part 2: Reactor-Grade Multi-FPR Conformal PID Safety Curve (`--run-reactor-fpr`)."""
    t0 = time.perf_counter()
    loaded: dict[str, list[dict[str, Any]]] = {}
    ledger_digests: dict[str, dict[str, Any]] = {}
    for name, path in ledger_paths.items():
        rows = load_scored_ledger(path)
        loaded[name] = rows
        ledger_digests[name] = {"path": str(path), "n_shots": len(rows)}

    # Verify shot-ID alignment across all ledgers
    ref_name = next(iter(loaded))
    ref_shots = [int(r["shot"]) for r in loaded[ref_name]]
    for name, rows in loaded.items():
        s_ids = [int(r["shot"]) for r in rows]
        if s_ids != ref_shots:
            raise ValueError(f"Shot ordering mismatch between {ref_name} and {name}")

    # Causal invariance proof on primary model at alpha=0.05
    causality_audit = verify_reactor_pid_causality(
        loaded[ref_name], alpha_target=0.05, cut_indices=(50, 250, 1000), score_field=score_field
    )
    if not causality_audit["strictly_causal"]:
        raise AssertionError(f"Reactor PID causality check failed: {causality_audit}")

    by_alpha: dict[str, dict[str, Any]] = {}
    comparisons_at_005: dict[str, Any] = {}

    for alpha in alphas:
        a_key = f"alpha_{float(alpha):.3f}"
        method_results: dict[str, dict[str, Any]] = {}
        per_shot_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for name, rows in loaded.items():
            res = replay_t6_conformal_pid_on_ledger(
                rows, float(alpha), score_field=score_field, return_per_shot=True
            )
            per_shot_cache[name] = (res.pop("_is_disrupt"), res.pop("_hit"))
            res.pop("_thresholds")
            method_results[name] = res

        # Paired chronological block-bootstrap CIs vs M3_full_wm_dual
        paired_vs_m3: dict[str, Any] = {}
        if "M3_full_wm_dual" in per_shot_cache:
            y_m3, hit_m3 = per_shot_cache["M3_full_wm_dual"]
            for other_name, (_, hit_other) in per_shot_cache.items():
                if other_name == "M3_full_wm_dual":
                    continue
                ci = paired_block_bootstrap_ci(
                    y_m3, hit_other, hit_m3, block_size=50, n_boot=int(n_boot), seed=137
                )
                paired_vs_m3[other_name] = {
                    "m3_minus_other_optpr_pp": round(100.0 * float(ci["delta_tpr"]), 2),
                    "delta_tpr_ci95_pp": [round(100.0 * x, 2) for x in ci["delta_tpr_ci95"]],
                    "m3_minus_other_fpr_pp": round(100.0 * float(ci["delta_fpr"]), 2),
                    "delta_fpr_ci95_pp": [round(100.0 * x, 2) for x in ci["delta_fpr_ci95"]],
                }

        ranked = sorted(
            method_results.items(),
            key=lambda kv: float(kv[1]["operational_tpr"]),
            reverse=True,
        )
        by_alpha[a_key] = {
            "alpha_target": float(alpha),
            "leaderboard_by_optpr": [
                {
                    "rank": r_i,
                    "method": m_k,
                    "operational_tpr": m_v["operational_tpr"],
                    "fpr": m_v["fpr"],
                    "offline_roc_tpr_at_alpha": m_v["offline_roc_tpr_at_alpha"],
                }
                for r_i, (m_k, m_v) in enumerate(ranked, 1)
            ],
            "methods": method_results,
            "paired_block_bootstrap_m3_vs_baselines": paired_vs_m3,
        }
        if abs(float(alpha) - 0.05) < 1e-6:
            comparisons_at_005 = {
                "winner": ranked[0][0],
                "m3_optpr": method_results.get("M3_full_wm_dual", {}).get("operational_tpr"),
                "m3_fpr": method_results.get("M3_full_wm_dual", {}).get("fpr"),
                "m3_beats_all_methods": bool(ranked[0][0] == "M3_full_wm_dual"),
                "m3_fpr_within_6pct": bool(
                    float(method_results.get("M3_full_wm_dual", {}).get("fpr", 1.0)) <= 0.06
                ),
                "paired_m3_vs_baselines": paired_vs_m3,
            }

        print(
            f"  [ReactorFPR] alpha={float(alpha):.3f} | "
            + " | ".join(
                f"{m_k[:8]}={100.0 * m_v['operational_tpr']:.2f}%/{100.0 * m_v['fpr']:.2f}%"
                for m_k, m_v in ranked[:4]
            ),
            flush=True,
        )

    payload = {
        "benchmark": "Reactor-Grade Multi-FPR Conformal PID Safety Curve (EAST S2_ext2593)",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "protocol": {
            "controller": "T6_smooth_oof_logit_pid",
            "score_field": score_field,
            "scaling_law": "t6_decay_halflife = 64.0 * (0.158 / alpha_target) [constant ~10.1 tail normals/halflife]",
            "zero_leakage_pre_shot_lock": True,
            "n_shots": len(ref_shots),
        },
        "causality_audit": causality_audit,
        "alpha_0_05_reactor_headline": comparisons_at_005,
        "operating_points": by_alpha,
        "ledgers": ledger_digests,
    }
    sha = save_json_atomic(output_path, payload)
    payload["artifact_sha256"] = sha
    print(f"  [ReactorFPR DONE] Saved {output_path} (sha256={sha[:12]})", flush=True)
    return payload


# ---------------------------------------------------------------------------
# PART 3: Missing-Diagnostic / Sensor-Failure Stress Test (`--run-sensor-dropout`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SensorDropoutSpec:
    """Physical diagnostic dropout mask across `phys65_v5`, `fault_masks`, and 23-ch WM targets."""

    name: str
    description: str
    phys65_features: tuple[str, ...]
    wm23_channels: tuple[str, ...]
    fault_mask_indices: tuple[int, ...]  # indices into [m_Bt=0, m_CIII=1, m_mir=2]

    @property
    def phys65_indices(self) -> tuple[int, ...]:
        return tuple(FEATURE_INDEX_V5[f] for f in self.phys65_features)

    @property
    def wm23_indices(self) -> tuple[int, ...]:
        return tuple(_RAW23_TO_IDX[c] for c in self.wm23_channels)


_DROP_CIII_FEATS: tuple[str, ...] = ("ciii_impurity_jump",)
_DROP_CIII_WM: tuple[str, ...] = ("CIII",)

_DROP_MIRNOV_FEATS: tuple[str, ...] = (
    "mir_amp_log",
    "mir_vv_burst",
    "mir_vv_std32",
    "n1_rms_burst",
    "n1_level_dev",
    "n1_rms_ratio_long",
    "n1_rel_trend",
    "mir_amp_growth_20_100",
    "decaf_mhd_to_cqvde",
    "thm_fitzpatrick_lock",
    "thm_lock_to_rot_ratio",
    "micro_mir_hf_surge",
)
_DROP_MIRNOV_WM: tuple[str, ...] = (
    "MNM",
    "Mir_VV",
    "Mir_avg_amp",
    "Mir_avg_fre",
    "mode_number_n",
    "n=1 amplitude",
)

_DROP_SXR_FEATS: tuple[str, ...] = (
    "sxr_kurt_level",
    "sxr_skew_level",
    "sxr_core_osc",
    "sxr_over_ne2_drop",
    "xuv_over_sxr_hollow",
    "thm_spitzer_tq_local",
    "micro_sxr_crash_surge",
)
_DROP_SXR_WM: tuple[str, ...] = ("sxr_kurt", "sxr_mean", "sxr_skew", "sxr_var")

_DROP_XUV_FEATS: tuple[str, ...] = (
    "xuv_rad_burst",
    "xuv_hollow_shift",
    "xuv_skew_std32",
    "xuv_over_sxr_hollow",
    "std32_log_xuv",
    "decaf_rad_to_cqvde",
    "thm_rad_ohm_surge",
    "thm_gw_rad_couple",
    "micro_xuv_burst_crest",
)
_DROP_XUV_WM: tuple[str, ...] = ("xuv_kurt", "xuv_ratio", "xuv_skew", "xuv_var")

_DROP_RAD_FEATS: tuple[str, ...] = tuple(
    dict.fromkeys(_DROP_CIII_FEATS + _DROP_SXR_FEATS + _DROP_XUV_FEATS)
)
_DROP_RAD_WM: tuple[str, ...] = tuple(
    dict.fromkeys(_DROP_CIII_WM + _DROP_SXR_WM + _DROP_XUV_WM)
)

SENSOR_DROPOUT_SPECS: dict[str, SensorDropoutSpec] = {
    "baseline_all_sensors": SensorDropoutSpec(
        name="baseline_all_sensors",
        description="Reference unmasked EAST S2_ext2593 diagnostics (all 23 channels active)",
        phys65_features=(),
        wm23_channels=(),
        fault_mask_indices=(),
    ),
    "drop_CIII": SensorDropoutSpec(
        name="drop_CIII",
        description="Complete blackout of C-III impurity spectroscopy (1/23 WM ch, m_CIII=0)",
        phys65_features=_DROP_CIII_FEATS,
        wm23_channels=_DROP_CIII_WM,
        fault_mask_indices=(1,),
    ),
    "drop_Mirnov": SensorDropoutSpec(
        name="drop_Mirnov",
        description="Complete blackout of Mirnov/MHD magnetic coil array (6/23 WM ch, m_mir=0, full P3+T3)",
        phys65_features=_DROP_MIRNOV_FEATS,
        wm23_channels=_DROP_MIRNOV_WM,
        fault_mask_indices=(2,),
    ),
    "drop_SXR": SensorDropoutSpec(
        name="drop_SXR",
        description="Complete blackout of Soft X-Ray core emission tomography (4/23 WM ch, 7 phys65 ch)",
        phys65_features=_DROP_SXR_FEATS,
        wm23_channels=_DROP_SXR_WM,
        fault_mask_indices=(),
    ),
    "drop_XUV": SensorDropoutSpec(
        name="drop_XUV",
        description="Complete blackout of XUV bolometry radiation array (4/23 WM ch, 9 phys65 ch)",
        phys65_features=_DROP_XUV_FEATS,
        wm23_channels=_DROP_XUV_WM,
        fault_mask_indices=(),
    ),
    "drop_radiation": SensorDropoutSpec(
        name="drop_radiation",
        description="Total blackout of ALL radiation & impurity diagnostics: CIII + SXR + XUV (9/23 WM ch, 16 phys65 ch)",
        phys65_features=_DROP_RAD_FEATS,
        wm23_channels=_DROP_RAD_WM,
        fault_mask_indices=(1,),
    ),
}

DEFAULT_DROPOUT_SCENARIOS: tuple[str, ...] = (
    "baseline_all_sensors",
    "drop_CIII",
    "drop_Mirnov",
    "drop_SXR",
    "drop_XUV",
    "drop_radiation",
)


def recompute_pathway_coherence_np(X: np.ndarray) -> np.ndarray:
    """Exact leak-free recomputation of `X[:, 48]` (`pathway_coherence`) from masked `X[:, 0:42]`."""
    n = len(X)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    xf = np.asarray(X, dtype=np.float64)
    p1_cols = [
        np.abs(xf[:, 0]),
        np.abs(xf[:, 1]),
        np.abs(xf[:, 2]),
        np.abs(xf[:, 3]),
        np.abs(xf[:, 4]),
        np.abs(xf[:, 5]),
        np.abs(xf[:, 6]),
        np.abs(xf[:, 7]),
        np.maximum(xf[:, 8], 0.0),
        xf[:, 9],
        xf[:, 10],
        np.abs(xf[:, 11]),
    ]
    p1_max = np.maximum.reduce(p1_cols)
    p2_cols = [
        np.abs(xf[:, 12]),
        np.abs(xf[:, 13]),
        np.abs(xf[:, 14]),
        np.abs(xf[:, 15]),
        np.abs(xf[:, 16]),
        np.abs(xf[:, 17]),
        np.abs(xf[:, 18]),
        np.abs(xf[:, 19]),
        xf[:, 21],
        xf[:, 22],
        xf[:, 23],
    ]
    p2_max = np.maximum.reduce(p2_cols)
    p3_cols = [
        np.abs(xf[:, 24]),
        np.maximum(xf[:, 25], 0.0),
        np.maximum(xf[:, 26], 0.0),
        np.abs(xf[:, 27]),
        np.abs(xf[:, 28]),
        np.maximum(xf[:, 29], 0.0),
        np.abs(xf[:, 30]),
        xf[:, 31],
    ]
    p3_max = np.maximum.reduce(p3_cols)
    p4_cols = [
        np.abs(xf[:, 32]),
        np.abs(xf[:, 33]),
        np.abs(xf[:, 34]),
        np.abs(xf[:, 35]),
        np.abs(xf[:, 36]),
        np.abs(xf[:, 37]),
        np.abs(xf[:, 38]),
        xf[:, 39],
        xf[:, 40],
        xf[:, 41],
    ]
    p4_max = np.maximum.reduce(p4_cols)

    def _sig(v: np.ndarray) -> np.ndarray:
        z = np.clip(2.0 * (v - 1.5), -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))

    return (_sig(p1_max) + _sig(p2_max) + _sig(p3_max) + _sig(p4_max)).astype(np.float32)


def apply_sensor_dropout_to_shot(
    sd: PhysV5ShotData,
    wt: WorldModelTargets,
    spec: SensorDropoutSpec,
) -> tuple[PhysV5ShotData, WorldModelTargets]:
    """Return a non-mutating copy of `(sd, wt)` with diagnostic group `spec` completely blacked out."""
    if not spec.phys65_features and not spec.wm23_channels and not spec.fault_mask_indices:
        return sd, wt

    X_new = np.array(sd.X, dtype=np.float32, copy=True)
    fm_new = np.array(sd.fault_masks, dtype=np.float32, copy=True)
    if len(X_new) > 0:
        if spec.phys65_indices:
            X_new[:, list(spec.phys65_indices)] = 0.0
        if spec.fault_mask_indices:
            fm_new[:, list(spec.fault_mask_indices)] = 0.0
        # Leak-free recomputation of pathway_coherence after masking P3/P4 features
        X_new[:, IDX_FEAT_COHERENCE] = recompute_pathway_coherence_np(X_new)

    sd_new = PhysV5ShotData(
        times_grid=sd.times_grid,
        X=X_new,
        vde_power=X_new[:, IDX_FEAT_VDE_POWER] if len(X_new) > 0 else sd.vde_power,
        coherence=X_new[:, IDX_FEAT_COHERENCE] if len(X_new) > 0 else sd.coherence,
        fault_masks=fm_new,
        ip_init_A=sd.ip_init_A,
        ip_band=sd.ip_band,
    )

    dx_o = np.array(wt.dx_obs, dtype=np.float32, copy=True)
    v_o = np.array(wt.valid_obs, dtype=np.float32, copy=True)
    dx_f = np.array(wt.dx_fut, dtype=np.float32, copy=True)
    v_f = np.array(wt.valid_fut, dtype=np.float32, copy=True)
    if len(dx_o) > 0 and spec.wm23_indices:
        ch_idx = list(spec.wm23_indices)
        dx_o[:, ch_idx] = 0.0
        v_o[:, ch_idx] = 0.0
        dx_f[:, ch_idx] = 0.0
        v_f[:, ch_idx] = 0.0

    wt_new = WorldModelTargets(
        horizon_ms=wt.horizon_ms,
        stride=wt.stride,
        dx_obs=dx_o,
        valid_obs=v_o,
        dx_fut=dx_f,
        valid_fut=v_f,
        t_grid_ms=wt.t_grid_ms,
    )
    return sd_new, wt_new


def _evaluate_zero_label_mode_on_shots(
    source_model: PhysTTWMModel,
    ablation_mode: str,
    shots_bundle: Sequence[tuple[int, PhysV5ShotData, WorldModelTargets, Any]],
    *,
    deadline_ms: float = 30.0,
    near_upper_ms: float = 3000.0,
) -> dict[str, Any]:
    """Run strictly zero-EAST-label chronological evaluation (`M0_frozen` or `M1_intra_wm_ttt_only`)."""
    t0 = time.perf_counter()
    ea_spec = get_tokamak_spec("EAST")
    model = source_model.clone_fresh_for_stream(
        ablation_mode=ablation_mode,
        device_spec=ea_spec,
        config_overrides={
            "horizon_ms": int(source_model.cfg.horizon_ms),
            "stride": int(source_model.cfg.stride),
            "deadline_ms": float(deadline_ms),
        },
    )
    fp_before = model.frozen_backbone_fingerprint()

    tcfg = ThresholdConfig(
        policy_name="T6_smooth_oof_logit_pid",
        deadline_ms=float(deadline_ms),
        alpha_target=0.158,
        alpha_ceiling=0.182,
        ewma_tau_ms=0.0,
        use_regime_bands=False,
    )
    pol = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg,
        source_peaks=np.asarray(model.source_normal_peaks_, dtype=np.float64),
        source_normal_mean=float(model.source_normal_mean_),
        source_normal_std=float(model.source_normal_std_),
        device_spec=ea_spec,
    )

    records: list[dict[str, Any]] = []
    ttt_params_list: list[int] = []
    ttt_steps_list: list[int] = []
    ttt_l2_list: list[float] = []
    add_max_err = 0.0

    for rank, (sid, sd, wt, out) in enumerate(shots_bundle, 1):
        t_grid = sd.times_grid
        lock_info = pol.lock(rank, ip_band="unknown")
        tau_warn = float(lock_info.get("tau_warn", 0.0))
        tau_watch = float(lock_info.get("tau_watch", 0.0))

        risk_out = model.score_shot(
            sd,
            wm_targets=wt,
            ip_band="unknown",
            tau_watch=tau_watch,
            return_attn=False,
        )
        if len(risk_out.total_logit) > 0:
            err = float(
                np.max(
                    np.abs(
                        (risk_out.jtext_core_logit + risk_out.intra_wm_ttt + risk_out.inter_slow)
                        - risk_out.total_logit
                    )
                )
            )
            add_max_err = max(add_max_err, err)

        ft = risk_out.fast_state_trace or {}
        ttt_params_list.append(int(ft.get("wm_ttt_n_params_updated", 0) or 0))
        ttt_steps_list.append(int(ft.get("wm_ttt_n_steps", 0) or 0))
        ttt_l2_list.append(float(ft.get("wm_ttt_delta_l2_norm", 0.0) or 0.0))

        tres = pol.score_shot(
            risk_out.total_logit,
            t_grid,
            vde_power=sd.vde_power,
            coherence=sd.coherence,
            vde_gamma=sd.vde_gamma,
            ip_band="unknown",
            start_time=(float(t_grid[0]) if len(t_grid) > 0 else None),
        )
        down_time = out.down_time if out.is_disrupt else None
        kind, lead_ms = classify_alarm(
            tres.alarm_time, down_time, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms
        )

        if len(t_grid) > 0:
            elig = eligible_mask(t_grid, down_time, deadline_ms=deadline_ms)
            if np.any(elig):
                q_s = causal_ewma_1d(t_grid, risk_out.total_logit, 0.0)
                env2 = _two_step_envelope(q_s)
                timely_peak = float(np.max(env2[elig]))
                m_ser = np.asarray(pol.last_margin_series, dtype=np.float64)
                margin_peak = float(np.max(m_ser[elig])) if len(m_ser) == len(t_grid) else float(timely_peak - tau_warn)
                c_mar = pol.last_diagnostics.get("composite_margin")
                comp_peak = float(np.max(c_mar[elig])) if (c_mar is not None and len(c_mar) == len(t_grid)) else timely_peak
            else:
                timely_peak = margin_peak = comp_peak = SENTINEL_SCORE
        else:
            timely_peak = margin_peak = comp_peak = SENTINEL_SCORE

        if len(t_grid) > 0 and math.isfinite(tres.peak_margin) and tres.peak_margin > SENTINEL_SCORE + 1.0:
            pol.reveal_and_update(
                is_disrupt=bool(out.is_disrupt),
                peak_margin=float(tres.peak_margin),
                triggered=(tres.alarm_time is not None),
                ip_band="unknown",
                rank=rank,
                shot_id=int(sid),
                times=t_grid if not out.is_disrupt else None,
                scores=risk_out.total_logit if not out.is_disrupt else None,
                X=sd.X if not out.is_disrupt else None,
                vde_power=sd.vde_power if not out.is_disrupt else None,
                coherence=sd.coherence if not out.is_disrupt else None,
                vde_gamma=sd.vde_gamma if not out.is_disrupt else None,
                alarm_idx=tres.alarm_idx,
                model_version=0,
            )
        else:
            pol.reveal_and_update(
                is_disrupt=True,
                peak_margin=0.0,
                triggered=False,
                ip_band="unknown",
                rank=rank,
            )

        records.append(
            {
                "rank": rank,
                "shot": int(sid),
                "is_disrupt": bool(out.is_disrupt),
                "down_time": down_time,
                "alarm_time": tres.alarm_time,
                "threshold": tau_warn,
                "outcome_kind": str(kind),
                "lead_ms": lead_ms,
                "timely_peak": timely_peak,
                "margin_peak": margin_peak,
                "composite_timely_peak": comp_peak,
            }
        )

    fp_after = model.frozen_backbone_fingerprint()
    if fp_before != fp_after:
        raise RuntimeError(f"Frozen backbone mutated during {ablation_mode} sensor-dropout run!")

    ev = evaluate_stream_sota(records, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms, audit_meta=None)
    y_bin = np.array([1 if r["is_disrupt"] else 0 for r in records], dtype=np.int32)
    c_peaks = np.array([float(r["composite_timely_peak"]) for r in records], dtype=np.float64)
    tpr_at_5: float | None = None
    if len(np.unique(y_bin)) == 2:
        f_roc, t_roc, _ = roc_curve(y_bin, c_peaks)
        tpr_at_5 = float(np.interp(0.05, f_roc, t_roc))

    taf = ev.get("tpr_at_fpr") or {}
    return {
        "ablation_mode": ablation_mode,
        "n_shots": len(records),
        "D": int(ev["D"]),
        "N": int(ev["N"]),
        "operational_tpr": ev.get("operational_tpr"),
        "fpr": ev.get("fpr"),
        "timely_auroc": ev.get("timely_auroc"),
        "pauc10_shen": ev.get("pauc10_shen"),
        "tpr_at_5pct": tpr_at_5,
        "tpr_at_10pct": (taf.get("10%") or {}).get("tpr"),
        "tpr_at_15pct": (taf.get("15%") or {}).get("tpr"),
        "median_lead_ms": ev.get("median_lead_ms"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "additivity_max_err": float(add_max_err),
        "frozen_backbone_immutable": bool(fp_before == fp_after),
        "wm_ttt_n_params_updated_max": int(max(ttt_params_list)) if ttt_params_list else 0,
        "wm_ttt_n_steps_mean": float(np.mean(ttt_steps_list)) if ttt_steps_list else 0.0,
        "wm_ttt_delta_l2_norm_mean": float(np.mean(ttt_l2_list)) if ttt_l2_list else 0.0,
    }


def run_sensor_dropout_stress(
    *,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    output_path: Path = RESULTS_NATURE_SUPP_DIR / "sensor_dropout_stress.json",
    scenarios: Sequence[str] = DEFAULT_DROPOUT_SCENARIOS,
    max_shots: int | None = None,
) -> dict[str, Any]:
    """Execute Part 3: Zero-Label Missing-Diagnostic / Sensor-Failure Stress Suite (`--run-sensor-dropout`)."""
    t_all = time.perf_counter()
    ea_spec = get_tokamak_spec("EAST")
    source_model = PhysTTWMModel.load(checkpoint_path, device_spec=ea_spec)
    horizon_ms = int(source_model.cfg.horizon_ms)
    stride = int(source_model.cfg.stride)

    prov = WMDataProvider(use_cache_only=True)
    source_scales = prov.get_source_scales(stride=stride, source_device="J-TEXT")
    s2_ids = [int(s) for s in load_east_splits()["S2_ext2593"]]
    if max_shots is not None and int(max_shots) > 0:
        s2_ids = s2_ids[: int(max_shots)]

    raw_bundle = [
        (
            sid,
            prov.get_phys65("EAST", sid, stride=stride, source_scales=source_scales, device_spec=ea_spec),
            prov.get_wm_targets("EAST", sid, horizon_ms=horizon_ms, stride=stride),
            prov.get_outcome("EAST", sid),
        )
        for sid in s2_ids
    ]

    scenario_results: dict[str, Any] = {}
    for sc_name in scenarios:
        if sc_name not in SENSOR_DROPOUT_SPECS:
            raise ValueError(f"Unknown scenario {sc_name!r}; expected one of {tuple(SENSOR_DROPOUT_SPECS)}")
        spec = SENSOR_DROPOUT_SPECS[sc_name]
        print(
            f"  [SensorDropout] Running {sc_name} ({len(spec.phys65_features)} phys65 ch, "
            f"{len(spec.wm23_channels)}/23 WM ch masked) on {len(raw_bundle)} shots...",
            flush=True,
        )
        masked_bundle = [
            (sid, *apply_sensor_dropout_to_shot(sd, wt, spec), out)
            for sid, sd, wt, out in raw_bundle
        ]
        m0_res = _evaluate_zero_label_mode_on_shots(source_model, "M0_frozen", masked_bundle)
        m1_res = _evaluate_zero_label_mode_on_shots(source_model, "M1_intra_wm_ttt_only", masked_bundle)

        d_optpr = float((m1_res["operational_tpr"] or 0.0) - (m0_res["operational_tpr"] or 0.0))
        d_fpr = float((m1_res["fpr"] or 0.0) - (m0_res["fpr"] or 0.0))
        d_auc = float((m1_res["timely_auroc"] or 0.0) - (m0_res["timely_auroc"] or 0.0))
        d_p10 = float((m1_res["pauc10_shen"] or 0.0) - (m0_res["pauc10_shen"] or 0.0))

        scenario_results[sc_name] = {
            "spec": {
                "name": spec.name,
                "description": spec.description,
                "n_phys65_masked": len(spec.phys65_features),
                "phys65_features_masked": list(spec.phys65_features),
                "n_wm23_masked": len(spec.wm23_channels),
                "wm23_channels_masked": list(spec.wm23_channels),
                "fault_mask_indices_zeroed": list(spec.fault_mask_indices),
                "pathway_coherence_recomputed": True,
            },
            "M0_frozen": m0_res,
            "M1_intra_wm_ttt_only": m1_res,
            "delta_m1_minus_m0": {
                "delta_optpr_pp": round(100.0 * d_optpr, 2),
                "delta_fpr_pp": round(100.0 * d_fpr, 2),
                "delta_auroc": round(d_auc, 4),
                "delta_pauc10": round(d_p10, 4),
            },
        }
        print(
            f"    -> {sc_name:22s}: M0={100.0 * (m0_res['operational_tpr'] or 0.0):5.2f}%/{100.0 * (m0_res['fpr'] or 0.0):5.2f}% "
            f"(AUC={m0_res['timely_auroc']:.4f}) | "
            f"M1={100.0 * (m1_res['operational_tpr'] or 0.0):5.2f}%/{100.0 * (m1_res['fpr'] or 0.0):5.2f}% "
            f"(AUC={m1_res['timely_auroc']:.4f}) | "
            f"M1-M0={100.0 * d_optpr:+.2f}pp OpTPR, {d_auc:+.4f} AUC",
            flush=True,
        )

    # Retention & compensation summary vs baseline_all_sensors (if present)
    if "baseline_all_sensors" in scenario_results:
        b_m0_tpr = float(scenario_results["baseline_all_sensors"]["M0_frozen"]["operational_tpr"] or 0.0)
        b_m1_tpr = float(scenario_results["baseline_all_sensors"]["M1_intra_wm_ttt_only"]["operational_tpr"] or 0.0)
        b_m0_auc = float(scenario_results["baseline_all_sensors"]["M0_frozen"]["timely_auroc"] or 0.0)
        b_m1_auc = float(scenario_results["baseline_all_sensors"]["M1_intra_wm_ttt_only"]["timely_auroc"] or 0.0)
        for sc_name, sc_entry in scenario_results.items():
            m0_t = float(sc_entry["M0_frozen"]["operational_tpr"] or 0.0)
            m1_t = float(sc_entry["M1_intra_wm_ttt_only"]["operational_tpr"] or 0.0)
            m0_a = float(sc_entry["M0_frozen"]["timely_auroc"] or 0.0)
            m1_a = float(sc_entry["M1_intra_wm_ttt_only"]["timely_auroc"] or 0.0)
            sc_entry["vs_baseline_all_sensors"] = {
                "m0_optpr_change_pp": round(100.0 * (m0_t - b_m0_tpr), 2),
                "m1_optpr_change_pp": round(100.0 * (m1_t - b_m1_tpr), 2),
                "m1_minus_baseline_m0_optpr_pp": round(100.0 * (m1_t - b_m0_tpr), 2),
                "m0_auroc_change": round(m0_a - b_m0_auc, 4),
                "m1_auroc_change": round(m1_a - b_m1_auc, 4),
                "m1_beats_unmasked_m0": bool(m1_t > b_m0_tpr and m1_a > b_m0_auc),
            }

    payload = {
        "benchmark": "Zero-Label New-Device Missing-Diagnostic / Sensor-Failure Stress Suite (EAST S2_ext2593)",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "checkpoint": str(checkpoint_path),
        "horizon_ms": horizon_ms,
        "stride": stride,
        "n_shots": len(raw_bundle),
        "zero_east_labels": True,
        "scenarios": scenario_results,
    }
    sha = save_json_atomic(output_path, payload)
    payload["artifact_sha256"] = sha
    print(f"  [SensorDropout DONE] Saved {output_path} (sha256={sha[:12]})", flush=True)
    return payload


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Nature-grade Real-Time PCS Latency Profiler, Reactor Multi-FPR Curve & Sensor-Dropout Suite."
    )
    p.add_argument("--run-latency", action="store_true", help="Run Part 1: stateful 5 ms PCS latency profiler.")
    p.add_argument("--run-reactor-fpr", action="store_true", help="Run Part 2: multi-FPR Conformal PID safety curve.")
    p.add_argument("--run-sensor-dropout", action="store_true", help="Run Part 3: zero-label sensor-dropout stress test.")
    p.add_argument("--run-all", action="store_true", help="Run all 3 benchmarks sequentially.")
    p.add_argument("--output-dir", type=Path, default=RESULTS_NATURE_SUPP_DIR, help="Output directory for JSON results.")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH, help="Locked PhysTT-WM checkpoint path.")
    p.add_argument("--n-trials", type=int, default=5, help="Independent latency trials per mode (default: 5).")
    p.add_argument("--n-steps", type=int, default=500, help="PCS 5 ms steps per trial (default: 500).")
    p.add_argument("--n-warmup", type=int, default=67, help="Warmup steps before timing (default: 67).")
    p.add_argument(
        "--modes",
        type=str,
        default="",
        help="Optional comma-separated latency modes (e.g. gpu_fp32,gpu_amp_bf16,cpu_1thread,cpu_4thread).",
    )
    p.add_argument(
        "--alphas",
        type=str,
        default="0.03,0.05,0.08,0.10,0.158",
        help="Comma-separated reactor FPR targets for Part 2.",
    )
    p.add_argument(
        "--scenarios",
        type=str,
        default=",".join(DEFAULT_DROPOUT_SCENARIOS),
        help="Comma-separated sensor-dropout scenarios for Part 3.",
    )
    p.add_argument(
        "--max-shots",
        type=int,
        default=None,
        help="Optional shot cap for fast smoke runs of Part 3 (default: full 2,593 EAST S2_ext2593 shots).",
    )
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_lat = bool(args.run_latency or args.run_all)
    run_fpr = bool(args.run_reactor_fpr or args.run_all)
    run_drop = bool(args.run_sensor_dropout or args.run_all)
    if not (run_lat or run_fpr or run_drop):
        print("Specify at least one of --run-latency, --run-reactor-fpr, --run-sensor-dropout, or --run-all.")
        return 2

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if run_lat:
        modes = [m.strip() for m in args.modes.split(",") if m.strip()] or None
        run_latency_benchmark(
            checkpoint_path=args.checkpoint,
            output_path=out_dir / "pcs_latency_benchmark.json",
            n_trials=int(args.n_trials),
            n_steps=int(args.n_steps),
            n_warmup=int(args.n_warmup),
            modes=modes,
        )

    if run_fpr:
        alphas = tuple(float(a.strip()) for a in args.alphas.split(",") if a.strip())
        run_reactor_fpr_curve(
            alphas=alphas,
            output_path=out_dir / "reactor_fpr_operating_curve.json",
        )

    if run_drop:
        scenarios = tuple(s.strip() for s in args.scenarios.split(",") if s.strip())
        run_sensor_dropout_stress(
            checkpoint_path=args.checkpoint,
            output_path=out_dir / "sensor_dropout_stress.json",
            scenarios=scenarios,
            max_shots=args.max_shots,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

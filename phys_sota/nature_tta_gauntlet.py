"""Nature-grade Zero-Label Test-Time Adaptation (TTA) Gauntlet & Bifurcation Precursor-Absorption Benchmark.

Proves mechanistically why mainstream TTA methods (`Tent`, `SAR`, `EATA`, `CoTTA`) and
unconstrained world-model TTT (`Naive_WM_TTT`, `WM_TTT_NoGate`) suffer **Precursor Absorption**
on non-stationary tokamak disruption streams, whereas Quiet-Gated Frozen-Head Block-2 WM-TTT
(`PhysTT_WM_M1`) adapts out cross-machine domain shift during quiet flat-top while freezing
before precursors arrive.

Two self-contained experimental suites:
  Part 1 — Real EAST `S2_ext2593` Zero-Label TTA Gauntlet (8 arms):
    - `M0_frozen`       : Frozen J-TEXT Stage-A foundation (`phystt_wm_h20_jtext.pt`, 0 updates)
    - `Tent_ICLR21`     : Binary prediction entropy minimization (Wang et al., ICLR 2021)
    - `SAR_ICLR23`      : Sharpness-aware + high-entropy-filtered entropy minimization (Niu et al., ICLR 2023)
    - `EATA_ICML22`     : Entropy minimization + Fisher diagonal EWC anchor + redundancy filter (Niu et al., ICML 2022)
    - `CoTTA_CVPR22`    : EMA teacher + deterministic TTA Gaussian consistency + stochastic restore (Wang et al., CVPR 2022)
    - `Naive_WM_TTT`    : 20 ms world-model TTT with Quiet-Gate OFF & `wm_head` + classifier `head` UNFROZEN
    - `WM_TTT_NoGate`   : 20 ms world-model TTT with frozen heads (`Block-2` only) & Quiet-Gate OFF
    - `PhysTT_WM_M1`    : Full Quiet-Gated Frozen-Head Block-2 WM-TTT (`M1_intra_wm_ttt_only`)

  Part 2 — Controllable Stochastic Fold-Bifurcation Precursor-Absorption Benchmark (`--run-bifurcation`):
    - Stochastic saddle-node SDE `dx/dt = mu(t) - x^2 + sigma * xi(t)` with cross-domain sensor
      gain/offset drift and slow control-parameter ramp `mu(t) -> 0` across a phase-diagram grid
      of `(drift_magnitude, precursor_duration)`.
    - Evaluates `Static`, `Tent`, `Naive_WM_TTT`, and `Quiet_Gated_WM_TTT` on 400 target trajectories
      (200 tipping / 200 safe) per cell using a compact causal PyTorch Transformer.

Strict invariants enforced across every arm:
  1. Strict causality: prefix truncation `[:t_cut]` matches full-shot predictions (`< 1e-4`).
  2. Exact `0.0` byte-exact shot-end parameter reset (`finally:` restoration + explicit L_inf audit).
  3. Zero EAST label peeking for intra-shot adaptation; exact `Decimal('0.030')` (`>30 ms`) timely
     lead classification and `T6_smooth_oof_logit_pid` (`alpha_target=0.158, alpha_ceiling=0.182`).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import argparse
import inspect
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from adaptive_transfer.data_io import (
    ShotOutcome,
    get_east_era,
    load_east_splits,
    load_jtext_splits,
)
from adaptive_transfer.protocol_eval import (
    SENTINEL_SCORE,
    classify_alarm,
    eligible_mask,
)
from phys_sota.engine import _two_step_envelope, evaluate_stream_sota
from phys_sota.phys_transformer_ple import RMSNorm
from phys_sota.phys_transformer_wm import (
    N_WM_CHANNELS,
    PhysTTWMModel,
    PhysTTWMNet,
    WorldModelIntraTTT,
    _align_tail_fast_torch,
    _align_window_gpu,
    compute_world_model_loss,
)
from phys_sota.physics_features import get_tokamak_spec
from phys_sota.physics_theorems import PhysV5ShotData
from phys_sota.run_wm_s2_study import (
    RESULTS_WM_DIR,
    PhysTTWMStudyConfig,
    WMDataProvider,
    compute_shots_1_50,
    save_json,
)
from phys_sota.thresholds_multi import causal_ewma_1d, make_threshold_policy
from phys_sota.world_model_targets import WorldModelTargets

# ---------------------------------------------------------------------------
# Section A: Typed Arm Registry, Config & Parameter Scope Selectors
# ---------------------------------------------------------------------------

DEFAULT_OUT_DIR: Path = (_THIS_DIR / "results_nature_supp").resolve()
DEFAULT_CKPT_PATH: Path = (RESULTS_WM_DIR / "checkpoints" / "phystt_wm_h20_jtext.pt").resolve()

CANONICAL_ARMS: tuple[str, ...] = (
    "M0_frozen",
    "Tent_ICLR21",
    "SAR_ICLR23",
    "EATA_ICML22",
    "CoTTA_CVPR22",
    "Naive_WM_TTT",
    "WM_TTT_NoGate",
    "PhysTT_WM_M1",
)


@dataclass(frozen=True)
class TTAArmSpec:
    """Declarative specification for one zero-label intra-shot TTA arm."""

    name: str
    family: str
    scope_mode: str
    uses_quiet_gate: bool
    freezes_heads: bool
    description: str


TTA_ARM_SPECS: dict[str, TTAArmSpec] = {
    "M0_frozen": TTAArmSpec(
        name="M0_frozen",
        family="frozen",
        scope_mode="none",
        uses_quiet_gate=False,
        freezes_heads=True,
        description="Frozen J-TEXT Stage-A foundation backbone (0 test-time updates).",
    ),
    "Tent_ICLR21": TTAArmSpec(
        name="Tent_ICLR21",
        family="tent",
        scope_mode="tent_scope",
        uses_quiet_gate=False,
        freezes_heads=True,
        description="Binary prediction entropy minimization (Wang et al., ICLR 2021).",
    ),
    "SAR_ICLR23": TTAArmSpec(
        name="SAR_ICLR23",
        family="sar",
        scope_mode="tent_scope",
        uses_quiet_gate=False,
        freezes_heads=True,
        description="Sharpness-aware + high-entropy-filtered entropy minimization (Niu et al., ICLR 2023).",
    ),
    "EATA_ICML22": TTAArmSpec(
        name="EATA_ICML22",
        family="eata",
        scope_mode="tent_scope",
        uses_quiet_gate=False,
        freezes_heads=True,
        description="Entropy minimization + source Fisher diagonal anchor + redundancy filter (Niu et al., ICML 2022).",
    ),
    "CoTTA_CVPR22": TTAArmSpec(
        name="CoTTA_CVPR22",
        family="cotta",
        scope_mode="block2",
        uses_quiet_gate=False,
        freezes_heads=True,
        description="EMA teacher + TTA feature-perturbation consistency + stochastic restore (Wang et al., CVPR 2022).",
    ),
    "Naive_WM_TTT": TTAArmSpec(
        name="Naive_WM_TTT",
        family="naive_wm",
        scope_mode="block2_plus_heads",
        uses_quiet_gate=False,
        freezes_heads=False,
        description="Unconstrained 20 ms WM-TTT with Quiet-Gate OFF and wm_head + classifier head UNFROZEN.",
    ),
    "WM_TTT_NoGate": TTAArmSpec(
        name="WM_TTT_NoGate",
        family="wm_nogate",
        scope_mode="block2",
        uses_quiet_gate=False,
        freezes_heads=True,
        description="20 ms WM-TTT with frozen heads (Block-2 only) and Quiet-Gate DISABLED.",
    ),
    "PhysTT_WM_M1": TTAArmSpec(
        name="PhysTT_WM_M1",
        family="phystt_wm",
        scope_mode="block2",
        uses_quiet_gate=True,
        freezes_heads=True,
        description="Quiet-Gated Frozen-Head Block-2 WM-TTT (`PhysTT-WM` M1).",
    ),
}


@dataclass
class TTAGauntletConfig:
    """Hyperparameters for all Part 1 zero-label TTA arms."""

    tent_scope: str = "norm"  # "norm" | "block2"
    horizon_ms: int = 20
    stride: int = 5
    deadline_ms: float = 30.0
    near_upper_ms: float = 3000.0
    seed: int = 137

    # Entropy TTA hyperparameters (Tent / SAR / EATA)
    tent_lr_norm: float = 1.5e-2
    tent_lr_block2: float = 1.0e-3
    sar_rho: float = 0.05
    sar_e0_frac_ln2: float = 0.80  # H(p) < 0.80*ln(2) <=> max(p, 1-p) > 0.756
    sar_reset_em_frac_ln2: float = 0.03
    eata_e0_frac_ln2: float = 0.80
    eata_d_margin: float = 0.995
    eata_fisher_alpha: float = 0.50
    eata_fisher_source_shots: int = 48

    # CoTTA hyperparameters
    cotta_lr: float = 1.0e-3
    cotta_ema_alpha: float = 0.99
    cotta_p_restore: float = 0.01
    cotta_aug_sigma: float = 0.08
    cotta_n_aug: int = 2

    # Unconstrained WM-TTT hyperparameters (Naive_WM_TTT / WM_TTT_NoGate)
    wm_unconstrained_max_updates: int = 200
    wm_unconstrained_update_stride: int = 1
    naive_wm_lr: float = 8.0e-3
    naive_wm_ent_weight: float = 0.25
    nogate_wm_lr: float = 8.0e-3
    grad_clip: float = 1.0


@dataclass
class ShotTTAResult:
    """Per-shot causal inference + adaptation telemetry for one TTA arm."""

    total_logit: np.ndarray
    n_updates: int
    delta_l2_norm: float
    n_params_adapted: int
    param_scope: str
    reset_err: float
    wm_res_energy_peak: float = 0.0


def resolve_param_scope(arm: str, tent_scope: str) -> str:
    if arm not in TTA_ARM_SPECS:
        raise ValueError(f"Unknown arm={arm!r}; valid arms: {CANONICAL_ARMS}")
    spec = TTA_ARM_SPECS[arm]
    if spec.scope_mode == "tent_scope":
        if tent_scope not in ("norm", "block2"):
            raise ValueError(f"tent_scope must be 'norm' or 'block2', got {tent_scope!r}")
        return tent_scope
    return spec.scope_mode


def select_arm_named_params(net: PhysTTWMNet, scope: str) -> list[tuple[str, nn.Parameter]]:
    """Select exact trainable `(name, param)` pairs for a given TTA parameter scope."""
    if scope == "none":
        return []
    if scope == "norm":
        # Block-2 RMSNorm affine scale weights (`norm_t`, `norm_p`, `norm_ff`)
        selected: list[tuple[str, nn.Parameter]] = []
        for name, p in net.block2.named_parameters():
            if ".lora_A" in name or ".lora_B" in name or name.endswith("slow_pathway_gate_delta"):
                continue
            if "norm" in name:
                selected.append((f"block2.{name}", p))
        return selected
    if scope == "block2":
        selected = []
        for name, p in net.block2.named_parameters():
            if ".lora_A" in name or ".lora_B" in name or name.endswith("slow_pathway_gate_delta"):
                continue
            selected.append((f"block2.{name}", p))
        return selected
    if scope == "block2_plus_heads":
        selected = select_arm_named_params(net, "block2")
        for name, p in net.wm_head.named_parameters():
            selected.append((f"wm_head.{name}", p))
        for name, p in net.head.named_parameters():
            if name.startswith("slow_"):
                continue
            selected.append((f"head.{name}", p))
        return selected
    raise ValueError(f"Unsupported param scope={scope!r}")


def _binary_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    z = logits.float()
    p = torch.sigmoid(z)
    return -(p * F.logsigmoid(z) + (1.0 - p) * F.logsigmoid(-z))


def _slice_basis_dict(
    basis_dict: Mapping[str, torch.Tensor],
    t0: int,
    t1: int,
    seq_len: int,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in basis_dict.items():
        if torch.is_tensor(v) and v.ndim >= 2 and int(v.shape[1]) == seq_len:
            out[k] = v[:, t0:t1]
        else:
            out[k] = v
    return out


def _causal_step_gaussian_noise(
    t_start: int,
    t_end: int,
    n_tokens: int,
    d_model: int,
    *,
    seed: int,
    aug_idx: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Stateless step-indexed Box-Muller Gaussian noise guaranteeing exact prefix causality."""
    steps = torch.arange(t_start, t_end, device=device, dtype=torch.int64)[:, None, None]
    toks = torch.arange(n_tokens, device=device, dtype=torch.int64)[None, :, None]
    dims = torch.arange(d_model, device=device, dtype=torch.int64)[None, None, :]
    h = (
        steps * 73856093
        + toks * 19349663
        + dims * 83492791
        + int(aug_idx) * 2654435761
        + int(seed) * 1597334677
    )
    h1 = ((h ^ (h >> 13)) * 1274126177) & 0x7FFFFFFF
    h2 = (((h + 1013904223) ^ ((h + 1013904223) >> 13)) * 1664525) & 0x7FFFFFFF
    u1 = (h1.to(torch.float32) + 1.0) / float(0x80000001)
    u2 = (h2.to(torch.float32) + 1.0) / float(0x80000001)
    z = torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * math.pi * u2)
    return z.unsqueeze(0).to(dtype=dtype)


def _max_param_abs_diff(params: Sequence[nn.Parameter], snap: Sequence[torch.Tensor]) -> float:
    if not params:
        return 0.0
    with torch.no_grad():
        diffs = [float((p.detach() - s).abs().max().item()) for p, s in zip(params, snap)]
    return max(diffs) if diffs else 0.0


def _param_delta_l2(params: Sequence[nn.Parameter], snap: Sequence[torch.Tensor]) -> float:
    if not params:
        return 0.0
    with torch.no_grad():
        sq = sum(float((p.detach() - s).float().pow(2).sum().item()) for p, s in zip(params, snap))
    return math.sqrt(max(0.0, sq))


def compute_source_fisher_diagonal(
    model: PhysTTWMModel,
    source_shots: Sequence[PhysV5ShotData],
    *,
    scope: str,
    max_steps_per_shot: int = 256,
) -> dict[str, torch.Tensor]:
    """Compute normalized source-domain diagonal Fisher matrix for `EATA_ICML22` (zero target data)."""
    net = model.net
    net.eval()
    named_params = select_arm_named_params(net, scope)
    if not named_params:
        return {}
    params = [p for _, p in named_params]
    names = [n for n, _ in named_params]
    orig_req = [bool(p.requires_grad) for p in params]
    fisher_acc: dict[str, torch.Tensor] = {
        n: torch.zeros_like(p, dtype=torch.float32, device=p.device) for n, p in named_params
    }
    n_used = 0
    try:
        for p in params:
            p.requires_grad_(True)
            p.grad = None
        for sd in source_shots:
            X = np.asarray(sd.X, dtype=np.float32)
            fm = np.asarray(sd.fault_masks, dtype=np.float32)
            if len(X) == 0:
                continue
            if len(X) > max_steps_per_shot:
                X = X[:max_steps_per_shot]
                fm = fm[:max_steps_per_shot]
            xt = torch.from_numpy(X[None, :, :]).to(model.device)
            fmt = torch.from_numpy(fm[None, :, :]).to(model.device)
            with torch.no_grad():
                h_stem, basis_dict, tc_t = net.encode_stem(xt, fault_masks=fmt, use_slow_head=False)
                h1, _, _ = net.run_block1_chunked(h_stem, return_pathway_attn=False)
            alibi = net._get_alibi_bias(int(h1.shape[1]), valid_mask=None)
            with torch.enable_grad():
                h2, _, _ = net.block2(h1.float(), alibi, active_rank=0, use_slow_gate=False)
                dec = net.head(h2, basis_dict, tc_t.float(), use_slow_head=False, use_wm_residual=False)
                z = dec["base_total_logit"][0]
                # Empirical Fisher of binary self-entropy / pseudo-label NLL on source domain
                p_hat = torch.sigmoid(z.detach())
                pseudo_y = (p_hat >= 0.5).float()
                loss = F.binary_cross_entropy_with_logits(z.float(), pseudo_y)
                loss.backward()
            with torch.no_grad():
                for n, p in zip(names, params):
                    if p.grad is not None:
                        fisher_acc[n].add_(p.grad.detach().float().pow(2))
                        p.grad = None
            n_used += 1
    finally:
        for p, rg in zip(params, orig_req):
            p.requires_grad_(rg)
            p.grad = None
        net.eval()

    if n_used == 0:
        return {n: torch.ones_like(v) for n, v in fisher_acc.items()}

    # Normalize so mean Fisher entry is 1.0 (scale-invariant across scopes & synthetic/real models)
    total_sum = sum(float(v.sum().item()) for v in fisher_acc.values())
    total_cnt = sum(int(v.numel()) for v in fisher_acc.values())
    mean_f = total_sum / max(1, total_cnt)
    denom = max(mean_f, 1e-12)
    return {n: (v / denom).detach() for n, v in fisher_acc.items()}


# ---------------------------------------------------------------------------
# Section B: Strictly Causal Per-Arm Streaming Runners
# ---------------------------------------------------------------------------


def _run_entropy_family_shot(
    model: PhysTTWMModel,
    sd: PhysV5ShotData,
    *,
    arm: str,
    tta_cfg: TTAGauntletConfig,
    fisher_diag: Mapping[str, torch.Tensor] | None = None,
) -> ShotTTAResult:
    """Strictly causal chunked runner for `Tent_ICLR21`, `SAR_ICLR23`, and `EATA_ICML22`."""
    net = model.net
    cfg = model.cfg
    net.eval()
    X, _, fm, _ = model._extract_shot_65(sd)
    seq_len = len(X)
    scope = resolve_param_scope(arm, tta_cfg.tent_scope)
    named_params = select_arm_named_params(net, scope)
    params = [p for _, p in named_params]
    names = [n for n, _ in named_params]
    n_params_adapted = sum(p.numel() for p in params)
    if seq_len == 0:
        return ShotTTAResult(
            total_logit=np.empty(0, dtype=np.float64),
            n_updates=0,
            delta_l2_norm=0.0,
            n_params_adapted=n_params_adapted,
            param_scope=scope,
            reset_err=0.0,
        )

    clip_v = float(cfg.logit_clip)
    chunk_steps = max(4, int(cfg.ttt_chunk_steps))
    overlap = max(0, int(cfg.window_len) - 1)
    lr = float(tta_cfg.tent_lr_norm if scope == "norm" else tta_cfg.tent_lr_block2)
    e0_sar = float(tta_cfg.sar_e0_frac_ln2) * math.log(2.0)
    reset_em_sar = float(tta_cfg.sar_reset_em_frac_ln2) * math.log(2.0)
    e0_eata = float(tta_cfg.eata_e0_frac_ln2) * math.log(2.0)

    xt = torch.from_numpy(X[None, :, :]).to(model.device)
    fmt = torch.from_numpy(fm[None, :, :]).to(model.device)
    with torch.no_grad():
        h_stem, basis_dict, tc_t = net.encode_stem(xt, fault_masks=fmt, use_slow_head=False)
        h1, _, _ = net.run_block1_chunked(h_stem, return_pathway_attn=False)

    snapshot = [p.detach().clone() for p in params]
    orig_req = [bool(p.requires_grad) for p in params]
    all_params = list(net.parameters())
    all_snap_norm = None

    pred_chunks: list[torch.Tensor] = []
    updates_done = 0
    delta_l2 = 0.0

    try:
        for p in params:
            p.requires_grad_(True)
            p.grad = None
        optimizer = torch.optim.Adam(params, lr=lr) if params else None
        em_sar: float | None = None
        eata_running_feat: torch.Tensor | None = None
        eata_n_seen: int = 0

        fisher_list: list[torch.Tensor] = []
        if arm == "EATA_ICML22":
            for n, p in zip(names, params):
                if fisher_diag is not None and n in fisher_diag:
                    fisher_list.append(fisher_diag[n].to(device=p.device, dtype=torch.float32))
                else:
                    fisher_list.append(torch.ones_like(p, dtype=torch.float32))

        t0 = 0
        while t0 < seq_len:
            t1 = min(seq_len, t0 + chunk_steps)
            lo_ctx = max(0, t0 - overlap)
            alibi_ctx = net._get_alibi_bias(t1 - lo_ctx, valid_mask=None)
            basis_c = _slice_basis_dict(basis_dict, t0, t1, seq_len)
            tc_c = tc_t[:, t0:t1].float()
            can_update = (t1 < seq_len) and (optimizer is not None)

            if not can_update:
                with torch.no_grad():
                    h2_ctx, _, _ = net.block2(h1[:, lo_ctx:t1].float(), alibi_ctx, active_rank=0, use_slow_gate=False)
                    h2_c = h2_ctx[:, t0 - lo_ctx :]
                    dec = net.head(h2_c, basis_c, tc_c, use_slow_head=False, use_wm_residual=False)
                    pred_chunks.append(dec["base_total_logit"][0].detach().clamp(-clip_v, clip_v))
                t0 = t1
                continue

            with torch.enable_grad():
                h2_ctx, _, _ = net.block2(h1[:, lo_ctx:t1].float(), alibi_ctx, active_rank=0, use_slow_gate=False)
                h2_c = h2_ctx[:, t0 - lo_ctx :]
                dec = net.head(h2_c, basis_c, tc_c, use_slow_head=False, use_wm_residual=False)
                z_c = dec["base_total_logit"][0]
                # Emit strictly causal prediction BEFORE modifying parameters!
                pred_chunks.append(z_c.detach().clamp(-clip_v, clip_v))

                ent = _binary_entropy_from_logits(z_c)

                if arm == "Tent_ICLR21":
                    optimizer.zero_grad(set_to_none=True)
                    loss = ent.mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, float(tta_cfg.grad_clip))
                    optimizer.step()
                    updates_done += 1

                elif arm == "SAR_ICLR23":
                    mask1 = ent < e0_sar
                    if bool(mask1.any().item()):
                        optimizer.zero_grad(set_to_none=True)
                        loss1 = ent[mask1].mean()
                        loss1.backward()
                        # Step 1: SAM ascent perturbation e_w = rho * g / ||g||
                        with torch.no_grad():
                            sq_g = sum(
                                float(p.grad.detach().float().pow(2).sum().item())
                                for p in params
                                if p.grad is not None
                            )
                            gnorm = math.sqrt(max(0.0, sq_g)) + 1e-12
                            scale = float(tta_cfg.sar_rho) / gnorm
                            eps_list: list[torch.Tensor | None] = []
                            for p in params:
                                if p.grad is not None:
                                    ew = p.grad.detach() * scale
                                    p.add_(ew)
                                    eps_list.append(ew)
                                else:
                                    eps_list.append(None)
                        optimizer.zero_grad(set_to_none=True)
                        # Step 2: Re-evaluate at perturbed weights
                        h2_ctx2, _, _ = net.block2(
                            h1[:, lo_ctx:t1].float(), alibi_ctx, active_rank=0, use_slow_gate=False
                        )
                        h2_c2 = h2_ctx2[:, t0 - lo_ctx :]
                        dec2 = net.head(h2_c2, basis_c, tc_c, use_slow_head=False, use_wm_residual=False)
                        ent2 = _binary_entropy_from_logits(dec2["base_total_logit"][0])
                        mask2 = ent2 < e0_sar
                        stepped = False
                        loss2_val = 0.0
                        if bool(mask2.any().item()):
                            loss2 = ent2[mask2].mean()
                            loss2_val = float(loss2.detach().item())
                            loss2.backward()
                            torch.nn.utils.clip_grad_norm_(params, float(tta_cfg.grad_clip))
                            stepped = True
                        # Remove perturbation before optimizer descent step
                        with torch.no_grad():
                            for p, ew in zip(params, eps_list):
                                if ew is not None:
                                    p.sub_(ew)
                        if stepped:
                            optimizer.step()
                            updates_done += 1
                            em_sar = loss2_val if em_sar is None else (0.9 * em_sar + 0.1 * loss2_val)
                            if em_sar < reset_em_sar:
                                with torch.no_grad():
                                    torch._foreach_copy_(params, snapshot)
                                optimizer.state.clear()
                                em_sar = None
                        else:
                            optimizer.zero_grad(set_to_none=True)

                elif arm == "EATA_ICML22":
                    mask_ent = ent < e0_eata
                    if bool(mask_ent.any().item()):
                        # Redundancy filtering over normalized causal pathway+global logit signature
                        feat_r = F.normalize(
                            torch.cat([dec["p_logits"][0], dec["g_logit"][0].unsqueeze(-1)], dim=-1)
                            .detach()
                            .float(),
                            dim=-1,
                        )
                        if eata_running_feat is None:
                            mask_keep = mask_ent
                        else:
                            cos_sim = F.cosine_similarity(feat_r, eata_running_feat.unsqueeze(0), dim=-1)
                            mask_keep = mask_ent & (cos_sim < float(tta_cfg.eata_d_margin))
                        if bool(mask_keep.any().item()):
                            accepted_feat = feat_r[mask_keep]
                            n_acc = int(accepted_feat.shape[0])
                            if eata_running_feat is None:
                                eata_running_feat = F.normalize(accepted_feat.mean(dim=0), dim=-1)
                                eata_n_seen = n_acc
                            else:
                                tot_n = eata_n_seen + n_acc
                                eata_running_feat = F.normalize(
                                    (eata_running_feat * float(eata_n_seen) + accepted_feat.sum(dim=0))
                                    / float(tot_n),
                                    dim=-1,
                                )
                                eata_n_seen = tot_n
                            ent_sel = ent[mask_keep]
                            coeff = torch.exp(-(ent_sel.detach() - e0_eata))
                            loss_ent = (coeff * ent_sel).mean()
                            loss_ewc = torch.zeros((), dtype=torch.float32, device=model.device)
                            for p, p0, f_diag in zip(params, snapshot, fisher_list):
                                loss_ewc = loss_ewc + (f_diag * (p.float() - p0.float()).pow(2)).sum()
                            loss = loss_ent + float(tta_cfg.eata_fisher_alpha) * loss_ewc
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(params, float(tta_cfg.grad_clip))
                            optimizer.step()
                            updates_done += 1
            t0 = t1

        delta_l2 = _param_delta_l2(params, snapshot)
    finally:
        with torch.no_grad():
            if params:
                torch._foreach_copy_(params, snapshot)
                for p, rg in zip(params, orig_req):
                    p.requires_grad_(rg)
                    p.grad = None
        if net.training:
            net.eval()

    _ = (all_params, all_snap_norm)
    reset_err = _max_param_abs_diff(params, snapshot)
    tot_np = torch.cat(pred_chunks, dim=0).detach().cpu().numpy().astype(np.float64)
    return ShotTTAResult(
        total_logit=tot_np,
        n_updates=int(updates_done),
        delta_l2_norm=float(delta_l2),
        n_params_adapted=int(n_params_adapted),
        param_scope=scope,
        reset_err=float(reset_err),
    )


def _run_cotta_shot(
    model: PhysTTWMModel,
    sd: PhysV5ShotData,
    *,
    tta_cfg: TTAGauntletConfig,
    shot_seed: int,
) -> ShotTTAResult:
    """Strictly causal `CoTTA_CVPR22`: EMA teacher + deterministic TTA consistency + stochastic restore."""
    net = model.net
    cfg = model.cfg
    net.eval()
    X, _, fm, _ = model._extract_shot_65(sd)
    seq_len = len(X)
    scope = "block2"
    named_params = select_arm_named_params(net, scope)
    params = [p for _, p in named_params]
    n_params_adapted = sum(p.numel() for p in params)
    if seq_len == 0:
        return ShotTTAResult(
            total_logit=np.empty(0, dtype=np.float64),
            n_updates=0,
            delta_l2_norm=0.0,
            n_params_adapted=n_params_adapted,
            param_scope=scope,
            reset_err=0.0,
        )

    clip_v = float(cfg.logit_clip)
    chunk_steps = max(4, int(cfg.ttt_chunk_steps))
    overlap = max(0, int(cfg.window_len) - 1)
    ema_alpha = float(tta_cfg.cotta_ema_alpha)
    p_restore = float(tta_cfg.cotta_p_restore)
    aug_sigma = float(tta_cfg.cotta_aug_sigma)
    n_aug = max(1, int(tta_cfg.cotta_n_aug))

    xt = torch.from_numpy(X[None, :, :]).to(model.device)
    fmt = torch.from_numpy(fm[None, :, :]).to(model.device)
    with torch.no_grad():
        h_stem, basis_dict, tc_t = net.encode_stem(xt, fault_masks=fmt, use_slow_head=False)
        h1, _, _ = net.run_block1_chunked(h_stem, return_pathway_attn=False)

    n_tokens = int(h1.shape[2])
    d_model = int(h1.shape[3])

    source_snap = [p.detach().clone() for p in params]
    ema_params = [p.detach().clone() for p in params]
    orig_req = [bool(p.requires_grad) for p in params]

    pred_chunks: list[torch.Tensor] = []
    updates_done = 0
    delta_l2 = 0.0

    try:
        for p in params:
            p.requires_grad_(True)
            p.grad = None
        optimizer = torch.optim.Adam(params, lr=float(tta_cfg.cotta_lr))

        t0 = 0
        chunk_idx = 0
        while t0 < seq_len:
            t1 = min(seq_len, t0 + chunk_steps)
            lo_ctx = max(0, t0 - overlap)
            alibi_ctx = net._get_alibi_bias(t1 - lo_ctx, valid_mask=None)
            basis_c = _slice_basis_dict(basis_dict, t0, t1, seq_len)
            tc_c = tc_t[:, t0:t1].float()
            h1_ctx = h1[:, lo_ctx:t1].float()

            # 1. EMA Teacher forward (clean + K deterministic step-indexed Gaussian perturbations)
            with torch.no_grad():
                stu_buf = [p.detach().clone() for p in params]
                torch._foreach_copy_(params, ema_params)
                try:
                    h2_t0, _, _ = net.block2(h1_ctx, alibi_ctx, active_rank=0, use_slow_gate=False)
                    z_tea0 = net.head(
                        h2_t0[:, t0 - lo_ctx :], basis_c, tc_c, use_slow_head=False, use_wm_residual=False
                    )["base_total_logit"][0].float()
                    p_tea_acc = torch.sigmoid(z_tea0)
                    for aug_k in range(1, n_aug + 1):
                        eps_k = _causal_step_gaussian_noise(
                            lo_ctx,
                            t1,
                            n_tokens,
                            d_model,
                            seed=shot_seed,
                            aug_idx=aug_k,
                            device=h1.device,
                            dtype=h1_ctx.dtype,
                        )
                        h2_tk, _, _ = net.block2(
                            h1_ctx + aug_sigma * eps_k, alibi_ctx, active_rank=0, use_slow_gate=False
                        )
                        z_teak = net.head(
                            h2_tk[:, t0 - lo_ctx :], basis_c, tc_c, use_slow_head=False, use_wm_residual=False
                        )["base_total_logit"][0].float()
                        p_tea_acc = p_tea_acc + torch.sigmoid(z_teak)
                    p_tea = (p_tea_acc / float(n_aug + 1)).clamp(1e-6, 1.0 - 1e-6)
                    z_emit = torch.logit(p_tea).clamp(-clip_v, clip_v)
                finally:
                    torch._foreach_copy_(params, stu_buf)

            # Emit strictly causal EMA-teacher prediction BEFORE any update!
            pred_chunks.append(z_emit.detach())

            # 2. Student consistency update + EMA update + stochastic restore (only for future chunks)
            if t1 < seq_len:
                with torch.enable_grad():
                    h2_s, _, _ = net.block2(h1_ctx, alibi_ctx, active_rank=0, use_slow_gate=False)
                    z_stu = net.head(
                        h2_s[:, t0 - lo_ctx :], basis_c, tc_c, use_slow_head=False, use_wm_residual=False
                    )["base_total_logit"][0].float()
                    p_stu = torch.sigmoid(z_stu)
                    log_pt = torch.log(p_tea)
                    log_1mpt = torch.log(1.0 - p_tea)
                    loss = -0.5 * (
                        p_tea * F.logsigmoid(z_stu)
                        + (1.0 - p_tea) * F.logsigmoid(-z_stu)
                        + p_stu * log_pt
                        + (1.0 - p_stu) * log_1mpt
                    ).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, float(tta_cfg.grad_clip))
                    optimizer.step()

                with torch.no_grad():
                    # EMA teacher update
                    for ep, sp in zip(ema_params, params):
                        ep.mul_(ema_alpha).add_(sp.detach(), alpha=1.0 - ema_alpha)
                    # Deterministic chunk-seeded stochastic restoration to source snapshot
                    if p_restore > 0.0:
                        gen = torch.Generator(device="cpu")
                        gen.manual_seed((int(shot_seed) * 1000003 + chunk_idx * 10007) & 0x7FFFFFFF)
                        for p, p0 in zip(params, source_snap):
                            mask = (torch.rand(p.shape, generator=gen) < p_restore).to(device=p.device)
                            p.copy_(torch.where(mask, p0, p))
                updates_done += 1

            t0 = t1
            chunk_idx += 1

        delta_l2 = _param_delta_l2(params, source_snap)
    finally:
        with torch.no_grad():
            if params:
                torch._foreach_copy_(params, source_snap)
                for p, rg in zip(params, orig_req):
                    p.requires_grad_(rg)
                    p.grad = None
        if net.training:
            net.eval()

    reset_err = _max_param_abs_diff(params, source_snap)
    tot_np = torch.cat(pred_chunks, dim=0).detach().cpu().numpy().astype(np.float64)
    return ShotTTAResult(
        total_logit=tot_np,
        n_updates=int(updates_done),
        delta_l2_norm=float(delta_l2),
        n_params_adapted=int(n_params_adapted),
        param_scope=scope,
        reset_err=float(reset_err),
    )


def _run_unconstrained_wm_shot(
    model: PhysTTWMModel,
    sd: PhysV5ShotData,
    wt: WorldModelTargets | None,
    *,
    arm: str,
    tta_cfg: TTAGauntletConfig,
) -> ShotTTAResult:
    """Strictly causal 20 ms WM-TTT with Quiet-Gate DISABLED (`Naive_WM_TTT` or `WM_TTT_NoGate`).

    - `Naive_WM_TTT`: Quiet-Gate OFF + `Block-2`, `wm_head`, and classifier `head` ALL UNFROZEN.
      Updates continuously (including inside precursors) on `L_world + lambda_ent * H(p)`, plus
      ungated residual normalization updates -> directly isolates Precursor Absorption.
    - `WM_TTT_NoGate`: Quiet-Gate OFF + `wm_head` & classifier `head` FROZEN (`Block-2` only).
      Updates continuously on `L_world` without quiet-phase freezing or logit trust-cap.
    """
    net = model.net
    cfg = model.cfg
    net.eval()
    X, _, fm, _ = model._extract_shot_65(sd)
    seq_len = len(X)
    is_naive = (arm == "Naive_WM_TTT")
    scope = "block2_plus_heads" if is_naive else "block2"
    named_params = select_arm_named_params(net, scope)
    params = [p for _, p in named_params]
    n_params_adapted = sum(p.numel() for p in params)
    if seq_len == 0:
        return ShotTTAResult(
            total_logit=np.empty(0, dtype=np.float64),
            n_updates=0,
            delta_l2_norm=0.0,
            n_params_adapted=n_params_adapted,
            param_scope=scope,
            reset_err=0.0,
        )

    dx_obs, valid_obs, _, _ = model._extract_wm_targets(sd, seq_len, wm_targets=wt)
    dev = model.device
    clip_v = float(cfg.logit_clip)
    chunk_steps = max(4, int(cfg.ttt_chunk_steps))
    w_ttt = max(8, int(cfg.ttt_window_steps))
    overlap = max(0, int(cfg.window_len) - 1)
    horizon_ms = int(cfg.horizon_ms)
    stride = int(cfg.stride)
    d_steps = max(1, math.ceil(float(horizon_ms) / float(stride)))
    lr = float(tta_cfg.naive_wm_lr if is_naive else tta_cfg.nogate_wm_lr)
    lam_anc = 0.0 if is_naive else float(cfg.ttt_lambda_anchor)
    max_updates = max(1, int(tta_cfg.wm_unconstrained_max_updates))
    update_stride = max(1, int(tta_cfg.wm_unconstrained_update_stride))
    grad_clip = float(tta_cfg.grad_clip)

    scale_floor = float(max(0.10, cfg.wm_scale_floor))
    sat_cap = float(max(0.5, cfg.wm_sat_cap))
    half_life_ms = float(max(1.0, cfg.wm_persist_half_life_ms))
    alpha_p = 1.0 - math.exp(-float(stride) / half_life_ms)
    one_m_ap = 1.0 - alpha_p
    eb_k = float(max(1.0, cfg.ttt_eb_prior_k))

    xt = torch.from_numpy(X[None, :, :]).to(dev)
    fmt = torch.from_numpy(fm[None, :, :]).to(dev)
    dx_obs_t = torch.from_numpy(dx_obs[None, :, :]).to(dev)
    valid_obs_t = torch.from_numpy(valid_obs[None, :, :]).to(dev)

    with torch.no_grad():
        h_stem, basis_dict, tc_t = net.encode_stem(xt, fault_masks=fmt, use_slow_head=False)
        h1, _, _ = net.run_block1_chunked(h_stem, return_pathway_attn=False)

    src_scale_np = np.maximum(net.head.wm_scale_quiet.detach().cpu().numpy().astype(np.float64), scale_floor)
    src_u_quiet_np = np.clip(net.head.wm_u_quiet_mean.detach().cpu().numpy().astype(np.float64), 0.0, sat_cap * 0.8)
    ema_abs_e = src_scale_np.copy()
    ema_quiet_u = src_u_quiet_np.copy()
    u_signed_p = np.zeros(N_WM_CHANNELS, dtype=np.float64)
    u_abs_p = np.zeros(N_WM_CHANNELS, dtype=np.float64)
    n_obs_seen = 0.0

    dx_obs_np = dx_obs.astype(np.float64, copy=False)
    valid_obs_np = valid_obs.astype(np.float64, copy=False)
    valid_bool_np = valid_obs_np > 0.5
    n_valid_np = valid_obs_np.sum(axis=1)
    gmat_np = net.head.wm_group_mat.detach().cpu().numpy().astype(np.float64)
    g_counts_np = valid_obs_np @ gmat_np

    dx_hat_buf = torch.empty((1, seq_len, N_WM_CHANNELS), dtype=torch.float32, device=dev)
    res_energy_peak = 0.0

    def _compute_ungated_chunk_diag(t0_c: int, t1_c: int) -> dict[str, torch.Tensor]:
        """Causal residual state updated WITHOUT quiet-phase gating (precursor errors inflate baseline!)."""
        nonlocal ema_abs_e, ema_quiet_u, u_signed_p, u_abs_p, n_obs_seen, res_energy_peak
        del_c_t = _align_window_gpu(dx_hat_buf, t0_c, t1_c, horizon_ms, stride, d_steps)
        del_c_np = del_c_t[0].detach().cpu().numpy().astype(np.float64)
        span = t1_c - t0_c
        inv_sat = 1.0 / sat_cap

        denom_eb = eb_k + n_obs_seen
        sc_cur = np.maximum((eb_k * src_scale_np + n_obs_seen * ema_abs_e) / denom_eb, scale_floor)
        mu_q_cur = (eb_k * src_u_quiet_np + n_obs_seen * ema_quiet_u) / denom_eb

        vf_sub = valid_obs_np[t0_c:t1_c]
        n_v_sub = n_valid_np[t0_c:t1_c]
        e_sub = vf_sub * (dx_obs_np[t0_c:t1_c] - del_c_np)
        u_sgn_sub = vf_sub * (sat_cap * np.tanh((e_sub * inv_sat) / sc_cur[None, :]))
        u_abs_sub = np.abs(u_sgn_sub)

        u_sp_blk = np.empty((span, N_WM_CHANNELS), dtype=np.float64)
        u_ap_blk = np.empty((span, N_WM_CHANNELS), dtype=np.float64)
        for loc_i in range(span):
            u_signed_p = one_m_ap * u_signed_p + alpha_p * u_sgn_sub[loc_i]
            u_abs_p = one_m_ap * u_abs_p + alpha_p * u_abs_sub[loc_i]
            u_sp_blk[loc_i] = u_signed_p
            u_ap_blk[loc_i] = u_abs_p

        excess_blk = vf_sub * np.maximum(u_ap_blk - mu_q_cur[None, :], 0.0)
        sq_sum_blk = np.einsum("tc,tc->t", excess_blk, excess_blk)
        has_obs_blk = n_v_sub > 0.0
        res_e_blk = np.where(has_obs_blk, np.sqrt(sq_sum_blk / np.maximum(n_v_sub, 1.0) + 1e-8), 0.0)
        if len(res_e_blk) > 0:
            res_energy_peak = max(res_energy_peak, float(np.max(res_e_blk)))
        gc_blk = g_counts_np[t0_c:t1_c]
        g_scores_blk = np.where(gc_blk > 0.0, (excess_blk @ gmat_np) / np.maximum(gc_blk, 1.0), 0.0)

        # Ungated baseline update: EVERY observed step (including precursors!) adapts baseline
        if bool(np.any(has_obs_blk)):
            vm_q = valid_bool_np[t0_c:t1_c][has_obs_blk]
            abs_q = np.abs(e_sub[has_obs_blk])
            uap_q = u_ap_blk[has_obs_blk]
            for q_r in range(vm_q.shape[0]):
                vm_b = vm_q[q_r]
                ema_abs_e = np.where(
                    vm_b, 0.94 * ema_abs_e + 0.06 * np.maximum(abs_q[q_r], scale_floor), ema_abs_e
                )
                ema_quiet_u = np.where(vm_b, 0.94 * ema_quiet_u + 0.06 * uap_q[q_r], ema_quiet_u)
                n_obs_seen = min(n_obs_seen + 1.0, 200.0)

        return {
            "u_signed_persist": torch.from_numpy(u_sp_blk.astype(np.float32)).to(dev).unsqueeze(0),
            "e_abs_norm": torch.from_numpy(excess_blk.astype(np.float32)).to(dev).unsqueeze(0),
            "res_energy": torch.from_numpy(res_e_blk.astype(np.float32)).to(dev).unsqueeze(0),
            "group_scores": torch.from_numpy(g_scores_blk.astype(np.float32)).to(dev).unsqueeze(0),
            "has_obs": torch.from_numpy(has_obs_blk.astype(np.float32)).to(dev).unsqueeze(0),
        }

    snapshot = [p.detach().clone() for p in params]
    orig_req = [bool(p.requires_grad) for p in params]
    param_to_snap = {id(p): s for p, s in zip(params, snapshot)}

    pred_chunks: list[torch.Tensor] = []
    updates_done = 0
    delta_l2 = 0.0

    try:
        for p in params:
            p.requires_grad_(True)
            p.grad = None

        t0 = 0
        chunk_idx = 0
        while t0 < seq_len:
            t1 = min(seq_len, t0 + chunk_steps)
            lo_ctx = max(0, t0 - overlap)
            w_lo = min(t0, max(lo_ctx, t1 - w_ttt))
            alibi_ctx = net._get_alibi_bias(t1 - lo_ctx, valid_mask=None)
            basis_c = _slice_basis_dict(basis_dict, t0, t1, seq_len)
            tc_c = tc_t[:, t0:t1].float()

            can_update = (
                (t1 < seq_len)
                and (updates_done < max_updates)
                and ((updates_done < 2) or (chunk_idx % update_stride == 0))
                and ((t1 - w_lo) >= (d_steps + 2))
            )

            if can_update:
                with torch.enable_grad():
                    h2_ctx, _, _ = net.block2(
                        h1[:, lo_ctx:t1].float(), alibi_ctx, active_rank=0, use_slow_gate=False
                    )
                    h2_win = h2_ctx[:, w_lo - lo_ctx :]
                    dx_w, lv_w = net.wm_head(h2_win)
                    c_off = t0 - w_lo
                    h2_c = h2_win[:, c_off:]
                    dx_hat_buf[:, t0:t1] = dx_w[:, c_off:].detach()

                    pre_diag_c = _compute_ungated_chunk_diag(t0, t1)
                    dec = net.head(
                        h2_c,
                        basis_c,
                        tc_c,
                        dx_obs=dx_obs_t[:, t0:t1, :].float(),
                        valid_obs=valid_obs_t[:, t0:t1, :].float(),
                        dx_hat_delayed=_align_window_gpu(dx_hat_buf, t0, t1, horizon_ms, stride, d_steps).float(),
                        precomputed_res_diag=pre_diag_c,
                        use_slow_head=False,
                        use_wm_residual=True,
                    )
                    z_c = dec["total_logit"][0]
                    # Strictly causal emission BEFORE gradient update!
                    pred_chunks.append(z_c.detach().clamp(-clip_v, clip_v))

                    # Ungated WM loss over [w_lo + d_steps, t1) — NO quiet mask!
                    dxlv_del = _align_tail_fast_torch(
                        torch.cat([dx_w, lv_w], dim=-1), horizon_ms, stride, d_steps
                    )
                    dx_del_t, lv_del_t = dxlv_del.split(N_WM_CHANNELS, dim=-1)
                    valid_slice = valid_obs_t[:, w_lo + d_steps : t1, :]
                    has_valid_wm = float(valid_slice.sum().item()) > 0.0
                    l_world = (
                        compute_world_model_loss(
                            dx_del_t,
                            lv_del_t,
                            dx_obs_t[:, w_lo + d_steps : t1, :],
                            valid_slice,
                            huber_delta=float(cfg.world_huber_delta),
                            log_var_min=float(cfg.world_log_var_min),
                            step_weights=None,
                            check_empty=False,
                        )
                        if has_valid_wm
                        else (dx_w.sum() * 0.0)
                    )
                    if is_naive:
                        # Unfrozen classifier head + wm_head + Block-2 joint self-supervised absorption
                        l_ent = _binary_entropy_from_logits(z_c).mean()
                        loss = l_world + float(tta_cfg.naive_wm_ent_weight) * l_ent
                    else:
                        loss = l_world

                    if has_valid_wm or is_naive:
                        loss.backward()
                        act_p = [p for p in params if p.grad is not None]
                        act_g = [p.grad for p in act_p if p.grad is not None]
                        if act_p:
                            with torch.no_grad():
                                if lam_anc > 0.0:
                                    act_s = [param_to_snap[id(p)] for p in act_p]
                                    diffs = torch._foreach_sub(act_p, act_s)
                                    torch._foreach_add_(act_g, diffs, alpha=lam_anc)
                                torch._foreach_clamp_min_(act_g, -grad_clip)
                                torch._foreach_clamp_max_(act_g, grad_clip)
                                torch._foreach_sub_(act_p, act_g, alpha=lr)
                                torch._foreach_zero_(act_g)
                            updates_done += 1
            else:
                with torch.no_grad():
                    h2_ctx, _, _ = net.block2(
                        h1[:, lo_ctx:t1].float(), alibi_ctx, active_rank=0, use_slow_gate=False
                    )
                    h2_c = h2_ctx[:, t0 - lo_ctx :]
                    dx_c, _ = net.wm_head(h2_c)
                    dx_hat_buf[:, t0:t1] = dx_c.detach()
                    pre_diag_c = _compute_ungated_chunk_diag(t0, t1)
                    dec = net.head(
                        h2_c,
                        basis_c,
                        tc_c,
                        dx_obs=dx_obs_t[:, t0:t1, :].float(),
                        valid_obs=valid_obs_t[:, t0:t1, :].float(),
                        dx_hat_delayed=_align_window_gpu(dx_hat_buf, t0, t1, horizon_ms, stride, d_steps).float(),
                        precomputed_res_diag=pre_diag_c,
                        use_slow_head=False,
                        use_wm_residual=True,
                    )
                    pred_chunks.append(dec["total_logit"][0].detach().clamp(-clip_v, clip_v))

            t0 = t1
            chunk_idx += 1

        delta_l2 = _param_delta_l2(params, snapshot)
    finally:
        with torch.no_grad():
            if params:
                torch._foreach_copy_(params, snapshot)
                for p, rg in zip(params, orig_req):
                    p.requires_grad_(rg)
                    p.grad = None
        if net.training:
            net.eval()

    reset_err = _max_param_abs_diff(params, snapshot)
    tot_np = torch.cat(pred_chunks, dim=0).detach().cpu().numpy().astype(np.float64)
    return ShotTTAResult(
        total_logit=tot_np,
        n_updates=int(updates_done),
        delta_l2_norm=float(delta_l2),
        n_params_adapted=int(n_params_adapted),
        param_scope=scope,
        reset_err=float(reset_err),
        wm_res_energy_peak=float(res_energy_peak),
    )


def score_shot_tta_arm(
    arm: str,
    model_m0: PhysTTWMModel,
    model_m1: PhysTTWMModel,
    sd: PhysV5ShotData,
    wt: WorldModelTargets | None,
    *,
    tta_cfg: TTAGauntletConfig,
    fisher_diag: Mapping[str, torch.Tensor] | None = None,
    ip_band: str | None = None,
    tau_watch: float | None = None,
    shot_seed: int = 137,
) -> ShotTTAResult:
    """Unified strictly causal dispatcher for all 8 Part-1 TTA arms."""
    if arm not in TTA_ARM_SPECS:
        raise ValueError(f"Unknown arm={arm!r}; supported: {CANONICAL_ARMS}")

    if arm == "M0_frozen":
        b2_params = WorldModelIntraTTT.select_ttt_params(model_m0.net)
        snap = [p.detach().clone() for p in b2_params]
        ro = model_m0.score_shot(sd, wm_targets=wt, ip_band=ip_band, tau_watch=tau_watch, return_attn=False)
        return ShotTTAResult(
            total_logit=np.asarray(ro.total_logit, dtype=np.float64),
            n_updates=0,
            delta_l2_norm=0.0,
            n_params_adapted=0,
            param_scope="none",
            reset_err=_max_param_abs_diff(b2_params, snap),
        )

    if arm == "PhysTT_WM_M1":
        b2_params = WorldModelIntraTTT.select_ttt_params(model_m1.net)
        snap = [p.detach().clone() for p in b2_params]
        ro = model_m1.score_shot(sd, wm_targets=wt, ip_band=ip_band, tau_watch=tau_watch, return_attn=False)
        ft = ro.fast_state_trace or {}
        return ShotTTAResult(
            total_logit=np.asarray(ro.total_logit, dtype=np.float64),
            n_updates=int(ft.get("wm_ttt_n_steps", 0) or 0),
            delta_l2_norm=float(ft.get("wm_ttt_delta_l2_norm", 0.0) or 0.0),
            n_params_adapted=sum(p.numel() for p in b2_params),
            param_scope="block2",
            reset_err=_max_param_abs_diff(b2_params, snap),
            wm_res_energy_peak=float(ft.get("wm_residual_energy_peak", 0.0) or 0.0),
        )

    if arm in ("Tent_ICLR21", "SAR_ICLR23", "EATA_ICML22"):
        return _run_entropy_family_shot(model_m0, sd, arm=arm, tta_cfg=tta_cfg, fisher_diag=fisher_diag)

    if arm == "CoTTA_CVPR22":
        return _run_cotta_shot(model_m0, sd, tta_cfg=tta_cfg, shot_seed=shot_seed)

    if arm in ("Naive_WM_TTT", "WM_TTT_NoGate"):
        return _run_unconstrained_wm_shot(model_m0, sd, wt, arm=arm, tta_cfg=tta_cfg)

    raise AssertionError(f"Unhandled arm: {arm}")


# ---------------------------------------------------------------------------
# Section C: Real EAST `S2_ext2593` Zero-Label TTA Gauntlet Evaluation
# ---------------------------------------------------------------------------


def compute_precursor_absorption_metrics(
    arm_logits_by_shot: Mapping[int, np.ndarray],
    m0_logits_by_shot: Mapping[int, np.ndarray],
    times_by_shot: Mapping[int, np.ndarray],
    outcomes_by_shot: Mapping[int, ShotOutcome],
    *,
    deadline_ms: float = 30.0,
    precursor_window_ms: float = 150.0,
) -> dict[str, Any]:
    """Quantify direct Precursor Absorption relative to `M0_frozen` on disruptive shots."""
    win_drops: list[float] = []
    peak_drops: list[float] = []
    n_peak_reduced = 0
    n_env2_peak_reduced = 0
    n_disrupt_eligible = 0
    normal_mean_deltas: list[float] = []

    prec_sec = float(precursor_window_ms) * 1e-3

    for sid, out in outcomes_by_shot.items():
        z_arm = arm_logits_by_shot.get(sid)
        z_m0 = m0_logits_by_shot.get(sid)
        t_grid = times_by_shot.get(sid)
        if z_arm is None or z_m0 is None or t_grid is None or len(t_grid) == 0:
            continue
        if not out.is_disrupt:
            normal_mean_deltas.append(float(np.mean(z_arm - z_m0)))
            continue
        if out.down_time is None:
            continue
        down_t = float(out.down_time)
        elig = eligible_mask(t_grid, down_t, deadline_ms=deadline_ms)
        if not np.any(elig):
            continue
        n_disrupt_eligible += 1

        # (a) Mean logit drop in final `[t_D - 150ms, t_D - 30ms]` timely precursor window
        prec_mask = elig & (t_grid >= (down_t - prec_sec))
        if np.any(prec_mask):
            drop_mean = float(np.mean(z_m0[prec_mask] - z_arm[prec_mask]))
            win_drops.append(drop_mean)

        # (b) Timely peak reduction vs M0_frozen
        p_m0 = float(np.max(z_m0[elig]))
        p_arm = float(np.max(z_arm[elig]))
        peak_drops.append(p_m0 - p_arm)
        if p_arm < p_m0 - 1e-9:
            n_peak_reduced += 1

        env_m0 = float(np.max(_two_step_envelope(z_m0)[elig]))
        env_arm = float(np.max(_two_step_envelope(z_arm)[elig]))
        if env_arm < env_m0 - 1e-9:
            n_env2_peak_reduced += 1

    return {
        "precursor_window_ms": [float(precursor_window_ms), float(deadline_ms)],
        "precursor_window_n_shots": len(win_drops),
        "precursor_window_logit_drop_mean": float(np.mean(win_drops)) if win_drops else 0.0,
        "precursor_window_logit_drop_median": float(np.median(win_drops)) if win_drops else 0.0,
        "precursor_window_delta_logit_mean": float(-np.mean(win_drops)) if win_drops else 0.0,
        "disrupt_eligible_n_shots": int(n_disrupt_eligible),
        "frac_disrupt_timely_peak_reduced": (
            float(n_peak_reduced) / float(n_disrupt_eligible) if n_disrupt_eligible > 0 else 0.0
        ),
        "frac_disrupt_env2_timely_peak_reduced": (
            float(n_env2_peak_reduced) / float(n_disrupt_eligible) if n_disrupt_eligible > 0 else 0.0
        ),
        "mean_timely_peak_drop_disrupt": float(np.mean(peak_drops)) if peak_drops else 0.0,
        "normal_shots_mean_delta_logit": float(np.mean(normal_mean_deltas)) if normal_mean_deltas else 0.0,
        "precursor_contrast_drop_mean": (
            (float(np.mean(win_drops)) if win_drops else 0.0)
            + (float(np.mean(normal_mean_deltas)) if normal_mean_deltas else 0.0)
        ),
    }


def _evaluate_arm_stream_east(
    arm: str,
    shot_ids: Sequence[int],
    *,
    model_m0: PhysTTWMModel,
    model_m1: PhysTTWMModel,
    provider: WMDataProvider,
    source_scales: Any,
    east_spec: Any,
    audit_meta: dict[int, dict[str, Any]],
    tta_cfg: TTAGauntletConfig,
    fisher_diag: Mapping[str, torch.Tensor] | None,
    m0_ref_logits: dict[int, np.ndarray] | None,
    progress_every: int = 250,
) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    """Run one zero-label TTA arm chronologically across EAST shots with exact `T6_smooth_oof_logit_pid`."""
    scfg = PhysTTWMStudyConfig.for_mode(
        "M0_frozen" if arm != "PhysTT_WM_M1" else "M1_intra_wm_ttt_only",
        horizon_ms=int(tta_cfg.horizon_ms),
        stride=int(tta_cfg.stride),
        run_name=f"TTA_Gauntlet_{arm}",
        seed=int(tta_cfg.seed),
    )
    tcfg = scfg.to_threshold_config()
    ref_model = model_m1 if arm == "PhysTT_WM_M1" else model_m0
    policy = make_threshold_policy(
        scfg.policy_name,
        tcfg,
        source_peaks=np.asarray(ref_model.source_normal_peaks_, dtype=np.float64),
        source_normal_mean=float(ref_model.source_normal_mean_),
        source_normal_std=float(ref_model.source_normal_std_),
        device_spec=east_spec,
    )
    policy_accepts_vde_gamma = "vde_gamma" in inspect.signature(policy.score_shot).parameters
    policy_reveal_accepts_vde_gamma = "vde_gamma" in inspect.signature(policy.reveal_and_update).parameters

    fp_before_m0 = model_m0.frozen_backbone_fingerprint()
    fp_before_m1 = model_m1.frozen_backbone_fingerprint()

    scored_records: list[dict[str, Any]] = []
    arm_logits: dict[int, np.ndarray] = {}
    times_by_shot: dict[int, np.ndarray] = {}
    outcomes_by_shot: dict[int, ShotOutcome] = {}
    updates_list: list[int] = []
    dw_list: list[float] = []
    max_reset_err = 0.0
    n_params_adapted = 0
    param_scope = resolve_param_scope(arm, tta_cfg.tent_scope)

    t_start_wall = time.perf_counter()
    for rank, sid in enumerate(shot_ids, 1):
        sid_i = int(sid)
        sd = provider.get_phys65(
            "EAST", sid_i, stride=int(tta_cfg.stride), source_scales=source_scales, device_spec=east_spec
        )
        wt = provider.get_wm_targets("EAST", sid_i, horizon_ms=int(tta_cfg.horizon_ms), stride=int(tta_cfg.stride))
        t_grid = sd.times_grid
        band_for_lock = sd.ip_band if tcfg.use_regime_bands else "unknown"
        lock_info = policy.lock(rank, ip_band=band_for_lock)
        tau_watch = float(lock_info.get("tau_watch", 0.0))
        tau_warn = float(lock_info.get("tau_warn", lock_info.get("line", 0.0)))

        res = score_shot_tta_arm(
            arm,
            model_m0,
            model_m1,
            sd,
            wt,
            tta_cfg=tta_cfg,
            fisher_diag=fisher_diag,
            ip_band=band_for_lock,
            tau_watch=tau_watch,
            shot_seed=int(tta_cfg.seed) + sid_i,
        )
        max_reset_err = max(max_reset_err, float(res.reset_err))
        n_params_adapted = int(res.n_params_adapted)
        param_scope = str(res.param_scope)
        updates_list.append(int(res.n_updates))
        dw_list.append(float(res.delta_l2_norm))
        arm_logits[sid_i] = res.total_logit
        times_by_shot[sid_i] = t_grid

        start_time = float(t_grid[0]) if len(t_grid) > 0 else None
        score_kwargs: dict[str, Any] = {
            "vde_power": sd.vde_power,
            "coherence": sd.coherence,
            "ip_band": band_for_lock,
            "start_time": start_time,
        }
        if policy_accepts_vde_gamma:
            score_kwargs["vde_gamma"] = getattr(sd, "vde_gamma", None)
        tres = policy.score_shot(res.total_logit, t_grid, **score_kwargs)
        diag = dict(policy.last_diagnostics)
        margin_series = np.asarray(policy.last_margin_series, dtype=np.float64)
        comp_margin = np.asarray(diag["composite_margin"], dtype=np.float64) if "composite_margin" in diag else None

        alarm_time = tres.alarm_time
        alarm_idx = tres.alarm_idx
        peak_margin = float(tres.peak_margin)

        # Reveal authoritative outcome AFTER alarm issuance
        out = provider.get_outcome("EAST", sid_i)
        outcomes_by_shot[sid_i] = out
        down_time = out.down_time if out.is_disrupt else None
        kind, lead_ms = classify_alarm(
            alarm_time, down_time, deadline_ms=tta_cfg.deadline_ms, near_upper_ms=tta_cfg.near_upper_ms
        )

        if len(t_grid) > 0:
            elig = eligible_mask(t_grid, down_time, deadline_ms=tta_cfg.deadline_ms)
            if np.any(elig):
                q_s = causal_ewma_1d(t_grid, res.total_logit, tcfg.ewma_tau_ms)
                env2 = _two_step_envelope(q_s)
                timely_peak = float(np.max(env2[elig]))
                if len(margin_series) == len(t_grid):
                    margin_peak = float(np.max(margin_series[elig]))
                else:
                    margin_peak = float(timely_peak - tau_warn) if math.isfinite(tau_warn) else SENTINEL_SCORE
                comp_peak = (
                    float(np.max(comp_margin[elig]))
                    if (comp_margin is not None and len(comp_margin) == len(t_grid))
                    else timely_peak
                )
            else:
                timely_peak = margin_peak = comp_peak = SENTINEL_SCORE
        else:
            timely_peak = margin_peak = comp_peak = SENTINEL_SCORE

        # Strictly post-reveal threshold PID update (zero model weight evolution!)
        if len(t_grid) > 0 and math.isfinite(peak_margin) and peak_margin > SENTINEL_SCORE + 1.0:
            rev_kwargs: dict[str, Any] = {
                "is_disrupt": out.is_disrupt,
                "peak_margin": peak_margin,
                "triggered": (alarm_time is not None),
                "ip_band": sd.ip_band,
                "rank": rank,
                "shot_id": sid_i,
                "times": t_grid if not out.is_disrupt else None,
                "scores": res.total_logit if not out.is_disrupt else None,
                "X": sd.X if not out.is_disrupt else None,
                "vde_power": sd.vde_power if not out.is_disrupt else None,
                "coherence": sd.coherence if not out.is_disrupt else None,
                "alarm_idx": alarm_idx,
                "model_version": 0,
            }
            if policy_reveal_accepts_vde_gamma:
                rev_kwargs["vde_gamma"] = getattr(sd, "vde_gamma", None) if not out.is_disrupt else None
            policy.reveal_and_update(**rev_kwargs)
        else:
            policy.reveal_and_update(
                is_disrupt=True, peak_margin=0.0, triggered=False, ip_band=sd.ip_band, rank=rank
            )

        scored_records.append(
            {
                "rank": int(rank),
                "shot": sid_i,
                "is_warmup": False,
                "is_disrupt": bool(out.is_disrupt),
                "down_time": None if down_time is None else float(down_time),
                "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
                "alarm_time": None if alarm_time is None else float(alarm_time),
                "threshold": float(tau_warn) if math.isfinite(tau_warn) else None,
                "outcome_kind": str(kind),
                "lead_ms": None if lead_ms is None else float(lead_ms),
                "timely_peak": float(timely_peak) if math.isfinite(timely_peak) else SENTINEL_SCORE,
                "margin_peak": float(margin_peak) if math.isfinite(margin_peak) else SENTINEL_SCORE,
                "composite_timely_peak": float(comp_peak) if math.isfinite(comp_peak) else SENTINEL_SCORE,
                "trigger_branch": str(diag.get("trigger_branch", "none")),
                "era": get_east_era(sid_i),
            }
        )

        if progress_every > 0 and (rank % progress_every == 0 or rank == len(shot_ids)):
            el = time.perf_counter() - t_start_wall
            print(
                f"  [{arm:14s}] {rank:4d}/{len(shot_ids)} ({el:5.1f}s) "
                f"upd={np.mean(updates_list):.1f}/sh dW={np.mean(dw_list):.4f} reset={max_reset_err:.1e}",
                flush=True,
            )

    wall_sec = time.perf_counter() - t_start_wall
    fp_ok = (
        model_m0.frozen_backbone_fingerprint() == fp_before_m0
        and model_m1.frozen_backbone_fingerprint() == fp_before_m1
    )
    if not fp_ok or max_reset_err > 0.0:
        raise RuntimeError(
            f"Shot-end parameter hygiene violated for arm={arm}: fp_ok={fp_ok}, max_reset_err={max_reset_err}"
        )

    metrics = evaluate_stream_sota(
        scored_records,
        deadline_ms=tta_cfg.deadline_ms,
        near_upper_ms=tta_cfg.near_upper_ms,
        audit_meta=audit_meta,
        rolling_window=100,
    )
    cold50 = compute_shots_1_50(
        scored_records, deadline_ms=tta_cfg.deadline_ms, near_upper_ms=tta_cfg.near_upper_ms
    )
    e1_sub = ((metrics.get("subgroups") or {}).get("by_era") or {}).get("E1") or {}
    taf = metrics.get("tpr_at_fpr") or {}
    op_tpr = metrics.get("operational_tpr")
    fpr = metrics.get("fpr")
    tss = (float(op_tpr) - float(fpr)) if (op_tpr is not None and fpr is not None) else None

    ref_logits = arm_logits if m0_ref_logits is None else m0_ref_logits
    pa_metrics = compute_precursor_absorption_metrics(
        arm_logits,
        ref_logits,
        times_by_shot,
        outcomes_by_shot,
        deadline_ms=tta_cfg.deadline_ms,
        precursor_window_ms=150.0,
    )

    arm_summary = {
        "arm": arm,
        "spec": asdict(TTA_ARM_SPECS[arm]),
        "n_shots": len(shot_ids),
        "D": int(metrics["D"]),
        "N": int(metrics["N"]),
        "op_tpr": op_tpr,
        "fpr": fpr,
        "tss": tss,
        "auroc": metrics.get("timely_auroc"),
        "pauc10": metrics.get("pauc10_shen"),
        "tpr_at_5_fpr": (taf.get("5%") or {}).get("tpr"),
        "tpr_at_10_fpr": (taf.get("10%") or {}).get("tpr"),
        "tpr_at_15_fpr": (taf.get("15%") or {}).get("tpr"),
        "med_lead_ms": metrics.get("median_lead_ms"),
        "cold50_optpr": cold50.get("operational_tpr"),
        "cold50_fpr": cold50.get("fpr"),
        "cold50_auroc": cold50.get("timely_auroc"),
        "era_e1_optpr": e1_sub.get("operational_tpr"),
        "era_e1_fpr": e1_sub.get("fpr"),
        "era_e1_D": e1_sub.get("D"),
        "era_e1_N": e1_sub.get("N"),
        "precursor_absorption": pa_metrics,
        "param_scope": param_scope,
        "param_count_adapted": int(n_params_adapted),
        "mean_updates_per_shot": float(np.mean(updates_list)) if updates_list else 0.0,
        "mean_dW_l2": float(np.mean(dw_list)) if dw_list else 0.0,
        "max_reset_err": float(max_reset_err),
        "frozen_backbone_immutable": bool(fp_ok),
        "wall_time_sec": float(wall_sec),
    }
    return arm_summary, arm_logits


def run_east_tta_gauntlet(
    *,
    arms: Sequence[str] = CANONICAL_ARMS,
    tta_cfg: TTAGauntletConfig | None = None,
    max_shots: int | None = None,
    device: str = "auto",
    out_dir: Path = DEFAULT_OUT_DIR,
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    progress_every: int = 250,
) -> dict[str, Any]:
    """Run Part 1: Real EAST `S2_ext2593` zero-label TTA gauntlet and write JSON report."""
    cfg = tta_cfg if tta_cfg is not None else TTAGauntletConfig()
    arm_list = [str(a) for a in arms]
    for a in arm_list:
        if a not in TTA_ARM_SPECS:
            raise ValueError(f"Unknown arm={a!r}; supported: {CANONICAL_ARMS}")

    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else str(device)
    torch_dev = torch.device(dev_str)
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))

    print(
        f"\n=== Part 1: EAST S2_ext2593 Zero-Label TTA Gauntlet "
        f"(arms={len(arm_list)}, tent_scope={cfg.tent_scope}, device={dev_str}, max_shots={max_shots}) ===",
        flush=True,
    )

    provider = WMDataProvider(use_cache_only=True)
    scales = provider.get_source_scales(stride=int(cfg.stride), source_device="J-TEXT")
    jt_spec = get_tokamak_spec("J-TEXT")
    east_spec = get_tokamak_spec("EAST")
    audit_meta = provider.get_east_audit_table()
    sids_all = [int(s) for s in load_east_splits()["S2_ext2593"]]
    shot_ids = sids_all[: int(max_shots)] if max_shots is not None else sids_all

    base_model = PhysTTWMModel.load(Path(ckpt_path), device_spec=jt_spec)
    ov = {"horizon_ms": int(cfg.horizon_ms), "stride": int(cfg.stride), "seed": int(cfg.seed)}
    model_m0 = base_model.clone_fresh_for_stream(
        ablation_mode="M0_frozen", device_spec=east_spec, config_overrides=ov
    )
    model_m1 = base_model.clone_fresh_for_stream(
        ablation_mode="M1_intra_wm_ttt_only", device_spec=east_spec, config_overrides=ov
    )
    model_m0.device = torch_dev
    model_m0.net.to(torch_dev)
    model_m1.device = torch_dev
    model_m1.net.to(torch_dev)

    # Precompute source-domain diagonal Fisher for EATA_ICML22 strictly on J-TEXT shots (0 EAST data!)
    fisher_diag: dict[str, torch.Tensor] | None = None
    if "EATA_ICML22" in arm_list:
        jt_sids = [int(s) for s in load_jtext_splits()["val"][: int(cfg.eata_fisher_source_shots)]]
        jt_shots = [
            provider.get_phys65("J-TEXT", s, stride=int(cfg.stride), source_scales=scales, device_spec=jt_spec)
            for s in jt_sids
        ]
        t_f0 = time.perf_counter()
        fisher_diag = compute_source_fisher_diagonal(
            model_m0, jt_shots, scope=resolve_param_scope("EATA_ICML22", cfg.tent_scope)
        )
        print(
            f"  [EATA Source Fisher] Computed on {len(jt_shots)} J-TEXT val shots "
            f"(scope={cfg.tent_scope}) in {time.perf_counter() - t_f0:.2f}s",
            flush=True,
        )

    # Ensure M0_frozen reference logits are available for Direct Precursor Absorption Metrics
    m0_ref_logits: dict[int, np.ndarray] | None = None
    results_by_arm: dict[str, dict[str, Any]] = {}

    if "M0_frozen" not in arm_list:
        print("  [Reference] Computing M0_frozen logits for Direct Precursor Absorption baseline...", flush=True)
        _, m0_ref_logits = _evaluate_arm_stream_east(
            "M0_frozen",
            shot_ids,
            model_m0=model_m0,
            model_m1=model_m1,
            provider=provider,
            source_scales=scales,
            east_spec=east_spec,
            audit_meta=audit_meta,
            tta_cfg=cfg,
            fisher_diag=None,
            m0_ref_logits=None,
            progress_every=0,
        )

    ordered_arms = (["M0_frozen"] + [a for a in arm_list if a != "M0_frozen"]) if "M0_frozen" in arm_list else arm_list
    for arm in ordered_arms:
        summary, logits_map = _evaluate_arm_stream_east(
            arm,
            shot_ids,
            model_m0=model_m0,
            model_m1=model_m1,
            provider=provider,
            source_scales=scales,
            east_spec=east_spec,
            audit_meta=audit_meta,
            tta_cfg=cfg,
            fisher_diag=fisher_diag if arm == "EATA_ICML22" else None,
            m0_ref_logits=m0_ref_logits,
            progress_every=progress_every,
        )
        if arm == "M0_frozen":
            m0_ref_logits = logits_map
        results_by_arm[arm] = summary

    # Preserve requested display order
    ordered_results = {a: results_by_arm[a] for a in arm_list}
    payload = {
        "benchmark": "EAST_S2_ext2593_ZeroLabel_TTA_Gauntlet",
        "checkpoint_path": str(ckpt_path),
        "frozen_backbone_fingerprint": model_m0.frozen_backbone_fingerprint(),
        "policy": "T6_smooth_oof_logit_pid",
        "alpha_target": 0.158,
        "alpha_ceiling": 0.182,
        "deadline_ms": float(cfg.deadline_ms),
        "n_shots": len(shot_ids),
        "device": dev_str,
        "config": asdict(cfg),
        "arms": ordered_results,
    }
    out_path = Path(out_dir) / "tta_gauntlet_s2.json"
    digest = save_json(out_path, payload)
    payload["output_path"] = str(out_path)
    payload["output_sha256"] = digest

    print("\n--- EAST S2 Zero-Label TTA Gauntlet Summary ---")
    header = (
        f"{'Arm':15s} | {'Params':7s} | {'OpTPR':6s} | {'FPR':6s} | {'TSS':6s} | {'AUROC':6s} | "
        f"{'pAUC10':6s} | {'@5%FPR':6s} | {'PrecDrop':8s} | {'FracRed':7s} | {'Upd/sh':6s} | {'dW_L2':6s} | {'Reset':5s}"
    )
    print(header)
    print("-" * len(header))
    for a in arm_list:
        r = ordered_results[a]
        pa = r["precursor_absorption"]

        def _p(v: float | None) -> str:
            return "  n/a " if v is None else f"{100.0 * float(v):5.2f}%"

        def _f(v: float | None) -> str:
            return "  n/a " if v is None else f"{float(v):6.4f}"

        print(
            f"{a:15s} | {int(r['param_count_adapted']):7d} | {_p(r['op_tpr'])} | {_p(r['fpr'])} | "
            f"{_f(r['tss'])} | {_f(r['auroc'])} | {_f(r['pauc10'])} | {_p(r['tpr_at_5_fpr'])} | "
            f"{float(pa['precursor_window_logit_drop_mean']):+8.3f} | "
            f"{100.0 * float(pa['frac_disrupt_timely_peak_reduced']):6.1f}% | "
            f"{float(r['mean_updates_per_shot']):6.1f} | {float(r['mean_dW_l2']):6.4f} | "
            f"{float(r['max_reset_err']):5.1e}"
        )
    print(f"Saved -> {out_path} (sha256={digest[:12]})\n", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Section D: Part 2 — Controllable Stochastic Fold-Bifurcation Benchmark
# ---------------------------------------------------------------------------


@dataclass
class BifurcationTrajectory:
    """One simulated stochastic saddle-node trajectory with causal forward-dynamics targets."""

    obs: np.ndarray          # (T, C=6) float32 observed sensor stream
    dx_obs: np.ndarray       # (T, C=6) float32 causal delayed increment S[t] - S[t-H]
    valid_obs: np.ndarray    # (T, C=6) float32
    dx_fut: np.ndarray       # (T, C=6) float32 training target S[t+H] - S[t]
    valid_fut: np.ndarray    # (T, C=6) float32
    is_tipping: bool
    onset_step: int | None
    tip_step: int | None
    horizon_steps: int


@dataclass
class BifurcationBenchmarkConfig:
    """Configuration for the controllable fold-bifurcation Precursor Absorption study."""

    n_channels: int = 6
    n_steps: int = 160
    horizon_steps: int = 2
    deadline_steps: int = 6
    dt_step: float = 0.12
    n_substeps: int = 12
    sigma_noise: float = 0.22
    obs_noise_std: float = 0.22
    x_tip_threshold: float = -0.35

    # Compact causal Transformer
    d_model: int = 48
    n_heads: int = 4
    source_train_traj: int = 320
    source_val_traj: int = 100
    train_epochs: int = 18
    train_batch_size: int = 32
    train_lr: float = 2.5e-3
    lambda_world: float = 0.35

    # Streaming TTA
    chunk_steps: int = 12
    tent_lr: float = 2.5e-2
    naive_wm_lr: float = 2.0e-2
    naive_ent_weight: float = 0.45
    quiet_wm_lr: float = 1.2e-2
    quiet_logit_gate: float = -0.30
    quiet_energy_jump: float = 1.65
    quiet_warmup_chunks: int = 2
    wm_res_gain: float = 1.10

    # Phase diagram grid
    n_eval_traj_per_cell: int = 400
    drift_grid: tuple[float, ...] = (0.4, 0.8, 1.2)
    precursor_len_grid: tuple[int, ...] = (15, 30, 50)
    seed: int = 137


def _rolling_var_ar1_causal(x: np.ndarray, window: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling variance and lag-1 autocorrelation (critical slowing-down indicators)."""
    n = len(x)
    r_var = np.zeros(n, dtype=np.float64)
    r_ar1 = np.zeros(n, dtype=np.float64)
    for t in range(n):
        lo = max(0, t - window + 1)
        seg = x[lo : t + 1]
        if len(seg) < 3:
            r_var[t] = 0.02
            r_ar1[t] = 0.50
            continue
        v = float(np.var(seg))
        r_var[t] = v
        a = seg[:-1] - np.mean(seg[:-1])
        b = seg[1:] - np.mean(seg[1:])
        den = math.sqrt(float(np.sum(a * a) * np.sum(b * b))) + 1e-8
        r_ar1[t] = float(np.clip(np.sum(a * b) / den, -0.99, 0.99))
    return r_var, r_ar1


def simulate_fold_bifurcation_dataset(
    n_traj: int,
    *,
    drift_magnitude: float,
    precursor_len: int,
    cfg: BifurcationBenchmarkConfig,
    seed: int,
) -> list[BifurcationTrajectory]:
    """Generate balanced `(n_traj//2 tipping, n_traj//2 safe)` trajectories from `dx/dt = mu(t) - x^2 + sigma*xi(t)`."""
    rng = np.random.default_rng(int(seed))
    n_tip = n_traj // 2
    n_safe = n_traj - n_tip
    labels = [True] * n_tip + [False] * n_safe
    rng.shuffle(labels)

    dt_sub = float(cfg.dt_step) / float(cfg.n_substeps)
    sqrt_dt = math.sqrt(dt_sub)
    sigma = float(cfg.sigma_noise)
    h_st = int(cfg.horizon_steps)

    # Fixed cross-domain sensor gain/offset shift directions (target Tokamak calibration offset)
    alpha_gain = np.array([0.38, 0.25, 0.45, 0.30, -0.32, 0.40], dtype=np.float64)
    beta_off = np.array([-0.55, 0.20, 0.45, 0.35, 0.50, -0.45], dtype=np.float64)

    trajs: list[BifurcationTrajectory] = []
    for is_tip in labels:
        accepted = False
        for _attempt in range(32):
            T = int(cfg.n_steps)
            mu0 = float(rng.uniform(0.95, 1.30))
            x = math.sqrt(mu0) + float(rng.normal(0.0, 0.05))
            y = 0.0

            if is_tip:
                p_len = max(8, min(int(precursor_len), T - 40))
                hi_onset = max(25, T - p_len - 18)
                lo_onset = max(24, min(hi_onset - 1, T - p_len - 34))
                onset = int(rng.integers(lo_onset, max(lo_onset + 1, hi_onset)))
            else:
                p_len = 0
                onset = T + 100

            x_hist = np.empty(T, dtype=np.float64)
            y_hist = np.empty(T, dtype=np.float64)
            mu_ou = 0.0
            tip_step: int | None = None

            for t in range(T):
                if is_tip and t >= onset:
                    frac = float(t - onset) / float(max(1, p_len))
                    mu_t = max(-1.20, mu0 * (1.0 - frac))
                else:
                    mu_ou = 0.92 * mu_ou + float(rng.normal(0.0, 0.03))
                    mu_t = max(0.75, mu0 + mu_ou)

                x_eq = math.sqrt(max(mu_t, 0.0))
                for _ in range(int(cfg.n_substeps)):
                    dx = (mu_t - x * x) * dt_sub + sigma * sqrt_dt * float(rng.normal())
                    dy = (-2.0 * y + 0.85 * (x - x_eq)) * dt_sub + 0.45 * sigma * sqrt_dt * float(rng.normal())
                    x = float(np.clip(x + dx, -3.0, 3.0))
                    y = float(np.clip(y + dy, -3.0, 3.0))

                x_hist[t] = x
                y_hist[t] = y
                if x <= float(cfg.x_tip_threshold):
                    tip_step = t
                    break

            if is_tip:
                if tip_step is None or tip_step < onset + max(5, int(cfg.deadline_steps) + 2):
                    continue
                L = tip_step + 1
                x_seq = x_hist[:L]
                y_seq = y_hist[:L]
            else:
                if tip_step is not None:
                    continue
                L = T
                x_seq = x_hist
                y_seq = y_hist

            # Construct 6 physical diagnostic channels (strictly causal)
            vel = np.zeros(L, dtype=np.float64)
            vel[1:] = (x_seq[1:] - x_seq[:-1]) / float(cfg.dt_step)
            r_var, r_ar1 = _rolling_var_ar1_causal(x_seq, window=12)
            raw_s = np.stack([x_seq, vel, r_var * 8.0, r_ar1, y_seq, x_seq * x_seq], axis=1)

            # Apply cross-domain sensor gain/offset drift + per-trajectory calibration drift
            d_mag = float(drift_magnitude)
            shot_gain_jit = rng.normal(0.0, 0.22 * d_mag, size=(1, 6)) if d_mag > 0.0 else 0.0
            shot_off_jit = rng.normal(0.0, 0.45 * d_mag, size=(1, 6)) if d_mag > 0.0 else 0.0
            gain = 1.0 + d_mag * alpha_gain[None, :] + shot_gain_jit
            offset = d_mag * beta_off[None, :] + shot_off_jit
            obs = (
                raw_s * gain + offset + rng.normal(0.0, float(cfg.obs_noise_std), size=raw_s.shape)
            ).astype(np.float32)

            dx_obs = np.zeros_like(obs)
            valid_obs = np.zeros_like(obs)
            if L > h_st:
                dx_obs[h_st:] = obs[h_st:] - obs[:-h_st]
                valid_obs[h_st:] = 1.0

            dx_fut = np.zeros_like(obs)
            valid_fut = np.zeros_like(obs)
            if L > h_st:
                dx_fut[:-h_st] = obs[h_st:] - obs[:-h_st]
                valid_fut[:-h_st] = 1.0

            trajs.append(
                BifurcationTrajectory(
                    obs=obs,
                    dx_obs=dx_obs,
                    valid_obs=valid_obs,
                    dx_fut=dx_fut,
                    valid_fut=valid_fut,
                    is_tipping=bool(is_tip),
                    onset_step=int(onset) if is_tip else None,
                    tip_step=int(tip_step) if is_tip else None,
                    horizon_steps=h_st,
                )
            )
            accepted = True
            break
        if not accepted:
            raise RuntimeError(
                f"Failed to simulate trajectory (is_tip={is_tip}, n_steps={cfg.n_steps}, precursor_len={precursor_len})"
            )
    return trajs


class _CausalTransformerBlock(nn.Module):
    """Compact strictly causal Pre-Norm Transformer block (`RMSNorm` + causal MHA + GELU FFN)."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.norm2 = RMSNorm(d_model)
        self.ff1 = nn.Linear(d_model, 2 * d_model)
        self.ff2 = nn.Linear(2 * d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = int(x.shape[1])
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=x.dtype), diagonal=1
        )
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ff2(F.gelu(self.ff1(self.norm2(x))))
        return x


class BifurcationWMTransformer(nn.Module):
    """Compact causal Transformer with shared Block-2 + forward-dynamics head + hazard head."""

    def __init__(self, cfg: BifurcationBenchmarkConfig) -> None:
        super().__init__()
        c_in = int(cfg.n_channels)
        d = int(cfg.d_model)
        self.cfg = cfg
        self.in_proj = nn.Linear(c_in, d)
        self.block1 = _CausalTransformerBlock(d, int(cfg.n_heads))
        self.block2 = _CausalTransformerBlock(d, int(cfg.n_heads))
        self.final_norm = RMSNorm(d)
        self.wm_head = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, 2 * c_in),
        )
        self.hazard_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )
        self.register_buffer("wm_scale_quiet", torch.ones(c_in, dtype=torch.float32))
        self.register_buffer("wm_u_quiet_mean", torch.zeros(c_in, dtype=torch.float32))
        self.register_buffer("wm_energy_quiet_ref", torch.tensor(0.35, dtype=torch.float32))
        self.register_buffer("quiet_logit_ref", torch.tensor(-2.0, dtype=torch.float32))

    def encode_block1(self, x: torch.Tensor) -> torch.Tensor:
        return self.block1(self.in_proj(x))

    def forward_from_h1(self, h1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h2 = self.block2(h1)
        hn = self.final_norm(h2)
        wm_out = self.wm_head(hn)
        c = int(self.cfg.n_channels)
        dx_hat = 6.0 * torch.tanh(wm_out[..., :c] / 6.0)
        log_var = 4.0 * torch.tanh(wm_out[..., c:] / 4.0)
        hazard_logit = self.hazard_head(hn).squeeze(-1)
        return hazard_logit, dx_hat, log_var

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward_from_h1(self.encode_block1(x))


def _train_bifurcation_source_model(
    cfg: BifurcationBenchmarkConfig,
    device: torch.device,
) -> tuple[BifurcationWMTransformer, float]:
    """Train source-domain `BifurcationWMTransformer` (drift=0) and calibrate source-only `tau_op`."""
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))

    train_trajs = simulate_fold_bifurcation_dataset(
        int(cfg.source_train_traj),
        drift_magnitude=0.0,
        precursor_len=30,
        cfg=cfg,
        seed=int(cfg.seed) + 11,
    )
    val_trajs = simulate_fold_bifurcation_dataset(
        int(cfg.source_val_traj),
        drift_magnitude=0.0,
        precursor_len=30,
        cfg=cfg,
        seed=int(cfg.seed) + 29,
    )

    model = BifurcationWMTransformer(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.train_lr), weight_decay=1e-3)
    rng = np.random.default_rng(int(cfg.seed) + 7)
    max_t = int(cfg.n_steps)
    c_in = int(cfg.n_channels)

    def _collate(batch: Sequence[BifurcationTrajectory]) -> tuple[torch.Tensor, ...]:
        bsz = len(batch)
        x_b = np.zeros((bsz, max_t, c_in), dtype=np.float32)
        y_b = np.zeros((bsz, max_t), dtype=np.float32)
        ym_b = np.zeros((bsz, max_t), dtype=np.float32)
        dxf_b = np.zeros((bsz, max_t, c_in), dtype=np.float32)
        vf_b = np.zeros((bsz, max_t, c_in), dtype=np.float32)
        for i, tr in enumerate(batch):
            L = len(tr.obs)
            x_b[i, :L] = tr.obs
            dxf_b[i, :L] = tr.dx_fut
            vf_b[i, :L] = tr.valid_fut
            ym_b[i, :L] = 1.0
            if tr.is_tipping and tr.onset_step is not None and tr.tip_step is not None:
                # Positive hazard label inside the precursor phase [onset, tip]
                y_b[i, tr.onset_step : L] = 1.0
        return (
            torch.from_numpy(x_b).to(device),
            torch.from_numpy(y_b).to(device),
            torch.from_numpy(ym_b).to(device),
            torch.from_numpy(dxf_b).to(device),
            torch.from_numpy(vf_b).to(device),
        )

    model.train()
    idx_arr = np.arange(len(train_trajs))
    bsz = max(4, int(cfg.train_batch_size))
    for _ep in range(int(cfg.train_epochs)):
        rng.shuffle(idx_arr)
        for lo in range(0, len(idx_arr), bsz):
            sub = [train_trajs[int(j)] for j in idx_arr[lo : lo + bsz]]
            xb, yb, ymb, dxf, vf = _collate(sub)
            haz, dx_hat, lv = model(xb)
            bce_raw = F.binary_cross_entropy_with_logits(haz, yb, reduction="none")
            pos_w = torch.where(yb > 0.5, 3.0, 1.0)
            loss_haz = (bce_raw * pos_w * ymb).sum() / ymb.sum().clamp_min(1.0)
            loss_wm = compute_world_model_loss(dx_hat, lv, dxf, vf, huber_delta=1.0, log_var_min=-4.0)
            loss = loss_haz + float(cfg.lambda_world) * loss_wm
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    # Calibrate quiet WM residual scale + source-only 90th-percentile safe threshold (0 target peeking!)
    model.eval()
    safe_peaks: list[float] = []
    safe_medians: list[float] = []
    quiet_abs_errs: list[np.ndarray] = []
    h_st = int(cfg.horizon_steps)
    with torch.no_grad():
        for tr in val_trajs:
            if tr.is_tipping:
                continue
            xt = torch.from_numpy(tr.obs[None, :, :]).to(device)
            haz, dx_hat, _ = model(xt)
            haz_np = haz[0].cpu().numpy()
            safe_peaks.append(float(np.max(haz_np)))
            safe_medians.append(float(np.median(haz_np)))
            dx_np = dx_hat[0].cpu().numpy()
            if len(tr.obs) > h_st:
                err = np.abs(tr.dx_obs[h_st:] - dx_np[:-h_st])
                quiet_abs_errs.append(err)

    if quiet_abs_errs:
        all_e = np.concatenate(quiet_abs_errs, axis=0)
        sc = np.maximum(np.median(all_e, axis=0) * 1.4826, 0.10).astype(np.float32)
        u_m = np.mean(np.abs(3.0 * np.tanh(all_e / (3.0 * sc[None, :]))), axis=0).astype(np.float32)
        with torch.no_grad():
            model.wm_scale_quiet.copy_(torch.from_numpy(sc).to(device))
            model.wm_u_quiet_mean.copy_(torch.from_numpy(u_m).to(device))
            exc = np.maximum(np.abs(3.0 * np.tanh(all_e / (3.0 * sc[None, :]))) - u_m[None, :], 0.0)
            e_ref = float(np.median(np.sqrt(np.mean(exc * exc, axis=1) + 1e-8)))
            model.wm_energy_quiet_ref.fill_(max(0.15, e_ref))
    if safe_medians:
        with torch.no_grad():
            model.quiet_logit_ref.fill_(float(np.median(safe_medians)))

    tau_op = float(np.quantile(safe_peaks, 0.90)) if safe_peaks else 0.0
    return model, tau_op


def _score_bifurcation_trajectory(
    model: BifurcationWMTransformer,
    tr: BifurcationTrajectory,
    method: str,
    cfg: BifurcationBenchmarkConfig,
    device: torch.device,
) -> tuple[np.ndarray, int, float, float]:
    """Strictly causal streaming scorer for one bifurcation trajectory with exact `0.0` end reset."""
    model.eval()
    L = len(tr.obs)
    h_st = int(cfg.horizon_steps)
    chunk_steps = max(4, int(cfg.chunk_steps))

    xt = torch.from_numpy(tr.obs[None, :, :]).to(device)
    dx_obs_t = torch.from_numpy(tr.dx_obs[None, :, :]).to(device)
    v_obs_t = torch.from_numpy(tr.valid_obs[None, :, :]).to(device)

    with torch.no_grad():
        h1 = model.encode_block1(xt)

    if method == "Static":
        with torch.no_grad():
            haz, _, _ = model.forward_from_h1(h1)
        return haz[0].cpu().numpy().astype(np.float64), 0, 0.0, 0.0

    if method == "Tent":
        params = [p for n, p in model.block2.named_parameters() if "norm" in n]
        lr = float(cfg.tent_lr)
    elif method == "Naive_WM_TTT":
        params = (
            list(model.block2.parameters())
            + list(model.wm_head.parameters())
            + list(model.hazard_head.parameters())
        )
        lr = float(cfg.naive_wm_lr)
    elif method == "Quiet_Gated_WM_TTT":
        params = list(model.block2.parameters())
        lr = float(cfg.quiet_wm_lr)
    else:
        raise ValueError(f"Unknown bifurcation method={method!r}")

    snap = [p.detach().clone() for p in params]
    orig_req = [bool(p.requires_grad) for p in params]
    src_sc = np.maximum(model.wm_scale_quiet.detach().cpu().numpy().astype(np.float64), 0.10)
    src_u = model.wm_u_quiet_mean.detach().cpu().numpy().astype(np.float64)
    quiet_e_ref = max(0.15, float(model.wm_energy_quiet_ref.detach().cpu().item()))
    quiet_logit_ref = float(model.quiet_logit_ref.detach().cpu().item())

    ema_abs_e = src_sc.copy()
    ema_quiet_u = src_u.copy()
    quiet_logit_ema = quiet_logit_ref
    n_quiet_obs = 0.0
    n_quiet_chunks = 0
    eb_k = 8.0

    # Precompute static hazard once for Quiet_Gated_WM_TTT trust-region bounding (mirrors WorldModelIntraTTT)
    haz_static_np: np.ndarray | None = None
    if method == "Quiet_Gated_WM_TTT":
        with torch.no_grad():
            haz_st_t, _, _ = model.forward_from_h1(h1)
            haz_static_np = haz_st_t[0].cpu().numpy().astype(np.float64)

    pred_chunks: list[np.ndarray] = []
    dx_hat_hist = np.zeros((L, int(cfg.n_channels)), dtype=np.float64)
    updates_done = 0
    delta_l2 = 0.0

    try:
        for p in params:
            p.requires_grad_(True)
            p.grad = None
        opt = torch.optim.Adam(params, lr=lr) if method == "Tent" else None

        t0 = 0
        chunk_idx = 0
        while t0 < L:
            t1 = min(L, t0 + chunk_steps)
            h1_pre = h1[:, :t1]
            with torch.enable_grad():
                haz_p, dx_p, lv_p = model.forward_from_h1(h1_pre)
                haz_c = haz_p[0, t0:t1]
                dx_c = dx_p[0, t0:t1]
                dx_hat_hist[t0:t1] = dx_c.detach().cpu().numpy()

                # Compute strictly causal quiet-normalized WM residual anomaly + baseline calibration
                haz_c_np = haz_c.detach().cpu().numpy().astype(np.float64)
                chunk_res_vals: list[float] = []
                chunk_abs_errs: list[np.ndarray] = []
                chunk_u_abs: list[np.ndarray] = []

                if method == "Quiet_Gated_WM_TTT":
                    assert haz_static_np is not None
                    denom_eb = eb_k + n_quiet_obs
                    sc_cur = np.maximum((eb_k * src_sc + n_quiet_obs * ema_abs_e) / denom_eb, 0.10)
                    mu_cur = (eb_k * src_u + n_quiet_obs * ema_quiet_u) / denom_eb

                    res_bonus = np.zeros(t1 - t0, dtype=np.float64)
                    for loc_i, tau in enumerate(range(t0, t1)):
                        if tau >= h_st:
                            err = tr.dx_obs[tau].astype(np.float64) - dx_hat_hist[tau - h_st]
                            u_abs = np.abs(3.0 * np.tanh(err / (3.0 * sc_cur)))
                            exc = np.maximum(u_abs - mu_cur, 0.0)
                            e_rms = math.sqrt(float(np.mean(exc * exc)) + 1e-8)
                            res_bonus[loc_i] = float(cfg.wm_res_gain) * max(0.0, e_rms - 1.45 * quiet_e_ref)
                            chunk_res_vals.append(e_rms)
                            chunk_abs_errs.append(np.abs(err))
                            chunk_u_abs.append(u_abs)

                    # Trust-region bounded Block-2 TTT delta + causal quiet-phase baseline alignment
                    # (aligns stationary sensor offset shift, frozen the instant precursor begins!)
                    base_c = haz_static_np[t0:t1]
                    delta_ttt = np.clip(haz_c_np - base_c, -0.35, 0.35)
                    q_calib = (
                        np.clip(quiet_logit_ref - quiet_logit_ema, -1.5, 1.5)
                        * (0.75 * n_quiet_chunks / (n_quiet_chunks + 2.0))
                        if n_quiet_chunks > 0
                        else 0.0
                    )
                    z_emit = base_c + q_calib + delta_ttt + res_bonus
                else:
                    z_emit = haz_c_np

                chunk_res_e = float(np.median(chunk_res_vals)) if chunk_res_vals else 0.0

                # Emit strictly causal hazard logit BEFORE updating weights or quiet baselines!
                pred_chunks.append(z_emit)

                if t1 < L:
                    if method == "Tent":
                        assert opt is not None
                        opt.zero_grad(set_to_none=True)
                        loss = _binary_entropy_from_logits(haz_c).mean()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        opt.step()
                        updates_done += 1

                    elif method == "Naive_WM_TTT":
                        if t1 > h_st:
                            w_lo = max(h_st, t0)
                            dx_del = dx_p[:, w_lo - h_st : t1 - h_st, :]
                            lv_del = lv_p[:, w_lo - h_st : t1 - h_st, :]
                            l_wm = compute_world_model_loss(
                                dx_del, lv_del, dx_obs_t[:, w_lo:t1, :], v_obs_t[:, w_lo:t1, :],
                                huber_delta=1.0, log_var_min=-4.0,
                            )
                            l_ent = _binary_entropy_from_logits(haz_c).mean()
                            loss = l_wm + float(cfg.naive_ent_weight) * l_ent
                            loss.backward()
                            with torch.no_grad():
                                for p in params:
                                    if p.grad is not None:
                                        p.sub_(p.grad.clamp(-1.0, 1.0), alpha=lr)
                                        p.grad = None
                            updates_done += 1

                    elif method == "Quiet_Gated_WM_TTT":
                        # Quiet-Gate mirrors WorldModelIntraTTT: calibrate stationary flat-top warmup,
                        # then freeze ALL weights and quiet baselines when hazard or WM residual jumps!
                        assert haz_static_np is not None
                        z_med_c = float(np.median(z_emit))
                        base_med_c = float(np.median(haz_static_np[t0:t1]))
                        in_warmup = (chunk_idx < int(cfg.quiet_warmup_chunks))
                        energy_ok = in_warmup or (chunk_res_e < float(cfg.quiet_energy_jump) * quiet_e_ref)
                        haz_ok = in_warmup or (z_med_c < float(cfg.quiet_logit_gate))
                        is_quiet = (t1 > h_st) and haz_ok and energy_ok
                        if is_quiet:
                            if n_quiet_chunks == 0:
                                quiet_logit_ema = base_med_c
                            else:
                                quiet_logit_ema = 0.75 * quiet_logit_ema + 0.25 * base_med_c
                            if chunk_res_vals:
                                clamped_e = min(max(chunk_res_e, 0.15), 2.5)
                                if n_quiet_chunks == 0:
                                    quiet_e_ref = clamped_e
                                else:
                                    quiet_e_ref = 0.80 * quiet_e_ref + 0.20 * min(clamped_e, quiet_e_ref * 1.25)
                                for ae, ua in zip(chunk_abs_errs, chunk_u_abs):
                                    ema_abs_e = 0.94 * ema_abs_e + 0.06 * np.maximum(ae, 0.10)
                                    ema_quiet_u = 0.94 * ema_quiet_u + 0.06 * ua
                                    n_quiet_obs = min(n_quiet_obs + 1.0, 120.0)
                            n_quiet_chunks += 1
                            w_lo = max(h_st, t0)
                            dx_del = dx_p[:, w_lo - h_st : t1 - h_st, :]
                            lv_del = lv_p[:, w_lo - h_st : t1 - h_st, :]
                            l_wm = compute_world_model_loss(
                                dx_del, lv_del, dx_obs_t[:, w_lo:t1, :], v_obs_t[:, w_lo:t1, :],
                                huber_delta=1.0, log_var_min=-4.0,
                            )
                            l_wm.backward()
                            with torch.no_grad():
                                for p, p0 in zip(params, snap):
                                    if p.grad is not None:
                                        g = (p.grad + 0.12 * (p - p0)).clamp(-1.0, 1.0)
                                        p.sub_(g, alpha=lr)
                                        p.grad = None
                            updates_done += 1
            t0 = t1
            chunk_idx += 1

        delta_l2 = _param_delta_l2(params, snap)
    finally:
        with torch.no_grad():
            torch._foreach_copy_(params, snap)
            for p, rg in zip(params, orig_req):
                p.requires_grad_(rg)
                p.grad = None
        model.eval()

    reset_err = _max_param_abs_diff(params, snap)
    return np.concatenate(pred_chunks, axis=0), int(updates_done), float(delta_l2), float(reset_err)


def run_bifurcation_benchmark(
    *,
    cfg: BifurcationBenchmarkConfig | None = None,
    device: str = "auto",
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    """Run Part 2: Controllable Fold-Bifurcation Precursor Absorption phase-diagram benchmark."""
    bcfg = cfg if cfg is not None else BifurcationBenchmarkConfig()
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else str(device)
    torch_dev = torch.device(dev_str)

    print(
        f"\n=== Part 2: Controllable Fold-Bifurcation Precursor-Absorption Benchmark "
        f"(grid={len(bcfg.drift_grid)}x{len(bcfg.precursor_len_grid)}, N={bcfg.n_eval_traj_per_cell}/cell, "
        f"device={dev_str}) ===",
        flush=True,
    )
    t_all = time.perf_counter()
    model, tau_op = _train_bifurcation_source_model(bcfg, torch_dev)
    methods = ("Static", "Tent", "Naive_WM_TTT", "Quiet_Gated_WM_TTT")
    dead_st = int(bcfg.deadline_steps)

    phase_cells: list[dict[str, Any]] = []
    agg_by_method: dict[str, dict[str, list[float]]] = {
        m: {
            "OpTPR": [],
            "FPR": [],
            "AUROC": [],
            "precursor_absorption_rate": [],
            "precursor_contrast_absorption_rate": [],
            "mean_precursor_logit_drop": [],
        }
        for m in methods
    }

    for di, d_mag in enumerate(bcfg.drift_grid):
        for pi, p_len in enumerate(bcfg.precursor_len_grid):
            cell_seed = int(bcfg.seed) + 1000 * (di + 1) + 37 * (pi + 1)
            trajs = simulate_fold_bifurcation_dataset(
                int(bcfg.n_eval_traj_per_cell),
                drift_magnitude=float(d_mag),
                precursor_len=int(p_len),
                cfg=bcfg,
                seed=cell_seed,
            )

            # Evaluate Static first as precursor reference
            scores_by_method: dict[str, list[np.ndarray]] = {m: [] for m in methods}
            upd_by_method: dict[str, list[int]] = {m: [] for m in methods}
            dw_by_method: dict[str, list[float]] = {m: [] for m in methods}
            reset_by_method: dict[str, float] = {m: 0.0 for m in methods}

            for m in methods:
                for tr in trajs:
                    z_seq, n_u, dw, r_err = _score_bifurcation_trajectory(model, tr, m, bcfg, torch_dev)
                    scores_by_method[m].append(z_seq)
                    upd_by_method[m].append(n_u)
                    dw_by_method[m].append(dw)
                    reset_by_method[m] = max(reset_by_method[m], r_err)
                if reset_by_method[m] > 0.0:
                    raise RuntimeError(f"Non-zero reset error in bifurcation {m}: {reset_by_method[m]}")

            static_scores = scores_by_method["Static"]
            cell_metrics: dict[str, dict[str, Any]] = {}
            for m in methods:
                y_true: list[int] = []
                y_peak: list[float] = []
                tp = 0
                n_tip = 0
                fp = 0
                n_safe = 0
                n_absorbed = 0
                n_contrast_absorbed = 0
                prec_drops: list[float] = []

                for tr, z_m, z_st in zip(trajs, scores_by_method[m], static_scores):
                    if tr.is_tipping:
                        assert tr.tip_step is not None and tr.onset_step is not None
                        n_tip += 1
                        elig_end = max(1, tr.tip_step - dead_st + 1)
                        pk = float(np.max(z_m[:elig_end]))
                        y_true.append(1)
                        y_peak.append(pk)
                        if pk >= tau_op:
                            tp += 1
                        # Precursor window [onset, tip - deadline]
                        p_lo = min(tr.onset_step, elig_end - 1)
                        pk_prec_st = float(np.max(z_st[p_lo:elig_end]))
                        pk_prec_m = float(np.max(z_m[p_lo:elig_end]))
                        mean_drop = float(np.mean(z_st[p_lo:elig_end] - z_m[p_lo:elig_end]))
                        prec_drops.append(mean_drop)
                        if pk_prec_m < pk_prec_st - 1e-6:
                            n_absorbed += 1
                        q_end = max(1, p_lo)
                        c_st = pk_prec_st - float(np.median(z_st[:q_end]))
                        c_m = pk_prec_m - float(np.median(z_m[:q_end]))
                        if c_m < c_st - 1e-6:
                            n_contrast_absorbed += 1
                    else:
                        n_safe += 1
                        pk = float(np.max(z_m))
                        y_true.append(0)
                        y_peak.append(pk)
                        if pk >= tau_op:
                            fp += 1

                op_tpr = float(tp) / float(max(1, n_tip))
                fpr = float(fp) / float(max(1, n_safe))
                auroc = float(roc_auc_score(y_true, y_peak)) if (n_tip > 0 and n_safe > 0) else 0.5
                abs_rate = float(n_absorbed) / float(max(1, n_tip))
                c_abs_rate = float(n_contrast_absorbed) / float(max(1, n_tip))
                drop_mean = float(np.mean(prec_drops)) if prec_drops else 0.0

                cell_metrics[m] = {
                    "OpTPR": op_tpr,
                    "FPR": fpr,
                    "TSS": op_tpr - fpr,
                    "AUROC": auroc,
                    "precursor_absorption_rate": abs_rate,
                    "precursor_contrast_absorption_rate": c_abs_rate,
                    "mean_precursor_logit_drop": drop_mean,
                    "mean_updates": float(np.mean(upd_by_method[m])) if upd_by_method[m] else 0.0,
                    "mean_dW_l2": float(np.mean(dw_by_method[m])) if dw_by_method[m] else 0.0,
                    "max_reset_err": float(reset_by_method[m]),
                }
                agg_by_method[m]["OpTPR"].append(op_tpr)
                agg_by_method[m]["FPR"].append(fpr)
                agg_by_method[m]["AUROC"].append(auroc)
                agg_by_method[m]["precursor_absorption_rate"].append(abs_rate)
                agg_by_method[m]["precursor_contrast_absorption_rate"].append(c_abs_rate)
                agg_by_method[m]["mean_precursor_logit_drop"].append(drop_mean)

            phase_cells.append(
                {
                    "drift_magnitude": float(d_mag),
                    "precursor_len_steps": int(p_len),
                    "n_trajectories": len(trajs),
                    "methods": cell_metrics,
                }
            )
            print(
                f"  [Cell drift={d_mag:.1f} prec={p_len:2d}] "
                + " | ".join(
                    f"{m}: OpTPR={100*cell_metrics[m]['OpTPR']:5.1f}% FPR={100*cell_metrics[m]['FPR']:4.1f}% "
                    f"AUC={cell_metrics[m]['AUROC']:.3f} Abs={100*cell_metrics[m]['precursor_absorption_rate']:4.1f}%"
                    for m in methods
                ),
                flush=True,
            )

    summary_mean = {
        m: {k: float(np.mean(vs)) for k, vs in d.items()} for m, d in agg_by_method.items()
    }
    payload = {
        "benchmark": "Stochastic_Fold_Bifurcation_Precursor_Absorption",
        "sde": "dx/dt = mu(t) - x^2 + sigma * xi(t)",
        "tau_op_source_q90": float(tau_op),
        "device": dev_str,
        "wall_time_sec": float(time.perf_counter() - t_all),
        "config": asdict(bcfg),
        "grid_mean_summary": summary_mean,
        "phase_diagram": phase_cells,
    }
    out_path = Path(out_dir) / "bifurcation_precursor_absorption.json"
    digest = save_json(out_path, payload)
    payload["output_path"] = str(out_path)
    payload["output_sha256"] = digest
    print(f"Saved -> {out_path} (sha256={digest[:12]})\n", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Section E: CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_csv_floats(raw: str) -> tuple[float, ...]:
    return tuple(float(tok.strip()) for tok in raw.split(",") if tok.strip())


def _parse_csv_ints(raw: str) -> tuple[int, ...]:
    return tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Nature-grade Zero-Label TTA Gauntlet (EAST S2_ext2593) & Fold-Bifurcation Benchmark."
    )
    p.add_argument(
        "--arms",
        type=str,
        default="all",
        help=f"Comma-separated subset of arms or 'all'. Valid: {','.join(CANONICAL_ARMS)}",
    )
    p.add_argument(
        "--tent-scope",
        type=str,
        choices=("norm", "block2"),
        default="norm",
        help="Trainable parameter scope for Tent/SAR/EATA ('norm'=Block-2 RMSNorm affine, 'block2'=all Block-2 TTT).",
    )
    p.add_argument("--max-shots", type=int, default=None, help="Cap EAST shots (e.g. 10 for smoke test).")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--ckpt-path", type=Path, default=DEFAULT_CKPT_PATH)
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--progress-every", type=int, default=250)

    # Part 2 flags
    p.add_argument(
        "--run-bifurcation",
        action="store_true",
        help="Also run Part 2 controllable stochastic fold-bifurcation Precursor Absorption benchmark.",
    )
    p.add_argument(
        "--only-bifurcation",
        action="store_true",
        help="Run ONLY Part 2 bifurcation benchmark (skip Part 1 EAST gauntlet).",
    )
    p.add_argument("--bifurcation-n-traj", type=int, default=400)
    p.add_argument("--bifurcation-drifts", type=str, default="0.4,0.8,1.2")
    p.add_argument("--bifurcation-precursors", type=str, default="15,30,50")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.only_bifurcation:
        arms = list(CANONICAL_ARMS) if args.arms.strip().lower() == "all" else [
            a.strip() for a in args.arms.split(",") if a.strip()
        ]
        tta_cfg = TTAGauntletConfig(tent_scope=str(args.tent_scope), seed=int(args.seed))
        run_east_tta_gauntlet(
            arms=arms,
            tta_cfg=tta_cfg,
            max_shots=args.max_shots,
            device=str(args.device),
            out_dir=out_dir,
            ckpt_path=Path(args.ckpt_path),
            progress_every=int(args.progress_every),
        )

    if args.run_bifurcation or args.only_bifurcation:
        bcfg = BifurcationBenchmarkConfig(
            n_eval_traj_per_cell=int(args.bifurcation_n_traj),
            drift_grid=_parse_csv_floats(args.bifurcation_drifts),
            precursor_len_grid=_parse_csv_ints(args.bifurcation_precursors),
            seed=int(args.seed),
        )
        run_bifurcation_benchmark(cfg=bcfg, device=str(args.device), out_dir=out_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

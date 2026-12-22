"""Pure EAST From-Scratch Training, Causal Crossover Detection (`N*`), Hard Handoff (`B`),
and Smooth Two-Model Cosine J-TEXT Decay (`C2`).

Consensus-approved by Gemini + Codex Agent 3:
  - ZERO J-TEXT checkpoint, ZERO J-TEXT logits, ZERO J-TEXT `PhysicsSourceScales`,
    ZERO J-TEXT `source_rce`, ZERO J-TEXT `source_onset_map`, ZERO J-TEXT `T6` prior.
  - `CausalEASTFeatureProvider` computes robust scales strictly from revealed EAST shots
    `1..t-1` starting from dataset-independent unit scales, commits immutable scale
    snapshots at refits, and NEVER touches J-TEXT loaders or J-TEXT-scaled `phys65` caches.
  - Pre-registered crossover rule: trailing 200-shot window, step 25, >=40D & >=80N,
    3 consecutive qualifying windows (`OpTPR_A > OpTPR_T`, `AUROC_A > AUROC_T`,
    `pAUC10_A > pAUC10_T`, `FPR_A <= min(0.182, FPR_T)`). Hard handoff `B` switches
    strictly at `N* + 1`.
  - Smooth dynamic decay `C2`: `g(n) = 0.5 * (1 + cos(pi * min(n / 500, 1.0)))` blending
    causally aligned `T` and `A` logits, switching to 100% pure `A` at shot `501`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import argparse
import gzip
import hashlib
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from adaptive_transfer.data_io import load_east_splits, read_outcome, read_signals
from adaptive_transfer.protocol_eval import (
    classify_alarm,
    eligible_mask,
)
from phys_sota.engine import _two_step_envelope
from phys_sota.phys_transformer import _compute_pauc_norm
from phys_sota.phys_transformer_wm import _build_triview_features
from phys_sota.phys_transformer_wm_v10 import apply_shift_scale_alignment
from phys_sota.phys_transformer_wm_v11 import (
    DEFAULT_V11_OUT_ROOT,
    PhysTTWMv11Config,
    PhysTTWMv11Model,
    build_v11_preset_overrides,
)
from phys_sota.physics_features import (
    SCALE_KEYS,
    PhysicsSourceScales,
    fit_source_scales,
    get_tokamak_spec,
)
from phys_sota.physics_theorems import extract_phys65_v5
from phys_sota.run_wm_s2_study import save_json
from phys_sota.thresholds_multi import ThresholdConfig, make_threshold_policy

# ---------------------------------------------------------------------------
# Dataset-Independent Neutral Unit Scales & Causal EAST Feature Provider
# ---------------------------------------------------------------------------


def make_unit_east_scales() -> PhysicsSourceScales:
    """Dataset-independent neutral unit scales (ZERO J-TEXT constants!)."""
    return PhysicsSourceScales(
        scales={k: 1.0 for k in SCALE_KEYS},
        n_shots=0,
        source_device="EAST-causal-unit-init",
    )


def scales_fingerprint(sc: PhysicsSourceScales) -> str:
    payload = json.dumps(asdict(sc), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


class CausalEASTFeatureProvider:
    """100% J-TEXT-free causal EAST feature provider with isolated cache namespace.

    - Never invokes `load_jtext_splits()` or `get_source_scales(..., "J-TEXT")`.
    - Starts from dataset-independent unit scales (`make_unit_east_scales()`).
    - Fits robust scales strictly from previously revealed EAST shots `1..t-1`.
    - Commits immutable scale snapshots keyed by `(snapshot_id, fingerprint)` so
      extending the revealed prefix NEVER mutates already-issued shot features.
    """

    def __init__(self, *, stride: int = 5, cache_dir: Path | None = None) -> None:
        self.stride = max(1, int(stride))
        self.spec = get_tokamak_spec("EAST")
        self.cache_dir = (
            Path(cache_dir).resolve()
            if cache_dir is not None
            else (_THIS_DIR / "results_transformer_v11_sota" / "east_causal_scratch_cache").resolve()
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._revealed_shots: list[int] = []
        self._raw_cache: dict[int, Any] = {}
        self._current_scales: PhysicsSourceScales = make_unit_east_scales()
        self._current_fp: str = scales_fingerprint(self._current_scales)
        self._snapshot_count: int = 0
        self._issued_features: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    @property
    def current_scales(self) -> PhysicsSourceScales:
        return self._current_scales

    @property
    def current_fingerprint(self) -> str:
        return self._current_fp

    @property
    def n_revealed(self) -> int:
        return len(self._revealed_shots)

    def _load_raw(self, shot_id: int) -> Any:
        sid = int(shot_id)
        if sid not in self._raw_cache:
            self._raw_cache[sid] = read_signals("EAST", sid)
        return self._raw_cache[sid]

    def extract_with_current_snapshot(
        self,
        shot_id: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Extract strictly causal `(X, times, fault_mask, scale_fp)` using current EAST snapshot."""
        sid = int(shot_id)
        fp = self._current_fp
        key = (sid, fp)
        if key not in self._issued_features:
            raw = self._load_raw(sid)
            feat_obj = extract_phys65_v5(
                raw,
                stride=self.stride,
                source_scales=self._current_scales,
                device_spec=self.spec,
            )
            X = np.asarray(feat_obj.X, dtype=np.float32)
            times = np.asarray(feat_obj.times_grid, dtype=np.float64)
            fm = np.asarray(feat_obj.fault_masks, dtype=np.float32)
            self._issued_features[key] = (X, times, fm)
        X, times, fm = self._issued_features[key]
        return X.copy(), times.copy(), fm.copy(), fp

    def record_revealed_shot(self, shot_id: int) -> None:
        sid = int(shot_id)
        if sid not in self._revealed_shots:
            self._revealed_shots.append(sid)

    def commit_scale_snapshot(self, *, min_shots: int = 12) -> str:
        """Fit new causal EAST scales strictly from `self._revealed_shots` (1..t-1)."""
        if len(self._revealed_shots) < int(min_shots):
            return self._current_fp
        sigs = [self._load_raw(sid) for sid in self._revealed_shots]
        sc = fit_source_scales(
            sigs,
            stride=self.stride,
            strict_jtext=False,
            source_device="EAST",
            device_spec=self.spec,
        )
        sc = replace(sc, source_device=f"EAST-causal-n{len(self._revealed_shots)}")
        self._current_scales = sc
        self._current_fp = scales_fingerprint(sc)
        self._snapshot_count += 1
        return self._current_fp


# ---------------------------------------------------------------------------
# Pure EAST From-Scratch Runner (`A_scratch`)
# ---------------------------------------------------------------------------


def run_east_from_scratch_stream(
    *,
    cohort: str = "s2",
    stride: int = 5,
    horizon_ms: int = 20,
    time_policy: str = "legacy",
    preset: str = "v11_sota_neutral",
    alpha_target: float = 0.158,
    alpha_ceiling: float = 0.182,
    seed: int = 137,
    device: str = "cuda",
    out_dir: Path | None = None,
    max_shots: int | None = None,
) -> dict[str, Any]:
    """Run 100% J-TEXT-free chronological EAST-from-scratch Pure-Transformer (`A_scratch`)."""
    t0 = time.perf_counter()
    splits = load_east_splits()
    split_name = "S2_ext2593" if cohort == "s2" else "balanced360"
    roster: list[int] = [int(s) for s in splits[split_name]]
    if max_shots is not None and max_shots > 0:
        roster = roster[: int(max_shots)]

    if out_dir is None:
        out_dir = DEFAULT_V11_OUT_ROOT / f"{cohort}_east_scratch_{preset}_s{stride}_seed{seed}"
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ov = build_v11_preset_overrides(
        preset,
        stride=int(stride),
        horizon_ms=int(horizon_ms),
        time_policy=str(time_policy),
    )
    # Enforce 100% J-TEXT-free configuration
    ov["use_jtext_core"] = False
    ov["use_fast_intra"] = False
    ov["use_slow_inter"] = True
    ov["use_slow_lora"] = False
    ov["use_slow_head"] = True
    ov["use_rsi_warm_prior"] = False
    ov["use_v1_pathway_slow"] = False
    ov["triview_prior_w0"] = 0.0
    ov["v10_triview_prior_w_floor"] = 0.0
    ov["triview_alpha_start_shots"] = 0
    ov["triview_alpha_ramp_shots"] = 1
    ov["source_replay_init_weight"] = 0.0
    ov["source_replay_min_weight"] = 0.0
    ov["seed"] = int(seed)
    ov["device"] = str(device)

    cfg = PhysTTWMv11Config(
        horizon_ms=int(horizon_ms),
        stride=int(stride),
        **{k: v for k, v in ov.items() if k not in ("horizon_ms", "stride")},
    )
    model = PhysTTWMv11Model(cfg)
    # Explicitly guarantee zero J-TEXT source state
    model._source_fitted = False
    model._source_rce = None
    model._source_onset_map = {}
    model._source_normal_peaks = None
    model._source_jtext_records = []

    prov = CausalEASTFeatureProvider(stride=int(stride))

    # Source-free T6 policy (zero J-TEXT source peaks, zero source prior weight)
    tcfg = ThresholdConfig(
        alpha_target=float(alpha_target),
        alpha_ceiling=float(alpha_ceiling),
        source_prior_weight=0.0,
        use_regime_bands=False,
        ewma_tau_ms=0.0,
    )
    policy = make_threshold_policy("T6_smooth_oof_logit_pid", source_peaks=np.empty(0, dtype=np.float64), cfg=tcfg)

    issued_records: list[dict[str, Any]] = []
    scored_records: list[dict[str, Any]] = []
    n_ready_rank: int | None = None
    n_ready_shot: int | None = None
    revealed_d = 0
    revealed_n = 0
    last_refit_rank = 0

    for rank_idx, shot_id in enumerate(roster, start=1):
        X, times, fm, sc_fp = prov.extract_with_current_snapshot(shot_id)
        n = len(X)
        is_ready = model._version > 0 and len(model._triview_fold_bundles) > 0

        lock_info = policy.lock(rank_idx, ip_band="unknown")
        tau = float(lock_info.get("tau_warn", lock_info.get("line", float("inf"))))

        if not is_ready or n == 0:
            # Cold-start abstention: neutral sentinel score, alarm_time=None
            scores = np.full(n, -10.0, dtype=np.float64)
            alarm_time = None
            alarm_idx = None
            peak_margin = -10.0
            trigger_kind = "cold_start_abstain"
        else:
            p_zero = np.zeros((n, 5), dtype=np.float32)
            thm_zero = np.zeros((n, 5), dtype=np.float32)
            z0_zero = np.zeros(n, dtype=np.float64)
            tc_tv = model._compute_slow_temp_ctx(p_zero, z0_zero)
            feat_tv = _build_triview_features(
                X,
                fm,
                p_zero,
                thm_zero,
                z0_zero,
                "neutral",
                tc_precomp=tc_tv,
                group_scores=None,
                include_wm_groups=False,
            )
            with torch.no_grad():
                xt_tv = torch.from_numpy(feat_tv).unsqueeze(0).to(model.device)
                dm_acc = torch.zeros(n, dtype=torch.float32, device=model.device)
                inv_nb = 1.0 / float(len(model._triview_fold_bundles))
                for bundle_fk in model._triview_fold_bundles:
                    for vname, vw, nn_m in bundle_fk:
                        nn_m.eval()
                        vo = nn_m.forward_seq(xt_tv)
                        if vname == "realmlp":
                            vo = vo.mean(dim=-1)
                        dm_acc = dm_acc + (float(vw) * inv_nb) * vo[0].float()
                dm_np = dm_acc.detach().cpu().numpy().astype(np.float64)
            clip_v = float(cfg.logit_clip)
            sc_mil = float(model._mil_scale_oof_n) if cfg.enable_iqr_scale_alignment else 1.0
            scores = apply_shift_scale_alignment(dm_np, float(model._mil_q84_oof_n), sc_mil, clip_v)
            if bool(cfg.v11_enable_version_affine_calib) and model._v11_affine_initialized:
                scores = np.clip(
                    (scores - model._v11_affine_m) / max(model._v11_affine_s, 1e-6),
                    -clip_v,
                    clip_v,
                )
            tres = policy.score_shot(
                scores,
                times,
                ip_band="unknown",
                start_time=float(times[0]),
            )
            alarm_time = tres.alarm_time
            alarm_idx = tres.alarm_idx
            peak_margin = float(tres.peak_margin)
            trigger_kind = str(getattr(tres, "trigger_kind", "S2_confirm"))

        env = _two_step_envelope(scores) if n > 0 else np.empty(0, dtype=np.float64)
        issued_rec = {
            "rank": rank_idx,
            "shot_id": int(shot_id),
            "model_version": int(model._version),
            "scale_fingerprint": sc_fp,
            "is_ready": bool(is_ready),
            "tau": (None if not math.isfinite(tau) else float(tau)),
            "alarm_time": (None if alarm_time is None else float(alarm_time)),
            "trigger_kind": trigger_kind,
        }
        receipt_sha = hashlib.sha256(
            json.dumps(issued_rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        issued_rec["receipt_sha256"] = receipt_sha
        issued_records.append(issued_rec)

        # ---- REVEAL AUTHORITATIVE EAST OUTCOME ----
        outcome = read_outcome("EAST", int(shot_id))
        is_disrupt = bool(outcome.is_disrupt)
        down_time = float(outcome.down_time) if outcome.down_time is not None else None
        if is_disrupt and down_time is not None and n > 0:
            em = eligible_mask(times, down_time, deadline_ms=30.0)
            timely_peak = float(np.max(env[em])) if bool(np.any(em)) else -10.0
        elif n > 0:
            timely_peak = float(np.max(env))
        else:
            timely_peak = -10.0

        margin_peak = float(timely_peak - tau) if math.isfinite(tau) else -10.0
        kind, lead_ms = classify_alarm(
            alarm_time=alarm_time,
            down_time=down_time,
            deadline_ms=30.0,
            near_upper_ms=3000.0,
        )
        scored_records.append(
            {
                **issued_rec,
                "is_disrupt": is_disrupt,
                "down_time": down_time,
                "timely_peak": timely_peak,
                "margin_peak": margin_peak,
                "outcome_kind": kind,
                "lead_ms": (None if lead_ms is None else float(lead_ms)),
            }
        )

        # ---- UPDATE CAUSAL EAST PROVIDER, MODEL & T6 POLICY ----
        prov.record_revealed_shot(shot_id)
        if is_disrupt:
            revealed_d += 1
        else:
            revealed_n += 1
        if is_ready and n > 0 and math.isfinite(peak_margin):
            policy.reveal_and_update(
                is_disrupt=is_disrupt,
                peak_margin=peak_margin,
                triggered=(alarm_time is not None),
                ip_band="unknown",
                rank=rank_idx,
                shot_id=int(shot_id),
                times=(times if not is_disrupt else None),
                scores=(scores if not is_disrupt else None),
                alarm_idx=alarm_idx,
                model_version=int(model._version),
            )
        else:
            policy.reveal_and_update(
                is_disrupt=True,
                peak_margin=0.0,
                triggered=False,
                ip_band="unknown",
                rank=rank_idx,
            )

        # Append revealed shot to TriView memory (strictly EAST-only, zero J-TEXT)
        if n > 0:
            p_zero = np.zeros((n, 5), dtype=np.float32)
            thm_zero = np.zeros((n, 5), dtype=np.float32)
            z0_zero = np.zeros(n, dtype=np.float64)
            rec = model._build_triview_slow_record(
                X,
                times,
                fm,
                p_zero,
                thm_zero,
                z0_zero,
                "neutral",
                None,
                is_disrupt=is_disrupt,
                down_time=down_time,
                outcome_kind=kind,
                scores=scores,
                shot_id=shot_id,
                rank=rank_idx,
            )
            if rec is not None:
                model._triview_records.append(rec)

        if rank_idx % 100 == 0 or rank_idx == len(roster):
            print(
                f"  [EAST-SCRATCH {cohort}] {rank_idx}/{len(roster)} shots "
                f"({time.perf_counter() - t0:.1f}s) ver={model._version} ready={n_ready_rank} "
                f"scales={prov._snapshot_count}",
                flush=True,
            )

        # Trigger causal refit when support and cadence are met
        cadence = cfg.effective_refit_cadence(rank_idx)
        need_first = (model._version == 0) and (revealed_d >= int(cfg.min_support_per_class)) and (revealed_n >= int(cfg.min_support_per_class))
        need_periodic = (model._version > 0) and ((rank_idx - last_refit_rank) >= cadence)
        if need_first or need_periodic:
            # Update causal EAST scale snapshot on revealed prefix 1..rank_idx
            prov.commit_scale_snapshot(min_shots=12)
            tel = model._consolidated_triview_rsi_refit(rank_idx)
            if tel.get("refit_happened", False):
                last_refit_rank = rank_idx
                if n_ready_rank is None:
                    n_ready_rank = rank_idx + 1
                    n_ready_shot = roster[rank_idx] if rank_idx < len(roster) else None
                policy.current_version = int(model._version)

    # Save sealed ledgers and full metrics
    with gzip.open(out_dir / f"{split_name}_issued.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in issued_records:
            f.write(json.dumps(r) + "\n")
    with gzip.open(out_dir / f"{split_name}_scored.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in scored_records:
            f.write(json.dumps(r) + "\n")

    mt = _window_metrics(scored_records)
    y_true = np.array([1 if r["is_disrupt"] else 0 for r in scored_records], dtype=np.int32)
    sc_mar = np.array([float(r["margin_peak"]) for r in scored_records], dtype=np.float64)
    mt["operational_tpr"] = mt["optpr"]
    mt["timely_auroc"] = mt["auroc"]
    mt["pauc10_shen"] = mt["pauc10"]
    mt["margin_pauc10_shen"] = float(_compute_pauc_norm(y_true >= 1, sc_mar, 0.10)) if len(np.unique(y_true)) >= 2 else 0.0

    res = {
        "name": f"east_scratch_{preset}_{cohort}_s{stride}_seed{seed}",
        "cohort": cohort,
        "split_name": split_name,
        "stride": int(stride),
        "n_shots": len(roster),
        "n_ready_rank": n_ready_rank,
        "n_ready_shot": n_ready_shot,
        "jtext_used": False,
        "final_scale_fingerprint": prov.current_fingerprint,
        "n_scale_snapshots": prov._snapshot_count,
        "metrics": mt,
        "wall_sec": float(time.perf_counter() - t0),
    }
    save_json(out_dir / "metrics.json", res)
    print(
        f"[EAST-SCRATCH {cohort} s={stride}] ready_rank={n_ready_rank} "
        f"OpTPR={mt['operational_tpr']*100:.2f}% FPR={mt['fpr']*100:.2f}% "
        f"AUROC={mt['timely_auroc']:.5f} pAUC10={mt['pauc10_shen']:.5f} wall={res['wall_sec']:.1f}s"
    )
    return res


# ---------------------------------------------------------------------------
# Pre-Registered Causal Crossover (`N*`), Hard Cutoff (`B`), & Cosine Decay (`C2`)
# ---------------------------------------------------------------------------


def _load_scored_ledger(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _window_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    y = np.array([1 if r["is_disrupt"] else 0 for r in rows], dtype=np.int32)
    s = np.array([float(r["timely_peak"]) for r in rows], dtype=np.float64)
    n_d = int(np.sum(y == 1))
    n_n = int(np.sum(y == 0))
    tp = sum(1 for r in rows if r["is_disrupt"] and r.get("outcome_kind") in ("Near", "Early", "timely_tp", "TP"))
    fp = sum(1 for r in rows if (not r["is_disrupt"]) and r.get("outcome_kind") in ("FP", "fp"))
    optpr = float(tp) / float(max(1, n_d))
    fpr = float(fp) / float(max(1, n_n))
    if n_d > 0 and n_n > 0:
        from sklearn.metrics import roc_auc_score

        auroc = float(roc_auc_score(y >= 1, s))
        pauc10 = float(_compute_pauc_norm(y >= 1, s, 0.10))
    else:
        auroc, pauc10 = 0.0, 0.0
    return {"n_d": float(n_d), "n_n": float(n_n), "optpr": optpr, "fpr": fpr, "auroc": auroc, "pauc10": pauc10}


def evaluate_crossover_and_c2(
    transfer_scored_path: Path,
    scratch_scored_path: Path,
    *,
    window_size: int = 200,
    step_size: int = 25,
    min_d: int = 40,
    min_n: int = 80,
    consecutive_wins: int = 3,
    max_fpr: float = 0.182,
    c2_transition_shots: int = 500,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate pre-registered causal crossover `N*`, Hard Cutoff `B`, and Cosine Mixture `C2`."""
    rows_t = _load_scored_ledger(transfer_scored_path)
    rows_a = _load_scored_ledger(scratch_scored_path)
    if len(rows_t) != len(rows_a):
        raise ValueError(f"Ledger length mismatch: T={len(rows_t)} vs A={len(rows_a)}")
    for rt, ra in zip(rows_t, rows_a, strict=True):
        sid_t = int(rt.get("shot_id", rt.get("shot")))
        sid_a = int(ra.get("shot_id", ra.get("shot")))
        if sid_t != sid_a:
            raise ValueError(f"Shot order mismatch: T={sid_t} vs A={sid_a}")

    n_total = len(rows_t)
    window_trace: list[dict[str, Any]] = []
    q_flags: list[int] = []
    n_star_rank: int | None = None
    n_star_shot: int | None = None
    first_single_crossing_rank: int | None = None

    for end_rank in range(window_size, n_total + 1, step_size):
        w_t = _window_metrics(rows_t[end_rank - window_size : end_rank])
        w_a = _window_metrics(rows_a[end_rank - window_size : end_rank])
        support_ok = (w_a["n_d"] >= min_d) and (w_a["n_n"] >= min_n)
        d_tpr = w_a["optpr"] - w_t["optpr"]
        d_auc = w_a["auroc"] - w_t["auroc"]
        d_p10 = w_a["pauc10"] - w_t["pauc10"]
        fpr_ok = w_a["fpr"] <= min(max_fpr, w_t["fpr"])
        q = int(support_ok and (d_tpr > 0.0) and (d_auc > 0.0) and (d_p10 > 0.0) and fpr_ok)
        q_flags.append(q)
        if q == 1 and first_single_crossing_rank is None:
            first_single_crossing_rank = end_rank
        if (
            n_star_rank is None
            and len(q_flags) >= consecutive_wins
            and all(f == 1 for f in q_flags[-consecutive_wins:])
        ):
            n_star_rank = end_rank
            n_star_shot = int(rows_t[end_rank - 1].get("shot_id", rows_t[end_rank - 1].get("shot")))
        window_trace.append(
            {
                "end_rank": end_rank,
                "end_shot": int(rows_t[end_rank - 1].get("shot_id", rows_t[end_rank - 1].get("shot"))),
                "T": w_t,
                "A": w_a,
                "delta_optpr": d_tpr,
                "delta_auroc": d_auc,
                "delta_pauc10": d_p10,
                "qualifies": bool(q),
            }
        )

    # Variant B: Hard handoff strictly at N* + 1 (if crossover observed)
    if n_star_rank is not None:
        rows_b = list(rows_t[:n_star_rank]) + list(rows_a[n_star_rank:])
        post_t = _window_metrics(rows_t[n_star_rank:])
        post_b = _window_metrics(rows_b[n_star_rank:])
    else:
        rows_b = list(rows_t)
        post_t = None
        post_b = None

    # Variant C2: Causal two-model cosine mixture over `c2_transition_shots`
    # Align T and A causally using revealed normal peaks up to t-1 before blending
    t_norm_hist: list[float] = []
    a_norm_hist: list[float] = []
    c2_scores = np.zeros(n_total, dtype=np.float64)
    c2_y = np.array([1 if r["is_disrupt"] else 0 for r in rows_t], dtype=np.int32)
    for idx in range(n_total):
        n_rev = idx
        a_ready = bool(rows_a[idx].get("is_ready", True))
        if not a_ready:
            g = 1.0
        else:
            g = 0.5 * (1.0 + math.cos(math.pi * min(float(n_rev) / float(c2_transition_shots), 1.0)))

        st = float(rows_t[idx]["timely_peak"])
        sa = float(rows_a[idx]["timely_peak"])
        if len(t_norm_hist) >= 8 and len(a_norm_hist) >= 8:
            mt_n = float(np.median(t_norm_hist[-128:]))
            st_n = max(0.35, float(np.percentile(t_norm_hist[-128:], 75) - np.percentile(t_norm_hist[-128:], 25)) / 1.349)
            ma_n = float(np.median(a_norm_hist[-128:]))
            sa_n = max(0.35, float(np.percentile(a_norm_hist[-128:], 75) - np.percentile(a_norm_hist[-128:], 25)) / 1.349)
            zt_al = (st - mt_n) / st_n
            za_al = (sa - ma_n) / sa_n
        else:
            zt_al, za_al = st, sa
        c2_scores[idx] = g * zt_al + (1.0 - g) * za_al

        if not rows_t[idx]["is_disrupt"]:
            t_norm_hist.append(st)
            if a_ready:
                a_norm_hist.append(sa)

    from sklearn.metrics import roc_auc_score

    c2_auroc = float(roc_auc_score(c2_y >= 1, c2_scores)) if len(np.unique(c2_y)) >= 2 else 0.0
    c2_pauc10 = float(_compute_pauc_norm(c2_y >= 1, c2_scores, 0.10)) if len(np.unique(c2_y)) >= 2 else 0.0

    # Standard 6 chronological windows
    win_defs = [(1, 20), (21, 50), (51, 150), (151, 500), (501, 1000), (1001, n_total)]
    chrono_compare: list[dict[str, Any]] = []
    for lo, hi in win_defs:
        if lo > n_total:
            continue
        hi_c = min(hi, n_total)
        chrono_compare.append(
            {
                "window": f"{lo}-{hi_c}",
                "T": _window_metrics(rows_t[lo - 1 : hi_c]),
                "A": _window_metrics(rows_a[lo - 1 : hi_c]),
                "B": _window_metrics(rows_b[lo - 1 : hi_c]),
            }
        )

    summary = {
        "n_shots": n_total,
        "crossover_observed": n_star_rank is not None,
        "n_star_rank": n_star_rank,
        "n_star_shot": n_star_shot,
        "first_deployed_pure_east_rank": (None if n_star_rank is None else n_star_rank + 1),
        "first_single_crossing_rank": first_single_crossing_rank,
        "full_stream": {
            "T_transfer": _window_metrics(rows_t),
            "A_scratch": _window_metrics(rows_a),
            "B_hard_cutoff": _window_metrics(rows_b),
            "C2_cosine_mixture": {"auroc": c2_auroc, "pauc10": c2_pauc10, "transition_shots": c2_transition_shots},
        },
        "post_cutoff_paired": {"T": post_t, "B": post_b},
        "chronological_windows": chrono_compare,
        "rolling_window_trace": window_trace,
    }
    if out_path is not None:
        save_json(out_path, summary)
    return summary


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run pure EAST from-scratch & crossover analysis")
    p.add_argument("--cohort", type=str, default="s2", choices=["dev", "s2"])
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--preset", type=str, default="v11_sota_neutral")
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--max-shots", type=int, default=0)
    p.add_argument("--transfer-ledger", type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    out_d = Path(args.out_dir) if args.out_dir else None
    res = run_east_from_scratch_stream(
        cohort=args.cohort,
        stride=int(args.stride),
        preset=args.preset,
        seed=int(args.seed),
        device=args.device,
        out_dir=out_d,
        max_shots=(int(args.max_shots) if int(args.max_shots) > 0 else None),
    )
    if args.transfer_ledger:
        split_name = "S2_ext2593" if args.cohort == "s2" else "balanced360"
        scratch_dir = out_d if out_d is not None else (DEFAULT_V11_OUT_ROOT / f"{args.cohort}_east_scratch_{args.preset}_s{args.stride}_seed{args.seed}")
        cx = evaluate_crossover_and_c2(
            Path(args.transfer_ledger),
            scratch_dir / f"{split_name}_scored.jsonl.gz",
            out_path=scratch_dir / "crossover_and_c2_summary.json",
        )
        print("Crossover observed:", cx["crossover_observed"], "N*:", cx["n_star_rank"], "shot:", cx["n_star_shot"])

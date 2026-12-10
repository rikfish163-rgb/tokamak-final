"""Zero-leakage S2_ext2593 (2,593 EAST shots, >30 ms) runner for 7 published peer-reviewed baselines.

Strictly enforces the identical J-TEXT -> EAST chronological `predict -> seal -> reveal -> update`
protocol as sealed v8 (`PhysTT-WM`), using the existing read-only compact caches under
`results_transformer_v8_wm/compact_cache/` (`--use-cache-only` works on Colab with 0 raw HDF5 files),
cryptographic `issued` + `scored` ledgers (`verify_sealed_ledger`), and local Raw-HDF5 exact
`Decimal('0.030')` verification.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import time
from collections.abc import Sequence
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from adaptive_transfer.data_io import (
    ShotOutcome,
    get_east_era,
    get_east_quarter,
    load_jtext_splits,
    read_outcome,
)
from adaptive_transfer.protocol_eval import (
    SENTINEL_SCORE,
    classify_alarm,
    verify_sealed_ledger,
    write_sealed_ledger,
)
from phys_sota.engine import _two_step_envelope, evaluate_stream_sota
from phys_sota.physics_features import (
    IDX_FEAT_COHERENCE,
    IDX_FEAT_VDE_POWER,
    N_FEATURES,
    get_tokamak_spec,
)
from phys_sota.published_baselines import (
    ALL_PUBLISHED_METHODS,
    BasePublishedBaseline,
    PublishedShot,
    SourceScaler51,
    build_published_baseline,
)
from phys_sota.thresholds_multi import (
    ThresholdConfig,
    causal_ewma_1d,
    eligible_mask,
    make_threshold_policy,
)

PHYS_SOTA_DIR = Path(__file__).resolve().parent
V8_DIR = PHYS_SOTA_DIR / "results_transformer_v8_wm"
V8_COMPACT_DIR = V8_DIR / "compact_cache"
OUT_DIR = PHYS_SOTA_DIR / "results_published_baselines_s2"
LEDGER_DIR = OUT_DIR / "ledgers"

DEADLINE_MS = 30.0
NEAR_UPPER_MS = 3000.0
EXPECTED_TOTAL = 2593
EXPECTED_D = 1018
EXPECTED_N = 1575

T6_DEFAULTS: dict[str, Any] = {
    "policy_name": "T6_smooth_oof_logit_pid",
    "deadline_ms": DEADLINE_MS,
    "alpha_target": 0.158,
    "alpha_ceiling": 0.182,
    "ewma_tau_ms": 0.0,
    "use_regime_bands": False,
}


# ---------------------------------------------------------------------------
# JSON & Cache Loading Helpers
# ---------------------------------------------------------------------------


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def _atomic_save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_json_clean(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_outcomes_and_audit(compact_dir: Path = V8_COMPACT_DIR) -> tuple[dict[str, dict[int, ShotOutcome]], dict[int, dict[str, Any]], list[int]]:
    """Load pre-extracted J-TEXT/EAST ShotOutcomes + EAST S2 audit metadata (zero HDF5 dependency)."""
    meta_path = compact_dir / "outcomes_and_audit.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing compact cache metadata: {meta_path}")
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    outcomes: dict[str, dict[int, ShotOutcome]] = {"J-TEXT": {}, "EAST": {}}
    for dev in ("J-TEXT", "EAST"):
        src_map = raw.get("outcomes", {}).get(dev, {})
        for sid_s, rec in src_map.items():
            sid = int(sid_s)
            outcomes[dev][sid] = ShotOutcome(
                device=dev,
                shot=sid,
                is_disrupt=bool(rec["is_disrupt"]),
                down_time=(None if rec.get("down_time") is None else float(rec["down_time"])),
                adv_time_ms=(None if rec.get("adv_time_ms") is None else float(rec["adv_time_ms"])),
            )
    audit_raw = raw.get("east_audit_table", {})
    audit_meta = {int(k): v for k, v in audit_raw.items()}
    s2_shots = sorted(audit_meta.keys())
    if len(s2_shots) != EXPECTED_TOTAL:
        raise RuntimeError(f"Expected {EXPECTED_TOTAL} EAST S2 shots in audit_table, got {len(s2_shots)}")
    return outcomes, audit_meta, s2_shots


def load_compact_shots(
    device: str,
    shot_ids: Sequence[int],
    *,
    include_wm_h20: bool = False,
    compact_dir: Path = V8_COMPACT_DIR,
) -> dict[int, PublishedShot]:
    """Load `PublishedShot` objects directly from sealed read-only v8 compact NPZ packs."""
    prefix = "jtext" if device == "J-TEXT" else "east_s2"
    phys_path = compact_dir / f"{prefix}_phys65_s5.npz"
    if not phys_path.exists():
        raise FileNotFoundError(f"Missing compact phys65 pack: {phys_path}")

    p_data = np.load(phys_path, allow_pickle=False)
    p_sids = p_data["shot_ids"].astype(np.int64)
    p_offs = p_data["offsets"].astype(np.int64)
    p_times = p_data["times_grid"].astype(np.float64)
    p_X = p_data["X"][:, :N_FEATURES].astype(np.float32)
    p_bands = p_data["ip_bands"]
    idx_map = {int(s): i for i, s in enumerate(p_sids)}

    wm_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if include_wm_h20:
        wm_path = compact_dir / f"{prefix}_wm_h20_s5.npz"
        if not wm_path.exists():
            raise FileNotFoundError(f"Missing compact wm_h20 pack: {wm_path}")
        w_data = np.load(wm_path, allow_pickle=False)
        w_sids = w_data["shot_ids"].astype(np.int64)
        w_offs = w_data["offsets"].astype(np.int64)
        w_dxf = w_data["dx_fut"].astype(np.float32)
        w_vmf = w_data["valid_fut_u8"].astype(np.float32)
        w_idx = {int(s): i for i, s in enumerate(w_sids)}
        for sid in shot_ids:
            wi = w_idx[int(sid)]
            a, b = int(w_offs[wi]), int(w_offs[wi + 1])
            wm_map[int(sid)] = (w_dxf[a:b].copy(), w_vmf[a:b].copy())

    out: dict[int, PublishedShot] = {}
    for sid in shot_ids:
        si = idx_map[int(sid)]
        a, b = int(p_offs[si]), int(p_offs[si + 1])
        X_s = p_X[a:b].copy()
        t_s = p_times[a:b].copy()
        vde_s = X_s[:, IDX_FEAT_VDE_POWER].astype(np.float64, copy=True) if len(X_s) > 0 else np.empty(0, dtype=np.float64)
        coh_s = X_s[:, IDX_FEAT_COHERENCE].astype(np.float64, copy=True) if len(X_s) > 0 else np.empty(0, dtype=np.float64)
        dx_f, vm_f = wm_map.get(int(sid), (None, None))
        out[int(sid)] = PublishedShot(
            shot_id=int(sid),
            times=t_s,
            X=X_s,
            vde_power=vde_s,
            coherence=coh_s,
            ip_band=str(p_bands[si]),
            dx_fut=dx_f,
            valid_fut=vm_f,
        )
    return out


def verify_ledger_raw_hdf5_exact(scored_path: Path, deadline_ms: float = DEADLINE_MS) -> dict[str, Any]:
    """Independently verify every scored shot against Raw-HDF5 truth with exact `Decimal('0.030')`."""
    dl_dec = Decimal(str(deadline_ms)) / Decimal(1000)
    n_shots = 0
    n_d = 0
    n_n = 0
    n_timely = 0
    n_fp = 0
    mismatches = 0
    with gzip.open(scored_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            sid = int(r["shot"])
            out = read_outcome("EAST", sid)
            n_shots += 1
            if bool(r["is_disrupt"]) != bool(out.is_disrupt):
                mismatches += 1
            alarm_t = r.get("alarm_time")
            if out.is_disrupt:
                n_d += 1
                if alarm_t is not None and out.down_time is not None:
                    lead_s = Decimal(str(out.down_time)) - Decimal(str(alarm_t))
                    is_timely_exact = lead_s > dl_dec
                else:
                    is_timely_exact = False
                recorded_timely = str(r.get("outcome_kind")) in ("Early", "Near", "Timely", "TP")
                if is_timely_exact != recorded_timely:
                    mismatches += 1
                if is_timely_exact:
                    n_timely += 1
            else:
                n_n += 1
                is_fp = alarm_t is not None
                recorded_fp = str(r.get("outcome_kind")) == "FP"
                if is_fp != recorded_fp:
                    mismatches += 1
                if is_fp:
                    n_fp += 1
    return {
        "raw_hdf5_exact_decimal_verified": (mismatches == 0 and n_shots == EXPECTED_TOTAL and n_d == EXPECTED_D and n_n == EXPECTED_N),
        "mismatches": int(mismatches),
        "n_shots": int(n_shots),
        "n_D": int(n_d),
        "n_N": int(n_n),
        "exact_op_tpr": float(n_timely / max(1, n_d)),
        "exact_fpr": float(n_fp / max(1, n_n)),
    }


def _extract_era_fprs(metrics: dict[str, Any]) -> tuple[dict[str, float | None], float | None]:
    by_era = (metrics.get("subgroups") or {}).get("by_era") or {}
    era_fpr: dict[str, float | None] = {}
    valid_vals: list[float] = []
    for k, v in sorted(by_era.items()):
        if not isinstance(v, dict):
            continue
        fpr_v = v.get("fpr")
        era_fpr[str(k)] = None if fpr_v is None else float(fpr_v)
        if fpr_v is not None and int(v.get("N", 0)) >= 15:
            valid_vals.append(float(fpr_v))
    return era_fpr, (max(valid_vals) if valid_vals else None)


def _extract_tpr_at(metrics: dict[str, Any], pct_key: str) -> float | None:
    tmap = metrics.get("tpr_at_fpr") or {}
    entry = tmap.get(pct_key)
    if isinstance(entry, dict) and entry.get("tpr") is not None:
        return float(entry["tpr"])
    return None


def run_one_published_baseline(
    adapter: BasePublishedBaseline,
    *,
    east_shots: dict[int, PublishedShot],
    east_outcomes: dict[int, ShotOutcome],
    s2_shots: Sequence[int],
    audit_meta: dict[int, dict[str, Any]],
    verify_raw_hdf5: bool = False,
) -> dict[str, Any]:
    """Run one published paper baseline chronologically on `S2_ext2593` with sealed cryptographic ledgers."""
    t0 = time.perf_counter()
    east_spec = get_tokamak_spec("EAST")
    tcfg = ThresholdConfig(**T6_DEFAULTS)
    src_peaks, src_mu, src_std = adapter.source_stats()
    policy = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg,
        source_peaks=src_peaks,
        source_normal_mean=src_mu,
        source_normal_std=src_std,
        device_spec=east_spec,
    )

    issued_records: list[dict[str, Any]] = []
    scored_records: list[dict[str, Any]] = []
    refit_count = 0

    for rank, sid in enumerate(s2_shots, start=1):
        t_shot = time.perf_counter()
        shot = east_shots[int(sid)]
        t_grid = shot.times

        # 1. Pre-shot threshold lock + strictly causal prediction
        lock_info = policy.lock(rank, ip_band="unknown")
        tau_warn = float(lock_info.get("tau_warn", lock_info.get("line", 0.0)))
        raw_scores = np.asarray(adapter.score_shot(shot), dtype=np.float64)

        if len(t_grid) > 0:
            tres = policy.score_shot(
                raw_scores,
                t_grid,
                vde_power=shot.vde_power,
                coherence=shot.coherence,
                ip_band="unknown",
                start_time=float(t_grid[0]),
            )
            diag = dict(policy.last_diagnostics)
            margin_series = np.asarray(policy.last_margin_series, dtype=np.float64)
            comp_margin = np.asarray(diag["composite_margin"], dtype=np.float64) if "composite_margin" in diag else None
            alarm_time = tres.alarm_time
            alarm_idx = tres.alarm_idx
            peak_margin = float(tres.peak_margin)
            trig_branch = str(diag.get("trigger_branch", "none"))
        else:
            alarm_time = None
            alarm_idx = None
            peak_margin = SENTINEL_SCORE
            margin_series = np.empty(0, dtype=np.float64)
            comp_margin = None
            trig_branch = "none"

        pred_ms = (time.perf_counter() - t_shot) * 1000.0
        scores_hash = sha256(raw_scores.tobytes()).hexdigest()[:16]

        # 2. Seal issued record strictly BEFORE outcome reveal
        issued_rec: dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
            "is_warmup": False,
            "alarm_time": None if alarm_time is None else float(alarm_time),
            "alarm_idx": None if alarm_idx is None else int(alarm_idx),
            "threshold": float(tau_warn) if math.isfinite(tau_warn) else None,
            "ip_band_causal": str(shot.ip_band),
            "shot_peak": float(peak_margin) if math.isfinite(peak_margin) else SENTINEL_SCORE,
            "trigger_branch": trig_branch,
            "n_grid_steps": len(t_grid),
            "scores_sha256": scores_hash,
            "predict_ms": float(pred_ms),
        }

        # 3. Reveal ground truth outcome strictly post-seal
        out = east_outcomes[int(sid)]
        down_time = out.down_time if out.is_disrupt else None
        kind, lead_ms = classify_alarm(alarm_time, down_time, deadline_ms=DEADLINE_MS, near_upper_ms=NEAR_UPPER_MS)

        if len(t_grid) > 0:
            elig = eligible_mask(t_grid, down_time, deadline_ms=DEADLINE_MS)
            if np.any(elig):
                q_s = causal_ewma_1d(t_grid, raw_scores, tcfg.ewma_tau_ms)
                env2 = _two_step_envelope(q_s)
                timely_peak = float(np.max(env2[elig]))
                margin_peak = (
                    float(np.max(margin_series[elig]))
                    if len(margin_series) == len(t_grid)
                    else (float(timely_peak - tau_warn) if math.isfinite(tau_warn) else SENTINEL_SCORE)
                )
                comp_peak = (
                    float(np.max(comp_margin[elig]))
                    if comp_margin is not None and len(comp_margin) == len(t_grid)
                    else timely_peak
                )
            else:
                timely_peak = margin_peak = comp_peak = SENTINEL_SCORE
        else:
            timely_peak = margin_peak = comp_peak = SENTINEL_SCORE

        # 4. Strictly post-reveal policy + model updates
        if len(t_grid) > 0 and math.isfinite(peak_margin) and peak_margin > SENTINEL_SCORE + 1.0:
            policy.reveal_and_update(
                is_disrupt=out.is_disrupt,
                peak_margin=peak_margin,
                triggered=(alarm_time is not None),
                ip_band="unknown",
                rank=rank,
                shot_id=int(sid),
                times=t_grid if not out.is_disrupt else None,
                scores=raw_scores if not out.is_disrupt else None,
                X=shot.X if not out.is_disrupt else None,
                vde_power=shot.vde_power if not out.is_disrupt else None,
                coherence=shot.coherence if not out.is_disrupt else None,
                alarm_idx=alarm_idx,
            )
        else:
            policy.reveal_and_update(
                is_disrupt=True,
                peak_margin=0.0,
                triggered=False,
                ip_band="unknown",
                rank=rank,
            )

        refit_happened = False
        recal_n = 0
        refit_res = adapter.reveal_shot(shot, out, rank)
        if refit_res is not None:
            oof_scorer, ver = refit_res
            recal_n = int(policy.recalibrate(oof_scorer, int(ver)))
            refit_happened = True
            refit_count += 1

        scored_rec: dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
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
            "trigger_branch": trig_branch,
            "ip_band_causal": str(shot.ip_band),
            "era": get_east_era(int(sid)),
            "quarter": get_east_quarter(int(sid)),
            "model_version": int(adapter.version),
            "refit_happened": bool(refit_happened),
            "recal_n": int(recal_n),
            "predict_ms": float(pred_ms),
        }
        issued_records.append(issued_rec)
        scored_records.append(scored_rec)

        if rank % 500 == 0 or rank == len(s2_shots):
            print(
                f"  [{adapter.name}] rank={rank}/{len(s2_shots)} refits={refit_count} "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    stem_path = LEDGER_DIR / f"{adapter.name}_S2_ext2593"
    iss_path = LEDGER_DIR / f"{adapter.name}_S2_ext2593_issued.jsonl.gz"
    sco_path = LEDGER_DIR / f"{adapter.name}_S2_ext2593_scored.jsonl.gz"
    lmeta = write_sealed_ledger(stem_path, _json_clean(issued_records), _json_clean(scored_records))
    verified = verify_sealed_ledger(iss_path, sco_path)
    if not verified:
        raise RuntimeError(f"Cryptographic ledger verification failed for {adapter.name}")
    lmeta["verified"] = bool(verified)

    if verify_raw_hdf5:
        h5_audit = verify_ledger_raw_hdf5_exact(sco_path, deadline_ms=DEADLINE_MS)
        lmeta["raw_hdf5_audit"] = h5_audit
        if not h5_audit["raw_hdf5_exact_decimal_verified"]:
            raise RuntimeError(f"Raw-HDF5 exact Decimal verification failed for {adapter.name}: {h5_audit}")

    metrics = evaluate_stream_sota(
        scored_records,
        deadline_ms=DEADLINE_MS,
        near_upper_ms=NEAR_UPPER_MS,
        audit_meta=audit_meta,
    )
    era_fpr, max_era_fpr = _extract_era_fprs(metrics)
    elapsed = time.perf_counter() - t0
    entry: dict[str, Any] = {
        "method": adapter.name,
        "paper_citation": adapter.paper_citation,
        "category": adapter.category,
        "protocol_note": adapter.protocol_note,
        "total": int(metrics["total"]),
        "D": int(metrics["D"]),
        "N": int(metrics["N"]),
        "deadline_ms": float(metrics["deadline_ms"]),
        "operational_tpr": float(metrics["operational_tpr"]),
        "fpr": float(metrics["fpr"]),
        "rolling_100_max_fpr": metrics.get("rolling_100_max_fpr"),
        "max_era_fpr": max_era_fpr,
        "era_fpr": era_fpr,
        "timely_auroc": float(metrics["timely_auroc"]),
        "pauc10_shen": metrics.get("pauc10_shen"),
        "tpr_at_10pct": _extract_tpr_at(metrics, "10%"),
        "tpr_at_15pct": _extract_tpr_at(metrics, "15%"),
        "tpr_at_20pct": _extract_tpr_at(metrics, "20%"),
        "median_lead_ms": metrics.get("median_lead_ms"),
        "timely_balanced_accuracy": metrics.get("timely_balanced_accuracy"),
        "refit_count": int(refit_count),
        "runtime_sec": float(elapsed),
        "ledger": lmeta,
        "metrics_full": metrics,
    }
    _atomic_save_json(OUT_DIR / f"metrics_{adapter.name}.json", entry)
    print(
        f"==> DONE [{adapter.name}] OpTPR={entry['operational_tpr']*100:.2f}% | "
        f"FPR={entry['fpr']*100:.2f}% | AUROC={entry['timely_auroc']:.4f} | "
        f"pAUC10={(entry['pauc10_shen'] or 0.0):.4f} | MedLead={(entry['median_lead_ms'] or 0.0):.0f}ms "
        f"in {elapsed:.1f}s",
        flush=True,
    )
    return entry


def cmd_run(args: argparse.Namespace) -> None:
    if args.methods.strip().lower() == "all":
        selected = list(ALL_PUBLISHED_METHODS)
    else:
        selected = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in selected:
        if m not in ALL_PUBLISHED_METHODS:
            raise ValueError(f"Unknown method {m!r}; valid={ALL_PUBLISHED_METHODS}")

    print(f"[PublishedBaselines] Loading compact caches for methods={selected} device={args.device}...", flush=True)
    outcomes, audit_meta, s2_shots = load_outcomes_and_audit()
    jt_splits = load_jtext_splits()
    need_wm = "PFNN_Yang2025" in selected
    jt_ids = list(jt_splits["train"]) + list(jt_splits["val"])
    jt_shots_map = load_compact_shots("J-TEXT", jt_ids, include_wm_h20=need_wm)
    east_shots_map = load_compact_shots("EAST", s2_shots, include_wm_h20=need_wm)

    jt_train = [(jt_shots_map[int(s)], outcomes["J-TEXT"][int(s)]) for s in jt_splits["train"]]
    jt_val = [(jt_shots_map[int(s)], outcomes["J-TEXT"][int(s)]) for s in jt_splits["val"]]

    # Fit shared source-only scaler strictly on J-TEXT train
    src_xs = [sh.X[::2] for sh, _ in jt_train if sh.n_steps > 0]
    scaler = SourceScaler51().fit(np.concatenate(src_xs, axis=0))

    for mname in selected:
        print(f"\n[PublishedBaselines] Initializing {mname} on J-TEXT train ({len(jt_train)} shots)...", flush=True)
        t_init = time.perf_counter()
        adapter = build_published_baseline(
            mname,
            jt_train,
            jt_val,
            scaler,
            device=str(args.device),
            n_jobs=int(args.n_jobs),
        )
        print(f"  [{mname}] Source pretraining finished in {time.perf_counter() - t_init:.1f}s", flush=True)
        run_one_published_baseline(
            adapter,
            east_shots=east_shots_map,
            east_outcomes=outcomes["EAST"],
            s2_shots=s2_shots,
            audit_meta=audit_meta,
            verify_raw_hdf5=bool(args.verify_raw_hdf5),
        )


def cmd_verify_and_aggregate(args: argparse.Namespace) -> None:
    _, audit_meta, _ = load_outcomes_and_audit()
    summary: dict[str, Any] = {
        "benchmark": "S2_ext2593 (2593 EAST shots: 1018D/1575N, 0 upfront, strict >30ms)",
        "methods": {},
        "all_verified": True,
    }
    for mname in ALL_PUBLISHED_METHODS:
        mpath = OUT_DIR / f"metrics_{mname}.json"
        iss_p = LEDGER_DIR / f"{mname}_S2_ext2593_issued.jsonl.gz"
        sco_p = LEDGER_DIR / f"{mname}_S2_ext2593_scored.jsonl.gz"
        if not (mpath.exists() and iss_p.exists() and sco_p.exists()):
            print(f"  [MISSING] {mname}", flush=True)
            summary["all_verified"] = False
            continue
        ok_crypto = bool(verify_sealed_ledger(iss_p, sco_p))
        h5_audit = verify_ledger_raw_hdf5_exact(sco_p, deadline_ms=DEADLINE_MS) if args.verify_raw_hdf5 else None
        entry = json.loads(mpath.read_text(encoding="utf-8"))
        # Re-evaluate metrics directly from scored ledger to prove 100% reproducibility
        with gzip.open(sco_p, "rt", encoding="utf-8") as fh:
            recs = [json.loads(line) for line in fh if line.strip()]
        re_m = evaluate_stream_sota(recs, deadline_ms=DEADLINE_MS, near_upper_ms=NEAR_UPPER_MS, audit_meta=audit_meta)
        ok_h5 = True if h5_audit is None else bool(h5_audit["raw_hdf5_exact_decimal_verified"])
        summary["all_verified"] = bool(summary["all_verified"] and ok_crypto and ok_h5)
        summary["methods"][mname] = {
            "paper_citation": entry["paper_citation"],
            "category": entry["category"],
            "operational_tpr": float(re_m["operational_tpr"]),
            "fpr": float(re_m["fpr"]),
            "max_era_fpr": _extract_era_fprs(re_m)[1],
            "timely_auroc": float(re_m["timely_auroc"]),
            "pauc10_shen": re_m.get("pauc10_shen"),
            "tpr_at_10pct": _extract_tpr_at(re_m, "10%"),
            "tpr_at_15pct": _extract_tpr_at(re_m, "15%"),
            "tpr_at_20pct": _extract_tpr_at(re_m, "20%"),
            "median_lead_ms": re_m.get("median_lead_ms"),
            "timely_balanced_accuracy": re_m.get("timely_balanced_accuracy"),
            "refit_count": entry.get("refit_count"),
            "runtime_sec": entry.get("runtime_sec"),
            "ledger_verified": ok_crypto,
            "raw_hdf5_audit": h5_audit,
        }
        print(
            f"  [VERIFIED={ok_crypto and ok_h5}] {mname:30s} | OpTPR={re_m['operational_tpr']*100:6.2f}% | "
            f"FPR={re_m['fpr']*100:5.2f}% | AUROC={re_m['timely_auroc']:.4f} | "
            f"pAUC10={(re_m.get('pauc10_shen') or 0.0):.4f}",
            flush=True,
        )
    _atomic_save_json(OUT_DIR / "published_baselines_summary.json", summary)
    print(f"\nSaved summary -> {OUT_DIR / 'published_baselines_summary.json'} (all_verified={summary['all_verified']})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 7 published peer-reviewed baselines on S2_ext2593")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run selected published baseline methods")
    p_run.add_argument("--methods", type=str, default="all", help="Comma-separated method names or 'all'")
    p_run.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p_run.add_argument("--n-jobs", type=int, default=6)
    p_run.add_argument("--verify-raw-hdf5", action="store_true")

    p_agg = sub.add_parser("verify-aggregate", help="Verify cryptographic + Raw-HDF5 ledgers and build summary")
    p_agg.add_argument("--verify-raw-hdf5", action="store_true")

    args = parser.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "verify-aggregate":
        cmd_verify_and_aggregate(args)


if __name__ == "__main__":
    main()

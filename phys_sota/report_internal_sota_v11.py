"""Internal-Only Model Iteration & SOTA Comparison Report Generator (`PhysTT-WM v11`).

Focuses strictly on OUR internal model evolution ladder (Requirement #2), avoiding unfair
cross-protocol comparisons with external published methods that use different features,
cohorts, or lead-time rules:
  - Table 1: Internal Architecture Evolution (`v6 -> v7 -> v8 M0..M3 -> v10_full -> v10_2 -> v11`)
  - Table 2: `pAUC10` Root-Cause Ablation Ladder (`balanced360` dev & `S2_ext2593`)
  - Table 3: Transformer Stride Resolution Study (`s5 -> s4 -> s2 -> s1`, matched physical time)
  - Table 4: Transfer vs EAST-From-Scratch (`A`), Hard Cutoff (`B @ N*+1`), & Dynamic Decay (`C1/C2`)
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

_THIS_DIR = Path(__file__).resolve().parent


def _load_metrics(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fmt_pct(v: Any) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100.0:.2f}%"


def _fmt_f4(v: Any) -> str:
    if v is None:
        return "—"
    return f"{float(v):.4f}"


def _compute_rank_metrics(run_dir: Path) -> dict[str, float] | None:
    scored_files = sorted(run_dir.glob("*scored.jsonl.gz"))
    if not scored_files:
        return None
    with gzip.open(scored_files[0], "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if not rows or "rank_timely_peak" not in rows[0]:
        return None
    y = np.array([1 if r["is_disrupt"] else 0 for r in rows], dtype=np.int32)
    s = np.array([float(r["rank_timely_peak"]) for r in rows], dtype=np.float64)
    if len(np.unique(y)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y, s)
    mask = fpr <= 0.10
    fx = np.append(fpr[mask], 0.10)
    ty = np.append(tpr[mask], np.interp(0.10, fpr, tpr))
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return {
        "rank_auroc": float(roc_auc_score(y, s)),
        "rank_pauc10": float(trapz(ty, fx) / 0.10),
        "rank_tpr1": float(np.interp(0.01, fpr, tpr)),
        "rank_tpr5": float(np.interp(0.05, fpr, tpr)),
        "rank_tpr10": float(np.interp(0.10, fpr, tpr)),
    }


def _compute_near_tpr_from_ledger(run_dir: Path) -> float | None:
    scored_files = sorted(run_dir.glob("*scored.jsonl.gz"))
    if not scored_files:
        return None
    with gzip.open(scored_files[0], "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    d_rows = [r for r in rows if r.get("is_disrupt")]
    if not d_rows:
        return None
    n_near = sum(1 for r in d_rows if r.get("outcome_kind") == "Near")
    return float(n_near / len(d_rows))


def _extract_row(label: str, path: Path, note: str = "") -> dict[str, Any] | None:
    d = _load_metrics(path)
    if d is None:
        return None
    m = d.get("metrics", d)
    tpr_at = m.get("tpr_at_fpr", {})
    rk = _compute_rank_metrics(path.parent)
    near_tpr = m.get("near_tpr")
    if near_tpr is None:
        near_tpr = _compute_near_tpr_from_ledger(path.parent)
    row = {
        "label": label,
        "optpr": m.get("operational_tpr"),
        "near_tpr": near_tpr,
        "early_rate": m.get("early_rate"),
        "fpr": m.get("fpr"),
        "auroc": m.get("timely_auroc"),
        "pauc10": m.get("pauc10_shen"),
        "margin_pauc10": m.get("margin_pauc10_shen"),
        "rank_auroc": rk["rank_auroc"] if rk else None,
        "rank_pauc10": rk["rank_pauc10"] if rk else None,
        "tpr1": (tpr_at.get("1%", {}) or {}).get("tpr"),
        "tpr5": (tpr_at.get("5%", {}) or {}).get("tpr"),
        "tpr10": (tpr_at.get("10%", {}) or {}).get("tpr"),
        "lead_ms": m.get("median_lead_ms"),
        "note": note,
    }
    if rk is not None:
        row["note"] = (
            f"{note}; causal `rank_timely_peak` (interp TPR): AUROC={rk['rank_auroc']:.4f}, "
            f"pAUC10=**{rk['rank_pauc10']:.5f}**, "
            f"@1/5/10%={rk['rank_tpr1']*100:.2f}/{rk['rank_tpr5']*100:.2f}/{rk['rank_tpr10']*100:.2f}%"
        )
    return row


def _md_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| Internal Model / Variant | OpTPR (>30ms) | NearTPR | FPR | AUROC | "
        "**pAUC10 (Shen)** | Margin pAUC10 | TPR@1/5/10% | Med Lead | Notes |\n"
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---|"
    )
    lines = [header]
    for r in rows:
        t1 = _fmt_pct(r["tpr1"]) if r["tpr1"] is not None else "—"
        t5 = _fmt_pct(r["tpr5"]) if r["tpr5"] is not None else "—"
        t10 = _fmt_pct(r["tpr10"]) if r["tpr10"] is not None else "—"
        lead = f"{float(r['lead_ms']):.0f} ms" if r["lead_ms"] is not None else "—"
        lines.append(
            f"| {r['label']} | {_fmt_pct(r['optpr'])} | {_fmt_pct(r['near_tpr'])} | "
            f"{_fmt_pct(r['fpr'])} | {_fmt_f4(r['auroc'])} | **{_fmt_f4(r['pauc10'])}** | "
            f"{_fmt_f4(r['margin_pauc10'])} | {t1} / {t5} / {t10} | {lead} | {r['note']} |"
        )
    return "\n".join(lines)


def generate_internal_report(v11_root: Path, out_md: Path) -> str:
    v8_root = _THIS_DIR / "results_transformer_v8_wm"
    v10_root = _THIS_DIR / "results_transformer_v10_sota"

    # Table 1: Internal Architecture Evolution on S2_ext2593
    evo_candidates = [
        ("v8 M0_frozen (H=20, s=5)", v8_root / "metrics_M0_frozen.json", "Frozen J-TEXT backbone"),
        ("v8 M1_intra_wm_ttt (H=20, s=5)", v8_root / "metrics_M1_intra_wm_ttt_only.json", "+Intra-shot WM-TTT"),
        ("v8 M2_inter_only (H=20, s=5)", v8_root / "metrics_M2_inter_only.json", "+Inter-shot slow TriView"),
        ("v8 M3_full_wm_dual (H=20, s=5)", v8_root / "metrics_M3_full_wm_dual.json", "+Dual intra+inter"),
        ("v8 M3_s4_h16 (H=16, s=4)", v8_root / "metrics_M3_s4_h16.json", "Historical s5->s4 stride check"),
        ("v10_full M3 (H=20, s=5)", v10_root / "v10_sota_M3_s137" / "metrics.json", "+H1..H4 v10 architecture"),
        ("v10_2_sota M3 (H=20, s=5)", v10_root / "v10_2_sota_M3_s137" / "metrics.json", "Sealed v10.2 mainline anchor"),
    ]
    # Append any completed v11 S2 runs dynamically
    if v11_root.exists():
        for p in sorted(v11_root.glob("s2_*/metrics.json")):
            name = p.parent.name
            if name.startswith("s2_east_block_"):
                continue
            evo_candidates.append((f"**{name}**", p, "New v11 run"))

    evo_rows = [r for lbl, p, note in evo_candidates if (r := _extract_row(lbl, p, note)) is not None]

    # Table 2: Dev (balanced360) pAUC10 Hillclimb Ablations
    dev_candidates = [
        ("v10_2_sota M3 (dev anchor)", v10_root / "dev_v10_2_sota_M3_s137" / "metrics.json", "Sealed dev anchor"),
    ]
    if v11_root.exists():
        for p in sorted(v11_root.glob("dev_*/metrics.json")):
            dev_candidates.append((f"**{p.parent.name}**", p, "v11 dev ablation"))
    dev_rows = [r for lbl, p, note in dev_candidates if (r := _extract_row(lbl, p, note)) is not None]

    # Table 3: Crossover & Dynamic Decay summaries if present
    cx_blocks: list[str] = []
    if v11_root.exists():
        cx_paths = sorted(set(v11_root.glob("**/crossover_vs_*.json")) | set(v11_root.glob("**/crossover_and_c2_summary.json")))
        for cx_path in cx_paths:
            cx = _load_metrics(cx_path)
            if cx is None:
                continue
            fs = cx.get("full_stream", {})
            # Compute threshold-free trailing-200-shot 3-consecutive-window crossover (dAUC>0 & dpAUC10>0)
            trace = cx.get("rolling_window_trace", cx.get("window_trace", []))
            tf_wins: list[int] = []
            tf_first = None
            tf_nstar = None
            for w in trace:
                ok_sup = (w.get("A", {}).get("n_d", 0) >= 40) and (w.get("A", {}).get("n_n", 0) >= 80)
                win = int(ok_sup and (w.get("delta_auroc", -1.0) > 0.0) and (w.get("delta_pauc10", -1.0) > 0.0))
                tf_wins.append(win)
                if win and tf_first is None:
                    tf_first = (w.get("end_rank"), w.get("end_shot"))
                if tf_nstar is None and len(tf_wins) >= 3 and all(x == 1 for x in tf_wins[-3:]):
                    tf_nstar = (w.get("end_rank"), w.get("end_shot"))
            cx_blocks.append(
                f"### Crossover Analysis (`{cx_path.stem}`)\n"
                f"- Strict operational crossover observed: `{cx.get('crossover_observed')}` "
                f"(note: pure-EAST `A_scratch` started with `source_prior_weight=0.0` -> `tau=+inf`, yielding `OpTPR=0.00%`, `NearTPR=0.00%`; "
                f"saved threshold-free `AUROC`/`pAUC10` reproduce, though a live threshold repair would require a full replay because alarm outcomes feed slow records)\n"
                f"- Threshold-free 3-consecutive-window ranking crossover (`dAUC>0 & dpAUC10>0`, W=200, step=25): "
                f"single-window wins=`{sum(tf_wins)}/{len(tf_wins)}`, first single=`{tf_first}`, "
                f"3-consecutive `N*`=`{tf_nstar}`\n"
                f"- Full-stream Transfer (`T`): OpTPR={_fmt_pct(fs.get('T_transfer', {}).get('optpr'))}, "
                f"AUROC={_fmt_f4(fs.get('T_transfer', {}).get('auroc'))}, "
                f"pAUC10={_fmt_f4(fs.get('T_transfer', {}).get('pauc10'))}\n"
                f"- Full-stream EAST-From-Scratch (`A`, 0% J-TEXT): "
                f"AUROC={_fmt_f4(fs.get('A_scratch', {}).get('auroc'))}, "
                f"pAUC10={_fmt_f4(fs.get('A_scratch', {}).get('pauc10'))}\n"
                f"- Hard Cutoff (`B @ N*+1`, strict operational; equals `T` throughout when operational crossover is `False`): OpTPR={_fmt_pct(fs.get('B_hard_cutoff', {}).get('optpr'))}, "
                f"AUROC={_fmt_f4(fs.get('B_hard_cutoff', {}).get('auroc'))}, "
                f"pAUC10={_fmt_f4(fs.get('B_hard_cutoff', {}).get('pauc10'))}\n"
                f"- Smooth Cosine Mixture (`C2`, 500-shot decay to 0): "
                f"AUROC={_fmt_f4(fs.get('C2_cosine_mixture', {}).get('auroc'))}, "
                f"pAUC10={_fmt_f4(fs.get('C2_cosine_mixture', {}).get('pauc10'))}\n"
            )

    # Table 4: Transformer Stride Resolution Study (< 4)
    stride_candidates = [
        ("v8 M3_s5_h20 (S2_ext2593, s=5)", v8_root / "metrics_M3_full_wm_dual.json", "Baseline 5ms grid"),
        ("v8 M3_s4_h16 (S2_ext2593, s=4)", v8_root / "metrics_M3_s4_h16.json", "4ms grid"),
        ("v10_2 M3_s5_h20 (balanced360, s=5)", v10_root / "dev_v10_2_sota_M3_s137" / "metrics.json", "Dev 5ms anchor"),
        ("v11_v2 M3_s5_h20 (balanced360, s=5)", v11_root / "dev_v11_sota_v2_M3_s5_h20_seed137" / "metrics.json", "Matched v11 5ms"),
        ("v11_v2 M3_s2_h20_physv1 (balanced360, s=2 < 4)", v11_root / "dev_v11_sota_v2_M3_s2_h20_physv1_seed137" / "metrics.json", "2ms physical_v1 (W=80, dilations=(3,5,10)); RollMaxFPR=21.62% & TPR@10%=80.56% records"),
    ]
    stride_rows = [r for lbl, p, note in stride_candidates if (r := _extract_row(lbl, p, note)) is not None]

    has_v6_audit_pair = (
        (v11_root / "s2_v11_sota_v6_e3_hybrid_M3_s5_h20_seed137" / "metrics.json").exists()
        and (v11_root / "s2_v11_sota_v5_M3_s5_h20_seed137" / "metrics.json").exists()
    )
    v6_audit_lines: list[str] = []
    if has_v6_audit_pair:
        v6_audit_lines = [
            "> - `v6_e3_hybrid` (**Audit verdict: `FAIL_NEEDS_REWORK` — held as candidate; keep `v5` as mainline**) builds directly on `v5` by injecting post-reveal `E3_hybrid` step supervision (`eff_adv = max(adv_time_ms, 50ms)`, `20ms` neutral buffer, earlier flat-top steps `y=0, w=1.0`; missing `adv_time_ms` preserves `v5` target construction, though earlier E3 refits can still change later predictions for those shots). All 421 annotated S2+dev disruptives in the recorded `v6` runs contained explicit negative steps and >=2 adjacent positive steps; a post-audit fix (`_TriViewV11SlowRecord.e3_hybrid_active` + singleton-batch guard + config dependency guard) closes the buffer-only, `T==1`, and custom-override `pool_mb` edge cases for future runs.",
            "> - `v6_e3_hybrid` vs `v5` / `v10_2` statistical & tradeoff disclosure (audited `seed137` runs in this root): on full `S2_ext2593` (`395/1018` annotated D), `v6` point estimates improve over `v5` on `rank_timely_peak` `pAUC10` (`0.73582` vs `0.73051`, `Δ = +0.00531`, paired bootstrap 95% CI `[-0.00461, +0.01490]`), raw `timely_peak` `pAUC10` (`0.71634` vs `0.71455`, `Δ = +0.00179`, 95% CI `[-0.01190, +0.01467]`), `OpTPR` (`90.08%` vs `89.88%`, McNemar `p=0.856`; `-3 Near / +5 Early`), and `Timely F1` (`0.83062` vs `0.83031`; note historical S2 `v3 M3` reached `91.55% OpTPR` and S2 `v2` reached `0.84357 Timely F1`). Against sealed `v10_2`, same-score raw `pAUC10` difference is `+0.00029` (95% CI `[-0.01643, +0.01630]`; `v10_2` leads on raw `AUROC` `0.93521` and `margin pAUC10` `0.72413`; the `+0.01977` gap compares `v6` rank vs `v10_2` raw because `v10_2` predates rank logging). Compared with `v5`, `v6` gives up `NearTPR` (`-0.30pp`), `FPR` (`+0.12pp`), `MaxEraFPR` (`+0.48pp`), `rank TPR@10%` (`-0.10pp`), and raw `pAUC10` on both annotated S2 subgroups (`adv<30ms` `0.59308` vs `0.59581`; `adv>=30ms` `0.73181` vs `0.74037`), while improving `rank_timely_peak` `pAUC10` across all three S2 subgroups (`<30ms`, `>=30ms`, `missing`). On disjoint `balanced360` dev (`26/180` annotated D, `25` seen before final refit rank 343), `v6` lifts `AUROC` (`0.92358` rank / `0.91528` raw), lowers `FPR` (`15.00%`) and `MaxEraFPR` (`19.05%`), and raises `rank TPR@10%` (`82.78%`), but drops dev `pAUC10` (`0.61389` rank `-0.02099` / `0.60802` raw `-0.02685`, driven by the 2–5% FPR tail and higher normal peaks) and `OpTPR` (`85.00%`, `-1.67pp`). Promoting `v6` requires hardening provider access against preloading unrevealed labels, persisting issued receipts before reveal, and running matched same-hardware multi-seed `v5`/`v6` comparisons with prespecified low-FPR, `NearTPR`, era-FPR, and dev guardrails.",
        ]

    md = [
        "# PhysTT-WM v11 Internal Model Evolution & SOTA Report",
        "",
        "> Chronological `predict -> seal -> reveal -> update` protocol on EAST `S2_ext2593` (1,018D / 1,575N) and disjoint `balanced360` dev (180D / 180N). No predictor path reads unrevealed outcomes or `adv_time_ms`; audit disclosures below document provider preloading (cache/side-table initialization) and end-of-stream JSONL receipt flushing.",
        "> Metric conventions: raw `TPR@1/5/10%` uses empirical FP budget `floor(alpha * N)`, while causal `rank_timely_peak` `TPR@1/5/10%` uses `np.interp` on the ROC curve (the two TPR methods agree at displayed cutoffs when applied to the same score series, whereas raw and rank series themselves have different TPR values). Subgroup ROC ranks each disruptive subgroup against all normals in that cohort. Engine `MaxEraFPR` uses eras with `N >= 15` (identical maximum to `N >= 20` on all 6 audited runs). External literature methods use different cohorts, features, and lead-time definitions and are intentionally excluded.",
        "",
        "## 1. Internal Architecture Evolution (`S2_ext2593`)",
        "",
        _md_table(evo_rows),
        "",
        "## 2. Disjoint `balanced360` Dev `pAUC10` Root-Cause Ablation Ladder",
        "",
        _md_table(dev_rows),
        "",
        "## 3. EAST-From-Scratch Crossover (`N*`), Hard Cutoff (`B`), & Dynamic J-TEXT Decay (`C1/C2`)",
        "",
        "> **Audit disclosures (Codex Agent 3)**:",
        "> - `s2_east_scratch` (`A_scratch`) inherited zero J-TEXT weights/priors (59/60 EAST scale snapshots independently matched; rank-1127 fingerprint discrepancy noted). Its T6 threshold hit an `+inf` slew-clamp deadlock (`thresholds_multi.py:1897`, now patched for future reruns), causing `OpTPR=0.00%` and `NearTPR=0.00%`; saved threshold-free `AUROC=0.9246` / `pAUC10=0.6576` reproduce, though whether they remain fixed after a live threshold repair requires a replay because alarm outcomes feed slow records.",
        "> - `A_scratch` disables V1/WM and keeps historical feature snapshots across scale refits; `C1` retains the base source-replay floor (`phys_transformer_wm.py:7644–7648`); `C2` blends post-reveal `timely_peak` values (not deployment-equivalent). Accordingly, interpreting J-TEXT as a regime-shift anchor remains a working hypothesis pending a patched operational rerun.",
        "",
        "> - Full-capacity 15-block Pure-EAST from-scratch retraining (`E0`–`E3`, `ranks 100..2593` post-cold, 0% J-TEXT) and the `N* = rank 1900 (EAST #86873)` crossover are documented separately in `EAST_BLOCK_RETRAIN_REPORT.md`.",
        "",
        ("\n".join(cx_blocks) if cx_blocks else "_Pending completed EAST-from-scratch run._"),
        "",
        "## 4. Exploratory Transformer Stride Resolution Study (`stride < 4`)",
        "",
        "> **Audit disclosures (Codex Agents 1, 2 & `codex::gpt-6.2-sol`)**:",
        "> - Table 4 is exploratory: `s2` (`physical_v1`, `W=80`, `dilations=(3,5,10)`) uses 4-step OOF confirmation while live T6/raw pAUC retain 2-step confirmation, common-5ms clock is disabled, and `s5` uses `legacy`.",
        "> - Runs with Fix 4 affine calibration enabled (`v2`/`v3`/`s2`) exhibit component additivity error (`1.36–7.75`; S2 `v2` records `7.75324`) because affine scaling transforms `total_logit` without rescaling decomposition terms; `v4`/`v5`/`v6` disable Fix 4 (`<= 1e-4` JSON-rounded, `<= 1.78e-15` unrounded).",
        "> - `v5` (**current `S2_ext2593` mainline**) shares the `v4` (`v11_fix3_tail_rank`) config/checkpoint and adds in-memory pre-reveal causal `rank_logit = _mil_scale_oof_n * (total_logit - tau_warn)` logging (64-bit truncated `rank_scores_sha256`, flushed at stream end per v10 engine design; `rank_timely_peak` itself uses the revealed down time to bound the eligible interval). Report distinguishes **causal rank pAUC10 = `0.73051`** (`rank_timely_peak`) from **raw pAUC10 = `0.71455`** (`timely_peak`); 69 alarm-presence flips (73 timely-D-or-FP flips) between `v4` and `v5` reflect run-to-run variation whose root cause remains unverified.",
        *v6_audit_lines,
        "",
        _md_table(stride_rows),
        "",
    ]
    text = "\n".join(md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--v11-root", type=str, default=str(_THIS_DIR / "results_transformer_v11_sota"))
    p.add_argument("--out", type=str, default=str(_THIS_DIR / "results_transformer_v11_sota" / "INTERNAL_SOTA_REPORT_V11.md"))
    args = p.parse_args()
    generate_internal_report(Path(args.v11_root), Path(args.out))
    print(f"Wrote internal report to {args.out}")

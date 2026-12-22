# PhysTT-WM v11 audited experiment artifacts

This directory stores the machine-auditable reports, summary JSON files, per-run `metrics.json` manifests, and compressed shot-level ledgers (`*.jsonl.gz`) for the `PhysTT-WM v11` study on EAST `S2_ext2593` and `balanced360`.

Per-shot risk-trace arrays (`*.npz`), raw execution logs (`*.log`), duplicate `*_4090_archive/` backups, and `phase_b_complete_logs/` stay excluded from Git via the root `.gitignore`. Every tracked file in this directory is at most 1.7 MB.

## Primary reports

- [INTERNAL_SOTA_REPORT_V11.md](INTERNAL_SOTA_REPORT_V11.md) compiles all internal v11 evolutions, Phase A2 gate results, Phase B two-stage handoff and causal calibration grids, and both pre-fix and post-OOF-fix 12-run `v11_v5` component ablations.
- [EAST_BLOCK_RETRAIN_REPORT.md](EAST_BLOCK_RETRAIN_REPORT.md) compiles the 15-block chronological Pure-EAST from-scratch retraining and `AdvancedTime` labeling study (`E0` to `E3`).

## Artifact directory index

| Directory or summary file | Runs | Code snapshot | Role and audit status |
|---|---:|---|---|
| `v11_v5_oof_fixed_ablation_3seed/` (`v11_v5_oof_fixed_ablation_3seed_summary.json`) | 12 | `1507beed1e...` | **Canonical mainline.** Post-OOF-fix `{M0, M1, M2, M3}` x 3 seeds (`137, 2025, 777`) on `S2_ext2593`. Independently audited by Codex Round 2 (`<= 3.33e-16` metric error, 31,116 receipts verified). `M3` reaches `OpTPR = 90.34+-0.46%`, `FPR = 17.65+-0.09%`, `Rank pAUC10 = 0.73124+-0.00032`. |
| `v11_v5_ablation_3seed/` (`v11_v5_ablation_3seed_summary.json`) | 9 (+3 Phase A2 `M3`) | `32cb1e9497...` / `22ae49c6a5...` | Historical pre-OOF-fix ablation preserved untouched for before-vs-after auditability (`<= 4.44e-16` parity). |
| `phase_a2_3seed/` (`phase_a2_gate_summary.json`) | 12 | `22ae49c6a5...` | Matched 3-seed `v11_v5` vs `v11_v6_e3_hybrid` promotion gate on `S2_ext2593` and `balanced360`. Verdict `KEEP_V11_V5` (`31/32` pass, `balanced360` seed 777 breached `-0.015` floor at `-0.02068`). |
| `phase_b_handoff_{E3_hybrid,E3_adv_safe50_buf20}_h1900_seed{137,2025,777}/` (`phase_b_6run_3seed_summary.json`) | 6 (24 arm ledgers) | `23076bc6eb...` (calib `318ad07a61...`) | Exploratory retrospective `#86873` handoff, patched T6 PID Pure-EAST, and 9-row causal cross-regime calibration grid anchored to pre-OOF-fix `phase_a2_3seed` `v11_v5`. Online switch triggered `0/6` runs. |
| `s2_east_block_E{0..3}_*/` (`east_block_comparison.json`) | 4 | Block retrain | Single-seed 15-block Pure-EAST `AdvancedTime` ablation (`E0` to `E3`) on `S2_ext2593`. |
| `dev_v11_*` and `s2_v11_*` | 15 | Exploratory | Single-seed `balanced360` dev ladder, `stride=2` exploration, and early v11 prototype runs (`s2_east_scratch_s5_seed137` predates the T6 `+inf` patch and is superseded by Phase B `A_pure_east_t6pid`). |

## Local verification command

Run this command from the repository root to verify the canonical 12-run summary and repository size contract:

```bash
make verify-v11
```

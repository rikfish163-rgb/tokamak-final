# Phase B: Pure-EAST + Patched T6 PID & Two-Stage `#86873` Handoff Report

- Cohort: `S2_ext2593` (`N=2593`), label mode: `E3_hybrid`, seed: `137`, handoff_only: `False`
- Transfer comparator: `v11_fix3_tail_rank` (seed=`137`, issued=`4548dc4bbb76`, trace=`99fb062e3444`)
- Handoff boundary (fixed before Phase B, selected retrospectively on `S2_ext2593` — exploratory): 0-based index `1900` (1-based ledger rank `1901`, EAST `#86873`)
- Strictly causal online handoff (`b_start >= 500`, 3 consecutive qualifying blocks): triggered=`False` (0-based=`None`, shot=`#None`)
> **Audit disclosures**: Pure-EAST arms use zero fitted J-TEXT weights/scales/priors (channel-fallback default constants and T6 source-peak sanitizer defaults are disclosed as non-fitted code defaults). If Phase A2 selected the Transfer comparator using full `S2_ext2593`, full-stream comparisons against `T` are conditional on that selection; `H_1900_*` post-handoff rows use 100% Pure-EAST while `H_online_t6pid` reports its actual Pure-EAST share explicitly in every table.

## 1. Full Stream (`[0, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 90.57% | 64.05% | 16.76% | 0.8367 | 21.10% | 0.9344 | 0.7092 | 0.9386 | **0.7291** |
| `H_1900_t6pid` | 26.73% | 90.57% | 64.93% | 16.83% | 0.8363 | 21.10% | 0.9242 | 0.6970 | 0.9359 | **0.7119** |
| `H_1900_static` | 26.73% | 91.16% | 64.34% | 18.67% | 0.8286 | 22.04% | 0.9242 | 0.6970 | 0.9388 | **0.7175** |
| `A_pure_east_t6pid` | 100.00% | 84.68% | 62.97% | 15.62% | 0.8109 | 19.42% | 0.8989 | 0.6523 | 0.8997 | **0.6464** |
| `H_online_t6pid` | 0.00% | 90.57% | 64.05% | 16.76% | 0.8367 | 21.10% | 0.9344 | 0.7092 | 0.9386 | **0.7291** |

## 2. Fixed Post-Handoff Window (`[1900, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 87.18% | 65.57% | 16.67% | 0.8193 | 16.67% | 0.9054 | 0.6337 | 0.9107 | **0.6457** |
| `H_1900_t6pid` | 100.00% | 87.18% | 68.86% | 16.90% | 0.8179 | 16.90% | 0.9169 | 0.6502 | 0.9126 | **0.6490** |
| `H_1900_static` | 100.00% | 89.38% | 66.67% | 23.81% | 0.7909 | 23.81% | 0.9169 | 0.6502 | 0.9166 | **0.6469** |
| `A_pure_east_t6pid` | 100.00% | 87.18% | 68.86% | 16.90% | 0.8179 | 16.90% | 0.9169 | 0.6502 | 0.9126 | **0.6490** |
| `H_online_t6pid` | 0.00% | 87.18% | 65.57% | 16.67% | 0.8193 | 16.67% | 0.9054 | 0.6337 | 0.9107 | **0.6457** |

## 3. Post-Cold Stream (`[t0, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 90.97% | 64.30% | 17.05% | 0.8383 | 21.10% | 0.9364 | 0.7193 | 0.9404 | **0.7367** |
| `H_1900_t6pid` | 27.80% | 90.97% | 65.21% | 17.12% | 0.8379 | 21.10% | 0.9261 | 0.7063 | 0.9375 | **0.7180** |
| `H_1900_static` | 27.80% | 91.58% | 64.60% | 19.04% | 0.8300 | 22.04% | 0.9261 | 0.7063 | 0.9406 | **0.7238** |
| `A_pure_east_t6pid` | 100.00% | 87.42% | 65.01% | 16.32% | 0.8233 | 19.42% | 0.9240 | 0.6667 | 0.9249 | **0.6610** |
| `H_online_t6pid` | 0.00% | 90.97% | 64.30% | 17.05% | 0.8383 | 21.10% | 0.9364 | 0.7193 | 0.9404 | **0.7367** |

## 4. Paired Bootstrap Deltas vs Transfer Mainline (`H − T`)

- `full_H_1900_t6pid_rank_pauc10`: `Δ = -0.01717`, 95% CI `[-0.03211, -0.00123]`
- `post_handoff_H_1900_t6pid_rank_pauc10`: `Δ = +0.00331`, 95% CI `[-0.04727, +0.05321]`
- `post_handoff_H_1900_t6pid_raw_pauc10`: `Δ = +0.01648`, 95% CI `[-0.04091, +0.07195]`
- `post_handoff_H_1900_static_rank_pauc10`: `Δ = +0.00113`, 95% CI `[-0.05748, +0.05844]`

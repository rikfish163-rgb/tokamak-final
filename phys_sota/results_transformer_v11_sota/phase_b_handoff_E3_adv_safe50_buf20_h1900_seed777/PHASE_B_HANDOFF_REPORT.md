# Phase B: Pure-EAST + Patched T6 PID & Two-Stage `#86873` Handoff Report

- Cohort: `S2_ext2593` (`N=2593`), label mode: `E3_adv_safe50_buf20`, seed: `777`, handoff_only: `False`
- Transfer comparator: `v11_fix3_tail_rank` (seed=`777`, issued=`388836e73d6b`, trace=`333e71800b2b`)
- Handoff boundary (fixed before Phase B, selected retrospectively on `S2_ext2593` — exploratory): 0-based index `1900` (1-based ledger rank `1901`, EAST `#86873`)
- Strictly causal online handoff (`b_start >= 500`, 3 consecutive qualifying blocks): triggered=`False` (0-based=`None`, shot=`#None`)
> **Audit disclosures**: Pure-EAST arms use zero fitted J-TEXT weights/scales/priors (channel-fallback default constants and T6 source-peak sanitizer defaults are disclosed as non-fitted code defaults). If Phase A2 selected the Transfer comparator using full `S2_ext2593`, full-stream comparisons against `T` are conditional on that selection; `H_1900_*` post-handoff rows use 100% Pure-EAST while `H_online_t6pid` reports its actual Pure-EAST share explicitly in every table.

## 1. Full Stream (`[0, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 90.37% | 64.05% | 17.40% | 0.8318 | 20.14% | 0.9332 | 0.7057 | 0.9363 | **0.7246** |
| `H_1900_t6pid` | 26.73% | 90.67% | 66.31% | 16.63% | 0.8379 | 20.14% | 0.8925 | 0.6231 | 0.9332 | **0.6768** |
| `H_1900_static` | 26.73% | 91.55% | 66.21% | 18.22% | 0.8333 | 20.14% | 0.8925 | 0.6231 | 0.9347 | **0.6853** |
| `A_pure_east_t6pid` | 100.00% | 85.66% | 66.99% | 14.60% | 0.8226 | 19.18% | 0.9000 | 0.6647 | 0.8992 | **0.6292** |
| `H_online_t6pid` | 0.00% | 90.37% | 64.05% | 17.40% | 0.8318 | 20.14% | 0.9332 | 0.7057 | 0.9363 | **0.7246** |

## 2. Fixed Post-Handoff Window (`[1900, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 86.45% | 63.37% | 18.10% | 0.8068 | 18.10% | 0.9078 | 0.6484 | 0.9065 | **0.6600** |
| `H_1900_t6pid` | 100.00% | 87.55% | 71.79% | 15.24% | 0.8299 | 15.24% | 0.9153 | 0.6344 | 0.9152 | **0.6365** |
| `H_1900_static` | 100.00% | 90.84% | 71.43% | 21.19% | 0.8131 | 21.19% | 0.9153 | 0.6344 | 0.9149 | **0.6339** |
| `A_pure_east_t6pid` | 100.00% | 87.55% | 71.79% | 15.24% | 0.8299 | 15.24% | 0.9153 | 0.6344 | 0.9151 | **0.6365** |
| `H_online_t6pid` | 0.00% | 86.45% | 63.37% | 18.10% | 0.8068 | 18.10% | 0.9078 | 0.6484 | 0.9065 | **0.6600** |

## 3. Post-Cold Stream (`[t0, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 90.67% | 64.20% | 17.65% | 0.8332 | 20.14% | 0.9351 | 0.7157 | 0.9380 | **0.7317** |
| `H_1900_t6pid` | 27.80% | 90.97% | 66.53% | 16.85% | 0.8395 | 20.14% | 0.8944 | 0.6318 | 0.9346 | **0.6814** |
| `H_1900_static` | 27.80% | 91.89% | 66.43% | 18.51% | 0.8346 | 20.14% | 0.8944 | 0.6318 | 0.9363 | **0.6901** |
| `A_pure_east_t6pid` | 100.00% | 88.44% | 69.17% | 15.26% | 0.8352 | 19.18% | 0.9253 | 0.6792 | 0.9245 | **0.6418** |
| `H_online_t6pid` | 0.00% | 90.67% | 64.20% | 17.65% | 0.8332 | 20.14% | 0.9351 | 0.7157 | 0.9380 | **0.7317** |

## 4. Paired Bootstrap Deltas vs Transfer Mainline (`H − T`)

- `full_H_1900_t6pid_rank_pauc10`: `Δ = -0.04781`, 95% CI `[-0.06818, -0.02866]`
- `post_handoff_H_1900_t6pid_rank_pauc10`: `Δ = -0.02346`, 95% CI `[-0.07710, +0.03044]`
- `post_handoff_H_1900_t6pid_raw_pauc10`: `Δ = -0.01404`, 95% CI `[-0.07352, +0.04239]`
- `post_handoff_H_1900_static_rank_pauc10`: `Δ = -0.02608`, 95% CI `[-0.08547, +0.03157]`

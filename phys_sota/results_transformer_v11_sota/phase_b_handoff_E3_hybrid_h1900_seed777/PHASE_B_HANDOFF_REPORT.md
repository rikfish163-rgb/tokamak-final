# Phase B: Pure-EAST + Patched T6 PID & Two-Stage `#86873` Handoff Report

- Cohort: `S2_ext2593` (`N=2593`), label mode: `E3_hybrid`, seed: `777`, handoff_only: `False`
- Transfer comparator: `v11_fix3_tail_rank` (seed=`777`, issued=`388836e73d6b`, trace=`333e71800b2b`)
- Handoff boundary (fixed before Phase B, selected retrospectively on `S2_ext2593` — exploratory): 0-based index `1900` (1-based ledger rank `1901`, EAST `#86873`)
- Strictly causal online handoff (`b_start >= 500`, 3 consecutive qualifying blocks): triggered=`False` (0-based=`None`, shot=`#None`)
> **Audit disclosures**: Pure-EAST arms use zero fitted J-TEXT weights/scales/priors (channel-fallback default constants and T6 source-peak sanitizer defaults are disclosed as non-fitted code defaults). If Phase A2 selected the Transfer comparator using full `S2_ext2593`, full-stream comparisons against `T` are conditional on that selection; `H_1900_*` post-handoff rows use 100% Pure-EAST while `H_online_t6pid` reports its actual Pure-EAST share explicitly in every table.

## 1. Full Stream (`[0, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 90.37% | 64.05% | 17.40% | 0.8318 | 20.14% | 0.9332 | 0.7057 | 0.9363 | **0.7246** |
| `H_1900_t6pid` | 26.73% | 90.67% | 65.32% | 16.83% | 0.8368 | 20.14% | 0.9237 | 0.6893 | 0.9351 | **0.6970** |
| `H_1900_static` | 26.73% | 91.16% | 65.42% | 18.54% | 0.8293 | 20.91% | 0.9237 | 0.6893 | 0.9373 | **0.7064** |
| `A_pure_east_t6pid` | 100.00% | 84.18% | 62.97% | 15.81% | 0.8070 | 19.90% | 0.8981 | 0.6536 | 0.8967 | **0.6388** |
| `H_online_t6pid` | 0.00% | 90.37% | 64.05% | 17.40% | 0.8318 | 20.14% | 0.9332 | 0.7057 | 0.9363 | **0.7246** |

## 2. Fixed Post-Handoff Window (`[1900, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 86.45% | 63.37% | 18.10% | 0.8068 | 18.10% | 0.9078 | 0.6484 | 0.9065 | **0.6600** |
| `H_1900_t6pid` | 100.00% | 87.55% | 68.13% | 15.95% | 0.8256 | 15.95% | 0.9192 | 0.6537 | 0.9168 | **0.6589** |
| `H_1900_static` | 100.00% | 89.38% | 68.50% | 22.38% | 0.7987 | 22.38% | 0.9192 | 0.6537 | 0.9197 | **0.6591** |
| `A_pure_east_t6pid` | 100.00% | 87.55% | 68.13% | 15.95% | 0.8256 | 15.95% | 0.9192 | 0.6537 | 0.9168 | **0.6589** |
| `H_online_t6pid` | 0.00% | 86.45% | 63.37% | 18.10% | 0.8068 | 18.10% | 0.9078 | 0.6484 | 0.9065 | **0.6600** |

## 3. Post-Cold Stream (`[t0, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 90.67% | 64.20% | 17.65% | 0.8332 | 20.14% | 0.9351 | 0.7157 | 0.9380 | **0.7317** |
| `H_1900_t6pid` | 27.80% | 90.97% | 65.52% | 17.05% | 0.8383 | 20.14% | 0.9256 | 0.6987 | 0.9365 | **0.7020** |
| `H_1900_static` | 27.80% | 91.48% | 65.62% | 18.85% | 0.8306 | 20.91% | 0.9256 | 0.6987 | 0.9390 | **0.7118** |
| `A_pure_east_t6pid` | 100.00% | 86.92% | 65.01% | 16.52% | 0.8193 | 19.90% | 0.9233 | 0.6681 | 0.9217 | **0.6525** |
| `H_online_t6pid` | 0.00% | 90.67% | 64.20% | 17.65% | 0.8332 | 20.14% | 0.9351 | 0.7157 | 0.9380 | **0.7317** |

## 4. Paired Bootstrap Deltas vs Transfer Mainline (`H − T`)

- `full_H_1900_t6pid_rank_pauc10`: `Δ = -0.02759`, 95% CI `[-0.04447, -0.01053]`
- `post_handoff_H_1900_t6pid_rank_pauc10`: `Δ = -0.00105`, 95% CI `[-0.05355, +0.04702]`
- `post_handoff_H_1900_t6pid_raw_pauc10`: `Δ = +0.00523`, 95% CI `[-0.05146, +0.05809]`
- `post_handoff_H_1900_static_rank_pauc10`: `Δ = -0.00087`, 95% CI `[-0.05617, +0.05199]`

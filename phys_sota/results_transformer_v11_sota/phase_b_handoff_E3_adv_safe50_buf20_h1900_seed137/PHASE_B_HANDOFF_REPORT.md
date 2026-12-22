# Phase B: Pure-EAST + Patched T6 PID & Two-Stage `#86873` Handoff Report

- Cohort: `S2_ext2593` (`N=2593`), label mode: `E3_adv_safe50_buf20`, seed: `137`, handoff_only: `False`
- Transfer comparator: `v11_fix3_tail_rank` (seed=`137`, issued=`4548dc4bbb76`, trace=`99fb062e3444`)
- Handoff boundary (fixed before Phase B, selected retrospectively on `S2_ext2593` — exploratory): 0-based index `1900` (1-based ledger rank `1901`, EAST `#86873`)
- Strictly causal online handoff (`b_start >= 500`, 3 consecutive qualifying blocks): triggered=`False` (0-based=`None`, shot=`#None`)
> **Audit disclosures**: Pure-EAST arms use zero fitted J-TEXT weights/scales/priors (channel-fallback default constants and T6 source-peak sanitizer defaults are disclosed as non-fitted code defaults). If Phase A2 selected the Transfer comparator using full `S2_ext2593`, full-stream comparisons against `T` are conditional on that selection; `H_1900_*` post-handoff rows use 100% Pure-EAST while `H_online_t6pid` reports its actual Pure-EAST share explicitly in every table.

## 1. Full Stream (`[0, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 90.57% | 64.05% | 16.76% | 0.8367 | 21.10% | 0.9344 | 0.7092 | 0.9386 | **0.7291** |
| `H_1900_t6pid` | 26.73% | 90.37% | 65.42% | 16.70% | 0.8360 | 21.10% | 0.8954 | 0.6283 | 0.9347 | **0.6884** |
| `H_1900_static` | 26.73% | 91.45% | 65.82% | 18.10% | 0.8335 | 21.10% | 0.8954 | 0.6283 | 0.9368 | **0.6965** |
| `A_pure_east_t6pid` | 100.00% | 85.66% | 66.99% | 14.92% | 0.8207 | 19.18% | 0.9020 | 0.6670 | 0.8992 | **0.6157** |
| `H_online_t6pid` | 0.00% | 90.57% | 64.05% | 16.76% | 0.8367 | 21.10% | 0.9344 | 0.7092 | 0.9386 | **0.7291** |

## 2. Fixed Post-Handoff Window (`[1900, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 87.18% | 65.57% | 16.67% | 0.8193 | 16.67% | 0.9054 | 0.6337 | 0.9107 | **0.6457** |
| `H_1900_t6pid` | 100.00% | 86.45% | 70.70% | 16.43% | 0.8166 | 16.43% | 0.9155 | 0.6368 | 0.9134 | **0.6252** |
| `H_1900_static` | 100.00% | 90.48% | 72.16% | 21.67% | 0.8085 | 21.67% | 0.9155 | 0.6368 | 0.9155 | **0.6354** |
| `A_pure_east_t6pid` | 100.00% | 86.45% | 70.70% | 16.43% | 0.8166 | 16.43% | 0.9155 | 0.6368 | 0.9133 | **0.6255** |
| `H_online_t6pid` | 0.00% | 87.18% | 65.57% | 16.67% | 0.8193 | 16.67% | 0.9054 | 0.6337 | 0.9107 | **0.6457** |

## 3. Post-Cold Stream (`[t0, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 90.97% | 64.30% | 17.05% | 0.8383 | 21.10% | 0.9364 | 0.7193 | 0.9404 | **0.7367** |
| `H_1900_t6pid` | 27.80% | 90.77% | 65.72% | 16.99% | 0.8376 | 21.10% | 0.8973 | 0.6367 | 0.9362 | **0.6939** |
| `H_1900_static` | 27.80% | 91.89% | 66.13% | 18.45% | 0.8350 | 21.10% | 0.8973 | 0.6367 | 0.9386 | **0.7021** |
| `A_pure_east_t6pid` | 100.00% | 88.44% | 69.17% | 15.59% | 0.8333 | 19.18% | 0.9275 | 0.6818 | 0.9244 | **0.6269** |
| `H_online_t6pid` | 0.00% | 90.97% | 64.30% | 17.05% | 0.8383 | 21.10% | 0.9364 | 0.7193 | 0.9404 | **0.7367** |

## 4. Paired Bootstrap Deltas vs Transfer Mainline (`H − T`)

- `full_H_1900_t6pid_rank_pauc10`: `Δ = -0.04070`, 95% CI `[-0.06042, -0.02157]`
- `post_handoff_H_1900_t6pid_rank_pauc10`: `Δ = -0.02050`, 95% CI `[-0.08268, +0.03663]`
- `post_handoff_H_1900_t6pid_raw_pauc10`: `Δ = +0.00305`, 95% CI `[-0.06881, +0.06794]`
- `post_handoff_H_1900_static_rank_pauc10`: `Δ = -0.01029`, 95% CI `[-0.08015, +0.05120]`

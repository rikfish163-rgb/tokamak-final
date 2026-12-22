# Phase B: Pure-EAST + Patched T6 PID & Two-Stage `#86873` Handoff Report

- Cohort: `S2_ext2593` (`N=2593`), label mode: `E3_hybrid`, seed: `2025`, handoff_only: `False`
- Transfer comparator: `v11_fix3_tail_rank` (seed=`2025`, issued=`9c2f5f2f8528`, trace=`e27731e61cf7`)
- Handoff boundary (fixed before Phase B, selected retrospectively on `S2_ext2593` — exploratory): 0-based index `1900` (1-based ledger rank `1901`, EAST `#86873`)
- Strictly causal online handoff (`b_start >= 500`, 3 consecutive qualifying blocks): triggered=`False` (0-based=`None`, shot=`#None`)
> **Audit disclosures**: Pure-EAST arms use zero fitted J-TEXT weights/scales/priors (channel-fallback default constants and T6 source-peak sanitizer defaults are disclosed as non-fitted code defaults). If Phase A2 selected the Transfer comparator using full `S2_ext2593`, full-stream comparisons against `T` are conditional on that selection; `H_1900_*` post-handoff rows use 100% Pure-EAST while `H_online_t6pid` reports its actual Pure-EAST share explicitly in every table.

## 1. Full Stream (`[0, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 89.69% | 63.46% | 17.21% | 0.8292 | 21.10% | 0.9337 | 0.7170 | 0.9342 | **0.7294** |
| `H_1900_t6pid` | 26.73% | 89.98% | 64.73% | 17.14% | 0.8312 | 21.10% | 0.9243 | 0.7001 | 0.9339 | **0.7095** |
| `H_1900_static` | 26.73% | 90.57% | 64.54% | 18.41% | 0.8269 | 21.10% | 0.9243 | 0.7001 | 0.9356 | **0.7135** |
| `A_pure_east_t6pid` | 100.00% | 84.38% | 62.77% | 15.94% | 0.8073 | 19.66% | 0.8975 | 0.6497 | 0.8991 | **0.6477** |
| `H_online_t6pid` | 0.00% | 89.69% | 63.46% | 17.21% | 0.8292 | 21.10% | 0.9337 | 0.7170 | 0.9342 | **0.7294** |

## 2. Fixed Post-Handoff Window (`[1900, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 86.08% | 63.74% | 17.14% | 0.8103 | 17.14% | 0.9104 | 0.6661 | 0.9083 | **0.6684** |
| `H_1900_t6pid` | 100.00% | 87.18% | 68.50% | 16.90% | 0.8179 | 16.90% | 0.9217 | 0.6757 | 0.9197 | **0.6818** |
| `H_1900_static` | 100.00% | 89.38% | 67.77% | 21.67% | 0.8026 | 21.67% | 0.9217 | 0.6757 | 0.9212 | **0.6708** |
| `A_pure_east_t6pid` | 100.00% | 87.18% | 68.50% | 16.90% | 0.8179 | 16.90% | 0.9217 | 0.6757 | 0.9198 | **0.6819** |
| `H_online_t6pid` | 0.00% | 86.08% | 63.74% | 17.14% | 0.8103 | 17.14% | 0.9104 | 0.6661 | 0.9083 | **0.6684** |

## 3. Post-Cold Stream (`[t0, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 89.96% | 63.59% | 17.39% | 0.8309 | 21.10% | 0.9355 | 0.7259 | 0.9356 | **0.7359** |
| `H_1900_t6pid` | 27.80% | 90.26% | 64.91% | 17.32% | 0.8329 | 21.10% | 0.9260 | 0.7082 | 0.9352 | **0.7143** |
| `H_1900_static` | 27.80% | 90.87% | 64.71% | 18.65% | 0.8285 | 21.10% | 0.9260 | 0.7082 | 0.9371 | **0.7188** |
| `A_pure_east_t6pid` | 100.00% | 87.12% | 64.81% | 16.66% | 0.8197 | 19.66% | 0.9226 | 0.6642 | 0.9243 | **0.6619** |
| `H_online_t6pid` | 0.00% | 89.96% | 63.59% | 17.39% | 0.8309 | 21.10% | 0.9355 | 0.7259 | 0.9356 | **0.7359** |

## 4. Paired Bootstrap Deltas vs Transfer Mainline (`H − T`)

- `full_H_1900_t6pid_rank_pauc10`: `Δ = -0.01994`, 95% CI `[-0.03539, -0.00377]`
- `post_handoff_H_1900_t6pid_rank_pauc10`: `Δ = +0.01343`, 95% CI `[-0.03768, +0.06402]`
- `post_handoff_H_1900_t6pid_raw_pauc10`: `Δ = +0.00959`, 95% CI `[-0.04283, +0.06402]`
- `post_handoff_H_1900_static_rank_pauc10`: `Δ = +0.00235`, 95% CI `[-0.05216, +0.05791]`

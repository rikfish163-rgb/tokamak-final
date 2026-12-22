# Phase B: Pure-EAST + Patched T6 PID & Two-Stage `#86873` Handoff Report

- Cohort: `S2_ext2593` (`N=2593`), label mode: `E3_adv_safe50_buf20`, seed: `2025`, handoff_only: `False`
- Transfer comparator: `v11_fix3_tail_rank` (seed=`2025`, issued=`9c2f5f2f8528`, trace=`e27731e61cf7`)
- Handoff boundary (fixed before Phase B, selected retrospectively on `S2_ext2593` — exploratory): 0-based index `1900` (1-based ledger rank `1901`, EAST `#86873`)
- Strictly causal online handoff (`b_start >= 500`, 3 consecutive qualifying blocks): triggered=`False` (0-based=`None`, shot=`#None`)
> **Audit disclosures**: Pure-EAST arms use zero fitted J-TEXT weights/scales/priors (channel-fallback default constants and T6 source-peak sanitizer defaults are disclosed as non-fitted code defaults). If Phase A2 selected the Transfer comparator using full `S2_ext2593`, full-stream comparisons against `T` are conditional on that selection; `H_1900_*` post-handoff rows use 100% Pure-EAST while `H_online_t6pid` reports its actual Pure-EAST share explicitly in every table.

## 1. Full Stream (`[0, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 89.69% | 63.46% | 17.21% | 0.8292 | 21.10% | 0.9337 | 0.7170 | 0.9342 | **0.7294** |
| `H_1900_t6pid` | 26.73% | 89.69% | 65.32% | 16.89% | 0.8311 | 21.10% | 0.8921 | 0.6269 | 0.9301 | **0.6840** |
| `H_1900_static` | 26.73% | 90.86% | 65.62% | 18.41% | 0.8285 | 21.10% | 0.8921 | 0.6269 | 0.9327 | **0.6921** |
| `A_pure_east_t6pid` | 100.00% | 84.87% | 66.90% | 14.86% | 0.8166 | 19.18% | 0.9017 | 0.6663 | 0.8989 | **0.6308** |
| `H_online_t6pid` | 0.00% | 89.69% | 63.46% | 17.21% | 0.8292 | 21.10% | 0.9337 | 0.7170 | 0.9342 | **0.7294** |

## 2. Fixed Post-Handoff Window (`[1900, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 86.08% | 63.74% | 17.14% | 0.8103 | 17.14% | 0.9104 | 0.6661 | 0.9083 | **0.6684** |
| `H_1900_t6pid` | 100.00% | 86.08% | 70.70% | 15.95% | 0.8174 | 15.95% | 0.9122 | 0.6156 | 0.9082 | **0.6145** |
| `H_1900_static` | 100.00% | 90.48% | 71.79% | 21.67% | 0.8085 | 21.67% | 0.9122 | 0.6156 | 0.9123 | **0.6180** |
| `A_pure_east_t6pid` | 100.00% | 86.08% | 70.70% | 15.95% | 0.8174 | 15.95% | 0.9122 | 0.6156 | 0.9082 | **0.6146** |
| `H_online_t6pid` | 0.00% | 86.08% | 63.74% | 17.14% | 0.8103 | 17.14% | 0.9104 | 0.6661 | 0.9083 | **0.6684** |

## 3. Post-Cold Stream (`[t0, N)`)

| Arm | Pure-EAST % | OpTPR | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw AUROC | Raw pAUC10 | Rank AUROC | **Rank pAUC10** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T_transfer_mainline` | 0.00% | 89.96% | 63.59% | 17.39% | 0.8309 | 21.10% | 0.9355 | 0.7259 | 0.9356 | **0.7359** |
| `H_1900_t6pid` | 27.80% | 89.96% | 65.52% | 17.05% | 0.8329 | 21.10% | 0.8939 | 0.6348 | 0.9312 | **0.6885** |
| `H_1900_static` | 27.80% | 91.18% | 65.82% | 18.65% | 0.8301 | 21.10% | 0.8939 | 0.6348 | 0.9340 | **0.6971** |
| `A_pure_east_t6pid` | 100.00% | 87.63% | 69.07% | 15.53% | 0.8292 | 19.18% | 0.9271 | 0.6811 | 0.9241 | **0.6434** |
| `H_online_t6pid` | 0.00% | 89.96% | 63.59% | 17.39% | 0.8309 | 21.10% | 0.9355 | 0.7259 | 0.9356 | **0.7359** |

## 4. Paired Bootstrap Deltas vs Transfer Mainline (`H − T`)

- `full_H_1900_t6pid_rank_pauc10`: `Δ = -0.04543`, 95% CI `[-0.06354, -0.02780]`
- `post_handoff_H_1900_t6pid_rank_pauc10`: `Δ = -0.05390`, 95% CI `[-0.11041, -0.00105]`
- `post_handoff_H_1900_t6pid_raw_pauc10`: `Δ = -0.05050`, 95% CI `[-0.11251, +0.00759]`
- `post_handoff_H_1900_static_rank_pauc10`: `Δ = -0.05041`, 95% CI `[-0.10981, +0.00567]`

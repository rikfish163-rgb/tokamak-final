# `PhysTT-WM-SOTA` Pure Transformer — `S2_ext2593` (2,593 EAST Shots) Master Report

- **Protocol:** Zero-leakage chronological `predict -> seal -> reveal -> update`, `S2_ext2593` (`1,018D / 1,575N`), exact `Decimal('0.030')` (`>30 ms`) timely lead, `T6_smooth_oof_logit_pid` (`alpha_target=0.158`, `alpha_ceiling=0.182`).
- **Locked Horizon & Stride (Selected on J-TEXT `val` ONLY, 0 EAST Peeking):** `H* = 20 ms`, `stride = 5 ms` | Locked Config SHA-256: `01d34bae73529c61e3cdd9122033ba1a448ad62cdeafa01780ca0e6d63517c9f` | Checkpoint SHA-256: `ab851e6da49649c8f65674bf35ae5b5f26437ba7725fb94ac34fa731568076f9`.
- **Ledger Cryptographic Audit:** `verify_sealed_ledger == True` across **10** sealed ledgers, `0` forbidden pre-reveal keys, Raw-HDF5 exact-Decimal verified=`True`, frozen J-TEXT backbone SHA-256 100% immutable.

## 1. Master Benchmark Comparison on `S2_ext2593` (36 Existing Baselines + `PhysTT-WM-SOTA`, Sorted by `OpTPR (>30ms)`)

| Rank | Method / Variant | Category | **OpTPR (>30ms)** | **FPR** | Roll100 MaxFPR | MaxEraFPR | AUROC | `pAUC10` | `TPR@10/15/20%` | Med Lead |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | Fusion_r6b_PhysTT_v4_PLE | `historical_fusion` | **90.18%** | **15.17%** | 28.00% | 16.41% | 0.9383 | 0.7120 | 84.5/88.8/91.2% | 1496 ms |
| 2 | Fusion_r6b_PhysTT_v3 | `historical_fusion` | **89.78%** | **15.17%** | 28.00% | 15.90% | 0.9385 | 0.7137 | 84.8/89.1/91.1% | 1640 ms |
| 3 | Fusion_r6_PhysTT_v4_PLE | `historical_fusion` | **89.78%** | **14.92%** | 27.91% | 15.90% | 0.9374 | 0.7074 | 83.6/88.2/91.0% | 1436 ms |
| 4 | Fusion_r6b_PhysTT_v5_fixed | `historical_fusion` | **89.49%** | **16.51%** | 33.93% | 17.99% | 0.9382 | 0.7086 | 84.6/88.6/90.9% | 1271 ms |
| 5 | r6b_sota | `historical_phys_sota_tree` | **89.39%** | **16.57%** | 33.93% | 18.23% | 0.9385 | 0.7135 | 84.5/89.0/91.3% | 1343 ms |
| 6 | Fusion_r6_PhysTT_v3 | `historical_fusion` | **89.39%** | **15.11%** | 28.33% | 16.05% | 0.9373 | 0.7084 | 83.8/88.4/91.0% | 1630 ms |
| 7 | AdaptiveTransfer_v3_Final | `historical_adaptive_transfer` | **89.10%** | **16.51%** | 31.25% | 18.64% | 0.9394 | 0.6977 | 84.4/89.4/91.9% | 984 ms |
| 8 | **PhysTT-WM-SOTA M3_full_wm_dual (H=20ms)** | `phystt_wm_sota` | **89.10%** | **17.59%** | 38.64% | 22.30% | 0.9292 | 0.6980 | 84.1/87.1/90.7% | 1502 ms |
| 9 | Fusion v7 (A3_full_dual) | `v7_fusion` | **89.00%** | **16.51%** | 31.58% | 17.75% | 0.9358 | 0.7157 | 84.6/88.7/90.5% | 1279 ms |
| 10 | r2_gen | `historical_phys_sota_tree` | **88.90%** | **16.25%** | 28.26% | 17.51% | 0.9395 | 0.7085 | 84.9/88.5/92.0% | 1478 ms |
| 11 | r6_sota | `historical_phys_sota_tree` | **88.80%** | **16.13%** | 39.29% | 18.71% | 0.9375 | 0.7083 | 83.7/88.2/91.2% | 1346 ms |
| 12 | r5_sota | `historical_phys_sota_tree` | **88.31%** | **15.62%** | 25.49% | 16.41% | 0.9391 | 0.7144 | 84.0/89.4/91.7% | 1330 ms |
| 13 | **PhysTT-WM-SOTA M2_inter_only (H=20ms)** | `phystt_wm_sota` | **88.11%** | **17.40%** | 38.46% | 21.58% | 0.9281 | 0.7085 | 83.5/86.9/89.3% | 1512 ms |
| 14 | r4_rsi_sota | `historical_phys_sota_tree` | **87.52%** | **16.70%** | 28.81% | 18.47% | 0.9329 | 0.6871 | 83.3/87.7/90.7% | 1396 ms |
| 15 | Fusion_r6b_PhysTT_v6_adaptive | `historical_fusion` | **87.33%** | **16.32%** | 33.96% | 17.51% | 0.9315 | 0.6925 | 82.7/86.5/89.0% | 1173 ms |
| 16 | PhysTT_v6 | `historical_transformer` | **87.03%** | **16.83%** | 34.43% | 18.71% | 0.9239 | 0.6740 | 82.4/86.2/88.2% | 1112 ms |
| 17 | PhysTT-v7 (R5 standalone) | `v7_transformer` | **86.15%** | **16.83%** | 33.96% | 20.34% | 0.9200 | 0.6746 | 82.7/85.8/87.4% | 1073 ms |
| 18 | phys_sota_r1 | `historical_phys_sota_tree` | **85.85%** | **15.81%** | 27.27% | 17.44% | 0.9334 | 0.7028 | 82.3/86.5/89.3% | 1234 ms |
| 19 | r3_true_transfer | `historical_phys_sota_tree` | **85.66%** | **16.06%** | 26.67% | 17.03% | 0.9253 | 0.6539 | 82.8/85.9/88.7% | 1120 ms |
| 20 | LightGBM_SCORAL | `gbdt_transfer_baseline` | **84.09%** | **17.97%** | 45.83% | 20.62% | 0.8970 | 0.5374 | 73.5/79.8/84.5% | 826 ms |
| 21 | AdaptiveTransfer_v2_PerBandFair | `historical_adaptive_transfer` | **83.69%** | **14.86%** | 34.69% | 22.03% | 0.9437 | 0.7155 | 84.8/89.7/91.7% | 707 ms |
| 22 | RandomForest_ChronoOnline | `classical_ml_baseline` | **83.69%** | **17.33%** | 38.64% | 18.94% | 0.9106 | 0.5911 | 76.1/81.8/86.1% | 1011 ms |
| 23 | LightGBM_EAST_Scratch | `gbdt_transfer_baseline` | **83.40%** | **17.84%** | 42.11% | 23.73% | 0.9034 | 0.5801 | 75.7/82.1/86.1% | 827 ms |
| 24 | PhysTT_v5 | `historical_transformer` | **83.20%** | **16.95%** | 36.84% | 22.03% | 0.9099 | 0.6040 | 75.6/81.9/86.1% | 902 ms |
| 25 | LogReg_ChronoOnline | `classical_ml_baseline` | **79.47%** | **14.98%** | 36.21% | 22.03% | 0.8855 | 0.5091 | 73.7/78.5/82.9% | 657 ms |
| 26 | PhysTT_v3 | `historical_transformer` | **78.68%** | **14.54%** | 32.69% | 16.55% | 0.8821 | 0.4564 | 69.1/78.7/82.5% | 1066 ms |
| 27 | old7_orig | `historical_prior_baseline` | **77.70%** | **15.81%** | 29.00% | 18.64% | 0.8829 |   n/a  | 68.2/75.9/82.5% | 419 ms |
| 28 | MLP_ChronoOnline | `deep_learning_tabular_baseline` | **77.21%** | **15.56%** | 35.09% | 18.47% | 0.8831 | 0.4520 | 69.9/77.4/82.5% | 634 ms |
| 29 | PhysTT_v4_PLE | `historical_transformer` | **75.44%** | **14.98%** | 33.33% | 16.69% | 0.8830 | 0.4959 | 66.7/74.0/80.9% | 640 ms |
| 30 | cand17_exp_decay_a008 | `historical_prior_baseline` | **73.48%** | ** 8.44%** | 21.00% | 35.59% | 0.9231 |   n/a  | 80.9/85.4/88.3% | 386 ms |
| 31 | **PhysTT-WM-SOTA M1_intra_wm_ttt (H=20ms, 0-label)** | `phystt_wm_sota` | **71.12%** | **16.25%** | 34.43% | 27.12% | 0.8465 | 0.4581 | 63.1/68.9/73.0% | 561 ms |
| 32 | **PhysTT-WM-SOTA M0_frozen (H=20ms)** | `phystt_wm_sota` | **67.39%** | **16.38%** | 32.08% | 22.03% | 0.8262 | 0.4385 | 59.3/65.8/70.0% | 556 ms |
| 33 | LogReg_JTEXT_ZS | `classical_ml_baseline` | **48.62%** | **14.86%** | 35.85% | 17.50% | 0.7593 | 0.1784 | 36.2/47.5/57.7% | 2086 ms |
| 34 | CausalTCNGRU_ChronoOnline | `deep_learning_sequence_baseline` | **45.48%** | **17.02%** | 30.51% | 19.66% | 0.7574 | 0.1010 | 20.9/33.4/46.7% | 2340 ms |
| 35 | MLP_JTEXT_ZS | `deep_learning_tabular_baseline` | **44.30%** | **15.94%** | 30.77% | 16.86% | 0.6889 | 0.1900 | 34.9/44.9/50.7% | 2266 ms |
| 36 | ECAADAutoencoder | `unsupervised_anomaly_baseline` | **41.06%** | **16.00%** | 26.98% | 20.34% | 0.6876 | 0.1872 | 31.2/38.5/46.1% | 281 ms |
| 37 | frozen17_source_a008 | `historical_prior_baseline` | **35.27%** | ** 7.81%** | 21.00% | 35.59% | 0.7829 |   n/a  | 43.5/53.5/59.5% | 239 ms |
| 38 | LightGBM_JTEXT_ZS | `gbdt_transfer_baseline` | **31.63%** | **15.49%** | 27.78% | 16.86% | 0.6302 | 0.1541 | 24.0/30.6/36.2% | 3250 ms |
| 39 | CausalTCNGRU_JTEXT_ZS | `deep_learning_sequence_baseline` | **28.98%** | **15.30%** | 24.56% | 16.41% | 0.6277 | 0.1083 | 21.3/30.4/37.7% | 3766 ms |
| 40 | RandomForest_JTEXT_ZS | `classical_ml_baseline` | **25.54%** | **15.68%** | 22.41% | 17.07% | 0.5978 | 0.0890 | 16.3/23.4/28.2% | 2967 ms |

## 2. Published EAST Literature SOTA Reference Context

| Study / Method | EAST Supervision | Feats | Lead Rule | Cohort | **OpTPR** | **FPR** | AUROC | `pAUC10` | `TPR@10%` |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| Shen et al. (2026) PPCF Case 1 (Native EAST) | 1,896 EAST | 23 | `[40, 500] ms` | 360 shots | ~95.0% | ~10.0% | 0.9740 | 0.8720 | ~95.0% |
| Zhu et al. (2021) NF (Multi-machine) | 20D + >1k N | ~14 | `>=30 ms` | EAST test | — | — | 0.9590 | — | — |
| Shen et al. (2026) PPCF Case 2 (Few-Shot) | 10 EAST D | 23 | `[40, 500] ms` | 360 shots | ~90–91% | @20% | 0.9570 | 0.8580 | ~89.0% |
| Xue et al. (2026) NF PhyDANet (Few-Shot) | 20 EAST | 23 | `>=30 ms` | EAST test | 87.37% | 10.44% | 0.9475 | — | — |
| Ai et al. (2026) NF E-CAAD (0-Cold Chrono) | 0 upfront | 110+ | `>=20 ms` | 350 shots | 85.88% | 6.15% | — | — | — |
| **`PhysTT-WM-SOTA M3` (Pure Transformer, Ours)** | **0 upfront** | 65+23ch | **`>30 ms`** | `S2_ext2593` (2,593) | **89.10%** | **17.59%** | **0.9292** | **0.6980** | **84.09%** |

## 3. 2x2 Factorial Ablation (`M0..M3`, `H* = 20 ms`, `stride = 5 ms`)

| Mode | Intra WM-TTT | Inter Slow | **OpTPR (>30ms)** | **FPR** | Roll100 MaxFPR | MaxEraFPR | AUROC | `pAUC10` | `TPR@10/15/20%` | TTT Params | `||dW||_2` | Refits | Time |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `M0_frozen` | F | F | **67.39%** | **16.38%** | 32.08% | 22.03% | 0.8262 | 0.4385 | 59.3/65.8/70.0% | 0 | 0.0000 | 0 | 33.7s |
| `M1_intra_wm_ttt_only` | T | F | **71.12%** | **16.25%** | 34.43% | 27.12% | 0.8465 | 0.4581 | 63.1/68.9/73.0% | 69972 | 0.0153 | 0 | 137.0s |
| `M2_inter_only` | F | T | **88.11%** | **17.40%** | 38.46% | 21.58% | 0.9281 | 0.7085 | 83.5/86.9/89.3% | 0 | 0.0000 | 42 | 3229.1s |
| `M3_full_wm_dual` | T | T | **89.10%** | **17.59%** | 38.64% | 22.30% | 0.9292 | 0.6980 | 84.1/87.1/90.7% | 69972 | 0.0009 | 42 | 7547.8s |

## 4. Chronological Deployment Windows (`1-20` -> `1001-2593`)

| Mode | Window | D / N | **OpTPR (>30ms)** | **FPR** | AUROC | `pAUC10` |
|---|---|---:|---:|---:|---:|---:|
| `M0_frozen` | `1-20` | 5/15 | **80.00%** | 53.33% | 0.7600 | 0.2667 |
| `M0_frozen` | `21-50` | 4/26 | **100.00%** | 11.54% | 0.9423 | 0.4231 |
| `M0_frozen` | `51-150` | 39/61 | **53.85%** |  9.84% | 0.7852 | 0.4792 |
| `M0_frozen` | `151-500` | 114/236 | **62.28%** | 13.56% | 0.8393 | 0.4208 |
| `M0_frozen` | `501-1000` | 185/315 | **66.49%** | 17.46% | 0.8460 | 0.5039 |
| `M0_frozen` | `1001-2593` | 671/922 | **69.00%** | 16.70% | 0.8199 | 0.4229 |
| `M1_intra_wm_ttt_only` | `1-20` | 5/15 | **100.00%** | 66.67% | 0.7600 | 0.2667 |
| `M1_intra_wm_ttt_only` | `21-50` | 4/26 | **100.00%** | 11.54% | 0.9423 | 0.4231 |
| `M1_intra_wm_ttt_only` | `51-150` | 39/61 | **58.97%** |  8.20% | 0.8331 | 0.4960 |
| `M1_intra_wm_ttt_only` | `151-500` | 114/236 | **69.30%** | 13.14% | 0.8553 | 0.4148 |
| `M1_intra_wm_ttt_only` | `501-1000` | 185/315 | **69.19%** | 18.41% | 0.8589 | 0.5098 |
| `M1_intra_wm_ttt_only` | `1001-2593` | 671/922 | **72.28%** | 16.16% | 0.8414 | 0.4514 |
| `M2_inter_only` | `1-20` | 5/15 | **20.00%** |  6.67% | 0.7733 | 0.2667 |
| `M2_inter_only` | `21-50` | 4/26 | **100.00%** | 11.54% | 0.9327 | 0.3654 |
| `M2_inter_only` | `51-150` | 39/61 | **74.36%** |  6.56% | 0.9000 | 0.5712 |
| `M2_inter_only` | `151-500` | 114/236 | **90.35%** | 14.41% | 0.9399 | 0.7646 |
| `M2_inter_only` | `501-1000` | 185/315 | **90.27%** | 21.27% | 0.9520 | 0.8128 |
| `M2_inter_only` | `1001-2593` | 671/922 | **88.38%** | 17.90% | 0.9251 | 0.7024 |
| `M3_full_wm_dual` | `1-20` | 5/15 | **40.00%** |  6.67% | 0.8000 | 0.2667 |
| `M3_full_wm_dual` | `21-50` | 4/26 | **100.00%** | 11.54% | 0.9038 | 0.1538 |
| `M3_full_wm_dual` | `51-150` | 39/61 | **74.36%** |  4.92% | 0.9100 | 0.5834 |
| `M3_full_wm_dual` | `151-500` | 114/236 | **90.35%** | 15.68% | 0.9384 | 0.7702 |
| `M3_full_wm_dual` | `501-1000` | 185/315 | **91.35%** | 22.22% | 0.9503 | 0.8006 |
| `M3_full_wm_dual` | `1001-2593` | 671/922 | **89.42%** | 17.68% | 0.9282 | 0.6934 |

## 5. Subgroup Honesty Audit (`M1` Zero-Label vs `M3` Full Dual)

### Era (`E1..E5`)

| Subgroup | D / N | M0 OpTPR / FPR | M1 OpTPR / FPR | M2 OpTPR / FPR | **M3 OpTPR / FPR** | M3 AUROC |
|---|---:|---|---|---|---|---:|
| `E1` | 28/59 | 75.00% / 22.03% | 85.71% / 27.12% | 71.43% / 13.56% | **78.57% / 11.86%** | 0.8596 |
| `E2` | 147/287 | 59.18% / 12.54% | 64.63% / 11.50% | 86.39% / 11.85% | **85.71% / 12.89%** | 0.9333 |
| `E3` | 262/417 | 69.85% / 17.27% | 72.52% / 17.75% | 92.37% / 21.58% | **93.89% / 22.30%** | 0.9615 |
| `E4` | 161/195 | 61.49% / 15.90% | 63.98% / 15.90% | 86.34% / 16.92% | **87.58% / 16.41%** | 0.9222 |
| `E5` | 420/617 | 70.48% / 17.18% | 74.29% / 16.53% | 87.86% / 17.67% | **88.57% / 17.50%** | 0.9217 |

### Plasma Current Band (`ip_band`)

| Subgroup | D / N | M0 OpTPR / FPR | M1 OpTPR / FPR | M2 OpTPR / FPR | **M3 OpTPR / FPR** | M3 AUROC |
|---|---:|---|---|---|---|---:|
| `high` | 240/548 | 65.83% / 16.24% | 72.50% / 16.42% | 87.92% / 13.32% | **89.58% / 13.14%** | 0.9373 |
| `low` | 328/166 | 68.90% / 37.95% | 74.70% / 36.14% | 91.16% / 45.78% | **91.46% / 46.39%** | 0.8786 |
| `mid` | 450/861 | 67.11% / 12.31% | 67.78% / 12.31% | 86.00% / 14.52% | **87.11% / 14.87%** | 0.9281 |

### Toroidal Field Fault (`bt_fault`)

| Subgroup | D / N | M0 OpTPR / FPR | M1 OpTPR / FPR | M2 OpTPR / FPR | **M3 OpTPR / FPR** | M3 AUROC |
|---|---:|---|---|---|---|---:|
| `bt_fault` | 266/418 | 69.55% / 17.22% | 72.18% / 17.70% | 92.11% / 21.53% | **93.61% / 22.25%** | 0.9605 |
| `bt_valid` | 752/1157 | 66.62% / 16.08% | 70.74% / 15.73% | 86.70% / 15.90% | **87.50% / 15.90%** | 0.9214 |

### CIII Impurity Fault (`ciii_fault`)

| Subgroup | D / N | M0 OpTPR / FPR | M1 OpTPR / FPR | M2 OpTPR / FPR | **M3 OpTPR / FPR** | M3 AUROC |
|---|---:|---|---|---|---|---:|
| `ciii_fault` | 142/268 | 66.20% / 17.54% | 70.42% / 18.28% | 91.55% / 22.01% | **91.55% / 23.13%** | 0.9551 |
| `ciii_valid` | 876/1307 | 67.58% / 16.14% | 71.23% / 15.84% | 87.56% / 16.45% | **88.70% / 16.45%** | 0.9269 |

### VDE / Disruption Warning Horizon (`by_adv_time`)

| Subgroup | D / N | M0 OpTPR / FPR | M1 OpTPR / FPR | M2 OpTPR / FPR | **M3 OpTPR / FPR** | M3 AUROC |
|---|---:|---|---|---|---|---:|
| `adv_ge30ms` | 188/0 | 80.32% /   n/a  | 80.32% /   n/a  | 84.57% /   n/a  | **84.57% /   n/a ** |   n/a  |
| `adv_lt30ms` | 207/0 | 44.93% /   n/a  | 49.28% /   n/a  | 79.71% /   n/a  | **80.68% /   n/a ** |   n/a  |
| `no_adv` | 623/0 | 70.95% /   n/a  | 75.60% /   n/a  | 91.97% /   n/a  | **93.26% /   n/a ** |   n/a  |
| `safe` | 0/1575 |   n/a  / 16.38% |   n/a  / 16.25% |   n/a  / 17.40% | **  n/a  / 17.59%** |   n/a  |

## 6. Horizon (`H`) & Stride (`s`) Sensitivity

### 6A. J-TEXT `val` Source Horizon Sweep (0 EAST Peeking)

| Horizon `H` | Stride | M0 OpTPR | M0 AUROC | **M1 OpTPR** | **M1 AUROC** | M1 `pAUC10` | `wm_huber_loss` | Selection Score |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10 ms` | 5 ms | 85.00% | 0.8439 | **88.75%** | **0.8258** | 0.2203 | 2.2010 | 0.9884 |
| `16 ms` | 5 ms | 88.75% | 0.8698 | **90.00%** | **0.8463** | 0.2313 | 2.2529 | 1.0055 |
| `20 ms` **(H*)** | 5 ms | 88.75% | 0.8777 | **91.25%** | **0.8517** | 0.2266 | 2.2760 | 1.0168 |

### 6B. EAST `S2_ext2593` Horizon & Stride Sensitivity

| Variant | `H` | Stride | **OpTPR (>30ms)** | **FPR** | MaxEraFPR | AUROC | `pAUC10` | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `H10_s5_M1` | 10 ms | 5 ms | **71.61%** | **16.25%** | 28.81% | 0.8525 | 0.4564 | 411.5s |
| `H16_s5_M1` | 16 ms | 5 ms | **71.61%** | **15.94%** | 28.81% | 0.8559 | 0.4697 | 403.3s |
| `H20_s5_M1` | 20 ms | 5 ms | **71.12%** | **16.25%** | 27.12% | 0.8465 | 0.4581 | 137.0s |
| `H16_s5_M3` | 16 ms | 5 ms | **88.11%** | **17.97%** | 21.58% | 0.9259 | 0.6861 | 9261.3s |
| `H16_s4_M1` | 16 ms | 4 ms | **70.73%** | **15.81%** | 28.81% | 0.8544 | 0.4633 | 513.5s |
| `H16_s4_M3` | 16 ms | 4 ms | **89.10%** | **17.65%** | 21.10% | 0.9309 | 0.7036 | 10079.9s |

## 7. 23-Channel Pre-Disruption (`[-300, -30] ms`) `20`-ms Physical Residual Top-23 Attribution (`M3_full_wm_dual`)

| Rank | Channel | Physical Group | Disrupt Mean Res | Safe Mean Res | Surge Ratio | Cohen's d | Single-Ch AUROC | Valid D/N |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `ip` | `Mag_Equil` | 0.504 | 0.058 | 8.70x | **+1.410** | 0.8325 | 1018/1575 |
| 2 | `dx_a` | `VDE_Pos` | 0.261 | 0.094 | 2.77x | **+1.379** | 0.7777 | 1018/1575 |
| 3 | `dy_a` | `VDE_Pos` | 0.139 | 0.025 | 5.50x | **+1.173** | 0.7902 | 1018/1575 |
| 4 | `ne_nG` | `Density_Edge` | 0.325 | 0.164 | 1.99x | **+1.085** | 0.6810 | 1018/1575 |
| 5 | `n=1 amplitude` | `MHD_Mode` | 0.113 | 0.039 | 2.94x | **+0.996** | 0.7151 | 1018/1575 |
| 6 | `Z_proxy` | `VDE_Pos` | 0.160 | 0.080 | 1.99x | **+0.892** | 0.5730 | 1018/1575 |
| 7 | `qa_proxy` | `Mag_Equil` | 0.573 | 0.250 | 2.29x | **+0.846** | 0.7502 | 1018/1575 |
| 8 | `v_loop` | `Mag_Equil` | 0.105 | 0.045 | 2.31x | **+0.791** | 0.5341 | 1018/1575 |
| 9 | `xuv_ratio` | `Rad_Impurity` | 0.183 | 0.112 | 1.63x | **+0.720** | 0.5682 | 1018/1575 |
| 10 | `xuv_var` | `Rad_Impurity` | 0.298 | 0.178 | 1.67x | **+0.688** | 0.6411 | 1018/1575 |
| 11 | `sxr_mean` | `Rad_Impurity` | 0.358 | 0.254 | 1.41x | **+0.677** | 0.5041 | 1018/1575 |
| 12 | `xuv_skew` | `Rad_Impurity` | 0.214 | 0.140 | 1.53x | **+0.660** | 0.5803 | 1018/1575 |
| 13 | `Mir_avg_amp` | `MHD_Mode` | 0.215 | 0.115 | 1.87x | **+0.644** | 0.6915 | 993/1401 |
| 14 | `sxr_skew` | `Rad_Impurity` | 0.083 | 0.047 | 1.78x | **+0.603** | 0.5932 | 1018/1575 |
| 15 | `sxr_var` | `Rad_Impurity` | 0.288 | 0.194 | 1.48x | **+0.584** | 0.5447 | 1018/1575 |
| 16 | `sxr_kurt` | `Rad_Impurity` | 0.103 | 0.061 | 1.67x | **+0.570** | 0.6134 | 1018/1575 |
| 17 | `Mir_VV` | `MHD_Mode` | 0.058 | 0.026 | 2.23x | **+0.543** | 0.6207 | 1018/1575 |
| 18 | `CIII` | `Rad_Impurity` | 0.148 | 0.102 | 1.45x | **+0.532** | 0.6575 | 876/1307 |
| 19 | `xuv_kurt` | `Rad_Impurity` | 0.202 | 0.150 | 1.34x | **+0.463** | 0.5850 | 1018/1575 |
| 20 | `MNM` | `MHD_Mode` | 0.279 | 0.205 | 1.36x | **+0.402** | 0.5885 | 992/1401 |
| 21 | `Mir_avg_fre` | `MHD_Mode` | 0.218 | 0.169 | 1.29x | **+0.289** | 0.6123 | 993/1401 |
| 22 | `mode_number_n` | `MHD_Mode` | 0.033 | 0.031 | 1.06x | **+0.034** | 0.5339 | 370/438 |
| 23 | `Bt` | `Mag_Equil` | 0.373 | 0.384 | 0.97x | **-0.018** | 0.3880 | 1018/1575 |

## 8. Cryptographic Ledger & Causality Verification

| Run | Verified | 0 Forbidden Keys | Raw-HDF5 Decimal | Shots | `issued` SHA-256 (prefix) | `scored` SHA-256 (prefix) |
|---|:---:|:---:|:---:|---:|---|---|
| `M0_frozen` | `True` | `True` | `True` | 2593 | `31b5d7ecbf5ddff9` | `ffcff304baa7bb05` |
| `M1_intra_wm_ttt_only` | `True` | `True` | `True` | 2593 | `9b81b48d9970669a` | `94dc6026b5143741` |
| `M2_inter_only` | `True` | `True` | `True` | 2593 | `df79d52754ee0966` | `a3cfb7ca17cf86f1` |
| `M3_full_wm_dual` | `True` | `True` | `True` | 2593 | `933a19d553133624` | `8f111b17c42fe4ff` |
| `H10_s5_M1` | `True` | `True` | `True` | 2593 | `e72ca36bad5a01fb` | `551745a320b9050a` |
| `H16_s5_M1` | `True` | `True` | `True` | 2593 | `5780cb32ee0cc4b7` | `4ae9d848097ef8b8` |
| `H20_s5_M1` | `True` | `True` | `True` | 2593 | `9b81b48d9970669a` | `94dc6026b5143741` |
| `H16_s5_M3` | `True` | `True` | `True` | 2593 | `cafb585657fefd4e` | `1906480fba39bae4` |
| `H16_s4_M1` | `True` | `True` | `True` | 2593 | `d6d626dff1560bf6` | `0bb9c379d8e9c68f` |
| `H16_s4_M3` | `True` | `True` | `True` | 2593 | `dbc3b19767cbafdb` | `637cdb9d39f27e5e` |

## 9. Generated Artifacts

- `results_transformer_v8_wm/locked_config_phystt_wm.json`
- `results_transformer_v8_wm/source_horizon_sweep.json`
- `results_transformer_v8_wm/s2_m0_m1_gate.json`
- `results_transformer_v8_wm/s2_ext2593_wm_ablation.json`
- `results_transformer_v8_wm/plots/wm_s2_all_methods_vs_trees.png`
- `results_transformer_v8_wm/plots/wm_s2_2x2_ablation_and_coldstart.png`
- `results_transformer_v8_wm/plots/wm_s2_horizon_sensitivity.png`
- `results_transformer_v8_wm/plots/wm_s2_23ch_residual_attribution.png`

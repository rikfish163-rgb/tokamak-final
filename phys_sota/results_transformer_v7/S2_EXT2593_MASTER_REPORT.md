# `S2_ext2593` (2,593 EAST Shots) Master Benchmark Report — All Methods & Ablations

## 1. All Methods Comparison (`S2_ext2593`: 1,018D / 1,575N, >30 ms)

| Method / Variant | Category | OpTPR (>30ms) | FPR | Roll100 MaxFPR | MaxEraFPR | AUROC | `pAUC10` | `TPR@10/15/20%` | Med Lead |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `Fusion_r6b_PhysTT_v4_PLE` | historical_fusion | **90.18%** | 15.17% | 28.00% | 16.41% | **0.9383** | 0.7120 | 84.5/88.8/91.2% | 1496 ms |
| `Fusion_r6b_PhysTT_v3` | historical_fusion | **89.78%** | 15.17% | 28.00% | 15.90% | **0.9385** | 0.7137 | 84.8/89.1/91.1% | 1640 ms |
| `Fusion_r6_PhysTT_v4_PLE` | historical_fusion | **89.78%** | 14.92% | 27.91% | 15.90% | **0.9374** | 0.7074 | 83.6/88.2/91.0% | 1436 ms |
| `Fusion_r6b_PhysTT_v5_fixed` | historical_fusion | **89.49%** | 16.51% | 33.93% | 17.99% | **0.9382** | 0.7086 | 84.6/88.6/90.9% | 1271 ms |
| `r6b_sota` | historical_phys_sota_tree | **89.39%** | 16.57% | 33.93% | 18.23% | **0.9385** | 0.7135 | 84.5/89.0/91.3% | 1343 ms |
| `Fusion_r6_PhysTT_v3` | historical_fusion | **89.39%** | 15.11% | 28.33% | 16.05% | **0.9373** | 0.7084 | 83.8/88.4/91.0% | 1630 ms |
| `AdaptiveTransfer_v3_Final` | historical_adaptive_transfer | **89.10%** | 16.51% | 31.25% | 18.64% | **0.9394** | 0.6977 | 84.4/89.4/91.9% | 984 ms |
| `**Fusion v7 (A3_full_dual)**` | v7_sota | **89.00%** | 16.51% | 31.58% | 17.75% | **0.9358** | 0.7157 | 84.6/88.7/90.5% | 1279 ms |
| `r2_gen` | historical_phys_sota_tree | **88.90%** | 16.25% | 28.26% | 17.51% | **0.9395** | 0.7085 | 84.9/88.5/92.0% | 1478 ms |
| `r6_sota` | historical_phys_sota_tree | **88.80%** | 16.13% | 39.29% | 18.71% | **0.9375** | 0.7083 | 83.7/88.2/91.2% | 1346 ms |
| `r5_sota` | historical_phys_sota_tree | **88.31%** | 15.62% | 25.49% | 16.41% | **0.9391** | 0.7144 | 84.0/89.4/91.7% | 1330 ms |
| `r4_rsi_sota` | historical_phys_sota_tree | **87.52%** | 16.70% | 28.81% | 18.47% | **0.9329** | 0.6871 | 83.3/87.7/90.7% | 1396 ms |
| `Fusion_r6b_PhysTT_v6_adaptive` | historical_fusion | **87.33%** | 16.32% | 33.96% | 17.51% | **0.9315** | 0.6925 | 82.7/86.5/89.0% | 1173 ms |
| `PhysTT_v6` | historical_transformer | **87.03%** | 16.83% | 34.43% | 18.71% | **0.9239** | 0.6740 | 82.4/86.2/88.2% | 1112 ms |
| `**PhysTT-v7 (R5 standalone)**` | v7_sota | **86.15%** | 16.83% | 33.96% | 20.34% | **0.9200** | 0.6746 | 82.7/85.8/87.4% | 1073 ms |
| `phys_sota_r1` | historical_phys_sota_tree | **85.85%** | 15.81% | 27.27% | 17.44% | **0.9334** | 0.7028 | 82.3/86.5/89.3% | 1234 ms |
| `r3_true_transfer` | historical_phys_sota_tree | **85.66%** | 16.06% | 26.67% | 17.03% | **0.9253** | 0.6539 | 82.8/85.9/88.7% | 1120 ms |
| `LightGBM_SCORAL` | gbdt_transfer_baseline | **84.09%** | 17.97% | 45.83% | 20.62% | **0.8970** | 0.5374 | 73.5/79.8/84.5% | 826 ms |
| `AdaptiveTransfer_v2_PerBandFair` | historical_adaptive_transfer | **83.69%** | 14.86% | 34.69% | 22.03% | **0.9437** | 0.7155 | 84.8/89.7/91.7% | 707 ms |
| `RandomForest_ChronoOnline` | classical_ml_baseline | **83.69%** | 17.33% | 38.64% | 18.94% | **0.9106** | 0.5911 | 76.1/81.8/86.1% | 1011 ms |
| `LightGBM_EAST_Scratch` | gbdt_transfer_baseline | **83.40%** | 17.84% | 42.11% | 23.73% | **0.9034** | 0.5801 | 75.7/82.1/86.1% | 827 ms |
| `PhysTT_v5` | historical_transformer | **83.20%** | 16.95% | 36.84% | 22.03% | **0.9099** | 0.6040 | 75.6/81.9/86.1% | 902 ms |
| `LogReg_ChronoOnline` | classical_ml_baseline | **79.47%** | 14.98% | 36.21% | 22.03% | **0.8855** | 0.5091 | 73.7/78.5/82.9% | 657 ms |
| `PhysTT_v3` | historical_transformer | **78.68%** | 14.54% | 32.69% | 16.55% | **0.8821** | 0.4564 | 69.1/78.7/82.5% | 1066 ms |
| `old7_orig` | historical_prior_baseline | **77.70%** | 15.81% | 29.00% | 18.64% | **0.8829** |   n/a  | 68.2/75.9/82.5% | 419 ms |
| `MLP_ChronoOnline` | deep_learning_tabular_baseline | **77.21%** | 15.56% | 35.09% | 18.47% | **0.8831** | 0.4520 | 69.9/77.4/82.5% | 634 ms |
| `PhysTT_v4_PLE` | historical_transformer | **75.44%** | 14.98% | 33.33% | 16.69% | **0.8830** | 0.4959 | 66.7/74.0/80.9% | 640 ms |
| `cand17_exp_decay_a008` | historical_prior_baseline | **73.48%** |  8.44% | 21.00% | 35.59% | **0.9231** |   n/a  | 80.9/85.4/88.3% | 386 ms |
| `LogReg_JTEXT_ZS` | classical_ml_baseline | **48.62%** | 14.86% | 35.85% | 17.50% | **0.7593** | 0.1784 | 36.2/47.5/57.7% | 2086 ms |
| `CausalTCNGRU_ChronoOnline` | deep_learning_sequence_baseline | **45.48%** | 17.02% | 30.51% | 19.66% | **0.7574** | 0.1010 | 20.9/33.4/46.7% | 2340 ms |
| `MLP_JTEXT_ZS` | deep_learning_tabular_baseline | **44.30%** | 15.94% | 30.77% | 16.86% | **0.6889** | 0.1900 | 34.9/44.9/50.7% | 2266 ms |
| `ECAADAutoencoder` | unsupervised_anomaly_baseline | **41.06%** | 16.00% | 26.98% | 20.34% | **0.6876** | 0.1872 | 31.2/38.5/46.1% | 281 ms |
| `frozen17_source_a008` | historical_prior_baseline | **35.27%** |  7.81% | 21.00% | 35.59% | **0.7829** |   n/a  | 43.5/53.5/59.5% | 239 ms |
| `LightGBM_JTEXT_ZS` | gbdt_transfer_baseline | **31.63%** | 15.49% | 27.78% | 16.86% | **0.6302** | 0.1541 | 24.0/30.6/36.2% | 3250 ms |
| `CausalTCNGRU_JTEXT_ZS` | deep_learning_sequence_baseline | **28.98%** | 15.30% | 24.56% | 16.41% | **0.6277** | 0.1083 | 21.3/30.4/37.7% | 3766 ms |
| `RandomForest_JTEXT_ZS` | classical_ml_baseline | **25.54%** | 15.68% | 22.41% | 17.07% | **0.5978** | 0.0890 | 16.3/23.4/28.2% | 2967 ms |

## 2. Suite 1 — Fusion v7 Decoupling Ablation (`A0..A5`)

| Cell | OpTPR (>30ms) | FPR | MaxEraFPR | AUROC | `pAUC10` |
|---|---:|---:|---:|---:|---:|
| `A0_base` | **72.40%** | 15.11% | 15.83% | **0.8691** | 0.5120 |
| `A1a_intra_neural_only` | **72.79%** | 15.37% | 16.07% | **0.8708** | 0.5108 |
| `A1b_intra_w_only` | **72.59%** | 15.11% | 16.07% | **0.8695** | 0.5130 |
| `A1_intra_only` | **72.89%** | 15.37% | 16.07% | **0.8713** | 0.5127 |
| `A2_inter_only` | **89.19%** | 16.89% | 17.99% | **0.9355** | 0.7061 |
| `A4_neural_only_fixed_w` | **88.90%** | 16.44% | 18.47% | **0.9378** | 0.7237 |
| `A5_fusion_w_only_frozen_net` | **72.40%** | 15.24% | 16.07% | **0.8688** | 0.5083 |
| `A3_full_dual` | **89.00%** | 16.51% | 17.75% | **0.9358** | 0.7157 |

## 3. Suite 2 — `PhysTT-v7` 7-Rung Ablation (`R0..R5`)

| Rung | OpTPR (>30ms) | FPR | MaxEraFPR | AUROC | `pAUC10` |
|---|---:|---:|---:|---:|---:|
| `R0_east_only` | **65.42%** | 10.98% | 16.95% | **0.8718** | 0.5027 |
| `R1_jtext_frozen` | **72.40%** | 15.81% | 23.73% | **0.8606** | 0.5003 |
| `R2_jtext_plus_intra_only` | **76.03%** | 15.49% | 30.51% | **0.8719** | 0.5172 |
| `R3_jtext_plus_rsi_inter_only` | **87.62%** | 18.67% | 20.51% | **0.9193** | 0.6476 |
| `R4_jtext_intra_plus_rsi_head_only` | **86.05%** | 17.33% | 20.34% | **0.9195** | 0.6630 |
| `R5a_full_no_intra` | **87.13%** | 17.52% | 20.51% | **0.9172** | 0.6509 |
| `R5_full_phystt` | **86.15%** | 16.83% | 20.34% | **0.9200** | 0.6746 |

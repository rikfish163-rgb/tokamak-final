# `PhysTT-FastSlow` & Heterogeneous Dual-Family Fusion (`phystt_v6_sota`): RTX 3070 CUDA SOTA Report

- **Architecture:** 6-Layer Physics-Informed Dual-Timescale Transfer Transformer (`PhysTT-FastSlow`, `d_model=64, n_heads=4, L=32`, `phys65_v5`, `N_features=65`): Frozen J-TEXT Backbone (L0–L2 + Block-2 `W_0`) + Layer 3 Delayed-Arrival Fast-Weight Bridge (`H=20ms` FIFO + Joseph-SPD `r=8` + Risk-Directed FiLM + Surprise, S0-only) + Layer 4 Inter-Shot Slow LoRA (`r=8, B=0`) + Layer 5 Multi-Horizon Monotone Skip Head + `T6_smooth_oof_logit_pid`
- **Locked Config SHA-256:** `4bc1988fea372b99254255ef3772d01e4e3e2708e62daac8f0080454ce5269fc`
- **Strict Causality & Immutability Check:** cross-shot exact = `True`, intra-shot max diff = `8.49e-07`, fast hygiene violations = `0`, Frozen J-TEXT Backbone SHA-256 immutable = `True`, exact component additivity err = `2.22e-16`
- **Standalone `PhysTT-FastSlow` SOTA Scorecard:** **5 / 27 PASSED**
- **Strictly Causal Adaptive Dual-Family Waveform Fusion (Zero-Target-Tuning Hedge w_tt(k)) (`adaptive w_tt(k), w_init=0.35 + PhysTree r6b_sota`) Scorecard:** **7 / 27 PASSED** (evaluated on `dev421`, `balanced360`, `S4_test723_cold`, `S1_unseen2172`, `S2_ext2593`, `S3_all2953`, & `EAST -> J-TEXT`)

## 1. Head-to-Head: `PhysTT-FastSlow` (Neural) vs. `PhysTree r6b_sota` (GBDT) vs. Dual-Family Fusion

| Stream | Model Family | Op TPR (>30ms) | FPR | Roll100 Max FPR | Timely AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead | JT Share |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `S3_all2953` | PhysTree `r6b_sota` | **89.65%** | 17.04% | 40.74% | **0.9360** | **0.6928** | 83.1/88.1/91.6% | 1086 ms | 41.85% |
| `S3_all2953` | `PhysTT-FastSlow` (CUDA) | **86.64%** | 18.18% | 38.00% | **0.9189** | **0.6816** | 81.5/84.4/86.5% | 866 ms | 34.41% |
| `S3_all2953` | **Dual-Family Fusion (strict 5ms adaptive w_tt(k))** | **88.65%** | 16.92% | 37.04% | **0.9256** | **0.6874** | 84.1/87.7/89.9% | 915 ms | 37.44% |
| `S1_unseen2172` | PhysTree `r6b_sota` | **91.03%** | 16.55% | 37.04% | **0.9449** | **0.7150** | 85.9/89.6/92.2% | 1432 ms | 43.23% |
| `S1_unseen2172` | `PhysTT-FastSlow` (CUDA) | **88.59%** | 16.39% | 37.78% | **0.9305** | **0.6808** | 83.9/87.2/89.0% | 1245 ms | 35.52% |
| `S1_unseen2172` | **Dual-Family Fusion (strict 5ms adaptive w_tt(k))** | **89.70%** | 16.08% | 33.33% | **0.9395** | **0.6944** | 84.6/88.8/91.4% | 1314 ms | 38.80% |
| `S2_ext2593` | PhysTree `r6b_sota` | **89.39%** | 16.57% | 33.93% | **0.9385** | **0.7135** | 84.5/89.0/91.3% | 1343 ms | 41.75% |
| `S2_ext2593` | `PhysTT-FastSlow` (CUDA) | **87.03%** | 16.83% | 34.43% | **0.9239** | **0.6740** | 82.4/86.2/88.2% | 1112 ms | 34.88% |
| `S2_ext2593` | **Dual-Family Fusion (strict 5ms adaptive w_tt(k))** | **87.33%** | 16.32% | 33.96% | **0.9315** | **0.6925** | 82.7/86.5/89.0% | 1173 ms | 37.91% |
| `balanced360` | PhysTree `r6b_sota` | **86.67%** | 15.00% | 31.58% | **0.9161** | **0.5716** | 82.2/86.1/90.6% | 231 ms | 56.20% |
| `balanced360` | `PhysTT-FastSlow` (CUDA) | **80.56%** | 16.11% | 31.58% | **0.8931** | **0.4719** | 68.3/76.7/84.4% | 184 ms | 36.54% |
| `balanced360` | **Dual-Family Fusion (strict 5ms adaptive w_tt(k))** | **83.33%** | 12.22% | 21.05% | **0.8867** | **0.5596** | 80.6/85.0/86.7% | 234 ms | 47.21% |
| `S4_test723_cold` | PhysTree `r6b_sota` | **84.29%** | 16.54% | 28.57% | **0.9121** | **0.6275** | 77.5/83.8/85.3% | 207 ms | 48.31% |
| `S4_test723_cold` | `PhysTT-FastSlow` (CUDA) | **80.63%** | 17.29% | 36.11% | **0.8918** | **0.5802** | 71.7/77.0/80.6% | 201 ms | 35.38% |
| `S4_test723_cold` | **Dual-Family Fusion (strict 5ms adaptive w_tt(k))** | **85.86%** | 16.35% | 30.88% | **0.9165** | **0.6805** | 81.7/84.3/88.0% | 189 ms | 43.13% |
| `dev421` | PhysTree `r6b_sota` | **77.39%** | 14.71% | 25.00% | **0.8674** | **0.6159** | 71.3/76.5/79.1% | 277 ms | 47.69% |
| `dev421` | `PhysTT-FastSlow` (CUDA) | **76.52%** | 15.69% | 29.31% | **0.8507** | **0.5025** | 62.6/71.3/77.4% | 440 ms | 34.29% |
| `dev421` | **Dual-Family Fusion (strict 5ms adaptive w_tt(k))** | **75.65%** | 14.05% | 24.59% | **0.8771** | **0.5785** | 72.2/80.9/82.6% | 383 ms | 41.83% |

## 2B. Development `dev421` 7-Rung Ablation

| Rung | JT Core | L3 Fast Intra | L4 Slow LoRA | L5 Slow Head | Op TPR (>30ms) | FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | JT Share | Gap |
|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---|---:|---:|
| `R0_east_only` | No | No | Yes | Yes | **59.13%** | 11.76% | **0.8136** | 0.4222 | 57.4/62.6/69.6% |  0.00% |   n/a  |
| `R1_jtext_frozen` | Yes | No | No | No | **70.43%** | 16.67% | **0.8118** | 0.4510 | 58.3/65.2/72.2% | 100.00% |   n/a  |
| `R2_jtext_plus_intra_only` | Yes | Yes | No | No | **69.57%** | 16.67% | **0.8172** | 0.4816 | 61.7/68.7/72.2% | 76.18% |   n/a  |
| `R3_jtext_plus_rsi_inter_only` | Yes | No | Yes | Yes | **71.30%** | 17.97% | **0.8282** | 0.4420 | 60.0/67.8/73.9% | 36.70% | 0.0674 |
| `R4_jtext_intra_plus_rsi_head_only` | Yes | Yes | No | Yes | **71.30%** | 15.69% | **0.8230** | 0.4731 | 60.9/67.0/71.3% | 34.46% | 0.0605 |
| `R5a_full_no_intra` | Yes | No | Yes | Yes | **73.91%** | 15.69% | **0.8442** | 0.4566 | 63.5/71.3/77.4% | 36.14% | 0.0569 |
| `R5_full_phystt` | Yes | Yes | Yes | Yes | **73.04%** | 14.71% | **0.8399** | 0.5028 | 64.3/72.2/74.8% | 34.40% | 0.0685 |

- **Ablation Deltas:** `R5 - R0` = `+0.0263` AUC (`+13.91 pp` OpTPR) | **L3 Fast Intra solo (`R2 - R1`, 0 labels)** = `+0.0054` AUC (`-0.87 pp` OpTPR) | **L4 Inter-Shot RSI (`R3 - R1`)** = `+0.0164` AUC | **L3 Intra on top of Full R5 (`R5 - R5a`)** = `-0.0043` AUC (`-0.87 pp` OpTPR).

## 3. Full Chronological `S3_all2953` 7-Window Progression (`Shots 1-20` -> `2001-2953`)

| `S3_all2953` Window | D / N | PhysTT Op TPR | PhysTT FPR | PhysTT AUROC | PhysTT `pAUC10` |
|---|---:|---:|---:|---:|---:|
| `Shots 1-20` | 4/16 | **100.00%** | 31.25% | **0.8125** | 0.3438 |
| `Shots 21-50` | 4/26 | **100.00%** | 11.54% | **0.9231** | 0.3077 |
| `Shots 51-150` | 36/64 | **80.56%** |  7.81% | **0.9253** | 0.6241 |
| `Shots 151-500` | 120/230 | **85.00%** | 15.22% | **0.9193** | 0.6293 |
| `Shots 501-1000` | 177/323 | **89.27%** | 20.43% | **0.9343** | 0.7446 |
| `Shots 1001-2000` | 467/533 | **88.22%** | 20.08% | **0.9212** | 0.7257 |
| `Shots 2001-2953` | 390/563 | **84.36%** | 17.41% | **0.9106** | 0.6670 |

## 4. All Locked `PhysTT-FastSlow` Streams (incl. `trim3s` & `warm_sup110`)

| Stream | D / N | Op TPR (>30ms) | FPR | Roll100 Max FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead | Time | VRAM |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `dev421` | 115/306 | **76.52%** | 15.69% | 29.31% | **0.8507** | 0.5025 | 62.6/71.3/77.4% | 440 ms | 83.3s | 2104 MB |
| `balanced360` | 180/180 | **80.56%** | 16.11% | 31.58% | **0.8931** | 0.4719 | 68.3/76.7/84.4% | 184 ms | 63.9s | 1730 MB |
| `S4_test723_cold` | 191/532 | **80.63%** | 17.29% | 36.11% | **0.8918** | 0.5802 | 71.7/77.0/80.6% | 201 ms | 173.3s | 2648 MB |
| `S1_unseen2172` | 903/1269 | **88.59%** | 16.39% | 37.78% | **0.9305** | 0.6808 | 83.9/87.2/89.0% | 1245 ms | 830.1s | 3090 MB |
| `S2_ext2593` | 1018/1575 | **87.03%** | 16.83% | 34.43% | **0.9239** | 0.6740 | 82.4/86.2/88.2% | 1112 ms | 11761.5s | 0 MB |
| `S3_all2953` | 1198/1755 | **86.64%** | 18.18% | 38.00% | **0.9189** | 0.6816 | 81.5/84.4/86.5% | 866 ms | 1725.5s | 3313 MB |

### Era & Provenance Breakdown (`S3_all2953`)
- **`TV_TEST_only` (`651D / 1755N`):** Op TPR = **83.10%**, FPR = **18.18%**, AUROC = `0.8961`, `pAUC10` = `0.6533`.

| Era | D / N | Op TPR | FPR | AUROC | `pAUC10` |
|---|---:|---:|---:|---:|---:|
| `E1` | 28/66 | 96.43% | 19.70% | 0.9004 | 0.3885 |
| `E2` | 173/329 | 83.82% | 12.77% | 0.9268 | 0.6678 |
| `E3` | 329/463 | 91.79% | 20.73% | 0.9469 | 0.8005 |
| `E4` | 186/217 | 80.11% | 19.82% | 0.8789 | 0.6324 |
| `E5` | 482/680 | 86.10% | 18.38% | 0.9138 | 0.6615 |

### Era & Provenance Breakdown (`S1_unseen2172`)
- **`TV_TEST_only` (`356D / 1269N`):** Op TPR = **84.27%**, FPR = **16.39%**, AUROC = `0.9018`, `pAUC10` = `0.6284`.

| Era | D / N | Op TPR | FPR | AUROC | `pAUC10` |
|---|---:|---:|---:|---:|---:|
| `E1` | 25/47 | 96.00% | 23.40% | 0.8987 | 0.3966 |
| `E2` | 128/229 | 84.38% | 12.66% | 0.9315 | 0.6968 |
| `E3` | 227/350 | 94.71% | 17.43% | 0.9620 | 0.8298 |
| `E4` | 147/148 | 85.03% | 17.57% | 0.9131 | 0.6765 |
| `E5` | 376/495 | 87.23% | 16.36% | 0.9232 | 0.6479 |

## 5. Cross-Tokamak Generalization Proofs (Zero Retuning)

### 5.1 Bidirectional Reverse Transfer (`EAST -> J-TEXT TEST220`, 0-Cold-Start)

| Model & Deadline | Op TPR | FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead |
|---|---:|---:|---:|---:|---|---:|
| `PhysTT-FastSlow (gt10ms)` | **43.64%** | 15.45% | **0.7188** | 0.2066 | 38.2/46.4/53.6% | 108 ms |
| `PhysTT-FastSlow (gt10ms_frozen_zs)` | **31.82%** | 10.00% | **0.6502** | 0.1562 | 22.7/39.1/43.6% | 78 ms |
| `PhysTT-FastSlow (gt30ms)` | **38.18%** | 14.55% | **0.6686** | 0.1463 | 30.9/38.2/40.9% | 145 ms |
| `PhysTT-FastSlow (gt30ms_frozen_zs)` | **26.36%** | 10.00% | **0.5914** | 0.1157 | 16.4/30.9/35.5% | 110 ms |
| **`Dual-Family Fusion (gt10ms)`** | **63.64%** | 12.73% | **0.8017** | **0.4140** | 54.5/60.9/73.6% | 118 ms |
| **`Dual-Family Fusion (gt30ms)`** | **55.45%** | 11.82% | **0.7679** | **0.2835** | 44.5/59.1/67.3% | 146 ms |
| `PhysTree r6b_sota (gt10ms)` | 56.36% | 12.73% | 0.8050 | 0.3603 | — | — |
| `PhysTree r6b_sota (gt30ms)` | 45.45% | 12.73% | 0.7512 | 0.2694 | — | — |

### 5.2 Stripped-Diagnostic Stress Test (`EAST balanced360`, Zero Retuning)

| Diagnostic Config | Op TPR (>30ms) | FPR | AUROC | `pAUC10(Shen)` | `TPR@15/20%` |
|---|---:|---:|---:|---:|---|
| `full_diagnostics` | **81.11%** | 15.56% | 0.8958 | 0.5046 | 79.4/84.4% |
| `no_CIII_100pct` | **80.00%** | 13.89% | 0.8967 | 0.5130 | 79.4/87.2% |
| `no_Bt_100pct` | **80.56%** | 14.44% | 0.8985 | 0.5093 | 77.2/84.4% |
| `no_Mir_avg_100pct` | **77.78%** | 15.56% | 0.8802 | 0.5043 | 76.7/81.1% |

## 6. Sealed Artifacts & Publication Figures

- **Plots:** `code/phys_sota/results_transformer_v6/plots/phystt_r0_5_ablation.png`, `code/phys_sota/results_transformer_v6/plots/phystt_5x5_cross_pathway_attn.png`, `code/phys_sota/results_transformer_v6/plots/phystt_fast_slow_dynamics.png`, `code/phys_sota/results_transformer_v6/plots/phystt_vs_r6_vs_fusion_roc.png`, `code/phys_sota/results_transformer_v6/plots/phystt_chronology_7win_era.png`
- **SHA-256 Sealed Ledgers & Manifest:** `code/phys_sota/results_transformer_v6/MANIFEST_phystt_v6_sota.json`, `code/phys_sota/results_transformer_v6/ledgers_phystt_v6_sota/`, `code/phys_sota/results_transformer_v6/ledgers_fusion_r6b_phystt_v6_sota_adaptive/`

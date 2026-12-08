# `PhysTT-FastSlow` & Heterogeneous Dual-Family Fusion (`phystt_v5_sota`): RTX 3070 CUDA SOTA Report

- **Architecture:** 6-Layer Physics-Informed Dual-Timescale Transfer Transformer (`PhysTT-FastSlow`, `d_model=64, n_heads=4, L=32`, `phys65_v5`, `N_features=65`): Frozen J-TEXT Backbone (L0–L2 + Block-2 `W_0`) + Layer 3 Delayed-Arrival Fast-Weight Bridge (`H=20ms` FIFO + Joseph-SPD `r=8` + Risk-Directed FiLM + Surprise, S0-only) + Layer 4 Inter-Shot Slow LoRA (`r=8, B=0`) + Layer 5 Multi-Horizon Monotone Skip Head + `T6_smooth_oof_logit_pid`
- **Locked Config SHA-256:** `d0f27da718f81b36f429c2a382641deeb5f3b6955d14a03b67f974478b46851c`
- **Strict Causality & Immutability Check:** cross-shot exact = `True`, intra-shot max diff = `8.49e-07`, fast hygiene violations = `0`, Frozen J-TEXT Backbone SHA-256 immutable = `True`, exact component additivity err = `2.22e-16`
- **Standalone `PhysTT-FastSlow` SOTA Scorecard:** **4 / 27 PASSED**
- **Strictly Causal Dual-Family Waveform Fusion (`0.14 PhysTT + 0.86 PhysTree r6b_sota`) Scorecard:** **7 / 27 PASSED** (evaluated on `dev421`, `balanced360`, `S4_test723_cold`, `S1_unseen2172`, `S2_ext2593`, `S3_all2953`, & `EAST -> J-TEXT`)

## 1. Head-to-Head: `PhysTT-FastSlow` (Neural) vs. `PhysTree r6b_sota` (GBDT) vs. Dual-Family Fusion

| Stream | Model Family | Op TPR (>30ms) | FPR | Roll100 Max FPR | Timely AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead | JT Share |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `S3_all2953` | PhysTree `r6b_sota` | **89.65%** | 17.04% | 40.74% | **0.9360** | **0.6928** | 83.1/88.1/91.6% | 1086 ms | 41.85% |
| `S3_all2953` | `PhysTT-FastSlow` (CUDA) | **82.47%** | 16.75% | 35.29% | **0.9054** | **0.5970** | 74.3/81.3/85.4% | 677 ms | 42.66% |
| `S3_all2953` | **Dual-Family Fusion (cross-shot ledger)** | **89.07%** | 16.18% | 34.04% | **0.9355** | **0.6946** | 83.6/88.6/90.8% | 1034 ms | 42.20% |
| `S1_unseen2172` | PhysTree `r6b_sota` | **91.03%** | 16.55% | 37.04% | **0.9449** | **0.7150** | 85.9/89.6/92.2% | 1432 ms | 43.23% |
| `S1_unseen2172` | `PhysTT-FastSlow` (CUDA) | **84.05%** | 17.18% | 37.04% | **0.9158** | **0.6141** | 76.1/81.9/86.5% | 1025 ms | 41.45% |
| `S1_unseen2172` | **Dual-Family Fusion (cross-shot ledger)** | **90.59%** | 16.78% | 31.48% | **0.9431** | **0.7044** | 85.7/88.8/92.5% | 1429 ms | 43.04% |
| `S2_ext2593` | PhysTree `r6b_sota` | **89.39%** | 16.57% | 33.93% | **0.9385** | **0.7135** | 84.5/89.0/91.3% | 1343 ms | 41.75% |
| `S2_ext2593` | `PhysTT-FastSlow` (CUDA) | **83.20%** | 16.95% | 36.84% | **0.9099** | **0.6040** | 75.6/81.9/86.1% | 902 ms | 42.10% |
| `S2_ext2593` | **Dual-Family Fusion (cross-shot ledger)** | **89.49%** | 16.51% | 33.93% | **0.9382** | **0.7086** | 84.6/88.6/90.9% | 1271 ms | 41.99% |
| `balanced360` | PhysTree `r6b_sota` | **86.67%** | 15.00% | 31.58% | **0.9161** | **0.5716** | 82.2/86.1/90.6% | 231 ms | 56.20% |
| `balanced360` | `PhysTT-FastSlow` (CUDA) | **81.67%** | 16.11% | 26.32% | **0.9020** | **0.5762** | 66.1/78.9/83.3% | 189 ms | 40.31% |
| `balanced360` | **Dual-Family Fusion (cross-shot ledger)** | **85.56%** | 13.89% | 28.95% | **0.9181** | **0.6265** | 80.0/85.0/88.3% | 236 ms | 53.92% |
| `S4_test723_cold` | PhysTree `r6b_sota` | **84.29%** | 16.54% | 28.57% | **0.9121** | **0.6275** | 77.5/83.8/85.3% | 207 ms | 48.31% |
| `S4_test723_cold` | `PhysTT-FastSlow` (CUDA) | **79.06%** | 17.67% | 32.31% | **0.8921** | **0.5556** | 65.4/71.2/81.7% | 186 ms | 37.33% |
| `S4_test723_cold` | **Dual-Family Fusion (cross-shot ledger)** | **85.86%** | 15.79% | 25.40% | **0.9141** | **0.6589** | 81.2/85.3/86.9% | 212 ms | 46.91% |
| `dev421` | PhysTree `r6b_sota` | **77.39%** | 14.71% | 25.00% | **0.8674** | **0.6159** | 71.3/76.5/79.1% | 277 ms | 47.69% |
| `dev421` | `PhysTT-FastSlow` (CUDA) | **68.70%** | 15.69% | 23.73% | **0.8246** | **0.4321** | 57.4/68.7/72.2% | 254 ms | 35.54% |
| `dev421` | **Dual-Family Fusion (cross-shot ledger)** | **77.39%** | 15.03% | 22.03% | **0.8737** | **0.6097** | 73.0/77.4/80.9% | 309 ms | 46.51% |

## 2B. Development `dev421` 7-Rung Ablation

| Rung | JT Core | L3 Fast Intra | L4 Slow LoRA | L5 Slow Head | Op TPR (>30ms) | FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | JT Share | Gap |
|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---|---:|---:|
| `R0_east_only` | No | No | Yes | Yes | **60.87%** | 12.75% | **0.8120** | 0.4202 | 59.1/63.5/68.7% |  0.00% |   n/a  |
| `R1_jtext_frozen` | Yes | No | No | No | **70.43%** | 16.67% | **0.8118** | 0.4510 | 58.3/65.2/72.2% | 100.00% |   n/a  |
| `R2_jtext_plus_intra_only` | Yes | Yes | No | No | **69.57%** | 16.67% | **0.8172** | 0.4816 | 61.7/68.7/72.2% | 76.18% |   n/a  |
| `R3_jtext_plus_rsi_inter_only` | Yes | No | Yes | Yes | **64.35%** | 13.07% | **0.8226** | 0.4085 | 57.4/68.7/70.4% | 39.34% | 0.0079 |
| `R4_jtext_intra_plus_rsi_head_only` | Yes | Yes | No | Yes | **69.57%** | 16.34% | **0.8267** | 0.4418 | 57.4/68.7/69.6% | 37.20% | 0.0083 |
| `R5a_full_no_intra` | Yes | No | Yes | Yes | **64.35%** | 13.07% | **0.8226** | 0.4085 | 57.4/68.7/70.4% | 39.34% | 0.0079 |
| `R5_full_phystt` | Yes | Yes | Yes | Yes | **68.70%** | 15.69% | **0.8246** | 0.4321 | 57.4/68.7/72.2% | 35.54% | 0.0081 |

- **Ablation Deltas:** `R5 - R0` = `+0.0126` AUC (`+7.83 pp` OpTPR) | **L3 Fast Intra solo (`R2 - R1`, 0 labels)** = `+0.0054` AUC (`-0.87 pp` OpTPR) | **L4 Inter-Shot RSI (`R3 - R1`)** = `+0.0108` AUC | **L3 Intra on top of Full R5 (`R5 - R5a`)** = `+0.0019` AUC (`+4.35 pp` OpTPR).

## 3. Full Chronological `S3_all2953` 7-Window Progression (`Shots 1-20` -> `2001-2953`)

| `S3_all2953` Window | D / N | PhysTT Op TPR | PhysTT FPR | PhysTT AUROC | PhysTT `pAUC10` |
|---|---:|---:|---:|---:|---:|
| `Shots 1-20` | 4/16 | **100.00%** | 31.25% | **0.8125** | 0.3438 |
| `Shots 21-50` | 4/26 | **100.00%** | 11.54% | **0.9231** | 0.3077 |
| `Shots 51-150` | 36/64 | **86.11%** | 10.94% | **0.9457** | 0.6962 |
| `Shots 151-500` | 120/230 | **78.33%** | 16.09% | **0.8976** | 0.5569 |
| `Shots 501-1000` | 177/323 | **86.44%** | 19.20% | **0.9242** | 0.6258 |
| `Shots 1001-2000` | 467/533 | **82.66%** | 15.01% | **0.9106** | 0.6545 |
| `Shots 2001-2953` | 390/563 | **81.03%** | 17.76% | **0.8897** | 0.5472 |

## 4. All Locked `PhysTT-FastSlow` Streams (incl. `trim3s` & `warm_sup110`)

| Stream | D / N | Op TPR (>30ms) | FPR | Roll100 Max FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead | Time | VRAM |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `dev421` | 115/306 | **68.70%** | 15.69% | 23.73% | **0.8246** | 0.4321 | 57.4/68.7/72.2% | 254 ms | 55.0s | 1832 MB |
| `balanced360` | 180/180 | **81.67%** | 16.11% | 26.32% | **0.9020** | 0.5762 | 66.1/78.9/83.3% | 189 ms | 41.1s | 1505 MB |
| `S4_test723_cold` | 191/532 | **79.06%** | 17.67% | 32.31% | **0.8921** | 0.5556 | 65.4/71.2/81.7% | 186 ms | 86.7s | 2165 MB |
| `S1_unseen2172` | 903/1269 | **84.05%** | 17.18% | 37.04% | **0.9158** | 0.6141 | 76.1/81.9/86.5% | 1025 ms | 297.0s | 2401 MB |
| `S2_ext2593` | 1018/1575 | **83.20%** | 16.95% | 36.84% | **0.9099** | 0.6040 | 75.6/81.9/86.1% | 902 ms | 337.2s | 2486 MB |
| `S3_all2953` | 1198/1755 | **82.47%** | 16.75% | 35.29% | **0.9054** | 0.5970 | 74.3/81.3/85.4% | 677 ms | 386.6s | 2545 MB |

### Era & Provenance Breakdown (`S3_all2953`)
- **`TV_TEST_only` (`651D / 1755N`):** Op TPR = **77.73%**, FPR = **16.75%**, AUROC = `0.8793`, `pAUC10` = `0.5471`.

| Era | D / N | Op TPR | FPR | AUROC | `pAUC10` |
|---|---:|---:|---:|---:|---:|
| `E1` | 28/66 | 96.43% | 21.21% | 0.9215 | 0.4632 |
| `E2` | 173/329 | 79.77% | 13.98% | 0.9089 | 0.5917 |
| `E3` | 329/463 | 86.02% | 18.57% | 0.9343 | 0.6958 |
| `E4` | 186/217 | 77.42% | 13.36% | 0.8821 | 0.5901 |
| `E5` | 482/680 | 82.16% | 17.50% | 0.8923 | 0.5539 |

### Era & Provenance Breakdown (`S1_unseen2172`)
- **`TV_TEST_only` (`356D / 1269N`):** Op TPR = **78.65%**, FPR = **17.18%**, AUROC = `0.8811`, `pAUC10` = `0.5483`.

| Era | D / N | Op TPR | FPR | AUROC | `pAUC10` |
|---|---:|---:|---:|---:|---:|
| `E1` | 25/47 | 96.00% | 21.28% | 0.9115 | 0.4136 |
| `E2` | 128/229 | 79.69% | 14.85% | 0.9126 | 0.6042 |
| `E3` | 227/350 | 89.87% | 18.00% | 0.9488 | 0.7508 |
| `E4` | 147/148 | 75.51% | 14.19% | 0.8931 | 0.5973 |
| `E5` | 376/495 | 84.57% | 18.18% | 0.9092 | 0.5766 |

## 5. Cross-Tokamak Generalization Proofs (Zero Retuning)

### 5.1 Bidirectional Reverse Transfer (`EAST -> J-TEXT TEST220`, 0-Cold-Start)

| Model & Deadline | Op TPR | FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead |
|---|---:|---:|---:|---:|---|---:|
| `PhysTT-FastSlow (gt10ms)` | **34.55%** | 13.64% | **0.6033** | 0.1058 | 17.3/23.6/28.2% | 56 ms |
| `PhysTT-FastSlow (gt10ms_frozen_zs)` | **31.82%** | 10.00% | **0.6502** | 0.1562 | 22.7/39.1/43.6% | 78 ms |
| `PhysTT-FastSlow (gt30ms)` | **27.27%** | 13.64% | **0.5747** | 0.0884 | 16.4/25.5/32.7% | 89 ms |
| `PhysTT-FastSlow (gt30ms_frozen_zs)` | **26.36%** | 10.00% | **0.5914** | 0.1157 | 16.4/30.9/35.5% | 110 ms |
| **`Dual-Family Fusion (gt10ms)`** | **61.82%** | 11.82% | **0.7986** | **0.3570** | 54.5/58.2/68.2% | 98 ms |
| **`Dual-Family Fusion (gt30ms)`** | **53.64%** | 13.64% | **0.7588** | **0.2752** | 46.4/51.8/60.0% | 135 ms |
| `PhysTree r6b_sota (gt10ms)` | 56.36% | 12.73% | 0.8050 | 0.3603 | — | — |
| `PhysTree r6b_sota (gt30ms)` | 45.45% | 12.73% | 0.7512 | 0.2694 | — | — |

### 5.2 Stripped-Diagnostic Stress Test (`EAST balanced360`, Zero Retuning)

| Diagnostic Config | Op TPR (>30ms) | FPR | AUROC | `pAUC10(Shen)` | `TPR@15/20%` |
|---|---:|---:|---:|---:|---|
| `full_diagnostics` | **81.67%** | 16.11% | 0.9020 | 0.5762 | 78.9/83.3% |
| `no_CIII_100pct` | **81.67%** | 15.56% | 0.9013 | 0.5790 | 78.9/83.3% |
| `no_Bt_100pct` | **79.44%** | 16.67% | 0.8985 | 0.5673 | 79.4/81.7% |
| `no_Mir_avg_100pct` | **73.33%** | 12.78% | 0.8996 | 0.5806 | 74.4/82.8% |

## 6. Sealed Artifacts & Publication Figures

- **Plots:** `code/phys_sota/results_transformer_v5/plots/phystt_r0_5_ablation.png`, `code/phys_sota/results_transformer_v5/plots/phystt_5x5_cross_pathway_attn.png`, `code/phys_sota/results_transformer_v5/plots/phystt_fast_slow_dynamics.png`, `code/phys_sota/results_transformer_v5/plots/phystt_vs_r6_vs_fusion_roc.png`, `code/phys_sota/results_transformer_v5/plots/phystt_chronology_7win_era.png`
- **SHA-256 Sealed Ledgers & Manifest:** `code/phys_sota/results_transformer_v5/MANIFEST_phystt_v5_sota.json`, `code/phys_sota/results_transformer_v5/ledgers_phystt_v5_sota/`, `code/phys_sota/results_transformer_v5/ledgers_fusion_r6b_phystt_v5_sota/`

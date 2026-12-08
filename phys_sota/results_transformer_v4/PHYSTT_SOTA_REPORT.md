# `PhysTT-FastSlow` & Heterogeneous Dual-Family Fusion (`phystt_ple_sota`): RTX 3070 CUDA SOTA Report

- **Architecture:** 6-Layer Physics-Informed Dual-Timescale Transfer Transformer (`PhysTT-FastSlow`, `d_model=64, n_heads=4, L=32`, `phys51_sota`, `N_features=51`): Frozen J-TEXT Backbone (L0–L2 + Block-2 `W_0`) + Layer 3 Delayed-Arrival Fast-Weight Bridge (`H=20ms` FIFO + Joseph-SPD `r=8` + Risk-Directed FiLM + Surprise, S0-only) + Layer 4 Inter-Shot Slow LoRA (`r=8, B=0`) + Layer 5 Multi-Horizon Monotone Skip Head + `T6_smooth_oof_logit_pid`
- **Locked Config SHA-256:** `63eed063c38632773384aaf77eae66508359c4fcb9cdba67d30540fec7a22183`
- **Strict Causality & Immutability Check:** cross-shot exact = `True`, intra-shot max diff = `3.58e-07`, fast hygiene violations = `0`, Frozen J-TEXT Backbone SHA-256 immutable = `True`, exact component additivity err = `2.78e-17`
- **Standalone `PhysTT-FastSlow` SOTA Scorecard:** **7 / 27 PASSED**
- **Cross-Shot Causal Sealed-Ledger Fusion (shot-peak; NOT intra-shot strictly causal) (`0.05 PhysTT + 0.95 PhysTree r6b_sota`) Scorecard:** **9 / 27 PASSED** (evaluated on `dev421`, `balanced360`, `S4_test723_cold`, `S1_unseen2172`, `S2_ext2593`, `S3_all2953`)

## 1. Head-to-Head: `PhysTT-FastSlow` (Neural) vs. `PhysTree r6b_sota` (GBDT) vs. Dual-Family Fusion

| Stream | Model Family | Op TPR (>30ms) | FPR | Roll100 Max FPR | Timely AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead | JT Share |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `S3_all2953` | PhysTree `r6b_sota` | **89.65%** | 17.04% | 40.74% | **0.9360** | **0.6928** | 83.1/88.1/91.6% | 1086 ms | 41.85% |
| `S3_all2953` | `PhysTT-FastSlow` (CUDA) | **75.63%** | 15.21% | 34.09% | **0.8831** | **0.4963** | 66.8/74.2/81.2% | 560 ms | 49.17% |
| `S3_all2953` | **Dual-Family Fusion (cross-shot ledger)** | **89.65%** | 15.21% | 32.00% | **0.9359** | **0.6917** | 83.0/88.0/91.5% | 1230 ms | 42.21% |
| `S1_unseen2172` | PhysTree `r6b_sota` | **91.03%** | 16.55% | 37.04% | **0.9449** | **0.7150** | 85.9/89.6/92.2% | 1432 ms | 43.23% |
| `S1_unseen2172` | `PhysTT-FastSlow` (CUDA) | **76.85%** | 15.45% | 31.48% | **0.8897** | **0.5064** | 67.1/75.0/82.1% | 672 ms | 49.40% |
| `S1_unseen2172` | **Dual-Family Fusion (cross-shot ledger)** | **91.58%** | 15.37% | 28.57% | **0.9447** | **0.7143** | 85.7/89.5/92.2% | 1527 ms | 43.54% |
| `S2_ext2593` | PhysTree `r6b_sota` | **89.39%** | 16.57% | 33.93% | **0.9385** | **0.7135** | 84.5/89.0/91.3% | 1343 ms | 41.75% |
| `S2_ext2593` | `PhysTT-FastSlow` (CUDA) | **75.44%** | 14.98% | 33.33% | **0.8830** | **0.4959** | 66.7/74.0/80.9% | 640 ms | 49.12% |
| `S2_ext2593` | **Dual-Family Fusion (cross-shot ledger)** | **90.18%** | 15.17% | 28.00% | **0.9383** | **0.7120** | 84.5/88.8/91.2% | 1496 ms | 42.12% |
| `balanced360` | PhysTree `r6b_sota` | **86.67%** | 15.00% | 31.58% | **0.9161** | **0.5716** | 82.2/86.1/90.6% | 231 ms | 56.20% |
| `balanced360` | `PhysTT-FastSlow` (CUDA) | **80.00%** | 13.33% | 28.95% | **0.8985** | **0.4546** | 60.0/72.2/89.4% | 181 ms | 49.36% |
| `balanced360` | **Dual-Family Fusion (cross-shot ledger)** | **86.11%** | 17.22% | 34.21% | **0.9165** | **0.5753** | 82.2/86.1/90.6% | 265 ms | 55.85% |
| `S4_test723_cold` | PhysTree `r6b_sota` | **84.29%** | 16.54% | 28.57% | **0.9121** | **0.6275** | 77.5/83.8/85.3% | 207 ms | 48.31% |
| `S4_test723_cold` | `PhysTT-FastSlow` (CUDA) | **78.53%** | 14.66% | 27.87% | **0.8844** | **0.4871** | 63.4/72.8/82.2% | 154 ms | 48.75% |
| `S4_test723_cold` | **Dual-Family Fusion (cross-shot ledger)** | **84.29%** | 15.60% | 23.81% | **0.9127** | **0.6286** | 77.5/83.2/85.9% | 289 ms | 48.33% |
| `dev421` | PhysTree `r6b_sota` | **77.39%** | 14.71% | 25.00% | **0.8674** | **0.6159** | 71.3/76.5/79.1% | 277 ms | 47.69% |
| `dev421` | `PhysTT-FastSlow` (CUDA) | **68.70%** | 15.03% | 20.83% | **0.8041** | **0.3463** | 54.8/61.7/73.9% | 315 ms | 46.68% |
| `dev421` | **Dual-Family Fusion (cross-shot ledger)** | **79.13%** | 16.01% | 25.00% | **0.8674** | **0.6116** | 71.3/76.5/80.0% | 380 ms | 47.64% |

## 2B. Development `dev421` 7-Rung Ablation

| Rung | JT Core | L3 Fast Intra | L4 Slow LoRA | L5 Slow Head | Op TPR (>30ms) | FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | JT Share | Gap |
|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---|---:|---:|
| `R0_east_only` | No | No | Yes | Yes | **63.48%** | 12.42% | **0.8317** | 0.4763 | 60.9/71.3/73.9% |  0.00% |   n/a  |
| `R1_jtext_frozen` | Yes | No | No | No | **55.65%** | 17.32% | **0.7505** | 0.3262 | 43.5/52.2/56.5% | 100.00% |   n/a  |
| `R2_jtext_plus_intra_only` | Yes | Yes | No | No | **54.78%** | 16.99% | **0.7508** | 0.3302 | 43.5/50.4/56.5% | 96.58% |   n/a  |
| `R3_jtext_plus_rsi_inter_only` | Yes | No | Yes | Yes | **69.57%** | 14.38% | **0.8102** | 0.3398 | 54.8/64.3/72.2% | 47.19% | 0.0326 |
| `R4_jtext_intra_plus_rsi_head_only` | Yes | Yes | No | Yes | **70.43%** | 14.71% | **0.8091** | 0.3438 | 54.8/63.5/73.0% | 46.78% | 0.0353 |
| `R5a_full_no_intra` | Yes | No | Yes | Yes | **69.57%** | 14.38% | **0.8102** | 0.3398 | 54.8/64.3/72.2% | 47.19% | 0.0326 |
| `R5_full_phystt` | Yes | Yes | Yes | Yes | **68.70%** | 15.03% | **0.8041** | 0.3463 | 54.8/61.7/73.9% | 46.68% | 0.0336 |

- **Ablation Deltas:** `R5 - R0` = `-0.0276` AUC (`+5.22 pp` OpTPR) | **L3 Fast Intra solo (`R2 - R1`, 0 labels)** = `+0.0004` AUC (`-0.87 pp` OpTPR) | **L4 Inter-Shot RSI (`R3 - R1`)** = `+0.0598` AUC | **L3 Intra on top of Full R5 (`R5 - R5a`)** = `-0.0062` AUC (`-0.87 pp` OpTPR).

## 3. Full Chronological `S3_all2953` 7-Window Progression (`Shots 1-20` -> `2001-2953`)

| `S3_all2953` Window | D / N | PhysTT Op TPR | PhysTT FPR | PhysTT AUROC | PhysTT `pAUC10` |
|---|---:|---:|---:|---:|---:|
| `Shots 1-20` | 4/16 | **25.00%** |  6.25% | **0.5938** | 0.2500 |
| `Shots 21-50` | 4/26 | **75.00%** | 11.54% | **0.7692** | 0.2500 |
| `Shots 51-150` | 36/64 | **83.33%** | 10.94% | **0.9310** | 0.7465 |
| `Shots 151-500` | 120/230 | **71.67%** | 13.04% | **0.9019** | 0.5438 |
| `Shots 501-1000` | 177/323 | **78.53%** | 15.48% | **0.9020** | 0.5073 |
| `Shots 1001-2000` | 467/533 | **74.73%** | 14.45% | **0.8898** | 0.5539 |
| `Shots 2001-2953` | 390/563 | **76.41%** | 17.58% | **0.8717** | 0.4842 |

## 4. All Locked `PhysTT-FastSlow` Streams (incl. `trim3s` & `warm_sup110`)

| Stream | D / N | Op TPR (>30ms) | FPR | Roll100 Max FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead | Time | VRAM |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `dev421` | 115/306 | **68.70%** | 15.03% | 20.83% | **0.8041** | 0.3463 | 54.8/61.7/73.9% | 315 ms | 65.6s | 1547 MB |
| `balanced360` | 180/180 | **80.00%** | 13.33% | 28.95% | **0.8985** | 0.4546 | 60.0/72.2/89.4% | 181 ms | 56.8s | 1257 MB |
| `S4_test723_cold` | 191/532 | **78.53%** | 14.66% | 27.87% | **0.8844** | 0.4871 | 63.4/72.8/82.2% | 154 ms | 103.7s | 1822 MB |
| `S1_unseen2172` | 903/1269 | **76.85%** | 15.45% | 31.48% | **0.8897** | 0.5064 | 67.1/75.0/82.1% | 672 ms | 310.6s | 2103 MB |
| `S2_ext2593` | 1018/1575 | **75.44%** | 14.98% | 33.33% | **0.8830** | 0.4959 | 66.7/74.0/80.9% | 640 ms | 361.1s | 2204 MB |
| `S3_all2953` | 1198/1755 | **75.63%** | 15.21% | 34.09% | **0.8831** | 0.4963 | 66.8/74.2/81.2% | 560 ms | 416.2s | 2273 MB |

### Era & Provenance Breakdown (`S3_all2953`)
- **`TV_TEST_only` (`651D / 1755N`):** Op TPR = **70.20%**, FPR = **15.21%**, AUROC = `0.8562`, `pAUC10` = `0.4687`.

| Era | D / N | Op TPR | FPR | AUROC | `pAUC10` |
|---|---:|---:|---:|---:|---:|
| `E1` | 28/66 | 78.57% | 15.15% | 0.8447 | 0.2403 |
| `E2` | 173/329 | 75.72% | 12.16% | 0.9080 | 0.5720 |
| `E3` | 329/463 | 76.60% | 14.90% | 0.9100 | 0.5687 |
| `E4` | 186/217 | 69.89% | 14.75% | 0.8613 | 0.4918 |
| `E5` | 482/680 | 76.97% | 17.06% | 0.8747 | 0.4838 |

### Era & Provenance Breakdown (`S1_unseen2172`)
- **`TV_TEST_only` (`356D / 1269N`):** Op TPR = **68.82%**, FPR = **15.45%**, AUROC = `0.8520`, `pAUC10` = `0.4635`.

| Era | D / N | Op TPR | FPR | AUROC | `pAUC10` |
|---|---:|---:|---:|---:|---:|
| `E1` | 25/47 | 72.00% | 12.77% | 0.7787 | 0.1277 |
| `E2` | 128/229 | 73.44% | 13.10% | 0.9059 | 0.5328 |
| `E3` | 227/350 | 80.18% | 15.14% | 0.9268 | 0.6159 |
| `E4` | 147/148 | 71.43% | 16.22% | 0.8658 | 0.4876 |
| `E5` | 376/495 | 78.46% | 16.77% | 0.8864 | 0.5039 |

## 5. Cross-Tokamak Generalization Proofs (Zero Retuning)

### 5.1 Bidirectional Reverse Transfer (`EAST -> J-TEXT TEST220`, 0-Cold-Start)

| Model & Deadline | Op TPR | FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead |
|---|---:|---:|---:|---:|---|---:|
| `PhysTT-FastSlow (gt10ms)` | **23.64%** | 13.64% | **0.5471** | 0.1174 | 22.7/23.6/27.3% | 114 ms |
| `PhysTT-FastSlow (gt10ms_frozen_zs)` | **31.82%** | 12.73% | **0.5839** | 0.1438 | 31.8/33.6/34.5% | 74 ms |
| `PhysTT-FastSlow (gt30ms)` | **20.91%** | 13.64% | **0.4945** | 0.0851 | 17.3/21.8/26.4% | 100 ms |
| `PhysTT-FastSlow (gt30ms_frozen_zs)` | **26.36%** | 12.73% | **0.5336** | 0.1025 | 23.6/30.0/31.8% | 100 ms |
| `PhysTree r6b_sota (gt10ms)` | 56.36% | 12.73% | 0.8050 | 0.3603 | — | — |
| `PhysTree r6b_sota (gt30ms)` | 45.45% | 12.73% | 0.7512 | 0.2694 | — | — |

### 5.2 Stripped-Diagnostic Stress Test (`EAST balanced360`, Zero Retuning)

| Diagnostic Config | Op TPR (>30ms) | FPR | AUROC | `pAUC10(Shen)` | `TPR@15/20%` |
|---|---:|---:|---:|---:|---|
| `full_diagnostics` | **80.00%** | 13.33% | 0.8985 | 0.4546 | 72.2/89.4% |
| `no_CIII_100pct` | **80.00%** | 13.33% | 0.8963 | 0.4537 | 74.4/87.2% |
| `no_Bt_100pct` | **79.44%** | 13.33% | 0.8999 | 0.4596 | 71.1/90.0% |
| `no_Mir_avg_100pct` | **76.67%** | 12.22% | 0.8965 | 0.4281 | 72.2/88.9% |

## 6. Sealed Artifacts & Publication Figures

- **Plots:** `code/phys_sota/results_transformer_v4/plots/phystt_r0_5_ablation.png`, `code/phys_sota/results_transformer_v4/plots/phystt_5x5_cross_pathway_attn.png`, `code/phys_sota/results_transformer_v4/plots/phystt_fast_slow_dynamics.png`, `code/phys_sota/results_transformer_v4/plots/phystt_vs_r6_vs_fusion_roc.png`, `code/phys_sota/results_transformer_v4/plots/phystt_chronology_7win_era.png`
- **SHA-256 Sealed Ledgers & Manifest:** `code/phys_sota/results_transformer_v4/MANIFEST_phystt_ple_sota.json`, `code/phys_sota/results_transformer_v4/ledgers_phystt_ple_sota/`, `code/phys_sota/results_transformer_v4/ledgers_fusion_r6b_phystt_ple_sota/`

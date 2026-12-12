# `PhysTT-FastSlow` & Heterogeneous Dual-Family Fusion (`phystt_sota`): RTX 3070 CUDA SOTA Report

- **Architecture:** 6-Layer Physics-Informed Dual-Timescale Transfer Transformer (`PhysTT-FastSlow`, `d_model=64, n_heads=4, L=32`, `phys51_sota`, `N_features=51`): Frozen J-TEXT Backbone (L0–L2 + Block-2 `W_0`) + Layer 3 Delayed-Arrival Fast-Weight Bridge (`H=20ms` FIFO + Joseph-SPD `r=8` + Risk-Directed FiLM + Surprise, S0-only) + Layer 4 Inter-Shot Slow LoRA (`r=8, B=0`) + Layer 5 Multi-Horizon Monotone Skip Head + `T6_smooth_oof_logit_pid`
- **Locked Config SHA-256:** `6a65e37bc2e98bcdd75b9bbbcb407397c7160c3b87a888bb30653392a02bcccf`
- **Strict Causality & Immutability Check:** cross-shot exact = `True`, intra-shot max diff = `4.75e-07`, fast hygiene violations = `0`, Frozen J-TEXT Backbone SHA-256 immutable = `True`, exact component additivity err = `5.55e-17`
- **Standalone `PhysTT-FastSlow` SOTA Scorecard:** **9 / 31 PASSED**
- **Cross-Shot Causal Sealed-Ledger Fusion (shot-peak; NOT intra-shot strictly causal) (`0.05 PhysTT + 0.95 PhysTree r6b_sota`) Scorecard:** **11 / 27 PASSED** (evaluated on `dev421`, `balanced360`, `S4_test723_cold`, `S1_unseen2172`, `S2_ext2593`, `S3_all2953`)

## 1. Head-to-Head: `PhysTT-FastSlow` (Neural) vs. `PhysTree r6b_sota` (GBDT) vs. Dual-Family Fusion

| Stream | Model Family | Op TPR (>30ms) | FPR | Roll100 Max FPR | Timely AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead | JT Share |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `S3_all2953` | PhysTree `r6b_sota` | **89.65%** | 17.04% | 40.74% | **0.9360** | **0.6928** | 83.1/88.1/91.6% | 1086 ms | 41.85% |
| `S3_all2953` | `PhysTT-FastSlow` (CUDA) | **77.71%** | 14.53% | 33.33% | **0.8782** | **0.4516** | 69.8/76.8/81.8% | 734 ms | 49.95% |
| `S3_all2953` | **Dual-Family Fusion (cross-shot ledger)** | **89.82%** | 15.21% | 32.43% | **0.9361** | **0.6937** | 83.1/87.9/91.4% | 1278 ms | 42.25% |
| `S1_unseen2172` | PhysTree `r6b_sota` | **91.03%** | 16.55% | 37.04% | **0.9449** | **0.7150** | 85.9/89.6/92.2% | 1432 ms | 43.23% |
| `S1_unseen2172` | `PhysTT-FastSlow` (CUDA) | **79.07%** | 15.52% | 37.04% | **0.8797** | **0.4242** | 66.8/78.0/81.4% | 1068 ms | 49.70% |
| `S1_unseen2172` | **Dual-Family Fusion (cross-shot ledger)** | **91.47%** | 15.60% | 28.57% | **0.9449** | **0.7153** | 86.5/89.5/92.6% | 1694 ms | 43.55% |
| `S2_ext2593` | PhysTree `r6b_sota` | **89.39%** | 16.57% | 33.93% | **0.9385** | **0.7135** | 84.5/89.0/91.3% | 1343 ms | 41.75% |
| `S2_ext2593` | `PhysTT-FastSlow` (CUDA) | **78.68%** | 14.54% | 32.69% | **0.8821** | **0.4564** | 69.1/78.7/82.5% | 1066 ms | 49.46% |
| `S2_ext2593` | **Dual-Family Fusion (cross-shot ledger)** | **89.78%** | 15.17% | 28.00% | **0.9385** | **0.7137** | 84.8/89.1/91.1% | 1640 ms | 42.14% |
| `balanced360` | PhysTree `r6b_sota` | **86.67%** | 15.00% | 31.58% | **0.9161** | **0.5716** | 82.2/86.1/90.6% | 231 ms | 56.20% |
| `balanced360` | `PhysTT-FastSlow` (CUDA) | **72.78%** | 14.44% | 32.43% | **0.8532** | **0.3685** | 57.8/72.8/75.6% | 215 ms | 47.65% |
| `balanced360` | **Dual-Family Fusion (cross-shot ledger)** | **87.22%** | 16.11% | 31.58% | **0.9158** | **0.5698** | 81.1/85.6/88.3% | 386 ms | 55.77% |
| `S4_test723_cold` | PhysTree `r6b_sota` | **84.29%** | 16.54% | 28.57% | **0.9121** | **0.6275** | 77.5/83.8/85.3% | 207 ms | 48.31% |
| `S4_test723_cold` | `PhysTT-FastSlow` (CUDA) | **74.87%** | 16.73% | 32.84% | **0.8568** | **0.3615** | 58.1/71.2/78.0% | 189 ms | 48.10% |
| `S4_test723_cold` | **Dual-Family Fusion (cross-shot ledger)** | **85.86%** | 15.79% | 24.66% | **0.9129** | **0.6265** | 77.5/83.2/85.3% | 232 ms | 48.30% |
| `dev421` | PhysTree `r6b_sota` | **77.39%** | 14.71% | 25.00% | **0.8674** | **0.6159** | 71.3/76.5/79.1% | 277 ms | 47.69% |
| `dev421` | `PhysTT-FastSlow` (CUDA) | **71.30%** | 15.69% | 26.23% | **0.8240** | **0.3828** | 56.5/69.6/75.7% | 272 ms | 46.35% |
| `dev421` | **Dual-Family Fusion (cross-shot ledger)** | **80.87%** | 14.71% | 25.00% | **0.8679** | **0.6161** | 71.3/76.5/80.0% | 380 ms | 47.63% |

## 2B. Development `dev421` 7-Rung Ablation

| Rung | JT Core | L3 Fast Intra | L4 Slow LoRA | L5 Slow Head | Op TPR (>30ms) | FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | JT Share | Gap |
|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---|---:|---:|
| `R0_east_only` | No | No | Yes | Yes | **65.22%** | 13.73% | **0.8190** | 0.4498 | 60.9/69.6/72.2% |  0.00% |   n/a  |
| `R1_jtext_frozen` | Yes | No | No | No | **55.65%** | 16.67% | **0.7209** | 0.3630 | 47.0/50.4/56.5% | 100.00% |   n/a  |
| `R2_jtext_plus_intra_only` | Yes | Yes | No | No | **55.65%** | 17.97% | **0.7257** | 0.3704 | 47.0/51.3/57.4% | 92.14% |   n/a  |
| `R3_jtext_plus_rsi_inter_only` | Yes | No | Yes | Yes | **66.09%** | 17.65% | **0.7892** | 0.3795 | 51.3/60.0/64.3% | 46.26% | 0.0708 |
| `R4_jtext_intra_plus_rsi_head_only` | Yes | Yes | No | Yes | **66.09%** | 17.65% | **0.7935** | 0.3291 | 49.6/60.9/66.1% | 46.70% | 0.0620 |
| `R5a_full_no_intra` | Yes | No | Yes | Yes | **66.09%** | 17.65% | **0.7892** | 0.3795 | 51.3/60.0/64.3% | 46.26% | 0.0708 |
| `R5_full_phystt` | Yes | Yes | Yes | Yes | **67.83%** | 16.67% | **0.7936** | 0.3755 | 55.7/57.4/62.6% | 45.90% | 0.0746 |

- **Ablation Deltas:** `R5 - R0` = `-0.0253` AUC (`+2.61 pp` OpTPR) | **L3 Fast Intra solo (`R2 - R1`, 0 labels)** = `+0.0048` AUC (`+0.00 pp` OpTPR) | **L4 Inter-Shot RSI (`R3 - R1`)** = `+0.0683` AUC | **L3 Intra on top of Full R5 (`R5 - R5a`)** = `+0.0044` AUC (`+1.74 pp` OpTPR).

## 3. Full Chronological `S3_all2953` 7-Window Progression (`Shots 1-20` -> `2001-2953`)

| `S3_all2953` Window | D / N | PhysTT Op TPR | PhysTT FPR | PhysTT AUROC | PhysTT `pAUC10` |
|---|---:|---:|---:|---:|---:|
| `Shots 1-20` | 4/16 | **75.00%** | 12.50% | **0.8906** | 0.5000 |
| `Shots 21-50` | 4/26 | **50.00%** | 11.54% | **0.8269** | 0.2500 |
| `Shots 51-150` | 36/64 | **83.33%** |  7.81% | **0.9410** | 0.6858 |
| `Shots 151-500` | 120/230 | **82.50%** | 13.48% | **0.9038** | 0.4993 |
| `Shots 501-1000` | 177/323 | **86.44%** | 17.34% | **0.9238** | 0.5952 |
| `Shots 1001-2000` | 467/533 | **79.66%** | 12.95% | **0.8803** | 0.5310 |
| `Shots 2001-2953` | 390/563 | **69.74%** | 15.81% | **0.8586** | 0.3907 |

## 4. All Locked `PhysTT-FastSlow` Streams (incl. `trim3s` & `warm_sup110`)

| Stream | D / N | Op TPR (>30ms) | FPR | Roll100 Max FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead | Time | VRAM |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `dev421` | 115/306 | **71.30%** | 15.69% | 26.23% | **0.8240** | 0.3828 | 56.5/69.6/75.7% | 272 ms | 138.7s | 1519 MB |
| `balanced360` | 180/180 | **72.78%** | 14.44% | 32.43% | **0.8532** | 0.3685 | 57.8/72.8/75.6% | 215 ms | 120.1s | 1402 MB |
| `S4_test723_cold` | 191/532 | **74.87%** | 16.73% | 32.84% | **0.8568** | 0.3615 | 58.1/71.2/78.0% | 189 ms | 213.7s | 1567 MB |
| `S1_unseen2172` | 903/1269 | **79.07%** | 15.52% | 37.04% | **0.8797** | 0.4242 | 66.8/78.0/81.4% | 1068 ms | 621.8s | 1715 MB |
| `S2_ext2593` | 1018/1575 | **78.68%** | 14.54% | 32.69% | **0.8821** | 0.4564 | 69.1/78.7/82.5% | 1066 ms | 715.4s | 1711 MB |
| `S3_all2953` | 1198/1755 | **77.71%** | 14.53% | 33.33% | **0.8782** | 0.4516 | 69.8/76.8/81.8% | 734 ms | 807.3s | 1710 MB |
| `S1_unseen2172_trim3s` | 903/1269 | **65.23%** | 15.05% | 29.82% | **0.7909** | 0.3379 | 53.6/63.6/70.2% | 423 ms | 575.4s | 1711 MB |
| `S1_unseen2172_trim3s [det>3.03s]` | 858/1269 | **68.65%** | 15.05% | 31.67% | 0.8324 | 0.3556 | — | — | — | — |
| `S2_ext2593_trim3s` | 1018/1575 | **65.03%** | 15.49% | 31.03% | **0.7843** | 0.3285 | 52.3/63.5/70.1% | 385 ms | 662.3s | 1704 MB |
| `S2_ext2593_trim3s [det>3.03s]` | 959/1575 | **69.03%** | 15.49% | 29.69% | 0.8325 | 0.3487 | — | — | — | — |
| `balanced360_warm_sup110` | 180/180 | **73.33%** | 18.89% | 34.21% | **0.8589** | 0.3775 | 64.4/75.6/78.3% | 236 ms | 135.8s | 1512 MB |

### Era & Provenance Breakdown (`S3_all2953`)
- **`TV_TEST_only` (`651D / 1755N`):** Op TPR = **74.19%**, FPR = **14.53%**, AUROC = `0.8538`, `pAUC10` = `0.4194`.

| Era | D / N | Op TPR | FPR | AUROC | `pAUC10` |
|---|---:|---:|---:|---:|---:|
| `E1` | 28/66 | 82.14% | 13.64% | 0.8609 | 0.1656 |
| `E2` | 173/329 | 83.82% | 12.16% | 0.9134 | 0.5301 |
| `E3` | 329/463 | 85.71% | 15.77% | 0.9183 | 0.5760 |
| `E4` | 186/217 | 72.04% | 11.98% | 0.8402 | 0.4893 |
| `E5` | 482/680 | 71.99% | 15.74% | 0.8597 | 0.3865 |

### Era & Provenance Breakdown (`S1_unseen2172`)
- **`TV_TEST_only` (`356D / 1269N`):** Op TPR = **68.82%**, FPR = **15.52%**, AUROC = `0.8304`, `pAUC10` = `0.3571`.

| Era | D / N | Op TPR | FPR | AUROC | `pAUC10` |
|---|---:|---:|---:|---:|---:|
| `E1` | 25/47 | 84.00% | 14.89% | 0.8272 | 0.1864 |
| `E2` | 128/229 | 83.59% | 12.66% | 0.9202 | 0.5847 |
| `E3` | 227/350 | 88.11% | 15.14% | 0.9269 | 0.5879 |
| `E4` | 147/148 | 72.79% | 12.16% | 0.8507 | 0.4960 |
| `E5` | 376/495 | 74.20% | 18.18% | 0.8531 | 0.3201 |

## 5. Cross-Tokamak Generalization Proofs (Zero Retuning)

### 5.1 Bidirectional Reverse Transfer (`EAST -> J-TEXT TEST220`, 0-Cold-Start)

| Model & Deadline | Op TPR | FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead |
|---|---:|---:|---:|---:|---|---:|
| `PhysTT-FastSlow (gt10ms)` | **55.45%** | 11.82% | **0.6983** | 0.2537 | 44.5/58.2/60.0% | 110 ms |
| `PhysTT-FastSlow (gt10ms_frozen_zs)` | **22.73%** | 10.91% | **0.5204** | 0.1066 | 21.8/28.2/33.6% | 78 ms |
| `PhysTT-FastSlow (gt30ms)` | **49.09%** | 11.82% | **0.6534** | 0.2017 | 32.7/50.9/54.5% | 132 ms |
| `PhysTT-FastSlow (gt30ms_frozen_zs)` | **18.18%** | 10.91% | **0.4493** | 0.0851 | 13.6/17.3/25.5% | 96 ms |
| `PhysTree r6b_sota (gt10ms)` | 56.36% | 12.73% | 0.8050 | 0.3603 | — | — |
| `PhysTree r6b_sota (gt30ms)` | 45.45% | 12.73% | 0.7512 | 0.2694 | — | — |

### 5.2 Stripped-Diagnostic Stress Test (`EAST balanced360`, Zero Retuning)

| Diagnostic Config | Op TPR (>30ms) | FPR | AUROC | `pAUC10(Shen)` | `TPR@15/20%` |
|---|---:|---:|---:|---:|---|
| `full_diagnostics` | **72.78%** | 14.44% | 0.8532 | 0.3685 | 72.8/75.6% |
| `no_CIII_100pct` | **70.56%** | 16.67% | 0.8490 | 0.3667 | 67.2/71.7% |
| `no_Bt_100pct` | **75.56%** | 15.56% | 0.8585 | 0.4068 | 67.2/73.3% |
| `no_Mir_avg_100pct` | **71.67%** | 11.67% | 0.8623 | 0.3645 | 70.0/78.9% |

## 6. Sealed Artifacts & Publication Figures

- **Plots:** `code/phys_sota/results_transformer/plots/phystt_r0_5_ablation.png`, `code/phys_sota/results_transformer/plots/phystt_5x5_cross_pathway_attn.png`, `code/phys_sota/results_transformer/plots/phystt_fast_slow_dynamics.png`, `code/phys_sota/results_transformer/plots/phystt_vs_r6_vs_fusion_roc.png`, `code/phys_sota/results_transformer/plots/phystt_chronology_7win_era.png`
- **SHA-256 Sealed Ledgers & Manifest:** `code/phys_sota/results_transformer/MANIFEST_phystt_sota.json`, `code/phys_sota/results_transformer/ledgers_phystt_sota/`, `code/phys_sota/results_transformer/ledgers_fusion_r6b_phystt_sota/`

# PhysTT-v7 & Dual-Timescale Fusion (`phystt_v7_sota`) — `S2_ext2593` (2,593 EAST Shots) Report

- **Scope:** Strictly `S2_ext2593` (1,018 disruptive / 1,575 non-disruptive EAST discharges, `>30 ms` exact `Decimal` lead, `T6_smooth_oof_logit_pid`).
- **Locked Config SHA-256:** `310263b8493ebcad624e9c2d24e753d9fd5ffabee50ffe4b3b53fa248fe9982a`
- **Tree Partner:** `r6b_sota` (`tree_model.use_fast_intra=False` in v7.1 fusion isolation) | **Weighter:** `DualTimescaleFusionWeighter` (`OnlineHedgeConfig.v7_defaults()`, `w_init=0.30`, safe-shot causal scale standardization)

## 1. Head-to-Head on `S2_ext2593`: `PhysTree r6b_sota` vs `PhysTT-v6` vs `PhysTT-v7` vs `Fusion v7 (A3_full_dual)`

| Model | OpTPR (>30ms) | FPR | MaxEraFPR | AUROC | `pAUC10` | `TPR@10/15/20%` | `w_tt` | `TTT Params` | `TTT ||dW||_2` | Time |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `PhysTree r6b_sota` | **89.39%** | 16.57% | 18.23% | **0.9385** | 0.7135 | 84.5/89.0/91.3% | — | 0 | 0.0000 | 2307.6s |
| `PhysTT-v6` (CUDA) | **87.03%** | 16.83% | 18.71% | **0.9239** | 0.6740 | 82.4/86.2/88.2% | — | 0 | 0.0000 | 11761.5s |
| `Fusion v6` (adaptive) | **87.33%** | 16.32% | 17.51% | **0.9315** | 0.6925 | 82.7/86.5/89.0% | 0.589 | 0 | 0.0000 | 4567.2s |
| **`PhysTT-v7` (R5 standalone)** | **86.15%** | 16.83% | 20.34% | **0.9200** | 0.6746 | 82.7/85.8/87.4% | — | 149923 | 0.0102 | 902.2s |
| **`Fusion v7 A3_full_dual`** | **89.00%** | 16.51% | 17.75% | **0.9358** | 0.7157 | 84.6/88.7/90.5% | 0.333 | 149923 | 0.0088 | 2249.3s |

## 2. Suite 1 — Unified Fusion Decoupling Ablation (`S2_ext2593`)

| Cell | `intra_net` | `inter_net` | `w_intra` | `w_inter` | OpTPR (>30ms) | FPR | MaxEraFPR | AUROC | `pAUC10` | `TPR@10/15/20%` | `w_tt_inter->intra` | `TTT Params` | `TTT ||dW||_2` |
|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| `A0_base` | F | F | F | F | **72.40%** | 15.11% | 15.83% | **0.8691** | 0.5120 | 66.9/73.6/77.2% | 0.300->0.300 | 0 | 0.0000 |
| `A1a_intra_neural_only` | T | F | F | F | **72.79%** | 15.37% | 16.07% | **0.8708** | 0.5108 | 68.2/74.3/78.3% | 0.300->0.300 | 59378 | 0.0034 |
| `A1b_intra_w_only` | F | F | T | F | **72.59%** | 15.11% | 16.07% | **0.8695** | 0.5130 | 67.1/73.8/77.5% | 0.300->0.302 | 0 | 0.0000 |
| `A1_intra_only` | T | F | T | F | **72.89%** | 15.37% | 16.07% | **0.8713** | 0.5127 | 68.6/74.0/78.6% | 0.300->0.308 | 59378 | 0.0034 |
| `A2_inter_only` | F | T | F | T | **89.19%** | 16.89% | 17.99% | **0.9355** | 0.7061 | 84.2/88.0/90.7% | 0.323->0.323 | 0 | 0.0000 |
| `A4_neural_only_fixed_w` | T | T | F | F | **88.90%** | 16.44% | 18.47% | **0.9378** | 0.7237 | 84.0/88.7/90.3% | 0.300->0.300 | 149923 | 0.0073 |
| `A5_fusion_w_only_frozen_net` | F | F | T | T | **72.40%** | 15.24% | 16.07% | **0.8688** | 0.5083 | 67.1/73.5/77.9% | 0.269->0.271 | 0 | 0.0000 |
| `A3_full_dual` | T | T | T | T | **89.00%** | 16.51% | 17.75% | **0.9358** | 0.7157 | 84.6/88.7/90.5% | 0.326->0.333 | 149923 | 0.0088 |

## 3. Suite 2 — `PhysTT-v7` Standalone 7-Rung Ablation (`S2_ext2593`)

| Rung | OpTPR (>30ms) | FPR | MaxEraFPR | AUROC | `pAUC10` | `TPR@10/15/20%` | `w_tt` | `TTT Params` | `TTT ||dW||_2` | Time |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `R0_east_only` | **65.42%** | 10.98% | 16.95% | **0.8718** | 0.5027 | 65.3/72.5/77.0% | — | 0 | 0.0000 | 2101.9s |
| `R1_jtext_frozen` | **72.40%** | 15.81% | 23.73% | **0.8606** | 0.5003 | 65.6/71.9/76.4% | — | 0 | 0.0000 | 37.8s |
| `R2_jtext_plus_intra_only` | **76.03%** | 15.49% | 30.51% | **0.8719** | 0.5172 | 67.9/74.9/78.4% | — | 59378 | 0.0034 | 116.6s |
| `R3_jtext_plus_rsi_inter_only` | **87.62%** | 18.67% | 20.51% | **0.9193** | 0.6476 | 78.6/85.9/88.6% | — | 0 | 0.0000 | 859.5s |
| `R4_jtext_intra_plus_rsi_head_only` | **86.05%** | 17.33% | 20.34% | **0.9195** | 0.6630 | 81.4/85.5/87.7% | — | 133027 | 0.0110 | 828.6s |
| `R5a_full_no_intra` | **87.13%** | 17.52% | 20.51% | **0.9172** | 0.6509 | 79.7/85.6/87.8% | — | 0 | 0.0000 | 837.1s |
| `R5_full_phystt` | **86.15%** | 16.83% | 20.34% | **0.9200** | 0.6746 | 82.7/85.8/87.4% | — | 149923 | 0.0102 | 902.2s |

## 4. Causality & Ledger Integrity

- All sealed pre-reveal `issued.jsonl.gz` records pass `verify_sealed_ledger`, zero forbidden keys, and pre-reveal locking of `(w_inter_k, sigma_tree_k, sigma_tt_k)`.
- **Artifacts:** `s2_ext2593_ablation_v7.json`, `s2_ext2593_phystt_v7_r0_5.json`, `plots/s2_ext2593_*.png`.

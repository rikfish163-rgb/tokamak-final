# Bidirectional Reverse-Transfer Benchmark (`EAST -> J-TEXT`, 1,733 Shots, `>10 ms` Exact Decimal)

- **Source**: EAST `S2_ext2593` chronological 80/20 (`2,074` train / `519` val, `0` J-TEXT shots, `jtext_normal_rampdown_excl_ms=0.0`)
- **Target**: J-TEXT 1,733 chronological discharges (`378D / 1,355N`, `0` upfront, strict `lead_s > Decimal('0.010')`)
- **Short-pulse WM-TTT**: `ttt_chunk_steps=12` (60 ms), `ttt_update_every_n_chunks=1`, `ttt_max_updates=20`, `max_reset_err == 0.0`
- **All SHA-256 & Exact-Decimal Ledgers Verified**: `True`

## Full Chronological J-TEXT Stream (1,733 shots: 378D / 1,355N)

| Arm | D / N | OpTPR (>10ms) | FPR | TSS | AUROC | pAUC10 | TPR@5% | MedLead | SHA256 | MaxResetErr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| `PhysTT-WM_M0_frozen` | 378/1355 | 34.66% | 15.50% | 0.1916 | 0.6641 | 0.1177 | 10.85% | 78 ms | PASS | 0.0e+00 |
| `PhysTT-WM_M1_intra_wm_ttt_only` | 378/1355 | 33.60% | 15.79% | 0.1780 | 0.6605 | 0.1217 | 10.85% | 76 ms | PASS | 0.0e+00 |
| `PhysTT-WM_M2_inter_only` | 378/1355 | 69.84% | 16.83% | 0.5301 | 0.8118 | 0.4108 | 45.50% | 105 ms | PASS | 0.0e+00 |
| `PhysTT-WM_M3_full_wm_dual` | 378/1355 | 71.43% | 16.38% | 0.5504 | 0.8243 | 0.4102 | 43.65% | 98 ms | PASS | 0.0e+00 |
| `PhysTree_GBDT` | 378/1355 | 63.49% | 15.13% | 0.4836 | 0.8113 | 0.4155 | 48.15% | 147 ms | PASS | — |
| `DPRF_Rea2019` | 378/1355 | 63.23% | 16.53% | 0.4670 | 0.8185 | 0.3697 | 41.27% | 138 ms | PASS | — |
| `SCORAL_DART_Shen2026` | 378/1355 | 67.46% | 17.20% | 0.5026 | 0.8144 | 0.3907 | 43.12% | 151 ms | PASS | — |

## Cold-50 (First 50 Chronological J-TEXT Shots)

| Arm | D / N | OpTPR (>10ms) | FPR | TSS | AUROC | pAUC10 | TPR@5% | MedLead | SHA256 | MaxResetErr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| `PhysTT-WM_M0_frozen` | 16/34 |  6.25% |  8.82% | -0.0257 | 0.8125 | 0.4228 | 31.25% | 72 ms | PASS | 0.0e+00 |
| `PhysTT-WM_M1_intra_wm_ttt_only` | 16/34 | 12.50% | 14.71% | -0.0221 | 0.8162 | 0.5221 | 50.00% | 175 ms | PASS | 0.0e+00 |
| `PhysTT-WM_M2_inter_only` | 16/34 | 12.50% |  5.88% | 0.0662 | 0.5717 | 0.0882 |  6.25% | 65 ms | PASS | 0.0e+00 |
| `PhysTT-WM_M3_full_wm_dual` | 16/34 | 12.50% |  5.88% | 0.0662 | 0.7371 | 0.2463 | 31.25% | 63 ms | PASS | 0.0e+00 |
| `PhysTree_GBDT` | 16/34 |  6.25% |  2.94% | 0.0331 | 0.8290 | 0.4228 | 31.25% | 15 ms | PASS | — |
| `DPRF_Rea2019` | 16/34 |  6.25% |  2.94% | 0.0331 | 0.7831 | 0.3272 | 37.50% | 107 ms | PASS | — |
| `SCORAL_DART_Shen2026` | 16/34 |  6.25% |  8.82% | -0.0257 | 0.7555 | 0.0956 |  6.25% | 117 ms | PASS | — |

## Cold-100 (First 100 Chronological J-TEXT Shots)

| Arm | D / N | OpTPR (>10ms) | FPR | TSS | AUROC | pAUC10 | TPR@5% | MedLead | SHA256 | MaxResetErr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| `PhysTT-WM_M0_frozen` | 21/79 |  4.76% | 13.92% | -0.0916 | 0.6920 | 0.3195 | 23.81% | 72 ms | PASS | 0.0e+00 |
| `PhysTT-WM_M1_intra_wm_ttt_only` | 21/79 |  9.52% | 13.92% | -0.0440 | 0.6872 | 0.3309 | 33.33% | 175 ms | PASS | 0.0e+00 |
| `PhysTT-WM_M2_inter_only` | 21/79 |  9.52% | 10.13% | -0.0060 | 0.6606 | 0.0880 |  9.52% | 65 ms | PASS | 0.0e+00 |
| `PhysTT-WM_M3_full_wm_dual` | 21/79 | 14.29% | 10.13% | 0.0416 | 0.7324 | 0.2001 | 19.05% | 107 ms | PASS | 0.0e+00 |
| `PhysTree_GBDT` | 21/79 |  9.52% |  2.53% | 0.0699 | 0.8511 | 0.4093 | 47.62% | 82 ms | PASS | — |
| `DPRF_Rea2019` | 21/79 |  4.76% |  6.33% | -0.0157 | 0.7679 | 0.2719 | 28.57% | 107 ms | PASS | — |
| `SCORAL_DART_Shen2026` | 21/79 |  9.52% |  6.33% | 0.0319 | 0.8101 | 0.1676 | 14.29% | 138 ms | PASS | — |

## TEST220 Subset (`splits/test.txt`, 220 shots)

| Arm | D / N | OpTPR (>10ms) | FPR | TSS | AUROC | pAUC10 | TPR@5% | MedLead | SHA256 | MaxResetErr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| `PhysTT-WM_M0_frozen` | 110/110 | 29.09% | 16.36% | 0.1273 | 0.6207 | 0.1405 | 12.73% | 73 ms | PASS | 0.0e+00 |
| `PhysTT-WM_M1_intra_wm_ttt_only` | 110/110 | 28.18% | 16.36% | 0.1182 | 0.6051 | 0.1545 | 10.91% | 70 ms | PASS | 0.0e+00 |
| `PhysTT-WM_M2_inter_only` | 110/110 | 66.36% | 15.45% | 0.5091 | 0.8041 | 0.3835 | 40.00% | 115 ms | PASS | 0.0e+00 |
| `PhysTT-WM_M3_full_wm_dual` | 110/110 | 66.36% | 19.09% | 0.4727 | 0.8187 | 0.3826 | 38.18% | 115 ms | PASS | 0.0e+00 |
| `PhysTree_GBDT` | 110/110 | 63.64% | 14.55% | 0.4909 | 0.8297 | 0.4802 | 50.00% | 146 ms | PASS | — |
| `DPRF_Rea2019` | 110/110 | 67.27% | 18.18% | 0.4909 | 0.8474 | 0.4645 | 49.09% | 137 ms | PASS | — |
| `SCORAL_DART_Shen2026` | 110/110 | 70.00% | 22.73% | 0.4727 | 0.8194 | 0.4678 | 50.91% | 155 ms | PASS | — |

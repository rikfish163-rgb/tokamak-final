# Pure-EAST 15-Block From-Scratch Retraining & `AdvancedTime` Labeling Study

> Strictly zero-leakage chronological block retraining on EAST `S2_ext2593` (2,593 shots: 1,018D / 1,575N).
> At every block boundary `T_k` (`t0=100`, `n=100` up to 500, `n=200` thereafter = 15 blocks), pure-EAST `PhysicsSourceScales` (`strict_jtext=False`, `source_device="EAST"`) and a 3-fold × 2-view 68-dim pure-EAST Transformer ensemble (`CausalTransformerV10` + `EASTGroupTransformer`, zero J-TEXT weights/features/priors) are fitted strictly on `[0, T_k)`, with frozen block OOF threshold `tau_k` (`alpha_target=0.158`) and 64-hex pre-reveal SHA-256 receipts flushed to disk before `read_outcome`.

## 1. Post-Cold Stream Summary (`ranks 100..2592`, 2,493 shots)

| Arm / Baseline | OpTPR (>30ms) | FPR | Timely F1 | AUROC | **Rank pAUC10** | Raw pAUC10 |
|---|---:|---:|---:|---:|---:|---:|
| `v10_2` (J-TEXT Transfer, sealed) | 90.16% | 17.92% | 0.8289 | 0.9374 | 0.7282 | 0.7282 |
| `v11_v5` (J-TEXT Transfer, flagship) | **90.26%** | **17.52%** | **0.8318** | **0.9391** | **0.7377** | 0.7250 |
| `E0_baseline_v11` (Pure EAST, early `w=0`) | 88.44% | 20.84% | 0.8029 | 0.9192 | 0.6692 | 0.6784 |
| `E1_adv_hard` (Pure EAST, `adv` hard `0/1`) | 89.15% | 18.91% | 0.8177 | 0.9269 | 0.6651 | 0.6774 |
| `E2_adv_buf20` (Pure EAST, `adv` + 20ms buf) | 88.95% | 19.11% | 0.8154 | 0.9260 | 0.6673 | 0.6776 |
| **`E3_adv_safe50_buf20` (Pure EAST, `max(adv,50)`+20ms)** | **89.35%** | 19.58% | 0.8150 | **0.9269** | **0.6775** | **0.6889** |

## 2. Where Pure EAST Surpasses J-TEXT Transfer (`N* = rank 1900 / EAST #86873`)

- **First 11 blocks (`blk=00..10`, `ranks 100..1899`, `#58941–#86843`)**: J-TEXT transfer (`v11_v5`) wins **11 / 11 consecutive blocks** on `pAUC10` (margins up to `+0.1351`).
- **Late zone `[1900, 2500)` (`blk=11..13`, 600 consecutive shots, `#86873–#95165`)**: Full-capacity Pure EAST surpasses BOTH `v10_2` and `v11_v5` on `OpTPR`, `AUROC`, and `pAUC10` for **3 consecutive 200-shot blocks**:
  - `v10_2`: `OpTPR=88.80%`, `FPR=18.38%`, `F1=0.8215`, `AUROC=0.9175`, `pAUC10=0.6518`
  - `v11_v5` (rank): `OpTPR=87.55%`, `FPR=18.66%`, `F1=0.8131`, `AUROC=0.9123`, `pAUC10=0.6529`
  - **`E0_baseline_v11`**: **`OpTPR=92.53%`** (+4.98pp), `FPR=21.73%`, `F1=0.8229`, **`AUROC=0.9319`** (+0.0196), **`pAUC10=0.6768`** (+0.0239)
  - **`E3_adv_safe50_buf20`**: **`OpTPR=91.29%`** (+3.74pp), `FPR=22.28%`, `F1=0.8133`, **`AUROC=0.9248`** (+0.0125), **`pAUC10=0.6832`** (+0.0303)
- **Full post-crossover tail `[1900, 2593)` (`blk=11..14`, all 693 remaining shots, `#86873–#96905`)**:
  - `v10_2`: `OpTPR=87.18%`, `FPR=18.09%`, `F1=0.8109`, `AUROC=0.9101`, `pAUC10=0.6467`
  - `v11_v5` (rank): `OpTPR=86.08%`, `FPR=18.33%`, `F1=0.8034`, `AUROC=0.9048`, `pAUC10=0.6435`
  - **`E0_baseline_v11`**: **`OpTPR=90.84%`** (+4.76pp vs `v11_v5`), `FPR=22.14%`, `F1=0.8078`, **`AUROC=0.9211`** (+0.0163), **`pAUC10=0.6577`** (+0.0142 vs `v11_v5`, +0.0110 vs `v10_2`)
  - **`E3_adv_safe50_buf20`**: **`OpTPR=90.11%`** (+4.03pp), `FPR=21.91%`, `F1=0.8052`, **`AUROC=0.9153`** (+0.0105), `pAUC10=0.6459` (+0.0024 vs `v11_v5`, -0.0008 vs `v10_2`)
  - `E2_adv_buf20`: `OpTPR=89.74%`, `FPR=20.48%`, **`F1=0.8113`** (highest F1 in `[1900, 2593)`), `AUROC=0.9128`, `pAUC10=0.6085`

## 3. `AdvancedTime` Labeling Subgroup Forensics (`ranks 100..2592`)

| Disruptive Subgroup | `E0` (early `w=0`) | `E1` (`adv` hard `0/1`) | `E2` (`adv` + 20ms buf) | `E3` (`max(adv,50)` + 20ms) |
|---|---:|---:|---:|---:|
| **`adv >= 30ms` (annotated)** | `Op 86.0% / p10 0.6032` | `Op 87.1% / p10 0.7530` | **`Op 87.1% / p10 0.7542` (+0.1510)** | `Op 88.2% / p10 0.7443` |
| **`adv < 30ms` (fast VDE)** | `Op 77.3% / p10 0.5596` | `Op 77.3% / p10 0.5119` (-0.0477) | `Op 78.3% / p10 0.5252` (+0.0133 vs E1) | **`Op 79.7% / p10 0.5463`** (+2.4pp Op) |
| **Missing `adv` (fallback 150ms)** | **`Op 93.1% / p10 0.7281`** | `Op 93.9% / p10 0.6910` (-0.0371) | `Op 93.3% / p10 0.6897` | `Op 93.1% / p10 0.7023` |

## 4. Audit Disclosures (Codex Agent 3 Independently Verified)
- All 4 arms (`2,593` shots each), post-cold metrics, late-zone metrics, and subgroup numbers were independently recomputed from `S2_ext2593_scored.jsonl.gz` and matched `metrics.json` & `east_block_comparison.json` to rounding.
- Block-frozen thresholds (`tau_k` held fixed for 200 shots) produce `+2.2–4.0pp` higher late-zone FPR (`20.5%–22.1%` vs `18.1%–18.3%`) than per-shot PID `v10_2`/`v11_v5`.
- Block-wide EAST scales are shared across the 3 OOF folds within `[0, T_k)` (chronological causality across blocks is strictly preserved). Raw per-step logit arrays are not saved to disk, so external re-hashing of raw vectors is unavailable post-hoc.

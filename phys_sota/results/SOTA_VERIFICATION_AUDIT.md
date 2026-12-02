# Independent Adversarial Verification Audit — `phys_sota` (`r2_gen`)

- **Verdict:** **PASS** (Zero causality leaks, zero OOF leaks, zero ledger tampering, zero metric or transcription discrepancies across all 9 locked streams and all 2,953 raw EAST HDF5 files)
- **Audited Artifact Round:** `r2_gen` (`phys_sota_r2_gen_phys40_ebm_t5`, `phys_ebm` + `T5_triple_oof_pid`, 40 dimensionless features)
- **Locked Base Config SHA-256:** `a277f96ef2bdce88740781628e3d5a636a4e90a8993754f8d6f2a6cec93a479b`
- **Results JSON SHA-256:** `0bfec7edc09c5e40a1bddc338c899ef7ab091349cd779876916d61cba96df23d`
- **Pytest Suite:** **`56 / 56 PASSED`** (`45` existing unit/integration tests + `11` new adversarial verification tests in [test_sota_verification.py](file:///home/dianrobot/Fuison-final/code/phys_sota/tests/test_sota_verification.py), `61.06s`)
- **Repo Hygiene (`git -C /home/dianrobot/Fuison-final/code status --short`):** `?? phys_sota/` ONLY (zero modifications to `adaptive_transfer/` or any tracked file)

---

## 1. SHA-256 Ledger Integrity & Config Hash Verification

All 9 streams (`18` `.jsonl.gz` files) in `code/phys_sota/results/ledgers_r2_gen/` were independently hashed and checked against [MANIFEST_r2_gen.json](file:///home/dianrobot/Fuison-final/code/phys_sota/results/MANIFEST_r2_gen.json) and [locked_results_r2_gen.json](file:///home/dianrobot/Fuison-final/code/phys_sota/results/locked_results_r2_gen.json):

- `locked_config_r2_gen.json` SHA-256 matches `a277f96ef2bdce88740781628e3d5a636a4e90a8993754f8d6f2a6cec93a479b` across `MANIFEST_r2_gen.json`, `locked_results_r2_gen.json`, and `gen_proofs_r2_gen.json`.
- Each of the 9 per-stream `config_sha256` entries in `locked_results_r2_gen.json` matches the exact derivation from the locked base config with ONLY `name = f"{base_cfg.name}__{stream}"` and `trim_start_sec = 3.0` (for `_trim3s` streams) / `None` (otherwise).
- Every `issued.jsonl.gz` / `scored.jsonl.gz` pair (`18 / 18` files) matched its manifest SHA-256 bit-for-bit, had **1:1 `pre_reveal_sha256` linkage** on every row, **0 forbidden outcome keys** (`is_disrupt`, `down_time`, `adv_time_ms`, `outcome_kind`, `lead_ms`, `timely_peak`, `margin_peak`, `composite_timely_peak`, `IsDisrupt`, `DownTime`) in any `issued` row, and **strictly increasing chronological shot IDs & ranks**.

---

## 2. Raw-HDF5 Direct Recomputation (Zero Cache, All 2,953 EAST HDF5 Files)

All `2,953` raw HDF5 files under `/home/dianrobot/Fuison-final/data/EAST/unified_hdf5/` (`1,198 D / 1,755 N`) were opened directly via `h5py` to read `/meta/IsDisrupt` and `/meta/DownTime` with zero caching. Exact `Decimal(str(down)) - Decimal(str(alarm)) > Decimal("0.030")` metrics were recomputed independently and asserted `<= 1e-12` against `locked_results_r2_gen.json` and `SOTA_REPORT.md`:

| Stream | D / N | Near / Early / Late / Miss | FP / TN | Op TPR (`>30ms`) | FPR | Timely AUROC | `pAUC10` (Shen) | Status |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `dev421` | 115 / 306 | 83 / 7 / 12 / 13 | 42 / 264 | 78.26% | 13.73% | 0.8688 | 0.6068 | EXACT (`<=1e-12`) |
| `balanced360` | 180 / 180 | 142 / 16 / 12 / 10 | 28 / 152 | 87.78% | 15.56% | 0.9241 | 0.6355 | EXACT (`<=1e-12`) |
| `S4_test723_cold` | 191 / 532 | 152 / 15 / 16 / 8 | 83 / 449 | 87.43% | 15.60% | 0.9250 | 0.6770 | EXACT (`<=1e-12`) |
| `S1_unseen2172` | 903 / 1269 | 566 / 246 / 46 / 45 | 205 / 1064 | 89.92% | 16.15% | 0.9485 | 0.7304 | EXACT (`<=1e-12`) |
| `S2_ext2593` | 1018 / 1575 | 645 / 260 / 55 / 58 | 256 / 1319 | 88.90% | 16.25% | 0.9395 | 0.7085 | EXACT (`<=1e-12`) |
| `S3_all2953` | 1198 / 1755 | 806 / 263 / 67 / 62 | 286 / 1469 | 89.23% | 16.30% | 0.9382 | 0.7106 | EXACT (`<=1e-12`) |
| `balanced360_warm_sup110` | 180 / 180 | 145 / 14 / 13 / 8 | 28 / 152 | 88.33% | 15.56% | 0.9290 | 0.6515 | EXACT (`<=1e-12`) |
| `S1_unseen2172_trim3s` | 903 / 1269 | 633 / 81 / 70 / 119 | 213 / 1056 | 79.07% | 16.78% | 0.8606 | 0.5738 | EXACT (`<=1e-12`) |
| `S1_unseen2172_trim3s [det>3.03s]` | 858 / 1269 | 633 / 81 / 70 / 74 | 213 / 1056 | 83.22% | 16.78% | 0.9057 | 0.6039 | EXACT (`<=1e-12`) |
| `S2_ext2593_trim3s` | 1018 / 1575 | 678 / 95 / 87 / 158 | 254 / 1321 | 75.93% | 16.13% | 0.8514 | 0.5736 | EXACT (`<=1e-12`) |
| `S2_ext2593_trim3s [det>3.03s]` | 959 / 1575 | 678 / 95 / 87 / 99 | 254 / 1321 | 80.60% | 16.13% | 0.9038 | 0.6089 | EXACT (`<=1e-12`) |

Additional verified breakdowns (all exact `<= 1e-12` vs `locked_results_r2_gen.json`, `gen_proofs_r2_gen.json`, `exp1_4_dev421_gen1.json`, and `SOTA_REPORT.md` with **0 transcription errors**):
- **Per-era `E1..E5` FPR & TPR** across all 9 streams (e.g. `S1_unseen2172` max era FPR = `17.17%` on `E5`; `S3_all2953` max era FPR = `17.65%` on `E5`).
- **`TV/TEST`-only clean cohorts:** `S1_unseen2172` (`356D/1269N`: Op TPR `85.39%`, FPR `16.15%`, AUROC `0.9199`, `pAUC10 = 0.6629`); `S3_all2953` (`651D/1755N`: Op TPR `86.18%`, FPR `16.30%`, AUROC `0.9173`, `pAUC10 = 0.6688`).
- **Cross-Tokamak Generalization Proofs (`gen_proofs_r2_gen.json`):**
  - `EAST -> J-TEXT TEST220 (gt10ms)`: `110/110`, Op TPR `56.36%`, FPR `13.64%`, AUROC `0.8165`, `pAUC10 = 0.3471`.
  - `EAST -> J-TEXT TEST220 (gt30ms)`: `110/110`, Op TPR `55.45%`, FPR `12.73%`, AUROC `0.7818`, `pAUC10 = 0.3190`.
  - Stripped-Diagnostic `balanced360`: `full_diagnostics` (`87.78% / 15.56% / 0.9241`), `no_CIII_100pct` (`89.44% / 14.44% / 0.9195`), `no_Bt_100pct` (`88.89% / 16.11% / 0.9219`), `no_Mir_avg_100pct` (`87.22% / 15.00% / 0.9214`).
- **Section 3 (`Exp-1..Exp-4`), Section 4.1 (`train_vs_oof_auc_gap`), Section 2 extended columns (`TPR@1/5/10/15/20%`, `mrg@20%`, `Roll100 Max FPR`, `Med Lead`), and Scorecard (`9 / 31 PASSED`):** 100% verified exact match.

---

## 3. Adversarial End-to-End Verification Suite (`tests/test_sota_verification.py`)

| Adversarial Test | What Was Adversarially Probed | Verdict |
|---|---|---|
| `test_manifest_and_ledger_sha256_integrity` | All 18 `.jsonl.gz` files, `MANIFEST_r2_gen.json`, `locked_config_r2_gen.json`, `locked_results_r2_gen.json`, 1:1 `pre_reveal_sha256`, 0 outcome keys in `issued`, chronological order | **PASS** |
| `test_raw_hdf5_exact_decimal_recomputation_and_report_consistency` | Direct `h5py` read of all 2,953 raw EAST HDF5s (zero cache) + Decimal recomputation of all 9 streams, `E1..E5`, `TV/TEST`, `trim3s [det>3.03s]`, `gen_proofs_r2_gen.json`, and `SOTA_REPORT.md` | **PASS** |
| `test_cross_shot_future_tamper_invariance` | Mutated shot `k+1`'s waveforms (`+25±15` noise, saturated VDE/coherence) AND flipped shot `k+1`'s revealed `is_disrupt`/`down_time`; asserted shots `0..k` bit-identical across all 15 sealed fields (`scores_sha256`, `threshold`, `alarm_time`, `shot_peak`, etc.) | **PASS** |
| `test_intra_shot_prefix_truncation_real_fault_shots` (4 shots) | Truncated real EAST fault shots (`71203` `CIII=-10V & Bt<0.5T`, `66723` & `82847` `xuv_ratio` NaN/Inf, `53825` clean) at `t_cut ∈ {25, 65, 180, 400, N/2}`; asserted `max_abs_diff < 1e-5` & exact alarm causality for `t <= T_cut` | **PASS** (4/4) |
| `test_fast_slow_decoupling_and_5pathway_additivity_real_east` | Active `source + target` refitted `phys_ebm` on unseen real EAST shots: slow weights bit-identical across `score_shot()`, fast weights start neutral, freeze strictly (`delta_norm == 0`, constant `gamma/beta`) in `S1/S2/S3`, reset cleanly at shot end; core additive `< 1e-9` and exact TreeSHAP 5-pathway sum `< 1e-4` | **PASS** |
| `test_three_fold_oof_anti_leakage_proxy` | Instrumented `target_backbone.{predict_segments,predict_shot}` and `OOFScorer._score_blended_oof` during `T5_triple_oof_pid.recalibrate()` after real 3-fold OOF refit: **0 calls** to in-sample `target_backbone` on buffered training `shot_id`s (all routed to held-out `_oof_models[k]`), while unseen control `shot_id = -999999` correctly invoked `target_backbone` | **PASS** |
| `test_cross_tokamak_invariance_and_split_disjointness` | End-to-end locked `r2_gen` inference under `qa_proxy × 1.454` (bit-identical), `StartTime + 17.5 s` (bit-identical logits & exact `+17.5 s` alarm shift), synthetic 3rd `TokamakSpec` (`3.5× Ip, 1.8× Bt, 2.2× a & R0, 0.15× Vloop, 50× coil gain`: 100% finite, `corr > 0.999`, `max_logit_diff < 0.15`), and exact split disjointness (`dev421 ∩ S1_unseen2172 == ∅`, `dev421 ∩ balanced360 == ∅`, `support110 ∩ balanced360 == ∅`, J-TEXT `train/val/test` pairwise disjoint) | **PASS** |
| `test_realtime_streaming_parity_and_latency` | Verified sample-by-sample `OnlinePhysicsExtractor.push()` exact parity vs `batch_extract()` (`atol=1e-6`) and single-step streaming latency | **PASS** |

---

## 4. Real-Time Streaming Latency, Peak Memory & Deployment Note

Uncontended benchmark on real EAST shot `53825` (`2,000` samples @ 1 kHz, `400` grid steps @ 5 ms stride) with an active post-refit locked `r2_gen` `phys_ebm` engine (`model.version=1`, `target_mix=0.403`, both `source_backbone` and `target_backbone` active):

- **`OnlinePhysicsExtractor.push()` (1 kHz sample-by-sample):** **`p50 = 0.0074 ms`**, **`p95 = 0.0375 ms`**, `mean = 0.0150 ms` (**>25× faster** than the 1.0 ms 1 kHz budget).
- **Locked `r2_gen` Vectorized Shot Replay (`score_shot`, 400 grid steps / 2.0 s shot):** **`p50 = 86.68 ms`** (`0.2167 ms / grid-step` amortized; 23× faster than real time).
- **Locked `r2_gen` Single-Row Python `predict_shot(x[g:g+1])` (5 ms grid step):**
  - Source-only (`version=0`): **`p50 = 2.6054 ms`**, **`p95 = 3.7961 ms`** (within 5 ms stride).
  - Blended `source + target` (`version>=1`): **`p50 = 5.1325 ms`**, **`p95 = 7.5670 ms`** (combined extract+score `p50 = 5.1495 ms`, `p95 = 7.5867 ms`).
  - *Non-blocking deployment observation:* The single-row Python overhead comes from scikit-learn `LGBMClassifier.predict_proba` wrapper validation + OpenMP thread wakeup across 18 boosters per `(1, 40)` call (whereas vectorized scoring is `0.217 ms/step`). Production PCS deployment should invoke LightGBM's single-thread C API (`LGBM_BoosterPredictForMatSingleRowFast`) to bring blended single-step latency well below `1 ms`.
- **Peak RSS:** `782.2 MB` (benchmark process); `1,077.6 MB` recorded across the full 9-stream `locked_results_r2_gen.json` evaluation (`fast_hygiene_violations = 0` across all 9 streams).

---

## 5. Clean Repo & Test Suite Verification

- `pytest -v /home/dianrobot/Fuison-final/code/phys_sota/tests/` -> **`56 passed in 61.06s`** (`45` existing + `11` new adversarial verification tests).
- `git -C /home/dianrobot/Fuison-final/code status --short` -> `?? phys_sota/` only (strictly clean; zero edits to `adaptive_transfer/` or any tracked repository file).

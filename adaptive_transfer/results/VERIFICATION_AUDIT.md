# Independent Adversarial Verification Audit (`causal-verifier`)

- **Verdict:** **PASS** (zero causality leaks, zero metric discrepancies, 100% SHA-256 ledger integrity, 35/35 pytest pass, zero edits to existing repo files; 3 minor non-blocking engineering notes disclosed in Section 6).
- **Target System:** `/home/dianrobot/Fuison-final/code/adaptive_transfer/` (`adaptive_transfer_v3_final_global_oof_pid`)
- **Locked Config SHA-256:** `30908052521ec78fa455fff3e4384ded80f4f363e9f8ff59843558048a78e327`
- **Locked Final Results SHA-256:** `70c2132b0beb027690adeaaac4198e6fae734aceb2053a2723e762355ab3a030` (bit-identical between `locked_final_results.json` and `locked_final_results_v3_final.json`)
- **Adversarial Test Suite:** `/home/dianrobot/Fuison-final/code/adaptive_transfer/tests/test_verification_audit.py`

---

## 1. SHA-256 Ledger Integrity & Seal-Before-Reveal Audit

Independently verified without using `protocol_eval.verify_sealed_ledger()` or cached audit tables:

| Artifact Set | Files Checked | SHA-256 Match | 1:1 Receipt Hash Match | Strictly Chronological | Zero Future Outcome Keys in `issued` |
|---|---:|---:|---:|---:|---:|
| Primary `v3_final` (`MANIFEST.json` + `results/ledgers/`) | 20 `.jsonl.gz` (10 streams) | **20/20** | **100% (14,835 lines)** | **10/10** | **PASS (0 leaks)** |
| Archived `v2` (`MANIFEST_v2.json` + `results/ledgers_v2/`) | 20 `.jsonl.gz` (10 streams) | **20/20** | **100% (14,835 lines)** | **10/10** | **PASS (0 leaks)** |
| Per-Stream `config_sha256` vs `locked_config_v3_final.json` | 10 streams | **10/10 exact** | n/a | n/a | Zero parameter drift |

- Verified every `issued` record contains **none** of `{is_disrupt, down_time, DownTime, IsDisrupt, outcome_kind, lead_ms, timely_peak, margin_peak, adv_time_ms, refit_happened, recal_n, pre_reveal_sha256}`.
- Verified `issued.alarm_time == scored.alarm_time`, `issued.threshold == scored.threshold`, `is_warmup is False`, and `scored.pre_reveal_sha256 == sha256(issued_line_utf8)` on every single shot across all 10 streams.

---

## 2. Independent Raw-HDF5 Exact-Decimal Metric Recomputation

Directly opened all **2,953 raw EAST HDF5 files** (`/home/dianrobot/Fuison-final/data/EAST/unified_hdf5/*/*.hdf5`, reading `/meta/IsDisrupt`, `/meta/DownTime`, `/data/ip`, `/data/Bt`, `/data/CIII` with zero cache), reconstructed all cohort rosters directly from raw JSON shot lists, and recomputed every operational and ranking metric using exact `Decimal(str(down)) - Decimal(str(alarm)) > Decimal("0.030")` strictly from pre-reveal `issued` alarm timestamps:

| Stream | D / N | Near / Early / Late / Miss | FP / TN | Op TPR (>30ms) | FPR | Timely AUROC | TV/TEST-only Op TPR / FPR (`D/N`) | Exact Match vs JSON & Report |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `dev421` | 115 / 306 | 85 / 9 / 7 / 14 | 43 / 263 | **81.74%** | **14.05%** | `0.8721` | 81.74% / 14.05% (`115/306`) | **EXACT (`<=1e-12`)** |
| `balanced360` | 180 / 180 | 136 / 20 / 12 / 12 | 30 / 150 | **86.67%** | **16.67%** | `0.9184` | 86.67% / 16.67% (`180/180`) | **EXACT (`<=1e-12`)** |
| `S4_test723_cold` | 191 / 532 | 147 / 15 / 15 / 14 | 91 / 441 | **84.82%** | **17.11%** | `0.9307` | 84.82% / 17.11% (`191/532`) | **EXACT (`<=1e-12`)** |
| `S1_unseen2172` | 903 / 1269 | 635 / 191 / 38 / 39 | 211 / 1058 | **91.47%** | **16.63%** | `0.9450` | 87.08% / 16.63% (`356/1269`) | **EXACT (`<=1e-12`)** |
| `S2_ext2593` | 1018 / 1575 | 712 / 195 / 51 / 60 | 260 / 1315 | **89.10%** | **16.51%** | `0.9394` | 84.50% / 16.51% (`471/1575`) | **EXACT (`<=1e-12`)** |
| `S3_all2953` | 1198 / 1755 | 874 / 201 / 58 / 65 | 302 / 1453 | **89.73%** | **17.21%** | `0.9399` | 86.79% / 17.21% (`651/1755`) | **EXACT (`<=1e-12`)** |
| `S1_unseen2172_trim3s` | 903 / 1269 | 658 / 72 / 58 / 115 | 209 / 1060 | **80.84%** | **16.47%** | `0.8677` | det `>3.03s`: **85.08%** / 16.47% (`858/1269`) | **EXACT (`<=1e-12`)** |
| `S2_ext2593_trim3s` | 1018 / 1575 | 742 / 69 / 68 / 139 | 253 / 1322 | **79.67%** | **16.06%** | `0.8595` | det `>3.03s`: **84.57%** / 16.06% (`959/1575`) | **EXACT (`<=1e-12`)** |
| `S2_ext2593_no_sup110_warm` | 1003 / 1480 | 689 / 206 / 46 / 62 | 241 / 1239 | **89.23%** | **16.28%** | `0.9381` | 84.43% / 16.28% (`456/1480`) | **EXACT (`<=1e-12`)** |
| `balanced360_warm_sup110` | 180 / 180 | 148 / 11 / 8 / 13 | 28 / 152 | **88.33%** | **15.56%** | `0.9209` | 88.33% / 15.56% (`180/180`) | **EXACT (`<=1e-12`)** |

- **Subgroup & Report Cross-Check:** Independently verified every subgroup (`by_era` `E1..E5`, `by_ip_band` `low/mid/high`, `by_bt_fault`, `by_ciii_fault`, `by_quarter` `Q1..Q4`) and `provenance_splits` (`TV_TEST_only`, `unlisted547_vs_safe`) across all 10 streams (`max_abs_diff <= 1e-12`), plus all tables in `EXPERIMENT_REPORT.md` (Section 1 J-TEXT, Section 2 8-rung ablation ladder, Section 3 12-row locked table, 80 subgroup rows across 4 cohorts, and Section 5.1 `v2` vs `v3_final` table) — **0 transcription discrepancies**.

---

## 3. Adversarial Causality, Anti-Leakage, Export-Invariance & OOF Recalibration Tests

Implemented and executed in `/home/dianrobot/Fuison-final/code/adaptive_transfer/tests/test_verification_audit.py`:

| Test | Adversarial Check | Result |
|---|---|---|
| `test_manifest_and_sealed_ledgers_integrity` | SHA-256 (`v3_final` & `v2`), 1:1 pre-reveal hashes, zero outcome keys in `issued`, exact stream `config_sha256` | **PASS** |
| `test_independent_raw_hdf5_metric_recomputation` | Full raw-HDF5 exact-Decimal recomputation of all 10 streams, `trim3s [det>3.03s]`, subgroups & `TV/TEST`-only | **PASS** |
| `test_split_disjointness_strict` | `dev421 ∩ S1 == ∅`, `dev421 ∩ TEST723 == ∅`, `dev421 ∩ bal360 == ∅`, `sup110 ∩ bal360 == ∅`, `sup110 ∩ S2_no_sup110_warm == ∅`, `S1 ∪ dev421 ∪ bal360 == S3 (2953)` | **PASS** |
| `test_cross_shot_future_tamper_invariance_v3_final` | Full `v3_final` `CausalOnlineEngine` on 26-shot chronological stream (post-refit); corrupt shot `k+1` waveforms (`*50+999`) & flip outcome → all shots `<= k` bit-identical (`scores_sha256`, `threshold`, `alarm_time`, `shot_peak`, `alpha_eff`, `model_version`) | **PASS** |
| `test_intra_shot_prefix_truncation_invariance_real_fault_shots` | Raw-HDF5 truncation at `T_cut ∈ {20, 150, 600}` on real fault shots (`64773/64775` `CIII=-10V`, `55061/55197` `Bt<0.5T`, `55093/55854` `xuv_ratio` NaN/Inf, `54094` clean) post-refit → `max_abs_diff < 1e-5` & exact alarm parity | **PASS** |
| `test_export_artifact_invariance_qa_scale_and_start_time` | Scale `qa_proxy` by `1.454×` + shift `StartTime` by `+17.5 s` in both cold-start & post-refit phases → non-qa features bit-identical (`0.0`), model `final_scores` & `shot_peak` invariant (`< 1e-4`; exact `0.0` in cold-start) | **PASS** |
| `test_oof_recalibration_never_scores_training_shots_in_sample` | Instrumented `TargetModelManager` with `_ForbiddenTreeProxy` on `target_tree_` during `RegimeConformalPID.recalibrate()` → confirmed `target_tree_` is **never invoked** on buffered training shots; every training shot routed strictly to its held-out fold tree `_oof_trees[fold]` (`atol=1e-12`) | **PASS** |
| `test_online_feature_extractor_batch_parity_real_fault_shots` | Sample-by-sample `OnlineFeatureExtractor.push()` vs `batch_extract()` on `64775`, `55093`, `54094` → identical NaN masks & `max_abs_diff < 1e-4` | **PASS** |

---

## 4. Real-Time Streaming Latency & Memory Benchmark

Benchmarked post-refit full `v3_final` causal streaming inference (`OnlineFeatureExtractor.push()` + frozen J-TEXT LightGBM + PyTorch 200 ms Causal TCN-GRU + E-CAAD + Target GBDT + Meta-Stacker + Prototype Memory + Per-Shot Corrector + `IntraShotFastAdapter.push()`) across 3 real EAST shots (`54094`, `64775`, `55854`, 570 emission steps at 5 ms cadence / 2,850 raw 1 kHz samples):

- **Isolated Benchmark (unloaded CPU/GPU):**
  - Raw 1 kHz `OnlineFeatureExtractor.push()` (all steps): `p50 = 0.010 ms`, `p95 = 0.531 ms`
  - Feature emission step (every 5 ms): `p50 = 0.485 ms`, `p95 = 0.708 ms`
  - Full `v3_final` single-step Python scoring: `p50 = 9.225 ms`, `p95 = 15.494 ms`
  - **Total single-step causal latency (5 ms emission step):** `p50 = 9.752 ms`, `p95 = 16.192 ms`
  - **Peak Process RSS:** `1502.8 MB` (`1153.2 MB` reported during full 2,953-shot stream evaluation; well within `<= 2.0 GiB` budget)
- **Component Latency Note (`n_jobs=1` vs `n_jobs=4`):** Feature extraction (`~0.5 ms`) and `IntraShotFastAdapter` (`~0.06 ms`) easily meet 1–5 ms hard real-time PCS budgets; the `~9.2 ms` Python single-step scoring overhead is dominated by uncompiled 1-row `LGBMClassifier.predict_proba` wrapper calls (~6–10 ms across 6 source + 1 target boosters) and re-evaluating the 40-step PyTorch window (~2.8 ms). For live 5 ms tokamak PCS deployment, exporting GBDTs to C++/Treelite and caching GRU hidden states eliminates Python/window overhead.

---

## 5. Full Test Suite & Existing-Repo Regression Check

- **`pytest -v code/adaptive_transfer/tests/`:** **35 / 35 PASSED** in `35.64 s` (`test_data_features.py`: 11/11, `test_models_memory_threshold.py`: 16/16, `test_verification_audit.py`: 8/8).
- **`git -C /home/dianrobot/Fuison-final/code status --short`:**
  ```
  ?? adaptive_transfer/
  ```
  **ZERO modifications** to any existing repository file.
- **Existing Repo Contract Tests (`pytest code/tests/`):** **349 / 356 PASSED** in `4.76 s`. All 7 failures are verified pre-existing workspace-packaging artifacts completely unrelated to `adaptive_transfer/` (missing `code/data/EAST/unified_hdf5` symlink—data resides at `../data/EAST/unified_hdf5`—and missing archived `docs/figures/jtext_east_mainline_architecture_v2.png` / historical artifact paths).

---

## 6. Minor Non-Blocking Engineering Notes (Disclosed Transparently)

None of the following affect the validity or reproducibility of the sealed `locked_final_results.json` or `ledgers/`, but are documented for future hardening:

1. **Shared-Bundle `ecaad_ref_rce_` Mutation (`online_engine.py:703-712`, `source_models.py`):** `TemporalNeuralFoundation.update_ecaad_online()` mutates `bundle.neural.ecaad_ref_rce_` in-place (e.g., `0.1181 -> 1.1867`) without preserving an immutable `ecaad_src_ref_rce_` attribute. Constructing a second `CausalOnlineEngine(shared_bundle, cfg)` on the same in-memory `SourceBundle` after a `use_ecaad_online=True` stream inherits the mutated baseline. Verified **zero impact** on `locked_final_results.json` & `ledgers/` (`_run_locked_stream_worker` loads a fresh `SourceBundle` per stream) and `ablation_dev421.json` (`use_ecaad_online=False`).
2. **IEEE-754 Boundary Precision in `_apply_startup_offset` (`decision_threshold.py:178`):** `elapsed_ms < cfg.startup_guard_ms` has no `- 1e-9` float tolerance. Under large `StartTime` shifts (e.g., `+17.5 s`), `(times[8] - times[0]) * 1000.0` can shift from `40.000000000000036 ms` to `39.9999999999983 ms` (`1.7e-12 ms` mantissa rounding), delaying a startup-boundary alarm by 1 step (`5 ms`) even though model `final_scores` are invariant (`0.0` diff cold-start / `< 1e-4` post-refit).
3. **Archived `MANIFEST_v2.json` Path Strings:** `results/MANIFEST_v2.json` retains its original `results/ledgers/...` paths while the archived files live under `results/ledgers_v2/...`; all 20 archived files match their recorded SHA-256 digests 100%.

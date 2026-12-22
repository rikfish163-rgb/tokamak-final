# PhysTT-WM v11 architecture and module map

This document describes the active `PhysTT-WM v11` codebase in `phys_sota/`, its chronological online protocol, and the separation between active mainline code and archived baselines.

## Chronological execution protocol

Every online experiment on EAST `S2_ext2593` (2,593 shots, 1,018 disruptive and 1,575 non-disruptive) and disjoint `balanced360` dev (180 disruptive and 180 non-disruptive) runs in strict shot order:

```text
lock pre-reveal threshold (T6 PID)
  -> score shot with frozen J-TEXT backbone + inter-shot slow TriView + optional intra-shot WM-TTT
  -> seal pre-reveal prediction receipt and flush gzip ledger with fsync
  -> read authoritative HDF5 outcome (/meta/IsDisrupt, /meta/DownTime)
  -> update revealed memory and trigger periodic slow refit + OOF T6 recalibration
```

No predictor path reads unrevealed outcomes or `adv_time_ms`. Operational timely detection requires an alarm more than 30 ms before `DownTime`, checked with exact `Decimal` arithmetic in `adaptive_transfer/protocol_eval.py`.

## External HDF5 data and 23-channel contract

Raw discharge files stay outside Git and are referenced via `FUSION_DATA_ROOT`:

```text
$FUSION_DATA_ROOT/
├── J-TEXT/unified_hdf5/<bucket>/<shot>.hdf5
└── EAST/unified_hdf5/<bucket>/<shot>.hdf5
```

Here `bucket = (shot // 100) * 100`. Every HDF5 file must provide `meta/IsDisrupt` and `meta/DownTime` as the sole authoritative outcome labels (no external JSON/CSV overrides HDF5 truth), together with the 23 diagnostic channels (`RAW23`) read by `adaptive_transfer/data_io.py`:

```text
Bt, CIII, MNM, Mir_VV, Mir_avg_amp, Mir_avg_fre, Z_proxy,
dx_a, dy_a, ip, mode_number_n, n=1 amplitude, ne_nG, qa_proxy,
sxr_kurt, sxr_mean, sxr_skew, sxr_var, v_loop, xuv_kurt,
xuv_ratio, xuv_skew, xuv_var
```

Canonical J-TEXT rosters live in `splits/{train,val,test}.txt` (`1,353 / 160 / 220`, zero overlap). Locked EAST rosters live in `config/splits/`.

## Component ablation matrix (`v11_v5` mainline)

The active mainline preset is `v11_fix3_tail_rank` (`v11_v5`). It configures `v11_ip_band_mode="neutral"`, `v11_strict_deadline_mask=True`, `v11_enable_tail_ranking=True`, `v11_use_exact_2step_oof=True`, and `enable_oof_parity_and_fast_refit=True`.

| Arm | J-TEXT core | Intra-shot fast package | Inter-shot slow TriView | Purpose |
|---|---|---|---|---|
| `M0_frozen` | On | Off | Off | Frozen J-TEXT source baseline with adaptive T6 threshold |
| `M1_intra_wm_ttt_only` | On | On | Off | Standalone intra-shot WM-TTT and fast residual package |
| `M2_inter_only` | On | Off | On | Standalone inter-shot slow TriView and V1 refits |
| `M3_full_wm_dual` | On | On | On | Full dual-timescale `v11_v5` mainline |

## Module taxonomy in `phys_sota/`

Existing top-level import paths under `phys_sota/` stay flat to keep 270 internal imports and recorded `code_snapshot_sha256` file paths intact. Modules fall into three layers.

### 1. Active `v11_v5` mainline

| Module | Role |
|---|---|
| `phys_sota/phys_transformer_wm_v11.py` | `PhysTTWMv11Config`, `PhysTTWMv11Model`, `PhysTTWMv11Engine`, strict `>30 ms` 3-horizon targets, unified `_encode_ip_band_for_triview`, and CLI runner |
| `phys_sota/phys_transformer_wm_v10.py` | `PhysTTWMv10Model`, `PhysTTWMv10OOFScorer`, IQR scale alignment, causal temporal context, and full-shot OOF peak parity |
| `phys_sota/phys_transformer_wm.py` | Base `PhysTTWMModel`, frozen J-TEXT backbone, world-model residual head, WM-TTT forward adaptation, and fallback OOF scorer |
| `phys_sota/phys_transformer.py` | Core causal Transformer encoder blocks and pathway attention layers |
| `phys_sota/physics_features.py` | Causal 65-dimensional Tokamak physics feature extractor and `PhysicsSourceScales` |
| `phys_sota/physics_theorems.py` | Physics theorem feature heads (`extract_phys65_v5`) |
| `phys_sota/world_model_targets.py` | Multi-channel causal world-model target construction (`WorldModelTargets`) |
| `phys_sota/thresholds_multi.py` | `T6SmoothOOFLogitPIDPolicy` adaptive threshold controller and conformal quantile utilities |
| `phys_sota/engine.py` | Online stream execution engine, two-step envelope, and Shen `pAUC10` computation |
| `phys_sota/run_wm_s2_study.py` | `WMDataProvider`, pre-reveal receipt sealing, trace verification, `compute_code_snapshot_sha256`, and `compute_full_runtime_snapshot_sha256` |

### 2. Evaluation, handoff, calibration, and reporting runners

| Module | Role |
|---|---|
| `phys_sota/eval_phase_a_gate.py` | Fail-closed Phase A2 3-seed promotion gate (`v11_v5` vs `v11_v6_e3_hybrid`) |
| `phys_sota/two_stage_handoff_study.py` | Phase B exploratory Pure-EAST plus patched T6 PID and `#86873` handoff study |
| `phys_sota/causal_cross_regime_calibration.py` | Causal cross-regime score rescaling grid (`C1` to `C3`) with byte-bound receipt and trace verification |
| `phys_sota/east_block_retrain_study.py` | 15-block chronological Pure-EAST from-scratch retraining and `AdvancedTime` label ablation (`E0` to `E3`) |
| `phys_sota/east_scratch_crossover.py` | Early scratch crossover and dynamic prior-decay analysis |
| `phys_sota/report_internal_sota_v11.py` | Report generator for `INTERNAL_SOTA_REPORT_V11.md` |
| `phys_sota/train_source_v11_stride.py` | Source J-TEXT checkpoint trainer for physical-time stride studies (`stride < 4`) |

### 3. Inherited base modules

Base model modules (`phys_transformer_v5.py` to `phys_transformer_v7.py`, `phys_transformer_ple.py`, and `models_fast_slow.py`) stay in `phys_sota/` because `phys_transformer_wm.py` and `engine.py` inherit core components from them. All unrelated historical baselines and obsolete result directories have been removed from the repository.

## Provenance and known engineering boundaries

1. Dual snapshot hashing. `collect_env_manifest()` in `phys_sota/run_wm_s2_study.py` records both the legacy 7-file `code_snapshot_sha256` and the 10-file `full_runtime_snapshot_sha256` covering `phys_transformer_wm.py`, `thresholds_multi.py`, and `physics_features.py`.
2. Disabled `causal_prefix` mode. `v11_ip_band_mode="causal_prefix"` raises `NotImplementedError` at configuration and encoding boundaries because `X[:, 0]` is a nonnegative current-drop feature rather than a signed `Ip` magnitude proxy. Use `neutral` (`v11_v5` mainline) or `legacy`.
3. Coupled `M3 - M2` scope. Toggling `use_fast_intra` switches WM-TTT updates, WM residual and surge terms, 5 extra TriView input channels (`105 -> 110`), adaptive OOF intra-peak offset, and refit scales together. Isolating gradient updates alone requires a gradient-disabled control arm.
4. Separate baseline epochs across studies. Section 7.1 of `INTERNAL_SOTA_REPORT_V11.md` uses the post-OOF-fix `v11_v5` snapshot (`1507beed1e...`, `Rank pAUC10 = 0.73124`). Phase A2 (Section 5) and exploratory Phase B (Section 6) remain anchored to the earlier pre-OOF-fix `v11_v5` snapshot (`22ae49c6...`, `Rank pAUC10 = 0.72770`) and are reported separately.

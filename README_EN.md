# PhysTT-WM v11: causal J-TEXT to EAST tokamak disruption transfer and dual-timescale online adaptation

[简体中文（默认）](README.md) · **English**

[![CI](https://github.com/rikfish163-rgb/tokamak-final/actions/workflows/ci.yml/badge.svg)](https://github.com/rikfish163-rgb/tokamak-final/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transfer](https://img.shields.io/badge/Transfer-J--TEXT%20%E2%86%92%20EAST-009E73?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-0072B2?style=flat-square)

This repository contains the active `PhysTT-WM v11` (`v11_fix3_tail_rank`, referred to as `v11_v5`) codebase, test suite, and audited experiment artifacts. A frozen physics-informed causal Transformer pretrained on J-TEXT adapts chronologically to EAST discharge streams by combining intra-shot world-model test-time training (WM-TTT), inter-shot slow TriView refits, and causal T6 PID threshold calibration.

## Documentation map

- [Architecture and module taxonomy](docs/ARCHITECTURE_V11.md)
- [`phys_sota` CLI and testing guide](phys_sota/README.md)
- [v11 master audit report (ablation, Phase A2, Phase B, statistical intervals)](phys_sota/results_transformer_v11_sota/INTERNAL_SOTA_REPORT_V11.md)
- [Pure-EAST 15-block retraining and `AdvancedTime` labeling report](phys_sota/results_transformer_v11_sota/EAST_BLOCK_RETRAIN_REPORT.md)
- [Audited v11 artifact directory index](phys_sota/results_transformer_v11_sota/README.md)
- [HDF5 data contract](DATA_CONTRACT.md)

## Main results on EAST `S2_ext2593` (2,593 shots)

All runs execute in strict chronological order on EAST `S2_ext2593` (1,018 disruptive and 1,575 non-disruptive shots). Timely detection requires an alarm more than 30 ms before `DownTime`, checked with exact `Decimal` arithmetic. All 12 runs below share the exact 7-file code snapshot `1507beed1e...` and passed two rounds of independent Codex red-team recomputation (`<= 3.33e-16` metric error, 31,116 sealed receipts and 24 ledger hashes verified).

### 1. Post-OOF-fix `v11_v5` 3-seed component ablation (`seeds = 137, 2025, 777`)

| Window | Arm | OpTPR (`>30 ms`) | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw pAUC10 | Margin pAUC10 | Rank AUROC | Rank pAUC10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full `[0, 2593)` | `M0_frozen` | `67.39±0.00%` | `57.27%` | `16.38%` | `0.6993` | `22.03%` | `0.43851` | `0.43777` | `0.8259` | `0.43717±0.00000` |
| Full `[0, 2593)` | `M1_intra_only` | `71.12±0.00%` | `60.71%` | `16.25%` | `0.7247` | `27.12%` | `0.45815` | `0.45007` | `0.8433` | `0.44516±0.00000` |
| Full `[0, 2593)` | `M2_inter_only` | `90.21±0.30%` | `63.23%` | `17.84%` | `0.8283` | `21.98%` | `0.71128` | `0.71503` | `0.9344` | `0.72746±0.00344` |
| Full `[0, 2593)` | `M3_full_dual` | **`90.34±0.46%`** | **`63.39%`** | `17.65%` | **`0.8301`** | `21.90%` | **`0.71467`** | **`0.72094`** | **`0.9381`** | **`0.73124±0.00032`** |
| `Cold-50` `[0, 50)` | `M2 / M3` | `44.44 / 66.67%` | — | `9.76 / 9.76%` | — | — | `0.33062 / 0.31075` | `0.32069 / 0.23577` | `0.7814 / 0.8853` | `0.30262 / 0.23577` |
| `Cold-100` `[0, 100)` | `M2 / M3` | `70.83 / 80.21%` | — | `11.27 / 12.25%` | — | — | `0.42188 / 0.34743` | `0.54228 / 0.48070` | `0.8667 / 0.8994` | `0.56955 / 0.53278` |
| `Post-100` `[100, 2593)` | `M2 / M3` | `90.84 / 90.67%` | — | `18.14 / 17.89%` | — | — | `0.72083 / 0.72470` | `0.72536 / 0.73134` | `0.9380 / 0.9398` | `0.73490 / 0.73824` |

### 2. Pairwise full-stream contrasts (`n_boot = 2000`)

| Contrast | `Δ OpTPR` (per-seed exact McNemar `p`) | `Δ FPR` | `Δ Rank AUROC` | `Δ Raw pAUC10` | `Δ Rank pAUC10` (3-seed `blk100` envelope) |
|---|---|---:|---|---|---|
| `M1 - M0` (intra alone) | **`+3.73pp`** (`1.37e-08`, 3/3) | `-0.13pp` | **`+0.01739`** (3/3 CI > 0) | **`+0.01964`** (3/3 CI > 0) | `+0.00799` (`[-0.01185, +0.02462]`) |
| `M2 - M0` (inter alone) | **`+22.82pp`** (max `3.09e-54`, 3/3) | `+1.46pp` | **`+0.10851`** (3/3 CI > 0) | **`+0.27277`** (3/3 CI > 0) | **`+0.29029`** (`[+0.24541, +0.33239]`) |
| `M3 - M2` (fast package over inter) | `+0.13pp` (`0.0931, 0.2295, 0.6476`) | `-0.19pp` | `+0.00371` (shot 2/3 CI > 0) | `+0.00339` (3/3 spans 0) | `+0.00378` (`[-0.00923, +0.01677]`) |
| `M3 - M0` (full dual) | **`+22.95pp`** (max `2.98e-55`, 3/3) | `+1.27pp` | **`+0.11222`** (3/3 CI > 0) | **`+0.27616`** (3/3 CI > 0) | **`+0.29407`** (`[+0.25066, +0.33467]`) |

### 3. Claim boundaries and companion studies

- **Intra-shot and inter-shot attribution.** Standalone intra-shot (`M1 - M0`) and standalone inter-shot (`M2 - M0`) both deliver significant sensitivity gains, with inter-shot accounting for most of the improvement (about `16.86pp` from Early `>3000 ms` alarms and `+5.96pp` from Near `30-3000 ms` alarms). Adding the coupled fast intra-shot package (`M3 - M2`) recovers 2 of 9 timely alarms in `Cold-50` and reduces cross-seed `Rank pAUC10` SD by 10.8x (`0.00344` to `0.00032`), but all 9 single-seed full-stream `pAUC10` intervals span zero, `TPR@1% FPR` trails `M2`, and gradient updates are not isolated from other fast features.
- **Phase A2 promotion gate (`KEEP_V11_V5`).** `v11_v6_e3_hybrid` outperformed `v11_v5` on 3 of 3 seeds on `S2_ext2593`, but breached the prespecified `-0.015` guard floor on disjoint `balanced360` dev seed 777 (`-0.02068`). Under fail-closed gating, `v11_v5` remains the official mainline.
- **Phase B two-stage `#86873` handoff and causal rescaling (exploratory).** Anchored to the pre-OOF-fix `v11_v5` baseline with a retrospectively selected `#86873` boundary (index 1900). The online switch controller triggered in 0 of 6 runs, and causal `C1` rescaling gave positive point estimates with zero-crossing intervals on `E3_hybrid`.

## Architecture and causal protocol

Every discharge follows a strict five-step sequence with zero access to unrevealed labels or `adv_time_ms` before sealing:

```text
lock threshold (T6 PID)
  -> score_shot (frozen J-TEXT backbone + slow TriView + optional intra-shot WM-TTT)
  -> seal pre-reveal prediction receipt and fsync gzip ledger (.jsonl.gz)
  -> reveal authoritative HDF5 truth (/meta/IsDisrupt, /meta/DownTime)
  -> update revealed memory and run periodic slow refit + OOF T6 recalibration
```

Read [docs/ARCHITECTURE_V11.md](docs/ARCHITECTURE_V11.md) for the complete module map, snapshot hashing contract, and known engineering boundaries.

## Repository layout

```text
.github/workflows/ci.yml               # GitHub Actions CI (ruff, contract tests, and v11 CPU unit tests)
Makefile                               # Unified developer commands (lint / test-contract / test-v11 / test-all / verify-v11)
pyproject.toml                         # Python 3.11 dependencies, pytest, and ruff settings
DATA_CONTRACT.md                       # J-TEXT / EAST HDF5 schema and split contract
docs/ARCHITECTURE_V11.md               # PhysTT-WM v11 architecture, causal protocol, and module layers
adaptive_transfer/                     # Shared HDF5 I/O (data_io.py) and exact Decimal metrics (protocol_eval.py)
phys_sota/                             # PhysTT-WM v11 models, Phase A2/B runners, and unit tests
  README.md                            # CLI reproduction guide
  phys_transformer_wm_v11.py           # Mainline v11 config, model, engine, and CLI entrypoint
  results_transformer_v11_sota/        # Codex-audited reports, JSON summaries, and compressed shot ledgers
config/                                # Fixed EAST split manifests (read-only contract)
configs/                               # Prospective confirmation template (read-only contract)
splits/                                # Fixed J-TEXT train/val/test shot lists
shot_list/                             # Device shot metadata
tests/test_v11_repo_contract.py        # Repository contract, markdown link, <100 MB, and summary checks
```

## Setup and data contract

This project requires Python 3.11 and `uv`. Raw tokamak HDF5 files are supplied externally via `FUSION_DATA_ROOT`.

```bash
# 1. CPU audit and unit-test environment (matches GitHub Actions CI)
uv sync --frozen --only-group ci --no-install-project
uv pip install --python .venv/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python ruff

# 2. GPU training and full-stream replay environment (Linux + NVIDIA CUDA)
uv sync --frozen --extra dev

# 3. Point to external raw HDF5 root
export FUSION_DATA_ROOT=/absolute/path/to/data
```

Expected data layout:

```text
$FUSION_DATA_ROOT/
├── J-TEXT/unified_hdf5/<shot//100*100>/<shot>.hdf5
└── EAST/unified_hdf5/<shot//100*100>/<shot>.hdf5
```

## Verification and reproduction

```bash
# Run lint, repository-contract checks, and all v11 unit tests
make test-all

# Verify canonical 12-run summary metrics and <100 MB tracked-file contract
make verify-v11

# Reproduce v11_v5 mainline (M3_full_dual, seed 137) on EAST S2_ext2593
.venv/bin/python -m phys_sota.phys_transformer_wm_v11 \
  --preset v11_fix3_tail_rank \
  --mode M3_full_wm_dual \
  --cohort s2 \
  --seed 137 \
  --device cuda \
  --no-use-cache-only \
  --deterministic \
  --out-dir phys_sota/results_transformer_v11_sota/custom_m3_seed137
```

See [phys_sota/README.md](phys_sota/README.md) for Phase A2 gate, Pure-EAST block retraining, Phase B handoff, and causal calibration commands.

## Citation and license

See [CITATION.cff](CITATION.cff) for citation metadata. This code is distributed under the [MIT license](LICENSE).

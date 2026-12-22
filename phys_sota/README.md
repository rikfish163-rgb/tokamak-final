# `phys_sota` package guide

`phys_sota` implements the `PhysTT-WM v11` cross-tokamak disruption warning mainline (`J-TEXT -> EAST`), its chronological online adaptation components, and the Phase A2 and Phase B evaluation suites.

Read [docs/ARCHITECTURE_V11.md](../docs/ARCHITECTURE_V11.md) for the full module taxonomy and dataflow diagram. Read [results_transformer_v11_sota/INTERNAL_SOTA_REPORT_V11.md](results_transformer_v11_sota/INTERNAL_SOTA_REPORT_V11.md) for all audited numbers and statistical intervals.

## Quick checks from repository root

Run lint and unit tests using the top-level `Makefile`:

```bash
make lint
make test-ci
make test-v11
make verify-v11
```

## Common CLI commands

Run every command from `/path/to/tokamak-final` (the `code/` checkout root) with `FUSION_DATA_ROOT` pointing to external HDF5 data.

### 1. Run `v11_v5` mainline or component ablations (`M0` to `M3`)

```bash
.venv/bin/python -m phys_sota.phys_transformer_wm_v11 \
  --preset v11_fix3_tail_rank \
  --ablation M3_full_wm_dual \
  --cohort s2 \
  --seed 137 \
  --device cuda \
  --no-use-cache-only \
  --deterministic \
  --out-dir phys_sota/results_transformer_v11_sota/custom_m3_seed137
```

Replace `--ablation` with `M0_frozen`, `M1_intra_wm_ttt_only`, or `M2_inter_only` to run the matched ablation arms.

### 2. Evaluate the Phase A2 promotion gate (`v11_v5` vs `v11_v6_e3_hybrid`)

```bash
.venv/bin/python -m phys_sota.eval_phase_a_gate \
  --root phys_sota/results_transformer_v11_sota/phase_a2_3seed
```

### 3. Run Pure-EAST block retraining (`E0` to `E3`)

```bash
.venv/bin/python -m phys_sota.east_block_retrain_study \
  --arm E3_adv_safe50_buf20 \
  --device cuda
```

### 4. Run Phase B two-stage handoff and causal cross-regime calibration

```bash
.venv/bin/python -m phys_sota.two_stage_handoff_study \
  --label-mode E3_hybrid \
  --seed 137 \
  --handoff-index 1900 \
  --deterministic

.venv/bin/python -m phys_sota.causal_cross_regime_calibration \
  --handoff-dir phys_sota/results_transformer_v11_sota/phase_b_handoff_E3_hybrid_h1900_seed137 \
  --transfer-dir phys_sota/results_transformer_v11_sota/phase_a2_3seed/s2_v5_seed137
```

## Test suites

| Test file | Coverage |
|---|---|
| `phys_sota/tests/test_phys_transformer_wm_v11.py` | Strict `>30 ms` targets, neutral `Ip-band` parity (fast and fallback OOF, live ndarray, clone), `E3_hybrid` guards, Phase A2 gate fail-closed checks, and full runtime snapshot manifest |
| `phys_sota/tests/test_two_stage_handoff.py` | Phase B Pure-EAST T6 PID handoff controller, receipt parity, and deterministic replay |
| `phys_sota/tests/test_causal_cross_regime_calibration.py` | Causal cross-regime rescaling, byte-bound receipt SHA-256 verification, and trace equivariance |
| `phys_sota/tests/test_east_block_retrain.py` | Chronological Pure-EAST block scheduling and `AdvancedTime` label construction |
| `phys_sota/tests/test_phys_transformer_wm_v10.py` | v10 base model, IQR alignment, and OOF parity regressions |
| `phys_sota/tests/test_phys_transformer_wm.py` | Base world-model architecture, Meta-TTT, and CUDA runtime checks |

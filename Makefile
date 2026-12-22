# Developer workflow tasks for PhysTT-WM v11 (J-TEXT -> EAST).
SHELL := /bin/bash
PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else command -v python3; fi)
RUFF := $(shell if [ -x .venv/bin/ruff ]; then echo .venv/bin/ruff; else command -v ruff; fi)

V11_SOURCES := \
	adaptive_transfer/__init__.py \
	adaptive_transfer/data_io.py \
	adaptive_transfer/protocol_eval.py \
	phys_sota/phys_transformer_wm.py \
	phys_sota/phys_transformer_wm_v10.py \
	phys_sota/phys_transformer_wm_v11.py \
	phys_sota/run_wm_s2_study.py \
	phys_sota/thresholds_multi.py \
	phys_sota/eval_phase_a_gate.py \
	phys_sota/two_stage_handoff_study.py \
	phys_sota/causal_cross_regime_calibration.py \
	phys_sota/east_block_retrain_study.py \
	phys_sota/east_scratch_crossover.py \
	phys_sota/report_internal_sota_v11.py \
	phys_sota/train_source_v11_stride.py

V11_TESTS := \
	phys_sota/tests/test_phys_transformer_wm_v11.py \
	phys_sota/tests/test_two_stage_handoff.py \
	phys_sota/tests/test_causal_cross_regime_calibration.py \
	phys_sota/tests/test_east_block_retrain.py \
	phys_sota/tests/test_world_model_targets.py \
	phys_sota/tests/test_physics_features.py

CONTRACT_TESTS := tests/test_v11_repo_contract.py

.PHONY: help lint test-contract test-v11 test-all verify-v11 repo-size

help:
	@printf "Targets:\n"
	@printf "  make lint           Run ruff lint checks on active v11 modules and tests\n"
	@printf "  make test-contract  Run repository-contract, link, and artifact-integrity tests\n"
	@printf "  make test-v11       Run PhysTT-WM v11, handoff, calibration, block-retrain, and feature tests\n"
	@printf "  make test-all       Run lint, test-contract, and test-v11\n"
	@printf "  make verify-v11     Print verified 12-run v11_v5 summary and check repository contracts\n"
	@printf "  make repo-size      Report tracked file count and top 15 largest tracked files\n"

lint:
	$(RUFF) check $(V11_SOURCES) $(V11_TESTS) $(CONTRACT_TESTS)

test-contract:
	$(PYTHON) -m pytest -q $(CONTRACT_TESTS)

test-v11:
	$(PYTHON) -m pytest -q $(V11_TESTS)

test-all: lint test-contract test-v11

verify-v11: test-contract
	$(PYTHON) -c 'import json, pathlib; p = pathlib.Path("phys_sota/results_transformer_v11_sota/v11_v5_oof_fixed_ablation_3seed/v11_v5_oof_fixed_ablation_3seed_summary.json"); s = json.loads(p.read_text()); m3 = s["arms"]["M3"]["aggregate"]["full"]; snap = s["code_snapshot_sha256"][:10]; op = m3["op_tpr"]["mean"] * 100.0; fpr = m3["fpr"]["mean"] * 100.0; rp = m3["rank"]["pauc10_shen"]["mean"]; rs = m3["rank"]["pauc10_shen"]["std"]; print(f"v11_v5 M3 (3-seed, snapshot {snap}): OpTPR={op:.2f}%, FPR={fpr:.2f}%, Rank pAUC10={rp:.5f}+-{rs:.5f}")'

repo-size:
	@printf "Tracked files: %s\n" "$$(git ls-files | wc -l)"
	@git ls-files -z | xargs -0 du -h 2>/dev/null | sort -hr | head -n 15

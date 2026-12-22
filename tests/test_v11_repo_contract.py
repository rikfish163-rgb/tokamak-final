"""Repository contract and artifact integrity tests for the PhysTT-WM v11 mainline."""
from __future__ import annotations

import importlib
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
V11_ROOT = ROOT / "phys_sota" / "results_transformer_v11_sota"


def test_no_tracked_file_at_or_above_100_mb() -> None:
    if not (ROOT / ".git").is_dir():
        pytest.skip("git metadata unavailable")
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).split(b"\0")
    offenders = []
    for raw in tracked:
        if not raw:
            continue
        p = ROOT / raw.decode("utf-8")
        if p.is_file() and p.stat().st_size >= 100_000_000:
            offenders.append(str(p.relative_to(ROOT)))
    assert offenders == []


def test_bilingual_readmes_are_synced_and_cross_linked() -> None:
    zh_default = (ROOT / "README.md").read_text(encoding="utf-8")
    zh_mirror = (ROOT / "README_CN.md").read_text(encoding="utf-8")
    en = (ROOT / "README_EN.md").read_text(encoding="utf-8")

    assert zh_default == zh_mirror
    assert "[English](README_EN.md)" in zh_default
    assert "[简体中文](README.md)" in en or "[简体中文（默认）](README.md)" in en
    assert "PhysTT-WM v11" in zh_default
    assert "PhysTT-WM v11" in en


def test_markdown_relative_links_resolve() -> None:
    docs = [
        ROOT / "README.md",
        ROOT / "README_CN.md",
        ROOT / "README_EN.md",
        ROOT / "docs" / "ARCHITECTURE_V11.md",
        ROOT / "phys_sota" / "README.md",
        V11_ROOT / "README.md",
    ]
    broken: list[tuple[str, str]] = []
    for doc in docs:
        assert doc.is_file(), f"Missing doc: {doc}"
        txt = doc.read_text(encoding="utf-8")
        for m in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", txt):
            target = m.group(1).strip()
            if "://" in target or target.startswith("#") or target.startswith("mailto:"):
                continue
            rel = target.split("#", 1)[0]
            if not rel:
                continue
            if not (doc.parent / rel).resolve().exists():
                broken.append((str(doc.relative_to(ROOT)), target))
    assert broken == []


def test_core_v11_modules_import_cleanly() -> None:
    modules = (
        "adaptive_transfer",
        "adaptive_transfer.data_io",
        "adaptive_transfer.protocol_eval",
        "phys_sota",
        "phys_sota.phys_transformer_wm",
        "phys_sota.phys_transformer_wm_v10",
        "phys_sota.phys_transformer_wm_v11",
        "phys_sota.run_wm_s2_study",
        "phys_sota.eval_phase_a_gate",
        "phys_sota.two_stage_handoff_study",
        "phys_sota.causal_cross_regime_calibration",
        "phys_sota.east_block_retrain_study",
    )
    for name in modules:
        mod = importlib.import_module(name)
        assert mod is not None


def test_canonical_jtext_and_east_splits_are_intact() -> None:
    train = {ln.strip() for ln in (ROOT / "splits/train.txt").read_text().splitlines() if ln.strip()}
    val = {ln.strip() for ln in (ROOT / "splits/val.txt").read_text().splitlines() if ln.strip()}
    test = {ln.strip() for ln in (ROOT / "splits/test.txt").read_text().splitlines() if ln.strip()}
    assert (len(train), len(val), len(test)) == (1353, 160, 220)
    assert len(train | val | test) == 1733

    east_b360 = json.loads((ROOT / "config/splits/east_hdf5_authoritative_balanced360_v1.json").read_text())
    assert east_b360 is not None


def test_canonical_v11_v5_12run_summary_integrity() -> None:
    summary_path = V11_ROOT / "v11_v5_oof_fixed_ablation_3seed" / "v11_v5_oof_fixed_ablation_3seed_summary.json"
    assert summary_path.is_file()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["code_snapshot_sha256"] == "1507beed1e0b820033416a8a0abca92ca7a2d4df3d925070494648272c3fc796"
    assert set(data["arms"].keys()) == {"M0", "M1", "M2", "M3"}
    for arm in ("M0", "M1", "M2", "M3"):
        assert set(data["arms"][arm]["seeds"].keys()) == {"137", "2025", "777"}
    m3 = data["arms"]["M3"]["aggregate"]["full"]
    assert abs(m3["op_tpr"]["mean"] - 0.90340537) < 1e-5
    assert abs(m3["fpr"]["mean"] - 0.17650794) < 1e-5
    assert abs(m3["rank"]["pauc10_shen"]["mean"] - 0.73124188) < 1e-5
    assert abs(m3["rank"]["pauc10_shen"]["std"] - 0.00031828) < 1e-5

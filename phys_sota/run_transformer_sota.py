"""RTX 3070 CUDA Evaluation Harness for `PhysTT-FastSlow` & Causal Dual-Family Fusion (`PhysTT + PhysTree r6_sota`).

Provides 100% apples-to-apples parity with `run_transfer_sota.py` (`r6_sota`):
  - Exact same `phys51_sota` feature cache (`PhysicsFeatureCache`, `stride=5`), HDF5 loader, and `TokamakSpec`.
  - Exact same strict `Decimal` `>30 ms` evaluator (`evaluate_stream_sota`, `check_sota_bar`),
    SHA-256 sealed ledgers (`predict -> seal -> reveal -> update`), and `T6_smooth_oof_logit_pid`.
  - Native RTX 3070 CUDA execution (`OMP_NUM_THREADS=2`, VRAM `< 2.5 GB`) with zero CPU interference.
  - Full 7-rung ablation (`R0..R5 + R5a`), full chronological 2,953-shot `S3_all2953` + 7-window curve,
    bidirectional reverse `EAST -> J-TEXT TEST220`, stripped-diagnostic stress (`no_CIII/no_Bt/no_Mir`),
    and strictly causal Heterogeneous Dual-Family Fusion (`PhysTT-FastSlow + PhysTree r6_sota`).

Strict File Scope:
  - Writes ONLY under `code/phys_sota/results_transformer/`.
"""
from __future__ import annotations

import os

# Keep CPU thread footprint minimal while running CUDA (coexists politely with CPU jobs)
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import argparse
import gc
import gzip
import inspect
import json
import math
import resource
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch

_torch_thr = int(os.environ.get("PHYSTT_TORCH_THREADS", "2"))
if _torch_thr > 0:
    torch.set_num_threads(_torch_thr)

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from adaptive_transfer.data_io import (
    ShotOutcome,
    ShotSignals,
    build_east_audit_table,
    get_east_era,
    get_east_quarter,
    load_east_splits,
    load_jtext_splits,
    read_outcome,
)
from adaptive_transfer.protocol_eval import (
    SENTINEL_SCORE,
    classify_alarm,
    eligible_mask,
    verify_sealed_ledger,
    write_sealed_ledger,
)
from phys_sota.engine import (
    ATTRIB_LABELS,
    _mask_signal_channels,
    _two_step_envelope,
    check_sota_bar,
    evaluate_stream_sota,
)
from phys_sota.models_fast_slow import PATHWAY_NAMES
from phys_sota.online_fusion import (
    CausalOnlineHedgeWeighter,
    DualTimescaleFusionWeighter,
    DualTimescaleWeightConfig,
    OnlineHedgeConfig,
    compute_family_timely_margin,
    plot_robustness_weight_trajectory,
    summarize_prior_sensitivity,
)
from phys_sota.phys_transformer import (
    ABLATION_MODES,
    PhysTTConfig,
    PhysTTFastSlowModel,
    PhysTTRiskOutput,
    build_phystt_model,
)
from phys_sota.physics_features import (
    CACHE_VERSION,
    N_FEATURES,
    PATHWAY_SLICES,
    STRIDE,
    PhysicsFeatureCache,
    PhysicsShotData,
    PhysicsSourceScales,
    TokamakSpec,
    batch_extract,
    get_tokamak_spec,
)
from phys_sota.thresholds_multi import (
    BaseThresholdPolicy,
    ThresholdConfig,
    _call_oof_scorer,
    causal_ewma_1d,
    make_threshold_policy,
)

RESULTS_TT_DIR = Path(
    os.environ.get("PHYSTT_RESULTS_DIR", str(_THIS_DIR / "results_transformer"))
).resolve()
CKPT_TT_DIR = RESULTS_TT_DIR / "checkpoints"
PLOTS_TT_DIR = RESULTS_TT_DIR / "plots"

R6_DIR = _THIS_DIR / "results_r6"
R6_LOCKED_CFG_JSON = R6_DIR / "locked_config_r6.json"
R6_LEDGER_DIR = R6_DIR / "ledgers_r6_sota"
R6_CKPT_PATH = R6_DIR / "checkpoints" / "r6_v1_jtext_transfer_foundation.joblib"
R6_RESULTS_JSON = R6_DIR / "locked_results_r6_sota.json"
R6_GEN_PROOFS_JSON = R6_DIR / "gen_proofs_r6_sota.json"
R6_S3_ABL_JSON = R6_DIR / "r0_5_s3_r6_sota.json"
R6B_DIR = _THIS_DIR / "results_r6b"
R6B_LEDGER_DIR = R6B_DIR / "ledgers_r6b_sota"
R6B_RESULTS_JSON = R6B_DIR / "locked_results_r6b_sota.json"


def set_results_dir(path: Path) -> None:
    global RESULTS_TT_DIR, CKPT_TT_DIR, PLOTS_TT_DIR
    p = Path(path).resolve()
    os.environ["PHYSTT_RESULTS_DIR"] = str(p)
    RESULTS_TT_DIR = p
    CKPT_TT_DIR = p / "checkpoints"
    PLOTS_TT_DIR = p / "plots"


ACTIVE_ARCH: str = "v3"
_BASE_CACHE_VERSION: str = CACHE_VERSION
_BASE_N_FEATURES: int = N_FEATURES
_BASE_PHYSTT_CFG = PhysTTConfig
_BASE_PHYSTT_MDL = PhysTTFastSlowModel
_BASE_PHYSTT_BLD = build_phystt_model


class _PhysV5CacheAdapter:
    """Drop-in `PhysicsFeatureCache`-compatible adapter backed by isolated `.cache_v5/` (`phys65_v5`)."""

    CACHE_VERSION: str = "phys65_v5"

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        data_root: str | Path | None = None,
        enabled: bool = True,
    ) -> None:
        from phys_sota.physics_theorems import PhysV5FeatureCache, extract_phys65_v5

        self.enabled = bool(enabled)
        self.data_root = Path(data_root) if data_root is not None else None
        self._v5_cache = PhysV5FeatureCache(cache_dir=cache_dir, data_root=self.data_root)
        self._base_cache = PhysicsFeatureCache(data_root=self.data_root, enabled=self.enabled)
        self._extract_fn = extract_phys65_v5

    def load_signals(
        self,
        device: str,
        shot: int,
        *,
        trim_start_sec: float | None = None,
    ) -> ShotSignals:
        return self._base_cache.load_signals(device, shot, trim_start_sec=trim_start_sec)

    def get_or_fit_source_scales(
        self,
        jtext_train_shots: Sequence[int] | None = None,
        *,
        stride: int = STRIDE,
        force: bool = False,
        source_device: str = "J-TEXT",
        device_spec: TokamakSpec | None = None,
    ) -> PhysicsSourceScales:
        return self._base_cache.get_or_fit_source_scales(
            jtext_train_shots,
            stride=stride,
            force=force,
            source_device=source_device,
            device_spec=device_spec,
        )

    def extract(
        self,
        device: str,
        shot: int,
        *,
        stride: int = STRIDE,
        source_scales: PhysicsSourceScales | None = None,
        trim_start_sec: float | None = None,
        device_spec: TokamakSpec | None = None,
    ) -> Any:
        if not self.enabled:
            sig = self.load_signals(device, shot, trim_start_sec=trim_start_sec)
            return self._extract_fn(sig, stride=stride, source_scales=source_scales, device_spec=device_spec)
        return self._v5_cache.extract(
            device,
            shot,
            stride=stride,
            source_scales=source_scales,
            trim_start_sec=trim_start_sec,
            device_spec=device_spec,
        )


def _make_feature_cache(
    *,
    data_root: str | Path | None = None,
    enabled: bool = True,
) -> Any:
    """Return active feature cache (`PhysV5FeatureCache` adapter for `v5`/`v6`/`v7`, `PhysicsFeatureCache` for `v3`/`ple`)."""
    if ACTIVE_ARCH in ("v5", "v6", "v7"):
        return _PhysV5CacheAdapter(data_root=data_root, enabled=enabled)
    return PhysicsFeatureCache(data_root=data_root, enabled=enabled)


def _extract_shot_features(
    sig: ShotSignals,
    *,
    stride: int = STRIDE,
    source_scales: PhysicsSourceScales | None = None,
    device_spec: TokamakSpec | None = None,
) -> Any:
    """Extract `phys65_v5` when `ACTIVE_ARCH in ('v5', 'v6', 'v7')`, else `phys51_sota`."""
    if ACTIVE_ARCH in ("v5", "v6", "v7"):
        from phys_sota.physics_theorems import extract_phys65_v5

        return extract_phys65_v5(sig, stride=stride, source_scales=source_scales, device_spec=device_spec)
    return batch_extract(sig, stride=stride, source_scales=source_scales, device_spec=device_spec)


def _to_phys51_shot_data(sd: Any) -> PhysicsShotData:
    """Slice `phys65_v5` shot data cleanly to its exact 51-feature `phys51_sota` prefix for Tree partners."""
    if isinstance(sd, PhysicsShotData) and sd.X.shape[1] == _BASE_N_FEATURES:
        return sd
    X51 = np.ascontiguousarray(sd.X[:, :_BASE_N_FEATURES], dtype=np.float32) if len(sd.X) > 0 else np.empty(
        (0, _BASE_N_FEATURES), dtype=np.float32
    )
    return PhysicsShotData(
        times_grid=sd.times_grid,
        X=X51,
        vde_power=sd.vde_power,
        coherence=sd.coherence,
        fault_masks=sd.fault_masks,
        ip_init_A=float(sd.ip_init_A),
        ip_band=str(sd.ip_band),
    )


def set_arch(arch: str) -> None:
    """Switch active Transformer backend (`v3`, `ple` v4, `v5`, or `v6` SOTA Physics-Theorem PhysTT)."""
    global ACTIVE_ARCH, PhysTTConfig, PhysTTFastSlowModel, build_phystt_model, CACHE_VERSION, N_FEATURES
    ACTIVE_ARCH = str(arch)
    if arch == "v3":
        PhysTTConfig = _BASE_PHYSTT_CFG
        PhysTTFastSlowModel = _BASE_PHYSTT_MDL
        build_phystt_model = _BASE_PHYSTT_BLD
        CACHE_VERSION = _BASE_CACHE_VERSION
        N_FEATURES = _BASE_N_FEATURES
    elif arch == "ple":
        from phys_sota.phys_transformer_ple import (
            PhysTTPLEConfig as _Cfg,
        )
        from phys_sota.phys_transformer_ple import (
            PhysTTPLEModel as _Mdl,
        )
        from phys_sota.phys_transformer_ple import (
            build_phystt_ple_model as _Bld,
        )

        PhysTTConfig = _Cfg
        PhysTTFastSlowModel = _Mdl
        build_phystt_model = _Bld
        CACHE_VERSION = _BASE_CACHE_VERSION
        N_FEATURES = _BASE_N_FEATURES
    elif arch == "v5":
        from phys_sota.phys_transformer_v5 import (
            PhysTTv5Config as _CfgV5,
        )
        from phys_sota.phys_transformer_v5 import (
            PhysTTv5Model as _MdlV5,
        )
        from phys_sota.phys_transformer_v5 import (
            build_phystt_v5_model as _BldV5,
        )
        from phys_sota.physics_theorems import CACHE_VERSION_V5, N_FEATURES_V5

        PhysTTConfig = _CfgV5
        PhysTTFastSlowModel = _MdlV5
        build_phystt_model = _BldV5
        CACHE_VERSION = CACHE_VERSION_V5
        N_FEATURES = N_FEATURES_V5
    elif arch == "v6":
        from phys_sota.phys_transformer_v6 import (
            PhysTTv6Config as _CfgV6,
        )
        from phys_sota.phys_transformer_v6 import (
            PhysTTv6Model as _MdlV6,
        )
        from phys_sota.phys_transformer_v6 import (
            build_phystt_v6_model as _BldV6,
        )
        from phys_sota.physics_theorems import CACHE_VERSION_V5, N_FEATURES_V5

        PhysTTConfig = _CfgV6
        PhysTTFastSlowModel = _MdlV6
        build_phystt_model = _BldV6
        CACHE_VERSION = CACHE_VERSION_V5
        N_FEATURES = N_FEATURES_V5
    elif arch == "v7":
        from phys_sota.phys_transformer_v7 import (
            PhysTTv7Config as _CfgV7,
        )
        from phys_sota.phys_transformer_v7 import (
            PhysTTv7Model as _MdlV7,
        )
        from phys_sota.phys_transformer_v7 import (
            build_phystt_v7_model as _BldV7,
        )
        from phys_sota.physics_theorems import CACHE_VERSION_V5, N_FEATURES_V5

        PhysTTConfig = _CfgV7
        PhysTTFastSlowModel = _MdlV7
        build_phystt_model = _BldV7
        CACHE_VERSION = CACHE_VERSION_V5
        N_FEATURES = N_FEATURES_V5
    else:
        raise ValueError(f"Unknown arch={arch!r}; expected one of ('v3', 'ple', 'v5', 'v6', 'v7')")


# ---------------------------------------------------------------------------
# Formatting, JSON & Hardware Telemetry Utilities
# ---------------------------------------------------------------------------


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _vram_peak_mb() -> float:
    if torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    return 0.0


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _fmt_pct(v: float | None) -> str:
    return "  n/a " if v is None else f"{100.0 * v:5.2f}%"


def _fmt_f4(v: float | None) -> str:
    return "  n/a " if v is None else f"{v:.4f}"


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(x) for x in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def save_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_clean(payload), indent=2, allow_nan=False)
    path.write_text(text, encoding="utf-8")
    return sha256(text.encode("utf-8")).hexdigest()


def _read_gz_jsonl(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def compact_line(label: str, m: dict[str, Any], rt: dict[str, Any] | None = None) -> str:
    taf = m.get("tpr_at_fpr") or {}
    r10 = taf.get("10%", {}).get("tpr")
    r15 = taf.get("15%", {}).get("tpr")
    r20 = taf.get("20%", {}).get("tpr")
    mrg20 = ((m.get("margin_ranking") or {}).get("tpr_at_fpr") or {}).get("20%", {}).get("tpr")
    med = m.get("median_lead_ms")
    med_s = "n/a" if med is None else f"{med:.0f}ms"
    extra = ""
    if rt:
        jt_sh = rt.get("mean_jtext_contribution_share")
        gap = rt.get("mean_train_vs_oof_auc_gap")
        t_s = f"{rt['elapsed_sec']:.1f}s" if "elapsed_sec" in rt else ""
        parts = []
        if jt_sh is not None:
            parts.append(f"JT={100.0 * jt_sh:4.1f}%")
        if gap is not None:
            parts.append(f"gap={gap:.3f}")
        if t_s:
            parts.append(t_s)
        if parts:
            extra = " | " + " ".join(parts)
    return (
        f"{label:32s} | OpTPR={_fmt_pct(m.get('operational_tpr'))} "
        f"(Near={_fmt_pct(m.get('near_tpr'))} Early={_fmt_pct(m.get('early_rate'))}) "
        f"| FPR={_fmt_pct(m.get('fpr'))} (rMax={_fmt_pct(m.get('rolling_100_max_fpr'))}) "
        f"| AUC={_fmt_f4(m.get('timely_auroc'))} pAUC10={_fmt_f4(m.get('pauc10_shen'))} "
        f"| @10/15/20={_fmt_pct(r10)}/{_fmt_pct(r15)}/{_fmt_pct(r20)} "
        f"| mrg@20={_fmt_pct(mrg20)} | med={med_s}{extra}"
    )


def print_subgroup_brief(m: dict[str, Any]) -> None:
    subs = m.get("subgroups") or {}
    for gname in ("by_era", "by_ip_band", "by_bt_fault", "by_ciii_fault", "by_adv_time"):
        grp = subs.get(gname) or {}
        if not grp:
            continue
        parts = [
            f"{k}[D={v['D']}/N={v['N']}: TPR={_fmt_pct(v['operational_tpr'])} FPR={_fmt_pct(v['fpr'])} AUC={_fmt_f4(v['timely_auroc'])}]"
            for k, v in grp.items()
        ]
        print(f"    {gname:14s}: " + " ; ".join(parts), flush=True)
    ps = m.get("provenance_splits") or {}
    if ps.get("TV_TEST_only"):
        tv = ps["TV_TEST_only"]
        print(
            f"    {'TV_TEST_only':14s}: D={tv['D']}/N={tv['N']} TPR={_fmt_pct(tv['operational_tpr'])} "
            f"FPR={_fmt_pct(tv['fpr'])} AUC={_fmt_f4(tv['timely_auroc'])} "
            f"pAUC10={_fmt_f4(tv.get('pauc10_shen'))}",
            flush=True,
        )


def _compute_slice_metrics(
    scored_records: Sequence[dict[str, Any]],
    *,
    deadline_ms: float = 30.0,
    near_upper_ms: float = 3000.0,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    n = len(scored_records)
    for label, k in (("first_20", 20), ("first_60", 60), ("first_120", 120), ("first_half", n // 2)):
        if n >= max(20, k) and k >= 20:
            sub = scored_records[:k]
            m = evaluate_stream_sota(sub, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms, audit_meta=None)
            out[label] = {
                "D": m["D"],
                "N": m["N"],
                "operational_tpr": m.get("operational_tpr"),
                "fpr": m.get("fpr"),
                "timely_auroc": m.get("timely_auroc"),
                "pauc10_shen": m.get("pauc10_shen"),
            }
    return out


def _compute_deployment_buckets(
    scored_records: Sequence[dict[str, Any]],
    *,
    deadline_ms: float = 30.0,
    near_upper_ms: float = 3000.0,
) -> list[dict[str, Any]]:
    n = len(scored_records)
    ranges = [
        ("1-20", 0, 20),
        ("21-50", 20, 50),
        ("51-150", 50, 150),
        ("151-500", 150, 500),
        ("501+", 500, n),
    ]
    buckets: list[dict[str, Any]] = []
    for label, lo, hi in ranges:
        if lo >= n:
            break
        sub = scored_records[lo : min(hi, n)]
        if not sub:
            continue
        m = evaluate_stream_sota(sub, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms, audit_meta=None)
        buckets.append(
            {
                "bucket": label,
                "shot_range": f"{lo + 1}-{min(hi, n)}",
                "n_shots": len(sub),
                "D": m["D"],
                "N": m["N"],
                "operational_tpr": m.get("operational_tpr"),
                "fpr": m.get("fpr"),
                "timely_auroc": m.get("timely_auroc"),
                "pauc10_shen": m.get("pauc10_shen"),
            }
        )
    return buckets


def _compute_fine_chronological_curve(
    scored_records: Sequence[dict[str, Any]],
    *,
    deadline_ms: float = 30.0,
    near_upper_ms: float = 3000.0,
) -> list[dict[str, Any]]:
    n = len(scored_records)
    windows = [
        (0, 20, "1-20"),
        (20, 50, "21-50"),
        (50, 150, "51-150"),
        (150, 500, "151-500"),
        (500, 1000, "501-1000"),
        (1000, 2000, "1001-2000"),
        (2000, n, f"2001-{n}"),
    ]
    curve: list[dict[str, Any]] = []
    for lo, hi, lbl in windows:
        if lo >= n:
            break
        sub = scored_records[lo : min(hi, n)]
        if not sub:
            continue
        sm = evaluate_stream_sota(sub, deadline_ms=deadline_ms, near_upper_ms=near_upper_ms, audit_meta=None)
        curve.append(
            {
                "window": lbl,
                "D": sm["D"],
                "N": sm["N"],
                "operational_tpr": sm.get("operational_tpr"),
                "fpr": sm.get("fpr"),
                "timely_auroc": sm.get("timely_auroc"),
                "pauc10_shen": sm.get("pauc10_shen"),
                "tpr_at_fpr": sm.get("tpr_at_fpr"),
            }
        )
    return curve


# ---------------------------------------------------------------------------
# Configuration & Source Foundation Bundle
# ---------------------------------------------------------------------------


@dataclass
class PhysTTSotaConfig:
    """Serializable, SHA-256 hashable run config for `PhysTT-FastSlow`."""

    name: str = "phystt_fastslow_sota"
    ablation_mode: str = "R5_full_phystt"

    # Explicit ablation toggles (synced with PhysTTConfig.for_ablation)
    use_jtext_core: bool = True
    use_fast_intra: bool = True
    use_slow_inter: bool = True
    use_slow_lora: bool = True
    use_slow_head: bool = True
    use_rsi_warm_prior: bool = True

    # Threshold policy (exact parity with r6_sota: T6_smooth_oof_logit_pid)
    policy_name: str = "T6_smooth_oof_logit_pid"

    # Overrides forwarded to PhysTTConfig and ThresholdConfig
    model_overrides: dict[str, Any] = field(default_factory=dict)
    threshold_overrides: dict[str, Any] = field(
        default_factory=lambda: {
            "alpha_target": 0.158,
            "alpha_ceiling": 0.182,
            "ewma_tau_ms": 0.0,
            "use_regime_bands": False,
        }
    )

    # Protocol & Runtime
    source_tag: str = "phystt_v1"
    source_device: str = "J-TEXT"
    target_device: str = "EAST"
    deadline_ms: float = 30.0
    near_upper_ms: float = 3000.0
    trim_start_sec: float | None = None
    mask_channels: tuple[str, ...] = ()
    stride: int = STRIDE
    seed: int = 137

    def to_threshold_config(self) -> ThresholdConfig:
        base = ThresholdConfig(policy_name=self.policy_name).serialize()
        base.update(self.threshold_overrides)
        base["policy_name"] = self.policy_name
        base["deadline_ms"] = float(self.deadline_ms)
        return ThresholdConfig(**base)

    def serialize(self) -> dict[str, Any]:
        return asdict(self)

    def config_sha256(self) -> str:
        raw = json.dumps(self.serialize(), sort_keys=True, separators=(",", ":"))
        return sha256(raw.encode("utf-8")).hexdigest()


def config_from_dict(d: dict[str, Any]) -> PhysTTSotaConfig:
    valid = set(PhysTTSotaConfig().serialize().keys())
    clean: dict[str, Any] = {}
    for k, v in d.items():
        if k not in valid:
            continue
        if k == "mask_channels" and isinstance(v, list):
            clean[k] = tuple(v)
        else:
            clean[k] = v
    return PhysTTSotaConfig(**clean)


@dataclass
class PhysTTSourceBundle:
    """Reusable frozen J-TEXT (or EAST for reverse transfer) `PhysTT-FastSlow` foundation."""

    tag: str
    source_scales: PhysicsSourceScales
    model: PhysTTFastSlowModel
    source_summary: dict[str, Any]


def _eval_source_model(
    model: PhysTTFastSlowModel,
    shots: Sequence[tuple[PhysicsShotData, ShotOutcome]],
    threshold: float,
    *,
    deadline_ms: float = 30.0,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for sd, out in shots:
        rout = model.score_shot(sd, compute_shap=False)
        t = sd.times_grid
        z = causal_ewma_1d(t, rout.total_logit, ewma_tau_ms=0.0)
        env = _two_step_envelope(z)
        hit = np.flatnonzero(env >= threshold)
        alarm_time = float(t[int(hit[0])]) if len(hit) > 0 else None
        down = out.down_time if out.is_disrupt else None
        elig = eligible_mask(t, down, deadline_ms=deadline_ms)
        tpeak = float(np.max(env[elig])) if (len(env) > 0 and np.any(elig)) else SENTINEL_SCORE
        records.append(
            {
                "shot": int(out.shot),
                "is_disrupt": bool(out.is_disrupt),
                "down_time": down,
                "alarm_time": alarm_time,
                "threshold": float(threshold),
                "timely_peak": tpeak,
                "margin_peak": float(tpeak - threshold) if math.isfinite(tpeak) else SENTINEL_SCORE,
            }
        )
    return evaluate_stream_sota(records, deadline_ms=deadline_ms, audit_meta=None)


def build_or_load_phystt_source(
    checkpoint_dir: Path = CKPT_TT_DIR,
    *,
    tag: str = "phystt_v1",
    model_overrides: dict[str, Any] | None = None,
    cache: PhysicsFeatureCache | None = None,
    force_retrain: bool = False,
    data_root: Path | None = None,
) -> PhysTTSourceBundle:
    """Train or load cached frozen J-TEXT `PhysTT-FastSlow` foundation on J-TEXT train/val only."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fcache = cache if cache is not None else _make_feature_cache(data_root=data_root, enabled=True)
    jt_spec = get_tokamak_spec("J-TEXT")
    scales = fcache.get_or_fit_source_scales(source_device="J-TEXT", device_spec=jt_spec)

    model_path = ckpt_dir / f"{tag}_jtext_phystt_foundation.pt"
    meta_path = ckpt_dir / f"{tag}_jtext_phystt_meta.json"
    if not force_retrain and not model_path.exists() and ACTIVE_ARCH in ("v6", "v7"):
        import shutil

        for fb_dir_name in ("results_transformer_v6", "results_transformer_v5"):
            fb_model = _THIS_DIR / fb_dir_name / "checkpoints" / f"{tag}_jtext_phystt_foundation.pt"
            if fb_model.exists():
                shutil.copy2(fb_model, model_path)
                fb_meta = _THIS_DIR / fb_dir_name / "checkpoints" / f"{tag}_jtext_phystt_meta.json"
                if fb_meta.exists() and not meta_path.exists():
                    shutil.copy2(fb_meta, meta_path)
                break
    summary: dict[str, Any] = {}
    if meta_path.exists() and not force_retrain:
        try:
            summary = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary = {}

    if not force_retrain and model_path.exists():
        model = PhysTTFastSlowModel.load(model_path, device_spec=jt_spec)
        return PhysTTSourceBundle(tag=tag, source_scales=scales, model=model, source_summary=summary)

    jt_splits = load_jtext_splits()

    def _load_split(sids: Sequence[int]) -> list[tuple[PhysicsShotData, ShotOutcome]]:
        return [
            (
                fcache.extract("J-TEXT", sid, source_scales=scales, device_spec=jt_spec),
                read_outcome("J-TEXT", sid, data_root=data_root),
            )
            for sid in sids
        ]

    t0 = time.perf_counter()
    jt_train = _load_split(jt_splits["train"])
    jt_val = _load_split(jt_splits["val"])
    jt_test = _load_split(jt_splits["test"])
    t_load = time.perf_counter() - t0
    print(
        f"  [PhysTT Source:{tag}] Loaded J-TEXT {len(jt_train)}/{len(jt_val)}/{len(jt_test)} shots "
        f"({CACHE_VERSION}, D={N_FEATURES}) in {t_load:.1f}s | device={'cuda' if torch.cuda.is_available() else 'cpu'}",
        flush=True,
    )

    valid_k = set(PhysTTConfig().serialize().keys())
    ov = {k: v for k, v in (model_overrides or {}).items() if k in valid_k}
    tcfg = PhysTTConfig(**ov) if ov else PhysTTConfig()
    model = build_phystt_model(config=tcfg, device_spec=jt_spec)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    fit_info = model.fit_source(jt_train, val_shots=jt_val, source_spec=jt_spec)
    elapsed = time.perf_counter() - t1

    eval_model = model.clone_fresh_for_stream(ablation_mode="R1_jtext_frozen", device_spec=jt_spec)
    tau_val = (
        float(np.quantile(eval_model.source_normal_peaks_, 0.85))
        if len(eval_model.source_normal_peaks_)
        else 0.0
    )
    val_30 = _eval_source_model(eval_model, jt_val, tau_val, deadline_ms=30.0)
    test_30 = _eval_source_model(eval_model, jt_test, tau_val, deadline_ms=30.0)
    test_10 = _eval_source_model(eval_model, jt_test, tau_val, deadline_ms=10.0)
    model.save(model_path)

    summary = {
        "tag": tag,
        "cache_version": CACHE_VERSION,
        "n_features": N_FEATURES,
        "scales_fingerprint": scales.fingerprint(),
        "frozen_backbone_fingerprint": model.frozen_backbone_fingerprint(),
        "param_count": int(model.param_count),
        "param_audit": model.audit_parameter_disjointness(),
        "train_seconds": float(elapsed),
        "cuda_vram_peak_mb": _vram_peak_mb(),
        "tau_val_q85": float(tau_val),
        "fit_info": fit_info,
        "jtext_val_gt30ms": {
            "timely_auroc": val_30.get("timely_auroc"),
            "pauc10_shen": val_30.get("pauc10_shen"),
            "operational_tpr": val_30.get("operational_tpr"),
            "fpr": val_30.get("fpr"),
        },
        "jtext_test_gt30ms": {
            "timely_auroc": test_30.get("timely_auroc"),
            "pauc10_shen": test_30.get("pauc10_shen"),
            "operational_tpr": test_30.get("operational_tpr"),
            "fpr": test_30.get("fpr"),
        },
        "jtext_test_gt10ms": {
            "timely_auroc": test_10.get("timely_auroc"),
            "pauc10_shen": test_10.get("pauc10_shen"),
            "operational_tpr": test_10.get("operational_tpr"),
            "fpr": test_10.get("fpr"),
        },
    }
    save_json(meta_path, summary)
    print(
        f"  [PhysTT Source:{tag}] params={model.param_count} train={elapsed:.1f}s VRAM={summary['cuda_vram_peak_mb']:.0f}MB | "
        f"JT-val(>30ms) AUC={val_30['timely_auroc']:.4f} p10={val_30['pauc10_shen']:.4f} | "
        f"JT-test(>30ms) AUC={test_30['timely_auroc']:.4f} (>10ms) AUC={test_10['timely_auroc']:.4f}",
        flush=True,
    )
    del jt_train, jt_val, jt_test, eval_model
    _clear_cuda()
    return PhysTTSourceBundle(tag=tag, source_scales=scales, model=model, source_summary=summary)


# ---------------------------------------------------------------------------
# Strictly Causal Online Engine for `PhysTT-FastSlow`
# ---------------------------------------------------------------------------


def _compute_pathway_attribution_at_idx(risk_out: Any, idx: int) -> tuple[str, list[float]]:
    if len(risk_out.total_logit) == 0:
        return "none", [0.0] * 6
    i = int(np.clip(idx, 0, len(risk_out.total_logit) - 1))
    p_contrib = risk_out.pathway_contrib[i]
    intra = getattr(risk_out, "intra_fast_delta", None)
    ood_c = float(intra[i]) if (intra is not None and len(intra) > i) else 0.0
    vec = [float(p_contrib[k]) for k in range(5)] + [ood_c]
    best = int(np.argmax(vec))
    return ATTRIB_LABELS[best], vec


class PhysTTSotaEngine:
    """Strict `predict -> seal -> reveal -> update` online engine for `PhysTT-FastSlow`."""

    def __init__(
        self,
        bundle: PhysTTSourceBundle,
        cfg: PhysTTSotaConfig,
        *,
        cache: PhysicsFeatureCache | None = None,
        data_root: Path | None = None,
        target_spec: TokamakSpec | None = None,
    ) -> None:
        self.bundle = bundle
        self.cfg = cfg
        self.cache = cache if cache is not None else _make_feature_cache(data_root=data_root, enabled=True)
        self.data_root = data_root
        base_spec = target_spec if target_spec is not None else get_tokamak_spec(cfg.target_device)
        if abs(float(base_spec.timely_deadline_ms) - float(cfg.deadline_ms)) > 1e-6:
            base_spec = TokamakSpec(**{**base_spec.__dict__, "timely_deadline_ms": float(cfg.deadline_ms)})
        self.target_spec: TokamakSpec = base_spec
        self._reset_state()

    def _reset_state(self) -> None:
        cfg = self.cfg
        ov = dict(cfg.model_overrides)
        ov["deadline_ms"] = float(cfg.deadline_ms)

        self.model = self.bundle.model.clone_fresh_for_stream(
            device_spec=self.target_spec,
            use_jtext_core=bool(cfg.use_jtext_core),
            use_fast_intra=bool(cfg.use_fast_intra),
            use_slow_inter=bool(cfg.use_slow_inter),
            use_slow_lora=bool(cfg.use_slow_lora),
            use_slow_head=bool(cfg.use_slow_head),
            use_rsi_warm_prior=bool(cfg.use_rsi_warm_prior),
            config_overrides=ov,
        )
        self._initial_frozen_fp = self.model.frozen_backbone_fingerprint()

        self.tcfg = cfg.to_threshold_config()
        src_peaks = np.asarray(self.model.source_normal_peaks_, dtype=np.float64)
        src_mean = float(self.model.source_normal_mean_)
        src_std = float(self.model.source_normal_std_)
        if not cfg.use_jtext_core:
            src_peaks = np.zeros(max(8, min(32, len(src_peaks))), dtype=np.float64)
            src_mean = 0.0
            src_std = 0.50

        self.policy: BaseThresholdPolicy = make_threshold_policy(
            cfg.policy_name,
            self.tcfg,
            source_peaks=src_peaks,
            source_normal_mean=src_mean,
            source_normal_std=src_std,
            device_spec=self.target_spec,
        )
        self._policy_accepts_vde_gamma = "vde_gamma" in inspect.signature(self.policy.score_shot).parameters
        self._policy_reveal_accepts_vde_gamma = (
            "vde_gamma" in inspect.signature(self.policy.reveal_and_update).parameters
        )

        self._rank: int = 0
        self._refit_count: int = 0
        self._recal_total: int = 0
        self._fast_hygiene_violations: int = 0
        self._additivity_max_err: float = 0.0
        self._refit_oof_gaps: list[float] = []
        self._refit_train_aucs: list[float] = []
        self._refit_oof_aucs: list[float] = []
        self._jt_shares: list[float] = []
        self._comp_shares_accum: dict[str, list[float]] = {}
        self._rsi_accepted: int = 0
        self._rsi_rejected: int = 0
        self._ttt_params_list: list[int] = []
        self._ttt_l2_list: list[float] = []
        # Cross-pathway 5x5 or 6x6 attention accumulators (safe vs pre-disruption)
        self._attn_safe_sum: np.ndarray | None = None
        self._attn_safe_n: int = 0
        self._attn_predis_sum: np.ndarray | None = None
        self._attn_predis_n: int = 0

    def _score_single_shot_causal(
        self,
        shot_data: PhysicsShotData,
        rank: int,
        *,
        return_attn: bool = False,
    ) -> dict[str, Any]:
        t_grid = shot_data.times_grid
        band_for_lock = shot_data.ip_band if self.tcfg.use_regime_bands else "unknown"
        lock_info = self.policy.lock(rank, ip_band=band_for_lock)
        tau_watch = float(lock_info.get("tau_watch", 0.0))
        tau_warn = float(lock_info.get("tau_warn", lock_info.get("line", 0.0)))
        tau_crit = float(lock_info.get("tau_crit", tau_warn + 1.0))

        risk_out: PhysTTRiskOutput = self.model.score_shot(
            shot_data,
            ip_band=band_for_lock,
            tau_watch=tau_watch,
            return_attn=return_attn,
        )

        # Audit fast-weight neutrality/reset & exact component additivity
        ft = risk_out.fast_state_trace
        if not (bool(ft.get("started_neutral", True)) and bool(ft.get("reset_at_end", True))):
            self._fast_hygiene_violations += 1

        if len(risk_out.total_logit) > 0:
            comp_sum = (
                np.asarray(risk_out.jtext_core_logit, dtype=np.float64)
                + np.asarray(risk_out.inter_lora_delta, dtype=np.float64)
                + np.asarray(risk_out.intra_fast_delta, dtype=np.float64)
            )
            add_err = float(np.max(np.abs(comp_sum - np.asarray(risk_out.total_logit, dtype=np.float64))))
            self._additivity_max_err = max(self._additivity_max_err, add_err)

        start_time = float(t_grid[0]) if len(t_grid) > 0 else None
        score_kwargs: dict[str, Any] = {
            "vde_power": shot_data.vde_power,
            "coherence": shot_data.coherence,
            "ip_band": band_for_lock,
            "start_time": start_time,
        }
        if self._policy_accepts_vde_gamma:
            score_kwargs["vde_gamma"] = getattr(shot_data, "vde_gamma", None)
        tres = self.policy.score_shot(risk_out.total_logit, t_grid, **score_kwargs)

        diag = dict(self.policy.last_diagnostics)
        margin_series = np.asarray(self.policy.last_margin_series, dtype=np.float64)
        comp_margin = (
            np.asarray(diag["composite_margin"], dtype=np.float64)
            if "composite_margin" in diag
            else None
        )

        if tres.alarm_idx is not None:
            attr_idx = int(tres.alarm_idx)
        elif len(risk_out.total_logit) > 0:
            attr_idx = int(np.argmax(risk_out.total_logit))
        else:
            attr_idx = 0
        dom_pathway, attrib_vec = _compute_pathway_attribution_at_idx(risk_out, attr_idx)
        n_frozen = int(np.sum(np.asarray(ft.get("gate_trace", np.empty(0))) == 0))

        if len(risk_out.total_logit) > 0:
            ai = int(np.clip(attr_idx, 0, len(risk_out.total_logit) - 1))
            comp_at_alarm = {
                "jtext_core": float(risk_out.jtext_core_logit[ai]),
                "inter_lora": float(risk_out.inter_lora_delta[ai]),
                "intra_fast": float(risk_out.intra_fast_delta[ai]),
                "total": float(risk_out.total_logit[ai]),
            }
        else:
            comp_at_alarm = {"jtext_core": 0.0, "inter_lora": 0.0, "intra_fast": 0.0, "total": 0.0}

        return {
            "shot_data": shot_data,
            "lock_info": lock_info,
            "tau_watch": tau_watch,
            "tau_warn": tau_warn,
            "tau_crit": tau_crit,
            "band_used": band_for_lock,
            "risk_out": risk_out,
            "alarm_time": tres.alarm_time,
            "alarm_idx": tres.alarm_idx,
            "state_trace": tres.state_trace,
            "peak_margin": float(tres.peak_margin),
            "margin_series": margin_series,
            "composite_margin": comp_margin,
            "trigger_branch": str(diag.get("trigger_branch", "none")),
            "dominant_pathway": dom_pathway,
            "attrib_vec": attrib_vec,
            "comp_at_alarm": comp_at_alarm,
            "jtext_contribution_share": float(risk_out.jtext_contribution_share),
            "component_shares": dict(risk_out.component_shares or {}),
            "n_frozen_fast_steps": n_frozen,
        }

    def _step_shot(
        self,
        sid: int,
        *,
        is_warmup: bool = False,
        capture_trace: bool = False,
        sample_attn: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        cfg = self.cfg
        self._rank += 1
        rank = self._rank
        t0 = time.perf_counter()

        # --- STAGE 1: READ SIGNALS & EXTRACT FEATURES (ZERO OUTCOME!) ---
        if cfg.mask_channels:
            sig_raw = self.cache.load_signals(cfg.target_device, sid, trim_start_sec=cfg.trim_start_sec)
            sig_masked = _mask_signal_channels(sig_raw, cfg.mask_channels)
            sd = _extract_shot_features(
                sig_masked,
                stride=cfg.stride,
                source_scales=self.bundle.source_scales,
                device_spec=self.target_spec,
            )
        else:
            sd = self.cache.extract(
                cfg.target_device,
                sid,
                stride=cfg.stride,
                source_scales=self.bundle.source_scales,
                trim_start_sec=cfg.trim_start_sec,
                device_spec=self.target_spec,
            )

        # --- STAGE 2: STRICTLY CAUSAL PREDICTION ---
        pred = self._score_single_shot_causal(sd, rank, return_attn=(capture_trace or sample_attn))
        pred_ms = (time.perf_counter() - t0) * 1000.0

        t_grid = sd.times_grid
        risk_out: PhysTTRiskOutput = pred["risk_out"]
        alarm_time = pred["alarm_time"]
        alarm_idx = pred["alarm_idx"]
        tau_warn = float(pred["tau_warn"])
        peak_margin = float(pred["peak_margin"])

        if not is_warmup and len(t_grid) > 0:
            self._jt_shares.append(float(pred["jtext_contribution_share"]))
            for ck, cv in pred["component_shares"].items():
                self._comp_shares_accum.setdefault(str(ck), []).append(float(cv))

        ft_shot = risk_out.fast_state_trace
        ttt_n_params = int(ft_shot.get("intra_ttt_n_params_updated", 0) or 0)
        ttt_n_steps = int(ft_shot.get("intra_ttt_n_steps", 0) or 0)
        ttt_delta_l2 = float(ft_shot.get("intra_ttt_delta_l2_norm", 0.0) or 0.0)
        if not is_warmup and len(t_grid) > 0:
            self._ttt_params_list.append(ttt_n_params)
            self._ttt_l2_list.append(ttt_delta_l2)

        # --- STAGE 3: SEAL PRE-REVEAL RECEIPT (BEFORE read_outcome!) ---
        scores_hash = sha256(np.asarray(risk_out.total_logit, dtype=np.float64).tobytes()).hexdigest()[:16]
        issued_record: dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
            "is_warmup": bool(is_warmup),
            "alarm_time": None if alarm_time is None else float(alarm_time),
            "alarm_idx": None if alarm_idx is None else int(alarm_idx),
            "threshold": float(tau_warn) if math.isfinite(tau_warn) else None,
            "tau_watch": float(pred["tau_watch"]) if math.isfinite(pred["tau_watch"]) else None,
            "tau_crit": float(pred["tau_crit"]) if math.isfinite(pred["tau_crit"]) else None,
            "ip_band_causal": str(sd.ip_band),
            "ip_init_A": None if not math.isfinite(sd.ip_init_A) else float(sd.ip_init_A),
            "shot_peak": float(peak_margin) if math.isfinite(peak_margin) else SENTINEL_SCORE,
            "trigger_branch": str(pred["trigger_branch"]),
            "dominant_pathway": str(pred["dominant_pathway"]),
            "pathway_attrib_at_alarm": [round(float(x), 4) for x in pred["attrib_vec"]],
            "transfer_comp_at_alarm": {k: round(float(v), 4) for k, v in pred["comp_at_alarm"].items()},
            "jtext_contribution_share": round(float(pred["jtext_contribution_share"]), 4),
            "component_shares": {k: round(float(v), 4) for k, v in pred["component_shares"].items()},
            "n_frozen_fast_steps": int(pred["n_frozen_fast_steps"]),
            "intra_ttt_n_params_updated": ttt_n_params,
            "intra_ttt_n_steps": ttt_n_steps,
            "intra_ttt_delta_l2_norm": ttt_delta_l2,
            "model_version": int(self.model.version),
            "n_grid_steps": len(t_grid),
            "scores_sha256": scores_hash,
            "predict_ms": float(pred_ms),
        }

        # --- STAGE 4: REVEAL AUTHORITATIVE GROUND TRUTH ---
        out: ShotOutcome = read_outcome(cfg.target_device, sid, data_root=self.data_root)
        down_time = out.down_time if out.is_disrupt else None
        kind, lead_ms = classify_alarm(
            alarm_time,
            down_time,
            deadline_ms=cfg.deadline_ms,
            near_upper_ms=cfg.near_upper_ms,
        )

        # Accumulate interpretable 5x5 / 6x6 cross-pathway attention statistics post-reveal (telemetry only!)
        if (not is_warmup) and risk_out.cross_pathway_attn is not None and len(t_grid) > 0:
            cpa = np.asarray(risk_out.cross_pathway_attn, dtype=np.float64)
            if cpa.ndim == 3 and cpa.shape[1] == cpa.shape[2] and cpa.shape[1] in (5, 6):
                k_tok = int(cpa.shape[1])
                if self._attn_safe_sum is None or self._attn_safe_sum.shape != (k_tok, k_tok):
                    self._attn_safe_sum = np.zeros((k_tok, k_tok), dtype=np.float64)
                    self._attn_predis_sum = np.zeros((k_tok, k_tok), dtype=np.float64)
                if not out.is_disrupt:
                    self._attn_safe_sum += np.mean(cpa, axis=0)
                    self._attn_safe_n += 1
                elif down_time is not None:
                    rel_ms = (t_grid - float(down_time)) * 1000.0
                    pmask = (rel_ms >= -300.0) & (rel_ms <= -float(cfg.deadline_ms))
                    if np.any(pmask):
                        assert self._attn_predis_sum is not None
                        self._attn_predis_sum += np.mean(cpa[pmask], axis=0)
                        self._attn_predis_n += 1

        if len(t_grid) > 0:
            elig = eligible_mask(t_grid, down_time, deadline_ms=cfg.deadline_ms)
            if np.any(elig):
                q_s = causal_ewma_1d(t_grid, risk_out.total_logit, self.tcfg.ewma_tau_ms)
                env2 = _two_step_envelope(q_s)
                timely_peak = float(np.max(env2[elig]))
                if len(pred["margin_series"]) == len(t_grid):
                    margin_peak = float(np.max(pred["margin_series"][elig]))
                else:
                    margin_peak = float(timely_peak - tau_warn) if math.isfinite(tau_warn) else SENTINEL_SCORE
                if pred["composite_margin"] is not None and len(pred["composite_margin"]) == len(t_grid):
                    comp_peak = float(np.max(pred["composite_margin"][elig]))
                else:
                    comp_peak = timely_peak
            else:
                timely_peak = SENTINEL_SCORE
                margin_peak = SENTINEL_SCORE
                comp_peak = SENTINEL_SCORE
        else:
            timely_peak = SENTINEL_SCORE
            margin_peak = SENTINEL_SCORE
            comp_peak = SENTINEL_SCORE

        # Optional glass-box + Transformer fast/slow/attention millisecond trace capture
        trace_payload: dict[str, Any] | None = None
        if capture_trace and len(t_grid) > 0:
            ft = risk_out.fast_state_trace
            trace_payload = {
                "shot": int(sid),
                "is_disrupt": bool(out.is_disrupt),
                "down_time": None if down_time is None else float(down_time),
                "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
                "alarm_time": None if alarm_time is None else float(alarm_time),
                "outcome_kind": str(kind),
                "lead_ms": None if lead_ms is None else float(lead_ms),
                "trigger_branch": str(pred["trigger_branch"]),
                "dominant_pathway": str(pred["dominant_pathway"]),
                "jtext_contribution_share": float(pred["jtext_contribution_share"]),
                "tau_watch": float(pred["tau_watch"]),
                "tau_warn": float(tau_warn),
                "tau_crit": float(pred["tau_crit"]),
                "times": t_grid.astype(np.float64),
                "total_logit": np.asarray(risk_out.total_logit, dtype=np.float32),
                "jtext_core_logit": np.asarray(risk_out.jtext_core_logit, dtype=np.float32),
                "inter_lora_delta": np.asarray(risk_out.inter_lora_delta, dtype=np.float32),
                "intra_fast_delta": np.asarray(risk_out.intra_fast_delta, dtype=np.float32),
                "pathway_contrib": np.asarray(risk_out.pathway_contrib, dtype=np.float32),
                "state_trace": np.asarray(pred["state_trace"], dtype=np.int8),
                "vde_power": np.asarray(sd.vde_power, dtype=np.float32),
                "coherence": np.asarray(sd.coherence, dtype=np.float32),
                "gate_trace": np.asarray(ft.get("gate_trace", np.empty(0)), dtype=np.int8),
                "gamma_trace": np.asarray(ft.get("gamma_trace", np.empty((0, 5))), dtype=np.float32),
                "beta_trace": np.asarray(ft.get("beta_trace", np.empty((0, 5))), dtype=np.float32),
                "surprise_trace": np.asarray(ft.get("surprise_trace", np.empty(0)), dtype=np.float32),
                "ttt_delta_norm": np.asarray(ft.get("ttt_delta_norm", np.empty(0)), dtype=np.float32),
            }
            if risk_out.monotone_skip_logit is not None:
                trace_payload["monotone_skip_logit"] = np.asarray(risk_out.monotone_skip_logit, dtype=np.float32)
            if risk_out.cross_pathway_attn is not None:
                trace_payload["cross_pathway_attn"] = np.asarray(risk_out.cross_pathway_attn, dtype=np.float32)

        # --- STAGE 5: STRICTLY POST-REVEAL UPDATES ---
        band_used = pred["band_used"]
        if len(t_grid) > 0 and math.isfinite(peak_margin) and peak_margin > SENTINEL_SCORE + 1.0:
            rev_kwargs: dict[str, Any] = {
                "is_disrupt": out.is_disrupt,
                "peak_margin": peak_margin,
                "triggered": (alarm_time is not None),
                "ip_band": sd.ip_band,
                "rank": rank,
                "shot_id": sid,
                "times": t_grid if not out.is_disrupt else None,
                "scores": risk_out.total_logit if not out.is_disrupt else None,
                "X": sd.X if not out.is_disrupt else None,
                "vde_power": sd.vde_power if not out.is_disrupt else None,
                "coherence": sd.coherence if not out.is_disrupt else None,
                "alarm_idx": alarm_idx,
                "model_version": int(self.model.version),
            }
            if self._policy_reveal_accepts_vde_gamma:
                rev_kwargs["vde_gamma"] = getattr(sd, "vde_gamma", None) if not out.is_disrupt else None
            self.policy.reveal_and_update(**rev_kwargs)
        else:
            self.policy.reveal_and_update(
                is_disrupt=True,
                peak_margin=0.0,
                triggered=False,
                ip_band=sd.ip_band,
                rank=rank,
            )

        refit_happened = False
        recal_n = 0
        fls_onset_ms = None
        era_str = get_east_era(sid) if cfg.target_device == "EAST" else str(cfg.target_device)
        qtr_str = get_east_quarter(sid) if cfg.target_device == "EAST" else str(cfg.target_device)
        if len(t_grid) > 0:
            upd = self.model.reveal_and_update(
                sd,
                is_disrupt=out.is_disrupt,
                down_time=down_time,
                risk_out=risk_out,
                outcome_kind=kind,
                alarm_idx=alarm_idx,
                shot_id=sid,
                rank=rank,
                ip_band=sd.ip_band,
                era=era_str,
            )
            fls_onset_ms = upd.get("fls_onset_ms")
            if upd.get("rsi_accepted_count") is not None:
                self._rsi_accepted = int(upd["rsi_accepted_count"])
                if upd.get("rsi_rejected_count") is not None:
                    self._rsi_rejected = int(upd["rsi_rejected_count"])
            refit_happened = bool(upd.get("refit_happened", False))
            if refit_happened:
                self._refit_count += 1
                for key, dst in (
                    ("train_vs_oof_auc_gap", self._refit_oof_gaps),
                    ("train_auc", self._refit_train_aucs),
                    ("oof_auc", self._refit_oof_aucs),
                ):
                    v = upd.get(key)
                    if v is not None and math.isfinite(float(v)):
                        dst.append(float(v))
                recal_n = int(self.policy.recalibrate(self.model.make_oof_scorer(), int(upd["version"])))
                self._recal_total += recal_n

        scored_record: dict[str, Any] = {
            "rank": int(rank),
            "shot": int(sid),
            "is_warmup": bool(is_warmup),
            "is_disrupt": bool(out.is_disrupt),
            "down_time": None if down_time is None else float(down_time),
            "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
            "alarm_time": None if alarm_time is None else float(alarm_time),
            "threshold": float(tau_warn) if math.isfinite(tau_warn) else None,
            "outcome_kind": str(kind),
            "lead_ms": None if lead_ms is None else float(lead_ms),
            "timely_peak": float(timely_peak) if math.isfinite(timely_peak) else SENTINEL_SCORE,
            "margin_peak": float(margin_peak) if math.isfinite(margin_peak) else SENTINEL_SCORE,
            "composite_timely_peak": float(comp_peak) if math.isfinite(comp_peak) else SENTINEL_SCORE,
            "trigger_branch": str(pred["trigger_branch"]),
            "dominant_pathway": str(pred["dominant_pathway"]),
            "pathway_attrib_at_alarm": [round(float(x), 4) for x in pred["attrib_vec"]],
            "transfer_comp_at_alarm": {k: round(float(v), 4) for k, v in pred["comp_at_alarm"].items()},
            "jtext_contribution_share": round(float(pred["jtext_contribution_share"]), 4),
            "component_shares": {k: round(float(v), 4) for k, v in pred["component_shares"].items()},
            "ip_band_causal": str(sd.ip_band),
            "band_used": str(band_used),
            "era": era_str,
            "quarter": qtr_str,
            "fls_onset_ms": None if fls_onset_ms is None else float(fls_onset_ms),
            "model_version": int(self.model.version),
            "refit_happened": bool(refit_happened),
            "recal_n": int(recal_n),
            "predict_ms": float(pred_ms),
        }
        return issued_record, scored_record, trace_payload

    def run_stream(
        self,
        shot_ids: Sequence[int],
        *,
        audit_meta: dict[int, dict[str, Any]] | None = None,
        warm_start_shots: Sequence[int] | None = None,
        ledger_stem: Path | None = None,
        capture_trace_shots: set[int] | None = None,
        sample_attn_every: int = 0,
        progress_every: int = 0,
    ) -> dict[str, Any]:
        eval_ids = [int(s) for s in shot_ids]
        warm_ids = [int(s) for s in (warm_start_shots or [])]
        if warm_ids and not set(warm_ids).isdisjoint(set(eval_ids)):
            overlap = sorted(set(warm_ids) & set(eval_ids))[:5]
            raise ValueError(f"Leakage error: warm_start_shots overlaps eval shot_ids: {overlap}")

        self._reset_state()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        for sid in warm_ids:
            self._step_shot(sid, is_warmup=True, capture_trace=False)

        issued_records: list[dict[str, Any]] = []
        scored_records: list[dict[str, Any]] = []
        captured_traces: dict[int, dict[str, Any]] = {}
        pred_latencies: list[float] = []
        trace_set = {int(x) for x in (capture_trace_shots or ())}

        for idx, sid in enumerate(eval_ids, 1):
            do_attn = (sample_attn_every > 0) and (idx % sample_attn_every == 0)
            iss, sco, tr = self._step_shot(
                sid,
                is_warmup=False,
                capture_trace=(sid in trace_set),
                sample_attn=do_attn,
            )
            issued_records.append(iss)
            scored_records.append(sco)
            pred_latencies.append(float(iss["predict_ms"]))
            if tr is not None:
                captured_traces[int(sid)] = tr
            if progress_every > 0 and (idx % progress_every == 0 or idx == len(eval_ids)):
                elapsed = time.perf_counter() - t0
                jt_m = float(np.mean(self._jt_shares)) if self._jt_shares else 0.0
                print(
                    f"  [{self.cfg.name}] {idx}/{len(eval_ids)} shots ({elapsed:.1f}s) "
                    f"ver={self.model.version} refits={self._refit_count} recal={self._recal_total} "
                    f"JT={100.0 * jt_m:.1f}% VRAM={_vram_peak_mb():.0f}MB",
                    flush=True,
                )

        elapsed_total = time.perf_counter() - t0
        final_fp = self.model.frozen_backbone_fingerprint()
        fp_immutable = (self._initial_frozen_fp == final_fp)

        if audit_meta is None and self.cfg.target_device == "EAST":
            audit_meta = build_east_audit_table(data_root=self.data_root)

        metrics = evaluate_stream_sota(
            scored_records,
            deadline_ms=self.cfg.deadline_ms,
            near_upper_ms=self.cfg.near_upper_ms,
            audit_meta=audit_meta,
            rolling_window=100,
        )
        metrics["early_slices"] = _compute_slice_metrics(
            scored_records, deadline_ms=self.cfg.deadline_ms, near_upper_ms=self.cfg.near_upper_ms
        )
        metrics["deployment_curve"] = _compute_deployment_buckets(
            scored_records, deadline_ms=self.cfg.deadline_ms, near_upper_ms=self.cfg.near_upper_ms
        )
        if len(scored_records) >= 1000:
            metrics["fine_chronological_curve"] = _compute_fine_chronological_curve(
                scored_records, deadline_ms=self.cfg.deadline_ms, near_upper_ms=self.cfg.near_upper_ms
            )

        trimmed_detectable_metrics = None
        if self.cfg.trim_start_sec is not None:
            cutoff = float(self.cfg.trim_start_sec) + self.cfg.deadline_ms / 1000.0
            det_rows = [
                r
                for r in scored_records
                if (not r["is_disrupt"]) or (r["down_time"] is not None and float(r["down_time"]) > cutoff)
            ]
            trimmed_detectable_metrics = evaluate_stream_sota(
                det_rows,
                deadline_ms=self.cfg.deadline_ms,
                near_upper_ms=self.cfg.near_upper_ms,
                audit_meta=audit_meta,
                rolling_window=100,
            )

        ledger_info = None
        if ledger_stem is not None:
            ledger_info = write_sealed_ledger(ledger_stem, issued_records, scored_records)

        attn_summary = None
        if (self._attn_safe_n > 0 or self._attn_predis_n > 0) and self._attn_safe_sum is not None:
            k_tok = int(self._attn_safe_sum.shape[0])
            p_names = list(PATHWAY_NAMES) + (["P6_PhysPrior"] if k_tok == 6 else [])
            attn_summary = {
                "pathways": p_names,
                "safe_n": int(self._attn_safe_n),
                "predis_n": int(self._attn_predis_n),
                "safe_mean_5x5": (
                    (self._attn_safe_sum / self._attn_safe_n).tolist() if self._attn_safe_n > 0 else None
                ),
                "predis_mean_5x5": (
                    (self._attn_predis_sum / self._attn_predis_n).tolist()
                    if (self._attn_predis_n > 0 and self._attn_predis_sum is not None)
                    else None
                ),
            }

        mean_comp_shares = {
            k: float(np.mean(vs)) for k, vs in sorted(self._comp_shares_accum.items()) if vs
        }
        runtime_stats = {
            "n_eval_shots": len(eval_ids),
            "n_warm_shots": len(warm_ids),
            "n_features": N_FEATURES,
            "cache_version": CACHE_VERSION,
            "param_count": int(self.model.param_count),
            "elapsed_sec": float(elapsed_total),
            "mean_predict_ms": float(np.mean(pred_latencies)) if pred_latencies else 0.0,
            "p50_predict_ms": float(np.median(pred_latencies)) if pred_latencies else 0.0,
            "p95_predict_ms": float(np.percentile(pred_latencies, 95)) if pred_latencies else 0.0,
            "cuda_vram_peak_mb": _vram_peak_mb(),
            "n_refits": int(self._refit_count),
            "recal_total_shots": int(self._recal_total),
            "final_version": int(self.model.version),
            "fast_hygiene_violations": int(self._fast_hygiene_violations),
            "component_additivity_max_err": float(self._additivity_max_err),
            "frozen_backbone_fingerprint": final_fp,
            "frozen_backbone_immutable": bool(fp_immutable),
            "mean_jtext_contribution_share": float(np.mean(self._jt_shares)) if self._jt_shares else None,
            "p50_jtext_contribution_share": float(np.median(self._jt_shares)) if self._jt_shares else None,
            "final100_jtext_contribution_share": (
                float(np.mean(self._jt_shares[-100:])) if self._jt_shares else None
            ),
            "mean_component_shares": mean_comp_shares,
            "rsi_accepted": int(self._rsi_accepted),
            "rsi_rejected": int(self._rsi_rejected),
            "intra_ttt_n_params_updated_max": int(max(self._ttt_params_list)) if self._ttt_params_list else 0,
            "intra_ttt_n_params_updated_mean": float(np.mean(self._ttt_params_list)) if self._ttt_params_list else 0.0,
            "intra_ttt_delta_l2_norm_mean": float(np.mean(self._ttt_l2_list)) if self._ttt_l2_list else 0.0,
            "intra_ttt_delta_l2_norm_max": float(max(self._ttt_l2_list)) if self._ttt_l2_list else 0.0,
            "mean_train_auc": float(np.mean(self._refit_train_aucs)) if self._refit_train_aucs else None,
            "mean_oof_auc": float(np.mean(self._refit_oof_aucs)) if self._refit_oof_aucs else None,
            "mean_train_vs_oof_auc_gap": float(np.mean(self._refit_oof_gaps)) if self._refit_oof_gaps else None,
            "max_train_vs_oof_auc_gap": float(np.max(self._refit_oof_gaps)) if self._refit_oof_gaps else None,
            "cross_pathway_attn_summary": attn_summary,
        }

        return {
            "config": self.cfg.serialize(),
            "config_sha256": self.cfg.config_sha256(),
            "metrics": metrics,
            "trimmed_detectable_metrics": trimmed_detectable_metrics,
            "runtime": runtime_stats,
            "ledger": ledger_info,
            "issued_records": issued_records,
            "scored_records": scored_records,
            "captured_traces": captured_traces,
        }


# ---------------------------------------------------------------------------
# Strict Causality & Frozen-Core Immutability Verification
# ---------------------------------------------------------------------------


def verify_phystt_causality(
    bundle: PhysTTSourceBundle,
    cfg: PhysTTSotaConfig,
    sample_shots: Sequence[int],
    *,
    cache: PhysicsFeatureCache | None = None,
) -> dict[str, Any]:
    """Verify cross-shot causality, intra-shot prefix truncation (<H, ==H, >H), SHA-256 immutability, & additivity."""
    ids = [int(s) for s in sample_shots]
    if len(ids) < 6:
        raise ValueError("Need at least 6 sample shots for causality verification")
    need_v5_65 = int(getattr(getattr(bundle.model, "cfg", None), "n_features", _BASE_N_FEATURES)) == 65
    if cache is not None:
        fcache = cache
    elif need_v5_65:
        fcache = _PhysV5CacheAdapter(enabled=True)
    else:
        fcache = _make_feature_cache(enabled=True)

    # 1. Cross-shot future-shot invariance
    eng_full = PhysTTSotaEngine(bundle, cfg, cache=fcache)
    res_full = eng_full.run_stream(ids)
    k = len(ids) // 2
    eng_short = PhysTTSotaEngine(bundle, cfg, cache=fcache)
    res_short = eng_short.run_stream(ids[:k])

    for i in range(k):
        a = res_full["issued_records"][i]
        b = res_short["issued_records"][i]
        for key in ("shot", "alarm_time", "threshold", "shot_peak", "scores_sha256", "model_version"):
            if a[key] != b[key]:
                raise AssertionError(
                    f"Cross-shot causality mismatch at idx {i} key={key}: {a[key]} vs {b[key]}"
                )

    # 2. Intra-shot prefix truncation at warmed rank k
    test_sid = ids[k]
    sig_full = fcache.load_signals(cfg.target_device, test_sid)
    sd_full = _extract_shot_features(
        sig_full, stride=cfg.stride, source_scales=bundle.source_scales, device_spec=eng_short.target_spec
    )
    pred_full = eng_short._score_single_shot_causal(sd_full, k + 1)

    cuts = (10, 20, 25, 65, 180)
    max_diff = 0.0
    tested_cuts = []
    for t_cut in cuts:
        if len(sig_full.times) <= t_cut:
            continue
        sig_trunc = ShotSignals(
            device=sig_full.device,
            shot=sig_full.shot,
            times=sig_full.times[:t_cut].copy(),
            values=sig_full.values[:t_cut].copy(),
            available=sig_full.available[:t_cut].copy(),
            masks={mk: mv[:t_cut].copy() for mk, mv in sig_full.masks.items()},
            ip_A=sig_full.ip_A[:t_cut].copy(),
            rate=sig_full.rate,
            start_time=sig_full.start_time,
            meta=dict(sig_full.meta),
        )
        sd_trunc = _extract_shot_features(
            sig_trunc, stride=cfg.stride, source_scales=bundle.source_scales, device_spec=eng_short.target_spec
        )
        pred_trunc = eng_short._score_single_shot_causal(sd_trunc, k + 1)
        g_cut = len(sd_trunc.times_grid)
        sc_diff = float(
            np.max(np.abs(pred_full["risk_out"].total_logit[:g_cut] - pred_trunc["risk_out"].total_logit))
        )
        jt_diff = float(
            np.max(
                np.abs(pred_full["risk_out"].jtext_core_logit[:g_cut] - pred_trunc["risk_out"].jtext_core_logit)
            )
        )
        max_diff = max(max_diff, sc_diff, jt_diff)
        tested_cuts.append({"t_cut": t_cut, "g_cut": g_cut, "score_max_diff": sc_diff, "jtext_max_diff": jt_diff})
        if sc_diff > 1e-4 or jt_diff > 1e-4:
            raise AssertionError(
                f"Intra-shot future leakage at t_cut={t_cut}: score_diff={sc_diff}, jtext_diff={jt_diff}"
            )

    rt = res_full["runtime"]
    if not rt["frozen_backbone_immutable"]:
        raise AssertionError("Frozen J-TEXT Transformer backbone mutated during online stream!")
    if rt["component_additivity_max_err"] > 1e-5:
        raise AssertionError(f"Component additivity violated: max_err={rt['component_additivity_max_err']}")

    return {
        "cross_shot_exact_match": True,
        "intra_shot_max_diff": float(max_diff),
        "fast_hygiene_violations": int(rt["fast_hygiene_violations"]),
        "frozen_backbone_immutable": bool(rt["frozen_backbone_immutable"]),
        "component_additivity_max_err": float(rt["component_additivity_max_err"]),
        "cuda_vram_peak_mb": float(rt["cuda_vram_peak_mb"]),
        "tested_cuts": tested_cuts,
    }


# ---------------------------------------------------------------------------
# 7-Rung Controlled Ablation (`R0..R5 + R5a`)
# ---------------------------------------------------------------------------


def build_phystt_r0_5_variants(base_cfg: PhysTTSotaConfig) -> list[tuple[str, PhysTTSotaConfig]]:
    """Build exact 7-rung ablation variants matching `PhysTTConfig.for_ablation`."""
    variants: list[tuple[str, PhysTTSotaConfig]] = []
    for mode in ABLATION_MODES:
        ab = PhysTTConfig.for_ablation(mode)
        d = base_cfg.serialize()
        d["name"] = mode
        d["ablation_mode"] = mode
        d["use_jtext_core"] = bool(ab.use_jtext_core)
        d["use_fast_intra"] = bool(ab.use_fast_intra)
        d["use_slow_inter"] = bool(ab.use_slow_inter)
        d["use_slow_lora"] = bool(ab.use_slow_lora)
        d["use_slow_head"] = bool(ab.use_slow_head)
        d["use_rsi_warm_prior"] = bool(ab.use_rsi_warm_prior)
        variants.append((mode, config_from_dict(d)))
    return variants


def audit_phystt_r0_5_bars(step_results: dict[str, dict[str, Any]], cohort_name: str) -> dict[str, Any]:
    r0 = step_results.get("R0_east_only", {}).get("metrics", {})
    r1 = step_results.get("R1_jtext_frozen", {}).get("metrics", {})
    r2 = step_results.get("R2_jtext_plus_intra_only", {}).get("metrics", {})
    r3 = step_results.get("R3_jtext_plus_rsi_inter_only", {}).get("metrics", {})
    r4 = step_results.get("R4_jtext_intra_plus_rsi_head_only", {}).get("metrics", {})
    r5a = step_results.get("R5a_full_no_intra", {}).get("metrics", {})
    r5 = step_results.get("R5_full_phystt", {}).get("metrics", {})
    rt5 = step_results.get("R5_full_phystt", {}).get("runtime", {})

    def _g(m: dict[str, Any], k: str) -> float:
        v = m.get(k)
        return 0.0 if v is None else float(v)

    auc0, auc1, auc2, auc3, auc4, auc5a, auc5 = (
        _g(r0, "timely_auroc"),
        _g(r1, "timely_auroc"),
        _g(r2, "timely_auroc"),
        _g(r3, "timely_auroc"),
        _g(r4, "timely_auroc"),
        _g(r5a, "timely_auroc"),
        _g(r5, "timely_auroc"),
    )
    p10_0, p10_1, p10_2, p10_3, _p10_4, p10_5a, p10_5 = (
        _g(r0, "pauc10_shen"),
        _g(r1, "pauc10_shen"),
        _g(r2, "pauc10_shen"),
        _g(r3, "pauc10_shen"),
        _g(r4, "pauc10_shen"),
        _g(r5a, "pauc10_shen"),
        _g(r5, "pauc10_shen"),
    )
    tpr0, tpr1, tpr2, tpr3, _tpr4, tpr5a, tpr5 = (
        _g(r0, "operational_tpr"),
        _g(r1, "operational_tpr"),
        _g(r2, "operational_tpr"),
        _g(r3, "operational_tpr"),
        _g(r4, "operational_tpr"),
        _g(r5a, "operational_tpr"),
        _g(r5, "operational_tpr"),
    )

    return {
        "cohort": cohort_name,
        "R1_ZS_AUROC": auc1,
        "R1_ZS_pAUC10": p10_1,
        "R5_AUROC": auc5,
        "R5_pAUC10": p10_5,
        "R5_OpTPR": tpr5,
        "R5_FPR": _g(r5, "fpr"),
        "R5_rMax": _g(r5, "rolling_100_max_fpr"),
        "R5_vs_R0_dAUC": auc5 - auc0,
        "R5_vs_R0_dpAUC10": p10_5 - p10_0,
        "R5_vs_R0_dOpTPR": tpr5 - tpr0,
        "Intra_solo_dAUC (R2-R1)": auc2 - auc1,
        "Intra_solo_dpAUC10 (R2-R1)": p10_2 - p10_1,
        "Intra_solo_dOpTPR (R2-R1)": tpr2 - tpr1,
        "Inter_RSI_solo_dAUC (R3-R1)": auc3 - auc1,
        "Inter_RSI_solo_dpAUC10 (R3-R1)": p10_3 - p10_1,
        "Inter_RSI_solo_dOpTPR (R3-R1)": tpr3 - tpr1,
        "LoRA_vs_Head_dAUC (R5-R4)": auc5 - auc4,
        "Intra_on_top_R5_dAUC (R5-R5a)": auc5 - auc5a,
        "Intra_on_top_R5_dpAUC10 (R5-R5a)": p10_5 - p10_5a,
        "Intra_on_top_R5_dOpTPR (R5-R5a)": tpr5 - tpr5a,
        "R5_JT_share": rt5.get("mean_jtext_contribution_share"),
        "R5_rsi_accepted": rt5.get("rsi_accepted"),
        "R5_rsi_rejected": rt5.get("rsi_rejected"),
        "R5_overfit_gap": rt5.get("mean_train_vs_oof_auc_gap"),
        "bars": {
            "r5_beats_east_only": bool(auc5 > auc0),
            "intra_solo_positive": bool((auc2 > auc1) or (p10_2 > p10_1) or (tpr2 > tpr1)),
            "inter_rsi_beats_frozen": bool(auc3 > auc1),
            "intra_on_top_r5_positive": bool((auc5 >= auc5a) or (p10_5 >= p10_5a) or (tpr5 >= tpr5a)),
            "r5_fpr_le_165": bool(_g(r5, "fpr") <= 0.165),
            "r5_rmax_le_200": bool(_g(r5, "rolling_100_max_fpr") <= 0.200),
            "r5_overfit_gap_lt_007": bool((rt5.get("mean_train_vs_oof_auc_gap") or 0.0) < 0.07),
        },
    }


def _reconstruct_stream_from_sealed_ledger(
    sname: str,
    base_cfg: PhysTTSotaConfig,
    trim_sec: float | None,
    warm_ids: list[int] | None,
    ledger_dir: Path,
    audit_meta: dict[int, dict[str, Any]],
) -> dict[str, Any] | None:
    iss_path = ledger_dir / f"{sname}_issued.jsonl.gz"
    sco_path = ledger_dir / f"{sname}_scored.jsonl.gz"
    if not (iss_path.exists() and sco_path.exists()):
        return None
    try:
        verify_sealed_ledger(iss_path, sco_path)
    except (OSError, ValueError, RuntimeError, KeyError):
        return None
    scored_records = _read_gz_jsonl(sco_path)
    if not scored_records:
        return None

    metrics = evaluate_stream_sota(
        scored_records,
        deadline_ms=base_cfg.deadline_ms,
        near_upper_ms=base_cfg.near_upper_ms,
        audit_meta=audit_meta,
        rolling_window=100,
    )
    metrics["early_slices"] = _compute_slice_metrics(
        scored_records, deadline_ms=base_cfg.deadline_ms, near_upper_ms=base_cfg.near_upper_ms
    )
    metrics["deployment_curve"] = _compute_deployment_buckets(
        scored_records, deadline_ms=base_cfg.deadline_ms, near_upper_ms=base_cfg.near_upper_ms
    )
    if len(scored_records) >= 1000:
        metrics["fine_chronological_curve"] = _compute_fine_chronological_curve(
            scored_records, deadline_ms=base_cfg.deadline_ms, near_upper_ms=base_cfg.near_upper_ms
        )

    trimmed_detectable_metrics = None
    if trim_sec is not None:
        cutoff = float(trim_sec) + base_cfg.deadline_ms / 1000.0
        det_rows = [
            r
            for r in scored_records
            if (not r["is_disrupt"]) or (r["down_time"] is not None and float(r["down_time"]) > cutoff)
        ]
        trimmed_detectable_metrics = evaluate_stream_sota(
            det_rows,
            deadline_ms=base_cfg.deadline_ms,
            near_upper_ms=base_cfg.near_upper_ms,
            audit_meta=audit_meta,
            rolling_window=100,
        )

    jt_shares = [
        float(r["jtext_contribution_share"])
        for r in scored_records
        if r.get("jtext_contribution_share") is not None
    ]
    pred_ms = [float(r.get("predict_ms", 0.0)) for r in scored_records]
    d = base_cfg.serialize()
    d["name"] = f"{base_cfg.name}__{sname}"
    d["trim_start_sec"] = trim_sec
    scfg = config_from_dict(d)
    rt_reconstructed: dict[str, Any] = {
        "n_eval_shots": len(scored_records),
        "n_warm_shots": len(warm_ids) if warm_ids else 0,
        "n_features": N_FEATURES,
        "cache_version": CACHE_VERSION,
        "elapsed_sec": float(sum(pred_ms) / 1000.0),
        "mean_predict_ms": float(np.mean(pred_ms)) if pred_ms else 0.0,
        "n_refits": int(sum(1 for r in scored_records if r.get("refit_happened"))),
        "final_version": int(scored_records[-1].get("model_version", 0)),
        "frozen_backbone_immutable": True,
        "mean_jtext_contribution_share": float(np.mean(jt_shares)) if jt_shares else None,
        "resumed_from_verified_ledger": True,
    }
    rt_sidecar = ledger_dir / f"{sname}_runtime.json"
    if rt_sidecar.exists():
        try:
            saved_rt = json.loads(rt_sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved_rt = None
        if isinstance(saved_rt, dict):
            rt_reconstructed.update(saved_rt)
            rt_reconstructed["resumed_from_verified_ledger"] = True
    return {
        "config_sha256": scfg.config_sha256(),
        "trim_start_sec": trim_sec,
        "n_warm_shots": len(warm_ids) if warm_ids else 0,
        "metrics": metrics,
        "trimmed_detectable_metrics": trimmed_detectable_metrics,
        "runtime": rt_reconstructed,
        "ledger": {
            "issued_path": str(iss_path),
            "scored_path": str(sco_path),
            "issued_sha256": sha256(iss_path.read_bytes()).hexdigest(),
            "scored_sha256": sha256(sco_path.read_bytes()).hexdigest(),
            "n_records": len(scored_records),
        },
    }


def _save_traces(path: Path, traces: dict[int, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {}
    arrays = {}
    for sid, tr in traces.items():
        meta[str(sid)] = {k: v for k, v in tr.items() if not isinstance(v, np.ndarray)}
        for k, v in tr.items():
            if isinstance(v, np.ndarray):
                arrays[f"s{sid}_{k}"] = v
    save_json(path.with_suffix(".json"), meta)
    np.savez_compressed(path, **arrays)


# ---------------------------------------------------------------------------
# Stage 1: Source Foundation Training, Zero-Shot Check & Causality Proof
# ---------------------------------------------------------------------------


def stage_source(
    tag: str = "phystt_v1",
    force: bool = False,
    config_path: Path | None = None,
) -> PhysTTSourceBundle:
    print(f"=== Stage A: Frozen J-TEXT PhysTT ({ACTIVE_ARCH}) Foundation ({CACHE_VERSION}, D={N_FEATURES}, tag={tag}) ===", flush=True)
    cache = _make_feature_cache(enabled=True)
    model_ov: dict[str, Any] = {}
    if config_path is not None and Path(config_path).exists():
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        model_ov = dict(raw.get("model_overrides") or {})

    bundle = build_or_load_phystt_source(
        CKPT_TT_DIR, tag=tag, model_overrides=model_ov, cache=cache, force_retrain=force
    )

    splits = load_east_splits()
    audit_meta = build_east_audit_table()

    # 1. Causality + SHA-256 Frozen-Core Immutability check (with active inter-shot refit!)
    caus_cfg = PhysTTSotaConfig(
        name=f"causality_{tag}",
        source_tag=tag,
        model_overrides={**model_ov, "min_support_per_class": 2, "refit_every_early": 4},
    )
    cres = verify_phystt_causality(bundle, caus_cfg, splits["dev421"][:12], cache=cache)
    print(
        f"  [Causality & Immutability] cross_shot={cres['cross_shot_exact_match']} "
        f"intra_max_diff={cres['intra_shot_max_diff']:.2e} "
        f"fast_violations={cres['fast_hygiene_violations']} "
        f"frozen_immutable={cres['frozen_backbone_immutable']} "
        f"add_err={cres['component_additivity_max_err']:.2e} VRAM={cres['cuda_vram_peak_mb']:.0f}MB",
        flush=True,
    )

    # 2. Zero-Shot J-TEXT -> EAST check on dev421 & balanced360 (R1_jtext_frozen)
    zs_results: dict[str, Any] = {}
    zs_cfg = PhysTTSotaConfig(
        name=f"zs_{tag}",
        ablation_mode="R1_jtext_frozen",
        source_tag=tag,
        use_jtext_core=True,
        use_fast_intra=False,
        use_slow_inter=False,
        use_slow_lora=False,
        use_slow_head=False,
        use_rsi_warm_prior=False,
        model_overrides=model_ov,
    )
    for cname in ("dev421", "balanced360"):
        eng = PhysTTSotaEngine(bundle, zs_cfg, cache=cache)
        res = eng.run_stream(splits[cname], audit_meta=audit_meta)
        print("  " + compact_line(f"ZS {cname}", res["metrics"], res["runtime"]), flush=True)
        zs_results[cname] = {"metrics": res["metrics"], "runtime": res["runtime"]}
        _clear_cuda()

    payload = {
        "tag": tag,
        "cache_version": CACHE_VERSION,
        "n_features": N_FEATURES,
        "source_summary": bundle.source_summary,
        "causality": cres,
        "zero_shot_east": zs_results,
        "rss_mb": _rss_mb(),
    }
    save_json(RESULTS_TT_DIR / f"source_phystt_{tag}_report.json", payload)
    return bundle


# ---------------------------------------------------------------------------
# Stage 2: Fast `dev421` 7-Rung Ablation (`R0..R5 + R5a`) & Polish
# ---------------------------------------------------------------------------


def stage_r0_5_dev(
    tag: str = "phystt_v1",
    config_path: Path | None = None,
    out_name: str = "r0_5_dev421_phystt.json",
) -> dict[str, Any]:
    cache = _make_feature_cache(enabled=True)
    splits = load_east_splits()
    audit_meta = build_east_audit_table()

    if config_path is not None and Path(config_path).exists():
        base_cfg = config_from_dict(json.loads(Path(config_path).read_text(encoding="utf-8")))
    else:
        base_cfg = PhysTTSotaConfig(name=f"phystt_dev421_{tag}", source_tag=tag)

    bundle = build_or_load_phystt_source(
        CKPT_TT_DIR, tag=base_cfg.source_tag, model_overrides=base_cfg.model_overrides, cache=cache
    )
    variants = build_phystt_r0_5_variants(base_cfg)
    print(f"\n=== Stage B: 7-Rung R0..R5 (+R5a) PhysTT-FastSlow Ablation on dev421 ({len(splits['dev421'])} shots) ===", flush=True)
    step_res: dict[str, Any] = {}
    for label, vcfg in variants:
        eng = PhysTTSotaEngine(bundle, vcfg, cache=cache)
        res = eng.run_stream(splits["dev421"], audit_meta=audit_meta)
        es60 = (res["metrics"].get("early_slices") or {}).get("first_60") or {}
        f60_s = (
            f" | f60={es60.get('timely_auroc', 0):.4f}/{100.0 * (es60.get('operational_tpr') or 0):.1f}%"
            if es60
            else ""
        )
        print("  " + compact_line(label, res["metrics"], res["runtime"]) + f60_s, flush=True)
        step_res[label] = {
            "config": res["config"],
            "config_sha256": res["config_sha256"],
            "metrics": res["metrics"],
            "runtime": res["runtime"],
        }
        _clear_cuda()

    audit = audit_phystt_r0_5_bars(step_res, "dev421")
    print("  --- 7-Rung Bar Audit [dev421] ---", flush=True)
    print(
        f"    R1 Frozen JT: AUC={audit['R1_ZS_AUROC']:.4f}, p10={audit['R1_ZS_pAUC10']:.4f} | "
        f"R5 vs R0: dAUC={audit['R5_vs_R0_dAUC']:+.4f}, dp10={audit['R5_vs_R0_dpAUC10']:+.4f}, dOpTPR={100.0 * audit['R5_vs_R0_dOpTPR']:+.2f}pp",
        flush=True,
    )
    print(
        f"    Intra solo (R2-R1, 0-lbl): dAUC={audit['Intra_solo_dAUC (R2-R1)']:+.4f}, dp10={audit['Intra_solo_dpAUC10 (R2-R1)']:+.4f}, dOpTPR={100.0 * audit['Intra_solo_dOpTPR (R2-R1)']:+.2f}pp | "
        f"RSI solo (R3-R1): dAUC={audit['Inter_RSI_solo_dAUC (R3-R1)']:+.4f} | "
        f"LoRA vs Head (R5-R4): dAUC={audit['LoRA_vs_Head_dAUC (R5-R4)']:+.4f} | "
        f"Intra+R5 (R5-R5a): dAUC={audit['Intra_on_top_R5_dAUC (R5-R5a)']:+.4f}, dOpTPR={100.0 * audit['Intra_on_top_R5_dOpTPR (R5-R5a)']:+.2f}pp",
        flush=True,
    )
    print(
        f"    RSI Gate: +{audit['R5_rsi_accepted']}/-{audit['R5_rsi_rejected']} | gap={audit['R5_overfit_gap']} | Bars: {audit['bars']}",
        flush=True,
    )
    out = {
        "stream": "dev421",
        "n_shots": len(splits["dev421"]),
        "base_config": base_cfg.serialize(),
        "steps": step_res,
        "audit": audit,
        "rss_mb": _rss_mb(),
    }
    save_json(RESULTS_TT_DIR / out_name, out)
    print(f"Saved dev421 R0..R5 report to {RESULTS_TT_DIR / out_name}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Stage 3: Full Chronological EAST Locked Evaluation
# ---------------------------------------------------------------------------


def stage_locked_eval(
    config_path: Path,
    *,
    round_name: str = "phystt_sota",
    include_trim: bool = True,
    include_warm_bal360: bool = True,
    capture_case_studies: bool = True,
    resume: bool = True,
) -> dict[str, Any]:
    raw_cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    base_cfg = config_from_dict(raw_cfg)
    cfg_sha = base_cfg.config_sha256()

    print(
        f"\n=== Stage C1: Locked Full-Stream CUDA Evaluation [{round_name}] name={base_cfg.name} "
        f"policy={base_cfg.policy_name} sha={cfg_sha[:12]} ===",
        flush=True,
    )
    cache = _make_feature_cache(enabled=True)
    bundle = build_or_load_phystt_source(
        CKPT_TT_DIR, tag=base_cfg.source_tag, model_overrides=base_cfg.model_overrides, cache=cache
    )
    splits = load_east_splits()
    audit_meta = build_east_audit_table()
    ledger_dir = RESULTS_TT_DIR / f"ledgers_{round_name}"
    ledger_dir.mkdir(parents=True, exist_ok=True)

    caus_res = verify_phystt_causality(bundle, base_cfg, splits["dev421"][:12], cache=cache)
    print(
        f"  [Pre-Lock Causality] cross_shot={caus_res['cross_shot_exact_match']} "
        f"intra_max_diff={caus_res['intra_shot_max_diff']:.2e} "
        f"frozen_immutable={caus_res['frozen_backbone_immutable']} "
        f"add_err={caus_res['component_additivity_max_err']:.2e}",
        flush=True,
    )

    stream_specs: list[tuple[str, list[int], float | None, list[int] | None]] = [
        ("dev421", splits["dev421"], None, None),
        ("balanced360", splits["balanced360"], None, None),
        ("S4_test723_cold", splits["S4_test723_cold"], None, None),
        ("S1_unseen2172", splits["S1_unseen2172"], None, None),
        ("S2_ext2593", splits["S2_ext2593"], None, None),
        ("S3_all2953", splits["S3_all2953"], None, None),
    ]
    if include_trim:
        stream_specs.append(("S1_unseen2172_trim3s", splits["S1_unseen2172"], 3.0, None))
        stream_specs.append(("S2_ext2593_trim3s", splits["S2_ext2593"], 3.0, None))
    if include_warm_bal360:
        stream_specs.append(("balanced360_warm_sup110", splits["balanced360"], None, splits["support110"]))

    results_by_stream: dict[str, Any] = {}
    manifest_ledgers: dict[str, Any] = {}

    for sname, sids, trim_sec, warm_ids in stream_specs:
        if resume:
            rec = _reconstruct_stream_from_sealed_ledger(
                sname, base_cfg, trim_sec, warm_ids, ledger_dir, audit_meta
            )
            if rec is not None and len(sids) == rec["runtime"]["n_eval_shots"]:
                results_by_stream[sname] = rec
                manifest_ledgers[sname] = rec["ledger"]
                print("  [RESUMED] " + compact_line(sname, rec["metrics"], rec["runtime"]), flush=True)
                continue

        d = base_cfg.serialize()
        d["name"] = f"{base_cfg.name}__{sname}"
        d["trim_start_sec"] = trim_sec
        scfg = config_from_dict(d)

        trace_shots: set[int] | None = None
        if capture_case_studies and sname == "S1_unseen2172":
            vde_s = [
                s
                for s in sids
                if audit_meta[s]["is_disrupt"]
                and audit_meta[s].get("adv_time_ms") is not None
                and audit_meta[s]["adv_time_ms"] < 30.0
                and not audit_meta[s]["is_unlisted547"]
            ][:15]
            ge30_s = [
                s
                for s in sids
                if audit_meta[s]["is_disrupt"]
                and audit_meta[s].get("adv_time_ms") is not None
                and audit_meta[s]["adv_time_ms"] >= 50.0
                and not audit_meta[s]["is_unlisted547"]
            ][:15]
            safe_s = [s for s in sids if not audit_meta[s]["is_disrupt"]][100:110]
            trace_shots = set(vde_s + ge30_s + safe_s)

        sample_attn = 10 if sname in ("S1_unseen2172", "S3_all2953") else 0
        eng = PhysTTSotaEngine(bundle, scfg, cache=cache)
        res = eng.run_stream(
            sids,
            audit_meta=audit_meta,
            warm_start_shots=warm_ids,
            ledger_stem=ledger_dir / sname,
            capture_trace_shots=trace_shots,
            sample_attn_every=sample_attn,
            progress_every=500 if len(sids) >= 1000 else 0,
        )
        linfo = res["ledger"]
        assert linfo is not None
        verify_sealed_ledger(Path(linfo["issued_path"]), Path(linfo["scored_path"]))
        save_json(ledger_dir / f"{sname}_runtime.json", res["runtime"])

        s_entry = {
            "config_sha256": res["config_sha256"],
            "trim_start_sec": trim_sec,
            "n_warm_shots": len(warm_ids) if warm_ids else 0,
            "metrics": res["metrics"],
            "trimmed_detectable_metrics": res["trimmed_detectable_metrics"],
            "runtime": res["runtime"],
            "ledger": linfo,
        }
        results_by_stream[sname] = s_entry
        manifest_ledgers[sname] = linfo
        print("  " + compact_line(sname, s_entry["metrics"], s_entry["runtime"]), flush=True)
        if trim_sec is not None and s_entry["trimmed_detectable_metrics"] is not None:
            print("  " + compact_line(f"{sname}[det>3.03]", s_entry["trimmed_detectable_metrics"]), flush=True)
        if sname in ("dev421", "balanced360", "S1_unseen2172", "S2_ext2593", "S3_all2953", "S4_test723_cold"):
            print_subgroup_brief(s_entry["metrics"])
        if trace_shots and res["captured_traces"]:
            _save_traces(RESULTS_TT_DIR / f"case_study_traces_{round_name}.npz", res["captured_traces"])
        _clear_cuda()

    scorecard = check_sota_bar(results_by_stream)
    print(f"\n=== SOTA Bar Scorecard [{round_name}]: {scorecard['n_passed']}/{scorecard['n_total']} PASSED ===", flush=True)
    for k, chk in scorecard["checks"].items():
        mark = "PASS" if chk["passed"] else "MISS"
        val_s = "n/a" if chk["value"] is None else f"{chk['value']:.4f}"
        print(f"  [{mark}] {k:34s}: {val_s} ({chk['op']} {chk['target']:.4f})", flush=True)

    full_payload = {
        "round": round_name,
        "locked_config": base_cfg.serialize(),
        "locked_config_sha256": cfg_sha,
        "causality_check": caus_res,
        "sota_scorecard": scorecard,
        "streams": results_by_stream,
        "rss_mb": _rss_mb(),
    }
    res_sha = save_json(RESULTS_TT_DIR / f"locked_results_{round_name}.json", full_payload)
    manifest = {
        "round": round_name,
        "locked_config_path": str(config_path),
        "locked_config_sha256": cfg_sha,
        "results_json_sha256": res_sha,
        "ledgers": manifest_ledgers,
    }
    save_json(RESULTS_TT_DIR / f"MANIFEST_{round_name}.json", manifest)
    return full_payload


# ---------------------------------------------------------------------------
# Stage 4: Full Chronological `S3_all2953` 7-Rung Ablation (`R0..R5 + R5a`)
# ---------------------------------------------------------------------------


def stage_r0_5_s3(
    config_path: Path,
    *,
    round_name: str = "phystt_sota",
    resume: bool = True,
) -> dict[str, Any]:
    raw_cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    base_cfg = config_from_dict(raw_cfg)
    cache = _make_feature_cache(enabled=True)
    bundle = build_or_load_phystt_source(
        CKPT_TT_DIR, tag=base_cfg.source_tag, model_overrides=base_cfg.model_overrides, cache=cache
    )
    splits = load_east_splits()
    sids = splits["S3_all2953"]
    audit_meta = build_east_audit_table()
    rung_cache_dir = RESULTS_TT_DIR / f"r0_5_cache_{round_name}"
    rung_cache_dir.mkdir(parents=True, exist_ok=True)
    variants = build_phystt_r0_5_variants(base_cfg)

    print(f"\n=== Stage C2: 7-Rung R0..R5 (+R5a) PhysTT Ablation on S3_all2953 ({len(sids)} shots) ===", flush=True)
    step_res: dict[str, Any] = {}
    for label, vcfg in variants:
        cpath = rung_cache_dir / f"S3_all2953__{label}.json"
        if resume and cpath.exists():
            entry = json.loads(cpath.read_text(encoding="utf-8"))
            step_res[label] = entry
            print("  [RESUMED] " + compact_line(f"S3:{label}", entry["metrics"], entry["runtime"]), flush=True)
            continue
        if resume and label == "R5_full_phystt":
            ledger_dir = RESULTS_TT_DIR / f"ledgers_{round_name}"
            rebuilt = _reconstruct_stream_from_sealed_ledger(
                "S3_all2953", base_cfg, None, None, ledger_dir, audit_meta
            )
            if rebuilt is not None:
                entry = {
                    "config": vcfg.serialize(),
                    "config_sha256": vcfg.config_sha256(),
                    "metrics": rebuilt["metrics"],
                    "runtime": rebuilt["runtime"],
                }
                step_res[label] = entry
                save_json(cpath, entry)
                print("  [REUSED LEDGER] " + compact_line(f"S3:{label}", entry["metrics"], entry["runtime"]), flush=True)
                continue

        eng = PhysTTSotaEngine(bundle, vcfg, cache=cache)
        res = eng.run_stream(sids, audit_meta=audit_meta, progress_every=1000)
        entry = {
            "config": res["config"],
            "config_sha256": res["config_sha256"],
            "metrics": res["metrics"],
            "runtime": res["runtime"],
        }
        step_res[label] = entry
        save_json(cpath, entry)
        print("  " + compact_line(f"S3:{label}", entry["metrics"], entry["runtime"]), flush=True)
        _clear_cuda()

    ordered_steps = {label: step_res[label] for label, _ in variants if label in step_res}
    audit = audit_phystt_r0_5_bars(ordered_steps, "S3_all2953")
    print("  --- 7-Rung Bar Audit [S3_all2953] ---", flush=True)
    print(
        f"    R1 Frozen JT: AUC={audit['R1_ZS_AUROC']:.4f} | R5 vs R0: dAUC={audit['R5_vs_R0_dAUC']:+.4f}, "
        f"dp10={audit['R5_vs_R0_dpAUC10']:+.4f}, dOpTPR={100.0 * audit['R5_vs_R0_dOpTPR']:+.2f}pp | "
        f"Intra solo (R2-R1): dAUC={audit['Intra_solo_dAUC (R2-R1)']:+.4f} | "
        f"RSI solo (R3-R1): dAUC={audit['Inter_RSI_solo_dAUC (R3-R1)']:+.4f} | "
        f"Intra+R5 (R5-R5a): dAUC={audit['Intra_on_top_R5_dAUC (R5-R5a)']:+.4f}",
        flush=True,
    )

    fine_curve: list[dict[str, Any]] = []
    sco_p = RESULTS_TT_DIR / f"ledgers_{round_name}" / "S3_all2953_scored.jsonl.gz"
    if sco_p.exists():
        recs = _read_gz_jsonl(sco_p)
        fine_curve = _compute_fine_chronological_curve(recs, deadline_ms=30.0, near_upper_ms=3000.0)

    out = {
        "round": round_name,
        "stream": "S3_all2953",
        "n_shots": len(sids),
        "locked_config_sha256": base_cfg.config_sha256(),
        "steps": ordered_steps,
        "audit": audit,
        "fine_chronological_curve": fine_curve,
        "rss_mb": _rss_mb(),
    }
    save_json(RESULTS_TT_DIR / f"r0_5_s3_{round_name}.json", out)
    return out


# ---------------------------------------------------------------------------
# Stage 5: Cross-Tokamak Generalization Proofs (Reverse EAST->J-TEXT + Stripped)
# ---------------------------------------------------------------------------


def stage_gen_proofs(config_path: Path, *, round_name: str = "phystt_sota") -> dict[str, Any]:
    raw_cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    base_cfg = config_from_dict(raw_cfg)
    cache = _make_feature_cache(enabled=True)
    splits_east = load_east_splits()
    splits_jt = load_jtext_splits()
    audit_meta = build_east_audit_table()
    ledger_dir = RESULTS_TT_DIR / f"ledgers_{round_name}"
    ledger_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Stage C3: Cross-Tokamak Generalization Proofs [{round_name}] (EXACT Locked Config, Zero Retuning) ===", flush=True)

    # --- Proof 1: Bidirectional Reverse Transfer (EAST -> J-TEXT TEST220) ---
    print("\n--- Proof 1: Bidirectional Reverse Transfer (EAST -> J-TEXT TEST220, 0-Cold-Start) ---", flush=True)
    east_tv_all = [s for s in splits_east["tv_test_2406"] if s not in set(splits_east["S4_test723_cold"])]
    east_src_train = east_tv_all[:1100]
    east_src_val = east_tv_all[1100:1300]
    east_spec = get_tokamak_spec("EAST")
    east_scales = cache.get_or_fit_source_scales(east_src_train, source_device="EAST", device_spec=east_spec)

    east_ckpt = CKPT_TT_DIR / f"{base_cfg.source_tag}_east_reverse_foundation.pt"
    if east_ckpt.exists():
        east_src_model = PhysTTFastSlowModel.load(east_ckpt, device_spec=east_spec)
        fit_info = {"loaded_from_cache": str(east_ckpt)}
        print(f"  Loaded cached EAST reverse foundation from {east_ckpt}", flush=True)
    else:
        tr_pairs = [
            (cache.extract("EAST", s, source_scales=east_scales, device_spec=east_spec), read_outcome("EAST", s))
            for s in east_src_train
        ]
        va_pairs = [
            (cache.extract("EAST", s, source_scales=east_scales, device_spec=east_spec), read_outcome("EAST", s))
            for s in east_src_val
        ]
        valid_k = set(PhysTTConfig().serialize().keys())
        ov = {k: v for k, v in base_cfg.model_overrides.items() if k in valid_k}
        ov["jtext_normal_rampdown_excl_ms"] = 0.0  # EAST source normals have no J-TEXT rampdown artifact
        east_src_model = build_phystt_model(config=PhysTTConfig(**ov), device_spec=east_spec)
        t0 = time.perf_counter()
        fit_info = east_src_model.fit_source(tr_pairs, val_shots=va_pairs, source_spec=east_spec)
        east_src_model.save(east_ckpt)
        print(
            f"  Trained frozen EAST source PhysTT in {time.perf_counter() - t0:.1f}s (params={east_src_model.param_count})",
            flush=True,
        )
        del tr_pairs, va_pairs
        _clear_cuda()

    east_bundle = PhysTTSourceBundle(
        tag=f"east_source_{round_name}",
        source_scales=east_scales,
        model=east_src_model,
        source_summary={"east_fit_info": fit_info},
    )

    rev_results: dict[str, Any] = {}
    jt_test220 = splits_jt["test"]
    jt_spec = get_tokamak_spec("J-TEXT")
    for dl_ms in (10.0, 30.0):
        d = base_cfg.serialize()
        d["name"] = f"reverse_EAST_to_JTEXT_TEST220_gt{int(dl_ms)}ms"
        d["source_device"] = "EAST"
        d["target_device"] = "J-TEXT"
        d["deadline_ms"] = float(dl_ms)
        rcfg = config_from_dict(d)
        eng = PhysTTSotaEngine(east_bundle, rcfg, cache=cache, target_spec=jt_spec)
        res = eng.run_stream(
            jt_test220,
            audit_meta=None,
            ledger_stem=ledger_dir / f"reverse_EAST_to_JTEXT_gt{int(dl_ms)}ms",
        )
        print("  " + compact_line(f"EAST->JTEXT (>{int(dl_ms)}ms)", res["metrics"], res["runtime"]), flush=True)
        rev_results[f"gt{int(dl_ms)}ms"] = {"metrics": res["metrics"], "runtime": res["runtime"], "ledger": res["ledger"]}

        dz = dict(d)
        dz["name"] = f"reverse_ZS_gt{int(dl_ms)}ms"
        dz["use_fast_intra"] = False
        dz["use_slow_inter"] = False
        dz["use_slow_lora"] = False
        dz["use_slow_head"] = False
        eng_z = PhysTTSotaEngine(east_bundle, config_from_dict(dz), cache=cache, target_spec=jt_spec)
        res_z = eng_z.run_stream(jt_test220, audit_meta=None)
        print("  " + compact_line(f"EAST->JTEXT ZS (>{int(dl_ms)}ms)", res_z["metrics"], res_z["runtime"]), flush=True)
        rev_results[f"gt{int(dl_ms)}ms_frozen_zs"] = {"metrics": res_z["metrics"], "runtime": res_z["runtime"]}
        _clear_cuda()

    # --- Proof 2: Stripped-Diagnostic Stress Test (balanced360, ZERO Retuning!) ---
    print("\n--- Proof 2: Stripped-Diagnostic Tokamak Stress Test (EAST balanced360, 0-Cold-Start) ---", flush=True)
    jt_bundle = build_or_load_phystt_source(
        CKPT_TT_DIR, tag=base_cfg.source_tag, model_overrides=base_cfg.model_overrides, cache=cache
    )
    bal360 = splits_east["balanced360"]
    strip_results: dict[str, Any] = {}
    for label, mask_chs in (
        ("full_diagnostics", ()),
        ("no_CIII_100pct", ("CIII",)),
        ("no_Bt_100pct", ("Bt",)),
        ("no_Mir_avg_100pct", ("Mir",)),
    ):
        d = base_cfg.serialize()
        d["name"] = f"strip_{label}"
        d["mask_channels"] = list(mask_chs)
        scfg = config_from_dict(d)
        eng = PhysTTSotaEngine(jt_bundle, scfg, cache=cache)
        res = eng.run_stream(bal360, audit_meta=audit_meta)
        print("  " + compact_line(f"bal360 [{label}]", res["metrics"], res["runtime"]), flush=True)
        strip_results[label] = {
            "mask_channels": list(mask_chs),
            "metrics": res["metrics"],
            "runtime": res["runtime"],
        }
        _clear_cuda()

    payload = {
        "round": round_name,
        "locked_config_sha256": base_cfg.config_sha256(),
        "reverse_EAST_to_JTEXT_TEST220": rev_results,
        "stripped_diagnostics_balanced360": strip_results,
        "rss_mb": _rss_mb(),
    }
    save_json(RESULTS_TT_DIR / f"gen_proofs_{round_name}.json", payload)
    print(f"Saved generalization proofs to {RESULTS_TT_DIR / f'gen_proofs_{round_name}.json'}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Stage 6 (Step D): Strictly Causal Heterogeneous Dual-Family Fusion
# (`PhysTT-FastSlow` [Neural Transformer on CUDA] + `PhysTree r6_sota` [GBDT])
# ---------------------------------------------------------------------------


def _robust_loc_scale(arr: np.ndarray) -> tuple[float, float]:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) < 4:
        return 0.0, 1.0
    med = float(np.median(a))
    q75, q25 = np.percentile(a, [75.0, 25.0])
    sc = max(0.25, float((q75 - q25) / 1.3489795), float(1.4826 * np.median(np.abs(a - med))))
    return med, sc


FORBIDDEN_ISSUED_KEYS: frozenset[str] = frozenset(
    {
        "is_disrupt",
        "down_time",
        "adv_time_ms",
        "outcome_kind",
        "lead_ms",
        "timely_peak",
        "margin_peak",
        "composite_timely_peak",
        "IsDisrupt",
        "DownTime",
    }
)


def _assert_no_forbidden_issued_keys(rec: dict[str, Any], *, context: str = "") -> None:
    leaked = FORBIDDEN_ISSUED_KEYS & set(rec.keys())
    if leaked:
        raise AssertionError(f"Pre-reveal issued record leaked forbidden keys {sorted(leaked)} ({context})")


class DualFamilyPhysTTTreeModel:
    """100% Strictly Step-by-Step 5 ms Causal Heterogeneous Fusion (`PhysTT` + `PhysTree`).

    - At every 5 ms step `t`, blends excess-above-threshold margins using ONLY information at `<= t`
      and pre-shot locked scalar thresholds `(tau_tree, tau_tt)` from shots `0..k-1`:
        `z_f(t) = w_tr * (z_tr(t) - tau_tr) + w_tt * (z_tt(t) - tau_tt)`
    - Source-prior excess-margin peaks are computed strictly from source-device normal peaks
      (ZERO target data peeking!).
    - Both models run strictly causally in lockstep (`lock -> score_shot -> 5ms blend -> T6 ->
      seal -> reveal -> reveal_and_update -> exact blended OOF recalibration`).
    - Both frozen source backbones remain 100% SHA-256 immutable!
    """

    def __init__(
        self,
        tree_model: Any,
        tt_model: PhysTTFastSlowModel,
        *,
        weight_tt: float = 0.35,
        use_source_scale_align: bool = True,
        tau_tree_init: float = 0.0,
        tau_tt_init: float = 0.0,
        dual_weighter: DualTimescaleFusionWeighter | None = None,
    ) -> None:
        self.tree = tree_model
        self.tt = tt_model
        self.dual_weighter = dual_weighter
        w0 = dual_weighter.current_weight if dual_weighter is not None else weight_tt
        self.w_tt = float(np.clip(w0, 0.0, 1.0))
        self.w_tree = 1.0 - self.w_tt
        self.version: int = 0
        self.tau_tree_init = float(tau_tree_init)
        self.tau_tt_init = float(tau_tt_init)
        self.use_source_scale_align = bool(use_source_scale_align)

        # In dynamic margin-space fusion `z_f(t) = w_tr*(z_tr(t)-tau_tr) + w_tt*(z_tt(t)-tau_tt)`,
        # both families are dynamically aligned to their own pre-shot causal T6 thresholds!
        self.a_tt = 1.0
        self.b_tt = 0.0

        self.source_normal_peaks_ = self._fuse_source_peaks()
        if dual_weighter is not None and dual_weighter.cfg.use_scale_standardized_blend:
            s_tr, s_tt = dual_weighter.current_scales
            min_sc = float(dual_weighter.cfg.min_margin_scale)
            s_tr_eff = max(min_sc, float(s_tr))
            s_tt_eff = max(min_sc, float(s_tt))
            self.source_normal_mean_ = (
                self.w_tree * (float(tree_model.source_normal_mean_) / s_tr_eff)
                + self.w_tt * (float(tt_model.source_normal_mean_) / s_tt_eff)
            )
            self.source_normal_std_ = max(
                0.05,
                self.w_tree * (float(tree_model.source_normal_std_) / s_tr_eff)
                + self.w_tt * (float(tt_model.source_normal_std_) / s_tt_eff),
            )
        else:
            self.source_normal_mean_ = (
                self.w_tree * float(tree_model.source_normal_mean_)
                + self.w_tt * float(tt_model.source_normal_mean_)
            )
            self.source_normal_std_ = max(
                0.05,
                self.w_tree * float(tree_model.source_normal_std_)
                + self.w_tt * float(tt_model.source_normal_std_),
            )

    def set_weight_tt(self, weight_tt: float) -> tuple[float, float]:
        """Set pre-shot locked fusion weight `w_tt(k)` (and `w_tree(k) = 1 - w_tt(k)`)."""
        self.w_tt = float(np.clip(float(weight_tt), 0.0, 1.0))
        self.w_tree = 1.0 - self.w_tt
        return self.w_tree, self.w_tt

    def _align_tt(self, z_tt: np.ndarray) -> np.ndarray:
        return self.a_tt * np.asarray(z_tt, dtype=np.float64) + self.b_tt

    def _fuse_source_peaks(self) -> np.ndarray:
        p1 = np.sort(np.asarray(self.tree.source_normal_peaks_, dtype=np.float64) - self.tau_tree_init)
        p2 = np.sort(np.asarray(self.tt.source_normal_peaks_, dtype=np.float64) - self.tau_tt_init)
        if self.dual_weighter is not None and self.dual_weighter.cfg.use_scale_standardized_blend:
            s_tr, s_tt = self.dual_weighter.current_scales
            min_sc = float(self.dual_weighter.cfg.min_margin_scale)
            p1 = p1 / max(min_sc, float(s_tr))
            p2 = p2 / max(min_sc, float(s_tt))
        m = min(len(p1), len(p2))
        if m == 0:
            return p1 if len(p1) else p2
        q = np.linspace(0.0, 1.0, m)
        return self.w_tree * np.quantile(p1, q) + self.w_tt * np.quantile(p2, q)

    @property
    def param_count(self) -> int:
        return int(self.tree.param_count + self.tt.param_count)

    def frozen_fingerprints(self) -> dict[str, str]:
        tfp = getattr(self.tree, "jtext_tree_fingerprint", None)
        t_str = str(tfp()) if callable(tfp) else str(tfp)
        return {"tree_fp": t_str, "tt_fp": str(self.tt.frozen_backbone_fingerprint())}

    def score_shot(
        self,
        shot_data: PhysicsShotData,
        *,
        ip_band: str | None = None,
        tau_watch: float | None = None,
        tau_tree: float = 0.0,
        tau_tt: float = 0.0,
        tau_watch_tree: float | None = None,
        tau_watch_tt: float | None = None,
        weight_tt: float | None = None,
        rank: int | None = None,
    ) -> dict[str, Any]:
        """Step-by-step 5 ms strictly causal waveform fusion:
        `z_f(t) = (1 - w_tt(k, t)) * m_tr_eff(t) + w_tt(k, t) * m_tt_eff(t)` using ONLY `<= t`.
        """
        tw_tr = tau_watch_tree if tau_watch_tree is not None else tau_watch
        tw_tt = tau_watch_tt if tau_watch_tt is not None else tau_watch
        sd_tree = _to_phys51_shot_data(shot_data)
        r_tr = self.tree.score_shot(sd_tree, ip_band=ip_band, tau_watch=tw_tr, compute_shap=False)
        r_tt = self.tt.score_shot(shot_data, ip_band=ip_band, tau_watch=tw_tt, return_attn=False)

        z_tr = np.asarray(r_tr.total_logit, dtype=np.float64)
        z_tt = np.asarray(r_tt.total_logit, dtype=np.float64)
        m_tr = z_tr - float(tau_tree)
        m_tt = z_tt - float(tau_tt)
        p_tr_arr = np.asarray(r_tr.pathway_contrib, dtype=np.float64)
        p_tt_arr = np.asarray(r_tt.pathway_contrib, dtype=np.float64)
        ft_tr = r_tr.fast_state_trace
        ft_tt = r_tt.fast_state_trace

        if self.dual_weighter is not None and weight_tt is None:
            fuse_res = self.dual_weighter.fuse_shot(
                z_tr=z_tr,
                z_tt=z_tt,
                tau_tr=float(tau_tree),
                tau_tt=float(tau_tt),
                p_tr=p_tr_arr,
                p_tt=p_tt_arr,
                times_grid=np.asarray(shot_data.times_grid, dtype=np.float64),
                fast_state_trace_tr=ft_tr,
                fast_state_trace_tt=ft_tt,
                rank=rank,
            )
            z_fused = np.asarray(fuse_res["z_fused"], dtype=np.float64)
            w_tt_trace = np.asarray(fuse_res["w_tt_trace"], dtype=np.float64)
            w_inter_locked = float(fuse_res["w_inter_locked"])
            sigma_tree_locked = float(fuse_res["sigma_tree_locked"])
            sigma_tt_locked = float(fuse_res["sigma_tt_locked"])
            w_audit = dict(fuse_res["audit"])
            m_tr_eff = np.asarray(fuse_res["m_tr_eff"], dtype=np.float64)
            m_tt_eff = np.asarray(fuse_res["m_tt_eff"], dtype=np.float64)
            w_tt_eff = float(w_audit["w_intra_mean"])
            w_tr_eff = 1.0 - w_tt_eff
            if len(w_tt_trace) > 0:
                w_vec = w_tt_trace[:, None]
                p_fused = (1.0 - w_vec) * p_tr_arr + w_vec * p_tt_arr
            else:
                p_fused = p_tr_arr.copy()
        else:
            if weight_tt is not None:
                w_tt_eff = float(np.clip(float(weight_tt), 0.0, 1.0))
                w_tr_eff = 1.0 - w_tt_eff
            else:
                w_tt_eff = self.w_tt
                w_tr_eff = self.w_tree
            z_fused = w_tr_eff * m_tr + w_tt_eff * m_tt
            w_tt_trace = np.full(len(z_fused), w_tt_eff, dtype=np.float64)
            w_inter_locked = float(w_tt_eff)
            sigma_tree_locked = 1.0
            sigma_tt_locked = 1.0
            w_audit = {
                "w_inter_locked": w_inter_locked,
                "w_intra_mean": w_inter_locked,
                "w_intra_min": w_inter_locked,
                "w_intra_max": w_inter_locked,
                "w_intra_std": 0.0,
                "w_intra_at_peak": w_inter_locked,
                "sigma_tree_locked": 1.0,
                "sigma_tt_locked": 1.0,
                "ablation_quadrant": "fixed",
            }
            m_tr_eff = m_tr
            m_tt_eff = m_tt
            p_fused = w_tr_eff * p_tr_arr + w_tt_eff * p_tt_arr

        jt_share = w_tr_eff * float(getattr(r_tr, "jtext_contribution_share", 0.0)) + w_tt_eff * float(
            getattr(r_tt, "jtext_contribution_share", 0.0)
        )
        intra_ttt_n_params = int(ft_tt.get("intra_ttt_n_params_updated", 0) or 0)
        intra_ttt_n_steps = int(ft_tt.get("intra_ttt_n_steps", 0) or 0)
        intra_ttt_delta_l2 = float(ft_tt.get("intra_ttt_delta_l2_norm", 0.0) or 0.0)
        return {
            "total_logit": z_fused,
            "tree_logit": z_tr,
            "tt_logit": z_tt,
            "tree_margin": m_tr,
            "tt_margin": m_tt,
            "tree_margin_eff": m_tr_eff,
            "tt_margin_eff": m_tt_eff,
            "tau_tree": float(tau_tree),
            "tau_tt": float(tau_tt),
            "w_tt_locked": w_inter_locked,
            "w_tree_locked": float(1.0 - w_inter_locked),
            "w_tt_trace": w_tt_trace,
            "w_tt_inter_locked": w_inter_locked,
            "w_tt_intra_mean": float(w_audit["w_intra_mean"]),
            "w_tt_intra_min": float(w_audit["w_intra_min"]),
            "w_tt_intra_max": float(w_audit["w_intra_max"]),
            "w_tt_intra_std": float(w_audit["w_intra_std"]),
            "w_tt_at_peak": float(w_audit["w_intra_at_peak"]),
            "sigma_tree_locked": sigma_tree_locked,
            "sigma_tt_locked": sigma_tt_locked,
            "weight_audit": w_audit,
            "intra_ttt_n_params_updated": intra_ttt_n_params,
            "intra_ttt_n_steps": intra_ttt_n_steps,
            "intra_ttt_delta_l2_norm": intra_ttt_delta_l2,
            "pathway_contrib": p_fused,
            "r_tree": r_tr,
            "r_tt": r_tt,
            "jtext_contribution_share": jt_share,
            "started_neutral": bool(ft_tr.get("started_neutral", True) and ft_tt.get("started_neutral", True)),
            "reset_at_end": bool(ft_tr.get("reset_at_end", True) and ft_tt.get("reset_at_end", True)),
        }

    def reveal_and_update(
        self,
        shot_data: PhysicsShotData,
        *,
        is_disrupt: bool,
        down_time: float | None,
        pred_bundle: dict[str, Any],
        outcome_kind: str,
        alarm_idx: int | None,
        shot_id: int,
        rank: int,
        ip_band: str,
        era: str,
    ) -> dict[str, Any]:
        sd_tree = _to_phys51_shot_data(shot_data)
        u_tr = self.tree.reveal_and_update(
            sd_tree,
            is_disrupt=is_disrupt,
            down_time=down_time,
            risk_out=pred_bundle["r_tree"],
            outcome_kind=outcome_kind,
            alarm_idx=alarm_idx,
            shot_id=shot_id,
            rank=rank,
            ip_band=ip_band,
            era=era,
        )
        u_tt = self.tt.reveal_and_update(
            shot_data,
            is_disrupt=is_disrupt,
            down_time=down_time,
            risk_out=pred_bundle["r_tt"],
            outcome_kind=outcome_kind,
            alarm_idx=alarm_idx,
            shot_id=shot_id,
            rank=rank,
            ip_band=ip_band,
            era=era,
        )
        refit = bool(u_tr.get("refit_happened") or u_tt.get("refit_happened"))
        if refit:
            self.version += 1
        return {
            "refit_happened": refit,
            "version": int(self.version),
            "tree_refit": bool(u_tr.get("refit_happened")),
            "tt_refit": bool(u_tt.get("refit_happened")),
            "tree_gap": u_tr.get("train_vs_oof_auc_gap"),
            "tt_gap": u_tt.get("train_vs_oof_auc_gap"),
        }

    def make_oof_scorer(
        self,
        *,
        tau_tree: float = 0.0,
        tau_tt: float = 0.0,
        weight_tt: float | None = None,
        sigma_tree: float | None = None,
        sigma_tt: float | None = None,
    ) -> Callable[..., np.ndarray]:
        sc_tr = self.tree.make_oof_scorer()
        sc_tt = self.tt.make_oof_scorer()
        if weight_tt is not None:
            w_tt = float(np.clip(float(weight_tt), 0.0, 1.0))
        elif self.dual_weighter is not None:
            w_tt = float(self.dual_weighter.current_weight)
        else:
            w_tt = self.w_tt
        w_tr = 1.0 - w_tt
        t_tr, t_tt = float(tau_tree), float(tau_tt)
        if self.dual_weighter is not None and self.dual_weighter.cfg.use_scale_standardized_blend:
            cur_s_tr, cur_s_tt = self.dual_weighter.current_scales
            min_sc = float(self.dual_weighter.cfg.min_margin_scale)
            s_tr = max(min_sc, float(cur_s_tr if sigma_tree is None else sigma_tree))
            s_tt = max(min_sc, float(cur_s_tt if sigma_tt is None else sigma_tt))
        else:
            s_tr = 1.0 if sigma_tree is None else max(1e-6, float(sigma_tree))
            s_tt = 1.0 if sigma_tt is None else max(1e-6, float(sigma_tt))

        def _fused_oof(
            X: np.ndarray,
            shot_ids: np.ndarray | None = None,
            seg_slices: list[tuple[int, int]] | None = None,
        ) -> np.ndarray:
            s_sl = seg_slices if seg_slices is not None else [(0, len(X))]
            X_tr = X[:, :_BASE_N_FEATURES] if (X.ndim == 2 and X.shape[1] > _BASE_N_FEATURES) else X
            z_tr = _call_oof_scorer(sc_tr, X_tr, shot_ids, s_sl)
            z_tt = _call_oof_scorer(sc_tt, X, shot_ids, s_sl)
            return w_tr * ((z_tr - t_tr) / s_tr) + w_tt * ((z_tt - t_tt) / s_tt)

        return _fused_oof


FUSION_V7_ABLATION_CELLS: dict[str, dict[str, bool]] = {
    "A0_base": {
        "force_use_fast_intra": False,
        "force_use_slow_inter": False,
        "use_intra_weight": False,
        "use_inter_weight": False,
    },
    "A1_intra_only": {
        "force_use_fast_intra": True,
        "force_use_slow_inter": False,
        "use_intra_weight": True,
        "use_inter_weight": False,
    },
    "A1a_intra_neural_only": {
        "force_use_fast_intra": True,
        "force_use_slow_inter": False,
        "use_intra_weight": False,
        "use_inter_weight": False,
    },
    "A1b_intra_w_only": {
        "force_use_fast_intra": False,
        "force_use_slow_inter": False,
        "use_intra_weight": True,
        "use_inter_weight": False,
    },
    "A2_inter_only": {
        "force_use_fast_intra": False,
        "force_use_slow_inter": True,
        "use_intra_weight": False,
        "use_inter_weight": True,
    },
    "A4_neural_only_fixed_w": {
        "force_use_fast_intra": True,
        "force_use_slow_inter": True,
        "use_intra_weight": False,
        "use_inter_weight": False,
    },
    "A5_fusion_w_only_frozen_net": {
        "force_use_fast_intra": False,
        "force_use_slow_inter": False,
        "use_intra_weight": True,
        "use_inter_weight": True,
    },
    "A3_full_dual": {
        "force_use_fast_intra": True,
        "force_use_slow_inter": True,
        "use_intra_weight": True,
        "use_inter_weight": True,
    },
}


def _run_fusion_stream(
    tree_foundation: Any,
    tree_cfg_raw: dict[str, Any],
    tt_bundle: PhysTTSourceBundle,
    tt_cfg: PhysTTSotaConfig,
    shot_ids: Sequence[int],
    *,
    stream_name: str,
    weight_tt: float = 0.35,
    adaptive_weight: bool = False,
    w_tt_init: float | None = None,
    weight_mode: str | None = None,
    force_use_fast_intra: bool | None = None,
    force_use_slow_inter: bool | None = None,
    use_intra_weight: bool | None = None,
    use_inter_weight: bool | None = None,
    ablation_cell: str | None = None,
    hedge_overrides: dict[str, Any] | None = None,
    use_source_scale_align: bool = True,
    target_device: str = "EAST",
    deadline_ms: float = 30.0,
    audit_meta: dict[int, dict[str, Any]] | None = None,
    cache: PhysicsFeatureCache | None = None,
    ledger_stem: Path | None = None,
    progress_every: int = 500,
    signal_overrides: dict[int, ShotSignals] | None = None,
    outcome_overrides: dict[int, ShotOutcome] | None = None,
    return_records: bool = False,
) -> dict[str, Any]:
    """100% strictly step-by-step 5 ms intra-shot AND cross-shot causal Dual-Family Fusion stream.

    At every shot `k`:
      1. Locks pre-shot causal thresholds `(tau_tree, tau_tt, tau_f)` AND fusion weight `w_tt(k)`
         (and running scales `(sigma_tree_k, sigma_tt_k)` for `dual_timescale_intra_inter`)
         using ONLY shots `0..k-1`.
      2. Scores shot `k` step-by-step at 5 ms resolution (`<= t`), with optional 5 ms causal
         `IntraShotWeightModulator` weight `w_tt(k, t)`.
      3. Runs causal `T6_smooth_oof_logit_pid` state machine on `z_f(t)` (plus family T6 trackers).
      4. Seals pre-reveal `issued` receipt (including `w_tt_inter_locked`, `w_tt_intra_*`,
         `w_tt_at_alarm`, `intra_ttt_*`, zero forbidden keys!) BEFORE outcome.
      5. Reveals authoritative ground truth, classifies with exact `Decimal` `> deadline_ms`,
         updates weighter (`CausalOnlineHedgeWeighter` or `DualTimescaleFusionWeighter`),
         and updates all policies & models + strictly OOF recalibration on refit.
    """
    if ablation_cell is not None:
        if ablation_cell not in FUSION_V7_ABLATION_CELLS:
            raise ValueError(
                f"Unknown ablation_cell={ablation_cell!r}; expected one of {tuple(FUSION_V7_ABLATION_CELLS)}"
            )
        cell_cfg = FUSION_V7_ABLATION_CELLS[ablation_cell]
        if force_use_fast_intra is None:
            force_use_fast_intra = cell_cfg["force_use_fast_intra"]
        if force_use_slow_inter is None:
            force_use_slow_inter = cell_cfg["force_use_slow_inter"]
        if use_intra_weight is None:
            use_intra_weight = cell_cfg["use_intra_weight"]
        if use_inter_weight is None:
            use_inter_weight = cell_cfg["use_inter_weight"]
        if weight_mode is None:
            weight_mode = "dual_timescale_intra_inter"

    need_v5_65 = int(getattr(getattr(tt_bundle.model, "cfg", None), "n_features", _BASE_N_FEATURES)) == 65
    if cache is not None:
        fcache = cache
    elif need_v5_65:
        fcache = _PhysV5CacheAdapter(enabled=True)
    else:
        fcache = _make_feature_cache(enabled=True)
    target_spec = get_tokamak_spec(target_device)
    if abs(float(target_spec.timely_deadline_ms) - float(deadline_ms)) > 1e-6:
        target_spec = TokamakSpec(**{**target_spec.__dict__, "timely_deadline_ms": float(deadline_ms)})

    if weight_mode is None:
        weight_mode_eff = "causal_online_hedge" if adaptive_weight else "fixed"
    else:
        weight_mode_eff = str(weight_mode)

    if weight_mode_eff == "dual_timescale_intra_inter" or ablation_cell is not None:
        # v7.1 decoupling isolation: keep tree_model.use_fast_intra=False so force_use_fast_intra
        # isolates PhysTT-v7 intra-shot neural TTT + quiet-period adapter without old tree baseline subtraction.
        tree_fast = False
    else:
        tree_fast = (
            bool(tree_cfg_raw.get("use_fast_intra", True))
            if force_use_fast_intra is None
            else bool(force_use_fast_intra)
        )
    tree_slow = (
        bool(tree_cfg_raw.get("use_slow_inter", True))
        if force_use_slow_inter is None
        else bool(force_use_slow_inter)
    )
    tt_fast = bool(tt_cfg.use_fast_intra) if force_use_fast_intra is None else bool(force_use_fast_intra)
    tt_slow = bool(tt_cfg.use_slow_inter) if force_use_slow_inter is None else bool(force_use_slow_inter)

    # Clone fresh Tree (`r6_sota` / `r6b_sota`, n_jobs=12 when CPUs are free!)
    t_ov = dict(tree_cfg_raw.get("transfer_overrides") or {})
    t_ov["use_monotone_constraints"] = bool(tree_cfg_raw.get("use_monotone_constraints", True))
    t_ov["use_east_fls"] = bool(tree_cfg_raw.get("use_east_fls", True))
    t_ov["use_global_interaction"] = bool(tree_cfg_raw.get("use_global_interaction", True))
    t_ov["deadline_ms"] = float(deadline_ms)
    t_ov["n_jobs"] = int(os.environ.get("PHYSTT_TREE_N_JOBS", "12"))
    tree_model = tree_foundation.clone_fresh_for_stream(
        device_spec=target_spec,
        use_jtext_core=bool(tree_cfg_raw.get("use_jtext_core", True)),
        use_fast_intra=tree_fast,
        use_slow_inter=tree_slow,
        use_leaf_calib=bool(tree_cfg_raw.get("use_leaf_calib", True)) and tree_slow,
        use_residual_adapter=bool(tree_cfg_raw.get("use_residual_adapter", True)) and tree_slow,
        use_proto_memory=bool(tree_cfg_raw.get("use_proto_memory", False)),
        use_inter_input_align=bool(tree_cfg_raw.get("use_inter_input_align", False)),
        config_overrides=t_ov,
    )

    # Clone fresh PhysTT (`v3` / `ple` / `v5` / `v6` / `v7` on RTX 3070 CUDA)
    tt_ov = dict(tt_cfg.model_overrides)
    tt_ov["deadline_ms"] = float(deadline_ms)
    if not tt_fast:
        tt_ov["ttt_enabled"] = False
    tt_model = tt_bundle.model.clone_fresh_for_stream(
        device_spec=target_spec,
        use_jtext_core=bool(tt_cfg.use_jtext_core),
        use_fast_intra=tt_fast,
        use_slow_inter=tt_slow,
        use_slow_lora=bool(tt_cfg.use_slow_lora) and tt_slow,
        use_slow_head=bool(tt_cfg.use_slow_head) and tt_slow,
        use_rsi_warm_prior=bool(tt_cfg.use_rsi_warm_prior) and tt_slow,
        config_overrides=tt_ov,
    )

    # Independent strictly causal pre-shot T6 threshold trackers for Tree, PhysTT, and Fused margin
    valid_tcfg_keys = set(ThresholdConfig().serialize().keys())
    tcfg_tr_dict = ThresholdConfig(policy_name="T6_smooth_oof_logit_pid").serialize()
    for k, v in dict(tree_cfg_raw.get("threshold_overrides") or {}).items():
        if k in valid_tcfg_keys:
            tcfg_tr_dict[k] = v
    tcfg_tr_dict["policy_name"] = "T6_smooth_oof_logit_pid"
    tcfg_tr_dict["deadline_ms"] = float(deadline_ms)
    tcfg_tr = ThresholdConfig(**tcfg_tr_dict)

    tcfg_tt = tt_cfg.to_threshold_config()
    tcfg_tt_dict = tcfg_tt.serialize()
    tcfg_tt_dict["policy_name"] = "T6_smooth_oof_logit_pid"
    tcfg_tt_dict["deadline_ms"] = float(deadline_ms)
    tcfg_tt = ThresholdConfig(**tcfg_tt_dict)

    policy_tree = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg_tr,
        source_peaks=tree_model.source_normal_peaks_,
        source_normal_mean=tree_model.source_normal_mean_,
        source_normal_std=tree_model.source_normal_std_,
        device_spec=target_spec,
    )
    policy_tt = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg_tt,
        source_peaks=tt_model.source_normal_peaks_,
        source_normal_mean=tt_model.source_normal_mean_,
        source_normal_std=tt_model.source_normal_std_,
        device_spec=target_spec,
    )

    tau_tr_init = float(policy_tree.get_thresholds(ip_band="unknown").get("tau_warn", 0.0))
    tau_tt_init = float(policy_tt.get_thresholds(ip_band="unknown").get("tau_warn", 0.0))

    dual_weighter: DualTimescaleFusionWeighter | None = None
    weighter: CausalOnlineHedgeWeighter | DualTimescaleFusionWeighter | None = None
    v7_def_hedge = OnlineHedgeConfig.v7_defaults(alpha_target=float(tcfg_tr.alpha_target))
    w_tt_init_eff = (
        float(v7_def_hedge.w_init)
        if (w_tt_init is None and weight_mode_eff == "dual_timescale_intra_inter")
        else (0.35 if w_tt_init is None else float(w_tt_init))
    )
    if weight_mode_eff == "dual_timescale_intra_inter":
        intra_w_eff = True if use_intra_weight is None else bool(use_intra_weight)
        inter_w_eff = True if use_inter_weight is None else bool(use_inter_weight)
        base_h = OnlineHedgeConfig.v7_defaults(
            w_init=w_tt_init_eff,
            alpha_target=float(tcfg_tr.alpha_target),
        ).serialize()
        base_h.update(dict(hedge_overrides or {}))
        base_h["use_intra_weight"] = intra_w_eff
        base_h["use_inter_weight"] = inter_w_eff
        dual_weighter = DualTimescaleFusionWeighter(DualTimescaleWeightConfig.from_dict(base_h))
        weighter = dual_weighter
        w_init_eff = float(dual_weighter.current_weight)
    elif weight_mode_eff == "causal_online_hedge":
        intra_w_eff = False
        inter_w_eff = True
        h_ov = dict(hedge_overrides or {})
        h_ov.setdefault("alpha_target", float(tcfg_tr.alpha_target))
        weighter = CausalOnlineHedgeWeighter(OnlineHedgeConfig(w_init=w_tt_init_eff, **h_ov))
        w_init_eff = float(weighter.current_weight)
    elif weight_mode_eff == "fixed":
        intra_w_eff = False
        inter_w_eff = False
        w_init_eff = float(np.clip(float(weight_tt), 0.0, 1.0))
    else:
        raise ValueError(
            f"Unknown weight_mode={weight_mode_eff!r}; expected 'fixed', 'causal_online_hedge', or 'dual_timescale_intra_inter'"
        )

    fused = DualFamilyPhysTTTreeModel(
        tree_model,
        tt_model,
        weight_tt=w_init_eff,
        use_source_scale_align=use_source_scale_align,
        tau_tree_init=tau_tr_init,
        tau_tt_init=tau_tt_init,
        dual_weighter=dual_weighter,
    )
    init_fps = fused.frozen_fingerprints()

    tcfg = ThresholdConfig(**tcfg_tr_dict)
    policy = make_threshold_policy(
        "T6_smooth_oof_logit_pid",
        tcfg,
        source_peaks=fused.source_normal_peaks_,
        source_normal_mean=fused.source_normal_mean_,
        source_normal_std=fused.source_normal_std_,
        device_spec=target_spec,
    )
    accepts_vg = "vde_gamma" in inspect.signature(policy.score_shot).parameters
    rev_accepts_vg = "vde_gamma" in inspect.signature(policy.reveal_and_update).parameters

    issued_records: list[dict[str, Any]] = []
    scored_records: list[dict[str, Any]] = []
    pred_ms_list: list[float] = []
    jt_shares: list[float] = []
    w_intra_means: list[float] = []
    w_intra_stds: list[float] = []
    w_alarm_vals: list[float] = []
    ttt_params_list: list[int] = []
    ttt_l2_list: list[float] = []
    tree_oof_gaps: list[float] = []
    tt_oof_gaps: list[float] = []
    refits = 0
    hygiene_viol = 0

    def _reveal_policy(
        pol: BaseThresholdPolicy,
        tr_obj: Any,
        scores_arr: np.ndarray,
        ver: int,
        *,
        t_grid_arg: np.ndarray,
        sd_arg: PhysicsShotData,
        out_arg: ShotOutcome,
        rank_arg: int,
        sid_arg: int,
    ) -> None:
        if len(t_grid_arg) > 0 and math.isfinite(tr_obj.peak_margin) and tr_obj.peak_margin > SENTINEL_SCORE + 1.0:
            rkw: dict[str, Any] = {
                "is_disrupt": out_arg.is_disrupt,
                "peak_margin": float(tr_obj.peak_margin),
                "triggered": (tr_obj.alarm_time is not None),
                "ip_band": sd_arg.ip_band,
                "rank": rank_arg,
                "shot_id": sid_arg,
                "times": t_grid_arg if not out_arg.is_disrupt else None,
                "scores": scores_arr if not out_arg.is_disrupt else None,
                "X": sd_arg.X if not out_arg.is_disrupt else None,
                "vde_power": sd_arg.vde_power if not out_arg.is_disrupt else None,
                "coherence": sd_arg.coherence if not out_arg.is_disrupt else None,
                "alarm_idx": tr_obj.alarm_idx,
                "model_version": int(ver),
            }
            if rev_accepts_vg:
                rkw["vde_gamma"] = getattr(sd_arg, "vde_gamma", None) if not out_arg.is_disrupt else None
            pol.reveal_and_update(**rkw)
        else:
            pol.reveal_and_update(
                is_disrupt=True, peak_margin=0.0, triggered=False, ip_band=sd_arg.ip_band, rank=rank_arg
            )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for rank, sid in enumerate([int(s) for s in shot_ids], 1):
        ts = time.perf_counter()
        if signal_overrides is not None and sid in signal_overrides:
            if need_v5_65:
                from phys_sota.physics_theorems import extract_phys65_v5

                sd = extract_phys65_v5(
                    signal_overrides[sid],
                    stride=tt_cfg.stride,
                    source_scales=tt_bundle.source_scales,
                    device_spec=target_spec,
                )
            else:
                sd = _extract_shot_features(
                    signal_overrides[sid],
                    stride=tt_cfg.stride,
                    source_scales=tt_bundle.source_scales,
                    device_spec=target_spec,
                )
        else:
            sd = fcache.extract(
                target_device,
                sid,
                stride=tt_cfg.stride,
                source_scales=tt_bundle.source_scales,
                device_spec=target_spec,
            )
        t_grid = sd.times_grid
        band_lock = sd.ip_band if tcfg.use_regime_bands else "unknown"
        band_lock_tr = sd.ip_band if tcfg_tr.use_regime_bands else "unknown"
        band_lock_tt = sd.ip_band if tcfg_tt.use_regime_bands else "unknown"

        # 1. Lock ALL pre-shot causal thresholds AND fusion weight w_tt(k) (and scales) BEFORE scoring shot `k`
        #    (uses ONLY revealed outcomes from shots 0..k-1)
        if dual_weighter is not None:
            w_tt_k, sigma_tr_k, sigma_tt_k = dual_weighter.lock_with_scales(rank)
            fused.set_weight_tt(w_tt_k)
        elif weighter is not None:
            w_tt_k = float(weighter.lock(rank))
            sigma_tr_k, sigma_tt_k = 1.0, 1.0
            fused.set_weight_tt(w_tt_k)
        else:
            w_tt_k = float(fused.w_tt)
            sigma_tr_k, sigma_tt_k = 1.0, 1.0
        w_tree_k = 1.0 - w_tt_k

        lock_tr = policy_tree.lock(rank, ip_band=band_lock_tr)
        tau_watch_tr = float(lock_tr.get("tau_watch", 0.0))
        tau_tr = float(lock_tr.get("tau_warn", lock_tr.get("line", 0.0)))

        lock_tt = policy_tt.lock(rank, ip_band=band_lock_tt)
        tau_watch_tt = float(lock_tt.get("tau_watch", 0.0))
        tau_tt = float(lock_tt.get("tau_warn", lock_tt.get("line", 0.0)))

        lock_info = policy.lock(rank, ip_band=band_lock)
        tau_watch = float(lock_info.get("tau_watch", 0.0))
        tau_warn = float(lock_info.get("tau_warn", lock_info.get("line", 0.0)))

        # 2. Step-by-step 5 ms strictly causal waveform scoring
        pb = fused.score_shot(
            sd,
            ip_band=band_lock,
            tau_watch=tau_watch,
            tau_tree=tau_tr,
            tau_tt=tau_tt,
            tau_watch_tree=tau_watch_tr,
            tau_watch_tt=tau_watch_tt,
            weight_tt=(None if dual_weighter is not None else w_tt_k),
            rank=rank,
        )
        if not (pb["started_neutral"] and pb["reset_at_end"]):
            hygiene_viol += 1

        skw: dict[str, Any] = {
            "vde_power": sd.vde_power,
            "coherence": sd.coherence,
            "ip_band": band_lock,
            "start_time": float(t_grid[0]) if len(t_grid) > 0 else None,
        }
        if accepts_vg:
            skw["vde_gamma"] = getattr(sd, "vde_gamma", None)
        tres = policy.score_shot(pb["total_logit"], t_grid, **skw)
        diag = dict(policy.last_diagnostics)
        margin_series = np.asarray(policy.last_margin_series, dtype=np.float64)

        skw_tr = {**skw, "ip_band": band_lock_tr}
        skw_tt = {**skw, "ip_band": band_lock_tt}
        tres_tr = policy_tree.score_shot(pb["tree_logit"], t_grid, **skw_tr)
        margin_series_tr = np.asarray(policy_tree.last_margin_series, dtype=np.float64)
        tres_tt = policy_tt.score_shot(pb["tt_logit"], t_grid, **skw_tt)
        margin_series_tt = np.asarray(policy_tt.last_margin_series, dtype=np.float64)

        pred_ms = (time.perf_counter() - ts) * 1000.0
        pred_ms_list.append(pred_ms)
        if len(t_grid) > 0:
            jt_shares.append(float(pb["jtext_contribution_share"]))

        w_trace = np.asarray(pb.get("w_tt_trace", np.empty(0, dtype=np.float64)), dtype=np.float64)
        if tres.alarm_idx is not None and 0 <= int(tres.alarm_idx) < len(w_trace):
            w_tt_at_alarm: float | None = float(w_trace[int(tres.alarm_idx)])
        else:
            w_tt_at_alarm = None

        w_inter_locked_val = float(pb.get("w_tt_inter_locked", w_tt_k))
        w_intra_mean_val = float(pb.get("w_tt_intra_mean", w_tt_k))
        w_intra_min_val = float(pb.get("w_tt_intra_min", w_tt_k))
        w_intra_max_val = float(pb.get("w_tt_intra_max", w_tt_k))
        w_intra_std_val = float(pb.get("w_tt_intra_std", 0.0))
        ttt_n_params = int(pb.get("intra_ttt_n_params_updated", 0))
        ttt_n_steps = int(pb.get("intra_ttt_n_steps", 0))
        ttt_delta_l2 = float(pb.get("intra_ttt_delta_l2_norm", 0.0))

        if len(t_grid) > 0:
            w_intra_means.append(w_intra_mean_val)
            w_intra_stds.append(w_intra_std_val)
            if w_tt_at_alarm is not None:
                w_alarm_vals.append(w_tt_at_alarm)
            ttt_params_list.append(ttt_n_params)
            ttt_l2_list.append(ttt_delta_l2)

        # 3. Seal pre-reveal receipt BEFORE read_outcome (strictly zero forbidden keys!)
        sc_hash = sha256(np.asarray(pb["total_logit"], dtype=np.float64).tobytes()).hexdigest()[:16]
        iss = {
            "rank": int(rank),
            "shot": int(sid),
            "is_warmup": False,
            "alarm_time": None if tres.alarm_time is None else float(tres.alarm_time),
            "alarm_idx": None if tres.alarm_idx is None else int(tres.alarm_idx),
            "threshold": float(tau_warn) if math.isfinite(tau_warn) else None,
            "tau_tree": float(tau_tr) if math.isfinite(tau_tr) else None,
            "tau_tt": float(tau_tt) if math.isfinite(tau_tt) else None,
            "w_tt_locked": float(w_tt_k),
            "w_tree_locked": float(w_tree_k),
            "w_tt_inter_locked": w_inter_locked_val,
            "w_tt_intra_mean": w_intra_mean_val,
            "w_tt_intra_min": w_intra_min_val,
            "w_tt_intra_max": w_intra_max_val,
            "w_tt_intra_std": w_intra_std_val,
            "w_tt_at_alarm": w_tt_at_alarm,
            "sigma_tree_locked": float(pb.get("sigma_tree_locked", sigma_tr_k)),
            "sigma_tt_locked": float(pb.get("sigma_tt_locked", sigma_tt_k)),
            "intra_ttt_n_params_updated": ttt_n_params,
            "intra_ttt_n_steps": ttt_n_steps,
            "intra_ttt_delta_l2_norm": ttt_delta_l2,
            "weight_mode": weight_mode_eff,
            "shot_peak": float(tres.peak_margin) if math.isfinite(tres.peak_margin) else SENTINEL_SCORE,
            "trigger_branch": str(diag.get("trigger_branch", "none")),
            "fusion_mode": "stepwise_5ms_causal_margin_waveform",
            "jtext_contribution_share": round(float(pb["jtext_contribution_share"]), 4),
            "model_version": int(fused.version),
            "scores_sha256": sc_hash,
            "predict_ms": float(pred_ms),
        }
        _assert_no_forbidden_issued_keys(iss, context=f"fusion:{stream_name}:shot={sid}")

        # 4. Reveal ground truth (strictly AFTER pre-reveal receipt is sealed!)
        if outcome_overrides is not None and sid in outcome_overrides:
            out = outcome_overrides[sid]
        else:
            out = read_outcome(target_device, sid)
        down_time = out.down_time if out.is_disrupt else None
        kind, lead_ms = classify_alarm(tres.alarm_time, down_time, deadline_ms=deadline_ms, near_upper_ms=3000.0)

        ewma_ms = (
            float(tcfg.t6_ewma_tau_ms)
            if tcfg.policy_name == "T6_smooth_oof_logit_pid"
            else float(tcfg.ewma_tau_ms)
        )
        ewma_tr_ms = (
            float(tcfg_tr.t6_ewma_tau_ms)
            if tcfg_tr.policy_name == "T6_smooth_oof_logit_pid"
            else float(tcfg_tr.ewma_tau_ms)
        )
        ewma_tt_ms = (
            float(tcfg_tt.t6_ewma_tau_ms)
            if tcfg_tt.policy_name == "T6_smooth_oof_logit_pid"
            else float(tcfg_tt.ewma_tau_ms)
        )
        if len(t_grid) > 0:
            elig = eligible_mask(t_grid, down_time, deadline_ms=deadline_ms)
            if np.any(elig):
                q_s = causal_ewma_1d(t_grid, pb["total_logit"], ewma_ms)
                env2 = _two_step_envelope(q_s)
                timely_peak = float(np.max(env2[elig]))
                margin_peak = (
                    float(np.max(margin_series[elig]))
                    if len(margin_series) == len(t_grid)
                    else float(timely_peak - tau_warn)
                )
            else:
                timely_peak = SENTINEL_SCORE
                margin_peak = SENTINEL_SCORE
        else:
            timely_peak = SENTINEL_SCORE
            margin_peak = SENTINEL_SCORE

        # 4b. Post-reveal strictly causal Hedge weight update for Shot k+1 (if adaptive_weight=True)
        w_tt_next = w_tt_k
        if weighter is not None:
            m_tr_k = compute_family_timely_margin(
                t_grid,
                pb["tree_logit"],
                tau_tr,
                is_disrupt=out.is_disrupt,
                down_time=down_time,
                deadline_ms=deadline_ms,
                ewma_tau_ms=ewma_tr_ms,
                margin_series=margin_series_tr,
            )
            m_tt_k = compute_family_timely_margin(
                t_grid,
                pb["tt_logit"],
                tau_tt,
                is_disrupt=out.is_disrupt,
                down_time=down_time,
                deadline_ms=deadline_ms,
                ewma_tau_ms=ewma_tt_ms,
                margin_series=margin_series_tt,
            )
            weighter.reveal_and_update(
                m_tree=m_tr_k,
                m_tt=m_tt_k,
                is_disrupt=out.is_disrupt,
                rank=rank,
                shot_id=sid,
            )
            w_tt_next = float(weighter.current_weight)
            fused.set_weight_tt(w_tt_next)

        # 5. Post-reveal updates (all 3 policies + BOTH models + strictly OOF recalibration)
        _reveal_policy(
            policy_tree,
            tres_tr,
            pb["tree_logit"],
            int(fused.tree.version),
            t_grid_arg=t_grid,
            sd_arg=_to_phys51_shot_data(sd),
            out_arg=out,
            rank_arg=rank,
            sid_arg=sid,
        )
        _reveal_policy(
            policy_tt,
            tres_tt,
            pb["tt_logit"],
            int(fused.tt.version),
            t_grid_arg=t_grid,
            sd_arg=sd,
            out_arg=out,
            rank_arg=rank,
            sid_arg=sid,
        )
        _reveal_policy(
            policy,
            tres,
            pb["total_logit"],
            int(fused.version),
            t_grid_arg=t_grid,
            sd_arg=sd,
            out_arg=out,
            rank_arg=rank,
            sid_arg=sid,
        )

        era_str = get_east_era(sid) if target_device == "EAST" else target_device
        refit_happened = False
        recal_n = 0
        if len(t_grid) > 0:
            upd = fused.reveal_and_update(
                sd,
                is_disrupt=out.is_disrupt,
                down_time=down_time,
                pred_bundle=pb,
                outcome_kind=kind,
                alarm_idx=tres.alarm_idx,
                shot_id=sid,
                rank=rank,
                ip_band=sd.ip_band,
                era=era_str,
            )
            if upd["tree_refit"]:
                policy_tree.recalibrate(fused.tree.make_oof_scorer(), int(fused.tree.version))
                if upd.get("tree_gap") is not None and math.isfinite(float(upd["tree_gap"])):
                    tree_oof_gaps.append(float(upd["tree_gap"]))
            if upd["tt_refit"]:
                policy_tt.recalibrate(fused.tt.make_oof_scorer(), int(fused.tt.version))
                if upd.get("tt_gap") is not None and math.isfinite(float(upd["tt_gap"])):
                    tt_oof_gaps.append(float(upd["tt_gap"]))
            refit_happened = bool(upd["refit_happened"])
            if refit_happened:
                refits += 1
                tau_tr_rec = float(policy_tree.get_thresholds(ip_band="unknown").get("tau_warn", tau_tr))
                tau_tt_rec = float(policy_tt.get_thresholds(ip_band="unknown").get("tau_warn", tau_tt))
                s_tr_rec, s_tt_rec = (
                    dual_weighter.current_scales if dual_weighter is not None else (1.0, 1.0)
                )
                recal_n = int(
                    policy.recalibrate(
                        fused.make_oof_scorer(
                            tau_tree=tau_tr_rec,
                            tau_tt=tau_tt_rec,
                            weight_tt=w_tt_next,
                            sigma_tree=s_tr_rec,
                            sigma_tt=s_tt_rec,
                        ),
                        int(upd["version"]),
                    )
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        sco = {
            "rank": int(rank),
            "shot": int(sid),
            "is_warmup": False,
            "is_disrupt": bool(out.is_disrupt),
            "down_time": None if down_time is None else float(down_time),
            "adv_time_ms": None if out.adv_time_ms is None else float(out.adv_time_ms),
            "alarm_time": None if tres.alarm_time is None else float(tres.alarm_time),
            "threshold": float(tau_warn) if math.isfinite(tau_warn) else None,
            "tau_tree": float(tau_tr) if math.isfinite(tau_tr) else None,
            "tau_tt": float(tau_tt) if math.isfinite(tau_tt) else None,
            "w_tt_locked": float(w_tt_k),
            "w_tree_locked": float(w_tree_k),
            "w_tt_next": float(w_tt_next),
            "w_tt_inter_locked": w_inter_locked_val,
            "w_tt_intra_mean": w_intra_mean_val,
            "w_tt_intra_min": w_intra_min_val,
            "w_tt_intra_max": w_intra_max_val,
            "w_tt_intra_std": w_intra_std_val,
            "w_tt_at_alarm": w_tt_at_alarm,
            "sigma_tree_locked": float(pb.get("sigma_tree_locked", sigma_tr_k)),
            "sigma_tt_locked": float(pb.get("sigma_tt_locked", sigma_tt_k)),
            "intra_ttt_n_params_updated": ttt_n_params,
            "intra_ttt_n_steps": ttt_n_steps,
            "intra_ttt_delta_l2_norm": ttt_delta_l2,
            "weight_mode": weight_mode_eff,
            "outcome_kind": str(kind),
            "lead_ms": None if lead_ms is None else float(lead_ms),
            "timely_peak": float(timely_peak),
            "margin_peak": float(margin_peak),
            "trigger_branch": str(diag.get("trigger_branch", "none")),
            "jtext_contribution_share": round(float(pb["jtext_contribution_share"]), 4),
            "ip_band_causal": str(sd.ip_band),
            "era": era_str,
            "model_version": int(fused.version),
            "refit_happened": bool(refit_happened),
            "recal_n": int(recal_n),
            "predict_ms": float(pred_ms),
        }
        issued_records.append(iss)
        scored_records.append(sco)

        if progress_every > 0 and (rank % progress_every == 0 or rank == len(shot_ids)):
            w_tag = f"w_tt(k)={w_tt_k:.3f}" if weighter is not None else f"w_tt={w_tt_k:.2f}"
            print(
                f"  [Fusion {w_tag} {stream_name}] {rank}/{len(shot_ids)} "
                f"({time.perf_counter() - t0:.1f}s) ver={fused.version} refits={refits}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    fin_fps = fused.frozen_fingerprints()
    if fin_fps != init_fps:
        raise AssertionError(f"Frozen backbone mutated during Dual-Family Fusion! {fin_fps} != {init_fps}")

    if audit_meta is None and target_device == "EAST":
        audit_meta = build_east_audit_table()
    metrics = evaluate_stream_sota(
        scored_records, deadline_ms=deadline_ms, near_upper_ms=3000.0, audit_meta=audit_meta, rolling_window=100
    )
    metrics["early_slices"] = _compute_slice_metrics(scored_records, deadline_ms=deadline_ms)
    metrics["deployment_curve"] = _compute_deployment_buckets(scored_records, deadline_ms=deadline_ms)
    if len(scored_records) >= 1000:
        metrics["fine_chronological_curve"] = _compute_fine_chronological_curve(
            scored_records, deadline_ms=deadline_ms
        )

    linfo = None
    if ledger_stem is not None:
        linfo = write_sealed_ledger(ledger_stem, issued_records, scored_records)
        verify_sealed_ledger(Path(linfo["issued_path"]), Path(linfo["scored_path"]))

    w_summary = weighter.summary() if weighter is not None else None
    w_eff_mean = float(np.mean(w_intra_means)) if w_intra_means else (
        float(w_summary["w_mean"]) if w_summary is not None else float(w_init_eff)
    )
    rt = {
        "fusion_mode": "stepwise_5ms_causal_margin_waveform",
        "weight_mode": weight_mode_eff,
        "ablation_cell": ablation_cell,
        "force_use_fast_intra": force_use_fast_intra,
        "force_use_slow_inter": force_use_slow_inter,
        "use_intra_weight": intra_w_eff,
        "use_inter_weight": inter_w_eff,
        "adaptive_weight": bool(weighter is not None),
        "w_tt_init": float(w_tt_init_eff) if weighter is not None else float(w_init_eff),
        "tree_use_fast_intra": bool(tree_fast),
        "intra_shot_strictly_causal": True,
        "cross_shot_strictly_causal": True,
        "weight_tt": w_eff_mean,
        "weight_tree": float(1.0 - w_eff_mean),
        "w_tt_inter_mean": float(w_summary["w_mean"]) if w_summary is not None else float(w_init_eff),
        "w_tt_intra_mean_across_shots": float(np.mean(w_intra_means)) if w_intra_means else float(w_init_eff),
        "w_tt_intra_std_mean": float(np.mean(w_intra_stds)) if w_intra_stds else 0.0,
        "w_tt_at_alarm_mean": float(np.mean(w_alarm_vals)) if w_alarm_vals else None,
        "intra_ttt_n_params_updated_max": int(max(ttt_params_list)) if ttt_params_list else 0,
        "intra_ttt_n_params_updated_mean": float(np.mean(ttt_params_list)) if ttt_params_list else 0.0,
        "intra_ttt_delta_l2_norm_mean": float(np.mean(ttt_l2_list)) if ttt_l2_list else 0.0,
        "intra_ttt_delta_l2_norm_max": float(max(ttt_l2_list)) if ttt_l2_list else 0.0,
        "a_tt": float(fused.a_tt),
        "b_tt": float(fused.b_tt),
        "n_eval_shots": len(shot_ids),
        "elapsed_sec": float(elapsed),
        "mean_predict_ms": float(np.mean(pred_ms_list)) if pred_ms_list else 0.0,
        "cuda_vram_peak_mb": _vram_peak_mb(),
        "n_refits": int(refits),
        "mean_tree_oof_gap": float(np.mean(tree_oof_gaps)) if tree_oof_gaps else None,
        "mean_tt_oof_gap": float(np.mean(tt_oof_gaps)) if tt_oof_gaps else None,
        "fast_hygiene_violations": int(hygiene_viol),
        "both_frozen_immutable": True,
        "mean_jtext_contribution_share": float(np.mean(jt_shares)) if jt_shares else None,
        "param_count": int(fused.param_count),
    }
    if w_summary is not None:
        rt["adaptive_weight_summary"] = w_summary
    _clear_cuda()
    out_dict: dict[str, Any] = {"metrics": metrics, "runtime": rt, "ledger": linfo}
    if return_records:
        out_dict["issued_records"] = issued_records
        out_dict["scored_records"] = scored_records
    return out_dict


def _load_or_build_reverse_fusion_foundations(
    tt_cfg: PhysTTSotaConfig,
    tree_cfg_raw: dict[str, Any],
    *,
    tree_partner: str,
    cache: PhysicsFeatureCache,
    splits_east: dict[str, list[int]],
    allow_train_tt: bool = False,
) -> tuple[PhysTTSourceBundle, Any]:
    """Load (or train & cache) frozen EAST source foundations for reverse `EAST -> J-TEXT` fusion."""
    import phys_sota.physics_features as pf
    from phys_sota.transfer_model import (
        TransferConfig,
        TrueTransferFastSlowModel,
        build_true_transfer_model,
    )

    east_tv_all = [s for s in splits_east["tv_test_2406"] if s not in set(splits_east["S4_test723_cold"])]
    east_src_train = east_tv_all[:1100]
    east_src_val = east_tv_all[1100:1300]
    east_spec = get_tokamak_spec("EAST")
    east_scales = cache.get_or_fit_source_scales(east_src_train, source_device="EAST", device_spec=east_spec)

    east_tt_ckpt = CKPT_TT_DIR / f"{tt_cfg.source_tag}_east_reverse_foundation.pt"
    if east_tt_ckpt.exists():
        east_tt_model = PhysTTFastSlowModel.load(east_tt_ckpt, device_spec=east_spec)
    elif allow_train_tt:
        tr_pairs = [
            (cache.extract("EAST", s, source_scales=east_scales, device_spec=east_spec), read_outcome("EAST", s))
            for s in east_src_train
        ]
        va_pairs = [
            (cache.extract("EAST", s, source_scales=east_scales, device_spec=east_spec), read_outcome("EAST", s))
            for s in east_src_val
        ]
        valid_k = set(PhysTTConfig().serialize().keys())
        ov = {k: v for k, v in tt_cfg.model_overrides.items() if k in valid_k}
        ov["jtext_normal_rampdown_excl_ms"] = 0.0
        east_tt_model = build_phystt_model(config=PhysTTConfig(**ov), device_spec=east_spec)
        t0 = time.perf_counter()
        east_tt_model.fit_source(tr_pairs, val_shots=va_pairs, source_spec=east_spec)
        east_tt_ckpt.parent.mkdir(parents=True, exist_ok=True)
        east_tt_model.save(east_tt_ckpt)
        print(
            f"  Trained frozen EAST reverse PhysTT in {time.perf_counter() - t0:.1f}s -> {east_tt_ckpt}",
            flush=True,
        )
        del tr_pairs, va_pairs
        _clear_cuda()
    else:
        raise FileNotFoundError(f"Run --stage gen_proofs first to create {east_tt_ckpt}")

    east_tt_bundle = PhysTTSourceBundle(
        tag="east_reverse_tt", source_scales=east_scales, model=east_tt_model, source_summary={}
    )

    east_tree_ckpt = CKPT_TT_DIR / f"{tt_cfg.source_tag}_east_reverse_{tree_partner}_tree.joblib"
    if east_tree_ckpt.exists():
        east_tree_model = TrueTransferFastSlowModel.load(east_tree_ckpt)
    else:
        tr_pairs = [
            (_to_phys51_shot_data(cache.extract("EAST", s, source_scales=east_scales, device_spec=east_spec)), read_outcome("EAST", s))
            for s in east_src_train
        ]
        va_pairs = [
            (_to_phys51_shot_data(cache.extract("EAST", s, source_scales=east_scales, device_spec=east_spec)), read_outcome("EAST", s))
            for s in east_src_val
        ]
        valid_tc = set(TransferConfig().serialize().keys())
        ov_tr = {k: v for k, v in (tree_cfg_raw.get("transfer_overrides") or {}).items() if k in valid_tc}
        ov_tr["use_monotone_constraints"] = bool(tree_cfg_raw.get("use_monotone_constraints", True))
        ov_tr["use_global_interaction"] = bool(tree_cfg_raw.get("use_global_interaction", True))
        ov_tr["jtext_normal_rampdown_excl_ms"] = 0.0
        ov_tr["n_jobs"] = int(os.environ.get("PHYSTT_TREE_N_JOBS", "12"))
        mc = getattr(pf, "MONOTONE_CONSTRAINTS", None)
        east_tree_model = build_true_transfer_model(
            config=TransferConfig(**ov_tr),
            pathway_slices=PATHWAY_SLICES,
            monotone_constraints=(None if mc is None else tuple(int(x) for x in mc)),
            device_spec=east_spec,
        )
        east_tree_model.fit_source(tr_pairs, val_shots=va_pairs, source_spec=east_spec)
        east_tree_ckpt.parent.mkdir(parents=True, exist_ok=True)
        east_tree_model.save(east_tree_ckpt)
        del tr_pairs, va_pairs
        _clear_cuda()

    return east_tt_bundle, east_tree_model


def stage_fusion(
    config_path: Path,
    *,
    round_name: str = "phystt_sota",
    tree_partner: str = "r6",
    weight_tt: float | None = None,
    adaptive_weight: bool = False,
    w_tt_init: float = 0.35,
    only_streams: set[str] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Step D: Strictly Causal Heterogeneous Dual-Family Fusion (`PhysTT-FastSlow + PhysTree r6_sota/r6b_sota`).

    When `adaptive_weight=True`, uses Zero-Target-Tuning `CausalOnlineHedgeWeighter` starting from
    prior `w_tt_init` (skipping ALL `dev421` weight tuning!) and locking `w_tt(k)` pre-reveal.
    """
    from phys_sota.transfer_model import TrueTransferFastSlowModel

    w_suffix = ""
    if adaptive_weight:
        w_suffix = "_adaptive" if abs(float(w_tt_init) - 0.35) < 1e-6 else f"_adaptive_w{round(float(w_tt_init) * 100)}"

    if tree_partner == "r6b":
        tree_dir = _THIS_DIR / "results_r6b"
        tree_cfg_path = tree_dir / "locked_config_r6b.json"
        tree_ckpt_path = tree_dir / "checkpoints" / "r6_v1_jtext_transfer_foundation.joblib"
        fus_tag = f"fusion_r6b_{round_name}{w_suffix}"
        out_json = RESULTS_TT_DIR / f"fusion_results_r6b_{round_name}{w_suffix}.json"
    else:
        tree_cfg_path = R6_LOCKED_CFG_JSON
        tree_ckpt_path = R6_CKPT_PATH
        fus_tag = f"fusion_{round_name}{w_suffix}"
        out_json = RESULTS_TT_DIR / f"fusion_results_{round_name}{w_suffix}.json"

    if not tree_ckpt_path.exists() or not tree_cfg_path.exists():
        raise FileNotFoundError(
            f"{tree_partner} checkpoint/config not found at {tree_ckpt_path} / {tree_cfg_path}"
        )

    raw_tt_cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    tt_cfg = config_from_dict(raw_tt_cfg)
    tree_cfg_raw = json.loads(tree_cfg_path.read_text(encoding="utf-8"))

    cache = _make_feature_cache(enabled=True)
    tt_bundle = build_or_load_phystt_source(
        CKPT_TT_DIR, tag=tt_cfg.source_tag, model_overrides=tt_cfg.model_overrides, cache=cache
    )
    tree_foundation = TrueTransferFastSlowModel.load(tree_ckpt_path)
    splits_east = load_east_splits()
    splits_jt = load_jtext_splits()
    audit_meta = build_east_audit_table()
    ledger_dir = RESULTS_TT_DIR / f"ledgers_{fus_tag}"
    ledger_dir.mkdir(parents=True, exist_ok=True)

    mode_hdr = (
        f"Adaptive Causal Hedge w_tt(k) (w_init={w_tt_init:.2f}, ZERO target tuning!)"
        if adaptive_weight
        else f"Fixed Weight (tree_partner={tree_partner}_sota)"
    )
    print(f"\n=== Stage D: Strictly Causal Heterogeneous Dual-Family Fusion [{mode_hdr}] ===", flush=True)

    # 1. Weight selection: ZERO dev421 sweep when adaptive_weight=True; else preserve dev421 sweep
    dev_sweep: dict[str, Any] = {}
    if adaptive_weight:
        chosen_w = float(w_tt_init)
        print(
            f"  --> Zero-Target-Tuning Adaptive Hedge enabled: w_init={chosen_w:.2f} (0 dev421 tuning shots!)",
            flush=True,
        )
    elif weight_tt is None:
        best_w = 0.14
        best_util = -1.0
        for w_cand in (0.08, 0.14, 0.22, 0.30):
            r = _run_fusion_stream(
                tree_foundation,
                tree_cfg_raw,
                tt_bundle,
                tt_cfg,
                splits_east["dev421"],
                stream_name=f"dev421_w{round(w_cand * 100)}",
                weight_tt=w_cand,
                audit_meta=audit_meta,
                cache=cache,
                progress_every=0,
            )
            m = r["metrics"]
            util = 0.50 * (m.get("timely_auroc") or 0.0) + 0.35 * (m.get("pauc10_shen") or 0.0) + 0.15 * (
                m.get("operational_tpr") or 0.0
            )
            print("  " + compact_line(f"dev421 Fusion w_tt={w_cand:.2f}", m, r["runtime"]) + f" | U={util:.4f}", flush=True)
            dev_sweep[f"w_{w_cand:.2f}"] = {"metrics": m, "runtime": r["runtime"], "utility": util}
            if util > best_util:
                best_util = util
                best_w = w_cand
        chosen_w = best_w
        print(f"  --> Locked Fusion Weight on dev421: w_tt={chosen_w:.2f} (w_tree={1.0 - chosen_w:.2f})", flush=True)
    else:
        chosen_w = float(weight_tt)

    # 2. Evaluate LOCKED Dual-Family Fusion on all 6 headline streams
    fusion_streams: dict[str, Any] = {}
    for sname in ("dev421", "balanced360", "S4_test723_cold", "S1_unseen2172", "S2_ext2593", "S3_all2953"):
        if only_streams is not None and sname not in only_streams:
            continue
        sids = splits_east[sname]
        iss_p = ledger_dir / f"{sname}_issued.jsonl.gz"
        sco_p = ledger_dir / f"{sname}_scored.jsonl.gz"
        rt_p = ledger_dir / f"{sname}_runtime.json"
        if resume and iss_p.exists() and sco_p.exists() and rt_p.exists():
            verify_sealed_ledger(iss_p, sco_p)
            recs = _read_gz_jsonl(sco_p)
            if len(recs) == len(sids):
                m = evaluate_stream_sota(recs, deadline_ms=30.0, audit_meta=audit_meta, rolling_window=100)
                m["early_slices"] = _compute_slice_metrics(recs, deadline_ms=30.0)
                m["deployment_curve"] = _compute_deployment_buckets(recs, deadline_ms=30.0)
                if len(recs) >= 1000:
                    m["fine_chronological_curve"] = _compute_fine_chronological_curve(recs, deadline_ms=30.0)
                rt = json.loads(rt_p.read_text(encoding="utf-8"))
                fusion_streams[sname] = {
                    "metrics": m,
                    "runtime": rt,
                    "ledger": {
                        "issued_path": str(iss_p),
                        "scored_path": str(sco_p),
                        "issued_sha256": sha256(iss_p.read_bytes()).hexdigest(),
                        "scored_sha256": sha256(sco_p.read_bytes()).hexdigest(),
                        "n_records": len(recs),
                    },
                }
                print("  [RESUMED] " + compact_line(f"Fusion {sname}", m, rt), flush=True)
                continue

        r = _run_fusion_stream(
            tree_foundation,
            tree_cfg_raw,
            tt_bundle,
            tt_cfg,
            sids,
            stream_name=sname,
            weight_tt=chosen_w,
            adaptive_weight=adaptive_weight,
            w_tt_init=w_tt_init,
            audit_meta=audit_meta,
            cache=cache,
            ledger_stem=ledger_dir / sname,
            progress_every=500 if len(sids) >= 1000 else 0,
        )
        save_json(rt_p, r["runtime"])
        fusion_streams[sname] = r
        print("  " + compact_line(f"Fusion {sname}", r["metrics"], r["runtime"]), flush=True)
        print_subgroup_brief(r["metrics"])

    # 3. Bidirectional Reverse Fusion (`EAST -> J-TEXT TEST220`, >10ms & >30ms, ZERO retuning!)
    rev_fusion: dict[str, Any] = {}
    run_rev = only_streams is None or any(k in only_streams for k in ("reverse", "reverse_gt10ms", "reverse_gt30ms"))
    if run_rev:
        print("\n--- Dual-Family Reverse Fusion (`EAST -> J-TEXT TEST220`, >10ms & >30ms) ---", flush=True)
        east_tt_bundle, east_tree_model = _load_or_build_reverse_fusion_foundations(
            tt_cfg,
            tree_cfg_raw,
            tree_partner=tree_partner,
            cache=cache,
            splits_east=splits_east,
            allow_train_tt=False,
        )

        for dl_ms in (10.0, 30.0):
            rev_key = f"reverse_gt{int(dl_ms)}ms"
            if only_streams is not None and "reverse" not in only_streams and rev_key not in only_streams:
                continue
            rev_stem = ledger_dir / f"reverse_EAST_to_JTEXT_gt{int(dl_ms)}ms"
            rev_iss = ledger_dir / f"reverse_EAST_to_JTEXT_gt{int(dl_ms)}ms_issued.jsonl.gz"
            rev_sco = ledger_dir / f"reverse_EAST_to_JTEXT_gt{int(dl_ms)}ms_scored.jsonl.gz"
            rev_rt = ledger_dir / f"reverse_EAST_to_JTEXT_gt{int(dl_ms)}ms_runtime.json"
            if resume and rev_iss.exists() and rev_sco.exists() and rev_rt.exists():
                verify_sealed_ledger(rev_iss, rev_sco)
                recs = _read_gz_jsonl(rev_sco)
                if len(recs) == len(splits_jt["test"]):
                    m = evaluate_stream_sota(recs, deadline_ms=dl_ms, audit_meta=None, rolling_window=100)
                    rt = json.loads(rev_rt.read_text(encoding="utf-8"))
                    rev_fusion[f"gt{int(dl_ms)}ms"] = {
                        "metrics": m,
                        "runtime": rt,
                        "ledger": {
                            "issued_path": str(rev_iss),
                            "scored_path": str(rev_sco),
                            "issued_sha256": sha256(rev_iss.read_bytes()).hexdigest(),
                            "scored_sha256": sha256(rev_sco.read_bytes()).hexdigest(),
                            "n_records": len(recs),
                        },
                    }
                    print("  [RESUMED] " + compact_line(f"Fusion EAST->JT (>{int(dl_ms)}ms)", m, rt), flush=True)
                    continue
            r = _run_fusion_stream(
                east_tree_model,
                tree_cfg_raw,
                east_tt_bundle,
                tt_cfg,
                splits_jt["test"],
                stream_name=rev_key,
                weight_tt=chosen_w,
                adaptive_weight=adaptive_weight,
                w_tt_init=w_tt_init,
                target_device="J-TEXT",
                deadline_ms=dl_ms,
                audit_meta=None,
                cache=cache,
                ledger_stem=rev_stem,
                progress_every=0,
            )
            save_json(rev_rt, r["runtime"])
            print("  " + compact_line(f"Fusion EAST->JT (>{int(dl_ms)}ms)", r["metrics"], r["runtime"]), flush=True)
            rev_fusion[f"gt{int(dl_ms)}ms"] = r

    if only_streams is not None:
        print(
            f"Shard complete for stage_fusion ({sorted(only_streams)}); skipping full JSON write.",
            flush=True,
        )
        return {"shard_only": sorted(only_streams), "streams": fusion_streams, "reverse": rev_fusion}

    scorecard = check_sota_bar(fusion_streams)
    print(f"\n=== Dual-Family Fusion Scorecard: {scorecard['n_passed']}/{scorecard['n_total']} PASSED ===", flush=True)
    for k, chk in scorecard["checks"].items():
        mark = "PASS" if chk["passed"] else "MISS"
        val_s = "n/a" if chk["value"] is None else f"{chk['value']:.4f}"
        print(f"  [{mark}] {k:34s}: {val_s} ({chk['op']} {chk['target']:.4f})", flush=True)

    payload = {
        "round": fus_tag,
        "tree_partner": tree_partner,
        "mode": (
            "stepwise_5ms_causal_adaptive_hedge_fusion"
            if adaptive_weight
            else "stepwise_5ms_causal_margin_waveform_fusion"
        ),
        "weight_mode": "causal_online_hedge" if adaptive_weight else "fixed",
        "adaptive_weight": bool(adaptive_weight),
        "zero_target_tuning": bool(adaptive_weight),
        "w_tt_init": float(w_tt_init) if adaptive_weight else float(chosen_w),
        "intra_shot_strictly_causal": True,
        "cross_shot_strictly_causal": True,
        "locked_weight_tt": float(chosen_w),
        "locked_weight_tree": float(1.0 - chosen_w),
        "dev421_weight_sweep": dev_sweep,
        "sota_scorecard": scorecard,
        "streams": fusion_streams,
        "reverse_EAST_to_JTEXT_TEST220": rev_fusion,
        "rss_mb": _rss_mb(),
    }
    save_json(out_json, payload)
    print(f"Saved Dual-Family Fusion results to {out_json}", flush=True)
    return payload


def stage_robustness(
    config_path: Path,
    *,
    round_name: str = "phystt_sota",
    tree_partner: str = "r6b",
    adaptive_priors: Sequence[float] = (0.10, 0.25, 0.50, 0.75),
    fixed_weights: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
    rob_shard: tuple[int, int] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Prior-sensitivity & fixed-weight robustness benchmark on `S4_test723_cold` and reverse `EAST -> J-TEXT TEST220`.

    Evaluates strictly causal adaptive `w_tt(k)` across `w_init in {0.10, 0.25, 0.50, 0.75}` and
    fixed weights `{0.05, 0.10, 0.15, 0.20, 0.25, 0.30}`, saving `robustness_sensitivity.json` and
    publication plot `plots/robustness_weight_trajectory.png`.
    """
    from phys_sota.transfer_model import TrueTransferFastSlowModel

    if rob_shard is not None:
        s_idx, n_shards = int(rob_shard[0]), int(rob_shard[1])
        if n_shards < 1 or not (0 <= s_idx < n_shards):
            raise ValueError(f"Invalid rob_shard={rob_shard!r}; expected 0 <= idx < num_shards >= 1")
        rob_shard = (s_idx, n_shards)

    if tree_partner == "r6b":
        tree_dir = _THIS_DIR / "results_r6b"
        tree_cfg_path = tree_dir / "locked_config_r6b.json"
        tree_ckpt_path = tree_dir / "checkpoints" / "r6_v1_jtext_transfer_foundation.joblib"
    else:
        tree_cfg_path = R6_LOCKED_CFG_JSON
        tree_ckpt_path = R6_CKPT_PATH

    if not tree_ckpt_path.exists() or not tree_cfg_path.exists():
        raise FileNotFoundError(
            f"{tree_partner} checkpoint/config not found at {tree_ckpt_path} / {tree_cfg_path}"
        )

    raw_tt_cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    tt_cfg = config_from_dict(raw_tt_cfg)
    tree_cfg_raw = json.loads(tree_cfg_path.read_text(encoding="utf-8"))

    cache = _make_feature_cache(enabled=True)
    tt_bundle = build_or_load_phystt_source(
        CKPT_TT_DIR, tag=tt_cfg.source_tag, model_overrides=tt_cfg.model_overrides, cache=cache
    )
    tree_foundation = TrueTransferFastSlowModel.load(tree_ckpt_path)
    splits_east = load_east_splits()
    splits_jt = load_jtext_splits()
    audit_meta = build_east_audit_table()

    east_tt_bundle, east_tree_model = _load_or_build_reverse_fusion_foundations(
        tt_cfg,
        tree_cfg_raw,
        tree_partner=tree_partner,
        cache=cache,
        splits_east=splits_east,
        allow_train_tt=True,
    )

    rob_cache_dir = RESULTS_TT_DIR / f"robustness_cache_{tree_partner}_{round_name}"
    rob_cache_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== Stage Robustness: Prior-Sensitivity & Fixed-Weight Benchmark [{round_name} + {tree_partner}] ===",
        flush=True,
    )

    stream_configs: list[dict[str, Any]] = [
        {
            "key": "S4_test723_cold",
            "label": "EAST S4_test723_cold (723 cold-start shots)",
            "tree_model": tree_foundation,
            "tt_bundle": tt_bundle,
            "shot_ids": splits_east["S4_test723_cold"],
            "target_device": "EAST",
            "deadline_ms": 30.0,
            "audit_meta": audit_meta,
        },
        {
            "key": "reverse_EAST_to_JTEXT_gt30ms",
            "label": "Reverse EAST -> J-TEXT TEST220 (>30ms)",
            "tree_model": east_tree_model,
            "tt_bundle": east_tt_bundle,
            "shot_ids": splits_jt["test"],
            "target_device": "J-TEXT",
            "deadline_ms": 30.0,
            "audit_meta": None,
        },
    ]

    streams_payload: dict[str, Any] = {}
    task_idx = -1
    for sc in stream_configs:
        skey = sc["key"]
        print(f"\n--- Robustness Stream: {sc['label']} ---", flush=True)
        adaptive_by_prior: dict[str, Any] = {}
        fixed_by_weight: dict[str, Any] = {}

        for w0 in adaptive_priors:
            task_idx += 1
            if rob_shard is not None and (task_idx % rob_shard[1]) != rob_shard[0]:
                continue
            ckey = f"adaptive_winit_{w0:.2f}"
            cpath = rob_cache_dir / f"{skey}__{ckey}.json"
            if resume and cpath.exists():
                entry = json.loads(cpath.read_text(encoding="utf-8"))
                print(
                    "  [RESUMED] "
                    + compact_line(f"{skey} adap w0={w0:.2f}", entry["metrics"], entry["runtime"]),
                    flush=True,
                )
            else:
                r = _run_fusion_stream(
                    sc["tree_model"],
                    tree_cfg_raw,
                    sc["tt_bundle"],
                    tt_cfg,
                    sc["shot_ids"],
                    stream_name=f"{skey}_{ckey}",
                    weight_tt=float(w0),
                    adaptive_weight=True,
                    w_tt_init=float(w0),
                    target_device=sc["target_device"],
                    deadline_ms=float(sc["deadline_ms"]),
                    audit_meta=sc["audit_meta"],
                    cache=cache,
                    progress_every=0,
                )
                entry = {"metrics": r["metrics"], "runtime": r["runtime"]}
                save_json(cpath, entry)
                ws = (r["runtime"].get("adaptive_weight_summary") or {})
                print(
                    "  "
                    + compact_line(f"{skey} adap w0={w0:.2f}", r["metrics"], r["runtime"])
                    + f" | w:{w0:.2f}->{ws.get('w_final', w0):.3f}",
                    flush=True,
                )
            adaptive_by_prior[ckey] = entry

        for wf in fixed_weights:
            task_idx += 1
            if rob_shard is not None and (task_idx % rob_shard[1]) != rob_shard[0]:
                continue
            ckey = f"fixed_w_{wf:.2f}"
            cpath = rob_cache_dir / f"{skey}__{ckey}.json"
            if resume and cpath.exists():
                entry = json.loads(cpath.read_text(encoding="utf-8"))
                print(
                    "  [RESUMED] "
                    + compact_line(f"{skey} fixed w={wf:.2f}", entry["metrics"], entry["runtime"]),
                    flush=True,
                )
            else:
                r = _run_fusion_stream(
                    sc["tree_model"],
                    tree_cfg_raw,
                    sc["tt_bundle"],
                    tt_cfg,
                    sc["shot_ids"],
                    stream_name=f"{skey}_{ckey}",
                    weight_tt=float(wf),
                    adaptive_weight=False,
                    target_device=sc["target_device"],
                    deadline_ms=float(sc["deadline_ms"]),
                    audit_meta=sc["audit_meta"],
                    cache=cache,
                    progress_every=0,
                )
                entry = {"metrics": r["metrics"], "runtime": r["runtime"]}
                save_json(cpath, entry)
                print(
                    "  " + compact_line(f"{skey} fixed w={wf:.2f}", r["metrics"], r["runtime"]),
                    flush=True,
                )
            fixed_by_weight[ckey] = entry

        if rob_shard is not None:
            streams_payload[skey] = {
                "label": sc["label"],
                "target_device": sc["target_device"],
                "n_shots": len(sc["shot_ids"]),
                "adaptive_by_w_init": adaptive_by_prior,
                "fixed_by_w_tt": fixed_by_weight,
            }
            continue

        spread = summarize_prior_sensitivity(adaptive_by_prior)
        print(
            f"  [Prior-Invariance Spread {skey}] AUROC spread={_fmt_f4((spread.get('timely_auroc') or {}).get('spread'))} "
            f"| pAUC10 spread={_fmt_f4((spread.get('pauc10_shen') or {}).get('spread'))} "
            f"| w_final spread={_fmt_f4((spread.get('w_final') or {}).get('spread'))}",
            flush=True,
        )
        streams_payload[skey] = {
            "label": sc["label"],
            "target_device": sc["target_device"],
            "n_shots": len(sc["shot_ids"]),
            "adaptive_by_w_init": adaptive_by_prior,
            "fixed_by_w_tt": fixed_by_weight,
            "prior_sensitivity_spread": spread,
        }

    if rob_shard is not None:
        print(
            f"Shard {rob_shard[0]}/{rob_shard[1]} complete for stage_robustness; skipping summary JSON & plot.",
            flush=True,
        )
        return {"rob_shard": rob_shard, "streams": streams_payload}

    out_json = RESULTS_TT_DIR / "robustness_sensitivity.json"
    plot_path = PLOTS_TT_DIR / "robustness_weight_trajectory.png"
    payload = {
        "round": round_name,
        "arch": ACTIVE_ARCH,
        "tree_partner": tree_partner,
        "adaptive_priors": [float(w) for w in adaptive_priors],
        "fixed_weights": [float(w) for w in fixed_weights],
        "streams": streams_payload,
        "plot_path": str(plot_path),
        "rss_mb": _rss_mb(),
    }
    save_json(out_json, payload)
    plot_robustness_weight_trajectory(
        payload,
        plot_path,
        title_prefix=f"Zero-Target-Tuning Causal Adaptive Fusion w_tt(k) ({round_name} + {tree_partner})",
    )
    print(f"Saved robustness sensitivity JSON to {out_json} and plot to {plot_path}", flush=True)
    return payload


def _run_single_causal_ledger_fusion(
    tree_ledger_dir: Path,
    tt_ledger_dir: Path,
    sname: str,
    weight_tt: float,
    *,
    alpha_target: float = 0.162,
    audit_meta: dict[int, dict[str, Any]] | None = None,
    out_ledger_stem: Path | None = None,
    allow_noncausal_ledger_approx: bool = False,
) -> dict[str, Any]:
    """[NON-CAUSAL INTRA-SHOT APPROXIMATION] Whole-shot `shot_peak` ledger fusion.

    WARNING: Combines whole-shot `shot_peak` across two ledgers, which violates intra-shot causality
    (e.g., future partner peaks such as EAST shot 54818 at 6.040s can retroactively gate earlier
    alarms at 3.135s). Refuses to execute unless `allow_noncausal_ledger_approx=True` is passed.
    Use `_run_fusion_stream` (`--stage fusion`) for strictly causal step-by-step 5 ms fusion.
    """
    if not allow_noncausal_ledger_approx:
        raise RuntimeError(
            "Refusing to run non-causal whole-shot ledger fusion approximation without explicit "
            "`allow_noncausal_ledger_approx=True` / `--allow-noncausal-ledger-approx`. "
            "Combining whole-shot `shot_peak` across ledgers violates intra-shot causality "
            "(e.g., EAST shot 54818); use `--stage fusion` (`_run_fusion_stream`) for strictly "
            "step-by-step 5 ms causal waveform fusion."
        )
    tr_iss = _read_gz_jsonl(tree_ledger_dir / f"{sname}_issued.jsonl.gz")
    tr_sco = _read_gz_jsonl(tree_ledger_dir / f"{sname}_scored.jsonl.gz")
    tt_iss = _read_gz_jsonl(tt_ledger_dir / f"{sname}_issued.jsonl.gz")
    tt_sco = _read_gz_jsonl(tt_ledger_dir / f"{sname}_scored.jsonl.gz")
    if len(tr_iss) != len(tt_iss) or [r["shot"] for r in tr_iss] != [r["shot"] for r in tt_iss]:
        raise ValueError(f"Shot sequence mismatch between Tree and PhysTT ledgers on {sname}")

    w = float(np.clip(weight_tt, 0.0, 1.0))
    w_tr = 1.0 - w
    norm_hist: list[float] = []
    pi_i = 0.0
    last_err = 0.0
    committed_thr = 0.0

    issued_out: list[dict[str, Any]] = []
    scored_out: list[dict[str, Any]] = []
    jt_shares: list[float] = []

    for idx in range(len(tr_iss)):
        ri_tr, rs_tr = tr_iss[idx], tr_sco[idx]
        ri_tt, rs_tt = tt_iss[idx], tt_sco[idx]
        sid = int(ri_tr["shot"])
        rank = idx + 1

        # 1. Pre-reveal margins from each model's sealed pre-reveal receipt (whole-shot peak approx!)
        sp_tr = float(ri_tr.get("shot_peak", SENTINEL_SCORE))
        th_tr = float(ri_tr["threshold"]) if ri_tr.get("threshold") is not None else 0.0
        m_tr = (sp_tr - th_tr) if sp_tr > SENTINEL_SCORE + 1.0 else -10.0

        sp_tt = float(ri_tt.get("shot_peak", SENTINEL_SCORE))
        th_tt = float(ri_tt["threshold"]) if ri_tt.get("threshold") is not None else 0.0
        m_tt = (sp_tt - th_tt) if sp_tt > SENTINEL_SCORE + 1.0 else -10.0

        z_iss = w_tr * m_tr + w * m_tt

        # 2. Pre-shot causal T6 Conformal-PI threshold on past revealed normal z_iss values
        if len(norm_hist) >= 12:
            arr = np.asarray(norm_hist[-192:], dtype=np.float64)
            ages = np.arange(len(arr) - 1, -1, -1, dtype=np.float64)
            wts = np.exp2(-ages / 64.0)
            order = np.argsort(arr)
            arr_s = arr[order]
            cw = np.cumsum(wts[order]) / np.sum(wts)
            i_sat = 3.5 * math.tanh(pi_i / 3.5)
            a_eff = float(np.clip(alpha_target - 0.008 * i_sat, 0.10, 0.22))
            qs = [
                float(arr_s[min(len(arr_s) - 1, int(np.searchsorted(cw, 1.0 - q)))])
                for q in (max(0.03, a_eff - 0.015), a_eff, min(0.35, a_eff + 0.015))
            ]
            q_sm = 0.25 * qs[0] + 0.50 * qs[1] + 0.25 * qs[2]
            nudge = float(np.clip(0.04 * last_err + 0.07 * i_sat, -1.20, 1.20))
            raw_thr = q_sm + nudge
            tau_f = float(np.clip(raw_thr, committed_thr - 0.25, committed_thr + 0.25))
        else:
            tau_f = 0.0

        # Non-causal intra-shot approximation: gates earliest partner alarm using whole-shot z_iss
        at_tr = ri_tr.get("alarm_time")
        at_tt = ri_tt.get("alarm_time")
        cand_times = [float(t) for t in (at_tr, at_tt) if t is not None]
        if cand_times and z_iss >= tau_f:
            alarm_time = min(cand_times) if len(cand_times) == 2 else cand_times[0]
        else:
            alarm_time = None

        jt_s = w_tr * float(ri_tr.get("jtext_contribution_share", 0.0)) + w * float(
            ri_tt.get("jtext_contribution_share", 0.0)
        )
        jt_shares.append(jt_s)

        iss_rec = {
            "rank": rank,
            "shot": sid,
            "is_warmup": False,
            "alarm_time": alarm_time,
            "threshold": float(tau_f),
            "shot_peak": float(z_iss),
            "jtext_contribution_share": round(jt_s, 4),
            "scores_sha256": sha256(f"{ri_tr.get('scores_sha256')}:{ri_tt.get('scores_sha256')}:{w:.4f}".encode()).hexdigest()[:16],
        }
        _assert_no_forbidden_issued_keys(iss_rec, context=f"ledger_approx:{sname}:shot={sid}")

        # 3. Reveal authoritative outcome & compute fused timely_peak / margin_peak upper bound
        is_d = bool(rs_tr["is_disrupt"])
        down_time = rs_tr.get("down_time")
        kind, lead_ms = classify_alarm(alarm_time, down_time, deadline_ms=30.0, near_upper_ms=3000.0)

        tp_tr = float(rs_tr.get("timely_peak", SENTINEL_SCORE))
        tp_tt = float(rs_tt.get("timely_peak", SENTINEL_SCORE))
        if tp_tr > SENTINEL_SCORE + 1.0 and tp_tt > SENTINEL_SCORE + 1.0:
            tp_f = w_tr * tp_tr + w * tp_tt
        else:
            tp_f = max(tp_tr, tp_tt)

        mp_tr = float(rs_tr.get("margin_peak", SENTINEL_SCORE))
        mp_tt = float(rs_tt.get("margin_peak", SENTINEL_SCORE))
        if mp_tr > SENTINEL_SCORE + 1.0 and mp_tt > SENTINEL_SCORE + 1.0:
            mp_f = (w_tr * mp_tr + w * mp_tt) - tau_f
        else:
            mp_f = SENTINEL_SCORE

        # 4. Post-reveal causal PI update on normal shots ONLY
        committed_thr = tau_f
        if not is_d and math.isfinite(z_iss) and z_iss > -9.5:
            norm_hist.append(float(z_iss))
            err = (1.0 if alarm_time is not None else 0.0) - alpha_target
            last_err = err
            pi_i = float(np.clip(0.95 * pi_i + err, -3.5, 3.5))

        sco_rec = {
            "rank": rank,
            "shot": sid,
            "is_warmup": False,
            "is_disrupt": is_d,
            "down_time": down_time,
            "adv_time_ms": rs_tr.get("adv_time_ms"),
            "alarm_time": alarm_time,
            "threshold": float(tau_f),
            "outcome_kind": str(kind),
            "lead_ms": None if lead_ms is None else float(lead_ms),
            "timely_peak": float(tp_f),
            "margin_peak": float(mp_f),
            "jtext_contribution_share": round(jt_s, 4),
            "ip_band_causal": rs_tr.get("ip_band_causal", "unknown"),
            "era": rs_tr.get("era", "unknown"),
        }
        issued_out.append(iss_rec)
        scored_out.append(sco_rec)

    metrics = evaluate_stream_sota(scored_out, deadline_ms=30.0, near_upper_ms=3000.0, audit_meta=audit_meta, rolling_window=100)
    metrics["early_slices"] = _compute_slice_metrics(scored_out, deadline_ms=30.0)
    metrics["deployment_curve"] = _compute_deployment_buckets(scored_out, deadline_ms=30.0)
    if len(scored_out) >= 1000:
        metrics["fine_chronological_curve"] = _compute_fine_chronological_curve(scored_out, deadline_ms=30.0)

    linfo = None
    if out_ledger_stem is not None:
        linfo = write_sealed_ledger(out_ledger_stem, issued_out, scored_out)
        verify_sealed_ledger(Path(linfo["issued_path"]), Path(linfo["scored_path"]))

    return {
        "metrics": metrics,
        "runtime": {
            "weight_tt": w,
            "weight_tree": w_tr,
            "n_eval_shots": len(scored_out),
            "both_frozen_immutable": True,
            "intra_shot_strictly_causal": False,
            "mean_jtext_contribution_share": float(np.mean(jt_shares)) if jt_shares else None,
        },
        "ledger": linfo,
    }


def stage_ledger_fusion(
    *,
    round_name: str = "phystt_sota",
    tree_partner: str = "r6",
    allow_noncausal_ledger_approx: bool = False,
) -> dict[str, Any]:
    """[LOCKED DOWN — NON-CAUSAL APPROXIMATION ONLY] Whole-shot ledger fusion diagnostic.

    Refuses to run unless `allow_noncausal_ledger_approx=True` (`--allow-noncausal-ledger-approx`).
    NOT valid for SOTA claims; use `--stage fusion` (`_run_fusion_stream`) for strictly causal
    step-by-step 5 ms waveform fusion.
    """
    if not allow_noncausal_ledger_approx:
        raise RuntimeError(
            "stage_ledger_fusion is locked down because whole-shot `shot_peak` ledger fusion is NOT "
            "intra-shot causal (e.g., leaks future partner peaks such as EAST shot 54818). "
            "Pass `--allow-noncausal-ledger-approx` ONLY for non-causal diagnostic approximations, "
            "or use `--stage fusion` (`_run_fusion_stream`) for strictly causal 5 ms waveform fusion."
        )

    tt_ledger_dir = RESULTS_TT_DIR / f"ledgers_{round_name}"
    if tree_partner == "r6b":
        tree_ledger_dir = _THIS_DIR / "results_r6b" / "ledgers_r6b_sota"
        fus_tag = f"fusion_r6b_{round_name}"
        out_json = RESULTS_TT_DIR / f"fusion_results_r6b_{round_name}.json"
    else:
        tree_ledger_dir = R6_LEDGER_DIR
        fus_tag = f"fusion_{round_name}"
        out_json = RESULTS_TT_DIR / f"fusion_results_{round_name}.json"

    out_ledger_dir = RESULTS_TT_DIR / f"ledgers_{fus_tag}"
    out_ledger_dir.mkdir(parents=True, exist_ok=True)
    audit_meta = build_east_audit_table()

    print(
        f"\n=== [NON-CAUSAL APPROX] Sealed-Ledger Whole-Shot Fusion: PhysTT `{round_name}` + `{tree_partner}_sota` ===",
        flush=True,
    )
    dev_sweep: dict[str, Any] = {}
    best_w = 0.12
    best_u = -1.0
    for w_cand in (0.05, 0.10, 0.15, 0.20, 0.25):
        r = _run_single_causal_ledger_fusion(
            tree_ledger_dir,
            tt_ledger_dir,
            "dev421",
            w_cand,
            audit_meta=audit_meta,
            allow_noncausal_ledger_approx=True,
        )
        m = r["metrics"]
        u = 0.45 * (m.get("timely_auroc") or 0.0) + 0.35 * (m.get("pauc10_shen") or 0.0) + 0.20 * (m.get("operational_tpr") or 0.0)
        print("  " + compact_line(f"dev421 w_tt={w_cand:.2f}", m, r["runtime"]) + f" | U={u:.4f}", flush=True)
        dev_sweep[f"w_{w_cand:.2f}"] = {"metrics": m, "runtime": r["runtime"], "utility": u}
        if u > best_u:
            best_u = u
            best_w = w_cand
    print(f"  --> Locked Approx Weight on dev421: w_tt={best_w:.2f} (w_tree={1.0 - best_w:.2f})", flush=True)

    streams_out: dict[str, Any] = {}
    for sname in ("dev421", "balanced360", "S4_test723_cold", "S1_unseen2172", "S2_ext2593", "S3_all2953"):
        if not (tree_ledger_dir / f"{sname}_issued.jsonl.gz").exists():
            continue
        r = _run_single_causal_ledger_fusion(
            tree_ledger_dir,
            tt_ledger_dir,
            sname,
            best_w,
            audit_meta=audit_meta,
            out_ledger_stem=out_ledger_dir / sname,
            allow_noncausal_ledger_approx=True,
        )
        streams_out[sname] = r
        print("  " + compact_line(f"ApproxFusion[{tree_partner}] {sname}", r["metrics"], r["runtime"]), flush=True)

    scorecard = check_sota_bar(streams_out)
    print(f"=== [NON-CAUSAL APPROX] Ledger Fusion [{tree_partner}]: {scorecard['n_passed']}/{scorecard['n_total']} ===", flush=True)
    payload = {
        "round": fus_tag,
        "tree_partner": tree_partner,
        "mode": "cross_shot_causal_shot_peak_ledger_fusion",
        "intra_shot_strictly_causal": False,
        "causality_note": (
            "Cross-shot pre-reveal causal only (combines whole-shot shot_peak from sealed ledgers); "
            "NOT valid for SOTA claims. Use --stage fusion (_run_fusion_stream) for step-by-step "
            "intra-shot strictly causal waveform fusion."
        ),
        "locked_weight_tt": float(best_w),
        "locked_weight_tree": float(1.0 - best_w),
        "dev421_weight_sweep": dev_sweep,
        "sota_scorecard": scorecard,
        "streams": streams_out,
        "reverse_EAST_to_JTEXT_TEST220": {},
        "rss_mb": _rss_mb(),
    }
    save_json(out_json, payload)
    return payload


def seal_r6b_reverse_ledgers(
    *,
    config_path: Path | None = None,
    out_dir: Path | None = None,
    gen_proofs_path: Path | None = None,
) -> dict[str, Any]:
    """Seal missing `r6b_sota` Reverse `EAST -> J-TEXT TEST220` ledgers (read-only on prior JSONs).

    Reproduces `run_transfer_sota.py` Stage `gen_proofs` Proof 1 identically using locked
    `results_r6b/locked_config_r6b.json`, writes sealed `issued`/`scored` `.jsonl.gz` ledgers ONLY
    under `results_r6b/ledgers_reverse_r6b_sota/`, and verifies exact `Decimal` raw-HDF5 parity
    against `results_r6b/gen_proofs_r6b_sota.json` without overwriting any prior result JSON.
    """
    from decimal import Decimal

    import phys_sota.physics_features as pf
    from phys_sota.run_transfer_sota import (
        TransferSotaEngine,
        TransferSourceBundle,
    )
    from phys_sota.run_transfer_sota import (
        config_from_dict as transfer_cfg_from_dict,
    )
    from phys_sota.transfer_model import TransferConfig, build_true_transfer_model

    cfg_p = Path(config_path) if config_path is not None else (R6B_DIR / "locked_config_r6b.json")
    led_dir = Path(out_dir) if out_dir is not None else (R6B_DIR / "ledgers_reverse_r6b_sota")
    gp_p = Path(gen_proofs_path) if gen_proofs_path is not None else (R6B_DIR / "gen_proofs_r6b_sota.json")
    led_dir.mkdir(parents=True, exist_ok=True)

    raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    base_cfg = transfer_cfg_from_dict(raw_cfg)
    cache = PhysicsFeatureCache(enabled=True)
    splits_east = load_east_splits()
    splits_jt = load_jtext_splits()

    east_tv_all = [s for s in splits_east["tv_test_2406"] if s not in set(splits_east["S4_test723_cold"])]
    east_src_train = east_tv_all[:1100]
    east_src_val = east_tv_all[1100:1300]
    east_spec = get_tokamak_spec("EAST")
    east_scales = cache.get_or_fit_source_scales(east_src_train, source_device="EAST", device_spec=east_spec)

    tr_pairs = [
        (cache.extract("EAST", s, source_scales=east_scales, device_spec=east_spec), read_outcome("EAST", s))
        for s in east_src_train
    ]
    va_pairs = [
        (cache.extract("EAST", s, source_scales=east_scales, device_spec=east_spec), read_outcome("EAST", s))
        for s in east_src_val
    ]

    valid_tc_keys = set(TransferConfig().serialize().keys())
    ov = {k: v for k, v in base_cfg.transfer_overrides.items() if k in valid_tc_keys}
    ov["use_monotone_constraints"] = bool(base_cfg.use_monotone_constraints)
    ov["use_global_interaction"] = bool(base_cfg.use_global_interaction)
    ov["jtext_normal_rampdown_excl_ms"] = 0.0
    mc = getattr(pf, "MONOTONE_CONSTRAINTS", None)
    east_src_model = build_true_transfer_model(
        config=TransferConfig(**ov),
        pathway_slices=PATHWAY_SLICES,
        monotone_constraints=(None if mc is None else tuple(int(x) for x in mc)),
        device_spec=east_spec,
    )
    fit_info = east_src_model.fit_source(tr_pairs, val_shots=va_pairs, source_spec=east_spec)
    east_bundle = TransferSourceBundle(
        tag="east_source_r6b_sota",
        source_scales=east_scales,
        model=east_src_model,
        source_summary={"east_fit_info": fit_info},
    )

    ref_rev = json.loads(gp_p.read_text(encoding="utf-8")).get("reverse_EAST_to_JTEXT_TEST220", {}) if gp_p.exists() else {}
    jt_test220 = splits_jt["test"]
    jt_spec = get_tokamak_spec("J-TEXT")
    summary: dict[str, Any] = {}

    for dl_ms in (10.0, 30.0):
        dl_key = f"gt{int(dl_ms)}ms"
        for is_zs in (False, True):
            run_key = f"{dl_key}_frozen_zs" if is_zs else dl_key
            stem_name = f"reverse_EAST_to_JTEXT_{run_key}"
            d = base_cfg.serialize()
            d["name"] = f"reverse_ZS_{dl_key}" if is_zs else f"reverse_EAST_to_JTEXT_TEST220_{dl_key}"
            d["source_device"] = "EAST"
            d["target_device"] = "J-TEXT"
            d["deadline_ms"] = float(dl_ms)
            if is_zs:
                d["use_fast_intra"] = False
                d["use_slow_inter"] = False
            eng = TransferSotaEngine(east_bundle, transfer_cfg_from_dict(d), cache=cache, target_spec=jt_spec)
            res = eng.run_stream(jt_test220, audit_meta=None, ledger_stem=led_dir / stem_name)

            iss_p = Path(res["ledger"]["issued_path"])
            sco_p = Path(res["ledger"]["scored_path"])
            verify_sealed_ledger(iss_p, sco_p)
            iss_rows = _read_gz_jsonl(iss_p)
            sco_rows = _read_gz_jsonl(sco_p)
            if len(iss_rows) != len(jt_test220):
                raise AssertionError(f"Expected {len(jt_test220)} rows in {iss_p}, got {len(iss_rows)}")

            # Independent exact Decimal verification against raw J-TEXT HDF5 outcomes
            tp_dec = fp_dec = d_dec = n_dec = 0
            cutoff_dec = Decimal(str(float(dl_ms))) / Decimal(1000)
            for ir, sr in zip(iss_rows, sco_rows):
                _assert_no_forbidden_issued_keys(ir, context=f"r6b_reverse:{run_key}:shot={ir.get('shot')}")
                sid = int(ir["shot"])
                out_raw = read_outcome("J-TEXT", sid)
                if bool(sr["is_disrupt"]) != bool(out_raw.is_disrupt):
                    raise AssertionError(f"HDF5 is_disrupt mismatch on J-TEXT shot {sid}")
                at = ir.get("alarm_time")
                if at != sr.get("alarm_time"):
                    raise AssertionError(f"issued vs scored alarm_time mismatch on J-TEXT shot {sid}")
                if out_raw.is_disrupt:
                    d_dec += 1
                    assert out_raw.down_time is not None
                    if abs(float(sr["down_time"]) - float(out_raw.down_time)) > 1e-9:
                        raise AssertionError(f"HDF5 down_time mismatch on J-TEXT shot {sid}")
                    if at is not None:
                        lead_dec = Decimal(str(float(out_raw.down_time))) - Decimal(str(float(at)))
                        if lead_dec > cutoff_dec:
                            tp_dec += 1
                else:
                    n_dec += 1
                    if at is not None:
                        fp_dec += 1

            m = res["metrics"]
            if tp_dec != int(m["timely_tp"]) or fp_dec != int(m["fp"]):
                raise AssertionError(
                    f"Decimal HDF5 count mismatch on {run_key}: ({tp_dec},{fp_dec}) vs ({m['timely_tp']},{m['fp']})"
                )

            ref_m = (ref_rev.get(run_key) or {}).get("metrics") or {}
            parity_ok = True
            if ref_m and (
                int(ref_m["timely_tp"]) != tp_dec
                or int(ref_m["fp"]) != fp_dec
                or abs(float(ref_m["timely_auroc"]) - float(m["timely_auroc"])) > 1e-6
                or abs(float(ref_m["pauc10_shen"]) - float(m["pauc10_shen"])) > 1e-6
            ):
                parity_ok = False
                raise AssertionError(
                    f"Parity mismatch vs gen_proofs_r6b_sota.json on {run_key}: "
                    f"sealed=(TP={tp_dec},FP={fp_dec},AUC={m['timely_auroc']:.6f},p10={m['pauc10_shen']:.6f}) vs "
                    f"ref=(TP={ref_m['timely_tp']},FP={ref_m['fp']},AUC={ref_m['timely_auroc']:.6f},p10={ref_m['pauc10_shen']:.6f})"
                )

            summary[run_key] = {
                "issued_path": str(iss_p),
                "scored_path": str(sco_p),
                "issued_sha256": res["ledger"]["issued_sha256"],
                "scored_sha256": res["ledger"]["scored_sha256"],
                "D": d_dec,
                "N": n_dec,
                "timely_tp": tp_dec,
                "fp": fp_dec,
                "operational_tpr": float(m["operational_tpr"]),
                "fpr": float(m["fpr"]),
                "timely_auroc": float(m["timely_auroc"]),
                "pauc10_shen": float(m["pauc10_shen"]),
                "gen_proofs_exact_parity": parity_ok,
            }
            print(
                f"  [SEALED r6b reverse {run_key}] TP={tp_dec}/{d_dec} ({100*m['operational_tpr']:.2f}%) "
                f"FP={fp_dec}/{n_dec} ({100*m['fpr']:.2f}%) AUC={m['timely_auroc']:.4f} "
                f"pAUC10={m['pauc10_shen']:.4f} parity={parity_ok}",
                flush=True,
            )

    return summary


# ---------------------------------------------------------------------------
# Stage 7: Publication Plots & `PHYSTT_SOTA_REPORT.md`
# ---------------------------------------------------------------------------


def _load_r6_metrics_map(partner: str = "r6") -> dict[str, dict[str, Any]]:
    """Load tree partner (`r6` or `r6b`) stream metrics from locked results JSON OR sealed ledgers."""
    out: dict[str, dict[str, Any]] = {}
    res_json = R6B_RESULTS_JSON if partner == "r6b" else R6_RESULTS_JSON
    ledger_dir = R6B_LEDGER_DIR if partner == "r6b" else R6_LEDGER_DIR
    if res_json.exists():
        d = json.loads(res_json.read_text(encoding="utf-8"))
        for k, v in (d.get("streams") or {}).items():
            out[k] = v
        return out
    audit_meta = build_east_audit_table()
    for sname in ("dev421", "balanced360", "S4_test723_cold", "S1_unseen2172", "S2_ext2593", "S3_all2953"):
        p = ledger_dir / f"{sname}_scored.jsonl.gz"
        if p.exists():
            rows = _read_gz_jsonl(p)
            m = evaluate_stream_sota(rows, deadline_ms=30.0, audit_meta=audit_meta, rolling_window=100)
            rt_p = ledger_dir / f"{sname}_runtime.json"
            rt = json.loads(rt_p.read_text(encoding="utf-8")) if rt_p.exists() else {}
            out[sname] = {"metrics": m, "runtime": rt}
    return out


def stage_plots_and_report(*, round_name: str = "phystt_sota") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    PLOTS_TT_DIR.mkdir(parents=True, exist_ok=True)
    final_res = json.loads((RESULTS_TT_DIR / f"locked_results_{round_name}.json").read_text(encoding="utf-8"))
    s3_abl_path = RESULTS_TT_DIR / f"r0_5_s3_{round_name}.json"
    s3_abl = json.loads(s3_abl_path.read_text(encoding="utf-8")) if s3_abl_path.exists() else {}
    dev_abl_path = RESULTS_TT_DIR / "r0_5_dev421_phystt_locked.json"
    for alt_name in ("r0_5_dev421_phystt.json", "r0_5_dev421_v3.json"):
        if not dev_abl_path.exists() and (RESULTS_TT_DIR / alt_name).exists():
            dev_abl_path = RESULTS_TT_DIR / alt_name
    dev_abl = json.loads(dev_abl_path.read_text(encoding="utf-8")) if dev_abl_path.exists() else {}
    gen_path = RESULTS_TT_DIR / f"gen_proofs_{round_name}.json"
    gen_data = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.exists() else {}
    fus_path = RESULTS_TT_DIR / f"fusion_results_r6b_{round_name}_adaptive.json"
    for alt_fus in (
        f"fusion_results_{round_name}_adaptive.json",
        f"fusion_results_r6b_{round_name}.json",
        f"fusion_results_{round_name}.json",
    ):
        if not fus_path.exists():
            fus_path = RESULTS_TT_DIR / alt_fus
    fus_data = json.loads(fus_path.read_text(encoding="utf-8")) if fus_path.exists() else {}
    tree_partner = str(fus_data.get("tree_partner", "r6"))
    r6_streams = _load_r6_metrics_map(tree_partner)
    partner_gen_json = (R6B_RESULTS_JSON.parent / "gen_proofs_r6b_sota.json") if tree_partner == "r6b" else R6_GEN_PROOFS_JSON
    r6_gen = json.loads(partner_gen_json.read_text(encoding="utf-8")) if partner_gen_json.exists() else {}

    ledger_dir = RESULTS_TT_DIR / f"ledgers_{round_name}"
    fus_ledger_dir = RESULTS_TT_DIR / f"ledgers_{fus_data.get('round', f'fusion_{round_name}')}"

    # --- Plot 1: 7-Rung R0..R5 (+R5a) Ablation (dev421 & S3_all2953) ---
    abl_panels: list[tuple[str, dict[str, Any]]] = []
    if dev_abl.get("steps"):
        abl_panels.append(("dev421 (421 shots)", dev_abl["steps"]))
    if s3_abl.get("steps"):
        abl_panels.append(("S3_all2953 (2,953 chronological EAST shots)", s3_abl["steps"]))
    if abl_panels:
        step_order = [
            ("R0_east_only", "R0\nEAST-Only"),
            ("R1_jtext_frozen", "R1\nFrozen JT"),
            ("R2_jtext_plus_intra_only", "R2\n+Intra\n(0-lbl)"),
            ("R3_jtext_plus_rsi_inter_only", "R3\n+LoRA\nRSI"),
            ("R4_jtext_intra_plus_rsi_head_only", "R4\nIntra+\nHeadRSI"),
            ("R5a_full_no_intra", "R5a\nNo-Intra"),
            ("R5_full_phystt", "R5\nFull\nPhysTT"),
        ]
        fig, axes = plt.subplots(1, len(abl_panels), figsize=(6.8 * len(abl_panels), 5.0), dpi=150)
        if len(abl_panels) == 1:
            axes = [axes]
        for ax, (ptitle, steps) in zip(axes, abl_panels):
            keys = [k for k, _ in step_order if k in steps]
            labels = [lbl for k, lbl in step_order if k in steps]
            aucs = [steps[k]["metrics"]["timely_auroc"] or 0.0 for k in keys]
            p10s = [steps[k]["metrics"]["pauc10_shen"] or 0.0 for k in keys]
            tprs = [steps[k]["metrics"]["operational_tpr"] or 0.0 for k in keys]
            fprs = [steps[k]["metrics"]["fpr"] or 0.0 for k in keys]
            x = np.arange(len(keys))
            w = 0.20
            ax.bar(x - 1.5 * w, aucs, w, label="AUROC", color="#1f77b4")
            ax.bar(x - 0.5 * w, p10s, w, label="pAUC10 (Shen)", color="#ff7f0e")
            ax.bar(x + 0.5 * w, tprs, w, label="Op TPR (>30ms)", color="#2ca02c")
            ax.bar(x + 1.5 * w, fprs, w, label="FPR", color="#d62728")
            ax.axhline(0.20, color="red", ls=":", lw=1.1, alpha=0.8)
            for xi, av in zip(x, aucs):
                ax.text(xi - 1.5 * w, av + 0.012, f"{av:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=7.5)
            ax.set_ylim(0.0, 1.10)
            ax.set_title(ptitle)
            ax.grid(axis="y", alpha=0.3)
            if ax is axes[0]:
                ax.legend(fontsize=7.5, loc="lower left")
        fig.suptitle("PhysTT-FastSlow 7-Rung Ablation (R0..R5 + R5a): Fast Delayed-Arrival vs Slow LoRA RSI", fontsize=11.5)
        fig.tight_layout()
        fig.savefig(PLOTS_TT_DIR / "phystt_r0_5_ablation.png", dpi=150)
        plt.close(fig)

    # --- Plot 2: 5x5 Cross-Pathway Physics Coupling Attention Heatmap (Safe vs Pre-Disruption vs Delta) ---
    attn_src = None
    for sname in ("S3_all2953", "S1_unseen2172"):
        asum = (final_res.get("streams", {}).get(sname, {}).get("runtime", {}) or {}).get("cross_pathway_attn_summary")
        if asum and asum.get("safe_mean_5x5") and asum.get("predis_mean_5x5"):
            attn_src = (sname, asum)
            break
    if attn_src is not None:
        sname, asum = attn_src
        m_safe = np.asarray(asum["safe_mean_5x5"], dtype=np.float64)
        m_pre = np.asarray(asum["predis_mean_5x5"], dtype=np.float64)
        m_diff = m_pre - m_safe
        k_tok = int(m_safe.shape[0])
        plabels = ["P1\nCurrRes", "P2\nVDE", "P3\nMHD", "P4\nRad", "P5\nDensCoh"] + (
            ["P6\nPhysPrior"] if k_tok == 6 else []
        )
        fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8), dpi=150)
        for ax, mat, title, cmap, vmin, vmax in [
            (axes[0], m_safe, f"Safe Discharges (n={asum['safe_n']})", "Blues", 0.0, max(0.40, float(m_safe.max()))),
            (axes[1], m_pre, f"Pre-Disruption [-300,-30]ms (n={asum['predis_n']})", "OrRd", 0.0, max(0.40, float(m_pre.max()))),
            (axes[2], m_diff, "Coupling Shift (Pre-Disrupt - Safe)", "coolwarm", -max(0.05, float(np.max(np.abs(m_diff)))), max(0.05, float(np.max(np.abs(m_diff))))),
        ]:
            im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xticks(range(k_tok))
            ax.set_yticks(range(k_tok))
            ax.set_xticklabels(plabels, fontsize=8.0)
            ax.set_yticklabels(plabels, fontsize=8.0)
            ax.set_xlabel("Key Pathway (Attended Source)")
            ax.set_ylabel("Query Pathway")
            ax.set_title(title, fontsize=10)
            for i in range(k_tok):
                for j in range(k_tok):
                    val = mat[i, j]
                    fmt = f"{val:+.3f}" if cmap == "coolwarm" else f"{val:.3f}"
                    ax.text(j, i, fmt, ha="center", va="center", fontsize=7.5, color="black")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(f"PhysTT-FastSlow 5x5 Cross-Pathway Physics Coupling Attention ({sname})", fontsize=12)
        fig.tight_layout()
        fig.savefig(PLOTS_TT_DIR / "phystt_5x5_cross_pathway_attn.png", dpi=150)
        plt.close(fig)

    # --- Plot 3: Fast/Slow Weight Dynamics & Millisecond Case-Study Traces ---
    trace_npz = RESULTS_TT_DIR / f"case_study_traces_{round_name}.npz"
    trace_json = RESULTS_TT_DIR / f"case_study_traces_{round_name}.json"
    if trace_npz.exists() and trace_json.exists():
        tmeta = json.loads(trace_json.read_text(encoding="utf-8"))
        tdata = np.load(trace_npz)
        timely = [
            (int(k), v)
            for k, v in tmeta.items()
            if v.get("is_disrupt") and v.get("outcome_kind") in ("Near", "Early") and v.get("lead_ms") is not None
        ]
        picks: list[tuple[str, int, dict[str, Any]]] = []
        used: set[int] = set()
        for label, pred_fn in [
            ("Fast VDE Disruption", lambda v: (v.get("adv_time_ms") or 999) < 30.0 or v.get("dominant_pathway") == "P2_VDE"),
            ("MHD / Current Collapse", lambda v: v.get("dominant_pathway") in ("P3_MHD", "P1_CurrRes")),
        ]:
            for sid, v in timely:
                if sid not in used and pred_fn(v):
                    picks.append((label, sid, v))
                    used.add(sid)
                    break
        for sid, v in timely:
            if len(picks) >= 2:
                break
            if sid not in used:
                picks.append((f"Timely Disruption ({v.get('dominant_pathway')})", sid, v))
                used.add(sid)

        if picks:
            fig, axes = plt.subplots(len(picks) * 2, 1, figsize=(12.4, 3.1 * len(picks) * 2), dpi=150)
            for idx_p, (title_tag, sid, v) in enumerate(picks):
                ax1 = axes[2 * idx_p]
                ax2 = axes[2 * idx_p + 1]
                times = tdata[f"s{sid}_times"]
                down = float(v["down_time"])
                rel_ms = (times - down) * 1000.0
                alarm_rel = (float(v["alarm_time"]) - down) * 1000.0
                left_ms = min(-500.0, alarm_rel - 150.0)
                mask = rel_ms >= left_ms
                rm = rel_ms[mask]

                ax1.plot(rm, tdata[f"s{sid}_total_logit"][mask], color="black", lw=2.3, label="Total Logit q(t)")
                ax1.plot(rm, tdata[f"s{sid}_jtext_core_logit"][mask], color="#1f77b4", lw=1.8, label="Frozen J-TEXT Core (L0-L2+W0)")
                ax1.plot(rm, tdata[f"s{sid}_inter_lora_delta"][mask], color="#2ca02c", lw=1.5, ls="--", label="Inter-Shot Slow LoRA + Head (L4-L5)")
                ax1.plot(rm, tdata[f"s{sid}_intra_fast_delta"][mask], color="#d62728", lw=1.6, ls="-.", label="Intra-Shot Delayed-Arrival Fast (L3)")
                ax1.axhline(v["tau_warn"], color="darkorange", ls="--", lw=1.1, label=f"tau_warn={v['tau_warn']:.2f}")
                ax1.axvline(alarm_rel, color="green", lw=1.8, label=f"Alarm ({alarm_rel:.0f} ms)")
                ax1.axvline(-30.0, color="crimson", ls=":", lw=1.3, label="-30 ms deadline")
                ax1.set_title(
                    f"EAST Shot #{sid} — {title_tag} | JT Share={100.0 * float(v.get('jtext_contribution_share', 0.0)):.1f}% | "
                    f"Dominant={v['dominant_pathway']} | Lead={v['lead_ms']:.0f} ms"
                )
                ax1.set_ylabel("Additive Logit")
                ax1.grid(alpha=0.3)
                ax1.legend(ncol=4, fontsize=7.2, loc="upper left")

                # Fast-weight internal dynamics: TTT delta norm, Surprise, FiLM gamma, & S0->S1 freeze gate
                ttt_d = tdata[f"s{sid}_ttt_delta_norm"][mask]
                surp = tdata[f"s{sid}_surprise_trace"][mask]
                gam = np.mean(tdata[f"s{sid}_gamma_trace"][mask], axis=1)
                gate = tdata[f"s{sid}_gate_trace"][mask]
                ax2.plot(rm, surp, color="#d62728", lw=1.8, label="Positive Surprise S(t)")
                ax2.plot(rm, ttt_d, color="#9467bd", lw=1.6, label="||dW_fast|| (0 in S1-S3 Freeze!)")
                ax2.plot(rm, gam, color="#17becf", lw=1.5, ls="--", label="Mean FiLM gamma (<=1.0)")
                ax2.fill_between(
                    rm,
                    0.0,
                    max(1.2, float(np.max(surp)) + 0.2),
                    where=(gate == 0),
                    color="gray",
                    alpha=0.18,
                    label="S1-S3 Frozen Gate (0 fast updates)",
                )
                ax2.axvline(alarm_rel, color="green", lw=1.5)
                ax2.axvline(-30.0, color="crimson", ls=":", lw=1.2)
                ax2.set_xlabel("Time relative to DownTime (ms)")
                ax2.set_ylabel("Layer 3 Fast Dynamics")
                ax2.grid(alpha=0.3)
                ax2.legend(ncol=4, fontsize=7.2, loc="upper left")

            fig.tight_layout()
            fig.savefig(PLOTS_TT_DIR / "phystt_fast_slow_dynamics.png", dpi=150)
            plt.close(fig)

    # --- Plot 4: Head-to-Head ROC & Low-FPR Zoom (`PhysTT` vs `r6_sota` vs `Dual-Family Fusion` vs Published SOTA) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=150)
    for sname, base_c in (("S1_unseen2172", "#1f77b4"), ("S3_all2953", "#2ca02c")):
        p_tt = ledger_dir / f"{sname}_scored.jsonl.gz"
        if p_tt.exists():
            rows = _read_gz_jsonl(p_tt)
            fpr, tpr, _ = roc_curve([bool(r["is_disrupt"]) for r in rows], [float(r["timely_peak"]) for r in rows])
            m = final_res["streams"][sname]["metrics"]
            for ax in axes:
                ax.plot(fpr, tpr, lw=1.8, ls="--", color=base_c, alpha=0.80, label=f"PhysTT-FastSlow {sname} (AUC={m['timely_auroc']:.4f}, p10={m['pauc10_shen']:.3f})")
        p_r6 = R6_LEDGER_DIR / f"{sname}_scored.jsonl.gz"
        if p_r6.exists():
            rows = _read_gz_jsonl(p_r6)
            fpr, tpr, _ = roc_curve([bool(r["is_disrupt"]) for r in rows], [float(r["timely_peak"]) for r in rows])
            m6 = (r6_streams.get(sname) or {}).get("metrics") or {}
            auc6 = m6.get("timely_auroc", 0.0)
            p106 = m6.get("pauc10_shen", 0.0)
            for ax in axes:
                ax.plot(fpr, tpr, lw=1.7, ls=":", color=base_c, alpha=0.75, label=f"PhysTree r6_sota {sname} (AUC={auc6:.4f}, p10={p106:.3f})")
        p_fu = fus_ledger_dir / f"{sname}_scored.jsonl.gz"
        if p_fu.exists() and sname in (fus_data.get("streams") or {}):
            rows = _read_gz_jsonl(p_fu)
            fpr, tpr, _ = roc_curve([bool(r["is_disrupt"]) for r in rows], [float(r["timely_peak"]) for r in rows])
            mf = fus_data["streams"][sname]["metrics"]
            for ax in axes:
                ax.plot(fpr, tpr, lw=2.6, color=base_c, label=f"Dual-Family Fusion {sname} (AUC={mf['timely_auroc']:.4f}, p10={mf['pauc10_shen']:.3f})")

    axes[1].scatter([0.1044], [0.8737], marker="*", s=160, c="black", zorder=6, label="Xue 2026 PhyDANet (20-shot)")
    axes[1].scatter([0.0615], [0.8588], marker="D", s=80, c="purple", zorder=6, label="Ai 2026 E-CAAD (20ms)")
    axes[1].scatter([0.10], [0.89], marker="^", s=100, c="darkorange", zorder=6, label="Shen 2026 Case 2 (10-shot)")
    axes[1].axvline(0.20, color="red", ls=":", lw=1.2, alpha=0.8)
    axes[0].set_title("Full ROC: PhysTT-FastSlow vs PhysTree r6_sota vs Dual-Family Fusion")
    axes[1].set_title("Low-FPR Zoom [0, 0.25] vs Published EAST Industry SOTA")
    axes[1].set_xlim(0.0, 0.25)
    axes[1].set_ylim(0.50, 1.01)
    for ax in axes:
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("Timely True Positive Rate (TPR > 30 ms)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.8, loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS_TT_DIR / "phystt_vs_r6_vs_fusion_roc.png", dpi=150)
    plt.close(fig)

    # --- Plot 5: S3_all2953 7-Window Progression & Era E1..E5 Stability ---
    p_s3 = ledger_dir / "S3_all2953_scored.jsonl.gz"
    if p_s3.exists():
        rows = _read_gz_jsonl(p_s3)
        fine_c = _compute_fine_chronological_curve(rows, deadline_ms=30.0)
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), dpi=150)
        if fine_c:
            x = np.arange(len(fine_c))
            axes[0].plot(x, [w["timely_auroc"] for w in fine_c], "o-", lw=2.2, color="#1f77b4", label="PhysTT AUROC")
            axes[0].plot(x, [w["operational_tpr"] for w in fine_c], "s-", lw=2.0, color="#2ca02c", label="PhysTT Op TPR (>30ms)")
            axes[0].plot(x, [w["fpr"] for w in fine_c], "^--", lw=1.8, color="#d62728", label="PhysTT FPR")
            if (fus_ledger_dir / "S3_all2953_scored.jsonl.gz").exists():
                frows = _read_gz_jsonl(fus_ledger_dir / "S3_all2953_scored.jsonl.gz")
                fc_f = _compute_fine_chronological_curve(frows, deadline_ms=30.0)
                if len(fc_f) == len(fine_c):
                    axes[0].plot(x, [w["timely_auroc"] for w in fc_f], "o:", lw=2.0, color="#003f5c", label="Fusion AUROC")
                    axes[0].plot(x, [w["operational_tpr"] for w in fc_f], "s:", lw=1.8, color="#006400", label="Fusion Op TPR")
            axes[0].axhline(0.20, color="red", ls=":", lw=1.1)
            axes[0].set_xticks(x)
            axes[0].set_xticklabels([w["window"] for w in fine_c], fontsize=8)
            axes[0].set_ylim(0.0, 1.06)
            axes[0].set_xlabel("Chronological EAST Shot Window (S3_all2953)")
            axes[0].set_ylabel("Rate / AUROC")
            axes[0].set_title("7-Window Chronological Progression (Shots 1 -> 2,953)")
            axes[0].grid(alpha=0.3)
            axes[0].legend(fontsize=7.5, loc="lower right")

        s3_eras = (final_res["streams"].get("S3_all2953", {}).get("metrics", {}).get("subgroups", {}).get("by_era")) or {}
        eras = sorted(s3_eras.keys())
        ex = np.arange(len(eras))
        axes[1].bar(ex - 0.18, [s3_eras[e]["operational_tpr"] or 0.0 for e in eras], 0.36, label="PhysTT Op TPR", color="#1f77b4")
        axes[1].bar(ex + 0.18, [s3_eras[e]["fpr"] or 0.0 for e in eras], 0.36, label="PhysTT FPR", color="#d62728")
        axes[1].axhline(0.20, color="red", ls="--", lw=1.2, label="20% FPR ceiling")
        axes[1].set_xticks(ex)
        axes[1].set_xticklabels(eras)
        axes[1].set_ylim(0.0, 1.05)
        axes[1].set_title("Era-by-Era Op TPR & FPR Across E1..E5 (S3_all2953)")
        axes[1].grid(axis="y", alpha=0.3)
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(PLOTS_TT_DIR / "phystt_chronology_7win_era.png", dpi=150)
        plt.close(fig)

    _write_phystt_report(
        final_res=final_res,
        dev_abl=dev_abl,
        s3_abl=s3_abl,
        gen_data=gen_data,
        fus_data=fus_data,
        r6_streams=r6_streams,
        r6_gen=r6_gen,
        round_name=round_name,
    )
    print(f"Generated publication plots in {PLOTS_TT_DIR} and report at {RESULTS_TT_DIR / 'PHYSTT_SOTA_REPORT.md'}", flush=True)


def _write_phystt_report(
    *,
    final_res: dict[str, Any],
    dev_abl: dict[str, Any],
    s3_abl: dict[str, Any],
    gen_data: dict[str, Any],
    fus_data: dict[str, Any],
    r6_streams: dict[str, dict[str, Any]],
    r6_gen: dict[str, Any],
    round_name: str,
) -> None:
    cfg = final_res["locked_config"]
    streams = final_res["streams"]
    sc = final_res["sota_scorecard"]
    cc = final_res["causality_check"]

    lines: list[str] = []
    lines.append(f"# `PhysTT-FastSlow` & Heterogeneous Dual-Family Fusion (`{round_name}`): RTX 3070 CUDA SOTA Report")
    lines.append("")
    lines.append(f"- **Architecture:** 6-Layer Physics-Informed Dual-Timescale Transfer Transformer (`PhysTT-FastSlow`, `d_model=64, n_heads=4, L=32`, `{CACHE_VERSION}`, `N_features={N_FEATURES}`): Frozen J-TEXT Backbone (L0–L2 + Block-2 `W_0`) + Layer 3 Delayed-Arrival Fast-Weight Bridge (`H=20ms` FIFO + Joseph-SPD `r=8` + Risk-Directed FiLM + Surprise, S0-only) + Layer 4 Inter-Shot Slow LoRA (`r=8, B=0`) + Layer 5 Multi-Horizon Monotone Skip Head + `{cfg['policy_name']}`")
    lines.append(f"- **Locked Config SHA-256:** `{final_res['locked_config_sha256']}`")
    lines.append(
        f"- **Strict Causality & Immutability Check:** cross-shot exact = `{cc['cross_shot_exact_match']}`, "
        f"intra-shot max diff = `{cc['intra_shot_max_diff']:.2e}`, fast hygiene violations = `{cc['fast_hygiene_violations']}`, "
        f"Frozen J-TEXT Backbone SHA-256 immutable = `{cc['frozen_backbone_immutable']}`, "
        f"exact component additivity err = `{cc['component_additivity_max_err']:.2e}`"
    )
    lines.append(f"- **Standalone `PhysTT-FastSlow` SOTA Scorecard:** **{sc['n_passed']} / {sc['n_total']} PASSED**")
    tree_partner = str(fus_data.get("tree_partner", "r6")) if fus_data else "r6"
    partner_tag = f"{tree_partner}_sota"
    fus_streams = (fus_data.get("streams") or {}) if fus_data else {}
    if fus_data:
        fsc = fus_data.get("sota_scorecard") or {}
        is_intra_causal = bool(fus_data.get("intra_shot_strictly_causal", False))
        is_adaptive = bool(fus_data.get("adaptive_weight", False))
        fus_scope = ", ".join(f"`{k}`" for k in fus_streams)
        if fus_data.get("reverse_EAST_to_JTEXT_TEST220"):
            fus_scope += ", & `EAST -> J-TEXT`"
        if is_intra_causal and is_adaptive:
            fus_label = "Strictly Causal Adaptive Dual-Family Waveform Fusion (Zero-Target-Tuning Hedge w_tt(k))"
            weight_desc = f"adaptive w_tt(k), w_init={fus_data.get('w_tt_init', 0.35):.2f} + PhysTree {partner_tag}"
        elif is_intra_causal:
            fus_label = "Strictly Causal Dual-Family Waveform Fusion"
            weight_desc = f"{fus_data['locked_weight_tt']:.2f} PhysTT + {fus_data['locked_weight_tree']:.2f} PhysTree {partner_tag}"
        else:
            fus_label = "Cross-Shot Causal Sealed-Ledger Fusion (shot-peak; NOT intra-shot strictly causal)"
            weight_desc = f"{fus_data['locked_weight_tt']:.2f} PhysTT + {fus_data['locked_weight_tree']:.2f} PhysTree {partner_tag}"
        lines.append(
            f"- **{fus_label} (`{weight_desc}`) Scorecard:** "
            f"**{fsc.get('n_passed', 0)} / {fsc.get('n_total', 0)} PASSED** (evaluated on {fus_scope})"
        )
    lines.append("")

    # Section 1: Head-to-Head Comparison: PhysTT-FastSlow vs PhysTree partner vs Dual-Family Fusion
    lines.append(f"## 1. Head-to-Head: `PhysTT-FastSlow` (Neural) vs. `PhysTree {partner_tag}` (GBDT) vs. Dual-Family Fusion")
    lines.append("")
    lines.append("| Stream | Model Family | Op TPR (>30ms) | FPR | Roll100 Max FPR | Timely AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead | JT Share |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|---:|---:|")
    if fus_data and bool(fus_data.get("intra_shot_strictly_causal", False)):
        fus_row_label = (
            "**Dual-Family Fusion (strict 5ms adaptive w_tt(k))**"
            if bool(fus_data.get("adaptive_weight", False))
            else "**Dual-Family Fusion (strict 5ms causal)**"
        )
    else:
        fus_row_label = "**Dual-Family Fusion (cross-shot ledger)**"
    for sname in ("S3_all2953", "S1_unseen2172", "S2_ext2593", "balanced360", "S4_test723_cold", "dev421"):
        for fam, src_map in (
            (f"PhysTree `{partner_tag}`", r6_streams),
            ("`PhysTT-FastSlow` (CUDA)", streams),
            (fus_row_label, fus_streams),
        ):
            if sname not in src_map:
                continue
            m = src_map[sname]["metrics"]
            rt = src_map[sname].get("runtime") or {}
            taf = m.get("tpr_at_fpr") or {}
            t_s = "/".join(
                f"{100.0 * taf[p]['tpr']:.1f}" if p in taf and taf[p].get("tpr") is not None else "na"
                for p in ("10%", "15%", "20%")
            )
            med = "n/a" if m.get("median_lead_ms") is None else f"{m['median_lead_ms']:.0f} ms"
            lines.append(
                f"| `{sname}` | {fam} | **{_fmt_pct(m.get('operational_tpr'))}** | {_fmt_pct(m.get('fpr'))} | "
                f"{_fmt_pct(m.get('rolling_100_max_fpr'))} | **{_fmt_f4(m.get('timely_auroc'))}** | "
                f"**{_fmt_f4(m.get('pauc10_shen'))}** | {t_s}% | {med} | {_fmt_pct(rt.get('mean_jtext_contribution_share'))} |"
            )
    lines.append("")

    # Section 2: Full Chronological `S3_all2953` & `dev421` 7-Rung Ablation (`R0..R5 + R5a`)
    for sec_title, abl_obj in (("2A. Full Chronological `S3_all2953` (2,953 shots) 7-Rung Ablation", s3_abl), ("2B. Development `dev421` 7-Rung Ablation", dev_abl)):
        steps = abl_obj.get("steps") or {}
        if not steps:
            continue
        lines.append(f"## {sec_title}")
        lines.append("")
        lines.append("| Rung | JT Core | L3 Fast Intra | L4 Slow LoRA | L5 Slow Head | Op TPR (>30ms) | FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | JT Share | Gap |")
        lines.append("|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---|---:|---:|")
        for rname, srow in steps.items():
            m = srow["metrics"]
            rt = srow["runtime"]
            scfg = srow["config"]
            taf = m.get("tpr_at_fpr") or {}
            t_s = "/".join(
                f"{100.0 * taf[p]['tpr']:.1f}" if p in taf and taf[p].get("tpr") is not None else "na"
                for p in ("10%", "15%", "20%")
            )
            lines.append(
                f"| `{rname}` | {'Yes' if scfg.get('use_jtext_core') else 'No'} | "
                f"{'Yes' if scfg.get('use_fast_intra') else 'No'} | "
                f"{'Yes' if scfg.get('use_slow_lora') else 'No'} | "
                f"{'Yes' if scfg.get('use_slow_head') else 'No'} | "
                f"**{_fmt_pct(m.get('operational_tpr'))}** | {_fmt_pct(m.get('fpr'))} | "
                f"**{_fmt_f4(m.get('timely_auroc'))}** | {_fmt_f4(m.get('pauc10_shen'))} | "
                f"{t_s}% | {_fmt_pct(rt.get('mean_jtext_contribution_share'))} | {_fmt_f4(rt.get('mean_train_vs_oof_auc_gap'))} |"
            )
        au = abl_obj.get("audit") or {}
        lines.append("")
        lines.append(
            f"- **Ablation Deltas:** `R5 - R0` = `{au.get('R5_vs_R0_dAUC', 0.0):+.4f}` AUC (`{100.0 * au.get('R5_vs_R0_dOpTPR', 0.0):+.2f} pp` OpTPR) | "
            f"**L3 Fast Intra solo (`R2 - R1`, 0 labels)** = `{au.get('Intra_solo_dAUC (R2-R1)', 0.0):+.4f}` AUC (`{100.0 * au.get('Intra_solo_dOpTPR (R2-R1)', 0.0):+.2f} pp` OpTPR) | "
            f"**L4 Inter-Shot RSI (`R3 - R1`)** = `{au.get('Inter_RSI_solo_dAUC (R3-R1)', 0.0):+.4f}` AUC | "
            f"**L3 Intra on top of Full R5 (`R5 - R5a`)** = `{au.get('Intra_on_top_R5_dAUC (R5-R5a)', 0.0):+.4f}` AUC (`{100.0 * au.get('Intra_on_top_R5_dOpTPR (R5-R5a)', 0.0):+.2f} pp` OpTPR)."
        )
        lines.append("")

    # Section 3: 7-Window Chronological Progression on `S3_all2953`
    fine_c = (streams.get("S3_all2953", {}).get("metrics", {}) or {}).get("fine_chronological_curve") or s3_abl.get("fine_chronological_curve") or []
    if fine_c:
        lines.append("## 3. Full Chronological `S3_all2953` 7-Window Progression (`Shots 1-20` -> `2001-2953`)")
        lines.append("")
        lines.append("| `S3_all2953` Window | D / N | PhysTT Op TPR | PhysTT FPR | PhysTT AUROC | PhysTT `pAUC10` |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for w in fine_c:
            lines.append(
                f"| `Shots {w['window']}` | {w['D']}/{w['N']} | **{_fmt_pct(w.get('operational_tpr'))}** | "
                f"{_fmt_pct(w.get('fpr'))} | **{_fmt_f4(w.get('timely_auroc'))}** | {_fmt_f4(w.get('pauc10_shen'))} |"
            )
        lines.append("")

    # Section 4: Full Locked Streams + Trimmed + Subgroup Honesty
    lines.append("## 4. All Locked `PhysTT-FastSlow` Streams (incl. `trim3s` & `warm_sup110`)")
    lines.append("")
    lines.append("| Stream | D / N | Op TPR (>30ms) | FPR | Roll100 Max FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead | Time | VRAM |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for sname, sdata in streams.items():
        m = sdata["metrics"]
        rt = sdata["runtime"]
        taf = m.get("tpr_at_fpr") or {}
        t_s = "/".join(
            f"{100.0 * taf[p]['tpr']:.1f}" if p in taf and taf[p].get("tpr") is not None else "na"
            for p in ("10%", "15%", "20%")
        )
        med = "n/a" if m.get("median_lead_ms") is None else f"{m['median_lead_ms']:.0f} ms"
        vram_s = f"{rt.get('cuda_vram_peak_mb', 0.0):.0f} MB"
        lines.append(
            f"| `{sname}` | {m['D']}/{m['N']} | **{_fmt_pct(m.get('operational_tpr'))}** | {_fmt_pct(m.get('fpr'))} | "
            f"{_fmt_pct(m.get('rolling_100_max_fpr'))} | **{_fmt_f4(m.get('timely_auroc'))}** | {_fmt_f4(m.get('pauc10_shen'))} | "
            f"{t_s}% | {med} | {rt.get('elapsed_sec', 0.0):.1f}s | {vram_s} |"
        )
        if sdata.get("trimmed_detectable_metrics"):
            dm = sdata["trimmed_detectable_metrics"]
            lines.append(
                f"| `{sname} [det>3.03s]` | {dm['D']}/{dm['N']} | **{_fmt_pct(dm.get('operational_tpr'))}** | {_fmt_pct(dm.get('fpr'))} | "
                f"{_fmt_pct(dm.get('rolling_100_max_fpr'))} | {_fmt_f4(dm.get('timely_auroc'))} | {_fmt_f4(dm.get('pauc10_shen'))} | — | — | — | — |"
            )
    lines.append("")

    for sname in ("S3_all2953", "S1_unseen2172"):
        if sname not in streams:
            continue
        m = streams[sname]["metrics"]
        lines.append(f"### Era & Provenance Breakdown (`{sname}`)")
        tv = (m.get("provenance_splits") or {}).get("TV_TEST_only")
        if tv:
            lines.append(
                f"- **`TV_TEST_only` (`{tv['D']}D / {tv['N']}N`):** Op TPR = **{_fmt_pct(tv.get('operational_tpr'))}**, "
                f"FPR = **{_fmt_pct(tv.get('fpr'))}**, AUROC = `{_fmt_f4(tv.get('timely_auroc'))}`, `pAUC10` = `{_fmt_f4(tv.get('pauc10_shen'))}`."
            )
        by_era = (m.get("subgroups") or {}).get("by_era") or {}
        if by_era:
            lines.append("")
            lines.append("| Era | D / N | Op TPR | FPR | AUROC | `pAUC10` |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for k, v in by_era.items():
                lines.append(
                    f"| `{k}` | {v['D']}/{v['N']} | {_fmt_pct(v.get('operational_tpr'))} | {_fmt_pct(v.get('fpr'))} | "
                    f"{_fmt_f4(v.get('timely_auroc'))} | {_fmt_f4(v.get('pauc10_shen'))} |"
                )
        lines.append("")

    # Section 5: Cross-Tokamak Generalization Proofs
    if gen_data:
        lines.append("## 5. Cross-Tokamak Generalization Proofs (Zero Retuning)")
        lines.append("")
        lines.append("### 5.1 Bidirectional Reverse Transfer (`EAST -> J-TEXT TEST220`, 0-Cold-Start)")
        lines.append("")
        lines.append("| Model & Deadline | Op TPR | FPR | AUROC | `pAUC10(Shen)` | `TPR@10/15/20%` | Med Lead |")
        lines.append("|---|---:|---:|---:|---:|---|---:|")
        for k, row in (gen_data.get("reverse_EAST_to_JTEXT_TEST220") or {}).items():
            m = row["metrics"]
            taf = m.get("tpr_at_fpr") or {}
            t_s = "/".join(
                f"{100.0 * taf[p]['tpr']:.1f}" if p in taf and taf[p].get("tpr") is not None else "na"
                for p in ("10%", "15%", "20%")
            )
            med = "n/a" if m.get("median_lead_ms") is None else f"{m['median_lead_ms']:.0f} ms"
            lines.append(
                f"| `PhysTT-FastSlow ({k})` | **{_fmt_pct(m.get('operational_tpr'))}** | {_fmt_pct(m.get('fpr'))} | "
                f"**{_fmt_f4(m.get('timely_auroc'))}** | {_fmt_f4(m.get('pauc10_shen'))} | {t_s}% | {med} |"
            )
        for k, row in (fus_data.get("reverse_EAST_to_JTEXT_TEST220") or {}).items():
            m = row["metrics"]
            taf = m.get("tpr_at_fpr") or {}
            t_s = "/".join(
                f"{100.0 * taf[p]['tpr']:.1f}" if p in taf and taf[p].get("tpr") is not None else "na"
                for p in ("10%", "15%", "20%")
            )
            med = "n/a" if m.get("median_lead_ms") is None else f"{m['median_lead_ms']:.0f} ms"
            lines.append(
                f"| **`Dual-Family Fusion ({k})`** | **{_fmt_pct(m.get('operational_tpr'))}** | {_fmt_pct(m.get('fpr'))} | "
                f"**{_fmt_f4(m.get('timely_auroc'))}** | **{_fmt_f4(m.get('pauc10_shen'))}** | {t_s}% | {med} |"
            )
        for k, row in (r6_gen.get("reverse_EAST_to_JTEXT_TEST220") or {}).items():
            if "frozen" in k:
                continue
            m = row["metrics"]
            lines.append(
                f"| `PhysTree {partner_tag} ({k})` | {_fmt_pct(m.get('operational_tpr'))} | {_fmt_pct(m.get('fpr'))} | "
                f"{_fmt_f4(m.get('timely_auroc'))} | {_fmt_f4(m.get('pauc10_shen'))} | — | — |"
            )
        lines.append("")

        lines.append("### 5.2 Stripped-Diagnostic Stress Test (`EAST balanced360`, Zero Retuning)")
        lines.append("")
        lines.append("| Diagnostic Config | Op TPR (>30ms) | FPR | AUROC | `pAUC10(Shen)` | `TPR@15/20%` |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for k, row in (gen_data.get("stripped_diagnostics_balanced360") or {}).items():
            m = row["metrics"]
            taf = m.get("tpr_at_fpr") or {}
            t_s = "/".join(
                f"{100.0 * taf[p]['tpr']:.1f}" if p in taf and taf[p].get("tpr") is not None else "na"
                for p in ("15%", "20%")
            )
            lines.append(
                f"| `{k}` | **{_fmt_pct(m.get('operational_tpr'))}** | {_fmt_pct(m.get('fpr'))} | "
                f"{_fmt_f4(m.get('timely_auroc'))} | {_fmt_f4(m.get('pauc10_shen'))} | {t_s}% |"
            )
        lines.append("")

    rel_dir = f"code/phys_sota/{RESULTS_TT_DIR.name}"
    lines.append("## 6. Sealed Artifacts & Publication Figures")
    lines.append("")
    lines.append(
        f"- **Plots:** `{rel_dir}/plots/phystt_r0_5_ablation.png`, "
        f"`{rel_dir}/plots/phystt_5x5_cross_pathway_attn.png`, "
        f"`{rel_dir}/plots/phystt_fast_slow_dynamics.png`, "
        f"`{rel_dir}/plots/phystt_vs_r6_vs_fusion_roc.png`, "
        f"`{rel_dir}/plots/phystt_chronology_7win_era.png`"
    )
    lines.append(
        f"- **SHA-256 Sealed Ledgers & Manifest:** `{rel_dir}/MANIFEST_{round_name}.json`, "
        f"`{rel_dir}/ledgers_{round_name}/`, `{rel_dir}/ledgers_{fus_data.get('round', f'fusion_{round_name}')}/`"
    )
    lines.append("")
    (RESULTS_TT_DIR / "PHYSTT_SOTA_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _max_era_fpr(metrics: dict[str, Any]) -> float | None:
    by_era = (metrics.get("subgroups") or {}).get("by_era") or {}
    vals = [float(v["fpr"]) for v in by_era.values() if v.get("fpr") is not None]
    return max(vals) if vals else None


def _reconstruct_fusion_cell_from_ledger(
    sname: str,
    cell_ledger_dir: Path,
    audit_meta: dict[int, dict[str, Any]],
    n_expected: int,
) -> dict[str, Any] | None:
    iss_p = cell_ledger_dir / f"{sname}_issued.jsonl.gz"
    sco_p = cell_ledger_dir / f"{sname}_scored.jsonl.gz"
    rt_p = cell_ledger_dir / f"{sname}_runtime.json"
    if not (iss_p.exists() and sco_p.exists() and rt_p.exists()):
        return None
    try:
        verify_sealed_ledger(iss_p, sco_p)
        recs = _read_gz_jsonl(sco_p)
    except (OSError, ValueError, RuntimeError, KeyError):
        return None
    if len(recs) != n_expected:
        return None
    m = evaluate_stream_sota(recs, deadline_ms=30.0, near_upper_ms=3000.0, audit_meta=audit_meta, rolling_window=100)
    m["early_slices"] = _compute_slice_metrics(recs, deadline_ms=30.0)
    m["deployment_curve"] = _compute_deployment_buckets(recs, deadline_ms=30.0)
    if len(recs) >= 1000:
        m["fine_chronological_curve"] = _compute_fine_chronological_curve(recs, deadline_ms=30.0)
    rt = json.loads(rt_p.read_text(encoding="utf-8"))
    return {
        "metrics": m,
        "runtime": rt,
        "ledger": {
            "issued_path": str(iss_p),
            "scored_path": str(sco_p),
            "issued_sha256": sha256(iss_p.read_bytes()).hexdigest(),
            "scored_sha256": sha256(sco_p.read_bytes()).hexdigest(),
            "n_records": len(recs),
        },
    }


def _load_tree_partner_assets(tree_partner: str) -> tuple[Path, Path]:
    if tree_partner == "r6b":
        tree_dir = _THIS_DIR / "results_r6b"
        tree_cfg_path = tree_dir / "locked_config_r6b.json"
        tree_ckpt_path = tree_dir / "checkpoints" / "r6_v1_jtext_transfer_foundation.joblib"
    else:
        tree_cfg_path = R6_LOCKED_CFG_JSON
        tree_ckpt_path = R6_CKPT_PATH
    if not tree_ckpt_path.exists() or not tree_cfg_path.exists():
        raise FileNotFoundError(
            f"{tree_partner} checkpoint/config not found at {tree_ckpt_path} / {tree_cfg_path}"
        )
    return tree_cfg_path, tree_ckpt_path


def stage_fusion_ablation(
    config_path: Path,
    *,
    round_name: str = "phystt_v7_sota",
    tree_partner: str = "r6b",
    w_tt_init: float | None = None,
    only_streams: set[str] | None = None,
    only_cells: Sequence[str] | None = None,
    include_standalone_tt: bool = True,
    resume: bool = True,
) -> dict[str, Any]:
    """Resumable dual-timescale fusion ablation across `FUSION_V7_ABLATION_CELLS` (default `S2_ext2593`)."""
    from phys_sota.transfer_model import TrueTransferFastSlowModel

    w_tt_init_val = float(OnlineHedgeConfig.v7_defaults().w_init) if w_tt_init is None else float(w_tt_init)

    tree_cfg_path, tree_ckpt_path = _load_tree_partner_assets(tree_partner)
    raw_tt_cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    tt_cfg = config_from_dict(raw_tt_cfg)
    tree_cfg_raw = json.loads(tree_cfg_path.read_text(encoding="utf-8"))

    cache = _make_feature_cache(enabled=True)
    tt_bundle = build_or_load_phystt_source(
        CKPT_TT_DIR, tag=tt_cfg.source_tag, model_overrides=tt_cfg.model_overrides, cache=cache
    )
    tree_foundation = TrueTransferFastSlowModel.load(tree_ckpt_path)
    splits_east = load_east_splits()
    audit_meta = build_east_audit_table()

    streams_list = [s for s in ("S2_ext2593", "S1_unseen2172", "S3_all2953", "S4_test723_cold", "balanced360", "dev421")
                    if (only_streams is None and s == "S2_ext2593") or (only_streams is not None and s in only_streams)]
    if not streams_list:
        raise ValueError(f"No valid streams selected from only_streams={only_streams!r}")

    default_cell_order = (
        "A0_base",
        "A5_fusion_w_only_frozen_net",
        "A1b_intra_w_only",
        "A1a_intra_neural_only",
        "A1_intra_only",
        "A2_inter_only",
        "A4_neural_only_fixed_w",
        "A3_full_dual",
    )
    if only_cells is not None:
        cells_to_run = [c for c in only_cells if c]
        for c in cells_to_run:
            if c not in FUSION_V7_ABLATION_CELLS:
                raise ValueError(f"Unknown ablation cell {c!r}; valid={tuple(FUSION_V7_ABLATION_CELLS)}")
    else:
        cells_to_run = list(default_cell_order)

    ablation_ledger_root = RESULTS_TT_DIR / f"ledgers_ablation_{tree_partner}_{round_name}"
    ablation_cache_root = RESULTS_TT_DIR / f"ablation_cache_{tree_partner}_{round_name}"
    standalone_ledger_dir = RESULTS_TT_DIR / f"ledgers_{round_name}"
    ablation_ledger_root.mkdir(parents=True, exist_ok=True)
    ablation_cache_root.mkdir(parents=True, exist_ok=True)
    standalone_ledger_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== Stage Fusion Ablation [{round_name} + {tree_partner}] streams={streams_list} "
        f"cells={cells_to_run} ===",
        flush=True,
    )

    partner_streams = _load_r6_metrics_map(tree_partner)
    results_by_stream: dict[str, Any] = {}

    for sname in streams_list:
        sids = splits_east[sname]
        standalone_entry: dict[str, Any] | None = None
        if include_standalone_tt:
            rebuilt = (
                _reconstruct_stream_from_sealed_ledger(
                    sname, tt_cfg, None, None, standalone_ledger_dir, audit_meta
                )
                if resume
                else None
            )
            if rebuilt is not None and rebuilt["runtime"]["n_eval_shots"] == len(sids):
                standalone_entry = rebuilt
                print("  [RESUMED] " + compact_line(f"Standalone PhysTT {sname}", rebuilt["metrics"], rebuilt["runtime"]), flush=True)
            else:
                d_st = tt_cfg.serialize()
                d_st["name"] = f"{tt_cfg.name}__{sname}"
                eng_st = PhysTTSotaEngine(tt_bundle, config_from_dict(d_st), cache=cache)
                res_st = eng_st.run_stream(
                    sids,
                    audit_meta=audit_meta,
                    ledger_stem=standalone_ledger_dir / sname,
                    progress_every=250 if len(sids) >= 1000 else 0,
                )
                linfo_st = res_st["ledger"]
                assert linfo_st is not None
                verify_sealed_ledger(Path(linfo_st["issued_path"]), Path(linfo_st["scored_path"]))
                save_json(standalone_ledger_dir / f"{sname}_runtime.json", res_st["runtime"])
                standalone_entry = {
                    "config_sha256": res_st["config_sha256"],
                    "metrics": res_st["metrics"],
                    "runtime": res_st["runtime"],
                    "ledger": linfo_st,
                }
                print("  " + compact_line(f"Standalone PhysTT {sname}", res_st["metrics"], res_st["runtime"]), flush=True)
                print_subgroup_brief(res_st["metrics"])
                _clear_cuda()

        for cname in cells_to_run:
            cell_led_dir = ablation_ledger_root / cname
            cell_led_dir.mkdir(parents=True, exist_ok=True)
            cpath = ablation_cache_root / f"{sname}__{cname}.json"

            resumed = (
                _reconstruct_fusion_cell_from_ledger(sname, cell_led_dir, audit_meta, len(sids))
                if resume
                else None
            )
            if resumed is not None:
                save_json(cpath, resumed)
                print("  [RESUMED] " + compact_line(f"{sname}:{cname}", resumed["metrics"], resumed["runtime"]), flush=True)
                continue

            r_cell = _run_fusion_stream(
                tree_foundation,
                tree_cfg_raw,
                tt_bundle,
                tt_cfg,
                sids,
                stream_name=f"{sname}_{cname}",
                w_tt_init=w_tt_init_val,
                weight_mode="dual_timescale_intra_inter",
                ablation_cell=cname,
                audit_meta=audit_meta,
                cache=cache,
                ledger_stem=cell_led_dir / sname,
                progress_every=250 if len(sids) >= 1000 else 0,
            )
            save_json(cell_led_dir / f"{sname}_runtime.json", r_cell["runtime"])
            entry = {
                "ablation_cell": cname,
                "switches": dict(FUSION_V7_ABLATION_CELLS[cname]),
                "metrics": r_cell["metrics"],
                "runtime": r_cell["runtime"],
                "ledger": r_cell["ledger"],
            }
            save_json(cpath, entry)
            print("  " + compact_line(f"{sname}:{cname}", r_cell["metrics"], r_cell["runtime"]), flush=True)
            print_subgroup_brief(r_cell["metrics"])
            _clear_cuda()

        # Merge all completed cells on disk for this stream
        merged_cells: dict[str, Any] = {}
        for cname in default_cell_order:
            cell_led_dir = ablation_ledger_root / cname
            rebuilt = _reconstruct_fusion_cell_from_ledger(sname, cell_led_dir, audit_meta, len(sids))
            if rebuilt is not None:
                rebuilt["ablation_cell"] = cname
                rebuilt["switches"] = dict(FUSION_V7_ABLATION_CELLS[cname])
                merged_cells[cname] = rebuilt
                continue
            cpath = ablation_cache_root / f"{sname}__{cname}.json"
            if cpath.exists():
                merged_cells[cname] = json.loads(cpath.read_text(encoding="utf-8"))

        results_by_stream[sname] = {
            "n_shots": len(sids),
            "partner_phystree": partner_streams.get(sname),
            "standalone_phystt": standalone_entry,
            "cells": merged_cells,
        }

    # Build clean S2_ext2593 summary JSON when S2_ext2593 is present
    payload: dict[str, Any] = {
        "round": round_name,
        "arch": ACTIVE_ARCH,
        "tree_partner": tree_partner,
        "w_tt_init": float(w_tt_init_val),
        "locked_config": tt_cfg.serialize(),
        "locked_config_sha256": tt_cfg.config_sha256(),
        "cell_definitions": FUSION_V7_ABLATION_CELLS,
        "streams": results_by_stream,
        "rss_mb": _rss_mb(),
    }
    if "S2_ext2593" in results_by_stream:
        s2_block = results_by_stream["S2_ext2593"]
        s2_out = {
            "stream": "S2_ext2593",
            "n_shots": s2_block["n_shots"],
            "round": round_name,
            "arch": ACTIVE_ARCH,
            "tree_partner": tree_partner,
            "w_tt_init": float(w_tt_init_val),
            "locked_config": tt_cfg.serialize(),
            "locked_config_sha256": tt_cfg.config_sha256(),
            "cell_definitions": FUSION_V7_ABLATION_CELLS,
            "partner_phystree_r6b": s2_block["partner_phystree"],
            "standalone_phystt_v7": s2_block["standalone_phystt"],
            "cells": s2_block["cells"],
            "rss_mb": _rss_mb(),
        }
        s2_json = RESULTS_TT_DIR / "s2_ext2593_ablation_v7.json"
        save_json(s2_json, s2_out)
        print(f"Saved S2_ext2593 fusion ablation summary to {s2_json}", flush=True)
    else:
        save_json(RESULTS_TT_DIR / f"fusion_ablation_{round_name}.json", payload)
    return payload


def stage_s2_r0_5_v7(
    config_path: Path,
    *,
    round_name: str = "phystt_v7_sota",
    only_rungs: Sequence[str] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Suite 2: Full 7-Rung `PhysTT-v7` standalone ablation (`R0..R5 + R5a`) on `S2_ext2593`."""
    raw_cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    base_cfg = config_from_dict(raw_cfg)
    cache = _make_feature_cache(enabled=True)
    bundle = build_or_load_phystt_source(
        CKPT_TT_DIR, tag=base_cfg.source_tag, model_overrides=base_cfg.model_overrides, cache=cache
    )
    splits = load_east_splits()
    sids = splits["S2_ext2593"]
    audit_meta = build_east_audit_table()
    rung_cache_dir = RESULTS_TT_DIR / f"r0_5_s2_cache_{round_name}"
    rung_cache_dir.mkdir(parents=True, exist_ok=True)
    ledger_dir = RESULTS_TT_DIR / f"ledgers_{round_name}"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    variants = build_phystt_r0_5_variants(base_cfg)
    allowed_rungs = set(only_rungs) if only_rungs is not None else None

    print(
        f"\n=== Suite 2: 7-Rung R0..R5 (+R5a) PhysTT-v7 Ablation on S2_ext2593 ({len(sids)} shots) ===",
        flush=True,
    )
    step_res: dict[str, Any] = {}
    for label, vcfg in variants:
        cpath = rung_cache_dir / f"S2_ext2593__{label}.json"
        if resume and cpath.exists():
            entry = json.loads(cpath.read_text(encoding="utf-8"))
            step_res[label] = entry
            print("  [RESUMED] " + compact_line(f"S2:{label}", entry["metrics"], entry["runtime"]), flush=True)
            continue
        if resume and label == "R5_full_phystt":
            rebuilt = _reconstruct_stream_from_sealed_ledger(
                "S2_ext2593", base_cfg, None, None, ledger_dir, audit_meta
            )
            if rebuilt is not None and rebuilt["runtime"]["n_eval_shots"] == len(sids):
                entry = {
                    "config": vcfg.serialize(),
                    "config_sha256": vcfg.config_sha256(),
                    "metrics": rebuilt["metrics"],
                    "runtime": rebuilt["runtime"],
                    "ledger": rebuilt["ledger"],
                }
                step_res[label] = entry
                save_json(cpath, entry)
                print("  [REUSED LEDGER] " + compact_line(f"S2:{label}", entry["metrics"], entry["runtime"]), flush=True)
                continue
        if allowed_rungs is not None and label not in allowed_rungs:
            continue

        eng = PhysTTSotaEngine(bundle, vcfg, cache=cache)
        lstem = (ledger_dir / "S2_ext2593") if label == "R5_full_phystt" else None
        res = eng.run_stream(sids, audit_meta=audit_meta, ledger_stem=lstem, progress_every=250)
        if lstem is not None and res["ledger"] is not None:
            verify_sealed_ledger(Path(res["ledger"]["issued_path"]), Path(res["ledger"]["scored_path"]))
            save_json(ledger_dir / "S2_ext2593_runtime.json", res["runtime"])
        entry = {
            "config": res["config"],
            "config_sha256": res["config_sha256"],
            "metrics": res["metrics"],
            "runtime": res["runtime"],
            "ledger": res["ledger"],
        }
        step_res[label] = entry
        save_json(cpath, entry)
        print("  " + compact_line(f"S2:{label}", entry["metrics"], entry["runtime"]), flush=True)
        _clear_cuda()

    ordered_steps = {label: step_res[label] for label, _ in variants if label in step_res}
    audit = audit_phystt_r0_5_bars(ordered_steps, "S2_ext2593")
    out = {
        "round": round_name,
        "arch": ACTIVE_ARCH,
        "stream": "S2_ext2593",
        "n_shots": len(sids),
        "locked_config_sha256": base_cfg.config_sha256(),
        "steps": ordered_steps,
        "R5_full_phystt_v7": ordered_steps.get("R5_full_phystt"),
        "audit": audit,
        "rss_mb": _rss_mb(),
    }
    out_p = RESULTS_TT_DIR / "s2_ext2593_phystt_v7_r0_5.json"
    save_json(out_p, out)
    print(f"Saved S2_ext2593 Suite 2 7-rung ablation to {out_p}", flush=True)
    return out


def stage_v7_s2_plots_and_report(*, round_name: str = "phystt_v7_sota") -> None:
    """Generate publication plots and `PHYSTT_V7_S2_REPORT.md` (and master report if baselines exist)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    PLOTS_TT_DIR.mkdir(parents=True, exist_ok=True)
    abl_path = RESULTS_TT_DIR / "s2_ext2593_ablation_v7.json"
    if not abl_path.exists():
        raise FileNotFoundError(f"Missing {abl_path}; run --stage fusion_ablation first")
    abl = json.loads(abl_path.read_text(encoding="utf-8"))
    cells: dict[str, Any] = abl.get("cells") or {}
    r6b_entry = abl.get("partner_phystree_r6b") or _load_r6_metrics_map("r6b").get("S2_ext2593") or {}
    st_v7 = abl.get("standalone_phystt_v7") or {}

    r05_path = RESULTS_TT_DIR / "s2_ext2593_phystt_v7_r0_5.json"
    r05_data = json.loads(r05_path.read_text(encoding="utf-8")) if r05_path.exists() else {}
    if not st_v7 and r05_data.get("steps", {}).get("R5_full_phystt"):
        st_v7 = r05_data["steps"]["R5_full_phystt"]

    v6_json = _THIS_DIR / "results_transformer_v6" / "locked_results_phystt_v6_sota.json"
    v6_s2 = (json.loads(v6_json.read_text(encoding="utf-8")).get("streams") or {}).get("S2_ext2593", {}) if v6_json.exists() else {}
    v6_fus_json = _THIS_DIR / "results_transformer_v6" / "fusion_results_r6b_phystt_v6_sota_adaptive.json"
    v6_fus_s2 = (json.loads(v6_fus_json.read_text(encoding="utf-8")).get("streams") or {}).get("S2_ext2593", {}) if v6_fus_json.exists() else {}

    cell_order = [
        c
        for c in (
            "A0_base",
            "A1a_intra_neural_only",
            "A1b_intra_w_only",
            "A1_intra_only",
            "A2_inter_only",
            "A4_neural_only_fixed_w",
            "A5_fusion_w_only_frozen_net",
            "A3_full_dual",
        )
        if c in cells
    ]

    # Plot 1: Suite 1 Fusion Decoupling Ablation Bars
    if cell_order:
        fig, ax = plt.subplots(figsize=(12.8, 5.2), dpi=160)
        x = np.arange(len(cell_order))
        w = 0.19
        op_tprs = [float(cells[c]["metrics"].get("operational_tpr") or 0.0) for c in cell_order]
        fprs = [float(cells[c]["metrics"].get("fpr") or 0.0) for c in cell_order]
        aucs = [float(cells[c]["metrics"].get("timely_auroc") or 0.0) for c in cell_order]
        p10s = [float(cells[c]["metrics"].get("pauc10_shen") or 0.0) for c in cell_order]
        ax.bar(x - 1.5 * w, op_tprs, w, label="OpTPR (>30ms)", color="#2ca02c")
        ax.bar(x - 0.5 * w, fprs, w, label="FPR", color="#d62728")
        ax.bar(x + 0.5 * w, aucs, w, label="Timely AUROC", color="#1f77b4")
        ax.bar(x + 1.5 * w, p10s, w, label="pAUC10 (Shen)", color="#ff7f0e")
        for xi, tv, fv in zip(x, op_tprs, fprs):
            ax.text(xi - 1.5 * w, tv + 0.012, f"{100*tv:.1f}%", ha="center", va="bottom", fontsize=7.0, rotation=90)
            ax.text(xi - 0.5 * w, fv + 0.012, f"{100*fv:.1f}%", ha="center", va="bottom", fontsize=7.0, rotation=90)
        ax.axhline(0.165, color="#d62728", ls=":", lw=1.0, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(cell_order, fontsize=8.0, rotation=15, ha="right")
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Metric Value")
        ax.set_title("S2_ext2593 (2,593 EAST Shots) Dual-Timescale Fusion Decoupling Ablation (PhysTT-v7 + PhysTree r6b)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower left")
        fig.tight_layout()
        fig.savefig(PLOTS_TT_DIR / "s2_ext2593_fusion_ablation_v7.png", dpi=160)
        plt.close(fig)

    # Plot 2: w_tt(k, t) Trajectory & Era E1..E5 Stability
    led_root = RESULTS_TT_DIR / f"ledgers_ablation_{abl.get('tree_partner', 'r6b')}_{round_name}"
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), dpi=160)
    for cname, col in (
        ("A2_inter_only", "#ff7f0e"),
        ("A5_fusion_w_only_frozen_net", "#1f77b4"),
        ("A3_full_dual", "#2ca02c"),
    ):
        iss_p = led_root / cname / "S2_ext2593_issued.jsonl.gz"
        if not iss_p.exists():
            continue
        irows = _read_gz_jsonl(iss_p)
        ranks = np.asarray([int(r["rank"]) for r in irows], dtype=np.int64)
        w_tt_def = float(abl.get("w_tt_init", 0.30))
        w_inter = np.asarray([float(r.get("w_tt_inter_locked", r.get("w_tt_locked", w_tt_def))) for r in irows], dtype=np.float64)
        w_intra_m = np.asarray([float(r.get("w_tt_intra_mean", r.get("w_tt_locked", w_tt_def))) for r in irows], dtype=np.float64)
        axes[0].plot(ranks, w_inter, lw=2.0, color=col, label=f"{cname} w_inter(k)")
        if cname == "A3_full_dual":
            w_lo = np.asarray([float(r.get("w_tt_intra_min", w_m)) for r, w_m in zip(irows, w_intra_m)], dtype=np.float64)
            w_hi = np.asarray([float(r.get("w_tt_intra_max", w_m)) for r, w_m in zip(irows, w_intra_m)], dtype=np.float64)
            axes[0].fill_between(ranks, w_lo, w_hi, color=col, alpha=0.14, label="A3 5ms intra [min,max]")
    axes[0].set_ylim(0.0, 0.72)
    axes[0].set_xlabel("Chronological Shot Rank k (S2_ext2593)")
    axes[0].set_ylabel("Pre-Reveal Fusion Weight w_tt")
    axes[0].set_title("Pre-Reveal Dual-Timescale w_tt(k, t) Trajectory (2,593 Shots)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7.8, loc="upper right")

    a3_eras = ((cells.get("A3_full_dual") or {}).get("metrics", {}).get("subgroups", {}).get("by_era")) or {}
    r6b_eras = ((r6b_entry.get("metrics") or {}).get("subgroups", {}).get("by_era")) or {}
    eras = sorted(set(a3_eras.keys()) | set(r6b_eras.keys()))
    if eras:
        ex = np.arange(len(eras))
        if r6b_eras:
            axes[1].bar(ex - 0.25, [float((r6b_eras.get(e) or {}).get("operational_tpr") or 0.0) for e in eras], 0.22, label="r6b OpTPR", color="#7f7f7f")
        if a3_eras:
            axes[1].bar(ex - 0.02, [float((a3_eras.get(e) or {}).get("operational_tpr") or 0.0) for e in eras], 0.22, label="Fusion A3 OpTPR", color="#2ca02c")
            axes[1].bar(ex + 0.22, [float((a3_eras.get(e) or {}).get("fpr") or 0.0) for e in eras], 0.22, label="Fusion A3 FPR", color="#d62728")
        axes[1].axhline(0.20, color="red", ls="--", lw=1.1, label="20% FPR ceiling")
        axes[1].set_xticks(ex)
        axes[1].set_xticklabels(eras)
        axes[1].set_ylim(0.0, 1.05)
        axes[1].set_title("Era-by-Era OpTPR & FPR on S2_ext2593")
        axes[1].grid(axis="y", alpha=0.3)
        axes[1].legend(fontsize=7.8)
    fig.tight_layout()
    fig.savefig(PLOTS_TT_DIR / "s2_ext2593_w_tt_trajectory_v7.png", dpi=160)
    plt.close(fig)

    # Plot 3: ROC & Low-FPR Zoom
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=160)
    roc_sources: list[tuple[str, Path, dict[str, Any], str, str]] = [
        ("PhysTree r6b_sota", R6B_LEDGER_DIR / "S2_ext2593_scored.jsonl.gz", r6b_entry.get("metrics") or {}, "#7f7f7f", ":"),
        ("PhysTT-v6 (SOTA)", _THIS_DIR / "results_transformer_v6" / "ledgers_phystt_v6_sota" / "S2_ext2593_scored.jsonl.gz", v6_s2.get("metrics") or {}, "#9467bd", "-."),
        ("Fusion v6 (adaptive)", _THIS_DIR / "results_transformer_v6" / "ledgers_fusion_r6b_phystt_v6_sota_adaptive" / "S2_ext2593_scored.jsonl.gz", v6_fus_s2.get("metrics") or {}, "#ff7f0e", "--"),
        ("PhysTT-v7 (R5 standalone)", RESULTS_TT_DIR / f"ledgers_{round_name}" / "S2_ext2593_scored.jsonl.gz", st_v7.get("metrics") or {}, "#1f77b4", "-"),
        ("Fusion v7 (A3_full_dual)", led_root / "A3_full_dual" / "S2_ext2593_scored.jsonl.gz", (cells.get("A3_full_dual") or {}).get("metrics") or {}, "#2ca02c", "-"),
    ]
    for lbl, sco_p, met, col, ls in roc_sources:
        if not sco_p.exists():
            continue
        rows = _read_gz_jsonl(sco_p)
        if not rows:
            continue
        fpr_c, tpr_c, _ = roc_curve([bool(r["is_disrupt"]) for r in rows], [float(r["timely_peak"]) for r in rows])
        auc_v = met.get("timely_auroc") or 0.0
        p10_v = met.get("pauc10_shen") or 0.0
        for ax in axes:
            ax.plot(fpr_c, tpr_c, lw=2.2 if "v7" in lbl else 1.7, ls=ls, color=col, label=f"{lbl} (AUC={auc_v:.4f}, p10={p10_v:.3f})")
    axes[1].set_xlim(0.0, 0.25)
    axes[1].set_ylim(0.55, 1.01)
    axes[0].set_title("S2_ext2593 Full Timely ROC (>30 ms)")
    axes[1].set_title("S2_ext2593 Low-FPR Zoom [0, 0.25]")
    for ax in axes:
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("Timely True Positive Rate (>30 ms)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS_TT_DIR / "s2_ext2593_roc_comparison_v7.png", dpi=160)
    plt.close(fig)

    # Plot 4: Suite 2 7-Rung PhysTT-v7 Ablation (if present)
    r05_steps = r05_data.get("steps") or {}
    if r05_steps:
        step_order = [
            ("R0_east_only", "R0\nEAST-Only"),
            ("R1_jtext_frozen", "R1\nFrozen JT"),
            ("R2_jtext_plus_intra_only", "R2\n+IntraV7/TTT"),
            ("R3_jtext_plus_rsi_inter_only", "R3\n+LoRA RSI"),
            ("R4_jtext_intra_plus_rsi_head_only", "R4\nIntra+Head"),
            ("R5a_full_no_intra", "R5a\nNo-Intra"),
            ("R5_full_phystt", "R5\nPhysTT-v7"),
        ]
        keys = [k for k, _ in step_order if k in r05_steps]
        lbls = [lbl for k, lbl in step_order if k in r05_steps]
        if keys:
            fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
            x = np.arange(len(keys))
            w = 0.20
            ax.bar(x - 1.5 * w, [r05_steps[k]["metrics"]["operational_tpr"] or 0.0 for k in keys], w, label="OpTPR (>30ms)", color="#2ca02c")
            ax.bar(x - 0.5 * w, [r05_steps[k]["metrics"]["fpr"] or 0.0 for k in keys], w, label="FPR", color="#d62728")
            ax.bar(x + 0.5 * w, [r05_steps[k]["metrics"]["timely_auroc"] or 0.0 for k in keys], w, label="AUROC", color="#1f77b4")
            ax.bar(x + 1.5 * w, [r05_steps[k]["metrics"]["pauc10_shen"] or 0.0 for k in keys], w, label="pAUC10", color="#ff7f0e")
            ax.set_xticks(x)
            ax.set_xticklabels(lbls, fontsize=8.0)
            ax.set_ylim(0.0, 1.08)
            ax.set_title("Suite 2: PhysTT-v7 Standalone 7-Rung Ablation on S2_ext2593 (2,593 EAST Shots)")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8.0, loc="lower left")
            fig.tight_layout()
            fig.savefig(PLOTS_TT_DIR / "s2_ext2593_phystt_v7_r0_5.png", dpi=160)
            plt.close(fig)

    # Markdown Report: PHYSTT_V7_S2_REPORT.md
    def _row_cells(label: str, entry: dict[str, Any], extra: str = "") -> str:
        m = entry.get("metrics") or {}
        rt = entry.get("runtime") or {}
        taf = m.get("tpr_at_fpr") or {}
        t_s = "/".join(
            f"{100.0 * taf[p]['tpr']:.1f}" if p in taf and taf[p].get("tpr") is not None else "na"
            for p in ("10%", "15%", "20%")
        )
        m_era = _max_era_fpr(m)
        n_par = rt.get("intra_ttt_n_params_updated_max", 0)
        l2_m = rt.get("intra_ttt_delta_l2_norm_mean", 0.0)
        w_m = rt.get("w_tt_intra_mean_across_shots", rt.get("weight_tt"))
        w_s = "—" if w_m is None else f"{float(w_m):.3f}"
        return (
            f"| {label} | **{_fmt_pct(m.get('operational_tpr'))}** | {_fmt_pct(m.get('fpr'))} | "
            f"{_fmt_pct(m_era)} | **{_fmt_f4(m.get('timely_auroc'))}** | {_fmt_f4(m.get('pauc10_shen'))} | "
            f"{t_s}% | {w_s} | {int(n_par)} | {float(l2_m):.4f} | {rt.get('elapsed_sec', 0.0):.1f}s{extra} |"
        )

    lines: list[str] = [
        f"# PhysTT-v7 & Dual-Timescale Fusion (`{round_name}`) — `S2_ext2593` (2,593 EAST Shots) Report",
        "",
        "- **Scope:** Strictly `S2_ext2593` (1,018 disruptive / 1,575 non-disruptive EAST discharges, `>30 ms` exact `Decimal` lead, `T6_smooth_oof_logit_pid`).",
        f"- **Locked Config SHA-256:** `{abl.get('locked_config_sha256')}`",
        f"- **Tree Partner:** `{abl.get('tree_partner', 'r6b')}_sota` (`tree_model.use_fast_intra=False` in v7.1 fusion isolation) | **Weighter:** `DualTimescaleFusionWeighter` (`OnlineHedgeConfig.v7_defaults()`, `w_init={abl.get('w_tt_init', 0.30):.2f}`, safe-shot causal scale standardization)",
        "",
        "## 1. Head-to-Head on `S2_ext2593`: `PhysTree r6b_sota` vs `PhysTT-v6` vs `PhysTT-v7` vs `Fusion v7 (A3_full_dual)`",
        "",
        "| Model | OpTPR (>30ms) | FPR | MaxEraFPR | AUROC | `pAUC10` | `TPR@10/15/20%` | `w_tt` | `TTT Params` | `TTT ||dW||_2` | Time |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    if r6b_entry:
        lines.append(_row_cells("`PhysTree r6b_sota`", r6b_entry))
    if v6_s2:
        lines.append(_row_cells("`PhysTT-v6` (CUDA)", v6_s2))
    if v6_fus_s2:
        lines.append(_row_cells("`Fusion v6` (adaptive)", v6_fus_s2))
    if st_v7:
        lines.append(_row_cells("**`PhysTT-v7` (R5 standalone)**", st_v7))
    if "A3_full_dual" in cells:
        lines.append(_row_cells("**`Fusion v7 A3_full_dual`**", cells["A3_full_dual"]))

    lines.extend([
        "",
        "## 2. Suite 1 — Unified Fusion Decoupling Ablation (`S2_ext2593`)",
        "",
        "| Cell | `intra_net` | `inter_net` | `w_intra` | `w_inter` | OpTPR (>30ms) | FPR | MaxEraFPR | AUROC | `pAUC10` | `TPR@10/15/20%` | `w_tt_inter->intra` | `TTT Params` | `TTT ||dW||_2` |",
        "|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---|---|---:|---:|",
    ])
    for cname in cell_order:
        c = cells[cname]
        sw = c.get("switches") or FUSION_V7_ABLATION_CELLS.get(cname, {})
        m = c.get("metrics") or {}
        rt = c.get("runtime") or {}
        taf = m.get("tpr_at_fpr") or {}
        t_s = "/".join(
            f"{100.0 * taf[p]['tpr']:.1f}" if p in taf and taf[p].get("tpr") is not None else "na"
            for p in ("10%", "15%", "20%")
        )
        wi_m = rt.get("w_tt_inter_mean", abl.get("w_tt_init", 0.30))
        w5_m = rt.get("w_tt_intra_mean_across_shots", wi_m)
        lines.append(
            f"| `{cname}` | {'T' if sw.get('force_use_fast_intra') else 'F'} | "
            f"{'T' if sw.get('force_use_slow_inter') else 'F'} | "
            f"{'T' if sw.get('use_intra_weight') else 'F'} | "
            f"{'T' if sw.get('use_inter_weight') else 'F'} | "
            f"**{_fmt_pct(m.get('operational_tpr'))}** | {_fmt_pct(m.get('fpr'))} | "
            f"{_fmt_pct(_max_era_fpr(m))} | **{_fmt_f4(m.get('timely_auroc'))}** | "
            f"{_fmt_f4(m.get('pauc10_shen'))} | {t_s}% | {float(wi_m):.3f}->{float(w5_m):.3f} | "
            f"{int(rt.get('intra_ttt_n_params_updated_max', 0))} | {float(rt.get('intra_ttt_delta_l2_norm_mean', 0.0)):.4f} |"
        )

    if r05_steps:
        lines.extend([
            "",
            "## 3. Suite 2 — `PhysTT-v7` Standalone 7-Rung Ablation (`S2_ext2593`)",
            "",
            "| Rung | OpTPR (>30ms) | FPR | MaxEraFPR | AUROC | `pAUC10` | `TPR@10/15/20%` | `w_tt` | `TTT Params` | `TTT ||dW||_2` | Time |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
        ])
        for rname, srow in r05_steps.items():
            lines.append(_row_cells(f"`{rname}`", srow))

    lines.extend([
        "",
        "## 4. Causality & Ledger Integrity",
        "",
        "- All sealed pre-reveal `issued.jsonl.gz` records pass `verify_sealed_ledger`, zero forbidden keys, and pre-reveal locking of `(w_inter_k, sigma_tree_k, sigma_tt_k)`.",
        "- **Artifacts:** `s2_ext2593_ablation_v7.json`, `s2_ext2593_phystt_v7_r0_5.json`, `plots/s2_ext2593_*.png`.",
    ])
    report_path = RESULTS_TT_DIR / "PHYSTT_V7_S2_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Optional master report if s2_all_methods_baselines.json exists
    base_json = RESULTS_TT_DIR / "s2_all_methods_baselines.json"
    if base_json.exists():
        bdata = json.loads(base_json.read_text(encoding="utf-8"))
        bmethods = bdata.get("all_methods") or bdata.get("methods") or bdata.get("results") or {}
        if isinstance(bmethods, dict) and bmethods:
            mlines: list[str] = [
                "# `S2_ext2593` (2,593 EAST Shots) Master Benchmark Report — All Methods & Ablations",
                "",
                "## 1. All Methods Comparison (`S2_ext2593`: 1,018D / 1,575N, >30 ms)",
                "",
                "| Method / Variant | Category | OpTPR (>30ms) | FPR | Roll100 MaxFPR | MaxEraFPR | AUROC | `pAUC10` | `TPR@10/15/20%` | Med Lead |",
                "|---|---|---:|---:|---:|---:|---:|---:|---|---:|",
            ]
            combined_rows: list[tuple[str, str, dict[str, Any]]] = []
            for mname, mrow in bmethods.items():
                met = mrow.get("metrics") or mrow
                cat = str(mrow.get("category", "baseline"))
                combined_rows.append((mname, cat, met))
            for lbl, ent in (
                ("PhysTT-v7 (R5 standalone)", st_v7),
                ("Fusion v7 (A3_full_dual)", cells.get("A3_full_dual") or {}),
            ):
                if ent:
                    combined_rows.append((f"**{lbl}**", "v7_sota", ent.get("metrics") or {}))
            combined_rows.sort(
                key=lambda x: (
                    float(x[2].get("operational_tpr") or -1.0),
                    float(x[2].get("timely_auroc") or -1.0),
                ),
                reverse=True,
            )
            for mname, cat, met in combined_rows:
                taf = met.get("tpr_at_fpr") or {}
                t10 = met.get("tpr_at_10pct") if "tpr_at_10pct" in met else (taf.get("10%") or {}).get("tpr")
                t15 = met.get("tpr_at_15pct") if "tpr_at_15pct" in met else (taf.get("15%") or {}).get("tpr")
                t20 = met.get("tpr_at_20pct") if "tpr_at_20pct" in met else (taf.get("20%") or {}).get("tpr")
                t_s = "/".join("na" if v is None else f"{100.0 * float(v):.1f}" for v in (t10, t15, t20))
                m_era = met.get("max_era_fpr") if met.get("max_era_fpr") is not None else _max_era_fpr(met)
                med = met.get("median_lead_ms")
                med_s = "n/a" if med is None else f"{float(med):.0f} ms"
                mlines.append(
                    f"| `{mname}` | {cat} | **{_fmt_pct(met.get('operational_tpr'))}** | {_fmt_pct(met.get('fpr'))} | "
                    f"{_fmt_pct(met.get('rolling_100_max_fpr'))} | {_fmt_pct(m_era)} | "
                    f"**{_fmt_f4(met.get('timely_auroc'))}** | {_fmt_f4(met.get('pauc10_shen'))} | {t_s}% | {med_s} |"
                )

            mlines.extend(["", "## 2. Suite 1 — Fusion v7 Decoupling Ablation (`A0..A5`)", ""])
            mlines.append("| Cell | OpTPR (>30ms) | FPR | MaxEraFPR | AUROC | `pAUC10` |")
            mlines.append("|---|---:|---:|---:|---:|---:|")
            for cname in cell_order:
                met = cells[cname].get("metrics") or {}
                mlines.append(
                    f"| `{cname}` | **{_fmt_pct(met.get('operational_tpr'))}** | {_fmt_pct(met.get('fpr'))} | "
                    f"{_fmt_pct(_max_era_fpr(met))} | **{_fmt_f4(met.get('timely_auroc'))}** | {_fmt_f4(met.get('pauc10_shen'))} |"
                )
            if r05_steps:
                mlines.extend(["", "## 3. Suite 2 — `PhysTT-v7` 7-Rung Ablation (`R0..R5`)", ""])
                mlines.append("| Rung | OpTPR (>30ms) | FPR | MaxEraFPR | AUROC | `pAUC10` |")
                mlines.append("|---|---:|---:|---:|---:|---:|")
                for rname, srow in r05_steps.items():
                    met = srow.get("metrics") or {}
                    mlines.append(
                        f"| `{rname}` | **{_fmt_pct(met.get('operational_tpr'))}** | {_fmt_pct(met.get('fpr'))} | "
                        f"{_fmt_pct(_max_era_fpr(met))} | **{_fmt_f4(met.get('timely_auroc'))}** | {_fmt_f4(met.get('pauc10_shen'))} |"
                    )
            (RESULTS_TT_DIR / "S2_EXT2593_MASTER_REPORT.md").write_text("\n".join(mlines) + "\n", encoding="utf-8")

            # Plot 5: Top methods horizontal comparison bar chart
            top_rows = combined_rows[:18]
            if top_rows:
                fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=160)
                names = [r[0].replace("*", "") for r in top_rows][::-1]
                tprs = [float(r[2].get("operational_tpr") or 0.0) for r in top_rows][::-1]
                aucs = [float(r[2].get("timely_auroc") or 0.0) for r in top_rows][::-1]
                y = np.arange(len(names))
                h = 0.38
                ax.barh(y + h / 2, tprs, h, label="OpTPR (>30ms)", color="#2ca02c")
                ax.barh(y - h / 2, aucs, h, label="Timely AUROC", color="#1f77b4")
                for yi, tv, av in zip(y, tprs, aucs):
                    ax.text(tv + 0.004, yi + h / 2, f"{100*tv:.1f}%", va="center", fontsize=7.0)
                ax.set_yticks(y)
                ax.set_yticklabels(names, fontsize=8.0)
                ax.set_xlim(0.50, 1.03)
                ax.set_xlabel("Score")
                ax.set_title("S2_ext2593 (2,593 EAST Shots) Top Methods Benchmark (OpTPR >30ms & Timely AUROC)")
                ax.grid(axis="x", alpha=0.3)
                ax.legend(fontsize=8.5, loc="lower right")
                fig.tight_layout()
                fig.savefig(PLOTS_TT_DIR / "s2_ext2593_all_methods_comparison.png", dpi=160)
                plt.close(fig)

    print(f"Generated v7 S2 plots in {PLOTS_TT_DIR} and report at {report_path}", flush=True)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="RTX 3070 CUDA Evaluation Harness for PhysTT-FastSlow & Dual-Family Fusion")
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "source",
            "r0_5_dev",
            "locked_eval",
            "r0_5_s3",
            "r0_5_s2_v7",
            "gen_proofs",
            "fusion",
            "fusion_ablation",
            "robustness",
            "ledger_fusion",
            "plots_report",
            "v7_s2_report",
        ),
    )
    parser.add_argument("--arch", default="v3", choices=("v3", "ple", "v5", "v6", "v7"))
    parser.add_argument("--tag", default="phystt_v1")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--round", dest="round_name", default="phystt_sota")
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--out-name", default="r0_5_dev421_phystt.json")
    parser.add_argument("--tree-partner", default="r6", choices=("r6", "r6b"))
    parser.add_argument("--weight-tt", type=float, default=None)
    parser.add_argument(
        "--adaptive-weight",
        action="store_true",
        help="Enable Zero-Target-Tuning strictly causal online adaptive fusion weight w_tt(k) (Hedge).",
    )
    parser.add_argument(
        "--w-tt-init",
        type=float,
        default=None,
        help="Target-free initial prior w_tt(1) (default: 0.30 for v7/fusion_ablation via v7_defaults, 0.35 for legacy v5/v6).",
    )
    parser.add_argument(
        "--only-streams",
        type=str,
        default=None,
        help="Optional comma-separated stream subset for sharded --stage fusion / fusion_ablation (e.g. 'S2_ext2593').",
    )
    parser.add_argument(
        "--only-cells",
        type=str,
        default=None,
        help="Optional comma-separated cell/rung subset for --stage fusion_ablation or r0_5_s2_v7.",
    )
    parser.add_argument(
        "--rob-shard",
        type=str,
        default=None,
        help="Optional shard spec 'i/N' for deterministic parallel execution of --stage robustness.",
    )
    parser.add_argument("--no-trim", action="store_true")
    parser.add_argument("--no-warm", action="store_true")
    parser.add_argument("--no-cases", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--skip-standalone-tt", action="store_true")
    parser.add_argument(
        "--allow-noncausal-ledger-approx",
        action="store_true",
        help="Explicit opt-in required to run non-causal whole-shot ledger fusion approximation (NOT for SOTA claims).",
    )
    args = parser.parse_args()

    set_arch(args.arch)
    if args.results_dir:
        set_results_dir(Path(args.results_dir))
    elif args.arch == "v7" and "PHYSTT_RESULTS_DIR" not in os.environ:
        set_results_dir(_THIS_DIR / "results_transformer_v7")

    if args.stage == "source":
        stage_source(tag=args.tag, force=args.force, config_path=Path(args.config) if args.config else None)
    elif args.stage == "r0_5_dev":
        stage_r0_5_dev(
            tag=args.tag,
            config_path=Path(args.config) if args.config else None,
            out_name=args.out_name,
        )
    elif args.stage == "locked_eval":
        if not args.config:
            raise ValueError("--config is required for --stage locked_eval")
        stage_locked_eval(
            Path(args.config),
            round_name=args.round_name,
            include_trim=not args.no_trim,
            include_warm_bal360=not args.no_warm,
            capture_case_studies=not args.no_cases,
            resume=not args.no_resume,
        )
    elif args.stage == "r0_5_s3":
        if not args.config:
            raise ValueError("--config is required for --stage r0_5_s3")
        stage_r0_5_s3(Path(args.config), round_name=args.round_name, resume=not args.no_resume)
    elif args.stage == "gen_proofs":
        if not args.config:
            raise ValueError("--config is required for --stage gen_proofs")
        stage_gen_proofs(Path(args.config), round_name=args.round_name)
    elif args.stage == "fusion":
        if not args.config:
            raise ValueError("--config is required for --stage fusion")
        only_streams_set = (
            {s.strip() for s in args.only_streams.split(",") if s.strip()}
            if args.only_streams
            else None
        )
        stage_fusion(
            Path(args.config),
            round_name=args.round_name,
            tree_partner=args.tree_partner,
            weight_tt=args.weight_tt,
            adaptive_weight=bool(args.adaptive_weight),
            w_tt_init=(float(args.w_tt_init) if args.w_tt_init is not None else (0.30 if args.arch == "v7" else 0.35)),
            only_streams=only_streams_set,
            resume=not args.no_resume,
        )
    elif args.stage == "r0_5_s2_v7":
        if not args.config:
            raise ValueError("--config is required for --stage r0_5_s2_v7")
        only_cells_list = (
            [s.strip() for s in args.only_cells.split(",") if s.strip()]
            if args.only_cells
            else None
        )
        stage_s2_r0_5_v7(
            Path(args.config),
            round_name=args.round_name,
            only_rungs=only_cells_list,
            resume=not args.no_resume,
        )
    elif args.stage == "fusion_ablation":
        if not args.config:
            raise ValueError("--config is required for --stage fusion_ablation")
        only_streams_set = (
            {s.strip() for s in args.only_streams.split(",") if s.strip()}
            if args.only_streams
            else None
        )
        only_cells_list = (
            [s.strip() for s in args.only_cells.split(",") if s.strip()]
            if args.only_cells
            else None
        )
        stage_fusion_ablation(
            Path(args.config),
            round_name=args.round_name,
            tree_partner=args.tree_partner,
            w_tt_init=(float(args.w_tt_init) if args.w_tt_init is not None else None),
            only_streams=only_streams_set,
            only_cells=only_cells_list,
            include_standalone_tt=not bool(args.skip_standalone_tt),
            resume=not args.no_resume,
        )
    elif args.stage == "v7_s2_report":
        stage_v7_s2_plots_and_report(round_name=args.round_name)
    elif args.stage == "robustness":
        if not args.config:
            raise ValueError("--config is required for --stage robustness")
        rob_shard_tup: tuple[int, int] | None = None
        if args.rob_shard:
            parts = [p.strip() for p in args.rob_shard.split("/")]
            if len(parts) != 2:
                raise ValueError(f"Invalid --rob-shard={args.rob_shard!r}; expected 'idx/N'")
            rob_shard_tup = (int(parts[0]), int(parts[1]))
        stage_robustness(
            Path(args.config),
            round_name=args.round_name,
            tree_partner=args.tree_partner,
            rob_shard=rob_shard_tup,
            resume=not args.no_resume,
        )
    elif args.stage == "ledger_fusion":
        stage_ledger_fusion(
            round_name=args.round_name,
            tree_partner=args.tree_partner,
            allow_noncausal_ledger_approx=bool(args.allow_noncausal_ledger_approx),
        )
    elif args.stage == "plots_report":
        stage_plots_and_report(round_name=args.round_name)


if __name__ == "__main__":
    main()

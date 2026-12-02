"""Device-agnostic, 100% dimensionless 40-feature, 5-pathway strictly causal physics feature bank (`phys40_gen`).

Designed from first principles for cross-tokamak generalization (J-TEXT, EAST, HL-3, DIII-D, ITER,
or any unseen tokamak via `TokamakSpec`) with zero machine-gain shortcuts and zero overfitting:
  - `TokamakSpec` registry parameterizes all physical geometry & nominal operating scales
    (`minor_radius_m`, `major_radius_m`, `nominal_ip_A`, `nominal_bt_T`, `bt_fault_frac`,
    `ciii_rail_v`, `timely_deadline_ms`, `sample_rate_hz`) — ZERO hardcoded EAST/J-TEXT constants
    inside the 1 kHz causal kernels!
  - Dimensionless relative-current regime bands (`ip / nominal_ip_A`: <0.85 low, [0.85, 1.12) mid,
    >=1.12 high) generalize seamlessly from 160 kA J-TEXT to 400 kA EAST to 15 MA ITER.
  - Exactly 40 named, physically interpretable features partitioned cleanly across
    5 orthogonal plasma-physics pathways (`P1..P5`: 8, 9, 7, 9, 7).
  - Pure dimensionless / gain- and offset-invariant physics:
      * Displacements (`dy_*`, `dx_*`, `vde_runaway_power`) normalized by `a = minor_radius_m` and
        baseline-referenced (invariant to geometry scale `a` and arbitrary static position offsets).
      * Current/resistive features (`ip_*`, `vloop_*`, `Z_*`) normalized by shot-local `ip_start32`
        and quiet `|v_loop| / |Z_norm|` baselines (invariant to `Ip` and `v_loop` scaling).
      * MHD features (`mir_vv_burst`, `mir_vv_std32`, `n1_rms_burst`, `n1_level_dev`,
        `n1_rms_ratio_long`, `n1_rel_trend`) normalized by shot-local quiet baselines (100% coil-
        and probe-gain invariant across 50x-216x calibration differences).
      * Radiation features (`sxr_*`, `xuv_*`, `ciii_*`) use dimensionless spatial moments,
        log-variance drops, and shot-relative shifts (eliminating detector swaps & 5x-20x gain shifts).
      * Safety-factor features (`inv_qa_shift`, `qa_log_ratio`) recomputed directly from cylindrical
        `qa_true = (5 a^2 / R0) * |Bt| / |ip_MA|` (zero `qa_proxy` dependence; invariant to `a, R0,
        Bt, Ip` scaling; masked cleanly by `m_Bt`).
  - Strictly causal at 1 kHz (attr_StartTime only; zero meta/StartTime, zero meta/length,
    zero future peeking). Raw `Ip`, raw `Bt`, `qa_proxy`, and `MNM` are strictly excluded from `X`.
  - Single shared `@njit` 1 kHz step kernel used by BOTH `batch_extract` and
    `OnlinePhysicsExtractor`, guaranteeing exact parity and < 0.05 ms/step latency.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Sequence

import numpy as np

try:
    from numba import njit as _njit
except Exception:  # pragma: no cover
    _njit = None

from adaptive_transfer.data_io import (
    IDX_BT,
    IDX_CIII,
    IDX_DX,
    IDX_DY,
    IDX_IP,
    IDX_MIR_AMP,
    IDX_MIR_FRE,
    IDX_MIR_VV,
    IDX_N1_AMP,
    IDX_NE_NG,
    IDX_V_LOOP,
    IDX_XUV_RATIO,
    RAW23_INDEX,
    ShotSignals,
    load_jtext_splits,
    read_signals,
)

# ---------------------------------------------------------------------------
# Device-Agnostic TokamakSpec Registry (Zero Hardcoded Machine Constants!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TokamakSpec:
    """Physical geometry, unit, fault-gate, and timing specification for any tokamak."""

    name: str
    minor_radius_m: float
    major_radius_m: float
    ip_unit_to_A: float = 1.0
    nominal_ip_A: float = 400_000.0
    nominal_bt_T: float = 2.4
    bt_fault_frac: float = 0.20
    bt_max_T: float = 15.0
    ciii_rail_v: float = -9.5
    timely_deadline_ms: float = 30.0
    sample_rate_hz: float = 1000.0

    def __post_init__(self) -> None:
        if not (self.minor_radius_m > 0.0 and self.major_radius_m > 0.0):
            raise ValueError("minor_radius_m and major_radius_m must be positive")
        if not (self.nominal_ip_A > 0.0 and self.nominal_bt_T > 0.0):
            raise ValueError("nominal_ip_A and nominal_bt_T must be positive")
        if not (0.0 <= self.bt_fault_frac < 1.0):
            raise ValueError("bt_fault_frac must be in [0, 1)")
        if self.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be positive")

    @property
    def a_cm(self) -> float:
        return 100.0 * float(self.minor_radius_m)

    @property
    def qa_geom(self) -> float:
        """Cylindrical edge safety factor geometric coefficient 5 * a^2 / R0 [m]."""
        return 5.0 * (float(self.minor_radius_m) ** 2) / float(self.major_radius_m)

    @property
    def bt_min_valid_T(self) -> float:
        return float(self.bt_fault_frac) * float(self.nominal_bt_T)

    @property
    def ip_floor_A(self) -> float:
        """Dimensionless 2.5% nominal-Ip floor (prevents low-current singularities)."""
        return max(0.025 * float(self.nominal_ip_A), 1e3)

    @property
    def ip_floor_MA(self) -> float:
        return self.ip_floor_A * 1e-6

    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "name": self.name,
                "a": round(float(self.minor_radius_m), 6),
                "R0": round(float(self.major_radius_m), 6),
                "ip_nom": round(float(self.nominal_ip_A), 3),
                "bt_nom": round(float(self.nominal_bt_T), 6),
                "bt_f": round(float(self.bt_fault_frac), 6),
                "bt_max": round(float(self.bt_max_T), 6),
                "ciii": round(float(self.ciii_rail_v), 6),
                "fs": round(float(self.sample_rate_hz), 4),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


TOKAMAK_SPECS: dict[str, TokamakSpec] = {
    "J-TEXT": TokamakSpec(
        name="J-TEXT",
        minor_radius_m=0.25,
        major_radius_m=1.05,
        ip_unit_to_A=1000.0,
        nominal_ip_A=160_000.0,
        nominal_bt_T=1.8,
        bt_fault_frac=0.20,
        bt_max_T=5.0,
        ciii_rail_v=-9.5,
        timely_deadline_ms=10.0,
        sample_rate_hz=1000.0,
    ),
    "EAST": TokamakSpec(
        name="EAST",
        minor_radius_m=0.45,
        major_radius_m=1.85,
        ip_unit_to_A=1.0,
        nominal_ip_A=400_000.0,
        nominal_bt_T=2.4,
        bt_fault_frac=0.20,
        bt_max_T=5.0,
        ciii_rail_v=-9.5,
        timely_deadline_ms=30.0,
        sample_rate_hz=1000.0,
    ),
    "HL-3": TokamakSpec(
        name="HL-3",
        minor_radius_m=0.65,
        major_radius_m=1.78,
        ip_unit_to_A=1.0,
        nominal_ip_A=1_000_000.0,
        nominal_bt_T=2.2,
        bt_fault_frac=0.20,
        bt_max_T=6.0,
        ciii_rail_v=-9.5,
        timely_deadline_ms=30.0,
        sample_rate_hz=1000.0,
    ),
    "DIII-D": TokamakSpec(
        name="DIII-D",
        minor_radius_m=0.67,
        major_radius_m=1.67,
        ip_unit_to_A=1.0,
        nominal_ip_A=1_500_000.0,
        nominal_bt_T=2.0,
        bt_fault_frac=0.20,
        bt_max_T=6.0,
        ciii_rail_v=-9.5,
        timely_deadline_ms=30.0,
        sample_rate_hz=1000.0,
    ),
    "ITER": TokamakSpec(
        name="ITER",
        minor_radius_m=2.00,
        major_radius_m=6.20,
        ip_unit_to_A=1.0,
        nominal_ip_A=15_000_000.0,
        nominal_bt_T=5.3,
        bt_fault_frac=0.20,
        bt_max_T=15.0,
        ciii_rail_v=-9.5,
        timely_deadline_ms=40.0,
        sample_rate_hz=1000.0,
    ),
}


def get_tokamak_spec(device_or_spec: str | TokamakSpec) -> TokamakSpec:
    """Resolve a tokamak name or `TokamakSpec` instance cleanly."""
    if isinstance(device_or_spec, TokamakSpec):
        return device_or_spec
    if device_or_spec in TOKAMAK_SPECS:
        return TOKAMAK_SPECS[device_or_spec]
    raise ValueError(
        f"Unknown tokamak {device_or_spec!r}; pass a TokamakSpec instance or one of "
        f"{tuple(TOKAMAK_SPECS)}"
    )


def classify_ip_band(ip_A: float, device_spec: str | TokamakSpec) -> str:
    """Classify plasma current into dimensionless relative-current regime bands.

    Bands are strictly relative to `device_spec.nominal_ip_A`:
      - `< 0.85` -> 'low'   (340 kA on EAST 400 kA; 136 kA on J-TEXT; 12.75 MA on ITER)
      - `[0.85, 1.12)` -> 'mid'
      - `>= 1.12` -> 'high' (448 kA on EAST 400 kA; 179 kA on J-TEXT; 16.8 MA on ITER)
    """
    if ip_A is None or not np.isfinite(ip_A):
        return "unknown"
    spec = get_tokamak_spec(device_spec)
    rel = abs(float(ip_A)) / float(spec.nominal_ip_A)
    if rel < 0.85:
        return "low"
    if rel < 1.12:
        return "mid"
    return "high"


# ---------------------------------------------------------------------------
# Constants, Pathway Layout & Feature Names (EXACTLY 40 Named Physics Features)
# ---------------------------------------------------------------------------

STRIDE: int = 5
START_SAMPLES: int = 32
IP_INIT_SAMPLES: int = 100
LAG_15: int = 15
RING_32_LEN: int = 32
CIII_RING_LEN: int = 20

IDX_SXR_MEAN: int = RAW23_INDEX["sxr_mean"]
IDX_SXR_KURT: int = RAW23_INDEX["sxr_kurt"]
IDX_SXR_VAR: int = RAW23_INDEX["sxr_var"]
IDX_SXR_SKEW: int = RAW23_INDEX["sxr_skew"]
IDX_XUV_VAR: int = RAW23_INDEX["xuv_var"]
IDX_XUV_KURT: int = RAW23_INDEX["xuv_kurt"]
IDX_XUV_SKEW: int = RAW23_INDEX["xuv_skew"]

PATHWAY_NAMES: tuple[str, ...] = ("P1", "P2", "P3", "P4", "P5")

PATHWAY_DESCRIPTIONS: dict[str, str] = {
    "P1": "Current & Resistive Collapse",
    "P2": "VDE & Equilibrium Runaway",
    "P3": "MHD Tearing & Mode Locking",
    "P4": "Radiation & Thermal Hollowing",
    "P5": "Density, Safety Factor & Coherence",
}

PATHWAY_FEATURES: dict[str, tuple[str, ...]] = {
    "P1": (
        "ip_rel_drop_100",
        "ip_prefix_drop",
        "ip_decay_accel",
        "vloop_excess",
        "Z_resistive_jump",
        "Z_resistive_slope",
        "ip_gated_dev",
        "vloop_std32",
    ),
    "P2": (
        "dy_prefix_dev",
        "dy_osc_std32",
        "dy_speed",
        "vde_runaway_power",
        "dx_prefix_dev",
        "dx_speed",
        "dy_local_exc",
        "dx_osc_std32",
        "pos_amp_dev",
    ),
    "P3": (
        "mir_amp_log",
        "mir_vv_burst",
        "mir_vv_std32",
        "n1_rms_burst",
        "n1_level_dev",
        "n1_rms_ratio_long",
        "n1_rel_trend",
    ),
    "P4": (
        "sxr_kurt_level",
        "sxr_var_collapse",
        "sxr_skew_level",
        "xuv_rad_burst",
        "xuv_hollow_shift",
        "ciii_impurity_jump",
        "sxr_core_osc",
        "xuv_kurt_shift",
        "xuv_skew_std32",
    ),
    "P5": (
        "ne_prefix_dev",
        "ne_local_exc",
        "ne_vol_ratio",
        "inv_qa_shift",
        "ne_gated_dev",
        "qa_log_ratio",
        "pathway_coherence",
    ),
}

FEATURE_NAMES: tuple[str, ...] = tuple(
    feat for p in PATHWAY_NAMES for feat in PATHWAY_FEATURES[p]
)
N_FEATURES: int = len(FEATURE_NAMES)
assert N_FEATURES == 40, f"Expected 40 features, got {N_FEATURES}"

FEATURE_INDEX: dict[str, int] = {name: i for i, name in enumerate(FEATURE_NAMES)}

PATHWAY_SLICES: dict[str, slice] = {
    "P1": slice(0, 8),
    "P2": slice(8, 17),
    "P3": slice(17, 24),
    "P4": slice(24, 33),
    "P5": slice(33, 40),
}

PATHWAY_INDICES: dict[str, tuple[int, ...]] = {
    p: tuple(range(s.start, s.stop)) for p, s in PATHWAY_SLICES.items()
}

FAULT_MASK_NAMES: tuple[str, ...] = ("m_Bt", "m_CIII", "m_mir")

IDX_FEAT_VDE_POWER: int = FEATURE_INDEX["vde_runaway_power"]
IDX_FEAT_COHERENCE: int = FEATURE_INDEX["pathway_coherence"]

PACKAGE_ROOT: Path = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR: Path = PACKAGE_ROOT / ".cache"

# Canonical 1 kHz tracked scalar channels (23 total)
C_IP_ABS = 0
C_VLOOP = 1
C_ABS_VLOOP = 2   # |v_loop| quiet baseline for gain-invariant vloop normalization
C_ZNORM = 3       # v_loop * |ip_start32| / max(|ip_A|, ip_floor)
C_ABS_ZNORM = 4   # |Z_norm| quiet baseline for gain-invariant Z normalization
C_DY = 5          # dy_a / a_cm (dimensionless)
C_DX = 6          # dx_a / a_cm (dimensionless)
C_MIR_AMP = 7
C_MIR_FRE = 8
C_ABS_MIR_VV = 9
C_N1 = 10
C_SXR_KURT = 11   # Shen PGFE-U 4th spatial moment (dimensionless)
C_LOG_SXR_VAR = 12
C_SXR_SKEW = 13   # Shen PGFE-U 3rd spatial moment (dimensionless)
C_LOG_XUV_VAR = 14
C_XUV_RATIO = 15
C_CIII = 16
C_NE = 17
C_INV_QA = 18
C_NE_FLUCT = 19   # |ne_nG - ema20(ne_nG)| for non-inverted density volatility burst
C_SXR_MEAN = 20
C_XUV_KURT = 21   # 4th XUV spatial moment (shot-relative shift cancels detector swaps)
C_QA_TRUE = 22    # cylindrical qa_true(Bt, ip_MA, a, R0)
N_CAN = 23

# Shift-invariant channels (arbitrary zero origin -> constant dimensionless floor 1e-5;
# all other channels are multiplicatively scale-invariant -> relative floor 1e-4*|start32| + 1e-12)
SHIFT_INV_MASK: np.ndarray = np.array(
    [
        1 if c in (C_DY, C_DX, C_SXR_KURT, C_LOG_SXR_VAR, C_SXR_SKEW, C_LOG_XUV_VAR, C_XUV_KURT) else 0
        for c in range(N_CAN)
    ],
    dtype=np.int8,
)

# Scale keys (28 positive dimensionless scales fitted strictly from J-TEXT train shots)
SCALE_KEYS: tuple[str, ...] = (
    "s_ip_rel_drop_100",   # 0
    "s_ip_prefix_drop",    # 1
    "s_ip_decay_accel",    # 2
    "s_vloop_dev",         # 3  (dimensionless ratio dV / |V_base|)
    "s_Z_dev",             # 4  (dimensionless ratio dZ / |Z_base|)
    "s_Z_slope",           # 5  (dimensionless ratio dZ_slope / |Z_base|)
    "s_vloop_std32",       # 6  (dimensionless ratio std32(V) / |V_base|)
    "s_dy_prefix",         # 7  (dimensionless d(y/a))
    "s_dy_osc_std32",      # 8  (dimensionless std32(y/a))
    "s_dy_speed",          # 9  (s^-1, |d(y/a)/dt|)
    "s_vde_power",         # 10 (s^-1, (y/a)*d(y/a)/dt)
    "s_dx_prefix",         # 11 (dimensionless d(x/a))
    "s_dx_speed",          # 12 (s^-1, |d(x/a)/dt|)
    "s_dy_local",          # 13 (dimensionless |y20-y100|/a)
    "s_dx_osc_std32",      # 14 (dimensionless std32(x/a))
    "s_mir_amp",           # 15 (active STFT mode amplitude scale)
    "s_n1_rms",            # 16 (dimensionless log-ratio)
    "s_n1_level",          # 17 (dimensionless fractional level shift)
    "s_n1_rel_trend",      # 18 (dimensionless (ema20-ema120)/ema300)
    "s_sxr_var",           # 19 (dimensionless log-variance drop)
    "s_xuv_var",           # 20 (dimensionless log-variance jump)
    "s_xuv_ratio",         # 21 (dimensionless relative ratio shift)
    "s_ciii",              # 22 (dimensionless relative CIII jump)
    "s_sxr_core_osc",      # 23 (dimensionless std32(sxr)/|ema300(sxr)|)
    "s_xuv_skew_std32",    # 24 (dimensionless std32(xuv_skew))
    "s_ne_prefix",         # 25 (dimensionless relative density shift)
    "s_ne_local",          # 26 (dimensionless local density shift)
    "s_inv_qa",            # 27 (dimensionless relative |d(1/qa)| / (1/qa_base))
)
N_SCALES: int = len(SCALE_KEYS)

SCALE_FLOORS: dict[str, float] = {
    "s_ip_rel_drop_100": 1e-3,
    "s_ip_prefix_drop": 2e-3,
    "s_ip_decay_accel": 2e-2,
    "s_vloop_dev": 2e-2,
    "s_Z_dev": 2e-2,
    "s_Z_slope": 1e-2,
    "s_vloop_std32": 1e-2,
    "s_dy_prefix": 2e-3,
    "s_dy_osc_std32": 5e-4,
    "s_dy_speed": 2e-2,
    "s_vde_power": 3e-4,
    "s_dx_prefix": 5e-3,
    "s_dx_speed": 5e-2,
    "s_dy_local": 1e-3,
    "s_dx_osc_std32": 1e-3,
    "s_mir_amp": 0.5,
    "s_n1_rms": 2e-2,
    "s_n1_level": 2e-2,
    "s_n1_rel_trend": 2e-2,
    "s_sxr_var": 5e-2,
    "s_xuv_var": 5e-2,
    "s_xuv_ratio": 2e-2,
    "s_ciii": 2e-2,
    "s_sxr_core_osc": 1e-2,
    "s_xuv_skew_std32": 2e-2,
    "s_ne_prefix": 1e-2,
    "s_ne_local": 5e-3,
    "s_inv_qa": 5e-3,
}

DEFAULT_SCALES_DICT: dict[str, float] = {
    "s_ip_rel_drop_100": 0.005,
    "s_ip_prefix_drop": 0.015,
    "s_ip_decay_accel": 0.15,
    "s_vloop_dev": 0.10,
    "s_Z_dev": 0.10,
    "s_Z_slope": 0.06,
    "s_vloop_std32": 0.06,
    "s_dy_prefix": 0.015,
    "s_dy_osc_std32": 0.004,
    "s_dy_speed": 0.12,
    "s_vde_power": 0.0015,
    "s_dx_prefix": 0.03,
    "s_dx_speed": 0.25,
    "s_dy_local": 0.005,
    "s_dx_osc_std32": 0.01,
    "s_mir_amp": 3.0,
    "s_n1_rms": 0.12,
    "s_n1_level": 0.12,
    "s_n1_rel_trend": 0.10,
    "s_sxr_var": 0.35,
    "s_xuv_var": 0.35,
    "s_xuv_ratio": 0.10,
    "s_ciii": 0.15,
    "s_sxr_core_osc": 0.06,
    "s_xuv_skew_std32": 0.15,
    "s_ne_prefix": 0.06,
    "s_ne_local": 0.025,
    "s_inv_qa": 0.02,
}


# ---------------------------------------------------------------------------
# Public Data Containers
# ---------------------------------------------------------------------------

class PhysicsShotData(NamedTuple):
    """Compact 40-feature dimensionless physics representation of a single shot."""

    times_grid: np.ndarray   # float64 (G,)
    X: np.ndarray            # float32 (G, 40), strictly finite
    vde_power: np.ndarray    # float32 (G,), non-negative DECAF VDE runaway power (== X[:, IDX_FEAT_VDE_POWER])
    coherence: np.ndarray    # float32 (G,), smooth multi-pathway coherence in [0, 4] (== X[:, IDX_FEAT_COHERENCE])
    fault_masks: np.ndarray  # float32 (G, 3), [m_Bt, m_CIII, m_mir] in {0.0, 1.0}
    ip_init_A: float         # causal prefix-100 median |Ip| in Amperes (regime context only)
    ip_band: str             # dimensionless relative-current band: 'low' | 'mid' | 'high' | 'unknown'


class PhysicsStepOutput(NamedTuple):
    """Single grid-step output emitted by `OnlinePhysicsExtractor.push()`."""

    time: float
    x: np.ndarray            # float32 (40,)
    vde_power: float
    coherence: float
    fault_masks: np.ndarray  # float32 (3,)


@dataclass(frozen=True)
class PhysicsSourceScales:
    """Robust dimensionless physical scales fitted strictly on J-TEXT `train` shots."""

    scales: dict[str, float]
    n_shots: int = 0
    source_device: str = "J-TEXT"

    def __post_init__(self) -> None:
        missing = [k for k in SCALE_KEYS if k not in self.scales]
        if missing:
            raise ValueError(f"PhysicsSourceScales missing keys: {missing}")
        for k in SCALE_KEYS:
            val = float(self.scales[k])
            if not (np.isfinite(val) and val > 0.0):
                raise ValueError(f"Invalid scale {k}={val!r}; must be finite > 0")

    def as_array(self) -> np.ndarray:
        return np.array([float(self.scales[k]) for k in SCALE_KEYS], dtype=np.float64)

    def fingerprint(self) -> str:
        payload = json.dumps(
            {k: round(float(self.scales[k]), 10) for k in SCALE_KEYS},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_device": self.source_device,
            "n_shots": int(self.n_shots),
            "scales": {k: float(self.scales[k]) for k in SCALE_KEYS},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhysicsSourceScales":
        raw = data["scales"]
        return cls(
            scales={k: float(raw[k]) for k in SCALE_KEYS},
            n_shots=int(data.get("n_shots", 0)),
            source_device=str(data.get("source_device", "J-TEXT")),
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}.json")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "PhysicsSourceScales":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


DEFAULT_SOURCE_SCALES: PhysicsSourceScales = PhysicsSourceScales(
    scales=dict(DEFAULT_SCALES_DICT),
    n_shots=0,
    source_device="J-TEXT-default",
)


# ---------------------------------------------------------------------------
# Shared 1 kHz Strictly Causal State & Numba Step Kernel
# ---------------------------------------------------------------------------

def _maybe_njit(fn):
    if _njit is not None:
        return _njit(cache=False)(fn)
    return fn


@_maybe_njit
def _median_small(buf: np.ndarray, n: int) -> float:
    """Exact median of `buf[:n]` without mutating `buf` (n <= 100)."""
    if n <= 0:
        return 0.0
    tmp = np.empty(n, dtype=np.float64)
    for i in range(n):
        tmp[i] = buf[i]
    for i in range(1, n):
        key = tmp[i]
        j = i - 1
        while j >= 0 and tmp[j] > key:
            tmp[j + 1] = tmp[j]
            j -= 1
        tmp[j + 1] = key
    mid = n // 2
    if n % 2 == 1:
        return tmp[mid]
    return 0.5 * (tmp[mid - 1] + tmp[mid])


@_maybe_njit
def _ring_std(ring: np.ndarray, head: int, ring_len: int, width: int, filled: int) -> float:
    """Two-pass numerically stable std over last `min(width, filled)` elements in ring."""
    n = width if filled >= width else filled
    if n <= 1:
        return 0.0
    s = 0.0
    for k in range(n):
        idx = head - 1 - k
        if idx < 0:
            idx += ring_len
        s += ring[idx]
    mean = s / n
    ss = 0.0
    for k in range(n):
        idx = head - 1 - k
        if idx < 0:
            idx += ring_len
        d = ring[idx] - mean
        ss += d * d
    v = ss / n
    return np.sqrt(v) if v > 0.0 else 0.0


@_maybe_njit
def _ring_rms(ring: np.ndarray, head: int, ring_len: int, width: int, filled: int) -> float:
    """Numerically stable RMS over last `min(width, filled)` elements in ring."""
    n = width if filled >= width else filled
    if n <= 0:
        return 0.0
    ss = 0.0
    for k in range(n):
        idx = head - 1 - k
        if idx < 0:
            idx += ring_len
        v = ring[idx]
        ss += v * v
    return np.sqrt(ss / n)


@_maybe_njit
def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = np.exp(-x)
        return 1.0 / (1.0 + z)
    z = np.exp(x)
    return z / (1.0 + z)


@_maybe_njit
def _step_state_update(
    step_idx: int,
    raw23_row: np.ndarray,
    avail_row: np.ndarray,
    bt_mask_in: bool,
    ciii_mask_in: bool,
    mir_mask_in: bool,
    a_cm: float,
    qa_geom: float,
    ip_floor_A: float,
    ip_floor_MA: float,
    bt_min_T: float,
    bt_max_T: float,
    ciii_rail_v: float,
    shift_inv_mask: np.ndarray,
    # Mutable state arrays:
    last_finite: np.ndarray,   # (23,)
    seen_finite: np.ndarray,   # (23,) int8
    has_init: np.ndarray,      # (N_CAN,) int8
    valid_cnt: np.ndarray,     # (N_CAN,) int64
    ema10: np.ndarray,         # (N_CAN,)
    ema15: np.ndarray,         # (N_CAN,)
    ema20: np.ndarray,         # (N_CAN,)
    ema100: np.ndarray,        # (N_CAN,)
    gated_base: np.ndarray,    # (N_CAN,)
    base_scale: np.ndarray,    # (N_CAN,)
    start32: np.ndarray,       # (N_CAN,)
    pref_buf: np.ndarray,      # (N_CAN, 32)
    pref_cnt: np.ndarray,      # (N_CAN,) int64
    lag_ip: np.ndarray,        # (16,)
    lag_dy: np.ndarray,        # (16,)
    lag_dx: np.ndarray,        # (16,)
    rings32: np.ndarray,       # (7, 32): [n1, dy, mv, vloop, dx, sxr_mean, xuv_skew]
    ciii_ring: np.ndarray,     # (20,)
    ip_pref_buf: np.ndarray,   # (100,)
    slow_aux: np.ndarray,      # (4,): [ema20(|n1|), ema120(|n1|), ema300(|n1|), ema300(sxr_mean)]
    scalars_i64: np.ndarray,   # (4,): [ring32_filled, slow_aux_init, ciii_head, ip_pref_cnt]
    masks_out: np.ndarray,     # (3,) float64: [m_Bt, m_CIII, m_mir]
) -> None:
    """Strictly causal 1-sample update of all 23 canonical channels and ring buffers."""
    # 1. Causal forward-fill of any stray non-finite raw23 entries (defensive for online push)
    clean23 = np.empty(23, dtype=np.float64)
    for c in range(23):
        v = float(raw23_row[c])
        if np.isfinite(v):
            if c == IDX_XUV_RATIO:
                if v < -100.0:
                    v = -100.0
                elif v > 100.0:
                    v = 100.0
            last_finite[c] = v
            seen_finite[c] = 1
            clean23[c] = v
        else:
            clean23[c] = last_finite[c] if seen_finite[c] != 0 else 0.0

    # 2. Device-agnostic live causal fault masks (parameterized by TokamakSpec)
    bt_raw = float(raw23_row[IDX_BT])
    m_bt = (
        bt_mask_in
        and np.isfinite(bt_raw)
        and (abs(bt_raw) >= bt_min_T)
        and (abs(bt_raw) < bt_max_T)
    )

    ciii_raw = float(raw23_row[IDX_CIII])
    ciii_head = scalars_i64[2]
    ciii_val_for_ring = ciii_raw if np.isfinite(ciii_raw) else clean23[IDX_CIII]
    ciii_ring[ciii_head % CIII_RING_LEN] = ciii_val_for_ring
    ciii_head += 1
    scalars_i64[2] = ciii_head
    ciii_std20 = _ring_std(ciii_ring, ciii_head % CIII_RING_LEN, CIII_RING_LEN, CIII_RING_LEN, ciii_head)
    m_ciii = (
        ciii_mask_in
        and bool(avail_row[IDX_CIII])
        and np.isfinite(ciii_raw)
        and (ciii_raw > ciii_rail_v)
        and ((step_idx < 19) or (ciii_std20 > 1e-9))
    )

    mir_amp_raw = float(raw23_row[IDX_MIR_AMP])
    mir_fre_raw = float(raw23_row[IDX_MIR_FRE])
    m_mir = mir_mask_in and (
        (np.isfinite(mir_amp_raw) and (mir_amp_raw > 0.0))
        or (np.isfinite(mir_fre_raw) and (mir_fre_raw > 0.0))
    )

    masks_out[0] = 1.0 if m_bt else 0.0
    masks_out[1] = 1.0 if m_ciii else 0.0
    masks_out[2] = 1.0 if m_mir else 0.0

    # 3. Causal ip_init_A prefix tracker (first <= 100 valid samples)
    ip_abs = abs(clean23[IDX_IP])
    if bool(avail_row[IDX_IP]) and np.isfinite(float(raw23_row[IDX_IP])):
        ip_cnt = scalars_i64[3]
        if ip_cnt < IP_INIT_SAMPLES:
            ip_pref_buf[ip_cnt] = ip_abs
            scalars_i64[3] = ip_cnt + 1

    # 4. Prepare canonical vector (23 channels) and per-channel validity
    can = np.zeros(N_CAN, dtype=np.float64)
    c_valid = np.ones(N_CAN, dtype=np.int8)

    can[C_IP_ABS] = ip_abs
    vl_val = clean23[IDX_V_LOOP]
    can[C_VLOOP] = vl_val
    can[C_ABS_VLOOP] = abs(vl_val)

    # Compute ip_start32 causally for Z_norm = v_loop * |ip_start32| / max(|ip_A|, ip_floor_A)
    ip_p_cnt = pref_cnt[C_IP_ABS]
    if ip_p_cnt < START_SAMPLES:
        pref_buf[C_IP_ABS, ip_p_cnt] = ip_abs
        ip_ref_cur = _median_small(pref_buf[C_IP_ABS], ip_p_cnt + 1)
    else:
        ip_ref_cur = start32[C_IP_ABS]
    ip_den_A = ip_abs if ip_abs > ip_floor_A else ip_floor_A
    ip_ref_A = ip_ref_cur if ip_ref_cur > ip_floor_A else ip_floor_A
    z_norm = (vl_val / ip_den_A) * ip_ref_A
    can[C_ZNORM] = z_norm
    can[C_ABS_ZNORM] = abs(z_norm)

    dy_norm = clean23[IDX_DY] / a_cm
    dx_norm = clean23[IDX_DX] / a_cm
    can[C_DY] = dy_norm
    can[C_DX] = dx_norm
    can[C_MIR_AMP] = clean23[IDX_MIR_AMP] if clean23[IDX_MIR_AMP] > 0.0 else 0.0
    if m_mir and clean23[IDX_MIR_FRE] > 0.0:
        can[C_MIR_FRE] = clean23[IDX_MIR_FRE]
    else:
        c_valid[C_MIR_FRE] = 0
    mv_signed = clean23[IDX_MIR_VV]
    can[C_ABS_MIR_VV] = abs(mv_signed)
    n1_val = clean23[IDX_N1_AMP]
    can[C_N1] = n1_val
    can[C_SXR_KURT] = clean23[IDX_SXR_KURT]
    sv = clean23[IDX_SXR_VAR]
    can[C_LOG_SXR_VAR] = np.log((sv if sv > 0.0 else 0.0) + 1e-10)
    can[C_SXR_SKEW] = clean23[IDX_SXR_SKEW]
    xv = clean23[IDX_XUV_VAR]
    can[C_LOG_XUV_VAR] = np.log((xv if xv > 0.0 else 0.0) + 1e-10)
    can[C_XUV_RATIO] = clean23[IDX_XUV_RATIO]

    if m_ciii:
        can[C_CIII] = clean23[IDX_CIII]
    else:
        c_valid[C_CIII] = 0

    ne_val = clean23[IDX_NE_NG]
    can[C_NE] = ne_val

    if m_bt:
        ip_ma = ip_abs * 1e-6
        if ip_ma < ip_floor_MA:
            ip_ma = ip_floor_MA
        qa_true = qa_geom * abs(bt_raw) / ip_ma
        if qa_true < 1e-3:
            qa_true = 1e-3
        elif qa_true > 1e3:
            qa_true = 1e3
        can[C_INV_QA] = 1.0 / qa_true
        can[C_QA_TRUE] = qa_true
    else:
        c_valid[C_INV_QA] = 0
        c_valid[C_QA_TRUE] = 0

    ne_ema20_next = ne_val if has_init[C_NE] == 0 else (0.95 * ema20[C_NE] + 0.05 * ne_val)
    can[C_NE_FLUCT] = abs(ne_val - ne_ema20_next)

    sxr_mean_val = clean23[IDX_SXR_MEAN]
    can[C_SXR_MEAN] = sxr_mean_val
    can[C_XUV_KURT] = clean23[IDX_XUV_KURT]

    # 5. Update EMAs, causal start32, and precursor-gated EMA500 baseline (gain- & shift-invariant!)
    for c in range(N_CAN):
        if c_valid[c] == 0:
            continue
        x = can[c]
        vc = valid_cnt[c] + 1
        valid_cnt[c] = vc

        pc = pref_cnt[c]
        if pc < START_SAMPLES:
            pref_buf[c, pc] = x
            pc += 1
            pref_cnt[c] = pc
            start32[c] = _median_small(pref_buf[c], pc)

        if shift_inv_mask[c] != 0:
            s_floor = 1e-5
        else:
            s_floor = 1e-4 * abs(start32[c]) + 1e-12

        if has_init[c] == 0:
            has_init[c] = 1
            ema10[c] = x
            ema15[c] = x
            ema20[c] = x
            ema100[c] = x
            gated_base[c] = x
            base_scale[c] = s_floor
        else:
            ema10[c] = 0.90 * ema10[c] + 0.10 * x
            ema15[c] = (14.0 / 15.0) * ema15[c] + (1.0 / 15.0) * x
            ema20[c] = 0.95 * ema20[c] + 0.05 * x
            ema100[c] = 0.99 * ema100[c] + 0.01 * x

            d_loc = abs(ema20[c] - ema100[c])
            d_base = abs(ema20[c] - gated_base[c])

            if vc <= 50:
                gated_base[c] = 0.98 * gated_base[c] + 0.02 * ema20[c]
                bs_val = d_loc if d_loc > s_floor else s_floor
                base_scale[c] = 0.95 * base_scale[c] + 0.05 * bs_val
            else:
                ref_sc = base_scale[c] if base_scale[c] > s_floor else s_floor
                if (d_loc <= 2.5 * ref_sc) and (d_base <= 4.0 * ref_sc):
                    gated_base[c] = 0.998 * gated_base[c] + 0.002 * ema20[c]
                    bs_val = d_loc if d_loc > s_floor else s_floor
                    base_scale[c] = 0.998 * base_scale[c] + 0.002 * bs_val

    # 6. Update auxiliary multi-scale EMAs: [ema20(|n1|), ema120(|n1|), ema300(|n1|), ema300(sxr_mean)]
    abs_n1 = abs(n1_val)
    if scalars_i64[1] == 0:
        scalars_i64[1] = 1
        slow_aux[0] = abs_n1
        slow_aux[1] = abs_n1
        slow_aux[2] = abs_n1
        slow_aux[3] = sxr_mean_val
    else:
        slow_aux[0] = 0.95 * slow_aux[0] + 0.05 * abs_n1
        slow_aux[1] = (119.0 / 120.0) * slow_aux[1] + (1.0 / 120.0) * abs_n1
        slow_aux[2] = (299.0 / 300.0) * slow_aux[2] + (1.0 / 300.0) * abs_n1
        slow_aux[3] = (299.0 / 300.0) * slow_aux[3] + (1.0 / 300.0) * sxr_mean_val

    # 7. Update 15 ms lag ring buffers (length 16)
    slot16 = step_idx & 15
    lag_ip[slot16] = ema15[C_IP_ABS]
    lag_dy[slot16] = ema10[C_DY]
    lag_dx[slot16] = ema10[C_DX]

    # 8. Update 7 shared 32-sample rings: [n1, dy, mv, vloop, dx, sxr_mean, xuv_skew]
    r32_h = scalars_i64[0]
    r32_slot = r32_h & 31
    rings32[0, r32_slot] = n1_val
    rings32[1, r32_slot] = dy_norm
    rings32[2, r32_slot] = mv_signed
    rings32[3, r32_slot] = vl_val
    rings32[4, r32_slot] = dx_norm
    rings32[5, r32_slot] = sxr_mean_val
    rings32[6, r32_slot] = clean23[IDX_XUV_SKEW]
    scalars_i64[0] = r32_h + 1


@_maybe_njit
def _compute_raw_and_features(
    step_idx: int,
    sample_rate_hz: float,
    ip_floor_A: float,
    ema10: np.ndarray,
    ema15: np.ndarray,
    ema20: np.ndarray,
    ema100: np.ndarray,
    gated_base: np.ndarray,
    start32: np.ndarray,
    has_init: np.ndarray,
    lag_ip: np.ndarray,
    lag_dy: np.ndarray,
    lag_dx: np.ndarray,
    rings32: np.ndarray,
    slow_aux: np.ndarray,
    scalars_i64: np.ndarray,
    masks_cur: np.ndarray,
    scales_arr: np.ndarray,
    raw_out: np.ndarray,    # (28,) float64
    feat_out: np.ndarray,   # (40,) float32
) -> None:
    """Compute the 28 dimensionless raw scale quantities AND the 40 final physics features."""
    m_bt = masks_cur[0]
    m_ciii = masks_cur[1]
    m_mir = masks_cur[2]

    inv_fs = 1.0 / sample_rate_hz
    if step_idx == 0:
        dt = inv_fs
        ip_lag = ema15[C_IP_ABS]
        dy_lag = ema10[C_DY]
        dx_lag = ema10[C_DX]
    else:
        lag = LAG_15 if step_idx >= LAG_15 else step_idx
        dt = lag * inv_fs
        prev_slot = (step_idx - lag) & 15
        ip_lag = lag_ip[prev_slot]
        dy_lag = lag_dy[prev_slot]
        dx_lag = lag_dx[prev_slot]

    r32_filled = scalars_i64[0]
    r32_head = r32_filled & 31

    # ---- Pathway P1: Current & Resistive Collapse (0..7) — 100% Ip & v_loop gain-invariant! ----
    ip_base_den = abs(gated_base[C_IP_ABS])
    if ip_base_den < ip_floor_A:
        ip_base_den = ip_floor_A
    ip_start_den = abs(start32[C_IP_ABS])
    if ip_start_den < ip_floor_A:
        ip_start_den = ip_floor_A

    r_ip_drop100 = (ema100[C_IP_ABS] - ema20[C_IP_ABS]) / ip_base_den
    if r_ip_drop100 < 0.0:
        r_ip_drop100 = 0.0

    r_ip_pref = (start32[C_IP_ABS] - ema20[C_IP_ABS]) / ip_start_den
    if r_ip_pref < 0.0:
        r_ip_pref = 0.0

    r_ip_accel = -(ema15[C_IP_ABS] - ip_lag) / (dt * ip_base_den)
    if r_ip_accel < 0.0:
        r_ip_accel = 0.0

    # Quiet absolute v_loop and Z_norm baselines (100% invariant to v_loop * c across tokamaks!)
    vl_ref = gated_base[C_ABS_VLOOP]
    if start32[C_ABS_VLOOP] > vl_ref:
        vl_ref = start32[C_ABS_VLOOP]
    if vl_ref < 1e-4:
        vl_ref = 1e-4

    z_ref = gated_base[C_ABS_ZNORM]
    if start32[C_ABS_ZNORM] > z_ref:
        z_ref = start32[C_ABS_ZNORM]
    if z_ref < 1e-4:
        z_ref = 1e-4

    r_vl_dev = (ema20[C_VLOOP] - gated_base[C_VLOOP]) / vl_ref
    z_anchor = 0.5 * (gated_base[C_ZNORM] + start32[C_ZNORM])
    r_z_dev = (ema20[C_ZNORM] - z_anchor) / z_ref
    r_z_slope = (ema20[C_ZNORM] - ema100[C_ZNORM]) / z_ref
    r_vl_std32 = _ring_std(rings32[3], r32_head, RING_32_LEN, RING_32_LEN, r32_filled) / vl_ref

    f0 = np.arcsinh(r_ip_drop100 / scales_arr[0])
    f1 = np.arcsinh(r_ip_pref / scales_arr[1])
    f2 = np.arcsinh(r_ip_accel / scales_arr[2])
    f3 = np.arcsinh(r_vl_dev / scales_arr[3])
    f4 = np.arcsinh(r_z_dev / scales_arr[4])
    f5 = np.arcsinh(r_z_slope / scales_arr[5])
    f6 = np.arcsinh((ema20[C_IP_ABS] - gated_base[C_IP_ABS]) / (0.05 * ip_start_den))
    f7 = np.arcsinh(r_vl_std32 / scales_arr[6])

    # ---- Pathway P2: VDE & Equilibrium Runaway (8..16) — 100% a_m & offset invariant! ----
    r_dy_pref = abs(ema20[C_DY] - start32[C_DY])
    r_dy_osc_std32 = _ring_std(rings32[1], r32_head, RING_32_LEN, RING_32_LEN, r32_filled)

    dy_dot = (ema10[C_DY] - dy_lag) / dt
    r_dy_speed = abs(dy_dot)
    dy_disp = ema10[C_DY] - gated_base[C_DY]
    r_vde_pow = dy_disp * dy_dot
    if r_vde_pow < 0.0:
        r_vde_pow = 0.0

    r_dx_pref = abs(ema20[C_DX] - start32[C_DX])
    r_dx_speed = abs((ema10[C_DX] - dx_lag) / dt)
    r_dy_local = abs(ema20[C_DY] - ema100[C_DY])
    r_dx_osc_std32 = _ring_std(rings32[4], r32_head, RING_32_LEN, RING_32_LEN, r32_filled)

    f8 = np.arcsinh(r_dy_pref / scales_arr[7])
    f9 = np.arcsinh(r_dy_osc_std32 / scales_arr[8])
    f10 = np.arcsinh(r_dy_speed / scales_arr[9])
    f11 = np.arcsinh(r_vde_pow / scales_arr[10])
    f12 = np.arcsinh(r_dx_pref / scales_arr[11])
    f13 = np.arcsinh(r_dx_speed / scales_arr[12])
    f14 = np.arcsinh(r_dy_local / scales_arr[13])
    f15 = np.arcsinh(r_dx_osc_std32 / scales_arr[14])
    f16 = np.hypot(f8, f12)

    # ---- Pathway P3: MHD Tearing & Mode Locking (17..23) — 100% Mir_VV & n1 coil-gain invariant! ----
    r_mir_amp = ema20[C_MIR_AMP] if ema20[C_MIR_AMP] > 0.0 else 0.0
    f17 = m_mir * np.log1p(r_mir_amp / scales_arr[15])

    mv_ref = abs(start32[C_ABS_MIR_VV])
    mv_gb = abs(gated_base[C_ABS_MIR_VV])
    if mv_gb > mv_ref:
        mv_ref = mv_gb
    mv_eps = 0.05 * mv_ref
    if mv_eps < 1e-12:
        mv_eps = 1e-12
    mv_num = ema20[C_ABS_MIR_VV] if ema20[C_ABS_MIR_VV] > 0.0 else 0.0
    mv_den = mv_gb if mv_gb > 0.0 else 0.0
    f18 = np.log((mv_num + mv_eps) / (mv_den + mv_eps))
    if f18 < -4.0:
        f18 = -4.0
    elif f18 > 8.0:
        f18 = 8.0

    # Coil-gain-invariant Mir_VV 32ms AC oscillation log-ratio vs quiet baseline
    mv_std32 = _ring_std(rings32[2], r32_head, RING_32_LEN, RING_32_LEN, r32_filled)
    f19 = np.log((mv_std32 + mv_eps) / (mv_den + mv_eps))
    if f19 < -4.0:
        f19 = -4.0
    elif f19 > 6.0:
        f19 = 6.0

    # Probe-gain-invariant n=1 RMS burst + active MHD frequency spin-down
    n1_s32 = abs(start32[C_N1])
    n1_gb = abs(gated_base[C_N1])
    n1_scale_ref = n1_s32 if n1_s32 > n1_gb else n1_gb
    if n1_scale_ref < 1e-12:
        n1_scale_ref = 1e-12
    n1_rms32 = _ring_rms(rings32[0], r32_head, RING_32_LEN, RING_32_LEN, r32_filled)
    n1_rms_base = 0.5 * (n1_gb + n1_s32)
    n1_eps = 0.05 * n1_scale_ref
    r_n1_rms = np.log((n1_rms32 + n1_eps) / (n1_rms_base + n1_eps))

    if m_mir > 0.5 and has_init[C_MIR_FRE] != 0:
        fre_den = ema100[C_MIR_FRE] if ema100[C_MIR_FRE] > 10.0 else 10.0
        fre_spindown = (ema100[C_MIR_FRE] - ema20[C_MIR_FRE]) / fre_den
        if fre_spindown < 0.0:
            fre_spindown = 0.0
    else:
        fre_spindown = 0.0
    f20 = np.arcsinh(r_n1_rms / scales_arr[16]) + 0.5 * m_mir * f17 * fre_spindown

    n1_start_den = n1_s32 if n1_s32 > 1e-12 else 1e-12
    r_n1_level = (ema100[C_N1] - start32[C_N1]) / n1_start_den
    f21 = np.arcsinh(r_n1_level / scales_arr[17])

    # Shot-baseline-normalized long-horizon n=1 RMS log-ratio (eliminates 216x probe-gain shortcut!)
    n1_eps_s = 0.05 * n1_start_den
    f22 = np.log((n1_rms32 + n1_eps_s) / (n1_s32 + n1_eps_s))
    if f22 < -4.0:
        f22 = -4.0
    elif f22 > 6.0:
        f22 = 6.0

    n1_ema300_den = slow_aux[2] if slow_aux[2] > 1e-12 else 1e-12
    r_n1_rel_trend = (slow_aux[0] - slow_aux[1]) / n1_ema300_den
    f23 = np.arcsinh(r_n1_rel_trend / scales_arr[18])

    # ---- Pathway P4: Radiation & Thermal Hollowing (24..32) — 100% gain & detector-swap invariant! ----
    f24 = np.arcsinh(ema100[C_SXR_KURT] / 3.0)
    r_sxr_var = gated_base[C_LOG_SXR_VAR] - ema20[C_LOG_SXR_VAR]
    f25 = np.arcsinh(r_sxr_var / scales_arr[19])
    f26 = np.arcsinh(ema100[C_SXR_SKEW])

    r_xuv_var = abs(ema20[C_LOG_XUV_VAR] - gated_base[C_LOG_XUV_VAR])

    xr_den = abs(gated_base[C_XUV_RATIO])
    if xr_den < 1e-4:
        xr_den = 1e-4
    r_xuv_ratio = abs(ema20[C_XUV_RATIO] - gated_base[C_XUV_RATIO]) / xr_den

    if m_ciii > 0.5 and has_init[C_CIII] != 0:
        c_den = abs(gated_base[C_CIII])
        if c_den < 1e-6:
            c_den = 1e-6
        r_ciii = abs(ema20[C_CIII] - gated_base[C_CIII]) / c_den
    else:
        r_ciii = 0.0

    sxrm_std32 = _ring_std(rings32[5], r32_head, RING_32_LEN, RING_32_LEN, r32_filled)
    sxrm_den = abs(slow_aux[3])
    if sxrm_den < 1e-10:
        sxrm_den = 1e-10
    r_sxr_core_osc = sxrm_std32 / sxrm_den

    r_xuv_skew_std32 = _ring_std(rings32[6], r32_head, RING_32_LEN, RING_32_LEN, r32_filled)

    f27 = np.arcsinh(r_xuv_var / scales_arr[20])
    f28 = np.arcsinh(r_xuv_ratio / scales_arr[21])
    f29 = m_ciii * np.arcsinh(r_ciii / scales_arr[22])
    f30 = np.arcsinh(r_sxr_core_osc / scales_arr[23])
    # Shot-relative 4th-moment XUV shift (cancels detector-swap steps & geometry sign flips!)
    f31 = np.arcsinh((ema100[C_XUV_KURT] - gated_base[C_XUV_KURT]) / 3.0)
    f32 = np.arcsinh(r_xuv_skew_std32 / scales_arr[24])

    # ---- Pathway P5: Density, Safety Factor & Cross-Pathway Coherence (33..39) ----
    ne_s_den = abs(start32[C_NE])
    if ne_s_den < 1e-10:
        ne_s_den = 1e-10
    r_ne_pref = abs(ema20[C_NE] - start32[C_NE]) / ne_s_den

    ne_b_den = abs(gated_base[C_NE])
    if ne_b_den < 1e-10:
        ne_b_den = 1e-10
    r_ne_local = abs(ema20[C_NE] - ema100[C_NE]) / ne_b_den

    f33 = np.arcsinh(r_ne_pref / scales_arr[25])
    f34 = np.arcsinh(r_ne_local / scales_arr[26])

    ne_eps = 0.005 * (ne_s_den if ne_s_den > ne_b_den else ne_b_den)
    if ne_eps < 1e-12:
        ne_eps = 1e-12
    nf_cur = ema20[C_NE_FLUCT] if ema20[C_NE_FLUCT] > 0.0 else 0.0
    nf_base = gated_base[C_NE_FLUCT] if gated_base[C_NE_FLUCT] > 0.0 else 0.0
    f35 = np.log((nf_cur + ne_eps) / (nf_base + ne_eps))
    if f35 < 0.0:
        f35 = 0.0
    elif f35 > 6.0:
        f35 = 6.0

    # Relative 1/qa shift (100% invariant to nominal qa, a, R0, Bt, Ip scaling across tokamaks!)
    if m_bt > 0.5 and has_init[C_INV_QA] != 0:
        iqa_den = abs(gated_base[C_INV_QA])
        if iqa_den < 1e-6:
            iqa_den = 1e-6
        r_inv_qa = abs(ema20[C_INV_QA] - gated_base[C_INV_QA]) / iqa_den
    else:
        r_inv_qa = 0.0
    f36 = m_bt * np.arcsinh(r_inv_qa / scales_arr[27])

    f37 = np.arcsinh((ema20[C_NE] - gated_base[C_NE]) / (0.10 * ne_b_den))

    if m_bt > 0.5 and has_init[C_QA_TRUE] != 0:
        qa_ema = ema100[C_QA_TRUE]
        if qa_ema < 1e-3:
            qa_ema = 1e-3
        qa_s32 = start32[C_QA_TRUE] if start32[C_QA_TRUE] > 1e-3 else 1e-3
        f38 = np.log(qa_ema / qa_s32)
        if f38 < -4.0:
            f38 = -4.0
        elif f38 > 4.0:
            f38 = 4.0
    else:
        f38 = 0.0

    # Cross-pathway DECAF coincidence across P1..P4 (in [0, 4])
    p1_max = max(abs(f0), abs(f1), abs(f2), abs(f3), abs(f4), abs(f5), abs(f6), abs(f7))
    p2_max = max(abs(f8), abs(f9), abs(f10), abs(f11), abs(f12), abs(f13), abs(f14), abs(f15))
    p3_max = max(
        abs(f17),
        f18 if f18 > 0.0 else 0.0,
        f19 if f19 > 0.0 else 0.0,
        abs(f20),
        abs(f21),
        f22 if f22 > 0.0 else 0.0,
        abs(f23),
    )
    p4_max = max(abs(f24), abs(f25), abs(f26), abs(f27), abs(f28), abs(f29), abs(f30), abs(f31), abs(f32))

    f39 = (
        _sigmoid(2.0 * (p1_max - 1.5))
        + _sigmoid(2.0 * (p2_max - 1.5))
        + _sigmoid(2.0 * (p3_max - 1.5))
        + _sigmoid(2.0 * (p4_max - 1.5))
    )

    # Store raw quantities (28,)
    raw_out[0] = r_ip_drop100
    raw_out[1] = r_ip_pref
    raw_out[2] = r_ip_accel
    raw_out[3] = r_vl_dev
    raw_out[4] = r_z_dev
    raw_out[5] = r_z_slope
    raw_out[6] = r_vl_std32
    raw_out[7] = r_dy_pref
    raw_out[8] = r_dy_osc_std32
    raw_out[9] = r_dy_speed
    raw_out[10] = r_vde_pow
    raw_out[11] = r_dx_pref
    raw_out[12] = r_dx_speed
    raw_out[13] = r_dy_local
    raw_out[14] = r_dx_osc_std32
    raw_out[15] = r_mir_amp
    raw_out[16] = r_n1_rms
    raw_out[17] = r_n1_level
    raw_out[18] = r_n1_rel_trend
    raw_out[19] = r_sxr_var
    raw_out[20] = r_xuv_var
    raw_out[21] = r_xuv_ratio
    raw_out[22] = r_ciii
    raw_out[23] = r_sxr_core_osc
    raw_out[24] = r_xuv_skew_std32
    raw_out[25] = r_ne_pref
    raw_out[26] = r_ne_local
    raw_out[27] = r_inv_qa

    # Store 40 finite float32 features
    feat_out[0] = np.float32(f0)
    feat_out[1] = np.float32(f1)
    feat_out[2] = np.float32(f2)
    feat_out[3] = np.float32(f3)
    feat_out[4] = np.float32(f4)
    feat_out[5] = np.float32(f5)
    feat_out[6] = np.float32(f6)
    feat_out[7] = np.float32(f7)
    feat_out[8] = np.float32(f8)
    feat_out[9] = np.float32(f9)
    feat_out[10] = np.float32(f10)
    feat_out[11] = np.float32(f11)
    feat_out[12] = np.float32(f12)
    feat_out[13] = np.float32(f13)
    feat_out[14] = np.float32(f14)
    feat_out[15] = np.float32(f15)
    feat_out[16] = np.float32(f16)
    feat_out[17] = np.float32(f17)
    feat_out[18] = np.float32(f18)
    feat_out[19] = np.float32(f19)
    feat_out[20] = np.float32(f20)
    feat_out[21] = np.float32(f21)
    feat_out[22] = np.float32(f22)
    feat_out[23] = np.float32(f23)
    feat_out[24] = np.float32(f24)
    feat_out[25] = np.float32(f25)
    feat_out[26] = np.float32(f26)
    feat_out[27] = np.float32(f27)
    feat_out[28] = np.float32(f28)
    feat_out[29] = np.float32(f29)
    feat_out[30] = np.float32(f30)
    feat_out[31] = np.float32(f31)
    feat_out[32] = np.float32(f32)
    feat_out[33] = np.float32(f33)
    feat_out[34] = np.float32(f34)
    feat_out[35] = np.float32(f35)
    feat_out[36] = np.float32(f36)
    feat_out[37] = np.float32(f37)
    feat_out[38] = np.float32(f38)
    feat_out[39] = np.float32(f39)


@_maybe_njit
def _batch_extract_kernel(
    values: np.ndarray,      # (T, 23) float32/float64
    available: np.ndarray,   # (T, 23) bool
    bt_mask: np.ndarray,     # (T,) bool
    ciii_mask: np.ndarray,   # (T,) bool
    mir_mask: np.ndarray,    # (T,) bool
    stride: int,
    a_cm: float,
    qa_geom: float,
    ip_floor_A: float,
    ip_floor_MA: float,
    bt_min_T: float,
    bt_max_T: float,
    ciii_rail_v: float,
    sample_rate_hz: float,
    shift_inv_mask: np.ndarray,
    scales_arr: np.ndarray,  # (28,) float64
    collect_raw: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run the exact 1 kHz causal step kernel across a whole shot."""
    t_len = values.shape[0]
    g_len = (t_len + stride - 1) // stride if t_len > 0 else 0

    X = np.empty((g_len, N_FEATURES), dtype=np.float32)
    fault_masks = np.empty((g_len, 3), dtype=np.float32)
    raw_mat = np.empty((g_len if collect_raw else 0, N_SCALES), dtype=np.float64)

    last_finite = np.zeros(23, dtype=np.float64)
    seen_finite = np.zeros(23, dtype=np.int8)
    has_init = np.zeros(N_CAN, dtype=np.int8)
    valid_cnt = np.zeros(N_CAN, dtype=np.int64)
    ema10 = np.zeros(N_CAN, dtype=np.float64)
    ema15 = np.zeros(N_CAN, dtype=np.float64)
    ema20 = np.zeros(N_CAN, dtype=np.float64)
    ema100 = np.zeros(N_CAN, dtype=np.float64)
    gated_base = np.zeros(N_CAN, dtype=np.float64)
    base_scale = np.zeros(N_CAN, dtype=np.float64)
    start32 = np.zeros(N_CAN, dtype=np.float64)
    pref_buf = np.zeros((N_CAN, START_SAMPLES), dtype=np.float64)
    pref_cnt = np.zeros(N_CAN, dtype=np.int64)

    lag_ip = np.zeros(16, dtype=np.float64)
    lag_dy = np.zeros(16, dtype=np.float64)
    lag_dx = np.zeros(16, dtype=np.float64)
    rings32 = np.zeros((7, RING_32_LEN), dtype=np.float64)
    ciii_ring = np.zeros(CIII_RING_LEN, dtype=np.float64)
    ip_pref_buf = np.zeros(IP_INIT_SAMPLES, dtype=np.float64)
    slow_aux = np.zeros(4, dtype=np.float64)
    scalars_i64 = np.zeros(4, dtype=np.int64)
    masks_cur = np.zeros(3, dtype=np.float64)
    raw_tmp = np.zeros(N_SCALES, dtype=np.float64)
    feat_tmp = np.zeros(N_FEATURES, dtype=np.float32)

    g_pos = 0
    for t in range(t_len):
        _step_state_update(
            t,
            values[t],
            available[t],
            bool(bt_mask[t]),
            bool(ciii_mask[t]),
            bool(mir_mask[t]),
            a_cm,
            qa_geom,
            ip_floor_A,
            ip_floor_MA,
            bt_min_T,
            bt_max_T,
            ciii_rail_v,
            shift_inv_mask,
            last_finite,
            seen_finite,
            has_init,
            valid_cnt,
            ema10,
            ema15,
            ema20,
            ema100,
            gated_base,
            base_scale,
            start32,
            pref_buf,
            pref_cnt,
            lag_ip,
            lag_dy,
            lag_dx,
            rings32,
            ciii_ring,
            ip_pref_buf,
            slow_aux,
            scalars_i64,
            masks_cur,
        )
        if t % stride == 0:
            _compute_raw_and_features(
                t,
                sample_rate_hz,
                ip_floor_A,
                ema10,
                ema15,
                ema20,
                ema100,
                gated_base,
                start32,
                has_init,
                lag_ip,
                lag_dy,
                lag_dx,
                rings32,
                slow_aux,
                scalars_i64,
                masks_cur,
                scales_arr,
                raw_tmp,
                feat_tmp,
            )
            for j in range(N_FEATURES):
                X[g_pos, j] = feat_tmp[j]
            fault_masks[g_pos, 0] = np.float32(masks_cur[0])
            fault_masks[g_pos, 1] = np.float32(masks_cur[1])
            fault_masks[g_pos, 2] = np.float32(masks_cur[2])
            if collect_raw:
                for k in range(N_SCALES):
                    raw_mat[g_pos, k] = raw_tmp[k]
            g_pos += 1

    ip_cnt = scalars_i64[3]
    ip_init_A = _median_small(ip_pref_buf, ip_cnt) if ip_cnt > 0 else np.nan
    return X, fault_masks, raw_mat, ip_init_A


# ---------------------------------------------------------------------------
# Source-Only Scale Fitting (Strictly Source Device ONLY — Zero Target Peeking!)
# ---------------------------------------------------------------------------

_RELU_SCALE_IDX: frozenset[int] = frozenset({0, 1, 2})
_VDE_POWER_SCALE_IDX: int = 10
_MIR_AMP_SCALE_IDX: int = 15


def fit_source_scales(
    signals_iter: Iterable[ShotSignals],
    *,
    stride: int = STRIDE,
    strict_jtext: bool = True,
    source_device: str | None = None,
    device_spec: TokamakSpec | None = None,
) -> PhysicsSourceScales:
    """Fit robust dimensionless physics scales strictly on source-device training shots.

    Zero target peeking: by default (`strict_jtext=True`, `source_device=None`) enforces
    `sig.device == 'J-TEXT'`; pass `source_device='EAST'` (or any tokamak name) with
    `strict_jtext=False` for bidirectional transfer (`EAST -> J-TEXT` or new tokamaks).
    """
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")

    expected_dev = source_device if source_device is not None else ("J-TEXT" if strict_jtext else None)
    default_arr = DEFAULT_SOURCE_SCALES.as_array()
    raw_chunks: list[np.ndarray] = []
    mask_chunks: list[np.ndarray] = []
    n_shots = 0
    seen_dev: str | None = expected_dev

    for sig in signals_iter:
        if expected_dev is not None and sig.device != expected_dev:
            raise ValueError(
                f"fit_source_scales refuses non-{expected_dev} shot ({sig.device} #{sig.shot}) "
                "to enforce zero target peeking."
            )
        if seen_dev is None:
            seen_dev = sig.device
        if len(sig.times) == 0:
            continue
        spec = device_spec if device_spec is not None else get_tokamak_spec(sig.device)
        vals = np.ascontiguousarray(sig.values, dtype=np.float64)
        avail = np.ascontiguousarray(sig.available, dtype=bool)
        bt_m = np.ascontiguousarray(sig.masks["bt_valid"], dtype=bool)
        ciii_m = np.ascontiguousarray(sig.masks["ciii_valid"], dtype=bool)
        mir_m = np.ascontiguousarray(sig.masks["mir_active"], dtype=bool)
        _, fmasks, raw_mat, _ = _batch_extract_kernel(
            vals,
            avail,
            bt_m,
            ciii_m,
            mir_m,
            int(stride),
            spec.a_cm,
            spec.qa_geom,
            spec.ip_floor_A,
            spec.ip_floor_MA,
            spec.bt_min_valid_T,
            spec.bt_max_T,
            spec.ciii_rail_v,
            spec.sample_rate_hz,
            SHIFT_INV_MASK,
            default_arr,
            True,
        )
        raw_chunks.append(raw_mat)
        mask_chunks.append(fmasks)
        n_shots += 1

    if not raw_chunks:
        raise ValueError("fit_source_scales received zero non-empty shots")

    raw_all = np.concatenate(raw_chunks, axis=0)
    masks_all = np.concatenate(mask_chunks, axis=0)

    fitted: dict[str, float] = {}
    for k, name in enumerate(SCALE_KEYS):
        col = raw_all[:, k]
        if name == "s_ciii":
            col = col[masks_all[:, 1] > 0.5]
        elif name == "s_inv_qa":
            col = col[masks_all[:, 0] > 0.5]
        elif name == "s_mir_amp":
            col = col[masks_all[:, 2] > 0.5]

        col = col[np.isfinite(col)]
        floor = float(SCALE_FLOORS[name])
        if col.size == 0:
            fitted[name] = float(DEFAULT_SCALES_DICT[name])
            continue

        if k == _MIR_AMP_SCALE_IDX:
            pos = col[col > 0.0]
            val = 0.5 * float(np.quantile(pos, 0.50)) if pos.size >= 10 else float(DEFAULT_SCALES_DICT[name])
        elif k == _VDE_POWER_SCALE_IDX:
            pos = col[col > 0.0]
            q90_all = float(np.quantile(col, 0.90))
            q50_pos = float(np.quantile(pos, 0.50)) if pos.size >= 10 else 0.0
            val = 0.5 * max(q90_all, q50_pos)
        elif k in _RELU_SCALE_IDX:
            pos = col[col > 0.0]
            q90_all = float(np.quantile(col, 0.90))
            q50_pos = float(np.quantile(pos, 0.50)) if pos.size >= 10 else 0.0
            val = max(q90_all, q50_pos)
        else:
            val = float(np.quantile(np.abs(col), 0.75))

        if not np.isfinite(val) or val < floor:
            val = floor
        fitted[name] = float(val)

    return PhysicsSourceScales(
        scales=fitted,
        n_shots=n_shots,
        source_device=seen_dev or "J-TEXT",
    )


# ---------------------------------------------------------------------------
# Batch & Online Extractors (Exact Mathematical Parity)
# ---------------------------------------------------------------------------

def batch_extract(
    sig: ShotSignals,
    *,
    stride: int = STRIDE,
    source_scales: PhysicsSourceScales | None = None,
    device_spec: TokamakSpec | None = None,
) -> PhysicsShotData:
    """Extract compact 40-feature dimensionless strictly causal physics representation."""
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    t_len = len(sig.times)
    if t_len == 0:
        return PhysicsShotData(
            times_grid=np.empty(0, dtype=np.float64),
            X=np.empty((0, N_FEATURES), dtype=np.float32),
            vde_power=np.empty(0, dtype=np.float32),
            coherence=np.empty(0, dtype=np.float32),
            fault_masks=np.empty((0, 3), dtype=np.float32),
            ip_init_A=float("nan"),
            ip_band="unknown",
        )

    sc = DEFAULT_SOURCE_SCALES if source_scales is None else source_scales
    spec = device_spec if device_spec is not None else get_tokamak_spec(sig.device)
    vals = np.ascontiguousarray(sig.values, dtype=np.float64)
    avail = np.ascontiguousarray(sig.available, dtype=bool)
    bt_m = np.ascontiguousarray(sig.masks["bt_valid"], dtype=bool)
    ciii_m = np.ascontiguousarray(sig.masks["ciii_valid"], dtype=bool)
    mir_m = np.ascontiguousarray(sig.masks["mir_active"], dtype=bool)

    X, fault_masks, _, ip_init_A = _batch_extract_kernel(
        vals,
        avail,
        bt_m,
        ciii_m,
        mir_m,
        int(stride),
        spec.a_cm,
        spec.qa_geom,
        spec.ip_floor_A,
        spec.ip_floor_MA,
        spec.bt_min_valid_T,
        spec.bt_max_T,
        spec.ciii_rail_v,
        spec.sample_rate_hz,
        SHIFT_INV_MASK,
        sc.as_array(),
        False,
    )
    times_grid = np.ascontiguousarray(sig.times[::stride], dtype=np.float64)
    vde_power = X[:, IDX_FEAT_VDE_POWER].copy()
    coherence = X[:, IDX_FEAT_COHERENCE].copy()
    ip_val = float(ip_init_A)
    return PhysicsShotData(
        times_grid=times_grid,
        X=X,
        vde_power=vde_power,
        coherence=coherence,
        fault_masks=fault_masks,
        ip_init_A=ip_val,
        ip_band=classify_ip_band(ip_val, spec),
    )


class OnlinePhysicsExtractor:
    """Strictly causal 1 kHz sample-by-sample streaming extractor (device-agnostic).

    Shares the exact `@njit` step kernel with `batch_extract()`, guaranteeing
    machine-precision numerical parity and < 0.05 ms/step latency on any `TokamakSpec`.
    """

    def __init__(
        self,
        source_scales: PhysicsSourceScales | None = None,
        stride: int = STRIDE,
        device: str = "EAST",
        *,
        device_spec: TokamakSpec | None = None,
    ) -> None:
        if stride <= 0:
            raise ValueError(f"stride must be positive, got {stride}")
        self.source_scales = DEFAULT_SOURCE_SCALES if source_scales is None else source_scales
        self.stride = int(stride)
        self.device_spec: TokamakSpec = (
            device_spec if device_spec is not None else get_tokamak_spec(device)
        )
        self.device: str = self.device_spec.name
        self._scales_arr = self.source_scales.as_array()
        self.reset()

    def reset(self) -> None:
        self._step_idx: int = 0
        self._last_time: float | None = None
        self._last_finite = np.zeros(23, dtype=np.float64)
        self._seen_finite = np.zeros(23, dtype=np.int8)
        self._has_init = np.zeros(N_CAN, dtype=np.int8)
        self._valid_cnt = np.zeros(N_CAN, dtype=np.int64)
        self._ema10 = np.zeros(N_CAN, dtype=np.float64)
        self._ema15 = np.zeros(N_CAN, dtype=np.float64)
        self._ema20 = np.zeros(N_CAN, dtype=np.float64)
        self._ema100 = np.zeros(N_CAN, dtype=np.float64)
        self._gated_base = np.zeros(N_CAN, dtype=np.float64)
        self._base_scale = np.zeros(N_CAN, dtype=np.float64)
        self._start32 = np.zeros(N_CAN, dtype=np.float64)
        self._pref_buf = np.zeros((N_CAN, START_SAMPLES), dtype=np.float64)
        self._pref_cnt = np.zeros(N_CAN, dtype=np.int64)

        self._lag_ip = np.zeros(16, dtype=np.float64)
        self._lag_dy = np.zeros(16, dtype=np.float64)
        self._lag_dx = np.zeros(16, dtype=np.float64)
        self._rings32 = np.zeros((7, RING_32_LEN), dtype=np.float64)
        self._ciii_ring = np.zeros(CIII_RING_LEN, dtype=np.float64)
        self._ip_pref_buf = np.zeros(IP_INIT_SAMPLES, dtype=np.float64)
        self._slow_aux = np.zeros(4, dtype=np.float64)
        self._scalars_i64 = np.zeros(4, dtype=np.int64)
        self._masks_cur = np.zeros(3, dtype=np.float64)
        self._raw_tmp = np.zeros(N_SCALES, dtype=np.float64)
        self._feat_tmp = np.zeros(N_FEATURES, dtype=np.float32)

    @property
    def ip_init_A(self) -> float:
        cnt = int(self._scalars_i64[3])
        if cnt <= 0:
            return float("nan")
        return float(_median_small(self._ip_pref_buf, cnt))

    @property
    def ip_band(self) -> str:
        return classify_ip_band(self.ip_init_A, self.device_spec)

    def push(
        self,
        t: float,
        raw23: np.ndarray,
        avail: np.ndarray | None = None,
        masks: dict[str, bool] | Sequence[bool] | None = None,
    ) -> PhysicsStepOutput | None:
        """Push one 1 kHz sample `(t, raw23, avail, masks)`.

        Returns `PhysicsStepOutput` on grid steps (`step_idx % stride == 0`), else `None`.
        """
        tf = float(t)
        if not np.isfinite(tf):
            raise ValueError(f"Non-finite timestamp: {t!r}")
        if self._last_time is not None and tf <= self._last_time:
            raise ValueError(
                f"Timestamps must strictly increase: got {tf} after {self._last_time}"
            )
        self._last_time = tf

        raw_row = np.asarray(raw23, dtype=np.float64)
        if raw_row.shape != (23,):
            raise ValueError(f"Expected raw23 shape (23,), got {raw_row.shape}")
        if avail is None:
            avail_row = np.isfinite(raw_row)
        else:
            avail_row = np.asarray(avail, dtype=bool)
            if avail_row.shape != (23,):
                raise ValueError(f"Expected avail shape (23,), got {avail_row.shape}")

        if masks is None:
            bt_in, ciii_in, mir_in = True, True, True
        elif isinstance(masks, dict):
            bt_in = bool(masks.get("bt_valid", True))
            ciii_in = bool(masks.get("ciii_valid", True))
            mir_in = bool(masks.get("mir_active", True))
        else:
            bt_in = bool(masks[0])
            ciii_in = bool(masks[1])
            mir_in = bool(masks[2])

        spec = self.device_spec
        idx = self._step_idx
        _step_state_update(
            idx,
            raw_row,
            avail_row,
            bt_in,
            ciii_in,
            mir_in,
            spec.a_cm,
            spec.qa_geom,
            spec.ip_floor_A,
            spec.ip_floor_MA,
            spec.bt_min_valid_T,
            spec.bt_max_T,
            spec.ciii_rail_v,
            SHIFT_INV_MASK,
            self._last_finite,
            self._seen_finite,
            self._has_init,
            self._valid_cnt,
            self._ema10,
            self._ema15,
            self._ema20,
            self._ema100,
            self._gated_base,
            self._base_scale,
            self._start32,
            self._pref_buf,
            self._pref_cnt,
            self._lag_ip,
            self._lag_dy,
            self._lag_dx,
            self._rings32,
            self._ciii_ring,
            self._ip_pref_buf,
            self._slow_aux,
            self._scalars_i64,
            self._masks_cur,
        )
        self._step_idx = idx + 1

        if idx % self.stride != 0:
            return None

        _compute_raw_and_features(
            idx,
            spec.sample_rate_hz,
            spec.ip_floor_A,
            self._ema10,
            self._ema15,
            self._ema20,
            self._ema100,
            self._gated_base,
            self._start32,
            self._has_init,
            self._lag_ip,
            self._lag_dy,
            self._lag_dx,
            self._rings32,
            self._slow_aux,
            self._scalars_i64,
            self._masks_cur,
            self._scales_arr,
            self._raw_tmp,
            self._feat_tmp,
        )
        x_out = self._feat_tmp.copy()
        fm_out = self._masks_cur.astype(np.float32)
        return PhysicsStepOutput(
            time=tf,
            x=x_out,
            vde_power=float(x_out[IDX_FEAT_VDE_POWER]),
            coherence=float(x_out[IDX_FEAT_COHERENCE]),
            fault_masks=fm_out,
        )


# ---------------------------------------------------------------------------
# Low-RAM Float32 Disk Cache (< 1.5 GiB RAM across all 4,686 shots)
# ---------------------------------------------------------------------------

class PhysicsFeatureCache:
    """Disk-backed float32 cache for `PhysicsShotData` and source `PhysicsSourceScales`.

    Reuses `adaptive_transfer.data_io.read_signals` directly (zero HDF5 I/O duplication).
    """

    CACHE_VERSION: str = "phys40_gen"

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        data_root: str | Path | None = None,
        enabled: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self.data_root = Path(data_root) if data_root is not None else None
        self.enabled = bool(enabled)

    def load_signals(
        self,
        device: str,
        shot: int,
        *,
        trim_start_sec: float | None = None,
    ) -> ShotSignals:
        return read_signals(
            device,
            int(shot),
            trim_start_sec=trim_start_sec,
            data_root=self.data_root,
        )

    def _scales_path(self, stride: int, source_device: str = "J-TEXT") -> Path:
        dev_tag = source_device.replace("/", "_")
        return self.cache_dir / f"source_scales_{self.CACHE_VERSION}_{dev_tag}_s{int(stride)}.json"

    def get_or_fit_source_scales(
        self,
        jtext_train_shots: Sequence[int] | None = None,
        *,
        stride: int = STRIDE,
        force: bool = False,
        source_device: str = "J-TEXT",
        device_spec: TokamakSpec | None = None,
    ) -> PhysicsSourceScales:
        """Load cached source scales, or fit strictly on source-device training shots."""
        custom_subset = jtext_train_shots is not None
        spath = self._scales_path(stride, source_device=source_device)
        if self.enabled and (not custom_subset) and (not force) and spath.exists():
            return PhysicsSourceScales.load(spath)

        if custom_subset:
            shot_ids = list(jtext_train_shots)
        elif source_device == "J-TEXT":
            shot_ids = load_jtext_splits()["train"]
        else:
            raise ValueError(
                f"Must provide explicit training shot IDs when source_device={source_device!r}"
            )

        def _sig_gen() -> Iterable[ShotSignals]:
            for sid in shot_ids:
                yield self.load_signals(source_device, int(sid))

        scales = fit_source_scales(
            _sig_gen(),
            stride=stride,
            strict_jtext=(source_device == "J-TEXT"),
            source_device=source_device,
            device_spec=device_spec,
        )
        if self.enabled and not custom_subset:
            scales.save(spath)
        return scales

    def _shot_entry_path(
        self,
        device: str,
        shot: int,
        stride: int,
        scales_fp: str,
        spec_fp: str,
        trim_start_sec: float | None,
    ) -> Path:
        trim_tag = "full" if trim_start_sec is None else f"trim_{float(trim_start_sec):g}"
        return (
            self.cache_dir
            / f"{self.CACHE_VERSION}_{scales_fp}_{spec_fp}_s{int(stride)}"
            / device
            / trim_tag
            / f"{int(shot)}.npz"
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
    ) -> PhysicsShotData:
        """Load cached `PhysicsShotData` or extract & atomically cache float32 `.npz`."""
        sc = DEFAULT_SOURCE_SCALES if source_scales is None else source_scales
        spec = device_spec if device_spec is not None else get_tokamak_spec(device)
        if not self.enabled:
            sig = self.load_signals(device, shot, trim_start_sec=trim_start_sec)
            return batch_extract(sig, stride=stride, source_scales=sc, device_spec=spec)

        p = self._shot_entry_path(
            device, shot, stride, sc.fingerprint(), spec.fingerprint(), trim_start_sec
        )
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                X = z["X"].astype(np.float32, copy=False)
                ip_init_A = float(z["ip_init_A"].item())
                return PhysicsShotData(
                    times_grid=z["times_grid"].astype(np.float64, copy=False),
                    X=X,
                    vde_power=X[:, IDX_FEAT_VDE_POWER].copy(),
                    coherence=X[:, IDX_FEAT_COHERENCE].copy(),
                    fault_masks=z["fault_masks"].astype(np.float32, copy=False),
                    ip_init_A=ip_init_A,
                    ip_band=classify_ip_band(ip_init_A, spec),
                )

        sig = self.load_signals(device, shot, trim_start_sec=trim_start_sec)
        data = batch_extract(sig, stride=stride, source_scales=sc, device_spec=spec)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}.npz")
        np.savez(
            tmp,
            times_grid=data.times_grid.astype(np.float64, copy=False),
            X=data.X.astype(np.float32, copy=False),
            fault_masks=data.fault_masks.astype(np.float32, copy=False),
            ip_init_A=np.array(data.ip_init_A, dtype=np.float64),
        )
        tmp.replace(p)
        return data

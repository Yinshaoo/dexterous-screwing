"""Zero-dependency shared dual-modality skin tactile proxy & SDK 2.0.0 contract.

Requires ONLY Python 3 standard library + NumPy (NO Newton, NO MuJoCo, NO PyTorch, NO SB3!).

Permanent 2x2 Single-Hand Policy Standard (`hand_side` x `modality`):
  - `hand_side`: `"left"` and `"right"` (built, trained, and audited separately; never mirrored for chiral tasks).
  - `modality`:
      * `"no_tactile"`: 100% pure-proprioception deployable Actor (`tactile_feature_dim == 0`, strict 0.0 leakage).
      * `"with_tactile"`: proprioception + normalized 6-slot skin tactile proxy (`tactile_feature_dim == 36`).

SDK 2.0.0 Skin Tactile Protocol Alignment (`AGIMani/a3.2_cpp_sdk_v2`, `A3_SDK_VERSION = "2.0.0"`, `v2.0.0-docs-r3`):
  - Skin tactile sensing uses `kFunTouchData` (`0x04`) via `touch()` and host-side 3.0 s max-baseline
    subtraction via `zeroTouch()`, across fixed `kTouchSlotNum = 6` slots:
      * Slot 0: `thumb`
      * Slot 1: `index`
      * Slot 2: `middle`
      * Slot 3: `ring`
      * Slot 4: `little`
      * Slot 5: `palm_aux` (palm / auxiliary touch slot)
  - Supported `TouchSlot` modes: `0 = Adc`, `1 = Force`, `2 = Combined`.
  - STRICT PROTOCOL SEPARATION: Skin tactile (`kFunTouchData 0x04 / touch() / zeroTouch()`) is completely
    separate from motor touch-key IQ feedforward (`setTouchIqFeed`, CAN `0x212`, which is NOT skin tactile
    sensing and NOT a force/tactile feedback sensor). `setTouchIqFeed` MUST NEVER be conflated with or
    substituted for skin tactile inputs.
  - HARDWARE CALIBRATION GATE: Uncalibrated `Adc`, `Force`, and `Combined` readings are NOT physically
    equivalent to simulated Newton forces until per-slot gain/full-scale calibration and host-side 3.0 s
    max-baseline subtraction via `zeroTouch()` have been verified on the target physical hand.

Per-Task Simulation Tactile Contracts (`TASK_TACTILE_CONTRACTS`):
  Each A3.2_v1.2 task uses the identical 36D SDK 2.0.0 schema, but differs in contact-force normalization,
  force metric, and local-frame centroid definition. Cross-task bundle reuse MUST check scale & centroid
  compatibility (never silently feed a 6.0 N single-screw policy with 4.0 N multi-screw normalization!):
    1. `single_screw` (`a32_knob_sim2real`):
         - `force_full_scale_n = 6.0` N (3D resultant force norm `||F||_2`)
         - Centroid: link-local `(X, Y)` normalized by `15 mm` (fingers 0..4) / `40 mm` (palm slot 5)
    2. `multi_screw` (`a32_multi_knob`):
         - `force_full_scale_n = 4.0` N (3D resultant force norm `||F||_2`)
         - Centroid: `(0.0, 0.0)` placeholder during native multi-screw RL training
    3. `ph2_screwdriver` (`a32_ph2_screwdriver`):
         - `force_full_scale_n = 4.0` N (substep peak normal force `max_substep F_n`)
         - Centroid: link-local `(X, Z)` normalized by `18 mm` (fingers 0..4) / `45 mm` (palm slot 5)

Multi-Taxel Grid Aggregation Caveat (`taxel_aggregation`):
  - `TactileProxyConfig.taxel_aggregation` defaults to `"mean"` across finite taxels in a `(rows, cols)` slot.
  - On real physical multi-taxel skin arrays (e.g. 4x4 or 8x8) under localized fingertip contact, `"mean"`
    dilutes the apparent force by the active-taxel fraction (`k_active / (rows * cols)`), whereas `"sum"`
    preserves total slot force (for per-taxel force units) and `"max"` tracks peak localized pressure.
  - Calibrate `taxel_aggregation`, `force_full_scale`, and `calibration_gain` empirically on the target hand
    before setting `calibrated_for_hardware=True`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Callable

import numpy as np

from a32_knob_sim2real.sdk_v2 import (
    A3_SDK_INTERFACE_RELEASE,
    A3_SDK_SOURCE_REPO,
    A3_SDK_VERSION,
    VALID_HAND_SIDES,
)


# ---------------------------------------------------------------------------
# Permanent Dual-Modality & SDK 2.0.0 Skin Tactile Constants
# ---------------------------------------------------------------------------

MODALITY_NO_TACTILE = "no_tactile"
MODALITY_WITH_TACTILE = "with_tactile"
VALID_MODALITIES: tuple[str, ...] = (MODALITY_NO_TACTILE, MODALITY_WITH_TACTILE)

# Matches `kTouchSlotNum = 6` in `AGIMani/a3.2_cpp_sdk_v2`.
TOUCH_SLOT_COUNT = 6
TOUCH_SLOT_NAMES: tuple[str, ...] = (
    "thumb",
    "index",
    "middle",
    "ring",
    "little",
    "palm_aux",
)
TOUCH_SLOT_INDICES: dict[str, int] = {name: i for i, name in enumerate(TOUCH_SLOT_NAMES)}

# SDK 2.0.0 `TouchSlot::mode` enum values.
TOUCH_MODE_ADC = 0
TOUCH_MODE_FORCE = 1
TOUCH_MODE_COMBINED = 2
VALID_TOUCH_MODES: tuple[int, ...] = (TOUCH_MODE_ADC, TOUCH_MODE_FORCE, TOUCH_MODE_COMBINED)
TOUCH_MODE_NAMES: dict[int, str] = {
    TOUCH_MODE_ADC: "Adc",
    TOUCH_MODE_FORCE: "Force",
    TOUCH_MODE_COMBINED: "Combined",
}

# SDK 2.0.0 protocol identifiers (strictly separating skin tactile from motor Iq feed).
SDK2_TOUCH_FUN_CODE = 0x04
SDK2_TOUCH_PROTOCOL = "kFunTouchData_0x04"
SDK2_TOUCH_READ_API = "touch()"
SDK2_TOUCH_ZERO_API = "zeroTouch()"
SDK2_ZERO_TOUCH_WINDOW_S = 3.0

SDK2_IQ_FEED_CAN_ID = 0x212
SDK2_IQ_FEED_API = "setTouchIqFeed"

TACTILE_IQ_FEED_SEPARATION_NOTE = (
    "Skin tactile sensing comes exclusively from SDK 2.0.0 kFunTouchData (0x04) via touch() / zeroTouch() "
    "(host-side 3.0 s max-baseline subtraction) across kTouchSlotNum=6 slots (0..4 fingers + 5 palm/aux). "
    "It is strictly separate from motor touch-key IQ feedforward setTouchIqFeed (CAN 0x212), which is NOT "
    "skin tactile sensing and MUST NOT be used as or conflated with with_tactile skin tactile observations."
)

TACTILE_CALIBRATION_NOTE = (
    "Uncalibrated TouchSlot readings (mode 0=Adc, 1=Force, 2=Combined) require real-hardware calibration "
    "and are not directly interchangeable with simulated contact forces. Before deploying a with_tactile "
    "policy on physical hardware, characterize per-slot full-scale gain/offset on the real skin sensors "
    "and run the host-side 3.0 s max-baseline subtraction zeroTouch() procedure."
)

TACTILE_TAXEL_AGGREGATION_NOTE = (
    "taxel_aggregation='mean' averages across all finite taxels in a (rows x cols) TouchSlot grid. "
    "On real multi-taxel skin grids under localized fingertip contact, 'mean' dilutes the signal by the "
    "active-taxel fraction (k_active / (rows * cols)); use 'sum' for total slot force (per-taxel N) or "
    "'max' for peak taxel load, matched to empirical hardware calibration."
)


@dataclass(frozen=True)
class TaskTactileContract:
    """Explicit per-task simulation-to-deployment tactile normalization & centroid contract."""

    task_id: str
    force_full_scale_n: float
    force_metric: str
    centroid_axes: str
    finger_centroid_scale_m: float
    palm_centroid_scale_m: float
    notes: str


TASK_TACTILE_CONTRACTS: dict[str, TaskTactileContract] = {
    "single_screw": TaskTactileContract(
        task_id="single_screw",
        force_full_scale_n=6.0,
        force_metric="3d_resultant_l2",
        centroid_axes="local_xy",
        finger_centroid_scale_m=0.015,
        palm_centroid_scale_m=0.040,
        notes=(
            "Single-screw (a32_knob_sim2real): 6.0 N full-scale 3D resultant ||F||_2, "
            "link-local (X, Y) centroid scaled by 15 mm (fingers) / 40 mm (palm)."
        ),
    ),
    "multi_screw": TaskTactileContract(
        task_id="multi_screw",
        force_full_scale_n=4.0,
        force_metric="3d_resultant_l2",
        centroid_axes="zero_placeholder",
        finger_centroid_scale_m=0.0,
        palm_centroid_scale_m=0.0,
        notes=(
            "Multi-screw (a32_multi_knob): 4.0 N full-scale 3D resultant ||F||_2, "
            "(0, 0) centroid placeholder in native RL training."
        ),
    ),
    "ph2_screwdriver": TaskTactileContract(
        task_id="ph2_screwdriver",
        force_full_scale_n=4.0,
        force_metric="normal_substep_peak",
        centroid_axes="local_xz",
        finger_centroid_scale_m=0.018,
        palm_centroid_scale_m=0.045,
        notes=(
            "PH2 screwdriver (a32_ph2_screwdriver): 4.0 N full-scale normal substep peak, "
            "link-local (X, Z) centroid scaled by 18 mm (fingers) / 45 mm (palm)."
        ),
    ),
}


def get_task_tactile_contract(task_id: str) -> TaskTactileContract:
    """Return the canonical `TaskTactileContract` for a registered A3.2_v1.2 task."""
    if task_id not in TASK_TACTILE_CONTRACTS:
        raise TactileContractError(
            f"Unknown tactile task_id={task_id!r}; expected one of {tuple(TASK_TACTILE_CONTRACTS)}"
        )
    return TASK_TACTILE_CONTRACTS[task_id]


def validate_tactile_scale_compatibility(
    source_scale_n: float,
    target_scale_n: float,
    *,
    context: str = "",
    rtol: float = 1e-6,
) -> None:
    """Fail closed if two tactile pipelines normalize contact force with mismatched full-scale Newtons."""
    for label, val in (("source_scale_n", source_scale_n), ("target_scale_n", target_scale_n)):
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise TactileContractError(f"{label} must be a non-bool finite float > 0, got {val!r}")
        if not (math.isfinite(float(val)) and float(val) > 0.0):
            raise TactileContractError(f"{label} must be finite > 0, got {val!r}")
    src_f, dst_f = float(source_scale_n), float(target_scale_n)
    if not math.isclose(src_f, dst_f, rel_tol=rtol, abs_tol=1e-9):
        prefix = f"{context}: " if context else ""
        raise TactileContractError(
            f"{prefix}Tactile force full-scale mismatch ({src_f:.3f} N vs {dst_f:.3f} N, "
            f"ratio={src_f / dst_f:.3f}x). Explicitly align/adapt tactile force_full_scale "
            f"(and centroid axes) before cross-task reuse."
        )

# Fixed-length Actor feature layout for `with_tactile` policies (6 slots x 6 features = 36D).
TACTILE_SCHEMA_VERSION = 1
TACTILE_FEATURES_PER_SLOT = 6
TACTILE_FEATURE_DIM = TOUCH_SLOT_COUNT * TACTILE_FEATURES_PER_SLOT  # 36

SLICE_VALID_MASK = slice(0, 6)
SLICE_FORCE_NORM = slice(6, 12)
SLICE_CONTACT_FLAG = slice(12, 18)
SLICE_CENTROID_U = slice(18, 24)
SLICE_CENTROID_V = slice(24, 30)
SLICE_FORCE_DELTA = slice(30, 36)

TACTILE_FEATURE_LAYOUT: tuple[tuple[str, int, int], ...] = (
    ("touch_valid_mask", 0, 6),
    ("force_norm", 6, 12),
    ("contact_flag", 12, 18),
    ("centroid_u", 18, 24),
    ("centroid_v", 24, 30),
    ("force_delta", 30, 36),
)

_FORBIDDEN_IQ_OR_PRIV_TOKENS: tuple[str, ...] = (
    "settouchiqfeed",
    "0x212",
    "iq_feed",
    "iqfeed",
    "motor_iq",
    "qfrc_applied",
    "xfrc_applied",
    "priv_obs",
)

_VALID_AGGREGATIONS: tuple[str, ...] = ("mean", "max", "sum")
_VALID_COMBINED_LAYOUTS: tuple[str, ...] = ("chw", "hwc")


def _is_strict_int(value: Any) -> bool:
    """Return True iff `value` is an integer and strictly NOT a boolean."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


class TactileContractError(ValueError):
    """Raised when dual-modality metadata, dimensions, protocol source, or leakage checks fail."""


class TouchSlotSchemaError(ValueError):
    """Raised when an SDK 2.0.0 `TouchSlot`-like reading violates the 6-slot schema."""


# ---------------------------------------------------------------------------
# Configuration, Domain Randomization Parameters & Frame Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TactileProxyConfig:
    """Configuration for 6-slot tactile DR (sim) and SDK 2.0.0 `TouchSlot` decoding (real hardware).

    Defaults enforce heavy Sim-to-Real tactile DR:
      - Gain: 0.5x to 2.0x per slot
      - Deadzone: [0.0, 0.10] normalized load
      - Zero-baseline offset & drift: mimics residual error after host-side 3.0 s max-baseline subtraction via `zeroTouch()`
      - Latency: 0 to 3 control ticks (0..60 ms at 50 Hz)
      - Dropout / dead-slot: persistent per-episode dead slots + transient per-step packet dropout
      - Saturation: per-slot ceiling in [0.65, 1.0] normalized load
    """

    gain_range: tuple[float, float] = (0.5, 2.0)
    deadzone_range: tuple[float, float] = (0.0, 0.10)
    baseline_offset_range: tuple[float, float] = (-0.08, 0.08)
    baseline_drift_rate_per_s_range: tuple[float, float] = (-0.005, 0.005)
    noise_std_range: tuple[float, float] = (0.0, 0.03)
    saturation_range: tuple[float, float] = (0.65, 1.0)
    dead_slot_prob: float = 0.10
    max_dead_slots: int = 2
    step_dropout_prob_range: tuple[float, float] = (0.0, 0.05)
    latency_steps_range: tuple[int, int] = (0, 3)
    centroid_noise_std_range: tuple[float, float] = (0.0, 0.08)
    contact_threshold_norm: float = 0.02

    # Normalization divisors for `decode_sdk2_touch_slots` (default 1.0 for pre-normalized [0, 1] inputs;
    # task deployers MUST pass their task's calibrated Newton full-scale — e.g. 6.0 N for single-screw,
    # 4.0 N for multi-screw and PH2 — or empirical physical sensor full-scale on real hardware).
    # Note on `taxel_aggregation`: "mean" dilutes localized contact on multi-taxel grids by active-taxel
    # fraction; prefer "sum" (total slot force) or "max" (peak taxel) when calibrated on real MxN grids.
    adc_full_scale: float = 1.0
    force_full_scale: float = 1.0
    combined_full_scale: float = 1.0
    taxel_aggregation: str = "mean"

    def __post_init__(self) -> None:
        g_lo, g_hi = self.gain_range
        if not (math.isfinite(g_lo) and math.isfinite(g_hi) and 0.0 < g_lo <= g_hi):
            raise ValueError(f"Invalid gain_range={self.gain_range!r}; require 0 < lo <= hi")
        dz_lo, dz_hi = self.deadzone_range
        if not (math.isfinite(dz_lo) and math.isfinite(dz_hi) and 0.0 <= dz_lo <= dz_hi < 1.0):
            raise ValueError(f"Invalid deadzone_range={self.deadzone_range!r}; require 0 <= lo <= hi < 1")
        bo_lo, bo_hi = self.baseline_offset_range
        if not (math.isfinite(bo_lo) and math.isfinite(bo_hi) and bo_lo <= bo_hi):
            raise ValueError(f"Invalid baseline_offset_range={self.baseline_offset_range!r}")
        dr_lo, dr_hi = self.baseline_drift_rate_per_s_range
        if not (math.isfinite(dr_lo) and math.isfinite(dr_hi) and dr_lo <= dr_hi):
            raise ValueError(f"Invalid baseline_drift_rate_per_s_range={self.baseline_drift_rate_per_s_range!r}")
        ns_lo, ns_hi = self.noise_std_range
        if not (math.isfinite(ns_lo) and math.isfinite(ns_hi) and 0.0 <= ns_lo <= ns_hi):
            raise ValueError(f"Invalid noise_std_range={self.noise_std_range!r}")
        sat_lo, sat_hi = self.saturation_range
        if not (math.isfinite(sat_lo) and math.isfinite(sat_hi) and 0.0 < sat_lo <= sat_hi <= 1.0):
            raise ValueError(f"Invalid saturation_range={self.saturation_range!r}; require 0 < lo <= hi <= 1")
        if not (math.isfinite(self.dead_slot_prob) and 0.0 <= self.dead_slot_prob <= 1.0):
            raise ValueError(f"Invalid dead_slot_prob={self.dead_slot_prob!r}")
        if not (_is_strict_int(self.max_dead_slots) and 0 <= int(self.max_dead_slots) <= TOUCH_SLOT_COUNT):
            raise ValueError(f"Invalid max_dead_slots={self.max_dead_slots!r}; expected non-bool int in 0..{TOUCH_SLOT_COUNT}")
        dp_lo, dp_hi = self.step_dropout_prob_range
        if not (math.isfinite(dp_lo) and math.isfinite(dp_hi) and 0.0 <= dp_lo <= dp_hi <= 1.0):
            raise ValueError(f"Invalid step_dropout_prob_range={self.step_dropout_prob_range!r}")
        lat_lo, lat_hi = self.latency_steps_range
        if not (_is_strict_int(lat_lo) and _is_strict_int(lat_hi) and 0 <= int(lat_lo) <= int(lat_hi)):
            raise ValueError(f"Invalid latency_steps_range={self.latency_steps_range!r}; expected non-bool ints with 0 <= lo <= hi")
        cn_lo, cn_hi = self.centroid_noise_std_range
        if not (math.isfinite(cn_lo) and math.isfinite(cn_hi) and 0.0 <= cn_lo <= cn_hi):
            raise ValueError(f"Invalid centroid_noise_std_range={self.centroid_noise_std_range!r}")
        if not (math.isfinite(self.contact_threshold_norm) and 0.0 <= self.contact_threshold_norm < 1.0):
            raise ValueError(f"Invalid contact_threshold_norm={self.contact_threshold_norm!r}")
        for name, val in (
            ("adc_full_scale", self.adc_full_scale),
            ("force_full_scale", self.force_full_scale),
            ("combined_full_scale", self.combined_full_scale),
        ):
            if not (math.isfinite(val) and val > 0.0):
                raise ValueError(f"Invalid {name}={val!r}; must be finite > 0")
        if self.taxel_aggregation not in _VALID_AGGREGATIONS:
            raise ValueError(
                f"Invalid taxel_aggregation={self.taxel_aggregation!r}; expected one of {_VALID_AGGREGATIONS}"
            )


def _as_slot_vec(x: Any, name: str, *, dtype: Any = np.float64) -> np.ndarray:
    arr = np.asarray(x, dtype=dtype).copy()
    if arr.shape != (TOUCH_SLOT_COUNT,):
        raise ValueError(f"{name} must have shape ({TOUCH_SLOT_COUNT},), got {arr.shape}")
    if dtype != bool and not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


@dataclass
class TactileDRParams:
    """Episode-level domain randomization parameters for the 6-slot skin tactile proxy."""

    gain: np.ndarray
    deadzone: np.ndarray
    baseline_offset: np.ndarray
    baseline_drift_rate_per_s: np.ndarray
    noise_std: np.ndarray
    saturation_norm: np.ndarray
    dead_slot_mask: np.ndarray
    step_dropout_prob: float = 0.0
    latency_steps: int = 0
    centroid_noise_std: float = 0.0

    def __post_init__(self) -> None:
        self.gain = _as_slot_vec(self.gain, "gain", dtype=np.float64)
        self.deadzone = _as_slot_vec(self.deadzone, "deadzone", dtype=np.float64)
        self.baseline_offset = _as_slot_vec(self.baseline_offset, "baseline_offset", dtype=np.float64)
        self.baseline_drift_rate_per_s = _as_slot_vec(
            self.baseline_drift_rate_per_s, "baseline_drift_rate_per_s", dtype=np.float64
        )
        self.noise_std = _as_slot_vec(self.noise_std, "noise_std", dtype=np.float64)
        self.saturation_norm = _as_slot_vec(self.saturation_norm, "saturation_norm", dtype=np.float64)
        self.dead_slot_mask = _as_slot_vec(self.dead_slot_mask, "dead_slot_mask", dtype=bool)
        self.step_dropout_prob = float(self.step_dropout_prob)
        if not _is_strict_int(self.latency_steps):
            raise ValueError(f"latency_steps must be a non-bool int, got {self.latency_steps!r}")
        self.latency_steps = int(self.latency_steps)
        self.centroid_noise_std = float(self.centroid_noise_std)

        if np.any(self.gain <= 0.0):
            raise ValueError("gain must be strictly positive for all 6 slots")
        if np.any(self.deadzone < 0.0) or np.any(self.deadzone >= 1.0):
            raise ValueError("deadzone must lie in [0.0, 1.0) for all 6 slots")
        if np.any(self.noise_std < 0.0):
            raise ValueError("noise_std must be >= 0.0 for all 6 slots")
        if np.any(self.saturation_norm <= 0.0) or np.any(self.saturation_norm > 1.0):
            raise ValueError("saturation_norm must lie in (0.0, 1.0] for all 6 slots")
        if not (math.isfinite(self.step_dropout_prob) and 0.0 <= self.step_dropout_prob <= 1.0):
            raise ValueError(f"step_dropout_prob must lie in [0.0, 1.0], got {self.step_dropout_prob!r}")
        if self.latency_steps < 0:
            raise ValueError(f"latency_steps must be >= 0, got {self.latency_steps!r}")
        if not (math.isfinite(self.centroid_noise_std) and self.centroid_noise_std >= 0.0):
            raise ValueError(f"centroid_noise_std must be finite >= 0.0, got {self.centroid_noise_std!r}")

    @classmethod
    def nominal(cls) -> TactileDRParams:
        """Identity (zero-corruption) tactile parameters for clean baseline checks."""
        return cls(
            gain=np.ones(TOUCH_SLOT_COUNT, dtype=np.float64),
            deadzone=np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64),
            baseline_offset=np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64),
            baseline_drift_rate_per_s=np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64),
            noise_std=np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64),
            saturation_norm=np.ones(TOUCH_SLOT_COUNT, dtype=np.float64),
            dead_slot_mask=np.zeros(TOUCH_SLOT_COUNT, dtype=bool),
            step_dropout_prob=0.0,
            latency_steps=0,
            centroid_noise_std=0.0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "gain": self.gain.tolist(),
            "deadzone": self.deadzone.tolist(),
            "baseline_offset": self.baseline_offset.tolist(),
            "baseline_drift_rate_per_s": self.baseline_drift_rate_per_s.tolist(),
            "noise_std": self.noise_std.tolist(),
            "saturation_norm": self.saturation_norm.tolist(),
            "dead_slot_mask": self.dead_slot_mask.tolist(),
            "step_dropout_prob": self.step_dropout_prob,
            "latency_steps": self.latency_steps,
            "centroid_noise_std": self.centroid_noise_std,
        }


def sample_tactile_dr_params(
    config: TactileProxyConfig | None = None,
    rng: np.random.Generator | None = None,
    *,
    dr_scale: float = 1.0,
) -> TactileDRParams:
    """Sample per-episode `TactileDRParams` within `config` bounds scaled by `dr_scale` (`0.0` = nominal)."""
    cfg = config if config is not None else TactileProxyConfig()
    scale = float(dr_scale)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(f"dr_scale must be finite >= 0.0, got {dr_scale!r}")
    if scale == 0.0:
        return TactileDRParams.nominal()

    gen = rng if rng is not None else np.random.default_rng()

    # Log-uniform gain centered symmetrically around 1.0 (e.g., [0.5, 2.0] at dr_scale=1.0).
    log_lo = math.log(cfg.gain_range[0]) * scale
    log_hi = math.log(cfg.gain_range[1]) * scale
    gain = np.exp(gen.uniform(log_lo, log_hi, size=TOUCH_SLOT_COUNT))

    dz_hi = min(0.95, cfg.deadzone_range[1] * scale)
    dz_lo = min(dz_hi, cfg.deadzone_range[0] * scale)
    deadzone = gen.uniform(dz_lo, dz_hi, size=TOUCH_SLOT_COUNT)

    baseline_offset = gen.uniform(
        cfg.baseline_offset_range[0] * scale,
        cfg.baseline_offset_range[1] * scale,
        size=TOUCH_SLOT_COUNT,
    )
    baseline_drift = gen.uniform(
        cfg.baseline_drift_rate_per_s_range[0] * scale,
        cfg.baseline_drift_rate_per_s_range[1] * scale,
        size=TOUCH_SLOT_COUNT,
    )
    noise_std = gen.uniform(
        cfg.noise_std_range[0] * scale,
        cfg.noise_std_range[1] * scale,
        size=TOUCH_SLOT_COUNT,
    )

    # Saturation pulls down from 1.0 proportionally to dr_scale while staying in (0.1, 1.0].
    sat_drop_max = (1.0 - cfg.saturation_range[0]) * scale
    sat_drop_min = (1.0 - cfg.saturation_range[1]) * scale
    sat_lo = max(0.10, 1.0 - sat_drop_max)
    sat_hi = min(1.0, max(sat_lo, 1.0 - sat_drop_min))
    saturation_norm = gen.uniform(sat_lo, sat_hi, size=TOUCH_SLOT_COUNT)

    eff_dead_prob = min(1.0, cfg.dead_slot_prob * scale)
    dead_mask = gen.random(TOUCH_SLOT_COUNT) < eff_dead_prob
    if int(np.sum(dead_mask)) > cfg.max_dead_slots:
        dead_indices = np.flatnonzero(dead_mask)
        keep = gen.choice(dead_indices, size=cfg.max_dead_slots, replace=False)
        dead_mask = np.zeros(TOUCH_SLOT_COUNT, dtype=bool)
        dead_mask[keep] = True

    dp_lo = min(1.0, cfg.step_dropout_prob_range[0] * scale)
    dp_hi = min(1.0, max(dp_lo, cfg.step_dropout_prob_range[1] * scale))
    step_dropout_prob = float(gen.uniform(dp_lo, dp_hi))

    lat_lo = max(0, int(round(cfg.latency_steps_range[0] * scale)))
    lat_hi = max(lat_lo, int(round(cfg.latency_steps_range[1] * scale)))
    latency_steps = int(gen.integers(lat_lo, lat_hi + 1))

    centroid_noise_std = float(
        gen.uniform(cfg.centroid_noise_std_range[0] * scale, cfg.centroid_noise_std_range[1] * scale)
    )

    return TactileDRParams(
        gain=gain,
        deadzone=deadzone,
        baseline_offset=baseline_offset,
        baseline_drift_rate_per_s=baseline_drift,
        noise_std=noise_std,
        saturation_norm=saturation_norm,
        dead_slot_mask=dead_mask,
        step_dropout_prob=step_dropout_prob,
        latency_steps=latency_steps,
        centroid_noise_std=centroid_noise_std,
    )


@dataclass(frozen=True)
class TactileFrame:
    """Decoded or DR-corrupted 6-slot skin tactile frame packed for `with_tactile` Actor policies."""

    valid_mask: np.ndarray
    force_norm: np.ndarray
    contact_flag: np.ndarray
    centroid_u: np.ndarray
    centroid_v: np.ndarray
    force_delta: np.ndarray
    feature_vector: np.ndarray
    nan_replaced_count: int = 0
    modes: tuple[int, ...] = (-1, -1, -1, -1, -1, -1)
    calibration_required: bool = True

    def to_vector(self) -> np.ndarray:
        """Return a fresh float32 copy of the fixed-length 36D tactile feature vector."""
        return self.feature_vector.copy()


def _pack_tactile_frame(
    valid_mask: np.ndarray,
    force_norm: np.ndarray,
    contact_flag: np.ndarray,
    centroid_u: np.ndarray,
    centroid_v: np.ndarray,
    force_delta: np.ndarray,
    *,
    nan_replaced_count: int = 0,
    modes: tuple[int, ...] = (-1, -1, -1, -1, -1, -1),
    calibration_required: bool = True,
) -> TactileFrame:
    vm = np.asarray(valid_mask, dtype=np.float32).reshape(TOUCH_SLOT_COUNT)
    fn = np.asarray(force_norm, dtype=np.float32).reshape(TOUCH_SLOT_COUNT)
    cf = np.asarray(contact_flag, dtype=np.float32).reshape(TOUCH_SLOT_COUNT)
    cu = np.asarray(centroid_u, dtype=np.float32).reshape(TOUCH_SLOT_COUNT)
    cv = np.asarray(centroid_v, dtype=np.float32).reshape(TOUCH_SLOT_COUNT)
    fd = np.asarray(force_delta, dtype=np.float32).reshape(TOUCH_SLOT_COUNT)

    # Enforce strict zeroing on invalid slots so no residual value ever leaks past valid_mask == 0.
    active = vm > 0.5
    vm = np.where(active, np.float32(1.0), np.float32(0.0))
    fn = np.where(active, np.clip(fn, 0.0, 1.0), np.float32(0.0))
    cf = np.where(active, np.where(cf > 0.5, np.float32(1.0), np.float32(0.0)), np.float32(0.0))
    cu = np.where(active & (cf > 0.5), np.clip(cu, -1.0, 1.0), np.float32(0.0))
    cv = np.where(active & (cf > 0.5), np.clip(cv, -1.0, 1.0), np.float32(0.0))
    fd = np.where(active, np.clip(fd, -1.0, 1.0), np.float32(0.0))

    vec = np.concatenate([vm, fn, cf, cu, cv, fd]).astype(np.float32, copy=False)
    if vec.shape != (TACTILE_FEATURE_DIM,) or not np.isfinite(vec).all():
        raise TactileContractError(f"Packed tactile feature vector invalid: shape={vec.shape}, finite={np.isfinite(vec).all()}")
    return TactileFrame(
        valid_mask=vm,
        force_norm=fn,
        contact_flag=cf,
        centroid_u=cu,
        centroid_v=cv,
        force_delta=fd,
        feature_vector=vec,
        nan_replaced_count=int(nan_replaced_count),
        modes=tuple(int(m) for m in modes),
        calibration_required=bool(calibration_required),
    )


# ---------------------------------------------------------------------------
# Pure-NumPy Latency Buffer & Tactile Domain Randomization Pipeline
# ---------------------------------------------------------------------------

_QueuedSnapshot = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]


class TactileLatencyBuffer:
    """Pure-NumPy fixed-horizon FIFO transport delay buffer for 6-slot tactile readings."""

    def __init__(self, max_delay_steps: int = 8) -> None:
        if not _is_strict_int(max_delay_steps) or int(max_delay_steps) < 0:
            raise ValueError(f"max_delay_steps must be a non-bool int >= 0, got {max_delay_steps!r}")
        self.max_delay_steps = int(max_delay_steps)
        self._queue: deque[_QueuedSnapshot] = deque(maxlen=self.max_delay_steps + 1)
        self.last_emitted_force: np.ndarray | None = None
        self.last_emitted_valid: np.ndarray | None = None

    def reset(self) -> None:
        self._queue.clear()
        self.last_emitted_force = None
        self.last_emitted_valid = None

    def push_and_pop(
        self,
        valid_mask: np.ndarray,
        force_norm: np.ndarray,
        contact_flag: np.ndarray,
        centroid_u: np.ndarray,
        centroid_v: np.ndarray,
        *,
        delay_steps: int,
        nan_replaced_count: int = 0,
    ) -> _QueuedSnapshot:
        if not _is_strict_int(delay_steps):
            raise ValueError(f"delay_steps must be a non-bool int, got {delay_steps!r}")
        d = int(delay_steps)
        if d < 0 or d > self.max_delay_steps:
            raise ValueError(f"delay_steps={d} outside [0, {self.max_delay_steps}]")
        if not _is_strict_int(nan_replaced_count) or int(nan_replaced_count) < 0:
            raise ValueError(f"nan_replaced_count must be a non-bool int >= 0, got {nan_replaced_count!r}")
        snap: _QueuedSnapshot = (
            np.asarray(valid_mask, dtype=np.float64).copy(),
            np.asarray(force_norm, dtype=np.float64).copy(),
            np.asarray(contact_flag, dtype=np.float64).copy(),
            np.asarray(centroid_u, dtype=np.float64).copy(),
            np.asarray(centroid_v, dtype=np.float64).copy(),
            int(nan_replaced_count),
        )
        self._queue.append(snap)
        if d == 0:
            out = snap
        elif len(self._queue) <= d:
            zeros = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
            return (zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(), 0)
        else:
            out = self._queue[-(d + 1)]
        # Always return copied arrays so caller mutations cannot alias queued history.
        return (
            out[0].copy(),
            out[1].copy(),
            out[2].copy(),
            out[3].copy(),
            out[4].copy(),
            out[5],
        )


def apply_tactile_dr(
    raw_force_norm: np.ndarray | Sequence[float],
    *,
    dr_params: TactileDRParams,
    config: TactileProxyConfig | None = None,
    raw_centroid_uv: np.ndarray | Sequence[Sequence[float]] | None = None,
    raw_valid_mask: np.ndarray | Sequence[bool | float] | None = None,
    prev_force_norm: np.ndarray | Sequence[float] | None = None,
    prev_valid_mask: np.ndarray | Sequence[bool | float] | None = None,
    elapsed_s: float = 0.0,
    latency_buffer: TactileLatencyBuffer | None = None,
    rng: np.random.Generator | None = None,
) -> TactileFrame:
    """Apply pure-NumPy Sim-to-Real tactile DR to 6-slot normalized contact proxies.

    Applies in physical sensor order:
      1. NaN/Inf sanitization (non-finite force marks slot invalid and zeros output; non-finite centroid -> 0.0).
      2. Persistent dead-slot mask + optional stochastic per-step packet dropout.
      3. Per-slot gain (`0.5..2.0x`), 3 s `zeroTouch()` baseline offset + thermal drift (`elapsed_s`),
         optional Gaussian sensor noise, deadzone thresholding, and saturation ceiling.
      4. Optional FIFO transport latency (`latency_buffer` with `dr_params.latency_steps`).
      5. Valid-gated temporal delta (`force_delta`) and strict 36D packing.
    """
    cfg = config if config is not None else TactileProxyConfig()
    raw_f = np.asarray(raw_force_norm, dtype=np.float64)
    if raw_f.shape != (TOUCH_SLOT_COUNT,):
        raise ValueError(f"raw_force_norm must have shape ({TOUCH_SLOT_COUNT},), got {raw_f.shape}")
    if not math.isfinite(float(elapsed_s)) or float(elapsed_s) < 0.0:
        raise ValueError(f"elapsed_s must be finite >= 0.0, got {elapsed_s!r}")

    finite_f = np.isfinite(raw_f)
    nan_count = int(np.sum(~finite_f))
    clean_f = np.where(finite_f, np.maximum(raw_f, 0.0), 0.0)

    if raw_valid_mask is None:
        base_valid = np.ones(TOUCH_SLOT_COUNT, dtype=bool)
    else:
        vm_arr = np.asarray(raw_valid_mask, dtype=np.float64)
        if vm_arr.shape != (TOUCH_SLOT_COUNT,):
            raise ValueError(f"raw_valid_mask must have shape ({TOUCH_SLOT_COUNT},), got {vm_arr.shape}")
        base_valid = np.isfinite(vm_arr) & (vm_arr > 0.5)

    valid = base_valid & finite_f & (~dr_params.dead_slot_mask)
    if dr_params.step_dropout_prob > 0.0:
        gen = rng if rng is not None else np.random.default_rng()
        valid = valid & (gen.random(TOUCH_SLOT_COUNT) >= dr_params.step_dropout_prob)
    else:
        gen = rng

    # Sensor transfer: gain + zeroTouch() baseline offset + drift + additive noise -> deadzone -> saturation.
    signal = dr_params.gain * clean_f + dr_params.baseline_offset + dr_params.baseline_drift_rate_per_s * float(elapsed_s)
    if np.any(dr_params.noise_std > 0.0):
        noise_gen = gen if gen is not None else np.random.default_rng()
        signal = signal + noise_gen.normal(0.0, dr_params.noise_std)
    signal = np.maximum(0.0, signal - dr_params.deadzone)
    signal = np.minimum(signal, dr_params.saturation_norm)
    force_norm = np.where(valid, np.clip(signal, 0.0, 1.0), 0.0)
    contact_flag = np.where(valid & (force_norm > cfg.contact_threshold_norm), 1.0, 0.0)

    if raw_centroid_uv is None:
        centroid_u = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
        centroid_v = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
    else:
        uv = np.asarray(raw_centroid_uv, dtype=np.float64)
        if uv.shape != (TOUCH_SLOT_COUNT, 2):
            raise ValueError(f"raw_centroid_uv must have shape ({TOUCH_SLOT_COUNT}, 2), got {uv.shape}")
        finite_uv = np.isfinite(uv)
        nan_count += int(np.sum(~finite_uv))
        uv_clean = np.where(finite_uv, uv, 0.0)
        if dr_params.centroid_noise_std > 0.0:
            c_gen = gen if gen is not None else np.random.default_rng()
            uv_clean = uv_clean + c_gen.normal(0.0, dr_params.centroid_noise_std, size=(TOUCH_SLOT_COUNT, 2))
        in_contact = valid & (contact_flag > 0.5)
        centroid_u = np.where(in_contact, np.clip(uv_clean[:, 0], -1.0, 1.0), 0.0)
        centroid_v = np.where(in_contact, np.clip(uv_clean[:, 1], -1.0, 1.0), 0.0)

    valid_f = valid.astype(np.float64)

    if latency_buffer is not None:
        if prev_force_norm is None and latency_buffer.last_emitted_force is not None:
            prev_force_norm = latency_buffer.last_emitted_force
            prev_valid_mask = latency_buffer.last_emitted_valid
        valid_f, force_norm, contact_flag, centroid_u, centroid_v, nan_count = latency_buffer.push_and_pop(
            valid_f,
            force_norm,
            contact_flag,
            centroid_u,
            centroid_v,
            delay_steps=dr_params.latency_steps,
            nan_replaced_count=nan_count,
        )
        latency_buffer.last_emitted_force = force_norm.copy()
        latency_buffer.last_emitted_valid = valid_f.copy()

    force_delta = _compute_force_delta(force_norm, valid_f > 0.5, prev_force_norm, prev_valid_mask)
    return _pack_tactile_frame(
        valid_f,
        force_norm,
        contact_flag,
        centroid_u,
        centroid_v,
        force_delta,
        nan_replaced_count=nan_count,
        calibration_required=True,
    )


def _compute_force_delta(
    force_norm: np.ndarray,
    curr_valid: np.ndarray,
    prev_force_norm: np.ndarray | Sequence[float] | None,
    prev_valid_mask: np.ndarray | Sequence[bool | float] | None,
) -> np.ndarray:
    if prev_force_norm is None:
        return np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
    pf = np.asarray(prev_force_norm, dtype=np.float64)
    if pf.shape != (TOUCH_SLOT_COUNT,):
        raise ValueError(f"prev_force_norm must have shape ({TOUCH_SLOT_COUNT},), got {pf.shape}")
    pf_finite = np.isfinite(pf)
    if prev_valid_mask is None:
        p_valid = pf_finite
    else:
        pv = np.asarray(prev_valid_mask, dtype=np.float64)
        if pv.shape != (TOUCH_SLOT_COUNT,):
            raise ValueError(f"prev_valid_mask must have shape ({TOUCH_SLOT_COUNT},), got {pv.shape}")
        p_valid = np.isfinite(pv) & (pv > 0.5) & pf_finite
    both_valid = curr_valid & p_valid
    return np.where(both_valid, np.clip(force_norm - np.where(pf_finite, pf, 0.0), -1.0, 1.0), 0.0)


# ---------------------------------------------------------------------------
# SDK 2.0.0 `kFunTouchData (0x04) / touch()` Slot Adapter & Schema Validator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TouchSlotReading:
    """Python representation mirroring SDK 2.0.0 `a3::TouchSlot` (`kFunTouchData 0x04`).

    Attributes:
        rows: Taxel grid row count (>= 0; must be > 0 when `valid=True`).
        cols: Taxel grid column count (>= 0; must be > 0 when `valid=True`).
        mode: SDK 2.0.0 mode code: `0 = Adc`, `1 = Force`, `2 = Combined`.
        valid: Whether the slot reported a valid frame.
        vals: Taxel readings (flat `rows*cols` or `(rows, cols)` for `Adc`/`Force`;
              flat `rows*cols`, `(rows, cols)`, `2*rows*cols`, `(2, rows, cols)` (`"chw"`), or
              `(rows, cols, 2)` (`"hwc"`) for `Combined`). May contain NaNs, which are masked safely to `0.0`.
        slot_index: Optional explicit slot index in `0..5` verified against canonical order.
        combined_layout: Optional explicit 3D channel layout (`"chw"` for `(2, rows, cols)` or `"hwc"` for
              `(rows, cols, 2)`) for `mode == 2 (Combined)`. Required whenever a 3D combined array has
              ambiguous shape `(2, 2, 2)` (`rows == 2 and cols == 2`).
    """

    rows: int
    cols: int
    mode: int
    valid: bool
    vals: np.ndarray | Sequence[float]
    slot_index: int | None = None
    combined_layout: str | None = None


def _extract_slot_fields(slot: Any, idx: int) -> tuple[int, int, int, bool, Any, str | None]:
    if isinstance(slot, Mapping):
        missing = [k for k in ("rows", "cols", "mode", "valid", "vals") if k not in slot]
        if missing:
            raise TouchSlotSchemaError(f"TouchSlot[{idx}] missing required keys: {missing}")
        slot_idx = slot.get("slot_index")
        slot_layout = slot.get("combined_layout")
        rows, cols, mode, valid, vals = slot["rows"], slot["cols"], slot["mode"], slot["valid"], slot["vals"]
    else:
        missing = [k for k in ("rows", "cols", "mode", "valid", "vals") if not hasattr(slot, k)]
        if missing:
            raise TouchSlotSchemaError(f"TouchSlot[{idx}] missing required attributes: {missing}")
        slot_idx = getattr(slot, "slot_index", None)
        slot_layout = getattr(slot, "combined_layout", None)
        rows, cols, mode, valid, vals = slot.rows, slot.cols, slot.mode, slot.valid, slot.vals

    if slot_idx is not None:
        if not _is_strict_int(slot_idx) or int(slot_idx) != idx:
            raise TouchSlotSchemaError(
                f"TouchSlot[{idx}] has mismatched slot_index={slot_idx!r}; expected canonical index {idx} ({TOUCH_SLOT_NAMES[idx]})"
            )
    if slot_layout is not None and slot_layout not in _VALID_COMBINED_LAYOUTS:
        raise TouchSlotSchemaError(
            f"TouchSlot[{idx}] invalid combined_layout={slot_layout!r}; expected one of {_VALID_COMBINED_LAYOUTS}"
        )
    if not (_is_strict_int(rows) and _is_strict_int(cols) and _is_strict_int(mode)):
        raise TouchSlotSchemaError(f"TouchSlot[{idx}] rows/cols/mode must be non-bool integers")
    rows_i, cols_i, mode_i = int(rows), int(cols), int(mode)
    if rows_i < 0 or cols_i < 0:
        raise TouchSlotSchemaError(f"TouchSlot[{idx}] negative grid dimensions ({rows_i}x{cols_i})")
    if mode_i not in VALID_TOUCH_MODES:
        raise TouchSlotSchemaError(
            f"TouchSlot[{idx}] invalid mode={mode_i!r}; expected one of {VALID_TOUCH_MODES} (0=Adc, 1=Force, 2=Combined)"
        )
    valid_b = bool(valid)
    if valid_b and (rows_i == 0 or cols_i == 0):
        raise TouchSlotSchemaError(f"TouchSlot[{idx}] marked valid=True with empty grid ({rows_i}x{cols_i})")
    return rows_i, cols_i, mode_i, valid_b, vals, slot_layout


def _reshape_and_normalize_slot_grid(
    vals: Any,
    *,
    rows: int,
    cols: int,
    mode: int,
    cfg: TactileProxyConfig,
    idx: int,
    combined_layout: str | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Validate taxel array shape, apply per-mode normalization scale, and mask NaN/Inf to 0.0."""
    arr = np.asarray(vals, dtype=np.float64)
    n_cells = rows * cols

    if mode in (TOUCH_MODE_ADC, TOUCH_MODE_FORCE):
        if arr.ndim == 1 and arr.size == n_cells:
            grid = arr.reshape(rows, cols)
        elif arr.ndim == 2 and arr.shape == (rows, cols):
            grid = arr
        else:
            raise TouchSlotSchemaError(
                f"TouchSlot[{idx}] mode={TOUCH_MODE_NAMES[mode]} expects {n_cells} values or shape ({rows}, {cols}), "
                f"got shape {arr.shape}"
            )
        scale = cfg.adc_full_scale if mode == TOUCH_MODE_ADC else cfg.force_full_scale
        finite = np.isfinite(grid)
        nan_count = int(np.sum(~finite))
        norm = np.where(finite, grid / scale, 0.0)
        return norm, finite, nan_count

    # mode == TOUCH_MODE_COMBINED (2): accept either single combined (rows, cols) grid OR 2-channel (Adc, Force).
    if (arr.ndim == 1 and arr.size == n_cells) or (arr.ndim == 2 and arr.shape == (rows, cols)):
        grid = arr.reshape(rows, cols)
        finite = np.isfinite(grid)
        nan_count = int(np.sum(~finite))
        norm = np.where(finite, grid / cfg.combined_full_scale, 0.0)
        return norm, finite, nan_count

    if arr.ndim == 1 and arr.size == 2 * n_cells:
        if combined_layout == "hwc":
            reshaped = arr.reshape(rows, cols, 2)
            adc_g, frc_g = reshaped[:, :, 0], reshaped[:, :, 1]
        else:
            adc_g = arr[:n_cells].reshape(rows, cols)
            frc_g = arr[n_cells:].reshape(rows, cols)
    elif arr.ndim == 3:
        is_chw = arr.shape == (2, rows, cols)
        is_hwc = arr.shape == (rows, cols, 2)
        if combined_layout == "chw":
            if not is_chw:
                raise TouchSlotSchemaError(
                    f"TouchSlot[{idx}] mode=Combined with combined_layout='chw' expects shape (2, {rows}, {cols}), "
                    f"got {arr.shape}"
                )
            adc_g, frc_g = arr[0], arr[1]
        elif combined_layout == "hwc":
            if not is_hwc:
                raise TouchSlotSchemaError(
                    f"TouchSlot[{idx}] mode=Combined with combined_layout='hwc' expects shape ({rows}, {cols}, 2), "
                    f"got {arr.shape}"
                )
            adc_g, frc_g = arr[:, :, 0], arr[:, :, 1]
        else:
            if is_chw and is_hwc:
                raise TouchSlotSchemaError(
                    f"TouchSlot[{idx}] mode=Combined 3D array shape {arr.shape} is ambiguous between "
                    f"channel-first (2, {rows}, {cols}) and channel-last ({rows}, {cols}, 2); "
                    f"pass explicit combined_layout='chw' or combined_layout='hwc'."
                )
            if is_chw:
                adc_g, frc_g = arr[0], arr[1]
            elif is_hwc:
                adc_g, frc_g = arr[:, :, 0], arr[:, :, 1]
            else:
                raise TouchSlotSchemaError(
                    f"TouchSlot[{idx}] mode=Combined expects shape ({rows}, {cols}), ({n_cells},), "
                    f"(2, {rows}, {cols}), ({rows}, {cols}, 2), or ({2 * n_cells},), got {arr.shape}"
                )
    else:
        raise TouchSlotSchemaError(
            f"TouchSlot[{idx}] mode=Combined expects shape ({rows}, {cols}), ({n_cells},), "
            f"(2, {rows}, {cols}), ({rows}, {cols}, 2), or ({2 * n_cells},), got {arr.shape}"
        )

    adc_fin = np.isfinite(adc_g)
    frc_fin = np.isfinite(frc_g)
    nan_count = int(np.sum(~adc_fin) + np.sum(~frc_fin))
    # Prefer Force channel where finite; fall back to normalized Adc channel where Force is NaN.
    finite = frc_fin | adc_fin
    norm = np.where(frc_fin, frc_g / cfg.force_full_scale, np.where(adc_fin, adc_g / cfg.adc_full_scale, 0.0))
    return norm, finite, nan_count


def decode_sdk2_touch_slots(
    slots: Sequence[TouchSlotReading | Mapping[str, Any] | Any],
    *,
    config: TactileProxyConfig | None = None,
    zero_baseline: np.ndarray | Sequence[float] | None = None,
    calibration_gain: np.ndarray | Sequence[float] | None = None,
    prev_force_norm: np.ndarray | Sequence[float] | None = None,
    prev_valid_mask: np.ndarray | Sequence[bool | float] | None = None,
    combined_layout: str | None = None,
    calibrated_for_hardware: bool = False,
) -> TactileFrame:
    """Validate and decode 6 SDK 2.0.0 `TouchSlot` readings (`kFunTouchData 0x04 / touch()`) into 36D Actor features.

    Canonical 6-slot ordering (`kTouchSlotNum = 6`):
      `[0: thumb, 1: index, 2: middle, 3: ring, 4: little, 5: palm_aux]`

    Units & Layout Notes:
      - `zero_baseline` (shape `(6,)`) is specified in **post-full-scale normalized units**, subtracted
        *after* dividing raw `TouchSlot` readings by `config.adc_full_scale` / `config.force_full_scale` /
        `config.combined_full_scale`, i.e., `cal = max(0, calibration_gain[i] * (grid_norm - zero_baseline[i]))`.
      - `combined_layout` (`"chw"` for `(2, rows, cols)` or `"hwc"` for `(rows, cols, 2)`) disambiguates
        3D arrays in `mode == 2 (Combined)` — required whenever `rows == 2 and cols == 2` (`shape == (2, 2, 2)`).
        A per-slot `combined_layout` overrides the call-level default when provided.

    Calibration Warning:
      Uncalibrated `Adc (0)`, `Force (1)`, and `Combined (2)` readings are NOT physically calibrated to
      simulation Newton units. On physical hardware, run host-side 3.0 s max-baseline subtraction via
      `zeroTouch()`, characterize per-slot full-scale gain/offset (passing calibrated `TactileProxyConfig`
      scales plus post-full-scale `zero_baseline` / `calibration_gain`), and set
      `calibrated_for_hardware=True` only after empirical verification on the target hand.
    """
    cfg = config if config is not None else TactileProxyConfig()
    if combined_layout is not None and combined_layout not in _VALID_COMBINED_LAYOUTS:
        raise TouchSlotSchemaError(
            f"Invalid combined_layout={combined_layout!r}; expected one of {_VALID_COMBINED_LAYOUTS}"
        )
    if len(slots) != TOUCH_SLOT_COUNT:
        raise TouchSlotSchemaError(
            f"Expected exactly {TOUCH_SLOT_COUNT} TouchSlot entries (kTouchSlotNum=6: {TOUCH_SLOT_NAMES}), "
            f"got {len(slots)}"
        )

    baseline_vec = (
        np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
        if zero_baseline is None
        else _as_slot_vec(zero_baseline, "zero_baseline", dtype=np.float64)
    )
    gain_vec = (
        np.ones(TOUCH_SLOT_COUNT, dtype=np.float64)
        if calibration_gain is None
        else _as_slot_vec(calibration_gain, "calibration_gain", dtype=np.float64)
    )
    if np.any(gain_vec <= 0.0):
        raise ValueError("calibration_gain must be strictly positive for all 6 slots")

    valid_mask = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
    force_norm = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
    contact_flag = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
    centroid_u = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
    centroid_v = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
    modes: list[int] = []
    total_nan_count = 0

    for i, slot in enumerate(slots):
        rows, cols, mode, is_valid, vals, slot_layout = _extract_slot_fields(slot, i)
        modes.append(mode)
        if not is_valid:
            continue

        eff_layout = slot_layout if slot_layout is not None else combined_layout
        grid, finite, nan_cnt = _reshape_and_normalize_slot_grid(
            vals, rows=rows, cols=cols, mode=mode, cfg=cfg, idx=i, combined_layout=eff_layout
        )
        total_nan_count += nan_cnt

        finite_count = int(np.sum(finite))
        if finite_count == 0:
            # All taxels are NaN/Inf -> mark slot invalid and emit strict zeros.
            continue

        valid_mask[i] = 1.0
        cal = np.where(finite, np.maximum(0.0, gain_vec[i] * (grid - baseline_vec[i])), 0.0)

        if cfg.taxel_aggregation == "mean":
            raw_summary = float(np.sum(cal) / finite_count)
        elif cfg.taxel_aggregation == "max":
            raw_summary = float(np.max(cal))
        else:
            raw_summary = float(np.sum(cal))

        summary = float(np.clip(raw_summary, 0.0, 1.0))
        force_norm[i] = summary
        if summary > cfg.contact_threshold_norm:
            contact_flag[i] = 1.0
            total_w = float(np.sum(cal))
            if total_w > 1e-12:
                u_coords = np.zeros(1, dtype=np.float64) if rows == 1 else np.linspace(-1.0, 1.0, rows)
                v_coords = np.zeros(1, dtype=np.float64) if cols == 1 else np.linspace(-1.0, 1.0, cols)
                centroid_u[i] = float(np.clip(np.sum(cal * u_coords[:, None]) / total_w, -1.0, 1.0))
                centroid_v[i] = float(np.clip(np.sum(cal * v_coords[None, :]) / total_w, -1.0, 1.0))

    force_delta = _compute_force_delta(force_norm, valid_mask > 0.5, prev_force_norm, prev_valid_mask)
    return _pack_tactile_frame(
        valid_mask,
        force_norm,
        contact_flag,
        centroid_u,
        centroid_v,
        force_delta,
        nan_replaced_count=total_nan_count,
        modes=tuple(modes),
        calibration_required=not bool(calibrated_for_hardware),
    )


# ---------------------------------------------------------------------------
# Dual-Modality Bundle Metadata, Zero-Leakage Assembly & Deploy Contract Check
# ---------------------------------------------------------------------------

def tactile_feature_dim_for_modality(modality: str) -> int:
    """Return exact Actor tactile feature dimension (`0` for `no_tactile`, `36` for `with_tactile`)."""
    if modality == MODALITY_NO_TACTILE:
        return 0
    if modality == MODALITY_WITH_TACTILE:
        return TACTILE_FEATURE_DIM
    raise TactileContractError(f"Invalid modality={modality!r}; expected one of {VALID_MODALITIES}")


def _check_forbidden_token(text: str, context: str) -> None:
    lt = text.lower()
    for tok in _FORBIDDEN_IQ_OR_PRIV_TOKENS:
        if tok in lt:
            raise TactileContractError(
                f"Forbidden non-skin tactile / privileged reference at {context} ({text!r}): "
                f"{TACTILE_IQ_FEED_SEPARATION_NOTE}"
            )


def _assert_no_forbidden_iq_or_priv_refs(
    payload: Any,
    *,
    _path: str = "metadata",
    _depth: int = 0,
    _allow_canonical_top_keys: bool = True,
) -> None:
    """Recursively reject any key/value referencing `setTouchIqFeed` / CAN `0x212` or privileged sim obs."""
    if isinstance(payload, Mapping):
        for key, val in payload.items():
            key_str = str(key)
            lk = key_str.lower()
            child_path = f"{_path}.{key_str}"
            if _allow_canonical_top_keys and _depth == 0:
                if lk == "uses_iq_feed_0x212" and isinstance(val, bool):
                    continue
                if lk in ("iq_feed_separation_note", "calibration_note") and isinstance(val, str):
                    continue
            _check_forbidden_token(key_str, f"key {child_path}")
            _assert_no_forbidden_iq_or_priv_refs(
                val,
                _path=child_path,
                _depth=_depth + 1,
                _allow_canonical_top_keys=False,
            )
    elif isinstance(payload, (list, tuple, set, frozenset)):
        for i, item in enumerate(payload):
            _assert_no_forbidden_iq_or_priv_refs(
                item,
                _path=f"{_path}[{i}]",
                _depth=_depth + 1,
                _allow_canonical_top_keys=False,
            )
    elif isinstance(payload, str):
        _check_forbidden_token(payload, _path)
    elif isinstance(payload, (bytes, bytearray)):
        _check_forbidden_token(payload.decode("utf-8", errors="replace"), _path)


def build_modality_metadata(
    modality: str,
    *,
    proprio_obs_dim: int,
    hand_side: str = "left",
    touch_mode: int | None = None,
    calibrated_for_hardware: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build canonical dual-modality bundle metadata (`deploy_config.json` / manifest block)."""
    if modality not in VALID_MODALITIES:
        raise TactileContractError(f"Invalid modality={modality!r}; expected one of {VALID_MODALITIES}")
    if hand_side not in VALID_HAND_SIDES:
        raise TactileContractError(f"Invalid hand_side={hand_side!r}; expected one of {VALID_HAND_SIDES}")
    if not _is_strict_int(proprio_obs_dim) or int(proprio_obs_dim) <= 0:
        raise TactileContractError(f"proprio_obs_dim must be a positive non-bool int, got {proprio_obs_dim!r}")

    p_dim = int(proprio_obs_dim)
    t_dim = tactile_feature_dim_for_modality(modality)
    is_tactile = modality == MODALITY_WITH_TACTILE

    if not is_tactile and touch_mode is not None:
        raise TactileContractError("touch_mode must be None for modality='no_tactile'")
    if is_tactile and touch_mode is not None:
        if not _is_strict_int(touch_mode) or int(touch_mode) not in VALID_TOUCH_MODES:
            raise TactileContractError(
                f"Invalid touch_mode={touch_mode!r}; expected non-bool int in {VALID_TOUCH_MODES} (0=Adc, 1=Force, 2=Combined)"
            )

    meta: dict[str, Any] = {
        "modality": modality,
        "hand_side": hand_side,
        "policy_matrix_cell": f"{hand_side}/{modality}",
        "sdk_version": A3_SDK_VERSION,
        "sdk_interface_release": A3_SDK_INTERFACE_RELEASE,
        "sdk_source_repo": A3_SDK_SOURCE_REPO,
        "proprio_obs_dim": p_dim,
        "tactile_schema_version": TACTILE_SCHEMA_VERSION if is_tactile else 0,
        "tactile_feature_dim": t_dim,
        "total_actor_obs_dim": p_dim + t_dim,
        "touch_slot_count": TOUCH_SLOT_COUNT if is_tactile else 0,
        "touch_slot_names": list(TOUCH_SLOT_NAMES) if is_tactile else [],
        "touch_protocol": SDK2_TOUCH_PROTOCOL if is_tactile else "none",
        "touch_read_api": SDK2_TOUCH_READ_API if is_tactile else "none",
        "touch_zero_api": SDK2_TOUCH_ZERO_API if is_tactile else "none",
        "touch_mode": (None if touch_mode is None else int(touch_mode)),
        "uses_iq_feed_0x212": False,
        "iq_feed_separation_note": TACTILE_IQ_FEED_SEPARATION_NOTE,
        "calibrated_for_hardware": (True if not is_tactile else bool(calibrated_for_hardware)),
        "calibration_note": (
            "Pure proprioception (no skin tactile calibration required)."
            if not is_tactile
            else TACTILE_CALIBRATION_NOTE
        ),
        "feature_layout": (
            [{"name": name, "start": s, "end": e} for name, s, e in TACTILE_FEATURE_LAYOUT]
            if is_tactile
            else []
        ),
    }

    if extra is not None:
        if not isinstance(extra, Mapping):
            raise TactileContractError("extra metadata must be a mapping")
        _assert_no_forbidden_iq_or_priv_refs(extra, _path="extra", _allow_canonical_top_keys=False)
        for k, v in extra.items():
            if k in meta:
                raise TactileContractError(f"extra metadata cannot override canonical key {k!r}")
            meta[k] = v

    return meta


def tactile_contract_check(
    bundle_meta: Mapping[str, Any],
    *,
    expected_modality: str,
    tactile_input_provided: bool | None = None,
    actor_obs_dim: int | None = None,
    expected_hand_side: str | None = None,
    require_hardware_calibrated: bool = False,
    expected_force_full_scale_n: float | None = None,
) -> dict[str, Any]:
    """Validate a policy bundle's modality contract at deploy time, rejecting any mismatch.

    Checks enforced:
      1. `bundle_meta["modality"]` matches `expected_modality` (`no_tactile` vs `with_tactile` mismatch rejected).
      2. Strict non-bool integer validation for `tactile_schema_version`, `tactile_feature_dim`,
         `touch_slot_count`, `proprio_obs_dim`, `total_actor_obs_dim`, `touch_mode`, and `actor_obs_dim`.
      3. `uses_iq_feed_0x212` is strictly `False` and recursive scan rejects any nested reference to
         `setTouchIqFeed` / CAN `0x212` or simulator privileged channels.
      4. For `with_tactile`: `touch_slot_count == 6`, `touch_protocol == "kFunTouchData_0x04"`, and
         optional `touch_mode in {0, 1, 2}`. For `no_tactile`: `touch_slot_count == 0`,
         `touch_protocol in ("none", None)`, and `touch_mode is None`.
      5. Runtime input consistency: `tactile_input_provided=True` rejected for `no_tactile`;
         `tactile_input_provided=False` rejected for `with_tactile`.
      6. Exact dimension consistency (including rejecting omitted bundle dims when `actor_obs_dim` is requested),
         `expected_hand_side`, and `require_hardware_calibrated` gates.
    """
    if expected_modality not in VALID_MODALITIES:
        raise TactileContractError(
            f"Invalid expected_modality={expected_modality!r}; expected one of {VALID_MODALITIES}"
        )
    if not isinstance(bundle_meta, Mapping):
        raise TactileContractError("bundle_meta must be a mapping")

    _assert_no_forbidden_iq_or_priv_refs(bundle_meta, _path="bundle_meta", _allow_canonical_top_keys=True)

    if bundle_meta.get("uses_iq_feed_0x212", False) is not False:
        raise TactileContractError(
            f"Bundle declares uses_iq_feed_0x212={bundle_meta.get('uses_iq_feed_0x212')!r}: "
            f"{TACTILE_IQ_FEED_SEPARATION_NOTE}"
        )

    bundle_modality = bundle_meta.get("modality")
    if bundle_modality not in VALID_MODALITIES:
        raise TactileContractError(
            f"Bundle missing or invalid modality={bundle_modality!r}; expected one of {VALID_MODALITIES}"
        )
    if bundle_modality != expected_modality:
        raise TactileContractError(
            f"Modality mismatch at deploy time: bundle declares {bundle_modality!r}, "
            f"but runtime requested {expected_modality!r}."
        )

    expected_t_dim = tactile_feature_dim_for_modality(expected_modality)
    expected_schema = TACTILE_SCHEMA_VERSION if expected_modality == MODALITY_WITH_TACTILE else 0

    t_dim = bundle_meta.get("tactile_feature_dim")
    if not _is_strict_int(t_dim) or int(t_dim) != expected_t_dim:
        raise TactileContractError(
            f"tactile_feature_dim mismatch for {expected_modality!r}: expected non-bool int {expected_t_dim}, got {t_dim!r}"
        )

    schema_ver = bundle_meta.get("tactile_schema_version")
    if not _is_strict_int(schema_ver) or int(schema_ver) != expected_schema:
        raise TactileContractError(
            f"tactile_schema_version mismatch for {expected_modality!r}: expected non-bool int {expected_schema}, got {schema_ver!r}"
        )

    if expected_modality == MODALITY_WITH_TACTILE:
        slot_count = bundle_meta.get("touch_slot_count")
        if not _is_strict_int(slot_count) or int(slot_count) != TOUCH_SLOT_COUNT:
            raise TactileContractError(
                f"with_tactile bundle must declare non-bool int touch_slot_count={TOUCH_SLOT_COUNT}, got {slot_count!r}"
            )
        proto = bundle_meta.get("touch_protocol")
        if proto != SDK2_TOUCH_PROTOCOL:
            raise TactileContractError(
                f"with_tactile bundle must use touch_protocol={SDK2_TOUCH_PROTOCOL!r}, got {proto!r}"
            )
        t_mode = bundle_meta.get("touch_mode")
        if t_mode is not None and (not _is_strict_int(t_mode) or int(t_mode) not in VALID_TOUCH_MODES):
            raise TactileContractError(
                f"with_tactile bundle has invalid touch_mode={t_mode!r}; expected None or non-bool int in {VALID_TOUCH_MODES}"
            )
        if require_hardware_calibrated and bundle_meta.get("calibrated_for_hardware") is not True:
            raise TactileContractError(
                f"with_tactile bundle is not marked calibrated_for_hardware=True. {TACTILE_CALIBRATION_NOTE}"
            )
        if expected_force_full_scale_n is not None:
            declared_scale = bundle_meta.get(
                "tactile_sim_force_full_scale_n",
                bundle_meta.get("tactile_force_scale_n"),
            )
            if declared_scale is not None:
                validate_tactile_scale_compatibility(
                    declared_scale,
                    expected_force_full_scale_n,
                    context="tactile_contract_check",
                )
    else:
        slot_count = bundle_meta.get("touch_slot_count", 0)
        if not _is_strict_int(slot_count) or int(slot_count) != 0:
            raise TactileContractError(
                f"no_tactile bundle must have non-bool int touch_slot_count=0, got {slot_count!r}"
            )
        if "touch_protocol" in bundle_meta and bundle_meta["touch_protocol"] not in ("none", None):
            raise TactileContractError(
                f"no_tactile bundle must have touch_protocol='none' or None, got {bundle_meta['touch_protocol']!r}"
            )
        if "touch_mode" in bundle_meta and bundle_meta["touch_mode"] is not None:
            raise TactileContractError(
                f"no_tactile bundle must have touch_mode=None, got {bundle_meta['touch_mode']!r}"
            )

    if tactile_input_provided is not None:
        if expected_modality == MODALITY_NO_TACTILE and tactile_input_provided:
            raise TactileContractError(
                "Zero-leakage violation: tactile input stream provided to a 'no_tactile' pure-proprioception policy."
            )
        if expected_modality == MODALITY_WITH_TACTILE and not tactile_input_provided:
            raise TactileContractError(
                "Missing tactile stream: 'with_tactile' policy requires an active SDK 2.0.0 kFunTouchData (0x04) stream."
            )

    if expected_hand_side is not None:
        if expected_hand_side not in VALID_HAND_SIDES:
            raise TactileContractError(f"Invalid expected_hand_side={expected_hand_side!r}")
        b_side = bundle_meta.get("hand_side")
        if b_side != expected_hand_side:
            raise TactileContractError(
                f"Hand side mismatch: bundle declares hand_side={b_side!r}, expected {expected_hand_side!r}"
            )

    has_proprio_dim = "proprio_obs_dim" in bundle_meta
    has_total_dim = "total_actor_obs_dim" in bundle_meta
    proprio_dim_i: int | None = None
    total_dim_i: int | None = None

    if has_proprio_dim:
        raw_p = bundle_meta["proprio_obs_dim"]
        if not _is_strict_int(raw_p) or int(raw_p) <= 0:
            raise TactileContractError(
                f"bundle proprio_obs_dim must be a positive non-bool int, got {raw_p!r}"
            )
        proprio_dim_i = int(raw_p)

    if has_total_dim:
        raw_tot = bundle_meta["total_actor_obs_dim"]
        if not _is_strict_int(raw_tot) or int(raw_tot) <= expected_t_dim:
            raise TactileContractError(
                f"bundle total_actor_obs_dim must be a non-bool int > tactile_feature_dim ({expected_t_dim}), "
                f"got {raw_tot!r}"
            )
        total_dim_i = int(raw_tot)

    if proprio_dim_i is not None and total_dim_i is not None:
        expected_total = proprio_dim_i + expected_t_dim
        if total_dim_i != expected_total:
            raise TactileContractError(
                f"total_actor_obs_dim={total_dim_i} != "
                f"proprio_obs_dim ({proprio_dim_i}) + tactile_feature_dim ({expected_t_dim})"
            )

    if actor_obs_dim is not None:
        if not _is_strict_int(actor_obs_dim) or int(actor_obs_dim) <= expected_t_dim:
            raise TactileContractError(
                f"Runtime actor_obs_dim must be a non-bool int > tactile_feature_dim ({expected_t_dim}), "
                f"got {actor_obs_dim!r}"
            )
        runtime_dim = int(actor_obs_dim)
        if total_dim_i is not None:
            if runtime_dim != total_dim_i:
                raise TactileContractError(
                    f"Runtime actor_obs_dim={runtime_dim} != bundle total_actor_obs_dim={total_dim_i}"
                )
        elif proprio_dim_i is not None:
            expected_runtime = proprio_dim_i + expected_t_dim
            if runtime_dim != expected_runtime:
                raise TactileContractError(
                    f"Runtime actor_obs_dim={runtime_dim} != "
                    f"bundle proprio_obs_dim ({proprio_dim_i}) + tactile_feature_dim ({expected_t_dim}) = {expected_runtime}"
                )
        else:
            raise TactileContractError(
                "Cannot validate runtime actor_obs_dim because bundle omits both 'total_actor_obs_dim' and 'proprio_obs_dim'."
            )

    return {
        "ok": True,
        "modality": bundle_modality,
        "hand_side": bundle_meta.get("hand_side"),
        "tactile_schema_version": int(schema_ver),
        "tactile_feature_dim": int(t_dim),
        "touch_slot_count": int(slot_count),
        "uses_iq_feed_0x212": False,
        "calibrated_for_hardware": bool(bundle_meta.get("calibrated_for_hardware", False)),
    }


def assemble_actor_observation(
    proprio_obs: np.ndarray | Sequence[float],
    tactile_features: np.ndarray | TactileFrame | Sequence[float] | None = None,
    *,
    modality: str,
    expected_proprio_dim: int | None = None,
) -> np.ndarray:
    """Assemble an Actor observation vector while strictly enforcing modality & zero-leakage contracts."""
    if modality not in VALID_MODALITIES:
        raise TactileContractError(f"Invalid modality={modality!r}; expected one of {VALID_MODALITIES}")

    p = np.asarray(proprio_obs, dtype=np.float32)
    if p.ndim != 1 or p.size == 0 or not np.isfinite(p).all():
        raise TactileContractError(f"proprio_obs must be finite 1D non-empty array, got shape={p.shape}")
    if expected_proprio_dim is not None:
        if not _is_strict_int(expected_proprio_dim) or int(expected_proprio_dim) <= 0:
            raise TactileContractError(
                f"expected_proprio_dim must be a positive non-bool int, got {expected_proprio_dim!r}"
            )
        if p.shape[0] != int(expected_proprio_dim):
            raise TactileContractError(
                f"proprio_obs dim {p.shape[0]} != expected_proprio_dim {expected_proprio_dim}"
            )

    if modality == MODALITY_NO_TACTILE:
        if tactile_features is not None:
            raise TactileContractError(
                "Zero-leakage guard: cannot pass tactile_features when modality='no_tactile'."
            )
        return p.copy()

    if tactile_features is None:
        raise TactileContractError("modality='with_tactile' requires 36D tactile_features (or TactileFrame).")
    t_vec = (
        tactile_features.feature_vector
        if isinstance(tactile_features, TactileFrame)
        else np.asarray(tactile_features, dtype=np.float32)
    )
    if t_vec.shape != (TACTILE_FEATURE_DIM,) or not np.isfinite(t_vec).all():
        raise TactileContractError(
            f"tactile_features must be finite shape ({TACTILE_FEATURE_DIM},), got shape={t_vec.shape}"
        )
    return np.concatenate([p, t_vec.astype(np.float32, copy=False)], axis=0)


def verify_no_tactile_zero_leakage(
    policy_step_fn: Callable[[np.ndarray, TactileFrame | None], np.ndarray],
    proprio_obs: np.ndarray,
    tactile_a: TactileFrame,
    tactile_b: TactileFrame,
) -> float:
    """Audit that a `no_tactile` policy/observation callable has strictly 0.0 sensitivity to tactile inputs."""
    out_none = np.asarray(policy_step_fn(proprio_obs, None), dtype=np.float64)
    out_a = np.asarray(policy_step_fn(proprio_obs, tactile_a), dtype=np.float64)
    out_b = np.asarray(policy_step_fn(proprio_obs, tactile_b), dtype=np.float64)

    if out_none.shape != out_a.shape or out_none.shape != out_b.shape:
        raise TactileContractError(
            f"no_tactile policy output shape changed across tactile probes: "
            f"none={out_none.shape}, a={out_a.shape}, b={out_b.shape}"
        )
    if out_none.size == 0:
        raise TactileContractError("no_tactile policy returned an empty output array")
    for label, arr in (("none", out_none), ("tactile_a", out_a), ("tactile_b", out_b)):
        if not np.all(np.isfinite(arr)):
            raise TactileContractError(f"no_tactile policy produced non-finite output on probe '{label}'")

    diffs = np.array(
        [
            float(np.nanmax(np.abs(out_a - out_none))),
            float(np.nanmax(np.abs(out_b - out_none))),
            float(np.nanmax(np.abs(out_a - out_b))),
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(diffs)):
        raise TactileContractError("no_tactile zero-leakage check encountered non-finite diff")
    diff = float(np.max(diffs))
    if diff > 0.0:
        raise TactileContractError(f"no_tactile policy leaked tactile signal: max_abs_diff={diff:.3e}")
    return 0.0

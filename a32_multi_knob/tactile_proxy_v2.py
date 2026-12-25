"""SDK 2.0.0 `kFunTouchData (0x04)` 6-slot tactile skin proxy with heavy Sim-to-Real DR.

Aligned strictly with `AGIMani/a3.2_cpp_sdk_v2` (`SDK 2.0.0`, `v2.0.0-docs-r3`):
  - Data source contract: `kFunTouchData (0x04)` / `A3HandApi::touch()` / `A3HandApi::zeroTouch()`.
  - Strictly NOT motor-current force feedback (`setTouchIqFeed`, CAN `0x212`), which is forbidden here.
  - 6 physical tactile slots in canonical order:
      `[0] thumb`, `[1] index`, `[2] middle`, `[3] ring`, `[4] little`, `[5] palm`.
  - Pure-NumPy zero-simulator implementation so training (`rl_worker_v12.py`), evaluation, and
    standalone real-robot deployment (`deploy_real_multi_screw.py`) share the exact same contract,
    and so this module can be trivially deduplicated with `a32_knob_sim2real/tactile_proxy.py`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np


TACTILE_PROTOCOL_NAME = "SDK_2.0.0_kFunTouchData_0x04"
TACTILE_FUNCTION_CODE = 0x04
TACTILE_API_READ = "A3HandApi::touch()"
TACTILE_API_ZERO = "A3HandApi::zeroTouch()"
TACTILE_FORBIDDEN_CHANNEL = "setTouchIqFeed_CAN_0x212"

TACTILE_SLOT_NAMES: tuple[str, ...] = (
    "thumb",
    "index",
    "middle",
    "ring",
    "little",
    "palm",
)
TACTILE_NUM_SLOTS = 6
TACTILE_NOMINAL_SCALE_N = 4.0  # normalizes 4.0 N hardware-safe redline -> 1.0
TACTILE_FEATURE_DIM = 12       # [norm_pressure_6 (6D), valid_mask_6 (6D)]


@dataclass
class TactileDRParams:
    """Episode-level Sim-to-Real tactile skin domain randomization parameters."""

    dr_level: float = 0.0
    gain_6: np.ndarray | None = None              # multiplicative gain in [0.5, 2.0]
    deadzone_n_6: np.ndarray | None = None        # force deadzone in [0.05, 0.35] N
    baseline_offset_n_6: np.ndarray | None = None # residual zeroTouch() offset in [-0.20, +0.20] N
    drift_rate_n_step: float = 0.0                # slow thermal/hysteresis baseline random-walk sigma per step
    saturation_n_6: np.ndarray | None = None      # per-slot saturation ceiling in [3.5, 6.0] N
    noise_std_n: float = 0.0                      # additive Gaussian noise (N)
    dead_slot_mask_6: np.ndarray | None = None    # bool True = permanently dead slot for this episode
    packet_drop_prob: float = 0.0                 # per-step per-slot transient dropout probability
    latency_steps: int = 0                        # tactile packet delay in control ticks (0..2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": TACTILE_PROTOCOL_NAME,
            "function_code": hex(TACTILE_FUNCTION_CODE),
            "dr_level": round(float(self.dr_level), 3),
            "gain_6": [round(float(x), 3) for x in (self.gain_6 if self.gain_6 is not None else np.ones(6))],
            "deadzone_n_6": [round(float(x), 3) for x in (self.deadzone_n_6 if self.deadzone_n_6 is not None else np.zeros(6))],
            "baseline_offset_n_6": [round(float(x), 3) for x in (self.baseline_offset_n_6 if self.baseline_offset_n_6 is not None else np.zeros(6))],
            "saturation_n_6": [round(float(x), 3) for x in (self.saturation_n_6 if self.saturation_n_6 is not None else np.full(6, 5.0))],
            "noise_std_n": round(float(self.noise_std_n), 4),
            "dead_slot_mask_6": [bool(x) for x in (self.dead_slot_mask_6 if self.dead_slot_mask_6 is not None else np.zeros(6, dtype=bool))],
            "packet_drop_prob": round(float(self.packet_drop_prob), 4),
            "latency_steps": int(self.latency_steps),
        }


def sanitize_touch_frame_6(
    raw_touch_6: np.ndarray | list[float] | None,
    *,
    zero_baseline_6: np.ndarray | None = None,
    scale_n: float = TACTILE_NOMINAL_SCALE_N,
    clip_max: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sanitize real or simulated 6-slot `kFunTouchData (0x04)` readings.

    Contract:
      - Any `NaN`, `+inf`, `-inf`, or missing reading (`None`) is mapped strictly to `0.0` with
        corresponding `valid_mask[i] = 0.0`.
      - Subtracts optional `zeroTouch()` software baseline, clamps negative values to `0.0`,
        and normalizes by `scale_n` (default `4.0 N`).
      - Returns `(touch_norm_6: float64[6], valid_mask_6: float64[6])`.
    """
    if raw_touch_6 is None:
        return np.zeros(TACTILE_NUM_SLOTS, dtype=np.float64), np.zeros(TACTILE_NUM_SLOTS, dtype=np.float64)

    arr = np.asarray(raw_touch_6, dtype=np.float64).reshape(TACTILE_NUM_SLOTS)
    finite = np.isfinite(arr)
    valid = finite.astype(np.float64)
    clean = np.where(finite, arr, 0.0)
    if zero_baseline_6 is not None:
        base = np.asarray(zero_baseline_6, dtype=np.float64).reshape(TACTILE_NUM_SLOTS)
        base = np.where(np.isfinite(base), base, 0.0)
        clean = np.where(finite, clean - base, 0.0)
    clean = np.maximum(0.0, clean)
    norm = np.clip(clean / max(float(scale_n), 1e-6), 0.0, float(clip_max))
    norm = np.where(finite, norm, 0.0)
    return norm, valid


class TactileProxySimulator:
    """Simulates realistic 6-slot `kFunTouchData (0x04)` skin output from MuJoCo contact force magnitudes.

    Applies heavy Sim-to-Real DR:
      - Per-slot gain in `[0.5, 2.0]x`
      - Per-slot deadzone `[0.05, 0.35] N`
      - Zero-baseline offset + slow thermal random-walk drift (models `zeroTouch()` imperfection)
      - Per-slot saturation `[3.5, 6.0] N`
      - Additive Gaussian noise
      - Permanent dead-slot dropout & transient packet dropout (`NaN -> 0.0` + `valid_mask = 0.0`)
      - Tactile bus latency (`0..2` control steps)
    """

    def __init__(self, scale_n: float = TACTILE_NOMINAL_SCALE_N):
        self.scale_n = float(scale_n)
        self.params = TactileDRParams(
            dr_level=0.0,
            gain_6=np.ones(TACTILE_NUM_SLOTS, dtype=np.float64),
            deadzone_n_6=np.zeros(TACTILE_NUM_SLOTS, dtype=np.float64),
            baseline_offset_n_6=np.zeros(TACTILE_NUM_SLOTS, dtype=np.float64),
            drift_rate_n_step=0.0,
            saturation_n_6=np.full(TACTILE_NUM_SLOTS, 6.0, dtype=np.float64),
            noise_std_n=0.0,
            dead_slot_mask_6=np.zeros(TACTILE_NUM_SLOTS, dtype=bool),
            packet_drop_prob=0.0,
            latency_steps=0,
        )
        self._drift_n_6 = np.zeros(TACTILE_NUM_SLOTS, dtype=np.float64)
        self._queue: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self.reset(rng=None, dr_level=0.0)

    def reset(
        self,
        rng: np.random.Generator | None = None,
        *,
        dr_level: float = 0.0,
        explicit_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        dr = float(np.clip(dr_level, 0.0, 1.5))
        self._drift_n_6 = np.zeros(TACTILE_NUM_SLOTS, dtype=np.float64)

        if explicit_params is not None:
            ep = dict(explicit_params)
            gain = np.asarray(ep.get("gain_6", np.ones(6)), dtype=np.float64).reshape(6)
            deadzone = np.asarray(ep.get("deadzone_n_6", np.zeros(6)), dtype=np.float64).reshape(6)
            baseline = np.asarray(ep.get("baseline_offset_n_6", np.zeros(6)), dtype=np.float64).reshape(6)
            drift_rate = float(ep.get("drift_rate_n_step", 0.0))
            sat = np.asarray(ep.get("saturation_n_6", np.full(6, 5.0)), dtype=np.float64).reshape(6)
            noise_std = float(ep.get("noise_std_n", 0.0))
            dead_mask = np.asarray(ep.get("dead_slot_mask_6", np.zeros(6, dtype=bool)), dtype=bool).reshape(6)
            drop_prob = float(ep.get("packet_drop_prob", 0.0))
            lat = int(ep.get("latency_steps", 0))
        elif dr <= 0.0 or rng is None:
            gain = np.ones(6, dtype=np.float64)
            deadzone = np.full(6, 0.05, dtype=np.float64)
            baseline = np.zeros(6, dtype=np.float64)
            drift_rate = 0.0
            sat = np.full(6, 5.5, dtype=np.float64)
            noise_std = 0.0
            dead_mask = np.zeros(6, dtype=bool)
            drop_prob = 0.0
            lat = 0
        else:
            # Heavy Sim-to-Real tactile DR per owner standard:
            # gain 0.5-2.0x (log-uniform), deadzone, zero-baseline drift, dropout/dead-slot, saturation, latency!
            log_span = math.log(2.0) * min(dr, 1.0)
            gain = np.exp(rng.uniform(-log_span, log_span, size=6))
            deadzone = rng.uniform(0.05, 0.05 + 0.30 * min(dr, 1.0), size=6)
            baseline = rng.uniform(-0.18 * dr, 0.18 * dr, size=6)
            drift_rate = 0.004 * dr
            sat = rng.uniform(max(3.2, 5.0 - 1.5 * dr), 5.0 + 1.0 * dr, size=6)
            noise_std = 0.08 * dr
            # Randomly drop up to 1 active slot (or any slot with 12% prob @ DR=1) so policy stays resilient
            dead_mask = rng.random(6) < (0.12 * min(dr, 1.0))
            # Never silently kill all 3 active tripod slots simultaneously unless explicitly forced in tests
            if np.all(dead_mask[:3]):
                dead_mask[int(rng.integers(0, 3))] = False
            drop_prob = 0.05 * min(dr, 1.0)
            p2 = 0.25 * min(dr, 1.0)
            p1 = 0.45 * min(dr, 1.0)
            p0 = max(0.0, 1.0 - p1 - p2)
            lat = int(rng.choice([0, 1, 2], p=[p0, p1, p2]))

        self.params = TactileDRParams(
            dr_level=dr,
            gain_6=gain,
            deadzone_n_6=deadzone,
            baseline_offset_n_6=baseline,
            drift_rate_n_step=drift_rate,
            saturation_n_6=sat,
            noise_std_n=noise_std,
            dead_slot_mask_6=dead_mask,
            packet_drop_prob=drop_prob,
            latency_steps=max(0, lat),
        )
        zero_norm = np.zeros(TACTILE_NUM_SLOTS, dtype=np.float64)
        init_valid = (~dead_mask).astype(np.float64)
        self._queue = deque([(zero_norm.copy(), init_valid.copy()) for _ in range(self.params.latency_steps + 1)])
        return self.params.to_dict()

    def step(
        self,
        true_force_n_6: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert 6-slot contact normal/Euclidean force magnitudes (N) -> delayed `(touch_norm_6, valid_mask_6)`."""
        f_true = np.asarray(true_force_n_6, dtype=np.float64).reshape(TACTILE_NUM_SLOTS)
        p = self.params
        assert p.gain_6 is not None and p.deadzone_n_6 is not None
        assert p.baseline_offset_n_6 is not None and p.saturation_n_6 is not None
        assert p.dead_slot_mask_6 is not None

        if rng is not None and p.drift_rate_n_step > 0.0:
            self._drift_n_6 = np.clip(
                self._drift_n_6 + rng.normal(0.0, p.drift_rate_n_step, size=6),
                -0.25,
                0.25,
            )

        # Deadzone -> gain -> baseline drift -> noise -> saturation
        f_eff = np.maximum(0.0, f_true - p.deadzone_n_6)
        raw_n = f_eff * p.gain_6 + p.baseline_offset_n_6 + self._drift_n_6
        if rng is not None and p.noise_std_n > 0.0:
            raw_n = raw_n + rng.normal(0.0, p.noise_std_n, size=6)
        raw_n = np.clip(raw_n, 0.0, p.saturation_n_6)

        # Inject dead-slot or transient dropout as NaN -> sanitized strictly to (0.0, valid=0.0)
        dropped = p.dead_slot_mask_6.copy()
        if rng is not None and p.packet_drop_prob > 0.0:
            dropped = dropped | (rng.random(6) < p.packet_drop_prob)
        raw_with_nans = np.where(dropped, np.nan, raw_n)

        norm_6, valid_6 = sanitize_touch_frame_6(raw_with_nans, scale_n=self.scale_n)
        self._queue.append((norm_6, valid_6))
        while len(self._queue) > p.latency_steps + 1:
            self._queue.popleft()
        return self._queue[0]


import math  # noqa: E402

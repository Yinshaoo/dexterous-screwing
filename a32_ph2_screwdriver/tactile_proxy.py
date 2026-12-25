"""SDK 2.0.0 6-slot skin tactile proxy (`kFunTouchData 0x04`) & heavy calibration DR for `a32_ph2_screwdriver`.

Aligned 1-to-1 with the official `AGIMani/a3.2_cpp_sdk_v2` (`SDK 2.0.0`, `v2.0.0-docs-r3`) skin tactile protocol
and designed with the exact same feature layout and contract as `a32_knob_sim2real/tactile_proxy.py` so it can be
deduplicated cleanly once merged:
  - Protocol: `kFunTouchData (0x04)` / `kFunTouchAck (0x05)` / `kFunTouchCmd (0x30)`
  - Modes: `Force (0x21)` / `Combined (0x22)` via host API `touch()`, `telemetrySnapshot()`, `sendTouch()`, `zeroTouch()`
  - 6 slots (`kTouchSlotNum = 6`): `(thumb, index, middle, ring, little, palm)`
  - Strictly NOT `setTouchIqFeed` (`FUN 0x12` / CAN `0x212`), which is motor touch-key IQ feedforward, NOT skin tactile.

Zero PyTorch / Newton / MuJoCo dependencies so both simulation RL workers and standalone real-robot deployers
share the exact same `sanitize_and_encode_tactile_24` encoder.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


SDK2_TOUCH_FUN_DATA: int = 0x04
SDK2_TOUCH_FUN_ACK: int = 0x05
SDK2_TOUCH_FUN_CMD: int = 0x30
SDK2_TOUCH_MODE_FORCE: int = 0x21
SDK2_TOUCH_MODE_COMBINED: int = 0x22
SDK2_TOUCH_SLOT_NUM: int = 6
SDK2_TOUCH_SLOT_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little", "palm")

# 6 TouchSlots x 4 channels: [normal_n / 5.0, shear_n / 3.0, contact_flag, valid_mask]
TACTILE_PROXY_DIM: int = 4 * SDK2_TOUCH_SLOT_NUM  # 24D

OBS_MODALITY_NO_TACTILE: str = "no_tactile"
OBS_MODALITY_WITH_TACTILE: str = "with_tactile"
VALID_OBS_MODALITIES: tuple[str, ...] = (OBS_MODALITY_NO_TACTILE, OBS_MODALITY_WITH_TACTILE)

NON_SKIN_TOUCH_IQ_FEED_NOTE: str = (
    "setTouchIqFeed (FUN 0x12 / CAN 0x212) is motor touch-key IQ feedforward, NOT skin tactile. "
    "Use kFunTouchData (0x04) / touch() / zeroTouch() only."
)

TACTILE_CONTRACT_METADATA: dict[str, Any] = {
    "sdk2_touch_slot_num": SDK2_TOUCH_SLOT_NUM,
    "sdk2_touch_slot_names": list(SDK2_TOUCH_SLOT_NAMES),
    "fun_touch_data": "0x04",
    "fun_touch_ack": "0x05",
    "fun_touch_cmd": "0x30",
    "modes": {"force": "0x21", "combined": "0x22"},
    "host_api": ["touch()", "telemetrySnapshot()", "sendTouch()", "zeroTouch()"],
    "feature_dim": TACTILE_PROXY_DIM,
    "feature_layout": "6_slots x [normal_n/5.0, shear_n/3.0, contact_flag, valid_mask]",
    "nan_policy": "sanitize_to_zero_and_clear_valid_mask",
    "non_skin_note": NON_SKIN_TOUCH_IQ_FEED_NOTE,
}

TACTILE_CALIBRATION_DR_RANGES: dict[str, Any] = {
    "gain_scale": [0.50, 2.00],
    "deadzone_n": [0.05, 0.35],
    "zero_baseline_drift_n": [-0.25, 0.25],
    "step_drift_std_n": 0.003,
    "noise_std_n": 0.12,
    "saturation_n": [6.0, 12.0],
    "dead_slot_prob": 0.25,
    "step_dropout_prob": 0.06,
    "latency_steps_50hz": [0, 2],
    "nan_policy": "sanitize_to_zero_and_clear_valid_mask",
}


def validate_obs_modality(obs_modality: str) -> str:
    if obs_modality not in VALID_OBS_MODALITIES:
        raise ValueError(f"Invalid obs_modality={obs_modality!r}; expected one of {VALID_OBS_MODALITIES}")
    return str(obs_modality)


def sanitize_and_encode_tactile_24(
    normal_n: np.ndarray | None,
    shear_n: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    *,
    deadzone_n: float | np.ndarray = 0.10,
) -> np.ndarray:
    """Encode 6-slot SDK 2.0.0 skin tactile readings into `24D` float32 with strict `NaN -> 0.0` + `valid_mask`.

    Shared identically between training (`rl_env_ph2.py`) and real-robot deployers
    (`deploy_real_screwdriver.py`, `deploy_real_e2e_chain.py`).
    Any missing, non-finite (`NaN`/`Inf`), or masked slot outputs `normal=0, shear=0, contact=0, valid=0`.
    """
    if normal_n is None:
        return np.zeros(TACTILE_PROXY_DIM, dtype=np.float32)

    norm = np.asarray(normal_n, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM).copy()
    if shear_n is None:
        shr = np.zeros(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
    else:
        shr = np.asarray(shear_n, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM).copy()

    finite_mask = np.isfinite(norm) & np.isfinite(shr)
    if valid_mask is None:
        vmask = finite_mask.astype(np.float64)
    else:
        vm_in = np.asarray(valid_mask, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM)
        vmask = (finite_mask & np.isfinite(vm_in) & (vm_in > 0.5)).astype(np.float64)

    norm = np.where(vmask > 0.5, np.maximum(0.0, norm), 0.0)
    shr = np.where(vmask > 0.5, np.maximum(0.0, shr), 0.0)

    dz = np.broadcast_to(np.asarray(deadzone_n, dtype=np.float64), (SDK2_TOUCH_SLOT_NUM,))
    norm_dz = np.where(norm >= dz, norm, 0.0)
    shr_dz = np.where(norm >= dz, shr, 0.0)
    contact = ((vmask > 0.5) & (norm_dz > 0.0)).astype(np.float64)

    feat = np.concatenate(
        [
            np.clip(norm_dz / 5.0, 0.0, 3.0),
            np.clip(shr_dz / 3.0, 0.0, 3.0),
            contact,
            vmask,
        ]
    )
    if feat.shape != (TACTILE_PROXY_DIM,):
        raise ValueError(f"Expected TACTILE_PROXY_DIM={TACTILE_PROXY_DIM}, got {feat.shape}")
    return feat.astype(np.float32)


class TactileProxyCalibrationDR:
    """Heavy sim-to-real calibration DR for SDK 2.0.0 6-slot skin tactile proxy (`kFunTouchData 0x04`)."""

    def __init__(self) -> None:
        self.gain = np.ones(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
        self.deadzone_n = np.full(SDK2_TOUCH_SLOT_NUM, 0.10, dtype=np.float64)
        self.zero_bias_n = np.zeros(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
        self.saturation_n = np.full(SDK2_TOUCH_SLOT_NUM, 12.0, dtype=np.float64)
        self.alive_mask = np.ones(SDK2_TOUCH_SLOT_NUM, dtype=bool)
        self.latency_steps = 0
        self.dr_level = 0.0
        self._queue: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque()

    def reset(self, rng: np.random.Generator, dr_level: float) -> dict[str, Any]:
        dr = float(np.clip(dr_level, 0.0, 1.5))
        self.dr_level = dr
        if dr > 0.0:
            gain_lo = max(0.50, 1.0 - 0.50 * dr)
            gain_hi = min(2.00, 1.0 + 1.00 * dr)
            self.gain = rng.uniform(gain_lo, gain_hi, size=SDK2_TOUCH_SLOT_NUM)
            self.deadzone_n = rng.uniform(0.05, 0.10 + 0.25 * min(dr, 1.0), size=SDK2_TOUCH_SLOT_NUM)
            self.zero_bias_n = rng.uniform(-0.25 * dr, 0.25 * dr, size=SDK2_TOUCH_SLOT_NUM)
            self.saturation_n = rng.uniform(max(6.0, 12.0 - 6.0 * dr), 12.0, size=SDK2_TOUCH_SLOT_NUM)
            self.alive_mask = np.ones(SDK2_TOUCH_SLOT_NUM, dtype=bool)
            if rng.random() < min(0.35, 0.25 * dr):
                dead_slot = int(rng.integers(0, SDK2_TOUCH_SLOT_NUM))
                self.alive_mask[dead_slot] = False
            p2 = min(0.25, 0.20 * dr)
            p1 = min(0.45, 0.45 * dr)
            self.latency_steps = int(rng.choice([0, 1, 2], p=[max(0.0, 1.0 - p1 - p2), p1, p2]))
        else:
            self.gain = np.ones(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
            self.deadzone_n = np.full(SDK2_TOUCH_SLOT_NUM, 0.10, dtype=np.float64)
            self.zero_bias_n = np.zeros(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
            self.saturation_n = np.full(SDK2_TOUCH_SLOT_NUM, 12.0, dtype=np.float64)
            self.alive_mask = np.ones(SDK2_TOUCH_SLOT_NUM, dtype=bool)
            self.latency_steps = 0

        z = np.zeros(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
        self._queue = deque(
            [(z.copy(), z.copy(), self.alive_mask.astype(np.float64)) for _ in range(self.latency_steps + 1)]
        )
        return {
            "tactile_gain_min_max": [round(float(self.gain.min()), 3), round(float(self.gain.max()), 3)],
            "tactile_deadzone_mean_n": round(float(self.deadzone_n.mean()), 3),
            "tactile_dead_slots": [int(i) for i in range(SDK2_TOUCH_SLOT_NUM) if not self.alive_mask[i]],
            "tactile_latency_steps": int(self.latency_steps),
        }

    def observe(
        self,
        raw_normal_n: np.ndarray,
        raw_shear_n: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        norm = np.asarray(raw_normal_n, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM).copy()
        shr = np.asarray(raw_shear_n, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM).copy()
        dr = self.dr_level

        valid = self.alive_mask.copy()
        if dr > 0.0:
            self.zero_bias_n = np.clip(
                self.zero_bias_n + rng.normal(0.0, 0.003 * dr, size=SDK2_TOUCH_SLOT_NUM),
                -0.35 * dr,
                0.35 * dr,
            )
            step_drop = rng.random(size=SDK2_TOUCH_SLOT_NUM) < min(0.12, 0.06 * dr)
            valid = valid & (~step_drop)
            noise_n = rng.normal(0.0, 0.12 * dr, size=SDK2_TOUCH_SLOT_NUM)
            noise_s = rng.normal(0.0, 0.08 * dr, size=SDK2_TOUCH_SLOT_NUM)
            norm = np.clip(norm * self.gain + self.zero_bias_n + noise_n, 0.0, self.saturation_n)
            shr = np.clip(shr * self.gain + 0.5 * np.abs(self.zero_bias_n) + noise_s, 0.0, self.saturation_n)
            # Inject NaN on dropped slots to verify strict NaN -> 0.0 + valid_mask=0 invariance.
            norm = np.where(valid, norm, np.nan)
            shr = np.where(valid, shr, np.nan)
        else:
            norm = np.clip(norm, 0.0, self.saturation_n)
            shr = np.clip(shr, 0.0, self.saturation_n)

        self._queue.append((norm, shr, valid.astype(np.float64)))
        if len(self._queue) > self.latency_steps + 1:
            self._queue.popleft()
        d_norm, d_shr, d_valid = self._queue[0]
        return sanitize_and_encode_tactile_24(d_norm, d_shr, d_valid, deadzone_n=self.deadzone_n)

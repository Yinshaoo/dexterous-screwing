"""V5.5 0-GPU Pure-CPU Residual RL package for Deli DL260002B PH2 screwing on A3.2_v1.2.

Key guarantees:
  - Strictly 0-GPU CPU-only training & evaluation (`CUDA_VISIBLE_DEVICES=""`, `--gres=none`).
  - M4 self-locking thread physics (`k_lock = 3.70e-4 N*m/N`, pure axial load -> `0.000 rad/s`).
  - Thor 2-pole cascaded EMA command filter (`beta=0.60`, `slew=4.1 rad/s`, `accel=125.0 rad/s^2`,
    pinky `1.0 s` ease-in, `j16 >= 8.5 deg`) and Thor Z-descent follower (`0.14 mm/s`, `f_pause=1.30 N`).
  - Asymmetric Actor-Critic PPO (`152D` pure proprioception -> `20D` Delta_q residual, or `195D` -> `21D`
    with bounded phase rate) with verified `0.0` privileged-state leakage and `< 1e-6` pure-NumPy parity.
  - Sim-verified only; NOT deployed to physical real hardware yet.
"""

from __future__ import annotations

from a32_ph2_screwdriver.v5p5_residual_rl.actor_numpy import NumpyActorPolicy
from a32_ph2_screwdriver.v5p5_residual_rl.physics_ruler import (
    ACTIVE_F4,
    ALL_F5,
    ALL_SLOTS6,
    DELI_DL260002B_SPEC,
    M4_SELF_LOCK_K_NM_PER_N,
    PINKY_MIN_J16_DEG,
    PINKY_RAMP_S,
    THOR_ACCEL_RAD_S2,
    THOR_BETA,
    THOR_SLEW_RAD_S,
    THOR_Z_MAX_STROKE_MM,
    THOR_Z_MAX_VEL_MM_S,
    THOR_Z_PAUSE_FORCE_N,
    THOR_Z_TARGET_RPM,
    DeliToolGeometrySpec,
    SoftPadClassifier,
    run_self_lock_unit_test,
    sha256_file,
)

__all__ = [
    "ACTIVE_F4",
    "ALL_F5",
    "ALL_SLOTS6",
    "DELI_DL260002B_SPEC",
    "DeliToolGeometrySpec",
    "M4_SELF_LOCK_K_NM_PER_N",
    "NumpyActorPolicy",
    "PINKY_MIN_J16_DEG",
    "PINKY_RAMP_S",
    "SoftPadClassifier",
    "THOR_ACCEL_RAD_S2",
    "THOR_BETA",
    "THOR_SLEW_RAD_S",
    "THOR_Z_MAX_STROKE_MM",
    "THOR_Z_MAX_VEL_MM_S",
    "THOR_Z_PAUSE_FORCE_N",
    "THOR_Z_TARGET_RPM",
    "run_self_lock_unit_test",
    "sha256_file",
]

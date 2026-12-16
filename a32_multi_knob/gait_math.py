"""Pure-NumPy periodic knot evaluator and shared residual-RL gait constants (zero Newton/MuJoCo dependency)."""

from __future__ import annotations

import math
import numpy as np

OBS_DIM = 104
ACT_DIM = 13

# Unlocked ultra-fast 3-finger cooperative residual bounds (explicit simulation assumptions)
RES_SCALE_RAD = 0.42
RES_ALPHA = 0.45
BASE_FREQ_HZ = 2.60
FREQ_SPAN_HZ = 2.60
MIN_FREQ_HZ = 0.80
MAX_FREQ_HZ = 5.20
BLEND_STEPS = 8


def eval_gait_knots(knots_12: np.ndarray, phi: float) -> np.ndarray:
    """Periodic linear interpolation of 12D joint knots at phase phi in [0, 1)."""
    n = len(knots_12)
    x = (phi % 1.0) * n
    i0 = int(math.floor(x)) % n
    i1 = (i0 + 1) % n
    a = x - math.floor(x)
    return (1.0 - a) * knots_12[i0] + a * knots_12[i1]

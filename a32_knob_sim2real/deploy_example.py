"""Standalone 50 Hz Real-Hardware Deployment Example for A3.2 Fixed-Wrist Single-Knob Screwing.

Requires ONLY Python 3 + NumPy (zero PyTorch, zero SB3, zero Newton, zero MuJoCo!).
Targets **A3 C++ Control SDK 2.0.0** (`A3HandApi::setJointAnglesDeg`, degrees, `a3::Joint` 0..19)
and supports single-side or dual-hand (`left/` + `right/`) policy bundles.

Run dry-run self-test on any PC/Jetson before connecting to the real A3.2 hand:

    python3 -m a32_knob_sim2real.deploy_example \
        --bundle /path/to/final_deploy_bundle \
        --hand-side left \
        --dry-run --seconds 10.0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from a32_knob_sim2real.deploy_real_hand import (
    A32_JOINT_ORDER,
    Sim2RealKnobController,
    _synthetic_sdk2_touch_slots,
)
from a32_knob_sim2real.sdk_v2 import A3_SDK_VERSION, sdk2_rotary_violations
from a32_knob_sim2real.tactile_proxy import MODALITY_WITH_TACTILE, VALID_MODALITIES


class A32SDK2HardwareInterfaceTemplate:
    """Replace these two methods with real A3 C++ SDK 2.0.0 (`A3HandApi::setJointAnglesDeg`) calls."""

    def __init__(self, initial_q20_deg: np.ndarray):
        self._q_deg = np.asarray(initial_q20_deg, dtype=np.float64).copy()
        self._qd_deg_s = np.zeros(20, dtype=np.float64)

    def read_joint_state_deg(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(q20_deg, qd20_deg_s)` in exact `a3::Joint` (`A32_JOINT_ORDER`) order."""
        return self._q_deg.copy(), self._qd_deg_s.copy()

    def send_joint_angles_deg(self, q20_target_deg: np.ndarray) -> None:
        """Send 20D degree targets via `A3HandApi::setJointAnglesDeg` (with compliant impedance enabled!)."""
        q_next = 0.70 * self._q_deg + 0.30 * np.asarray(q20_target_deg, dtype=np.float64)
        self._qd_deg_s = (q_next - self._q_deg) / 0.02
        self._q_deg = q_next


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, required=True, help="Single-side bundle dir OR dual-hand bundle root")
    p.add_argument("--hand-side", choices=("left", "right"), default=None, help="Select hand side when loading a dual-hand bundle")
    p.add_argument("--obs-modality", choices=VALID_MODALITIES, default=None, help="Require specific observation modality")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--startup-ramp-s", type=float, default=1.0, help="Smooth cosine ramp from current pose -> safe pre-approach q_start")
    p.add_argument("--slew-rate", type=float, default=4.5, help="Hard per-step slew clamp (rad/s)")
    p.add_argument("--dry-run", action="store_true", help="Run offline benchmark & SDK 2.0.0 safety check without real hardware")
    p.add_argument(
        "--allow-uncalibrated-tactile",
        action="store_true",
        help="Bench opt-in to run uncalibrated with_tactile bundles in live mode (default: fail closed)",
    )
    args = p.parse_args()

    ctrl = Sim2RealKnobController(
        args.bundle,
        hand_side=args.hand_side,
        obs_modality=args.obs_modality,
        dt=0.02,
        slew_rate_rad_s=args.slew_rate,
        startup_ramp_s=args.startup_ramp_s,
        enforce_sdk2_limits=True,
        dry_run=args.dry_run,
        allow_uncalibrated_tactile=args.allow_uncalibrated_tactile,
    )
    hw = A32SDK2HardwareInterfaceTemplate(np.zeros(20, dtype=np.float64))

    q0_deg, _ = hw.read_joint_state_deg()
    ctrl.reset_sdk2_deg(q0_deg)
    print(f"Loaded pure-NumPy Sim2RealKnobController from {ctrl.bundle_dir}")
    print(
        f"Hand model: {ctrl.hand_model} | Side: {ctrl.hand_side} | Modality: {ctrl.obs_modality} | "
        f"Screw dir: {ctrl.screw_direction} | SDK: {A3_SDK_VERSION}"
    )
    if ctrl.hardware_linkage_note:
        print(f"NOTE: {ctrl.hardware_linkage_note}")
    print(f"Joint order (20D a3::Joint): {A32_JOINT_ORDER[0]} .. {A32_JOINT_ORDER[-1]}")
    print(f"Recommended nominal mounting pose (hand base in knob frame, m): {ctrl.cfg['hand_position_in_knob_frame_m']}")
    print(f"Recommended nominal mounting Euler XYZ (deg): {[round(v, 2) for v in ctrl.cfg['hand_euler_xyz_deg']]}")

    n_steps = int(round(args.seconds / 0.02))
    infer_us = []
    max_slew_seen = 0.0
    prev_cmd_rad = np.deg2rad(q0_deg)

    is_tactile = ctrl.obs_modality == MODALITY_WITH_TACTILE
    for k in range(n_steps):
        t_tick = time.perf_counter()
        q_meas_deg, qd_meas_deg = hw.read_joint_state_deg()
        slots = _synthetic_sdk2_touch_slots(k, combined_layout="chw") if is_tactile else None
        q_cmd_deg, tel = ctrl.step_sdk2_deg(q_meas_deg, qd_meas_deg, touch_slots=slots, apply_slew_clamp=True)
        infer_us.append((time.perf_counter() - t_tick) * 1e6)

        q_cmd_rad = np.deg2rad(q_cmd_deg.astype(np.float64))
        assert not sdk2_rotary_violations(q_cmd_rad), "SDK 2.0.0 rotary limit violation!"
        assert np.all(q_cmd_rad >= ctrl.urdf_lo20 - 1e-5) and np.all(q_cmd_rad <= ctrl.urdf_hi20 + 1e-5), "URDF limit exceeded!"
        step_rate = float(np.max(np.abs(q_cmd_rad - prev_cmd_rad)) / 0.02)
        max_slew_seen = max(max_slew_seen, step_rate)
        prev_cmd_rad = q_cmd_rad

        hw.send_joint_angles_deg(q_cmd_deg)

        if (k + 1) % 100 == 0:
            print(
                f"t={(k+1)*0.02:5.2f}s side={tel['hand_side']} mode={tel['mode']:12s} freq={tel['freq_hz']:4.2f}Hz "
                f"err_rms={tel['err_rms_rad']:.4f}rad stall={tel['stall_detected']}",
                flush=True,
            )
        if not args.dry_run:
            rem = 0.02 - (time.perf_counter() - t_tick)
            if rem > 0.0:
                time.sleep(rem)

    q_rel_deg = ctrl.safe_release_target_sdk2_deg()
    print(
        f"\nDone ({n_steps} steps @ 50 Hz, SDK {A3_SDK_VERSION}): mean_infer={np.mean(infer_us):.1f} us, "
        f"p99_infer={np.percentile(infer_us, 99):.1f} us, max_slew={max_slew_seen:.2f} rad/s, "
        f"safe_release_deg_ready={q_rel_deg.shape == (20,)}"
    )


if __name__ == "__main__":
    main()

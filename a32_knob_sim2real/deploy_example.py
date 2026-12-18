"""Standalone 50 Hz Real-Hardware Deployment Example for A3.2 Fixed-Wrist Single-Knob Screwing.

Requires ONLY Python 3 + NumPy (zero PyTorch, zero SB3, zero Newton, zero MuJoCo!).
Run dry-run self-test on any PC/Jetson before connecting to the real A3.2 hand:

    python -m a32_knob_sim2real.deploy_example \
        --bundle /path/to/final_deploy_bundle \
        --dry-run --seconds 10.0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from a32_knob_sim2real.deploy_real_hand import A32_LEFT_JOINT_ORDER, Sim2RealKnobController


class A32HardwareInterfaceTemplate:
    """Replace these two methods with your real A3.2 left-hand CAN/EtherCAT/ROS2 SDK calls."""

    def __init__(self, initial_q20: np.ndarray):
        self._q = np.asarray(initial_q20, dtype=np.float64).copy()
        self._qd = np.zeros(20, dtype=np.float64)

    def read_joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(q20_rad, qd20_rad_s)` in exact `A32_LEFT_JOINT_ORDER`."""
        return self._q.copy(), self._qd.copy()

    def send_joint_position_targets(self, q20_target_rad: np.ndarray) -> None:
        """Send 20D position targets to the A3.2 left hand (with compliant PD / torque cap enabled!)."""
        # Simulated first-order lag for offline dry-run verification only
        q_next = 0.70 * self._q + 0.30 * q20_target_rad
        self._qd = (q_next - self._q) / 0.02
        self._q = q_next


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, required=True, help="Directory containing actor_policy_weights.npz and deploy_config.json")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--startup-ramp-s", type=float, default=1.0, help="Smooth cosine ramp from current pose -> safe pre-approach q_start")
    p.add_argument("--slew-rate", type=float, default=4.5, help="Hard per-step slew clamp (rad/s)")
    p.add_argument("--dry-run", action="store_true", help="Run offline benchmark & safety check without real hardware")
    args = p.parse_args()

    ctrl = Sim2RealKnobController(
        args.bundle,
        dt=0.02,
        slew_rate_rad_s=args.slew_rate,
        startup_ramp_s=args.startup_ramp_s,
    )
    hw = A32HardwareInterfaceTemplate(np.zeros(20, dtype=np.float64))

    q0, _ = hw.read_joint_state()
    ctrl.reset(q0)
    print(f"Loaded pure-NumPy Sim2RealKnobController from {args.bundle}")
    print(f"Joint order (20D): {A32_LEFT_JOINT_ORDER[0]} .. {A32_LEFT_JOINT_ORDER[-1]}")
    print(f"Recommended nominal mounting pose (hand base in knob frame, m): {ctrl.cfg['hand_position_in_knob_frame_m']}")
    print(f"Recommended nominal mounting Euler XYZ (deg): {[round(v, 2) for v in ctrl.cfg['hand_euler_xyz_deg']]}")

    n_steps = int(round(args.seconds / 0.02))
    infer_us = []
    max_slew_seen = 0.0
    prev_cmd = q0.copy()

    for k in range(n_steps):
        t_tick = time.perf_counter()
        q_meas, qd_meas = hw.read_joint_state()
        q_cmd, tel = ctrl.step(q_meas, qd_meas, apply_slew_clamp=True)
        infer_us.append((time.perf_counter() - t_tick) * 1e6)

        assert np.all(q_cmd >= ctrl.urdf_lo20 - 1e-6) and np.all(q_cmd <= ctrl.urdf_hi20 + 1e-6), "URDF limit exceeded!"
        step_rate = float(np.max(np.abs(q_cmd - prev_cmd)) / 0.02)
        max_slew_seen = max(max_slew_seen, step_rate)
        prev_cmd = q_cmd.copy()

        hw.send_joint_position_targets(q_cmd)

        if (k + 1) % 100 == 0:
            print(
                f"t={(k+1)*0.02:5.2f}s mode={tel['mode']:12s} freq={tel['freq_hz']:4.2f}Hz "
                f"err_rms={tel['err_rms_rad']:.4f}rad stall={tel['stall_detected']}",
                flush=True,
            )
        if not args.dry_run:
            rem = 0.02 - (time.perf_counter() - t_tick)
            if rem > 0.0:
                time.sleep(rem)

    # Smooth release back to wide pre-approach posture
    q_rel = ctrl.safe_release_target()
    print(
        f"\nDone ({n_steps} steps @ 50 Hz): mean_infer={np.mean(infer_us):.1f} us, "
        f"p99_infer={np.percentile(infer_us, 99):.1f} us, max_slew={max_slew_seen:.2f} rad/s, "
        f"safe_release_ready={q_rel.shape == (20,)}"
    )


if __name__ == "__main__":
    main()

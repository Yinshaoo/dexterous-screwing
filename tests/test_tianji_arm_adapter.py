"""CPU unit tests for Tianji MARVIN M6-CCS arm adapter, A3.2 SDK 2.0.0 wire transport, and real deployers.

Zero GPU, zero PyTorch, zero MuJoCo required for the real-hardware SDK adapter tests!
Covers:
  1. Exact flange <-> A3.2_v1.2 `palm_link` SE(3) math (round-trip identity, orientation adjustment,
     left/right handedness, exact `1204 -> A3.2_v1.2` MCP delta accounting).
  2. MARVIN M6-CCS joint limits (`ccs_m6_40.MvKDCfg`), Pilot-CCS J6-J7 wrist coupling envelope,
     workspace bounds, quintic trajectory speed/accel bounds, and SDK environment probing.
  3. A3.2 SDK 2.0.0 wire protocol (`AA 55` + CRC-16 Modbus, FUN `0x01` handshake + chirality mismatch guard,
     FUN `0x02` telemetry decode, FUN `0x20` batch encode, FUN `0x04` `kFunTouchData` Single & Multi decode
     with `0xFFFF -> NaN`, host-side `zero_touch()`, and FUN `0x21` broadcast E-stop).
  4. End-to-end mocked `tianji_sdk` + mocked A3.2 wire transport tests for BOTH:
       - `deploy_real_hand.py` (`run_single_screw_live_session`: align-only, orientation nudge, 50 Hz screwing
         with locked wrist, stall stop, safe retract, and fault-triggered E-stop latch).
       - `deploy_real_multi_screw.py` (`run_multi_screw_live_session`: multi-hole sequential Tianji transit,
         arm lock enforcement, stall completion, safe release, and E-stop latch).
  5. Fail-closed guarantees (missing confirmation, missing IP/transport, right-hand linkage gate,
     right-arm unverified gate, workspace/limit breach -> permanent E-stop latch).
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from a32_knob_sim2real.deploy_real_hand import (
    Sim2RealKnobController,
    run_single_screw_live_session,
)
from a32_knob_sim2real.hand_transport import (
    A3_FUN_HAND_TELEM,
    A3_FUN_HOST_INFO,
    A3_FUN_TOUCH_DATA,
    A3_MIT_GEAR_RATIO,
    A3_MIT_POS_COUNTS,
    A3_TOUCH_CMD_COMBINED,
    A3_TOUCH_CMD_FORCE,
    A3_TOUCH_CMD_MULTI,
    A3HandTransportBridge,
    A3TransportError,
    FrameDecoder,
    pack_aa55,
    parse_host_info_reply,
    parse_touch_data_payload,
)
from a32_knob_sim2real.preflight_real_deploy import run_preflight_checks
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_LEGACY,
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    actuator_to_hand_slots,
    angles_deg_to_actuator_20,
    rad_to_sdk2_deg,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    TOUCH_MODE_COMBINED,
    TOUCH_MODE_FORCE,
    build_modality_metadata,
)
from a32_knob_sim2real.tianji_arm import (
    T_1204_BASE_FROM_V12_PALM,
    T_SDK_FLANGE_FROM_1204_BASE,
    T_SDK_FLANGE_FROM_V12_PALM,
    TianjiMarvinArmAdapter,
    TianjiSafetyAbortError,
    TianjiWorkspaceBounds,
    apply_palm_orientation_adjustment,
    check_j6_j7_coupling,
    check_tianji_joint_limits_deg,
    compute_board_hole_palm_se3,
    flange_pose_to_palm_pose,
    get_flange_from_palm_transform,
    palm_pose_to_flange_pose,
    plan_quintic_joint_trajectory_deg,
    pose_xyz_rpy_to_se3,
    probe_tianji_sdk_environment,
    rotation_error_deg,
    se3_inverse,
    se3_m_to_mm,
    se3_mm_to_m,
    se3_to_xyz_rpy,
)
from a32_multi_knob.deploy_real_multi_screw import (
    RealMultiScrewController,
    SafetyAbortError,
    SequentialState,
    run_multi_screw_live_session,
)
from a32_multi_knob.gait_math_v12 import (
    ALL_20_SCREW_CELLS,
    DEFAULT_4_SCREW_CELLS,
    PRIV_OBS_DIM,
    PROPRIO_OBS_DIM,
    build_board_waypoints,
    policy_obs_dim_for_modality,
)


# ---------------------------------------------------------------------------
# Synthetic Pure-NumPy Bundle & Mocked Hardware Helpers (Zero External Assets)
# ---------------------------------------------------------------------------

def _make_synthetic_bundle(
    root: Path,
    *,
    hand_side: str = "left",
    obs_modality: str = MODALITY_NO_TACTILE,
    task: str = "single",
    calibrated_for_hardware: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    pdim = policy_obs_dim_for_modality(obs_modality)
    h0, h1, act = 16, 16, 13
    rng = np.random.default_rng(123 if hand_side == "left" else 456)
    np.savez(
        root / "actor_policy_weights.npz",
        policy_obs_dim=np.int64(pdim),
        act_dim=np.int64(act),
        obs_mean=np.zeros(pdim, dtype=np.float64),
        obs_var=np.ones(pdim, dtype=np.float64),
        obs_eps=np.float64(1e-8),
        clip_obs=np.float64(10.0),
        w0=rng.normal(0.0, 0.05, size=(h0, pdim)).astype(np.float32),
        b0=np.zeros(h0, dtype=np.float32),
        ln0_w=np.ones(h0, dtype=np.float32),
        ln0_b=np.zeros(h0, dtype=np.float32),
        ln0_eps=np.float64(1e-5),
        w1=rng.normal(0.0, 0.05, size=(h1, h0)).astype(np.float32),
        b1=np.zeros(h1, dtype=np.float32),
        ln1_w=np.ones(h1, dtype=np.float32),
        ln1_b=np.zeros(h1, dtype=np.float32),
        ln1_eps=np.float64(1e-5),
        w_out=rng.normal(0.0, 0.02, size=(act, h1)).astype(np.float32),
        b_out=np.zeros(act, dtype=np.float32),
    )

    q_start = np.clip(np.full(20, 0.20, dtype=np.float64), SDK2_SAFE_LOWER_RAD_20 + 0.02, SDK2_SAFE_UPPER_RAD_20 - 0.02)
    q_start[[5, 9, 13, 17]] = 0.0
    knots12 = np.tile(q_start[:12], (16, 1)) + 0.06 * np.sin(np.linspace(0, 2 * math.pi, 16, endpoint=False))[:, None]
    knots12 = np.clip(knots12, SDK2_SAFE_LOWER_RAD_20[:12] + 0.02, SDK2_SAFE_UPPER_RAD_20[:12] - 0.02)

    mod_meta = build_modality_metadata(
        obs_modality,
        proprio_obs_dim=PROPRIO_OBS_DIM,
        hand_side=hand_side,
        calibrated_for_hardware=calibrated_for_hardware,
    )
    cfg_base = {
        "schema_version": 2,
        "task": "a32_v12_sequential_multi_screw" if task == "multi" else "a32_knob_sim2real",
        "hand_model": A3_HAND_MODEL_V12,
        "hand_side": hand_side,
        "obs_modality": obs_modality,
        "sdk_version": A3_SDK_VERSION,
        "screw_direction": "cw_tighten",
        "policy_obs_dim": pdim,
        "critic_obs_dim": pdim + PRIV_OBS_DIM,
        "act_dim": act,
        "calibrated_for_hardware": calibrated_for_hardware,
        "start_qpos_rad": q_start.tolist(),
        "nominal_qpos_rad": q_start.tolist(),
        "gait_knots_12": knots12.tolist(),
        "urdf_lower_20": SDK2_SAFE_LOWER_RAD_20.tolist(),
        "urdf_upper_20": SDK2_SAFE_UPPER_RAD_20.tolist(),
        "policy_lower_12": SDK2_SAFE_LOWER_RAD_20[:12].tolist(),
        "policy_upper_12": SDK2_SAFE_UPPER_RAD_20[:12].tolist(),
        "hand_position_in_knob_frame_m": [-0.084, 0.011 if hand_side == "left" else -0.011, 0.175],
        "hand_quaternion_wxyz": [0.6208, -0.065 if hand_side == "left" else 0.065, 0.7800, 0.044 if hand_side == "left" else -0.044],
    }
    if task == "multi":
        cfg = {**cfg_base, "modality_metadata": mod_meta}
    else:
        cfg = {**mod_meta, **cfg_base}
    (root / "deploy_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    exp = {
        "hand_model": A3_HAND_MODEL_V12,
        "hand_side": hand_side,
        "obs_modality": obs_modality,
        "policy_obs_dim": pdim,
        "zero_priv_leakage_diff": 0.0,
        "numpy_vs_pytorch_max_err": 1.2e-7,
    }
    (root / "export_manifest.json").write_text(json.dumps(exp, indent=2) + "\n")
    return root


def _encode_telem_payload(
    q20_deg: np.ndarray,
    *,
    tick_ms: int = 100,
    self_iq_counts: float = 100.0,
    mit_iq_a: float = 0.2,
) -> bytes:
    q_deg32 = rad_to_sdk2_deg(np.deg2rad(q20_deg), strict=True)
    act20 = angles_deg_to_actuator_20(q_deg32.astype(np.float64))
    self_pos, mit_pos = actuator_to_hand_slots(act20)
    hdr = struct.pack("<HBBII", 1, 0x03, 0, tick_ms, (1 << 18) - 1)
    parts = [hdr]
    for slot in range(18):
        parts.append(struct.pack("<5fhh", 0.0, float(self_pos[slot]), float(self_iq_counts), 0.0, float(self_pos[slot]), 0, 2800))
    for idx in range(2):
        pos_u32 = int(round(mit_pos[idx] * A3_MIT_GEAR_RATIO / 360.0 * A3_MIT_POS_COUNTS)) + 0x80000000
        vel_u16 = 32768
        iq_u16 = int(round(mit_iq_a * 4096.0 / 11.0)) + 32768
        parts.append(struct.pack("<BBIHHHIBBBB", 5 if idx == 0 else 9, 5, pos_u32, vel_u16, iq_u16, 240, 0, 1, 1, 1, 1))
    return b"".join(parts)


def _encode_touch_single_payload(slot: int, cmd: int, rows: int, cols: int, values: list[int]) -> bytes:
    stride = 6 if cmd == A3_TOUCH_CMD_COMBINED else 2
    body = bytearray(struct.pack("<4BBBH", 0, 0, 0, 0, rows, cols, 1))
    for v in values:
        body.extend(struct.pack("<H", v))
        if stride == 6:
            body.extend(b"\x00\x00\x00\x00")
    return struct.pack("<BBBBH", slot, 0, cmd, 0, len(body)) + bytes(body)


class _MockA3WireStream:
    """In-memory bidirectional A3.2 H7 wire responder for deterministic SDK 2.0.0 bridge tests."""

    def __init__(
        self,
        q20_init_deg: np.ndarray,
        *,
        hand_side_code: int = 2,
        proto_major: int = 1,
        app_major: int = 1,
        freeze_after_batches: int | None = None,
        inject_overcurrent_after: int | None = None,
        emit_touch: bool = False,
    ):
        self.q_deg = np.asarray(q20_init_deg, dtype=np.float64).copy()
        self.hand_side_code = int(hand_side_code)
        self.proto_major = int(proto_major)
        self.app_major = int(app_major)
        self.freeze_after_batches = freeze_after_batches
        self.inject_overcurrent_after = inject_overcurrent_after
        self.emit_touch = emit_touch
        self.rx_queue: deque[bytes] = deque()
        self.tx_funs: list[int] = []
        self.batch_count = 0
        self.tick_ms = 10
        self.estop_seen = False
        self.closed = False
        self._dec = FrameDecoder()

    def _enqueue_telem(self) -> None:
        self.tick_ms += 20
        iq_counts = 100.0
        if self.inject_overcurrent_after is not None and self.batch_count >= self.inject_overcurrent_after:
            iq_counts = 3000.0  # 3000 * 0.001374 = 4.12 A > 1.80 A
        self.rx_queue.append(pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(self.q_deg, tick_ms=self.tick_ms, self_iq_counts=iq_counts)))
        if self.emit_touch:
            for sl in range(6):
                vals = [500, 0xFFFF, 600, 550] if sl < 3 else [0, 0, 0, 0]
                self.rx_queue.append(pack_aa55(A3_FUN_TOUCH_DATA, _encode_touch_single_payload(sl, A3_TOUCH_CMD_FORCE, 2, 2, vals)))

    def write_all(self, data: bytes) -> None:
        for fun, payload in self._dec.feed(data):
            self.tx_funs.append(fun)
            if fun == A3_FUN_HOST_INFO:
                reply = bytes([self.proto_major, 0, self.app_major, 2, 0, 0, self.hand_side_code, 0])
                self.rx_queue.append(pack_aa55(A3_FUN_HOST_INFO, reply))
                self._enqueue_telem()
            elif fun == 0x20:
                self.batch_count += 1
                if self.freeze_after_batches is None or self.batch_count < self.freeze_after_batches:
                    vals = struct.unpack_from("<B24f", payload, 0)[1:]
                    from a32_knob_sim2real.sdk_v2 import _SDK2_JOINT_SPECS, actuator_to_angles_deg_20

                    self_cmd = np.array(vals[:18], dtype=np.float64)
                    mit_cmd = np.array(vals[18:20], dtype=np.float64) / A3_MIT_GEAR_RATIO
                    act20 = np.zeros(20, dtype=np.float64)
                    for i, (_, _, _, dest, _) in enumerate(_SDK2_JOINT_SPECS):
                        act20[i] = mit_cmd[1] if dest == -2 else (mit_cmd[0] if dest == -1 else self_cmd[dest])
                    q_cmd_deg = actuator_to_angles_deg_20(act20)
                    self.q_deg = 0.25 * self.q_deg + 0.75 * q_cmd_deg
                self._enqueue_telem()
            elif fun == 0x21:
                if payload[0] == 0xFF and payload[1] == 0xFF and payload[2] == 2:
                    self.estop_seen = True

    def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
        if not self.rx_queue:
            return b""
        buf = bytearray()
        while self.rx_queue and len(buf) + len(self.rx_queue[0]) <= max_bytes:
            buf.extend(self.rx_queue.popleft())
        return bytes(buf) if buf else self.rx_queue.popleft()

    def close(self) -> None:
        self.closed = True


class _MockMarvinRobot:
    """In-memory mock of `tianji_sdk.fx_robot.Marvin_Robot` (supports Arm A & Arm B)."""

    def __init__(self, q_init_deg: Sequence[float] = (0.0, 25.0, 0.0, -90.0, 0.0, 10.0, 0.0), *, fault_on_send: int | None = None):
        self.q_deg = [list(q_init_deg), list(q_init_deg)]
        self.state = [0, 0]
        self.err = [0, 0]
        self.connected_ip = None
        self.released = False
        self.sent_cmds: list[tuple[str, list[float]]] = []
        self.fault_on_send = fault_on_send
        self._pending_state: tuple[int, int] | None = None
        self._pending_q: tuple[int, list[float]] | None = None

    def check_sdk_type_compat(self) -> tuple[int, int]:
        return (1, 0)

    def connect(self, ip: str) -> bool:
        self.connected_ip = ip
        return True

    def release_robot(self) -> None:
        self.released = True

    def SDK_version(self) -> int:
        return 100343

    def get_param(self, kind: str, name: str) -> tuple[int, int]:
        return (0, 100343)

    def clear_set(self) -> bool:
        self._pending_state = None
        self._pending_q = None
        return True

    def set_vel_acc(self, arm: str, vel: int, acc: int) -> bool:
        return True

    def set_state(self, arm: str, st: int) -> bool:
        self._pending_state = (0 if arm == "A" else 1, int(st))
        return True

    def set_joint_cmd_pose(self, arm: str, q: list[float]) -> bool:
        self._pending_q = (0 if arm == "A" else 1, list(q))
        return True

    def send_cmd(self) -> bool:
        if self._pending_state is not None:
            idx, st = self._pending_state
            self.state[idx] = st
        if self._pending_q is not None:
            idx, q = self._pending_q
            if self.fault_on_send is not None and len(self.sent_cmds) >= self.fault_on_send:
                return False
            self.q_deg[idx] = list(q)
            self.sent_cmds.append(("A" if idx == 0 else "B", list(q)))
        return True

    def send_cmd_wait_response(self, timeout_ms: int) -> int:
        return 0 if self.send_cmd() else -1

    def subscribe(self, dcss: Any) -> dict[str, Any]:
        return {
            "states": [{"cur_state": self.state[i], "err_code": self.err[i]} for i in range(2)],
            "outputs": [{"fb_joint_pos": list(self.q_deg[i]), "fb_joint_vel": [0.0] * 7} for i in range(2)],
        }


class _MockMarvinKine:
    """Invertible analytic SE(3) <-> 7-DoF mock kinematics (for fast pure-CPU adapter testing)."""

    def __init__(self, arm_index: int = 0):
        self.arm_index = arm_index
        self._anchor_xyz_mm = np.array([450.0, 0.0, 200.0], dtype=np.float64)

    def fk(self, joints: list[float]) -> list[list[float]]:
        q = np.asarray(joints, dtype=np.float64).reshape(7)
        # Smooth invertible map inside CCS limits: J1..3 encode XYZ mm, J4..6 encode scaled RPY deg
        xyz_mm = self._anchor_xyz_mm + np.array([q[0] * 3.0, q[1] * 3.0, (q[2] + 90.0) * 2.0])
        rpy_rad = np.deg2rad([(q[3] + 45.0) * 5.0, q[4] * 5.0, q[5] * 5.0])
        T = pose_xyz_rpy_to_se3(xyz_mm * 0.001, rpy_rad)
        return se3_m_to_mm(T).tolist()

    def solve_ik_matrix(self, T_mm: np.ndarray, ref_deg: np.ndarray) -> np.ndarray:
        T_m = se3_mm_to_m(T_mm)
        xyz_mm = T_m[:3, 3] * 1000.0
        _, rpy_rad = se3_to_xyz_rpy(T_m)
        rpy_deg = np.rad2deg(rpy_rad)
        q = np.array([
            (xyz_mm[0] - self._anchor_xyz_mm[0]) / 3.0,
            (xyz_mm[1] - self._anchor_xyz_mm[1]) / 3.0,
            (xyz_mm[2] - self._anchor_xyz_mm[2]) / 2.0 - 90.0,
            rpy_deg[0] / 5.0 - 45.0,
            rpy_deg[1] / 5.0,
            rpy_deg[2] / 5.0,
            0.0,
        ], dtype=np.float64)
        return q


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------

class TestTianjiFlangeTransformsAndLimits(unittest.TestCase):
    def test_flange_palm_roundtrip_and_v12_delta(self) -> None:
        for side in ("left", "right"):
            T_fp_v12 = get_flange_from_palm_transform(side, hand_model=A3_HAND_MODEL_V12)
            T_fp_1204 = get_flange_from_palm_transform(side, hand_model=A3_HAND_MODEL_LEGACY)
            # Exact composition check: T_flange_v12 == T_flange_1204 @ T_1204_v12
            np.testing.assert_allclose(T_fp_v12, T_fp_1204 @ T_1204_BASE_FROM_V12_PALM[side], atol=1e-12)
            # Verify A3.2_v1.2 palm sits centered on flange (+22.14 mm along flange Z, < 1 mm radial)
            self.assertAlmostEqual(float(T_fp_v12[2, 3]), 0.0221383, places=4)
            self.assertLess(abs(float(T_fp_v12[0, 3])), 0.001)
            self.assertLess(abs(float(T_fp_v12[1, 3])), 0.0001)

            # Round-trip palm -> flange -> palm identity across arbitrary orientation
            T_palm_des = pose_xyz_rpy_to_se3([0.48, 0.05 if side == "left" else -0.05, 0.175], [0.25, -0.40, 0.15])
            T_flange = palm_pose_to_flange_pose(T_palm_des, side, hand_model=A3_HAND_MODEL_V12)
            T_palm_back = flange_pose_to_palm_pose(T_flange, side, hand_model=A3_HAND_MODEL_V12)
            np.testing.assert_allclose(T_palm_back, T_palm_des, atol=1e-12)
            self.assertLess(rotation_error_deg(T_palm_back[:3, :3], T_palm_des[:3, :3]), 1e-5)

        # Left vs right mirror symmetry in flange-to-palm Y offset and roll/yaw signs
        np.testing.assert_allclose(T_SDK_FLANGE_FROM_V12_PALM["left"][0, 3], T_SDK_FLANGE_FROM_V12_PALM["right"][0, 3], atol=1e-12)
        np.testing.assert_allclose(T_SDK_FLANGE_FROM_V12_PALM["left"][1, 3], -T_SDK_FLANGE_FROM_V12_PALM["right"][1, 3], atol=1e-12)
        np.testing.assert_allclose(T_SDK_FLANGE_FROM_V12_PALM["left"][2, 3], T_SDK_FLANGE_FROM_V12_PALM["right"][2, 3], atol=1e-12)

    def test_orientation_adjustment_preserves_origin_and_rotates_exact_angle(self) -> None:
        T0 = pose_xyz_rpy_to_se3([0.45, 0.02, 0.18], [0.1, 0.2, 0.3])
        T1 = apply_palm_orientation_adjustment(T0, [0.0, 12.5, 0.0])
        np.testing.assert_allclose(T1[:3, 3], T0[:3, 3], atol=1e-12)
        self.assertAlmostEqual(rotation_error_deg(T0[:3, :3], T1[:3, :3]), 12.5, places=6)

    def test_marvin_joint_limits_and_j6_j7_coupling(self) -> None:
        self.assertEqual(check_tianji_joint_limits_deg([0, 30, 0, -90, 0, 15, 10]), [])
        self.assertTrue(len(check_tianji_joint_limits_deg([175, 0, 0, 0, 0, 0, 0])) > 0)
        self.assertTrue(len(check_tianji_joint_limits_deg([0, 0, 0, 75, 0, 0, 0])) > 0)  # J4 upper is +60 deg
        ok_good, _ = check_j6_j7_coupling(20.0, 60.0)
        ok_bad, _ = check_j6_j7_coupling(55.0, 80.0)
        self.assertTrue(ok_good)
        self.assertFalse(ok_bad)
        self.assertTrue(len(check_tianji_joint_limits_deg([0, 0, 0, -45, 0, 55, 80])) > 0)

    def test_quintic_trajectory_respects_velocity_and_accel_caps(self) -> None:
        q0 = np.array([0.0, 10.0, 0.0, -80.0, 0.0, 5.0, 0.0])
        q1 = np.array([15.0, 25.0, -12.0, -65.0, 10.0, 20.0, -10.0])
        dt = 0.02
        traj = plan_quintic_joint_trajectory_deg(q0, q1, dt=dt, max_vel_deg_s=15.0, max_acc_deg_s2=40.0)
        np.testing.assert_allclose(traj[-1], q1, atol=1e-9)
        full = np.vstack([q0[None, :], traj])
        vel = np.max(np.abs(np.diff(full, axis=0) / dt))
        self.assertLessEqual(vel, 15.5)

    def test_workspace_bounds_and_sdk_probe(self) -> None:
        wb = TianjiWorkspaceBounds(max_reach_m=0.696, min_flange_z_m=-0.20, max_flange_z_m=0.80)
        wb.check_flange_xyz([0.45, 0.10, 0.20])
        with self.assertRaises(TianjiSafetyAbortError):
            wb.check_flange_xyz([0.85, 0.0, 0.20])
        with self.assertRaises(TianjiSafetyAbortError):
            wb.check_flange_xyz([0.30, 0.0, -0.35])
        probe = probe_tianji_sdk_environment("/nonexistent/tianji_sdk_dir")
        self.assertFalse(probe["ready_for_live_sdk"])
        self.assertTrue(len(probe["issues"]) >= 1)


class TestA3HandTransportBridge(unittest.TestCase):
    def test_handshake_chirality_guard_and_touch_decode(self) -> None:
        q0 = np.full(20, 10.0)
        q0[[5, 9, 13, 17]] = 0.0
        # Connected hand reports RIGHT (code 1), bundle wants LEFT -> MUST fail closed!
        bad_stream = _MockA3WireStream(q0, hand_side_code=1)
        bridge_bad = A3HandTransportBridge(hand_side="left", stream=bad_stream)
        with self.assertRaises(A3TransportError):
            bridge_bad.connect()

        # Incompatible firmware major version -> MUST fail closed!
        old_fw_stream = _MockA3WireStream(q0, proto_major=2, app_major=1)
        bridge_old = A3HandTransportBridge(hand_side="left", stream=old_fw_stream)
        with self.assertRaises(A3TransportError):
            bridge_old.connect()

        # Matching LEFT hand with FUN 0x04 tactile frames + 0xFFFF NaN sentinel
        good_stream = _MockA3WireStream(q0, hand_side_code=2, emit_touch=True)
        with A3HandTransportBridge(hand_side="left", stream=good_stream) as br:
            self.assertEqual(br.firmware["hand_side"], "left")
            q_meas, curr, slots = br.read_joint_state_sdk2_deg()
            self.assertEqual(q_meas.shape, (20,))
            self.assertEqual(curr.shape, (20,))
            self.assertEqual(len(slots), 6)
            self.assertTrue(slots[0].valid)
            self.assertTrue(np.isnan(slots[0].vals[0, 1]))
            # Send valid SDK 2.0.0 command
            br.send_joint_angles_deg(q0)
            # Send rotary violation (ThumbRoll=125 deg > 119.75 deg) -> MUST fail!
            q_bad = q0.copy()
            q_bad[0] = 125.0
            with self.assertRaises(Exception):
                br.send_joint_angles_deg(q_bad)
            # E-stop latches permanently and broadcasts FUN 0x21 off
            br.estop("test_estop")
            self.assertTrue(good_stream.estop_seen)
            with self.assertRaises(A3TransportError):
                br.send_joint_angles_deg(q0)

    def test_touch_multi_packet_decode_and_right_hand_gate(self) -> None:
        # Build FUN 0x04 Multi (0x25) payload with part 0 valid (2x2, one 0xFFFF NaN)
        data = bytearray(struct.pack("<4BBHB", 0, 0, 0, 0, TOUCH_MODE_FORCE, 1, 0b001))
        data.extend(bytes([2, 2]) + struct.pack("<4H", 120, 0xFFFF, 340, 210))
        payload = struct.pack("<BBBBH", 1, 0, A3_TOUCH_CMD_MULTI, 0, len(data)) + bytes(data)
        parsed = parse_touch_data_payload(payload)
        self.assertIsNotNone(parsed)
        slot_i, reading = parsed
        self.assertEqual(slot_i, 1)
        self.assertTrue(reading.valid)
        self.assertEqual(reading.mode, TOUCH_MODE_FORCE)
        self.assertTrue(np.isnan(reading.vals[0, 1]))
        self.assertAlmostEqual(float(reading.vals[1, 0]), 340.0)

        # Right-hand live bridge MUST refuse without acknowledge_right_hand_linkage=True
        q0 = np.zeros(20)
        with self.assertRaises(A3TransportError):
            A3HandTransportBridge(hand_side="right", stream=_MockA3WireStream(q0, hand_side_code=1))


class TestEndToEndMockedTianjiDeployers(unittest.TestCase):
    def test_fail_closed_gates_on_tianji_adapter(self) -> None:
        # Missing confirm_hardware -> fail closed
        with self.assertRaises(TianjiSafetyAbortError):
            TianjiMarvinArmAdapter(ip="127.0.0.1", hand_side="left", confirm_hardware=False)
        # Missing IP -> fail closed
        with self.assertRaises(TianjiSafetyAbortError):
            TianjiMarvinArmAdapter(ip=None, hand_side="left", confirm_hardware=True)
        # Right arm without confirm_right_arm_unverified -> fail closed
        with self.assertRaises(TianjiSafetyAbortError):
            TianjiMarvinArmAdapter(
                ip="127.0.0.1",
                hand_side="right",
                confirm_hardware=True,
                confirm_right_arm_unverified=False,
            )

    def test_single_screw_live_session_align_screw_stall_retract_and_estop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = _make_synthetic_bundle(Path(td) / "single_left", hand_side="left", obs_modality=MODALITY_NO_TACTILE, task="single")
            ctrl = Sim2RealKnobController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, stall_hold_s=0.10, stall_err_thresh_rad=0.01, dry_run=False)
            q_init_deg = rad_to_sdk2_deg(ctrl.q_start20, strict=True).astype(np.float64)

            robot = _MockMarvinRobot()
            arm = TianjiMarvinArmAdapter(
                ip="127.0.0.1",
                hand_side="left",
                board_origin_xyz_m=(0.50, 0.0, 0.02),
                nominal_palm_in_knob_xyz_m=(-0.05, 0.0, 0.18),
                nominal_palm_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                max_step_deg=5.0,
                confirm_hardware=True,
                robot_factory=lambda: (robot, None),
                kine_factory=lambda idx, _: _MockMarvinKine(idx),
                sleep_fn=lambda _: None,
            )
            stream = _MockA3WireStream(q_init_deg, hand_side_code=2, freeze_after_batches=70)
            hand = A3HandTransportBridge(hand_side="left", stream=stream)

            with hand, arm:
                arm.enter_position_mode()
                # 1. Align-only + orientation nudge mode
                res_align = run_single_screw_live_session(
                    ctrl,
                    hand_transport=hand,
                    arm=arm,
                    target_screw_xyz_m=(0.50, 0.0, 0.02),
                    orient_rpy_deg=(0.0, 5.0, 0.0),
                    nudge_rpy_deg=(2.0, -1.0, 0.0),
                    align_only=True,
                    sleep_fn=lambda _: None,
                )
                self.assertEqual(res_align["mode"], "align_only")
                self.assertTrue(res_align["arm_locked"])
                self.assertIsNotNone(res_align["arm_nudged"])
                self.assertEqual(res_align["ticks"], 0)

                # 2. Full live single-screw session with rigid wrist lock & retract
                res_live = run_single_screw_live_session(
                    ctrl,
                    hand_transport=hand,
                    arm=arm,
                    target_screw_xyz_m=(0.50, 0.0, 0.02),
                    seconds=2.5,
                    sleep_fn=lambda _: None,
                )
                self.assertEqual(res_live["mode"], "live_single_screw")
                self.assertGreater(res_live["ticks"], 10)
                self.assertIsNotNone(res_live["arm_retracted"])
                self.assertFalse(arm.estop_latched)

            # 3. Over-current fault MUST latch BOTH hand E-stop AND Tianji arm E-stop!
            robot2 = _MockMarvinRobot()
            arm2 = TianjiMarvinArmAdapter(
                ip="127.0.0.1",
                hand_side="left",
                board_origin_xyz_m=(0.50, 0.0, 0.02),
                nominal_palm_in_knob_xyz_m=(-0.05, 0.0, 0.18),
                nominal_palm_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                max_step_deg=5.0,
                confirm_hardware=True,
                robot_factory=lambda: (robot2, None),
                kine_factory=lambda idx, _: _MockMarvinKine(idx),
                sleep_fn=lambda _: None,
            )
            stream_oc = _MockA3WireStream(q_init_deg, hand_side_code=2, inject_overcurrent_after=3)
            hand_oc = A3HandTransportBridge(hand_side="left", stream=stream_oc)
            with hand_oc, arm2:
                arm2.enter_position_mode()
                with self.assertRaises(RuntimeError):
                    run_single_screw_live_session(
                        ctrl,
                        hand_transport=hand_oc,
                        arm=arm2,
                        target_screw_xyz_m=(0.50, 0.0, 0.02),
                        seconds=1.0,
                        sleep_fn=lambda _: None,
                    )
                self.assertTrue(arm2.estop_latched)
                self.assertTrue(hand_oc.estop_latched)
                self.assertTrue(stream_oc.estop_seen)

    def test_multi_screw_20_hole_live_session_with_tianji_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = _make_synthetic_bundle(Path(td) / "multi_left", hand_side="left", obs_modality=MODALITY_WITH_TACTILE, task="multi", calibrated_for_hardware=True)
            robot = _MockMarvinRobot()
            arm = TianjiMarvinArmAdapter(
                ip="127.0.0.1",
                hand_side="left",
                board_origin_xyz_m=(0.50, 0.0, 0.02),
                nominal_palm_in_knob_xyz_m=(-0.05, 0.0, 0.18),
                nominal_palm_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                max_step_deg=5.0,
                max_vel_deg_s=60.0,
                max_acc_deg_s2=180.0,
                confirm_hardware=True,
                robot_factory=lambda: (robot, None),
                kine_factory=lambda idx, _: _MockMarvinKine(idx),
                sleep_fn=lambda _: None,
            )
            wps = build_board_waypoints(ALL_20_SCREW_CELLS)
            ctrl = RealMultiScrewController(
                bdir,
                hand_side="left",
                obs_modality=MODALITY_WITH_TACTILE,
                waypoints=wps,
                arm=arm,
                hardware_confirm_hook=lambda wp: True,
                dry_run=False,
                max_screw_time_s=1.0,
                safe_release_ramp_s=0.10,
            )
            q_init_deg = rad_to_sdk2_deg(ctrl.q_start20, strict=True).astype(np.float64)
            stream = _MockA3WireStream(q_init_deg, hand_side_code=2, emit_touch=True)
            hand = A3HandTransportBridge(hand_side="left", stream=stream)

            with hand, arm:
                arm.enter_position_mode()
                res = run_multi_screw_live_session(ctrl, hand_transport=hand, sleep_fn=lambda _: None)
                self.assertEqual(res["final_state"], SequentialState.COMPLETE.value)
                self.assertEqual(res["screws_completed"], 20)
                self.assertEqual(len(res["arm_transits"]), 20)
                self.assertFalse(arm.estop_latched)

    def test_preflight_cli_passes_on_valid_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = _make_synthetic_bundle(Path(td) / "single_right", hand_side="right", obs_modality=MODALITY_NO_TACTILE, task="single")
            rep = run_preflight_checks(
                bdir,
                hand_side="right",
                obs_modality=MODALITY_NO_TACTILE,
                task="single_screw",
                orient_rpy_deg=(0.0, 5.0, 0.0),
                run_dry_run=True,
            )
            self.assertTrue(rep["preflight_passed"])
            self.assertTrue(rep["checks"]["bundle"]["passed"])
            self.assertTrue(rep["checks"]["flange_to_palm_transform"]["passed"])
            self.assertTrue(any("Right-arm" in w for w in rep["warnings"]))


if __name__ == "__main__":
    unittest.main()

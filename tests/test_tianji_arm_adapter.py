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
    A3_FUN_HAND_POS_BATCH,
    A3_FUN_HAND_TELEM,
    A3_FUN_HOST_INFO,
    A3_FUN_SOFT_POWER,
    A3_FUN_TOUCH_DATA,
    A3_MIT_GEAR_RATIO,
    A3_MIT_POS_COUNTS,
    A3_TOUCH_CMD_COMBINED,
    A3_TOUCH_CMD_FORCE,
    A3_TOUCH_CMD_MULTI,
    A3HandTransportBridge,
    A3TransportError,
    FrameDecoder,
    load_hardware_channel_overlay,
    open_hand_and_verify,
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
    DEFAULT_BOARD_IN_WORLD_RPY_DEG,
    DEFAULT_BOARD_IN_WORLD_XYZ_M,
    T_1204_BASE_FROM_V12_PALM,
    T_SDK_FLANGE_FROM_1204_BASE,
    T_SDK_FLANGE_FROM_V12_PALM,
    TIANJI_RIG_ARM_MOUNTS,
    TIANJI_RIG_SUPPORT_COLUMN,
    TIANJI_RIG_SUPPORT_FOOT,
    TIANJI_RIG_TABLETOP,
    TianjiMarvinArmAdapter,
    TianjiSafetyAbortError,
    TianjiWorkspaceBounds,
    apply_palm_orientation_adjustment,
    calibrate_board_from_3_points,
    check_j6_j7_coupling,
    check_tianji_joint_limits_deg,
    compute_board_hole_palm_se3,
    compute_board_in_arm_base_from_world,
    default_board_pose_in_arm_base,
    flange_pose_to_palm_pose,
    get_flange_from_palm_transform,
    get_world_from_arm_base_transform,
    palm_pose_to_flange_pose,
    plan_quintic_joint_trajectory_deg,
    pose_xyz_rpy_to_se3,
    probe_tianji_sdk_environment,
    require_bundle_hand_pose,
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
    self_online_mask: int = (1 << 18) - 1,
    mit_fault: int = 0,
    linear_offset_mm: float = 0.0,
) -> bytes:
    q_deg32 = rad_to_sdk2_deg(np.deg2rad(q20_deg), strict=True)
    act20 = angles_deg_to_actuator_20(q_deg32.astype(np.float64))
    self_pos, mit_pos = actuator_to_hand_slots(act20)
    if linear_offset_mm != 0.0:
        self_pos = self_pos.copy()
        self_pos[0] += float(linear_offset_mm)  # slot 0 is a linear actuator (thumb_flex/index_dip etc.)
    hdr = struct.pack("<HBBII", 1, 0x03, 0, tick_ms, int(self_online_mask))
    parts = [hdr]
    for slot in range(18):
        parts.append(struct.pack("<5fhh", 0.0, float(self_pos[slot]), float(self_iq_counts), 0.0, float(self_pos[slot]), 0, 2800))
    for idx in range(2):
        pos_u32 = int(round(mit_pos[idx] * A3_MIT_GEAR_RATIO / 360.0 * A3_MIT_POS_COUNTS)) + 0x80000000
        vel_u16 = 32768
        iq_u16 = int(round(mit_iq_a * 4096.0 / 11.0)) + 32768
        parts.append(struct.pack("<BBIHHHIBBBB", 5 if idx == 0 else 9, 5, pos_u32, vel_u16, iq_u16, 240, int(mit_fault), 1, 1, 1, 1))
    return b"".join(parts)


def _encode_touch_single_payload(
    slot: int,
    cmd: int,
    rows: int,
    cols: int,
    values: list[int],
    tangential_xy: list[tuple[int, int]] | None = None,
) -> bytes:
    stride = 6 if cmd == A3_TOUCH_CMD_COMBINED else 2
    body = bytearray(struct.pack("<4BBBH", 0, 0, 0, 0, rows, cols, 1))
    for idx, v in enumerate(values):
        body.extend(struct.pack("<H", v))
        if stride == 6:
            fx, fy = tangential_xy[idx] if tangential_xy is not None else (0, 0)
            body.extend(struct.pack("<hh", int(fx), int(fy)))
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
        self_online_mask: int = (1 << 18) - 1,
        mit_fault: int = 0,
        linear_offset_mm: float = 0.0,
        jam_hand: bool = False,
        stop_telemetry_after: int | None = None,
        interrupt_on_batch: int | None = None,
    ):
        self.q_deg = np.asarray(q20_init_deg, dtype=np.float64).copy()
        self.hand_side_code = int(hand_side_code)
        self.proto_major = int(proto_major)
        self.app_major = int(app_major)
        self.freeze_after_batches = freeze_after_batches
        self.inject_overcurrent_after = inject_overcurrent_after
        self.emit_touch = emit_touch
        self.self_online_mask = int(self_online_mask)
        self.mit_fault = int(mit_fault)
        self.linear_offset_mm = float(linear_offset_mm)
        self.jam_hand = bool(jam_hand)
        self.stop_telemetry_after = stop_telemetry_after
        self.interrupt_on_batch = interrupt_on_batch
        self.rx_queue: deque[bytes] = deque()
        self.tx_funs: list[int] = []
        self.batch_count = 0
        self.tick_ms = 10
        self.estop_seen = False
        self.enable_self_seen = False
        self.soft_power_off_seen = False
        self.last_batch_vals: tuple[float, ...] | None = None
        self.closed = False
        self._dec = FrameDecoder()

    def _enqueue_telem(self) -> None:
        if self.stop_telemetry_after is not None and self.batch_count >= self.stop_telemetry_after:
            return
        self.tick_ms += 20
        iq_counts = 100.0
        if self.inject_overcurrent_after is not None and self.batch_count >= self.inject_overcurrent_after:
            iq_counts = 3000.0  # 3000 * 0.001374 = 4.12 A > 1.80 A
        self.rx_queue.append(
            pack_aa55(
                A3_FUN_HAND_TELEM,
                _encode_telem_payload(
                    self.q_deg,
                    tick_ms=self.tick_ms,
                    self_iq_counts=iq_counts,
                    self_online_mask=self.self_online_mask,
                    mit_fault=self.mit_fault,
                    linear_offset_mm=self.linear_offset_mm,
                ),
            )
        )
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
            elif fun == A3_FUN_HAND_POS_BATCH:
                self.batch_count += 1
                vals = struct.unpack_from("<B24f", payload, 0)[1:]
                self.last_batch_vals = vals
                if self.interrupt_on_batch is not None and self.batch_count == self.interrupt_on_batch:
                    raise KeyboardInterrupt("Simulated SIGINT during 50 Hz batch send")
                if not self.jam_hand and (self.freeze_after_batches is None or self.batch_count < self.freeze_after_batches):
                    from a32_knob_sim2real.sdk_v2 import _SDK2_JOINT_SPECS, actuator_to_angles_deg_20

                    self_cmd = np.array(vals[:18], dtype=np.float64)
                    mit_cmd = np.array(vals[18:20], dtype=np.float64) / A3_MIT_GEAR_RATIO
                    act20 = np.zeros(20, dtype=np.float64)
                    for i, (_, _, _, dest, _) in enumerate(_SDK2_JOINT_SPECS):
                        act20[i] = mit_cmd[1] if dest == -2 else (mit_cmd[0] if dest == -1 else self_cmd[dest])
                    q_cmd_deg = actuator_to_angles_deg_20(act20, clamp_feedback_jitter=True)
                    self.q_deg = 0.25 * self.q_deg + 0.75 * q_cmd_deg
                self._enqueue_telem()
            elif fun == 0x21:
                if payload[0] == 0xFF and payload[1] == 0xFF and payload[2] == 2:
                    self.estop_seen = True
                elif payload[0] == 0xFF and payload[1] == 0xFF and payload[2] == 1:
                    self.enable_self_seen = True
            elif fun == A3_FUN_SOFT_POWER:
                if len(payload) >= 1 and payload[0] == 0:
                    self.soft_power_off_seen = True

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

    def __init__(
        self,
        q_init_deg: Sequence[float] = (0.0, 0.0, -90.0, -45.0, 0.0, 0.0, 0.0),
        *,
        fault_on_send: int | None = None,
        fail_subscribe: bool = False,
    ):
        self.q_deg = [list(q_init_deg), list(q_init_deg)]
        self.state = [0, 0]
        self.err = [0, 0]
        self.connected_ip = None
        self.released = False
        self.sent_cmds: list[tuple[str, list[float]]] = []
        self.fault_on_send = fault_on_send
        self.fail_subscribe = fail_subscribe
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
        if self.fail_subscribe:
            return {}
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
                board_rpy_deg=(0.0, 0.0, 0.0),
                allow_nonstandard_board_orientation=True,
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
                # 1. Align-only + orientation nudge mode (override bundle nominal pose so mock IK stays near anchor)
                ctrl.cfg["hand_position_in_knob_frame_m"] = [-0.05, 0.0, 0.18]
                ctrl.cfg["hand_quaternion_wxyz"] = [1.0, 0.0, 0.0, 0.0]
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
                board_rpy_deg=(0.0, 0.0, 0.0),
                allow_nonstandard_board_orientation=True,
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
                board_rpy_deg=(0.0, 0.0, 0.0),
                allow_nonstandard_board_orientation=True,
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


class TestBlindReviewP0P1Regressions(unittest.TestCase):
    """Explicit regression suite verifying every P0 (1..6), P1 (1..6), and P2 fix."""

    def test_p0_1_keyboard_interrupt_estops_hand_and_arm_and_context_exit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = _make_synthetic_bundle(Path(td) / "s_left", hand_side="left", task="single")
            ctrl = Sim2RealKnobController(bdir, hand_side="left", dry_run=False)
            ctrl.cfg["hand_position_in_knob_frame_m"] = [-0.05, 0.0, 0.18]
            ctrl.cfg["hand_quaternion_wxyz"] = [1.0, 0.0, 0.0, 0.0]
            q_init_deg = rad_to_sdk2_deg(ctrl.q_start20, strict=True).astype(np.float64)

            # Single-screw KeyboardInterrupt during 50 Hz loop MUST E-stop BOTH hand and arm
            robot = _MockMarvinRobot()
            arm = TianjiMarvinArmAdapter(
                ip="127.0.0.1",
                hand_side="left",
                board_origin_xyz_m=(0.50, 0.0, 0.02),
                board_rpy_deg=(0.0, 0.0, 0.0),
                allow_nonstandard_board_orientation=True,
                nominal_palm_in_knob_xyz_m=(-0.05, 0.0, 0.18),
                nominal_palm_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                max_step_deg=5.0,
                confirm_hardware=True,
                robot_factory=lambda: (robot, None),
                kine_factory=lambda idx, _: _MockMarvinKine(idx),
                sleep_fn=lambda _: None,
            )
            stream = _MockA3WireStream(q_init_deg, hand_side_code=2, interrupt_on_batch=4)
            hand = A3HandTransportBridge(hand_side="left", stream=stream)
            with hand, arm:
                hand.enable_all_self_motors()
                self.assertTrue(stream.enable_self_seen)
                arm.enter_position_mode()
                with self.assertRaises(KeyboardInterrupt):
                    run_single_screw_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm,
                        target_screw_xyz_m=(0.50, 0.0, 0.02),
                        seconds=2.0,
                        sleep_fn=lambda _: None,
                    )
                self.assertTrue(hand.estop_latched)
                self.assertTrue(stream.estop_seen)
                self.assertTrue(arm.estop_latched)
                # P1-1: verify MIT zero-vel / zero-iq hold frame was sent during estop
                self.assertIsNotNone(stream.last_batch_vals)
                assert stream.last_batch_vals is not None
                self.assertEqual(stream.last_batch_vals[20:24], (0.0, 0.0, 0.0, 0.0))

            # Multi-screw KeyboardInterrupt MUST E-stop BOTH hand and arm
            bdir_m = _make_synthetic_bundle(Path(td) / "m_left", hand_side="left", task="multi")
            robot_m = _MockMarvinRobot()
            arm_m = TianjiMarvinArmAdapter(
                ip="127.0.0.1",
                hand_side="left",
                board_origin_xyz_m=(0.50, 0.0, 0.02),
                board_rpy_deg=(0.0, 0.0, 0.0),
                allow_nonstandard_board_orientation=True,
                nominal_palm_in_knob_xyz_m=(-0.05, 0.0, 0.18),
                nominal_palm_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                max_step_deg=5.0,
                confirm_hardware=True,
                robot_factory=lambda: (robot_m, None),
                kine_factory=lambda idx, _: _MockMarvinKine(idx),
                sleep_fn=lambda _: None,
            )
            ctrl_m = RealMultiScrewController(
                bdir_m,
                hand_side="left",
                obs_modality=MODALITY_NO_TACTILE,
                waypoints=build_board_waypoints(DEFAULT_4_SCREW_CELLS[:2]),
                arm=arm_m,
                hardware_confirm_hook=lambda wp: True,
                dry_run=False,
            )
            stream_m = _MockA3WireStream(q_init_deg, hand_side_code=2, interrupt_on_batch=4)
            hand_m = A3HandTransportBridge(hand_side="left", stream=stream_m)
            with hand_m, arm_m:
                arm_m.enter_position_mode()
                with self.assertRaises(KeyboardInterrupt):
                    run_multi_screw_live_session(ctrl_m, hand_transport=hand_m, sleep_fn=lambda _: None)
                self.assertTrue(hand_m.estop_latched)
                self.assertTrue(stream_m.estop_seen)
                self.assertTrue(arm_m.estop_latched)

            # Context exit while motors are enabled MUST trigger E-stop before closing stream
            stream_ctx = _MockA3WireStream(q_init_deg, hand_side_code=2)
            with A3HandTransportBridge(hand_side="left", stream=stream_ctx) as hand_ctx:
                hand_ctx.enable_all_self_motors()
                self.assertFalse(stream_ctx.estop_seen)
            self.assertTrue(stream_ctx.estop_seen)
            self.assertTrue(stream_ctx.closed)

    def test_p0_2_open_hand_verification_blocks_jammed_hand_and_tick_cap_never_blind_retracts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = _make_synthetic_bundle(Path(td) / "s_jam", hand_side="left", task="single")
            ctrl = Sim2RealKnobController(bdir, hand_side="left", dry_run=False)
            ctrl.cfg["hand_position_in_knob_frame_m"] = [-0.05, 0.0, 0.18]
            ctrl.cfg["hand_quaternion_wxyz"] = [1.0, 0.0, 0.0, 0.0]
            # Start closed (25 deg away from open) and jammed -> open_hand_and_verify MUST fail & block arm motion!
            q_closed = rad_to_sdk2_deg(ctrl.q_start20, strict=True).astype(np.float64) + 25.0
            q_closed[[5, 9, 13, 17]] = 0.0
            q_closed = np.clip(q_closed, 0.0, 80.0)
            stream_jam = _MockA3WireStream(q_closed, hand_side_code=2, jam_hand=True)
            robot = _MockMarvinRobot()
            arm = TianjiMarvinArmAdapter(
                ip="127.0.0.1",
                hand_side="left",
                board_origin_xyz_m=(0.50, 0.0, 0.02),
                board_rpy_deg=(0.0, 0.0, 0.0),
                allow_nonstandard_board_orientation=True,
                nominal_palm_in_knob_xyz_m=(-0.05, 0.0, 0.18),
                nominal_palm_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                confirm_hardware=True,
                robot_factory=lambda: (robot, None),
                kine_factory=lambda idx, _: _MockMarvinKine(idx),
                sleep_fn=lambda _: None,
            )
            hand = A3HandTransportBridge(hand_side="left", stream=stream_jam)
            with hand, arm:
                arm.enter_position_mode()
                cmds_before = len(robot.sent_cmds)
                with self.assertRaises(A3TransportError):
                    run_single_screw_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm,
                        target_screw_xyz_m=(0.50, 0.0, 0.02),
                        open_verify_timeout_s=0.08,
                        sleep_fn=lambda _: None,
                    )
                self.assertEqual(len(robot.sent_cmds), cmds_before)  # arm NEVER moved!
                self.assertTrue(hand.estop_latched)
                self.assertTrue(arm.estop_latched)

            # Multi-screw tick cap hit while SCREWING MUST abort & E-stop WITHOUT calling retract_safe!
            bdir_m = _make_synthetic_bundle(Path(td) / "m_cap", hand_side="left", task="multi")
            robot_m = _MockMarvinRobot()
            retract_called = {"count": 0}

            class _SpyArm(TianjiMarvinArmAdapter):
                def retract_safe(self, **kwargs):
                    retract_called["count"] += 1
                    return super().retract_safe(**kwargs)

            arm_m = _SpyArm(
                ip="127.0.0.1",
                hand_side="left",
                board_origin_xyz_m=(0.50, 0.0, 0.02),
                board_rpy_deg=(0.0, 0.0, 0.0),
                allow_nonstandard_board_orientation=True,
                nominal_palm_in_knob_xyz_m=(-0.05, 0.0, 0.18),
                nominal_palm_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                max_step_deg=5.0,
                confirm_hardware=True,
                robot_factory=lambda: (robot_m, None),
                kine_factory=lambda idx, _: _MockMarvinKine(idx),
                sleep_fn=lambda _: None,
            )
            ctrl_m = RealMultiScrewController(
                bdir_m,
                hand_side="left",
                obs_modality=MODALITY_NO_TACTILE,
                waypoints=build_board_waypoints(DEFAULT_4_SCREW_CELLS[:2]),
                arm=arm_m,
                hardware_confirm_hook=lambda wp: True,
                dry_run=False,
                max_screw_time_s=5.0,
            )
            q_open = rad_to_sdk2_deg(ctrl_m.q_start20, strict=True).astype(np.float64)
            hand_m = A3HandTransportBridge(hand_side="left", stream=_MockA3WireStream(q_open, hand_side_code=2))
            with hand_m, arm_m:
                arm_m.enter_position_mode()
                with self.assertRaises(SafetyAbortError):
                    run_multi_screw_live_session(ctrl_m, hand_transport=hand_m, max_total_ticks=15, sleep_fn=lambda _: None)
                self.assertEqual(retract_called["count"], 0)
                self.assertTrue(hand_m.estop_latched)
                self.assertTrue(arm_m.estop_latched)

    def test_p0_3_fail_closed_on_missing_bundle_hand_pose(self) -> None:
        with self.assertRaises(ValueError):
            require_bundle_hand_pose({})
        with self.assertRaises(ValueError):
            require_bundle_hand_pose({"hand_position_in_knob_frame_m": [0.0, 0.0, 0.12]})
        with tempfile.TemporaryDirectory() as td:
            bdir = _make_synthetic_bundle(Path(td) / "no_pose", hand_side="left", task="single")
            cfg_p = bdir / "deploy_config.json"
            cfg = json.loads(cfg_p.read_text())
            del cfg["hand_position_in_knob_frame_m"]
            cfg_p.write_text(json.dumps(cfg))
            rep = run_preflight_checks(bdir, hand_side="left", task="single_screw", run_dry_run=False)
            self.assertFalse(rep["preflight_passed"])
            self.assertFalse(rep["checks"]["flange_to_palm_transform"]["passed"])
            self.assertTrue(any("hand_position_in_knob_frame_m" in s for s in rep["blocking_issues"]))

            ctrl = Sim2RealKnobController(bdir, hand_side="left", dry_run=False)
            q_open = rad_to_sdk2_deg(ctrl.q_start20, strict=True).astype(np.float64)
            hand = A3HandTransportBridge(hand_side="left", stream=_MockA3WireStream(q_open, hand_side_code=2))
            arm = TianjiMarvinArmAdapter(
                ip="127.0.0.1",
                hand_side="left",
                confirm_hardware=True,
                robot_factory=lambda: (_MockMarvinRobot(), None),
                kine_factory=lambda idx, _: _MockMarvinKine(idx),
                sleep_fn=lambda _: None,
            )
            with hand, arm:
                with self.assertRaises(ValueError):
                    run_single_screw_live_session(ctrl, hand_transport=hand, arm=arm, sleep_fn=lambda _: None)

    def test_p0_4_jitter_tolerance_gross_fault_staleness_motor_fault_and_zero_dir(self) -> None:
        q0 = np.zeros(20, dtype=np.float64)
        # 1. Sub-mm (-0.25 mm) physical linear homing jitter decodes cleanly!
        s_jitter = _MockA3WireStream(q0, hand_side_code=2, linear_offset_mm=-0.25)
        with A3HandTransportBridge(hand_side="left", stream=s_jitter) as br:
            q_meas, _, _ = br.read_joint_state_sdk2_deg()
            self.assertTrue(np.isfinite(q_meas).all())

        # 2. Gross out-of-range linear fault (-5.0 mm) MUST trigger E-stop and fail closed!
        s_gross = _MockA3WireStream(q0, hand_side_code=2, linear_offset_mm=-5.0)
        with A3HandTransportBridge(hand_side="left", stream=s_gross) as br:
            with self.assertRaises(A3TransportError):
                br.read_joint_state_sdk2_deg()
            self.assertTrue(br.estop_latched)

        # 3. Offline required self motor MUST fail closed & trigger E-stop (at connect AND at post-connect read)!
        s_offline = _MockA3WireStream(q0, hand_side_code=2, self_online_mask=((1 << 18) - 1) ^ (1 << 3))
        br_off = A3HandTransportBridge(hand_side="left", stream=s_offline)
        with self.assertRaises(A3TransportError):
            br_off.connect()
        self.assertTrue(br_off.estop_latched)
        self.assertTrue(s_offline.estop_seen)

        # 4. Active MIT motor fault MUST fail closed & trigger E-stop (at connect AND at post-connect read)!
        s_mit_fault = _MockA3WireStream(q0, hand_side_code=2, mit_fault=0x04)
        br_mit = A3HandTransportBridge(hand_side="left", stream=s_mit_fault)
        with self.assertRaises(A3TransportError):
            br_mit.connect()
        self.assertTrue(br_mit.estop_latched)
        self.assertTrue(s_mit_fault.estop_seen)

        # 5. Stale telemetry watchdog MUST trigger E-stop!
        s_stale = _MockA3WireStream(q0, hand_side_code=2)
        with A3HandTransportBridge(hand_side="left", stream=s_stale, max_telem_stale_s=0.05) as br:
            br.last_telem_monotonic -= 0.50
            with self.assertRaises(A3TransportError):
                br.read_joint_state_sdk2_deg()
            self.assertTrue(br.estop_latched)

        # 6. Zero self_direction in a32_hardware.json overlay MUST fail closed (no ZeroDivisionError)!
        with tempfile.TemporaryDirectory() as td:
            p_cfg = Path(td) / "bad_dir.json"
            p_cfg.write_text(json.dumps({
                "hand_side": "left",
                "calibration_confirmed": True,
                "channels": [{"channel": "self", "index": 0, "limits": [0.0, 20.0], "direction": 0.0, "feedback_direction": 1.0}],
            }))
            with self.assertRaises(A3TransportError):
                load_hardware_channel_overlay(p_cfg)

    def test_p0_5_unset_and_unknown_hand_side_fail_closed(self) -> None:
        q0 = np.zeros(20, dtype=np.float64)
        # Unset (0) MUST fail closed by default
        with self.assertRaises(A3TransportError):
            A3HandTransportBridge(hand_side="left", stream=_MockA3WireStream(q0, hand_side_code=0)).connect()
        # Unset (0) succeeds ONLY with explicit allow_unset_hand_side=True
        with A3HandTransportBridge(hand_side="left", stream=_MockA3WireStream(q0, hand_side_code=0), allow_unset_hand_side=True) as br:
            self.assertEqual(br.firmware["hand_side"], "unset")
        # Unknown (99) ALWAYS fails closed even with allow_unset_hand_side=True
        with self.assertRaises(A3TransportError):
            A3HandTransportBridge(hand_side="left", stream=_MockA3WireStream(q0, hand_side_code=99), allow_unset_hand_side=True).connect()

    def test_p0_6_fk_lift_discretized_glide_and_branch_flip_guard(self) -> None:
        # Start away from screw #0 at lower Z so FK-anchored lift must lift at actual current XY first!
        q_start = (-15.0, -20.0, -105.0, -45.0, 0.0, 0.0, 0.0)
        robot = _MockMarvinRobot(q_init_deg=q_start)
        arm = TianjiMarvinArmAdapter(
            ip="127.0.0.1",
            hand_side="left",
            board_origin_xyz_m=(0.50, 0.0, 0.02),
            board_rpy_deg=(0.0, 0.0, 0.0),
            allow_nonstandard_board_orientation=True,
            nominal_palm_in_knob_xyz_m=(-0.05, 0.0, 0.18),
            nominal_palm_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            max_step_deg=5.0,
            max_vel_deg_s=60.0,
            max_acc_deg_s2=180.0,
            max_glide_step_m=0.025,
            confirm_hardware=True,
            robot_factory=lambda: (robot, None),
            kine_factory=lambda idx, _: _MockMarvinKine(idx),
            sleep_fn=lambda _: None,
        )
        with arm:
            arm.enter_position_mode()
            # Move across a long distance (~160 mm) -> glide MUST discretize into multiple waypoints
            wp_far = build_board_waypoints([(3, 4)])[0]
            rec = arm.move_to_waypoint(wp_far, hand_verified_open=True)
            stage_map = {s["stage"]: s for s in rec["stages"]}
            self.assertGreaterEqual(stage_map["glide"]["waypoints"], 5)
            # Lift waypoint must preserve actual starting XY (NOT hardcoded 0,0)
            lift_xy = stage_map["lift"]["waypoint_details"][-1]["board_palm_xyz_m"][:2]
            T_board_start = se3_inverse(pose_xyz_rpy_to_se3(arm.board_origin_xyz_m, [0.0, 0.0, 0.0])) @ arm.fk_palm_se3_m(q_start)
            np.testing.assert_allclose(lift_xy, T_board_start[:2, 3], atol=1e-4)

            # IK branch-flip guard: target requiring > max_ik_jump_deg MUST raise TianjiSafetyAbortError
            T_far = arm.fk_flange_se3_m(robot.q_deg[0])
            T_far[0, 3] += 0.16  # ~53 deg J1 jump in mock kine > 20 deg cap
            with self.assertRaises(TianjiSafetyAbortError):
                arm.solve_ik_for_flange_se3_m(T_far, robot.q_deg[0], max_jump_deg=20.0)

    def test_p1_2_p1_3_p1_4_p1_5_p1_6_robustness_fixes(self) -> None:
        # P1-3: out-of-bounds orient_rpy_deg and non-positive retract lift_z_m fail closed
        with self.assertRaises(TianjiSafetyAbortError):
            TianjiMarvinArmAdapter(ip="127.0.0.1", hand_side="left", orient_rpy_deg=(0.0, 25.0, 0.0), confirm_hardware=True)

        # P1-5: connect() MUST call release_robot() if read_state() fails
        robot_fail = _MockMarvinRobot(fail_subscribe=True)
        arm_fail = TianjiMarvinArmAdapter(
            ip="127.0.0.1",
            hand_side="left",
            confirm_hardware=True,
            robot_factory=lambda: (robot_fail, None),
            kine_factory=lambda idx, _: _MockMarvinKine(idx),
            sleep_fn=lambda _: None,
        )
        with self.assertRaises(TianjiSafetyAbortError):
            arm_fail.connect()
        self.assertTrue(robot_fail.released)

        # P1-2 & P1-3: failed IK keeps arm LOCKED, bad trajectory rejected before step 0, retract_safe(<=0) rejected
        robot_ok = _MockMarvinRobot()
        arm_ok = TianjiMarvinArmAdapter(
            ip="127.0.0.1",
            hand_side="left",
            max_step_deg=0.05,  # intentionally tiny to test pre-validation before sending step 0
            max_vel_deg_s=100.0,
            max_acc_deg_s2=400.0,
            confirm_hardware=True,
            robot_factory=lambda: (robot_ok, None),
            kine_factory=lambda idx, _: _MockMarvinKine(idx),
            sleep_fn=lambda _: None,
        )
        with arm_ok:
            arm_ok.enter_position_mode()
            arm_ok.lock_for_tightening()
            cmds_before = len(robot_ok.sent_cmds)
            # Failed IK (out of reach) MUST leave arm_ok.is_locked() == True
            T_oob = pose_xyz_rpy_to_se3([2.0, 0.0, 0.2], [0.0, 0.0, 0.0])
            with self.assertRaises(TianjiSafetyAbortError):
                arm_ok.align_palm_pose(T_oob, hand_verified_open=True, lock_after=True)
            self.assertTrue(arm_ok.is_locked())
            self.assertEqual(len(robot_ok.sent_cmds), cmds_before)
            # Trajectory violating max_step_deg MUST fail pre-validation with ZERO frames sent
            T_near = arm_ok.fk_palm_se3_m(robot_ok.q_deg[0])
            T_near[0, 3] += 0.03
            with self.assertRaises(TianjiSafetyAbortError):
                arm_ok.align_palm_pose(T_near, hand_verified_open=True)
            self.assertEqual(len(robot_ok.sent_cmds), cmds_before)
            self.assertTrue(arm_ok.is_locked())
            # retract_safe with lift_z_m <= 0 MUST fail closed
            with self.assertRaises(TianjiSafetyAbortError):
                arm_ok.retract_safe(lift_z_m=0.0, hand_verified_open=True)
            with self.assertRaises(TianjiSafetyAbortError):
                arm_ok.retract_safe(lift_z_m=-0.02, hand_verified_open=True)

        # P1-4: Combined (0x22, stride 6) decodes full <Hhh resultant AND zero_touch() subtracts baseline
        payload_comb = _encode_touch_single_payload(
            0,
            A3_TOUCH_CMD_COMBINED,
            1,
            2,
            [300, 0xFFFF],
            tangential_xy=[(400, 0), (100, 100)],
        )
        parsed = parse_touch_data_payload(payload_comb)
        self.assertIsNotNone(parsed)
        slot_idx, reading = parsed
        self.assertEqual(slot_idx, 0)
        self.assertEqual(reading.mode, TOUCH_MODE_COMBINED)
        self.assertAlmostEqual(float(reading.vals[0, 0]), 500.0, places=5)  # hypot(300, 400, 0) = 500
        self.assertTrue(np.isnan(reading.vals[0, 1]))

        q0 = np.zeros(20, dtype=np.float64)
        s_touch = _MockA3WireStream(q0, hand_side_code=2, emit_touch=True)
        with A3HandTransportBridge(hand_side="left", stream=s_touch) as br:
            # Enqueue fresh in-window FUN 0x04 packets so zero_touch() calibrates from live window samples
            s_touch._enqueue_telem()
            br.zero_touch(window_s=0.05)
            slots_zeroed = br.get_touch_slots()
            # Raw max on slots 0..2 was 600, so after zero_touch() all values <= 600 subtract to 0.0 (NaN preserved)
            self.assertAlmostEqual(float(np.nanmax(slots_zeroed[0].vals)), 0.0, places=6)
            self.assertTrue(np.isnan(slots_zeroed[0].vals[0, 1]))

        # P1-6: load_hardware_channel_overlay fails closed on calibration_confirmed=False unless opted in
        with tempfile.TemporaryDirectory() as td:
            p_unconf = Path(td) / "unconf.json"
            p_unconf.write_text(json.dumps({"hand_side": "left", "calibration_confirmed": False}))
            with self.assertRaises(A3TransportError):
                load_hardware_channel_overlay(p_unconf)
            ov = load_hardware_channel_overlay(p_unconf, allow_unconfirmed_overlay=True)
            self.assertFalse(ov.calibration_confirmed)

        # P2-3: multi-screw CLI rejects invalid --n-screws in --live mode
        from a32_multi_knob.deploy_real_multi_screw import main as multi_main

        with tempfile.TemporaryDirectory() as td:
            bdir_m = _make_synthetic_bundle(Path(td) / "m_cli", hand_side="left", task="multi")
            with self.assertRaises(SystemExit) as cm:
                multi_main([
                    "--bundle", str(bdir_m),
                    "--hand-side", "left",
                    "--obs-modality", MODALITY_NO_TACTILE,
                    "--live", "--confirm-hardware",
                    "--arm-backend", "tianji", "--arm-ip", "127.0.0.1",
                    "--hand-transport", "usb", "--hand-usb", "/dev/ttyACM0",
                    "--n-screws", "25",
                ])
            self.assertIn("n-screws", str(cm.exception))

    def test_p0_r1_post_arm_move_live_telemetry_refresh_and_dead_stream_abort(self) -> None:
        import time

        with tempfile.TemporaryDirectory() as td:
            bdir = _make_synthetic_bundle(Path(td) / "s_p0r1", hand_side="left", task="single")
            ctrl = Sim2RealKnobController(bdir, hand_side="left", dry_run=False)
            ctrl.cfg["hand_position_in_knob_frame_m"] = [-0.05, 0.0, 0.18]
            ctrl.cfg["hand_quaternion_wxyz"] = [1.0, 0.0, 0.0, 0.0]
            q_open = rad_to_sdk2_deg(ctrl.q_start20, strict=True).astype(np.float64)

            # Subtest A: Live-streaming H7 + arm move slower than max_telem_stale_s (0.09s > 0.05s) MUST NOT false E-stop!
            class _LiveStreamingH7(_MockA3WireStream):
                def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
                    # Simulate real H7 streaming 100 Hz telemetry autonomously when host polls after a blocking arm move
                    if not self.rx_queue and timeout_s > 0.0:
                        self._enqueue_telem()
                    return super().read_available(max_bytes, timeout_s)

            class _SlowAlignArm(TianjiMarvinArmAdapter):
                def align_palm_pose(self, *args, **kwargs):
                    time.sleep(0.09)  # intentionally > max_telem_stale_s=0.05s
                    return super().align_palm_pose(*args, **kwargs)

            stream_live = _LiveStreamingH7(q_open, hand_side_code=2)
            hand_live = A3HandTransportBridge(hand_side="left", stream=stream_live, max_telem_stale_s=0.05)
            arm_slow = _SlowAlignArm(
                ip="127.0.0.1",
                hand_side="left",
                board_origin_xyz_m=(0.50, 0.0, 0.02),
                board_rpy_deg=(0.0, 0.0, 0.0),
                allow_nonstandard_board_orientation=True,
                nominal_palm_in_knob_xyz_m=(-0.05, 0.0, 0.18),
                nominal_palm_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                max_step_deg=5.0,
                confirm_hardware=True,
                robot_factory=lambda: (_MockMarvinRobot(), None),
                kine_factory=lambda idx, _: _MockMarvinKine(idx),
                sleep_fn=lambda _: None,
            )
            with hand_live, arm_slow:
                arm_slow.enter_position_mode()
                res = run_single_screw_live_session(
                    ctrl,
                    hand_transport=hand_live,
                    arm=arm_slow,
                    target_screw_xyz_m=(0.50, 0.0, 0.02),
                    seconds=0.20,
                    sleep_fn=lambda _: None,
                )
                self.assertEqual(res["mode"], "live_single_screw")
                self.assertFalse(hand_live.estop_latched)
                self.assertFalse(arm_slow.estop_latched)

            # Subtest B: Truly dead OR frozen-tick H7 stream MUST still trigger stale_hand_telemetry E-stop!
            class _FrozenTickH7(_MockA3WireStream):
                def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
                    if not self.rx_queue and timeout_s > 0.0:
                        # Repeat identical tick_ms (frozen firmware telemetry loop)
                        self.rx_queue.append(
                            pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(self.q_deg, tick_ms=self.tick_ms))
                        )
                    return super().read_available(max_bytes, timeout_s)

            hand_frozen = A3HandTransportBridge(hand_side="left", stream=_FrozenTickH7(q_open, hand_side_code=2), max_telem_stale_s=0.05)
            with hand_frozen:
                time.sleep(0.08)
                with self.assertRaises(A3TransportError):
                    hand_frozen.read_joint_state_sdk2_deg()
                self.assertTrue(hand_frozen.estop_latched)
                self.assertIn("stale_hand_telemetry", hand_frozen.estop_reason)

            # Subtest C: Multi-chunk RX buffer drain (> 40 KB / > 80 frames across 5+ chunks) lands on newest frame in 1 poll()
            stream_buf = _MockA3WireStream(q_open, hand_side_code=2)
            with A3HandTransportBridge(hand_side="left", stream=stream_buf) as br:
                for i in range(90):
                    stream_buf.tick_ms = 1000 + i * 20
                    q_i = q_open.copy()
                    q_i[0] = min(100.0, float(q_open[0]) + 0.1 * i)
                    stream_buf.rx_queue.append(
                        pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q_i, tick_ms=stream_buf.tick_ms))
                    )
                expected_last_tick = stream_buf.tick_ms
                n_frames = br.poll(timeout_s=0.01)
                self.assertEqual(n_frames, 90)
                self.assertEqual(len(stream_buf.rx_queue), 0)
                self.assertIsNotNone(br.latest_telem)
                self.assertEqual(br.latest_telem["tick_ms"], expected_last_tick)

    def test_n1_servo_lag_tolerance_and_following_error_cap(self) -> None:
        # Subtest A: Small realistic servo lag (1.2 deg > max_step_deg=0.8 deg, < max_following_err_deg=4.0 deg) succeeds!
        class _LaggingMarvinRobot(_MockMarvinRobot):
            def __init__(self, *, lag_alpha: float = 0.5, freeze_feedback: bool = False):
                super().__init__()
                self._lag_alpha = float(lag_alpha)
                self._freeze_feedback = bool(freeze_feedback)

            def send_cmd(self) -> bool:
                if self._pending_state is not None:
                    idx, st = self._pending_state
                    self.state[idx] = st
                if self._pending_q is not None:
                    idx, q = self._pending_q
                    if not self._freeze_feedback:
                        cur = np.asarray(self.q_deg[idx], dtype=np.float64)
                        tgt = np.asarray(q, dtype=np.float64)
                        self.q_deg[idx] = (cur + self._lag_alpha * (tgt - cur)).tolist()
                    self.sent_cmds.append(("A" if idx == 0 else "B", list(q)))
                return True

        robot_lag = _LaggingMarvinRobot(lag_alpha=0.35, freeze_feedback=False)
        arm_lag = TianjiMarvinArmAdapter(
            ip="127.0.0.1",
            hand_side="left",
            max_step_deg=0.8,
            max_following_err_deg=4.0,
            max_vel_deg_s=30.0,
            max_acc_deg_s2=100.0,
            confirm_hardware=True,
            robot_factory=lambda: (robot_lag, None),
            kine_factory=lambda idx, _: _MockMarvinKine(idx),
            sleep_fn=lambda _: None,
        )
        with arm_lag:
            arm_lag.enter_position_mode()
            T_tgt = arm_lag.fk_palm_se3_m(robot_lag.q_deg[0])
            T_tgt[0, 3] += 0.03  # 10 deg J1 move in mock kine with 0.35 lag -> ~1.5 deg lag > 0.8 deg max_step_deg
            rec = arm_lag.align_palm_pose(T_tgt, hand_verified_open=True, lock_after=True)
            self.assertGreater(rec["steps"], 10)
            self.assertFalse(arm_lag.estop_latched)

        # Subtest B: Stalled arm whose following error exceeds max_following_err_deg MUST latch E-stop!
        robot_stall = _LaggingMarvinRobot(freeze_feedback=True)
        arm_stall = TianjiMarvinArmAdapter(
            ip="127.0.0.1",
            hand_side="left",
            max_step_deg=1.0,
            max_following_err_deg=2.5,
            max_vel_deg_s=30.0,
            max_acc_deg_s2=100.0,
            confirm_hardware=True,
            robot_factory=lambda: (robot_stall, None),
            kine_factory=lambda idx, _: _MockMarvinKine(idx),
            sleep_fn=lambda _: None,
        )
        with arm_stall:
            arm_stall.enter_position_mode()
            T_tgt2 = arm_stall.fk_palm_se3_m(robot_stall.q_deg[0])
            T_tgt2[0, 3] += 0.03  # 10 deg move while feedback frozen -> exceeds 2.5 deg following error!
            with self.assertRaises(TianjiSafetyAbortError):
                arm_stall.align_palm_pose(T_tgt2, hand_verified_open=True, lock_after=True)
            self.assertTrue(arm_stall.estop_latched)
            self.assertIn("max_following_err_exceeded", arm_stall.estop_reason)


class TestColumnSideMountAndCoordinateConsistency(unittest.TestCase):
    """Regression tests aligning Tianji column side-mount to `robot-sim-platform` & real SDK coordinates."""

    def test_column_side_mount_rig_transforms_and_world_chain(self) -> None:
        # Verify authoritative `rig.json` column, footplate, tabletop & side-mounted shoulder specs
        self.assertEqual(TIANJI_RIG_SUPPORT_COLUMN["size_m"], (0.1, 0.1, 1.5))
        self.assertEqual(TIANJI_RIG_SUPPORT_COLUMN["center_m"], (-0.253, 0.253, 0.75))
        self.assertEqual(TIANJI_RIG_SUPPORT_FOOT["size_m"], (0.4, 0.45, 0.03))
        self.assertEqual(TIANJI_RIG_TABLETOP["top_z_m"], 0.750)
        self.assertAlmostEqual(TIANJI_RIG_ARM_MOUNTS["left"]["xyz_m"][2], 1.23, places=6)
        self.assertAlmostEqual(TIANJI_RIG_ARM_MOUNTS["right"]["xyz_m"][2], 1.23, places=6)

        # Left shoulder sits on -X side of 100mm column at (-0.047, -0.577, 1.23), local +Z -> -X_world, +X -> +Z_world
        T_w_l = get_world_from_arm_base_transform("left")
        np.testing.assert_allclose(T_w_l[:3, 3], [-0.047, -0.577, 1.230], atol=1e-6)
        np.testing.assert_allclose(T_w_l[:3, 2], [-1.0, 0.0, 0.0], atol=1e-6)  # J1 axis horizontal outward left
        np.testing.assert_allclose(T_w_l[:3, 0], [0.0, 0.0, +1.0], atol=1e-6)  # local +X points world UP

        # Right shoulder sits on +X side of 100mm column at (+0.053, -0.577, 1.23), local +Z -> +X_world, +X -> +Z_world
        T_w_r = get_world_from_arm_base_transform("right")
        np.testing.assert_allclose(T_w_r[:3, 3], [+0.053, -0.577, 1.230], atol=1e-6)
        np.testing.assert_allclose(T_w_r[:3, 2], [+1.0, 0.0, 0.0], atol=1e-6)  # J1 axis horizontal outward right
        np.testing.assert_allclose(T_w_r[:3, 0], [0.0, 0.0, +1.0], atol=1e-6)  # local +X points world UP

        # Exact round-trip between world board frame and MARVIN local arm base frame for BOTH sides
        for side in ("left", "right"):
            T_w_arm = get_world_from_arm_base_transform(side)
            xyz_arm, rpy_arm_deg, T_arm_board = compute_board_in_arm_base_from_world(side)
            T_arm_board_rebuilt = pose_xyz_rpy_to_se3(xyz_arm, np.deg2rad(rpy_arm_deg))
            np.testing.assert_allclose(T_arm_board_rebuilt, T_arm_board, atol=1e-10)
            T_w_board_expected = pose_xyz_rpy_to_se3(
                DEFAULT_BOARD_IN_WORLD_XYZ_M[side],
                np.deg2rad(DEFAULT_BOARD_IN_WORLD_RPY_DEG[side]),
            )
            np.testing.assert_allclose(T_w_arm @ T_arm_board, T_w_board_expected, atol=1e-10)

    def test_side_mount_retract_safe_lifts_along_board_normal_not_arm_base_z(self) -> None:
        """Critical real-robot fix: on a column side-mounted arm, retract_safe MUST lift in world +Z, not arm-local +Z!"""

        class _AnchoredMockKine(_MockMarvinKine):
            def __init__(self, arm_index: int, anchor_xyz_mm: Sequence[float]):
                super().__init__(arm_index)
                self._anchor_xyz_mm = np.asarray(anchor_xyz_mm, dtype=np.float64)

        for side in ("left", "right"):
            arm_idx = 0 if side == "left" else 1
            b_xyz, b_rpy = default_board_pose_in_arm_base(side)
            # Place initial mock flange 0.16 m ABOVE the board along world +Z (which is +X in side-mounted arm base!)
            anchor_arm_m = np.asarray(b_xyz, dtype=np.float64) + np.array([0.16, 0.0, 0.0])
            robot = _MockMarvinRobot(q_init_deg=(0.0, 0.0, -90.0, -45.0, 0.0, 0.0, 0.0))
            kine = _AnchoredMockKine(arm_idx, anchor_arm_m * 1000.0)
            arm = TianjiMarvinArmAdapter(
                ip="127.0.0.1",
                hand_side=side,
                board_origin_xyz_m=b_xyz,
                board_rpy_deg=b_rpy,
                max_step_deg=5.0,
                max_vel_deg_s=60.0,
                max_acc_deg_s2=180.0,
                confirm_hardware=True,
                confirm_right_arm_unverified=(side == "right"),
                robot_factory=lambda r=robot: (r, None),
                kine_factory=lambda idx, _, k=kine: k,
                sleep_fn=lambda _: None,
            )
            with arm:
                arm.enter_position_mode()
                T_w_arm = get_world_from_arm_base_transform(side)
                T_palm_before_arm = arm.fk_palm_se3_m(robot.q_deg[arm_idx])
                T_palm_before_world = T_w_arm @ T_palm_before_arm

                arm.retract_safe(lift_z_m=0.045, hand_verified_open=True)
                T_palm_after_arm = arm.fk_palm_se3_m(robot.q_deg[arm_idx])
                T_palm_after_world = T_w_arm @ T_palm_after_arm

                delta_world = T_palm_after_world[:3, 3] - T_palm_before_world[:3, 3]
                # Must lift purely +0.045 m vertically UP in world Z, with 0.0 mm sideways motion in world X/Y!
                np.testing.assert_allclose(delta_world, [0.0, 0.0, +0.045], atol=1e-5)

                # Tabletop floor guard must reject targets below board Z=0 on a side-mounted arm
                T_base_board = pose_xyz_rpy_to_se3(b_xyz, np.deg2rad(b_rpy))
                T_below_table = T_base_board @ pose_xyz_rpy_to_se3([0.0, 0.0, -0.05], [0.0, 0.0, 0.0])
                with self.assertRaises(TianjiSafetyAbortError):
                    arm.workspace_bounds.check_flange_in_board_frame(T_below_table, T_base_board)

    def test_3point_board_calibration_self_consistent_across_side_mount_and_world(self) -> None:
        for side in ("left", "right"):
            # Test both nominal flat tabletop AND tilted/shifted real bench board
            for world_xyz, world_rpy_deg in (
                (DEFAULT_BOARD_IN_WORLD_XYZ_M[side], DEFAULT_BOARD_IN_WORLD_RPY_DEG[side]),
                ((DEFAULT_BOARD_IN_WORLD_XYZ_M[side][0] + 0.015, -0.04, 0.742), (1.8, -1.2, 87.5)),
            ):
                _, _, T_arm_board_gt = compute_board_in_arm_base_from_world(
                    side,
                    board_world_xyz_m=world_xyz,
                    board_world_rpy_deg=world_rpy_deg,
                )
                p00 = (T_arm_board_gt @ np.array([-0.084, -0.124, 0.0, 1.0]))[:3]
                p30 = (T_arm_board_gt @ np.array([+0.084, -0.124, 0.0, 1.0]))[:3]
                p04 = (T_arm_board_gt @ np.array([-0.084, +0.124, 0.0, 1.0]))[:3]
                xyz_cal, rpy_cal_deg, T_cal = calibrate_board_from_3_points(p00, p30, p04)
                np.testing.assert_allclose(T_cal, T_arm_board_gt, atol=1e-12)
                np.testing.assert_allclose(pose_xyz_rpy_to_se3(xyz_cal, np.deg2rad(rpy_cal_deg)), T_arm_board_gt, atol=1e-12)
                self.assertLess(rotation_error_deg(T_cal[:3, :3], T_arm_board_gt[:3, :3]), 1e-10)

        # Preflight CLI with default side-mount arguments reports column side-mount config and passes
        with tempfile.TemporaryDirectory() as td:
            bdir = _make_synthetic_bundle(Path(td) / "preflight_side", hand_side="left", task="single")
            rep = run_preflight_checks(bdir, hand_side="left", task="single_screw", run_dry_run=False)
            self.assertTrue(rep["preflight_passed"])
            self.assertEqual(rep["mount_configuration"], "robot_sim_platform_column_side_mount")
            self.assertAlmostEqual(rep["arm_mount_on_base_stl"]["xyz_m"][2], 1.23, places=6)

    def test_mujoco_column_side_mount_scene_geometry_and_zero_collision(self) -> None:
        from a32_knob_sim2real.tianji_sim_scene import DEFAULT_TIANJI_ASSET_ROOT, build_tianji_a32_scene

        if not (DEFAULT_TIANJI_ASSET_ROOT / "manifest.json").is_file():
            self.skipTest("Staged Tianji M6-S assets not present in this environment")
        import mujoco

        with tempfile.TemporaryDirectory() as td:
            for side in ("left", "right"):
                q_start = np.clip(np.full(20, 0.20, dtype=np.float64), SDK2_SAFE_LOWER_RAD_20 + 0.02, SDK2_SAFE_UPPER_RAD_20 - 0.02)
                q_start[[5, 9, 13, 17]] = 0.0
                meta = build_tianji_a32_scene(
                    Path(td) / f"scene_{side}",
                    hand_side=side,
                    mode="single",
                    nominal_palm_in_knob_xyz_m=[-0.084348, 0.011407 if side == "left" else -0.011413, 0.175604],
                    nominal_palm_quat_wxyz=[0.620847, -0.064998 if side == "left" else 0.065004, 0.779999, 0.043887 if side == "left" else -0.043871],
                    start_qpos_rad_20=q_start,
                )
                self.assertEqual(meta["mount_configuration"], "robot_sim_platform_column_side_mount")
                ik = meta["ik_verification"]
                self.assertLess(ik["max_pos_err_mm"], 0.1)
                self.assertLess(ik["max_rot_err_deg"], 0.05)
                self.assertGreaterEqual(ik["min_joint_margin_deg"], 15.0)
                self.assertGreaterEqual(ik["min_j67_coupling_margin_deg"], 15.0)
                self.assertEqual(ik["max_deep_penetrations_at_start"], 0)

                m = mujoco.MjModel.from_xml_path(meta["scene_xml"])
                d = mujoco.MjData(m)
                mujoco.mj_forward(m, d)
                # Confirm collidable column, footplate, and tabletop exist
                for gname in ("tsensei_support_column_col", "tsensei_support_foot_col", "workbench_top_col"):
                    gid = m.geom(gname).id
                    self.assertGreater(int(m.geom_contype[gid]), 0)
                # Confirm arm shoulder base link sits at exact z = 1.23 m on column side face!
                base_bid = m.body(f"{side}_base_link").id
                expected_pos = [-0.047, -0.577, 1.230] if side == "left" else [+0.053, -0.577, 1.230]
                np.testing.assert_allclose(d.xpos[base_bid], expected_pos, atol=1e-5)

    def test_blind_p0_1_calibrate_board_from_3_points_rejects_inverted_collinear_and_bad_edges(self) -> None:
        """P0-1: swapped (p00, p04, p30), collinear, too-close, non-orthogonal, or wrong-scale corners MUST raise ValueError."""
        for side in ("left", "right"):
            _, _, T_gt = compute_board_in_arm_base_from_world(side)
            p00 = (T_gt @ np.array([-0.084, -0.124, 0.0, 1.0]))[:3]
            p30 = (T_gt @ np.array([+0.084, -0.124, 0.0, 1.0]))[:3]
            p04 = (T_gt @ np.array([-0.084, +0.124, 0.0, 1.0]))[:3]

            # Valid corner order with explicit hand_side passes cleanly
            _, _, T_ok = calibrate_board_from_3_points(p00, p30, p04, hand_side=side)
            np.testing.assert_allclose(T_ok, T_gt, atol=1e-12)

            # Swapped (p00, p04, p30) produces downward world normal [0, 0, -1] -> MUST raise ValueError!
            with self.assertRaises(ValueError) as cm_swap:
                calibrate_board_from_3_points(p00, p04, p30, hand_side=side)
            self.assertIn("normal", str(cm_swap.exception).lower())

            # Swapped square corners (identical edge lengths!) still MUST raise ValueError due to downward normal!
            p30_sq = (T_gt @ np.array([+0.10, -0.10, 0.0, 1.0]))[:3]
            p04_sq = (T_gt @ np.array([-0.10, +0.10, 0.0, 1.0]))[:3]
            p00_sq = (T_gt @ np.array([-0.10, -0.10, 0.0, 1.0]))[:3]
            with self.assertRaises(ValueError):
                calibrate_board_from_3_points(
                    p00_sq,
                    p04_sq,
                    p30_sq,
                    c00_board_xy_m=(-0.10, -0.10),
                    c30_board_xy_m=(+0.10, -0.10),
                    c04_board_xy_m=(-0.10, +0.10),
                    hand_side=side,
                )

            # Collinear points -> MUST raise ValueError
            p_collinear = p00 + 1.5 * (p30 - p00)
            with self.assertRaises(ValueError):
                calibrate_board_from_3_points(p00, p30, p_collinear, hand_side=side)

            # Coincident / too-close points -> MUST raise ValueError
            with self.assertRaises(ValueError):
                calibrate_board_from_3_points(p00, p00 + np.array([0.0, 0.002, 0.0]), p04, hand_side=side)

            # Strongly non-orthogonal corner (|dot| >= 0.25) -> MUST raise ValueError
            p04_skewed = p00 + 0.15 * (p30 - p00) / np.linalg.norm(p30 - p00) + 0.20 * (p04 - p00) / np.linalg.norm(p04 - p00)
            with self.assertRaises(ValueError):
                calibrate_board_from_3_points(p00, p30, p04_skewed, hand_side=side)

            # Wrong edge length (>25% mismatch) -> MUST raise ValueError
            p30_wrong_scale = p00 + 0.5 * (p30 - p00)
            with self.assertRaises(ValueError):
                calibrate_board_from_3_points(p00, p30_wrong_scale, p04, hand_side=side)

        # Custom expected_up_in_arm_base supports non-side-mount rigs explicitly
        p00_u = np.array([0.416, -0.124, 0.02])
        p30_u = np.array([0.584, -0.124, 0.02])
        p04_u = np.array([0.416, +0.124, 0.02])
        xyz_u, rpy_u, T_u = calibrate_board_from_3_points(p00_u, p30_u, p04_u, expected_up_in_arm_base=(0.0, 0.0, 1.0))
        np.testing.assert_allclose(xyz_u, [0.50, 0.0, 0.02], atol=1e-12)
        np.testing.assert_allclose(T_u[:3, 2], [0.0, 0.0, 1.0], atol=1e-12)

    def test_blind_p0_2_omitted_board_rpy_preserves_side_mount_default_and_upward_retract(self) -> None:
        """P0-2: passing ONLY board_origin_xyz_m without board_rpy_deg MUST keep side-mount default RPY and lift in world +Z."""

        class _AnchoredMockKine(_MockMarvinKine):
            def __init__(self, arm_index: int, anchor_xyz_mm: Sequence[float]):
                super().__init__(arm_index)
                self._anchor_xyz_mm = np.asarray(anchor_xyz_mm, dtype=np.float64)

        for side in ("left", "right"):
            arm_idx = 0 if side == "left" else 1
            def_xyz, def_rpy = default_board_pose_in_arm_base(side)
            shifted_origin = (def_xyz[0] + 0.01, def_xyz[1] - 0.01, def_xyz[2] + 0.005)
            anchor_arm_m = np.asarray(shifted_origin, dtype=np.float64) + np.array([0.18, 0.0, 0.0])
            robot = _MockMarvinRobot(q_init_deg=(0.0, 0.0, -90.0, -45.0, 0.0, 0.0, 0.0))
            kine = _AnchoredMockKine(arm_idx, anchor_arm_m * 1000.0)

            # Omit board_rpy_deg -> MUST inherit column side-mount def_rpy (NOT (0, 0, 0)!)
            arm = TianjiMarvinArmAdapter(
                ip="127.0.0.1",
                hand_side=side,
                board_origin_xyz_m=shifted_origin,
                max_step_deg=5.0,
                max_vel_deg_s=60.0,
                max_acc_deg_s2=180.0,
                confirm_hardware=True,
                confirm_right_arm_unverified=(side == "right"),
                robot_factory=lambda r=robot: (r, None),
                kine_factory=lambda idx, _, k=kine: k,
                sleep_fn=lambda _: None,
            )
            np.testing.assert_allclose(arm.board_rpy_deg, def_rpy, atol=1e-6)
            with arm:
                arm.enter_position_mode()
                T_w_arm = get_world_from_arm_base_transform(side)
                p_before_w = (T_w_arm @ arm.fk_palm_se3_m(robot.q_deg[arm_idx]))[:3, 3]
                arm.retract_safe(lift_z_m=0.045, hand_verified_open=True)
                p_after_w = (T_w_arm @ arm.fk_palm_se3_m(robot.q_deg[arm_idx]))[:3, 3]
                np.testing.assert_allclose(p_after_w - p_before_w, [0.0, 0.0, +0.045], atol=1e-5)

            # Passing upright (0, 0, 0) without allow_nonstandard_board_orientation=True MUST fail closed!
            with self.assertRaises(TianjiSafetyAbortError):
                TianjiMarvinArmAdapter(
                    ip="127.0.0.1",
                    hand_side=side,
                    board_origin_xyz_m=shifted_origin,
                    board_rpy_deg=(0.0, 0.0, 0.0),
                    confirm_hardware=True,
                    confirm_right_arm_unverified=(side == "right"),
                )

            # Preflight CLI with ONLY board_origin_xyz_m also preserves side-mount def_rpy & upward world normal
            with tempfile.TemporaryDirectory() as td:
                bdir = _make_synthetic_bundle(Path(td) / f"pf_{side}", hand_side=side, task="single")
                rep = run_preflight_checks(
                    bdir,
                    hand_side=side,
                    task="single_screw",
                    board_origin_xyz_m=shifted_origin,
                    run_dry_run=False,
                )
                self.assertTrue(rep["preflight_passed"])
                np.testing.assert_allclose(rep["board_in_arm_base"]["rpy_deg"], def_rpy, atol=1e-6)
                np.testing.assert_allclose(rep["board_in_arm_base"]["board_normal_world"], [0.0, 0.0, 1.0], atol=1e-5)

                # Explicit bad board_rpy_deg=(0, 0, 0) in preflight MUST block!
                rep_bad = run_preflight_checks(
                    bdir,
                    hand_side=side,
                    task="single_screw",
                    board_origin_xyz_m=shifted_origin,
                    board_rpy_deg=(0.0, 0.0, 0.0),
                    run_dry_run=False,
                )
                self.assertFalse(rep_bad["preflight_passed"])

    def test_blind_p1_1_flange_floor_guard_default_140mm_blocks_100mm_plunge(self) -> None:
        """P1-1: default min_board_flange_z_m == 0.140 m protects hand height and rejects z_board=0.10 m."""
        wb = TianjiWorkspaceBounds()
        self.assertAlmostEqual(float(wb.min_board_flange_z_m), 0.140, places=6)

        for side in ("left", "right"):
            b_xyz, b_rpy = default_board_pose_in_arm_base(side)
            T_base_board = pose_xyz_rpy_to_se3(b_xyz, np.deg2rad(b_rpy))

            # Nominal screwing flange height (~0.1796 m) passes cleanly
            T_flange_ok = T_base_board @ pose_xyz_rpy_to_se3([0.0, 0.0, 0.1796], [0.0, 0.0, 0.0])
            wb.check_flange_in_board_frame(T_flange_ok, T_base_board)

            # Flange plunge to z_board = 0.10 m (100 mm < 140 mm) MUST raise TianjiSafetyAbortError!
            T_flange_crash = T_base_board @ pose_xyz_rpy_to_se3([0.0, 0.0, 0.100], [0.0, 0.0, 0.0])
            with self.assertRaises(TianjiSafetyAbortError):
                wb.check_flange_in_board_frame(T_flange_crash, T_base_board)

    def test_blind_p1_2_trajectory_fk_guard_blocks_quintic_and_align_table_crash_or_reach(self) -> None:
        """P1-2: move_joints_quintic_deg & intermediate align_palm_pose trajectories MUST be FK-validated before step 0."""
        # Subtest A: move_joints_quintic_deg driving flange below board Z=0.140 m or beyond spherical reach is blocked
        b_xyz, b_rpy = default_board_pose_in_arm_base("left")
        # Start safely at z_board = +0.180 m (flange at b_xyz + [0.180, 0, 0])
        anchor_m = np.asarray(b_xyz, dtype=np.float64) + np.array([0.180, 0.0, 0.0])

        class _AnchoredMockKine(_MockMarvinKine):
            def __init__(self, arm_index: int, anchor_xyz_mm: Sequence[float]):
                super().__init__(arm_index)
                self._anchor_xyz_mm = np.asarray(anchor_xyz_mm, dtype=np.float64)

        robot = _MockMarvinRobot(q_init_deg=(0.0, 0.0, -90.0, -45.0, 0.0, 0.0, 0.0))
        kine = _AnchoredMockKine(0, anchor_m * 1000.0)
        arm = TianjiMarvinArmAdapter(
            ip="127.0.0.1",
            hand_side="left",
            board_origin_xyz_m=b_xyz,
            board_rpy_deg=b_rpy,
            max_step_deg=5.0,
            max_vel_deg_s=60.0,
            max_acc_deg_s2=180.0,
            confirm_hardware=True,
            robot_factory=lambda: (robot, None),
            kine_factory=lambda idx, _: kine,
            sleep_fn=lambda _: None,
        )
        with arm:
            arm.enter_position_mode()
            cmds_before = len(robot.sent_cmds)
            # 1. Plunge -90 mm along arm-base X (= -90 mm board Z -> z_board = 0.090 m < 0.140 m) via J1=-30 deg
            with self.assertRaises(TianjiSafetyAbortError):
                arm.move_joints_quintic_deg([-30.0, 0.0, -90.0, -45.0, 0.0, 0.0, 0.0])
            self.assertEqual(len(robot.sent_cmds), cmds_before)  # ZERO commands sent!

            # 2. Exceed spherical reach (> 0.696 m) via J2=+80 deg (+240 mm in arm-base Y -> r ~ 0.85 m)
            with self.assertRaises(TianjiSafetyAbortError):
                arm.move_joints_quintic_deg([0.0, +80.0, -90.0, -45.0, 0.0, 0.0, 0.0])
            self.assertEqual(len(robot.sent_cmds), cmds_before)  # ZERO commands sent!

            # 3. Safe move staying above 0.140 m & within 0.696 m succeeds cleanly
            rec_ok = arm.move_joints_quintic_deg([+5.0, 0.0, -90.0, -45.0, 0.0, 0.0, 0.0])
            self.assertGreater(rec_ok["steps"], 0)
            self.assertGreater(len(robot.sent_cmds), cmds_before)

        # Subtest B: align_palm_pose whose endpoints are safe (>0.140 m) but intermediate quintic trajectory dips below 0.140 m!
        class _DippingMidpointKine(_AnchoredMockKine):
            def fk(self, joints: list[float]) -> list[list[float]]:
                T_mm = np.asarray(super().fk(joints), dtype=np.float64)
                # Inject a smooth parabolic downward dip in arm-base X (= board Z) at J2 midpoint (~5 deg)
                q2 = float(joints[1])
                if 2.0 < q2 < 8.0:
                    T_mm[0, 3] -= 80.0  # dips z_board from 180 mm down to 100 mm < 140 mm!
                return T_mm.tolist()

        robot2 = _MockMarvinRobot(q_init_deg=(0.0, 0.0, -90.0, -45.0, 0.0, 0.0, 0.0))
        kine2 = _DippingMidpointKine(0, anchor_m * 1000.0)
        arm2 = TianjiMarvinArmAdapter(
            ip="127.0.0.1",
            hand_side="left",
            board_origin_xyz_m=b_xyz,
            board_rpy_deg=b_rpy,
            max_step_deg=5.0,
            max_vel_deg_s=60.0,
            max_acc_deg_s2=180.0,
            confirm_hardware=True,
            robot_factory=lambda: (robot2, None),
            kine_factory=lambda idx, _: kine2,
            sleep_fn=lambda _: None,
        )
        with arm2:
            arm2.enter_position_mode()
            arm2.lock_for_tightening()
            cmds_before2 = len(robot2.sent_cmds)
            # Goal at J2=+10 deg (+30 mm in Y): endpoint FK is safe (z_board=180 mm), midpoint dips to 100 mm -> MUST abort!
            T_palm_goal = arm2.fk_palm_se3_m([0.0, 10.0, -90.0, -45.0, 0.0, 0.0, 0.0])
            with self.assertRaises(TianjiSafetyAbortError):
                arm2.align_palm_pose(T_palm_goal, hand_verified_open=True, lock_after=True)
            self.assertEqual(len(robot2.sent_cmds), cmds_before2)  # ZERO commands sent!
            self.assertTrue(arm2.is_locked())  # Arm remained locked!


if __name__ == "__main__":
    unittest.main()

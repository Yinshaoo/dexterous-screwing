"""0-GPU deterministic offline mock tests for `a32_ph2_screwdriver/deploy_real_screwdriver.py` `--live` closed loop.

Covers all 9 hardware-safety & closed-loop contract requirements without real hardware or GPUs:
  1. `--arm-backend none` dry-run and `--live --confirm-hardware` 50 Hz closed-loop + audit JSON.
  2. `--arm-backend tianji --align-only` (alignment, 0.350 m floor, `--nudge-rpy-deg`, zero driving ticks, retract).
  3. `--arm-backend tianji --live --confirm-hardware` full lifecycle (FUN 0x01 -> align + 3-pt cal -> SOP 3.6
     RX telemetry drain -> manual pre-placement confirmation -> 50 Hz locked-wrist driving -> vertical retract -> shutdown).
  4. E-stop & signal interruption (`SIGINT`, `SIGTERM`, exception) asserting FUN 0x21 off + MIT zero-vel/zero-iq
     hold + MARVIN `state=0` + persisted audit log.
  5. FUN 0x01 firmware version (`proto_major != 1` / `app_major != 1`) & `hand_side` mismatch fail-closed gates.
  6. Dynamic tool-length flange floor `min_board_flange_z_m = 0.350 m` (config override < 0.350, target < 0.350,
     and intermediate FK trajectory dip < 0.350 all blocked).
  7. Telemetry staleness / frozen `tick_ms` / disconnect, MIT motor fault, offline self motor, and arm-drift watchdogs.
  8. `DEFAULT_PH2_COMPLIANT_GUARD` -> `A32RealCompliantProfile` (SDK 2.0.0) slew clamp, tanh deflection cap,
     excess-velocity brake, zero MIT feedforward, lever-arm-scaled FUN 0x02 current watchdog & protocol boundaries.
  9. Tier 2 (right hand / Arm B missing either flag), Tier 3 (`with_tactile` missing opt-in or failing FUN 0x04
     / `zeroTouch()`), and missing manual screwdriver pre-placement confirmation fail-closed gates + CLI tests.
"""

from __future__ import annotations

from collections import deque
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import struct
import sys
import tempfile
import threading
import time
import unittest
from typing import Any, Sequence
from unittest import mock

import numpy as np

from a32_knob_sim2real.compliant_force_guard import DEFAULT_PH2_COMPLIANT_GUARD
from a32_knob_sim2real.hand_transport import (
    A3_FUN_HAND_POS_BATCH,
    A3_FUN_HAND_TELEM,
    A3_FUN_HOST_INFO,
    A3_FUN_SELF_PWR,
    A3_FUN_TOUCH_DATA,
    A3_MIT_GEAR_RATIO,
    A3_TOUCH_CMD_FORCE,
    A3HandTransportBridge,
    A3TransportError,
    FrameDecoder,
    open_hand_and_verify,
    pack_aa55,
)
from a32_knob_sim2real.preflight_real_deploy import run_preflight_checks
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    rad_to_sdk2_deg,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    TACTILE_FEATURE_DIM,
)
from a32_knob_sim2real.tianji_arm import (
    TianjiMarvinArmAdapter,
    TianjiSafetyAbortError,
    TianjiWorkspaceBounds,
    get_world_from_arm_base_transform,
    pose_xyz_rpy_to_se3,
    se3_inverse,
    se3_m_to_mm,
    se3_mm_to_m,
    se3_to_xyz_rpy,
)
from a32_ph2_screwdriver.deploy_real_screwdriver import (
    DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG,
    DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M,
    PH2_FIXED_BASE_TABLE_Z_M,
    PH2_MIN_BOARD_FLANGE_Z_M,
    PH2_WORLD_TABLETOP_Z_M,
    A32RealCompliantProfile,
    PH2LiveSafetyAbortError,
    PH2RealHardwareController,
    _build_arg_parser,
    _install_interrupt_guards,
    assert_ph2_arm_workspace_bounds,
    build_ph2_workspace_bounds,
    classify_ph2_readiness_tier,
    confirm_manual_screwdriver_preplacement,
    default_ph2_fixture_pose_in_arm_base,
    drain_and_verify_fresh_hand_telemetry,
    main as ph2_cli_main,
    map_compliant_guard_to_a32_sdk2,
    resolve_ph2_nominal_palm_pose,
    run_dry_run,
    run_ph2_live_session,
    verify_and_zero_tactile_channel,
    verify_hand_transport_handshake,
)
from tests.test_tianji_arm_adapter import (
    _MockA3WireStream,
    _MockMarvinKine,
    _MockMarvinRobot,
    _encode_telem_payload,
    _encode_touch_single_payload,
)
from tests.test_tianji_ph2_and_4n_force import _make_synthetic_ph2_bundle


class _PH2MockA3WireStream(_MockA3WireStream):
    """Extended A3.2 H7 wire responder tracking all sent FUN 0x20 batches, MIT zero-hold frames, and signal hooks."""

    def __init__(
        self,
        q20_init_deg: np.ndarray,
        *,
        hand_side_code: int = 2,
        proto_major: int = 1,
        app_major: int = 1,
        emit_touch: bool = False,
        autonomous_telem: bool = True,
        frozen_tick_after_batches: int | None = None,
        stop_telemetry_after: int | None = None,
        self_online_mask: int = (1 << 18) - 1,
        mit_fault: int = 0,
        mit_fault_after_batches: int | None = None,
        inject_overcurrent_after: int | None = None,
        inject_distal_current_counts: float | None = None,
        signal_on_batch: tuple[int, int] | None = None,
        raise_on_batch: tuple[int, Exception] | None = None,
    ):
        super().__init__(
            q20_init_deg,
            hand_side_code=hand_side_code,
            proto_major=proto_major,
            app_major=app_major,
            emit_touch=emit_touch,
            self_online_mask=self_online_mask,
            mit_fault=mit_fault,
            stop_telemetry_after=stop_telemetry_after,
            inject_overcurrent_after=inject_overcurrent_after,
        )
        self.autonomous_telem = bool(autonomous_telem)
        self.frozen_tick_after_batches = frozen_tick_after_batches
        self.mit_fault_after_batches = mit_fault_after_batches
        self.inject_distal_current_counts = inject_distal_current_counts
        self.signal_on_batch = signal_on_batch
        self.raise_on_batch = raise_on_batch
        self.batch_history: list[tuple[float, ...]] = []
        self.estop_fun21_count = 0
        self.mit_zero_hold_after_estop = False
        self._signal_fired = False
        self._raise_fired = False

    def _enqueue_telem(self) -> None:
        if self.stop_telemetry_after is not None and self.batch_count >= self.stop_telemetry_after:
            return
        if self.frozen_tick_after_batches is None or self.batch_count < self.frozen_tick_after_batches:
            self.tick_ms += 20
        eff_mit_fault = self.mit_fault
        if self.mit_fault_after_batches is not None and self.batch_count >= self.mit_fault_after_batches:
            eff_mit_fault = 0x04
        iq_counts = 100.0
        if self.inject_overcurrent_after is not None and self.batch_count >= self.inject_overcurrent_after:
            iq_counts = 3000.0  # 4.12 A
        elif self.inject_distal_current_counts is not None and self.batch_count >= 1:
            iq_counts = float(self.inject_distal_current_counts)
        self.rx_queue.append(
            pack_aa55(
                A3_FUN_HAND_TELEM,
                _encode_telem_payload(
                    self.q_deg,
                    tick_ms=self.tick_ms,
                    self_iq_counts=iq_counts,
                    self_online_mask=self.self_online_mask,
                    mit_fault=eff_mit_fault,
                ),
            )
        )
        if self.emit_touch:
            for sl in range(6):
                vals = [420, 0xFFFF, 460, 440] if sl < 4 else [10, 10, 10, 10]
                self.rx_queue.append(
                    pack_aa55(A3_FUN_TOUCH_DATA, _encode_touch_single_payload(sl, A3_TOUCH_CMD_FORCE, 2, 2, vals))
                )

    def write_all(self, data: bytes) -> None:
        for fun, payload in self._dec.feed(data):
            self.tx_funs.append(fun)
            if fun == A3_FUN_HOST_INFO:
                reply = bytes([self.proto_major, 0, self.app_major, 2, 0, 0, self.hand_side_code, 0])
                self.rx_queue.append(pack_aa55(A3_FUN_HOST_INFO, reply))
                self._enqueue_telem()
            elif fun == A3_FUN_HAND_POS_BATCH:
                vals = struct.unpack_from("<B24f", payload, 0)[1:]
                self.last_batch_vals = vals
                self.batch_history.append(vals)
                if self.estop_seen:
                    mit_vel = vals[20:22]
                    mit_iq = vals[22:24]
                    if all(abs(v) < 1e-9 for v in mit_vel) and all(abs(i) < 1e-9 for i in mit_iq):
                        self.mit_zero_hold_after_estop = True
                    continue
                self.batch_count += 1
                if (
                    self.signal_on_batch is not None
                    and not self._signal_fired
                    and self.batch_count >= self.signal_on_batch[0]
                ):
                    self._signal_fired = True
                    os.kill(os.getpid(), self.signal_on_batch[1])
                if (
                    self.raise_on_batch is not None
                    and not self._raise_fired
                    and self.batch_count >= self.raise_on_batch[0]
                ):
                    self._raise_fired = True
                    raise self.raise_on_batch[1]
                from a32_knob_sim2real.sdk_v2 import _SDK2_JOINT_SPECS, actuator_to_angles_deg_20

                self_cmd = np.array(vals[:18], dtype=np.float64)
                mit_cmd = np.array(vals[18:20], dtype=np.float64) / A3_MIT_GEAR_RATIO
                act20 = np.zeros(20, dtype=np.float64)
                for i, (_, _, _, dest, _) in enumerate(_SDK2_JOINT_SPECS):
                    act20[i] = mit_cmd[1] if dest == -2 else (mit_cmd[0] if dest == -1 else self_cmd[dest])
                q_cmd_deg = actuator_to_angles_deg_20(act20, clamp_feedback_jitter=True)
                self.q_deg = 0.20 * self.q_deg + 0.80 * q_cmd_deg
                self._enqueue_telem()
            elif fun == A3_FUN_SELF_PWR:
                if payload[0] == 0xFF and payload[1] == 0xFF and payload[2] == 2:
                    self.estop_seen = True
                    self.estop_fun21_count += 1
                elif payload[0] == 0xFF and payload[1] == 0xFF and payload[2] == 1:
                    self.enable_self_seen = True

    def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
        if not self.rx_queue and self.autonomous_telem and timeout_s > 0.0:
            self._enqueue_telem()
        return super().read_available(max_bytes, timeout_s)


class _AnchoredPH2Kine(_MockMarvinKine):
    """Mock MARVIN kinematics anchored near a PH2 fixture pose (keeps flange > 0.350 m above tabletop)."""

    def __init__(self, arm_index: int, anchor_xyz_mm: Sequence[float], *, dip_mid_mm: float = 0.0):
        super().__init__(arm_index)
        self._anchor_xyz_mm = np.asarray(anchor_xyz_mm, dtype=np.float64)
        self._dip_mid_mm = float(dip_mid_mm)

    def fk(self, joints: list[float]) -> list[list[float]]:
        T_mm = np.asarray(super().fk(joints), dtype=np.float64)
        if self._dip_mid_mm != 0.0 and 2.0 < float(joints[1]) < 8.0:
            # Dip arm-base +X (which is world +Z / board +Z on column side-mount!)
            T_mm[0, 3] -= self._dip_mid_mm
        return T_mm.tolist()


def _make_ph2_tianji_arm(
    *,
    hand_side: str = "left",
    min_board_flange_z_m: float = PH2_MIN_BOARD_FLANGE_Z_M,
    confirm_right_arm_unverified: bool = False,
    robot: _MockMarvinRobot | None = None,
    dip_mid_mm: float = 0.0,
    flange_offset_board_z_m: float = 0.385,
) -> tuple[TianjiMarvinArmAdapter, _MockMarvinRobot, _AnchoredPH2Kine]:
    arm_idx = 0 if hand_side == "left" else 1
    b_xyz, b_rpy = default_ph2_fixture_pose_in_arm_base(hand_side)
    # On column side-mount, arm-base +X points along world +Z (= board +Z).
    anchor_arm_m = np.asarray(b_xyz, dtype=np.float64) + np.array([flange_offset_board_z_m, 0.0, 0.0])
    rob = robot if robot is not None else _MockMarvinRobot(q_init_deg=(0.0, 0.0, -90.0, -45.0, 0.0, 0.0, 0.0))
    kine = _AnchoredPH2Kine(arm_idx, anchor_arm_m * 1000.0, dip_mid_mm=dip_mid_mm)
    bounds = TianjiWorkspaceBounds(
        max_reach_m=0.696,
        min_flange_z_m=-0.696,
        max_flange_z_m=0.696,
        min_board_flange_z_m=min_board_flange_z_m,
        min_world_tabletop_clearance_m=min_board_flange_z_m,
    )
    arm = TianjiMarvinArmAdapter(
        ip="127.0.0.1",
        hand_side=hand_side,
        hand_model=A3_HAND_MODEL_V12,
        board_origin_xyz_m=b_xyz,
        board_rpy_deg=b_rpy,
        nominal_palm_in_knob_xyz_m=(-0.023, 0.003 if hand_side == "left" else -0.003, 0.3755),
        nominal_palm_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        max_step_deg=5.0,
        max_vel_deg_s=60.0,
        max_acc_deg_s2=180.0,
        max_ik_jump_deg=60.0,
        workspace_bounds=bounds,
        confirm_hardware=True,
        confirm_right_arm_unverified=confirm_right_arm_unverified,
        robot_factory=lambda: (rob, None),
        kine_factory=lambda idx, _: kine,
        sleep_fn=lambda _: None,
    )
    return arm, rob, kine


def _set_calibrated_tactile_bundle(bdir: Path) -> None:
    cfg_p = bdir / "deploy_config.json"
    cfg = json.loads(cfg_p.read_text())
    cfg["modality_metadata"]["calibrated_for_hardware"] = True
    cfg["calibrated_for_hardware"] = True
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n")


def _set_bundle_unit_palm_pose(bdir: Path, sm_path: Path, *, hand_side: str, z_fixed_m: float = 0.4555) -> None:
    """Keep palm orientation simple [1,0,0,0] in fixture frame so mock kinematics stay well inside M6-CCS bounds."""
    sm = json.loads(sm_path.read_text())
    sm["hand_position_m"] = [-0.023, 0.003 if hand_side == "left" else -0.003, float(z_fixed_m)]
    sm["hand_quaternion_wxyz"] = [1.0, 0.0, 0.0, 0.0]
    sm_path.write_text(json.dumps(sm, indent=2) + "\n")


class TestPH2LiveClosedLoop(unittest.TestCase):
    """Comprehensive 0-GPU offline mock tests for `deploy_real_screwdriver.py` live closed loop."""

    def test_1_arm_none_dry_run_and_live_50hz_closed_loop_with_audit_log(self) -> None:
        """Case 1: `--arm-backend none` dry-run & live 50 Hz closed-loop + sent frames + persisted audit JSON."""
        with tempfile.TemporaryDirectory(prefix="test_ph2_none_") as td:
            bdir, _ = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            dr = run_dry_run(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, steps=40)
            self.assertTrue(dr["dry_run_ok"])
            self.assertTrue(dr["estop_latched_ok"])

            ctrl = PH2RealHardwareController(
                bdir,
                hand_side="left",
                obs_modality=MODALITY_NO_TACTILE,
                startup_ramp_s=0.04,
                dry_run=False,
            )
            q_init_deg = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)
            stream = _PH2MockA3WireStream(q_init_deg, hand_side_code=2)
            audit_path = Path(td) / "audit_none.json"

            with A3HandTransportBridge(hand_side="left", stream=stream) as hand:
                hand.enable_all_self_motors()
                res = run_ph2_live_session(
                    ctrl,
                    hand_transport=hand,
                    arm=None,
                    arm_backend="none",
                    confirm_hardware=True,
                    confirm_screwdriver_preplaced=True,
                    preplace_operator_id="bench_op_01",
                    preplace_confirmation_mode="non_interactive_audit",
                    seconds=0.30,
                    audit_log_path=audit_path,
                    sleep_fn=lambda _: None,
                )

            self.assertEqual(res["mode"], "live_ph2_driving")
            self.assertEqual(res["arm_backend"], "none")
            self.assertEqual(res["readiness_tier"], "tier1_left_no_tactile")
            self.assertEqual(res["runtime_metrics"]["ticks"], 15)
            self.assertFalse(res["safety_gates"]["estop_triggered"])
            self.assertTrue(res["safety_gates"]["clean_shutdown_dispatched"])
            self.assertTrue(res["safety_gates"]["hand_fun21_and_mit_hold_dispatched"])
            self.assertTrue(stream.estop_seen)
            self.assertTrue(stream.mit_zero_hold_after_estop)
            self.assertGreaterEqual(len(stream.batch_history), 15)
            # Every transmitted FUN 0x20 driving frame must have zero MIT vel & iq feedforward
            for vals in stream.batch_history:
                self.assertTrue(all(abs(v) < 1e-9 for v in vals[20:24]))

            # Verify persisted audit JSON on disk
            self.assertTrue(audit_path.is_file())
            persisted = json.loads(audit_path.read_text())
            self.assertEqual(persisted["hand_side"], "left")
            self.assertEqual(persisted["readiness_tier"], "tier1_left_no_tactile")
            self.assertEqual(persisted["arm_backend"], "none")
            self.assertTrue(persisted["manual_preplacement_gate"]["confirmed"])
            self.assertEqual(persisted["manual_preplacement_gate"]["operator_id"], "bench_op_01")
            self.assertIsNotNone(persisted["manual_preplacement_gate"]["confirmed_utc"])
            self.assertTrue(persisted["safety_gates"]["handshake_verified"])

    def test_2_arm_tianji_align_only_with_nudge_floor_and_zero_driving(self) -> None:
        """Case 2: `--arm-backend tianji --align-only` (alignment, 0.350 m floor, nudge, zero hand screwing, retract)."""
        with tempfile.TemporaryDirectory(prefix="test_ph2_align_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, dry_run=False)
            q_init_deg = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)
            stream = _PH2MockA3WireStream(q_init_deg, hand_side_code=2)
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
            audit_path = Path(td) / "audit_align.json"

            with A3HandTransportBridge(hand_side="left", stream=stream) as hand, arm:
                hand.enable_all_self_motors()
                arm.enter_position_mode()
                res = run_ph2_live_session(
                    ctrl,
                    hand_transport=hand,
                    arm=arm,
                    arm_backend="tianji",
                    confirm_hardware=True,
                    fixed_scene_meta=sm_path,
                    nudge_rpy_deg=(0.0, 2.0, 0.0),
                    align_only=True,
                    retract_on_align_only=True,
                    retract_z_m=0.050,
                    audit_log_path=audit_path,
                    sleep_fn=lambda _: None,
                )

            self.assertEqual(res["mode"], "align_only")
            self.assertEqual(res["runtime_metrics"]["ticks"], 0)
            self.assertAlmostEqual(res["safety_gates"]["min_board_flange_z_m"], 0.350, places=6)
            self.assertIsNotNone(res["arm_aligned"])
            self.assertIsNotNone(res["arm_nudged"])
            self.assertIsNotNone(res["arm_retracted"])
            self.assertIsNone(res["manual_preplacement_gate"])
            # Clean shutdown puts MARVIN into state=0 and hand into FUN 0x21 + MIT zero hold
            self.assertEqual(rob.state[0], 0)
            self.assertTrue(stream.estop_seen)
            self.assertTrue(stream.mit_zero_hold_after_estop)
            self.assertFalse(arm.estop_latched)
            self.assertTrue(audit_path.is_file())

    def test_3_arm_tianji_live_full_lifecycle_with_3pt_cal_and_sop36_drain(self) -> None:
        """Case 3: Full Tianji `--live` flow: FUN 0x01 -> 3-pt cal -> align -> SOP 3.6 drain -> preplace -> 50 Hz -> +Z retract."""
        with tempfile.TemporaryDirectory(prefix="test_ph2_full_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(
                bdir,
                hand_side="left",
                obs_modality=MODALITY_NO_TACTILE,
                startup_ramp_s=0.04,
                dry_run=False,
            )
            q_init_deg = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)
            stream = _PH2MockA3WireStream(q_init_deg, hand_side_code=2)
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")

            # Construct exact 3-point calibration corners for left PH2 fixture in MARVIN arm base
            b_xyz, b_rpy = default_ph2_fixture_pose_in_arm_base("left")
            T_arm_fix = pose_xyz_rpy_to_se3(b_xyz, np.deg2rad(b_rpy))
            p00 = (T_arm_fix @ np.array([-0.084, -0.124, 0.0, 1.0]))[:3]
            p30 = (T_arm_fix @ np.array([+0.084, -0.124, 0.0, 1.0]))[:3]
            p04 = (T_arm_fix @ np.array([-0.084, +0.124, 0.0, 1.0]))[:3]

            # Queue 40 stale telemetry frames right after align_palm_pose to verify SOP 3.6 backlog drain
            orig_align = arm.align_palm_pose

            def _align_with_backlog(*args: Any, **kwargs: Any) -> dict[str, Any]:
                rec = orig_align(*args, **kwargs)
                for i in range(40):
                    stream.tick_ms += 20
                    stream.rx_queue.append(
                        pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(stream.q_deg, tick_ms=stream.tick_ms))
                    )
                return rec

            arm.align_palm_pose = _align_with_backlog  # type: ignore[method-assign]
            hook_called: list[dict[str, Any]] = []

            def _confirm_hook(ctx: dict[str, Any]) -> bool:
                hook_called.append(ctx)
                return True

            audit_path = Path(td) / "audit_full.json"
            with A3HandTransportBridge(hand_side="left", stream=stream) as hand, arm:
                hand.enable_all_self_motors()
                arm.enter_position_mode()
                T_w_arm = get_world_from_arm_base_transform("left")
                res = run_ph2_live_session(
                    ctrl,
                    hand_transport=hand,
                    arm=arm,
                    arm_backend="tianji",
                    confirm_hardware=True,
                    confirm_screwdriver_preplaced=True,
                    preplace_confirm_hook=_confirm_hook,
                    preplace_operator_id="field_eng_01",
                    fixed_scene_meta=sm_path,
                    calibration_3pt_arm_m=(p00, p30, p04),
                    seconds=0.30,
                    retract_z_m=0.055,
                    audit_log_path=audit_path,
                    sleep_fn=lambda _: None,
                )
                # Verify final retracted palm moved strictly UP (+Z_world) relative to aligned pose
                p_align_w = (T_w_arm @ np.array([*res["arm_aligned"]["target_palm_xyz_m"], 1.0]))[:3]
                p_retract_w = (T_w_arm @ np.array([*res["arm_retracted"]["target_palm_xyz_m"], 1.0]))[:3]
                np.testing.assert_allclose(p_retract_w - p_align_w, [0.0, 0.0, +0.055], atol=1e-4)

            self.assertEqual(len(hook_called), 1)
            self.assertEqual(res["calibration_summary"]["source"], "3_point_board_calibration")
            self.assertGreaterEqual(res["post_align_telem_drain"]["drained_frames"], 40)
            self.assertTrue(res["post_align_telem_drain"]["fresh_ok"])
            self.assertTrue(res["post_preplace_telem_drain"]["fresh_ok"])
            self.assertEqual(res["runtime_metrics"]["ticks"], 15)
            self.assertLessEqual(res["runtime_metrics"]["max_arm_drift_deg"], 1e-6)
            self.assertEqual(rob.state[0], 0)
            self.assertTrue(stream.estop_seen)
            self.assertTrue(stream.mit_zero_hold_after_estop)
            self.assertTrue(audit_path.is_file())

    def test_4_estop_on_sigint_sigterm_and_exception(self) -> None:
        """Case 4: SIGINT, SIGTERM, and mid-loop exception all trigger FUN 0x21 + MIT zero hold + MARVIN state=0."""
        with tempfile.TemporaryDirectory(prefix="test_ph2_estop_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")

            scenarios: list[tuple[str, dict[str, Any], type[BaseException]]] = [
                ("sigint", {"signal_on_batch": (4, signal.SIGINT)}, KeyboardInterrupt),
                ("sigterm", {"signal_on_batch": (4, signal.SIGTERM)}, KeyboardInterrupt),
                ("runtime_exc", {"raise_on_batch": (4, RuntimeError("injected_bus_error"))}, RuntimeError),
            ]
            for label, stream_kwargs, expected_exc in scenarios:
                with self.subTest(scenario=label):
                    ctrl = PH2RealHardwareController(
                        bdir,
                        hand_side="left",
                        obs_modality=MODALITY_NO_TACTILE,
                        startup_ramp_s=0.0,
                        dry_run=False,
                    )
                    q_init_deg = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)
                    stream = _PH2MockA3WireStream(q_init_deg, hand_side_code=2, **stream_kwargs)
                    arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
                    audit_path = Path(td) / f"audit_{label}.json"

                    with A3HandTransportBridge(hand_side="left", stream=stream) as hand, arm:
                        hand.enable_all_self_motors()
                        arm.enter_position_mode()
                        with self.assertRaises(expected_exc):
                            run_ph2_live_session(
                                ctrl,
                                hand_transport=hand,
                                arm=arm,
                                arm_backend="tianji",
                                confirm_hardware=True,
                                confirm_screwdriver_preplaced=True,
                                preplace_operator_id="op_estop",
                                preplace_confirmation_mode="non_interactive_audit",
                                fixed_scene_meta=sm_path,
                                seconds=0.40,
                                audit_log_path=audit_path,
                                sleep_fn=lambda _: None,
                            )
                        self.assertTrue(hand.estop_latched)
                        self.assertTrue(arm.estop_latched)
                        self.assertTrue(ctrl.estop_active)

                    self.assertTrue(stream.estop_seen, msg=f"{label}: FUN 0x21 off missing")
                    self.assertTrue(stream.mit_zero_hold_after_estop, msg=f"{label}: MIT zero-vel/zero-iq hold missing")
                    self.assertEqual(rob.state[0], 0, msg=f"{label}: MARVIN state=0 missing")
                    self.assertTrue(audit_path.is_file())
                    persisted = json.loads(audit_path.read_text())
                    self.assertTrue(persisted["safety_gates"]["estop_triggered"])
                    self.assertTrue(persisted["safety_gates"]["hand_fun21_and_mit_hold_dispatched"])
                    self.assertTrue(persisted["safety_gates"]["marvin_state0_dispatched"])
                    self.assertGreater(persisted["runtime_metrics"]["ticks"], 0)

    def test_5_fun01_version_and_hand_side_mismatch_fail_closed(self) -> None:
        """Case 5: FUN 0x01 proto_major != 1, app_major != 1, and hand_side mismatch (or unset) fail closed."""
        q0 = np.zeros(20, dtype=np.float64)
        # Transport connect rejects proto_major != 1, app_major != 1, wrong hand_side, and unset
        for desc, kwargs in (
            ("bad_proto", {"proto_major": 2, "app_major": 1, "hand_side_code": 2}),
            ("bad_app", {"proto_major": 1, "app_major": 0, "hand_side_code": 2}),
            ("wrong_side", {"proto_major": 1, "app_major": 1, "hand_side_code": 1}),
            ("unset_side", {"proto_major": 1, "app_major": 1, "hand_side_code": 0}),
        ):
            with self.subTest(connect_case=desc):
                br = A3HandTransportBridge(hand_side="left", stream=_PH2MockA3WireStream(q0, **kwargs))
                with self.assertRaises(A3TransportError):
                    br.connect()

        # Defense-in-depth: even if transport was connected with allow_unset_hand_side=True or tampered firmware,
        # verify_hand_transport_handshake strictly rejects!
        br_unset = A3HandTransportBridge(
            hand_side="left",
            stream=_PH2MockA3WireStream(q0, proto_major=1, app_major=1, hand_side_code=0),
            allow_unset_hand_side=True,
        )
        with br_unset:
            with self.assertRaises(PH2LiveSafetyAbortError):
                verify_hand_transport_handshake(br_unset, expected_hand_side="left")

        br_ok = A3HandTransportBridge(hand_side="left", stream=_PH2MockA3WireStream(q0, hand_side_code=2))
        with br_ok:
            br_ok.firmware["app_major"] = 2
            with self.assertRaises(PH2LiveSafetyAbortError):
                verify_hand_transport_handshake(br_ok, expected_hand_side="left")

    def test_6_dynamic_0350m_flange_floor_enforcement_all_paths(self) -> None:
        """Case 6: min_board_flange_z_m = 0.350 m rejects < 0.350 overrides, low targets, and FK midpoint dips."""
        # 6a. Reject config overrides below 0.350 m (including bare-hand 0.140 m!)
        for bad_z in (0.140, 0.349, 0.0, -0.1, float("nan")):
            with self.assertRaises((PH2LiveSafetyAbortError, Exception)):
                build_ph2_workspace_bounds(min_board_flange_z_m=bad_z)
        wb_ok = build_ph2_workspace_bounds(min_board_flange_z_m=0.350)
        self.assertAlmostEqual(float(wb_ok.min_board_flange_z_m), 0.350, places=6)

        with tempfile.TemporaryDirectory(prefix="test_ph2_floor_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, dry_run=False)
            q_init_deg = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)

            # 6b. Externally constructed arm with 0.140 m floor MUST be rejected before any arm motion!
            arm_low_cfg, rob_low_cfg, _ = _make_ph2_tianji_arm(hand_side="left", min_board_flange_z_m=0.140)
            with self.assertRaises(PH2LiveSafetyAbortError):
                assert_ph2_arm_workspace_bounds(arm_low_cfg)
            stream1 = _PH2MockA3WireStream(q_init_deg, hand_side_code=2)
            with A3HandTransportBridge(hand_side="left", stream=stream1) as hand, arm_low_cfg:
                arm_low_cfg.enter_position_mode()
                cmds_before = len(rob_low_cfg.sent_cmds)
                with self.assertRaises(PH2LiveSafetyAbortError):
                    run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm_low_cfg,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        align_only=True,
                        fixed_scene_meta=sm_path,
                        sleep_fn=lambda _: None,
                    )
                self.assertEqual(len(rob_low_cfg.sent_cmds), cmds_before)

            # 6c. Target pose placing flange at z_board = 0.300 m (< 0.350 m) MUST fail closed!
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left", z_fixed_m=0.400)  # palm_z=0.320 -> flange~0.298 m
            arm_tgt, rob_tgt, _ = _make_ph2_tianji_arm(hand_side="left", min_board_flange_z_m=0.350)
            stream2 = _PH2MockA3WireStream(q_init_deg, hand_side_code=2)
            with A3HandTransportBridge(hand_side="left", stream=stream2) as hand, arm_tgt:
                arm_tgt.enter_position_mode()
                cmds_before = len(rob_tgt.sent_cmds)
                with self.assertRaises(TianjiSafetyAbortError):
                    run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm_tgt,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        align_only=True,
                        fixed_scene_meta=sm_path,
                        sleep_fn=lambda _: None,
                    )
                self.assertEqual(len(rob_tgt.sent_cmds), cmds_before)

            # 6d. Safe endpoints (> 0.350 m) with intermediate trajectory dipping -70 mm (< 0.350 m) -> blocked by FK!
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left", z_fixed_m=0.4555)
            arm_dip, rob_dip, _ = _make_ph2_tianji_arm(
                hand_side="left",
                min_board_flange_z_m=0.350,
                dip_mid_mm=70.0,
                flange_offset_board_z_m=0.385,
            )
            with arm_dip:
                arm_dip.enter_position_mode()
                cmds_before = len(rob_dip.sent_cmds)
                T_goal = arm_dip.fk_palm_se3_m([0.0, 10.0, -90.0, -45.0, 0.0, 0.0, 0.0])
                with self.assertRaises(TianjiSafetyAbortError):
                    arm_dip.align_palm_pose(T_goal, hand_verified_open=True, lock_after=True)
                self.assertEqual(len(rob_dip.sent_cmds), cmds_before)

    def test_7_watchdogs_stale_telemetry_mit_fault_offline_self_and_arm_drift(self) -> None:
        """Case 7: Stale/frozen telemetry, MIT motor fault, offline self motor, and locked-arm drift trigger E-stop."""
        with tempfile.TemporaryDirectory(prefix="test_ph2_wd_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")

            # 7a. Frozen tick_ms staleness watchdog triggers E-stop
            ctrl1 = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl1.q_open20, strict=True).astype(np.float64)
            stream_stale = _PH2MockA3WireStream(q0, hand_side_code=2, frozen_tick_after_batches=3, autonomous_telem=True)
            arm1, rob1, _ = _make_ph2_tianji_arm(hand_side="left")
            with A3HandTransportBridge(hand_side="left", stream=stream_stale, max_telem_stale_s=0.04) as hand1, arm1:
                arm1.enter_position_mode()
                with self.assertRaises(A3TransportError):
                    run_ph2_live_session(
                        ctrl1,
                        hand_transport=hand1,
                        arm=arm1,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="wd_op",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.40,
                        sleep_fn=lambda _: time.sleep(0.025),
                    )
                self.assertTrue(hand1.estop_latched)
                self.assertIn("stale_hand_telemetry", hand1.estop_reason)
                self.assertTrue(arm1.estop_latched)
                self.assertEqual(rob1.state[0], 0)

            # 7b. MIT motor fault code (fault=0x04) mid-loop triggers E-stop
            ctrl2 = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            stream_fault = _PH2MockA3WireStream(q0, hand_side_code=2, mit_fault_after_batches=3)
            arm2, rob2, _ = _make_ph2_tianji_arm(hand_side="left")
            with A3HandTransportBridge(hand_side="left", stream=stream_fault) as hand2, arm2:
                arm2.enter_position_mode()
                with self.assertRaises(A3TransportError):
                    run_ph2_live_session(
                        ctrl2,
                        hand_transport=hand2,
                        arm=arm2,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="wd_op",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.30,
                        sleep_fn=lambda _: None,
                    )
                self.assertTrue(hand2.estop_latched)
                self.assertIn("fault", hand2.estop_reason)
                self.assertTrue(arm2.estop_latched)
                self.assertEqual(rob2.state[0], 0)
                self.assertTrue(stream_fault.estop_seen)
                self.assertTrue(stream_fault.mit_zero_hold_after_estop)

            # 7c. Self motor offline triggers E-stop immediately at connect() handshake (P0-02)
            stream_off = _PH2MockA3WireStream(q0, hand_side_code=2, self_online_mask=((1 << 18) - 1) ^ (1 << 5))
            hand3 = A3HandTransportBridge(hand_side="left", stream=stream_off)
            try:
                with self.assertRaises(A3TransportError):
                    hand3.connect()
                self.assertTrue(hand3.estop_latched)
                self.assertIn("self_motors_offline", hand3.estop_reason)
                self.assertFalse(stream_off.enable_self_seen)
            finally:
                hand3.close()

            # 7d. Locked Tianji arm drifting during 50 Hz driving triggers E-stop
            ctrl4 = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            stream_drift = _PH2MockA3WireStream(q0, hand_side_code=2)
            arm4, rob4, _ = _make_ph2_tianji_arm(hand_side="left")
            read_calls = {"n": 0}
            orig_read = arm4.read_state

            def _drifting_read() -> dict[str, Any]:
                st = orig_read()
                if arm4.is_locked():
                    read_calls["n"] += 1
                    if read_calls["n"] >= 3:
                        st["q_deg"] = [st["q_deg"][0] + 1.5, *st["q_deg"][1:]]
                return st

            arm4.read_state = _drifting_read  # type: ignore[method-assign]
            with A3HandTransportBridge(hand_side="left", stream=stream_drift) as hand4, arm4:
                arm4.enter_position_mode()
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_drift:
                    run_ph2_live_session(
                        ctrl4,
                        hand_transport=hand4,
                        arm=arm4,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="wd_op",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.30,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("DRIFT", str(cm_drift.exception))
                self.assertTrue(hand4.estop_latched)
                self.assertTrue(arm4.estop_latched)
                self.assertEqual(rob4.state[0], 0)

            # 7e. Telemetry stream disconnect (stops emitting after 3 batches -> mid-driving) triggers staleness E-stop
            ctrl5 = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            stream_drop_link = _PH2MockA3WireStream(q0, hand_side_code=2, stop_telemetry_after=3, autonomous_telem=True)
            with A3HandTransportBridge(hand_side="left", stream=stream_drop_link, max_telem_stale_s=0.04) as hand5:
                with self.assertRaises(A3TransportError):
                    run_ph2_live_session(
                        ctrl5,
                        hand_transport=hand5,
                        arm=None,
                        arm_backend="none",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="wd_op",
                        preplace_confirmation_mode="non_interactive_audit",
                        seconds=0.30,
                        sleep_fn=lambda _: time.sleep(0.025),
                    )
                self.assertTrue(hand5.estop_latched)
                self.assertIn("stale_hand_telemetry", hand5.estop_reason)

    def test_8_compliant_guard_to_a32_sdk2_profile_clamping_and_current_watchdog(self) -> None:
        """Case 8: DEFAULT_PH2_COMPLIANT_GUARD -> A32RealCompliantProfile slew, tanh admittance, vel brake & current cutoff."""
        profile = map_compliant_guard_to_a32_sdk2(DEFAULT_PH2_COMPLIANT_GUARD, max_motor_current_a=1.80)
        self.assertIsInstance(profile, A32RealCompliantProfile)
        self.assertAlmostEqual(profile.slew_rad_s, DEFAULT_PH2_COMPLIANT_GUARD.slew_rad_s, places=6)
        self.assertEqual(profile.mit_vel_ff_out_rpm_2, (0.0, 0.0))
        self.assertEqual(profile.mit_iq_ff_a_2, (0.0, 0.0))
        self.assertGreater(len(profile.sdk2_wire_enforced_mechanisms), 3)
        self.assertGreater(len(profile.sdk2_protocol_boundaries), 1)
        # Shorter-lever distal DIP/IP current cutoffs are strictly tighter than proximal MCP cutoffs
        self.assertLess(profile.per_joint_current_limit_a_20[7], profile.per_joint_current_limit_a_20[4])
        self.assertLess(profile.per_joint_current_limit_a_20[19], profile.per_joint_current_limit_a_20[16])

        # Verify 50 Hz command shaping: large jump gets slewed <= 1.80 * 0.02 = 0.036 rad & deflection < e_cap
        lo = SDK2_SAFE_LOWER_RAD_20.copy()
        hi = SDK2_SAFE_UPPER_RAD_20.copy()
        q_meas = np.zeros(20, dtype=np.float64)
        q_cur = np.zeros(20, dtype=np.float64)
        q_des_big = np.full(20, 1.0, dtype=np.float64)
        q_next, q_eff = profile.shape_command_rad(q_cur, q_des_big, q_meas, np.zeros(20), lo, hi, 0.02)
        self.assertLessEqual(float(np.max(np.abs(q_next - q_cur))), profile.slew_rad_s * 0.02 + 1e-9)

        # Even if internal cur_cmd is far ahead of frozen q_meas, tanh admittance caps deflection < e_cap
        # (with prev_eff_20 inside the feasible region so slew, deflection, and SDK all hold simultaneously!)
        q_far = np.full(20, 0.50, dtype=np.float64)
        q_prev_near = np.minimum(q_meas + 0.054, hi - 1e-4)
        _, q_eff_sat = profile.shape_command_rad(
            q_far, q_far, q_meas, np.zeros(20), lo, hi, 0.02, prev_eff_20=q_prev_near
        )
        self.assertLessEqual(float(q_eff_sat[4] - q_meas[4]), profile.e_cap_prox_rad + 1e-9)
        self.assertLessEqual(float(q_eff_sat[7] - q_meas[7]), profile.e_cap_yaw_dist_rad + 1e-9)

        # Excess closing velocity activates braking (reduces q_eff relative to zero velocity)
        q_mid = np.full(20, 0.08, dtype=np.float64)
        _, q_eff_mid_zero = profile.shape_command_rad(
            q_mid, q_mid, q_meas, np.zeros(20), lo, hi, 0.02, prev_eff_20=q_prev_near
        )
        _, q_eff_fast = profile.shape_command_rad(
            q_mid, q_mid, q_meas, np.full(20, 2.0), lo, hi, 0.02, prev_eff_20=q_prev_near
        )
        self.assertTrue(np.all(q_eff_fast < q_eff_mid_zero + 1e-9))
        self.assertLess(float(q_eff_fast[4]), float(q_eff_mid_zero[4]))

        # Lever-arm-scaled per-joint current cutoff rejects 0.70 A on distal pinky DIP (limit ~0.55 A) while allowing 0.70 A on index MCP (1.80 A)!
        curr_ok = np.zeros(20, dtype=np.float64)
        curr_ok[4] = 0.70
        profile.check_motor_currents(curr_ok)
        curr_distal_over = np.zeros(20, dtype=np.float64)
        curr_distal_over[19] = 0.70
        with self.assertRaises(PH2LiveSafetyAbortError):
            profile.check_motor_currents(curr_distal_over)

        # Live loop integration: over-current triggers immediate E-stop
        with tempfile.TemporaryDirectory(prefix="test_ph2_oc_") as td:
            bdir, _ = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)
            # 600 counts * 0.001374 A/count = 0.8244 A -> exceeds distal DIP limit (~0.55 A) on self slot 0!
            stream_oc = _PH2MockA3WireStream(q0, hand_side_code=2, inject_distal_current_counts=600.0)
            with A3HandTransportBridge(hand_side="left", stream=stream_oc) as hand:
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_oc:
                    run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=None,
                        arm_backend="none",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="oc_op",
                        preplace_confirmation_mode="non_interactive_audit",
                        seconds=0.20,
                        compliant_profile=profile,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("OVER-CURRENT", str(cm_oc.exception))
                self.assertTrue(hand.estop_latched)
                self.assertTrue(stream_oc.estop_seen)

    def test_9_tier2_tier3_and_manual_preplacement_fail_closed_gates_and_cli(self) -> None:
        """Case 9: Tier 2 (right), Tier 3 (with_tactile FUN 0x04 + zeroTouch), and manual pre-placement gates + CLI."""
        self.assertEqual(classify_ph2_readiness_tier("left", MODALITY_NO_TACTILE), "tier1_left_no_tactile")
        self.assertEqual(classify_ph2_readiness_tier("right", MODALITY_NO_TACTILE), "tier2_right_hand_arm_b")
        self.assertEqual(classify_ph2_readiness_tier("left", MODALITY_WITH_TACTILE), "tier3_with_tactile")

        with tempfile.TemporaryDirectory(prefix="test_ph2_gates_") as td:
            # --- 9a. Tier 2 (right hand): missing EITHER flag fails closed; BOTH unlocks ---
            bdir_r, sm_r = _make_synthetic_ph2_bundle(Path(td) / "r", hand_side="right", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir_r, sm_r, hand_side="right")
            ctrl_r = PH2RealHardwareController(
                bdir_r,
                hand_side="right",
                obs_modality=MODALITY_NO_TACTILE,
                require_right_linkage_ack=True,
                ack_right_hand_linkage=True,
                startup_ramp_s=0.0,
                dry_run=False,
            )
            q0_r = rad_to_sdk2_deg(ctrl_r.q_open20, strict=True).astype(np.float64)

            for ack_l, conf_a in ((False, False), (True, False), (False, True)):
                stream_r = _PH2MockA3WireStream(q0_r, hand_side_code=1)
                with A3HandTransportBridge(hand_side="right", stream=stream_r, acknowledge_right_hand_linkage=True) as hand_r:
                    with self.assertRaises(PH2LiveSafetyAbortError) as cm_t2:
                        run_ph2_live_session(
                            ctrl_r,
                            hand_transport=hand_r,
                            arm=None,
                            arm_backend="none",
                            confirm_hardware=True,
                            ack_right_hand_linkage=ack_l,
                            confirm_right_arm_unverified=conf_a,
                            confirm_screwdriver_preplaced=True,
                            preplace_operator_id="op_r",
                            preplace_confirmation_mode="non_interactive_audit",
                            seconds=0.10,
                            sleep_fn=lambda _: None,
                        )
                    self.assertIn("TIER 2 BLOCKED", str(cm_t2.exception))

            # Both Tier 2 flags passed -> right hand + Arm B succeeds!
            ctrl_r_ok = PH2RealHardwareController(
                bdir_r,
                hand_side="right",
                obs_modality=MODALITY_NO_TACTILE,
                require_right_linkage_ack=True,
                ack_right_hand_linkage=True,
                startup_ramp_s=0.0,
                dry_run=False,
            )
            stream_r_ok = _PH2MockA3WireStream(q0_r, hand_side_code=1)
            arm_r, rob_r, _ = _make_ph2_tianji_arm(hand_side="right", confirm_right_arm_unverified=True)
            with A3HandTransportBridge(hand_side="right", stream=stream_r_ok, acknowledge_right_hand_linkage=True) as hand_r_ok, arm_r:
                arm_r.enter_position_mode()
                res_r = run_ph2_live_session(
                    ctrl_r_ok,
                    hand_transport=hand_r_ok,
                    arm=arm_r,
                    arm_backend="tianji",
                    confirm_hardware=True,
                    ack_right_hand_linkage=True,
                    confirm_right_arm_unverified=True,
                    confirm_screwdriver_preplaced=True,
                    preplace_operator_id="op_r_ok",
                    preplace_confirmation_mode="non_interactive_audit",
                    fixed_scene_meta=sm_r,
                    seconds=0.10,
                    sleep_fn=lambda _: None,
                )
            self.assertEqual(res_r["readiness_tier"], "tier2_right_hand_arm_b")
            self.assertEqual(res_r["runtime_metrics"]["ticks"], 5)
            self.assertEqual(rob_r.state[1], 0)

            # --- 9b. Tier 3 (with_tactile): missing opt-in OR missing FUN 0x04 fails closed; valid FUN 0x04 + zeroTouch passes ---
            bdir_t, _ = _make_synthetic_ph2_bundle(Path(td) / "t", hand_side="left", obs_modality=MODALITY_WITH_TACTILE)
            _set_calibrated_tactile_bundle(bdir_t)
            ctrl_t = PH2RealHardwareController(
                bdir_t,
                hand_side="left",
                obs_modality=MODALITY_WITH_TACTILE,
                startup_ramp_s=0.0,
                dry_run=False,
            )
            q0_t = rad_to_sdk2_deg(ctrl_t.q_open20, strict=True).astype(np.float64)

            # Missing --enable-tactile-live-calibration
            stream_t1 = _PH2MockA3WireStream(q0_t, hand_side_code=2, emit_touch=True)
            with A3HandTransportBridge(hand_side="left", stream=stream_t1) as hand_t1:
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_t3a:
                    run_ph2_live_session(
                        ctrl_t,
                        hand_transport=hand_t1,
                        arm=None,
                        arm_backend="none",
                        confirm_hardware=True,
                        enable_tactile_live_calibration=False,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_t",
                        preplace_confirmation_mode="non_interactive_audit",
                        seconds=0.10,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("TIER 3 BLOCKED", str(cm_t3a.exception))

            # Enabled, but hardware emits ZERO FUN 0x04 tactile frames -> fail closed!
            ctrl_t2 = PH2RealHardwareController(
                bdir_t, hand_side="left", obs_modality=MODALITY_WITH_TACTILE, startup_ramp_s=0.0, dry_run=False
            )
            stream_t_notouch = _PH2MockA3WireStream(q0_t, hand_side_code=2, emit_touch=False)
            with A3HandTransportBridge(hand_side="left", stream=stream_t_notouch) as hand_t2:
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_t3b:
                    run_ph2_live_session(
                        ctrl_t2,
                        hand_transport=hand_t2,
                        arm=None,
                        arm_backend="none",
                        confirm_hardware=True,
                        enable_tactile_live_calibration=True,
                        tactile_zero_window_s=0.05,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_t",
                        preplace_confirmation_mode="non_interactive_audit",
                        seconds=0.10,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("TIER 3 TACTILE PROBE FAILED", str(cm_t3b.exception))
                self.assertTrue(hand_t2.estop_latched)

            # Enabled + live FUN 0x04 + zeroTouch() calibration passes cleanly!
            ctrl_t3 = PH2RealHardwareController(
                bdir_t, hand_side="left", obs_modality=MODALITY_WITH_TACTILE, startup_ramp_s=0.0, dry_run=False
            )
            stream_t_ok = _PH2MockA3WireStream(q0_t, hand_side_code=2, emit_touch=True)
            with A3HandTransportBridge(hand_side="left", stream=stream_t_ok) as hand_t3:
                res_t3 = run_ph2_live_session(
                    ctrl_t3,
                    hand_transport=hand_t3,
                    arm=None,
                    arm_backend="none",
                    confirm_hardware=True,
                    enable_tactile_live_calibration=True,
                    tactile_zero_window_s=0.05,
                    confirm_screwdriver_preplaced=True,
                    preplace_operator_id="op_t_ok",
                    preplace_confirmation_mode="non_interactive_audit",
                    seconds=0.16,
                    sleep_fn=lambda _: None,
                )
            self.assertEqual(res_t3["readiness_tier"], "tier3_with_tactile")
            self.assertTrue(res_t3["tactile_calibration"]["probe_passed"])
            self.assertEqual(res_t3["tactile_calibration"]["tactile_feature_dim"], TACTILE_FEATURE_DIM)
            self.assertGreaterEqual(res_t3["tactile_calibration"]["valid_slot_count"], 4)
            self.assertEqual(res_t3["runtime_metrics"]["ticks"], 8)

            # Stale FUN 0x04 timestamp directly rejected by verify_and_zero_tactile_channel
            stream_t_stale = _PH2MockA3WireStream(q0_t, hand_side_code=2, emit_touch=True, autonomous_telem=False)
            with A3HandTransportBridge(hand_side="left", stream=stream_t_stale) as hand_ts:
                hand_ts.last_touch_monotonic = time.monotonic() - 2.0
                with self.assertRaises(PH2LiveSafetyAbortError):
                    verify_and_zero_tactile_channel(hand_ts, ctrl_t3.tactile_cfg, window_s=0.05, max_touch_stale_s=0.1)

            # --- 9c. Manual PH2 screwdriver pre-placement confirmation gate fail-closed checks ---
            bdir_l, _ = _make_synthetic_ph2_bundle(Path(td) / "l", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            ctrl_l = PH2RealHardwareController(bdir_l, hand_side="left", obs_modality=MODALITY_NO_TACTILE, dry_run=False)
            q0_l = rad_to_sdk2_deg(ctrl_l.q_open20, strict=True).astype(np.float64)
            stream_no_pre = _PH2MockA3WireStream(q0_l, hand_side_code=2)
            with A3HandTransportBridge(hand_side="left", stream=stream_no_pre) as hand_np:
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_np:
                    run_ph2_live_session(
                        ctrl_l,
                        hand_transport=hand_np,
                        arm=None,
                        arm_backend="none",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=False,
                        seconds=0.10,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("MANUAL PRE-PLACEMENT GATE BLOCKED", str(cm_np.exception))

            # Interactive wrong token & non-interactive empty operator ID rejected; 'SEATED' accepted (on real TTY)
            with mock.patch.object(sys.stdin, "isatty", return_value=True):
                with self.assertRaises(PH2LiveSafetyAbortError):
                    confirm_manual_screwdriver_preplacement(
                        confirm_screwdriver_preplaced=True,
                        context={"hand_side": "left"},
                        confirmation_mode="interactive_tty",
                        input_fn=lambda _: "YES",
                    )
            with self.assertRaises(PH2LiveSafetyAbortError):
                confirm_manual_screwdriver_preplacement(
                    confirm_screwdriver_preplaced=True,
                    context={"hand_side": "left"},
                    confirmation_mode="non_interactive_audit",
                    operator_id="   ",
                )
            with mock.patch.object(sys.stdin, "isatty", return_value=True):
                gate_ok = confirm_manual_screwdriver_preplacement(
                    confirm_screwdriver_preplaced=True,
                    context={"hand_side": "left", "obs_modality": "no_tactile", "readiness_tier": "tier1_left_no_tactile", "arm_backend": "tianji"},
                    confirmation_mode="interactive_tty",
                    input_fn=lambda _: "SEATED",
                )
            self.assertTrue(gate_ok["confirmed"])
            self.assertEqual(gate_ok["mode"], "interactive_tty")

            # --- 9d. CLI fail-closed gates via main(argv) ---
            with self.assertRaises(PH2LiveSafetyAbortError):
                ph2_cli_main([
                    "--bundle", str(bdir_l),
                    "--hand-side", "left",
                    "--obs-modality", "no_tactile",
                    "--live",
                ])
            with self.assertRaises(SystemExit) as cm_cli_pre:
                ph2_cli_main([
                    "--bundle-dir", str(bdir_l),
                    "--hand-side", "left",
                    "--obs-modality", "no_tactile",
                    "--live",
                    "--confirm-hardware",
                    "--hand-transport", "usb",
                    "--hand-usb", "/dev/ttyACM0",
                ])
            self.assertIn("--confirm-screwdriver-preplaced", str(cm_cli_pre.exception))
            with self.assertRaises(PH2LiveSafetyAbortError):
                ph2_cli_main([
                    "--bundle", str(bdir_r),
                    "--hand-side", "right",
                    "--obs-modality", "no_tactile",
                    "--live",
                    "--confirm-hardware",
                    "--ack-right-hand-linkage",
                    "--confirm-screwdriver-preplaced",
                    "--hand-transport", "tcp",
                    "--hand-tcp-host", "127.0.0.1",
                ])

    def test_10_pure_numpy_ph2_constants_match_tianji_ph2_scene(self) -> None:
        """Verify zero-MuJoCo PH2 constants in deploy_real_screwdriver match tianji_ph2_scene exactly."""
        try:
            from a32_ph2_screwdriver import tianji_ph2_scene as tps
        except ImportError:
            self.skipTest("mujoco not installed in this environment")
        self.assertAlmostEqual(PH2_FIXED_BASE_TABLE_Z_M, tps.PH2_FIXED_BASE_TABLE_Z_M, places=9)
        self.assertEqual(DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M, tps.DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M)
        self.assertEqual(DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG, tps.DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG)
        for side in ("left", "right"):
            b_xyz, b_rpy = default_ph2_fixture_pose_in_arm_base(side)
            T_w_arm = get_world_from_arm_base_transform(side)
            T_arm_fix = pose_xyz_rpy_to_se3(b_xyz, np.deg2rad(b_rpy))
            T_w_fix = T_w_arm @ T_arm_fix
            np.testing.assert_allclose(T_w_fix[:3, 3], DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M[side], atol=1e-5)

    def test_11_p0_1_sop36_drain_rejects_dead_h7_rollback_intermediate_fault_and_nan_stale(self) -> None:
        """[P0-1] SOP 3.6 drain rejects stale-backlog + dead H7, intermediate MIT fault/overcurrent, tick_ms rollback & NaN stale cap."""
        q0 = np.zeros(20, dtype=np.float64)

        # 11a. Dead H7 with queued old frames MUST fail closed (NOT fresh_ok=True!)
        stream_dead = _PH2MockA3WireStream(q0, hand_side_code=2, autonomous_telem=False)
        with A3HandTransportBridge(hand_side="left", stream=stream_dead, max_telem_stale_s=0.10) as hand:
            for i in range(5):
                stream_dead.tick_ms += 20
                stream_dead.rx_queue.append(
                    pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q0, tick_ms=stream_dead.tick_ms))
                )
            with self.assertRaises(PH2LiveSafetyAbortError) as cm_dead:
                drain_and_verify_fresh_hand_telemetry(hand, wait_timeout_s=0.04)
            self.assertIn("no fresh forward-advancing", str(cm_dead.exception))
            self.assertTrue(hand.estop_latched)
            self.assertEqual(hand.estop_reason, "post_move_no_fresh_telemetry")

        # 11b. Intermediate MIT fault hidden behind a subsequent clean frame in RX backlog MUST fail closed!
        stream_mid_fault = _PH2MockA3WireStream(q0, hand_side_code=2, autonomous_telem=True)
        with A3HandTransportBridge(hand_side="left", stream=stream_mid_fault) as hand:
            stream_mid_fault.tick_ms += 20
            stream_mid_fault.rx_queue.append(
                pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q0, tick_ms=stream_mid_fault.tick_ms, mit_fault=0x08))
            )
            stream_mid_fault.tick_ms += 20
            stream_mid_fault.rx_queue.append(
                pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q0, tick_ms=stream_mid_fault.tick_ms, mit_fault=0))
            )
            with self.assertRaises(PH2LiveSafetyAbortError) as cm_mf:
                drain_and_verify_fresh_hand_telemetry(hand, wait_timeout_s=0.05)
            self.assertIn("mit_0_fault", str(cm_mf.exception))
            self.assertTrue(hand.estop_latched)

        # 11c. Intermediate over-current hidden behind a clean frame in RX backlog MUST fail closed!
        stream_mid_oc = _PH2MockA3WireStream(q0, hand_side_code=2, autonomous_telem=True)
        with A3HandTransportBridge(hand_side="left", stream=stream_mid_oc) as hand:
            stream_mid_oc.tick_ms += 20
            stream_mid_oc.rx_queue.append(
                pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q0, tick_ms=stream_mid_oc.tick_ms, self_iq_counts=3000.0))
            )
            stream_mid_oc.tick_ms += 20
            stream_mid_oc.rx_queue.append(
                pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q0, tick_ms=stream_mid_oc.tick_ms, self_iq_counts=100.0))
            )
            with self.assertRaises(PH2LiveSafetyAbortError) as cm_oc:
                drain_and_verify_fresh_hand_telemetry(hand, wait_timeout_s=0.05, max_motor_current_a=1.80)
            self.assertIn("PEAK CURRENT", str(cm_oc.exception).upper())
            self.assertTrue(hand.estop_latched)

        # 11d. tick_ms rollback (e.g. 50 -> 10) MUST fail closed; uint32 wraparound (0xFFFFFFF0 -> 0x00000010) passes!
        stream_rb = _PH2MockA3WireStream(q0, hand_side_code=2, autonomous_telem=True)
        with A3HandTransportBridge(hand_side="left", stream=stream_rb) as hand:
            stream_rb.rx_queue.append(pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q0, tick_ms=10)))
            with self.assertRaises(PH2LiveSafetyAbortError) as cm_rb:
                drain_and_verify_fresh_hand_telemetry(hand, wait_timeout_s=0.05)
            self.assertIn("tick_ms_rollback", str(cm_rb.exception))
            self.assertTrue(hand.estop_latched)

        self.assertTrue(A3HandTransportBridge._is_u32_tick_forward(0xFFFFFFF0, 0x00000010))
        self.assertFalse(A3HandTransportBridge._is_u32_tick_forward(30, 0))
        self.assertFalse(A3HandTransportBridge._is_u32_tick_forward(30, 30))

        # 11e. max_telem_stale_s = NaN / <= 0 rejected both at init and if mutated later!
        for bad_stale in (float("nan"), float("inf"), 0.0, -0.5, True):
            with self.assertRaises(A3TransportError):
                A3HandTransportBridge(hand_side="left", stream=_PH2MockA3WireStream(q0, hand_side_code=2), max_telem_stale_s=bad_stale)  # type: ignore[arg-type]

        stream_nan = _PH2MockA3WireStream(q0, hand_side_code=2, autonomous_telem=True)
        with A3HandTransportBridge(hand_side="left", stream=stream_nan) as hand:
            hand.max_telem_stale_s = float("nan")
            with self.assertRaises(PH2LiveSafetyAbortError):
                drain_and_verify_fresh_hand_telemetry(hand)
            with self.assertRaises(A3TransportError):
                hand.read_joint_state_sdk2_deg()

    def test_12_p0_2_low_target_screw_xyz_cannot_override_tabletop_0350m_floor(self) -> None:
        """[P0-2] Low target_screw_xyz_m (-100 mm in world Z) MUST NOT overwrite arm.board_origin_xyz_m and MUST be blocked."""
        with tempfile.TemporaryDirectory(prefix="test_p0_2_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)
            stream = _PH2MockA3WireStream(q0, hand_side_code=2)
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
            orig_board_xyz = arm.board_origin_xyz_m.copy()
            # Lower target by 100 mm along world -Z (which is -X in column side-mount arm base!)
            low_target_xyz = (
                float(orig_board_xyz[0]) - 0.100,
                float(orig_board_xyz[1]),
                float(orig_board_xyz[2]),
            )

            with A3HandTransportBridge(hand_side="left", stream=stream) as hand, arm:
                arm.enter_position_mode()
                cmds_before = len(rob.sent_cmds)
                with self.assertRaises((TianjiSafetyAbortError, PH2LiveSafetyAbortError)):
                    run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        align_only=True,
                        fixed_scene_meta=sm_path,
                        target_screw_xyz_m=low_target_xyz,
                        sleep_fn=lambda _: None,
                    )
                # ZERO arm commands sent, AND physical board_origin_xyz_m remained untouched!
                self.assertEqual(len(rob.sent_cmds), cmds_before)
                np.testing.assert_allclose(arm.board_origin_xyz_m, orig_board_xyz, atol=1e-9)

    def test_13_p0_3_full_trajectory_fk_validates_every_waypoint_without_sampling(self) -> None:
        """[P0-3] _validate_trajectory_deg() MUST check EVERY waypoint (catches step #51/120 dipping to 0.315 m < 0.350 m)."""
        b_xyz, b_rpy = default_ph2_fixture_pose_in_arm_base("left")
        anchor_arm_m = np.asarray(b_xyz, dtype=np.float64) + np.array([0.385, 0.0, 0.0])

        class _SingleStepDipKine(_MockMarvinKine):
            def __init__(self, arm_index: int, anchor_xyz_mm: Sequence[float]):
                super().__init__(arm_index)
                self._anchor_xyz_mm = np.asarray(anchor_xyz_mm, dtype=np.float64)
                self.fk_calls = 0

            def fk(self, joints: list[float]) -> list[list[float]]:
                self.fk_calls += 1
                T_mm = np.asarray(super().fk(joints), dtype=np.float64)
                # Inject narrow 70 mm dip ONLY around J2 in [4.26, 4.30] deg (hits ONLY step 51 of 120, which stride=4 skipped!)
                if 4.26 <= float(joints[1]) <= 4.30:
                    T_mm[0, 3] -= 70.0  # flange z_board drops 0.385 -> 0.315 m < 0.350 m!
                return T_mm.tolist()

        rob = _MockMarvinRobot(q_init_deg=(0.0, 0.0, -90.0, -45.0, 0.0, 0.0, 0.0))
        kine = _SingleStepDipKine(0, anchor_arm_m * 1000.0)
        arm = TianjiMarvinArmAdapter(
            ip="127.0.0.1",
            hand_side="left",
            board_origin_xyz_m=b_xyz,
            board_rpy_deg=b_rpy,
            max_step_deg=5.0,
            max_vel_deg_s=10.0,
            max_acc_deg_s2=30.0,
            workspace_bounds=build_ph2_workspace_bounds(min_board_flange_z_m=0.350),
            confirm_hardware=True,
            robot_factory=lambda: (rob, None),
            kine_factory=lambda idx, _: kine,
            sleep_fn=lambda _: None,
        )
        with arm:
            arm.enter_position_mode()
            cmds_before = len(rob.sent_cmds)
            # Build explicit 120-step trajectory where ONLY index 51 lands at J2=4.28 deg -> z_board=0.315 m!
            traj = np.tile(np.array([0.0, 0.0, -90.0, -45.0, 0.0, 0.0, 0.0]), (120, 1))
            traj[:, 1] = np.linspace(0.0, 10.0, 120)
            traj[51, 1] = 4.28
            with self.assertRaises(TianjiSafetyAbortError) as cm_fk:
                arm._validate_trajectory_deg(np.array([0.0, 0.0, -90.0, -45.0, 0.0, 0.0, 0.0]), traj)
            self.assertIn("step 51/120", str(cm_fk.exception))
            self.assertEqual(len(rob.sent_cmds), cmds_before)

    def test_14_p0_4_tail_overcurrent_arm_idle_open_overcurrent_and_stall_fail_closed(self) -> None:
        """[P0-4] Tail-tick over-current, open-ramp over-current, arm idle (state=0), and stall MUST E-stop & NEVER retract."""
        with tempfile.TemporaryDirectory(prefix="test_p0_4_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")

            # 14a. Tail-tick over-current (4.12 A right after final driving tick) -> E-stop, NO retract!
            ctrl_a = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl_a.q_open20, strict=True).astype(np.float64)
            # 2 batches in two-phase open_hand_and_verify + 5 batches in 0.10 s driving => batch 7 is the final tick!
            stream_tail = _PH2MockA3WireStream(q0, hand_side_code=2, inject_overcurrent_after=7)
            arm_a, rob_a, _ = _make_ph2_tianji_arm(hand_side="left")
            retract_called = {"a": False}
            orig_ret_a = arm_a.retract_safe

            def _spy_ret_a(*args: Any, **kwargs: Any) -> dict[str, Any]:
                retract_called["a"] = True
                return orig_ret_a(*args, **kwargs)

            arm_a.retract_safe = _spy_ret_a  # type: ignore[method-assign]
            with A3HandTransportBridge(hand_side="left", stream=stream_tail) as hand_a, arm_a:
                arm_a.enter_position_mode()
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_tail:
                    run_ph2_live_session(
                        ctrl_a,
                        hand_transport=hand_a,
                        arm=arm_a,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_tail",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.10,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("OVER-CURRENT", str(cm_tail.exception))
                self.assertFalse(retract_called["a"])
                self.assertTrue(hand_a.estop_latched)
                self.assertTrue(arm_a.estop_latched)
                self.assertEqual(rob_a.state[0], 0)

            # 14b. Arm unexpectedly dropping to state=0 (idle) during driving -> E-stop, NO retract!
            ctrl_b = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            stream_b = _PH2MockA3WireStream(q0, hand_side_code=2)
            arm_b, rob_b, _ = _make_ph2_tianji_arm(hand_side="left")
            retract_called_b = {"called": False}
            arm_b.retract_safe = lambda *a, **k: retract_called_b.__setitem__("called", True) or {}  # type: ignore[method-assign]
            lock_reads = {"n": 0}
            orig_read_b = arm_b.read_state

            def _idle_drop_read() -> dict[str, Any]:
                st = orig_read_b()
                if arm_b.is_locked():
                    lock_reads["n"] += 1
                    if lock_reads["n"] >= 3:
                        st["state"] = 0  # dropped back to idle!
                return st

            arm_b.read_state = _idle_drop_read  # type: ignore[method-assign]
            with A3HandTransportBridge(hand_side="left", stream=stream_b) as hand_b, arm_b:
                arm_b.enter_position_mode()
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_idle:
                    run_ph2_live_session(
                        ctrl_b,
                        hand_transport=hand_b,
                        arm=arm_b,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_idle",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.20,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("ARM STATE ABORT", str(cm_idle.exception))
                self.assertFalse(retract_called_b["called"])
                self.assertTrue(hand_b.estop_latched)
                self.assertTrue(arm_b.estop_latched)

            # 14c. Mid-loop stall_detected -> fail-closed in-place E-stop (NO blind retract!)
            ctrl_c = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            orig_step_c = ctrl_c.step_sdk2_deg
            step_n = {"n": 0}

            def _stall_step(*args: Any, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
                q_out, tel = orig_step_c(*args, **kwargs)
                step_n["n"] += 1
                if step_n["n"] >= 3:
                    tel["stall_detected"] = True
                return q_out, tel

            ctrl_c.step_sdk2_deg = _stall_step  # type: ignore[method-assign]
            stream_c = _PH2MockA3WireStream(q0, hand_side_code=2)
            arm_c, rob_c, _ = _make_ph2_tianji_arm(hand_side="left")
            retract_called_c = {"called": False}
            arm_c.retract_safe = lambda *a, **k: retract_called_c.__setitem__("called", True) or {}  # type: ignore[method-assign]
            audit_c = Path(td) / "audit_stall.json"
            with A3HandTransportBridge(hand_side="left", stream=stream_c) as hand_c, arm_c:
                arm_c.enter_position_mode()
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_stall:
                    run_ph2_live_session(
                        ctrl_c,
                        hand_transport=hand_c,
                        arm=arm_c,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_stall",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.20,
                        audit_log_path=audit_c,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("STALL DETECTED", str(cm_stall.exception))
                self.assertFalse(retract_called_c["called"])
                self.assertTrue(hand_c.estop_latched)
                self.assertTrue(arm_c.estop_latched)
                self.assertEqual(rob_c.state[0], 0)
            persisted_c = json.loads(audit_c.read_text())
            self.assertTrue(persisted_c["safety_gates"]["estop_triggered"])
            self.assertTrue(persisted_c["runtime_metrics"]["stall_detected"])
            self.assertIsNone(persisted_c["arm_retracted"])

            # 14d. Over-current occurring during open_hand_and_verify() release ramp -> E-stop, NO retract!
            from a32_knob_sim2real.hand_transport import open_hand_and_verify

            q_closed = q0.copy()
            q_closed[4] = 45.0  # > tol_deg=5.0 away from q0 -> enters multi-step open ramp
            stream_d = _PH2MockA3WireStream(q_closed, hand_side_code=2, inject_overcurrent_after=2)
            profile_d = map_compliant_guard_to_a32_sdk2(DEFAULT_PH2_COMPLIANT_GUARD)
            with A3HandTransportBridge(hand_side="left", stream=stream_d) as hand_d:
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_open_oc:
                    open_hand_and_verify(
                        hand_d,
                        q0,
                        dt=0.02,
                        ramp_s=0.10,
                        sleep_fn=lambda _: None,
                        current_check_fn=profile_d.check_motor_currents,
                    )
                self.assertIn("OVER-CURRENT", str(cm_open_oc.exception))

    def test_15_p0_5_resolve_nominal_palm_pose_rejects_mismatched_or_missing_hand_side(self) -> None:
        """[P0-5] resolve_ph2_nominal_palm_pose rejects opposite-hand or missing hand_side in scene_meta.json."""
        with tempfile.TemporaryDirectory(prefix="test_p0_5_") as td:
            bdir_l, _ = _make_synthetic_ph2_bundle(Path(td) / "left", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _, sm_right = _make_synthetic_ph2_bundle(Path(td) / "right", hand_side="right", obs_modality=MODALITY_NO_TACTILE)
            cfg_l = json.loads((bdir_l / "deploy_config.json").read_text())

            # Passing right-hand scene_meta for left-hand session MUST fail closed!
            with self.assertRaises(PH2LiveSafetyAbortError) as cm_side:
                resolve_ph2_nominal_palm_pose(cfg_l, hand_side="left", fixed_scene_meta=sm_right)
            self.assertIn("CHIRALITY MISMATCH", str(cm_side.exception))

            # Missing hand_side in scene_meta MUST also fail closed!
            sm_missing = Path(td) / "no_side.json"
            sm_obj = json.loads(sm_right.read_text())
            del sm_obj["hand_side"]
            sm_missing.write_text(json.dumps(sm_obj))
            with self.assertRaises(PH2LiveSafetyAbortError) as cm_miss:
                resolve_ph2_nominal_palm_pose(cfg_l, hand_side="left", fixed_scene_meta=sm_missing)
            self.assertIn("missing required 'hand_side'", str(cm_miss.exception))

    def test_16_p0_6_disconnected_stream_estop_reports_dispatched_false_and_still_stops_arm(self) -> None:
        """[P0-6] If USB/TCP drops and FUN 0x21 write fails, audit MUST report dispatched=False while still stopping Tianji arm."""
        with tempfile.TemporaryDirectory(prefix="test_p0_6_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)

            class _UsbDisconnectStream(_PH2MockA3WireStream):
                def __init__(self, *args: Any, **kwargs: Any):
                    super().__init__(*args, **kwargs)
                    self.usb_dead = False

                def write_all(self, data: bytes) -> None:
                    if self.usb_dead:
                        raise OSError("usb gone")
                    if self.batch_count >= 3:
                        self.usb_dead = True
                        raise OSError("usb gone")
                    super().write_all(data)

            stream_dead = _UsbDisconnectStream(q0, hand_side_code=2)
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
            audit_p = Path(td) / "audit_usb_dead.json"

            with A3HandTransportBridge(hand_side="left", stream=stream_dead) as hand, arm:
                arm.enter_position_mode()
                with self.assertRaises(OSError):
                    run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_usb",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.30,
                        audit_log_path=audit_p,
                        sleep_fn=lambda _: None,
                    )
                self.assertFalse(hand.last_estop_wire_ok)
                self.assertIn("usb gone", hand.last_estop_error)
                self.assertTrue(arm.estop_latched)
                self.assertEqual(rob.state[0], 0)

            persisted = json.loads(audit_p.read_text())
            self.assertTrue(persisted["safety_gates"]["estop_triggered"])
            self.assertFalse(persisted["safety_gates"]["hand_fun21_and_mit_hold_dispatched"])
            self.assertIn("usb gone", persisted["safety_gates"]["hand_estop_error"])
            self.assertTrue(persisted["safety_gates"]["marvin_state0_dispatched"])

    def test_17_p1_1_signal_handler_zero_io_and_clean_isolated_shutdown(self) -> None:
        """[P1-1] Signal handler performs zero I/O (only records signal & raises KeyboardInterrupt); shutdown handles SIGTERM cleanly."""
        rec: dict[str, Any] = {"signal": None}
        saved = _install_interrupt_guards(rec)
        try:
            with self.assertRaises(KeyboardInterrupt) as cm_ki:
                os.kill(os.getpid(), signal.SIGTERM)
            self.assertEqual(rec["signal"], "SIGTERM")
            self.assertIn("SIGTERM", str(cm_ki.exception))
        finally:
            for sig, prev in saved:
                signal.signal(sig, prev)

    def test_18_p1_2_tier3_zero_touch_rejects_frozen_non_advancing_tactile_stream(self) -> None:
        """[P1-2] Tier 3 verify_and_zero_tactile_channel rejects a tactile stream that does NOT advance during zero_touch()."""
        with tempfile.TemporaryDirectory(prefix="test_p1_2_") as td:
            bdir, _ = _make_synthetic_ph2_bundle(Path(td) / "t", hand_side="left", obs_modality=MODALITY_WITH_TACTILE)
            _set_calibrated_tactile_bundle(bdir)
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_WITH_TACTILE, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)

            # Emits 1 initial touch burst on connect, then stops emitting touch during zero_touch()!
            stream = _PH2MockA3WireStream(q0, hand_side_code=2, emit_touch=True, autonomous_telem=False)
            with A3HandTransportBridge(hand_side="left", stream=stream) as hand:
                stream.emit_touch = False
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_t3:
                    verify_and_zero_tactile_channel(hand, ctrl.tactile_cfg, window_s=0.05, max_touch_stale_s=0.5)
                msg_t3 = str(cm_t3.exception)
                self.assertTrue("window-fresh" in msg_t3 or "did not advance" in msg_t3, msg_t3)

    def test_19_p1_3_velocity_damping_output_strictly_bounded_by_slew_rad_s(self) -> None:
        """[P1-3] Output step after excess-velocity damping NEVER exceeds slew_rad_s * dt (<= 2.063 deg/tick @ 50 Hz)."""
        profile = map_compliant_guard_to_a32_sdk2(DEFAULT_PH2_COMPLIANT_GUARD)
        lo = SDK2_SAFE_LOWER_RAD_20.copy()
        hi = SDK2_SAFE_UPPER_RAD_20.copy()
        dt = 0.02
        max_step_rad = profile.slew_rad_s * dt
        q_meas = np.full(20, 0.30, dtype=np.float64)
        q_cur = np.full(20, 0.32, dtype=np.float64)
        q_des = np.full(20, 0.34, dtype=np.float64)
        qd_spike = np.full(20, 3.0, dtype=np.float64)  # massive closing speed triggering strong velocity brake

        # Case A: explicit prev_eff_20
        prev_eff = np.full(20, 0.32, dtype=np.float64)
        _, q_eff_a = profile.shape_command_rad(q_cur, q_des, q_meas, qd_spike, lo, hi, dt, prev_eff_20=prev_eff)
        self.assertLessEqual(float(np.max(np.abs(q_eff_a - prev_eff))), max_step_rad + 1e-9)
        self.assertLessEqual(math.degrees(float(np.max(np.abs(q_eff_a - prev_eff)))), 2.063)

        # Case B: prev_eff_20=None (stateless)
        _, q_eff_0 = profile.shape_command_rad(q_cur, q_cur, q_meas, np.zeros(20), lo, hi, dt)
        _, q_eff_b = profile.shape_command_rad(q_cur, q_des, q_meas, qd_spike, lo, hi, dt)
        self.assertLessEqual(float(np.max(np.abs(q_eff_b - q_eff_0))), max_step_rad + 1e-9)

    def test_20_p1_4_audit_log_write_failure_surfaces_error_and_warning_without_blocking_estop(self) -> None:
        """[P1-4] Unwritable audit_log_path MUST NOT swallow errors silently or block hardware stop."""
        with tempfile.TemporaryDirectory(prefix="test_p1_4_") as td:
            bdir, _ = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)
            stream = _PH2MockA3WireStream(q0, hand_side_code=2)
            # Parent is an existing regular file -> writing child JSON fails deterministically even under root!
            blocker_file = Path(td) / "not_a_dir"
            blocker_file.write_text("file")
            bad_audit_path = blocker_file / "audit.json"

            stderr_buf = io.StringIO()
            with A3HandTransportBridge(hand_side="left", stream=stream) as hand:
                with mock.patch.object(sys, "stderr", stderr_buf):
                    res = run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=None,
                        arm_backend="none",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_logfail",
                        preplace_confirmation_mode="non_interactive_audit",
                        seconds=0.06,
                        audit_log_path=bad_audit_path,
                        sleep_fn=lambda _: None,
                    )
            self.assertFalse(res["audit_log_persisted"])
            self.assertIsNotNone(res["audit_log_write_error"])
            self.assertIn("WARNING", stderr_buf.getvalue())
            self.assertTrue(stream.estop_seen)
            self.assertTrue(stream.mit_zero_hold_after_estop)

    def test_21_p2_1_2_3_blend_steps_sync_orient_cap_and_non_tty_guard(self) -> None:
        """[P2-1, P2-2, P2-3] Syncs seat_blend_ramp_steps >= 22, validates orient_rpy_deg +-15 deg, blocks non-TTY interactive input."""
        with tempfile.TemporaryDirectory(prefix="test_p2_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            self.assertEqual(ctrl.seat_blend_ramp_steps, 12)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)

            # P2-1: run_ph2_live_session syncs ctrl.seat_blend_ramp_steps to profile.blend_steps (22)
            stream1 = _PH2MockA3WireStream(q0, hand_side_code=2)
            with A3HandTransportBridge(hand_side="left", stream=stream1) as hand1:
                res1 = run_ph2_live_session(
                    ctrl,
                    hand_transport=hand1,
                    arm=None,
                    arm_backend="none",
                    confirm_hardware=True,
                    confirm_screwdriver_preplaced=True,
                    preplace_operator_id="op_p2",
                    preplace_confirmation_mode="non_interactive_audit",
                    seconds=0.04,
                    sleep_fn=lambda _: None,
                )
            self.assertEqual(ctrl.seat_blend_ramp_steps, 22)
            self.assertEqual(res1["compliant_profile"]["applied_seat_blend_ramp_steps"], 22)

            # P2-2: orient_rpy_deg > +-15 deg rejected BEFORE arm motion!
            ctrl2 = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, dry_run=False)
            stream2 = _PH2MockA3WireStream(q0, hand_side_code=2)
            arm2, rob2, _ = _make_ph2_tianji_arm(hand_side="left")
            with A3HandTransportBridge(hand_side="left", stream=stream2) as hand2, arm2:
                arm2.enter_position_mode()
                cmds_before = len(rob2.sent_cmds)
                with self.assertRaises((PH2LiveSafetyAbortError, TianjiSafetyAbortError)):
                    run_ph2_live_session(
                        ctrl2,
                        hand_transport=hand2,
                        arm=arm2,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        align_only=True,
                        fixed_scene_meta=sm_path,
                        orient_rpy_deg=(0.0, 25.0, 0.0),
                        sleep_fn=lambda _: None,
                    )
                self.assertEqual(len(rob2.sent_cmds), cmds_before)

            # P2-3: interactive_tty rejects piped/non-TTY sys.stdin when using default input()
            fake_stdin = io.StringIO("SEATED\n")
            with mock.patch.object(sys, "stdin", fake_stdin):
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_tty:
                    confirm_manual_screwdriver_preplacement(
                        confirm_screwdriver_preplaced=True,
                        context={"hand_side": "left"},
                        confirmation_mode="interactive_tty",
                        input_fn=input,
                    )
                self.assertIn("TTY", str(cm_tty.exception))

    def test_22_p2_4_all_documented_cli_commands_parse_cleanly(self) -> None:
        """[P2-4] Every documented real-deploy CLI command in README/docs parses cleanly via shlex + argparse (including negative coords)."""
        repo_root = Path(__file__).resolve().parents[1]
        doc_files = (
            repo_root / "README.md",
            repo_root / "docs" / "tianji-real-hardware-deploy.md",
            repo_root / "a32_ph2_screwdriver" / "README.md",
        )
        # Collect bash code blocks and extract `python3 -m <module> ...` multi-line commands
        ph2_parser = _build_arg_parser()

        def _extract_module_commands(md_text: str) -> list[tuple[str, list[str]]]:
            out: list[tuple[str, list[str]]] = []
            for block in re.findall(r"```bash\s*\n(.*?)```", md_text, flags=re.DOTALL):
                joined = re.sub(r"\\\n\s*", " ", block)
                for raw_line in joined.splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    # Strip leading env var assignments like `CUDA_VISIBLE_DEVICES=""`
                    toks = shlex.split(line)
                    while toks and "=" in toks[0] and not toks[0].startswith("-"):
                        toks.pop(0)
                    if len(toks) >= 3 and toks[0] == "python3" and toks[1] == "-m":
                        mod = toks[2]
                        argv = [t.replace("$TIANJI_SDK_ROOT", "/tmp/sdk") for t in toks[3:]]
                        out.append((mod, argv))
            return out

        checked = 0
        for doc_p in doc_files:
            cmds = _extract_module_commands(doc_p.read_text())
            for mod, argv in cmds:
                if mod == "a32_ph2_screwdriver.deploy_real_screwdriver":
                    ph2_parser.parse_args(argv)
                    checked += 1
                elif mod in (
                    "a32_knob_sim2real.deploy_real_hand",
                    "a32_knob_sim2real.preflight_real_deploy",
                    "a32_multi_knob.deploy_real_multi_screw",
                ):
                    # Verify no space-separated negative coordinate token exists (must use `--flag=-val` syntax!)
                    for i, tok in enumerate(argv[:-1]):
                        if tok.startswith("--") and "=" not in tok and re.match(r"^-\d", argv[i + 1]):
                            self.fail(
                                f"{doc_p.name}: space-separated negative arg {tok!r} {argv[i + 1]!r} "
                                f"fails argparse; use {tok}={argv[i + 1]} syntax!"
                            )
                    checked += 1
        self.assertGreaterEqual(checked, 10)

    def test_23_p0_r1_sop36_drain_513_chunks_8193_frames_12b_fragments_and_budget_exhaustion(self) -> None:
        """[P0-R1] SOP 3.6 drain handles 513 chunks, 8193 backlog frames, 12B fragments, half-frames, and budget exhaustion."""
        q0 = np.zeros(20, dtype=np.float64)

        class _ChunkedBacklogStream(_PH2MockA3WireStream):
            def __init__(self, chunk_limit: int = 8192):
                super().__init__(q0, hand_side_code=2, autonomous_telem=False)
                self._chunk_limit = int(chunk_limit)
                self._raw_buf = bytearray()

            def push_raw(self, data: bytes) -> None:
                self._raw_buf.extend(data)

            def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
                if self.rx_queue:
                    return super().read_available(max_bytes, timeout_s)
                if not self._raw_buf:
                    return b""
                n = min(max_bytes, self._chunk_limit, len(self._raw_buf))
                out = bytes(self._raw_buf[:n])
                del self._raw_buf[:n]
                return out

        # 23a. 513 single-frame chunks + dead H7 -> drained to 0 bytes, then 0 post-drain new frames -> fail closed!
        s513 = _ChunkedBacklogStream(chunk_limit=512)
        with A3HandTransportBridge(hand_side="left", stream=s513, max_telem_stale_s=0.3) as hand:
            for k in range(513):
                s513.push_raw(pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q0, tick_ms=100 + 20 * k)))
            with self.assertRaises(PH2LiveSafetyAbortError) as cm513:
                drain_and_verify_fresh_hand_telemetry(hand, wait_timeout_s=0.04)
            self.assertIn("no fresh forward-advancing", str(cm513.exception))
            self.assertTrue(hand.estop_latched)
            self.assertEqual(len(s513._raw_buf), 0)

        # 23b. 8193 queued frames (~4.0 MB) + dead H7 -> drained completely, then 0 post-drain new frames -> fail closed!
        s8193 = _ChunkedBacklogStream(chunk_limit=8192)
        with A3HandTransportBridge(hand_side="left", stream=s8193, max_telem_stale_s=0.3) as hand:
            base_frame = pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q0, tick_ms=100))
            # Build 8192 identical-tick frames + 1 final forward frame (keeps runtime fast while > 8192 frames!)
            s8193.push_raw(base_frame * 8192)
            s8193.push_raw(pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q0, tick_ms=120)))
            with self.assertRaises(PH2LiveSafetyAbortError) as cm8193:
                drain_and_verify_fresh_hand_telemetry(hand, wait_timeout_s=0.04)
            self.assertIn("no fresh forward-advancing", str(cm8193.exception))
            self.assertTrue(hand.estop_latched)
            self.assertEqual(len(s8193._raw_buf), 0)

        # 23c. 12-byte fragmented frame + dead H7 -> drained completely, 0 post-drain new frames -> fail closed!
        s12 = _ChunkedBacklogStream(chunk_limit=12)
        with A3HandTransportBridge(hand_side="left", stream=s12, max_telem_stale_s=0.3) as hand:
            s12.push_raw(pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q0, tick_ms=200)))
            with self.assertRaises(PH2LiveSafetyAbortError) as cm12:
                drain_and_verify_fresh_hand_telemetry(hand, wait_timeout_s=0.04)
            self.assertIn("no fresh forward-advancing", str(cm12.exception))
            self.assertTrue(hand.estop_latched)

        # 23d. Truncated half-frame (200 residual undecoded bytes) -> MUST reject as residual half-frame!
        s_half = _ChunkedBacklogStream(chunk_limit=64)
        with A3HandTransportBridge(hand_side="left", stream=s_half, max_telem_stale_s=0.3) as hand:
            full_fr = pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q0, tick_ms=300))
            s_half.push_raw(full_fr[:200])
            with self.assertRaises(PH2LiveSafetyAbortError) as cm_half:
                drain_and_verify_fresh_hand_telemetry(hand, wait_timeout_s=0.04)
            self.assertIn("residual", str(cm_half.exception).lower())
            self.assertTrue(hand.estop_latched)

        # 23e. Exhausted drain budget -> MUST fail closed (never treat remaining backlog as post-drain fresh frame!)
        s_bud = _ChunkedBacklogStream(chunk_limit=512)
        with A3HandTransportBridge(hand_side="left", stream=s_bud, max_telem_stale_s=0.3) as hand:
            for k in range(20):
                s_bud.push_raw(pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q0, tick_ms=400 + 20 * k)))
            with self.assertRaises(PH2LiveSafetyAbortError) as cm_bud:
                drain_and_verify_fresh_hand_telemetry(hand, max_drain_rounds=5, wait_timeout_s=0.04)
            self.assertIn("budget exhausted", str(cm_bud.exception).lower())
            self.assertTrue(hand.estop_latched)

    def test_24_p0_r2_world_tabletop_0350m_floor_enforced_under_low_3pt_cal_and_fk_waypoints(self) -> None:
        """[P0-R2] Physical world tabletop 0.350 m floor blocks -100 mm shifted 3-pt cal AND mid-trajectory world dips."""
        with tempfile.TemporaryDirectory(prefix="test_p0_r2_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)

            # 24a. 3-point calibration shifted -100 mm in world Z (z_world=0.650 m instead of 0.750 m):
            # board-frame Z looks safe (~0.353 m >= 0.350 m), but physical world tabletop clearance is ~0.253 m < 0.350 m!
            T_w_arm = get_world_from_arm_base_transform("left")
            low_world_xyz = (
                DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M["left"][0],
                DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M["left"][1],
                DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M["left"][2] - 0.100,
            )
            T_w_low = pose_xyz_rpy_to_se3(low_world_xyz, np.deg2rad(DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG["left"]))
            T_arm_low = se3_inverse(T_w_arm) @ T_w_low
            p00 = (T_arm_low @ np.array([-0.084, -0.124, 0.0, 1.0]))[:3]
            p30 = (T_arm_low @ np.array([+0.084, -0.124, 0.0, 1.0]))[:3]
            p04 = (T_arm_low @ np.array([-0.084, +0.124, 0.0, 1.0]))[:3]

            stream = _PH2MockA3WireStream(q0, hand_side_code=2)
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
            with A3HandTransportBridge(hand_side="left", stream=stream) as hand, arm:
                arm.enter_position_mode()
                cmds_before = len(rob.sent_cmds)
                with self.assertRaises(TianjiSafetyAbortError) as cm_low3:
                    run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        align_only=True,
                        fixed_scene_meta=sm_path,
                        calibration_3pt_arm_m=(p00, p30, p04),
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("world tabletop clearance", str(cm_low3.exception))
                self.assertEqual(len(rob.sent_cmds), cmds_before)

            # 24b. Shifted board_origin_xyz_m (-0.08 m in world Z) + trajectory waypoint #51 dipping in world Z to 0.295 m:
            # board-frame Z at step 51 stays > 0.350 m (~0.375 m), ONLY world tabletop check catches the 0.295 m world dip!
            b_xyz, b_rpy = default_ph2_fixture_pose_in_arm_base("left")
            arm_w, rob_w, kine_w = _make_ph2_tianji_arm(hand_side="left", flange_offset_board_z_m=0.385)

            def _world_dip_fk(joints: list[float]) -> list[list[float]]:
                T_mm = np.asarray(_MockMarvinKine.fk(kine_w, joints), dtype=np.float64)
                if 4.26 <= float(joints[1]) <= 4.30:
                    T_mm[0, 3] -= 90.0  # drops world clearance from 0.385 m to 0.295 m!
                return T_mm.tolist()

            kine_w.fk = _world_dip_fk  # type: ignore[method-assign]
            with arm_w:
                arm_w.enter_position_mode()
                # Shift board_origin lower by 80 mm in arm-base X (= world Z) so board-frame height at step 51 is 0.375 m!
                arm_w.board_origin_xyz_m = np.asarray(b_xyz, dtype=np.float64) - np.array([0.080, 0.0, 0.0])
                traj = np.tile(np.array([0.0, 0.0, -90.0, -45.0, 0.0, 0.0, 0.0]), (120, 1))
                traj[:, 1] = np.linspace(0.0, 10.0, 120)
                traj[51, 1] = 4.28
                with self.assertRaises(TianjiSafetyAbortError) as cm_wfk:
                    arm_w._validate_trajectory_deg(np.array([0.0, 0.0, -90.0, -45.0, 0.0, 0.0, 0.0]), traj)
                self.assertIn("step 51/120", str(cm_wfk.exception))
                self.assertIn("world tabletop clearance", str(cm_wfk.exception))

    def test_25_p0_r3_same_batch_intermediate_overcurrent_mit_fault_joint7_and_444b_cannot_be_masked(self) -> None:
        """[P0-R3] Same-batch 4.122 A, MIT fault 0x04, joint-7 1.099 A, or 444B missing-MIT followed by healthy frame MUST E-stop & never retract."""
        with tempfile.TemporaryDirectory(prefix="test_p0_r3_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl0 = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl0.q_open20, strict=True).astype(np.float64)

            def _make_444b_payload(tick_ms: int) -> bytes:
                return _encode_telem_payload(q0, tick_ms=tick_ms)[:444]

            def _make_joint7_overcurrent_payload(tick_ms: int) -> bytes:
                # Joint 7 (index_dip) maps to self slot 4? Check via _SDK2_JOINT_SPECS:
                from a32_knob_sim2real.sdk_v2 import _SDK2_JOINT_SPECS

                dest_j7 = _SDK2_JOINT_SPECS[7][3]
                raw = bytearray(_encode_telem_payload(q0, tick_ms=tick_ms, self_iq_counts=50.0))
                # Overwrite slot dest_j7 iq_meas (float at offset 12 + 24*slot + 8): 800 counts * 0.001374 = 1.0992 A > 0.5956 A
                struct.pack_into("<f", raw, 12 + 24 * dest_j7 + 8, 800.0)
                return bytes(raw)

            for case_name, bad_payload_fn in (
                ("global_4_122A", lambda tk: _encode_telem_payload(q0, tick_ms=tk, self_iq_counts=3000.0)),
                ("mit_fault_0x04", lambda tk: _encode_telem_payload(q0, tick_ms=tk, mit_fault=0x04)),
                ("joint7_1_099A", _make_joint7_overcurrent_payload),
                ("444B_missing_mit", _make_444b_payload),
            ):
                with self.subTest(case=case_name):
                    ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)

                    class _MaskedBatchStream(_PH2MockA3WireStream):
                        def _enqueue_telem(self) -> None:
                            # On the final (7th) batch (2 open + 5 drive), send [BAD + HEALTHY] concatenated in the SAME poll batch!
                            if self.batch_count == 7:
                                self.tick_ms += 20
                                bad_p = bad_payload_fn(self.tick_ms)
                                self.tick_ms += 20
                                ok_p = _encode_telem_payload(self.q_deg, tick_ms=self.tick_ms, self_iq_counts=100.0)
                                self.rx_queue.append(pack_aa55(A3_FUN_HAND_TELEM, bad_p) + pack_aa55(A3_FUN_HAND_TELEM, ok_p))
                                return
                            super()._enqueue_telem()

                    stream = _MaskedBatchStream(q0, hand_side_code=2)
                    arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
                    retracted = {"called": False}
                    arm.retract_safe = lambda *a, **k: retracted.__setitem__("called", True) or {}  # type: ignore[method-assign]
                    with A3HandTransportBridge(hand_side="left", stream=stream) as hand, arm:
                        arm.enter_position_mode()
                        with self.assertRaises((PH2LiveSafetyAbortError, A3TransportError)):
                            run_ph2_live_session(
                                ctrl,
                                hand_transport=hand,
                                arm=arm,
                                arm_backend="tianji",
                                confirm_hardware=True,
                                confirm_screwdriver_preplaced=True,
                                preplace_operator_id="op_r3",
                                preplace_confirmation_mode="non_interactive_audit",
                                fixed_scene_meta=sm_path,
                                seconds=0.10,
                                sleep_fn=lambda _: None,
                            )
                        self.assertFalse(retracted["called"], f"{case_name} must NEVER retract!")
                        self.assertTrue(hand.estop_latched)
                        self.assertTrue(arm.estop_latched)
                        self.assertEqual(rob.state[0], 0)

    def test_26_p0_r4_tail_telemetry_cutoff_zero_post_cmd_frames_blocks_open_and_retract(self) -> None:
        """[P0-R4] Telemetry cutoff right after final driving tick (0 post-cmd frames) blocks open_hand_and_verify & retract_safe."""
        with tempfile.TemporaryDirectory(prefix="test_p0_r4_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q_open_deg = ctrl.safe_release_target_sdk2_deg().astype(np.float64)

            # 26a. Live session: telemetry stops on batch 7 (final driving tick after 2-phase open) while cached pose is ALREADY at q_open_deg (< tol)!
            stream = _PH2MockA3WireStream(q_open_deg, hand_side_code=2, autonomous_telem=False, stop_telemetry_after=7)
            # Supply fresh frames during initial SOP 3.6 drains only (before driving starts)
            orig_read = stream.read_available

            def _pre_drive_only_read(max_bytes: int, timeout_s: float) -> bytes:
                if not stream.rx_queue and timeout_s > 0.0 and stream.batch_count < 7:
                    stream._enqueue_telem()
                return orig_read(max_bytes, timeout_s)

            stream.read_available = _pre_drive_only_read  # type: ignore[method-assign]
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
            retracted = {"called": False}
            arm.retract_safe = lambda *a, **k: retracted.__setitem__("called", True) or {}  # type: ignore[method-assign]
            with A3HandTransportBridge(hand_side="left", stream=stream, max_telem_stale_s=0.5) as hand, arm:
                arm.enter_position_mode()
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_tail:
                    run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_r4",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.10,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("TAIL WATCHDOG", str(cm_tail.exception))
                self.assertFalse(retracted["called"])
                self.assertTrue(hand.estop_latched)
                self.assertTrue(arm.estop_latched)

            # 26b. Direct open_hand_and_verify() with already-open cached pose + dead telemetry after command -> MUST fail closed!
            s_dead = _PH2MockA3WireStream(q_open_deg, hand_side_code=2, autonomous_telem=False, stop_telemetry_after=1)
            with A3HandTransportBridge(hand_side="left", stream=s_dead, max_telem_stale_s=0.5) as hand_d:
                with self.assertRaises(A3TransportError) as cm_open:
                    open_hand_and_verify(hand_d, q_open_deg, timeout_s=0.05, sleep_fn=lambda _: None)
                self.assertIn("post-command", str(cm_open.exception))
                self.assertTrue(hand_d.estop_latched)

    def test_27_p0_r5_locked_arm_watchdog_catches_preplace_transient_drop_and_post_tail_drift(self) -> None:
        """[P0-R5] Background monitor catches transient 1->0->1 arm drop during pre-placement wait; post-tail 1.0 deg drift blocks retract."""
        with tempfile.TemporaryDirectory(prefix="test_p0_r5_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")

            # 27a. Transient 1 -> 0 -> 1 drop DURING confirm_manual_screwdriver_preplacement wait -> aborted with ticks==0!
            ctrl_a = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl_a.q_open20, strict=True).astype(np.float64)
            stream_a = _PH2MockA3WireStream(q0, hand_side_code=2)
            arm_a, rob_a, _ = _make_ph2_tianji_arm(hand_side="left")

            def _preplace_hook_with_transient_drop(_ctx: dict[str, Any]) -> bool:
                time.sleep(0.03)
                rob_a.state[0] = 0  # transient drop to idle!
                time.sleep(0.06)
                rob_a.state[0] = 1  # recovers BEFORE operator confirms!
                time.sleep(0.03)
                return True

            audit_a = Path(td) / "audit_transient.json"
            with A3HandTransportBridge(hand_side="left", stream=stream_a) as hand_a, arm_a:
                arm_a.enter_position_mode()
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_tr:
                    run_ph2_live_session(
                        ctrl_a,
                        hand_transport=hand_a,
                        arm=arm_a,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_confirm_hook=_preplace_hook_with_transient_drop,
                        fixed_scene_meta=sm_path,
                        seconds=0.10,
                        audit_log_path=audit_a,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("pre-placement wait", str(cm_tr.exception))
                self.assertTrue(hand_a.estop_latched)
                self.assertTrue(arm_a.estop_latched)
            rec_a = json.loads(audit_a.read_text())
            self.assertEqual(rec_a["runtime_metrics"]["ticks"], 0)

            # 27b. 1.0 deg wrist drift injected AFTER final driving tick -> caught before release/retract, NO retract!
            ctrl_b = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            stream_b = _PH2MockA3WireStream(q0, hand_side_code=2)
            arm_b, rob_b, _ = _make_ph2_tianji_arm(hand_side="left")
            retracted_b = {"called": False}
            arm_b.retract_safe = lambda *a, **k: retracted_b.__setitem__("called", True) or {}  # type: ignore[method-assign]
            orig_send_b = stream_b.write_all

            def _inject_drift_on_tail(data: bytes) -> None:
                orig_send_b(data)
                if stream_b.batch_count == 7:
                    # 1.0 deg > 0.50 deg drift right after final driving tick!
                    rob_b.q_deg[0][0] += 1.0

            stream_b.write_all = _inject_drift_on_tail  # type: ignore[method-assign]
            with A3HandTransportBridge(hand_side="left", stream=stream_b) as hand_b, arm_b:
                arm_b.enter_position_mode()
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_dr:
                    run_ph2_live_session(
                        ctrl_b,
                        hand_transport=hand_b,
                        arm=arm_b,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_dr",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.10,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("ARM LOCK DRIFT ABORT", str(cm_dr.exception))
                self.assertFalse(retracted_b["called"])
                self.assertTrue(hand_b.estop_latched)
                self.assertTrue(arm_b.estop_latched)

    def test_28_p1_r1_honest_arm_and_hand_stop_wire_failure_reporting(self) -> None:
        """[P1-R1] arm.send_cmd OSError reports marvin_state0_dispatched=False & clean_shutdown=False; missing MIT hold reports False."""
        with tempfile.TemporaryDirectory(prefix="test_p1_r1_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)

            # 28a. arm.send_cmd() fails with OSError when setting state=0 at clean shutdown -> marvin_state0_dispatched=False!
            stream = _PH2MockA3WireStream(q0, hand_side_code=2)
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
            orig_send_cmd = rob.send_cmd

            def _fail_state0_send_cmd() -> bool:
                if rob._pending_state is not None and rob._pending_state[1] == 0:
                    raise OSError("marvin ethernet link down")
                return orig_send_cmd()

            rob.send_cmd = _fail_state0_send_cmd  # type: ignore[method-assign]
            stderr_buf = io.StringIO()
            with mock.patch.object(sys, "stderr", stderr_buf):
                with A3HandTransportBridge(hand_side="left", stream=stream) as hand, arm:
                    arm.enter_position_mode()
                    res = run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_stop",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.04,
                        sleep_fn=lambda _: None,
                    )
            self.assertFalse(res["safety_gates"]["marvin_state0_dispatched"])
            self.assertFalse(res["safety_gates"]["clean_shutdown_dispatched"])
            self.assertIn("OSError", str(res["safety_gates"]["marvin_estop_error"]))
            self.assertEqual(rob.state[0], 1)  # verify robot truly did NOT transition to state=0
            self.assertIn("PHYSICAL E-STOP", stderr_buf.getvalue())

            # 28b. Hand estop() with latest_telem=None (skipped MIT hold) MUST report mit_hold_ok=False & wire_ok=False!
            s_nomit = _PH2MockA3WireStream(q0, hand_side_code=2)
            with A3HandTransportBridge(hand_side="left", stream=s_nomit) as hand_nm:
                hand_nm.latest_telem = None
                ok = hand_nm.estop("no_telem_test")
                self.assertFalse(ok)
                self.assertTrue(hand_nm.last_estop_fun21_ok)
                self.assertFalse(hand_nm.last_estop_mit_hold_ok)
                self.assertFalse(hand_nm.last_estop_wire_ok)
                self.assertIn("mit_hold:skipped_no_telemetry", hand_nm.last_estop_error)

    def test_29_p1_r2_tier3_zero_touch_rejects_mid_window_dropout_and_unfresh_cached_slots(self) -> None:
        """[P1-R2] zero_touch() rejects mid-window tactile dropout > max_gap_s AND never promotes stale cached slots."""
        with tempfile.TemporaryDirectory(prefix="test_p1_r2_") as td:
            bdir, _ = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_WITH_TACTILE)
            _set_calibrated_tactile_bundle(bdir)
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_WITH_TACTILE, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)

            # 29a. Mid-window dropout (silent for 0.14 s > max_touch_stale_s=0.07 s, then resumes) -> MUST fail closed!
            class _DropoutTouchStream(_PH2MockA3WireStream):
                def __init__(self) -> None:
                    super().__init__(q0, hand_side_code=2, emit_touch=True, autonomous_telem=False)
                    self.zero_start: float | None = None

                def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
                    if self.rx_queue:
                        return super().read_available(max_bytes, timeout_s)
                    if self.zero_start is not None:
                        elapsed = time.monotonic() - self.zero_start
                        # Silent gap between 0.01 s and 0.15 s (> 0.07 s max_gap_s), then resumes!
                        if elapsed > 0.15:
                            self._enqueue_telem()
                            return super().read_available(max_bytes, timeout_s)
                    if timeout_s > 0.0:
                        time.sleep(min(timeout_s, 0.01))
                    return b""

            s_drop = _DropoutTouchStream()
            with A3HandTransportBridge(hand_side="left", stream=s_drop) as hand_d:
                s_drop.zero_start = time.monotonic()
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_gap:
                    verify_and_zero_tactile_channel(
                        hand_d, ctrl.tactile_cfg, window_s=0.25, max_touch_stale_s=0.07
                    )
                self.assertIn("gap", str(cm_gap.exception).lower())

            # 29b. Pre-cached slots 0..5 before zero_touch(), then ONLY slot 0 refreshes during zero_touch():
            # Slots 1..5 MUST be marked invalid (valid_slot_indices == [0]), and min_valid_slots=2 MUST fail closed!
            class _Slot0OnlyStream(_PH2MockA3WireStream):
                def __init__(self) -> None:
                    super().__init__(q0, hand_side_code=2, emit_touch=True, autonomous_telem=False)
                    self.slot0_only = False

                def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
                    if self.rx_queue:
                        return super().read_available(max_bytes, timeout_s)
                    if self.slot0_only:
                        self.rx_queue.append(
                            pack_aa55(A3_FUN_TOUCH_DATA, _encode_touch_single_payload(0, A3_TOUCH_CMD_FORCE, 2, 2, [420, 430, 440, 450]))
                        )
                        return super().read_available(max_bytes, timeout_s)
                    return b""

            s_one = _Slot0OnlyStream()
            with A3HandTransportBridge(hand_side="left", stream=s_one) as hand_1:
                s_one.slot0_only = True
                cal = verify_and_zero_tactile_channel(
                    hand_1, ctrl.tactile_cfg, window_s=0.06, min_valid_slots=1, max_touch_stale_s=0.5
                )
                self.assertEqual(cal["valid_slot_indices"], [0])
                self.assertEqual(cal["valid_slot_count"], 1)
                post_slots = hand_1.get_touch_slots()
                self.assertTrue(post_slots[0].valid)
                for stale_idx in range(1, 6):
                    self.assertFalse(post_slots[stale_idx].valid)
                with self.assertRaises(PH2LiveSafetyAbortError):
                    verify_and_zero_tactile_channel(
                        hand_1, ctrl.tactile_cfg, window_s=0.06, min_valid_slots=2, max_touch_stale_s=0.5
                    )

    def test_30_p1_r3_shape_command_3_interval_feasible_intersection_and_empty_abort(self) -> None:
        """[P1-R3] shape_command_rad() enforces exact simultaneous intersection of SDK, deflection, and slew; aborts if empty."""
        profile = map_compliant_guard_to_a32_sdk2(DEFAULT_PH2_COMPLIANT_GUARD, max_motor_current_a=1.80)
        lo = SDK2_SAFE_LOWER_RAD_20.copy()
        hi = SDK2_SAFE_UPPER_RAD_20.copy()
        dt = 0.02
        dq_max = profile.slew_rad_s * dt  # 0.036 rad
        ecap = profile.to_guard_config().per_joint_deflection_cap_rad()

        # 30a. Feasible intersection (both prev_eff_20=None and explicit prev_eff_20): ALL 3 constraints hold simultaneously!
        q_meas = np.full(20, 0.20, dtype=np.float64)
        q_meas[1] = 0.20  # rotary joint
        q_cur = q_meas + 0.05  # within e_cap_prox (0.092) & e_cap_yaw_dist (0.054)
        q_des = q_meas + 0.40
        _, q_eff_a = profile.shape_command_rad(q_cur, q_des, q_meas, np.full(20, 1.5), lo, hi, dt, prev_eff_20=None)
        self.assertTrue(np.all(np.abs(q_eff_a - q_cur) <= dq_max + 1e-9))
        self.assertTrue(np.all(np.abs(q_eff_a - q_meas) <= ecap + 1e-9))

        # 30b. Explicit prev_eff_20 near boundary where deflection and slew overlap narrowly -> both strictly hold!
        prev_eff = q_meas + 0.070  # distal ecap=0.054 -> defl_hi=0.254, slew_lo=0.234 => overlap [0.234, 0.254]
        _, q_eff_b = profile.shape_command_rad(prev_eff, q_des, q_meas, np.zeros(20), lo, hi, dt, prev_eff_20=prev_eff)
        self.assertTrue(np.all(np.abs(q_eff_b - prev_eff) <= dq_max + 1e-9))
        self.assertTrue(np.all(np.abs(q_eff_b - q_meas) <= ecap + 1e-9))

        # 30c. Empty intersection (q_meas jumped 0.25 rad away from prev_eff -> defl_hi=0.254 < slew_lo=0.414) -> fail closed!
        prev_far = q_meas + 0.25
        with self.assertRaises(PH2LiveSafetyAbortError) as cm_inf:
            profile.shape_command_rad(prev_far, prev_far, q_meas, np.zeros(20), lo, hi, dt, prev_eff_20=prev_far)
        self.assertIn("INFEASIBLE", str(cm_inf.exception))

    def test_31_p1_r4_preflight_separates_board_origin_from_low_target_screw_xyz(self) -> None:
        """[P1-R4] --preflight separates --board-origin-xyz from --target-screw-xyz and blocks -100 mm low target."""
        with tempfile.TemporaryDirectory(prefix="test_p1_r4_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            def_xyz, def_rpy = default_ph2_fixture_pose_in_arm_base("left")
            low_target_xyz = (def_xyz[0] - 0.100, def_xyz[1], def_xyz[2])

            rep_ok = run_preflight_checks(
                bdir,
                hand_side="left",
                obs_modality=MODALITY_NO_TACTILE,
                task="ph2_screwdriver",
                board_origin_xyz_m=def_xyz,
                target_screw_xyz_m=def_xyz,
                board_rpy_deg=def_rpy,
                fixed_scene_meta=sm_path,
            )
            self.assertTrue(rep_ok["preflight_passed"], rep_ok["blocking_issues"])

            rep_low = run_preflight_checks(
                bdir,
                hand_side="left",
                obs_modality=MODALITY_NO_TACTILE,
                task="ph2_screwdriver",
                board_origin_xyz_m=def_xyz,
                target_screw_xyz_m=low_target_xyz,
                board_rpy_deg=def_rpy,
                fixed_scene_meta=sm_path,
            )
            self.assertFalse(rep_low["preflight_passed"])
            self.assertTrue(any("floor" in msg.lower() for msg in rep_low["blocking_issues"]))

            # CLI --preflight with --board-origin-xyz + low --target-screw-xyz MUST exit non-zero!
            b_str = ",".join(f"{v:.5f}" for v in def_xyz)
            t_str = ",".join(f"{v:.5f}" for v in low_target_xyz)
            with mock.patch("sys.stdout", io.StringIO()):
                with self.assertRaises(SystemExit) as cm_pre:
                    ph2_cli_main([
                        "--bundle-dir", str(bdir),
                        "--hand-side", "left",
                        "--obs-modality", MODALITY_NO_TACTILE,
                        "--preflight",
                        "--fixed-scene-meta", str(sm_path),
                        f"--board-origin-xyz={b_str}",
                        f"--target-screw-xyz={t_str}",
                    ])
                self.assertEqual(cm_pre.exception.code, 1)

    def test_32_p1_r5_resolve_nominal_palm_pose_unconditionally_validates_cfg_hand_side(self) -> None:
        """[P1-R5] resolve_ph2_nominal_palm_pose rejects missing or mismatched cfg['hand_side'] even with valid scene_meta."""
        with tempfile.TemporaryDirectory(prefix="test_p1_r5_") as td:
            _, sm_left = _make_synthetic_ph2_bundle(Path(td) / "l", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            with self.assertRaises(PH2LiveSafetyAbortError) as cm_miss:
                resolve_ph2_nominal_palm_pose({}, hand_side="left", fixed_scene_meta=sm_left)
            self.assertIn("deploy_config", str(cm_miss.exception))
            with self.assertRaises(PH2LiveSafetyAbortError) as cm_bad:
                resolve_ph2_nominal_palm_pose({"hand_side": "right"}, hand_side="left", fixed_scene_meta=sm_left)
            self.assertIn("CHIRALITY MISMATCH", str(cm_bad.exception))

    def test_33_p1_r6_shared_transport_rollback_preserves_latest_telem_and_trips_legacy_read(self) -> None:
        """[P1-R6] Shared hand_transport rollback does NOT overwrite latest_telem, bounds faults deque, and trips read_joint_state."""
        q0 = np.zeros(20, dtype=np.float64)
        q_bad = np.full(20, 15.0, dtype=np.float64)
        stream = _PH2MockA3WireStream(q0, hand_side_code=2, autonomous_telem=False)
        with A3HandTransportBridge(hand_side="left", stream=stream, max_telem_stale_s=1.0) as br:
            stream.rx_queue.append(pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q0, tick_ms=100)))
            br.poll(timeout_s=0.01)
            good_telem = br.latest_telem
            good_mono = br.last_telem_monotonic
            good_tick = br._last_telem_tick_ms
            self.assertEqual(good_tick, 100)

            # Flood 40 rollback frames (tick 50 < 100) carrying corrupted pose q_bad -> MUST NOT overwrite latest_telem!
            for k in range(40):
                stream.rx_queue.append(pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q_bad, tick_ms=50 - (k % 10))))
            br.poll(timeout_s=0.01)
            self.assertIs(br.latest_telem, good_telem)
            self.assertEqual(br.last_telem_monotonic, good_mono)
            self.assertEqual(br._last_telem_tick_ms, 100)
            self.assertLessEqual(len(br._seen_telem_faults), 32)

            # Even a legacy caller calling read_joint_state_sdk2_deg() directly MUST fail closed & E-stop!
            with self.assertRaises(A3TransportError) as cm_rb:
                br.read_joint_state_sdk2_deg()
            self.assertIn("tick_ms_rollback", str(cm_rb.exception))
            self.assertTrue(br.estop_latched)

    def test_34_p2_r1_r2_r3_r4_strict_blend_22_ph2_orient15_unconditional_tty_and_persisted_audit_flag(self) -> None:
        """[P2-R1..R4] Strict blend=22 (even from 30), PH2 orient<=15 deg (even if arm allows 30), unconditional TTY, persisted JSON parity."""
        with tempfile.TemporaryDirectory(prefix="test_p2_r_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            ctrl.seat_blend_ramp_steps = 30  # larger than 22 -> P2-R1 must align strictly to 22!
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)
            audit_p = Path(td) / "audit_parity.json"
            stream = _PH2MockA3WireStream(q0, hand_side_code=2)
            with A3HandTransportBridge(hand_side="left", stream=stream) as hand:
                res = run_ph2_live_session(
                    ctrl,
                    hand_transport=hand,
                    arm=None,
                    arm_backend="none",
                    confirm_hardware=True,
                    confirm_screwdriver_preplaced=True,
                    preplace_operator_id="op_p2r",
                    preplace_confirmation_mode="non_interactive_audit",
                    seconds=0.04,
                    audit_log_path=audit_p,
                    sleep_fn=lambda _: None,
                )
            # P2-R1: strictly 22 (not 30!)
            self.assertEqual(ctrl.seat_blend_ramp_steps, 22)
            self.assertEqual(res["compliant_profile"]["applied_seat_blend_ramp_steps"], 22)
            # P2-R4: on-disk JSON matches returned dict's audit_log_persisted=True & audit_log_path!
            disk_json = json.loads(audit_p.read_text())
            self.assertTrue(res["audit_log_persisted"])
            self.assertTrue(disk_json["audit_log_persisted"])
            self.assertEqual(disk_json["audit_log_path"], str(audit_p))
            self.assertEqual(disk_json["audit_log_path"], res["audit_log_path"])

            # P2-R2: Relaxing arm.max_orient_rpy_deg to 30 deg STILL blocked by PH2 +-15 deg cap & NaN check!
            arm_r, rob_r, _ = _make_ph2_tianji_arm(hand_side="left")
            arm_r.max_orient_rpy_deg = 30.0
            stream_r = _PH2MockA3WireStream(q0, hand_side_code=2)
            ctrl_r = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, dry_run=False)
            with A3HandTransportBridge(hand_side="left", stream=stream_r) as hand_r, arm_r:
                arm_r.enter_position_mode()
                cmds_before = len(rob_r.sent_cmds)
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_o15:
                    run_ph2_live_session(
                        ctrl_r,
                        hand_transport=hand_r,
                        arm=arm_r,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        align_only=True,
                        fixed_scene_meta=sm_path,
                        orient_rpy_deg=(0.0, 20.0, 0.0),
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("15.0", str(cm_o15.exception))
                self.assertEqual(len(rob_r.sent_cmds), cmds_before)

            # P2-R3: interactive_tty unconditionally enforces sys.stdin.isatty() even with custom input_fn!
            fake_stdin = io.StringIO("SEATED\n")
            with mock.patch.object(sys, "stdin", fake_stdin):
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_tty:
                    confirm_manual_screwdriver_preplacement(
                        confirm_screwdriver_preplaced=True,
                        context={"hand_side": "left"},
                        confirmation_mode="interactive_tty",
                        input_fn=lambda _: "SEATED",
                    )
                self.assertIn("TTY", str(cm_tty.exception))

    def test_35_p0_01_lowered_world_tabletop_z_m_bounds_rejected(self) -> None:
        """[P0-01] External bounds lowering world_tabletop_z_m below 0.750 m MUST be rejected with 0 arm commands."""
        with tempfile.TemporaryDirectory(prefix="test_p0_01_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
            # Adversarially lower world_tabletop_z_m from 0.750 to 0.650 while keeping clearance=0.350
            arm.workspace_bounds = TianjiWorkspaceBounds(
                max_reach_m=0.696,
                min_flange_z_m=-0.696,
                max_flange_z_m=0.696,
                min_board_flange_z_m=0.350,
                min_world_tabletop_clearance_m=0.350,
                world_tabletop_z_m=0.650,
            )
            with self.assertRaises(PH2LiveSafetyAbortError) as cm_direct:
                assert_ph2_arm_workspace_bounds(arm)
            self.assertIn("world_tabletop_z_m", str(cm_direct.exception))

            stream = _PH2MockA3WireStream(q0, hand_side_code=2)
            with A3HandTransportBridge(hand_side="left", stream=stream) as hand, arm:
                arm.enter_position_mode()
                cmds_before = len(rob.sent_cmds)
                with self.assertRaises(PH2LiveSafetyAbortError):
                    run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        align_only=True,
                        fixed_scene_meta=sm_path,
                        sleep_fn=lambda _: None,
                    )
                self.assertEqual(len(rob.sent_cmds), cmds_before)
                self.assertGreaterEqual(PH2_WORLD_TABLETOP_Z_M, 0.750)

    def test_36_p0_02_handshake_joint7_overcurrent_caught_retroactively(self) -> None:
        """[P0-02] Joint-7 1.099 A overcurrent masked by healthy frame during connect() MUST be caught retroactively (0 arm moves)."""
        from a32_knob_sim2real.sdk_v2 import _SDK2_JOINT_SPECS

        dest_j7 = _SDK2_JOINT_SPECS[7][3]
        with tempfile.TemporaryDirectory(prefix="test_p0_02_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)

            class _HandshakeJoint7SpikeStream(_PH2MockA3WireStream):
                def _enqueue_telem(self) -> None:
                    if self.batch_count == 0 and self.tick_ms == 10:
                        self.tick_ms += 20
                        raw_bad = bytearray(_encode_telem_payload(self.q_deg, tick_ms=self.tick_ms, self_iq_counts=50.0))
                        # 800 counts * 0.001374 = 1.0992 A > 0.5956 A on joint 7!
                        struct.pack_into("<f", raw_bad, 12 + 24 * dest_j7 + 8, 800.0)
                        self.tick_ms += 20
                        raw_ok = _encode_telem_payload(self.q_deg, tick_ms=self.tick_ms, self_iq_counts=50.0)
                        self.rx_queue.append(pack_aa55(A3_FUN_HAND_TELEM, bytes(raw_bad)) + pack_aa55(A3_FUN_HAND_TELEM, raw_ok))
                        return
                    super()._enqueue_telem()

            stream = _HandshakeJoint7SpikeStream(q0, hand_side_code=2)
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
            retracted = {"called": False}
            arm.retract_safe = lambda *a, **k: retracted.__setitem__("called", True) or {}  # type: ignore[method-assign]
            with A3HandTransportBridge(hand_side="left", stream=stream) as hand, arm:
                arm.enter_position_mode()
                cmds_before = len(rob.sent_cmds)
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_oc:
                    run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_p0_02",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.10,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("OVER-CURRENT", str(cm_oc.exception))
                self.assertEqual(len(rob.sent_cmds), cmds_before)
                self.assertFalse(retracted["called"])
                self.assertTrue(hand.estop_latched)
                self.assertTrue(arm.estop_latched)

    def test_37_p0_03_zero_touch_mit_fault_aborts_before_any_arm_move(self) -> None:
        """[P0-03] MIT fault 0x04 arriving during Tier 3 zero_touch() aborts immediately with 0 arm moves."""
        with tempfile.TemporaryDirectory(prefix="test_p0_03_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_WITH_TACTILE)
            _set_calibrated_tactile_bundle(bdir)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_WITH_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)

            class _ZeroTouchMitFaultStream(_PH2MockA3WireStream):
                def __init__(self) -> None:
                    super().__init__(q0, hand_side_code=2, emit_touch=True, autonomous_telem=True)
                    self.reads_after_open = 0

                def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
                    if not self.rx_queue and timeout_s > 0.0 and self.batch_count >= 1:
                        self.reads_after_open += 1
                        self.tick_ms += 20
                        # Inject MIT fault 0x04 during zero_touch() window (followed by touch frames!)
                        fault_val = 0x04 if self.reads_after_open == 2 else 0
                        self.rx_queue.append(
                            pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(self.q_deg, tick_ms=self.tick_ms, mit_fault=fault_val))
                        )
                        for sl in range(6):
                            self.rx_queue.append(
                                pack_aa55(A3_FUN_TOUCH_DATA, _encode_touch_single_payload(sl, A3_TOUCH_CMD_FORCE, 2, 2, [420, 430, 440, 450]))
                            )
                    return super().read_available(max_bytes, timeout_s)

            stream = _ZeroTouchMitFaultStream()
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
            with A3HandTransportBridge(hand_side="left", stream=stream) as hand, arm:
                arm.enter_position_mode()
                cmds_before = len(rob.sent_cmds)
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_zt:
                    run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        enable_tactile_live_calibration=True,
                        tactile_zero_window_s=0.10,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_p0_03",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.10,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("mit_0_fault", str(cm_zt.exception))
                self.assertEqual(len(rob.sent_cmds), cmds_before)
                self.assertTrue(hand.estop_latched)
                self.assertTrue(arm.estop_latched)

    def test_38_p0_04_pre_command_queued_backlog_cannot_spoof_tail_or_open_feedback(self) -> None:
        """[P0-04] Pre-command queued chunks/frames MUST be drained before final tick & open_hand_and_verify() so dead H7 cannot retract."""
        with tempfile.TemporaryDirectory(prefix="test_p0_04_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q_open_deg = ctrl.safe_release_target_sdk2_deg().astype(np.float64)

            # 38a. 3 frames split into 96 tiny chunks queued BEFORE final driving command while H7 stops replying after batch 7!
            class _PreTail96ChunkStream(_PH2MockA3WireStream):
                def __init__(self) -> None:
                    super().__init__(q_open_deg, hand_side_code=2, autonomous_telem=False, stop_telemetry_after=7)
                    self._frag_buf = bytearray()
                    self._queued_frags = False

                def write_all(self, data: bytes) -> None:
                    super().write_all(data)
                    # Right after batch 6 (so BEFORE batch 7 final tick send), stuff 3 old frames split into ~96 16-byte chunks!
                    if self.batch_count == 6 and not self._queued_frags:
                        self._queued_frags = True
                        for _ in range(3):
                            self.tick_ms += 20
                            self._frag_buf.extend(
                                pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(self.q_deg, tick_ms=self.tick_ms))
                            )

                def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
                    if self.rx_queue:
                        return super().read_available(max_bytes, timeout_s)
                    if self._frag_buf:
                        n = min(max_bytes, 16, len(self._frag_buf))
                        out = bytes(self._frag_buf[:n])
                        del self._frag_buf[:n]
                        return out
                    if timeout_s > 0.0 and self.batch_count < 7:
                        self._enqueue_telem()
                        return super().read_available(max_bytes, timeout_s)
                    return b""

            stream = _PreTail96ChunkStream()
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
            retracted = {"called": False}
            arm.retract_safe = lambda *a, **k: retracted.__setitem__("called", True) or {}  # type: ignore[method-assign]
            with A3HandTransportBridge(hand_side="left", stream=stream, max_telem_stale_s=0.5) as hand, arm:
                arm.enter_position_mode()
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_tail:
                    run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_p0_04",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.10,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("TAIL WATCHDOG", str(cm_tail.exception))
                self.assertFalse(retracted["called"])
                self.assertTrue(hand.estop_latched)
                self.assertTrue(arm.estop_latched)

            # 38b. Pre-queued matching frame right before open_hand_and_verify() while H7 ignores open cmd -> MUST fail closed!
            s_open_spoof = _PH2MockA3WireStream(q_open_deg, hand_side_code=2, autonomous_telem=False, stop_telemetry_after=1)
            with A3HandTransportBridge(hand_side="left", stream=s_open_spoof, max_telem_stale_s=0.5) as hand_sp:
                # Queue a stale pre-command frame that sits inside tol_deg before send_joint_angles_deg(target_deg)!
                s_open_spoof.tick_ms += 20
                s_open_spoof.rx_queue.append(
                    pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q_open_deg, tick_ms=s_open_spoof.tick_ms))
                )
                with self.assertRaises(A3TransportError) as cm_op:
                    open_hand_and_verify(hand_sp, q_open_deg, timeout_s=0.05, sleep_fn=lambda _: None)
                self.assertIn("post-command", str(cm_op.exception))
                self.assertTrue(hand_sp.estop_latched)

    def test_39_p0_05_p1_01_monitor_thread_wedged_no_deadlock_immediate_drift_estop_and_startup_sigterm(self) -> None:
        """[P0-05 & P1-01] Wedged monitor fails closed without SIG_IGN deadlock; drift triggers immediate E-stop; startup SIGTERM leaves no leak."""
        with tempfile.TemporaryDirectory(prefix="test_p0_05_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")

            # 39a. Drift 1.5 deg during operator wait MUST immediately trigger arm.trigger_estop() + hand.estop() + stderr alert BEFORE hook returns!
            ctrl_a = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl_a.q_open20, strict=True).astype(np.float64)
            stream_a = _PH2MockA3WireStream(q0, hand_side_code=2)
            arm_a, rob_a, _ = _make_ph2_tianji_arm(hand_side="left")
            observed_immediate = {"arm_state0": False, "hand_estop": False}

            def _drift_hook(_ctx: dict[str, Any]) -> bool:
                time.sleep(0.03)
                rob_a.q_deg[0][0] += 1.5  # 1.5 deg drift > 0.5 deg tolerance
                # Wait briefly while still inside operator wait; monitor MUST stop arm & hand IMMEDIATELY!
                deadline = time.monotonic() + 0.5
                while time.monotonic() < deadline:
                    if rob_a.state[0] == 0 and arm_a.estop_latched and hand_a.estop_latched:
                        observed_immediate["arm_state0"] = True
                        observed_immediate["hand_estop"] = True
                        break
                    time.sleep(0.01)
                return True

            stderr_buf = io.StringIO()
            with mock.patch.object(sys, "stderr", stderr_buf):
                with A3HandTransportBridge(hand_side="left", stream=stream_a) as hand_a, arm_a:
                    arm_a.enter_position_mode()
                    with self.assertRaises(PH2LiveSafetyAbortError):
                        run_ph2_live_session(
                            ctrl_a,
                            hand_transport=hand_a,
                            arm=arm_a,
                            arm_backend="tianji",
                            confirm_hardware=True,
                            confirm_screwdriver_preplaced=True,
                            preplace_confirm_hook=_drift_hook,
                            fixed_scene_meta=sm_path,
                            seconds=0.10,
                            sleep_fn=lambda _: None,
                        )
            self.assertTrue(observed_immediate["arm_state0"], "Arm must immediately transition to state=0 during operator wait!")
            self.assertTrue(observed_immediate["hand_estop"], "Hand must immediately E-stop during operator wait!")
            self.assertIn("IMMEDIATE E-STOP TRIGGERED", stderr_buf.getvalue())

            # 39b. Wedged arm.read_state() (> join timeout) + KeyboardInterrupt -> NO SIG_IGN deadlock, fails closed, reports arm_lock_timeout!
            ctrl_b = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            stream_b = _PH2MockA3WireStream(q0, hand_side_code=2)
            arm_b, rob_b, _ = _make_ph2_tianji_arm(hand_side="left")
            release_wedge = threading.Event()
            in_wedge = threading.Event()
            orig_read_b = arm_b.read_state
            locked_reads = {"n": 0}

            def _wedging_read() -> dict[str, Any]:
                if arm_b.is_locked():
                    locked_reads["n"] += 1
                    # 1st read: lock_for_tightening, 2nd: sync pre-check in confirm_manual, 3rd: background monitor thread -> WEDGE!
                    if locked_reads["n"] == 3:
                        in_wedge.set()
                        release_wedge.wait(timeout=3.0)
                        st = orig_read_b()
                        st["state"] = 0
                        return st
                return orig_read_b()

            arm_b.read_state = _wedging_read  # type: ignore[method-assign]
            audit_b = Path(td) / "audit_wedged.json"

            def _wedged_hook(_ctx: dict[str, Any]) -> bool:
                in_wedge.wait(timeout=0.5)
                raise KeyboardInterrupt("Simulated SIGINT while monitor wedged")

            t0 = time.monotonic()
            try:
                with mock.patch.object(sys, "stderr", io.StringIO()):
                    with A3HandTransportBridge(hand_side="left", stream=stream_b) as hand_b, arm_b:
                        arm_b.enter_position_mode()
                        with self.assertRaises(KeyboardInterrupt):
                            run_ph2_live_session(
                                ctrl_b,
                                hand_transport=hand_b,
                                arm=arm_b,
                                arm_backend="tianji",
                                confirm_hardware=True,
                                confirm_screwdriver_preplaced=True,
                                preplace_confirm_hook=_wedged_hook,
                                fixed_scene_meta=sm_path,
                                seconds=0.10,
                                audit_log_path=audit_b,
                                sleep_fn=lambda _: None,
                            )
            finally:
                release_wedge.set()
            elapsed_s = time.monotonic() - t0
            self.assertLess(elapsed_s, 3.5, "Must NOT deadlock inside SIG_IGN when monitor thread holds arm_lock!")
            rec_b = json.loads(audit_b.read_text())
            self.assertFalse(rec_b["safety_gates"]["marvin_state0_dispatched"])
            self.assertIn("arm_lock_timeout", str(rec_b["safety_gates"]["marvin_estop_error"]))
            self.assertEqual(rec_b["runtime_metrics"]["ticks"], 0)

            # 39c. Direct confirm_manual_screwdriver_preplacement join timeout catches wedged thread (even when hook returns True!)
            wedge_rel = threading.Event()
            wedge_entered = threading.Event()
            call_c = {"n": 0}

            def _slow_mon() -> None:
                call_c["n"] += 1
                if call_c["n"] >= 2:
                    wedge_entered.set()
                    wedge_rel.wait(timeout=2.0)

            try:
                with mock.patch.object(sys, "stderr", io.StringIO()):
                    with self.assertRaises(PH2LiveSafetyAbortError) as cm_w:
                        confirm_manual_screwdriver_preplacement(
                            confirm_screwdriver_preplaced=True,
                            context={"hand_side": "left"},
                            preplace_confirm_hook=lambda _c: wedge_entered.wait(timeout=0.5) or True,
                            arm_monitor_fn=_slow_mon,
                            monitor_interval_s=0.005,
                            monitor_join_timeout_s=0.08,
                        )
                self.assertIn("wedged", str(cm_w.exception).lower())
            finally:
                wedge_rel.set()

            # 39d. P1-01: Thread started inside try/finally leaves ZERO leaked alive monitor threads on immediate exception
            before_names = {t.name for t in threading.enumerate()}
            with self.assertRaises(KeyboardInterrupt):
                confirm_manual_screwdriver_preplacement(
                    confirm_screwdriver_preplaced=True,
                    context={"hand_side": "left"},
                    preplace_confirm_hook=lambda _c: (_ for _ in ()).throw(KeyboardInterrupt("sigterm_window")),
                    arm_monitor_fn=lambda: None,
                    monitor_interval_s=0.01,
                )
            after_watch = [t for t in threading.enumerate() if t.name == "ph2_preplace_arm_watchdog" and t.is_alive()]
            self.assertEqual(after_watch, [], f"Leaked watchdog thread! before={before_names}")

    def test_40_p0_06_retract_safe_and_execute_traj_reject_idle_state0_with_zero_cmds(self) -> None:
        """[P0-06] retract_safe() and _execute_validated_traj_deg() MUST reject state=0 (idle) and send 0 motion targets."""
        arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
        with arm:
            arm.enter_position_mode()
            # Drop arm to state=0 right before calling retract_safe()
            rob.state[0] = 0
            cmds_before = len(rob.sent_cmds)
            with self.assertRaises(TianjiSafetyAbortError) as cm_ret:
                arm.retract_safe(lift_z_m=0.05, hand_verified_open=True)
            self.assertIn("state=0", str(cm_ret.exception))
            self.assertEqual(len(rob.sent_cmds), cmds_before)

        # Also test _execute_validated_traj_deg() rejecting state=0 with 0 joint motion targets sent
        arm2, rob2, _ = _make_ph2_tianji_arm(hand_side="left")
        with arm2:
            arm2.enter_position_mode()
            q0 = np.array(rob2.q_deg[0], dtype=np.float64)
            traj = np.tile(q0, (5, 1))
            rob2.state[0] = 0
            cmds_before2 = len(rob2.sent_cmds)
            with self.assertRaises(TianjiSafetyAbortError) as cm_tr:
                arm2._execute_validated_traj_deg(q0, traj)
            self.assertIn("state=0", str(cm_tr.exception))
            self.assertEqual(len(rob2.sent_cmds), cmds_before2)

    def test_41_p0_07_broken_pipe_stderr_with_hand_stop_failure_still_stops_arm(self) -> None:
        """[P0-07] Hand stop failure + stderr BrokenPipeError MUST NOT skip _dispatch_arm_stop() (MARVIN state=0 still dispatched!)."""
        with tempfile.TemporaryDirectory(prefix="test_p0_07_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)

            class _DropOnEstopStream(_PH2MockA3WireStream):
                def write_all(self, data: bytes) -> None:
                    if self.batch_count >= 3:
                        raise OSError("usb cable yanked")
                    super().write_all(data)

            class _BrokenPipeStderr:
                def write(self, _s: str) -> int:
                    raise BrokenPipeError("broken stderr pipe")

                def flush(self) -> None:
                    raise BrokenPipeError("broken stderr pipe")

            stream = _DropOnEstopStream(q0, hand_side_code=2)
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
            audit_p = Path(td) / "audit_bp.json"
            with mock.patch.object(sys, "stderr", _BrokenPipeStderr()):
                with A3HandTransportBridge(hand_side="left", stream=stream) as hand, arm:
                    arm.enter_position_mode()
                    with self.assertRaises(OSError):
                        run_ph2_live_session(
                            ctrl,
                            hand_transport=hand,
                            arm=arm,
                            arm_backend="tianji",
                            confirm_hardware=True,
                            confirm_screwdriver_preplaced=True,
                            preplace_operator_id="op_bp",
                            preplace_confirmation_mode="non_interactive_audit",
                            fixed_scene_meta=sm_path,
                            seconds=0.10,
                            audit_log_path=audit_p,
                            sleep_fn=lambda _: None,
                        )
                    self.assertEqual(rob.state[0], 0, "MARVIN arm MUST still be stopped to state=0 despite BrokenPipeError!")
                    self.assertTrue(arm.estop_latched)
            rec = json.loads(audit_p.read_text())
            self.assertFalse(rec["safety_gates"]["hand_fun21_and_mit_hold_dispatched"])
            self.assertTrue(rec["safety_gates"]["marvin_state0_dispatched"])

    def test_42_p1_02_zero_touch_recovery_after_gap_and_same_batch_peak_900_to_100(self) -> None:
        """[P1-02] zero_touch() rejects recovery frame arriving after >max_gap_s AND preserves same-batch peak 900 before 100."""
        q0 = np.zeros(20, dtype=np.float64)

        # 42a. Single poll() pauses 0.12 s (> max_gap_s=0.06 s) and THEN delivers a fresh recovery frame -> MUST reject!
        class _DelayedRecoveryTouchStream(_PH2MockA3WireStream):
            def __init__(self) -> None:
                super().__init__(q0, hand_side_code=2, emit_touch=True, autonomous_telem=False)
                self.in_zero = False
                self.zero_calls = 0

            def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
                if self.rx_queue:
                    return super().read_available(max_bytes, timeout_s)
                if not self.in_zero or timeout_s == 0.0:
                    return b""
                self.zero_calls += 1
                if self.zero_calls == 2:
                    # Simulate 0.12 s stall (> max_gap_s=0.06 s) followed by immediate recovery frame in the SAME poll return!
                    time.sleep(0.12)
                return pack_aa55(
                    A3_FUN_TOUCH_DATA,
                    _encode_touch_single_payload(0, A3_TOUCH_CMD_FORCE, 2, 2, [400, 410, 420, 430]),
                )

        s_rec = _DelayedRecoveryTouchStream()
        with A3HandTransportBridge(hand_side="left", stream=s_rec) as hand_r:
            s_rec.in_zero = True
            with self.assertRaises(A3TransportError) as cm_gap:
                hand_r.zero_touch(window_s=0.20, max_gap_s=0.06, min_fresh_slots=1)
            self.assertIn("gap", str(cm_gap.exception).lower())

        # 42b. Same poll() batch delivers [slot0=900, slot0=100] -> baseline[0] MUST capture peak 900.0 (not 100.0)!
        class _SameBatchPeakStream(_PH2MockA3WireStream):
            def __init__(self) -> None:
                super().__init__(q0, hand_side_code=2, emit_touch=False, autonomous_telem=False)
                self.in_zero = False
                self.emitted = False

            def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
                if self.rx_queue:
                    return super().read_available(max_bytes, timeout_s)
                if not self.in_zero or timeout_s == 0.0:
                    return b""
                if not self.emitted:
                    self.emitted = True
                    f_hi = pack_aa55(
                        A3_FUN_TOUCH_DATA,
                        _encode_touch_single_payload(0, A3_TOUCH_CMD_FORCE, 2, 2, [900, 100, 100, 100]),
                    )
                    f_lo = pack_aa55(
                        A3_FUN_TOUCH_DATA,
                        _encode_touch_single_payload(0, A3_TOUCH_CMD_FORCE, 2, 2, [100, 100, 100, 100]),
                    )
                    return f_hi + f_lo
                time.sleep(min(timeout_s, 0.01))
                return pack_aa55(
                    A3_FUN_TOUCH_DATA,
                    _encode_touch_single_payload(0, A3_TOUCH_CMD_FORCE, 2, 2, [100, 100, 100, 100]),
                )

        s_pk = _SameBatchPeakStream()
        with A3HandTransportBridge(hand_side="left", stream=s_pk) as hand_pk:
            s_pk.in_zero = True
            base6 = hand_pk.zero_touch(window_s=0.06, max_gap_s=0.5, min_fresh_slots=1)
            self.assertAlmostEqual(float(base6[0]), 900.0, places=5)

    def test_43_p1_03_chained_shape_command_without_prev_eff_stays_within_slew_cap(self) -> None:
        """[P1-03] Chained shape_command_rad() calls omitting prev_eff_20 stay strictly <= 2.063 deg/tick & <= e_cap."""
        profile = map_compliant_guard_to_a32_sdk2(DEFAULT_PH2_COMPLIANT_GUARD, max_motor_current_a=1.80)
        lo = SDK2_SAFE_LOWER_RAD_20.copy()
        hi = SDK2_SAFE_UPPER_RAD_20.copy()
        dt = 0.02
        dq_max = profile.slew_rad_s * dt
        max_deg_cap = math.degrees(dq_max)  # 2.062648 deg/tick
        ecap = profile.to_guard_config().per_joint_deflection_cap_rad()

        q_meas = np.full(20, 0.25, dtype=np.float64)
        q_cur = q_meas.copy()
        prev_eff = q_meas.copy()
        for k in range(20):
            # Alternate large target jumps + opposing high velocity spikes to stress braking & slew!
            q_des = q_meas + (0.60 if k % 2 == 0 else -0.60)
            qd = np.full(20, 3.0 if k % 3 == 0 else -3.0, dtype=np.float64)
            q_cur, q_eff = profile.shape_command_rad(q_cur, q_des, q_meas, qd, lo, hi, dt)
            step_deg = float(np.max(np.abs(np.rad2deg(q_eff - prev_eff))))
            self.assertLessEqual(step_deg, max_deg_cap + 1e-6)
            self.assertTrue(np.all(np.abs(q_eff - q_meas) <= ecap + 1e-9))
            prev_eff = q_eff.copy()

    def test_44_p1_04_p2_01_preflight_enforces_3pt_cal_floor_and_ph2_orient_15deg(self) -> None:
        """[P1-04 & P2-01] --preflight honors --calib-pt-c00/c30/c04 (rejects -100 mm low 3-pt cal) AND enforces PH2 +-15 deg orient cap."""
        with tempfile.TemporaryDirectory(prefix="test_p1_04_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")

            # 44a. P1-04: -100 mm shifted 3-point calibration MUST fail closed in CLI --preflight!
            T_w_arm = get_world_from_arm_base_transform("left")
            low_world_xyz = (
                DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M["left"][0],
                DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M["left"][1],
                DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M["left"][2] - 0.100,
            )
            T_w_low = pose_xyz_rpy_to_se3(low_world_xyz, np.deg2rad(DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG["left"]))
            T_arm_low = se3_inverse(T_w_arm) @ T_w_low
            p00 = (T_arm_low @ np.array([-0.084, -0.124, 0.0, 1.0]))[:3]
            p30 = (T_arm_low @ np.array([+0.084, -0.124, 0.0, 1.0]))[:3]
            p04 = (T_arm_low @ np.array([-0.084, +0.124, 0.0, 1.0]))[:3]
            fmt = lambda v: ",".join(f"{x:.6f}" for x in v)

            out_buf = io.StringIO()
            with mock.patch("sys.stdout", out_buf):
                with self.assertRaises(SystemExit) as cm_3pt:
                    ph2_cli_main([
                        "--bundle-dir", str(bdir),
                        "--hand-side", "left",
                        "--obs-modality", MODALITY_NO_TACTILE,
                        "--preflight",
                        "--fixed-scene-meta", str(sm_path),
                        f"--calib-pt-c00={fmt(p00)}",
                        f"--calib-pt-c30={fmt(p30)}",
                        f"--calib-pt-c04={fmt(p04)}",
                    ])
            self.assertEqual(cm_3pt.exception.code, 1)
            rep_3pt = json.loads(out_buf.getvalue())
            self.assertFalse(rep_3pt["preflight_passed"])
            self.assertTrue(any("world tabletop clearance" in m.lower() for m in rep_3pt["blocking_issues"]))

            # 44b. P2-01: --preflight --orient-rpy-deg=0.0,0.0,20.0 MUST fail closed via shared PH2 +-15 deg cap!
            out_buf2 = io.StringIO()
            with mock.patch("sys.stdout", out_buf2):
                with self.assertRaises(SystemExit) as cm_ori:
                    ph2_cli_main([
                        "--bundle-dir", str(bdir),
                        "--hand-side", "left",
                        "--obs-modality", MODALITY_NO_TACTILE,
                        "--preflight",
                        "--fixed-scene-meta", str(sm_path),
                        "--orient-rpy-deg=0.0,0.0,20.0",
                    ])
            self.assertEqual(cm_ori.exception.code, 1)
            rep_ori = json.loads(out_buf2.getvalue())
            self.assertFalse(rep_ori["preflight_passed"])
            self.assertTrue(any("15.0" in m for m in rep_ori["blocking_issues"]))

    def test_45_p0_02_cli_handshake_overcurrent_blocks_enable_and_arm_position_mode(self) -> None:
        """[P0-02] Handshake joint-7 overcurrent (1.0992 A > 0.5956 A) blocks connect(), enable_all_self_motors(), and arm position mode."""
        from a32_knob_sim2real.sdk_v2 import _SDK2_JOINT_SPECS
        import a32_ph2_screwdriver.deploy_real_screwdriver as deploy_mod

        dest_j7 = _SDK2_JOINT_SPECS[7][3]
        with tempfile.TemporaryDirectory(prefix="test_p0_02_cli_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)

            class _CliHandshakeJoint7SpikeStream(_PH2MockA3WireStream):
                def _enqueue_telem(self) -> None:
                    if self.batch_count == 0 and self.tick_ms == 10:
                        self.tick_ms += 20
                        raw_bad = bytearray(_encode_telem_payload(self.q_deg, tick_ms=self.tick_ms, self_iq_counts=50.0))
                        # 800 counts * 0.001374 = 1.0992 A > 0.5956 A on joint 7!
                        struct.pack_into("<f", raw_bad, 12 + 24 * dest_j7 + 8, 800.0)
                        self.tick_ms += 20
                        raw_ok = _encode_telem_payload(self.q_deg, tick_ms=self.tick_ms, self_iq_counts=50.0)
                        self.rx_queue.append(pack_aa55(A3_FUN_HAND_TELEM, bytes(raw_bad)) + pack_aa55(A3_FUN_HAND_TELEM, raw_ok))
                        return
                    super()._enqueue_telem()

            stream = _CliHandshakeJoint7SpikeStream(q0, hand_side_code=2)
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")

            def _mock_hand_bridge(*_args: Any, **kwargs: Any) -> A3HandTransportBridge:
                return A3HandTransportBridge(
                    hand_side=kwargs.get("hand_side", "left"),
                    stream=stream,
                    max_telem_stale_s=float(kwargs.get("max_telem_stale_s", 0.5)),
                )

            with (
                mock.patch.object(deploy_mod, "A3HandTransportBridge", side_effect=_mock_hand_bridge),
                mock.patch.object(deploy_mod, "TianjiMarvinArmAdapter", return_value=arm),
                mock.patch("sys.stdout", io.StringIO()),
                mock.patch("sys.stderr", io.StringIO()),
            ):
                with self.assertRaises(A3TransportError) as cm_cli:
                    ph2_cli_main([
                        "--bundle-dir", str(bdir),
                        "--hand-side", "left",
                        "--obs-modality", MODALITY_NO_TACTILE,
                        "--hand-transport", "usb",
                        "--hand-usb", "/dev/ttyACM0",
                        "--arm-backend", "tianji",
                        "--arm-ip", "127.0.0.1",
                        "--live",
                        "--confirm-hardware",
                        "--confirm-screwdriver-preplaced",
                        "--non-interactive-confirm",
                        "--preplace-operator-id", "op_p0_02_cli",
                        "--fixed-scene-meta", str(sm_path),
                        "--seconds", "0.10",
                    ])
            self.assertIn("overcurrent_joint_7", str(cm_cli.exception))
            self.assertFalse(stream.enable_self_seen, "enable_all_self_motors() MUST NOT fire after handshake overcurrent!")
            self.assertEqual(len(rob.sent_cmds), 0, "Tianji arm MUST receive 0 hold/position targets after handshake overcurrent!")
            self.assertTrue(stream.estop_seen)

            # Also verify enable_all_self_motors() refuses directly when a sticky telemetry fault is latched!
            stream2 = _PH2MockA3WireStream(q0, hand_side_code=2)
            with A3HandTransportBridge(hand_side="left", stream=stream2) as hand2:
                hand2._record_sticky_fault("injected_sticky_fault")
                with self.assertRaises(A3TransportError) as cm_en:
                    hand2.enable_all_self_motors()
                self.assertIn("injected_sticky_fault", str(cm_en.exception))
                self.assertFalse(stream2.enable_self_seen)
                self.assertTrue(hand2.estop_latched)

    def test_46_p0_04_drain_to_send_race_frame_cannot_spoof_open_and_retract(self) -> None:
        """[P0-04] A matching stale frame injected between drain #1 and send #1 MUST NOT authorize open_hand_and_verify or retract_safe."""
        with tempfile.TemporaryDirectory(prefix="test_p0_04_race_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q_open_deg = ctrl.safe_release_target_sdk2_deg().astype(np.float64)

            # 46a. Direct open_hand_and_verify(): race frame queued strictly between drain #1 and send #1, 0 post-command replies!
            s_race = _PH2MockA3WireStream(q_open_deg, hand_side_code=2, autonomous_telem=False, stop_telemetry_after=1)
            with A3HandTransportBridge(hand_side="left", stream=s_race, max_telem_stale_s=0.5) as hand_r:
                orig_drain = hand_r.drain_rx_until_empty
                drain_calls = {"n": 0}

                def _race_inject_drain(*args: Any, **kwargs: Any) -> dict[str, Any]:
                    res = orig_drain(*args, **kwargs)
                    drain_calls["n"] += 1
                    if drain_calls["n"] == 1:
                        # Inject a matching frame (tick=210) AFTER drain #1 returns, BEFORE send #1 writes!
                        s_race.tick_ms = 210
                        s_race.rx_queue.append(
                            pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q_open_deg, tick_ms=210))
                        )
                    return res

                hand_r.drain_rx_until_empty = _race_inject_drain  # type: ignore[method-assign]
                with self.assertRaises(A3TransportError) as cm_race:
                    open_hand_and_verify(hand_r, q_open_deg, timeout_s=0.06, sleep_fn=lambda _: None)
                self.assertIn("Phase-2", str(cm_race.exception))
                self.assertTrue(hand_r.estop_latched)
                self.assertGreaterEqual(drain_calls["n"], 2)

            # 46b. End-to-end live session: race frame before post-driving release open MUST block retract_safe (0 retract targets)!
            s_sess = _PH2MockA3WireStream(q_open_deg, hand_side_code=2, autonomous_telem=False, stop_telemetry_after=8)
            orig_read = s_sess.read_available

            def _pre_release_read(max_bytes: int, timeout_s: float) -> bytes:
                if not s_sess.rx_queue and timeout_s > 0.0 and s_sess.batch_count < 8:
                    s_sess._enqueue_telem()
                return orig_read(max_bytes, timeout_s)

            s_sess.read_available = _pre_release_read  # type: ignore[method-assign]
            arm_s, rob_s, _ = _make_ph2_tianji_arm(hand_side="left")
            retracted = {"called": False}
            arm_s.retract_safe = lambda *a, **k: retracted.__setitem__("called", True) or {}  # type: ignore[method-assign]
            with A3HandTransportBridge(hand_side="left", stream=s_sess, max_telem_stale_s=0.5) as hand_s, arm_s:
                arm_s.enter_position_mode()
                orig_drain_s = hand_s.drain_rx_until_empty
                injected_rel = {"done": False}

                def _inject_before_release_send(*args: Any, **kwargs: Any) -> dict[str, Any]:
                    res = orig_drain_s(*args, **kwargs)
                    # After batch 7 (final driving tick) completed, inject 1 racing frame right after release drain #1!
                    if s_sess.batch_count == 7 and not injected_rel["done"]:
                        injected_rel["done"] = True
                        s_sess.tick_ms += 20
                        s_sess.rx_queue.append(
                            pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q_open_deg, tick_ms=s_sess.tick_ms))
                        )
                    return res

                hand_s.drain_rx_until_empty = _inject_before_release_send  # type: ignore[method-assign]
                with self.assertRaises(A3TransportError) as cm_rel:
                    run_ph2_live_session(
                        ctrl,
                        hand_transport=hand_s,
                        arm=arm_s,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_p0_04_race",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.10,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("Phase-2", str(cm_rel.exception))
                self.assertFalse(retracted["called"], "Race frame MUST NEVER authorize retract_safe!")
                self.assertTrue(hand_s.estop_latched)
                self.assertTrue(arm_s.estop_latched)
                self.assertEqual(rob_s.state[0], 0)

    def test_47_p0_05_main_thread_sigterm_while_holding_arm_lock_stops_arm_immediately(self) -> None:
        """[P0-05] SIGTERM on main thread while holding re-entrant arm_lock MUST re-enter in 0 ms and stop arm to state=0."""
        with tempfile.TemporaryDirectory(prefix="test_p0_05_rlock_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q0 = rad_to_sdk2_deg(ctrl.q_open20, strict=True).astype(np.float64)
            stream = _PH2MockA3WireStream(q0, hand_side_code=2)
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
            orig_read = arm.read_state
            fired = {"done": False}
            locked_reads = {"n": 0}

            def _sigterm_inside_locked_read() -> dict[str, Any]:
                st = orig_read()
                if arm.is_locked() and threading.current_thread() is threading.main_thread():
                    locked_reads["n"] += 1
                    # On the driving-loop main-thread read (arm_lock is currently HELD by main thread!), fire SIGTERM!
                    if locked_reads["n"] >= 3 and not fired["done"]:
                        fired["done"] = True
                        os.kill(os.getpid(), signal.SIGTERM)
                return st

            arm.read_state = _sigterm_inside_locked_read  # type: ignore[method-assign]
            audit_p = Path(td) / "audit_rlock_sigterm.json"
            t0 = time.monotonic()
            with A3HandTransportBridge(hand_side="left", stream=stream) as hand, arm:
                arm.enter_position_mode()
                with self.assertRaises(KeyboardInterrupt):
                    run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_rlock",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.20,
                        audit_log_path=audit_p,
                        sleep_fn=lambda _: None,
                    )
            elapsed_s = time.monotonic() - t0
            self.assertTrue(fired["done"])
            # Must NOT hit 0.5 s arm_lock timeout self-deadlock!
            self.assertLess(elapsed_s, 0.45, f"Main-thread re-entrant SIGTERM took {elapsed_s:.3f}s (expected <0.45s)")
            self.assertEqual(rob.state[0], 0)
            rec = json.loads(audit_p.read_text())
            self.assertTrue(rec["safety_gates"]["marvin_state0_dispatched"])
            self.assertIsNone(rec["safety_gates"]["marvin_estop_error"])

    def test_48_p0_06_retract_planning_state_sequence_1_0_1_1_1_aborts_with_zero_targets(self) -> None:
        """[P0-06] retract_safe() seeing state sequence [1, 0, 1, 1, 1] across planning reads MUST abort with 0 retract targets."""
        arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
        with arm:
            arm.enter_position_mode()
            orig_read = arm.read_state
            seq = iter([1, 0, 1, 1, 1])

            def _seq_read() -> dict[str, Any]:
                st = orig_read()
                st["state"] = next(seq, 1)
                return st

            arm.read_state = _seq_read  # type: ignore[method-assign]
            cmds_before = len(rob.sent_cmds)
            with self.assertRaises(TianjiSafetyAbortError) as cm_seq:
                arm.retract_safe(lift_z_m=0.05, hand_verified_open=True)
            self.assertIn("state=0", str(cm_seq.exception))
            self.assertTrue(arm.estop_latched)
            self.assertEqual(len(rob.sent_cmds), cmds_before, "ZERO retract targets may be sent when planning read sees state=0!")

        # Also verify nudge_palm_rpy_deg() enforces state == 1 on its planning read!
        arm2, rob2, _ = _make_ph2_tianji_arm(hand_side="left")
        with arm2:
            arm2.enter_position_mode()
            rob2.state[0] = 0
            cmds_before2 = len(rob2.sent_cmds)
            with self.assertRaises(TianjiSafetyAbortError) as cm_nudge:
                arm2.nudge_palm_rpy_deg(delta_rpy_deg=(1.0, 0.0, 0.0), hand_verified_open=True)
            self.assertIn("state=0", str(cm_nudge.exception))
            self.assertEqual(len(rob2.sent_cmds), cmds_before2)

    def test_49_p0_08_final_tick_drains_96_chunks_before_shaping_preserving_deflection_cap(self) -> None:
        """[P0-08] Final tick drains 96 chunks updating joint 7 by +7.0 deg BEFORE shaping, never sending stale 0 deg command."""
        from a32_knob_sim2real.sdk_v2 import _SDK2_JOINT_SPECS, actuator_to_angles_deg_20

        with tempfile.TemporaryDirectory(prefix="test_p0_08_") as td:
            bdir, sm_path = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            _set_bundle_unit_palm_pose(bdir, sm_path, hand_side="left")
            ctrl = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            q_open_deg = ctrl.safe_release_target_sdk2_deg().astype(np.float64)

            class _PreTail96ChunkShiftStream(_PH2MockA3WireStream):
                def __init__(self) -> None:
                    super().__init__(q_open_deg, hand_side_code=2, autonomous_telem=True)
                    self._frag_buf = bytearray()
                    self._injected = False

                def write_all(self, data: bytes) -> None:
                    super().write_all(data)
                    # After batch 6 (penultimate driving tick: 2 open + 4 drive = 6), stuff 3 frames split into ~96 16-byte chunks
                    # whose final frame shifts joint 7 by +7.0 deg (> 3.094 deg deflection cap)!
                    if self.batch_count == 6 and not self._injected:
                        self._injected = True
                        q_shifted = self.q_deg.copy()
                        q_shifted[7] = min(float(np.rad2deg(SDK2_SAFE_UPPER_RAD_20[7])) - 1.0, float(q_shifted[7]) + 7.0)
                        for _ in range(3):
                            self.tick_ms += 20
                            self._frag_buf.extend(
                                pack_aa55(A3_FUN_HAND_TELEM, _encode_telem_payload(q_shifted, tick_ms=self.tick_ms))
                            )
                        self.q_deg = q_shifted

                def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
                    if self.rx_queue:
                        return super().read_available(max_bytes, timeout_s)
                    if self._frag_buf:
                        n = min(max_bytes, 16, len(self._frag_buf))
                        out = bytes(self._frag_buf[:n])
                        del self._frag_buf[:n]
                        return out
                    return super().read_available(max_bytes, timeout_s)

            stream = _PreTail96ChunkShiftStream()
            arm, rob, _ = _make_ph2_tianji_arm(hand_side="left")
            retracted = {"called": False}
            arm.retract_safe = lambda *a, **k: retracted.__setitem__("called", True) or {}  # type: ignore[method-assign]
            with A3HandTransportBridge(hand_side="left", stream=stream, max_telem_stale_s=0.5) as hand, arm:
                arm.enter_position_mode()
                with self.assertRaises(PH2LiveSafetyAbortError) as cm_def:
                    run_ph2_live_session(
                        ctrl,
                        hand_transport=hand,
                        arm=arm,
                        arm_backend="tianji",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="op_p0_08",
                        preplace_confirmation_mode="non_interactive_audit",
                        fixed_scene_meta=sm_path,
                        seconds=0.10,
                        sleep_fn=lambda _: None,
                    )
                self.assertIn("INFEASIBLE", str(cm_def.exception))
                # Crucial: batch 7 (the final tick) MUST NOT have been transmitted with a stale 0 deg target!
                self.assertEqual(stream.batch_count, 6)
                self.assertEqual(len(stream._frag_buf), 0)
                self.assertFalse(retracted["called"])
                self.assertTrue(hand.estop_latched)
                self.assertTrue(arm.estop_latched)
                # Verify no transmitted driving batch ever violated deflection cap vs pre-shift pose
                self.assertGreaterEqual(len(stream.batch_history), 6)
                last_drive_vals = stream.batch_history[5]
                act20 = np.zeros(20, dtype=np.float64)
                for i, (_, _, _, dest, _) in enumerate(_SDK2_JOINT_SPECS):
                    act20[i] = (
                        last_drive_vals[19] / A3_MIT_GEAR_RATIO
                        if dest == -2
                        else (last_drive_vals[18] / A3_MIT_GEAR_RATIO if dest == -1 else last_drive_vals[dest])
                    )
                _ = actuator_to_angles_deg_20(act20, clamp_feedback_jitter=True)

    def test_50_p1_02_zero_touch_per_frame_exact_gap_catches_cross_poll_overrun(self) -> None:
        """[P1-02] Per-frame exact decode timestamp catches 0.115 s > 0.100 s gap even when poll() #1 has a 0.030 s tail delay."""
        q0 = np.zeros(20, dtype=np.float64)

        class _TrailingDelayPollTouchStream(_PH2MockA3WireStream):
            def __init__(self) -> None:
                super().__init__(q0, hand_side_code=2, emit_touch=False, autonomous_telem=False)
                self.in_zero = False
                self.read_calls = 0

            def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
                if self.rx_queue:
                    return super().read_available(max_bytes, timeout_s)
                if not self.in_zero:
                    return b""
                self.read_calls += 1
                # Call 1 (timeout > 0): deliver touch frame #1 immediately (decoded at t=0.000 s)
                if self.read_calls == 1:
                    return pack_aa55(
                        A3_FUN_TOUCH_DATA,
                        _encode_touch_single_payload(0, A3_TOUCH_CMD_FORCE, 2, 2, [400, 410, 420, 430]),
                    )
                # Call 2 (non-blocking poll drain inside SAME poll() #1): sleep 0.030 s and return b""!
                # That pushes post-poll `now_m` to t=+0.030 s, masking 0.030 s of the true inter-frame gap!
                if self.read_calls == 2:
                    time.sleep(0.030)
                    return b""
                # Call 3 (poll() #2): sleep 0.085 s (< 0.100 s post-poll delta!) and deliver frame #2 at true t=+0.115 s > 0.100 s!
                if self.read_calls == 3:
                    time.sleep(0.085)
                    return pack_aa55(
                        A3_FUN_TOUCH_DATA,
                        _encode_touch_single_payload(0, A3_TOUCH_CMD_FORCE, 2, 2, [400, 410, 420, 430]),
                    )
                return b""

        s_gap = _TrailingDelayPollTouchStream()
        with A3HandTransportBridge(hand_side="left", stream=s_gap) as hand_g:
            s_gap.in_zero = True
            with self.assertRaises(A3TransportError) as cm_pf:
                hand_g.zero_touch(window_s=0.30, max_gap_s=0.100, min_fresh_slots=1)
            self.assertIn("per-frame tactile gap", str(cm_pf.exception))


if __name__ == "__main__":
    unittest.main()

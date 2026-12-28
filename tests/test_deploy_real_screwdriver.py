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

import json
import math
import os
from pathlib import Path
import signal
import struct
import tempfile
import time
import unittest
from typing import Any, Sequence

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
    pack_aa55,
)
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
    A32RealCompliantProfile,
    PH2LiveSafetyAbortError,
    PH2RealHardwareController,
    assert_ph2_arm_workspace_bounds,
    build_ph2_workspace_bounds,
    classify_ph2_readiness_tier,
    confirm_manual_screwdriver_preplacement,
    default_ph2_fixture_pose_in_arm_base,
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
            stream_stale = _PH2MockA3WireStream(q0, hand_side_code=2, frozen_tick_after_batches=2, autonomous_telem=True)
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

            # 7c. Self motor offline triggers E-stop
            ctrl3 = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            stream_off = _PH2MockA3WireStream(q0, hand_side_code=2, self_online_mask=((1 << 18) - 1) ^ (1 << 5))
            with A3HandTransportBridge(hand_side="left", stream=stream_off) as hand3:
                with self.assertRaises(A3TransportError):
                    run_ph2_live_session(
                        ctrl3,
                        hand_transport=hand3,
                        arm=None,
                        arm_backend="none",
                        confirm_hardware=True,
                        confirm_screwdriver_preplaced=True,
                        preplace_operator_id="wd_op",
                        preplace_confirmation_mode="non_interactive_audit",
                        seconds=0.10,
                        sleep_fn=lambda _: None,
                    )
                self.assertTrue(hand3.estop_latched)
                self.assertIn("self_motors_offline", hand3.estop_reason)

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

            # 7e. Telemetry stream disconnect (stops emitting after 2 batches) triggers staleness E-stop
            ctrl5 = PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, dry_run=False)
            stream_drop_link = _PH2MockA3WireStream(q0, hand_side_code=2, stop_telemetry_after=2, autonomous_telem=False)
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

        # Even if internal cur_cmd is far ahead of frozen q_meas, tanh admittance caps deflection < e_cap!
        q_far = np.full(20, 0.50, dtype=np.float64)
        _, q_eff_sat = profile.shape_command_rad(q_far, q_far, q_meas, np.zeros(20), lo, hi, 0.02)
        self.assertLess(float(q_eff_sat[4] - q_meas[4]), profile.e_cap_prox_rad + 1e-9)
        self.assertLess(float(q_eff_sat[7] - q_meas[7]), profile.e_cap_yaw_dist_rad + 1e-9)

        # Excess closing velocity activates braking (reduces q_eff relative to zero velocity)
        _, q_eff_fast = profile.shape_command_rad(q_far, q_far, q_meas, np.full(20, 2.0), lo, hi, 0.02)
        self.assertTrue(np.all(q_eff_fast < q_eff_sat + 1e-9))
        self.assertLess(float(q_eff_fast[4]), float(q_eff_sat[4]))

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

            # Interactive wrong token & non-interactive empty operator ID rejected; 'SEATED' accepted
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


if __name__ == "__main__":
    unittest.main()

"""Closed-Loop 2x2 (`left/right` x `no_tactile/with_tactile`) Tianji M6-S 7-DoF + `A3.2_v1.2` Demo Runner (0-GPU CPU).

Executes physically simulated 27-DoF (`7` Tianji MARVIN M6-S arm joints + `20` official `A3.2_v1.2` hand joints,
ZERO floating hand, ZERO magic teleportation, ZERO privileged observations!) closed-loop demos using our
already-certified `A3.2_v1.2` + `SDK 2.0.0` pure-NumPy 2x2 Actor bundles:
  1. Single-screw (`mode="single"`):
       - Starts at a tilted/offset pre-approach pose (`+55 mm` Z, `-25 mm` X, `+12 deg` pitch, `-10 deg` roll).
       - 7-DoF quintic `ARM_ALIGN` -> `WRIST_LOCK` -> 50 Hz fixed-wrist `SCREWING` (zero-shot certified bundle!) ->
         `SAFE_RELEASE` -> 7-DoF quintic `ARM_RETRACT`.
  2. Multi-screw 4x5 20-knob (`mode="all20"`):
       - Sequential 20-knob tightening across the entire 4x5 birch board with 3-segment 7-DoF joint-space
         quintic transits (`lift +45 mm` -> Cartesian-interpolated 7-DoF `glide` -> `lower`) between every screw,
         rigid 7-DoF wrist hold during screwing, and full contact/force/limit/drift audit!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import mujoco
import numpy as np

from a32_knob_sim2real.compliant_force_guard import (
    DEFAULT_KNOB_COMPLIANT_GUARD,
    CompliantForceGuardConfig,
    apply_compliant_hand_actuator_gains,
    apply_compliant_substep_impedance,
    compute_force_statistics,
)
from a32_knob_sim2real.deploy_real_hand import Sim2RealKnobController, resolve_side_bundle_dir
from a32_knob_sim2real.gait_math import CONTROL_DT, TACTILE_SIM_FORCE_FULL_SCALE_N
from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    VALID_HAND_SIDES,
    rad_to_sdk2_deg,
    sdk2_deg_to_rad,
    sdk2_rotary_violations,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    TOUCH_SLOT_COUNT,
    VALID_MODALITIES,
    TactileDRParams,
    TactileProxyConfig,
    apply_tactile_dr,
)
from a32_knob_sim2real.tianji_arm import (
    TIANJI_M6S_LOWER_DEG_7,
    TIANJI_M6S_LOWER_RAD_7,
    TIANJI_M6S_UPPER_DEG_7,
    TIANJI_M6S_UPPER_RAD_7,
    apply_palm_orientation_adjustment,
    check_j6_j7_coupling,
    check_tianji_joint_limits_deg,
    pose_xyz_rpy_to_se3,
    quat_wxyz_to_rotmat,
    rotation_error_deg,
)
from a32_knob_sim2real.tianji_sim_scene import (
    DEFAULT_ARM_SEED_RAD,
    build_tianji_a32_scene,
    solve_tianji_palm_ik_mujoco,
)


_FINGER_LINK_SLOTS: tuple[tuple[str, int], ...] = (
    ("thumb_distal_phalanx_link", 0),
    ("index_distal_phalanx_link", 1),
    ("middle_distal_phalanx_link", 2),
    ("ring_distal_phalanx_link", 3),
    ("little_distal_phalanx_link", 4),
    ("palm_link", 5),
)
_FINGER_CENTROID_SCALE_M = 0.015
_PALM_CENTROID_SCALE_M = 0.040
_RING_LITTLE_TUCKED_MULTI_Q8 = np.array([1.15, 0.0, 1.45, 1.10, 1.20, 0.0, 1.45, 1.10], dtype=np.float64)


def _quintic_blend(frac: float) -> float:
    s = min(1.0, max(0.0, float(frac)))
    return 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5


def _build_body_classification(m: mujoco.MjModel, side: str, active_knob_name: str, all_knob_names: list[str]) -> dict[str, Any]:
    """Map MuJoCo body IDs to 6-slot finger groups, arm/adapter, column/foot, table, board, and knobs."""
    finger_prefixes = ("thumb", "index", "middle", "ring", "little")
    slot_body_ids: dict[int, int] = {}
    hand_bids: set[int] = set()
    arm_bids: set[int] = set()
    column_bids: set[int] = set()
    table_bids: set[int] = set()
    board_bid = m.body("birch_board").id
    active_knob_bid = m.body(active_knob_name).id
    knob_bid_set = {m.body(kn).id for kn in all_knob_names}

    arm_prefixes = (f"{side}_base_link", f"{side}_link", f"{side}_sdk_flange")
    for bid in range(m.nbody):
        bname = m.body(bid).name
        if bname in ("tsensei_support_column", "tsensei_support_foot"):
            column_bids.add(bid)
        elif bname == "workbench_table":
            table_bids.add(bid)
        elif any(bname.startswith(pref) for pref in arm_prefixes):
            arm_bids.add(bid)
        elif bname == "palm_link":
            hand_bids.add(bid)
            slot_body_ids[bid] = 5
        else:
            for gi, pref in enumerate(finger_prefixes):
                if bname.startswith(pref + "_"):
                    hand_bids.add(bid)
                    slot_body_ids[bid] = gi
                    break

    return {
        "slot_body_ids": slot_body_ids,
        "hand_bids": hand_bids,
        "arm_bids": arm_bids,
        "column_bids": column_bids,
        "table_bids": table_bids,
        "board_bid": board_bid,
        "active_knob_bid": active_knob_bid,
        "knob_bid_set": knob_bid_set,
    }


def _measure_step_contacts(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    cls: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float]:
    """Measure per-slot 6D resultant 3D force ||sum(F_world)||_2, centroids & all collision forces (board, table, column/foot, neighbors, arm)."""
    slot_f_world = np.zeros((TOUCH_SLOT_COUNT, 3), dtype=np.float64)
    slot_uv_num = np.zeros((TOUCH_SLOT_COUNT, 2), dtype=np.float64)
    slot_w = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
    board_n = 0.0
    table_n = 0.0
    column_n = 0.0
    nbr_n = 0.0
    arm_col_n = 0.0

    cf = np.zeros(6, dtype=np.float64)
    hand_bids = cls["hand_bids"]
    arm_bids = cls["arm_bids"]
    column_bids = cls["column_bids"]
    table_bids = cls["table_bids"]
    board_bid = cls["board_bid"]
    active_knob_bid = cls["active_knob_bid"]
    knob_bids = cls["knob_bid_set"]
    slot_body_ids = cls["slot_body_ids"]

    for ci in range(int(d.ncon)):
        con = d.contact[ci]
        b1 = int(m.geom_bodyid[con.geom1])
        b2 = int(m.geom_bodyid[con.geom2])
        mujoco.mj_contactForce(m, d, ci, cf)
        fmag = float(np.linalg.norm(cf[:3]))
        if fmag <= 1e-9:
            continue

        # Birch board collision (hand or arm hitting birch board)
        if (b1 == board_bid and (b2 in hand_bids or b2 in arm_bids)) or (
            b2 == board_bid and (b1 in hand_bids or b1 in arm_bids)
        ):
            board_n += fmag

        # Workbench table collision (hand or arm hitting table/legs)
        if (b1 in table_bids and (b2 in hand_bids or b2 in arm_bids)) or (
            b2 in table_bids and (b1 in hand_bids or b1 in arm_bids)
        ):
            table_n += fmag

        # Support column / footplate collision (hand or arm hitting column or ground footplate)
        if (b1 in column_bids and (b2 in hand_bids or b2 in arm_bids)) or (
            b2 in column_bids and (b1 in hand_bids or b1 in arm_bids)
        ):
            column_n += fmag

        # Arm/adapter collision with board, table, column/foot, any knob, OR arm self-collision
        arm_other = {board_bid} | table_bids | column_bids | knob_bids | arm_bids
        if (b1 in arm_bids and b2 in arm_other) or (b2 in arm_bids and b1 in arm_other):
            arm_col_n += fmag

        # Neighbor knob collision (hand hitting non-active knob)
        if (b1 in hand_bids and b2 in knob_bids and b2 != active_knob_bid) or (
            b2 in hand_bids and b1 in knob_bids and b1 != active_knob_bid
        ):
            nbr_n += fmag

        # 6-slot fingertip/palm vector resultant force ||sum(F_world)||_2 + link-local (X, Y) centroid
        for sb, other, sign in ((b1, b2, 1.0), (b2, b1, -1.0)):
            if sb in slot_body_ids and other in (active_knob_bid, board_bid, *knob_bids):
                si = slot_body_ids[sb]
                f_world = sign * (con.frame.reshape(3, 3).T @ cf[:3])
                slot_f_world[si] += f_world
                local_p = (con.pos - d.xpos[sb]) @ d.xmat[sb].reshape(3, 3)
                scale = _PALM_CENTROID_SCALE_M if si == 5 else _FINGER_CENTROID_SCALE_M
                slot_uv_num[si, 0] += fmag * float(np.clip(local_p[0] / scale, -1.0, 1.0))
                slot_uv_num[si, 1] += fmag * float(np.clip(local_p[1] / scale, -1.0, 1.0))
                slot_w[si] += fmag

    slot_f = np.linalg.norm(slot_f_world, axis=1)
    centroid_uv = np.zeros((TOUCH_SLOT_COUNT, 2), dtype=np.float64)
    nz = slot_w > 1e-9
    centroid_uv[nz] = np.clip(slot_uv_num[nz] / slot_w[nz, None], -1.0, 1.0)
    return slot_f, centroid_uv, board_n, table_n, column_n, nbr_n, arm_col_n


def _step_control_tick(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    *,
    q_arm_target_rad: np.ndarray,
    q_hand_target_rad: np.ndarray,
    cls: dict[str, Any],
    substeps: int = 40,
    hand_qadr: np.ndarray | None = None,
    hand_dadr: np.ndarray | None = None,
    hand_cmd_state: np.ndarray | None = None,
    urdf_lo20: np.ndarray | None = None,
    urdf_hi20: np.ndarray | None = None,
    force_guard: CompliantForceGuardConfig | None = None,
    ecap_20: np.ndarray | None = None,
) -> dict[str, Any]:
    """Advance physics by 1 control tick (50 Hz = 40 substeps @ 2 kHz) and return force telemetry."""
    d.ctrl[:7] = q_arm_target_rad
    use_guard = (
        force_guard is not None
        and force_guard.enabled
        and hand_qadr is not None
        and hand_dadr is not None
        and hand_cmd_state is not None
        and urdf_lo20 is not None
        and urdf_hi20 is not None
    )
    if not use_guard:
        d.ctrl[7:27] = q_hand_target_rad
    cur_cmd = hand_cmd_state.copy() if hand_cmd_state is not None else q_hand_target_rad.copy()
    dt_sub = float(m.opt.timestep)

    sub_peak_f6 = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
    board_peak = 0.0
    table_peak = 0.0
    column_peak = 0.0
    nbr_peak = 0.0
    arm_col_peak = 0.0
    last_f6 = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
    last_uv = np.zeros((TOUCH_SLOT_COUNT, 2), dtype=np.float64)

    for sub in range(substeps):
        if use_guard:
            cur_cmd, q_eff = apply_compliant_substep_impedance(
                cur_cmd,
                q_hand_target_rad,
                d.qpos[hand_qadr],
                d.qvel[hand_dadr],
                urdf_lo20,
                urdf_hi20,
                dt_sub,
                force_guard,
                ecap_20=ecap_20,
            )
            d.ctrl[7:27] = q_eff
        mujoco.mj_step(m, d)
        if sub % 4 == 3 or sub == substeps - 1:
            f6, uv, bn, tn, cn, nn, an = _measure_step_contacts(m, d, cls)
            sub_peak_f6 = np.maximum(sub_peak_f6, f6)
            board_peak = max(board_peak, bn)
            table_peak = max(table_peak, tn)
            column_peak = max(column_peak, cn)
            nbr_peak = max(nbr_peak, nn)
            arm_col_peak = max(arm_col_peak, an)
            if sub == substeps - 1:
                last_f6, last_uv = f6, uv

    return {
        "slot_f6": last_f6,
        "slot_uv": last_uv,
        "sub_f3": sub_peak_f6[:3],
        "f3": last_f6[:3],
        "board_n": max(board_peak, table_peak),
        "table_n": table_peak,
        "column_n": column_peak,
        "nbr_n": nbr_peak,
        "arm_col_n": arm_col_peak,
        "hand_cmd_state": cur_cmd,
    }


def _plan_7dof_cartesian_glide(
    m: mujoco.MjModel,
    d_ik: mujoco.MjData,
    *,
    arm_qpos_adr: np.ndarray,
    arm_dof_adr: np.ndarray,
    palm_bid: int,
    p_start_m: np.ndarray,
    p_end_m: np.ndarray,
    R_palm: np.ndarray,
    q_start_rad: np.ndarray,
    q_rest_rad: np.ndarray,
    n_steps: int,
) -> np.ndarray:
    """Plan a smooth 7-DoF joint-space trajectory along a quintic Cartesian palm glide at constant clearance Z."""
    qs = np.empty((n_steps, 7), dtype=np.float64)
    q_prev = q_start_rad.copy()
    for i in range(n_steps):
        alpha = _quintic_blend((i + 1) / float(n_steps))
        p_t = (1.0 - alpha) * p_start_m + alpha * p_end_m
        q_sol, pe, re = solve_tianji_palm_ik_mujoco(
            m, d_ik,
            arm_qpos_adr=arm_qpos_adr,
            arm_dof_adr=arm_dof_adr,
            palm_body_id=palm_bid,
            target_palm_pos_m=p_t,
            target_palm_rot=R_palm,
            q_init_rad=q_prev,
            q_rest_rad=q_rest_rad,
            max_iters=100,
        )
        if pe > 0.5 or re > 0.3:
            raise RuntimeError(f"7-DoF glide IK error: pe={pe:.3f}mm re={re:.3f}deg")
        qs[i] = q_sol
        q_prev = q_sol
    return qs


def run_tianji_demo(
    *,
    mode: str,
    hand_side: str,
    obs_modality: str,
    bundle_dir: Path,
    out_dir: Path,
    goal_turns: float = 9.0,
    max_knob_seconds: float = 100.0,
    trace_stride: int = 2,
    tuck_ring_little_for_multi: bool = True,
    force_guard: CompliantForceGuardConfig | None = None,
) -> dict[str, Any]:
    """Run closed-loop 7-DoF Tianji M6-S + A3.2_v1.2 demo (`single` or `all20`) and save trace + audit report."""
    if mode not in ("single", "all20"):
        raise ValueError(f"Invalid mode={mode!r}")
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}")
    if obs_modality not in VALID_MODALITIES:
        raise ValueError(f"Invalid obs_modality={obs_modality!r}")

    t_wall0 = time.perf_counter()
    guard = DEFAULT_KNOB_COMPLIANT_GUARD if force_guard is None else force_guard
    side_bundle = resolve_side_bundle_dir(bundle_dir, hand_side=hand_side, expected_obs_modality=obs_modality)
    ctrl_kwargs: dict[str, Any] = {
        "hand_side": hand_side,
        "obs_modality": obs_modality,
        "dt": CONTROL_DT,
        "slew_rate_rad_s": float(guard.slew_rad_s) if guard.enabled else 5.0,
        "startup_ramp_s": 0.0,
        "enforce_sdk2_limits": True,
        "dry_run": True,
    }
    if guard.enabled:
        ctrl_kwargs.update({
            "min_freq_hz": float(guard.min_freq_hz),
            "max_freq_hz": float(guard.max_freq_hz),
            "residual_scale": float(guard.residual_scale),
            "blend_steps": int(guard.blend_steps),
        })
    ctrl = Sim2RealKnobController(side_bundle, **ctrl_kwargs)
    if mode == "all20" and tuck_ring_little_for_multi:
        ctrl.q_start20[12:] = _RING_LITTLE_TUCKED_MULTI_Q8
        ctrl.q_rl_curled8 = _RING_LITTLE_TUCKED_MULTI_Q8.copy()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build exact 27-DoF Tianji M6-S + Adapter + A3.2_v1.2 scene
    scene_meta = build_tianji_a32_scene(
        out_dir / "scene",
        hand_side=hand_side,
        mode=mode,
        nominal_palm_in_knob_xyz_m=ctrl.cfg["hand_position_in_knob_frame_m"],
        nominal_palm_quat_wxyz=ctrl.cfg["hand_quaternion_wxyz"],
        start_qpos_rad_20=ctrl.q_start20,
    )

    m = mujoco.MjModel.from_xml_path(scene_meta["scene_xml"])
    # Apply real-hardware compliant motor servo gains & lever-arm-scaled torque caps (ZERO physics/contact changes!)
    apply_compliant_hand_actuator_gains(m, list(range(7, 27)), guard)
    ecap_20 = guard.per_joint_deflection_cap_rad()
    d = mujoco.MjData(m)
    d_ik = mujoco.MjData(m)

    arm_qadr = np.array([m.jnt_qposadr[m.joint(jn).id] for jn in scene_meta["arm_joints"]], dtype=np.int32)
    arm_dadr = np.array([m.jnt_dofadr[m.joint(jn).id] for jn in scene_meta["arm_joints"]], dtype=np.int32)
    hand_qadr = np.array([m.jnt_qposadr[m.joint(jn).id] for jn in scene_meta["hand_joints"]], dtype=np.int32)
    hand_dadr = np.array([m.jnt_dofadr[m.joint(jn).id] for jn in scene_meta["hand_joints"]], dtype=np.int32)
    palm_bid = m.body(scene_meta["hand_base_link"]).id

    knobs = scene_meta["knobs"]
    hole_ik = scene_meta["hole_ik"]
    all_knob_names = [k["name"] for k in knobs]
    knob_rot_qadr = [int(m.jnt_qposadr[m.joint(k["rot_joint"]).id]) for k in knobs]
    T_world_from_board = np.asarray(scene_meta["T_world_from_board"], dtype=np.float64).reshape(4, 4)
    R_palm_in_board = quat_wxyz_to_rotmat(scene_meta["nominal_palm_quat_wxyz"])
    p_palm_rel = np.asarray(scene_meta["nominal_palm_in_knob_xyz_m"], dtype=np.float64)
    R_palm_world = T_world_from_board[:3, :3] @ R_palm_in_board

    # Compute initial Tianji pre-approach pose (in native world frame!)
    if mode == "single":
        # Start offset & tilted (+55mm Z, -25mm board-X, pitch +12 deg, roll +/-10 deg) so alignment is clearly visible!
        k0x, k0y = float(knobs[0]["xy_m"][0]), float(knobs[0]["xy_m"][1])
        T_board_engage = np.eye(4, dtype=np.float64)
        T_board_engage[:3, :3] = R_palm_in_board
        T_board_engage[:3, 3] = np.array([k0x + p_palm_rel[0], k0y + p_palm_rel[1], p_palm_rel[2]])
        roll_sign = -1.0 if hand_side == "left" else 1.0
        T_board_pre = apply_palm_orientation_adjustment(T_board_engage, [10.0 * roll_sign, 12.0, 0.0])
        T_board_pre[:3, 3] += np.array([-0.025, 0.0, 0.055])
        T_world_pre = T_world_from_board @ T_board_pre
        q_arm_init, pe_pre, re_pre = solve_tianji_palm_ik_mujoco(
            m, d_ik,
            arm_qpos_adr=arm_qadr,
            arm_dof_adr=arm_dadr,
            palm_body_id=palm_bid,
            target_palm_pos_m=T_world_pre[:3, 3],
            target_palm_rot=T_world_pre[:3, :3],
            q_init_rad=np.asarray(hole_ik[0]["q_clear_rad"], dtype=np.float64),
            q_rest_rad=DEFAULT_ARM_SEED_RAD[hand_side],
            max_iters=220,
        )
        if pe_pre > 0.5 or re_pre > 0.3:
            q_arm_init = np.asarray(hole_ik[0]["q_clear_rad"], dtype=np.float64)
    else:
        q_arm_init = np.asarray(hole_ik[0]["q_clear_rad"], dtype=np.float64)

    # Reset simulation state
    mujoco.mj_resetData(m, d)
    d.qpos[arm_qadr] = q_arm_init
    d.qpos[hand_qadr] = ctrl.q_start20
    d.ctrl[:7] = q_arm_init
    d.ctrl[7:27] = ctrl.q_start20
    mujoco.mj_forward(m, d)

    tactile_cfg = TactileProxyConfig(force_full_scale=TACTILE_SIM_FORCE_FULL_SCALE_N)
    tactile_dr = TactileDRParams.nominal()
    is_tactile = obs_modality == MODALITY_WITH_TACTILE

    qpos_trace: list[np.ndarray] = []
    frames_tel: list[dict[str, Any]] = []
    completed = [False] * len(knobs)
    knob_reports: list[dict[str, Any]] = []
    tick_idx = 0
    sdk2_violations = 0
    tianji_limit_violations = 0
    max_board_n_all = 0.0
    max_table_n_all = 0.0
    max_column_n_all = 0.0
    max_nbr_n_all = 0.0
    max_arm_col_n_all = 0.0
    max_wrist_drift_mm_all = 0.0
    max_wrist_drift_deg_all = 0.0
    min_joint_margin_deg_all = 999.0
    min_j67_margin_deg_all = 999.0

    all_tick_f3_max: list[float] = []
    all_tick_sub_f3_max: list[float] = []
    screw_tick_f3_max: list[float] = []
    screw_tick_sub_f3_max: list[float] = []
    phase_over_4n: dict[str, int] = {}
    phase_sub_over_4n: dict[str, int] = {}

    def _record_tick(
        phase: str,
        k_idx: int,
        tel_step: dict[str, Any],
        *,
        wrist_locked: bool,
        wrist_drift_mm: float = 0.0,
        wrist_drift_deg: float = 0.0,
        force_record: bool = False,
    ) -> None:
        nonlocal tick_idx, max_board_n_all, max_table_n_all, max_column_n_all, max_nbr_n_all, max_arm_col_n_all
        max_board_n_all = max(max_board_n_all, float(tel_step["board_n"]))
        max_table_n_all = max(max_table_n_all, float(tel_step["table_n"]))
        max_column_n_all = max(max_column_n_all, float(tel_step["column_n"]))
        max_nbr_n_all = max(max_nbr_n_all, float(tel_step["nbr_n"]))
        max_arm_col_n_all = max(max_arm_col_n_all, float(tel_step["arm_col_n"]))

        f3_pk = float(np.max(tel_step["f3"]))
        sub_pk = float(np.max(tel_step["sub_f3"]))
        all_tick_f3_max.append(f3_pk)
        all_tick_sub_f3_max.append(sub_pk)
        if phase == "SCREWING":
            screw_tick_f3_max.append(f3_pk)
            screw_tick_sub_f3_max.append(sub_pk)
        if f3_pk > 4.0:
            phase_over_4n[phase] = phase_over_4n.get(phase, 0) + 1
        if sub_pk > 4.0:
            phase_sub_over_4n[phase] = phase_sub_over_4n.get(phase, 0) + 1

        if force_record or (tick_idx % trace_stride == 0):
            k_turns = max(0.0, -float(d.qpos[knob_rot_qadr[k_idx]]) / (2.0 * math.pi))
            tot_turns = sum(max(0.0, -float(d.qpos[adr]) / (2.0 * math.pi)) for adr in knob_rot_qadr)
            q_arm_deg = np.rad2deg(d.qpos[arm_qadr]).tolist()
            qpos_trace.append(d.qpos.copy())
            frames_tel.append({
                "t": round(tick_idx * CONTROL_DT, 3),
                "phase": phase,
                "k": int(k_idx),
                "completed": list(completed),
                "k_turns": round(k_turns, 3),
                "tot_turns": round(tot_turns, 2),
                "f3": [round(float(v), 3) for v in tel_step["f3"]],
                "sub_f3": [round(float(v), 3) for v in tel_step["sub_f3"]],
                "board_n": round(float(tel_step["board_n"]), 3),
                "table_n": round(float(tel_step["table_n"]), 3),
                "column_n": round(float(tel_step["column_n"]), 3),
                "nbr_n": round(float(tel_step["nbr_n"]), 3),
                "arm_col_n": round(float(tel_step["arm_col_n"]), 3),
                "wrist_locked": bool(wrist_locked),
                "wrist_drift_mm": round(float(wrist_drift_mm), 3),
                "wrist_drift_deg": round(float(wrist_drift_deg), 3),
                "palm_xyz": [round(float(v), 4) for v in d.xpos[palm_bid]],
                "arm_q_deg": [round(float(v), 1) for v in q_arm_deg],
            })
        tick_idx += 1

    def _check_arm_limits() -> None:
        nonlocal tianji_limit_violations, min_joint_margin_deg_all, min_j67_margin_deg_all
        qd = np.rad2deg(d.qpos[arm_qadr])
        if check_tianji_joint_limits_deg(qd, check_coupling=True):
            tianji_limit_violations += 1
        min_joint_margin_deg_all = min(
            min_joint_margin_deg_all,
            float(np.min(qd - TIANJI_M6S_LOWER_DEG_7)),
            float(np.min(TIANJI_M6S_UPPER_DEG_7 - qd)),
        )
        _, max_q7 = check_j6_j7_coupling(float(qd[5]), float(qd[6]), margin_deg=0.0)
        min_j67_margin_deg_all = min(min_j67_margin_deg_all, float(max_q7 - abs(qd[6])))

    # ---- Execute all knobs sequentially (1 knob for `single`, 20 knobs for `all20`) ----
    q_arm_cur = q_arm_init.copy()

    for k_idx, kspec in enumerate(knobs):
        cls = _build_body_classification(m, hand_side, kspec["name"], all_knob_names)
        q_engage = np.asarray(hole_ik[k_idx]["q_engage_rad"], dtype=np.float64)
        q_clear = np.asarray(hole_ik[k_idx]["q_clear_rad"], dtype=np.float64)

        # Phase A: Move 7-DoF Tianji arm to knob engage pose
        if k_idx == 0:
            if mode == "single":
                # 2-stage safe approach: (1) align orientation high above knob -> q_clear, (2) lower straight down -> q_engage
                n_orient = 45
                q_from = q_arm_cur.copy()
                for si in range(n_orient):
                    alpha = _quintic_blend((si + 1) / float(n_orient))
                    q_t = (1.0 - alpha) * q_from + alpha * q_clear
                    ts = _step_control_tick(m, d, q_arm_target_rad=q_t, q_hand_target_rad=ctrl.q_start20, cls=cls)
                    _check_arm_limits()
                    _record_tick("ARM_ALIGN", k_idx, ts, wrist_locked=False)
                n_lower = 32
                for si in range(n_lower):
                    alpha = _quintic_blend((si + 1) / float(n_lower))
                    q_t = (1.0 - alpha) * q_clear + alpha * q_engage
                    ts = _step_control_tick(m, d, q_arm_target_rad=q_t, q_hand_target_rad=ctrl.q_start20, cls=cls)
                    _check_arm_limits()
                    _record_tick("ARM_ALIGN", k_idx, ts, wrist_locked=False)
            else:
                n_lower = 26
                q_from = q_arm_cur.copy()
                for si in range(n_lower):
                    alpha = _quintic_blend((si + 1) / float(n_lower))
                    q_t = (1.0 - alpha) * q_from + alpha * q_engage
                    ts = _step_control_tick(m, d, q_arm_target_rad=q_t, q_hand_target_rad=ctrl.q_start20, cls=cls)
                    _check_arm_limits()
                    _record_tick("ARM_TRANSIT", k_idx, ts, wrist_locked=False)
            q_arm_cur = q_engage.copy()
        else:
            # 3-segment 7-DoF joint-space transit: lift -> Cartesian-guided glide -> lower
            prev_clear = np.asarray(hole_ik[k_idx - 1]["q_clear_rad"], dtype=np.float64)
            # 1. Lift (+45 mm)
            n_lift = 22
            q_from = q_arm_cur.copy()
            for si in range(n_lift):
                alpha = _quintic_blend((si + 1) / float(n_lift))
                q_t = (1.0 - alpha) * q_from + alpha * prev_clear
                ts = _step_control_tick(m, d, q_arm_target_rad=q_t, q_hand_target_rad=ctrl.q_start20, cls=cls)
                _check_arm_limits()
                _record_tick("ARM_TRANSIT", k_idx, ts, wrist_locked=False)
            # 2. Glide (+45 mm clearance across board, mapped into native world coordinates)
            p_prev_b = np.array([knobs[k_idx - 1]["xy_m"][0] + p_palm_rel[0], knobs[k_idx - 1]["xy_m"][1] + p_palm_rel[1], p_palm_rel[2] + 0.045, 1.0])
            p_next_b = np.array([kspec["xy_m"][0] + p_palm_rel[0], kspec["xy_m"][1] + p_palm_rel[1], p_palm_rel[2] + 0.045, 1.0])
            p_prev_w = (T_world_from_board @ p_prev_b)[:3]
            p_next_w = (T_world_from_board @ p_next_b)[:3]
            dist_xy = float(np.linalg.norm(p_next_w[:2] - p_prev_w[:2]))
            n_glide = max(18, int(round(dist_xy / (0.18 * CONTROL_DT))))
            glide_qs = _plan_7dof_cartesian_glide(
                m, d_ik,
                arm_qpos_adr=arm_qadr, arm_dof_adr=arm_dadr, palm_bid=palm_bid,
                p_start_m=p_prev_w, p_end_m=p_next_w, R_palm=R_palm_world,
                q_start_rad=prev_clear, q_rest_rad=DEFAULT_ARM_SEED_RAD[hand_side],
                n_steps=n_glide,
            )
            for q_t in glide_qs:
                ts = _step_control_tick(m, d, q_arm_target_rad=q_t, q_hand_target_rad=ctrl.q_start20, cls=cls)
                _check_arm_limits()
                _record_tick("ARM_TRANSIT", k_idx, ts, wrist_locked=False)
            # 3. Lower onto target knob
            n_low = 22
            q_from = glide_qs[-1].copy()
            for si in range(n_low):
                alpha = _quintic_blend((si + 1) / float(n_low))
                q_t = (1.0 - alpha) * q_from + alpha * q_engage
                ts = _step_control_tick(m, d, q_arm_target_rad=q_t, q_hand_target_rad=ctrl.q_start20, cls=cls)
                _check_arm_limits()
                _record_tick("ARM_TRANSIT", k_idx, ts, wrist_locked=False)
            q_arm_cur = q_engage.copy()

        # Brief settle & lock Tianji 7-DoF wrist rigidly
        for _ in range(14 if mode == "single" else 8):
            ts = _step_control_tick(m, d, q_arm_target_rad=q_arm_cur, q_hand_target_rad=ctrl.q_start20, cls=cls)
            _record_tick("WRIST_LOCK", k_idx, ts, wrist_locked=True)

        p_lock = d.xpos[palm_bid].copy()
        R_lock = d.xmat[palm_bid].reshape(3, 3).copy()

        # Phase B: 50 Hz Fixed-Wrist A3.2_v1.2 + SDK 2.0.0 Screwing (7-DoF Tianji arm strictly locked!)
        q_hand_init = d.qpos[hand_qadr].copy()
        ctrl.reset(q_hand_init)
        hand_cmd_state = d.ctrl[7:27].copy()
        prev_t_force = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
        prev_t_valid = np.ones(TOUCH_SLOT_COUNT, dtype=np.float64)
        last_f6 = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
        last_uv = np.zeros((TOUCH_SLOT_COUNT, 2), dtype=np.float64)

        max_steps = int(round(max_knob_seconds / CONTROL_DT))
        k_f3_max_list: list[float] = []
        k_sub_f3_max_list: list[float] = []
        k_board_max = 0.0
        k_nbr_max = 0.0
        k_arm_col_max = 0.0
        k_drift_mm_max = 0.0
        k_drift_deg_max = 0.0
        screw_ticks = 0

        for si in range(max_steps):
            q_meas_rad = d.qpos[hand_qadr].copy()
            qd_meas_rad = d.qvel[hand_dadr].copy()
            q_meas_deg = np.rad2deg(q_meas_rad)
            qd_meas_deg = np.rad2deg(qd_meas_rad)

            t_frame = None
            if is_tactile:
                raw_norm = np.clip(last_f6 / TACTILE_SIM_FORCE_FULL_SCALE_N, 0.0, 1.0)
                t_frame = apply_tactile_dr(
                    raw_norm,
                    dr_params=tactile_dr,
                    config=tactile_cfg,
                    raw_centroid_uv=last_uv,
                    prev_force_norm=prev_t_force,
                    prev_valid_mask=prev_t_valid,
                    elapsed_s=si * CONTROL_DT,
                )
                prev_t_force = t_frame.force_norm.astype(np.float64)
                prev_t_valid = t_frame.valid_mask.astype(np.float64)

            q_cmd_deg, _ = ctrl.step_sdk2_deg(
                q_meas_deg,
                qd_meas_deg,
                tactile_frame=t_frame,
                apply_slew_clamp=(not guard.enabled),
            )
            q_cmd_rad = sdk2_deg_to_rad(q_cmd_deg)
            if sdk2_rotary_violations(q_cmd_rad):
                sdk2_violations += 1

            ts = _step_control_tick(
                m,
                d,
                q_arm_target_rad=q_arm_cur,
                q_hand_target_rad=q_cmd_rad,
                cls=cls,
                hand_qadr=hand_qadr,
                hand_dadr=hand_dadr,
                hand_cmd_state=hand_cmd_state,
                urdf_lo20=ctrl.urdf_lo20,
                urdf_hi20=ctrl.urdf_hi20,
                force_guard=guard,
                ecap_20=ecap_20,
            )
            hand_cmd_state = ts["hand_cmd_state"]
            if guard.enabled:
                ctrl.q_cmd20 = hand_cmd_state.copy()
            _check_arm_limits()

            last_f6 = ts["slot_f6"]
            last_uv = ts["slot_uv"]
            drift_mm = float(np.linalg.norm(d.xpos[palm_bid] - p_lock) * 1000.0)
            drift_deg = rotation_error_deg(d.xmat[palm_bid].reshape(3, 3), R_lock)
            k_drift_mm_max = max(k_drift_mm_max, drift_mm)
            k_drift_deg_max = max(k_drift_deg_max, drift_deg)
            max_wrist_drift_mm_all = max(max_wrist_drift_mm_all, drift_mm)
            max_wrist_drift_deg_all = max(max_wrist_drift_deg_all, drift_deg)

            k_f3_max_list.append(float(np.max(ts["f3"])))
            k_sub_f3_max_list.append(float(np.max(ts["sub_f3"])))
            k_board_max = max(k_board_max, float(ts["board_n"]))
            k_nbr_max = max(k_nbr_max, float(ts["nbr_n"]))
            k_arm_col_max = max(k_arm_col_max, float(ts["arm_col_n"]))
            screw_ticks += 1

            _record_tick(
                "SCREWING",
                k_idx,
                ts,
                wrist_locked=True,
                wrist_drift_mm=drift_mm,
                wrist_drift_deg=drift_deg,
            )

            turns_now = max(0.0, -float(d.qpos[knob_rot_qadr[k_idx]]) / (2.0 * math.pi))
            if turns_now >= goal_turns:
                completed[k_idx] = True
                break

        turns_final = max(0.0, -float(d.qpos[knob_rot_qadr[k_idx]]) / (2.0 * math.pi))
        dur_s = screw_ticks * CONTROL_DT
        rpm = (turns_final / max(dur_s, 0.1)) * 60.0
        f3_arr = np.asarray(k_f3_max_list, dtype=np.float64)
        sub_arr = np.asarray(k_sub_f3_max_list, dtype=np.float64)
        pct_le_4n = float(np.mean(f3_arr <= 4.0) * 100.0) if len(f3_arr) else 100.0
        sub_pct_le_4n = float(np.mean(sub_arr <= 4.0) * 100.0) if len(sub_arr) else 100.0
        p90_f = float(np.percentile(f3_arr, 90)) if len(f3_arr) else 0.0

        knob_reports.append({
            "index": k_idx,
            "name": kspec["name"],
            "cell": kspec["cell"],
            "completed": bool(completed[k_idx]),
            "turns": round(turns_final, 3),
            "duration_s": round(dur_s, 2),
            "rpm": round(rpm, 1),
            "pct_le_4N": round(pct_le_4n, 2),
            "sub_pct_le_4N": round(sub_pct_le_4n, 2),
            "p90_f_n": round(p90_f, 3),
            "max_board_n": round(k_board_max, 4),
            "max_nbr_n": round(k_nbr_max, 4),
            "max_arm_col_n": round(k_arm_col_max, 4),
            "max_wrist_drift_mm": round(k_drift_mm_max, 3),
            "max_wrist_drift_deg": round(k_drift_deg_max, 3),
        })

        # Phase C: Smooth cosine SAFE_RELEASE back to wide open `q_start20`
        n_rel = 20 if mode == "single" else 16
        q_rel_from = d.ctrl[7:27].copy()
        for si in range(n_rel):
            alpha = 0.5 - 0.5 * math.cos(math.pi * (si + 1) / float(n_rel))
            q_h = (1.0 - alpha) * q_rel_from + alpha * ctrl.q_start20
            ts = _step_control_tick(m, d, q_arm_target_rad=q_arm_cur, q_hand_target_rad=q_h, cls=cls)
            _record_tick("SAFE_RELEASE", k_idx, ts, wrist_locked=True)

    # Phase D: Final 7-DoF Tianji safe retract above last knob
    last_k = len(knobs) - 1
    cls_last = _build_body_classification(m, hand_side, knobs[last_k]["name"], all_knob_names)
    q_final_clear = np.asarray(hole_ik[last_k]["q_clear_rad"], dtype=np.float64)
    n_ret = 50 if mode == "single" else 28
    q_from = q_arm_cur.copy()
    for si in range(n_ret):
        alpha = _quintic_blend((si + 1) / float(n_ret))
        q_t = (1.0 - alpha) * q_from + alpha * q_final_clear
        ts = _step_control_tick(m, d, q_arm_target_rad=q_t, q_hand_target_rad=ctrl.q_start20, cls=cls_last)
        _check_arm_limits()
        _record_tick("ARM_RETRACT", last_k, ts, wrist_locked=False, force_record=(si == n_ret - 1))

    n_comp = sum(1 for c in completed if c)
    mean_rpm = float(np.mean([r["rpm"] for r in knob_reports]))
    mean_le4 = float(np.mean([r["pct_le_4N"] for r in knob_reports]))
    mean_sub_le4 = float(np.mean([r["sub_pct_le_4N"] for r in knob_reports]))
    mean_p90 = float(np.mean([r["p90_f_n"] for r in knob_reports]))
    tot_turns = float(sum(r["turns"] for r in knob_reports))
    all_f3_stats = compute_force_statistics(all_tick_f3_max, limit_n=4.0)
    all_sub_stats = compute_force_statistics(all_tick_sub_f3_max, limit_n=4.0)
    screw_f3_stats = compute_force_statistics(screw_tick_f3_max, limit_n=4.0)
    screw_sub_stats = compute_force_statistics(screw_tick_sub_f3_max, limit_n=4.0)

    exp_manifest_path = side_bundle / "export_manifest.json"
    if not exp_manifest_path.is_file():
        raise FileNotFoundError(f"Missing export_manifest.json in {side_bundle}")
    exp_manifest = json.loads(exp_manifest_path.read_text())
    raw_leak = exp_manifest.get("zero_priv_leakage_diff")
    if isinstance(raw_leak, bool) or not isinstance(raw_leak, (int, float)) or not math.isfinite(float(raw_leak)):
        raise ValueError(f"Invalid zero_priv_leakage_diff={raw_leak!r} in {exp_manifest_path}")
    audited_leak = float(raw_leak)
    if audited_leak != 0.0:
        raise ValueError(f"Non-zero privileged leakage {audited_leak} in {exp_manifest_path}")

    summary = {
        "mount_configuration": scene_meta["mount_configuration"],
        "mode": mode,
        "hand_model": A3_HAND_MODEL_V12,
        "arm_model": scene_meta["arm_model"],
        "hand_side": hand_side,
        "obs_modality": obs_modality,
        "sdk_version": A3_SDK_VERSION,
        "bundle_dir": str(side_bundle),
        "compliant_force_guard": guard.to_dict(),
        "n_knobs": len(knobs),
        "n_completed": n_comp,
        "total_turns": round(tot_turns, 2),
        "mean_screwing_rpm": round(mean_rpm, 1),
        "mean_pct_le_4N": round(mean_le4, 2),
        "mean_sub_pct_le_4N": round(mean_sub_le4, 2),
        "mean_p90_f_n": round(mean_p90, 3),
        "max_f_n": all_f3_stats["max_n"],
        "p99_f_n": all_f3_stats["p99_n"],
        "p95_f_n": all_f3_stats["p95_n"],
        "p90_f_n": all_f3_stats["p90_n"],
        "all_pct_le_4N": all_f3_stats["pct_le_4N"],
        "all_over_4N_count": all_f3_stats["over_4N_count"],
        "sub_max_f_n": all_sub_stats["max_n"],
        "sub_p99_f_n": all_sub_stats["p99_n"],
        "sub_p95_f_n": all_sub_stats["p95_n"],
        "sub_p90_f_n": all_sub_stats["p90_n"],
        "all_sub_pct_le_4N": all_sub_stats["pct_le_4N"],
        "all_sub_over_4N_count": all_sub_stats["over_4N_count"],
        "screwing_force_stats": screw_f3_stats,
        "screwing_sub_force_stats": screw_sub_stats,
        "phase_over_4N": phase_over_4n,
        "phase_sub_over_4N": phase_sub_over_4n,
        "max_board_n": round(max_board_n_all, 4),
        "max_table_n": round(max_table_n_all, 4),
        "max_column_n": round(max_column_n_all, 4),
        "max_nbr_n": round(max_nbr_n_all, 4),
        "max_arm_col_n": round(max_arm_col_n_all, 4),
        "max_wrist_drift_mm": round(max_wrist_drift_mm_all, 3),
        "max_wrist_drift_deg": round(max_wrist_drift_deg_all, 3),
        "min_joint_margin_deg": round(min_joint_margin_deg_all, 2),
        "min_j67_coupling_margin_deg": round(min_j67_margin_deg_all, 2),
        "sdk2_rotary_violations": sdk2_violations,
        "tianji_limit_violations": tianji_limit_violations,
        "zero_priv_leakage_diff": audited_leak,
        "board_in_world_xyz_m": scene_meta["board_in_world_xyz_m"],
        "board_in_world_rpy_deg": scene_meta["board_in_world_rpy_deg"],
        "board_in_tianji_base_xyz_m": scene_meta["board_in_tianji_base_xyz_m"],
        "board_in_tianji_base_rpy_deg": scene_meta["board_in_tianji_base_rpy_deg"],
        "wall_time_s": round(time.perf_counter() - t_wall0, 2),
        "trace_frames": len(qpos_trace),
        "fps": round(1.0 / (CONTROL_DT * trace_stride), 2),
    }

    np.savez_compressed(out_dir / "tianji_demo_trace.npz", qpos=np.asarray(qpos_trace, dtype=np.float64))
    trace_meta = {
        "scene_xml": scene_meta["scene_xml"],
        "mount_configuration": scene_meta["mount_configuration"],
        "mode": mode,
        "hand_side": hand_side,
        "obs_modality": obs_modality,
        "fps": summary["fps"],
        "board_in_world_xyz_m": scene_meta["board_in_world_xyz_m"],
        "board_in_world_rpy_deg": scene_meta["board_in_world_rpy_deg"],
        "T_world_from_board": scene_meta["T_world_from_board"],
        "knobs": knobs,
        "summary": summary,
        "frames": frames_tel,
    }
    (out_dir / "tianji_demo_trace_meta.json").write_text(json.dumps(trace_meta, indent=2) + "\n")
    report = {"summary": summary, "scene_ik": scene_meta["ik_verification"], "knobs": knob_reports}
    (out_dir / "tianji_demo_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run closed-loop 7-DoF Tianji M6-S + A3.2_v1.2 demo (0-GPU CPU).")
    p.add_argument("--mode", choices=("single", "all20"), required=True)
    p.add_argument("--hand-side", choices=VALID_HAND_SIDES, required=True)
    p.add_argument("--obs-modality", choices=VALID_MODALITIES, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--goal-turns", type=float, default=9.0)
    p.add_argument("--max-knob-seconds", type=float, default=100.0)
    p.add_argument("--trace-stride", type=int, default=2)
    p.add_argument(
        "--no-compliant-force-guard",
        action="store_true",
        help="Disable <=4.0 N compliant motor guard (legacy baseline comparison mode).",
    )
    args = p.parse_args(argv)
    fg = CompliantForceGuardConfig(enabled=False) if args.no_compliant_force_guard else DEFAULT_KNOB_COMPLIANT_GUARD
    run_tianji_demo(
        mode=args.mode,
        hand_side=args.hand_side,
        obs_modality=args.obs_modality,
        bundle_dir=args.bundle,
        out_dir=args.out_dir,
        goal_turns=args.goal_turns,
        max_knob_seconds=args.max_knob_seconds,
        trace_stride=args.trace_stride,
        force_guard=fg,
    )


if __name__ == "__main__":
    main()

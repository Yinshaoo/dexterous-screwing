"""Closed-Loop 2x2 (`left/right` x `no_tactile/with_tactile`) Tianji MARVIN M6-S + `A3.2_v1.2` + PH2 Screwdriver Runner (0-GPU CPU).

Executes physically simulated 27-DoF (`7` Tianji MARVIN M6-S arm joints + `20` official `A3.2_v1.2` hand joints +
free 6-DoF PH2 screwdriver under full gravity + helical M4 PH2 screw; ZERO floating hand, ZERO welds, ZERO tool
actuators, ZERO privileged Actor observations!) closed-loop demos using the exported pure-NumPy
`PH2RealHardwareController` (`deploy_real_screwdriver.py`) and real-hardware-deployable `CompliantForceGuardConfig`.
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
    DEFAULT_PH2_COMPLIANT_GUARD,
    CompliantForceGuardConfig,
    apply_compliant_hand_actuator_gains,
    apply_compliant_substep_impedance,
    compute_force_statistics,
)
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    VALID_HAND_SIDES,
    clamp_rad_for_sdk2,
    sdk2_deg_to_rad,
    sdk2_rotary_violations,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_WITH_TACTILE,
    TOUCH_SLOT_COUNT,
    VALID_MODALITIES,
    TactileDRParams,
    TactileProxyConfig,
    apply_tactile_dr,
)
from a32_knob_sim2real.tianji_arm import (
    TIANJI_M6S_LOWER_DEG_7,
    TIANJI_M6S_UPPER_DEG_7,
    check_j6_j7_coupling,
    check_tianji_joint_limits_deg,
    rotation_error_deg,
)
from a32_ph2_screwdriver.deploy_real_screwdriver import (
    CONTROL_DT,
    PH2RealHardwareController,
    resolve_ph2_bundle_dir,
)
from a32_ph2_screwdriver.scene_ph2 import OOD_EVAL_BUCKETS, ToolGeometrySpec
from a32_ph2_screwdriver.tianji_ph2_scene import build_tianji_ph2_scene


_PH2_TACTILE_FULL_SCALE_N = 4.0
_FINGER_PREFIXES = ("thumb", "index", "middle", "ring", "little")
_FINGER_CENTROID_SCALE_M = 0.015
_PALM_CENTROID_SCALE_M = 0.040


def _quintic_blend(frac: float) -> float:
    s = min(1.0, max(0.0, float(frac)))
    return 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5


def _build_ph2_body_classification(m: mujoco.MjModel, side: str) -> dict[str, Any]:
    slot_body_ids: dict[int, int] = {}
    hand_bids: set[int] = set()
    arm_bids: set[int] = set()
    column_bids: set[int] = set()
    table_bids: set[int] = set()
    fixture_bids: set[int] = set()
    tool_bid = m.body("screwdriver").id
    screw_bid = m.body("screw").id

    arm_prefixes = (f"{side}_base_link", f"{side}_link", f"{side}_sdk_flange")
    for bid in range(m.nbody):
        bname = m.body(bid).name
        if bname in ("tsensei_support_column", "tsensei_support_foot"):
            column_bids.add(bid)
        elif bname == "workbench_table":
            table_bids.add(bid)
        elif bname == "wood_fixture_block":
            fixture_bids.add(bid)
        elif any(bname.startswith(pref) for pref in arm_prefixes):
            arm_bids.add(bid)
        elif bname == "palm_link":
            hand_bids.add(bid)
            slot_body_ids[bid] = 5
        else:
            for gi, pref in enumerate(_FINGER_PREFIXES):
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
        "fixture_bids": fixture_bids,
        "tool_bid": tool_bid,
        "screw_bid": screw_bid,
    }


def _measure_ph2_contacts(m: mujoco.MjModel, d: mujoco.MjData, cls: dict[str, Any]) -> dict[str, Any]:
    slot_f_world = np.zeros((TOUCH_SLOT_COUNT, 3), dtype=np.float64)
    slot_uv_num = np.zeros((TOUCH_SLOT_COUNT, 2), dtype=np.float64)
    slot_w = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
    fixture_n = 0.0
    table_n = 0.0
    column_n = 0.0
    arm_col_n = 0.0
    hand_tool_contacts = 0
    bit_slot_contacts = 0

    cf = np.zeros(6, dtype=np.float64)
    hand_bids = cls["hand_bids"]
    arm_bids = cls["arm_bids"]
    column_bids = cls["column_bids"]
    table_bids = cls["table_bids"]
    fixture_bids = cls["fixture_bids"]
    tool_bid = cls["tool_bid"]
    screw_bid = cls["screw_bid"]
    slot_body_ids = cls["slot_body_ids"]

    for ci in range(int(d.ncon)):
        con = d.contact[ci]
        b1 = int(m.geom_bodyid[con.geom1])
        b2 = int(m.geom_bodyid[con.geom2])
        mujoco.mj_contactForce(m, d, ci, cf)
        fmag = float(np.linalg.norm(cf[:3]))
        if fmag <= 1e-9:
            continue

        if (b1 == tool_bid and b2 == screw_bid) or (b2 == tool_bid and b1 == screw_bid):
            bit_slot_contacts += 1
        if (b1 == tool_bid and b2 in hand_bids) or (b2 == tool_bid and b1 in hand_bids):
            hand_tool_contacts += 1

        if (b1 in fixture_bids and (b2 in hand_bids or b2 in arm_bids)) or (
            b2 in fixture_bids and (b1 in hand_bids or b1 in arm_bids)
        ):
            fixture_n += fmag
        if (b1 in table_bids and (b2 in hand_bids or b2 in arm_bids)) or (
            b2 in table_bids and (b1 in hand_bids or b1 in arm_bids)
        ):
            table_n += fmag
        if (b1 in column_bids and (b2 in hand_bids or b2 in arm_bids)) or (
            b2 in column_bids and (b1 in hand_bids or b1 in arm_bids)
        ):
            column_n += fmag

        arm_other = fixture_bids | table_bids | column_bids | {tool_bid, screw_bid} | arm_bids
        if (b1 in arm_bids and b2 in arm_other) or (b2 in arm_bids and b1 in arm_other):
            arm_col_n += fmag

        for sb, other, sign in ((b1, b2, 1.0), (b2, b1, -1.0)):
            if sb in slot_body_ids and other in ({tool_bid, screw_bid} | fixture_bids):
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
    return {
        "slot_f6": slot_f,
        "slot_uv": centroid_uv,
        "fixture_n": fixture_n,
        "table_n": table_n,
        "column_n": column_n,
        "arm_col_n": arm_col_n,
        "hand_tool_contacts": hand_tool_contacts,
        "bit_slot_contacts": bit_slot_contacts,
    }


def _find_zero_penetration_q_open(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    *,
    arm_qadr: np.ndarray,
    hand_qadr: np.ndarray,
    q_arm: np.ndarray,
    q_home20: np.ndarray,
    q_open20: np.ndarray,
    urdf_lo20: np.ndarray,
    urdf_hi20: np.ndarray,
    tool_bid: int,
    hand_bids: set[int],
) -> np.ndarray:
    """Start from `q_home20` interpolated toward `q_open20` until zero hand-tool interpenetration exists."""
    for alpha in np.linspace(0.0, 1.0, 21):
        qc = clamp_rad_for_sdk2((1.0 - alpha) * q_home20 + alpha * q_open20, urdf_lo20=urdf_lo20, urdf_hi20=urdf_hi20)
        d.qpos[arm_qadr] = q_arm
        d.qpos[hand_qadr] = qc
        mujoco.mj_forward(m, d)
        min_dist = 1.0
        for ci in range(int(d.ncon)):
            c = d.contact[ci]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (b1 == tool_bid and b2 in hand_bids) or (b2 == tool_bid and b1 in hand_bids):
                min_dist = min(min_dist, float(c.dist))
        if min_dist >= -0.0002:
            return qc
    return clamp_rad_for_sdk2(q_open20, urdf_lo20=urdf_lo20, urdf_hi20=urdf_hi20)


def _step_ph2_tick(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    *,
    q_arm_target_rad: np.ndarray,
    q_hand_target_rad: np.ndarray,
    cls: dict[str, Any],
    hand_qadr: np.ndarray,
    hand_dadr: np.ndarray,
    hand_cmd_state: np.ndarray,
    urdf_lo20: np.ndarray,
    urdf_hi20: np.ndarray,
    force_guard: CompliantForceGuardConfig,
    ecap_20: np.ndarray,
    substeps: int = 40,
) -> dict[str, Any]:
    d.ctrl[:7] = q_arm_target_rad
    cur_cmd = hand_cmd_state.copy()
    dt_sub = float(m.opt.timestep)
    if not force_guard.enabled:
        d.ctrl[7:27] = q_hand_target_rad

    sub_peak_f6 = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
    fixture_pk = 0.0
    table_pk = 0.0
    column_pk = 0.0
    arm_col_pk = 0.0
    last_c: dict[str, Any] = {}
    for sub in range(substeps):
        if force_guard.enabled:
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
            mc = _measure_ph2_contacts(m, d, cls)
            sub_peak_f6 = np.maximum(sub_peak_f6, mc["slot_f6"])
            fixture_pk = max(fixture_pk, mc["fixture_n"])
            table_pk = max(table_pk, mc["table_n"])
            column_pk = max(column_pk, mc["column_n"])
            arm_col_pk = max(arm_col_pk, mc["arm_col_n"])
            if sub == substeps - 1:
                last_c = mc

    return {
        "slot_f6": last_c["slot_f6"],
        "slot_uv": last_c["slot_uv"],
        "f5": last_c["slot_f6"][:5],
        "sub_f5": sub_peak_f6[:5],
        "fixture_n": fixture_pk,
        "table_n": table_pk,
        "column_n": column_pk,
        "arm_col_n": arm_col_pk,
        "hand_tool_contacts": int(last_c["hand_tool_contacts"]),
        "bit_slot_contacts": int(last_c["bit_slot_contacts"]),
        "hand_cmd_state": cur_cmd,
    }


def run_tianji_ph2_demo(
    *,
    hand_side: str,
    obs_modality: str,
    bundle_dir: Path,
    fixed_scene_meta_path: Path,
    out_dir: Path,
    goal_turns: float = 2.0,
    max_seconds: float = 65.0,
    eval_bucket: str = "nominal",
    dr_friction_scale: float = 1.0,
    dr_thread_scale: float = 1.0,
    trace_stride: int = 2,
    force_guard: CompliantForceGuardConfig | None = None,
    save_trace: bool = True,
) -> dict[str, Any]:
    """Run closed-loop 27-DoF Tianji M6-S + A3.2_v1.2 + PH2 screwdriver driving demo & audit report."""
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}")
    if obs_modality not in VALID_MODALITIES:
        raise ValueError(f"Invalid obs_modality={obs_modality!r}")
    if eval_bucket not in OOD_EVAL_BUCKETS:
        raise ValueError(f"Invalid eval_bucket={eval_bucket!r}; expected {tuple(OOD_EVAL_BUCKETS)}")

    t_wall0 = time.perf_counter()
    guard = DEFAULT_PH2_COMPLIANT_GUARD if force_guard is None else force_guard
    side_bundle = resolve_ph2_bundle_dir(bundle_dir, hand_side=hand_side, obs_modality=obs_modality)
    ctrl = PH2RealHardwareController(
        side_bundle,
        hand_side=hand_side,
        obs_modality=obs_modality,
        dt=CONTROL_DT,
        slew_rate_rad_s=float(guard.slew_rad_s) if guard.enabled else 4.5,
        startup_ramp_s=0.0,
        max_episode_s=max_seconds + 2.0,
        dry_run=True,
        require_reference_cycle=True,
        ref_playback_scale=float(guard.min_freq_hz) if guard.enabled else 1.0,
        residual_scale=float(guard.residual_scale) if guard.enabled else 1.0,
    )
    fixed_sm = json.loads(Path(fixed_scene_meta_path).read_text())
    geom_spec = OOD_EVAL_BUCKETS[eval_bucket]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    phys_override = json.loads(json.dumps(fixed_sm["physics"]))
    if dr_friction_scale != 1.0:
        for fk in ("handle_friction", "hand_friction"):
            phys_override[fk] = [float(phys_override[fk][0]) * float(dr_friction_scale), phys_override[fk][1], phys_override[fk][2]]
    if dr_thread_scale != 1.0:
        phys_override["thread_friction_nm"] = float(phys_override["thread_friction_nm"]) * float(dr_thread_scale)

    scene_meta = build_tianji_ph2_scene(
        out_dir / "scene",
        hand_side=hand_side,
        nominal_palm_in_fixed_scene_xyz_m=fixed_sm["hand_position_m"],
        nominal_palm_quat_wxyz=fixed_sm["hand_quaternion_wxyz"],
        q_home_rad_20=ctrl.q_home20,
        q_open_rad_20=ctrl.q_open20,
        tool_geom=geom_spec,
        physics=phys_override,
    )

    m = mujoco.MjModel.from_xml_path(scene_meta["scene_xml"])
    apply_compliant_hand_actuator_gains(m, list(range(7, 27)), guard)
    ecap_20 = guard.per_joint_deflection_cap_rad()
    d = mujoco.MjData(m)

    arm_qadr = np.array([m.jnt_qposadr[m.joint(jn).id] for jn in scene_meta["arm_joints"]], dtype=np.int32)
    hand_qadr = np.array([m.jnt_qposadr[m.joint(jn).id] for jn in scene_meta["hand_joints"]], dtype=np.int32)
    hand_dadr = np.array([m.jnt_dofadr[m.joint(jn).id] for jn in scene_meta["hand_joints"]], dtype=np.int32)
    palm_bid = m.body(scene_meta["hand_base_link"]).id
    tool_bid = m.body("screwdriver").id
    screw_theta_qadr = int(m.jnt_qposadr[m.joint("screw_theta").id])
    tip_sid = m.site("blade_tip").id
    slot_sid = m.site("screw_slot").id
    cls = _build_ph2_body_classification(m, hand_side)

    q_engage = np.asarray(scene_meta["q_engage_rad"], dtype=np.float64)
    q_clear = np.asarray(scene_meta["q_clear_rad"], dtype=np.float64)

    mujoco.mj_resetData(m, d)
    q_init_clear = _find_zero_penetration_q_open(
        m, d,
        arm_qadr=arm_qadr, hand_qadr=hand_qadr, q_arm=q_engage,
        q_home20=ctrl.q_home20, q_open20=ctrl.q_open20,
        urdf_lo20=ctrl.urdf_lo20, urdf_hi20=ctrl.urdf_hi20,
        tool_bid=tool_bid, hand_bids=cls["hand_bids"],
    )
    mujoco.mj_resetData(m, d)
    d.qpos[arm_qadr] = q_engage
    d.qpos[hand_qadr] = q_init_clear
    d.ctrl[:7] = q_engage
    d.ctrl[7:27] = q_init_clear
    mujoco.mj_forward(m, d)

    ctrl.reset(q_init_clear)
    # Increase seating blend smoothness when guard is enabled so large/nominal handles seat gently <= 4.0 N
    if guard.enabled and guard.blend_steps > ctrl.seat_blend_ramp_steps:
        ctrl.seat_blend_ramp_steps = int(guard.blend_steps)
        ctrl.reset(q_init_clear)

    p_lock = d.xpos[palm_bid].copy()
    R_lock = d.xmat[palm_bid].reshape(3, 3).copy()
    screw_turns_origin = float(d.qpos[screw_theta_qadr]) / (2.0 * math.pi)
    hand_cmd_state = q_init_clear.copy()

    tactile_cfg = TactileProxyConfig(force_full_scale=_PH2_TACTILE_FULL_SCALE_N)
    tactile_dr = TactileDRParams.nominal()
    is_tactile = obs_modality == MODALITY_WITH_TACTILE
    prev_tf = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
    prev_tv = np.ones(TOUCH_SLOT_COUNT, dtype=np.float64)
    last_f6 = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
    last_uv = np.zeros((TOUCH_SLOT_COUNT, 2), dtype=np.float64)

    qpos_trace: list[np.ndarray] = []
    frames_tel: list[dict[str, Any]] = []
    tick_idx = 0
    sdk2_violations = 0
    tianji_limit_violations = 0
    max_fixture_n = 0.0
    max_table_n = 0.0
    max_column_n = 0.0
    max_arm_col_n = 0.0
    max_drift_mm = 0.0
    max_drift_deg = 0.0
    min_joint_margin_deg = 999.0
    min_j67_margin_deg = 999.0
    max_tilt_deg = 0.0
    max_tip_xy_mm = 0.0
    all_f5_max: list[float] = []
    all_sub_f5_max: list[float] = []
    drive_f5_max: list[float] = []
    drive_sub_f5_max: list[float] = []
    phase_over_4n: dict[str, int] = {}
    phase_sub_over_4n: dict[str, int] = {}

    def _check_arm_limits() -> None:
        nonlocal tianji_limit_violations, min_joint_margin_deg, min_j67_margin_deg
        qd = np.rad2deg(d.qpos[arm_qadr])
        if check_tianji_joint_limits_deg(qd, check_coupling=True):
            tianji_limit_violations += 1
        min_joint_margin_deg = min(
            min_joint_margin_deg,
            float(np.min(qd - TIANJI_M6S_LOWER_DEG_7)),
            float(np.min(TIANJI_M6S_UPPER_DEG_7 - qd)),
        )
        _, max_q7 = check_j6_j7_coupling(float(qd[5]), float(qd[6]), margin_deg=0.0)
        min_j67_margin_deg = min(min_j67_margin_deg, float(max_q7 - abs(qd[6])))

    def _record_tick(
        phase: str,
        ts: dict[str, Any],
        *,
        wrist_locked: bool,
        drift_mm: float = 0.0,
        drift_deg: float = 0.0,
        force_record: bool = False,
    ) -> None:
        nonlocal tick_idx, max_fixture_n, max_table_n, max_column_n, max_arm_col_n, max_tilt_deg, max_tip_xy_mm
        max_fixture_n = max(max_fixture_n, float(ts["fixture_n"]))
        max_table_n = max(max_table_n, float(ts["table_n"]))
        max_column_n = max(max_column_n, float(ts["column_n"]))
        max_arm_col_n = max(max_arm_col_n, float(ts["arm_col_n"]))

        f5_pk = float(np.max(ts["f5"]))
        sub_pk = float(np.max(ts["sub_f5"]))
        all_f5_max.append(f5_pk)
        all_sub_f5_max.append(sub_pk)
        if phase in ("SEAT_GRASP", "PH2_DRIVING"):
            drive_f5_max.append(f5_pk)
            drive_sub_f5_max.append(sub_pk)
        if f5_pk > 4.0:
            phase_over_4n[phase] = phase_over_4n.get(phase, 0) + 1
        if sub_pk > 4.0:
            phase_sub_over_4n[phase] = phase_sub_over_4n.get(phase, 0) + 1

        tool_z_axis = d.xmat[tool_bid].reshape(3, 3)[:, 2]
        tilt_deg = float(math.degrees(math.acos(float(np.clip(tool_z_axis[2], -1.0, 1.0)))))
        tip_xy_mm = float(np.linalg.norm(d.site_xpos[tip_sid][:2] - d.site_xpos[slot_sid][:2]) * 1000.0)
        if phase in ("SEAT_GRASP", "PH2_DRIVING"):
            max_tilt_deg = max(max_tilt_deg, tilt_deg)
            max_tip_xy_mm = max(max_tip_xy_mm, tip_xy_mm)

        if save_trace and (force_record or (tick_idx % trace_stride == 0)):
            turns_now = max(0.0, float(d.qpos[screw_theta_qadr]) / (2.0 * math.pi) - screw_turns_origin)
            qpos_trace.append(d.qpos.copy())
            frames_tel.append({
                "t": round(tick_idx * CONTROL_DT, 3),
                "phase": phase,
                "turns": round(turns_now, 3),
                "f5": [round(float(v), 3) for v in ts["f5"]],
                "sub_f5": [round(float(v), 3) for v in ts["sub_f5"]],
                "fixture_n": round(float(ts["fixture_n"]), 3),
                "table_n": round(float(ts["table_n"]), 3),
                "column_n": round(float(ts["column_n"]), 3),
                "arm_col_n": round(float(ts["arm_col_n"]), 3),
                "wrist_locked": bool(wrist_locked),
                "wrist_drift_mm": round(float(drift_mm), 3),
                "wrist_drift_deg": round(float(drift_deg), 3),
                "tilt_deg": round(tilt_deg, 2),
                "tip_xy_mm": round(tip_xy_mm, 3),
                "arm_q_deg": [round(float(v), 1) for v in np.rad2deg(d.qpos[arm_qadr]).tolist()],
            })
        tick_idx += 1

    # Phase A + B: Fixed-wrist SEAT_GRASP -> PH2_DRIVING via exported PH2RealHardwareController
    max_steps = int(round(max_seconds / CONTROL_DT))
    succeeded = False
    best_turns = 0.0
    drive_ticks = 0
    for si in range(max_steps):
        qm = d.qpos[hand_qadr].copy()
        qdm = d.qvel[hand_dadr].copy()
        t_frame = None
        if is_tactile:
            raw_norm = np.clip(last_f6 / _PH2_TACTILE_FULL_SCALE_N, 0.0, 1.0)
            t_frame = apply_tactile_dr(
                raw_norm,
                dr_params=tactile_dr,
                config=tactile_cfg,
                raw_centroid_uv=last_uv,
                prev_force_norm=prev_tf,
                prev_valid_mask=prev_tv,
                elapsed_s=si * CONTROL_DT,
            )
            prev_tf = t_frame.force_norm.astype(np.float64)
            prev_tv = t_frame.valid_mask.astype(np.float64)

        q_cmd_deg, tel_c = ctrl.step_sdk2_deg(
            np.rad2deg(qm),
            np.rad2deg(qdm),
            touch_slots=t_frame,
            apply_slew_clamp=(not guard.enabled),
        )
        q_cmd_rad = sdk2_deg_to_rad(q_cmd_deg)
        if sdk2_rotary_violations(q_cmd_rad):
            sdk2_violations += 1

        ts = _step_ph2_tick(
            m, d,
            q_arm_target_rad=q_engage, q_hand_target_rad=q_cmd_rad, cls=cls,
            hand_qadr=hand_qadr, hand_dadr=hand_dadr, hand_cmd_state=hand_cmd_state,
            urdf_lo20=ctrl.urdf_lo20, urdf_hi20=ctrl.urdf_hi20,
            force_guard=guard, ecap_20=ecap_20,
        )
        hand_cmd_state = ts["hand_cmd_state"]
        if guard.enabled:
            ctrl.q_cmd20 = hand_cmd_state.copy()
        _check_arm_limits()

        last_f6 = ts["slot_f6"]
        last_uv = ts["slot_uv"]
        drift_mm = float(np.linalg.norm(d.xpos[palm_bid] - p_lock) * 1000.0)
        drift_deg = rotation_error_deg(d.xmat[palm_bid].reshape(3, 3), R_lock)
        max_drift_mm = max(max_drift_mm, drift_mm)
        max_drift_deg = max(max_drift_deg, drift_deg)

        is_seating = (float(si) * ctrl.ref_playback_scale) < float(len(ctrl._ref_seat_cmds))
        phase_lbl = "SEAT_GRASP" if is_seating else "PH2_DRIVING"
        if is_seating:
            screw_turns_origin = float(d.qpos[screw_theta_qadr]) / (2.0 * math.pi)
        else:
            drive_ticks += 1

        _record_tick(phase_lbl, ts, wrist_locked=True, drift_mm=drift_mm, drift_deg=drift_deg)

        turns_now = max(0.0, float(d.qpos[screw_theta_qadr]) / (2.0 * math.pi) - screw_turns_origin)
        best_turns = max(best_turns, turns_now)
        if turns_now >= goal_turns:
            succeeded = True
            break
        if bool(tel_c.get("safety_halt_latched", False)):
            break

    # Phase C: Smooth cosine settle into gentle static hold grasp (`q_hold`) so the free 6-DoF
    # PH2 screwdriver stays upright in-hand rather than tipping/dropping onto the workpiece.
    q_rel_from = hand_cmd_state.copy()
    q_hold = clamp_rad_for_sdk2(
        0.35 * q_rel_from + 0.65 * ctrl.q_home20,
        urdf_lo20=ctrl.urdf_lo20,
        urdf_hi20=ctrl.urdf_hi20,
    )
    n_hold = 18
    for si in range(n_hold):
        a = 0.5 - 0.5 * math.cos(math.pi * (si + 1) / float(n_hold))
        q_h = clamp_rad_for_sdk2((1.0 - a) * q_rel_from + a * q_hold, urdf_lo20=ctrl.urdf_lo20, urdf_hi20=ctrl.urdf_hi20)
        ts = _step_ph2_tick(
            m, d,
            q_arm_target_rad=q_engage, q_hand_target_rad=q_h, cls=cls,
            hand_qadr=hand_qadr, hand_dadr=hand_dadr, hand_cmd_state=hand_cmd_state,
            urdf_lo20=ctrl.urdf_lo20, urdf_hi20=ctrl.urdf_hi20,
            force_guard=guard, ecap_20=ecap_20,
        )
        hand_cmd_state = ts["hand_cmd_state"]
        _check_arm_limits()
        _record_tick("SAFE_HOLD", ts, wrist_locked=True)

    # Phase D: 7-DoF Tianji quintic vertical `+Z_world` safe retract (+55 mm), lifting the PH2 tool cleanly out of the M4 slot
    n_ret = 40
    for si in range(n_ret):
        a = _quintic_blend((si + 1) / float(n_ret))
        q_t = (1.0 - a) * q_engage + a * q_clear
        ts = _step_ph2_tick(
            m, d,
            q_arm_target_rad=q_t, q_hand_target_rad=q_hold, cls=cls,
            hand_qadr=hand_qadr, hand_dadr=hand_dadr, hand_cmd_state=hand_cmd_state,
            urdf_lo20=ctrl.urdf_lo20, urdf_hi20=ctrl.urdf_hi20,
            force_guard=guard, ecap_20=ecap_20,
        )
        hand_cmd_state = ts["hand_cmd_state"]
        _check_arm_limits()
        _record_tick("ARM_RETRACT", ts, wrist_locked=False, force_record=(si == n_ret - 1))

    all_f5_stats = compute_force_statistics(all_f5_max, limit_n=4.0)
    all_sub_stats = compute_force_statistics(all_sub_f5_max, limit_n=4.0)
    drive_f5_stats = compute_force_statistics(drive_f5_max, limit_n=4.0)
    drive_sub_stats = compute_force_statistics(drive_sub_f5_max, limit_n=4.0)
    drive_dur_s = drive_ticks * CONTROL_DT
    rpm = (best_turns / max(drive_dur_s, 0.1)) * 60.0

    summary = {
        "mount_configuration": scene_meta["mount_configuration"],
        "task": "tianji_ph2_screwdriver",
        "hand_model": A3_HAND_MODEL_V12,
        "arm_model": scene_meta["arm_model"],
        "hand_side": hand_side,
        "obs_modality": obs_modality,
        "sdk_version": A3_SDK_VERSION,
        "eval_bucket": eval_bucket,
        "dr_friction_scale": float(dr_friction_scale),
        "dr_thread_scale": float(dr_thread_scale),
        "bundle_dir": str(side_bundle),
        "compliant_force_guard": guard.to_dict(),
        "succeeded": bool(succeeded),
        "goal_turns": float(goal_turns),
        "best_turns": round(best_turns, 3),
        "drive_duration_s": round(drive_dur_s, 2),
        "mean_driving_rpm": round(rpm, 1),
        "max_f_n": all_f5_stats["max_n"],
        "p99_f_n": all_f5_stats["p99_n"],
        "p95_f_n": all_f5_stats["p95_n"],
        "p90_f_n": all_f5_stats["p90_n"],
        "all_pct_le_4N": all_f5_stats["pct_le_4N"],
        "all_over_4N_count": all_f5_stats["over_4N_count"],
        "sub_max_f_n": all_sub_stats["max_n"],
        "sub_p99_f_n": all_sub_stats["p99_n"],
        "sub_p95_f_n": all_sub_stats["p95_n"],
        "sub_p90_f_n": all_sub_stats["p90_n"],
        "all_sub_pct_le_4N": all_sub_stats["pct_le_4N"],
        "all_sub_over_4N_count": all_sub_stats["over_4N_count"],
        "drive_force_stats": drive_f5_stats,
        "drive_sub_force_stats": drive_sub_stats,
        "phase_over_4N": phase_over_4n,
        "phase_sub_over_4N": phase_sub_over_4n,
        "max_fixture_n": round(max_fixture_n, 4),
        "max_table_n": round(max_table_n, 4),
        "max_column_n": round(max_column_n, 4),
        "max_arm_col_n": round(max_arm_col_n, 4),
        "max_wrist_drift_mm": round(max_drift_mm, 3),
        "max_wrist_drift_deg": round(max_drift_deg, 3),
        "max_tool_tilt_deg": round(max_tilt_deg, 2),
        "max_tip_xy_err_mm": round(max_tip_xy_mm, 3),
        "min_joint_margin_deg": round(min_joint_margin_deg, 2),
        "min_j67_coupling_margin_deg": round(min_j67_margin_deg, 2),
        "sdk2_rotary_violations": sdk2_violations,
        "tianji_limit_violations": tianji_limit_violations,
        "zero_priv_leakage_diff": float(ctrl.export_manifest["zero_priv_leakage_diff"]),
        "ik_verification": scene_meta["ik_verification"],
        "tool_length_safety": scene_meta["tool_length_safety"],
        "wall_time_s": round(time.perf_counter() - t_wall0, 2),
        "trace_frames": len(qpos_trace),
        "fps": round(1.0 / (CONTROL_DT * trace_stride), 2),
    }

    if save_trace:
        np.savez_compressed(out_dir / "tianji_ph2_trace.npz", qpos=np.asarray(qpos_trace, dtype=np.float64))
        trace_meta = {
            "scene_xml": scene_meta["scene_xml"],
            "mount_configuration": scene_meta["mount_configuration"],
            "hand_side": hand_side,
            "obs_modality": obs_modality,
            "eval_bucket": eval_bucket,
            "fps": summary["fps"],
            "T_world_from_fixture": scene_meta["T_world_from_fixture"],
            "summary": summary,
            "frames": frames_tel,
        }
        (out_dir / "tianji_ph2_trace_meta.json").write_text(json.dumps(trace_meta, indent=2) + "\n")
    report = {"summary": summary, "scene_ik": scene_meta["ik_verification"], "tool_length_safety": scene_meta["tool_length_safety"]}
    (out_dir / "tianji_ph2_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run closed-loop 7-DoF Tianji M6-S + A3.2_v1.2 + PH2 screwdriver demo (0-GPU CPU).")
    p.add_argument("--hand-side", choices=VALID_HAND_SIDES, required=True)
    p.add_argument("--obs-modality", choices=VALID_MODALITIES, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--fixed-scene-meta", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--goal-turns", type=float, default=2.0)
    p.add_argument("--max-seconds", type=float, default=65.0)
    p.add_argument("--eval-bucket", choices=tuple(OOD_EVAL_BUCKETS), default="nominal")
    p.add_argument("--dr-friction-scale", type=float, default=1.0)
    p.add_argument("--dr-thread-scale", type=float, default=1.0)
    p.add_argument("--trace-stride", type=int, default=2)
    p.add_argument("--no-compliant-force-guard", action="store_true")
    p.add_argument("--no-trace", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    fg = CompliantForceGuardConfig(enabled=False) if args.no_compliant_force_guard else DEFAULT_PH2_COMPLIANT_GUARD
    run_tianji_ph2_demo(
        hand_side=args.hand_side,
        obs_modality=args.obs_modality,
        bundle_dir=args.bundle,
        fixed_scene_meta_path=args.fixed_scene_meta,
        out_dir=args.out_dir,
        goal_turns=args.goal_turns,
        max_seconds=args.max_seconds,
        eval_bucket=args.eval_bucket,
        dr_friction_scale=args.dr_friction_scale,
        dr_thread_scale=args.dr_thread_scale,
        trace_stride=args.trace_stride,
        force_guard=fg,
        save_trace=(not args.no_trace),
    )


if __name__ == "__main__":
    main()

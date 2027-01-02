"""Self-contained Newton 1.9 / SolverMuJoCo 4.1 CPU backend for V5.5 Deli DL260002B PH2 screwing.

Keeps `a32_ph2_screwdriver/env_ph2.py` and `scene_ph2.py` completely untouched while providing the exact
9-capsule + 6-rib Deli DL260002B geometry DR, compliant PD/effort caps, Thor 2-pole filter state, and
mocap -Z descent follower used by V5.4b and V5.5.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

try:
    import mujoco
except ImportError:  # pragma: no cover
    mujoco = None

try:
    import newton
except ImportError:  # pragma: no cover
    newton = None

from a32_knob_sim2real.hand_v12 import HandAsset, load_hand_from_scene_meta, named_index
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
)
from a32_ph2_screwdriver.v5p5_residual_rl.physics_ruler import (
    ALL_F5,
    DELI_DL260002B_SPEC,
    DeliToolGeometrySpec,
    compute_deli_primitive_layout,
)


def _require_positive_finite(val: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a non-bool finite float, got {val!r}")
    out = float(val)
    if not math.isfinite(out) or (out < 0.0 if allow_zero else out <= 0.0):
        raise ValueError(f"{name} out of valid range, got {val!r}")
    return out


class V5p5ScrewdriverSim:
    """CPU-only Newton 1.9 + MuJoCo 4.1 simulation backend for V5.4b/V5.5 Deli DL260002B scenes."""

    def __init__(
        self,
        scene_xml: Path | str,
        initial_q: np.ndarray,
        physics: dict[str, Any],
        *,
        hand: HandAsset | None = None,
        scene_meta: dict[str, Any] | None = None,
        fast_native_step: bool = True,
        z_descent_enabled: bool = True,
        z_descent_target_rpm: float = 15.0,
        z_descent_max_vel_mm_s: float = 0.14,
        z_descent_max_stroke_mm: float = 24.5,
        z_descent_pause_force_n: float = 1.30,
        compliant_hand_kp_scale: float = 1.0,
        compliant_hand_effort_cap_nm: float | None = 0.32,
    ) -> None:
        if mujoco is None or newton is None:
            raise RuntimeError("V5p5ScrewdriverSim requires Newton 1.9 and MuJoCo 4.1 (env-ae4adf9-mjcf).")

        self.scene_xml = Path(scene_xml)
        self.scene_meta = dict(scene_meta) if scene_meta is not None else {}
        if hand is None:
            if not self.scene_meta:
                raise ValueError("Provide either `hand: HandAsset` or `scene_meta` specifying A3.2_v1.2.")
            hand = load_hand_from_scene_meta(self.scene_meta)
        if hand.model != A3_HAND_MODEL_V12:
            raise ValueError(f"Legacy hand model forbidden: expected {A3_HAND_MODEL_V12!r}, got {hand.model!r}")
        if hand.collision_hull_count != 24:
            raise ValueError(f"Expected 24 A3.2_v1.2 convex hulls, got {hand.collision_hull_count}")

        self.hand = hand
        self.physics = dict(physics)
        self.pitch = float(self.physics["pitch_m"])
        self.active_pitch_m = self.pitch
        self.sim_dt = float(self.physics["physics_dt"])
        self.substeps = int(self.physics["control_substeps"])
        self.dt = self.sim_dt * self.substeps
        self.fast_native_step = bool(fast_native_step)

        self.z_descent_enabled = bool(z_descent_enabled)
        self.z_descent_target_rpm = _require_positive_finite(z_descent_target_rpm, "z_descent_target_rpm", allow_zero=True)
        self._active_z_target_rpm = self.z_descent_target_rpm
        self.z_descent_max_vel_mm_s = _require_positive_finite(z_descent_max_vel_mm_s, "z_descent_max_vel_mm_s")
        self.z_descent_max_stroke_mm = _require_positive_finite(z_descent_max_stroke_mm, "z_descent_max_stroke_mm")
        self.z_descent_pause_force_n = _require_positive_finite(z_descent_pause_force_n, "z_descent_pause_force_n")
        self.compliant_hand_kp_scale = _require_positive_finite(compliant_hand_kp_scale, "compliant_hand_kp_scale")
        self.compliant_hand_effort_cap_nm = (
            _require_positive_finite(compliant_hand_effort_cap_nm, "compliant_hand_effort_cap_nm")
            if compliant_hand_effort_cap_nm is not None
            else None
        )

        self._z_descent_paused = False
        self._z_descent_start_palm_z = 0.0
        self._z_descent_mm = 0.0
        self._z_descent_pause_steps = 0
        self._z_descent_relief_steps = 0
        self._z_axial_force_n = 0.0
        self._active_z_descent_enabled = bool(self.z_descent_enabled)
        self._thor_filter_enabled = False
        self._thor_filter_beta = 1.0
        self._thor_filter_slew = 100.0
        self._thor_filter_accel = 1.0e6
        self._current_palm_pos = np.zeros(3, dtype=np.float64)
        self._current_palm_quat_xyzw: np.ndarray | None = None

        self.sdk_lo20 = np.maximum(self.hand.limits[:, 0], SDK2_SAFE_LOWER_RAD_20)
        self.sdk_hi20 = np.minimum(self.hand.limits[:, 1], SDK2_SAFE_UPPER_RAD_20)
        self.initial_command = clamp_rad_for_sdk2(
            np.asarray(initial_q, dtype=np.float64).reshape(20),
            urdf_lo20=self.hand.limits[:, 0],
            urdf_hi20=self.hand.limits[:, 1],
        )
        _ = rad_to_sdk2_deg(self.initial_command, strict=True)

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.rigid_gap = 0.0
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(str(self.scene_xml), parse_visuals=False, enable_self_collisions=True, mesh_maxhullvert=64)

        joints = [named_index(builder.joint_label, name) for name in self.hand.joints]
        self.q_indices = np.array([builder.joint_q_start[j] for j in joints], dtype=int)
        self.dof_indices = np.array([builder.joint_qd_start[j] for j in joints], dtype=int)

        self.base_hand_kp = float(self.physics["hand_kp"]) * self.compliant_hand_kp_scale
        self.base_hand_kd = float(self.physics["hand_kd"])
        raw_eff = float(self.physics["hand_effort_limit_nm"])
        self.base_hand_effort_limit_nm = (
            min(raw_eff, self.compliant_hand_effort_cap_nm)
            if self.compliant_hand_effort_cap_nm is not None
            else raw_eff
        )
        self.nom_hand_rate = float(self.physics["hand_target_rate_rad_s"])
        self.hand_rate = np.full(20, self.nom_hand_rate, dtype=np.float64)
        self._thor_filter_slew = float(self.nom_hand_rate)
        self._cmd_stage1_q = self.initial_command.copy()
        self._cmd_prev_step_q = np.zeros(20, dtype=np.float64)

        for i, (q_i, dof_i) in enumerate(zip(self.q_indices, self.dof_indices, strict=True)):
            builder.joint_q[q_i] = self.initial_command[i]
            builder.joint_target_q[q_i] = self.initial_command[i]
            builder.joint_target_ke[dof_i] = self.base_hand_kp
            builder.joint_target_kd[dof_i] = self.base_hand_kd
            builder.joint_effort_limit[dof_i] = self.base_hand_effort_limit_nm
            builder.joint_armature[dof_i] = 0.002
            builder.joint_target_mode[dof_i] = int(newton.JointTargetMode.POSITION)

        hand_links = {node.get("name") for node in ET.parse(self.hand.source).getroot().findall("link")}
        grav_val = float(self.physics.get("hand_gravcomp", 1.0))
        builder.custom_attributes["mujoco:gravcomp"].values = {
            i: grav_val
            for i, name in enumerate(builder.body_label)
            if str(name).rsplit("/", 1)[-1] in hand_links
        }

        self.model = builder.finalize(device="cpu")
        self.state_in, self.state_out = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            use_mujoco_cpu=True,
            use_mujoco_contacts=True,
            integrator="implicitfast",
            solver="newton",
            iterations=100,
        )
        self.native, self.data = self.solver.mj_model, self.solver.mj_data
        self.initial_state_q = self.state_in.joint_q.numpy().copy()
        self.initial_targets = self.model.joint_target_q.numpy().copy()
        self._resolve_and_verify(self.scene_xml)
        self._cache_nominal_params()
        self.active_tool_geom = DELI_DL260002B_SPEC
        self.reset(geom_spec=DELI_DL260002B_SPEC)

    def _resolve_and_verify(self, scene_xml: Path) -> None:
        model = self.native
        self.body_mapping = self.solver.mjc_body_to_newton.numpy()[0]

        def mjc_body(name: str) -> int:
            idx = named_index(self.model.body_label, name)
            hits = np.flatnonzero(self.body_mapping == idx)
            if len(hits) != 1:
                raise ValueError(f"Expected 1 native body for {name}, got {hits}")
            return int(hits[0])

        self.tool_body = mjc_body("screwdriver")
        self.screw_body = mjc_body("screw")
        self.palm_body = mjc_body("palm_link")
        self.palm_newton_body = int(self.body_mapping[self.palm_body])
        self.palm_mocap_id = int(model.body_mocapid[self.palm_body])
        palm_j_hits = np.flatnonzero(self.model.joint_child.numpy() == self.palm_newton_body)
        if len(palm_j_hits) != 1:
            raise ValueError(f"Expected 1 Newton root joint for palm_link body {self.palm_newton_body}")
        self.palm_newton_joint = int(palm_j_hits[0])

        if float(model.body_gravcomp[self.tool_body]) != 0.0:
            raise ValueError(f"Screwdriver must have gravcomp=0.0, got {model.body_gravcomp[self.tool_body]}")

        owned = np.flatnonzero(model.jnt_bodyid == self.tool_body)
        if len(owned) != 1 or model.jnt_type[owned[0]] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Screwdriver must be a free 6-DoF rigid body")
        self.tool_q = int(model.jnt_qposadr[owned[0]])
        self.tool_dof = int(model.jnt_dofadr[owned[0]])

        dof_map = self.solver.mjc_jnt_to_newton_dof.numpy()[0]
        driven_joints = []
        for d_idx in self.dof_indices:
            hits = np.flatnonzero(dof_map == d_idx)
            if len(hits) != 1:
                raise ValueError(f"Lost native joint mapping for dof {d_idx}")
            driven_joints.append(int(hits[0]))
        self.native_hand_joints = np.asarray(driven_joints, dtype=int)
        self.native_hand_q = model.jnt_qposadr[self.native_hand_joints]
        self.native_hand_dof = model.jnt_dofadr[self.native_hand_joints]

        allowed = set(self.native_hand_joints.tolist())
        if model.nu != 20:
            raise ValueError(f"Fixed-wrist policy requires nu == 20 actuators, found {model.nu}")
        if any(int(j) not in allowed for j in model.actuator_trnid[:, 0]):
            raise ValueError("Tool, screw, or virtual wrist must NEVER have an actuator")
        if np.any(np.abs(model.geom_gap) > 1e-9):
            raise ValueError("Non-zero geom_gap detected; must remain 0.0")

        thread_ids = np.flatnonzero(model.eq_type == mujoco.mjtEq.mjEQ_JOINT)
        if len(thread_ids) != 1:
            raise ValueError(f"Expected 1 helical joint equality, found {len(thread_ids)}")
        tid = int(thread_ids[0])
        self.thread_eq_id = tid
        slide_j, hinge_j = int(model.eq_obj1id[tid]), int(model.eq_obj2id[tid])
        self.screw_q = np.array([model.jnt_qposadr[slide_j], model.jnt_qposadr[hinge_j]], dtype=int)
        self.screw_dof = np.array([model.jnt_dofadr[slide_j], model.jnt_dofadr[hinge_j]], dtype=int)
        model.dof_frictionloss[self.screw_dof[1]] = float(self.physics["thread_friction_nm"])
        model.dof_damping[self.screw_dof[1]] = float(self.physics["thread_damping_nm_s"])
        model.dof_damping[self.screw_dof[0]] = 0.005

        self.hand_bodies: set[int] = set()
        for b in range(1, model.nbody):
            cur = b
            while cur > 0:
                if cur == self.palm_body:
                    self.hand_bodies.add(b)
                    break
                cur = int(model.body_parentid[cur])
        self.finger_body_ids = [mjc_body(name) for name in self.hand.fingers]
        self.body_link_names = [
            str(self.model.body_label[self.body_mapping[b]]).rsplit("/", 1)[-1]
            if b < len(self.body_mapping) and self.body_mapping[b] >= 0
            else ""
            for b in range(model.nbody)
        ]
        self.body_finger_idx = [
            ALL_F5.index(name.split("_", 1)[0]) if name.split("_", 1)[0] in ALL_F5 else -1
            for name in self.body_link_names
        ]

        self.hand_geoms = [
            g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) in self.hand_bodies and model.geom_contype[g] != 0
        ]
        self.finger_geoms = [
            [g for g in self.hand_geoms if self.body_finger_idx[int(model.geom_bodyid[g])] == fi]
            for fi in range(5)
        ]
        self.palm_geoms = [g for g in self.hand_geoms if self.body_finger_idx[int(model.geom_bodyid[g])] < 0]
        self.screw_geoms = [
            g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) == self.screw_body and model.geom_contype[g] != 0
        ]

        tool_centerline = []
        tool_ribs = []
        tool_meshes = []
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) != self.tool_body or model.geom_contype[g] == 0:
                continue
            gt = int(model.geom_type[g])
            r_xy = math.hypot(float(model.geom_pos[g, 0]), float(model.geom_pos[g, 1]))
            if gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                tool_centerline.append((float(model.geom_pos[g, 2]), g))
            elif gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                if r_xy < 1e-4:
                    tool_centerline.append((float(model.geom_pos[g, 2]), g))
                else:
                    ang = math.atan2(float(model.geom_pos[g, 1]), float(model.geom_pos[g, 0])) % (2.0 * math.pi)
                    tool_ribs.append((ang, g))
            elif gt == int(mujoco.mjtGeom.mjGEOM_MESH):
                tool_meshes.append(g)
        tool_centerline.sort(key=lambda t: t[0])
        tool_ribs.sort(key=lambda t: t[0])
        if len(tool_centerline) < 6 or len(tool_ribs) < 4 or len(tool_meshes) != 4:
            raise RuntimeError(
                f"Unexpected Deli DL260002B tool geometry counts: centerline={len(tool_centerline)}, "
                f"ribs={len(tool_ribs)}, blade_meshes={len(tool_meshes)}"
            )
        self.shaft_geom = int(tool_centerline[0][1])
        self.handle_seg_geoms = [int(g) for _, g in tool_centerline[1:]]
        self.handle_rib_geoms = [int(g) for _, g in tool_ribs]
        self.handle_geoms = self.handle_seg_geoms + self.handle_rib_geoms

        q_starts = self.model.joint_q_start.numpy()
        screw_j = next(i for i, lbl in enumerate(self.model.joint_label) if "screw_z" in str(lbl))
        tool_j = next(i for i, lbl in enumerate(self.model.joint_label) if "screwdriver_free" in str(lbl))
        self.newton_screw_q0 = int(q_starts[screw_j])
        self.newton_tool_q0 = int(q_starts[tool_j])

        world = ET.parse(scene_xml).getroot().find("worldbody")
        self.tip_local = np.fromstring(world.find("body[@name='screwdriver']/site[@name='blade_tip']").get("pos"), sep=" ")
        self.slot_local = np.fromstring(world.find("body[@name='screw']/site[@name='screw_slot']").get("pos"), sep=" ")
        self.nom_handle_center_z = float(
            np.fromstring(world.find("body[@name='screwdriver']/site[@name='handle_center']").get("pos"), sep=" ")[2]
        )
        self.nom_handle_diam_scale = float(
            self.scene_meta.get("tool_geometry", {}).get("handle_diam_scale", 1.0)
        )

        self.hand_act_ids = [i for i in range(model.nu) if int(model.actuator_trnid[i, 0]) in allowed]
        j_to_idx = {int(j): i for i, j in enumerate(self.native_hand_joints)}
        self._act_to_hand_idx = np.array(
            [j_to_idx[int(model.actuator_trnid[ai, 0])] for ai in range(model.nu)],
            dtype=int,
        )
        self.native.opt.timestep = self.sim_dt

    def _cache_nominal_params(self) -> None:
        m = self.native
        self.nom_geom_size = m.geom_size.copy()
        self.nom_geom_pos = m.geom_pos.copy()
        self.nom_geom_rbound = m.geom_rbound.copy()
        self.nom_geom_friction = m.geom_friction.copy()
        self.nom_geom_solref = m.geom_solref.copy()
        self.nom_body_mass = m.body_mass.copy()
        self.nom_body_inertia = m.body_inertia.copy()
        self.nom_body_ipos = m.body_ipos.copy()
        self.nom_body_pos = m.body_pos.copy()
        self.nom_body_quat = m.body_quat.copy()
        self.nom_joint_X_p = self.model.joint_X_p.numpy().copy()
        self.nom_palm_world_pos = self.nom_joint_X_p[self.palm_newton_joint, :3].astype(np.float64).copy()
        self.nom_palm_world_quat_xyzw = self.nom_joint_X_p[self.palm_newton_joint, 3:7].astype(np.float64).copy()
        self.nom_dof_frictionloss = m.dof_frictionloss.copy()
        self.nom_dof_damping = m.dof_damping.copy()
        self.nom_act_gainprm = m.actuator_gainprm.copy()
        self.nom_act_biasprm = m.actuator_biasprm.copy()
        self.nom_act_forcerange = m.actuator_forcerange.copy()
        self.nom_jnt_actfrcrange = m.jnt_actfrcrange.copy()
        self.nom_eq_data = m.eq_data.copy()
        self.nom_screw_contype = m.geom_contype[self.screw_geoms].copy()
        self.nom_screw_conaffinity = m.geom_conaffinity[self.screw_geoms].copy()
        self.finger_open_dirs = self._compute_finger_open_dirs()

    def _compute_finger_open_dirs(self) -> list[np.ndarray]:
        dirs: list[np.ndarray] = []
        q_base = self.initial_state_q.copy()
        eps = 0.025

        def eval_dist(q_h: np.ndarray, fi: int) -> float:
            q = q_base.copy()
            q[self.q_indices] = q_h
            self.state_in.joint_q.assign(q)
            self.state_in.joint_qd.zero_()
            newton.eval_fk(self.model, self.state_in.joint_q, self.state_in.joint_qd, self.state_in)
            self.solver._update_mjc_data(self.data, self.model, self.state_in)
            mujoco.mj_forward(self.native, self.data)
            return self.min_finger_tool_distance(fi)

        for fi in range(5):
            grad = np.zeros(20, dtype=np.float64)
            joints = [0, 1, 2, 3] if fi == 0 else [4 * fi + 0, 4 * fi + 2, 4 * fi + 3]
            for j in joints:
                qp = self.initial_command.copy()
                qm = self.initial_command.copy()
                qp[j] = min(float(self.sdk_hi20[j]), qp[j] + eps)
                qm[j] = max(float(self.sdk_lo20[j]), qm[j] - eps)
                grad[j] = (eval_dist(qp, fi) - eval_dist(qm, fi)) / max(qp[j] - qm[j], 1e-6)
            nrm = float(np.linalg.norm(grad))
            if nrm > 1e-9:
                grad /= nrm
            dirs.append(grad)
        return dirs

    def min_finger_tool_distance(self, f_idx: int, cutoff: float = 0.05) -> float:
        m, d = self.native, self.data
        best = cutoff
        for hg in self.finger_geoms[f_idx]:
            for tg in self.handle_geoms + [self.shaft_geom]:
                val = mujoco.mj_geomDistance(m, d, hg, tg, best, None)
                if val < best:
                    best = float(val)
        return best

    def min_hand_tool_distance(self, cutoff: float = 0.05) -> float:
        m, d = self.native, self.data
        best = cutoff
        for hg in self.hand_geoms:
            for tg in self.handle_geoms + [self.shaft_geom]:
                val = mujoco.mj_geomDistance(m, d, hg, tg, best, None)
                if val < best:
                    best = float(val)
        return best

    def _set_palm_world_pos(self, pos3: np.ndarray, quat_xyzw: np.ndarray | None = None) -> None:
        p = np.asarray(pos3, dtype=np.float64).reshape(3)
        self._current_palm_pos = p.copy()
        self._current_palm_quat_xyzw = (
            np.asarray(quat_xyzw, dtype=np.float64).reshape(4).copy() if quat_xyzw is not None else None
        )
        j_xp = self.nom_joint_X_p.copy()
        j_xp[self.palm_newton_joint, :3] = p.astype(np.float32)
        if quat_xyzw is not None:
            q_xyzw = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
            q_nrm = float(np.linalg.norm(q_xyzw))
            if q_nrm > 1e-12:
                q_xyzw = q_xyzw / q_nrm
            q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
            j_xp[self.palm_newton_joint, 3:7] = q_xyzw.astype(np.float32)
            self.native.body_quat[self.palm_body] = q_wxyz
            if self.palm_mocap_id >= 0:
                self.data.mocap_quat[self.palm_mocap_id] = q_wxyz
        elif self.palm_mocap_id >= 0:
            self.data.mocap_quat[self.palm_mocap_id] = self.nom_body_quat[self.palm_body]
        self.model.joint_X_p.assign(j_xp)
        self.native.body_pos[self.palm_body] = p
        if self.palm_mocap_id >= 0:
            self.data.mocap_pos[self.palm_mocap_id] = p

    def _apply_palm_z_step(self, dz_m: float) -> None:
        """Move mocap `palm_link` strictly along -Z (`dz_m > 0` descends, `dz_m < 0` yields upward)."""
        if abs(dz_m) <= 1e-12:
            return
        self._current_palm_pos[2] -= float(dz_m)
        if self.palm_mocap_id >= 0:
            self.data.mocap_pos[self.palm_mocap_id, 2] = self._current_palm_pos[2]
        self.native.body_pos[self.palm_body, 2] = self._current_palm_pos[2]
        if not self.fast_native_step:
            j_xp = self.model.joint_X_p.numpy().copy()
            j_xp[self.palm_newton_joint, 2] = np.float32(self._current_palm_pos[2])
            self.model.joint_X_p.assign(j_xp)

    def apply_tool_geometry_and_physics(
        self,
        geom_spec: DeliToolGeometrySpec,
        *,
        handle_mu: float | None = None,
        shaft_mu: float | None = None,
        hand_mu: float | None = None,
        thread_friction_nm: float | None = None,
        thread_damping_nm_s: float | None = None,
        pd_kp_scale: float = 1.0,
        pd_kd_scale: float = 1.0,
        effort_scale: float = 1.0,
        init_yaw_rad: float = 0.0,
        mount_offset_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        mount_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        disable_bit_contacts: bool = False,
        screw_pitch_m: float | None = None,
        z_descent_target_rpm_override: float | None = None,
    ) -> dict[str, Any]:
        """Apply Deli DL260002B tool geometry & physical DR in-place with zero initial interpenetration."""
        m, d = self.native, self.data
        self.active_tool_geom = geom_spec

        m.geom_size[:] = self.nom_geom_size
        m.geom_pos[:] = self.nom_geom_pos
        m.geom_rbound[:] = self.nom_geom_rbound
        m.geom_friction[:] = self.nom_geom_friction
        m.geom_solref[:] = self.nom_geom_solref
        m.body_mass[:] = self.nom_body_mass
        m.body_inertia[:] = self.nom_body_inertia
        m.body_ipos[:] = self.nom_body_ipos
        m.body_pos[:] = self.nom_body_pos
        m.body_quat[:] = self.nom_body_quat
        m.dof_frictionloss[:] = self.nom_dof_frictionloss
        m.dof_damping[:] = self.nom_dof_damping
        m.actuator_gainprm[:] = self.nom_act_gainprm
        m.actuator_biasprm[:] = self.nom_act_biasprm
        m.actuator_forcerange[:] = self.nom_act_forcerange
        m.jnt_actfrcrange[:] = self.nom_jnt_actfrcrange
        m.eq_data[:] = self.nom_eq_data
        m.geom_contype[self.screw_geoms] = 0 if disable_bit_contacts else self.nom_screw_contype
        m.geom_conaffinity[self.screw_geoms] = 0 if disable_bit_contacts else self.nom_screw_conaffinity

        layout = compute_deli_primitive_layout(geom_spec)
        sh = layout["shaft"]
        m.geom_pos[self.shaft_geom] = sh["pos"]
        m.geom_size[self.shaft_geom] = sh["size"]
        m.geom_rbound[self.shaft_geom] = sh["rbound"]
        base_handle_mu = float(handle_mu) if handle_mu is not None else float(self.physics["handle_friction"][0])
        bolster_mu = max(0.35, min(base_handle_mu, 0.59 * base_handle_mu))
        for g, seg in zip(self.handle_seg_geoms, layout["handle_segments"], strict=True):
            m.geom_pos[g] = seg["pos"]
            m.geom_size[g] = seg["size"]
            m.geom_rbound[g] = seg["rbound"]
            if seg.get("friction_group") == "smooth_pp":
                m.geom_friction[g, 0] = bolster_mu
            elif handle_mu is not None:
                m.geom_friction[g, 0] = base_handle_mu
        for g, rib in zip(self.handle_rib_geoms, layout["handle_ribs"], strict=True):
            m.geom_pos[g] = rib["pos"]
            m.geom_size[g] = rib["size"]
            m.geom_rbound[g] = rib["rbound"]
            if handle_mu is not None:
                m.geom_friction[g, 0] = base_handle_mu

        m.body_mass[self.tool_body] = float(geom_spec.tool_mass_kg)
        m.body_inertia[self.tool_body] = geom_spec.diaginertia_kg_m2
        m.body_ipos[self.tool_body] = geom_spec.com_local_m

        if shaft_mu is not None:
            m.geom_friction[self.shaft_geom, 0] = float(shaft_mu)
        if hand_mu is not None:
            for g in self.hand_geoms:
                m.geom_friction[g, 0] = float(hand_mu)

        if thread_friction_nm is not None:
            m.dof_frictionloss[self.screw_dof[1]] = float(thread_friction_nm)
        if thread_damping_nm_s is not None:
            m.dof_damping[self.screw_dof[1]] = float(thread_damping_nm_s)
        if screw_pitch_m is not None:
            self.active_pitch_m = float(screw_pitch_m)
            a1 = -self.active_pitch_m / (2.0 * math.pi)
            m.eq_data[self.thread_eq_id, 1] = a1
        else:
            self.active_pitch_m = self.pitch
            a1 = float(self.nom_eq_data[self.thread_eq_id, 1])
        m.eq_data[self.thread_eq_id, 0] = -a1 * float(init_yaw_rad)
        self._active_z_target_rpm = (
            float(z_descent_target_rpm_override)
            if z_descent_target_rpm_override is not None
            else self.z_descent_target_rpm
        )

        for ai in self.hand_act_ids:
            kp_eff = self.base_hand_kp * float(pd_kp_scale)
            kd_eff = self.base_hand_kd * float(pd_kd_scale)
            m.actuator_gainprm[ai, 0] = kp_eff
            m.actuator_biasprm[ai, 1] = -kp_eff
            m.actuator_biasprm[ai, 2] = -kd_eff
            m.actuator_forcerange[ai] = self.nom_act_forcerange[ai] * float(effort_scale)
            j_id = int(m.actuator_trnid[ai, 0])
            m.jnt_actfrcrange[j_id] = self.nom_jnt_actfrcrange[j_id] * float(effort_scale)

        dz_handle = float(geom_spec.handle_center_z_m - self.nom_handle_center_z)
        extra_diam_r = (
            0.0
            if self.hand.side == "right"
            else float(np.clip((float(geom_spec.handle_diam_scale) - self.nom_handle_diam_scale) * 0.014, -0.0045, 0.0060))
        )
        palm_pos = self.nom_palm_world_pos.copy()
        palm_pos[0] += extra_diam_r + float(mount_offset_xyz_m[0])
        palm_pos[1] += float(mount_offset_xyz_m[1])
        palm_pos[2] += dz_handle + float(mount_offset_xyz_m[2])
        rpy_arr = np.asarray(mount_rpy_deg, dtype=np.float64).reshape(3)
        if float(np.max(np.abs(rpy_arr))) > 1e-9:
            p_pivot = np.array([0.0, 0.0, float(geom_spec.handle_center_z_m)], dtype=np.float64)
            r_nom = Rotation.from_quat(self.nom_palm_world_quat_xyzw)
            r_err = Rotation.from_euler("xyz", np.deg2rad(rpy_arr))
            palm_pos = p_pivot + r_err.apply(palm_pos - p_pivot)
            palm_quat_xyzw: np.ndarray | None = (r_err * r_nom).as_quat()
        else:
            palm_quat_xyzw = None
        self._set_palm_world_pos(palm_pos, palm_quat_xyzw)

        mujoco.mj_setConst(m, d)
        self.solver.reset(self.state_in)

        q = self.initial_state_q.copy()
        q[self.newton_screw_q0 + 1] = float(init_yaw_rad)
        rot_yaw = Rotation.from_euler("z", -float(init_yaw_rad))
        pos0 = q[self.newton_tool_q0 : self.newton_tool_q0 + 3].copy()
        q[self.newton_tool_q0 : self.newton_tool_q0 + 3] = pos0 + self.tip_local - rot_yaw.apply(self.tip_local)
        q_tool_rot = Rotation.from_quat(q[self.newton_tool_q0 + 3 : self.newton_tool_q0 + 7])
        q[self.newton_tool_q0 + 3 : self.newton_tool_q0 + 7] = (rot_yaw * q_tool_rot).as_quat()

        q_hand = self.initial_command.copy()
        target_clear_m = 0.0005
        changed = False
        for _ in range(32):
            q[self.q_indices] = q_hand
            self.state_in.joint_q.assign(q)
            self.state_in.joint_qd.zero_()
            newton.eval_fk(self.model, self.state_in.joint_q, self.state_in.joint_qd, self.state_in)
            self.state_out.assign(self.state_in)
            self.solver._update_mjc_data(self.data, self.model, self.state_in)
            self.data.qacc_warmstart[:] = 0.0
            mujoco.mj_forward(m, d)
            changed = False
            for fi in range(5):
                d_fi = self.min_finger_tool_distance(fi)
                if d_fi < target_clear_m:
                    step_vec = self.finger_open_dirs[fi]
                    if np.linalg.norm(step_vec) < 1e-9:
                        continue
                    q_try = clamp_rad_for_sdk2(
                        q_hand + 0.045 * step_vec,
                        urdf_lo20=self.hand.limits[:, 0],
                        urdf_hi20=self.hand.limits[:, 1],
                    )
                    if np.linalg.norm(q_try - q_hand) > 1e-6:
                        q_hand = q_try
                        changed = True
            if not changed:
                break

        if changed:
            q[self.q_indices] = q_hand
            self.state_in.joint_q.assign(q)
            self.state_in.joint_qd.zero_()
            newton.eval_fk(self.model, self.state_in.joint_q, self.state_in.joint_qd, self.state_in)
            self.state_out.assign(self.state_in)
            self.solver._update_mjc_data(self.data, self.model, self.state_in)
            self.data.qacc_warmstart[:] = 0.0
            mujoco.mj_forward(m, d)

        for _ in range(10):
            if self.min_hand_tool_distance() >= 0.0003:
                break
            palm_pos[0] += 0.0025
            self._set_palm_world_pos(palm_pos, palm_quat_xyzw)
            newton.eval_fk(self.model, self.state_in.joint_q, self.state_in.joint_qd, self.state_in)
            self.state_out.assign(self.state_in)
            mujoco.mj_setConst(m, d)
            self.solver._update_mjc_data(self.data, self.model, self.state_in)
            mujoco.mj_forward(m, d)

        q_hand = clamp_rad_for_sdk2(q_hand, urdf_lo20=self.hand.limits[:, 0], urdf_hi20=self.hand.limits[:, 1])
        _ = rad_to_sdk2_deg(q_hand, strict=True)

        self.command = q_hand.copy()
        self.targets = self.initial_targets.copy()
        self.targets[self.q_indices] = self.command
        self.control.joint_target_q.assign(self.targets)
        self.time = 0.0
        self.zero_screw = self.data.qpos[self.screw_q].copy()
        self._prev_tool_yaw = self._tool_yaw_rad()
        self._tool_cw_rad = 0.0
        self._z_descent_start_palm_z = float(self._current_palm_pos[2])
        self._z_descent_mm = 0.0
        self._z_descent_paused = False
        self._z_descent_pause_steps = 0
        self._z_descent_relief_steps = 0
        self._z_axial_force_n = 0.0
        self._cmd_stage1_q = self.command.copy()
        self._cmd_prev_step_q = np.zeros(20, dtype=np.float64)
        self.native.opt.timestep = self.sim_dt
        return {
            "min_hand_tool_dist_mm": round(self.min_hand_tool_distance() * 1000.0, 3),
            "palm_world_pos_m": [round(float(x), 5) for x in self.data.xpos[self.palm_body]],
        }

    def set_z_descent_active(self, enabled: bool) -> None:
        self._active_z_descent_enabled = bool(enabled)

    def set_thor_command_filter(
        self,
        *,
        enabled: bool,
        beta: float = 0.60,
        slew_rad_s: float = 4.1,
        accel_rad_s2: float = 125.0,
    ) -> None:
        self._thor_filter_enabled = bool(enabled)
        self._thor_filter_beta = float(np.clip(beta, 0.05, 1.0))
        self._thor_filter_slew = float(max(0.5, slew_rad_s))
        self._thor_filter_accel = float(max(5.0, accel_rad_s2))
        self._cmd_stage1_q = self.command.copy()
        self._cmd_prev_step_q = np.zeros(20, dtype=np.float64)

    def reset(
        self,
        *,
        geom_spec: DeliToolGeometrySpec | None = None,
        disable_bit_contacts: bool = False,
        apply_geometry: bool = True,
    ) -> dict[str, Any]:
        self._active_z_descent_enabled = bool(self.z_descent_enabled)
        self._cmd_stage1_q = self.initial_command.copy()
        self._cmd_prev_step_q = np.zeros(20, dtype=np.float64)
        self.state_in.clear_forces()
        self.state_in.joint_q.assign(self.initial_state_q)
        self.state_in.joint_qd.zero_()
        if apply_geometry:
            self._set_palm_world_pos(self.nom_palm_world_pos)
            newton.eval_fk(self.model, self.state_in.joint_q, self.state_in.joint_qd, self.state_in)
            self.state_out.assign(self.state_in)
            self.targets = self.initial_targets.copy()
            self.command = self.initial_command.copy()
            self.control.joint_target_q.assign(self.targets)
            self.solver.reset(self.state_in)
            return self.apply_tool_geometry_and_physics(
                geom_spec or DELI_DL260002B_SPEC,
                disable_bit_contacts=disable_bit_contacts,
            )
        return {}

    def _tool_yaw_rad(self) -> float:
        rot = self.data.xmat[self.tool_body].reshape(3, 3)
        return float(np.arctan2(rot[1, 0], rot[0, 0]))

    def _update_tool_spin(self) -> None:
        yaw = self._tool_yaw_rad()
        dyaw = ((yaw - self._prev_tool_yaw + np.pi) % (2.0 * np.pi)) - np.pi
        self._tool_cw_rad += -dyaw
        self._prev_tool_yaw = yaw

    def tip_slot_error_m(self) -> np.ndarray:
        d = self.data
        tip_w = d.xpos[self.tool_body] + d.xmat[self.tool_body].reshape(3, 3) @ self.tip_local
        slot_w = d.xpos[self.screw_body] + d.xmat[self.screw_body].reshape(3, 3) @ self.slot_local
        return tip_w - slot_w

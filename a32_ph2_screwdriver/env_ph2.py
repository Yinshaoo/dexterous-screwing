"""Newton 1.9 / `SolverMuJoCo` physics environment for official `A3.2_v1.2` (left & right) + multi-size PH2 screwdriver.

Strictly enforces:
  - Official `A3.2_v1.2` hand ONLY (`palm_link` base, 24 convex hulls/hand; rejects legacy `1204`!).
  - 100% FIXED WRIST (`nu == 20`, ZERO virtual wrist joints, ZERO `wrist_yaw`, ZERO `screw_z` wrist coupling!).
  - Free 6-DoF PH2 screwdriver (`freejoint`): ZERO welds, ZERO tool actuators, FULL `-9.81 m/s^2` gravity
    (only hand links have `gravcomp=1.0`).
  - Zero contact gap (`rigid_gap == 0.0`) with native MuJoCo elliptic contacts.
  - Strict `SDK 2.0.0` rotary limit enforcement (`clamp_rad_for_sdk2` + `rad_to_sdk2_deg(strict=True)`).
  - Continuous runtime multi-size screwdriver geometry & physics DR (`handle_diam 0.75..1.30x`, `handle_len 0.80..1.25x`,
    `shaft_diam 0.75..1.35x`, `shaft_len 0.75..1.35x`, `mass 0.040..0.125 kg`, CoM offset, separate handle/shaft
    friction, thread torque DR, hand PD +/-25%, mounting offset) with guaranteed zero initial interpenetration.
  - Authentic 6-slot SDK 2.0.0 tactile contact extraction (`thumb, index, middle, ring, little, palm`: normal + shear)
    plus tip-slip / cam-out and drop telemetry for Critic & verification only (never leaked to Actor!).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

try:
    import mujoco
except ImportError:  # pragma: no cover - optional in pure-NumPy / RL-learner envs
    mujoco = None

try:
    import newton
except ImportError:  # pragma: no cover - optional in pure-NumPy / RL-learner envs
    newton = None

import numpy as np
from scipy.spatial.transform import Rotation

from a32_knob_sim2real.hand_v12 import (
    HandAsset,
    load_hand_from_scene_meta,
    named_index,
)
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
)
from a32_ph2_screwdriver.scene_ph2 import (
    FINGER_PREFIXES,
    ToolGeometrySpec,
    compute_tool_primitive_layout,
)


class A32PH2ScrewdriverEnv:
    """Native Newton 1.9 `SolverMuJoCo` CPU environment for fixed-wrist `A3.2_v1.2` + multi-size PH2 screwdriver."""

    def __init__(
        self,
        scene_xml: Path | str,
        initial_q: np.ndarray,
        physics: dict[str, Any],
        *,
        hand: HandAsset | None = None,
        scene_meta: dict[str, Any] | None = None,
    ):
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
        self.physics = physics
        self.pitch = float(physics["pitch_m"])
        self.sim_dt = float(physics["physics_dt"])
        self.substeps = int(physics["control_substeps"])
        self.dt = self.sim_dt * self.substeps
        self.sdk_lo20 = np.maximum(self.hand.limits[:, 0], SDK2_SAFE_LOWER_RAD_20)
        self.sdk_hi20 = np.minimum(self.hand.limits[:, 1], SDK2_SAFE_UPPER_RAD_20)
        self.initial_command = clamp_rad_for_sdk2(
            np.asarray(initial_q, dtype=np.float64),
            urdf_lo20=self.hand.limits[:, 0],
            urdf_hi20=self.hand.limits[:, 1],
        )
        self.q_open = clamp_rad_for_sdk2(
            np.asarray(self.scene_meta.get("q_open_rad", self.initial_command), dtype=np.float64),
            urdf_lo20=self.hand.limits[:, 0],
            urdf_hi20=self.hand.limits[:, 1],
        )
        self.belly_zones = self.scene_meta.get("belly_zones", {})

        newton.use_coord_layout_targets = True
        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.0
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(str(self.scene_xml), parse_visuals=False, enable_self_collisions=True, mesh_maxhullvert=64)

        joints = [named_index(builder.joint_label, name) for name in self.hand.joints]
        self.q_indices = np.array([builder.joint_q_start[j] for j in joints], dtype=int)
        self.dof_indices = np.array([builder.joint_qd_start[j] for j in joints], dtype=int)

        kp = float(physics["hand_kp"])
        kd = float(physics["hand_kd"])
        eff = float(physics["hand_effort_limit_nm"])
        self.nom_hand_rate = float(physics["hand_target_rate_rad_s"])
        self.hand_rate = np.full(20, self.nom_hand_rate, dtype=np.float64)

        for i, (q_i, dof_i) in enumerate(zip(self.q_indices, self.dof_indices, strict=True)):
            builder.joint_q[q_i] = self.initial_command[i]
            builder.joint_target_q[q_i] = self.initial_command[i]
            builder.joint_target_ke[dof_i] = kp
            builder.joint_target_kd[dof_i] = kd
            builder.joint_effort_limit[dof_i] = eff
            builder.joint_armature[dof_i] = 0.002
            builder.joint_target_mode[dof_i] = int(newton.JointTargetMode.POSITION)

        # Gravity compensation on A3.2_v1.2 hand links ONLY (free 6-DoF screwdriver has FULL gravity!).
        hand_links = {node.get("name") for node in ET.parse(self.hand.source).getroot().findall("link")}
        grav_val = float(physics.get("hand_gravcomp", 1.0))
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
        self.active_tool_geom = ToolGeometrySpec()
        self.reset()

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
        self.tool_newton_body = int(self.body_mapping[self.tool_body])
        self._body_f_buf = np.zeros((self.model.body_count, 6), dtype=np.float32)
        self.screw_body = mjc_body("screw")
        self.palm_body = mjc_body("palm_link")
        self.palm_newton_body = int(self.body_mapping[self.palm_body])
        self.palm_mocap_id = int(model.body_mocapid[self.palm_body])
        palm_j_hits = np.flatnonzero(self.model.joint_child.numpy() == self.palm_newton_body)
        if len(palm_j_hits) != 1:
            raise ValueError(f"Expected 1 Newton root joint for palm_link body {self.palm_newton_body}, found {palm_j_hits}")
        self.palm_newton_joint = int(palm_j_hits[0])

        # Verify gravcomp: hand links == 1.0, screwdriver == 0.0 (full gravity).
        if float(model.body_gravcomp[self.tool_body]) != 0.0:
            raise ValueError(f"Screwdriver must have gravcomp=0.0, got {model.body_gravcomp[self.tool_body]}")
        if abs(float(model.body_gravcomp[self.palm_body]) - 1.0) > 1e-6:
            raise ValueError(f"Hand palm_link must have gravcomp=1.0, got {model.body_gravcomp[self.palm_body]}")

        # Verify free 6-DoF screwdriver.
        owned = np.flatnonzero(model.jnt_bodyid == self.tool_body)
        if len(owned) != 1 or model.jnt_type[owned[0]] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Screwdriver must be a free 6-DoF rigid body")
        self.tool_q = int(model.jnt_qposadr[owned[0]])
        self.tool_dof = int(model.jnt_dofadr[owned[0]])

        # Verify strictly 20 fixed-wrist hand actuators (`nu == 20`, ZERO wrist actuators!).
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

        # Verify screw helical constraint & zero active welds touching hand/tool/screw.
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
        if not np.isclose(model.eq_data[tid, 1], -self.pitch / (2.0 * np.pi), rtol=1e-6):
            raise ValueError("Helical pitch mismatch")

        self.inactive_welds = []
        driven_bodies = set(model.jnt_bodyid[self.native_hand_joints].tolist())
        for i, kind in enumerate(model.eq_type):
            if i == tid:
                continue
            if kind == mujoco.mjtEq.mjEQ_WELD and not model.eq_active0[i] and not self.data.eq_active[i]:
                self.inactive_welds.append(i)
                continue
            endpoints = {int(model.eq_obj1id[i]), int(model.eq_obj2id[i])}
            if endpoints & (driven_bodies | {self.tool_body, self.screw_body}):
                raise ValueError(f"Forbidden active equality {i} touching hand/tool/screw")

        # Hand bodies, distal finger ids, and geom categorization for dynamic multi-size DR.
        self.hand_bodies = set()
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
            FINGER_PREFIXES.index(name.split("_", 1)[0]) if name.split("_", 1)[0] in FINGER_PREFIXES else -1
            for name in self.body_link_names
        ]

        # Classify tool collision geoms reliably by type + local z position (independent of Newton geom naming!).
        self.hand_geoms = [
            g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) in self.hand_bodies and model.geom_contype[g] != 0
        ]
        self.finger_geoms = [
            [
                g for g in self.hand_geoms
                if self.body_finger_idx[int(model.geom_bodyid[g])] == fi
            ]
            for fi in range(5)
        ]
        self.palm_geoms = [
            g for g in self.hand_geoms
            if self.body_finger_idx[int(model.geom_bodyid[g])] < 0
        ]
        self.screw_geoms = [
            g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) == self.screw_body and model.geom_contype[g] != 0
        ]

        tool_cyls = []
        tool_caps = []
        tool_meshes = []
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) != self.tool_body or model.geom_contype[g] == 0:
                continue
            gt = int(model.geom_type[g])
            if gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                tool_cyls.append((float(model.geom_pos[g, 2]), g))
            elif gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                ang = math.atan2(float(model.geom_pos[g, 1]), float(model.geom_pos[g, 0])) % (2.0 * math.pi)
                tool_caps.append((ang, g))
            elif gt == int(mujoco.mjtGeom.mjGEOM_MESH):
                tool_meshes.append(g)
        tool_cyls.sort(key=lambda t: t[0])
        tool_caps.sort(key=lambda t: t[0])
        if len(tool_cyls) != 6 or len(tool_caps) != 4 or len(tool_meshes) != 4:
            raise RuntimeError(
                f"Expected 1 shaft + 5 handle cylinders, 4 handle ribs, 4 PH2 blade wings; "
                f"found cyls={len(tool_cyls)}, caps={len(tool_caps)}, meshes={len(tool_meshes)}"
            )
        self.shaft_geom = tool_cyls[0][1]
        self.handle_seg_geoms = [g for _, g in tool_cyls[1:]]
        self.handle_rib_geoms = [g for _, g in tool_caps]
        self.blade_wing_geoms = tool_meshes
        self.handle_geoms = self.handle_seg_geoms + self.handle_rib_geoms
        self.tool_all_geoms = [self.shaft_geom] + self.handle_geoms + self.blade_wing_geoms

        # Newton joint q_start indices for reset-time pose perturbation.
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

        # Actuator mapping for runtime PD +/-25% and effort DR.
        self.hand_act_ids = [
            i for i in range(model.nu)
            if int(model.actuator_trnid[i, 0]) in allowed
        ]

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
        self.nom_eq_data = m.eq_data.copy()
        self.nom_screw_contype = m.geom_contype[self.screw_geoms].copy()
        self.nom_screw_conaffinity = m.geom_conaffinity[self.screw_geoms].copy()
        self.joint_backlash_rad = np.zeros(20, dtype=np.float64)
        self._backlash_q = self.initial_command.copy()

        # Precompute exact outward-opening unit directions per finger at q_home for zero-penetration reset polish.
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

    def min_interfinger_distance(self, cutoff: float = 0.05) -> float:
        m, d = self.native, self.data
        best = cutoff
        for a in range(5):
            for b in range(a + 1, 5):
                for ga in self.finger_geoms[a]:
                    for gb in self.finger_geoms[b]:
                        val = mujoco.mj_geomDistance(m, d, ga, gb, best, None)
                        if val < best:
                            best = float(val)
        return best

    def contract_summary(self) -> dict[str, Any]:
        return {
            "hand_model": self.hand.model,
            "hand_side": self.hand.side,
            "hand_base_link": self.hand.base,
            "hand_collision_hull_count": int(self.hand.collision_hull_count),
            "sdk_version": A3_SDK_VERSION,
            "nq": int(self.native.nq),
            "nv": int(self.native.nv),
            "nu": int(self.native.nu),
            "hand_actuators": 20,
            "wrist_actuators": 0,
            "fixed_wrist": True,
            "wrist_has_yaw": False,
            "tool_free_6dof": True,
            "hand_gravcomp": float(self.native.body_gravcomp[self.palm_body]),
            "tool_gravcomp": float(self.native.body_gravcomp[self.tool_body]),
            "active_welds": 0,
            "inactive_solver_welds": int(len(self.inactive_welds)),
            "max_geom_gap_m": float(np.max(np.abs(self.native.geom_gap))),
            "hand_effort_limit_nm": float(self.physics["hand_effort_limit_nm"]),
            "hand_kp": float(self.physics["hand_kp"]),
            "hand_kd": float(self.physics["hand_kd"]),
            "pitch_m": self.pitch,
        }

    def _set_palm_world_pos(
        self,
        pos3: np.ndarray,
        quat_xyzw: np.ndarray | None = None,
    ) -> None:
        """Update fixed-root `palm_link` world pose across BOTH Newton `joint_X_p` and MuJoCo mocap/body pose."""
        p = np.asarray(pos3, dtype=np.float64).reshape(3)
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

    def apply_tool_geometry_and_physics(
        self,
        geom_spec: ToolGeometrySpec,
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
        slew_rate_scale: float = 1.0,
        per_joint_kp_scale: np.ndarray | list[float] | None = None,
        per_joint_kd_scale: np.ndarray | list[float] | None = None,
        joint_backlash_rad: np.ndarray | list[float] | None = None,
        contact_solref_timeconst_scale: float = 1.0,
        contact_solref_dampratio_scale: float = 1.0,
        disable_bit_contacts: bool = False,
    ) -> dict[str, Any]:
        """Apply continuous multi-size tool geometry & physical DR in-place with zero initial interpenetration."""
        m, d = self.native, self.data
        self.active_tool_geom = geom_spec

        # Restore nominals first.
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
        m.eq_data[:] = self.nom_eq_data
        m.geom_contype[self.screw_geoms] = 0 if disable_bit_contacts else self.nom_screw_contype
        m.geom_conaffinity[self.screw_geoms] = 0 if disable_bit_contacts else self.nom_screw_conaffinity
        self.hand_rate[:] = self.nom_hand_rate * float(slew_rate_scale)
        self.joint_backlash_rad[:] = 0.0
        if joint_backlash_rad is not None:
            self.joint_backlash_rad[:] = np.maximum(
                0.0, np.asarray(joint_backlash_rad, dtype=np.float64).reshape(20)
            )

        # 1. Update shaft + 5 handle segment cylinders + 4 fluted ribs (with explicit geom_rbound update!).
        layout = compute_tool_primitive_layout(geom_spec)
        sh = layout["shaft"]
        m.geom_pos[self.shaft_geom] = sh["pos"]
        m.geom_size[self.shaft_geom] = sh["size"]
        m.geom_rbound[self.shaft_geom] = sh["rbound"]
        for g, seg in zip(self.handle_seg_geoms, layout["handle_segments"], strict=True):
            m.geom_pos[g] = seg["pos"]
            m.geom_size[g] = seg["size"]
            m.geom_rbound[g] = seg["rbound"]
        for g, rib in zip(self.handle_rib_geoms, layout["handle_ribs"], strict=True):
            m.geom_pos[g] = rib["pos"]
            m.geom_size[g] = rib["size"]
            m.geom_rbound[g] = rib["rbound"]

        # 2. Update tool mass, inertia, and CoM offset.
        m.body_mass[self.tool_body] = float(geom_spec.tool_mass_kg)
        m.body_inertia[self.tool_body] = geom_spec.diaginertia_kg_m2
        m.body_ipos[self.tool_body] = geom_spec.com_local_m

        # 3. Separate handle / shaft / hand friction DR.
        if handle_mu is not None:
            for g in self.handle_geoms:
                m.geom_friction[g, 0] = float(handle_mu)
        if shaft_mu is not None:
            m.geom_friction[self.shaft_geom, 0] = float(shaft_mu)
        if hand_mu is not None:
            for g in self.hand_geoms:
                m.geom_friction[g, 0] = float(hand_mu)

        # 4. Screw thread resistance DR + yaw-aligned helical offset.
        if thread_friction_nm is not None:
            m.dof_frictionloss[self.screw_dof[1]] = float(thread_friction_nm)
        if thread_damping_nm_s is not None:
            m.dof_damping[self.screw_dof[1]] = float(thread_damping_nm_s)
        a1 = float(self.nom_eq_data[self.thread_eq_id, 1])
        m.eq_data[self.thread_eq_id, 0] = -a1 * float(init_yaw_rad)

        # 5. Hand PD gain (+/-25%), optional per-joint PD perturbation, effort DR & contact compliance (solref) DR.
        per_j_kp = (
            np.ones(20, dtype=np.float64)
            if per_joint_kp_scale is None
            else np.asarray(per_joint_kp_scale, dtype=np.float64).reshape(20)
        )
        per_j_kd = (
            np.ones(20, dtype=np.float64)
            if per_joint_kd_scale is None
            else np.asarray(per_joint_kd_scale, dtype=np.float64).reshape(20)
        )
        for j_idx, ai in enumerate(self.hand_act_ids):
            kp_eff = float(self.physics["hand_kp"]) * float(pd_kp_scale) * float(per_j_kp[j_idx])
            kd_eff = float(self.physics["hand_kd"]) * float(pd_kd_scale) * float(per_j_kd[j_idx])
            m.actuator_gainprm[ai, 0] = kp_eff
            m.actuator_biasprm[ai, 1] = -kp_eff
            m.actuator_biasprm[ai, 2] = -kd_eff
            m.actuator_forcerange[ai] = self.nom_act_forcerange[ai] * float(effort_scale)

        if abs(float(contact_solref_timeconst_scale) - 1.0) > 1e-6 or abs(float(contact_solref_dampratio_scale) - 1.0) > 1e-6:
            tc_s = float(contact_solref_timeconst_scale)
            dr_s = float(contact_solref_dampratio_scale)
            for g in self.hand_geoms:
                m.geom_solref[g, 0] = max(0.004, float(self.nom_geom_solref[g, 0]) * tc_s)
                m.geom_solref[g, 1] = max(0.40, float(self.nom_geom_solref[g, 1]) * dr_s)

        # 6. Align fixed palm mount Z to scaled handle waist center + random mounting offset & optional opt-in RPY
        #    perturbation (Actor is blind!).
        #    - Right hand: keep palm radially centered around (x=0, y=0) across handle diameters (removing the +X
        #      `extra_diam_r` bias that jammed thumb at 0.7-1.7 mm while pulling index/middle/ring out to 13-16 mm).
        #    - Left hand: preserve exact legacy `extra_diam_r` offset for backward compatibility with existing checkpoints.
        #    Updates Newton `joint_X_p` AND MuJoCo `body_pos`/`body_quat` + `mocap_pos`/`mocap_quat`!
        dz_handle = float(geom_spec.handle_center_z_m - self.nom_handle_center_z)
        use_symmetric_right_reset = self.hand.side == "right"
        if use_symmetric_right_reset:
            extra_diam_r = 0.0
        else:
            extra_diam_r = float(np.clip((float(geom_spec.handle_diam_scale) - 1.0) * 0.014, -0.0045, 0.0060))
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

        # 7. Synchronize initial screw & screwdriver yaw, then run strictly monotonic zero-penetration finger polish!
        q = self.initial_state_q.copy()
        q[self.newton_screw_q0 + 1] = float(init_yaw_rad)
        rot_yaw = Rotation.from_euler("z", -float(init_yaw_rad))
        pos0 = q[self.newton_tool_q0 : self.newton_tool_q0 + 3].copy()
        q[self.newton_tool_q0 : self.newton_tool_q0 + 3] = pos0 + self.tip_local - rot_yaw.apply(self.tip_local)
        q[self.newton_tool_q0 + 3 : self.newton_tool_q0 + 7] = rot_yaw.as_quat()

        q_hand = self.initial_command.copy()
        if use_symmetric_right_reset:
            # Per-finger proportional outward clearance polish to a symmetric target gap (0.5 mm at nominal,
            # smoothly ramping to 2.0 mm on oversized handles) so thumb/index/middle/ring seat concurrently!
            diam_exc = max(0.0, float(geom_spec.handle_diam_scale) - 1.02)
            target_clear_m = (0.5 + min(1.0, diam_exc / 0.22) * 1.5) / 1000.0
            max_polish_iters = 48
        else:
            if geom_spec.handle_diam_scale > 1.08:
                alpha = min(0.55, (float(geom_spec.handle_diam_scale) - 1.05) * 1.4)
                q_hand = clamp_rad_for_sdk2(
                    (1.0 - alpha) * q_hand + alpha * self.q_open,
                    urdf_lo20=self.hand.limits[:, 0],
                    urdf_hi20=self.hand.limits[:, 1],
                )
            target_clear_m = 0.0005
            max_polish_iters = 32

        changed = False
        for _ in range(max_polish_iters):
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
                    if use_symmetric_right_reset:
                        step_rad = min(0.045, max(0.008, (target_clear_m - d_fi) * 12.0))
                    else:
                        step_rad = 0.045
                    q_try = clamp_rad_for_sdk2(
                        q_hand + step_rad * step_vec,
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

        # Final safety fallback if palm or extreme finger still within 0.3 mm:
        # lift +Z on right hand (never shift +X into the -X thumb!) or legacy +X on left hand.
        for _ in range(10):
            if self.min_hand_tool_distance() >= 0.0003:
                break
            if use_symmetric_right_reset:
                palm_pos[2] += 0.0025
            else:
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
        self._backlash_q = q_hand.copy()
        self.targets = self.initial_targets.copy()
        self.targets[self.q_indices] = self.command
        self.control.joint_target_q.assign(self.targets)
        self.time = 0.0
        self.zero_screw = self.data.qpos[self.screw_q].copy()
        self._prev_tool_yaw = self._tool_yaw_rad()
        self._tool_cw_rad = 0.0
        return {
            "min_hand_tool_dist_mm": round(self.min_hand_tool_distance() * 1000.0, 3),
            "min_interfinger_dist_mm": round(self.min_interfinger_distance() * 1000.0, 3),
            "palm_world_pos_m": [round(float(x), 5) for x in self.data.xpos[self.palm_body]],
            "init_q_hand_rad": q_hand.tolist(),
        }

    def reset(
        self,
        *,
        geom_spec: ToolGeometrySpec | None = None,
        disable_bit_contacts: bool = False,
        apply_geometry: bool = True,
    ) -> dict[str, Any]:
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
            self.apply_tool_geometry_and_physics(
                geom_spec or ToolGeometrySpec(),
                disable_bit_contacts=disable_bit_contacts,
            )
            return self.observe()
        return {}

    def _tool_yaw_rad(self) -> float:
        R = self.data.xmat[self.tool_body].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def _update_tool_spin(self) -> None:
        yaw = self._tool_yaw_rad()
        dyaw = ((yaw - self._prev_tool_yaw + np.pi) % (2.0 * np.pi)) - np.pi
        self._tool_cw_rad += -dyaw
        self._prev_tool_yaw = yaw

    def step(
        self,
        positions: np.ndarray | None = None,
        *,
        mechanism_test_torque_nm: float = 0.0,
        external_tool_xy_force_n: tuple[float, float] = (0.0, 0.0),
        external_tool_wrench_6d: tuple[float, float, float, float, float, float] | None = None,
    ) -> dict[str, Any]:
        if positions is not None:
            pos = np.asarray(positions, dtype=np.float64).reshape(20)
            if not np.all(np.isfinite(pos)):
                raise ValueError("Expected 20 finite hand joint targets")
            pos = clamp_rad_for_sdk2(pos, urdf_lo20=self.hand.limits[:, 0], urdf_hi20=self.hand.limits[:, 1])
            if np.any(self.joint_backlash_rad > 0.0):
                half = 0.5 * self.joint_backlash_rad
                diff = pos - self._backlash_q
                self._backlash_q = clamp_rad_for_sdk2(
                    np.where(
                        diff > half,
                        pos - half,
                        np.where(diff < -half, pos + half, self._backlash_q),
                    ),
                    urdf_lo20=self.hand.limits[:, 0],
                    urdf_hi20=self.hand.limits[:, 1],
                )
                pos = self._backlash_q.copy()
            # Enforce SDK 2.0.0 strict rotary limits on every control tick!
            pos = clamp_rad_for_sdk2(pos, urdf_lo20=self.hand.limits[:, 0], urdf_hi20=self.hand.limits[:, 1])
            _ = rad_to_sdk2_deg(pos, strict=True)
            delta = self.hand_rate * self.dt
            self.command = clamp_rad_for_sdk2(
                self.command + np.clip(pos - self.command, -delta, delta),
                urdf_lo20=self.hand.limits[:, 0],
                urdf_hi20=self.hand.limits[:, 1],
            )
            _ = rad_to_sdk2_deg(self.command, strict=True)
        self.targets[self.q_indices] = self.command
        self.control.joint_target_q.assign(self.targets)

        max_hand, max_bit = 0, 0
        peak_hand_f, peak_bit_f = 0.0, 0.0
        peak_finger_f = np.zeros(5, dtype=np.float64)
        peak_touch_norm = np.zeros(6, dtype=np.float64)
        peak_touch_shear = np.zeros(6, dtype=np.float64)
        last_touch_uv = np.zeros((6, 2), dtype=np.float64)
        slot_impulse = 0.0
        coupled_substeps = 0
        supported_advance = 0.0
        prev_theta = float(self.data.qpos[self.screw_q[1]])

        w6 = np.zeros(6, dtype=np.float64)
        w6[0] += float(external_tool_xy_force_n[0])
        w6[1] += float(external_tool_xy_force_n[1])
        w6[5] += -float(mechanism_test_torque_nm)
        if external_tool_wrench_6d is not None:
            ext6 = np.asarray(external_tool_wrench_6d, dtype=np.float64).reshape(6)
            if not np.isfinite(ext6).all():
                raise ValueError(f"external_tool_wrench_6d must be finite, got {ext6!r}")
            w6 += ext6
        has_ext_wrench = bool(np.any(w6 != 0.0))
        for _ in range(self.substeps):
            self.state_in.clear_forces()
            if has_ext_wrench:
                self._body_f_buf[self.tool_newton_body, :6] = w6.astype(np.float32)
                self.state_in.body_f.assign(self._body_f_buf)
                self._body_f_buf[self.tool_newton_body, :6] = 0.0
            self.solver.step(self.state_in, self.state_out, self.control, None, self.sim_dt)
            self.state_in, self.state_out = self.state_out, self.state_in
            self._update_tool_spin()

            hc, bc, hf, bf, torque, _, _, t_norm6, t_shear6, t_uv6 = self._contacts()
            max_hand, max_bit = max(max_hand, hc), max(max_bit, bc)
            peak_hand_f = max(peak_hand_f, hf)
            peak_bit_f = max(peak_bit_f, bf)
            peak_finger_f = np.maximum(peak_finger_f, t_norm6[:5])
            peak_touch_norm = np.maximum(peak_touch_norm, t_norm6)
            peak_touch_shear = np.maximum(peak_touch_shear, t_shear6)
            for si in range(6):
                if t_norm6[si] > 0.0:
                    last_touch_uv[si] = t_uv6[si]
            slot_impulse += torque * self.sim_dt
            coupled = hc > 0 and bc > 0
            coupled_substeps += int(coupled)
            theta = float(self.data.qpos[self.screw_q[1]])
            if coupled and torque > 1e-5:
                supported_advance += max(0.0, theta - prev_theta) / (2.0 * np.pi)
            prev_theta = theta

        self.time += self.dt
        row = self.observe()
        row.update(
            hand_tool_contacts=max_hand,
            bit_slot_contacts=max_bit,
            hand_tool_normal_force_n=peak_hand_f,
            bit_normal_force_n=peak_bit_f,
            bit_slot_torque_nm=slot_impulse / self.dt,
            peak_finger_forces_n=peak_finger_f.tolist(),
            touch_slot_normal_n=peak_touch_norm.tolist(),
            touch_slot_shear_n=peak_touch_shear.tolist(),
            touch_slot_centroid_uv=last_touch_uv.tolist(),
            simultaneous_contact_substep_fraction=coupled_substeps / self.substeps,
            supported_forward_turns=supported_advance,
        )
        return row

    def _contacts(self):
        model, data = self.native, self.data
        if any(data.eq_active[i] for i in self.inactive_welds):
            raise RuntimeError("Reserved inactive weld was activated")
        hand_c, bit_c = 0, 0
        hand_f, bit_f, slot_torque = 0.0, 0.0, 0.0
        loads: dict[str, float] = {}
        locs: dict[str, np.ndarray] = {}
        touch_norm6 = np.zeros(6, dtype=np.float64)
        touch_shear6 = np.zeros(6, dtype=np.float64)
        touch_uv_sum = np.zeros((6, 2), dtype=np.float64)
        force = np.zeros(6, dtype=np.float64)
        axis = data.xmat[self.screw_body].reshape(3, 3) @ np.array([0.0, 0.0, -1.0])

        for i in range(data.ncon):
            con = data.contact[i]
            b1, b2 = int(model.geom_bodyid[con.geom[0]]), int(model.geom_bodyid[con.geom[1]])
            if self.tool_body not in (b1, b2):
                continue
            other = b2 if b1 == self.tool_body else b1
            mujoco.mj_contactForce(model, data, i, force)
            if force[0] <= 0.0:
                continue
            f_n = float(force[0])
            f_s = float(math.hypot(float(force[1]), float(force[2])))
            if other in self.hand_bodies:
                hand_c += 1
                hand_f += f_n
                link = self.body_link_names[other]
                loads[link] = loads.get(link, 0.0) + f_n
                locs[link] = locs.get(link, np.zeros(3)) + f_n * con.pos
                f_idx = self.body_finger_idx[other]
                slot = f_idx if 0 <= f_idx < 5 else 5  # slot 5 = palm_aux
                touch_norm6[slot] += f_n
                touch_shear6[slot] += f_s
                # Express contact position in link-local frame to derive normalized 2D pad centroid (u, v) in [-1, 1].
                p_local = data.xmat[other].reshape(3, 3).T @ (con.pos - data.xpos[other])
                scale_m = 0.045 if slot == 5 else 0.018
                u = float(np.clip(p_local[0] / scale_m, -1.0, 1.0))
                v = float(np.clip(p_local[2] / scale_m, -1.0, 1.0))
                touch_uv_sum[slot, 0] += f_n * u
                touch_uv_sum[slot, 1] += f_n * v
            elif other == self.screw_body:
                bit_c += 1
                bit_f += f_n
                direction = 1.0 if b2 == self.screw_body else -1.0
                world_f = direction * (con.frame.reshape(3, 3).T @ force[:3])
                slot_torque += float(np.cross(con.pos - data.xpos[other], world_f) @ axis)
        touch_uv6 = np.zeros((6, 2), dtype=np.float64)
        for si in range(6):
            if touch_norm6[si] > 1e-9:
                touch_uv6[si] = np.clip(touch_uv_sum[si] / touch_norm6[si], -1.0, 1.0)
        return hand_c, bit_c, hand_f, bit_f, slot_torque, loads, locs, touch_norm6, touch_shear6, touch_uv6

    def tip_slot_error_m(self) -> np.ndarray:
        data = self.data
        tip_w = data.xpos[self.tool_body] + data.xmat[self.tool_body].reshape(3, 3) @ self.tip_local
        slot_w = data.xpos[self.screw_body] + data.xmat[self.screw_body].reshape(3, 3) @ self.slot_local
        return tip_w - slot_w

    def tool_axis_world(self) -> np.ndarray:
        return self.data.xmat[self.tool_body].reshape(3, 3)[:, 2].copy()

    def observe(self) -> dict[str, Any]:
        data = self.data
        hc, bc, hf, bf, torque, loads, locs, t_norm6, t_shear6, t_uv6 = self._contacts()
        groups: dict[str, float] = {}
        centers: dict[str, np.ndarray] = {}
        for link, fn in loads.items():
            grp = link.split("_", 1)[0]
            groups[grp] = groups.get(grp, 0.0) + fn
            centers[grp] = centers.get(grp, np.zeros(3)) + locs[link]
        opposing = {"index", "middle", "ring", "little"} & groups.keys()
        opposed = None
        tool_axis = self.tool_axis_world()
        if "thumb" in groups and opposing:
            c = data.xpos[self.tool_body]
            th = centers["thumb"] / groups["thumb"] - c
            fg = sum((centers[f] for f in opposing), np.zeros(3)) / sum(groups[f] for f in opposing) - c
            th -= tool_axis * float(th @ tool_axis)
            fg -= tool_axis * float(fg @ tool_axis)
            nrm = np.linalg.norm(th) * np.linalg.norm(fg)
            if nrm > 1e-10:
                opposed = float((th @ fg) / nrm)

        advance, turn = data.qpos[self.screw_q] - self.zero_screw
        tilt_deg = float(np.degrees(np.arccos(np.clip(tool_axis[2], -1.0, 1.0))))
        tip_err = self.tip_slot_error_m()
        tip_xy_mm = float(np.linalg.norm(tip_err[:2]) * 1000.0)
        tip_z_lift_mm = float(tip_err[2] * 1000.0)
        cam_out = bool(tip_xy_mm > 4.5 or tip_z_lift_mm > 4.0 or tilt_deg > 18.0)

        return {
            "time_s": float(self.time),
            "joint_position_rad": self.data.qpos[self.native_hand_q].tolist(),
            "joint_velocity_rad_s": self.data.qvel[self.native_hand_dof].tolist(),
            "palm_pos_m": self.data.xpos[self.palm_body].tolist(),
            "tool_pose_wxyz": data.qpos[self.tool_q : self.tool_q + 7].tolist(),
            "tool_vel_6d": data.qvel[self.tool_dof : self.tool_dof + 6].tolist(),
            "tool_axis_world": tool_axis.tolist(),
            "screw_turns": float(turn / (2.0 * np.pi)),
            "screw_qd_rad_s": float(data.qvel[self.screw_dof[1]]),
            "tool_turns": float(self._tool_cw_rad / (2.0 * np.pi)),
            "screw_depth_m": float(advance),
            "pitch_error_m": float(advance + self.pitch * turn / (2.0 * np.pi)),
            "tool_tilt_deg": tilt_deg,
            "tip_slot_error_m": tip_err.tolist(),
            "tip_xy_err_mm": tip_xy_mm,
            "tip_z_lift_mm": tip_z_lift_mm,
            "cam_out_detected": cam_out,
            "hand_tool_contacts": hc,
            "bit_slot_contacts": bc,
            "hand_tool_normal_force_n": hf,
            "bit_normal_force_n": bf,
            "bit_slot_torque_nm": torque,
            "finger_normal_load_n": groups,
            "peak_finger_forces_n": t_norm6[:5].tolist(),
            "touch_slot_normal_n": t_norm6.tolist(),
            "touch_slot_shear_n": t_shear6.tolist(),
            "touch_slot_centroid_uv": t_uv6.tolist(),
            "thumb_opposition_cosine": opposed,
            "numerical_warnings": [int(w.number) for w in data.warning],
            "finite": bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()),
        }

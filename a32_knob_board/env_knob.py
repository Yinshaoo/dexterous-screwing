"""Native Newton 1.9 SolverMuJoCo environment for A3.2 left hand + 25 mm 6-Lobe Star Knob on Birch Board."""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import newton
import numpy as np

from robot_sim.scenes.screwdriver.grasp import _pad_frames
from robot_sim.scenes.screwdriver.scene import Hand, platform_hand
from robot_sim.scenes.screwdriver.simulation import named_index


ACTIVE_DISTAL_LINKS = (
    "thumb_distal_phalanx_link",
    "index_distal_phalanx_link",
    "middle_distal_phalanx_link",
)
FINGER_PREFIXES = ("thumb", "index", "middle", "ring", "little")


class A32KnobBoardEnv:
    """Native Newton SolverMuJoCo CPU physics core for A3.2 + 25mm 6-lobe star knob on birch board.

    Strict physical contracts enforced at startup and every step:
      - Exact 21 actuators: 20 A3.2 hand joints + 1 bounded axial wrist_z follow joint (ZERO wrist yaw/XY/tilt).
      - Knob screw has NO actuators and NO external forces/torques (`qfrc_applied == 0`, `xfrc_applied == 0`).
      - Zero contact gap (`rigid_gap = 0.0`), native MuJoCo elliptic contacts, hand self-collision enabled.
      - Board & steel insert flange are hand-collidable; per-step board contact force is explicitly audited!
      - Exact per-contact MuJoCo force decomposition into distal belly-pad zone and tightening torque along -Z.
    """

    def __init__(
        self,
        scene_xml: Path,
        initial_q: np.ndarray,
        physics: dict,
        belly_pad_zones: dict[str, dict],
        *,
        hand: Hand | None = None,
    ):
        self.hand = hand or platform_hand()
        self.physics = physics
        self.belly_zones = belly_pad_zones
        self.pitch = float(physics["dimensions_m"]["pitch"])
        self.sim_dt = float(physics["physics_dt"])
        self.substeps = int(physics["control_substeps"])
        self.dt = self.sim_dt * self.substeps
        self.initial_command = np.asarray(initial_q, dtype=np.float64).copy()

        newton.use_coord_layout_targets = True
        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.0
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(str(scene_xml), parse_visuals=False, enable_self_collisions=True, mesh_maxhullvert=64)

        hand_j = [named_index(builder.joint_label, name) for name in self.hand.joints]
        self.q_indices = np.array([builder.joint_q_start[j] for j in hand_j], dtype=int)
        self.dof_indices = np.array([builder.joint_qd_start[j] for j in hand_j], dtype=int)

        kp = float(physics["hand_kp"])
        kd = float(physics["hand_kd"])
        eff = float(physics["hand_effort_limit_nm"])
        self.hand_rate = np.full(20, float(physics["hand_target_rate_rad_s"]), dtype=np.float64)

        for i, (q_i, dof_i) in enumerate(zip(self.q_indices, self.dof_indices, strict=True)):
            builder.joint_q[q_i] = self.initial_command[i]
            builder.joint_target_q[q_i] = self.initial_command[i]
            builder.joint_target_ke[dof_i] = kp
            builder.joint_target_kd[dof_i] = kd
            builder.joint_effort_limit[dof_i] = eff
            builder.joint_armature[dof_i] = 0.002
            builder.joint_target_mode[dof_i] = int(newton.JointTargetMode.POSITION)

        # Bounded 1-DoF axial wrist_z joint (NO wrist yaw!)
        wj = named_index(builder.joint_label, "wrist_z")
        self.wrist_q_index = int(builder.joint_q_start[wj])
        self.wrist_dof_index = int(builder.joint_qd_start[wj])
        self.wrist_z_bounds = tuple(float(v) for v in physics["wrist_z_bounds_m"])
        self.wrist_z_rate = float(physics["wrist_z_follow_rate_m_s"])
        self.wrist_z_tau = float(physics["wrist_z_time_constant_s"])
        builder.joint_q[self.wrist_q_index] = 0.0
        builder.joint_target_q[self.wrist_q_index] = 0.0
        builder.joint_target_ke[self.wrist_dof_index] = float(physics["wrist_z_kp"])
        builder.joint_target_kd[self.wrist_dof_index] = float(physics["wrist_z_kd"])
        builder.joint_effort_limit[self.wrist_dof_index] = float(physics["wrist_z_effort_n"])
        builder.joint_target_mode[self.wrist_dof_index] = int(newton.JointTargetMode.POSITION)

        # Gravity compensation on A3.2 hand & wrist_z support only; knob screw has FULL gravity!
        hand_links = {node.get("name") for node in ET.parse(self.hand.source).getroot().findall("link")}
        gravcomp_bodies = hand_links | {"wrist_z_support"}
        builder.custom_attributes["mujoco:gravcomp"].values = {
            i: 1.0 for i, name in enumerate(builder.body_label)
            if str(name).rsplit("/", 1)[-1] in gravcomp_bodies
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
            update_data_interval=0,
        )
        self.native, self.data = self.solver.mj_model, self.solver.mj_data
        self.initial_state_q = self.state_in.joint_q.numpy().copy()
        self.initial_targets = self.model.joint_target_q.numpy().copy()
        self.pads_local, self.pad_normals_local = _pad_frames(self.hand)
        self._resolve_and_verify()
        self.reset()

    def _resolve_and_verify(self) -> None:
        m = self.native
        self.body_mapping = self.solver.mjc_body_to_newton.numpy()[0]

        def mjc_body(name: str) -> int:
            idx = named_index(self.model.body_label, name)
            hits = np.flatnonzero(self.body_mapping == idx)
            if len(hits) != 1:
                raise ValueError(f"Expected 1 native body for {name}, got {hits}")
            return int(hits[0])

        self.knob_body = mjc_body("knob_screw")
        self.board_body = mjc_body("board_fixture")
        self.base_body = mjc_body(self.hand.base)
        self.finger_body_ids = np.array([mjc_body(n) for n in self.hand.fingers], dtype=int)

        dof_map = self.solver.mjc_jnt_to_newton_dof.numpy()[0]
        driven_dofs = np.r_[self.dof_indices, [self.wrist_dof_index]]
        driven_joints = []
        for d_idx in driven_dofs:
            hits = np.flatnonzero(dof_map == d_idx)
            if len(hits) != 1:
                raise ValueError(f"Lost native joint mapping for dof {d_idx}")
            driven_joints.append(int(hits[0]))
        driven_joints = np.asarray(driven_joints, dtype=int)
        self.native_hand_joints = driven_joints[:20]
        self.native_hand_q = m.jnt_qposadr[self.native_hand_joints]
        self.native_hand_dof = m.jnt_dofadr[self.native_hand_joints]
        self.native_wrist_joint = int(driven_joints[20])
        self.native_wrist_q = int(m.jnt_qposadr[self.native_wrist_joint])
        self.native_wrist_dof = int(m.jnt_dofadr[self.native_wrist_joint])

        allowed = set(driven_joints.tolist())
        if m.nu != 21 or any(int(j) not in allowed for j in m.actuator_trnid[:, 0]):
            raise ValueError(f"Contract violation: expected 21 hand+wrist_z actuators, got nu={m.nu}")
        if np.any(np.abs(m.geom_gap) > 1e-9):
            raise ValueError("Non-zero geom_gap detected; must remain 0.0")

        # Verify helical thread equality
        thread_ids = np.flatnonzero(m.eq_type == mujoco.mjtEq.mjEQ_JOINT)
        if len(thread_ids) != 1:
            raise ValueError(f"Expected 1 helical joint equality, found {len(thread_ids)}")
        tid = int(thread_ids[0])
        self.thread_eq_id = tid
        self.thread_a1 = float(m.eq_data[tid, 1])
        slide_j, hinge_j = int(m.eq_obj1id[tid]), int(m.eq_obj2id[tid])
        self.screw_q = np.array([m.jnt_qposadr[slide_j], m.jnt_qposadr[hinge_j]], dtype=int)
        self.screw_dof = np.array([m.jnt_dofadr[slide_j], m.jnt_dofadr[hinge_j]], dtype=int)
        q_starts = self.model.joint_q_start.numpy()
        screw_j = next(i for i, lbl in enumerate(self.model.joint_label) if "screw_z" in str(lbl))
        self.screw_newton_q0 = int(q_starts[screw_j])  # [q0]=screw_z, [q0+1]=tighten_angle
        m.opt.timestep = float(self.sim_dt)
        m.dof_frictionloss[self.screw_dof[1]] = float(self.physics["thread_friction_nm"])
        m.dof_damping[self.screw_dof[1]] = float(self.physics["thread_damping_nm_s"])
        m.dof_damping[self.screw_dof[0]] = 0.02
        # Apply critically damped positive solref=2*dt with opt.timestep=0.0005 -> 16x stiffer than 0.002 default & unconditionally stable!
        m.eq_solref[tid, :2] = np.asarray(self.physics["equality_solref"], dtype=np.float64)
        m.eq_solimp[tid, :3] = np.array([0.9999, 0.9999, 0.0001], dtype=np.float64)
        mujoco.mj_setConst(m, self.data)
        if not np.isclose(m.eq_data[tid, 1], -self.pitch / (2.0 * math.pi), rtol=1e-6):
            raise ValueError("Helical pitch mismatch")

        for i, kind in enumerate(m.eq_type):
            if i == tid:
                continue
            if kind == mujoco.mjtEq.mjEQ_WELD and not m.eq_active0[i] and not self.data.eq_active[i]:
                continue
            raise ValueError(f"Unexpected active equality {i} (type={kind})")

        self.body_link_names = [
            str(self.model.body_label[self.body_mapping[b]]).rsplit("/", 1)[-1]
            if b < len(self.body_mapping) and self.body_mapping[b] >= 0 else ""
            for b in range(m.nbody)
        ]
        self.body_finger_group = np.full(m.nbody, -1, dtype=int)
        self.body_is_active_distal = np.zeros(m.nbody, dtype=bool)
        for b, lname in enumerate(self.body_link_names):
            for fi, pref in enumerate(FINGER_PREFIXES):
                if lname.startswith(pref):
                    self.body_finger_group[b] = fi
                    break
            else:
                if lname in ("palm_link", self.hand.base):
                    self.body_finger_group[b] = 5
            if lname in ACTIVE_DISTAL_LINKS:
                self.body_is_active_distal[b] = True

        self._belly_xmax = np.full(m.nbody, -1e9, dtype=np.float64)
        self._belly_ymin = np.full(m.nbody, 1e9, dtype=np.float64)
        self._belly_ymax = np.full(m.nbody, -1e9, dtype=np.float64)
        for b, lname in enumerate(self.body_link_names):
            if lname in ACTIVE_DISTAL_LINKS and lname in self.belly_zones:
                z = self.belly_zones[lname]
                self._belly_xmax[b] = float(z["x_max_m"])
                self._belly_ymin[b] = float(z["y_min_m"])
                self._belly_ymax[b] = float(z["y_max_m"])

        self._force_buf = np.zeros(6, dtype=np.float64)
        self._init_base_xmat = None

    def contract_summary(self) -> dict:
        return {
            "nq": int(self.native.nq),
            "nv": int(self.native.nv),
            "nu": int(self.native.nu),
            "hand_actuators": 20,
            "wrist_z_actuators": 1,
            "wrist_has_yaw": False,
            "knob_actuators": 0,
            "max_geom_gap_m": float(np.max(np.abs(self.native.geom_gap))),
            "head_diameter_mm": float(self.physics["dimensions_m"]["head_diameter"] * 1000.0),
            "lobes": int(self.physics["lobes"]),
            "pitch_m": self.pitch,
            "thread_friction_nm": float(self.native.dof_frictionloss[self.screw_dof[1]]),
            "thread_damping_nm_s": float(self.native.dof_damping[self.screw_dof[1]]),
            "hand_kp": float(self.physics["hand_kp"]),
            "hand_kd": float(self.physics["hand_kd"]),
            "hand_effort_limit_nm": float(self.physics["hand_effort_limit_nm"]),
            "hand_target_rate_rad_s": float(self.physics["hand_target_rate_rad_s"]),
            "wrist_z_follow_rate_m_s": self.wrist_z_rate,
            "self_collision": bool(self.physics["self_collision"]),
        }

    def reset(self, *, init_q_override: np.ndarray | None = None, init_yaw_rad: float = 0.0) -> dict:
        self.state_in.clear_forces()
        # 1. Reset Newton/MuJoCo solver FIRST (solver.reset overwrites state_in with model defaults!)
        self.solver.reset(self.state_in)

        # 2. Apply custom initial hand pose and 360-degree knob yaw AFTER solver.reset
        q_state = self.initial_state_q.copy()
        q_cmd = self.initial_command.copy()
        if init_q_override is not None:
            q_cmd = np.clip(np.asarray(init_q_override, dtype=np.float64), self.hand.limits[:, 0], self.hand.limits[:, 1])
            q_state[self.q_indices] = q_cmd
        # Shift helical equality zero-point so screw_z starts at 0.0 for ANY 360-degree initial yaw!
        self.native.eq_data[self.thread_eq_id, 0] = -self.thread_a1 * float(init_yaw_rad)
        q_state[self.screw_newton_q0] = 0.0
        q_state[self.screw_newton_q0 + 1] = float(init_yaw_rad)
        self.state_in.joint_q.assign(q_state)
        self.state_in.joint_qd.zero_()
        newton.eval_fk(self.model, self.state_in.joint_q, self.state_in.joint_qd, self.state_in)
        self.state_out.assign(self.state_in)

        self.targets = self.initial_targets.copy()
        self.targets[self.q_indices] = q_cmd
        self.targets[self.wrist_q_index] = 0.0
        self.command = q_cmd.copy()
        self.wrist_z_command = 0.0
        self.control.joint_target_q.assign(self.targets)

        # 3. Push custom state_in cleanly into native MuJoCo data and verify exact yaw alignment
        self.solver._update_mjc_data(self.data, self.model, self.state_in)
        self.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(self.native, self.data)
        if abs(float(self.data.qpos[self.screw_q[1]]) - float(init_yaw_rad)) > 1e-5:
            raise RuntimeError(
                f"Failed to set init_yaw_rad={init_yaw_rad}: got {float(self.data.qpos[self.screw_q[1]])}"
            )
        self.time = 0.0
        self.zero_theta = float(self.data.qpos[self.screw_q[1]])
        self.zero_z = float(self.data.qpos[self.screw_q[0]])
        self._init_base_xmat = self.data.xmat[self.base_body].reshape(3, 3).copy()
        return self.observe()

    def _contacts_audit(self) -> dict:
        m, d = self.native, self.data
        fbuf = self._force_buf
        knob_pos = d.xpos[self.knob_body]
        finger_force = np.zeros((3, 3), dtype=np.float64)
        finger_normal = np.zeros(3, dtype=np.float64)
        finger_count = np.zeros(3, dtype=int)
        finger_pad = np.zeros(3, dtype=int)
        total_contacts = 0
        pad_contacts = 0
        non_tripod_contacts = 0
        board_contacts = 0
        board_force_n = 0.0
        total_normal = 0.0
        tighten_torque_nm = 0.0

        for idx in range(int(d.ncon)):
            c = d.contact[idx]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if b1 == self.knob_body:
                other, sign = b2, -1.0
            elif b2 == self.knob_body:
                other, sign = b1, 1.0
            else:
                if (b1 == self.board_body and self.body_finger_group[b2] >= 0) or (
                    b2 == self.board_body and self.body_finger_group[b1] >= 0
                ):
                    mujoco.mj_contactForce(m, d, idx, fbuf)
                    board_contacts += 1
                    board_force_n += max(0.0, float(fbuf[0]))
                continue

            grp = int(self.body_finger_group[other])
            if grp < 0:
                continue

            mujoco.mj_contactForce(m, d, idx, fbuf)
            fn = max(0.0, float(fbuf[0]))
            f_world_on_knob = sign * (c.frame.reshape(3, 3).T @ fbuf[:3])
            r = c.pos - knob_pos
            # Tightening axis is world -Z => CW tightening torque = -(r x f)_z
            tau_tighten = -float(r[0] * f_world_on_knob[1] - r[1] * f_world_on_knob[0])

            total_contacts += 1
            total_normal += fn
            tighten_torque_nm += tau_tighten

            is_pad = False
            if self.body_is_active_distal[other]:
                local = (c.pos - d.xpos[other]) @ d.xmat[other].reshape(3, 3)
                if (local[0] <= self._belly_xmax[other]) and (
                    self._belly_ymin[other] <= local[1] <= self._belly_ymax[other]
                ):
                    is_pad = True
            if is_pad:
                pad_contacts += 1

            if grp < 3:
                finger_force[grp] += f_world_on_knob
                finger_normal[grp] += fn
                finger_count[grp] += 1
                finger_pad[grp] += int(is_pad)
            else:
                non_tripod_contacts += 1

        return {
            "hand_knob_contacts": total_contacts,
            "pad_contacts": pad_contacts,
            "non_tripod_contacts": non_tripod_contacts,
            "board_contacts": board_contacts,
            "board_force_n": float(board_force_n),
            "normal_force_n": float(total_normal),
            "tighten_torque_nm": float(tighten_torque_nm),
            "finger_force_world": finger_force,
            "finger_normal_n": finger_normal,
            "finger_count": finger_count,
            "finger_pad": finger_pad,
        }

    def observe(self) -> dict:
        d = self.data
        ca = self._contacts_audit()
        sz, stheta = float(d.qpos[self.screw_q[0]]), float(d.qpos[self.screw_q[1]])
        svz, somega = float(d.qvel[self.screw_dof[0]]), float(d.qvel[self.screw_dof[1]])
        pitch_res = (sz - self.zero_z) + self.pitch * (stheta - self.zero_theta) / (2.0 * math.pi)
        wz = float(d.qpos[self.native_wrist_q])
        wvz = float(d.qvel[self.native_wrist_dof])

        # Knob head center sits at body origin + [0, 0, head_height/2]
        knob_center = d.xpos[self.knob_body] + np.array([0.0, 0.0, float(self.physics["dimensions_m"]["head_height"]) * 0.5])
        R3 = d.xmat[self.finger_body_ids[:3]].reshape(3, 3, 3)
        pad_rel = (d.xpos[self.finger_body_ids[:3]] + np.einsum("nij,nj->ni", R3, self.pads_local[:3])) - knob_center[None, :]

        R_rel = d.xmat[self.base_body].reshape(3, 3) @ self._init_base_xmat.T
        wrist_yaw_deg = float(math.degrees(math.atan2(R_rel[1, 0], R_rel[0, 0])))
        warned = any(int(w.number) > 0 for w in d.warning)
        return {
            "time_s": float(self.time),
            "hand_q": d.qpos[self.native_hand_q].copy(),
            "hand_qd": d.qvel[self.native_hand_dof].copy(),
            "hand_target": self.command.copy(),
            "screw_z_m": sz,
            "screw_theta_rad": stheta,
            "screw_vz_m_s": svz,
            "screw_omega_rad_s": somega,
            "net_turns": float((stheta - self.zero_theta) / (2.0 * math.pi)),
            "advance_m": float(-(sz - self.zero_z)),
            "pitch_residual_m": float(pitch_res),
            "wrist_z_m": wz,
            "wrist_vz_m_s": wvz,
            "wrist_z_target_m": float(self.wrist_z_command),
            "wrist_yaw_deg": wrist_yaw_deg,
            "pad_rel_knob_m": pad_rel,
            "max_qvel": float(np.max(np.abs(d.qvel))),
            "mujoco_warning": bool(warned),
            "all_finite": bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()),
            **ca,
        }

    def step(self, hand_target_20: np.ndarray, *, auto_wrist_follow: bool = True) -> dict:
        desired = np.clip(
            np.asarray(hand_target_20, dtype=np.float64),
            self.hand.limits[:, 0],
            self.hand.limits[:, 1],
        )
        if np.any(self.data.qfrc_applied) or np.any(self.data.xfrc_applied):
            raise RuntimeError("Contract violation: non-zero external qfrc_applied or xfrc_applied")

        if auto_wrist_follow:
            # Track 70% of knob axial descent (bounded to -9 mm) so active fingers keep ergonomic leverage
            # all the way to 12 full turns while maintaining crisp zero-collision clearance above the birch board.
            measured_z = float(self.data.qpos[self.screw_q[0]])
            desired_wz = float(np.clip(0.70 * measured_z, -0.009, self.wrist_z_bounds[1]))
            dz = float(np.clip((desired_wz - self.wrist_z_command) * self.dt / self.wrist_z_tau,
                               -self.wrist_z_rate * self.dt, self.wrist_z_rate * self.dt))
            wz_goal = float(np.clip(self.wrist_z_command + dz, self.wrist_z_bounds[0], self.wrist_z_bounds[1]))
        else:
            wz_goal = self.wrist_z_command

        dq_sub = self.hand_rate * self.sim_dt
        dw_sub = self.wrist_z_rate * self.sim_dt
        for _ in range(self.substeps):
            self.command += np.clip(desired - self.command, -dq_sub, dq_sub)
            self.wrist_z_command += float(np.clip(wz_goal - self.wrist_z_command, -dw_sub, dw_sub))
            self.targets[self.q_indices] = self.command
            self.targets[self.wrist_q_index] = self.wrist_z_command
            self.control.joint_target_q.assign(self.targets)
            self.state_in.clear_forces()
            self.solver.step(self.state_in, self.state_out, self.control, None, self.sim_dt)
            self.state_in, self.state_out = self.state_out, self.state_in
            self.time += self.sim_dt

        if np.any(self.data.qfrc_applied) or np.any(self.data.xfrc_applied):
            raise RuntimeError("Contract violation after step: non-zero qfrc_applied or xfrc_applied")
        return self.observe()

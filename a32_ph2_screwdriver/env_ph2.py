"""Newton SolverMuJoCo CPU environment for the A3.2 hand + free 6DoF PH2 Phillips screwdriver."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import newton
import numpy as np

from robot_sim.scenes.screwdriver.scene import Hand, platform_hand
from robot_sim.scenes.screwdriver.simulation import WRIST_JOINTS, named_index


class A32PH2ScrewdriverEnv:
    """Native Newton SolverMuJoCo environment with free 6DoF PH2 screwdriver and bounded 5D wrist.

    Strictly enforces:
      - Screwdriver is a free 6DoF rigid body (no welds, no actuators).
      - Screw has only its pre-engaged helical slide+hinge equality constraint (no actuators).
      - Only the 20 left-hand joints and optional 5 virtual wrist joints (xyz + pitch/roll; NO yaw) are actuated.
      - Zero contact gap (`rigid_gap = 0.0`) with native MuJoCo elliptic contacts.
    """

    def __init__(
        self,
        scene_xml: Path,
        initial_q: np.ndarray,
        physics: dict,
        *,
        hand: Hand | None = None,
        include_wrist: bool = True,
    ):
        self.hand = hand or platform_hand()
        self.physics = physics
        self.pitch = float(physics["pitch_m"])
        self.sim_dt = float(physics["physics_dt"])
        self.substeps = int(physics["control_substeps"])
        self.dt = self.sim_dt * self.substeps
        self.initial_command = np.asarray(initial_q, dtype=np.float64).copy()
        self.include_wrist = include_wrist

        newton.use_coord_layout_targets = True
        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.0
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(str(scene_xml), parse_visuals=False, enable_self_collisions=True, mesh_maxhullvert=64)

        joints = [named_index(builder.joint_label, name) for name in self.hand.joints]
        self.q_indices = np.array([builder.joint_q_start[j] for j in joints], dtype=int)
        self.dof_indices = np.array([builder.joint_qd_start[j] for j in joints], dtype=int)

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

        self.wrist_q_indices = np.empty(0, dtype=int)
        self.wrist_dof_indices = np.empty(0, dtype=int)
        if include_wrist:
            ws = physics["wrist_spec"]
            wrist_joints = [named_index(builder.joint_label, name) for name in WRIST_JOINTS]
            self.wrist_q_indices = np.array([builder.joint_q_start[j] for j in wrist_joints], dtype=int)
            self.wrist_dof_indices = np.array([builder.joint_qd_start[j] for j in wrist_joints], dtype=int)
            self.wrist_limits = np.asarray(ws["bounds"], dtype=np.float64)
            self.wrist_rates = np.asarray(ws["rates"], dtype=np.float64)
            for i, dof_i in enumerate(self.wrist_dof_indices):
                builder.joint_target_ke[dof_i] = float(ws["kp"][i])
                builder.joint_target_kd[dof_i] = float(ws["kd"][i])
                builder.joint_effort_limit[dof_i] = float(ws["effort"][i])
                builder.joint_target_mode[dof_i] = int(newton.JointTargetMode.POSITION)

        # Gravity compensation on the A3.2 hand links only (matching platform A3.2 convention; screwdriver has FULL gravity!)
        hand_links = {node.get("name") for node in ET.parse(self.hand.source).getroot().findall("link")}
        wrist_links = {f"{w}_support" for w in WRIST_JOINTS}
        gravcomp_bodies = hand_links | (wrist_links if include_wrist else set())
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
        self._resolve_and_verify(scene_xml)
        self.reset()

    def _resolve_and_verify(self, scene_xml: Path) -> None:
        model = self.native
        self.body_mapping = self.solver.mjc_body_to_newton.numpy()[0]

        def mjc_body(name: str) -> int:
            idx = named_index(self.model.body_label, name)
            hits = np.flatnonzero(self.body_mapping == idx)
            if len(hits) != 1:
                raise ValueError(f"Expected one native body for {name}, got {hits}")
            return int(hits[0])

        self.tool_body = mjc_body("screwdriver")
        self.tool_newton_body = int(self.body_mapping[self.tool_body])
        self._body_f_buf = np.zeros((self.model.body_count, 6), dtype=np.float32)
        self.screw_body = mjc_body("screw")

        # Verify free 6DoF screwdriver
        owned = np.flatnonzero(model.jnt_bodyid == self.tool_body)
        if len(owned) != 1 or model.jnt_type[owned[0]] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Screwdriver must be a free 6DoF rigid body")
        self.tool_q = int(model.jnt_qposadr[owned[0]])
        self.tool_dof = int(model.jnt_dofadr[owned[0]])

        # Verify driven joints match hand + optional 5D wrist exactly
        dof_map = self.solver.mjc_jnt_to_newton_dof.numpy()[0]
        driven_dofs = np.r_[self.dof_indices, self.wrist_dof_indices]
        driven_joints = []
        for d_idx in driven_dofs:
            hits = np.flatnonzero(dof_map == d_idx)
            if len(hits) != 1:
                raise ValueError(f"Lost native joint mapping for dof {d_idx}")
            driven_joints.append(int(hits[0]))
        driven_joints = np.asarray(driven_joints, dtype=int)
        self.native_hand_joints = driven_joints[:20]
        self.native_hand_q = model.jnt_qposadr[self.native_hand_joints]
        self.native_hand_dof = model.jnt_dofadr[self.native_hand_joints]
        self.native_wrist_joints = driven_joints[20:]
        self.native_wrist_q = model.jnt_qposadr[self.native_wrist_joints]

        allowed = set(driven_joints.tolist())
        if model.nu != len(allowed):
            raise ValueError(f"Expected {len(allowed)} actuators, found {model.nu}")
        if any(int(j) not in allowed for j in model.actuator_trnid[:, 0]):
            raise ValueError("Tool or screw must NEVER have an actuator")
        if np.any(np.abs(model.geom_gap) > 1e-9):
            raise ValueError("Non-zero geom_gap detected; must remain 0.0")

        # Verify screw helical constraint & NO active welds touching tool/screw/fingers
        thread_ids = np.flatnonzero(model.eq_type == mujoco.mjtEq.mjEQ_JOINT)
        if len(thread_ids) != 1:
            raise ValueError(f"Expected 1 helical joint equality, found {len(thread_ids)}")
        tid = int(thread_ids[0])
        slide_j, hinge_j = int(model.eq_obj1id[tid]), int(model.eq_obj2id[tid])
        self.screw_q = np.array([model.jnt_qposadr[slide_j], model.jnt_qposadr[hinge_j]], dtype=int)
        self.screw_dof = np.array([model.jnt_dofadr[slide_j], model.jnt_dofadr[hinge_j]], dtype=int)
        # Ensure MuJoCo native frictionloss & damping match thread physics
        model.dof_frictionloss[self.screw_dof[1]] = float(self.physics["thread_friction_nm"])
        model.dof_damping[self.screw_dof[1]] = float(self.physics["thread_damping_nm_s"])
        model.dof_damping[self.screw_dof[0]] = 0.005
        # Recompute constants if needed
        self.screw_frictionloss_actual = float(model.dof_frictionloss[self.screw_dof[1]])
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

        # Hand body set & finger distal body ids
        base_id = mjc_body(self.hand.base)
        self.hand_bodies = set()
        for b in range(1, model.nbody):
            cur = b
            while cur > 0:
                if cur == base_id:
                    self.hand_bodies.add(b)
                    break
                cur = int(model.body_parentid[cur])
        self.finger_body_ids = [mjc_body(name) for name in self.hand.fingers]
        # Precompute link names indexed by native body id (zero physics change, removes per-substep string ops)
        self.body_link_names = [
            str(self.model.body_label[self.body_mapping[b]]).rsplit("/", 1)[-1]
            if b < len(self.body_mapping) and self.body_mapping[b] >= 0 else ""
            for b in range(model.nbody)
        ]

        # Tip & slot site local coords from scene XML
        world = ET.parse(scene_xml).getroot().find("worldbody")
        self.tip_local = np.fromstring(world.find("body[@name='screwdriver']/site[@name='blade_tip']").get("pos"), sep=" ")
        self.slot_local = np.fromstring(world.find("body[@name='screw']/site[@name='screw_slot']").get("pos"), sep=" ")

    def contract_summary(self) -> dict:
        return {
            "nq": int(self.native.nq),
            "nv": int(self.native.nv),
            "nu": int(self.native.nu),
            "hand_actuators": 20,
            "wrist_actuators": int(len(self.native_wrist_joints)),
            "wrist_has_yaw": False,
            "tool_free_6dof": True,
            "active_welds": 0,
            "inactive_solver_welds": int(len(self.inactive_welds)),
            "max_geom_gap_m": float(np.max(np.abs(self.native.geom_gap))),
            "hand_effort_limit_nm": float(self.physics["hand_effort_limit_nm"]),
            "hand_kp": float(self.physics["hand_kp"]),
            "hand_kd": float(self.physics["hand_kd"]),
            "hand_target_rate_rad_s": float(self.physics["hand_target_rate_rad_s"]),
            "tool_mass_kg": float(self.physics["tool_mass_kg"]),
            "pitch_m": self.pitch,
            "screw_frictionloss_nm": self.screw_frictionloss_actual,
        }

    def reset(self) -> dict:
        self.state_in.clear_forces()
        self.state_in.joint_q.assign(self.initial_state_q)
        self.state_in.joint_qd.zero_()
        newton.eval_fk(self.model, self.state_in.joint_q, self.state_in.joint_qd, self.state_in)
        self.state_out.assign(self.state_in)
        self.targets = self.initial_targets.copy()
        self.command = self.initial_command.copy()
        self.wrist_command = np.zeros(len(self.wrist_q_indices), dtype=np.float64)
        self.control.joint_target_q.assign(self.targets)
        self.solver.reset(self.state_in)
        self.time = 0.0
        self.zero_screw = self.data.qpos[self.screw_q].copy()
        # Track unwrapped clockwise tool spin around world -Z
        self._prev_tool_yaw = self._tool_yaw_rad()
        self._tool_cw_rad = 0.0
        return self.observe()

    def _tool_yaw_rad(self) -> float:
        R = self.data.xmat[self.tool_body].reshape(3, 3)
        # Angle of tool local +X projected onto world XY plane
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def _update_tool_spin(self) -> None:
        yaw = self._tool_yaw_rad()
        dyaw = ((yaw - self._prev_tool_yaw + np.pi) % (2.0 * np.pi)) - np.pi
        # Clockwise viewed from +Z is negative dyaw around +Z
        self._tool_cw_rad += -dyaw
        self._prev_tool_yaw = yaw

    def step(
        self,
        positions: np.ndarray | None = None,
        *,
        wrist: np.ndarray | None = None,
        mechanism_test_torque_nm: float = 0.0,
        external_tool_xy_force_n: tuple[float, float] = (0.0, 0.0),
    ) -> dict:
        if positions is not None:
            positions = np.asarray(positions, dtype=np.float64)
            if (
                positions.shape != (20,)
                or not np.all(np.isfinite(positions))
                or np.any(positions < self.hand.limits[:, 0] - 1e-9)
                or np.any(positions > self.hand.limits[:, 1] + 1e-9)
            ):
                raise ValueError("Expected 20 finite, in-range left hand targets")
            positions = np.clip(positions, self.hand.limits[:, 0], self.hand.limits[:, 1])
            delta = self.hand_rate * self.dt
            self.command += np.clip(positions - self.command, -delta, delta)
        self.targets[self.q_indices] = self.command

        if wrist is not None:
            if not self.include_wrist or wrist.shape != (5,) or not np.all(np.isfinite(wrist)):
                raise ValueError("Expected 5 finite virtual wrist targets")
            bounded = np.clip(wrist, -self.wrist_limits, self.wrist_limits)
            w_delta = self.wrist_rates * self.dt
            self.wrist_command += np.clip(bounded - self.wrist_command, -w_delta, w_delta)
            self.targets[self.wrist_q_indices] = self.wrist_command
        self.control.joint_target_q.assign(self.targets)

        max_hand, max_bit = 0, 0
        peak_hand_f, peak_bit_f = 0.0, 0.0
        slot_impulse = 0.0
        coupled_substeps = 0
        supported_advance = 0.0
        prev_theta = float(self.data.qpos[self.screw_q[1]])

        fx_ext, fy_ext = float(external_tool_xy_force_n[0]), float(external_tool_xy_force_n[1])
        has_ext_xy = (fx_ext != 0.0) or (fy_ext != 0.0)
        for _ in range(self.substeps):
            self.state_in.clear_forces()
            if has_ext_xy:
                # Pure world-frame XY lateral push disturbance at tool body CoM (ZERO Z torque!)
                self._body_f_buf[self.tool_newton_body, 0] = fx_ext
                self._body_f_buf[self.tool_newton_body, 1] = fy_ext
                self.state_in.body_f.assign(self._body_f_buf)
                self._body_f_buf[self.tool_newton_body, 0] = 0.0
                self._body_f_buf[self.tool_newton_body, 1] = 0.0
            if mechanism_test_torque_nm != 0.0:
                # Labeled MECHANISM_TEST_ONLY: apply clockwise torque (-Z) to free screwdriver
                self._body_f_buf[self.tool_newton_body, 5] = -float(mechanism_test_torque_nm)
                self.state_in.body_f.assign(self._body_f_buf)
                self._body_f_buf[self.tool_newton_body, 5] = 0.0
            self.solver.step(self.state_in, self.state_out, self.control, None, self.sim_dt)
            self.state_in, self.state_out = self.state_out, self.state_in
            self._update_tool_spin()

            hc, bc, hf, bf, torque, _, _ = self._contacts()
            max_hand, max_bit = max(max_hand, hc), max(max_bit, bc)
            peak_hand_f = max(peak_hand_f, hf)
            peak_bit_f = max(peak_bit_f, bf)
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
        force = np.zeros(6)
        # Screw tightening axis is world -Z (matching screw_theta hinge axis)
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
            if other in self.hand_bodies:
                hand_c += 1
                hand_f += float(force[0])
                link = self.body_link_names[other]
                loads[link] = loads.get(link, 0.0) + float(force[0])
                locs[link] = locs.get(link, np.zeros(3)) + float(force[0]) * con.pos
            elif other == self.screw_body:
                bit_c += 1
                bit_f += float(force[0])
                direction = 1.0 if b2 == self.screw_body else -1.0
                world_f = direction * (con.frame.reshape(3, 3).T @ force[:3])
                slot_torque += float(np.cross(con.pos - data.xpos[other], world_f) @ axis)
        return hand_c, bit_c, hand_f, bit_f, slot_torque, loads, locs

    def tip_slot_error_m(self) -> np.ndarray:
        data = self.data
        tip_w = data.xpos[self.tool_body] + data.xmat[self.tool_body].reshape(3, 3) @ self.tip_local
        slot_w = data.xpos[self.screw_body] + data.xmat[self.screw_body].reshape(3, 3) @ self.slot_local
        return tip_w - slot_w

    def tool_axis_world(self) -> np.ndarray:
        # In ph2_detailed, screwdriver long axis is local +Z
        return self.data.xmat[self.tool_body].reshape(3, 3)[:, 2].copy()

    def observe(self) -> dict:
        data = self.data
        hc, bc, hf, bf, torque, loads, locs = self._contacts()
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
        return {
            "time_s": float(self.time),
            "joint_position_rad": self.state_in.joint_q.numpy()[self.q_indices].tolist(),
            "joint_velocity_rad_s": self.state_in.joint_qd.numpy()[self.dof_indices].tolist(),
            "wrist_position": data.qpos[self.native_wrist_q].tolist() if self.include_wrist else [],
            "tool_pose_wxyz": data.qpos[self.tool_q:self.tool_q + 7].tolist(),
            "screw_turns": float(turn / (2.0 * np.pi)),
            "tool_turns": float(self._tool_cw_rad / (2.0 * np.pi)),
            "screw_depth_m": float(advance),
            "pitch_error_m": float(advance + self.pitch * turn / (2.0 * np.pi)),
            "tool_tilt_deg": tilt_deg,
            "tip_slot_error_m": tip_err.tolist(),
            "hand_tool_contacts": hc,
            "bit_slot_contacts": bc,
            "hand_tool_normal_force_n": hf,
            "bit_normal_force_n": bf,
            "bit_slot_torque_nm": torque,
            "finger_normal_load_n": groups,
            "thumb_opposition_cosine": opposed,
            "numerical_warnings": [int(w.number) for w in data.warning],
            "finite": bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()),
        }

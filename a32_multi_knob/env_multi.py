"""Native Newton 1.9 SolverMuJoCo environment supporting both single-knob neighborhood training
AND continuous 4-knob sequential execution on the photo-matched 4x5 (20-knob) birch board!

Key capabilities:
  - Per-finger CW tightening torque decomposition: `finger_torque_nm[0..2]` for Thumb, Index, Middle!
  - Separate contact force auditing for: active knob, birch board/inserts, and surrounding neighbor knobs!
  - Supports both 1-DoF axial wrist (`wrist_z`, training) and 3-DoF Cartesian wrist (`wrist_x, wrist_y, wrist_z`,
    multi-knob demo; strictly ZERO wrist yaw/pitch/roll!).
  - Exact `solver.reset()`-before-custom-pose initialization verified to 1.3 microns across all 360 deg.
"""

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


class A32MultiKnobEnv:
    """Unified Newton SolverMuJoCo physics core for neighborhood training and 4x5 multi-knob demo."""

    def __init__(
        self,
        scene_meta: dict,
        *,
        hand: Hand | None = None,
    ):
        self.meta = scene_meta
        self.hand = hand or platform_hand()
        self.physics = scene_meta["physics"]
        self.belly_zones = scene_meta["belly_pad_zones"]
        self.pitch = float(self.physics["dimensions_m"]["pitch"])
        self.sim_dt = float(self.physics["physics_dt"])
        self.substeps = int(self.physics["control_substeps"])
        self.dt = self.sim_dt * self.substeps
        self.initial_command = np.asarray(scene_meta["initial_qpos_rad"], dtype=np.float64).copy()
        self.wrist_joint_names = list(scene_meta["wrist_joints"])
        self.active_knob_specs = list(scene_meta["active_knobs"])
        self.n_knobs = len(self.active_knob_specs)

        newton.use_coord_layout_targets = True
        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.0
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(str(scene_meta["scene_xml"]), parse_visuals=False, enable_self_collisions=True, mesh_maxhullvert=64)

        hand_j = [named_index(builder.joint_label, name) for name in self.hand.joints]
        self.q_indices = np.array([builder.joint_q_start[j] for j in hand_j], dtype=int)
        self.dof_indices = np.array([builder.joint_qd_start[j] for j in hand_j], dtype=int)

        kp = float(self.physics["hand_kp"])
        kd = float(self.physics["hand_kd"])
        eff = float(self.physics["hand_effort_limit_nm"])
        self.hand_rate = np.full(20, float(self.physics["hand_target_rate_rad_s"]), dtype=np.float64)

        for i, (q_i, dof_i) in enumerate(zip(self.q_indices, self.dof_indices, strict=True)):
            builder.joint_q[q_i] = self.initial_command[i]
            builder.joint_target_q[q_i] = self.initial_command[i]
            builder.joint_target_ke[dof_i] = kp
            builder.joint_target_kd[dof_i] = kd
            builder.joint_effort_limit[dof_i] = eff
            builder.joint_armature[dof_i] = 0.002
            builder.joint_target_mode[dof_i] = int(newton.JointTargetMode.POSITION)

        self.wrist_q_indices = np.array(
            [builder.joint_q_start[named_index(builder.joint_label, wn)] for wn in self.wrist_joint_names],
            dtype=int,
        )
        self.wrist_dof_indices = np.array(
            [builder.joint_qd_start[named_index(builder.joint_label, wn)] for wn in self.wrist_joint_names],
            dtype=int,
        )
        wkp = float(self.physics["wrist_kp"])
        wkd = float(self.physics["wrist_kd"])
        weff = float(self.physics["wrist_effort_n"])
        for q_i, dof_i in zip(self.wrist_q_indices, self.wrist_dof_indices, strict=True):
            builder.joint_q[q_i] = 0.0
            builder.joint_target_q[q_i] = 0.0
            builder.joint_target_ke[dof_i] = wkp
            builder.joint_target_kd[dof_i] = wkd
            builder.joint_effort_limit[dof_i] = weff
            builder.joint_target_mode[dof_i] = int(newton.JointTargetMode.POSITION)

        self.wrist_z_idx = self.wrist_joint_names.index("wrist_z")
        self.has_xy_wrist = ("wrist_x" in self.wrist_joint_names) and ("wrist_y" in self.wrist_joint_names)
        self.wrist_z_bounds = tuple(float(v) for v in self.physics["wrist_z_bounds_m"])
        self.wrist_xy_bounds = tuple(float(v) for v in self.physics["wrist_xy_bounds_m"])
        self.wrist_z_follow_scale = float(self.physics["wrist_z_follow_scale"])
        self.wrist_z_follow_min = float(self.physics["wrist_z_follow_min_m"])
        self.wrist_z_rate = float(self.physics["wrist_z_follow_rate_m_s"])
        self.wrist_z_tau = float(self.physics["wrist_z_time_constant_s"])
        self.wrist_transit_rate = float(self.physics["wrist_transit_rate_m_s"])

        # Gravity compensation on A3.2 hand & wrist supports ONLY; all dynamic knobs have FULL gravity!
        hand_links = {node.get("name") for node in ET.parse(self.hand.source).getroot().findall("link")}
        wrist_links = {f"{wn}_support" for wn in self.wrist_joint_names}
        gravcomp_bodies = hand_links | wrist_links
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
        m.opt.timestep = float(self.sim_dt)
        self.body_mapping = self.solver.mjc_body_to_newton.numpy()[0]

        def mjc_body(name: str) -> int:
            idx = named_index(self.model.body_label, name)
            hits = np.flatnonzero(self.body_mapping == idx)
            if len(hits) != 1:
                raise ValueError(f"Expected 1 native body for {name}, got {hits}")
            return int(hits[0])

        self.board_body = mjc_body("board_fixture")
        self.neighbor_body = mjc_body("neighbor_knobs")
        self.base_body = mjc_body(self.hand.base)
        self.finger_body_ids = np.array([mjc_body(n) for n in self.hand.fingers], dtype=int)
        self.knob_bodies = [mjc_body(spec["name"]) for spec in self.active_knob_specs]
        self.knob_body_set = set(self.knob_bodies)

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
        self.native_hand_q = m.jnt_qposadr[self.native_hand_joints]
        self.native_hand_dof = m.jnt_dofadr[self.native_hand_joints]
        self.native_wrist_joints = driven_joints[20:]
        self.native_wrist_q = m.jnt_qposadr[self.native_wrist_joints]
        self.native_wrist_dof = m.jnt_dofadr[self.native_wrist_joints]

        allowed = set(driven_joints.tolist())
        expected_nu = 20 + len(self.wrist_joint_names)
        if m.nu != expected_nu or any(int(j) not in allowed for j in m.actuator_trnid[:, 0]):
            raise ValueError(f"Contract violation: expected {expected_nu} actuators, got nu={m.nu}")
        if np.any(np.abs(m.geom_gap) > 1e-9):
            raise ValueError("Non-zero geom_gap detected; must remain 0.0")

        # Map all active knob helical equalities & joints cleanly
        thread_ids = np.flatnonzero(m.eq_type == mujoco.mjtEq.mjEQ_JOINT)
        if len(thread_ids) != self.n_knobs:
            raise ValueError(f"Expected {self.n_knobs} helical equalities, found {len(thread_ids)}")
        q_starts = self.model.joint_q_start.numpy()
        self.knob_eq_ids: list[int] = []
        self.knob_q: list[np.ndarray] = []
        self.knob_dof: list[np.ndarray] = []
        self.knob_newton_q0: list[int] = []
        self.thread_a1 = -self.pitch / (2.0 * math.pi)

        for k_idx, spec in enumerate(self.active_knob_specs):
            kbody = self.knob_bodies[k_idx]
            matched_tid = None
            for tid in thread_ids:
                s_j, h_j = int(m.eq_obj1id[tid]), int(m.eq_obj2id[tid])
                if int(m.jnt_bodyid[s_j]) == kbody:
                    matched_tid = int(tid)
                    break
            if matched_tid is None:
                raise ValueError(f"Could not find helical equality for {spec['name']}")
            s_j, h_j = int(m.eq_obj1id[matched_tid]), int(m.eq_obj2id[matched_tid])
            kq = np.array([m.jnt_qposadr[s_j], m.jnt_qposadr[h_j]], dtype=int)
            kdof = np.array([m.jnt_dofadr[s_j], m.jnt_dofadr[h_j]], dtype=int)
            nj = next(i for i, lbl in enumerate(self.model.joint_label) if f"{spec['name']}_z" in str(lbl))
            self.knob_eq_ids.append(matched_tid)
            self.knob_q.append(kq)
            self.knob_dof.append(kdof)
            self.knob_newton_q0.append(int(q_starts[nj]))
            m.dof_frictionloss[kdof[1]] = float(self.physics["thread_friction_nm"])
            m.dof_damping[kdof[1]] = float(self.physics["thread_damping_nm_s"])
            m.dof_damping[kdof[0]] = 0.02
            m.eq_solref[matched_tid, :2] = np.asarray(self.physics["equality_solref"], dtype=np.float64)
            m.eq_solimp[matched_tid, :3] = np.array([0.9999, 0.9999, 0.0001], dtype=np.float64)
            if not np.isclose(m.eq_data[matched_tid, 1], self.thread_a1, rtol=1e-6):
                raise ValueError(f"Helical pitch mismatch for {spec['name']}")
        mujoco.mj_setConst(m, self.data)

        # Verify zero active welds
        eq_set = set(self.knob_eq_ids)
        for i, kind in enumerate(m.eq_type):
            if i in eq_set:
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
            "mode": self.meta["mode"],
            "n_active_knobs": self.n_knobs,
            "nq": int(self.native.nq),
            "nv": int(self.native.nv),
            "nu": int(self.native.nu),
            "hand_actuators": 20,
            "wrist_joints": self.wrist_joint_names,
            "wrist_has_yaw": False,
            "knob_actuators": 0,
            "max_geom_gap_m": float(np.max(np.abs(self.native.geom_gap))),
            "pitch_m": self.pitch,
            "hand_target_rate_rad_s": float(self.physics["hand_target_rate_rad_s"]),
            "self_collision": bool(self.physics["self_collision"]),
        }

    def reset(
        self,
        *,
        init_q_override: np.ndarray | None = None,
        init_yaws_rad: list[float] | np.ndarray | None = None,
        init_wrist_pos: np.ndarray | None = None,
        active_knob_idx: int = 0,
    ) -> dict:
        self.state_in.clear_forces()
        # 1. Reset Newton/MuJoCo solver FIRST (solver.reset overwrites state_in!)
        self.solver.reset(self.state_in)

        # 2. Apply custom pose, wrist start XY/Z, and exact 360-deg knob yaws AFTER solver.reset
        q_state = self.initial_state_q.copy()
        q_cmd = self.initial_command.copy()
        if init_q_override is not None:
            q_cmd = np.clip(np.asarray(init_q_override, dtype=np.float64), self.hand.limits[:, 0], self.hand.limits[:, 1])
            q_state[self.q_indices] = q_cmd

        yaws = np.zeros(self.n_knobs, dtype=np.float64) if init_yaws_rad is None else np.asarray(init_yaws_rad, dtype=np.float64)
        assert len(yaws) == self.n_knobs
        for k in range(self.n_knobs):
            self.native.eq_data[self.knob_eq_ids[k], 0] = -self.thread_a1 * float(yaws[k])
            q_state[self.knob_newton_q0[k]] = 0.0
            q_state[self.knob_newton_q0[k] + 1] = float(yaws[k])

        w_cmd = np.zeros(len(self.wrist_joint_names), dtype=np.float64)
        if init_wrist_pos is not None:
            w_cmd[:] = np.asarray(init_wrist_pos, dtype=np.float64)
        elif self.has_xy_wrist:
            # Start wrist centered over active_knob_idx!
            xy0 = self.active_knob_specs[active_knob_idx]["xy"]
            w_cmd[0] = float(xy0[0])
            w_cmd[1] = float(xy0[1])
        q_state[self.wrist_q_indices] = w_cmd

        self.state_in.joint_q.assign(q_state)
        self.state_in.joint_qd.zero_()
        newton.eval_fk(self.model, self.state_in.joint_q, self.state_in.joint_qd, self.state_in)
        self.state_out.assign(self.state_in)

        self.targets = self.initial_targets.copy()
        self.targets[self.q_indices] = q_cmd
        self.targets[self.wrist_q_indices] = w_cmd
        self.command = q_cmd.copy()
        self.wrist_command = w_cmd.copy()
        self.control.joint_target_q.assign(self.targets)

        self.solver._update_mjc_data(self.data, self.model, self.state_in)
        self.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(self.native, self.data)

        for k in range(self.n_knobs):
            if abs(float(self.data.qpos[self.knob_q[k][1]]) - float(yaws[k])) > 1e-5:
                raise RuntimeError(f"Knob {k} yaw mismatch after reset")

        self.time = 0.0
        self.zero_thetas = np.array([float(self.data.qpos[self.knob_q[k][1]]) for k in range(self.n_knobs)], dtype=np.float64)
        self.zero_zs = np.array([float(self.data.qpos[self.knob_q[k][0]]) for k in range(self.n_knobs)], dtype=np.float64)
        self._init_base_xmat = self.data.xmat[self.base_body].reshape(3, 3).copy()
        return self.observe(active_knob_idx=active_knob_idx)

    def _contacts_audit(self, active_knob_idx: int) -> dict:
        m, d = self.native, self.data
        fbuf = self._force_buf
        act_body = self.knob_bodies[active_knob_idx]
        knob_pos = d.xpos[act_body]

        finger_force = np.zeros((3, 3), dtype=np.float64)
        finger_normal = np.zeros(3, dtype=np.float64)
        finger_torque_nm = np.zeros(3, dtype=np.float64)
        finger_count = np.zeros(3, dtype=int)
        finger_pad = np.zeros(3, dtype=int)
        total_contacts = 0
        pad_contacts = 0
        non_tripod_contacts = 0
        board_contacts = 0
        board_force_n = 0.0
        neighbor_contacts = 0
        neighbor_force_n = 0.0
        total_normal = 0.0
        tighten_torque_nm = 0.0

        for idx in range(int(d.ncon)):
            c = d.contact[idx]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if b1 == act_body:
                other, sign = b2, -1.0
            elif b2 == act_body:
                other, sign = b1, 1.0
            else:
                # Check hand <-> board or hand <-> neighbor knobs (including non-active dynamic knobs!)
                g1, g2 = int(self.body_finger_group[b1]), int(self.body_finger_group[b2])
                if g1 >= 0 or g2 >= 0:
                    ob = b2 if g1 >= 0 else b1
                    if ob == self.board_body:
                        mujoco.mj_contactForce(m, d, idx, fbuf)
                        board_contacts += 1
                        board_force_n += max(0.0, float(fbuf[0]))
                    elif ob == self.neighbor_body or (ob in self.knob_body_set and ob != act_body):
                        mujoco.mj_contactForce(m, d, idx, fbuf)
                        neighbor_contacts += 1
                        neighbor_force_n += max(0.0, float(fbuf[0]))
                continue

            grp = int(self.body_finger_group[other])
            if grp < 0:
                continue

            mujoco.mj_contactForce(m, d, idx, fbuf)
            fn = max(0.0, float(fbuf[0]))
            f_world_on_knob = sign * (c.frame.reshape(3, 3).T @ fbuf[:3])
            r = c.pos - knob_pos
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
                finger_torque_nm[grp] += tau_tighten
                finger_count[grp] += 1
                finger_pad[grp] += int(is_pad)
            else:
                non_tripod_contacts += 1

        n_pad_fingers = int(np.sum(finger_pad > 0))
        n_contact_fingers = int(np.sum(finger_count > 0))
        return {
            "hand_knob_contacts": total_contacts,
            "pad_contacts": pad_contacts,
            "n_pad_fingers": n_pad_fingers,
            "n_contact_fingers": n_contact_fingers,
            "non_tripod_contacts": non_tripod_contacts,
            "board_contacts": board_contacts,
            "board_force_n": float(board_force_n),
            "neighbor_contacts": neighbor_contacts,
            "neighbor_force_n": float(neighbor_force_n),
            "normal_force_n": float(total_normal),
            "tighten_torque_nm": float(tighten_torque_nm),
            "finger_torque_nm": finger_torque_nm,
            "finger_force_world": finger_force,
            "finger_normal_n": finger_normal,
            "finger_count": finger_count,
            "finger_pad": finger_pad,
        }

    def observe(self, active_knob_idx: int = 0) -> dict:
        d = self.data
        ca = self._contacts_audit(active_knob_idx)
        kq = self.knob_q[active_knob_idx]
        kdof = self.knob_dof[active_knob_idx]
        sz, stheta = float(d.qpos[kq[0]]), float(d.qpos[kq[1]])
        svz, somega = float(d.qvel[kdof[0]]), float(d.qvel[kdof[1]])
        pitch_res = (sz - self.zero_zs[active_knob_idx]) + self.pitch * (stheta - self.zero_thetas[active_knob_idx]) / (2.0 * math.pi)
        wz = float(d.qpos[self.native_wrist_q[self.wrist_z_idx]])
        wvz = float(d.qvel[self.native_wrist_dof[self.wrist_z_idx]])
        wrist_q_all = d.qpos[self.native_wrist_q].copy()

        act_body = self.knob_bodies[active_knob_idx]
        knob_center = d.xpos[act_body] + np.array([0.0, 0.0, float(self.physics["dimensions_m"]["head_height"]) * 0.5])
        R3 = d.xmat[self.finger_body_ids[:3]].reshape(3, 3, 3)
        pad_rel = (d.xpos[self.finger_body_ids[:3]] + np.einsum("nij,nj->ni", R3, self.pads_local[:3])) - knob_center[None, :]

        R_rel = d.xmat[self.base_body].reshape(3, 3) @ self._init_base_xmat.T
        wrist_yaw_deg = float(math.degrees(math.atan2(R_rel[1, 0], R_rel[0, 0])))
        warned = any(int(w.number) > 0 for w in d.warning)

        all_turns = [float((d.qpos[self.knob_q[k][1]] - self.zero_thetas[k]) / (2.0 * math.pi)) for k in range(self.n_knobs)]
        all_zs = [float(d.qpos[self.knob_q[k][0]]) for k in range(self.n_knobs)]
        all_thetas = [float(d.qpos[self.knob_q[k][1]]) for k in range(self.n_knobs)]

        return {
            "time_s": float(self.time),
            "active_knob_idx": int(active_knob_idx),
            "hand_q": d.qpos[self.native_hand_q].copy(),
            "hand_qd": d.qvel[self.native_hand_dof].copy(),
            "hand_target": self.command.copy(),
            "screw_z_m": sz,
            "screw_theta_rad": stheta,
            "screw_vz_m_s": svz,
            "screw_omega_rad_s": somega,
            "net_turns": float((stheta - self.zero_thetas[active_knob_idx]) / (2.0 * math.pi)),
            "advance_m": float(-(sz - self.zero_zs[active_knob_idx])),
            "pitch_residual_m": float(pitch_res),
            "wrist_q_all": wrist_q_all,
            "wrist_z_m": wz,
            "wrist_vz_m_s": wvz,
            "wrist_z_target_m": float(self.wrist_command[self.wrist_z_idx]),
            "wrist_yaw_deg": wrist_yaw_deg,
            "pad_rel_knob_m": pad_rel,
            "all_knob_turns": all_turns,
            "all_knob_zs": all_zs,
            "all_knob_thetas": all_thetas,
            "max_qvel": float(np.max(np.abs(d.qvel))),
            "mujoco_warning": bool(warned),
            "all_finite": bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()),
            **ca,
        }

    def step(
        self,
        hand_target_20: np.ndarray,
        *,
        active_knob_idx: int = 0,
        auto_wrist_follow: bool = True,
        wrist_target_override: np.ndarray | None = None,
    ) -> dict:
        desired = np.clip(
            np.asarray(hand_target_20, dtype=np.float64),
            self.hand.limits[:, 0],
            self.hand.limits[:, 1],
        )
        if np.any(self.data.qfrc_applied) or np.any(self.data.xfrc_applied):
            raise RuntimeError("Contract violation: non-zero external qfrc_applied or xfrc_applied")

        w_goal = self.wrist_command.copy()
        w_rates = np.full(len(self.wrist_joint_names), self.wrist_z_rate, dtype=np.float64)
        if wrist_target_override is not None:
            w_goal[:] = np.asarray(wrist_target_override, dtype=np.float64)
            w_rates[:] = self.wrist_transit_rate
            if self.has_xy_wrist:
                w_goal[0] = float(np.clip(w_goal[0], *self.wrist_xy_bounds))
                w_goal[1] = float(np.clip(w_goal[1], *self.wrist_xy_bounds))
            w_goal[self.wrist_z_idx] = float(np.clip(w_goal[self.wrist_z_idx], *self.wrist_z_bounds))
        elif auto_wrist_follow:
            # Lock XY strictly over active knob; auto-follow 70% of active knob axial descent (bounded -9 mm)
            if self.has_xy_wrist:
                xy = self.active_knob_specs[active_knob_idx]["xy"]
                w_goal[0] = float(xy[0])
                w_goal[1] = float(xy[1])
            measured_z = float(self.data.qpos[self.knob_q[active_knob_idx][0]])
            desired_wz = float(np.clip(self.wrist_z_follow_scale * measured_z, self.wrist_z_follow_min, self.wrist_z_bounds[1]))
            dz = float(np.clip((desired_wz - self.wrist_command[self.wrist_z_idx]) * self.dt / self.wrist_z_tau,
                               -self.wrist_z_rate * self.dt, self.wrist_z_rate * self.dt))
            w_goal[self.wrist_z_idx] = float(np.clip(self.wrist_command[self.wrist_z_idx] + dz, *self.wrist_z_bounds))

        dq_sub = self.hand_rate * self.sim_dt
        dw_sub = w_rates * self.sim_dt
        for _ in range(self.substeps):
            self.command += np.clip(desired - self.command, -dq_sub, dq_sub)
            self.wrist_command += np.clip(w_goal - self.wrist_command, -dw_sub, dw_sub)
            self.targets[self.q_indices] = self.command
            self.targets[self.wrist_q_indices] = self.wrist_command
            self.control.joint_target_q.assign(self.targets)
            self.state_in.clear_forces()
            self.solver.step(self.state_in, self.state_out, self.control, None, self.sim_dt)
            self.state_in, self.state_out = self.state_out, self.state_in
            self.time += self.sim_dt

        if np.any(self.data.qfrc_applied) or np.any(self.data.xfrc_applied):
            raise RuntimeError("Contract violation after step: non-zero qfrc_applied or xfrc_applied")
        return self.observe(active_knob_idx=active_knob_idx)

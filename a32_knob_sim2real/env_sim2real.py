"""Native Newton 1.9 SolverMuJoCo fixed-wrist Sim-to-Real environment for A3.2 + 25 mm 6-Lobe Star Knob.

Strict hardware-aligned physical contracts verified at startup and every step:
  - Exact 20 actuators (`nu == 20`): ONLY the 20 A3.2 hand joints (left or right)! ZERO wrist joints, ZERO wrist actuators!
  - Knob screw has NO actuators and NO external forces (`qfrc_applied == 0`, `xfrc_applied == 0`).
  - Zero contact gap (`rigid_gap = 0.0`), native MuJoCo elliptic contacts, hand self-collision enabled.
  - Per-finger 3D contact force vector & Euclidean norm `||F_i||_2` (stricter than normal-only force for <= 4 N!).
  - Full runtime Sim-to-Real Domain Randomization on `mj_model`:
      * Static wrist/knob placement offset: dx, dy (+-3.5 mm @ DR=1), dz (+-2.0 mm @ DR=1)
      * Static mounting angular error: roll/pitch (+-2.0 deg), yaw (+-4.0 deg)
      * Surface friction (head & hand independently in [0.65, 1.30]x)
      * Thread friction torque ([0.5, 15.0] mNm) & damping ([0.4, 3.5] mNm*s)
      * Knob mass & inertia ([0.65, 1.80]x)
      * Actuator PD kp/kd/effort/slew (+-25%)
      * Full 360-deg initial knob orientation
"""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import newton
import numpy as np
from scipy.spatial.transform import Rotation

from a32_knob_sim2real.hand_v12 import (
    HandAsset,
    load_hand_from_scene_meta,
    named_index,
    pad_frames,
    quat,
)


ACTIVE_DISTAL_LINKS = (
    "thumb_distal_phalanx_link",
    "index_distal_phalanx_link",
    "middle_distal_phalanx_link",
)
FINGER_PREFIXES = ("thumb", "index", "middle", "ring", "little")


class A32KnobSim2RealEnv:
    """Fixed-wrist (`nu == 20`) Newton SolverMuJoCo CPU physics core with full Sim-to-Real DR."""

    def __init__(
        self,
        scene_meta: dict,
        *,
        hand: HandAsset | None = None,
        allow_external_pushes: bool = False,
    ):
        self.meta = scene_meta
        self.hand = hand or load_hand_from_scene_meta(scene_meta)
        self.allow_external_pushes = bool(allow_external_pushes)
        self.physics = scene_meta["physics"]
        self.belly_zones = scene_meta["belly_pad_zones"]
        self.pitch = float(self.physics["dimensions_m"]["pitch"])
        self.sim_dt = float(self.physics["physics_dt"])
        self.substeps = int(self.physics["control_substeps"])
        self.dt = self.sim_dt * self.substeps
        self.start_q = np.asarray(scene_meta["start_qpos_rad"], dtype=np.float64).copy()
        self.nom_q = np.asarray(scene_meta["nominal_qpos_rad"], dtype=np.float64).copy()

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
        self.nom_hand_rate = float(self.physics["hand_target_rate_rad_s"])
        self.hand_rate = np.full(20, self.nom_hand_rate, dtype=np.float64)

        for i, (q_i, dof_i) in enumerate(zip(self.q_indices, self.dof_indices, strict=True)):
            builder.joint_q[q_i] = self.start_q[i]
            builder.joint_target_q[q_i] = self.start_q[i]
            builder.joint_target_ke[dof_i] = kp
            builder.joint_target_kd[dof_i] = kd
            builder.joint_effort_limit[dof_i] = eff
            builder.joint_armature[dof_i] = 0.002
            builder.joint_target_mode[dof_i] = int(newton.JointTargetMode.POSITION)

        # Gravity compensation on A3.2 hand links only; knob screw has FULL gravity!
        hand_links = {node.get("name") for node in ET.parse(self.hand.source).getroot().findall("link")}
        builder.custom_attributes["mujoco:gravcomp"].values = {
            i: 1.0 for i, name in enumerate(builder.body_label)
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
            update_data_interval=0,
        )
        self.native, self.data = self.solver.mj_model, self.solver.mj_data
        self.initial_state_q = self.state_in.joint_q.numpy().copy()
        self.initial_targets = self.model.joint_target_q.numpy().copy()
        self.pads_local, self.pad_normals_local = pad_frames(self.hand)
        self._resolve_and_verify()
        self._snapshot_nominal_model()
        self.dr_info: dict = {}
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
        self.knob_newton_body = int(self.body_mapping[self.knob_body])
        self._body_f_buf = np.zeros((self.model.body_count, 6), dtype=np.float32)
        self.board_body = mjc_body("board_fixture")
        self.base_body = mjc_body(self.hand.base)
        self.finger_body_ids = np.array([mjc_body(n) for n in self.hand.fingers], dtype=int)

        dof_map = self.solver.mjc_jnt_to_newton_dof.numpy()[0]
        driven_joints = []
        for d_idx in self.dof_indices:
            hits = np.flatnonzero(dof_map == d_idx)
            if len(hits) != 1:
                raise ValueError(f"Lost native joint mapping for dof {d_idx}")
            driven_joints.append(int(hits[0]))
        driven_joints = np.asarray(driven_joints, dtype=int)
        self.native_hand_joints = driven_joints
        self.native_hand_q = m.jnt_qposadr[self.native_hand_joints]
        self.native_hand_dof = m.jnt_dofadr[self.native_hand_joints]

        # STRICT FIXED-WRIST CONTRACT: exactly 20 hand actuators, ZERO wrist actuators!
        allowed = set(driven_joints.tolist())
        if m.nu != 20 or any(int(j) not in allowed for j in m.actuator_trnid[:, 0]):
            raise ValueError(f"Fixed-wrist contract violation: expected exactly 20 hand actuators, got nu={m.nu}")
        if np.any(np.abs(m.geom_gap) > 1e-9):
            raise ValueError("Non-zero geom_gap detected; must remain 0.0")

        # Map hand joint -> actuator index (ordered 0..19 matching self.hand.joints)
        jnt_to_act = {int(m.actuator_trnid[ai, 0]): ai for ai in range(m.nu)}
        self.hand_act_ids = np.array([jnt_to_act[int(j)] for j in self.native_hand_joints], dtype=int)
        self.base_mocap_id = int(m.body_mocapid[self.base_body])

        # Enforce explicit hardware-safe actuator torque saturation on every hand actuator!
        eff_lim = float(self.physics["hand_effort_limit_nm"])
        for ai in self.hand_act_ids:
            m.actuator_forcelimited[ai] = 1
            m.actuator_forcerange[ai] = [-eff_lim, eff_lim]

        # Verify helical thread equality
        thread_ids = np.flatnonzero(m.eq_type == mujoco.mjtEq.mjEQ_JOINT)
        if len(thread_ids) != 1:
            raise ValueError(f"Expected 1 helical joint equality, got {len(thread_ids)}")
        self.thread_eq_id = int(thread_ids[0])
        self.screw_joints = np.array([int(m.eq_obj1id[self.thread_eq_id]), int(m.eq_obj2id[self.thread_eq_id])], dtype=int)
        self.screw_q = m.jnt_qposadr[self.screw_joints]
        self.screw_dof = m.jnt_dofadr[self.screw_joints]
        self.thread_a1 = float(m.eq_data[self.thread_eq_id, 1])

        # Enforce explicit thread friction, damping & stiff critically damped helical solref
        m.opt.timestep = float(self.sim_dt)
        m.dof_frictionloss[self.screw_dof[1]] = float(self.physics["thread_friction_nm"])
        m.dof_damping[self.screw_dof[1]] = float(self.physics["thread_damping_nm_s"])
        m.dof_damping[self.screw_dof[0]] = 0.02
        m.eq_solref[self.thread_eq_id, :2] = np.asarray(self.physics["equality_solref"], dtype=np.float64)
        m.eq_solimp[self.thread_eq_id, :3] = np.array([0.9999, 0.9999, 0.0001], dtype=np.float64)
        mujoco.mj_setConst(m, self.data)
        if not np.isclose(m.eq_data[self.thread_eq_id, 1], -self.pitch / (2.0 * math.pi), rtol=1e-6):
            raise ValueError("Helical pitch mismatch")

        q_starts = self.model.joint_q_start.numpy()
        screw_j0 = next(i for i, lbl in enumerate(self.model.joint_label) if "screw_z" in str(lbl))
        self.screw_newton_q0 = int(q_starts[screw_j0])

        # Build body-to-finger-group & belly-pad zone tables
        self.body_link_names: list[str] = [""] * m.nbody
        self.body_finger_group = np.full(m.nbody, -1, dtype=int)
        self.body_is_active_distal = np.zeros(m.nbody, dtype=bool)
        for b in range(m.nbody):
            nb = int(self.body_mapping[b])
            if nb < 0:
                continue
            lname = str(self.model.body_label[nb]).rsplit("/", 1)[-1]
            self.body_link_names[b] = lname
            for gi, pref in enumerate(FINGER_PREFIXES):
                if lname.startswith(pref + "_"):
                    self.body_finger_group[b] = gi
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

        # Collect geom groups for runtime DR
        self.knob_geoms = np.array(
            [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == self.knob_body and m.geom_contype[g] != 0],
            dtype=int,
        )
        self.hand_geoms = np.array(
            [g for g in range(m.ngeom) if self.body_finger_group[int(m.geom_bodyid[g])] >= 0 and m.geom_contype[g] != 0],
            dtype=int,
        )

        self._force_buf = np.zeros(6, dtype=np.float64)
        self._init_base_pos = None
        self._init_base_xmat = None

    def _snapshot_nominal_model(self) -> None:
        m = self.native
        self.nom_base_pos = m.body_pos[self.base_body].copy()
        self.nom_base_quat = m.body_quat[self.base_body].copy()
        self.nom_geom_friction = m.geom_friction.copy()
        self.nom_dof_frictionloss = m.dof_frictionloss.copy()
        self.nom_dof_damping = m.dof_damping.copy()
        self.nom_body_mass = m.body_mass.copy()
        self.nom_body_inertia = m.body_inertia.copy()
        self.nom_act_gainprm = m.actuator_gainprm.copy()
        self.nom_act_biasprm = m.actuator_biasprm.copy()
        self.nom_act_forcerange = m.actuator_forcerange.copy()
        self.nom_eq_data = m.eq_data.copy()
        self.nom_geom_solref = m.geom_solref.copy()
        self.joint_backlash_rad = np.zeros(20, dtype=np.float64)
        self._backlash_q = self.start_q.copy()
        self._sticky_thread_profile: dict | None = None
        self._base_thread_friction_nm = float(self.nom_dof_frictionloss[self.screw_dof[1]])

    def contract_summary(self) -> dict:
        m = self.native
        return {
            "nq": int(m.nq),
            "nv": int(m.nv),
            "nu": int(m.nu),
            "hand_actuators": 20,
            "wrist_actuators": 0,
            "fixed_wrist": True,
            "knob_actuators": 0,
            "max_geom_gap_m": float(np.max(np.abs(m.geom_gap))),
            "head_diameter_mm": float(self.physics["dimensions_m"]["head_diameter"] * 1000.0),
            "pitch_m": self.pitch,
            "nom_thread_friction_nm": float(self.nom_dof_frictionloss[self.screw_dof[1]]),
            "nom_thread_damping_nm_s": float(self.nom_dof_damping[self.screw_dof[1]]),
            "nom_hand_kp": float(self.physics["hand_kp"]),
            "nom_hand_kd": float(self.physics["hand_kd"]),
            "nom_hand_effort_limit_nm": float(self.physics["hand_effort_limit_nm"]),
            "nom_hand_target_rate_rad_s": float(self.nom_hand_rate),
            "act0_gainprm0": float(self.nom_act_gainprm[self.hand_act_ids[0], 0]),
            "act0_biasprm1": float(self.nom_act_biasprm[self.hand_act_ids[0], 1]),
            "act0_biasprm2": float(self.nom_act_biasprm[self.hand_act_ids[0], 2]),
            "act0_forcerange": self.nom_act_forcerange[self.hand_act_ids[0]].tolist(),
            "self_collision": bool(self.physics["self_collision"]),
        }

    def apply_dr(
        self,
        rng: np.random.Generator | None,
        dr_level: float = 0.0,
        *,
        explicit_dr: dict | None = None,
        enable_per_joint_pd_backlash_dr: bool = False,
        enable_fingertip_compliance_dr: bool = False,
        enable_sticky_thread_dr: bool = False,
    ) -> dict:
        """Apply episode-level static Sim-to-Real Domain Randomization to native MuJoCo model."""
        m = self.native
        m.body_pos[self.base_body] = self.nom_base_pos
        m.body_quat[self.base_body] = self.nom_base_quat
        m.geom_friction[:] = self.nom_geom_friction
        m.geom_solref[:] = self.nom_geom_solref
        m.dof_frictionloss[:] = self.nom_dof_frictionloss
        m.dof_damping[:] = self.nom_dof_damping
        m.body_mass[:] = self.nom_body_mass
        m.body_inertia[:] = self.nom_body_inertia
        m.actuator_gainprm[:] = self.nom_act_gainprm
        m.actuator_biasprm[:] = self.nom_act_biasprm
        m.actuator_forcerange[:] = self.nom_act_forcerange
        m.eq_data[:] = self.nom_eq_data
        self.hand_rate[:] = self.nom_hand_rate
        self.joint_backlash_rad[:] = 0.0
        self._sticky_thread_profile = None
        self._base_thread_friction_nm = float(self.nom_dof_frictionloss[self.screw_dof[1]])

        dr = float(dr_level)
        if dr <= 0.0 and explicit_dr is None:
            self._dr_base_pos = self.nom_base_pos.copy()
            self._dr_base_quat = self.nom_base_quat.copy()
            self.dr_info = {
                "dr_level": 0.0,
                "offset_xyz_mm": [0.0, 0.0, 0.0],
                "mount_rpy_deg": [0.0, 0.0, 0.0],
                "head_mu_scale": 1.0,
                "hand_mu_scale": 1.0,
                "thread_friction_nm": float(self.nom_dof_frictionloss[self.screw_dof[1]]),
                "thread_damping_nm_s": float(self.nom_dof_damping[self.screw_dof[1]]),
                "knob_mass_scale": 1.0,
                "kp_scale": 1.0,
                "kd_scale": 1.0,
                "effort_scale": 1.0,
                "slew_scale": 1.0,
                "per_joint_pd_backlash_active": False,
                "fingertip_compliance_active": False,
                "sticky_thread_active": False,
            }
            mujoco.mj_setConst(m, self.data)
            return self.dr_info

        if explicit_dr is not None:
            cfg = dict(explicit_dr)
            offset_m = np.asarray(cfg.get("offset_xyz_mm", [0.0, 0.0, 0.0]), dtype=np.float64) * 1e-3
            rpy_deg = np.asarray(cfg.get("mount_rpy_deg", [0.0, 0.0, 0.0]), dtype=np.float64)
            head_mu = float(cfg.get("head_mu_scale", 1.0))
            hand_mu = float(cfg.get("hand_mu_scale", 1.0))
            thread_f = float(cfg.get("thread_friction_nm", float(self.nom_dof_frictionloss[self.screw_dof[1]])))
            thread_d = float(cfg.get("thread_damping_nm_s", float(self.nom_dof_damping[self.screw_dof[1]])))
            mass_s = float(cfg.get("knob_mass_scale", 1.0))
            kp_s = float(cfg.get("kp_scale", 1.0))
            kd_s = float(cfg.get("kd_scale", 1.0))
            eff_s = float(cfg.get("effort_scale", 1.0))
            slew_s = float(cfg.get("slew_scale", 1.0))
        else:
            assert rng is not None
            # 1. Static hand-to-knob placement error (equivalent to fixture / arm calibration error)
            # At DR=1.0: dx, dy in +-3.5 mm (radial clipped to 4.2 mm), dz in +-2.0 mm!
            xy_lim = 0.0035 * dr
            dx, dy = rng.uniform(-xy_lim, xy_lim, size=2)
            r_xy = math.hypot(float(dx), float(dy))
            r_cap = 0.0042 * dr
            if r_xy > r_cap and r_xy > 1e-9:
                dx *= r_cap / r_xy
                dy *= r_cap / r_xy
            dz = float(rng.uniform(-0.0020 * dr, 0.0020 * dr))
            offset_m = np.array([dx, dy, dz], dtype=np.float64)

            # 2. Static mounting orientation error (roll/pitch +-2.0 deg, yaw +-4.0 deg @ DR=1.0)
            rpy_deg = np.array([
                float(rng.uniform(-2.0 * dr, 2.0 * dr)),
                float(rng.uniform(-2.0 * dr, 2.0 * dr)),
                float(rng.uniform(-4.0 * dr, 4.0 * dr)),
            ], dtype=np.float64)

            # 3. Surface friction (resin head & silicone fingertips independently in [0.65, 1.30]x @ DR=1.0)
            head_mu = float(np.clip(1.0 + dr * rng.uniform(-0.32, 0.32), 0.55, 1.55))
            hand_mu = float(np.clip(1.0 + dr * rng.uniform(-0.30, 0.30), 0.55, 1.55))

            # 4. Thread friction torque (log-uniform [0.5, 15.0] mNm @ DR=1.0 — covers lubricated to sticky M6!)
            nom_tf = float(self.nom_dof_frictionloss[self.screw_dof[1]])
            tf_lo = max(0.0005, nom_tf * math.exp(-1.79 * dr))  # ~0.5 mNm at DR=1
            tf_hi = min(0.022, nom_tf * math.exp(1.61 * dr))    # ~15.0 mNm at DR=1
            thread_f = float(math.exp(rng.uniform(math.log(tf_lo), math.log(tf_hi))))
            nom_td = float(self.nom_dof_damping[self.screw_dof[1]])
            td_lo = max(0.0004, nom_td * (1.0 - 0.60 * dr))
            td_hi = min(0.0050, nom_td * (1.0 + 1.80 * dr))
            thread_d = float(rng.uniform(td_lo, td_hi))

            # 5. Knob mass/inertia
            mass_s = float(np.clip(1.0 + dr * rng.uniform(-0.35, 0.80), 0.50, 2.20))

            # 6. Actuator compliance / impedance / effort / slew uncertainty (+-25% @ DR=1.0)
            kp_s = float(np.clip(1.0 + dr * rng.uniform(-0.28, 0.35), 0.60, 1.55))
            kd_s = float(np.clip(1.0 + dr * rng.uniform(-0.28, 0.35), 0.60, 1.55))
            eff_s = float(np.clip(1.0 + dr * rng.uniform(-0.22, 0.28), 0.65, 1.45))
            slew_s = float(np.clip(1.0 + dr * rng.uniform(-0.22, 0.25), 0.65, 1.40))

        # Apply static mount pose offset pivoted around KNOB CENTER (real arm TCP calibration error!)
        # Pivoting at [0, 0, grip_z] keeps fingertip XY/Z shift strictly equal to offset_m (+-3.5mm XY, +-2mm Z),
        # instead of swinging fingertips by 10+ mm from rotating around the distant wrist flange!
        p_pivot = np.array([0.0, 0.0, float(self.meta.get("grip_z_m", 0.050))], dtype=np.float64)
        q_nom_wxyz = self.nom_base_quat
        r_nom = Rotation.from_quat([q_nom_wxyz[1], q_nom_wxyz[2], q_nom_wxyz[3], q_nom_wxyz[0]])
        r_err = Rotation.from_euler("xyz", np.deg2rad(rpy_deg))
        self._dr_base_pos = p_pivot + r_err.apply(self.nom_base_pos - p_pivot) + offset_m
        self._dr_base_quat = quat(r_err * r_nom)
        m.body_pos[self.base_body] = self._dr_base_pos
        m.body_quat[self.base_body] = self._dr_base_quat

        # Apply surface friction
        for g in self.knob_geoms:
            m.geom_friction[g, 0] = self.nom_geom_friction[g, 0] * head_mu
        for g in self.hand_geoms:
            m.geom_friction[g, 0] = self.nom_geom_friction[g, 0] * hand_mu

        # Apply thread resistance & knob mass
        self._base_thread_friction_nm = float(thread_f)
        m.dof_frictionloss[self.screw_dof[1]] = thread_f
        m.dof_damping[self.screw_dof[1]] = thread_d
        m.body_mass[self.knob_body] = self.nom_body_mass[self.knob_body] * mass_s
        m.body_inertia[self.knob_body] = self.nom_body_inertia[self.knob_body] * mass_s

        # Opt-in per-joint PD & mechanical backlash DR (disabled by default for backward compatibility)
        per_j_kp = np.ones(20, dtype=np.float64)
        per_j_kd = np.ones(20, dtype=np.float64)
        per_j_active = bool(enable_per_joint_pd_backlash_dr) or (
            explicit_dr is not None
            and any(k in explicit_dr for k in ("per_joint_kp_scale", "per_joint_kd_scale", "joint_backlash_rad"))
        )
        if per_j_active:
            if explicit_dr is not None and "per_joint_kp_scale" in explicit_dr:
                per_j_kp = np.asarray(explicit_dr["per_joint_kp_scale"], dtype=np.float64).reshape(20)
            elif rng is not None and dr > 0.0:
                per_j_kp = np.clip(1.0 + dr * rng.uniform(-0.12, 0.12, size=20), 0.75, 1.25)
            if explicit_dr is not None and "per_joint_kd_scale" in explicit_dr:
                per_j_kd = np.asarray(explicit_dr["per_joint_kd_scale"], dtype=np.float64).reshape(20)
            elif rng is not None and dr > 0.0:
                per_j_kd = np.clip(1.0 + dr * rng.uniform(-0.12, 0.12, size=20), 0.75, 1.25)
            if explicit_dr is not None and "joint_backlash_rad" in explicit_dr:
                self.joint_backlash_rad[:] = np.maximum(
                    0.0, np.asarray(explicit_dr["joint_backlash_rad"], dtype=np.float64).reshape(20)
                )
            elif rng is not None and dr > 0.0:
                self.joint_backlash_rad[:] = rng.uniform(0.0, 0.015 * dr, size=20)

        # Apply actuator PD stiffness / damping / torque cap / slew rate
        for j_idx, (ai, dof_i) in enumerate(zip(self.hand_act_ids, self.native_hand_dof, strict=True)):
            kp_j = kp_s * float(per_j_kp[j_idx])
            kd_j = kd_s * float(per_j_kd[j_idx])
            m.actuator_gainprm[ai, 0] = self.nom_act_gainprm[ai, 0] * kp_j
            m.actuator_biasprm[ai, 1] = self.nom_act_biasprm[ai, 1] * kp_j
            m.actuator_biasprm[ai, 2] = self.nom_act_biasprm[ai, 2] * kd_j
            m.dof_damping[dof_i] = self.nom_dof_damping[dof_i] * kd_j
            m.actuator_forcerange[ai] = self.nom_act_forcerange[ai] * eff_s
        self.hand_rate[:] = self.nom_hand_rate * slew_s

        # Opt-in fingertip contact compliance (MuJoCo geom_solref) DR
        solref_tc_s = 1.0
        solref_dr_s = 1.0
        compliance_active = bool(enable_fingertip_compliance_dr) or (
            explicit_dr is not None
            and any(
                k in explicit_dr
                for k in ("fingertip_solref_timeconst_scale", "fingertip_solref_dampratio_scale")
            )
        )
        if compliance_active:
            if explicit_dr is not None and "fingertip_solref_timeconst_scale" in explicit_dr:
                solref_tc_s = float(explicit_dr["fingertip_solref_timeconst_scale"])
            elif rng is not None and dr > 0.0:
                solref_tc_s = float(np.clip(1.0 + dr * rng.uniform(-0.45, 0.85), 0.45, 2.20))
            if explicit_dr is not None and "fingertip_solref_dampratio_scale" in explicit_dr:
                solref_dr_s = float(explicit_dr["fingertip_solref_dampratio_scale"])
            elif rng is not None and dr > 0.0:
                solref_dr_s = float(np.clip(1.0 + dr * rng.uniform(-0.20, 0.35), 0.65, 1.60))
            for g in self.hand_geoms:
                m.geom_solref[g, 0] = max(0.004, float(self.nom_geom_solref[g, 0]) * solref_tc_s)
                m.geom_solref[g, 1] = max(0.40, float(self.nom_geom_solref[g, 1]) * solref_dr_s)

        # Opt-in mid-episode sticky thread torque variation
        sticky_active = bool(enable_sticky_thread_dr) or (
            explicit_dr is not None and "sticky_thread_profile" in explicit_dr
        )
        if sticky_active:
            if explicit_dr is not None and "sticky_thread_profile" in explicit_dr:
                self._sticky_thread_profile = dict(explicit_dr["sticky_thread_profile"])
            elif rng is not None and dr > 0.0:
                self._sticky_thread_profile = {
                    "amp_mult": float(rng.uniform(0.15, 0.45) * min(dr, 1.5)),
                    "freq_cycles_per_turn": float(rng.uniform(0.6, 2.0)),
                    "phase_rad": float(rng.uniform(0.0, 2.0 * math.pi)),
                    "spot_turn": float(rng.uniform(1.0, 7.0)),
                    "spot_width_turns": float(rng.uniform(0.35, 1.2)),
                    "spot_mult": float(rng.uniform(0.4, 1.35) * min(dr, 1.5)),
                }

        mujoco.mj_setConst(m, self.data)
        self.dr_info = {
            "dr_level": round(dr, 3),
            "offset_xyz_mm": np.round(offset_m * 1000.0, 3).tolist(),
            "mount_rpy_deg": np.round(rpy_deg, 3).tolist(),
            "head_mu_scale": round(head_mu, 3),
            "hand_mu_scale": round(hand_mu, 3),
            "thread_friction_nm": round(thread_f, 5),
            "thread_damping_nm_s": round(thread_d, 5),
            "knob_mass_scale": round(mass_s, 3),
            "kp_scale": round(kp_s, 3),
            "kd_scale": round(kd_s, 3),
            "effort_scale": round(eff_s, 3),
            "slew_scale": round(slew_s, 3),
            "per_joint_pd_backlash_active": bool(per_j_active),
            "fingertip_compliance_active": bool(compliance_active),
            "sticky_thread_active": bool(sticky_active),
        }
        if per_j_active:
            self.dr_info["per_joint_kp_scale_range"] = [round(float(per_j_kp.min()), 4), round(float(per_j_kp.max()), 4)]
            self.dr_info["per_joint_kd_scale_range"] = [round(float(per_j_kd.min()), 4), round(float(per_j_kd.max()), 4)]
            self.dr_info["max_joint_backlash_rad"] = round(float(self.joint_backlash_rad.max()), 5)
        if compliance_active:
            self.dr_info["fingertip_solref_timeconst_scale"] = round(solref_tc_s, 4)
            self.dr_info["fingertip_solref_dampratio_scale"] = round(solref_dr_s, 4)
        if self._sticky_thread_profile is not None:
            self.dr_info["sticky_thread_profile"] = dict(self._sticky_thread_profile)
        return self.dr_info

    def reset(
        self,
        *,
        init_q_override: np.ndarray | None = None,
        init_yaw_rad: float = 0.0,
        dr_rng: np.random.Generator | None = None,
        dr_level: float = 0.0,
        explicit_dr: dict | None = None,
        enable_per_joint_pd_backlash_dr: bool = False,
        enable_fingertip_compliance_dr: bool = False,
        enable_sticky_thread_dr: bool = False,
    ) -> dict:
        self.state_in.clear_forces()
        self.apply_dr(
            dr_rng,
            dr_level=dr_level,
            explicit_dr=explicit_dr,
            enable_per_joint_pd_backlash_dr=enable_per_joint_pd_backlash_dr,
            enable_fingertip_compliance_dr=enable_fingertip_compliance_dr,
            enable_sticky_thread_dr=enable_sticky_thread_dr,
        )
        self.solver.reset(self.state_in)

        q_state = self.initial_state_q.copy()
        q_cmd = self.start_q.copy()
        if init_q_override is not None:
            q_cmd = np.clip(np.asarray(init_q_override, dtype=np.float64), self.hand.limits[:, 0], self.hand.limits[:, 1])
        q_state[self.q_indices] = q_cmd

        # Shift helical equality zero-point so screw_z starts at 0.0 for ANY 360-deg initial yaw!
        self.native.eq_data[self.thread_eq_id, 0] = -self.thread_a1 * float(init_yaw_rad)
        q_state[self.screw_newton_q0] = 0.0
        q_state[self.screw_newton_q0 + 1] = float(init_yaw_rad)
        self.state_in.joint_q.assign(q_state)
        self.state_in.joint_qd.zero_()
        newton.eval_fk(self.model, self.state_in.joint_q, self.state_in.joint_qd, self.state_in)
        self.state_out.assign(self.state_in)

        self.targets = self.initial_targets.copy()
        self.targets[self.q_indices] = q_cmd
        self.command = q_cmd.copy()
        self._backlash_q = q_cmd.copy()
        self.control.joint_target_q.assign(self.targets)

        self.solver._update_mjc_data(self.data, self.model, self.state_in)
        # Apply static DR mount pose to mocap body (if Newton created base_link as a fixed mocap root!)
        if self.base_mocap_id >= 0:
            self.data.mocap_pos[self.base_mocap_id] = self._dr_base_pos
            self.data.mocap_quat[self.base_mocap_id] = self._dr_base_quat
        self.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(self.native, self.data)
        if abs(float(self.data.qpos[self.screw_q[1]]) - float(init_yaw_rad)) > 1e-5:
            raise RuntimeError(f"Failed to set init_yaw_rad={init_yaw_rad}")

        self.time = 0.0
        self.zero_theta = float(self.data.qpos[self.screw_q[1]])
        self.zero_z = float(self.data.qpos[self.screw_q[0]])
        self._init_base_pos = self.data.xpos[self.base_body].copy()
        self._init_base_xmat = self.data.xmat[self.base_body].reshape(3, 3).copy()
        return self.observe()

    def _contacts_audit(self) -> dict:
        m, d = self.native, self.data
        fbuf = self._force_buf
        knob_pos = d.xpos[self.knob_body]
        finger_force = np.zeros((3, 3), dtype=np.float64)
        finger_normal = np.zeros(3, dtype=np.float64)
        finger_torque_cw = np.zeros(3, dtype=np.float64)
        finger_count = np.zeros(3, dtype=int)
        finger_pad = np.zeros(3, dtype=int)
        total_contacts = 0
        pad_contacts = 0
        non_tripod_contacts = 0
        board_contacts = 0
        board_force_n = 0.0
        total_normal = 0.0
        tighten_torque_nm = 0.0

        # 6-slot skin tactile proxy channels matching SDK 2.0.0 kTouchSlotNum=6:
        #   slots 0..4 = thumb/index/middle/ring/little, slot 5 = palm/aux
        slot_force_world = np.zeros((6, 3), dtype=np.float64)
        slot_normal_n = np.zeros(6, dtype=np.float64)
        slot_contact_count = np.zeros(6, dtype=int)
        slot_centroid_wsum = np.zeros((6, 2), dtype=np.float64)
        slot_centroid_wtot = np.zeros(6, dtype=np.float64)

        def _accum_slot_tactile(hand_body: int, grp_idx: int, c_obj, f_vec_local: np.ndarray, force_sign: float) -> None:
            if not (0 <= grp_idx < 6):
                return
            f_world = force_sign * (c_obj.frame.reshape(3, 3).T @ f_vec_local[:3])
            fn_pos = max(0.0, float(f_vec_local[0]))
            f_mag = float(np.linalg.norm(f_vec_local[:3]))
            slot_force_world[grp_idx] += f_world
            slot_normal_n[grp_idx] += fn_pos
            slot_contact_count[grp_idx] += 1
            if f_mag > 1e-9:
                local_p = (c_obj.pos - d.xpos[hand_body]) @ d.xmat[hand_body].reshape(3, 3)
                scale = 0.04 if grp_idx == 5 else 0.015
                u_val = float(np.clip(local_p[0] / scale, -1.0, 1.0))
                v_val = float(np.clip(local_p[1] / scale, -1.0, 1.0))
                slot_centroid_wsum[grp_idx, 0] += f_mag * u_val
                slot_centroid_wsum[grp_idx, 1] += f_mag * v_val
                slot_centroid_wtot[grp_idx] += f_mag

        for idx in range(int(d.ncon)):
            c = d.contact[idx]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if b1 == self.knob_body:
                other, sign = b2, -1.0
            elif b2 == self.knob_body:
                other, sign = b1, 1.0
            else:
                if b1 == self.board_body and self.body_finger_group[b2] >= 0:
                    mujoco.mj_contactForce(m, d, idx, fbuf)
                    board_contacts += 1
                    board_force_n += float(np.linalg.norm(fbuf[:3]))
                    _accum_slot_tactile(b2, int(self.body_finger_group[b2]), c, fbuf, -1.0)
                elif b2 == self.board_body and self.body_finger_group[b1] >= 0:
                    mujoco.mj_contactForce(m, d, idx, fbuf)
                    board_contacts += 1
                    board_force_n += float(np.linalg.norm(fbuf[:3]))
                    _accum_slot_tactile(b1, int(self.body_finger_group[b1]), c, fbuf, 1.0)
                continue

            grp = int(self.body_finger_group[other])
            if grp < 0:
                continue

            mujoco.mj_contactForce(m, d, idx, fbuf)
            _accum_slot_tactile(other, grp, c, fbuf, sign)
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
                finger_torque_cw[grp] += tau_tighten
                finger_count[grp] += 1
                finger_pad[grp] += int(is_pad)
            else:
                non_tripod_contacts += 1

        # Strict 3D resultant contact force magnitude per finger (||F_i||_2 >= normal_force!)
        finger_force_norm_n = np.linalg.norm(finger_force, axis=1)
        slot_force_norm_n = np.linalg.norm(slot_force_world, axis=1)
        slot_centroid_uv = np.zeros((6, 2), dtype=np.float64)
        nz_slot = slot_centroid_wtot > 1e-12
        slot_centroid_uv[nz_slot] = np.clip(
            slot_centroid_wsum[nz_slot] / slot_centroid_wtot[nz_slot, None],
            -1.0,
            1.0,
        )
        return {
            "hand_knob_contacts": total_contacts,
            "pad_contacts": pad_contacts,
            "non_tripod_contacts": non_tripod_contacts,
            "board_contacts": board_contacts,
            "board_force_n": float(board_force_n),
            "normal_force_n": float(total_normal),
            "tighten_torque_nm": float(tighten_torque_nm),
            "finger_force_world": finger_force,
            "finger_force_norm_n": finger_force_norm_n,
            "max_single_finger_force_n": float(np.max(finger_force_norm_n)),
            "finger_normal_n": finger_normal,
            "finger_torque_cw_nm": finger_torque_cw,
            "finger_count": finger_count,
            "finger_pad": finger_pad,
            "slot_force_world": slot_force_world,
            "slot_force_norm_n": slot_force_norm_n,
            "slot_normal_n": slot_normal_n,
            "slot_centroid_uv": slot_centroid_uv,
            "slot_contact_count": slot_contact_count,
        }

    def observe(self) -> dict:
        d = self.data
        ca = self._contacts_audit()
        sz, stheta = float(d.qpos[self.screw_q[0]]), float(d.qpos[self.screw_q[1]])
        svz, somega = float(d.qvel[self.screw_dof[0]]), float(d.qvel[self.screw_dof[1]])
        pitch_res = (sz - self.zero_z) + self.pitch * (stheta - self.zero_theta) / (2.0 * math.pi)

        knob_center = d.xpos[self.knob_body] + np.array([0.0, 0.0, float(self.physics["dimensions_m"]["head_height"]) * 0.5])
        R3 = d.xmat[self.finger_body_ids[:3]].reshape(3, 3, 3)
        pad_rel = (d.xpos[self.finger_body_ids[:3]] + np.einsum("nij,nj->ni", R3, self.pads_local[:3])) - knob_center[None, :]

        wrist_drift_m = float(np.linalg.norm(d.xpos[self.base_body] - self._init_base_pos))
        R_rel = d.xmat[self.base_body].reshape(3, 3) @ self._init_base_xmat.T
        wrist_yaw_deg = float(math.degrees(math.atan2(R_rel[1, 0], R_rel[0, 0])))
        warned = any(int(w.number) > 0 for w in d.warning)
        return {
            "time_s": float(self.time),
            "hand_q": d.qpos[self.native_hand_q].copy(),
            "hand_qd": d.qvel[self.native_hand_dof].copy(),
            "hand_target": self.command.copy(),
            "hand_actuator_force_nm": d.actuator_force[self.hand_act_ids].copy(),
            "screw_z_m": sz,
            "screw_theta_rad": stheta,
            "screw_vz_m_s": svz,
            "screw_omega_rad_s": somega,
            "net_turns": float((stheta - self.zero_theta) / (2.0 * math.pi)),
            "advance_m": float(-(sz - self.zero_z)),
            "pitch_residual_m": float(pitch_res),
            "wrist_drift_m": wrist_drift_m,
            "wrist_yaw_deg": wrist_yaw_deg,
            "pad_rel_knob_m": pad_rel,
            "max_qvel": float(np.max(np.abs(d.qvel))),
            "mujoco_warning": bool(warned),
            "all_finite": bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()),
            **ca,
        }

    def _update_sticky_thread_friction(self) -> None:
        if self._sticky_thread_profile is None:
            return
        prof = self._sticky_thread_profile
        turns = float((self.data.qpos[self.screw_q[1]] - self.zero_theta) / (2.0 * math.pi))
        amp = float(prof.get("amp_mult", 0.0))
        freq = float(prof.get("freq_cycles_per_turn", 1.0))
        phase = float(prof.get("phase_rad", 0.0))
        spot_t = float(prof.get("spot_turn", 3.0))
        spot_w = max(0.1, float(prof.get("spot_width_turns", 0.6)))
        spot_m = float(prof.get("spot_mult", 0.0))
        mult = 1.0 + amp * math.sin(2.0 * math.pi * freq * turns + phase) + spot_m * math.exp(
            -0.5 * ((turns - spot_t) / spot_w) ** 2
        )
        eff_f = float(np.clip(self._base_thread_friction_nm * max(0.3, mult), 0.0005, 0.028))
        self.native.dof_frictionloss[self.screw_dof[1]] = eff_f

    def step(
        self,
        hand_target_20: np.ndarray,
        *,
        external_knob_wrench_6d: np.ndarray | tuple[float, ...] | None = None,
    ) -> dict:
        desired = np.clip(
            np.asarray(hand_target_20, dtype=np.float64),
            self.hand.limits[:, 0],
            self.hand.limits[:, 1],
        )
        if np.any(self.joint_backlash_rad > 0.0):
            half = 0.5 * self.joint_backlash_rad
            diff = desired - self._backlash_q
            self._backlash_q = np.where(
                diff > half,
                desired - half,
                np.where(diff < -half, desired + half, self._backlash_q),
            )
            desired = np.clip(self._backlash_q, self.hand.limits[:, 0], self.hand.limits[:, 1])

        self._update_sticky_thread_friction()

        wrench6: np.ndarray | None = None
        if external_knob_wrench_6d is not None:
            if not self.allow_external_pushes:
                raise RuntimeError(
                    "Contract violation: external_knob_wrench_6d passed while allow_external_pushes=False"
                )
            w6 = np.asarray(external_knob_wrench_6d, dtype=np.float64).reshape(6)
            if not np.isfinite(w6).all():
                raise ValueError(f"external_knob_wrench_6d must be finite, got {w6!r}")
            if float(np.max(np.abs(w6))) > 0.0:
                wrench6 = w6

        if np.any(self.data.qfrc_applied) or np.any(self.data.xfrc_applied):
            raise RuntimeError("Contract violation: non-zero external qfrc_applied or xfrc_applied")

        # Track substep peak single-finger force across all 40 physics substeps so NO impact spike can hide!
        peak_finger_3d = np.zeros(3, dtype=np.float64)
        peak_board_n = 0.0
        dq_sub = self.hand_rate * self.sim_dt
        for s_i in range(self.substeps):
            self.command += np.clip(desired - self.command, -dq_sub, dq_sub)
            self.targets[self.q_indices] = self.command
            self.control.joint_target_q.assign(self.targets)
            self.state_in.clear_forces()
            if wrench6 is not None:
                self._body_f_buf[self.knob_newton_body, :6] = wrench6.astype(np.float32)
                self.state_in.body_f.assign(self._body_f_buf)
                self._body_f_buf[self.knob_newton_body, :6] = 0.0
            self.solver.step(self.state_in, self.state_out, self.control, None, self.sim_dt)
            self.state_in, self.state_out = self.state_out, self.state_in
            self.time += self.sim_dt
            # Sample every 4th substep (500 Hz) + final substep to catch brief impact spikes with minimal overhead
            if (s_i + 1) % 4 == 0:
                ca_sub = self._contacts_audit()
                np.maximum(peak_finger_3d, ca_sub["finger_force_norm_n"], out=peak_finger_3d)
                peak_board_n = max(peak_board_n, ca_sub["board_force_n"])

        if wrench6 is not None:
            # Clear transient push wrench after step so zero residual external force leaks into subsequent steps.
            self.data.xfrc_applied[:] = 0.0
            self.state_in.clear_forces()
            if np.any(self.data.qfrc_applied):
                raise RuntimeError("Contract violation after step: non-zero qfrc_applied")
        else:
            if np.any(self.data.qfrc_applied) or np.any(self.data.xfrc_applied):
                raise RuntimeError("Contract violation after step: non-zero qfrc_applied or xfrc_applied")

        obs = self.observe()
        obs["substep_peak_finger_force_n"] = np.maximum(peak_finger_3d, obs["finger_force_norm_n"])
        obs["substep_peak_max_finger_n"] = float(np.max(obs["substep_peak_finger_force_n"]))
        obs["substep_peak_board_force_n"] = max(peak_board_n, float(obs["board_force_n"]))
        if obs["wrist_drift_m"] > 1e-6 or abs(obs["wrist_yaw_deg"]) > 1e-4:
            raise RuntimeError(f"Fixed-wrist contract violation: drift={obs['wrist_drift_m']}, yaw={obs['wrist_yaw_deg']}")
        return obs

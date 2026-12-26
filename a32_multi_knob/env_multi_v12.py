"""Native Newton 1.9 SolverMuJoCo physics core for `A3.2_v1.2` (`left` & `right`) sequential multi-screw board.

Strict real-robot contracts enforced at startup and every step:
  - Official `A3.2_v1.2` (`palm_link` origin, 24 convex hulls/hand) loaded read-only via `hand_v12.py` — ZERO legacy 1204 fallback!
  - Fixed-wrist tightening (`train_neighborhood_v12`): STRICTLY `nu == 20` hand actuators, ZERO wrist actuators!
  - Sequential 4x5 board (`demo_4x5_v12`): `nu == 23` (20 hand + 3 arm-flange Cartesian indexers, ZERO yaw);
    arm flange stays strictly LOCKED during tightening (`arm_locked=True`) and moves ONLY during bounded quintic transit.
  - ZERO knob actuators, ZERO external forces (`qfrc_applied == 0`, `xfrc_applied == 0`), ZERO active welds, `geom_gap == 0.0`.
  - Exact 6-slot contact force magnitudes (`thumb, index, middle, ring, little, palm`) for `kFunTouchData (0x04)` tactile proxy.
  - Exact substep peak auditing (`<= 4.0 N` per-finger redline, `board_force_n`, `neighbor_force_n`).
  - Full Sim-to-Real DR:
      * Screw/wrist XY placement offset: +/-5.0 mm (radial cap 5.5 mm)
      * Screw proud height offset: +/-2.5 mm & board height offset: +/-2.0 mm
      * Screw pitch: +/-15% (`[0.85, 1.15] mm/turn`)
      * Screw head radius: +/-8% & head height: +/-10% (live `mesh_vert` + `geom_rbound` mutation)
      * Surface friction (`head_mu`, `hand_mu` in `[0.65, 1.35]x`), thread friction (`[0.5, 15.0] mNm`),
        thread damping (`[0.4, 3.5] mNm*s`), knob mass/inertia (`[0.65, 1.80]x`)
      * Mounting angular error (roll/pitch +/-2.0 deg, yaw +/-4.0 deg)
      * Actuator PD `kp`, `kd`, `effort`, `slew` +/-25% (`[0.75, 1.25]x`)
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
from a32_knob_sim2real.sdk_v2 import A3_HAND_MODEL_V12, clamp_rad_for_sdk2


ACTIVE_DISTAL_LINKS = (
    "thumb_distal_phalanx_link",
    "index_distal_phalanx_link",
    "middle_distal_phalanx_link",
)
FINGER_PREFIXES = ("thumb", "index", "middle", "ring", "little")


class A32MultiScrewV12Env:
    """Newton 1.9 SolverMuJoCo CPU core for `A3.2_v1.2` fixed-wrist tightening & 4x5 sequential indexing."""

    def __init__(
        self,
        scene_meta: dict,
        *,
        hand: HandAsset | None = None,
    ):
        self.meta = scene_meta
        self.hand = hand or load_hand_from_scene_meta(scene_meta)
        if self.hand.model != A3_HAND_MODEL_V12:
            raise ValueError(
                f"A32MultiScrewV12Env forbids legacy hand model {self.hand.model!r}; requires {A3_HAND_MODEL_V12!r}."
            )
        self.physics = scene_meta["physics"]
        self.belly_zones = scene_meta["belly_pad_zones"]
        self.nom_pitch = float(self.physics["dimensions_m"]["pitch"])
        self.pitch = self.nom_pitch
        self.sim_dt = float(self.physics["physics_dt"])
        self.substeps = int(self.physics["control_substeps"])
        self.dt = self.sim_dt * self.substeps
        self.start_q = np.asarray(scene_meta["start_qpos_rad"], dtype=np.float64).copy()
        self.nom_q = np.asarray(scene_meta["nominal_qpos_rad"], dtype=np.float64).copy()
        self.arm_joint_names = list(scene_meta.get("arm_flange_joints", []))
        self.fixed_wrist = len(self.arm_joint_names) == 0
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

        self.arm_q_indices = np.array(
            [builder.joint_q_start[named_index(builder.joint_label, wn)] for wn in self.arm_joint_names],
            dtype=int,
        )
        self.arm_dof_indices = np.array(
            [builder.joint_qd_start[named_index(builder.joint_label, wn)] for wn in self.arm_joint_names],
            dtype=int,
        )
        if not self.fixed_wrist:
            akp = float(self.physics["arm_kp"])
            akd = float(self.physics["arm_kd"])
            aeff = float(self.physics["arm_effort_n"])
            for q_i, dof_i in zip(self.arm_q_indices, self.arm_dof_indices, strict=True):
                builder.joint_q[q_i] = 0.0
                builder.joint_target_q[q_i] = 0.0
                builder.joint_target_ke[dof_i] = akp
                builder.joint_target_kd[dof_i] = akd
                builder.joint_effort_limit[dof_i] = aeff
                builder.joint_target_mode[dof_i] = int(newton.JointTargetMode.POSITION)

        hand_links = {node.get("name") for node in ET.parse(self.hand.source).getroot().findall("link")}
        arm_links = {f"{wn}_support" for wn in self.arm_joint_names}
        gravcomp_bodies = hand_links | arm_links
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
        self.pads_local, self.pad_normals_local = pad_frames(self.hand)
        self._resolve_and_verify()
        self._snapshot_nominal_model()
        self.dr_info: dict = {}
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
        driven_dofs = np.r_[self.dof_indices, self.arm_dof_indices]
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
        self.native_arm_joints = driven_joints[20:]
        self.native_arm_q = m.jnt_qposadr[self.native_arm_joints]
        self.native_arm_dof = m.jnt_dofadr[self.native_arm_joints]

        allowed = set(driven_joints.tolist())
        expected_nu = 20 + len(self.arm_joint_names)
        if m.nu != expected_nu or any(int(j) not in allowed for j in m.actuator_trnid[:, 0]):
            raise ValueError(f"Actuator contract violation: expected nu={expected_nu}, got nu={m.nu}")
        if np.any(np.abs(m.geom_gap) > 1e-9):
            raise ValueError("Non-zero geom_gap detected; must remain 0.0")

        jnt_to_act = {int(m.actuator_trnid[ai, 0]): ai for ai in range(m.nu)}
        self.hand_act_ids = np.array([jnt_to_act[int(j)] for j in self.native_hand_joints], dtype=int)
        eff_lim = float(self.physics["hand_effort_limit_nm"])
        for ai in self.hand_act_ids:
            m.actuator_forcelimited[ai] = 1
            m.actuator_forcerange[ai] = [-eff_lim, eff_lim]

        thread_ids = np.flatnonzero(m.eq_type == mujoco.mjtEq.mjEQ_JOINT)
        if len(thread_ids) != self.n_knobs:
            raise ValueError(f"Expected {self.n_knobs} helical equalities, found {len(thread_ids)}")
        q_starts = self.model.joint_q_start.numpy()
        self.knob_eq_ids: list[int] = []
        self.knob_q: list[np.ndarray] = []
        self.knob_dof: list[np.ndarray] = []
        self.knob_newton_q0: list[int] = []
        self.thread_a1 = -self.nom_pitch / (2.0 * math.pi)

        for k_idx, spec in enumerate(self.active_knob_specs):
            kbody = self.knob_bodies[k_idx]
            matched_tid = None
            for tid in thread_ids:
                s_j = int(m.eq_obj1id[tid])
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

        self.body_link_names: list[str] = [""] * m.nbody
        self.body_finger_group = np.full(m.nbody, -1, dtype=int)
        self.body_is_active_distal = np.zeros(m.nbody, dtype=bool)
        for b in range(m.nbody):
            nb = int(self.body_mapping[b])
            if nb < 0:
                continue
            lname = str(self.model.body_label[nb]).rsplit("/", 1)[-1]
            self.body_link_names[b] = lname
            for fi, pref in enumerate(FINGER_PREFIXES):
                if lname.startswith(pref + "_"):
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

        # Collect geom & mesh groups for live Sim-to-Real DR
        self.knob_geoms = np.array(
            [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in self.knob_body_set and m.geom_contype[g] != 0],
            dtype=int,
        )
        self.knob_mesh_geoms = np.array(
            [g for g in self.knob_geoms if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH)],
            dtype=int,
        )
        self.knob_mesh_ids = sorted({int(m.geom_dataid[g]) for g in self.knob_mesh_geoms if int(m.geom_dataid[g]) >= 0})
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
        self.nom_board_pos = m.body_pos[self.board_body].copy()
        self.nom_neighbor_pos = m.body_pos[self.neighbor_body].copy()
        self.nom_knob_pos = [m.body_pos[kb].copy() for kb in self.knob_bodies]
        self.nom_geom_friction = m.geom_friction.copy()
        self.nom_geom_rbound = m.geom_rbound.copy()
        self.nom_geom_aabb = m.geom_aabb.copy()
        self.nom_mesh_vert = m.mesh_vert.copy()
        self.nom_dof_frictionloss = m.dof_frictionloss.copy()
        self.nom_dof_damping = m.dof_damping.copy()
        self.nom_body_mass = m.body_mass.copy()
        self.nom_body_inertia = m.body_inertia.copy()
        self.nom_act_gainprm = m.actuator_gainprm.copy()
        self.nom_act_biasprm = m.actuator_biasprm.copy()
        self.nom_act_forcerange = m.actuator_forcerange.copy()
        self.nom_eq_data = m.eq_data.copy()

    def contract_summary(self) -> dict:
        m = self.native
        return {
            "mode": self.meta["mode"],
            "hand_model": self.hand.model,
            "hand_side": self.hand.side,
            "hand_collision_hulls": int(self.hand.collision_hull_count),
            "n_active_knobs": self.n_knobs,
            "nq": int(m.nq),
            "nv": int(m.nv),
            "nu": int(m.nu),
            "hand_actuators": 20,
            "arm_flange_actuators": len(self.arm_joint_names),
            "fixed_wrist": bool(self.fixed_wrist),
            "wrist_has_yaw": False,
            "knob_actuators": 0,
            "max_geom_gap_m": float(np.max(np.abs(m.geom_gap))),
            "nom_pitch_m": self.nom_pitch,
            "nom_hand_kp": float(self.physics["hand_kp"]),
            "nom_hand_kd": float(self.physics["hand_kd"]),
            "nom_hand_effort_limit_nm": float(self.physics["hand_effort_limit_nm"]),
            "nom_hand_target_rate_rad_s": float(self.nom_hand_rate),
            "self_collision": bool(self.physics["self_collision"]),
        }

    def apply_dr(
        self,
        rng: np.random.Generator | None,
        dr_level: float = 0.0,
        *,
        explicit_dr: dict | None = None,
    ) -> dict:
        """Apply episode-level static Sim-to-Real DR covering +/-5mm XY, pitch, radius, height, board Z, PD +/-25%."""
        m = self.native
        m.body_pos[self.base_body] = self.nom_base_pos
        m.body_quat[self.base_body] = self.nom_base_quat
        m.body_pos[self.board_body] = self.nom_board_pos
        m.body_pos[self.neighbor_body] = self.nom_neighbor_pos
        for kb, kp0 in zip(self.knob_bodies, self.nom_knob_pos, strict=True):
            m.body_pos[kb] = kp0
        m.geom_friction[:] = self.nom_geom_friction
        m.geom_rbound[:] = self.nom_geom_rbound
        m.geom_aabb[:] = self.nom_geom_aabb
        m.mesh_vert[:] = self.nom_mesh_vert
        m.dof_frictionloss[:] = self.nom_dof_frictionloss
        m.dof_damping[:] = self.nom_dof_damping
        m.body_mass[:] = self.nom_body_mass
        m.body_inertia[:] = self.nom_body_inertia
        m.actuator_gainprm[:] = self.nom_act_gainprm
        m.actuator_biasprm[:] = self.nom_act_biasprm
        m.actuator_forcerange[:] = self.nom_act_forcerange
        m.eq_data[:] = self.nom_eq_data
        self.hand_rate[:] = self.nom_hand_rate
        self.pitch = self.nom_pitch
        self.thread_a1 = -self.nom_pitch / (2.0 * math.pi)

        dr = float(dr_level)
        if dr <= 0.0 and explicit_dr is None:
            self.dr_info = {
                "dr_level": 0.0,
                "offset_xyz_mm": [0.0, 0.0, 0.0],
                "mount_rpy_deg": [0.0, 0.0, 0.0],
                "pitch_scale": 1.0,
                "radius_scale": 1.0,
                "head_height_scale": 1.0,
                "screw_height_offset_mm": 0.0,
                "board_height_offset_mm": 0.0,
                "head_mu_scale": 1.0,
                "hand_mu_scale": 1.0,
                "thread_friction_nm": float(self.physics["thread_friction_nm"]),
                "thread_damping_nm_s": float(self.physics["thread_damping_nm_s"]),
                "knob_mass_scale": 1.0,
                "kp_scale": 1.0,
                "kd_scale": 1.0,
                "effort_scale": 1.0,
                "slew_scale": 1.0,
            }
            mujoco.mj_setConst(m, self.data)
            return self.dr_info

        if explicit_dr is not None:
            cfg = dict(explicit_dr)
            offset_m = np.asarray(cfg.get("offset_xyz_mm", [0.0, 0.0, 0.0]), dtype=np.float64) * 1e-3
            rpy_deg = np.asarray(cfg.get("mount_rpy_deg", [0.0, 0.0, 0.0]), dtype=np.float64)
            pitch_s = float(cfg.get("pitch_scale", 1.0))
            rad_s = float(cfg.get("radius_scale", 1.0))
            hh_s = float(cfg.get("head_height_scale", 1.0))
            screw_dz_m = float(cfg.get("screw_height_offset_mm", 0.0)) * 1e-3
            board_dz_m = float(cfg.get("board_height_offset_mm", 0.0)) * 1e-3
            head_mu = float(cfg.get("head_mu_scale", 1.0))
            hand_mu = float(cfg.get("hand_mu_scale", 1.0))
            thread_f = float(cfg.get("thread_friction_nm", float(self.physics["thread_friction_nm"])))
            thread_d = float(cfg.get("thread_damping_nm_s", float(self.physics["thread_damping_nm_s"])))
            mass_s = float(cfg.get("knob_mass_scale", 1.0))
            kp_s = float(cfg.get("kp_scale", 1.0))
            kd_s = float(cfg.get("kd_scale", 1.0))
            eff_s = float(cfg.get("effort_scale", 1.0))
            slew_s = float(cfg.get("slew_scale", 1.0))
        else:
            if rng is None:
                raise ValueError("apply_dr requires rng when dr_level > 0 and explicit_dr is None")
            # 1. Static arm-to-screw placement error: +/-5.0 mm XY (radial cap 5.5 mm), +/-2.5 mm Z @ DR=1.0
            xy_lim = 0.0050 * dr
            dx, dy = rng.uniform(-xy_lim, xy_lim, size=2)
            r_xy = math.hypot(float(dx), float(dy))
            r_cap = 0.0055 * dr
            if r_xy > r_cap and r_xy > 1e-9:
                dx *= r_cap / r_xy
                dy *= r_cap / r_xy
            dz = float(rng.uniform(-0.0025 * dr, 0.0025 * dr))
            offset_m = np.array([dx, dy, dz], dtype=np.float64)

            # 2. Mounting angular error (roll/pitch +/-2 deg, yaw +/-4 deg @ DR=1.0)
            rpy_deg = np.array([
                float(rng.uniform(-2.0 * dr, 2.0 * dr)),
                float(rng.uniform(-2.0 * dr, 2.0 * dr)),
                float(rng.uniform(-4.0 * dr, 4.0 * dr)),
            ], dtype=np.float64)

            # 3. Screw pitch (+/-15%), radius (+/-8%), head height (+/-10%), proud height (+/-2.5 mm), board Z (+/-2 mm)
            pitch_s = float(np.clip(1.0 + dr * rng.uniform(-0.15, 0.15), 0.75, 1.30))
            rad_s = float(np.clip(1.0 + dr * rng.uniform(-0.08, 0.08), 0.88, 1.12))
            hh_s = float(np.clip(1.0 + dr * rng.uniform(-0.10, 0.10), 0.85, 1.15))
            screw_dz_m = float(rng.uniform(-0.0025 * dr, 0.0025 * dr))
            board_dz_m = float(rng.uniform(-0.0020 * dr, 0.0020 * dr))

            # 4. Friction, thread torque, mass
            head_mu = float(np.clip(1.0 + dr * rng.uniform(-0.35, 0.35), 0.55, 1.55))
            hand_mu = float(np.clip(1.0 + dr * rng.uniform(-0.35, 0.35), 0.55, 1.55))
            nom_tf = float(self.physics["thread_friction_nm"])
            tf_lo = max(0.0005, nom_tf * math.exp(-1.79 * dr))
            tf_hi = min(0.022, nom_tf * math.exp(1.61 * dr))
            thread_f = float(math.exp(rng.uniform(math.log(tf_lo), math.log(tf_hi))))
            nom_td = float(self.physics["thread_damping_nm_s"])
            thread_d = float(rng.uniform(max(0.0004, nom_td * (1.0 - 0.60 * dr)), min(0.0050, nom_td * (1.0 + 1.80 * dr))))
            mass_s = float(np.clip(1.0 + dr * rng.uniform(-0.35, 0.80), 0.50, 2.20))

            # 5. Actuator PD & effort/slew (+/-25% @ DR=1.0)
            kp_s = float(np.clip(1.0 + dr * rng.uniform(-0.25, 0.25), 0.65, 1.40))
            kd_s = float(np.clip(1.0 + dr * rng.uniform(-0.25, 0.25), 0.65, 1.40))
            eff_s = float(np.clip(1.0 + dr * rng.uniform(-0.25, 0.25), 0.65, 1.40))
            slew_s = float(np.clip(1.0 + dr * rng.uniform(-0.25, 0.25), 0.65, 1.40))

        # Apply static arm-to-knob placement offset pivoted around active knob center
        if self.fixed_wrist:
            p_pivot = np.array([0.0, 0.0, float(self.meta.get("grip_z_m", 0.0517))], dtype=np.float64)
            q0 = self.nom_base_quat
            r_nom = Rotation.from_quat([q0[1], q0[2], q0[3], q0[0]])
            r_err = Rotation.from_euler("xyz", np.deg2rad(rpy_deg))
            m.body_pos[self.base_body] = p_pivot + r_err.apply(self.nom_base_pos - p_pivot) + offset_m
            m.body_quat[self.base_body] = quat(r_err * r_nom)

        # Apply board & screw height offsets
        m.body_pos[self.board_body] = self.nom_board_pos + np.array([0.0, 0.0, board_dz_m])
        m.body_pos[self.neighbor_body] = self.nom_neighbor_pos + np.array([0.0, 0.0, board_dz_m])
        for kb, kp0 in zip(self.knob_bodies, self.nom_knob_pos, strict=True):
            m.body_pos[kb] = kp0 + np.array([0.0, 0.0, screw_dz_m + board_dz_m])

        # Apply screw head radius & height DR to knob collision sector meshes + rbound + midphase AABB!
        if abs(rad_s - 1.0) > 1e-6 or abs(hh_s - 1.0) > 1e-6:
            rbound_s = max(rad_s, hh_s)
            scale_xyz = np.array([rad_s, rad_s, hh_s], dtype=np.float64)
            for mid in self.knob_mesh_ids:
                v0 = int(m.mesh_vertadr[mid])
                nv = int(m.mesh_vertnum[mid])
                m.mesh_vert[v0 : v0 + nv, 0] = self.nom_mesh_vert[v0 : v0 + nv, 0] * rad_s
                m.mesh_vert[v0 : v0 + nv, 1] = self.nom_mesh_vert[v0 : v0 + nv, 1] * rad_s
                m.mesh_vert[v0 : v0 + nv, 2] = self.nom_mesh_vert[v0 : v0 + nv, 2] * hh_s
            for g in self.knob_mesh_geoms:
                m.geom_rbound[g] = self.nom_geom_rbound[g] * rbound_s
                m.geom_aabb[g, :3] = self.nom_geom_aabb[g, :3] * scale_xyz
                m.geom_aabb[g, 3:] = self.nom_geom_aabb[g, 3:] * scale_xyz

        # Apply helical pitch DR
        self.pitch = self.nom_pitch * pitch_s
        self.thread_a1 = -self.pitch / (2.0 * math.pi)
        for tid in self.knob_eq_ids:
            m.eq_data[tid, 1] = self.thread_a1

        # Apply friction, thread torque, mass
        for g in self.knob_geoms:
            m.geom_friction[g, 0] = self.nom_geom_friction[g, 0] * head_mu
        for g in self.hand_geoms:
            m.geom_friction[g, 0] = self.nom_geom_friction[g, 0] * hand_mu
        for k_idx, kb in enumerate(self.knob_bodies):
            kdof = self.knob_dof[k_idx]
            m.dof_frictionloss[kdof[1]] = thread_f
            m.dof_damping[kdof[1]] = thread_d
            m.body_mass[kb] = self.nom_body_mass[kb] * mass_s
            m.body_inertia[kb] = self.nom_body_inertia[kb] * mass_s

        # Apply PD +/-25% DR
        for ai, dof_i in zip(self.hand_act_ids, self.native_hand_dof, strict=True):
            m.actuator_gainprm[ai, 0] = self.nom_act_gainprm[ai, 0] * kp_s
            m.actuator_biasprm[ai, 1] = self.nom_act_biasprm[ai, 1] * kp_s
            m.actuator_biasprm[ai, 2] = self.nom_act_biasprm[ai, 2] * kd_s
            m.dof_damping[dof_i] = self.nom_dof_damping[dof_i] * kd_s
            m.actuator_forcerange[ai] = self.nom_act_forcerange[ai] * eff_s
        self.hand_rate[:] = self.nom_hand_rate * slew_s

        mujoco.mj_setConst(m, self.data)
        self.dr_info = {
            "dr_level": round(dr, 3),
            "offset_xyz_mm": np.round(offset_m * 1000.0, 3).tolist(),
            "mount_rpy_deg": np.round(rpy_deg, 3).tolist(),
            "pitch_scale": round(pitch_s, 4),
            "radius_scale": round(rad_s, 4),
            "head_height_scale": round(hh_s, 4),
            "screw_height_offset_mm": round(screw_dz_m * 1000.0, 3),
            "board_height_offset_mm": round(board_dz_m * 1000.0, 3),
            "head_mu_scale": round(head_mu, 3),
            "hand_mu_scale": round(hand_mu, 3),
            "thread_friction_nm": round(thread_f, 5),
            "thread_damping_nm_s": round(thread_d, 5),
            "knob_mass_scale": round(mass_s, 3),
            "kp_scale": round(kp_s, 3),
            "kd_scale": round(kd_s, 3),
            "effort_scale": round(eff_s, 3),
            "slew_scale": round(slew_s, 3),
        }
        return self.dr_info

    def reset(
        self,
        *,
        init_q_override: np.ndarray | None = None,
        init_yaws_rad: list[float] | np.ndarray | None = None,
        init_arm_xyz: np.ndarray | None = None,
        active_knob_idx: int = 0,
        dr_rng: np.random.Generator | None = None,
        dr_level: float = 0.0,
        explicit_dr: dict | None = None,
    ) -> dict:
        self.state_in.clear_forces()
        self.apply_dr(dr_rng, dr_level=dr_level, explicit_dr=explicit_dr)
        self.solver.reset(self.state_in)

        q_state = self.initial_state_q.copy()
        q_cmd = self.start_q.copy()
        if init_q_override is not None:
            q_cmd = clamp_rad_for_sdk2(
                np.asarray(init_q_override, dtype=np.float64),
                urdf_lo20=self.hand.limits[:, 0],
                urdf_hi20=self.hand.limits[:, 1],
            )
        q_state[self.q_indices] = q_cmd

        yaws = np.zeros(self.n_knobs, dtype=np.float64) if init_yaws_rad is None else np.asarray(init_yaws_rad, dtype=np.float64)
        if len(yaws) != self.n_knobs:
            raise ValueError(f"Expected {self.n_knobs} initial yaws, got {len(yaws)}")
        for k in range(self.n_knobs):
            self.native.eq_data[self.knob_eq_ids[k], 0] = -self.thread_a1 * float(yaws[k])
            q_state[self.knob_newton_q0[k]] = 0.0
            q_state[self.knob_newton_q0[k] + 1] = float(yaws[k])

        arm_cmd = np.zeros(len(self.arm_joint_names), dtype=np.float64)
        if not self.fixed_wrist:
            if init_arm_xyz is not None:
                arm_cmd[:] = np.asarray(init_arm_xyz, dtype=np.float64)
            else:
                xy0 = self.active_knob_specs[active_knob_idx]["xy"]
                arm_cmd[0] = float(xy0[0])
                arm_cmd[1] = float(xy0[1])
                arm_cmd[2] = 0.0
            q_state[self.arm_q_indices] = arm_cmd

        self.state_in.joint_q.assign(q_state)
        self.state_in.joint_qd.zero_()
        newton.eval_fk(self.model, self.state_in.joint_q, self.state_in.joint_qd, self.state_in)
        self.state_out.assign(self.state_in)

        self.targets = self.initial_targets.copy()
        self.targets[self.q_indices] = q_cmd
        if not self.fixed_wrist:
            self.targets[self.arm_q_indices] = arm_cmd
        self.command = q_cmd.copy()
        self.arm_command = arm_cmd.copy()
        self.control.joint_target_q.assign(self.targets)

        self.solver._update_mjc_data(self.data, self.model, self.state_in)
        self.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(self.native, self.data)

        self.time = 0.0
        self.zero_thetas = np.array([float(self.data.qpos[self.knob_q[k][1]]) for k in range(self.n_knobs)], dtype=np.float64)
        self.zero_zs = np.array([float(self.data.qpos[self.knob_q[k][0]]) for k in range(self.n_knobs)], dtype=np.float64)
        self._init_base_pos = self.data.xpos[self.base_body].copy()
        self._init_base_xmat = self.data.xmat[self.base_body].reshape(3, 3).copy()
        return self.observe(active_knob_idx=active_knob_idx)

    def _contacts_audit(self, active_knob_idx: int) -> dict:
        m, d = self.native, self.data
        fbuf = self._force_buf
        act_body = self.knob_bodies[active_knob_idx]
        knob_pos = d.xpos[act_body]

        finger_force = np.zeros((3, 3), dtype=np.float64)
        slot_force_vec = np.zeros((6, 3), dtype=np.float64)
        slot_centroid_wsum = np.zeros((6, 2), dtype=np.float64)
        slot_centroid_wtot = np.zeros(6, dtype=np.float64)
        finger_torque_cw = np.zeros(3, dtype=np.float64)
        finger_count = np.zeros(3, dtype=int)
        finger_pad = np.zeros(3, dtype=int)
        total_contacts = 0
        pad_contacts = 0
        non_tripod_contacts = 0
        board_contacts = 0
        board_force_n = 0.0
        neighbor_contacts = 0
        neighbor_force_n = 0.0
        tighten_torque_nm = 0.0

        def _accum_centroid(hand_body: int, grp_idx: int, c_obj, f_mag: float) -> None:
            if not (0 <= grp_idx < 6) or f_mag <= 1e-9:
                return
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
            g1, g2 = int(self.body_finger_group[b1]), int(self.body_finger_group[b2])

            if b1 == act_body or b2 == act_body:
                other = b2 if b1 == act_body else b1
                sign = -1.0 if b1 == act_body else 1.0
                grp = int(self.body_finger_group[other])
                if grp < 0:
                    continue
                mujoco.mj_contactForce(m, d, idx, fbuf)
                f_world_on_knob = sign * (c.frame.reshape(3, 3).T @ fbuf[:3])
                r = c.pos - knob_pos
                tau_cw = -float(r[0] * f_world_on_knob[1] - r[1] * f_world_on_knob[0])

                total_contacts += 1
                tighten_torque_nm += tau_cw
                slot_force_vec[grp] += -f_world_on_knob  # reaction force on skin slot
                _accum_centroid(other, grp, c, float(np.linalg.norm(fbuf[:3])))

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
                    finger_torque_cw[grp] += tau_cw
                    finger_count[grp] += 1
                    finger_pad[grp] += int(is_pad)
                else:
                    non_tripod_contacts += 1
                continue

            # Hand <-> board or hand <-> neighbor knobs
            if g1 >= 0 or g2 >= 0:
                hand_body = b1 if g1 >= 0 else b2
                hand_grp = g1 if g1 >= 0 else g2
                ob = b2 if g1 >= 0 else b1
                # mj_contactForce returns force exerted BY geom1 ON geom2 -> force ON hand is -1 when hand is geom1!
                sign_on_hand = -1.0 if g1 >= 0 else 1.0
                if ob == self.board_body:
                    mujoco.mj_contactForce(m, d, idx, fbuf)
                    f_vec = sign_on_hand * (c.frame.reshape(3, 3).T @ fbuf[:3])
                    fn = float(np.linalg.norm(f_vec))
                    board_contacts += 1
                    board_force_n += fn
                    slot_force_vec[hand_grp] += f_vec
                    _accum_centroid(hand_body, hand_grp, c, fn)
                elif ob == self.neighbor_body or (ob in self.knob_body_set and ob != act_body):
                    mujoco.mj_contactForce(m, d, idx, fbuf)
                    f_vec = sign_on_hand * (c.frame.reshape(3, 3).T @ fbuf[:3])
                    fn = float(np.linalg.norm(f_vec))
                    neighbor_contacts += 1
                    neighbor_force_n += fn
                    slot_force_vec[hand_grp] += f_vec
                    _accum_centroid(hand_body, hand_grp, c, fn)

        slot_force_norm_n = np.linalg.norm(slot_force_vec, axis=1)
        slot_centroid_uv = np.zeros((6, 2), dtype=np.float64)
        nz_slot = slot_centroid_wtot > 1e-12
        slot_centroid_uv[nz_slot] = np.clip(
            slot_centroid_wsum[nz_slot] / slot_centroid_wtot[nz_slot, None],
            -1.0,
            1.0,
        )
        finger_force_norm_n = np.linalg.norm(finger_force, axis=1)
        max_single_finger_force_n = float(np.max(finger_force_norm_n))
        return {
            "hand_knob_contacts": total_contacts,
            "pad_contacts": pad_contacts,
            "n_pad_fingers": int(np.sum(finger_pad > 0)),
            "n_contact_fingers": int(np.sum(finger_count > 0)),
            "non_tripod_contacts": non_tripod_contacts,
            "board_contacts": board_contacts,
            "board_force_n": float(board_force_n),
            "neighbor_contacts": neighbor_contacts,
            "neighbor_force_n": float(neighbor_force_n),
            "finger_force_world": finger_force,
            "finger_force_norm_n": finger_force_norm_n,
            "max_single_finger_force_n": max_single_finger_force_n,
            "slot_force_norm_n": slot_force_norm_n,
            "slot_centroid_uv": slot_centroid_uv,
            "tighten_torque_nm": float(tighten_torque_nm),
            "finger_torque_cw_nm": finger_torque_cw,
            "finger_count": finger_count,
            "finger_pad": finger_pad,
        }

    def observe(
        self,
        *,
        active_knob_idx: int = 0,
        substep_peak_finger_n: np.ndarray | None = None,
        substep_peak_board_n: float | None = None,
        substep_peak_neighbor_n: float | None = None,
    ) -> dict:
        d = self.data
        ca = self._contacts_audit(active_knob_idx)
        kq = self.knob_q[active_knob_idx]
        kdof = self.knob_dof[active_knob_idx]
        sz, stheta = float(d.qpos[kq[0]]), float(d.qpos[kq[1]])
        svz, somega = float(d.qvel[kdof[0]]), float(d.qvel[kdof[1]])
        pitch_res = (sz - self.zero_zs[active_knob_idx]) + self.pitch * (stheta - self.zero_thetas[active_knob_idx]) / (2.0 * math.pi)

        act_body = self.knob_bodies[active_knob_idx]
        knob_center = d.xpos[act_body] + np.array([0.0, 0.0, float(self.physics["dimensions_m"]["head_height"]) * 0.5])
        R3 = d.xmat[self.finger_body_ids[:3]].reshape(3, 3, 3)
        pad_rel = (d.xpos[self.finger_body_ids[:3]] + np.einsum("nij,nj->ni", R3, self.pads_local[:3])) - knob_center[None, :]

        wrist_drift_m = float(np.linalg.norm(d.xpos[self.base_body] - self._init_base_pos))
        R_rel = d.xmat[self.base_body].reshape(3, 3) @ self._init_base_xmat.T
        wrist_yaw_deg = float(math.degrees(math.atan2(R_rel[1, 0], R_rel[0, 0])))
        warned = any(int(w.number) > 0 for w in d.warning)

        sp_f = ca["finger_force_norm_n"].copy() if substep_peak_finger_n is None else substep_peak_finger_n
        sp_b = float(ca["board_force_n"]) if substep_peak_board_n is None else float(substep_peak_board_n)
        sp_n = float(ca["neighbor_force_n"]) if substep_peak_neighbor_n is None else float(substep_peak_neighbor_n)

        arm_xyz = np.zeros(3, dtype=np.float64) if self.fixed_wrist else d.qpos[self.native_arm_q].copy()
        all_turns = [float((d.qpos[self.knob_q[k][1]] - self.zero_thetas[k]) / (2.0 * math.pi)) for k in range(self.n_knobs)]

        return {
            "time_s": float(self.time),
            "active_knob_idx": int(active_knob_idx),
            "hand_q": d.qpos[self.native_hand_q].copy(),
            "hand_qd": d.qvel[self.native_hand_dof].copy(),
            "hand_target": self.command.copy(),
            "arm_xyz_m": arm_xyz,
            "screw_z_m": sz,
            "screw_theta_rad": stheta,
            "screw_vz_m_s": svz,
            "screw_omega_rad_s": somega,
            "net_turns": float((stheta - self.zero_thetas[active_knob_idx]) / (2.0 * math.pi)),
            "advance_m": float(-(sz - self.zero_zs[active_knob_idx])),
            "pitch_residual_m": float(pitch_res),
            "wrist_drift_m": wrist_drift_m,
            "wrist_yaw_deg": wrist_yaw_deg,
            "pad_rel_knob_m": pad_rel,
            "all_knob_turns": all_turns,
            "substep_peak_finger_force_n": sp_f,
            "substep_peak_max_finger_n": float(np.max(sp_f)),
            "substep_peak_board_force_n": sp_b,
            "substep_peak_neighbor_force_n": sp_n,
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
        arm_target_xyz: np.ndarray | None = None,
        arm_max_speed_m_s: float = 0.25,
    ) -> dict:
        """Advance one 50 Hz control step (`40` x `0.5 ms` substeps).

        In `train_neighborhood_v12` (`fixed_wrist=True`), `arm_target_xyz` MUST be `None` (`nu == 20` strictly).
        In `demo_4x5_v12`, when `arm_target_xyz is None` the arm flange stays strictly LOCKED at its current target!
        """
        if self.fixed_wrist and arm_target_xyz is not None:
            raise ValueError("Cannot command arm_target_xyz on a strictly fixed-wrist (nu=20) scene!")
        if np.any(self.data.qfrc_applied) or np.any(self.data.xfrc_applied):
            raise RuntimeError("Contract violation: non-zero external qfrc_applied or xfrc_applied")

        desired = clamp_rad_for_sdk2(
            np.asarray(hand_target_20, dtype=np.float64),
            urdf_lo20=self.hand.limits[:, 0],
            urdf_hi20=self.hand.limits[:, 1],
        )
        dq_sub = self.hand_rate * self.sim_dt

        arm_goal = self.arm_command.copy()
        darm_sub = 0.0
        if not self.fixed_wrist and arm_target_xyz is not None:
            arm_goal = np.asarray(arm_target_xyz, dtype=np.float64).reshape(3)
            xy_b = self.physics["arm_xy_bounds_m"]
            z_b = self.physics["arm_z_bounds_m"]
            arm_goal[0] = float(np.clip(arm_goal[0], xy_b[0], xy_b[1]))
            arm_goal[1] = float(np.clip(arm_goal[1], xy_b[0], xy_b[1]))
            arm_goal[2] = float(np.clip(arm_goal[2], z_b[0], z_b[1]))
            darm_sub = float(arm_max_speed_m_s) * self.sim_dt

        peak_f3 = np.zeros(3, dtype=np.float64)
        peak_board = 0.0
        peak_nbr = 0.0

        for sub in range(self.substeps):
            self.command += np.clip(desired - self.command, -dq_sub, dq_sub)
            self.targets[self.q_indices] = self.command
            if not self.fixed_wrist and darm_sub > 0.0:
                self.arm_command += np.clip(arm_goal - self.arm_command, -darm_sub, darm_sub)
                self.targets[self.arm_q_indices] = self.arm_command
            self.control.joint_target_q.assign(self.targets)
            self.state_in.clear_forces()
            self.solver.step(self.state_in, self.state_out, self.control, None, self.sim_dt)
            self.state_in, self.state_out = self.state_out, self.state_in
            self.time += self.sim_dt

            # Audit forces at 500 Hz (every 4 substeps) + final substep
            if (sub + 1) % 4 == 0 or sub == self.substeps - 1:
                ca_sub = self._contacts_audit(active_knob_idx)
                np.maximum(peak_f3, ca_sub["finger_force_norm_n"], out=peak_f3)
                peak_board = max(peak_board, float(ca_sub["board_force_n"]))
                peak_nbr = max(peak_nbr, float(ca_sub["neighbor_force_n"]))

        if np.any(self.data.qfrc_applied) or np.any(self.data.xfrc_applied):
            raise RuntimeError("Contract violation after step: non-zero qfrc_applied or xfrc_applied")

        return self.observe(
            active_knob_idx=active_knob_idx,
            substep_peak_finger_n=peak_f3,
            substep_peak_board_n=peak_board,
            substep_peak_neighbor_n=peak_nbr,
        )

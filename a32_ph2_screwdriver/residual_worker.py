"""Newton/MuJoCo Domain-Randomized Residual RL Rollout Worker for A3.2 + PH2 Screwdriver.

Runs under env-ae4adf9-mjcf (Python 3.12 + Newton 1.9 + MuJoCo 4.1) and speaks a clean
line-delimited JSON RPC protocol over stdin/stdout to the PyTorch/SB3 PPO learner.

Key features:
  - Uses the canonical periodic 1-cycle reference (`reference_cycle.npz`) extracted from 24846,
    allowing arbitrary episode horizons (e.g. 15s training, 90s multi-turn endurance eval!).
  - Purely proprioceptive + 3-axis fingertip tactile 132D observations (NO privileged tool pose or tilt!).
  - Full-episode RL control starting from Step 0 of initial_seat (phase 6), while strictly excluding seating
    rotation from net_turns and turning progress reward per AGENTS.md.
  - Optional sensor noise (`obs_noise_scale`) and sustained lateral side-load disturbances (`sustained_load_scale`)
    for sim-to-real & disturbance robustness.
  - 20D bounded smooth finger residual actions added onto the periodic reference targets;
    wrist uses ONLY 1-DoF axial Z follow (NO wrist yaw; static XY mounting error stays uncompensated
    by the wrist so fingers must adapt!).
  - Rich physical domain randomization (scale dr_level in [0, 1.5]):
      * Random initial screwdriver+screw yaw [0, 360) deg (rotates oval/fluted handle!)
      * Static hand-to-handle XY mounting error (+-2.2 mm)
      * Initial tool tilt perturbation (+-2.0 deg)
      * Handle & hand friction scale [0.75, 1.35]
      * Screw thread friction [0.0008, 0.0038] Nm (up to >3x stiffer!)
      * Tool mass & inertia scale [0.75, 1.75] (49 g .. 114 g)
      * Mid-episode lateral push impulses on the screwdriver handle (0.25 .. 0.50 N, pure XY, zero Z torque!)
      * Finger actuator effort scale [0.80, 1.15]
  - Dense physics-grounded reward with STRICT failure revocation (AGENTS.md compliant).
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from a32_ph2_screwdriver.env_ph2 import A32PH2ScrewdriverEnv


FINGERS = ("thumb", "index", "middle", "ring", "little")


class PH2ResidualWorker:
    def __init__(
        self,
        scene_xml: Path,
        scene_meta_json: Path,
        reference_npz: Path,
        *,
        horizon_steps: int = 750,
        residual_max_rad: float = 0.28,
        residual_alpha: float = 0.65,
        residual_gain: float = 0.098,
        dr_level: float = 1.0,
        disable_bit_contacts: bool = False,
        obs_noise_scale: float = 0.0,
        sustained_load_scale: float = 0.0,
    ):
        self.meta = json.loads(scene_meta_json.read_text())
        self.physics = self.meta["physics"]
        with np.load(reference_npz, allow_pickle=False) as ref:
            self.q_home = ref["q_home"].astype(np.float64)
            self.seat_cmds = ref["seat_cmds"].astype(np.float64)
            self.c0_cmds = ref["c0_cmds"].astype(np.float64)
            self.c0_phase_ids = ref["c0_phase_ids"].astype(np.int32)
            self.cycle_cmds = ref["cycle_cmds"].astype(np.float64)
            self.cycle_phase_ids = ref["cycle_phase_ids"].astype(np.int32)

        self.horizon = int(horizon_steps)
        self.n_seat = int(len(self.seat_cmds))
        self.res_max = float(residual_max_rad)
        self.res_alpha = float(residual_alpha)
        self.res_gain = float(residual_gain)
        self.dr_level = float(dr_level)
        self.disable_bit_contacts = bool(disable_bit_contacts)
        self.obs_noise_scale = float(obs_noise_scale)
        self.sustained_load_scale = float(sustained_load_scale)

        self.env = A32PH2ScrewdriverEnv(scene_xml, self.q_home, self.physics, include_wrist=True)
        self._cache_nominal_physics()
        self.rng = np.random.default_rng(0)
        self.extra_rng = np.random.default_rng(999999)

    def _cache_nominal_physics(self) -> None:
        m = self.env.native
        self.nom_geom_friction = m.geom_friction.copy()
        self.nom_dof_frictionloss = m.dof_frictionloss.copy()
        self.nom_body_mass = m.body_mass.copy()
        self.nom_body_inertia = m.body_inertia.copy()
        self.nom_act_forcerange = m.actuator_forcerange.copy()
        self.nom_eq_data = m.eq_data.copy()

        # Identify handle, hand, and screw collision geoms robustly using exact world AABB center height
        # (invariant to Newton mesh re-centering or geom renaming: handle is > 0.085 m above tool origin)
        d = self.env.data
        tool_z0 = float(d.xpos[self.env.tool_body, 2])
        self.handle_geoms = []
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) != self.env.tool_body or m.geom_contype[g] == 0:
                continue
            g_center_w = d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ m.geom_aabb[g, :3]
            if float(g_center_w[2]) - tool_z0 > 0.085:
                self.handle_geoms.append(g)
        self.hand_geoms = [
            g for g in range(m.ngeom)
            if int(m.geom_bodyid[g]) in self.env.hand_bodies and m.geom_contype[g] != 0
        ]
        self.finger_geoms = [
            [
                g for g in self.hand_geoms
                if self.env.body_link_names[int(m.geom_bodyid[g])].split("_", 1)[0] == fname
            ]
            for fname in FINGERS
        ]
        self.screw_geoms = [
            g for g in range(m.ngeom)
            if int(m.geom_bodyid[g]) == self.env.screw_body and m.geom_contype[g] != 0
        ]
        if not self.handle_geoms or not self.hand_geoms:
            raise RuntimeError(
                f"Failed to resolve collision geoms: handle={len(self.handle_geoms)}, hand={len(self.hand_geoms)}"
            )
        self.thread_eq_id = int(np.flatnonzero(m.eq_type == mujoco.mjtEq.mjEQ_JOINT)[0])
        # Hand actuator indices (first 20 actuators)
        self.hand_act_ids = [
            i for i in range(m.nu)
            if int(m.actuator_trnid[i, 0]) in set(self.env.native_hand_joints.tolist())
        ]
        # Palm body id for expressing non-privileged fingertip 3-axis tactile forces in local palm frame
        palm_idx = next(
            i for i, lbl in enumerate(self.env.model.body_label)
            if str(lbl).rsplit("/", 1)[-1] == "palm_link"
        )
        self.palm_body = int(np.flatnonzero(self.env.body_mapping == palm_idx)[0])
        # Precompute Newton q_start indices safely from Warp array
        q_starts = self.env.model.joint_q_start.numpy()
        screw_j = next(i for i, lbl in enumerate(self.env.model.joint_label) if "screw_z" in str(lbl))
        tool_j = next(i for i, lbl in enumerate(self.env.model.joint_label) if "screwdriver_free" in str(lbl))
        self.newton_screw_q0 = int(q_starts[screw_j])
        self.newton_tool_q0 = int(q_starts[tool_j])
        self.body_finger_idx = [
            FINGERS.index(name.split("_", 1)[0]) if name.split("_", 1)[0] in FINGERS else -1
            for name in self.env.body_link_names
        ]
        # Precompute exact outward-opening unit vector per finger at q_home via finite-difference clearance gradient
        # (guaranteed to move every finger strictly AWAY from the handle, never inward!)
        self.finger_open_dirs = self._compute_finger_open_dirs()

    def _compute_finger_open_dirs(self) -> list[np.ndarray]:
        import newton

        dirs: list[np.ndarray] = []
        q_base = self.env.initial_state_q.copy()
        lo, hi = self.env.hand.limits[:, 0], self.env.hand.limits[:, 1]
        eps = 0.025

        def eval_finger_dist(q_hand: np.ndarray, fi: int) -> float:
            q = q_base.copy()
            q[self.env.q_indices] = q_hand
            self.env.state_in.joint_q.assign(q)
            self.env.state_in.joint_qd.zero_()
            newton.eval_fk(self.env.model, self.env.state_in.joint_q, self.env.state_in.joint_qd, self.env.state_in)
            self.env.solver._update_mjc_data(self.env.data, self.env.model, self.env.state_in)
            mujoco.mj_forward(self.env.native, self.env.data)
            return self._min_finger_handle_distance(fi)

        for fi in range(5):
            grad = np.zeros(20, dtype=np.float64)
            # Use flexion/opposition joints (skip MCP abduction on index/middle/ring/little to avoid neighbor clash)
            joints = [0, 1, 2, 3] if fi == 0 else [4 * fi + 0, 4 * fi + 2, 4 * fi + 3]
            for j in joints:
                qp = self.q_home.copy()
                qm = self.q_home.copy()
                qp[j] = min(hi[j], qp[j] + eps)
                qm[j] = max(lo[j], qm[j] - eps)
                dp = eval_finger_dist(qp, fi)
                dm = eval_finger_dist(qm, fi)
                grad[j] = (dp - dm) / max(qp[j] - qm[j], 1e-6)
            nrm = float(np.linalg.norm(grad))
            if nrm > 1e-9:
                grad /= nrm
            dirs.append(grad)
        self.env.reset()
        return dirs

    def _ref_at(self, tick: int) -> tuple[np.ndarray, int, float]:
        """Return (q_ref_20d, phase_id, cyclic_phase_0_1) for full-episode step tick >= 0 (including initial_seat)."""
        if tick < self.n_seat:
            return self.seat_blend_cmds[tick], 6, float(tick / max(1, self.n_seat))
        k = tick - self.n_seat
        n_c0 = len(self.c0_cmds)
        n_cyc = len(self.cycle_cmds)
        if k < n_c0:
            return self.c0_cmds[k], int(self.c0_phase_ids[k]), float(k / n_c0)
        idx = (k - n_c0) % n_cyc
        return self.cycle_cmds[idx], int(self.cycle_phase_ids[idx]), float(idx / n_cyc)

    def _apply_domain_randomization(self, dr: float) -> dict:
        m, d = self.env.native, self.env.data
        m.geom_friction[:] = self.nom_geom_friction
        m.dof_frictionloss[:] = self.nom_dof_frictionloss
        m.body_mass[:] = self.nom_body_mass
        m.body_inertia[:] = self.nom_body_inertia
        m.actuator_forcerange[:] = self.nom_act_forcerange
        m.eq_data[:] = self.nom_eq_data

        if self.disable_bit_contacts:
            for g in self.screw_geoms:
                m.geom_contype[g] = 0
                m.geom_conaffinity[g] = 0

        if dr <= 0.0:
            self.dr_info = {
                "dr_level": 0.0,
                "init_yaw_deg": 0.0,
                "wrist_xy_mm": [0.0, 0.0],
                "init_tilt_deg": [0.0, 0.0],
                "handle_mu_scale": 1.0,
                "hand_mu_scale": 1.0,
                "thread_friction_nm": float(self.nom_dof_frictionloss[self.env.screw_dof[1]]),
                "tool_mass_scale": 1.0,
                "effort_scale": 1.0,
                "pushes": [],
            }
            self.wrist_xy_offset = np.zeros(2, dtype=np.float64)
            self.push_events = []
            mujoco.mj_setConst(m, d)
            self.env.solver.reset(self.env.state_in)
            return self.dr_info

        # 1. Friction randomization
        h_mu = float(np.clip(1.0 + dr * self.rng.uniform(-0.35, 0.30), 0.50, 1.80))
        f_mu = float(np.clip(1.0 + dr * self.rng.uniform(-0.30, 0.25), 0.55, 1.80))
        for g in self.handle_geoms:
            m.geom_friction[g, 0] = self.nom_geom_friction[g, 0] * h_mu
        for g in self.hand_geoms:
            m.geom_friction[g, 0] = self.nom_geom_friction[g, 0] * f_mu

        # 2. Screw thread resistance randomization (up to 3.5x stiffer at dr=1.0!)
        nom_tf = float(self.nom_dof_frictionloss[self.env.screw_dof[1]])
        tf_lo = max(0.0005, nom_tf * (1.0 - 0.35 * dr))
        tf_hi = nom_tf * (1.0 + 2.5 * dr)
        thread_f = float(self.rng.uniform(tf_lo, tf_hi))
        m.dof_frictionloss[self.env.screw_dof[1]] = thread_f

        # 3. Tool mass & inertia randomization (45 g .. 124 g at dr=1.0)
        mass_scale = float(np.clip(1.0 + dr * self.rng.uniform(-0.30, 0.90), 0.50, 2.5))
        m.body_mass[self.env.tool_body] = self.nom_body_mass[self.env.tool_body] * mass_scale
        m.body_inertia[self.env.tool_body] = self.nom_body_inertia[self.env.tool_body] * mass_scale

        # 4. Finger actuator strength jitter
        eff_scale = float(np.clip(1.0 + dr * self.rng.uniform(-0.25, 0.15), 0.60, 1.30))
        for ai in self.hand_act_ids:
            m.actuator_forcerange[ai] = self.nom_act_forcerange[ai] * eff_scale

        # 5. Random initial yaw in [0, 2pi) -- rotates oval/fluted PH2 handle & screw together!
        init_yaw = float(self.rng.uniform(0.0, 2.0 * np.pi)) if dr >= 0.25 else float(self.rng.uniform(-0.5, 0.5) * dr)
        # Shift thread equality offset so screw_z = 0 at screw_theta = init_yaw (z = a0 + a1 * theta)
        a1 = float(self.nom_eq_data[self.thread_eq_id, 1])
        m.eq_data[self.thread_eq_id, 0] = -a1 * init_yaw

        # 6. Static hand XY mounting offset (+-2.8 mm at dr=1.0), uncompensated by wrist!
        xy_lim = 0.0028 * dr
        self.wrist_xy_offset = self.rng.uniform(-xy_lim, xy_lim, size=2)

        # 7. Zero initial rigid-body tilt at t=0 (prevents unphysical PH2 bit/recess interpenetration on frame 0);
        #    instead, dynamic misalignment is introduced physically via real post-seat & mid-episode XY push impulses!
        init_tilt = np.zeros(2, dtype=np.float64)

        # 8. Post-seat & mid-episode lateral push disturbances (pure XY force via Newton body_f, ZERO Z torque!)
        n_mid = max(2, int(round(self.horizon / 200.0)))
        self.push_events = []
        # Early post-seat lateral disturbance once RL is active (tick 18..24)
        ang0 = float(self.rng.uniform(0.0, 2.0 * np.pi))
        mag0 = float(self.rng.uniform(0.75, 1.35) * dr)
        self.push_events.append({
            "start_k": 18,
            "end_k": 24,
            "fx": mag0 * float(np.cos(ang0)),
            "fy": mag0 * float(np.sin(ang0)),
            "mag_n": round(mag0, 3),
        })
        # Periodic random mid-episode knocks every ~4 s (hits across both drive and finger-reset phases!)
        for p_i in range(n_mid):
            lo_k = max(50, int((p_i + 0.15) * (self.horizon - 60) / n_mid) + 35)
            hi_k = max(lo_k + 10, int((p_i + 0.85) * (self.horizon - 60) / n_mid) + 35)
            start_k = int(self.rng.integers(lo_k, hi_k))
            dur_k = 6  # 0.12 s impulse
            mag_n = float(self.rng.uniform(0.85, 1.55) * dr)
            ang = float(self.rng.uniform(0.0, 2.0 * np.pi))
            self.push_events.append({
                "start_k": start_k,
                "end_k": start_k + dur_k,
                "fx": mag_n * float(np.cos(ang)),
                "fy": mag_n * float(np.sin(ang)),
                "mag_n": round(mag_n, 3),
            })

        mujoco.mj_setConst(m, d)
        self.env.solver.reset(self.env.state_in)
        self.dr_info = {
            "dr_level": dr,
            "init_yaw_deg": round(float(np.rad2deg(init_yaw)), 2),
            "wrist_xy_mm": np.round(self.wrist_xy_offset * 1000.0, 3).tolist(),
            "init_tilt_deg": np.round(np.rad2deg(init_tilt), 2).tolist(),
            "handle_mu_scale": round(h_mu, 3),
            "hand_mu_scale": round(f_mu, 3),
            "thread_friction_nm": round(thread_f, 5),
            "tool_mass_scale": round(mass_scale, 3),
            "effort_scale": round(eff_scale, 3),
            "pushes": self.push_events,
        }
        return self.dr_info

    def _min_finger_handle_distance(self, f_idx: int) -> float:
        m, d = self.env.native, self.env.data
        best = 0.05
        for hg in self.finger_geoms[f_idx]:
            for tg in self.handle_geoms:
                val = mujoco.mj_geomDistance(m, d, hg, tg, best, None)
                if val < best:
                    best = float(val)
        return best

    def _apply_initial_pose_perturbation(self) -> None:
        """Apply synchronized yaw (screw + tool) and static wrist XY offset on the freshly reset state,
        backing off ONLY penetrating finger(s) gently so t=0 has zero interpenetration and zero slap impulse."""
        init_yaw = np.deg2rad(self.dr_info["init_yaw_deg"])
        tilt_x, tilt_y = np.deg2rad(self.dr_info["init_tilt_deg"])
        if (
            abs(init_yaw) < 1e-9
            and abs(tilt_x) < 1e-9
            and abs(tilt_y) < 1e-9
            and np.linalg.norm(self.wrist_xy_offset) < 1e-9
        ):
            self.init_hand_q = self.q_home.copy()
            return

        import newton

        q = self.env.state_in.joint_q.numpy().copy()
        # Update wrist X, Y initial position to match static mounting error
        q[self.env.wrist_q_indices[0]] = self.wrist_xy_offset[0]
        q[self.env.wrist_q_indices[1]] = self.wrist_xy_offset[1]

        # Update screw_theta (screw_z stays 0 because eq_data[0] shifted to -a1 * init_yaw)
        sq0 = self.newton_screw_q0
        tq0 = self.newton_tool_q0
        q[sq0 + 1] = init_yaw

        # Tool free joint in Newton uses [px, py, pz, qx, qy, qz, qw] (xyzw!)
        # Rotate tool around world -Z by init_yaw (matching screw_theta axis 0 0 -1)
        rot_yaw = Rotation.from_euler("z", -init_yaw)
        rot_tilt = Rotation.from_euler("xy", [tilt_x, tilt_y])
        rot_total = rot_tilt * rot_yaw
        tip_local = self.env.tip_local
        pos0 = q[tq0:tq0 + 3].copy()
        q[tq0:tq0 + 3] = pos0 + tip_local - rot_total.apply(tip_local)
        q[tq0 + 3:tq0 + 7] = rot_total.as_quat()

        # Per-finger strictly monotonic outward clearance polish using exact clearance gradient
        q_init_hand = self.q_home.copy()
        lo, hi = self.env.hand.limits[:, 0], self.env.hand.limits[:, 1]
        for _ in range(25):
            q[self.env.q_indices] = q_init_hand
            self.env.state_in.joint_q.assign(q)
            self.env.state_in.joint_qd.zero_()
            newton.eval_fk(self.env.model, self.env.state_in.joint_q, self.env.state_in.joint_qd, self.env.state_in)
            self.env.state_out.assign(self.env.state_in)
            self.env.solver._update_mjc_data(self.env.data, self.env.model, self.env.state_in)
            self.env.data.qacc_warmstart[:] = 0.0
            mujoco.mj_forward(self.env.native, self.env.data)
            changed = False
            for fi in range(5):
                d_cur = self._min_finger_handle_distance(fi)
                if d_cur < 0.0005:
                    step_vec = self.finger_open_dirs[fi]
                    if np.linalg.norm(step_vec) < 1e-9:
                        continue
                    q_try = np.clip(q_init_hand + 0.035 * step_vec, lo, hi)
                    if np.linalg.norm(q_try - q_init_hand) > 1e-6:
                        q_init_hand = q_try
                        changed = True
            if not changed:
                break

        self.init_hand_q = q_init_hand.copy()
        self.env.command = q_init_hand.copy()
        self.env.targets[self.env.q_indices] = q_init_hand
        self.env.targets[self.env.wrist_q_indices[0]] = self.wrist_xy_offset[0]
        self.env.targets[self.env.wrist_q_indices[1]] = self.wrist_xy_offset[1]
        self.env.wrist_command[0] = self.wrist_xy_offset[0]
        self.env.wrist_command[1] = self.wrist_xy_offset[1]
        self.env.control.joint_target_q.assign(self.env.targets)
        self.env.zero_screw = self.env.data.qpos[self.env.screw_q].copy()
        self.env._prev_tool_yaw = self.env._tool_yaw_rad()
        self.env._tool_cw_rad = 0.0

    def _finger_tactile_palm_forces(self) -> np.ndarray:
        """Non-privileged 3-axis fingertip tactile force vectors expressed in the robot palm frame (5 x 3 = 15D)."""
        m, d = self.env.native, self.env.data
        R_palm_T = d.xmat[self.palm_body].reshape(3, 3).T
        out = np.zeros((5, 3), dtype=np.float64)
        f6 = np.zeros(6, dtype=np.float64)
        for i in range(d.ncon):
            con = d.contact[i]
            b1, b2 = int(m.geom_bodyid[con.geom[0]]), int(m.geom_bodyid[con.geom[1]])
            if self.env.tool_body not in (b1, b2):
                continue
            other = b2 if b1 == self.env.tool_body else b1
            if other not in self.env.hand_bodies:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            if f6[0] <= 0.0:
                continue
            f_idx = self.body_finger_idx[other]
            if f_idx < 0:
                continue
            # Force acting ON the finger link in world frame, rotated into robot palm frame
            direction = 1.0 if b2 == other else -1.0
            world_f = direction * (con.frame.reshape(3, 3).T @ f6[:3])
            out[f_idx] += R_palm_T @ world_f
        return np.clip(out.reshape(-1) / 5.0, -4.0, 4.0)

    def _observe(self) -> list[float]:
        row = self.row
        q_ref, ph_id, ph = self._ref_at(self.tick)
        q_next, _, _ = self._ref_at(self.tick + 4)
        q_now = np.asarray(row["joint_position_rad"], dtype=np.float64)
        qd_now = np.asarray(row["joint_velocity_rad_s"], dtype=np.float64)
        loads = np.array([row["finger_normal_load_n"].get(f, 0.0) for f in FINGERS], dtype=np.float64)
        tac3 = self._finger_tactile_palm_forces()
        hf_now = float(row["hand_tool_normal_force_n"])
        if self.obs_noise_scale > 0.0:
            ns = self.obs_noise_scale
            q_now = q_now + self.extra_rng.normal(0.0, 0.004 * ns, size=20)
            qd_now = qd_now + self.extra_rng.normal(0.0, 0.04 * ns, size=20)
            loads = np.maximum(0.0, loads + self.extra_rng.normal(0.0, 0.12 * ns, size=5))
            tac3 = np.clip(tac3 + self.extra_rng.normal(0.0, (0.12 / 5.0) * ns, size=15), -4.0, 4.0)
            hf_now = max(0.0, hf_now + float(self.extra_rng.normal(0.0, 0.25 * ns)))

        ph_oh = np.zeros(7, dtype=np.float64)
        ph_oh[min(ph_id, 6)] = 1.0
        wz = float(row["wrist_position"][2]) if row.get("wrist_position") else 0.0
        dwz = wz - getattr(self, "_prev_wz", wz)
        self._prev_wz = wz

        obs = np.r_[
            q_now - self.q_home,                       # 20
            np.clip(qd_now / 3.0, -3.0, 3.0),          # 20
            (q_ref - q_now) * 4.0,                     # 20 (reference tracking error / impedance cue)
            (q_next - q_ref) * 4.0,                    # 20 (0.08 s reference lookahead)
            self.residual / max(self.res_max, 1e-6),   # 20 (current filtered residual in [-1, 1])
            np.clip(loads / 5.0, 0.0, 4.0),            # 5  (per-finger tactile normal loads)
            tac3,                                      # 15 (per-finger 3-axis tactile force in palm frame)
            np.clip(hf_now / 15.0, 0.0, 3.0),          # 1
            wz * 100.0,                                # 1  (proprioceptive wrist Z in cm)
            np.clip(dwz * 1000.0, -2.0, 2.0),          # 1  (wrist axial descent increment in mm/step)
            np.sin(2.0 * np.pi * ph),                  # 1
            np.cos(2.0 * np.pi * ph),                  # 1
            ph_oh,                                     # 7  (phases 0..5 + 6=initial_seat)
        ]  # Total = 132D strictly non-privileged proprioception + fingertip tactile!
        return obs.astype(np.float32).tolist()

    def reset(
        self,
        *,
        seed: int | None = None,
        dr_level: float | None = None,
        horizon: int | None = None,
        obs_noise_scale: float | None = None,
        sustained_load_scale: float | None = None,
    ):
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
            self.extra_rng = np.random.default_rng(int(seed) + 999999)
        if dr_level is not None:
            self.dr_level = float(dr_level)
        if horizon is not None:
            self.horizon = int(horizon)
        if obs_noise_scale is not None:
            self.obs_noise_scale = float(obs_noise_scale)
        if sustained_load_scale is not None:
            self.sustained_load_scale = float(sustained_load_scale)

        self.env.reset()
        self._apply_domain_randomization(self.dr_level)
        # Shift push event ticks by +n_seat so pushes fire at identical physical post-seat timestamps!
        for pe in self.push_events:
            pe["start_k"] += self.n_seat
            pe["end_k"] += self.n_seat
        # Optional sustained lateral side-load (pure XY, zero Z torque; sampled from extra_rng to keep base DR seeds identical!)
        if self.dr_level > 0.0 and self.sustained_load_scale > 0.0:
            n_sus = max(1, int(round(self.horizon / 450.0)))
            for s_i in range(n_sus):
                lo_k = self.n_seat + max(40, int((s_i + 0.15) * (self.horizon - 80) / n_sus))
                hi_k = self.n_seat + max(lo_k - self.n_seat + 10, int((s_i + 0.80) * (self.horizon - 80) / n_sus))
                sk = int(self.extra_rng.integers(lo_k, hi_k))
                mag = float(self.extra_rng.uniform(0.24, 0.45) * self.dr_level * self.sustained_load_scale)
                ang = float(self.extra_rng.uniform(0.0, 2.0 * np.pi))
                self.push_events.append({
                    "start_k": sk,
                    "end_k": sk + 22,  # 0.44 s sustained side-pull!
                    "fx": mag * float(np.cos(ang)),
                    "fy": mag * float(np.sin(ang)),
                    "mag_n": round(mag, 3),
                    "sustained": True,
                })
            self.dr_info["pushes"] = self.push_events

        self._apply_initial_pose_perturbation()

        # Precompute gentle blended seating reference (identical to v2 when a_res = 0!)
        backed_off = float(np.max(np.abs(self.init_hand_q - self.q_home))) > 1e-6
        self.seat_blend_cmds = []
        for sk, q_seat in enumerate(self.seat_cmds):
            if backed_off:
                blend = min(1.0, (sk + 1) / 10.0)
                self.seat_blend_cmds.append((1.0 - blend) * self.init_hand_q + blend * q_seat)
            else:
                self.seat_blend_cmds.append(q_seat.copy())

        self.row = self.env.observe()
        self.row["phase"] = "init"
        self.row["screw_theta_abs_rad"] = float(self.env.data.qpos[self.env.screw_q[1]])
        self.row["applied_push_xy_n"] = [0.0, 0.0]
        self.prelude_rows = [self.row]
        self.prelude_hand_cmds = []
        self.prelude_wrist_cmds = []

        self.tick = 0
        self.total_horizon = self.n_seat + self.horizon
        self.residual = np.zeros(20, dtype=np.float64)
        self._prev_wz = float(self.row["wrist_position"][2]) if self.row.get("wrist_position") else 0.0
        self.start_turns = float(self.row["screw_turns"])
        self.start_tool = float(self.row["tool_turns"])
        self.prev_turns = self.start_turns
        self.supported_turns = 0.0
        self.backward_turns = 0.0
        self.max_tilt = float(self.row["tool_tilt_deg"])
        self.max_tip_mm = float(np.linalg.norm(self.row["tip_slot_error_m"][:2]) * 1000.0)
        self.max_force = float(self.row["hand_tool_normal_force_n"])
        self.contact_loss_steps = 0
        self.pos_progress_earned = 0.0
        self.active_hand_steps = 0
        self.active_bit_steps = 0
        return self._observe(), self.dr_info

    def step(self, action, *, return_frame: bool = False):
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.residual = np.clip(self.res_alpha * self.residual + self.res_gain * act, -self.res_max, self.res_max)

        is_seating = self.tick < self.n_seat
        q_ref, ph_id, _ = self._ref_at(self.tick)
        q_target = np.clip(q_ref + self.residual, self.env.hand.limits[:, 0], self.env.hand.limits[:, 1])

        # Pure 1-DoF axial Z follow (static mounting XY error stays uncompensated; ZERO wrist yaw/pitch/roll!)
        if is_seating:
            wz = -0.0005
        else:
            wz = float(np.clip(float(self.row["screw_depth_m"]) - 0.0005, -0.032, 0.010))
        w_cmd = np.array([self.wrist_xy_offset[0], self.wrist_xy_offset[1], wz, 0.0, 0.0], dtype=np.float64)

        # Apply scheduled external lateral push impulse if active (pure XY force via Newton body_f, zero Z torque!)
        fx, fy = 0.0, 0.0
        for pe in self.push_events:
            if pe["start_k"] <= self.tick < pe["end_k"]:
                fx += pe["fx"]
                fy += pe["fy"]

        self.row = self.env.step(q_target, wrist=w_cmd, external_tool_xy_force_n=(fx, fy))
        self.row["screw_theta_abs_rad"] = float(self.env.data.qpos[self.env.screw_q[1]])

        phase_names = ("drive", "reset_ring", "reset_middle", "reset_index", "reset_thumb", "settle", "seat")
        self.row["phase"] = f"rl_{phase_names[min(ph_id, 6)]}"
        self.row["applied_push_xy_n"] = [fx, fy]
        self.tick += 1

        row = self.row
        turns_now = float(row["screw_turns"])
        if self.tick <= self.n_seat:
            # Strict AGENTS.md rule: initial seating rotation NEVER counts as learned turning progress!
            d_turn = 0.0
            supp_step = 0.0
            bwd_step = 0.0
            self.start_turns = turns_now
            self.start_tool = float(row["tool_turns"])
            self.prev_turns = turns_now
        else:
            d_turn = turns_now - self.prev_turns
            self.prev_turns = turns_now
            supp_step = float(row["supported_forward_turns"])
            bwd_step = max(0.0, -d_turn)
            self.supported_turns += supp_step
            self.backward_turns += bwd_step

        tilt = float(row["tool_tilt_deg"])
        tip_mm = float(np.linalg.norm(row["tip_slot_error_m"][:2]) * 1000.0)
        hf = float(row["hand_tool_normal_force_n"])
        self.max_tilt = max(self.max_tilt, tilt)
        self.max_tip_mm = max(self.max_tip_mm, tip_mm)
        self.max_force = max(self.max_force, hf)

        has_hand = row["hand_tool_contacts"] > 0
        has_bit = row["bit_slot_contacts"] > 0
        post_ticks = max(0, self.tick - self.n_seat)
        if not is_seating:
            if has_hand:
                self.active_hand_steps += 1
            if has_bit:
                self.active_bit_steps += 1
            coupled = has_hand and (True if self.disable_bit_contacts else has_bit)
            self.contact_loss_steps = 0 if coupled else self.contact_loss_steps + 1
        else:
            self.contact_loss_steps = 0

        fail_reason = None
        if not row["finite"] or any(row["numerical_warnings"]):
            fail_reason = "numerical_warning"
        elif tilt > 18.0:
            fail_reason = f"excessive_tilt_{tilt:.1f}deg"
        elif (not self.disable_bit_contacts) and tip_mm > 5.0:
            fail_reason = f"slot_disengaged_{tip_mm:.1f}mm"
        elif (not is_seating) and self.contact_loss_steps * self.env.dt >= 0.24:
            fail_reason = "contact_lost"
        elif hf > (120.0 if is_seating else 80.0):
            fail_reason = f"over_force_{hf:.1f}N"

        failed = fail_reason is not None
        truncated = (not failed) and (self.tick >= self.total_horizon)

        # Robustness-first physics-grounded reward with strict failure progress revocation (AGENTS.md!)
        prog_reward = 28.0 * supp_step
        self.pos_progress_earned += prog_reward
        bwd_pen = 30.0 * bwd_step
        tilt_pen = 0.05 * max(0.0, tilt - 1.5) + 0.06 * max(0.0, tilt - 6.0)
        tip_pen = 0.55 * max(0.0, tip_mm - 0.35)
        act_pen = 0.0004 * float(np.dot(act, act)) + 0.002 * float(np.dot(self.residual, self.residual))
        force_pen = 0.010 * max(0.0, hf - 22.0)
        n_loaded = sum(1 for v in row["finger_normal_load_n"].values() if v >= 0.05)
        opposed = row.get("thumb_opposition_cosine")
        opp_bonus = 0.015 if (opposed is not None and opposed < -0.35 and tilt < 6.0) else 0.0
        alive_bonus = (0.04 if tilt < 5.0 else (0.02 if tilt < 10.0 else 0.0)) if (n_loaded >= 2 and has_bit) else 0.0

        if failed:
            # Strict revocation + strong early/late failure deterrent: failing episode NEVER keeps positive progress!
            reward = -self.pos_progress_earned - 25.0
        else:
            reward = prog_reward - bwd_pen - tilt_pen - tip_pen - act_pen - force_pen + alive_bonus + opp_bonus

        net_turns = turns_now - self.start_turns
        net_tool = float(row["tool_turns"]) - self.start_tool
        info = {
            "net_turns": round(net_turns, 5),
            "net_tool_turns": round(net_tool, 5),
            "supported_forward_turns": round(self.supported_turns, 5),
            "backward_turns": round(self.backward_turns, 5),
            "elapsed_s": round(post_ticks * self.env.dt, 2),
            "total_elapsed_s": round(self.tick * self.env.dt, 2),
            "max_tilt_deg": round(self.max_tilt, 2),
            "max_tip_xy_mm": round(self.max_tip_mm, 3),
            "max_hand_force_n": round(self.max_force, 2),
            "hand_contact_fraction": round(self.active_hand_steps / max(1, post_ticks), 4),
            "bit_contact_fraction": round(self.active_bit_steps / max(1, post_ticks), 4),
            "failed": bool(failed),
            "fail_reason": fail_reason,
            "dr_info": self.dr_info,
        }
        out = [self._observe(), float(reward), bool(failed), bool(truncated), info]
        if return_frame:
            out.append(row)
            out.append(q_target.tolist())
            out.append(w_cmd.tolist())
        return out

    def replay_step(self, q_target, w_cmd) -> dict:
        """Direct open-loop command replay step (bypasses policy & reference completely) for exact replay audit."""
        fx, fy = 0.0, 0.0
        for pe in self.push_events:
            if pe["start_k"] <= self.tick < pe["end_k"]:
                fx += pe["fx"]
                fy += pe["fy"]
        self.row = self.env.step(
            np.asarray(q_target, dtype=np.float64),
            wrist=np.asarray(w_cmd, dtype=np.float64),
            external_tool_xy_force_n=(fx, fy),
        )
        self.row["screw_theta_abs_rad"] = float(self.env.data.qpos[self.env.screw_q[1]])
        self.tick += 1
        return self.row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--horizon", type=int, default=750)
    p.add_argument("--dr-level", type=float, default=1.0)
    p.add_argument("--residual-max", type=float, default=0.28)
    p.add_argument("--obs-noise", type=float, default=0.0)
    p.add_argument("--sustained-load", type=float, default=0.0)
    p.add_argument("--disable-bit-contacts", action="store_true")
    args = p.parse_args()

    with contextlib.redirect_stdout(sys.stderr):
        worker = PH2ResidualWorker(
            args.scene,
            args.scene_meta,
            args.reference,
            horizon_steps=args.horizon,
            residual_max_rad=args.residual_max,
            dr_level=args.dr_level,
            disable_bit_contacts=args.disable_bit_contacts,
            obs_noise_scale=args.obs_noise,
            sustained_load_scale=args.sustained_load,
        )

    for line in sys.stdin:
        msg = json.loads(line)
        cmd = msg["cmd"]
        with contextlib.redirect_stdout(sys.stderr):
            if cmd == "reset":
                obs, dr_info = worker.reset(
                    seed=msg.get("seed"),
                    dr_level=msg.get("dr_level"),
                    horizon=msg.get("horizon"),
                    obs_noise_scale=msg.get("obs_noise_scale"),
                    sustained_load_scale=msg.get("sustained_load_scale"),
                )
                resp = {"obs": obs, "dr_info": dr_info}
                if msg.get("return_prelude"):
                    resp["prelude_rows"] = worker.prelude_rows
                    resp["prelude_hand_cmds"] = [x.tolist() for x in worker.prelude_hand_cmds]
                    resp["prelude_wrist_cmds"] = [x.tolist() for x in worker.prelude_wrist_cmds]
            elif cmd == "step":
                resp = worker.step(msg["action"], return_frame=bool(msg.get("return_frame", False)))
            elif cmd == "replay_step":
                resp = worker.replay_step(msg["q_target"], msg["w_cmd"])
            elif cmd == "close":
                print(json.dumps({"ok": True}), flush=True)
                break
            else:
                raise ValueError(f"Unknown worker cmd: {cmd}")
        print(json.dumps(resp, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

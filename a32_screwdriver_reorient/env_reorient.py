"""Asymmetric Actor-Critic RL environment core, pure-proprioception obs builder, and anti-cheat reward for Demo 1.

Architecture guarantees:
  - Observation vector has flat shape `(CRITIC_OBS_DIM=196,) = [policy_obs (148D pure proprioception) | priv_obs (48D Critic)]`.
  - Policy observation (`obs[:148]`) uses STRICTLY noisy/biased joint encoders `(q, qd)`, tracking error, commanded targets,
    previous actions, joint delta history, and wrist/stage command/encoder scalars — ZERO tool pose, velocity, CoM,
    friction, or contact forces ever enter the Actor!
  - Action vector (`ACT_DIM=20`) outputs smoothed residual joint targets clamped strictly inside `SDK 2.0.0` safe bounds
    (`rad_to_sdk2_deg(q, strict=True)` float32-safe margin).
  - Stage 1 bounded wrist lift (`wrist_z <= 0.280 m`, `wrist_pitch 66 -> 30 deg`, zero `wrist_yaw`) smoothly transitions
    into Stage 2 (`nu = 20` frozen wrist) with ZERO teleportation of tool or hand.
  - Anti-cheat reward: purely contact-driven progress toward `evaluate_handoff_to_ph2()`, belly-pad quality bonus,
    `<= 4.0 N` gentle-force barrier, and strict failure progress revocation (dropping tool or snagging table revokes
    100% of prior positive progress plus `-25.0` penalty).
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from a32_knob_sim2real.hand_v12 import quat
from a32_knob_sim2real.sdk_v2 import (
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
)
from a32_screwdriver_reorient.scene_reorient import (
    COM_Z_DR_RANGE_M,
    STAGE1_LIFT_Z_M,
    STAGE1_PITCH_DELTA_RAD,
    ReorientPhysicsEnv,
    _flat_tool_pose,
    evaluate_handoff_to_ph2,
)


ACT_DIM: int = 20
POLICY_OBS_DIM: int = 148
PRIV_OBS_DIM: int = 48
CRITIC_OBS_DIM: int = POLICY_OBS_DIM + PRIV_OBS_DIM

RESIDUAL_MAX_RAD: float = 0.45
RESIDUAL_ALPHA: float = 0.65
RESIDUAL_GAIN: float = 0.1575  # steady-state gain = 0.1575 / (1 - 0.65) = 0.45 rad
HANDOFF_HOLD_STEPS_REQUIRED: int = 25  # 0.50 s continuous hold @ 50 Hz
STAGE1_PREAPPROACH_Z_M: float = 0.045


def normalize_q20(q20: np.ndarray, lo20: np.ndarray, hi20: np.ndarray) -> np.ndarray:
    span = np.maximum(hi20 - lo20, 1e-6)
    return np.clip(2.0 * (q20 - lo20) / span - 1.0, -1.5, 1.5)


def compute_sdk2_action_target_20(
    act20: np.ndarray,
    *,
    q_ref20: np.ndarray,
    res20_state: np.ndarray,
    urdf_lo20: np.ndarray,
    urdf_hi20: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map normalized 20D policy action `[-1, 1]` to smooth, strictly SDK-2.0.0-safe 20D joint targets (rad)."""
    act = np.clip(np.asarray(act20, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
    new_res = np.clip(RESIDUAL_ALPHA * res20_state + RESIDUAL_GAIN * act, -RESIDUAL_MAX_RAD, RESIDUAL_MAX_RAD)
    q_des = clamp_rad_for_sdk2(q_ref20 + new_res, urdf_lo20=urdf_lo20, urdf_hi20=urdf_hi20)
    # Strict float32 boundary check matching C++ `A3HandApi::setJointAnglesDeg` whole-frame validation.
    _ = rad_to_sdk2_deg(q_des, strict=True)
    return q_des, new_res


def build_pure_proprio_obs(
    *,
    q_meas20: np.ndarray,
    qd_meas20: np.ndarray,
    q_cmd20: np.ndarray,
    q_prev2_meas20: np.ndarray,
    prev_act20: np.ndarray,
    prev_prev_act20: np.ndarray,
    lo20: np.ndarray,
    hi20: np.ndarray,
    stage: int,
    wrist_q_meas2: np.ndarray,
    wrist_cmd2: np.ndarray,
    lift_progress: float,
    ep_time_frac: float,
) -> np.ndarray:
    """Build strictly 148D non-privileged Actor observation (encoders, commands, action history, stage clock ONLY)."""
    q_n = normalize_q20(q_meas20, lo20, hi20)
    qd_n = np.clip(qd_meas20 / 6.0, -5.0, 5.0)
    q_err = np.clip((q_cmd20 - q_meas20) / 0.5, -5.0, 5.0)
    q_cmd_n = normalize_q20(q_cmd20, lo20, hi20)
    q_delta = np.clip((q_meas20 - q_prev2_meas20) / 0.3, -5.0, 5.0)

    wz_m = float(wrist_q_meas2[0]) / 0.28 if len(wrist_q_meas2) >= 2 else 1.0
    wp_m = float(wrist_q_meas2[1]) / 0.80 if len(wrist_q_meas2) >= 2 else (STAGE1_PITCH_DELTA_RAD / 0.80)
    wz_c = float(wrist_cmd2[0]) / 0.28 if len(wrist_cmd2) >= 2 else 1.0
    wp_c = float(wrist_cmd2[1]) / 0.80 if len(wrist_cmd2) >= 2 else (STAGE1_PITCH_DELTA_RAD / 0.80)
    scalars = np.array(
        [
            1.0 if stage == 1 else 0.0,
            1.0 if stage == 2 else 0.0,
            wz_m,
            wp_m,
            wz_c,
            wp_c,
            float(np.clip(lift_progress, 0.0, 1.0)),
            float(np.clip(ep_time_frac, 0.0, 1.0)),
        ],
        dtype=np.float64,
    )
    prop = np.concatenate([q_n, qd_n, q_err, q_cmd_n, prev_act20, prev_prev_act20, q_delta, scalars])
    if prop.shape != (POLICY_OBS_DIM,):
        raise ValueError(f"Expected POLICY_OBS_DIM={POLICY_OBS_DIM}, got {prop.shape}")
    return np.clip(prop, -20.0, 20.0).astype(np.float32)


class ReorientRewardTracker:
    """Anti-cheat contact-driven reward with strict failure progress revocation."""

    def __init__(self) -> None:
        self.reset()

    def reset(self, *, init_tool_z_m: float = 0.01726, init_cos_align: float = 0.0) -> None:
        self.earned_pos_reward: float = 0.0
        self.prev_tool_z_m: float = float(init_tool_z_m)
        self.prev_cos_align: float = float(init_cos_align)
        self.hold_steps: int = 0

    def compute(
        self,
        *,
        stage: int,
        tool_z_m: float,
        cos_align: float,
        handoff: dict[str, Any],
        finger_forces_n: np.ndarray,
        hand_tool_contacts: int,
        hand_table_contacts: int,
        tool_table_contacts: int,
        act20: np.ndarray,
        prev_act20: np.ndarray,
        prev_prev_act20: np.ndarray,
        all_finite: bool,
        lifted_once: bool,
    ) -> tuple[float, bool, bool, str]:
        """Compute step reward and termination; any drop/failure revokes 100% of prior positive progress."""
        forces = np.asarray(finger_forces_n, dtype=np.float64).reshape(5)
        max_f = float(np.max(forces))
        n_belly = int(handoff["belly_pad_digits"])
        thumb_opp = bool(handoff["thumb_opposed"])
        grip_z_mm = handoff["grip_z_tool_mm"]
        tip_z_mm = float(handoff["blade_tip_z_mm"])

        # Genuine contact-gated progress (never reward free bounce or non-contact motion)
        supported = hand_tool_contacts >= 2 and n_belly >= 2
        dz_tool = float(tool_z_m) - self.prev_tool_z_m
        d_align = float(cos_align) - self.prev_cos_align
        self.prev_tool_z_m = float(tool_z_m)
        self.prev_cos_align = float(cos_align)

        if stage == 1:
            capture_rew = 0.35 if (thumb_opp and n_belly >= 3) else (0.12 if supported else 0.0)
            lift_rew = 18.0 * max(0.0, dz_tool) if supported else 0.0
            align_rew = 0.0
            grip_band_rew = 0.0
        else:
            capture_rew = 0.40 if (thumb_opp and n_belly >= 3) else (0.10 if supported else 0.0)
            lift_rew = 0.0
            align_rew = 12.0 * max(0.0, d_align) - 4.0 * max(0.0, -d_align) if supported else 0.0
            align_rew += 0.35 * max(0.0, float(cos_align)) if supported else 0.0
            if grip_z_mm is not None and math.isfinite(float(grip_z_mm)):
                grip_band_rew = 0.30 * math.exp(-(((float(grip_z_mm) - 146.0) / 15.0) ** 2))
            else:
                grip_band_rew = 0.0

        # <= 4.0 N hardware-safe gentle-force barrier
        exc_soft = np.maximum(0.0, forces - 3.5)
        exc_hard = np.maximum(0.0, forces - 4.0)
        force_pen = min(
            3.5,
            0.35 * float(np.sum(exc_soft)) + 0.30 * float(np.sum(np.minimum(exc_hard, 5.0) ** 2)),
        )
        table_pen = 0.25 if hand_table_contacts > 0 else 0.0

        da = act20 - prev_act20
        dda = act20 - 2.0 * prev_act20 + prev_prev_act20
        smooth_pen = 0.02 * float(np.dot(da, da)) + 0.01 * float(np.dot(dda, dda))

        reward = capture_rew + lift_rew + align_rew + grip_band_rew - force_pen - table_pen - smooth_pen

        # Handoff hold progression in Stage 2
        if stage == 2 and bool(handoff["handoff_ready"]):
            self.hold_steps += 1
            reward += 1.25
        else:
            self.hold_steps = 0

        if reward > 0.0:
            self.earned_pos_reward += reward

        # Failure / drop detection -> STRICT PROGRESS REVOCATION
        dropped_after_lift = (stage == 2 or lifted_once) and (
            tip_z_mm < 15.0 or (tool_table_contacts > 0 and hand_tool_contacts == 0)
        )
        over_force_abort = max_f > 25.0
        bad_physics = (not all_finite) or over_force_abort or dropped_after_lift

        if bad_physics:
            reason = "non_finite" if not all_finite else ("over_force" if over_force_abort else "tool_dropped")
            # Revoke 100% of prior positive progress plus explicit failure penalty!
            reward -= self.earned_pos_reward + 25.0
            self.earned_pos_reward = 0.0
            return float(reward), True, False, reason

        if stage == 2 and self.hold_steps >= HANDOFF_HOLD_STEPS_REQUIRED:
            reward += 40.0
            return float(reward), True, True, "handoff_complete"

        return float(reward), False, False, "running"


class A32ReorientRLEnv:
    """Single-instance Newton 1.9 / SolverMuJoCo Asymmetric Actor-Critic RL environment for Demo 1."""

    def __init__(
        self,
        scene_meta_path: Path,
        *,
        stage_mode: str = "full",
        episode_seconds: float = 12.0,
        dr_level: float = 0.0,
    ):
        if stage_mode not in ("full", "stage2_only"):
            raise ValueError(f"Invalid stage_mode={stage_mode!r}; expected 'full' or 'stage2_only'")
        self.meta_path = Path(scene_meta_path)
        self.meta = json.loads(self.meta_path.read_text())
        self.stage_mode = stage_mode
        self.hand_side = str(self.meta["hand_side"])
        self.include_stage1_wrist = bool(self.meta["include_stage1_wrist"])
        if stage_mode == "full" and not self.include_stage1_wrist:
            raise ValueError("stage_mode='full' requires scene_meta with include_stage1_wrist=True")
        if stage_mode == "stage2_only" and self.include_stage1_wrist:
            raise ValueError("stage_mode='stage2_only' requires fixed-wrist scene_stage2_meta.json (nu=20)")

        self.sim = ReorientPhysicsEnv(self.meta)
        self.dt = self.sim.dt
        self.episode_seconds = float(episode_seconds)
        self.max_steps = int(round(self.episode_seconds / self.dt))
        self.dr_level = float(dr_level)

        self.lo20 = np.maximum(self.sim.hand.limits[:, 0], SDK2_SAFE_LOWER_RAD_20)
        self.hi20 = np.minimum(self.sim.hand.limits[:, 1], SDK2_SAFE_UPPER_RAD_20)
        self.rng = np.random.default_rng(0)
        self.reward_tracker = ReorientRewardTracker()

        self.stage = 1 if stage_mode == "full" else 2
        self.lifted_once = stage_mode == "stage2_only"
        self.steps = 0
        self.res20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_act20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_prev_act20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.q_cmd20 = self.sim.open_q.copy()
        self.q_bias20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.wrist_target2 = np.array([STAGE1_PREAPPROACH_Z_M, 0.0], dtype=np.float64)
        self.stage1_phase = "approach"
        self.capture_steps = 0
        self.act_delay_steps = 0
        self.obs_delay_steps = 0
        self.act_queue: deque[np.ndarray] = deque()
        self.obs_meas_queue: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self.q_hist: deque[np.ndarray] = deque(maxlen=3)
        self.dr_info: dict[str, Any] = {}
        self.stats: dict[str, Any] = {}

    def _noisy_proprio(self, raw: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        q20 = raw["q_hand_rad"].copy()
        qd20 = self.sim.data.qvel[self.sim.native_hand_dof].copy()
        if self.dr_level > 0.0:
            q20 = q20 + self.q_bias20 + self.rng.normal(0.0, 0.004 * self.dr_level, size=20)
            qd20 = qd20 + self.rng.normal(0.0, 0.08 * self.dr_level, size=20)
        return q20, qd20

    def _priv_obs(self, raw: dict[str, Any], handoff: dict[str, Any]) -> np.ndarray:
        q_wxyz = raw["tool_quat_wxyz"]
        rot_t = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
        waist_world = raw["tool_pos_m"] + rot_t.apply(np.array([0.0, 0.0, 0.146]))
        pos_rel = (waist_world - raw["palm_pos_m"]) / 0.25
        tool_z_w = rot_t.apply(np.array([0.0, 0.0, 1.0]))
        tip_z = float(raw["blade_tip_z_m"]) / 0.25
        axis_err_rad = math.radians(float(handoff["axis_err_deg"])) / math.pi
        pose_8 = np.concatenate([pos_rel, tool_z_w, [tip_z, axis_err_rad]])

        vel_6 = np.concatenate([raw["tool_lin_vel_mps"] / 0.5, raw["tool_ang_vel_rps"] / 5.0])

        f5 = raw["finger_forces_n"] / 5.0
        bp5 = raw["belly_pad_contact_mask"].astype(np.float64)
        gz = 0.0 if handoff["grip_z_tool_mm"] is None else (float(handoff["grip_z_tool_mm"]) - 146.0) / 40.0
        n_con = np.array(
            [
                min(int(raw["hand_tool_contacts"]), 10) / 10.0,
                min(int(raw["hand_table_contacts"]), 5) / 5.0,
                min(int(raw["tool_table_contacts"]), 5) / 5.0,
            ],
            dtype=np.float64,
        )
        con_14 = np.concatenate([f5, bp5, [gz], n_con])

        pad_rel_15 = ((raw["pad_world_m"] - waist_world[None, :]) / 0.10).ravel()

        dr = self.dr_info
        dr_5 = np.array(
            [
                (float(dr.get("com_z_mm", 130.9)) - 130.9) / 15.0,
                float(dr.get("mass_kg", 0.065)) / 0.065 - 1.0,
                float(dr.get("mu_scale", 1.0)) - 1.0,
                float(self.act_delay_steps) / 2.0,
                float(self.obs_delay_steps),
            ],
            dtype=np.float64,
        )

        priv = np.concatenate([pose_8, vel_6, con_14, pad_rel_15, dr_5])
        if priv.shape != (PRIV_OBS_DIM,):
            raise ValueError(f"Expected PRIV_OBS_DIM={PRIV_OBS_DIM}, got {priv.shape}")
        return np.clip(priv, -20.0, 20.0).astype(np.float32)

    def _build_obs(self, raw: dict[str, Any], handoff: dict[str, Any]) -> np.ndarray:
        q20_m, qd20_m = self._noisy_proprio(raw)
        self.obs_meas_queue.append((q20_m, qd20_m))
        if len(self.obs_meas_queue) > self.obs_delay_steps + 1:
            self.obs_meas_queue.popleft()
        q20_obs, qd20_obs = self.obs_meas_queue[0]
        self.q_hist.append(q20_obs.copy())
        q_prev2 = self.q_hist[0]

        lift_prog = (
            float(np.clip(self.sim.current_wrist_cmd[0] / STAGE1_LIFT_Z_M, 0.0, 1.0))
            if self.include_stage1_wrist
            else 1.0
        )
        prop = build_pure_proprio_obs(
            q_meas20=q20_obs,
            qd_meas20=qd20_obs,
            q_cmd20=self.q_cmd20,
            q_prev2_meas20=q_prev2,
            prev_act20=self.prev_act20,
            prev_prev_act20=self.prev_prev_act20,
            lo20=self.lo20,
            hi20=self.hi20,
            stage=self.stage,
            wrist_q_meas2=raw["wrist_q"],
            wrist_cmd2=self.sim.current_wrist_cmd,
            lift_progress=lift_prog,
            ep_time_frac=float(self.steps) / max(float(self.max_steps), 1.0),
        )
        priv = self._priv_obs(raw, handoff)
        full = np.concatenate([prop, priv])
        if full.shape != (CRITIC_OBS_DIM,):
            raise ValueError(f"Expected CRITIC_OBS_DIM={CRITIC_OBS_DIM}, got {full.shape}")
        return full

    def _evaluate_handoff(self, raw: dict[str, Any]) -> dict[str, Any]:
        return evaluate_handoff_to_ph2(
            tool_quat_wxyz=raw["tool_quat_wxyz"],
            blade_tip_z_m=raw["blade_tip_z_m"],
            tool_lin_vel_mps=raw["tool_lin_vel_mps"],
            tool_ang_vel_rps=raw["tool_ang_vel_rps"],
            finger_forces_n=raw["finger_forces_n"],
            belly_pad_contact_mask=raw["belly_pad_contact_mask"],
            contact_z_tool_m=raw["belly_pad_contact_z_tool_m"],
            q20_cmd_rad=self.q_cmd20,
            hand_side=self.hand_side,
            source_side=self.hand_side,
            is_mirrored_copy=False,
            require_contact=True,
        )

    def reset(self, seed: int | None = None, *, dr_level: float | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        if dr_level is not None:
            self.dr_level = float(dr_level)

        dr = self.dr_level
        com_z_m = 0.1309
        mass_kg = 0.065
        mu_scale = 1.0
        tool_pos_m = None
        tool_quat_wxyz = None

        if dr > 0.0:
            com_lo = 0.1309 - dr * (0.1309 - COM_Z_DR_RANGE_M[0])
            com_hi = 0.1309 + dr * (COM_Z_DR_RANGE_M[1] - 0.1309)
            com_z_m = float(self.rng.uniform(com_lo, com_hi))
            mass_kg = float(np.clip(0.065 + dr * self.rng.uniform(-0.010, 0.060), 0.055, 0.125))
            mu_scale = float(np.clip(1.0 + dr * self.rng.uniform(-0.35, 0.35), 0.60, 1.40))
            self.q_bias20 = self.rng.uniform(-0.004 * dr, 0.004 * dr, size=20)
            p_d2 = min(0.25, 0.20 * dr)
            p_d1 = min(0.45, 0.45 * dr)
            self.act_delay_steps = int(self.rng.choice([0, 1, 2], p=[max(0.0, 1.0 - p_d1 - p_d2), p_d1, p_d2]))
            self.obs_delay_steps = int(self.rng.random() < min(0.50, 0.45 * dr))
            if self.stage_mode == "full":
                yaw_deg = float(self.rng.uniform(-10.0 * dr, 10.0 * dr))
                dx_m = float(self.rng.uniform(-0.006 * dr, 0.006 * dr))
                dy_m = float(self.rng.uniform(-0.006 * dr, 0.006 * dr))
                base_pos, base_rot = _flat_tool_pose(z_offset_m=0.001)
                rot_dr = Rotation.from_euler("z", math.radians(yaw_deg)) * base_rot
                waist_w = np.array([dx_m, dy_m, base_pos[2]], dtype=np.float64)
                tool_pos_m = waist_w - rot_dr.apply(np.array([0.0, 0.0, 0.145], dtype=np.float64))
                tool_quat_wxyz = quat(rot_dr)
        else:
            self.q_bias20.fill(0.0)
            self.act_delay_steps = 0
            self.obs_delay_steps = 0

        self.dr_info = {
            "dr_level": round(dr, 3),
            "com_z_mm": round(com_z_m * 1000.0, 2),
            "mass_kg": round(mass_kg, 4),
            "mu_scale": round(mu_scale, 3),
            "act_delay_steps": self.act_delay_steps,
            "obs_delay_steps": self.obs_delay_steps,
        }

        if self.stage_mode == "full":
            self.stage = 1
            self.lifted_once = False
            self.stage1_phase = "approach"
            self.capture_steps = 0
            init_q = self.sim.open_q.copy()
            init_w = np.array([STAGE1_PREAPPROACH_Z_M, 0.0], dtype=np.float64)
            self.wrist_target2 = init_w.copy()
        else:
            self.stage = 2
            self.lifted_once = True
            self.stage1_phase = "stage2"
            self.capture_steps = 0
            init_q = self.sim.stage2_q.copy()
            init_w = None

        raw = self.sim.reset(
            hand_q=init_q,
            wrist_q=init_w,
            tool_pos_m=tool_pos_m,
            tool_quat_wxyz=tool_quat_wxyz,
            com_z_m=com_z_m,
            mass_kg=mass_kg,
        )
        if mu_scale != 1.0:
            for g in self.sim.tool_geoms + self.sim.hand_collision_geoms:
                self.sim.native.geom_friction[g, 0] = self.sim.nom_geom_friction[g, 0] * mu_scale

        self.steps = 0
        self.res20.fill(0.0)
        self.prev_act20.fill(0.0)
        self.prev_prev_act20.fill(0.0)
        self.q_cmd20 = init_q.copy()
        self.act_queue = deque([init_q.copy() for _ in range(self.act_delay_steps + 1)])
        q20_m, qd20_m = self._noisy_proprio(raw)
        self.obs_meas_queue = deque([(q20_m, qd20_m) for _ in range(self.obs_delay_steps + 1)])
        self.q_hist = deque([q20_m.copy(), q20_m.copy(), q20_m.copy()], maxlen=3)

        rot0 = Rotation.from_quat([raw["tool_quat_wxyz"][1], raw["tool_quat_wxyz"][2], raw["tool_quat_wxyz"][3], raw["tool_quat_wxyz"][0]])
        cos0 = float(np.dot(rot0.apply([0.0, 0.0, -1.0]), [0.0, 0.0, -1.0]))
        self.reward_tracker.reset(init_tool_z_m=float(raw["tool_pos_m"][2]), init_cos_align=cos0)
        self.stats = {
            "max_f_n": 0.0,
            "steps_le_4N": 0,
            "reached_stage2": self.stage == 2,
            "min_axis_err_deg": 180.0,
            "max_hold_steps": 0,
            "dr_info": dict(self.dr_info),
        }
        handoff = self._evaluate_handoff(raw)
        return self._build_obs(raw, handoff)

    def _update_stage1_wrist_schedule(self, raw: dict[str, Any]) -> np.ndarray | None:
        """Smooth, non-teleporting bounded Stage 1 lift schedule (zero wrist_yaw) transitioning monotonically to Stage 2."""
        if not self.include_stage1_wrist or self.stage == 2:
            return None

        if self.stage1_phase == "approach":
            # Smoothly descend from pre-approach standoff (45 mm) to tabletop grasp height (0 mm)
            self.wrist_target2 = np.array([0.0, 0.0], dtype=np.float64)
            if float(raw["wrist_q"][0]) <= 0.008:
                self.stage1_phase = "capture"
        elif self.stage1_phase == "capture":
            self.wrist_target2 = np.array([0.0, 0.0], dtype=np.float64)
            if int(raw["hand_tool_contacts"]) >= 2 and int(np.sum(raw["belly_pad_contact_mask"])) >= 2:
                self.capture_steps += 1
            else:
                self.capture_steps = max(0, self.capture_steps - 1)
            # Begin smooth bounded lift once handle is captured for >= 0.12 s (6 steps)
            if self.capture_steps >= 6:
                self.stage1_phase = "lift"
        elif self.stage1_phase == "lift":
            self.wrist_target2 = np.array([STAGE1_LIFT_Z_M, STAGE1_PITCH_DELTA_RAD], dtype=np.float64)
            if float(raw["wrist_q"][0]) >= 0.12:
                self.lifted_once = True
            if (
                float(raw["wrist_q"][0]) >= STAGE1_LIFT_Z_M - 0.005
                and float(raw["wrist_q"][1]) >= STAGE1_PITCH_DELTA_RAD - 0.03
            ):
                self.stage = 2
                self.stage1_phase = "stage2"
                self.stats["reached_stage2"] = True
                return None

        return self.wrist_target2.copy()

    def step(self, action20: np.ndarray, *, full_info: bool = False) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action20, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
        q_ref = self.sim.stage1_q if self.stage == 1 else self.sim.stage2_q
        q_des20, self.res20 = compute_sdk2_action_target_20(
            act,
            q_ref20=q_ref,
            res20_state=self.res20,
            urdf_lo20=self.sim.hand.limits[:, 0],
            urdf_hi20=self.sim.hand.limits[:, 1],
        )
        self.act_queue.append(q_des20)
        q_applied20 = self.act_queue.popleft()
        self.q_cmd20 = q_des20.copy()

        raw_prev = self.sim.observe()
        w_target = self._update_stage1_wrist_schedule(raw_prev)
        raw = self.sim.step(q_applied20, wrist_target_2d=w_target, stage=self.stage)
        self.steps += 1

        handoff = self._evaluate_handoff(raw)
        rot_t = Rotation.from_quat([raw["tool_quat_wxyz"][1], raw["tool_quat_wxyz"][2], raw["tool_quat_wxyz"][3], raw["tool_quat_wxyz"][0]])
        cos_align = float(np.dot(rot_t.apply([0.0, 0.0, -1.0]), [0.0, 0.0, -1.0]))

        reward, terminated, success, reason = self.reward_tracker.compute(
            stage=self.stage,
            tool_z_m=float(raw["tool_pos_m"][2]),
            cos_align=cos_align,
            handoff=handoff,
            finger_forces_n=raw["finger_forces_n"],
            hand_tool_contacts=int(raw["hand_tool_contacts"]),
            hand_table_contacts=int(raw["hand_table_contacts"]),
            tool_table_contacts=int(raw["tool_table_contacts"]),
            act20=act,
            prev_act20=self.prev_act20,
            prev_prev_act20=self.prev_prev_act20,
            all_finite=bool(raw["all_finite"]),
            lifted_once=self.lifted_once,
        )

        truncated = False
        if not terminated and self.steps >= self.max_steps:
            truncated = True
            reason = "timeout"

        max_f = float(np.max(raw["finger_forces_n"]))
        self.stats["max_f_n"] = max(self.stats["max_f_n"], max_f)
        if max_f <= 4.0:
            self.stats["steps_le_4N"] += 1
        self.stats["min_axis_err_deg"] = min(self.stats["min_axis_err_deg"], float(handoff["axis_err_deg"]))
        self.stats["max_hold_steps"] = max(self.stats["max_hold_steps"], int(self.reward_tracker.hold_steps))

        self.prev_prev_act20 = self.prev_act20.copy()
        self.prev_act20 = act.copy()
        obs = self._build_obs(raw, handoff)

        info: dict[str, Any] = {}
        if terminated or truncated or full_info:
            info = {
                "success": bool(success),
                "reason": reason,
                "stage": int(self.stage),
                "stage1_phase": self.stage1_phase,
                "reached_stage2": bool(self.stats["reached_stage2"]),
                "time_s": round(float(raw["time_s"]), 3),
                "axis_err_deg": float(handoff["axis_err_deg"]),
                "min_axis_err_deg": round(float(self.stats["min_axis_err_deg"]), 3),
                "grip_z_tool_mm": handoff["grip_z_tool_mm"],
                "belly_pad_digits": int(handoff["belly_pad_digits"]),
                "blade_tip_z_mm": float(handoff["blade_tip_z_mm"]),
                "max_f_n": round(float(self.stats["max_f_n"]), 3),
                "pct_le_4N": round(float(self.stats["steps_le_4N"]) / max(self.steps, 1), 4),
                "max_hold_steps": int(self.stats["max_hold_steps"]),
                "handoff_ready": bool(handoff["handoff_ready"]),
                "hand_side": self.hand_side,
                "dr_level": round(self.dr_level, 3),
            }
        return obs, float(reward), terminated, truncated, info

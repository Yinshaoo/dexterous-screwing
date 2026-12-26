"""High-throughput Newton/MuJoCo Sim-to-Real Asymmetric Actor-Critic RL worker for Fixed-Wrist Single-Knob Screwing.

Strict Sim-to-Real design:
  - Returns flat observation `[actor_obs | priv_obs (43D training-only Critic)]`:
      * `no_tactile` (default): `240D = 197D pure proprioception + 43D privileged`.
      * `with_tactile`: `276D = 197D proprioception + 36D SDK 2.0.0 kFunTouchData (0x04) 6-slot skin tactile DR proxy + 43D privileged`.
  - Proprioception (first 197D) uses STRICTLY noisy/biased joint encoders `(q, qd)`, tracking error `(q_cmd - q_meas)`,
    previous action, and internal gait phase clock — with optional action latency (0..2 steps) & obs latency (0..1 step)!
  - ZERO wrist actuators (`nu == 20`), ZERO privileged wrist Z tracking, ZERO knob actuators, ZERO external forces!
  - Strong per-finger 3D force barrier keeping >= 90% of time <= 4.0 N (audited at BOTH 50 Hz AND 500 Hz substep peaks!)
    and 0.00 N board collision!
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np

from a32_knob_sim2real.sdk_v2 import SDK2_SAFE_LOWER_RAD_20, SDK2_SAFE_UPPER_RAD_20

from a32_knob_sim2real.gait_math import (
    ACT_DIM,
    BASE_FREQ_HZ,
    BLEND_STEPS,
    POLICY_OBS_DIM,
    PRIV_OBS_DIM,
    TACTILE_SIM_FORCE_FULL_SCALE_N,
    ProprioceptionHistory,
    compute_residual_target_20,
    obs_dims_for_modality,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    VALID_MODALITIES,
    TactileDRParams,
    TactileLatencyBuffer,
    TactileProxyConfig,
    apply_tactile_dr,
    assemble_actor_observation,
    sample_tactile_dr_params,
)


class A32Sim2RealRLCore:
    """Single-instance fixed-wrist Newton/MuJoCo Sim-to-Real Residual RL core."""

    def __init__(
        self,
        scene_meta_path: Path,
        *,
        gait_ref_path: Path | None = None,
        episode_seconds: float = 20.0,
        goal_turns: float = 10.5,
        dr_level: float = 0.0,
        polish_mode: bool = False,
        obs_modality: str = MODALITY_NO_TACTILE,
        enable_external_pushes: bool = False,
        enable_per_joint_pd_backlash_dr: bool = False,
        enable_fingertip_compliance_dr: bool = False,
        enable_sticky_thread_dr: bool = False,
    ):
        if obs_modality not in VALID_MODALITIES:
            raise ValueError(f"Invalid obs_modality={obs_modality!r}; expected one of {VALID_MODALITIES}")
        self.obs_modality = str(obs_modality)
        self.enable_external_pushes = bool(enable_external_pushes)
        self.enable_per_joint_pd_backlash_dr = bool(enable_per_joint_pd_backlash_dr)
        self.enable_fingertip_compliance_dr = bool(enable_fingertip_compliance_dr)
        self.enable_sticky_thread_dr = bool(enable_sticky_thread_dr)
        self._push_events: list[dict] = []
        self.policy_obs_dim, self.critic_obs_dim = obs_dims_for_modality(self.obs_modality)
        self.tactile_cfg = TactileProxyConfig()
        self.tactile_dr_params = TactileDRParams.nominal()
        self.tactile_latency_buf = TactileLatencyBuffer(max_delay_steps=8)

        self.meta = json.loads(scene_meta_path.read_text())
        gait_path = gait_ref_path or (scene_meta_path.parent / "tripod_gait_sim2real.json")
        self.gait = json.loads(gait_path.read_text())
        self.knots12 = np.asarray(self.gait["knots_12"], dtype=np.float64)

        from a32_knob_sim2real.env_sim2real import A32KnobSim2RealEnv
        self.sim = A32KnobSim2RealEnv(self.meta, allow_external_pushes=self.enable_external_pushes)
        self.dt = self.sim.dt
        self.episode_seconds = float(episode_seconds)
        self.max_steps = int(round(self.episode_seconds / self.dt))
        self.goal_turns = float(goal_turns)
        self.dr_level = float(dr_level)
        self.polish_mode = bool(polish_mode)

        self.q_start20 = self.sim.start_q.copy()
        self.q_rl_curled8 = self.q_start20[12:].copy()
        flex_floor = np.asarray(self.meta["physics"]["natural_flexion_floor_rad"], dtype=np.float64)
        self.lower12 = np.maximum(np.maximum(self.sim.hand.limits[:12, 0], SDK2_SAFE_LOWER_RAD_20[:12]), flex_floor)
        self.upper12 = np.minimum(self.sim.hand.limits[:12, 1], SDK2_SAFE_UPPER_RAD_20[:12]).copy()

        self.hist = ProprioceptionHistory(self.lower12, self.upper12)
        self.rng = np.random.default_rng(0)

        self.prev_act13 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_prev_act13 = np.zeros(ACT_DIM, dtype=np.float64)
        self.res12 = np.zeros(12, dtype=np.float64)
        self.phi = 0.0
        self.freq_hz = BASE_FREQ_HZ
        self.q_cmd20 = self.q_start20.copy()
        self.q_bias12 = np.zeros(12, dtype=np.float64)
        self.act_delay_steps = 0
        self.obs_delay_steps = 0
        self.act_queue: deque[np.ndarray] = deque()
        self.obs_meas_queue: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self.tau_ema = np.zeros(3, dtype=np.float64)

        self.steps = 0
        self.prev_turns = 0.0
        self.earned_pos_reward = 0.0
        self.init_yaw_deg = 0.0
        self.stats: dict = {}

    def _noisy_proprio(self, raw: dict) -> tuple[np.ndarray, np.ndarray]:
        q12 = raw["hand_q"][:12].copy()
        qd12 = raw["hand_qd"][:12].copy()
        if self.dr_level > 0.0:
            q12 = q12 + self.q_bias12 + self.rng.normal(0.0, 0.003 * self.dr_level, size=12)
            qd12 = qd12 + self.rng.normal(0.0, 0.12 * self.dr_level, size=12)
        return q12, qd12

    def _priv_obs(self, raw: dict) -> np.ndarray:
        theta = float(raw["screw_theta_rad"])
        knob_kin = np.array([
            math.sin(theta),
            math.cos(theta),
            math.sin(6.0 * theta),
            math.cos(6.0 * theta),
            float(raw["screw_omega_rad_s"]) / 15.0,
            float(raw["screw_z_m"]) / 0.013,
            float(raw["screw_vz_m_s"]) / 0.015,
            float(raw["pitch_residual_m"]) / 0.0005,
            float(raw["net_turns"]) / max(self.goal_turns, 1.0),
        ], dtype=np.float64)  # 9

        f_feat = np.zeros((3, 4), dtype=np.float64)
        for j in range(3):
            f_feat[j, :3] = raw["finger_force_world"][j] / 5.0
            f_feat[j, 3] = float(raw["finger_force_norm_n"][j]) / 5.0
        board_f = np.array([float(raw["board_force_n"]) / 5.0], dtype=np.float64)  # 1
        pad_rel = (raw["pad_rel_knob_m"] / 0.025).ravel()  # 9

        t_sum = float(np.sum(self.tau_ema))
        tau_sh = (self.tau_ema / t_sum) if t_sum > 1e-6 else np.zeros(3, dtype=np.float64)  # 3

        dr = self.sim.dr_info
        off = dr["offset_xyz_mm"]
        dr_vec = np.array([
            off[0] / 4.0,
            off[1] / 4.0,
            off[2] / 2.5,
            float(dr["mount_rpy_deg"][2]) / 5.0,
            float(dr["head_mu_scale"]) - 1.0,
            float(dr["thread_friction_nm"]) / 0.010,
            float(dr["kp_scale"]) - 1.0,
            float(dr["effort_scale"]) - 1.0,
            float(self.act_delay_steps + self.obs_delay_steps) / 3.0,
        ], dtype=np.float64)  # 9

        priv = np.concatenate([knob_kin, f_feat.ravel(), board_f, pad_rel, tau_sh, dr_vec])
        assert priv.shape == (PRIV_OBS_DIM,)
        return np.clip(priv, -20.0, 20.0).astype(np.float32)

    def _build_obs(self, raw: dict, *, push_history: bool = True) -> np.ndarray:
        q12_m, qd12_m = self._noisy_proprio(raw)
        self.obs_meas_queue.append((q12_m, qd12_m))
        if len(self.obs_meas_queue) > self.obs_delay_steps + 1:
            self.obs_meas_queue.popleft()
        q12_obs, qd12_obs = self.obs_meas_queue[0]

        prop = self.hist.build(
            q12_obs,
            qd12_obs,
            self.q_cmd20[:12],
            self.prev_act13,
            self.phi,
            self.freq_hz,
            push_history=push_history,
        )
        if self.obs_modality == MODALITY_NO_TACTILE:
            actor_obs = assemble_actor_observation(
                prop,
                None,
                modality=MODALITY_NO_TACTILE,
                expected_proprio_dim=POLICY_OBS_DIM,
            )
        else:
            raw_slot_norm = np.asarray(raw["slot_force_norm_n"], dtype=np.float64) / TACTILE_SIM_FORCE_FULL_SCALE_N
            raw_slot_uv = np.asarray(raw["slot_centroid_uv"], dtype=np.float64)
            t_frame = apply_tactile_dr(
                raw_slot_norm,
                dr_params=self.tactile_dr_params,
                config=self.tactile_cfg,
                raw_centroid_uv=raw_slot_uv,
                elapsed_s=float(raw["time_s"]),
                latency_buffer=self.tactile_latency_buf,
                rng=self.rng,
            )
            actor_obs = assemble_actor_observation(
                prop,
                t_frame,
                modality=MODALITY_WITH_TACTILE,
                expected_proprio_dim=POLICY_OBS_DIM,
            )
        priv = self._priv_obs(raw)
        full = np.concatenate([actor_obs, priv])
        assert full.shape == (self.critic_obs_dim,)
        return full

    def reset(
        self,
        seed: int | None = None,
        yaw_deg: float | None = None,
        *,
        dr_level: float | None = None,
        explicit_dr: dict | None = None,
    ) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        if dr_level is not None:
            self.dr_level = float(dr_level)

        init_q = self.q_start20.copy()
        if self.dr_level > 0.0:
            init_q[:12] = np.clip(
                init_q[:12] + self.rng.uniform(-0.010 * self.dr_level, 0.010 * self.dr_level, size=12),
                self.sim.hand.limits[:12, 0],
                self.sim.hand.limits[:12, 1],
            )
            self.q_bias12 = self.rng.uniform(-0.006 * self.dr_level, 0.006 * self.dr_level, size=12)
            # Sample hardware communication latency (0..2 steps action delay, 0..1 step obs delay at DR=1.0)
            p_d2 = min(0.30, 0.25 * self.dr_level)
            p_d1 = min(0.50, 0.50 * self.dr_level)
            p_d0 = max(0.0, 1.0 - p_d1 - p_d2)
            self.act_delay_steps = int(self.rng.choice([0, 1, 2], p=[p_d0, p_d1, p_d2]))
            self.obs_delay_steps = int(self.rng.random() < min(0.55, 0.50 * self.dr_level))
        else:
            self.q_bias12.fill(0.0)
            self.act_delay_steps = 0
            self.obs_delay_steps = 0

        if yaw_deg is None or math.isnan(yaw_deg):
            init_yaw_rad = float(self.rng.uniform(0.0, 2.0 * math.pi))
        else:
            init_yaw_rad = math.radians(float(yaw_deg))
        self.init_yaw_deg = float(math.degrees(init_yaw_rad) % 360.0)

        raw = self.sim.reset(
            init_q_override=init_q,
            init_yaw_rad=init_yaw_rad,
            dr_rng=self.rng,
            dr_level=self.dr_level,
            explicit_dr=explicit_dr,
            enable_per_joint_pd_backlash_dr=self.enable_per_joint_pd_backlash_dr,
            enable_fingertip_compliance_dr=self.enable_fingertip_compliance_dr,
            enable_sticky_thread_dr=self.enable_sticky_thread_dr,
        )
        self._push_events = []
        if self.enable_external_pushes and self.dr_level > 0.0:
            n_pushes = int(self.rng.integers(1, 3))
            scale = min(self.dr_level, 1.5)
            for _ in range(n_pushes):
                start_k = int(self.rng.integers(40, max(45, min(320, self.max_steps - 12))))
                dur = int(self.rng.integers(4, 9))
                self._push_events.append({
                    "start_k": start_k,
                    "end_k": start_k + dur,
                    "wrench6": [
                        float(self.rng.uniform(-0.25, 0.25) * scale),
                        float(self.rng.uniform(-0.25, 0.25) * scale),
                        float(self.rng.uniform(-0.15, 0.15) * scale),
                        0.0,
                        0.0,
                        float(self.rng.uniform(-0.004, 0.004) * scale),
                    ],
                })
        self.q_cmd20 = init_q.copy()
        self.prev_act13.fill(0.0)
        self.prev_prev_act13.fill(0.0)
        self.res12.fill(0.0)
        self.phi = 0.0
        self.freq_hz = BASE_FREQ_HZ
        self.tau_ema.fill(0.0)
        self.steps = 0
        self.prev_turns = 0.0
        self.earned_pos_reward = 0.0

        self.act_queue = deque([init_q.copy() for _ in range(self.act_delay_steps + 1)])
        q12_m, qd12_m = self._noisy_proprio(raw)
        self.obs_meas_queue = deque([(q12_m, qd12_m) for _ in range(self.obs_delay_steps + 1)])
        self.hist.reset(q12_m, self.q_cmd20[:12])
        self.tactile_latency_buf.reset()
        if self.obs_modality == MODALITY_WITH_TACTILE:
            self.tactile_dr_params = sample_tactile_dr_params(
                self.tactile_cfg,
                rng=self.rng,
                dr_scale=self.dr_level,
            )
        else:
            self.tactile_dr_params = TactileDRParams.nominal()

        self.stats = {
            "init_yaw_deg": self.init_yaw_deg,
            "dr_info": {**dict(self.sim.dr_info), "external_push_events": list(self._push_events)},
            "act_delay_steps": self.act_delay_steps,
            "obs_delay_steps": self.obs_delay_steps,
            "max_turns": 0.0,
            "max_f3_n": 0.0,
            "max_sub_f3_n": 0.0,
            "max_board_n": 0.0,
            "steps_le_4N": 0,
            "sub_steps_le_4N": 0,
            "contact_steps": 0,
            "contact_steps_le_4N": 0,
            "multi_drive_steps": 0,
            "pad_contacts": 0,
            "total_contacts": 0,
            "tau_sum_3": np.zeros(3, dtype=np.float64),
            "f_history": [],
            "sub_f_history": [],
        }
        return self._build_obs(raw, push_history=False)

    def step(self, action13: np.ndarray, *, full_info: bool = False) -> tuple[np.ndarray, float, bool, bool, dict]:
        act = np.clip(np.asarray(action13, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
        q_des20, self.res12, self.phi, self.freq_hz = compute_residual_target_20(
            act,
            knots12=self.knots12,
            q_start20=self.q_start20,
            q_rl_curled8=self.q_rl_curled8,
            lower12=self.lower12,
            upper12=self.upper12,
            res12_state=self.res12,
            phi=self.phi,
            step_idx=self.steps,
            dt=self.dt,
            blend_steps=BLEND_STEPS,
        )
        # Apply control latency queue (simulating real CAN/Ethernet servo bus lag!)
        self.act_queue.append(q_des20)
        q_applied20 = self.act_queue.popleft()
        self.q_cmd20 = q_des20.copy()

        ext_wrench6 = None
        if self.enable_external_pushes and self._push_events:
            w_acc = np.zeros(6, dtype=np.float64)
            active = False
            for ev in self._push_events:
                if ev["start_k"] <= self.steps < ev["end_k"]:
                    w_acc += np.asarray(ev["wrench6"], dtype=np.float64)
                    active = True
            if active:
                ext_wrench6 = w_acc

        raw = self.sim.step(q_applied20, external_knob_wrench_6d=ext_wrench6)
        self.steps += 1

        turns = float(raw["net_turns"])
        d_turns = turns - self.prev_turns
        self.prev_turns = turns

        f3 = raw["finger_force_norm_n"]
        f3_sub = raw["substep_peak_finger_force_n"]
        max_f = float(raw["max_single_finger_force_n"])
        max_sub_f = float(raw["substep_peak_max_finger_n"])
        board_f = float(raw["substep_peak_board_force_n"])
        tau3 = np.maximum(0.0, raw["finger_torque_cw_nm"])
        self.tau_ema = 0.94 * self.tau_ema + 0.06 * tau3

        # Audit stats
        st = self.stats
        st["max_turns"] = max(st["max_turns"], turns)
        st["max_f3_n"] = max(st["max_f3_n"], max_f)
        st["max_sub_f3_n"] = max(st["max_sub_f3_n"], max_sub_f)
        st["max_board_n"] = max(st["max_board_n"], board_f)
        if max_f <= 4.0:
            st["steps_le_4N"] += 1
        if max_sub_f <= 4.0:
            st["sub_steps_le_4N"] += 1
        if raw["hand_knob_contacts"] > 0:
            st["contact_steps"] += 1
            if max_f <= 4.0:
                st["contact_steps_le_4N"] += 1
        n_drv = int(np.sum(tau3 > 0.0005))
        if n_drv >= 2:
            st["multi_drive_steps"] += 1
        st["pad_contacts"] += int(raw["pad_contacts"])
        st["total_contacts"] += int(raw["hand_knob_contacts"])
        st["tau_sum_3"] += tau3
        st["f_history"].append(max_f)
        st["sub_f_history"].append(max_sub_f)

        # ---- Monotonic Hardware-Safe <= 4.0 N Reward ----
        if self.polish_mode:
            # Stage 2 Gentle-Force Polish: cap turning reward at ~48 RPM (0.016 turns/step) and enforce crisp <= 4.0 N + 0 board!
            prog_rew = 125.0 * min(max(d_turns, 0.0), 0.016) - 20.0 * max(0.0, -d_turns)
            stall_pen = 0.12 if (self.steps > BLEND_STEPS and d_turns < 0.0008) else 0.0
            gentle_bonus = 0.55 if (d_turns > 0.002 and max_f <= 3.5 and max_sub_f <= 4.1) else (
                0.25 if (d_turns > 0.002 and max_f <= 3.9) else 0.0
            )
            exc_step = np.maximum(0.0, f3 - 3.2)
            exc_hi = np.maximum(0.0, f3 - 3.8)
            exc_sub = np.maximum(0.0, f3_sub - 3.9)
            f_pen = min(
                0.85 * float(np.sum(exc_step))
                + 0.45 * float(np.sum(np.minimum(exc_hi, 4.0) ** 2))
                + 0.55 * float(np.sum(np.minimum(exc_sub, 5.0))),
                4.50,
            )
            board_pen = min(6.0, 5.0 * max(0.0, board_f - 0.02))
        else:
            # Stage 1 Exploration & DR Mastery
            prog_rew = 120.0 * min(max(d_turns, 0.0), 0.032) - 18.0 * max(0.0, -d_turns)
            stall_pen = 0.08 if (self.steps > BLEND_STEPS and d_turns < 0.0008) else 0.0
            gentle_bonus = 0.35 if (d_turns > 0.002 and max_f <= 3.8 and max_sub_f <= 4.6) else 0.0
            exc_step = np.maximum(0.0, f3 - 3.5)
            exc_sub = np.maximum(0.0, f3_sub - 4.4)
            f_pen_raw = (
                0.28 * float(np.sum(exc_step))
                + 0.08 * float(np.sum(np.minimum(exc_step, 3.0) ** 2))
                + 0.14 * float(np.sum(np.minimum(exc_sub, 4.0)))
            )
            f_pen = min(f_pen_raw, 1.50)
            board_pen = min(2.0, 1.20 * max(0.0, board_f - 0.05))

        # 3. 3-finger cooperative relay & belly-pad quality
        coop_rew = 0.0
        if d_turns > 0.0015:
            if n_drv >= 2:
                coop_rew += 0.25
            t_ema_sum = float(np.sum(self.tau_ema))
            if t_ema_sum > 1e-5:
                min_sh = float(np.min(self.tau_ema / t_ema_sum))
                coop_rew += 0.40 * min(min_sh * 3.0, 1.0)
        pad_frac = float(raw["pad_contacts"]) / max(int(raw["hand_knob_contacts"]), 1)
        pad_rew = 0.12 * pad_frac if raw["hand_knob_contacts"] > 0 else 0.0
        non_tripod_pen = min(0.80, 0.35 * float(raw["non_tripod_contacts"]))

        # 4. Real-servo smoothness
        da = act - self.prev_act13
        dda = act - 2.0 * self.prev_act13 + self.prev_prev_act13
        smooth_pen = 0.05 * float(np.dot(da, da)) + 0.025 * float(np.dot(dda, dda)) + 0.010 * float(np.dot(act[:12], act[:12]))

        reward = prog_rew + gentle_bonus + coop_rew + pad_rew - stall_pen - f_pen - non_tripod_pen - board_pen - smooth_pen
        if reward > 0.0:
            self.earned_pos_reward += reward

        # Termination checks
        phys_bad = (
            (not raw["all_finite"])
            or raw["mujoco_warning"]
            or (raw["max_qvel"] > 180.0)
            or (max_sub_f > 32.0)
        )
        terminated = False
        truncated = False
        success = False
        reason = "running"

        if phys_bad:
            terminated = True
            reason = "physics_abort"
            reward -= min(self.earned_pos_reward, 80.0) + 25.0
        elif turns >= self.goal_turns:
            terminated = True
            success = True
            reason = "goal_reached"
            pct_le4 = st["steps_le_4N"] / max(self.steps, 1)
            time_frac = max(0.0, (self.max_steps - self.steps) / max(self.max_steps, 1))
            # Scale completion speed bonus strictly by <= 4 N compliance!
            force_qual = max(0.0, min(1.0, (pct_le4 - 0.70) / 0.25))
            reward += 35.0 * (0.3 + 0.7 * force_qual) + 30.0 * time_frac * force_qual
        elif self.steps >= self.max_steps:
            truncated = True
            reason = "timeout"

        self.prev_prev_act13 = self.prev_act13.copy()
        self.prev_act13 = act.copy()
        obs = self._build_obs(raw, push_history=True)

        info: dict = {}
        if terminated or truncated or full_info:
            fa = np.asarray(st["f_history"], dtype=np.float64)
            sfa = np.asarray(st["sub_f_history"], dtype=np.float64)
            ts3 = st["tau_sum_3"]
            ts_tot = float(np.sum(ts3))
            shares = (ts3 / ts_tot).tolist() if ts_tot > 1e-6 else [0.0, 0.0, 0.0]
            info = {
                "success": bool(success),
                "reason": reason,
                "turns": round(turns, 4),
                "time_s": round(float(raw["time_s"]), 3),
                "rpm": round(turns / max(float(raw["time_s"]), 1e-6) * 60.0, 2),
                "pct_le_4N": round(float(np.mean(fa <= 4.0)), 4),
                "sub_pct_le_4N": round(float(np.mean(sfa <= 4.0)), 4),
                "contact_pct_le_4N": round(st["contact_steps_le_4N"] / max(st["contact_steps"], 1), 4),
                "p50_f_n": round(float(np.percentile(fa, 50)), 3),
                "p90_f_n": round(float(np.percentile(fa, 90)), 3),
                "p95_f_n": round(float(np.percentile(fa, 95)), 3),
                "max_f_n": round(float(st["max_f3_n"]), 3),
                "sub_p90_f_n": round(float(np.percentile(sfa, 90)), 3),
                "sub_max_f_n": round(float(st["max_sub_f3_n"]), 3),
                "max_board_n": round(float(st["max_board_n"]), 4),
                "pad_frac": round(st["pad_contacts"] / max(st["total_contacts"], 1), 4),
                "multi_frac": round(st["multi_drive_steps"] / max(st["contact_steps"], 1), 4),
                "tau_shares": [round(v, 3) for v in shares],
                "min_tau_share": round(float(min(shares)), 3),
                "init_yaw_deg": round(st["init_yaw_deg"], 2),
                "dr_level": round(self.dr_level, 3),
                "act_delay_steps": st["act_delay_steps"],
                "obs_delay_steps": st["obs_delay_steps"],
            }
            if full_info:
                info["finger_force_norm_n"] = np.round(f3, 4).tolist()
                info["substep_peak_finger_force_n"] = np.round(f3_sub, 4).tolist()
                info["board_force_n"] = round(board_f, 4)
                info["screw_z_m"] = round(float(raw["screw_z_m"]), 6)
                info["screw_theta_rad"] = round(float(raw["screw_theta_rad"]), 5)
                info["hand_q"] = raw["hand_q"].tolist()
                info["hand_target"] = raw["hand_target"].tolist()
                info["err_rms_rad"] = round(float(np.sqrt(np.mean((self.q_cmd20[:12] - raw["hand_q"][:12]) ** 2))), 4)
                info["dr_info"] = st["dr_info"]

        return obs, float(reward), terminated, truncated, info


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("stdin EOF")
        buf.extend(chunk)
    return bytes(buf)


def main() -> None:
    # Reserve clean binary protocol pipe on original fd 1 and redirect fd 1 -> fd 2 so Warp/MuJoCo logs never corrupt IPC!
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "wb", buffering=0)

    p = argparse.ArgumentParser()
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--gait-ref", type=Path, default=None)
    p.add_argument("--episode-seconds", type=float, default=20.0)
    p.add_argument("--goal-turns", type=float, default=10.5)
    p.add_argument("--dr-level", type=float, default=0.0)
    p.add_argument("--polish", action="store_true")
    p.add_argument("--obs-modality", choices=VALID_MODALITIES, default=MODALITY_NO_TACTILE)
    p.add_argument("--enable-external-pushes", action="store_true")
    p.add_argument("--enable-per-joint-pd-backlash-dr", action="store_true")
    p.add_argument("--enable-fingertip-compliance-dr", action="store_true")
    p.add_argument("--enable-sticky-thread-dr", action="store_true")
    args = p.parse_args()

    core = A32Sim2RealRLCore(
        args.scene_meta,
        gait_ref_path=args.gait_ref,
        episode_seconds=args.episode_seconds,
        goal_turns=args.goal_turns,
        dr_level=args.dr_level,
        polish_mode=args.polish,
        obs_modality=args.obs_modality,
        enable_external_pushes=args.enable_external_pushes,
        enable_per_joint_pd_backlash_dr=args.enable_per_joint_pd_backlash_dr,
        enable_fingertip_compliance_dr=args.enable_fingertip_compliance_dr,
        enable_sticky_thread_dr=args.enable_sticky_thread_dr,
    )
    stdin = sys.stdin.buffer
    stdout = proto_out
    stdout.write(struct.pack("<BII", 0xAA, core.critic_obs_dim, ACT_DIM))
    stdout.flush()

    while True:
        cmd = stdin.read(1)
        if not cmd or cmd == b"C":
            break
        if cmd == b"R":
            seed_i, yaw_f = struct.unpack("<if", _read_exact(stdin, 8))
            seed = None if seed_i < 0 else int(seed_i)
            obs = core.reset(seed=seed, yaw_deg=yaw_f)
            stdout.write(obs.astype(np.float32).tobytes())
            stdout.flush()
        elif cmd == b"D":
            (dr_lv,) = struct.unpack("<f", _read_exact(stdin, 4))
            core.dr_level = float(dr_lv)
            stdout.write(b"\x01")
            stdout.flush()
        elif cmd in (b"S", b"E"):
            act = np.frombuffer(_read_exact(stdin, ACT_DIM * 4), dtype=np.float32)
            obs, rew, term, trunc, info = core.step(act, full_info=(cmd == b"E"))
            ib = json.dumps(info).encode("utf-8") if info else b""
            stdout.write(obs.astype(np.float32).tobytes())
            stdout.write(struct.pack("<fBBI", float(rew), int(term), int(trunc), len(ib)))
            if ib:
                stdout.write(ib)
            stdout.flush()
        elif cmd == b"Q":
            payload = json.dumps({
                "contract": core.sim.contract_summary(),
                "dr_level": core.dr_level,
                "obs_modality": core.obs_modality,
                "policy_obs_dim": core.policy_obs_dim,
                "critic_obs_dim": core.critic_obs_dim,
            }).encode("utf-8")
            stdout.write(struct.pack("<I", len(payload)))
            stdout.write(payload)
            stdout.flush()
        else:
            raise ValueError(f"Unknown binary command: {cmd!r}")


if __name__ == "__main__":
    main()

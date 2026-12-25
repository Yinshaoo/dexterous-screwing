"""Binary-IPC Newton/MuJoCo Asymmetric Actor-Critic RL worker for `A3.2_v1.2` Sequential Multi-Screw (2x2 Matrix).

Supports ALL 4 cells of the mandatory 2x2 matrix (unified with `a32_knob_sim2real.tactile_proxy`):
  - `--hand-side`    in `{"left", "right"}` (strictly validated against `scene_meta["hand_side"]`)
  - `--obs-modality` in `{"no_tactile", "with_tactile"}`:
      * `no_tactile`   -> Actor sees `197D` pure proprioception; Critic sees `245D` (`197 + 48`).
      * `with_tactile` -> Actor sees `233D` (`197D` proprioception + canonical `36D` SDK 2.0.0
                          `kFunTouchData 0x04` tactile proxy with heavy DR); Critic sees `281D` (`233 + 48`).

Observation parity & safety guarantees:
  - Bit-exact `prev_act13` + history ordering matching `deploy_real_multi_screw.py` on every tick `t = 0, 1, 2, ...`!
  - Monotonic high-water-mark (HWM) progress tracker: oscillating CW/CCW yields `<= 0` net profit!
  - NaN-proof force barrier & `over_force_abort` (`> 12.0 N` or ANY non-finite scalar -> `invalid_physics = True`,
    100% progress revocation, finite reward).
  - Live `ProprioceptiveStallDetector` audited in `info` (zero `screw_z` oracle!).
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
from typing import Any

import numpy as np

from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    VALID_HAND_SIDES,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    TactileDRParams,
    TactileFrame,
    TactileLatencyBuffer,
    TactileProxyConfig,
    apply_tactile_dr,
    sample_tactile_dr_params,
)
from a32_multi_knob.gait_math_v12 import (
    ACT_DIM,
    BASE_FREQ_HZ,
    BLEND_STEPS,
    PRIV_OBS_DIM,
    TACTILE_FORCE_SCALE_N,
    VALID_OBS_MODALITIES,
    MultiScrewObsHistory,
    ProprioceptiveStallDetector,
    compute_residual_target_20,
    critic_obs_dim_for_modality,
    policy_obs_dim_for_modality,
)


IPC_MAGIC = 0xAC
OVER_FORCE_ABORT_N = 12.0


def _all_finite(*values: Any) -> bool:
    for v in values:
        if isinstance(v, np.ndarray):
            if not np.isfinite(v).all():
                return False
        else:
            if not math.isfinite(float(v)):
                return False
    return True


class MultiScrewRewardTracker:
    """Monotonic, NaN-proof anti-reward-hacking reward evaluator (unit-testable standalone without MuJoCo!)."""

    def __init__(
        self,
        *,
        goal_turns: float = 9.0,
        max_steps: int = 1000,
        dt: float = 0.02,
    ):
        self.goal_turns = float(goal_turns)
        self.max_steps = int(max_steps)
        self.dt = float(dt)
        self.reset()

    def reset(self) -> None:
        self.hwm_turns = 0.0
        self.prev_turns = 0.0
        self.earned_pos_reward = 0.0
        self.steps = 0
        self.lost_steps = 0

    def compute_step(
        self,
        *,
        net_turns: float,
        hand_knob_contacts: int,
        pad_contacts: int,
        non_tripod_contacts: int,
        tighten_torque_nm: float,
        finger_torque_cw_nm: np.ndarray,
        max_finger_force_n: float,
        substep_peak_max_finger_n: float,
        board_force_n: float,
        neighbor_force_n: float,
        action13: np.ndarray,
        prev_action13: np.ndarray,
        res12: np.ndarray,
        invalid_physics: bool = False,
    ) -> tuple[float, bool, bool, dict[str, Any]]:
        self.steps += 1
        tau_arr = np.asarray(finger_torque_cw_nm, dtype=np.float64).reshape(3)
        act_arr = np.asarray(action13, dtype=np.float64).reshape(ACT_DIM)
        prev_act_arr = np.asarray(prev_action13, dtype=np.float64).reshape(ACT_DIM)
        res_arr = np.asarray(res12, dtype=np.float64).reshape(12)

        # P0-3: Strict finiteness guard — NaN/Inf can NEVER bypass force barrier or over_force_abort!
        forces_finite = _all_finite(max_finger_force_n, substep_peak_max_finger_n, board_force_n, neighbor_force_n)
        scalars_finite = _all_finite(net_turns, tighten_torque_nm, tau_arr, act_arr, prev_act_arr, res_arr)
        invalid_flag = bool(invalid_physics or (not forces_finite) or (not scalars_finite))

        safe_turns = float(net_turns) if math.isfinite(float(net_turns)) else self.prev_turns
        safe_tau_z = float(tighten_torque_nm) if math.isfinite(float(tighten_torque_nm)) else 0.0
        safe_tau3 = np.where(np.isfinite(tau_arr), np.maximum(0.0, tau_arr), 0.0)
        safe_max_f = float(max_finger_force_n) if math.isfinite(float(max_finger_force_n)) else (OVER_FORCE_ABORT_N + 1.0)
        safe_sub_f = float(substep_peak_max_finger_n) if math.isfinite(float(substep_peak_max_finger_n)) else (OVER_FORCE_ABORT_N * 2.0)
        safe_board_f = float(board_force_n) if math.isfinite(float(board_force_n)) else 15.0
        safe_nbr_f = float(neighbor_force_n) if math.isfinite(float(neighbor_force_n)) else 15.0
        safe_act = np.where(np.isfinite(act_arr), act_arr, 0.0)
        safe_prev_act = np.where(np.isfinite(prev_act_arr), prev_act_arr, 0.0)
        safe_res = np.where(np.isfinite(res_arr), res_arr, 0.0)

        d_turns = safe_turns - self.prev_turns
        self.prev_turns = safe_turns

        pad_frac = float(pad_contacts) / max(int(hand_knob_contacts), 1)
        n_drv = int(np.sum(safe_tau3 > 0.0005))
        supported_cw = bool((not invalid_flag) and hand_knob_contacts > 0 and pad_frac >= 0.50 and safe_tau_z > 0.0005)

        # MONOTONIC HIGH-WATER MARK: reversing and re-advancing over already-covered angle earns ZERO!
        d_hwm = 0.0 if invalid_flag else max(0.0, safe_turns - self.hwm_turns)
        if (not invalid_flag) and safe_turns > self.hwm_turns:
            self.hwm_turns = safe_turns

        if d_hwm > 0.0 and supported_cw:
            coop_mult = 1.15 if n_drv >= 2 else 0.85
            r_prog = 70.0 * d_hwm * coop_mult
        else:
            r_prog = 0.0
        r_rev = -20.0 * max(0.0, -d_turns)

        # Smooth <= 4.0 N per-finger compliance barrier (both 50 Hz & 500 Hz substep peak!)
        f_eff = max(safe_max_f, 0.85 * safe_sub_f)
        r_force_pen = 0.0
        if f_eff > 3.5:
            r_force_pen += 0.25 * min(f_eff - 3.5, 25.0) ** 2
        if f_eff > 4.0:
            r_force_pen += 1.20 * min(f_eff - 4.0, 25.0) ** 2

        jerk = float(np.mean(np.square(safe_act - safe_prev_act)))
        res_l2 = float(np.mean(np.square(safe_res)))

        if hand_knob_contacts == 0:
            self.lost_steps += 1
        else:
            self.lost_steps = 0

        over_force_abort = bool(
            (not math.isfinite(float(max_finger_force_n)))
            or (not math.isfinite(float(substep_peak_max_finger_n)))
            or safe_max_f > OVER_FORCE_ABORT_N
            or safe_sub_f > (OVER_FORCE_ABORT_N * 1.25)
        )
        dropped = bool(self.steps > BLEND_STEPS + 20 and self.lost_steps * self.dt >= 2.5)
        failed = bool(invalid_flag or over_force_abort or dropped)
        success = bool((not failed) and self.hwm_turns >= self.goal_turns and safe_turns >= self.goal_turns)
        terminated = bool(failed or success)
        truncated = bool((not terminated) and self.steps >= self.max_steps)

        if r_prog > 0.0 and not failed:
            self.earned_pos_reward += r_prog

        reward = (
            r_prog
            + r_rev
            - 0.035  # living cost: guarantees hovering before goal_turns strictly loses to completing!
            - r_force_pen
            - 0.015 * jerk
            - 0.010 * res_l2
            - 0.04 * (1.0 - pad_frac) * float(hand_knob_contacts > 0)
            - 0.25 * float(non_tripod_contacts)
            - 0.60 * min(max(0.0, safe_board_f), 15.0)
            - 0.60 * min(max(0.0, safe_nbr_f), 15.0)
        )

        if success:
            reward += 180.0
        elif failed:
            # 100% revocation of all earned positive progress + explicit failure penalty
            rem_steps = max(0, self.max_steps - self.steps)
            reward -= self.earned_pos_reward + 0.05 * rem_steps + (25.0 if (invalid_flag or over_force_abort) else 10.0)

        if not math.isfinite(reward):
            raise RuntimeError(f"Non-finite reward computed: {reward!r}")

        return float(reward), terminated, truncated, {
            "hwm_turns": float(self.hwm_turns),
            "r_prog": float(r_prog),
            "r_force_pen": float(r_force_pen),
            "over_force_abort": bool(over_force_abort),
            "invalid_physics": bool(invalid_flag),
            "dropped": bool(dropped),
            "is_success": bool(success),
        }


class A32MultiScrewV12RLCore:
    """Single-instance fixed-wrist (`nu == 20`) 2x2-matrix Asymmetric PPO RL core."""

    def __init__(
        self,
        scene_meta_path: Path,
        *,
        gait_ref_path: Path | None = None,
        hand_side: str | None = None,
        obs_modality: str = MODALITY_NO_TACTILE,
        episode_seconds: float = 20.0,
        goal_turns: float = 9.0,
        dr_level: float = 0.0,
    ):
        if obs_modality not in VALID_OBS_MODALITIES:
            raise ValueError(f"Invalid obs_modality={obs_modality!r}; expected {VALID_OBS_MODALITIES}")
        self.meta = json.loads(scene_meta_path.read_text())
        if self.meta.get("hand_model") != A3_HAND_MODEL_V12:
            raise ValueError(f"Expected hand_model={A3_HAND_MODEL_V12!r}, got {self.meta.get('hand_model')!r}")
        meta_side = str(self.meta.get("hand_side", ""))
        if hand_side is not None and meta_side != hand_side:
            raise ValueError(f"Hand side mismatch: requested {hand_side!r}, scene_meta has {meta_side!r}")
        if not bool(self.meta.get("fixed_wrist", False)):
            raise ValueError("Training scene MUST be strictly fixed-wrist (nu == 20)!")

        self.hand_side = meta_side
        self.obs_modality = obs_modality
        self.policy_obs_dim = policy_obs_dim_for_modality(obs_modality)
        self.critic_obs_dim = critic_obs_dim_for_modality(obs_modality)

        gait_path = gait_ref_path or (scene_meta_path.parent / "tripod_gait_v12.json")
        self.gait = json.loads(gait_path.read_text())
        if self.gait.get("hand_side") != self.hand_side:
            raise ValueError(f"Gait side mismatch: gait={self.gait.get('hand_side')!r} vs scene={self.hand_side!r}")
        self.knots12 = np.asarray(self.gait["knots_12"], dtype=np.float64)

        from a32_multi_knob.env_multi_v12 import A32MultiScrewV12Env
        self.sim = A32MultiScrewV12Env(self.meta)
        self.dt = self.sim.dt
        self.episode_seconds = float(episode_seconds)
        self.max_steps = int(round(self.episode_seconds / self.dt))
        self.goal_turns = float(goal_turns)
        self.dr_level = float(dr_level)

        self.q_start20 = self.sim.start_q.copy()
        self.q_rl_curled8 = self.q_start20[12:].copy()
        flex_floor = np.asarray(self.meta["physics"]["natural_flexion_floor_rad"], dtype=np.float64)
        self.lower12 = np.maximum(np.maximum(self.sim.hand.limits[:12, 0], SDK2_SAFE_LOWER_RAD_20[:12]), flex_floor)
        self.upper12 = np.minimum(self.sim.hand.limits[:12, 1], SDK2_SAFE_UPPER_RAD_20[:12]).copy()

        self.obs_hist = MultiScrewObsHistory(self.lower12, self.upper12, obs_modality=self.obs_modality)
        self.tactile_cfg = TactileProxyConfig()
        self.tactile_dr_params = TactileDRParams.nominal()
        self.tactile_buf = TactileLatencyBuffer(max_delay_steps=max(4, self.tactile_cfg.latency_steps_range[1]))
        self.stall_detector = ProprioceptiveStallDetector(dt=self.dt)
        self.reward_tracker = MultiScrewRewardTracker(
            goal_turns=self.goal_turns, max_steps=self.max_steps, dt=self.dt,
        )

        self.rng = np.random.default_rng(0)
        self.prev_act13 = np.zeros(ACT_DIM, dtype=np.float64)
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
        self.init_yaw_deg = 0.0
        self.stats: dict[str, Any] = {}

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
            f_feat[j, 3] = float(raw["finger_force_norm_n"][j]) / 5.0  # 12
        env_forces = np.array([
            float(raw["board_force_n"]) / 5.0,
            float(raw["neighbor_force_n"]) / 5.0,
        ], dtype=np.float64)  # 2
        pad_rel = (raw["pad_rel_knob_m"] / 0.025).ravel()  # 9

        t_sum = float(np.sum(self.tau_ema))
        tau_sh = (self.tau_ema / t_sum) if t_sum > 1e-6 else np.zeros(3, dtype=np.float64)  # 3

        dr = self.sim.dr_info
        off = dr["offset_xyz_mm"]
        dr_vec = np.array([
            off[0] / 5.0,
            off[1] / 5.0,
            off[2] / 2.5,
            float(dr["mount_rpy_deg"][2]) / 5.0,
            float(dr["pitch_scale"]) - 1.0,
            float(dr["radius_scale"]) - 1.0,
            float(dr["head_height_scale"]) - 1.0,
            float(dr["screw_height_offset_mm"]) / 2.5,
            float(dr["board_height_offset_mm"]) / 2.0,
            float(dr["head_mu_scale"]) - 1.0,
            float(dr["thread_friction_nm"]) / 0.010,
            float(dr["kp_scale"]) - 1.0,
            float(self.act_delay_steps + self.obs_delay_steps) / 3.0,
        ], dtype=np.float64)  # 13

        priv = np.concatenate([knob_kin, f_feat.ravel(), env_forces, pad_rel, tau_sh, dr_vec])
        if priv.shape != (PRIV_OBS_DIM,):
            raise RuntimeError(f"Expected PRIV_OBS_DIM={PRIV_OBS_DIM}, got {priv.shape}")
        return np.clip(priv, -20.0, 20.0).astype(np.float32)

    def _build_obs(
        self,
        raw: dict,
        *,
        push_history: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, TactileFrame | None]:
        q12_m, qd12_m = self._noisy_proprio(raw)
        self.obs_meas_queue.append((q12_m, qd12_m))
        while len(self.obs_meas_queue) > self.obs_delay_steps + 1:
            self.obs_meas_queue.popleft()
        q12_obs, qd12_obs = self.obs_meas_queue[0]

        tactile_frame: TactileFrame | None = None
        if self.obs_modality == MODALITY_WITH_TACTILE:
            raw_norm_6 = np.clip(
                np.asarray(raw["slot_force_norm_n"], dtype=np.float64) / TACTILE_FORCE_SCALE_N,
                0.0,
                1.0,
            )
            tactile_frame = apply_tactile_dr(
                raw_norm_6,
                dr_params=self.tactile_dr_params,
                config=self.tactile_cfg,
                elapsed_s=float(raw["time_s"]),
                latency_buffer=self.tactile_buf,
                rng=self.rng,
            )

        actor_obs = self.obs_hist.build(
            q12_obs,
            qd12_obs,
            self.q_cmd20[:12],
            self.prev_act13,
            self.phi,
            self.freq_hz,
            tactile_frame=tactile_frame,
            push_history=push_history,
        )
        priv = self._priv_obs(raw)
        full = np.concatenate([actor_obs, priv])
        if full.shape != (self.critic_obs_dim,):
            raise RuntimeError(f"Expected critic obs dim {self.critic_obs_dim}, got {full.shape}")
        return full, q12_obs, qd12_obs, tactile_frame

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
            p2 = min(0.30, 0.25 * self.dr_level)
            p1 = min(0.50, 0.50 * self.dr_level)
            p0 = max(0.0, 1.0 - p1 - p2)
            self.act_delay_steps = int(self.rng.choice([0, 1, 2], p=[p0, p1, p2]))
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
            init_yaws_rad=[init_yaw_rad],
            active_knob_idx=0,
            dr_rng=self.rng,
            dr_level=self.dr_level,
            explicit_dr=explicit_dr,
        )
        self.tactile_dr_params = sample_tactile_dr_params(self.tactile_cfg, self.rng, dr_scale=self.dr_level)
        self.tactile_buf.reset()
        self.stall_detector.reset()
        self.reward_tracker.reset()

        self.q_cmd20 = init_q.copy()
        self.prev_act13.fill(0.0)
        self.res12.fill(0.0)
        self.phi = 0.0
        self.freq_hz = BASE_FREQ_HZ
        self.tau_ema.fill(0.0)
        self.steps = 0

        self.act_queue = deque([init_q.copy() for _ in range(self.act_delay_steps + 1)])
        q12_m, qd12_m = self._noisy_proprio(raw)
        self.obs_meas_queue = deque([(q12_m, qd12_m) for _ in range(self.obs_delay_steps + 1)])
        self.obs_hist.reset(q12_m, self.q_cmd20[:12])

        self.stats = {
            "hand_side": self.hand_side,
            "obs_modality": self.obs_modality,
            "init_yaw_deg": self.init_yaw_deg,
            "dr_info": dict(self.sim.dr_info),
            "tactile_dr_info": self.tactile_dr_params.to_dict(),
            "max_turns": 0.0,
            "max_f3_n": 0.0,
            "max_sub_f3_n": 0.0,
            "max_board_n": 0.0,
            "max_neighbor_n": 0.0,
            "steps_le_4N": 0,
            "sub_steps_le_4N": 0,
            "pad_contacts": 0,
            "total_contacts": 0,
            "ep_return": 0.0,
        }
        # P0-2: push_history=True on reset() matches deploy_real_multi_screw.py tick 0 bit-exactly!
        full_obs, _, _, _ = self._build_obs(raw, push_history=True)
        return full_obs

    def step(self, action13: np.ndarray, *, full_info: bool = False) -> tuple[np.ndarray, float, bool, bool, dict]:
        act = np.clip(np.asarray(action13, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
        if not np.isfinite(act).all():
            raise ValueError("Non-finite action passed to A32MultiScrewV12RLCore.step")

        prev_act_for_reward = self.prev_act13.copy()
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
        self.act_queue.append(q_des20)
        q_applied20 = self.act_queue.popleft()
        self.q_cmd20 = q_des20.copy()

        raw = self.sim.step(q_applied20, active_knob_idx=0)
        self.steps += 1

        tau3 = np.maximum(0.0, raw["finger_torque_cw_nm"])
        self.tau_ema = 0.94 * self.tau_ema + 0.06 * tau3

        # P0-2: update self.prev_act13 BEFORE building obs_{t+1} so sim & deploy match BIT-EXACTLY!
        self.prev_act13 = act.copy()
        obs, q12_obs, qd12_obs, tactile_frame = self._build_obs(raw, push_history=True)
        stall_info = self.stall_detector.update(
            q12_obs,
            qd12_obs,
            self.q_cmd20[:12],
            touch_norm_6=tactile_frame.force_norm if tactile_frame is not None else None,
            touch_valid_6=tactile_frame.valid_mask if tactile_frame is not None else None,
        )

        max_f = float(raw["max_single_finger_force_n"])
        max_sub_f = float(raw["substep_peak_max_finger_n"])
        board_f = float(raw["substep_peak_board_force_n"])
        nbr_f = float(raw["substep_peak_neighbor_force_n"])
        net_turns = float(raw["net_turns"])
        tau_z = float(raw["tighten_torque_nm"])
        pitch_res = float(raw["pitch_residual_m"])
        max_qvel = float(raw["max_qvel"])

        scalars_ok = _all_finite(max_f, max_sub_f, board_f, nbr_f, net_turns, tau_z, pitch_res, max_qvel)
        invalid = bool(
            (not raw["all_finite"])
            or raw["mujoco_warning"]
            or (not np.isfinite(obs).all())
            or (not scalars_ok)
            or abs(pitch_res) > 0.0006
            or board_f > 20.0
            or nbr_f > 20.0
            or max_qvel > 120.0
        )

        reward, terminated, truncated, r_meta = self.reward_tracker.compute_step(
            net_turns=net_turns,
            hand_knob_contacts=int(raw["hand_knob_contacts"]),
            pad_contacts=int(raw["pad_contacts"]),
            non_tripod_contacts=int(raw["non_tripod_contacts"]),
            tighten_torque_nm=tau_z,
            finger_torque_cw_nm=raw["finger_torque_cw_nm"],
            max_finger_force_n=max_f,
            substep_peak_max_finger_n=max_sub_f,
            board_force_n=board_f,
            neighbor_force_n=nbr_f,
            action13=act,
            prev_action13=prev_act_for_reward,
            res12=self.res12,
            invalid_physics=invalid,
        )

        st = self.stats
        if math.isfinite(net_turns):
            st["max_turns"] = max(st["max_turns"], net_turns)
        if math.isfinite(max_f):
            st["max_f3_n"] = max(st["max_f3_n"], max_f)
            st["steps_le_4N"] += int(max_f <= 4.0)
        if math.isfinite(max_sub_f):
            st["max_sub_f3_n"] = max(st["max_sub_f3_n"], max_sub_f)
            st["sub_steps_le_4N"] += int(max_sub_f <= 4.0)
        if math.isfinite(board_f):
            st["max_board_n"] = max(st["max_board_n"], board_f)
        if math.isfinite(nbr_f):
            st["max_neighbor_n"] = max(st["max_neighbor_n"], nbr_f)
        st["pad_contacts"] += int(raw["pad_contacts"])
        st["total_contacts"] += int(raw["hand_knob_contacts"])
        st["ep_return"] += float(reward)

        info: dict[str, Any] = {}
        if terminated or truncated or full_info:
            elapsed = self.steps * self.dt
            safe_t = net_turns if math.isfinite(net_turns) else 0.0
            info = {
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "init_yaw_deg": float(self.init_yaw_deg),
                "time_s": round(elapsed, 3),
                "net_turns": round(safe_t, 4),
                "hwm_turns": round(float(r_meta["hwm_turns"]), 4),
                "rpm": round(safe_t / max(elapsed, 1e-6) * 60.0, 2),
                "pct_le_4N": round(st["steps_le_4N"] / max(self.steps, 1) * 100.0, 2),
                "sub_pct_le_4N": round(st["sub_steps_le_4N"] / max(self.steps, 1) * 100.0, 2),
                "max_f3_n": round(st["max_f3_n"], 3),
                "max_sub_f3_n": round(st["max_sub_f3_n"], 3),
                "max_board_n": round(st["max_board_n"], 4),
                "max_neighbor_n": round(st["max_neighbor_n"], 4),
                "pad_fraction": round(st["pad_contacts"] / max(st["total_contacts"], 1), 4),
                "stall_detected": bool(stall_info["stall_detected"]),
                "stall_reason": str(stall_info["trigger_reason"]),
                "over_force_abort": bool(r_meta["over_force_abort"]),
                "invalid_physics": bool(r_meta["invalid_physics"]),
                "dropped": bool(r_meta["dropped"]),
                "is_success": bool(r_meta["is_success"]),
                "ep_return": round(float(st["ep_return"]), 3),
            }
        return obs, float(reward), terminated, truncated, info


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("IPC stream closed")
        buf.extend(chunk)
    return bytes(buf)


def run_worker_loop(args: argparse.Namespace) -> None:
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    stdout = os.fdopen(proto_fd, "wb", buffering=0)
    stdin = sys.stdin.buffer

    core = A32MultiScrewV12RLCore(
        args.scene_meta,
        gait_ref_path=args.gait_ref,
        hand_side=args.hand_side,
        obs_modality=args.obs_modality,
        episode_seconds=args.episode_seconds,
        goal_turns=args.goal_turns,
        dr_level=args.dr_level,
    )
    stdout.write(struct.pack("<BIII", IPC_MAGIC, core.policy_obs_dim, core.critic_obs_dim, ACT_DIM))
    stdout.flush()

    while True:
        try:
            op = _read_exact(stdin, 1)
        except EOFError:
            break
        if op == b"C":
            break
        elif op == b"D":
            (dr_f,) = struct.unpack("<f", _read_exact(stdin, 4))
            core.dr_level = float(dr_f)
            stdout.write(b"\x01")
            stdout.flush()
        elif op == b"Q":
            payload = json.dumps({
                "contract": core.sim.contract_summary(),
                "hand_side": core.hand_side,
                "obs_modality": core.obs_modality,
                "policy_obs_dim": core.policy_obs_dim,
                "critic_obs_dim": core.critic_obs_dim,
                "act_dim": ACT_DIM,
            }).encode("utf-8")
            stdout.write(struct.pack("<I", len(payload)) + payload)
            stdout.flush()
        elif op == b"R":
            seed_i, yaw_f = struct.unpack("<if", _read_exact(stdin, 8))
            obs = core.reset(None if seed_i < 0 else int(seed_i), None if math.isnan(yaw_f) else float(yaw_f))
            stdout.write(obs.tobytes())
            stdout.flush()
        elif op in (b"S", b"E"):
            act = np.frombuffer(_read_exact(stdin, ACT_DIM * 4), dtype=np.float32)
            obs, rew, term, trunc, info = core.step(act, full_info=(op == b"E"))
            info_bytes = json.dumps(info).encode("utf-8") if info else b""
            hdr = struct.pack("<fBBI", float(rew), int(term), int(trunc), len(info_bytes))
            stdout.write(obs.tobytes() + hdr + info_bytes)
            stdout.flush()
        else:
            raise ValueError(f"Unknown opcode: {op!r}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--gait-ref", type=Path, default=None)
    p.add_argument("--hand-side", choices=VALID_HAND_SIDES, default=None)
    p.add_argument("--obs-modality", choices=VALID_OBS_MODALITIES, default=MODALITY_NO_TACTILE)
    p.add_argument("--episode-seconds", type=float, default=20.0)
    p.add_argument("--goal-turns", type=float, default=9.0)
    p.add_argument("--dr-level", type=float, default=0.0)
    run_worker_loop(p.parse_args())


if __name__ == "__main__":
    main()

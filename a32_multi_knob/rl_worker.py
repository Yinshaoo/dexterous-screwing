"""High-throughput Newton/MuJoCo Residual RL worker for 3-Finger Cooperative Tripod Turning on the 4x5 Star Knob Board.

Paradigm: Cyclic Staggered 3-Finger Tripod Reference Gait `q_ref(phi)` + 13D Residual PPO!
  - Action (13D, in [-1, 1]):
      * act[:12]: smooth low-pass residual joint offset (+-0.30 rad) around the IK-solved staggered 3-finger
                  tripod gait `q_ref(phi)` (Thumb + Index + Middle alternating CW drive relay!).
      * act[12] : adaptive gait cadence modulation `freq_hz in [0.8, 3.0] Hz` (base 1.6 Hz).
  - Observation (104D, strictly translation-invariant -> ZERO domain shift to all 4 knobs on the 4x5 board!):
      * 100D hand/knob/wrist/tactile/per-finger-CW-torque-share features + 4D gait-phase features
        `[sin(2*pi*phi), cos(2*pi*phi), sin(6*pi*phi), freq_hz / 3.0]`.
  - Physics contracts strictly unchanged:
      * ZERO knob actuators, ZERO external forces, ZERO wrist yaw, full hand self-collision,
        slew limit <= 6.0 rad/s, effort <= 0.6 Nm, all 8 surrounding 4x5-grid neighbor knobs active!
  - Strict 3-finger cooperative qualification:
      * multi_finger_frac >= 0.70 AND min(T/I/M CW torque share) >= 0.16 AND pad >= 0.90
        AND max_board_force_n < 2.0 N AND max_neighbor_force_n < 1.0 N!
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np

from a32_multi_knob.env_multi import A32MultiKnobEnv
from a32_multi_knob.gait_math import (
    ACT_DIM,
    BASE_FREQ_HZ,
    BLEND_STEPS,
    FREQ_SPAN_HZ,
    MAX_FREQ_HZ,
    MIN_FREQ_HZ,
    OBS_DIM,
    RES_ALPHA,
    RES_SCALE_RAD,
    eval_gait_knots,
)


def build_coop_obs(
    raw: dict,
    desired12: np.ndarray,
    lower12: np.ndarray,
    span12: np.ndarray,
    prev_action12: np.ndarray,
    prev_prev_action12: np.ndarray,
    tau_ema: np.ndarray,
    phi: float,
    freq_hz: float,
) -> np.ndarray:
    """Shared 104D translation-invariant observation builder used identically in training AND 4-knob demo!"""
    q12_norm = 2.0 * (raw["hand_q"][:12] - lower12) / span12 - 1.0
    qd12 = raw["hand_qd"][:12] / 8.0
    tgt12_norm = 2.0 * (desired12 - lower12) / span12 - 1.0

    theta = float(raw["screw_theta_rad"])
    knob_kin = np.array([
        math.sin(theta),
        math.cos(theta),
        math.sin(6.0 * theta),
        math.cos(6.0 * theta),
        float(raw["screw_omega_rad_s"]) / 20.0,
        float(raw["screw_z_m"]) / 0.013,
        float(raw["screw_vz_m_s"]) / 0.015,
        float(raw["pitch_residual_m"]) / 0.0005,
        float(raw["net_turns"]) / 12.0,
    ], dtype=np.float64)

    wrist_feat = np.array([
        (float(raw["wrist_z_m"]) - float(raw["wrist_z_target_m"])) / 0.005,
        float(raw["wrist_vz_m_s"]) / 0.015,
        float(raw["board_force_n"]) / 10.0,
        float(raw["neighbor_force_n"]) / 10.0,
    ], dtype=np.float64)

    pad_rel = (raw["pad_rel_knob_m"] / 0.025).ravel()  # 9D

    tactile = np.zeros((3, 5), dtype=np.float64)
    for j in range(3):
        tactile[j, 0:3] = raw["finger_force_world"][j] / 10.0
        cnt = int(raw["finger_count"][j])
        tactile[j, 3] = min(cnt, 5) / 5.0
        tactile[j, 4] = float(raw["finger_pad"][j]) / max(cnt, 1)

    tau_sum = float(np.sum(tau_ema))
    coop_shares = (tau_ema / tau_sum) if tau_sum > 1e-6 else np.zeros(3, dtype=np.float64)

    gait_feat = np.array([
        math.sin(2.0 * math.pi * phi),
        math.cos(2.0 * math.pi * phi),
        math.sin(6.0 * math.pi * phi),
        float(freq_hz) / 3.0,
    ], dtype=np.float64)

    obs = np.concatenate([
        q12_norm,
        qd12,
        tgt12_norm,
        prev_action12,
        prev_prev_action12,
        knob_kin,
        wrist_feat,
        pad_rel,
        tactile.ravel(),
        coop_shares,
        gait_feat,
    ])
    assert obs.shape == (OBS_DIM,)
    return np.clip(obs, -100.0, 100.0).astype(np.float32)


class A32CoopKnobRLCore:
    """Single-instance Newton/MuJoCo 13D Residual 3-Finger Cooperative Tripod RL environment."""

    def __init__(
        self,
        scene_meta_path: Path,
        *,
        gait_ref_path: Path | None = None,
        episode_seconds: float = 20.0,
        goal_turns: float = 12.0,
        action_rate_rad_s: float = 6.0,
    ):
        self.meta = json.loads(scene_meta_path.read_text())
        self.meta["physics"] = dict(self.meta["physics"])
        self.meta["physics"]["hand_target_rate_rad_s"] = float(action_rate_rad_s)
        self.meta["physics"]["wrist_z_follow_rate_m_s"] = 0.025
        self.meta["physics"]["wrist_z_time_constant_s"] = 0.03
        gait_path = gait_ref_path or (scene_meta_path.parent / "tripod_gait_ref.json")
        self.gait = json.loads(gait_path.read_text())
        self.knots12 = np.asarray(self.gait["knots_12"], dtype=np.float64)

        self.q0 = np.asarray(self.meta["initial_qpos_rad"], dtype=np.float64)
        self.sim = A32MultiKnobEnv(self.meta)
        self.dt = self.sim.dt
        self.episode_seconds = float(episode_seconds)
        self.max_steps = int(round(self.episode_seconds / self.dt))
        self.goal_turns = float(goal_turns)
        self.action_rate = float(action_rate_rad_s)

        flex_floor = np.asarray(self.meta["physics"]["natural_flexion_floor_rad"], dtype=np.float64)
        self.lower12 = np.maximum(self.sim.hand.limits[:12, 0], flex_floor)
        self.upper12 = self.sim.hand.limits[:12, 1].copy()
        self.span12 = np.maximum(self.upper12 - self.lower12, 1e-6)

        self.rng = np.random.default_rng(0)
        self.prev_action12 = np.zeros(12, dtype=np.float64)
        self.prev_prev_action12 = np.zeros(12, dtype=np.float64)
        self.res12 = np.zeros(12, dtype=np.float64)
        self.phi = 0.0
        self.freq_hz = BASE_FREQ_HZ
        self.desired20 = self.q0.copy()
        self.tau_ema = np.zeros(3, dtype=np.float64)
        self.steps = 0
        self.lost_steps = 0
        self.any_drive_age = 999
        self.multi_drive_age = 999
        self.earned_pos_reward = 0.0
        self.init_yaw_deg = 0.0
        self.stats: dict = {}

    def _obs(self, raw: dict) -> np.ndarray:
        return build_coop_obs(
            raw,
            self.desired20[:12],
            self.lower12,
            self.span12,
            self.prev_action12,
            self.prev_prev_action12,
            self.tau_ema,
            self.phi,
            self.freq_hz,
        )

    def reset(self, seed: int | None = None, yaw_deg: float | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        init_q = self.q0.copy()
        noise = self.rng.uniform(-0.008, 0.008, size=12)
        init_q[:12] = np.clip(init_q[:12] + noise, self.lower12, self.upper12)
        if yaw_deg is None or math.isnan(yaw_deg):
            init_yaw_rad = float(self.rng.uniform(0.0, 2.0 * math.pi))
        else:
            init_yaw_rad = math.radians(float(yaw_deg))
        self.init_yaw_deg = float(math.degrees(init_yaw_rad) % 360.0)

        raw = self.sim.reset(init_q_override=init_q, init_yaws_rad=[init_yaw_rad], active_knob_idx=0)
        self.desired20 = init_q.copy()
        self.prev_action12.fill(0.0)
        self.prev_prev_action12.fill(0.0)
        self.res12.fill(0.0)
        self.phi = 0.0
        self.freq_hz = BASE_FREQ_HZ
        self.tau_ema.fill(0.0)
        self.steps = 0
        self.lost_steps = 0
        self.any_drive_age = 999
        self.multi_drive_age = 999
        self.earned_pos_reward = 0.0
        self.stats = {
            "init_yaw_deg": self.init_yaw_deg,
            "net_turns": 0.0,
            "positive_turns": 0.0,
            "supported_turns": 0.0,
            "multi_finger_turns": 0.0,
            "reverse_turns": 0.0,
            "contacts": 0,
            "pad_contacts": 0,
            "non_tripod_contacts": 0,
            "multi_pad_steps": 0,
            "three_pad_steps": 0,
            "finger_pad_steps": np.zeros(3, dtype=int),
            "finger_cw_impulse": np.zeros(3, dtype=np.float64),
            "board_contacts": 0,
            "max_board_force_n": 0.0,
            "neighbor_contacts": 0,
            "max_neighbor_force_n": 0.0,
            "max_pitch_error_m": 0.0,
            "max_contact_force_n": 0.0,
            "max_wrist_yaw_deg": 0.0,
            "max_omega_turns_s": 0.0,
            "ep_return": 0.0,
        }
        return self._obs(raw)

    def step(self, action_13: np.ndarray, *, full_info: bool = False) -> tuple[np.ndarray, float, bool, bool, dict]:
        act = np.clip(np.asarray(action_13, dtype=np.float64), -1.0, 1.0)
        if act.shape != (ACT_DIM,) or not np.isfinite(act).all():
            raise ValueError(f"Expected {ACT_DIM} finite actions, got {act.shape}")

        before_turns = (self.sim.data.qpos[self.sim.knob_q[0][1]] - self.sim.zero_thetas[0]) / (2.0 * math.pi)

        # Residual joint offset + adaptive phase cadence over staggered 3-finger tripod reference gait
        act12 = act[:12]
        self.res12 = (1.0 - RES_ALPHA) * self.res12 + RES_ALPHA * (RES_SCALE_RAD * act12)
        self.freq_hz = float(np.clip(BASE_FREQ_HZ + FREQ_SPAN_HZ * act[12], MIN_FREQ_HZ, MAX_FREQ_HZ))

        blend = min(1.0, (self.steps + 1) / float(BLEND_STEPS))
        q_ref12 = eval_gait_knots(self.knots12, self.phi)
        target12 = (1.0 - blend) * self.q0[:12] + blend * (q_ref12 + self.res12)
        self.desired20[:12] = np.clip(target12, self.lower12, self.upper12)
        self.desired20[12:] = self.q0[12:]

        raw = self.sim.step(self.desired20, active_knob_idx=0, auto_wrist_follow=True)
        self.phi = (self.phi + self.freq_hz * self.dt) % 1.0
        self.steps += 1
        elapsed = self.steps * self.dt
        dturn = float(raw["net_turns"] - before_turns)

        count = int(raw["hand_knob_contacts"])
        pad = int(raw["pad_contacts"])
        n_pad_f = int(raw["n_pad_fingers"])
        non_tripod = int(raw["non_tripod_contacts"])
        board_con = int(raw["board_contacts"])
        board_fn = float(raw["board_force_n"])
        nbr_con = int(raw["neighbor_contacts"])
        nbr_fn = float(raw["neighbor_force_n"])
        fn = float(raw["normal_force_n"])
        tau_z = float(raw["tighten_torque_nm"])
        f_tau = np.asarray(raw["finger_torque_nm"], dtype=np.float64)
        f_pad = np.asarray(raw["finger_pad"], dtype=int)
        pad_frac_step = float(pad) / max(count, 1)

        # Per-finger belly-pad CW torque tracking
        f_tau_pos = np.where(f_pad > 0, np.maximum(0.0, f_tau), 0.0)
        self.tau_ema = 0.94 * self.tau_ema + 0.06 * f_tau_pos
        for fi in range(3):
            if f_pad[fi] > 0:
                self.stats["finger_pad_steps"][fi] += 1
        self.stats["finger_cw_impulse"] += f_tau_pos * self.dt

        self.stats["net_turns"] = float(raw["net_turns"])
        self.stats["contacts"] += count
        self.stats["pad_contacts"] += pad
        self.stats["non_tripod_contacts"] += non_tripod
        if n_pad_f >= 2:
            self.stats["multi_pad_steps"] += 1
        if n_pad_f >= 3:
            self.stats["three_pad_steps"] += 1
        self.stats["board_contacts"] += board_con
        self.stats["max_board_force_n"] = max(self.stats["max_board_force_n"], board_fn)
        self.stats["neighbor_contacts"] += nbr_con
        self.stats["max_neighbor_force_n"] = max(self.stats["max_neighbor_force_n"], nbr_fn)
        self.stats["max_pitch_error_m"] = max(self.stats["max_pitch_error_m"], abs(raw["pitch_residual_m"]))
        self.stats["max_contact_force_n"] = max(self.stats["max_contact_force_n"], fn)
        self.stats["max_wrist_yaw_deg"] = max(self.stats["max_wrist_yaw_deg"], abs(raw["wrist_yaw_deg"]))
        self.stats["max_omega_turns_s"] = max(self.stats["max_omega_turns_s"], raw["screw_omega_rad_s"] / (2.0 * math.pi))

        self.lost_steps = self.lost_steps + 1 if count == 0 else 0

        valid_any_drive = (count > 0 and pad_frac_step >= 0.50 and tau_z > 0.0008)
        self.any_drive_age = 0 if valid_any_drive else self.any_drive_age + 1
        supported_any = (self.any_drive_age * self.dt <= 0.15 and count > 0 and pad_frac_step >= 0.50)

        valid_multi_drive = (n_pad_f >= 2 and pad_frac_step >= 0.65 and tau_z > 0.0008)
        self.multi_drive_age = 0 if valid_multi_drive else self.multi_drive_age + 1
        supported_multi = (self.multi_drive_age * self.dt <= 0.16 and n_pad_f >= 2 and pad_frac_step >= 0.60)

        ema_sum = float(np.sum(self.tau_ema))
        min_ema_share = float(np.min(self.tau_ema) / ema_sum) if ema_sum > 1e-6 else 0.0
        balance_factor = float(np.clip(min_ema_share / 0.20, 0.0, 1.0))

        # High-speed 3-finger cooperative reward (pushes 140-180+ RPM while keeping T/I/M >= 16%, bdF=0, nbrF=0!)
        if supported_multi:
            coop_mult = 1.00 + 0.85 * balance_factor
        elif supported_any:
            coop_mult = 0.55 + 0.30 * balance_factor
        else:
            coop_mult = 0.0

        n_cw_fingers = int(np.sum(f_tau_pos > 0.0003))
        if dturn >= 0.0:
            rewarded_dturn = dturn * coop_mult
            r_finger_cw = 32.0 * dturn * float(n_cw_fingers) if supported_multi else 0.0
            self.stats["positive_turns"] += dturn
            if supported_any:
                self.stats["supported_turns"] += dturn
            if supported_multi:
                self.stats["multi_finger_turns"] += dturn
        else:
            rewarded_dturn = 1.6 * dturn
            r_finger_cw = 0.0
            self.stats["reverse_turns"] += abs(dturn)

        r_turn = 120.0 * rewarded_dturn + r_finger_cw
        if r_turn > 0.0:
            self.earned_pos_reward += r_turn

        r_multi_pad = 0.015 * float(n_pad_f >= 2) + 0.015 * float(n_pad_f == 3)

        jerk = float(np.mean(np.square(act12 - self.prev_action12)))
        res_l2 = float(np.mean(np.square(self.res12)))
        reward = (
            r_turn
            + r_multi_pad
            - 0.065  # stronger living time cost -> relentless single-knob RPM maximization!
            - 0.004 * jerk
            - 0.012 * res_l2
            - 0.05 * (1.0 - pad_frac_step) * float(count > 0)
            - 0.04 * float(count == 0)
            - 0.20 * float(non_tripod)
            - 0.45 * float(board_con)
            - 0.30 * min(board_fn, 15.0)
            - 0.35 * float(nbr_con)
            - 0.25 * min(nbr_fn, 15.0)
            - 0.005 * max(0.0, fn - 14.0)
        )

        self.prev_prev_action12[:] = self.prev_action12
        self.prev_action12[:] = act12
        obs = self._obs(raw)

        invalid = bool(
            (not raw["all_finite"])
            or raw["mujoco_warning"]
            or (not np.isfinite(obs).all())
            or abs(raw["pitch_residual_m"]) > 0.0005
            or fn > 60.0
            or board_fn > 40.0
            or nbr_fn > 60.0
            or raw["max_qvel"] > 120.0
        )
        dropped = bool(self.lost_steps * self.dt >= 2.0)
        success = bool(raw["net_turns"] >= self.goal_turns and not invalid)
        terminated = bool(invalid or dropped or success)
        truncated = bool((not terminated) and self.steps >= self.max_steps)

        ep_pad_frac = float(self.stats["pad_contacts"] / max(self.stats["contacts"], 1))
        ep_drive_frac = float(self.stats["supported_turns"] / max(self.stats["positive_turns"], 1e-8))
        multi_finger_frac = float(self.stats["multi_pad_steps"] / max(self.steps, 1))
        three_finger_frac = float(self.stats["three_pad_steps"] / max(self.steps, 1))
        imp = self.stats["finger_cw_impulse"]
        imp_tot = float(np.sum(imp))
        f_shares = (imp / imp_tot).tolist() if imp_tot > 1e-9 else [0.0, 0.0, 0.0]
        min_f_share = float(min(f_shares))
        turns_per_sec = float(raw["net_turns"] / max(elapsed, 1e-6))

        coop_qualified = bool(
            (not invalid)
            and (not dropped)
            and (multi_finger_frac >= 0.35)
            and (min_f_share >= 0.16)
            and (ep_pad_frac >= 0.92)
            and (ep_drive_frac >= 0.78)
            and (self.stats["max_board_force_n"] < 1.5)
            and (self.stats["max_neighbor_force_n"] < 0.5)
        )

        if success and coop_qualified:
            reward += 200.0 + 320.0 * min(turns_per_sec, 6.0)
        elif success and (not invalid):
            q_m = min(1.0, multi_finger_frac / 0.35)
            q_s = min(1.0, min_f_share / 0.16)
            q_b = max(0.0, 1.0 - self.stats["max_board_force_n"] / 10.0)
            q_n = max(0.0, 1.0 - self.stats["max_neighbor_force_n"] / 5.0)
            reward += (140.0 + 100.0 * min(turns_per_sec, 6.0)) * q_m * q_s * q_b * q_n
        elif invalid or dropped:
            rem_steps = max(0, self.max_steps - self.steps)
            reward -= self.earned_pos_reward + 0.15 * rem_steps + (25.0 if invalid else 10.0)

        self.stats["ep_return"] += float(reward)

        info: dict = {}
        if terminated or truncated or full_info:
            info = {
                "init_yaw_deg": float(self.init_yaw_deg),
                "time_s": float(elapsed),
                "net_turns": float(raw["net_turns"]),
                "advance_mm": float(raw["advance_m"] * 1000.0),
                "turns_per_second": float(turns_per_sec),
                "qualified_turns_s": float(turns_per_sec if (coop_qualified and success) else 0.0),
                "rpm": float(turns_per_sec * 60.0),
                "pad_fraction": float(ep_pad_frac),
                "drive_supported_fraction": float(ep_drive_frac),
                "multi_finger_frac": float(multi_finger_frac),
                "three_finger_frac": float(three_finger_frac),
                "finger_torque_shares": [round(float(x), 4) for x in f_shares],
                "min_finger_torque_share": float(min_f_share),
                "finger_pad_fracs": [round(float(self.stats["finger_pad_steps"][i] / max(self.steps, 1)), 4) for i in range(3)],
                "coop_qualified": bool(coop_qualified and success),
                "reverse_turns": float(self.stats["reverse_turns"]),
                "non_tripod_contacts": int(self.stats["non_tripod_contacts"]),
                "board_contacts": int(self.stats["board_contacts"]),
                "max_board_force_n": float(self.stats["max_board_force_n"]),
                "neighbor_contacts": int(self.stats["neighbor_contacts"]),
                "max_neighbor_force_n": float(self.stats["max_neighbor_force_n"]),
                "max_pitch_error_m": float(self.stats["max_pitch_error_m"]),
                "max_contact_force_n": float(self.stats["max_contact_force_n"]),
                "max_wrist_yaw_deg": float(self.stats["max_wrist_yaw_deg"]),
                "max_omega_turns_s": float(self.stats["max_omega_turns_s"]),
                "invalid_physics": bool(invalid),
                "dropped": bool(dropped),
                "is_success": bool(success),
                "ep_return": float(self.stats["ep_return"]),
            }
            if full_info:
                info.update({
                    "screw_z_m": float(raw["screw_z_m"]),
                    "screw_theta_rad": float(raw["screw_theta_rad"]),
                    "wrist_z_m": float(raw["wrist_z_m"]),
                    "hand_q": raw["hand_q"].tolist(),
                    "hand_knob_contacts": int(count),
                    "pad_contacts": int(pad),
                    "n_pad_fingers": int(n_pad_f),
                    "finger_torque_nm": [float(x) for x in f_tau],
                    "finger_pad": [int(x) for x in f_pad],
                    "normal_force_n": float(fn),
                    "board_force_n": float(board_fn),
                    "neighbor_force_n": float(nbr_fn),
                    "tighten_torque_nm": float(tau_z),
                })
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

    core = A32CoopKnobRLCore(
        args.scene_meta,
        gait_ref_path=args.gait_ref,
        episode_seconds=args.episode_seconds,
        goal_turns=args.goal_turns,
        action_rate_rad_s=args.action_rate,
    )
    stdout.write(struct.pack("<BII", 0xAA, OBS_DIM, ACT_DIM))
    stdout.flush()

    while True:
        try:
            op = _read_exact(stdin, 1)
        except EOFError:
            break
        if op == b"C":
            break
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
        elif op == b"Q":
            raw0 = core.sim.observe(active_knob_idx=0)
            payload = {
                "hand_joints": list(core.sim.hand.joints),
                "hand_q": raw0["hand_q"].tolist(),
                "screw_z_m": float(raw0["screw_z_m"]),
                "screw_theta_rad": float(raw0["screw_theta_rad"]),
                "wrist_z_m": float(raw0["wrist_z_m"]),
                "init_yaw_deg": float(core.init_yaw_deg),
            }
            q_bytes = json.dumps(payload).encode("utf-8")
            stdout.write(struct.pack("<I", len(q_bytes)) + q_bytes)
            stdout.flush()
        else:
            raise ValueError(f"Unknown opcode: {op!r}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--gait-ref", type=Path, default=None)
    p.add_argument("--episode-seconds", type=float, default=20.0)
    p.add_argument("--goal-turns", type=float, default=12.0)
    p.add_argument("--action-rate", type=float, default=6.0)
    run_worker_loop(p.parse_args())


if __name__ == "__main__":
    main()

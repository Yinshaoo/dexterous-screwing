"""High-throughput Newton/MuJoCo RL worker for A3.2 + 25 mm 6-Lobe Star Knob Board.

Communicates over a clean detached binary IPC fd (immune to Warp/Newton stdout banners).
Enforces all physical contracts:
  - 12D active tripod finger velocity actions (thumb, index, middle); Ring/Little tucked high & clear.
  - 1-DoF automatic axial wrist_z follow ONLY (ZERO wrist yaw).
  - Full 360-degree initial knob yaw randomization (covering every petal peak & valley).
  - Positive turn progress strictly gated by distal belly-pad contact AND CW tangential torque support.
  - Explicit board/insert collision force auditing & penalty (zero board-dragging shortcuts).
  - Strict failure revocation (100% of earned positive turn reward revoked on invalid/drop).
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

from a32_knob_board.env_knob import A32KnobBoardEnv


OBS_DIM = 96
ACT_DIM = 12


class A32KnobSpeedRLCore:
    """Single-instance Newton/MuJoCo speed-turning RL environment for the 25 mm 6-lobe star knob."""

    def __init__(
        self,
        scene_meta_path: Path,
        *,
        episode_seconds: float = 18.0,
        goal_turns: float = 12.0,
        action_rate_rad_s: float = 6.5,
    ):
        self.meta = json.loads(scene_meta_path.read_text())
        self.physics = dict(self.meta["physics"])
        self.physics["hand_target_rate_rad_s"] = float(action_rate_rad_s)
        self.q0 = np.asarray(self.meta["initial_qpos_rad"], dtype=np.float64)
        self.sim = A32KnobBoardEnv(
            Path(self.meta["scene_xml"]),
            self.q0,
            self.physics,
            self.meta["belly_pad_zones"],
        )
        self.dt = self.sim.dt
        self.episode_seconds = float(episode_seconds)
        self.max_steps = int(round(self.episode_seconds / self.dt))
        self.goal_turns = float(goal_turns)
        self.action_rate = float(action_rate_rad_s)

        flex_floor = np.asarray(self.physics["natural_flexion_floor_rad"], dtype=np.float64)
        self.lower12 = np.maximum(self.sim.hand.limits[:12, 0], flex_floor)
        self.upper12 = self.sim.hand.limits[:12, 1].copy()
        self.span12 = np.maximum(self.upper12 - self.lower12, 1e-6)

        self.rng = np.random.default_rng(0)
        self.prev_action = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_prev_action = np.zeros(ACT_DIM, dtype=np.float64)
        self.desired20 = self.q0.copy()
        self.steps = 0
        self.lost_steps = 0
        self.drive_age = 999
        self.earned_pos_reward = 0.0
        self.init_yaw_deg = 0.0
        self.stats: dict = {}

    def _build_obs(self, raw: dict) -> np.ndarray:
        q12_norm = 2.0 * (raw["hand_q"][:12] - self.lower12) / self.span12 - 1.0
        qd12 = raw["hand_qd"][:12] / 8.0
        tgt12_norm = 2.0 * (self.desired20[:12] - self.lower12) / self.span12 - 1.0

        theta = raw["screw_theta_rad"]
        # sin(6*theta), cos(6*theta) encode exact 6-lobe petal orientation!
        knob_kin = np.array([
            math.sin(theta),
            math.cos(theta),
            math.sin(6.0 * theta),
            math.cos(6.0 * theta),
            raw["screw_omega_rad_s"] / 20.0,
            raw["screw_z_m"] / 0.013,
            raw["screw_vz_m_s"] / 0.015,
            raw["pitch_residual_m"] / 0.0005,
            raw["net_turns"] / 12.0,
        ], dtype=np.float64)

        wrist_feat = np.array([
            (raw["wrist_z_m"] - raw["wrist_z_target_m"]) / 0.005,
            raw["wrist_vz_m_s"] / 0.015,
            raw["board_force_n"] / 10.0,
        ], dtype=np.float64)

        pad_rel = (raw["pad_rel_knob_m"] / 0.025).ravel()  # 9D

        tactile = np.zeros((3, 5), dtype=np.float64)
        for j in range(3):
            tactile[j, 0:3] = raw["finger_force_world"][j] / 10.0
            cnt = int(raw["finger_count"][j])
            tactile[j, 3] = min(cnt, 5) / 5.0
            tactile[j, 4] = float(raw["finger_pad"][j]) / max(cnt, 1)

        obs = np.concatenate([
            q12_norm,
            qd12,
            tgt12_norm,
            self.prev_action,
            self.prev_prev_action,
            knob_kin,
            wrist_feat,
            pad_rel,
            tactile.ravel(),
        ])
        return np.clip(obs, -100.0, 100.0).astype(np.float32)

    def reset(self, seed: int | None = None, yaw_deg: float | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        init_q = self.q0.copy()
        noise = self.rng.uniform(-0.010, 0.010, size=12)
        init_q[:12] = np.clip(init_q[:12] + noise, self.lower12, self.upper12)
        if yaw_deg is None or math.isnan(yaw_deg):
            init_yaw_rad = float(self.rng.uniform(0.0, 2.0 * math.pi))
        else:
            init_yaw_rad = math.radians(float(yaw_deg))
        self.init_yaw_deg = float(math.degrees(init_yaw_rad) % 360.0)

        raw = self.sim.reset(init_q_override=init_q, init_yaw_rad=init_yaw_rad)
        self.desired20 = init_q.copy()
        self.prev_action.fill(0.0)
        self.prev_prev_action.fill(0.0)
        self.steps = 0
        self.lost_steps = 0
        self.drive_age = 999
        self.earned_pos_reward = 0.0
        self.stats = {
            "init_yaw_deg": self.init_yaw_deg,
            "net_turns": 0.0,
            "positive_turns": 0.0,
            "supported_turns": 0.0,
            "reverse_turns": 0.0,
            "contacts": 0,
            "pad_contacts": 0,
            "non_tripod_contacts": 0,
            "board_contacts": 0,
            "max_board_force_n": 0.0,
            "max_pitch_error_m": 0.0,
            "max_contact_force_n": 0.0,
            "max_wrist_yaw_deg": 0.0,
            "max_omega_turns_s": 0.0,
            "ep_return": 0.0,
        }
        return self._build_obs(raw)

    def step(self, action_12: np.ndarray, *, full_info: bool = False) -> tuple[np.ndarray, float, bool, bool, dict]:
        act = np.clip(np.asarray(action_12, dtype=np.float64), -1.0, 1.0)
        if act.shape != (ACT_DIM,) or not np.isfinite(act).all():
            raise ValueError("Expected 12 finite actions")

        before_turns = (self.sim.data.qpos[self.sim.screw_q[1]] - self.sim.zero_theta) / (2.0 * math.pi)
        self.desired20[:12] = np.clip(
            self.desired20[:12] + act * self.action_rate * self.dt,
            self.lower12,
            self.upper12,
        )
        self.desired20[12:] = self.q0[12:]

        raw = self.sim.step(self.desired20, auto_wrist_follow=True)
        self.steps += 1
        elapsed = self.steps * self.dt
        dturn = float(raw["net_turns"] - before_turns)

        count = int(raw["hand_knob_contacts"])
        pad = int(raw["pad_contacts"])
        non_tripod = int(raw["non_tripod_contacts"])
        board_con = int(raw["board_contacts"])
        board_fn = float(raw["board_force_n"])
        fn = float(raw["normal_force_n"])
        tau_z = float(raw["tighten_torque_nm"])
        pad_frac_step = float(pad) / max(count, 1)

        self.stats["net_turns"] = float(raw["net_turns"])
        self.stats["contacts"] += count
        self.stats["pad_contacts"] += pad
        self.stats["non_tripod_contacts"] += non_tripod
        self.stats["board_contacts"] += board_con
        self.stats["max_board_force_n"] = max(self.stats["max_board_force_n"], board_fn)
        self.stats["max_pitch_error_m"] = max(self.stats["max_pitch_error_m"], abs(raw["pitch_residual_m"]))
        self.stats["max_contact_force_n"] = max(self.stats["max_contact_force_n"], fn)
        self.stats["max_wrist_yaw_deg"] = max(self.stats["max_wrist_yaw_deg"], abs(raw["wrist_yaw_deg"]))
        self.stats["max_omega_turns_s"] = max(self.stats["max_omega_turns_s"], raw["screw_omega_rad_s"] / (2.0 * math.pi))

        self.lost_steps = self.lost_steps + 1 if count == 0 else 0

        # Anti-exploit belly-pad + tangential CW torque gate (threshold 0.0008 Nm for 1 mNm M6 thread)
        valid_drive = (count > 0 and pad_frac_step >= 0.5 and tau_z > 0.0008)
        self.drive_age = 0 if valid_drive else self.drive_age + 1
        supported = (self.drive_age * self.dt <= 0.15 and count > 0 and pad_frac_step >= 0.5)

        if dturn >= 0.0:
            rewarded_dturn = dturn * float(supported)
            self.stats["positive_turns"] += dturn
            self.stats["supported_turns"] += rewarded_dturn
        else:
            rewarded_dturn = 1.5 * dturn
            self.stats["reverse_turns"] += abs(dturn)

        r_turn = 110.0 * rewarded_dturn
        if r_turn > 0.0:
            self.earned_pos_reward += r_turn

        jerk = float(np.mean(np.square(act - self.prev_action)))
        act_l2 = float(np.mean(np.square(act)))
        reward = (
            r_turn
            - 0.04  # living time cost -> strong incentive to maximize real turns/s
            - 0.004 * jerk
            - 0.001 * act_l2
            - 0.04 * (1.0 - pad_frac_step) * float(count > 0)
            - 0.03 * float(count == 0)
            - 0.15 * float(non_tripod)
            - 0.20 * float(board_con)
            - 0.15 * board_fn
            - 0.005 * max(0.0, fn - 10.0)
        )

        self.prev_prev_action[:] = self.prev_action
        self.prev_action[:] = act
        obs = self._build_obs(raw)

        invalid = bool(
            (not raw["all_finite"])
            or raw["mujoco_warning"]
            or (not np.isfinite(obs).all())
            or abs(raw["pitch_residual_m"]) > 0.0005
            or fn > 60.0
            or board_fn > 15.0
            or raw["max_qvel"] > 120.0
        )
        dropped = bool(self.lost_steps * self.dt >= 2.0)
        success = bool(raw["net_turns"] >= self.goal_turns and not invalid)
        terminated = bool(invalid or dropped or success)
        truncated = bool((not terminated) and self.steps >= self.max_steps)

        ep_pad_frac = float(self.stats["pad_contacts"] / max(self.stats["contacts"], 1))
        ep_drive_frac = float(self.stats["supported_turns"] / max(self.stats["positive_turns"], 1e-8))
        turns_per_sec = float(raw["net_turns"] / max(elapsed, 1e-6))

        if success and ep_pad_frac >= 0.80 and ep_drive_frac >= 0.75 and self.stats["max_board_force_n"] < 2.0:
            reward += 150.0 + 120.0 * min(turns_per_sec, 6.0)
        elif invalid or dropped:
            rem_steps = max(0, self.max_steps - self.steps)
            reward -= self.earned_pos_reward + 0.15 * rem_steps + (25.0 if invalid else 10.0)

        self.stats["ep_return"] += float(reward)

        info: dict = {}
        if terminated or truncated or full_info:
            qualified = (
                (not invalid)
                and (not dropped)
                and (ep_pad_frac >= 0.80)
                and (ep_drive_frac >= 0.70)
                and (self.stats["max_board_force_n"] < 5.0)
            )
            info = {
                "init_yaw_deg": float(self.init_yaw_deg),
                "time_s": float(elapsed),
                "net_turns": float(raw["net_turns"]),
                "advance_mm": float(raw["advance_m"] * 1000.0),
                "turns_per_second": float(turns_per_sec),
                "qualified_turns_s": float(turns_per_sec if qualified else 0.0),
                "rpm": float(turns_per_sec * 60.0),
                "pad_fraction": float(ep_pad_frac),
                "drive_supported_fraction": float(ep_drive_frac),
                "reverse_turns": float(self.stats["reverse_turns"]),
                "non_tripod_contacts": int(self.stats["non_tripod_contacts"]),
                "board_contacts": int(self.stats["board_contacts"]),
                "max_board_force_n": float(self.stats["max_board_force_n"]),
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
                    "normal_force_n": float(fn),
                    "board_force_n": float(board_fn),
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

    core = A32KnobSpeedRLCore(
        args.scene_meta,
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
        elif op == b"R":  # Reset(seed: int32, yaw_deg: float32; NaN -> random 360 deg)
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
            raw0 = core.sim.observe()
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
    p.add_argument("--episode-seconds", type=float, default=18.0)
    p.add_argument("--goal-turns", type=float, default=12.0)
    p.add_argument("--action-rate", type=float, default=6.5)
    run_worker_loop(p.parse_args())


if __name__ == "__main__":
    main()

"""Binary-IPC Newton/MuJoCo worker for continuous 4-knob sequential execution on the 4x5 birch board."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np

from a32_multi_knob.env_multi import A32MultiKnobEnv
from a32_multi_knob.rl_worker import BASE_FREQ_HZ, OBS_DIM, build_coop_obs


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("IPC stream closed")
        buf.extend(chunk)
    return bytes(buf)


def run_demo_worker(scene_meta_path: Path, action_rate: float) -> None:
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    stdout = os.fdopen(proto_fd, "wb", buffering=0)
    stdin = sys.stdin.buffer

    meta = json.loads(scene_meta_path.read_text())
    meta["physics"] = dict(meta["physics"])
    meta["physics"]["hand_target_rate_rad_s"] = float(action_rate)
    sim = A32MultiKnobEnv(meta)

    flex_floor = np.asarray(meta["physics"]["natural_flexion_floor_rad"], dtype=np.float64)
    lower12 = np.maximum(sim.hand.limits[:12, 0], flex_floor)
    upper12 = sim.hand.limits[:12, 1].copy()
    span12 = np.maximum(upper12 - lower12, 1e-6)

    init_info = {
        "n_knobs": sim.n_knobs,
        "dt": sim.dt,
        "hand_joints": list(sim.hand.joints),
        "wrist_joints": list(sim.wrist_joint_names),
        "q0": sim.initial_command.tolist(),
        "lower12": lower12.tolist(),
        "upper12": upper12.tolist(),
        "active_knobs": sim.active_knob_specs,
        "contract": sim.contract_summary(),
    }
    b0 = json.dumps(init_info).encode("utf-8")
    stdout.write(struct.pack("<BI", 0xAB, len(b0)) + b0)
    stdout.flush()

    def _pack_raw(raw: dict) -> dict:
        return {
            "time_s": float(raw["time_s"]),
            "active_knob_idx": int(raw["active_knob_idx"]),
            "hand_q": raw["hand_q"].tolist(),
            "hand_qd": raw["hand_qd"].tolist(),
            "wrist_q_all": raw["wrist_q_all"].tolist(),
            "wrist_z_m": float(raw["wrist_z_m"]),
            "wrist_z_target_m": float(raw["wrist_z_target_m"]),
            "wrist_yaw_deg": float(raw["wrist_yaw_deg"]),
            "screw_z_m": float(raw["screw_z_m"]),
            "screw_theta_rad": float(raw["screw_theta_rad"]),
            "screw_omega_rad_s": float(raw["screw_omega_rad_s"]),
            "net_turns": float(raw["net_turns"]),
            "advance_m": float(raw["advance_m"]),
            "pitch_residual_m": float(raw["pitch_residual_m"]),
            "all_knob_turns": [float(x) for x in raw["all_knob_turns"]],
            "all_knob_zs": [float(x) for x in raw["all_knob_zs"]],
            "all_knob_thetas": [float(x) for x in raw["all_knob_thetas"]],
            "hand_knob_contacts": int(raw["hand_knob_contacts"]),
            "pad_contacts": int(raw["pad_contacts"]),
            "n_pad_fingers": int(raw["n_pad_fingers"]),
            "n_contact_fingers": int(raw["n_contact_fingers"]),
            "non_tripod_contacts": int(raw["non_tripod_contacts"]),
            "board_contacts": int(raw["board_contacts"]),
            "board_force_n": float(raw["board_force_n"]),
            "neighbor_contacts": int(raw["neighbor_contacts"]),
            "neighbor_force_n": float(raw["neighbor_force_n"]),
            "normal_force_n": float(raw["normal_force_n"]),
            "tighten_torque_nm": float(raw["tighten_torque_nm"]),
            "finger_torque_nm": [float(x) for x in raw["finger_torque_nm"]],
            "finger_pad": [int(x) for x in raw["finger_pad"]],
            "finger_count": [int(x) for x in raw["finger_count"]],
            "mujoco_warning": bool(raw["mujoco_warning"]),
            "all_finite": bool(raw["all_finite"]),
        }

    while True:
        try:
            op = _read_exact(stdin, 1)
        except EOFError:
            break
        if op == b"C":
            break
        elif op == b"R":
            (nbytes,) = struct.unpack("<I", _read_exact(stdin, 4))
            req = json.loads(_read_exact(stdin, nbytes).decode("utf-8"))
            yaws = req["init_yaws_rad"]
            act_idx = int(req.get("active_knob_idx", 0))
            init_q = np.asarray(req["init_q"], dtype=np.float64) if req.get("init_q") is not None else None
            raw = sim.reset(init_q_override=init_q, init_yaws_rad=yaws, active_knob_idx=act_idx)
            obs104 = build_coop_obs(
                raw,
                sim.command[:12],
                lower12,
                span12,
                np.zeros(12, dtype=np.float64),
                np.zeros(12, dtype=np.float64),
                np.zeros(3, dtype=np.float64),
                0.0,
                BASE_FREQ_HZ,
            )
            payload = {"raw": _pack_raw(raw), "obs": obs104.tolist()}
            pb = json.dumps(payload).encode("utf-8")
            stdout.write(struct.pack("<I", len(pb)) + pb)
            stdout.flush()
        elif op == b"T":
            (nbytes,) = struct.unpack("<I", _read_exact(stdin, 4))
            req = json.loads(_read_exact(stdin, nbytes).decode("utf-8"))
            hand_tgt = np.asarray(req["hand_target_20"], dtype=np.float64)
            act_idx = int(req["active_knob_idx"])
            auto_follow = bool(req["auto_wrist_follow"])
            w_ovr = np.asarray(req["wrist_target_override"], dtype=np.float64) if req.get("wrist_target_override") is not None else None
            raw = sim.step(hand_tgt, active_knob_idx=act_idx, auto_wrist_follow=auto_follow, wrist_target_override=w_ovr)
            # Update tau_ema identically to rl_worker.py BEFORE building obs100!
            tau_ema_in = np.asarray(req.get("tau_ema", [0.0] * 3), dtype=np.float64)
            f_tau_pos = np.where(raw["finger_pad"] > 0, np.maximum(0.0, raw["finger_torque_nm"]), 0.0)
            tau_ema_out = 0.94 * tau_ema_in + 0.06 * f_tau_pos if bool(req.get("update_tau_ema", True)) else np.zeros(3, dtype=np.float64)
            obs104 = build_coop_obs(
                raw,
                hand_tgt[:12],
                lower12,
                span12,
                np.asarray(req.get("prev_action", [0.0] * 12), dtype=np.float64),
                np.asarray(req.get("prev_prev_action", [0.0] * 12), dtype=np.float64),
                tau_ema_out,
                float(req.get("phi", 0.0)),
                float(req.get("freq_hz", BASE_FREQ_HZ)),
            )
            assert obs104.shape == (OBS_DIM,)
            payload = {"raw": _pack_raw(raw), "obs": obs104.tolist(), "tau_ema": tau_ema_out.tolist()}
            pb = json.dumps(payload).encode("utf-8")
            stdout.write(struct.pack("<I", len(pb)) + pb)
            stdout.flush()
        else:
            raise ValueError(f"Unknown opcode {op!r}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--action-rate", type=float, default=5.5)
    args = p.parse_args()
    run_demo_worker(args.scene_meta, args.action_rate)


if __name__ == "__main__":
    main()

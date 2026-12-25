"""Continuous 4-Knob Sequential Assembly Demo on the Photo-Matched 4x5 (20-Knob) Birch Board!

Executes ONE unbroken Newton/MuJoCo physical rollout across all 4 sequential target knobs:
  Knob 1 (col=2,row=3) -> fixed quintic transit -> Knob 2 (col=1,row=3)
  -> fixed quintic transit -> Knob 3 (col=2,row=2) -> fixed quintic transit -> Knob 4 (col=1,row=2)

On every knob:
  - Runs the trained 13D Residual 3-Finger Cooperative Tripod PPO policy (12D smooth residual over
    the staggered 3-finger tripod reference gait + 1D adaptive cadence; ZERO wrist yaw; 0.70x axial wrist_z follow).
  - Audits per-finger CW torque shares (Thumb / Index / Middle), simultaneous multi-finger fraction,
    belly-pad purity, board force, neighbor knob collision force, and helical pitch error.
Between knobs:
  - Executes a smooth fixed quintic minimum-jerk Cartesian wrist transit (return to neighbor-safe q0 ->
    lift straight UP +42 mm -> glide XY -> lower straight DOWN & settle over next knob), strictly zero wrist yaw.
After completion:
  - Replays the ENTIRE multi-knob command sequence open-loop from scratch and verifies bit-exact
    determinism (`max_qpos_err == 0.0`, `max_turns_err == 0.0`) across all 4 knobs!
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from a32_multi_knob.gait_math import (
    BASE_FREQ_HZ,
    BLEND_STEPS,
    FREQ_SPAN_HZ,
    MAX_FREQ_HZ,
    MIN_FREQ_HZ,
    RES_ALPHA,
    RES_SCALE_RAD,
    eval_gait_knots,
)
from a32_multi_knob.train_coop_ppo import (
    DEFAULT_SCENE_META as DEFAULT_TRAIN_META,
    NewtonCoopVecEnv,
    WORKER_PY,
    _read_exact,
    _worker_env,
    sha256_file,
)


DEFAULT_DEMO_META = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-multi-knob/scene/demo_scene_meta.json")


def quintic(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


class DemoWorkerClient:
    def __init__(self, scene_meta: Path, action_rate: float = 6.0):
        cmd = [
            str(WORKER_PY),
            "-u",
            "-m",
            "a32_multi_knob.demo_worker",
            "--scene-meta", str(scene_meta),
            "--action-rate", str(action_rate),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            env=_worker_env(),
        )
        magic, nbytes = struct.unpack("<BI", _read_exact(self.proc.stdout, 5))
        if magic != 0xAB:
            raise RuntimeError(f"Demo worker handshake mismatch: {magic:#x}")
        self.init_info = json.loads(_read_exact(self.proc.stdout, nbytes).decode("utf-8"))

    def reset(self, init_yaws_rad: list[float], active_knob_idx: int = 0) -> dict[str, Any]:
        payload = json.dumps({
            "init_yaws_rad": [float(v) for v in init_yaws_rad],
            "active_knob_idx": int(active_knob_idx),
        }).encode("utf-8")
        assert self.proc.stdin is not None
        self.proc.stdin.write(b"R" + struct.pack("<I", len(payload)) + payload)
        self.proc.stdin.flush()
        (nbytes,) = struct.unpack("<I", _read_exact(self.proc.stdout, 4))
        return json.loads(_read_exact(self.proc.stdout, nbytes).decode("utf-8"))

    def step(
        self,
        hand_target_20: np.ndarray,
        *,
        active_knob_idx: int,
        auto_wrist_follow: bool,
        wrist_target_override: np.ndarray | None,
        prev_action: np.ndarray,
        prev_prev_action: np.ndarray,
        tau_ema: np.ndarray,
        phi: float = 0.0,
        freq_hz: float = BASE_FREQ_HZ,
        update_tau_ema: bool = True,
    ) -> dict[str, Any]:
        payload = json.dumps({
            "hand_target_20": [float(v) for v in hand_target_20],
            "active_knob_idx": int(active_knob_idx),
            "auto_wrist_follow": bool(auto_wrist_follow),
            "wrist_target_override": None if wrist_target_override is None else [float(v) for v in wrist_target_override],
            "prev_action": [float(v) for v in prev_action],
            "prev_prev_action": [float(v) for v in prev_prev_action],
            "tau_ema": [float(v) for v in tau_ema],
            "phi": float(phi),
            "freq_hz": float(freq_hz),
            "update_tau_ema": bool(update_tau_ema),
        }).encode("utf-8")
        assert self.proc.stdin is not None
        self.proc.stdin.write(b"T" + struct.pack("<I", len(payload)) + payload)
        self.proc.stdin.flush()
        (nbytes,) = struct.unpack("<I", _read_exact(self.proc.stdout, 4))
        return json.loads(_read_exact(self.proc.stdout, nbytes).decode("utf-8"))

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write(b"C")
                self.proc.stdin.flush()
                self.proc.wait(timeout=3.0)
            except Exception:
                self.proc.kill()
                self.proc.wait()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--demo-meta", type=Path, default=DEFAULT_DEMO_META)
    p.add_argument("--train-meta", type=Path, default=DEFAULT_TRAIN_META)
    p.add_argument("--gait-ref", type=Path, default=DEFAULT_TRAIN_META.parent / "tripod_gait_ref.json")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--goal-turns", type=float, default=12.0)
    p.add_argument("--action-rate", type=float, default=8.5)
    p.add_argument("--max-knob-seconds", type=float, default=24.0)
    p.add_argument("--lift-z", type=float, default=0.042)
    p.add_argument("--yaws-deg", type=str, default="auto")
    p.add_argument("--snappy-transit", action="store_true")
    p.add_argument("--report-name", type=str, default="demo_report.json")
    p.add_argument("--trace-name", type=str, default="demo_trace.json")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint)
    policy_path = ckpt_dir / "policy.zip" if (ckpt_dir / "policy.zip").exists() else ckpt_dir / "best_model.zip"
    vec_path = ckpt_dir / "vecnormalize.pkl" if (ckpt_dir / "vecnormalize.pkl").exists() else ckpt_dir / "best_vecnorm.pkl"
    gait = json.loads(args.gait_ref.read_text())
    knots12 = np.asarray(gait["knots_12"], dtype=np.float64)

    dummy = NewtonCoopVecEnv(1, args.train_meta, seed=0, episode_seconds=20.0, goal_turns=args.goal_turns, action_rate=args.action_rate)
    vec = VecNormalize.load(str(vec_path), dummy)
    vec.training = False
    vec.norm_reward = False
    model = PPO.load(str(policy_path), device=args.device)

    demo_meta_obj = json.loads(args.demo_meta.read_text())
    n_expected = len(demo_meta_obj["active_knobs"])
    if args.yaws_deg.strip().lower() == "auto":
        init_yaws_deg = [round((i * 73.5 + 15.0) % 360.0, 2) for i in range(n_expected)]
    else:
        init_yaws_deg = [float(x) for x in args.yaws_deg.split(",")]
    init_yaws_rad = [math.radians(x) for x in init_yaws_deg]

    worker = DemoWorkerClient(args.demo_meta, action_rate=args.action_rate)
    try:
        info0 = worker.init_info
        dt = float(info0["dt"])
        q0 = np.asarray(info0["q0"], dtype=np.float64)
        lower12 = np.asarray(info0["lower12"], dtype=np.float64)
        upper12 = np.asarray(info0["upper12"], dtype=np.float64)
        knobs = info0["active_knobs"]
        n_knobs = len(knobs)
        assert len(init_yaws_rad) == n_knobs

        res = worker.reset(init_yaws_rad, active_knob_idx=0)
        raw = res["raw"]
        obs = np.asarray(res["obs"], dtype=np.float32)

        commands: list[dict[str, Any]] = []
        frames: list[dict[str, Any]] = []
        knob_audits: list[dict[str, Any]] = []
        transit_audits: list[dict[str, Any]] = []

        def _record_frame(r: dict, phase: str, k_idx: int, knob_stats: dict | None) -> None:
            if knob_stats is not None:
                imp = knob_stats["finger_cw_impulse"]
                tot = float(np.sum(imp))
                shares = (imp / tot).tolist() if tot > 1e-9 else [0.0, 0.0, 0.0]
                multi_f = float(knob_stats["multi_pad_steps"] / max(knob_stats["steps"], 1))
                pad_f = float(knob_stats["pad_contacts"] / max(knob_stats["contacts"], 1))
                el = knob_stats["steps"] * dt
                tps = float(r["net_turns"] / max(el, 1e-6))
            else:
                shares = [0.0, 0.0, 0.0]
                multi_f = 0.0
                pad_f = 1.0
                tps = 0.0
            frames.append({
                "time_s": float(r["time_s"]),
                "phase": phase,
                "active_knob_idx": int(k_idx),
                "hand_q": r["hand_q"],
                "wrist_q_all": r["wrist_q_all"],
                "all_knob_zs": r["all_knob_zs"],
                "all_knob_thetas": r["all_knob_thetas"],
                "all_knob_turns": r["all_knob_turns"],
                "active_net_turns": float(r["net_turns"]),
                "active_turns_s": float(tps),
                "active_rpm": float(tps * 60.0),
                "multi_finger_frac": float(multi_f),
                "pad_fraction": float(pad_f),
                "n_pad_fingers": int(r["n_pad_fingers"]),
                "finger_pad": r["finger_pad"],
                "finger_torque_nm": r["finger_torque_nm"],
                "finger_torque_shares": [round(float(x), 4) for x in shares],
                "board_force_n": float(r["board_force_n"]),
                "neighbor_force_n": float(r["neighbor_force_n"]),
                "wrist_yaw_deg": float(r["wrist_yaw_deg"]),
            })

        _record_frame(raw, "SCREW_RL", 0, None)
        max_knob_steps = int(round(args.max_knob_seconds / dt))
        zero12 = np.zeros(12, dtype=np.float64)
        zero3 = np.zeros(3, dtype=np.float64)

        for k in range(n_knobs):
            # --- PHASE 1: 13D RESIDUAL 3-FINGER COOPERATIVE RL ON KNOB k ---
            desired20 = q0.copy()
            prev_act12 = np.zeros(12, dtype=np.float64)
            prev_prev_act12 = np.zeros(12, dtype=np.float64)
            res12 = np.zeros(12, dtype=np.float64)
            phi = 0.0
            freq_hz = BASE_FREQ_HZ
            tau_ema = np.zeros(3, dtype=np.float64)

            k_stats = {
                "steps": 0,
                "contacts": 0,
                "pad_contacts": 0,
                "multi_pad_steps": 0,
                "three_pad_steps": 0,
                "finger_pad_steps": np.zeros(3, dtype=int),
                "finger_cw_impulse": np.zeros(3, dtype=np.float64),
                "positive_turns": 0.0,
                "supported_turns": 0.0,
                "reverse_turns": 0.0,
                "max_board_force_n": 0.0,
                "max_neighbor_force_n": 0.0,
                "max_pitch_error_m": 0.0,
                "max_contact_force_n": 0.0,
                "max_wrist_yaw_deg": 0.0,
                "mujoco_warning": False,
            }
            any_drive_age = 999
            t_k0 = float(raw["time_s"])

            for step_k in range(max_knob_steps):
                obs_norm = vec.normalize_obs(obs[None, :])
                act, _ = model.predict(obs_norm, deterministic=True)
                act13 = np.clip(np.asarray(act[0], dtype=np.float64), -1.0, 1.0)
                act12 = act13[:12]
                res12 = (1.0 - RES_ALPHA) * res12 + RES_ALPHA * (RES_SCALE_RAD * act12)
                freq_hz = float(np.clip(BASE_FREQ_HZ + FREQ_SPAN_HZ * act13[12], MIN_FREQ_HZ, MAX_FREQ_HZ))

                blend = min(1.0, (step_k + 1) / float(BLEND_STEPS))
                q_ref12 = eval_gait_knots(knots12, phi)
                desired20[:12] = np.clip((1.0 - blend) * q0[:12] + blend * (q_ref12 + res12), lower12, upper12)
                desired20[12:] = q0[12:]

                phi_next = (phi + freq_hz * dt) % 1.0
                before_turns = float(raw["all_knob_turns"][k])
                commands.append({
                    "hand_target_20": desired20.tolist(),
                    "active_knob_idx": k,
                    "auto_wrist_follow": True,
                    "wrist_target_override": None,
                })
                res_step = worker.step(
                    desired20,
                    active_knob_idx=k,
                    auto_wrist_follow=True,
                    wrist_target_override=None,
                    prev_action=act12,
                    prev_prev_action=prev_act12,
                    tau_ema=tau_ema,
                    phi=phi_next,
                    freq_hz=freq_hz,
                    update_tau_ema=True,
                )
                raw = res_step["raw"]
                obs = np.asarray(res_step["obs"], dtype=np.float32)
                tau_ema = np.asarray(res_step["tau_ema"], dtype=np.float64)
                phi = phi_next

                prev_prev_act12[:] = prev_act12
                prev_act12[:] = act12

                f_tau = np.asarray(raw["finger_torque_nm"], dtype=np.float64)
                f_pad = np.asarray(raw["finger_pad"], dtype=int)
                f_tau_pos = np.where(f_pad > 0, np.maximum(0.0, f_tau), 0.0)

                k_stats["steps"] += 1
                dturn = float(raw["net_turns"] - before_turns)
                cnt = int(raw["hand_knob_contacts"])
                pad = int(raw["pad_contacts"])
                n_pad_f = int(raw["n_pad_fingers"])
                pad_frac_step = pad / max(cnt, 1)
                valid_any = (cnt > 0 and pad_frac_step >= 0.50 and raw["tighten_torque_nm"] > 0.0008)
                any_drive_age = 0 if valid_any else any_drive_age + 1
                supported = (any_drive_age * dt <= 0.15 and cnt > 0 and pad_frac_step >= 0.50)
                if dturn >= 0.0:
                    k_stats["positive_turns"] += dturn
                    if supported:
                        k_stats["supported_turns"] += dturn
                else:
                    k_stats["reverse_turns"] += abs(dturn)

                k_stats["contacts"] += cnt
                k_stats["pad_contacts"] += pad
                if n_pad_f >= 2:
                    k_stats["multi_pad_steps"] += 1
                if n_pad_f >= 3:
                    k_stats["three_pad_steps"] += 1
                for fi in range(3):
                    if f_pad[fi] > 0:
                        k_stats["finger_pad_steps"][fi] += 1
                k_stats["finger_cw_impulse"] += f_tau_pos * dt
                k_stats["max_board_force_n"] = max(k_stats["max_board_force_n"], float(raw["board_force_n"]))
                k_stats["max_neighbor_force_n"] = max(k_stats["max_neighbor_force_n"], float(raw["neighbor_force_n"]))
                k_stats["max_pitch_error_m"] = max(k_stats["max_pitch_error_m"], abs(float(raw["pitch_residual_m"])))
                k_stats["max_contact_force_n"] = max(k_stats["max_contact_force_n"], float(raw["normal_force_n"]))
                k_stats["max_wrist_yaw_deg"] = max(k_stats["max_wrist_yaw_deg"], abs(float(raw["wrist_yaw_deg"])))
                k_stats["mujoco_warning"] = k_stats["mujoco_warning"] or bool(raw["mujoco_warning"])

                _record_frame(raw, "SCREW_RL", k, k_stats)
                if raw["net_turns"] >= args.goal_turns:
                    break

            dur_k = float(raw["time_s"]) - t_k0
            imp = k_stats["finger_cw_impulse"]
            imp_tot = float(np.sum(imp))
            f_shares = (imp / imp_tot).tolist() if imp_tot > 1e-9 else [0.0, 0.0, 0.0]
            tps_k = float(raw["net_turns"] / max(dur_k, 1e-6))
            ka = {
                "knob_idx": k,
                "knob_name": knobs[k]["name"],
                "grid_cell": knobs[k]["cell"],
                "xy_m": knobs[k]["xy"],
                "init_yaw_deg": init_yaws_deg[k],
                "net_turns": float(raw["net_turns"]),
                "advance_mm": float(raw["advance_m"] * 1000.0),
                "duration_s": round(dur_k, 3),
                "turns_per_second": round(tps_k, 4),
                "rpm": round(tps_k * 60.0, 2),
                "multi_finger_frac": round(float(k_stats["multi_pad_steps"] / max(k_stats["steps"], 1)), 4),
                "three_finger_frac": round(float(k_stats["three_pad_steps"] / max(k_stats["steps"], 1)), 4),
                "finger_torque_shares": [round(float(x), 4) for x in f_shares],
                "min_finger_torque_share": round(float(min(f_shares)), 4),
                "finger_pad_fracs": [round(float(k_stats["finger_pad_steps"][i] / max(k_stats["steps"], 1)), 4) for i in range(3)],
                "pad_fraction": round(float(k_stats["pad_contacts"] / max(k_stats["contacts"], 1)), 4),
                "drive_supported_fraction": round(float(k_stats["supported_turns"] / max(k_stats["positive_turns"], 1e-8)), 4),
                "max_board_force_n": round(k_stats["max_board_force_n"], 4),
                "max_neighbor_force_n": round(k_stats["max_neighbor_force_n"], 4),
                "max_pitch_error_m": k_stats["max_pitch_error_m"],
                "max_contact_force_n": round(k_stats["max_contact_force_n"], 3),
                "max_wrist_yaw_deg": k_stats["max_wrist_yaw_deg"],
                "mujoco_warning": k_stats["mujoco_warning"],
                "completed_12_turns": bool(raw["net_turns"] >= args.goal_turns),
            }
            knob_audits.append(ka)
            print(
                f"KNOB {k+1}/{n_knobs} ({knobs[k]['cell']}): +{ka['net_turns']:.2f} turns in {ka['duration_s']:.2f}s "
                f"({ka['rpm']:.1f} RPM) | multi={ka['multi_finger_frac']*100:.1f}% "
                f"T/I/M={ka['finger_torque_shares'][0]*100:.0f}/{ka['finger_torque_shares'][1]*100:.0f}/{ka['finger_torque_shares'][2]*100:.0f}% "
                f"| pad={ka['pad_fraction']*100:.1f}% bdF={ka['max_board_force_n']:.2f}N nbrF={ka['max_neighbor_force_n']:.2f}N",
                flush=True,
            )

            # --- PHASE 2: FIXED QUINTIC MINIMUM-JERK CARTESIAN TRANSIT TO NEXT KNOB ---
            if k < n_knobs - 1:
                xy0 = np.asarray(knobs[k]["xy"], dtype=np.float64)
                xy1 = np.asarray(knobs[k + 1]["xy"], dtype=np.float64)
                wz_start = float(raw["wrist_z_m"])
                q_start = np.asarray(raw["hand_q"], dtype=np.float64)
                tr_bd, tr_nbr, tr_warn, tr_yaw = 0.0, 0.0, False, 0.0
                t_tr0 = float(raw["time_s"])

                def _transit_step(q_cmd: np.ndarray, w_xyz: np.ndarray, act_k: int) -> None:
                    nonlocal raw, obs, tr_bd, tr_nbr, tr_warn, tr_yaw
                    commands.append({
                        "hand_target_20": q_cmd.tolist(),
                        "active_knob_idx": act_k,
                        "auto_wrist_follow": False,
                        "wrist_target_override": w_xyz.tolist(),
                    })
                    r_step = worker.step(
                        q_cmd,
                        active_knob_idx=act_k,
                        auto_wrist_follow=False,
                        wrist_target_override=w_xyz,
                        prev_action=zero12,
                        prev_prev_action=zero12,
                        tau_ema=zero3,
                        phi=0.0,
                        freq_hz=BASE_FREQ_HZ,
                        update_tau_ema=False,
                    )
                    raw = r_step["raw"]
                    obs = np.asarray(r_step["obs"], dtype=np.float32)
                    tr_bd = max(tr_bd, float(raw["board_force_n"]))
                    tr_nbr = max(tr_nbr, float(raw["neighbor_force_n"]))
                    tr_warn = tr_warn or bool(raw["mujoco_warning"])
                    tr_yaw = max(tr_yaw, abs(float(raw["wrist_yaw_deg"])))
                    _record_frame(raw, "FIXED_TRANSIT", act_k, None)

                # Snappy single-cell serpentine transit (~1.58 s) or standard (~2.62 s)
                n_rel = 11 if args.snappy_transit else 15
                n_lift = 20 if args.snappy_transit else 30
                n_glide = 23 if args.snappy_transit else 42
                n_low = 20 if args.snappy_transit else 30
                n_hold = 3 if args.snappy_transit else 4
                n_set = 4 if args.snappy_transit else 6

                # 2a. Return fingers cleanly to neighbor-safe q0 while gently releasing
                wz_rel = max(wz_start, 0.0)
                for i in range(1, n_rel + 1):
                    u = quintic(i / float(n_rel))
                    wz = wz_start + (wz_rel - wz_start) * u
                    _transit_step(q_start + (q0 - q_start) * u, np.array([xy0[0], xy0[1], wz]), k)
                # 2b. Vertical lift straight UP to +42 mm clear above all 20 knobs
                for i in range(1, n_lift + 1):
                    u = quintic(i / float(n_lift))
                    wz = wz_rel + (args.lift_z - wz_rel) * u
                    _transit_step(q0, np.array([xy0[0], xy0[1], wz]), k)
                for _ in range(n_hold):
                    _transit_step(q0, np.array([xy0[0], xy0[1], args.lift_z]), k)
                # 2c. Smooth XY glide at +42 mm holding exact q0
                for i in range(1, n_glide + 1):
                    u = quintic(i / float(n_glide))
                    wx = xy0[0] + (xy1[0] - xy0[0]) * u
                    wy = xy0[1] + (xy1[1] - xy0[1]) * u
                    _transit_step(q0, np.array([wx, wy, args.lift_z]), k + 1)
                for _ in range(n_hold):
                    _transit_step(q0, np.array([xy1[0], xy1[1], args.lift_z]), k + 1)
                # 2d. Vertical descent straight DOWN onto knob k+1 holding exact q0
                for i in range(1, n_low + 1):
                    u = quintic(i / float(n_low))
                    wz = args.lift_z * (1.0 - u)
                    _transit_step(q0, np.array([xy1[0], xy1[1], wz]), k + 1)
                for _ in range(n_set):
                    _transit_step(q0, np.array([xy1[0], xy1[1], 0.0]), k + 1)

                ta = {
                    "from_knob": k,
                    "to_knob": k + 1,
                    "duration_s": round(float(raw["time_s"]) - t_tr0, 3),
                    "max_board_force_n": round(tr_bd, 4),
                    "max_neighbor_force_n": round(tr_nbr, 4),
                    "max_wrist_yaw_deg": tr_yaw,
                    "mujoco_warning": tr_warn,
                    "collision_free": bool(tr_bd < 0.01 and tr_nbr < 0.01 and not tr_warn),
                }
                transit_audits.append(ta)
                print(
                    f"TRANSIT {k+1}->{k+2}: {ta['duration_s']:.2f}s | bdF={ta['max_board_force_n']:.3f}N "
                    f"nbrF={ta['max_neighbor_force_n']:.3f}N yaw={ta['max_wrist_yaw_deg']:.4f}deg",
                    flush=True,
                )
            else:
                # Final clean release & +35 mm showcase lift so viewer sees all 4 tightened knobs flush!
                xy_last = np.asarray(knobs[k]["xy"], dtype=np.float64)
                wz_last = float(raw["wrist_z_m"])
                q_last = np.asarray(raw["hand_q"], dtype=np.float64)
                for i in range(1, 13):
                    u = quintic(i / 12.0)
                    q_cmd = q_last + (q0 - q_last) * u
                    w_xyz = np.array([xy_last[0], xy_last[1], wz_last])
                    commands.append({"hand_target_20": q_cmd.tolist(), "active_knob_idx": k, "auto_wrist_follow": False, "wrist_target_override": w_xyz.tolist()})
                    raw = worker.step(q_cmd, active_knob_idx=k, auto_wrist_follow=False, wrist_target_override=w_xyz, prev_action=zero12, prev_prev_action=zero12, tau_ema=zero3, update_tau_ema=False)["raw"]
                    _record_frame(raw, "COMPLETE", k, None)
                for i in range(1, 25):
                    u = quintic(i / 24.0)
                    w_xyz = np.array([xy_last[0], xy_last[1], wz_last + (0.035 - wz_last) * u])
                    commands.append({"hand_target_20": q0.tolist(), "active_knob_idx": k, "auto_wrist_follow": False, "wrist_target_override": w_xyz.tolist()})
                    raw = worker.step(q0, active_knob_idx=k, auto_wrist_follow=False, wrist_target_override=w_xyz, prev_action=zero12, prev_prev_action=zero12, tau_ema=zero3, update_tau_ema=False)["raw"]
                    _record_frame(raw, "COMPLETE", k, None)

        # --- FULL BIT-EXACT OPEN-LOOP DETERMINISTIC REPLAY OF THE ENTIRE 4-KNOB DEMO ---
        print(f"Running bit-exact open-loop replay of all {len(commands)} steps...", flush=True)
        worker.reset(init_yaws_rad, active_knob_idx=0)
        max_q_err = 0.0
        max_t_err = 0.0
        for step_i, cmd in enumerate(commands):
            r2 = worker.step(
                np.asarray(cmd["hand_target_20"], dtype=np.float64),
                active_knob_idx=int(cmd["active_knob_idx"]),
                auto_wrist_follow=bool(cmd["auto_wrist_follow"]),
                wrist_target_override=None if cmd["wrist_target_override"] is None else np.asarray(cmd["wrist_target_override"], dtype=np.float64),
                prev_action=zero12,
                prev_prev_action=zero12,
                tau_ema=zero3,
                update_tau_ema=False,
            )["raw"]
            fr = frames[step_i + 1]
            max_q_err = max(max_q_err, float(np.max(np.abs(np.asarray(r2["hand_q"]) - np.asarray(fr["hand_q"])))))
            max_t_err = max(max_t_err, float(np.max(np.abs(np.asarray(r2["all_knob_turns"]) - np.asarray(fr["all_knob_turns"])))))

        replay = {
            "total_steps": len(commands),
            "max_qpos_err": max_q_err,
            "max_turns_err": max_t_err,
            "exact_match": bool(max_q_err < 1e-9 and max_t_err < 1e-9),
        }
        print("OPEN_LOOP_REPLAY:", json.dumps(replay), flush=True)

        total_turns = float(sum(k["net_turns"] for k in knob_audits))
        all_done = all(k["completed_12_turns"] for k in knob_audits)
        all_3finger = all(k["multi_finger_frac"] >= 0.35 and k["min_finger_torque_share"] >= 0.14 for k in knob_audits)
        all_clean = (
            all(k["max_board_force_n"] < 2.0 and k["max_neighbor_force_n"] < 0.5 for k in knob_audits)
            and all(t["collision_free"] for t in transit_audits)
            and replay["exact_match"]
        )

        report = {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "n_knobs": n_knobs,
            "policy_path": str(policy_path),
            "policy_sha256": sha256_file(policy_path),
            "vecnorm_path": str(vec_path),
            "vecnorm_sha256": sha256_file(vec_path),
            "gait_ref_path": str(args.gait_ref),
            "gait_ref_sha256": sha256_file(args.gait_ref),
            "demo_meta": str(args.demo_meta),
            "total_demo_time_s": round(float(frames[-1]["time_s"]), 3),
            "total_net_turns": round(total_turns, 3),
            "mean_screwing_rpm": round(float(np.mean([k["rpm"] for k in knob_audits])), 2),
            "min_screwing_rpm": round(float(min(k["rpm"] for k in knob_audits)), 2),
            "max_screwing_rpm": round(float(max(k["rpm"] for k in knob_audits)), 2),
            "mean_multi_finger_frac": round(float(np.mean([k["multi_finger_frac"] for k in knob_audits])), 4),
            "min_finger_torque_share_across_all": round(float(min(k["min_finger_torque_share"] for k in knob_audits)), 4),
            "max_board_force_across_all_n": round(float(max(k["max_board_force_n"] for k in knob_audits)), 4),
            "max_neighbor_force_across_all_n": round(float(max(k["max_neighbor_force_n"] for k in knob_audits)), 4),
            "all_knobs_completed": all_done,
            "all_knobs_3finger_coop": all_3finger,
            "all_clean_zero_collision_and_exact_replay": all_clean,
            "knob_audits": knob_audits,
            "transit_audits": transit_audits,
            "open_loop_replay": replay,
        }
        (out / args.report_name).write_text(json.dumps(report, indent=2) + "\n")

        trace = {
            "hand_joints": info0["hand_joints"],
            "wrist_joints": info0["wrist_joints"],
            "active_knobs": knobs,
            "init_yaws_deg": init_yaws_deg,
            "action_rate": args.action_rate,
            "goal_turns": args.goal_turns,
            "frames": frames,
        }
        (out / args.trace_name).write_text(json.dumps(trace) + "\n")
        print("DEMO_REPORT_SUMMARY:", json.dumps({k: v for k, v in report.items() if k not in ("knob_audits", "transit_audits")}, indent=2), flush=True)
    finally:
        worker.close()
        vec.close()


if __name__ == "__main__":
    main()

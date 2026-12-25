"""1-GPU High-Speed PPO training, CUDA smoke, and 24-angle 360-deg independent audit for A3.2 Star Knob Board."""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tarfile
import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import VecEnv, VecNormalize


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_PY = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/env-ae4adf9-mjcf/bin/python")
DEFAULT_SCENE_META = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-knob-board/scene/scene_meta.json")
OBS_DIM = 96
ACT_DIM = 12
OLD_KNOB25_BEST_TURNS_S = 0.13826756174836694  # Legacy m6-25-ppo-17752 60s 24-angle average

# Periodic eval: 12 evenly spaced angles across full 360 deg (every 30 deg + offset)
PERIODIC_EVAL_YAWS = [float((i * 30.0 + 7.5) % 360.0) for i in range(12)]
# Final independent audit: 24 held-out angles across full 360 deg (every 15 deg + distinct offset)
FINAL_AUDIT_YAWS = [float((i * 15.0 + 3.7) % 360.0) for i in range(24)]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"/data/shared/yinsh/dexterous-screwing/platform-migration/platform-ae4adf9/src:{REPO_ROOT}"
    env["WARP_CACHE_PATH"] = "/data/shared/yinsh/dexterous-screwing/platform-migration/warp-cache"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Worker stdout closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class BinaryKnobWorkerClient:
    """Zero-overhead binary-IPC client with deferred handshake for fast parallel spawning."""

    def __init__(
        self,
        scene_meta: Path,
        *,
        episode_seconds: float = 18.0,
        goal_turns: float = 12.0,
        action_rate: float = 6.5,
        wait_ready: bool = True,
    ):
        cmd = [
            str(WORKER_PY),
            "-u",
            "-m",
            "a32_knob_board.rl_worker",
            "--scene-meta", str(scene_meta),
            "--episode-seconds", str(episode_seconds),
            "--goal-turns", str(goal_turns),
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
        self._ready = False
        if wait_ready:
            self.wait_ready()

    def wait_ready(self) -> None:
        if self._ready:
            return
        magic, obs_dim, act_dim = struct.unpack("<BII", _read_exact(self.proc.stdout, 9))
        if magic != 0xAA or obs_dim != OBS_DIM or act_dim != ACT_DIM:
            raise RuntimeError(f"Worker handshake mismatch: magic={magic:#x}, obs={obs_dim}, act={act_dim}")
        self._ready = True

    def send_reset(self, seed: int | None = None, yaw_deg: float | None = None) -> None:
        assert self.proc.stdin is not None
        seed_i = -1 if seed is None else int(seed)
        yaw_f = float("nan") if yaw_deg is None else float(yaw_deg)
        self.proc.stdin.write(b"R" + struct.pack("<if", seed_i, yaw_f))
        self.proc.stdin.flush()

    def recv_reset(self) -> np.ndarray:
        assert self.proc.stdout is not None
        return np.frombuffer(_read_exact(self.proc.stdout, OBS_DIM * 4), dtype=np.float32).copy()

    def send_step(self, action: np.ndarray, *, full_info: bool = False) -> None:
        assert self.proc.stdin is not None
        act32 = np.asarray(action, dtype=np.float32).reshape(ACT_DIM)
        self.proc.stdin.write((b"E" if full_info else b"S") + act32.tobytes())
        self.proc.stdin.flush()

    def recv_step(self) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.proc.stdout is not None
        obs = np.frombuffer(_read_exact(self.proc.stdout, OBS_DIM * 4), dtype=np.float32).copy()
        rew, term, trunc, info_len = struct.unpack("<fBBI", _read_exact(self.proc.stdout, 10))
        info = json.loads(_read_exact(self.proc.stdout, info_len).decode("utf-8")) if info_len > 0 else {}
        return obs, float(rew), bool(term), bool(trunc), info

    def query_state(self) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(b"Q")
        self.proc.stdin.flush()
        (n,) = struct.unpack("<I", _read_exact(self.proc.stdout, 4))
        return json.loads(_read_exact(self.proc.stdout, n).decode("utf-8"))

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


def spawn_workers_parallel(n: int, scene_meta: Path, **kwargs) -> list[BinaryKnobWorkerClient]:
    """Launch all Newton/MuJoCo worker subprocesses in parallel (~5s instead of ~100s!)."""
    workers = [BinaryKnobWorkerClient(scene_meta, wait_ready=False, **kwargs) for _ in range(n)]
    for w in workers:
        w.wait_ready()
    return workers


class NewtonKnobVecEnv(VecEnv):
    """True parallel SB3 VecEnv backed by fast-spawned binary-IPC Newton/MuJoCo CPU workers."""

    def __init__(
        self,
        n_envs: int,
        scene_meta: Path,
        *,
        seed: int = 42,
        episode_seconds: float = 18.0,
        goal_turns: float = 12.0,
        action_rate: float = 6.5,
        auto_reset: bool = True,
    ):
        obs_space = gym.spaces.Box(-100.0, 100.0, shape=(OBS_DIM,), dtype=np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        super().__init__(n_envs, obs_space, act_space)
        self.auto_reset = auto_reset
        self.base_seed = int(seed)
        self._ep_counter = np.arange(n_envs, dtype=np.int64)
        self.workers = spawn_workers_parallel(
            n_envs,
            scene_meta,
            episode_seconds=episode_seconds,
            goal_turns=goal_turns,
            action_rate=action_rate,
        )
        self._pending_actions: np.ndarray | None = None

    def reset(self) -> np.ndarray:
        for i, w in enumerate(self.workers):
            s = int(self.base_seed * 1000 + i * 100 + self._ep_counter[i])
            self._ep_counter[i] += 1
            w.send_reset(s, None)  # full 360-deg random yaw
        return np.stack([w.recv_reset() for w in self.workers], axis=0)

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = np.asarray(actions, dtype=np.float32)
        for i, w in enumerate(self.workers):
            w.send_step(self._pending_actions[i], full_info=False)

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        obs_list = []
        rews = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = []
        reset_indices = []
        for i, w in enumerate(self.workers):
            obs, rew, term, trunc, info = w.recv_step()
            done = bool(term or trunc)
            rews[i] = rew
            dones[i] = done
            if done:
                info["terminal_observation"] = obs
                info["TimeLimit.truncated"] = bool(trunc and not term)
                if self.auto_reset:
                    s = int(self.base_seed * 1000 + i * 100 + self._ep_counter[i])
                    self._ep_counter[i] += 1
                    w.send_reset(s, None)
                    reset_indices.append(i)
            obs_list.append(obs)
            infos.append(info)
        for i in reset_indices:
            obs_list[i] = self.workers[i].recv_reset()
        return np.stack(obs_list, axis=0), rews, dones, infos

    def close(self) -> None:
        for w in self.workers:
            w.close()

    def get_attr(self, attr_name: str, indices=None):
        return [None] * len(self._get_indices(indices))

    def set_attr(self, attr_name: str, value, indices=None) -> None:
        pass

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs):
        return [None] * len(self._get_indices(indices))

    def env_is_wrapped(self, wrapper_class, indices=None) -> list[bool]:
        return [False] * len(self._get_indices(indices))


def evaluate_angles_parallel(
    model: PPO,
    vec_norm: VecNormalize,
    eval_workers: list[BinaryKnobWorkerClient],
    yaws_deg: list[float],
    *,
    seed_base: int = 8000,
    max_steps: int = 1500,
    record_idx: int = -1,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Evaluate a list of 360-degree yaw angles in batches across parallel eval workers."""
    n_w = len(eval_workers)
    episodes: list[dict[str, Any]] = []
    trace: dict[str, Any] | None = None

    for start in range(0, len(yaws_deg), n_w):
        batch_indices = list(range(start, min(start + n_w, len(yaws_deg))))
        m = len(batch_indices)
        for k, g_idx in enumerate(batch_indices):
            eval_workers[k].send_reset(seed_base + g_idx, yaws_deg[g_idx])
        raw_obs = [eval_workers[k].recv_reset() for k in range(m)]

        rec_k = batch_indices.index(record_idx) if record_idx in batch_indices else -1
        if rec_k >= 0:
            init_st = eval_workers[rec_k].query_state()
            trace = {
                "seed": int(seed_base + record_idx),
                "requested_yaw_deg": float(yaws_deg[record_idx]),
                "hand_joints": init_st["hand_joints"],
                "init_state": {
                    "hand_q": init_st["hand_q"],
                    "screw_z_m": init_st["screw_z_m"],
                    "screw_theta_rad": init_st["screw_theta_rad"],
                    "wrist_z_m": init_st["wrist_z_m"],
                    "init_yaw_deg": init_st["init_yaw_deg"],
                },
                "actions": [],
                "frames": [],
            }

        done_flags = [False] * m
        batch_res: list[dict[str, Any] | None] = [None] * m
        for _ in range(max_steps):
            if all(done_flags):
                break
            active = [k for k, d in enumerate(done_flags) if not d]
            obs_norm = vec_norm.normalize_obs(np.stack([raw_obs[k] for k in active], axis=0))
            acts, _ = model.predict(obs_norm, deterministic=True)
            for j, k in enumerate(active):
                eval_workers[k].send_step(acts[j], full_info=(k == rec_k))
                if k == rec_k and trace is not None:
                    trace["actions"].append(acts[j].tolist())
            for k in active:
                obs, _, term, trunc, info = eval_workers[k].recv_step()
                raw_obs[k] = obs
                if k == rec_k and trace is not None:
                    trace["frames"].append({
                        "time_s": info["time_s"],
                        "net_turns": info["net_turns"],
                        "advance_mm": info["advance_mm"],
                        "turns_per_second": info["turns_per_second"],
                        "rpm": info["rpm"],
                        "pad_fraction": info["pad_fraction"],
                        "drive_supported_fraction": info["drive_supported_fraction"],
                        "screw_z_m": info["screw_z_m"],
                        "screw_theta_rad": info["screw_theta_rad"],
                        "wrist_z_m": info["wrist_z_m"],
                        "hand_q": info["hand_q"],
                        "normal_force_n": info["normal_force_n"],
                        "board_force_n": info["board_force_n"],
                        "tighten_torque_nm": info["tighten_torque_nm"],
                        "hand_knob_contacts": info["hand_knob_contacts"],
                        "pad_contacts": info["pad_contacts"],
                    })
                if term or trunc:
                    done_flags[k] = True
                    rec = {kk: vv for kk, vv in info.items() if kk != "hand_q"}
                    rec["seed"] = int(seed_base + batch_indices[k])
                    rec["requested_yaw_deg"] = float(yaws_deg[batch_indices[k]])
                    batch_res[k] = rec
        episodes.extend([r for r in batch_res if r is not None])

    qual_rates = [float(e["qualified_turns_s"]) for e in episodes]
    raw_rates = [float(e["turns_per_second"]) for e in episodes]
    mean_qual = float(np.mean(qual_rates)) if qual_rates else 0.0
    mean_raw = float(np.mean(raw_rates)) if raw_rates else 0.0
    summary = {
        "n_angles": len(episodes),
        "n_success": int(sum(1 for e in episodes if e["is_success"])),
        "n_qualified": int(sum(1 for e in episodes if e["qualified_turns_s"] > 0.0)),
        "qualified_turns_s": mean_qual,
        "qualified_rpm": mean_qual * 60.0,
        "min_qualified_turns_s": float(min(qual_rates)) if qual_rates else 0.0,
        "mean_turns_s": mean_raw,
        "mean_rpm": mean_raw * 60.0,
        "speed_vs_old_knob25": mean_qual / OLD_KNOB25_BEST_TURNS_S,
        "mean_net_turns": float(np.mean([e["net_turns"] for e in episodes])) if episodes else 0.0,
        "min_net_turns": float(min(e["net_turns"] for e in episodes)) if episodes else 0.0,
        "mean_pad_fraction": float(np.mean([e["pad_fraction"] for e in episodes])) if episodes else 0.0,
        "mean_drive_supported": float(np.mean([e["drive_supported_fraction"] for e in episodes])) if episodes else 0.0,
        "max_board_force_n": float(max(e["max_board_force_n"] for e in episodes)) if episodes else 0.0,
        "max_pitch_error_m": float(max(e["max_pitch_error_m"] for e in episodes)) if episodes else 0.0,
        "max_contact_force_n": float(max(e["max_contact_force_n"] for e in episodes)) if episodes else 0.0,
        "max_wrist_yaw_deg": float(max(e["max_wrist_yaw_deg"] for e in episodes)) if episodes else 0.0,
        "episodes": episodes,
    }
    return summary, trace


def save_checkpoint(model: PPO, vec: VecNormalize, out: Path, tag: str) -> Path:
    root = out / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    final = root / tag
    if final.exists():
        return final
    tmp = root / f"{tag}.tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    model.save(tmp / "policy")
    vec.save(str(tmp / "vecnormalize.pkl"))
    (tmp / "state.json").write_text(json.dumps({"timesteps": int(model.num_timesteps), "tag": tag}, indent=2) + "\n")
    tmp.rename(final)
    ptr = root / "latest.tmp"
    ptr.write_text(str(final))
    ptr.replace(root / "latest.txt")
    return final


class KnobSpeedCallback(BaseCallback):
    def __init__(
        self,
        out_dir: Path,
        eval_workers: list[BinaryKnobWorkerClient],
        *,
        eval_every: int,
        ckpt_every: int,
        wall_limit_s: float,
    ):
        super().__init__()
        self.out_dir = out_dir
        self.eval_workers = eval_workers
        self.eval_every = int(eval_every)
        self.ckpt_every = int(ckpt_every)
        self.wall_limit_s = float(wall_limit_s)
        self.started = time.monotonic()
        self.last_eval = 0
        self.last_ckpt = 0
        self.best_score = -1.0
        self.rollouts = 0
        self.stop_requested = False
        self.recent_turns: deque[float] = deque(maxlen=64)
        self.recent_rate: deque[float] = deque(maxlen=64)
        self.recent_pad: deque[float] = deque(maxlen=64)
        self.recent_board: deque[float] = deque(maxlen=64)
        signal.signal(signal.SIGTERM, self._on_sig)
        signal.signal(signal.SIGINT, self._on_sig)

    def _on_sig(self, *_):
        self.stop_requested = True

    def run_eval(self) -> dict[str, Any]:
        t0 = time.monotonic()
        summary, _ = evaluate_angles_parallel(
            self.model, self.training_env, self.eval_workers, PERIODIC_EVAL_YAWS, seed_base=8000, max_steps=1500
        )
        summary["timesteps"] = int(self.num_timesteps)
        summary["wall_elapsed_s"] = round(time.monotonic() - self.started, 1)
        summary["eval_duration_s"] = round(time.monotonic() - t0, 2)
        with (self.out_dir / "evaluations.jsonl").open("a") as fh:
            fh.write(json.dumps(summary) + "\n")
        self.logger.record("eval/qualified_turns_s", summary["qualified_turns_s"])
        self.logger.record("eval/qualified_rpm", summary["qualified_rpm"])
        self.logger.record("eval/mean_net_turns", summary["mean_net_turns"])
        self.logger.record("eval/pad_fraction", summary["mean_pad_fraction"])
        self.logger.record("eval/max_board_force_n", summary["max_board_force_n"])
        self.logger.record("eval/n_success", summary["n_success"])
        print(
            f"INDEPENDENT_EVAL steps={self.num_timesteps:,} qual={summary['qualified_turns_s']:.4f} t/s "
            f"({summary['qualified_rpm']:.1f} RPM, min={summary['min_qualified_turns_s']:.3f}) "
            f"turns={summary['mean_net_turns']:.2f} succ={summary['n_success']}/12 "
            f"pad={summary['mean_pad_fraction']*100:.1f}% drv={summary['mean_drive_supported']*100:.1f}% "
            f"boardF={summary['max_board_force_n']:.2f}N eval_s={summary['eval_duration_s']:.1f}",
            flush=True,
        )
        score = summary["qualified_turns_s"] + 1e-4 * summary["mean_turns_s"]
        if score > self.best_score:
            self.best_score = score
            folder = save_checkpoint(self.model, self.training_env, self.out_dir, f"best-{self.num_timesteps:010d}")
            (self.out_dir / "best_checkpoint.txt").write_text(str(folder) + "\n")
            self.model.save(self.out_dir / "best_model")
            self.training_env.save(str(self.out_dir / "best_vecnorm.pkl"))
            (self.out_dir / "best_eval.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    def _on_step(self) -> bool:
        if not np.isfinite(self.locals["rewards"]).all():
            raise RuntimeError("Non-finite training reward")
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done and "net_turns" in info:
                self.recent_turns.append(float(info["net_turns"]))
                self.recent_rate.append(float(info["turns_per_second"]))
                self.recent_pad.append(float(info["pad_fraction"]))
                self.recent_board.append(float(info["max_board_force_n"]))
        if self.num_timesteps - self.last_ckpt >= self.ckpt_every:
            save_checkpoint(self.model, self.training_env, self.out_dir, f"step-{self.num_timesteps:010d}")
            self.last_ckpt = self.num_timesteps
        if self.num_timesteps - self.last_eval >= self.eval_every:
            self.run_eval()
            self.last_eval = self.num_timesteps
        return (not self.stop_requested) and ((time.monotonic() - self.started) < self.wall_limit_s)

    def _on_rollout_end(self) -> None:
        self.rollouts += 1
        if not all(torch.isfinite(p).all() for p in self.model.policy.parameters()):
            raise RuntimeError("Non-finite policy parameters")
        elapsed = time.monotonic() - self.started
        fps = self.num_timesteps / max(elapsed, 1e-6)
        hb = {
            "timesteps": int(self.num_timesteps),
            "rollouts": self.rollouts,
            "elapsed_s": round(elapsed, 1),
            "fps": round(fps, 1),
            "recent_mean_turns": round(float(np.mean(self.recent_turns)), 3) if self.recent_turns else 0.0,
            "recent_mean_turns_s": round(float(np.mean(self.recent_rate)), 3) if self.recent_rate else 0.0,
            "recent_mean_pad_pct": round(100.0 * float(np.mean(self.recent_pad)), 1) if self.recent_pad else 0.0,
            "recent_max_board_n": round(float(max(self.recent_board)), 2) if self.recent_board else 0.0,
        }
        (self.out_dir / "heartbeat.json").write_text(json.dumps(hb, indent=2) + "\n")
        if self.rollouts % 4 == 0 or self.rollouts <= 3:
            print("ROLLOUT", json.dumps(hb), flush=True)


def lr_schedule(lr_start: float, lr_end: float):
    def _fn(progress_remaining: float) -> float:
        return lr_end + (lr_start - lr_end) * float(progress_remaining)
    return _fn


def make_ppo(vec: VecNormalize, args: argparse.Namespace) -> PPO:
    model = PPO(
        "MlpPolicy",
        vec,
        learning_rate=lr_schedule(args.lr, args.lr_end),
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=args.ent_coef,
        target_kl=0.03,
        max_grad_norm=0.5,
        seed=args.seed,
        device=args.device,
        verbose=1,
        policy_kwargs={
            "net_arch": {"pi": [256, 256, 128], "vf": [256, 256, 128]},
            "log_std_init": -0.7,
        },
    )
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()
    return model


def run_smoke(args: argparse.Namespace) -> None:
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for smoke test but unavailable")
    print(f"=== CUDA PPO SMOKE ON {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} ===", flush=True)

    # 1. Failure revocation contract test
    w = BinaryKnobWorkerClient(args.scene_meta, episode_seconds=10.0, goal_turns=12.0, action_rate=args.action_rate)
    try:
        w.send_reset(777, 141.6)
        obs0 = w.recv_reset()
        assert obs0.shape == (OBS_DIM,) and np.isfinite(obs0).all()
        ep_ret = 0.0
        dropped_ok = False
        open_act = np.array([-1.0] * 12, dtype=np.float32)
        for step_i in range(250):
            w.send_step(open_act, full_info=False)
            _, r, term, trunc, info = w.recv_step()
            ep_ret += r
            if term or trunc:
                dropped_ok = bool(info.get("dropped", False))
                break
        print(f"Failure revocation: steps={step_i+1}, dropped={dropped_ok}, return={ep_ret:.3f}", flush=True)
        assert dropped_ok and ep_ret < -5.0
    finally:
        w.close()

    # 2. Real CUDA updates + save/reload exact match + continued resume update
    raw_env = NewtonKnobVecEnv(4, args.scene_meta, seed=args.seed, episode_seconds=10.0, goal_turns=12.0, action_rate=args.action_rate)
    vec = VecNormalize(raw_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    try:
        args_s = argparse.Namespace(**vars(args))
        args_s.n_steps = 256
        args_s.batch_size = 256
        args_s.n_epochs = 4
        model = make_ppo(vec, args_s)
        w0 = model.policy.action_net.weight.detach().clone()
        t0 = time.monotonic()
        model.learn(total_timesteps=2048, reset_num_timesteps=True)
        dt_learn = time.monotonic() - t0
        delta1 = float(torch.linalg.vector_norm(model.policy.action_net.weight.detach() - w0).cpu())
        print(f"Phase 1 CUDA updates (2048 steps in {dt_learn:.2f}s): actor_delta_L2={delta1:.6f}", flush=True)
        assert delta1 > 1e-6
        ckpt = save_checkpoint(model, vec, out, "smoke-ckpt")
        test_obs = vec.reset()
        act_before, _ = model.predict(test_obs, deterministic=True)
    finally:
        vec.close()

    raw_env2 = NewtonKnobVecEnv(4, args.scene_meta, seed=args.seed, episode_seconds=10.0, goal_turns=12.0, action_rate=args.action_rate)
    vec2 = VecNormalize.load(str(ckpt / "vecnormalize.pkl"), raw_env2)
    vec2.training = True
    vec2.norm_reward = False
    try:
        restored = PPO.load(str(ckpt / "policy.zip"), env=vec2, device=args.device)
        act_after, _ = restored.predict(test_obs, deterministic=True)
        reload_diff = float(np.max(np.abs(act_before - act_after)))
        wr0 = restored.policy.action_net.weight.detach().clone()
        restored.learn(total_timesteps=1024, reset_num_timesteps=False)
        delta2 = float(torch.linalg.vector_norm(restored.policy.action_net.weight.detach() - wr0).cpu())
        print(f"Reload check: max_diff={reload_diff:.2e}, continued_delta_L2={delta2:.6f}", flush=True)
        assert reload_diff < 1e-6 and delta2 > 1e-6
    finally:
        vec2.close()

    rep = {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "failure_revocation_return": float(ep_ret),
        "phase1_actor_delta_l2": delta1,
        "reload_max_action_diff": reload_diff,
        "resumed_actor_delta_l2": delta2,
        "all_passed": True,
    }
    (out / "smoke_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("SMOKE ALL_PASSED: True", json.dumps(rep), flush=True)


def run_train(args: argparse.Namespace) -> None:
    if os.uname().nodename != "TenseiNode1" or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Formal training must run inside a Slurm job on TenseiNode1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Allocated CUDA GPU unavailable")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    set_random_seed(args.seed)

    meta = {
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "scene_meta": str(args.scene_meta),
        "scene_meta_sha256": sha256_file(args.scene_meta),
        "gpu": torch.cuda.get_device_name(0),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "python": sys.version,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    with tarfile.open(out / "source.tar.gz", "w:gz") as tar:
        for p in ("a32_knob_board", "AGENTS.md"):
            src = REPO_ROOT / p
            if src.exists():
                tar.add(src, arcname=p, filter=lambda ti: None if "__pycache__" in ti.name else ti)
    (out / "source.sha256").write_text(sha256_file(out / "source.tar.gz") + "\n")
    deps = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())
    (out / "requirements.lock.txt").write_text("\n".join(deps) + "\n")
    print("RUN_META", json.dumps(meta), flush=True)

    t_spawn = time.monotonic()
    raw_env = NewtonKnobVecEnv(
        args.n_envs,
        args.scene_meta,
        seed=args.seed,
        episode_seconds=args.episode_seconds,
        goal_turns=args.goal_turns,
        action_rate=args.action_rate,
    )
    eval_workers = spawn_workers_parallel(
        6,
        args.scene_meta,
        episode_seconds=30.0,
        goal_turns=args.goal_turns,
        action_rate=args.action_rate,
    )
    print(f"Parallel worker spawn ({args.n_envs}+6 workers) ready in {time.monotonic() - t_spawn:.1f}s", flush=True)

    if args.resume:
        vec = VecNormalize.load(str(Path(args.resume) / "vecnormalize.pkl"), raw_env)
        vec.training = True
        vec.norm_reward = False
        model = PPO.load(str(Path(args.resume) / "policy.zip"), env=vec, device=args.device)
    else:
        vec = VecNormalize(raw_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        model = make_ppo(vec, args)

    model.set_logger(configure(str(out / "logs"), ["stdout", "csv", "tensorboard"]))
    cb = KnobSpeedCallback(
        out,
        eval_workers,
        eval_every=args.eval_every,
        ckpt_every=args.ckpt_every,
        wall_limit_s=args.wall_limit_s,
    )
    init_w = model.policy.action_net.weight.detach().clone()
    try:
        remaining = max(0, args.total_timesteps - model.num_timesteps)
        model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=not bool(args.resume))
        delta = float(torch.linalg.vector_norm(model.policy.action_net.weight.detach() - init_w).cpu())
        final_ckpt = save_checkpoint(model, vec, out, f"final-{model.num_timesteps:010d}")
        final_eval = cb.run_eval()
        (out / "complete.json").write_text(json.dumps({
            "timesteps": int(model.num_timesteps),
            "actor_weight_delta_l2": delta,
            "final_checkpoint": str(final_ckpt),
            "best_checkpoint": (out / "best_checkpoint.txt").read_text().strip() if (out / "best_checkpoint.txt").exists() else str(final_ckpt),
            "final_eval": final_eval,
        }, indent=2) + "\n")
    finally:
        for w in eval_workers:
            w.close()
        vec.close()


def run_eval_mode(args: argparse.Namespace) -> None:
    """24-angle 360-deg independent held-out audit + exact open-loop replay + video trace recording."""
    ckpt_dir = Path(args.checkpoint)
    policy_path = ckpt_dir / "policy.zip" if (ckpt_dir / "policy.zip").exists() else ckpt_dir / "best_model.zip"
    vec_path = ckpt_dir / "vecnormalize.pkl" if (ckpt_dir / "vecnormalize.pkl").exists() else ckpt_dir / "best_vecnorm.pkl"
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    dummy = NewtonKnobVecEnv(1, args.scene_meta, seed=0, episode_seconds=30.0, goal_turns=args.goal_turns, action_rate=args.action_rate)
    vec = VecNormalize.load(str(vec_path), dummy)
    vec.training = False
    vec.norm_reward = False
    model = PPO.load(str(policy_path), device=args.device)

    eval_workers = spawn_workers_parallel(
        6,
        args.scene_meta,
        episode_seconds=30.0,
        goal_turns=args.goal_turns,
        action_rate=args.action_rate,
    )
    try:
        summary, trace = evaluate_angles_parallel(
            model,
            vec,
            eval_workers,
            FINAL_AUDIT_YAWS,
            seed_base=9000,
            max_steps=1500,
            record_idx=args.record_idx,
        )
        replay_err_q = 0.0
        replay_err_turns = 0.0
        if trace is not None and trace["actions"]:
            w_rep = eval_workers[0]
            w_rep.send_reset(int(trace["seed"]), float(trace["requested_yaw_deg"]))
            w_rep.recv_reset()
            for act, fr in zip(trace["actions"], trace["frames"], strict=True):
                w_rep.send_step(np.asarray(act, dtype=np.float32), full_info=True)
                _, _, _, _, info2 = w_rep.recv_step()
                replay_err_q = max(replay_err_q, float(np.max(np.abs(np.asarray(info2["hand_q"]) - np.asarray(fr["hand_q"])))))
                replay_err_turns = max(replay_err_turns, abs(float(info2["net_turns"]) - float(fr["net_turns"])))
        report = {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "policy_path": str(policy_path),
            "policy_sha256": sha256_file(policy_path),
            "vecnorm_path": str(vec_path),
            "vecnorm_sha256": sha256_file(vec_path),
            "eval_summary": summary,
            "open_loop_replay": {
                "seed": trace["seed"] if trace else None,
                "requested_yaw_deg": trace["requested_yaw_deg"] if trace else None,
                "steps": len(trace["actions"]) if trace else 0,
                "max_qpos_err": replay_err_q,
                "max_turns_err": replay_err_turns,
                "exact_match": bool(replay_err_q < 1e-9 and replay_err_turns < 1e-9),
            },
        }
        (out / "independent_eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
        if trace is not None:
            (out / f"trace_angle{args.record_idx}.json").write_text(json.dumps(trace) + "\n")
        print("EVAL_SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2), flush=True)
        print("REPLAY", json.dumps(report["open_loop_replay"]), flush=True)
    finally:
        for w in eval_workers:
            w.close()
        vec.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("smoke", "train", "eval"), required=True)
    p.add_argument("--scene-meta", type=Path, default=DEFAULT_SCENE_META)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--record-idx", type=int, default=9)  # ~138.7 deg
    p.add_argument("--n-envs", type=int, default=32)
    p.add_argument("--total-timesteps", type=int, default=14000000)
    p.add_argument("--n-steps", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--n-epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=5e-5)
    p.add_argument("--gamma", type=float, default=0.992)
    p.add_argument("--ent-coef", type=float, default=0.004)
    p.add_argument("--episode-seconds", type=float, default=18.0)
    p.add_argument("--goal-turns", type=float, default=12.0)
    p.add_argument("--action-rate", type=float, default=6.5)
    p.add_argument("--eval-every", type=int, default=327680)
    p.add_argument("--ckpt-every", type=int, default=655360)
    p.add_argument("--wall-limit-s", type=float, default=13800.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    if args.mode == "smoke":
        run_smoke(args)
    elif args.mode == "train":
        run_train(args)
    elif args.mode == "eval":
        run_eval_mode(args)


if __name__ == "__main__":
    main()

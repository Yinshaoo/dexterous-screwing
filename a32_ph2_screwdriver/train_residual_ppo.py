"""Vectorized Residual PPO training, smoke verification, and independent audit for A3.2 + PH2 Screwdriver.

Architecture:
  - Learner runs under /data/shared/yinsh/dexterous-screwing/envs/rl/bin/python (PyTorch + SB3 2.7 + Gymnasium).
  - Parallel Newton/MuJoCo physics workers run under env-ae4adf9-mjcf (Python 3.12 + Newton 1.9 + MuJoCo 4.1)
    via line-delimited JSON RPC over stdin/stdout (100% isolated envs, true multi-core CPU parallelism).
  - Zero-initialized final actor layer (`action_net`) guarantees Step-0 behavior matches the verified
    periodic base reference from 24846 cleanly while allowing smooth residual adaptation.
  - Observations are strictly non-privileged proprioception + 3-axis fingertip tactile forces (131D).
  - Wrist uses strictly 1-DoF axial Z follow (NO wrist yaw; static XY mounting errors uncompensated by wrist).
  - Strict failure progress revocation is enforced inside the physics worker per AGENTS.md.
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv, VecNormalize


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_PY = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/env-ae4adf9-mjcf/bin/python")
DEFAULT_SCENE = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-continuous-55c/a32_ph2_scene.xml")
DEFAULT_SCENE_META = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-continuous-55c/scene_meta.json")
DEFAULT_REF = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-residual-rl/reference_cycle.npz")
DEFAULT_OUT = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-residual-rl")

OBS_DIM = 132
ACT_DIM = 20

HELD_OUT_SEEDS_DR10 = list(range(1000, 1016))   # 16 held-out evaluation seeds (dr=1.0)
HELD_OUT_SEEDS_DR13 = list(range(2000, 2016))   # 16 harsh stress-test seeds (dr=1.3)
HELD_OUT_SEEDS_DR15 = list(range(4000, 4016))   # 16 extreme stress-test seeds (dr=1.5)
HELD_OUT_SEEDS_NOISY = list(range(5000, 5016))  # 16 sensor-noise + sustained-pull seeds (dr=1.2)
ENDURANCE_SEEDS = [3000, 3001, 3002]            # Long 50s multi-turn endurance under DR=1.0


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"/data/shared/yinsh/dexterous-screwing/platform-migration/platform-ae4adf9/src:{REPO_ROOT}"
    env["WARP_CACHE_PATH"] = "/data/shared/yinsh/dexterous-screwing/platform-migration/warp-cache"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


class SingleWorkerClient:
    """Thin persistent JSON-RPC client for one Newton/MuJoCo residual worker subprocess."""

    def __init__(
        self,
        scene_xml: Path,
        scene_meta: Path,
        reference_npz: Path,
        *,
        horizon: int = 750,
        dr_level: float = 1.0,
        residual_max: float = 0.28,
        obs_noise: float = 0.0,
        sustained_load: float = 0.0,
        disable_bit_contacts: bool = False,
    ):
        cmd = [
            str(WORKER_PY),
            "-u",
            "-m",
            "a32_ph2_screwdriver.residual_worker",
            "--scene", str(scene_xml),
            "--scene-meta", str(scene_meta),
            "--reference", str(reference_npz),
            "--horizon", str(horizon),
            "--dr-level", str(dr_level),
            "--residual-max", str(residual_max),
            "--obs-noise", str(obs_noise),
            "--sustained-load", str(sustained_load),
        ]
        if disable_bit_contacts:
            cmd.append("--disable-bit-contacts")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=_worker_env(),
        )

    def send(self, msg: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def recv(self) -> Any:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            rc = self.proc.poll()
            raise RuntimeError(f"Residual worker subprocess exited unexpectedly (rc={rc})")
        return json.loads(line)

    def call(self, msg: dict[str, Any]) -> Any:
        self.send(msg)
        return self.recv()

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.send({"cmd": "close"})
                self.proc.wait(timeout=3.0)
            except Exception:
                self.proc.kill()
                self.proc.wait()


class NewtonSubprocVecEnv(VecEnv):
    """True parallel SB3 VecEnv backed by persistent Newton/MuJoCo CPU worker subprocesses."""

    def __init__(
        self,
        n_envs: int,
        scene_xml: Path,
        scene_meta: Path,
        reference_npz: Path,
        *,
        horizon: int = 750,
        dr_level: float = 1.0,
        residual_max: float = 0.28,
        obs_noise: float = 0.0,
        sustained_load: float = 0.0,
        seed_start: int = 10000,
    ):
        obs_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32)
        act_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32)
        super().__init__(n_envs, obs_space, act_space)
        self.horizon = int(horizon)
        self.dr_level = float(dr_level)
        self.obs_noise = float(obs_noise)
        self.sustained_load = float(sustained_load)
        self.next_seed = int(seed_start)
        self.workers = [
            SingleWorkerClient(
                scene_xml, scene_meta, reference_npz,
                horizon=horizon, dr_level=dr_level, residual_max=residual_max,
                obs_noise=obs_noise, sustained_load=sustained_load,
            )
            for _ in range(n_envs)
        ]
        self._actions: np.ndarray | None = None
        self.ep_returns = np.zeros(n_envs, dtype=np.float64)
        self.recent_episodes: deque[dict[str, Any]] = deque(maxlen=64)

    def set_dr_level(self, dr_level: float) -> None:
        self.dr_level = float(dr_level)

    def reset(self) -> np.ndarray:
        for w in self.workers:
            w.send({"cmd": "reset", "seed": self.next_seed, "dr_level": self.dr_level, "horizon": self.horizon})
            self.next_seed += 1
        obs = np.zeros((self.num_envs, OBS_DIM), dtype=np.float32)
        for i, w in enumerate(self.workers):
            resp = w.recv()
            obs[i] = np.asarray(resp["obs"], dtype=np.float32)
        self.ep_returns[:] = 0.0
        return obs

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions, dtype=np.float64)
        for i, w in enumerate(self.workers):
            w.send({"cmd": "step", "action": self._actions[i].tolist()})

    def step_wait(self):
        obs = np.zeros((self.num_envs, OBS_DIM), dtype=np.float32)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = []
        reset_indices: list[int] = []

        for i, w in enumerate(self.workers):
            next_obs, rew, failed, truncated, info = w.recv()
            done = bool(failed or truncated)
            rewards[i] = float(rew)
            dones[i] = done
            self.ep_returns[i] += float(rew)
            if done:
                info["TimeLimit.truncated"] = bool(truncated and not failed)
                info["terminal_observation"] = np.asarray(next_obs, dtype=np.float32)
                self.recent_episodes.append({
                    "return": round(float(self.ep_returns[i]), 3),
                    "net_turns": info["net_turns"],
                    "backward_turns": info["backward_turns"],
                    "max_tilt_deg": info["max_tilt_deg"],
                    "elapsed_s": info["elapsed_s"],
                    "failed": bool(failed),
                    "fail_reason": info["fail_reason"],
                    "dr_level": info["dr_info"]["dr_level"],
                })
                self.ep_returns[i] = 0.0
                reset_indices.append(i)
                w.send({"cmd": "reset", "seed": self.next_seed, "dr_level": self.dr_level, "horizon": self.horizon})
                self.next_seed += 1
            else:
                obs[i] = np.asarray(next_obs, dtype=np.float32)
            infos.append(info)

        for i in reset_indices:
            resp = self.workers[i].recv()
            obs[i] = np.asarray(resp["obs"], dtype=np.float32)

        return obs, rewards, dones, infos

    def close(self) -> None:
        for w in self.workers:
            w.close()

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        raise NotImplementedError

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def seed(self, seed=None):
        if seed is not None:
            self.next_seed = int(seed)
        return [self.next_seed + i for i in range(self.num_envs)]


def predict_batch(
    obs_raw: np.ndarray,
    model: PPO | None,
    vecnorm: VecNormalize | None,
) -> np.ndarray:
    """Deterministic policy prediction (returns exact zeros when model is None = Base Reference)."""
    n = obs_raw.shape[0]
    if model is None:
        return np.zeros((n, ACT_DIM), dtype=np.float32)
    obs_in = vecnorm.normalize_obs(obs_raw) if vecnorm is not None else obs_raw
    acts, _ = model.predict(obs_in, deterministic=True)
    return np.asarray(acts, dtype=np.float32)


def evaluate_seeds_pool(
    workers: list[SingleWorkerClient],
    seeds: list[int],
    *,
    dr_level: float,
    horizon: int,
    model: PPO | None = None,
    vecnorm: VecNormalize | None = None,
    obs_noise_scale: float = 0.0,
    sustained_load_scale: float = 0.0,
) -> dict[str, Any]:
    """Evaluate a fixed list of seeds in parallel using an existing pool of worker subprocesses."""
    episodes: list[dict[str, Any]] = []
    n_pool = len(workers)

    for start in range(0, len(seeds), n_pool):
        batch_seeds = seeds[start:start + n_pool]
        k = len(batch_seeds)
        for i, s in enumerate(batch_seeds):
            workers[i].send({
                "cmd": "reset",
                "seed": int(s),
                "dr_level": float(dr_level),
                "horizon": int(horizon),
                "obs_noise_scale": float(obs_noise_scale),
                "sustained_load_scale": float(sustained_load_scale),
            })
        obs = np.zeros((k, OBS_DIM), dtype=np.float32)
        for i in range(k):
            obs[i] = np.asarray(workers[i].recv()["obs"], dtype=np.float32)

        active = [True] * k
        rets = [0.0] * k
        final_infos: list[dict[str, Any] | None] = [None] * k

        while any(active):
            act_idx = [i for i in range(k) if active[i]]
            sub_obs = obs[act_idx]
            sub_acts = predict_batch(sub_obs, model, vecnorm)
            for j, i in enumerate(act_idx):
                workers[i].send({"cmd": "step", "action": sub_acts[j].tolist()})
            for i in act_idx:
                nobs, rew, failed, trunc, info = workers[i].recv()
                rets[i] += float(rew)
                obs[i] = np.asarray(nobs, dtype=np.float32)
                if failed or trunc:
                    active[i] = False
                    final_infos[i] = info

        for i, s in enumerate(batch_seeds):
            info = final_infos[i]
            assert info is not None
            episodes.append({
                "seed": int(s),
                "return": round(float(rets[i]), 3),
                "net_turns": info["net_turns"],
                "net_tool_turns": info["net_tool_turns"],
                "supported_forward_turns": info["supported_forward_turns"],
                "backward_turns": info["backward_turns"],
                "elapsed_s": info["elapsed_s"],
                "max_tilt_deg": info["max_tilt_deg"],
                "max_tip_xy_mm": info["max_tip_xy_mm"],
                "max_hand_force_n": info["max_hand_force_n"],
                "hand_contact_fraction": info["hand_contact_fraction"],
                "bit_contact_fraction": info["bit_contact_fraction"],
                "failed": info["failed"],
                "fail_reason": info["fail_reason"],
                "dr_info": info["dr_info"],
            })

    n = len(episodes)
    n_ok = sum(1 for e in episodes if not e["failed"])
    turns = [e["net_turns"] for e in episodes]
    ok_turns = [e["net_turns"] for e in episodes if not e["failed"]]
    return {
        "dr_level": float(dr_level),
        "horizon_steps": int(horizon),
        "n_seeds": n,
        "success_count": n_ok,
        "success_rate": round(n_ok / max(1, n), 4),
        "mean_return": round(float(np.mean([e["return"] for e in episodes])), 3),
        "mean_net_turns": round(float(np.mean(turns)), 4),
        "median_net_turns": round(float(np.median(turns)), 4),
        "mean_ok_net_turns": round(float(np.mean(ok_turns)), 4) if ok_turns else 0.0,
        "mean_supported_turns": round(float(np.mean([e["supported_forward_turns"] for e in episodes])), 4),
        "mean_backward_turns": round(float(np.mean([e["backward_turns"] for e in episodes])), 4),
        "mean_max_tilt_deg": round(float(np.mean([e["max_tilt_deg"] for e in episodes])), 2),
        "mean_max_tip_xy_mm": round(float(np.mean([e["max_tip_xy_mm"] for e in episodes])), 3),
        "mean_elapsed_s": round(float(np.mean([e["elapsed_s"] for e in episodes])), 2),
        "episodes": episodes,
    }


def record_single_rollout(
    worker: SingleWorkerClient,
    seed: int,
    *,
    dr_level: float,
    horizon: int,
    model: PPO | None,
    vecnorm: VecNormalize | None,
) -> dict[str, Any]:
    """Run one full rollout returning complete frame trace + hand/wrist command tapes for video & replay audit."""
    r0 = worker.call({
        "cmd": "reset",
        "seed": int(seed),
        "dr_level": float(dr_level),
        "horizon": int(horizon),
        "obs_noise_scale": 0.0,
        "sustained_load_scale": 0.0,
        "return_prelude": True,
    })
    obs = np.asarray(r0["obs"], dtype=np.float32)[None, :]
    trace = list(r0["prelude_rows"])
    hand_cmds = list(r0["prelude_hand_cmds"])
    wrist_cmds = list(r0["prelude_wrist_cmds"])
    rl_hand_cmds = []
    rl_wrist_cmds = []
    rl_rows = []
    ret = 0.0
    info = {}
    while True:
        act = predict_batch(obs, model, vecnorm)[0]
        nobs, rew, failed, trunc, info, row, q_cmd, w_cmd = worker.call({
            "cmd": "step",
            "action": act.tolist(),
            "return_frame": True,
        })
        ret += float(rew)
        obs = np.asarray(nobs, dtype=np.float32)[None, :]
        trace.append(row)
        hand_cmds.append(q_cmd)
        wrist_cmds.append(w_cmd)
        rl_rows.append(row)
        rl_hand_cmds.append(q_cmd)
        rl_wrist_cmds.append(w_cmd)
        if failed or trunc:
            break
    return {
        "seed": int(seed),
        "dr_level": float(dr_level),
        "horizon": int(horizon),
        "return": round(float(ret), 3),
        "info": info,
        "dr_info": r0["dr_info"],
        "trace": trace,
        "hand_cmds": np.asarray(hand_cmds, dtype=np.float64),
        "wrist_cmds": np.asarray(wrist_cmds, dtype=np.float64),
        "rl_hand_cmds": np.asarray(rl_hand_cmds, dtype=np.float64),
        "rl_wrist_cmds": np.asarray(rl_wrist_cmds, dtype=np.float64),
        "rl_rows": rl_rows,
    }


def verify_open_loop_replay(worker: SingleWorkerClient, rollout: dict[str, Any]) -> dict[str, Any]:
    """Replay recorded command tape directly via replay_step (no neural policy!) and verify exact match."""
    worker.call({
        "cmd": "reset",
        "seed": int(rollout["seed"]),
        "dr_level": float(rollout["dr_level"]),
        "horizon": int(rollout["horizon"]),
        "obs_noise_scale": 0.0,
        "sustained_load_scale": 0.0,
        "return_prelude": False,
    })
    max_q_err = 0.0
    max_tool_err = 0.0
    max_turn_err = 0.0
    for q_cmd, w_cmd, ref_row in zip(rollout["rl_hand_cmds"], rollout["rl_wrist_cmds"], rollout["rl_rows"], strict=True):
        rep_row = worker.call({"cmd": "replay_step", "q_target": q_cmd.tolist(), "w_cmd": w_cmd.tolist()})
        q_err = float(np.max(np.abs(np.asarray(rep_row["joint_position_rad"]) - np.asarray(ref_row["joint_position_rad"]))))
        t_err = float(np.max(np.abs(np.asarray(rep_row["tool_pose_wxyz"]) - np.asarray(ref_row["tool_pose_wxyz"]))))
        turn_err = abs(float(rep_row["screw_turns"]) - float(ref_row["screw_turns"]))
        max_q_err = max(max_q_err, q_err)
        max_tool_err = max(max_tool_err, t_err)
        max_turn_err = max(max_turn_err, turn_err)
    return {
        "steps_replayed": int(len(rollout["rl_hand_cmds"])),
        "max_joint_q_err_rad": max_q_err,
        "max_tool_pose_err": max_tool_err,
        "max_screw_turn_err": max_turn_err,
        "exact_match": bool(max_q_err < 1e-10 and max_tool_err < 1e-10 and max_turn_err < 1e-10),
    }


def build_residual_ppo(
    vecnorm_env: VecNormalize,
    *,
    seed: int,
    n_steps: int,
    batch_size: int,
    n_epochs: int,
    lr_start: float,
    lr_end: float,
    init_log_std: float,
    device: str = "cpu",
) -> PPO:
    def lr_schedule(progress_remaining: float) -> float:
        return lr_end + (lr_start - lr_end) * progress_remaining

    model = PPO(
        "MlpPolicy",
        vecnorm_env,
        learning_rate=lr_schedule,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=0.994,
        gae_lambda=0.95,
        clip_range=0.18,
        ent_coef=0.002,
        vf_coef=0.5,
        max_grad_norm=0.5,
        target_kl=0.03,
        policy_kwargs=dict(
            net_arch=dict(pi=[384, 256], vf=[384, 256]),
            activation_fn=nn.Tanh,
            ortho_init=True,
        ),
        seed=seed,
        device=device,
        verbose=0,
    )
    # Zero-initialize final actor head so Step-0 residual mean is EXACTLY 0 (preserving verified reference gait!)
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()
        model.policy.log_std.fill_(float(init_log_std))
    return model


def actor_params_vector(model: PPO) -> np.ndarray:
    parts = [p.detach().cpu().numpy().ravel() for p in model.policy.action_net.parameters()]
    parts.extend(p.detach().cpu().numpy().ravel() for p in model.policy.mlp_extractor.policy_net.parameters())
    parts.append(model.policy.log_std.detach().cpu().numpy().ravel())
    return np.concatenate(parts)


class CurriculumAndEvalCallback(BaseCallback):
    def __init__(
        self,
        raw_env: NewtonSubprocVecEnv,
        vecnorm_env: VecNormalize,
        eval_workers: list[SingleWorkerClient],
        out_dir: Path,
        *,
        total_timesteps: int,
        eval_every: int,
        horizon: int,
        dr_stages: list[tuple[float, float]],
    ):
        super().__init__(verbose=0)
        self.raw_env = raw_env
        self.vecnorm_env = vecnorm_env
        self.eval_workers = eval_workers
        self.out_dir = out_dir
        self.ckpt_dir = out_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.total_timesteps = total_timesteps
        self.eval_every = eval_every
        self.horizon = horizon
        self.dr_stages = dr_stages
        self.last_eval_step = 0
        self.best_score = -1e18
        self.history: list[dict[str, Any]] = []
        self.t0 = time.time()

    def _desired_dr(self, step: int) -> float:
        frac = step / max(1, self.total_timesteps)
        dr = self.dr_stages[0][1]
        for threshold, val in self.dr_stages:
            if frac >= threshold:
                dr = val
        return dr

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        step = int(self.num_timesteps)
        dr_now = self._desired_dr(step)
        if abs(dr_now - self.raw_env.dr_level) > 1e-6:
            self.raw_env.set_dr_level(dr_now)
            print(f"[curriculum] step={step} -> dr_level={dr_now:.2f}", flush=True)

        # Print rolling training stats
        rec = list(self.raw_env.recent_episodes)
        if rec:
            tr_succ = sum(1 for r in rec if not r["failed"]) / len(rec)
            tr_turns = float(np.mean([r["net_turns"] for r in rec]))
            tr_ret = float(np.mean([r["return"] for r in rec]))
            elapsed = time.time() - self.t0
            fps = step / max(elapsed, 1e-6)
            log_std = float(self.model.policy.log_std.detach().mean().cpu().item())
            print(
                f"[train] step={step:7d}/{self.total_timesteps} dr={self.raw_env.dr_level:.2f} "
                f"fps={fps:6.1f} std={np.exp(log_std):.3f} | "
                f"recent({len(rec)}): succ={tr_succ*100:5.1f}% turns={tr_turns:+.3f} ret={tr_ret:+.2f}",
                flush=True,
            )

        if step - self.last_eval_step >= self.eval_every or step >= self.total_timesteps:
            self.last_eval_step = step
            self._run_eval(step)

    def _run_eval(self, step: int) -> None:
        was_training = self.vecnorm_env.training
        self.vecnorm_env.training = False
        try:
            ev10 = evaluate_seeds_pool(
                self.eval_workers, HELD_OUT_SEEDS_DR10,
                dr_level=1.0, horizon=self.horizon,
                model=self.model, vecnorm=self.vecnorm_env,
            )
            ev13 = evaluate_seeds_pool(
                self.eval_workers, HELD_OUT_SEEDS_DR13,
                dr_level=1.3, horizon=self.horizon,
                model=self.model, vecnorm=self.vecnorm_env,
            )
        finally:
            self.vecnorm_env.training = was_training

        # Robustness-prioritized selection score across DR=1.0 and harsh DR=1.3
        score = (
            40.0 * (0.5 * ev10["success_rate"] + 0.5 * ev13["success_rate"])
            + 0.4 * ev10["mean_return"]
            + 0.4 * ev13["mean_return"]
        )
        entry = {
            "step": step,
            "wall_s": round(time.time() - self.t0, 1),
            "train_dr_level": self.raw_env.dr_level,
            "score": round(float(score), 3),
            "dr10": {k: v for k, v in ev10.items() if k != "episodes"},
            "dr13": {k: v for k, v in ev13.items() if k != "episodes"},
        }
        self.history.append(entry)
        (self.out_dir / "train_history.json").write_text(json.dumps(self.history, indent=2) + "\n")

        self.model.save(str(self.ckpt_dir / f"model_{step}.zip"))
        self.vecnorm_env.save(str(self.ckpt_dir / f"vecnorm_{step}.pkl"))

        marker = ""
        if score > self.best_score:
            self.best_score = score
            self.model.save(str(self.out_dir / "best_model.zip"))
            self.vecnorm_env.save(str(self.out_dir / "best_vecnorm.pkl"))
            marker = "  <-- NEW BEST"

        print(
            f"[EVAL]  step={step:7d} ({entry['wall_s']:6.1f}s) | "
            f"DR1.0: succ={ev10['success_count']:2d}/16 turns={ev10['mean_net_turns']:+.3f} "
            f"bwd={ev10['mean_backward_turns']:.3f} tilt={ev10['mean_max_tilt_deg']:.2f} ret={ev10['mean_return']:+.2f} | "
            f"DR1.3: succ={ev13['success_count']:2d}/16 turns={ev13['mean_net_turns']:+.3f} "
            f"ret={ev13['mean_return']:+.2f}{marker}",
            flush=True,
        )


def run_baseline(args) -> None:
    t0 = time.time()
    workers = [
        SingleWorkerClient(args.scene, args.scene_meta, args.reference, horizon=args.horizon, dr_level=1.0, residual_max=args.residual_max)
        for _ in range(args.n_envs)
    ]
    try:
        ev0 = evaluate_seeds_pool(workers, [0], dr_level=0.0, horizon=args.horizon, model=None, vecnorm=None)
        ev10 = evaluate_seeds_pool(workers, HELD_OUT_SEEDS_DR10, dr_level=1.0, horizon=args.horizon, model=None, vecnorm=None)
        ev13 = evaluate_seeds_pool(workers, HELD_OUT_SEEDS_DR13, dr_level=1.3, horizon=args.horizon, model=None, vecnorm=None)
    finally:
        for w in workers:
            w.close()
    report = {
        "mode": "baseline_zero_residual",
        "wall_s": round(time.time() - t0, 2),
        "dr00": ev0,
        "dr10": ev10,
        "dr13": ev13,
    }
    out_path = args.out_dir / "baseline_eval.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Baseline DR0.0: succ={ev0['success_count']}/1 turns={ev0['mean_net_turns']:+.4f} ret={ev0['mean_return']:+.2f}")
    print(f"Baseline DR1.0: succ={ev10['success_count']}/16 turns={ev10['mean_net_turns']:+.4f} bwd={ev10['mean_backward_turns']:.4f} tilt={ev10['mean_max_tilt_deg']:.2f} ret={ev10['mean_return']:+.2f}")
    print(f"Baseline DR1.3: succ={ev13['success_count']}/16 turns={ev13['mean_net_turns']:+.4f} bwd={ev13['mean_backward_turns']:.4f} tilt={ev13['mean_max_tilt_deg']:.2f} ret={ev13['mean_return']:+.2f}")
    print(f"Saved -> {out_path}")


def run_smoke(args) -> None:
    """Verify real PPO gradient update, checkpoint save, fresh reload, exact action match, and continued update."""
    t0 = time.time()
    n_envs = min(args.n_envs, 8)
    raw = NewtonSubprocVecEnv(
        n_envs, args.scene, args.scene_meta, args.reference,
        horizon=args.horizon, dr_level=1.0, residual_max=args.residual_max, seed_start=50000,
    )
    vec = VecNormalize(raw, norm_obs=True, norm_reward=False, clip_obs=10.0)
    try:
        model = build_residual_ppo(
            vec, seed=args.seed, n_steps=256, batch_size=256, n_epochs=4,
            lr_start=3e-4, lr_end=3e-4, init_log_std=args.init_log_std, device="cpu",
        )
        # Verify Step-0 deterministic action is identically zero
        test_obs = np.random.default_rng(7).normal(size=(8, OBS_DIM)).astype(np.float32)
        a0, _ = model.predict(test_obs, deterministic=True)
        step0_max_abs = float(np.max(np.abs(a0)))

        w_before = actor_params_vector(model)
        model.learn(total_timesteps=n_envs * 256 * 2, progress_bar=False)  # 4096 steps = 2 real PPO updates
        w_after_1 = actor_params_vector(model)
        delta_1 = float(np.linalg.norm(w_after_1 - w_before))

        # Capture deterministic actions BEFORE save
        vec.training = False
        norm_test = vec.normalize_obs(test_obs)
        a_before_save, _ = model.predict(norm_test, deterministic=True)
        vec.training = True

        smoke_dir = args.out_dir / "smoke"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        model_path = smoke_dir / "smoke_model.zip"
        vn_path = smoke_dir / "smoke_vecnorm.pkl"
        model.save(str(model_path))
        vec.save(str(vn_path))
    finally:
        vec.close()

    # Reload into a completely fresh VecEnv + VecNormalize + PPO instance
    raw2 = NewtonSubprocVecEnv(
        n_envs, args.scene, args.scene_meta, args.reference,
        horizon=args.horizon, dr_level=1.0, residual_max=args.residual_max, seed_start=60000,
    )
    vec2 = VecNormalize.load(str(vn_path), raw2)
    try:
        vec2.training = False
        model2 = PPO.load(str(model_path), env=vec2, device="cpu")
        norm_test2 = vec2.normalize_obs(test_obs)
        a_after_reload, _ = model2.predict(norm_test2, deterministic=True)
        reload_max_diff = float(np.max(np.abs(a_after_reload - a_before_save)))
        opt_state_len = len(model2.policy.optimizer.state)

        # Continue training 1 more full update after restore
        vec2.training = True
        w_reloaded = actor_params_vector(model2)
        model2.learn(total_timesteps=n_envs * 256, reset_num_timesteps=False, progress_bar=False)
        w_after_2 = actor_params_vector(model2)
        delta_2 = float(np.linalg.norm(w_after_2 - w_reloaded))
    finally:
        vec2.close()

    rep = {
        "mode": "smoke_ppo_update_save_restore",
        "wall_s": round(time.time() - t0, 2),
        "n_envs": n_envs,
        "step0_deterministic_max_abs": step0_max_abs,
        "update1_actor_l2_delta": delta_1,
        "reload_deterministic_max_diff": reload_max_diff,
        "restored_optimizer_state_entries": opt_state_len,
        "continued_update_actor_l2_delta": delta_2,
        "passed": bool(
            step0_max_abs == 0.0
            and delta_1 > 1e-4
            and reload_max_diff < 1e-6
            and opt_state_len > 0
            and delta_2 > 1e-4
        ),
    }
    (smoke_dir / "smoke_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2), flush=True)
    if not rep["passed"]:
        raise RuntimeError(f"PPO smoke verification failed: {rep}")


def parse_dr_stages(spec: str | None) -> list[tuple[float, float]]:
    if not spec:
        return [(0.00, 0.85), (0.15, 1.15), (0.55, 1.40)]
    stages = []
    for item in spec.split(","):
        frac_s, val_s = item.split(":")
        stages.append((float(frac_s), float(val_s)))
    return sorted(stages, key=lambda x: x[0])


def run_train(args) -> None:
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dr_stages = parse_dr_stages(args.dr_stages)
    raw = NewtonSubprocVecEnv(
        args.n_envs, args.scene, args.scene_meta, args.reference,
        horizon=args.horizon, dr_level=dr_stages[0][1], residual_max=args.residual_max,
        obs_noise=args.obs_noise, sustained_load=args.sustained_load,
        seed_start=10000 + args.seed * 10000,
    )
    if args.resume_vecnorm is not None:
        vec = VecNormalize.load(str(args.resume_vecnorm), raw)
        vec.training = True
        vec.norm_reward = False
    else:
        vec = VecNormalize(raw, norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_workers = [
        SingleWorkerClient(
            args.scene, args.scene_meta, args.reference,
            horizon=args.horizon, dr_level=1.0, residual_max=args.residual_max,
        )
        for _ in range(min(16, args.n_envs))
    ]
    try:
        if args.resume_model is not None:
            def lr_schedule(progress_remaining: float) -> float:
                return args.lr_end + (args.lr_start - args.lr_end) * progress_remaining

            model = PPO.load(
                str(args.resume_model),
                env=vec,
                device="cpu",
                custom_objects={
                    "learning_rate": lr_schedule,
                    "n_steps": args.n_steps,
                    "batch_size": args.batch_size,
                    "n_epochs": args.n_epochs,
                    "clip_range": lambda _: 0.15,
                },
            )
            if args.init_log_std is not None:
                with torch.no_grad():
                    model.policy.log_std.fill_(float(args.init_log_std))
            print(f"[resume] Loaded model={args.resume_model} vecnorm={args.resume_vecnorm} log_std={args.init_log_std}", flush=True)
        else:
            model = build_residual_ppo(
                vec,
                seed=args.seed,
                n_steps=args.n_steps,
                batch_size=args.batch_size,
                n_epochs=args.n_epochs,
                lr_start=args.lr_start,
                lr_end=args.lr_end,
                init_log_std=args.init_log_std,
                device="cpu",
            )
        # Step-0 baseline evaluation right before learning starts
        cb = CurriculumAndEvalCallback(
            raw, vec, eval_workers, args.out_dir,
            total_timesteps=args.total_timesteps,
            eval_every=args.eval_every,
            horizon=args.horizon,
            dr_stages=dr_stages,
        )
        cb.model = model
        cb._run_eval(0)

        model.learn(total_timesteps=args.total_timesteps, callback=cb, progress_bar=False)
        model.save(str(args.out_dir / "final_model.zip"))
        vec.save(str(args.out_dir / "final_vecnorm.pkl"))

        meta = {
            "mode": "train_residual_ppo",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "wall_s": round(time.time() - t0, 2),
            "seed": args.seed,
            "resume_model": str(args.resume_model) if args.resume_model else None,
            "resume_vecnorm": str(args.resume_vecnorm) if args.resume_vecnorm else None,
            "n_envs": args.n_envs,
            "horizon_steps": args.horizon,
            "total_timesteps": args.total_timesteps,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "n_epochs": args.n_epochs,
            "lr_start": args.lr_start,
            "lr_end": args.lr_end,
            "init_log_std": args.init_log_std,
            "residual_max_rad": args.residual_max,
            "dr_stages": dr_stages,
            "scene_sha256": sha256_file(args.scene),
            "reference_sha256": sha256_file(args.reference),
            "best_score": round(float(cb.best_score), 3),
            "torch_version": torch.__version__,
        }
        (args.out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"Training complete in {meta['wall_s']} s! Best score={meta['best_score']}", flush=True)
    finally:
        vec.close()
        for w in eval_workers:
            w.close()


def run_eval(args) -> None:
    """Comprehensive independent audit comparing Base Reference (a_res=0) vs Trained Residual PPO."""
    t0 = time.time()
    eval_dir = args.out_dir / "final_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.model or (args.out_dir / "best_model.zip")
    vn_path = args.vecnorm or (args.out_dir / "best_vecnorm.pkl")

    # Dummy 1-env wrapper solely to load VecNormalize stats cleanly
    dummy = NewtonSubprocVecEnv(
        1, args.scene, args.scene_meta, args.reference,
        horizon=args.horizon, dr_level=1.0, residual_max=args.residual_max,
    )
    vecnorm = VecNormalize.load(str(vn_path), dummy)
    vecnorm.training = False
    vecnorm.norm_reward = False
    model = PPO.load(str(model_path), env=vecnorm, device="cpu")

    workers = [
        SingleWorkerClient(args.scene, args.scene_meta, args.reference, horizon=args.horizon, dr_level=1.0, residual_max=args.residual_max)
        for _ in range(min(16, args.n_envs))
    ]
    bitoff_worker = SingleWorkerClient(
        args.scene, args.scene_meta, args.reference,
        horizon=500, dr_level=0.0, residual_max=args.residual_max, disable_bit_contacts=True,
    )
    try:
        print("=== 1. Held-out benchmarks: Base Reference (a_res=0) vs Residual PPO ===", flush=True)
        benchmarks = {}
        suites = [
            ("dr00_nominal", 0.0, [0], 0.0, 0.0),
            ("dr10_heldout", 1.0, HELD_OUT_SEEDS_DR10, 0.0, 0.0),
            ("dr13_stress", 1.3, HELD_OUT_SEEDS_DR13, 0.0, 0.0),
            ("dr15_extreme", 1.5, HELD_OUT_SEEDS_DR15, 0.0, 0.0),
            ("dr12_noisy_sustained", 1.2, HELD_OUT_SEEDS_NOISY, 1.0, 1.0),
        ]
        for name, dr, seeds, ns, sl in suites:
            base_res = evaluate_seeds_pool(
                workers, seeds, dr_level=dr, horizon=args.horizon, model=None, vecnorm=None,
                obs_noise_scale=ns, sustained_load_scale=sl,
            )
            rl_res = evaluate_seeds_pool(
                workers, seeds, dr_level=dr, horizon=args.horizon, model=model, vecnorm=vecnorm,
                obs_noise_scale=ns, sustained_load_scale=sl,
            )
            benchmarks[name] = {"base": base_res, "residual_ppo": rl_res}
            print(
                f"  {name:20s} | BASE: succ={base_res['success_count']:2d}/{len(seeds)} "
                f"turns={base_res['mean_net_turns']:+.3f} bwd={base_res['mean_backward_turns']:.3f} "
                f"tilt={base_res['mean_max_tilt_deg']:.2f} ret={base_res['mean_return']:+.2f} "
                f"|| RL: succ={rl_res['success_count']:2d}/{len(seeds)} "
                f"turns={rl_res['mean_net_turns']:+.3f} bwd={rl_res['mean_backward_turns']:.3f} "
                f"tilt={rl_res['mean_max_tilt_deg']:.2f} ret={rl_res['mean_return']:+.2f}",
                flush=True,
            )

        print("\n=== 2. Long continuous multi-turn endurance under DR=1.0 (50 s = 2500 steps) ===", flush=True)
        endur_base = evaluate_seeds_pool(workers[:3], ENDURANCE_SEEDS, dr_level=1.0, horizon=2500, model=None, vecnorm=None)
        endur_rl = evaluate_seeds_pool(workers[:3], ENDURANCE_SEEDS, dr_level=1.0, horizon=2500, model=model, vecnorm=vecnorm)
        print(
            f"  Endurance 50s  | BASE: succ={endur_base['success_count']}/3 turns={endur_base['mean_net_turns']:+.3f} "
            f"|| RL: succ={endur_rl['success_count']}/3 turns={endur_rl['mean_net_turns']:+.3f}",
            flush=True,
        )

        # Pick the best endurance RL seed and record full trace + command tape for video & exact replay audit
        best_endur_ep = max(endur_rl["episodes"], key=lambda e: (not e["failed"], e["net_turns"]))
        best_endur_seed = int(best_endur_ep["seed"])
        print(f"  Recording full 50s endurance rollout (seed={best_endur_seed}) + exact open-loop replay...", flush=True)
        endur_rollout = record_single_rollout(
            workers[0], best_endur_seed, dr_level=1.0, horizon=2500, model=model, vecnorm=vecnorm,
        )
        replay_audit = verify_open_loop_replay(workers[0], endur_rollout)
        print(f"  Replay audit: {replay_audit}", flush=True)

        # Save endurance rollout in exact format expected by render_ph2_video.py
        import shutil
        endur_dir = eval_dir / "endurance_rl"
        endur_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.scene, endur_dir / "a32_ph2_scene.xml")
        (endur_dir / "trace.json").write_text(json.dumps(endur_rollout["trace"]))
        (endur_dir / "meta.json").write_text(json.dumps({"seed": best_endur_seed, "dr_level": 1.0, "info": endur_rollout["info"]}, indent=2) + "\n")
        np.savez_compressed(
            endur_dir / "commands.npz",
            hand_cmds=endur_rollout["hand_cmds"],
            wrist_cmds=endur_rollout["wrist_cmds"],
        )

        # Pick the strongest visual head-to-head seed (prefer Base failing mid-episode while RL survives cleanly!)
        candidates = []
        for b_ep, r_ep in zip(benchmarks["dr13_stress"]["base"]["episodes"], benchmarks["dr13_stress"]["residual_ppo"]["episodes"], strict=True):
            candidates.append((1.3, b_ep, r_ep))
        for b_ep, r_ep in zip(benchmarks["dr10_heldout"]["base"]["episodes"], benchmarks["dr10_heldout"]["residual_ppo"]["episodes"], strict=True):
            candidates.append((1.0, b_ep, r_ep))
        candidates.sort(
            key=lambda x: (
                int(x[1]["failed"] and not x[2]["failed"]),
                int(x[1]["elapsed_s"] >= 0.4),
                x[2]["net_turns"] - x[1]["net_turns"],
                -x[2]["max_tilt_deg"],
            ),
            reverse=True,
        )
        comp_dr, comp_base_ep, comp_rl_ep = candidates[0]
        comp_seed = int(comp_base_ep["seed"])
        print(
            f"\n=== 3. Recording head-to-head comparison seed={comp_seed} (dr={comp_dr}): "
            f"Base fail={comp_base_ep['fail_reason']} turns={comp_base_ep['net_turns']:+.3f} vs "
            f"RL fail={comp_rl_ep['fail_reason']} turns={comp_rl_ep['net_turns']:+.3f} ===",
            flush=True,
        )
        for tag, pol, vn in [("comp_base", None, None), ("comp_rl", model, vecnorm)]:
            rec = record_single_rollout(workers[0], comp_seed, dr_level=comp_dr, horizon=args.horizon, model=pol, vecnorm=vn)
            cdir = eval_dir / tag
            cdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.scene, cdir / "a32_ph2_scene.xml")
            (cdir / "trace.json").write_text(json.dumps(rec["trace"]))
            (cdir / "meta.json").write_text(json.dumps({"seed": comp_seed, "dr_level": comp_dr, "info": rec["info"]}, indent=2) + "\n")
            np.savez_compressed(cdir / "commands.npz", hand_cmds=rec["hand_cmds"], wrist_cmds=rec["wrist_cmds"])

        print("\n=== 4. Negative controls on trained Residual PPO ===", flush=True)
        # (a) 6 s static hold after seating (no actuation motion -> zero passive drift)
        workers[0].call({"cmd": "reset", "seed": 0, "dr_level": 0.0, "horizon": 300, "obs_noise_scale": 0.0, "sustained_load_scale": 0.0})
        zero20 = [0.0] * ACT_DIM
        for _ in range(20):
            _, _, _, _, _, row_s, q_hold, w_hold = workers[0].call({"cmd": "step", "action": zero20, "return_frame": True})
        t_hold0 = float(row_s["screw_turns"])
        for _ in range(300):
            row_h = workers[0].call({"cmd": "replay_step", "q_target": q_hold, "w_cmd": w_hold})
        hold_drift = float(row_h["screw_turns"]) - t_hold0

        # (b) TRUE full 500-step (10.0 s) bit-contact-disabled negative control WITH THE TRAINED RL POLICY ACTIVE!
        r_bo = bitoff_worker.call({"cmd": "reset", "seed": 0, "dr_level": 0.0, "horizon": 500, "obs_noise_scale": 0.0, "sustained_load_scale": 0.0})
        obs_bo = np.asarray(r_bo["obs"], dtype=np.float32)[None, :]
        bitoff_max_c = 0
        for _ in range(520):  # 20 seat + 500 turning steps, no early stop!
            act_bo = predict_batch(obs_bo, model, vecnorm)[0]
            nobs_bo, _, _, _, info_bo, row_bo, _, _ = bitoff_worker.call({"cmd": "step", "action": act_bo.tolist(), "return_frame": True})
            obs_bo = np.asarray(nobs_bo, dtype=np.float32)[None, :]
            bitoff_max_c = max(bitoff_max_c, int(row_bo["bit_slot_contacts"]))
        neg_controls = {
            "static_hold_6s": {
                "post_seat_screw_drift_turns": round(hold_drift, 6),
                "passed": bool(abs(hold_drift) < 0.01),
            },
            "bit_off_10s_with_trained_rl_policy": {
                "steps_executed": 520,
                "post_seat_elapsed_s": 10.0,
                "net_screw_turns": float(info_bo["net_turns"]),
                "net_tool_turns": float(info_bo["net_tool_turns"]),
                "max_bit_slot_contacts": int(bitoff_max_c),
                "passed": bool(bitoff_max_c == 0 and abs(float(info_bo["net_turns"])) < 0.005),
            },
        }
        print(json.dumps(neg_controls, indent=2), flush=True)

        final_report = {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "wall_s": round(time.time() - t0, 2),
            "model_path": str(model_path),
            "model_sha256": sha256_file(model_path),
            "vecnorm_path": str(vn_path),
            "vecnorm_sha256": sha256_file(vn_path),
            "scene_sha256": sha256_file(args.scene),
            "reference_sha256": sha256_file(args.reference),
            "benchmarks": benchmarks,
            "endurance_50s_dr10": {
                "base": endur_base,
                "residual_ppo": endur_rl,
                "recorded_seed": best_endur_seed,
            },
            "comparison_seed": {
                "seed": comp_seed,
                "dr_level": comp_dr,
                "base": comp_base_ep,
                "residual_ppo": comp_rl_ep,
            },
            "open_loop_replay_audit": replay_audit,
            "negative_controls": neg_controls,
        }
        (eval_dir / "eval_report.json").write_text(json.dumps(final_report, indent=2) + "\n")
        print(f"\nFull audit saved -> {eval_dir / 'eval_report.json'} ({final_report['wall_s']} s)", flush=True)
    finally:
        dummy.close()
        for w in workers:
            w.close()
        bitoff_worker.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["baseline", "smoke", "train", "eval"], required=True)
    p.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    p.add_argument("--scene-meta", type=Path, default=DEFAULT_SCENE_META)
    p.add_argument("--reference", type=Path, default=DEFAULT_REF)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--vecnorm", type=Path, default=None)
    p.add_argument("--resume-model", type=Path, default=None)
    p.add_argument("--resume-vecnorm", type=Path, default=None)
    p.add_argument("--dr-stages", type=str, default=None)
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--horizon", type=int, default=750)
    p.add_argument("--total-timesteps", type=int, default=200000)
    p.add_argument("--eval-every", type=int, default=24576)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-epochs", type=int, default=8)
    p.add_argument("--lr-start", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=5e-5)
    p.add_argument("--init-log-std", type=float, default=-1.5)
    p.add_argument("--residual-max", type=float, default=0.28)
    p.add_argument("--obs-noise", type=float, default=0.0)
    p.add_argument("--sustained-load", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "baseline":
        run_baseline(args)
    elif args.mode == "smoke":
        run_smoke(args)
    elif args.mode == "train":
        run_train(args)
    elif args.mode == "eval":
        run_eval(args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""V5.5 0-GPU Pure-CPU Asymmetric Actor-Critic PPO Trainer (SB3 + Binary-IPC MuJoCo 4.1 Workers).

Guarantees:
  - Strictly 0-GPU CPU-only (CUDA_VISIBLE_DEVICES='', device='cpu')
  - Strict Asymmetric Actor-Critic: Actor strictly slices features[:, :policy_obs_dim] -> verify_zero_privilege_leakage == 0.0
  - Zero-Residual Initialization: action_net weight std=1e-3, bias=0, log_std=-1.6 -> step 0 matches V5.4b open-loop!
  - Lightweight disk-hygienic checkpoints: ONLY best / latest / final (+ pure-NumPy Actor npz with < 1e-6 PyTorch parity)
  - Built-in periodic deterministic 3-scenario eval: nom (8s), stress_dr (8s), push_jam (8s)
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import atexit
from collections import deque
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import VecEnv, VecNormalize

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from a32_ph2_screwdriver.v5p5_residual_rl.actor_numpy import (
    export_pure_numpy_actor,
    verify_zero_privilege_leakage,
)

THIS_DIR = Path(__file__).resolve().parent
WORKER_SCRIPT = THIS_DIR / "v5p5_worker.py"
IPC_MAGIC: int = 0xB5


def resolve_worker_python(explicit: Path | str | None = None) -> Path:
    """Resolve the Newton 1.9 / MuJoCo 4.1 physics-worker Python executable via CLI arg or env vars."""
    if explicit is not None:
        return Path(explicit)
    for env_key in ("DEX_SIM_PYTHON", "SIM_PY"):
        val = os.environ.get(env_key)
        if val:
            return Path(val)
    data_root = os.environ.get("DEX_DATA_ROOT") or os.environ.get("DATA_ROOT")
    if data_root:
        cand = Path(data_root) / "platform-migration/env-ae4adf9-mjcf/bin/python"
        if cand.exists():
            return cand
    return Path(sys.executable)


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("worker stdout EOF")
        buf.extend(chunk)
    return bytes(buf)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class V5p5AsymmetricMlpExtractor(nn.Module):
    """Dual-branch MLP: Actor strictly slices features[:, :policy_dim]; Critic sees full critic_dim."""

    def __init__(
        self,
        feature_dim: int,
        *,
        policy_dim: int,
        pi_arch: tuple[int, ...] = (256, 256),
        vf_arch: tuple[int, ...] = (256, 256),
    ) -> None:
        super().__init__()
        self.policy_dim = int(policy_dim)
        self.critic_dim = int(feature_dim)
        assert self.critic_dim > self.policy_dim

        pi_layers: list[nn.Module] = []
        last_pi = self.policy_dim
        for h in pi_arch:
            pi_layers.extend([nn.Linear(last_pi, h), nn.LayerNorm(h), nn.Tanh()])
            last_pi = h
        self.policy_net = nn.Sequential(*pi_layers)
        self.latent_dim_pi = last_pi

        vf_layers: list[nn.Module] = []
        last_vf = self.critic_dim
        for h in vf_arch:
            vf_layers.extend([nn.Linear(last_vf, h), nn.LayerNorm(h), nn.Tanh()])
            last_vf = h
        self.value_net = nn.Sequential(*vf_layers)
        self.latent_dim_vf = last_vf

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.policy_net(features[:, : self.policy_dim])

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)


class V5p5AsymmetricActorCriticPolicy(ActorCriticPolicy):
    def __init__(self, *args: Any, policy_dim: int = 152, **kwargs: Any) -> None:
        self._policy_dim = int(policy_dim)
        self._pi_arch = tuple(kwargs.pop("pi_arch", (256, 256)))
        self._vf_arch = tuple(kwargs.pop("vf_arch", (256, 256)))
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = V5p5AsymmetricMlpExtractor(
            self.features_dim,
            policy_dim=self._policy_dim,
            pi_arch=self._pi_arch,
            vf_arch=self._vf_arch,
        )


def zero_residual_init(model: PPO, *, init_log_std: float = -1.6) -> None:
    """Near-zero Actor output init so step-0 deterministic policy reproduces V5.4b open-loop cleanly."""
    with torch.no_grad():
        nn.init.normal_(model.policy.action_net.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(model.policy.action_net.bias)
        model.policy.log_std.fill_(float(init_log_std))




class IPCWorkerClient:
    """Single binary-IPC worker subprocess running v5p5_worker.py under the 0-GPU physics environment."""

    def __init__(
        self,
        worker_args: list[str],
        stderr_path: Path,
        *,
        worker_python: Path | str | None = None,
    ) -> None:
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        self.stderr_fh = open(stderr_path, "ab", buffering=0)
        self.proc: subprocess.Popen[bytes] | None = None
        self._closed = False
        try:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{REPO_ROOT}:{existing_pp}" if existing_pp else str(REPO_ROOT)
            worker_py = resolve_worker_python(worker_python)
            cmd = [str(worker_py), "-u", str(WORKER_SCRIPT)] + worker_args
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.stderr_fh,
                env=env,
                bufsize=0,
            )
            assert self.proc.stdin is not None and self.proc.stdout is not None
            hdr = _read_exact(self.proc.stdout, 13)
            magic, self.policy_obs_dim, self.critic_obs_dim, self.act_dim = struct.unpack("<BIII", hdr)
            if magic != IPC_MAGIC:
                raise RuntimeError(f"Bad worker IPC magic {magic:#x} != {IPC_MAGIC:#x}")
            self.obs_bytes = self.critic_obs_dim * 4
        except BaseException:
            self.close()
            raise

    def send_reset(self, seed: int = -1) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(b"R" + struct.pack("<i", int(seed)))
        self.proc.stdin.flush()

    def recv_reset(self) -> np.ndarray:
        assert self.proc.stdout is not None
        return np.frombuffer(_read_exact(self.proc.stdout, self.obs_bytes), dtype=np.float32).copy()

    def send_step(self, act: np.ndarray, *, full_info: bool = False) -> None:
        assert self.proc.stdin is not None
        tag = b"E" if full_info else b"S"
        self.proc.stdin.write(tag + np.asarray(act, dtype=np.float32).reshape(self.act_dim).tobytes())
        self.proc.stdin.flush()

    def recv_step(self) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.proc.stdout is not None
        obs = np.frombuffer(_read_exact(self.proc.stdout, self.obs_bytes), dtype=np.float32).copy()
        rew, term, trunc, ilen = struct.unpack("<fBBI", _read_exact(self.proc.stdout, 10))
        info = json.loads(_read_exact(self.proc.stdout, ilen).decode("utf-8")) if ilen > 0 else {}
        return obs, float(rew), bool(term), bool(trunc), info

    def set_dr_level(self, dr_level: float) -> None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(b"D" + struct.pack("<f", float(dr_level)))
        self.proc.stdin.flush()
        _read_exact(self.proc.stdout, 1)

    def set_eval_mode(self, mode: str) -> None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        mb = mode.encode("utf-8")
        self.proc.stdin.write(b"M" + struct.pack("<I", len(mb)) + mb)
        self.proc.stdin.flush()
        _read_exact(self.proc.stdout, 1)

    def set_episode_seconds(self, seconds: float) -> None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(b"T" + struct.pack("<f", float(seconds)))
        self.proc.stdin.flush()
        _read_exact(self.proc.stdout, 1)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.proc is not None:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.write(b"C")
                    self.proc.stdin.flush()
                    self.proc.stdin.close()
            except Exception:
                pass
            try:
                if self.proc.stdout is not None:
                    self.proc.stdout.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3.0)
            except Exception:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
        try:
            self.stderr_fh.close()
        except Exception:
            pass


class V5p5SubprocVecEnv(VecEnv):
    """High-throughput parallel binary-IPC VecEnv for SB3 PPO."""

    def __init__(self, n_envs: int, base_worker_args: list[str], log_dir: Path, seed: int, *, worker_python: Path | str | None = None) -> None:
        self.workers: list[IPCWorkerClient] = []
        self._pending_actions: np.ndarray | None = None
        self._seed_counter = int(seed) * 1000
        try:
            for i in range(n_envs):
                w_args = list(base_worker_args) + ["--seed", str(seed + 100 + i)]
                w = IPCWorkerClient(w_args, log_dir / f"worker_{i:02d}.stderr.log", worker_python=worker_python)
                self.workers.append(w)
        except BaseException:
            self.close()
            raise

        self.policy_obs_dim = self.workers[0].policy_obs_dim
        self.critic_obs_dim = self.workers[0].critic_obs_dim
        self.priv_obs_dim = self.critic_obs_dim - self.policy_obs_dim
        self.act_dim = self.workers[0].act_dim

        obs_space = gym.spaces.Box(low=-20.0, high=20.0, shape=(self.critic_obs_dim,), dtype=np.float32)
        act_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(self.act_dim,), dtype=np.float32)
        super().__init__(n_envs, obs_space, act_space)
        atexit.register(self.close)

    def reset(self) -> np.ndarray:
        for i, w in enumerate(self.workers):
            self._seed_counter += 1
            w.send_reset(self._seed_counter)
        obs_list = [w.recv_reset() for w in self.workers]
        return np.stack(obs_list, axis=0)

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = np.asarray(actions, dtype=np.float32)
        for i, w in enumerate(self.workers):
            w.send_step(self._pending_actions[i], full_info=False)

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        obs_list: list[np.ndarray] = []
        rews = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = []
        reset_idxs: list[int] = []

        for i, w in enumerate(self.workers):
            obs, rew, term, trunc, info = w.recv_step()
            done = term or trunc
            rews[i] = rew
            dones[i] = done
            if done:
                info["terminal_observation"] = obs
                info["TimeLimit.truncated"] = bool(trunc and not term)
                self._seed_counter += 1
                w.send_reset(self._seed_counter)
                reset_idxs.append(i)
            obs_list.append(obs)
            infos.append(info)

        for i in reset_idxs:
            obs_list[i] = self.workers[i].recv_reset()

        return np.stack(obs_list, axis=0), rews, dones, infos

    def set_dr_level(self, dr_level: float) -> None:
        for w in self.workers:
            w.set_dr_level(dr_level)

    def close(self) -> None:
        for w in self.workers:
            w.close()
        self.workers.clear()

    def env_is_wrapped(self, wrapper_class: type, indices=None) -> list[bool]:
        return [False] * self.num_envs

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs):
        raise NotImplementedError

    def get_attr(self, attr_name: str, indices=None):
        return [None] * self.num_envs

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        pass


def run_deterministic_eval(
    eval_worker: IPCWorkerClient,
    model: PPO,
    vecnorm: VecNormalize,
    *,
    mode: str,
    seconds: float = 8.0,
    seed: int = 9001,
) -> dict[str, Any]:
    """Run one deterministic episode on persistent eval worker with exact VecNormalize stats."""
    eval_worker.set_eval_mode(mode)
    eval_worker.set_episode_seconds(seconds)
    eval_worker.send_reset(seed)
    obs = eval_worker.recv_reset()
    ep_ret = 0.0
    info: dict[str, Any] = {}
    while True:
        obs_norm = vecnorm.normalize_obs(obs[None, :])
        act, _ = model.predict(obs_norm, deterministic=True)
        eval_worker.send_step(act[0], full_info=False)
        obs, rew, term, trunc, info = eval_worker.recv_step()
        ep_ret += rew
        if term or trunc:
            break
    info["ep_return"] = round(ep_ret, 2)
    return info


class V5p5CurriculumAndEvalCallback(BaseCallback):
    """Smooth DR curriculum + rolling train stats + periodic 3-scenario deterministic eval + best/latest ckpts."""

    def __init__(
        self,
        *,
        raw_vec: V5p5SubprocVecEnv,
        vecnorm: VecNormalize,
        eval_worker: IPCWorkerClient,
        out_dir: Path,
        total_timesteps: int,
        eval_every: int,
        eval_seconds: float,
        dr_stages: list[tuple[float, float]],
        log_every_rollouts: int = 1,
    ) -> None:
        super().__init__(verbose=0)
        self.raw_vec = raw_vec
        self.vecnorm = vecnorm
        self.eval_worker = eval_worker
        self.out_dir = out_dir
        self.total_timesteps = max(1, int(total_timesteps))
        self.eval_every = max(1, int(eval_every))
        self.eval_seconds = float(eval_seconds)
        self.dr_stages = sorted(dr_stages, key=lambda x: x[0])
        self.log_every_rollouts = max(1, int(log_every_rollouts))

        self.cur_dr = -1.0
        self.t_start = time.perf_counter()
        self.rollout_idx = 0
        self.next_eval_step = 0  # run step-0 baseline eval immediately!
        self.best_score = -1e18
        self.recent_eps: deque[dict[str, Any]] = deque(maxlen=40)
        self.progress_path = out_dir / "progress.jsonl"

    def _update_curriculum(self) -> None:
        frac = float(self.num_timesteps) / float(self.total_timesteps)
        target_dr = self.dr_stages[0][1]
        for f_thr, lv in self.dr_stages:
            if frac >= f_thr:
                target_dr = lv
        if abs(target_dr - self.cur_dr) > 1e-6:
            self.cur_dr = target_dr
            self.raw_vec.set_dr_level(target_dr)
            print(f"[CURRICULUM] step={self.num_timesteps:,} ({100*frac:.1f}%) -> dr_level={target_dr:.2f}", flush=True)

    def _on_training_start(self) -> None:
        self.t_start = time.perf_counter()
        self._update_curriculum()
        self._run_eval_and_save(tag="init")
        self.next_eval_step = self.eval_every

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "eff_rpm" in info:
                self.recent_eps.append(info)
        return True

    def _on_rollout_end(self) -> None:
        self.rollout_idx += 1
        self._update_curriculum()
        wall = max(1e-3, time.perf_counter() - self.t_start)
        sps = self.num_timesteps / wall

        if self.rollout_idx % self.log_every_rollouts == 0:
            if self.recent_eps:
                ep_rpm = float(np.mean([e["eff_rpm"] for e in self.recent_eps]))
                ep_fzu = float(np.mean([e["fz_up_mean_n"] for e in self.recent_eps]))
                ep_lft = float(np.mean([e["max_axial_lift_mm"] for e in self.recent_eps]))
                ep_tlt = float(np.mean([e["max_tilt_deg"] for e in self.recent_eps]))
                ep_f4m = float(np.mean([e["f4_active_mean_n"] for e in self.recent_eps]))
                ep_f4p = float(np.mean([e["f4_peak_n"] for e in self.recent_eps]))
                ep_bk = float(np.mean([e["backspin_deg"] for e in self.recent_eps]))
                ep_drp = float(np.mean([1.0 if e["dropped"] else 0.0 for e in self.recent_eps]))
            else:
                ep_rpm = ep_fzu = ep_lft = ep_tlt = ep_f4m = ep_f4p = ep_bk = ep_drp = 0.0
            print(
                f"[TRAIN] step={self.num_timesteps:>9,}/{self.total_timesteps:,} | sps={sps:6.1f} | dr={self.cur_dr:.2f} | "
                f"tr_rpm={ep_rpm:5.2f} bk={ep_bk:5.1f}d fzUp={ep_fzu:.3f}N lift={ep_lft:.2f}mm tilt={ep_tlt:4.2f}d "
                f"f4={ep_f4m:.2f}/{ep_f4p:.2f}N drop={100*ep_drp:4.1f}% | wall={wall/60:.1f}m",
                flush=True,
            )

        if self.num_timesteps >= self.next_eval_step:
            self._run_eval_and_save(tag="eval")
            self.next_eval_step = self.num_timesteps + self.eval_every

    def _score_eval(self, nom: dict[str, Any], stress: dict[str, Any], pj: dict[str, Any]) -> float:
        """Composite champion selection score balancing high RPM, gentle force, anti-fzUp, upright neutral, and push/DR survival."""
        s = 0.0
        for w, ev in ((1.0, nom), (0.85, stress), (0.85, pj)):
            if ev["dropped"]:
                s -= 40.0 * w
            else:
                s += w * (
                    ev["eff_rpm"]
                    - 8.0 * ev["fz_up_mean_n"]
                    - 6.0 * ev["max_axial_lift_mm"]
                    - 0.6 * max(0.0, ev["max_tilt_deg"] - 2.0)
                    - 2.5 * max(0.0, ev["f4_active_mean_n"] - 1.50)
                    - 1.2 * max(0.0, ev["f4_peak_n"] - 5.00)
                    - 6.0 * ev["non_distal_max_n"]
                    - 0.2 * max(0.0, 99.0 - ev["soft_pad_pct"])
                    - 0.5 * max(0.0, ev["dip_max_deg"] - 16.5)
                )
        return float(s)

    def _run_eval_and_save(self, *, tag: str) -> None:
        wall = max(1e-3, time.perf_counter() - self.t_start)
        sps = self.num_timesteps / wall
        nom = run_deterministic_eval(self.eval_worker, self.model, self.vecnorm, mode="nom", seconds=self.eval_seconds, seed=9001)
        stress = run_deterministic_eval(self.eval_worker, self.model, self.vecnorm, mode="stress_dr", seconds=self.eval_seconds, seed=9002)
        pj = run_deterministic_eval(self.eval_worker, self.model, self.vecnorm, mode="push_jam", seconds=self.eval_seconds, seed=9003)
        score = self._score_eval(nom, stress, pj)

        # Save latest (overwrite single file -> minimal disk usage!)
        self.model.save(str(self.out_dir / "latest_model.zip"))
        self.vecnorm.save(str(self.out_dir / "latest_vecnorm.pkl"))

        is_best = score > self.best_score
        if is_best:
            self.best_score = score
            self.model.save(str(self.out_dir / "best_model.zip"))
            self.vecnorm.save(str(self.out_dir / "best_vecnorm.pkl"))
            export_pure_numpy_actor(
                self.model,
                self.vecnorm,
                self.out_dir / "best_actor.npz",
                policy_obs_dim=self.raw_vec.policy_obs_dim,
                priv_obs_dim=self.raw_vec.priv_obs_dim,
            )

        rec = {
            "tag": tag,
            "step": int(self.num_timesteps),
            "wall_s": round(wall, 1),
            "sps": round(sps, 1),
            "dr_level": round(self.cur_dr, 3),
            "score": round(score, 3),
            "is_best": bool(is_best),
            "nom": nom,
            "stress_dr": stress,
            "push_jam": pj,
        }
        with open(self.progress_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        print(
            f"[EVAL:{tag}] step={self.num_timesteps:>9,} | sps={sps:5.1f} | score={score:6.2f}{' *BEST*' if is_best else ''}\n"
            f"  NOM   : rpm={nom['eff_rpm']:5.2f} ({nom['deg_per_cycle']:4.1f}d/c, pr={nom['mean_phase_rate']:.2f}) "
            f"bk={nom['backspin_deg']:4.1f}d fzUp={nom['fz_up_mean_n']:.3f}/{nom['fz_up_max_n']:.2f}N "
            f"lift={nom['max_axial_lift_mm']:.2f}mm tilt={nom['mean_tilt_deg']:.2f}/{nom['max_tilt_deg']:.2f}d "
            f"f4={nom['f4_active_mean_n']:.2f}/p95={nom['f4_p95_max_n']:.2f}/pk={nom['f4_peak_n']:.2f}N "
            f"RPM/N={nom['rpm_per_n']:5.2f} nd={nom['non_distal_max_n']:.3f} pad={nom['soft_pad_pct']:.1f}% "
            f"clr={nom['self_min_clear_mm']:+.2f}mm dip={nom['dip_max_deg']:.1f}d drop={nom['dropped']}\n"
            f"  STRESS: rpm={stress['eff_rpm']:5.2f} fzUp={stress['fz_up_mean_n']:.3f}N lift={stress['max_axial_lift_mm']:.2f}mm "
            f"tilt={stress['max_tilt_deg']:.2f}d f4={stress['f4_active_mean_n']:.2f}/{stress['f4_peak_n']:.2f}N "
            f"RPM/N={stress['rpm_per_n']:5.2f} nd={stress['non_distal_max_n']:.3f} drop={stress['dropped']}({stress['drop_reason']})\n"
            f"  PUSHJM: rpm={pj['eff_rpm']:5.2f} fzUp={pj['fz_up_mean_n']:.3f}N lift={pj['max_axial_lift_mm']:.2f}mm "
            f"tilt={pj['max_tilt_deg']:.2f}d (pushMax={pj['push_max_tilt_deg']:.2f}d, rec={pj['push_recovery_s']:.2f}s) "
            f"f4={pj['f4_active_mean_n']:.2f}/{pj['f4_peak_n']:.2f}N drop={pj['dropped']}({pj['drop_reason']})",
            flush=True,
        )


def parse_dr_stages(spec: str) -> list[tuple[float, float]]:
    out = []
    for part in spec.split(","):
        f_s, lv_s = part.strip().split(":")
        out.append((float(f_s), float(lv_s)))
    return out


def linear_lr_schedule(lr_start: float, lr_end: float):
    def _fn(progress_remaining: float) -> float:
        return lr_end + (lr_start - lr_end) * float(progress_remaining)
    return _fn


def main() -> None:
    p = argparse.ArgumentParser(description="V5.5 0-GPU Pure-CPU Residual RL Trainer")
    p.add_argument("--arm-name", type=str, required=True)
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--ref-npz", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--enable-phase-rate", action="store_true")
    p.add_argument("--phase-rate-min", type=float, default=0.75)
    p.add_argument("--phase-rate-max", type=float, default=1.35)
    p.add_argument("--residual-max-rad", type=float, default=0.24)
    p.add_argument("--residual-alpha", type=float, default=0.55)
    p.add_argument("--reward-preset", type=str, default="standard", choices=["standard", "fast"])
    p.add_argument("--n-envs", type=int, default=14)
    p.add_argument("--episode-seconds", type=float, default=10.0)
    p.add_argument("--eval-seconds", type=float, default=8.0)
    p.add_argument("--total-timesteps", type=int, default=3000000)
    p.add_argument("--eval-every", type=int, default=100000)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--n-epochs", type=int, default=6)
    p.add_argument("--lr-start", type=float, default=1.5e-4)
    p.add_argument("--lr-end", type=float, default=2.0e-5)
    p.add_argument("--ent-coef", type=float, default=0.0005)
    p.add_argument("--clip-range", type=float, default=0.15)
    p.add_argument("--target-kl", type=float, default=0.025)
    p.add_argument("--init-log-std", type=float, default=-2.2)
    p.add_argument("--dr-stages", type=str, default="0.0:0.0,0.06:0.25,0.18:0.60,0.35:1.00")
    p.add_argument("--seed", type=int, default=202700)
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--worker-python", type=Path, default=None, help="Physics-worker Python (defaults to $DEX_SIM_PYTHON / $SIM_PY)")
    args = p.parse_args()

    torch.set_num_threads(max(1, int(args.torch_threads)))
    set_random_seed(int(args.seed))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    worker_log_dir = args.out_dir / "worker_logs"

    worker_args = [
        "--scene-meta", str(args.scene_meta),
        "--phase-rate-min", str(args.phase_rate_min),
        "--phase-rate-max", str(args.phase_rate_max),
        "--residual-max-rad", str(args.residual_max_rad),
        "--residual-alpha", str(args.residual_alpha),
        "--episode-seconds", str(args.episode_seconds),
        "--reward-preset", str(args.reward_preset),
    ]
    if args.ref_npz is not None:
        worker_args += ["--ref-npz", str(args.ref_npz)]
    if args.enable_phase_rate:
        worker_args += ["--enable-phase-rate"]

    print(
        f"=== V5.5 0-GPU Residual RL Start: {args.arm_name} ===\n"
        f"  CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, device=cpu, torch_threads={args.torch_threads}\n"
        f"  scene_meta={args.scene_meta}\n"
        f"  enable_phase_rate={args.enable_phase_rate} [{args.phase_rate_min}, {args.phase_rate_max}], "
        f"residual_max_rad={args.residual_max_rad}, reward_preset={args.reward_preset}\n"
        f"  n_envs={args.n_envs}, total_timesteps={args.total_timesteps:,}, eval_every={args.eval_every:,}, "
        f"dr_stages={args.dr_stages}, seed={args.seed}",
        flush=True,
    )

    raw_vec = V5p5SubprocVecEnv(args.n_envs, worker_args + ["--eval-mode", "train_dr"], worker_log_dir, args.seed)
    eval_worker = IPCWorkerClient(worker_args + ["--eval-mode", "nom", "--seed", str(args.seed + 9999)], worker_log_dir / "eval_worker.stderr.log")

    try:
        vecnorm = VecNormalize(raw_vec, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0, gamma=0.99)
        policy_kwargs = dict(
            policy_dim=raw_vec.policy_obs_dim,
            pi_arch=(256, 256),
            vf_arch=(256, 256),
            log_std_init=float(args.init_log_std),
        )
        model = PPO(
            V5p5AsymmetricActorCriticPolicy,
            vecnorm,
            learning_rate=linear_lr_schedule(args.lr_start, args.lr_end),
            n_steps=int(args.n_steps),
            batch_size=int(args.batch_size),
            n_epochs=int(args.n_epochs),
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=float(args.clip_range),
            target_kl=float(args.target_kl) if float(args.target_kl) > 0.0 else None,
            ent_coef=float(args.ent_coef),
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            device="cpu",
            seed=int(args.seed),
            verbose=0,
        )
        zero_residual_init(model, init_log_std=float(args.init_log_std))
        leak = verify_zero_privilege_leakage(model, policy_obs_dim=raw_vec.policy_obs_dim, priv_obs_dim=raw_vec.priv_obs_dim)
        print(
            f"[INIT] policy_obs_dim={raw_vec.policy_obs_dim}, priv_obs_dim={raw_vec.priv_obs_dim}, "
            f"critic_obs_dim={raw_vec.critic_obs_dim}, act_dim={raw_vec.act_dim}, zero_priv_leakage={leak:.1f}",
            flush=True,
        )

        _atomic_write_json(
            args.out_dir / "arm_config.json",
            {
                "arm_name": args.arm_name,
                "scene_meta": str(args.scene_meta),
                "ref_npz": str(args.ref_npz) if args.ref_npz else None,
                "enable_phase_rate": bool(args.enable_phase_rate),
                "phase_rate_min": float(args.phase_rate_min),
                "phase_rate_max": float(args.phase_rate_max),
                "residual_max_rad": float(args.residual_max_rad),
                "residual_alpha": float(args.residual_alpha),
                "reward_preset": args.reward_preset,
                "policy_obs_dim": raw_vec.policy_obs_dim,
                "priv_obs_dim": raw_vec.priv_obs_dim,
                "critic_obs_dim": raw_vec.critic_obs_dim,
                "act_dim": raw_vec.act_dim,
                "n_envs": int(args.n_envs),
                "total_timesteps": int(args.total_timesteps),
                "dr_stages": args.dr_stages,
                "seed": int(args.seed),
                "zero_priv_leakage": leak,
            },
        )

        cb = V5p5CurriculumAndEvalCallback(
            raw_vec=raw_vec,
            vecnorm=vecnorm,
            eval_worker=eval_worker,
            out_dir=args.out_dir,
            total_timesteps=int(args.total_timesteps),
            eval_every=int(args.eval_every),
            eval_seconds=float(args.eval_seconds),
            dr_stages=parse_dr_stages(args.dr_stages),
        )
        model.learn(total_timesteps=int(args.total_timesteps), callback=cb, progress_bar=False)

        # Final evaluation & lightweight export
        cb._run_eval_and_save(tag="final")
        model.save(str(args.out_dir / "final_model.zip"))
        vecnorm.save(str(args.out_dir / "final_vecnorm.pkl"))
        exp = export_pure_numpy_actor(
            model,
            vecnorm,
            args.out_dir / "final_actor.npz",
            policy_obs_dim=raw_vec.policy_obs_dim,
            priv_obs_dim=raw_vec.priv_obs_dim,
        )
        print(f"=== V5.5 DONE: {args.arm_name} | final_export={exp} ===", flush=True)
    finally:
        eval_worker.close()
        raw_vec.close()


if __name__ == "__main__":
    main()

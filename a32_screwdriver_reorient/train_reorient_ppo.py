"""Asymmetric Actor-Critic PPO training, smoke verification, and atomic dual-hand bundle export for Demo 1.

Reuses `a32_knob_sim2real.{hand_v12,sdk_v2}` (including `update_dual_hand_bundle` under `fcntl.flock` + `os.replace`
preserving the opposite side's `source_run` and blocking chiral left->right CW mirror fabrication) with zero
`robot_sim` dependency.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import VecEnv, VecNormalize

from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT, load_hand_from_scene_meta
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_INTERFACE_RELEASE,
    A3_SDK_VERSION,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    update_dual_hand_bundle,
)
from a32_screwdriver_reorient.env_reorient import (
    ACT_DIM,
    CRITIC_OBS_DIM,
    POLICY_OBS_DIM,
    PRIV_OBS_DIM,
)
from a32_screwdriver_reorient.rl_worker_reorient import IPC_MAGIC


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = DEFAULT_DATA_ROOT
WORKER_PY = DATA_ROOT / "platform-migration" / "env-ae4adf9-mjcf" / "bin" / "python"
DEFAULT_SCENE_META = DATA_ROOT / "platform-migration" / "a32-screwdriver-reorient" / "scene_left" / "scene_meta.json"


class ReorientAsymmetricMlpExtractor(nn.Module):
    """Dual-branch MLP extractor where Actor strictly slices `features[:, :POLICY_OBS_DIM]` and Critic sees full `196D`."""

    def __init__(
        self,
        feature_dim: int,
        *,
        policy_dim: int = POLICY_OBS_DIM,
        pi_arch: tuple[int, ...] = (256, 256),
        vf_arch: tuple[int, ...] = (256, 256),
    ):
        super().__init__()
        if feature_dim != CRITIC_OBS_DIM:
            raise ValueError(f"Expected feature_dim={CRITIC_OBS_DIM}, got {feature_dim}")
        self.policy_dim = int(policy_dim)
        self.critic_dim = int(feature_dim)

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
        # HARD SLICE: impossible for any privileged channel (>= POLICY_OBS_DIM) to enter the Actor.
        return self.policy_net(features[:, : self.policy_dim])

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)


class ReorientAsymmetricActorCriticPolicy(ActorCriticPolicy):
    """SB3 ActorCriticPolicy with strict pure-proprioception Actor (148D) and privileged Critic (196D)."""

    def __init__(self, *args: Any, policy_dim: int = POLICY_OBS_DIM, **kwargs: Any):
        self._policy_dim = int(policy_dim)
        self._pi_arch = tuple(kwargs.pop("pi_arch", (256, 256)))
        self._vf_arch = tuple(kwargs.pop("vf_arch", (256, 256)))
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = ReorientAsymmetricMlpExtractor(
            self.features_dim,
            policy_dim=self._policy_dim,
            pi_arch=self._pi_arch,
            vf_arch=self._vf_arch,
        )


def verify_zero_privilege_leakage(model) -> float:
    """Verify randomizing all 48 privileged channels causes EXACTLY 0.0 change in Actor action output."""
    rng = np.random.default_rng(12345)
    prop = rng.normal(0.0, 1.0, size=(16, POLICY_OBS_DIM)).astype(np.float32)
    priv_a = np.zeros((16, PRIV_OBS_DIM), dtype=np.float32)
    priv_b = rng.normal(0.0, 50.0, size=(16, PRIV_OBS_DIM)).astype(np.float32)
    obs_a = np.concatenate([prop, priv_a], axis=1)
    obs_b = np.concatenate([prop, priv_b], axis=1)
    with torch.no_grad():
        t_a = torch.as_tensor(obs_a, device=model.device)
        t_b = torch.as_tensor(obs_b, device=model.device)
        act_a = model.policy._predict(t_a, deterministic=True).cpu().numpy()
        act_b = model.policy._predict(t_b, deterministic=True).cpu().numpy()
    max_diff = float(np.max(np.abs(act_a - act_b)))
    if max_diff != 0.0:
        raise RuntimeError(f"PRIVILEGE LEAKAGE DETECTED! Actor diff={max_diff} when privileged obs changed!")
    return max_diff


class PureNumpyReorientActor:
    """Zero-PyTorch pure-NumPy 148D -> 20D deployment Actor matching `ReorientAsymmetricActorCriticPolicy`."""

    def __init__(self, weights_npz: Path | str):
        with np.load(weights_npz, allow_pickle=False) as z:
            self.policy_obs_dim = int(z["policy_obs_dim"])
            self.act_dim = int(z["act_dim"])
            self.obs_mean = z["obs_mean"].astype(np.float32)
            self.obs_inv_std = (1.0 / np.sqrt(z["obs_var"].astype(np.float32) + float(z["obs_eps"]))).astype(np.float32)
            self.clip_obs = float(z["clip_obs"])
            self.w0, self.b0 = z["w0"].astype(np.float32), z["b0"].astype(np.float32)
            self.ln0_w, self.ln0_b, self.ln0_eps = z["ln0_w"].astype(np.float32), z["ln0_b"].astype(np.float32), float(z["ln0_eps"])
            self.w1, self.b1 = z["w1"].astype(np.float32), z["b1"].astype(np.float32)
            self.ln1_w, self.ln1_b, self.ln1_eps = z["ln1_w"].astype(np.float32), z["ln1_b"].astype(np.float32), float(z["ln1_eps"])
            self.w_out, self.b_out = z["w_out"].astype(np.float32), z["b_out"].astype(np.float32)

    @staticmethod
    def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
        mu = float(np.mean(x))
        var = float(np.mean((x - mu) ** 2))
        return ((x - mu) / np.sqrt(var + eps)) * w + b

    def __call__(self, proprio_obs: np.ndarray) -> np.ndarray:
        x = np.asarray(proprio_obs, dtype=np.float32).reshape(self.policy_obs_dim)
        x = np.clip((x - self.obs_mean) * self.obs_inv_std, -self.clip_obs, self.clip_obs)
        h0 = np.tanh(self._layernorm(self.w0 @ x + self.b0, self.ln0_w, self.ln0_b, self.ln0_eps))
        h1 = np.tanh(self._layernorm(self.w1 @ h0 + self.b1, self.ln1_w, self.ln1_b, self.ln1_eps))
        return np.clip(self.w_out @ h1 + self.b_out, -1.0, 1.0)


def export_reorient_deploy_actor(model, vecnorm: VecNormalize, out_dir: Path) -> dict[str, Any]:
    """Export standalone pure-NumPy 148D -> 20D Actor bundle with 0.0 privilege leakage and PyTorch parity check."""
    out_dir.mkdir(parents=True, exist_ok=True)
    leak = verify_zero_privilege_leakage(model)

    policy: ReorientAsymmetricActorCriticPolicy = model.policy
    obs_mean = np.asarray(vecnorm.obs_rms.mean[:POLICY_OBS_DIM], dtype=np.float32)
    obs_var = np.asarray(vecnorm.obs_rms.var[:POLICY_OBS_DIM], dtype=np.float32)
    eps = float(vecnorm.epsilon)
    clip_obs = float(vecnorm.clip_obs)

    seq = list(policy.mlp_extractor.policy_net)
    assert isinstance(seq[0], nn.Linear) and isinstance(seq[1], nn.LayerNorm)
    assert isinstance(seq[3], nn.Linear) and isinstance(seq[4], nn.LayerNorm)
    act_lin = policy.action_net
    assert isinstance(act_lin, nn.Linear)

    weights = {
        "policy_obs_dim": np.array(POLICY_OBS_DIM, dtype=np.int32),
        "act_dim": np.array(ACT_DIM, dtype=np.int32),
        "obs_mean": obs_mean,
        "obs_var": obs_var,
        "obs_eps": np.array(eps, dtype=np.float32),
        "clip_obs": np.array(clip_obs, dtype=np.float32),
        "w0": seq[0].weight.detach().cpu().numpy().astype(np.float32),
        "b0": seq[0].bias.detach().cpu().numpy().astype(np.float32),
        "ln0_w": seq[1].weight.detach().cpu().numpy().astype(np.float32),
        "ln0_b": seq[1].bias.detach().cpu().numpy().astype(np.float32),
        "ln0_eps": np.array(float(seq[1].eps), dtype=np.float32),
        "w1": seq[3].weight.detach().cpu().numpy().astype(np.float32),
        "b1": seq[3].bias.detach().cpu().numpy().astype(np.float32),
        "ln1_w": seq[4].weight.detach().cpu().numpy().astype(np.float32),
        "ln1_b": seq[4].bias.detach().cpu().numpy().astype(np.float32),
        "ln1_eps": np.array(float(seq[4].eps), dtype=np.float32),
        "w_out": act_lin.weight.detach().cpu().numpy().astype(np.float32),
        "b_out": act_lin.bias.detach().cpu().numpy().astype(np.float32),
    }
    npz_path = out_dir / "actor_policy_weights.npz"
    np.savez(npz_path, **weights)

    np_actor = PureNumpyReorientActor(npz_path)
    rng = np.random.default_rng(77)
    test_prop = rng.normal(0.0, 1.0, size=(16, POLICY_OBS_DIM)).astype(np.float32)
    test_full = np.concatenate([test_prop, np.zeros((16, PRIV_OBS_DIM), dtype=np.float32)], axis=1)
    norm_full = vecnorm.normalize_obs(test_full)
    with torch.no_grad():
        t_in = torch.as_tensor(norm_full, device=model.device)
        pt_out = np.clip(model.policy._predict(t_in, deterministic=True).cpu().numpy(), -1.0, 1.0)
    np_out = np.stack([np_actor(test_prop[i]) for i in range(16)], axis=0)
    max_parity_err = float(np.max(np.abs(pt_out - np_out)))
    if max_parity_err > 1e-4:
        raise RuntimeError(f"Pure-NumPy Actor parity mismatch: {max_parity_err}")

    info = {
        "npz_path": str(npz_path),
        "npz_bytes": int(npz_path.stat().st_size),
        "policy_obs_dim": POLICY_OBS_DIM,
        "act_dim": ACT_DIM,
        "zero_priv_leakage_diff": leak,
        "numpy_vs_pytorch_max_err": max_parity_err,
    }
    (out_dir / "export_manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def write_reorient_deploy_config(scene_meta: dict[str, Any], out_dir: Path, *, stage_mode: str = "full") -> Path:
    """Write `SDK 2.0.0` deployment config with dual-hand chirality metadata and right-hand linkage note."""
    hand = load_hand_from_scene_meta(scene_meta)
    urdf_lo = hand.limits[:, 0].astype(np.float64)
    urdf_hi = hand.limits[:, 1].astype(np.float64)
    sdk_lo = np.maximum(urdf_lo, SDK2_SAFE_LOWER_RAD_20)
    sdk_hi = np.minimum(urdf_hi, SDK2_SAFE_UPPER_RAD_20)
    hand_side = str(scene_meta.get("hand_side", "left"))
    cfg: dict[str, Any] = {
        "task": "demo1_ph2_screwdriver_inhand_reorient",
        "hand_model": str(scene_meta.get("hand_model", A3_HAND_MODEL_V12)),
        "hand_side": hand_side,
        "sdk_version": A3_SDK_VERSION,
        "sdk_interface_release": A3_SDK_INTERFACE_RELEASE,
        "screw_direction": str(scene_meta.get("handoff_target_screw_direction", "cw_tighten")),
        "stage_mode": stage_mode,
        "control_hz": 50.0,
        "policy_obs_dim": POLICY_OBS_DIM,
        "act_dim": ACT_DIM,
        "open_clear_q_rad": scene_meta["open_clear_q_rad"],
        "stage1_q_rad": scene_meta["stage1_q_rad"],
        "stage2_q_rad": scene_meta["stage2_q_rad"],
        "urdf_lower_20": urdf_lo.tolist(),
        "urdf_upper_20": urdf_hi.tolist(),
        "sdk2_lower_20": sdk_lo.tolist(),
        "sdk2_upper_20": sdk_hi.tolist(),
        "handoff_thresholds": scene_meta["handoff_thresholds"],
    }
    if hand_side == "right":
        cfg["right_hand_linkage_note"] = RIGHT_HAND_SDK2_LINKAGE_NOTE
    p = out_dir / "deploy_config.json"
    p.write_text(json.dumps(cfg, indent=2) + "\n")
    return p


def create_code_snapshot(out_dir: Path, repo_root: Path = REPO_ROOT) -> Path:
    """Create a self-contained immutable source snapshot of Demo 1 + shared hand/SDK modules inside `out_dir`."""
    snap_dir = out_dir / "code_snapshot"
    if snap_dir.exists():
        shutil.rmtree(snap_dir)
    for rel in (
        "a32_screwdriver_reorient",
        "a32_knob_sim2real/__init__.py",
        "a32_knob_sim2real/hand_v12.py",
        "a32_knob_sim2real/sdk_v2.py",
    ):
        src = repo_root / rel
        dst = snap_dir / rel
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    return snap_dir


def _worker_env(pythonpath_root: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["DATA_ROOT"] = str(DATA_ROOT)
    env["PYTHONPATH"] = str((pythonpath_root or REPO_ROOT).resolve())
    env["WARP_CACHE_PATH"] = str(DATA_ROOT / "platform-migration" / "warp-cache")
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
            raise EOFError("Reorient worker stdout closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class BinaryReorientClient:
    """Zero-overhead binary-IPC client for `a32_screwdriver_reorient.rl_worker_reorient`."""

    def __init__(
        self,
        scene_meta: Path,
        *,
        stage_mode: str = "full",
        episode_seconds: float = 12.0,
        dr_level: float = 0.0,
        pythonpath_root: Path | None = None,
        wait_ready: bool = True,
    ):
        self.pythonpath_root = (pythonpath_root or REPO_ROOT).resolve()
        cmd = [
            str(WORKER_PY),
            "-u",
            "-m",
            "a32_screwdriver_reorient.rl_worker_reorient",
            "--scene-meta", str(scene_meta),
            "--stage-mode", str(stage_mode),
            "--episode-seconds", str(episode_seconds),
            "--dr-level", str(dr_level),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=_worker_env(self.pythonpath_root),
        )
        self._ready = False
        if wait_ready:
            self.wait_ready()

    def _stderr_snippet(self) -> str:
        if self.proc.stderr is None or self.proc.stderr.closed:
            return ""
        try:
            if self.proc.poll() is not None:
                return self.proc.stderr.read().decode("utf-8", errors="replace")[-2000:]
        except Exception:
            pass
        return ""

    def wait_ready(self) -> None:
        if self._ready:
            return
        assert self.proc.stdout is not None
        try:
            magic, obs_dim, act_dim = struct.unpack("<BII", _read_exact(self.proc.stdout, 9))
        except Exception as exc:
            self.proc.wait(timeout=2.0)
            raise RuntimeError(f"Reorient worker failed during startup: {exc}\n--- worker stderr ---\n{self._stderr_snippet()}") from exc
        if magic != IPC_MAGIC or obs_dim != CRITIC_OBS_DIM or act_dim != ACT_DIM:
            raise RuntimeError(f"Worker handshake mismatch: magic={magic:#x}, obs={obs_dim}, act={act_dim}")
        self._ready = True

    def set_dr_level(self, dr_level: float) -> None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(b"D" + struct.pack("<f", float(dr_level)))
        self.proc.stdin.flush()
        if _read_exact(self.proc.stdout, 1) != b"\x01":
            raise RuntimeError("Unexpected DR ack")

    def query_contract(self) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(b"Q")
        self.proc.stdin.flush()
        (n,) = struct.unpack("<I", _read_exact(self.proc.stdout, 4))
        return json.loads(_read_exact(self.proc.stdout, n).decode("utf-8"))

    def send_reset(self, seed: int | None = None) -> None:
        assert self.proc.stdin is not None
        seed_i = -1 if seed is None else int(seed)
        self.proc.stdin.write(b"R" + struct.pack("<i", seed_i))
        self.proc.stdin.flush()

    def recv_reset(self) -> np.ndarray:
        assert self.proc.stdout is not None
        return np.frombuffer(_read_exact(self.proc.stdout, CRITIC_OBS_DIM * 4), dtype=np.float32).copy()

    def send_step(self, action: np.ndarray, *, full_info: bool = False) -> None:
        assert self.proc.stdin is not None
        act32 = np.asarray(action, dtype=np.float32).reshape(ACT_DIM)
        self.proc.stdin.write((b"E" if full_info else b"S") + act32.tobytes())
        self.proc.stdin.flush()

    def recv_step(self) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.proc.stdout is not None
        obs = np.frombuffer(_read_exact(self.proc.stdout, CRITIC_OBS_DIM * 4), dtype=np.float32).copy()
        rew, term, trunc, info_len = struct.unpack("<fBBI", _read_exact(self.proc.stdout, 10))
        info = json.loads(_read_exact(self.proc.stdout, info_len).decode("utf-8")) if info_len > 0 else {}
        return obs, float(rew), bool(term), bool(trunc), info

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                try:
                    assert self.proc.stdin is not None
                    self.proc.stdin.write(b"C")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=3.0)
                except Exception:
                    self.proc.kill()
                    self.proc.wait()
        finally:
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except Exception:
                        pass


class NewtonReorientVecEnv(VecEnv):
    """Vectorized binary-IPC Newton 1.9 / SolverMuJoCo environment for SB3 PPO."""

    def __init__(
        self,
        num_envs: int,
        scene_meta: Path,
        *,
        seed: int = 42,
        stage_mode: str = "full",
        episode_seconds: float = 12.0,
        dr_level: float = 0.0,
        pythonpath_root: Path | None = None,
    ):
        obs_space = gym.spaces.Box(-20.0, 20.0, shape=(CRITIC_OBS_DIM,), dtype=np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        super().__init__(num_envs, obs_space, act_space)
        self.dr_level = float(dr_level)
        self._seed = int(seed)
        self.pythonpath_root = (pythonpath_root or REPO_ROOT).resolve()
        self.workers = [
            BinaryReorientClient(
                scene_meta,
                stage_mode=stage_mode,
                episode_seconds=episode_seconds,
                dr_level=dr_level,
                pythonpath_root=self.pythonpath_root,
                wait_ready=False,
            )
            for _ in range(num_envs)
        ]
        for w in self.workers:
            w.wait_ready()
        self._pending_actions: np.ndarray | None = None

    def set_dr_level(self, dr_level: float) -> None:
        self.dr_level = float(dr_level)
        for w in self.workers:
            w.set_dr_level(self.dr_level)

    def reset(self) -> np.ndarray:
        for i, w in enumerate(self.workers):
            w.send_reset(seed=self._seed + 1000 * i)
        self._seed += 17
        return np.stack([w.recv_reset() for w in self.workers], axis=0)

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = actions
        for i, w in enumerate(self.workers):
            w.send_step(actions[i])

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        obs_list, rew_list, done_list, info_list = [], [], [], []
        reset_idx = []
        for i, w in enumerate(self.workers):
            obs, rew, term, trunc, info = w.recv_step()
            done = bool(term or trunc)
            if done:
                info["terminal_observation"] = obs
                info["TimeLimit.truncated"] = bool(trunc and not term)
                reset_idx.append(i)
            obs_list.append(obs)
            rew_list.append(rew)
            done_list.append(done)
            info_list.append(info)
        for i in reset_idx:
            self.workers[i].send_reset(seed=None)
        for i in reset_idx:
            obs_list[i] = self.workers[i].recv_reset()
        return (
            np.stack(obs_list, axis=0),
            np.asarray(rew_list, dtype=np.float32),
            np.asarray(done_list, dtype=bool),
            info_list,
        )

    def close(self) -> None:
        for w in self.workers:
            w.close()

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        raise NotImplementedError

    def get_attr(self, attr_name, indices=None):
        idx = self._get_indices(indices)
        if attr_name == "render_mode":
            return [None for _ in idx]
        return [getattr(self, attr_name, None) for _ in idx]

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError


class ReorientCurriculumCallback(BaseCallback):
    """Ramps CoM/pose/friction DR 0.25 -> 1.00, logs training progress, and checkpoints latest/best."""

    def __init__(
        self,
        *,
        raw_vec: NewtonReorientVecEnv,
        vecnorm: VecNormalize,
        out_dir: Path,
        scene_meta: dict[str, Any],
        stage_mode: str,
        total_timesteps: int,
        save_every_updates: int = 8,
    ):
        super().__init__(verbose=0)
        self.raw_vec = raw_vec
        self.vecnorm = vecnorm
        self.out_dir = out_dir
        self.scene_meta = scene_meta
        self.stage_mode = stage_mode
        self.total_timesteps = int(total_timesteps)
        self.save_every_updates = int(save_every_updates)
        self.updates = 0
        self.best_score = -1e9
        self.start_wall = time.time()
        self.recent_ep: deque[dict[str, Any]] = deque(maxlen=64)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "success" in info and "axis_err_deg" in info:
                self.recent_ep.append(info)
        return True

    def _target_dr(self) -> float:
        p = min(1.0, float(self.num_timesteps) / max(float(self.total_timesteps), 1.0))
        if p <= 0.15:
            return 0.25
        if p <= 0.50:
            return round(0.25 + 0.75 * ((p - 0.15) / 0.35), 3)
        return 1.00

    def _on_rollout_end(self) -> None:
        self.updates += 1
        new_dr = self._target_dr()
        if abs(new_dr - self.raw_vec.dr_level) >= 0.025:
            self.raw_vec.set_dr_level(new_dr)

        if self.updates % self.save_every_updates != 0:
            return

        ep = list(self.recent_ep)
        sr = float(np.mean([e["success"] for e in ep])) if ep else 0.0
        s2 = float(np.mean([e["reached_stage2"] for e in ep])) if ep else 0.0
        p4 = float(np.mean([e["pct_le_4N"] for e in ep])) if ep else 0.0
        min_ax = float(np.mean([e["min_axis_err_deg"] for e in ep])) if ep else 180.0
        elapsed = (time.time() - self.start_wall) / 60.0
        score = 100.0 * sr + 25.0 * s2 + 20.0 * p4 - 0.25 * min_ax
        print(
            f"[upd={self.updates:03d} steps={self.num_timesteps:7d} {elapsed:5.1f}m DR={self.raw_vec.dr_level:.2f}] "
            f"pass={sr*100:5.1f}% stage2={s2*100:5.1f}% <=4N={p4*100:5.1f}% min_axis={min_ax:5.1f}deg score={score:.1f}",
            flush=True,
        )
        self.model.save(str(self.out_dir / "latest_model.zip"))
        self.vecnorm.save(str(self.out_dir / "latest_vecnorm.pkl"))
        if score > self.best_score:
            self.best_score = score
            self.model.save(str(self.out_dir / "best_model.zip"))
            self.vecnorm.save(str(self.out_dir / "best_vecnorm.pkl"))
            deploy_dir = self.out_dir / "deploy_bundle"
            export_reorient_deploy_actor(self.model, self.vecnorm, deploy_dir)
            write_reorient_deploy_config(self.scene_meta, deploy_dir, stage_mode=self.stage_mode)


def _resolve_device(req: str) -> str:
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False!")
    return req


def _flat_policy_params(model) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().ravel() for p in model.policy.parameters()]).astype(np.float64)


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    """Asymmetric Actor-Critic PPO smoke: leakage==0.0 + non-zero grad update + 0.0 reload diff + finite resume + NumPy parity."""
    device = _resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.scene_meta.read_text())
    set_random_seed(args.seed)
    snap_dir = create_code_snapshot(out_dir)

    raw_vec = NewtonReorientVecEnv(
        args.n_envs,
        args.scene_meta,
        seed=args.seed,
        stage_mode=args.stage_mode,
        episode_seconds=args.episode_seconds,
        dr_level=0.5,
        pythonpath_root=snap_dir,
    )
    vecnorm = VecNormalize(raw_vec, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)
    try:
        model = PPO(
            ReorientAsymmetricActorCriticPolicy,
            vecnorm,
            learning_rate=3e-4,
            n_steps=args.n_steps,
            batch_size=min(64, args.n_envs * args.n_steps),
            n_epochs=2,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.004,
            policy_kwargs={"pi_arch": (256, 256), "vf_arch": (256, 256)},
            device=device,
            seed=args.seed,
            verbose=0,
        )
        leak0 = verify_zero_privilege_leakage(model)
        theta_before = _flat_policy_params(model)
        model.learn(total_timesteps=args.n_envs * args.n_steps * 2, progress_bar=False)
        theta_after = _flat_policy_params(model)
        param_delta_l2 = float(np.linalg.norm(theta_after - theta_before))
        if not np.isfinite(theta_after).all() or param_delta_l2 <= 0.0:
            raise RuntimeError(f"Smoke PPO update invalid: finite={bool(np.isfinite(theta_after).all())}, delta_l2={param_delta_l2}")
        leak1 = verify_zero_privilege_leakage(model)

        # Evaluate deterministic actions before save for exact 0.0 reload parity check!
        probe_obs = np.random.default_rng(321).normal(0.0, 1.0, size=(8, CRITIC_OBS_DIM)).astype(np.float32)
        with torch.no_grad():
            act_before_save = model.policy._predict(torch.as_tensor(probe_obs, device=model.device), deterministic=True).cpu().numpy()

        ckpt = out_dir / "smoke_model.zip"
        vn_p = out_dir / "smoke_vecnorm.pkl"
        model.save(str(ckpt))
        vecnorm.save(str(vn_p))

        raw_vec2 = NewtonReorientVecEnv(
            args.n_envs,
            args.scene_meta,
            seed=args.seed + 1,
            stage_mode=args.stage_mode,
            episode_seconds=args.episode_seconds,
            dr_level=1.0,
            pythonpath_root=snap_dir,
        )
        vecnorm2 = VecNormalize.load(str(vn_p), raw_vec2)
        try:
            model2 = PPO.load(str(ckpt), env=vecnorm2, device=device)
            with torch.no_grad():
                act_after_reload = model2.policy._predict(torch.as_tensor(probe_obs, device=model2.device), deterministic=True).cpu().numpy()
            reload_action_max_diff = float(np.max(np.abs(act_after_reload - act_before_save)))
            if reload_action_max_diff != 0.0:
                raise RuntimeError(f"Save/reload action mismatch: {reload_action_max_diff}")

            theta_pre_resume = _flat_policy_params(model2)
            model2.learn(total_timesteps=args.n_envs * args.n_steps, reset_num_timesteps=False, progress_bar=False)
            theta_post_resume = _flat_policy_params(model2)
            resume_delta_l2 = float(np.linalg.norm(theta_post_resume - theta_pre_resume))
            if not np.isfinite(theta_post_resume).all() or resume_delta_l2 <= 0.0:
                raise RuntimeError(f"Smoke resume update invalid: finite={bool(np.isfinite(theta_post_resume).all())}, delta_l2={resume_delta_l2}")
            leak2 = verify_zero_privilege_leakage(model2)
            deploy_dir = out_dir / "smoke_deploy"
            export_info = export_reorient_deploy_actor(model2, vecnorm2, deploy_dir)
            write_reorient_deploy_config(meta, deploy_dir, stage_mode=args.stage_mode)
        finally:
            vecnorm2.close()

        summary = {
            "mode": "smoke",
            "device": device,
            "cuda_device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "hand_side": str(meta["hand_side"]),
            "stage_mode": args.stage_mode,
            "worker_pythonpath": str(raw_vec.pythonpath_root),
            "code_snapshot": str(snap_dir),
            "param_delta_l2": param_delta_l2,
            "reload_action_max_diff": reload_action_max_diff,
            "resume_delta_l2": resume_delta_l2,
            "all_params_finite": True,
            "zero_priv_leakage_before_after_reload": [leak0, leak1, leak2],
            "export": export_info,
            "pass": True,
        }
        (out_dir / "smoke_report.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
        print("DEMO 1 REORIENT ASYMMETRIC PPO SMOKE PASSED!", flush=True)
        return summary
    finally:
        vecnorm.close()


def run_train(args: argparse.Namespace) -> None:
    device = _resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.scene_meta.read_text())
    set_random_seed(args.seed)
    snap_dir = create_code_snapshot(out_dir)

    raw_vec = NewtonReorientVecEnv(
        args.n_envs,
        args.scene_meta,
        seed=args.seed,
        stage_mode=args.stage_mode,
        episode_seconds=args.episode_seconds,
        dr_level=0.25,
        pythonpath_root=snap_dir,
    )
    if args.init_vecnorm is not None:
        vecnorm = VecNormalize.load(str(args.init_vecnorm), raw_vec)
        vecnorm.training = True
        vecnorm.norm_reward = True
    else:
        vecnorm = VecNormalize(raw_vec, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)

    try:
        def lr_schedule(progress_remaining: float) -> float:
            return float(3e-4 * (0.15 + 0.85 * progress_remaining))

        if args.init_model is not None:
            model = PPO.load(str(args.init_model), env=vecnorm, device=device)
            model.learning_rate = lr_schedule
            model.lr_schedule = lr_schedule
        else:
            model = PPO(
                ReorientAsymmetricActorCriticPolicy,
                vecnorm,
                learning_rate=lr_schedule,
                n_steps=args.n_steps,
                batch_size=512,
                n_epochs=5,
                gamma=0.992,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.002,
                vf_coef=0.5,
                max_grad_norm=0.5,
                target_kl=0.03,
                policy_kwargs={"pi_arch": (256, 256), "vf_arch": (256, 256), "log_std_init": -1.2},
                device=device,
                seed=args.seed,
                verbose=0,
            )

        verify_zero_privilege_leakage(model)
        model.set_logger(configure(str(out_dir / "tb"), ["csv"]))
        run_meta = {
            "scene_meta": str(args.scene_meta),
            "scene_sha256": meta["scene_sha256"],
            "hand_model": str(meta["hand_model"]),
            "hand_side": str(meta["hand_side"]),
            "stage_mode": args.stage_mode,
            "episode_seconds": args.episode_seconds,
            "n_envs": args.n_envs,
            "n_steps": args.n_steps,
            "total_timesteps": args.total_timesteps,
            "seed": args.seed,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "device": device,
            "cuda_device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "code_snapshot": str(snap_dir),
            "policy_obs_dim": POLICY_OBS_DIM,
            "critic_obs_dim": CRITIC_OBS_DIM,
            "act_dim": ACT_DIM,
        }
        (out_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n")
        print(f"Starting Demo 1 Asymmetric PPO: {json.dumps(run_meta)}", flush=True)

        cb = ReorientCurriculumCallback(
            raw_vec=raw_vec,
            vecnorm=vecnorm,
            out_dir=out_dir,
            scene_meta=meta,
            stage_mode=args.stage_mode,
            total_timesteps=args.total_timesteps,
            save_every_updates=args.save_every_updates,
        )
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=cb,
            reset_num_timesteps=(not bool(args.resume)),
            progress_bar=False,
        )

        model.save(str(out_dir / "final_model.zip"))
        vecnorm.save(str(out_dir / "final_vecnorm.pkl"))
        if not (out_dir / "deploy_bundle" / "actor_policy_weights.npz").is_file():
            export_reorient_deploy_actor(model, vecnorm, out_dir / "deploy_bundle")
            write_reorient_deploy_config(meta, out_dir / "deploy_bundle", stage_mode=args.stage_mode)

        if args.dual_bundle_root is not None:
            side = str(meta["hand_side"])
            droot = Path(args.dual_bundle_root)
            update_dual_hand_bundle(
                droot,
                side=side,
                bundle_dir=out_dir / "deploy_bundle",
                hand_model=str(meta.get("hand_model", A3_HAND_MODEL_V12)),
                screw_direction=str(meta.get("handoff_target_screw_direction", "cw_tighten")),
                source_run=str(out_dir),
            )
            print(f"Atomically updated dual-hand bundle at {droot / 'dual_hand_manifest.json'}", flush=True)
        print("DEMO 1 TRAINING COMPLETE!", flush=True)
    finally:
        vecnorm.close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Demo 1 PH2 screwdriver reorientation Asymmetric PPO trainer & smoke.")
    p.add_argument("--mode", choices=["smoke", "train"], required=True)
    p.add_argument("--scene-meta", type=Path, default=DEFAULT_SCENE_META)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--stage-mode", choices=["full", "stage2_only"], default="full")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--total-timesteps", type=int, default=1_500_000)
    p.add_argument("--episode-seconds", type=float, default=12.0)
    p.add_argument("--save-every-updates", type=int, default=8)
    p.add_argument("--init-model", type=Path, default=None)
    p.add_argument("--init-vecnorm", type=Path, default=None)
    p.add_argument("--resume", action="store_true", help="Keep timestep counter when continuing from --init-model.")
    p.add_argument("--dual-bundle-root", type=Path, default=None)
    args = p.parse_args(argv)
    if args.mode == "smoke":
        run_smoke(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()

"""Asymmetric Actor-Critic PPO trainer, CPU smoke runner, OOD evaluator & atomic 2x2 bundle exporter for PH2 driving.

Mandated 2x2 matrix:
  - `hand_side`: `left` AND `right` (trained independently, NEVER mirrored for CW tightening!)
  - `obs_modality`: `no_tactile` (152D pure proprioception) AND `with_tactile` (176D = 152D + 24D SDK 2.0.0 6-slot skin proxy)

Key engineering guarantees:
  - Hard Actor observation slice `features[:, :policy_dim]` -> `verify_zero_privilege_leakage == 0.0` mathematically & empirically.
  - Pure-NumPy Actor export verified to `numpy_vs_pytorch_max_err < 1e-6`!
  - Every worker subprocess redirects `stderr` to a persistent file under `<out_dir>/worker_logs/` (NO `subprocess.PIPE` deadlock!).
  - Immutable `code_snapshot/` captured inside every run directory.
  - Atomic single-side & modality-scoped dual-hand (`<dual_bundle_root>/<obs_modality>/{left,right}/`) bundle export via
    `a32_knob_sim2real.sdk_v2.update_dual_hand_bundle` (with `flock` + `os.replace` + chirality guard) + `matrix_2x2_manifest.json`.
"""

from __future__ import annotations

import argparse
from collections import deque
import fcntl
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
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
    VALID_HAND_SIDES,
    update_dual_hand_bundle,
)
from a32_ph2_screwdriver.rl_env_ph2 import (
    ACT_DIM,
    BASE_FREQ_HZ,
    BLEND_STEPS,
    CONTROL_DT,
    PRIV_OBS_DIM,
    RESIDUAL_ALPHA,
    RESIDUAL_GAIN,
    RESIDUAL_MAX_RAD,
    obs_dims_for_modality,
)
from a32_ph2_screwdriver.rl_worker_ph2 import IPC_MAGIC
from a32_ph2_screwdriver.scene_ph2 import OOD_EVAL_BUCKETS, TOOL_DR_RANGES
from a32_ph2_screwdriver.tactile_proxy import (
    OBS_MODALITY_NO_TACTILE,
    TACTILE_CONTRACT_METADATA,
    VALID_OBS_MODALITIES,
    validate_obs_modality,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = DEFAULT_DATA_ROOT
WORKER_PY = DATA_ROOT / "platform-migration" / "env-ae4adf9-mjcf" / "bin" / "python"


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


class PH2AsymmetricMlpExtractor(nn.Module):
    """Dual-branch MLP where Actor strictly slices `features[:, :policy_dim]` and Critic sees full `critic_dim`."""

    def __init__(
        self,
        feature_dim: int,
        *,
        policy_dim: int,
        pi_arch: tuple[int, ...] = (256, 256),
        vf_arch: tuple[int, ...] = (256, 256),
    ):
        super().__init__()
        self.policy_dim = int(policy_dim)
        self.critic_dim = int(feature_dim)
        if self.critic_dim <= self.policy_dim:
            raise ValueError(f"critic_dim={self.critic_dim} must exceed policy_dim={self.policy_dim}")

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
        # HARD SLICE: mathematically impossible for any privileged dim (>= policy_dim) to enter the Actor!
        return self.policy_net(features[:, : self.policy_dim])

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)


class PH2AsymmetricActorCriticPolicy(ActorCriticPolicy):
    """SB3 Asymmetric Actor-Critic policy supporting both `no_tactile` (152D) and `with_tactile` (176D) Actors."""

    def __init__(self, *args: Any, policy_dim: int = 152, **kwargs: Any):
        self._policy_dim = int(policy_dim)
        self._pi_arch = tuple(kwargs.pop("pi_arch", (256, 256)))
        self._vf_arch = tuple(kwargs.pop("vf_arch", (256, 256)))
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = PH2AsymmetricMlpExtractor(
            self.features_dim,
            policy_dim=self._policy_dim,
            pi_arch=self._pi_arch,
            vf_arch=self._vf_arch,
        )


def verify_zero_privilege_leakage(model, *, policy_obs_dim: int, priv_obs_dim: int = PRIV_OBS_DIM) -> float:
    """Verify randomizing all privileged Critic channels causes EXACTLY 0.0 change in Actor action output."""
    rng = np.random.default_rng(202612)
    actor_in = rng.normal(0.0, 1.0, size=(16, policy_obs_dim)).astype(np.float32)
    priv_a = np.zeros((16, priv_obs_dim), dtype=np.float32)
    priv_b = rng.normal(0.0, 50.0, size=(16, priv_obs_dim)).astype(np.float32)
    obs_a = np.concatenate([actor_in, priv_a], axis=1)
    obs_b = np.concatenate([actor_in, priv_b], axis=1)
    with torch.no_grad():
        t_a = torch.as_tensor(obs_a, device=model.device)
        t_b = torch.as_tensor(obs_b, device=model.device)
        act_a = model.policy._predict(t_a, deterministic=True).cpu().numpy()
        act_b = model.policy._predict(t_b, deterministic=True).cpu().numpy()
    max_diff = float(np.max(np.abs(act_a - act_b)))
    if max_diff != 0.0:
        raise RuntimeError(f"PRIVILEGE LEAKAGE DETECTED! Actor diff={max_diff} when privileged obs changed!")
    return max_diff


class PureNumpyPH2Actor:
    """Zero-PyTorch pure-NumPy Actor matching `PH2AsymmetricActorCriticPolicy` to < 1e-6."""

    def __init__(self, weights_npz: Path | str):
        with np.load(weights_npz, allow_pickle=False) as z:
            self.policy_obs_dim = int(z["policy_obs_dim"])
            self.act_dim = int(z["act_dim"])
            # Keep obs normalization in float64 to match SB3 VecNormalize.normalize_obs exact rounding!
            self.obs_mean = z["obs_mean"].astype(np.float64)
            self.obs_var = z["obs_var"].astype(np.float64)
            self.obs_eps = float(z["obs_eps"])
            self.clip_obs = float(z["clip_obs"])
            self.w0, self.b0 = z["w0"].astype(np.float32), z["b0"].astype(np.float32)
            self.ln0_w, self.ln0_b, self.ln0_eps = z["ln0_w"].astype(np.float32), z["ln0_b"].astype(np.float32), float(z["ln0_eps"])
            self.w1, self.b1 = z["w1"].astype(np.float32), z["b1"].astype(np.float32)
            self.ln1_w, self.ln1_b, self.ln1_eps = z["ln1_w"].astype(np.float32), z["ln1_b"].astype(np.float32), float(z["ln1_eps"])
            self.w_out, self.b_out = z["w_out"].astype(np.float32), z["b_out"].astype(np.float32)

    @staticmethod
    def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
        xf = x.astype(np.float32, copy=False)
        mu = np.mean(xf, dtype=np.float32)
        var = np.mean((xf - mu) ** 2, dtype=np.float32)
        return ((xf - mu) / np.sqrt(var + np.float32(eps))) * w + b

    def __call__(self, actor_obs: np.ndarray) -> np.ndarray:
        x64 = np.asarray(actor_obs, dtype=np.float64).reshape(self.policy_obs_dim)
        x = np.clip((x64 - self.obs_mean) / np.sqrt(self.obs_var + self.obs_eps), -self.clip_obs, self.clip_obs).astype(np.float32)
        h0 = np.tanh(self._layernorm(self.w0 @ x + self.b0, self.ln0_w, self.ln0_b, self.ln0_eps))
        h1 = np.tanh(self._layernorm(self.w1 @ h0 + self.b1, self.ln1_w, self.ln1_b, self.ln1_eps))
        return np.clip(self.w_out @ h1 + self.b_out, -1.0, 1.0).astype(np.float32)


def export_ph2_deploy_actor(
    model,
    vecnorm: VecNormalize,
    out_dir: Path,
    *,
    obs_modality: str,
) -> dict[str, Any]:
    """Atomically export standalone pure-NumPy Actor weights with `0.0` leakage and `< 1e-6` PyTorch parity check."""
    out_dir.mkdir(parents=True, exist_ok=True)
    policy_obs_dim, priv_obs_dim, _ = obs_dims_for_modality(obs_modality)
    leak = verify_zero_privilege_leakage(model, policy_obs_dim=policy_obs_dim, priv_obs_dim=priv_obs_dim)

    policy: PH2AsymmetricActorCriticPolicy = model.policy
    obs_mean = np.asarray(vecnorm.obs_rms.mean[:policy_obs_dim], dtype=np.float64)
    obs_var = np.asarray(vecnorm.obs_rms.var[:policy_obs_dim], dtype=np.float64)
    eps = float(vecnorm.epsilon)
    clip_obs = float(vecnorm.clip_obs)

    seq = list(policy.mlp_extractor.policy_net)
    assert isinstance(seq[0], nn.Linear) and isinstance(seq[1], nn.LayerNorm)
    assert isinstance(seq[3], nn.Linear) and isinstance(seq[4], nn.LayerNorm)
    act_lin = policy.action_net
    assert isinstance(act_lin, nn.Linear)

    weights = {
        "policy_obs_dim": np.array(policy_obs_dim, dtype=np.int32),
        "act_dim": np.array(ACT_DIM, dtype=np.int32),
        "obs_mean": obs_mean,
        "obs_var": obs_var,
        "obs_eps": np.array(eps, dtype=np.float64),
        "clip_obs": np.array(clip_obs, dtype=np.float64),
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
    tmp_npz = out_dir / f".actor_policy_weights.{os.getpid()}.tmp.npz"
    np.savez(tmp_npz, **weights)
    os.replace(tmp_npz, npz_path)

    np_actor = PureNumpyPH2Actor(npz_path)
    rng = np.random.default_rng(77)
    test_actor_in = rng.normal(0.0, 1.0, size=(32, policy_obs_dim)).astype(np.float32)
    test_full = np.concatenate([test_actor_in, np.zeros((32, priv_obs_dim), dtype=np.float32)], axis=1)
    norm_full = vecnorm.normalize_obs(test_full)
    with torch.no_grad():
        t_in = torch.as_tensor(norm_full, device=model.device)
        pt_out = np.clip(model.policy._predict(t_in, deterministic=True).cpu().numpy(), -1.0, 1.0)
    np_out = np.stack([np_actor(test_actor_in[i]) for i in range(32)], axis=0)
    max_parity_err = float(np.max(np.abs(pt_out - np_out)))
    if max_parity_err >= 1e-6:
        raise RuntimeError(f"Pure-NumPy Actor parity error {max_parity_err:.3e} >= 1e-6!")

    info = {
        "npz_path": str(npz_path),
        "npz_bytes": int(npz_path.stat().st_size),
        "obs_modality": obs_modality,
        "policy_obs_dim": int(policy_obs_dim),
        "priv_obs_dim": int(priv_obs_dim),
        "act_dim": int(ACT_DIM),
        "zero_priv_leakage_diff": float(leak),
        "numpy_vs_pytorch_max_err": float(max_parity_err),
    }
    _atomic_write_json(out_dir / "export_manifest.json", info)
    return info


def write_ph2_deploy_config(
    scene_meta: dict[str, Any],
    out_dir: Path,
    *,
    obs_modality: str,
    zero_priv_leakage_diff: float = 0.0,
    numpy_vs_pytorch_max_err: float = 0.0,
) -> Path:
    """Atomically write `SDK 2.0.0` deployment config with full 2x2 matrix & tactile contract metadata."""
    hand = load_hand_from_scene_meta(scene_meta)
    urdf_lo = hand.limits[:, 0].astype(np.float64)
    urdf_hi = hand.limits[:, 1].astype(np.float64)
    sdk_lo = np.maximum(urdf_lo, SDK2_SAFE_LOWER_RAD_20)
    sdk_hi = np.minimum(urdf_hi, SDK2_SAFE_UPPER_RAD_20)
    hand_side = str(scene_meta["hand_side"])
    policy_obs_dim, _, _ = obs_dims_for_modality(obs_modality)

    cfg: dict[str, Any] = {
        "schema_version": 2,
        "task": "a32_ph2_screwdriver_drive",
        "hand_model": A3_HAND_MODEL_V12,
        "hand_side": hand_side,
        "obs_modality": validate_obs_modality(obs_modality),
        "sdk_version": A3_SDK_VERSION,
        "sdk_interface_release": A3_SDK_INTERFACE_RELEASE,
        "screw_direction": "cw_tighten",
        "fixed_wrist": True,
        "control_hz": round(1.0 / CONTROL_DT, 3),
        "base_freq_hz": BASE_FREQ_HZ,
        "blend_steps": BLEND_STEPS,
        "residual_max_rad": RESIDUAL_MAX_RAD,
        "residual_alpha": RESIDUAL_ALPHA,
        "residual_gain": RESIDUAL_GAIN,
        "policy_obs_dim": int(policy_obs_dim),
        "act_dim": int(ACT_DIM),
        "zero_priv_leakage_diff": float(zero_priv_leakage_diff),
        "numpy_vs_pytorch_max_err": float(numpy_vs_pytorch_max_err),
        "q_home_rad": scene_meta["q_home_rad"],
        "q_open_rad": scene_meta["q_open_rad"],
        "urdf_lower_20": urdf_lo.tolist(),
        "urdf_upper_20": urdf_hi.tolist(),
        "sdk2_lower_20": sdk_lo.tolist(),
        "sdk2_upper_20": sdk_hi.tolist(),
        "tool_dr_ranges": TOOL_DR_RANGES,
        "tactile_contract": TACTILE_CONTRACT_METADATA if obs_modality == "with_tactile" else None,
    }
    if hand_side == "right":
        cfg["right_hand_linkage_note"] = RIGHT_HAND_SDK2_LINKAGE_NOTE
    p = out_dir / "deploy_config.json"
    _atomic_write_json(p, cfg)
    return p


def update_2x2_matrix_bundle(
    dual_bundle_root: Path | str,
    *,
    hand_side: str,
    obs_modality: str,
    bundle_dir: Path | str,
    source_run: str | None = None,
) -> dict[str, Any]:
    """Concurrency-safe atomic update of the 2x2 (`{no_tactile,with_tactile} x {left,right}`) bundle root."""
    root = Path(dual_bundle_root)
    mod = validate_obs_modality(obs_modality)
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}")
    mod_root = root / mod
    dual_manifest = update_dual_hand_bundle(
        mod_root,
        side=hand_side,
        bundle_dir=bundle_dir,
        hand_model=A3_HAND_MODEL_V12,
        screw_direction="cw_tighten",
        source_run=source_run,
    )
    lock_path = root / ".matrix_2x2.lock"
    root.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            cells: dict[str, dict[str, Any]] = {}
            for m in VALID_OBS_MODALITIES:
                mp = root / m / "dual_hand_manifest.json"
                if mp.is_file():
                    dm = json.loads(mp.read_text())
                    for s in VALID_HAND_SIDES:
                        cells[f"{s}_{m}"] = {
                            "hand_side": s,
                            "obs_modality": m,
                            "status": dm["sides"][s]["status"],
                            "bundle_dir": str(root / m / s),
                        }
                else:
                    for s in VALID_HAND_SIDES:
                        cells[f"{s}_{m}"] = {
                            "hand_side": s,
                            "obs_modality": m,
                            "status": "pending_retrain",
                            "bundle_dir": str(root / m / s),
                        }
            matrix = {
                "schema_version": 1,
                "task": "a32_ph2_screwdriver_drive",
                "hand_model": A3_HAND_MODEL_V12,
                "sdk_version": A3_SDK_VERSION,
                "screw_direction": "cw_tighten",
                "cells": cells,
            }
            _atomic_write_json(root / "matrix_2x2_manifest.json", matrix)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return {"dual_manifest": dual_manifest, "matrix_manifest": matrix}


def create_code_snapshot(out_dir: Path, repo_root: Path = REPO_ROOT) -> Path:
    """Snapshot `a32_ph2_screwdriver/` + shared read-only `hand_v12.py`/`sdk_v2.py` inside `out_dir/code_snapshot/`."""
    snap_dir = out_dir / "code_snapshot"
    if snap_dir.exists():
        shutil.rmtree(snap_dir)
    for rel in (
        "a32_ph2_screwdriver",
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
            raise EOFError("PH2 worker stdout closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class BinaryPH2Client:
    """Binary-IPC client with persistent stderr log file (NEVER `subprocess.PIPE` deadlock!)."""

    def __init__(
        self,
        scene_meta: Path,
        *,
        obs_modality: str = OBS_MODALITY_NO_TACTILE,
        episode_seconds: float = 12.0,
        dr_level: float = 0.0,
        eval_bucket: str = "dr",
        stderr_log_path: Path,
        pythonpath_root: Path | None = None,
        wait_ready: bool = True,
    ):
        self.obs_modality = validate_obs_modality(obs_modality)
        self.policy_obs_dim, self.priv_obs_dim, self.critic_obs_dim = obs_dims_for_modality(self.obs_modality)
        self.stderr_log_path = Path(stderr_log_path)
        self.stderr_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_fh = self.stderr_log_path.open("wb")

        cmd = [
            str(WORKER_PY),
            "-u",
            "-m",
            "a32_ph2_screwdriver.rl_worker_ph2",
            "--scene-meta", str(scene_meta),
            "--obs-modality", self.obs_modality,
            "--episode-seconds", str(episode_seconds),
            "--dr-level", str(dr_level),
            "--eval-bucket", str(eval_bucket),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_fh,
            bufsize=0,
            env=_worker_env(pythonpath_root),
        )
        self._ready = False
        if wait_ready:
            self.wait_ready()

    def _tail_stderr(self, max_chars: int = 1200) -> str:
        try:
            self._stderr_fh.flush()
            text = self.stderr_log_path.read_text(encoding="utf-8", errors="replace")
            return text[-max_chars:]
        except Exception:
            return ""

    def wait_ready(self) -> None:
        if self._ready:
            return
        try:
            hdr = _read_exact(self.proc.stdout, 13)
        except Exception as exc:
            raise RuntimeError(
                f"PH2 worker failed during startup (rc={self.proc.poll()}). "
                f"Stderr log ({self.stderr_log_path}):\n{self._tail_stderr()}"
            ) from exc
        magic, p_dim, c_dim, a_dim = struct.unpack("<BIII", hdr)
        if magic != IPC_MAGIC or p_dim != self.policy_obs_dim or c_dim != self.critic_obs_dim or a_dim != ACT_DIM:
            raise RuntimeError(
                f"Worker header mismatch: got ({magic:#x}, {p_dim}, {c_dim}, {a_dim}), "
                f"expected ({IPC_MAGIC:#x}, {self.policy_obs_dim}, {self.critic_obs_dim}, {ACT_DIM})"
            )
        self._ready = True

    def send_reset(self, seed: int | None = None) -> None:
        self.proc.stdin.write(b"R" + struct.pack("<i", -1 if seed is None else int(seed)))
        self.proc.stdin.flush()

    def recv_reset(self) -> np.ndarray:
        return np.frombuffer(_read_exact(self.proc.stdout, self.critic_obs_dim * 4), dtype=np.float32).copy()

    def set_dr_level(self, dr_level: float) -> None:
        self.proc.stdin.write(b"D" + struct.pack("<f", float(dr_level)))
        self.proc.stdin.flush()
        _read_exact(self.proc.stdout, 1)

    def set_eval_bucket(self, bucket: str) -> None:
        raw = bucket.encode("utf-8")
        self.proc.stdin.write(b"B" + struct.pack("<I", len(raw)) + raw)
        self.proc.stdin.flush()
        _read_exact(self.proc.stdout, 1)

    def send_step(self, act20: np.ndarray, *, full_info: bool = False) -> None:
        a = np.asarray(act20, dtype=np.float32).reshape(ACT_DIM)
        self.proc.stdin.write((b"E" if full_info else b"S") + a.tobytes())
        self.proc.stdin.flush()

    def recv_step(self) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs = np.frombuffer(_read_exact(self.proc.stdout, self.critic_obs_dim * 4), dtype=np.float32).copy()
        rew, term, trunc, ilen = struct.unpack("<fBBI", _read_exact(self.proc.stdout, 10))
        info = json.loads(_read_exact(self.proc.stdout, ilen).decode("utf-8")) if ilen > 0 else {}
        return obs, float(rew), bool(term), bool(trunc), info

    def query_contract(self) -> dict[str, Any]:
        self.proc.stdin.write(b"Q")
        self.proc.stdin.flush()
        (plen,) = struct.unpack("<I", _read_exact(self.proc.stdout, 4))
        return json.loads(_read_exact(self.proc.stdout, plen).decode("utf-8"))

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin is not None and not self.proc.stdin.closed:
                    self.proc.stdin.write(b"C")
                    self.proc.stdin.flush()
                self.proc.wait(timeout=3.0)
            except Exception:
                self.proc.kill()
                self.proc.wait()
        for stream in (self.proc.stdin, self.proc.stdout, self._stderr_fh):
            try:
                if stream is not None and not stream.closed:
                    stream.close()
            except Exception:
                pass


class PH2SubprocVecEnv(VecEnv):
    """Parallel SB3 VecEnv backed by binary-IPC Newton workers with persistent per-worker stderr logs."""

    def __init__(
        self,
        n_envs: int,
        scene_meta: Path,
        *,
        obs_modality: str = OBS_MODALITY_NO_TACTILE,
        episode_seconds: float = 12.0,
        dr_level: float = 0.0,
        eval_bucket: str = "dr",
        seed_start: int = 1000,
        log_dir: Path,
        pythonpath_root: Path | None = None,
    ):
        self.obs_modality = validate_obs_modality(obs_modality)
        self.policy_obs_dim, self.priv_obs_dim, self.critic_obs_dim = obs_dims_for_modality(self.obs_modality)
        obs_space = gym.spaces.Box(low=-20.0, high=20.0, shape=(self.critic_obs_dim,), dtype=np.float32)
        act_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32)
        super().__init__(n_envs, obs_space, act_space)

        self.dr_level = float(dr_level)
        self.next_seed = int(seed_start)
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.workers = [
            BinaryPH2Client(
                scene_meta,
                obs_modality=self.obs_modality,
                episode_seconds=episode_seconds,
                dr_level=dr_level,
                eval_bucket=eval_bucket,
                stderr_log_path=log_dir / f"worker_{i:02d}.stderr.log",
                pythonpath_root=pythonpath_root,
                wait_ready=False,
            )
            for i in range(n_envs)
        ]
        for w in self.workers:
            w.wait_ready()
        self.ep_returns = np.zeros(n_envs, dtype=np.float64)
        self.recent_episodes: deque[dict[str, Any]] = deque(maxlen=64)

    def set_dr_level(self, dr_level: float) -> None:
        self.dr_level = float(dr_level)
        for w in self.workers:
            w.set_dr_level(self.dr_level)

    def set_eval_bucket(self, bucket: str) -> None:
        for w in self.workers:
            w.set_eval_bucket(bucket)

    def reset(self) -> np.ndarray:
        for w in self.workers:
            w.send_reset(self.next_seed)
            self.next_seed += 1
        obs = np.zeros((self.num_envs, self.critic_obs_dim), dtype=np.float32)
        for i, w in enumerate(self.workers):
            obs[i] = w.recv_reset()
        self.ep_returns[:] = 0.0
        return obs

    def step_async(self, actions: np.ndarray) -> None:
        acts = np.asarray(actions, dtype=np.float32)
        for i, w in enumerate(self.workers):
            w.send_step(acts[i])

    def step_wait(self):
        obs = np.zeros((self.num_envs, self.critic_obs_dim), dtype=np.float32)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = []
        reset_idx: list[int] = []

        for i, w in enumerate(self.workers):
            next_obs, rew, term, trunc, info = w.recv_step()
            done = bool(term or trunc)
            rewards[i] = float(rew)
            dones[i] = done
            self.ep_returns[i] += float(rew)
            if done:
                info["TimeLimit.truncated"] = bool(trunc and not term)
                info["terminal_observation"] = next_obs
                self.recent_episodes.append({**info, "return": round(float(self.ep_returns[i]), 3)})
                self.ep_returns[i] = 0.0
                reset_idx.append(i)
                w.send_reset(self.next_seed)
                self.next_seed += 1
            else:
                obs[i] = next_obs
            infos.append(info)

        for i in reset_idx:
            obs[i] = self.workers[i].recv_reset()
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


class DRCurriculumCallback(BaseCallback):
    """Step-scheduled DR curriculum callback for progressive multi-size & physical DR."""

    def __init__(self, vec_env: PH2SubprocVecEnv, stages: list[tuple[float, float]], total_timesteps: int):
        super().__init__()
        self.vec_env = vec_env
        self.stages = sorted(stages, key=lambda x: x[0])
        self.total_timesteps = max(1, int(total_timesteps))
        self._cur_dr: float | None = None

    def _on_step(self) -> bool:
        frac = float(self.num_timesteps) / float(self.total_timesteps)
        dr = self.stages[0][1]
        for f_thr, dr_val in self.stages:
            if frac >= f_thr:
                dr = dr_val
        if self._cur_dr is None or abs(dr - self._cur_dr) > 1e-6:
            self.vec_env.set_dr_level(dr)
            self._cur_dr = dr
        return True


def evaluate_ood_buckets(
    scene_meta: Path,
    model: PPO,
    vecnorm: VecNormalize,
    *,
    obs_modality: str,
    episode_seconds: float,
    dr_level: float,
    log_dir: Path,
    seeds_per_bucket: int = 1,
    pythonpath_root: Path | None = None,
) -> dict[str, Any]:
    """Evaluate policy across blind OOD `small`, `nominal`, and `large` screwdriver geometry buckets."""
    results: dict[str, Any] = {}
    client = BinaryPH2Client(
        scene_meta,
        obs_modality=obs_modality,
        episode_seconds=episode_seconds,
        dr_level=dr_level,
        eval_bucket="nominal",
        stderr_log_path=log_dir / "eval_ood.stderr.log",
        pythonpath_root=pythonpath_root,
    )
    try:
        for bname in ("small", "nominal", "large"):
            client.set_eval_bucket(bname)
            ep_list = []
            for k in range(int(seeds_per_bucket)):
                client.send_reset(7000 + k)
                obs = client.recv_reset()
                ep_ret = 0.0
                last_info: dict[str, Any] = {}
                while True:
                    obs_n = vecnorm.normalize_obs(obs[None, :])
                    act, _ = model.predict(obs_n, deterministic=True)
                    client.send_step(act[0])
                    obs, rew, term, trunc, info = client.recv_step()
                    ep_ret += rew
                    if term or trunc:
                        last_info = info
                        break
                ep_list.append({**last_info, "return": round(ep_ret, 3)})
            results[bname] = {
                "episodes": len(ep_list),
                "mean_return": round(float(np.mean([e["return"] for e in ep_list])), 3),
                "mean_best_turns": round(float(np.mean([e.get("best_screw_turns", 0.0) for e in ep_list])), 4),
                "max_finger_force_n": round(float(np.max([e.get("max_finger_force_n", 0.0) for e in ep_list])), 3),
                "mean_pct_le_4n": round(float(np.mean([e.get("pct_steps_le_4n", 0.0) for e in ep_list])), 2),
                "success_rate": round(float(np.mean([1.0 if e.get("succeeded") else 0.0 for e in ep_list])), 3),
            }
    finally:
        client.close()
    return results


def run_smoke(
    scene_meta: Path | str,
    out_dir: Path | str,
    *,
    obs_modality: str = OBS_MODALITY_NO_TACTILE,
    dual_bundle_root: Path | str | None = None,
    n_envs: int = 2,
    episode_seconds: float = 1.6,
    n_steps: int = 32,
    dr_level: float = 0.5,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run a fast CPU end-to-end Asymmetric PPO smoke test + zero-leakage + <1e-6 parity + atomic bundle export."""
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = Path(scene_meta)
    meta = json.loads(meta_path.read_text())
    mod = validate_obs_modality(obs_modality)
    policy_obs_dim, priv_obs_dim, critic_obs_dim = obs_dims_for_modality(mod)

    snap_dir = create_code_snapshot(out)
    set_random_seed(seed)

    raw_vec = PH2SubprocVecEnv(
        n_envs=n_envs,
        scene_meta=meta_path,
        obs_modality=mod,
        episode_seconds=episode_seconds,
        dr_level=dr_level,
        seed_start=seed * 100,
        log_dir=out / "worker_logs",
        pythonpath_root=snap_dir,
    )
    vec = VecNormalize(raw_vec, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=25.0)
    try:
        contract = raw_vec.workers[0].query_contract()
        model = PPO(
            PH2AsymmetricActorCriticPolicy,
            vec,
            learning_rate=3e-4,
            n_steps=n_steps,
            batch_size=max(16, (n_envs * n_steps) // 2),
            n_epochs=2,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs={
                "policy_dim": policy_obs_dim,
                "pi_arch": (256, 256),
                "vf_arch": (256, 256),
                "log_std_init": -1.5,
            },
            device=device,
            seed=seed,
            verbose=0,
        )
        sb3_logger = configure(str(out / "sb3_logs"), ["csv"])
        model.set_logger(sb3_logger)
        model.learn(total_timesteps=n_envs * n_steps)
        sb3_logger.close()

        leak = verify_zero_privilege_leakage(model, policy_obs_dim=policy_obs_dim, priv_obs_dim=priv_obs_dim)
        ckpt = out / "smoke_model.zip"
        vn_path = out / "smoke_vecnorm.pkl"
        model.save(str(ckpt))
        vec.save(str(vn_path))

        # Reload round-trip verification.
        reloaded = PPO.load(str(ckpt), device=device)
        leak_reload = verify_zero_privilege_leakage(reloaded, policy_obs_dim=policy_obs_dim, priv_obs_dim=priv_obs_dim)

        bundle_dir = out / "deploy_bundle"
        export_info = export_ph2_deploy_actor(reloaded, vec, bundle_dir, obs_modality=mod)
        cfg_path = write_ph2_deploy_config(
            meta,
            bundle_dir,
            obs_modality=mod,
            zero_priv_leakage_diff=export_info["zero_priv_leakage_diff"],
            numpy_vs_pytorch_max_err=export_info["numpy_vs_pytorch_max_err"],
        )

        ood = evaluate_ood_buckets(
            meta_path,
            reloaded,
            vec,
            obs_modality=mod,
            episode_seconds=min(1.0, episode_seconds),
            dr_level=dr_level,
            log_dir=out / "worker_logs",
            seeds_per_bucket=1,
            pythonpath_root=snap_dir,
        )

        matrix_info = None
        if dual_bundle_root is not None:
            matrix_info = update_2x2_matrix_bundle(
                dual_bundle_root,
                hand_side=str(meta["hand_side"]),
                obs_modality=mod,
                bundle_dir=bundle_dir,
                source_run=str(out),
            )

        summary = {
            "mode": "smoke",
            "hand_side": str(meta["hand_side"]),
            "obs_modality": mod,
            "policy_obs_dim": policy_obs_dim,
            "priv_obs_dim": priv_obs_dim,
            "critic_obs_dim": critic_obs_dim,
            "timesteps": int(n_envs * n_steps),
            "zero_priv_leakage_diff": float(leak),
            "reload_zero_priv_leakage_diff": float(leak_reload),
            "numpy_vs_pytorch_max_err": float(export_info["numpy_vs_pytorch_max_err"]),
            "bundle_dir": str(bundle_dir),
            "deploy_config": str(cfg_path),
            "code_snapshot": str(snap_dir),
            "worker_contract": contract,
            "ood_eval": ood,
            "matrix_updated": matrix_info is not None,
            "wall_s": round(time.time() - t0, 2),
        }
        _atomic_write_json(out / "smoke_summary.json", summary)
        return summary
    finally:
        vec.close()


def _parse_dr_stages(spec: str) -> list[tuple[float, float]]:
    out = []
    for item in spec.split(","):
        f_s, d_s = item.strip().split(":")
        out.append((float(f_s), float(d_s)))
    return out


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path(args.scene_meta).read_text())
    mod = validate_obs_modality(args.obs_modality)
    if args.hand_side and str(meta["hand_side"]) != args.hand_side:
        raise ValueError(f"Scene hand_side={meta['hand_side']!r} != --hand-side={args.hand_side!r}")
    policy_obs_dim, priv_obs_dim, _ = obs_dims_for_modality(mod)
    snap_dir = create_code_snapshot(out)
    set_random_seed(args.seed)

    stages = _parse_dr_stages(args.dr_stages)
    raw_vec = PH2SubprocVecEnv(
        n_envs=args.n_envs,
        scene_meta=args.scene_meta,
        obs_modality=mod,
        episode_seconds=args.episode_seconds,
        dr_level=stages[0][1],
        seed_start=args.seed * 1000,
        log_dir=out / "worker_logs",
        pythonpath_root=snap_dir,
    )
    vec = VecNormalize(raw_vec, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=25.0)
    try:
        model = PPO(
            PH2AsymmetricActorCriticPolicy,
            vec,
            learning_rate=lambda rem: args.lr_end + (args.lr_start - args.lr_end) * rem,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.004,
            target_kl=0.03,
            policy_kwargs={
                "policy_dim": policy_obs_dim,
                "pi_arch": (256, 256),
                "vf_arch": (256, 256),
                "log_std_init": -1.5,
            },
            device=args.device,
            seed=args.seed,
            verbose=1,
        )
        sb3_logger = configure(str(out / "sb3_logs"), ["stdout", "csv"])
        model.set_logger(sb3_logger)
        cb = DRCurriculumCallback(raw_vec, stages, args.total_timesteps)
        model.learn(total_timesteps=args.total_timesteps, callback=cb)
        sb3_logger.close()

        leak = verify_zero_privilege_leakage(model, policy_obs_dim=policy_obs_dim, priv_obs_dim=priv_obs_dim)
        model.save(str(out / "final_model.zip"))
        vec.save(str(out / "final_vecnorm.pkl"))

        bundle_dir = out / "deploy_bundle"
        export_info = export_ph2_deploy_actor(model, vec, bundle_dir, obs_modality=mod)
        write_ph2_deploy_config(
            meta,
            bundle_dir,
            obs_modality=mod,
            zero_priv_leakage_diff=export_info["zero_priv_leakage_diff"],
            numpy_vs_pytorch_max_err=export_info["numpy_vs_pytorch_max_err"],
        )
        if args.dual_bundle_root is not None:
            update_2x2_matrix_bundle(
                args.dual_bundle_root,
                hand_side=str(meta["hand_side"]),
                obs_modality=mod,
                bundle_dir=bundle_dir,
                source_run=str(out),
            )
        ood = evaluate_ood_buckets(
            args.scene_meta,
            model,
            vec,
            obs_modality=mod,
            episode_seconds=args.episode_seconds,
            dr_level=1.0,
            log_dir=out / "worker_logs",
            seeds_per_bucket=4,
            pythonpath_root=snap_dir,
        )
        summary = {
            "mode": "train",
            "hand_side": str(meta["hand_side"]),
            "obs_modality": mod,
            "total_timesteps": int(args.total_timesteps),
            "zero_priv_leakage_diff": float(leak),
            "numpy_vs_pytorch_max_err": float(export_info["numpy_vs_pytorch_max_err"]),
            "ood_eval": ood,
            "bundle_dir": str(bundle_dir),
            "wall_s": round(time.time() - t0, 2),
        }
        _atomic_write_json(out / "train_summary.json", summary)
        return summary
    finally:
        vec.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Asymmetric PPO trainer & smoke runner for A3.2_v1.2 PH2 screwdriver.")
    p.add_argument("--mode", choices=["smoke", "train"], default="smoke")
    p.add_argument("--hand-side", choices=list(VALID_HAND_SIDES), default="left")
    p.add_argument("--obs-modality", choices=list(VALID_OBS_MODALITIES), default=OBS_MODALITY_NO_TACTILE)
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dual-bundle-root", type=Path, default=None)
    p.add_argument("--n-envs", type=int, default=2)
    p.add_argument("--episode-seconds", type=float, default=12.0)
    p.add_argument("--total-timesteps", type=int, default=1_500_000)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--n-epochs", type=int, default=8)
    p.add_argument("--lr-start", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=3e-5)
    p.add_argument("--dr-stages", type=str, default="0.0:0.25,0.20:0.65,0.50:1.00")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    if args.mode == "smoke":
        res = run_smoke(
            args.scene_meta,
            args.out_dir,
            obs_modality=args.obs_modality,
            dual_bundle_root=args.dual_bundle_root,
            n_envs=args.n_envs,
            episode_seconds=min(args.episode_seconds, 2.0),
            n_steps=min(args.n_steps, 32),
            device="cpu" if args.device == "auto" else args.device,
            seed=args.seed,
        )
    else:
        res = run_train(args)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

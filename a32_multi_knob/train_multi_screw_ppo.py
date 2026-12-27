"""Asymmetric Actor-Critic PPO trainer, CPU smoke runner, and gated atomic 2x2 bundle exporter for `A3.2_v1.2` Multi-Screw.

Supports the full 2x2 matrix (unified onto `a32_knob_sim2real.tactile_proxy`):
  - `--hand-side`    in `{"left", "right"}` (separate policies, chirality-guarded via `sdk_v2.py`!)
  - `--obs-modality` in `{"no_tactile", "with_tactile"}`:
      * `no_tactile`:   197D pure-proprioception Actor | 245D privileged Critic
      * `with_tactile`: 233D proprio + canonical 36D SDK 2.0.0 `kFunTouchData (0x04)` Actor | 281D privileged Critic

Hardened engineering & cluster guarantees (resolving all blind-review P0/P1/P2 + CPU cluster rule):
  - P0-1: Mid-run checkpoints NEVER overwrite live `matrix_2x2_deploy_bundle`. At end of `run_train()`,
    deterministically evaluates `best_model` vs `final_model`, exports the winner run-locally, and promotes
    to `--matrix-bundle-root` ONLY when `--promote-to-matrix` is set, qualification thresholds pass, and
    the score improves over any existing certified entry (unless `--force-promote`).
  - P0-3: Strict finiteness & NaN-safe export parity check (`not math.isfinite(err) or err >= 1e-6`).
  - P1-3: Leak-free `BinaryMultiScrewClient` & `NewtonMultiScrewVecEnv` (closes stderr FD and kills/reaps
    all sibling/orphan workers on `Popen` or `wait_ready` failure).
  - P1-4: Outer-to-inner `flock` ordering in `update_2x2_matrix_bundle` prevents concurrent left/right overwrite races.
  - Cluster CPU rule: defaults cleanly to `--device cpu` (no hardcoded CUDA requirement) for CPU Newton/MuJoCo rollouts.
"""

from __future__ import annotations

import argparse
from collections import deque
import fcntl
import json
import math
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
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    build_modality_metadata,
    tactile_contract_check,
)
from a32_multi_knob.deploy_real_multi_screw import PureNumpyMultiScrewActor
from a32_multi_knob.gait_math_v12 import (
    ACT_DIM,
    CONTROL_HZ,
    PRIV_OBS_DIM,
    PROPRIO_OBS_DIM,
    VALID_OBS_MODALITIES,
    critic_obs_dim_for_modality,
    policy_obs_dim_for_modality,
)
from a32_multi_knob.rl_worker_v12 import IPC_MAGIC


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = DEFAULT_DATA_ROOT
WORKER_PY = DATA_ROOT / "platform-migration" / "env-ae4adf9-mjcf" / "bin" / "python"


class MultiScrewAsymmetricMlpExtractor(nn.Module):
    """Dual-branch MLP extractor: Actor strictly slices `features[:, :policy_dim]`, Critic sees full `critic_dim`."""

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
            raise ValueError(f"Expected critic_dim ({self.critic_dim}) > policy_dim ({self.policy_dim})")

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


class MultiScrewAsymmetricPolicy(ActorCriticPolicy):
    """SB3 ActorCriticPolicy with strict modality-aware Actor slice and privileged Critic."""

    def __init__(self, *args: Any, policy_dim: int = PROPRIO_OBS_DIM, **kwargs: Any):
        self._policy_dim = int(policy_dim)
        self._pi_arch = tuple(kwargs.pop("pi_arch", (256, 256)))
        self._vf_arch = tuple(kwargs.pop("vf_arch", (256, 256)))
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = MultiScrewAsymmetricMlpExtractor(
            self.features_dim,
            policy_dim=self._policy_dim,
            pi_arch=self._pi_arch,
            vf_arch=self._vf_arch,
        )


def verify_zero_privilege_leakage(model, *, policy_dim: int, critic_dim: int) -> float:
    """Verify randomizing all privileged channels yields EXACTLY 0.0 Actor output difference."""
    rng = np.random.default_rng(20261225)
    priv_dim = critic_dim - policy_dim
    if priv_dim != PRIV_OBS_DIM:
        raise ValueError(f"Expected priv_dim={PRIV_OBS_DIM}, got {priv_dim}")
    prop = rng.normal(0.0, 1.0, size=(16, policy_dim)).astype(np.float32)
    priv_a = np.zeros((16, priv_dim), dtype=np.float32)
    priv_b = rng.normal(0.0, 50.0, size=(16, priv_dim)).astype(np.float32)
    obs_a = np.concatenate([prop, priv_a], axis=1)
    obs_b = np.concatenate([prop, priv_b], axis=1)
    with torch.no_grad():
        t_a = torch.as_tensor(obs_a, device=model.device)
        t_b = torch.as_tensor(obs_b, device=model.device)
        act_a = model.policy._predict(t_a, deterministic=True).cpu().numpy()
        act_b = model.policy._predict(t_b, deterministic=True).cpu().numpy()
    if not (np.isfinite(act_a).all() and np.isfinite(act_b).all()):
        raise RuntimeError("PRIVILEGE LEAKAGE CHECK FAILED: non-finite Actor outputs!")
    max_diff = float(np.max(np.abs(act_a - act_b)))
    if not math.isfinite(max_diff) or max_diff != 0.0:
        raise RuntimeError(f"PRIVILEGE LEAKAGE DETECTED! Actor diff={max_diff} when privileged obs changed!")
    return max_diff


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    try:
        np.savez(tmp_name, **arrays)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def export_multi_screw_deploy_bundle(
    model,
    vecnorm: VecNormalize,
    scene_meta: dict[str, Any],
    gait_payload: dict[str, Any],
    out_dir: Path,
    *,
    obs_modality: str,
    matrix_bundle_root: Path | None = None,
    source_run: str | None = None,
    eval_metrics: dict[str, Any] | None = None,
    force_promote: bool = False,
) -> dict[str, Any]:
    """Atomically export standalone pure-NumPy Actor + SDK 2.0.0 deploy_config + optional gated 2x2 promotion."""
    policy_dim = policy_obs_dim_for_modality(obs_modality)
    critic_dim = critic_obs_dim_for_modality(obs_modality)
    leak_diff = verify_zero_privilege_leakage(model, policy_dim=policy_dim, critic_dim=critic_dim)

    policy: MultiScrewAsymmetricPolicy = model.policy
    obs_mean = np.asarray(vecnorm.obs_rms.mean[:policy_dim], dtype=np.float64)
    obs_var = np.asarray(vecnorm.obs_rms.var[:policy_dim], dtype=np.float64)
    eps = float(vecnorm.epsilon)
    clip_obs = float(vecnorm.clip_obs)

    seq = list(policy.mlp_extractor.policy_net)
    if (
        len(seq) < 5
        or not isinstance(seq[0], nn.Linear)
        or not isinstance(seq[1], nn.LayerNorm)
        or not isinstance(seq[3], nn.Linear)
        or not isinstance(seq[4], nn.LayerNorm)
    ):
        raise RuntimeError("Unexpected policy_net architecture; expected 2x [Linear, LayerNorm, Tanh]")
    act_lin = policy.action_net
    if not isinstance(act_lin, nn.Linear):
        raise RuntimeError("Unexpected action_net; expected nn.Linear")

    weights = {
        "policy_obs_dim": np.array(policy_dim, dtype=np.int32),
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
    # P0-3: Reject any non-finite exported tensor or invalid obs_var BEFORE writing to disk!
    for wname, warr in weights.items():
        if not np.isfinite(warr).all():
            raise RuntimeError(f"Export aborted: non-finite values in '{wname}'")
    if not (math.isfinite(eps) and eps > 0.0 and math.isfinite(clip_obs) and clip_obs > 0.0):
        raise RuntimeError(f"Export aborted: invalid VecNormalize eps={eps!r} or clip_obs={clip_obs!r}")
    if np.any(obs_var + eps <= 0.0):
        raise RuntimeError("Export aborted: non-positive obs_var + eps encountered")

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "actor_policy_weights.npz"
    _atomic_savez(npz_path, **weights)

    # P0-3: Strict NaN-proof pure-NumPy vs PyTorch parity gate (< 1e-6!)
    np_actor = PureNumpyMultiScrewActor(npz_path)
    rng = np.random.default_rng(777)
    test_prop = rng.normal(0.0, 1.0, size=(32, policy_dim)).astype(np.float32)
    test_full = np.concatenate([test_prop, np.zeros((32, PRIV_OBS_DIM), dtype=np.float32)], axis=1)
    norm_full = vecnorm.normalize_obs(test_full)
    with torch.no_grad():
        t_in = torch.as_tensor(norm_full, device=model.device, dtype=torch.float32)
        pt_out = np.clip(model.policy._predict(t_in, deterministic=True).cpu().numpy(), -1.0, 1.0)
    np_out = np.stack([np_actor(test_prop[i]) for i in range(32)], axis=0)
    if not (np.isfinite(pt_out).all() and np.isfinite(np_out).all()):
        raise RuntimeError("Export aborted: non-finite Actor outputs during NumPy-vs-PyTorch parity check!")
    max_parity_err = float(np.max(np.abs(pt_out - np_out)))
    if (not math.isfinite(max_parity_err)) or max_parity_err >= 1e-6:
        raise RuntimeError(f"Pure-NumPy vs PyTorch parity check failed (require finite < 1e-6): {max_parity_err!r}")

    hand = load_hand_from_scene_meta(scene_meta)
    hand_side = str(scene_meta["hand_side"])
    urdf_lo = hand.limits[:, 0].astype(np.float64)
    urdf_hi = hand.limits[:, 1].astype(np.float64)
    flex_floor = np.asarray(scene_meta["physics"]["natural_flexion_floor_rad"], dtype=np.float64)
    lower12 = np.maximum(np.maximum(urdf_lo[:12], SDK2_SAFE_LOWER_RAD_20[:12]), flex_floor)
    upper12 = np.minimum(urdf_hi[:12], SDK2_SAFE_UPPER_RAD_20[:12])

    mod_meta = build_modality_metadata(
        obs_modality,
        proprio_obs_dim=PROPRIO_OBS_DIM,
        hand_side=hand_side,
        calibrated_for_hardware=False,
    )
    tactile_contract_check(
        mod_meta,
        expected_modality=obs_modality,
        actor_obs_dim=policy_dim,
        expected_hand_side=hand_side,
        require_hardware_calibrated=False,
    )

    deploy_cfg: dict[str, Any] = {
        "schema_version": 2,
        "task": "a32_v12_sequential_multi_screw",
        "hand_model": A3_HAND_MODEL_V12,
        "hand_side": hand_side,
        "obs_modality": obs_modality,
        "sdk_version": A3_SDK_VERSION,
        "sdk_interface_release": A3_SDK_INTERFACE_RELEASE,
        "screw_direction": "cw_tighten",
        "control_hz": CONTROL_HZ,
        "fixed_wrist_during_tightening": True,
        "policy_obs_dim": policy_dim,
        "critic_obs_dim": critic_dim,
        "act_dim": ACT_DIM,
        "modality_metadata": mod_meta,
        "start_qpos_rad": list(scene_meta["start_qpos_rad"]),
        "nominal_qpos_rad": list(scene_meta["nominal_qpos_rad"]),
        "gait_knots_12": list(gait_payload["knots_12"]),
        "gait_phase_offsets": list(gait_payload.get("phase_offsets", [0.0, 1.0 / 3.0, 2.0 / 3.0])),
        "urdf_lower_20": urdf_lo.tolist(),
        "urdf_upper_20": urdf_hi.tolist(),
        "policy_lower_12": lower12.tolist(),
        "policy_upper_12": upper12.tolist(),
        "hand_position_in_knob_frame_m": list(
            scene_meta.get("hand_position_in_knob_frame_m", scene_meta["hand_position_m"])
        ),
        "hand_quaternion_wxyz": list(scene_meta["hand_quaternion_wxyz"]),
    }
    if hand_side == "right":
        deploy_cfg["right_hand_linkage_note"] = RIGHT_HAND_SDK2_LINKAGE_NOTE
    _atomic_write_json(out_dir / "deploy_config.json", deploy_cfg)

    export_info: dict[str, Any] = {
        "npz_path": str(npz_path),
        "npz_bytes": int(npz_path.stat().st_size),
        "hand_model": A3_HAND_MODEL_V12,
        "hand_side": hand_side,
        "obs_modality": obs_modality,
        "policy_obs_dim": policy_dim,
        "critic_obs_dim": critic_dim,
        "act_dim": ACT_DIM,
        "zero_priv_leakage_diff": leak_diff,
        "numpy_vs_pytorch_max_err": max_parity_err,
        "eval_metrics": eval_metrics,
    }
    _atomic_write_json(out_dir / "export_manifest.json", export_info)

    if matrix_bundle_root is not None:
        export_info["matrix_manifest"] = update_2x2_matrix_bundle(
            matrix_bundle_root,
            obs_modality=obs_modality,
            hand_side=hand_side,
            cell_bundle_dir=out_dir,
            source_run=source_run or str(out_dir),
            eval_metrics=eval_metrics,
            force_promote=force_promote,
        )
    return export_info


def update_2x2_matrix_bundle(
    matrix_root: Path | str,
    *,
    obs_modality: str,
    hand_side: str,
    cell_bundle_dir: Path | str,
    source_run: str | None = None,
    eval_metrics: dict[str, Any] | None = None,
    force_promote: bool = False,
) -> dict[str, Any]:
    """Race-free atomic update of one `(obs_modality, hand_side)` cell under a single outer-to-inner flock!

    P1-4 fix: acquires `matrix_root/.matrix_2x2.lock` BEFORE reading prior manifest or calling
    `update_dual_hand_bundle(...)`, serializing concurrent left & right jobs cleanly.
    P0-1 non-regression guard: when `eval_metrics` carries an `eval_score` and an existing certified
    cell has a higher `eval_score`, refuses overwrite unless `force_promote=True`.
    """
    if obs_modality not in VALID_OBS_MODALITIES:
        raise ValueError(f"Invalid obs_modality={obs_modality!r}")
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}")

    root = Path(matrix_root)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".matrix_2x2.lock"
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            mpath = root / "matrix_2x2_manifest.json"
            if mpath.is_file():
                matrix_manifest = json.loads(mpath.read_text())
            else:
                matrix_manifest = {
                    "schema_version": 2,
                    "task": "a32_v12_sequential_multi_screw",
                    "hand_model": A3_HAND_MODEL_V12,
                    "sdk_version": A3_SDK_VERSION,
                    "sdk_interface_release": A3_SDK_INTERFACE_RELEASE,
                    "screw_direction": "cw_tighten",
                    "modalities": {
                        m: {
                            "subdir": m,
                            "policy_obs_dim": policy_obs_dim_for_modality(m),
                            "sides": {
                                s: {"status": "pending_retrain", "subdir": f"{m}/{s}"}
                                for s in VALID_HAND_SIDES
                            },
                        }
                        for m in VALID_OBS_MODALITIES
                    },
                }

            prev_side = matrix_manifest["modalities"][obs_modality]["sides"].get(hand_side, {})
            prev_score = prev_side.get("eval_score")
            new_score = None if eval_metrics is None else eval_metrics.get("eval_score")
            if (
                (not force_promote)
                and prev_side.get("status") == "ready"
                and prev_score is not None
                and new_score is not None
                and float(new_score) < float(prev_score)
            ):
                raise RuntimeError(
                    f"Non-regression gate blocked promotion for ({obs_modality}, {hand_side}): "
                    f"candidate eval_score={float(new_score):.3f} < existing certified {float(prev_score):.3f}. "
                    "Pass --force-promote to override."
                )

            # Call sdk_v2.update_dual_hand_bundle strictly INSIDE the outer .matrix_2x2.lock!
            mod_manifest = update_dual_hand_bundle(
                root / obs_modality,
                side=hand_side,
                bundle_dir=cell_bundle_dir,
                hand_model=A3_HAND_MODEL_V12,
                screw_direction="cw_tighten",
                obs_modality=obs_modality,
                source_run=source_run or str(cell_bundle_dir),
            )
            # Re-read/merge sibling side's eval_score verbatim while updating only the modified side!
            sides_out: dict[str, Any] = {}
            for s in VALID_HAND_SIDES:
                existing_s = matrix_manifest["modalities"][obs_modality]["sides"].get(s, {})
                entry = {
                    "status": mod_manifest["sides"][s]["status"],
                    "subdir": f"{obs_modality}/{s}",
                    "source_run": mod_manifest["sides"][s].get("source_run"),
                }
                if s == hand_side:
                    if new_score is not None:
                        entry["eval_score"] = round(float(new_score), 4)
                    if eval_metrics is not None:
                        entry["eval_metrics"] = eval_metrics
                else:
                    if "eval_score" in existing_s:
                        entry["eval_score"] = existing_s["eval_score"]
                    if "eval_metrics" in existing_s:
                        entry["eval_metrics"] = existing_s["eval_metrics"]
                sides_out[s] = entry

            matrix_manifest["modalities"][obs_modality]["sides"] = sides_out
            _atomic_write_json(mpath, matrix_manifest)
            return matrix_manifest
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def create_code_snapshot(out_dir: Path, repo_root: Path = REPO_ROOT) -> Path:
    """Create immutable source snapshot of `a32_multi_knob` + read-only `hand_v12.py`/`sdk_v2.py`/`tactile_proxy.py`."""
    snap_dir = out_dir / "code_snapshot"
    if snap_dir.exists():
        shutil.rmtree(snap_dir)
    for rel in (
        "a32_multi_knob",
        "a32_knob_sim2real/__init__.py",
        "a32_knob_sim2real/hand_v12.py",
        "a32_knob_sim2real/sdk_v2.py",
        "a32_knob_sim2real/tactile_proxy.py",
    ):
        src = repo_root / rel
        dst = snap_dir / rel
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    return snap_dir


def _worker_env(pythonpath_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["DATA_ROOT"] = str(DATA_ROOT)
    env["PYTHONPATH"] = str(pythonpath_root.resolve())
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
            raise EOFError("Multi-screw worker stdout closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class BinaryMultiScrewClient:
    """Leak-free binary-IPC worker client with stderr redirected strictly to a log file (ZERO subprocess.PIPE!)."""

    def __init__(
        self,
        scene_meta: Path,
        *,
        gait_ref: Path | None = None,
        hand_side: str,
        obs_modality: str,
        episode_seconds: float = 20.0,
        goal_turns: float = 9.0,
        dr_level: float = 0.0,
        pythonpath_root: Path | None = None,
        stderr_log_path: Path | None = None,
        wait_ready: bool = True,
    ):
        self.hand_side = hand_side
        self.obs_modality = obs_modality
        self.policy_obs_dim = policy_obs_dim_for_modality(obs_modality)
        self.critic_obs_dim = critic_obs_dim_for_modality(obs_modality)
        self.pythonpath_root = (pythonpath_root or REPO_ROOT).resolve()
        self.proc: subprocess.Popen | None = None
        self._stderr_fh = None
        self._ready = False

        if stderr_log_path is None:
            fd, tmp_log = tempfile.mkstemp(prefix="multi_screw_worker_", suffix=".stderr.log")
            os.close(fd)
            self.stderr_log_path = Path(tmp_log)
            self._owns_stderr_log = True
        else:
            self.stderr_log_path = Path(stderr_log_path)
            self.stderr_log_path.parent.mkdir(parents=True, exist_ok=True)
            self._owns_stderr_log = False

        cmd = [
            str(WORKER_PY),
            "-u",
            "-m",
            "a32_multi_knob.rl_worker_v12",
            "--scene-meta", str(scene_meta),
            "--hand-side", str(hand_side),
            "--obs-modality", str(obs_modality),
            "--episode-seconds", str(episode_seconds),
            "--goal-turns", str(goal_turns),
            "--dr-level", str(dr_level),
        ]
        if gait_ref is not None:
            cmd.extend(["--gait-ref", str(gait_ref)])

        # P1-3: Wrap open + Popen + wait_ready so FDs and child processes NEVER leak on any error!
        try:
            self._stderr_fh = self.stderr_log_path.open("wb")
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_fh,
                bufsize=0,
                env=_worker_env(self.pythonpath_root),
            )
            if wait_ready:
                self.wait_ready()
        except BaseException:
            self.close()
            raise

    def _stderr_tail(self) -> str:
        try:
            if self._stderr_fh is not None and not self._stderr_fh.closed:
                self._stderr_fh.flush()
            if self.stderr_log_path.is_file():
                return self.stderr_log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        except Exception:
            pass
        return ""

    def _require_pipes(self):
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("Worker IPC process/pipes are closed or uninitialized")
        return self.proc.stdin, self.proc.stdout

    def wait_ready(self) -> None:
        if self._ready:
            return
        _, stdout = self._require_pipes()
        try:
            magic, p_dim, c_dim, a_dim = struct.unpack("<BIII", _read_exact(stdout, 13))
            if magic != IPC_MAGIC or p_dim != self.policy_obs_dim or c_dim != self.critic_obs_dim or a_dim != ACT_DIM:
                raise RuntimeError(
                    f"Worker handshake mismatch: magic={magic:#x}, p_dim={p_dim}, c_dim={c_dim}, a_dim={a_dim}"
                )
        except BaseException as exc:
            tail = self._stderr_tail()
            self.close()
            raise RuntimeError(
                f"Worker failed startup: {exc}\n--- worker stderr ({self.stderr_log_path}) ---\n{tail}"
            ) from exc
        self._ready = True

    def set_dr_level(self, dr_level: float) -> None:
        stdin, stdout = self._require_pipes()
        stdin.write(b"D" + struct.pack("<f", float(dr_level)))
        stdin.flush()
        if _read_exact(stdout, 1) != b"\x01":
            raise RuntimeError("Unexpected DR ack")

    def query_contract(self) -> dict[str, Any]:
        stdin, stdout = self._require_pipes()
        stdin.write(b"Q")
        stdin.flush()
        (n,) = struct.unpack("<I", _read_exact(stdout, 4))
        return json.loads(_read_exact(stdout, n).decode("utf-8"))

    def send_reset(self, seed: int | None = None, yaw_deg: float | None = None) -> None:
        stdin, _ = self._require_pipes()
        seed_i = -1 if seed is None else int(seed)
        yaw_f = float("nan") if yaw_deg is None else float(yaw_deg)
        stdin.write(b"R" + struct.pack("<if", seed_i, yaw_f))
        stdin.flush()

    def recv_reset(self) -> np.ndarray:
        _, stdout = self._require_pipes()
        return np.frombuffer(_read_exact(stdout, self.critic_obs_dim * 4), dtype=np.float32).copy()

    def send_step(self, action: np.ndarray, *, full_info: bool = False) -> None:
        stdin, _ = self._require_pipes()
        act32 = np.asarray(action, dtype=np.float32).reshape(ACT_DIM)
        stdin.write((b"E" if full_info else b"S") + act32.tobytes())
        stdin.flush()

    def recv_step(self) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        _, stdout = self._require_pipes()
        obs = np.frombuffer(_read_exact(stdout, self.critic_obs_dim * 4), dtype=np.float32).copy()
        rew, term, trunc, info_len = struct.unpack("<fBBI", _read_exact(stdout, 10))
        info = json.loads(_read_exact(stdout, info_len).decode("utf-8")) if info_len > 0 else {}
        return obs, float(rew), bool(term), bool(trunc), info

    def close(self) -> None:
        # P1-3: Always terminate, reap child process, close all streams, and clean owned temp stderr log!
        try:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    if self.proc.stdin is not None and not self.proc.stdin.closed:
                        self.proc.stdin.write(b"C")
                        self.proc.stdin.flush()
                    self.proc.wait(timeout=3.0)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
                    try:
                        self.proc.wait(timeout=3.0)
                    except Exception:
                        pass
        finally:
            if self.proc is not None:
                for stream in (self.proc.stdin, self.proc.stdout):
                    if stream is not None and not stream.closed:
                        try:
                            stream.close()
                        except Exception:
                            pass
            if self._stderr_fh is not None and not self._stderr_fh.closed:
                try:
                    self._stderr_fh.close()
                except Exception:
                    pass
            if self._owns_stderr_log and self.stderr_log_path.is_file():
                try:
                    self.stderr_log_path.unlink()
                except OSError:
                    pass


class NewtonMultiScrewVecEnv(VecEnv):
    """Leak-free vectorized binary-IPC Newton/MuJoCo VecEnv with file-backed worker stderr logs."""

    def __init__(
        self,
        n_envs: int,
        scene_meta: Path,
        *,
        gait_ref: Path | None = None,
        hand_side: str,
        obs_modality: str,
        seed: int = 42,
        episode_seconds: float = 20.0,
        goal_turns: float = 9.0,
        dr_level: float = 0.0,
        pythonpath_root: Path | None = None,
        worker_log_dir: Path | None = None,
    ):
        self.hand_side = hand_side
        self.obs_modality = obs_modality
        self.policy_obs_dim = policy_obs_dim_for_modality(obs_modality)
        self.critic_obs_dim = critic_obs_dim_for_modality(obs_modality)
        obs_space = gym.spaces.Box(-20.0, 20.0, shape=(self.critic_obs_dim,), dtype=np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        super().__init__(n_envs, obs_space, act_space)

        self.base_seed = int(seed)
        self.dr_level = float(dr_level)
        self._ep_counter = np.arange(n_envs, dtype=np.int64)
        self.pythonpath_root = (pythonpath_root or REPO_ROOT).resolve()
        self.workers: list[BinaryMultiScrewClient] = []
        self._pending_actions: np.ndarray | None = None

        # P1-3: Spawn incrementally and tear down ALL spawned siblings if any worker fails!
        try:
            for i in range(n_envs):
                w = BinaryMultiScrewClient(
                    scene_meta,
                    gait_ref=gait_ref,
                    hand_side=hand_side,
                    obs_modality=obs_modality,
                    episode_seconds=episode_seconds,
                    goal_turns=goal_turns,
                    dr_level=dr_level,
                    pythonpath_root=self.pythonpath_root,
                    stderr_log_path=(worker_log_dir / f"worker_{i}.stderr.log") if worker_log_dir is not None else None,
                    wait_ready=False,
                )
                self.workers.append(w)
            for w in self.workers:
                w.wait_ready()
        except BaseException:
            self.close()
            raise

    def set_dr_level(self, dr_level: float) -> None:
        self.dr_level = float(dr_level)
        for w in self.workers:
            w.set_dr_level(self.dr_level)

    def reset(self) -> np.ndarray:
        for i, w in enumerate(self.workers):
            s = int(self.base_seed * 100003 + int(self._ep_counter[i]) * 997 + i * 31)
            self._ep_counter[i] += self.num_envs
            w.send_reset(seed=s, yaw_deg=None)
        return np.stack([w.recv_reset() for w in self.workers], axis=0)

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = np.asarray(actions, dtype=np.float32)
        for i, w in enumerate(self.workers):
            w.send_step(self._pending_actions[i], full_info=False)

    def step_wait(self):
        obs_list = []
        rews = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = []
        need_reset = []
        for i, w in enumerate(self.workers):
            obs, rew, term, trunc, info = w.recv_step()
            done = term or trunc
            rews[i] = rew
            dones[i] = done
            if done:
                info["terminal_observation"] = obs.copy()
                info["TimeLimit.truncated"] = bool(trunc and not term)
                need_reset.append(i)
            infos.append(info)
            obs_list.append(obs)
        if need_reset:
            for i in need_reset:
                s = int(self.base_seed * 100003 + int(self._ep_counter[i]) * 997 + i * 31)
                self._ep_counter[i] += self.num_envs
                self.workers[i].send_reset(seed=s, yaw_deg=None)
            for i in need_reset:
                obs_list[i] = self.workers[i].recv_reset()
        return np.stack(obs_list, axis=0), rews, dones, infos

    def close(self) -> None:
        for w in self.workers:
            w.close()
        self.workers.clear()

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        raise NotImplementedError

    def get_attr(self, attr_name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        pass

    def seed(self, seed=None):
        if seed is not None:
            self.base_seed = int(seed)
        return [self.base_seed + i for i in range(self.num_envs)]


def eval_policy_deterministic(
    model,
    vecnorm: VecNormalize,
    scene_meta: Path,
    *,
    gait_ref: Path | None,
    hand_side: str,
    obs_modality: str,
    yaws_deg: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0),
    episode_seconds: float = 12.0,
    goal_turns: float = 9.0,
    pythonpath_root: Path | None = None,
    stderr_log_path: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic held-out evaluation on a dedicated CPU worker for promotion gating (P0-1)."""
    client = BinaryMultiScrewClient(
        scene_meta,
        gait_ref=gait_ref,
        hand_side=hand_side,
        obs_modality=obs_modality,
        episode_seconds=episode_seconds,
        goal_turns=goal_turns,
        dr_level=0.0,
        pythonpath_root=pythonpath_root,
        stderr_log_path=stderr_log_path,
        wait_ready=True,
    )
    rows: list[dict[str, Any]] = []
    try:
        for idx, yd in enumerate(yaws_deg):
            client.send_reset(seed=1000 + idx, yaw_deg=yd)
            obs = client.recv_reset()
            done = False
            last_info: dict[str, Any] = {}
            while not done:
                obs_norm = vecnorm.normalize_obs(obs[None, :])
                act, _ = model.predict(obs_norm, deterministic=True)
                client.send_step(act[0], full_info=False)
                obs, _rew, term, trunc, info = client.recv_step()
                done = term or trunc
                if info:
                    last_info = info
            rows.append(last_info)
    finally:
        client.close()

    mean_turns = float(np.mean([float(r.get("net_turns", 0.0)) for r in rows])) if rows else 0.0
    mean_pct_le_4n = float(np.mean([float(r.get("pct_le_4N", 0.0)) for r in rows])) if rows else 0.0
    max_board_n = float(np.max([float(r.get("max_board_n", 0.0)) for r in rows])) if rows else 0.0
    max_neighbor_n = float(np.max([float(r.get("max_neighbor_n", 0.0)) for r in rows])) if rows else 0.0
    invalid_any = any(bool(r.get("invalid_physics", False) or r.get("over_force_abort", False)) for r in rows)
    eval_score = 10.0 * mean_turns + 0.1 * mean_pct_le_4n - 10.0 * (max_board_n + max_neighbor_n)
    return {
        "n_episodes": len(rows),
        "mean_turns": round(mean_turns, 4),
        "mean_pct_le_4N": round(mean_pct_le_4n, 2),
        "max_board_n": round(max_board_n, 4),
        "max_neighbor_n": round(max_neighbor_n, 4),
        "invalid_any": bool(invalid_any),
        "eval_score": round(eval_score, 4),
    }


def is_qualified_for_promotion(
    eval_metrics: dict[str, Any],
    *,
    min_turns: float = 4.0,
    min_pct_le_4n: float = 85.0,
    max_board_n: float = 0.5,
    max_neighbor_n: float = 0.5,
) -> tuple[bool, str]:
    """Explicit qualification gate preventing unqualified or regressed models from entering live 2x2 bundles."""
    if eval_metrics.get("invalid_any", True):
        return False, "invalid_physics_or_over_force_abort_during_eval"
    if float(eval_metrics.get("mean_turns", 0.0)) < float(min_turns):
        return False, f"mean_turns={eval_metrics.get('mean_turns')} < min_turns={min_turns}"
    if float(eval_metrics.get("mean_pct_le_4N", 0.0)) < float(min_pct_le_4n):
        return False, f"mean_pct_le_4N={eval_metrics.get('mean_pct_le_4N')} < min_pct_le_4n={min_pct_le_4n}"
    if float(eval_metrics.get("max_board_n", 99.0)) > float(max_board_n):
        return False, f"max_board_n={eval_metrics.get('max_board_n')} > {max_board_n}"
    if float(eval_metrics.get("max_neighbor_n", 99.0)) > float(max_neighbor_n):
        return False, f"max_neighbor_n={eval_metrics.get('max_neighbor_n')} > {max_neighbor_n}"
    return True, "qualified"


class DRCurriculumCallback(BaseCallback):
    """Smooth DR curriculum (0.25 -> 1.00) + run-local best-model checkpointing (NEVER touches live matrix!)."""

    def __init__(
        self,
        raw_env: NewtonMultiScrewVecEnv,
        vecnorm: VecNormalize,
        scene_meta: dict[str, Any],
        gait_payload: dict[str, Any],
        out_dir: Path,
        *,
        obs_modality: str,
        total_timesteps: int,
        save_every_updates: int = 10,
    ):
        super().__init__(verbose=0)
        self.raw_env = raw_env
        self.vecnorm = vecnorm
        self.scene_meta = scene_meta
        self.gait_payload = gait_payload
        self.out_dir = out_dir
        self.obs_modality = obs_modality
        self.total_timesteps = max(1, int(total_timesteps))
        self.save_every_updates = max(1, int(save_every_updates))
        self.updates = 0
        self.recent_returns: deque[float] = deque(maxlen=64)
        self.recent_turns: deque[float] = deque(maxlen=64)
        self.recent_le_4n: deque[float] = deque(maxlen=64)
        self.best_score = -1e9
        self.has_best = False

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "ep_return" in info and "net_turns" in info:
                self.recent_returns.append(float(info["ep_return"]))
                self.recent_turns.append(float(info["net_turns"]))
                self.recent_le_4n.append(float(info.get("pct_le_4N", 0.0)))
        return True

    def _on_rollout_end(self) -> None:
        self.updates += 1
        frac = min(1.0, float(self.num_timesteps) / float(self.total_timesteps))
        target_dr = float(np.clip(0.25 + 0.75 * min(1.0, frac / 0.65), 0.25, 1.0))
        if abs(target_dr - self.raw_env.dr_level) >= 0.05:
            self.raw_env.set_dr_level(target_dr)

        # P0-1: Require completed episodes with positive turns AND export ONLY to run-local out_dir/deploy_bundle!
        if self.updates % self.save_every_updates == 0 and len(self.recent_turns) > 0:
            mean_turns = float(np.mean(self.recent_turns))
            mean_ret = float(np.mean(self.recent_returns))
            mean_le4 = float(np.mean(self.recent_le_4n))
            score = 10.0 * mean_turns + 0.05 * mean_le4 + 0.01 * mean_ret
            if mean_turns > 0.0 and score > self.best_score:
                self.best_score = score
                self.has_best = True
                self.model.save(str(self.out_dir / "best_model"))
                self.vecnorm.save(str(self.out_dir / "best_vecnorm.pkl"))
                export_multi_screw_deploy_bundle(
                    self.model,
                    self.vecnorm,
                    self.scene_meta,
                    self.gait_payload,
                    self.out_dir / "best_deploy_bundle",
                    obs_modality=self.obs_modality,
                    matrix_bundle_root=None,  # NEVER overwrite live 2x2 matrix mid-run!
                    source_run=str(self.out_dir),
                )


def _param_vec(model) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().ravel() for p in model.policy.parameters()])


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    """End-to-end CPU smoke test verifying snapshot, updates, save/reload, zero leakage, <1e-6 parity, and atomic export."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = create_code_snapshot(out_dir)
    worker_log_dir = out_dir / "worker_logs"
    worker_log_dir.mkdir(parents=True, exist_ok=True)

    scene_meta = json.loads(args.scene_meta.read_text())
    gait_path = args.gait_ref or (args.scene_meta.parent / "tripod_gait_v12.json")
    gait_payload = json.loads(gait_path.read_text())
    hand_side = args.hand_side or str(scene_meta["hand_side"])
    obs_modality = args.obs_modality
    policy_dim = policy_obs_dim_for_modality(obs_modality)
    critic_dim = critic_obs_dim_for_modality(obs_modality)

    set_random_seed(int(args.seed))
    device = args.device
    raw_env = NewtonMultiScrewVecEnv(
        n_envs=int(args.n_envs),
        scene_meta=args.scene_meta,
        gait_ref=gait_path,
        hand_side=hand_side,
        obs_modality=obs_modality,
        seed=int(args.seed),
        episode_seconds=float(args.episode_seconds),
        goal_turns=float(args.goal_turns),
        dr_level=float(args.dr_level),
        pythonpath_root=snap_dir,
        worker_log_dir=worker_log_dir,
    )
    try:
        contract = raw_env.workers[0].query_contract()
        vec = VecNormalize(raw_env, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)
        model = PPO(
            MultiScrewAsymmetricPolicy,
            vec,
            learning_rate=3e-4,
            n_steps=int(args.n_steps),
            batch_size=min(64, int(args.n_envs) * int(args.n_steps)),
            n_epochs=2,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs={"policy_dim": policy_dim, "pi_arch": (256, 256), "vf_arch": (256, 256)},
            seed=int(args.seed),
            device=device,
            verbose=0,
        )
        t0 = time.perf_counter()
        p_before = _param_vec(model)
        rollout_steps = int(args.n_envs) * int(args.n_steps)
        model.learn(total_timesteps=rollout_steps, reset_num_timesteps=True)
        p_after = _param_vec(model)
        delta1 = float(np.linalg.norm(p_after - p_before))
        if delta1 <= 0.0 or not np.isfinite(p_after).all():
            raise RuntimeError(f"Smoke PPO update failed: delta1={delta1}")

        ckpt_path = out_dir / "smoke_policy.zip"
        vn_path = out_dir / "smoke_vecnorm.pkl"
        model.save(str(ckpt_path))
        vec.save(str(vn_path))

        probe_obs = vec.reset()
        act_orig, _ = model.predict(probe_obs, deterministic=True)
        reloaded = PPO.load(str(ckpt_path), env=vec, device=device)
        act_reload, _ = reloaded.predict(probe_obs, deterministic=True)
        reload_diff = float(np.max(np.abs(act_orig - act_reload)))
        if reload_diff != 0.0:
            raise RuntimeError(f"Save/reload action mismatch: {reload_diff}")

        p_res0 = _param_vec(reloaded)
        reloaded.learn(total_timesteps=rollout_steps, reset_num_timesteps=False)
        p_res1 = _param_vec(reloaded)
        delta2 = float(np.linalg.norm(p_res1 - p_res0))
        if delta2 <= 0.0 or not np.isfinite(p_res1).all():
            raise RuntimeError(f"Post-resume PPO update failed: delta2={delta2}")

        elapsed_s = time.perf_counter() - t0
        sps = (2.0 * rollout_steps) / max(elapsed_s, 1e-6)
        export_info = export_multi_screw_deploy_bundle(
            reloaded,
            vec,
            scene_meta,
            gait_payload,
            out_dir / "deploy_bundle",
            obs_modality=obs_modality,
            matrix_bundle_root=args.matrix_bundle_root,
            source_run=str(out_dir),
            force_promote=True,
        )
        report = {
            "mode": "smoke",
            "device": str(reloaded.device),
            "hand_side": hand_side,
            "obs_modality": obs_modality,
            "policy_obs_dim": policy_dim,
            "critic_obs_dim": critic_dim,
            "snapshot_dir": str(snap_dir),
            "worker_pythonpath_isolated": str(raw_env.workers[0].pythonpath_root) == str(snap_dir.resolve()),
            "worker_stderr_log": str(raw_env.workers[0].stderr_log_path),
            "worker_contract": contract,
            "param_delta_l2": round(delta1, 6),
            "reload_action_diff": reload_diff,
            "resume_param_delta_l2": round(delta2, 6),
            "zero_priv_leakage_diff": export_info["zero_priv_leakage_diff"],
            "numpy_vs_pytorch_max_err": export_info["numpy_vs_pytorch_max_err"],
            "elapsed_s": round(elapsed_s, 2),
            "measured_sps": round(sps, 1),
            "deploy_bundle_dir": str(out_dir / "deploy_bundle"),
            "pass": True,
        }
        _atomic_write_json(out_dir / "smoke_report.json", report)
        return report
    finally:
        raw_env.close()


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    """Train Asymmetric PPO on CPU/GPU with isolated candidate bundle export and gated promotion (P0-1)."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = create_code_snapshot(out_dir)
    worker_log_dir = out_dir / "worker_logs"
    worker_log_dir.mkdir(parents=True, exist_ok=True)

    scene_meta = json.loads(args.scene_meta.read_text())
    gait_path = args.gait_ref or (args.scene_meta.parent / "tripod_gait_v12.json")
    gait_payload = json.loads(gait_path.read_text())
    hand_side = args.hand_side or str(scene_meta["hand_side"])
    obs_modality = args.obs_modality
    policy_dim = policy_obs_dim_for_modality(obs_modality)

    set_random_seed(int(args.seed))
    raw_env = NewtonMultiScrewVecEnv(
        n_envs=int(args.n_envs),
        scene_meta=args.scene_meta,
        gait_ref=gait_path,
        hand_side=hand_side,
        obs_modality=obs_modality,
        seed=int(args.seed),
        episode_seconds=float(args.episode_seconds),
        goal_turns=float(args.goal_turns),
        dr_level=0.25,
        pythonpath_root=snap_dir,
        worker_log_dir=worker_log_dir,
    )
    try:
        vec = VecNormalize(raw_env, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)
        model = PPO(
            MultiScrewAsymmetricPolicy,
            vec,
            learning_rate=3e-4,
            n_steps=int(args.n_steps),
            batch_size=256,
            n_epochs=6,
            gamma=0.992,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.003,
            target_kl=0.03,
            policy_kwargs={"policy_dim": policy_dim, "pi_arch": (256, 256), "vf_arch": (256, 256)},
            seed=int(args.seed),
            device=args.device,
            verbose=1,
        )
        model.set_logger(configure(str(out_dir / "tb_logs"), ["stdout", "csv"]))
        cb = DRCurriculumCallback(
            raw_env,
            vec,
            scene_meta,
            gait_payload,
            out_dir,
            obs_modality=obs_modality,
            total_timesteps=int(args.total_timesteps),
            save_every_updates=int(args.save_every_updates),
        )
        t0 = time.perf_counter()
        model.learn(total_timesteps=int(args.total_timesteps), callback=cb)
        elapsed_s = time.perf_counter() - t0
        sps = float(args.total_timesteps) / max(elapsed_s, 1e-6)

        model.save(str(out_dir / "final_model"))
        vec.save(str(out_dir / "final_vecnorm.pkl"))

        # P0-1: Deterministically evaluate final_model AND best_model (if saved), choose winner!
        vec.training = False
        vec.norm_reward = False
        final_eval = eval_policy_deterministic(
            model,
            vec,
            args.scene_meta,
            gait_ref=gait_path,
            hand_side=hand_side,
            obs_modality=obs_modality,
            episode_seconds=min(float(args.episode_seconds), 12.0),
            goal_turns=float(args.goal_turns),
            pythonpath_root=snap_dir,
            stderr_log_path=worker_log_dir / "eval_final.stderr.log",
        )
        chosen_model = model
        chosen_vec = vec
        chosen_eval = final_eval
        chosen_label = "final_model"

        best_zip = out_dir / "best_model.zip"
        best_vn_p = out_dir / "best_vecnorm.pkl"
        if cb.has_best and best_zip.is_file() and best_vn_p.is_file():
            best_vec = VecNormalize.load(str(best_vn_p), raw_env)
            best_vec.training = False
            best_vec.norm_reward = False
            best_model = PPO.load(str(best_zip), env=best_vec, device=args.device)
            best_eval = eval_policy_deterministic(
                best_model,
                best_vec,
                args.scene_meta,
                gait_ref=gait_path,
                hand_side=hand_side,
                obs_modality=obs_modality,
                episode_seconds=min(float(args.episode_seconds), 12.0),
                goal_turns=float(args.goal_turns),
                pythonpath_root=snap_dir,
                stderr_log_path=worker_log_dir / "eval_best.stderr.log",
            )
            if float(best_eval["eval_score"]) >= float(final_eval["eval_score"]):
                chosen_model = best_model
                chosen_vec = best_vec
                chosen_eval = best_eval
                chosen_label = "best_model"

        qualified, qual_reason = is_qualified_for_promotion(
            chosen_eval,
            min_turns=float(args.min_promote_turns),
            min_pct_le_4n=float(args.min_promote_pct_le_4n),
        )
        promote_target = None
        if args.matrix_bundle_root is not None and bool(args.promote_to_matrix) and (qualified or bool(args.force_promote)):
            promote_target = args.matrix_bundle_root

        export_info = export_multi_screw_deploy_bundle(
            chosen_model,
            chosen_vec,
            scene_meta,
            gait_payload,
            out_dir / "deploy_bundle",
            obs_modality=obs_modality,
            matrix_bundle_root=promote_target,
            source_run=str(out_dir),
            eval_metrics=chosen_eval,
            force_promote=bool(args.force_promote),
        )
        summary = {
            "mode": "train",
            "device": str(chosen_model.device),
            "hand_side": hand_side,
            "obs_modality": obs_modality,
            "total_timesteps": int(args.total_timesteps),
            "elapsed_s": round(elapsed_s, 2),
            "measured_sps": round(sps, 1),
            "chosen_checkpoint": chosen_label,
            "eval_metrics": chosen_eval,
            "qualified_for_promotion": bool(qualified),
            "qualification_reason": qual_reason,
            "promoted_to_matrix": promote_target is not None,
            "export_info": export_info,
        }
        _atomic_write_json(out_dir / "train_summary.json", summary)
        return summary
    finally:
        raw_env.close()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Asymmetric PPO trainer/smoke for A3.2_v1.2 sequential multi-screw (2x2 matrix).")
    p.add_argument("--mode", choices=("smoke", "train"), default="smoke")
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--gait-ref", type=Path, default=None)
    p.add_argument("--hand-side", choices=VALID_HAND_SIDES, default=None)
    p.add_argument("--obs-modality", choices=VALID_OBS_MODALITIES, default=MODALITY_NO_TACTILE)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--matrix-bundle-root", type=Path, default=None)
    p.add_argument("--promote-to-matrix", action="store_true", help="Allow gated promotion into --matrix-bundle-root.")
    p.add_argument("--force-promote", action="store_true", help="Override qualification/non-regression promotion gate.")
    p.add_argument("--min-promote-turns", type=float, default=4.0)
    p.add_argument("--min-promote-pct-le-4n", type=float, default=85.0)
    p.add_argument("--n-envs", type=int, default=2)
    p.add_argument("--n-steps", type=int, default=32)
    p.add_argument("--total-timesteps", type=int, default=1500000)
    p.add_argument("--episode-seconds", type=float, default=20.0)
    p.add_argument("--goal-turns", type=float, default=9.0)
    p.add_argument("--dr-level", type=float, default=0.5)
    p.add_argument("--save-every-updates", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    res = run_smoke(args) if args.mode == "smoke" else run_train(args)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

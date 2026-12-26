"""Asymmetric Actor-Critic PPO training, smoke verification, and 2x2 (`left`/`right` x `no_tactile`/`with_tactile`) export for Demo 1.

Reuses `a32_knob_sim2real.{hand_v12,sdk_v2}` (including `update_dual_hand_bundle` / `validate_dual_hand_bundle` under
`fcntl.flock` + `os.replace`, preserving opposite-side `source_run` and blocking chiral left->right CW mirror fabrication)
with zero `robot_sim` dependency.

Worker subprocess hygiene:
  - Worker stderr is NEVER attached to `subprocess.PIPE` (eliminating 64 KB pipe-buffer deadlocks on multi-hour GPU runs);
    every worker redirects stderr to a persistent log file under `<out_dir>/worker_logs/` (or temp file for standalone
    clients) and surfaces the log tail automatically on startup or runtime failure.
"""

from __future__ import annotations

import argparse
from collections import deque
import fcntl
import hashlib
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
    ChiralityViolationError,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    VALID_HAND_SIDES,
    update_dual_hand_bundle,
    validate_dual_hand_bundle,
)
from a32_screwdriver_reorient.env_reorient import (
    ACT_DIM,
    CRITIC_OBS_DIM,
    OBS_MODALITY_NO_TACTILE,
    OBS_MODALITY_WITH_TACTILE,
    POLICY_OBS_DIM,
    PRIV_OBS_DIM,
    SDK2_TOUCH_FUN_ACK,
    SDK2_TOUCH_FUN_CMD,
    SDK2_TOUCH_FUN_DATA,
    SDK2_TOUCH_MODE_COMBINED,
    SDK2_TOUCH_MODE_FORCE,
    SDK2_TOUCH_SLOT_NAMES,
    SDK2_TOUCH_SLOT_NUM,
    TACTILE_CALIBRATION_DR_RANGES,
    TACTILE_PROXY_DIM,
    VALID_OBS_MODALITIES,
    obs_dims_for_modality,
    validate_obs_modality,
)
from a32_screwdriver_reorient.rl_worker_reorient import IPC_MAGIC
from a32_screwdriver_reorient.scene_reorient import (
    STAGE1_LIFT_Z_M,
    STAGE1_PITCH_DELTA_RAD,
    TOOL_GEOMETRY_DR_RANGES,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = DEFAULT_DATA_ROOT
WORKER_PY = DATA_ROOT / "platform-migration" / "env-ae4adf9-mjcf" / "bin" / "python"
DEFAULT_SCENE_META = DATA_ROOT / "platform-migration" / "a32-screwdriver-reorient" / "scene_left" / "scene_meta.json"


class ReorientAsymmetricMlpExtractor(nn.Module):
    """Dual-branch MLP extractor where Actor strictly slices `features[:, :policy_dim]` and Critic sees full obs."""

    def __init__(
        self,
        feature_dim: int,
        *,
        policy_dim: int = POLICY_OBS_DIM,
        pi_arch: tuple[int, ...] = (256, 256),
        vf_arch: tuple[int, ...] = (256, 256),
    ):
        super().__init__()
        expected_critic_dim = int(policy_dim) + PRIV_OBS_DIM
        if int(feature_dim) != expected_critic_dim:
            raise ValueError(
                f"Expected feature_dim={expected_critic_dim} (policy_dim={policy_dim} + priv={PRIV_OBS_DIM}), "
                f"got {feature_dim}"
            )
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
        # HARD SLICE: impossible for any privileged channel (>= policy_dim) to enter the Actor.
        return self.policy_net(features[:, : self.policy_dim])

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)


class ReorientAsymmetricActorCriticPolicy(ActorCriticPolicy):
    """SB3 ActorCriticPolicy with strict deployable Actor (`148D` no_tactile or `172D` with_tactile) & privileged Critic."""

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


def _require_nonbool_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Expected non-bool int for {name}, got {val!r} ({type(val).__name__})")
    return int(val)


def _require_finite_nonbool_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Expected finite non-bool float for {name}, got {val!r} ({type(val).__name__})")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Expected finite float for {name}, got {val!r}")
    return f


def _npz_weights_identical(left_npz: Path, right_npz: Path) -> bool:
    if hashlib.sha256(left_npz.read_bytes()).hexdigest() == hashlib.sha256(right_npz.read_bytes()).hexdigest():
        return True
    with np.load(left_npz, allow_pickle=False) as dl, np.load(right_npz, allow_pickle=False) as dr:
        keys_l, keys_r = sorted(dl.files), sorted(dr.files)
        if keys_l != keys_r or not keys_l:
            return False
        return all(np.array_equal(dl[k], dr[k]) for k in keys_l)


def check_publish_qualification(
    *,
    stage_mode: str,
    best_success_rate: float,
    best_pct_le_4n: float,
    n_episodes: int,
    min_publish_success_rate: float = 0.50,
    min_publish_pct_le4n: float = 0.90,
    min_publish_episodes: int = 16,
    allow_stage2_publish: bool = False,
) -> tuple[bool, str]:
    """Strict qualification gate preventing unqualified, 0%-success, or stage2_only runs from overwriting live bundles."""
    sr = _require_finite_nonbool_float(best_success_rate, "best_success_rate")
    p4 = _require_finite_nonbool_float(best_pct_le_4n, "best_pct_le_4n")
    min_sr = _require_finite_nonbool_float(min_publish_success_rate, "min_publish_success_rate")
    min_p4 = _require_finite_nonbool_float(min_publish_pct_le4n, "min_publish_pct_le4n")
    n_ep = _require_nonbool_int(n_episodes, "n_episodes")
    min_ep = _require_nonbool_int(min_publish_episodes, "min_publish_episodes")
    if stage_mode not in ("full", "stage2_only"):
        return False, f"invalid stage_mode={stage_mode!r}"
    if stage_mode != "full" and not allow_stage2_publish:
        return False, f"stage_mode={stage_mode!r} requires --allow-stage2-publish to publish to shared bundle"
    if n_ep < min_ep:
        return False, f"insufficient completed episodes ({n_ep} < {min_ep})"
    if sr < min_sr or (min_sr > 0.0 and sr <= 0.0):
        return False, f"best_success_rate={sr:.4f} < min_publish_success_rate={min_sr:.4f}"
    if p4 < min_p4:
        return False, f"best_pct_le_4n={p4:.4f} < min_publish_pct_le4n={min_p4:.4f}"
    return True, "qualified"


def verify_zero_privilege_leakage(model, *, policy_dim: int | None = None) -> float:
    """Verify randomizing all `PRIV_OBS_DIM` privileged channels causes EXACTLY 0.0 change in Actor action output."""
    pdim = int(model.policy.mlp_extractor.policy_dim) if policy_dim is None else int(policy_dim)
    rng = np.random.default_rng(12345)
    actor_in = rng.normal(0.0, 1.0, size=(16, pdim)).astype(np.float32)
    priv_a = np.zeros((16, PRIV_OBS_DIM), dtype=np.float32)
    priv_b = rng.normal(0.0, 50.0, size=(16, PRIV_OBS_DIM)).astype(np.float32)
    obs_a = np.concatenate([actor_in, priv_a], axis=1)
    obs_b = np.concatenate([actor_in, priv_b], axis=1)
    with torch.no_grad():
        t_a = torch.as_tensor(obs_a, device=model.device)
        t_b = torch.as_tensor(obs_b, device=model.device)
        act_a = model.policy._predict(t_a, deterministic=True).cpu().numpy()
        act_b = model.policy._predict(t_b, deterministic=True).cpu().numpy()
    if not (np.isfinite(act_a).all() and np.isfinite(act_b).all()):
        raise RuntimeError("Non-finite Actor output detected during privilege leakage verification!")
    max_diff = float(np.max(np.abs(act_a - act_b)))
    if (not math.isfinite(max_diff)) or max_diff != 0.0:
        raise RuntimeError(f"PRIVILEGE LEAKAGE DETECTED! Actor diff={max_diff} when privileged obs changed!")
    return max_diff


class PureNumpyReorientActor:
    """Zero-PyTorch pure-NumPy deployment Actor (`148D` no_tactile or `172D` with_tactile -> `20D`)."""

    def __init__(self, weights_npz: Path | str):
        with np.load(weights_npz, allow_pickle=False) as z:
            self.policy_obs_dim = int(z["policy_obs_dim"])
            self.act_dim = int(z["act_dim"])
            self.obs_modality = (
                str(z["obs_modality"].item())
                if "obs_modality" in z.files
                else (OBS_MODALITY_WITH_TACTILE if self.policy_obs_dim > POLICY_OBS_DIM else OBS_MODALITY_NO_TACTILE)
            )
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

    def __call__(self, actor_obs: np.ndarray) -> np.ndarray:
        x = np.asarray(actor_obs, dtype=np.float32).reshape(self.policy_obs_dim)
        x = np.clip((x - self.obs_mean) * self.obs_inv_std, -self.clip_obs, self.clip_obs)
        h0 = np.tanh(self._layernorm(self.w0 @ x + self.b0, self.ln0_w, self.ln0_b, self.ln0_eps))
        h1 = np.tanh(self._layernorm(self.w1 @ h0 + self.b1, self.ln1_w, self.ln1_b, self.ln1_eps))
        return np.clip(self.w_out @ h1 + self.b_out, -1.0, 1.0)


def export_reorient_deploy_actor(
    model,
    vecnorm: VecNormalize,
    out_dir: Path,
    *,
    obs_modality: str = OBS_MODALITY_NO_TACTILE,
) -> dict[str, Any]:
    """Export standalone pure-NumPy Actor bundle with 0.0 privilege leakage and PyTorch parity check."""
    mod = validate_obs_modality(obs_modality)
    pdim, priv_dim, _ = obs_dims_for_modality(mod)
    out_dir.mkdir(parents=True, exist_ok=True)
    leak = verify_zero_privilege_leakage(model, policy_dim=pdim)

    policy: ReorientAsymmetricActorCriticPolicy = model.policy
    if int(policy.mlp_extractor.policy_dim) != pdim:
        raise ValueError(
            f"Policy dim mismatch: model has policy_dim={policy.mlp_extractor.policy_dim}, "
            f"obs_modality={mod!r} expects {pdim}"
        )

    obs_mean = np.asarray(vecnorm.obs_rms.mean[:pdim], dtype=np.float32)
    obs_var = np.asarray(vecnorm.obs_rms.var[:pdim], dtype=np.float32)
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
        raise TypeError("Unexpected policy_net architecture; expected Linear->LayerNorm->Tanh->Linear->LayerNorm->Tanh")
    act_lin = policy.action_net
    if not isinstance(act_lin, nn.Linear):
        raise TypeError(f"Expected nn.Linear action_net, got {type(act_lin).__name__}")

    weights = {
        "obs_modality": np.array(mod),
        "policy_obs_dim": np.array(pdim, dtype=np.int32),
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
    test_actor_in = rng.normal(0.0, 1.0, size=(16, pdim)).astype(np.float32)
    test_full = np.concatenate([test_actor_in, np.zeros((16, priv_dim), dtype=np.float32)], axis=1)
    norm_full = vecnorm.normalize_obs(test_full)
    with torch.no_grad():
        t_in = torch.as_tensor(norm_full, device=model.device)
        pt_out = np.clip(model.policy._predict(t_in, deterministic=True).cpu().numpy(), -1.0, 1.0)
    np_out = np.stack([np_actor(test_actor_in[i]) for i in range(16)], axis=0)
    if not (np.isfinite(pt_out).all() and np.isfinite(np_out).all()):
        raise RuntimeError("Non-finite action output detected during PyTorch vs Pure-NumPy Actor parity check!")
    max_parity_err = float(np.max(np.abs(pt_out - np_out)))
    if (not math.isfinite(max_parity_err)) or max_parity_err > 1e-4:
        raise RuntimeError(f"Pure-NumPy Actor parity mismatch: {max_parity_err}")

    info = {
        "npz_path": str(npz_path),
        "npz_bytes": int(npz_path.stat().st_size),
        "obs_modality": mod,
        "policy_obs_dim": pdim,
        "tactile_obs_dim": TACTILE_PROXY_DIM if mod == OBS_MODALITY_WITH_TACTILE else 0,
        "act_dim": ACT_DIM,
        "zero_priv_leakage_diff": leak,
        "numpy_vs_pytorch_max_err": max_parity_err,
    }
    (out_dir / "export_manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def write_reorient_deploy_config(
    scene_meta: dict[str, Any],
    out_dir: Path,
    *,
    stage_mode: str = "full",
    obs_modality: str = OBS_MODALITY_NO_TACTILE,
) -> Path:
    """Write `SDK 2.0.0` deployment config with 2x2 modality contract, wrist contract, and right-hand linkage guard."""
    if stage_mode not in ("full", "stage2_only"):
        raise ValueError(f"Invalid stage_mode={stage_mode!r}; expected 'full' or 'stage2_only'")
    mod = validate_obs_modality(obs_modality)
    pdim, _, _ = obs_dims_for_modality(mod)
    hand = load_hand_from_scene_meta(scene_meta)
    urdf_lo = hand.limits[:, 0].astype(np.float64)
    urdf_hi = hand.limits[:, 1].astype(np.float64)
    sdk_lo = np.maximum(urdf_lo, SDK2_SAFE_LOWER_RAD_20)
    sdk_hi = np.minimum(urdf_hi, SDK2_SAFE_UPPER_RAD_20)
    hand_side = str(scene_meta.get("hand_side", ""))
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r} in scene_meta; expected one of {VALID_HAND_SIDES}")
    ws = scene_meta.get("physics", {}).get("stage1_wrist", {})
    cfg: dict[str, Any] = {
        "task": "demo1_ph2_screwdriver_inhand_reorient",
        "hand_model": str(scene_meta.get("hand_model", A3_HAND_MODEL_V12)),
        "hand_side": hand_side,
        "sdk_version": A3_SDK_VERSION,
        "sdk_interface_release": A3_SDK_INTERFACE_RELEASE,
        "screw_direction": str(scene_meta.get("handoff_target_screw_direction", "cw_tighten")),
        "stage_mode": stage_mode,
        "obs_modality": mod,
        "control_hz": 50.0,
        "policy_obs_dim": pdim,
        "proprio_obs_dim": POLICY_OBS_DIM,
        "tactile_obs_dim": TACTILE_PROXY_DIM if mod == OBS_MODALITY_WITH_TACTILE else 0,
        "act_dim": ACT_DIM,
        "open_clear_q_rad": scene_meta["open_clear_q_rad"],
        "stage1_q_rad": scene_meta["stage1_q_rad"],
        "stage2_q_rad": scene_meta["stage2_q_rad"],
        "urdf_lower_20": urdf_lo.tolist(),
        "urdf_upper_20": urdf_hi.tolist(),
        "sdk2_lower_20": sdk_lo.tolist(),
        "sdk2_upper_20": sdk_hi.tolist(),
        "stage1_wrist_contract": {
            "include_stage1_wrist": bool(stage_mode == "full"),
            "joints": ["wrist_z", "wrist_pitch"],
            "wrist_yaw_rad_allowed": 0.0,
            "bounds_lo": ws.get("bounds_lo", [-0.020, -0.200]),
            "bounds_hi": ws.get("bounds_hi", [0.300, 0.800]),
            "lift_z_target_m": float(ws.get("lift_z_target_m", STAGE1_LIFT_Z_M)),
            "pitch_target_rad": float(ws.get("pitch_target_rad", STAGE1_PITCH_DELTA_RAD)),
            "rates": ws.get("rates", [0.22, 1.20]),
            "stage2_wrist_frozen": True,
        },
        "tool_geometry_dr_ranges": {k: list(v) for k, v in TOOL_GEOMETRY_DR_RANGES.items()},
        "tactile_contract": {
            "obs_modality": mod,
            "requires_skin_tactile_channel": bool(mod == OBS_MODALITY_WITH_TACTILE),
            "sdk2_touch_slot_num": SDK2_TOUCH_SLOT_NUM,
            "sdk2_touch_slot_names": list(SDK2_TOUCH_SLOT_NAMES),
            "sdk2_fun_touch_data": hex(SDK2_TOUCH_FUN_DATA),
            "sdk2_fun_touch_ack": hex(SDK2_TOUCH_FUN_ACK),
            "sdk2_fun_touch_cmd": hex(SDK2_TOUCH_FUN_CMD),
            "sdk2_mode_force": hex(SDK2_TOUCH_MODE_FORCE),
            "sdk2_mode_combined": hex(SDK2_TOUCH_MODE_COMBINED),
            "calibration_dr_ranges": dict(TACTILE_CALIBRATION_DR_RANGES),
            "non_skin_note": "setTouchIqFeed (FUN 0x12 / CAN 0x212) is motor touch-key IQ feedforward, NOT skin tactile.",
        },
        "handoff_thresholds": scene_meta["handoff_thresholds"],
    }
    if hand_side == "right":
        cfg["right_hand_linkage_note"] = RIGHT_HAND_SDK2_LINKAGE_NOTE
    p = out_dir / "deploy_config.json"
    p.write_text(json.dumps(cfg, indent=2) + "\n")
    return p


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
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


def _prevalidate_candidate_side_bundle(
    bdir: Path,
    *,
    obs_modality: str,
    side: str,
    screw_direction: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pre-validate candidate bundle completely BEFORE copying any bytes into a shared manifest root."""
    cfg_path = bdir / "deploy_config.json"
    npz_path = bdir / "actor_policy_weights.npz"
    em_path = bdir / "export_manifest.json"
    for req in (cfg_path, npz_path, em_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required bundle file before publish: {req}")

    cfg = json.loads(cfg_path.read_text())
    if cfg.get("hand_model") != A3_HAND_MODEL_V12:
        raise ValueError(f"Strict A3.2_v1.2 policy required; got hand_model={cfg.get('hand_model')!r}")
    if cfg.get("sdk_version") != A3_SDK_VERSION:
        raise ValueError(f"Strict SDK {A3_SDK_VERSION} required; got sdk_version={cfg.get('sdk_version')!r}")
    if cfg.get("hand_side") != side:
        raise ChiralityViolationError(
            f"Side mismatch before publish: bundle {bdir} declares hand_side={cfg.get('hand_side')!r}, expected {side!r}"
        )
    if cfg.get("screw_direction") != screw_direction:
        raise ChiralityViolationError(
            f"Screw direction mismatch before publish: expected {screw_direction!r}, got {cfg.get('screw_direction')!r}"
        )
    cfg_mod = cfg.get("obs_modality")
    if not isinstance(cfg_mod, str) or cfg_mod != obs_modality:
        raise ValueError(
            f"Modality mismatch: bundle {bdir} declares obs_modality={cfg_mod!r}, cannot package into {obs_modality!r}"
        )
    pdim_exp, _, _ = obs_dims_for_modality(obs_modality)
    cfg_pdim = _require_nonbool_int(cfg.get("policy_obs_dim"), "deploy_config.policy_obs_dim")
    if cfg_pdim != pdim_exp:
        raise ValueError(f"policy_obs_dim mismatch in {cfg_path}: expected {pdim_exp}, got {cfg_pdim}")

    em = json.loads(em_path.read_text())
    leak = _require_finite_nonbool_float(em.get("zero_priv_leakage_diff"), "export_manifest.zero_priv_leakage_diff")
    if leak != 0.0:
        raise ValueError(f"Refusing to publish bundle with non-zero privilege leakage: {leak}")
    if "obs_modality" in em and em["obs_modality"] != obs_modality:
        raise ValueError(f"export_manifest.json obs_modality={em['obs_modality']!r} != {obs_modality!r}")
    if "policy_obs_dim" in em:
        em_pdim = _require_nonbool_int(em["policy_obs_dim"], "export_manifest.policy_obs_dim")
        if em_pdim != pdim_exp:
            raise ValueError(f"export_manifest.json policy_obs_dim={em_pdim} != expected {pdim_exp}")

    # Verify exported weights are finite and match expected policy_obs_dim before touching shared dir.
    with np.load(npz_path, allow_pickle=False) as z:
        w_pdim = int(z["policy_obs_dim"])
        if w_pdim != pdim_exp:
            raise ValueError(f"Weights policy_obs_dim={w_pdim} != expected {pdim_exp}")
        for k in ("obs_mean", "obs_var", "w0", "b0", "ln0_w", "ln0_b", "w1", "b1", "ln1_w", "ln1_b", "w_out", "b_out"):
            if k not in z.files or not np.isfinite(z[k]).all():
                raise ValueError(f"Invalid or non-finite weight array {k!r} in {npz_path}")
    return cfg, em


def update_2x2_modality_manifest(
    output_root: Path | str,
    *,
    obs_modality: str,
    side: str,
    bundle_dir: Path | str,
    hand_model: str = A3_HAND_MODEL_V12,
    screw_direction: str = "cw_tighten",
    source_run: str | None = None,
) -> dict[str, Any]:
    """Concurrency-safe 2x2 (`{no_tactile,with_tactile}` x `{left,right}`) bundle packager.

    Runs full chirality, leakage, modality, and weight-integrity pre-checks BEFORE copying any files into the
    shared target directory so a rejected update can NEVER clobber an existing ready sibling policy.
    """
    mod = validate_obs_modality(obs_modality)
    if side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid side={side!r}; expected one of {VALID_HAND_SIDES}")
    bdir = Path(bundle_dir)
    _prevalidate_candidate_side_bundle(bdir, obs_modality=mod, side=side, screw_direction=screw_direction)

    out = Path(output_root)
    out.mkdir(parents=True, exist_ok=True)
    lock_path = out / ".modality_2x2_manifest.lock"
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            dual_dir = out / mod
            # Pre-check existing sibling weights & SHA-256 BEFORE copying any bytes into dual_dir/<side>!
            if (dual_dir / "dual_hand_manifest.json").is_file():
                validate_dual_hand_bundle(
                    dual_dir,
                    require_both_ready=False,
                    expected_screw_direction=screw_direction,
                    expected_obs_modality=mod,
                )
            other_side = "right" if side == "left" else "left"
            other_npz = dual_dir / other_side / "actor_policy_weights.npz"
            if other_npz.is_file() and _npz_weights_identical(bdir / "actor_policy_weights.npz", other_npz):
                raise ChiralityViolationError(
                    f"Pre-publish chirality guard: candidate {side} weights are identical to existing {other_side} "
                    f"weights in {dual_dir}; aborting before modifying any files on disk."
                )

            update_dual_hand_bundle(
                dual_dir,
                side=side,
                bundle_dir=bdir,
                hand_model=hand_model,
                obs_modality=mod,
                screw_direction=screw_direction,
                source_run=source_run,
            )
            modalities_entry: dict[str, Any] = {}
            for m_name in VALID_OBS_MODALITIES:
                m_dir = out / m_name
                if (m_dir / "dual_hand_manifest.json").is_file():
                    dm = validate_dual_hand_bundle(
                        m_dir,
                        require_both_ready=False,
                        expected_screw_direction=screw_direction,
                        expected_obs_modality=m_name,
                    )
                    sides_summary = {
                        s: {
                            "status": dm["sides"][s]["status"],
                            "subdir": f"{m_name}/{dm['sides'][s]['subdir']}",
                            "source_run": dm["sides"][s].get("source_run"),
                        }
                        for s in VALID_HAND_SIDES
                    }
                else:
                    sides_summary = {
                        s: {"status": "pending_retrain", "subdir": f"{m_name}/{s}", "source_run": None}
                        for s in VALID_HAND_SIDES
                    }
                pdim, _, _ = obs_dims_for_modality(m_name)
                modalities_entry[m_name] = {
                    "subdir": m_name,
                    "policy_obs_dim": pdim,
                    "dual_hand_manifest": f"{m_name}/dual_hand_manifest.json",
                    "sides": sides_summary,
                }

            manifest_2x2 = {
                "schema_version": 1,
                "retention_matrix": "2x2_left_right_x_no_tactile_with_tactile",
                "hand_model": hand_model,
                "sdk_version": A3_SDK_VERSION,
                "sdk_interface_release": A3_SDK_INTERFACE_RELEASE,
                "screw_direction": screw_direction,
                "right_hand_linkage_note": RIGHT_HAND_SDK2_LINKAGE_NOTE,
                "modalities": modalities_entry,
            }
            _atomic_write_json(out / "modality_2x2_manifest.json", manifest_2x2)
            return manifest_2x2
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def validate_2x2_modality_manifest(
    bundle_root: Path | str,
    *,
    require_all_four_ready: bool = False,
    expected_screw_direction: str = "cw_tighten",
) -> dict[str, Any]:
    """Validate a 2x2 (`no_tactile`/`with_tactile` x `left`/`right`) bundle root & all ready dual-hand sub-bundles."""
    root = Path(bundle_root)
    mpath = root / "modality_2x2_manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Missing modality_2x2_manifest.json in {root}")
    manifest = json.loads(mpath.read_text())
    if manifest.get("hand_model") != A3_HAND_MODEL_V12:
        raise ValueError(f"Expected hand_model={A3_HAND_MODEL_V12!r}, got {manifest.get('hand_model')!r}")
    if manifest.get("sdk_version") != A3_SDK_VERSION:
        raise ValueError(f"Expected sdk_version={A3_SDK_VERSION!r}, got {manifest.get('sdk_version')!r}")

    modalities = manifest.get("modalities", {})
    for mod in VALID_OBS_MODALITIES:
        if mod not in modalities:
            raise ValueError(f"modality_2x2_manifest.json missing modality {mod!r}")
        m_entry = modalities[mod]
        m_dir = root / m_entry["subdir"]
        if (m_dir / "dual_hand_manifest.json").is_file():
            dm = validate_dual_hand_bundle(
                m_dir,
                require_both_ready=require_all_four_ready,
                expected_screw_direction=expected_screw_direction,
                expected_obs_modality=mod,
            )
            pdim_exp, _, _ = obs_dims_for_modality(mod)
            for s in VALID_HAND_SIDES:
                if dm["sides"][s]["status"] == "ready":
                    sdir = m_dir / dm["sides"][s]["subdir"]
                    cfg = json.loads((sdir / "deploy_config.json").read_text())
                    cfg_mod = cfg.get("obs_modality")
                    if not isinstance(cfg_mod, str) or cfg_mod != mod:
                        raise ValueError(
                            f"Cross-modality mismatch in {sdir}: expected {mod!r}, got {cfg_mod!r}"
                        )
                    cfg_pdim = _require_nonbool_int(cfg.get("policy_obs_dim"), f"{sdir}/deploy_config.policy_obs_dim")
                    if cfg_pdim != pdim_exp:
                        raise ValueError(
                            f"policy_obs_dim mismatch in {sdir}: expected {pdim_exp}, got {cfg_pdim}"
                        )
                    em_path = sdir / "export_manifest.json"
                    if not em_path.is_file():
                        raise FileNotFoundError(f"Missing required export_manifest.json in {sdir}")
                    em = json.loads(em_path.read_text())
                    leak = _require_finite_nonbool_float(
                        em.get("zero_priv_leakage_diff"), f"{sdir}/export_manifest.zero_priv_leakage_diff"
                    )
                    if leak != 0.0:
                        raise ValueError(f"Non-zero privilege leakage in {sdir}: {leak}")
                    if "obs_modality" in em and em["obs_modality"] != mod:
                        raise ValueError(f"export_manifest.json obs_modality={em['obs_modality']!r} != {mod!r}")
        elif require_all_four_ready:
            raise ValueError(f"Modality {mod!r} has not been trained yet (require_all_four_ready=True)")
    return manifest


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
    """Zero-overhead binary-IPC client for `a32_screwdriver_reorient.rl_worker_reorient`.

    Worker stderr is redirected to a persistent log file (NEVER `subprocess.PIPE`, eliminating the 64 KB pipe-buffer
    deadlock risk on long GPU training runs) and tailed automatically into exceptions on worker crashes.
    """

    def __init__(
        self,
        scene_meta: Path,
        *,
        stage_mode: str = "full",
        obs_modality: str = OBS_MODALITY_NO_TACTILE,
        eval_bucket: str | None = None,
        episode_seconds: float = 12.0,
        dr_level: float = 0.0,
        pythonpath_root: Path | None = None,
        stderr_log_path: Path | str | None = None,
        wait_ready: bool = True,
    ):
        self.obs_modality = validate_obs_modality(obs_modality)
        self.policy_obs_dim, self.priv_obs_dim, self.critic_obs_dim = obs_dims_for_modality(self.obs_modality)
        self.pythonpath_root = (pythonpath_root or REPO_ROOT).resolve()

        if stderr_log_path is not None:
            self.stderr_log_path = Path(stderr_log_path)
            self.stderr_log_path.parent.mkdir(parents=True, exist_ok=True)
            self._owns_temp_stderr_log = False
        else:
            fd, tmp_log = tempfile.mkstemp(prefix="a32_reorient_worker_", suffix=".stderr.log")
            os.close(fd)
            self.stderr_log_path = Path(tmp_log)
            self._owns_temp_stderr_log = True

        self._stderr_fh = self.stderr_log_path.open("ab")
        self.proc = None

        cmd = [
            str(WORKER_PY),
            "-u",
            "-m",
            "a32_screwdriver_reorient.rl_worker_reorient",
            "--scene-meta", str(scene_meta),
            "--stage-mode", str(stage_mode),
            "--obs-modality", str(self.obs_modality),
            "--episode-seconds", str(episode_seconds),
            "--dr-level", str(dr_level),
        ]
        if eval_bucket is not None:
            cmd.extend(["--eval-bucket", str(eval_bucket)])

        try:
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_fh,
                bufsize=0,
                env=_worker_env(self.pythonpath_root),
            )
        except BaseException:
            if self._stderr_fh is not None and not self._stderr_fh.closed:
                try:
                    self._stderr_fh.close()
                except Exception:
                    pass
            if self._owns_temp_stderr_log:
                try:
                    self.stderr_log_path.unlink(missing_ok=True)
                except Exception:
                    pass
            raise

        self._ready = False
        if wait_ready:
            try:
                self.wait_ready()
            except BaseException:
                self.close()
                raise

    def _require_stdin(self):
        if self.proc is None or self.proc.stdin is None or self.proc.stdin.closed:
            raise RuntimeError("Reorient worker stdin is unavailable or closed")
        return self.proc.stdin

    def _require_stdout(self):
        if self.proc is None or self.proc.stdout is None or self.proc.stdout.closed:
            raise RuntimeError("Reorient worker stdout is unavailable or closed")
        return self.proc.stdout

    def _stderr_snippet(self, max_bytes: int = 4000) -> str:
        try:
            if self._stderr_fh is not None and not self._stderr_fh.closed:
                self._stderr_fh.flush()
            if self.stderr_log_path.is_file():
                data = self.stderr_log_path.read_bytes()
                return data[-max_bytes:].decode("utf-8", errors="replace")
        except Exception:
            pass
        return ""

    def _read_exact_or_crash(self, n: int, context: str) -> bytes:
        stdout = self._require_stdout()
        try:
            return _read_exact(stdout, n)
        except Exception as exc:
            try:
                if self.proc is not None:
                    self.proc.wait(timeout=2.0)
            except Exception:
                pass
            tail = self._stderr_snippet()
            raise RuntimeError(
                f"Reorient worker failed during {context}: {exc} "
                f"(exit={self.proc.poll() if self.proc is not None else 'none'}, log={self.stderr_log_path})\n"
                f"--- worker stderr tail ---\n{tail}"
            ) from exc

    def wait_ready(self) -> None:
        if self._ready:
            return
        magic, obs_dim, act_dim = struct.unpack("<BII", self._read_exact_or_crash(9, "startup handshake"))
        if magic != IPC_MAGIC or obs_dim != self.critic_obs_dim or act_dim != ACT_DIM:
            raise RuntimeError(
                f"Worker handshake mismatch: magic={magic:#x}, obs={obs_dim} (expected {self.critic_obs_dim}), act={act_dim}"
            )
        self._ready = True

    def set_dr_level(self, dr_level: float) -> None:
        stdin = self._require_stdin()
        stdin.write(b"D" + struct.pack("<f", float(dr_level)))
        stdin.flush()
        if self._read_exact_or_crash(1, "set_dr_level") != b"\x01":
            raise RuntimeError("Unexpected DR ack")

    def set_eval_bucket(self, eval_bucket: str | None) -> None:
        stdin = self._require_stdin()
        b = b"" if eval_bucket is None else str(eval_bucket).encode("utf-8")
        stdin.write(b"B" + struct.pack("<I", len(b)) + b)
        stdin.flush()
        if self._read_exact_or_crash(1, "set_eval_bucket") != b"\x01":
            raise RuntimeError("Unexpected eval_bucket ack")

    def query_contract(self) -> dict[str, Any]:
        stdin = self._require_stdin()
        stdin.write(b"Q")
        stdin.flush()
        (n,) = struct.unpack("<I", self._read_exact_or_crash(4, "query_contract header"))
        return json.loads(self._read_exact_or_crash(n, "query_contract payload").decode("utf-8"))

    def send_reset(self, seed: int | None = None) -> None:
        stdin = self._require_stdin()
        seed_i = -1 if seed is None else int(seed)
        stdin.write(b"R" + struct.pack("<i", seed_i))
        stdin.flush()

    def recv_reset(self) -> np.ndarray:
        raw = self._read_exact_or_crash(self.critic_obs_dim * 4, "recv_reset")
        return np.frombuffer(raw, dtype=np.float32).copy()

    def send_step(self, action: np.ndarray, *, full_info: bool = False) -> None:
        stdin = self._require_stdin()
        act32 = np.asarray(action, dtype=np.float32).reshape(ACT_DIM)
        stdin.write((b"E" if full_info else b"S") + act32.tobytes())
        stdin.flush()

    def recv_step(self) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs_bytes = self._read_exact_or_crash(self.critic_obs_dim * 4, "recv_step obs")
        obs = np.frombuffer(obs_bytes, dtype=np.float32).copy()
        rew, term, trunc, info_len = struct.unpack("<fBBI", self._read_exact_or_crash(10, "recv_step meta"))
        info = (
            json.loads(self._read_exact_or_crash(info_len, "recv_step info").decode("utf-8"))
            if info_len > 0
            else {}
        )
        return obs, float(rew), bool(term), bool(trunc), info

    def close(self) -> None:
        try:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    if self.proc.stdin is not None and not self.proc.stdin.closed:
                        self.proc.stdin.write(b"C")
                        self.proc.stdin.flush()
                    self.proc.wait(timeout=3.0)
                except Exception:
                    self.proc.kill()
                    self.proc.wait()
        finally:
            streams = [self._stderr_fh]
            if self.proc is not None:
                streams.extend([self.proc.stdin, self.proc.stdout])
            for stream in streams:
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except Exception:
                        pass
            if self._owns_temp_stderr_log:
                try:
                    self.stderr_log_path.unlink(missing_ok=True)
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
        obs_modality: str = OBS_MODALITY_NO_TACTILE,
        episode_seconds: float = 12.0,
        dr_level: float = 0.0,
        pythonpath_root: Path | None = None,
        log_dir: Path | str | None = None,
    ):
        self.obs_modality = validate_obs_modality(obs_modality)
        self.policy_obs_dim, self.priv_obs_dim, self.critic_obs_dim = obs_dims_for_modality(self.obs_modality)
        obs_space = gym.spaces.Box(-20.0, 20.0, shape=(self.critic_obs_dim,), dtype=np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        super().__init__(num_envs, obs_space, act_space)
        self.dr_level = float(dr_level)
        self._seed = int(seed)
        self.pythonpath_root = (pythonpath_root or REPO_ROOT).resolve()
        self.log_dir = Path(log_dir) if log_dir is not None else None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self.workers: list[BinaryReorientClient] = []
        try:
            for i in range(num_envs):
                self.workers.append(
                    BinaryReorientClient(
                        scene_meta,
                        stage_mode=stage_mode,
                        obs_modality=self.obs_modality,
                        episode_seconds=episode_seconds,
                        dr_level=dr_level,
                        pythonpath_root=self.pythonpath_root,
                        stderr_log_path=(self.log_dir / f"worker_{i:02d}.stderr.log") if self.log_dir is not None else None,
                        wait_ready=False,
                    )
                )
            for w in self.workers:
                w.wait_ready()
        except BaseException:
            self.close()
            raise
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
    """Ramps tool-geometry/CoM/pose/friction/tactile DR 0.25 -> 1.00, logs progress, and checkpoints latest/best."""

    def __init__(
        self,
        *,
        raw_vec: NewtonReorientVecEnv,
        vecnorm: VecNormalize,
        out_dir: Path,
        scene_meta: dict[str, Any],
        stage_mode: str,
        obs_modality: str,
        total_timesteps: int,
        save_every_updates: int = 8,
    ):
        super().__init__(verbose=0)
        self.raw_vec = raw_vec
        self.vecnorm = vecnorm
        self.out_dir = out_dir
        self.scene_meta = scene_meta
        self.stage_mode = stage_mode
        self.obs_modality = validate_obs_modality(obs_modality)
        self.total_timesteps = int(total_timesteps)
        self.save_every_updates = int(save_every_updates)
        self.updates = 0
        self.best_score = -1e9
        self.best_sr = 0.0
        self.best_pct_le_4n = 0.0
        self.total_completed_episodes = 0
        self.start_wall = time.time()
        self.recent_ep: deque[dict[str, Any]] = deque(maxlen=64)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "success" in info and "axis_err_deg" in info:
                self.recent_ep.append(info)
                self.total_completed_episodes += 1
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
        elapsed_s = max(time.time() - self.start_wall, 1e-6)
        elapsed = elapsed_s / 60.0
        sps = float(self.num_timesteps) / elapsed_s
        score = 100.0 * sr + 25.0 * s2 + 20.0 * p4 - 0.25 * min_ax
        if math.isfinite(sr) and sr > self.best_sr:
            self.best_sr = sr
        if math.isfinite(p4) and p4 > self.best_pct_le_4n:
            self.best_pct_le_4n = p4
        print(
            f"[upd={self.updates:03d} steps={self.num_timesteps:7d} {elapsed:5.1f}m sps={sps:6.1f} mod={self.obs_modality} DR={self.raw_vec.dr_level:.2f}] "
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
            export_reorient_deploy_actor(self.model, self.vecnorm, deploy_dir, obs_modality=self.obs_modality)
            write_reorient_deploy_config(
                self.scene_meta, deploy_dir, stage_mode=self.stage_mode, obs_modality=self.obs_modality
            )


def _resolve_device(req: str) -> str:
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False!")
    return req


def _flat_policy_params(model) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().ravel() for p in model.policy.parameters()]).astype(np.float64)


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    """Asymmetric Actor-Critic PPO smoke: leakage==0.0 + non-zero grad + 0.0 reload diff + finite resume + NumPy parity."""
    device = _resolve_device(args.device)
    obs_modality = validate_obs_modality(getattr(args, "obs_modality", OBS_MODALITY_NO_TACTILE))
    policy_dim, _, critic_dim = obs_dims_for_modality(obs_modality)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.scene_meta.read_text())
    set_random_seed(args.seed)
    snap_dir = create_code_snapshot(out_dir)
    worker_log_dir = out_dir / "worker_logs"

    raw_vec = NewtonReorientVecEnv(
        args.n_envs,
        args.scene_meta,
        seed=args.seed,
        stage_mode=args.stage_mode,
        obs_modality=obs_modality,
        episode_seconds=args.episode_seconds,
        dr_level=0.5,
        pythonpath_root=snap_dir,
        log_dir=worker_log_dir,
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
            policy_kwargs={"policy_dim": policy_dim, "pi_arch": (256, 256), "vf_arch": (256, 256)},
            device=device,
            seed=args.seed,
            verbose=0,
        )
        leak0 = verify_zero_privilege_leakage(model, policy_dim=policy_dim)
        theta_before = _flat_policy_params(model)
        t_learn0 = time.perf_counter()
        smoke_learn_steps = args.n_envs * args.n_steps * 2
        model.learn(total_timesteps=smoke_learn_steps, progress_bar=False)
        learn_wall_s = max(time.perf_counter() - t_learn0, 1e-6)
        learn_sps = float(smoke_learn_steps) / learn_wall_s
        theta_after = _flat_policy_params(model)
        param_delta_l2 = float(np.linalg.norm(theta_after - theta_before))
        if not np.isfinite(theta_after).all() or param_delta_l2 <= 0.0:
            raise RuntimeError(
                f"Smoke PPO update invalid: finite={bool(np.isfinite(theta_after).all())}, delta_l2={param_delta_l2}"
            )
        leak1 = verify_zero_privilege_leakage(model, policy_dim=policy_dim)

        probe_obs = np.random.default_rng(321).normal(0.0, 1.0, size=(8, critic_dim)).astype(np.float32)
        with torch.no_grad():
            act_before_save = model.policy._predict(
                torch.as_tensor(probe_obs, device=model.device), deterministic=True
            ).cpu().numpy()

        ckpt = out_dir / "smoke_model.zip"
        vn_p = out_dir / "smoke_vecnorm.pkl"
        model.save(str(ckpt))
        vecnorm.save(str(vn_p))

        raw_vec2 = NewtonReorientVecEnv(
            args.n_envs,
            args.scene_meta,
            seed=args.seed + 1,
            stage_mode=args.stage_mode,
            obs_modality=obs_modality,
            episode_seconds=args.episode_seconds,
            dr_level=1.0,
            pythonpath_root=snap_dir,
            log_dir=out_dir / "worker_logs_resume",
        )
        vecnorm2 = VecNormalize.load(str(vn_p), raw_vec2)
        try:
            model2 = PPO.load(str(ckpt), env=vecnorm2, device=device)
            with torch.no_grad():
                act_after_reload = model2.policy._predict(
                    torch.as_tensor(probe_obs, device=model2.device), deterministic=True
                ).cpu().numpy()
            reload_action_max_diff = float(np.max(np.abs(act_after_reload - act_before_save)))
            if reload_action_max_diff != 0.0:
                raise RuntimeError(f"Save/reload action mismatch: {reload_action_max_diff}")

            theta_pre_resume = _flat_policy_params(model2)
            model2.learn(total_timesteps=args.n_envs * args.n_steps, reset_num_timesteps=False, progress_bar=False)
            theta_post_resume = _flat_policy_params(model2)
            resume_delta_l2 = float(np.linalg.norm(theta_post_resume - theta_pre_resume))
            if not np.isfinite(theta_post_resume).all() or resume_delta_l2 <= 0.0:
                raise RuntimeError(
                    f"Smoke resume update invalid: finite={bool(np.isfinite(theta_post_resume).all())}, delta_l2={resume_delta_l2}"
                )
            leak2 = verify_zero_privilege_leakage(model2, policy_dim=policy_dim)
            deploy_dir = out_dir / "smoke_deploy"
            export_info = export_reorient_deploy_actor(model2, vecnorm2, deploy_dir, obs_modality=obs_modality)
            write_reorient_deploy_config(meta, deploy_dir, stage_mode=args.stage_mode, obs_modality=obs_modality)
        finally:
            vecnorm2.close()

        summary = {
            "mode": "smoke",
            "device": device,
            "cuda_device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "hand_side": str(meta["hand_side"]),
            "stage_mode": args.stage_mode,
            "obs_modality": obs_modality,
            "policy_obs_dim": policy_dim,
            "critic_obs_dim": critic_dim,
            "worker_pythonpath": str(raw_vec.pythonpath_root),
            "worker_log_dir": str(worker_log_dir),
            "code_snapshot": str(snap_dir),
            "param_delta_l2": param_delta_l2,
            "learn_sps": round(learn_sps, 2),
            "reload_action_max_diff": reload_action_max_diff,
            "resume_delta_l2": resume_delta_l2,
            "all_params_finite": True,
            "zero_priv_leakage_before_after_reload": [leak0, leak1, leak2],
            "export": export_info,
            "pass": True,
        }
        (out_dir / "smoke_report.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
        print(f"DEMO 1 REORIENT ASYMMETRIC PPO SMOKE PASSED ({meta['hand_side']} / {obs_modality})!", flush=True)
        return summary
    finally:
        vecnorm.close()


def run_train(args: argparse.Namespace) -> None:
    device = _resolve_device(args.device)
    obs_modality = validate_obs_modality(getattr(args, "obs_modality", OBS_MODALITY_NO_TACTILE))
    policy_dim, _, critic_dim = obs_dims_for_modality(obs_modality)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.scene_meta.read_text())
    set_random_seed(args.seed)
    snap_dir = create_code_snapshot(out_dir)
    worker_log_dir = out_dir / "worker_logs"

    raw_vec = NewtonReorientVecEnv(
        args.n_envs,
        args.scene_meta,
        seed=args.seed,
        stage_mode=args.stage_mode,
        obs_modality=obs_modality,
        episode_seconds=args.episode_seconds,
        dr_level=0.25,
        pythonpath_root=snap_dir,
        log_dir=worker_log_dir,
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
            if int(model.policy.mlp_extractor.policy_dim) != policy_dim:
                raise ValueError(
                    f"--init-model has policy_dim={model.policy.mlp_extractor.policy_dim}, "
                    f"but --obs-modality {obs_modality!r} requires {policy_dim}"
                )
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
                policy_kwargs={
                    "policy_dim": policy_dim,
                    "pi_arch": (256, 256),
                    "vf_arch": (256, 256),
                    "log_std_init": -1.2,
                },
                device=device,
                seed=args.seed,
                verbose=0,
            )

        verify_zero_privilege_leakage(model, policy_dim=policy_dim)
        model.set_logger(configure(str(out_dir / "tb"), ["csv"]))
        run_meta = {
            "scene_meta": str(args.scene_meta),
            "scene_sha256": meta["scene_sha256"],
            "hand_model": str(meta["hand_model"]),
            "hand_side": str(meta["hand_side"]),
            "stage_mode": args.stage_mode,
            "obs_modality": obs_modality,
            "episode_seconds": args.episode_seconds,
            "n_envs": args.n_envs,
            "n_steps": args.n_steps,
            "total_timesteps": args.total_timesteps,
            "seed": args.seed,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "device": device,
            "cuda_device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "code_snapshot": str(snap_dir),
            "worker_log_dir": str(worker_log_dir),
            "policy_obs_dim": policy_dim,
            "critic_obs_dim": critic_dim,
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
            obs_modality=obs_modality,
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
            export_reorient_deploy_actor(model, vecnorm, out_dir / "deploy_bundle", obs_modality=obs_modality)
            write_reorient_deploy_config(
                meta, out_dir / "deploy_bundle", stage_mode=args.stage_mode, obs_modality=obs_modality
            )

        side = str(meta["hand_side"])
        qualified, qual_reason = check_publish_qualification(
            stage_mode=args.stage_mode,
            best_success_rate=cb.best_sr,
            best_pct_le_4n=cb.best_pct_le_4n,
            n_episodes=cb.total_completed_episodes,
            min_publish_success_rate=float(args.min_publish_success_rate),
            min_publish_pct_le4n=float(args.min_publish_pct_le4n),
            min_publish_episodes=int(args.min_publish_episodes),
            allow_stage2_publish=bool(args.allow_stage2_publish),
        )
        published_target = None
        if args.modality_2x2_root is not None or args.dual_bundle_root is not None:
            if not qualified:
                print(
                    f"Skipping live bundle publish ({qual_reason}); candidate bundle retained safely at {out_dir / 'deploy_bundle'}",
                    flush=True,
                )
            elif args.modality_2x2_root is not None:
                mroot = Path(args.modality_2x2_root)
                update_2x2_modality_manifest(
                    mroot,
                    obs_modality=obs_modality,
                    side=side,
                    bundle_dir=out_dir / "deploy_bundle",
                    hand_model=str(meta.get("hand_model", A3_HAND_MODEL_V12)),
                    screw_direction=str(meta.get("handoff_target_screw_direction", "cw_tighten")),
                    source_run=str(out_dir),
                )
                published_target = str(mroot / "modality_2x2_manifest.json")
                print(f"Atomically updated 2x2 modality bundle at {published_target}", flush=True)
            else:
                droot = Path(args.dual_bundle_root)
                _prevalidate_candidate_side_bundle(
                    out_dir / "deploy_bundle",
                    obs_modality=obs_modality,
                    side=side,
                    screw_direction=str(meta.get("handoff_target_screw_direction", "cw_tighten")),
                )
                update_dual_hand_bundle(
                    droot,
                    side=side,
                    bundle_dir=out_dir / "deploy_bundle",
                    hand_model=str(meta.get("hand_model", A3_HAND_MODEL_V12)),
                    obs_modality=obs_modality,
                    screw_direction=str(meta.get("handoff_target_screw_direction", "cw_tighten")),
                    source_run=str(out_dir),
                )
                published_target = str(droot / "dual_hand_manifest.json")
                print(f"Atomically updated dual-hand bundle at {published_target}", flush=True)

        train_summary = {
            "hand_side": side,
            "stage_mode": args.stage_mode,
            "obs_modality": obs_modality,
            "best_success_rate": round(cb.best_sr, 4),
            "best_pct_le_4n": round(cb.best_pct_le_4n, 4),
            "total_completed_episodes": cb.total_completed_episodes,
            "qualified_for_publish": qualified,
            "qualification_reason": qual_reason,
            "published_target": published_target,
            "candidate_bundle_dir": str(out_dir / "deploy_bundle"),
        }
        (out_dir / "train_summary.json").write_text(json.dumps(train_summary, indent=2) + "\n")
        print("DEMO 1 TRAINING COMPLETE!", flush=True)
    finally:
        vecnorm.close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Demo 1 PH2 screwdriver reorientation Asymmetric PPO trainer & smoke.")
    p.add_argument("--mode", choices=["smoke", "train"], required=True)
    p.add_argument("--scene-meta", type=Path, default=DEFAULT_SCENE_META)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--stage-mode", choices=["full", "stage2_only"], default="full")
    p.add_argument("--obs-modality", choices=list(VALID_OBS_MODALITIES), default=OBS_MODALITY_NO_TACTILE)
    p.add_argument("--device", choices=["cpu", "auto", "cuda"], default="cpu")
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
    p.add_argument("--modality-2x2-root", type=Path, default=None)
    p.add_argument("--min-publish-success-rate", type=float, default=0.50)
    p.add_argument("--min-publish-pct-le4n", type=float, default=0.90)
    p.add_argument("--min-publish-episodes", type=int, default=16)
    p.add_argument("--allow-stage2-publish", action="store_true")
    args = p.parse_args(argv)
    if args.mode == "smoke":
        run_smoke(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()

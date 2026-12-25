"""Asymmetric Actor-Critic PPO policy for SB3 + standalone zero-dependency pure-NumPy/ONNX Actor exporter.

Architecture guarantee (cryptographically auditable):
  - Flat observation vector `obs` has shape `(critic_dim,) = [actor_obs (policy_dim) | priv_obs (43D)]`:
      * `no_tactile`: `policy_dim = 197` (pure proprioception), `critic_dim = 240`.
      * `with_tactile`: `policy_dim = 233` (`197D proprio + 36D SDK 2.0.0 kFunTouchData skin proxy`), `critic_dim = 276`.
  - Actor (`policy_net` + `action_net`) STRICTLY slices `obs[:, :policy_dim]`.
  - Critic (`value_net` + `value_head`) receives ALL `critic_dim` floats (`actor_obs + priv_obs`) during training only.
  - Exported deployment artifact (`actor_policy_weights.npz` + optional `actor_policy.onnx`) contains ONLY the
    Actor weights and the first `policy_dim` VecNormalize running statistics -> zero privileged channels, zero SB3/PyTorch needed!
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import VecNormalize

from a32_knob_sim2real.gait_math import (
    ACT_DIM,
    POLICY_OBS_DIM,
    PRIV_OBS_DIM,
    obs_dims_for_modality,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    TACTILE_FEATURE_DIM,
    TactileDRParams,
    apply_tactile_dr,
    verify_no_tactile_zero_leakage,
)


def _require_strict_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-bool integer, got {value!r}")
    return int(value)


class AsymmetricMlpExtractor(nn.Module):
    """Dual-branch MLP extractor where Actor strictly sees `features[:, :policy_dim]` and Critic sees full `features`."""

    def __init__(
        self,
        feature_dim: int,
        *,
        policy_dim: int = POLICY_OBS_DIM,
        pi_arch: tuple[int, ...] = (256, 256),
        vf_arch: tuple[int, ...] = (256, 256),
    ):
        super().__init__()
        self.policy_dim = _require_strict_int(policy_dim, "policy_dim")
        self.critic_dim = _require_strict_int(feature_dim, "feature_dim")
        expected_critic = self.policy_dim + PRIV_OBS_DIM
        if self.critic_dim != expected_critic:
            raise ValueError(
                f"Expected feature_dim={expected_critic} (policy_dim={self.policy_dim} + priv={PRIV_OBS_DIM}), "
                f"got {self.critic_dim}"
            )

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
        # HARD SLICE: mathematically impossible for any privileged channel (>= policy_dim) to enter the Actor!
        return self.policy_net(features[:, :self.policy_dim])

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)


class AsymmetricActorCriticPolicy(ActorCriticPolicy):
    """SB3 ActorCriticPolicy with strict deployable Actor (`no_tactile` 197D or `with_tactile` 233D) and privileged Critic."""

    def __init__(self, *args: Any, policy_dim: int = POLICY_OBS_DIM, **kwargs: Any):
        self._policy_dim = _require_strict_int(policy_dim, "policy_dim")
        self._pi_arch = tuple(kwargs.pop("pi_arch", (256, 256)))
        self._vf_arch = tuple(kwargs.pop("vf_arch", (256, 256)))
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = AsymmetricMlpExtractor(
            self.features_dim,
            policy_dim=self._policy_dim,
            pi_arch=self._pi_arch,
            vf_arch=self._vf_arch,
        )


def verify_zero_privilege_leakage(model, device: str = "cpu") -> float:
    """Cryptographic sanity check: randomizing all 43 privileged channels must yield EXACTLY 0.0 Actor diff."""
    policy_dim = int(model.policy.mlp_extractor.policy_dim)
    critic_dim = int(model.policy.mlp_extractor.critic_dim)
    priv_dim = critic_dim - policy_dim
    assert priv_dim == PRIV_OBS_DIM, f"Unexpected privileged obs dim: {priv_dim} != {PRIV_OBS_DIM}"
    rng = np.random.default_rng(999)
    actor_in = rng.normal(0.0, 1.0, size=(16, policy_dim)).astype(np.float32)
    priv_a = np.zeros((16, priv_dim), dtype=np.float32)
    priv_b = rng.normal(0.0, 50.0, size=(16, priv_dim)).astype(np.float32)
    obs_a = np.concatenate([actor_in, priv_a], axis=1)
    obs_b = np.concatenate([actor_in, priv_b], axis=1)
    with torch.no_grad():
        t_a = torch.as_tensor(obs_a, device=model.device)
        t_b = torch.as_tensor(obs_b, device=model.device)
        act_a = model.policy._predict(t_a, deterministic=True).cpu().numpy()
        act_b = model.policy._predict(t_b, deterministic=True).cpu().numpy()
    if not (np.isfinite(act_a).all() and np.isfinite(act_b).all()):
        raise RuntimeError("NON-FINITE ACTOR OUTPUT DETECTED during zero-privilege leakage check!")
    max_diff = float(np.max(np.abs(act_a - act_b)))
    if not (math.isfinite(max_diff) and max_diff == 0.0):
        raise RuntimeError(f"PRIVILEGE LEAKAGE DETECTED! Actor changed by {max_diff} when privileged obs changed!")
    return max_diff


class StandaloneActorModule(nn.Module):
    """Self-contained PyTorch Actor (normalization + MLP + clip) for ONNX/TorchScript export."""

    def __init__(self, policy: AsymmetricActorCriticPolicy, obs_mean: np.ndarray, obs_var: np.ndarray, eps: float, clip_obs: float):
        super().__init__()
        self.policy_dim = int(policy.mlp_extractor.policy_dim)
        self.register_buffer("obs_mean", torch.as_tensor(obs_mean[:self.policy_dim], dtype=torch.float32))
        self.register_buffer("obs_inv_std", torch.as_tensor(1.0 / np.sqrt(obs_var[:self.policy_dim] + eps), dtype=torch.float32))
        self.clip_obs = float(clip_obs)
        self.policy_net = copy.deepcopy(policy.mlp_extractor.policy_net).cpu().eval()
        self.action_net = copy.deepcopy(policy.action_net).cpu().eval()

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        x = torch.clamp((actor_obs - self.obs_mean) * self.obs_inv_std, -self.clip_obs, self.clip_obs)
        h = self.policy_net(x)
        return torch.clamp(self.action_net(h), -1.0, 1.0)


def export_deploy_actor(
    model,
    vecnorm: VecNormalize,
    out_dir: Path,
    *,
    export_onnx: bool = True,
    obs_modality: str | None = None,
) -> dict:
    """Export pure-NumPy `.npz` (+ optional `.onnx` & `.pt`) Actor bundle (`no_tactile` 197D or `with_tactile` 233D)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    priv_leak = verify_zero_privilege_leakage(model)

    policy: AsymmetricActorCriticPolicy = model.policy
    policy_dim = int(policy.mlp_extractor.policy_dim)
    critic_dim = int(policy.mlp_extractor.critic_dim)
    if obs_modality is None:
        if policy_dim == POLICY_OBS_DIM:
            resolved_modality = MODALITY_NO_TACTILE
        elif policy_dim == POLICY_OBS_DIM + TACTILE_FEATURE_DIM:
            resolved_modality = MODALITY_WITH_TACTILE
        else:
            raise ValueError(f"Unsupported policy_dim={policy_dim} for dual-modality export")
    else:
        exp_p, exp_c = obs_dims_for_modality(obs_modality)
        if (policy_dim, critic_dim) != (exp_p, exp_c):
            raise ValueError(
                f"Model dims ({policy_dim}, {critic_dim}) do not match obs_modality={obs_modality!r} "
                f"expected ({exp_p}, {exp_c})"
            )
        resolved_modality = obs_modality

    obs_mean = np.asarray(vecnorm.obs_rms.mean[:policy_dim], dtype=np.float32)
    obs_var = np.asarray(vecnorm.obs_rms.var[:policy_dim], dtype=np.float32)
    eps = float(vecnorm.epsilon)
    clip_obs = float(vecnorm.clip_obs)

    # Extract sequential layers: [Linear0, LayerNorm0, Tanh, Linear1, LayerNorm1, Tanh] + action_net Linear
    seq = list(policy.mlp_extractor.policy_net)
    assert isinstance(seq[0], nn.Linear) and isinstance(seq[1], nn.LayerNorm)
    assert isinstance(seq[3], nn.Linear) and isinstance(seq[4], nn.LayerNorm)
    act_lin = policy.action_net
    assert isinstance(act_lin, nn.Linear)

    weights = {
        "policy_obs_dim": np.array(policy_dim, dtype=np.int32),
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

    # Verify pure-NumPy forward matches PyTorch Actor strictly to < 1e-6!
    from a32_knob_sim2real.deploy_real_hand import PureNumpyActor
    np_actor = PureNumpyActor(npz_path)

    rng = np.random.default_rng(77)
    test_actor = rng.normal(0.0, 1.0, size=(32, policy_dim)).astype(np.float32)
    test_full = np.concatenate([test_actor, np.zeros((32, critic_dim - policy_dim), dtype=np.float32)], axis=1)
    norm_full = vecnorm.normalize_obs(test_full)
    ref_standalone = StandaloneActorModule(policy, obs_mean, obs_var, eps, clip_obs)
    with torch.no_grad():
        pt_out = ref_standalone(torch.as_tensor(test_actor, dtype=torch.float32)).numpy()
        t_live = torch.as_tensor(norm_full, device=model.device)
        pt_live_out = np.clip(model.policy._predict(t_live, deterministic=True).cpu().numpy(), -1.0, 1.0)
    np_out = np.stack([np_actor(test_actor[i]) for i in range(32)], axis=0)
    if not (np.isfinite(pt_out).all() and np.isfinite(pt_live_out).all() and np.isfinite(np_out).all()):
        raise RuntimeError("Non-finite output detected during Pure-NumPy vs PyTorch Actor parity check!")
    max_parity_err = float(np.max(np.abs(pt_out - np_out)))
    live_parity_err = float(np.max(np.abs(pt_live_out - np_out)))
    if not (math.isfinite(max_parity_err) and max_parity_err < 1e-6):
        raise RuntimeError(f"Pure-NumPy Actor parity mismatch (must be finite < 1e-6): {max_parity_err:.3e}")
    if not (math.isfinite(live_parity_err) and live_parity_err < 1e-5):
        raise RuntimeError(f"Pure-NumPy vs live-device PyTorch Actor mismatch (must be finite < 1e-5): {live_parity_err:.3e}")

    no_tactile_leak = None
    if resolved_modality == MODALITY_NO_TACTILE:
        t_a = apply_tactile_dr(np.zeros(6, dtype=np.float64), dr_params=TactileDRParams.nominal())
        t_b = apply_tactile_dr(np.ones(6, dtype=np.float64), dr_params=TactileDRParams.nominal())
        no_tactile_leak = verify_no_tactile_zero_leakage(
            lambda p_obs, _tf: np_actor(p_obs),
            test_actor[0],
            t_a,
            t_b,
        )

    info = {
        "npz_path": str(npz_path),
        "npz_bytes": int(npz_path.stat().st_size),
        "obs_modality": resolved_modality,
        "policy_obs_dim": policy_dim,
        "critic_obs_dim": critic_dim,
        "tactile_feature_dim": policy_dim - POLICY_OBS_DIM,
        "act_dim": ACT_DIM,
        "zero_priv_leakage_diff": float(priv_leak),
        "no_tactile_leakage_diff": no_tactile_leak,
        "numpy_vs_pytorch_max_err": max_parity_err,
        "numpy_vs_live_device_max_err": live_parity_err,
        "onnx_path": None,
        "torchscript_path": None,
    }

    # Export TorchScript (on deepcopy so live CUDA training policy is NEVER moved off GPU!)
    standalone = ref_standalone
    dummy = torch.zeros((1, policy_dim), dtype=torch.float32)
    ts_path = out_dir / "actor_policy_torchscript.pt"
    traced = torch.jit.trace(standalone, dummy)
    traced.save(str(ts_path))
    info["torchscript_path"] = str(ts_path)

    if export_onnx:
        try:
            onnx_path = out_dir / "actor_policy.onnx"
            in_name = "proprio_obs_197" if policy_dim == POLICY_OBS_DIM else f"actor_obs_{policy_dim}"
            torch.onnx.export(
                standalone,
                dummy,
                str(onnx_path),
                input_names=[in_name],
                output_names=["action_13"],
                opset_version=14,
                dynamic_axes={in_name: {0: "batch"}, "action_13": {0: "batch"}},
            )
            info["onnx_path"] = str(onnx_path)
        except Exception as exc:
            info["onnx_error"] = str(exc)

    (out_dir / "export_manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    return info

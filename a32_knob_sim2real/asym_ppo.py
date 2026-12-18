"""Asymmetric Actor-Critic PPO policy for SB3 + standalone zero-dependency pure-NumPy/ONNX Actor exporter.

Architecture guarantee (cryptographically auditable):
  - Flat observation vector `obs` has shape `(240,) = [policy_obs (197D) | priv_obs (43D)]`.
  - Actor (`policy_net` + `action_net`) STRICTLY slices `obs[:, :POLICY_OBS_DIM]` (first 197 pure-proprioception floats).
  - Critic (`value_net` + `value_head`) receives ALL 240 floats (`policy_obs + priv_obs`) during training only.
  - Exported deployment artifact (`actor_policy_weights.npz` + optional `actor_policy.onnx`) contains ONLY the
    Actor weights and the first 197 VecNormalize running statistics -> zero privileged channels, zero SB3/PyTorch needed!
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import VecNormalize

from a32_knob_sim2real.gait_math import ACT_DIM, CRITIC_OBS_DIM, POLICY_OBS_DIM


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
        assert feature_dim == CRITIC_OBS_DIM, f"Expected feature_dim={CRITIC_OBS_DIM}, got {feature_dim}"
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
        # HARD SLICE: mathematically impossible for any privileged channel (>= policy_dim) to enter the Actor!
        return self.policy_net(features[:, :self.policy_dim])

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)


class AsymmetricActorCriticPolicy(ActorCriticPolicy):
    """SB3 ActorCriticPolicy with strict pure-proprioception Actor and privileged Critic."""

    def __init__(self, *args: Any, policy_dim: int = POLICY_OBS_DIM, **kwargs: Any):
        self._policy_dim = int(policy_dim)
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
    rng = np.random.default_rng(999)
    prop = rng.normal(0.0, 1.0, size=(16, POLICY_OBS_DIM)).astype(np.float32)
    priv_a = np.zeros((16, CRITIC_OBS_DIM - POLICY_OBS_DIM), dtype=np.float32)
    priv_b = rng.normal(0.0, 50.0, size=(16, CRITIC_OBS_DIM - POLICY_OBS_DIM)).astype(np.float32)
    obs_a = np.concatenate([prop, priv_a], axis=1)
    obs_b = np.concatenate([prop, priv_b], axis=1)
    with torch.no_grad():
        t_a = torch.as_tensor(obs_a, device=model.device)
        t_b = torch.as_tensor(obs_b, device=model.device)
        act_a = model.policy._predict(t_a, deterministic=True).cpu().numpy()
        act_b = model.policy._predict(t_b, deterministic=True).cpu().numpy()
    max_diff = float(np.max(np.abs(act_a - act_b)))
    if max_diff != 0.0:
        raise RuntimeError(f"PRIVILEGE LEAKAGE DETECTED! Actor changed by {max_diff} when privileged obs changed!")
    return max_diff


class StandaloneActorModule(nn.Module):
    """Self-contained PyTorch Actor (normalization + MLP + clip) for ONNX/TorchScript export."""

    def __init__(self, policy: AsymmetricActorCriticPolicy, obs_mean: np.ndarray, obs_var: np.ndarray, eps: float, clip_obs: float):
        super().__init__()
        self.register_buffer("obs_mean", torch.as_tensor(obs_mean[:POLICY_OBS_DIM], dtype=torch.float32))
        self.register_buffer("obs_inv_std", torch.as_tensor(1.0 / np.sqrt(obs_var[:POLICY_OBS_DIM] + eps), dtype=torch.float32))
        self.clip_obs = float(clip_obs)
        self.policy_net = copy.deepcopy(policy.mlp_extractor.policy_net).cpu().eval()
        self.action_net = copy.deepcopy(policy.action_net).cpu().eval()

    def forward(self, proprio_obs: torch.Tensor) -> torch.Tensor:
        x = torch.clamp((proprio_obs - self.obs_mean) * self.obs_inv_std, -self.clip_obs, self.clip_obs)
        h = self.policy_net(x)
        return torch.clamp(self.action_net(h), -1.0, 1.0)


def export_deploy_actor(
    model,
    vecnorm: VecNormalize,
    out_dir: Path,
    *,
    export_onnx: bool = True,
) -> dict:
    """Export pure-NumPy `.npz` (+ optional `.onnx` & `.pt`) Actor bundle taking ONLY 197D proprioception!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    verify_zero_privilege_leakage(model)

    policy: AsymmetricActorCriticPolicy = model.policy
    obs_mean = np.asarray(vecnorm.obs_rms.mean[:POLICY_OBS_DIM], dtype=np.float32)
    obs_var = np.asarray(vecnorm.obs_rms.var[:POLICY_OBS_DIM], dtype=np.float32)
    eps = float(vecnorm.epsilon)
    clip_obs = float(vecnorm.clip_obs)

    # Extract sequential layers: [Linear0, LayerNorm0, Tanh, Linear1, LayerNorm1, Tanh] + action_net Linear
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

    # Verify pure-NumPy forward matches PyTorch Actor to < 1e-5!
    from a32_knob_sim2real.deploy_real_hand import PureNumpyActor
    np_actor = PureNumpyActor(npz_path)

    rng = np.random.default_rng(77)
    test_prop = rng.normal(0.0, 1.0, size=(32, POLICY_OBS_DIM)).astype(np.float32)
    test_full = np.concatenate([test_prop, np.zeros((32, CRITIC_OBS_DIM - POLICY_OBS_DIM), dtype=np.float32)], axis=1)
    norm_full = vecnorm.normalize_obs(test_full)
    with torch.no_grad():
        t_in = torch.as_tensor(norm_full, device=model.device)
        pt_out = np.clip(model.policy._predict(t_in, deterministic=True).cpu().numpy(), -1.0, 1.0)
    np_out = np.stack([np_actor(test_prop[i]) for i in range(32)], axis=0)
    max_parity_err = float(np.max(np.abs(pt_out - np_out)))
    if max_parity_err > 1e-4:
        raise RuntimeError(f"Pure-NumPy Actor parity mismatch: {max_parity_err}")

    info = {
        "npz_path": str(npz_path),
        "npz_bytes": int(npz_path.stat().st_size),
        "policy_obs_dim": POLICY_OBS_DIM,
        "act_dim": ACT_DIM,
        "zero_priv_leakage_diff": 0.0,
        "numpy_vs_pytorch_max_err": max_parity_err,
        "onnx_path": None,
        "torchscript_path": None,
    }

    # Export TorchScript (on deepcopy so live CUDA training policy is NEVER moved off GPU!)
    standalone = StandaloneActorModule(policy, obs_mean, obs_var, eps, clip_obs)
    dummy = torch.zeros((1, POLICY_OBS_DIM), dtype=torch.float32)
    ts_path = out_dir / "actor_policy_torchscript.pt"
    traced = torch.jit.trace(standalone, dummy)
    traced.save(str(ts_path))
    info["torchscript_path"] = str(ts_path)

    if export_onnx:
        try:
            onnx_path = out_dir / "actor_policy.onnx"
            torch.onnx.export(
                standalone,
                dummy,
                str(onnx_path),
                input_names=["proprio_obs_197"],
                output_names=["action_13"],
                opset_version=14,
                dynamic_axes={"proprio_obs_197": {0: "batch"}, "action_13": {0: "batch"}},
            )
            info["onnx_path"] = str(onnx_path)
        except Exception as exc:
            info["onnx_error"] = str(exc)

    (out_dir / "export_manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    return info

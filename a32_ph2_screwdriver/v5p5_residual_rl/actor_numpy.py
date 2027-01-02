"""Standalone pure-NumPy V5.5 Actor inference & PyTorch export with zero-privilege-leakage verification.

`NumpyActorPolicy` requires ONLY NumPy (zero PyTorch, zero GPU) and strictly accepts `policy_obs_dim`
(`152D` pure proprioception for Thor 8790 direct drop-in, or `195D` with bounded phase rate).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np


class NumpyActorPolicy:
    """Pure-NumPy deterministic MLP+LayerNorm+Tanh Actor (zero PyTorch, zero GPU, strictly `policy_obs_dim`)."""

    def __init__(self, npz_path: Path | str) -> None:
        z = np.load(npz_path, allow_pickle=False)
        self.path = str(npz_path)
        self.policy_obs_dim = int(z["policy_obs_dim"])
        self.act_dim = int(z["act_dim"])
        self.obs_mean = z["obs_mean"].astype(np.float64)
        self.obs_var = z["obs_var"].astype(np.float64)
        self.obs_eps = float(z["obs_eps"])
        self.clip_obs = float(z["clip_obs"])
        self.inv_std = 1.0 / np.sqrt(self.obs_var + self.obs_eps)
        self.w0 = z["w0"].astype(np.float32)
        self.b0 = z["b0"].astype(np.float32)
        self.ln0_w = z["ln0_w"].astype(np.float32)
        self.ln0_b = z["ln0_b"].astype(np.float32)
        self.ln0_eps = np.float32(float(z["ln0_eps"]))
        self.w1 = z["w1"].astype(np.float32)
        self.b1 = z["b1"].astype(np.float32)
        self.ln1_w = z["ln1_w"].astype(np.float32)
        self.ln1_b = z["ln1_b"].astype(np.float32)
        self.ln1_eps = np.float32(float(z["ln1_eps"]))
        self.w_out = z["w_out"].astype(np.float32)
        self.b_out = z["b_out"].astype(np.float32)

        if self.obs_mean.shape != (self.policy_obs_dim,):
            raise ValueError(f"obs_mean shape {self.obs_mean.shape} != ({self.policy_obs_dim},)")
        if self.obs_var.shape != (self.policy_obs_dim,):
            raise ValueError(f"obs_var shape {self.obs_var.shape} != ({self.policy_obs_dim},)")
        if self.w0.shape[1] != self.policy_obs_dim:
            raise ValueError(f"w0 input dim {self.w0.shape[1]} != {self.policy_obs_dim}")
        if self.w_out.shape[0] != self.act_dim:
            raise ValueError(f"w_out output dim {self.w_out.shape[0]} != {self.act_dim}")

    @staticmethod
    def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: np.float32) -> np.ndarray:
        x64 = x.astype(np.float64)
        mu = float(np.mean(x64))
        var = float(np.mean((x64 - mu) ** 2))
        inv = 1.0 / np.sqrt(var + float(eps))
        return (((x64 - mu) * inv) * w.astype(np.float64) + b.astype(np.float64)).astype(np.float32)

    def act(self, actor_obs: np.ndarray) -> np.ndarray:
        """Compute deterministic residual action in `[-1, 1]` from strictly `policy_obs_dim` observation."""
        obs = np.asarray(actor_obs)
        if obs.shape != (self.policy_obs_dim,):
            raise ValueError(f"Actor obs dim mismatch: {obs.shape} != ({self.policy_obs_dim},)")
        if not np.all(np.isfinite(obs)):
            raise ValueError("Actor observation contains non-finite values")
        x = np.clip(
            (obs.astype(np.float64) - self.obs_mean) / np.sqrt(self.obs_var + self.obs_eps),
            -self.clip_obs,
            self.clip_obs,
        ).astype(np.float32)
        h0 = np.tanh(self._layer_norm(self.w0 @ x + self.b0, self.ln0_w, self.ln0_b, self.ln0_eps))
        h1 = np.tanh(self._layer_norm(self.w1 @ h0 + self.b1, self.ln1_w, self.ln1_b, self.ln1_eps))
        return np.clip(self.w_out @ h1 + self.b_out, -1.0, 1.0).astype(np.float32)


def verify_zero_privilege_leakage(
    model: Any,
    *,
    policy_obs_dim: int,
    priv_obs_dim: int,
    seed: int = 202701,
) -> float:
    """Assert randomizing all Critic privileged channels causes EXACTLY `0.0` change in Actor output."""
    import torch

    rng = np.random.default_rng(int(seed))
    actor_in = rng.normal(0.0, 1.0, size=(16, policy_obs_dim)).astype(np.float32)
    priv_a = np.zeros((16, priv_obs_dim), dtype=np.float32)
    priv_b = rng.normal(0.0, 50.0, size=(16, priv_obs_dim)).astype(np.float32)
    obs_a = np.concatenate([actor_in, priv_a], axis=1)
    obs_b = np.concatenate([actor_in, priv_b], axis=1)
    with torch.no_grad():
        act_a, _ = model.predict(obs_a, deterministic=True)
        act_b, _ = model.predict(obs_b, deterministic=True)
    diff = float(np.max(np.abs(act_a - act_b)))
    if not (np.isfinite(diff) and diff == 0.0):
        raise RuntimeError(f"PRIVILEGE LEAKAGE DETECTED: max_diff={diff}")
    return diff


def export_pure_numpy_actor(
    model: Any,
    vecnorm: Any,
    out_npz: Path | str,
    *,
    policy_obs_dim: int,
    priv_obs_dim: int,
    max_parity_err: float = 1e-6,
) -> dict[str, Any]:
    """Export standalone pure-NumPy Actor weights and assert `0.0` leakage & `< max_parity_err` PyTorch parity."""
    import torch

    out_path = Path(out_npz)
    leak = verify_zero_privilege_leakage(model, policy_obs_dim=policy_obs_dim, priv_obs_dim=priv_obs_dim)
    pol = model.policy
    obs_mean = np.asarray(vecnorm.obs_rms.mean[:policy_obs_dim], dtype=np.float64)
    obs_var = np.asarray(vecnorm.obs_rms.var[:policy_obs_dim], dtype=np.float64)
    obs_eps = float(vecnorm.epsilon)
    clip_obs = float(vecnorm.clip_obs)

    seq = list(pol.mlp_extractor.policy_net)
    w0 = seq[0].weight.detach().cpu().numpy().astype(np.float32)
    b0 = seq[0].bias.detach().cpu().numpy().astype(np.float32)
    ln0_w = seq[1].weight.detach().cpu().numpy().astype(np.float32)
    ln0_b = seq[1].bias.detach().cpu().numpy().astype(np.float32)
    ln0_eps = float(seq[1].eps)
    w1 = seq[3].weight.detach().cpu().numpy().astype(np.float32)
    b1 = seq[3].bias.detach().cpu().numpy().astype(np.float32)
    ln1_w = seq[4].weight.detach().cpu().numpy().astype(np.float32)
    ln1_b = seq[4].bias.detach().cpu().numpy().astype(np.float32)
    ln1_eps = float(seq[4].eps)
    w_out = pol.action_net.weight.detach().cpu().numpy().astype(np.float32)
    b_out = pol.action_net.bias.detach().cpu().numpy().astype(np.float32)

    if not (np.isfinite(max_parity_err) and float(max_parity_err) >= 0.0):
        raise ValueError(f"max_parity_err must be finite and >= 0, got {max_parity_err!r}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.tmp.npz"
    try:
        np.savez(
            tmp_path,
            policy_obs_dim=np.int32(policy_obs_dim),
            act_dim=np.int32(w_out.shape[0]),
            obs_mean=obs_mean,
            obs_var=obs_var,
            obs_eps=np.float64(obs_eps),
            clip_obs=np.float64(clip_obs),
            w0=w0,
            b0=b0,
            ln0_w=ln0_w,
            ln0_b=ln0_b,
            ln0_eps=np.float64(ln0_eps),
            w1=w1,
            b1=b1,
            ln1_w=ln1_w,
            ln1_b=ln1_b,
            ln1_eps=np.float64(ln1_eps),
            w_out=w_out,
            b_out=b_out,
        )

        # Validate deserialization, finiteness, and PyTorch parity BEFORE atomic publish!
        np_policy = NumpyActorPolicy(tmp_path)
        rng = np.random.default_rng(202702)
        raw_full = rng.normal(0.0, 2.0, size=(8, policy_obs_dim + priv_obs_dim)).astype(np.float32)
        norm_full = vecnorm.normalize_obs(raw_full)
        with torch.no_grad():
            pt_act, _ = model.predict(norm_full, deterministic=True)
        if not np.all(np.isfinite(pt_act)):
            raise RuntimeError("PyTorch actor produced non-finite actions during export verification")
        max_err = 0.0
        for i in range(8):
            np_act = np_policy.act(raw_full[i, :policy_obs_dim])
            if not np.all(np.isfinite(np_act)):
                raise RuntimeError("NumPy actor produced non-finite actions during export verification")
            err = float(np.max(np.abs(np_act - pt_act[i])))
            if not np.isfinite(err):
                raise RuntimeError(f"Non-finite NumPy vs PyTorch parity error: {err}")
            max_err = max(max_err, err)
        if not (np.isfinite(max_err) and max_err < float(max_parity_err)):
            raise RuntimeError(f"NumPy vs PyTorch parity error too high: {max_err} >= {max_parity_err}")

        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return {"leak_diff": leak, "numpy_vs_torch_err": max_err, "path": str(out_path)}

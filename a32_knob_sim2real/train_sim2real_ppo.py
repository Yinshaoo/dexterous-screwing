"""Asymmetric Actor-Critic PPO training (`--device cpu` default for CPU MuJoCo rollouts), smoke, and Sim-to-Real hardware certification for A3.2 Fixed-Wrist Single Knob."""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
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

from a32_knob_sim2real.asym_ppo import (
    AsymmetricActorCriticPolicy,
    export_deploy_actor,
    verify_zero_privilege_leakage,
)
from a32_knob_sim2real.gait_math import (
    ACT_DIM,
    POLICY_OBS_DIM,
    TACTILE_SIM_FORCE_FULL_SCALE_N,
    obs_dims_for_modality,
)
from a32_knob_sim2real.hand_v12 import load_hand_from_scene_meta
from a32_knob_sim2real.sdk_v2 import (
    A3_SDK_INTERFACE_RELEASE,
    A3_SDK_VERSION,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    update_dual_hand_bundle,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    VALID_MODALITIES,
    TactileDRParams,
    apply_tactile_dr,
    build_modality_metadata,
    tactile_contract_check,
    tactile_feature_dim_for_modality,
    verify_no_tactile_zero_leakage,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/data/shared/yinsh/dexterous-screwing"))
WORKER_PY = DATA_ROOT / "platform-migration" / "env-ae4adf9-mjcf" / "bin" / "python"
DEFAULT_SCENE_META = DATA_ROOT / "platform-migration" / "a32-knob-sim2real-v12" / "scene_left" / "scene_meta.json"

EVAL_NOM_12_YAWS = [float((i * 30.0 + 7.5) % 360.0) for i in range(12)]
AUDIT_NOM_24_YAWS = [float((i * 15.0 + 3.7) % 360.0) for i in range(24)]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    env["DATA_ROOT"] = str(DATA_ROOT)
    env["PYTHONPATH"] = f"{DATA_ROOT / 'platform-migration' / 'platform-ae4adf9' / 'src'}:{REPO_ROOT}"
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
            raise EOFError("Worker stdout closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class BinarySim2RealClient:
    """Zero-overhead binary-IPC client with runtime DR control."""

    def __init__(
        self,
        scene_meta: Path,
        *,
        gait_ref: Path | None = None,
        episode_seconds: float = 20.0,
        goal_turns: float = 9.0,
        dr_level: float = 0.0,
        polish: bool = False,
        obs_modality: str = MODALITY_NO_TACTILE,
        enable_external_pushes: bool = False,
        enable_per_joint_pd_backlash_dr: bool = False,
        enable_fingertip_compliance_dr: bool = False,
        enable_sticky_thread_dr: bool = False,
        wait_ready: bool = True,
    ):
        self.obs_modality = str(obs_modality)
        self.policy_obs_dim, self.critic_obs_dim = obs_dims_for_modality(self.obs_modality)
        cmd = [
            str(WORKER_PY),
            "-u",
            "-m",
            "a32_knob_sim2real.rl_worker",
            "--scene-meta", str(scene_meta),
            "--episode-seconds", str(episode_seconds),
            "--goal-turns", str(goal_turns),
            "--dr-level", str(dr_level),
            "--obs-modality", self.obs_modality,
        ]
        if polish:
            cmd.append("--polish")
        if enable_external_pushes:
            cmd.append("--enable-external-pushes")
        if enable_per_joint_pd_backlash_dr:
            cmd.append("--enable-per-joint-pd-backlash-dr")
        if enable_fingertip_compliance_dr:
            cmd.append("--enable-fingertip-compliance-dr")
        if enable_sticky_thread_dr:
            cmd.append("--enable-sticky-thread-dr")
        if gait_ref is not None:
            cmd.extend(["--gait-ref", str(gait_ref)])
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
        try:
            assert self.proc.stdout is not None
            magic, obs_dim, act_dim = struct.unpack("<BII", _read_exact(self.proc.stdout, 9))
            if magic != 0xAA or obs_dim != self.critic_obs_dim or act_dim != ACT_DIM:
                raise RuntimeError(
                    f"Worker handshake mismatch: magic={magic:#x}, obs={obs_dim} (expected {self.critic_obs_dim}), act={act_dim}"
                )
            self._ready = True
        except BaseException:
            self.close()
            raise

    def set_dr_level(self, dr_level: float) -> None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(b"D" + struct.pack("<f", float(dr_level)))
        self.proc.stdin.flush()
        ack = _read_exact(self.proc.stdout, 1)
        if ack != b"\x01":
            raise RuntimeError(f"Unexpected DR ack: {ack!r}")

    def send_reset(self, seed: int | None = None, yaw_deg: float | None = None) -> None:
        assert self.proc.stdin is not None
        seed_i = -1 if seed is None else int(seed)
        yaw_f = float("nan") if yaw_deg is None else float(yaw_deg)
        self.proc.stdin.write(b"R" + struct.pack("<if", seed_i, yaw_f))
        self.proc.stdin.flush()

    def recv_reset(self) -> np.ndarray:
        assert self.proc.stdout is not None
        return np.frombuffer(_read_exact(self.proc.stdout, self.critic_obs_dim * 4), dtype=np.float32).copy()

    def send_step(self, action: np.ndarray, *, full_info: bool = False) -> None:
        assert self.proc.stdin is not None
        act32 = np.asarray(action, dtype=np.float32).reshape(ACT_DIM)
        self.proc.stdin.write((b"E" if full_info else b"S") + act32.tobytes())
        self.proc.stdin.flush()

    def recv_step(self) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.proc.stdout is not None
        obs = np.frombuffer(_read_exact(self.proc.stdout, self.critic_obs_dim * 4), dtype=np.float32).copy()
        rew, term, trunc, info_len = struct.unpack("<fBBI", _read_exact(self.proc.stdout, 10))
        info = json.loads(_read_exact(self.proc.stdout, info_len).decode("utf-8")) if info_len > 0 else {}
        return obs, float(rew), bool(term), bool(trunc), info

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                try:
                    if self.proc.stdin is not None and not self.proc.stdin.closed:
                        self.proc.stdin.write(b"C")
                        self.proc.stdin.flush()
                    self.proc.wait(timeout=3.0)
                except Exception:
                    try:
                        self.proc.kill()
                    except OSError:
                        pass
                    self.proc.wait()
        finally:
            for stream in (self.proc.stdin, self.proc.stdout):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except OSError:
                        pass


def spawn_workers_parallel(n: int, scene_meta: Path, **kwargs) -> list[BinarySim2RealClient]:
    workers: list[BinarySim2RealClient] = []
    try:
        for _ in range(n):
            workers.append(BinarySim2RealClient(scene_meta, wait_ready=False, **kwargs))
        for w in workers:
            w.wait_ready()
        return workers
    except BaseException:
        for w in workers:
            w.close()
        raise


class NewtonSim2RealVecEnv(VecEnv):
    def __init__(
        self,
        n_envs: int,
        scene_meta: Path,
        *,
        seed: int = 42,
        episode_seconds: float = 20.0,
        goal_turns: float = 9.0,
        dr_level: float = 0.35,
        polish: bool = False,
        obs_modality: str = MODALITY_NO_TACTILE,
        enable_external_pushes: bool = False,
        enable_per_joint_pd_backlash_dr: bool = False,
        enable_fingertip_compliance_dr: bool = False,
        enable_sticky_thread_dr: bool = False,
    ):
        self.obs_modality = str(obs_modality)
        self.policy_obs_dim, self.critic_obs_dim = obs_dims_for_modality(self.obs_modality)
        obs_space = gym.spaces.Box(-20.0, 20.0, shape=(self.critic_obs_dim,), dtype=np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        super().__init__(n_envs, obs_space, act_space)
        self.base_seed = int(seed)
        self.dr_level = float(dr_level)
        self._ep_counter = np.arange(n_envs, dtype=np.int64)
        self.workers = spawn_workers_parallel(
            n_envs,
            scene_meta,
            episode_seconds=episode_seconds,
            goal_turns=goal_turns,
            dr_level=dr_level,
            polish=polish,
            obs_modality=self.obs_modality,
            enable_external_pushes=enable_external_pushes,
            enable_per_joint_pd_backlash_dr=enable_per_joint_pd_backlash_dr,
            enable_fingertip_compliance_dr=enable_fingertip_compliance_dr,
            enable_sticky_thread_dr=enable_sticky_thread_dr,
        )
        self._pending_actions: np.ndarray | None = None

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

    def get_attr(self, attr_name: str, indices=None):
        return [getattr(self, attr_name, None) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs):
        return [None for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]


def evaluate_suite_parallel(
    model: PPO,
    vecnorm: VecNormalize,
    eval_workers: list[BinarySim2RealClient],
    *,
    seeds: list[int],
    yaws_deg: list[float | None],
    dr_level: float,
    max_steps: int,
    policy_obs_dim: int | None = None,
) -> dict[str, Any]:
    """Evaluate strictly deterministic Actor across a suite of (seed, yaw, dr_level) episodes in parallel."""
    p_dim = int(model.policy.mlp_extractor.policy_dim) if policy_obs_dim is None else int(policy_obs_dim)
    n_ep = len(seeds)
    n_w = len(eval_workers)
    for w in eval_workers:
        w.set_dr_level(dr_level)

    results: list[dict[str, Any]] = []
    idx = 0
    while idx < n_ep:
        batch_n = min(n_w, n_ep - idx)
        active = list(range(batch_n))
        for j in range(batch_n):
            eval_workers[j].send_reset(seed=seeds[idx + j], yaw_deg=yaws_deg[idx + j])
        obs_batch = [eval_workers[j].recv_reset() for j in range(batch_n)]
        done_flags = [False] * batch_n
        ep_infos: list[dict[str, Any]] = [{} for _ in range(batch_n)]

        for _ in range(max_steps):
            live = [j for j in active if not done_flags[j]]
            if not live:
                break
            obs_arr = np.stack([obs_batch[j] for j in live], axis=0)
            # Zero out privileged channels explicitly during eval as an extra belt-and-suspenders guard!
            obs_arr[:, p_dim:] = 0.0
            norm_obs = vecnorm.normalize_obs(obs_arr)
            acts, _ = model.predict(norm_obs, deterministic=True)
            for k, j in enumerate(live):
                eval_workers[j].send_step(acts[k], full_info=False)
            for j in live:
                ob, _r, term, trunc, info = eval_workers[j].recv_step()
                obs_batch[j] = ob
                if term or trunc:
                    done_flags[j] = True
                    ep_infos[j] = info
        results.extend(ep_infos)
        idx += batch_n

    n_pass = sum(1 for r in results if r.get("success", False))
    pct4 = [float(r.get("pct_le_4N", 0.0)) for r in results]
    sub_pct4 = [float(r.get("sub_pct_le_4N", 0.0)) for r in results]
    p50s = [float(r.get("p50_f_n", 0.0)) for r in results]
    p90s = [float(r.get("p90_f_n", 0.0)) for r in results]
    maxfs = [float(r.get("max_f_n", 0.0)) for r in results]
    sub_maxfs = [float(r.get("sub_max_f_n", 0.0)) for r in results]
    boards = [float(r.get("max_board_n", 0.0)) for r in results]
    turns = [float(r.get("turns", 0.0)) for r in results]
    rpms = [float(r.get("rpm", 0.0)) for r in results]
    pads = [float(r.get("pad_frac", 0.0)) for r in results]
    multis = [float(r.get("multi_frac", 0.0)) for r in results]
    min_sh = [float(r.get("min_tau_share", 0.0)) for r in results]

    return {
        "dr_level": round(float(dr_level), 3),
        "n_episodes": n_ep,
        "n_pass": n_pass,
        "pass_rate": round(n_pass / max(n_ep, 1), 4),
        "mean_turns": round(float(np.mean(turns)), 3),
        "min_turns": round(float(np.min(turns)), 3),
        "mean_rpm": round(float(np.mean(rpms)), 2),
        "mean_pct_le_4N": round(float(np.mean(pct4)), 4),
        "min_pct_le_4N": round(float(np.min(pct4)), 4),
        "mean_sub_pct_le_4N": round(float(np.mean(sub_pct4)), 4),
        "mean_p50_f_n": round(float(np.mean(p50s)), 3),
        "mean_p90_f_n": round(float(np.mean(p90s)), 3),
        "max_p90_f_n": round(float(np.max(p90s)), 3),
        "max_f_n": round(float(np.max(maxfs)), 3),
        "max_sub_f_n": round(float(np.max(sub_maxfs)), 3),
        "max_board_n": round(float(np.max(boards)), 4),
        "mean_pad_frac": round(float(np.mean(pads)), 4),
        "mean_multi_frac": round(float(np.mean(multis)), 4),
        "mean_min_tau_share": round(float(np.mean(min_sh)), 3),
        "episodes": results,
    }


def write_deploy_config(
    scene_meta: dict,
    gait_ref: dict,
    out_dir: Path,
    *,
    goal_turns: float,
    obs_modality: str = MODALITY_NO_TACTILE,
    touch_mode: int | None = None,
    calibrated_for_hardware: bool = False,
) -> Path:
    if "hand_urdf_lower_20" in scene_meta and "hand_urdf_upper_20" in scene_meta:
        urdf_lo = np.asarray(scene_meta["hand_urdf_lower_20"], dtype=np.float64)
        urdf_hi = np.asarray(scene_meta["hand_urdf_upper_20"], dtype=np.float64)
    else:
        hand = load_hand_from_scene_meta(scene_meta)
        urdf_lo = hand.limits[:, 0].astype(np.float64)
        urdf_hi = hand.limits[:, 1].astype(np.float64)
    assert urdf_lo.shape == (20,) and urdf_hi.shape == (20,)
    sdk_lo = np.maximum(urdf_lo, SDK2_SAFE_LOWER_RAD_20)
    sdk_hi = np.minimum(urdf_hi, SDK2_SAFE_UPPER_RAD_20)
    flex_floor = np.asarray(scene_meta["physics"]["natural_flexion_floor_rad"], dtype=np.float64)
    lower12 = np.maximum(sdk_lo[:12], flex_floor)
    upper12 = sdk_hi[:12].copy()
    hand_side = str(scene_meta.get("hand_side", "left"))
    mod_meta = build_modality_metadata(
        obs_modality,
        proprio_obs_dim=POLICY_OBS_DIM,
        hand_side=hand_side,
        touch_mode=touch_mode,
        calibrated_for_hardware=calibrated_for_hardware,
    )
    policy_obs_dim, _ = obs_dims_for_modality(obs_modality)
    cfg: dict[str, Any] = {
        **mod_meta,
        "hand_model": scene_meta["hand_model"],
        "hand_side": hand_side,
        "sdk_version": A3_SDK_VERSION,
        "sdk_interface_release": A3_SDK_INTERFACE_RELEASE,
        "screw_direction": str(scene_meta.get("screw_direction", "cw_tighten")),
        "fixed_wrist": True,
        "control_hz": 50.0,
        "goal_turns_nominal": float(goal_turns),
        "hand_position_in_knob_frame_m": scene_meta["hand_position_m"],
        "hand_quaternion_wxyz": scene_meta["hand_quaternion_wxyz"],
        "hand_euler_xyz_deg": scene_meta["hand_euler_xyz_deg"],
        "start_qpos_rad": scene_meta["start_qpos_rad"],
        "nominal_qpos_rad": scene_meta["nominal_qpos_rad"],
        "urdf_lower_20": urdf_lo.tolist(),
        "urdf_upper_20": urdf_hi.tolist(),
        "sdk2_lower_20": sdk_lo.tolist(),
        "sdk2_upper_20": sdk_hi.tolist(),
        "policy_lower_12": lower12.tolist(),
        "policy_upper_12": upper12.tolist(),
        "gait_knots_12": gait_ref["knots_12"],
        "recommended_hardware_impedance": {
            "hand_kp_nm_rad": scene_meta["physics"]["hand_kp"],
            "hand_kd_nm_s_rad": scene_meta["physics"]["hand_kd"],
            "hand_effort_limit_nm": scene_meta["physics"]["hand_effort_limit_nm"],
            "hand_slew_limit_rad_s": scene_meta["physics"]["hand_target_rate_rad_s"],
            "note": "Simulation assumptions randomized +-25% in DR; tune real A3.2 hand impedance to keep fingertip force <= 4.0 N.",
        },
    }
    if obs_modality == MODALITY_WITH_TACTILE:
        cfg["tactile_sim_force_full_scale_n"] = float(TACTILE_SIM_FORCE_FULL_SCALE_N)
    if hand_side == "right":
        cfg["right_hand_linkage_note"] = RIGHT_HAND_SDK2_LINKAGE_NOTE
    tactile_contract_check(
        cfg,
        expected_modality=obs_modality,
        actor_obs_dim=policy_obs_dim,
        expected_hand_side=hand_side,
    )
    p = out_dir / "deploy_config.json"
    p.write_text(json.dumps(cfg, indent=2) + "\n")
    return p


def compute_eval_score(ev_nom: dict[str, Any], ev_dr1: dict[str, Any]) -> tuple[bool, float]:
    """Compute `(qualified, score)` for checkpoint selection with strictly monotonic sublinear board penalties.

    Guarantees:
      - Full `+500` passing tier requires `12/12` NOM & `12/12` DR1 with compliant board forces (`<0.2N / <0.5N`).
      - Unsafe `11/12` high-board policies never receive the `+500` tier bonus and cannot outscore safer policies.
      - Board penalties remain strictly monotonic above `9.05 N` DR1 / `3.05 N` NOM via a logarithmic tail so a
        `100 N` board crash strictly scores lower than a `10 N` graze.
      - `qualified` requires balanced 3-finger torque share and pad contact purity on BOTH NOM and DR1.
    """
    full_pass_nom = ev_nom["pass_rate"] >= 0.99
    full_pass_dr1 = ev_dr1["pass_rate"] >= 0.99
    full_pass_safe = (
        full_pass_nom
        and full_pass_dr1
        and float(ev_nom["max_board_n"]) < 0.2
        and float(ev_dr1["max_board_n"]) < 0.5
    )
    full_pass_any = full_pass_nom and full_pass_dr1 and float(ev_nom["max_board_n"]) < 1.0
    qualified = (
        full_pass_nom
        and ev_dr1["pass_rate"] >= 0.91
        and ev_nom["mean_pct_le_4N"] >= 0.92
        and ev_dr1["mean_pct_le_4N"] >= 0.88
        and ev_nom["mean_p90_f_n"] <= 3.9
        and ev_dr1["mean_p90_f_n"] <= 4.1
        and float(ev_nom["max_board_n"]) < 0.2
        and float(ev_dr1["max_board_n"]) < 0.5
        and ev_nom["mean_min_tau_share"] >= 0.16
        and ev_nom["mean_pad_frac"] >= 0.85
        and float(ev_dr1.get("mean_min_tau_share", 0.0)) >= 0.14
        and float(ev_dr1.get("mean_pad_frac", 0.0)) >= 0.80
    )
    x_dr = max(0.0, float(ev_dr1["max_board_n"]) - 0.05)
    x_nom = max(0.0, float(ev_nom["max_board_n"]) - 0.05)
    board_pen_dr1 = min(140.0, 20.0 * x_dr) + 25.0 * math.log1p(max(0.0, x_dr - 7.0))
    board_pen_nom = min(90.0, 40.0 * x_nom) + 25.0 * math.log1p(max(0.0, x_nom - 2.25))
    tier_bonus = 500.0 if full_pass_safe else (250.0 if full_pass_any else 0.0)
    score = (
        (1000.0 if qualified else 0.0)
        + tier_bonus
        + 260.0 * ev_dr1["pass_rate"]
        + 120.0 * ev_nom["pass_rate"]
        + 18.0 * ev_dr1["mean_turns"]
        + 0.8 * min(ev_dr1["mean_rpm"], 55.0)
        + 240.0 * ev_dr1["mean_pct_le_4N"]
        + 140.0 * ev_nom["mean_pct_le_4N"]
        + 80.0 * ev_dr1["mean_sub_pct_le_4N"]
        - 60.0 * max(0.0, ev_dr1["mean_p90_f_n"] - 3.7)
        - 60.0 * max(0.0, ev_nom["mean_p90_f_n"] - 3.5)
        - board_pen_dr1
        - board_pen_nom
    )
    return qualified, float(score)


def should_promote_to_dual_bundle(*, best_qualified: bool, only_promote_qualified: bool) -> bool:
    """Return True iff the run is allowed to update `dual_bundle_root`."""
    return (not only_promote_qualified) or bool(best_qualified)


class Sim2RealCurriculumCallback(BaseCallback):
    """Ramps DR 0.30 -> 1.00, runs dual-suite held-out eval (Nominal + DR=1.0), and saves best hardware-safe policy."""

    def __init__(
        self,
        *,
        raw_vec: NewtonSim2RealVecEnv,
        vecnorm: VecNormalize,
        eval_workers: list[BinarySim2RealClient],
        out_dir: Path,
        scene_meta: dict,
        gait_ref: dict,
        total_timesteps: int,
        eval_every_updates: int,
        max_steps: int,
        goal_turns: float,
        fixed_dr: float | None = None,
        obs_modality: str = MODALITY_NO_TACTILE,
    ):
        super().__init__(verbose=0)
        self.raw_vec = raw_vec
        self.vecnorm = vecnorm
        self.eval_workers = eval_workers
        self.out_dir = out_dir
        self.scene_meta = scene_meta
        self.gait_ref = gait_ref
        self.total_timesteps = int(total_timesteps)
        self.eval_every_updates = int(eval_every_updates)
        self.max_steps = int(max_steps)
        self.goal_turns = float(goal_turns)
        self.fixed_dr = fixed_dr
        self.obs_modality = str(obs_modality)
        self.policy_obs_dim, _ = obs_dims_for_modality(self.obs_modality)
        self.updates = 0
        self.best_score = -1e9
        self.best_qualified = False
        self.start_wall = time.time()
        self.recent_ep: deque[dict[str, Any]] = deque(maxlen=64)
        self.eval_log_path = out_dir / "eval_history.jsonl"

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "turns" in info and "success" in info:
                self.recent_ep.append(info)
        return True

    def _target_dr(self) -> float:
        if self.fixed_dr is not None:
            return float(self.fixed_dr)
        p = min(1.0, float(self.num_timesteps) / max(float(self.total_timesteps), 1.0))
        if p <= 0.12:
            return 0.30
        if p <= 0.42:
            return round(0.30 + 0.70 * ((p - 0.12) / 0.30), 3)
        return 1.00

    def _on_rollout_end(self) -> None:
        self.updates += 1
        new_dr = self._target_dr()
        if abs(new_dr - self.raw_vec.dr_level) >= 0.025:
            self.raw_vec.set_dr_level(new_dr)

        if self.updates % self.eval_every_updates != 0:
            if self.updates % 2 == 0 and len(self.recent_ep) > 0:
                ep = list(self.recent_ep)
                sr = float(np.mean([e["success"] for e in ep]))
                mt = float(np.mean([e["turns"] for e in ep]))
                mrpm = float(np.mean([e["rpm"] for e in ep]))
                p4 = float(np.mean([e["pct_le_4N"] for e in ep])) * 100.0
                p90 = float(np.mean([e["p90_f_n"] for e in ep]))
                elapsed = (time.time() - self.start_wall) / 60.0
                print(
                    f"[upd={self.updates:03d} steps={self.num_timesteps:7d} {elapsed:5.1f}m DR={self.raw_vec.dr_level:.2f}] "
                    f"train64: pass={sr*100:5.1f}% turns={mt:5.2f} RPM={mrpm:5.1f} <=4N={p4:5.1f}% P90={p90:4.2f}N",
                    flush=True,
                )
            return

        # Dual-suite deterministic evaluation: 12 Nominal 360-deg + 12 DR=1.0 held-out real-world episodes!
        ev_nom = evaluate_suite_parallel(
            self.model,
            self.vecnorm,
            self.eval_workers,
            seeds=[7000 + i for i in range(12)],
            yaws_deg=EVAL_NOM_12_YAWS,
            dr_level=0.0,
            max_steps=self.max_steps,
        )
        ev_dr1 = evaluate_suite_parallel(
            self.model,
            self.vecnorm,
            self.eval_workers,
            seeds=[9000 + i for i in range(12)],
            yaws_deg=[None for _ in range(12)],
            dr_level=1.0,
            max_steps=self.max_steps,
        )

        # Hardware-safe qualification gate + tiered bounded-board-penalty scoring
        qualified, score = compute_eval_score(ev_nom, ev_dr1)

        elapsed = (time.time() - self.start_wall) / 60.0
        rec = {
            "update": self.updates,
            "timesteps": int(self.num_timesteps),
            "elapsed_min": round(elapsed, 2),
            "train_dr": self.raw_vec.dr_level,
            "qualified": qualified,
            "score": round(score, 2),
            "nom12": {k: v for k, v in ev_nom.items() if k != "episodes"},
            "dr12": {k: v for k, v in ev_dr1.items() if k != "episodes"},
        }
        with self.eval_log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

        print(
            f"*** EVAL [upd={self.updates:03d} steps={self.num_timesteps:7d} {elapsed:5.1f}m] "
            f"NOM12: {ev_nom['n_pass']}/12 {ev_nom['mean_rpm']:5.1f}RPM <=4N={ev_nom['mean_pct_le_4N']*100:5.1f}% "
            f"(sub {ev_nom['mean_sub_pct_le_4N']*100:4.1f}%) P90={ev_nom['mean_p90_f_n']:4.2f}N board={ev_nom['max_board_n']:.2f}N | "
            f"DR1_12: {ev_dr1['n_pass']}/12 {ev_dr1['mean_turns']:4.2f}t {ev_dr1['mean_rpm']:5.1f}RPM "
            f"<=4N={ev_dr1['mean_pct_le_4N']*100:5.1f}% P90={ev_dr1['mean_p90_f_n']:4.2f}N "
            f"board={ev_dr1['max_board_n']:.2f}N | QUAL={qualified} score={score:.1f}",
            flush=True,
        )

        # Always save latest checkpoint
        self.model.save(str(self.out_dir / "latest_model.zip"))
        self.vecnorm.save(str(self.out_dir / "latest_vecnorm.pkl"))

        if score > self.best_score:
            self.best_score = score
            self.best_qualified = qualified
            self.model.save(str(self.out_dir / "best_model.zip"))
            self.vecnorm.save(str(self.out_dir / "best_vecnorm.pkl"))
            deploy_dir = self.out_dir / "deploy_bundle"
            export_info = export_deploy_actor(self.model, self.vecnorm, deploy_dir, obs_modality=self.obs_modality)
            write_deploy_config(
                self.scene_meta,
                self.gait_ref,
                deploy_dir,
                goal_turns=self.goal_turns,
                obs_modality=self.obs_modality,
            )
            (self.out_dir / "best_eval_summary.json").write_text(json.dumps({**rec, "export": export_info}, indent=2) + "\n")
            print(
                f"    >>> NEW BEST SAVED (QUAL={qualified}, score={score:.1f}, "
                f"pure-NumPy err={export_info['numpy_vs_pytorch_max_err']:.2e})",
                flush=True,
            )


def _verify_dual_bundle_modality_isolation(dual_bundle_root: Path | None, obs_modality: str) -> None:
    """Fail fast before training if `dual_bundle_root` already holds a different observation modality."""
    if dual_bundle_root is None:
        return
    mpath = Path(dual_bundle_root) / "dual_hand_manifest.json"
    if mpath.is_file():
        prior = json.loads(mpath.read_text())
        prior_mod = prior.get("obs_modality", MODALITY_NO_TACTILE)
        if prior_mod != obs_modality:
            raise ValueError(
                f"Refusing to run obs_modality={obs_modality!r} targeting {dual_bundle_root} "
                f"which already stores obs_modality={prior_mod!r}. Pass a distinct --dual-bundle-root."
            )


def _audit_exported_bundle_contract(bundle_dir: Path, *, obs_modality: str, hand_side: str, export_info: dict[str, Any]) -> dict[str, Any]:
    """Enforce zero privileged leakage, finite <1e-6 NumPy parity, no_tactile zero-leakage, and deploy contract check."""
    priv_diff = float(export_info["zero_priv_leakage_diff"])
    if not (math.isfinite(priv_diff) and priv_diff == 0.0):
        raise RuntimeError(f"Invalid or non-zero privileged leakage: {priv_diff!r}")
    parity_err = float(export_info["numpy_vs_pytorch_max_err"])
    if not (math.isfinite(parity_err) and parity_err < 1e-6):
        raise RuntimeError(f"Invalid or >= 1e-6 NumPy parity error: {parity_err!r}")
    cfg = json.loads((bundle_dir / "deploy_config.json").read_text())
    contract = tactile_contract_check(
        cfg,
        expected_modality=obs_modality,
        actor_obs_dim=int(export_info["policy_obs_dim"]),
        expected_hand_side=hand_side,
    )
    if obs_modality == MODALITY_NO_TACTILE:
        from a32_knob_sim2real.deploy_real_hand import PureNumpyActor
        actor = PureNumpyActor(bundle_dir / "actor_policy_weights.npz")
        rng = np.random.default_rng(1234)
        prop = rng.normal(0.0, 1.0, size=(POLICY_OBS_DIM,)).astype(np.float32)
        ta = apply_tactile_dr(np.zeros(6, dtype=np.float64), dr_params=TactileDRParams.nominal())
        tb = apply_tactile_dr(np.ones(6, dtype=np.float64), dr_params=TactileDRParams.nominal())
        verify_no_tactile_zero_leakage(lambda p, _tf: actor(p), prop, ta, tb)
    return contract


def resolve_torch_device(device_arg: str) -> str:
    """Resolve `--device {cpu,cuda,auto}` cleanly without requiring CUDA for CPU-bound MuJoCo rollouts."""
    dev = str(device_arg).strip().lower()
    if dev == "cpu":
        return "cpu"
    if dev == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but torch.cuda.is_available() is False.")
        return "cuda"
    if dev == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise ValueError(f"Invalid --device={device_arg!r}; expected one of ('cpu', 'cuda', 'auto')")


def _configure_torch_threads(device: str) -> None:
    if device == "cpu":
        # Keep main-process PyTorch CPU threads compact so 16 MuJoCo worker processes never thrash cores.
        n_threads = int(os.environ.get("TORCH_NUM_THREADS", "4"))
        torch.set_num_threads(max(1, n_threads))


def run_smoke(args: argparse.Namespace) -> None:
    """Real Asymmetric Actor-Critic smoke (`cpu` default for CPU MuJoCo rollouts, or `cuda`): leakage + update + save/reload + NumPy parity!"""
    device = resolve_torch_device(args.device)
    _configure_torch_threads(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.scene_meta.read_text())
    gait_ref = json.loads((args.scene_meta.parent / "tripod_gait_sim2real.json").read_text())
    obs_modality = str(args.obs_modality)
    policy_obs_dim, critic_obs_dim = obs_dims_for_modality(obs_modality)
    set_random_seed(args.seed)

    raw_vec: NewtonSim2RealVecEnv | None = None
    vecnorm: VecNormalize | None = None
    try:
        raw_vec = NewtonSim2RealVecEnv(
            4,
            args.scene_meta,
            seed=args.seed,
            episode_seconds=12.0,
            goal_turns=args.goal_turns,
            dr_level=0.5,
            obs_modality=obs_modality,
        )
        vecnorm = VecNormalize(raw_vec, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)
        model = PPO(
            AsymmetricActorCriticPolicy,
            vecnorm,
            learning_rate=3e-4,
            n_steps=64,
            batch_size=64,
            n_epochs=3,
            gamma=0.992,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs={"policy_dim": policy_obs_dim, "pi_arch": (256, 256), "vf_arch": (256, 256)},
            device=device,
            seed=args.seed,
            verbose=0,
        )
        leak0 = verify_zero_privilege_leakage(model)
        model.learn(total_timesteps=512, progress_bar=False)
        leak1 = verify_zero_privilege_leakage(model)

        ckpt = out_dir / "smoke_model.zip"
        vn_p = out_dir / "smoke_vecnorm.pkl"
        model.save(str(ckpt))
        vecnorm.save(str(vn_p))

        # Reload & continue updating on target device
        raw_vec2: NewtonSim2RealVecEnv | None = None
        vecnorm2: VecNormalize | None = None
        try:
            raw_vec2 = NewtonSim2RealVecEnv(
                4,
                args.scene_meta,
                seed=args.seed + 1,
                episode_seconds=12.0,
                goal_turns=args.goal_turns,
                dr_level=1.0,
                obs_modality=obs_modality,
            )
            vecnorm2 = VecNormalize.load(str(vn_p), raw_vec2)
            model2 = PPO.load(str(ckpt), env=vecnorm2, device=device)
            model2.learn(total_timesteps=256, reset_num_timesteps=False, progress_bar=False)
            leak2 = verify_zero_privilege_leakage(model2)
            smoke_deploy = out_dir / "smoke_deploy"
            export_info = export_deploy_actor(model2, vecnorm2, smoke_deploy, obs_modality=obs_modality)
            write_deploy_config(meta, gait_ref, smoke_deploy, goal_turns=args.goal_turns, obs_modality=obs_modality)
            contract = _audit_exported_bundle_contract(
                smoke_deploy,
                obs_modality=obs_modality,
                hand_side=str(meta.get("hand_side", "left")),
                export_info=export_info,
            )
        finally:
            if vecnorm2 is not None:
                vecnorm2.close()
            elif raw_vec2 is not None:
                raw_vec2.close()

        summary = {
            "mode": "smoke",
            "device": device,
            "obs_modality": obs_modality,
            "policy_obs_dim": policy_obs_dim,
            "critic_obs_dim": critic_obs_dim,
            "tactile_feature_dim": tactile_feature_dim_for_modality(obs_modality),
            "cuda_device": (torch.cuda.get_device_name(0) if device == "cuda" else "cpu"),
            "zero_priv_leakage_before_after_reload": [leak0, leak1, leak2],
            "contract_check": contract,
            "export": export_info,
            "pass": True,
        }
        (out_dir / "smoke_report.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
        print(f"SIM2REAL ASYMMETRIC PPO {device.upper()} SMOKE PASSED!", flush=True)
    finally:
        if vecnorm is not None:
            vecnorm.close()
        elif raw_vec is not None:
            raw_vec.close()


def run_train(args: argparse.Namespace) -> None:
    device = resolve_torch_device(args.device)
    _configure_torch_threads(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.scene_meta.read_text())
    gait_ref = json.loads((args.scene_meta.parent / "tripod_gait_sim2real.json").read_text())
    obs_modality = str(args.obs_modality)
    policy_obs_dim, critic_obs_dim = obs_dims_for_modality(obs_modality)
    _verify_dual_bundle_modality_isolation(args.dual_bundle_root, obs_modality)
    set_random_seed(args.seed)

    n_envs = int(args.n_envs)
    n_steps = int(args.n_steps)
    max_steps = int(round(args.episode_seconds / 0.02))

    init_dr = 1.0 if args.polish else 0.30
    raw_vec: NewtonSim2RealVecEnv | None = None
    vecnorm: VecNormalize | None = None
    eval_workers: list[BinarySim2RealClient] = []

    try:
        raw_vec = NewtonSim2RealVecEnv(
            n_envs,
            args.scene_meta,
            seed=args.seed,
            episode_seconds=args.episode_seconds,
            goal_turns=args.goal_turns,
            dr_level=init_dr,
            polish=args.polish,
            obs_modality=obs_modality,
            enable_external_pushes=bool(getattr(args, "enable_external_pushes", False)),
            enable_per_joint_pd_backlash_dr=bool(getattr(args, "enable_per_joint_pd_backlash_dr", False)),
            enable_fingertip_compliance_dr=bool(getattr(args, "enable_fingertip_compliance_dr", False)),
            enable_sticky_thread_dr=bool(getattr(args, "enable_sticky_thread_dr", False)),
        )
        if args.init_vecnorm is not None:
            vecnorm = VecNormalize.load(str(args.init_vecnorm), raw_vec)
            vecnorm.training = True
            vecnorm.norm_reward = True
        else:
            vecnorm = VecNormalize(raw_vec, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)
        eval_workers = spawn_workers_parallel(
            min(12, n_envs),
            args.scene_meta,
            episode_seconds=args.episode_seconds,
            goal_turns=args.goal_turns,
            dr_level=0.0,
            polish=args.polish,
            obs_modality=obs_modality,
        )
        base_lr = 1.2e-4 if args.polish else 3e-4

        def lr_schedule(progress_remaining: float) -> float:
            return float(base_lr * (0.15 + 0.85 * progress_remaining))

        if args.init_model is not None:
            model = PPO.load(str(args.init_model), env=vecnorm, device=device)
            if int(model.policy.mlp_extractor.policy_dim) != policy_obs_dim:
                raise ValueError(
                    f"Loaded --init-model has policy_dim={model.policy.mlp_extractor.policy_dim}, "
                    f"which does not match --obs-modality={obs_modality!r} (expected {policy_obs_dim})."
                )
            model.learning_rate = lr_schedule
            model.lr_schedule = lr_schedule
            model.ent_coef = 0.001 if args.polish else 0.002
            model.target_kl = 0.025
            with torch.no_grad():
                model.policy.log_std.clamp_(-1.6, -1.0)
        else:
            model = PPO(
                AsymmetricActorCriticPolicy,
                vecnorm,
                learning_rate=lr_schedule,
                n_steps=n_steps,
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
                    "policy_dim": policy_obs_dim,
                    "pi_arch": (256, 256),
                    "vf_arch": (256, 256),
                    "log_std_init": -1.2,
                },
                device=device,
                seed=args.seed,
                verbose=0,
            )
        verify_zero_privilege_leakage(model)
        model.set_logger(configure(str(out_dir / "tb"), ["csv"]))

        run_meta = {
            "scene_meta": str(args.scene_meta),
            "scene_sha256": meta["scene_sha256"],
            "device": device,
            "obs_modality": obs_modality,
            "tactile_feature_dim": tactile_feature_dim_for_modality(obs_modality),
            "goal_turns": args.goal_turns,
            "episode_seconds": args.episode_seconds,
            "n_envs": n_envs,
            "n_steps": n_steps,
            "total_timesteps": args.total_timesteps,
            "seed": args.seed,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "cuda_device": (torch.cuda.get_device_name(0) if device == "cuda" else "cpu"),
            "policy_obs_dim": policy_obs_dim,
            "critic_obs_dim": critic_obs_dim,
            "act_dim": ACT_DIM,
            "fixed_wrist": True,
        }
        (out_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n")
        print(f"Starting Asymmetric Sim-to-Real PPO (device={device}): {json.dumps(run_meta)}", flush=True)

        cb = Sim2RealCurriculumCallback(
            raw_vec=raw_vec,
            vecnorm=vecnorm,
            eval_workers=eval_workers,
            out_dir=out_dir,
            scene_meta=meta,
            gait_ref=gait_ref,
            total_timesteps=args.total_timesteps,
            eval_every_updates=args.eval_every_updates,
            max_steps=max_steps,
            goal_turns=args.goal_turns,
            fixed_dr=(1.0 if args.polish else None),
            obs_modality=obs_modality,
        )
        model.learn(total_timesteps=args.total_timesteps, callback=cb, reset_num_timesteps=True, progress_bar=False)

        # Final save & export best if never saved
        model.save(str(out_dir / "final_model.zip"))
        vecnorm.save(str(out_dir / "final_vecnorm.pkl"))
        deploy_dir = out_dir / "deploy_bundle"
        if not (out_dir / "best_model.zip").exists():
            model.save(str(out_dir / "best_model.zip"))
            vecnorm.save(str(out_dir / "best_vecnorm.pkl"))
            export_info = export_deploy_actor(model, vecnorm, deploy_dir, obs_modality=obs_modality)
            write_deploy_config(meta, gait_ref, deploy_dir, goal_turns=args.goal_turns, obs_modality=obs_modality)
        else:
            export_info = json.loads((deploy_dir / "export_manifest.json").read_text())
        _audit_exported_bundle_contract(
            deploy_dir,
            obs_modality=obs_modality,
            hand_side=str(meta.get("hand_side", "left")),
            export_info=export_info,
        )
        if args.dual_bundle_root is not None:
            if should_promote_to_dual_bundle(
                best_qualified=cb.best_qualified,
                only_promote_qualified=args.only_promote_qualified,
            ):
                side = str(meta.get("hand_side", "left"))
                droot = Path(args.dual_bundle_root)
                update_dual_hand_bundle(
                    droot,
                    side=side,
                    bundle_dir=deploy_dir,
                    hand_model=str(meta.get("hand_model", "A3.2_v1.2")),
                    screw_direction=str(meta.get("screw_direction", "cw_tighten")),
                    obs_modality=obs_modality,
                    source_run=str(out_dir),
                )
                print(f"Updated dual-hand bundle manifest at {droot / 'dual_hand_manifest.json'}", flush=True)
            else:
                print(
                    f"Skipping dual-hand bundle promotion at {args.dual_bundle_root} "
                    f"(best_qualified={cb.best_qualified}, --only-promote-qualified enabled).",
                    flush=True,
                )
        print("TRAINING COMPLETE!", flush=True)
    finally:
        for w in eval_workers:
            w.close()
        if vecnorm is not None:
            vecnorm.close()
        elif raw_vec is not None:
            raw_vec.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "train"], required=True)
    p.add_argument("--scene-meta", type=Path, default=DEFAULT_SCENE_META)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--total-timesteps", type=int, default=1_800_000)
    p.add_argument("--episode-seconds", type=float, default=20.0)
    p.add_argument("--goal-turns", type=float, default=9.0)
    p.add_argument("--eval-every-updates", type=int, default=8)
    p.add_argument("--polish", action="store_true")
    p.add_argument("--enable-external-pushes", action="store_true")
    p.add_argument("--enable-per-joint-pd-backlash-dr", action="store_true")
    p.add_argument("--enable-fingertip-compliance-dr", action="store_true")
    p.add_argument("--enable-sticky-thread-dr", action="store_true")
    p.add_argument("--obs-modality", choices=VALID_MODALITIES, default=MODALITY_NO_TACTILE)
    p.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="cpu",
        help="Torch device for small-MLP PPO updates (default: cpu since Newton/MuJoCo rollouts are CPU-bound)",
    )
    p.add_argument("--init-model", type=Path, default=None)
    p.add_argument("--init-vecnorm", type=Path, default=None)
    p.add_argument("--dual-bundle-root", type=Path, default=None)
    p.add_argument(
        "--only-promote-qualified",
        action="store_true",
        help="Only update --dual-bundle-root if the run achieved best_qualified=True (protects live bundles).",
    )
    args = p.parse_args()
    if args.mode == "smoke":
        run_smoke(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()

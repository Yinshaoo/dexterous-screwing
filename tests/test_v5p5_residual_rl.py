"""0-GPU CPU-only regression & contract tests for V5.5 Residual RL (`a32_ph2_screwdriver/v5p5_residual_rl`).

Covers:
  1. M4x0.7 self-locking thread physics under pure axial load (`0/-1/-3/-5 N` -> `0.000 rad/s`),
     threshold unfixed vs self-locked contrast, and monotonic active-drive load response.
  2. Asymmetric Actor-Critic zero-privilege-leakage (`152D` and `195D`, `max_leak_diff == 0.0`)
     and near-zero residual initialization.
  3. Pure-NumPy vs PyTorch deterministic inference parity (`< 1e-6`), strict obs-dim guard,
     and non-finite input rejection.
  4. `py_compile` + static hygiene (`repo_guard.py`, zero private paths/IPs/bloat, `--gres=none`).
  5. `ContinuousPhaseRefTrajectory` periodic interpolation, `IPCWorkerClient` startup-failure FD
     cleanup, and `champion_manifest.json` integrity (including `SIM_VERIFIED_ONLY_NOT_DEPLOYED_TO_THOR`).

Run under RL env (CPU only, 0 GPUs):
    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
      python3 -m unittest -v tests/test_v5p5_residual_rl.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
V5P5_DIR = REPO_ROOT / "a32_ph2_screwdriver" / "v5p5_residual_rl"

try:
    import mujoco
except ImportError:  # pragma: no cover
    mujoco = None

try:
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
except ImportError:  # pragma: no cover
    gym = None
    torch = None
    PPO = None
    DummyVecEnv = None
    VecNormalize = None


class _DummyBoxEnv(gym.Env if gym is not None else object):
    """Minimal Gymnasium env for 0-GPU CPU PPO policy construction tests."""

    def __init__(self, obs_dim: int, act_dim: int) -> None:
        self.observation_space = gym.spaces.Box(low=-20.0, high=20.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, False, False, {}


class TestV5p5M4SelfLocking(unittest.TestCase):
    """Verify M4x0.7 self-locking thread physics under pure axial load and driving torque."""

    @unittest.skipIf(mujoco is None, "mujoco not installed in this environment")
    def test_m4_self_locking_pure_axial_zero_spin(self) -> None:
        from a32_ph2_screwdriver.v5p5_residual_rl.physics_ruler import run_self_lock_unit_test

        res = run_self_lock_unit_test(xml_path=None, duration_s=0.5)
        self.assertTrue(res["passed"])
        by_fz = {r["fz_n"]: r for r in res["pure_axial_zero_torque_v5p3"]}
        for fz in (0.0, -1.0, -3.0, -5.0):
            self.assertIn(fz, by_fz)
            self.assertAlmostEqual(by_fz[fz]["final_qd_rad_s"], 0.0, places=4)
            self.assertLess(abs(by_fz[fz]["delta_theta_deg"]), 1e-3)

        # Threshold 1.255 mNm: unfixed ideal helix spins up with axial push while self-locked stops dead
        unfixed_5n = res["threshold_1p255mnm_v5p2_unfixed"][-1]["final_qd_rad_s"]
        locked_5n = res["threshold_1p255mnm_v5p3_self_locked"][-1]["final_qd_rad_s"]
        self.assertGreater(unfixed_5n, 5.0)
        self.assertLess(locked_5n, 0.05)

        # Active 15 mNm drive slows monotonically with increasing axial load
        qds = [r["final_qd_rad_s"] for r in res["active_15mnm_v5p3_self_locked"]]
        for i in range(3):
            self.assertGreater(qds[i], qds[i + 1])


@unittest.skipIf(PPO is None or torch is None or gym is None, "torch / stable_baselines3 not installed")
class TestV5p5AsymmetricActorAndNumpyParity(unittest.TestCase):
    """Verify 0.0 privilege leakage (152D & 195D) and < 1e-6 pure-NumPy vs PyTorch parity."""

    def _build_and_check_mode(self, policy_obs_dim: int, act_dim: int, priv_obs_dim: int = 64) -> None:
        from a32_ph2_screwdriver.v5p5_residual_rl.actor_numpy import (
            NumpyActorPolicy,
            export_pure_numpy_actor,
            verify_zero_privilege_leakage,
        )
        from a32_ph2_screwdriver.v5p5_residual_rl.train_v5p5_ppo import (
            V5p5AsymmetricActorCriticPolicy,
            zero_residual_init,
        )

        critic_obs_dim = policy_obs_dim + priv_obs_dim
        vec = DummyVecEnv([lambda: _DummyBoxEnv(critic_obs_dim, act_dim)])
        vecnorm = VecNormalize(vec, norm_obs=True, norm_reward=False, clip_obs=10.0)
        # Seed non-trivial running normalization statistics
        rng = np.random.default_rng(202700 + policy_obs_dim)
        vecnorm.obs_rms.mean = rng.normal(0.0, 0.5, size=(critic_obs_dim,)).astype(np.float64)
        vecnorm.obs_rms.var = rng.uniform(0.25, 2.5, size=(critic_obs_dim,)).astype(np.float64)
        vecnorm.obs_rms.count = 1000.0

        model = PPO(
            V5p5AsymmetricActorCriticPolicy,
            vecnorm,
            device="cpu",
            policy_kwargs={
                "policy_dim": policy_obs_dim,
                "pi_arch": (256, 256),
                "vf_arch": (256, 256),
            },
            n_steps=16,
            batch_size=8,
            seed=2027,
            verbose=0,
        )

        # 1. Zero-residual init check
        zero_residual_init(model, init_log_std=-2.2)
        test_obs = np.zeros((1, critic_obs_dim), dtype=np.float32)
        act0, _ = model.predict(test_obs, deterministic=True)
        self.assertLess(float(np.max(np.abs(act0))), 0.05)

        # 2. Randomize action_net slightly so parity test exercises full non-trivial weights
        with torch.no_grad():
            model.policy.action_net.weight.copy_(
                torch.from_numpy(rng.normal(0.0, 0.05, size=model.policy.action_net.weight.shape).astype(np.float32))
            )
            model.policy.action_net.bias.copy_(
                torch.from_numpy(rng.normal(0.0, 0.1, size=model.policy.action_net.bias.shape).astype(np.float32))
            )

        # 3. Exact 0.0 privilege leakage check
        leak = verify_zero_privilege_leakage(
            model, policy_obs_dim=policy_obs_dim, priv_obs_dim=priv_obs_dim
        )
        self.assertEqual(leak, 0.0)

        # 4. Pure-NumPy export & strict < 1e-6 parity against PyTorch
        with tempfile.TemporaryDirectory() as tmpdir:
            out_npz = Path(tmpdir) / f"actor_{policy_obs_dim}d.npz"
            exp = export_pure_numpy_actor(
                model,
                vecnorm,
                out_npz,
                policy_obs_dim=policy_obs_dim,
                priv_obs_dim=priv_obs_dim,
                max_parity_err=1e-6,
            )
            self.assertEqual(exp["leak_diff"], 0.0)
            self.assertLess(exp["numpy_vs_torch_err"], 1e-6)

            np_pol = NumpyActorPolicy(out_npz)
            self.assertEqual(np_pol.policy_obs_dim, policy_obs_dim)
            self.assertEqual(np_pol.act_dim, act_dim)

            raw_batch = rng.normal(0.0, 2.0, size=(16, critic_obs_dim)).astype(np.float32)
            norm_batch = vecnorm.normalize_obs(raw_batch)
            with torch.no_grad():
                pt_acts, _ = model.predict(norm_batch, deterministic=True)
            for i in range(16):
                np_act = np_pol.act(raw_batch[i, :policy_obs_dim])
                self.assertEqual(np_act.shape, (act_dim,))
                self.assertLess(float(np.max(np.abs(np_act - pt_acts[i]))), 1e-6)

            # Strict input-dimension and finiteness guards (forbid accidentally passing critic obs)
            with self.assertRaises(ValueError):
                np_pol.act(raw_batch[0])  # critic_obs_dim != policy_obs_dim
            bad = np.zeros(policy_obs_dim, dtype=np.float32)
            bad[0] = np.nan
            with self.assertRaises(ValueError):
                np_pol.act(bad)

        vecnorm.close()

    def test_152d_20d_zero_leakage_and_numpy_parity(self) -> None:
        self._build_and_check_mode(policy_obs_dim=152, act_dim=20)

    def test_195d_21d_zero_leakage_and_numpy_parity(self) -> None:
        self._build_and_check_mode(policy_obs_dim=195, act_dim=21)


class TestV5p5ContractsAndHygiene(unittest.TestCase):
    """Verify ref trajectory math, IPC cleanup, py_compile, manifest integrity, and repo privacy."""

    def test_continuous_phase_ref_trajectory_exact_ticks_and_wrap(self) -> None:
        from a32_ph2_screwdriver.v5p5_residual_rl.v5p5_env import ContinuousPhaseRefTrajectory

        with tempfile.TemporaryDirectory() as tmpdir:
            ref_p = Path(tmpdir) / "ref.npz"
            seat = np.linspace(0.0, 0.2, 16 * 20).reshape(16, 20)
            c0 = np.linspace(0.2, 0.3, 10 * 20).reshape(10, 20)
            cyc = np.sin(np.linspace(0.0, 2.0 * np.pi, 26, endpoint=False))[:, None] * np.ones((1, 20))
            np.savez(ref_p, seat_cmds=seat, c0_cmds=c0, cycle_cmds=cyc)
            traj = ContinuousPhaseRefTrajectory(ref_p, q_home=np.zeros(20))
            self.assertEqual(traj.n_seat, 16)
            self.assertEqual(traj.n_cyc, 26)
            # Bit-exact at integer ticks
            for k in range(26):
                q_k = traj.query_cycle_continuous(k / 26.0)
                np.testing.assert_allclose(q_k, cyc[k], atol=1e-12)
            # Smooth midpoint interpolation across wrap boundary
            q_wrap = traj.query_cycle_continuous(25.5 / 26.0)
            np.testing.assert_allclose(q_wrap, 0.5 * (cyc[25] + cyc[0]), atol=1e-12)
            # Seat blend matches final seat command
            blend = traj.make_seat_blend(np.zeros(20), ramp_steps=12, power=1.0)
            self.assertEqual(blend.shape, (16, 20))
            np.testing.assert_allclose(blend[-1], seat[-1], atol=1e-12)

    @unittest.skipIf(PPO is None, "train_v5p5_ppo requires SB3")
    def test_ipc_worker_client_cleans_up_on_startup_failure(self) -> None:
        from a32_ph2_screwdriver.v5p5_residual_rl.train_v5p5_ppo import IPCWorkerClient

        with tempfile.TemporaryDirectory() as tmpdir:
            log_p = Path(tmpdir) / "bad_worker.stderr.log"
            with self.assertRaises((EOFError, RuntimeError, OSError)):
                IPCWorkerClient(["--nonexistent-flag"], log_p, worker_python=sys.executable)
            self.assertTrue(log_p.exists())
            self.assertGreater(log_p.stat().st_size, 0)

    @unittest.skipIf(PPO is None or torch is None or gym is None, "torch / stable_baselines3 not installed")
    def test_export_pure_numpy_actor_rejects_bad_parity_before_publish(self) -> None:
        from a32_ph2_screwdriver.v5p5_residual_rl.actor_numpy import export_pure_numpy_actor
        from a32_ph2_screwdriver.v5p5_residual_rl.train_v5p5_ppo import V5p5AsymmetricActorCriticPolicy

        vec = DummyVecEnv([lambda: _DummyBoxEnv(216, 20)])
        vecnorm = VecNormalize(vec, norm_obs=True, norm_reward=False, clip_obs=10.0)
        model = PPO(
            V5p5AsymmetricActorCriticPolicy,
            vecnorm,
            device="cpu",
            policy_kwargs={"policy_dim": 152, "pi_arch": (256, 256), "vf_arch": (256, 256)},
            n_steps=16,
            batch_size=8,
            seed=2027,
            verbose=0,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_npz = Path(tmpdir) / "should_not_exist.npz"
            with self.assertRaises(RuntimeError):
                export_pure_numpy_actor(
                    model,
                    vecnorm,
                    out_npz,
                    policy_obs_dim=152,
                    priv_obs_dim=64,
                    max_parity_err=0.0,
                )
            self.assertFalse(out_npz.exists(), "Failed parity check must NOT publish out_npz")
            self.assertEqual(list(Path(tmpdir).glob("*.tmp.npz")), [])
        vecnorm.close()

    def test_eval_harvest_get_env_propagates_ref_npz(self) -> None:
        import inspect
        from a32_ph2_screwdriver.v5p5_residual_rl import eval_v5p5_harvest

        sig = inspect.signature(eval_v5p5_harvest._get_env)
        self.assertIn("ref_npz", sig.parameters)
        src = inspect.getsource(eval_v5p5_harvest._get_env)
        self.assertIn("ref_npz_path=ref_npz", src)

    def test_py_compile_all_v5p5_files(self) -> None:
        py_files = sorted(V5P5_DIR.glob("*.py")) + [Path(__file__).resolve()]
        self.assertGreaterEqual(len(py_files), 8)
        for pyf in py_files:
            py_compile.compile(str(pyf), doraise=True)

    def test_slurm_template_is_strictly_0gpu(self) -> None:
        sbatch = (V5P5_DIR / "run_v5p5_arm.sbatch").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --gres=none", sbatch)
        self.assertIn("export CUDA_VISIBLE_DEVICES=\"\"", sbatch)
        self.assertNotIn("--gres=gpu", sbatch)

    def test_champion_manifest_integrity_and_honest_caveats(self) -> None:
        manifest_p = V5P5_DIR / "champion_manifest.json"
        self.assertTrue(manifest_p.exists())
        self.assertLess(manifest_p.stat().st_size, 256 * 1024)
        data = json.loads(manifest_p.read_text(encoding="utf-8"))
        self.assertEqual(data["deployment_status"], "SIM_VERIFIED_ONLY_NOT_DEPLOYED_TO_THOR")
        champ = data["champion"]
        self.assertEqual(champ["overall_champion"], "A0_final")
        self.assertTrue(champ["thor_8790_direct_compat"])
        self.assertEqual(len(champ["champion_sha256"]), 64)
        self.assertTrue(data["self_lock_unit_test"]["passed"])
        # Verify honest caveats are explicitly preserved
        lim_text = json.dumps(champ["honest_limitations_and_physics_boundaries"])
        self.assertIn("82.1%", lim_text)
        self.assertIn("-0.021 mm", lim_text)
        self.assertIn("-7.22 mm", lim_text)
        self.assertIn("0.30 mm/s", lim_text)
        self.assertIn("1-tick", lim_text.lower())
        self.assertNotIn("zero downward crush risk", lim_text.lower())
        self.assertNotIn("tracks 1:1", lim_text.lower())

    def test_repo_guard_passes_zero_leaks_and_size_limits(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "repo_guard.py")],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=f"repo_guard failed:\n{proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()

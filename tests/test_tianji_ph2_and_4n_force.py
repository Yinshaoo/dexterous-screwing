"""0-GPU CPU unit tests for <= 4.0 N compliant force guard, tool-length flange floor, and Tianji + PH2 integration.

Covers:
  1. `a32_knob_sim2real.compliant_force_guard`:
     - Per-joint flexed lever-arm motor effort caps (`tau_cap_j = f_eff * L_j`),
     - Pure proprioceptive 2 kHz substep impedance (slew bound, excess-velocity brake, smooth tanh
       deflection admittance, SDK/URDF clamping, zero privileged inputs),
     - Exact force percentile & `<= 4.0 N` compliance statistics.
  2. `a32_knob_sim2real.tianji_arm`:
     - `compute_min_board_flange_z_m()` & `TianjiWorkspaceBounds.for_tool()` (bare hand `0.140 m` vs
       PH2 screwdriver `0.350 m`, fail-closed validation on invalid/bool/negative arguments, and
       board-frame flange floor enforcement).
  3. `a32_knob_sim2real.gait_math` & `PH2RealHardwareController`:
     - Optional compliant cadence/residual bounds & fail-closed range validation.
  4. `a32_knob_sim2real.preflight_real_deploy --task ph2_screwdriver`:
     - Pure-NumPy synthetic PH2 bundle preflight + dry-run + `0.350 m` flange floor enforcement +
       fail-closed inverted fixture normal rejection (zero external assets required).
  5. `a32_ph2_screwdriver.tianji_ph2_scene`:
     - Column side-mount 27-DoF Tianji M6-S + A3.2_v1.2 + PH2 screwdriver scene assembly, IK accuracy,
       joint/coupling margins, and zero-collision check (executed when staged Tianji/v1.2 assets exist).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from a32_knob_sim2real.compliant_force_guard import (
    A32_V12_FLEXED_LEVER_ARM_M_20,
    DEFAULT_KNOB_COMPLIANT_GUARD,
    DEFAULT_PH2_COMPLIANT_GUARD,
    CompliantForceGuardConfig,
    apply_compliant_substep_impedance,
    compute_force_statistics,
)
from a32_knob_sim2real.gait_math import compute_residual_target_20
from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT
from a32_knob_sim2real.preflight_real_deploy import run_preflight_checks
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    build_modality_metadata,
)
from a32_knob_sim2real.tianji_arm import (
    DEFAULT_PH2_FIXTURE_HEIGHT_M,
    DEFAULT_PH2_GRIP_OVERLAP_M,
    DEFAULT_PH2_TOOL_LENGTH_M,
    TianjiSafetyAbortError,
    TianjiWorkspaceBounds,
    compute_min_board_flange_z_m,
    pose_xyz_rpy_to_se3,
)
from a32_ph2_screwdriver.deploy_real_screwdriver import (
    ACT_DIM,
    DeploymentContractError,
    PH2RealHardwareController,
)
from a32_knob_sim2real.tactile_proxy import tactile_feature_dim_for_modality

PROPRIO_OBS_DIM = 152
from a32_ph2_screwdriver.tianji_ph2_scene import (
    DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG,
    DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M,
    PH2_FIXED_BASE_TABLE_Z_M,
    build_tianji_ph2_scene,
)


def _make_synthetic_ph2_bundle(
    root: Path,
    *,
    hand_side: str = "left",
    obs_modality: str = MODALITY_NO_TACTILE,
) -> tuple[Path, Path]:
    """Create a minimal zero-external-asset PH2 bundle + scene_meta.json for CPU preflight tests."""
    root.mkdir(parents=True, exist_ok=True)
    pdim = PROPRIO_OBS_DIM + tactile_feature_dim_for_modality(obs_modality)
    h0, h1 = 16, 16
    rng = np.random.default_rng(77 if hand_side == "left" else 88)
    np.savez(
        root / "actor_policy_weights.npz",
        policy_obs_dim=np.int64(pdim),
        act_dim=np.int64(ACT_DIM),
        obs_mean=np.zeros(pdim, dtype=np.float64),
        obs_var=np.ones(pdim, dtype=np.float64),
        obs_eps=np.float64(1e-8),
        clip_obs=np.float64(10.0),
        w0=rng.normal(0.0, 0.04, size=(h0, pdim)).astype(np.float32),
        b0=np.zeros(h0, dtype=np.float32),
        ln0_w=np.ones(h0, dtype=np.float32),
        ln0_b=np.zeros(h0, dtype=np.float32),
        ln0_eps=np.float64(1e-5),
        w1=rng.normal(0.0, 0.04, size=(h1, h0)).astype(np.float32),
        b1=np.zeros(h1, dtype=np.float32),
        ln1_w=np.ones(h1, dtype=np.float32),
        ln1_b=np.zeros(h1, dtype=np.float32),
        ln1_eps=np.float64(1e-5),
        w_out=rng.normal(0.0, 0.01, size=(ACT_DIM, h1)).astype(np.float32),
        b_out=np.zeros(ACT_DIM, dtype=np.float32),
    )

    q_home = np.clip(np.zeros(ACT_DIM, dtype=np.float64), SDK2_SAFE_LOWER_RAD_20, SDK2_SAFE_UPPER_RAD_20)
    q_open = np.clip(np.zeros(ACT_DIM, dtype=np.float64), SDK2_SAFE_LOWER_RAD_20, SDK2_SAFE_UPPER_RAD_20)
    ref_path = root / "reference_cycle.npz"
    seat_cmds = np.tile(q_home, (6, 1))
    c0_cmds = np.tile(q_home, (10, 1))
    cycle_cmds = np.tile(q_home, (20, 1))
    np.savez(
        ref_path,
        seat_cmds=seat_cmds,
        c0_cmds=c0_cmds,
        cycle_cmds=cycle_cmds,
        hand_side=np.array(hand_side),
    )
    ref_sha = hashlib.sha256(ref_path.read_bytes()).hexdigest()

    cfg = {
        "schema_version": "a32_ph2_v12_deploy_v1",
        "task": "a32_v12_ph2_screwdriver",
        "hand_model": A3_HAND_MODEL_V12,
        "hand_side": hand_side,
        "obs_modality": obs_modality,
        "modality_metadata": build_modality_metadata(
            obs_modality,
            hand_side=hand_side,
            proprio_obs_dim=PROPRIO_OBS_DIM,
            calibrated_for_hardware=False,
        ),
        "sdk_version": A3_SDK_VERSION,
        "screw_direction": "cw_tighten",
        "fixed_wrist": True,
        "control_hz": 50.0,
        "base_freq_hz": 0.633,
        "blend_steps": 15,
        "residual_max_rad": 0.35,
        "residual_alpha": 0.65,
        "residual_gain": 0.1225,
        "proprio_obs_dim": PROPRIO_OBS_DIM,
        "policy_obs_dim": pdim,
        "act_dim": ACT_DIM,
        "zero_priv_leakage_diff": 0.0,
        "numpy_vs_pytorch_max_err": 1.2e-7,
        "q_home_rad": q_home.tolist(),
        "q_open_rad": q_open.tolist(),
        "urdf_lower_20": SDK2_SAFE_LOWER_RAD_20.tolist(),
        "urdf_upper_20": SDK2_SAFE_UPPER_RAD_20.tolist(),
        "sdk2_lower_20": SDK2_SAFE_LOWER_RAD_20.tolist(),
        "sdk2_upper_20": SDK2_SAFE_UPPER_RAD_20.tolist(),
        "reference_cycle_file": "reference_cycle.npz",
        "reference_cycle_sha256": ref_sha,
        "reference_cycle_steps": 20,
    }
    (root / "deploy_config.json").write_text(json.dumps(cfg, indent=2))
    (root / "export_manifest.json").write_text(
        json.dumps(
            {
                "zero_priv_leakage_diff": 0.0,
                "numpy_vs_pytorch_max_err": 1.2e-7,
                "hand_model": A3_HAND_MODEL_V12,
                "hand_side": hand_side,
                "obs_modality": obs_modality,
            },
            indent=2,
        )
    )

    q_raw = np.array(
        [0.3595, 0.0326, 0.9325, 0.0066] if hand_side == "left" else [0.3595, -0.0326, 0.9325, -0.0066],
        dtype=np.float64,
    )
    q_unit = (q_raw / np.linalg.norm(q_raw)).tolist()
    scene_meta_path = root / "scene_meta.json"
    scene_meta_path.write_text(
        json.dumps(
            {
                "hand_model": A3_HAND_MODEL_V12,
                "hand_side": hand_side,
                "hand_position_m": [-0.023, 0.003 if hand_side == "left" else -0.003, 0.4555],
                "hand_quaternion_wxyz": q_unit,
            },
            indent=2,
        )
    )
    return root, scene_meta_path


class TestCompliantForceGuard(unittest.TestCase):
    def test_per_joint_lever_arm_effort_scaling(self) -> None:
        self.assertEqual(A32_V12_FLEXED_LEVER_ARM_M_20.shape, (20,))
        for cfg in (DEFAULT_KNOB_COMPLIANT_GUARD, DEFAULT_PH2_COMPLIANT_GUARD):
            eff = cfg.per_joint_effort_limits_nm()
            self.assertEqual(eff.shape, (20,))
            self.assertTrue(np.all(eff >= cfg.min_effort_nm - 1e-12))
            self.assertTrue(np.all(eff <= cfg.max_effort_nm + 1e-12))
            # Short-lever distal DIP/IP joints strictly capped below proximal MCP joints
            self.assertLess(eff[3], eff[0])
            self.assertLess(eff[7], eff[4])
            self.assertLess(eff[11], eff[8])
            self.assertLess(eff[15], eff[12])
            self.assertLess(eff[19], eff[16])

    def test_substep_impedance_slew_admittance_and_velocity_brake(self) -> None:
        lo = SDK2_SAFE_LOWER_RAD_20.copy()
        hi = SDK2_SAFE_UPPER_RAD_20.copy()
        q_prev = np.zeros(20, dtype=np.float64)
        q_des = np.full(20, 0.80, dtype=np.float64)
        q_meas = np.zeros(20, dtype=np.float64)
        qd_meas = np.zeros(20, dtype=np.float64)
        dt = 0.0005  # 2 kHz

        # 1. Slew bound & smooth tanh deflection cap (12 active joints for knob mode)
        cfg = DEFAULT_KNOB_COMPLIANT_GUARD
        q_cmd, q_eff = apply_compliant_substep_impedance(
            q_prev, q_des, q_meas, qd_meas, lo, hi, dt, cfg
        )
        max_step = cfg.slew_rad_s * dt
        self.assertLessEqual(float(np.max(np.abs(q_cmd - q_prev))), max_step + 1e-12)
        # Inactive joints [12..19] receive pure slewed q_cmd without admittance deflection clipping
        np.testing.assert_allclose(q_eff[12:], q_cmd[12:])

        # 2. Large penetration command gets smoothly bounded by tanh(e / e_cap) * e_cap
        q_prev_pen = np.full(20, 0.50, dtype=np.float64)
        _, q_eff_pen = apply_compliant_substep_impedance(
            q_prev_pen, q_prev_pen, q_meas, qd_meas, lo, hi, dt, cfg
        )
        ecap = cfg.per_joint_deflection_cap_rad()
        self.assertTrue(np.all(q_eff_pen[:12] <= ecap[:12] + 1e-9))

        # 3. Excess closing speed activates damping brake (`qd > qd_cap` reduces `q_eff`)
        qd_fast = np.full(20, 2.0, dtype=np.float64)
        _, q_eff_fast = apply_compliant_substep_impedance(
            q_prev_pen, q_prev_pen, q_meas, qd_fast, lo, hi, dt, cfg
        )
        self.assertTrue(np.all(q_eff_fast[:12] < q_eff_pen[:12]))

        # 4. Disabled guard passes target through clamped cleanly to URDF bounds
        off = CompliantForceGuardConfig(enabled=False)
        q_cmd_off, q_eff_off = apply_compliant_substep_impedance(
            q_prev, q_des, q_meas, qd_fast, lo, hi, dt, off
        )
        np.testing.assert_allclose(q_cmd_off, q_des)
        np.testing.assert_allclose(q_eff_off, np.clip(q_des, lo, hi))

    def test_force_statistics_exact(self) -> None:
        empty = compute_force_statistics([])
        self.assertEqual(empty["count"], 0)
        self.assertEqual(empty["pct_le_4N"], 100.0)
        vals = [1.0] * 90 + [2.5] * 5 + [3.8] * 4 + [4.5]
        st = compute_force_statistics(vals, limit_n=4.0)
        self.assertEqual(st["count"], 100)
        self.assertAlmostEqual(st["max_n"], 4.5, places=3)
        self.assertEqual(st["over_4N_count"], 1)
        self.assertAlmostEqual(st["pct_le_4N"], 99.0, places=2)
        self.assertGreater(st["p99_n"], st["p95_n"])
        self.assertGreaterEqual(st["p95_n"], st["p90_n"])

    def test_gait_math_compliant_cadence_and_residual_scaling(self) -> None:
        q_start = np.zeros(20, dtype=np.float64)
        knots12 = np.full((64, 12), 0.10, dtype=np.float64)
        q_rl8 = np.zeros(8, dtype=np.float64)
        res0 = np.zeros(12, dtype=np.float64)
        act_max = np.ones(13, dtype=np.float64)
        q_full, res_full, _, f_full = compute_residual_target_20(
            act_max,
            knots12=knots12,
            q_start20=q_start,
            q_rl_curled8=q_rl8,
            lower12=SDK2_SAFE_LOWER_RAD_20[:12],
            upper12=SDK2_SAFE_UPPER_RAD_20[:12],
            res12_state=res0,
            phi=0.25,
            step_idx=50,
        )
        q_soft, res_soft, _, f_soft = compute_residual_target_20(
            act_max,
            knots12=knots12,
            q_start20=q_start,
            q_rl_curled8=q_rl8,
            lower12=SDK2_SAFE_LOWER_RAD_20[:12],
            upper12=SDK2_SAFE_UPPER_RAD_20[:12],
            res12_state=res0,
            phi=0.25,
            step_idx=50,
            min_freq_hz=0.72,
            max_freq_hz=0.88,
            residual_scale=0.5,
        )
        self.assertGreater(f_full, 1.5)
        self.assertAlmostEqual(f_soft, 0.88, places=6)
        self.assertLess(float(np.max(np.abs(res_soft))), float(np.max(np.abs(res_full))))
        self.assertLess(float(np.max(q_soft[:12])), float(np.max(q_full[:12])))


class TestToolLengthFlangeFloorAndPreflight(unittest.TestCase):
    def test_compute_min_board_flange_z_m_and_workspace_bounds(self) -> None:
        self.assertAlmostEqual(compute_min_board_flange_z_m(), 0.140, places=6)
        ph2_floor = compute_min_board_flange_z_m(
            tool_length_m=DEFAULT_PH2_TOOL_LENGTH_M,
            fixture_height_m=DEFAULT_PH2_FIXTURE_HEIGHT_M,
            grip_overlap_m=DEFAULT_PH2_GRIP_OVERLAP_M,
        )
        self.assertAlmostEqual(ph2_floor, 0.350, places=6)

        bounds = TianjiWorkspaceBounds.for_tool(
            tool_length_m=DEFAULT_PH2_TOOL_LENGTH_M,
            fixture_height_m=DEFAULT_PH2_FIXTURE_HEIGHT_M,
            grip_overlap_m=DEFAULT_PH2_GRIP_OVERLAP_M,
        )
        self.assertAlmostEqual(bounds.min_board_flange_z_m, 0.350, places=6)
        self.assertAlmostEqual(bounds.max_reach_m, 0.696, places=6)

        T_board = np.eye(4, dtype=np.float64)
        T_flange_ok = pose_xyz_rpy_to_se3((0.0, 0.0, 0.390), (0.0, 0.0, 0.0))
        bounds.check_flange_in_board_frame(T_flange_ok, T_board)

        T_flange_low = pose_xyz_rpy_to_se3((0.0, 0.0, 0.250), (0.0, 0.0, 0.0))
        with self.assertRaises(TianjiSafetyAbortError):
            bounds.check_flange_in_board_frame(T_flange_low, T_board)

        for bad in (-0.01, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                compute_min_board_flange_z_m(tool_length_m=bad)  # type: ignore[arg-type]

    def test_ph2_controller_rejects_invalid_scales(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_ph2_ctrl_") as td:
            bdir, _ = _make_synthetic_ph2_bundle(Path(td) / "b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, dry_run=True, ref_playback_scale=0.0)
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(bdir, hand_side="left", obs_modality=MODALITY_NO_TACTILE, dry_run=True, residual_scale=-0.1)

    def test_preflight_ph2_2x2_and_fail_closed_gates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_ph2_pf_") as td:
            for side in ("left", "right"):
                for mod in (MODALITY_NO_TACTILE, MODALITY_WITH_TACTILE):
                    bdir, sm_path = _make_synthetic_ph2_bundle(
                        Path(td) / f"{side}_{mod}",
                        hand_side=side,
                        obs_modality=mod,
                    )
                    rep = run_preflight_checks(
                        bdir,
                        hand_side=side,
                        obs_modality=mod,
                        task="ph2_screwdriver",
                        fixed_scene_meta=sm_path,
                        run_dry_run=True,
                    )
                    self.assertTrue(rep["preflight_passed"], msg=f"{side}/{mod}: {rep['blocking_issues']}")
                    self.assertAlmostEqual(rep["workspace_bounds"]["min_board_flange_z_m"], 0.350, places=6)
                    self.assertTrue(rep["checks"]["flange_to_palm_transform"]["workspace_bounds_ok"])
                    self.assertLess(rep["checks"]["flange_to_palm_transform"]["roundtrip_pos_err_m"], 1e-12)
                    self.assertTrue(rep["checks"]["dry_run"]["dry_run_ok"])
                    self.assertTrue(rep["checks"]["dry_run"]["estop_latched_ok"])

            # Fail-closed test 1: inverted board orientation (world normal points down) must block
            bdir_l, sm_l = _make_synthetic_ph2_bundle(Path(td) / "bad_orient", hand_side="left")
            rep_bad = run_preflight_checks(
                bdir_l,
                hand_side="left",
                obs_modality=MODALITY_NO_TACTILE,
                task="ph2_screwdriver",
                fixed_scene_meta=sm_l,
                board_rpy_deg=(-90.0, 0.0, 90.0),
            )
            self.assertFalse(rep_bad["preflight_passed"])
            self.assertTrue(any("non-upward world normal" in b for b in rep_bad["blocking_issues"]))

            # Fail-closed test 2: missing scene_meta / nominal palm pose must block
            bdir_np, sm_np = _make_synthetic_ph2_bundle(Path(td) / "no_pose", hand_side="left")
            sm_np.unlink()
            rep_np = run_preflight_checks(
                bdir_np,
                hand_side="left",
                obs_modality=MODALITY_NO_TACTILE,
                task="ph2_screwdriver",
            )
            self.assertFalse(rep_np["preflight_passed"])


class TestTianjiPH2ColumnSideMountScene(unittest.TestCase):
    def test_default_ph2_fixture_constants(self) -> None:
        self.assertAlmostEqual(PH2_FIXED_BASE_TABLE_Z_M, 0.080, places=6)
        for side in ("left", "right"):
            xyz = DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M[side]
            rpy = DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG[side]
            self.assertAlmostEqual(xyz[2], 0.750, places=6)
            self.assertEqual(len(rpy), 3)

    def test_build_27dof_column_side_mount_ph2_scene_if_assets_staged(self) -> None:
        from a32_knob_sim2real.tianji_sim_scene import verify_staged_tianji_assets

        stage_root = DEFAULT_DATA_ROOT / "platform-migration" / "a32-ph2-v12-residual-2x2-stage3"
        try:
            verify_staged_tianji_assets()
        except Exception:
            self.skipTest("Staged Tianji M6-S assets not present on this host")
        if not (stage_root / "scene_left" / "scene_meta.json").is_file():
            self.skipTest("Staged PH2 v1.2 scene_meta.json not present on this host")

        with tempfile.TemporaryDirectory(prefix="test_tj_ph2_scene_") as td:
            for side in ("left", "right"):
                sm_fixed = json.loads((stage_root / f"scene_{side}" / "scene_meta.json").read_text())
                meta = build_tianji_ph2_scene(
                    hand_side=side,
                    nominal_palm_in_fixed_scene_xyz_m=sm_fixed["hand_position_m"],
                    nominal_palm_quat_wxyz=sm_fixed["hand_quaternion_wxyz"],
                    q_home_rad_20=sm_fixed["q_home_rad"],
                    q_open_rad_20=sm_fixed["q_open_rad"],
                    out_dir=Path(td) / side,
                )
                self.assertEqual(meta["mount_configuration"], "robot_sim_platform_column_side_mount")
                self.assertEqual(meta["nu"], 27)
                self.assertEqual(meta["hand_model"], A3_HAND_MODEL_V12)
                self.assertAlmostEqual(meta["tool_length_safety"]["min_board_flange_z_m"], 0.350, places=6)
                self.assertGreaterEqual(
                    meta["tool_length_safety"]["engage_flange_z_in_fixture_m"],
                    meta["tool_length_safety"]["min_board_flange_z_m"],
                )
                ik = meta["ik_verification"]
                self.assertLess(ik["engage_pos_err_mm"], 0.1)
                self.assertLess(ik["engage_rot_err_deg"], 0.05)
                self.assertLess(ik["clear_pos_err_mm"], 0.1)
                self.assertGreaterEqual(ik["min_joint_margin_deg"], 20.0)
                self.assertGreaterEqual(ik["min_j67_coupling_margin_deg"], 25.0)
                self.assertEqual(ik["max_deep_penetrations_at_start"], 0)

    def test_run_tianji_ph2_cli_default_max_seconds_matches_api(self) -> None:
        """[P1-4] CLI --max-seconds default must match run_tianji_ph2_demo() (65.0 s, not 16.0 s)."""
        import inspect
        from a32_ph2_screwdriver.run_tianji_ph2_demos import _build_arg_parser, run_tianji_ph2_demo

        api_default = inspect.signature(run_tianji_ph2_demo).parameters["max_seconds"].default
        args = _build_arg_parser().parse_args([
            "--hand-side", "left",
            "--obs-modality", "no_tactile",
            "--bundle", "b",
            "--fixed-scene-meta", "s.json",
            "--out-dir", "out",
        ])
        self.assertAlmostEqual(float(api_default), 65.0, places=6)
        self.assertAlmostEqual(float(args.max_seconds), float(api_default), places=6)

    def test_preflight_ph2_reports_ph2_default_board_in_world(self) -> None:
        """[P2-2] preflight_real_deploy --task ph2_screwdriver reports DEFAULT_PH2_FIXTURE_IN_WORLD_*."""
        with tempfile.TemporaryDirectory(prefix="test_ph2_world_") as td:
            for side in ("left", "right"):
                bdir, sm_path = _make_synthetic_ph2_bundle(
                    Path(td) / side, hand_side=side, obs_modality=MODALITY_NO_TACTILE
                )
                rep = run_preflight_checks(
                    bdir,
                    hand_side=side,
                    obs_modality=MODALITY_NO_TACTILE,
                    task="ph2_screwdriver",
                    fixed_scene_meta=sm_path,
                )
                self.assertTrue(rep["preflight_passed"], msg=str(rep["blocking_issues"]))
                np.testing.assert_allclose(
                    rep["default_board_in_world"]["xyz_m"],
                    list(DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M[side]),
                    atol=1e-9,
                )
                np.testing.assert_allclose(
                    rep["default_board_in_world"]["rpy_deg"],
                    list(DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG[side]),
                    atol=1e-9,
                )

    def test_deploy_real_hand_stall_monitor_uses_instance_blend_steps(self) -> None:
        """[P2-3] Sim2RealKnobController stall monitor must gate on self.blend_steps + 40, not BLEND_STEPS."""
        from a32_knob_sim2real.deploy_real_hand import Sim2RealKnobController
        from a32_knob_sim2real.gait_math import BLEND_STEPS
        from tests.test_tianji_arm_adapter import _make_synthetic_bundle

        with tempfile.TemporaryDirectory(prefix="test_stall_blend_") as td:
            bdir = _make_synthetic_bundle(Path(td) / "knob_b", hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            custom_blend = BLEND_STEPS + 35  # 55 > BLEND_STEPS(20)
            ctrl = Sim2RealKnobController(
                bdir,
                hand_side="left",
                obs_modality=MODALITY_NO_TACTILE,
                startup_ramp_s=0.0,
                stall_err_thresh_rad=0.05,
                stall_hold_s=0.10,
                blend_steps=custom_blend,
                dry_run=True,
            )
            q_zero = np.zeros(20, dtype=np.float64)
            ctrl.reset(q_zero)
            # Force large tracking error well beyond BLEND_STEPS + 40 (=60) but <= custom_blend + 40 (=95)
            q_stuck = np.clip(np.full(20, -0.35, dtype=np.float64), SDK2_SAFE_LOWER_RAD_20, SDK2_SAFE_UPPER_RAD_20)
            for _ in range(custom_blend + 40):
                ctrl.q_cmd20[:12] = 0.25
                _, tel = ctrl.step(q_stuck, np.zeros(20, dtype=np.float64))
            self.assertEqual(ctrl.stall_counter, 0)
            self.assertFalse(tel["stall_detected"])

            # Once policy_step_idx > custom_blend + 40, stall counter MUST increment and latch
            for _ in range(10):
                ctrl.q_cmd20[:12] = 0.25
                _, tel = ctrl.step(q_stuck, np.zeros(20, dtype=np.float64))
            self.assertGreater(ctrl.stall_counter, 0)
            self.assertTrue(tel["stall_detected"])


if __name__ == "__main__":
    unittest.main()

"""CPU-only unit & regression tests for A3.2 v1.2 assets, SDK 2.0.0, chirality guard, dual bundles, renderer & repo_guard."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from a32_knob_sim2real.deploy_real_hand import Sim2RealKnobController, resolve_side_bundle_dir, run_sdk2_dry_run
from a32_knob_sim2real.hand_v12 import (
    DEFAULT_DATA_ROOT,
    load_hand_asset,
    pad_belly_zones,
    pad_frames,
)
from a32_knob_sim2real.render_sim2real_video import camera_presets_for_side, resolve_hand_base_link
from a32_knob_sim2real.train_sim2real_ppo import compute_eval_score, should_promote_to_dual_bundle
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_LEGACY,
    A3_HAND_MODEL_V12,
    A3_JOINT_ENUM_NAMES,
    A3_SDK_VERSION,
    A32_URDF_JOINT_ORDER,
    ChiralityViolationError,
    SDK2LimitViolationError,
    SDK2_LOWER_RAD_20,
    SDK2_ROTARY_MASK,
    SDK2_UPPER_RAD_20,
    actuator_to_angles_deg_20,
    actuator_to_hand_slots,
    angles_deg_to_actuator_20,
    assert_no_chiral_mirror_fabrication,
    clamp_rad_for_sdk2,
    mirror_left_to_right_chirality_effect,
    package_dual_hand_bundle,
    rad_to_sdk2_deg,
    sdk2_deg_to_rad,
    sdk2_rotary_violations,
    update_dual_hand_bundle,
    validate_dual_hand_bundle,
)


def _load_repo_guard_module():
    guard_path = Path(__file__).resolve().parents[1] / "scripts" / "repo_guard.py"
    spec = importlib.util.spec_from_file_location("repo_guard", guard_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_dummy_npz(path: Path, value: float) -> None:
    np.savez(path, w0=np.full((2, 2), value, dtype=np.float32))


class TestA32V12SDK2DualHand(unittest.TestCase):
    def test_sdk2_joint_order_and_stroke_roundtrip(self) -> None:
        self.assertEqual(A3_SDK_VERSION, "2.0.0")
        self.assertEqual(len(A3_JOINT_ENUM_NAMES), 20)
        self.assertEqual(len(A32_URDF_JOINT_ORDER), 20)

        # Verify SDK 2.0.0 updated pinky PIP stroke (index 18, slot #1) = 16.939022 mm at 90 deg
        q_deg = np.array([
            90.0, 65.0, 45.0, 30.0,
            60.0, -10.0, 50.0, 25.0,
            55.0, 5.0, 40.0, 20.0,
            70.0, 0.0, 80.0, 60.0,
            75.0, 12.0, 90.0, 90.0,
        ], dtype=np.float64)
        act = angles_deg_to_actuator_20(q_deg)
        self.assertAlmostEqual(float(act[18]), 16.939022, places=4)
        self.assertAlmostEqual(float(act[19]), 12.437477, places=4)
        q_lin90 = np.full(20, 90.0) * np.array([0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1])
        self.assertAlmostEqual(float(angles_deg_to_actuator_20(q_lin90)[4]), 19.627779, places=4)

        q_back = actuator_to_angles_deg_20(act)
        self.assertLess(float(np.max(np.abs(q_back - q_deg))), 1e-6)

        self_pos, mit_out = actuator_to_hand_slots(act)
        self.assertEqual(self_pos.shape, (18,))
        self.assertEqual(mit_out.shape, (2,))
        self.assertAlmostEqual(float(mit_out[1]), 90.0, places=9)  # ThumbRoll -> MIT 1
        self.assertAlmostEqual(float(mit_out[0]), 65.0, places=9)  # ThumbFlex -> MIT 0
        self.assertAlmostEqual(float(self_pos[1]), float(act[18]), places=9)

    def test_sdk2_strict_rotary_rejection_and_float32_boundary_roundtrip(self) -> None:
        # P0-4 regression: exact boundary ThumbFlex=1.74, ThumbRoll=2.09, Yaw=+/-0.35 must NOT round above cap in float32!
        q_hi = SDK2_UPPER_RAD_20.copy()
        q_lo = SDK2_LOWER_RAD_20.copy()
        for q_edge in (q_hi, q_lo):
            deg32 = rad_to_sdk2_deg(q_edge, strict=True)
            self.assertEqual(deg32.dtype, np.float32)
            for i in range(20):
                if not SDK2_ROTARY_MASK[i]:
                    continue
                rad_f64 = math.radians(float(deg32[i]))
                rad_f32 = float(np.deg2rad(np.float32(deg32[i])))
                self.assertGreaterEqual(rad_f64, float(SDK2_LOWER_RAD_20[i]))
                self.assertLessEqual(rad_f64, float(SDK2_UPPER_RAD_20[i]))
                self.assertGreaterEqual(rad_f32, float(SDK2_LOWER_RAD_20[i]))
                self.assertLessEqual(rad_f32, float(SDK2_UPPER_RAD_20[i]))

        # URDF allows ThumbRoll up to 130 deg (2.2689 rad), but SDK 2.0.0 rejects > 2.09 rad (119.75 deg)
        q_bad = np.zeros(20, dtype=np.float64)
        q_bad[0] = math.radians(125.0)
        self.assertEqual(len(sdk2_rotary_violations(q_bad)), 1)
        with self.assertRaises(SDK2LimitViolationError):
            rad_to_sdk2_deg(q_bad, strict=True)

        q_bad2 = np.zeros(20, dtype=np.float64)
        q_bad2[1] = math.radians(100.0)
        with self.assertRaises(SDK2LimitViolationError):
            rad_to_sdk2_deg(q_bad2, strict=True)

        q_bad3 = np.zeros(20, dtype=np.float64)
        q_bad3[5] = 0.40
        with self.assertRaises(SDK2LimitViolationError):
            rad_to_sdk2_deg(q_bad3, strict=True)

        q_clamped = clamp_rad_for_sdk2(q_bad)
        deg = rad_to_sdk2_deg(q_clamped, strict=True)
        self.assertEqual(deg.dtype, np.float32)
        self.assertLessEqual(math.radians(float(deg[0])), 2.09)
        self.assertLess(float(np.max(np.abs(sdk2_deg_to_rad(deg) - q_clamped))), 1e-4)

    def test_chirality_guard_dual_bundle_validation_and_source_run_preservation(self) -> None:
        self.assertEqual(mirror_left_to_right_chirality_effect("cw_tighten"), "ccw_loosen")
        with self.assertRaises(ChiralityViolationError):
            assert_no_chiral_mirror_fabrication(
                source_side="left",
                target_side="right",
                source_screw_direction="cw_tighten",
                target_screw_direction="cw_tighten",
                is_mirrored_copy=True,
            )

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            l_src = troot / "src_left"
            r_src = troot / "src_right"
            l_src.mkdir()
            r_src.mkdir()
            _write_dummy_npz(l_src / "actor_policy_weights.npz", 1.0)
            (l_src / "deploy_config.json").write_text(json.dumps({
                "hand_model": A3_HAND_MODEL_V12, "hand_side": "left", "sdk_version": "2.0.0", "screw_direction": "cw_tighten"
            }))
            _write_dummy_npz(r_src / "actor_policy_weights.npz", 2.0)
            (r_src / "deploy_config.json").write_text(json.dumps({
                "hand_model": A3_HAND_MODEL_V12, "hand_side": "right", "sdk_version": "2.0.0", "screw_direction": "cw_tighten"
            }))

            # P0-2 regression: sequential update_dual_hand_bundle preserves unchanged side's original source_run!
            dual = troot / "dual_shared"
            update_dual_hand_bundle(dual, side="left", bundle_dir=l_src, source_run="/runs/ppo-left-32881")
            m1 = validate_dual_hand_bundle(dual, require_both_ready=False)
            self.assertEqual(m1["sides"]["left"]["source_run"], "/runs/ppo-left-32881")
            self.assertEqual(m1["sides"]["right"]["status"], "pending_retrain")
            with self.assertRaises(ValueError):
                validate_dual_hand_bundle(dual, require_both_ready=True)

            update_dual_hand_bundle(dual, side="right", bundle_dir=r_src, source_run="/runs/ppo-right-32882")
            m2 = validate_dual_hand_bundle(dual, require_both_ready=True)
            self.assertEqual(m2["sides"]["left"]["source_run"], "/runs/ppo-left-32881")
            self.assertEqual(m2["sides"]["right"]["source_run"], "/runs/ppo-right-32882")
            self.assertIn("hardware_linkage_note", m2["sides"]["right"])

            # P1-2 check: resolve_side_bundle_dir resolves right/ when hand_side="right"
            self.assertEqual(resolve_side_bundle_dir(dual, hand_side="right"), dual / "right")
            self.assertEqual(resolve_side_bundle_dir(dual, hand_side="left"), dual / "left")

            # P1-1 regression: re-zipped identical array contents rejected as ChiralityViolationError
            r_rezip = troot / "src_right_rezip"
            r_rezip.mkdir()
            np.savez_compressed(r_rezip / "actor_policy_weights.npz", w0=np.full((2, 2), 1.0, dtype=np.float32))
            (r_rezip / "deploy_config.json").write_text(json.dumps({
                "hand_model": A3_HAND_MODEL_V12, "hand_side": "right", "sdk_version": "2.0.0", "screw_direction": "cw_tighten"
            }))
            with self.assertRaises(ChiralityViolationError):
                package_dual_hand_bundle(troot / "dual_rezip", left_bundle_dir=l_src, right_bundle_dir=r_rezip)

            # P1-1 regression: validate_dual_hand_bundle rejects ccw_loosen & missing required files_sha256 keys
            bad_dir_bundle = troot / "dual_ccw"
            shutil.copytree(dual, bad_dir_bundle)
            rcfg_p = bad_dir_bundle / "right" / "deploy_config.json"
            rcfg = json.loads(rcfg_p.read_text())
            rcfg["screw_direction"] = "ccw_loosen"
            rcfg_p.write_text(json.dumps(rcfg))
            # Update manifest SHA so only the screw_direction guard triggers
            m_ccw = json.loads((bad_dir_bundle / "dual_hand_manifest.json").read_text())
            import hashlib
            m_ccw["sides"]["right"]["files_sha256"]["deploy_config.json"] = hashlib.sha256(rcfg_p.read_bytes()).hexdigest()
            (bad_dir_bundle / "dual_hand_manifest.json").write_text(json.dumps(m_ccw))
            with self.assertRaises(ChiralityViolationError):
                validate_dual_hand_bundle(bad_dir_bundle, require_both_ready=True)

            bad_sha_bundle = troot / "dual_missing_sha"
            shutil.copytree(dual, bad_sha_bundle)
            m_bad = json.loads((bad_sha_bundle / "dual_hand_manifest.json").read_text())
            m_bad["sides"]["left"]["files_sha256"].pop("actor_policy_weights.npz")
            (bad_sha_bundle / "dual_hand_manifest.json").write_text(json.dumps(m_bad))
            with self.assertRaises(ValueError):
                validate_dual_hand_bundle(bad_sha_bundle, require_both_ready=False)

    def test_render_base_link_and_right_camera_mirror(self) -> None:
        # P0-1 & P2-4 regression
        self.assertEqual(resolve_hand_base_link({"hand_base_link": "palm_link"}), "palm_link")
        self.assertEqual(resolve_hand_base_link({}), "base_link")
        l_cam1, l_cam2 = camera_presets_for_side("left")
        r_cam1, r_cam2 = camera_presets_for_side("right")
        self.assertAlmostEqual(l_cam1["azimuth"], -r_cam1["azimuth"])
        self.assertAlmostEqual(l_cam2["azimuth"], -r_cam2["azimuth"])
        self.assertAlmostEqual(l_cam1["lookat"][1], -r_cam1["lookat"][1])
        self.assertAlmostEqual(l_cam2["lookat"][1], -r_cam2["lookat"][1])

    def test_repo_guard_ipv4_bypass_and_markdown_hygiene(self) -> None:
        # P0-3 & P1-3 regression (build synthetic RFC5737 test IPs dynamically so repo_guard stays green)
        rg = _load_repo_guard_module()
        ip_a = ".".join(("203", "0", "113", "42"))
        ip_b = ".".join(("198", "51", "100", "7"))
        for leak_line in (
            f'server = "{ip_a}"',
            f"ipv4: {ip_b}",
            f"ssh dev@{ip_a}",
            f"env_host={ip_b}",
            f"vpn gateway {ip_a}",
        ):
            errs = rg.scan_text_content("dummy.py", leak_line, is_markdown=False)
            self.assertTrue(any("[secret-or-ip]" in e for e in errs), f"Expected IP violation for: {leak_line}")

        # Legitimate version strings must NOT trigger false positives
        for safe_line in ("v1.2.3.4", "driver 550.144.03.1", "version 2.0.0.1"):
            errs = rg.scan_text_content("dummy.md", safe_line, is_markdown=True)
            self.assertEqual(errs, [], f"Unexpected false positive for: {safe_line}: {errs}")

        # Any tracked *.md must reject private hostname, personal /home/ path, and bare legacy slug
        md_errs_host = rg.scan_text_content("docs/any.md", "Runs on " + "Tensei" + "Node1", is_markdown=True)
        self.assertTrue(any("[public-doc-hygiene]" in e for e in md_errs_host))
        md_errs_home = rg.scan_text_content("docs/any.md", "cd /home/" + "alice/repo", is_markdown=True)
        self.assertTrue(any("[public-doc-hygiene]" in e for e in md_errs_home))
        slug_errs = rg.scan_text_content("docs/any.md", "old " + "lyn-" + "bolt-nut", is_markdown=True)
        self.assertTrue(any("[stale-legacy-slug]" in e for e in slug_errs))

    def test_a32_v12_assets_and_left_right_symmetry(self) -> None:
        v12_left = load_hand_asset(A3_HAND_MODEL_V12, "left")
        v12_right = load_hand_asset(A3_HAND_MODEL_V12, "right")

        self.assertEqual(v12_left.base, "palm_link")
        self.assertEqual(v12_right.base, "palm_link")
        self.assertEqual(v12_left.collision_hull_count, 24)
        self.assertEqual(v12_right.collision_hull_count, 24)
        self.assertEqual(v12_left.joints, A32_URDF_JOINT_ORDER)
        self.assertEqual(v12_right.joints, A32_URDF_JOINT_ORDER)
        self.assertTrue(np.allclose(v12_left.limits, v12_right.limits))

        p_l, n_l = pad_frames(v12_left)
        p_r, n_r = pad_frames(v12_right)
        self.assertTrue(np.allclose(p_l[:, [0, 2]], p_r[:, [0, 2]], atol=1e-5))
        self.assertTrue(np.allclose(p_l[:, 1], -p_r[:, 1], atol=1e-5))
        self.assertTrue(np.allclose(n_l[:, [0, 2]], n_r[:, [0, 2]], atol=1e-4))
        self.assertTrue(np.allclose(n_l[:, 1], -n_r[:, 1], atol=1e-4))

        z_l = pad_belly_zones(v12_left)
        z_r = pad_belly_zones(v12_right)
        for fn in v12_left.fingers[:3]:
            self.assertGreater(z_l[fn]["y_min_m"], 0.0)
            self.assertGreater(z_l[fn]["y_max_m"], z_l[fn]["y_min_m"])
            self.assertLess(z_r[fn]["y_max_m"], 0.0)
            self.assertLess(z_r[fn]["y_min_m"], z_r[fn]["y_max_m"])
            self.assertAlmostEqual(z_l[fn]["y_min_m"], -z_r[fn]["y_max_m"], places=6)
            self.assertAlmostEqual(z_l[fn]["y_max_m"], -z_r[fn]["y_min_m"], places=6)

    def test_eval_score_tiered_ranking_and_monotonic_board_penalty(self) -> None:
        nom_pass = {
            "pass_rate": 1.0, "mean_turns": 9.01, "mean_rpm": 70.0,
            "mean_pct_le_4N": 0.916, "mean_sub_pct_le_4N": 0.65, "mean_p90_f_n": 3.31,
            "max_board_n": 0.0, "mean_min_tau_share": 0.24, "mean_pad_frac": 0.99,
        }
        dr_early_weak = {
            "pass_rate": 8.0 / 12.0, "mean_turns": 8.40, "mean_rpm": 30.3,
            "mean_pct_le_4N": 0.864, "mean_sub_pct_le_4N": 0.618, "mean_p90_f_n": 4.13,
            "max_board_n": 0.0, "mean_min_tau_share": 0.215, "mean_pad_frac": 0.95,
        }
        dr_late_graze_10 = {
            "pass_rate": 1.0, "mean_turns": 9.01, "mean_rpm": 50.0,
            "mean_pct_le_4N": 0.82, "mean_sub_pct_le_4N": 0.50, "mean_p90_f_n": 4.60,
            "max_board_n": 10.0, "mean_min_tau_share": 0.24, "mean_pad_frac": 0.95,
        }
        dr_late_graze_27 = {**dr_late_graze_10, "max_board_n": 27.51, "mean_rpm": 55.0}
        dr_late_crash_100 = {**dr_late_graze_10, "max_board_n": 100.0, "mean_rpm": 55.0}
        dr_late_clean_board = {**dr_late_graze_10, "max_board_n": 0.0}

        # P1-1: Strict monotonicity above 9.05 N DR1 and 3.05 N NOM (100 N crash NEVER beats 10 N graze)
        _, s_weak = compute_eval_score(nom_pass, dr_early_weak)
        _, s_10 = compute_eval_score(nom_pass, dr_late_graze_10)
        _, s_27 = compute_eval_score(nom_pass, dr_late_graze_27)
        _, s_100 = compute_eval_score(nom_pass, dr_late_crash_100)
        _, s_clean = compute_eval_score(nom_pass, dr_late_clean_board)
        self.assertGreater(s_27, s_weak)
        self.assertGreater(s_10, s_27)
        self.assertGreater(s_27, s_100)
        self.assertGreater(s_clean, s_10)

        nom_4 = {**nom_pass, "max_board_n": 4.0}
        nom_20 = {**nom_pass, "max_board_n": 20.0}
        nom_80 = {**nom_pass, "max_board_n": 80.0}
        _, sn4 = compute_eval_score(nom_4, dr_late_clean_board)
        _, sn20 = compute_eval_score(nom_20, dr_late_clean_board)
        _, sn80 = compute_eval_score(nom_80, dr_late_clean_board)
        self.assertGreater(sn4, sn20)
        self.assertGreater(sn20, sn80)

        # P1-1: Unsafe 11/12 (65% <=4N, 100 N crash) MUST NOT outscore ultra-safe 10/12 (96% <=4N, 0 N board)
        dr_unsafe_11 = {
            "pass_rate": 11.0 / 12.0, "mean_turns": 8.9, "mean_rpm": 52.0,
            "mean_pct_le_4N": 0.65, "mean_sub_pct_le_4N": 0.35, "mean_p90_f_n": 4.80,
            "max_board_n": 100.0, "mean_min_tau_share": 0.20, "mean_pad_frac": 0.90,
        }
        dr_ultrasafe_10 = {
            "pass_rate": 10.0 / 12.0, "mean_turns": 8.6, "mean_rpm": 45.0,
            "mean_pct_le_4N": 0.96, "mean_sub_pct_le_4N": 0.85, "mean_p90_f_n": 2.90,
            "max_board_n": 0.0, "mean_min_tau_share": 0.24, "mean_pad_frac": 0.97,
        }
        _, s_unsafe_11 = compute_eval_score(nom_pass, dr_unsafe_11)
        _, s_safe_10 = compute_eval_score(nom_pass, dr_ultrasafe_10)
        self.assertGreater(s_safe_10, s_unsafe_11)

        # P1-1: 12/12 qualified strictly beats 11/12 qualified, and qualified enforces DR1 tau/pad floors
        nom_qual = {**nom_pass, "mean_pct_le_4N": 0.95, "mean_p90_f_n": 2.8}
        dr_qual_12 = {
            "pass_rate": 1.0, "mean_turns": 9.01, "mean_rpm": 55.0,
            "mean_pct_le_4N": 0.90, "mean_sub_pct_le_4N": 0.75, "mean_p90_f_n": 3.50,
            "max_board_n": 0.0, "mean_min_tau_share": 0.25, "mean_pad_frac": 0.97,
        }
        dr_qual_11 = {**dr_qual_12, "pass_rate": 11.0 / 12.0, "mean_pct_le_4N": 0.96, "mean_p90_f_n": 2.80}
        dr_bad_tau = {**dr_qual_12, "mean_min_tau_share": 0.05}
        q12, sq12 = compute_eval_score(nom_qual, dr_qual_12)
        q11, sq11 = compute_eval_score(nom_qual, dr_qual_11)
        q_bad_tau, _ = compute_eval_score(nom_qual, dr_bad_tau)
        self.assertTrue(q12)
        self.assertTrue(q11)
        self.assertFalse(q_bad_tau)
        self.assertGreater(sq12, sq11)

    def test_polish_promotion_guard_and_sbatch_preflight(self) -> None:
        # P1-2: --only-promote-qualified blocks overwriting live bundle when unqualified
        self.assertFalse(should_promote_to_dual_bundle(best_qualified=False, only_promote_qualified=True))
        self.assertTrue(should_promote_to_dual_bundle(best_qualified=True, only_promote_qualified=True))
        self.assertTrue(should_promote_to_dual_bundle(best_qualified=False, only_promote_qualified=False))

        # P1-2 & P2-1: polish sbatch isolates candidate bundle, sets --only-promote-qualified,
        # handles local SLURM_JOB_ID fallback, and fails fast on explicit missing INIT_PREFIX
        sbatch = Path(__file__).resolve().parents[1] / "a32_knob_sim2real" / "run_polish_gpu.sbatch"
        txt = sbatch.read_text(encoding="utf-8")
        self.assertIn("dual_deploy_bundle_candidate", txt)
        self.assertIn("--only-promote-qualified", txt)
        self.assertIn("${SLURM_JOB_ID:-local}", txt)
        self.assertIn("INIT_PREFIX_EXPLICIT", txt)

        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / "latest_model.zip").write_bytes(b"x")
            (tdir / "latest_vecnorm.pkl").write_bytes(b"y")
            res = subprocess.run(
                ["bash", str(sbatch)],
                env={"PATH": "/usr/bin:/bin", "INIT_DIR": str(tdir), "INIT_PREFIX": "best"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("Missing Stage-1 polish seed checkpoint", res.stderr)

    def test_deploy_strict_sdk2_rejects_sdk1_and_invalid_dry_run_args(self) -> None:
        # P2-2: zero SDK 1.x fallback + require_v12 enforcement + seconds <= 0 guard
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle_sdk1"
            bdir.mkdir()
            np.savez(
                bdir / "actor_policy_weights.npz",
                policy_obs_dim=np.array(197), act_dim=np.array(13),
                obs_mean=np.zeros(197), obs_var=np.ones(197), obs_eps=np.array(1e-8), clip_obs=np.array(10.0),
                w0=np.zeros((256, 197)), b0=np.zeros(256), ln0_w=np.ones(256), ln0_b=np.zeros(256), ln0_eps=np.array(1e-5),
                w1=np.zeros((256, 256)), b1=np.zeros(256), ln1_w=np.ones(256), ln1_b=np.zeros(256), ln1_eps=np.array(1e-5),
                w_out=np.zeros((13, 256)), b_out=np.zeros(13),
            )
            base_cfg = {
                "hand_model": A3_HAND_MODEL_V12,
                "hand_side": "left",
                "sdk_version": "1.2.0",
                "screw_direction": "cw_tighten",
                "gait_knots_12": np.zeros((4, 12)).tolist(),
                "start_qpos_rad": np.zeros(20).tolist(),
                "urdf_lower_20": np.zeros(20).tolist(),
                "urdf_upper_20": np.ones(20).tolist(),
                "policy_lower_12": np.zeros(12).tolist(),
                "policy_upper_12": np.ones(12).tolist(),
            }
            (bdir / "deploy_config.json").write_text(json.dumps(base_cfg))
            with self.assertRaises(ValueError):
                Sim2RealKnobController(bdir)

            # Valid SDK 2.0.0 with legacy hand_model must fail when require_v12=True, and seconds <= 0 must raise ValueError
            base_cfg["sdk_version"] = "2.0.0"
            base_cfg["hand_model"] = A3_HAND_MODEL_LEGACY
            (bdir / "deploy_config.json").write_text(json.dumps(base_cfg))
            with self.assertRaises(ValueError):
                run_sdk2_dry_run(bdir, require_v12=True, seconds=1.0)
            with self.assertRaises(ValueError):
                run_sdk2_dry_run(bdir, require_v12=False, seconds=0.0)

    def test_v12_dual_bundle_sdk2_dry_run_left_and_right(self) -> None:
        dual = DEFAULT_DATA_ROOT / "platform-migration" / "a32-knob-sim2real-v12" / "dual_deploy_bundle"
        if not (dual / "dual_hand_manifest.json").is_file():
            self.skipTest("A3.2_v1.2 dual_deploy_bundle not present on local disk")
        for side in ("left", "right"):
            res = run_sdk2_dry_run(dual, hand_side=side, seconds=2.0, require_v12=True)
            self.assertEqual(res["hand_model"], A3_HAND_MODEL_V12)
            self.assertEqual(res["hand_side"], side)
            self.assertEqual(res["sdk_version"], "2.0.0")
            self.assertEqual(res["rotary_violations"], 0)
            self.assertTrue(res["stall_detector_verified"])
            if side == "right":
                self.assertIsNotNone(res["right_hand_linkage_note"])

    def test_legacy_v040_bundle_sdk2_backwards_compatibility(self) -> None:
        bundle = DEFAULT_DATA_ROOT / "platform-migration" / "a32-knob-sim2real" / "ppo-polish-31239" / "final_deploy_bundle"
        if not (bundle / "deploy_config.json").is_file():
            self.skipTest("Certified legacy v0.4.0 deploy bundle not present on local disk")
        ctrl = Sim2RealKnobController(bundle, enforce_sdk2_limits=True)
        self.assertEqual(ctrl.hand_side, "left")
        self.assertEqual(ctrl.hand_model, A3_HAND_MODEL_LEGACY)
        q_deg = np.zeros(20, dtype=np.float64)
        ctrl.reset_sdk2_deg(q_deg)
        for _ in range(100):
            cmd_deg, tel = ctrl.step_sdk2_deg(q_deg)
            self.assertEqual(cmd_deg.shape, (20,))
            self.assertEqual(cmd_deg.dtype, np.float32)
            self.assertEqual(sdk2_rotary_violations(np.deg2rad(cmd_deg.astype(np.float64))), [])
            q_deg = 0.7 * q_deg + 0.3 * cmd_deg.astype(np.float64)
        self.assertEqual(tel["sdk_version"], "2.0.0")


if __name__ == "__main__":
    unittest.main(verbosity=2)

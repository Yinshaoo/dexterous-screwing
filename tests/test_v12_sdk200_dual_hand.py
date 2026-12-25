"""CPU-only unit tests for A3.2 v1.2 hand assets, SDK 2.0.0 interface/limits, chirality guard & dual bundles."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from a32_knob_sim2real.deploy_real_hand import Sim2RealKnobController
from a32_knob_sim2real.hand_v12 import (
    DEFAULT_DATA_ROOT,
    load_hand_asset,
    pad_belly_zones,
    pad_frames,
)
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_LEGACY,
    A3_HAND_MODEL_V12,
    A3_JOINT_ENUM_NAMES,
    A3_SDK_VERSION,
    A32_URDF_JOINT_ORDER,
    ChiralityViolationError,
    SDK2LimitViolationError,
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
    validate_dual_hand_bundle,
)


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
        self.assertAlmostEqual(float(act[18]), 16.939022, places=4)  # Pinky PIP (SDK 2.0.0 medium link)
        self.assertAlmostEqual(float(act[19]), 12.437477, places=4)  # Pinky DIP (small link)
        q_lin90 = np.full(20, 90.0) * np.array([0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1])
        self.assertAlmostEqual(float(angles_deg_to_actuator_20(q_lin90)[4]), 19.627779, places=4)

        q_back = actuator_to_angles_deg_20(act)
        self.assertLess(float(np.max(np.abs(q_back - q_deg))), 1e-6)

        self_pos, mit_out = actuator_to_hand_slots(act)
        self.assertEqual(self_pos.shape, (18,))
        self.assertEqual(mit_out.shape, (2,))
        self.assertAlmostEqual(float(mit_out[1]), 90.0, places=9)  # ThumbRoll -> MIT 1
        self.assertAlmostEqual(float(mit_out[0]), 65.0, places=9)  # ThumbFlex -> MIT 0
        self.assertAlmostEqual(float(self_pos[1]), float(act[18]), places=9)  # Pinky PIP -> slot #1

    def test_sdk2_strict_rotary_rejection_and_clamp(self) -> None:
        # URDF allows ThumbRoll up to 130 deg (2.2689 rad), but SDK 2.0.0 rejects > 2.09 rad (119.75 deg)!
        q_bad = np.zeros(20, dtype=np.float64)
        q_bad[0] = math.radians(125.0)
        self.assertEqual(len(sdk2_rotary_violations(q_bad)), 1)
        with self.assertRaises(SDK2LimitViolationError):
            rad_to_sdk2_deg(q_bad, strict=True)

        # ThumbFlex > 1.74 rad (99.69 deg) also triggers whole-frame rejection
        q_bad2 = np.zeros(20, dtype=np.float64)
        q_bad2[1] = math.radians(100.0)
        with self.assertRaises(SDK2LimitViolationError):
            rad_to_sdk2_deg(q_bad2, strict=True)

        # 4-finger yaw > 0.35 rad triggers whole-frame rejection
        q_bad3 = np.zeros(20, dtype=np.float64)
        q_bad3[5] = 0.40
        with self.assertRaises(SDK2LimitViolationError):
            rad_to_sdk2_deg(q_bad3, strict=True)

        # Safe clamping guarantees valid SDK 2.0.0 conversion
        q_clamped = clamp_rad_for_sdk2(q_bad)
        deg = rad_to_sdk2_deg(q_clamped, strict=True)
        self.assertEqual(deg.dtype, np.float32)
        self.assertLessEqual(float(deg[0]), math.degrees(2.09) + 1e-4)
        self.assertLess(float(np.max(np.abs(sdk2_deg_to_rad(deg) - q_clamped))), 1e-4)

    def test_chirality_guard_and_dual_hand_bundle(self) -> None:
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
            (l_src / "actor_policy_weights.npz").write_bytes(b"left-weights-unique")
            (l_src / "deploy_config.json").write_text(json.dumps({
                "hand_model": A3_HAND_MODEL_V12, "hand_side": "left", "sdk_version": "2.0.0", "screw_direction": "cw_tighten"
            }))
            (r_src / "actor_policy_weights.npz").write_bytes(b"right-weights-unique")
            (r_src / "deploy_config.json").write_text(json.dumps({
                "hand_model": A3_HAND_MODEL_V12, "hand_side": "right", "sdk_version": "2.0.0", "screw_direction": "cw_tighten"
            }))

            # 1. Partial dual bundle honestly marks missing right side as pending_retrain
            dual1 = troot / "dual_partial"
            m1 = package_dual_hand_bundle(dual1, left_bundle_dir=l_src, right_bundle_dir=None)
            self.assertEqual(m1["sides"]["left"]["status"], "ready")
            self.assertEqual(m1["sides"]["right"]["status"], "pending_retrain")
            validate_dual_hand_bundle(dual1, require_both_ready=False)
            with self.assertRaises(ValueError):
                validate_dual_hand_bundle(dual1, require_both_ready=True)

            # 2. Identical weights between left & right must be rejected as chiral mirror fabrication
            r_dup = troot / "src_right_dup"
            r_dup.mkdir()
            shutil.copy2(l_src / "actor_policy_weights.npz", r_dup / "actor_policy_weights.npz")
            (r_dup / "deploy_config.json").write_text(json.dumps({
                "hand_model": A3_HAND_MODEL_V12, "hand_side": "right", "sdk_version": "2.0.0", "screw_direction": "cw_tighten"
            }))
            with self.assertRaises(ChiralityViolationError):
                package_dual_hand_bundle(troot / "dual_dup", left_bundle_dir=l_src, right_bundle_dir=r_dup)

            # 3. Distinct left + right trained bundles pass strict validation
            dual2 = troot / "dual_full"
            package_dual_hand_bundle(dual2, left_bundle_dir=l_src, right_bundle_dir=r_src)
            m2 = validate_dual_hand_bundle(dual2, require_both_ready=True)
            self.assertEqual(m2["sides"]["left"]["status"], "ready")
            self.assertEqual(m2["sides"]["right"]["status"], "ready")
            self.assertIn("hardware_linkage_note", m2["sides"]["right"])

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
        # Exact XZ-plane mirror: x & z equal, y negated
        self.assertTrue(np.allclose(p_l[:, [0, 2]], p_r[:, [0, 2]], atol=1e-5))
        self.assertTrue(np.allclose(p_l[:, 1], -p_r[:, 1], atol=1e-5))
        self.assertTrue(np.allclose(n_l[:, [0, 2]], n_r[:, [0, 2]], atol=1e-4))
        self.assertTrue(np.allclose(n_l[:, 1], -n_r[:, 1], atol=1e-4))

        # Belly pad zones must mirror across y=0 cleanly
        z_l = pad_belly_zones(v12_left)
        z_r = pad_belly_zones(v12_right)
        for fn in v12_left.fingers[:3]:
            self.assertGreater(z_l[fn]["y_min_m"], 0.0)
            self.assertGreater(z_l[fn]["y_max_m"], z_l[fn]["y_min_m"])
            self.assertLess(z_r[fn]["y_max_m"], 0.0)
            self.assertLess(z_r[fn]["y_min_m"], z_r[fn]["y_max_m"])
            self.assertAlmostEqual(z_l[fn]["y_min_m"], -z_r[fn]["y_max_m"], places=6)
            self.assertAlmostEqual(z_l[fn]["y_max_m"], -z_r[fn]["y_min_m"], places=6)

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

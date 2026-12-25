"""CPU-only unit tests for Demo 1 (`a32_screwdriver_reorient`): PH2 provenance, handoff gate, SDK 2.0.0 & chirality."""

from __future__ import annotations

import math
import unittest

import numpy as np

from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT
from a32_knob_sim2real.sdk_v2 import (
    ChiralityViolationError,
    SDK2LimitViolationError,
    SDK2_SAFE_UPPER_RAD_20,
    assert_no_chiral_mirror_fabrication,
    rad_to_sdk2_deg,
)
from a32_screwdriver_reorient.audit_feasibility import (
    audit_ph2_assets,
    audit_public_hygiene,
)
from a32_screwdriver_reorient.scene_reorient import (
    COM_Z_DR_RANGE_M,
    evaluate_handoff_to_ph2,
    load_verified_ph2_manifest,
)


class TestScrewdriverReorient(unittest.TestCase):
    def test_public_hygiene_passes(self) -> None:
        res = audit_public_hygiene()
        self.assertTrue(res["passed"], f"Hygiene errors: {res['errors']}")

    def test_ph2_assets_and_bistable_pivot(self) -> None:
        ph2_dir, info = load_verified_ph2_manifest(DEFAULT_DATA_ROOT)
        self.assertTrue(ph2_dir.is_dir())
        self.assertEqual(len(info["handle_parts"]), 7)
        self.assertEqual(len(info["blade_parts"]), 5)

        audit = audit_ph2_assets(DEFAULT_DATA_ROOT)
        eq = audit["resting_equilibria_y_flat"]
        pivot_mm = eq["front_bulge_pivot_z_mm"]
        # Bistable CoM pivot must lie strictly inside CoM DR range [115, 145] mm
        self.assertGreater(pivot_mm, COM_Z_DR_RANGE_M[0] * 1000.0)
        self.assertLess(pivot_mm, COM_Z_DR_RANGE_M[1] * 1000.0)
        self.assertLess(eq["handle_resting_tilt_deg"], 0.0)
        self.assertGreater(eq["nose_down_tilt_deg"], 5.0)

    def test_handoff_gate_pass_and_rejections(self) -> None:
        q_ok = np.minimum(
            np.array(
                [1.75, 0.95, 0.45, 0.35, 0.45, 0.0, 0.55, 0.35, 0.45, 0.0, 0.55, 0.35, 0.45, 0.0, 0.55, 0.35, 0.45, 0.1, 0.55, 0.35],
                dtype=np.float64,
            ),
            SDK2_SAFE_UPPER_RAD_20 - 1e-3,
        )
        base_kwargs = dict(
            tool_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),  # blade pointing -Z
            blade_tip_z_m=0.065,
            tool_lin_vel_mps=np.zeros(3),
            tool_ang_vel_rps=np.zeros(3),
            finger_forces_n=np.array([2.4, 2.1, 2.3, 1.8, 0.0]),
            belly_pad_contact_mask=np.array([True, True, True, True, False]),
            contact_z_tool_m=np.array([0.160, 0.138, 0.136, 0.142]),
            q20_cmd_rad=q_ok,
            hand_side="left",
        )
        ok_res = evaluate_handoff_to_ph2(**base_kwargs)
        self.assertTrue(ok_res["handoff_ready"], f"Expected ready: {ok_res}")

        # Right side valid independently
        ok_right = evaluate_handoff_to_ph2(**{**base_kwargs, "hand_side": "right"})
        self.assertTrue(ok_right["handoff_ready"])

        # Reject > 5 deg tilt (rotate 12 deg around X)
        ang = math.radians(12.0)
        tilted = evaluate_handoff_to_ph2(**{**base_kwargs, "tool_quat_wxyz": np.array([math.cos(ang / 2), math.sin(ang / 2), 0.0, 0.0])})
        self.assertFalse(tilted["handoff_ready"])
        self.assertFalse(tilted["checks"]["axis_aligned"])

        # Reject > 4.0 N finger force
        over_f = evaluate_handoff_to_ph2(**{**base_kwargs, "finger_forces_n": np.array([4.5, 2.0, 2.0, 1.5, 0.0])})
        self.assertFalse(over_f["handoff_ready"])
        self.assertFalse(over_f["checks"]["force_le_4n"])

        # Reject grip band outside [132, 160] mm
        bad_band = evaluate_handoff_to_ph2(**{**base_kwargs, "contact_z_tool_m": np.array([0.185, 0.182, 0.180])})
        self.assertFalse(bad_band["handoff_ready"])
        self.assertFalse(bad_band["checks"]["grip_band_valid"])

        # Reject < 3 opposing belly digits (thumb missing)
        no_thumb = evaluate_handoff_to_ph2(**{**base_kwargs, "belly_pad_contact_mask": np.array([False, True, True, True, False])})
        self.assertFalse(no_thumb["handoff_ready"])
        self.assertFalse(no_thumb["checks"]["belly_pad_opposing"])

        # Reject SDK 2.0.0 rotary violation (ThumbRoll > 2.09 rad)
        q_bad = q_ok.copy()
        q_bad[0] = math.radians(125.0)
        bad_sdk = evaluate_handoff_to_ph2(**{**base_kwargs, "q20_cmd_rad": q_bad})
        self.assertFalse(bad_sdk["handoff_ready"])
        self.assertFalse(bad_sdk["checks"]["sdk2_valid"])
        with self.assertRaises(SDK2LimitViolationError):
            rad_to_sdk2_deg(q_bad, strict=True)

    def test_chirality_guard_blocks_mirror_cw_handoff(self) -> None:
        with self.assertRaises(ChiralityViolationError):
            assert_no_chiral_mirror_fabrication(
                source_side="left",
                target_side="right",
                source_screw_direction="cw_tighten",
                target_screw_direction="cw_tighten",
                is_mirrored_copy=True,
            )


if __name__ == "__main__":
    unittest.main()

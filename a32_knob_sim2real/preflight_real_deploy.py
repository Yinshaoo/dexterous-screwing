"""Pure-CPU Real-Hardware Preflight & Orientation-Check CLI for Tianji MARVIN + A3.2_v1.2 (SDK 2.0.0).

Verifies without touching any hardware or GPUs:
  1. Bundle integrity (`validate_dual_hand_bundle`, `zero_priv_leakage_diff == 0.0`,
     `numpy_vs_pytorch_max_err < 1e-6`, canonical `tactile_contract_check`).
  2. `TIANJI_SDK_ROOT` / `--tianji-sdk-root` presence & OS/arch compatibility (`Linux x86-64`).
  3. A3.2 SDK 2.0.0 handshake/limits config & right-hand linkage / right-arm caveats.
  4. Exact flange <-> `A3.2_v1.2` `palm_link` SE(3) round-trip + user `--orient-rpy-deg` preview.
  5. Optional dry-run rollout check for single-screw and/or 20-screw multi-screw policies.

Example:
    python3 -m a32_knob_sim2real.preflight_real_deploy \
        --bundle <dual_or_side_bundle> --hand-side left --task single_screw --run-dry-run
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from a32_knob_sim2real.deploy_real_hand import (
    Sim2RealKnobController,
    resolve_side_bundle_dir,
    run_sdk2_dry_run,
)
from a32_knob_sim2real.hand_transport import load_hardware_channel_overlay
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    VALID_HAND_SIDES,
    validate_dual_hand_bundle,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_WITH_TACTILE,
    TACTILE_CALIBRATION_NOTE,
    VALID_MODALITIES,
)
from a32_knob_sim2real.tianji_arm import (
    DEFAULT_BOARD_IN_WORLD_RPY_DEG,
    DEFAULT_BOARD_IN_WORLD_XYZ_M,
    DEFAULT_PH2_FIXTURE_HEIGHT_M,
    DEFAULT_PH2_GRIP_OVERLAP_M,
    DEFAULT_PH2_TOOL_LENGTH_M,
    MOUNT_CALIBRATION_PROVENANCE,
    TIANJI_RIG_ARM_MOUNTS,
    TianjiWorkspaceBounds,
    compute_board_hole_palm_se3,
    compute_min_board_flange_z_m,
    default_board_pose_in_arm_base,
    flange_pose_to_palm_pose,
    get_flange_from_palm_transform,
    get_world_from_arm_base_transform,
    palm_pose_to_flange_pose,
    pose_xyz_rpy_to_se3,
    probe_tianji_sdk_environment,
    require_bundle_hand_pose,
    rotation_error_deg,
    se3_to_xyz_rpy,
)


def run_preflight_checks(
    bundle_path: Path | str,
    *,
    hand_side: str = "left",
    obs_modality: str | None = None,
    task: str = "single_screw",
    tianji_sdk_root: Path | str | None = None,
    hand_hardware_config: Path | str | None = None,
    board_origin_xyz_m: Sequence[float] | None = None,
    target_screw_xyz_m: Sequence[float] | None = None,
    board_rpy_deg: Sequence[float] | None = None,
    allow_nonstandard_board_orientation: bool = False,
    orient_rpy_deg: Sequence[float] = (0.0, 0.0, 0.0),
    fixed_scene_meta: Path | str | None = None,
    run_dry_run: bool = False,
    n_screws: int = 20,
) -> dict[str, Any]:
    """Execute pure-CPU preflight audit and return structured JSON-serializable report."""
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}; expected {VALID_HAND_SIDES}")
    if task not in ("single_screw", "multi_screw", "ph2_screwdriver"):
        raise ValueError(f"Invalid task={task!r}; expected 'single_screw', 'multi_screw', or 'ph2_screwdriver'")

    if task == "ph2_screwdriver":
        from a32_knob_sim2real.tianji_arm import se3_inverse
        from a32_ph2_screwdriver.tianji_ph2_scene import (
            DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG,
            DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M,
            PH2_FIXED_BASE_TABLE_Z_M,
        )
        T_w_arm_def = get_world_from_arm_base_transform(hand_side)
        T_w_fix_def = pose_xyz_rpy_to_se3(
            DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M[hand_side],
            np.deg2rad(DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG[hand_side]),
        )
        p_def_b, r_def_b = se3_to_xyz_rpy(se3_inverse(T_w_arm_def) @ T_w_fix_def)
        def_b_xyz = tuple(float(v) for v in p_def_b)
        def_b_rpy = tuple(float(v) for v in np.rad2deg(r_def_b))
        default_world_xyz = list(DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M[hand_side])
        default_world_rpy = list(DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG[hand_side])
    else:
        def_b_xyz, def_b_rpy = default_board_pose_in_arm_base(hand_side)
        default_world_xyz = list(DEFAULT_BOARD_IN_WORLD_XYZ_M[hand_side])
        default_world_rpy = list(DEFAULT_BOARD_IN_WORLD_RPY_DEG[hand_side])
    eff_board_xyz = def_b_xyz if board_origin_xyz_m is None else tuple(float(v) for v in board_origin_xyz_m)
    eff_target_xyz = eff_board_xyz if target_screw_xyz_m is None else tuple(float(v) for v in target_screw_xyz_m)
    eff_board_rpy = def_b_rpy if board_rpy_deg is None else tuple(float(v) for v in board_rpy_deg)

    bpath = Path(bundle_path)
    report: dict[str, Any] = {
        "task": task,
        "hand_side": hand_side,
        "sdk_version_required": A3_SDK_VERSION,
        "bundle_input": str(bpath),
        "mount_configuration": "robot_sim_platform_column_side_mount",
        "arm_mount_on_base_stl": TIANJI_RIG_ARM_MOUNTS[hand_side],
        "default_board_in_world": {
            "xyz_m": default_world_xyz,
            "rpy_deg": default_world_rpy,
        },
        "board_in_arm_base": {
            "xyz_m": list(eff_board_xyz),
            "target_screw_xyz_m": list(eff_target_xyz),
            "rpy_deg": list(eff_board_rpy),
        },
        "T_world_from_arm_base": np.round(get_world_from_arm_base_transform(hand_side), 6).tolist(),
        "checks": {},
        "warnings": [],
        "blocking_issues": [],
    }

    # Verify board normal points upward (+Z_world, dot > 0.5) on column side-mount rig
    T_w_arm = get_world_from_arm_base_transform(hand_side)
    T_base_board = pose_xyz_rpy_to_se3(eff_board_xyz, np.deg2rad(eff_board_rpy))
    ez_world = T_w_arm[:3, :3] @ T_base_board[:3, 2]
    report["board_in_arm_base"]["board_normal_world"] = np.round(ez_world, 6).tolist()
    if not allow_nonstandard_board_orientation and (not np.isfinite(ez_world).all() or float(ez_world[2]) <= 0.5):
        report["blocking_issues"].append(
            f"Board orientation board_rpy_deg={list(eff_board_rpy)} deg yields non-upward world normal "
            f"{np.round(ez_world, 4).tolist()} (z={float(ez_world[2]):.4f} <= 0.5) on column side-mounted {hand_side} arm"
        )

    # 1. Bundle integrity check
    dual_manifest_ok = False
    if task == "ph2_screwdriver":
        from a32_ph2_screwdriver.deploy_real_screwdriver import (
            PH2RealHardwareController,
            resolve_ph2_bundle_dir,
            run_dry_run as run_ph2_dry_run,
        )
        req_mod = obs_modality or "no_tactile"
        side_dir = resolve_ph2_bundle_dir(bpath, hand_side=hand_side, obs_modality=req_mod)
        cfg = json.loads((side_dir / "deploy_config.json").read_text())
        exp_path = side_dir / "export_manifest.json"
        exp = json.loads(exp_path.read_text()) if exp_path.is_file() else {}
        leak = exp.get("zero_priv_leakage_diff")
        parity = exp.get("numpy_vs_pytorch_max_err")
        leak_ok = isinstance(leak, (int, float)) and not isinstance(leak, bool) and float(leak) == 0.0
        parity_ok = isinstance(parity, (int, float)) and not isinstance(parity, bool) and 0.0 <= float(parity) < 1e-6
        if not leak_ok:
            report["blocking_issues"].append(f"zero_priv_leakage_diff={leak!r} (must be 0.0)")
        if not parity_ok:
            report["blocking_issues"].append(f"numpy_vs_pytorch_max_err={parity!r} (must be < 1e-6)")
        resolved_mod = str(cfg.get("obs_modality") or req_mod)
        ph2_ctrl = PH2RealHardwareController(
            side_dir,
            hand_side=hand_side,
            obs_modality=resolved_mod,
            dry_run=True,
        )
        min_flange_z = compute_min_board_flange_z_m(
            tool_length_m=DEFAULT_PH2_TOOL_LENGTH_M,
            fixture_height_m=DEFAULT_PH2_FIXTURE_HEIGHT_M,
            grip_overlap_m=DEFAULT_PH2_GRIP_OVERLAP_M,
        )
        report["workspace_bounds"] = {
            "max_reach_m": TianjiWorkspaceBounds.for_tool(
                tool_length_m=DEFAULT_PH2_TOOL_LENGTH_M,
                fixture_height_m=DEFAULT_PH2_FIXTURE_HEIGHT_M,
                grip_overlap_m=DEFAULT_PH2_GRIP_OVERLAP_M,
            ).max_reach_m,
            "min_board_flange_z_m": min_flange_z,
            "tool_length_m": DEFAULT_PH2_TOOL_LENGTH_M,
            "fixture_height_m": DEFAULT_PH2_FIXTURE_HEIGHT_M,
        }
        report["checks"]["bundle"] = {
            "resolved_side_dir": str(side_dir),
            "dual_hand_manifest_validated": False,
            "hand_model": str(cfg.get("hand_model", A3_HAND_MODEL_V12)),
            "hand_side": ph2_ctrl.hand_side,
            "obs_modality": ph2_ctrl.obs_modality,
            "sdk_version": str(cfg.get("sdk_version", A3_SDK_VERSION)),
            "policy_obs_dim": int(ph2_ctrl.actor.policy_obs_dim),
            "zero_priv_leakage_diff": leak,
            "numpy_vs_pytorch_max_err": parity,
            "calibrated_for_hardware": bool(cfg.get("calibrated_for_hardware", False)),
            "has_reference_cycle": bool(ph2_ctrl._has_ref_cycle),
            "passed": bool(leak_ok and parity_ok and cfg.get("hand_model") == A3_HAND_MODEL_V12),
        }
        hand_model_for_tf = str(cfg.get("hand_model", A3_HAND_MODEL_V12))
    else:
        if (bpath / "dual_hand_manifest.json").is_file():
            validate_dual_hand_bundle(bpath, require_both_ready=False, expected_obs_modality=obs_modality)
            dual_manifest_ok = True

        side_dir = resolve_side_bundle_dir(bpath, hand_side=hand_side, expected_obs_modality=obs_modality)
        cfg = json.loads((side_dir / "deploy_config.json").read_text())
        exp_path = side_dir / "export_manifest.json"
        if not exp_path.is_file():
            report["blocking_issues"].append(f"Missing export_manifest.json in {side_dir}")
            exp = {}
        else:
            exp = json.loads(exp_path.read_text())

        leak = exp.get("zero_priv_leakage_diff")
        parity = exp.get("numpy_vs_pytorch_max_err")
        leak_ok = isinstance(leak, (int, float)) and not isinstance(leak, bool) and float(leak) == 0.0
        parity_ok = isinstance(parity, (int, float)) and not isinstance(parity, bool) and 0.0 <= float(parity) < 1e-6
        if not leak_ok:
            report["blocking_issues"].append(f"zero_priv_leakage_diff={leak!r} (must be 0.0)")
        if not parity_ok:
            report["blocking_issues"].append(f"numpy_vs_pytorch_max_err={parity!r} (must be < 1e-6)")

        resolved_mod = str(cfg.get("obs_modality") or cfg.get("modality") or "no_tactile")
        if obs_modality is not None and resolved_mod != obs_modality:
            report["blocking_issues"].append(f"Bundle modality {resolved_mod!r} != requested {obs_modality!r}")

        ctrl_check = Sim2RealKnobController(
            side_dir,
            hand_side=hand_side,
            obs_modality=resolved_mod,
            dry_run=True,
        )
        report["checks"]["bundle"] = {
            "resolved_side_dir": str(side_dir),
            "dual_hand_manifest_validated": dual_manifest_ok,
            "hand_model": ctrl_check.hand_model,
            "hand_side": ctrl_check.hand_side,
            "obs_modality": ctrl_check.obs_modality,
            "sdk_version": ctrl_check.sdk_version,
            "policy_obs_dim": int(ctrl_check.actor.policy_obs_dim),
            "zero_priv_leakage_diff": leak,
            "numpy_vs_pytorch_max_err": parity,
            "calibrated_for_hardware": bool(cfg.get("calibrated_for_hardware", False)),
            "passed": bool(leak_ok and parity_ok and ctrl_check.hand_model == A3_HAND_MODEL_V12),
        }
        if ctrl_check.hand_model != A3_HAND_MODEL_V12:
            report["blocking_issues"].append(f"Bundle hand_model={ctrl_check.hand_model!r} != {A3_HAND_MODEL_V12!r}")
        hand_model_for_tf = ctrl_check.hand_model

    if resolved_mod == MODALITY_WITH_TACTILE and not bool(cfg.get("calibrated_for_hardware", False)):
        report["warnings"].append("with_tactile bundle is uncalibrated for physical hardware: " + TACTILE_CALIBRATION_NOTE)
    if hand_side == "right":
        report["warnings"].append("Right-hand SDK 2.0.0 linkage caveat: " + RIGHT_HAND_SDK2_LINKAGE_NOTE)
        report["warnings"].append("Right-arm Tianji caveat: " + MOUNT_CALIBRATION_PROVENANCE["right"]["note"])
    else:
        report["warnings"].append("Left-arm mount calibration caveat: " + MOUNT_CALIBRATION_PROVENANCE["left"]["note"])

    # 2. Tianji SDK & OS/arch probe
    sdk_probe = probe_tianji_sdk_environment(tianji_sdk_root)
    report["checks"]["tianji_sdk"] = sdk_probe
    if not sdk_probe["ready_for_live_sdk"]:
        report["warnings"].append("Tianji live SDK not ready on this host: " + "; ".join(sdk_probe["issues"]))

    # 3. Optional A3.2 hardware config overlay check
    if hand_hardware_config is not None:
        try:
            overlay = load_hardware_channel_overlay(hand_hardware_config, allow_unconfirmed_overlay=False)
            report["checks"]["hand_hardware_config"] = {
                "path": str(Path(hand_hardware_config).resolve()),
                "hand_side": overlay.hand_side,
                "calibration_confirmed": overlay.calibration_confirmed,
                "matches_bundle_side": overlay.hand_side == hand_side,
            }
            if overlay.hand_side != hand_side:
                report["blocking_issues"].append(
                    f"a32_hardware.json side {overlay.hand_side!r} != requested hand_side {hand_side!r}"
                )
        except Exception as exc:
            report["checks"]["hand_hardware_config"] = {
                "path": str(Path(hand_hardware_config).resolve()),
                "passed": False,
                "error": str(exc),
            }
            report["blocking_issues"].append(f"Invalid/unconfirmed a32_hardware.json overlay: {exc}")

    # 4. Flange <-> A3.2_v1.2 palm_link SE(3) round-trip & orientation preview (fail closed if pose missing!)
    T_fp = get_flange_from_palm_transform(hand_side, hand_model=hand_model_for_tf)
    pose_cfg = cfg
    if task == "ph2_screwdriver" and "hand_position_in_knob_frame_m" not in cfg:
        sm_data: dict[str, Any] = {}
        sm_candidates: list[Path] = []
        if fixed_scene_meta is not None:
            sm_candidates.append(Path(fixed_scene_meta))
        sm_candidates.extend([
            side_dir / "scene_meta.json",
            side_dir.parent / f"scene_{hand_side}" / "scene_meta.json",
            side_dir.parent.parent / f"scene_{hand_side}" / "scene_meta.json",
        ])
        for cand in sm_candidates:
            if cand.is_file():
                sm_data = json.loads(cand.read_text())
                if sm_data.get("hand_side") != hand_side:
                    report["blocking_issues"].append(
                        f"PH2 scene_meta {cand} declares hand_side={sm_data.get('hand_side')!r} != {hand_side!r}"
                    )
                    sm_data = {}
                break
        src_pose = cfg if ("hand_position_m" in cfg and "hand_quaternion_wxyz" in cfg) else sm_data
        if "hand_position_m" in src_pose and "hand_quaternion_wxyz" in src_pose:
            p_fix = [float(v) for v in src_pose["hand_position_m"]]
            p_fix[2] = p_fix[2] - float(PH2_FIXED_BASE_TABLE_Z_M)
            pose_cfg = {
                **cfg,
                "hand_position_in_knob_frame_m": p_fix,
                "hand_quaternion_wxyz": [float(v) for v in src_pose["hand_quaternion_wxyz"]],
            }
    try:
        nom_pos, nom_quat = require_bundle_hand_pose(pose_cfg, context="preflight")
    except ValueError as exc:
        report["checks"]["flange_to_palm_transform"] = {
            "passed": False,
            "error": str(exc),
            "provenance": MOUNT_CALIBRATION_PROVENANCE[hand_side],
        }
        report["blocking_issues"].append(str(exc))
    else:
        T_palm = compute_board_hole_palm_se3(
            board_origin_xyz_m=eff_target_xyz,
            board_rpy_deg=eff_board_rpy,
            hole_xy_m=(0.0, 0.0),
            z_lift_m=0.0,
            nominal_palm_in_knob_xyz_m=nom_pos,
            nominal_palm_quat_wxyz=nom_quat,
            orient_rpy_deg=orient_rpy_deg,
        )
        T_flange = palm_pose_to_flange_pose(T_palm, hand_side, hand_model=hand_model_for_tf)
        T_palm_rt = flange_pose_to_palm_pose(T_flange, hand_side, hand_model=hand_model_for_tf)
        rt_pos_err_m = float(np.linalg.norm(T_palm_rt[:3, 3] - T_palm[:3, 3]))
        rt_rot_err_deg = rotation_error_deg(T_palm_rt[:3, :3], T_palm[:3, :3])
        fp_xyz, fp_rpy = se3_to_xyz_rpy(T_fp)
        fl_xyz, fl_rpy = se3_to_xyz_rpy(T_flange)
        pl_xyz, pl_rpy = se3_to_xyz_rpy(T_palm)
        transform_ok = rt_pos_err_m < 1e-12 and rt_rot_err_deg < 1e-9
        if task == "ph2_screwdriver":
            from a32_ph2_screwdriver.deploy_real_screwdriver import (
                PH2LiveSafetyAbortError,
                validate_ph2_orient_rpy_deg,
            )

            try:
                validate_ph2_orient_rpy_deg(orient_rpy_deg)
            except PH2LiveSafetyAbortError as oexc:
                report["blocking_issues"].append(str(oexc))
            ph2_floor_z = compute_min_board_flange_z_m(
                tool_length_m=DEFAULT_PH2_TOOL_LENGTH_M,
                fixture_height_m=DEFAULT_PH2_FIXTURE_HEIGHT_M,
                grip_overlap_m=DEFAULT_PH2_GRIP_OVERLAP_M,
            )
            bounds = TianjiWorkspaceBounds.for_tool(
                tool_length_m=DEFAULT_PH2_TOOL_LENGTH_M,
                fixture_height_m=DEFAULT_PH2_FIXTURE_HEIGHT_M,
                grip_overlap_m=DEFAULT_PH2_GRIP_OVERLAP_M,
                min_world_tabletop_clearance_m=ph2_floor_z,
            )
        else:
            bounds = TianjiWorkspaceBounds()
        bounds_ok = True
        bounds_err = ""
        try:
            bounds.check_flange_xyz(T_flange[:3, 3])
            bounds.check_flange_in_board_frame(T_flange, T_base_board)
            bounds.check_flange_in_world_tabletop(T_flange, hand_side)
        except Exception as bexc:
            bounds_ok = False
            bounds_err = str(bexc)
            report["blocking_issues"].append(bounds_err)
        report["checks"]["flange_to_palm_transform"] = {
            "T_flange_from_palm_xyz_mm": np.round(fp_xyz * 1000.0, 4).tolist(),
            "T_flange_from_palm_rpy_deg": np.round(np.rad2deg(fp_rpy), 4).tolist(),
            "preview_palm_xyz_m": np.round(pl_xyz, 5).tolist(),
            "preview_palm_rpy_deg": np.round(np.rad2deg(pl_rpy), 3).tolist(),
            "preview_flange_xyz_m": np.round(fl_xyz, 5).tolist(),
            "preview_flange_rpy_deg": np.round(np.rad2deg(fl_rpy), 3).tolist(),
            "roundtrip_pos_err_m": rt_pos_err_m,
            "roundtrip_rot_err_deg": rt_rot_err_deg,
            "workspace_bounds_ok": bounds_ok,
            "min_board_flange_z_m": bounds.min_board_flange_z_m,
            "passed": bool(transform_ok and bounds_ok),
            "provenance": MOUNT_CALIBRATION_PROVENANCE[hand_side],
        }
        if not transform_ok:
            report["blocking_issues"].append("Flange <-> palm SE(3) round-trip precision check failed")

    # 5. Optional offline dry-run rollout check
    if run_dry_run:
        if task == "single_screw":
            dr = run_sdk2_dry_run(
                side_dir,
                hand_side=hand_side,
                obs_modality=resolved_mod,
                seconds=4.0,
                require_v12=True,
            )
            report["checks"]["dry_run"] = dr
        elif task == "ph2_screwdriver":
            from a32_ph2_screwdriver.deploy_real_screwdriver import run_dry_run as run_ph2_dry_run

            dr = run_ph2_dry_run(
                side_dir,
                hand_side=hand_side,
                obs_modality=resolved_mod,
                steps=200,
                ack_right_hand_linkage=(hand_side == "right"),
            )
            report["checks"]["dry_run"] = dr
        else:
            from a32_multi_knob.deploy_real_multi_screw import (
                adapt_single_screw_bundle,
                run_dry_run_benchmark,
            )
            import tempfile

            if "modality_metadata" not in cfg or cfg.get("task") != "a32_v12_sequential_multi_screw":
                with tempfile.TemporaryDirectory(prefix="preflight_multi_") as td:
                    adapted = adapt_single_screw_bundle(
                        side_dir,
                        Path(td) / "adapted",
                        hand_side=hand_side,
                        obs_modality=resolved_mod,
                    )
                    dr = run_dry_run_benchmark(
                        adapted,
                        hand_side=hand_side,
                        obs_modality=resolved_mod,
                        n_screws=n_screws,
                    )
            else:
                dr = run_dry_run_benchmark(
                    side_dir,
                    hand_side=hand_side,
                    obs_modality=resolved_mod,
                    n_screws=n_screws,
                )
            report["checks"]["dry_run"] = {
                "screws_completed": dr["screws_completed"],
                "latency_mean_ms": dr["latency_mean_ms"],
                "latency_p95_ms": dr["latency_p95_ms"],
                "sdk2_strict_clamping_verified": dr["sdk2_strict_clamping_verified"],
            }

    report["preflight_passed"] = len(report["blocking_issues"]) == 0
    return report


def _parse_vec3(text: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in text.split(",")]
    if len(parts) != 3 or not all(math.isfinite(v) for v in parts):
        raise argparse.ArgumentTypeError(f"Expected 3 finite comma-separated numbers, got {text!r}")
    return (parts[0], parts[1], parts[2])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Pure-CPU Tianji MARVIN + A3.2_v1.2 (SDK 2.0.0) preflight & orientation check.")
    p.add_argument("--bundle", type=Path, required=True, help="Dual-hand bundle root or side bundle dir.")
    p.add_argument("--hand-side", choices=VALID_HAND_SIDES, default="left")
    p.add_argument("--obs-modality", choices=VALID_MODALITIES, default=None)
    p.add_argument("--task", choices=("single_screw", "multi_screw", "ph2_screwdriver"), default="single_screw")
    p.add_argument("--tianji-sdk-root", type=Path, default=None, help="Path to local AGIMani/a3.2-tianji-arm-hand-control clone.")
    p.add_argument("--hand-hardware-config", type=Path, default=None, help="Optional a32_hardware.json path.")
    p.add_argument("--board-origin-xyz", type=_parse_vec3, default=None, help="Board origin x,y,z (m) in MARVIN arm base (default: column side-mount rig).")
    p.add_argument("--target-screw-xyz", type=_parse_vec3, default=None, help="Target screw pose x,y,z (m) in MARVIN arm base (checked against calibrated board/world floors).")
    p.add_argument("--board-rpy-deg", type=_parse_vec3, default=None, help="Board roll,pitch,yaw (deg) in MARVIN arm base (default: column side-mount rig).")
    p.add_argument("--orient-rpy-deg", type=_parse_vec3, default=(0.0, 0.0, 0.0), help="Extra palm roll,pitch,yaw adjustment (deg).")
    p.add_argument("--fixed-scene-meta", type=Path, default=None, help="Optional PH2 scene_meta.json supplying nominal palm pose.")
    p.add_argument("--run-dry-run", action="store_true", help="Also execute offline 50 Hz SDK 2.0.0 dry-run check.")
    p.add_argument("--n-screws", type=int, default=20, help="Number of screws for multi_screw dry-run check.")
    args = p.parse_args(argv)

    rep = run_preflight_checks(
        args.bundle,
        hand_side=args.hand_side,
        obs_modality=args.obs_modality,
        task=args.task,
        tianji_sdk_root=args.tianji_sdk_root,
        hand_hardware_config=args.hand_hardware_config,
        board_origin_xyz_m=args.board_origin_xyz,
        target_screw_xyz_m=args.target_screw_xyz,
        board_rpy_deg=args.board_rpy_deg,
        orient_rpy_deg=args.orient_rpy_deg,
        fixed_scene_meta=args.fixed_scene_meta,
        run_dry_run=args.run_dry_run,
        n_screws=args.n_screws,
    )
    print(json.dumps(rep, indent=2))
    if not rep["preflight_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

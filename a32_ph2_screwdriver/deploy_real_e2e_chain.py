"""Full Real-Robot End-to-End Chain Orchestrator (`SDK 2.0.0` + `A3.2_v1.2`):
  Stage 1-2: Pick up flat screwdriver -> In-hand reorient (`a32_screwdriver_reorient` bundle)
  Stage 3:   Arm approach & PH2 blade-in-screw-slot compliant engagement (<= 4.0 N, timeout + spiral micro-search)
  Stage 4:   In-hand CW twist/drive screw (`a32_ph2_screwdriver` bundle)
  Stage 5:   Pure-proprioception (+ optional 36D tactile) stall confirm -> Safe release & arm retract

Zero PyTorch / Newton / MuJoCo dependencies! Runs in pure Python 3 + NumPy at 50 Hz using the approved
shared `a32_knob_sim2real/tactile_proxy.py` (36D `kFunTouchData 0x04`).

Compatibility & Safety Guarantees:
  - Accepts REAL `a32_screwdriver_reorient` bundles natively (`deploy_config.json` + required `export_manifest.json`,
    where Demo 1 `no_tactile` bundles declare `policy_obs_dim == 148` and store `zero_priv_leakage_diff` in
    `export_manifest.json`), AND also accepts upgraded 2x2 Stage 1-2 bundles declaring explicit `obs_modality` /
    `modality_metadata`.
  - Rejects `bool`-coerced numbers, `NaN`/`Inf` values, missing `export_manifest.json`, non-zero privilege leakage,
    `max_engage_force_n > 4.0 N`, side/modality/chirality mismatches, and unacknowledged live right-hand runs.
  - Feeds physical arm/wrist `(wz_m, wp_rad, wz_cmd, wp_cmd)` telemetry into Stage 1-2 runner (no hardcoded open-loop
    20-tick lift ramp!).
  - Latches `ChainState.ESTOP` before raising on non-finite encoder inputs; enforces Stage 3 & Gate 3->4 timeouts,
    strict finite `axial_f <= max_engage_force_n`, spiral micro-search offsets, and drop aborts.
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
import time
from typing import Any, Protocol

import numpy as np

from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    VALID_HAND_SIDES,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
    sdk2_deg_to_rad,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    TACTILE_FEATURE_DIM,
    TactileContractError,
    TactileFrame,
    TactileProxyConfig,
    TouchSlotReading,
    VALID_MODALITIES,
    assemble_actor_observation,
    decode_sdk2_touch_slots,
    tactile_contract_check,
    tactile_feature_dim_for_modality,
)
from a32_ph2_screwdriver.deploy_real_screwdriver import (
    ACT_DIM,
    CONTROL_DT,
    DeploymentContractError,
    PH2RealHardwareController,
    StandalonePH2NumpyActor,
    make_synthetic_touch_slots,
    require_strict_float,
    require_strict_int,
    resolve_ph2_bundle_dir,
)


E2E_CONTRACT_SCHEMA_VERSION: int = 1
E2E_CONTRACT_NAME: str = "a32_ph2_e2e_pickup_reorient_engage_drive"
REORIENT_PROPRIO_DIM: int = 148
STAGE1_LIFT_Z_M: float = 0.250
STAGE1_PITCH_DELTA_RAD: float = math.radians(36.0)


class ChainState(str, Enum):
    IDLE = "IDLE"
    STAGE1_2_PICKUP_REORIENT = "STAGE1_2_PICKUP_REORIENT"
    GATE_12_TO_3_GRASP_HOLD = "GATE_12_TO_3_GRASP_HOLD"
    STAGE3_ARM_ENGAGE_SLOT = "STAGE3_ARM_ENGAGE_SLOT"
    GATE_3_TO_4_SEAT_CONFIRM = "GATE_3_TO_4_SEAT_CONFIRM"
    STAGE4_DRIVE_SCREW = "STAGE4_DRIVE_SCREW"
    SAFE_RELEASE_RETRACT = "SAFE_RELEASE_RETRACT"
    COMPLETED = "COMPLETED"
    ABORTED_DROP = "ABORTED_DROP"
    ABORTED_FAULT = "ABORTED_FAULT"
    ESTOP = "ESTOP"


class ArmInterface(Protocol):
    """Abstract robot-arm interface for Stage 1 lift telemetry, Stage 3 slot engage, and safe retract."""

    def get_stage1_wrist_state(self) -> tuple[float, float, float, float]: ...
    def move_to_pose(self, pose_xyz_quat_wxyz: list[float], speed_mps: float) -> bool: ...
    def compliant_axial_engage(
        self,
        target_pose_xyz_quat_wxyz: list[float],
        preload_force_n: float,
        max_force_n: float,
    ) -> tuple[bool, float]: ...
    def retract(self, retract_pose_xyz_quat_wxyz: list[float], speed_mps: float) -> bool: ...


class MockDryRunArm:
    """Deterministic mock arm for offline `--dry-run` E2E verification (including dwell-gated Stage 1 lift telemetry)."""

    def __init__(
        self,
        *,
        stage1_dwell_ticks: int = 15,
        stage1_lift_ticks: int = 20,
        approach_ticks: int = 10,
        engage_ticks: int = 8,
        retract_ticks: int = 6,
    ):
        self.stage1_dwell_ticks = int(stage1_dwell_ticks)
        self.stage1_lift_ticks = max(1, int(stage1_lift_ticks))
        self.approach_ticks = int(approach_ticks)
        self.engage_ticks = int(engage_ticks)
        self.retract_ticks = int(retract_ticks)
        self._s1_k = 0
        self._app_k = 0
        self._eng_k = 0
        self._ret_k = 0
        self.last_pose: list[float] = [0.0, 0.0, 0.34, 1.0, 0.0, 0.0, 0.0]
        self.engage_poses_seen: list[list[float]] = []

    def get_stage1_wrist_state(self) -> tuple[float, float, float, float]:
        """Dry-run synthetic dwell + smooth Stage 1 lift `(wz_m, wp_rad, wz_cmd, wp_cmd)`."""
        self._s1_k += 1
        if self._s1_k <= self.stage1_dwell_ticks:
            return (0.0, 0.0, 0.0, 0.0)
        p = min(1.0, float(self._s1_k - self.stage1_dwell_ticks) / float(self.stage1_lift_ticks))
        wz_cmd = STAGE1_LIFT_Z_M * p
        wp_cmd = STAGE1_PITCH_DELTA_RAD * p
        return (0.98 * wz_cmd, 0.98 * wp_cmd, wz_cmd, wp_cmd)

    def move_to_pose(self, pose_xyz_quat_wxyz: list[float], speed_mps: float) -> bool:
        self.last_pose = list(pose_xyz_quat_wxyz)
        self._app_k += 1
        return self._app_k >= self.approach_ticks

    def compliant_axial_engage(
        self,
        target_pose_xyz_quat_wxyz: list[float],
        preload_force_n: float,
        max_force_n: float,
    ) -> tuple[bool, float]:
        self.last_pose = list(target_pose_xyz_quat_wxyz)
        self.engage_poses_seen.append(list(target_pose_xyz_quat_wxyz))
        self._eng_k += 1
        frac = min(1.0, self._eng_k / max(1, self.engage_ticks))
        measured_axial_f = min(max_force_n, preload_force_n * frac)
        return self._eng_k >= self.engage_ticks, float(measured_axial_f)

    def retract(self, retract_pose_xyz_quat_wxyz: list[float], speed_mps: float) -> bool:
        self.last_pose = list(retract_pose_xyz_quat_wxyz)
        self._ret_k += 1
        return self._ret_k >= self.retract_ticks


def default_handoff_contract_dict(
    *,
    hand_side: str,
    obs_modality: str,
    stage1_2_reorient_bundle: Path | str,
    stage4_drive_bundle: Path | str,
) -> dict[str, Any]:
    """Generate a clean, versioned E2E handoff contract JSON dictionary."""
    if hand_side not in VALID_HAND_SIDES:
        raise DeploymentContractError(f"Invalid hand_side={hand_side!r}")
    try:
        tactile_feature_dim_for_modality(obs_modality)
    except TactileContractError as exc:
        raise DeploymentContractError(str(exc)) from exc
    return {
        "schema_version": E2E_CONTRACT_SCHEMA_VERSION,
        "contract_name": E2E_CONTRACT_NAME,
        "hand_model": A3_HAND_MODEL_V12,
        "sdk_version": A3_SDK_VERSION,
        "hand_side": hand_side,
        "obs_modality": obs_modality,
        "screw_direction": "cw_tighten",
        "stage1_2_reorient_bundle": str(stage1_2_reorient_bundle),
        "stage3_engage_arm_waypoint": {
            "frame_id": "workcell_base",
            "pre_engage_pose_m_quat_wxyz": [0.0, 0.0, 0.340, 1.0, 0.0, 0.0, 0.0],
            "engage_pose_m_quat_wxyz": [0.0, 0.0, 0.310, 1.0, 0.0, 0.0, 0.0],
            "retract_pose_m_quat_wxyz": [0.0, 0.0, 0.380, 1.0, 0.0, 0.0, 0.0],
            "spiral_search_radius_m": 0.0025,
            "axial_approach_speed_mps": 0.015,
            "axial_preload_force_n": 2.0,
            "max_engage_force_n": 4.0,
            "timeout_s": 6.0,
        },
        "stage4_drive_bundle": str(stage4_drive_bundle),
        "transition_gates": {
            "stage1_2_min_steps": 25,
            "stage1_2_to_3_grasp_retention_min_err_rad": 0.020,
            "stage1_2_to_3_settle_qd_rms_max_rad_s": 0.20,
            "stage1_2_to_3_hold_steps": 15,
            "stage1_2_to_3_min_tactile_slots": 2,
            "stage3_to_4_seat_tracking_err_min_rad": 0.020,
            "stage3_to_4_seat_hold_steps": 10,
            "stage3_to_4_seat_timeout_steps": 100,
            "stage4_stall_confirm_err_rad": 0.16,
            "stage4_stall_hold_s": 1.0,
            "stage4_max_drive_s": 12.0,
            "drop_abort_err_min_rad": 0.004,
            "drop_abort_hold_steps": 15,
            "safe_release_ramp_steps": 15,
        },
    }


def _validate_stage12_reorient_bundle(
    bdir: Path,
    *,
    side: str,
    mod: str,
    require_hardware_calibrated: bool = False,
) -> dict[str, Any]:
    """Validate Stage 1-2 bundle supporting BOTH real `a32_screwdriver_reorient` schema & 2x2 schema."""
    cfg = json.loads((bdir / "deploy_config.json").read_text())
    em = json.loads((bdir / "export_manifest.json").read_text())

    if cfg.get("hand_model") != A3_HAND_MODEL_V12:
        raise DeploymentContractError(f"stage1_2 hand_model={cfg.get('hand_model')!r} != {A3_HAND_MODEL_V12!r}")
    if cfg.get("sdk_version") != A3_SDK_VERSION:
        raise DeploymentContractError(f"stage1_2 sdk_version={cfg.get('sdk_version')!r} != {A3_SDK_VERSION!r}")
    if cfg.get("hand_side") != side:
        raise DeploymentContractError(f"stage1_2 hand_side={cfg.get('hand_side')!r} != contract {side!r}")
    if cfg.get("screw_direction") != "cw_tighten":
        raise DeploymentContractError(f"stage1_2 screw_direction={cfg.get('screw_direction')!r} != 'cw_tighten'")

    # Unconditionally validate export_manifest.json (zero leakage + finite parity).
    em_leak = require_strict_float(em.get("zero_priv_leakage_diff"), "stage1_2.export_manifest.zero_priv_leakage_diff")
    if em_leak != 0.0:
        raise DeploymentContractError(f"stage1_2 export_manifest reports non-zero leakage: {em_leak}")
    if "zero_priv_leakage_diff" in cfg:
        cfg_leak = require_strict_float(cfg["zero_priv_leakage_diff"], "stage1_2.deploy_config.zero_priv_leakage_diff")
        if cfg_leak != 0.0:
            raise DeploymentContractError(f"stage1_2 deploy_config reports non-zero leakage: {cfg_leak}")
    em_parity = require_strict_float(em.get("numpy_vs_pytorch_max_err"), "stage1_2.export_manifest.numpy_vs_pytorch_max_err")
    if not (0.0 <= em_parity < 1e-4):
        raise DeploymentContractError(f"stage1_2 export_manifest parity error={em_parity!r} must be in [0, 1e-4)")

    p_dim = require_strict_int(cfg.get("policy_obs_dim"), "stage1_2.deploy_config.policy_obs_dim")
    exp_dim = REORIENT_PROPRIO_DIM + tactile_feature_dim_for_modality(mod)

    # Real `a32_screwdriver_reorient` bundles omit `obs_modality` for 148D pure-proprioception (`no_tactile`) runs.
    if "obs_modality" in cfg:
        if cfg["obs_modality"] != mod:
            raise DeploymentContractError(f"stage1_2 obs_modality={cfg['obs_modality']!r} != contract {mod!r}")
    else:
        if mod != MODALITY_NO_TACTILE or p_dim != REORIENT_PROPRIO_DIM:
            raise DeploymentContractError(
                f"stage1_2 deploy_config omits obs_modality, which is only valid for 148D no_tactile Demo 1 bundles "
                f"(got contract mod={mod!r}, policy_obs_dim={p_dim})"
            )

    if p_dim != exp_dim:
        raise DeploymentContractError(f"stage1_2 policy_obs_dim={p_dim} != expected {exp_dim} for modality={mod!r}")

    req_cal = bool(require_hardware_calibrated) and (mod == MODALITY_WITH_TACTILE)
    if "modality_metadata" in cfg and isinstance(cfg["modality_metadata"], dict):
        try:
            tactile_contract_check(
                cfg["modality_metadata"],
                expected_modality=mod,
                expected_hand_side=side,
                actor_obs_dim=exp_dim,
                require_hardware_calibrated=req_cal,
            )
        except TactileContractError as exc:
            raise DeploymentContractError(f"stage1_2 tactile_contract_check failed: {exc}") from exc
        if req_cal and "calibrated_for_hardware" in cfg and cfg.get("calibrated_for_hardware") is not True:
            raise DeploymentContractError(
                "stage1_2 with_tactile bundle top-level calibrated_for_hardware is not True in live mode"
            )
    elif req_cal:
        if cfg.get("calibrated_for_hardware") is not True:
            raise DeploymentContractError(
                "stage1_2 with_tactile bundle is not marked calibrated_for_hardware=True in live mode "
                "(pass dry_run=True or allow_uncalibrated_tactile=True for bench testing)"
            )

    return {
        "dir": str(bdir),
        "policy_obs_dim": p_dim,
        "hand_side": side,
        "obs_modality": mod,
        "hand_model": cfg["hand_model"],
        "sdk_version": cfg["sdk_version"],
        "zero_priv_leakage_diff": em_leak,
        "numpy_vs_pytorch_max_err": em_parity,
    }


def validate_e2e_handoff_contract(
    contract: dict[str, Any],
    *,
    expected_hand_side: str | None = None,
    expected_obs_modality: str | None = None,
    require_hardware_calibrated: bool = False,
) -> dict[str, Any]:
    """Strictly validate E2E handoff contract JSON and BOTH Stage 1-2 & Stage 4 bundles (zero NaN/bool bypasses!)."""
    sv = require_strict_int(contract.get("schema_version"), "contract.schema_version")
    if sv != E2E_CONTRACT_SCHEMA_VERSION:
        raise DeploymentContractError(f"Unsupported contract schema_version={sv}; expected {E2E_CONTRACT_SCHEMA_VERSION}")
    if contract.get("hand_model") != A3_HAND_MODEL_V12:
        raise DeploymentContractError(f"Contract hand_model={contract.get('hand_model')!r} forbidden; expected {A3_HAND_MODEL_V12!r}")
    if contract.get("sdk_version") != A3_SDK_VERSION:
        raise DeploymentContractError(f"Contract sdk_version={contract.get('sdk_version')!r} != {A3_SDK_VERSION!r}")
    if contract.get("screw_direction") != "cw_tighten":
        raise DeploymentContractError(f"Contract screw_direction={contract.get('screw_direction')!r} != 'cw_tighten'")

    side = str(contract.get("hand_side", ""))
    if side not in VALID_HAND_SIDES:
        raise DeploymentContractError(f"Invalid contract hand_side={side!r}")
    mod = str(contract.get("obs_modality", ""))
    try:
        tactile_feature_dim_for_modality(mod)
    except TactileContractError as exc:
        raise DeploymentContractError(str(exc)) from exc
    if expected_hand_side is not None and side != expected_hand_side:
        raise DeploymentContractError(f"Contract hand_side={side!r} != requested {expected_hand_side!r}")
    if expected_obs_modality is not None and mod != expected_obs_modality:
        raise DeploymentContractError(f"Contract obs_modality={mod!r} != requested {expected_obs_modality!r}")

    wp = contract.get("stage3_engage_arm_waypoint", {})
    if not isinstance(wp, dict):
        raise DeploymentContractError("Missing stage3_engage_arm_waypoint dict")
    for key in ("pre_engage_pose_m_quat_wxyz", "engage_pose_m_quat_wxyz", "retract_pose_m_quat_wxyz"):
        vec = wp.get(key)
        if not isinstance(vec, list) or len(vec) != 7:
            raise DeploymentContractError(f"stage3_engage_arm_waypoint.{key} must be 7 finite floats")
        for idx, v in enumerate(vec):
            require_strict_float(v, f"stage3_engage_arm_waypoint.{key}[{idx}]")
    max_f = require_strict_float(wp.get("max_engage_force_n"), "stage3_engage_arm_waypoint.max_engage_force_n")
    if not (0.0 < max_f <= 4.0 + 1e-6):
        raise DeploymentContractError(f"Stage 3 max_engage_force_n={max_f!r} must be in (0, 4.0] N!")
    preload_f = require_strict_float(wp.get("axial_preload_force_n"), "stage3_engage_arm_waypoint.axial_preload_force_n")
    if not (0.0 <= preload_f <= max_f):
        raise DeploymentContractError(f"Stage 3 axial_preload_force_n={preload_f!r} outside [0, {max_f}] N!")
    timeout_s = require_strict_float(wp.get("timeout_s"), "stage3_engage_arm_waypoint.timeout_s")
    if timeout_s <= 0.0:
        raise DeploymentContractError(f"Stage 3 timeout_s={timeout_s!r} must be > 0")
    spiral_r = require_strict_float(wp.get("spiral_search_radius_m", 0.0), "stage3_engage_arm_waypoint.spiral_search_radius_m")
    if not (0.0 <= spiral_r <= 0.015):
        raise DeploymentContractError(f"Stage 3 spiral_search_radius_m={spiral_r!r} outside [0, 0.015] m")

    s12_dir = resolve_ph2_bundle_dir(contract["stage1_2_reorient_bundle"], hand_side=side, obs_modality=mod)
    s4_dir = resolve_ph2_bundle_dir(contract["stage4_drive_bundle"], hand_side=side, obs_modality=mod)

    s12_summary = _validate_stage12_reorient_bundle(
        s12_dir,
        side=side,
        mod=mod,
        require_hardware_calibrated=require_hardware_calibrated,
    )

    # Validate Stage 4 bundle via PH2RealHardwareController's exact contract checks.
    s4_cfg = json.loads((s4_dir / "deploy_config.json").read_text())
    s4_em = json.loads((s4_dir / "export_manifest.json").read_text())
    if s4_cfg.get("hand_model") != A3_HAND_MODEL_V12:
        raise DeploymentContractError(f"stage4 hand_model={s4_cfg.get('hand_model')!r} != {A3_HAND_MODEL_V12!r}")
    if s4_cfg.get("sdk_version") != A3_SDK_VERSION:
        raise DeploymentContractError(f"stage4 sdk_version={s4_cfg.get('sdk_version')!r} != {A3_SDK_VERSION!r}")
    if s4_cfg.get("hand_side") != side:
        raise DeploymentContractError(f"stage4 hand_side={s4_cfg.get('hand_side')!r} != contract {side!r}")
    if s4_cfg.get("obs_modality") != mod:
        raise DeploymentContractError(f"stage4 obs_modality={s4_cfg.get('obs_modality')!r} != contract {mod!r}")
    if s4_cfg.get("screw_direction") != "cw_tighten":
        raise DeploymentContractError(f"stage4 screw_direction={s4_cfg.get('screw_direction')!r} != 'cw_tighten'")
    s4_leak = require_strict_float(s4_cfg.get("zero_priv_leakage_diff"), "stage4.deploy_config.zero_priv_leakage_diff")
    s4_em_leak = require_strict_float(s4_em.get("zero_priv_leakage_diff"), "stage4.export_manifest.zero_priv_leakage_diff")
    if s4_leak != 0.0 or s4_em_leak != 0.0:
        raise DeploymentContractError("stage4 failed zero-privilege-leakage check!")
    s4_em_parity = require_strict_float(s4_em.get("numpy_vs_pytorch_max_err"), "stage4.export_manifest.numpy_vs_pytorch_max_err")
    if not (0.0 <= s4_em_parity < 1e-6):
        raise DeploymentContractError(f"stage4 export_manifest parity error={s4_em_parity!r} >= 1e-6!")
    s4_pdim = require_strict_int(s4_cfg.get("policy_obs_dim"), "stage4.deploy_config.policy_obs_dim")
    if not isinstance(s4_cfg.get("modality_metadata"), dict):
        raise DeploymentContractError("stage4 deploy_config.json missing 'modality_metadata'")
    try:
        tactile_contract_check(
            s4_cfg["modality_metadata"],
            expected_modality=mod,
            expected_hand_side=side,
            actor_obs_dim=s4_pdim,
            require_hardware_calibrated=(bool(require_hardware_calibrated) and mod == MODALITY_WITH_TACTILE),
        )
    except TactileContractError as exc:
        raise DeploymentContractError(f"stage4 tactile_contract_check failed: {exc}") from exc

    s4_summary = {
        "dir": str(s4_dir),
        "policy_obs_dim": s4_pdim,
        "hand_side": side,
        "obs_modality": mod,
        "hand_model": s4_cfg["hand_model"],
        "sdk_version": s4_cfg["sdk_version"],
        "zero_priv_leakage_diff": s4_leak,
        "numpy_vs_pytorch_max_err": s4_em_parity,
    }

    return {
        "valid": True,
        "hand_side": side,
        "obs_modality": mod,
        "stage1_2_dir": str(s12_dir),
        "stage4_dir": str(s4_dir),
        "bundles": {"stage1_2": s12_summary, "stage4": s4_summary},
    }


class _Stage12ReorientRunner:
    """Pure-NumPy 50 Hz runner for Stage 1-2 (`a32_screwdriver_reorient` 148D/184D Actor) driven by real wrist telemetry."""

    def __init__(self, bundle_dir: Path, *, obs_modality: str, tactile_cfg: TactileProxyConfig):
        self.cfg = json.loads((bundle_dir / "deploy_config.json").read_text())
        self.obs_modality = obs_modality
        self.tactile_cfg = tactile_cfg
        self.actor = StandalonePH2NumpyActor(bundle_dir / "actor_policy_weights.npz")
        exp_dim = REORIENT_PROPRIO_DIM + tactile_feature_dim_for_modality(obs_modality)
        if self.actor.policy_obs_dim != exp_dim:
            raise DeploymentContractError(
                f"Stage 1-2 Actor policy_obs_dim={self.actor.policy_obs_dim} != expected {exp_dim} for {self.obs_modality}"
            )
        self.stage1_q = np.asarray(self.cfg["stage1_q_rad"], dtype=np.float64)
        self.stage2_q = np.asarray(self.cfg["stage2_q_rad"], dtype=np.float64)
        self.urdf_lo20 = np.asarray(self.cfg["urdf_lower_20"], dtype=np.float64)
        self.urdf_hi20 = np.asarray(self.cfg["urdf_upper_20"], dtype=np.float64)
        self.sdk_lo20 = np.asarray(self.cfg["sdk2_lower_20"], dtype=np.float64)
        self.sdk_hi20 = np.asarray(self.cfg["sdk2_upper_20"], dtype=np.float64)
        self.reset(self.stage1_q)

    def reset(self, q0_rad: np.ndarray) -> None:
        self.q_cmd20 = clamp_rad_for_sdk2(q0_rad, urdf_lo20=self.urdf_lo20, urdf_hi20=self.urdf_hi20)
        self.q_hist: deque[np.ndarray] = deque([q0_rad.copy(), q0_rad.copy(), q0_rad.copy()], maxlen=3)
        self.res20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_act20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_prev_act20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.step_idx = 0
        self.lift_progress = 0.0

    def step(
        self,
        q_meas20: np.ndarray,
        qd_meas20: np.ndarray,
        *,
        wrist_state4: tuple[float, float, float, float],
        tactile_frame: TactileFrame | None = None,
    ) -> np.ndarray:
        """Step Stage 1-2 Actor using real arm/wrist telemetry `(wz_m, wp_rad, wz_cmd_m, wp_cmd_rad)`."""
        wz_m, wp_rad, wz_cmd, wp_cmd = [require_strict_float(v, "wrist_state4") for v in wrist_state4]
        self.q_hist.append(q_meas20.copy())
        self.lift_progress = float(np.clip(wz_m / STAGE1_LIFT_Z_M, 0.0, 1.0))
        stage = 1 if self.lift_progress < 0.95 else 2
        alpha = 0.5 - 0.5 * math.cos(math.pi * self.lift_progress)
        q_ref = (1.0 - alpha) * self.stage1_q + alpha * self.stage2_q

        span = np.maximum(self.sdk_hi20 - self.sdk_lo20, 1e-6)
        q_n = np.clip(2.0 * (q_meas20 - self.sdk_lo20) / span - 1.0, -1.5, 1.5)
        qd_n = np.clip(qd_meas20 / 6.0, -5.0, 5.0)
        q_err = np.clip((self.q_cmd20 - q_meas20) / 0.5, -5.0, 5.0)
        q_cmd_n = np.clip(2.0 * (self.q_cmd20 - self.sdk_lo20) / span - 1.0, -1.5, 1.5)
        q_delta = np.clip((q_meas20 - self.q_hist[0]) / 0.3, -5.0, 5.0)
        scalars = np.array(
            [
                1.0 if stage == 1 else 0.0,
                1.0 if stage == 2 else 0.0,
                wz_m / 0.28,
                wp_rad / 0.80,
                wz_cmd / 0.28,
                wp_cmd / 0.80,
                self.lift_progress,
                min(1.0, self.step_idx / 400.0),
            ],
            dtype=np.float64,
        )
        prop148 = np.clip(
            np.concatenate([q_n, qd_n, q_err, q_cmd_n, self.prev_act20, self.prev_prev_act20, q_delta, scalars]),
            -20.0,
            20.0,
        ).astype(np.float32)
        actor_in = assemble_actor_observation(
            prop148,
            tactile_frame if self.obs_modality == MODALITY_WITH_TACTILE else None,
            modality=self.obs_modality,
            expected_proprio_dim=REORIENT_PROPRIO_DIM,
        )

        act20 = self.actor(actor_in).astype(np.float64)
        self.res20 = np.clip(0.65 * self.res20 + 0.1575 * act20, -0.45, 0.45)
        q_des = clamp_rad_for_sdk2(q_ref + self.res20, urdf_lo20=self.urdf_lo20, urdf_hi20=self.urdf_hi20)
        dq_max = 4.5 * CONTROL_DT
        self.q_cmd20 = clamp_rad_for_sdk2(
            self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max),
            urdf_lo20=self.urdf_lo20,
            urdf_hi20=self.urdf_hi20,
        )
        self.prev_prev_act20 = self.prev_act20.copy()
        self.prev_act20 = act20.copy()
        self.step_idx += 1
        return self.q_cmd20.copy()


@dataclass
class E2ETransitionRecord:
    tick: int
    from_state: str
    to_state: str
    reason: str
    err_rms_rad: float
    qd_rms_rad_s: float
    tactile_active_slots: int


class E2EScrewdrivingOrchestrator:
    """Real-robot 50 Hz state machine: Pickup/Reorient -> Arm Slot Engage -> Drive Screw -> Safe Release."""

    def __init__(
        self,
        contract: dict[str, Any],
        arm: ArmInterface,
        *,
        expected_hand_side: str | None = None,
        expected_obs_modality: str | None = None,
        require_right_linkage_ack: bool = False,
        ack_right_hand_linkage: bool = False,
        dry_run: bool = False,
        allow_uncalibrated_tactile: bool = False,
        tactile_config: TactileProxyConfig | None = None,
    ):
        self.dry_run = bool(dry_run)
        self.allow_uncalibrated_tactile = bool(allow_uncalibrated_tactile)
        require_hw_cal = (not self.dry_run) and (not self.allow_uncalibrated_tactile)
        self.validation = validate_e2e_handoff_contract(
            contract,
            expected_hand_side=expected_hand_side,
            expected_obs_modality=expected_obs_modality,
            require_hardware_calibrated=require_hw_cal,
        )
        self.contract = contract
        self.hand_side = self.validation["hand_side"]
        self.obs_modality = self.validation["obs_modality"]
        self.arm = arm
        self.wp = contract["stage3_engage_arm_waypoint"]
        self.gates = contract["transition_gates"]
        self.tactile_cfg = tactile_config if tactile_config is not None else TactileProxyConfig(force_full_scale=4.0)

        if self.hand_side == "right":
            self.right_hand_linkage_note = RIGHT_HAND_SDK2_LINKAGE_NOTE
            if require_right_linkage_ack and not ack_right_hand_linkage:
                raise DeploymentContractError(
                    f"Right-hand E2E hardware run requires --ack-right-hand-linkage: {self.right_hand_linkage_note}"
                )
        else:
            self.right_hand_linkage_note = ""

        self.stage12 = _Stage12ReorientRunner(
            Path(self.validation["stage1_2_dir"]),
            obs_modality=self.obs_modality,
            tactile_cfg=self.tactile_cfg,
        )
        self.stage4 = PH2RealHardwareController(
            Path(self.validation["stage4_dir"]),
            hand_side=self.hand_side,
            obs_modality=self.obs_modality,
            startup_ramp_s=0.10,
            stall_err_thresh_rad=float(self.gates["stage4_stall_confirm_err_rad"]),
            stall_hold_s=float(self.gates["stage4_stall_hold_s"]),
            max_episode_s=float(self.gates["stage4_max_drive_s"]),
            require_right_linkage_ack=require_right_linkage_ack,
            ack_right_hand_linkage=ack_right_hand_linkage,
            dry_run=dry_run,
            allow_uncalibrated_tactile=allow_uncalibrated_tactile,
            tactile_config=self.tactile_cfg,
        )
        self.state = ChainState.IDLE
        self.tick = 0
        self.transitions: list[E2ETransitionRecord] = []
        self._hold_counter = 0
        self._drop_counter = 0
        self._stage3_ticks = 0
        self._stage3_spiral_k = 0
        self._gate34_ticks = 0
        self._release_k = 0
        self._stage4_ticks = 0
        self._q_prev_meas = self.stage12.stage1_q.copy()
        self._q_hold_cmd = self.stage12.stage1_q.copy()
        self._q_release_start = self.stage4.q_home20.copy()
        self._stage3_approached = False
        self._prev_tactile_force: np.ndarray | None = None
        self._prev_tactile_valid: np.ndarray | None = None

    def start(self, q20_initial_deg: np.ndarray) -> None:
        q0 = sdk2_deg_to_rad(q20_initial_deg)
        self.stage12.reset(q0)
        self.stage4.reset(q0)
        self._q_prev_meas = q0.copy()
        self._q_hold_cmd = self.stage12.q_cmd20.copy()
        self._hold_counter = 0
        self._drop_counter = 0
        self._stage3_ticks = 0
        self._stage3_spiral_k = 0
        self._gate34_ticks = 0
        self._release_k = 0
        self._stage4_ticks = 0
        self._stage3_approached = False
        self._prev_tactile_force = None
        self._prev_tactile_valid = None
        self.tick = 0
        self.transitions = []
        self._transition(ChainState.STAGE1_2_PICKUP_REORIENT, "chain_started", 0.0, 0.0, 0)

    def _transition(self, target: ChainState, reason: str, err_rms: float, qd_rms: float, tac_slots: int) -> None:
        self.transitions.append(
            E2ETransitionRecord(
                tick=self.tick,
                from_state=self.state.value,
                to_state=target.value,
                reason=reason,
                err_rms_rad=round(err_rms, 4),
                qd_rms_rad_s=round(qd_rms, 4),
                tactile_active_slots=int(tac_slots),
            )
        )
        self.state = target
        self._hold_counter = 0
        self._drop_counter = 0

    def trigger_estop(self, reason: str = "manual_estop") -> np.ndarray:
        if self.state != ChainState.ESTOP:
            self._transition(ChainState.ESTOP, reason, 0.0, 0.0, 0)
        return rad_to_sdk2_deg(self._q_hold_cmd, strict=True)

    def _spiral_engage_pose(self) -> list[float]:
        """Compute Archimedean spiral micro-search waypoint around `engage_pose_m_quat_wxyz` within `spiral_search_radius_m`."""
        base = list(self.wp["engage_pose_m_quat_wxyz"])
        r_max = float(self.wp.get("spiral_search_radius_m", 0.0))
        if r_max <= 0.0 or self._stage3_spiral_k == 0:
            return base
        theta = 0.65 * float(self._stage3_spiral_k)
        frac = min(1.0, float(self._stage3_spiral_k) / 40.0)
        r = r_max * frac
        base[0] = float(base[0]) + r * math.cos(theta)
        base[1] = float(base[1]) + r * math.sin(theta)
        return base

    def step_sdk2_deg(
        self,
        q20_meas_deg: np.ndarray,
        qd20_meas_deg_s: np.ndarray | None = None,
        *,
        touch_slots: Sequence[TouchSlotReading | dict[str, Any]] | TactileFrame | None = None,
        arm_wrist_state: tuple[float, float, float, float] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Execute one 50 Hz orchestrator tick returning strictly verified `SDK 2.0.0` float32 degrees."""
        try:
            q_meas = sdk2_deg_to_rad(q20_meas_deg)
            if qd20_meas_deg_s is None:
                qd_meas = (q_meas - self._q_prev_meas) / CONTROL_DT
            else:
                qd_meas = sdk2_deg_to_rad(qd20_meas_deg_s)
            if not (np.isfinite(q_meas).all() and np.isfinite(qd_meas).all()):
                raise ValueError("Non-finite joint feedback")
        except Exception:
            self.trigger_estop("non_finite_joint_feedback")
            raise
        self._q_prev_meas = q_meas.copy()

        tac_frame: TactileFrame | None = None
        tac_slots = 0
        if self.obs_modality == MODALITY_WITH_TACTILE:
            if isinstance(touch_slots, TactileFrame):
                tac_frame = touch_slots
            elif touch_slots is not None:
                tac_frame = decode_sdk2_touch_slots(
                    touch_slots,
                    config=self.tactile_cfg,
                    prev_force_norm=self._prev_tactile_force,
                    prev_valid_mask=self._prev_tactile_valid,
                )
            else:
                self.trigger_estop("missing_tactile_stream")
                raise DeploymentContractError("with_tactile E2E chain requires SDK 2.0.0 TouchSlot stream")
            self._prev_tactile_force = tac_frame.force_norm.astype(np.float64).copy()
            self._prev_tactile_valid = tac_frame.valid_mask.astype(np.float64).copy()
            tac_slots = int(np.sum(tac_frame.contact_flag > 0.5))
        elif touch_slots is not None:
            self.trigger_estop("tactile_leakage_to_no_tactile")
            raise DeploymentContractError("Zero-leakage violation: touch_slots passed to no_tactile E2E chain")

        err_rms = float(np.sqrt(np.mean((self._q_hold_cmd[:16] - q_meas[:16]) ** 2)))
        qd_rms = float(np.sqrt(np.mean(qd_meas[:16] ** 2)))

        if self.state in (ChainState.COMPLETED, ChainState.ABORTED_DROP, ChainState.ABORTED_FAULT, ChainState.ESTOP):
            cmd_deg = rad_to_sdk2_deg(self._q_hold_cmd, strict=True)
            return cmd_deg, {"state": self.state.value, "tick": self.tick, "done": True}

        if self.state == ChainState.STAGE1_2_PICKUP_REORIENT:
            w_state = arm_wrist_state if arm_wrist_state is not None else self.arm.get_stage1_wrist_state()
            q_cmd = self.stage12.step(q_meas, qd_meas, wrist_state4=w_state, tactile_frame=tac_frame)
            self._q_hold_cmd = q_cmd.copy()
            err_rms = float(np.sqrt(np.mean((q_cmd[:16] - q_meas[:16]) ** 2)))
            grasp_ok = err_rms >= float(self.gates["stage1_2_to_3_grasp_retention_min_err_rad"])
            quiet_ok = qd_rms <= float(self.gates["stage1_2_to_3_settle_qd_rms_max_rad_s"])
            lift_ok = self.stage12.lift_progress >= 0.95
            tac_ok = True if self.obs_modality == MODALITY_NO_TACTILE else (tac_slots >= int(self.gates["stage1_2_to_3_min_tactile_slots"]))
            if self.stage12.step_idx >= int(self.gates["stage1_2_min_steps"]) and lift_ok and grasp_ok and quiet_ok and tac_ok:
                self._transition(ChainState.GATE_12_TO_3_GRASP_HOLD, "stage1_2_grasp_settled", err_rms, qd_rms, tac_slots)
            cmd_rad = q_cmd

        elif self.state == ChainState.GATE_12_TO_3_GRASP_HOLD:
            cmd_rad = self._q_hold_cmd.copy()
            grasp_ok = err_rms >= float(self.gates["stage1_2_to_3_grasp_retention_min_err_rad"])
            tac_ok = True if self.obs_modality == MODALITY_NO_TACTILE else (tac_slots >= int(self.gates["stage1_2_to_3_min_tactile_slots"]))
            if grasp_ok and tac_ok:
                self._hold_counter += 1
                self._drop_counter = 0
                if self._hold_counter >= int(self.gates["stage1_2_to_3_hold_steps"]):
                    self._stage3_ticks = 0
                    self._stage3_spiral_k = 0
                    self._transition(ChainState.STAGE3_ARM_ENGAGE_SLOT, "pure_proprio_grasp_retention_confirmed", err_rms, qd_rms, tac_slots)
            else:
                self._hold_counter = 0
                self._drop_counter += 1
                if self._drop_counter >= int(self.gates["drop_abort_hold_steps"]):
                    self._transition(ChainState.ABORTED_DROP, "grasp_lost_before_stage3", err_rms, qd_rms, tac_slots)

        elif self.state == ChainState.STAGE3_ARM_ENGAGE_SLOT:
            cmd_rad = self._q_hold_cmd.copy()
            self._stage3_ticks += 1
            stage3_timeout_ticks = max(1, int(round(float(self.wp["timeout_s"]) / CONTROL_DT)))
            if self._stage3_ticks > stage3_timeout_ticks:
                self._transition(ChainState.ABORTED_FAULT, "stage3_engage_timeout", err_rms, qd_rms, tac_slots)
            elif err_rms < float(self.gates["drop_abort_err_min_rad"]):
                self._drop_counter += 1
                if self._drop_counter >= int(self.gates["drop_abort_hold_steps"]):
                    self._transition(ChainState.ABORTED_DROP, "tool_dropped_during_arm_transit", err_rms, qd_rms, tac_slots)
            else:
                self._drop_counter = 0
                if not self._stage3_approached:
                    self._stage3_approached = self.arm.move_to_pose(
                        self.wp["pre_engage_pose_m_quat_wxyz"],
                        float(self.wp["axial_approach_speed_mps"]),
                    )
                else:
                    target_pose = self._spiral_engage_pose()
                    self._stage3_spiral_k += 1
                    seated, axial_f = self.arm.compliant_axial_engage(
                        target_pose,
                        float(self.wp["axial_preload_force_n"]),
                        float(self.wp["max_engage_force_n"]),
                    )
                    max_f_cap = float(self.wp["max_engage_force_n"])
                    f_valid = (
                        not isinstance(axial_f, (bool, np.bool_))
                        and isinstance(axial_f, (int, float, np.integer, np.floating))
                        and math.isfinite(float(axial_f))
                    )
                    if not f_valid or float(axial_f) < 0.0 or float(axial_f) > max_f_cap:
                        self._transition(ChainState.ABORTED_FAULT, f"stage3_invalid_or_over_force_{axial_f!r}N", err_rms, qd_rms, tac_slots)
                    elif seated:
                        self._gate34_ticks = 0
                        self._transition(ChainState.GATE_3_TO_4_SEAT_CONFIRM, f"slot_seated_f={float(axial_f):.2f}N", err_rms, qd_rms, tac_slots)

        elif self.state == ChainState.GATE_3_TO_4_SEAT_CONFIRM:
            cmd_rad = self._q_hold_cmd.copy()
            self._gate34_ticks += 1
            seat_timeout = int(self.gates.get("stage3_to_4_seat_timeout_steps", 100))
            if self._gate34_ticks > seat_timeout:
                self._transition(ChainState.ABORTED_FAULT, "gate3_to_4_seat_timeout", err_rms, qd_rms, tac_slots)
            elif err_rms < float(self.gates["drop_abort_err_min_rad"]):
                self._hold_counter = 0
                self._drop_counter += 1
                if self._drop_counter >= int(self.gates["drop_abort_hold_steps"]):
                    self._transition(ChainState.ABORTED_DROP, "tool_dropped_during_seat_confirm", err_rms, qd_rms, tac_slots)
            elif err_rms >= float(self.gates["stage3_to_4_seat_tracking_err_min_rad"]):
                self._drop_counter = 0
                self._hold_counter += 1
                if self._hold_counter >= int(self.gates["stage3_to_4_seat_hold_steps"]):
                    self.stage4.reset(q_meas)
                    self._transition(ChainState.STAGE4_DRIVE_SCREW, "seat_confirmed_starting_stage4", err_rms, qd_rms, tac_slots)
            else:
                self._hold_counter = 0

        elif self.state == ChainState.STAGE4_DRIVE_SCREW:
            cmd_rad, s4_tel = self.stage4.step(q_meas, qd_meas, touch_slots=tac_frame)
            self._q_hold_cmd = cmd_rad.copy()
            self._stage4_ticks += 1
            if s4_tel["drop_detected"]:
                self._transition(ChainState.ABORTED_DROP, "stage4_drop_detected", err_rms, qd_rms, tac_slots)
            elif s4_tel["stall_detected"] or self._stage4_ticks >= int(round(float(self.gates["stage4_max_drive_s"]) / CONTROL_DT)):
                reason = "stage4_stall_bottom_out_confirmed" if s4_tel["stall_detected"] else "stage4_max_duration_reached"
                self._q_release_start = self._q_hold_cmd.copy()
                self._release_k = 0
                self._transition(ChainState.SAFE_RELEASE_RETRACT, reason, err_rms, qd_rms, tac_slots)

        elif self.state == ChainState.SAFE_RELEASE_RETRACT:
            n_rel = max(1, int(self.gates["safe_release_ramp_steps"]))
            self._release_k += 1
            alpha = 0.5 - 0.5 * math.cos(math.pi * min(1.0, self._release_k / float(n_rel)))
            q_open = self.stage4.safe_release_target_rad()
            cmd_rad = clamp_rad_for_sdk2(
                (1.0 - alpha) * self._q_release_start + alpha * q_open,
                urdf_lo20=self.stage4.urdf_lo20,
                urdf_hi20=self.stage4.urdf_hi20,
            )
            self._q_hold_cmd = cmd_rad.copy()
            if self._release_k >= n_rel:
                retracted = self.arm.retract(
                    self.wp["retract_pose_m_quat_wxyz"],
                    float(self.wp["axial_approach_speed_mps"]),
                )
                if retracted:
                    self._transition(ChainState.COMPLETED, "safe_release_and_retract_complete", err_rms, qd_rms, tac_slots)
        else:
            cmd_rad = self._q_hold_cmd.copy()

        cmd_deg = rad_to_sdk2_deg(cmd_rad, strict=True)
        self.tick += 1
        return cmd_deg, {
            "state": self.state.value,
            "tick": self.tick,
            "err_rms_rad": round(err_rms, 4),
            "qd_rms_rad_s": round(qd_rms, 4),
            "tactile_active_slots": tac_slots,
            "done": self.state in (ChainState.COMPLETED, ChainState.ABORTED_DROP, ChainState.ABORTED_FAULT, ChainState.ESTOP),
        }


def run_e2e_dry_run(
    contract: dict[str, Any],
    *,
    expected_hand_side: str | None = None,
    expected_obs_modality: str | None = None,
    max_ticks: int = 380,
    ack_right_hand_linkage: bool = False,
) -> dict[str, Any]:
    """Execute the complete 4-stage E2E state machine offline with synthetic compliant plant + mock arm."""
    arm = MockDryRunArm(stage1_dwell_ticks=15, stage1_lift_ticks=20, approach_ticks=10, engage_ticks=8, retract_ticks=6)
    orch = E2EScrewdrivingOrchestrator(
        contract,
        arm,
        expected_hand_side=expected_hand_side,
        expected_obs_modality=expected_obs_modality,
        require_right_linkage_ack=False,
        ack_right_hand_linkage=ack_right_hand_linkage,
        dry_run=True,
    )
    q_meas = orch.stage12.stage1_q.copy()
    orch.start(rad_to_sdk2_deg(q_meas, strict=False))

    latencies_ms: list[float] = []
    states_visited: list[str] = [orch.state.value]

    for _ in range(int(max_ticks)):
        t_slots = (
            make_synthetic_touch_slots([2.0, 1.6, 1.5, 1.1, 0.0, 0.4])
            if orch.obs_modality == MODALITY_WITH_TACTILE
            else None
        )
        t0 = time.perf_counter()
        q_cmd_deg, tel = orch.step_sdk2_deg(
            rad_to_sdk2_deg(q_meas, strict=False),
            touch_slots=t_slots,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        _ = rad_to_sdk2_deg(sdk2_deg_to_rad(q_cmd_deg), strict=True)
        if tel["state"] != states_visited[-1]:
            states_visited.append(tel["state"])

        q_cmd_rad = sdk2_deg_to_rad(q_cmd_deg)
        if orch.state == ChainState.STAGE4_DRIVE_SCREW and orch._stage4_ticks > 65:
            lag = 0.20
        elif orch.state == ChainState.SAFE_RELEASE_RETRACT:
            lag = 0.0
        else:
            lag = 0.045
        q_target_eff = q_cmd_rad - lag * np.ones(20, dtype=np.float64)
        q_meas = q_meas + 0.60 * (q_target_eff - q_meas)

        if tel["done"]:
            break

    lat = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "e2e_dry_run_ok": orch.state == ChainState.COMPLETED,
        "final_state": orch.state.value,
        "hand_model": A3_HAND_MODEL_V12,
        "sdk_version": A3_SDK_VERSION,
        "hand_side": orch.hand_side,
        "obs_modality": orch.obs_modality,
        "total_ticks": orch.tick,
        "states_visited": states_visited,
        "transitions": [t.__dict__ for t in orch.transitions],
        "mean_latency_ms": round(float(np.mean(lat)), 4),
        "p99_latency_ms": round(float(np.percentile(lat, 99)), 4),
        "max_latency_ms": round(float(np.max(lat)), 4),
        "right_hand_linkage_note": orch.right_hand_linkage_note,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Real-robot SDK 2.0.0 E2E screwdriving chain orchestrator.")
    p.add_argument("--contract-json", type=Path, required=True)
    p.add_argument("--hand-side", choices=list(VALID_HAND_SIDES), default=None)
    p.add_argument("--obs-modality", choices=list(VALID_MODALITIES), default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-ticks", type=int, default=380)
    p.add_argument("--ack-right-hand-linkage", action="store_true")
    p.add_argument(
        "--allow-uncalibrated-tactile",
        action="store_true",
        help="Bench opt-in to validate uncalibrated with_tactile E2E bundles in live mode (default: fail closed)",
    )
    args = p.parse_args()

    contract = json.loads(args.contract_json.read_text())
    if args.dry_run:
        res = run_e2e_dry_run(
            contract,
            expected_hand_side=args.hand_side,
            expected_obs_modality=args.obs_modality,
            max_ticks=args.max_ticks,
            ack_right_hand_linkage=args.ack_right_hand_linkage,
        )
        print(json.dumps(res, indent=2))
        if not res["e2e_dry_run_ok"]:
            raise SystemExit(1)
    else:
        val = validate_e2e_handoff_contract(
            contract,
            expected_hand_side=args.hand_side,
            expected_obs_modality=args.obs_modality,
            require_hardware_calibrated=(not args.allow_uncalibrated_tactile),
        )
        if val["hand_side"] == "right" and not args.ack_right_hand_linkage:
            raise DeploymentContractError(
                f"Right-hand live E2E CLI requires explicit --ack-right-hand-linkage: {RIGHT_HAND_SDK2_LINKAGE_NOTE}"
            )
        raise SystemExit(
            f"E2E contract validated ({val['hand_side']}/{val['obs_modality']}, SDK {A3_SDK_VERSION}). "
            f"Bind E2EScrewdrivingOrchestrator to live A3HandApi + ArmInterface, or pass --dry-run."
        )


if __name__ == "__main__":
    main()

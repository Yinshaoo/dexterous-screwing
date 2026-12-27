"""Standalone zero-PyTorch / zero-MuJoCo Real-Hardware Deployment SDK for `A3.2_v1.2` Sequential Multi-Screw.

Requires ONLY Python 3 + NumPy (+ read-only `a32_knob_sim2real.{sdk_v2,tactile_proxy}` and pure-NumPy `gait_math_v12`).
Runs strictly on **`AGIMani/a3.2_cpp_sdk_v2` (`SDK 2.0.0`, `v2.0.0-docs-r3`)** with ZERO legacy 1204 / SDK 1.x fallback!

Safety & contract guarantees (hardened against blind review P0/P1/P2 findings):
  1. Strict 2x2 bundle validation (`resolve_multi_screw_bundle_dir`):
       - Requires `deploy_config.json`, `actor_policy_weights.npz`, AND `export_manifest.json` (missing rejected!).
       - Validates `A3.2_v1.2`, `SDK 2.0.0`, `hand_side`, `obs_modality`, `policy_obs_dim`,
         non-bool `zero_priv_leakage_diff == 0.0`, finite non-bool `numpy_vs_pytorch_max_err < 1e-6`,
         canonical `tactile_contract_check(...)`, and finite positive-variance weights inside `PureNumpyMultiScrewActor`.
  2. Strict live-hardware vs dry-run separation (`dry_run: bool = False`):
       - Live mode (`dry_run=False`) REFUSES `arm is None`, REFUSES `DryRunSimulatedArm`, REFUSES missing
         `hardware_confirm_hook`, and requires explicit `acknowledge_right_hand_linkage=True` on right-hand bundles!
       - `DryRunSimulatedArm` is allowed ONLY when `dry_run=True`.
  3. Latched E-stop (`estop_latched: bool`):
       - Arm `SafetyAbortError`, non-finite SDK 2.0.0 encoder degrees, over-current, tracking runaway, or
         `SAFE_RELEASE` jam timeout ALL latch `ESTOP_ABORT` permanently (preserving the FIRST root-cause reason)
         until an explicit `reset()` is called.
  4. Canonical SDK 2.0.0 `kFunTouchData (0x04)` tactile support via `a32_knob_sim2real.tactile_proxy`:
       - Accepts either real SDK 2.0.0 6-slot `TouchSlotReading` sequences (`decode_sdk2_touch_slots`) or
         pre-built `TactileFrame` (or raw normalized 6-slot force arrays in `--dry-run`).
  5. Integrated pure-proprioception stall detection (`ProprioceptiveStallDetector` + optional periodic
     3-finger synchronous CW torque probe `compute_sync_cw_torque_probe_20` <= 4.0 N; ZERO `screw_z` oracle!).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import shutil
import signal
import threading
import time
from typing import Any, Callable

import numpy as np

from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_INTERFACE_RELEASE,
    A3_SDK_VERSION,
    A32_URDF_JOINT_ORDER,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    VALID_HAND_SIDES,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
    sdk2_deg_to_rad,
    validate_dual_hand_bundle,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    TACTILE_FEATURE_DIM,
    TOUCH_MODE_FORCE,
    TOUCH_SLOT_COUNT,
    TactileContractError,
    TactileFrame,
    TactileProxyConfig,
    TouchSlotReading,
    build_modality_metadata,
    decode_sdk2_touch_slots,
    tactile_contract_check,
)
from a32_multi_knob.gait_math_v12 import (
    ACT_DIM,
    ALL_20_SCREW_CELLS,
    BASE_FREQ_HZ,
    BLEND_STEPS,
    CONTINUOUS_HARD_STALL_ERR_THRESH_RAD,
    CONTROL_DT,
    DEFAULT_4_SCREW_CELLS,
    FREQ_SPAN_HZ,
    MAX_FREQ_HZ,
    MIN_FREQ_HZ,
    PRIV_OBS_DIM,
    PROPRIO_OBS_DIM,
    TACTILE_FORCE_SCALE_N,
    TORQUE_PROBE_STALL_ERR_THRESH_RAD,
    VALID_OBS_MODALITIES,
    MultiScrewObsHistory,
    ProprioceptiveStallDetector,
    ScrewBoardWaypoint,
    build_board_waypoints,
    compute_residual_target_20,
    compute_sync_cw_torque_probe_20,
    plan_bounded_quintic_transit,
    policy_obs_dim_for_modality,
    validate_cadence_params,
)


A32_JOINT_ORDER = A32_URDF_JOINT_ORDER


class BundleMismatchError(ValueError):
    """Raised when a bundle fails hand_side, obs_modality, hand_model, manifest, weights, or SDK 2.0.0 validation."""


class SafetyAbortError(RuntimeError):
    """Raised when an E-stop, over-current, non-finite encoder, or arm interlock violation occurs."""


class SequentialState(str, Enum):
    IDLE = "IDLE"
    ARM_APPROACH = "ARM_APPROACH"
    SCREWING = "SCREWING"
    TORQUE_PROBE = "TORQUE_PROBE"
    SAFE_RELEASE = "SAFE_RELEASE"
    ARM_INDEX_NEXT = "ARM_INDEX_NEXT"
    COMPLETE = "COMPLETE"
    ESTOP_ABORT = "ESTOP_ABORT"


def _is_finite_non_bool_number(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return False
    if not isinstance(val, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(val))


def _layernorm_f32(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    """Exact float32 LayerNorm matching PyTorch `nn.LayerNorm` to < 1e-6."""
    xf = x.astype(np.float32, copy=False)
    mu = np.mean(xf, dtype=np.float32)
    var = np.mean(np.square(xf - mu, dtype=np.float32), dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(var + np.float32(eps), dtype=np.float32)
    return ((xf - mu) * inv) * w + b


class PureNumpyMultiScrewActor:
    """Zero-PyTorch pure-NumPy Actor (`197D -> 13D` for `no_tactile`, `233D -> 13D` for `with_tactile`)."""

    _REQUIRED_KEYS: tuple[str, ...] = (
        "policy_obs_dim", "act_dim", "obs_mean", "obs_var", "obs_eps", "clip_obs",
        "w0", "b0", "ln0_w", "ln0_b", "ln0_eps",
        "w1", "b1", "ln1_w", "ln1_b", "ln1_eps",
        "w_out", "b_out",
    )

    def __init__(self, weights_npz: Path | str):
        with np.load(weights_npz, allow_pickle=False) as d:
            missing = [k for k in self._REQUIRED_KEYS if k not in d.files]
            if missing:
                raise BundleMismatchError(f"actor_policy_weights.npz missing keys: {missing}")

            self.policy_obs_dim = int(d["policy_obs_dim"])
            self.act_dim = int(d["act_dim"])
            if self.act_dim != ACT_DIM or self.policy_obs_dim <= 0:
                raise BundleMismatchError(
                    f"Invalid dims in weights: policy_obs_dim={self.policy_obs_dim}, act_dim={self.act_dim}"
                )

            self.obs_mean = d["obs_mean"].astype(np.float64)
            self.obs_var = d["obs_var"].astype(np.float64)
            self.obs_eps = float(d["obs_eps"])
            self.clip_obs = float(d["clip_obs"])
            self.w0 = d["w0"].astype(np.float32)
            self.b0 = d["b0"].astype(np.float32)
            self.ln0_w = d["ln0_w"].astype(np.float32)
            self.ln0_b = d["ln0_b"].astype(np.float32)
            self.ln0_eps = float(d["ln0_eps"])
            self.w1 = d["w1"].astype(np.float32)
            self.b1 = d["b1"].astype(np.float32)
            self.ln1_w = d["ln1_w"].astype(np.float32)
            self.ln1_b = d["ln1_b"].astype(np.float32)
            self.ln1_eps = float(d["ln1_eps"])
            self.w_out = d["w_out"].astype(np.float32)
            self.b_out = d["b_out"].astype(np.float32)

        # P1-1: Strict finiteness, shape, and positive-variance validation on every weight tensor!
        for name, arr in (
            ("obs_mean", self.obs_mean),
            ("obs_var", self.obs_var),
            ("w0", self.w0),
            ("b0", self.b0),
            ("ln0_w", self.ln0_w),
            ("ln0_b", self.ln0_b),
            ("w1", self.w1),
            ("b1", self.b1),
            ("ln1_w", self.ln1_w),
            ("ln1_b", self.ln1_b),
            ("w_out", self.w_out),
            ("b_out", self.b_out),
        ):
            if not np.isfinite(arr).all():
                raise BundleMismatchError(f"Non-finite values in actor weight tensor '{name}'")

        for sname, sval in (
            ("obs_eps", self.obs_eps),
            ("clip_obs", self.clip_obs),
            ("ln0_eps", self.ln0_eps),
            ("ln1_eps", self.ln1_eps),
        ):
            if not math.isfinite(sval) or sval <= 0.0:
                raise BundleMismatchError(f"Invalid actor scalar {sname}={sval!r}; must be finite > 0")

        if self.obs_mean.shape != (self.policy_obs_dim,) or self.obs_var.shape != (self.policy_obs_dim,):
            raise BundleMismatchError("obs_mean / obs_var shape mismatch with policy_obs_dim")
        denom_sq = self.obs_var + self.obs_eps
        if np.any(denom_sq <= 0.0) or not np.isfinite(denom_sq).all():
            raise BundleMismatchError("obs_var + obs_eps must be strictly positive and finite for all channels")
        self.obs_inv_std = 1.0 / np.sqrt(denom_sq)
        if not np.isfinite(self.obs_inv_std).all():
            raise BundleMismatchError("Computed obs_inv_std contains non-finite values")

        h0 = int(self.w0.shape[0])
        h1 = int(self.w1.shape[0])
        if (
            self.w0.shape != (h0, self.policy_obs_dim)
            or self.b0.shape != (h0,)
            or self.ln0_w.shape != (h0,)
            or self.ln0_b.shape != (h0,)
            or self.w1.shape != (h1, h0)
            or self.b1.shape != (h1,)
            or self.ln1_w.shape != (h1,)
            or self.ln1_b.shape != (h1,)
            or self.w_out.shape != (ACT_DIM, h1)
            or self.b_out.shape != (ACT_DIM,)
        ):
            raise BundleMismatchError("Inconsistent MLP weight/bias shapes in actor_policy_weights.npz")

    def __call__(self, actor_obs: np.ndarray) -> np.ndarray:
        x64 = np.asarray(actor_obs, dtype=np.float64).reshape(self.policy_obs_dim)
        if not np.isfinite(x64).all():
            raise SafetyAbortError("Non-finite observation passed to PureNumpyMultiScrewActor")
        x = np.clip((x64 - self.obs_mean) * self.obs_inv_std, -self.clip_obs, self.clip_obs).astype(np.float32)
        h0 = np.tanh(_layernorm_f32(self.w0 @ x + self.b0, self.ln0_w, self.ln0_b, self.ln0_eps))
        h1 = np.tanh(_layernorm_f32(self.w1 @ h0 + self.b1, self.ln1_w, self.ln1_b, self.ln1_eps))
        act = self.w_out @ h1 + self.b_out
        out = np.clip(act, np.float32(-1.0), np.float32(1.0)).astype(np.float32)
        if not np.isfinite(out).all():
            raise SafetyAbortError("PureNumpyMultiScrewActor produced non-finite action")
        return out


def resolve_multi_screw_bundle_dir(
    bundle_root: Path | str,
    *,
    hand_side: str,
    obs_modality: str,
    require_hardware_calibrated: bool = False,
) -> Path:
    """Resolve and strictly validate a bundle path (direct cell dir, dual-hand modality dir, or 2x2 matrix root)."""
    if hand_side not in VALID_HAND_SIDES:
        raise BundleMismatchError(f"Invalid hand_side={hand_side!r}; expected {VALID_HAND_SIDES}")
    if obs_modality not in VALID_OBS_MODALITIES:
        raise BundleMismatchError(f"Invalid obs_modality={obs_modality!r}; expected {VALID_OBS_MODALITIES}")

    root = Path(bundle_root)
    target = root
    if (root / "matrix_2x2_manifest.json").is_file():
        mod_dir = root / obs_modality
        if not (mod_dir / "dual_hand_manifest.json").is_file():
            raise BundleMismatchError(f"Modality {obs_modality!r} missing dual_hand_manifest.json in {root}")
        manifest = validate_dual_hand_bundle(mod_dir, require_both_ready=False, expected_screw_direction="cw_tighten")
        entry = manifest["sides"][hand_side]
        if entry["status"] != "ready":
            raise BundleMismatchError(
                f"2x2 bundle cell ({obs_modality}, {hand_side}) is status={entry['status']!r} (not ready)."
            )
        target = mod_dir / entry["subdir"]
    elif (root / "dual_hand_manifest.json").is_file():
        manifest = validate_dual_hand_bundle(root, require_both_ready=False, expected_screw_direction="cw_tighten")
        entry = manifest["sides"][hand_side]
        if entry["status"] != "ready":
            raise BundleMismatchError(f"Dual-hand bundle side {hand_side!r} is status={entry['status']!r}.")
        target = root / entry["subdir"]

    cfg_path = target / "deploy_config.json"
    npz_path = target / "actor_policy_weights.npz"
    exp_path = target / "export_manifest.json"
    if not cfg_path.is_file() or not npz_path.is_file() or not exp_path.is_file():
        raise BundleMismatchError(
            f"Incomplete bundle at {target}: requires deploy_config.json, actor_policy_weights.npz, "
            f"AND export_manifest.json!"
        )

    cfg = json.loads(cfg_path.read_text())
    exp = json.loads(exp_path.read_text())

    if cfg.get("hand_model") != A3_HAND_MODEL_V12:
        raise BundleMismatchError(
            f"Bundle hand_model={cfg.get('hand_model')!r} rejected! Only official {A3_HAND_MODEL_V12!r} is allowed."
        )
    if cfg.get("sdk_version") != A3_SDK_VERSION:
        raise BundleMismatchError(
            f"Bundle sdk_version={cfg.get('sdk_version')!r} rejected! Requires SDK {A3_SDK_VERSION!r}."
        )
    if cfg.get("hand_side") != hand_side:
        raise BundleMismatchError(
            f"Hand side mismatch: controller requested hand_side={hand_side!r}, bundle declares {cfg.get('hand_side')!r}!"
        )
    if cfg.get("obs_modality") != obs_modality:
        raise BundleMismatchError(
            f"Obs modality mismatch: controller requested obs_modality={obs_modality!r}, "
            f"bundle declares {cfg.get('obs_modality')!r}!"
        )
    expected_dim = policy_obs_dim_for_modality(obs_modality)
    raw_pdim = cfg.get("policy_obs_dim", -1)
    if isinstance(raw_pdim, bool) or int(raw_pdim) != expected_dim:
        raise BundleMismatchError(
            f"policy_obs_dim mismatch for {obs_modality}: expected {expected_dim}, got {raw_pdim!r}"
        )

    # P1-1: Validate export_manifest.json integrity (strict non-bool 0.0 leakage & finite < 1e-6 parity!)
    if exp.get("hand_model") != A3_HAND_MODEL_V12 or exp.get("hand_side") != hand_side or exp.get("obs_modality") != obs_modality:
        raise BundleMismatchError(
            f"export_manifest.json metadata mismatch against requested ({A3_HAND_MODEL_V12}, {hand_side}, {obs_modality})"
        )
    exp_pdim = exp.get("policy_obs_dim", -1)
    if isinstance(exp_pdim, bool) or int(exp_pdim) != expected_dim:
        raise BundleMismatchError(f"export_manifest.json policy_obs_dim={exp_pdim!r} != {expected_dim}")

    leak = exp.get("zero_priv_leakage_diff")
    if not _is_finite_non_bool_number(leak) or float(leak) != 0.0:
        raise BundleMismatchError(
            f"export_manifest.json zero_priv_leakage_diff={leak!r} failed strict == 0.0 non-bool check!"
        )
    parity = exp.get("numpy_vs_pytorch_max_err")
    if not _is_finite_non_bool_number(parity) or float(parity) < 0.0 or float(parity) >= 1e-6:
        raise BundleMismatchError(
            f"export_manifest.json numpy_vs_pytorch_max_err={parity!r} failed strict finite < 1e-6 non-bool check!"
        )

    # Canonical SDK 2.0.0 dual-modality contract check (rejects setTouchIqFeed/0x212, schema mismatch, calibration gate)
    mod_meta = cfg.get("modality_metadata")
    if not isinstance(mod_meta, dict):
        raise BundleMismatchError("deploy_config.json missing canonical 'modality_metadata' block")
    try:
        tactile_contract_check(
            mod_meta,
            expected_modality=obs_modality,
            actor_obs_dim=expected_dim,
            expected_hand_side=hand_side,
            require_hardware_calibrated=require_hardware_calibrated,
        )
    except TactileContractError as exc:
        raise BundleMismatchError(f"Tactile contract validation failed: {exc}") from exc

    return target


def adapt_single_screw_bundle(
    single_bundle_dir: Path | str,
    out_dir: Path | str,
    *,
    hand_side: str | None = None,
    obs_modality: str | None = None,
    ring_little_curled_q8: Sequence[float] | np.ndarray | None = None,
    source_run: str | None = None,
) -> Path:
    """Adapt an already-certified `a32_knob_sim2real` v1.2 bundle into a validated `a32_multi_knob` v1.2 bundle.

    Copies `actor_policy_weights.npz` bit-for-bit untouched (zero retraining, zero weight mutation),
    enforces all `A3.2_v1.2` + `SDK 2.0.0` + `zero_priv_leakage_diff == 0.0` + `<1e-6` parity gates,
    preserves exact `a32_knob_sim2real` cadence bounds (`freq_span_hz=1.60`, `max_freq_hz=3.40`) and
    optionally tucks passive ring/little joints `q[12:20]` for 4x5 neighbor clearance.
    """
    src = Path(single_bundle_dir)
    dst = Path(out_dir)
    # P1-1: Refuse in-place adaptation so source bundle files are NEVER clobbered or mutated!
    if src.resolve() == dst.resolve():
        raise BundleMismatchError(
            f"Refusing in-place bundle adaptation (src == dst == {src.resolve()}): pass a distinct output directory."
        )

    cfg_path = src / "deploy_config.json"
    npz_path = src / "actor_policy_weights.npz"
    exp_path = src / "export_manifest.json"
    if not cfg_path.is_file() or not npz_path.is_file() or not exp_path.is_file():
        raise BundleMismatchError(
            f"Incomplete single-screw bundle at {src}: requires deploy_config.json, actor_policy_weights.npz, export_manifest.json"
        )

    scfg = json.loads(cfg_path.read_text())
    sexp = json.loads(exp_path.read_text())

    if scfg.get("hand_model") != A3_HAND_MODEL_V12:
        raise BundleMismatchError(f"Single-screw bundle hand_model={scfg.get('hand_model')!r} != {A3_HAND_MODEL_V12!r}")
    if scfg.get("sdk_version") != A3_SDK_VERSION:
        raise BundleMismatchError(f"Single-screw bundle sdk_version={scfg.get('sdk_version')!r} != {A3_SDK_VERSION!r}")
    if scfg.get("screw_direction", "cw_tighten") != "cw_tighten":
        raise BundleMismatchError(f"Single-screw bundle screw_direction={scfg.get('screw_direction')!r} != 'cw_tighten'")

    resolved_side = str(scfg.get("hand_side", ""))
    if resolved_side not in VALID_HAND_SIDES:
        raise BundleMismatchError(f"Invalid hand_side={resolved_side!r} in single-screw deploy_config.json")
    if hand_side is not None and hand_side != resolved_side:
        raise BundleMismatchError(f"Hand side mismatch: requested {hand_side!r}, bundle has {resolved_side!r}")

    # P1-1: Read BOTH `modality` and `obs_modality` cleanly from source config & export manifest; fail closed on conflict/unknown!
    declared_mods: list[tuple[str, Any]] = []
    for src_lbl, src_dict in (("deploy_config", scfg), ("export_manifest", sexp)):
        for key in ("modality", "obs_modality"):
            if key in src_dict and src_dict[key] is not None:
                val = src_dict[key]
                if not isinstance(val, str) or val not in VALID_OBS_MODALITIES:
                    raise BundleMismatchError(
                        f"Invalid {src_lbl}[{key!r}]={val!r}; expected one of {VALID_OBS_MODALITIES}"
                    )
                declared_mods.append((f"{src_lbl}.{key}", val))
    unique_mods = {v for _, v in declared_mods}
    if len(unique_mods) > 1:
        raise BundleMismatchError(f"Conflicting modality declarations in source bundle: {declared_mods}")

    exp_pdim = sexp.get("policy_obs_dim", -1)
    if isinstance(exp_pdim, bool) or not isinstance(exp_pdim, int):
        raise BundleMismatchError(f"Invalid export_manifest policy_obs_dim={exp_pdim!r}")

    if len(unique_mods) == 1:
        resolved_mod = next(iter(unique_mods))
    else:
        # Legacy pre-dual-modality pure-proprioception single-screw bundle (only allowed when policy_obs_dim == 197)
        if exp_pdim != PROPRIO_OBS_DIM:
            raise BundleMismatchError(
                f"Source bundle omits modality/obs_modality with non-proprio policy_obs_dim={exp_pdim}"
            )
        resolved_mod = MODALITY_NO_TACTILE

    if obs_modality is not None and obs_modality != resolved_mod:
        raise BundleMismatchError(f"Obs modality mismatch: requested {obs_modality!r}, bundle has {resolved_mod!r}")

    expected_pdim = policy_obs_dim_for_modality(resolved_mod)
    if exp_pdim != expected_pdim:
        raise BundleMismatchError(f"Single-screw policy_obs_dim={exp_pdim!r} != expected {expected_pdim}")

    # P1-1: Strict `isinstance(..., bool)` validation for `calibrated_for_hardware` (never `bool("false") -> True`!)
    if "calibrated_for_hardware" in scfg:
        raw_cal = scfg["calibrated_for_hardware"]
        if not isinstance(raw_cal, bool):
            raise BundleMismatchError(
                f"calibrated_for_hardware must be a strict bool, got {type(raw_cal).__name__}: {raw_cal!r}"
            )
        cal_hw = raw_cal
    else:
        if resolved_mod == MODALITY_WITH_TACTILE:
            raise BundleMismatchError("with_tactile source bundle missing required boolean 'calibrated_for_hardware'")
        cal_hw = False

    # P1-1: Validate source `scfg` directly through `tactile_contract_check` so poisoned fields
    # (`uses_iq_feed_0x212=true`, `setTouchIqFeed`, `priv_obs`, bad tactile dims/schema) are NEVER laundered!
    _dual_mod_keys = (
        "modality",
        "tactile_schema_version",
        "tactile_feature_dim",
        "touch_slot_count",
        "touch_protocol",
        "total_actor_obs_dim",
        "proprio_obs_dim",
    )
    has_dual_mod_meta = any(k in scfg for k in _dual_mod_keys)
    if has_dual_mod_meta or resolved_mod == MODALITY_WITH_TACTILE:
        source_check_meta = scfg
    else:
        # Legacy pre-dual-modality no_tactile config: fill missing boilerplate defaults, then overlay ALL keys from scfg
        # so any forbidden/poisoned key in scfg STILL fails tactile_contract_check!
        source_check_meta = {
            **build_modality_metadata(
                MODALITY_NO_TACTILE,
                proprio_obs_dim=PROPRIO_OBS_DIM,
                hand_side=resolved_side,
                calibrated_for_hardware=cal_hw,
            ),
            **scfg,
        }
    try:
        tactile_contract_check(
            source_check_meta,
            expected_modality=resolved_mod,
            actor_obs_dim=expected_pdim,
            expected_hand_side=resolved_side,
            require_hardware_calibrated=False,
        )
    except TactileContractError as exc:
        raise BundleMismatchError(f"Source single-screw bundle failed tactile_contract_check: {exc}") from exc

    leak = sexp.get("zero_priv_leakage_diff")
    if not _is_finite_non_bool_number(leak) or float(leak) != 0.0:
        raise BundleMismatchError(f"Single-screw zero_priv_leakage_diff={leak!r} failed strict == 0.0 check")
    parity = sexp.get("numpy_vs_pytorch_max_err")
    if not _is_finite_non_bool_number(parity) or float(parity) < 0.0 or float(parity) >= 1e-6:
        raise BundleMismatchError(f"Single-screw numpy_vs_pytorch_max_err={parity!r} failed strict < 1e-6 check")

    # Validate weight integrity before copying
    actor = PureNumpyMultiScrewActor(npz_path)
    if actor.policy_obs_dim != expected_pdim:
        raise BundleMismatchError(f"Weights policy_obs_dim={actor.policy_obs_dim} != expected {expected_pdim}")

    start_q20 = np.asarray(scfg["start_qpos_rad"], dtype=np.float64).reshape(20).copy()
    nom_q20 = np.asarray(scfg["nominal_qpos_rad"], dtype=np.float64).reshape(20).copy()
    urdf_lo20 = np.asarray(scfg["urdf_lower_20"], dtype=np.float64).reshape(20)
    urdf_hi20 = np.asarray(scfg["urdf_upper_20"], dtype=np.float64).reshape(20)
    if ring_little_curled_q8 is not None:
        rl8 = np.asarray(ring_little_curled_q8, dtype=np.float64).reshape(8)
        if not np.isfinite(rl8).all():
            raise BundleMismatchError("Non-finite ring_little_curled_q8")
        start_q20[12:] = rl8
        nom_q20[12:] = rl8
    start_q20 = clamp_rad_for_sdk2(start_q20, urdf_lo20=urdf_lo20, urdf_hi20=urdf_hi20)
    nom_q20 = clamp_rad_for_sdk2(nom_q20, urdf_lo20=urdf_lo20, urdf_hi20=urdf_hi20)

    mod_meta = build_modality_metadata(
        resolved_mod,
        proprio_obs_dim=PROPRIO_OBS_DIM,
        hand_side=resolved_side,
        touch_mode=scfg.get("touch_mode") if resolved_mod == MODALITY_WITH_TACTILE else None,
        calibrated_for_hardware=cal_hw,
    )
    tactile_contract_check(
        mod_meta,
        expected_modality=resolved_mod,
        actor_obs_dim=expected_pdim,
        expected_hand_side=resolved_side,
        require_hardware_calibrated=False,
    )

    dst.mkdir(parents=True, exist_ok=True)
    dst_npz = dst / "actor_policy_weights.npz"
    shutil.copy2(npz_path, dst_npz)
    src_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    dst_sha = hashlib.sha256(dst_npz.read_bytes()).hexdigest()
    if src_sha != dst_sha:
        raise RuntimeError("Copied actor_policy_weights.npz SHA-256 mismatch!")

    adapted_cfg: dict[str, Any] = {
        "schema_version": 2,
        "task": "a32_v12_sequential_multi_screw",
        "hand_model": A3_HAND_MODEL_V12,
        "hand_side": resolved_side,
        "obs_modality": resolved_mod,
        "sdk_version": A3_SDK_VERSION,
        "sdk_interface_release": str(scfg.get("sdk_interface_release", A3_SDK_INTERFACE_RELEASE)),
        "screw_direction": "cw_tighten",
        "control_hz": float(scfg.get("control_hz", 50.0)),
        "fixed_wrist_during_tightening": True,
        "policy_obs_dim": expected_pdim,
        "critic_obs_dim": expected_pdim + PRIV_OBS_DIM,
        "act_dim": ACT_DIM,
        "modality_metadata": mod_meta,
        "base_freq_hz": float(BASE_FREQ_HZ),
        "freq_span_hz": 1.60,
        "min_freq_hz": float(MIN_FREQ_HZ),
        "max_freq_hz": 3.40,
        "push_history_on_tick0": False,
        "start_qpos_rad": start_q20.tolist(),
        "nominal_qpos_rad": nom_q20.tolist(),
        "gait_knots_12": list(scfg["gait_knots_12"]),
        "gait_phase_offsets": list(scfg.get("gait_phase_offsets", [0.0, 1.0 / 3.0, 2.0 / 3.0])),
        "urdf_lower_20": urdf_lo20.tolist(),
        "urdf_upper_20": urdf_hi20.tolist(),
        "policy_lower_12": list(scfg["policy_lower_12"]),
        "policy_upper_12": list(scfg["policy_upper_12"]),
        "adapted_from_single_screw_bundle": str(src),
    }
    if resolved_mod == MODALITY_WITH_TACTILE:
        raw_src_scale = scfg.get("tactile_sim_force_full_scale_n", 6.0)
        if not _is_finite_non_bool_number(raw_src_scale) or float(raw_src_scale) <= 0.0:
            raise BundleMismatchError(
                f"Invalid single-screw tactile_sim_force_full_scale_n={raw_src_scale!r}; expected finite float > 0"
            )
        adapted_cfg["tactile_sim_force_full_scale_n"] = float(raw_src_scale)
        adapted_cfg["tactile_source_task"] = "single_screw"
        adapted_cfg["tactile_centroid_axes"] = "local_xy"
    if "hand_position_in_knob_frame_m" in scfg:
        adapted_cfg["hand_position_in_knob_frame_m"] = list(scfg["hand_position_in_knob_frame_m"])
    if "hand_quaternion_wxyz" in scfg:
        adapted_cfg["hand_quaternion_wxyz"] = list(scfg["hand_quaternion_wxyz"])
    if resolved_side == "right":
        adapted_cfg["right_hand_linkage_note"] = str(
            scfg.get("right_hand_linkage_note", RIGHT_HAND_SDK2_LINKAGE_NOTE)
        )
    (dst / "deploy_config.json").write_text(json.dumps(adapted_cfg, indent=2) + "\n")

    adapted_exp: dict[str, Any] = {
        "npz_path": str(dst_npz),
        "npz_bytes": int(dst_npz.stat().st_size),
        "npz_sha256": dst_sha,
        "hand_model": A3_HAND_MODEL_V12,
        "hand_side": resolved_side,
        "obs_modality": resolved_mod,
        "policy_obs_dim": expected_pdim,
        "critic_obs_dim": expected_pdim + PRIV_OBS_DIM,
        "act_dim": ACT_DIM,
        "zero_priv_leakage_diff": float(leak),
        "numpy_vs_pytorch_max_err": float(parity),
        "adapted_from_single_screw_bundle": str(src),
        "source_run": source_run or str(src),
    }
    (dst / "export_manifest.json").write_text(json.dumps(adapted_exp, indent=2) + "\n")

    # Self-verify against strict multi-screw bundle validator
    return resolve_multi_screw_bundle_dir(
        dst,
        hand_side=resolved_side,
        obs_modality=resolved_mod,
        require_hardware_calibrated=False,
    )


# ==============================================================================
# Arm-Wrist Positioning / Indexing Handoff Interface (Dry-Run + Real-HW Hook)
# ==============================================================================


class ArmHandoffInterface:
    """Abstract bounded Cartesian arm-flange positioning contract (strictly separated from nu=20 hand policy)."""

    def current_xyz_m(self) -> np.ndarray:
        raise NotImplementedError

    def is_locked(self) -> bool:
        raise NotImplementedError

    def lock_for_tightening(self) -> None:
        raise NotImplementedError

    def move_to_waypoint(
        self,
        waypoint: ScrewBoardWaypoint,
        *,
        hand_verified_open: bool,
        confirm_hook: Callable[[ScrewBoardWaypoint], bool] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError


class DryRunSimulatedArm(ArmHandoffInterface):
    """Simulated bounded quintic arm backend verifying non-teleporting speed limits and hand-open interlock."""

    def __init__(self, initial_xyz_m: np.ndarray | None = None, *, dt: float = CONTROL_DT):
        if isinstance(dt, (bool, np.bool_)) or not math.isfinite(float(dt)) or float(dt) <= 0.0:
            raise ValueError(f"Invalid dt={dt!r}")
        p0 = np.array([0.0, 0.0, 0.045], dtype=np.float64) if initial_xyz_m is None else np.asarray(initial_xyz_m, dtype=np.float64).reshape(3).copy()
        if not np.isfinite(p0).all():
            raise ValueError(f"Non-finite initial_xyz_m={p0!r}")
        self._xyz = p0
        self._dt = float(dt)
        self._locked = False
        self.transit_history: list[dict[str, Any]] = []

    def current_xyz_m(self) -> np.ndarray:
        return self._xyz.copy()

    def is_locked(self) -> bool:
        return bool(self._locked)

    def lock_for_tightening(self) -> None:
        self._locked = True

    def move_to_waypoint(
        self,
        waypoint: ScrewBoardWaypoint,
        *,
        hand_verified_open: bool,
        confirm_hook: Callable[[ScrewBoardWaypoint], bool] | None = None,
    ) -> dict[str, Any]:
        if not hand_verified_open:
            raise SafetyAbortError("ARM INTERLOCK: refused arm transit because hand is NOT verified in safe_release open pose!")
        if confirm_hook is not None and not bool(confirm_hook(waypoint)):
            raise SafetyAbortError(f"ARM CONFIRM HOOK REJECTED move to screw #{waypoint.screw_index} ({waypoint.col}, {waypoint.row})")

        self._locked = False
        traj = plan_bounded_quintic_transit(self._xyz, waypoint, dt=self._dt)
        if not np.isfinite(traj).all():
            raise SafetyAbortError("ARM INTERLOCK: non-finite quintic transit trajectory")

        prev = self._xyz.copy()
        max_xy_v = 0.0
        max_z_v = 0.0
        for pt in traj:
            dp = pt - prev
            v_xy = math.hypot(float(dp[0]), float(dp[1])) / self._dt
            v_z = abs(float(dp[2])) / self._dt
            if not (math.isfinite(v_xy) and math.isfinite(v_z)):
                raise SafetyAbortError("ARM INTERLOCK: non-finite transit velocity")
            max_xy_v = max(max_xy_v, v_xy)
            max_z_v = max(max_z_v, v_z)
            prev = pt

        if (
            not math.isfinite(waypoint.max_xy_speed_m_s)
            or not math.isfinite(waypoint.max_z_speed_m_s)
            or max_xy_v > waypoint.max_xy_speed_m_s * 1.05
            or max_z_v > waypoint.max_z_speed_m_s * 1.05
        ):
            raise SafetyAbortError(
                f"ARM SPEED VIOLATION: max_xy={max_xy_v:.3f} (cap {waypoint.max_xy_speed_m_s}), "
                f"max_z={max_z_v:.3f} (cap {waypoint.max_z_speed_m_s})"
            )
        self._xyz = traj[-1].copy()
        self._locked = True
        rec = {
            "screw_index": int(waypoint.screw_index),
            "cell": [int(waypoint.col), int(waypoint.row)],
            "target_xy_m": [round(waypoint.xy_m[0], 5), round(waypoint.xy_m[1], 5)],
            "steps": int(len(traj)),
            "duration_s": round(len(traj) * self._dt, 3),
            "peak_xy_speed_m_s": round(max_xy_v, 4),
            "peak_z_speed_m_s": round(max_z_v, 4),
            "arm_locked_after": True,
        }
        self.transit_history.append(rec)
        return rec


# ==============================================================================
# Real-Robot Sequential Multi-Screw Controller (SDK 2.0.0)
# ==============================================================================


class RealMultiScrewController:
    """50 Hz SDK 2.0.0 sequential multi-screw state machine with strict safety interlocks."""

    def __init__(
        self,
        bundle_root: Path | str,
        *,
        hand_side: str,
        obs_modality: str,
        waypoints: list[ScrewBoardWaypoint] | None = None,
        arm: ArmHandoffInterface | None = None,
        hardware_confirm_hook: Callable[[ScrewBoardWaypoint], bool] | None = None,
        dry_run: bool = False,
        acknowledge_right_hand_linkage: bool = False,
        allow_uncalibrated_tactile: bool = False,
        tactile_config: TactileProxyConfig | None = None,
        dt: float = CONTROL_DT,
        slew_rate_rad_s: float = 4.8,
        safe_release_ramp_s: float = 0.40,
        max_screw_time_s: float = 18.0,
        stall_err_thresh_rad: float = CONTINUOUS_HARD_STALL_ERR_THRESH_RAD,
        stall_hold_s: float = 0.70,
        torque_probe_interval_s: float = 0.0,
        torque_probe_err_thresh_rad: float = TORQUE_PROBE_STALL_ERR_THRESH_RAD,
        max_motor_current_a: float = 1.80,
        runaway_err_rad: float = 0.65,
    ):
        self.dry_run = bool(dry_run)
        require_hw_cal = (not self.dry_run) and (obs_modality == MODALITY_WITH_TACTILE) and (not allow_uncalibrated_tactile)

        self.bundle_dir = resolve_multi_screw_bundle_dir(
            bundle_root,
            hand_side=hand_side,
            obs_modality=obs_modality,
            require_hardware_calibrated=require_hw_cal,
        )
        self.cfg = json.loads((self.bundle_dir / "deploy_config.json").read_text())
        self.hand_side = hand_side
        self.obs_modality = obs_modality
        self.hand_model = str(self.cfg["hand_model"])
        self.sdk_version = str(self.cfg["sdk_version"])
        self.hardware_linkage_note = (
            self.cfg.get("right_hand_linkage_note", RIGHT_HAND_SDK2_LINKAGE_NOTE)
            if self.hand_side == "right"
            else ""
        )

        # P1-6 & P2-2: Strictly block silent mock arm, missing confirm hook, or unacknowledged right-hand linkage in LIVE mode!
        if not self.dry_run:
            if arm is None:
                raise SafetyAbortError(
                    "Live mode (dry_run=False) requires an explicit real ArmHandoffInterface; "
                    "pass dry_run=True to use DryRunSimulatedArm."
                )
            if isinstance(arm, DryRunSimulatedArm):
                raise SafetyAbortError(
                    "Refusing DryRunSimulatedArm when dry_run=False! Pass a real hardware arm driver or set dry_run=True."
                )
            if hardware_confirm_hook is None:
                raise SafetyAbortError(
                    "Live mode (dry_run=False) requires an explicit hardware_confirm_hook(waypoint) -> bool safety gate."
                )
            if self.hand_side == "right" and not acknowledge_right_hand_linkage:
                raise BundleMismatchError(
                    f"Right-hand live deployment requires acknowledge_right_hand_linkage=True. {self.hardware_linkage_note}"
                )
            self.arm = arm
        else:
            self.arm = arm if arm is not None else DryRunSimulatedArm(dt=dt)

        self.actor = PureNumpyMultiScrewActor(self.bundle_dir / "actor_policy_weights.npz")
        if self.actor.policy_obs_dim != policy_obs_dim_for_modality(obs_modality):
            raise BundleMismatchError(
                f"Actor weights dim {self.actor.policy_obs_dim} != expected {policy_obs_dim_for_modality(obs_modality)}"
            )

        self.knots12 = np.asarray(self.cfg["gait_knots_12"], dtype=np.float64)
        self.phase_offsets = tuple(float(v) for v in self.cfg.get("gait_phase_offsets", (0.0, 1.0 / 3.0, 2.0 / 3.0)))
        try:
            self.base_freq_hz, self.freq_span_hz, self.min_freq_hz, self.max_freq_hz = validate_cadence_params(
                base_freq_hz=self.cfg.get("base_freq_hz", BASE_FREQ_HZ),
                freq_span_hz=self.cfg.get("freq_span_hz", FREQ_SPAN_HZ),
                min_freq_hz=self.cfg.get("min_freq_hz", MIN_FREQ_HZ),
                max_freq_hz=self.cfg.get("max_freq_hz", MAX_FREQ_HZ),
            )
        except ValueError as exc:
            raise BundleMismatchError(f"Invalid cadence parameters in deploy_config.json: {exc}") from exc
        raw_push_t0 = self.cfg.get("push_history_on_tick0", True)
        if not isinstance(raw_push_t0, bool):
            raise BundleMismatchError(f"push_history_on_tick0 must be bool, got {raw_push_t0!r}")
        self.push_history_on_tick0 = raw_push_t0
        self.q_start20 = np.asarray(self.cfg["start_qpos_rad"], dtype=np.float64)
        self.q_rl_curled8 = self.q_start20[12:].copy()
        self.urdf_lo20 = np.asarray(self.cfg["urdf_lower_20"], dtype=np.float64)
        self.urdf_hi20 = np.asarray(self.cfg["urdf_upper_20"], dtype=np.float64)
        self.lower12 = np.asarray(self.cfg["policy_lower_12"], dtype=np.float64)
        self.upper12 = np.asarray(self.cfg["policy_upper_12"], dtype=np.float64)

        self.waypoints = list(waypoints) if waypoints is not None else build_board_waypoints(DEFAULT_4_SCREW_CELLS)
        if not self.waypoints:
            raise ValueError("waypoints must be non-empty")
        self.hardware_confirm_hook = hardware_confirm_hook

        self.dt = float(dt)
        self.slew_rate = float(slew_rate_rad_s)
        self.safe_release_steps = max(2, int(round(max(0.1, safe_release_ramp_s) / self.dt)))
        self.max_release_steps = max(self.safe_release_steps + 25, 3 * self.safe_release_steps)
        self.max_screw_steps = max(10, int(round(max(1.0, max_screw_time_s) / self.dt)))
        self.max_motor_current_a = float(max_motor_current_a)
        self.runaway_err_rad = float(runaway_err_rad)

        self.torque_probe_interval_steps = (
            int(round(float(torque_probe_interval_s) / self.dt)) if float(torque_probe_interval_s) > 0.0 else 0
        )
        self.torque_probe_err_thresh_rad = float(torque_probe_err_thresh_rad)

        self.obs_hist = MultiScrewObsHistory(self.lower12, self.upper12, obs_modality=self.obs_modality)
        self.stall_detector = ProprioceptiveStallDetector(
            dt=self.dt,
            err_thresh_rad=stall_err_thresh_rad,
            hold_s=stall_hold_s,
        )
        self.probe_stall_detector = ProprioceptiveStallDetector(
            dt=self.dt,
            err_thresh_rad=self.torque_probe_err_thresh_rad,
            qd_stall_max_rad_s=0.25,
            cmd_motion_min_rad_s=0.0,
            min_dwell_s=0.50,
            hold_s=0.20,
            ema_alpha=0.25,
        )
        raw_tactile_scale = self.cfg.get("tactile_sim_force_full_scale_n", TACTILE_FORCE_SCALE_N)
        if not _is_finite_non_bool_number(raw_tactile_scale) or float(raw_tactile_scale) <= 0.0:
            raise BundleMismatchError(
                f"Invalid tactile_sim_force_full_scale_n={raw_tactile_scale!r}; expected finite float > 0"
            )
        self.tactile_cfg = (
            tactile_config
            if tactile_config is not None
            else TactileProxyConfig(force_full_scale=float(raw_tactile_scale))
        )
        self.zero_touch_baseline_6 = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
        self._prev_touch_force: np.ndarray | None = None
        self._prev_touch_valid: np.ndarray | None = None
        self.reset(self.q_start20)

    def _clamp_target20(self, q_des: np.ndarray) -> np.ndarray:
        return clamp_rad_for_sdk2(q_des, urdf_lo20=self.urdf_lo20, urdf_hi20=self.urdf_hi20)

    def zero_touch(self, normalized_baseline_6: np.ndarray | Sequence[float]) -> np.ndarray:
        """Record post-full-scale normalized 3.0 s max baseline (host-side `zeroTouch()`)."""
        arr = np.asarray(normalized_baseline_6, dtype=np.float64).reshape(TOUCH_SLOT_COUNT)
        self.zero_touch_baseline_6 = np.where(np.isfinite(arr), np.maximum(0.0, arr), 0.0)
        return self.zero_touch_baseline_6.copy()

    def trigger_estop(self, reason: str = "manual_estop") -> None:
        # P1-2: Latch E-stop and preserve the FIRST root-cause reason!
        if not self.estop_latched:
            self.estop_reason = str(reason)
        self.estop_latched = True
        self.state = SequentialState.ESTOP_ABORT

    def reset(self, q20_current_rad: np.ndarray | None = None) -> None:
        q0 = self.q_start20.copy() if q20_current_rad is None else np.asarray(q20_current_rad, dtype=np.float64).reshape(20).copy()
        if not np.isfinite(q0).all():
            raise SafetyAbortError("Non-finite initial q20_current_rad")
        self.state = SequentialState.IDLE
        self.estop_latched = False
        self.estop_reason = ""
        self.current_screw_idx = 0
        self.q_cmd20 = self._clamp_target20(q0)
        self._q_prev_meas = q0.copy()
        self._qd_filt = np.zeros(20, dtype=np.float64)
        self.prev_act13 = np.zeros(ACT_DIM, dtype=np.float64)
        self.res12 = np.zeros(12, dtype=np.float64)
        self.phi = 0.0
        self.freq_hz = self.base_freq_hz
        self.screw_step = 0
        self.probe_step = 0
        self.release_step = 0
        self._release_start_q = self.q_cmd20.copy()
        self.completed_screws: list[dict[str, Any]] = []
        self._prev_touch_force = None
        self._prev_touch_valid = None
        self.obs_hist.reset(q0[:12], self.q_cmd20[:12])
        self.stall_detector.reset()
        self.probe_stall_detector.reset()

    def _begin_screw_phase(self, q_meas20: np.ndarray) -> None:
        self.state = SequentialState.SCREWING
        self.prev_act13.fill(0.0)
        self.res12.fill(0.0)
        self.phi = 0.0
        self.freq_hz = self.base_freq_hz
        self.screw_step = 0
        self.probe_step = 0
        self._prev_touch_force = None
        self._prev_touch_valid = None
        self.obs_hist.reset(q_meas20[:12], self.q_cmd20[:12])
        self.stall_detector.reset()
        self.probe_stall_detector.reset()

    def _hand_is_verified_open(self, q_meas20: np.ndarray, tol_rad: float = 0.08) -> bool:
        return bool(float(np.max(np.abs(q_meas20 - self.q_start20))) <= tol_rad)

    def _decode_tactile_input(
        self,
        *,
        touch_slots: Sequence[TouchSlotReading | dict[str, Any]] | None = None,
        tactile_frame: TactileFrame | None = None,
        touch_raw_6: np.ndarray | Sequence[float] | None = None,
    ) -> TactileFrame | None:
        if self.obs_modality == MODALITY_NO_TACTILE:
            if touch_slots is not None or tactile_frame is not None or touch_raw_6 is not None:
                raise SafetyAbortError("Zero-leakage violation: tactile input provided to a 'no_tactile' controller!")
            return None

        if tactile_frame is not None:
            self._prev_touch_force = tactile_frame.force_norm.astype(np.float64)
            self._prev_touch_valid = tactile_frame.valid_mask.astype(np.float64)
            return tactile_frame

        if touch_slots is not None:
            frame = decode_sdk2_touch_slots(
                touch_slots,
                config=self.tactile_cfg,
                zero_baseline=self.zero_touch_baseline_6,
                prev_force_norm=self._prev_touch_force,
                prev_valid_mask=self._prev_touch_valid,
                calibrated_for_hardware=not self.dry_run,
            )
            self._prev_touch_force = frame.force_norm.astype(np.float64)
            self._prev_touch_valid = frame.valid_mask.astype(np.float64)
            return frame

        if touch_raw_6 is not None:
            arr = np.asarray(touch_raw_6, dtype=np.float64).reshape(TOUCH_SLOT_COUNT)
            slots = [
                TouchSlotReading(
                    rows=1,
                    cols=1,
                    mode=TOUCH_MODE_FORCE,
                    valid=bool(np.isfinite(arr[i])),
                    vals=[float(arr[i])] if np.isfinite(arr[i]) else [float("nan")],
                    slot_index=i,
                )
                for i in range(TOUCH_SLOT_COUNT)
            ]
            frame = decode_sdk2_touch_slots(
                slots,
                config=self.tactile_cfg,
                zero_baseline=self.zero_touch_baseline_6,
                prev_force_norm=self._prev_touch_force,
                prev_valid_mask=self._prev_touch_valid,
                calibrated_for_hardware=not self.dry_run,
            )
            self._prev_touch_force = frame.force_norm.astype(np.float64)
            self._prev_touch_valid = frame.valid_mask.astype(np.float64)
            return frame

        raise SafetyAbortError("with_tactile controller requires touch_slots, tactile_frame, or touch_raw_6!")

    def _safe_estop_response(self) -> tuple[np.ndarray, dict[str, Any]]:
        dq_max = self.slew_rate * self.dt
        q_safe = self._clamp_target20(self.q_start20)
        self.q_cmd20 = self._clamp_target20(self.q_cmd20 + np.clip(q_safe - self.q_cmd20, -dq_max, dq_max))
        return self.q_cmd20.copy(), {
            "state": self.state.value,
            "estop_latched": bool(self.estop_latched),
            "estop_reason": self.estop_reason,
            "hand_side": self.hand_side,
            "obs_modality": self.obs_modality,
            "sdk_version": self.sdk_version,
            "screw_index": int(self.current_screw_idx),
        }

    def step_sdk2_deg(
        self,
        q20_meas_deg: np.ndarray,
        qd20_meas_deg_s: np.ndarray | None = None,
        *,
        touch_slots: Sequence[TouchSlotReading | dict[str, Any]] | None = None,
        tactile_frame: TactileFrame | None = None,
        touch_raw_6: np.ndarray | Sequence[float] | None = None,
        motor_currents_a_20: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Execute one 50 Hz real-hardware tick in native SDK 2.0.0 degree units (`setJointAnglesDeg` ready)."""
        # P1-2: Catch non-finite SDK 2.0.0 degree inputs and LATCH E-stop immediately!
        try:
            q_rad = sdk2_deg_to_rad(q20_meas_deg)
            qd_rad = None if qd20_meas_deg_s is None else sdk2_deg_to_rad(qd20_meas_deg_s)
        except Exception as exc:
            self.trigger_estop(f"non_finite_sdk2_encoder_deg:{exc}")
            q_cmd_rad, tel = self._safe_estop_response()
            return rad_to_sdk2_deg(q_cmd_rad, strict=True), tel

        q_cmd_rad, tel = self.step_rad(
            q_rad,
            qd_rad,
            touch_slots=touch_slots,
            tactile_frame=tactile_frame,
            touch_raw_6=touch_raw_6,
            motor_currents_a_20=motor_currents_a_20,
        )
        q_cmd_deg = rad_to_sdk2_deg(q_cmd_rad, strict=True)
        return q_cmd_deg, tel

    def step_rad(
        self,
        q20_meas_rad: np.ndarray,
        qd20_meas_rad_s: np.ndarray | None = None,
        *,
        touch_slots: Sequence[TouchSlotReading | dict[str, Any]] | None = None,
        tactile_frame: TactileFrame | None = None,
        touch_raw_6: np.ndarray | Sequence[float] | None = None,
        motor_currents_a_20: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if self.estop_latched or self.state == SequentialState.ESTOP_ABORT:
            return self._safe_estop_response()

        q_meas = np.asarray(q20_meas_rad, dtype=np.float64).reshape(20)
        if not np.isfinite(q_meas).all():
            self.trigger_estop("non_finite_encoder_reading")
            return self._safe_estop_response()

        if qd20_meas_rad_s is None:
            qd_raw = (q_meas - self._q_prev_meas) / self.dt
            self._qd_filt = 0.55 * qd_raw + 0.45 * self._qd_filt
            qd_meas = self._qd_filt
        else:
            qd_meas = np.asarray(qd20_meas_rad_s, dtype=np.float64).reshape(20)
            if not np.isfinite(qd_meas).all():
                self.trigger_estop("non_finite_velocity_reading")
                return self._safe_estop_response()
        self._q_prev_meas = q_meas.copy()

        # Over-current & tracking-runaway hardware safety guard
        if motor_currents_a_20 is not None:
            curr = np.asarray(motor_currents_a_20, dtype=np.float64).reshape(20)
            if not np.isfinite(curr).all() or float(np.max(np.abs(curr))) > self.max_motor_current_a:
                self.trigger_estop(f"over_current_abort(max={float(np.max(np.abs(curr))):.2f}A)")
                return self._safe_estop_response()
        if self.state in (SequentialState.SCREWING, SequentialState.TORQUE_PROBE):
            max_track_err = float(np.max(np.abs(self.q_cmd20[:12] - q_meas[:12])))
            if max_track_err > self.runaway_err_rad:
                self.trigger_estop(f"tracking_runaway_abort(err={max_track_err:.3f}rad)")
                return self._safe_estop_response()

        if self.state == SequentialState.COMPLETE:
            self.q_cmd20 = self._clamp_target20(self.q_start20)
            return self.q_cmd20.copy(), {
                "state": self.state.value,
                "estop_latched": False,
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "sdk_version": self.sdk_version,
                "completed_screws": len(self.completed_screws),
            }

        # State IDLE -> ARM_APPROACH to screw 0 (requires hand verified open first!)
        if self.state == SequentialState.IDLE:
            if not self._hand_is_verified_open(q_meas):
                self._release_start_q = self.q_cmd20.copy()
                self.release_step = 0
                self.state = SequentialState.SAFE_RELEASE
                return self.q_cmd20.copy(), {"state": self.state.value, "note": "opening_before_approach"}
            wp0 = self.waypoints[self.current_screw_idx]
            try:
                self.state = SequentialState.ARM_APPROACH
                transit = self.arm.move_to_waypoint(
                    wp0,
                    hand_verified_open=True,
                    confirm_hook=self.hardware_confirm_hook,
                )
            except Exception as exc:
                self.trigger_estop(f"arm_approach_abort:{exc}")
                raise
            self._begin_screw_phase(q_meas)
            return self.q_cmd20.copy(), {
                "state": self.state.value,
                "screw_index": int(self.current_screw_idx),
                "arm_transit": transit,
                "arm_locked": self.arm.is_locked(),
            }

        # State SCREWING: arm strictly locked, run 50 Hz fixed-wrist RL policy!
        if self.state == SequentialState.SCREWING:
            if not self.arm.is_locked():
                self.trigger_estop("arm_unlocked_during_screwing")
                return self._safe_estop_response()

            t_frame = self._decode_tactile_input(
                touch_slots=touch_slots,
                tactile_frame=tactile_frame,
                touch_raw_6=touch_raw_6,
            )

            actor_obs = self.obs_hist.build(
                q_meas[:12],
                qd_meas[:12],
                self.q_cmd20[:12],
                self.prev_act13,
                self.phi,
                self.freq_hz,
                tactile_frame=t_frame,
                push_history=(True if self.push_history_on_tick0 else (self.screw_step > 0)),
            )
            act13 = self.actor(actor_obs).astype(np.float64)
            q_des, self.res12, self.phi, self.freq_hz = compute_residual_target_20(
                act13,
                knots12=self.knots12,
                q_start20=self.q_start20,
                q_rl_curled8=self.q_rl_curled8,
                lower12=self.lower12,
                upper12=self.upper12,
                res12_state=self.res12,
                phi=self.phi,
                step_idx=self.screw_step,
                dt=self.dt,
                blend_steps=BLEND_STEPS,
                base_freq_hz=self.base_freq_hz,
                freq_span_hz=self.freq_span_hz,
                min_freq_hz=self.min_freq_hz,
                max_freq_hz=self.max_freq_hz,
            )
            q_des = self._clamp_target20(q_des)
            dq_max = self.slew_rate * self.dt
            q_out = self._clamp_target20(self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max))

            stall = self.stall_detector.update(
                q_meas[:12],
                qd_meas[:12],
                self.q_cmd20[:12],
                touch_norm_6=t_frame.force_norm if t_frame is not None else None,
                touch_valid_6=t_frame.valid_mask if t_frame is not None else None,
            )
            self.prev_act13 = act13.copy()
            self.q_cmd20 = q_out.copy()
            self.screw_step += 1

            timed_out = self.screw_step >= self.max_screw_steps
            if stall["stall_detected"] or timed_out:
                reason = stall["trigger_reason"] if stall["stall_detected"] else "max_screw_time_timeout"
                self._complete_current_screw(reason, stall["err_ema_rad"])
            elif (
                self.torque_probe_interval_steps > 0
                and self.screw_step > BLEND_STEPS + 20
                and self.screw_step % self.torque_probe_interval_steps == 0
            ):
                self.state = SequentialState.TORQUE_PROBE
                self.probe_step = 0
                self.probe_stall_detector.reset()

            return q_out.copy(), {
                "state": self.state.value,
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "sdk_version": self.sdk_version,
                "screw_index": int(self.current_screw_idx),
                "screw_step": int(self.screw_step),
                "phi": round(self.phi, 4),
                "freq_hz": round(self.freq_hz, 3),
                "stall": stall,
            }

        # State TORQUE_PROBE: optional periodic 3-finger synchronous CW probe (<= 4.0 N, calibrated 0.0175 rad)
        if self.state == SequentialState.TORQUE_PROBE:
            if not self.arm.is_locked():
                self.trigger_estop("arm_unlocked_during_torque_probe")
                return self._safe_estop_response()
            sweep_steps = 25
            hold_steps = 20
            s_frac = min(1.0, (self.probe_step + 1) / float(sweep_steps))
            q_des = self._clamp_target20(
                compute_sync_cw_torque_probe_20(self.knots12, self.q_rl_curled8, s_frac, phase_offsets=self.phase_offsets)
            )
            dq_max = self.slew_rate * self.dt
            q_out = self._clamp_target20(self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max))
            p_stall = self.probe_stall_detector.update(q_meas[:12], qd_meas[:12], q_out[:12])
            self.q_cmd20 = q_out.copy()
            self.probe_step += 1

            if p_stall["stall_detected"]:
                self._complete_current_screw("torque_probe_stall", p_stall["err_ema_rad"])
            elif self.probe_step >= sweep_steps + hold_steps:
                # Screw yielded freely -> resume cyclic screwing!
                self.state = SequentialState.SCREWING
            return q_out.copy(), {
                "state": self.state.value,
                "screw_index": int(self.current_screw_idx),
                "probe_step": int(self.probe_step),
                "probe_stall": p_stall,
            }

        # State SAFE_RELEASE: smooth cosine open ramp back to wide safe pre-approach `q_start20`
        if self.state == SequentialState.SAFE_RELEASE:
            self.release_step += 1
            if self.release_step > self.max_release_steps:
                self.trigger_estop("safe_release_timeout_jammed")
                return self._safe_estop_response()

            alpha = 0.5 - 0.5 * math.cos(math.pi * min(1.0, self.release_step / float(self.safe_release_steps)))
            q_des = self._clamp_target20((1.0 - alpha) * self._release_start_q + alpha * self.q_start20)
            dq_max = self.slew_rate * self.dt
            self.q_cmd20 = self._clamp_target20(self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max))

            transit_rec = None
            if self.release_step >= self.safe_release_steps and self._hand_is_verified_open(q_meas):
                if len(self.completed_screws) == 0:
                    self.state = SequentialState.IDLE
                elif self.current_screw_idx + 1 >= len(self.waypoints):
                    self.state = SequentialState.COMPLETE
                else:
                    next_idx = self.current_screw_idx + 1
                    wp_next = self.waypoints[next_idx]
                    try:
                        self.state = SequentialState.ARM_INDEX_NEXT
                        transit_rec = self.arm.move_to_waypoint(
                            wp_next,
                            hand_verified_open=True,
                            confirm_hook=self.hardware_confirm_hook,
                        )
                    except Exception as exc:
                        self.trigger_estop(f"arm_index_abort:{exc}")
                        raise
                    self.current_screw_idx = next_idx
                    self._begin_screw_phase(q_meas)

            return self.q_cmd20.copy(), {
                "state": self.state.value,
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "screw_index": int(self.current_screw_idx),
                "release_step": int(self.release_step),
                "arm_transit": transit_rec,
            }

        self.trigger_estop(f"unhandled_state:{self.state}")
        return self._safe_estop_response()

    def _complete_current_screw(self, reason: str, err_ema_rad: float) -> None:
        self.completed_screws.append({
            "screw_index": int(self.current_screw_idx),
            "cell": [int(self.waypoints[self.current_screw_idx].col), int(self.waypoints[self.current_screw_idx].row)],
            "steps": int(self.screw_step),
            "duration_s": round(self.screw_step * self.dt, 3),
            "completion_reason": str(reason),
            "err_ema_rad": float(err_ema_rad),
        })
        self.state = SequentialState.SAFE_RELEASE
        self._release_start_q = self.q_cmd20.copy()
        self.release_step = 0


def run_dry_run_benchmark(
    bundle_root: Path | str,
    *,
    hand_side: str,
    obs_modality: str,
    n_screws: int = 4,
    stall_after_steps: int = 85,
) -> dict[str, Any]:
    """Run an end-to-end zero-hardware SDK 2.0.0 dry-run across `1..20` screws with simulated stall & arm transits."""
    if isinstance(n_screws, bool) or not (1 <= int(n_screws) <= len(ALL_20_SCREW_CELLS)):
        raise ValueError(f"n_screws must be an integer in 1..{len(ALL_20_SCREW_CELLS)}, got {n_screws!r}")
    n_sc = int(n_screws)
    cells = DEFAULT_4_SCREW_CELLS[:n_sc] if n_sc <= len(DEFAULT_4_SCREW_CELLS) else ALL_20_SCREW_CELLS[:n_sc]
    waypoints = build_board_waypoints(cells)
    arm = DryRunSimulatedArm()
    confirmed_indices: list[int] = []

    def _dry_confirm(wp: ScrewBoardWaypoint) -> bool:
        confirmed_indices.append(wp.screw_index)
        return True

    ctrl = RealMultiScrewController(
        bundle_root,
        hand_side=hand_side,
        obs_modality=obs_modality,
        waypoints=waypoints,
        arm=arm,
        hardware_confirm_hook=_dry_confirm,
        dry_run=True,
        stall_err_thresh_rad=0.14,
        stall_hold_s=0.30,
    )

    q_sim = ctrl.q_start20.copy()
    qd_sim = np.zeros(20, dtype=np.float64)
    latencies_ms: list[float] = []
    screw_ticks = 0
    total_ticks = 0
    max_total_ticks = max(2000, n_sc * 400)

    while ctrl.state != SequentialState.COMPLETE and total_ticks < max_total_ticks:
        q_meas_deg = rad_to_sdk2_deg(q_sim, strict=True)
        qd_meas_deg = np.rad2deg(qd_sim).astype(np.float32)

        touch_frame = None
        if obs_modality == MODALITY_WITH_TACTILE:
            load = 2.6 if (ctrl.state == SequentialState.SCREWING and screw_ticks >= stall_after_steps) else 1.4
            touch_frame = np.array([load, load * 0.9, load * 1.05, 0.0, np.nan, 0.0], dtype=np.float64)

        t0 = time.perf_counter()
        q_cmd_deg, tel = ctrl.step_sdk2_deg(q_meas_deg, qd_meas_deg, touch_raw_6=touch_frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if tel.get("state") == SequentialState.SCREWING.value or "screw_step" in tel:
            latencies_ms.append(dt_ms)

        q_cmd_rad = sdk2_deg_to_rad(q_cmd_deg)
        if ctrl.state == SequentialState.SCREWING:
            screw_ticks = int(tel.get("screw_step", screw_ticks + 1))
            if screw_ticks >= stall_after_steps:
                q_target_blocked = q_sim + 0.05 * (q_cmd_rad - q_sim)
                qd_sim = (q_target_blocked - q_sim) / ctrl.dt
                q_sim = q_target_blocked
                q_sim[:12] = np.clip(
                    q_cmd_rad[:12] - 0.22 * np.sign(q_cmd_rad[:12] - ctrl.q_start20[:12] + 1e-3),
                    ctrl.urdf_lo20[:12],
                    ctrl.urdf_hi20[:12],
                )
            else:
                q_next = q_sim + 0.85 * (q_cmd_rad - q_sim)
                qd_sim = (q_next - q_sim) / ctrl.dt
                q_sim = q_next
        else:
            screw_ticks = 0
            q_next = q_sim + 0.90 * (q_cmd_rad - q_sim)
            qd_sim = (q_next - q_sim) / ctrl.dt
            q_sim = q_next
        total_ticks += 1

    if ctrl.state != SequentialState.COMPLETE:
        raise RuntimeError(f"Dry-run did not complete all {n_sc} screws (final state={ctrl.state}, estop={ctrl.estop_reason})")

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "hand_model": ctrl.hand_model,
        "hand_side": ctrl.hand_side,
        "obs_modality": ctrl.obs_modality,
        "sdk_version": ctrl.sdk_version,
        "right_hand_linkage_note": ctrl.hardware_linkage_note,
        "screws_completed": len(ctrl.completed_screws),
        "arm_transits": arm.transit_history,
        "confirm_hook_calls": confirmed_indices,
        "completed_details": ctrl.completed_screws,
        "inference_ticks": int(len(lat_arr)),
        "latency_mean_ms": round(float(np.mean(lat_arr)), 4),
        "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        "latency_max_ms": round(float(np.max(lat_arr)), 4),
        "sdk2_strict_clamping_verified": True,
    }


def _parse_vec3_cli(text: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in text.split(",")]
    if len(parts) != 3 or not all(math.isfinite(v) for v in parts):
        raise argparse.ArgumentTypeError(f"Expected 3 finite comma-separated floats, got {text!r}")
    return (parts[0], parts[1], parts[2])


def _install_sigterm_guard() -> tuple[bool, Any]:
    """Install a SIGTERM -> KeyboardInterrupt handler on the main thread; return `(installed, prev)`."""
    if threading.current_thread() is not threading.main_thread():
        return False, None
    prev = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"Received signal {signum} (SIGTERM)")

    signal.signal(signal.SIGTERM, _on_sigterm)
    return True, prev


def run_multi_screw_live_session(
    ctrl: RealMultiScrewController,
    *,
    hand_transport: Any,
    max_total_ticks: int | None = None,
    retract_on_complete: bool = True,
    open_verify_tol_deg: float = 5.0,
    open_verify_timeout_s: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute a live sequential multi-screw rollout driving real A3.2 hand + real arm backend."""
    from a32_knob_sim2real.hand_transport import open_hand_and_verify

    if ctrl.dry_run:
        raise SafetyAbortError("run_multi_screw_live_session requires a live controller (dry_run=False)")
    n_wp = len(ctrl.waypoints)
    tick_cap = max_total_ticks if max_total_ticks is not None else max(3000, n_wp * (ctrl.max_screw_steps + 200))
    ticks = 0
    is_tactile = ctrl.obs_modality == MODALITY_WITH_TACTILE
    q_open_deg = rad_to_sdk2_deg(ctrl.q_start20, strict=True)

    sigterm_installed, prev_sigterm = _install_sigterm_guard()
    try:
        # Step 1: Drain queued telemetry, smoothly open hand & verify encoders BEFORE any initial arm motion
        hand_transport.poll(timeout_s=0.02)
        open_hand_and_verify(
            hand_transport,
            q_open_deg,
            dt=ctrl.dt,
            tol_deg=open_verify_tol_deg,
            timeout_s=open_verify_timeout_s,
            sleep_fn=sleep_fn,
        )
        q_init_deg, _, _ = hand_transport.read_joint_state_sdk2_deg()
        ctrl.reset(sdk2_deg_to_rad(q_init_deg))

        next_tick = time.monotonic()
        while ctrl.state != SequentialState.COMPLETE and ticks < tick_cap:
            hand_transport.poll(timeout_s=0.005)
            q_meas_deg, curr_a, slots = hand_transport.read_joint_state_sdk2_deg()
            q_cmd_deg, tel = ctrl.step_sdk2_deg(
                q_meas_deg,
                None,
                touch_slots=slots if is_tactile else None,
                motor_currents_a_20=curr_a,
            )
            hand_transport.send_joint_angles_deg(q_cmd_deg)
            ticks += 1
            if ctrl.estop_latched or ctrl.state == SequentialState.ESTOP_ABORT:
                hand_transport.estop(ctrl.estop_reason)
                if hasattr(ctrl.arm, "trigger_estop"):
                    ctrl.arm.trigger_estop(ctrl.estop_reason)
                raise SafetyAbortError(f"Multi-screw E-STOP latched: {ctrl.estop_reason}")
            if tel.get("arm_transit") is not None:
                # Drain telemetry accumulated during multi-second arm transit and re-anchor 50 Hz deadline
                hand_transport.poll(timeout_s=0.02)
                next_tick = time.monotonic()
            else:
                next_tick += ctrl.dt
                now_mono = time.monotonic()
                rem = next_tick - now_mono
                if rem > 0.0:
                    sleep_fn(rem)
                elif rem < -ctrl.dt:
                    next_tick = now_mono

        if ctrl.state != SequentialState.COMPLETE:
            raise SafetyAbortError(
                f"Multi-screw tick cap ({tick_cap}) reached before COMPLETE (final_state={ctrl.state.value}); "
                "refusing blind arm retract while fingers may still engage knob!"
            )

        if retract_on_complete and hasattr(ctrl.arm, "retract_safe"):
            # Verify hand encoders are open before final arm retraction
            open_hand_and_verify(
                hand_transport,
                q_open_deg,
                dt=ctrl.dt,
                tol_deg=open_verify_tol_deg,
                timeout_s=open_verify_timeout_s,
                sleep_fn=sleep_fn,
            )
            ctrl.arm.retract_safe(lift_z_m=0.045, hand_verified_open=True)
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}"
        try:
            hand_transport.estop(reason)
        except Exception:
            pass
        if hasattr(ctrl.arm, "trigger_estop"):
            try:
                ctrl.arm.trigger_estop(reason)
            except Exception:
                pass
        raise
    finally:
        if sigterm_installed:
            signal.signal(signal.SIGTERM, prev_sigterm)

    return {
        "mode": "live_multi_screw",
        "hand_side": ctrl.hand_side,
        "obs_modality": ctrl.obs_modality,
        "sdk_version": ctrl.sdk_version,
        "final_state": ctrl.state.value,
        "screws_completed": len(ctrl.completed_screws),
        "ticks": ticks,
        "completed_details": ctrl.completed_screws,
        "arm_transits": getattr(ctrl.arm, "transit_history", []),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Standalone SDK 2.0.0 real-robot sequential multi-screw controller.")
    p.add_argument("--bundle", type=Path, required=True, help="Path to 2x2 matrix root, dual-hand dir, or cell bundle dir.")
    p.add_argument("--hand-side", choices=VALID_HAND_SIDES, required=True)
    p.add_argument("--obs-modality", choices=VALID_OBS_MODALITIES, required=True)
    p.add_argument("--dry-run", action="store_true", help="Run simulated multi-screw dry-run + latency benchmark.")
    p.add_argument("--preflight", action="store_true", help="Run pure-CPU hardware & transform preflight audit and exit.")
    p.add_argument("--live", action="store_true", help="Run live hardware sequential multi-screw execution (requires --confirm-hardware).")
    p.add_argument("--n-screws", type=int, default=4)

    # First-class Tianji MARVIN arm & A3.2 hand live hardware options
    p.add_argument("--arm-backend", choices=("none", "tianji"), default="none")
    p.add_argument("--arm-ip", type=str, default=None, help="Tianji MARVIN controller IPv4 address.")
    p.add_argument("--tianji-sdk-root", type=Path, default=None, help="Path to local AGIMani/a3.2-tianji-arm-hand-control clone.")
    p.add_argument("--board-origin-xyz", type=_parse_vec3_cli, default=None, help="Board origin x,y,z (m) in MARVIN arm local base (default: column side-mount rig).")
    p.add_argument("--board-rpy-deg", type=_parse_vec3_cli, default=None, help="Board roll,pitch,yaw (deg) in MARVIN arm local base (default: column side-mount rig).")
    p.add_argument("--orient-rpy-deg", type=_parse_vec3_cli, default=(0.0, 0.0, 0.0), help="Extra palm orientation tweak R,P,Y (deg).")
    p.add_argument("--arm-vel-ratio", type=int, default=15, help="Conservative MARVIN velocity ratio 1..100 (default: 15).")
    p.add_argument("--arm-acc-ratio", type=int, default=15, help="Conservative MARVIN accel ratio 1..100 (default: 15).")
    p.add_argument("--hand-transport", choices=("none", "usb", "tcp"), default="none")
    p.add_argument("--hand-usb", type=str, default=None, help="A3.2 hand USB CDC port (e.g. /dev/ttyACM0 or auto).")
    p.add_argument("--hand-tcp-host", type=str, default=None, help="A3.2 hand Ethernet TCP host.")
    p.add_argument("--hand-tcp-port", type=int, default=5001)
    p.add_argument("--hand-hardware-config", type=Path, default=None, help="Optional a32_hardware.json overlay.")
    p.add_argument("--allow-unconfirmed-overlay", action="store_true", help="Explicit opt-in for unconfirmed a32_hardware.json overlay.")
    p.add_argument("--allow-unset-hand-side", action="store_true", help="Explicit opt-in if H7 Flash hand_side is unset (0).")
    p.add_argument("--confirm-hardware", action="store_true", help="Mandatory safety gate for --live mode.")
    p.add_argument("--ack-right-hand-linkage", action="store_true", help="Acknowledge SDK 2.0.0 right-hand linear linkage caveat.")
    p.add_argument("--confirm-right-arm-unverified", action="store_true", help="Acknowledge unverified Tianji Arm B right-arm control.")
    p.add_argument("--allow-uncalibrated-tactile", action="store_true", help="Bench opt-in for uncalibrated with_tactile bundles.")
    args = p.parse_args(argv)

    if args.preflight:
        from a32_knob_sim2real.preflight_real_deploy import run_preflight_checks

        rep = run_preflight_checks(
            args.bundle,
            hand_side=args.hand_side,
            obs_modality=args.obs_modality,
            task="multi_screw",
            tianji_sdk_root=args.tianji_sdk_root,
            hand_hardware_config=args.hand_hardware_config,
            board_origin_xyz_m=args.board_origin_xyz,
            board_rpy_deg=args.board_rpy_deg,
            orient_rpy_deg=args.orient_rpy_deg,
            run_dry_run=bool(args.dry_run),
            n_screws=args.n_screws,
        )
        print(json.dumps(rep, indent=2))
        if not rep["preflight_passed"]:
            raise SystemExit(1)
        return

    if args.dry_run:
        report = run_dry_run_benchmark(
            args.bundle,
            hand_side=args.hand_side,
            obs_modality=args.obs_modality,
            n_screws=args.n_screws,
        )
        print(json.dumps(report, indent=2))
        return

    if not args.live:
        target = resolve_multi_screw_bundle_dir(
            args.bundle,
            hand_side=args.hand_side,
            obs_modality=args.obs_modality,
            require_hardware_calibrated=(args.obs_modality == MODALITY_WITH_TACTILE and not args.allow_uncalibrated_tactile),
        )
        cfg = json.loads((target / "deploy_config.json").read_text())
        if args.hand_side == "right":
            print(f"[RIGHT-HAND SDK 2.0.0 NOTE] {cfg.get('right_hand_linkage_note', RIGHT_HAND_SDK2_LINKAGE_NOTE)}")
        print(
            f"Validated bundle: model={cfg['hand_model']} side={cfg['hand_side']} "
            f"modality={cfg['obs_modality']} sdk={cfg['sdk_version']} dim={cfg['policy_obs_dim']}. "
            "Pass --dry-run / --preflight for offline checks, or --live --confirm-hardware --arm-backend tianji "
            "--arm-ip <IP> --hand-transport usb|tcp for real hardware execution."
        )
        return

    # Fail-closed live hardware gates
    if not args.confirm_hardware:
        raise SystemExit("BLOCKED: --live multi-screw execution strictly requires --confirm-hardware.")
    if args.arm_backend != "tianji":
        raise SystemExit("BLOCKED: --live multi-screw execution requires --arm-backend tianji (zero silent mock fallback).")
    if args.hand_transport == "none":
        raise SystemExit("BLOCKED: --live multi-screw execution requires --hand-transport usb or --hand-transport tcp.")
    n_sc = int(args.n_screws)
    if not (1 <= n_sc <= len(ALL_20_SCREW_CELLS)):
        raise SystemExit(
            f"BLOCKED: --n-screws must be in [1, {len(ALL_20_SCREW_CELLS)}], got {n_sc}."
        )

    from a32_knob_sim2real.hand_transport import A3HandTransportBridge
    from a32_knob_sim2real.tianji_arm import TianjiMarvinArmAdapter, require_bundle_hand_pose

    target = resolve_multi_screw_bundle_dir(
        args.bundle,
        hand_side=args.hand_side,
        obs_modality=args.obs_modality,
        require_hardware_calibrated=(args.obs_modality == MODALITY_WITH_TACTILE and not args.allow_uncalibrated_tactile),
    )
    cfg = json.loads((target / "deploy_config.json").read_text())
    nom_pos, nom_quat = require_bundle_hand_pose(cfg, context="deploy_real_multi_screw CLI")
    cells = DEFAULT_4_SCREW_CELLS[:n_sc] if n_sc <= len(DEFAULT_4_SCREW_CELLS) else ALL_20_SCREW_CELLS[:n_sc]
    waypoints = build_board_waypoints(cells)

    arm = TianjiMarvinArmAdapter(
        ip=args.arm_ip,
        hand_side=args.hand_side,
        hand_model=str(cfg["hand_model"]),
        sdk_root=args.tianji_sdk_root,
        board_origin_xyz_m=args.board_origin_xyz,
        board_rpy_deg=args.board_rpy_deg,
        nominal_palm_in_knob_xyz_m=nom_pos,
        nominal_palm_quat_wxyz=nom_quat,
        orient_rpy_deg=args.orient_rpy_deg,
        vel_ratio=args.arm_vel_ratio,
        acc_ratio=args.arm_acc_ratio,
        confirm_hardware=args.confirm_hardware,
        confirm_right_arm_unverified=args.confirm_right_arm_unverified,
    )
    hand_bridge = A3HandTransportBridge(
        hand_side=args.hand_side,
        usb_port=args.hand_usb if args.hand_transport == "usb" else None,
        tcp_host=args.hand_tcp_host if args.hand_transport == "tcp" else None,
        tcp_port=args.hand_tcp_port,
        hardware_config_path=args.hand_hardware_config,
        allow_unconfirmed_overlay=args.allow_unconfirmed_overlay,
        allow_unset_hand_side=args.allow_unset_hand_side,
        acknowledge_right_hand_linkage=args.ack_right_hand_linkage,
    )

    def _live_confirm_hook(wp: ScrewBoardWaypoint) -> bool:
        return bool(args.confirm_hardware and not arm.estop_latched and not hand_bridge.estop_latched)

    ctrl = RealMultiScrewController(
        target,
        hand_side=args.hand_side,
        obs_modality=args.obs_modality,
        waypoints=waypoints,
        arm=arm,
        hardware_confirm_hook=_live_confirm_hook,
        dry_run=False,
        acknowledge_right_hand_linkage=args.ack_right_hand_linkage,
        allow_uncalibrated_tactile=args.allow_uncalibrated_tactile,
    )

    with hand_bridge, arm:
        try:
            hand_bridge.enable_all_self_motors()
            arm.enter_position_mode()
            hand_bridge.poll(timeout_s=0.02)
            res = run_multi_screw_live_session(ctrl, hand_transport=hand_bridge)
        except BaseException as exc:
            hand_bridge.estop(f"cli_abort:{type(exc).__name__}:{exc}")
            arm.trigger_estop(f"cli_abort:{type(exc).__name__}:{exc}")
            raise
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

# Tianji MARVIN M6-S + A3.2_v1.2 (SDK 2.0.0) Real-Hardware Deployment Guide

This guide documents the end-to-end real-hardware integration, physical mounting geometry, orientation-adjustment workflow, preflight validation, and physical-site Go/No-Go checklist for deploying `dexterous-screwing` `A3.2_v1.2` + `SDK 2.0.0` policies on a **Tianji MARVIN M6-S-CCS-696-V4.0** 7-DoF arm equipped with an **A3.2** 20-DoF dexterous hand.

---

## 1. Upstream SDK & Architecture Boundary

- **Zero Binary Vendoring in Git**: Do NOT copy upstream `.so` binaries (`libMarvinSDK.so`, `libKine.so`) or `.stl` CAD meshes into `dexterous-screwing`.
- **Tianji MARVIN Control & Kinematics SDK**: Clone `AGIMani/a3.2-tianji-arm-hand-control` locally on the Linux x86-64 robot PC and point `TIANJI_SDK_ROOT` (or `--tianji-sdk-root`) at that directory.
  - Native MARVIN libraries (`tianji_sdk/libMarvinSDK.so`, `tianji_sdk/libKine.so`) require **Linux x86-64** and 64-bit Python `>= 3.10`.
  - Control SDK units: joint positions in **degrees** (`q_deg[7]`), Cartesian poses in **millimeters** + degrees.
  - `ccs_m6_40.MvKDCfg` enforces joint limits `J1 ±170°`, `J2 ±120°`, `J3 ±170°`, `J4 [-145°, +60°]`, `J5 ±170°`, `J6 ±60°`, `J7 ±90°` and Pilot-CCS **J6–J7 wrist coupling** (`|J7| <= 110.5° - 1.025 * |J6|`).
- **A3.2 Hand SDK 2.0.0 Wire Bridge** ([`a32_knob_sim2real/hand_transport.py`](../a32_knob_sim2real/hand_transport.py)):
  - Pure-Python `AA 55` + CRC-16 Modbus transport over USB CDC (`/dev/ttyACM*`, 115200 baud, H7 VID:PID `0483:5740`) or Ethernet TCP (`port 5001`, `TCP_NODELAY`).
  - Mandatory FUN `0x01` (`kFunHostInfo`) handshake requiring `proto_major == 1` and `app_major == 1` (rejects legacy H723 firmware) and checking H7 Flash `hand_side` (`1=right`, `2=left`) against the loaded bundle (fails closed on chirality mismatch, `"unknown"`, or `"unset"` unless explicit `--allow-unset-hand-side` is passed).
  - Enforces strict SDK 2.0.0 rotary caps (`ThumbRoll [0, 119.75°]`, `ThumbFlex [0, 99.69°]`, 4-finger yaw `±20.0°`) before packing FUN `0x20` (`kFunHandPosBatch`), validates `a32_hardware.json` `calibration_confirmed=true` (fail-closed unless `--allow-unconfirmed-overlay`), and monitors telemetry staleness + self/MIT motor online & fault flags.
  - Hardware E-stop (`estop()`, also triggered automatically on `SIGINT`/`SIGTERM`, exception, or context exit with live motors) broadcasts `FUN 0x21` driver-off for all 18 self motors, commands zero-vel/zero-iq hold at current MIT thumb angles (SDK 2.0.0 exposes no separate MIT driver-off frame; optional `FUN 0x2D` 12 V soft-power cut is available), and commands MARVIN idle (`state=0`).
  - Decodes canonical `kFunTouchData (0x04)` (`Single` `0x20/0x21/0x22` with full 6-byte `<Hhh` combined Fn/Fx/Fy resultant & `Multi` `0x25`, mapping `0xFFFF -> NaN`) with host-side `zero_touch()` baseline subtraction into 6-slot `TouchSlotReading`s for `with_tactile` policies; strictly separated from motor IQ feedforward (`setTouchIqFeed` / CAN `0x212`).

---

## 2. Exact Column Side-Mount Rig, Flange ↔ `A3.2_v1.2` Transform & MARVIN Local-Base Coordinates

### Column Side-Mount Rig Geometry (`AGIMani/robot-sim-platform` `rig.json` / `dual_tianji.urdf` / `scenes/spec.py`)
1. **Rig World & Support Structure** (world floor at `z = 0.0 m`):
   - `robot_world`: `xyz = [0.0, -0.58, 0.0] m`, `rpy = [0.0, 0.0, -π/2]`.
   - `combined_root_to_base_stl`: `xyz = [0.25, -0.25, 0.0] m`, `rpy = [0, 0, 0]`.
   - `support_structure` (parent `base_stl`):
     - Vertical center column (`column`): `center = [-0.253, 0.253, 0.75] m`, `size = [0.10, 0.10, 1.50] m` (world center `[+0.003, -0.577, 0.750] m`).
     - Ground footplate (`foot`): `center = [-0.253, 0.253, 0.015] m`, `size = [0.40, 0.45, 0.03] m`.
2. **Side-Mounted Arm Shoulders at `z = 1.23 m`** (`arm_mounts` on `base_stl`):
   - **Left (`Base_L`)**: `xyz = [-0.253, 0.203, 1.23] m`, `rpy = [+π/2, -π/2, 0.0]` → world `pos = [-0.047, -0.577, 1.230] m`, `rpy = [0°, -90°, 0°]` (local `+Z` / J1 points horizontally `-X_world`; local `+X` points vertically `+Z_world`).
   - **Right (`Base_R`)**: `xyz = [-0.253, 0.303, 1.23] m`, `rpy = [-π/2, -π/2, 0.0]` → world `pos = [+0.053, -0.577, 1.230] m`, `rpy = [180°, -90°, 0°]` (local `+Z` / J1 points horizontally `+X_world`; local `+X` points vertically `+Z_world`).
3. **Physical Flange ↔ `A3.2_v1.2` `palm_link` Chain**:
   - **Tianji `link7` → SDK Flange** (`mount_evidence.json`): `xyz = [0.000, -95.000, 0.000] mm`, `R ≈ [[0, -1, 0], [0, 0, -1], [1, 0, 0]]`.
   - **Legacy `1204` `base_link` → Official `A3.2_v1.2` `palm_link`** (exact URDF MCP-carrier delta, `0.0°` rotation): Left `[+13.5252, +4.0102, -3.9990] mm`, Right `[+13.5252, -4.0102, -3.9990] mm`.
   - **Composed `T_sdk_flange_from_v12_palm = T_sdk_flange_from_1204_base @ T_1204_base_from_v12_palm`**:
     - **Left**:  `xyz = [-0.8179, +0.0190, +22.1383] mm`, `rpy = [-0.0133°, +0.5565°, -0.1136°]`.
     - **Right**: `xyz = [-0.8179, -0.0190, +22.1383] mm`, `rpy = [+0.0133°, +0.5565°, +0.1136°]`.
     - Note: `mount_evidence.json` clocking is model-registered to historical inferred flange clocking (right is a simulation mirror); verify physically before energizing live screwing.

### Critical MARVIN Local-Base Coordinate Safety (Side-Mounted Arms)
- MARVIN `fx_kine` (`Marvin_Kine.fk()` / `ik()`) operates strictly in the **arm's own local base frame (`Base_L`/`Base_R`)**, where local `+Z` points **horizontally out of the column** along J1 (NOT vertically up!).
- [`a32_knob_sim2real/tianji_arm.py`](../a32_knob_sim2real/tianji_arm.py) enforces four side-mount coordinate and trajectory safety invariants:
  1. **Board-Normal Vertical Retraction & Orientation Gate (`retract_safe`, `TianjiMarvinArmAdapter.__init__`, `preflight_real_deploy.py`)**: Always lifts along `T_arm_base_from_board[:3, 2]` (board surface normal `+Z_board` = world UP), never raw arm-base `+Z`. Omitting `--board-rpy-deg` preserves the column side-mount default RPY (`[90, 0, 90]°` left / `[-90, 0, -90]°` right, never silently falling back to `(0, 0, 0)`), and both `__init__` and `retract_safe()` fail closed if `ez_world[2] <= 0.5` unless `allow_nonstandard_board_orientation=True` is explicitly set.
  2. **Hand-Length Tabletop Floor Guard (`TianjiWorkspaceBounds.min_board_flange_z_m = 0.140 m`)**: Explicitly distinguishes **SDK flange Z height** (nominal screwing flange `z_board = +0.1796 m` / `~180 mm`, `palm_link` `z_board = +0.1756 m`) from **fingertip / knob height** (`0..11 mm` above the birch board). Enforces `flange_z_in_board >= 0.140 m` (`~39.6 mm` downward margin below nominal screwing height so the A3.2 hand palm and 6-piece flange adapter can never crash through the tabletop) in addition to the rotation-invariant `<= 0.696 m` spherical reach cap.
  3. **Full-Trajectory FK Workspace & Floor Pre-Validation (`_validate_trajectory_deg`)**: Before commanding step 0 of any quintic joint motion (`move_joints_quintic_deg`, `align_palm_pose`, `nudge_palm_rpy_deg`, `retract_safe`, and `move_to_waypoint`), runs FK across planned trajectory points to enforce spherical reach (`<= 0.696 m`) and tabletop flange floor (`z_board >= 0.140 m`) in addition to CCS joint limits, J6–J7 coupling, and `max_step_deg`.
  4. **3-Point Calibration in Arm Local Base Frame (`calibrate_board_from_3_points`)**: Teaching 3 corner holes `(0,0)`, `(3,0)`, `(0,4)` via MARVIN FK directly recovers `T_arm_base_from_board` (`board_origin_xyz_m`, `board_rpy_deg`) while strictly enforcing upward board normal (`dot(ez, expected_up) > 0.5`, rejecting swapped `(p00, p04, p30)` orderings that point `-Z_world` into the table), corner orthogonality (`|dot(ex, ey_raw)| < 0.25`), and non-degenerate edge lengths.

### Verified Tabletop Workbench Geometry (20/20 Hole Reachability, Both Arms)
Verified in [`a32_knob_sim2real/tianji_sim_scene.py`](../a32_knob_sim2real/tianji_sim_scene.py) on the `robot-sim-platform` `tabletop_scene` workbench (`center = [0, 0, 0.725] m`, `size = [1.2, 0.8, 0.05] m`, top surface `z = 0.750 m`) across all 20 birch-board holes × 2 heights (`40` poses per arm):
- **Birch Board in World Frame** (`yaw = +90°` aligns board `+X` with `+Y_world` forward away from the column):
  - **Left**: `world_xyz = [-0.280, -0.060, +0.750] m`, `world_rpy = [0, 0, +90] deg` → MARVIN `Base_L` frame: **`board_origin_xyz = [-0.480, +0.517, +0.233] m`, `board_rpy = [+90.0, 0.0, +90.0] deg`**.
  - **Right**: `world_xyz = [+0.280, -0.060, +0.750] m`, `world_rpy = [0, 0, +90] deg` → MARVIN `Base_R` frame: **`board_origin_xyz = [-0.480, -0.517, +0.227] m`, `board_rpy = [-90.0, 0.0, -90.0] deg`**.
- **Verified IK Accuracy, Joint Margins & Full-Rig Collisions**: `<= 0.049 mm` position error (`0.027–0.034 mm` single-screw / `0.047–0.049 mm` 20-screw), `<= 0.011°` orientation error, **`>= 18.9°`** joint-limit margin on all 7 joints (`>= 25.0°` left, `>= 18.9°` right), **`>= 21.6°`** Pilot-CCS J6–J7 coupling margin, and **`0.000 N`** collision across column, ground footplate, workbench table, birch board, neighbor knobs, and arm links across all `20/20` holes.

---

## 3. Pure-CPU Preflight & Orientation Adjustment CLI

### Step 1: Offline Preflight (Zero Hardware, Zero GPU)
Omitting `--board-origin-xyz` / `--board-rpy-deg` automatically uses the exact `robot-sim-platform` column side-mount defaults in MARVIN local arm base frame (or pass your 3-point calibrated values explicitly):
```bash
export TIANJI_SDK_ROOT=/path/to/a3.2-tianji-arm-hand-control

# Single-screw preflight + dry-run (uses column side-mount defaults for left/right)
python3 -m a32_knob_sim2real.preflight_real_deploy \
  --bundle <dual_or_side_bundle> \
  --hand-side left \
  --task single_screw \
  --orient-rpy-deg 0.0,0.0,0.0 \
  --run-dry-run

# Multi-screw 20-knob preflight + dry-run
python3 -m a32_knob_sim2real.preflight_real_deploy \
  --bundle <dual_or_side_bundle> \
  --hand-side left \
  --task multi_screw \
  --n-screws 20 \
  --run-dry-run
```

### Step 2: Safe Wrist Orientation Alignment (`--align-only` & `--nudge-rpy-deg`)
Always verify wrist alignment and flange clocking with fingers wide open **before** enabling screwing (pass your 3-point calibrated `--target-screw-xyz` and `--board-rpy-deg` in MARVIN arm local base frame):
```bash
python3 -m a32_knob_sim2real.deploy_real_hand \
  --bundle <dual_or_side_bundle> \
  --hand-side left \
  --arm-backend tianji \
  --arm-ip <MARVIN_CONTROLLER_IP> \
  --tianji-sdk-root "$TIANJI_SDK_ROOT" \
  --hand-transport usb \
  --hand-usb /dev/ttyACM0 \
  --target-screw-xyz -0.480,0.517,0.233 \
  --board-rpy-deg 90.0,0.0,90.0 \
  --orient-rpy-deg 0.0,0.0,0.0 \
  --nudge-rpy-deg 0.0,0.0,0.0 \
  --align-only \
  --confirm-hardware
```

### Step 3: Live Single-Screw & Multi-Screw Execution
- **Single-screw (left, `no_tactile`)**: remove `--align-only` from the command above once physical alignment is verified. Keep `--arm-backend none` for fixed-mount bench tests.
- **Multi-screw 4×5 sequential board**:
```bash
python3 -m a32_multi_knob.deploy_real_multi_screw \
  --bundle <multi_or_adapted_bundle> \
  --hand-side left \
  --obs-modality no_tactile \
  --n-screws 20 \
  --arm-backend tianji \
  --arm-ip <MARVIN_CONTROLLER_IP> \
  --tianji-sdk-root "$TIANJI_SDK_ROOT" \
  --board-origin-xyz -0.480,0.517,0.233 \
  --board-rpy-deg 90.0,0.0,90.0 \
  --arm-vel-ratio 15 \
  --arm-acc-ratio 15 \
  --hand-transport usb \
  --hand-usb /dev/ttyACM0 \
  --live \
  --confirm-hardware
```
- **Right-hand / Right-arm extra fail-closed gates**: live right-side runs additionally require BOTH `--ack-right-hand-linkage` (SDK 2.0.0 linear linkage caveat) AND `--confirm-right-arm-unverified` (Tianji Arm B unverified mount/control caveat).

---

## 4. Physical-Site Go/No-Go Safety Checklist

Before energizing motors on the physical robot PC, verify EVERY item below:
1. **Linux x86-64 Host & Permissions**: Confirm `uname -m == x86_64`, user is in `dialout` group (`sudo usermod -aG dialout "$USER"` + relogin) for `/dev/ttyACM*`, and network ping/TCP port `5001` (hand) + MARVIN controller IP are reachable.
2. **Physical E-Stop in Hand**: Hardware MARVIN E-stop button and A3.2 24 V supply kill switch within immediate operator reach; test software E-stop (`FUN 0x21` broadcast off + MIT zero-vel/iq hold + MARVIN `state=0`) and `Ctrl+C` (`SIGINT`) / `SIGTERM` before moving near the board.
3. **Encoder-Verified Open Interlock & FK-Validated Transit**: Live CLIs enable self motors (`FUN 0x21` mode=1), smoothly ramp fingers open and verify fresh encoder residuals (`open_hand_and_verify`) BEFORE any wrist alignment or retraction, pre-validate full joint trajectories via FK (joint limits, J6–J7 coupling, spherical reach `<= 0.696 m`, and SDK flange floor `z_board >= 0.140 m`) & IK branch continuity, and discretize multi-hole glides into `<= 25 mm` Cartesian Z-clearance waypoints anchored to measured FK.
4. **Flange ↔ `A3.2_v1.2` Physical Measurement**: Measure actual flange clocking and Z-height (`~22.1 mm` adapter thickness) with `--align-only` at `+45 mm` air clearance above a dummy knob before lowering to `z = 0`.
5. **3-Point Birch Board Calibration (`calibrate_board_from_3_points`)**: Teach the actual tabletop `(board_origin_xyz, board_rpy_deg)` directly in MARVIN arm local base frame using at least 3 corner holes (`(0,0)`, `(3,0)`, `(0,4)`) rather than assuming ideal column side-mount defaults (`[-0.480, ±0.517, +0.233/+0.227] m`).
6. **A3.2 Firmware & Slot Map**: Verify FUN `0x01` reports `proto_major=1, app_major=1`, confirm H7 `hand_side` matches bundle (never rely on `--allow-unset-hand-side` without checking Flash), and confirm `calibration_confirmed=true` if passing `a32_hardware.json`.
7. **Right Hand & Right Arm Caveats (NO-GO Until Physically Verified)**:
   - Upstream `AGIMani/a3.2-tianji-arm-hand-control` only field-tested **Arm A (left arm)** and **left hand**.
   - Right-arm adapter transform is a simulation mirror; right-hand SDK 2.0.0 linear linkage uses left-hand parameters. Verify right-hand slot/linkage calibration and Arm B FK/IK in free air before touching any board.
8. **Tactile Calibration (`with_tactile` only)**: Start real-robot commissioning with **`no_tactile` (197D pure proprioception)** first! Only switch to `with_tactile` after confirming physical `kFunTouchData (0x04)` skin arrays are installed, calibrated per-slot in Newtons, and zeroed via 3.0 s `zeroTouch()` baseline subtraction.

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
  2. **Hand-Length & Tool-Length Dynamic Tabletop Floor Guard (`TianjiWorkspaceBounds.min_board_flange_z_m` & `for_tool()`)**: Explicitly distinguishes **SDK flange Z height** from **fingertip / tool-tip height**. Bare-hand knob screwing enforces `flange_z_in_board >= 0.140 m` (nominal screwing flange `~0.180 m`, fingertips `0..11 mm`), while PH2 screwdriver driving uses `compute_min_board_flange_z_m(tool_length_m=0.205, fixture_height_m=0.060, grip_overlap_m=0.055) = 0.350 m` via `TianjiWorkspaceBounds.for_tool(...)` so the rigid steel Phillips blade can never drive into the wooden fixture or tabletop (`<= 0.696 m` spherical reach cap preserved).
  3. **Full-Trajectory FK Workspace & Floor Pre-Validation (`_validate_trajectory_deg`)**: Before commanding step 0 of any quintic joint motion (`move_joints_quintic_deg`, `align_palm_pose`, `nudge_palm_rpy_deg`, `retract_safe`, and `move_to_waypoint`), runs FK across planned trajectory points to enforce spherical reach (`<= 0.696 m`) and tabletop flange floor (`z_board >= 0.140 m`) in addition to CCS joint limits, J6–J7 coupling, and `max_step_deg`.
  4. **3-Point Calibration in Arm Local Base Frame (`calibrate_board_from_3_points`)**: Teaching 3 corner holes `(0,0)`, `(3,0)`, `(0,4)` via MARVIN FK directly recovers `T_arm_base_from_board` (`board_origin_xyz_m`, `board_rpy_deg`) while strictly enforcing upward board normal (`dot(ez, expected_up) > 0.5`, rejecting swapped `(p00, p04, p30)` orderings that point `-Z_world` into the table), corner orthogonality (`|dot(ex, ey_raw)| < 0.25`), and non-degenerate edge lengths.

### Verified Tabletop Workbench Geometry (20/20 Hole Reachability, Both Arms)
Verified in [`a32_knob_sim2real/tianji_sim_scene.py`](../a32_knob_sim2real/tianji_sim_scene.py) on the `robot-sim-platform` `tabletop_scene` workbench (`center = [0, 0, 0.725] m`, `size = [1.2, 0.8, 0.05] m`, top surface `z = 0.750 m`) across all 20 birch-board holes × 2 heights (`40` poses per arm):
- **Birch Board in World Frame** (`yaw = +90°` aligns board `+X` with `+Y_world` forward away from the column):
  - **Left**: `world_xyz = [-0.280, -0.060, +0.750] m`, `world_rpy = [0, 0, +90] deg` → MARVIN `Base_L` frame: **`board_origin_xyz = [-0.480, +0.517, +0.233] m`, `board_rpy = [+90.0, 0.0, +90.0] deg`**.
  - **Right**: `world_xyz = [+0.280, -0.060, +0.750] m`, `world_rpy = [0, 0, +90] deg` → MARVIN `Base_R` frame: **`board_origin_xyz = [-0.480, -0.517, +0.227] m`, `board_rpy = [-90.0, 0.0, -90.0] deg`**.
- **Verified IK Accuracy, Joint Margins & Full-Rig Collisions**: `<= 0.049 mm` position error (`0.027–0.034 mm` single-screw / `0.047–0.049 mm` 20-screw), `<= 0.011°` orientation error, **`>= 18.9°`** joint-limit margin on all 7 joints (`>= 25.0°` left, `>= 18.9°` right), **`>= 21.6°`** Pilot-CCS J6–J7 coupling margin, and **`0.000 N`** collision across column, ground footplate, workbench table, birch board, neighbor knobs, and arm links across all `20/20` holes.
- **Verified PH2 Screwdriver Workbench Fixture Geometry (`a32_ph2_screwdriver/tianji_ph2_scene.py`)**:
  - **Left**: `world_xyz = [-0.360, -0.180, +0.750] m`, `world_rpy = [0, 0, +90] deg` — IK err `engage 0.004 mm / 0.001°` (`clear 0.009 mm / 0.002°`), min joint margin `23.9°`, J6–J7 coupling margin `46.8°`, `flange_z >= 0.350 m` floor verified, `0.000 N` collisions.
  - **Right**: `world_xyz = [+0.420, -0.220, +0.750] m`, `world_rpy = [0, 0, +135] deg` — IK err `engage 0.012 mm / 0.001°` (`clear 0.005 mm / 0.0015°`), min joint margin `30.1°`, J6–J7 coupling margin `33.1°`, `flange_z >= 0.350 m` floor verified, `0.000 N` collisions.

### Compliant `<= 4.0 N` Motor-Loop Configuration (`a32_knob_sim2real/compliant_force_guard.py` → A3.2 SDK `2.0.0`)
To eliminate high-speed kinetic collision impulses (`5–18 N` over `2–5 ms` from `armature = 0.002 kg·m²` reflected across `~20 mm` distal lever arms) and short-lever static pinch spikes (`6–25 N`) without altering any physical friction/contact model, `a32_ph2_screwdriver/deploy_real_screwdriver.py` maps `DEFAULT_PH2_COMPLIANT_GUARD` into an explicit `A32RealCompliantProfile` logged to the run audit JSON:

| Simulation `DEFAULT_PH2_COMPLIANT_GUARD` Parameter | Real A3.2 SDK `2.0.0` (`hand_transport.py`) Mapping | Enforcement Boundary |
| :--- | :--- | :--- |
| `slew_rad_s = 1.80 rad/s` (`<= 2.063°/tick` @ 50 Hz) | **Wire-enforced** at 50 Hz before packing `FUN 0x20` (`kFunHandPosBatch`) | Host 50 Hz (`20 ms`) vs sim `2 kHz` (`0.5 ms`) |
| `qd_cap_rad_s = 0.35 rad/s`, `k_qd_s = 0.16 s` | **Wire-enforced** at 50 Hz using onboard `FUN 0x02` filtered encoder velocity `qd_meas` | Host 50 Hz update rate |
| `e_cap_prox_rad = 0.092 rad` (`5.27°`), `e_cap_yaw_dist_rad = 0.054 rad` (`3.09°`), `active_joints_count = 20` | **Wire-enforced** at 50 Hz via smooth `tanh` encoder-deflection admittance (`\|q_eff - q_meas\| < e_cap`) + `rad_to_sdk2_deg(strict=True)` | Bounds commanded virtual spring deflection every tick |
| `blend_steps = 22`, `min_freq_hz = 1.0`, `residual_scale = 1.0` | **Directly applied** to `PH2RealHardwareController` reference playback & residual scaling | Exact parity with sim policy |
| MIT ThumbRoll / ThumbFlex feedforward (`FUN 0x20`) | **Wire-enforced** `mit_vel_out_rpm = (0.0, 0.0)` and `mit_iq_a = (0.0, 0.0)` (no velocity/torque kick) | `FUN 0x20` exposes no `kp`/`kd` fields |
| `effort_limits_nm_20 = [0.027..0.102 Nm]` (`f_eff_n = 1.20 N`), `hand_kp = 2.10`, `hand_kd = 0.40` | **Software `FUN 0x02` current watchdog + reference audit only**: enforces lever-arm-scaled per-joint (`0.55–1.80 A`) and global (`1.80 A`) over-current E-stop cutoffs | **SDK `2.0.0` Protocol Boundary**: `FUN 0x20` (108 B) carries ONLY `self_pos[18] + mit_pos[2] + mit_vel_ff[2] + mit_iq_ff[2]` — NO per-tick `kp`/`kd`, NO per-tick current/torque limit frame, and NO standalone force-control packet. Firmware motor-loop PD & current caps MUST be bench-verified with a digital force gauge on one finger before touching the knob or PH2 handle. |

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

# PH2 screwdriver preflight + dry-run (enforces dynamic 0.350 m tool-length flange floor)
python3 -m a32_knob_sim2real.preflight_real_deploy \
  --bundle <ph2_side_bundle> \
  --fixed-scene-meta <ph2_scene_meta_json> \
  --hand-side left \
  --obs-modality no_tactile \
  --task ph2_screwdriver \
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
  --target-screw-xyz=-0.480,0.517,0.233 \
  --board-rpy-deg=90.0,0.0,90.0 \
  --orient-rpy-deg=0.0,0.0,0.0 \
  --nudge-rpy-deg=0.0,0.0,0.0 \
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
  --board-origin-xyz=-0.480,0.517,0.233 \
  --board-rpy-deg=90.0,0.0,90.0 \
  --arm-vel-ratio 15 \
  --arm-acc-ratio 15 \
  --hand-transport usb \
  --hand-usb /dev/ttyACM0 \
  --live \
  --confirm-hardware
```
- **Right-hand / Right-arm extra fail-closed gates**: live right-side runs additionally require BOTH `--ack-right-hand-linkage` (SDK 2.0.0 linear linkage caveat) AND `--confirm-right-arm-unverified` (Tianji Arm B unverified mount/control caveat).

### Step 3b: PH2 Screwdriver Live Real-Hardware On-Site Command Checklist (`deploy_real_screwdriver.py`)
Execute in strict order for **Tier 1 (Left Arm A + Left Hand `no_tactile`, `152D`)** — enforces FUN `0x01` (`proto_major==1, app_major==1, hand_side==left`), dynamic tool-length flange floor `min_board_flange_z_m = 0.350 m` (never `0.140 m`), SOP 3.6 post-move telemetry RX drain, `A32RealCompliantProfile` command shaping + current watchdog, manual PH2 pre-placement confirmation checkpoint, and `SIGINT`/`SIGTERM`/`try...finally` idempotent E-stop (hand `FUN 0x21` off + MIT zero-vel/zero-iq hold + MARVIN `state=0`):

```bash
export TIANJI_SDK_ROOT=/path/to/a3.2-tianji-arm-hand-control

# 3b-1. Pure-CPU Preflight + 50 Hz SDK 2.0.0 Dry-Run (verifies 0.350 m floor & bundle integrity)
python3 -m a32_knob_sim2real.preflight_real_deploy \
  --bundle <PH2_SIDE_BUNDLE> \
  --fixed-scene-meta <PH2_SCENE_META_JSON> \
  --hand-side left \
  --obs-modality no_tactile \
  --task ph2_screwdriver \
  --tianji-sdk-root "$TIANJI_SDK_ROOT" \
  --run-dry-run

# 3b-2. Safe Wrist Alignment & Clocking Inspection (--align-only, ZERO finger screwing!)
# Pass 3-point calibrated fixture pose (--calib-pt-c00/c30/c04) or separate tabletop (--board-origin-xyz=...)
# and target (--target-screw-xyz=...) using `=` syntax whenever coordinates start with `-`.
python3 -m a32_ph2_screwdriver.deploy_real_screwdriver \
  --bundle-dir <PH2_SIDE_BUNDLE> \
  --fixed-scene-meta <PH2_SCENE_META_JSON> \
  --hand-side left \
  --obs-modality no_tactile \
  --arm-backend tianji \
  --arm-ip <MARVIN_CONTROLLER_IP> \
  --tianji-sdk-root "$TIANJI_SDK_ROOT" \
  --hand-transport usb \
  --hand-usb /dev/ttyACM0 \
  --orient-rpy-deg=0.0,0.0,0.0 \
  --nudge-rpy-deg=0.0,0.0,0.0 \
  --min-board-flange-z-m 0.350 \
  --align-only \
  --confirm-hardware \
  --audit-log /tmp/ph2_align_audit.json

# 3b-3. Tier 1 Live 50 Hz PH2 Driving (Tianji arm aligns & locks wrist -> operator manually seats PH2
#       screwdriver in open hand & M4 slot -> types 'SEATED' at TTY prompt -> 50 Hz driving -> +Z retract)
python3 -m a32_ph2_screwdriver.deploy_real_screwdriver \
  --bundle-dir <PH2_SIDE_BUNDLE> \
  --fixed-scene-meta <PH2_SCENE_META_JSON> \
  --hand-side left \
  --obs-modality no_tactile \
  --arm-backend tianji \
  --arm-ip <MARVIN_CONTROLLER_IP> \
  --tianji-sdk-root "$TIANJI_SDK_ROOT" \
  --hand-transport usb \
  --hand-usb /dev/ttyACM0 \
  --min-board-flange-z-m 0.350 \
  --retract-z-m 0.055 \
  --seconds 12.0 \
  --live \
  --confirm-hardware \
  --confirm-screwdriver-preplaced \
  --audit-log /tmp/ph2_live_audit.json
```

- **Physical Tabletop vs Target Separation (`--board-origin-xyz` vs `--target-screw-xyz`)**: Passing `--target-screw-xyz=...` NEVER overrides the calibrated tabletop reference (`--board-origin-xyz` or `--calib-pt-c00/c30/c04` 3-point calibration) in either `--preflight` or `--live`; BOTH board-frame height AND physical world tabletop clearance (`world_tabletop_z_m >= 0.750 m`, `z_world - world_tabletop_z_m >= 0.350 m`, combined `>= 1.100 m`, plus shared `±15.0°` orientation cap) are enforced unconditionally (even after 3-point calibration) across every target pose, IK solution, and **every** FK trajectory waypoint without sampling.
- **Fixed-Bench Hand-Only Mode (`--arm-backend none`)**: Replace `--arm-backend tianji --arm-ip ... --tianji-sdk-root ...` with `--arm-backend none` (all hand handshake, SDK `2.0.0` limits, 3-interval feasible-intersection `A32RealCompliantProfile`, pre-shaping empty-RX SOP 3.6 / final-tick drains & two-phase causal `open_hand_and_verify()`, pre-connect/retroactive per-joint & per-frame sticky fault/over-current/rollback latch, post-command tail & release freshness, manual pre-placement gate, and `FUN 0x21` + MIT zero-hold E-stop remain enforced). For Ethernet TCP instead of USB, use `--hand-transport tcp --hand-tcp-host <HAND_IP> --hand-tcp-port 5001`.
- **Manual Pre-Placement Checkpoint & Audit JSON**: Interactive terminals unconditionally verify `sys.stdin.isatty()` and prompt for exact token `SEATED` after arm alignment while a background thread continuously monitors locked arm state/fault/drift (immediately triggering in-place arm + hand E-stop on drift/`1->0->1` drops and failing closed if wedged beyond join timeout; re-entrant `arm_lock` guarantees 0 ms main-thread `SIGINT`/`SIGTERM` stop without self-deadlock); non-TTY scripts must pass `--non-interactive-confirm --preplace-operator-id <OPERATOR_ID>`. Operator timestamp, tier, hand side, arm backend, calibration summary, `A32RealCompliantProfile` (strict `blend_steps = 22`), and honest split wire-dispatch flags (`hand_fun21_dispatched`, `hand_mit_hold_dispatched`, `marvin_state0_dispatched`, `clean_shutdown_dispatched`) are written atomically to `--audit-log` (matching returned dict `audit_log_persisted=True` / `audit_log_path` on disk, surfacing `audit_log_write_error` + `stderr` warning if unwritable, never blocking E-stop).
- **Operator E-Stop & Fail-Closed Stall / Fault Handling**: Pressing `Ctrl+C` (`SIGINT`) or sending `SIGTERM` immediately raises `KeyboardInterrupt` (zero non-reentrant I/O in signal handler) and executes signal-masked, `BrokenPipeError`-immune, mutually isolated `FUN 0x21` driver-off + MIT zero-vel/zero-iq hold + MARVIN `state=0` (with re-entrant bounded lock acquisition and loud `stderr` physical E-stop alert if any wire write fails). Any `stall_detected`, `drop_detected`, handshake/same-batch/tail/release over-current (blocking `connect()`, `enable_all_self_motors()`, and arm position mode), telemetry cutoff (`0` post-command frames), or arm `state != 1` (enforced across every planning/retract/trajectory read) / drift `> 0.50°` triggers fail-closed in-place E-stop and **never** blindly calls `retract_safe()` while the PH2 blade may be jammed in the screw slot.
- **Tier 2 & Tier 3 Fail-Closed Unlock Conditions**:
  - **Tier 2 (`--hand-side right` / Arm B)**: Locked by default; requires BOTH `--ack-right-hand-linkage` AND `--confirm-right-arm-unverified` (missing either immediately aborts before motion).
  - **Tier 3 (`--obs-modality with_tactile`)**: Locked by default; requires `--enable-tactile-live-calibration` AND passing live `FUN 0x04` tactile slot probe (finite, non-stale, valid dimensions) + 3.0 s `zeroTouch()` baseline calibration with per-frame exact-timestamp inter-packet gap monitoring, same-batch peak accumulation, and per-slot in-window freshness (unrefreshed cached slots are marked invalid; `calibrated_for_hardware=true` in bundle unless bench opt-in `--allow-uncalibrated-tactile` is passed).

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
8. **Tactile Calibration (`with_tactile` only)**: Start real-robot commissioning with **`no_tactile` (197D knob / 152D PH2 pure proprioception)** first! Only switch to `with_tactile` after confirming physical `kFunTouchData (0x04)` skin arrays are installed, calibrated per-slot in Newtons, and zeroed via 3.0 s `zeroTouch()` baseline subtraction.

---

## 5. Read-Only Integration Audit: Demo 1 (`a32_screwdriver_reorient/`) & `deploy_real_e2e_chain.py`

A read-only audit of the existing Demo 1 CPU `2×2` training artifacts (`1.5M` steps/cell, `26.6k–28.1k` episodes/cell) and [`a32_ph2_screwdriver/deploy_real_e2e_chain.py`](../a32_ph2_screwdriver/deploy_real_e2e_chain.py) identifies four concrete blockers before integrating full flat-pickup → reorient → engage → drive onto the column side-mounted Tianji MARVIN M6-S rig:

1. **Demo 1 Policy Readiness (`0.0%` Success — NO-GO for Hardware)**: All 4 cells (`left/right × no_tactile/with_tactile`) achieved `best_success_rate = 0.0%`, `stage2 = 0.0%`, `min_axis ≈ 86.7–87.7°` (tool remains flat on table), and `<= 4.0 N = 99.97–100.0%` (`qualified_for_publish = False`). Blind from-scratch PPO converged to a zero-contact passive local minimum; like PH2 Stage 1 (`cyclic_gait.py`), Demo 1 requires a verified Stage-1 pickup/lift trajectory prior + curriculum before residual RL.
2. **Tactile Dimension Mismatch (`24D` vs `36D`)**: Demo 1 `with_tactile` exports `policy_obs_dim = 172` (`148D` proprio + **`24D`** tactile), whereas `deploy_real_e2e_chain.py` validates against the shared **`36D`** `tactile_proxy` (`184D`). Unify Demo 1 `with_tactile` onto shared 36D `kFunTouchData (0x04)` before E2E tactile handoff.
3. **Tianji Arm Binding & Dynamic Floor Switching**: `deploy_real_e2e_chain.py` currently only ships `MockDryRunArm` behind `ArmInterface`; live execution needs a `TianjiE2EArmAdapter` mapping virtual Stage-1 `(wrist_z, wrist_pitch)` (`+250 mm`, `+36°`) to 7-DoF MARVIN IK in local `Base_L`/`Base_R` with dynamic flange floor switching (`0.140 m` empty hand approaching flat screwdriver on table → `0.350 m` once vertical screwdriver is gripped).
4. **Stage 3 Axial Engage Force Sensing**: MARVIN M6-S `tianji_arm.py` exposes joint positions/velocities without a native wrist 6-axis F/T sensor; `compliant_axial_engage(<= 4.0 N)` requires either an external wrist F/T sensor or calibrated `kFunTouchData (0x04)` / joint-torque proxy.

**Recommended Next Steps**: (1) Add a verified Stage-1 pickup/reorient prior + unify Demo 1 `with_tactile` to 36D `tactile_proxy`; (2) implement & CPU-mock-test `TianjiE2EArmAdapter` with dynamic `0.140 m <-> 0.350 m` floor switching; (3) commission Stage 4 PH2 driving on Tier 1 Left `no_tactile` first while Demo 1 is re-trained.

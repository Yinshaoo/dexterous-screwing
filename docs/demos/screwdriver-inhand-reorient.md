# Real-Robot Demo 1 Spec: Flat PH2 Screwdriver Pickup → In-Hand Reorientation to Operating Grasp

> **Status**: Design specification + Phase 0 static audit + Phase 1 Newton 1.9 / `SolverMuJoCo` CPU scene, multi-size DR & negative-control verification + Phase 2 Asymmetric PPO RL stack (`2×2` `left`/`right` × `no_tactile`/`with_tactile`) & SDK `2.0.0` deployment runner complete (`A3.2_v1.2` left & right + `A3 C++ Control SDK 2.0.0`).
> **Audit, RL & deploy entrypoints**: [`a32_screwdriver_reorient/audit_feasibility.py`](../../a32_screwdriver_reorient/audit_feasibility.py), [`a32_screwdriver_reorient/scene_reorient.py`](../../a32_screwdriver_reorient/scene_reorient.py), [`a32_screwdriver_reorient/env_reorient.py`](../../a32_screwdriver_reorient/env_reorient.py), [`a32_screwdriver_reorient/train_reorient_ppo.py`](../../a32_screwdriver_reorient/train_reorient_ppo.py), [`a32_screwdriver_reorient/deploy_real_reorient.py`](../../a32_screwdriver_reorient/deploy_real_reorient.py), [`a32_screwdriver_reorient/verify_reorient.py`](../../a32_screwdriver_reorient/verify_reorient.py)
> **Downstream handoff target**: [`a32_ph2_screwdriver/`](../../a32_ph2_screwdriver/README.md) overhead CW screwdriving operating grasp.
> **Shared infrastructure**: Directly reuses [`a32_knob_sim2real/hand_v12.py`](../../a32_knob_sim2real/hand_v12.py) (`A3.2_v1.2` loader), [`a32_knob_sim2real/sdk_v2.py`](../../a32_knob_sim2real/sdk_v2.py) (`SDK 2.0.0` rotary limits, degree conversion, and dual `left/` + `right/` bundle contract), and [`scripts/repo_guard.py`](../../scripts/repo_guard.py) (merged on `main`).

---

## 1. Problem Formulation & Fixed-Wrist vs. Wrist-Lift Geometric Proof

### 1.1 Two-Stage Task Decomposition
The robot starts with an unactuated, free 6-DoF PH2 Phillips screwdriver resting horizontally on a flat tabletop (`z = 0`) and must pick it up and reorient it in-hand into the vertical, blade-down overhead precision grasp required to engage and drive a vertical M4 PH2 screw ([`a32_ph2_screwdriver/scene_ph2.py`](../../a32_ph2_screwdriver/scene_ph2.py)):

1. **Stage 1 — Tabletop Pickup & Clearance Lift**:
   - Approach the horizontal handle from above at wrist pitch `≈ 65°–68°` from vertical (`palm_link` `z ≈ 141 mm`), establish a gentle multi-finger opposed grasp (`≤ 4.0 N`/finger) around the oval handle waist (`z_tool ∈ [120, 175] mm` nominal, scaled per tool geometry variant), and execute a bounded vertical arm/wrist lift (`Δz = +265 mm`, bounded `≤ 300 mm` so even unseen `1.38×` oversized blades clear the tabletop by `≥ 46 mm`) while transitioning a pure horizontal wrist pitch axis (`axis_z == 0`) by `+36°` (`~66° → ~30°` operating tilt, matching `scene_stage2_fixed.xml` `palm_z ≈ 406 mm` and lifted 4-finger mean distal pad `Z ≈ 243 mm ≥ 200 mm`; `wrist_yaw == 0.0°` strictly locked).
2. **Stage 2 — In-Hand Reorientation to Operating Grasp (100% Fixed Wrist, `nu = 20`)**:
   - Once lifted to operating clearance (`palm_z ≈ 406 mm`, lifted 4-finger mean pad `Z ≈ 243 mm ≥ 200 mm`, blade tip clearance `≈ 96 mm` nominal and `≥ 46 mm` even on OOD `1.38×` long blades above the table when vertical), freeze the wrist (`nu = 20` hand joints only) and execute finger-only in-hand roll/pivot + axial gaiting to rotate the screwdriver from near-horizontal (`~80°–90°` from vertical) to upright blade-down (`θ_axis ≤ 5.0°` from world `-Z`) with the 4-finger overhead wrap seated on the ergonomic handle waist (`thumb` near `z_tool ≈ 155–175 mm`, `index/middle/ring` near `130–145 mm`, `little` clear/guard, scaled per tool variant).

### 1.2 Quantitative Proof: Why Pure Fixed-Wrist Is Physically Impossible for Stage 1+2
Verified directly on official `AGIMani/hand-models` tag `A3.2_v1.2` (left & right, `palm_link` wrist-flange origin, 24 convex hulls/hand) and `ph2_a32_stock` CAD via [`audit_feasibility.py`](../../a32_screwdriver_reorient/audit_feasibility.py):

| Geometric Quantity | Verified Value (`A3.2_v1.2` / PH2) | Physical Implication |
| :--- | :---: | :--- |
| PH2 total length (`blade` + `handle`) | `205.0 mm` (`99.9 mm` + `107.0 mm`) | Blade tip extends `136.6 mm` below the operating grip band |
| Handle max / waist diameter (`X × Y`) | `37.54 × 34.53 mm` / `33.86 × 31.62 mm` | Comfortably inside `A3.2_v1.2` wide thumb–middle span (`70.09 mm`, `+32.55 mm` margin) |
| `A3.2_v1.2` open → fist middle-pad Z reach | `182.83 mm → 62.66 mm` (`Δz = 120.17 mm`) | Even at an optimistic `80 mm` functional grip retraction (`z_grip ≤ 100 mm`), tilting blade-down drives blade tip to **`z_tip = -36.6 mm < 0`** (tabletop penetration) |
| Thumb vs. middle distal-pad Z offset | `~55.5 mm` shorter thumb (`113.3` vs `168.8 mm`) | At a fixed operating tilt (`16°–30°`), fingers hit the flat table while the thumb hovers `~20–35 mm` above the horizontal handle (`42–50 mm` IK error); tilting wrist pitch to **`~66°`** drops thumb error to `< 16 mm` with **`+1.99 mm` table clearance** |
| **Minimum physically required Stage 1 wrist motion** | **`Δz_lift = +265 mm` (bound `300 mm`) + horizontal pitch `+36°` (`66° → 30°`)** | Matches Stage 2 `palm_z ≈ 406 mm` & pad `Z ≈ 243 mm ≥ 200 mm` with `blade_tip_z ≈ 96 mm` nominal (`≥ 46 mm` even on OOD `1.38×` long blades); strictly **zero `wrist_yaw` (`0.0°`)** and pure horizontal `wrist_pitch` (`axis_z == 0`); Stage 2 runs **100% fixed-wrist (`nu = 20`)** |

> **Design Decision**: Do **not** fake a fixed-wrist tabletop pickup by spawning the screwdriver on a floating pedestal or elevating the table edge. Explicitly couple a bounded, non-cheating Stage 1 arm lift (`wrist_z`, `wrist_pitch`, optional bounded `wrist_x/y` pre-approach; `wrist_yaw ≡ 0`) with a strictly **fixed-wrist (`nu = 20`)** Stage 2 in-hand reorientation controller.

---

## 2. Hardware, Asset & Sim-to-Real Feasibility

### 2.1 Verified PH2 Screwdriver & `A3.2_v1.2` Assets
Assets are resolved dynamically from `${DATA_ROOT}/assets/` (zero hardcoded personal paths):

- **PH2 Screwdriver CAD (`${DATA_ROOT}/assets/ph2_a32_stock/`)**:
  - `ph2_handle.stl` (`994,784 B`, SHA-256 `831209d0c548968b...`): `z ∈ [98.0, 205.0] mm`, 7 axial convex hulls preserving the ergonomic waist (`31.62–33.86 mm`) and front/rear bulges (`37.54` / `36.32 mm`).
  - `ph2_blade.stl` (`202,234 B`, SHA-256 `4576dff5e7b932a0...`): `z ∈ [0.0, 99.9] mm`, `Ø 6.0 mm` shaft + 4-wing PH2 cruciform tip (5 convex hulls).
  - `m4_ph2_screw.stl` (`2,236,234 B`, SHA-256 `8a17511fa593627d...`) & `fit-check.json` (SHA-256 `7a8308ce026a641c...`): reused unchanged for downstream Stage 3 screw engagement audit.
  - *Implementation note*: The existing external `manifest.json` records historical absolute paths for its 25 collision OBJs; loaders must resolve collision meshes dynamically via `<ph2_dir>/collision/<basename>` after verifying SHA-256 checksums.
- **Official Hand Asset (`${DATA_ROOT}/assets/a32_v1.2/shell/A3.2_v1.2/urdf/{left,right}/urdf/hand.urdf`)**:
  - `left` SHA-256 `4e67112ba96ad621...`, `right` SHA-256 `f9f95a7fbfebe879...`.
  - Both sides verified: `21` links, `20` revolute joints matching `a3::Joint` enum order, `24` convex collision hulls/hand, `0.0000 mm` palm-XZ mirror discrepancy on open distal pads.
  - Verified zero-penetration, SDK-2.0.0-valid IK fits on **both** `left` and `right` hands:
    - Stage 1 flat tabletop grasp (`pitch ≈ 66.2°`): `table_gap = +1.99 mm`, `handle_gap = +0.49 mm`, `inter-finger gap = +2.42 mm`, `ThumbRoll = 84.5°–86.2°`, `ThumbFlex = 36.7°–39.5°`.
    - Stage 2 operating grasp (`tilt ≈ 30.3°`, vertical PH2 blade-down): `handle_gap = +0.48 mm`, `inter-finger gap = +2.36 mm`, `ThumbRoll = 102.8°` (`17.0°` margin below SDK `119.75°` cap), `ThumbFlex = 59.2°–59.5°`.

### 2.2 Critical Physical Discovery: Bistable CoM Resting Pivot
- Nominal simulation mass in [`scene_ph2.py`](../../a32_ph2_screwdriver/scene_ph2.py) is `65 g` (`CoM = [0, 0, 130.9] mm`, `diaginertia = [1.55e-4, 1.55e-4, 8.0e-6] kg·m²`), whereas commercial PH2×100 mm screwdrivers typically weigh `75–115 g`.
- On the stable flat side (`Y`-down, `ry = 17.26 mm`), the handle's front bulge sits at **`z = 126.09 mm`** and rear bulge at **`z = 171.99 mm`**:
  - **Handle-heavy (`z_com > 126.09 mm`, e.g., nominal `130.9 mm`)**: rests nearly level on both handle bulges (`tilt = -0.42°`) with the blade tip hovering **`15.18 mm`** above the table.
  - **Blade-heavy (`z_com < 126.09 mm`, e.g., full-tang / heavy steel shaft)**: pitches forward onto the blade tip + front bulge (`tilt = +6.80°`, `+7.64°` on `X`-ridge) with the butt elevated.
- Because `z_com = 130.9 mm` is only `4.8 mm` behind the pivot, downward finger contact on the front handle induces **seesaw rocking**. Axial CoM DR **spans `[110.1, 150.1] mm` at nominal** (scaled per tool variant around each variant's front-bulge pivot `z_pivot' = 98·s_bl + 28.09·s_hl` mm) so the policy handles both equilibria and dynamic rocking.

### 2.3 Comprehensive Screwdriver Geometry, Physics DR & `≤ 4.0 N` Safety Envelope
Real shop screwdrivers differ substantially in handle diameter, handle length, shaft diameter, shaft length, mass, and balance point from the nominal PH2×100 mm CAD asset. At every episode reset, [`scene_reorient.py`](../../a32_screwdriver_reorient/scene_reorient.py) applies an exact orientation-preserving affine rescale to all 12 screwdriver convex collision hulls (`mesh_vert`, `mesh_normal`, `mesh_polynormal`, `bvh_aabb`, `geom_pos`, `geom_aabb`, `geom_rbound`) anchored at blade tip `z = 0` with a seamless collar join, coupled with physically consistent rigid-body inertia scaling and independent handle/blade surface friction — while keeping **zero privileged tool geometry/mass/CoM/friction leaked to the Actor** (`zero_priv_leakage_diff == 0.0`).

All servo gains, effort caps, and friction values below are **explicit simulation assumptions** (not factory-calibrated hardware specs) and are randomized broadly during RL training:

| Parameter | Nominal PH2 CAD | Training DR Range | Physical Backing & Notes |
| :--- | :---: | :---: | :--- |
| Handle diameter scale (`X, Y`) | `1.00×` (`33.9 × 31.6 mm` waist; `37.5 × 34.5 mm` max) | **`[0.75, 1.30]×`** (`23.7–44.0 mm` waist; `25.9–48.8 mm` max) | Comfortably inside `A3.2_v1.2` `70.09 mm` wide thumb–middle span (`+21 mm` margin at `1.30×`) |
| Handle length scale (`Z` above collar) | `1.00×` (`107.0 mm`) | **`[0.80, 1.25]×`** (`85.6–133.8 mm`) | Covers compact precision handles through full-size ergonomic handles |
| Shaft / blade diameter scale | `1.00×` (`Ø 6.0 mm`) | **`[0.75, 1.35]×`** (`Ø 4.5–8.1 mm`) | Covers PH1/precision shafts through heavy PH3 hex-bolster blades |
| Shaft / blade length scale | `1.00×` (`99.9 mm`) | **`[0.75, 1.35]×`** (`74.9–134.9 mm`) | Verified `≥ 50 mm` Stage 2 blade-tip clearance at `Δz_lift = +265 mm` (even OOD `1.38×` clears `≥ 46 mm`) |
| Tool mass | `0.065 kg` | **`[0.040, 0.140] kg`** | `≤ 4.0 N` grip analysis: at `0.140 kg` (`W = 1.37 N`) and low `μ = 0.55`, static lift needs `≥ 1.25 N` bilateral normal force plus `≤ 2.5 N`/finger for `35 mm` CoM lever torque — feasible under `4.0 N`/finger |
| Tool axial CoM `z_com` | `130.9 mm` (`+4.81 mm` behind pivot) | **`z_pivot' + [-16, +24] mm × s_hl`** (`[110.1, 150.1] mm` nominal) | Spans each variant's scaled bistable front-bulge pivot `z_pivot' = 98·s_bl + 28.09·s_hl` mm |
| Rigid-body diagonal inertia | `[1.55e-4, 1.55e-4, 8.0e-6] kg·m²` | Coupled to `mass × (s_L², s_R²)` × **`[0.85, 1.15]`** jitter | Preserves strict rigid-body triangle inequality (`I_xx + I_yy ≥ I_zz`) |
| Handle / blade / hand / table `μ` | `1.0 / 0.35 / 1.0 / 0.55` | **`[0.55, 1.45]` / `[0.19, 0.67]` / `[0.65, 1.35]` / `[0.30, 0.91]`** | Handle and steel shaft randomized independently (dry/oily elastomer vs. polished steel) |
| Initial tabletop yaw / XY error | `0°` / `0 mm` | `±10°` yaw, `±6 mm` XY (reset sweep verified to `±12°`, `±8 mm`) | Realistic wrist-camera / fixture pose error; `STAGE1_PREAPPROACH_Z_M = 55 mm` clears `1.33×` handles |
| Hand compliant PD (`kp`, `kd`, effort, slew) | `3.0 Nm/rad`, `0.14`, `0.32 Nm`, `4.5 rad/s` | `±25%` per episode | Targets **`≤ 4.0 N`** gentle per-finger contact force (`a32_knob_sim2real` profile) |
| Hand/wrist gravity compensation | `gravcomp = 1.0` (hand + wrist supports only) | Fixed (`screwdriver` has **full `-9.81 m/s²` gravity**) | Matches `a32_knob_sim2real` & `a32_ph2_screwdriver` simulation convention |
| Control / obs latency & noise | `50 Hz`, `20 ms` | `0–2` steps act delay, `0–1` obs delay, `q ± 0.005 rad`, `qd ± 0.08 rad/s` | Matches CAN/MIT servo loop jitter |

#### Held-Out OOD & In-Distribution Size Evaluation Buckets (`TOOL_SIZE_EVAL_BUCKETS`)
Every verification and certification run evaluates across 7 deterministic tool-size buckets on **both** `left` and `right` `A3.2_v1.2` hands (logged in `scene_meta.json` and `verify_reorient_report.json`):
- **`ood_small`** (`0.72 / 0.78 / 0.72 / 0.72`, `38 g`), **`small`** (`0.78 / 0.82 / 0.80 / 0.80`, `45 g`), **`nominal`** (`1.00×`, `65 g`), **`large`** (`1.25 / 1.20 / 1.30 / 1.30`, `125 g`), **`ood_large`** (`1.32 / 1.28 / 1.38 / 1.38`, `142 g`, blade-heavy), plus unseen aspect ratios **`slim_long`** (`0.76 / 1.22 / 0.78 / 1.32`, `75 g`, blade-heavy) and **`stubby_thick`** (`1.28 / 0.82 / 1.30 / 0.78`, `95 g`, handle-heavy).

### 2.4 Mandatory `2×2` Observation Modality Matrix & SDK `2.0.0` Tactile Roadmap
Verified directly on official `AGIMani/hand-models` (`A3.2_v1.2`, commit `fe708f94`) and `AGIMani/a3.2_cpp_sdk_v2` (`SDK 2.0.0`, `v2.0.0-docs-r3`):
- **Asset vs. SDK Gap**: The official `A3.2_v1.2` MJCF/URDF ships with **`0` built-in tactile sensors**, while `SDK 2.0.0` natively exposes **6 skin tactile slots (`kTouchSlotNum = 6`: 5 fingers + palm/slot 6)** via `kFunTouchData (0x04)`, `kFunTouchAck (0x05)`, `kFunTouchCmd (0x30)`, `Force (0x21)`, `Combined (0x22)`, `touch()`, `telemetrySnapshot()`, `sendTouch()`, and `zeroTouch()` (host-side 3 s max-baseline subtraction).
  - **Protocol Accuracy Note**: `setTouchIqFeed` (`FUN 0x12` / `CAN 0x212`) is **motor touch-key IQ feedforward**, **NOT** fingertip skin tactile, and is never conflated with skin tactile in this codebase.
- **Mandatory `2×2` Policy Retention Matrix (`left`/`right` × `no_tactile`/`with_tactile`)**:
  1. **`--obs-modality no_tactile` (`148D` Actor, `204D` Critic)**: 100% pure proprioception; runs immediately on current real `A3.2_v1.2` hands with zero tactile skins. Optional `--tactile-mode monitor` logs SDK 2.0.0 skin tactile readings passively (without crashing when absent) while keeping them strictly out of the Actor.
  2. **`--obs-modality with_tactile` (`172D` Actor = `148D` proprio + `24D` skin tactile proxy, `228D` Critic)**: Appends 6-slot `[normal_n/5.0, shear_n/3.0, contact_flag, valid_mask]` aligned to `kFunTouchData (0x04)` / `kTouchSlotNum = 6`. Trained under heavy hardware-calibration DR:
     - Per-slot gain **`0.5–2.0×`**, deadzone **`0.05–0.35 N`**, zero-baseline `zeroTouch()` residual drift **`±0.25 N`** + random walk, per-episode dead-slot mask (`p = 0.25`) + per-step packet dropout (`p = 0.06`), saturation **`6–12 N`**, `0–2` step latency, and strict **`NaN -> 0.0` + `valid_mask = 0`** sanitization.
  - Both modalities maintain **`zero_priv_leakage_diff == 0.0`** (privileged tool geometry/pose/mass/CoM/friction remain strictly Critic-only), are indexed atomically in `modality_2x2_manifest.json` backed by per-modality `dual_hand_manifest.json`, and are protected by a **strict bundle modality guard** in [`deploy_real_reorient.py`](../../a32_screwdriver_reorient/deploy_real_reorient.py) (rejecting mismatched `--obs-modality` or running a `with_tactile` bundle with `--tactile-mode off`).

### 2.5 Dual `left/` + `right/` Non-Mirroring Rule & `SDK 2.0.0` Hardware Contract
1. **SDK 2.0.0 Whole-Frame Rejection Guards**: `A3HandApi::setJointAnglesDeg(float[20])` rejects the **entire 20D frame** if any rotary joint exceeds `src/Stroke.cpp` limits:
   - `[0] JointThumbRoll`: `[0.0, 2.09 rad]` (`[0.0°, 119.75°]` — tighter than URDF `130.0°`!),
   - `[1] JointThumbFlex`: `[0.0, 1.74 rad]` (`[0.0°, 99.69°]` — tighter than URDF `100.0°`!),
   - `[5, 9, 13, 17]` 4-finger yaw: `[-20.0°, +20.0°]` (intersection of URDF `±20.0°` and SDK `±20.05°`),
   - `[18] JointPinkyPip`: SDK 2.0.0 `0–16.939022 mm` medium linkage (`[0°, 90°]`).
   - All Stage 1 & Stage 2 policy targets must be clamped strictly inside these safe bounds (with `1e-6 rad` inward float32 margin) before sim actuation and hardware export.
2. **Right-Hand Linkage Caveat**: SDK 2.0.0's built-in linear linkage table uses left-hand mechanism parameters; before energizing a physical right hand, verify right-hand slot/linkage mapping against the hardware delivery configuration.
3. **Dual `left/` + `right/` Policy Retention (No Silent Mirror Aliasing)**:
   - Even though isolated Stage 1+2 reorientation of a symmetric handle is geometrically palm-XZ mirror-symmetric (`0.0000 mm` pad symmetry verified), every release bundle **must retain separate `left/` and `right/` entries** in `dual_hand_manifest.json` (marking any untrained side honestly as `pending_retrain`).
   - Reason: the **terminal handoff into CW screwdriving** (`a32_ph2_screwdriver` / `a32_knob_sim2real`) is strictly **chiral** (mirroring a left-hand CW tightening policy onto the right hand yields right-hand **CCW unscrewing**). Independent left/right training ensures terminal finger phasing, abduction bias, and hardware linkage calibration match each hand's downstream CW tightening controller without silent chirality bugs.

### 2.6 Physical Failure Modes & Recovery Mechanisms
1. **Tabletop Roll-Away / Seesaw Tipping**: Pressing off-center on the oval handle rolls the tool away or rocks it around `z = 126.09 mm`. *Mitigation*: symmetric bilateral pre-closing (thumb + index/middle/ring simultaneously contact opposite flanks within `100 ms`), tabletop friction DR, and axial CoM DR `[115, 145] mm`.
2. **Premature Pitch → Blade-Tip Table Snag**: Pitching blade-down before `z_grip ≥ 185 mm` jams the blade into the table and ejects the handle. *Mitigation*: hard Stage 1→2 altitude gate (`z_wrist_lift ≥ 180 mm`) before Stage 2 pivot begins; abort + progress revocation on any Stage 2 blade-table contact.
3. **Mid-Air CoM Slip-Out During Pivot**: Gravity torque (`~0.085 kg × 9.81 × 0.03 m ≈ 0.025 N·m`) overcomes low-friction tripod pinch while rotating through horizontal. *Mitigation*: 4-digit cradle (index + middle + ring + thumb, ≥ 3 simultaneous belly-pad contacts during gait transitions) and soft-force reward band (`1.5–4.0 N`) preventing both zero-force drops and `> 4 N` over-squeezing.
4. **Fingernail / Dorsal Pinch or `ThumbRoll` Saturation**: Unconstrained RL exploits fingernail edges or pins `ThumbRoll` at `119.75°`. *Mitigation*: retain all 24 collision hulls intact, reward verified `tip_sensor_pad_skin` belly-pad contact zones, and penalize `ThumbRoll > 112°` (`1.95 rad`) to preserve `≥ 7.5°` hardware margin.
5. **Axial Drift Outside Operating Grip Band**: Tool ends vertical (`θ_axis < 5°`) but grasped near the butt (`z_tool > 175 mm`) or blade collar (`z_tool < 115 mm`), breaking handoff to `a32_ph2_screwdriver`. *Mitigation*: explicit axial grip-band term in Stage 2 reward and handoff gate (`z_grip_tool ∈ [132, 160] mm`).

---

## 3. Physics Anti-Cheat Contract

Every simulation scene, RL worker, and evaluation run for Demo 1 must pass these non-negotiable assertions (matching [`a32_ph2_screwdriver/env_ph2.py`](../../a32_ph2_screwdriver/env_ph2.py) and `a32_knob_sim2real`):

- **Free 6-DoF Tool Rigid Body**: `screwdriver` owns exactly one `freejoint`; **zero** hand-tool or world-tool welds (`eq_active == 0`), **zero** tool actuators, **zero** external forces/torques (`qfrc_applied == 0`, `xfrc_applied == 0` outside explicitly logged disturbance tests), and **zero** direct tool `qpos` mutation during `step()`.
- **Intact Hand Collision & Self-Collision**: Keep all 24 `A3.2_v1.2` convex collision hulls (including fingernails/dorsal shells), `rigid_gap = 0.0`, and full hand self-collision enabled (excluding only parent-child joint pairs and the 5 documented co-located biaxial knuckle-carrier pairs `palm_link <-> {thumb_metacarpal_link, {index,middle,ring,little}_proximal_phalanx_link}` logged in `scene_meta.json`). Hand/wrist support links use `gravcomp = 1.0` (matching `a32_knob_sim2real` / `a32_ph2_screwdriver`), while the free 6-DoF screwdriver always experiences full `-9.81 m/s²` gravity.
- **Strict Wrist Accounting**: `wrist_yaw` does not exist in the MJCF (`0.0°` everywhere) and Stage 1 `wrist_pitch` is projected strictly horizontal (`|axis_z| < 1e-9`). Stage 1 exposes only bounded `(wrist_z, wrist_pitch)`; Stage 2 locks wrist targets frozen (`nu = 20` fingers only).
- **Mandatory Negative Controls**:
  1. *Gravity Drop Control* (`2.0 s`, open hand): screwdriver falls freely under `-9.81 m/s²` onto tabletop and settles passively (verifies zero phantom lift/weld).
  2. *Zero-Torque / Open-Hand Control* (`2.0 s`, zero finger effort): zero upward lift, zero spontaneous reorientation (`Δθ < 1°`).
  3. *Open-Loop Exact Replay*: replaying recorded 20D joint command tape reproduces `max_q_err = 0.0`, `max_tool_pose_err = 0.0`.
- **Failure Progress Revocation**: Any tool drop, blade-table snag during Stage 2, sustained over-force (`> 12 N`), or numerical warning immediately terminates the episode and revokes all previously accumulated positive stage reward (`r_term = -pos_progress_earned - 25.0`).

---

## 4. Observation, Action, Reward & Handoff Interface

### 4.1 Asymmetric Actor-Critic Observations & 50 Hz Actions
- **Action Space (`50 Hz`, `physics_dt = 0.0005 s`, `control_substeps = 40`)**:
  - `20D` smoothed residual/delta position targets on `a3::Joint`, slew-limited (`≤ 4.5 rad/s`) and clamped strictly inside `SDK 2.0.0` safe bounds.
  - Stage 1 wrist lift/pitch follows a smooth, bounded, low-DoF arm schedule (or gated 2D `(Δz, Δpitch)` command during Stage 1 only, frozen in Stage 2).
- **Actor Observation (Non-Privileged, Deployable — `2×2` Modalities)**:
  - **`--obs-modality no_tactile` (`148D`)**: 100% pure proprioception (`q`, `qd`, `q_err`, `q_cmd`, `prev_act`, `prev_prev_act`, `q_delta` = `140D`, plus `8D` stage/wrist-encoder/wrist-cmd/lift-progress/clock scalars — ZERO tool pose, geometry, mass, CoM, friction, or ground-truth contacts).
  - **`--obs-modality with_tactile` (`172D`)**: `148D` proprioception + `24D` 6-slot SDK `2.0.0` skin tactile proxy (`[normal_n/5.0, shear_n/3.0, contact_flag, valid_mask]` across `kTouchSlotNum = 6` slots: 5 fingers + palm/slot 6; aligned to `kFunTouchData 0x04 / touch() / zeroTouch()`, strictly NOT `setTouchIqFeed` CAN `0x212`, trained with heavy gain `0.5–2.0×`, deadzone, drift, dead-slot/step dropout, saturation, latency, and `NaN -> 0.0` + `valid_mask = 0` DR).
- **Critic Observation (Privileged, Training-Only — `+56D` → `204D` / `228D`)**:
  - Actor obs (`148D` or `172D`) + `56D` privileged state: `8D` tool pose/axis/blade-tip height, `6D` tool 6D twist, `14D` per-finger belly-pad forces/contacts/grip-Z/contact-counts, `15D` distal pad vectors in tool-waist frame, and `13D` physical/geometry DR parameters (4-axis tool scales, mass, scaled CoM offset from pivot, inertia jitter, handle/blade/hand/table friction, PD/effort scales). Verified `zero_priv_leakage_diff == 0.0` across both modalities.

### 4.2 Reward & `a32_ph2_screwdriver` Handoff Metric
- **Stage 1 Dense Reward**: pre-grasp alignment → bilateral opposing belly-pad capture → vertical clearance lift (`z_com` toward `z_lift_target`), minus over-force penalty (`max(0, F_i - 4.0 N)²`), table-collision penalty, and action jerk penalty.
- **Stage 2 Dense Reward**:
  - Axial alignment progress `Δ(cos θ_axis)` toward world `-Z` (blade down),
  - Axial grip-band centering `exp(-((z_grip_tool - 146 mm) / 15 mm)²)` toward the `a32_ph2_screwdriver` ergonomic waist,
  - Belly-pad contact quality bonus (≥ 3 opposing digits inside authored `tip_sensor_pad_skin` zones, thumb opposed to index/middle/ring),
  - Gentle force regularization (`F_i ≤ 4.0 N` soft cap), `ThumbRoll` SDK-margin regularization (`< 112°`), and smoothness penalty.
- **Formal Handoff Success Gate (Handoff → `a32_ph2_screwdriver`)**:
  An episode passes handoff iff all 5 conditions hold continuously for **`≥ 0.50 s` (`25` consecutive 50 Hz steps)** with frozen wrist:
  1. **Axial alignment**: `θ_axis(tool_-Z, world_-Z) ≤ 5.0°`.
  2. **Grip band**: mean finger contact height `z_grip_tool ∈ [132, 160] mm` (`thumb` in `[150, 180] mm`, `index/middle/ring` in `[125, 150] mm`).
  3. **Belly-pad quality**: `≥ 3` opposing digits (thumb + at least 2 of index/middle/ring) on valid belly-pad zones; zero fingernail/dorsal-only pinch.
  4. **Force & SDK safety**: peak per-finger normal force `≤ 4.0 N` during hold (and `≤ 8.0 N` transient peak during pivot); 100% of 20D commands pass strict `SDK 2.0.0` rotary bounds (`0` rejections).
  5. **Quiescent stability**: `‖v_tool‖ < 0.015 m/s`, `‖ω_tool‖ < 0.25 rad/s`, blade tip clearance `≥ 40 mm` above tabletop.

---

## 5. Real-Robot Deployment & Arm-Wrist Interface Checklist

Real-hardware deployment runs through [`a32_screwdriver_reorient/deploy_real_reorient.py`](../../a32_screwdriver_reorient/deploy_real_reorient.py) (zero PyTorch/SB3/Newton/MuJoCo runtime dependency; pure Python 3 + NumPy + [`a32_knob_sim2real/sdk_v2.py`](../../a32_knob_sim2real/sdk_v2.py)):

1. **Strict `A3.2_v1.2` + `SDK 2.0.0` Contract**: Rejects any legacy `1204` or SDK `1.x` bundle; validates `export_manifest.json` `zero_priv_leakage_diff == 0.0`, `dual_hand_manifest.json` / `modality_2x2_manifest.json` SHA-256 digests, and enforces `rad_to_sdk2_deg(q, strict=True)` (`0` whole-frame rotary rejections) on every 50 Hz command and safe-release ramp step.
2. **Bundle Modality Guard**: Pass `--obs-modality no_tactile` (with `--tactile-mode off|monitor`) or `--obs-modality with_tactile` (requires `--tactile-mode monitor`, invoking `zeroTouch()` if skin sensors are attached and sanitizing missing/corrupted channels via `NaN -> 0.0` + `valid_mask = 0`). Mismatched modality/bundle combinations abort immediately before energizing actuators.
3. **Stage 1 Arm-Wrist Handoff Interface**:
   - Arm controller must supply `(wrist_z_m, wrist_pitch_rad, wrist_yaw_rad)` feedback at 50 Hz.
   - `Stage1WristHandoffContract` enforces `wrist_z ∈ [-0.020, 0.300] m`, `wrist_pitch ∈ [-0.200, 0.800] rad` around a strictly horizontal axis (`|axis_z| < 1e-9`), **`|wrist_yaw| ≤ 1e-4 rad` hard abort**, pure-proprioception capture-to-lift transition (dwell + encoder residual), and permanent **Stage 2 wrist freeze** (`dz ≤ 5 mm`, `Δpitch ≤ 0.03 rad`).
4. **Hardware Safety Gates**:
   - External E-stop latch (`trigger_estop`), non-finite sensor watchdog, sustained tracking-error abort (`max > 0.35 rad` or `rms > 0.22 rad` for `0.40 s`), peak over-torque abort (`> 0.48 Nm`), skin over-force abort (`> 12.0 N` peak or `> 6.0 N` sustained `0.20 s`), and smooth C¹ cosine startup & safe-release ramps (`safe_release_ramp_sdk2_deg`).
5. **Right-Hand Linear Linkage Hardware Guard**: Live execution on `--hand-side right` refuses to start unless `--ack-right-hand-linkage` is explicitly passed after verifying right-hand linear linkage calibration against the physical hand's delivery config.

---

## 6. Phased Validation Ladder

| Phase | Gate & Compute | Mandatory Exit Criteria |
| :---: | :--- | :--- |
| **Phase 0 (Done)** | Static asset, workspace & hygiene audit (CPU, `< 5 s`) | [`audit_feasibility.py`](../../a32_screwdriver_reorient/audit_feasibility.py) passes: PH2 SHA-256 + 25 hulls verified, `A3.2_v1.2` left+right `0.0 mm` mirror symmetry, zero-penetration Stage 1 & 2 IK within SDK 2.0.0 bounds, zero hygiene violations. |
| **Phase 1 (Done)** | CPU MJCF/Newton scene, multi-size DR & negative controls (Slurm CPU `--gres=none`, `< 2 min`) | [`scene_reorient.py`](../../a32_screwdriver_reorient/scene_reorient.py) + [`verify_reorient.py`](../../a32_screwdriver_reorient/verify_reorient.py) pass on `left` & `right`: Stage 1+2 & Stage 2 gravity-drop controls, 200-sample knuckle self-collision sweep, CoM DR `[110, 150] mm` clearance, all 7 multi-size DR buckets (`ood_small`..`ood_large`), Stage 1→2 height continuity (`Δz = +265 mm`, pad `Z ≥ 200 mm`), open-loop exact replay, belly-pad contact handoff, and SDK 2.0.0 strict round-trip. |
| **Phase 2 (CPU Verified)** | Asymmetric PPO `2×2` stack + SDK `2.0.0` deploy dry-run (CPU-only `--gres=none`, `--device cpu`) | [`rl_worker_reorient.py`](../../a32_screwdriver_reorient/rl_worker_reorient.py) + [`train_reorient_ppo.py`](../../a32_screwdriver_reorient/train_reorient_ppo.py) (persistent worker stderr logs, zero `PIPE`) + [`deploy_real_reorient.py`](../../a32_screwdriver_reorient/deploy_real_reorient.py) verified across all `2×2` cells (`left`/`right` × `no_tactile`/`with_tactile`): non-zero PPO gradient update, `0.0` save/reload discrepancy, `0.0` privileged leakage, `0` SDK 2.0.0 rotary rejections in `--dry-run`, and strict modality/safety guards. |
| **Phase 3** | Stage 1+2 RL training & held-out OOD certification (Slurm CPU-only `--gres=none` via `run_train_cpu.sbatch`) | Train dedicated `2×2` policies (`left`/`right` × `no_tactile`/`with_tactile`) across full geometry/mass/CoM/friction/PD/tactile DR (small `256×256` MLP + CPU Newton rollouts run on `--gres=none` CPU without hogging GPUs); certify `≥ 90%` held-out handoff gate pass rate across `small`/`nominal`/`large` OOD buckets, `0.0` open-loop exact replay error, `1.0x` OSMesa dual-view video inspection, and closed-loop handoff smoke into `a32_ph2_screwdriver`. |
| **Phase 4** | Real-robot pre-flight & SDK 2.0.0 deployment | Dry-run 50 Hz NumPy Actor through `deploy_real_reorient.py --dry-run` (0 whole-frame rotary rejections), verify right-hand linear linkage delivery calibration (`--ack-right-hand-linkage`) before energizing right hand, run benchtop D405 pose-accuracy test (`< 5 mm` / `< 5°`), and validate `≤ 4.0 N` contact compliance with E-stop gate. |

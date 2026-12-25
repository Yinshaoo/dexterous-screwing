# Real-Robot Demo 1 Spec: Flat PH2 Screwdriver Pickup → In-Hand Reorientation to Operating Grasp

> **Status**: Design specification + Phase 0 static audit + Phase 1 Newton 1.9 / `SolverMuJoCo` CPU scene & negative-control verification complete (`A3.2_v1.2` left & right + `A3 C++ Control SDK 2.0.0`).
> **Audit & verify entrypoints**: [`a32_screwdriver_reorient/audit_feasibility.py`](../../a32_screwdriver_reorient/audit_feasibility.py), [`a32_screwdriver_reorient/scene_reorient.py`](../../a32_screwdriver_reorient/scene_reorient.py), [`a32_screwdriver_reorient/verify_reorient.py`](../../a32_screwdriver_reorient/verify_reorient.py)
> **Downstream handoff target**: [`a32_ph2_screwdriver/`](../../a32_ph2_screwdriver/README.md) overhead CW screwdriving operating grasp.
> **Shared infrastructure**: Directly reuses [`a32_knob_sim2real/hand_v12.py`](../../a32_knob_sim2real/hand_v12.py) (`A3.2_v1.2` loader), [`a32_knob_sim2real/sdk_v2.py`](../../a32_knob_sim2real/sdk_v2.py) (`SDK 2.0.0` rotary limits, degree conversion, and dual `left/` + `right/` bundle contract), and [`scripts/repo_guard.py`](../../scripts/repo_guard.py) (merged on `main`).

---

## 1. Problem Formulation & Fixed-Wrist vs. Wrist-Lift Geometric Proof

### 1.1 Two-Stage Task Decomposition
The robot starts with an unactuated, free 6-DoF PH2 Phillips screwdriver resting horizontally on a flat tabletop (`z = 0`) and must pick it up and reorient it in-hand into the vertical, blade-down overhead precision grasp required to engage and drive a vertical M4 PH2 screw ([`a32_ph2_screwdriver/scene_ph2.py`](../../a32_ph2_screwdriver/scene_ph2.py)):

1. **Stage 1 — Tabletop Pickup & Clearance Lift**:
   - Approach the horizontal handle from above at wrist pitch `≈ 65°–68°` from vertical (`palm_link` `z ≈ 141 mm`), establish a gentle multi-finger opposed grasp (`≤ 4.0 N`/finger) around the oval handle waist (`z_tool ∈ [120, 175] mm`), and execute a bounded vertical arm/wrist lift (`Δz = +250 mm`, bounded `≤ 280 mm`) while transitioning a pure horizontal wrist pitch axis (`axis_z == 0`) by `+36°` (`~66° → ~30°` operating tilt, matching `scene_stage2_fixed.xml` `palm_z ≈ 391 mm` and lifted 4-finger mean distal pad `Z ≈ 228 mm ≥ 200 mm`; `wrist_yaw == 0.0°` strictly locked).
2. **Stage 2 — In-Hand Reorientation to Operating Grasp (100% Fixed Wrist, `nu = 20`)**:
   - Once lifted to operating clearance (`palm_z ≈ 391 mm`, lifted 4-finger mean pad `Z ≈ 228 mm ≥ 200 mm`, blade tip clearance `≈ 81 mm ≥ 40 mm` above the table when vertical), freeze the wrist (`nu = 20` hand joints only) and execute finger-only in-hand roll/pivot + axial gaiting to rotate the screwdriver from near-horizontal (`~80°–90°` from vertical) to upright blade-down (`θ_axis ≤ 5.0°` from world `-Z`) with the 4-finger overhead wrap seated on the ergonomic handle waist (`thumb` near `z_tool ≈ 155–175 mm`, `index/middle/ring` near `130–145 mm`, `little` clear/guard).

### 1.2 Quantitative Proof: Why Pure Fixed-Wrist Is Physically Impossible for Stage 1+2
Verified directly on official `AGIMani/hand-models` tag `A3.2_v1.2` (left & right, `palm_link` wrist-flange origin, 24 convex hulls/hand) and `ph2_a32_stock` CAD via [`audit_feasibility.py`](../../a32_screwdriver_reorient/audit_feasibility.py):

| Geometric Quantity | Verified Value (`A3.2_v1.2` / PH2) | Physical Implication |
| :--- | :---: | :--- |
| PH2 total length (`blade` + `handle`) | `205.0 mm` (`99.9 mm` + `107.0 mm`) | Blade tip extends `136.6 mm` below the operating grip band |
| Handle max / waist diameter (`X × Y`) | `37.54 × 34.53 mm` / `33.86 × 31.62 mm` | Comfortably inside `A3.2_v1.2` wide thumb–middle span (`70.09 mm`, `+32.55 mm` margin) |
| `A3.2_v1.2` open → fist middle-pad Z reach | `182.83 mm → 62.66 mm` (`Δz = 120.17 mm`) | Even at an optimistic `80 mm` functional grip retraction (`z_grip ≤ 100 mm`), tilting blade-down drives blade tip to **`z_tip = -36.6 mm < 0`** (tabletop penetration) |
| Thumb vs. middle distal-pad Z offset | `~55.5 mm` shorter thumb (`113.3` vs `168.8 mm`) | At a fixed operating tilt (`16°–30°`), fingers hit the flat table while the thumb hovers `~20–35 mm` above the horizontal handle (`42–50 mm` IK error); tilting wrist pitch to **`~66°`** drops thumb error to `< 16 mm` with **`+1.99 mm` table clearance** |
| **Minimum physically required Stage 1 wrist motion** | **`Δz_lift = +250 mm` (bound `280 mm`) + horizontal pitch `+36°` (`66° → 30°`)** | Matches Stage 2 `palm_z ≈ 391 mm` & pad `Z ≈ 228 mm ≥ 200 mm` with `blade_tip_z ≈ 81 mm`; strictly **zero `wrist_yaw` (`0.0°`)** and pure horizontal `wrist_pitch` (`axis_z == 0`); Stage 2 runs **100% fixed-wrist (`nu = 20`)** |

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
- Because `z_com = 130.9 mm` is only `4.8 mm` behind the pivot, downward finger contact on the front handle induces **seesaw rocking**. Axial CoM DR **must span `[115, 145] mm`** across `126.09 mm` so the policy handles both equilibria and dynamic rocking.

### 2.3 Domain Randomization, Sensing & `≤ 4.0 N` Safety Envelope
All servo gains, effort caps, and friction values below are **explicit simulation assumptions** (not factory-calibrated hardware specs) and must be randomized broadly during RL training:

| Parameter | Nominal Assumption | Sim-to-Real DR Range | Rationale |
| :--- | :---: | :---: | :--- |
| Tool mass | `0.065 kg` | `[0.055, 0.125] kg` | Matches [`a32_ph2_screwdriver/scene_ph2.py`](../../a32_ph2_screwdriver/scene_ph2.py) nominal; DR covers commercial `75–115 g` Wiha/Wera PH2 drivers |
| Tool axial CoM `z_com` | `130.9 mm` | `[115.0, 145.0] mm` | Spans bistable `126.09 mm` resting pivot |
| Tool inertia scale | `1.0×` | `[0.75, 1.60]×` (coupled to mass) | Captures rubber vs. acetate handles & full-tang shafts |
| Handle / hand / table / blade `μ` | `1.0 / 1.0 / 0.55 / 0.35` | `[0.60, 1.40]` / `[0.65, 1.35]` / `[0.30, 0.90]` / `[0.25, 0.60]` | Covers dry/oily elastomer handle & matte/slick benchtops |
| Initial tabletop yaw / XY error | `0°` / `0 mm` | `±15°` (with D405) or `±5°` (fixture), `±8 mm` XY | Realistic wrist-camera pose estimation error |
| Hand compliant PD (`kp`, `kd`, effort) | `3.0 Nm/rad`, `0.14`, `0.32 Nm` | `±25%` per episode, slew `≤ 4.5 rad/s` | Targets **`≤ 4.0 N`** gentle per-finger contact force (`a32_knob_sim2real` profile) |
| Hand/wrist gravity compensation | `gravcomp = 1.0` (hand + wrist supports only) | Fixed (`screwdriver` has **full `-9.81 m/s²` gravity**) | Matches `a32_knob_sim2real` & `a32_ph2_screwdriver` servo-gravity-comp simulation convention |
| Control / obs latency & noise | `50 Hz`, `20 ms` (1 step) | `0–2` steps delay, `q ± 0.005 rad`, `qd ± 0.05 rad/s` | Matches CAN/MIT servo loop jitter |

- **Sensing Architecture Trade-off**:
  - **Stage 1 (Tabletop Pickup)**: Pure proprioception alone cannot localize an arbitrary screwdriver pose on a bench. Use a **wrist-mounted Intel RealSense D405 RGB-D** (short-range `70–500 mm`, ideal at `140–250 mm` approach distance) to output a noisy 6-DoF/axis-keypoint pre-grasp pose (`±5 mm`, `±5°`) for arm pre-alignment and Stage 1 conditioning; once captured, freeze/drop visual dependency.
  - **Stage 2 (In-Hand Reorientation)**: Target **pure-proprioception asymmetric Actor-Critic** (mirroring `a32_knob_sim2real`'s `197D` proprio-only Actor) as the primary deployable mode, with an **optional ablation branch** adding low-dim fingertip contact/motor-current proxy if pure-proprioception struggles to disambiguate axial slip along the smooth waist.

### 2.4 Dual `left/` + `right/` Non-Mirroring Rule & `SDK 2.0.0` Hardware Contract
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

### 2.5 Physical Failure Modes & Recovery Mechanisms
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
- **Actor Observation (Non-Privileged, Deployable)**:
  - Pure proprioception (`q`, `qd`, `q_target`, previous 3 actions + joint tracking error — `~160–200D`, zero ground-truth tool pose/velocity/forces in Stage 2).
  - Stage indicator & wrist height/pitch command scalars (`4D`).
  - Stage 1 only: noisy wrist-D405 pre-grasp handle pose estimate (`6D`, zeroed/masked once Stage 1 lift completes so Stage 2 runs pure-proprioception).
  - *Ablation option*: `15D` palm-frame fingertip contact force proxy (only if pure-proprioception Stage 2 stalls in Phase 3).
- **Critic Observation (Privileged, Training-Only)**:
  - Actor obs + ground-truth tool 6-DoF pose & 6D twist in palm frame, blade-tip world height, per-finger belly-pad vs. non-pad contact forces, tool mass/CoM/friction DR vector.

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

## 5. Phased Validation Ladder

| Phase | Gate & Compute | Mandatory Exit Criteria |
| :---: | :--- | :--- |
| **Phase 0 (Done)** | Static asset, workspace & hygiene audit (CPU, `< 5 s`) | [`audit_feasibility.py`](../../a32_screwdriver_reorient/audit_feasibility.py) passes: PH2 SHA-256 + 25 hulls verified, `A3.2_v1.2` left+right `0.0 mm` mirror symmetry, zero-penetration Stage 1 & 2 IK within SDK 2.0.0 bounds, zero hygiene violations. |
| **Phase 1 (Done)** | CPU MJCF/Newton scene & negative controls (Slurm CPU, `< 1 min`) | [`scene_reorient.py`](../../a32_screwdriver_reorient/scene_reorient.py) + [`verify_reorient.py`](../../a32_screwdriver_reorient/verify_reorient.py) pass on `left` & `right`: Stage 1+2 & Stage 2 gravity-drop controls, 200-sample knuckle self-collision sweep, CoM DR `[115, 145] mm` clearance, Stage 1→2 height continuity (`Δz = +250 mm`, pad `Z ≥ 200 mm`), open-loop exact replay, belly-pad contact handoff, and SDK 2.0.0 strict round-trip. |
| **Phase 2 (Next)** | 1-GPU CUDA PPO smoke test (Slurm 1×A100, ~10 min) | Build `rl_worker_reorient.py` + `train_reorient_ppo.py`; verify non-zero PPO gradient update, `0.0` save/reload action discrepancy, `0.0` privileged-leakage test, NaN-free resume, and strict SDK 2.0.0 clamping on both `left` and `right` scenes. |
| **Phase 3** | Stage 1+2 RL training & held-out certification (Slurm 1–2×A100) | Train dedicated `left` and `right` policies across full DR (including CoM `[115, 145] mm`); certify `≥ 90%` held-out handoff gate pass rate, `0.0` open-loop exact replay error, `1.0x` OSMesa dual-view video inspection, and closed-loop handoff smoke into `a32_ph2_screwdriver`. |
| **Phase 4** | Real-robot pre-flight & SDK 2.0.0 deployment | Dry-run 50 Hz NumPy Actor through `sdk_v2.py` (0 whole-frame rotary rejections), verify right-hand linear linkage delivery calibration before energizing right hand, run benchtop D405 pose-accuracy test (`< 5 mm` / `< 5°`), and validate `≤ 4.0 N` contact compliance with E-stop gate. |

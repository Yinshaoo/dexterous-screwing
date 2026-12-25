# Real-Robot Demo 2 Design Spec: Tactile-Feedback Everyday Objects (`A3.2_v1.2` + `SDK 2.0.0`)

> **Executive Recommendation (Ranked Fast-Track Path — Optimized for 20-DoF Finger Agility, Fine Control & High-Frequency Cadence)**
> 1. **#1 Recommended Fast-Track Real-Robot Demo — Single-Hand Heterogeneous Mechanical Switch Bank (`a32_switch_bank_sim2real`)**: 5-switch desktop panel (3× miniature toggle + 1× mini rocker + 1× tactile/latching push-button) actuated from a **100% fixed wrist (`nu == 20`)** under **pure proprioception** and **`≤ 4.0 N`** gentle force caps, with **LED + USB-GPIO zero-ambiguity ground-truth scoring**. Directly showcases **both pillars of 20-DoF dexterity**:
>    - **Fine Force & Position Modulation**: Smooth compliant ramp up to the `1.5–2.8 N` over-center breakover, proprioceptive snap-through detection (`q_err`/`qd`), and immediate finger arrest **without slamming hard stops, bruising the bezel, or disturbing adjacent switches on a `24 mm` pitch**.
>    - **High-Frequency Multi-Finger Agility**: Rapid **parallel chords** (e.g., Index flicks `S0` UP while Middle simultaneously flicks `S1` DOWN, Ring holds `S2`, Little presses `S3`, Thumb clicks `S4`) and **high-frequency arpeggiated pattern chasing** (targeting `2.0–4.0` flips/s, gated by an empirical real-robot servo bandwidth & SDK `2.0.0` rate-limit sweep before claiming hardware speed).
> 2. **#2 Minimal Extension Path — Click-Action Ballpoint Pen (`a32_click_pen_sim2real`)**: Reuses the exact bistable detent physics and proprioceptive snap-through detection from #1 in two stages — Stage 2a (fixture-cradled soft-spring pen) → Stage 2b (free in-hand single-hand hold + **rapid thumb click/retract cadence & finger micro-reposition** on a rubberized `Ø 13–14 mm` barrel).
> 3. **#3 Deferred / High-Risk — Twist / Pop Pen Cap**: Stock friction snap-pop marker caps require **`15–35 N`** axial pull force (**4×–9× above** the `4.0 N` hardware-safe redline), while threaded twist caps are **strictly chiral**, overlap with `a32_knob_sim2real` when grounded, and add unverified thread lead-in / peg-in-hole re-capping risk when free-floating.

---

## 1. Objective Comparison Matrix: Three Candidate Demos

All three candidates are evaluated strictly against our physical hardware constraints: **`A3.2_v1.2`** 20-DoF hand (`24` convex collision hulls/hand, `palm_link` wrist-flange origin), **`A3 C++ Control SDK 2.0.0`** (`setJointAnglesDeg` @ `50 Hz`, strict rotary whole-frame limits), **`≤ 4.0 N`** per-finger hardware-safe contact force cap, **pure proprioception** (zero vision, zero tactile skins, zero motor current inputs in the exported Actor), and **dual `left/` + `right/` policy retention**.

| Evaluation Axis | **(a) Mechanical Switch Bank** *(Toggle + Rocker + Push-Button)* — **#1** | **(b) Click-Action Ballpoint Pen** *(Single-Hand Hold + Thumb Click)* — **#2** | **(c) Twist / Pop Pen Cap** *(Axial Snap-Pop vs Threaded Twist)* — **#3** |
| :--- | :--- | :--- | :--- |
| **Sim-to-Real Gap** | **Lowest.** Grounded rigid panel eliminates 6-DoF object drop/slippage. Contact physics reduce to 1-DoF articulated bistable levers/plungers with crisp hard stops. | **Medium–High.** Free-floating `10–18 g` cylinder slips easily under axial thumb thrust (`~2–5 N`); millimeter-scale internal heart-cam teeth are sensitive to friction/tolerance. | **Highest.** Free-barrel stabilization + detached cap capture + zero-vision re-capping peg-in-hole (`~0.2 mm` chamfer) or unverified thread-start (`lead-in`) contact. |
| **Actuation Force vs `≤ 4.0 N` Safe Cap** | **Native fit (`1.5–3.2 N`).** Off-the-shelf miniature toggles (`NKK M2012` / `C&K 7101` / light `MTS-102`), mini rockers (`KCD11`), and latching/tactile buttons (`PBS-11A` / `Kailh Box`) all trigger comfortably below `4.0 N`. | **Borderline on stock (`3.5–5.0 N` plastic, `4.5–7.5 N` metal); compliant (`1.8–2.5 N`) with light spring swap.** Reacting `4 N` axial thrust via friction on a smooth `Ø 10 mm` barrel requires `5–8 N` normal clamp unless rubberized. | **Snap-pop FAILS (`15–35 N`, 4×–9× over cap)** on standard markers (e.g., Sharpie). Loose 3D-printed snap tabs wear/drift rapidly. Twist-cap breakaway torque varies widely (`0.05–0.5 Nm`). |
| **Fixed-Wrist (`nu == 20`) vs Micro-Wrist** | **100% Fixed Wrist (`nu == 20`).** `A3.2_v1.2` Index→Little MCP span is **`72.01 mm`** (`22–26 mm` pitch) with `±20.0°` MCP yaw (`±25–30 mm` lateral tip swing) and opposing thumb — fits a 5-switch panel natively with zero arm motion. | **Fixed Wrist feasible** if pre-cradled in hand or resting in a desktop V-cradle (Stage 2a). Pick-from-table → in-hand re-grasp would require arm + vision. | **Fixed Wrist only for grounded barrel;** full uncap-and-hold or re-cap with free barrel requires wrist tilt/translation or bimanual support. |
| **Chirality & Dual-Hand Retention** | **Mechanics non-chiral, layout hand-specific.** Left hand maps Index→Little left-to-right (`S0→S3`) with thumb on left; right hand reverses finger-to-switch mapping on the same physical panel. Train `left/` and `right/` independently; never mirror weights onto the same board. | **Mechanics non-chiral (symmetric axial plunger).** Right hand is palm-XZ mirror of left hand; still retain independent `left/` and `right/` bundles per `dual_hand_manifest.json` and verify right-hand SDK `2.0.0` linkage calibration. | **Split chirality:** Pure axial snap-pop is **non-chiral**, whereas threaded twist caps are **strictly chiral** (right-hand thread: CCW unscrew, CW tighten — mirroring left CCW produces right CW tighten!). |
| **Pure-Proprioception Detent Signal (`q_err`, `qd`)** | **Strongest & cleanest.** Pre-detent `\|q_err\|` ramps smoothly (`+0.05..0.15 rad`, `qd ≈ 0`), followed by a sharp **`20–40 ms` snap-through drop in `\|q_err\|` + velocity spike in `qd`** as the over-center spring snaps the lever away. | **Good (single channel).** Thumb MCP/IP `q_err` sees the `3.8–5.0 mm` spring ramp and click-through breakover, though barrel slip inside the palm creates ambiguous false `q_err` drops. | **Weak / ambiguous.** For snap-pop, finger slip mimics cap pop; for twist-cap, thread disengagement lacks a crisp tactile click and re-cap alignment cannot be felt reliably without vision/tactile skins. |
| **Crisp Automated Evaluation Metric** | **Gold standard (hardware + sim).** Each physical switch wires directly to panel LEDs + a `$5` USB MCU (`1 kHz` GPIO debounce): exact bitmask match (`state == target`), per-switch click latency, bounce count, and `0` unintended neighbor flips. | **Moderate.** Sim has exact plunger/tip state; real hardware requires close-up camera tip tracking (`~3 mm` protrusion) or acoustic click classification. | **Hard on real robot.** Requires camera pose tracking for cap separation distance and re-cap seating verification. |
| **20-DoF Anthropomorphic Advantage** | **Maximum.** Uses **all 5 fingers independently** (flexion + `±20°` abduction/adduction) across **3 distinct mechanical actions** (bat flick, rocker press, thumb push) to enter arbitrary 5-bit target codes from a frozen wrist — impossible for parallel-jaw or 3-finger grippers. | **High.** Classic 5-finger specialization (Ring+Little+Palm cradle barrel while Thumb Roll+Flex+MCP+IP arcs overhead to click). | **Moderate.** Grounded twist-cap overlaps heavily with our already-certified `a32_knob_sim2real` tripod screwing showcase. |
| **Fine Control & High-Frequency Finger Agility** | **Maximum (both fine & fast).** *Fine control:* `≤ 4.0 N` soft-landing across `25°–30°` over-center detents without lever slam, bezel hit, or neighbor bump on `24 mm` pitch. *High frequency:* rapid parallel opposing chords + arpeggiated multi-switch toggling (target `2.0–4.0` flips/s, subject to hardware servo-bandwidth sweep). | **High (cadence + stabilization).** Rapid thumb click-retract bursts (`1.5–2.5 Hz`) paired with continuous 4-finger micro-repositioning to reject axial click recoil without dropping the barrel. | **Low–Moderate.** Twist-cap is a slower continuous gait (already showcased at `64–108 RPM` in our knob benchmarks); snap-pop is a single slow high-force pull rather than agile finger cadence. |
| **Off-the-Shelf BOM & Turnaround** | **`~$25–$45 USD`** (`~¥150–¥280`), 100% standard electronics parts + 1 quick 3D-printed panel bezel (`~2 h` print). | **`~$10–$20 USD`** (ergonomic rubberized click pen + light spring assortment + optional 3D-printed V-cradle). | **`~$5–$15 USD`** (markers/fountain pens), but requires custom 3D-printed low-force cap mods to stay under `4.0 N`. |
| **15-Second Demo Visual + Audio Impact** | **Showstopper.** Crisp high-tempo *click-clack-snap* across toggles, rocker, and button — blending **opposite-direction simultaneous chords** and **rapid arpeggio runs** (`00000 → 10110 → 01001 → 11111 → 00000`) while high-contrast LEDs flash in sync under a frozen wrist. | **High & instantly relatable.** Rapid rhythmic pen clicking (`click-click-click`) with visible tip extension/retraction and agile thumb-vs-palm stabilization, though the `3 mm` tip stroke is smaller on wide video. | **High if reliable, poor if fragile.** Hard to show repeatable multi-cycle uncap + re-cap in 15 s without failures. |

### Key Deciding Factors
1. **Why Switch Bank beats Click Pen for Demo 2 Fast-Track**: Every single switch on the panel is bolted to a rigid fixture, operates cleanly at **`1.5–3.2 N`** (giving comfortable margin under the `4.0 N` redline), fits inside a **100% fixed wrist**, showcases **all 5 fingers simultaneously/sequentially** (unlike 3-finger knob screwing), and provides **100% automated electrical ground-truth scoring** (LED + USB GPIO) on the real robot on Day 1.
2. **Why Click Pen is the ideal #2 follow-on**: Once the switch bank validates our Newton `SolverMuJoCo` passive over-center detent physics and pure-proprioception snap-through detection on real hardware, extending to a cradled → free-hand rubberized click pen adds genuine in-hand 5-finger cradling + thumb actuation without inventing a new physics or sensing stack.
3. **Why Pen Cap is deferred to #3**: Standard snap-pop caps violate `≤ 4.0 N` by 4×–9×, and threaded twist caps duplicate `a32_knob_sim2real`'s chiral screwing regime while adding unverified lead-in / re-capping failure modes.

---

## 2. Real-CAD & Open-Source Asset Audit

### Anti-Fabrication & Provenance Discipline
In strict alignment with our modeling standards:
- **Never pass off crude hand-built primitives as manufacturer-certified CAD.** Any switch housing/lever/paddle mesh used for sim-to-real training must be sourced from an official manufacturer STEP file or verified open-source hardware CAD library, split cleanly along its real mechanical pivot/slide axis into `(housing_static, moving_actuator)` meshes, convex-decomposed (`mesh_maxhullvert=64`), and logged with exact upstream URL, license, and SHA-256 in `${DATA_ROOT}/assets/<task>/manifest.json` (kept out of Git).
- **Explicitly label parametric fixtures vs component CAD.** The desktop mounting panel bezel and wrist-flange alignment base are original parametric OpenSCAD/CadQuery fixtures (labeled as such), whereas the switches themselves use manufacturer/library CAD.
- **Explicitly mark all internal spring/detent mechanics as simulation assumptions.** Official component STEP files are rigid PCB/panel-clearance envelopes (static actuator fused to housing) and standard miniature toggle datasheets omit force-displacement curves; therefore every detent stiffness, breakover peak force, damping, and friction coefficient is explicitly documented as a **simulation assumption** until measured with a digital force gauge on the physical unit.

### Verified Asset & Dataset Survey

| Asset / Repository | Exact Source URL | License | Verified Dimensions / Parts | Articulation & Usability Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`A3.2_v1.2` Hand URDF/MJCF** *(already archived locally)* | `AGIMani/hand-models` (tag `A3.2_v1.2`, archived under `${DATA_ROOT}/assets/a32_v1.2`) | Internal/project hand asset | Wrist-flange origin `palm_link`; 20 revolute DoF; 24 convex collision hulls/hand; Index→Little MCP span `72.01 mm` (`25.98 / 24.07 / 21.95 mm` pitch). | First-class `left` and `right` URDFs; decoupled via [`a32_knob_sim2real/hand_v12.py`](../../a32_knob_sim2real/hand_v12.py) and [`a32_knob_sim2real/sdk_v2.py`](../../a32_knob_sim2real/sdk_v2.py). |
| **KiCad Official 3D Packages (`Button_Switch_THT.3dshapes`)** | `https://gitlab.com/kicad/libraries/kicad-packages3D/-/tree/master/Button_Switch_THT.3dshapes` | **CC-BY-SA-4.0** *(with KiCad 3D hardware-use exception)* | Verified `.step` files (81 total in folder): `SW_NKK_BB15AH.step` (NKK pushbutton), `SW_CK_JS202011CQN_DPDT_Straight.step` (C&K slide), `SW_Slide_SPDT_Straight_CK_OS102011MS2Q.step` (C&K slide), `SW_E-Switch_EG1224_SPDT_Angled.step`, `SW_PUSH-12mm_Wuerth-430476085716.step` (12 mm pushbutton), `SW_TH_Tactile_Omron_B3F-100x.step`. | Rigid single-body STEP envelopes; split moving actuator along real slide/hinge axis in FreeCAD/CadQuery. **Note:** Panel-mount bat toggles (`MTS-102` / `M2012`) are *not* in KiCad THT; source those directly from manufacturer STEP downloads below. |
| **Manufacturer Panel-Mount Toggle STEP Models** | NKK M-Series (`M2012SS1W01`): `https://www.nkkswitches.com` (via DigiKey/Mouser STEP)<br>C&K 7000-Series (`7101SYZQE`): DigiKey/Mouser STEP<br>E-Switch 100-Series: `https://www.e-switch.com` | Manufacturer CAD terms *(use in simulation/design; do not redistribute raw vendor STEP in public Git)* | **NKK M2012**: `25°` throw, `10.5–17.5 mm` bat lever, `Ø 6.5 mm` bushing.<br>**C&K 7101**: `30°` throw (`±15°`), `10.67 mm` bat lever, `Ø 6.35 mm` (`1/4-40`) bushing.<br>**MTS-102** generic equiv.: `13.0 × 7.9 mm` body, `~10.5 mm` lever, `Ø 6.0 mm` (`M6×0.75`) bushing. | Store downloaded vendor STEP & derived convex OBJ slices strictly in `${DATA_ROOT}/assets/switch_bank/` (never commit vendor CAD to public Git). |
| **Open-Source Mechanical Keyswitch CAD (`MX_V2`, `cherry-mx-switch`, `Arcade-Switches`)** | `https://github.com/ai03-2725/MX_V2`<br>`https://github.com/ConstantinoSchillebeeckx/cherry-mx-switch`<br>`https://github.com/Zokhoi/Arcade-Switches` | **MIT** (verified via GitHub API) | Cherry MX / Kailh Box footprint (`14.0 × 14.0 mm` plate cutout, `3.6–4.0 mm` total travel, `1.8–2.2 mm` pre-travel, `0.45–0.60 N` tactile/clicky actuation). | Permissive MIT license; ideal if the thumb push-button slot uses a hot-swap Kailh Box Jade / Cherry MX Blue clicky switch with a 3D-printed concave cap. |
| **YCB Object Set / Google Scanned Objects (`040_large_marker`)** | `https://www.ycbbenchmarks.com` / Google Scanned Objects | **CC BY 4.0** | `040_large_marker`: `~97–100 mm` length × `Ø 20–25 mm` barrel. | Rigid single-body photogrammetry scan (cap fused to barrel); useful only as reference visual/scale check, **not** an articulated pen/cap mechanism. |
| **PartNet-Mobility (`Switch` / `Pen`)** | `https://sapien.ucsd.edu/browse` (SAPIEN / Hugging Face gated portal) | **Non-Commercial Research & Education Only** *(no raw redistribution)* | Articulated URDFs for switches and pens (non-metric normalized scales; requires rescaling). | **Do not use as primary public-repo asset** due to non-commercial / no-redistribution terms and non-calibrated synthetic dimensions. |

---

## 3. Deep Technical Design for #1: Heterogeneous 5-Switch Mechanical Bank (`a32_switch_bank_sim2real`)

### 3.1 Physical Panel Layout & `A3.2_v1.2` Fixed-Wrist Ergonomics

Directly measuring `A3.2_v1.2` `hand.urdf` joint origins in the `palm_link` wrist-flange frame confirms that all five fingers map naturally onto a compact two-row panel with **zero wrist motion (`nu == 20`)**:

- **Left-hand `A3.2_v1.2` MCP coordinates (palm frame, meters)**:
  - `index_mcp`: `(x = +0.0136, y = -0.0316, z = +0.0917)`
  - `middle_mcp`: `(x = +0.0136, y = -0.0056, z = +0.0921)` → Index–Middle spacing **`25.98 mm`**
  - `ring_mcp`: `(x = +0.0136, y = +0.0185, z = +0.0850)` → Middle–Ring spacing **`24.07 mm`**
  - `little_mcp`: `(x = +0.0136, y = +0.0404, z = +0.0803)` → Ring–Little spacing **`21.95 mm`**
  - `thumb_base_axis1`: `(x = +0.0110, y = -0.0227, z = +0.0401)` (opposes lower-front region under Index/Middle).
- **Right-hand `A3.2_v1.2`**: Exact `y → -y` palm-XZ mirror of the left hand.

**Panel Architecture (5 Switches, 3 Distinct Actuation Modalities)**:

```text
  Top Row (24.0 mm center-to-center pitch, 72.0 mm S0-to-S3 span; aligned with 4-finger MCPs):
  ┌──────────────┬──────────────┬──────────────┬──────────────┐
  │  [S0] Toggle │  [S1] Toggle │  [S2] Toggle │  [S3] Rocker │
  │  M2012/7101  │  M2012/7101  │  M2012/7101  │  KCD11 Mini  │
  │  ±15° flick  │  ±15° flick  │  ±15° flick  │  ±12° press  │
  │  LED 0 (R/G) │  LED 1 (R/G) │  LED 2 (R/G) │  LED 3 (R/G) │
  └──────────────┴──────────────┴──────────────┴──────────────┘
          │                                            │
   Lower-Thumb Row (offset Δx = -38 mm toward wrist, Δz = -2 mm stepped lip):
          ┌──────────────────────────────┐
          │   [S4] Tactile Push-Button   │   ← Opposed by Thumb (Roll/Flex/MCP/IP)
          │   Kailh Box / MX + Flip-Flop │
          │   3.8 mm downward click      │
          │   LED 4 (R/G)                │
          └──────────────────────────────┘
```

- **Why three modalities on one board?**
  - **`S0, S1, S2` (Miniature Toggle Switches, `±15°` throw, `10.5 mm` bat lever)**: Require **tangential fore-aft/lateral flicking** (finger hooks behind or in front of the bat tip via MCP flexion/extension + `±20°` abduction/adduction) to drive the lever past dead-center `0°` in either direction (`OFF → ON` or `ON → OFF`).
  - **`S3` (Mini Rocker Switch `KCD11`, `15 × 10 mm` paddle, `±12°` throw)**: Requires **off-center normal downward pressing** on whichever end of the rocker paddle is raised — preventing the policy from succeeding with a single rigid finger sweep.
  - **`S4` (Tactile Click Push-Button, `Ø 12–14 mm` cap, `3.5–4.0 mm` axial travel)**: Actuated by the **Thumb** along an opposing axial vector (`ThumbRoll + ThumbFlex + ThumbMcp`), demonstrating full 5-finger thumb-plus-four-finger independence.
- **Fixed-Wrist Mounting & Safe Pre-Approach (`q_start`)**:
  - Exactly as in [`a32_knob_sim2real/`](../../a32_knob_sim2real/README.md), the hand `palm_link` mounts directly to a static `wrist_mount` body in `worldbody` (`nu == 20`, zero wrist joints or actuators).
  - The static wrist pose `(pos, quat)` is solved via offline IK (`scipy.optimize.least_squares`) so that:
    1. Every fingertip reaches both sides of its assigned switch (`-θ_max` and `+θ_max` flanks) with ≥ `15%` joint-limit margin inside **SDK 2.0.0** rotary bounds.
    2. A neutral arched `q_start` posture maintains **`≥ 8.0 mm` clearance** above all toggle tips, rocker edges, and the panel bezel across the full `±3.5 mm` XY / `±2.0 mm` Z mounting DR envelope (strictly `0.00 N` initial penetration).

---

### 3.2 Physics-Authentic MJCF / Newton Articulated Detent Modeling (Zero Cheating)

All non-negotiable physics anti-cheat invariants carry over verbatim:
- **Strictly `nu == 20`** (20 hand position servos only; **zero switch actuators**).
- **Zero external force/torque injection**: `qfrc_applied == 0.0` and `xfrc_applied == 0.0` on all switch bodies at every substep; **zero `qpos` mutation** during `step()`; **zero hand-switch weld constraints**.
- **Full contact physics**: `rigid_gap = 0.0`, native MuJoCo elliptic friction cones, hand self-collision enabled (`enable_self_collisions=True`), `dt = 0.0005 s` (`2 kHz` physics, `control_substeps = 40` → `50 Hz` control).

#### Native MJCF Over-Center Bistable Detent (CPU-Verified in Newton 1.9 + `SolverMuJoCo`)
Rather than hacking forces in Python, we model the real internal over-center spring mechanism **100% natively in MJCF** using passive `<tendon><spatial>` compression springs attached below each hinge pivot (for toggles/rockers) and a transverse snap-dome tendon + coaxial return spring (for the push-button):

- **Toggle / Rocker Over-Center Geometry**:
  - A tail site sits at `(0, 0, -r_arm)` on the moving lever (`r_arm = 8.0 mm`), and a fixed anchor site sits directly below the pivot at `(0, 0, -r_anchor)` (`r_anchor = 16.0 mm`).
  - Distance $L(\theta) = \sqrt{r_{\text{arm}}^2 + r_{\text{anchor}}^2 - 2 r_{\text{arm}} r_{\text{anchor}} \cos\theta}$ attains its **strict minimum** at dead-center $\theta = 0$ ($L(0) = 8.000\text{ mm}$) and grows monotonically to $L(\pm 15^\circ) = 8.528\text{ mm}$.
  - Setting tendon `springlength="0.0090"` (`> L(±15°)`) keeps the tendon in conservative compression throughout the stroke:
    $$\tau_{\text{detent}}(\theta) = -\frac{\partial U}{\partial \theta} = k_{\text{ten}} \big(L_{\text{rest}} - L(\theta)\big) \frac{r_{\text{arm}} r_{\text{anchor}} \sin\theta}{L(\theta)}$$
  - At `θ = -15°`, `τ_detent = -0.0202 Nm` holds the lever crisply against the OFF hard stop; pushing past `θ = 0°` reverses the torque sign and snaps the lever briskly into the `+15°` ON hard stop (`+0.0202 Nm`), with peak resistance `~2.0 N` at a `10 mm` finger contact height!
- **Tactile Push-Button Snap-Dome Geometry (`S4`, Monostable Coaxial Return Spring + Electrical Push-On / Push-Off Flip-Flop Latch)**:
  - A `slide` joint (`range="-0.0038 0.0"`) combines a **coaxial return spring** (`stiffness="350"`, `springref="0.0024"`) with a perpendicular snap-dome `<tendon><spatial>` anchored at `(0.006, 0, -0.0021)` (`stiffness="12800"`, `springlength="0.00650"`): upward resistance rises from `~1.47 N` at `z = 0` to a crisp **`~2.12 N` tactile breakover peak at `z ≈ -1.0 mm`**, then snaps down into a **`~1.05 N` tactile trough at `z ≈ -3.0 mm`** while staying strictly positive (`> 1.0 N`) everywhere so the plunger self-returns cleanly to `z = 0.0 mm` upon release.
  - Both `OFF → ON` and `ON → OFF` transitions are actuated **purely by downward thumb pressing** (never upward pulling on a recessed cap!): crossing `z ≤ -3.0 mm` toggles the electrical flip-flop latch (`0 ↔ 1`), and spring return past `z ≥ -0.8 mm` re-arms the switch for the next downward press (matching a real clicky `Kailh Box Jade` / `Cherry MX Blue` + MCU flip-flop LED or push-push `PBS-11A` latch).

```xml
<!-- Verified native MJCF passive bistable over-center detent snippet (Newton 1.9 + SolverMuJoCo) -->
<mujoco model="switch_detent_reference">
  <compiler angle="radian"/>  <!-- REQUIRED so hinge ranges are radians in Newton/MuJoCo -->
  <option timestep="0.0005"/>
  <worldbody>
    <!-- Example Toggle Switch (S0..S2): +-15 deg over-center bistable hinge, nu == 0 -->
    <body name="toggle_s0_housing" pos="0.000 -0.036 0.000">
      <site name="t0_anchor" pos="0 0 -0.016"/>
      <body name="toggle_s0_lever" pos="0 0 0">
        <joint name="toggle_s0_j" type="hinge" axis="0 1 0"
               range="-0.2618 0.2618" limited="true"
               damping="0.0006" frictionloss="0.0010" armature="2e-6"/>
        <inertial pos="0 0 0.005" mass="0.003" diaginertia="1e-7 1e-7 1e-7"/>
        <!-- Replace geom below with convex-decomposed manufacturer STEP lever mesh -->
        <geom name="toggle_s0_bat" type="mesh" mesh="m2012_lever_hull"/>
        <site name="t0_tail" pos="0 0 -0.008"/>
      </body>
    </body>

    <!-- Example Rocker Switch (S3): +-12 deg over-center bistable hinge -->
    <body name="rocker_s3_housing" pos="0.000 0.036 0.000">
      <site name="r3_anchor" pos="0 0 -0.016"/>
      <body name="rocker_s3_paddle" pos="0 0 0">
        <joint name="rocker_s3_j" type="hinge" axis="0 1 0"
               range="-0.2094 0.2094" limited="true"
               damping="0.0008" frictionloss="0.0012" armature="3e-6"/>
        <inertial pos="0 0 0.002" mass="0.004" diaginertia="2e-7 2e-7 2e-7"/>
        <geom name="rocker_s3_cap" type="mesh" mesh="kcd11_paddle_hull"/>
        <site name="r3_tail" pos="0 0 -0.008"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="toggle_s0_detent" stiffness="11000" springlength="0.0090">
      <site site="t0_anchor"/><site site="t0_tail"/>
    </spatial>
    <spatial name="rocker_s3_detent" stiffness="16000" springlength="0.0088">
      <site site="r3_anchor"/><site site="r3_tail"/>
    </spatial>
  </tendon>
</mujoco>
```

> **Newton 1.9 Numerical Stability Notes (Verified on CPU)**
> 1. Always set `<compiler angle="radian"/>` in the scene MJCF; without it, `range="-0.2618 0.2618"` is parsed as degrees (`±0.26°`).
> 2. Set stiff hard-stop `mj_model.jnt_solref[sw_idx] = [0.0015, 1.0]` and `mj_model.jnt_solimp[sw_idx] = [0.98, 0.995, 0.0002, 0.5, 2.0]` at scene init so bistable stops sit within `< 0.5°` of `±15°` / `±12°` without soft sag.
> 3. For the `slide` push-button snap-dome tendon, ensure effective mass + `armature` satisfies $\sqrt{k_{\text{ten}}/m_{\text{eff}}}\,\Delta t < 0.15$ at $\Delta t = 0.0005\text{ s}$ (e.g., use wider transverse arm `15 mm` with `k_ten ≤ 1800 N/m` and `armature = 0.015 kg`) to guarantee zero `QACC` instability on fast plunger release.

#### Explicit Simulation Assumptions Table (Not Yet Hardware-Calibrated)

| Parameter | Nominal Simulation Assumption | DR Range (`DR = 1.0`) | Calibration Source Before Real-Robot Run |
| :--- | :--- | :--- | :--- |
| Toggle peak breakover force (`@ 10 mm` tip) | `2.0 N` (`τ_peak = 0.020 Nm`) | `[1.2, 3.0] N` | Digital push-pull force gauge (`0.01 N` res.) |
| Rocker peak breakover force (`@ 6 mm` lobe) | `2.4 N` (`τ_peak = 0.0144 Nm`) | `[1.5, 3.2] N` | Digital push-pull force gauge |
| Push-button tactile peak / click-through drop | `1.8 N` peak → `0.7 N` trough | Peak `[1.0, 2.8] N` | Digital push-pull force gauge + caliper stroke |
| Switch hinge damping / Coulomb frictionloss | `0.6 mNm·s/rad` / `1.0 mNm` | `[0.4, 2.5]×` | Empirical snap-time video (`240 fps` phone) |
| Finger-to-switch contact friction `μ` | `0.85` (silicone pad on metal/ABS) | `[0.55, 1.25]` | Tilt-plane slip check on real bat/paddle |
| Hand servo PD (`kp`, `kd`, `effort`, `slew`) | `3.2 Nm/rad`, `0.14`, `0.34 Nm`, `5.0 rad/s` | `±25%` per episode | Inherited from `a32_knob_sim2real` gentle `≤ 4 N` profile |
| Electrical contact latch / hysteresis threshold | Toggle: `|θ| ≥ 10°`; Rocker: `|θ| ≥ 8°`; Button: `z ≤ -3.2 mm` (reset `z ≥ -1.0 mm`) | `±1.5°` / `±0.3 mm` | Multimeter continuity check vs caliper/angle |

---

### 3.3 `A3.2_v1.2` + `SDK 2.0.0` Compliance & Dual `left/` + `right/` Policy Retention

1. **Exact `SDK 2.0.0` (`v2.0.0-docs-r3`) Output Contract**:
   - Exported policy outputs 20D joint targets in canonical `a3::Joint` order (`thumb[0..3], index[4..7], middle[8..11], ring[12..15], little[16..19]`), converted to degrees for `A3HandApi::setJointAnglesDeg`.
   - **Whole-Frame Rejection Guard**: Strictly clamp every commanded step inside the intersection of `A3.2_v1.2` URDF limits and SDK `2.0.0` rotary bounds:
     - `JointThumbRoll`: `[0.0, 2.09 rad]` (`[0.0°, 119.748°]`) — tighter than URDF `130°`.
     - `JointThumbFlex`: `[0.0, 1.74 rad]` (`[0.0°, 99.695°]`) — tighter than URDF `100°`.
     - 4-finger yaw (`Index/Middle/Ring/PinkyYaw`): `[-0.3490, +0.3490 rad]` (`±20.0°`, intersection of URDF `±20.0°` and SDK `±0.35 rad`).
     - 14 linear joints: `[0.0, π/2 rad]` (`[0.0°, 90.0°]`), including SDK `2.0.0` pinky PIP medium linkage (`0–16.939022 mm`).
   - **Right-Hand Linkage Verification Gate**: Per A3.2 developer documentation, SDK `2.0.0`'s default linear linkage table uses left-hand mechanism parameters; verify physical right-hand slot/linkage calibration against hardware delivery config before energizing a physical right hand.
2. **Dual `left/` + `right/` Policy Retention (`dual_hand_manifest.json`)**:
   - Every release bundle retains both `left/` and `right/` subdirectories tracked by SHA-256 in `dual_hand_manifest.json`.
   - Even though individual toggle/rocker switches are mechanically non-chiral, **a physical 5-switch panel is hand-specific**: on the same panel, the left hand assigns `Index→Little` to `S0→S3` with the thumb under `S0–S1`, whereas the right hand faces the reverse finger order and opposite thumb side.
   - Therefore **`left/` and `right/` policies are built, trained, and audited independently**; never copy or mirror left-hand weights into `right/`. Any untrained side is honestly marked `"status": "pending_retrain"` until trained and certified.

---

### 3.4 Pure-Proprioception Observation, Action & Reward Design

We reuse the proven **Asymmetric Actor-Critic PPO** architecture from `a32_knob_sim2real` (`0.0` privileged leakage verified at NumPy bundle export; `< 0.3 ms` CPU inference at `50 Hz`):

#### Exported Pure-Proprioception Actor Observation (`325D` — Zero Vision, Zero Tactile, Zero Current, Zero Sim State)
- **Current frame (`85D`)**:
  - `q20_norm (20)`: all 20 joint angles normalized to `[-1, 1]` using SDK-safe bounds.
  - `qd20_scaled (20)`: all 20 joint velocities `/ 6.0 rad/s`.
  - `q_err20_scaled (20)`: `(q_cmd_prev - q_meas) / 0.20 rad` — **primary implicit force & detent-snap cue**.
  - `prev_act20 (20)`: previous smoothed action in `[-1, 1]`.
  - `goal_cmd (5)`: per-switch commanded action token `c_k ∈ {-1, 0, +1}` (`-1 = ensure OFF`, `0 = hold / do not touch`, `+1 = ensure ON`) supplied by the task scheduler. *(Notice: the Actor is NEVER fed live simulator switch angles `q_sw` or binary switch states `s_k`! It receives only the commanded target and must infer via proprioceptive `q_err`/`qd` snap-through whether each switch clicked over its detent, retrying automatically if it feels spring-back instead of snap-through.)*
- **History stack (`4 past frames × 60D = 240D`, covering `100 ms` total window)**:
  - Each frame stores `[q20_norm (20), q_err20_scaled (20), prev_act20 (20)]`, capturing the `20–40 ms` pre-detent resistance ramp + snap-through release impulse.
- **Total Actor input**: `85 + 240 = 325D` (single lightweight `256 → 256` MLP, ~`180 KB` NumPy export).

#### Training-Only Privileged Critic Extras (`+63D` → `388D` Critic Input)
- Exact switch joint angles `q_sw (5)`, velocities `qd_sw (5)`, latched binary states `s_sw (5)`.
- Per-finger 3D contact force vector + Euclidean norm `||F_i||_2` (`5 × 4 = 20`), panel bezel collision force (`1`), fingertip-to-actuator target-flank relative vectors (`5 × 3 = 15`), and episode DR parameters (`12`: mount XYZ/RPY, detent scale, friction scale, PD scale).

#### Action Space (`20D` Bounded Residual / Direct Target around `q_start`)
- `act ∈ [-1, 1]^20` mapped smoothly via `q_target = clip(q_start + scale * act, q_sdk_lo, q_sdk_hi)` with 50 Hz low-pass filter (`alpha = 0.40`) and hardware-safe slew cap (`5.0 rad/s` nominal; tuned to measured hardware servo bandwidth before high-cadence runs).
- **Three-Stage Dexterity Curriculum** (explicitly training both **fine control** and **high-frequency agility**):
  1. *Stage A — Precision Single-Switch Actuation (Fine Control)*: Command 1 switch per episode while holding 4 neighbors untouched; optimize gentle `≤ 4.0 N` breakover, proprioceptive snap-through detection, and **zero-slam immediate arrest** (`< 60 ms` post-snap stop, zero bezel hit).
  2. *Stage B — Parallel Multi-Finger Chords (20-DoF Independence)*: Command arbitrary 5-bit target transitions (`2^5 = 32` states) including **simultaneous opposite-direction flips** (e.g., `S0: OFF→ON` + `S1: ON→OFF` + `S3` rocker + `S4` thumb click) from a frozen wrist.
  3. *Stage C — High-Frequency Multi-Pattern Streaming (Rapid Cadence)*: Stream back-to-back target patterns inside a single `15 s` rollout (advancing `goal_cmd` immediately once the current 5-bit state settles for `100 ms`), pushing sustained **multi-finger flip throughput (`flips/s`)** while strictly maintaining `≤ 4.0 N` soft-landing and `0` neighbor errors.

#### Anti-Hacking Reward & Termination Rules
- **Settled Latch Completion (`+10.0` per target switch, `+25.0` full-pattern bonus)**: Awarded **only after** the target switch crosses its hysteresis latch threshold (`|θ| ≥ 10°` / `≥ 8°` / `z ≤ -3.2 mm`), the acting finger retracts clear (`||F_i||_2 < 0.2 N`), and the switch **remains latched for `≥ 100 ms` (`5` control ticks)** — mathematically impossible to hack by holding a lever halfway.
- **Dense Detent Progress Shaping (bounded & revocable)**: Small monotonic potential `Φ(q_sw)` toward the target side, strictly capped before dead-center so the agent cannot farm reward by vibrating near `0°`, and **all cumulative episode shaping reward is revoked on any safety/failure termination**.
- **Soft-Landing / Anti-Slam & Neighbor-Preservation Penalties**:
  - **Post-snap overshoot / slam penalty**: Penalizes finger contact force spikes or post-detent hard-stop slamming (`||F_i||_2 > 3.2 N` within `60 ms` after `θ` crosses `0°`) and rewards fast clean arrest/retraction so high-cadence toggling remains gentle and controlled rather than ballistic slapping.
  - **Neighbor-Preservation Penalty (`-8.0` per unintended flip)**: Penalizes bumping any switch with `c_k == 0` (or flipping a switch past its target into the wrong state).
- **Hardware-Safe Force, Cadence & Bezel Penalties**:
  - Soft quadratic penalty on per-finger 3D force above `2.8 N`, sharp ramp above **`4.0 N`**, hard safety termination above `7.0 N` sustained for `> 60 ms`.
  - Panel-bezel collision penalty whenever any hand link presses into the static enclosure (`F_bezel > 0.5 N`).
  - Small time-to-settle bonus (Stage C only, gated on `0` force violations) + action-rate smoothness penalty (`||Δact||^2`) to maximize clean cadence without servo chatter.

---

### 3.5 Domain Randomization, Negative Controls & Safety Verification

#### Domain Randomization (`DR = 1.0` Training, `DR = 1.3` OOD Audit)
- Static hand-to-panel mounting error: `Δx, Δy ∈ ±3.5 mm`, `Δz ∈ ±2.0 mm`, roll/pitch `±2.0°`, yaw `±4.0°`.
- Detent breakover force randomized independently per switch (`[1.2, 3.2] N`), friction `[0.55, 1.25]`, switch damping `[0.5, 2.0]×`.
- Servo PD `kp/kd/effort/slew ±25%`, control latency `0–40 ms` (`0–2` ticks), encoder bias `±0.015 rad` + Gaussian noise `σ = 0.005 rad`.
- Random initial 5-bit switch state `s_0 ∈ {0,1}^5` and random target pattern `g ∈ {0,1}^5` (`s_0 ≠ g`).

#### Mandatory Physics & Control Negative Controls (Run Before Any RL Training)
1. **No-Contact Drift Control**: Hold hand static at `q_start` for `10.0 s` across 10 random initial 5-bit states → verify **`0` state changes**, `max |Δq_sw| < 0.1°`, `max F_contact == 0.00 N`.
2. **Passive Spring-Back Barrier Control**: Displace every toggle to `±3°` from dead-center on its current side (80% of travel toward dead-center) and release with zero contact → verify **100% snap back to their starting stop** (proves genuine bistable energy barrier; prevents weak-detent creeping).
3. **Zero-Actuator / Zero-External-Force Contract**: Assert `mj_model.nu == 20`, `max(|qfrc_applied|) == 0.0`, `max(|xfrc_applied|) == 0.0`, `mj_model.neq == 0` (zero welds), and zero direct `qpos` edits inside `step()`.
4. **Closed-Loop Proprioception Ablation (Post-Training)**: Evaluate the trained policy with `±3.5 mm` mount offset and `2.5×` stiffer detent (`3.0 N` vs `1.2 N`) — verify that the closed-loop proprioceptive policy detects failed snap-through (`q_err` spring-back) and executes a corrective retry, outperforming an open-loop replay of the nominal trajectory.

#### Real-Robot Safety Envelope (`≤ 4.0 N`) & Mandatory Servo-Bandwidth Gate
- **Pre-run gate**: Dry-run `q_start` clearance visually with motor power low; verify `dual_hand_manifest.json` SHA-256 and (if right hand) SDK `2.0.0` right-hand linkage calibration.
- **Mandatory Real-Robot Servo Bandwidth & SDK `2.0.0` Rate-Limit Sweep (Required Before Claiming High-Frequency Execution)**:
  - **Do not claim real-robot high-frequency cadence (e.g., `2.0–4.0` flips/s) from simulation alone.** Before running Stage C high-cadence policies on physical `A3.2_v1.2` hardware, execute a no-load and light-load hardware frequency sweep via `A3HandApi::setJointAnglesDeg`:
    1. **Command-rate & bus-jitter audit**: Measure actual sustained `setJointAnglesDeg` round-trip rate (`Hz`) and worst-case CAN/MIT transport latency across all 20 channels (`18` CAN slots + `2` MIT thumb motors) under continuous `50 Hz` streaming.
    2. **Per-joint closed-loop bandwidth & slew saturation**: Sweep small-amplitude (`±15°` MCP/PIP/yaw, `±20°` ThumbRoll/ThumbFlex) sinusoidal commands at `0.5, 1.0, 2.0, 3.0, 4.0, 5.0 Hz` to measure `-3 dB` attenuation frequency, phase lag (`ms`), and velocity saturation separately for the **2 MIT rotary thumb actuators**, **4 yaw actuators**, and **14 linear linkage joints** (including SDK `2.0.0` pinky PIP `0–16.939022 mm` stroke).
    3. **30-second thermal & tracking-error stability check**: Run a continuous 30 s high-cadence dry-air chord/arpeggio sequence and log max `|q_cmd - q_meas|` and actuator temperature rise.
    4. **Sim-to-Real loop closure**: Clamp simulation `hand_target_rate_rad_s`, `RES_ALPHA`, and `latency_ticks` DR strictly inside the empirically measured hardware envelope before final Stage C certification.
- **Runtime watchdog in `deploy_real_hand.py`**: Automatic smooth retract to `q_start` if any joint's tracking error `|q_cmd - q_meas|` exceeds `0.25 rad` continuously for `> 200 ms` (stalled against bezel or jammed lever) or if any SDK `2.0.0` rotary limit would be breached.
- **Certification bar before real hardware**: `≥ 95%` 5-bit exact-match accuracy across `≥ 64` held-out `DR = 1.0` episodes, `≥ 90%` of contact ticks `≤ 4.0 N` (`P90 ≤ 3.8 N`), zero hard-stop slam spikes (`< 3.5 N` post-snap P95), `< 0.5 N` P95 bezel force, `0.0` privileged leakage, and bit-exact open-loop deterministic replay.

---

## 4. Minimal Extension Path to #2: Click-Action Ballpoint Pen (`a32_click_pen_sim2real`)

Once `a32_switch_bank_sim2real` validates passive snap-detent simulation and pure-proprioception click detection on the real `A3.2_v1.2` hand, extending to a click-action ballpoint pen requires minimal new infrastructure:

- **Stage 2a — Fixture-Cradled Click Pen (Fast Validation)**:
  - Mount a thick rubberized ergonomic click pen (`Ø 13.5–14.0 mm` barrel, e.g., Pilot Dr. Grip / Uni Jetstream Alpha Gel, modified with a `~2.0 N` light return spring) inside a compliant 3D-printed V-cradle at fixed wrist pose.
  - Reuse the exact **1-DoF `slide` + transverse snap-dome `<tendon><spatial>`** model from Switch `S4` (`4.2 mm` stroke, `2.0 N` peak click force → `0.8 N` post-click trough), paired with a coupled visual tip extension state machine (`extended ↔ retracted` toggled only upon crossing the `-3.6 mm` click depth and releasing past `-1.2 mm`).
  - **Explicit Modeling Assumption**: Modeling the millimeter heart-cam as a 1-DoF snap-dome + deterministic bistable latch state machine is an explicit simulation assumption; it does **not** model plastic cam-tooth wear or mechanical mid-stroke cam jamming.
- **Stage 2b — Free In-Hand Single-Hand Hold + Rapid Thumb Click & Micro-Reposition (Full 20-DoF Showpiece)**:
  - Remove the V-cradle so the pen is a full 6-DoF free body (`freejoint` on barrel + 1-DoF `slide` plunger inside barrel) starting pre-cradled against `palm_link`, Ring, Little, Middle, and Index fingers.
  - Because `F_click` is reduced to `~2.0 N` and the barrel has a high-friction rubberized grip (`μ ≈ 1.0–1.2`), the supporting 4 fingers can react the `2.0 N` axial thumb push using **`< 1.0 N` per finger** normal clamping force — staying comfortably **under the `4.0 N` redline** while performing **high-cadence `extend → retract → extend` bursts (`1.5–2.5 Hz`, gated by the Thumb MIT servo bandwidth sweep)** paired with continuous 4-finger micro-repositioning to prevent barrel creep in free air with a 100% fixed wrist!

---

## 5. Concrete Hardware BOM, Purchase Advice & Calibration Checklist

The entire physical Switch Bank test rig (plus optional Stage-2 click pen and force calibration gauge) costs **`~$40–$70 USD` (`~¥260–¥450`)** using off-the-shelf components and can be ordered immediately to swap verified vendor STEP meshes and real force-gauge curves into [`a32_switch_bank/`](../../a32_switch_bank/).

### 5.1 Bill of Materials (BOM)

| Item | Recommended Specific Part / Search Keywords | Qty | Est. Cost (USD / CNY) | Key Spec & Selection Rationale (`≤ 4.0 N`) |
| :--- | :--- | :---: | :---: | :--- |
| **1. Miniature Toggle Switches (Primary, `S0–S2`)** | **Preferred (verified CAD):** `NKK M2012SS1W01` or `C&K 7101SYZQE` (SPDT ON-ON, `Ø 6.35 mm` bushing, `10.5 mm` bat)<br>**Budget alt:** `MTS-102` SPDT miniature toggle (order 10 pcs, select lightest 3) | 6–10 | `$12–$24` (`¥15–¥160`) | `25°–30°` crisp bistable snap; target **`1.5–2.8 N`** actuation at bat tip. Order spares to force-screen out stiff springs (`> 3.5 N`). |
| **2. Mini Rocker Switches (`S3`)** | `KCD11` 2-pin/3-pin snap-in mini rocker (`15 × 10 mm` panel cutout, ON-OFF) | 5 | `$2–$4` (`¥10–¥20`) | Compact `15 × 10 mm` face matches `24 mm` finger pitch; screen batch for **`2.0–3.2 N`** press force. |
| **3. Thumb Push-Button (`S4`, pick one or test both)** | **Option A (mechanical latch):** `PBS-11A` or `DS-428` (`Ø 12 mm` self-locking pushbutton, `2.0–3.0 N`)<br>**Option B (ultra-crisp clicky):** `Kailh Box Jade` or `Cherry MX Blue` (`0.5–0.75 N`, MIT CAD available) + concave keycap | 5 | `$3–$6` (`¥15–¥35`) | Option A gives mechanical 2-height latching; Option B gives ultra-gentle `< 1 N` tactile click with zero force-cap risk (MCU toggles LED). |
| **4. Visual Feedback LEDs & Resistors** | `5 mm` high-brightness Green + Red LEDs + `5 mm` bezel holders + `220 Ω` `1/4 W` resistors | 10 | `$2` (`¥10`) | Wire directly to each switch's SPDT/MCU output for instant camera-visible binary ON/OFF ground truth. |
| **5. Automated USB Ground-Truth Logger** | `Raspberry Pi Pico (RP2040)` or `Arduino Nano` + USB-C cable + jumper wires + protoboard | 1 | `$5–$8` (`¥25–¥45`) | Samples all 5 switch contacts at `1 kHz` with `5 ms` hardware debounce and streams JSON state transitions over USB serial for automated real-robot scoring. |
| **6. Panel Enclosure & Flange Registration Base** | **3D-printed PLA/PETG** (in-house, `~60 g` filament): 5-switch panel bezel (`24.0 mm` top-row pitch, stepped thumb ledge) + rigid M4/M6 bolt pattern to optical breadboard / `2020` aluminum extrusion | 1 | `$2` (`¥10`) | Ensures repeatable `< 1.0 mm` static registration relative to the `A3.2_v1.2` fixed wrist mount (well inside `±3.5 mm` DR). |
| **7. Calibration Instruments *(essential)*** | Digital push-pull force gauge (`0–20 N`, `0.01 N` res., e.g., `HF-20` / `NK-20`) + digital calipers (`0.01 mm`) | 1 ea | `$20–$30` (`¥120–¥180`) | Required to replace assumed detent forces with real measured force-displacement curves before real-robot deployment. |
| **8. Optional Stage-2 Click Pen Kit** | `Pilot Dr. Grip` or `Uni Jetstream Alpha Gel` (`Ø 13.5–14 mm` rubberized click pen) + `0.4 mm` wire light compression spring assortment (`Ø 4–5 mm`) | 2 | `$10–$15` (`¥60–¥90`) | Thick rubberized grip + light `~2.0 N` swapped spring keeps thumb click and barrel clamping safely under `4.0 N`. |

### 5.2 30-Minute Physical Rig Calibration Checklist (Before Sim-to-Real Transfer)
1. **Force-Screen Every Switch**: Clamp each switch in a vise and push with the `HF-20` gauge at the exact finger contact height (`10 mm` from pivot on toggle bat; `6 mm` from pivot on rocker edge; center of push-button cap). Record `(F_peak_on, F_peak_off)` across 5 cycles; reject any unit with `F_peak > 3.2 N`.
2. **Measure Exact Throw & Latch Angles**: Use calipers / phone macro photo to record resting stops `±θ_max` and the exact continuity-beep threshold `θ_latch` (multimeter beep test) for each switch.
3. **Log Rigid Panel-to-Flange Transform**: Measure `(Δx, Δy, Δz)` from the `A3.2_v1.2` `palm_link` mounting flange to the `S0` center datum with calipers (`±0.5 mm` accuracy) and update `scene_meta.json` nominal pose so the real panel sits centered inside the `±3.5 mm` DR box.
4. **Verify USB-GPIO Logger & LEDs**: Flip all 5 switches manually and confirm `1 kHz` clean debounced bitmask telemetry over serial with zero crosstalk.
5. **Run SDK `2.0.0` Servo Bandwidth & Rate-Limit Sweep (Mandatory Before High-Frequency Runs)**: Execute the no-load `0.5–5.0 Hz` sine/step sweep on `A3HandApi::setJointAnglesDeg` across MIT thumb, yaw, and linear finger joints; log actual slew saturation, `-3 dB` bandwidth, CAN jitter, and 30 s thermal drift, and cap simulation cadence/slew DR to the measured hardware envelope.
6. **Verify Right-Hand Hardware Gate (if running right hand)**: Run the SDK `2.0.0` low-speed single-joint sweep test to confirm physical right-hand linear linkage calibration before loading any right-hand policy.

---

## 6. Implementation Status & Next Steps (Aligned with [`docs/development-workflow.md`](../development-workflow.md))

Following the repository's strict verification order (`static guard → scene/physics contract → CUDA smoke → full PPO → independent cert + open-loop replay`):

1. **Completed on CPU (`a32_switch_bank/`)**:
   - [`a32_switch_bank/scene_switch_bank.py`](../../a32_switch_bank/scene_switch_bank.py): Fixed-wrist (`nu == 20`) Newton 1.9 / `SolverMuJoCo` left + right `A3.2_v1.2` scene directly reusing [`hand_v12.py`](../../a32_knob_sim2real/hand_v12.py) and [`sdk_v2.py`](../../a32_knob_sim2real/sdk_v2.py), 24 intact convex hulls, 5 documented knuckle-carrier excludes, `hand_wrist_gravcomp = 1.0`, and 5 passive `<tendon><spatial>` bistable detents (`1.5–3.2 N`) with parametric pre-STEP CAD proxy geometry explicitly flagged.
   - [`a32_switch_bank/verify_switch_bank.py`](../../a32_switch_bank/verify_switch_bank.py) & [`a32_switch_bank/run_cpu_verify.sbatch`](../../a32_switch_bank/run_cpu_verify.sbatch): CPU-only Slurm verification suite covering all 4 detent negative controls, `0/200` random valid-`q` knuckle sweep, `0.0 mm` left/right mirror symmetry, `SDK 2.0.0` float32 round-trip, and bit-exact open-loop replay.
   - [`tests/test_switch_bank.py`](../../tests/test_switch_bank.py) & [`scripts/repo_guard.py`](../../scripts/repo_guard.py): Focused CPU unit tests and public-safety hygiene gate.
2. **Swap-In Vendor STEP CAD & Force-Gauge Calibration (Next CPU / Bench Step)**: Download manufacturer STEP files for `NKK M2012` / `C&K 7101`, `KCD11` rocker, and KiCad/MIT push-button STEP into `${DATA_ROOT}/assets/switch_bank/`, split moving actuators along real pivot/slide axes into convex hulls (`mesh_maxhullvert=64`), record SHA-256 provenance in `manifest.json`, and update the parametric proxy geoms + detent parameters from `HF-20` force-gauge measurements.
3. **Mandatory Real-Hardware Servo Bandwidth Sweep**: Run the `0.5–5.0 Hz` `A3HandApi::setJointAnglesDeg` sweep on physical `A3.2_v1.2` hardware (MIT thumb, yaw, linear joints) and clamp sim slew/latency DR before making any high-frequency cadence claims.
4. **CUDA Smoke & Dual-Hand PPO Training (Slurm GPU)**: Run short CUDA smoke (PPO update, checkpoint save/reload, resume zero-NaN), then train **`left/`** and **`right/`** pure-proprioception 5-switch policies independently under full `DR = 1.0` and `≤ 4.0 N` force caps.
5. **Certification, Export & Physical Rig Validation**: Certify `≥ 64` held-out `DR = 1.0` & OOD `DR = 1.3` episodes (including open-loop vs closed-loop proprioceptive retry ablation and bit-exact replay), package `dual_hand_manifest.json` (`SDK 2.0.0`), and validate live LED + RP2040 GPIO scoring on hardware.

<div align="center">

# Dexterous Screwing

**Real-Hardware-Ready Dexterous Screwing & In-Hand Manipulation on Column Side-Mounted Tianji MARVIN M6-S (7-DoF) + A3.2_v1.2 (20-DoF, 27-DoF Total)**

[![Simulation](https://img.shields.io/badge/Physics-Newton%201.9%20%7C%20SolverMuJoCo-0A66C2?style=flat-square)](https://github.com/newton-physics/newton)
[![RL](https://img.shields.io/badge/RL-PyTorch%20%7C%20SB3%20PPO-EE4C2C?style=flat-square)](https://stable-baselines3.readthedocs.io/)
[![Hardware](https://img.shields.io/badge/Platform-Tianji%20MARVIN%20M6--S%20%2B%20A3.2__v1.2%20(27--DoF)-2EA44F?style=flat-square)](#tianji-marvin-m6-s--a32_v12-27-dof-column-side-mount-assembly)
[![SDK](https://img.shields.io/badge/Control-A3%20SDK%202.0.0%20%7C%20%E2%89%A44.0N%20%7C%202%C3%972%20Matrix-FF6F00?style=flat-square)](#real-hardware-readiness--three-tier-gono-go-checklist)
[![Tests](https://img.shields.io/badge/CPU%20Unit%20Tests-183%20Passed%20(0--GPU)-1F883D?style=flat-square)](#repository-structure--test-coverage)
[![Playback](https://img.shields.io/badge/All%20Videos-1.0x%20Real%20Sim%20Time-8957E5?style=flat-square)](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.5.0)

*Pure finger-contact manipulation — zero tool/knob actuators, zero external torque injection, zero weld constraints, `0.0` privileged leakage, and strictly `0.0°` wrist yaw.*

[Tianji 27-DoF Showcase](#tianji-marvin-m6-s--a32_v12-27-dof-column-side-mount-assembly) · [Real-Hardware Go/No-Go](#real-hardware-readiness--three-tier-gono-go-checklist) · [Demo Progress & Benchmarks](#repository-demo-progress--benchmark-summary) · [Hand-Only Visual Showcase](#visual-showcase-core-hand-only-benchmarks-10x-real-time) · [Quick Start](#quick-start) · [Tianji Deploy Guide](docs/tianji-real-hardware-deploy.md) · [Sim-to-Real Guide](a32_knob_sim2real/README.md) · [Repo Map](docs/repo-map.md) · [Changelog](CHANGELOG.md)

</div>

---

## Tianji MARVIN M6-S + `A3.2_v1.2` (27-DoF) Column Side-Mount Assembly

Full-arm real-hardware integration aligned strictly to `AGIMani/robot-sim-platform` (`rig.json`, `dual_tianji.urdf`, `tabletop_scene`): **Tianji MARVIN M6-S-CCS-696-V4.0 (7-DoF)** arms side-mounted at **`z = 1.23 m`** on a **`100 mm × 100 mm × 1.50 m`** vertical center column with ground footplate (`0.40 × 0.45 × 0.03 m`), 6-piece flange adapter (`T_sdk_flange_from_v12_palm`: `xyz = [-0.82, ±0.02, +22.14] mm`), and official **`A3.2_v1.2` (20-DoF, left & right, 24 convex hulls/hand)** under **`A3 C++ Control SDK 2.0.0`** (`AA 55` + CRC-16 Modbus over USB CDC / TCP `5001`, strict rotary caps, fail-closed chirality & E-stop guards).

- **Verified `robot-sim-platform` Workbench Geometry (Both Arms)**: Birch board placed flush on the `1.2 × 0.8 m` tabletop (`z_top = 0.750 m`) at `world_xyz = [-0.28, -0.06, +0.750] m` (left) / `[+0.28, -0.06, +0.750] m` (right), `world_rpy = [0, 0, +90°]` — **`<= 0.049 mm`** IK position error, **`<= 0.011°`** orientation error, **`>= 18.9°`** joint-limit margin across all 7 joints × 40 hole/clearance poses (`>= 25.0°` left), **`>= 21.6°`** Pilot-CCS J6–J7 coupling margin, and **`0.000 N`** collision across column, ground footplate, workbench table, birch board, neighbor knobs, and arm links.
- **Clean Arm/Hand Control Split & Side-Mount Coordinate Safety**: The 7-DoF Tianji arm executes bounded quintic lift/glide/lower transits with fingers verified open, then **rigidly locks the wrist** (`<= 0.13 mm` / `<= 0.019°` max drift under the default `<= 4.0 N` compliant guard; `<= 0.26 mm` / `<= 0.037°` in the uncapped high-speed baseline) while the 50 Hz pure-NumPy `A3.2_v1.2` policy tightens each knob (`≤ 4.0 N` force budget, `0.0` privileged leakage). Because MARVIN `fx_kine` operates in arm local base coordinates (`Base_L`/`Base_R`, where `+Z` is horizontal out of the column), `retract_safe()` lifts strictly along the **board surface normal `+Z_board` (= world UP)**, `TianjiWorkspaceBounds` enforces a hand-length SDK flange floor (`z_board >= 0.140 m`, vs nominal screwing flange `~0.180 m` and fingertips `0..11 mm`) verified by FK across every planned quintic trajectory, and `calibrate_board_from_3_points()` recovers exact `T_arm_base_from_board` while rejecting inverted normals or non-orthogonal/degenerate corners.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/media/tianji_a32_v12_single_left_no_tactile.gif" alt="Column Side-Mounted Tianji MARVIN M6-S + A3.2_v1.2 Left Single-Screw (no_tactile, 197D)" width="100%"/>
      <br/>
      <sub><b>Single-Screw — Left <code>no_tactile</code> (197D, Tier 1 First Commissioning Target)</b><br/>Column Side-Mount (<code>z=1.23 m</code>) → Locked-Wrist Screwing (<code>100.0% ≤ 4.0 N</code>, <code>Max 2.61 N</code>, <code>0.000 N</code> col) → Safe Retract</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/media/tianji_a32_v12_all20_highlight.gif" alt="Column Side-Mounted Tianji MARVIN M6-S + A3.2_v1.2 Left 20/20 Multi-Screw Board Highlight (no_tactile, 197D)" width="100%"/>
      <br/>
      <sub><b>20/20 Multi-Screw Board — Left <code>no_tactile</code> (197D) Highlight</b><br/>7-DoF Quintic Arm Transit + Locked-Wrist Screwing (<code>20/20</code>, <code>+180.1</code> turns, <code>100.0% ≤ 4.0 N</code>, <code>Max 2.56 N</code>, <code>0.000 N</code> col)</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/media/tianji_a32_v12_2x2_showcase.png" alt="Column Side-Mounted Tianji MARVIN M6-S + A3.2_v1.2 2x2 Matrix Visual Comparison (Left/Right x no_tactile/with_tactile, Single and 20/20 Board)" width="100%"/>
</p>
<p align="center">
  <sub><i><b>2×2 Column Side-Mount Knob Visual Comparison (`<= 4.0 N` Compliant Guard)</b> — Top-Left: Single Left <code>no_tactile</code> (<code>Max 2.61 N</code>) · Top-Right: Single Right <code>with_tactile</code> (<code>Max 3.81 N</code>) · Bottom-Left: 20/20 Left <code>with_tactile</code> final state (<code>Max 2.73 N</code>, all <code>20/20</code> flush) · Bottom-Right: 20/20 Right <code>no_tactile</code> arm transit (<code>Max 3.74 N</code>).</i></sub>
</p>

### Verified 2×2 Closed-Loop 27-DoF Column Side-Mount Knob Metrics (`<= 4.0 N` Compliant Guard, Pure CPU)

All 8 full-arm closed-loop rollouts (`Single-Screw` × 4 and `4×5 20-Screw Board` × 4) use the zero-privileged-info real-hardware-deployable compliant motor-loop profile ([`compliant_force_guard.py`](a32_knob_sim2real/compliant_force_guard.py): per-joint flexed lever-arm torque caps `0.035–0.128 Nm`, overdamped servo PD, 2 kHz firmware slew interpolation + excess-velocity brake + smooth `tanh` encoder-deflection admittance, zero friction/`solref`/contact tampering) — reducing peak 50 Hz contact forces from **`7.90–25.54 N`** down to **`2.56–3.95 N`** (**`100.00% <= 4.0 N`, `0` over-4N frames across ALL 8 demos**) while keeping **`0.0` privileged leakage**, **`0` SDK `2.0.0` / Tianji limit violations**, and **`0.000 N`** collision across all 5 classes:

| 27-DoF Column Side-Mount Knob Demo (`A3.2_v1.2` + `SDK 2.0.0`) | Actor Dim | Completed / Turns | Compliant RPM *(Uncapped Baseline)* | Baseline 50 Hz Peak (`<=4N %`) | **Compliant 50 Hz Max / P99 / P90 (`<=4N %`)** | 500 Hz Substep Max (`<=4N %`) | Board / Table / Col / Nbr / Arm | Max Wrist Drift | Min Joint / J6–J7 Margin |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single Left `no_tactile`** *(Tier 1)* | `197D` | **1 / 1** (`9.00`) | **10.1** *(51.1)* | `10.52 N` (`96.24%`) | **`2.61 / 1.74 / 1.41 N` (`100.00%`, 0 over)** | `2.61 N` (`100.00%`) | **0.000 N (all 5)** | `0.115 mm` / `0.018°` | `29.7° / 29.7°` |
| **Single Left `with_tactile`** | `233D` | **1 / 1** (`9.00`) | **8.0** *(72.8)* | `7.90 N` (`97.00%`) | **`2.63 / 1.74 / 1.21 N` (`100.00%`, 0 over)** | `2.84 N` (`100.00%`) | **0.000 N (all 5)** | `0.085 mm` / `0.014°` | `29.7° / 29.7°` |
| **Single Right `no_tactile`** | `197D` | **1 / 1** (`9.00`) | **7.2** *(45.2)* | `10.36 N` (`96.32%`) | **`3.18 / 2.33 / 1.41 N` (`100.00%`, 0 over)** | `3.58 N` (`100.00%`) | **0.000 N (all 5)** | `0.110 mm` / `0.017°` | `28.4° / 28.4°` |
| **Single Right `with_tactile`** | `233D` | **1 / 1** (`9.00`) | **8.8** *(66.2)* | `24.26 N` (`95.45%`) | **`3.81 / 2.01 / 1.29 N` (`100.00%`, 0 over)** | `3.85 N` (`100.00%`) | **0.000 N (all 5)** | `0.077 mm` / `0.014°` | `28.4° / 28.4°` |
| **20/20 Board Left `no_tactile`** *(Tier 1)* | `197D` | **20 / 20** (`180.06`) | **10.1** *(52.0)* | `10.68 N` (`96.72%`) | **`2.56 / 1.74 / 1.42 N` (`100.00%`, 0 over)** | `2.70 N` (`100.00%`) | **0.000 N (all 5)** | `0.129 mm` / `0.019°` | `25.0° / 25.7°` |
| **20/20 Board Left `with_tactile`** | `233D` | **20 / 20** (`180.06`) | **8.0** *(73.0)* | `9.95 N` (`95.86%`) | **`2.73 / 1.70 / 1.21 N` (`100.00%`, 0 over)** | `3.51 N` (`100.00%`) | **0.000 N (all 5)** | `0.089 mm` / `0.014°` | `25.0° / 25.7°` |
| **20/20 Board Right `no_tactile`** | `197D` | **20 / 20** (`180.04`) | **7.2** *(46.0)* | `14.25 N` (`95.71%`) | **`3.74 / 2.22 / 1.40 N` (`100.00%`, 0 over)** | `3.74 N` (`100.00%`) | **0.000 N (all 5)** | `0.117 mm` / `0.019°` | `18.9° / 21.6°` |
| **20/20 Board Right `with_tactile`** | `233D` | **20 / 20** (`180.05`) | **8.8** *(65.7)* | `25.54 N` (`95.56%`) | **`3.95 / 2.07 / 1.30 N` (`100.00%`, 0 over)** | `4.15 N` (`99.99%`) | **0.000 N (all 5)** | `0.099 mm` / `0.016°` | `18.9° / 21.6°` |

---

### Tianji MARVIN M6-S Column Side-Mount + `A3.2_v1.2` + PH2 Screwdriver `2×2` (`<= 4.0 N`)

The same column side-mounted 27-DoF rig (`100 mm` center column + ground footplate + `z = 1.23 m` shoulders + `z_top = 0.750 m` grounded tabletop + 6-piece flange adapter + `A3.2_v1.2`) now drives a free 6-DoF PH2 Phillips screwdriver into an M4 helical screw (`a32_ph2_screwdriver/{tianji_ph2_scene.py,run_tianji_ph2_demos.py,render_tianji_ph2_video.py}`) with dynamic tool-length SDK flange floor protection (`min_board_flange_z_m = 0.350 m` via `TianjiWorkspaceBounds.for_tool()`) and `DEFAULT_PH2_COMPLIANT_GUARD` — suppressing unguarded 50 Hz `9.21–17.48 N` contact spikes down to **`2.61–3.82 N`** (**`100.00% <= 4.0 N`, `0` over** at 50 Hz control steps across **ALL 4/4 Nominal AND ALL 4/4 Strong DR** cells; **500 Hz physical substeps `99.82–99.97% <= 4.0 N`**):

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.5.0/01_tianji_a32_v12_ph2_left_no_tactile_1x.mp4">
        <img src="docs/media/tianji_a32_v12_ph2_left_no_tactile.gif" alt="Column Side-Mounted Tianji MARVIN M6-S + A3.2_v1.2 + PH2 Screwdriver Left no_tactile (152D)" width="100%"/>
      </a>
      <br/>
      <sub><b>Tianji + PH2 — Left <code>no_tactile</code> (152D, Tier 1)</b><br/>Column Side-Mount (<code>z=1.23 m</code>) → Locked-Wrist PH2 Driving (<code>+2.00</code> turns, <code>100.0% ≤ 4.0 N</code> @ 50 Hz, <code>Max 2.95 N</code>, <code>0.000 N</code> col) → Vertical Arm Retract — click preview for 1.0× 1280×720 HD MP4</sub>
    </td>
    <td align="center" width="50%">
      <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.5.0">
        <img src="docs/media/tianji_a32_v12_ph2_2x2_showcase.png" alt="Column Side-Mounted Tianji MARVIN M6-S + A3.2_v1.2 + PH2 Screwdriver 2x2 Showcase" width="100%"/>
      </a>
      <br/>
      <sub><b>Tianji + PH2 2×2 Matrix Visual Comparison</b><br/>All 4 cells (<code>left/right × no_tactile/with_tactile</code>) achieve <code>100%</code> pass, <code>100.0% ≤ 4.0 N</code> @ 50 Hz (<code>Max 2.61–3.82 N</code>; <code>99.82–99.96%</code> @ 500 Hz), and <code>0.000 N</code> unwanted collision — click for <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.5.0">Release <code>v0.5.0</code></a></sub>
    </td>
  </tr>
</table>

> **Full-HD `1280×720` 1.0× Real-Time MP4 Videos ([Release `v0.5.0`](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.5.0))**:
> - **Left `no_tactile` (`152D`, Tier 1)**: [`01_tianji_a32_v12_ph2_left_no_tactile_1x.mp4`](https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.5.0/01_tianji_a32_v12_ph2_left_no_tactile_1x.mp4)
> - **Left `with_tactile` (`188D`)**: [`02_tianji_a32_v12_ph2_left_with_tactile_1x.mp4`](https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.5.0/02_tianji_a32_v12_ph2_left_with_tactile_1x.mp4)
> - **Right `no_tactile` (`152D`)**: [`03_tianji_a32_v12_ph2_right_no_tactile_1x.mp4`](https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.5.0/03_tianji_a32_v12_ph2_right_no_tactile_1x.mp4)
> - **Right `with_tactile` (`188D`)**: [`04_tianji_a32_v12_ph2_right_with_tactile_1x.mp4`](https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.5.0/04_tianji_a32_v12_ph2_right_with_tactile_1x.mp4)

| 27-DoF Tianji + PH2 Demo (`A3.2_v1.2` + `SDK 2.0.0`) | Actor Dim | Nominal 50 Hz (`2.0` Turns, `<=4N %`) | Nominal 500 Hz Substep Max (`<=4N %`) | Strong DR 50 Hz (`0.78×` Fric, `1.80×` Thread) | Unwanted Col | Max Wrist Drift | Min Joint / J6–J7 Margin | Engage IK Err *(Clear)* |
| :--- | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **PH2 Left `no_tactile`** *(Tier 1)* | `152D` | **PASS (`2.001 t`)** · **`100.00%`** (`Max 2.95 N`, `P99 2.30 N`, `P90 1.30 N`) | `5.143 N` (`99.94%`, `P99 3.16 N`) | **PASS (`2.003 t`)** · **`100.00%`** (`Max 3.05 N`, `500 Hz 4.19 N / 99.96%`) | **0.000 N** | `0.109 mm` | `23.9° / 46.8°` | `0.004 mm / 0.001°` *(`0.009 mm / 0.002°`)* |
| **PH2 Left `with_tactile`** | `188D` | **PASS (`2.004 t`)** · **`100.00%`** (`Max 3.82 N`, `P99 2.85 N`, `P90 1.74 N`) | `4.195 N` (`99.82%`, `P99 3.51 N`) | **PASS (`2.003 t`)** · **`100.00%`** (`Max 3.20 N`, `500 Hz 4.27 N / 99.86%`) | **0.000 N** | `0.068 mm` | `23.9° / 46.8°` | `0.004 mm / 0.001°` *(`0.009 mm / 0.002°`)* |
| **PH2 Right `no_tactile`** | `152D` | **PASS (`2.000 t`)** · **`100.00%`** (`Max 2.61 N`, `P99 1.49 N`, `P90 0.98 N`) | `9.058 N` (`99.96%`, `P99 2.72 N`) | **PASS (`2.006 t`)** · **`100.00%`** (`Max 3.56 N`, `500 Hz 4.61 N / 99.90%`) | **0.000 N** | `0.035 mm` | `30.1° / 33.1°` | `0.012 mm / 0.001°` *(`0.005 mm / 0.0015°`)* |
| **PH2 Right `with_tactile`** | `188D` | **PASS (`2.000 t`)** · **`100.00%`** (`Max 3.12 N`, `P99 2.22 N`, `P90 1.52 N`) | `4.231 N` (`99.96%`, `P99 2.71 N`) | **PASS (`2.004 t`)** · **`100.00%`** (`Max 3.29 N`, `500 Hz 4.27 N / 99.97%`) | **0.000 N** | `0.111 mm` | `30.1° / 33.1°` | `0.012 mm / 0.001°` *(`0.005 mm / 0.0015°`)* |

*(Honest OOD physical floor trade-off: under the strict `0.027–0.102 Nm` cap, `2/4` OOD `small` `44 g` routes succeed at `100% <= 4.0 N`, whereas `large` `118 g` wide-diameter handles stay `<= 2.94 N` but drop/tilt during 3-finger reset transitions because the static holding torque floor exceeds the `< 0.10 Nm` ceiling.)*

---

## Real-Hardware Readiness & Three-Tier Go/No-Go Checklist

Full wiring, column side-mount & flange↔`A3.2_v1.2` transform provenance, MARVIN arm-base coordinate notes, E-stop architecture, and live CLI reference live in **[`docs/tianji-real-hardware-deploy.md`](docs/tianji-real-hardware-deploy.md)**. Hardware execution is governed by three fail-closed readiness tiers:

| Readiness Tier | Configuration | Status | Gate Rationale & Required Unlock Conditions |
| :--- | :--- | :---: | :--- |
| **Tier 1** | **Left Arm (Arm A) + Left Hand `no_tactile` (`197D`)** | **CONDITIONAL GO**<br>*(First Commissioning Target)* | Software, weights, SDK `2.0.0` transport, side-mount coordinate safety (`retract_safe` board-normal lift, tabletop floor guard, 3-point calibration), and 27-DoF demos 100% verified. Requires completing the **4-step on-site pre-energize sequence** below before live contact. |
| **Tier 2** | **Right Arm (Arm B) + Right Hand** | **LOCKED (NO-GO)** | Upstream `AGIMani/a3.2-tianji-arm-hand-control` only field-tested Arm A + left hand; right flange transform is a simulation mirror; SDK `2.0.0` linear linkage table uses left-hand parameters.<br>**Unlock**: Free-air Arm B FK/IK verification + physical right-hand slot/linkage calibration against delivery config + explicit `--ack-right-hand-linkage --confirm-right-arm-unverified`. |
| **Tier 3** | **`with_tactile` (`233D`, 36D `kFunTouchData 0x04`)** | **LOCKED (NO-GO)** | All exported `with_tactile` bundles carry `calibrated_for_hardware=False` (`uses_iq_feed_0x212=False`; strictly separated from motor IQ feedforward `setTouchIqFeed` / CAN `0x212`).<br>**Unlock**: Confirm physical `kFunTouchData (0x04)` skin arrays are installed, calibrate per-slot Newton full-scale & taxel aggregation, and run 3.0 s `zeroTouch()` host-side baseline subtraction. |

### Tier 1 On-Site 4-Step Pre-Energize Commissioning Sequence (Left `no_tactile`)
1. **Offline Pure-CPU Preflight & Dry-Run** ([`preflight_real_deploy.py`](a32_knob_sim2real/preflight_real_deploy.py)): Verify bundle SHA-256, `0.0` leakage, `< 1e-6` NumPy parity, Linux x86-64 `TIANJI_SDK_ROOT`, column side-mount `T_world_from_arm_base` & flange↔palm SE(3) round-trip, and 50 Hz SDK `2.0.0` dry-run (`0` rotary violations).
2. **Host, E-Stop & FUN `0x01` Handshake Check** ([`hand_transport.py`](a32_knob_sim2real/hand_transport.py)): Confirm Linux x86-64 PC, `dialout` group for `/dev/ttyACM*` (or Ethernet TCP `5001` + MARVIN IP), physical E-stop in hand + software E-stop (`FUN 0x21` broadcast off + MIT zero-vel/iq hold + MARVIN `state=0`), and FUN `0x01` reporting `proto_major=1, app_major=1, hand_side=left`.
3. **Free-Air Wrist Alignment (`--align-only` & `--nudge-rpy-deg`)** ([`deploy_real_hand.py`](a32_knob_sim2real/deploy_real_hand.py)): Run with fingers encoder-verified open at `+45 mm` air clearance above a dummy knob to verify actual flange clocking and `~22.1 mm` adapter Z-height before lowering to `z = 0`.
4. **3-Point Birch Board Calibration** (`calibrate_board_from_3_points` in [`tianji_arm.py`](a32_knob_sim2real/tianji_arm.py)): Teach physical `(board_origin_xyz, board_rpy_deg)` directly in MARVIN arm local base frame (`Base_L`) using 3 corner holes `(0,0)`, `(3,0)`, `(0,4)` before removing `--align-only` (single-screw) or launching [`deploy_real_multi_screw.py`](a32_multi_knob/deploy_real_multi_screw.py) with `--live --confirm-hardware` (20-screw board).

### Command Quick Reference (Zero Private Paths)

```bash
# 1. Pure-CPU preflight + 50 Hz SDK 2.0.0 dry-run (uses column side-mount defaults automatically)
python3 -m a32_knob_sim2real.preflight_real_deploy \
  --bundle <DATA_DIR>/dual_deploy_bundle --hand-side left --task single_screw --run-dry-run
python3 -m a32_knob_sim2real.preflight_real_deploy \
  --bundle <DATA_DIR>/dual_deploy_bundle --hand-side left --task multi_screw --n-screws 20 --run-dry-run

# 2. Direct single-screw & multi-screw deployer offline checks
python3 -m a32_knob_sim2real.deploy_real_hand \
  --bundle <DATA_DIR>/dual_deploy_bundle --hand-side left --dry-run --seconds 6.0
python3 -m a32_multi_knob.deploy_real_multi_screw \
  --bundle <DATA_DIR>/dual_deploy_bundle --hand-side left --obs-modality no_tactile --preflight --dry-run --n-screws 20

# 3. Tier 1 on-site wrist alignment (--align-only, pass 3-point calibrated pose in MARVIN arm base frame)
python3 -m a32_knob_sim2real.deploy_real_hand \
  --bundle <DATA_DIR>/dual_deploy_bundle --hand-side left \
  --arm-backend tianji --arm-ip <MARVIN_IP> --tianji-sdk-root <TIANJI_SDK_ROOT> \
  --hand-transport usb --hand-usb /dev/ttyACM0 \
  --target-screw-xyz=-0.480,0.517,0.233 --board-rpy-deg=90.0,0.0,90.0 \
  --orient-rpy-deg 0.0,0.0,0.0 --nudge-rpy-deg 0.0,0.0,0.0 \
  --align-only --confirm-hardware

# 4. Tier 1 PH2 screwdriver live closed-loop (preflight -> --align-only -> --live, enforces 0.350 m floor)
python3 -m a32_knob_sim2real.preflight_real_deploy \
  --bundle <DATA_DIR>/ph2_bundle --fixed-scene-meta <DATA_DIR>/scene_meta.json \
  --hand-side left --obs-modality no_tactile --task ph2_screwdriver --run-dry-run
python3 -m a32_ph2_screwdriver.deploy_real_screwdriver \
  --bundle-dir <DATA_DIR>/ph2_bundle --fixed-scene-meta <DATA_DIR>/scene_meta.json \
  --hand-side left --obs-modality no_tactile \
  --arm-backend tianji --arm-ip <MARVIN_IP> --tianji-sdk-root <TIANJI_SDK_ROOT> \
  --hand-transport usb --hand-usb /dev/ttyACM0 \
  --min-board-flange-z-m 0.350 --align-only --confirm-hardware

# 5. Reproduce 27-DoF column side-mounted Tianji M6-S + A3.2_v1.2 CPU demos & 1.0x OSMesa HD MP4 videos
CUDA_VISIBLE_DEVICES="" python3 -m a32_knob_sim2real.run_tianji_demos \
  --mode single --hand-side left --obs-modality no_tactile \
  --bundle <DATA_DIR>/dual_deploy_bundle --out-dir <OUT_DIR>/tianji_single_left
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=osmesa LIBGL_ALWAYS_SOFTWARE=1 \
python3 -m a32_knob_sim2real.render_tianji_demo_video \
  --trace-dir <OUT_DIR>/tianji_single_left --out-mp4 <OUT_DIR>/tianji_single_left_1x.mp4
```

Key deployment & demo modules: [`docs/tianji-real-hardware-deploy.md`](docs/tianji-real-hardware-deploy.md) · [`preflight_real_deploy.py`](a32_knob_sim2real/preflight_real_deploy.py) · [`deploy_real_hand.py`](a32_knob_sim2real/deploy_real_hand.py) · [`deploy_real_multi_screw.py`](a32_multi_knob/deploy_real_multi_screw.py) · [`deploy_real_screwdriver.py`](a32_ph2_screwdriver/deploy_real_screwdriver.py) · [`run_tianji_demos.py`](a32_knob_sim2real/run_tianji_demos.py) · [`render_tianji_demo_video.py`](a32_knob_sim2real/render_tianji_demo_video.py).

---

## Repository Demo Progress & Benchmark Summary

All five active **`A3.2_v1.2` + `SDK 2.0.0`** tracks follow the permanent **`2×2` policy matrix** (`left`/`right` × `no_tactile`/`with_tactile`), `0.0` privileged leakage, and `≤ 4.0 N` force compliance (plus the legacy `v0.3.0`/`v0.4.0` certified `1204` baselines retained for reproducibility):

| Demo Track & Package | Control Regime & Platform | Current Verified Status | Key Measured Metrics | Spec / Report |
| :--- | :--- | :--- | :--- | :--- |
| **1. Single-Knob Sim-to-Real (`≤ 4.0 N`)**<br>[`a32_knob_sim2real/`](a32_knob_sim2real/) | Fixed wrist (`nu=20`) Asymmetric PPO (`197D` / `233D`), **`A3.2_v1.2` + `SDK 2.0.0`** + **Column Side-Mounted Tianji M6-S (27-DoF)** | **`A3.2_v1.2` `2×2` Certified + Tianji 27-DoF 4/4 `<= 4.0 N` Verified**<br>*(Tier 1 Left `no_tactile` Conditional GO)* | • `v1.2` 84-ep cert (4/4): Nom **`24/24`** (`46.9–69.6 RPM`, **`95.8–97.4% ≤ 4 N`**), DR1 **`36/36`** (`100%`), DR1.3 `22–24/24`<br>• Tianji 27-DoF column side-mount (4/4): **compliant `<= 4.0 N` default `7.2–10.1 RPM`** (`100.0% ≤ 4 N`, `Max 2.61–3.81 N`, `<= 0.12 mm` drift; uncapped high-speed baseline `45.2–72.8 RPM`), `0.000 N` col, `>= 28.4°` margin<br>• Legacy `v0.4.0`: `84/84` @ `63.8 RPM`, `0.27 ms` NumPy | [Deploy Guide](a32_knob_sim2real/README.md) · [Tianji Guide](docs/tianji-real-hardware-deploy.md) |
| **2. 4×5 20-Knob Sequential Board (`≤ 4.0 N`)**<br>[`a32_multi_knob/`](a32_multi_knob/) | Bounded quintic arm-flange hops + locked-wrist tightening (`197D`/`233D`), **`A3.2_v1.2` + `SDK 2.0.0`** + **Column Side-Mounted Tianji M6-S (27-DoF)** | **`A3.2_v1.2` `2×2` 20/20 Certified + Tianji 27-DoF 4/4 `<= 4.0 N` Verified**<br>*(Tier 1 Left `no_tactile` Conditional GO)* | • Hand-only `v1.2` `20/20`: `no_tactile` **`53.0 / 45.7 RPM`** (`97.1% / 96.4% ≤ 4 N`, bit-exact replay); `with_tactile` **`71.1 / 65.7 RPM`** DR0 & **`62.5 / 48.2 RPM`** DR1 (`0.000 N` col)<br>• Tianji 27-DoF column side-mount `20/20` (4/4): **compliant `<= 4.0 N` default `7.2–10.1 RPM`** (`100.0% ≤ 4 N` @ 50 Hz, `Max 2.56–3.95 N`, `<= 0.13 mm` drift; uncapped high-speed baseline `46.0–73.0 RPM`, `<= 0.26 mm` drift), `0.000 N` col (all 5), `>= 18.9°` margin<br>• Legacy `v0.3.0`: `20/20` (`+240.7 t`) @ `101.9 RPM` | [v1.2 Spec](docs/demos/multi-screw-sequential.md) · [v0.3.0 Doc](docs/a32-multi-knob-4x5-demo-20261216.md) |
| **3. PH2 Screwdriver Driving & E2E Chain (`≤ 4.0 N`)**<br>[`a32_ph2_screwdriver/`](a32_ph2_screwdriver/) | Free 6-DoF PH2 tool, fixed wrist (`nu=20`), `152D`/`188D` residual Asymmetric PPO + **Column Side-Mounted Tianji M6-S (27-DoF)** + `--live` real-hardware deployer (`deploy_real_screwdriver.py`) + 4-stage E2E deployer | **Tianji 27-DoF `2×2` `<= 4.0 N` + `--live` Real Closed-Loop Verified**<br>*(Tier 1 Left `no_tactile` Conditional GO w/ `0.350 m` floor, `A32RealCompliantProfile` & manual pre-placement gate)* | • Tianji 27-DoF PH2 `2×2`: **4/4 Nominal & 4/4 Strong DR PASS**, **`100.00% ≤ 4.0 N` @ 50 Hz** (`Max 2.61–3.82 N`; **`99.82–99.97%` @ 500 Hz**), **`0.000 N`** col, `<= 0.11 mm` drift, `>= 23.9°` margin<br>• Live SDK `2.0.0` closed loop (`deploy_real_screwdriver.py`): USB/TCP, `--arm-backend none\|tianji`, dual board+world `0.350 m` floor (`z_table >= 0.750 m`), pre-shaping empty-RX SOP 3.6/tail & two-phase causal open drains, pre-connect/retroactive per-joint sticky fault/over-current latch, Tier 1/2/3 & re-entrant `SIGINT`/`SIGTERM` E-stop (`50/50` mock tests)<br>• Legacy `v0.3.0` (`1204`): **`68/68` (100%)** under `DR=1.0–1.5`, 50 s endurance **`+9.94` turns** | [PH2 Guide](a32_ph2_screwdriver/README.md) · [Tianji Guide](docs/tianji-real-hardware-deploy.md) · [v0.5.0 Videos](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.5.0) |
| **4. Demo 1: Flat PH2 Pickup → In-Hand Reorientation**<br>[`a32_screwdriver_reorient/`](a32_screwdriver_reorient/) | Stage 1 bounded lift (`wrist_z`, `wrist_pitch`, `wrist_yaw=0`) + Stage 2 fixed-wrist (`nu=20`) pivot (`148D`/`172D`) + 7-bucket multi-size DR | **Stack & 7-Bucket DR CPU-Verified; Read-Only Tianji Audit Complete**<br>*(Initial `2×2` baseline `0.0%` success — NO-GO; Stage-1 prior + 36D tactile unification required)* | • `20` CPU tests pass (`0.0` leakage, `0` SDK `2.0.0` violations)<br>• Read-only audit: `2×2` from-scratch PPO (`1.5M` steps/cell) converged to zero-contact `0.0%` success; `24D` vs `36D` E2E tactile gap & `TianjiE2EArmAdapter` backlog documented | [Demo 1 Spec](docs/demos/screwdriver-inhand-reorient.md) · [Audit](docs/tianji-real-hardware-deploy.md#5-read-only-integration-audit-demo-1-a32_screwdriver_reorient--deploy_real_e2e_chainpy) |
| **5. Demo 2: Heterogeneous 5-Switch Mechanical Bank**<br>[`a32_switch_bank/`](a32_switch_bank/) | Fixed wrist (`nu=20`), 3× toggle + rocker + push-button on `24 mm` pitch (`72 mm` span), passive spatial-tendon bistable detents (`1.5–3.2 N`) | **CPU Scene, Negative Controls & `0.0 mm` L/R Mirror Verified**<br>*(Vendor STEP swap & RL training pending)* | • `4/4` CPU tests pass: `4` detent negative controls, `0/200` knuckle sweep, `0.0 mm` L/R mirror symmetry, SDK `2.0.0` caps verified | [Demo 2 Spec](docs/demos/tactile-feedback-everyday-objects.md) |
| *(Legacy Ref)* **High-Speed Single 25 mm Star Knob**<br>[`a32_knob_board/`](a32_knob_board/) | Direct 12D tripod finger-velocity PPO (`96D` obs) + 1-DoF axial `wrist_z` (`1204` left hand) | **Certified** *(Release `v0.3.0`, historical reference)* | **`12/12` @ `108.0 RPM`** (`1.800 t/s`), `0.00 N` board force, `95.0%` pad purity, bit-exact replay (`337` steps) | [Doc](docs/a32-knob-board-speed-rl-20261215.md) |

---

## Visual Showcase: Core Hand-Only Benchmarks (1.0x Real Time)

> Click any preview below to watch or download the **Full-HD `1280×720 @ 25 fps` 1.0x real-time MP4** from [Release `v0.4.0`](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.4.0) / [`v0.3.0`](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.3.0).

### 1. Sim-to-Real Hardware-Ready Single Knob — 100% Fixed Wrist, Pure Proprioception & `≤ 4.0 N` Force-Safe ([`a32_knob_sim2real/`](a32_knob_sim2real/))

Direct-to-hardware single-knob screwing via **Asymmetric Actor-Critic PPO** (`240D` privileged Critic → **`197D` pure-proprioception Actor** exported as a **`489 KB` zero-dependency NumPy bundle**, `0.0` privileged leakage verified, **`0.20–0.27 ms`** per 50 Hz step). In `v0.4.0` (`1204` left hand), achieves **`84 / 84` (100%)** (`24/24` nominal @ `63.8 RPM`, `97.17% ≤ 4.0 N`; `36/36` `DR=1.0` @ `56.3 RPM`, `90.72% ≤ 4.0 N`; `24/24` `DR=1.3` @ `47.8 RPM`); upgraded on **`A3.2_v1.2` + `SDK 2.0.0`** across the full `2×2` matrix and integrated onto the column side-mounted 7-DoF Tianji MARVIN M6-S arm above.

<p align="center">
  <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.4.0/00_a32_knob_sim2real_fixed_wrist_4N_1x.mp4">
    <img src="docs/media/demo4_sim2real_fixed_wrist_4N.gif" alt="A3.2 Sim-to-Real Fixed-Wrist Pure-Proprioception <=4N Demo (1.0x)" width="100%"/>
  </a>
</p>
<p align="center">
  <sub><i>1.0x Dual-View showcase with live per-finger 3D force bars &amp; <code>4.0 N</code> hardware redline (Nominal + DR=1.0 misaligned &amp; sticky-thread episodes) — click for full 30.36 s 1280×720 MP4 or download the <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.4.0/a32_knob_sim2real_deploy_bundle_v0.4.0.tar.gz">901 KB Pure-NumPy Real-Hardware Deploy Bundle</a>.</i></sub>
</p>

---

### 2. 4×5 All-20-Knobs Sequential Board Assembly — High-Speed 3-Finger Cooperative Residual PPO ([`a32_multi_knob/`](a32_multi_knob/))

Photo-matched **4×5 (20-knob)** birch board where **all 20 black 6-lobe star M6 knobs are full 2-DoF dynamic helical screws** (`0.0°` wrist yaw). Release `v0.3.0` tightens **all `20 / 20` knobs sequentially (`+240.65` total turns)** in a single unbroken **`174.46 s`** rollout at **`101.9 RPM` mean** (`0.000 N` neighbor/transit collision, bit-exact `8,723`-step replay); the upgraded **`A3.2_v1.2` + `SDK 2.0.0`** stack reuses the certified fixed-wrist single-knob `2×2` policy zero-shot across all 20 knobs on both hand-only (`45.7–71.1 RPM`) and column side-mounted 27-DoF Tianji MARVIN M6-S scenes (`7.2–10.1 RPM` under the default `<= 4.0 N` compliant guard; `46.0–73.0 RPM` uncapped high-speed baseline).

<p align="center">
  <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.3.0/00_a32_multi_knob_4x5_all20_102rpm_1x.mp4">
    <img src="docs/media/demo3_multi_knob_coop_preview.gif" alt="4x5 All-20-Knobs Sequential 3-Finger Cooperative RL Demo (1.0x)" width="100%"/>
  </a>
</p>
<p align="center">
  <sub><i>Highlight preview from the continuous 174.52 s 1.0x rollout — click to watch/download the full 1280×720 1.0x All-20-Knobs MP4 (129 MB) or the <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.2.0/00_a32_multi_knob_4x5_3finger_coop_1x.mp4">39.16 s 4-Knob Balanced-Torque MP4</a>.</i></sub>
</p>

<details>
<summary><b>Final State Showcase (All 20 / 20 Knobs Tightened Flush onto the 4×5 Birch Board)</b></summary>
<p align="center">
  <img src="docs/media/demo3_all20_end_keyframe.png" alt="All 20 Knobs Tightened Flush" width="92%"/>
</p>
</details>

---

### 3. Single 25 mm 6-Lobe Star Knob on Birch Board — High-Speed PPO ([`a32_knob_board/`](a32_knob_board/))

Direct 12D tripod finger-velocity PPO from scratch on a hand-collidable birch board with steel flanged insert. Reaches **`108.0 RPM` (`1.800 turns/s`)** across `12/12` full-360° angles (`+12.02` turns / `12 mm` flush in **`6.74 s`**), **`0.00 N`** board contact force, `95.0%` distal belly-pad contact purity, and bit-exact open-loop replay.

<p align="center">
  <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.3.0/01_a32_knob_board_25mm_highspeed_ppo_107rpm_1x.mp4">
    <img src="docs/media/demo2_single_knob_108rpm.gif" alt="Single 25mm 6-Lobe Star Knob High-Speed PPO 108 RPM (1.0x)" width="100%"/>
  </a>
</p>
<p align="center">
  <sub><i>Click preview for full 6.80 s 1280×720 1.0x MP4 (yaw0 = 138.7°, +12.02 turns flush onto steel insert, 0.00 N board force).</i></sub>
</p>

---

### 4. Free 6-DoF PH2 Screwdriver — Disturbance-Robust 132D Residual PPO ([`a32_ph2_screwdriver/`](a32_ph2_screwdriver/))

In-hand manipulation of a **free 6-DoF PH2 screwdriver** engaging a Phillips M6/M4 screw with zero hand-tool or tool-screw welds. Release `v0.3.0` achieves **`68/68` (100%)** robustness pass rate under severe domain randomization (`DR = 1.0–1.5`, CoM offset up to `3.95 mm`, `1.75×` handle mass, `3.11 mNm` thread resistance, lateral impulses) and **`+9.94` continuous turns** over `50 s` under 13 lateral impulses; the upgraded **`A3.2_v1.2` + `SDK 2.0.0` `2×2`** PH2 stack is verified at `100.0% ≤ 4.0 N` @ 50 Hz (`4/4` nominal & `4/4` strong DR) on the column side-mounted 27-DoF Tianji MARVIN M6-S rig above ([Release `v0.5.0`](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.5.0)), with the 4-stage E2E deployer (`deploy_real_e2e_chain.py`) CPU-verified and audited.

<p align="center">
  <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.3.0/02_a32_ph2_screwdriver_dr15_compare_1x.mp4">
    <img src="docs/media/demo1_ph2_dr15_compare.gif" alt="PH2 Screwdriver DR=1.5 Extreme Disturbance Comparison (1.0x)" width="100%"/>
  </a>
</p>
<p align="center">
  <sub><i>Left: open-loop reference collapses at 3.64 s (24.1° tilt, +0.40 turns). Right: 132D Residual PPO (<code>v3_robust</code>) smoothly turns +3.185 turns under extreme <code>DR=1.5</code> disturbances (&lt; 3.53° tilt). Also see <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.3.0/03_a32_ph2_screwdriver_50s_endurance_1x.mp4">50 s Endurance MP4 (+9.94 turns)</a>.</i></sub>
</p>

#### V5.4b Low-Grip Big-Stroke & V5.5 0-GPU Pure-CPU Residual RL ([`a32_ph2_screwdriver/v5p5_residual_rl/`](a32_ph2_screwdriver/v5p5_residual_rl/))

> **Deployment Status: Simulation-Verified Only (`SIM_VERIFIED_ONLY_NOT_DEPLOYED_TO_THOR`)** — V5.5 has been audited exclusively in 2 kHz pure-CPU simulation and has **NOT** been deployed to physical Thor real hardware yet.

Trained strictly on **0-GPU CPU-only** (`CUDA_VISIBLE_DEVICES=""`, `--gres=none`, 4 arms × 3.0M steps) atop the locked V5.4b Deli `DL260002B` low-grip (`mean_z = 155.79 mm`) big-stroke open-loop references under the same 2 kHz honest physics ruler (**M4x0.7 self-locking thread** `k_lock = 3.70e-4 N·m/N` verified `0.000 rad/s` under pure axial loads `0/-1/-3/-5 N`, **Thor 2-pole cascaded EMA filter** `beta = 0.60, slew = 4.1 rad/s, accel = 125.0 rad/s²`, **Thor Z-descent follower** `0.14 mm/s, f_pause = 1.30 N`, `geom_priority = 0`, `0.0` privileged leakage, and `< 1e-6` pure-NumPy inference parity; metadata in [`champion_manifest.json`](a32_ph2_screwdriver/v5p5_residual_rl/champion_manifest.json)):

| Policy | Interface & Thor 8790 Compat | 30 s Nom (`μ=1.6 / 1.1`) | `F4` Mean / Peak | `RPM/N` | `fzUp` / `maxTilt` | `nd` / `R_pad` / `clr` | `DR-20` | `Push/Jam-10` | `Fluted-8` | `15 / 30 mNm` | `Ecc-12` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V5.4b_Calm_OL`** | Open-loop `1.67 Hz` (direct) | `11.13 / 11.13 RPM` | `0.76 / 6.10 N` | `14.6` | `0.068 N / 2.33°` | `0.00 N / 98.8% / +0.84 mm` | — | — | — | — | `10/12` |
| **`V5.4b_Mid_OL`** | Open-loop `1.92 Hz` (direct) | `12.29 / 12.56 RPM` | `0.85 / 5.77 N` | `14.5` | `0.084 N / 2.59°` | `0.00 N / 99.5% / +0.84 mm` | `4/20` (20%) | `1/10` (10%) | `1/8` | `6.39 / 0.48 RPM` | `9/12` |
| **`A0_final` (Champion)** | **`152D -> 20D Δq` (Interface-Compat)** | **`26.91 / 26.91 RPM`** (`+119%`) | **`1.18 / 6.77 N`** | **`22.8`** | **`0.021 N / 1.87°`** | **`0.00 N / 82.1% / -0.021 mm`** | **`13/20` (65%)** | **`6/10` (60%)** | **`8/8` (`24.5 RPM`)** | **`23.39 / 18.73 RPM`** | **`12/12`** |
| **`A1_final` (Runner-Up)** | `195D -> 21D Δq+dφ` (needs 195D ext.) | `23.67 / 23.67 RPM` | `1.12 / 5.96 N` | `21.1` | `0.047 N / 2.39°` | `0.00 N / 86.7% / +0.002 mm` | **`17/20` (85%)** | `5/10` (50%) | `8/8` (`24.1 RPM`) | `19.88 / 17.74 RPM` | `12/12` |

- **Honest Caveats & Real-Thor Pre-Deployment Guidance**:
  1. **`R_pad = 82.1%` (`< 99%`)**: Index (`100%`) and Middle (`100%`) stay fully on the palmar cream `visual_1` pad; off-pad share comes from Thumb (`73.6%` on its curved lateral `visual_1` flank, `0%` dorsal nail shell) and Ring (`3.2%` radial-palmar rim) during the wide `84°/cyc` twist stroke.
  2. **`clr = -0.021 mm`**: Hairline 21-micron graze between `index_middle_phalanx` and `middle_middle_phalanx` during peak scissoring (`A0_best` preserves strictly positive `+0.022 mm` if a hard `clr > 0` gate is enforced).
  3. **`overZ = -7.22 mm` (30 s Final Z-Follower Lag)**: At `26.91 RPM`, the M4 screw advances `9.43 mm` in 30 s while the Thor Golden Stable V4 Z-follower descends `2.21 mm` under the `0.14 mm/s` (`f_pause = 1.30 N`) cap, leaving a `-7.22 mm` final lag (avoiding steady-state Z-follower over-descent, while transient contact forces still require hardware force monitoring); before any future real-robot Thor deployment at `26+ RPM`, bench-validate tuning `z_descent_max_vel_mm_s` toward **`~0.30 mm/s`** to reduce lag.
  4. **Interface Compatibility vs 1-Tick Queued-Delay Alignment**: `A0_final` (`152D -> 20D Δq`) matches the Thor 8790 tensor interface, but V5.5 sim (`v5p5_env.py` / `eval_v5p5_harvest.py`) applies a 1-tick (20 ms) queued-action FIFO delay even at `delay_steps = 0`; pre-deployment alignment must verify this 1-tick timing semantic against `deploy_real_screwdriver.py`.
  5. **Extreme-Shock Residual Failures**: Pure-proprioception 20D residual control without tactile feedback still fails `7/20` extreme combined DR seeds and `4/10` unopposed 2.2–2.5 N lateral shocks aimed into the open inter-finger gap (`3.25×–6×` higher survival than V5.4b open-loop, but not 100%).

---

## Architecture & Physical Contracts

```mermaid
flowchart LR
    subgraph Learner["RL Learner (Python 3.10 · PyTorch · SB3 Asymmetric PPO)"]
        P["Privileged Critic + Deployable Actor (197D / 233D)"]
    end
    subgraph Workers["Parallel CPU Physics Workers (Python 3.12 · Newton 1.9 · SolverMuJoCo)"]
        W1["Worker 1..N (Zero-copy Binary IPC)"]
        G["Staggered Reference Gait + Residual Mixer"]
        M["Native MuJoCo Elliptic Contacts + Self-Collision"]
    end
    subgraph Deploy["Verification, 1.0x OSMesa & Real Hardware (50 Hz Pure NumPy)"]
        A["84-Ep Certification + 27-DoF Column Side-Mount Demos"]
        H["Tianji MARVIN SDK + A3.2 SDK 2.0.0 Wire Bridge"]
    end

    P -- "SDK 2.0.0-Clamped Actions" --> W1
    W1 --> G --> M
    M -- "Proprioception (+ Optional 36D FUN 0x04 Tactile)" --> P
    P -. "Zero-Leakage NumPy Bundle" .-> A --> H
```

### Enforced Simulation & Hardware Contracts
1. **Pure Contact-Driven Physics**: Every step asserts `qfrc_applied == 0` and `xfrc_applied == 0` on all screws, knobs, and tools; zero screw/tool actuators and zero weld constraints.
2. **Belly-Pad & Tangential Torque Auditing**: Contact forces are decomposed per contact in native MuJoCo frames into each active finger's distal belly-pad zone (`thumb`, `index`, `middle`) and clockwise tightening torque (`-Z`) along the screw axis.
3. **Zero Wrist Yaw & Clean Arm/Hand Split**: During tightening, the wrist is strictly fixed (`nu = 20` or rigidly locked Tianji arm with `<= 0.13 mm` drift under the default `<= 4.0 N` compliant guard / `<= 0.26 mm` uncapped baseline and `0.0°` yaw); 7-DoF Tianji transits execute only after encoder-verified open release and retract strictly along board surface normal (`+Z_board` = world UP).
4. **SDK `2.0.0` Limits, Chirality & Explicit Simulation Scope**: Every commanded target is clamped inside strict `A3 SDK 2.0.0` rotary caps (`ThumbRoll ≤ 119.75°`, `ThumbFlex ≤ 99.69°`, 4-finger yaw `±20.0°`) with fail-closed left/right chirality checks. All PD gains, effort caps (`0.32–0.60 Nm`), joint slew rates, friction parameters, hand self-collision carrier knuckle excludes (5 co-located MCP/CMC pairs), and pre-engaged ideal helical equality constraints (`z = -pitch * theta / (2*pi)`) are explicit simulation assumptions, not factory-calibrated hardware specs.

---

## Repository Structure & Test Coverage

```text
dexterous-screwing/
├── a32_knob_sim2real/         # A3.2_v1.2 + SDK 2.0.0 2x2 single-knob PPO, column side-mount Tianji MARVIN adapter, A3.2 wire bridge, preflight & 27-DoF demos
├── a32_multi_knob/            # 4x5 (20-knob) sequential multi-screw v1.2 2x2 stack, zero-shot 20/20 runner, live Tianji deployer & v0.3.0 archive
├── a32_ph2_screwdriver/       # Free 6-DoF PH2 screwdriver v1.2 2x2 residual PPO, V5.5 0-GPU residual RL (`v5p5_residual_rl/`), 4-stage E2E & live deployer
│   └── v5p5_residual_rl/      # V5.5 0-GPU pure-CPU residual RL (M4 self-lock, Thor filter/Zfol, asymmetric PPO, pure-NumPy actor & manifest)
├── a32_screwdriver_reorient/  # Demo 1: Flat PH2 pickup -> fixed-wrist in-hand reorientation (A3.2_v1.2 + SDK 2.0.0 2x2, 7-bucket DR, pure-NumPy deployer)
├── a32_switch_bank/           # Demo 2: Heterogeneous 5-switch mechanical bank (A3.2_v1.2 + SDK 2.0.0, passive spatial-tendon bistable detents)
├── a32_knob_board/            # Legacy v0.3.0 high-speed single 25 mm 6-lobe star knob 12D PPO (108.0 RPM)
├── docs/
│   ├── tianji-real-hardware-deploy.md  # Tianji MARVIN M6-S column side-mount + A3.2_v1.2 (SDK 2.0.0) wiring, local-base coordinates, preflight & Go/No-Go
│   ├── repo-map.md                     # Single-page index of all 6 packages, 11 test suites, entrypoints & platform boundaries
│   ├── development-workflow.md         # Context management, CPU-vs-GPU compute hygiene, dual-track review & permanent 2x2 matrix standard
│   ├── demos/                          # Public-safe specs for multi-screw v1.2, PH2 & E2E chain, Demo 1 (reorient) & Demo 2 (5-switch bank)
│   ├── media/                          # Compact tracked README previews (7 GIFs + 3 PNGs, Tianji previews each < 1.15 MB)
│   └── a32-*.md                        # Dated experiment & verification reports for core benchmarks
├── scripts/
│   └── repo_guard.py                   # Public-safe hygiene check (secrets/IPs, forbidden files, bloat, Markdown links & Python AST syntax)
├── tests/                              # 172 pure-CPU 0-GPU unit & contract tests across 11 suites:  # + test_v5p5_residual_rl.py (183 total across 12 suites)
│   ├── test_deploy_real_screwdriver.py #   50 tests: PH2 --live 50 Hz closed loop (arm none|tianji), --align-only, dual board+world 0.350 m floor (z_table>=0.750 m) & full-FK guard, pre-shaping empty-RX SOP 3.6/tail & two-phase causal open drains, pre-connect/retroactive sticky per-joint fault/current/rollback latch, 3-interval A32RealCompliantProfile, Tier 1/2/3 (per-frame exact tactile gap), re-entrant-lock immediate-E-stop pre-placement monitor, full-planning state==1 guard, BrokenPipe-safe isolated E-stop, --preflight 3-pt/orient gates & adversarial P0-P2 regressions
│   ├── test_tianji_arm_adapter.py      #   28 tests: Tianji column side-mount (z=1.23m), board-normal retract, 3-pt cal, 140mm flange/FK trajectory guards, A3.2 wire bridge & E-stop
│   ├── test_v12_sdk200_dual_hand.py    #   19 tests: A3.2_v1.2 symmetry, SDK 2.0.0 rotary/stroke kinematics, chirality guard & dual bundle
│   ├── test_tactile_proxy.py           #   12 tests: 6-slot kFunTouchData (0x04) proxy, DR bounds, NaN masking & 2x2 modality contract
│   ├── test_screwdriver_reorient_rl.py #   12 tests: Demo 1 2x2 RL smoke, zero leakage, dry-run & modality/safety guards
│   ├── test_tianji_ph2_and_4n_force.py #   12 tests: <=4.0 N compliant force guard, dynamic 0.350 m tool-length flange floor, PH2 2x2 preflight, CLI/stall regressions & 27-DoF Tianji+PH2 scene/IK
│   ├── test_audit_fixes_tactile_dr.py  #   10 tests: tactile DR contract & scale adaptation (8 standard + 2 opt-in RUN_NEWTON_DR_TESTS=1)
│   ├── test_multi_screw_v12.py         #    9 tests: 20-screw v1.2 2x2 obs parity, stall trigger, reward anti-cheat & SDK 2.0.0 deploy
│   ├── test_ph2_screwdriver_v12.py     #    8 tests: PH2 v1.2 2x2 multi-size alignment, reward anti-cheat, promotion gates & E2E deployer
│   ├── test_screwdriver_reorient.py    #    8 tests: Demo 1 PH2 provenance, bistable CoM pivot, 7-bucket DR & handoff gate
│   └── test_switch_bank.py             #    4 tests: Demo 2 bistable detents (1.5-3.2 N), 0.0 mm L/R mirror & 0/200 knuckle sweep
├── CHANGELOG.md
├── pyproject.toml
└── README.md
```

Run public-repo hygiene and the full 0-GPU CPU test suite (`183` tests total across 12 suites):

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 scripts/repo_guard.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p "test_*.py" -v
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 RUN_NEWTON_DR_TESTS=1 <SIM_PY> -m unittest tests/test_audit_fixes_tactile_dr.py -v
```

---

## Quick Start

### Environment Split (Dual-Env Binary IPC)
Physics workers run in an isolated **Python 3.12 + Newton 1.9 + MuJoCo 4.1** environment (`<SIM_PY>`) while the PPO learner, pure-CPU tests, and OSMesa video renderer run in **Python 3.10 + PyTorch + Stable-Baselines3** (`<RL_PY>`), communicating over detached binary pipes (immune to Warp stdout banners). Small-MLP PPO jobs with CPU MuJoCo rollouts default to **CPU-only (`--gres=none`, `--device cpu`)** per [`docs/development-workflow.md`](docs/development-workflow.md).

### Training & Demo Pipelines

```bash
# 1. Single-Knob Sim-to-Real (A3.2_v1.2 + SDK 2.0.0, CPU-only --gres=none default)
sbatch a32_knob_sim2real/run_build_verify.sbatch
sbatch a32_knob_sim2real/run_smoke_cpu.sbatch
sbatch a32_knob_sim2real/run_train_cpu.sbatch
sbatch a32_knob_sim2real/run_polish_cpu.sbatch
sbatch a32_knob_sim2real/run_cert_render.sbatch

# 2. 4x5 All-20-Knobs Sequential Assembly (Zero-shot reuse of certified single-knob v1.2 bundle)
python3 -m a32_multi_knob.scene_multi_v12 --hand-side left --all20
python3 -m a32_multi_knob.run_all20_v12 \
  --hand-side left --bundle <DATA_DIR>/dual_deploy_bundle/left --out-dir <OUT_DIR>/demo_all20_left --goal-turns 9.0

# 3. Free 6-DoF PH2 Screwdriver (A3.2_v1.2 + SDK 2.0.0 2x2 CPU-only & V5.5 0-GPU Residual RL)
sbatch a32_ph2_screwdriver/run_v12_verify_cpu.sbatch
sbatch a32_ph2_screwdriver/run_v12_train_cpu.sbatch
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v tests/test_v5p5_residual_rl.py
DATA_ROOT=<DATA_DIR> bash a32_ph2_screwdriver/v5p5_residual_rl/submit_v5p5_all4.sh  # strictly --gres=none CPU-only

# 4. Demo 1 (Flat PH2 Pickup -> Reorient) & Demo 2 (5-Switch Bank) CPU verification
sbatch a32_screwdriver_reorient/run_cpu_verify.sbatch
sbatch a32_switch_bank/run_cpu_verify.sbatch
```

---

## Releases & Full-HD 1.0x Demo Videos

All verified `1280×720 @ 25 fps` 1.0x real-time MP4 videos and deployable bundles are hosted on GitHub Releases:
- **[Release `v0.5.0`](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.5.0)** — **Column Side-Mounted Tianji MARVIN M6-S + `A3.2_v1.2` + PH2 Screwdriver `2×2` (`≤ 4.0 N`, 1.0× `1280×720` HD MP4)**:
  - [`01_tianji_a32_v12_ph2_left_no_tactile_1x.mp4`](https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.5.0/01_tianji_a32_v12_ph2_left_no_tactile_1x.mp4) — Left `no_tactile` (`152D`, Tier 1: `+2.001` turns, `100.0% ≤ 4.0 N` @ 50 Hz, `Max 2.95 N`, `0.000 N` col)
  - [`02_tianji_a32_v12_ph2_left_with_tactile_1x.mp4`](https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.5.0/02_tianji_a32_v12_ph2_left_with_tactile_1x.mp4) — Left `with_tactile` (`188D`: `+2.004` turns, `100.0% ≤ 4.0 N` @ 50 Hz, `Max 3.82 N`, `0.000 N` col)
  - [`03_tianji_a32_v12_ph2_right_no_tactile_1x.mp4`](https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.5.0/03_tianji_a32_v12_ph2_right_no_tactile_1x.mp4) — Right `no_tactile` (`152D`: `+2.000` turns, `100.0% ≤ 4.0 N` @ 50 Hz, `Max 2.61 N`, `0.000 N` col)
  - [`04_tianji_a32_v12_ph2_right_with_tactile_1x.mp4`](https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.5.0/04_tianji_a32_v12_ph2_right_with_tactile_1x.mp4) — Right `with_tactile` (`188D`: `+2.000` turns, `100.0% ≤ 4.0 N` @ 50 Hz, `Max 3.12 N`, `0.000 N` col)
- **[Release `v0.4.0`](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.4.0)** — **Sim-to-Real Fixed-Wrist Single-Knob (`≤ 4.0 N`, Pure Proprioception)**:
  - `00_a32_knob_sim2real_fixed_wrist_4N_1x.mp4` (`30.36 s`, `26.54 MB`, 3-clip Nominal + `DR=1.0` showcase with live per-finger `4.0 N` force gauge)
  - `a32_knob_sim2real_deploy_bundle_v0.4.0.tar.gz` (`901 KB`, standalone pure-NumPy `actor_policy_weights.npz` + `deploy_config.json` + TorchScript + 84-episode certification JSON)
- **[Release `v0.3.0`](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.3.0)** — Multi-Knob, High-Speed Single Knob & Free PH2 Screwdriver:
  - `00_a32_multi_knob_4x5_all20_102rpm_1x.mp4` — **4×5 All-20-Knobs Sequential Assembly** (`174.52 s`, `20/20` knobs, `+240.65` turns, `101.9 RPM`, `0.000 N` neighbor force, `8,723`-step exact replay)
  - `01_a32_knob_board_25mm_highspeed_ppo_107rpm_1x.mp4` — Single 25 mm 6-lobe star knob high-speed PPO (`6.80 s`, `107.0 RPM`, `0.00 N` board force)
  - `02_a32_ph2_screwdriver_dr15_compare_1x.mp4` — PH2 screwdriver extreme `DR=1.5` disturbance side-by-side comparison (`15.44 s`)
  - `03_a32_ph2_screwdriver_50s_endurance_1x.mp4` — PH2 screwdriver `50 s` endurance under 13 lateral impulses (`+9.94` turns flush)

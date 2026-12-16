<div align="center">

# Dexterous Screwing

**High-Speed & Disturbance-Robust Multi-Finger Dexterous Screwing on the A3.2 20-DoF Anthropomorphic Hand**

[![Simulation](https://img.shields.io/badge/Physics-Newton%201.9%20%7C%20SolverMuJoCo-0A66C2?style=flat-square)](https://github.com/newton-physics/newton)
[![RL](https://img.shields.io/badge/RL-PyTorch%20%7C%20SB3%20PPO-EE4C2C?style=flat-square)](https://stable-baselines3.readthedocs.io/)
[![Hand](https://img.shields.io/badge/Hand-A3.2%2020--DoF%20Left%20Hand-2EA44F?style=flat-square)](#architecture--physical-contracts)
[![Playback](https://img.shields.io/badge/All%20Videos-1.0x%20Real%20Sim%20Time-8957E5?style=flat-square)](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.2.0)

*Pure finger-contact manipulation — zero tool/knob actuators, zero external torque injection, zero weld constraints, and strictly `0.0°` wrist yaw.*

[Watch Full-HD 1.0x MP4 Releases](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.2.0) · [Benchmark Summary](#benchmark-summary) · [Architecture](#architecture--physical-contracts) · [Quick Start](#quick-start)

</div>

---

## Visual Showcase (All 1.0x Real Simulation Time)

> Click any preview below to watch or download the **Full-HD `1280×720 @ 25 fps` 1.0x real-time MP4** from [Release `v0.2.0`](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.2.0).

### 1. 4×5 (20-Knob) Birch Board — 3-Finger Cooperative Residual PPO + Sequential Assembly ([`a32_multi_knob/`](a32_multi_knob/))

Photo-matched **4×5 (20-knob)** birch board with 25 mm black 6-lobe star M6 knobs. A 64-knot staggered 3-finger tripod reference gait + **13D Residual PPO** (12D joint residual + 1D adaptive cadence, 104D translation-invariant obs) achieves balanced **Thumb `31.4%` / Index `34.0%` / Middle `34.6%`** tightening torque at **`95.3 RPM`** (`24/24` held-out 360° angles, `0.00 N` neighbor collision force), paired with collision-free quintic minimum-jerk Cartesian transits (`0.000 N` board/neighbor force, `0.000°` yaw) and bit-exact 1,955-step open-loop replay. *(An unlocked `140–180+ RPM` all-20-knob sequential run is currently training and will be added in `v0.3.0`.)*

<p align="center">
  <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.2.0/00_a32_multi_knob_4x5_3finger_coop_1x.mp4">
    <img src="docs/media/demo3_multi_knob_coop_preview.gif" alt="4x5 20-Knob Board 3-Finger Cooperative RL Demo (1.0x)" width="100%"/>
  </a>
</p>
<p align="center">
  <sub><i>Click preview for full 39.16 s 1280×720 1.0x MP4 (4 sequential knobs × +12.0 turns = +48.14 turns at 94.7 RPM, zero neighbor collisions).</i></sub>
</p>

---

### 2. Single 25 mm 6-Lobe Star Knob on Birch Board — High-Speed PPO ([`a32_knob_board/`](a32_knob_board/))

Direct 12D tripod finger-velocity PPO from scratch on a hand-collidable birch board with steel flanged insert. Reaches **`108.0 RPM` (`1.800 turns/s`)** across `12/12` full-360° angles (`+12.02` turns / `12 mm` flush in **`6.74 s`**), **`0.00 N`** board contact force, `95.0%` distal belly-pad contact purity, and bit-exact open-loop replay.

<p align="center">
  <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.2.0/01_a32_knob_board_25mm_highspeed_ppo_107rpm_1x.mp4">
    <img src="docs/media/demo2_single_knob_108rpm.gif" alt="Single 25mm 6-Lobe Star Knob High-Speed PPO 108 RPM (1.0x)" width="100%"/>
  </a>
</p>
<p align="center">
  <sub><i>Click preview for full 6.80 s 1280×720 1.0x MP4 (yaw0 = 138.7°, +12.02 turns flush onto steel insert, 0.00 N board force).</i></sub>
</p>

---

### 3. Free 6-DoF PH2 Screwdriver — Disturbance-Robust 132D Residual PPO ([`a32_ph2_screwdriver/`](a32_ph2_screwdriver/))

In-hand manipulation of a **free 6-DoF PH2 screwdriver** engaging a Phillips M6 screw with zero hand-tool or tool-screw welds. Trained via 132D residual PPO over a 55-cycle continuous reference gait under severe domain randomization (CoM offset up to `3.95 mm`, `1.75×` handle mass, `3.11 mNm` thread resistance, and random lateral impulse pushes). Achieves **`68/68` (100%)** robustness pass rate and **`+9.94` continuous turns** over `50 s` under 13 lateral impulses.

<p align="center">
  <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.2.0/02_a32_ph2_screwdriver_dr15_compare_1x.mp4">
    <img src="docs/media/demo1_ph2_dr15_compare.gif" alt="PH2 Screwdriver DR=1.5 Extreme Disturbance Comparison (1.0x)" width="100%"/>
  </a>
</p>
<p align="center">
  <sub><i>Left: open-loop reference collapses at 3.64 s (24.1° tilt, +0.40 turns). Right: 132D Residual PPO (<code>v3_robust</code>) smoothly turns +3.185 turns under extreme <code>DR=1.5</code> disturbances (&lt; 3.53° tilt). Also see <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.2.0/03_a32_ph2_screwdriver_50s_endurance_1x.mp4">50 s Endurance MP4 (+9.94 turns)</a>.</i></sub>
</p>

---

## Benchmark Summary

| Task & Package | Method & Action Space | Key Verified Metric (Independent Held-Out Audit) | Contact & Safety Audit | Open-Loop Replay | Detailed Report |
|---|---|---|---|---|---|
| **4×5 Multi-Knob Board**<br>[`a32_multi_knob/`](a32_multi_knob/) | Staggered 3-finger IK gait + **13D Residual PPO** (104D obs) + fixed quintic transit | **`24/24` (100%)** @ **`95.3 RPM`**<br>4-knob rollout: `+48.14` turns in `39.1 s` (`94.7 RPM`) | **T/I/M = `31.4 / 34.0 / 34.6%`** (`min ≥ 26%`)<br>Pad `96.0%` · Neighbor **`0.00 N`** · Transits **`0.000 N`** | `1,955` steps<br>`err = 0.0` | [Doc](docs/a32-multi-knob-4x5-demo-20261216.md) |
| **Single Board Knob (25 mm)**<br>[`a32_knob_board/`](a32_knob_board/) | Direct **12D Tripod Velocity PPO** (96D obs) + 1-DoF axial `wrist_z` | **`12/12` @ `108.0 RPM`** (`1.800 t/s`)<br>24-angle held-out: `22/24` (`98.7 RPM` qual mean) | Pad `95.0%` · Torque support `94.1%`<br>Board force **`0.00 N`** · Yaw `0.000°` | `337` steps<br>`err = 0.0` | [Doc](docs/a32-knob-board-speed-rl-20261215.md) |
| **Free PH2 Screwdriver**<br>[`a32_ph2_screwdriver/`](a32_ph2_screwdriver/) | 55-cycle reference gait + **132D Residual PPO** (20-DoF finger control) | **`68/68` (100%)** under `DR = 1.0–1.5`<br>50 s endurance: **`+9.94` turns** (`10.0 mm` flush) | Free 6-DoF tool · Max tilt `2.32°` (50 s)<br>13 lateral impulses · Yaw `0.000°` | Bit-exact verified | [Ref](docs/a32-ph2-continuous-20261209.md) · [RL](docs/a32-ph2-residual-rl-20261210.md) |

---

## Architecture & Physical Contracts

```mermaid
flowchart LR
    subgraph Learner["RL Learner (Python 3.10 · PyTorch CUDA · SB3 PPO)"]
        P["PPO Policy + VecNormalize"]
    end
    subgraph Workers["Parallel CPU Physics Workers (Python 3.12 · Newton 1.9 · SolverMuJoCo)"]
        W1["Worker 1..N (Zero-copy Binary IPC)"]
        G["Staggered Reference Gait + Residual Mixer"]
        M["Native MuJoCo Elliptic Contacts + Self-Collision"]
    end
    subgraph Audit["Independent Verification & 1.0x Rendering"]
        A["24-Angle 360° Audit + Bit-Exact Open-Loop Replay"]
        R["Multi-Worker OSMesa Dual-View 1280×720 @ 25fps"]
    end

    P -- "12D / 13D / 20D Finger Actions" --> W1
    W1 --> G --> M
    M -- "Translation-Invariant Obs + Per-Finger CW Torque Audit" --> P
    P -. "Frozen Best Weights" .-> A --> R
```

### Enforced Simulation Contracts
1. **Pure Contact-Driven Physics**: Every step asserts `qfrc_applied == 0` and `xfrc_applied == 0` on all screws, knobs, and tools; zero screw/tool actuators and zero weld constraints.
2. **Belly-Pad & Tangential Torque Auditing**: Contact forces are decomposed per contact in native MuJoCo frames into each active finger's distal belly-pad zone (`thumb`, `index`, `middle`) and clockwise tightening torque (`-Z`) along the screw axis.
3. **Zero Wrist Yaw**: Wrist joints are strictly translational (`wrist_z` during turning, or 3-DoF Cartesian `wrist_x, wrist_y, wrist_z` during multi-knob transits) — fingers provide 100% of rotational work.
4. **Explicit Simulation Scope**: All PD gains, effort caps (`0.6 Nm`), joint slew rates, friction parameters, hand self-collision carrier knuckle excludes (5 co-located MCP/CMC pairs), and pre-engaged ideal helical equality constraints (`z = -pitch * theta / (2*pi)`) are explicit simulation assumptions, not hardware-calibrated parameters.

---

## Repository Structure

```text
dexterous-screwing/
├── a32_multi_knob/         # 4x5 (20-knob) 3-finger cooperative residual PPO, all-20 sequential demo & tracking renderer
├── a32_knob_board/         # Single 25 mm 6-lobe star knob high-speed 12D PPO & dual-view renderer
├── a32_ph2_screwdriver/    # Free 6-DoF PH2 screwdriver 55-cycle reference, 132D residual PPO & comparison renderer
├── docs/                   # Detailed experiment reports, physics contracts & inline README preview media
│   └── media/              # Compact auto-playing GIF previews (full-HD 1.0x MP4s hosted on GitHub Releases)
├── pyproject.toml
└── README.md
```

---

## Quick Start

### Environment Split (Dual-Env Binary IPC)
Physics workers run in an isolated **Python 3.12 + Newton 1.9 + MuJoCo 4.1** environment while the PPO learner and OSMesa video renderer run in **Python 3.10 + PyTorch CUDA + Stable-Baselines3**, communicating over detached binary pipes (immune to Warp stdout banners).

### Running Any Demo Pipeline (via Slurm)

```bash
# 1. 4x5 Multi-Knob: Build scene, verify clearances, run 1-GPU CUDA smoke & cooperative training
python -m a32_multi_knob.verify_scene
python -m a32_multi_knob.build_tripod_gait
sbatch a32_multi_knob/run_smoke_gpu.sbatch
sbatch a32_multi_knob/run_train_gpu.sbatch

# Run continuous sequential multi-knob assembly + bit-exact open-loop replay + 1.0x dual-view video
sbatch a32_multi_knob/run_all20_demo.sbatch /path/to/best_checkpoint_dir

# 2. Single 25 mm Star Knob High-Speed PPO
python -m a32_knob_board.verify_scene
sbatch a32_knob_board/run_smoke_gpu.sbatch
sbatch a32_knob_board/run_train_gpu.sbatch

# 3. Free 6-DoF PH2 Screwdriver Disturbance-Robust Residual PPO
sbatch a32_ph2_screwdriver/run_residual_rl.sbatch
sbatch a32_ph2_screwdriver/render_residual_videos.sbatch
```

---

## Releases & Full-HD 1.0x Demo Videos

All verified `1280×720 @ 25 fps` 1.0x real-time MP4 videos are attached to [GitHub Release `v0.2.0`](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.2.0):
- `00_a32_multi_knob_4x5_3finger_coop_1x.mp4` — 4×5 board 3-finger cooperative 4-knob sequential assembly (`39.16 s`, `94.7 RPM`, T/I/M = `31/34/35%`)
- `01_a32_knob_board_25mm_highspeed_ppo_107rpm_1x.mp4` — Single 25 mm 6-lobe star knob high-speed PPO (`6.80 s`, `107.0 RPM`, `0.00 N` board force)
- `02_a32_ph2_screwdriver_dr15_compare_1x.mp4` — PH2 screwdriver extreme `DR=1.5` disturbance side-by-side comparison (`15.44 s`)
- `03_a32_ph2_screwdriver_50s_endurance_1x.mp4` — PH2 screwdriver `50 s` endurance under 13 lateral impulses (`+9.94` turns flush)

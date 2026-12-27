<div align="center">

# Dexterous Screwing

**High-Speed & Disturbance-Robust Multi-Finger Dexterous Screwing on the A3.2 20-DoF Anthropomorphic Hand**

[![Simulation](https://img.shields.io/badge/Physics-Newton%201.9%20%7C%20SolverMuJoCo-0A66C2?style=flat-square)](https://github.com/newton-physics/newton)
[![RL](https://img.shields.io/badge/RL-PyTorch%20%7C%20SB3%20PPO-EE4C2C?style=flat-square)](https://stable-baselines3.readthedocs.io/)
[![Hand](https://img.shields.io/badge/Hand-A3.2%2020--DoF%20Left%20Hand-2EA44F?style=flat-square)](#architecture--physical-contracts)
[![Playback](https://img.shields.io/badge/All%20Videos-1.0x%20Real%20Sim%20Time-8957E5?style=flat-square)](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.4.0)
[![Sim2Real](https://img.shields.io/badge/Sim--to--Real-Pure%20Proprioception%20%7C%20%E2%89%A44N-FF6F00?style=flat-square)](a32_knob_sim2real/)

*Pure finger-contact manipulation — zero tool/knob actuators, zero external torque injection, zero weld constraints, and strictly `0.0°` wrist yaw.*

[Watch Full-HD 1.0x MP4 & Deploy Bundle (`v0.4.0`)](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.4.0) · [Sim-to-Real Deploy Guide](a32_knob_sim2real/README.md) · [Tianji MARVIN Real-Hardware Guide](docs/tianji-real-hardware-deploy.md) · [Benchmark Summary](#benchmark-summary) · [Quick Start](#quick-start) · [Repo Map](docs/repo-map.md) · [Dev Workflow](docs/development-workflow.md)

</div>

---

## Visual Showcase (All 1.0x Real Simulation Time)

> Click any preview below to watch or download the **Full-HD `1280×720 @ 25 fps` 1.0x real-time MP4** from [Release `v0.4.0`](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.4.0) / [`v0.3.0`](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.3.0).

### 1. Sim-to-Real Hardware-Ready Single Knob — 100% Fixed Wrist, Pure Proprioception & `≤ 4.0 N` Force-Safe ([`a32_knob_sim2real/`](a32_knob_sim2real/))

Direct-to-hardware single-knob screwing via **Asymmetric Actor-Critic PPO** (`240D` privileged Critic during training → **`197D` pure-proprioception Actor** exported as a **`489 KB` zero-dependency NumPy bundle**, `0.0` privileged leakage verified, **`0.20–0.27 ms`** per 50 Hz step). Runs with a **100% frozen fixed wrist (`nu == 20`, zero arm-hand coupling)** and **no tactile/current/vision sensors**, achieving **`84 / 84` (100%)** across all held-out suites: **`24/24` nominal @ `63.8 RPM`** (**`97.17% ≤ 4.0 N`**, `P50 = 1.44 N`, `P90 = 2.24 N`, `0.00 N` board force), **`36/36` full `DR=1.0` @ `56.3 RPM`** (`±3.5 mm` XY, `±2 mm` Z, `±2°/±4°` mount, `0.5–15 mNm` threads, `±25%` PD, `0–40 ms` delay, encoder bias/noise; **`90.72% ≤ 4.0 N`**, `P90 = 3.70 N`), and **`24/24` OOD `DR=1.3` @ `47.8 RPM`** (`88.8% ≤ 4.0 N`, `P90 = 3.88 N`).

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

Photo-matched **4×5 (20-knob)** birch board where **all 20 black 6-lobe star M6 knobs are full 2-DoF dynamic helical screws** (`nq = 63, nu = 23`, zero wrist yaw). A 64-knot staggered 3-finger tripod reference gait + **13D Residual PPO** (12D joint residual + 1D adaptive cadence up to `5.2 Hz`, 104D translation-invariant obs) tightens **all `20 / 20` knobs sequentially (`+240.65` total turns)** in a single unbroken **`174.46 s`** Newton `SolverMuJoCo` rollout at **`101.9 RPM` mean** (`97.3–105.8 RPM`; **`24/24 @ 105.1 RPM`** held-out 360° audit), with genuine 3-finger cooperation on every knob (`T/I/M ≥ 15.9%`, `48.5%` simultaneous multi-finger contact), **`0.000 N`** neighbor collision force across all 20 knobs and all 19 serpentine quintic transits, and bit-exact **`8,723`-step** open-loop deterministic replay (`err = 0.0`).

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

In-hand manipulation of a **free 6-DoF PH2 screwdriver** engaging a Phillips M6 screw with zero hand-tool or tool-screw welds. Trained via 132D residual PPO over a 55-cycle continuous reference gait under severe domain randomization (CoM offset up to `3.95 mm`, `1.75×` handle mass, `3.11 mNm` thread resistance, and random lateral impulse pushes). Achieves **`68/68` (100%)** robustness pass rate and **`+9.94` continuous turns** over `50 s` under 13 lateral impulses.

<p align="center">
  <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.3.0/02_a32_ph2_screwdriver_dr15_compare_1x.mp4">
    <img src="docs/media/demo1_ph2_dr15_compare.gif" alt="PH2 Screwdriver DR=1.5 Extreme Disturbance Comparison (1.0x)" width="100%"/>
  </a>
</p>
<p align="center">
  <sub><i>Left: open-loop reference collapses at 3.64 s (24.1° tilt, +0.40 turns). Right: 132D Residual PPO (<code>v3_robust</code>) smoothly turns +3.185 turns under extreme <code>DR=1.5</code> disturbances (&lt; 3.53° tilt). Also see <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.3.0/03_a32_ph2_screwdriver_50s_endurance_1x.mp4">50 s Endurance MP4 (+9.94 turns)</a>.</i></sub>
</p>

---

## Benchmark Summary

| Task & Package | Method & Action Space | Key Verified Metric (Independent Held-Out Audit) | Contact & Safety Audit | Open-Loop Replay | Detailed Report |
|---|---|---|---|---|---|
| **Sim-to-Real Single Knob (`≤ 4 N`)**<br>[`a32_knob_sim2real/`](a32_knob_sim2real/) | **Asymmetric PPO** (`197D` pure proprioception Actor, **100% Fixed Wrist `nu=20`**) + gentle 3-finger tripod gait | **`84/84` (100%)**:<br>Nom `24/24` @ **`63.8 RPM`**<br>`DR=1.0` `36/36` @ **`56.3 RPM`**<br>`DR=1.3` `24/24` @ **`47.8 RPM`** | **Nom `97.2% ≤ 4.0 N`** (`P90 = 2.24 N`, board `0.00 N`)<br>**`DR=1.0` `90.7% ≤ 4.0 N`** (`P90 = 3.70 N`)<br>Zero-dep NumPy `0.27 ms` / step | `423` steps<br>`err = 0.0` | [Deploy Guide](a32_knob_sim2real/README.md) |
| **4×5 All-20-Knobs Board**<br>[`a32_multi_knob/`](a32_multi_knob/) | Staggered 3-finger IK gait + **13D Residual PPO** (104D obs) + serpentine quintic transit | **`24/24` (100%) @ `105.1 RPM`**<br>All-20 rollout: **`20/20` (`+240.65` turns)** in `174.5 s` (**`101.9 RPM`** mean) | **3-finger coop on all 20/20** (`T/I/M = 20.6/30.5/48.9%`, `multi = 50.3%`, `pad = 98.4%`)<br>Neighbor **`0.000 N`** · All 19 transits **`0.000 N`** | `8,723` steps<br>`err = 0.0` | [Doc](docs/a32-multi-knob-4x5-demo-20261216.md) |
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
        R["Streaming Multi-Worker OSMesa 1280×720 @ 25fps"]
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
├── a32_knob_sim2real/      # Hardware-ready fixed-wrist <=4N single-knob PPO, A3.2 SDK 2.0.0 bridge, Tianji MARVIN arm adapter & 27-DoF demos
├── a32_multi_knob/         # 4x5 (20-knob) 3-finger cooperative residual PPO, all-20 sequential demo, live Tianji deployer & renderer
├── a32_knob_board/         # Single 25 mm 6-lobe star knob high-speed 12D PPO & dual-view renderer
├── a32_ph2_screwdriver/    # Free 6-DoF PH2 screwdriver 55-cycle reference, 132D residual PPO & comparison renderer
├── docs/                   # Experiment reports, real-hardware deploy guide, repo-map, dev workflow & preview media
│   ├── tianji-real-hardware-deploy.md  # Tianji MARVIN M6-S + A3.2_v1.2 (SDK 2.0.0) wiring, preflight & go/no-go guide
│   ├── repo-map.md         # Single-page index of packages, entrypoints & platform dependency pin
│   ├── development-workflow.md  # Context management, artifact hygiene & dual-track async review rules
│   └── media/              # Auto-playing inline GIF teasers & final-state showcase image
├── scripts/
│   └── repo_guard.py       # Public-safe hygiene check (secrets, forbidden files, links & syntax)
├── tests/
│   ├── test_v12_sdk200_dual_hand.py  # CPU tests for A3.2_v1.2 symmetry, SDK 2.0.0 & chirality guard
│   └── test_tianji_arm_adapter.py    # CPU tests for Tianji MARVIN adapter, A3.2 wire bridge & real deployers
├── pyproject.toml
└── README.md
```

---

## Quick Start

### Environment Split (Dual-Env Binary IPC)
Physics workers run in an isolated **Python 3.12 + Newton 1.9 + MuJoCo 4.1** environment while the PPO learner and OSMesa video renderer run in **Python 3.10 + PyTorch CUDA + Stable-Baselines3**, communicating over detached binary pipes (immune to Warp stdout banners).

### Running Any Demo Pipeline (via Slurm)

```bash
# 0. Tianji MARVIN M6-S + A3.2_v1.2 (SDK 2.0.0) Pure-CPU Preflight, Dry-Run & 27-DoF Simulation Demos
#    See docs/tianji-real-hardware-deploy.md for live hardware setup & physical-site Go/No-Go checklist.
python3 -m a32_knob_sim2real.preflight_real_deploy --bundle /path/to/dual_deploy_bundle --hand-side left --task single_screw --run-dry-run
python3 -m a32_knob_sim2real.deploy_real_hand --bundle /path/to/dual_deploy_bundle --hand-side left --dry-run --seconds 6.0
python3 -m a32_multi_knob.deploy_real_multi_screw --bundle /path/to/dual_deploy_bundle --hand-side left --obs-modality no_tactile --preflight --run-dry-run
python3 -m a32_knob_sim2real.run_tianji_demos --mode single --hand-side left --obs-modality no_tactile --bundle /path/to/dual_deploy_bundle --out-dir /tmp/tianji_demo

# 0b. Sim-to-Real Single-Knob Training Pipeline (Slurm)
sbatch a32_knob_sim2real/run_build_verify.sbatch
sbatch a32_knob_sim2real/run_smoke_gpu.sbatch
sbatch a32_knob_sim2real/run_train_gpu.sbatch
sbatch a32_knob_sim2real/run_polish_gpu.sbatch
sbatch a32_knob_sim2real/run_cert_render.sbatch

# 1. 4x5 All-20-Knobs Sequential Assembly: Scene verify -> 3-finger IK gait -> 1-GPU PPO -> All-20 demo & video
python -m a32_multi_knob.verify_scene
python -m a32_multi_knob.verify_all20_scene
python -m a32_multi_knob.build_tripod_gait
sbatch a32_multi_knob/run_smoke_gpu.sbatch
sbatch a32_multi_knob/run_train_fast_gpu.sbatch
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

All verified `1280×720 @ 25 fps` 1.0x real-time MP4 videos and deployable bundles are hosted on GitHub Releases:
- **[Release `v0.4.0`](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.4.0)** — **Sim-to-Real Fixed-Wrist Single-Knob (`≤ 4.0 N`, Pure Proprioception)**:
  - `00_a32_knob_sim2real_fixed_wrist_4N_1x.mp4` (`30.36 s`, `26.54 MB`, 3-clip Nominal + `DR=1.0` showcase with live per-finger `4.0 N` force gauge)
  - `a32_knob_sim2real_deploy_bundle_v0.4.0.tar.gz` (`901 KB`, standalone pure-NumPy `actor_policy_weights.npz` + `deploy_config.json` + TorchScript + 84-episode certification JSON)
- **[Release `v0.3.0`](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.3.0)** — Multi-Knob, High-Speed Single Knob & Free PH2 Screwdriver:
  - `00_a32_multi_knob_4x5_all20_102rpm_1x.mp4` — **4×5 All-20-Knobs Sequential Assembly** (`174.52 s`, `20/20` knobs, `+240.65` turns, `101.9 RPM`, `0.000 N` neighbor force, `8,723`-step exact replay)
  - `01_a32_knob_board_25mm_highspeed_ppo_107rpm_1x.mp4` — Single 25 mm 6-lobe star knob high-speed PPO (`6.80 s`, `107.0 RPM`, `0.00 N` board force)
  - `02_a32_ph2_screwdriver_dr15_compare_1x.mp4` — PH2 screwdriver extreme `DR=1.5` disturbance side-by-side comparison (`15.44 s`)
  - `03_a32_ph2_screwdriver_50s_endurance_1x.mp4` — PH2 screwdriver `50 s` endurance under 13 lateral impulses (`+9.94` turns flush)

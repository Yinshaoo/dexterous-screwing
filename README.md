# Dexterous Screwing with A3.2 Left Hand (`Newton 1.9 / SolverMuJoCo`)

Dexterous multi-finger screwing benchmark and reinforcement learning policies on the **A3.2 20-DoF anthropomorphic left hand** (`tsensei_v3_2_20d_1204`) simulated with **Newton 1.9 (`SolverMuJoCo`)** and trained with **PyTorch / Stable-Baselines3 PPO**.

All three tasks share strict physical contact fidelity:
- Full hand self-collision enabled (excluding only the 5 co-located carrier-bridged MCP/CMC knuckle pairs).
- Zero tool/knob actuators, zero external torque/force injection (`qfrc_applied == 0`, `xfrc_applied == 0`), zero weld constraints, and strictly **zero wrist yaw** (all tightening rotation comes purely from finger-pad contact friction & form closure).
- All PD gains, torque caps, slew limits, friction, and pre-engaged ideal helical constraints are explicit simulation assumptions rather than hardware-calibrated parameters.

---

## Included Tasks & Demos

### 1. [`a32_ph2_screwdriver/`](a32_ph2_screwdriver/) — Robust PH2 Screwdriver Manipulation (132D Residual PPO)
- **Setup**: Free 6-DoF PH2 screwdriver + M6 Phillips screw in wood block; 20-DoF finger control over a 55-cycle continuous multi-finger reference gait.
- **Method**: 132D observation residual PPO trained under strong domain randomization (handle CoM eccentricity, mass, thread friction/damping, and random lateral impulse disturbances).
- **Verified Results (`v3_robust`)**:
  - `68 / 68` (100%) pass rate across severe randomized disturbances (`DR = 1.0–1.5`).
  - `50 s` endurance test under 13 lateral impulses: continuous `+9.94` turns (`10.0 mm` flush), max screwdriver tilt `2.32°`.
  - Extreme `DR = 1.5` comparison (`seed = 4011`): open-loop reference collapses at `3.64 s` (`24.1°` tilt, `+0.40` turns) vs residual PPO smoothly tightening `+3.185` turns (`< 3.53°` tilt).
- Docs: [`docs/a32-ph2-continuous-20261209.md`](docs/a32-ph2-continuous-20261209.md), [`docs/a32-ph2-residual-rl-20261210.md`](docs/a32-ph2-residual-rl-20261210.md)

### 2. [`a32_knob_board/`](a32_knob_board/) — High-Speed Single 25 mm 6-Lobe Star Knob on Birch Board (PPO)
- **Setup**: 25 mm black 6-lobe petal/star M6 hand-knob on a hand-collidable birch board with steel flanged insert; 12D active tripod finger velocity actions (Ring/Little tucked clear) + bounded 1-DoF axial `wrist_z` follow.
- **Verified Results (`ppo-speed-29432`)**:
  - `12 / 12` full-360° evaluation: **`108.0 RPM` (`1.800 turns/s`)**, `+12.02` turns (`12 mm` flush) in `6.74 s`, `0.00 N` board collision force, `0.000°` wrist yaw, bit-exact open-loop replay (`0.0` error).
  - `24`-angle held-out 360° audit: `22 / 24` qualified (`1.645 turns/s` mean across all 24 angles).
- Docs: [`docs/a32-knob-board-speed-rl-20261215.md`](docs/a32-knob-board-speed-rl-20261215.md)

### 3. [`a32_multi_knob/`](a32_multi_knob/) — 4×5 (20-Knob) Birch Board: 3-Finger Cooperative Residual PPO & Sequential Board Assembly
- **Setup**: Photo-matched **`4 × 5 = 20`** black 6-lobe star M6 knobs (`56 × 62 mm` grid on a `0.24 × 0.32 × 0.03 m` birch board). Includes both a 3×3 neighborhood training scene (`a32_train_neighborhood.xml`, active knob + all 8 physical neighbors) and full 20-knob sequential assembly scenes (`a32_demo_4x5_board.xml` and `a32_demo_4x5_all20.xml`, 3-DoF zero-yaw Cartesian wrist).
- **Method**:
  1. Exact pad-frame IK solves a smooth 64-knot **staggered 3-finger tripod reference gait** (Thumb + Index + Middle alternating CW relay).
  2. **13D Residual PPO** (12D low-pass joint residual + 1D adaptive gait cadence; 104D translation-invariant observation) maximizes real turning speed while enforcing balanced 3-finger CW torque sharing and zero neighbor collisions.
  3. **Fixed quintic minimum-jerk Cartesian wrist transits** lift `+42 mm` clear above all 20 knobs and step knob-to-knob sequentially with zero collisions and zero yaw.
- **Verified Results (4-Knob 4×5 Demo `demo-31118`, with unlocked high-speed All-20-Knob run in progress)**:
  - Independent 24-angle 360° audit: **`24 / 24` (100%)**, **`95.26 RPM`**, balanced 3-finger CW torque share **Thumb `31.4%` / Index `34.0%` / Middle `34.6%`** (`min >= 26.0%` across all 24 angles), `96.0%` belly-pad purity, `0.00 N` neighbor collision force.
  - Continuous 4-knob sequential rollout: `4 / 4` knobs tightened `+12.0` turns (`+48.14` total turns, `94.67 RPM`), all 3 transits `0.000 N` board/neighbor force, bit-exact 1,955-step open-loop replay (`max_qpos_err = 0.0`, `max_turns_err = 0.0`).
- Docs: [`docs/a32-multi-knob-4x5-demo-20261216.md`](docs/a32-multi-knob-4x5-demo-20261216.md)

---

## Repository Layout

```text
.
├── a32_ph2_screwdriver/    # Demo 1: PH2 screwdriver 132D residual PPO + evaluation & video renderer
├── a32_knob_board/         # Demo 2: Single 25mm 6-lobe star knob high-speed PPO + renderer
├── a32_multi_knob/         # Demo 3: 4x5 20-knob 3-finger cooperative residual PPO + sequential demo
├── docs/                   # Detailed experiment logs, physics contracts, and verified audit reports
├── pyproject.toml
└── README.md
```

> **Note on Large Binary Assets**: Trained model weights (`.zip` / `.pkl`), rendered MP4 videos, and Slurm logs are excluded from git via `.gitignore` and stored in external shared storage.

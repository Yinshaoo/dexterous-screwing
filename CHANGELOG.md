# Changelog

All notable engineering and benchmark milestones for `dexterous-screwing` are documented in this file.

## [Unreleased] — V5.5 0-GPU Pure-CPU Residual RL & V5.4b Low-Grip Big-Stroke Integration

### Added
- **`a32_ph2_screwdriver/v5p5_residual_rl/`**: Self-contained 0-GPU pure-CPU (`CUDA_VISIBLE_DEVICES=""`, `--gres=none`) residual RL package for Deli DL260002B PH2 screwing on `A3.2_v1.2`:
  - `physics_ruler.py`: M4x0.7 self-locking thread contract (`k_lock = 3.70e-4 N*m/N`, pure axial load `0/-1/-3/-5 N -> 0.000 rad/s`), verified palmar `visual_1` `SoftPadClassifier`, Thor 2-pole filter & Z-follower constants, and Deli DL260002B 9-capsule + 6-rib geometry spec.
  - `sim_backend.py`: Isolated Newton 1.9 / `SolverMuJoCo` 4.1 CPU backend for V5.4b/V5.5 Deli DL260002B scenes (leaves existing `a32_ph2_screwdriver/env_ph2.py` and `scene_ph2.py` untouched).
  - `v5p5_env.py` & `v5p5_worker.py`: 2 kHz residual RL environment and binary-IPC CPU worker with Thor 2-pole cascaded EMA filter (`beta=0.60`, `slew=4.1 rad/s`, `accel=125.0 rad/s^2`, pinky `1.0 s` ease-in, `j16 >= 8.5 deg`), Thor Z-descent follower (`0.14 mm/s`, `f_pause=1.30 N`), continuous fluted-handle & mounting DR, mid-episode Sudden Push/Jam shocks, and gentle-force reward.
  - `actor_numpy.py` & `train_v5p5_ppo.py`: Asymmetric Actor-Critic pure-CPU PPO trainer (`152D -> 20D` Thor 8790 interface-compatible or `195D -> 21D` with bounded phase rate) with verified `0.0` privileged leakage and standalone pure-NumPy actor export (`< 1e-6` PyTorch parity).
  - `eval_v5p5_harvest.py`: Parallel 0-GPU 2 kHz same-ruler evaluator (nominal 8 s/30 s, DR-20, Push/Jam-10, Real Fluted-8, Torque-4, Eccentricity-12).
  - `run_v5p5_arm.sbatch` & `submit_v5p5_all4.sh`: Strictly `--gres=none` pure-CPU Slurm templates with `${REPO_ROOT}` and `${DATA_ROOT}` overrides.
  - `champion_manifest.json`: Sanitized champion & 10-policy scorecard metadata + SHA-256 hashes of external NumPy actor weights.
- **`tests/test_v5p5_residual_rl.py`**: 11 new 0-GPU regression unit tests (`183` total CPU tests across 12 suites) covering M4 self-locking pure axial load, `152D`/`195D` zero privilege leakage, `< 1e-6` NumPy-vs-PyTorch parity, `py_compile`, `--gres=none` Slurm hygiene, `champion_manifest.json` integrity, and `scripts/repo_guard.py`.

### Verified Simulation Results (V5.4b Open-Loop vs V5.5 Champion `A0_final`)
- **V5.4b Low-Grip Big-Stroke Open-Loop** (Deli DL260002B, `mean_z = 155.79 mm`, 2 kHz honest self-locking ruler):
  - `V5.4b_Calm_OL` (`1.67 Hz`): `11.13 RPM` (30 s, `0` drops, `0.000 N` non-distal, `R_pad = 98.8%`, `clr = +0.84 mm`).
  - `V5.4b_Mid_OL` (`1.92 Hz`): `12.29 / 12.56 RPM` (`mu=1.6/1.1`, 30 s), `DR-20 4/20`, `Push/Jam-10 1/10`, `Real Fluted-8 1/8`, `15/30 mNm 6.39 / 0.48 RPM`, `Ecc-12 9/12`.
- **V5.5 Champion `A0_final`** (`v5p5_a0_mid_dq_dr`, 3.00M pure-CPU steps, `152D -> 20D` Thor 8790 interface-compatible):
  - `26.91 / 26.91 RPM` (`mu=1.6/1.1`, 30 s, `+119%` vs `V5.4b_Mid_OL`), `0.000 N` non-distal, `0/0%` Thor filter clip, `f4_mean = 1.18 N` (`22.8 RPM/N`), `fzUp = 0.021 N` (`-75%`), `maxTilt = 1.87 deg` (`-28%`).
  - `DR-20: 13/20 (65%)`, `Push/Jam-10: 6/10 (60%, 0.05 s recovery)`, `Real Fluted-8: 8/8 @ 24.51 RPM`, `Ecc-12: 12/12`, `15/30 mNm: 23.39 / 18.73 RPM` (`0` drops).
  - Runner-up `A1_final` (`195D -> 21D` phase-rate): highest `DR-20 17/20 (85%)`, `clr = +0.002 mm`, `R_pad = 86.7%`, `23.67 RPM`, requires 195D/21D interface extension.

### Honest Caveats & Deployment Boundary
- **Simulation-verified ONLY (`SIM_VERIFIED_ONLY_NOT_DEPLOYED_TO_THOR`)**: V5.5 has **NOT** been deployed to physical Thor real hardware yet.
- **`R_pad = 82.1%` (`< 99%`)**: Index (`100%`) and Middle (`100%`) stay fully on palmar `visual_1`; off-pad share comes from Thumb (`73.6%` on curved lateral `visual_1` flank, `0%` dorsal nail shell) and Ring (`3.2%` radial-palmar rim) during the `84 deg/cyc` twist stroke.
- **`clr = -0.021 mm`**: Hairline 21-micron graze between `index_middle_phalanx` and `middle_middle_phalanx` (`A0_best` preserves strictly positive `+0.022 mm` if a hard `clr > 0` gate is required).
- **`overZ = -7.22 mm` (30 s final Z-follower lag)**: At `26.91 RPM`, the M4 screw advances `9.43 mm` in 30 s vs `2.21 mm` Thor Golden Stable V4 Z-follower descent capped at `0.14 mm/s` (`f_pause = 1.30 N`), leaving a `-7.22 mm` final lag (avoiding steady-state Z-follower over-descent while transient contact forces still require hardware force monitoring). Bench-validate tuning `z_descent_max_vel_mm_s` toward **`~0.30 mm/s`** before any future real-robot Thor deployment at `26+ RPM`.
- **1-tick queued-delay pre-deployment alignment**: `A0_final` (`152D -> 20D`) is tensor-interface-compatible with Thor 8790, while pre-deployment alignment must verify the 1-tick (20 ms) queued-action FIFO delay in `v5p5_env.py` / `eval_v5p5_harvest.py` against `deploy_real_screwdriver.py`.

## [v0.5.0] — Tianji MARVIN M6-S Column Side-Mount PH2 `2x2` (`<= 4.0 N`) & Live 50 Hz Closed Loop
- Added live 50 Hz `SDK 2.0.0` PH2 real-hardware deployer (`a32_ph2_screwdriver/deploy_real_screwdriver.py`) with dual board+world `0.350 m` flange floor, `A32RealCompliantProfile`, pre-shaping empty-RX SOP 3.6/tail & two-phase open drains, per-joint sticky fault/over-current latch, Tier 1/2/3 gates, and signal-masked E-stop (`172` CPU tests across 11 suites).
- Published `v0.5.0` 1.0x HD MP4 release videos for column side-mounted Tianji M6-S + `A3.2_v1.2` PH2 `2x2` (`100.0% <= 4.0 N` @ 50 Hz).

## [v0.4.0] — Sim-to-Real Fixed-Wrist Single Knob (`A3.2_v1.2` + `SDK 2.0.0`, `<= 4.0 N`)
- Certified `A3.2_v1.2` `2x2` (`left/right x no_tactile/with_tactile`) single-knob & 4x5 20-knob sequential assembly stacks with `0.0` privileged leakage and standalone pure-NumPy deployment bundles.

## [v0.3.0] — Core Hand-Only Benchmarks
- Established initial hand-only 4x5 multi-knob (`20/20`, `101.9 RPM`), single star knob (`107.0 RPM`), and free 6-DoF PH2 screwdriver (`68/68` under `DR=1.0-1.5`, 50 s endurance `+9.94` turns) baselines.

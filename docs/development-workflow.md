# Development & Review Workflow

This guide defines the long-term engineering workflow for `dexterous-screwing` so changes stay minimal, auditable, physically sound, and cleanly synchronized with GitHub.

---

## 1. Mandatory Pre-Change Context Workflow

Before editing any file:
1. **Whole-Repo Overview First**: Read [`docs/repo-map.md`](repo-map.md) and run `git status --short` to orient on package boundaries, pinned dependencies, and working-tree state.
2. **On-Demand Context Only**: Inspect only the specific modules, configs, or docs relevant to the requested change—avoid loading unrelated packages or historical logs into context.
3. **Minimal, Behavior-Preserving Edits**: Prefer targeted diffs over broad refactors; keep scripts relocatable (`Path(__file__).resolve().parents[...]` in Python, `${REPO_ROOT:-...}` in batch scripts).

---

## 2. Physics & Verification Contracts

Every simulation, training, or deployment change must preserve these non-negotiable invariants:
- **Pure Contact-Driven Physics**: Zero external force/torque injection (`qfrc_applied == 0`, `xfrc_applied == 0` on screws/knobs/tools), zero screw/tool actuators, zero hand-object weld constraints, and strictly zero wrist yaw (`wrist_yaw == 0`).
- **No State Projection or Cheating**: Do not mutate screw/knob `qpos` directly or bypass mechanical URDF limits; explicit simulation assumptions (PD gains, effort caps, friction, ideal pre-engaged helical pitch) must remain documented as simulation assumptions rather than calibrated hardware specs.
- **Verification Order**: Static hygiene & syntax (`repo_guard.py` + `compileall`) → scene/contract verification → short smoke test → full training/independent held-out audit + open-loop exact replay.
- **Compute Hygiene (CPU vs GPU Allocation)**: Small-MLP PPO jobs whose physics rollouts execute on CPU (e.g., CPU MuJoCo / CPU Newton workers) **must** default to `--device cpu` and `--gres=none` (using CPU batch scripts such as `run_train_cpu.sbatch` / `run_polish_cpu.sbatch`) rather than allocating an idle GPU. Reserve `--gres=gpu:1` strictly for genuinely GPU-bound rollouts (e.g., Warp/CUDA vectorized simulation) or large neural models that actually saturate GPU utilization.

---

## 3. Intermediate Artifact Hygiene & Cleanup Lifecycle

- **Working Tree Cleanliness**: Never leave `MUJOCO_LOG.TXT`, `__pycache__/`, temporary `.sbatch` probes, or ad-hoc output folders in the repository. Enforce via `.gitignore` and `python3 scripts/repo_guard.py`.
- **External Run Storage**:
  - Check available disk space before starting large training or rendering jobs.
  - Retain champion checkpoints, final deploy bundles, certification JSONs, and release videos; mark superseded smoke/preview runs and stale batch logs for periodic pruning once verified.
  - Host full-HD `1.0x` MP4 videos and deploy tarballs on GitHub Releases rather than committing them to Git; keep only compact preview assets in [`docs/media/`](media/).
- **Zombie-File Rule**: Before deleting any tracked script or asset, confirm zero repo-wide references and record the deletion rationale in the commit message.

---

## 4. Dual-Track Async Review & GitHub Sync

To maximize engineering throughput without sacrificing review rigor, separate execution from review into two concurrent tracks:

1. **Track 1 — Immediate Usable State (Non-Blocking)**:
   - Make minimal, clean edits in a branch/worktree.
   - Run fast CPU checks immediately:
     ```bash
     python3 -m compileall -q a32_knob_sim2real a32_multi_knob a32_knob_board a32_ph2_screwdriver scripts
     python3 scripts/repo_guard.py
     ```
   - Commit locally so the next operational step (e.g., evaluation, rendering, or approved training) can proceed without blocking on code review.
2. **Track 2 — Independent Background Review & Sync**:
   - Launch an independent background reviewer agent against the commit diff and full-repo invariants:
     - Diff hygiene & unintended side effects
     - Full-repo consistency (`docs/repo-map.md`, `README.md`, `pyproject.toml`, `.gitignore`)
     - Physics anti-cheat & zero-privileged-leakage verification
     - `scripts/repo_guard.py` pass (zero secrets, internal IPs, forbidden files, or broken links)
   - Address any review findings cleanly, re-verify `repo_guard.py`, and push/merge to `origin/main` once green.

---

## 5. Active Hand, SDK 2.0.0 & Permanent 2×2 Policy Matrix Standard (`left/right × no_tactile/with_tactile`)

- **Official Hand Asset (`A3.2_v1.2`)**: New single-hand policies target official `AGIMani/hand-models` tag `A3.2_v1.2` (`shell/A3.2_v1.2`, wrist-flange origin `palm_link`, 24 convex collision hulls/hand, left + right URDFs). `a32_knob_sim2real` is decoupled from the removed `robot_sim.scenes.screwdriver` module via `hand_v12.py`; the other three legacy packages remain cleanly pinned on `platform-ae4adf9` (`tsensei_v3_2_20d_1204`) until migrated and retrained.
- **Hardware Control SDK (`2.0.0`)**: Real-hand export and deployment target `AGIMani/a3.2_cpp_sdk_v2` (`A3_SDK_VERSION = "2.0.0"`, `v2.0.0-docs-r3`), outputting 20D `a3::Joint` degrees (`setJointAnglesDeg`) clamped strictly inside SDK 2.0.0 rotary limits (`ThumbRoll [0, 119.75°]`, `ThumbFlex [0, 99.69°]`, 4-finger yaw `±20.05°`, whole-frame rejection guarded). Confirm right-hand linear linkage calibration against physical hardware delivery config before energizing a real right hand.
- **Permanent 2×2 Single-Hand Policy Standard (`hand_side × modality`)**: Every single-hand policy must be built and deployable across all four cells of the 2×2 matrix (`left`/`right` × `no_tactile`/`with_tactile`), with both modalities real-robot ready:
  1. **Axis 1 — Dual Left + Right Retention (Non-Mirroring Rule)**:
     - Every single-hand policy release retains both `left/` and `right/` entries in `dual_hand_manifest.json`.
     - Because standard screw threads are chiral (CW = tighten) and the `A3.2_v1.2` right hand is the palm-XZ mirror of the left hand, mirroring a left-hand CW tightening policy produces right-hand **CCW unscrewing**, not CW tightening.
     - Never fabricate a right-hand CW tightening policy by mirroring or copying a left-hand CW policy; train each side independently and mark any untrained side honestly as `pending_retrain`.
  2. **Axis 2 — Dual Modality Retention (`no_tactile` + `with_tactile`)**:
     - **`no_tactile`**: 100% pure-proprioception deployable Actor (zero tactile, zero motor current, zero vision, zero simulator-only privileged channels), verified with `0.0` leakage at export so the hand operates reliably even without tactile skins installed.
     - **`with_tactile`**: Proprioception + normalized 6-slot skin tactile proxy defined in [`a32_knob_sim2real/tactile_proxy.py`](../a32_knob_sim2real/tactile_proxy.py), aligned to `A3 C++ Control SDK 2.0.0` (`v2.0.0-docs-r3`) skin tactile protocol **`kFunTouchData` (`0x04`) / `touch()` / `zeroTouch()`** across all 6 slots (`kTouchSlotNum = 6`: slots `0..4` = thumb/index/middle/ring/little, slot `5` = palm/aux; `TouchSlot` modes `0=Adc`, `1=Force`, `2=Combined`).
     - **Heavy Tactile Domain Randomization (Sim-to-Real)**: `with_tactile` training must apply heavy tactile DR across gain (`0.5–2.0×`), deadzone, zero-baseline offset & drift (mimicking host-side 3 s max-baseline subtraction via `zeroTouch()`), latency buffering, per-slot packet dropout and persistent dead-slot masking, saturation ceilings, and strict NaN→0 replacement with explicit `touch_valid_mask[6]`.
     - **Strict Protocol Separation (`kFunTouchData 0x04` vs `setTouchIqFeed` CAN `0x212`)**: Skin tactile sensing comes **exclusively** from `kFunTouchData 0x04 / touch() / zeroTouch()`. Never conflate skin tactile readings with motor touch-key IQ feedforward (`setTouchIqFeed`, CAN `0x212` — not skin tactile sensing), and never substitute `setTouchIqFeed` for `with_tactile` skin inputs.
     - **Deploy-Time Contract & Hardware Calibration Gate**: Every exported bundle must declare `modality`, `tactile_schema_version`, and `tactile_feature_dim` and pass `tactile_contract_check()` at deploy time (strictly rejecting any `no_tactile` vs `with_tactile` mismatch). Uncalibrated `Adc`/`Force`/`Combined` skin arrays require physical real-hardware calibration and host-side 3 s max-baseline subtraction via `zeroTouch()` before real-robot deployment.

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

## 5. Active Hand, SDK 2.0.0 & Dual-Hand Retention Rules

- **Official Hand Asset (`A3.2_v1.2`)**: New single-hand policies target official `AGIMani/hand-models` tag `A3.2_v1.2` (`shell/A3.2_v1.2`, wrist-flange origin `palm_link`, 24 convex collision hulls/hand, left + right URDFs). `a32_knob_sim2real` is decoupled from the removed `robot_sim.scenes.screwdriver` module via `hand_v12.py`; the other three packages remain cleanly pinned on `platform-ae4adf9` (`tsensei_v3_2_20d_1204`) until migrated and retrained.
- **Hardware Control SDK (`2.0.0`)**: Real-hand export and deployment target `AGIMani/a3.2_cpp_sdk_v2` (`A3_SDK_VERSION = "2.0.0"`, `v2.0.0-docs-r3`), outputting 20D `a3::Joint` degrees (`setJointAnglesDeg`) clamped strictly inside SDK 2.0.0 rotary limits (`ThumbRoll [0, 119.75°]`, `ThumbFlex [0, 99.69°]`, 4-finger yaw `±20.05°`, whole-frame rejection guarded). Confirm right-hand linear linkage calibration against physical hardware delivery config before energizing a real right hand.
- **Dual Left + Right Policy Retention (Non-Mirroring Rule)**:
  - Every single-hand policy release retains both `left/` and `right/` entries in `dual_hand_manifest.json`.
  - Because standard screw threads are chiral (CW = tighten) and the `A3.2_v1.2` right hand is the palm-XZ mirror of the left hand, mirroring a left-hand CW tightening policy produces right-hand **CCW unscrewing**, not CW tightening.
  - Never fabricate a right-hand CW tightening policy by mirroring or copying a left-hand CW policy; train each side independently and mark any untrained side honestly as `pending_retrain`.

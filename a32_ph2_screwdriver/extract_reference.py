"""Extract a clean, periodic 1-cycle canonical reference from verified 55-cycle run 24846."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SOURCE_DIR = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-continuous-55c")
OUT_DIR = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-residual-rl")

PHASE_TO_ID = {
    "drive": 0,
    "reset_ring": 1,
    "reset_middle": 2,
    "reset_index": 3,
    "reset_thumb": 4,
    "settle": 5,
    "prethumb_align": 5,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rep = json.loads((SOURCE_DIR / "report.json").read_text())
    rows = json.loads((SOURCE_DIR / "trace.json").read_text())
    tape = np.load(SOURCE_DIR / "commands.npz", allow_pickle=False)

    q_home = tape["q_home"].astype(np.float64)
    hand_cmds = tape["hand_cmds"].astype(np.float64)
    phases = [str(r.get("phase", "init")) for r in rows[1:]]
    assert len(phases) == len(hand_cmds)

    # Locate initial_seat and start of each cycle cXX_drive
    seat_end = next(i for i, ph in enumerate(phases) if ph != "initial_seat")
    starts: dict[int, int] = {}
    for i, ph in enumerate(phases):
        if ph.endswith("_drive") and ph.startswith("c"):
            cid = int(ph[1:3])
            starts.setdefault(cid, i)

    seat_cmds = hand_cmds[:seat_end]
    c0_cmds = hand_cmds[starts[0]:starts[1]]
    c0_phase_ids = np.array(
        [PHASE_TO_ID[phases[i].split("_", 1)[1]] for i in range(starts[0], starts[1])],
        dtype=np.int32,
    )

    # Average all clean 79-step steady-state cycles across all 4 revolutions to cancel oval-handle yaw ripple!
    clean_cycles = []
    clean_ids = []
    ref_phase_ids = None
    for cm in rep["cycle_metrics"]:
        c = cm["cycle"]
        if c == 0 or c not in starts or (c + 1) not in starts:
            continue
        s, e = starts[c], starts[c + 1]
        if (e - s) == 79 and cm["delta_screw_deg"] >= 24.0 and cm["max_tilt_deg"] <= 2.8:
            clean_cycles.append(hand_cmds[s:e])
            clean_ids.append(c)
            if ref_phase_ids is None:
                ref_phase_ids = np.array(
                    [PHASE_TO_ID[phases[i].split("_", 1)[1]] for i in range(s, e)],
                    dtype=np.int32,
                )

    if len(clean_cycles) < 5:
        raise RuntimeError(f"Expected >= 5 clean 79-step cycles, found {len(clean_cycles)}")

    cycle_cmds = np.mean(np.stack(clean_cycles, axis=0), axis=0)
    # Smoothly blend the 2-step boundary wrap so cycle_cmds[-1] -> cycle_cmds[0] is C0-continuous
    gap = cycle_cmds[0] - cycle_cmds[-1]
    cycle_cmds[-2] += 0.25 * gap
    cycle_cmds[-1] += 0.65 * gap

    out_npz = OUT_DIR / "reference_cycle.npz"
    np.savez_compressed(
        out_npz,
        q_home=q_home,
        seat_cmds=seat_cmds,
        c0_cmds=c0_cmds,
        c0_phase_ids=c0_phase_ids,
        cycle_cmds=cycle_cmds,
        cycle_phase_ids=ref_phase_ids,
        source_scene_sha256=sha256(SOURCE_DIR / "a32_ph2_scene.xml"),
        source_commands_sha256=sha256(SOURCE_DIR / "commands.npz"),
    )

    meta = {
        "source_run": str(SOURCE_DIR),
        "source_job": "24846",
        "source_net_turns": rep["results"]["net_screw_turns"],
        "source_scene_sha256": sha256(SOURCE_DIR / "a32_ph2_scene.xml"),
        "source_commands_sha256": sha256(SOURCE_DIR / "commands.npz"),
        "reference_npz": str(out_npz),
        "reference_sha256": sha256(out_npz),
        "seat_steps": int(len(seat_cmds)),
        "c0_steps": int(len(c0_cmds)),
        "cycle_steps": int(len(cycle_cmds)),
        "averaged_cycle_ids": clean_ids,
        "averaged_cycle_count": len(clean_ids),
        "boundary_closure_l2_rad": float(np.linalg.norm(cycle_cmds[0] - cycle_cmds[-1])),
    }
    (OUT_DIR / "reference_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

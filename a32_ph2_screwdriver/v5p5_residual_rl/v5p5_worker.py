#!/usr/bin/env python3
"""Binary-IPC Newton 1.9 / MuJoCo 4.1 Worker for V5.5 Residual RL (strictly 0-GPU CPU-only)."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from a32_ph2_screwdriver.v5p5_residual_rl.v5p5_env import V5p5ResidualScrewEnv

IPC_MAGIC: int = 0xB5


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("stdin EOF")
        buf.extend(chunk)
    return bytes(buf)


def main() -> None:
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    stdout = os.fdopen(proto_fd, "wb", buffering=0)

    p = argparse.ArgumentParser(description="V5.5 0-GPU Binary-IPC RL Worker")
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--ref-npz", type=Path, default=None)
    p.add_argument("--enable-phase-rate", action="store_true")
    p.add_argument("--phase-rate-min", type=float, default=0.75)
    p.add_argument("--phase-rate-max", type=float, default=1.35)
    p.add_argument("--residual-max-rad", type=float, default=0.24)
    p.add_argument("--residual-alpha", type=float, default=0.55)
    p.add_argument("--episode-seconds", type=float, default=10.0)
    p.add_argument("--dr-level", type=float, default=0.0)
    p.add_argument("--eval-mode", type=str, default="train_dr")
    p.add_argument("--reward-preset", type=str, default="standard")
    p.add_argument("--seed", type=int, default=2027)
    args = p.parse_args()

    core = V5p5ResidualScrewEnv(
        args.scene_meta,
        ref_npz_path=args.ref_npz,
        enable_phase_rate=args.enable_phase_rate,
        phase_rate_min=args.phase_rate_min,
        phase_rate_max=args.phase_rate_max,
        residual_max_rad=args.residual_max_rad,
        residual_alpha=args.residual_alpha,
        episode_seconds=args.episode_seconds,
        dr_level=args.dr_level,
        eval_mode=args.eval_mode,
        reward_preset=args.reward_preset,
        seed=args.seed,
    )

    stdin = sys.stdin.buffer
    stdout.write(struct.pack("<BIII", IPC_MAGIC, core.policy_obs_dim, core.critic_obs_dim, core.act_dim))
    stdout.flush()

    while True:
        cmd = stdin.read(1)
        if not cmd or cmd == b"C":
            break
        if cmd == b"R":
            (seed_i,) = struct.unpack("<i", _read_exact(stdin, 4))
            seed = None if seed_i < 0 else int(seed_i)
            obs = core.reset(seed=seed)
            stdout.write(obs.astype(np.float32).tobytes())
            stdout.flush()
        elif cmd == b"D":
            (dr_lv,) = struct.unpack("<f", _read_exact(stdin, 4))
            core.dr_level = float(dr_lv)
            stdout.write(b"")
            stdout.flush()
        elif cmd == b"M":
            (mlen,) = struct.unpack("<I", _read_exact(stdin, 4))
            core.eval_mode = _read_exact(stdin, mlen).decode("utf-8")
            stdout.write(b"")
            stdout.flush()
        elif cmd == b"T":
            (ep_s,) = struct.unpack("<f", _read_exact(stdin, 4))
            core.episode_seconds = float(ep_s)
            core.max_active_steps = max(50, int(round(core.episode_seconds / 0.02)))
            stdout.write(b"")
            stdout.flush()
        elif cmd in (b"S", b"E"):
            act = np.frombuffer(_read_exact(stdin, core.act_dim * 4), dtype=np.float32)
            obs, rew, term, trunc, info = core.step(act, full_info=(cmd == b"E"))
            ib = json.dumps(info).encode("utf-8") if info else b""
            stdout.write(obs.astype(np.float32).tobytes())
            stdout.write(struct.pack("<fBBI", float(rew), int(term), int(trunc), len(ib)))
            if ib:
                stdout.write(ib)
            stdout.flush()
        else:
            raise ValueError(f"Unknown binary command: {cmd!r}")


if __name__ == "__main__":
    main()

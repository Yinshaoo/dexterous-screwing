"""High-throughput binary-IPC Newton 1.9 / SolverMuJoCo RL worker for Demo 1 (PH2 screwdriver reorientation).

Runs under `env-ae4adf9-mjcf` (Python 3.12 + Newton 1.9 + MuJoCo 4.1) and communicates over raw binary stdin/stdout
with the PyTorch/SB3 trainer running in `envs/rl` (Python 3.10). Redirects fd 1 -> fd 2 so Warp/MuJoCo diagnostic logs
never corrupt the binary protocol pipe.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np

from a32_screwdriver_reorient.env_reorient import (
    ACT_DIM,
    OBS_MODALITY_NO_TACTILE,
    VALID_OBS_MODALITIES,
    A32ReorientRLEnv,
)


IPC_MAGIC: int = 0xAB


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

    p = argparse.ArgumentParser(description="Binary-IPC Newton RL worker for Demo 1 PH2 reorientation.")
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--stage-mode", choices=["full", "stage2_only"], default="full")
    p.add_argument("--obs-modality", choices=list(VALID_OBS_MODALITIES), default=OBS_MODALITY_NO_TACTILE)
    p.add_argument("--eval-bucket", type=str, default=None)
    p.add_argument("--episode-seconds", type=float, default=12.0)
    p.add_argument("--dr-level", type=float, default=0.0)
    args = p.parse_args()

    core = A32ReorientRLEnv(
        args.scene_meta,
        stage_mode=args.stage_mode,
        obs_modality=args.obs_modality,
        episode_seconds=args.episode_seconds,
        dr_level=args.dr_level,
        eval_bucket=args.eval_bucket,
    )
    stdin = sys.stdin.buffer
    stdout.write(struct.pack("<BII", IPC_MAGIC, core.critic_obs_dim, ACT_DIM))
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
            stdout.write(b"\x01")
            stdout.flush()
        elif cmd == b"B":
            (blen,) = struct.unpack("<I", _read_exact(stdin, 4))
            bname = _read_exact(stdin, blen).decode("utf-8") if blen > 0 else ""
            core.eval_bucket = bname if bname else None
            stdout.write(b"\x01")
            stdout.flush()
        elif cmd in (b"S", b"E"):
            act = np.frombuffer(_read_exact(stdin, ACT_DIM * 4), dtype=np.float32)
            obs, rew, term, trunc, info = core.step(act, full_info=(cmd == b"E"))
            ib = json.dumps(info).encode("utf-8") if info else b""
            stdout.write(obs.astype(np.float32).tobytes())
            stdout.write(struct.pack("<fBBI", float(rew), int(term), int(trunc), len(ib)))
            if ib:
                stdout.write(ib)
            stdout.flush()
        elif cmd == b"Q":
            payload = json.dumps(
                {
                    "contract": core.sim.contract_summary(),
                    "stage_mode": core.stage_mode,
                    "obs_modality": core.obs_modality,
                    "policy_obs_dim": core.policy_obs_dim,
                    "priv_obs_dim": core.priv_obs_dim,
                    "critic_obs_dim": core.critic_obs_dim,
                    "eval_bucket": core.eval_bucket,
                    "dr_level": core.dr_level,
                }
            ).encode("utf-8")
            stdout.write(struct.pack("<I", len(payload)))
            stdout.write(payload)
            stdout.flush()
        else:
            raise ValueError(f"Unknown binary command: {cmd!r}")


if __name__ == "__main__":
    main()

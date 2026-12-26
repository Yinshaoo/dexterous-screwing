"""High-throughput binary-IPC Newton 1.9 / `SolverMuJoCo` RL worker for `A3.2_v1.2` PH2 screwdriver driving.

Runs under `env-ae4adf9-mjcf` (Python 3.12 + Newton 1.9 + MuJoCo 4.1) and communicates over raw binary stdin/stdout
with `train_ph2_ppo.py` (Python 3.10 + PyTorch/SB3). Redirects fd 1 -> fd 2 so Warp/MuJoCo logs go to the parent's
persistent stderr log file and NEVER corrupt the binary pipe or deadlock on `subprocess.PIPE`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np

from a32_knob_sim2real.tactile_proxy import MODALITY_NO_TACTILE, VALID_MODALITIES
from a32_ph2_screwdriver.rl_env_ph2 import ACT_DIM, A32PH2RLEnv


OBS_MODALITY_NO_TACTILE = MODALITY_NO_TACTILE
VALID_OBS_MODALITIES = VALID_MODALITIES


IPC_MAGIC: int = 0xAC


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

    p = argparse.ArgumentParser(description="Binary-IPC Newton RL worker for A3.2_v1.2 PH2 screwdriver.")
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--obs-modality", choices=list(VALID_OBS_MODALITIES), default=OBS_MODALITY_NO_TACTILE)
    p.add_argument("--episode-seconds", type=float, default=12.0)
    p.add_argument("--dr-level", type=float, default=0.0)
    p.add_argument("--eval-bucket", choices=["dr", "small", "nominal", "large"], default="dr")
    p.add_argument("--disable-bit-contacts", action="store_true")
    p.add_argument("--enable-mount-rpy-dr", action="store_true")
    p.add_argument("--enable-slew-pd-backlash-dr", action="store_true")
    p.add_argument("--enable-contact-compliance-dr", action="store_true")
    p.add_argument("--enable-multi-impulse-3d-pushes", action="store_true")
    p.add_argument("--gentle-force-shaping-scale", type=float, default=0.0)
    p.add_argument("--large-tail-prob", type=float, default=0.0)
    args = p.parse_args()

    core = A32PH2RLEnv(
        args.scene_meta,
        obs_modality=args.obs_modality,
        episode_seconds=args.episode_seconds,
        dr_level=args.dr_level,
        eval_bucket=args.eval_bucket,
        disable_bit_contacts=args.disable_bit_contacts,
        enable_mount_rpy_dr=args.enable_mount_rpy_dr,
        enable_slew_pd_backlash_dr=args.enable_slew_pd_backlash_dr,
        enable_contact_compliance_dr=args.enable_contact_compliance_dr,
        enable_multi_impulse_3d_pushes=args.enable_multi_impulse_3d_pushes,
        gentle_force_shaping_scale=args.gentle_force_shaping_scale,
        large_tail_prob=args.large_tail_prob,
    )
    stdin = sys.stdin.buffer
    stdout.write(struct.pack("<BIII", IPC_MAGIC, core.policy_obs_dim, core.critic_obs_dim, ACT_DIM))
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
            core.eval_bucket = _read_exact(stdin, blen).decode("utf-8")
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
                    "obs_modality": core.obs_modality,
                    "policy_obs_dim": core.policy_obs_dim,
                    "priv_obs_dim": core.priv_obs_dim,
                    "critic_obs_dim": core.critic_obs_dim,
                    "dr_level": core.dr_level,
                    "eval_bucket": core.eval_bucket,
                }
            ).encode("utf-8")
            stdout.write(struct.pack("<I", len(payload)))
            stdout.write(payload)
            stdout.flush()
        else:
            raise ValueError(f"Unknown binary command: {cmd!r}")


if __name__ == "__main__":
    main()

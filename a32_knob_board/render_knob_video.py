"""Render 1.0x real-time dual-view (Main + Close-Up) 1280x720 @ 25fps MP4 for A3.2 + 25 mm Star Knob Board."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


_G_MODEL = None
_G_DATA = None
_G_RENDERER = None
_G_OPT = None
_G_QMAP = None


def _init_worker(scene_xml: str, hand_joints: list[str], w: int, h: int) -> None:
    global _G_MODEL, _G_DATA, _G_RENDERER, _G_OPT, _G_QMAP
    _G_MODEL = mujoco.MjModel.from_xml_path(scene_xml)
    _G_DATA = mujoco.MjData(_G_MODEL)
    _G_RENDERER = mujoco.Renderer(_G_MODEL, height=h, width=w)
    _G_OPT = mujoco.MjvOption()
    _G_OPT.geomgroup[0] = 1
    _G_OPT.geomgroup[1] = 1
    _G_OPT.geomgroup[3] = 0
    _G_QMAP = {
        "hand": [int(_G_MODEL.joint(jname).qposadr[0]) for jname in hand_joints],
        "screw_z": int(_G_MODEL.joint("screw_z").qposadr[0]),
        "tighten_angle": int(_G_MODEL.joint("tighten_angle").qposadr[0]),
        "wrist_z": int(_G_MODEL.joint("wrist_z").qposadr[0]),
    }


def _load_font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _render_chunk(args: tuple) -> list[tuple[int, bytes]]:
    chunk, w, h, seed, init_yaw_deg, action_rate = args
    font_title = _load_font(20)
    font_sub = _load_font(15)
    font_lbl = _load_font(14)
    out = []
    for fidx, rec in chunk:
        _G_DATA.qpos[:] = 0.0
        for val, dst in zip(rec["hand_q"], _G_QMAP["hand"], strict=True):
            _G_DATA.qpos[dst] = val
        _G_DATA.qpos[_G_QMAP["screw_z"]] = rec["screw_z_m"]
        _G_DATA.qpos[_G_QMAP["tighten_angle"]] = rec["screw_theta_rad"]
        _G_DATA.qpos[_G_QMAP["wrist_z"]] = rec["wrist_z_m"]
        mujoco.mj_forward(_G_MODEL, _G_DATA)

        _G_RENDERER.update_scene(_G_DATA, camera="main_cam", scene_option=_G_OPT)
        img_left = Image.fromarray(_G_RENDERER.render())
        _G_RENDERER.update_scene(_G_DATA, camera="closeup_cam", scene_option=_G_OPT)
        img_right = Image.fromarray(_G_RENDERER.render())

        canvas = Image.new("RGB", (w * 2, h + 74), (16, 22, 30))
        canvas.paste(img_left, (0, 74))
        canvas.paste(img_right, (w, 74))
        draw = ImageDraw.Draw(canvas)
        draw.line([(w, 74), (w, h + 74)], fill=(70, 88, 108), width=2)

        t_s = rec["time_s"]
        turns = rec["net_turns"]
        tps = rec["turns_per_second"]
        rpm = rec["rpm"]
        pad_pct = 100.0 * rec["pad_fraction"]
        drv_pct = 100.0 * rec["drive_supported_fraction"]
        adv_mm = rec["advance_mm"]
        wrist_mm = -1000.0 * rec["wrist_z_m"]
        board_fn = rec["board_force_n"]

        title = "A3.2 Left Hand + 25mm 6-Lobe Star Knob on Birch Board  |  Newton/MuJoCo High-Speed PPO (1.0x)"
        sub1 = (
            f"t = {t_s:5.2f} s   |   Net Turns: +{turns:5.2f} / 12   |   Avg Speed: {tps:5.2f} turns/s ({rpm:5.1f} RPM)   |   "
            f"Yaw0={init_yaw_deg:.1f} deg (rate<={action_rate:.1f} rad/s)"
        )
        sub2 = (
            f"Knob Advance: {adv_mm:5.2f} / 13.0 mm   |   Wrist Z: {wrist_mm:5.2f} mm (Yaw=0.0 deg)   |   "
            f"Belly Pad: {pad_pct:5.1f}%   |   Torque Support: {drv_pct:5.1f}%   |   Board Force: {board_fn:4.2f} N"
        )
        draw.text((16, 8), title, fill=(242, 247, 252), font=font_title)
        draw.text((16, 34), sub1, fill=(118, 238, 165), font=font_sub)
        draw.text((16, 53), sub2, fill=(175, 206, 232), font=font_lbl)

        draw.rectangle([10, 82, 168, 108], fill=(16, 22, 30))
        draw.text((18, 87), "MAIN VIEW (1.0x)", fill=(235, 242, 248), font=font_lbl)
        draw.rectangle([w + 10, 82, w + 196, 108], fill=(16, 22, 30))
        draw.text((w + 18, 87), "CLOSE-UP VIEW (1.0x)", fill=(235, 242, 248), font=font_lbl)

        out.append((fidx, np.asarray(canvas, dtype=np.uint8).tobytes()))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--action-rate", type=float, default=6.5)
    args = p.parse_args()

    meta = json.loads(args.scene_meta.read_text())
    trace = json.loads(args.trace.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hand_joints = trace["hand_joints"]
    init_st = trace["init_state"]
    frames_raw = trace["frames"]
    t0_rec = {
        "time_s": 0.0,
        "net_turns": 0.0,
        "advance_mm": 0.0,
        "turns_per_second": 0.0,
        "rpm": 0.0,
        "pad_fraction": 1.0,
        "drive_supported_fraction": 1.0,
        "screw_z_m": init_st["screw_z_m"],
        "screw_theta_rad": init_st["screw_theta_rad"],
        "wrist_z_m": init_st["wrist_z_m"],
        "hand_q": init_st["hand_q"],
        "board_force_n": 0.0,
    }
    sampled = [t0_rec] + frames_raw[1::2]
    if frames_raw and (len(frames_raw) % 2 == 1):
        sampled.append(frames_raw[-1])

    panel_w, panel_h = 640, 646
    full_w, full_h = panel_w * 2, panel_h + 74
    n_frames = len(sampled)
    print(f"Rendering {n_frames} frames ({n_frames/25.0:.2f}s @ 25fps, 1.0x real time) across {args.workers} workers...", flush=True)

    indexed = list(enumerate(sampled))
    chunks = [indexed[i::args.workers] for i in range(args.workers)]
    chunks = [c for c in chunks if c]

    rendered: list[np.ndarray | None] = [None] * n_frames
    with ProcessPoolExecutor(
        max_workers=len(chunks),
        initializer=_init_worker,
        initargs=(meta["scene_xml"], hand_joints, panel_w, panel_h),
    ) as ex:
        futs = [
            ex.submit(_render_chunk, (c, panel_w, panel_h, trace["seed"], init_st["init_yaw_deg"], args.action_rate))
            for c in chunks
        ]
        for fut in futs:
            for fidx, raw_bytes in fut.result():
                rendered[fidx] = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((full_h, full_w, 3))

    out_mp4 = args.out_dir / "a32-knob-board-speed-1x.mp4"
    writer = imageio.get_writer(
        out_mp4,
        fps=25,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=16,
    )
    for frame in rendered:
        assert frame is not None
        writer.append_data(frame)
    writer.close()

    Image.fromarray(rendered[0]).save(args.out_dir / "frame_start.png")
    Image.fromarray(rendered[n_frames // 2]).save(args.out_dir / "frame_mid.png")
    Image.fromarray(rendered[-1]).save(args.out_dir / "frame_end.png")

    vid_sha = hashlib.sha256(out_mp4.read_bytes()).hexdigest()
    rep = {
        "video": str(out_mp4),
        "video_sha256": vid_sha,
        "frames": n_frames,
        "fps": 25,
        "playback_speed": 1.0,
        "duration_s": round(n_frames / 25.0, 2),
        "resolution": [full_w, full_h],
        "seed": trace["seed"],
        "init_yaw_deg": init_st["init_yaw_deg"],
        "final_time_s": sampled[-1]["time_s"],
        "final_net_turns": sampled[-1]["net_turns"],
        "final_advance_mm": sampled[-1]["advance_mm"],
        "final_turns_per_second": sampled[-1]["turns_per_second"],
        "final_rpm": sampled[-1]["rpm"],
        "final_pad_fraction": sampled[-1]["pad_fraction"],
        "final_drive_supported": sampled[-1]["drive_supported_fraction"],
    }
    (args.out_dir / "render_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()

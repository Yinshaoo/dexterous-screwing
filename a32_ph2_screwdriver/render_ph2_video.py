"""Render a 1.0x real-time multi-view video of the A3.2 + PH2 continuous screwdriver rollout.

Uses saved trace.json states (verbatim simulated physics states) rendered in parallel across CPU
workers via MuJoCo OSMesa (or single-process EGL GPU).
Layout (1280 x 720, 25 fps, 1.0x real time):
  - Top bar (1280 x 72): live turns, screw depth, shaft tilt, bit/hand contacts, active phase.
  - Left main view (800 x 648): reference-video-style framing (hand + screwdriver + wooden screw block).
  - Top-right close-up (480 x 324): close-up on fingers + fluted handle rotation stripes.
  - Bottom-right left (240 x 324): macro close-up on PH2 bit + brass screw head descending into wood.
  - Bottom-right right (240 x 324): dual rotation dials (Handle & Screw) + live finger load bars.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


HAND_JOINTS = (
    "thumb_base_rotation_axis1_joint",
    "thumb_base_rotation_axis2_joint",
    "thumb_mcp_flexion_extension_joint",
    "thumb_ip_flexion_extension_joint",
    "index_mcp_flexion_extension_joint",
    "index_mcp_abduction_adduction_joint",
    "index_pip_flexion_extension_joint",
    "index_dip_flexion_extension_joint",
    "middle_mcp_flexion_extension_joint",
    "middle_mcp_abduction_adduction_joint",
    "middle_pip_flexion_extension_joint",
    "middle_dip_flexion_extension_joint",
    "ring_mcp_flexion_extension_joint",
    "ring_mcp_abduction_adduction_joint",
    "ring_pip_flexion_extension_joint",
    "ring_dip_flexion_extension_joint",
    "little_mcp_flexion_extension_joint",
    "little_mcp_abduction_adduction_joint",
    "little_pip_flexion_extension_joint",
    "little_dip_flexion_extension_joint",
)
WRIST_JOINTS = ("wrist_x", "wrist_y", "wrist_z", "wrist_pitch", "wrist_roll")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_dial(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int, turns: float, label: str, color: tuple[int, int, int], font_xs) -> None:
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(100, 115, 130), width=2, fill=(24, 30, 38))
    for k in range(12):
        ang = -math.pi / 2 + k * math.pi / 6
        x0, y0 = cx + int((r - 5) * math.cos(ang)), cy + int((r - 5) * math.sin(ang))
        x1, y1 = cx + int(r * math.cos(ang)), cy + int(r * math.sin(ang))
        draw.line((x0, y0, x1, y1), fill=(90, 105, 120), width=1)
    ang = -math.pi / 2 + turns * 2.0 * math.pi
    px, py = cx + int((r - 7) * math.cos(ang)), cy + int((r - 7) * math.sin(ang))
    draw.line((cx, cy, px, py), fill=color, width=3)
    draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=color)
    draw.text((cx - 38, cy + r + 4), f"{label} {turns:+.2f}t", font=font_xs, fill=(220, 230, 240))


def draw_hud_panel(row: dict, width: int, height: int, font_sm, font_xs) -> Image.Image:
    panel = Image.new("RGB", (width, height), (18, 23, 30))
    draw = ImageDraw.Draw(panel)
    draw.rectangle((0, 0, width - 1, height - 1), outline=(45, 58, 72), width=1)

    draw_dial(draw, 62, 62, 40, float(row.get("tool_turns", 0.0)), "Handle", (245, 178, 52), font_xs)
    draw_dial(draw, 178, 62, 40, float(row.get("screw_turns", 0.0)), "Screw", (72, 205, 245), font_xs)

    draw.text((12, 132), "Finger Normal Loads (N)", font=font_sm, fill=(200, 215, 230))
    loads = row.get("finger_normal_load_n", {})
    names = (("thumb", "Thumb", (245, 140, 70)),
             ("index", "Index", (80, 205, 140)),
             ("middle", "Middle", (80, 175, 245)),
             ("ring", "Ring", (195, 130, 245)))
    y = 158
    for key, label, col in names:
        val = float(loads.get(key, 0.0))
        draw.text((12, y + 2), f"{label:6s}", font=font_xs, fill=(210, 220, 230))
        bar_x0, bar_w = 68, 118
        draw.rectangle((bar_x0, y + 3, bar_x0 + bar_w, y + 17), fill=(35, 42, 52), outline=(60, 72, 86))
        fill_w = int(min(1.0, val / 6.0) * bar_w)
        if fill_w > 0:
            draw.rectangle((bar_x0, y + 3, bar_x0 + fill_w, y + 17), fill=col)
        draw.text((bar_x0 + bar_w + 6, y + 2), f"{val:4.1f}N", font=font_xs, fill=(225, 235, 245))
        y += 28

    bit_f = float(row.get("bit_normal_force_n", 0.0))
    tip_xy = float(np.linalg.norm(row.get("tip_slot_error_m", [0.0, 0.0, 0.0])[:2]) * 1000.0)
    draw.text((12, 278), f"PH2 Bit Force: {bit_f:4.2f} N", font=font_xs, fill=(170, 220, 185))
    draw.text((12, 298), f"Tip Lateral Err: {tip_xy:4.2f} mm", font=font_xs, fill=(170, 210, 235))
    return panel


def _render_chunk(args: tuple) -> str:
    chunk_id, scene_xml_str, rows_slice, stamps_slice, chunk_mp4_str, fps, save_frames, title_str = args
    # Keep each software OSMesa worker to 1-2 LLVM threads to avoid oversubscription
    os.environ["LP_NUM_THREADS"] = "2"
    model = mujoco.MjModel.from_xml_path(scene_xml_str)
    data = mujoco.MjData(model)

    hand_q = [model.joint(j).qposadr[0] for j in HAND_JOINTS]
    wrist_q = [model.joint(j).qposadr[0] for j in WRIST_JOINTS] if rows_slice[0].get("wrist_position") else []
    screw_z_q = model.joint("screw_z").qposadr[0]
    screw_th_q = model.joint("screw_theta").qposadr[0]
    tool_q = model.joint("screwdriver_free").qposadr[0]

    opt = mujoco.MjvOption()
    opt.geomgroup[3:6] = 0
    opt.sitegroup[:] = 0

    cam_main = mujoco.MjvCamera()
    cam_main.lookat[:] = [0.005, 0.0, 0.255]
    cam_main.distance = 0.44
    cam_main.azimuth = 128.0
    cam_main.elevation = -14.0

    cam_grip = mujoco.MjvCamera()
    cam_grip.lookat[:] = [0.00, 0.00, 0.296]
    cam_grip.distance = 0.215
    cam_grip.azimuth = 115.0
    cam_grip.elevation = -8.0

    cam_screw = mujoco.MjvCamera()
    cam_screw.lookat[:] = [0.0, 0.0, 0.149]
    cam_screw.distance = 0.068
    cam_screw.azimuth = 135.0
    cam_screw.elevation = -24.0

    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font_bold = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    f_title = ImageFont.truetype(str(font_bold if font_bold.exists() else font_path), 20) if font_path.exists() else ImageFont.load_default()
    f_sub = ImageFont.truetype(str(font_path), 17) if font_path.exists() else ImageFont.load_default()
    f_sm = ImageFont.truetype(str(font_path), 14) if font_path.exists() else ImageFont.load_default()
    f_xs = ImageFont.truetype(str(font_path), 12) if font_path.exists() else ImageFont.load_default()

    W, H = 1280, 720
    BANNER = 72
    MAIN_W, MAIN_H = 800, H - BANNER
    GRIP_W, GRIP_H = 480, 324
    SCREW_W, SCREW_H = 240, 324
    HUD_W, HUD_H = 240, 324

    writer = imageio.get_writer(
        chunk_mp4_str,
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=16,
    )
    try:
        r_main = mujoco.Renderer(model, height=MAIN_H, width=MAIN_W)
        r_grip = mujoco.Renderer(model, height=GRIP_H, width=GRIP_W)
        r_screw = mujoco.Renderer(model, height=SCREW_H, width=SCREW_W)
        try:
            for local_i, (row, stamp) in enumerate(zip(rows_slice, stamps_slice, strict=True)):
                data.qpos[hand_q] = row["joint_position_rad"]
                if wrist_q:
                    data.qpos[wrist_q] = row["wrist_position"]
                data.qpos[tool_q:tool_q + 7] = row["tool_pose_wxyz"]
                data.qpos[screw_z_q] = row["screw_depth_m"]
                data.qpos[screw_th_q] = float(row.get("screw_theta_abs_rad", row["screw_turns"] * 2.0 * math.pi))
                mujoco.mj_forward(model, data)

                cam_grip.lookat[2] = 0.296 + row["screw_depth_m"]
                cam_screw.lookat[2] = 0.149 + row["screw_depth_m"]

                r_main.update_scene(data, camera=cam_main, scene_option=opt)
                im_main = Image.fromarray(r_main.render())
                r_grip.update_scene(data, camera=cam_grip, scene_option=opt)
                im_grip = Image.fromarray(r_grip.render())
                r_screw.update_scene(data, camera=cam_screw, scene_option=opt)
                im_screw = Image.fromarray(r_screw.render())
                im_hud = draw_hud_panel(row, HUD_W, HUD_H, f_sm, f_xs)

                canvas = Image.new("RGB", (W, H), (16, 21, 28))
                canvas.paste(im_main, (0, BANNER))
                canvas.paste(im_grip, (MAIN_W, BANNER))
                canvas.paste(im_screw, (MAIN_W, BANNER + GRIP_H))
                canvas.paste(im_hud, (MAIN_W + SCREW_W, BANNER + GRIP_H))

                draw = ImageDraw.Draw(canvas)
                draw.rectangle((MAIN_W + 6, BANNER + 6, MAIN_W + 178, BANNER + 28), fill=(16, 21, 28))
                draw.text((MAIN_W + 12, BANNER + 9), "Handle & Fingers Close-up", font=f_xs, fill=(225, 235, 245))
                draw.rectangle((MAIN_W + 6, BANNER + GRIP_H + 6, MAIN_W + 172, BANNER + GRIP_H + 28), fill=(16, 21, 28))
                draw.text((MAIN_W + 12, BANNER + GRIP_H + 9), "PH2 Recess Macro", font=f_xs, fill=(225, 235, 245))

                draw.rectangle((0, 0, W, BANNER), fill=(18, 24, 32))
                draw.line((0, BANNER - 1, W, BANNER - 1), fill=(55, 70, 88), width=2)
                draw.text(
                    (18, 10),
                    title_str,
                    font=f_title,
                    fill=(242, 246, 252),
                )
                turns = float(row["screw_turns"])
                depth_mm = float(row["screw_depth_m"]) * 1000.0
                tilt = float(row["tool_tilt_deg"])
                phase = str(row.get("phase", "init"))
                draw.text(
                    (18, 42),
                    f"t = {stamp:5.2f} s   |   Screw: {turns:+.3f} turns ({turns*360:+6.1f} deg)   |   "
                    f"Depth: {depth_mm:+5.2f} mm   |   Tilt: {tilt:4.2f} deg   |   "
                    f"Contacts H:{row['hand_tool_contacts']} B:{row['bit_slot_contacts']}   |   Phase: {phase}",
                    font=f_sub,
                    fill=(145, 215, 245),
                )

                if local_i in save_frames:
                    canvas.save(save_frames[local_i])
                writer.append_data(np.asarray(canvas))
        finally:
            r_main.close()
            r_grip.close()
            r_screw.close()
    finally:
        writer.close()
    return chunk_mp4_str


def render_video(
    run_dir: Path,
    output_dir: Path,
    fps: int = 25,
    workers: int = 6,
    max_seconds: float | None = None,
    title: str = "A3.2 (tsensei_v3_2_20d_1204)  +  Free 6DoF PH2 Screwdriver  |  Newton / MuJoCo  |  1.0x Real Time",
    filename: str = "a32-ph2-continuous-1x.mp4",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_xml = run_dir / "a32_ph2_scene.xml"
    trace_path = run_dir / "trace.json"
    rows = json.loads(trace_path.read_text())
    step = float(rows[1]["time_s"] - rows[0]["time_s"])
    total_s = float(rows[-1]["time_s"])
    if max_seconds is not None:
        total_s = min(total_s, max_seconds)
    stamps = np.arange(0.0, total_s + 1e-8, 1.0 / fps)
    selected_rows = [rows[min(round(t / step), len(rows) - 1)] for t in stamps]
    n = len(stamps)
    mid_k = n // 2
    end_k = n - 1

    workers = max(1, min(workers, n))
    splits = np.array_split(np.arange(n), workers)
    tmp_dir = Path(tempfile.mkdtemp(prefix="ph2_chunks_", dir=str(output_dir)))
    try:
        tasks = []
        for cid, idxs in enumerate(splits):
            if len(idxs) == 0:
                continue
            save_map = {}
            for local_i, global_k in enumerate(idxs):
                if global_k == 0:
                    save_map[local_i] = str(output_dir / "frame_start.png")
                elif global_k == mid_k:
                    save_map[local_i] = str(output_dir / "frame_mid.png")
                elif global_k == end_k:
                    save_map[local_i] = str(output_dir / "frame_end.png")
            c_rows = [selected_rows[int(k)] for k in idxs]
            c_stamps = [float(stamps[int(k)]) for k in idxs]
            c_mp4 = str(tmp_dir / f"chunk_{cid:02d}.mp4")
            tasks.append((cid, str(scene_xml), c_rows, c_stamps, c_mp4, fps, save_map, title))

        print(f"Rendering {n} frames ({total_s:.2f}s @ {fps}fps) across {len(tasks)} parallel OSMesa workers...", flush=True)
        with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            chunk_paths = list(pool.map(_render_chunk, tasks))

        # Concatenate chunk mp4s losslessly via imageio-ffmpeg binary
        import imageio_ffmpeg
        import subprocess
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        list_file = tmp_dir / "concat.txt"
        list_file.write_text("\n".join(f"file '{p}'" for p in chunk_paths) + "\n")
        mp4_path = output_dir / filename
        subprocess.run(
            [ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(mp4_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    report = {
        "video": str(mp4_path),
        "video_sha256": sha256(mp4_path),
        "frames": int(n),
        "fps": fps,
        "playback_speed": 1.0,
        "duration_s": round(float(n / fps), 2),
        "source_trace": str(trace_path),
        "end_screw_turns": float(selected_rows[-1]["screw_turns"]),
    }
    (output_dir / "render_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--title", type=str, default="A3.2 (tsensei_v3_2_20d_1204)  +  Free 6DoF PH2 Screwdriver  |  Newton / MuJoCo  |  1.0x Real Time")
    p.add_argument("--filename", type=str, default="a32-ph2-continuous-1x.mp4")
    args = p.parse_args()
    out = args.output or (args.run_dir / "video")
    render_video(args.run_dir, out, fps=args.fps, workers=args.workers, max_seconds=args.max_seconds, title=args.title, filename=args.filename)


if __name__ == "__main__":
    main()

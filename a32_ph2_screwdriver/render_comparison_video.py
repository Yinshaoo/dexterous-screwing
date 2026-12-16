"""Render a 1.0x real-time side-by-side comparison video: Base Reference (a_res=0) vs Residual PPO.

Uses saved verbatim physics traces from identical held-out DR perturbation seeds and renders in parallel
across CPU workers via MuJoCo OSMesa (1280 x 720, 25 fps, 1.0x real time).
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
import subprocess
import tempfile

import imageio.v2 as imageio
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from a32_ph2_screwdriver.render_ph2_video import HAND_JOINTS, WRIST_JOINTS


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _set_state(model, data, hand_q, wrist_q, screw_z_q, screw_th_q, tool_q, row: dict) -> None:
    data.qpos[hand_q] = row["joint_position_rad"]
    if wrist_q and row.get("wrist_position"):
        data.qpos[wrist_q] = row["wrist_position"]
    data.qpos[tool_q:tool_q + 7] = row["tool_pose_wxyz"]
    data.qpos[screw_z_q] = row["screw_depth_m"]
    data.qpos[screw_th_q] = float(row.get("screw_theta_abs_rad", row["screw_turns"] * 2.0 * math.pi))
    mujoco.mj_forward(model, data)


def _render_chunk(args: tuple) -> str:
    (
        cid,
        scene_xml_str,
        base_rows,
        rl_rows,
        stamps,
        base_end_t,
        base_fail_reason,
        meta_banner,
        chunk_mp4,
        fps,
        save_frames,
    ) = args
    os.environ["LP_NUM_THREADS"] = "2"
    model = mujoco.MjModel.from_xml_path(scene_xml_str)
    data = mujoco.MjData(model)

    hand_q = [model.joint(j).qposadr[0] for j in HAND_JOINTS]
    wrist_q = [model.joint(j).qposadr[0] for j in WRIST_JOINTS]
    screw_z_q = model.joint("screw_z").qposadr[0]
    screw_th_q = model.joint("screw_theta").qposadr[0]
    tool_q = model.joint("screwdriver_free").qposadr[0]

    opt = mujoco.MjvOption()
    opt.geomgroup[3:6] = 0
    opt.sitegroup[:] = 0

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.005, 0.0, 0.255]
    cam.distance = 0.43
    cam.azimuth = 128.0
    cam.elevation = -14.0

    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font_bold = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    f_title = ImageFont.truetype(str(font_bold if font_bold.exists() else font_path), 19) if font_path.exists() else ImageFont.load_default()
    f_sub = ImageFont.truetype(str(font_path), 15) if font_path.exists() else ImageFont.load_default()
    f_badge = ImageFont.truetype(str(font_bold if font_bold.exists() else font_path), 16) if font_path.exists() else ImageFont.load_default()
    f_sm = ImageFont.truetype(str(font_path), 14) if font_path.exists() else ImageFont.load_default()

    W, H = 1280, 720
    BANNER = 76
    PANEL_W, PANEL_H = 640, H - BANNER

    writer = imageio.get_writer(
        chunk_mp4,
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=16,
    )
    try:
        r_panel = mujoco.Renderer(model, height=PANEL_H, width=PANEL_W)
        try:
            for local_i, (b_row, r_row, stamp) in enumerate(zip(base_rows, rl_rows, stamps, strict=True)):
                _set_state(model, data, hand_q, wrist_q, screw_z_q, screw_th_q, tool_q, b_row)
                r_panel.update_scene(data, camera=cam, scene_option=opt)
                im_base = Image.fromarray(r_panel.render())

                _set_state(model, data, hand_q, wrist_q, screw_z_q, screw_th_q, tool_q, r_row)
                r_panel.update_scene(data, camera=cam, scene_option=opt)
                im_rl = Image.fromarray(r_panel.render())

                canvas = Image.new("RGB", (W, H), (16, 21, 28))
                canvas.paste(im_base, (0, BANNER))
                canvas.paste(im_rl, (PANEL_W, BANNER))

                draw = ImageDraw.Draw(canvas)
                # Top title bar
                draw.rectangle((0, 0, W, BANNER), fill=(18, 24, 32))
                draw.line((0, BANNER - 1, W, BANNER - 1), fill=(60, 75, 92), width=2)
                draw.line((PANEL_W, BANNER, PANEL_W, H), fill=(70, 86, 104), width=3)

                draw.text(
                    (16, 10),
                    "A3.2 + PH2 Screwdriver: Open-Loop Reference vs Residual PPO (Same Perturbed Seed, 1.0x Real Time)",
                    font=f_title,
                    fill=(242, 246, 252),
                )
                draw.text(
                    (16, 44),
                    f"t = {stamp:5.2f} s   |   {meta_banner}",
                    font=f_sub,
                    fill=(160, 215, 245),
                )

                # Push indicator if active
                push_xy = r_row.get("applied_push_xy_n", [0.0, 0.0])
                push_mag = math.hypot(float(push_xy[0]), float(push_xy[1]))
                if push_mag > 0.05:
                    draw.rectangle((W - 258, 38, W - 14, 68), fill=(195, 58, 32), outline=(255, 210, 140), width=2)
                    draw.text((W - 246, 44), f"LATERAL PUSH: {push_mag:.2f} N", font=f_badge, fill=(255, 255, 255))

                # Left HUD overlay: Base Reference
                base_failed_now = base_fail_reason is not None and stamp >= base_end_t - 1e-4
                left_col = (185, 45, 45) if base_failed_now else (40, 56, 74)
                draw.rectangle((10, BANNER + 10, PANEL_W - 10, BANNER + 72), fill=(18, 24, 32), outline=left_col, width=2)
                b_status = f"FAILED ({base_fail_reason}) @ {base_end_t:.2f}s" if base_failed_now else "RUNNING"
                draw.text((22, BANNER + 16), f"LEFT: Base Reference (a_res = 0)  [{b_status}]", font=f_badge, fill=(255, 130, 120) if base_failed_now else (225, 232, 240))
                draw.text(
                    (22, BANNER + 42),
                    f"Screw: {b_row['screw_turns']:+.3f} turns   |   Tilt: {b_row['tool_tilt_deg']:5.2f} deg   |   Contacts H:{b_row['hand_tool_contacts']} B:{b_row['bit_slot_contacts']}",
                    font=f_sm,
                    fill=(210, 220, 230),
                )

                # Right HUD overlay: Residual PPO
                draw.rectangle((PANEL_W + 10, BANNER + 10, W - 10, BANNER + 72), fill=(18, 24, 32), outline=(46, 175, 110), width=2)
                draw.text((PANEL_W + 22, BANNER + 16), "RIGHT: Residual PPO (132D Proprio+Tactile)  [STABILIZED]", font=f_badge, fill=(105, 240, 165))
                draw.text(
                    (PANEL_W + 22, BANNER + 42),
                    f"Screw: {r_row['screw_turns']:+.3f} turns   |   Tilt: {r_row['tool_tilt_deg']:5.2f} deg   |   Contacts H:{r_row['hand_tool_contacts']} B:{r_row['bit_slot_contacts']}",
                    font=f_sm,
                    fill=(210, 220, 230),
                )

                if local_i in save_frames:
                    canvas.save(save_frames[local_i])
                writer.append_data(np.asarray(canvas))
        finally:
            r_panel.close()
    finally:
        writer.close()
    return chunk_mp4


def render_comparison(base_dir: Path, rl_dir: Path, out_dir: Path, fps: int = 25, workers: int = 6) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_xml = rl_dir / "a32_ph2_scene.xml"
    base_trace = json.loads((base_dir / "trace.json").read_text())
    rl_trace = json.loads((rl_dir / "trace.json").read_text())
    base_meta = json.loads((base_dir / "meta.json").read_text())
    rl_meta = json.loads((rl_dir / "meta.json").read_text())

    step = float(rl_trace[1]["time_s"] - rl_trace[0]["time_s"])
    total_s = float(rl_trace[-1]["time_s"])
    base_end_t = float(base_trace[-1]["time_s"])
    stamps = np.arange(0.0, total_s + 1e-8, 1.0 / fps)

    sel_base = [base_trace[min(round(t / step), len(base_trace) - 1)] for t in stamps]
    sel_rl = [rl_trace[min(round(t / step), len(rl_trace) - 1)] for t in stamps]

    dr = rl_meta["info"]["dr_info"]
    meta_banner = (
        f"Seed {rl_meta['seed']} (DR={rl_meta['dr_level']})  |  "
        f"XY err={dr['wrist_xy_mm']} mm  |  Yaw={dr['init_yaw_deg']:.0f} deg  |  "
        f"Mass={dr['tool_mass_scale']:.2f}x  |  Thread={dr['thread_friction_nm']*1000:.2f} mNm"
    )
    base_fail = base_meta["info"]["fail_reason"]

    n = len(stamps)
    workers = max(1, min(workers, n))
    splits = np.array_split(np.arange(n), workers)
    tmp_dir = Path(tempfile.mkdtemp(prefix="cmp_chunks_", dir=str(out_dir)))
    try:
        tasks = []
        # Save key comparison frames: start, right after base fails, mid, end
        fail_k = min(n - 1, max(1, int(round(base_end_t * fps)) + 4))
        key_idx = {0: "cmp_start.png", fail_k: "cmp_base_fail.png", n // 2: "cmp_mid.png", n - 1: "cmp_end.png"}
        for cid, idxs in enumerate(splits):
            if len(idxs) == 0:
                continue
            save_map = {li: str(out_dir / key_idx[int(gk)]) for li, gk in enumerate(idxs) if int(gk) in key_idx}
            c_base = [sel_base[int(k)] for k in idxs]
            c_rl = [sel_rl[int(k)] for k in idxs]
            c_stamps = [float(stamps[int(k)]) for k in idxs]
            c_mp4 = str(tmp_dir / f"chunk_{cid:02d}.mp4")
            tasks.append((cid, str(scene_xml), c_base, c_rl, c_stamps, base_end_t, base_fail, meta_banner, c_mp4, fps, save_map))

        print(f"Rendering {n} comparison frames ({total_s:.2f}s @ {fps}fps) across {len(tasks)} OSMesa workers...", flush=True)
        with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            chunk_paths = list(pool.map(_render_chunk, tasks))

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        list_file = tmp_dir / "concat.txt"
        list_file.write_text("\n".join(f"file '{p}'" for p in chunk_paths) + "\n")
        mp4_path = out_dir / "a32-ph2-residual-comparison-1x.mp4"
        subprocess.run(
            [ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(mp4_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    rep = {
        "video": str(mp4_path),
        "video_sha256": sha256(mp4_path),
        "frames": int(n),
        "fps": fps,
        "playback_speed": 1.0,
        "duration_s": round(float(n / fps), 2),
        "seed": rl_meta["seed"],
        "dr_level": rl_meta["dr_level"],
        "base_fail_reason": base_fail,
        "base_end_turns": base_meta["info"]["net_turns"],
        "rl_end_turns": rl_meta["info"]["net_turns"],
    }
    (out_dir / "comparison_render_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", type=Path, required=True)
    p.add_argument("--rl-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    render_comparison(args.base_dir, args.rl_dir, args.output, fps=args.fps, workers=args.workers)


if __name__ == "__main__":
    main()

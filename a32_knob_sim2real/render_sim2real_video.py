"""Render 1.0x Dual-View Full-HD (1280x720 @ 25fps) Sim-to-Real video with live per-finger <= 4.0 N force bars!

Renders multi-clip showcase directly from exact recorded Newton/MuJoCo states (`video_traces.npz` + `video_traces_meta.json`):
  - Clip 1: Nominal fixed-wrist run (0 mm offset, 3.0 mNm thread)
  - Clip 2 & 3: Held-out DR=1.0 perturbed runs (misaligned XY/Z/yaw, randomized friction, sticky threads, PD & latency!)
Uses MuJoCo OSMesa software rendering in streaming batches (< 2.5 GB RAM).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _draw_force_panel(draw: ImageDraw.ImageDraw, x0: int, y0: int, f3: list[float], font_sm, font_xs) -> None:
    """Draw a compact real-time 3-finger force gauge with a crisp 4.0 N redline."""
    pw, ph = 285, 86
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(16, 20, 28, 225), outline=(72, 84, 102))
    draw.text((x0 + 8, y0 + 5), "Fingertip 3D Force (4.0 N Limit)", fill=(230, 238, 248), font=font_xs)

    bar_x0 = x0 + 62
    bar_w = 162
    max_n = 6.0
    red_x = bar_x0 + int(round(bar_w * (4.0 / max_n)))
    names = ("Thumb", "Index", "Middle")
    for idx, (nm, val) in enumerate(zip(names, f3, strict=True)):
        by = y0 + 24 + idx * 19
        draw.text((x0 + 8, by), nm, fill=(210, 218, 230), font=font_xs)
        draw.rectangle([bar_x0, by + 2, bar_x0 + bar_w, by + 13], fill=(38, 46, 58))
        frac = min(1.0, max(0.0, float(val) / max_n))
        bw = int(round(bar_w * frac))
        col = (64, 214, 128) if val <= 3.5 else ((245, 190, 52) if val <= 4.0 else (240, 74, 74))
        if bw > 0:
            draw.rectangle([bar_x0, by + 2, bar_x0 + bw, by + 13], fill=col)
        draw.text((bar_x0 + bar_w + 6, by), f"{val:4.2f}N", fill=col, font=font_xs)
    # 4.0 N hardware threshold vertical line
    draw.line([(red_x, y0 + 23), (red_x, y0 + 78)], fill=(255, 76, 76), width=2)


def render_sim2real_video(
    scene_meta_path: Path,
    eval_dir: Path,
    out_mp4: Path,
    *,
    fps: int = 25,
    stride: int = 2,
    save_keyframes_dir: Path | None = None,
) -> dict:
    meta = json.loads(scene_meta_path.read_text())
    traces_npz = np.load(eval_dir / "video_traces.npz")
    traces_meta = json.loads((eval_dir / "video_traces_meta.json").read_text())
    n_clips = int(traces_npz["n_clips"])

    m = mujoco.MjModel.from_xml_path(meta["scene_xml"])
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), 1280)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), 720)
    d = mujoco.MjData(m)
    base_id = m.body("base_link").id

    # Two unobstructed cameras: 3/4 bench overview + front-side close-up (azimuth=+125 deg)
    cam_left = mujoco.MjvCamera()
    cam_left.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_left.lookat[:] = [0.000, 0.005, 0.062]
    cam_left.distance = 0.255
    cam_left.azimuth = 142.0
    cam_left.elevation = -26.0

    cam_right = mujoco.MjvCamera()
    cam_right.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_right.lookat[:] = [0.000, 0.002, 0.048]
    cam_right.distance = 0.155
    cam_right.azimuth = 125.0
    cam_right.elevation = -22.0

    W, H = 1280, 720
    TOP_H, BOT_H = 52, 48
    VIEW_W, VIEW_H = 640, H - TOP_H - BOT_H  # 640 x 620

    renderer = mujoco.Renderer(m, height=VIEW_H, width=VIEW_W)
    font_lg = _load_font(19)
    font_md = _load_font(15)
    font_sm = _load_font(13)
    font_xs = _load_font(12)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if save_keyframes_dir is not None:
        save_keyframes_dir.mkdir(parents=True, exist_ok=True)

    total_frames = 0
    saved_kf = []
    with imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=8, macro_block_size=16) as writer:
        for ci in range(n_clips):
            qpos_arr = traces_npz[f"qpos_{ci}"]
            base_pos = traces_npz[f"base_pos_{ci}"]
            base_quat = traces_npz[f"base_quat_{ci}"]
            cmeta = traces_meta[ci]
            csum = cmeta["summary"]
            ctel = cmeta["telemetry"]
            dr = csum["dr_info"]

            # Apply exact clip static DR base pose to visualization model
            m.body_pos[base_id] = base_pos
            m.body_quat[base_id] = base_quat
            mujoco.mj_setConst(m, d)

            off = dr["offset_xyz_mm"]
            tf_mnm = dr["thread_friction_nm"] * 1000.0
            if ci == 0:
                clip_badge = f"Clip 1/{n_clips}: Nominal (0.0mm offset | {tf_mnm:.1f} mNm thread)"
            else:
                clip_badge = (
                    f"Clip {ci+1}/{n_clips}: DR=1.0 (dXYZ=[{off[0]:+.1f},{off[1]:+.1f},{off[2]:+.1f}]mm | "
                    f"Thread {tf_mnm:.1f} mNm | Delay {csum['act_delay_steps']*20}ms)"
                )

            frame_indices = list(range(0, len(qpos_arr), stride))
            if (len(qpos_arr) - 1) not in frame_indices:
                frame_indices.append(len(qpos_arr) - 1)

            kf_targets = {frame_indices[0], frame_indices[len(frame_indices) // 2], frame_indices[-1]}
            for fi in frame_indices:
                d.qpos[:] = qpos_arr[fi]
                d.qvel[:] = 0.0
                mujoco.mj_forward(m, d)

                renderer.update_scene(d, camera=cam_left)
                img_l = renderer.render()
                renderer.update_scene(d, camera=cam_right)
                img_r = renderer.render()

                canvas = Image.new("RGB", (W, H), (14, 18, 24))
                canvas.paste(Image.fromarray(img_l), (0, TOP_H))
                canvas.paste(Image.fromarray(img_r), (VIEW_W, TOP_H))

                draw = ImageDraw.Draw(canvas, "RGBA")
                # Center divider & top/bottom bars
                draw.line([(VIEW_W, TOP_H), (VIEW_W, H - BOT_H)], fill=(48, 58, 74), width=2)
                draw.rectangle([0, 0, W, TOP_H], fill=(16, 22, 32))
                draw.rectangle([0, H - BOT_H, W, H], fill=(16, 22, 32))

                draw.text((14, 6), "A3.2 Sim-to-Real Single-Knob  |  100% Fixed Wrist  |  Pure Proprioception (Zero Privileged Obs)", fill=(242, 246, 252), font=font_lg)
                draw.text((14, 30), clip_badge, fill=(112, 214, 255), font=font_sm)
                draw.text((W - 150, 14), "1.0x Real-Time", fill=(120, 232, 152), font=font_md)

                # View corner labels
                draw.rectangle([10, TOP_H + 8, 170, TOP_H + 30], fill=(16, 20, 28, 190))
                draw.text((16, TOP_H + 12), "3/4 Bench Overview", fill=(232, 238, 245), font=font_xs)
                draw.rectangle([VIEW_W + 10, TOP_H + 8, VIEW_W + 205, TOP_H + 30], fill=(16, 20, 28, 190))
                draw.text((VIEW_W + 16, TOP_H + 12), "Front-Side Pad Close-Up", fill=(232, 238, 245), font=font_xs)

                tel = ctel[fi]
                _draw_force_panel(draw, VIEW_W + VIEW_W - 297, TOP_H + 8, tel["f3"], font_sm, font_xs)

                # Bottom telemetry bar
                t_s = tel["t"]
                turns = tel["turns"]
                rpm_live = (turns / max(t_s, 0.2)) * 60.0
                le4_pct = csum["pct_le_4N"] * 100.0
                bot_txt = (
                    f"t = {t_s:5.2f} s   |   Turns = +{turns:5.2f}   |   Speed = {rpm_live:5.1f} RPM   |   "
                    f"<=4.0N = {le4_pct:5.1f}% (P90 {csum['p90_f_n']:.2f}N)   |   Board = {tel['board_n']:.2f} N   |   "
                    f"3-Finger Coop {csum['tau_shares']}"
                )
                draw.text((14, H - BOT_H + 15), bot_txt, fill=(230, 238, 248), font=font_md)

                frame_rgb = np.asarray(canvas, dtype=np.uint8)
                writer.append_data(frame_rgb)
                total_frames += 1

                if save_keyframes_dir is not None and fi in kf_targets:
                    kf_path = save_keyframes_dir / f"clip{ci}_step{fi:04d}.png"
                    canvas.save(kf_path)
                    saved_kf.append(str(kf_path))

    renderer.close()
    res = {
        "out_mp4": str(out_mp4),
        "n_clips": n_clips,
        "total_frames": total_frames,
        "duration_s": round(total_frames / fps, 2),
        "fps": fps,
        "size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
        "keyframes": saved_kf,
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--out-mp4", type=Path, required=True)
    p.add_argument("--keyframes-dir", type=Path, default=None)
    args = p.parse_args()
    render_sim2real_video(args.scene_meta, args.eval_dir, args.out_mp4, save_keyframes_dir=args.keyframes_dir)


if __name__ == "__main__":
    main()

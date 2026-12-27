"""0-GPU Parallel CPU/OSMesa 1.0x Dual-View Renderer for the 20-Knob `A3.2_v1.2` Sequential Board Demo.

Renders crisp 1280x720 @ 25 fps H.264 (`yuv420p`, `+faststart`) MP4 showing:
  - Left panel (640px): 3/4 overview of the entire 4x5 (20-knob) birch board + live 4x5 completion grid overlay.
  - Right panel (640px): smooth tracking close-up centered on the active knob + live <=4.0 N 3-finger force gauge.
  - Top/bottom HUD: hand side, knob progress `k/20`, phase (`SCREWING` / `SAFE_RELEASE` / `ARM_TRANSIT`),
    total turns, live RPM, `<=4.0 N` compliance, and board/neighbor forces.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


_WORKER_STATE: dict[str, Any] = {}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _draw_force_panel(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    f3: list[float],
    sub_f3: list[float],
    font_xs,
) -> None:
    pw, ph = 290, 86
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(14, 18, 26, 224), outline=(72, 84, 102))
    draw.text((x0 + 8, y0 + 5), "Fingertip 3D Force (4.0 N Limit)", fill=(230, 238, 248), font=font_xs)

    bar_x0 = x0 + 58
    bar_w = 168
    max_n = 6.0
    red_x = bar_x0 + int(round(bar_w * (4.0 / max_n)))
    for idx, (nm, val, sval) in enumerate(zip(("Thumb", "Index", "Middle"), f3, sub_f3, strict=True)):
        by = y0 + 24 + idx * 19
        draw.text((x0 + 8, by), nm, fill=(210, 218, 230), font=font_xs)
        draw.rectangle([bar_x0, by + 2, bar_x0 + bar_w, by + 13], fill=(38, 46, 58))
        bw = int(round(bar_w * min(1.0, max(0.0, float(val) / max_n))))
        col = (64, 214, 128) if val <= 3.5 else ((245, 190, 52) if val <= 4.0 else (240, 74, 74))
        if bw > 0:
            draw.rectangle([bar_x0, by + 2, bar_x0 + bw, by + 13], fill=col)
        sx = bar_x0 + int(round(bar_w * min(1.0, max(0.0, float(sval) / max_n))))
        if sval > 0.15:
            draw.line([(sx, by + 1), (sx, by + 14)], fill=(235, 242, 250, 210), width=2)
        draw.text((bar_x0 + bar_w + 6, by), f"{val:4.2f}N", fill=col, font=font_xs)
    draw.line([(red_x, y0 + 22), (red_x, y0 + 78)], fill=(255, 76, 76), width=2)


def _draw_4x5_grid(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    knobs: list[dict[str, Any]],
    completed: list[bool],
    active_k: int,
    font_xs,
) -> None:
    pw, ph = 132, 134
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(14, 18, 26, 218), outline=(72, 84, 102))
    n_done = sum(1 for c in completed if c)
    draw.text((x0 + 8, y0 + 5), f"4x5 Board: {n_done:02d}/{len(knobs)}", fill=(230, 238, 248), font=font_xs)
    cell_sz = 20
    gap = 4
    gx0 = x0 + 20
    gy0 = y0 + 24
    for k_idx, spec in enumerate(knobs):
        col, row = int(spec["cell"][0]), int(spec["cell"][1])
        # Row 4 at top, Row 0 at bottom
        cx = gx0 + col * (cell_sz + gap)
        cy = gy0 + (4 - row) * (cell_sz + gap)
        if completed[k_idx]:
            fill = (52, 204, 118)
            outline = (160, 245, 195)
        elif k_idx == active_k:
            fill = (62, 180, 248)
            outline = (225, 245, 255)
        else:
            fill = (54, 62, 74)
            outline = (92, 104, 120)
        draw.ellipse([cx, cy, cx + cell_sz, cy + cell_sz], fill=fill, outline=outline, width=2)


def _init_render_worker(
    scene_xml: str,
    view_w: int,
    view_h: int,
    hand_side: str,
    knobs: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    m = mujoco.MjModel.from_xml_path(scene_xml)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), 1280)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), 720)
    if m.nlight >= 1:
        m.light_diffuse[0] = [0.68, 0.67, 0.65]
    if m.nlight >= 2:
        m.light_diffuse[1] = [0.34, 0.36, 0.40]
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=view_h, width=view_w)

    az_sign = 1.0 if hand_side != "right" else -1.0
    cam_left = mujoco.MjvCamera()
    cam_left.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_left.lookat[:] = [0.000, 0.000, 0.048]
    cam_left.distance = 0.56
    cam_left.azimuth = 135.0 * az_sign
    cam_left.elevation = -34.0

    cam_right = mujoco.MjvCamera()
    cam_right.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_right.lookat[:] = [0.000, 0.000, 0.052]
    cam_right.distance = 0.195
    cam_right.azimuth = 92.0 * az_sign
    cam_right.elevation = -28.0

    _WORKER_STATE.clear()
    _WORKER_STATE.update({
        "m": m,
        "d": d,
        "renderer": renderer,
        "cam_left": cam_left,
        "cam_right": cam_right,
        "view_w": view_w,
        "view_h": view_h,
        "hand_side": hand_side,
        "knobs": knobs,
        "summary": summary,
        "font_lg": _load_font(18),
        "font_md": _load_font(14),
        "font_sm": _load_font(13),
        "font_xs": _load_font(12),
    })


def _render_one_frame(task: tuple[np.ndarray, dict[str, Any]]) -> np.ndarray:
    qpos, tel = task
    st = _WORKER_STATE
    m, d = st["m"], st["d"]
    d.qpos[:] = qpos
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    # Left: full 4x5 board overview
    st["renderer"].update_scene(d, camera=st["cam_left"])
    img_l = st["renderer"].render()

    # Right: smooth active-knob / arm-flange close-up
    ax, ay, az = tel["arm_xyz"]
    st["cam_right"].lookat[:] = [float(ax), float(ay), 0.050 + 0.45 * max(0.0, float(az))]
    st["renderer"].update_scene(d, camera=st["cam_right"])
    img_r = st["renderer"].render()

    W, H = 1280, 720
    TOP_H, BOT_H = 54, 48
    VIEW_W = st["view_w"]

    canvas = Image.new("RGB", (W, H), (14, 18, 24))
    canvas.paste(Image.fromarray(img_l), (0, TOP_H))
    canvas.paste(Image.fromarray(img_r), (VIEW_W, TOP_H))

    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.line([(VIEW_W, TOP_H), (VIEW_W, H - BOT_H)], fill=(52, 62, 78), width=2)
    draw.rectangle([0, 0, W, TOP_H], fill=(14, 20, 30))
    draw.rectangle([0, H - BOT_H, W, H], fill=(14, 20, 30))

    side_lbl = st["hand_side"].capitalize()
    s = st["summary"]
    n_knobs_tot = int(s["n_knobs"])
    n_comp_tot = int(s["n_completed"])
    draw.text(
        (14, 6),
        f"A3.2_v1.2 {side_lbl} Hand  |  {n_comp_tot}/{n_knobs_tot} Sequential Board  |  Certified Single-Screw v1.2 + Fixed Quintic Arm Hops",
        fill=(242, 246, 252),
        font=st["font_lg"],
    )
    phase = tel["phase"]
    p_col = (84, 224, 148) if phase == "SCREWING" else ((92, 198, 255) if phase == "ARM_TRANSIT" else (246, 202, 82))
    mod = str(s.get("obs_modality") or "no_tactile")
    mod_sub = "With Tactile (233D, 36D kFunTouchData 0x04)" if mod == "with_tactile" else "Pure Proprioception (197D, 0 Priv Leakage)"
    draw.text(
        (14, 30),
        f"SDK 2.0.0  |  {mod_sub}  |  Locked Wrist During Screwing  |  Phase: {phase}",
        fill=p_col,
        font=st["font_sm"],
    )
    draw.text((W - 148, 15), "1.0x Real-Time", fill=(120, 232, 152), font=st["font_md"])

    # View badges + overlays
    draw.rectangle([10, TOP_H + 8, 198, TOP_H + 30], fill=(14, 18, 26, 198))
    draw.text((16, TOP_H + 12), "3/4 Full 4x5 Board Overview", fill=(232, 238, 245), font=st["font_xs"])
    _draw_4x5_grid(draw, 10, H - BOT_H - 142, st["knobs"], tel["completed"], int(tel["k"]), st["font_xs"])

    draw.rectangle([VIEW_W + 10, TOP_H + 8, VIEW_W + 218, TOP_H + 30], fill=(14, 18, 26, 198))
    draw.text((VIEW_W + 16, TOP_H + 12), f"Active Close-Up (Knob {int(tel['k'])+1:02d}/{n_knobs_tot})", fill=(232, 238, 245), font=st["font_xs"])
    _draw_force_panel(draw, W - 300, TOP_H + 8, tel["f3"], tel["sub_f3"], st["font_xs"])

    n_done = sum(1 for c in tel["completed"] if c)
    bot_txt = (
        f"t = {tel['t']:6.2f} s   |   Done: {n_done:02d}/{s['n_knobs']}   |   "
        f"Knob #{int(tel['k'])+1:02d}: +{tel['k_turns']:5.2f} t   |   Total: +{tel['tot_turns']:6.1f} t   |   "
        f"Mean {s['mean_screwing_rpm']:.1f} RPM   |   <=4N {s['mean_pct_le_4N']:.1f}%   |   "
        f"Board {tel['board_n']:.2f}N   Nbr {tel['nbr_n']:.2f}N"
    )
    draw.text((14, H - BOT_H + 15), bot_txt, fill=(232, 240, 250), font=st["font_md"])
    return np.asarray(canvas, dtype=np.uint8)


def render_all20_v12_video(
    trace_dir: Path,
    out_mp4: Path,
    *,
    workers: int = 8,
    keyframes_dir: Path | None = None,
    crf: int = 22,
) -> dict[str, Any]:
    trace_meta = json.loads((trace_dir / "demo_all20_v12_trace_meta.json").read_text())
    with np.load(trace_dir / "demo_all20_v12_trace.npz") as npz:
        qpos_arr = npz["qpos"].copy()
    frames_tel = trace_meta["frames"]
    n_frames = len(frames_tel)
    assert qpos_arr.shape[0] == n_frames, f"qpos rows {qpos_arr.shape[0]} != frames {n_frames}"

    fps = int(round(float(trace_meta.get("fps", 25.0))))
    view_w, view_h = 640, 720 - 54 - 48
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if keyframes_dir is not None:
        keyframes_dir.mkdir(parents=True, exist_ok=True)

    # Pick representative keyframes: start, first arm transit, midpoint, end
    first_transit = next((i for i, f in enumerate(frames_tel) if f["phase"] == "ARM_TRANSIT"), n_frames // 10)
    kf_map = {
        0: "key_start.png",
        first_transit: "key_transit.png",
        n_frames // 2: "key_mid.png",
        n_frames - 1: "key_end.png",
    }

    tasks = [(qpos_arr[i], frames_tel[i]) for i in range(n_frames)]
    batch_sz = max(workers * 8, 64)
    saved_kf: list[str] = []

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_render_worker,
        initargs=(
            trace_meta["scene_xml"],
            view_w,
            view_h,
            trace_meta["hand_side"],
            trace_meta["knobs"],
            trace_meta["summary"],
        ),
    ) as pool:
        with imageio.get_writer(
            str(out_mp4),
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=16,
            ffmpeg_params=["-crf", str(int(crf)), "-movflags", "+faststart"],
        ) as writer:
            for start in range(0, n_frames, batch_sz):
                batch = tasks[start : start + batch_sz]
                imgs = list(pool.map(_render_one_frame, batch))
                for offset, img in enumerate(imgs):
                    gidx = start + offset
                    writer.append_data(img)
                    if keyframes_dir is not None and gidx in kf_map:
                        kfp = keyframes_dir / kf_map[gidx]
                        Image.fromarray(img).save(kfp)
                        saved_kf.append(str(kfp))

    # Verify decodable first & last frames
    reader = imageio.get_reader(str(out_mp4), format="ffmpeg")
    try:
        first_fr = reader.get_data(0)
        n_read = reader.count_frames()
        last_fr = reader.get_data(max(0, n_frames - 1))
    finally:
        reader.close()

    res = {
        "out_mp4": str(out_mp4),
        "size_bytes": int(out_mp4.stat().st_size),
        "size_mb": round(out_mp4.stat().st_size / (1024.0 * 1024.0), 2),
        "frames": int(n_frames),
        "decoded_frames": int(n_read),
        "fps": int(fps),
        "duration_s": round(n_frames / float(fps), 2),
        "resolution": [int(first_fr.shape[1]), int(first_fr.shape[0])],
        "first_frame_mean": round(float(np.mean(first_fr)), 2),
        "last_frame_mean": round(float(np.mean(last_fr)), 2),
        "keyframes": saved_kf,
    }
    (trace_dir / "render_all20_v12_report.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Render 1.0x CPU/OSMesa 20-knob A3.2_v1.2 demo MP4.")
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--out-mp4", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--keyframes-dir", type=Path, default=None)
    p.add_argument("--crf", type=int, default=22)
    args = p.parse_args()
    render_all20_v12_video(
        args.trace_dir,
        args.out_mp4,
        workers=args.workers,
        keyframes_dir=args.keyframes_dir,
        crf=args.crf,
    )


if __name__ == "__main__":
    main()

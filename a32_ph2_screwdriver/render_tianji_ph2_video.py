"""0-GPU Parallel CPU/OSMesa 1.0x Dual-View Renderer for Tianji MARVIN M6-S + `A3.2_v1.2` + PH2 Screwdriver Demos.

Renders crisp 1280x720 @ 25 fps H.264 (`yuv420p`, `+faststart`, QuickTime-compatible) MP4 videos across the
full 2x2 matrix (`left/right` x `no_tactile/with_tactile`):
  - Left panel (640px): Unobstructed front-outside 3/4 view showing the FULL `robot-sim-platform` column
    side-mounted rig (ground footplate + 100 mm vertical column + z=1.23 m shoulder + 7-DoF Tianji M6-S arm +
    6-piece adapter + official A3.2_v1.2 hand + PH2 screwdriver + fixture block + grounded tabletop).
  - Right panel (640px): Crisp close-up of the A3.2_v1.2 hand driving the PH2 screwdriver + live 5-finger
    3D contact force gauge (`<= 4.0 N` limit) + live Tianji 7-DoF wrist-lock & joint telemetry.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


_WORKER_STATE: dict[str, Any] = {}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _load_sans(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _draw_force_panel_5f(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    f5: list[float],
    sub_f5: list[float],
    font_xs,
) -> None:
    pw, ph = 314, 118
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(14, 18, 26, 224), outline=(72, 84, 102))
    draw.text((x0 + 8, y0 + 5), "5-Finger 3D Force (4.0 N Limit)", fill=(230, 238, 248), font=font_xs)

    bar_x0 = x0 + 62
    bar_w = 184
    max_n = 6.0
    red_x = bar_x0 + int(round(bar_w * (4.0 / max_n)))
    names = ("Thumb", "Index", "Middle", "Ring", "Little")
    for idx, (nm, val, sval) in enumerate(zip(names, f5, sub_f5, strict=True)):
        by = y0 + 23 + idx * 18
        draw.text((x0 + 8, by), nm, fill=(210, 218, 230), font=font_xs)
        draw.rectangle([bar_x0, by + 2, bar_x0 + bar_w, by + 12], fill=(38, 46, 58))
        bw = int(round(bar_w * min(1.0, max(0.0, float(val) / max_n))))
        col = (64, 214, 128) if val <= 3.5 else ((245, 190, 52) if val <= 4.0 else (240, 74, 74))
        if bw > 0:
            draw.rectangle([bar_x0, by + 2, bar_x0 + bw, by + 12], fill=col)
        sx = bar_x0 + int(round(bar_w * min(1.0, max(0.0, float(sval) / max_n))))
        if sval > 0.15:
            draw.line([(sx, by + 1), (sx, by + 13)], fill=(235, 242, 250, 210), width=2)
        draw.text((bar_x0 + bar_w + 8, by), f"{val:4.2f}N", fill=col, font=font_xs)
    draw.line([(red_x, y0 + 21), (red_x, y0 + 112)], fill=(255, 76, 76), width=2)


def _draw_arm_panel(draw: ImageDraw.ImageDraw, x0: int, y0: int, tel: dict[str, Any], font_xs) -> None:
    pw, ph = 314, 52
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(14, 18, 26, 224), outline=(72, 84, 102))
    locked = bool(tel.get("wrist_locked", False))
    lock_txt = f"LOCKED (drift {tel.get('wrist_drift_mm', 0.0):.2f}mm)" if locked else f"7-DoF {tel.get('phase', 'MOVE')}"
    lock_col = (84, 228, 148) if locked else (96, 196, 255)
    draw.text((x0 + 8, y0 + 5), f"Tianji M6-S Wrist: {lock_txt}", fill=lock_col, font=font_xs)
    qd = tel.get("arm_q_deg", [0.0] * 7)
    j_str = f"J1-4:{qd[0]:+.0f} {qd[1]:+.0f} {qd[2]:+.0f} {qd[3]:+.0f}  J5-7:{qd[4]:+.0f} {qd[5]:+.0f} {qd[6]:+.0f}"
    draw.text((x0 + 8, y0 + 28), j_str, fill=(210, 220, 232), font=font_xs)


def _init_worker(
    scene_xml: str,
    view_w: int,
    view_h: int,
    hand_side: str,
    obs_modality: str,
    summary: dict[str, Any],
    T_world_from_fixture: list[list[float]],
) -> None:
    m = mujoco.MjModel.from_xml_path(scene_xml)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), 1280)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), 720)
    if m.nlight >= 1:
        m.light_diffuse[0] = [0.74, 0.73, 0.71]
    if m.nlight >= 2:
        m.light_diffuse[1] = [0.36, 0.38, 0.42]
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=view_h, width=view_w)

    T_wf = np.asarray(T_world_from_fixture, dtype=np.float64).reshape(4, 4)
    is_right = hand_side == "right"
    x_side = +1.0 if is_right else -1.0

    # Left panel: full column side-mount rig (footplate + 100mm column + z=1.23m shoulder + 7-DoF arm +
    # 6-piece adapter + A3.2 hand + PH2 screwdriver + wooden fixture + grounded workbench tabletop).
    cam_left = mujoco.MjvCamera()
    cam_left.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_left.lookat[:] = [0.18 * x_side, -0.28, 0.80]
    cam_left.distance = 2.25
    cam_left.azimuth = -135.0 if is_right else -45.0
    cam_left.elevation = -16.0

    # Right panel: crisp close-up centered on PH2 screwdriver handle + A3.2_v1.2 fingers + M4 screw.
    # Shift lookat slightly along camera-right so the hand + screwdriver stay cleanly left of the HUD.
    cam_right = mujoco.MjvCamera()
    cam_right.type = mujoco.mjtCamera.mjCAMERA_FREE
    p_tool_mid = (T_wf @ np.array([0.0, 0.0, 0.215, 1.0]))[:3]
    az_r = -125.0 if is_right else -55.0
    az_rad = math.radians(az_r)
    cam_right_axis = np.array([-math.sin(az_rad), math.cos(az_rad), 0.0], dtype=np.float64)
    cam_right.lookat[:] = p_tool_mid + 0.055 * cam_right_axis
    cam_right.distance = 0.45
    cam_right.azimuth = az_r
    cam_right.elevation = -16.0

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
        "obs_modality": obs_modality,
        "summary": summary,
        "font_lg": _load_font(17),
        "font_md": _load_sans(14),
        "font_sm": _load_sans(13),
        "font_xs": _load_sans(12),
    })


def _render_frame(task: tuple[np.ndarray, dict[str, Any]]) -> np.ndarray:
    qpos, tel = task
    st = _WORKER_STATE
    m, d = st["m"], st["d"]
    d.qpos[:] = qpos
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    st["renderer"].update_scene(d, camera=st["cam_left"])
    img_l = st["renderer"].render()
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
    draw.text(
        (14, 6),
        f"Tianji MARVIN M6-S (7-DoF) + A3.2_v1.2 {side_lbl} Hand  |  PH2 Screwdriver  |  SDK 2.0.0",
        fill=(242, 246, 252),
        font=st["font_lg"],
    )
    mod_txt = (
        "With Tactile (188D, 36D kFunTouchData 0x04)"
        if st["obs_modality"] == "with_tactile"
        else "Pure Proprioception (152D, Zero Privileged Obs)"
    )
    phase = tel["phase"]
    p_col = (84, 224, 148) if phase == "PH2_DRIVING" else ((92, 198, 255) if "ARM" in phase else (246, 202, 82))
    draw.text((14, 30), f"{mod_txt}  |  Phase: {phase}", fill=p_col, font=st["font_sm"])
    draw.text((W - 148, 15), "1.0x Real-Time", fill=(120, 232, 152), font=st["font_md"])

    draw.rectangle([10, TOP_H + 8, 318, TOP_H + 30], fill=(14, 18, 26, 200))
    draw.text((16, TOP_H + 12), "Tianji M6-S Column Side-Mount (z=1.23m)", fill=(232, 238, 245), font=st["font_xs"])

    draw.rectangle([VIEW_W + 10, TOP_H + 8, VIEW_W + 258, TOP_H + 30], fill=(14, 18, 26, 200))
    draw.text((VIEW_W + 16, TOP_H + 12), "A3.2_v1.2 + PH2 Handle & M4 Screw", fill=(232, 238, 245), font=st["font_xs"])

    _draw_force_panel_5f(draw, W - 324, TOP_H + 8, tel["f5"], tel["sub_f5"], st["font_xs"])
    _draw_arm_panel(draw, W - 324, TOP_H + 132, tel, st["font_xs"])

    bot_txt = (
        f"t = {tel['t']:5.2f} s   |   Turns: +{tel['turns']:4.2f}   |   Tilt: {tel['tilt_deg']:4.1f} deg   |   "
        f"<=4.0N: {s['all_pct_le_4N']:.1f}% (Max {s['max_f_n']:.2f}N, P99 {s['p99_f_n']:.2f}N)   |   "
        f"Col {tel['column_n'] + tel['table_n'] + tel['fixture_n'] + tel['arm_col_n']:.2f}N"
    )
    draw.text((14, H - BOT_H + 15), bot_txt, fill=(232, 240, 250), font=st["font_md"])
    return np.asarray(canvas, dtype=np.uint8)


def render_tianji_ph2_video(
    trace_dir: Path,
    out_mp4: Path,
    *,
    workers: int = 8,
    keyframes_dir: Path | None = None,
    crf: int = 23,
) -> dict[str, Any]:
    trace_meta = json.loads((trace_dir / "tianji_ph2_trace_meta.json").read_text())
    with np.load(trace_dir / "tianji_ph2_trace.npz") as npz:
        qpos_arr = npz["qpos"].copy()
    frames_tel = trace_meta["frames"]
    n_frames = len(frames_tel)
    assert qpos_arr.shape[0] == n_frames, f"qpos rows {qpos_arr.shape[0]} != frames {n_frames}"

    fps = int(round(float(trace_meta.get("fps", 25.0))))
    view_w, view_h = 640, 720 - 54 - 48
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if keyframes_dir is not None:
        keyframes_dir.mkdir(parents=True, exist_ok=True)

    first_drive = next((i for i, f in enumerate(frames_tel) if f["phase"] == "PH2_DRIVING"), n_frames // 6)
    first_rel = next(
        (i for i, f in enumerate(frames_tel) if f["phase"] in ("SAFE_HOLD", "SAFE_RELEASE")),
        max(0, n_frames - 25),
    )
    kf_map = {
        0: "key_start.png",
        min(n_frames - 1, (first_drive + first_rel) // 2): "key_drive_mid.png",
        first_rel: "key_release.png",
        n_frames - 1: "key_end.png",
    }

    tasks = [(qpos_arr[i], frames_tel[i]) for i in range(n_frames)]
    batch_sz = max(workers * 8, 64)
    saved_kf: list[str] = []

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(
            trace_meta["scene_xml"],
            view_w,
            view_h,
            trace_meta["hand_side"],
            trace_meta["obs_modality"],
            trace_meta["summary"],
            trace_meta["T_world_from_fixture"],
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
                imgs = list(pool.map(_render_frame, batch))
                for offset, img in enumerate(imgs):
                    gidx = start + offset
                    writer.append_data(img)
                    if keyframes_dir is not None and gidx in kf_map:
                        kfp = keyframes_dir / kf_map[gidx]
                        Image.fromarray(img).save(kfp)
                        saved_kf.append(str(kfp))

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
    (trace_dir / "render_tianji_ph2_report.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Render 1.0x CPU/OSMesa Tianji M6-S + A3.2_v1.2 + PH2 demo MP4.")
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--out-mp4", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--keyframes-dir", type=Path, default=None)
    p.add_argument("--crf", type=int, default=23)
    args = p.parse_args(argv)
    render_tianji_ph2_video(
        args.trace_dir,
        args.out_mp4,
        workers=args.workers,
        keyframes_dir=args.keyframes_dir,
        crf=args.crf,
    )


if __name__ == "__main__":
    main()

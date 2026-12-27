"""0-GPU Parallel CPU/OSMesa 1.0x Dual-View Renderer for Tianji MARVIN M6-S 7-DoF + `A3.2_v1.2` Demos.

Renders crisp 1280x720 @ 25 fps H.264 (`yuv420p`, `+faststart`, QuickTime-compatible) MP4 videos for BOTH
single-screw and 20-knob multi-screw demos across the full 2x2 matrix (`left/right` x `no_tactile/with_tactile`):
  - Left panel (640px): Wide 3/4 view showing the FULL Tianji MARVIN M6-S 7-DoF arm + anodized adapter +
    official `A3.2_v1.2` hand + birch board (plus live 4x5 progress grid for multi-screw).
  - Right panel (640px): Tracking close-up of the `A3.2_v1.2` hand & active star knob + live `<= 4.0 N`
    3-finger 3D force gauge + live Tianji 7-DoF arm joint & wrist-lock telemetry!
  - Accurate modality HUD:
      * `no_tactile`   -> `Pure Proprioception (197D, Zero Privileged Obs)`
      * `with_tactile` -> `With Tactile (233D, 36D kFunTouchData 0x04)`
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
    pw, ph = 314, 86
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(14, 18, 26, 224), outline=(72, 84, 102))
    draw.text((x0 + 8, y0 + 5), "Fingertip 3D Force (4.0 N Limit)", fill=(230, 238, 248), font=font_xs)

    bar_x0 = x0 + 62
    bar_w = 184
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
        draw.text((bar_x0 + bar_w + 8, by), f"{val:4.2f}N", fill=col, font=font_xs)
    draw.line([(red_x, y0 + 22), (red_x, y0 + 78)], fill=(255, 76, 76), width=2)


def _draw_tianji_arm_panel(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    tel: dict[str, Any],
    font_xs,
) -> None:
    pw, ph = 314, 52
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(14, 18, 26, 224), outline=(72, 84, 102))
    locked = bool(tel.get("wrist_locked", False))
    lock_txt = f"LOCKED (drift {tel.get('wrist_drift_mm', 0.0):.2f}mm)" if locked else f"7-DoF {tel.get('phase', 'MOVE')}"
    lock_col = (84, 228, 148) if locked else (96, 196, 255)
    draw.text((x0 + 8, y0 + 5), f"Tianji M6-S Wrist: {lock_txt}", fill=lock_col, font=font_xs)
    qd = tel.get("arm_q_deg", [0.0] * 7)
    j_str = f"J1-4:{qd[0]:+.0f} {qd[1]:+.0f} {qd[2]:+.0f} {qd[3]:+.0f}  J5-7:{qd[4]:+.0f} {qd[5]:+.0f} {qd[6]:+.0f}"
    draw.text((x0 + 8, y0 + 28), j_str, fill=(210, 220, 232), font=font_xs)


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
        cx = gx0 + col * (cell_sz + gap)
        cy = gy0 + (4 - row) * (cell_sz + gap)
        if completed[k_idx]:
            fill, outline = (52, 204, 118), (160, 245, 195)
        elif k_idx == active_k:
            fill, outline = (62, 180, 248), (225, 245, 255)
        else:
            fill, outline = (54, 62, 74), (92, 104, 120)
        draw.ellipse([cx, cy, cx + cell_sz, cy + cell_sz], fill=fill, outline=outline, width=2)


def _init_render_worker(
    scene_xml: str,
    view_w: int,
    view_h: int,
    mode: str,
    hand_side: str,
    obs_modality: str,
    knobs: list[dict[str, Any]],
    summary: dict[str, Any],
    T_world_from_board: list[list[float]] | None = None,
) -> None:
    m = mujoco.MjModel.from_xml_path(scene_xml)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), 1280)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), 720)
    if m.nlight >= 1:
        m.light_diffuse[0] = [0.72, 0.71, 0.69]
    if m.nlight >= 2:
        m.light_diffuse[1] = [0.36, 0.38, 0.42]
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=view_h, width=view_w)

    T_wb = np.eye(4, dtype=np.float64) if T_world_from_board is None else np.asarray(T_world_from_board, dtype=np.float64).reshape(4, 4)
    is_right = hand_side == "right"
    x_side = +1.0 if is_right else -1.0

    # Left panel: unobstructed front-outside 3/4 view showing the FULL `robot-sim-platform` column side-mounted rig:
    #   ground footplate (z=0..0.03m) + 100mm x 1.5m vertical column + z=1.23m side-mounted shoulder +
    #   7-DoF Tianji MARVIN M6-S arm + 6-piece adapter + A3.2_v1.2 hand + tabletop (z=0.75m) & birch board!
    cam_left = mujoco.MjvCamera()
    cam_left.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_left.lookat[:] = [0.16 * x_side, -0.26, 0.78]
    cam_left.distance = 2.15
    # Front-outside 3/4 view from +Y side looking back toward the column so the column NEVER occludes the arm or board
    cam_left.azimuth = -138.0 if is_right else -42.0
    cam_left.elevation = -18.0

    # Right panel: crisp front-side close-up centered on active knob & A3.2_v1.2 fingers in world coordinates
    cam_right = mujoco.MjvCamera()
    cam_right.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_right.lookat[:] = (T_wb @ np.array([0.0, 0.0, 0.058, 1.0]))[:3]
    cam_right.distance = 0.24 if mode == "all20" else 0.22
    cam_right.azimuth = -150.0 if is_right else -30.0
    cam_right.elevation = -26.0

    _WORKER_STATE.clear()
    _WORKER_STATE.update({
        "m": m,
        "d": d,
        "renderer": renderer,
        "cam_left": cam_left,
        "cam_right": cam_right,
        "T_wb": T_wb,
        "view_w": view_w,
        "view_h": view_h,
        "mode": mode,
        "hand_side": hand_side,
        "obs_modality": obs_modality,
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
    T_wb = st["T_wb"]
    d.qpos[:] = qpos
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    st["renderer"].update_scene(d, camera=st["cam_left"])
    img_l = st["renderer"].render()

    k_idx = int(tel["k"])
    kx, ky = float(st["knobs"][k_idx]["xy_m"][0]), float(st["knobs"][k_idx]["xy_m"][1])
    board_z0 = float(T_wb[2, 3])
    palm_z_rel = float(tel["palm_xyz"][2]) - board_z0
    z_track_rel = 0.056 + 0.35 * max(0.0, palm_z_rel - 0.175)
    look_w = (T_wb @ np.array([kx - 0.015, ky, z_track_rel, 1.0]))[:3]
    st["cam_right"].lookat[:] = look_w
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
    mode_lbl = "Single-Screw" if st["mode"] == "single" else f"{s['n_completed']}/{s['n_knobs']} Multi-Screw Board"
    draw.text(
        (14, 6),
        f"Tianji MARVIN M6-S (7-DoF) + A3.2_v1.2 {side_lbl} Hand  |  {mode_lbl}  |  SDK 2.0.0",
        fill=(242, 246, 252),
        font=st["font_lg"],
    )
    mod_txt = (
        "With Tactile (233D, 36D kFunTouchData 0x04)"
        if st["obs_modality"] == "with_tactile"
        else "Pure Proprioception (197D, Zero Privileged Obs)"
    )
    phase = tel["phase"]
    p_col = (84, 224, 148) if phase == "SCREWING" else ((92, 198, 255) if "ARM" in phase else (246, 202, 82))
    draw.text((14, 30), f"{mod_txt}  |  Phase: {phase}", fill=p_col, font=st["font_sm"])
    draw.text((W - 148, 15), "1.0x Real-Time", fill=(120, 232, 152), font=st["font_md"])

    draw.rectangle([10, TOP_H + 8, 312, TOP_H + 30], fill=(14, 18, 26, 200))
    draw.text((16, TOP_H + 12), "Tianji M6-S Column Side-Mount (z=1.23m)", fill=(232, 238, 245), font=st["font_xs"])
    if st["mode"] == "all20":
        _draw_4x5_grid(draw, 10, H - BOT_H - 142, st["knobs"], tel["completed"], k_idx, st["font_xs"])

    draw.rectangle([VIEW_W + 10, TOP_H + 8, VIEW_W + 225, TOP_H + 30], fill=(14, 18, 26, 200))
    lbl_r = "A3.2_v1.2 Hand Close-Up" if st["mode"] == "single" else f"Close-Up (Knob {k_idx + 1:02d}/{s['n_knobs']})"
    draw.text((VIEW_W + 16, TOP_H + 12), lbl_r, fill=(232, 238, 245), font=st["font_xs"])

    _draw_force_panel(draw, W - 324, TOP_H + 8, tel["f3"], tel["sub_f3"], st["font_xs"])
    _draw_tianji_arm_panel(draw, W - 324, TOP_H + 100, tel, st["font_xs"])

    n_done = sum(1 for c in tel["completed"] if c)
    max_f_str = f"Max {s['max_f_n']:.2f}N" if "max_f_n" in s else f"P90 {s['mean_p90_f_n']:.2f}N"
    if st["mode"] == "single":
        bot_txt = (
            f"t = {tel['t']:5.2f} s   |   Turns: +{tel['k_turns']:5.2f}   |   "
            f"{s['mean_screwing_rpm']:.1f} RPM   |   <=4.0N: {s['mean_pct_le_4N']:.1f}% ({max_f_str})   |   "
            f"Board {tel['board_n']:.2f}N   ArmCol {tel['arm_col_n']:.2f}N"
        )
    else:
        bot_txt = (
            f"t = {tel['t']:6.2f} s   |   Done: {n_done:02d}/{s['n_knobs']}   |   "
            f"Knob #{k_idx + 1:02d}: +{tel['k_turns']:4.2f} t   |   Total: +{tel['tot_turns']:5.1f} t   |   "
            f"<=4N {s['mean_pct_le_4N']:.1f}% ({max_f_str})   |   "
            f"Board {tel['board_n']:.2f}N  Nbr {tel['nbr_n']:.2f}N  Arm {tel['arm_col_n']:.2f}N"
        )
    draw.text((14, H - BOT_H + 15), bot_txt, fill=(232, 240, 250), font=st["font_md"])
    return np.asarray(canvas, dtype=np.uint8)


def render_tianji_demo_video(
    trace_dir: Path,
    out_mp4: Path,
    *,
    workers: int = 8,
    keyframes_dir: Path | None = None,
    crf: int = 24,
) -> dict[str, Any]:
    trace_meta = json.loads((trace_dir / "tianji_demo_trace_meta.json").read_text())
    with np.load(trace_dir / "tianji_demo_trace.npz") as npz:
        qpos_arr = npz["qpos"].copy()
    frames_tel = trace_meta["frames"]
    n_frames = len(frames_tel)
    assert qpos_arr.shape[0] == n_frames, f"qpos rows {qpos_arr.shape[0]} != frames {n_frames}"

    fps = int(round(float(trace_meta.get("fps", 25.0))))
    view_w, view_h = 640, 720 - 54 - 48
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if keyframes_dir is not None:
        keyframes_dir.mkdir(parents=True, exist_ok=True)

    first_screw = next((i for i, f in enumerate(frames_tel) if f["phase"] == "SCREWING"), n_frames // 5)
    kf_map = {
        0: "key_start.png",
        first_screw: "key_screw_start.png",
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
            trace_meta["mode"],
            trace_meta["hand_side"],
            trace_meta["obs_modality"],
            trace_meta["knobs"],
            trace_meta["summary"],
            trace_meta.get("T_world_from_board"),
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
    (trace_dir / "render_tianji_report.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Render 1.0x CPU/OSMesa Tianji M6-S + A3.2_v1.2 demo MP4.")
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--out-mp4", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--keyframes-dir", type=Path, default=None)
    p.add_argument("--crf", type=int, default=24)
    args = p.parse_args(argv)
    render_tianji_demo_video(
        args.trace_dir,
        args.out_mp4,
        workers=args.workers,
        keyframes_dir=args.keyframes_dir,
        crf=args.crf,
    )


if __name__ == "__main__":
    main()

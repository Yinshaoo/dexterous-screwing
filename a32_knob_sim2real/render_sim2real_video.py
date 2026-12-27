"""Render 1.0x Dual-View Full-HD (1280x720 @ 25fps) Sim-to-Real video with live per-finger <= 4.0 N force bars!

Features:
  - 8-process streaming parallel OSMesa rendering (< 60 s wall clock, < 2.5 GB RAM).
  - Left: 3/4 bench overview | Right: unobstructed front-top pad close-up (azimuth=92 deg, elev=-30 deg).
  - Live per-finger 3D force gauge (Thumb/Index/Middle) with 4.0 N hardware threshold redline + 500 Hz peak tick.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


_WORKER_STATE: dict = {}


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
    """Draw real-time 3-finger 3D force gauge with crisp 4.0 N redline and 500 Hz peak tick."""
    pw, ph = 296, 88
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(16, 20, 28, 228), outline=(72, 84, 102))
    draw.text((x0 + 8, y0 + 5), "Fingertip 3D Force (4.0 N Hardware Limit)", fill=(230, 238, 248), font=font_xs)

    bar_x0 = x0 + 62
    bar_w = 170
    max_n = 6.0
    red_x = bar_x0 + int(round(bar_w * (4.0 / max_n)))
    names = ("Thumb", "Index", "Middle")
    for idx, (nm, val, sval) in enumerate(zip(names, f3, sub_f3, strict=True)):
        by = y0 + 25 + idx * 19
        draw.text((x0 + 8, by), nm, fill=(210, 218, 230), font=font_xs)
        draw.rectangle([bar_x0, by + 2, bar_x0 + bar_w, by + 13], fill=(38, 46, 58))
        frac = min(1.0, max(0.0, float(val) / max_n))
        bw = int(round(bar_w * frac))
        col = (64, 214, 128) if val <= 3.5 else ((245, 190, 52) if val <= 4.0 else (240, 74, 74))
        if bw > 0:
            draw.rectangle([bar_x0, by + 2, bar_x0 + bw, by + 13], fill=col)
        # Subtle white vertical tick showing 500 Hz substep peak
        sfrac = min(1.0, max(0.0, float(sval) / max_n))
        sx = bar_x0 + int(round(bar_w * sfrac))
        if sval > 0.15:
            draw.line([(sx, by + 1), (sx, by + 14)], fill=(235, 242, 250, 210), width=2)
        draw.text((bar_x0 + bar_w + 6, by), f"{val:4.2f}N", fill=col, font=font_xs)
    draw.line([(red_x, y0 + 23), (red_x, y0 + 80)], fill=(255, 76, 76), width=2)


def resolve_hand_base_link(meta: dict) -> str:
    """Resolve the fixed root body name (`palm_link` for A3.2_v1.2, `base_link` for legacy 1204)."""
    return str(meta.get("hand_base_link", "base_link"))


def camera_presets_for_side(hand_side: str) -> tuple[dict, dict]:
    """Return `(cam_left_cfg, cam_right_cfg)` mirrored across the XZ plane for right-hand scenes."""
    y_sign = 1.0 if hand_side != "right" else -1.0
    az_sign = 1.0 if hand_side != "right" else -1.0
    cam_left = {
        "lookat": [0.000, 0.005 * y_sign, 0.062],
        "distance": 0.255,
        "azimuth": 142.0 * az_sign,
        "elevation": -26.0,
    }
    cam_right = {
        "lookat": [0.000, 0.002 * y_sign, 0.047],
        "distance": 0.162,
        "azimuth": 92.0 * az_sign,
        "elevation": -30.0,
    }
    return cam_left, cam_right


def _init_render_worker(
    scene_xml: str,
    view_w: int,
    view_h: int,
    hand_base_link: str = "base_link",
    hand_side: str = "left",
) -> None:
    m = mujoco.MjModel.from_xml_path(scene_xml)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), 1280)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), 720)
    # Soften lights slightly so natural birch wood grain reads crisply without overexposure
    if m.nlight >= 1:
        m.light_diffuse[0] = [0.68, 0.67, 0.65]
    if m.nlight >= 2:
        m.light_diffuse[1] = [0.34, 0.36, 0.40]
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=view_h, width=view_w)

    cfg_l, cfg_r = camera_presets_for_side(hand_side)
    cam_left = mujoco.MjvCamera()
    cam_left.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_left.lookat[:] = cfg_l["lookat"]
    cam_left.distance = cfg_l["distance"]
    cam_left.azimuth = cfg_l["azimuth"]
    cam_left.elevation = cfg_l["elevation"]

    cam_right = mujoco.MjvCamera()
    cam_right.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_right.lookat[:] = cfg_r["lookat"]
    cam_right.distance = cfg_r["distance"]
    cam_right.azimuth = cfg_r["azimuth"]
    cam_right.elevation = cfg_r["elevation"]

    _WORKER_STATE.clear()
    _WORKER_STATE.update({
        "m": m,
        "d": d,
        "base_id": m.body(hand_base_link).id,
        "renderer": renderer,
        "cam_left": cam_left,
        "cam_right": cam_right,
        "view_w": view_w,
        "view_h": view_h,
        "font_lg": _load_font(19),
        "font_md": _load_font(15),
        "font_sm": _load_font(13),
        "font_xs": _load_font(12),
    })


def _render_one_frame(task: tuple) -> np.ndarray:
    qpos, base_pos, base_quat, clip_badge, tel, csum = task
    st = _WORKER_STATE
    m, d = st["m"], st["d"]
    bid = st["base_id"]
    if not (np.allclose(m.body_pos[bid], base_pos) and np.allclose(m.body_quat[bid], base_quat)):
        m.body_pos[bid] = base_pos
        m.body_quat[bid] = base_quat
        mujoco.mj_setConst(m, d)

    d.qpos[:] = qpos
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    st["renderer"].update_scene(d, camera=st["cam_left"])
    img_l = st["renderer"].render()
    st["renderer"].update_scene(d, camera=st["cam_right"])
    img_r = st["renderer"].render()

    W, H = 1280, 720
    TOP_H, BOT_H = 52, 48
    VIEW_W = st["view_w"]

    canvas = Image.new("RGB", (W, H), (14, 18, 24))
    canvas.paste(Image.fromarray(img_l), (0, TOP_H))
    canvas.paste(Image.fromarray(img_r), (VIEW_W, TOP_H))

    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.line([(VIEW_W, TOP_H), (VIEW_W, H - BOT_H)], fill=(48, 58, 74), width=2)
    draw.rectangle([0, 0, W, TOP_H], fill=(16, 22, 32))
    draw.rectangle([0, H - BOT_H, W, H], fill=(16, 22, 32))

    mod = str(csum.get("obs_modality") or csum.get("modality") or "no_tactile")
    mod_hdr = "With Tactile (36D kFunTouchData 0x04)" if mod == "with_tactile" else "Pure Proprioception (Zero Privileged Obs)"
    draw.text((14, 6), f"A3.2 Sim-to-Real Single-Knob  |  100% Fixed Wrist  |  {mod_hdr}", fill=(242, 246, 252), font=st["font_lg"])
    draw.text((14, 30), clip_badge, fill=(112, 214, 255), font=st["font_sm"])
    draw.text((W - 150, 14), "1.0x Real-Time", fill=(120, 232, 152), font=st["font_md"])

    draw.rectangle([10, TOP_H + 8, 170, TOP_H + 30], fill=(16, 20, 28, 195))
    draw.text((16, TOP_H + 12), "3/4 Bench Overview", fill=(232, 238, 245), font=st["font_xs"])
    draw.rectangle([VIEW_W + 10, TOP_H + 8, VIEW_W + 205, TOP_H + 30], fill=(16, 20, 28, 195))
    draw.text((VIEW_W + 16, TOP_H + 12), "Front-Top Pad Close-Up", fill=(232, 238, 245), font=st["font_xs"])

    _draw_force_panel(draw, VIEW_W + VIEW_W - 308, TOP_H + 8, tel["f3"], tel.get("sub_f3", tel["f3"]), st["font_xs"])

    t_s = tel["t"]
    turns = tel["turns"]
    rpm_live = (turns / max(t_s, 0.2)) * 60.0
    le4_pct = csum["pct_le_4N"] * 100.0
    bot_txt = (
        f"t = {t_s:5.2f} s   |   Turns = +{turns:5.2f}   |   Speed = {rpm_live:5.1f} RPM   |   "
        f"<=4.0N = {le4_pct:5.1f}% (P90 {csum['p90_f_n']:.2f}N)   |   Board = {tel['board_n']:.2f} N   |   "
        f"3-Finger Coop {csum['tau_shares']}"
    )
    draw.text((14, H - BOT_H + 15), bot_txt, fill=(230, 238, 248), font=st["font_md"])
    return np.asarray(canvas, dtype=np.uint8)


def render_sim2real_video(
    scene_meta_path: Path,
    eval_dir: Path,
    out_mp4: Path,
    *,
    fps: int = 25,
    stride: int = 2,
    workers: int = 8,
    save_keyframes_dir: Path | None = None,
) -> dict:
    meta = json.loads(scene_meta_path.read_text())
    traces_npz = np.load(eval_dir / "video_traces.npz")
    traces_meta = json.loads((eval_dir / "video_traces_meta.json").read_text())
    n_clips = int(traces_npz["n_clips"])

    VIEW_W, VIEW_H = 640, 720 - 52 - 48
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if save_keyframes_dir is not None:
        save_keyframes_dir.mkdir(parents=True, exist_ok=True)

    # Build flat ordered task list with keyframe markers
    tasks = []
    kf_map: dict[int, str] = {}
    for ci in range(n_clips):
        qpos_arr = traces_npz[f"qpos_{ci}"]
        base_pos = traces_npz[f"base_pos_{ci}"]
        base_quat = traces_npz[f"base_quat_{ci}"]
        cmeta = traces_meta[ci]
        csum = cmeta["summary"]
        ctel = cmeta["telemetry"]
        dr = csum["dr_info"]
        off = dr["offset_xyz_mm"]
        tf_mnm = dr["thread_friction_nm"] * 1000.0
        if ci == 0:
            clip_badge = f"Clip 1/{n_clips}: Nominal (0.0mm offset | {tf_mnm:.1f} mNm thread)"
        else:
            clip_badge = (
                f"Clip {ci+1}/{n_clips}: DR=1.0 (dXYZ=[{off[0]:+.1f},{off[1]:+.1f},{off[2]:+.1f}]mm | "
                f"Thread {tf_mnm:.1f} mNm | Delay {csum['act_delay_steps']*20}ms)"
            )
        fidxs = list(range(0, len(qpos_arr), stride))
        if (len(qpos_arr) - 1) not in fidxs:
            fidxs.append(len(qpos_arr) - 1)
        kf_targets = {fidxs[0], fidxs[len(fidxs) // 2], fidxs[-1]}
        for fi in fidxs:
            gidx = len(tasks)
            tasks.append((qpos_arr[fi], base_pos, base_quat, clip_badge, ctel[fi], csum))
            if fi in kf_targets:
                kf_map[gidx] = f"clip{ci}_step{fi:04d}.png"

    # Stream in bounded batches to keep peak RAM < 2.5 GB!
    batch_sz = max(workers * 8, 64)
    saved_kf = []
    hand_base_link = resolve_hand_base_link(meta)
    hand_side = str(meta.get("hand_side", "left"))
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_render_worker,
        initargs=(meta["scene_xml"], VIEW_W, VIEW_H, hand_base_link, hand_side),
    ) as pool:
        with imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=8, macro_block_size=16) as writer:
            for start in range(0, len(tasks), batch_sz):
                batch = tasks[start:start + batch_sz]
                frames = list(pool.map(_render_one_frame, batch))
                for offset, fr in enumerate(frames):
                    gidx = start + offset
                    writer.append_data(fr)
                    if save_keyframes_dir is not None and gidx in kf_map:
                        kfp = save_keyframes_dir / kf_map[gidx]
                        Image.fromarray(fr).save(kfp)
                        saved_kf.append(str(kfp))

    res = {
        "out_mp4": str(out_mp4),
        "n_clips": n_clips,
        "total_frames": len(tasks),
        "duration_s": round(len(tasks) / fps, 2),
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
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--keyframes-dir", type=Path, default=None)
    args = p.parse_args()
    render_sim2real_video(
        args.scene_meta,
        args.eval_dir,
        args.out_mp4,
        workers=args.workers,
        save_keyframes_dir=args.keyframes_dir,
    )


if __name__ == "__main__":
    main()

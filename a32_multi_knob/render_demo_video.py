"""Render 1.0x real-time dual-view (4x5 Full Board Overview + Front-Side Tracking 3-Finger Close-Up) MP4!

Works seamlessly for both 4-knob and ALL-20-KNOBS (4x5) sequential board completion demos!
Resolution: 1280x720 @ 25 fps, exact 1.0x real physical simulation time.
HUD includes:
  - Active knob (1/20 .. 20/20) & Phase pill (3-FINGER COOP RL / FIXED TRANSIT / ALL 20 COMPLETE)
  - Live per-knob turns & RPM, total cumulative board turns (+X / 240)
  - Live Thumb / Index / Middle contact badges + CW torque share bars (bottom-right)
  - Live 4x5 board progress mini-map (bottom-left: grey=pending, green=active, gold=tightened!)
  - Board Force, Neighbor Force, Wrist Yaw (0.0 deg)
"""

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
_G_CAM_TRACK = None


def _init_worker(scene_xml: str, hand_joints: list[str], wrist_joints: list[str], knob_names: list[str], w: int, h: int) -> None:
    global _G_MODEL, _G_DATA, _G_RENDERER, _G_OPT, _G_QMAP, _G_CAM_TRACK
    _G_MODEL = mujoco.MjModel.from_xml_path(scene_xml)
    _G_DATA = mujoco.MjData(_G_MODEL)
    _G_RENDERER = mujoco.Renderer(_G_MODEL, height=h, width=w)
    _G_OPT = mujoco.MjvOption()
    _G_OPT.geomgroup[0] = 1
    _G_OPT.geomgroup[1] = 1
    _G_OPT.geomgroup[3] = 0
    _G_QMAP = {
        "hand": [int(_G_MODEL.joint(jname).qposadr[0]) for jname in hand_joints],
        "wrist": [int(_G_MODEL.joint(wname).qposadr[0]) for wname in wrist_joints],
        "knobs": [
            (
                int(_G_MODEL.joint(f"{kn}_z").qposadr[0]),
                int(_G_MODEL.joint(f"{kn}_theta").qposadr[0]),
            )
            for kn in knob_names
        ],
    }
    _G_CAM_TRACK = mujoco.MjvCamera()
    _G_CAM_TRACK.type = mujoco.mjtCamera.mjCAMERA_FREE
    _G_CAM_TRACK.distance = 0.190
    _G_CAM_TRACK.azimuth = 125.0   # front-side unobstructed view of Thumb + Index + Middle & star knob!
    _G_CAM_TRACK.elevation = -28.0


def _load_font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _render_chunk(args: tuple) -> list[tuple[int, bytes]]:
    chunk, w, h, goal_turns, active_knobs = args
    font_title = _load_font(19)
    font_sub = _load_font(14)
    font_lbl = _load_font(13)
    font_sm = _load_font(11)
    n_knobs = len(active_knobs)
    out = []

    for fidx, rec, cam_xy in chunk:
        _G_DATA.qpos[:] = 0.0
        for val, dst in zip(rec["hand_q"], _G_QMAP["hand"], strict=True):
            _G_DATA.qpos[dst] = val
        for val, dst in zip(rec["wrist_q_all"], _G_QMAP["wrist"], strict=True):
            _G_DATA.qpos[dst] = val
        for (z_val, th_val), (z_adr, th_adr) in zip(
            zip(rec["all_knob_zs"], rec["all_knob_thetas"], strict=True),
            _G_QMAP["knobs"],
            strict=True,
        ):
            _G_DATA.qpos[z_adr] = z_val
            _G_DATA.qpos[th_adr] = th_val
        mujoco.mj_forward(_G_MODEL, _G_DATA)

        _G_RENDERER.update_scene(_G_DATA, camera="overview_cam", scene_option=_G_OPT)
        img_left = Image.fromarray(_G_RENDERER.render())

        wz = float(rec["wrist_q_all"][2]) if len(rec["wrist_q_all"]) >= 3 else 0.0
        _G_CAM_TRACK.lookat[0] = float(cam_xy[0]) - 0.004
        _G_CAM_TRACK.lookat[1] = float(cam_xy[1]) + 0.002
        _G_CAM_TRACK.lookat[2] = 0.056 + 0.45 * max(0.0, wz)
        _G_RENDERER.update_scene(_G_DATA, camera=_G_CAM_TRACK, scene_option=_G_OPT)
        img_right = Image.fromarray(_G_RENDERER.render())

        hdr_h = 84
        canvas = Image.new("RGB", (w * 2, h + hdr_h), (14, 20, 28))
        canvas.paste(img_left, (0, hdr_h))
        canvas.paste(img_right, (w, hdr_h))
        draw = ImageDraw.Draw(canvas)
        draw.line([(w, hdr_h), (w, h + hdr_h)], fill=(70, 88, 108), width=2)

        phase = rec["phase"]
        k_idx = int(rec["active_knob_idx"])
        t_s = float(rec["time_s"])
        all_t = rec["all_knob_turns"]
        done_cnt = sum(1 for v in all_t if v >= goal_turns - 0.05)
        tot_turns = float(sum(all_t))
        k_turns = float(all_t[k_idx])
        k_rpm = float(rec["active_rpm"])
        sh = rec["finger_torque_shares"]
        f_pad = rec["finger_pad"]
        multi_pct = 100.0 * float(rec["multi_finger_frac"])
        bd_fn = float(rec["board_force_n"])
        nbr_fn = float(rec["neighbor_force_n"])

        title = f"A3.2 Left Hand  |  4x5 Board All-{n_knobs} Sequential High-Speed 3-Finger Cooperative RL (1.0x)"
        draw.text((14, 7), title, fill=(242, 247, 252), font=font_title)

        if phase == "SCREW_RL":
            pill_col, pill_txt = (24, 152, 84), f"KNOB {k_idx+1}/{n_knobs}: 3-FINGER COOP RL"
        elif phase == "FIXED_TRANSIT":
            tgt_k = min(n_knobs - 1, done_cnt)
            pill_col, pill_txt = (28, 126, 186), f"FIXED TRANSIT -> KNOB {tgt_k+1}/{n_knobs}"
        else:
            pill_col, pill_txt = (210, 145, 25), f"ALL {n_knobs}/{n_knobs} KNOBS TIGHTENED!"
        draw.rounded_rectangle([14, 33, 336, 56], radius=4, fill=pill_col)
        draw.text((22, 37), pill_txt, fill=(255, 255, 255), font=font_lbl)

        sub1 = (
            f"t = {t_s:6.2f} s   |   Knob {k_idx+1}: +{k_turns:5.2f}/{goal_turns:.0f} ({k_rpm:5.1f} RPM)   |   "
            f"Board: {done_cnt}/{n_knobs} Done  (Total +{tot_turns:5.1f} / {n_knobs*goal_turns:.0f} turns)"
        )
        draw.text((348, 36), sub1, fill=(138, 240, 178), font=font_sub)

        t_on = "ON" if f_pad[0] > 0 else "--"
        i_on = "ON" if f_pad[1] > 0 else "--"
        m_on = "ON" if f_pad[2] > 0 else "--"
        sub2 = (
            f"3-Finger CW Torque Share:  Thumb [{t_on}] {sh[0]*100:4.1f}%  |  Index [{i_on}] {sh[1]*100:4.1f}%  |  "
            f"Middle [{m_on}] {sh[2]*100:4.1f}%   ||   Multi-Finger: {multi_pct:4.1f}%   |   "
            f"Board: {bd_fn:.2f}N  Nbr: {nbr_fn:.2f}N  Yaw: 0.0 deg"
        )
        draw.text((14, 62), sub2, fill=(184, 214, 240), font=font_lbl)

        draw.rectangle([10, hdr_h + 8, 318, hdr_h + 32], fill=(14, 20, 28))
        draw.text((18, hdr_h + 12), "4x5 (20-KNOB) BOARD OVERVIEW (1.0x)", fill=(235, 242, 248), font=font_lbl)
        draw.rectangle([w + 10, hdr_h + 8, w + 312, hdr_h + 32], fill=(14, 20, 28))
        draw.text((w + 18, hdr_h + 12), "TRACKING 3-FINGER CLOSE-UP (1.0x)", fill=(235, 242, 248), font=font_lbl)

        # Mini 4x5 board progress status grid (bottom-left of Left Panel)
        gx0, gy0 = 12, h + hdr_h - 118
        draw.rounded_rectangle([gx0, gy0, gx0 + 114, gy0 + 108], radius=5, fill=(14, 20, 28))
        draw.text((gx0 + 10, gy0 + 5), f"4x5 MAP ({done_cnt}/{n_knobs})", fill=(215, 228, 240), font=font_sm)
        cell_to_k = {tuple(spec["cell"]): idx for idx, spec in enumerate(active_knobs)}
        for ci in range(4):
            for ri in range(5):
                # Row 4 at top -> Row 0 at bottom
                cx = gx0 + 18 + ci * 25
                cy = gy0 + 28 + (4 - ri) * 17
                kk = cell_to_k.get((ci, ri), -1)
                if kk < 0:
                    col = (60, 70, 82)
                elif all_t[kk] >= goal_turns - 0.05:
                    col = (235, 178, 42)  # gold = tightened flush!
                elif kk == k_idx and phase == "SCREW_RL":
                    col = (46, 224, 120)  # bright green = actively screwing!
                else:
                    col = (90, 108, 126)  # slate = pending
                draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=col)

        # Live T/I/M torque share bar chart (bottom-right of Right Panel)
        if phase == "SCREW_RL":
            bx0, by0 = w + w - 196, h + hdr_h - 84
            draw.rounded_rectangle([bx0, by0, bx0 + 184, by0 + 74], radius=5, fill=(14, 20, 28))
            labels = [("Thumb", sh[0], f_pad[0] > 0, (255, 165, 64)),
                      ("Index", sh[1], f_pad[1] > 0, (76, 214, 134)),
                      ("Middle", sh[2], f_pad[2] > 0, (82, 184, 255))]
            for li, (lname, sval, is_on, col) in enumerate(labels):
                yy = by0 + 8 + li * 21
                draw.text((bx0 + 8, yy + 1), lname, fill=(230, 238, 245) if is_on else (130, 145, 160), font=font_lbl)
                draw.rectangle([bx0 + 66, yy + 3, bx0 + 146, yy + 15], fill=(38, 48, 60))
                bw = int(round(80.0 * min(1.0, max(0.0, sval))))
                if bw > 0:
                    draw.rectangle([bx0 + 66, yy + 3, bx0 + 66 + bw, yy + 15], fill=col)
                draw.text((bx0 + 150, yy + 1), f"{sval*100:2.0f}%", fill=(230, 238, 245), font=font_lbl)

        out.append((fidx, np.asarray(canvas, dtype=np.uint8).tobytes()))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--out-name", type=str, default="a32-multi-knob-4x5-all20-1x.mp4")
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()

    meta = json.loads(args.scene_meta.read_text())
    trace = json.loads(args.trace.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    frames_raw = trace["frames"]
    sampled = frames_raw[0::2]
    if frames_raw and (len(frames_raw) % 2 == 0):
        sampled.append(frames_raw[-1])

    cam_xys: list[tuple[float, float]] = []
    cx, cy = float(sampled[0]["wrist_q_all"][0]), float(sampled[0]["wrist_q_all"][1])
    for rec in sampled:
        tx, ty = float(rec["wrist_q_all"][0]), float(rec["wrist_q_all"][1])
        cx = 0.85 * cx + 0.15 * tx
        cy = 0.85 * cy + 0.15 * ty
        cam_xys.append((cx, cy))

    panel_w, panel_h = 640, 636
    hdr_h = 84
    full_w, full_h = panel_w * 2, panel_h + hdr_h
    n_frames = len(sampled)
    print(f"Rendering {n_frames} frames ({n_frames/25.0:.2f}s @ 25fps, 1.0x real time, {full_w}x{full_h}) across {args.workers} workers...", flush=True)

    knob_names = [k["name"] for k in trace["active_knobs"]]
    n_knobs = len(knob_names)
    key_indices = {
        "key_start.png": 0,
        "key_knob1_mid.png": next((i for i, r in enumerate(sampled) if r["active_knob_idx"] == 0 and r["all_knob_turns"][0] >= 5.0), n_frames // 20),
        "key_quarter.png": n_frames // 4,
        "key_half.png": n_frames // 2,
        "key_three_quarter.png": (3 * n_frames) // 4,
        "key_end.png": n_frames - 1,
    }
    key_idx_to_name = {idx: fname for fname, idx in key_indices.items()}

    out_mp4 = args.out_dir / args.out_name
    writer = imageio.get_writer(
        out_mp4,
        fps=25,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=16,
    )

    # Stream in compact contiguous batches (~300 MB peak RAM even for 5000+ frames!)
    batch_size = max(args.workers * 8, 64)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(meta["scene_xml"], trace["hand_joints"], trace["wrist_joints"], knob_names, panel_w, panel_h),
    ) as ex:
        for start in range(0, n_frames, batch_size):
            end = min(start + batch_size, n_frames)
            sub_items = [(i, sampled[i], cam_xys[i]) for i in range(start, end)]
            chunks = [sub_items[w_i::args.workers] for w_i in range(args.workers)]
            chunks = [c for c in chunks if c]
            batch_buf: dict[int, np.ndarray] = {}
            futs = [
                ex.submit(_render_chunk, (c, panel_w, panel_h, float(trace["goal_turns"]), trace["active_knobs"]))
                for c in chunks
            ]
            for fut in futs:
                for fidx, raw_bytes in fut.result():
                    batch_buf[fidx] = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((full_h, full_w, 3))
            for i in range(start, end):
                frame = batch_buf.pop(i)
                writer.append_data(frame)
                if i in key_idx_to_name:
                    Image.fromarray(frame).save(args.out_dir / key_idx_to_name[i])
            if (end % 500 < batch_size) or end == n_frames:
                print(f"Encoded {end}/{n_frames} frames ({100.0*end/n_frames:.1f}%)", flush=True)
    writer.close()

    vid_sha = hashlib.sha256(out_mp4.read_bytes()).hexdigest()
    rep = {
        "video": str(out_mp4),
        "video_sha256": vid_sha,
        "n_knobs": n_knobs,
        "frames": n_frames,
        "fps": 25,
        "playback_speed": 1.0,
        "duration_s": round(n_frames / 25.0, 2),
        "resolution": [full_w, full_h],
        "final_time_s": sampled[-1]["time_s"],
        "final_completed_knobs": sum(1 for v in sampled[-1]["all_knob_turns"] if v >= float(trace["goal_turns"]) - 0.05),
        "final_total_turns": round(float(sum(sampled[-1]["all_knob_turns"])), 3),
        "keyframes": {k: int(v) for k, v in key_indices.items()},
    }
    (args.out_dir / "render_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()

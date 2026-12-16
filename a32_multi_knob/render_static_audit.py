"""Render 4-view static audit PNG of the photo-matched 4x5 (20-knob) birch board + A3.2 hand grasp."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scene-dir", type=Path, required=True)
    args = p.parse_args()

    meta = json.loads((args.scene_dir / "demo_scene_meta.json").read_text())
    model = mujoco.MjModel.from_xml_path(meta["scene_xml"])
    data = mujoco.MjData(model)
    q0 = np.asarray(meta["initial_qpos_rad"], dtype=float)
    hand_joints = [
        "thumb_base_rotation_axis1_joint", "thumb_base_rotation_axis2_joint",
        "thumb_mcp_flexion_extension_joint", "thumb_ip_flexion_extension_joint",
        "index_mcp_flexion_extension_joint", "index_mcp_abduction_adduction_joint",
        "index_pip_flexion_extension_joint", "index_dip_flexion_extension_joint",
        "middle_mcp_flexion_extension_joint", "middle_mcp_abduction_adduction_joint",
        "middle_pip_flexion_extension_joint", "middle_dip_flexion_extension_joint",
        "ring_mcp_flexion_extension_joint", "ring_mcp_abduction_adduction_joint",
        "ring_pip_flexion_extension_joint", "ring_dip_flexion_extension_joint",
        "little_mcp_flexion_extension_joint", "little_mcp_abduction_adduction_joint",
        "little_pip_flexion_extension_joint", "little_dip_flexion_extension_joint",
    ]
    for name, val in zip(hand_joints, q0, strict=True):
        data.qpos[model.joint(name).qposadr[0]] = val
    # Place hand over Knob 0!
    xy0 = meta["active_knobs"][0]["xy"]
    data.qpos[model.joint("wrist_x").qposadr[0]] = xy0[0]
    data.qpos[model.joint("wrist_y").qposadr[0]] = xy0[1]
    data.qpos[model.joint("wrist_z").qposadr[0]] = 0.0
    mujoco.mj_forward(model, data)

    w, h = 640, 480
    renderer = mujoco.Renderer(model, height=h, width=w)
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[3] = 0

    # Tracking close-up camera centered on Knob 0
    cam_close = mujoco.MjvCamera()
    cam_close.lookat[:] = [xy0[0], xy0[1], 0.052]
    cam_close.distance, cam_close.azimuth, cam_close.elevation = 0.16, 125.0, -28.0

    # Wide photo-matched overview of the full 4x5 (20-knob) birch board
    cam_board = mujoco.MjvCamera()
    cam_board.lookat[:] = [0.0, 0.0, 0.045]
    cam_board.distance, cam_board.azimuth, cam_board.elevation = 0.44, 130.0, -38.0

    # Top-down layout photo comparison view
    cam_top = mujoco.MjvCamera()
    cam_top.lookat[:] = [0.0, 0.0, 0.045]
    cam_top.distance, cam_top.azimuth, cam_top.elevation = 0.42, 90.0, -78.0

    # Side clearance view (checks Ring/Little height above neighboring knobs!)
    cam_side = mujoco.MjvCamera()
    cam_side.lookat[:] = [xy0[0], xy0[1], 0.058]
    cam_side.distance, cam_side.azimuth, cam_side.elevation = 0.24, 90.0, -10.0

    views = [
        (cam_board, "4x5 BOARD OVERVIEW (20 KNOBS)"),
        (cam_close, "KNOB 0 CLOSE-UP GRASP"),
        (cam_side, "SIDE CLEARANCE VIEW"),
        (cam_top, "TOP-DOWN 4x5 LAYOUT"),
    ]
    tiles = []
    for cam, label in views:
        renderer.update_scene(data, camera=cam, scene_option=opt)
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        draw.rectangle([8, 8, 285, 34], fill=(15, 22, 30))
        draw.text((16, 14), label, fill=(235, 242, 248))
        tiles.append(img)
    renderer.close()

    grid = Image.new("RGB", (w * 2, h * 2))
    grid.paste(tiles[0], (0, 0))
    grid.paste(tiles[1], (w, 0))
    grid.paste(tiles[2], (0, h))
    grid.paste(tiles[3], (w, h))
    out_png = args.scene_dir / "board_4x5_audit.png"
    grid.save(out_png)
    print("Saved 4x5 board audit PNG:", out_png, flush=True)


if __name__ == "__main__":
    main()

"""Render 4-view static visual inspection PNG of the fitted A3.2 + 25 mm 6-Lobe Star Knob Board grasp."""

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

    meta = json.loads((args.scene_dir / "scene_meta.json").read_text())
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
    mujoco.mj_forward(model, data)

    w, h = 640, 480
    renderer = mujoco.Renderer(model, height=h, width=w)
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[3] = 0

    cams = [("main_cam", "MAIN VIEW"), ("closeup_cam", "CLOSE-UP"), ("side_cam", "SIDE VIEW"), ("top_cam", "TOP VIEW")]
    tiles = []
    for cname, label in cams:
        renderer.update_scene(data, camera=cname, scene_option=opt)
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        draw.rectangle([8, 8, 175, 34], fill=(15, 22, 30))
        draw.text((16, 14), label, fill=(235, 242, 248))
        tiles.append(img)
    renderer.close()

    grid = Image.new("RGB", (w * 2, h * 2))
    grid.paste(tiles[0], (0, 0))
    grid.paste(tiles[1], (w, 0))
    grid.paste(tiles[2], (0, h))
    grid.paste(tiles[3], (w, h))
    out_png = args.scene_dir / "initial_grasp_4view.png"
    grid.save(out_png)
    print("Saved 4-view static audit:", out_png, flush=True)


if __name__ == "__main__":
    main()

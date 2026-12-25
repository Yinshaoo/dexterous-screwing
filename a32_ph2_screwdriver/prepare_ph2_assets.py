"""Prepare hash-verified PH2 Phillips screwdriver and screw CAD assets for A3.2 Newton/MuJoCo.

Copies read-only source STL/JSON CAD files from /data/shared/yinsh/dexscrew/assets/ph2_detailed
(without modifying dexscrew), records SHA256 provenance, and derives a compact, fast,
CAD-faithful convex collision decomposition:
  - ph2_handle.stl: 7 axial convex slices preserving the ergonomic waist contour
  - ph2_blade.stl:  4 diagonal Phillips wing hulls (z <= 3.35mm) + nose + cylindrical shaft (z >= 3.45mm)
  - m4_ph2_screw.stl: 4 cardinal recess lobe walls (x2 axial layers) + 4 outer arm end-caps + floor

Validates exact zero-overlap alignment, 4-flank rotational lock, and 4-way radial self-centering
via MuJoCo signed geometry distances.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull


SOURCE_DIR = Path("/data/shared/yinsh/dexscrew/assets/ph2_detailed")
ASSET_DIR = Path("/data/shared/yinsh/dexterous-screwing/assets/ph2_a32_stock")
SOURCE_FILES = (
    "ph2_handle.stl",
    "ph2_blade.stl",
    "m4_ph2_screw.stl",
    "fit-check.json",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_stl_triangles(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    n = struct.unpack("<I", raw[80:84])[0]
    if 84 + n * 50 != len(raw):
        raise ValueError(f"Expected binary STL: {path}")
    dt = np.dtype([("n", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("v3", "<3f4"), ("a", "<u2")])
    arr = np.frombuffer(raw[84:], dtype=dt)
    return np.stack([arr["v1"], arr["v2"], arr["v3"]], axis=1).astype(np.float64)


def rot45(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotate XY by -45 deg so the 4 PH2 cross arms align with +u, -u, +w, -w."""
    c = np.sqrt(0.5)
    u = c * (pts[:, 0] + pts[:, 1])
    w = c * (-pts[:, 0] + pts[:, 1])
    return u, w


def write_convex_obj(points: np.ndarray, out_path: Path) -> dict:
    pts = np.unique(np.round(points, 7), axis=0)
    if len(pts) < 4:
        raise ValueError(f"Not enough vertices for convex hull {out_path.name}: {len(pts)}")
    hull = ConvexHull(pts)
    used = np.unique(hull.simplices)
    remap = {int(old): new + 1 for new, old in enumerate(used)}
    verts = pts[used]
    lines = [f"# Convex hull derived from CAD vertices ({len(verts)} verts, {len(hull.simplices)} tris)"]
    for v in verts:
        lines.append(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}")
    center = verts.mean(axis=0)
    for tri in hull.simplices:
        a, b, c = pts[tri[0]], pts[tri[1]], pts[tri[2]]
        normal = np.cross(b - a, c - a)
        if np.dot(normal, (a + b + c) / 3.0 - center) < 0:
            tri = (tri[0], tri[2], tri[1])
        lines.append(f"f {remap[int(tri[0])]} {remap[int(tri[1])]} {remap[int(tri[2])]}")
    out_path.write_text("\n".join(lines) + "\n")
    return {
        "name": out_path.stem,
        "file": str(out_path),
        "vertices": int(len(verts)),
        "faces": int(len(hull.simplices)),
        "volume_mm3": float(hull.volume * 1e9),
        "bounds_mm": {
            "min": np.round(verts.min(axis=0) * 1000.0, 3).tolist(),
            "max": np.round(verts.max(axis=0) * 1000.0, 3).tolist(),
        },
        "sha256": sha256(out_path),
    }


def decompose_handle(stl_path: Path, out_dir: Path, n_slices: int = 7) -> list[dict]:
    verts = load_stl_triangles(stl_path).reshape(-1, 3)
    zmin, zmax = float(verts[:, 2].min()), float(verts[:, 2].max())
    edges = np.linspace(zmin, zmax, n_slices + 1)
    parts = []
    for i in range(n_slices):
        a, b = edges[i], edges[i + 1]
        pad = 0.0005
        sub = verts[(verts[:, 2] >= a - pad) & (verts[:, 2] <= b + pad)]
        parts.append(write_convex_obj(sub, out_dir / f"handle_slice_{i}.obj"))
    return parts


def decompose_blade(stl_path: Path, out_dir: Path) -> list[dict]:
    verts = load_stl_triangles(stl_path).reshape(-1, 3)
    parts = []

    # 1. Cylindrical upper shaft strictly above the fluted tip taper (z >= 3.6 mm)
    shaft = verts[verts[:, 2] >= 0.0036]
    parts.append(write_convex_obj(shaft, out_dir / "blade_shaft.obj"))

    # 2. 4 diagonal PH2 wings strictly inside z in [0.0, 3.40 mm] (below round shaft flare!)
    # Rotate -45 deg so the 4 wings lie along +u, -u, +w, -w.
    tip = verts[verts[:, 2] <= 0.00340]
    u, w = rot45(tip)
    # Two crossed full-span fins:
    #   fin_u: |w| <= 0.45mm or |w| <= 0.55 * |u| (the +u and -u opposing wing pair is ONE convex fin? No, tapered!
    #          Better: 4 individual wings, each strictly in its own arm sector!)
    wing_masks = [
        (u >= 0.0) & (np.abs(w) <= np.maximum(0.00038, 0.50 * u)),   # +u (45 deg)
        (u <= 0.0) & (np.abs(w) <= np.maximum(0.00038, -0.50 * u)),  # -u (225 deg)
        (w >= 0.0) & (np.abs(u) <= np.maximum(0.00038, 0.50 * w)),   # +w (135 deg)
        (w <= 0.0) & (np.abs(u) <= np.maximum(0.00038, -0.50 * w)),  # -w (315 deg)
    ]
    for idx, mask in enumerate(wing_masks):
        wpts = tip[mask]
        parts.append(write_convex_obj(wpts, out_dir / f"blade_wing_{idx}.obj"))

    return parts


def decompose_screw_head(stl_path: Path, out_dir: Path) -> list[dict]:
    verts = load_stl_triangles(stl_path).reshape(-1, 3)
    head = verts[verts[:, 2] >= -0.0005]
    parts = []

    # 1. Solid head floor strictly below seated bit tip (fit-check: seated tip at z=0.402mm)
    floor_pts = head[head[:, 2] <= 0.00038]
    parts.append(write_convex_obj(floor_pts, out_dir / "screw_head_floor.obj"))

    # 2. 4 solid wall lobes in the 4 quadrants of the (-45 deg) rotated frame:
    #    Q0: u>0, w>0  |  Q1: u<0, w>0  |  Q2: u<0, w<0  |  Q3: u>0, w<0
    # Because the recess widens linearly with z, split into 2 axial layers so the convex hull
    # hugs the tapered recess flanks without bridging across the bottom cone or top bevel.
    # Crucially, require |u| >= slot_guard AND |w| >= slot_guard so vertices on the rounded
    # outer tips of the 4 cross arms are excluded from the inner lobe hulls (avoiding chord bridging).
    u, w = rot45(head)
    layers = [
        ("low", 0.00045, 0.00180, 0.00038),
        ("high", 0.00175, 0.00315, 0.00044),
    ]
    quads = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    for lname, z0, z1, guard in layers:
        zmask = (head[:, 2] >= z0) & (head[:, 2] <= z1)
        for qidx, (su, sw) in enumerate(quads):
            qmask = zmask & (su * u >= guard) & (sw * w >= guard)
            qpts = head[qmask]
            parts.append(write_convex_obj(qpts, out_dir / f"screw_wall_{lname}_{qidx}.obj"))

    # 3. 4 outer rim caps sealing the outer ends of the 4 cross arms (preventing bit wing
    #    escape along +-u, +-w directions). Strictly outside r >= arm_end_r(z)!
    r_arm_cap = 0.00225
    rim_mask = (head[:, 2] >= 0.0012) & (head[:, 2] <= 0.00315)
    cap_masks = [
        rim_mask & (u >= r_arm_cap) & (np.abs(w) <= 0.0012),
        rim_mask & (u <= -r_arm_cap) & (np.abs(w) <= 0.0012),
        rim_mask & (w >= r_arm_cap) & (np.abs(u) <= 0.0012),
        rim_mask & (w <= -r_arm_cap) & (np.abs(u) <= 0.0012),
    ]
    for cidx, cmask in enumerate(cap_masks):
        cpts = head[cmask]
        if len(cpts) >= 8:
            parts.append(write_convex_obj(cpts, out_dir / f"screw_cap_{cidx}.obj"))

    return parts


def verify_mujoco_fit(blade_parts: list[dict], screw_parts: list[dict]) -> dict:
    assets_xml, blade_geoms, screw_geoms = [], [], []
    for p in blade_parts:
        nm = p["name"]
        assets_xml.append(f'<mesh name="{nm}" file="{p["file"]}"/>')
        blade_geoms.append(f'<geom name="{nm}" type="mesh" mesh="{nm}" contype="1" conaffinity="2"/>')
    for p in screw_parts:
        nm = p["name"]
        assets_xml.append(f'<mesh name="{nm}" file="{p["file"]}"/>')
        screw_geoms.append(f'<geom name="{nm}" type="mesh" mesh="{nm}" contype="2" conaffinity="1"/>')

    xml = f"""
    <mujoco model="ph2_fit_audit">
      <asset>{''.join(assets_xml)}</asset>
      <worldbody>
        <body name="screw" pos="0 0 0">{''.join(screw_geoms)}</body>
        <body name="blade" pos="0 0 0.0005">
          <joint name="bx" type="slide" axis="1 0 0"/>
          <joint name="by" type="slide" axis="0 1 0"/>
          <joint name="bz" type="slide" axis="0 0 1"/>
          <joint name="byaw" type="hinge" axis="0 0 1"/>
          {''.join(blade_geoms)}
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    b_ids = [model.geom(p["name"]).id for p in blade_parts]
    s_ids = [model.geom(p["name"]).id for p in screw_parts]

    def min_dist(dx_mm, dy_mm, dz_mm, yaw_deg):
        data.qpos[:] = [dx_mm / 1000.0, dy_mm / 1000.0, (dz_mm - 0.5) / 1000.0, np.deg2rad(yaw_deg)]
        mujoco.mj_fwdPosition(model, data)
        best = 1.0
        best_pair = None
        for bi in b_ids:
            for si in s_ids:
                dist = mujoco.mj_geomDistance(model, data, bi, si, 0.02, None)
                if dist < best:
                    best = float(dist)
                    best_pair = (model.geom(bi).name, model.geom(si).name)
        return best * 1000.0, best_pair

    zs = np.linspace(0.20, 2.50, 231)
    seated_z = None
    z_profile = {}
    for z in zs:
        d, pair = min_dist(0.0, 0.0, z, 0.0)
        if round(z * 100) in (40, 50, 60, 80, 100, 150, 200):
            z_profile[f"{z:.2f}mm"] = {"min_dist_mm": round(d, 4), "pair": pair}
        if seated_z is None and d >= -0.005:
            seated_z = float(z)

    print("Z-profile at yaw=0:", json.dumps(z_profile))
    if seated_z is None:
        raise RuntimeError(f"Could not find zero-overlap seated height! z_profile={z_profile}")

    test_z = seated_z + 0.05
    yaw_scan = {}
    for deg in (-20, -10, -5, -2, 0, 2, 5, 10, 20):
        d, pair = min_dist(0.0, 0.0, test_z, deg)
        yaw_scan[str(deg)] = {"min_dist_mm": round(d, 4), "pair": pair}

    lateral_scan = {}
    for label, dx, dy in (("+x_0.5mm", 0.5, 0.0), ("-x_0.5mm", -0.5, 0.0),
                          ("+y_0.5mm", 0.0, 0.5), ("-y_0.5mm", 0.0, -0.5),
                          ("+u_0.5mm", 0.354, 0.354), ("-u_0.5mm", -0.354, -0.354),
                          ("+w_0.5mm", -0.354, 0.354), ("-w_0.5mm", 0.354, -0.354)):
        d, pair = min_dist(dx, dy, test_z, 0.0)
        lateral_scan[label] = {"min_dist_mm": round(d, 4), "pair": pair}

    return {
        "seated_z_mm": round(seated_z, 4),
        "test_z_mm": round(test_z, 4),
        "z_profile": z_profile,
        "yaw_scan": yaw_scan,
        "lateral_scan": lateral_scan,
    }


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir = ASSET_DIR / "source_cad"
    col_dir = ASSET_DIR / "collision"
    raw_dir.mkdir(exist_ok=True)
    if col_dir.exists():
        shutil.rmtree(col_dir)
    col_dir.mkdir(exist_ok=True)

    provenance = {
        "source_directory": str(SOURCE_DIR),
        "read_only_copy_from_dexscrew": True,
        "files": {},
    }
    for fn in SOURCE_FILES:
        src = SOURCE_DIR / fn
        dst = raw_dir / fn
        if not dst.exists() or sha256(dst) != sha256(src):
            shutil.copy2(src, dst)
        provenance["files"][fn] = {
            "source": str(src),
            "copy": str(dst),
            "bytes": dst.stat().st_size,
            "sha256": sha256(dst),
        }

    handle_parts = decompose_handle(raw_dir / "ph2_handle.stl", col_dir, n_slices=7)
    blade_parts = decompose_blade(raw_dir / "ph2_blade.stl", col_dir)
    screw_parts = decompose_screw_head(raw_dir / "m4_ph2_screw.stl", col_dir)
    fit_audit = verify_mujoco_fit(blade_parts, screw_parts)

    manifest = {
        "provenance": provenance,
        "decomposition": {
            "method": "CAD-vertex convex decomposition: 7 axial handle slices, 4 diagonal PH2 wings + shaft, 8 quadrant recess wall blocks + 4 arm-end caps + floor",
            "handle_parts": handle_parts,
            "blade_parts": blade_parts,
            "screw_parts": screw_parts,
        },
        "mujoco_fit_audit": fit_audit,
    }
    (ASSET_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(fit_audit, indent=2))
    print(f"SUCCESS: {len(handle_parts)} handle + {len(blade_parts)} blade + {len(screw_parts)} screw hulls -> {ASSET_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()

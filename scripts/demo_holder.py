"""Build a holder block (pocket or shapes mode), write an STL and show it in a 3D viewer.

Usage:
    python scripts/demo_holder.py pocket tests/data/outlines/20261110_130222.json
    python scripts/demo_holder.py pocket outline.json --rect 107 80 90 70 --rotation 90 --depth 8 --recess
    python scripts/demo_holder.py pocket outline.json --circle 107 80 45
    python scripts/demo_holder.py shapes tests/data/shapes_scissors.json --peg-length 15
    ... --out holder.stl --save view.png   # no window

Outline JSON comes from `demo_segment.py --json` (or tests/data/outlines/); coordinates are photo mm.
Without --rect/--circle, a 70 mm tall rectangle over the top of the tool is used.
"""

import argparse
import json
import time
from pathlib import Path

import build123d as bd
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from flogboard.cad.holder import (
    CircleSelection,
    CircleShape,
    PocketParams,
    RectSelection,
    RectShape,
    ShapesParams,
    build_pocket_holder,
    build_shapes_holder,
    overhang_report,
)
from flogboard.cad.mesh import is_watertight, to_mesh
from flogboard.vision.contour import Silhouette


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["pocket", "shapes"])
    ap.add_argument("input", type=Path, help="outline JSON (pocket) or shapes JSON (shapes)")
    ap.add_argument("--rect", nargs=4, type=float, metavar=("CX", "CY", "W", "H"))
    ap.add_argument("--circle", nargs=3, type=float, metavar=("CX", "CY", "R"))
    ap.add_argument("--rotation", type=float, default=None, help="pegboard-up direction, degrees clockwise")
    ap.add_argument("--depth", type=float, default=10.0, help="pocket depth (pocket mode)")
    ap.add_argument("--floor", type=float, default=2.0)
    ap.add_argument("--clearance", type=float, default=0.5)
    ap.add_argument("--recess", action="store_true")
    ap.add_argument("--drop", type=float, default=3.0, help="recess drop d")
    ap.add_argument("--peg-length", type=float, default=15.0, help="peg length (shapes mode)")
    ap.add_argument("--out", type=Path, default=Path("holder.stl"))
    ap.add_argument("--save", help="write the 3D view to this image instead of opening a window")
    args = ap.parse_args()

    data = json.loads(args.input.read_text())
    t = time.perf_counter()
    if args.mode == "pocket":
        sil = Silhouette.from_dict(data)
        rot = args.rotation or 0.0
        if args.circle:
            sel = CircleSelection(*args.circle, rotation_deg=rot)
        elif args.rect:
            sel = RectSelection(*args.rect, rotation_deg=rot)
        else:
            x0, y0, x1, _ = sil.polygon.bounds
            sel = RectSelection((x0 + x1) / 2, y0 + 35, min(x1 - x0 + 16, 110), 70, rotation_deg=rot)
        params = PocketParams(
            depth=args.depth, floor=args.floor, clearance=args.clearance, recess=args.recess, recess_drop=args.drop
        )
        holder = build_pocket_holder(sil.polygon, sel, params)
    else:
        shapes = [CircleShape(**s) if s["kind"] == "circle" else RectShape(**s) for s in data["shapes"]]
        rot = args.rotation if args.rotation is not None else data.get("rotation_deg", 0.0)
        holder = build_shapes_holder(
            shapes, ShapesParams(peg_length=args.peg_length, plate=args.floor, rotation_deg=rot)
        )
    dt = time.perf_counter() - t

    bd.export_stl(holder.solid, str(args.out), tolerance=0.02, angular_tolerance=0.1)
    verts, faces = to_mesh(holder.solid)
    bb = holder.solid.bounding_box()
    print(f"{holder.info} built in {dt:.2f}s")
    print(f"size {bb.size.X:.1f} x {bb.size.Y:.1f} x {bb.size.Z:.1f} mm, volume {holder.solid.volume / 1000:.1f} cm³")
    print(
        f"valid {holder.solid.is_valid}, watertight {is_watertight(faces)}, overhangs {overhang_report(holder.solid)}"
    )
    print("wrote", args.out)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")
    tri = verts[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    light = np.array([-0.4, -0.6, 0.7]) / np.linalg.norm([-0.4, -0.6, 0.7])
    shade = 0.35 + 0.65 * np.clip(normals @ light, 0, 1)
    colors = np.outer(shade, [1.0, 0.55, 0.15])
    ax.add_collection3d(Poly3DCollection(tri, facecolors=colors, edgecolor="none"))
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.view_init(elev=55, azim=-60)
    ax.set_title(f"{args.mode} holder (print orientation, mm)")
    if args.save:
        fig.savefig(args.save, dpi=120)
        print("saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()

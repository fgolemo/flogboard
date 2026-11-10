"""Offset and simplify a silhouette, then export it as SVG (true mm) and black-and-white PNG.

Input is either a photo (runs paper detection + segmentation) or a silhouette JSON written by
`demo_segment.py --json`.

Usage:
    python scripts/demo_contour.py tests/data/20261110_130222.jpg --offset 1.0
    python scripts/demo_contour.py silhouette.json --offset -0.5 --tolerance 0.3 --out /tmp/flog
    python scripts/demo_contour.py photo.jpg --offset 1 --save plot.png   # no window
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from flogboard.vision.contour import DEFAULT_SIMPLIFY_MM, Silhouette, trace_mask
from flogboard.vision.edit import derive, rings
from flogboard.vision.export2d import to_png, to_svg


def load_silhouette(path: Path) -> Silhouette:
    if path.suffix.lower() == ".json":
        return Silhouette.from_dict(json.loads(path.read_text()))
    from flogboard.vision.imageio import load_image
    from flogboard.vision.paper import detect_paper, rectify
    from flogboard.vision.segment import Segmenter

    img = load_image(path)
    rect = rectify(img, detect_paper(img).corners)
    return trace_mask(Segmenter().segment(rect.image).mask(), rect.px_per_mm)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="photo or silhouette JSON")
    ap.add_argument("--offset", type=float, default=1.0, help="mm, > 0 enlarges, < 0 shrinks")
    ap.add_argument("--tolerance", type=float, default=DEFAULT_SIMPLIFY_MM, help="simplification tolerance, mm")
    ap.add_argument("--out", type=Path, default=Path("."), help="output directory for SVG and PNG")
    ap.add_argument("--save", help="write the plot to this file instead of opening a window")
    args = ap.parse_args()

    original = load_silhouette(args.input)
    edited = derive(original, args.offset, args.tolerance)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem
    svg_path, png_path = args.out / f"{stem}.svg", args.out / f"{stem}.png"
    svg_path.write_text(to_svg(edited))
    png_path.write_bytes(to_png(edited))

    x0, y0, x1, y1 = edited.polygon.bounds
    print(f"original: {original.n_points} points, {original.area_mm2:.0f} mm²")
    print(
        f"offset {args.offset:+g} mm, tolerance {args.tolerance:g} mm: {edited.n_points} points, "
        f"{edited.area_mm2:.0f} mm², {x1 - x0:.1f} x {y1 - y0:.1f} mm"
    )
    print(f"wrote {svg_path} and {png_path}")

    fig, ax = plt.subplots(figsize=(8, 10))
    for i, xy in enumerate(rings(original)):
        xy = np.vstack([xy, xy[:1]])
        ax.plot(xy[:, 0], xy[:, 1], "-", color="gray", lw=1, label="original" if i == 0 else None)
    for i, xy in enumerate(rings(edited)):
        xy = np.vstack([xy, xy[:1]])
        ax.plot(xy[:, 0], xy[:, 1], ".-", color="tab:red", lw=1, ms=4, label="edited" if i == 0 else None)
    ax.set_title(f"offset {args.offset:+g} mm, tolerance {args.tolerance:g} mm ({edited.n_points} points)")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("mm")
    ax.legend()
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=120)
        print("saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()

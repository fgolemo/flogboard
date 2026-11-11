"""Photo in, print files out, no UI: paper -> segmentation -> outline -> holder -> rails + hooks -> 3MF / STL zip.

Without --rect/--circle, a 70 mm tall rectangle over the top of the tool is used (like the demo_holder default).

Usage:
    python scripts/demo_pipeline.py tests/data/20261110_130222.jpg --out data/pipeline
    python scripts/demo_pipeline.py photo.jpg --circle 107 80 45 --depth 10 --recess --no-hooks
"""

import argparse
import time
from pathlib import Path

from flogboard.cad.assemble import assemble
from flogboard.cad.export import arrange, print_parts, write_3mf, write_preview, write_stl_zip
from flogboard.cad.holder import CircleSelection, PocketParams, RectSelection, build_pocket_holder
from flogboard.vision.contour import trace_mask
from flogboard.vision.edit import derive
from flogboard.vision.imageio import load_image
from flogboard.vision.paper import detect_paper, rectify
from flogboard.vision.segment import Segmenter


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/pipeline"))
    ap.add_argument("--rect", nargs=4, type=float, metavar=("CX", "CY", "W", "H"))
    ap.add_argument("--circle", nargs=3, type=float, metavar=("CX", "CY", "R"))
    ap.add_argument("--rotation", type=float, default=0.0)
    ap.add_argument("--offset", type=float, default=0.0, help="grow/shrink the outline, mm")
    ap.add_argument("--depth", type=float, default=10.0)
    ap.add_argument("--recess", action="store_true")
    ap.add_argument("--no-hooks", action="store_true", help="holder only (you already have hooks)")
    args = ap.parse_args()

    t = time.perf_counter()
    img = load_image(args.image)
    rect = rectify(img, detect_paper(img).corners)
    seg = Segmenter().segment(rect.image)
    sil = derive(trace_mask(seg.mask(), rect.px_per_mm), args.offset)
    print(f"traced: {sil.n_points} points, {sil.area_mm2:.0f} mm² ({time.perf_counter() - t:.1f}s)")

    if args.circle:
        sel = CircleSelection(*args.circle, rotation_deg=args.rotation)
    elif args.rect:
        sel = RectSelection(*args.rect, rotation_deg=args.rotation)
    else:
        x0, y0, x1, _ = sil.polygon.bounds
        sel = RectSelection((x0 + x1) / 2, y0 + 35, min(x1 - x0 + 16, 110), 70, rotation_deg=args.rotation)
    t = time.perf_counter()
    asm = assemble(build_pocket_holder(sil.polygon, sel, PocketParams(depth=args.depth, recess=args.recess)))
    parts = arrange(print_parts(asm, include_hooks=not args.no_hooks))
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    for path in (
        write_3mf(args.out / f"{stem}.3mf", parts),
        write_stl_zip(args.out / f"{stem}.zip", parts),
        write_preview(args.out / f"{stem}.glb", asm),
    ):
        print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
    bb = asm.holder.bounding_box()
    print(
        f"holder {bb.size.X:.0f} x {bb.size.Y:.0f} x {bb.size.Z:.1f} mm, {asm.hook_count} hook(s), "
        f"CAD {time.perf_counter() - t:.1f}s"
    )


if __name__ == "__main__":
    main()

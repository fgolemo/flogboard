"""Photo -> paper rectification -> segmentation -> silhouette polygon (mm).

Shows the alpha mask and the simplified contour over the rectified sheet, and prints timing and peak memory.

Usage:
    python scripts/demo_segment.py tests/data/20261110_130222.jpg
    python scripts/demo_segment.py photo.jpg --model isnet-general-use --no-refine
    python scripts/demo_segment.py photo.jpg --save out.png --json silhouette.json
"""

import argparse
import json
import resource
import sys
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

from flogboard.vision.contour import mask_to_silhouette
from flogboard.vision.imageio import load_image
from flogboard.vision.paper import detect_paper, rectify
from flogboard.vision.segment import DEFAULT_THRESHOLD, Segmenter


def peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**30 if sys.platform == "darwin" else rss / 2**20  # bytes on macOS, KiB on Linux


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--model", help="rembg model name (default from FLOGBOARD_MODEL)")
    ap.add_argument("--device", help="auto, cpu, coreml or cuda (default from FLOGBOARD_DEVICE)")
    ap.add_argument("--no-refine", action="store_true", help="skip the second, cropped pass")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--save", help="write the figure to this file instead of opening a window")
    ap.add_argument("--json", help="write the silhouette polygon (mm) to this JSON file")
    args = ap.parse_args()

    t0 = time.perf_counter()
    img = load_image(args.image)
    rect = rectify(img, detect_paper(img).corners)
    t_paper = time.perf_counter() - t0

    seg = Segmenter(args.model, args.device)
    result = seg.segment(rect.image, refine=not args.no_refine)
    t = time.perf_counter()
    sil = mask_to_silhouette(result.mask(args.threshold), rect.px_per_mm)
    t_contour = time.perf_counter() - t

    print(f"model {seg.model_name} on {seg.active_providers[0]}")
    print(f"paper {t_paper:.2f}s, " + ", ".join(f"{k} {v:.2f}s" for k, v in result.timings.items()))
    print(f"contour {t_contour * 1000:.0f} ms, peak RSS {peak_rss_gb():.2f} GB")
    x0, y0, x1, y1 = sil.polygon.bounds
    print(
        f"silhouette: {sil.n_points} points, {len(sil.polygon.interiors)} holes, "
        f"{x1 - x0:.1f} x {y1 - y0:.1f} mm, area {sil.area_mm2:.0f} mm², touches edge: {sil.touches_edge}"
    )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(sil.to_dict(), f, indent=1)
        print("wrote", args.json)

    w_mm, h_mm = sil.sheet_mm
    extent = (0, w_mm, h_mm, 0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 9))
    axes[0].imshow(result.alpha, cmap="gray", extent=extent)
    axes[0].set_title(f"alpha ({seg.model_name})")
    axes[1].imshow(cv2.cvtColor(rect.image, cv2.COLOR_BGR2RGB), extent=extent)
    rings = [sil.polygon.exterior, *sil.polygon.interiors]
    for ring in rings:
        xy = np.asarray(ring.coords)
        axes[1].plot(xy[:, 0], xy[:, 1], "-", color="lime", lw=1.2)
        axes[1].plot(xy[:, 0], xy[:, 1], ".", color="red", ms=3)
    axes[1].set_title(f"silhouette: {sil.n_points} points (mm)")
    pad = 15
    for ax in axes:
        ax.set_xlim(max(0, x0 - pad), min(w_mm, x1 + pad))
        ax.set_ylim(min(h_mm, y1 + pad), max(0, y0 - pad))
        ax.set_aspect("equal")
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=120)
        print("saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()

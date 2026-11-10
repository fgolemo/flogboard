"""Photo -> paper rectification -> segmentation -> silhouette polygon (mm).

Shows the alpha mask and the simplified contour over the rectified sheet, and prints timing and peak memory.
A slider sets the simplification tolerance live: it only re-simplifies the traced outline, the model is not re-run.

Usage:
    python scripts/demo_segment.py tests/data/20261110_130222.jpg
    python scripts/demo_segment.py photo.jpg --model isnet-general-use --no-refine
    python scripts/demo_segment.py photo.jpg --tolerance 0.3 --save out.png --json silhouette.json
"""

import argparse
import json
import resource
import sys
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

from flogboard.vision.contour import DEFAULT_SIMPLIFY_MM, SIMPLIFY_RANGE_MM, Silhouette, simplify, trace_mask
from flogboard.vision.imageio import load_image
from flogboard.vision.paper import detect_paper, rectify
from flogboard.vision.segment import DEFAULT_THRESHOLD, Segmenter


def peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**30 if sys.platform == "darwin" else rss / 2**20  # bytes on macOS, KiB on Linux


def rings_xy(sil: Silhouette) -> list[np.ndarray]:
    return [np.asarray(r.coords) for r in (sil.polygon.exterior, *sil.polygon.interiors)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--model", help="rembg model name (default from FLOGBOARD_MODEL)")
    ap.add_argument("--device", help="auto, cpu, coreml or cuda (default from FLOGBOARD_DEVICE)")
    ap.add_argument("--no-refine", action="store_true", help="skip the second, cropped pass")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--tolerance", type=float, default=DEFAULT_SIMPLIFY_MM, help="simplification tolerance, mm")
    ap.add_argument("--save", help="write the figure to this file instead of opening a window")
    ap.add_argument("--json", help="write the simplified silhouette polygon (mm) to this JSON file")
    args = ap.parse_args()

    t0 = time.perf_counter()
    img = load_image(args.image)
    rect = rectify(img, detect_paper(img).corners)
    t_paper = time.perf_counter() - t0

    seg = Segmenter(args.model, args.device)
    result = seg.segment(rect.image, refine=not args.no_refine)
    t = time.perf_counter()
    dense = trace_mask(result.mask(args.threshold), rect.px_per_mm)
    t_trace = time.perf_counter() - t
    t = time.perf_counter()
    sil = simplify(dense, args.tolerance)
    t_simplify = time.perf_counter() - t

    print(f"model {seg.model_name} on {seg.active_providers[0]}")
    print(f"paper {t_paper:.2f}s, " + ", ".join(f"{k} {v:.2f}s" for k, v in result.timings.items()))
    print(f"trace {t_trace * 1000:.0f} ms, simplify {t_simplify * 1000:.1f} ms, peak RSS {peak_rss_gb():.2f} GB")
    x0, y0, x1, y1 = sil.polygon.bounds
    print(
        f"silhouette: {dense.n_points} traced -> {sil.n_points} points at {args.tolerance} mm, "
        f"{len(sil.polygon.interiors)} holes, {x1 - x0:.1f} x {y1 - y0:.1f} mm, area {sil.area_mm2:.0f} mm², "
        f"touches edge: {sil.touches_edge}"
    )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(sil.to_dict(), f, indent=1)
        print("wrote", args.json)

    w_mm, h_mm = sil.sheet_mm
    extent = (0, w_mm, h_mm, 0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 9))
    fig.subplots_adjust(bottom=0.12)
    axes[0].imshow(result.alpha, cmap="gray", extent=extent)
    axes[0].set_title(f"alpha ({seg.model_name})")
    axes[1].imshow(cv2.cvtColor(rect.image, cv2.COLOR_BGR2RGB), extent=extent)
    artists: list = []

    def draw(s: Silhouette) -> None:
        for a in artists:
            a.remove()
        artists.clear()
        for xy in rings_xy(s):
            xy = np.vstack([xy, xy[:1]])
            artists.extend(axes[1].plot(xy[:, 0], xy[:, 1], "-", color="lime", lw=1.2))
            artists.extend(axes[1].plot(xy[:, 0], xy[:, 1], ".", color="red", ms=4))
        axes[1].set_title(f"{s.n_points} points (traced {dense.n_points}), area {s.area_mm2:.0f} mm²")

    draw(sil)
    pad = 15
    for ax in axes:
        ax.set_xlim(max(0, x0 - pad), min(w_mm, x1 + pad))
        ax.set_ylim(min(h_mm, y1 + pad), max(0, y0 - pad))
        ax.set_aspect("equal")

    slider = Slider(
        fig.add_axes((0.25, 0.03, 0.5, 0.03)),
        "tolerance (mm)",
        *SIMPLIFY_RANGE_MM,
        valinit=args.tolerance,
        valstep=0.05,
    )

    def on_change(value: float) -> None:
        draw(simplify(dense, value))
        fig.canvas.draw_idle()

    slider.on_changed(on_change)
    if args.save:
        fig.savefig(args.save, dpi=120)
        print("saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()

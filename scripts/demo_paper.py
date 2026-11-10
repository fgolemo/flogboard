"""Detect the letter sheet in a photo and show the detected quad and the rectified image.

Usage:
    python scripts/demo_paper.py tests/data/20261110_130343.jpg
    python scripts/demo_paper.py photo.jpg --corners 395,1010 2387,987 2380,3485 471,3522
    python scripts/demo_paper.py photo.jpg --save out.png   # no window, write the figure instead
"""

import argparse
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

from flogboard.vision.imageio import load_image
from flogboard.vision.paper import detect_paper, rectify


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--corners", nargs=4, metavar="X,Y", help="user-supplied corners (any order), skips detection")
    ap.add_argument("--px-per-mm", type=float, default=10.0)
    ap.add_argument("--save", help="write the figure to this file instead of opening a window")
    args = ap.parse_args()

    img = load_image(args.image)
    if args.corners:
        corners = np.array([[float(v) for v in c.split(",")] for c in args.corners])
        title = "user corners"
    else:
        t = time.perf_counter()
        det = detect_paper(img)
        corners = det.corners
        title = f"detected: conf={det.confidence:.3f}, {det.orientation}, {(time.perf_counter() - t) * 1000:.0f} ms"
    rect = rectify(img, corners, px_per_mm=args.px_per_mm)
    print(title)
    print("corners (TL, TR, BR, BL):", np.round(rect.corners, 1).tolist())
    print(f"rectified: {rect.image.shape[1]}x{rect.image.shape[0]} px = {rect.size_mm[0]} x {rect.size_mm[1]} mm")

    vis = img.copy()
    thickness = max(3, img.shape[1] // 400)
    cv2.polylines(vis, [rect.corners.astype(np.int32).reshape(-1, 1, 2)], True, (0, 0, 255), thickness)
    for label, (x, y) in zip(("TL", "TR", "BR", "BL"), rect.corners, strict=True):
        cv2.circle(vis, (int(x), int(y)), thickness * 3, (0, 255, 255), -1)
        cv2.putText(vis, label, (int(x) + 20, int(y) - 20), 0, thickness / 3, (0, 255, 255), thickness)

    fig, axes = plt.subplots(1, 2, figsize=(14, 9))
    axes[0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    axes[0].set_title(title)
    w_mm, h_mm = rect.size_mm
    axes[1].imshow(cv2.cvtColor(rect.image, cv2.COLOR_BGR2RGB), extent=(0, w_mm, h_mm, 0))
    axes[1].set_title("rectified (axes in mm)")
    for ax in axes:
        ax.set_aspect("equal")
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=120)
        print("saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()

"""Pegboard hook + rail test coupon.

Writes, into --out:
  hook.stl              one hook (default joint config), lying on its side as printed
  coupon_block.stl      small block with three rails: fit 0.15 / 0.25 / 0.35 mm (1 / 2 / 3 dimples on the front)
  coupon_hook_1..3.stl  hooks with peg clearance 0.15 / 0.25 / 0.35 mm (1 / 2 / 3 dimples on the spine)
  coupon_plate.stl      everything above arranged on one plate (use "split to objects" in the slicer)
  mounting.png          side view: how the hook goes into the board (rotation about the arc centre C)

Usage:
    python scripts/demo_hooks.py --out /tmp/flog_coupon
    python scripts/demo_hooks.py --out /tmp/flog_coupon --board 6.35 --show
"""

import argparse
from pathlib import Path

import build123d as bd
import matplotlib.pyplot as plt
import numpy as np
from shapely import affinity
from shapely.geometry import box

from flogboard.cad.hooks import (
    JointConfig,
    PegboardConfig,
    board_profile,
    coupon,
    geometry,
    hook_profile,
    hook_solid,
    pull_out_blocked,
    removal_check,
)


def plot_mounting(pb: PegboardConfig, jc: JointConfig, path: Path, show: bool) -> None:
    g = geometry(pb, jc)
    prof = hook_profile(pb, jc)
    z0, y0, z1, y1 = prof.bounds
    board = board_profile(pb, jc).intersection(box(z0 - 12, y0 - 12, z1 + 35, y1 + 12))
    out_at = removal_check(pb, jc)["out_at_deg"] or 60
    fig, ax = plt.subplots(figsize=(8, 9))
    for geom in getattr(board, "geoms", [board]):
        ax.fill(*geom.exterior.xy, color="0.8", lw=0)
    for a, alpha in zip(np.linspace(out_at + 5, 0, 5), (0.15, 0.25, 0.35, 0.5, 1.0), strict=True):
        p = affinity.rotate(prof, a, origin=g.centre)
        ax.fill(*p.exterior.xy, color="tab:orange", alpha=alpha, lw=0.6, ec="k")
        for ring in p.interiors:
            ax.fill(*ring.xy, color="white")
    ax.plot(*g.centre, "k+", ms=12)
    ax.annotate("C (rotate about this point)", g.centre, xytext=(g.centre[0] + 3, g.centre[1] + 3))
    ax.set_title(
        "Mounting: tilt the hook (bottom out), thread the upper arc into the upper hole,\n"
        f"rotate down about C until the lower arc enters its hole (~{out_at:.0f}°). Side view, z = out of the board.",
        fontsize=9,
    )
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    if show:
        plt.show()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("coupon"))
    ap.add_argument("--hole", type=float, default=6.35, help="pegboard hole diameter, mm")
    ap.add_argument("--board", type=float, default=4.76, help="pegboard thickness, mm")
    ap.add_argument("--show", action="store_true", help="open the mounting diagram in a window")
    args = ap.parse_args()

    pb, jc = PegboardConfig(hole_d=args.hole, board_t=args.board), JointConfig()
    args.out.mkdir(parents=True, exist_ok=True)
    g = geometry(pb, jc)
    print(f"hook: width {g.width:.2f} mm, peg band {g.band:.2f} mm in an effective slot of {g.slot:.2f} mm")
    print(f"removal: {removal_check(pb, jc)}, straight pull-out blocked: {pull_out_blocked(pb, jc)}")

    def stl(shape, name: str) -> None:
        bd.export_stl(shape, str(args.out / name), tolerance=0.01, angular_tolerance=0.1)

    stl(hook_solid(pb, jc), "hook.stl")
    block, hooks = coupon(pb=pb, jc=jc)
    stl(block, "coupon_block.stl")
    parts = [block]
    bb = block.bounding_box()
    y = bb.max.Y + 8
    for i, h in enumerate(hooks, 1):
        stl(h, f"coupon_hook_{i}.stl")
        hb = h.bounding_box()
        placed = h.translate((bb.min.X + (i - 1) * (hb.size.X + 6) - hb.min.X, y - hb.min.Y, -hb.min.Z))
        parts.append(placed)
    stl(bd.Compound(parts), "coupon_plate.stl")
    plot_mounting(pb, jc, args.out / "mounting.png", args.show)
    for f in sorted(args.out.iterdir()):
        print(f"wrote {f} ({f.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()

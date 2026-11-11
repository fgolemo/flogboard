"""Pegboard double hook and the matching slot rail on the holder's back.

Mount frame as in `holder.py`: x right, y up, z out of the board; the board's front face is z = 0 and the upper of
the two pegboard holes a hook uses is at y = 0 (the lower one at y = -pitch).

Hook
----
A side profile in the y-z plane, extruded by the hook width along x and printed lying on that profile, so the
layer lines run along the pegs (the strong direction).

Both pegs are arcs around one common centre C, which sits directly above the holes in the middle of the board and
above every other part of the hook. Consequences:

- Mounting/removal is a single rotation about C: each arc slides along itself through its hole, so the pegs never
  need more room than at rest. Everything else on the hook lies below C and swings *away* from the board.
  To mount: tilt the hook (bottom out), thread the upper arc into the upper hole, rotate down until the lower arc
  enters its hole.
- The upper arc rises behind the board, so the hook cannot be pulled straight out.
- Removal rotates the hook's front upwards, so gravity and the holder's weight (which tip the top outwards about
  the lower peg) both work against it.

A square peg in a round hole has full height only near its centre line: at the peg's side faces (x = ±w/2) the
hole is only 2·sqrt(r² - (w/2)²) tall. The arc bands are sized to that "effective slot" minus `peg_clearance`.

        tab ┌──┐         C (arc centre, above everything)
            │  │
    lip gap │  │
         ┌──┘  │  <- spine top
  ╭──────┤spine│  upper arc through the board (y = 0)
  ╰──────┤     │
         │     │
  ╭──────┤     │  lower arc (y = -pitch)
  ╰──────┤     │
         └─────┘
   board   z = 0

Rail (in the holder)
--------------------
A channel open at the bottom slides down over spine and tab; above the spine the channel narrows to the tab, and
the holder material behind the tab (the *lip*) drops into the gap between tab and board. Gravity seats the holder
on the tab; pulling the holder away from the board presses the lip against the tab, so it only comes off by lifting
it ~tab_len. The holder's back rests on the board; the channel is `standoff()` deep, so the holder block starts at
that height.

Every hook is identical for a pegboard + joint config, so `hook_solid` is cached.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import build123d as bd
import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from flogboard.cad.holder import faces_from_shapely


@dataclass(frozen=True)
class PegboardConfig:
    hole_d: float = 6.35  # 1/4"
    board_t: float = 4.76  # 3/16"
    pitch: float = 25.4  # 1"


@dataclass(frozen=True)
class JointConfig:
    width: float = 4.2  # hook width (x)
    # Between peg and the effective slot, per side. Negative: the peg corners press into the hole. Coupon v2: -0.3
    # was good but wobbled in some holes, -0.4 snug with some friction (board holes measured ~6.63 mm).
    peg_clearance: float = -0.35
    arc_centre: float = 16.0  # height of the arc centre C above the upper hole
    arc_behind: float = 7.0  # upper arc reaches this far behind the board (centre line)
    lower_behind: float = 1.0  # lower arc reaches this far behind the board
    max_behind: float = 10.0  # hard limit for material behind the board (wall gap is 12 mm)
    fit: float = 0.0  # sideways (x) clearance per side between hook and rail channel; coupon v2: 0.0 grips right
    # Clearance in z: in front of the spine (channel depth) and between lip and tab. The lip is the holder's first
    # layers (printed on its back), so it needs more than the sides; coupon v2: 0.0 jammed, 0.03 went in but stiff.
    depth_fit: float = 0.08
    spine: float = 5.5  # spine thickness (z)
    tab: float = 3.0  # tab thickness (z); the lip behind it is spine - tab - depth_fit thick
    tab_len: float = 8.0  # tab height above the spine top (y)
    lip_gap: float = 1.2  # vertical gap between spine top and the lip's lower edge
    wall: float = 2.5  # rail side walls (x)
    roof: float = 2.0  # rail roof where the rail sticks out of the holder block
    rail_below: float = 12.0  # how far the rail's channel reaches below the lip
    spine_below: float = 2.0  # spine extends this far below the lower arc
    round_concave: float = 0.8  # fillet radius of inner corners in the profile
    round_convex: float = 0.5  # rounding of outer corners in the profile


DEFAULT_PB = PegboardConfig()
DEFAULT_JC = JointConfig()


@dataclass
class HookGeometry:
    """Derived dimensions (mm)."""

    width: float  # hook width (x)
    slot: float  # effective hole height at the hook's side faces
    band: float  # vertical extent of a peg inside the board (slot - 2 * peg_clearance)
    centre: tuple[float, float]  # arc centre C as (z, y)
    upper_radii: tuple[float, float]  # inner, outer
    lower_radii: tuple[float, float]
    spine_top: float
    tab_top: float
    lip_bottom: float
    standoff: float  # rail channel depth: the holder block starts at this z
    lip_thick: float


def geometry(pb: PegboardConfig = DEFAULT_PB, jc: JointConfig = DEFAULT_JC) -> HookGeometry:
    r = pb.hole_d / 2
    if jc.width >= pb.hole_d - 2 * jc.peg_clearance:
        raise ValueError("hook width does not fit the pegboard hole")
    slot = 2 * math.sqrt(r * r - (jc.width / 2) ** 2)
    band = slot - 2 * jc.peg_clearance
    zc, yc = -pb.board_t / 2, jc.arc_centre
    q = (pb.board_t / 2) ** 2

    def radii(y_hole: float) -> tuple[float, float]:
        # Band inside the board spans [yc - r_out, yc - sqrt(r_in² - q)]; centre it on the hole, height `band`.
        d = yc - y_hole
        return math.sqrt((d - band / 2) ** 2 + q), d + band / 2

    spine_top = band / 2 + 1.0
    tab_top = spine_top + jc.tab_len
    if yc < tab_top + 2:
        raise ValueError("the arc centre must lie above the hook (arc_centre too small)")
    r_out = radii(0.0)[1]
    z_back = -(pb.board_t + jc.arc_behind)
    deepest = -(zc + r_out * math.sin(math.asin((z_back - zc) / ((radii(0.0)[0] + r_out) / 2)))) - pb.board_t
    if deepest > jc.max_behind - jc.round_convex:
        raise ValueError(f"hook would reach {deepest:.1f} mm behind the board (limit {jc.max_behind} mm)")
    return HookGeometry(
        width=jc.width,
        slot=slot,
        band=band,
        centre=(zc, yc),
        upper_radii=radii(0.0),
        lower_radii=radii(-pb.pitch),
        spine_top=spine_top,
        tab_top=tab_top,
        lip_bottom=spine_top + jc.lip_gap,
        standoff=jc.spine + jc.depth_fit,
        lip_thick=jc.spine - jc.tab - jc.depth_fit,
    )


def standoff(jc: JointConfig = DEFAULT_JC) -> float:
    return jc.spine + jc.depth_fit


# ---------------------------------------------------------------------------
# Hook
# ---------------------------------------------------------------------------


def _arc_band(centre: tuple[float, float], r_in: float, r_out: float, z_back: float, z_front: float) -> Polygon:
    """Annular sector around `centre` (z, y), below it, between the centre-line z positions z_back and z_front."""
    zc, yc = centre
    rm = (r_in + r_out) / 2
    a0, a1 = math.asin((z_back - zc) / rm), math.asin((z_front - zc) / rm)
    angles = np.linspace(a0, a1, max(16, int(abs(a1 - a0) * rm / 0.3)))
    outer = [(zc + r_out * math.sin(a), yc - r_out * math.cos(a)) for a in angles]
    inner = [(zc + r_in * math.sin(a), yc - r_in * math.cos(a)) for a in angles[::-1]]
    return Polygon(outer + inner)


def peg_bands(pb: PegboardConfig = DEFAULT_PB, jc: JointConfig = DEFAULT_JC) -> Polygon:
    g = geometry(pb, jc)
    upper = _arc_band(g.centre, *g.upper_radii, -(pb.board_t + jc.arc_behind), jc.spine / 2)
    lower = _arc_band(g.centre, *g.lower_radii, -(pb.board_t + jc.lower_behind), jc.spine / 2)
    return unary_union([upper, lower])


def hook_profile(pb: PegboardConfig = DEFAULT_PB, jc: JointConfig = DEFAULT_JC) -> Polygon:
    """Side profile in (z, y) coordinates, mount frame."""
    g = geometry(pb, jc)
    t, p = pb.board_t, pb.pitch
    pegs = peg_bands(pb, jc)
    spine = box(0, -p - g.band / 2 - jc.spine_below, jc.spine, g.spine_top)
    tab = box(jc.spine - jc.tab, g.spine_top - 1.0, jc.spine, g.tab_top)  # overlaps the spine for a clean union
    prof = unary_union([spine, tab, pegs])
    if jc.round_concave > 0:
        prof = prof.buffer(jc.round_concave, join_style="round").buffer(-jc.round_concave, join_style="round")
    if jc.round_convex > 0:
        prof = prof.buffer(-jc.round_convex, join_style="round").buffer(jc.round_convex, join_style="round")
    # Inside the board the pegs are exactly the nominal bands (rounding must not make them thicker).
    slab = box(-t, -1000, 0, 1000)
    prof = unary_union([prof.difference(slab), pegs.intersection(slab)])
    # The lip gap must stay open after rounding.
    prof = prof.difference(box(0, g.lip_bottom - 0.2, jc.spine - jc.tab, g.tab_top + 1))
    return prof.buffer(0)


def board_profile(pb: PegboardConfig = DEFAULT_PB, jc: JointConfig = DEFAULT_JC, wall_gap: float = 12.0):
    """The pegboard as the hook sees it in its side profile: slab with effective-height slots, wall behind it."""
    g = geometry(pb, jc)
    slab = box(-pb.board_t, -200, 0, 200)
    slots = [box(-pb.board_t - 1, y - g.slot / 2, 1, y + g.slot / 2) for y in (0.0, -pb.pitch)]
    wall = box(-pb.board_t - wall_gap - 50, -200, -pb.board_t - wall_gap, 200)
    return unary_union([slab.difference(unary_union(slots)), wall])


def depth_behind(pb: PegboardConfig = DEFAULT_PB, jc: JointConfig = DEFAULT_JC) -> float:
    """How far the hook reaches behind the board's back face (mm), at rest and therefore also while mounting: the
    mounting rotation only slides the arcs forward along themselves."""
    return -(hook_profile(pb, jc).bounds[0] + pb.board_t)


def removal_check(pb: PegboardConfig = DEFAULT_PB, jc: JointConfig = DEFAULT_JC, step_deg: float = 0.5) -> dict:
    """Rotate the hook profile about C (removal direction) until it is clear of the board.

    Returns the largest overlap with the board along the way (should be 0) and the angle at which the hook is out.
    """
    g = geometry(pb, jc)
    prof, board = hook_profile(pb, jc), board_profile(pb, jc)
    worst, angle = 0.0, None
    for a in np.arange(0, 120 + step_deg, step_deg):
        moved = affinity.rotate(prof, a, origin=g.centre)  # counter-clockwise in (z, y): lower points move to +z
        worst = max(worst, moved.intersection(board).area)
        if moved.bounds[0] > 0:
            angle = float(a)
            break
    return {"max_overlap_mm2": worst, "out_at_deg": angle}


def pull_out_blocked(pb: PegboardConfig = DEFAULT_PB, jc: JointConfig = DEFAULT_JC) -> bool:
    """True if the hook cannot be pulled straight out, from any height within the hole's play."""
    g = geometry(pb, jc)
    prof, board = hook_profile(pb, jc), board_profile(pb, jc)
    play = g.slot - g.band
    for dy in np.linspace(-play / 2, play / 2, 5):
        lifted = affinity.translate(prof, 0, dy)
        if lifted.intersection(board).area > 1e-6:
            continue  # this height is not reachable
        free = all(
            affinity.translate(lifted, dz, 0).intersection(board).area < 1e-6 for dz in np.arange(0.5, 15.5, 0.5)
        )
        if free:
            return False
    return True


@lru_cache(maxsize=32)
def hook_solid(pb: PegboardConfig = DEFAULT_PB, jc: JointConfig = DEFAULT_JC, mount: bool = False):
    """The hook as a solid. Default: print orientation (profile on the bed, width along +z).

    With `mount=True`: mount frame, centred on x = 0, upper peg at y = 0, board front at z = 0.
    """
    g = geometry(pb, jc)
    (face,) = faces_from_shapely(hook_profile(pb, jc), 0.0)  # x = mount z, y = mount y
    solid = bd.Solid.extrude(face, bd.Vector(0, 0, g.width))
    if not mount:
        bb = solid.bounding_box()
        return solid.translate((-bb.min.X, -bb.min.Y, 0))
    # (X, Y, Z) -> (x = Z - w/2, y = Y, z = X)
    return solid.rotate(bd.Axis.Y, -90).mirror(bd.Plane.YZ).translate((-g.width / 2, 0, 0))


# ---------------------------------------------------------------------------
# Rail
# ---------------------------------------------------------------------------


@dataclass
class Rail:
    boss: bd.Solid  # material to add (z from 0 to standoff + roof)
    channel: list[bd.Solid]  # material to remove afterwards
    footprint: Polygon  # boss outline on the bed (x, y)
    x: float
    y: float  # y of the upper hole the hook sits in


def rail(x: float = 0.0, y: float = 0.0, pb: PegboardConfig = DEFAULT_PB, jc: JointConfig = DEFAULT_JC) -> Rail:
    """Rail for one hook whose upper peg sits at (x, y) in the holder's mount frame."""
    g = geometry(pb, jc)
    half = g.width / 2 + jc.fit
    bottom = g.lip_bottom - jc.rail_below
    outer = rail_outline(x, y, pb, jc)
    boss = _prism(outer, 0, g.standoff + jc.roof)
    # Channel A: spine + tab, open at the bottom of the rail (and a bit beyond, so the cut is clean).
    a_ = _prism(box(x - half, y + bottom - 1, x + half, y + g.lip_bottom), 0, g.standoff)
    # Channel B: tab only, from the lip up to where the holder rests on the tab.
    b_ = _prism(box(x - half, y + g.lip_bottom - 0.01, x + half, y + g.tab_top), g.lip_thick, g.standoff)
    return Rail(boss=boss, channel=[a_, b_], footprint=outer, x=x, y=y)


def rail_outline(x: float = 0.0, y: float = 0.0, pb: PegboardConfig = DEFAULT_PB, jc: JointConfig = DEFAULT_JC):
    """Outline of a rail's boss on the bed (mount frame), without building any solids."""
    g = geometry(pb, jc)
    half = g.width / 2 + jc.fit + jc.wall
    return box(x - half, y + g.lip_bottom - jc.rail_below, x + half, y + g.tab_top + jc.roof)


def _prism(poly: Polygon, z0: float, z1: float) -> bd.Solid:
    (face,) = faces_from_shapely(poly, z0)
    return bd.Solid.extrude(face, bd.Vector(0, 0, z1 - z0))


def rail_width(jc: JointConfig = DEFAULT_JC, pb: PegboardConfig = DEFAULT_PB) -> float:
    return geometry(pb, jc).width + 2 * jc.fit + 2 * jc.wall


DEFAULT_MAX_HOOKS = 2


def hook_x_positions(
    holder_width: float,
    pb: PegboardConfig = DEFAULT_PB,
    jc: JointConfig = DEFAULT_JC,
    max_hooks: int | None = DEFAULT_MAX_HOOKS,
) -> list[float]:
    """x positions of the hooks, centred on the holder, on the pegboard's grid.

    As many as fit inside the holder width (at least one), but no more than `max_hooks` (None: no limit).
    """
    n = max(1, int((holder_width - rail_width(jc, pb) + 1e-6) // pb.pitch) + 1)
    if max_hooks is not None:
        n = min(n, max(1, max_hooks))
    return [(i - (n - 1) / 2) * pb.pitch for i in range(n)]


# ---------------------------------------------------------------------------
# Test coupon
# ---------------------------------------------------------------------------


def _dimples(solid: bd.Solid, centres: list[tuple[float, float]], z_top: float, depth: float = 0.6, r: float = 0.8):
    cuts = [bd.Solid.make_cylinder(r, depth + 1).translate((cx, cy, z_top - depth)) for cx, cy in centres]
    return solid.cut(*cuts)


# Second coupon (the first, 0.15-0.35 mm for both, was too loose everywhere). Negative peg clearance = the peg's
# corners press into the hole slightly, which also covers boards whose holes are larger than nominal.
COUPON_FITS = (0.10, 0.06, 0.03, 0.0, -0.03)
COUPON_PEG_CLEARANCES = (0.10, 0.0, -0.10, -0.20, -0.30, -0.40, -0.50)


def coupon(
    fits: tuple[float, ...] = COUPON_FITS,
    peg_clearances: tuple[float, ...] = COUPON_PEG_CLEARANCES,
    pb: PegboardConfig = DEFAULT_PB,
    jc: JointConfig = DEFAULT_JC,
    plate: float = 2.0,
) -> tuple[bd.Solid, list[bd.Solid]]:
    """Test coupon: a block with one rail per fit value (1, 2, 3, ... dimples on the front, left to right), and one hook
    per peg clearance (1, 2, 3, ... dimples on the spine). Block in print orientation (back down), hooks lying on
    their side."""
    xs = [(i - (len(fits) - 1) / 2) * pb.pitch for i in range(len(fits))]
    cfgs = [JointConfig(**{**jc.__dict__, "fit": f, "depth_fit": f}) for f in fits]  # coupon v2: same fit in x and z
    rails = [rail(x, 0.0, pb, c) for x, c in zip(xs, cfgs, strict=True)]
    so = max(geometry(pb, c).standoff for c in cfgs)
    x0 = min(r.footprint.bounds[0] for r in rails) - 3
    x1 = max(r.footprint.bounds[2] for r in rails) + 3
    y0 = min(r.footprint.bounds[1] for r in rails)
    y1 = max(r.footprint.bounds[3] for r in rails)
    block = _prism(box(x0, y0, x1, y1), 0, so + plate)
    block = block.fuse(*[r.boss for r in rails]).clean()
    block = block.cut(*[c for r in rails for c in r.channel]).clean()
    top = so + plate
    marks = [(x + (k - (i) / 2) * 2.5, y1 - 4) for i, x in enumerate(xs) for k in range(i + 1)]
    block = _dimples(block, marks, top).solids()[0]

    hooks = []
    for i, pc in enumerate(peg_clearances):
        h = hook_solid(pb, JointConfig(**{**jc.__dict__, "peg_clearance": pc}))
        bb = h.bounding_box()
        # Dimples on the spine's top face (z = width), near the spine's lower end.
        spine_x = bb.max.X - jc.spine / 2  # profile x = mount z; spine is the right-most part
        h = _dimples(h, [(spine_x, bb.min.Y + 4 + 3 * k) for k in range(i + 1)], bb.max.Z, depth=0.5, r=0.7)
        hooks.append(h.solids()[0])
    return block.solids()[0], hooks

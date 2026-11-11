"""Put a holder (pocket or shapes mode) together with its rails and hooks.

The holder's back is filled down to the board (z = 0) over its whole footprint, so it prints flat on its back; the
block from `holder.py` sits on top of that `standoff`-thick base. One rail per hook is cut into the back; the
channels run out of the holder's bottom edge so it can slide down onto the hooks from above. Where the holder is
shorter than a rail, the rail's boss sticks out above/below the block and has its own roof.
"""

from dataclasses import dataclass, field

import build123d as bd
from shapely.geometry import box

from flogboard.cad.holder import Holder, HolderError, faces_from_shapely
from flogboard.cad.hooks import (
    DEFAULT_JC,
    DEFAULT_MAX_HOOKS,
    DEFAULT_PB,
    JointConfig,
    PegboardConfig,
    geometry,
    hook_solid,
    hook_x_positions,
    rail,
    standoff,
)


@dataclass
class Assembly:
    holder: bd.Solid  # mount frame = print orientation (back on the bed / on the board at z = 0)
    hooks: list[bd.Solid]  # hooks in place, mount frame
    hook_print: bd.Solid  # one hook in print orientation
    hook_positions: list[tuple[float, float]]  # (x, y) of each hook's upper peg, mount frame
    pegboard: PegboardConfig
    joint: JointConfig
    info: dict = field(default_factory=dict)

    @property
    def hook_count(self) -> int:
        return len(self.hooks)


def _prism(poly, z0: float, z1: float) -> list[bd.Solid]:
    return [bd.Solid.extrude(f, bd.Vector(0, 0, z1 - z0)) for f in faces_from_shapely(poly, z0)]


def rail_span(pb: PegboardConfig = DEFAULT_PB, jc: JointConfig = DEFAULT_JC) -> tuple[float, float]:
    """Bottom and top of a rail relative to the upper hole (mount frame y)."""
    g = geometry(pb, jc)
    return g.lip_bottom - jc.rail_below, g.tab_top + jc.roof


def hook_layout(
    footprint,
    pb: PegboardConfig = DEFAULT_PB,
    jc: JointConfig = DEFAULT_JC,
    max_hooks: int | None = DEFAULT_MAX_HOOKS,
    offset: tuple[float, float] = (0.0, 0.0),
) -> tuple[list[float], float]:
    """Where the hooks go for a holder footprint (mount frame): x of each hook and y of the upper hole.

    By default the hooks are centred horizontally on the footprint and the rails vertically; `offset` (mm, mount
    frame, y up) moves the whole hook grid from there.
    """
    fx0, fy0, fx1, fy1 = footprint.bounds
    xs = [x + (fx0 + fx1) / 2 + offset[0] for x in hook_x_positions(fx1 - fx0, pb, jc, max_hooks)]
    r_lo, r_hi = rail_span(pb, jc)
    return xs, (fy0 + fy1) / 2 - (r_lo + r_hi) / 2 + offset[1]


def assemble(
    holder: Holder,
    pb: PegboardConfig = DEFAULT_PB,
    jc: JointConfig = DEFAULT_JC,
    max_hooks: int | None = DEFAULT_MAX_HOOKS,
    hook_offset: tuple[float, float] = (0.0, 0.0),
) -> Assembly:
    g = geometry(pb, jc)
    so = standoff(jc)
    _, fy0, _, _ = holder.footprint.bounds
    xs, y_hole = hook_layout(holder.footprint, pb, jc, max_hooks, hook_offset)
    rails = [rail(x, y_hole, pb, jc) for x in xs]

    base = _prism(holder.footprint, 0, so + 0.01)  # overlap the block slightly for a clean union
    block = holder.solid.translate((0, 0, so))
    body = block.fuse(*base, *[r.boss for r in rails]).clean()

    half = g.width / 2 + jc.fit
    cuts = [c for r in rails for c in r.channel]
    for x in xs:  # channel A runs out of the holder's bottom edge
        cuts += _prism(box(x - half, fy0 - 1, x + half, y_hole + g.lip_bottom), 0, so)
    body = body.cut(*cuts).clean()
    solids = sorted(body.solids(), key=lambda s: s.volume, reverse=True)
    if len(solids) != 1 and sum(s.volume for s in solids[1:]) > 0.01 * solids[0].volume:
        raise HolderError(f"assembly falls apart into {len(solids)} pieces")

    hook = hook_solid(pb, jc, mount=True)
    hooks = [hook.translate((x, y_hole, 0)) for x in xs]
    return Assembly(
        holder=solids[0],
        hooks=hooks,
        hook_print=hook_solid(pb, jc),
        hook_positions=[(x, y_hole) for x in xs],
        pegboard=pb,
        joint=jc,
        info={**holder.info, "thickness": holder.thickness + so, "standoff": so},
    )

"""Holder block CAD: pocket mode and shapes mode.

Frames
------
- Photo frame: sheet millimetres as produced by the vision code (origin top-left of the sheet, y *down*).
- Mount frame: origin at the centre of the selection, x to the right, y *up* as the holder hangs on the pegboard,
  z out of the board towards the user. Parts are produced in this frame, which is also the print orientation:
  the back face lies on the bed at z = 0 and the pocket opens upwards (+z), so walls are vertical and nothing
  needs supports.

`rotation_deg` is the direction of "up on the pegboard" in the photo, clockwise on screen from photo-up.

Pocket mode: the selection (rounded rectangle or circle) is extruded to `floor + depth`, and the silhouette, grown
by `clearance`, is cut from `z = floor` upwards. Where the silhouette crosses the selection edge, the pocket is
simply open at that edge.

Recess (optional): the tool goes in through an opening shaped like the silhouette and then slides down by
`recess_drop` (d) behind a lip. The cavity below is the silhouette swept down by d (its Minkowski sum with a
vertical segment); between cavity and lip there is a d-high transition whose ceiling slopes at exactly 45° so the
lip prints without supports. Stack from the bed: floor | cavity (depth) | 45° transition (d) | lip.

Shapes mode: the silhouette is ignored; circles and rectangles become pegs standing on a thin back plate whose
outline is a rounded hull around them.
"""

import math
from dataclasses import dataclass, field
from typing import Literal

import build123d as bd
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass
class RectSelection:
    cx: float  # centre, photo mm
    cy: float
    w: float  # along the mount's x axis
    h: float  # along the mount's y axis (up)
    rotation_deg: float = 0.0
    corner_radius: float = 3.0
    kind: Literal["rect"] = "rect"


@dataclass
class CircleSelection:
    cx: float
    cy: float
    r: float
    rotation_deg: float = 0.0
    kind: Literal["circle"] = "circle"


Selection = RectSelection | CircleSelection


@dataclass
class PocketParams:
    depth: float = 15.0  # pocket depth = tool thickness slot, mm (UI slider 1-50)
    floor: float = 2.0  # material behind the tool
    clearance: float = 0.5  # outward offset of the silhouette
    recess: bool = False
    recess_drop: float = 3.0  # d: how far the tool slides down behind the lip
    lip: float = 2.0  # lip thickness above the 45° transition
    edge_chamfer: float = 0.6  # outer front (top) edge of the block; 0 disables


@dataclass
class CircleShape:
    cx: float  # photo mm
    cy: float
    r: float
    kind: Literal["circle"] = "circle"


@dataclass
class RectShape:
    cx: float
    cy: float
    w: float
    h: float
    angle_deg: float = 0.0  # clockwise on screen, in the photo frame
    kind: Literal["rect"] = "rect"


Shape2D = CircleShape | RectShape


@dataclass
class ShapesParams:
    peg_length: float = 15.0  # UI depth slider
    plate: float = 2.0  # back plate thickness (floor)
    margin: float = 4.0  # plate extends this far beyond the pegs
    rotation_deg: float = 0.0
    peg_chamfer: float = 0.5  # chamfer on the peg tips; 0 disables
    edge_chamfer: float = 0.6  # top edge of the plate; 0 disables


class HolderError(ValueError):
    pass


@dataclass
class Holder:
    solid: bd.Solid  # print orientation, mount frame
    footprint: Polygon  # outline of the part on the bed (mount frame, mm)
    thickness: float  # total height (z) of the part
    pocket: Polygon | MultiPolygon | None = None  # pocket opening (mount frame), pocket mode only
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Frames and 2D helpers
# ---------------------------------------------------------------------------


def to_mount_frame(geom, cx: float, cy: float, rotation_deg: float):
    """Photo-frame shapely geometry -> mount frame (origin at (cx, cy), up = rotation_deg, y up)."""
    g = affinity.translate(geom, -cx, -cy)
    g = affinity.rotate(g, -rotation_deg, origin=(0, 0))  # undo the mount's clockwise rotation (y-down frame)
    return affinity.scale(g, 1, -1, origin=(0, 0))


def selection_outline(sel: Selection) -> Polygon:
    """Block footprint in the mount frame (polygonal approximation, for previews and 2D logic)."""
    if isinstance(sel, CircleSelection):
        return Point(0, 0).buffer(sel.r, quad_segs=32)
    r = min(sel.corner_radius, sel.w / 2, sel.h / 2)
    core = box(-sel.w / 2 + r, -sel.h / 2 + r, sel.w / 2 - r, sel.h / 2 - r)
    return core.buffer(r, quad_segs=8) if r > 0 else box(-sel.w / 2, -sel.h / 2, sel.w / 2, sel.h / 2)


def sweep_down(poly, d: float):
    """2D Minkowski sum of `poly` with the segment from (0, 0) to (0, -d): the area the shape covers while sliding
    down by d."""
    if d <= 0:
        return poly
    pieces = [poly, affinity.translate(poly, 0, -d)]
    for ring in _rings(poly):
        a = ring[:-1]
        b = ring[1:]
        for p, q in zip(a, b, strict=True):
            quad = Polygon([p, q, (q[0], q[1] - d), (p[0], p[1] - d)])
            if quad.area > 1e-9:
                pieces.append(quad)
    return unary_union(pieces)


def _rings(geom) -> list[np.ndarray]:
    out = []
    for p in shapely.get_parts(geom):
        out.append(np.asarray(p.exterior.coords))
        out += [np.asarray(r.coords) for r in p.interiors]
    return out


def _polygons(geom) -> list[Polygon]:
    return [p for g in shapely.get_parts(geom) for p in shapely.get_parts(g) if isinstance(p, Polygon) and p.area > 0]


# ---------------------------------------------------------------------------
# shapely -> build123d
# ---------------------------------------------------------------------------


def _wire(coords: np.ndarray, z: float) -> bd.Wire:
    pts = np.asarray(coords)[:-1]  # drop closing vertex
    return bd.Wire.make_polygon([bd.Vector(x, y, z) for x, y in pts], close=True)


def faces_from_shapely(geom, z: float = 0.0) -> list[bd.Face]:
    faces = []
    for p in _polygons(shapely.remove_repeated_points(geom, 1e-4)):
        p = shapely.geometry.polygon.orient(p)
        faces.append(bd.Face(_wire(p.exterior.coords, z), [_wire(r.coords, z) for r in p.interiors]))
    return faces


def prism(geom, z0: float, z1: float) -> list[bd.Solid]:
    return [bd.Solid.extrude(f, bd.Vector(0, 0, z1 - z0)) for f in faces_from_shapely(geom, z0)]


def _fuse(solids: list) -> bd.Shape:
    if len(solids) == 1:
        return solids[0]
    return solids[0].fuse(*solids[1:]).clean()


def _single_solid(shape: bd.Shape, info: dict | None = None, max_fragments: float = 0.01) -> bd.Solid:
    """The main solid. Tiny detached fragments (e.g. a sliver of lip with only cavity beneath it) are dropped,
    since they could not be printed anyway; anything bigger than `max_fragments` of the volume is an error."""
    solids = sorted(shape.solids(), key=lambda s: s.volume, reverse=True)
    if not solids:
        raise HolderError("the result is empty")
    dropped = sum(s.volume for s in solids[1:])
    if dropped > max_fragments * solids[0].volume:
        raise HolderError(f"the holder falls apart into {len(solids)} pieces")
    if info is not None and len(solids) > 1:
        info["dropped_fragments"] = {"count": len(solids) - 1, "volume_mm3": round(dropped, 3)}
    return solids[0]


# ---------------------------------------------------------------------------
# Pocket mode
# ---------------------------------------------------------------------------


def _block(sel: Selection, height: float, chamfer: float) -> bd.Part:
    if isinstance(sel, CircleSelection):
        sketch = bd.Circle(sel.r)
    else:
        r = min(sel.corner_radius, sel.w / 2 - 0.01, sel.h / 2 - 0.01)
        sketch = bd.RectangleRounded(sel.w, sel.h, r) if r > 0 else bd.Rectangle(sel.w, sel.h)
    block = bd.extrude(sketch, amount=height)
    if chamfer > 0:
        c = min(chamfer, height / 3)
        # Front edge only: the back sits on the rail base in the assembly, where a chamfer would leave a groove.
        block = bd.chamfer(block.edges().group_by(bd.Axis.Z)[-1], c)
    return block


def _recess_cavity(opening, z_floor: float, depth: float, d: float, z_top: float) -> list[bd.Solid]:
    """Solids whose union is the recess cavity (see module docstring).

    Below z1 - d: the opening swept down by d. In the transition [z1 - d, z1] (z1 = lip bottom) the cross-section
    at height z is the opening swept by z1 - z, which is the Minkowski sum of the opening (at z1) with the triangle
    T = {(0,0), (0,-d), (-d,-d)} in the (y, z) plane. A ⊕ T = (A ⊕ ∂T) ∪ (∂A ⊕ T), i.e.
      - the opening extruded straight down by d (and up through the lip),
      - the opening extruded along (0, -d, -d) (the 45° ceiling),
      - one triangular prism per outline edge (needed where the opening is thinner than d in y).
    """
    z1 = z_floor + depth + d
    solids = prism(sweep_down(opening, d), z_floor, z1 - d)
    solids += prism(opening, z1 - d, z_top)
    for f in faces_from_shapely(opening, z1):
        solids.append(bd.Solid.extrude(f, bd.Vector(0, -d, -d)))
    for ring in _rings(opening):
        for p, q in zip(ring[:-1], ring[1:], strict=True):
            ex, ey = q[0] - p[0], q[1] - p[1]
            if abs(ex) < 1e-6:
                continue  # edge parallel to y: the triangle prism has no volume
            tri = bd.Face(
                bd.Wire.make_polygon(
                    [bd.Vector(p[0], p[1], z1), bd.Vector(p[0], p[1], z1 - d), bd.Vector(p[0], p[1] - d, z1 - d)],
                    close=True,
                )
            )
            solids.append(bd.Solid.extrude(tri, bd.Vector(ex, ey, 0)))
    return solids


def _drop_floating_islands(opening, d: float, min_area: float = 1.0):
    """Fill holes of the opening (islands in the pocket) that the swept cavity would cut off from the floor.

    An island survives below the lip only where the hole is taller than d (in y); otherwise its top part would hang
    in the lip with nothing underneath.
    """
    out = []
    for poly in _polygons(opening):
        keep = []
        for ring in poly.interiors:
            hole = Polygon(ring)
            if hole.intersection(affinity.translate(hole, 0, -d)).area >= min_area:
                keep.append(ring)
        out.append(Polygon(poly.exterior, keep))
    return unary_union(out)


def build_pocket_holder(silhouette: Polygon, sel: Selection, params: PocketParams | None = None) -> Holder:
    """Pocket-mode holder from a silhouette polygon in photo mm (holes = islands in the pocket)."""
    p = params or PocketParams()
    if not 1 <= p.depth <= 60:
        raise HolderError("depth must be between 1 and 60 mm")
    if p.floor < 0.6:
        raise HolderError("floor must be at least 0.6 mm")

    footprint = selection_outline(sel)
    sil = to_mount_frame(silhouette, sel.cx, sel.cy, sel.rotation_deg)
    opening = sil.buffer(p.clearance, join_style="round", quad_segs=8) if p.clearance > 0 else sil
    # Only the part near the block matters; clipping keeps the booleans small.
    reach = p.recess_drop if p.recess else 0.0
    opening = opening.intersection(footprint.buffer(reach + 2.0))
    if opening.is_empty or not opening.intersects(footprint):
        raise HolderError("the selection does not overlap the silhouette")

    if p.recess:
        opening = _drop_floating_islands(opening, p.recess_drop)
        z_top = p.floor + p.depth + p.recess_drop + p.lip
        cavity = _recess_cavity(opening, p.floor, p.depth, p.recess_drop, z_top + 1.0)
    else:
        z_top = p.floor + p.depth
        cavity = prism(opening, p.floor, z_top + 1.0)

    block = _block(sel, z_top, p.edge_chamfer)
    result = block.cut(*cavity).clean()
    info = {"mode": "pocket", "recess": p.recess}
    solid = _single_solid(result, info)
    return Holder(
        solid=solid,
        footprint=footprint,
        thickness=z_top,
        pocket=opening.intersection(footprint),
        info=info,
    )


# ---------------------------------------------------------------------------
# Shapes mode
# ---------------------------------------------------------------------------


def shape_outline(s: Shape2D):
    """A drawn shape as a shapely polygon in the photo frame."""
    if isinstance(s, CircleShape):
        return Point(s.cx, s.cy).buffer(s.r, quad_segs=32)
    rect = box(s.cx - s.w / 2, s.cy - s.h / 2, s.cx + s.w / 2, s.cy + s.h / 2)
    return affinity.rotate(rect, s.angle_deg, origin=(s.cx, s.cy))


def shapes_frame_origin(shapes: list[Shape2D]) -> tuple[float, float]:
    x0, y0, x1, y1 = unary_union([shape_outline(s) for s in shapes]).bounds
    return (x0 + x1) / 2, (y0 + y1) / 2


def plate_outline(shapes: list[Shape2D], params: ShapesParams | None = None) -> Polygon:
    """Back plate outline in the mount frame: rounded convex hull around all shapes (also for the live preview)."""
    params = params or ShapesParams()
    cx, cy = shapes_frame_origin(shapes)
    hull = to_mount_frame(unary_union([shape_outline(s) for s in shapes]), cx, cy, params.rotation_deg).convex_hull
    return hull.buffer(params.margin, join_style="round", quad_segs=8)


def _peg(s: Shape2D, cx: float, cy: float, rotation_deg: float, z0: float, length: float, chamfer: float):
    if isinstance(s, CircleShape):
        x, y = to_mount_frame(Point(s.cx, s.cy), cx, cy, rotation_deg).coords[0]
        peg = bd.Pos(x, y, z0) * bd.extrude(bd.Circle(s.r), amount=length)
    else:
        (face,) = faces_from_shapely(to_mount_frame(shape_outline(s), cx, cy, rotation_deg), z0)
        peg = bd.Solid.extrude(face, bd.Vector(0, 0, length))
    if chamfer > 0:
        small = min((s.r if isinstance(s, CircleShape) else min(s.w, s.h) / 2), length) * 0.4
        peg = peg.solids()[0]
        peg = peg.chamfer(min(chamfer, small), None, peg.edges().group_by(bd.Axis.Z)[-1])
    return peg


def build_shapes_holder(shapes: list[Shape2D], params: ShapesParams | None = None) -> Holder:
    """Shapes-mode holder: pegs (circles/rectangles drawn on the photo) on a rounded back plate."""
    p = params or ShapesParams()
    if not shapes:
        raise HolderError("draw at least one shape")
    if not 1 <= p.peg_length <= 60:
        raise HolderError("peg length must be between 1 and 60 mm")
    cx, cy = shapes_frame_origin(shapes)
    outline = plate_outline(shapes, p)
    (plate_face,) = faces_from_shapely(outline, 0.0)
    plate = bd.Solid.extrude(plate_face, bd.Vector(0, 0, p.plate))
    if p.edge_chamfer > 0:
        plate = plate.chamfer(min(p.edge_chamfer, p.plate / 3), None, plate.edges().group_by(bd.Axis.Z)[-1])
    pegs = [_peg(s, cx, cy, p.rotation_deg, p.plate, p.peg_length, p.peg_chamfer) for s in shapes]
    solid = _single_solid(plate.fuse(*pegs).clean())
    return Holder(
        solid=solid,
        footprint=outline,
        thickness=p.plate + p.peg_length,
        info={"mode": "shapes", "origin_photo_mm": (cx, cy)},
    )


def overhang_report(part: bd.Shape, max_angle_deg: float = 45.0, tol_deg: float = 0.5) -> dict:
    """Faces facing downwards more steeply than `max_angle_deg` from vertical, excluding the bed face (z = 0).

    Works on the exact B-rep (plane normals, sampled normals on curved faces) rather than a mesh, whose facets on
    small chamfer cones tilt a few degrees past the true surface. Returns the total offending area and the largest
    bridge span: per face the *narrower* horizontal extent (a slot ceiling 30 mm long and 5 mm wide bridges 5 mm).
    """
    limit = -math.sin(math.radians(max_angle_deg + tol_deg))  # n_z below this is steeper than allowed
    area, span = 0.0, 0.0
    for face in part.faces():
        bb = face.bounding_box()
        if bb.max.Z < 1e-6:
            continue  # on the bed
        if face.geom_type == bd.GeomType.PLANE:
            nz = face.normal_at().Z
        else:
            nz = min(face.normal_at(u, v).Z for u in (0.1, 0.5, 0.9) for v in (0.1, 0.5, 0.9))
        if nz < limit:
            area += face.area
            span = max(span, min(bb.size.X, bb.size.Y))
    return {"area": area, "span": span}

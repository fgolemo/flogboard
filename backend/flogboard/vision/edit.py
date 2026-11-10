"""Editing operations on silhouettes: offset, point edits, repair, rotation.

All functions are pure: they return a new `Silhouette` and leave the input untouched, so the caller can keep the
traced original around for "reset". Points are addressed as (ring, index): ring 0 is the exterior, rings 1.. are the
holes in `polygon.interiors` order; index is the vertex index within that ring (closing vertex not counted).
Coordinates are sheet mm, y down.
"""

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient

from flogboard.vision.contour import DEFAULT_SIMPLIFY_MM, Silhouette, simplify

_FUSE_MM = 0.1  # closing radius used to fuse repair pieces that only touch at a point


class EditError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Whole-outline operations
# ---------------------------------------------------------------------------


def offset(sil: Silhouette, distance_mm: float) -> Silhouette:
    """Grow (distance > 0) or shrink (distance < 0) the outline by a true offset with round joins.

    Holes shrink when the outline grows and vice versa. If shrinking splits the shape, the largest piece is kept.
    """
    if distance_mm == 0:
        return sil
    grown = sil.polygon.buffer(distance_mm, join_style="round", quad_segs=8)
    if grown.is_empty:
        raise EditError(f"offset of {distance_mm} mm removes the whole outline")
    poly = _largest(grown)
    # Round joins add many tiny arc segments; drop the ones that deviate less than 0.02 mm.
    poly = poly.simplify(0.02, preserve_topology=True)
    return Silhouette(orient(poly), sil.sheet_mm)


def derive(original: Silhouette, offset_mm: float = 0.0, tolerance_mm: float = DEFAULT_SIMPLIFY_MM) -> Silhouette:
    """The editable outline from the traced original: offset first (on the dense outline, for accuracy), then
    simplify. Both parameters can be slider-driven; the model is not involved."""
    return simplify(offset(original, offset_mm), tolerance_mm)


def rotate(sil: Silhouette, angle_deg: float, origin: str | tuple[float, float] = "centroid") -> Silhouette:
    """Rotate by `angle_deg`, positive = clockwise as seen on screen (y axis points down)."""
    poly = affinity.rotate(sil.polygon, angle_deg, origin=origin)
    return Silhouette(orient(poly), sil.sheet_mm)


def repair(sil: Silhouette) -> Silhouette:
    """Make the outline a single valid polygon.

    Self-intersections (e.g. a point dragged across a neighbouring edge) are resolved by keeping the union of all
    enclosed areas (GEOS "structure" method), not by cutting off the loop. Pieces that only touch at a point are
    fused by a small closing; if pieces remain separate, the largest is kept.
    """
    poly = sil.polygon
    if poly.is_valid:
        return sil
    fixed = shapely.make_valid(poly, method="structure")
    parts = _polygons(fixed)
    if not parts:
        raise EditError("outline has no area after repair")
    if len(parts) > 1:
        fused = MultiPolygon(parts).buffer(_FUSE_MM, join_style="round").buffer(-_FUSE_MM, join_style="round")
        parts = _polygons(fused) or parts
    return Silhouette(orient(max(parts, key=lambda p: p.area)), sil.sheet_mm)


# ---------------------------------------------------------------------------
# Point edits
# ---------------------------------------------------------------------------


def rings(sil: Silhouette) -> list[np.ndarray]:
    """Vertices of each ring as (N, 2) arrays without the closing vertex: [exterior, *holes]."""
    return [np.asarray(r.coords)[:-1] for r in (sil.polygon.exterior, *sil.polygon.interiors)]


def from_rings(rs: list[np.ndarray], sheet_mm: tuple[float, float], fix: bool = True) -> Silhouette:
    sil = Silhouette(Polygon(rs[0], [r for r in rs[1:]]), sheet_mm)
    return repair(sil) if fix else sil


def move_point(sil: Silhouette, ring: int, index: int, xy: tuple[float, float], fix: bool = True) -> Silhouette:
    rs = _copy_rings(sil, ring, index)
    rs[ring][index] = xy
    return from_rings(rs, sil.sheet_mm, fix)


def insert_point(sil: Silhouette, ring: int, after: int, xy: tuple[float, float], fix: bool = True) -> Silhouette:
    """Insert a vertex after vertex `after` (i.e. on the edge from `after` to `after + 1`)."""
    rs = _copy_rings(sil, ring, after)
    rs[ring] = np.insert(rs[ring], after + 1, xy, axis=0)
    return from_rings(rs, sil.sheet_mm, fix)


def insert_point_near(sil: Silhouette, xy: tuple[float, float], fix: bool = True) -> tuple[Silhouette, int, int]:
    """Insert a vertex on the edge closest to `xy` (e.g. a double-click).

    Returns the result and the new point's (ring, index).
    """
    p = np.asarray(xy, dtype=float)
    best = (np.inf, 0, 0)
    for ri, r in enumerate(rings(sil)):
        a, b = r, np.roll(r, -1, axis=0)
        ab = b - a
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
        d = np.linalg.norm(a + t[:, None] * ab - p, axis=1)
        i = int(np.argmin(d))
        if d[i] < best[0]:
            best = (d[i], ri, i)
    _, ri, i = best
    return insert_point(sil, ri, i, xy, fix), ri, i + 1


def delete_point(sil: Silhouette, ring: int, index: int, fix: bool = True) -> Silhouette:
    """Delete a vertex. A ring needs at least 3 vertices; deleting from a 3-vertex hole removes the hole."""
    rs = _copy_rings(sil, ring, index)
    if len(rs[ring]) <= 3:
        if ring == 0:
            raise EditError("the outline needs at least 3 points")
        del rs[ring]
    else:
        rs[ring] = np.delete(rs[ring], index, axis=0)
    return from_rings(rs, sil.sheet_mm, fix)


def delete_hole(sil: Silhouette, hole: int) -> Silhouette:
    """Fill hole number `hole` (0-based among holes, i.e. ring `hole + 1`)."""
    holes = list(sil.polygon.interiors)
    if not 0 <= hole < len(holes):
        raise EditError(f"no hole {hole}")
    del holes[hole]
    return Silhouette(Polygon(sil.polygon.exterior, holes), sil.sheet_mm)


# ---------------------------------------------------------------------------


def _copy_rings(sil: Silhouette, ring: int, index: int) -> list[np.ndarray]:
    rs = [r.copy() for r in rings(sil)]
    if not 0 <= ring < len(rs):
        raise EditError(f"no ring {ring}")
    if not 0 <= index < len(rs[ring]):
        raise EditError(f"no point {index} in ring {ring}")
    return rs


def _polygons(geom) -> list[Polygon]:
    return [p for g in shapely.get_parts(geom) for p in shapely.get_parts(g) if isinstance(p, Polygon) and p.area > 0]


def _largest(geom) -> Polygon:
    parts = _polygons(geom)
    if not parts:
        raise EditError("empty geometry")
    return max(parts, key=lambda p: p.area)

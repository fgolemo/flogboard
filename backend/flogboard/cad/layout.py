"""Mount settings (the API's `mount` dict) -> CAD inputs, and a fast 2D layout for the live preview.

The layout is pure shapely (no OpenCascade), so the mount designer can call it on every drag. It mirrors what
`assemble` builds: the holder footprint plus rail bosses, the hooks and the pegboard holes they use, all mapped back
to the photo frame (sheet mm, y down) so the UI can draw them over the straightened photo.
"""

from typing import Any

from shapely import affinity
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from flogboard.cad.assemble import hook_layout
from flogboard.cad.holder import (
    CircleSelection,
    CircleShape,
    HolderError,
    PocketParams,
    RectSelection,
    RectShape,
    Selection,
    Shape2D,
    ShapesParams,
    plate_outline,
    selection_outline,
    shapes_frame_origin,
    to_mount_frame,
)
from flogboard.cad.hooks import DEFAULT_MAX_HOOKS, JointConfig, PegboardConfig, rail_outline, standoff


def selection_from(s: dict) -> Selection:
    if s["kind"] == "circle":
        return CircleSelection(s["cx"], s["cy"], s["r"], s.get("rotation_deg", 0.0))
    return RectSelection(s["cx"], s["cy"], s["w"], s["h"], s.get("rotation_deg", 0.0), s.get("corner_radius", 3.0))


def shapes_from(items: list[dict]) -> list[Shape2D]:
    return [
        CircleShape(s["cx"], s["cy"], s["r"])
        if s["kind"] == "circle"
        else RectShape(s["cx"], s["cy"], s["w"], s["h"], s.get("angle_deg", 0.0))
        for s in items
    ]


def pocket_params(m: dict) -> PocketParams:
    return PocketParams(
        depth=m["depth"], floor=m["floor"], clearance=m["clearance"], recess=m["recess"], recess_drop=m["recess_drop"]
    )


def shapes_params(m: dict) -> ShapesParams:
    return ShapesParams(peg_length=m["depth"], plate=m["floor"], rotation_deg=m.get("rotation_deg", 0.0))


def from_mount_frame(geom, cx: float, cy: float, rotation_deg: float):
    """Inverse of `to_mount_frame`: mount frame (y up) -> photo frame (sheet mm, y down)."""
    g = affinity.scale(geom, 1, -1, origin=(0, 0))
    g = affinity.rotate(g, rotation_deg, origin=(0, 0))
    return affinity.translate(g, cx, cy)


def _polys(geom) -> list[dict]:
    if geom is None or geom.is_empty:
        return []
    parts = geom.geoms if isinstance(geom, MultiPolygon) else [geom] if isinstance(geom, Polygon) else []
    out = []
    for p in parts:
        if isinstance(p, Polygon) and not p.is_empty:
            rnd = lambda r: [[round(x, 2), round(y, 2)] for x, y in r.coords[:-1]]  # noqa: E731
            out.append({"exterior": rnd(p.exterior), "holes": [rnd(h) for h in p.interiors]})
    return out


def mount_layout(m: dict[str, Any], silhouette: Polygon | None = None) -> dict[str, Any]:
    """2D preview of a mount: outlines, hooks and pegboard holes in the photo frame, plus sizes and warnings."""
    pb = PegboardConfig(**m.get("pegboard", {}))
    jc = JointConfig()
    so = standoff(jc)
    warnings: list[str] = []
    pocket = None
    if m["mode"] == "pocket":
        sel = selection_from(m["selection"])
        cx, cy, rot = sel.cx, sel.cy, sel.rotation_deg
        footprint = selection_outline(sel)
        p = pocket_params(m)
        thickness = so + p.floor + p.depth + (p.recess_drop + p.lip if p.recess else 0.0)
        if silhouette is not None:
            sil = to_mount_frame(silhouette, cx, cy, rot)
            opening = sil.buffer(p.clearance, join_style="round", quad_segs=8) if p.clearance > 0 else sil
            pocket = opening.intersection(footprint)
            if pocket.is_empty:
                warnings.append("The selection does not cover the tool.")
            elif pocket.area > 0.97 * footprint.area:
                warnings.append("The tool fills the whole selection: there would be no walls. Make it bigger.")
    else:
        shapes = shapes_from(m["shapes"])
        if not shapes:
            raise HolderError("draw at least one shape")
        sp = shapes_params(m)
        cx, cy = shapes_frame_origin(shapes)
        rot = sp.rotation_deg
        footprint = plate_outline(shapes, sp)
        thickness = so + sp.plate + sp.peg_length

    xs, y_hole = hook_layout(footprint, pb, jc, m.get("max_hooks", DEFAULT_MAX_HOOKS))
    rails = [rail_outline(x, y_hole, pb, jc) for x in xs]
    outline = unary_union([footprint, *rails])
    x0, y0, x1, y1 = outline.bounds

    back = lambda g: from_mount_frame(g, cx, cy, rot)  # noqa: E731

    # Two rows of pegboard holes on the hooks' grid, spanning the holder plus one pitch either side.
    first = xs[0] - pb.pitch * (int((xs[0] - x0) // pb.pitch) + 1)
    holes = []
    for row_y in (y_hole, y_hole - pb.pitch):
        x = first
        while x <= x1 + pb.pitch + 1e-6:
            used = any(abs(x - hx) < 1e-6 for hx in xs)
            px, py = back(Point(x, row_y)).coords[0]
            holes.append([round(px, 2), round(py, 2), used])
            x += pb.pitch

    return {
        "outline": _polys(back(outline)),
        "footprint": _polys(back(footprint)),
        "rails": [p for r in rails for p in _polys(back(r))],
        "pocket": _polys(back(pocket)) if pocket is not None else [],
        "holes": holes,
        "hole_r": pb.hole_d / 2,
        "origin": [round(cx, 2), round(cy, 2)],
        "rotation_deg": rot,
        "hook_count": len(xs),
        "size_mm": [round(x1 - x0, 1), round(y1 - y0, 1), round(thickness, 1)],
        "warnings": warnings,
    }

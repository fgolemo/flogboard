import json
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

from flogboard.cad.holder import (
    CircleSelection,
    CircleShape,
    HolderError,
    PocketParams,
    RectSelection,
    RectShape,
    ShapesParams,
    build_pocket_holder,
    build_shapes_holder,
    overhang_report,
    plate_outline,
    selection_outline,
    sweep_down,
    to_mount_frame,
)
from flogboard.cad.mesh import is_watertight, to_mesh
from flogboard.vision.contour import Silhouette

OUTLINES = sorted((Path(__file__).parent / "data" / "outlines").glob("*.json"))


def load(path: Path) -> Silhouette:
    return Silhouette.from_dict(json.loads(path.read_text()))


def upper_selection(sil: Silhouette, kind: str, rotation: float = 0.0):
    """A selection over the upper part of the tool (handles / tape body / caliper head), like a user would draw."""
    x0, y0, x1, y1 = sil.polygon.bounds
    cx, cy = (x0 + x1) / 2, y0 + 35
    if kind == "circle":
        return CircleSelection(cx, cy, r=45, rotation_deg=rotation)
    return RectSelection(cx, cy, w=min(x1 - x0 + 16, 110), h=70, rotation_deg=rotation)


def watertight(solid) -> bool:
    return is_watertight(to_mesh(solid, 0.1)[1])


def check_printable(h):
    assert h.solid.is_valid
    assert len(h.solid.solids()) == 1
    assert h.solid.volume > 0
    assert watertight(h.solid)
    oh = overhang_report(h.solid)
    assert oh["area"] == 0 or oh["span"] < 10, oh
    bb = h.solid.bounding_box()
    assert bb.min.Z == pytest.approx(0, abs=1e-6)
    assert bb.max.Z == pytest.approx(h.thickness, abs=1e-6)


# ---------------------------------------------------------------------------
# Pocket mode over all fixtures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recess", [False, True], ids=["plain", "recess"])
@pytest.mark.parametrize("kind", ["rect", "circle"])
@pytest.mark.parametrize("path", OUTLINES, ids=[p.stem for p in OUTLINES])
def test_pocket_holder_fixtures(path, kind, recess):
    sil = load(path)
    h = build_pocket_holder(sil.polygon, upper_selection(sil, kind), PocketParams(depth=10, recess=recess))
    check_printable(h)


@pytest.mark.parametrize("rotation", [90, -90, 30])
def test_pocket_holder_rotated(rotation):
    sil = load(OUTLINES[3])  # scissors
    h = build_pocket_holder(sil.polygon, upper_selection(sil, "rect", rotation), PocketParams(depth=8, recess=True))
    check_printable(h)


def test_plain_pocket_volume_is_exact():
    sil = load(OUTLINES[3])
    sel = upper_selection(sil, "rect")
    sel.corner_radius = 0
    p = PocketParams(depth=7, floor=2, clearance=0.5, edge_chamfer=0)
    h = build_pocket_holder(sil.polygon, sel, p)
    opening = to_mount_frame(sil.polygon, sel.cx, sel.cy, 0).buffer(0.5, quad_segs=8)
    expected_removed = opening.intersection(selection_outline(sel)).area * p.depth
    assert sel.w * sel.h * h.thickness - h.solid.volume == pytest.approx(expected_removed, rel=1e-4)
    assert h.thickness == 9


def test_recess_cavity_matches_swept_slices():
    """Removed volume equals the integral of the swept opening over the cavity, 45° transition and lip."""
    sil = load(OUTLINES[3])
    sel = upper_selection(sil, "rect")
    sel.corner_radius = 0
    d, depth, lip = 3.0, 8.0, 2.0
    p = PocketParams(depth=depth, recess=True, recess_drop=d, lip=lip, edge_chamfer=0)
    h = build_pocket_holder(sil.polygon, sel, p)
    assert h.thickness == pytest.approx(2 + depth + d + lip)
    fp = selection_outline(sel)
    opening = to_mount_frame(sil.polygon, sel.cx, sel.cy, 0).buffer(0.5, quad_segs=8)

    def area(s: float) -> float:
        return sweep_down(opening, s).intersection(fp).area

    ss = np.linspace(0, d, 301)
    expected = area(d) * depth + np.trapezoid([area(s) for s in ss], ss) + area(0) * lip
    removed = sel.w * sel.h * h.thickness - h.solid.volume
    assert removed == pytest.approx(expected, rel=1e-4)


def test_recess_has_45_degree_ceiling_and_no_flat_overhang():
    sil = load(OUTLINES[3])
    h = build_pocket_holder(sil.polygon, upper_selection(sil, "rect"), PocketParams(depth=8, recess=True))
    assert overhang_report(h.solid)["area"] == 0
    # The 45° faces exist: some down-facing area right at the limit.
    assert overhang_report(h.solid, max_angle_deg=40)["area"] > 50  # the 45° ceiling faces


def test_sweep_down_of_box():
    s = sweep_down(box(0, 0, 10, 2), 3)
    assert s.bounds == (0, -3, 10, 2)
    assert s.area == pytest.approx(50)


def test_rotation_maps_photo_up_to_mount_up():
    # A point above the centre in the photo (smaller y) is "up" (+y) in the mount frame at rotation 0.
    from shapely.geometry import Point

    assert to_mount_frame(Point(10, 5), 10, 10, 0).coords[0] == pytest.approx((0, 5))
    # Mount up rotated 90° clockwise = photo's right. A point right of centre ends up at +y.
    assert to_mount_frame(Point(15, 10), 10, 10, 90).coords[0] == pytest.approx((0, 5))


def test_selection_must_overlap_tool():
    sil = load(OUTLINES[3])
    with pytest.raises(HolderError):
        build_pocket_holder(sil.polygon, RectSelection(5, 5, 4, 4))


# ---------------------------------------------------------------------------
# Shapes mode
# ---------------------------------------------------------------------------


SCISSOR_PEGS = [CircleShape(85, 75, 6), CircleShape(125, 70, 7)]


@pytest.mark.parametrize("rotation", [0, 90])
def test_shapes_holder_two_pegs(rotation):
    h = build_shapes_holder(SCISSOR_PEGS, ShapesParams(peg_length=12, rotation_deg=rotation))
    check_printable(h)
    assert h.thickness == pytest.approx(14)
    peg_vol = sum(np.pi * s.r**2 * 12 for s in SCISSOR_PEGS)
    plate_vol = plate_outline(SCISSOR_PEGS, ShapesParams(rotation_deg=rotation)).area * 2
    assert h.solid.volume == pytest.approx(peg_vol + plate_vol, rel=0.02)  # minus chamfers


def test_shapes_holder_mixed_shapes():
    shapes = [CircleShape(50, 50, 5), RectShape(80, 60, 20, 8, angle_deg=30), RectShape(60, 90, 6, 30)]
    h = build_shapes_holder(shapes, ShapesParams(peg_length=20))
    check_printable(h)
    x0, y0, x1, y1 = h.footprint.bounds
    assert x1 - x0 > 40 and y1 - y0 > 40


def test_shapes_mode_needs_shapes():
    with pytest.raises(HolderError):
        build_shapes_holder([])


def test_overhang_report_catches_flat_overhang():
    import build123d as bd

    stem = bd.Solid.make_box(10, 30, 10)
    shelf = bd.Solid.make_box(30, 30, 2).translate((0, 0, 10))  # 20 mm unsupported shelf, 30 mm wide
    part = stem.fuse(shelf).clean()
    report = overhang_report(part)
    assert report["area"] == pytest.approx(600)
    assert report["span"] == pytest.approx(20)

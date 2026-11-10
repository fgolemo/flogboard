import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import Point, Polygon, box

from flogboard.vision.contour import Silhouette
from flogboard.vision.edit import (
    EditError,
    delete_hole,
    delete_point,
    derive,
    insert_point,
    insert_point_near,
    move_point,
    offset,
    repair,
    rings,
    rotate,
)

SHEET = (215.9, 279.4)


def sil_of(poly: Polygon) -> Silhouette:
    return Silhouette(poly, SHEET)


def ellipse_with_hole() -> Silhouette:
    outer = affinity.scale(Point(100, 140).buffer(1, quad_segs=64), 40, 70)  # 80 x 140 mm ellipse
    hole = Point(100, 140).buffer(12, quad_segs=64)
    return sil_of(outer.difference(hole))


# ---------------------------------------------------------------------------
# Offset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d", [0.5, 2.0, 5.0])
def test_offset_round_trip(d):
    s = ellipse_with_hole()
    back = offset(offset(s, d), -d)
    assert back.polygon.hausdorff_distance(s.polygon) < 0.05
    assert back.area_mm2 == pytest.approx(s.area_mm2, rel=0.002)
    assert len(back.polygon.interiors) == 1


def test_offset_is_a_true_offset():
    s = sil_of(box(50, 40, 150, 120))  # 100 x 80
    grown = offset(s, 1.0)
    assert grown.area_mm2 == pytest.approx(8000 + 360 * 1.0 + np.pi, rel=1e-3)
    assert grown.polygon.bounds == pytest.approx((49, 39, 151, 121))
    shrunk = offset(s, -1.0)
    assert shrunk.area_mm2 == pytest.approx(98 * 78)


def test_offset_grows_into_holes():
    s = ellipse_with_hole()
    hole_area = Polygon(s.polygon.interiors[0]).area
    grown = offset(s, 2.0)
    assert Polygon(grown.polygon.interiors[0]).area < hole_area


def test_shrinking_through_thin_neck_keeps_largest_piece():
    dumbbell = box(0, 0, 40, 40).union(box(40, 18, 60, 22)).union(box(60, 10, 80, 30))
    out = offset(sil_of(dumbbell), -3)
    assert out.polygon.bounds[2] < 40  # neck (4 mm) gone, small 20 mm square dropped, big one kept


def test_shrinking_away_everything_raises():
    with pytest.raises(EditError):
        offset(sil_of(box(0, 0, 4, 4)), -3)


def test_derive_offsets_then_simplifies():
    s = ellipse_with_hole()
    d = derive(s, offset_mm=1.0, tolerance_mm=0.5)
    assert d.n_points < offset(s, 1.0).n_points
    assert d.area_mm2 == pytest.approx(offset(s, 1.0).area_mm2, rel=0.01)


# ---------------------------------------------------------------------------
# Point edits and repair
# ---------------------------------------------------------------------------


def square() -> Silhouette:
    return sil_of(Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]))


def test_move_insert_delete():
    s = square()
    moved = move_point(s, 0, 2, (120, 110))
    assert (120, 110) in [tuple(p) for p in rings(moved)[0]]
    ins = insert_point(s, 0, 0, (50, -10))
    assert len(rings(ins)[0]) == 5
    assert ins.area_mm2 == pytest.approx(10000 + 500)
    deleted = delete_point(ins, 0, [tuple(p) for p in rings(ins)[0]].index((50, -10)))
    assert deleted.area_mm2 == pytest.approx(10000)
    with pytest.raises(EditError):
        delete_point(sil_of(Polygon([(0, 0), (1, 0), (0, 1)])), 0, 0)
    with pytest.raises(EditError):
        move_point(s, 0, 99, (0, 0))


def test_insert_point_near_picks_closest_edge():
    s = square()
    out, ring, idx = insert_point_near(s, (100.5, 30))  # just right of the right edge
    pts = rings(out)[ring]
    assert tuple(pts[idx]) == (100.5, 30)
    neighbours = {tuple(pts[idx - 1]), tuple(pts[(idx + 1) % len(pts)])}
    assert neighbours == {(100.0, 0.0), (100.0, 100.0)}


def test_deleting_from_triangular_hole_removes_it():
    poly = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)], [[(40, 40), (60, 40), (50, 60)]])
    s = sil_of(poly)
    out = delete_point(s, 1, 0)
    assert len(out.polygon.interiors) == 0
    assert len(delete_hole(s, 0).polygon.interiors) == 0


def test_drag_across_edge_is_repaired_without_losing_area():
    # Dragging the top-right corner far to the left makes the outline cross itself.
    s = square()
    broken = move_point(s, 0, 2, (-30, 60), fix=False)
    assert not broken.polygon.is_valid
    fixed = repair(broken)
    assert fixed.polygon.is_valid
    assert fixed.polygon.geom_type == "Polygon"
    # The "structure" repair keeps the union of the enclosed areas instead of cutting off a lobe.
    assert fixed.area_mm2 >= 0.95 * max(p.area for p in _parts(broken))


def test_figure_eight_repairs_to_one_valid_polygon():
    bow = sil_of(Polygon([(0, 0), (10, 0), (0, 10), (10, 10)]))
    fixed = repair(bow)
    assert fixed.polygon.is_valid and fixed.polygon.geom_type == "Polygon"
    assert fixed.area_mm2 == pytest.approx(50, rel=0.01)  # both lobes kept, fused at the crossing


def test_loop_touching_at_a_point_is_fused():
    fold = sil_of(Polygon([(0, 0), (10, 0), (10, 10), (4, 10), (6, 12), (5, 8), (0, 10)]))
    fixed = repair(fold)
    assert fixed.polygon.is_valid and fixed.polygon.geom_type == "Polygon"
    assert fixed.polygon.bounds[3] == pytest.approx(12, abs=0.2)  # the small loop above y=10 is kept


def test_rotate_clockwise_on_screen():
    s = sil_of(box(0, 0, 20, 10))  # centroid (10, 5)
    r = rotate(s, 90)
    x0, y0, x1, y1 = r.polygon.bounds
    assert (x1 - x0, y1 - y0) == pytest.approx((10, 20))
    assert r.area_mm2 == pytest.approx(200)
    # A point to the right of the centre (x+) ends up below it (y+, screen down) for a clockwise turn.
    marker = sil_of(Polygon([(10, 5), (20, 4), (20, 6)]))
    rm = rotate(marker, 90, origin=(10, 5))
    assert rm.polygon.centroid.y > 5


def _parts(sil: Silhouette):
    import shapely

    return list(shapely.get_parts(shapely.make_valid(sil.polygon)))

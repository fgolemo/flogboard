import re
from io import BytesIO

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Point, box
from svgelements import SVG, Path

from flogboard.vision.contour import Silhouette
from flogboard.vision.export2d import to_mask, to_png, to_svg

SHEET = (215.9, 279.4)


def ring_with_hole() -> Silhouette:
    return Silhouette(Point(80, 120).buffer(30, quad_segs=32).difference(Point(80, 120).buffer(10)), SHEET)


def test_svg_dimensions_are_true_mm_tight():
    s = Silhouette(box(50, 40, 150, 120), SHEET)
    svg = to_svg(s, margin_mm=5)
    assert 'width="110.000mm"' in svg and 'height="90.000mm"' in svg
    assert 'viewBox="45.000 35.000 110.000 90.000"' in svg
    # Parse it back: the path's bounding box in user units (= mm) equals the polygon's.
    doc = SVG.parse(BytesIO(svg.encode()), ppi=25.4)  # 25.4 ppi -> 1 px per mm
    assert doc.width == pytest.approx(110) and doc.height == pytest.approx(90)
    (path,) = [e for e in doc.elements() if isinstance(e, Path)]
    x0, y0, x1, y1 = path.bbox()
    assert (x0, y0, x1, y1) == pytest.approx((50 - 45, 40 - 35, 150 - 45, 120 - 35), abs=1e-3)


def test_svg_sheet_frame_keeps_position():
    svg = to_svg(ring_with_hole(), frame="sheet")
    assert 'width="215.900mm" height="279.400mm"' in svg
    assert 'viewBox="0.000 0.000 215.900 279.400"' in svg


def test_svg_has_one_subpath_per_ring_and_evenodd():
    svg = to_svg(ring_with_hole())
    d = re.search(r' d="([^"]+)"', svg).group(1)
    assert d.count("M ") == 2 and d.count("Z") == 2
    assert 'fill-rule="evenodd"' in svg
    assert 'stroke="#000"' in to_svg(ring_with_hole(), style="outline")


def test_png_is_bw_tool_only_with_true_scale():
    s = ring_with_hole()
    data = to_png(s, px_per_mm=10, margin_mm=5)
    img = Image.open(BytesIO(data))
    assert img.mode == "1"
    assert img.size == (700, 700)  # 60 mm + 2 x 5 mm margin at 10 px/mm
    assert img.info["dpi"] == pytest.approx((254, 254), abs=0.01)
    px = np.asarray(img)  # True = white
    black_mm2 = (~px).sum() / 100
    assert black_mm2 == pytest.approx(s.area_mm2, rel=0.01)
    assert px[350, 350]  # centre of the hole is white
    assert not px[350, 350 + 200]  # in the ring: black
    assert px[5, 5]  # margin: white
    inverted = np.asarray(Image.open(BytesIO(to_png(s, invert=True))))
    assert inverted.sum() == (~px).sum()


def test_mask_accuracy_on_rectangle():
    s = Silhouette(box(50, 40, 150, 120), SHEET)
    m = to_mask(s, px_per_mm=10, frame="sheet")
    assert m.shape == (2794, 2159)
    assert m.sum() == 800_000  # 1000 x 800 px, pixel-centre sampling
    ys, xs = np.nonzero(m)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (500, 1499, 400, 1199)

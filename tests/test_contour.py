import cv2
import numpy as np
import pytest

from flogboard.vision.contour import NoObjectError, Silhouette, mask_to_silhouette, silhouette_mask

PPM = 10.0  # px per mm
SHEET = (2159, 2794)  # w, h px


def blank() -> np.ndarray:
    return np.zeros((SHEET[1], SHEET[0]), np.uint8)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return (a & b).sum() / (a | b).sum()


def test_rectangle_area_and_bounds_in_mm():
    m = blank()
    cv2.rectangle(m, (500, 400), (1499, 1199), 1, -1)  # 1000 x 800 px = 100 x 80 mm
    sil = mask_to_silhouette(m.astype(bool), PPM)
    assert sil.area_mm2 == pytest.approx(8000, rel=0.01)
    x0, y0, x1, y1 = sil.polygon.bounds
    assert (x0, y0, x1, y1) == pytest.approx((50, 40, 150, 120), abs=0.5)
    assert sil.sheet_mm == pytest.approx((215.9, 279.4))
    assert not sil.touches_edge
    assert sil.polygon.is_valid


def test_large_holes_kept_small_holes_filled():
    m = blank()
    cv2.rectangle(m, (300, 300), (1300, 1300), 1, -1)
    cv2.circle(m, (600, 800), 150, 0, -1)  # ~707 mm2: kept
    cv2.circle(m, (1000, 800), 20, 0, -1)  # ~12.6 mm2: filled (default threshold 20 mm2)
    sil = mask_to_silhouette(m.astype(bool), PPM)
    assert len(sil.polygon.interiors) == 1
    assert sil.area_mm2 == pytest.approx(10000 - np.pi * 15**2, rel=0.01)


def test_largest_component_only_but_thin_attachments_survive():
    m = blank()
    cv2.rectangle(m, (300, 300), (900, 900), 1, -1)
    cv2.line(m, (900, 600), (1500, 600), 1, 4)  # 0.4 mm wide wire attached to the body
    cv2.circle(m, (1500, 600), 60, 1, -1)  # clip at the end of the wire
    cv2.circle(m, (1800, 2400), 50, 1, -1)  # separate speck: dropped
    sil = mask_to_silhouette(m.astype(bool), PPM)
    x0, _, x1, y1 = sil.polygon.bounds
    assert x1 == pytest.approx(156, abs=1.0)  # clip included
    assert y1 < 100  # speck excluded


def test_tool_off_the_sheet_is_closed_along_edge():
    m = blank()
    cv2.rectangle(m, (1800, 1000), (SHEET[0] - 1, 1500), 1, -1)
    sil = mask_to_silhouette(m.astype(bool), PPM)
    assert sil.touches_edge
    assert sil.polygon.bounds[2] <= sil.sheet_mm[0] + 1e-9
    assert sil.area_mm2 == pytest.approx(35.9 * 50.1, rel=0.02)


def test_point_budget_respected_for_wiggly_outline():
    m = blank()
    t = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    r = 600 + 40 * np.sin(37 * t) + 15 * np.sin(91 * t)
    pts = np.stack([1080 + r * np.cos(t), 1400 + r * np.sin(t)], axis=1).astype(np.int32)
    cv2.fillPoly(m, [pts], 1)
    sil = mask_to_silhouette(m.astype(bool), PPM, max_points=300)
    assert 50 <= sil.n_points <= 300
    assert iou(silhouette_mask(sil, PPM), m.astype(bool)) > 0.97


def test_roundtrip_dict_and_raster():
    m = blank()
    cv2.ellipse(m, (1000, 1300), (400, 700), 30, 0, 360, 1, -1)
    cv2.circle(m, (1000, 1300), 120, 0, -1)
    sil = mask_to_silhouette(m.astype(bool), PPM)
    again = Silhouette.from_dict(sil.to_dict())
    assert again.polygon.equals(sil.polygon)
    assert again.sheet_mm == sil.sheet_mm
    assert iou(silhouette_mask(again, PPM), m.astype(bool)) > 0.98


def test_empty_mask_raises():
    with pytest.raises(NoObjectError):
        mask_to_silhouette(blank().astype(bool), PPM)

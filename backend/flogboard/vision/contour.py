"""Binary mask -> editable silhouette polygon in sheet millimetres.

Coordinates are in mm with the origin at the sheet's top-left corner, x to the right and y *down* (image convention,
same as SVG). CAD code flips y where needed.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient


@dataclass
class Silhouette:
    polygon: Polygon  # mm, exterior counter-clockwise in y-up terms (shapely orient), holes kept
    sheet_mm: tuple[float, float]  # (width, height) of the sheet the polygon lives on

    @property
    def area_mm2(self) -> float:
        return float(self.polygon.area)

    @property
    def n_points(self) -> int:
        return len(self.polygon.exterior.coords) - 1 + sum(len(r.coords) - 1 for r in self.polygon.interiors)

    @property
    def touches_edge(self) -> bool:
        """True if the tool runs off the sheet (contour closed along the sheet edge)."""
        w, h = self.sheet_mm
        x0, y0, x1, y1 = self.polygon.bounds
        tol = 1.0
        return x0 < tol or y0 < tol or x1 > w - tol or y1 > h - tol

    def to_dict(self) -> dict:
        return {
            "exterior": [list(p) for p in self.polygon.exterior.coords[:-1]],
            "holes": [[list(p) for p in r.coords[:-1]] for r in self.polygon.interiors],
            "sheet_mm": list(self.sheet_mm),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Silhouette":
        return cls(Polygon(d["exterior"], d.get("holes", [])), tuple(d["sheet_mm"]))


class NoObjectError(RuntimeError):
    pass


def mask_to_silhouette(
    mask: np.ndarray,
    px_per_mm: float,
    *,
    min_hole_mm2: float = 20.0,
    cleanup_mm: float = 0.5,
    smooth_mm: float = 0.3,
    max_points: int = 300,
    max_tolerance_mm: float = 1.0,
) -> Silhouette:
    """Convert a boolean mask of the rectified sheet into a simplified polygon in mm.

    - Morphological closing (radius `cleanup_mm`) bridges hairline gaps; specks go with the largest-component step.
    - Only the largest connected component is kept (one tool per photo).
    - Holes smaller than `min_hole_mm2` are filled; larger ones (scissor handles) are kept.
    - The outline is smoothed (Gaussian, sigma `smooth_mm`) and simplified with the smallest Douglas-Peucker
      tolerance that brings the total vertex count to `max_points` or fewer (capped at `max_tolerance_mm`).
    A tool running off the sheet is closed along the sheet edge, since the mask ends there.
    """
    h, w = mask.shape
    m = mask.astype(np.uint8)
    # Close only: an opening would cut thin but real parts (key chains, wires) off the main body.
    r = max(1, round(cleanup_mm * px_per_mm))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        raise NoObjectError("no foreground object found on the sheet")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (labels == largest).astype(np.uint8)

    contours, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    hierarchy = hierarchy[0]
    outer_idx = max(
        (i for i in range(len(contours)) if hierarchy[i][3] < 0), key=lambda i: cv2.contourArea(contours[i])
    )
    sigma_px = smooth_mm * px_per_mm
    min_hole_px = min_hole_mm2 * px_per_mm**2

    def to_mm(c: np.ndarray) -> np.ndarray:
        pts = c.reshape(-1, 2).astype(np.float64)
        pts = _smooth_closed(pts, sigma_px)
        return (pts + 0.5) / px_per_mm  # pixel centres -> mm

    exterior = to_mm(contours[outer_idx])
    holes = [
        to_mm(contours[i])
        for i in range(len(contours))
        if hierarchy[i][3] == outer_idx and cv2.contourArea(contours[i]) >= min_hole_px and len(contours[i]) >= 4
    ]
    # Clamp to the sheet: smoothing can push edge-following points slightly outside.
    sheet = (w / px_per_mm, h / px_per_mm)
    exterior[:, 0] = np.clip(exterior[:, 0], 0, sheet[0])
    exterior[:, 1] = np.clip(exterior[:, 1], 0, sheet[1])

    poly = _make_valid_polygon(Polygon(exterior, holes))
    poly = simplify_to_budget(poly, max_points, max_tolerance_mm)
    return Silhouette(orient(poly), sheet)


def simplify_to_budget(poly: Polygon, max_points: int = 300, max_tolerance_mm: float = 1.0) -> Polygon:
    """Smallest Douglas-Peucker tolerance (binary search) that yields at most `max_points` vertices."""

    def count(p: Polygon) -> int:
        return len(p.exterior.coords) - 1 + sum(len(r.coords) - 1 for r in p.interiors)

    lo, hi = 0.0, max_tolerance_mm
    best = _make_valid_polygon(poly.simplify(hi, preserve_topology=True))
    if count(best) > max_points:
        return best  # very complex outline: accept more points rather than lose accuracy
    for _ in range(12):
        mid = (lo + hi) / 2
        cand = _make_valid_polygon(poly.simplify(mid, preserve_topology=True))
        if count(cand) <= max_points:
            best, hi = cand, mid
        else:
            lo = mid
    return best


def _smooth_closed(pts: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(pts) < 8:
        return pts
    radius = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.concatenate([pts[-radius:], pts, pts[:radius]])
    return np.stack([np.convolve(padded[:, i], k, mode="valid") for i in range(2)], axis=1)


def _make_valid_polygon(poly: Polygon) -> Polygon:
    """Repair self-intersections; keep the largest polygon if repair splits it."""
    if poly.is_valid:
        return poly
    fixed = shapely.make_valid(poly)
    parts = [p for g in shapely.get_parts(fixed) for p in shapely.get_parts(g) if isinstance(p, Polygon)]
    return max(parts, key=lambda p: p.area)


def silhouette_mask(sil: Silhouette, px_per_mm: float) -> np.ndarray:
    """Rasterise a silhouette back to a boolean mask of the sheet (for previews, PNG export and tests)."""
    w, h = (round(v * px_per_mm) for v in sil.sheet_mm)
    out = np.zeros((h, w), np.uint8)
    ext = np.round(np.asarray(sil.polygon.exterior.coords) * px_per_mm - 0.5).astype(np.int32)
    cv2.fillPoly(out, [ext], 1)
    for ring in sil.polygon.interiors:
        cv2.fillPoly(out, [np.round(np.asarray(ring.coords) * px_per_mm - 0.5).astype(np.int32)], 0)
    return out.astype(bool)

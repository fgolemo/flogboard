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


DEFAULT_SIMPLIFY_MM = 0.5  # max deviation of the simplified outline from the traced one
SIMPLIFY_RANGE_MM = (0.0, 3.0)  # sensible slider range; 0 keeps every traced point


def trace_mask(
    mask: np.ndarray,
    px_per_mm: float,
    *,
    min_hole_mm2: float = 20.0,
    cleanup_mm: float = 0.5,
    smooth_mm: float = 0.3,
) -> Silhouette:
    """Trace a boolean mask of the rectified sheet into a dense, smoothed polygon in mm (one vertex per edge pixel).

    This is the expensive-to-recompute "original" outline; keep it and derive editable versions with `simplify`.
    - Morphological closing (radius `cleanup_mm`) bridges hairline gaps; specks go with the largest-component step.
    - Only the largest connected component is kept (one tool per photo).
    - Holes smaller than `min_hole_mm2` are filled; larger ones (scissor handles) are kept.
    - The outline is smoothed (Gaussian, sigma `smooth_mm`).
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

    return Silhouette(orient(_make_valid_polygon(Polygon(exterior, holes))), sheet)


def simplify(sil: Silhouette, tolerance_mm: float = DEFAULT_SIMPLIFY_MM) -> Silhouette:
    """Drop anchor points: Douglas-Peucker with `tolerance_mm` as the max allowed deviation.

    Straight runs collapse to their end points and gentle curves to a few points; tight curves keep more. Pure
    geometry (milliseconds), so it can back a UI slider without re-running segmentation. Note that on convex curves
    the chords lie up to `tolerance_mm` inside the traced outline.
    """
    lo, hi = SIMPLIFY_RANGE_MM
    tolerance_mm = float(np.clip(tolerance_mm, lo, hi))
    if tolerance_mm == 0:
        return sil
    poly = _make_valid_polygon(sil.polygon.simplify(tolerance_mm, preserve_topology=True))
    return Silhouette(orient(poly), sil.sheet_mm)


def mask_to_silhouette(
    mask: np.ndarray, px_per_mm: float, *, tolerance_mm: float = DEFAULT_SIMPLIFY_MM, **trace_kwargs
) -> Silhouette:
    """`trace_mask` followed by `simplify`."""
    return simplify(trace_mask(mask, px_per_mm, **trace_kwargs), tolerance_mm)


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

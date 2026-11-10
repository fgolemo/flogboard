"""Letter-paper detection and perspective rectification.

Pipeline (classical OpenCV, no model):
1. Downscale, threshold lightness (Otsu) and clean up with morphology to find bright blobs.
2. For each large blob, fit a quadrilateral to its convex hull.
3. Refine each side at full resolution by searching for the strongest bright-to-dark edge along the side normal,
   then fit a robust line per side and intersect neighbouring lines to get sub-pixel corners.
4. Score candidates (rectangularity, edge support, aspect ratio) and keep the best.

All corner arrays are float (4, 2) in original image pixel coordinates, ordered TL, TR, BR, BL.
"""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

LETTER_MM = (215.9, 279.4)  # short side, long side
LETTER_ASPECT = LETTER_MM[1] / LETTER_MM[0]
DEFAULT_PX_PER_MM = 10.0

Orientation = Literal["portrait", "landscape"]

_WORK_SIZE = 1000  # long side of the downscaled working image, px
_MIN_EDGE_CONTRAST = 3.0  # weakest side's median lightness drop per px (0..255 scale) across the sheet edge


class PaperNotFoundError(RuntimeError):
    pass


@dataclass
class PaperDetection:
    corners: np.ndarray  # (4, 2) float64, TL TR BR BL, original image px
    confidence: float  # 0..1
    orientation: Orientation


@dataclass
class RectifiedPaper:
    image: np.ndarray  # warped image, px_per_mm scale
    homography: np.ndarray  # 3x3, original image px -> rectified px
    corners: np.ndarray  # corners used, TL TR BR BL, original image px
    orientation: Orientation
    px_per_mm: float

    @property
    def size_mm(self) -> tuple[float, float]:
        """(width, height) of the rectified sheet in mm."""
        short, long_ = LETTER_MM
        return (short, long_) if self.orientation == "portrait" else (long_, short)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL (image coordinates, y down)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]  # clockwise on screen starting near -180deg (left)
    # Rotate so the first point is the one with smallest x + y (top-left).
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def paper_orientation(corners: np.ndarray) -> Orientation:
    """Portrait if the sheet's vertical sides are longer than its horizontal sides in the photo."""
    tl, tr, br, bl = order_corners(corners)
    horizontal = np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)
    vertical = np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)
    return "portrait" if vertical >= horizontal else "landscape"


def _line_intersection(l1: tuple[np.ndarray, np.ndarray], l2: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    (p1, d1), (p2, d2) = l1, l2
    a = np.array([d1, -d2]).T
    t = np.linalg.solve(a, p2 - p1)
    return p1 + t[0] * d1


def _fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vx, vy, x0, y0 = cv2.fitLine(points.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.array([x0, y0], dtype=np.float64), np.array([vx, vy], dtype=np.float64)


def _hull_to_quad(hull: np.ndarray) -> np.ndarray | None:
    """Reduce a convex hull to 4 vertices with approxPolyDP, searching epsilon."""
    peri = cv2.arcLength(hull, True)
    lo, hi = 0.001, 0.2
    for _ in range(30):
        eps = (lo + hi) / 2
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) > 4:
            lo = eps
        elif len(approx) < 4:
            hi = eps
        else:
            return approx.reshape(4, 2).astype(np.float64)
    return None


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def _candidate_masks(small_bgr: np.ndarray) -> list[np.ndarray]:
    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
    lightness = cv2.GaussianBlur(lab[:, :, 0], (5, 5), 0)
    _, otsu = cv2.threshold(lightness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks = [otsu]
    # Paper is also low in chroma relative to coloured backgrounds; combine lightness with a chroma penalty.
    chroma = np.hypot(lab[:, :, 1].astype(np.float32) - 128, lab[:, :, 2].astype(np.float32) - 128)
    score = cv2.GaussianBlur(np.clip(lab[:, :, 0] - 1.5 * chroma, 0, 255).astype(np.uint8), (5, 5), 0)
    _, otsu2 = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(otsu2)

    cleaned = []
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))  # removes thin grid lines / glare
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))  # fills small dark details
    for m in masks:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close)
        cleaned.append(m)
    return cleaned


def _refine_side(
    gray: np.ndarray, p0: np.ndarray, p1: np.ndarray, inside: np.ndarray, search: float, n: int = 80
) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray, np.ndarray]:
    """Find the bright->dark edge along normals of segment p0-p1 and fit a robust line.

    Returns the fitted line, the edge points found, and per-sample gradient strength.
    """
    d = p1 - p0
    length = np.linalg.norm(d)
    d /= length
    normal = np.array([-d[1], d[0]])
    if np.dot(normal, inside - (p0 + p1) / 2) > 0:
        normal = -normal  # make it point outward
    ts = np.linspace(0.08, 0.92, n) * length
    offsets = np.arange(-search, search + 1, 1.0)
    base = p0[None, :] + ts[:, None] * d[None, :]
    samples = base[:, None, :] + offsets[None, :, None] * normal[None, None, :]
    map_x = samples[:, :, 0].astype(np.float32)
    map_y = samples[:, :, 1].astype(np.float32)
    profile = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    grad = -np.gradient(profile.astype(np.float32), axis=1)  # positive where brightness drops outward
    idx = np.argmax(grad, axis=1)
    strength = grad[np.arange(n), idx]
    # Sub-pixel peak via parabola fit.
    sub = idx.astype(np.float64)
    ok = (idx > 0) & (idx < len(offsets) - 1)
    g0, g1, g2 = (grad[np.arange(n)[ok], idx[ok] + k] for k in (-1, 0, 1))
    denom = g0 - 2 * g1 + g2
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.where(np.abs(denom) > 1e-6, 0.5 * (g0 - g2) / denom, 0.0)
    sub[ok] += np.clip(delta, -0.5, 0.5)
    pts = base + (offsets[0] + sub)[:, None] * normal[None, :]
    keep = strength > 0.25 * np.median(strength[strength > 0]) if np.any(strength > 0) else strength > 0
    line = _fit_line(pts[keep]) if keep.sum() >= 5 else _fit_line(pts)
    return line, pts, strength


def _refine_quad(gray: np.ndarray, quad: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Refine an approximate quad (full-res px) on the gray image.

    Returns corners, edge support (0..1, fraction of samples on the fitted lines) and median edge contrast
    (lightness drop per px).
    """
    quad = order_corners(quad)
    center = quad.mean(axis=0)
    diag = np.linalg.norm(quad[2] - quad[0])
    search = max(6.0, 0.02 * diag)
    lines, supports, contrasts = [], [], []
    for i in range(4):
        p0, p1 = quad[i], quad[(i + 1) % 4]
        line, pts, strength = _refine_side(gray, p0, p1, center, search)
        contrasts.append(np.median(strength))
        # Edge support: fraction of samples that lie close to the fitted line.
        p, d = line
        dist = np.abs((pts[:, 0] - p[0]) * d[1] - (pts[:, 1] - p[1]) * d[0])
        supports.append(np.mean(dist < max(2.0, 0.002 * diag)))
        lines.append(line)
    corners = np.array([_line_intersection(lines[(i - 1) % 4], lines[i]) for i in range(4)])
    return order_corners(corners), float(np.mean(supports)), float(np.min(contrasts))


def _aspect_score(corners: np.ndarray) -> float:
    tl, tr, br, bl = corners
    a = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    b = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    ratio = max(a, b) / max(min(a, b), 1e-6)
    return float(np.exp(-(((ratio - LETTER_ASPECT) / 0.25) ** 2)))


def detect_paper(image: np.ndarray) -> PaperDetection:
    """Detect the letter sheet in a BGR photo.

    Raises PaperNotFoundError if no plausible quadrilateral is found.
    """
    h, w = image.shape[:2]
    scale = _WORK_SIZE / max(h, w)
    small = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    small_area = small.shape[0] * small.shape[1]
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0], (0, 0), 1.5)

    best: PaperDetection | None = None
    for mask in _candidate_masks(small):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
            blob_area = cv2.contourArea(c)
            if not 0.05 * small_area < blob_area < 0.95 * small_area:
                continue
            quad = _hull_to_quad(cv2.convexHull(c))
            if quad is None:
                continue
            quad_area = cv2.contourArea(quad.astype(np.float32))
            if quad_area <= 0:
                continue
            fill = min(blob_area / quad_area, quad_area / blob_area)
            try:
                corners, support, contrast = _refine_quad(gray, quad / scale)
            except np.linalg.LinAlgError:
                continue
            if contrast < _MIN_EDGE_CONTRAST or not cv2.isContourConvex(corners.astype(np.float32)):
                continue
            if (
                np.any(corners < -0.05 * max(h, w))
                or np.any(corners[:, 0] > 1.05 * w)
                or np.any(corners[:, 1] > 1.05 * h)
            ):
                continue
            confidence = fill * support * _aspect_score(corners)
            if best is None or confidence > best.confidence:
                best = PaperDetection(corners, float(confidence), paper_orientation(corners))
    if best is None:
        raise PaperNotFoundError("no letter-sized sheet found in image")
    return best


# ---------------------------------------------------------------------------
# Rectification
# ---------------------------------------------------------------------------


def rectify(
    image: np.ndarray,
    corners: np.ndarray,
    px_per_mm: float = DEFAULT_PX_PER_MM,
    orientation: Orientation | None = None,
) -> RectifiedPaper:
    """Warp the sheet to a fronto-parallel image at px_per_mm.

    `corners` can be detected or user-supplied, in any order. The output keeps the photo's orientation: a sheet that
    appears upright in the photo yields a portrait image (2159 x 2794 px at 10 px/mm).
    """
    corners = order_corners(corners)
    orientation = orientation or paper_orientation(corners)
    short, long_ = LETTER_MM
    w_mm, h_mm = (short, long_) if orientation == "portrait" else (long_, short)
    w_px, h_px = round(w_mm * px_per_mm), round(h_mm * px_per_mm)
    dst = np.array([[0, 0], [w_px, 0], [w_px, h_px], [0, h_px]], dtype=np.float64)
    homography = cv2.getPerspectiveTransform(corners.astype(np.float32), dst.astype(np.float32))
    warped = cv2.warpPerspective(
        image, homography, (w_px, h_px), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return RectifiedPaper(warped, homography, corners, orientation, px_per_mm)


def image_to_paper_mm(points: np.ndarray, rectified: RectifiedPaper) -> np.ndarray:
    """Map original-image pixel points (N, 2) to sheet coordinates in mm (origin top-left of the sheet)."""
    pts = cv2.perspectiveTransform(np.asarray(points, dtype=np.float64).reshape(-1, 1, 2), rectified.homography)
    return pts.reshape(-1, 2) / rectified.px_per_mm

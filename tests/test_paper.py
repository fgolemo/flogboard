import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.signal import find_peaks

from flogboard.vision.imageio import load_image
from flogboard.vision.paper import (
    LETTER_MM,
    PaperNotFoundError,
    detect_paper,
    image_to_paper_mm,
    order_corners,
    paper_orientation,
    rectify,
)

DATA = Path(__file__).parent / "data"
FIXTURES = json.loads((DATA / "paper_corners.json").read_text())["corners"]


# ---------------------------------------------------------------------------
# Synthetic images with exactly known corners
# ---------------------------------------------------------------------------


def _synthetic(corners: np.ndarray, size=(3000, 4000), seed=0) -> np.ndarray:
    """Render a bright sheet with a dark 'tool' on a textured brown background."""
    w, h = size
    rng = np.random.default_rng(seed)
    bg = np.empty((h, w, 3), np.uint8)
    bg[:] = (40, 70, 110)
    stripes = (20 * np.sin(np.arange(w) / 13.0)).astype(np.int16)
    bg = np.clip(bg.astype(np.int16) + stripes[None, :, None], 0, 255).astype(np.uint8)
    # Supersample the sheet for anti-aliased edges.
    ss = 4
    mask = np.zeros((h * ss, w * ss), np.uint8)
    cv2.fillPoly(mask, [np.round(corners * ss).astype(np.int32)], 255, lineType=cv2.LINE_8)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    paper = np.full_like(bg, (235, 238, 240))
    img = (bg * (1 - mask) + paper * mask).astype(np.uint8)
    c = corners.mean(axis=0).astype(int)
    cv2.rectangle(img, tuple(c - [80, 600]), tuple(c + [80, 600]), (25, 25, 25), -1)  # dark tool on the sheet
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


SYNTH_CASES = {
    "portrait_square_on": np.array([[700, 600], [2300, 600], [2300, 2670], [700, 2670]], float),
    "portrait_perspective": np.array([[820, 700], [2240, 650], [2390, 2900], [610, 2850]], float),
    "landscape_rotated": np.array([[400, 1500], [2350, 1100], [2650, 2600], [700, 3000]], float),
}


@pytest.mark.parametrize("name", SYNTH_CASES)
def test_detect_synthetic_corners_subpixel(name):
    truth = SYNTH_CASES[name]
    det = detect_paper(_synthetic(truth))
    err = np.linalg.norm(det.corners - order_corners(truth), axis=1)
    assert err.max() < 1.5, err
    assert det.confidence > 0.8
    assert det.orientation == paper_orientation(truth)


def test_no_paper_raises():
    img = np.full((1000, 800, 3), (40, 70, 110), np.uint8)
    with pytest.raises(PaperNotFoundError):
        detect_paper(img)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def test_order_corners_is_permutation_invariant():
    quad = np.array([[10, 12], [200, 5], [210, 300], [3, 290]], float)
    rng = np.random.default_rng(1)
    for _ in range(10):
        np.testing.assert_array_equal(order_corners(rng.permutation(quad)), quad)


def test_orientation():
    assert paper_orientation(np.array([[0, 0], [100, 0], [100, 130], [0, 130]])) == "portrait"
    assert paper_orientation(np.array([[0, 0], [130, 0], [130, 100], [0, 100]])) == "landscape"


@pytest.mark.parametrize("orientation", ["portrait", "landscape"])
def test_rectify_size_and_mapping(orientation):
    quad = SYNTH_CASES["portrait_perspective"] if orientation == "portrait" else SYNTH_CASES["landscape_rotated"]
    img = _synthetic(quad)
    r = rectify(img, quad[::-1])  # reversed order on purpose: user-supplied corners in any order
    assert r.orientation == orientation
    w_mm, h_mm = r.size_mm
    assert r.image.shape[:2] == (round(h_mm * 10), round(w_mm * 10))
    assert sorted(r.size_mm) == sorted(LETTER_MM)
    mm = image_to_paper_mm(r.corners, r)
    np.testing.assert_allclose(mm, [[0, 0], [w_mm, 0], [w_mm, h_mm], [0, h_mm]], atol=1e-6)


# ---------------------------------------------------------------------------
# Real phone photos
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("filename", sorted(FIXTURES))
def test_fixture_corners_within_2mm(filename):
    truth = np.array(FIXTURES[filename])
    det = detect_paper(load_image(DATA / filename))
    long_side_px = (np.linalg.norm(truth[3] - truth[0]) + np.linalg.norm(truth[2] - truth[1])) / 2
    px_per_mm = long_side_px / LETTER_MM[1]
    err_mm = np.linalg.norm(det.corners - truth, axis=1) / px_per_mm
    assert err_mm.max() < 2.0, err_mm
    assert det.confidence > 0.5


def _grid_spacing_mm(profile: np.ndarray, px_per_mm: float) -> float:
    """Fit a regular spacing to the bright grid lines in a 1D profile."""
    p = profile - np.convolve(profile, np.ones(41) / 41, "same")
    peaks, _ = find_peaks(p, distance=int(15 * px_per_mm), prominence=10)
    peaks = peaks[(peaks > 0) & (peaks < len(p) - 1)]
    sub = peaks + 0.5 * (p[peaks - 1] - p[peaks + 1]) / (p[peaks - 1] - 2 * p[peaks] + p[peaks + 1])
    mm = sub / px_per_mm
    idx = np.round((mm - mm[0]) / 20.0)
    return float(np.polyfit(idx, mm, 1)[0])


@pytest.mark.parametrize("filename", ["20261110_130343.jpg", "20261110_130432.jpg", "20261109_234750.jpg"])
def test_scale_against_cutting_mat_grid(filename):
    """The cutting mat (2 cm grid) is coplanar with the sheet; measured spacing must be within 1%."""
    img = load_image(DATA / filename)
    ppm = 5.0
    r = rectify(img, detect_paper(img).corners, px_per_mm=ppm)
    # Extend the warp to show the mat below the sheet: paper-frame y from 280 to 300 mm, x from -30 to 250 mm.
    shift = np.array([[1, 0, 30 * ppm], [0, 1, -280 * ppm], [0, 0, 1]])
    strip = cv2.warpPerspective(img, shift @ r.homography, (int(280 * ppm), int(10 * ppm)))
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    whiteness = (hsv[:, :, 2].astype(float) - hsv[:, :, 1]).mean(axis=0)
    spacing = _grid_spacing_mm(whiteness, ppm)
    assert abs(spacing / 20.0 - 1) < 0.01, spacing

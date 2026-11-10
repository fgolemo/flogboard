"""2D export of a silhouette: SVG in true millimetres and black-and-white PNG (tool only, no paper)."""

from io import BytesIO
from typing import Literal

import numpy as np
from PIL import Image
from skimage.draw import polygon2mask

from flogboard.vision.contour import Silhouette

Frame = Literal["tight", "sheet"]


def _frame(sil: Silhouette, frame: Frame, margin_mm: float) -> tuple[float, float, float, float]:
    """(x0, y0, width, height) of the exported area in sheet mm."""
    if frame == "sheet":
        w, h = sil.sheet_mm
        return 0.0, 0.0, float(w), float(h)
    x0, y0, x1, y1 = sil.polygon.bounds
    return x0 - margin_mm, y0 - margin_mm, x1 - x0 + 2 * margin_mm, y1 - y0 + 2 * margin_mm


def _rings(sil: Silhouette) -> list[np.ndarray]:
    return [np.asarray(r.coords)[:-1] for r in (sil.polygon.exterior, *sil.polygon.interiors)]


def to_svg(
    sil: Silhouette,
    *,
    frame: Frame = "tight",
    margin_mm: float = 5.0,
    style: Literal["fill", "outline"] = "fill",
    stroke_mm: float = 0.2,
) -> str:
    """SVG whose user units are millimetres (width/height in mm, viewBox in mm), so it prints and imports at 1:1.

    `frame="tight"` crops to the outline plus `margin_mm`; `frame="sheet"` keeps the letter-sheet frame so the
    position on the sheet is preserved. Holes are cut with the even-odd fill rule.
    """
    x0, y0, w, h = _frame(sil, frame, margin_mm)
    d = " ".join("M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in r) + " Z" for r in _rings(sil))
    if style == "fill":
        paint = 'fill="#000" fill-rule="evenodd" stroke="none"'
    else:
        paint = f'fill="none" stroke="#000" stroke-width="{stroke_mm:g}" stroke-linejoin="round"'
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.3f}mm" height="{h:.3f}mm" '
        f'viewBox="{x0:.3f} {y0:.3f} {w:.3f} {h:.3f}">\n'
        f"  <title>FlogBoard silhouette ({sil.area_mm2:.0f} mm²)</title>\n"
        f'  <path d="{d}" {paint}/>\n'
        "</svg>\n"
    )


def to_mask(sil: Silhouette, px_per_mm: float = 10.0, *, frame: Frame = "tight", margin_mm: float = 5.0) -> np.ndarray:
    """Rasterise the silhouette: bool (H, W), True = tool. Pixel (0, 0) covers the frame's top-left corner."""
    x0, y0, w, h = _frame(sil, frame, margin_mm)
    shape = (max(1, round(h * px_per_mm)), max(1, round(w * px_per_mm)))
    # Pixel (i, j) is "tool" if its centre ((j + 0.5, i + 0.5) / px_per_mm from the frame corner) is inside.
    rings_px = [(r - (x0, y0)) * px_per_mm - 0.5 for r in _rings(sil)]
    out = polygon2mask(shape, rings_px[0][:, ::-1])
    for hole in rings_px[1:]:
        out &= ~polygon2mask(shape, hole[:, ::-1])
    return out


def to_png(
    sil: Silhouette,
    px_per_mm: float = 10.0,
    *,
    frame: Frame = "tight",
    margin_mm: float = 5.0,
    invert: bool = False,
) -> bytes:
    """1-bit PNG: black tool on white (or white on black with `invert`). DPI metadata gives the true print size."""
    mask = to_mask(sil, px_per_mm, frame=frame, margin_mm=margin_mm)
    pixels = mask if invert else ~mask  # PIL mode "1": True = white
    img = Image.fromarray(pixels.astype(np.uint8) * 255).convert("1")
    buf = BytesIO()
    dpi = px_per_mm * 25.4
    img.save(buf, format="PNG", dpi=(dpi, dpi), optimize=True)
    return buf.getvalue()

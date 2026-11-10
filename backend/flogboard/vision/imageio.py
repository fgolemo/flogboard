"""Image loading with EXIF orientation and HEIC support."""

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()


def load_image(source: str | Path | bytes) -> np.ndarray:
    """Load a photo as an upright BGR uint8 array (EXIF rotation applied)."""
    fp = BytesIO(source) if isinstance(source, bytes) else source
    with Image.open(fp) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)

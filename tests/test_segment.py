import json
from pathlib import Path

import numpy as np
import pytest

from flogboard.config import get_settings
from flogboard.vision.contour import mask_to_silhouette
from flogboard.vision.imageio import load_image
from flogboard.vision.paper import detect_paper, rectify
from flogboard.vision.segment import Segmenter, _crop_box, select_providers, weights_cached

DATA = Path(__file__).parent / "data"


def test_select_providers():
    assert select_providers("cpu") == ["CPUExecutionProvider"]
    assert select_providers("auto")[-1] == "CPUExecutionProvider"
    with pytest.raises(ValueError):
        select_providers("tpu")


def test_crop_box_grows_and_clips():
    m = np.zeros((1000, 800), bool)
    m[400:500, 300:400] = True
    assert _crop_box(m, 0.15, m.shape) == (285, 385, 415, 515)
    m[:] = False
    m[0:50, 0:50] = True
    assert _crop_box(m, 0.15, m.shape)[:2] == (0, 0)
    assert _crop_box(np.zeros_like(m), 0.15, m.shape) is None
    assert _crop_box(np.ones_like(m), 0.15, m.shape) is None  # fills the sheet: no crop


# ---------------------------------------------------------------------------
# End-to-end on real photos. Needs the model weights; skipped if they are not cached yet
# (run scripts/demo_segment.py once to download them).
# ---------------------------------------------------------------------------

MODEL = get_settings().segmentation_model
HAVE_WEIGHTS = weights_cached()
EXPECTED = json.loads((DATA / "silhouettes.json").read_text())


@pytest.fixture(scope="module")
def segmenter():
    return Segmenter()


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_WEIGHTS, reason=f"{MODEL} weights not downloaded")
@pytest.mark.parametrize("filename", ["20261110_130222.jpg", "20261110_130432.jpg"])
def test_segment_fixture(segmenter, filename):
    """Area and hole count stay close to the visually verified baseline."""
    img = load_image(DATA / filename)
    rect = rectify(img, detect_paper(img).corners)
    sil = mask_to_silhouette(segmenter.segment(rect.image).mask(), rect.px_per_mm)
    expected = EXPECTED[filename]
    assert sil.area_mm2 == pytest.approx(expected["area_mm2"], rel=0.03)
    assert len(sil.polygon.interiors) == expected["holes"]
    assert sil.n_points <= 300

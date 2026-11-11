"""Foreground segmentation of the rectified sheet via rembg (ONNX Runtime).

The model runs at a fixed internal resolution (1024 px for BiRefNet), so a second pass on a crop around the object
roughly doubles the effective resolution at the tool's outline.

Measured on an M4 Pro, CPU (see specs/progress.md, M2): BiRefNet-lite ~4.5 s per pass, peak RSS 5.5-8 GB;
isnet-general-use ~0.5 s, ~3 GB, but noticeably worse outlines (fills holes, includes shadows).
"""

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from flogboard.config import get_settings

_DEVICE_PROVIDERS = {
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    "cpu": ["CPUExecutionProvider"],
}


def select_providers(device: str = "auto") -> list[str]:
    """ONNX Runtime providers for a device name: auto, cuda, coreml or cpu.

    `auto` picks CUDA when available, otherwise CPU. CoreML is opt-in: it runs isnet (~0.3 s) but did not finish
    compiling BiRefNet within 10 minutes.
    """
    available = ort.get_available_providers()
    if device == "auto":
        device = "cuda" if "CUDAExecutionProvider" in available else "cpu"
    if device not in _DEVICE_PROVIDERS:
        raise ValueError(f"unknown device {device!r}, expected one of auto, {', '.join(_DEVICE_PROVIDERS)}")
    providers = [p for p in _DEVICE_PROVIDERS[device] if p in available]
    return providers or ["CPUExecutionProvider"]


def cuda_options() -> dict[str, str]:
    """CUDA provider options that keep GPU memory modest (the GPU may be shared with other services).

    The default arena grows in powers of two and cuDNN's exhaustive algorithm search allocates large workspaces;
    together they held ~6 GB after one BiRefNet run. `FLOGBOARD_GPU_MEM_MB` optionally caps the arena.
    """
    opts = {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC"}
    limit = get_settings().gpu_mem_mb
    if limit:
        opts["gpu_mem_limit"] = str(int(limit * 1024 * 1024))
    return opts


DEFAULT_THRESHOLD = 0.8  # higher than 0.5 to drop the soft alpha BiRefNet gives cast shadows


def weights_cached(model_name: str | None = None, model_dir: str | Path | None = None) -> bool:
    """True if the model's ONNX file is already in the cache (any rembg cache layout)."""
    settings = get_settings()
    name = model_name or settings.segmentation_model
    return any(Path(model_dir or settings.model_dir).rglob(f"{name}.onnx"))


@dataclass
class Segmentation:
    alpha: np.ndarray  # float32 (H, W) in 0..1, same size as the input image
    timings: dict[str, float] = field(default_factory=dict)  # seconds per stage

    def mask(self, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
        return self.alpha >= threshold


class Segmenter:
    """Lazily loaded, thread-safe rembg session."""

    def __init__(self, model_name: str | None = None, device: str | None = None, model_dir: str | None = None):
        settings = get_settings()
        self.model_name = model_name or settings.segmentation_model
        self.device = device or settings.device
        self.model_dir = str(model_dir or settings.model_dir)
        self._session = None
        self._lock = threading.Lock()

    @property
    def session(self):
        with self._lock:
            if self._session is None:
                os.environ["U2NET_HOME"] = self.model_dir  # rembg reads the weights cache dir from here
                from rembg import new_session  # heavy import, keep it lazy

                opts = ort.SessionOptions()
                # Peak RSS is dominated by BiRefNet's activations either way; with the arena and memory pattern off,
                # repeated runs were slightly faster and steadier in our measurements.
                opts.enable_cpu_mem_arena = False
                opts.enable_mem_pattern = False
                providers = [
                    ("CUDAExecutionProvider", cuda_options()) if p == "CUDAExecutionProvider" else p
                    for p in select_providers(self.device)
                ]
                self._session = new_session(self.model_name, sess_opts=opts, providers=providers)
            return self._session

    @property
    def active_providers(self) -> list[str]:
        return self.session.inner_session.get_providers()

    def predict_alpha(self, image_bgr: np.ndarray) -> np.ndarray:
        """Raw model output resized to the input: float32 (H, W) in 0..1."""
        pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        (mask,) = self.session.predict(pil)
        return np.asarray(mask, dtype=np.float32) / 255.0

    def segment(self, image_bgr: np.ndarray, refine: bool = True, margin: float = 0.15) -> Segmentation:
        """Segment the foreground object in a rectified sheet image.

        With `refine`, a second pass runs on a crop around the first-pass object (bounding box grown by `margin` of
        its size on each side), and its result replaces the first pass inside that crop.
        """
        timings: dict[str, float] = {}
        t = time.perf_counter()
        if self._session is None:
            _ = self.session
            timings["load"] = time.perf_counter() - t
            t = time.perf_counter()
        alpha = self.predict_alpha(image_bgr)
        timings["pass1"] = time.perf_counter() - t

        if refine:
            box = _crop_box(alpha >= 0.5, margin, image_bgr.shape[:2])
            if box is not None:
                x0, y0, x1, y1 = box
                t = time.perf_counter()
                crop_alpha = self.predict_alpha(image_bgr[y0:y1, x0:x1])
                timings["pass2"] = time.perf_counter() - t
                refined = np.zeros_like(alpha)
                refined[y0:y1, x0:x1] = crop_alpha
                alpha = refined
        return Segmentation(alpha, timings)


def _crop_box(mask: np.ndarray, margin: float, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Bounding box of the largest component, grown by margin, clipped to the image. None if it would not help."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]
    h_img, w_img = shape
    grow = margin * max(w, h)
    x0, y0 = max(0, int(x - grow)), max(0, int(y - grow))
    x1, y1 = min(w_img, int(x + w + grow)), min(h_img, int(y + h + grow))
    if (x1 - x0) * (y1 - y0) > 0.8 * w_img * h_img:
        return None  # object already fills most of the sheet; a crop gains little resolution
    return x0, y0, x1, y1

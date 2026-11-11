"""Project service: storage layout, photo intake, analysis and model generation jobs.

Files per project (data/projects/<id>/):
    photo.jpg            upright photo (EXIF rotation applied), the input for (re-)analysis
    thumb.jpg            400 px thumbnail for the home screen
    rectified.jpg        the sheet, straightened at 10 px/mm
    alpha.png            segmentation output (8-bit alpha)
    trace_original.json  dense traced outline (reset target and source for offset/simplify)
    holder.3mf, parts.zip, preview.glb   generated model

Jobs run in executors: one worker for analysis (the model is the memory hog), two for CAD. State transitions are
written to the database, so the UI only has to poll the project.
"""

import json
import logging
import re
import shutil
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from flogboard.cad.assemble import assemble
from flogboard.cad.export import arrange, print_parts, write_3mf, write_preview, write_stl_zip
from flogboard.cad.holder import (
    CircleSelection,
    CircleShape,
    HolderError,
    PocketParams,
    RectSelection,
    RectShape,
    ShapesParams,
    build_pocket_holder,
    build_shapes_holder,
)
from flogboard.cad.hooks import JointConfig, PegboardConfig
from flogboard.config import Settings
from flogboard.db import Database
from flogboard.vision.contour import DEFAULT_SIMPLIFY_MM, NoObjectError, Silhouette, trace_mask
from flogboard.vision.edit import EditError, derive, repair
from flogboard.vision.imageio import load_image
from flogboard.vision.paper import PaperNotFoundError, detect_paper, rectify

log = logging.getLogger("flogboard")

ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "HEIF"}
MAX_PIXELS = 50_000_000
ID_RE = re.compile(r"^[0-9a-f]{12}$")
FILES = {"photo.jpg", "thumb.jpg", "rectified.jpg", "alpha.png"}
MODEL_FILES = {"3mf": "holder.3mf", "zip": "parts.zip", "glb": "preview.glb"}


class UserError(ValueError):
    """Something the user can fix; shown in the UI."""


def default_trace_state(original: Silhouette, offset_mm: float = 0.0, tolerance_mm: float = DEFAULT_SIMPLIFY_MM):
    sil = derive(original, offset_mm, tolerance_mm)
    return {"offset_mm": offset_mm, "tolerance_mm": tolerance_mm, "edited": False, "polygon": sil.to_dict()}


class ProjectService:
    def __init__(self, settings: Settings, db: Database, segmenter):
        self.settings = settings
        self.db = db
        self.segmenter = segmenter
        self.analysis_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis")
        self.cad_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cad")
        self.jobs: dict[str, Future] = {}

    # ------------------------------------------------------------------ files

    def dir(self, pid: str) -> Path:
        if not ID_RE.match(pid):
            raise KeyError(pid)
        return self.settings.projects_dir / pid

    def file(self, pid: str, name: str) -> Path:
        if name not in FILES and name not in MODEL_FILES.values():
            raise KeyError(name)
        path = self.dir(pid) / name
        if not path.exists():
            raise KeyError(name)
        return path

    def delete(self, pid: str) -> None:
        self.db.delete(pid)
        shutil.rmtree(self.dir(pid), ignore_errors=True)

    def _clear_model(self, pid: str) -> bool:
        removed = False
        for name in MODEL_FILES.values():
            path = self.dir(pid) / name
            if path.exists():
                path.unlink()
                removed = True
        return removed

    # ------------------------------------------------------------------ photo

    def save_photo(self, pid: str, data: bytes) -> dict[str, Any]:
        try:
            with Image.open(BytesIO(data)) as probe:
                fmt = probe.format
                w, h = probe.size
                probe.verify()
        except Exception as e:  # noqa: BLE001 - any decoder error means "not an image we accept"
            raise UserError("the file is not a readable image") from e
        if fmt not in ALLOWED_FORMATS:
            raise UserError(f"unsupported image type {fmt}; use JPEG, PNG, HEIC or WebP")
        if w * h > MAX_PIXELS:
            raise UserError(f"image too large ({w} x {h} px)")
        img = load_image(data)  # EXIF rotation, HEIC
        d = self.dir(pid)
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / "photo.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        thumb = cv2.resize(
            img, None, fx=400 / max(img.shape[:2]), fy=400 / max(img.shape[:2]), interpolation=cv2.INTER_AREA
        )
        cv2.imwrite(str(d / "thumb.jpg"), thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
        for name in ("rectified.jpg", "alpha.png", "trace_original.json"):
            (d / name).unlink(missing_ok=True)
        self._clear_model(pid)
        photo = {"format": fmt, "width": img.shape[1], "height": img.shape[0], "bytes": len(data)}
        self.db.update(pid, photo=photo, paper=None, trace=None, model=None, step="upload", status="new", error=None)
        return photo

    # --------------------------------------------------------------- analysis

    def start_analysis(self, pid: str, corners: list[list[float]] | None = None) -> None:
        if not (self.dir(pid) / "photo.jpg").exists():
            raise UserError("upload a photo first")
        self.db.update(pid, status="analyzing", error=None)
        self.jobs[pid] = self.analysis_pool.submit(self._analyze, pid, corners)

    def _analyze(self, pid: str, corners: list[list[float]] | None) -> None:
        d = self.dir(pid)
        try:
            img = load_image(d / "photo.jpg")
            if corners is None:
                try:
                    det = detect_paper(img)
                except PaperNotFoundError:
                    h, w = img.shape[:2]
                    guess = [[0.2 * w, 0.2 * h], [0.8 * w, 0.2 * h], [0.8 * w, 0.8 * h], [0.2 * w, 0.8 * h]]
                    paper = {"corners": guess, "confidence": 0.0, "auto": True, "found": False}
                    self.db.update(pid, paper=paper, status="error", error="paper not found: set the corners by hand")
                    return
                quad, paper = det.corners, {"confidence": det.confidence, "auto": True, "found": True}
            else:
                quad, paper = np.asarray(corners, float), {"confidence": None, "auto": False, "found": True}
            rect = rectify(img, quad)
            paper |= {
                "corners": rect.corners.round(2).tolist(),
                "orientation": rect.orientation,
                "sheet_mm": rect.size_mm,
            }
            cv2.imwrite(str(d / "rectified.jpg"), rect.image, [cv2.IMWRITE_JPEG_QUALITY, 90])

            seg = self.segmenter.segment(rect.image)
            cv2.imwrite(str(d / "alpha.png"), (seg.alpha * 255).astype(np.uint8))
            try:
                original = trace_mask(seg.mask(), rect.px_per_mm)
            except NoObjectError:
                self.db.update(pid, paper=paper, status="error", error="no tool found on the paper")
                return
            (d / "trace_original.json").write_text(json.dumps(original.to_dict()))
            self._clear_model(pid)
            paper["timings"] = {k: round(v, 2) for k, v in seg.timings.items()}
            self.db.update(
                pid,
                paper=paper,
                trace=default_trace_state(original),
                model=None,
                status="ready",
                step="trace",
                error=None,
            )
        except Exception as e:  # noqa: BLE001 - report any failure to the UI instead of losing the job
            log.error("analysis of %s failed: %s", pid, traceback.format_exc())
            self.db.update(pid, status="error", error=f"analysis failed: {e}")

    # ------------------------------------------------------------------ trace

    def original(self, pid: str) -> Silhouette:
        path = self.dir(pid) / "trace_original.json"
        if not path.exists():
            raise UserError("the photo has not been analysed yet")
        return Silhouette.from_dict(json.loads(path.read_text()))

    def silhouette(self, pid: str) -> Silhouette:
        trace = self.db.get(pid)["trace"]
        if not trace:
            raise UserError("the photo has not been analysed yet")
        return Silhouette.from_dict(trace["polygon"])

    def set_trace(self, pid: str, offset_mm: float, tolerance_mm: float, polygon: dict | None) -> dict[str, Any]:
        original = self.original(pid)
        if polygon is None:
            state = default_trace_state(original, offset_mm, tolerance_mm)
        else:
            try:
                sil = Silhouette(Polygon(polygon["exterior"], polygon.get("holes", [])), original.sheet_mm)
                sil = repair(sil)
            except (EditError, ValueError, KeyError, TypeError) as e:
                raise UserError(f"invalid outline: {e}") from e
            state = {"offset_mm": offset_mm, "tolerance_mm": tolerance_mm, "edited": True, "polygon": sil.to_dict()}
        invalidated = self._clear_model(pid)
        project = self.db.get(pid)
        status = "ready" if project["status"] in ("generated", "error") else project["status"]
        self.db.update(pid, trace=state, model=None, status=status, error=None)
        return {"trace": state, "invalidated": ["model"] if invalidated else []}

    # ------------------------------------------------------------------ mount

    def set_mount(self, pid: str, mount: dict[str, Any]) -> dict[str, Any]:
        invalidated = self._clear_model(pid)
        project = self.db.get(pid)
        status = "ready" if project["status"] in ("generated", "error") and project["trace"] else project["status"]
        self.db.update(pid, mount=mount, model=None, step="mount", status=status, error=None)
        return {"mount": mount, "invalidated": ["model"] if invalidated else []}

    def start_generate(self, pid: str) -> None:
        project = self.db.get(pid)
        if not project["trace"]:
            raise UserError("trace the tool first")
        if not project["mount"]:
            raise UserError("set up the mount first")
        if project["status"] in ("analyzing", "generating"):
            raise UserError(f"busy ({project['status']})")
        self.db.update(pid, status="generating", error=None)
        self.jobs[pid] = self.cad_pool.submit(self._generate, pid)

    def _generate(self, pid: str) -> None:
        import time

        t0 = time.perf_counter()
        try:
            project = self.db.get(pid)
            m = project["mount"]
            pb = PegboardConfig(**m.get("pegboard", {}))
            jc = JointConfig()
            if m["mode"] == "pocket":
                s = m["selection"]
                if s["kind"] == "circle":
                    sel = CircleSelection(s["cx"], s["cy"], s["r"], s.get("rotation_deg", 0.0))
                else:
                    sel = RectSelection(
                        s["cx"], s["cy"], s["w"], s["h"], s.get("rotation_deg", 0.0), s.get("corner_radius", 3.0)
                    )
                params = PocketParams(
                    depth=m["depth"],
                    floor=m["floor"],
                    clearance=m["clearance"],
                    recess=m["recess"],
                    recess_drop=m["recess_drop"],
                )
                holder = build_pocket_holder(self.silhouette(pid).polygon, sel, params)
            else:
                shapes = [
                    CircleShape(s["cx"], s["cy"], s["r"])
                    if s["kind"] == "circle"
                    else RectShape(s["cx"], s["cy"], s["w"], s["h"], s.get("angle_deg", 0.0))
                    for s in m["shapes"]
                ]
                holder = build_shapes_holder(
                    shapes,
                    ShapesParams(peg_length=m["depth"], plate=m["floor"], rotation_deg=m.get("rotation_deg", 0.0)),
                )
            asm = assemble(holder, pb, jc, m.get("max_hooks", 2))
            include_hooks = m.get("include_hooks", True)
            parts = arrange(print_parts(asm, include_hooks))
            d = self.dir(pid)
            write_3mf(d / MODEL_FILES["3mf"], parts)
            write_stl_zip(d / MODEL_FILES["zip"], parts)
            write_preview(d / MODEL_FILES["glb"], asm, include_hooks=True)
            bb = asm.holder.bounding_box()
            model = {
                "hooks": asm.hook_count,
                "include_hooks": include_hooks,
                "hook_positions": [[round(x, 2), round(y, 2)] for x, y in asm.hook_positions],
                "size_mm": [round(bb.size.X, 1), round(bb.size.Y, 1), round(bb.size.Z, 1)],
                "volume_cm3": round(asm.holder.volume / 1000, 1),
                "seconds": round(time.perf_counter() - t0, 2),
                "info": {k: v for k, v in asm.info.items() if isinstance(v, (int, float, str, bool, dict))},
            }
            self.db.update(pid, model=model, status="generated", step="download", error=None)
        except (HolderError, ValueError) as e:
            self.db.update(pid, status="error", error=str(e))
        except Exception as e:  # noqa: BLE001
            log.error("generation for %s failed: %s", pid, traceback.format_exc())
            self.db.update(pid, status="error", error=f"model generation failed: {e}")

    def wait(self, pid: str, timeout: float | None = None) -> None:
        """Block until the project's current job is done (used by tests and scripts)."""
        job = self.jobs.get(pid)
        if job is not None:
            job.result(timeout=timeout)

    def shutdown(self) -> None:
        self.analysis_pool.shutdown(wait=False, cancel_futures=True)
        self.cad_pool.shutdown(wait=False, cancel_futures=True)

"""Project endpoints (all require the session cookie)."""

from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, model_validator

from flogboard.api.projects import MODEL_FILES, ProjectService, UserError
from flogboard.cad.hooks import PegboardConfig, hook_solid
from flogboard.cad.mesh import stl_bytes
from flogboard.db import NotFoundError
from flogboard.vision.contour import DEFAULT_SIMPLIFY_MM, SIMPLIFY_RANGE_MM
from flogboard.vision.export2d import to_png, to_svg

# ---------------------------------------------------------------------------- schemas


class ProjectCreate(BaseModel):
    name: str = Field("Untitled", min_length=1, max_length=120)


class ProjectPatch(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=120)
    step: Literal["upload", "trace", "mount", "download"] | None = None


class AnalyzeRequest(BaseModel):
    corners: list[list[float]] | None = Field(None, description="4 paper corners in photo px, any order")

    @model_validator(mode="after")
    def _four(self):
        if self.corners is not None and (len(self.corners) != 4 or any(len(c) != 2 for c in self.corners)):
            raise ValueError("corners must be 4 [x, y] pairs")
        return self


class PolygonIn(BaseModel):
    exterior: list[list[float]] = Field(min_length=3)
    holes: list[list[list[float]]] = []
    sheet_mm: list[float] | None = None


class TraceUpdate(BaseModel):
    offset_mm: float = Field(0.0, ge=-20, le=20)
    tolerance_mm: float = Field(DEFAULT_SIMPLIFY_MM, ge=SIMPLIFY_RANGE_MM[0], le=SIMPLIFY_RANGE_MM[1])
    polygon: PolygonIn | None = Field(None, description="edited outline; omit to derive from the traced original")


class SelectionIn(BaseModel):
    kind: Literal["rect", "circle"]
    cx: float
    cy: float
    w: float | None = Field(None, gt=5, le=250)
    h: float | None = Field(None, gt=5, le=250)
    r: float | None = Field(None, gt=3, le=125)
    rotation_deg: float = 0.0
    corner_radius: float = Field(3.0, ge=0, le=50)

    @model_validator(mode="after")
    def _dims(self):
        if self.kind == "rect" and (self.w is None or self.h is None):
            raise ValueError("a rectangle needs w and h")
        if self.kind == "circle" and self.r is None:
            raise ValueError("a circle needs r")
        return self


class ShapeIn(BaseModel):
    kind: Literal["rect", "circle"]
    cx: float
    cy: float
    w: float | None = Field(None, gt=0.5, le=200)
    h: float | None = Field(None, gt=0.5, le=200)
    r: float | None = Field(None, gt=0.5, le=100)
    angle_deg: float = 0.0

    @model_validator(mode="after")
    def _dims(self):
        if self.kind == "rect" and (self.w is None or self.h is None):
            raise ValueError("a rectangle needs w and h")
        if self.kind == "circle" and self.r is None:
            raise ValueError("a circle needs r")
        return self


class PegboardIn(BaseModel):
    hole_d: float = Field(6.35, ge=4, le=10)
    board_t: float = Field(4.76, ge=2, le=8)
    pitch: float = Field(25.4, ge=15, le=50)


class MountIn(BaseModel):
    mode: Literal["pocket", "shapes"] = "pocket"
    selection: SelectionIn | None = None
    shapes: list[ShapeIn] = []
    rotation_deg: float = 0.0  # shapes mode (pocket mode carries it in the selection)
    depth: float = Field(15.0, ge=1, le=50)
    floor: float = Field(2.0, ge=0.6, le=10)
    clearance: float = Field(0.5, ge=0, le=5)
    recess: bool = False
    recess_drop: float = Field(3.0, ge=0.5, le=15)
    include_hooks: bool = True
    max_hooks: int = Field(2, ge=1, le=8)
    hook_offset: tuple[float, float] = Field((0.0, 0.0), description="move the hook grid (mm, mount frame, y up)")
    pegboard: PegboardIn = PegboardIn()

    @model_validator(mode="after")
    def _mode(self):
        if any(abs(v) > 250 for v in self.hook_offset):
            raise ValueError("hook_offset must be within ±250 mm")
        if self.mode == "pocket" and self.selection is None:
            raise ValueError("pocket mode needs a selection")
        if self.mode == "shapes" and not self.shapes:
            raise ValueError("shapes mode needs at least one shape")
        return self


# ---------------------------------------------------------------------------- helpers


def summary(p: dict) -> dict:
    return {
        "id": p["id"],
        "name": p["name"],
        "step": p["step"],
        "status": p["status"],
        "error": p["error"],
        "created_at": p["created_at"],
        "updated_at": p["updated_at"],
        "has_photo": p["photo"] is not None,
        "thumbnail": f"/api/projects/{p['id']}/files/thumb.jpg" if p["photo"] else None,
    }


def detail(p: dict) -> dict:
    return summary(p) | {k: p[k] for k in ("photo", "paper", "trace", "mount", "model")}


@lru_cache(maxsize=16)
def _hook_stl(pb: PegboardConfig) -> bytes:
    return stl_bytes(hook_solid(pb), 0.02, 0.1)


# ---------------------------------------------------------------------------- routes


def router(svc: ProjectService) -> APIRouter:
    r = APIRouter(prefix="/api", tags=["projects"])
    db = svc.db

    def get(pid: str) -> dict:
        try:
            svc.dir(pid)
            return db.get(pid)
        except (KeyError, NotFoundError) as e:
            raise HTTPException(404, "project not found") from e

    def user_error(fn, *args, **kw):
        try:
            return fn(*args, **kw)
        except UserError as e:
            raise HTTPException(409, str(e)) from e

    @r.get("/projects")
    def list_projects():
        return [summary(p) for p in db.list()]

    @r.post("/projects", status_code=201)
    def create_project(body: ProjectCreate):
        return detail(db.create(body.name))

    @r.get("/projects/{pid}")
    def get_project(pid: str):
        return detail(get(pid))

    @r.patch("/projects/{pid}")
    def patch_project(pid: str, body: ProjectPatch):
        get(pid)
        fields = body.model_dump(exclude_none=True)
        return detail(db.update(pid, **fields) if fields else db.get(pid))

    @r.delete("/projects/{pid}", status_code=204)
    def delete_project(pid: str):
        get(pid)
        svc.delete(pid)

    @r.post("/projects/{pid}/photo", status_code=202)
    async def upload_photo(pid: str, file: UploadFile, request: Request):
        get(pid)
        limit = int(svc.settings.max_upload_mb * 1024 * 1024)
        if int(request.headers.get("content-length") or 0) > limit + 64 * 1024:
            raise HTTPException(413, f"file larger than {svc.settings.max_upload_mb:g} MB")
        chunks, size = [], 0
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"file larger than {svc.settings.max_upload_mb:g} MB")
            chunks.append(chunk)
        try:
            svc.save_photo(pid, b"".join(chunks))
        except UserError as e:
            raise HTTPException(415, str(e)) from e
        user_error(svc.start_analysis, pid)
        return detail(db.get(pid))

    @r.post("/projects/{pid}/analyze", status_code=202)
    def analyze(pid: str, body: AnalyzeRequest):
        project = get(pid)
        if project["status"] in ("analyzing", "generating"):
            raise HTTPException(409, f"busy ({project['status']})")
        user_error(svc.start_analysis, pid, body.corners)
        return detail(db.get(pid)) | {"invalidated": ["trace", "model"]}

    @r.get("/projects/{pid}/files/{name}")
    def get_file(pid: str, name: str):
        get(pid)
        try:
            return FileResponse(svc.file(pid, name))
        except KeyError as e:
            raise HTTPException(404, "file not found") from e

    @r.get("/projects/{pid}/trace")
    def get_trace(pid: str, include_original: bool = False):
        p = get(pid)
        if not p["trace"]:
            raise HTTPException(409, "the photo has not been analysed yet")
        out = {"trace": p["trace"], "paper": p["paper"]}
        if include_original:
            out["original"] = svc.original(pid).to_dict()
        return out

    @r.put("/projects/{pid}/trace")
    def put_trace(pid: str, body: TraceUpdate):
        get(pid)
        poly = body.polygon.model_dump() if body.polygon else None
        return user_error(svc.set_trace, pid, body.offset_mm, body.tolerance_mm, poly)

    @r.post("/projects/{pid}/trace/reset")
    def reset_trace(pid: str):
        get(pid)
        return user_error(svc.set_trace, pid, 0.0, DEFAULT_SIMPLIFY_MM, None)

    @r.get("/projects/{pid}/export.svg")
    def export_svg(
        pid: str,
        frame: Literal["tight", "sheet"] = "tight",
        style: Literal["fill", "outline"] = "fill",
    ):
        p = get(pid)
        sil = user_error(svc.silhouette, pid)
        return Response(
            to_svg(sil, frame=frame, style=style),
            media_type="image/svg+xml",
            headers={"Content-Disposition": f'attachment; filename="{_safe(p["name"])}.svg"'},
        )

    @r.get("/projects/{pid}/export.png")
    def export_png(
        pid: str,
        frame: Literal["tight", "sheet"] = "tight",
        px_per_mm: float = Query(10.0, ge=1, le=40),
    ):
        p = get(pid)
        sil = user_error(svc.silhouette, pid)
        return Response(
            to_png(sil, px_per_mm, frame=frame),
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{_safe(p["name"])}.png"'},
        )

    @r.put("/projects/{pid}/mount")
    def put_mount(pid: str, body: MountIn):
        get(pid)
        return user_error(svc.set_mount, pid, body.model_dump())

    @r.post("/projects/{pid}/mount/layout")
    def mount_layout(pid: str, body: MountIn):
        get(pid)
        return user_error(svc.layout, pid, body.model_dump())

    @r.post("/projects/{pid}/generate", status_code=202)
    def generate(pid: str):
        get(pid)
        user_error(svc.start_generate, pid)
        return detail(db.get(pid))

    @r.get("/projects/{pid}/download/{kind}")
    def download(pid: str, kind: Literal["3mf", "zip"]):
        p = get(pid)
        try:
            path = svc.file(pid, MODEL_FILES[kind])
        except KeyError as e:
            raise HTTPException(404, "no model generated yet") from e
        return FileResponse(path, filename=f"{_safe(p['name'])}.{kind}")

    @r.get("/projects/{pid}/preview.glb")
    def preview(pid: str):
        get(pid)
        try:
            return FileResponse(svc.file(pid, MODEL_FILES["glb"]), media_type="model/gltf-binary")
        except KeyError as e:
            raise HTTPException(404, "no model generated yet") from e

    @r.get("/hook.stl")
    def hook_stl(
        hole_d: float = Query(6.35, ge=4, le=10),
        board_t: float = Query(4.76, ge=2, le=8),
        pitch: float = Query(25.4, ge=15, le=50),
    ):
        try:
            data = _hook_stl(PegboardConfig(hole_d, board_t, pitch))
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return Response(
            data, media_type="model/stl", headers={"Content-Disposition": 'attachment; filename="hook.stl"'}
        )

    return r


def _safe(name: str) -> str:
    keep = "".join(c if c.isalnum() or c in "-_ " else "_" for c in name).strip()
    return keep or "flogboard"

"""FastAPI application factory.

Run (development):
    FLOGBOARD_PASSWORD=dev uvicorn --factory flogboard.api.app:create_app --reload

The segmentation model is loaded once, in a background thread at startup, so the server answers immediately; the
first analysis waits for it. If the frontend has been built (frontend/dist), it is served at /.
"""

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from flogboard import __version__
from flogboard.api import auth as auth_mod
from flogboard.api import routes_projects
from flogboard.api.projects import ProjectService
from flogboard.config import REPO_ROOT, Settings, get_settings
from flogboard.db import Database

log = logging.getLogger("flogboard")


def create_app(settings: Settings | None = None, segmenter=None, warm_model: bool = True) -> FastAPI:
    settings = settings or get_settings()
    settings.projects_dir.mkdir(parents=True, exist_ok=True)
    auth = auth_mod.Auth(settings)
    db = Database(settings.db_path)
    if segmenter is None:
        from flogboard.vision.segment import Segmenter

        segmenter = Segmenter(settings.segmentation_model, settings.device, settings.model_dir)
    svc = ProjectService(settings, db, segmenter)
    model_state = {"ready": False, "error": None, "providers": None}

    def warm() -> None:
        try:
            _ = segmenter.session
            providers = getattr(segmenter, "active_providers", None)
            model_state["providers"] = providers
            if settings.device == "cuda" and providers and "CUDAExecutionProvider" not in providers:
                # ONNX Runtime silently falls back to the CPU when the CUDA libraries don't match; make it visible.
                model_state["error"] = "CUDA was requested but the model runs on the CPU (see the server log)"
                log.error(model_state["error"])
            model_state["ready"] = True
        except Exception as e:  # noqa: BLE001
            model_state["error"] = str(e)
            log.error("could not load the segmentation model: %s", e)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        n = db.reset_interrupted()
        if n:
            log.warning("marked %d interrupted job(s) as failed", n)
        if warm_model:
            threading.Thread(target=warm, name="model-warmup", daemon=True).start()
        else:
            model_state["ready"] = True
        yield
        svc.shutdown()

    app = FastAPI(title="FlogBoard", version=__version__, lifespan=lifespan)
    app.state.settings, app.state.db, app.state.service = settings, db, svc
    app.add_middleware(auth_mod.AuthMiddleware, auth=auth)
    app.include_router(auth_mod.router(auth))
    app.include_router(routes_projects.router(svc))

    @app.get("/api/health")
    def health():
        return {
            "ok": True,
            "version": __version__,
            "model": getattr(segmenter, "model_name", None),
            "model_ready": model_state["ready"],
            "model_error": model_state["error"],
            "providers": model_state["providers"],  # e.g. ["CUDAExecutionProvider", "CPUExecutionProvider"]
        }

    dist = REPO_ROOT / "frontend" / "dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app

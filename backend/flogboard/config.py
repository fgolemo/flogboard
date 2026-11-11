"""Runtime configuration from environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("FLOGBOARD_DATA_DIR", str(REPO_ROOT / "data"))))
    password: str | None = field(default_factory=lambda: _env("FLOGBOARD_PASSWORD"))
    segmentation_model: str = field(default_factory=lambda: _env("FLOGBOARD_MODEL", "birefnet-general-lite"))
    # Inference device: auto (CUDA if available, else CPU), cuda, coreml, cpu.
    device: str = field(default_factory=lambda: _env("FLOGBOARD_DEVICE", "auto"))
    # Model weights cache (rembg's U2NET_HOME).
    model_dir: Path = field(default_factory=lambda: Path(_env("FLOGBOARD_MODEL_DIR", "~/.u2net")).expanduser())
    # Optional cap for ONNX Runtime's CUDA memory arena (MB); 0 = no cap.
    gpu_mem_mb: float = field(default_factory=lambda: float(_env("FLOGBOARD_GPU_MEM_MB", "0")))
    max_upload_mb: float = field(default_factory=lambda: float(_env("FLOGBOARD_MAX_UPLOAD_MB", "25")))
    session_days: float = field(default_factory=lambda: float(_env("FLOGBOARD_SESSION_DAYS", "7")))
    # Set to 1 behind HTTPS so the session cookie is only sent over TLS.
    secure_cookie: bool = field(default_factory=lambda: _env("FLOGBOARD_SECURE_COOKIE", "0") == "1")

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "flogboard.db"


def get_settings() -> Settings:
    return Settings()

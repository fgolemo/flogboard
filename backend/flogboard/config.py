"""Runtime configuration from environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("FLOGBOARD_DATA_DIR", REPO_ROOT / "data")))
    password: str | None = field(default_factory=lambda: os.environ.get("FLOGBOARD_PASSWORD"))
    segmentation_model: str = field(default_factory=lambda: os.environ.get("FLOGBOARD_MODEL", "birefnet-general-lite"))
    # Inference device: auto (CUDA if available, else CPU), cuda, coreml, cpu.
    device: str = field(default_factory=lambda: os.environ.get("FLOGBOARD_DEVICE", "auto"))
    # Model weights cache (rembg's U2NET_HOME).
    model_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("FLOGBOARD_MODEL_DIR", Path.home() / ".u2net")).expanduser()
    )


def get_settings() -> Settings:
    return Settings()

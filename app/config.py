"""Central configuration, driven by environment variables.

Every setting has a sensible default so the app runs with zero configuration
(`docker compose up`). Model choices default to ``auto``: large models when a
CUDA GPU is present, small/fast models on CPU-only machines.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT_DIR / "data"))))
    weights_dir: Path = field(default_factory=lambda: Path(_env("WEIGHTS_DIR", str(ROOT_DIR / "weights"))))
    frontend_dir: Path = ROOT_DIR / "frontend"

    # "auto" | "cpu" | "cuda" | "cuda:0" ...
    device: str = field(default_factory=lambda: _env("DEVICE", "auto"))

    # Model weights; "auto" picks by device (see app/ai/registry.py).
    detector_model: str = field(default_factory=lambda: _env("DETECTOR_MODEL", "auto"))
    open_vocab_model: str = field(default_factory=lambda: _env("OPEN_VOCAB_MODEL", "auto"))
    segmenter_model: str = field(default_factory=lambda: _env("SEGMENTER_MODEL", "auto"))
    visual_prompt_model: str = field(default_factory=lambda: _env("VISUAL_PROMPT_MODEL", "auto"))

    # Load models at startup instead of on first request.
    preload_models: bool = field(default_factory=lambda: _env("PRELOAD_MODELS", "0") == "1")

    # Optional shared secret for running behind a public tunnel. When set, every request needs it
    # (once as ?key=..., then remembered in a cookie). Empty = no check (local use, tests).
    access_key: str = field(default_factory=lambda: _env("ACCESS_KEY", ""))

    max_upload_mb: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_MB", "50")))
    thumbnail_size: int = 256

    @property
    def db_path(self) -> Path:
        return self.data_dir / "annotator.db"

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def finetune_dir(self) -> Path:
        return self.data_dir / "finetune"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.weights_dir, self.projects_dir, self.finetune_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()

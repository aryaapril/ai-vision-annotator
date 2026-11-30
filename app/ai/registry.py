"""Model registry: device selection, default weights and lazy, thread-safe loading.

Models are expensive to load (seconds) but cheap to run, so each one is loaded
exactly once per process and shared by all requests. Each model has its own
lock because Ultralytics predictors keep per-call state (e.g. the
open-vocabulary class list or the cached SAM image embedding).
"""
from __future__ import annotations

import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable, TypeVar

from ..config import settings

log = logging.getLogger(__name__)
T = TypeVar("T")

# (gpu default, cpu default). Rationale is documented in docs/report notes.
DEFAULTS = {
    "detector": ("yolo11x.pt", "yolo11s.pt"),
    "open_vocab": ("yolov8x-worldv2.pt", "yolov8s-worldv2.pt"),
    "segmenter": ("sam2.1_l.pt", "mobile_sam.pt"),
    "visual_prompt": ("yoloe-11l-seg.pt", "yoloe-11s-seg.pt"),
}

_device: str | None = None
_lock = threading.Lock()
_instances: dict[str, object] = {}
_finetuned: "OrderedDict[str, object]" = OrderedDict()
_MAX_FINETUNED = 3


def device() -> str:
    """Resolve the inference device once ("cuda:0" if available, else "cpu")."""
    global _device
    if _device is None:
        want = settings.device.lower()
        if want == "auto":
            try:
                import torch

                _device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except Exception:  # pragma: no cover
                _device = "cpu"
        else:
            _device = "cuda:0" if want == "cuda" else want
        log.info("inference device: %s", _device)
    return _device


def is_gpu() -> bool:
    return device().startswith("cuda")


def weights_name(kind: str) -> str:
    configured = {
        "detector": settings.detector_model,
        "open_vocab": settings.open_vocab_model,
        "segmenter": settings.segmenter_model,
        "visual_prompt": settings.visual_prompt_model,
    }[kind]
    if configured and configured != "auto":
        return configured
    gpu, cpu = DEFAULTS[kind]
    return gpu if is_gpu() else cpu


def weights_path(name: str) -> str:
    """Absolute path in the weights dir; Ultralytics downloads known assets there."""
    p = Path(name)
    if p.is_absolute() or p.exists():
        return str(p)
    settings.weights_dir.mkdir(parents=True, exist_ok=True)
    return str(settings.weights_dir / name)


def get_or_create(key: str, factory: Callable[[], T]) -> T:
    inst = _instances.get(key)
    if inst is None:
        with _lock:
            inst = _instances.get(key)
            if inst is None:
                log.info("loading model %s ...", key)
                inst = factory()
                _instances[key] = inst
    return inst  # type: ignore[return-value]


def get_finetuned(path: str, factory: Callable[[], T]) -> T:
    # Keyed by path *and* file version: a retrained or new model at the same path is never served from cache.
    st = os.stat(path)
    key = f"{path}|{st.st_mtime_ns}|{st.st_size}"
    with _lock:
        if key in _finetuned:
            _finetuned.move_to_end(key)
            return _finetuned[key]  # type: ignore[return-value]
        inst = factory()
        _finetuned[key] = inst
        while len(_finetuned) > _MAX_FINETUNED:
            _finetuned.popitem(last=False)
        return inst


def forget_finetuned(folder) -> None:
    """Unload cached fine-tuned models stored under `folder` (a deleted project's runs)."""
    prefix = str(Path(folder))
    with _lock:
        for key in [k for k in _finetuned if k.split("|")[0].startswith(prefix)]:
            del _finetuned[key]


def loaded() -> list[str]:
    return sorted(_instances) + [f"finetuned:{Path(p).parent.parent.name}" for p in _finetuned]


# Convenience accessors (imported lazily to keep startup fast) ----------------
def detector():
    from .detector import Detector

    name = weights_name("detector")
    return get_or_create(f"detector:{name}", lambda: Detector(weights_path(name), device()))


def open_vocab():
    from .detector import OpenVocabDetector

    name = weights_name("open_vocab")
    return get_or_create(f"open_vocab:{name}", lambda: OpenVocabDetector(weights_path(name), device()))


def segmenter():
    from .segmenter import Segmenter

    name = weights_name("segmenter")
    return get_or_create(f"segmenter:{name}", lambda: Segmenter(weights_path(name), device()))


def visual_prompt():
    from .visual_prompt import VisualPromptDetector

    name = weights_name("visual_prompt")
    return get_or_create(f"visual_prompt:{name}", lambda: VisualPromptDetector(weights_path(name), device()))


def finetuned(path: str):
    from .detector import Detector

    return get_finetuned(path, lambda: Detector(path, device()))

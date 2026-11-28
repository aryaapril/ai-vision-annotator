"""Human-in-the-loop fine-tuning.

The images the user has verified ("done") form a small labelled dataset. A
COCO-pretrained YOLO11 is fine-tuned on it in a background thread (transfer
learning: the backbone keeps its generic features, the head is re-learned for
the project's classes). When finished, the project automatically switches to
the fine-tuned model, so the suggestions on the remaining images improve.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.orm import Session

from ..ai import registry
from ..config import settings
from ..db import FinetuneRun, Image, Project, session_scope
from ..geometry import clip_xywh
from ..schemas import FinetuneRequest
from .export import image_path

log = logging.getLogger(__name__)

MIN_IMAGES = 8
# Few-shot rule: with little data, keep the COCO-pretrained backbone fixed and
# only adapt neck + head (fewer trainable weights -> less overfitting). The
# threshold and the effect are measured in eval/finetune_curve.py (--freeze 0 10).
BACKBONE_LAYERS = 10  # YOLO11: layers 0-9 are the backbone, 10+ neck and head
FREEZE_BELOW = 50
_running = threading.Event()


def auto_freeze(num_images: int) -> int:
    return BACKBONE_LAYERS if num_images < FREEZE_BELOW else 0


class FinetuneError(RuntimeError):
    pass


def is_running() -> bool:
    return _running.is_set()


def _split(img: Image) -> str:
    """Deterministic ~80/20 split so re-runs see the same validation images."""
    h = int(hashlib.md5(f"{img.id}:{img.original_name}".encode()).hexdigest(), 16)
    return "val" if h % 5 == 0 else "train"


def build_dataset(project: Project, root: Path) -> tuple[Path, int]:
    """Write a YOLO dataset of the project's *done* images. Returns (yaml, n)."""
    idx = {c.id: i for i, c in enumerate(project.classes)}
    imgs = [i for i in project.images if i.status == "done"]
    if len(imgs) < MIN_IMAGES:
        raise FinetuneError(f"need at least {MIN_IMAGES} images marked 'done' (have {len(imgs)})")
    splits = {i.id: _split(i) for i in imgs}
    if not any(s == "val" for s in splits.values()):
        splits[imgs[-1].id] = "val"
    if not any(s == "train" for s in splits.values()):
        splits[imgs[0].id] = "train"
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for img in imgs:
        split = splits[img.id]
        src = image_path(img)
        dst = root / "images" / split / src.name
        try:
            os.link(src, dst)  # hard link: no extra disk space
        except OSError:
            shutil.copy2(src, dst)
        lines = []
        for a in img.annotations:
            if a.status != "accepted" or a.class_id not in idx:
                continue
            x, y, w, h = clip_xywh(a.bbox, img.width, img.height)
            if w < 1 or h < 1:
                continue
            lines.append(
                f"{idx[a.class_id]} {(x + w / 2) / img.width:.6f} {(y + h / 2) / img.height:.6f} "
                f"{w / img.width:.6f} {h / img.height:.6f}"
            )
        (root / "labels" / split / (src.stem + ".txt")).write_text("\n".join(lines))
    names = "\n".join(f"  {i}: {c.name!r}" for i, c in enumerate(project.classes))
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    return yaml, len(imgs)


def start(db: Session, project: Project, req: FinetuneRequest) -> FinetuneRun:
    if _running.is_set():
        raise FinetuneError("a fine-tuning job is already running")
    if not project.classes:
        raise FinetuneError("project has no classes")
    base = req.base_model or registry.weights_name("detector")
    run = FinetuneRun(project_id=project.id, base_model=base, epochs=req.epochs, status="queued")
    db.add(run)
    db.commit()
    run_dir = settings.finetune_dir / f"project_{project.id}" / f"run_{run.id}"
    try:
        yaml, n = build_dataset(project, run_dir / "dataset")
    except FinetuneError as e:
        run.status, run.message = "failed", str(e)
        run.finished_at = datetime.now(timezone.utc)
        db.commit()
        raise
    run.num_images = n
    run.freeze = req.freeze if req.freeze is not None else auto_freeze(n)
    db.commit()
    _running.set()
    t = threading.Thread(
        target=_train,
        args=(run.id, project.id, str(yaml), str(run_dir), base, req.epochs, req.imgsz, run.freeze),
        daemon=True,
    )
    t.start()
    return run


def _train(run_id: int, project_id: int, yaml: str, run_dir: str, base: str, epochs: int, imgsz: int,
           freeze: int = 0) -> None:
    db = session_scope()
    run = db.get(FinetuneRun, run_id)
    try:
        from ultralytics import YOLO

        run.status = "running"
        db.commit()
        model = YOLO(registry.weights_path(base))

        def on_epoch_end(trainer):
            r = db.get(FinetuneRun, run_id)
            r.progress = round((trainer.epoch + 1) / trainer.epochs, 3)
            r.metrics = {k: round(float(v), 4) for k, v in (trainer.metrics or {}).items()}
            db.commit()

        model.add_callback("on_fit_epoch_end", on_epoch_end)
        gpu = registry.is_gpu()
        model.train(
            data=yaml,
            epochs=epochs,
            imgsz=imgsz,
            device=registry.device(),
            batch=16 if gpu else 4,
            workers=4 if gpu else 0,
            project=run_dir,
            name="train",
            exist_ok=True,
            patience=max(10, epochs // 3),
            freeze=freeze or None,
            plots=True,
            verbose=False,
            seed=0,
            deterministic=True,
        )
        best = Path(run_dir) / "train" / "weights" / "best.pt"
        if not best.exists():
            raise RuntimeError("training finished but best.pt was not written")
        run = db.get(FinetuneRun, run_id)
        run.status, run.progress = "done", 1.0
        run.weights_path = str(best)
        run.message = "fine-tuned model activated for this project; images re-ranked"
        db.get(Project, project_id).detector_weights = str(best)
        db.commit()
        # The model changed, so its uncertainties changed: re-rank the remaining images.
        from . import active_learning

        try:
            active_learning.start(project_id)
        except active_learning.RankError:
            pass
    except Exception as e:  # noqa: BLE001 - report any failure to the UI
        log.error("fine-tuning failed: %s", traceback.format_exc())
        run = db.get(FinetuneRun, run_id)
        run.status, run.message = "failed", f"{type(e).__name__}: {e}"
    finally:
        run.finished_at = datetime.now(timezone.utc)
        db.commit()
        db.close()
        _running.clear()

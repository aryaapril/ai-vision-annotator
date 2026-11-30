"""Human-in-the-loop fine-tuning.

The images the user has verified ("done") form a small labelled dataset. A
COCO-pretrained YOLO11 is fine-tuned on it in a background thread (transfer
learning: the backbone keeps its generic features, the head is re-learned for
the project's classes). When finished, the project automatically switches to
the fine-tuned model, so the suggestions on the remaining images improve.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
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
TRAIN_COUNTS_FILE = "train_class_counts.json"  # in the run folder, next to train/
# Few-shot rule: with little data, keep the COCO-pretrained backbone fixed and
# only adapt neck + head (fewer trainable weights -> less overfitting). Common
# transfer-learning practice; not separately ablated at the final learning rate.
BACKBONE_LAYERS = 10  # YOLO11: layers 0-9 are the backbone, 10+ neck and head
FREEZE_BELOW = 50
_running = threading.Event()


def auto_freeze(num_images: int) -> int:
    return BACKBONE_LAYERS if num_images < FREEZE_BELOW else 0


MIN_OPTIMIZER_STEPS = 300
MIN_WARMUP_STEPS = 100
LEARNING_RATE = 5e-5


def train_hparams(num_images: int, epochs: int, gpu: bool) -> dict:
    """Fine-tuning recipe for small, user-labelled datasets.

    Measured in eval/finetune_recipe.py (50 African Wildlife images, YOLO11x, val split):
    with Ultralytics' automatic choice (AdamW, lr 1.25e-3) the pretrained model is
    destroyed within a few epochs: val mAP50-95 0.52 -> 0.00 while the training loss
    rises. This happens with plain Ultralytics defaults too. A 25x smaller learning
    rate keeps the pretrained knowledge and adds the new classes (best 0.79, and
    still 0.75 at the end, so the result does not depend on picking the right epoch).
      * AdamW with a fixed small LEARNING_RATE (and no high bias warmup lr, which
        Ultralytics would otherwise use for an explicit optimizer),
      * a weight update after every batch (nbs = batch), at least 2 batches per
        epoch and at least MIN_OPTIMIZER_STEPS updates (more epochs for tiny sets),
      * a gentle warmup of at least MIN_WARMUP_STEPS steps.
    The best epoch on the validation split is kept (Ultralytics' best.pt).
    """
    max_batch = 16 if gpu else 4
    batch = max(1, min(max_batch, num_images // 2))
    batches_per_epoch = math.ceil(num_images / batch)
    eff_epochs = max(epochs, math.ceil(MIN_OPTIMIZER_STEPS / batches_per_epoch))
    warmup = min(max(3.0, MIN_WARMUP_STEPS / batches_per_epoch), eff_epochs / 3)
    return {"batch": batch, "nbs": batch, "epochs": eff_epochs, "warmup_epochs": round(warmup, 2),
            "optimizer": "AdamW", "lr0": LEARNING_RATE, "warmup_bias_lr": 0.0,
            # never stop early while the learning rate is still warming up
            "patience": max(10, eff_epochs // 3, math.ceil(warmup) + 10)}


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
    train_counts = {c.name: 0 for c in project.classes}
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
            if split == "train":
                train_counts[project.classes[idx[a.class_id]].name] += 1
        (root / "labels" / split / (src.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
    names = "\n".join(f"  {i}: {c.name!r}" for i, c in enumerate(project.classes))
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n", encoding="utf-8")
    # Which classes the model actually saw: a class with no training object is in the model's class list but
    # can never be predicted, so auto-label keeps using the pretrained models for it (detection.py).
    (root.parent / TRAIN_COUNTS_FILE).write_text(json.dumps(train_counts), encoding="utf-8")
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
    # A run always starts from an empty folder: a leftover folder with this name (from a deleted project whose
    # ids SQLite reused) would otherwise add its images and labels to this training set.
    shutil.rmtree(run_dir, ignore_errors=True)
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
        n_train = len(list((Path(yaml).parent / "images" / "train").iterdir()))
        hp = train_hparams(n_train, epochs, gpu)
        # Small projects train for more epochs than requested (at least MIN_OPTIMIZER_STEPS updates):
        # store what is actually used, so the UI never shows the requested number instead.
        r = db.get(FinetuneRun, run_id)
        r.epochs = hp["epochs"]
        db.commit()
        res = model.train(
            data=yaml,
            imgsz=imgsz,
            device=registry.device(),
            workers=4 if gpu else 0,
            project=run_dir,
            name="train",
            exist_ok=True,
            freeze=freeze or None,
            **hp,
            plots=True,
            verbose=False,
            seed=0,
            deterministic=True,
        )
        best = Path(run_dir) / "train" / "weights" / "best.pt"
        if not best.exists():
            raise RuntimeError("training finished but best.pt was not written")
        run = db.get(FinetuneRun, run_id)
        # The per-epoch callback leaves the LAST epoch's scores; the model kept is best.pt, which Ultralytics
        # validates once more at the end. Store those scores, so the UI shows the score of the model in use.
        final = res if isinstance(res, dict) else getattr(res, "results_dict", None)
        if final:
            run.metrics = {k: round(float(v), 4) for k, v in final.items()}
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

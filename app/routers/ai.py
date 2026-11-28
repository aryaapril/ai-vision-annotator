"""AI assistance endpoints: detection pre-labelling, click/box segmentation, fine-tuning."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..ai import registry
from ..ai.labels import build_label_map, to_coco
from ..db import FinetuneRun, Image, Project, get_session
from ..geometry import clip_xywh, xywh_to_xyxy
from ..schemas import (
    BoxesToMasksRequest,
    BoxesToMasksResponse,
    DetectRequest,
    DetectResponse,
    FinetuneRequest,
    FinetuneRunOut,
    SegmentRequest,
    SegmentResponse,
    Suggestion,
)
from ..services import finetune
from ..services.export import image_path
from .images import get_image_or_404
from .projects import get_project_or_404

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["ai"])


def _cache_key(img: Image) -> str:
    return f"{img.id}:{img.filename}"


def _img_file(img: Image) -> str:
    p = image_path(img)
    if not p.exists():
        raise HTTPException(404, "image file missing on disk")
    return str(p)


@router.get("/ai/status")
def ai_status():
    import torch

    gpu = None
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
    return {
        "device": registry.device(),
        "gpu": gpu,
        "models": {k: registry.weights_name(k) for k in ("detector", "open_vocab", "segmenter")},
        "loaded": registry.loaded(),
        "finetune_running": finetune.is_running(),
    }


# ---------------------------------------------------------------- detection
def _finetuned_path(project: Project) -> str | None:
    if project.detector_weights and Path(project.detector_weights).exists():
        return project.detector_weights
    return None


def _resolve_engine(req: DetectRequest, project: Project, classes: dict[int, str]) -> str:
    if req.engine != "auto":
        if req.engine == "finetuned" and not _finetuned_path(project):
            raise HTTPException(409, "this project has no fine-tuned model yet")
        return req.engine
    if _finetuned_path(project):
        return "finetuned"
    if not classes:
        return "detector"
    coco = [c for c in classes.values() if to_coco(c)]
    if len(coco) == len(classes):
        return "detector"
    if not coco:
        return "open_vocab"
    return "hybrid"


@router.post("/images/{image_id}/ai/detect", response_model=DetectResponse)
def detect(image_id: int, req: DetectRequest, db: Session = Depends(get_session)):
    img = get_image_or_404(db, image_id)
    project = img.project
    path = _img_file(img)
    classes = {c.id: c.name for c in project.classes}
    if req.class_ids:
        classes = {k: v for k, v in classes.items() if k in set(req.class_ids)}
    engine = _resolve_engine(req, project, classes)

    suggestions: list[Suggestion] = []
    unmapped: set[str] = set()
    models_used: list[str] = []
    total_ms = 0.0

    def add(dets, label_to_cid: dict[str, int] | None, source: str):
        for d in dets:
            cid = label_to_cid.get(d.label) if label_to_cid is not None else None
            if label_to_cid is not None and cid is None:
                unmapped.add(d.label)
                continue
            bbox = clip_xywh(d.bbox, img.width, img.height)
            if bbox[2] < 1 or bbox[3] < 1:
                continue
            suggestions.append(
                Suggestion(class_id=cid, label=d.label, bbox=bbox, score=round(d.score, 4), source=source)
            )

    try:
        if engine == "finetuned":
            det = registry.finetuned(_finetuned_path(project))
            lmap = build_label_map(list(det.names.values()), classes)
            dets, ms = det.predict(path, conf=req.conf, iou=req.iou, labels=list(lmap) or None)
            add(dets, lmap, "finetuned")
            models_used.append(f"finetuned/{Path(det.weights).parents[2].name}")  # .../run_<id>/train/weights/best.pt
            total_ms += ms

        if engine in ("detector", "hybrid"):
            det = registry.detector()
            if classes:
                coco_cls = {cid: name for cid, name in classes.items() if to_coco(name)}
                lmap = build_label_map(list(det.names.values()), coco_cls)
                dets, ms = det.predict(path, conf=req.conf, iou=req.iou, labels=list(lmap))
                add(dets, lmap, "detector")
            else:  # no classes defined yet: return everything, UI offers "add class"
                dets, ms = det.predict(path, conf=req.conf, iou=req.iou)
                add(dets, None, "detector")
            models_used.append(det.name)
            total_ms += ms

        if engine in ("open_vocab", "hybrid"):
            ov = registry.open_vocab()
            targets = classes if engine == "open_vocab" else {k: v for k, v in classes.items() if not to_coco(v)}
            names = list(targets.values())
            dets, ms = ov.predict(path, labels=names, conf=req.conf, iou=req.iou)
            add(dets, {n: cid for cid, n in targets.items()}, "open_vocab")
            models_used.append(ov.name)
            total_ms += ms

        if req.with_masks and suggestions:
            seg = registry.segmenter()
            results, ms = seg.segment_boxes(_cache_key(img), path, [xywh_to_xyxy(s.bbox) for s in suggestions])
            from ..ai.segmenter import result_to_polygons

            for s, r in zip(suggestions, results):
                rings, _, _ = result_to_polygons(r)
                s.polygon = rings
            models_used.append(seg.name)
            total_ms += ms
    except HTTPException:
        raise
    except Exception as e:  # model download / CUDA errors surface as 503 with a clear message
        log.exception("detection failed")
        raise HTTPException(503, f"AI model error: {e}") from e

    return DetectResponse(
        engine=engine,
        model=" + ".join(models_used),
        device=registry.device(),
        inference_ms=round(total_ms, 1),
        suggestions=suggestions,
        unmapped_labels=sorted(unmapped),
    )


# ---------------------------------------------------------------- segmentation
@router.post("/images/{image_id}/ai/precompute")
def precompute(image_id: int, db: Session = Depends(get_session)):
    """Compute the SAM image embedding in advance so the first click is instant."""
    img = get_image_or_404(db, image_id)
    try:
        ms = registry.segmenter().precompute(_cache_key(img), _img_file(img))
    except Exception as e:
        log.exception("precompute failed")
        raise HTTPException(503, f"AI model error: {e}") from e
    return {"encode_ms": round(ms, 1)}


@router.post("/images/{image_id}/ai/segment", response_model=SegmentResponse)
def segment(image_id: int, req: SegmentRequest, db: Session = Depends(get_session)):
    from ..ai.segmenter import result_to_polygons

    img = get_image_or_404(db, image_id)
    if not req.points and req.box is None:
        raise HTTPException(422, "provide at least one point or a box")
    if req.points and req.labels and len(req.points) != len(req.labels):
        raise HTTPException(422, "points and labels must have the same length")
    seg = registry.segmenter()
    try:
        res, ms = seg.segment(_cache_key(img), _img_file(img), req.points or None, req.labels or None, req.box)
    except Exception as e:
        log.exception("segmentation failed")
        raise HTTPException(503, f"AI model error: {e}") from e
    if res is None or not res.mask.any():
        return SegmentResponse(polygon=[], bbox=[0, 0, 0, 0], score=0.0, area=0.0, model=seg.name, inference_ms=ms)
    rings, bbox, area = result_to_polygons(res, tolerance=req.simplify)
    return SegmentResponse(
        polygon=rings, bbox=bbox, score=round(res.score, 4), area=area, model=seg.name, inference_ms=round(ms, 1)
    )


@router.post("/images/{image_id}/ai/boxes-to-masks", response_model=BoxesToMasksResponse)
def boxes_to_masks(image_id: int, req: BoxesToMasksRequest, db: Session = Depends(get_session)):
    from ..ai.segmenter import result_to_polygons

    img = get_image_or_404(db, image_id)
    seg = registry.segmenter()
    try:
        results, ms = seg.segment_boxes(_cache_key(img), _img_file(img), [xywh_to_xyxy(b) for b in req.boxes])
    except Exception as e:
        log.exception("boxes-to-masks failed")
        raise HTTPException(503, f"AI model error: {e}") from e
    polys = [result_to_polygons(r, tolerance=req.simplify)[0] for r in results]
    return BoxesToMasksResponse(
        polygons=polys, scores=[round(r.score, 4) for r in results], model=seg.name, inference_ms=round(ms, 1)
    )


# ---------------------------------------------------------------- fine-tuning
@router.post("/projects/{project_id}/finetune", response_model=FinetuneRunOut, status_code=202)
def start_finetune(project_id: int, req: FinetuneRequest, db: Session = Depends(get_session)):
    project = get_project_or_404(db, project_id)
    try:
        run = finetune.start(db, project, req)
    except finetune.FinetuneError as e:
        raise HTTPException(409, str(e)) from e
    return run


@router.get("/projects/{project_id}/finetune", response_model=list[FinetuneRunOut])
def list_finetune(project_id: int, db: Session = Depends(get_session)):
    get_project_or_404(db, project_id)
    return db.scalars(
        select(FinetuneRun).where(FinetuneRun.project_id == project_id).order_by(FinetuneRun.id.desc())
    ).all()


@router.post("/projects/{project_id}/finetune/{run_id}/activate")
def activate_finetune(project_id: int, run_id: int, db: Session = Depends(get_session)):
    project = get_project_or_404(db, project_id)
    run = db.get(FinetuneRun, run_id)
    if run is None or run.project_id != project_id or run.status != "done" or not run.weights_path:
        raise HTTPException(404, "no finished run with that id")
    project.detector_weights = run.weights_path
    db.commit()
    return {"detector_weights": project.detector_weights}


@router.delete("/projects/{project_id}/finetune/active")
def deactivate_finetune(project_id: int, db: Session = Depends(get_session)):
    """Switch the project back to the generic pretrained models."""
    project = get_project_or_404(db, project_id)
    project.detector_weights = None
    db.commit()
    return {"detector_weights": None}

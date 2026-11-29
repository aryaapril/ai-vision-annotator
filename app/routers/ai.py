"""AI assistance endpoints: detection pre-labelling, click/box segmentation,
fine-tuning and active-learning ranking."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..ai import registry
from ..db import FinetuneRun, Image, get_session
from ..geometry import xywh_to_xyxy
from ..schemas import (
    BoxesToMasksRequest,
    BoxesToMasksResponse,
    DetectRequest,
    DetectResponse,
    FinetuneRequest,
    FinetuneRunOut,
    RankRequest,
    SegmentRequest,
    SegmentResponse,
    SimilarRequest,
)
from ..services import active_learning, finetune
from ..services.detection import EngineUnavailable, detect_image
from ..services.similar import NoExamples, find_similar
from ..services.export import image_path
from .images import get_image_or_404
from .projects import get_project_or_404

log = logging.getLogger(__name__)


def model_error(e: Exception) -> str:
    """Readable message for the editor: MemoryError and friends have an empty str()."""
    if isinstance(e, MemoryError):
        return ("AI model error: out of memory. Close other programs, or start the app with the smaller "
                "default models (without the DETECTOR_MODEL/... settings).")
    return f"AI model error: {type(e).__name__}: {e}" if str(e) else f"AI model error: {type(e).__name__}"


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

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "device": registry.device(),
        "gpu": gpu,
        "models": {k: registry.weights_name(k) for k in ("detector", "open_vocab", "segmenter", "visual_prompt")},
        "loaded": registry.loaded(),
        "finetune_running": finetune.is_running(),
    }


# ---------------------------------------------------------------- detection
@router.post("/images/{image_id}/ai/detect", response_model=DetectResponse)
def detect(image_id: int, req: DetectRequest, db: Session = Depends(get_session)):
    img = get_image_or_404(db, image_id)
    try:
        return detect_image(img.project, img, _img_file(img), req, _cache_key(img))
    except EngineUnavailable as e:
        raise HTTPException(409, str(e)) from e
    except HTTPException:
        raise
    except Exception as e:  # model download / CUDA errors surface as 503 with a clear message
        log.exception("detection failed")
        raise HTTPException(503, model_error(e)) from e


@router.post("/images/{image_id}/ai/similar", response_model=DetectResponse)
def similar(image_id: int, req: SimilarRequest, db: Session = Depends(get_session)):
    """Find objects that look like the user's example boxes (YOLOE visual prompts)."""
    img = get_image_or_404(db, image_id)
    try:
        return find_similar(db, img, _img_file(img), req, _cache_key(img))
    except NoExamples as e:
        raise HTTPException(409, str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        log.exception("find-similar failed")
        raise HTTPException(503, model_error(e)) from e


# ---------------------------------------------------------------- segmentation
@router.post("/images/{image_id}/ai/precompute")
def precompute(image_id: int, db: Session = Depends(get_session)):
    """Compute the SAM image embedding in advance so the first click is instant."""
    img = get_image_or_404(db, image_id)
    try:
        ms = registry.segmenter().precompute(_cache_key(img), _img_file(img))
    except Exception as e:
        log.exception("precompute failed")
        raise HTTPException(503, model_error(e)) from e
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
        raise HTTPException(503, model_error(e)) from e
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
        raise HTTPException(503, model_error(e)) from e
    polys = [result_to_polygons(r, tolerance=req.simplify)[0] for r in results]
    return BoxesToMasksResponse(
        polygons=polys, scores=[round(r.score, 4) for r in results], model=seg.name, inference_ms=round(ms, 1)
    )


# ---------------------------------------------------------------- active learning
@router.post("/projects/{project_id}/rank", status_code=202)
def start_rank(project_id: int, req: RankRequest, db: Session = Depends(get_session)):
    """Score every not-yet-done image by model uncertainty (background job)."""
    get_project_or_404(db, project_id)
    try:
        return active_learning.start(project_id, req.engine)
    except active_learning.RankError as e:
        raise HTTPException(409, str(e)) from e


@router.get("/projects/{project_id}/rank")
def rank_status(project_id: int, db: Session = Depends(get_session)):
    get_project_or_404(db, project_id)
    return active_learning.status(project_id)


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

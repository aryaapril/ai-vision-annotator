"""Find-similar: collect the user's example boxes and run the visual-prompt detector.

Examples come from two places:
* the current image: boxes sent with the request (what is on the canvas right now,
  saved or not), or else its accepted annotations in the database;
* other images of the project: their accepted (human-verified) annotations, newest
  first. Unreviewed AI suggestions are never used as examples, so model errors
  cannot reinforce themselves.
"""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..ai import registry
from ..ai.visual_prompt import Exemplars
from ..db import Annotation, Image, Project
from ..geometry import box_iou_xywh, clip_xywh, xywh_to_xyxy
from ..schemas import DetectResponse, SimilarRequest, Suggestion
from .export import image_path

MIN_SIDE = 2.0  # px; degenerate boxes carry no visual information
DUPLICATE_IOU = 0.7  # a detection this close to an example *is* the example


class NoExamples(RuntimeError):
    """Nothing to learn from (-> HTTP 409)."""


def _exemplars(key: str, path: str, items: list[tuple[int, list[float]]]) -> Exemplars:
    ex = Exemplars(image_key=key, path=path)
    for cid, bbox in items:
        if bbox[2] >= MIN_SIDE and bbox[3] >= MIN_SIDE:
            ex.boxes.append(xywh_to_xyxy(bbox))
            ex.classes.append(cid)
    return ex


def reference_images(db: Session, project: Project, exclude_id: int, class_ids: set[int], limit: int) -> list[Image]:
    """Other images with human-verified boxes, up to `limit` per wanted class (done images first, then the most
    recently edited). Per class, so that with several classes (the model check asks for all of them) a class
    that is missing from the most recent images still gets its examples."""
    if limit <= 0 or not class_ids:
        return []
    picked: dict[int, Image] = {}
    for cid in sorted(class_ids):
        q = (
            select(Image)
            .join(Annotation, Annotation.image_id == Image.id)
            .where(
                Image.project_id == project.id, Image.id != exclude_id,
                Annotation.status == "accepted", Annotation.class_id == cid,
            )
            .group_by(Image.id)
            .order_by((Image.status == "done").desc(), Image.updated_at.desc(), Image.id.desc())
            .limit(limit)
        )
        for im in db.scalars(q):
            picked.setdefault(im.id, im)
    return list(picked.values())


def find_similar(db: Session, img: Image, path: str, req: SimilarRequest, cache_key: str) -> DetectResponse:
    project = img.project
    classes = {c.id: c.name for c in project.classes}
    if req.class_ids:
        classes = {k: v for k, v in classes.items() if k in set(req.class_ids)}

    if req.examples:
        own = [(e.class_id, e.bbox) for e in req.examples if e.class_id in classes]
    elif req.use_project and req.use_current_image:
        own = [(a.class_id, a.bbox) for a in img.annotations if a.status == "accepted" and a.class_id in classes]
    else:
        own = []
    refs = [_exemplars(f"{cache_key}:live", path, own)]
    others = 0
    if req.use_project:
        for ref in reference_images(db, project, img.id, set(classes), req.max_reference_images):
            p = image_path(ref)
            if not p.exists():
                continue
            items = [(a.class_id, a.bbox) for a in ref.annotations if a.status == "accepted" and a.class_id in classes]
            ex = _exemplars(f"{ref.id}:{ref.filename}", str(p), items)
            if ex.boxes:
                refs.append(ex)
                others += 1
    refs = [r for r in refs if r.boxes]
    if not refs:
        raise NoExamples("draw or accept at least one box of the class first, then find similar objects")

    vp = registry.visual_prompt()
    dets, ms = vp.predict(path, refs, conf=req.conf, iou=req.iou, with_masks=req.with_masks)

    suggestions: list[Suggestion] = []
    for d in dets:
        bbox = clip_xywh(d.bbox, img.width, img.height)
        if bbox[2] < 1 or bbox[3] < 1:
            continue
        if any(cid == d.class_key and box_iou_xywh(bbox, b) > DUPLICATE_IOU for cid, b in own):
            continue
        suggestions.append(Suggestion(
            class_id=d.class_key, label=classes[d.class_key], bbox=bbox, polygon=[d.polygon] if d.polygon else [],
            score=round(d.score, 4), source="visual_prompt",
        ))
    return DetectResponse(
        engine="visual_prompt", model=vp.name, device=registry.device(), inference_ms=round(ms, 1),
        suggestions=suggestions, reference_images=others,
    )

"""Detection pre-labelling: engine routing and label mapping.

Shared by the /detect endpoint (interactive auto-label) and the active-learning
ranking job, so both see exactly the same suggestions.
"""
from __future__ import annotations

from pathlib import Path

from ..ai import registry
from ..ai.labels import build_label_map, to_coco
from ..db import Image, Project
from ..geometry import clip_xywh, xywh_to_xyxy
from ..schemas import DetectRequest, DetectResponse, Suggestion


class EngineUnavailable(RuntimeError):
    """The requested engine cannot be used for this project (-> HTTP 409)."""


def finetuned_path(project: Project) -> str | None:
    if project.detector_weights and Path(project.detector_weights).exists():
        return project.detector_weights
    return None


def resolve_engine(engine: str, project: Project, classes: dict[int, str]) -> str:
    """auto -> fine-tuned model if present; else COCO classes -> YOLO11, others -> YOLO-World."""
    if engine != "auto":
        if engine == "finetuned" and not finetuned_path(project):
            raise EngineUnavailable("this project has no fine-tuned model yet")
        return engine
    if finetuned_path(project):
        return "finetuned"
    if not classes:
        return "detector"
    coco = [c for c in classes.values() if to_coco(c)]
    if len(coco) == len(classes):
        return "detector"
    if not coco:
        return "open_vocab"
    return "hybrid"


def detect_image(project: Project, img: Image, path: str, req: DetectRequest, cache_key: str = "") -> DetectResponse:
    classes = {c.id: c.name for c in project.classes}
    if req.class_ids:
        classes = {k: v for k, v in classes.items() if k in set(req.class_ids)}
    engine = resolve_engine(req.engine, project, classes)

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

    if engine == "finetuned":
        det = registry.finetuned(finetuned_path(project))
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
        else:  # no classes defined yet: return everything, the UI offers "add class"
            dets, ms = det.predict(path, conf=req.conf, iou=req.iou)
            add(dets, None, "detector")
        models_used.append(det.name)
        total_ms += ms

    if engine in ("open_vocab", "hybrid"):
        ov = registry.open_vocab()
        targets = classes if engine == "open_vocab" else {k: v for k, v in classes.items() if not to_coco(v)}
        dets, ms = ov.predict(path, labels=list(targets.values()), conf=req.conf, iou=req.iou)
        add(dets, {n: cid for cid, n in targets.items()}, "open_vocab")
        models_used.append(ov.name)
        total_ms += ms

    if req.with_masks and suggestions:
        from ..ai.segmenter import result_to_polygons

        seg = registry.segmenter()
        results, ms = seg.segment_boxes(cache_key or path, path, [xywh_to_xyxy(s.bbox) for s in suggestions])
        for s, r in zip(suggestions, results):
            s.polygon = result_to_polygons(r)[0]
        models_used.append(seg.name)
        total_ms += ms

    return DetectResponse(
        engine=engine,
        model=" + ".join(models_used),
        device=registry.device(),
        inference_ms=round(total_ms, 1),
        suggestions=suggestions,
        unmapped_labels=sorted(unmapped),
    )

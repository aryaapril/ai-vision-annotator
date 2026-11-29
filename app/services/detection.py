"""Detection pre-labelling: engine routing and label mapping.

Shared by the /detect endpoint (interactive auto-label) and the active-learning
ranking job, so both see exactly the same suggestions.
"""
from __future__ import annotations

from pathlib import Path

from ..ai import registry
from ..ai.labels import build_label_map, in_vocab
from ..db import Image, Project
from ..geometry import clip_xywh, xywh_to_xyxy
from ..schemas import DetectRequest, DetectResponse, Suggestion


class EngineUnavailable(RuntimeError):
    """The requested engine cannot be used for this project (-> HTTP 409)."""


def finetuned_path(project: Project) -> str | None:
    if project.detector_weights and Path(project.detector_weights).exists():
        return project.detector_weights
    return None


def detector_vocab() -> list[str]:
    """Class names of the closed-set detector, read from the model (not hard-coded)."""
    return list(registry.detector().names.values())


def pretrained_engine(classes: dict[int, str]) -> str:
    """Route user classes to the pretrained models: names the closed-set detector knows ->
    detector, every other name -> open-vocabulary detector ("hybrid" if both occur)."""
    if not classes:
        return "detector"
    vocab = detector_vocab()
    known = [c for c in classes.values() if in_vocab(c, vocab)]
    if len(known) == len(classes):
        return "detector"
    if not known:
        return "open_vocab"
    return "hybrid"


def resolve_engine(engine: str, project: Project, classes: dict[int, str]) -> str:
    """auto -> the project's fine-tuned model if present, else the pretrained routing."""
    if engine != "auto":
        if engine == "finetuned" and not finetuned_path(project):
            raise EngineUnavailable("this project has no fine-tuned model yet")
        return engine
    if finetuned_path(project):
        return "finetuned"
    return pretrained_engine(classes)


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

    # Classes the pretrained models still have to cover (all of them unless a fine-tune runs).
    pretrained: dict[int, str] = classes
    engines = [engine]

    if engine == "finetuned":
        det = registry.finetuned(finetuned_path(project))
        lmap = build_label_map(list(det.names.values()), classes)
        dets, ms = det.predict(path, conf=req.conf, iou=req.iou, labels=list(lmap) or None)
        add(dets, lmap, "finetuned")
        models_used.append(f"finetuned/{Path(det.weights).parents[2].name}")  # .../run_<id>/train/weights/best.pt
        total_ms += ms
        # A fine-tune only knows the classes that existed when it was trained. In auto mode,
        # classes added later fall back to the pretrained models instead of getting nothing.
        covered = set(lmap.values())
        pretrained = {k: v for k, v in classes.items() if k not in covered} if req.engine == "auto" else {}
        if pretrained:
            engines.append(pretrained_engine(pretrained))
        engine_pre = engines[-1] if pretrained else None
    else:
        engine_pre = engine

    if engine_pre in ("detector", "hybrid"):
        det = registry.detector()
        if pretrained:
            known = {cid: name for cid, name in pretrained.items() if in_vocab(name, det.names.values())}
            lmap = build_label_map(list(det.names.values()), known)
            dets, ms = det.predict(path, conf=req.conf, iou=req.iou, labels=list(lmap))
            add(dets, lmap, "detector")
        else:  # no classes defined yet: return everything, the UI offers "add class"
            dets, ms = det.predict(path, conf=req.conf, iou=req.iou)
            add(dets, None, "detector")
        models_used.append(det.name)
        total_ms += ms

    if engine_pre in ("open_vocab", "hybrid"):
        ov = registry.open_vocab()
        vocab = detector_vocab() if engine_pre == "hybrid" else []
        targets = pretrained if engine_pre == "open_vocab" else {
            k: v for k, v in pretrained.items() if not in_vocab(v, vocab)
        }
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
        engine="+".join(engines),
        model=" + ".join(models_used),
        device=registry.device(),
        inference_ms=round(total_ms, 1),
        suggestions=suggestions,
        unmapped_labels=sorted(unmapped),
    )

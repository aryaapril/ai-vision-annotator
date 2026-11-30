"""Detection pre-labelling: engine routing and label mapping.

Shared by the /detect endpoint (interactive auto-label) and the active-learning
ranking job, so both see exactly the same suggestions.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..ai import registry
from ..ai.labels import build_label_map, in_vocab
from ..db import Image, Project
from ..geometry import box_iou_xywh, clip_xywh, xywh_to_xyxy
from ..schemas import DetectRequest, DetectResponse, Suggestion


class EngineUnavailable(RuntimeError):
    """The requested engine cannot be used for this project (-> HTTP 409)."""


ARBITRATE_IOU = 0.5
ALSO_SEEN_CONF = 0.5  # only confident detections become "also seen" hints


def arbitrate(closed: list, world: list, unknown: set[str], iou_thr: float = ARBITRATE_IOU) -> tuple[list, list]:
    """Hybrid routing without cross-model contradictions.

    `closed`: closed-set detections (YOLO11) of the classes it knows; `world`: open-vocabulary
    detections (YOLO-World) prompted with ALL project classes; `unknown`: class names the closed-set
    model cannot output. Items have .label, .bbox (xywh) and .score.

    YOLO11 cannot say "rhino", so a rhino becomes its closest known class ("elephant 97%"). Where a
    YOLO11 box overlaps YOLO-World boxes, YOLO-World, which saw every class name, decides the class:
    if its best score for an unknown class beats its best score for a known class, the YOLO11 box is
    dropped; otherwise the overlapping unknown-class boxes are dropped (duplicates). YOLO11 boxes
    without an overlapping YOLO-World box are kept (YOLO11 is the stronger detector on its classes).
    Returns (kept closed-set detections, kept open-vocabulary detections of unknown classes).
    """
    world_unknown = [w for w in world if w.label in unknown]
    drop_world: set[int] = set()
    kept_closed = []
    for d in closed:
        over = [(i, w) for i, w in enumerate(world) if box_iou_xywh(d.bbox, w.bbox) >= iou_thr]
        s_unknown = max((w.score for _, w in over if w.label in unknown), default=0.0)
        s_known = max((w.score for _, w in over if w.label not in unknown), default=0.0)
        if over and s_unknown > s_known:
            continue  # YOLO-World says this object is a class YOLO11 cannot name
        kept_closed.append(d)
        drop_world.update(id(w) for _, w in over if w.label in unknown)
    return kept_closed, [w for w in world_unknown if id(w) not in drop_world]


def finetuned_path(project: Project) -> str | None:
    if project.detector_weights and Path(project.detector_weights).exists():
        return project.detector_weights
    return None


def trained_class_names(weights: str) -> set[str] | None:
    """Names of the classes a fine-tune had at least one training object for. None for runs made before this
    was recorded (then every class of the model counts as trained)."""
    from .finetune import TRAIN_COUNTS_FILE

    f = Path(weights).parents[2] / TRAIN_COUNTS_FILE  # .../run_<id>/train/weights/best.pt
    if not f.exists():
        return None
    return {name for name, n in json.loads(f.read_text(encoding="utf-8")).items() if n > 0}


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
        trained = trained_class_names(det.weights)
        if trained is not None:  # a class without training objects is never predicted: leave it to the fallback
            lmap = {label: cid for label, cid in lmap.items() if label in trained}
        dets, ms = det.predict(path, conf=req.conf, iou=req.iou, labels=list(lmap) or None)
        add(dets, lmap, "finetuned")
        models_used.append(f"finetuned/{Path(det.weights).parents[2].name}")  # .../run_<id>/train/weights/best.pt
        total_ms += ms
        # A fine-tune only knows the classes it saw training objects of. In auto mode, classes added later or
        # never labelled before training fall back to the pretrained models instead of getting nothing.
        covered = set(lmap.values())
        pretrained = {k: v for k, v in classes.items() if k not in covered} if req.engine == "auto" else {}
        if pretrained:
            engines.append(pretrained_engine(pretrained))
        engine_pre = engines[-1] if pretrained else None
    else:
        engine_pre = engine

    also_seen: dict[str, int] = {}

    def closed_set(det, lmap: dict[str, int]) -> tuple[list, float]:
        """One YOLO11 pass over all 80 classes: project classes become suggestions, confident other
        objects are only counted for the editor's "also seen" hint. Ultralytics assigns each box its best
        class before any class filter, so the project-class candidates equal those of a filtered run (only
        the max_det=300 cap per image is shared)."""
        dets, ms = det.predict(path, conf=req.conf, iou=req.iou)
        for d in dets:
            if d.label not in lmap and d.score >= ALSO_SEEN_CONF:
                also_seen[d.label] = also_seen.get(d.label, 0) + 1
        return [d for d in dets if d.label in lmap], ms

    if engine_pre == "detector":
        det = registry.detector()
        if pretrained:
            known = {cid: name for cid, name in pretrained.items() if in_vocab(name, det.names.values())}
            lmap = build_label_map(list(det.names.values()), known)
            dets, ms = closed_set(det, lmap)
            add(dets, lmap, "detector")
        else:  # no classes defined yet: return everything, the UI offers "add class"
            dets, ms = det.predict(path, conf=req.conf, iou=req.iou)
            add(dets, None, "detector")
        models_used.append(det.name)
        total_ms += ms

    elif engine_pre == "open_vocab":
        ov = registry.open_vocab()
        dets, ms = ov.predict(path, labels=list(pretrained.values()), conf=req.conf, iou=req.iou)
        add(dets, {n: cid for cid, n in pretrained.items()}, "open_vocab")
        models_used.append(ov.name)
        total_ms += ms

    elif engine_pre == "hybrid":
        # Known names -> YOLO11; YOLO-World sees ALL names and arbitrates overlaps (see arbitrate()),
        # so a rhino is not suggested as YOLO11's "elephant". Measured in eval/eval_routing.py.
        det, ov = registry.detector(), registry.open_vocab()
        vocab = list(det.names.values())
        known = {cid: name for cid, name in pretrained.items() if in_vocab(name, vocab)}
        unknown = {name for name in pretrained.values() if not in_vocab(name, vocab)}
        lmap = build_label_map(vocab, known)
        d_closed, ms1 = closed_set(det, lmap)
        d_world, ms2 = ov.predict(path, labels=list(pretrained.values()), conf=req.conf, iou=req.iou)
        kept_closed, kept_world = arbitrate(d_closed, d_world, unknown)
        add(kept_closed, lmap, "detector")
        add(kept_world, {n: cid for cid, n in pretrained.items()}, "open_vocab")
        models_used += [det.name, ov.name]
        total_ms += ms1 + ms2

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
        also_seen=dict(sorted(also_seen.items(), key=lambda kv: -kv[1])),
    )

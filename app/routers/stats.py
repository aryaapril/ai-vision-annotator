"""Effort statistics from the interaction logs (manual vs. AI-assisted)."""
from __future__ import annotations

import csv
import io
from collections import Counter
from statistics import mean, median

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import AnnotationSession, Image, get_session
from ..schemas import ModelCheckRequest
from ..services import model_check
from ..services.effort_log import MIN_IMAGES_PER_MODE, per_image
from .projects import get_project_or_404

router = APIRouter(prefix="/api/projects", tags=["stats"])

FIELDS = [
    "id", "image_id", "mode", "annotator", "started_at", "ended_at", "active_seconds", "clicks",
    "keystrokes", "created", "edited", "deleted", "ai_suggested", "ai_accepted", "ai_rejected", "final_objects",
]


def _sessions(db: Session, project_id: int) -> list[AnnotationSession]:
    return list(
        db.scalars(
            select(AnnotationSession)
            .join(Image)
            .where(Image.project_id == project_id)
            .order_by(AnnotationSession.id)
        )
    )


def _summarise(rows: list[dict]) -> dict:
    """rows: one record per labelled image (effort_log.per_image)."""
    if not rows:
        return {"sessions": 0, "images": 0}
    objs = sum(r["final_objects"] for r in rows)
    secs = [r["active_seconds"] for r in rows]
    sugg = sum(r["ai_suggested"] for r in rows)
    return {
        "sessions": sum(r["visits"] for r in rows),
        "images": len(rows),
        "objects": objs,
        "seconds_per_image_mean": round(mean(secs), 2),
        "seconds_per_image_median": round(median(secs), 2),
        "seconds_per_object": round(sum(secs) / objs, 2),
        "clicks_per_object": round(sum(r["clicks"] for r in rows) / objs, 2),
        "actions_per_object": round(sum(r["created"] + r["edited"] + r["deleted"] + r["ai_accepted"]
                                        for r in rows) / objs, 2),
        "ai_acceptance_rate": round(sum(r["ai_accepted"] for r in rows) / sugg, 3) if sugg else None,
    }


@router.get("/{project_id}/stats")
def project_stats(project_id: int, db: Session = Depends(get_session)):
    get_project_or_404(db, project_id)
    raw = [{k: getattr(r, k) for k in FIELDS} for r in _sessions(db, project_id)]
    images, mixed = per_image(raw)
    manual = _summarise([r for r in images if r["mode"] == "manual"])
    assisted = _summarise([r for r in images if r["mode"] == "assisted"])
    speedup = None
    # A comparison from one or two images is noise, not a result: shown only with enough images per mode.
    if manual["images"] >= MIN_IMAGES_PER_MODE and assisted["images"] >= MIN_IMAGES_PER_MODE:
        speedup = {
            "time_per_object": round(manual["seconds_per_object"] / max(assisted["seconds_per_object"], 1e-9), 2),
            "clicks_per_object": round(manual["clicks_per_object"] / max(assisted["clicks_per_object"], 1e-9), 2),
            "time_saved_pct": round(100 * (1 - assisted["seconds_per_object"] / manual["seconds_per_object"]), 1),
        }
    return {"manual": manual, "assisted": assisted, "speedup": speedup,
            "min_images_per_mode": MIN_IMAGES_PER_MODE, "mixed_images": mixed}


@router.post("/{project_id}/model-check", status_code=202)
def start_model_check(project_id: int, req: ModelCheckRequest, db: Session = Depends(get_session)):
    """Score an AI engine against the project's verified (done) images (background job)."""
    get_project_or_404(db, project_id)
    try:
        return model_check.start(project_id, req.engine, req.max_images)
    except model_check.CheckError as e:
        raise HTTPException(409, str(e)) from e


@router.get("/{project_id}/model-check")
def model_check_status(project_id: int, db: Session = Depends(get_session)):
    get_project_or_404(db, project_id)
    return model_check.status(project_id)


SIZE_BUCKETS = [("tiny", 0.01), ("small", 0.05), ("medium", 0.25), ("large", 1.01)]  # share of image area
PER_IMAGE_BUCKETS = [("0", 0, 0), ("1", 1, 1), ("2–3", 2, 3), ("4–10", 4, 10), ("11+", 11, 10**9)]


@router.get("/{project_id}/health")
def dataset_health(project_id: int, db: Session = Depends(get_session)):
    """Dataset statistics and warnings, like a health check before exporting / training."""
    project = get_project_or_404(db, project_id)
    classes = {c.id: c for c in project.classes}
    status = Counter(i.status for i in project.images)
    per_class = {cid: {"objects": 0, "images": set()} for cid in classes}
    sources: Counter = Counter()
    sizes: Counter = Counter()
    per_image = Counter()
    pending = tiny_px = unlabelled = 0
    for img in project.images:
        acc = [a for a in img.annotations if a.status == "accepted"]
        pending += sum(a.status == "pending" for a in img.annotations)
        if not acc:
            unlabelled += 1
        n = len(acc)
        per_image[next(lbl for lbl, lo, hi in PER_IMAGE_BUCKETS if lo <= n <= hi)] += 1
        area = max(img.width * img.height, 1)
        for a in acc:
            sources[a.source] += 1
            w, h = a.bbox[2], a.bbox[3]
            if min(w, h) < 4:
                tiny_px += 1
            rel = w * h / area
            sizes[next(lbl for lbl, hi in SIZE_BUCKETS if rel < hi)] += 1
            if a.class_id in per_class:
                per_class[a.class_id]["objects"] += 1
                per_class[a.class_id]["images"].add(img.id)
    cls_rows = [{"class_id": cid, "name": c.name, "color": c.color, "objects": per_class[cid]["objects"],
                 "images": len(per_class[cid]["images"])} for cid, c in classes.items()]
    total = sum(sources.values())
    warnings = []
    counts = [c["objects"] for c in cls_rows if c["objects"]]
    if len(counts) >= 2 and max(counts) / min(counts) >= 10:
        lo = min((c for c in cls_rows if c["objects"]), key=lambda c: c["objects"])
        warnings.append(f"Class imbalance: '{lo['name']}' has {lo['objects']} objects, the largest class "
                        f"{max(counts)}. Label more '{lo['name']}' or expect weaker suggestions for it.")
    for c in cls_rows:
        if c["objects"] == 0:
            warnings.append(f"'{c['name']}' has no labels yet. It can't be fine-tuned or used by Find similar.")
        elif c["objects"] < 10:
            warnings.append(f"'{c['name']}' has only {c['objects']} objects; about 10+ are needed for useful fine-tuning.")
    if pending:
        warnings.append(f"{pending} AI suggestions are still unreviewed; they are not exported.")
    if tiny_px:
        warnings.append(f"{tiny_px} boxes are under 4 px wide or high; check they are intended.")
    if unlabelled and project.images:
        warnings.append(f"{unlabelled} of {len(project.images)} images have no verified objects.")
    return {
        "images": len(project.images), "status": {k: status.get(k, 0) for k in ("new", "in_progress", "done")},
        "objects": total, "unlabelled_images": unlabelled, "pending_suggestions": pending,
        "classes": cls_rows,
        "sources": dict(sources), "ai_share": round(1 - sources.get("manual", 0) / total, 3) if total else None,
        "box_sizes": {lbl: sizes.get(lbl, 0) for lbl, _ in SIZE_BUCKETS},
        "objects_per_image": {lbl: per_image.get(lbl, 0) for lbl, _, _ in PER_IMAGE_BUCKETS},
        "warnings": warnings,
    }


@router.get("/{project_id}/sessions.csv")
def sessions_csv(project_id: int, db: Session = Depends(get_session)):
    get_project_or_404(db, project_id)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(FIELDS)
    for r in _sessions(db, project_id):
        w.writerow([getattr(r, f).isoformat() if f.endswith("_at") else getattr(r, f) for f in FIELDS])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="sessions_project_{project_id}.csv"'},
    )

"""Effort statistics from the interaction logs (manual vs. AI-assisted)."""
from __future__ import annotations

import csv
import io
from statistics import mean, median

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import AnnotationSession, Image, get_session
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


def _summarise(rows: list[AnnotationSession]) -> dict:
    # Only count visits where real work happened (ignore 1-second fly-bys).
    rows = [r for r in rows if r.active_seconds >= 2 and r.final_objects > 0]
    if not rows:
        return {"sessions": 0}
    objs = sum(r.final_objects for r in rows)
    secs = [r.active_seconds for r in rows]
    sugg = sum(r.ai_suggested for r in rows)
    return {
        "sessions": len(rows),
        "images": len({r.image_id for r in rows}),
        "objects": objs,
        "seconds_per_image_mean": round(mean(secs), 2),
        "seconds_per_image_median": round(median(secs), 2),
        "seconds_per_object": round(sum(secs) / objs, 2),
        "clicks_per_object": round(sum(r.clicks for r in rows) / objs, 2),
        "actions_per_object": round(sum(r.created + r.edited + r.deleted + r.ai_accepted for r in rows) / objs, 2),
        "ai_acceptance_rate": round(sum(r.ai_accepted for r in rows) / sugg, 3) if sugg else None,
    }


@router.get("/{project_id}/stats")
def project_stats(project_id: int, db: Session = Depends(get_session)):
    get_project_or_404(db, project_id)
    rows = _sessions(db, project_id)
    manual = _summarise([r for r in rows if r.mode == "manual"])
    assisted = _summarise([r for r in rows if r.mode == "assisted"])
    speedup = None
    if manual.get("sessions") and assisted.get("sessions"):
        speedup = {
            "time_per_object": round(manual["seconds_per_object"] / max(assisted["seconds_per_object"], 1e-9), 2),
            "clicks_per_object": round(manual["clicks_per_object"] / max(assisted["clicks_per_object"], 1e-9), 2),
            "time_saved_pct": round(100 * (1 - assisted["seconds_per_object"] / manual["seconds_per_object"]), 1),
        }
    return {"manual": manual, "assisted": assisted, "speedup": speedup}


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

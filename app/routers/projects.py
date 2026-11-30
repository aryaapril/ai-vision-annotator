"""Projects, label classes and dataset export."""
from __future__ import annotations

import shutil

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import settings
from ..db import Annotation, Image, LabelClass, Project, get_session
from ..schemas import LabelClassIn, LabelClassOut, ProjectIn, ProjectOut, ProjectPatch
from ..ai import registry
from ..services import active_learning, model_check
from ..services.export import FORMATS, build_export_zip

router = APIRouter(prefix="/api/projects", tags=["projects"])

# Perceptually distinct palette (Sasha Trubetskoy's 20 colours, first 16).
PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45",
    "#fabed4", "#469990", "#dcbeff", "#9a6324", "#fffac8", "#800000", "#aaffc3", "#808000",
]


def get_project_or_404(db: Session, project_id: int) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(404, f"project {project_id} not found")
    return project


def _project_out(db: Session, p: Project) -> ProjectOut:
    n_images = db.scalar(select(func.count(Image.id)).where(Image.project_id == p.id)) or 0
    n_done = db.scalar(select(func.count(Image.id)).where(Image.project_id == p.id, Image.status == "done")) or 0
    n_ann = (
        db.scalar(
            select(func.count(Annotation.id))
            .join(Image)
            .where(Image.project_id == p.id, Annotation.status == "accepted")
        )
        or 0
    )
    n_pending = (
        db.scalar(
            select(func.count(Annotation.id))
            .join(Image)
            .where(Image.project_id == p.id, Annotation.status == "pending")
        )
        or 0
    )
    out = ProjectOut.model_validate(p)
    out.num_images, out.num_done, out.num_annotations, out.num_pending = n_images, n_done, n_ann, n_pending
    out.cover_image_ids = list(db.scalars(select(Image.id).where(Image.project_id == p.id).order_by(Image.id).limit(4)))
    return out


def _add_class(db: Session, project: Project, name: str, color: str | None = None) -> LabelClass:
    name = name.strip()
    if any(c.name.lower() == name.lower() for c in project.classes):
        raise HTTPException(409, f"class {name!r} already exists")
    lc = LabelClass(name=name, color=color or PALETTE[len(project.classes) % len(PALETTE)])
    project.classes.append(lc)
    return lc


@router.get("", response_model=list[ProjectOut])
def list_projects(db: Session = Depends(get_session)):
    projects = db.scalars(select(Project).order_by(Project.id.desc())).all()
    return [_project_out(db, p) for p in projects]


@router.post("", response_model=ProjectOut, status_code=201)
def create_project(body: ProjectIn, db: Session = Depends(get_session)):
    project = Project(name=body.name.strip(), description=body.description)
    db.add(project)
    seen = set()
    for name in body.classes:
        if name.strip() and name.strip().lower() not in seen:
            seen.add(name.strip().lower())
            _add_class(db, project, name)
    db.commit()
    return _project_out(db, project)


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(project_id: int, db: Session = Depends(get_session)):
    return _project_out(db, get_project_or_404(db, project_id))


@router.patch("/{project_id}", response_model=ProjectOut)
def update_project(project_id: int, body: ProjectPatch, db: Session = Depends(get_session)):
    project = get_project_or_404(db, project_id)
    if body.name is not None:
        project.name = body.name.strip()
    if body.description is not None:
        project.description = body.description
    db.commit()
    return _project_out(db, project)


@router.delete("/{project_id}", status_code=204)
def delete_project(project_id: int, db: Session = Depends(get_session)):
    project = get_project_or_404(db, project_id)
    if any(r.status in ("queued", "running") for r in project.finetune_runs):
        raise HTTPException(409, "this project's model is still training; delete it when training has finished")
    db.delete(project)
    db.commit()
    # Everything stored for the project goes too. SQLite can give a deleted id to a new project, which must
    # never inherit old fine-tuning runs (their training folders), model-check results or cached models.
    shutil.rmtree(settings.projects_dir / str(project_id), ignore_errors=True)
    ft_dir = settings.finetune_dir / f"project_{project_id}"
    registry.forget_finetuned(ft_dir)
    shutil.rmtree(ft_dir, ignore_errors=True)
    model_check.forget(project_id)
    active_learning.forget(project_id)


# ---------------------------------------------------------------- classes
@router.post("/{project_id}/classes", response_model=LabelClassOut, status_code=201)
def add_class(project_id: int, body: LabelClassIn, db: Session = Depends(get_session)):
    project = get_project_or_404(db, project_id)
    lc = _add_class(db, project, body.name, body.color)
    db.commit()
    return lc


@router.patch("/{project_id}/classes/{class_id}", response_model=LabelClassOut)
def update_class(project_id: int, class_id: int, body: LabelClassIn, db: Session = Depends(get_session)):
    lc = db.get(LabelClass, class_id)
    if lc is None or lc.project_id != project_id:
        raise HTTPException(404, "class not found")
    if any(c.id != class_id and c.name.lower() == body.name.strip().lower() for c in lc.project.classes):
        raise HTTPException(409, f"class {body.name!r} already exists")
    lc.name = body.name.strip()
    if body.color:
        lc.color = body.color
    db.commit()
    return lc


@router.delete("/{project_id}/classes/{class_id}", status_code=204)
def delete_class(project_id: int, class_id: int, db: Session = Depends(get_session)):
    lc = db.get(LabelClass, class_id)
    if lc is None or lc.project_id != project_id:
        raise HTTPException(404, "class not found")
    # Annotations of a deleted class would be orphaned; remove them explicitly.
    for a in db.scalars(select(Annotation).where(Annotation.class_id == class_id)):
        db.delete(a)
    db.delete(lc)
    db.commit()


# ---------------------------------------------------------------- export
@router.get("/{project_id}/export")
def export_project(
    project_id: int,
    background: BackgroundTasks,
    format: str = Query("coco", description=f"one of {', '.join(FORMATS)}"),
    include_pending: bool = Query(False, description="also export AI suggestions not yet reviewed"),
    only_done: bool = Query(False, description="only images marked as done"),
    db: Session = Depends(get_session),
):
    if format not in FORMATS:
        raise HTTPException(422, f"format must be one of {FORMATS}")
    project = get_project_or_404(db, project_id)
    zip_path = build_export_zip(db, project, format, include_pending, only_done)  # type: ignore[arg-type]
    background.add_task(shutil.rmtree, zip_path.parent, True)
    return FileResponse(zip_path, media_type="application/zip", filename=zip_path.name)

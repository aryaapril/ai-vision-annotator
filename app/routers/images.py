"""Image upload / listing / serving, annotations CRUD and interaction logs."""
from __future__ import annotations

import io
import uuid
import zipfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image as PILImage
from PIL import ImageOps, UnidentifiedImageError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import settings
from ..db import Annotation, AnnotationSession, Image, get_session
from ..geometry import clip_xywh, polygons_bbox
from ..schemas import AnnotationOut, AnnotationsPut, ImageOut, ImagePatch, SessionIn
from ..services.export import image_path
from .projects import get_project_or_404

router = APIRouter(prefix="/api", tags=["images"])

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def get_image_or_404(db: Session, image_id: int) -> Image:
    img = db.get(Image, image_id)
    if img is None:
        raise HTTPException(404, f"image {image_id} not found")
    return img


def thumb_path(img: Image) -> Path:
    return settings.projects_dir / str(img.project_id) / "thumbs" / (Path(img.filename).stem + ".jpg")


def _image_out(img: Image, counts: dict[int, tuple[int, int]] | None = None) -> ImageOut:
    out = ImageOut.model_validate(img)
    if counts is not None:
        out.num_annotations, out.num_pending = counts.get(img.id, (0, 0))
    else:
        out.num_annotations = sum(a.status == "accepted" for a in img.annotations)
        out.num_pending = sum(a.status == "pending" for a in img.annotations)
    return out


def _store_image(project_id: int, name: str, data: bytes) -> tuple[str, int, int]:
    """Validate, EXIF-normalise and store one image. Returns (filename, w, h)."""
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise ValueError(f"unsupported file type {ext or '(none)'}")
    try:
        pil = PILImage.open(io.BytesIO(data))
        pil.load()
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"not a valid image: {e}") from e

    # Bake EXIF orientation into pixels so browser, model and export agree on
    # coordinates (a classic source of silently misaligned labels).
    orientation = pil.getexif().get(0x0112, 1)
    pil = ImageOps.exif_transpose(pil)
    reencode = orientation not in (1, None) or ext in {".tif", ".tiff", ".bmp", ".webp"}
    if pil.mode not in ("RGB", "L"):
        pil = pil.convert("RGB")

    img_dir = settings.projects_dir / str(project_id) / "images"
    th_dir = settings.projects_dir / str(project_id) / "thumbs"
    img_dir.mkdir(parents=True, exist_ok=True)
    th_dir.mkdir(parents=True, exist_ok=True)

    stem = uuid.uuid4().hex
    if reencode:
        filename = stem + (".png" if ext == ".png" else ".jpg")
        pil.save(img_dir / filename, quality=95)
    else:
        filename = stem + (".jpg" if ext == ".jpeg" else ext)
        (img_dir / filename).write_bytes(data)

    thumb = pil.copy()
    thumb.thumbnail((settings.thumbnail_size, settings.thumbnail_size))
    thumb.convert("RGB").save(th_dir / (stem + ".jpg"), quality=80)
    return filename, pil.width, pil.height


def _iter_upload(upload: UploadFile, data: bytes):
    """Yield (name, bytes) for a plain image or each image inside a zip."""
    if Path(upload.filename or "").suffix.lower() == ".zip":
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for info in zf.infolist():
                n = info.filename
                if info.is_dir() or "__MACOSX" in n or Path(n).name.startswith("."):
                    continue
                if Path(n).suffix.lower() in ALLOWED_EXT:
                    yield Path(n).name, zf.read(info)
    else:
        yield upload.filename or "image", data


# ---------------------------------------------------------------- images
@router.post("/projects/{project_id}/images", status_code=201)
async def upload_images(project_id: int, files: list[UploadFile] = File(...), db: Session = Depends(get_session)):
    project = get_project_or_404(db, project_id)
    created, errors = [], []
    limit = settings.max_upload_mb * 1024 * 1024
    for up in files:
        data = await up.read()
        if len(data) > limit and not (up.filename or "").lower().endswith(".zip"):
            errors.append({"file": up.filename, "error": f"larger than {settings.max_upload_mb} MB"})
            continue
        try:
            for name, blob in _iter_upload(up, data):
                try:
                    filename, w, h = _store_image(project.id, name, blob)
                except ValueError as e:
                    errors.append({"file": name, "error": str(e)})
                    continue
                img = Image(project_id=project.id, filename=filename, original_name=name, width=w, height=h)
                db.add(img)
                created.append(img)
        except zipfile.BadZipFile:
            errors.append({"file": up.filename, "error": "corrupt zip file"})
    db.commit()
    return {"created": [_image_out(i, {}) for i in created], "errors": errors}


@router.get("/projects/{project_id}/images", response_model=list[ImageOut])
def list_images(
    project_id: int,
    order: str = Query("upload", pattern="^(upload|uncertainty)$",
                       description="upload order, or active learning: most uncertain first, done images last"),
    db: Session = Depends(get_session),
):
    get_project_or_404(db, project_id)
    images = list(db.scalars(select(Image).where(Image.project_id == project_id).order_by(Image.id)).all())
    if order == "uncertainty":
        images.sort(key=lambda i: (i.status == "done", i.uncertainty is None, -(i.uncertainty or 0.0), i.id))
    rows = db.execute(
        select(Annotation.image_id, Annotation.status, func.count())
        .join(Image)
        .where(Image.project_id == project_id)
        .group_by(Annotation.image_id, Annotation.status)
    ).all()
    counts: dict[int, list[int]] = {}
    for image_id, status, n in rows:
        c = counts.setdefault(image_id, [0, 0])
        c[0 if status == "accepted" else 1] += n
    return [_image_out(i, {k: tuple(v) for k, v in counts.items()}) for i in images]


@router.get("/images/{image_id}", response_model=ImageOut)
def get_image(image_id: int, db: Session = Depends(get_session)):
    return _image_out(get_image_or_404(db, image_id))


@router.patch("/images/{image_id}", response_model=ImageOut)
def update_image(image_id: int, body: ImagePatch, db: Session = Depends(get_session)):
    img = get_image_or_404(db, image_id)
    img.status = body.status
    db.commit()
    return _image_out(img)


@router.delete("/images/{image_id}", status_code=204)
def delete_image(image_id: int, db: Session = Depends(get_session)):
    img = get_image_or_404(db, image_id)
    for p in (image_path(img), thumb_path(img)):
        p.unlink(missing_ok=True)
    db.delete(img)
    db.commit()


def _cached_file(request: Request, path: Path, etag: str) -> Response:
    """Serve an image so the browser must revalidate it every time.

    SQLite reuses the ids of deleted rows, so after a project is deleted a new image can get the same URL
    (/api/images/<id>/file) as an old one. A time-based cache would then show the old picture. The ETag is the
    image's unique stored file name, so an unchanged image costs only a 304, and a reused id never shows the
    wrong picture."""
    headers = {"Cache-Control": "private, no-cache", "ETag": etag}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return FileResponse(path, headers=headers)


@router.get("/images/{image_id}/file")
def image_file(image_id: int, request: Request, db: Session = Depends(get_session)):
    img = get_image_or_404(db, image_id)
    path = image_path(img)
    if not path.exists():
        raise HTTPException(404, "image file missing on disk")
    return _cached_file(request, path, f'"{Path(img.filename).stem}"')


@router.get("/images/{image_id}/thumb")
def image_thumb(image_id: int, request: Request, db: Session = Depends(get_session)):
    img = get_image_or_404(db, image_id)
    path = thumb_path(img)
    if not path.exists():
        path = image_path(img)
    return _cached_file(request, path, f'"t-{Path(img.filename).stem}"')


# ---------------------------------------------------------------- annotations
@router.get("/images/{image_id}/annotations", response_model=list[AnnotationOut])
def get_annotations(image_id: int, db: Session = Depends(get_session)):
    return get_image_or_404(db, image_id).annotations


@router.put("/images/{image_id}/annotations", response_model=list[AnnotationOut])
def put_annotations(image_id: int, body: AnnotationsPut, db: Session = Depends(get_session)):
    """Replace the full annotation set of an image (idempotent autosave)."""
    img = get_image_or_404(db, image_id)
    valid_classes = {c.id for c in img.project.classes}
    for a in body.annotations:
        if a.class_id is not None and a.class_id not in valid_classes:
            raise HTTPException(422, f"class_id {a.class_id} does not belong to this project")
        if a.kind == "polygon" and not a.polygon:
            raise HTTPException(422, "polygon annotation without points")
        if a.kind == "bbox" and a.bbox is None:
            raise HTTPException(422, "bbox annotation without bbox")

    img.annotations.clear()
    db.flush()
    for a in body.annotations:
        bbox = polygons_bbox(a.polygon) if a.kind == "polygon" else a.bbox
        bbox = clip_xywh(bbox, img.width, img.height)
        if bbox[2] < 1 or bbox[3] < 1:
            continue  # degenerate, drop silently
        img.annotations.append(
            Annotation(
                class_id=a.class_id,
                kind=a.kind,
                bbox=[round(v, 2) for v in bbox],
                polygon=[[[round(x, 2), round(y, 2)] for x, y in ring] for ring in a.polygon],
                score=a.score,
                source=a.source,
                status=a.status,
            )
        )
    if img.status == "new" and img.annotations:
        img.status = "in_progress"
    db.commit()
    return img.annotations


# ---------------------------------------------------------------- interaction logs
@router.post("/images/{image_id}/sessions", status_code=201)
def log_session(image_id: int, body: SessionIn, db: Session = Depends(get_session)):
    img = get_image_or_404(db, image_id)
    s = AnnotationSession(image_id=img.id, **body.model_dump())
    db.add(s)
    db.commit()
    return {"id": s.id}

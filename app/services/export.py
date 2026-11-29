"""Dataset exporters: COCO, YOLO (detect / segment) and Pascal VOC.

Each exporter writes into a directory; ``build_export_zip`` bundles the
annotations together with the images into a single zip (the brief requires
"exported in a standard format together with its images").
"""
from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree as ET

from sqlalchemy.orm import Session

from ..config import settings
from ..db import Annotation, Image, Project
from ..geometry import clip_xywh, polygon_area

ExportFormat = Literal["coco", "yolo", "yolo-seg", "voc"]
FORMATS: tuple[str, ...] = ("coco", "yolo", "yolo-seg", "voc")


def image_path(img: Image) -> Path:
    return settings.projects_dir / str(img.project_id) / "images" / img.filename


def _export_name(img: Image) -> str:
    """Unique, human-readable file name inside the export: <id>_<original>."""
    stem = Path(img.original_name).stem.replace(" ", "_")
    return f"{img.id:06d}_{stem}{Path(img.filename).suffix.lower()}"


def _selected(project: Project, include_pending: bool, only_done: bool):
    for img in project.images:
        if only_done and img.status != "done":
            continue
        anns = [a for a in img.annotations if include_pending or a.status == "accepted"]
        yield img, anns


def _class_index(project: Project) -> dict[int, int]:
    """DB class id -> contiguous 0-based index (YOLO) / 1-based COCO id."""
    return {c.id: i for i, c in enumerate(project.classes)}


# ---------------------------------------------------------------- COCO
def write_coco(project: Project, out: Path, include_pending=False, only_done=False) -> dict:
    idx = _class_index(project)
    coco = {
        "info": {
            "description": project.name,
            "version": "1.0",
            "year": datetime.now().year,
            "contributor": "AI Vision Annotator",
            "date_created": datetime.now(timezone.utc).isoformat(),
        },
        "licenses": [],
        "categories": [{"id": idx[c.id] + 1, "name": c.name, "supercategory": "object"} for c in project.classes],
        "images": [],
        "annotations": [],
    }
    ann_id = 1
    for img, anns in _selected(project, include_pending, only_done):
        coco["images"].append(
            {"id": img.id, "file_name": f"images/{_export_name(img)}", "width": img.width, "height": img.height}
        )
        for a in anns:
            if a.class_id not in idx:
                continue
            bbox = clip_xywh(a.bbox, img.width, img.height)
            seg = [[c for p in ring for c in p] for ring in (a.polygon or [])]
            area = sum(polygon_area(r) for r in a.polygon) if a.polygon else bbox[2] * bbox[3]
            entry = {
                "id": ann_id,
                "image_id": img.id,
                "category_id": idx[a.class_id] + 1,
                "bbox": [round(v, 2) for v in bbox],
                "area": round(area, 2),
                "iscrowd": 0,
                "segmentation": [[round(v, 2) for v in s] for s in seg],
            }
            if a.score is not None:
                entry["score"] = round(a.score, 4)
            entry["attributes"] = {"source": a.source, "status": a.status}
            coco["annotations"].append(entry)
            ann_id += 1
    (out / "annotations.json").write_text(json.dumps(coco, indent=1), encoding="utf-8")
    return coco


# ---------------------------------------------------------------- YOLO
def _yolo_line_box(cls: int, bbox, w: int, h: int) -> str:
    x, y, bw, bh = clip_xywh(bbox, w, h)
    return f"{cls} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"


def _yolo_line_seg(cls: int, a: Annotation, w: int, h: int) -> str:
    if a.polygon:
        ring = max(a.polygon, key=polygon_area)
    else:  # box -> 4-point polygon so every object is represented
        x, y, bw, bh = clip_xywh(a.bbox, w, h)
        ring = [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]]
    coords = " ".join(f"{min(max(px / w, 0), 1):.6f} {min(max(py / h, 0), 1):.6f}" for px, py in ring)
    return f"{cls} {coords}"


def write_yolo(project: Project, out: Path, include_pending=False, only_done=False, segment=False) -> None:
    idx = _class_index(project)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    for img, anns in _selected(project, include_pending, only_done):
        lines = []
        for a in anns:
            if a.class_id not in idx:
                continue
            if segment:
                lines.append(_yolo_line_seg(idx[a.class_id], a, img.width, img.height))
            else:
                lines.append(_yolo_line_box(idx[a.class_id], a.bbox, img.width, img.height))
        (out / "labels" / (Path(_export_name(img)).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
    names = "\n".join(f"  {i}: {c.name}" for i, c in enumerate(project.classes))
    (out / "data.yaml").write_text(f"path: .\ntrain: images\nval: images\nnames:\n{names}\n", encoding="utf-8")
    (out / "classes.txt").write_text("\n".join(c.name for c in project.classes), encoding="utf-8")


# ---------------------------------------------------------------- Pascal VOC
def write_voc(project: Project, out: Path, include_pending=False, only_done=False) -> None:
    names = {c.id: c.name for c in project.classes}
    (out / "Annotations").mkdir(parents=True, exist_ok=True)
    for img, anns in _selected(project, include_pending, only_done):
        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = "images"
        ET.SubElement(root, "filename").text = _export_name(img)
        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(img.width)
        ET.SubElement(size, "height").text = str(img.height)
        ET.SubElement(size, "depth").text = "3"
        ET.SubElement(root, "segmented").text = "0"
        for a in anns:
            if a.class_id not in names:
                continue
            x, y, w, h = clip_xywh(a.bbox, img.width, img.height)
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = names[a.class_id]
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"
            bb = ET.SubElement(obj, "bndbox")
            # VOC uses 1-based inclusive pixel coordinates
            ET.SubElement(bb, "xmin").text = str(int(round(x)) + 1)
            ET.SubElement(bb, "ymin").text = str(int(round(y)) + 1)
            ET.SubElement(bb, "xmax").text = str(int(round(x + w)))
            ET.SubElement(bb, "ymax").text = str(int(round(y + h)))
        ET.indent(root)
        ET.ElementTree(root).write(out / "Annotations" / (Path(_export_name(img)).stem + ".xml"), encoding="utf-8")


# ---------------------------------------------------------------- bundle
README_TMPL = """# {name}

Exported by AI Vision Annotator on {date}.

* Format: {fmt}
* Images: {n_images}
* Objects: {n_objects}
* Classes: {classes}
* Included AI suggestions still pending review: {pending}
"""


def build_export_zip(
    db: Session,
    project: Project,
    fmt: ExportFormat,
    include_pending: bool = False,
    only_done: bool = False,
) -> Path:
    """Write the export into a temp dir and return the path of the zip."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}")
    tmp = Path(tempfile.mkdtemp(prefix="export_"))
    root = tmp / "dataset"
    (root / "images").mkdir(parents=True)

    n_images = n_objects = 0
    for img, anns in _selected(project, include_pending, only_done):
        src = image_path(img)
        if src.exists():
            shutil.copy2(src, root / "images" / _export_name(img))
        n_images += 1
        n_objects += len(anns)

    if fmt == "coco":
        write_coco(project, root, include_pending, only_done)
    elif fmt == "yolo":
        write_yolo(project, root, include_pending, only_done, segment=False)
    elif fmt == "yolo-seg":
        write_yolo(project, root, include_pending, only_done, segment=True)
    else:
        write_voc(project, root, include_pending, only_done)

    (root / "README.md").write_text(
        README_TMPL.format(
            name=project.name,
            date=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            fmt=fmt,
            n_images=n_images,
            n_objects=n_objects,
            classes=", ".join(c.name for c in project.classes),
            pending=include_pending,
        ),
        encoding="utf-8",
    )

    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in project.name)
    zip_path = tmp / f"{safe}_{fmt}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(root.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(root))
    shutil.rmtree(root, ignore_errors=True)
    return zip_path

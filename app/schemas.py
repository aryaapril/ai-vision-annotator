"""Pydantic request/response models for the REST API."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Point = list[float]  # [x, y]
Ring = list[Point]


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ------------------------------------------------------------------ classes
class LabelClassIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")


class LabelClassOut(ORM):
    id: int
    name: str
    color: str


# ------------------------------------------------------------------ projects
class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    classes: list[str] = Field(default_factory=list)


class ProjectPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = None


class ProjectOut(ORM):
    id: int
    name: str
    description: str
    created_at: datetime
    classes: list[LabelClassOut]
    detector_weights: str | None
    num_images: int = 0
    num_done: int = 0
    num_annotations: int = 0


# ------------------------------------------------------------------ images
class ImageOut(ORM):
    id: int
    project_id: int
    original_name: str
    width: int
    height: int
    status: str
    uncertainty: float | None = None
    num_annotations: int = 0
    num_pending: int = 0


class ImagePatch(BaseModel):
    status: Literal["new", "in_progress", "done"]


# ------------------------------------------------------------------ annotations
class AnnotationIn(BaseModel):
    class_id: int | None = None
    kind: Literal["bbox", "polygon"]
    bbox: list[float] | None = Field(default=None, description="[x, y, w, h]")
    polygon: list[Ring] = Field(default_factory=list)
    score: float | None = None
    source: Literal["manual", "detector", "open_vocab", "segmenter", "finetuned"] = "manual"
    status: Literal["accepted", "pending"] = "accepted"

    @field_validator("bbox")
    @classmethod
    def _bbox_len(cls, v):
        if v is not None and len(v) != 4:
            raise ValueError("bbox must be [x, y, w, h]")
        return v

    @field_validator("polygon")
    @classmethod
    def _rings(cls, v):
        for ring in v:
            if len(ring) < 3:
                raise ValueError("each polygon ring needs >= 3 points")
            for p in ring:
                if len(p) != 2:
                    raise ValueError("polygon points must be [x, y]")
        return v


class AnnotationOut(ORM):
    id: int
    class_id: int | None
    kind: str
    bbox: list[float]
    polygon: list[Ring]
    score: float | None
    source: str
    status: str


class AnnotationsPut(BaseModel):
    annotations: list[AnnotationIn]


# ------------------------------------------------------------------ sessions / logs
class SessionIn(BaseModel):
    mode: Literal["manual", "assisted"]
    started_at: datetime
    ended_at: datetime
    active_seconds: float = Field(ge=0)
    clicks: int = Field(default=0, ge=0)
    keystrokes: int = Field(default=0, ge=0)
    created: int = Field(default=0, ge=0)
    edited: int = Field(default=0, ge=0)
    deleted: int = Field(default=0, ge=0)
    ai_suggested: int = Field(default=0, ge=0)
    ai_accepted: int = Field(default=0, ge=0)
    ai_rejected: int = Field(default=0, ge=0)
    final_objects: int = Field(default=0, ge=0)
    annotator: str = ""


# ------------------------------------------------------------------ AI
class DetectRequest(BaseModel):
    # auto: closed-set COCO detector if every project class is a COCO class,
    #       fine-tuned model if one exists, else open-vocabulary.
    engine: Literal["auto", "detector", "open_vocab", "finetuned"] = "auto"
    conf: float = Field(default=0.05, ge=0.0, le=1.0)
    iou: float = Field(default=0.6, ge=0.0, le=1.0)
    # Restrict to these project class ids (default: all project classes).
    class_ids: list[int] | None = None
    # Also produce masks for every detection with the segmenter.
    with_masks: bool = False


class Suggestion(BaseModel):
    class_id: int | None
    label: str
    bbox: list[float]  # [x, y, w, h]
    polygon: list[Ring] = Field(default_factory=list)
    score: float
    source: str


class DetectResponse(BaseModel):
    engine: str
    model: str
    device: str
    inference_ms: float
    suggestions: list[Suggestion]
    unmapped_labels: list[str] = Field(default_factory=list)


class SegmentRequest(BaseModel):
    points: list[Point] = Field(default_factory=list)
    labels: list[int] = Field(default_factory=list, description="1 = foreground, 0 = background")
    box: list[float] | None = Field(default=None, description="[x1, y1, x2, y2]")
    simplify: float = Field(default=1.0, ge=0.0, le=20.0, description="polygon tolerance in px")

    @field_validator("labels")
    @classmethod
    def _labels(cls, v):
        if any(l not in (0, 1) for l in v):
            raise ValueError("labels must be 0 or 1")
        return v


class SegmentResponse(BaseModel):
    polygon: list[Ring]
    bbox: list[float]
    score: float
    area: float
    model: str
    inference_ms: float


class BoxesToMasksRequest(BaseModel):
    boxes: list[list[float]] = Field(description="list of [x, y, w, h]")
    simplify: float = Field(default=1.0, ge=0.0, le=20.0)


class BoxesToMasksResponse(BaseModel):
    polygons: list[list[Ring]]
    scores: list[float]
    model: str
    inference_ms: float


class FinetuneRequest(BaseModel):
    epochs: int = Field(default=50, ge=1, le=300)
    imgsz: int = Field(default=640, ge=320, le=1280)
    base_model: str | None = None
    # Number of leading layers to freeze. None = automatic: freeze the
    # pretrained backbone (10 layers) when few images are labelled. The rule is
    # justified by the ablation in eval/finetune_curve.py.
    freeze: int | None = Field(default=None, ge=0, le=22)


class RankRequest(BaseModel):
    engine: Literal["auto", "detector", "open_vocab", "finetuned"] = "auto"


class FinetuneRunOut(ORM):
    id: int
    status: str
    base_model: str
    epochs: int
    freeze: int
    num_images: int
    progress: float
    metrics: dict
    weights_path: str | None
    message: str
    created_at: datetime
    finished_at: datetime | None

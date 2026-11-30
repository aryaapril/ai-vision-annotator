"""Persistence layer: SQLite via SQLAlchemy 2.0 ORM.

Schema
------
Project 1─* LabelClass
Project 1─* Image 1─* Annotation
Image   1─* AnnotationSession   (interaction logs used for the effort study)
Project 1─* FinetuneRun
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterator

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from .config import settings


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Project(Base):
    __tablename__ = "projects"
    __table_args__ = {"sqlite_autoincrement": True}  # never reuse ids of deleted rows (new databases)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    # Path of a fine-tuned detector for this project (None = generic model).
    detector_weights: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    classes: Mapped[list["LabelClass"]] = relationship(
        back_populates="project", cascade="all, delete-orphan", order_by="LabelClass.id"
    )
    images: Mapped[list["Image"]] = relationship(
        back_populates="project", cascade="all, delete-orphan", order_by="Image.id"
    )
    finetune_runs: Mapped[list["FinetuneRun"]] = relationship(
        back_populates="project", cascade="all, delete-orphan", order_by="FinetuneRun.id"
    )


class LabelClass(Base):
    __tablename__ = "label_classes"

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(100))
    color: Mapped[str] = mapped_column(String(9), default="#e6194b")

    project: Mapped[Project] = relationship(back_populates="classes")


class Image(Base):
    __tablename__ = "images"
    __table_args__ = {"sqlite_autoincrement": True}  # never reuse ids of deleted rows (new databases)

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    filename: Mapped[str] = mapped_column(String(300))  # stored name on disk
    original_name: Mapped[str] = mapped_column(String(300))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    # new | in_progress | done
    status: Mapped[str] = mapped_column(String(20), default="new")
    # Active learning: model uncertainty for this image (higher = label first).
    uncertainty: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    project: Mapped[Project] = relationship(back_populates="images")
    annotations: Mapped[list["Annotation"]] = relationship(
        back_populates="image", cascade="all, delete-orphan", order_by="Annotation.id"
    )
    sessions: Mapped[list["AnnotationSession"]] = relationship(
        back_populates="image", cascade="all, delete-orphan"
    )


class Annotation(Base):
    __tablename__ = "annotations"

    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    class_id: Mapped[int | None] = mapped_column(
        ForeignKey("label_classes.id", ondelete="SET NULL"), nullable=True
    )
    # bbox | polygon
    kind: Mapped[str] = mapped_column(String(10))
    # [x, y, w, h] in image pixels (always present; derived for polygons)
    bbox: Mapped[list] = mapped_column(JSON)
    # list of rings, each ring [[x, y], ...]; empty for pure boxes
    polygon: Mapped[list] = mapped_column(JSON, default=list)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # manual | detector | open_vocab | segmenter | finetuned
    source: Mapped[str] = mapped_column(String(20), default="manual")
    # accepted | pending  (pending = AI suggestion not yet reviewed)
    status: Mapped[str] = mapped_column(String(10), default="accepted")

    image: Mapped[Image] = relationship(back_populates="annotations")


class AnnotationSession(Base):
    """One visit of an annotator to one image; aggregated interaction counters."""

    __tablename__ = "annotation_sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    # manual | assisted
    mode: Mapped[str] = mapped_column(String(10))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    active_seconds: Mapped[float] = mapped_column(Float)
    clicks: Mapped[int] = mapped_column(Integer, default=0)
    keystrokes: Mapped[int] = mapped_column(Integer, default=0)
    created: Mapped[int] = mapped_column(Integer, default=0)
    edited: Mapped[int] = mapped_column(Integer, default=0)
    deleted: Mapped[int] = mapped_column(Integer, default=0)
    ai_suggested: Mapped[int] = mapped_column(Integer, default=0)
    ai_accepted: Mapped[int] = mapped_column(Integer, default=0)
    ai_rejected: Mapped[int] = mapped_column(Integer, default=0)
    final_objects: Mapped[int] = mapped_column(Integer, default=0)
    annotator: Mapped[str] = mapped_column(String(100), default="")

    image: Mapped[Image] = relationship(back_populates="sessions")


class FinetuneRun(Base):
    __tablename__ = "finetune_runs"
    __table_args__ = {"sqlite_autoincrement": True}  # never reuse ids of deleted rows (new databases)

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    # queued | running | done | failed
    status: Mapped[str] = mapped_column(String(10), default="queued")
    base_model: Mapped[str] = mapped_column(String(200))
    epochs: Mapped[int] = mapped_column(Integer)
    freeze: Mapped[int] = mapped_column(Integer, default=0)
    num_images: Mapped[int] = mapped_column(Integer, default=0)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    weights_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    message: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    project: Mapped[Project] = relationship(back_populates="finetune_runs")

    @property
    def num_val(self) -> int | None:
        """Images in this run's validation split (the score shown in the UI is computed on these only)."""
        d = settings.finetune_dir / f"project_{self.project_id}" / f"run_{self.id}" / "dataset" / "images" / "val"
        return sum(1 for _ in d.iterdir()) if d.is_dir() else None


# --------------------------------------------------------------------------- engine

_engine = None
_SessionLocal: sessionmaker | None = None


def init_db(url: str | None = None) -> None:
    """Create the engine and tables. Safe to call more than once."""
    global _engine, _SessionLocal
    settings.ensure_dirs()
    url = url or f"sqlite:///{settings.db_path.as_posix()}"
    _engine = create_engine(url, connect_args={"check_same_thread": False})

    @event.listens_for(_engine, "connect")
    def _sqlite_pragmas(dbapi_conn, _):  # pragma: no cover - trivial
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA journal_mode=WAL")
        cur.close()

    Base.metadata.create_all(_engine)
    _migrate(_engine)
    _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)


# Columns added after the first release: (table, column, SQL type + default).
# create_all() never alters existing tables, so older databases get them here.
_ADDED_COLUMNS = [
    ("images", "uncertainty", "FLOAT"),
    ("finetune_runs", "freeze", "INTEGER NOT NULL DEFAULT 0"),
]


def _migrate(engine) -> None:
    with engine.begin() as conn:
        for table, column, ddl in _ADDED_COLUMNS:
            cols = {row[1] for row in conn.exec_driver_sql(f"PRAGMA table_info({table})")}
            if column not in cols:
                conn.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def get_session() -> Iterator[Session]:
    """FastAPI dependency yielding a DB session."""
    if _SessionLocal is None:
        init_db()
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()


def session_scope() -> Session:
    """Plain session for background jobs (caller must close)."""
    if _SessionLocal is None:
        init_db()
    return _SessionLocal()

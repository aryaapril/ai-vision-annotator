"""Active learning: label the most informative images first.

Uncertainty sampling (Settles, "Active Learning Literature Survey", 2009),
adapted to object detection: every suggestion with confidence p contributes its
binary entropy

    H(p) = -p log2 p - (1 - p) log2 (1 - p)        (0 when sure, 1 bit at p = 0.5)

and an image's score is the SUM over its suggestions (box-level scores
aggregated per image, cf. Brust et al., "Active Learning for Deep Object
Detection", VISAPP 2019). The sum favours images with many objects the model is
unsure about: labelling them gives the next fine-tuning round the most new
information. Whether this beats random selection is measured in
eval/finetune_curve.py (--strategies random uncertainty).

Limitation: an image where the model finds nothing at all scores 0, even though
it may contain objects the model has never seen.
"""
from __future__ import annotations

import logging
import math
import threading
from datetime import datetime, timezone

from ..db import Project, session_scope
from ..schemas import DetectRequest
from .detection import detect_image
from .export import image_path

log = logging.getLogger(__name__)

SCORE_CONF = 0.1  # suggestions below this are noise, not "uncertain objects"


class RankError(RuntimeError):
    pass


def binary_entropy(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def image_uncertainty(scores: list[float], min_conf: float = SCORE_CONF) -> float:
    """Sum of binary entropies of the detection confidences >= min_conf."""
    return float(sum(binary_entropy(s) for s in scores if s >= min_conf))


def most_uncertain(scores: dict, k: int) -> list:
    """Keys of the k highest scores (ties broken by key for determinism)."""
    return [key for key, _ in sorted(scores.items(), key=lambda kv: (-kv[1], str(kv[0])))[:k]]


# ------------------------------------------------------------------ background job
_jobs: dict[int, dict] = {}
_lock = threading.Lock()


def forget(project_id: int) -> None:
    """Drop a deleted project's ranking job state."""
    with _lock:
        _jobs.pop(project_id, None)


def status(project_id: int) -> dict:
    with _lock:
        return dict(_jobs.get(project_id, {"status": "idle"}))


def start(project_id: int, engine: str = "auto") -> dict:
    with _lock:
        if _jobs.get(project_id, {}).get("status") == "running":
            raise RankError("ranking is already running for this project")
        _jobs[project_id] = {"status": "running", "done": 0, "total": 0, "failed": 0, "engine": engine,
                             "started_at": datetime.now(timezone.utc).isoformat()}
    threading.Thread(target=_run, args=(project_id, engine), daemon=True).start()
    return status(project_id)


def _set(project_id: int, **kw) -> None:
    with _lock:
        _jobs[project_id].update(kw)


def _run(project_id: int, engine: str) -> None:
    db = session_scope()
    try:
        project = db.get(Project, project_id)
        todo = [i for i in project.images if i.status != "done"]
        _set(project_id, total=len(todo))
        req = DetectRequest(engine=engine, conf=SCORE_CONF)
        failed = 0
        for n, img in enumerate(todo, 1):
            try:
                resp = detect_image(project, img, str(image_path(img)), req)
                img.uncertainty = round(image_uncertainty([s.score for s in resp.suggestions]), 4)
            except Exception:  # noqa: BLE001 - one bad image must not stop the ranking
                log.exception("ranking failed for image %s", img.id)
                failed += 1
            if n % 10 == 0 or n == len(todo):
                db.commit()
                _set(project_id, done=n, failed=failed)
        _set(project_id, status="done", finished_at=datetime.now(timezone.utc).isoformat())
    except Exception as e:  # noqa: BLE001
        log.exception("ranking job failed")
        _set(project_id, status="failed", message=f"{type(e).__name__}: {e}")
    finally:
        db.close()

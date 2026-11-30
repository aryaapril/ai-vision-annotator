"""FastAPI application entry point.

Run locally:   uvicorn app.main:app --reload
Run in Docker: docker compose up
"""
from __future__ import annotations

import logging
import secrets
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .ai import registry
from .config import settings
from .db import init_db
from .routers import ai, images, projects, stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("annotator")
ACCESS_COOKIE = "annotator_key"


def _preload() -> None:
    for name, loader in (("detector", registry.detector), ("segmenter", registry.segmenter),
                         ("open_vocab", registry.open_vocab), ("visual_prompt", registry.visual_prompt)):
        try:
            loader()
            log.info("preloaded %s", name)
        except Exception:  # noqa: BLE001 - app must still start
            log.exception("could not preload %s", name)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    log.info("data dir: %s | device: %s", settings.data_dir, registry.device())
    if settings.preload_models:
        threading.Thread(target=_preload, daemon=True).start()
    yield


app = FastAPI(
    title="AI Vision Annotator",
    version=__version__,
    description="AI-assisted image annotation: detector pre-labelling, SAM click-to-segment, "
    "human-in-the-loop fine-tuning, COCO/YOLO/VOC export.",
    lifespan=lifespan,
)

@app.middleware("http")
async def require_access_key(request: Request, call_next):
    """With ACCESS_KEY set (public tunnel), refuse every request without the key. The key is given once
    in the URL (?key=...) and then kept in an HttpOnly cookie, so the frontend needs no changes."""
    key = settings.access_key
    if not key:
        return await call_next(request)
    given = request.query_params.get("key")
    if secrets.compare_digest(request.cookies.get(ACCESS_COOKIE, ""), key) or (given and secrets.compare_digest(given, key)):
        response = await call_next(request)
        if given:  # remember it for all later requests (API calls, images, thumbnails)
            response.set_cookie(ACCESS_COOKIE, key, httponly=True, samesite="lax",
                                secure=request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https")
        return response
    return PlainTextResponse("Access denied: open the link with ?key=<access key>.", status_code=401)


@app.middleware("http")
async def revalidate_frontend(request: Request, call_next):
    """The page and its scripts must never come from a stale browser cache: after an update (git pull +
    restart) the browser would otherwise keep running the old JavaScript. no-cache still allows the cache,
    but the browser asks first, and StaticFiles answers 304 while a file is unchanged."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


app.include_router(projects.router)
app.include_router(images.router)
app.include_router(ai.router)
app.include_router(stats.router)


@app.get("/api/health", tags=["meta"])
def health():
    return {"status": "ok", "version": __version__}


app.mount("/static", StaticFiles(directory=settings.frontend_dir), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(settings.frontend_dir / "index.html")

import io
import os
import tempfile
from pathlib import Path

import pytest
from PIL import Image

# Isolated data dir per test session; must be set before the app is imported.
_TMP = tempfile.mkdtemp(prefix="annotator_test_")
os.environ["DATA_DIR"] = _TMP
os.environ.setdefault("WEIGHTS_DIR", str(Path(__file__).resolve().parent.parent / "weights"))


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


def make_image(w=320, h=240, color=(120, 140, 160), fmt="JPEG", exif_orientation=None) -> bytes:
    img = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    kwargs = {}
    if exif_orientation:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        kwargs["exif"] = exif
    img.save(buf, fmt, **kwargs)
    return buf.getvalue()


@pytest.fixture
def project(client):
    r = client.post("/api/projects", json={"name": "Test", "classes": ["person", "car", "helmet"]})
    assert r.status_code == 201, r.text
    return r.json()

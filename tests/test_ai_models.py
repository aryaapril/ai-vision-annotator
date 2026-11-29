"""End-to-end AI tests with the real (small) models. Skipped with SKIP_MODEL_TESTS=1."""
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.getenv("SKIP_MODEL_TESTS") == "1", reason="model tests disabled")


@pytest.fixture(scope="module")
def bus(client):
    import ultralytics

    data = (Path(ultralytics.__file__).parent / "assets" / "bus.jpg").read_bytes()
    p = client.post("/api/projects", json={"name": "AI", "classes": ["person", "bus", "shoe"]}).json()
    img = client.post(f"/api/projects/{p['id']}/images", files=[("files", ("bus.jpg", data, "image/jpeg"))]).json()
    return p, img["created"][0]


def test_status(client):
    s = client.get("/api/ai/status").json()
    assert s["device"] in ("cpu", "cuda:0")
    assert set(s["models"]) == {"detector", "open_vocab", "segmenter", "visual_prompt"}


def test_detect_auto_is_hybrid(client, bus):
    p, img = bus
    r = client.post(f"/api/images/{img['id']}/ai/detect", json={"conf": 0.25})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["engine"] == "hybrid"  # person/bus are COCO, shoe is not
    by_cls = {c["name"]: c["id"] for c in p["classes"]}
    labels = [s["class_id"] for s in d["suggestions"]]
    assert by_cls["bus"] in labels and labels.count(by_cls["person"]) >= 3
    assert {s["source"] for s in d["suggestions"]} <= {"detector", "open_vocab"}


def test_also_seen_hints_objects_outside_the_project_classes(client):
    """A project with only "person": the bus is not suggested, but reported as an "also seen" hint."""
    import ultralytics

    data = (Path(ultralytics.__file__).parent / "assets" / "bus.jpg").read_bytes()
    p = client.post("/api/projects", json={"name": "only people", "classes": ["person"]}).json()
    img = client.post(f"/api/projects/{p['id']}/images", files=[("files", ("bus.jpg", data, "image/jpeg"))]).json()
    d = client.post(f"/api/images/{img['created'][0]['id']}/ai/detect", json={"conf": 0.25}).json()
    assert d["suggestions"] and {s["class_id"] for s in d["suggestions"]} == {p["classes"][0]["id"]}
    assert d["also_seen"].get("bus", 0) >= 1 and "person" not in d["also_seen"]


def test_finetuned_falls_back_for_unknown_classes(client, bus, tmp_path):
    """A fine-tune only knows the classes it was trained on. Classes added later ("shoe" here)
    must still get suggestions in auto mode, from the pretrained models."""
    import shutil

    from app.db import Project, session_scope
    from app.services.detection import detector_vocab

    p, img = bus
    # Stand-in for a finished fine-tuning run: any closed-set checkpoint at the usual path.
    best = tmp_path / "run_1" / "train" / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    detector_vocab()  # make sure the pretrained detector weights are present
    shutil.copy(Path(os.environ["WEIGHTS_DIR"]) / "yolo11n.pt", best)
    with session_scope() as db:
        db.get(Project, p["id"]).detector_weights = str(best)
        db.commit()
    try:
        d = client.post(f"/api/images/{img['id']}/ai/detect", json={"conf": 0.05}).json()
        assert d["engine"] == "finetuned+open_vocab"
        assert {s["source"] for s in d["suggestions"]} == {"finetuned", "open_vocab"}
        # Explicitly choosing the fine-tuned engine does not mix in other models.
        d = client.post(f"/api/images/{img['id']}/ai/detect", json={"conf": 0.05, "engine": "finetuned"}).json()
        assert d["engine"] == "finetuned" and {s["source"] for s in d["suggestions"]} == {"finetuned"}
    finally:
        with session_scope() as db:
            db.get(Project, p["id"]).detector_weights = None
            db.commit()


def test_detect_with_masks(client, bus):
    _, img = bus
    d = client.post(f"/api/images/{img['id']}/ai/detect", json={"conf": 0.5, "engine": "detector", "with_masks": True}).json()
    assert d["suggestions"] and all(s["polygon"] for s in d["suggestions"])


def test_segment_click_and_box(client, bus):
    _, img = bus
    assert client.post(f"/api/images/{img['id']}/ai/precompute").status_code == 200
    r = client.post(f"/api/images/{img['id']}/ai/segment", json={"points": [[740, 630]], "labels": [1]}).json()
    assert r["polygon"] and r["score"] > 0.5
    # whole-object heuristic: must pick a larger candidate than plain argmax would
    # (argmax = 68 px tall jacket patch; heuristic = 105 px torso on MobileSAM)
    assert r["bbox"][3] > 90
    r = client.post(f"/api/images/{img['id']}/ai/segment", json={"box": [670, 389, 810, 879]}).json()
    assert r["polygon"] and r["bbox"][3] > 350
    assert client.post(f"/api/images/{img['id']}/ai/segment", json={}).status_code == 422
    b = client.post(f"/api/images/{img['id']}/ai/boxes-to-masks", json={"boxes": [[670, 389, 140, 490], [52, 398, 196, 509]]}).json()
    assert len(b["polygons"]) == 2 and all(b["polygons"])


def test_open_vocab_class_changes_are_consistent():
    """Changing the class list reuses one cached CLIP text encoder, and switching back to a vocabulary
    gives exactly the same detections as before (no state leaks between vocabularies)."""
    import ultralytics

    from app.ai import registry

    ov = registry.open_vocab()
    img = str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg")
    first, _ = ov.predict(img, labels=["person", "bus"], conf=0.1)
    ov.predict(img, labels=["shoe", "window", "wheel"], conf=0.1)
    clip_obj = ov._clip
    again, _ = ov.predict(img, labels=["person", "bus"], conf=0.1)
    assert ov._clip is clip_obj  # loaded once, not per vocabulary change
    assert [(d.label, [round(v, 1) for v in d.bbox], round(d.score, 4)) for d in first] == \
           [(d.label, [round(v, 1) for v in d.bbox], round(d.score, 4)) for d in again]
    assert {d.label for d in first} >= {"person", "bus"}

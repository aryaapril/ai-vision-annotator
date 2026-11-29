"""Find-similar (YOLOE visual prompts) with the real model. Skipped with SKIP_MODEL_TESTS=1.

The class is deliberately called "player", and the examples come from a *different*
image: the model must find objects from what the user's boxes look like, not from a
class name or a hard-coded vocabulary.
"""
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.getenv("SKIP_MODEL_TESTS") == "1", reason="model tests disabled")


@pytest.fixture(scope="module")
def setup(client):
    import ultralytics

    assets = Path(ultralytics.__file__).parent / "assets"
    p = client.post("/api/projects", json={"name": "Similar", "classes": ["player", "unused"]}).json()
    files = [("files", (n, (assets / n).read_bytes(), "image/jpeg")) for n in ("zidane.jpg", "bus.jpg")]
    created = client.post(f"/api/projects/{p['id']}/images", files=files).json()["created"]
    imgs = {i["original_name"]: i for i in created}
    cls = {c["name"]: c["id"] for c in p["classes"]}
    return p, imgs, cls


def test_no_examples_is_409(client, setup):
    _, imgs, cls = setup
    r = client.post(f"/api/images/{imgs['bus.jpg']['id']}/ai/similar", json={"class_ids": [cls["unused"]]})
    assert r.status_code == 409


def test_examples_from_another_image(client, setup):
    _, imgs, cls = setup
    # One verified "player" box on zidane.jpg is the only example.
    ann = {"kind": "bbox", "class_id": cls["player"], "bbox": [750, 40, 400, 670], "status": "accepted"}
    assert client.put(f"/api/images/{imgs['zidane.jpg']['id']}/annotations", json={"annotations": [ann]}).status_code == 200

    r = client.post(f"/api/images/{imgs['bus.jpg']['id']}/ai/similar", json={"conf": 0.25, "with_masks": True})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["engine"] == "visual_prompt" and d["reference_images"] == 1
    players = [s for s in d["suggestions"] if s["class_id"] == cls["player"]]
    assert len(players) >= 3  # the people standing in front of the bus
    assert all(s["source"] == "visual_prompt" and s["polygon"] for s in players)


def test_example_on_same_image_is_not_suggested_again(client, setup):
    _, imgs, cls = setup
    example = [50, 400, 195, 505]  # one person on bus.jpg, drawn but not saved yet
    r = client.post(
        f"/api/images/{imgs['bus.jpg']['id']}/ai/similar",
        json={"examples": [{"class_id": cls["player"], "bbox": example}], "use_project": False, "conf": 0.25},
    )
    d = r.json()
    assert d["reference_images"] == 0 and len(d["suggestions"]) >= 2
    from app.geometry import box_iou_xywh

    assert all(box_iou_xywh(s["bbox"], example) <= 0.7 for s in d["suggestions"])

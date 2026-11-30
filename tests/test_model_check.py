import os
import time
from pathlib import Path

import pytest

from app.services.model_check import apply_provenance, average_precision, at_threshold, effort, match, summarise, verdict


def g(cid, x, y, w=10, h=10):
    return {"class_id": cid, "bbox": [x, y, w, h]}


def p(cid, x, y, s, w=10, h=10):
    return {"class_id": cid, "bbox": [x, y, w, h], "score": s}


def test_match_is_class_aware_and_one_to_one():
    gts = [g(1, 0, 0), g(2, 50, 50)]
    preds = [p(1, 0, 0, 0.9), p(1, 1, 1, 0.8), p(1, 50, 50, 0.7)]  # duplicate + wrong class
    ious, fp, fn = match(gts, preds)
    assert len(ious) == 1 and ious[0] == 1.0 and fp == 2 and fn == 1


def test_average_precision():
    # perfect ranking -> AP 1; a false positive ranked first halves precision at the first hit
    assert average_precision([([g(1, 0, 0)], [p(1, 0, 0, 0.9)])], 1) == pytest.approx(1.0)
    ap = average_precision([([g(1, 0, 0)], [p(1, 80, 80, 0.9), p(1, 0, 0, 0.5)])], 1)
    assert ap == pytest.approx(0.5)
    assert average_precision([([g(1, 0, 0)], [])], 2) is None  # class absent -> undefined


def test_threshold_and_effort():
    data = [([g(1, 0, 0), g(1, 40, 0)], [p(1, 0, 0, 0.9), p(1, 2, 0, 0.3), p(1, 80, 80, 0.2)])]
    lo, hi = at_threshold(data, 0.1), at_threshold(data, 0.5)
    assert (lo["tp"], lo["fp"], lo["fn"]) == (1, 2, 1)
    assert (hi["tp"], hi["fp"], hi["fn"]) == (1, 0, 1) and hi["f1"] > lo["f1"]
    e = effort(hi)  # 1 accepted (1.6 s) + 1 drawn (7 s) vs 2 drawn (14 s)
    assert e["assisted_s"] == pytest.approx(8.6) and e["manual_s"] == pytest.approx(14.0)
    r = summarise(data, {1: "a"}, [{"id": 1, "file": "x"}])
    assert r["best"]["threshold"] >= 0.25 and r["verdict"]["level"] in {"strong", "good", "fair", "weak"}


def test_health(client, project):
    from tests.conftest import make_image

    cls = {c["name"]: c["id"] for c in project["classes"]}
    img = client.post(f"/api/projects/{project['id']}/images",
                      files=[("files", ("a.jpg", make_image(), "image/jpeg"))]).json()["created"][0]
    anns = [{"kind": "bbox", "class_id": cls["person"], "bbox": [10, 10, 100, 100], "status": "accepted"},
            {"kind": "bbox", "class_id": cls["car"], "bbox": [0, 0, 2, 2], "status": "accepted", "source": "detector"},
            {"kind": "bbox", "class_id": cls["car"], "bbox": [50, 50, 20, 20], "status": "pending", "source": "detector"}]
    client.put(f"/api/images/{img['id']}/annotations", json={"annotations": anns})
    h = client.get(f"/api/projects/{project['id']}/health").json()
    assert h["objects"] == 2 and h["pending_suggestions"] == 1 and h["ai_share"] == 0.5
    assert h["box_sizes"]["tiny"] == 1 and sum(h["box_sizes"].values()) == 2
    w = " ".join(h["warnings"])
    assert "helmet" in w and "unreviewed" in w and "4 px" in w


@pytest.mark.skipif(os.getenv("SKIP_MODEL_TESTS") == "1", reason="model tests disabled")
def test_model_check_end_to_end(client):
    import ultralytics

    assets = Path(ultralytics.__file__).parent / "assets"
    pr = client.post("/api/projects", json={"name": "Check", "classes": ["person"]}).json()
    pid, cid = pr["id"], pr["classes"][0]["id"]
    r = client.post(f"/api/projects/{pid}/model-check", json={"engine": "auto"})
    assert r.status_code == 409 and "at least 3" in r.json()["detail"]  # no verified images yet

    boxes = {"bus.jpg": [[50, 400, 195, 505], [222, 405, 125, 450], [668, 392, 142, 487]],
             "zidane.jpg": [[747, 41, 393, 674], [123, 196, 590, 520]]}
    files = [("files", (n, (assets / n).read_bytes(), "image/jpeg")) for n in ("bus.jpg", "zidane.jpg", "bus.jpg")]
    for img in client.post(f"/api/projects/{pid}/images", files=files).json()["created"]:
        anns = [{"kind": "bbox", "class_id": cid, "bbox": b, "status": "accepted"} for b in boxes[img["original_name"]]]
        client.put(f"/api/images/{img['id']}/annotations", json={"annotations": anns})
        client.patch(f"/api/images/{img['id']}", json={"status": "done"})

    for engine in ("auto", "similar"):
        assert client.post(f"/api/projects/{pid}/model-check", json={"engine": engine}).status_code == 202
        for _ in range(600):
            s = client.get(f"/api/projects/{pid}/model-check").json()
            if s["status"] != "running":
                break
            time.sleep(0.2)
        assert s["status"] == "done", s
        r = s["results"][engine]
        assert r["n_images"] == 3 and r["n_objects"] == 8
        assert r["per_class"][0]["class"] == "person" and r["map50"] > 0.5
        assert r["effort"]["time_saved_pct"] > 0 and r["verdict"]["title"]
        assert r["provenance"] == {"total": 8, "from_this_engine": 0, "by_hand": 8} and not r["circular"]


def test_ground_truth_from_the_engine_itself_is_flagged():
    """If the verified boxes are mostly this engine's own accepted suggestions, its misses are missing from the
    ground truth: the check must say so instead of rating the engine "strong"."""
    strong = {"verdict": {"level": "strong", "title": "Strong", "advice": ""}}
    r = apply_provenance(dict(strong), ["detector"] * 87 + ["open_vocab"] * 13, "auto")
    assert r["circular"] and r["verdict"]["level"] == "caution" and "100 of your 100" in r["verdict"]["advice"]
    r = apply_provenance(dict(strong), ["manual"] * 6 + ["detector"] * 4, "auto")
    assert not r["circular"] and r["verdict"]["level"] == "strong" and r["provenance"]["by_hand"] == 6
    # find similar is graded against visual_prompt suggestions, not detector ones
    r = apply_provenance(dict(strong), ["detector"] * 10, "similar")
    assert not r["circular"] and r["provenance"]["from_this_engine"] == 0
    # "only YOLO11" is not circular on boxes YOLO-World proposed
    r = apply_provenance(dict(strong), ["open_vocab"] * 10, "detector")
    assert not r["circular"] and r["provenance"]["from_this_engine"] == 0


def test_verdict_wording_matches_the_numbers():
    best = {"f1": 0.54, "precision": 0.71, "recall": 0.44, "threshold": 0.05}
    v = verdict(best, 30.0)
    assert "mostly right (71% correct)" in v["advice"] and "almost always" not in v["advice"]
    assert "~25" not in v["advice"]


def test_finetuned_scored_on_every_image_it_never_trained_on(tmp_path):
    """Validation images and images marked done after training are unseen; training images never count."""
    from types import SimpleNamespace

    from app.services.model_check import not_trained_on

    run = tmp_path / "run_1"
    (run / "train" / "weights").mkdir(parents=True)
    (run / "dataset" / "images" / "train").mkdir(parents=True)
    for name in ("a.jpg", "b.jpg"):
        (run / "dataset" / "images" / "train" / name).write_bytes(b"")
    imgs = [SimpleNamespace(id=i, original_name=n, filename=n) for i, n in enumerate(["a.jpg", "b.jpg", "c.jpg", "d.png"])]
    kept, note = not_trained_on(imgs, str(run / "train" / "weights" / "best.pt"))
    assert [i.filename for i in kept] == ["c.jpg", "d.png"] and "after training" in note

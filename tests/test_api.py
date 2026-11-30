import io
import json
import zipfile
from xml.etree import ElementTree as ET

from conftest import make_image


def upload(client, pid, files):
    return client.post(f"/api/projects/{pid}/images", files=[("files", f) for f in files])


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_project_crud(client):
    r = client.post("/api/projects", json={"name": "P", "classes": ["a", "b", "A"]})
    p = r.json()
    assert [c["name"] for c in p["classes"]] == ["a", "b"]  # case-insensitive dedupe
    assert client.patch(f"/api/projects/{p['id']}", json={"name": "P2"}).json()["name"] == "P2"
    assert client.post(f"/api/projects/{p['id']}/classes", json={"name": "B"}).status_code == 409
    c = client.post(f"/api/projects/{p['id']}/classes", json={"name": "c", "color": "#112233"}).json()
    assert c["color"] == "#112233"
    assert client.delete(f"/api/projects/{p['id']}").status_code == 204
    assert client.get(f"/api/projects/{p['id']}").status_code == 404


def test_upload_validation_and_zip(client, project):
    pid = project["id"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a/one.jpg", make_image())
        zf.writestr("two.png", make_image(fmt="PNG"))
        zf.writestr("__MACOSX/._one.jpg", b"junk")
        zf.writestr("notes.txt", b"ignored")
    r = upload(client, pid, [
        ("x.jpg", make_image(), "image/jpeg"),
        ("bad.jpg", b"not an image", "image/jpeg"),
        ("doc.pdf", b"%PDF", "application/pdf"),
        ("batch.zip", buf.getvalue(), "application/zip"),
    ]).json()
    assert len(r["created"]) == 3
    assert {e["file"] for e in r["errors"]} == {"bad.jpg", "doc.pdf"}
    imgs = client.get(f"/api/projects/{pid}/images").json()
    assert len(imgs) == 3
    assert client.get(f"/api/images/{imgs[0]['id']}/file").status_code == 200
    assert client.get(f"/api/images/{imgs[0]['id']}/thumb").status_code == 200


def test_exif_orientation_is_baked_in(client, project):
    # Orientation 6 = rotate 90° CW: a 320x240 file must be shown as 240x320.
    r = upload(client, project["id"], [("rot.jpg", make_image(320, 240, exif_orientation=6), "image/jpeg")]).json()
    img = r["created"][0]
    assert (img["width"], img["height"]) == (240, 320)


def _seed(client, project):
    pid = project["id"]
    img = upload(client, pid, [("s.jpg", make_image(400, 300), "image/jpeg")]).json()["created"][0]
    person, car, helmet = (c["id"] for c in project["classes"])
    anns = [
        {"class_id": person, "kind": "bbox", "bbox": [10, 20, 100, 50]},
        {"class_id": car, "kind": "polygon", "polygon": [[[200, 100], [300, 100], [300, 200], [200, 200]]]},
        {"class_id": helmet, "kind": "bbox", "bbox": [50, 50, 20, 20], "status": "pending", "score": 0.4, "source": "open_vocab"},
        {"class_id": person, "kind": "bbox", "bbox": [390, 290, 50, 50]},  # partially outside -> clipped
    ]
    r = client.put(f"/api/images/{img['id']}/annotations", json={"annotations": anns})
    assert r.status_code == 200, r.text
    return img, r.json()


def test_annotations_roundtrip(client, project):
    img, saved = _seed(client, project)
    assert len(saved) == 4
    assert saved[1]["bbox"] == [200, 100, 100, 100]  # derived from polygon
    assert saved[3]["bbox"] == [390, 290, 10, 10]  # clipped to image
    got = client.get(f"/api/images/{img['id']}/annotations").json()
    assert [a["status"] for a in got] == ["accepted", "accepted", "pending", "accepted"]
    assert client.get(f"/api/images/{img['id']}").json()["status"] == "in_progress"


def test_annotation_validation(client, project):
    img, _ = _seed(client, project)
    other = client.post("/api/projects", json={"name": "other", "classes": ["x"]}).json()
    bad_class = {"annotations": [{"class_id": other["classes"][0]["id"], "kind": "bbox", "bbox": [0, 0, 5, 5]}]}
    assert client.put(f"/api/images/{img['id']}/annotations", json=bad_class).status_code == 422
    bad_poly = {"annotations": [{"kind": "polygon", "polygon": [[[0, 0], [1, 1]]]}]}
    assert client.put(f"/api/images/{img['id']}/annotations", json=bad_poly).status_code == 422
    bad_bbox = {"annotations": [{"kind": "bbox", "bbox": [0, 0, 5]}]}
    assert client.put(f"/api/images/{img['id']}/annotations", json=bad_bbox).status_code == 422


def _zip(client, pid, fmt, **params):
    q = "&".join(f"{k}={str(v).lower()}" for k, v in params.items())
    r = client.get(f"/api/projects/{pid}/export?format={fmt}&{q}")
    assert r.status_code == 200, r.text
    return zipfile.ZipFile(io.BytesIO(r.content))


def test_export_coco(client, project):
    from pycocotools.coco import COCO

    _seed(client, project)
    zf = _zip(client, project["id"], "coco")
    names = zf.namelist()
    assert "annotations.json" in names and any(n.startswith("images/") for n in names)
    data = json.loads(zf.read("annotations.json"))
    assert [c["name"] for c in data["categories"]] == ["person", "car", "helmet"]
    assert len(data["annotations"]) == 3  # pending suggestion excluded by default
    poly = next(a for a in data["annotations"] if a["segmentation"])
    assert poly["area"] == 10000
    # the official COCO API must be able to load it
    tmp = zf.extract("annotations.json", path=__import__("tempfile").mkdtemp())
    coco = COCO(tmp)
    assert len(coco.getAnnIds()) == 3
    with_pending = json.loads(_zip(client, project["id"], "coco", include_pending=True).read("annotations.json"))
    assert len(with_pending["annotations"]) == 4


def test_export_yolo_and_voc(client, project):
    _seed(client, project)
    zf = _zip(client, project["id"], "yolo")
    label = next(n for n in zf.namelist() if n.startswith("labels/") and n.endswith(".txt"))
    lines = zf.read(label).decode().splitlines()
    assert len(lines) == 3
    cls, cx, cy, w, h = lines[0].split()
    assert cls == "0" and abs(float(cx) - 60 / 400) < 1e-4 and abs(float(w) - 100 / 400) < 1e-4
    assert b"names:" in zf.read("data.yaml")

    seg = _zip(client, project["id"], "yolo-seg")
    seg_lines = seg.read(label).decode().splitlines()
    assert len(seg_lines[1].split()) == 1 + 2 * 4

    voc = _zip(client, project["id"], "voc")
    xml = next(n for n in voc.namelist() if n.endswith(".xml"))
    root = ET.fromstring(voc.read(xml))
    assert len(root.findall("object")) == 3
    bb = root.find("object/bndbox")
    assert bb.find("xmin").text == "11" and bb.find("xmax").text == "110"

    assert client.get(f"/api/projects/{project['id']}/export?format=xyz").status_code == 422


def test_sessions_and_stats(client, project):
    files = [(f"s{i}.jpg", make_image(color=(i * 20, 0, 0)), "image/jpeg") for i in range(11)]
    imgs = upload(client, project["id"], files).json()["created"]
    base = {"started_at": "2026-01-01T10:00:00Z", "ended_at": "2026-01-01T10:01:00Z"}

    def log(img, **kw):
        client.post(f"/api/images/{img['id']}/sessions", json={**base, **kw})

    for img in imgs[:4]:
        log(img, mode="manual", active_seconds=60, clicks=40, created=4, final_objects=4)
    for img in imgs[5:10]:
        log(img, mode="assisted", active_seconds=20, clicks=10, ai_suggested=5, ai_accepted=4, ai_rejected=1,
            final_objects=4)
    s = client.get(f"/api/projects/{project['id']}/stats").json()
    assert s["manual"]["images"] == 4 and s["speedup"] is None  # 4 < 5 manual images: no headline number

    log(imgs[4], mode="manual", active_seconds=50, clicks=30, created=3, final_objects=3)
    log(imgs[4], mode="manual", active_seconds=10, clicks=10, created=1, final_objects=4)  # 2nd visit: merged
    log(imgs[4], mode="manual", active_seconds=9, clicks=2, final_objects=4)  # only looked, pressed Done: ignored
    log(imgs[5], mode="manual", active_seconds=9, clicks=2, final_objects=4)  # no work: not a mixed image
    log(imgs[10], mode="manual", active_seconds=30, created=2, final_objects=2)
    log(imgs[10], mode="assisted", active_seconds=5, ai_accepted=2, final_objects=2)  # both modes: left out
    s = client.get(f"/api/projects/{project['id']}/stats").json()
    assert s["mixed_images"] == 1
    log(imgs[10], mode="manual", active_seconds=5, ai_accepted=1, final_objects=2)  # AI help in manual: left out
    assert (s["manual"]["images"], s["manual"]["objects"], s["manual"]["sessions"]) == (5, 20, 6)
    assert s["manual"]["seconds_per_object"] == 15
    assert s["assisted"]["seconds_per_object"] == 5
    assert s["speedup"]["time_per_object"] == 3
    assert s["assisted"]["ai_acceptance_rate"] == 0.8
    csv = client.get(f"/api/projects/{project['id']}/sessions.csv").text
    assert csv.splitlines()[0].startswith("id,image_id,mode")


def test_finetune_requires_done_images(client, project):
    r = client.post(f"/api/projects/{project['id']}/finetune", json={"epochs": 1})
    assert r.status_code == 409
    assert "at least" in r.json()["detail"]


def test_access_key_protects_every_request(client):
    """Behind a public tunnel (ACCESS_KEY set) nothing is reachable without the key; the key is given
    once in the URL and then remembered in a cookie. Without ACCESS_KEY the app is open (default)."""
    from app.config import settings

    object.__setattr__(settings, "access_key", "s3cret")
    try:
        client.cookies.clear()
        assert client.get("/api/projects").status_code == 401
        assert client.get("/").status_code == 401
        assert client.get("/static/js/app.js").status_code == 401
        assert client.get("/?key=wrong").status_code == 401
        r = client.get("/?key=s3cret")
        assert r.status_code == 200 and "annotator_key" in r.cookies
        assert client.get("/api/projects").status_code == 200  # cookie from now on
    finally:
        object.__setattr__(settings, "access_key", "")
        client.cookies.clear()
    assert client.get("/api/projects").status_code == 200


def test_reused_image_id_never_shows_old_picture(client):
    """SQLite reuses the id of a deleted image. The browser must not show the old cached picture for it."""
    a = client.post("/api/projects", json={"name": "Old", "classes": ["x"]}).json()
    old = upload(client, a["id"], [("a.jpg", make_image(color=(255, 0, 0)), "image/jpeg")]).json()["created"][0]
    r = client.get(f"/api/images/{old['id']}/file")
    etag = r.headers["etag"]
    assert "no-cache" in r.headers["cache-control"] and "max-age" not in r.headers["cache-control"]
    assert client.get(f"/api/images/{old['id']}/file", headers={"If-None-Match": etag}).status_code == 304

    client.delete(f"/api/projects/{a['id']}")
    b = client.post("/api/projects", json={"name": "New", "classes": ["x"]}).json()
    new = upload(client, b["id"], [("b.jpg", make_image(color=(0, 0, 255)), "image/jpeg")]).json()["created"][0]
    r = client.get(f"/api/images/{new['id']}/file", headers={"If-None-Match": etag})
    assert r.status_code == 200 and r.headers["etag"] != etag  # same id or not: a new picture is re-sent
    t = client.get(f"/api/images/{new['id']}/thumb")
    assert t.status_code == 200 and t.headers["etag"] != r.headers["etag"]
    client.delete(f"/api/projects/{b['id']}")


def test_frontend_is_revalidated_after_updates(client):
    """After git pull + restart the browser must load the new page and scripts, not a cached old copy."""
    for path in ("/", "/static/js/app.js", "/static/js/api.js"):
        r = client.get(path)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
        if path.startswith("/static/"):  # unchanged scripts cost only a 304
            assert client.get(path, headers={"If-None-Match": r.headers["etag"]}).status_code == 304
    assert "?r=2" in client.get("/static/js/api.js").text  # image URLs never hit pre-fix cache entries


def test_find_similar_examples_per_class(client, project):
    """With several classes, each class gets its own example images: a class missing from the most recently
    edited images must still get examples (this decides the model check of find similar)."""
    from app.db import Image, Project, session_scope
    from app.services.similar import reference_images

    person, car, _ = (c["id"] for c in project["classes"])
    files = [(f"r{i}.jpg", make_image(color=(0, i * 30, 0)), "image/jpeg") for i in range(4)]
    imgs = upload(client, project["id"], files).json()["created"]
    for img, cid in zip(imgs, [car, person, person, person]):  # car only on the oldest image
        client.put(f"/api/images/{img['id']}/annotations",
                   json={"annotations": [{"class_id": cid, "kind": "bbox", "bbox": [5, 5, 50, 50]}]})
    db = session_scope()
    try:
        p, target = db.get(Project, project["id"]), db.get(Image, imgs[3]["id"])
        refs = reference_images(db, p, target.id, {person, car}, limit=1)
        assert {r.id for r in refs} == {imgs[0]["id"], imgs[2]["id"]}  # one per class, the car image included
        assert len(reference_images(db, p, target.id, {person}, limit=8)) == 2
    finally:
        db.close()


def test_deleting_a_project_removes_everything_it_stored(client):
    """A new project may get a deleted project's id (SQLite): it must not inherit old fine-tuning folders,
    model-check results or cached models."""
    from app.ai import registry
    from app.config import settings
    from app.services import model_check

    p = client.post("/api/projects", json={"name": "Gone", "classes": ["x"]}).json()
    run = settings.finetune_dir / f"project_{p['id']}" / "run_1" / "dataset" / "images" / "train"
    run.mkdir(parents=True)
    (run / "old.jpg").write_bytes(b"")
    model_check._store(p["id"]).write_text('{"auto": {}}', encoding="utf-8")
    weights = settings.finetune_dir / f"project_{p['id']}" / "run_1" / "best.pt"
    weights.write_bytes(b"v1")
    calls = []
    registry.get_finetuned(str(weights), lambda: calls.append(1) or "model-v1")
    assert registry.get_finetuned(str(weights), lambda: "never") == "model-v1"  # cached while unchanged

    assert client.delete(f"/api/projects/{p['id']}").status_code == 204
    assert not (settings.finetune_dir / f"project_{p['id']}").exists()
    assert model_check.results(p["id"]) == {}
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"v2 new")  # a new model at the same path is loaded, not served from cache
    assert registry.get_finetuned(str(weights), lambda: "model-v2") == "model-v2"

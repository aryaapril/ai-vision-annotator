import os
import sqlite3
import time
from pathlib import Path

import pytest

from app.services.active_learning import binary_entropy, image_uncertainty, most_uncertain
from app.services.finetune import auto_freeze


def test_entropy_properties():
    assert binary_entropy(0.5) == pytest.approx(1.0)
    assert binary_entropy(0.99) < 0.1 and binary_entropy(0.01) < 0.1
    assert binary_entropy(0.3) == pytest.approx(binary_entropy(0.7))


def test_image_uncertainty_sums_and_ignores_noise():
    assert image_uncertainty([]) == 0
    assert image_uncertainty([0.05, 0.02]) == 0  # below SCORE_CONF: noise, not objects
    assert image_uncertainty([0.5, 0.5]) == pytest.approx(2.0)
    # two unsure objects are more informative than one sure + one unsure
    assert image_uncertainty([0.5, 0.45]) > image_uncertainty([0.95, 0.5])


def test_most_uncertain_is_deterministic():
    scores = {"a": 0.2, "b": 1.5, "c": 1.5, "d": 0.9}
    assert most_uncertain(scores, 3) == ["b", "c", "d"]
    assert most_uncertain(scores, 0) == []


def test_auto_freeze_rule():
    assert auto_freeze(10) == 10 and auto_freeze(49) == 10
    assert auto_freeze(50) == 0 and auto_freeze(500) == 0


def test_train_hparams_small_data_gets_enough_updates():
    import math

    from app.services.finetune import MIN_OPTIMIZER_STEPS, MIN_WARMUP_STEPS, train_hparams

    for n in (8, 10, 25, 50, 100, 1052):
        for gpu in (True, False):
            hp = train_hparams(n, 50, gpu=gpu)
            nb = math.ceil(n / hp["batch"])
            assert hp["nbs"] == hp["batch"]  # one weight update per batch, no accumulation
            assert nb >= 2  # at least two batches per epoch
            assert nb * hp["epochs"] >= MIN_OPTIMIZER_STEPS
            assert hp["epochs"] >= 50
            assert round(hp["warmup_epochs"] * nb) >= min(MIN_WARMUP_STEPS, nb * hp["epochs"] / 3) - 1
            assert hp["warmup_epochs"] >= 3  # never shorter than the Ultralytics default
            assert hp["patience"] > hp["warmup_epochs"]  # no early stop during warmup
    large = train_hparams(1052, 50, gpu=True)  # large data: Ultralytics' schedule unchanged
    assert (large["epochs"], large["warmup_epochs"]) == (50, 3.0)
    assert train_hparams(10, 50, gpu=True) == {"batch": 5, "nbs": 5, "epochs": 150, "warmup_epochs": 50.0,
                                               "optimizer": "AdamW", "lr0": 5e-5, "warmup_bias_lr": 0.0,
                                               "patience": 60}


def test_migration_adds_new_columns(tmp_path):
    """A database created before active learning existed gets the new columns."""
    from app import db as dbmod

    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, project_id INTEGER, filename TEXT, original_name TEXT,"
                " width INTEGER, height INTEGER, status TEXT, created_at TEXT, updated_at TEXT)")
    con.execute("CREATE TABLE finetune_runs (id INTEGER PRIMARY KEY, project_id INTEGER, status TEXT,"
                " base_model TEXT, epochs INTEGER)")
    con.commit()
    con.close()
    from sqlalchemy import create_engine

    eng = create_engine(f"sqlite:///{path.as_posix()}")
    dbmod._migrate(eng)
    dbmod._migrate(eng)  # idempotent
    con = sqlite3.connect(path)
    assert "uncertainty" in {r[1] for r in con.execute("PRAGMA table_info(images)")}
    assert "freeze" in {r[1] for r in con.execute("PRAGMA table_info(finetune_runs)")}


def test_order_param_validation(client, project):
    assert client.get(f"/api/projects/{project['id']}/images?order=nonsense").status_code == 422
    assert client.get(f"/api/projects/{project['id']}/rank").json()["status"] == "idle"


@pytest.mark.skipif(os.getenv("SKIP_MODEL_TESTS") == "1", reason="model tests disabled")
def test_rank_job_end_to_end(client):
    import ultralytics

    assets = Path(ultralytics.__file__).parent / "assets"
    p = client.post("/api/projects", json={"name": "AL", "classes": ["person", "bus", "tie"]}).json()
    files = [("files", (n, (assets / n).read_bytes(), "image/jpeg")) for n in ("bus.jpg", "zidane.jpg")]
    imgs = client.post(f"/api/projects/{p['id']}/images", files=files).json()["created"]
    client.patch(f"/api/images/{imgs[1]['id']}", json={"status": "done"})  # done images are not ranked

    assert client.post(f"/api/projects/{p['id']}/rank", json={}).status_code == 202
    for _ in range(120):
        s = client.get(f"/api/projects/{p['id']}/rank").json()
        if s["status"] != "running":
            break
        time.sleep(0.5)
    assert s["status"] == "done" and s["total"] == 1 and s["failed"] == 0
    ranked = client.get(f"/api/projects/{p['id']}/images?order=uncertainty").json()
    assert ranked[0]["id"] == imgs[0]["id"] and ranked[0]["uncertainty"] > 0
    assert ranked[-1]["status"] == "done" and ranked[-1]["uncertainty"] is None


def test_untrained_classes_fall_back_to_pretrained(tmp_path):
    """A fine-tune lists every project class, but a class with no training object can never be predicted:
    it must not count as covered (auto-label keeps using the pretrained models for it)."""
    import json

    from app.services.detection import trained_class_names
    from app.services.finetune import TRAIN_COUNTS_FILE

    best = tmp_path / "run_1" / "train" / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    assert trained_class_names(str(best)) is None  # older runs without the record: unchanged behaviour
    (tmp_path / "run_1" / TRAIN_COUNTS_FILE).write_text(json.dumps({"person": 38, "poster": 0, "cup": 2}))
    assert trained_class_names(str(best)) == {"person", "cup"}

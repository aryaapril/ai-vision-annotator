"""Download and prepare the evaluation datasets.

Each dataset answers a different question about a general-purpose
"annotate anything" tool:

1. COCO val2017 subset - everyday objects (80 classes)
   The closed-set detector was trained on COCO train2017, so val2017 measures
   the assistant on common classes. Used for detection mAP, SAM mask IoU and
   the effort simulation.

2. LVIS v1 val subset - "any object" (1,203 classes, long tail)
   Same kind of images, but exhaustive vocabulary incl. rare objects. Measures
   how well open-vocabulary detection (YOLO-World) covers arbitrary class
   names, split into rare / common / frequent classes.

3. African Wildlife - fine-tuning case study (4 classes)
   Buffalo and rhino are NOT COCO classes. Used to measure how quickly the
   in-app fine-tuning learns classes the generic models handle poorly.
   Source: Ultralytics (AGPL-3.0), https://docs.ultralytics.com/datasets/detect/african-wildlife/

4. Other image domains - brain-tumor (MRI), signature (scanned documents),
   medical-pills (product photos). One class each. Measures whether the AI
   assistance still helps outside everyday photos, where class names are poor
   text prompts (find-similar vs. YOLO-World, eval_similar.py).
   Source: Ultralytics (AGPL-3.0), https://docs.ultralytics.com/datasets/detect/

    python -m eval.datasets coco --n 500
    python -m eval.datasets lvis --n 500
    python -m eval.datasets wildlife
    python -m eval.datasets domains
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from .common import DATA_DIR

COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMG_URL = "http://images.cocodataset.org/val2017/{}"
LVIS_ANN_URL = "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip"
WILDLIFE_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/african-wildlife.zip"
WILDLIFE_CLASSES = ["buffalo", "elephant", "rhino", "zebra"]


def _download(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:.0f}/{total / 1e6:.0f} MB", end="", flush=True)
    print()
    tmp.rename(dst)
    return dst


# --------------------------------------------------------------------- COCO
def prepare_coco(n: int = 500, seed: int = 0) -> Path:
    """COCO val2017 subset: <DATA_DIR>/coco_val{n}/{images/, annotations.json}."""
    out = DATA_DIR / f"coco_val{n}"
    ann_out = out / "annotations.json"
    if ann_out.exists():
        print(f"exists: {out}")
        return out
    raw = DATA_DIR / "_raw"
    ann_zip = _download(COCO_ANN_URL, raw / "annotations_trainval2017.zip")
    full_json = raw / "instances_val2017.json"
    if not full_json.exists():
        with zipfile.ZipFile(ann_zip) as zf:
            with zf.open("annotations/instances_val2017.json") as src, open(full_json, "wb") as dst:
                shutil.copyfileobj(src, dst)
    coco = json.loads(full_json.read_text(encoding="utf-8"))

    # Sample images that contain at least one object (as a user's dataset would).
    has_ann = {a["image_id"] for a in coco["annotations"]}
    imgs = sorted((i for i in coco["images"] if i["id"] in has_ann), key=lambda i: i["id"])
    random.Random(seed).shuffle(imgs)
    imgs = sorted(imgs[:n], key=lambda i: i["id"])
    keep = {i["id"] for i in imgs}
    subset = {
        "info": {"description": f"COCO val2017 random subset n={n} seed={seed}"},
        "licenses": coco.get("licenses", []),
        "categories": coco["categories"],
        "images": imgs,
        "annotations": [a for a in coco["annotations"] if a["image_id"] in keep],
    }
    (out / "images").mkdir(parents=True, exist_ok=True)

    def fetch(img):
        _download(COCO_IMG_URL.format(img["file_name"]), out / "images" / img["file_name"])

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(fetch, imgs))
    ann_out.write_text(json.dumps(subset), encoding="utf-8")
    print(f"COCO subset: {len(imgs)} images, {len(subset['annotations'])} objects -> {out}")
    return out


# --------------------------------------------------------------------- LVIS
def prepare_lvis(n: int = 500, seed: int = 0) -> Path:
    """LVIS v1 val subset: <DATA_DIR>/lvis_val{n}/{images/, annotations.json}.

    LVIS is *federated*: for each image only some categories are verified
    (``neg_category_ids`` = verified absent, ``not_exhaustive_category_ids`` =
    not all instances labelled). These fields are kept so eval_detection.py
    can apply the federated protocol.
    """
    out = DATA_DIR / f"lvis_val{n}"
    ann_out = out / "annotations.json"
    if ann_out.exists():
        print(f"exists: {out}")
        return out
    raw = DATA_DIR / "_raw"
    z = _download(LVIS_ANN_URL, raw / "lvis_v1_val.json.zip")
    full_json = raw / "lvis_v1_val.json"
    if not full_json.exists():
        with zipfile.ZipFile(z) as zf:
            zf.extractall(raw)
    lvis = json.loads(full_json.read_text(encoding="utf-8"))

    has_ann = {a["image_id"] for a in lvis["annotations"]}
    imgs = sorted((i for i in lvis["images"] if i["id"] in has_ann), key=lambda i: i["id"])
    random.Random(seed).shuffle(imgs)
    imgs = sorted(imgs[:n], key=lambda i: i["id"])
    for im in imgs:  # LVIS images come from COCO train2017 and val2017
        im["file_name"] = im["coco_url"].rsplit("/", 1)[-1]
    keep = {i["id"] for i in imgs}
    anns = [a for a in lvis["annotations"] if a["image_id"] in keep]
    for a in anns:
        a.setdefault("iscrowd", 0)
    subset = {
        "info": {"description": f"LVIS v1 val random subset n={n} seed={seed}"},
        "categories": [{k: c[k] for k in ("id", "name", "synonyms", "frequency", "def")} for c in lvis["categories"]],
        "images": imgs,
        "annotations": anns,
    }
    (out / "images").mkdir(parents=True, exist_ok=True)

    def fetch(img):
        _download(img["coco_url"], out / "images" / img["file_name"])

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(fetch, imgs))
    ann_out.write_text(json.dumps(subset), encoding="utf-8")
    n_cls = len({a["category_id"] for a in anns})
    print(f"LVIS subset: {len(imgs)} images, {len(anns)} objects, {n_cls} classes present -> {out}")
    return out


# --------------------------------------------------------------------- wildlife
def _yolo_to_coco(img_dir: Path, lbl_dir: Path, names: list[str]) -> dict:
    images, anns = [], []
    aid = 1
    for iid, p in enumerate(sorted(img_dir.iterdir()), start=1):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        w, h = Image.open(p).size
        images.append({"id": iid, "file_name": p.name, "width": w, "height": h})
        lf = lbl_dir / (p.stem + ".txt")
        if not lf.exists():
            continue
        for line in lf.read_text(encoding="utf-8").split("\n"):
            parts = line.split()
            if len(parts) < 5:
                continue
            c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])
            x, y, ww, hh = (cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h
            anns.append({"id": aid, "image_id": iid, "category_id": c + 1, "bbox": [x, y, ww, hh],
                         "area": ww * hh, "iscrowd": 0})
            aid += 1
    return {"images": images, "annotations": anns,
            "categories": [{"id": i + 1, "name": n} for i, n in enumerate(names)]}


def prepare_yolo_zip(name: str, url: str, classes: list[str]) -> Path:
    """A YOLO-format dataset zip -> <DATA_DIR>/<name> with images/<split>, labels/<split>
    and a COCO json per split (<split>.json)."""
    out = DATA_DIR / name
    if (out / "val.json").exists():
        print(f"exists: {out}")
        return out
    z = _download(url, DATA_DIR / "_raw" / f"{name}.zip")
    with zipfile.ZipFile(z) as zf:
        zf.extractall(out)
    # Normalise layout to <out>/images/<split>, <out>/labels/<split>
    root = out if (out / "images").exists() else next(p for p in out.iterdir() if (p / "images").exists())
    if root != out:
        for sub in ("images", "labels"):
            shutil.move(str(root / sub), str(out / sub))
    splits = [s for s in ("train", "val", "test") if (out / "images" / s).exists()]
    for split in splits:
        coco = _yolo_to_coco(out / "images" / split, out / "labels" / split, classes)
        (out / f"{split}.json").write_text(json.dumps(coco), encoding="utf-8")
        print(f"{name} {split}: {len(coco['images'])} images, {len(coco['annotations'])} objects")
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(classes))
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\n" + "".join(f"{s}: images/{s}\n" for s in splits) + f"names:\n{names}\n",
        encoding="utf-8",
    )
    return out


def prepare_wildlife() -> Path:
    """African Wildlife: YOLO layout + COCO json for each split."""
    return prepare_yolo_zip("african-wildlife", WILDLIFE_URL, WILDLIFE_CLASSES)


# Small public datasets from domains other than everyday photos (all Ultralytics, AGPL-3.0).
# They test the "any image domain" requirement: medical scans, documents, products.
DOMAIN_DATASETS = {
    "brain-tumor": ("https://github.com/ultralytics/assets/releases/download/v0.0.0/brain-tumor.zip", ["tumor"]),
    "signature": ("https://github.com/ultralytics/assets/releases/download/v0.0.0/signature.zip", ["signature"]),
    "medical-pills": ("https://github.com/ultralytics/assets/releases/download/v0.0.0/medical-pills.zip", ["pill"]),
}


def prepare_domain(name: str) -> Path:
    url, classes = DOMAIN_DATASETS[name]
    return prepare_yolo_zip(name, url, classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["coco", "lvis", "wildlife", "domains", "all"])
    ap.add_argument("--n", type=int, default=500, help="COCO / LVIS subset size")
    args = ap.parse_args()
    if args.dataset in ("coco", "all"):
        prepare_coco(args.n)
    if args.dataset in ("lvis", "all"):
        prepare_lvis(args.n)
    if args.dataset in ("wildlife", "all"):
        prepare_wildlife()
    if args.dataset in ("domains", "all"):
        for name in DOMAIN_DATASETS:
            prepare_domain(name)


if __name__ == "__main__":
    main()

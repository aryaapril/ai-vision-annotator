"""How should the app combine YOLO11 and YOLO-World when a project mixes classes?

A project's classes are split into names the closed-set YOLO11 knows (COCO) and
names it does not. African Wildlife is exactly such a project: elephant and zebra
are COCO classes, buffalo and rhino are not. Three variants, same models, same
held-out test split, COCO mAP via pycocotools:

    hybrid       previous app routing: YOLO11 for known names, YOLO-World for the rest
    open_vocab   YOLO-World for every class
    arbitrated   app routing now (app/services/detection.py: arbitrate): YOLO-World sees all
                 names and decides the class where its boxes overlap YOLO11's

    python -m eval.eval_routing                       # app defaults for this device
    python -m eval.eval_routing --detector yolo11x.pt --open-vocab yolov8x-worldv2.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import environment, results_dir, save_json
from .eval_detection import coco_eval, load_model, prompt_name, resolve_dataset

CONF = 0.01  # low threshold: mAP integrates over all confidences


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wildlife")
    ap.add_argument("--split", default="test")
    ap.add_argument("--detector", default=None)
    ap.add_argument("--open-vocab", default=None)
    args = ap.parse_args()

    from app.ai import registry
    from app.ai.detector import Detection
    from app.ai.labels import build_label_map, in_vocab
    from app.services.detection import arbitrate

    det_w = args.detector or registry.weights_name("detector")
    ov_w = args.open_vocab or registry.weights_name("open_vocab")
    images_dir, gt_path = resolve_dataset(args.dataset, args.split)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    cats = {c["id"]: prompt_name(c["name"]) for c in gt["categories"]}
    names = list(cats.values())
    out = results_dir(f"routing/{args.dataset}_{Path(det_w).stem}_{Path(ov_w).stem}")
    cache = out / "raw_detections.json"
    raw = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}

    det = ov = None
    vocab = None
    for k, img in enumerate(gt["images"]):
        key = str(img["id"])
        if key in raw:
            continue
        if det is None:
            det, ov = load_model("detector", det_w), load_model("open_vocab", ov_w)
            vocab = list(det.names.values())
        path = str(images_dir / Path(img["file_name"]).name)
        known = {n: n for n in names if in_vocab(n, vocab)}
        lmap = build_label_map(vocab, {i: n for i, n in enumerate(known)})  # model label -> index
        lmap = {lab: list(known)[i] for lab, i in lmap.items()}  # model label -> project name
        d_closed, _ = det.predict(path, conf=CONF, labels=list(lmap))
        d_unknown, _ = ov.predict(path, labels=[n for n in names if n not in known], conf=CONF)
        d_all, _ = ov.predict(path, labels=names, conf=CONF)
        raw[key] = {
            "closed": [[lmap[d.label], d.bbox, d.score] for d in d_closed if d.label in lmap],
            "world_unknown": [[d.label, d.bbox, d.score] for d in d_unknown],
            "world_all": [[d.label, d.bbox, d.score] for d in d_all],
        }
        if (k + 1) % 25 == 0:
            save_json(raw, cache)
            print(f"  {k + 1}/{len(gt['images'])} images", flush=True)
    save_json(raw, cache)

    vocab = vocab or list(load_model("detector", det_w).names.values())
    unknown = {n for n in names if not in_vocab(n, vocab)}
    cat_of = {n: cid for cid, n in cats.items()}

    def as_dets(rows):
        return [Detection(label=l, bbox=b, score=s) for l, b, s in rows]

    variants = {"hybrid": [], "open_vocab": [], "arbitrated": []}
    removed = {"closed": 0, "world": 0}
    for img in gt["images"]:
        r = raw[str(img["id"])]
        closed, w_unknown, w_all = as_dets(r["closed"]), as_dets(r["world_unknown"]), as_dets(r["world_all"])
        kept_c, kept_w = arbitrate(closed, w_all, unknown)
        removed["closed"] += len(closed) - len(kept_c)
        removed["world"] += sum(1 for w in w_all if w.label in unknown) - len(kept_w)
        for name, dets in (("hybrid", closed + w_unknown), ("open_vocab", w_all), ("arbitrated", kept_c + kept_w)):
            variants[name] += [{"image_id": img["id"], "category_id": cat_of[d.label],
                                "bbox": [round(v, 2) for v in d.bbox], "score": round(d.score, 5)} for d in dets]

    summary = {"dataset": args.dataset, "split": args.split, "detector": det_w, "open_vocab": ov_w,
               "known": sorted(set(names) - unknown), "unknown": sorted(unknown),
               "removed_by_arbitration": removed, "variants": {}, "environment": environment()}
    for name, res in variants.items():
        m, per_class = coco_eval(gt_path, res)
        summary["variants"][name] = {"mAP50-95": m["mAP50-95"], "mAP50": m["mAP50"],
                                     "per_class_AP50-95": {pc["class"]: round(pc["AP50-95"], 4) for pc in per_class}}
        print(f"{name:11s} mAP50-95 {m['mAP50-95']:.3f}  mAP50 {m['mAP50']:.3f}  "
              f"{summary['variants'][name]['per_class_AP50-95']}", flush=True)
    print("removed by arbitration:", removed)
    save_json(summary, out / "metrics.json")


if __name__ == "__main__":
    main()

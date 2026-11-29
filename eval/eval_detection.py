"""Detection quality of the pre-labelling models (COCO mAP via pycocotools).

Uses the *same* Detector / OpenVocabDetector classes as the web app, so the
numbers describe exactly what users get.

Examples
--------
    python -m eval.eval_detection --dataset coco_val500 --engine detector --model yolo11x.pt
    python -m eval.eval_detection --dataset wildlife --engine open_vocab --model yolov8x-worldv2.pt
    python -m eval.eval_detection --dataset wildlife --engine detector --model eval/results/.../best.pt --tag ft
Outputs (eval/results/detection/<tag>/): metrics.json, per_class.csv,
predictions.json (COCO results format, reused by simulate_effort.py), failures/*.jpg
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import cv2
import numpy as np

from .common import DATA_DIR, environment, latency_stats, results_dir, save_json


def resolve_dataset(name: str, split: str = "val") -> tuple[Path, Path]:
    """Return (images_dir, coco_json) for a dataset name."""
    if name.startswith(("coco_val", "lvis_val")):
        d = DATA_DIR / name
        return d / "images", d / "annotations.json"
    if name == "wildlife":
        d = DATA_DIR / "african-wildlife"
        return d / "images" / split, d / f"{split}.json"
    if (DATA_DIR / name / f"{split}.json").exists():  # prepared by eval.datasets (e.g. brain-tumor)
        d = DATA_DIR / name
        return d / "images" / split, d / f"{split}.json"
    p = Path(name)  # custom dir: images/<split> + <split>.json, or images/ + annotations.json (app export)
    if (p / f"{split}.json").exists():
        return p / "images" / split, p / f"{split}.json"
    return p / "images", p / "annotations.json"


def prompt_name(name: str) -> str:
    """LVIS names use underscores ("aerosol_can", "bow_(weapon)") -> natural text."""
    return name.replace("_", " ").strip()


def federated_filter(gt: dict, results: list[dict], iou_thr: float = 0.5) -> list[dict]:
    """LVIS federated protocol (approximation for pycocotools).

    * A detection of category c on image i is only scored if c was verified
      for i (present in the GT or listed in ``neg_category_ids``); otherwise we
      simply do not know whether it is right, so it is ignored.
    * For ``not_exhaustive_category_ids`` unmatched detections are ignored
      (missing labels must not count as false positives). Matching here uses
      IoU 0.5; the official LVIS API does this per IoU threshold.
    """
    if not gt["images"] or "neg_category_ids" not in gt["images"][0]:
        return results
    from app.geometry import box_iou_matrix

    pos: dict[int, set[int]] = {}
    gt_boxes: dict[tuple[int, int], list] = {}
    for a in gt["annotations"]:
        pos.setdefault(a["image_id"], set()).add(a["category_id"])
        gt_boxes.setdefault((a["image_id"], a["category_id"]), []).append(a["bbox"])
    meta = {im["id"]: im for im in gt["images"]}
    kept = []
    for r in results:
        im = meta[r["image_id"]]
        c = r["category_id"]
        if c not in pos.get(im["id"], set()) and c not in set(im.get("neg_category_ids", [])):
            continue
        if c in set(im.get("not_exhaustive_category_ids", [])):
            boxes = gt_boxes.get((im["id"], c), [])
            if not boxes or box_iou_matrix(np.array([r["bbox"]]), np.array(boxes)).max() < iou_thr:
                continue
        kept.append(r)
    return kept


def load_model(engine: str, model: str):
    from app.ai import registry
    from app.ai.detector import Detector, OpenVocabDetector

    dev = registry.device()
    path = registry.weights_path(model)
    return OpenVocabDetector(path, dev) if engine == "open_vocab" else Detector(path, dev)


def predict_dataset(det, engine: str, images_dir: Path, gt: dict, conf: float, imgsz: int):
    """Run the model on every GT image; return (coco_results, latencies_ms, unmapped)."""
    from app.ai.labels import build_label_map

    cats = {c["id"]: prompt_name(c["name"]) for c in gt["categories"]}
    if engine == "open_vocab":
        prompts = list(cats.values())
        label_to_cat = {n: cid for cid, n in cats.items()}
    else:
        label_to_cat = build_label_map(list(det.names.values()), cats)
    results, lat, unmapped = [], [], set()
    for k, img in enumerate(gt["images"]):
        path = str(images_dir / Path(img["file_name"]).name)
        if engine == "open_vocab":
            dets, ms = det.predict(path, labels=prompts, conf=conf, iou=0.7, imgsz=imgsz)
        else:
            dets, ms = det.predict(path, conf=conf, iou=0.7, imgsz=imgsz)
        if k > 0:  # first call includes lazy init
            lat.append(ms)
        for d in dets:
            cid = label_to_cat.get(d.label)
            if cid is None:
                unmapped.add(d.label)
                continue
            results.append({"image_id": img["id"], "category_id": cid,
                            "bbox": [round(v, 2) for v in d.bbox], "score": round(d.score, 5)})
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(gt['images'])} images")
    return results, lat, sorted(unmapped)


def coco_eval(gt_path: Path, results: list[dict], max_dets: int = 100) -> tuple[dict, list[dict]]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_path))
    names = {c["id"]: c["name"] for c in gt.loadCats(gt.getCatIds())}
    freq = {c["id"]: c.get("frequency") for c in gt.loadCats(gt.getCatIds())}
    if not results:
        return {"mAP50-95": 0.0, "mAP50": 0.0, "mAP75": 0.0}, [
            {"class": n, "AP50-95": 0.0, "AP50": 0.0, "n_gt": len(gt.getAnnIds(catIds=[c]))} for c, n in names.items()
        ]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        dt = gt.loadRes(results)
        E = COCOeval(gt, dt, "bbox")
        E.params.maxDets = [1, 10, max_dets]
        E.evaluate()
        E.accumulate()
        E.summarize()
    s = E.stats
    prec = E.eval["precision"]  # [T, R, K, A, M]

    def ap(t_idx=None, area=0):
        # Computed from the precision array at the LAST maxDets entry: pycocotools'
        # summarize() hard-codes maxDets=100 for the headline AP, which breaks LVIS (300).
        p = prec[:, :, :, area, -1] if t_idx is None else prec[[t_idx], :, :, area, -1]
        return float(np.mean(p[p > -1])) if (p > -1).any() else 0.0

    metrics = {
        "mAP50-95": ap(), "mAP50": ap(0), "mAP75": ap(5),
        "mAP_small": ap(area=1), "mAP_medium": ap(area=2), "mAP_large": ap(area=3),
        "AR1": s[6], "AR10": s[7], f"AR{max_dets}": s[8],
        "coco_summary": buf.getvalue(),
    }
    per_class = []
    for k, cid in enumerate(E.params.catIds):
        p = prec[:, :, k, 0, -1]
        p50 = prec[0, :, k, 0, -1]
        n_gt = len(gt.getAnnIds(catIds=[cid], iscrowd=False))
        if n_gt == 0:
            continue  # class absent from this subset: undefined AP, excluded (as pycocotools does)
        per_class.append({
            "class": names[cid],
            "AP50-95": float(np.mean(p[p > -1])) if (p > -1).any() else 0.0,
            "AP50": float(np.mean(p50[p50 > -1])) if (p50 > -1).any() else 0.0,
            "n_gt": n_gt,
            "frequency": freq.get(cid) or "",
        })
    # LVIS-style breakdown: rare (<=10 training images), common (11-100), frequent (>100)
    for f, label in (("r", "APr"), ("c", "APc"), ("f", "APf")):
        vals = [pc["AP50-95"] for pc in per_class if pc["frequency"] == f]
        if vals:
            metrics[label] = float(np.mean(vals))
            metrics[f"n_classes_{f}"] = len(vals)
    return metrics, per_class


# ------------------------------------------------------------------ failure cases
def match_image(gts: list[dict], preds: list[dict], iou_thr: float = 0.5):
    """Greedy class-aware matching. Returns (tp_pairs, fp_preds, fn_gts)."""
    from app.geometry import box_iou_matrix

    preds = sorted(preds, key=lambda p: -p["score"])
    used, tps, fps = set(), [], []
    for p in preds:
        cands = [(i, g) for i, g in enumerate(gts) if i not in used and g["category_id"] == p["category_id"]]
        if cands:
            ious = box_iou_matrix(np.array([p["bbox"]]), np.array([g["bbox"] for _, g in cands]))[0]
            j = int(np.argmax(ious))
            if ious[j] >= iou_thr:
                used.add(cands[j][0])
                tps.append((p, cands[j][1], float(ious[j])))
                continue
        fps.append(p)
    fns = [g for i, g in enumerate(gts) if i not in used]
    return tps, fps, fns


def draw_failures(images_dir: Path, gt: dict, results: list[dict], out_dir: Path, thr: float, top: int = 12):
    cats = {c["id"]: c["name"] for c in gt["categories"]}
    by_img_gt, by_img_dt = {}, {}
    for a in gt["annotations"]:
        if not a.get("iscrowd"):
            by_img_gt.setdefault(a["image_id"], []).append(a)
    for r in results:
        if r["score"] >= thr:
            by_img_dt.setdefault(r["image_id"], []).append(r)
    scored = []
    for img in gt["images"]:
        tps, fps, fns = match_image(by_img_gt.get(img["id"], []), by_img_dt.get(img["id"], []))
        scored.append((len(fps) + len(fns), img, tps, fps, fns))
    scored.sort(key=lambda t: -t[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for err, img, tps, fps, fns in scored[:top]:
        if err == 0:
            break
        im = cv2.imread(str(images_dir / Path(img["file_name"]).name))
        if im is None:
            continue
        def box(b, color, label, thick=2):
            x, y, w, h = map(int, b)
            cv2.rectangle(im, (x, y), (x + w, y + h), color, thick)
            cv2.putText(im, label, (x + 2, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        for p, g, iou in tps:
            box(p["bbox"], (255, 160, 0), f"TP {cats[p['category_id']]} {p['score']:.2f}")
        for p in fps:
            box(p["bbox"], (60, 60, 255), f"FP {cats[p['category_id']]} {p['score']:.2f}")
        for g in fns:
            box(g["bbox"], (0, 220, 255), f"FN {cats[g['category_id']]}", 2)
        name = f"{err:02d}err_{Path(img['file_name']).stem}.jpg"
        cv2.imwrite(str(out_dir / name), im)
        summary.append({"image": img["file_name"], "fp": len(fps), "fn": len(fns), "tp": len(tps),
                        "fn_classes": sorted({cats[g["category_id"]] for g in fns}),
                        "fp_classes": sorted({cats[p["category_id"]] for p in fps})})
    save_json(summary, out_dir / "failures.json")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="coco_val500 | wildlife | path to exported COCO dir")
    ap.add_argument("--split", default="val")
    ap.add_argument("--engine", choices=["detector", "open_vocab"], default="detector")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--conf", type=float, default=0.001, help="low threshold for mAP (standard)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--fail-thr", type=float, default=0.3, help="operating threshold for failure analysis")
    args = ap.parse_args()

    images_dir, gt_path = resolve_dataset(args.dataset, args.split)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    tag = args.tag or f"{Path(args.dataset).name}_{args.engine}_{Path(args.model).stem}"
    out = results_dir(f"detection/{tag}")
    print(f"evaluating {args.model} ({args.engine}) on {args.dataset}: {len(gt['images'])} images")

    det = load_model(args.engine, args.model)
    results, lat, unmapped = predict_dataset(det, args.engine, images_dir, gt, args.conf, args.imgsz)
    is_lvis = "neg_category_ids" in gt["images"][0]
    scored = federated_filter(gt, results) if is_lvis else results
    metrics, per_class = coco_eval(gt_path, scored, max_dets=300 if is_lvis else 100)
    summary = draw_failures(images_dir, gt, scored, out / "failures", args.fail_thr)

    report = {
        "dataset": args.dataset, "split": args.split, "engine": args.engine, "model": Path(args.model).name,
        "n_images": len(gt["images"]), "n_objects": sum(1 for a in gt["annotations"] if not a.get("iscrowd")),
        "metrics": {k: v for k, v in metrics.items() if k != "coco_summary"},
        "latency": latency_stats(lat), "unmapped_model_labels": unmapped[:50],
        "environment": environment(),
    }
    save_json(report, out / "metrics.json")
    save_json(results, out / "predictions.json")
    (out / "coco_summary.txt").write_text(metrics.get("coco_summary", ""), encoding="utf-8")
    import csv

    with open(out / "per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class", "AP50-95", "AP50", "n_gt", "frequency"])
        w.writeheader()
        w.writerows(per_class)
    m = report["metrics"]
    print(f"mAP50-95 {m['mAP50-95']:.3f} | mAP50 {m['mAP50']:.3f} | "
          f"latency {report['latency'].get('mean_ms', 0):.0f} ms/img | failures -> {out / 'failures'}")
    print(f"worst images: {[s['image'] for s in summary[:5]]}")


if __name__ == "__main__":
    main()

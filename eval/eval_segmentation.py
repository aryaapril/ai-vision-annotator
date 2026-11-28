"""Quality and effort of SAM-assisted segmentation vs. manual polygon drawing.

Protocol (standard in interactive segmentation, e.g. Xu et al. 2016; Sofiiuk
et al. 2022 "RITM"; Kirillov et al. 2023 "SAM"):

* Box prompt: the GT box is given to SAM -> mask IoU. This is what the app's
  "boxes -> masks" button and "auto-label with masks" do.
* Simulated clicks: click 1 is the interior point farthest from the object
  boundary. Each further click goes to the centre of the largest error region
  (missed object part -> positive click, spurious part -> negative click).
  We record mIoU after k clicks and NoC@85 / NoC@90 (clicks needed to reach
  85 % / 90 % IoU; capped at --max-clicks when never reached).
* Manual baseline: the minimum number of polygon vertices a perfect human
  would need to reach the same IoU (Douglas-Peucker on the GT contour,
  binary search over the tolerance). This is a *lower bound* on manual effort,
  i.e. it is biased in favour of manual drawing.

IoU is computed on the polygon the app actually stores/exports (mask ->
polygon -> raster), not on the raw mask.

    python -m eval.eval_segmentation --dataset coco_val500 --model sam2.1_l.pt --max-instances 1000
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
from pathlib import Path

import cv2
import numpy as np

from .common import environment, latency_stats, results_dir, save_json
from .eval_detection import resolve_dataset

THRESHOLDS = (0.85, 0.90)


def interior_point(mask: np.ndarray) -> tuple[float, float]:
    """Point inside the mask farthest from its boundary."""
    dist = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(np.argmax(dist), dist.shape)
    return float(x), float(y)


def next_click(gt: np.ndarray, pred: np.ndarray) -> tuple[tuple[float, float], int] | None:
    fn = np.logical_and(gt, ~pred)
    fp = np.logical_and(~gt, pred)
    dfn = cv2.distanceTransform(np.pad(fn.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    dfp = cv2.distanceTransform(np.pad(fp.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    if dfn.max() == 0 and dfp.max() == 0:
        return None
    if dfn.max() >= dfp.max():
        y, x = np.unravel_index(np.argmax(dfn), dfn.shape)
        return (float(x), float(y)), 1
    y, x = np.unravel_index(np.argmax(dfp), dfp.shape)
    return (float(x), float(y)), 0


def stored_mask(res, h: int, w: int) -> np.ndarray:
    """Mask -> polygon (as stored by the app) -> raster."""
    from app.ai.segmenter import result_to_polygons
    from app.geometry import polygons_to_mask

    if res is None:
        return np.zeros((h, w), bool)
    rings, _, _ = result_to_polygons(res, tolerance=1.0)
    return polygons_to_mask(rings, w, h).astype(bool)


def manual_vertices(gt: np.ndarray, thr: float) -> int:
    """Fewest polygon vertices (sum over parts) reaching IoU >= thr with the GT mask."""
    from app.geometry import mask_iou, polygons_to_mask

    contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if cv2.contourArea(c) >= 4]
    if not contours:
        return 0
    h, w = gt.shape

    def at(eps):
        rings = []
        for c in contours:
            a = cv2.approxPolyDP(c, eps, True)
            if len(a) >= 3:
                rings.append(a[:, 0, :].tolist())
        m = polygons_to_mask(rings, w, h)
        return mask_iou(m, gt), sum(len(r) for r in rings)

    lo, hi = 0.1, max(h, w) / 4
    best = at(lo)
    if best[0] < thr:  # even the finest polygon cannot reach thr (thin/holey object)
        return best[1]
    for _ in range(18):
        mid = (lo + hi) / 2
        iou, n = at(mid)
        if iou >= thr:
            best, lo = (iou, n), mid
        else:
            hi = mid
    return best[1]


def size_bucket(area: float) -> str:
    return "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="coco_val500")
    ap.add_argument("--model", default="mobile_sam.pt")
    ap.add_argument("--max-instances", type=int, default=1000)
    ap.add_argument("--min-area", type=float, default=32 * 32, help="skip tiny objects (px²)")
    ap.add_argument("--max-clicks", type=int, default=10)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    from pycocotools.coco import COCO

    from app.ai import registry
    from app.ai.segmenter import Segmenter
    from app.geometry import mask_iou

    images_dir, gt_path = resolve_dataset(args.dataset)
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(gt_path))
    anns = [a for a in coco.loadAnns(coco.getAnnIds(iscrowd=False)) if a["area"] >= args.min_area and a.get("segmentation")]
    random.Random(0).shuffle(anns)
    anns = anns[: args.max_instances]
    by_img: dict[int, list] = {}
    for a in anns:
        by_img.setdefault(a["image_id"], []).append(a)
    tag = args.tag or f"{args.dataset}_{Path(args.model).stem}"
    out = results_dir(f"segmentation/{tag}")
    print(f"{len(anns)} instances on {len(by_img)} images, model {args.model}")

    seg = Segmenter(registry.weights_path(args.model), registry.device())
    rows, enc_ms, dec_ms = [], [], []
    for n_img, (iid, img_anns) in enumerate(by_img.items(), 1):
        info = coco.loadImgs(iid)[0]
        path = str(images_dir / info["file_name"])
        image = cv2.imread(path)
        key = f"eval:{iid}"
        enc_ms.append(seg.precompute(key, image))
        h, w = image.shape[:2]
        for a in img_anns:
            gt = coco.annToMask(a).astype(bool)
            x, y, bw, bh = a["bbox"]
            r = {"ann_id": a["id"], "image_id": iid, "category": coco.loadCats(a["category_id"])[0]["name"],
                 "area": a["area"], "size": size_bucket(a["area"])}

            res, ms = seg.segment(key, image, box_xyxy=[x, y, x + bw, y + bh])
            dec_ms.append(ms)
            r["iou_box"] = mask_iou(stored_mask(res, h, w), gt)

            p0 = interior_point(gt)
            res_arg, _ = seg.segment(key, image, points=[p0], labels=[1], whole_object=False)
            r["iou_1click_argmax"] = mask_iou(stored_mask(res_arg, h, w), gt)

            # iterative clicking with the app's default (whole-object) strategy
            pts, lbl, curve = [p0], [1], []
            for k in range(args.max_clicks):
                res, ms = seg.segment(key, image, points=pts, labels=lbl)
                dec_ms.append(ms)
                pred = stored_mask(res, h, w)
                curve.append(mask_iou(pred, gt))
                nxt = next_click(gt, pred)
                if nxt is None or curve[-1] >= 0.99:
                    curve += [curve[-1]] * (args.max_clicks - len(curve))
                    break
                pts.append(nxt[0])
                lbl.append(nxt[1])
            r["iou_curve"] = curve
            r["iou_1click"] = curve[0]
            for t in THRESHOLDS:
                hit = next((i + 1 for i, v in enumerate(curve) if v >= t), None)
                r[f"noc{int(t * 100)}"] = hit if hit is not None else args.max_clicks
                r[f"reached{int(t * 100)}"] = hit is not None
                r[f"manual_vertices{int(t * 100)}"] = manual_vertices(gt, t)
            rows.append(r)
        if n_img % 20 == 0:
            print(f"  {n_img}/{len(by_img)} images, {len(rows)} instances")

    # ---------------------------------------------------------------- aggregate
    def agg(rs):
        if not rs:
            return {}
        curve = np.mean([r["iou_curve"] for r in rs], axis=0)
        d = {
            "n": len(rs),
            "mIoU_box": float(np.mean([r["iou_box"] for r in rs])),
            "mIoU_1click": float(np.mean([r["iou_1click"] for r in rs])),
            "mIoU_1click_argmax": float(np.mean([r["iou_1click_argmax"] for r in rs])),
            "mIoU_at_k": [float(v) for v in curve],
        }
        for t in THRESHOLDS:
            k = int(t * 100)
            d[f"NoC@{k}"] = float(np.mean([r[f"noc{k}"] for r in rs]))
            d[f"reached@{k}_pct"] = float(100 * np.mean([r[f"reached{k}"] for r in rs]))
            d[f"manual_vertices@{k}"] = float(np.mean([r[f"manual_vertices{k}"] for r in rs]))
            d[f"click_reduction@{k}"] = d[f"manual_vertices@{k}"] / max(d[f"NoC@{k}"], 1e-9)
        d["box_iou_ge_0.85_pct"] = float(100 * np.mean([r["iou_box"] >= 0.85 for r in rs]))
        return d

    summary = {
        "dataset": args.dataset, "model": Path(args.model).name, "max_clicks": args.max_clicks,
        "min_area": args.min_area, "all": agg(rows),
        "by_size": {s: agg([r for r in rows if r["size"] == s]) for s in ("small", "medium", "large")},
        "latency": {"encode": latency_stats(enc_ms[1:]), "decode": latency_stats(dec_ms)},
        "environment": environment(),
    }
    save_json(summary, out / "metrics.json")
    save_json(rows, out / "instances.json")

    # per-category (classes with >= 5 instances), worst first -> report discussion
    cats: dict[str, list] = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r)
    per_cat = sorted(
        ({"category": c, "n": len(rs), "mIoU_box": float(np.mean([r["iou_box"] for r in rs])),
          "mIoU_1click": float(np.mean([r["iou_1click"] for r in rs])),
          "NoC@85": float(np.mean([r["noc85"] for r in rs]))} for c, rs in cats.items() if len(rs) >= 5),
        key=lambda d: d["mIoU_box"],
    )
    save_json(per_cat, out / "per_category.json")

    _plot(summary, out)
    _failures(coco, images_dir, rows, out / "failures", seg)
    a = summary["all"]
    print(f"box mIoU {a['mIoU_box']:.3f} | 1-click {a['mIoU_1click']:.3f} (argmax {a['mIoU_1click_argmax']:.3f}) | "
          f"NoC@85 {a['NoC@85']:.2f} vs manual vertices {a['manual_vertices@85']:.1f} "
          f"({a['click_reduction@85']:.1f}x fewer clicks) | NoC@90 {a['NoC@90']:.2f}")


def _plot(summary: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for key, style in (("all", "-o"), ("small", "--"), ("medium", "--"), ("large", "--")):
        d = summary["all"] if key == "all" else summary["by_size"].get(key)
        if d:
            ks = range(1, len(d["mIoU_at_k"]) + 1)
            ax.plot(ks, d["mIoU_at_k"], style, label=f"{key} (n={d['n']})", markersize=4)
    a = summary["all"]
    ax.axhline(a["mIoU_box"], color="gray", ls=":", label=f"box prompt ({a['mIoU_box']:.2f})")
    ax.set_xlabel("number of clicks")
    ax.set_ylabel("mIoU")
    ax.set_ylim(0.4, 1.0)
    ax.set_title(f"Click-to-segment: {summary['model']} on {summary['dataset']}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "miou_vs_clicks.png", dpi=150)
    plt.close(fig)


def _failures(coco, images_dir: Path, rows: list[dict], out: Path, seg, top: int = 12) -> None:
    """Worst box-prompt cases: GT = green fill, SAM prediction = red outline, prompt box = yellow."""
    out.mkdir(parents=True, exist_ok=True)
    for r in sorted(rows, key=lambda r: r["iou_box"])[:top]:
        a = coco.loadAnns(r["ann_id"])[0]
        info = coco.loadImgs(a["image_id"])[0]
        im = cv2.imread(str(images_dir / info["file_name"]))
        gt = coco.annToMask(a).astype(bool)
        x, y, w, h = a["bbox"]
        res, _ = seg.segment(f"eval:{a['image_id']}", im, box_xyxy=[x, y, x + w, y + h])
        pred = stored_mask(res, *gt.shape)
        overlay = im.copy()
        overlay[gt] = (0.5 * overlay[gt] + 0.5 * np.array([0, 200, 0])).astype(np.uint8)
        contours, _ = cv2.findContours(pred.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (60, 60, 255), 2)
        x, y, w, h = map(int, a["bbox"])
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(overlay, f"{r['category']} box-IoU {r['iou_box']:.2f}", (x, max(14, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{r['iou_box']:.2f}_{r['category'].replace(' ', '_')}_{r['ann_id']}.jpg"), overlay)
    save_json([{k: r[k] for k in ("ann_id", "category", "size", "iou_box", "iou_1click", "noc85")}
               for r in sorted(rows, key=lambda r: r["iou_box"])[:top]], out / "failures.json")


if __name__ == "__main__":
    main()

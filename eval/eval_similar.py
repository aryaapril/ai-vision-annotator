"""Does the AI assistance generalise to new image domains and new classes?

Compares the two ways the app can suggest boxes for a class it has never been
trained on, on held-out images of four domains:

* text prompt   - YOLO-World with the class name ("tumor", "signature", ...),
                  what the app does for unknown class names (zero labels needed);
* find similar  - YOLOE prompted with the user's own boxes (app/ai/visual_prompt.py,
                  the same code the app runs): the boxes of k labelled TRAIN images
                  per class become one prototype per class, which then detects on the
                  unseen evaluation split. k = 1, 5, 10; repeated with 3 random draws.

A user who labels an image labels every object in it, so each reference image
contributes all of its ground-truth boxes. No training happens at any point.

    python -m eval.datasets domains && python -m eval.datasets wildlife
    python -m eval.eval_similar                                   # all datasets
    python -m eval.eval_similar --datasets brain-tumor --ks 1 5 --seeds 0
Outputs: eval/results/similar/<dataset>/metrics.json, failures/ ; eval/results/similar/summary.{json,md}, plot.png
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from .common import DATA_DIR, environment, latency_stats, md_table, results_dir, save_json
from .eval_detection import coco_eval, draw_failures, load_model, predict_dataset, resolve_dataset

DATASETS = {  # name -> (domain, directory under eval/data)
    "wildlife": ("animals", "african-wildlife"),
    "brain-tumor": ("medical (MRI)", "brain-tumor"),
    "signature": ("documents", "signature"),
    "medical-pills": ("products", "medical-pills"),
}


def eval_split(name: str) -> str:
    return "test" if (DATA_DIR / DATASETS[name][1] / "test.json").exists() else "val"


def sample_references(train: dict, k: int, seed: int) -> list[dict]:
    """k train images per class (images containing that class), drawn at random."""
    rng = random.Random(seed)
    by_cls: dict[int, list[int]] = {}
    for a in train["annotations"]:
        by_cls.setdefault(a["category_id"], [])
        if a["image_id"] not in by_cls[a["category_id"]]:
            by_cls[a["category_id"]].append(a["image_id"])
    chosen: list[int] = []
    for cid in sorted(by_cls):
        pool = sorted(by_cls[cid])
        for iid in rng.sample(pool, min(k, len(pool))):
            if iid not in chosen:
                chosen.append(iid)
    return [im for im in train["images"] if im["id"] in set(chosen)]


def find_similar_results(vp, refs_imgs, train, train_dir: Path, gt: dict, images_dir: Path):
    from app.ai.visual_prompt import Exemplars
    from app.geometry import xywh_to_xyxy

    boxes: dict[int, list] = {}
    for a in train["annotations"]:
        boxes.setdefault(a["image_id"], []).append(a)
    refs = []
    for im in refs_imgs:
        ex = Exemplars(image_key=f"train:{im['id']}", path=str(train_dir / Path(im["file_name"]).name))
        for a in boxes.get(im["id"], []):
            if a["bbox"][2] >= 2 and a["bbox"][3] >= 2:
                ex.boxes.append(xywh_to_xyxy(a["bbox"]))
                ex.classes.append(a["category_id"])
        refs.append(ex)
    keys = vp.set_prototypes(refs)
    results, lat = [], []
    for i, img in enumerate(gt["images"]):
        t0 = time.perf_counter()
        dets = vp.detect(str(images_dir / Path(img["file_name"]).name), keys, conf=0.001, iou=0.7)
        if i:
            lat.append((time.perf_counter() - t0) * 1000)
        results += [{"image_id": img["id"], "category_id": d.class_key, "bbox": [round(v, 2) for v in d.bbox],
                     "score": round(d.score, 5)} for d in dets]
    return results, lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 5, 10])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--visual-prompt", default=None, help="YOLOE weights (default: app default for this device)")
    ap.add_argument("--open-vocab", default=None, help="YOLO-World weights (default: app default)")
    ap.add_argument("--fail-thr", type=float, default=0.3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default="similar", help="results folder under eval/results (e.g. similar_gpu)")
    args = ap.parse_args()

    from app.ai import registry
    from app.ai.visual_prompt import VisualPromptDetector

    vp_name = args.visual_prompt or registry.weights_name("visual_prompt")
    ov_name = args.open_vocab or registry.weights_name("open_vocab")
    vp = VisualPromptDetector(registry.weights_path(vp_name), registry.device())
    ov = None
    rows = []
    for name in args.datasets:
        out = results_dir(f"{args.out}/{name}")
        mpath = out / "metrics.json"
        if mpath.exists() and not args.force:
            print(f"skip {name} (done; --force recomputes)")
            rows.append(json.loads(mpath.read_text(encoding="utf-8")))
            continue
        split = eval_split(name)
        images_dir, gt_path = resolve_dataset(name, split)
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        train_dir, train_path = resolve_dataset(name, "train")
        train = json.loads(train_path.read_text(encoding="utf-8"))
        print(f"== {name}: {len(gt['images'])} {split} images, {len(gt['annotations'])} objects")

        ov = ov or load_model("open_vocab", ov_name)
        res, lat, _ = predict_dataset(ov, "open_vocab", images_dir, gt, conf=0.001, imgsz=640)
        m, _ = coco_eval(gt_path, res)
        text = {"mAP50-95": m["mAP50-95"], "mAP50": m["mAP50"], "latency": latency_stats(lat)}
        print(f"  text prompt (YOLO-World): mAP50 {m['mAP50']:.3f}  mAP50-95 {m['mAP50-95']:.3f}")

        runs = []
        for k in args.ks:
            for seed in args.seeds:
                refs = sample_references(train, k, seed)
                res, lat = find_similar_results(vp, refs, train, train_dir, gt, images_dir)
                m, per_class = coco_eval(gt_path, res)
                runs.append({"k": k, "seed": seed, "n_reference_images": len(refs),
                             "reference_images": [im["file_name"] for im in refs],
                             "mAP50-95": m["mAP50-95"], "mAP50": m["mAP50"],
                             "per_class": {pc["class"]: round(pc["AP50"], 4) for pc in per_class},
                             "latency": latency_stats(lat)})
                print(f"  find similar k={k} seed={seed}: mAP50 {m['mAP50']:.3f}  mAP50-95 {m['mAP50-95']:.3f}")
                if k == 5 and seed == args.seeds[0]:
                    draw_failures(images_dir, gt, res, out / "failures", args.fail_thr)
        agg = {}
        for k in args.ks:
            sel = [r for r in runs if r["k"] == k]
            agg[str(k)] = {met: {"mean": float(np.mean([r[met] for r in sel])), "std": float(np.std([r[met] for r in sel]))}
                           for met in ("mAP50", "mAP50-95")}
        row = {"dataset": name, "domain": DATASETS[name][0], "split": split, "n_images": len(gt["images"]),
               "n_objects": len(gt["annotations"]), "classes": [c["name"] for c in gt["categories"]],
               "text_prompt": text, "find_similar": agg, "runs": runs,
               "models": {"visual_prompt": vp_name, "open_vocab": ov_name}, "environment": environment()}
        save_json(row, mpath)
        rows.append(row)

    _summary(rows, args.ks, args.out)


def _summary(rows: list[dict], ks: list[int], out_name: str = "similar"):
    out = results_dir(out_name)
    table = []
    for r in rows:
        t = {"dataset": f"{r['dataset']} ({r['domain']})", "eval images": r["n_images"],
             "text prompt mAP50": r["text_prompt"]["mAP50"]}
        for k in ks:
            a = r["find_similar"].get(str(k))
            if a:
                t[f"similar k={k} mAP50"] = f"{a['mAP50']['mean']:.3f} ± {a['mAP50']['std']:.3f}"
        table.append(t)
    cols = ["dataset", "eval images", "text prompt mAP50"] + [f"similar k={k} mAP50" for k in ks]
    md = ("# Find similar vs. text prompt (unseen images, no training)\n\n"
          "mAP50 on the held-out split; find similar uses the boxes of k labelled train images per class "
          "(mean ± std over random draws).\n\n" + md_table(table, cols, {"text prompt mAP50": "{:.3f}"}) + "\n")
    (out / "summary.md").write_text(md, encoding="utf-8")
    save_json(rows, out / "summary.json")
    print(md)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(rows), figsize=(3.2 * len(rows), 3.2), sharey=True, squeeze=False)
    for ax, r in zip(axes[0], rows):
        kk = sorted(int(k) for k in r["find_similar"])
        mean = [r["find_similar"][str(k)]["mAP50"]["mean"] for k in kk]
        std = [r["find_similar"][str(k)]["mAP50"]["std"] for k in kk]
        ax.errorbar(kk, mean, yerr=std, fmt="-o", ms=4, capsize=3, label="find similar (YOLOE, k images)")
        ax.axhline(r["text_prompt"]["mAP50"], color="purple", ls=":", label="text prompt (YOLO-World)")
        ax.set_title(f"{r['dataset']}\n({r['domain']})", fontsize=9)
        ax.set_xscale("log")
        ax.set_xticks(kk)
        ax.set_xticklabels([str(k) for k in kk])
        ax.set_xlabel("labelled reference images / class", fontsize=8)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("mAP50 (held-out images)")
    axes[0][0].set_ylim(0, 1)
    axes[0][-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "plot.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Human-in-the-loop case study: suggestion quality vs. number of labelled images.

Simulates a user who labels k images in the app and presses "fine-tune":
YOLO11 (COCO-pretrained) is fine-tuned on k random training images and
evaluated on the full validation split, with the same metric code as the
zero-shot baselines (COCO detector, YOLO-World). The resulting learning curve
shows after how many labelled images the assistant becomes useful for classes
that generic models do not know.

    python -m eval.finetune_curve --dataset wildlife --ks 10 25 50 100 all --epochs 50
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np

from .common import DATA_DIR, environment, results_dir, save_json
from .eval_detection import coco_eval, load_model, predict_dataset, resolve_dataset


def make_subset(root: Path, k: int | None, seed: int, out: Path) -> Path:
    imgs = sorted((root / "images" / "train").iterdir())
    random.Random(seed).shuffle(imgs)
    imgs = imgs if k is None else imgs[:k]
    for split in ("train",):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for p in imgs:
        dst = out / "images" / "train" / p.name
        if not dst.exists():
            try:
                os.link(p, dst)
            except OSError:
                shutil.copy2(p, dst)
        lbl = root / "labels" / "train" / (p.stem + ".txt")
        (out / "labels" / "train" / (p.stem + ".txt")).write_text(lbl.read_text() if lbl.exists() else "")
    names = (root / "data.yaml").read_text().split("names:")[1]
    yaml = out / "data.yaml"
    yaml.write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: {(root / 'images' / 'val').as_posix()}\nnames:{names}"
    )
    return yaml


def evaluate(det, engine, dataset) -> dict:
    images_dir, gt_path = resolve_dataset(dataset, "val")
    gt = json.loads(gt_path.read_text())
    res, _, _ = predict_dataset(det, engine, images_dir, gt, conf=0.001, imgsz=640)
    m, per_class = coco_eval(gt_path, res)
    return {"mAP50-95": m["mAP50-95"], "mAP50": m["mAP50"],
            "per_class": {pc["class"]: round(pc["AP50-95"], 4) for pc in per_class}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wildlife")
    ap.add_argument("--ks", nargs="+", default=["10", "25", "50", "100", "all"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--base", default=None, help="base detector (default: app default for this device)")
    ap.add_argument("--open-vocab", default=None, help="YOLO-World weights for the zero-shot baseline")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()

    from ultralytics import YOLO

    from app.ai import registry

    base = args.base or registry.weights_name("detector")
    ov = args.open_vocab or registry.weights_name("open_vocab")
    root = (DATA_DIR / "african-wildlife" if args.dataset == "wildlife" else Path(args.dataset)).resolve()
    out = results_dir(f"finetune/{Path(args.dataset).name}")
    work = DATA_DIR / "_finetune_work"

    print("baseline: COCO detector (zero-shot)")
    baselines = {"coco_detector": evaluate(load_model("detector", base), "detector", args.dataset)}
    print("baseline: YOLO-World (zero-shot, class names as prompts)")
    baselines["open_vocab"] = evaluate(load_model("open_vocab", ov), "open_vocab", args.dataset)
    print({k: round(v["mAP50-95"], 3) for k, v in baselines.items()})

    curve = []
    for ks in args.ks:
        k = None if ks == "all" else int(ks)
        for seed in args.seeds:
            tag = f"k{ks}_s{seed}"
            yaml = make_subset(root, k, seed, work / tag)
            n = len(list((work / tag / "images" / "train").iterdir()))
            print(f"fine-tuning on {n} images ({tag}) ...")
            model = YOLO(registry.weights_path(base))
            model.train(data=str(yaml), epochs=args.epochs, imgsz=640, device=registry.device(),
                        batch=16 if registry.is_gpu() else 4, workers=4 if registry.is_gpu() else 0,
                        project=str(out / "runs"), name=tag, exist_ok=True, seed=seed, deterministic=True,
                        plots=False, verbose=False, val=True, patience=max(10, args.epochs // 3))
            best = out / "runs" / tag / "weights" / "best.pt"
            r = evaluate(load_model("detector", str(best)), "detector", args.dataset)
            curve.append({"k": n, "seed": seed, **r})
            print(f"  k={n}: mAP50-95 {r['mAP50-95']:.3f}  mAP50 {r['mAP50']:.3f}  {r['per_class']}")
            save_json({"base": base, "open_vocab": ov, "epochs": args.epochs, "baselines": baselines,
                       "curve": curve, "environment": environment()}, out / "curve.json")
    _plot(baselines, curve, out, base)


def _plot(baselines, curve, out: Path, base: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = sorted({c["k"] for c in curve})
    mean = [np.mean([c["mAP50-95"] for c in curve if c["k"] == k]) for k in ks]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, mean, "-o", label=f"fine-tuned {Path(base).stem}")
    ax.axhline(baselines["coco_detector"]["mAP50-95"], color="gray", ls="--", label="COCO detector (zero-shot)")
    ax.axhline(baselines["open_vocab"]["mAP50-95"], color="purple", ls=":", label="YOLO-World (zero-shot)")
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("labelled images used for fine-tuning")
    ax.set_ylabel("val mAP50-95")
    ax.set_title("Suggestion quality vs. labelling effort")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

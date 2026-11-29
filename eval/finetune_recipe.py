"""Which fine-tuning recipe should the app use? A small, controlled comparison.

Same 50 random African Wildlife training images (seed 0, the curve's k=50 set),
same base model, same schedule from the app (train_hparams); only ONE setting
changes per run. Selection is on the VALIDATION split (val mAP50-95 per epoch,
from Ultralytics' results.csv); the test split stays untouched for the curve.

    ultralytics_warmup  previous app recipe: Ultralytics' 3-epoch warmup (12 steps here)
    app                 current app recipe (train_hparams): warmup >= 100 steps
    app_low_lr          app + 6x smaller AdamW learning rate (2e-4)
    app_frozen          app + frozen backbone (layers 0-9), as the app does below 50 images

    python -m eval.finetune_recipe            # ~30-40 min on an RTX A6000 with yolo11x
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

from .common import DATA_DIR, environment, results_dir, save_json
from .finetune_curve import write_subset

CONFIGS = {
    "ultralytics_warmup": {"warmup_epochs": 3.0},
    "app": {},
    # an explicit optimizer also needs warmup_bias_lr=0, otherwise Ultralytics starts the bias lr at 0.1
    "app_low_lr": {"optimizer": "AdamW", "lr0": 0.0002, "warmup_bias_lr": 0.0},
    "app_frozen": {"freeze": 10},
}


def read_curve(results_csv: Path) -> dict:
    with open(results_csv) as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    val = [float(r["metrics/mAP50-95(B)"]) for r in rows]
    cls = [float(r["train/cls_loss"]) for r in rows]
    best = max(range(len(val)), key=val.__getitem__)
    return {"val_mAP50-95": val, "train_cls_loss": cls, "best": val[best], "best_epoch": best + 1,
            "last": val[-1], "epochs_run": len(val)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=50, help="number of labelled training images")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--base", default=None, help="base detector (default: app default for this device)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO

    from app.ai import registry
    from app.services.finetune import train_hparams

    base = args.base or registry.weights_name("detector")
    root = (DATA_DIR / "african-wildlife").resolve()
    out = results_dir("finetune/recipe")
    scratch = Path(os.getenv("FT_SCRATCH", Path(tempfile.gettempdir()) / "annotator_ft"))

    pool = sorted((root / "images" / "train").iterdir())
    random.Random(args.seed).shuffle(pool)  # identical to finetune_curve's random selection
    images = pool[: args.k]
    yaml = write_subset(root, images, DATA_DIR / "_finetune_work" / f"recipe_k{args.k}")
    hp = train_hparams(len(images), 50, registry.is_gpu())

    results = {}
    for name in args.configs:
        cfg = {**hp, **CONFIGS[name]}
        print(f"=== {name}: {cfg}", flush=True)
        t0 = time.time()
        YOLO(registry.weights_path(base)).train(
            data=str(yaml), imgsz=640, device=registry.device(), workers=4 if registry.is_gpu() else 0,
            project=str(scratch), name=f"recipe_{name}", exist_ok=True, seed=args.seed, deterministic=True,
            plots=False, verbose=False, val=True, **cfg)
        r = read_curve(scratch / f"recipe_{name}" / "results.csv")
        r.update(settings=cfg, minutes=round((time.time() - t0) / 60, 1))
        results[name] = r
        shutil.rmtree(scratch / f"recipe_{name}", ignore_errors=True)
        save_json({"base": base, "k": args.k, "seed": args.seed, "images": [p.name for p in images],
                   "results": results, "environment": environment()}, out / f"recipe_k{args.k}.json")
        print(f"RESULT {name:20s} best {r['best']:.3f} (epoch {r['best_epoch']}) last {r['last']:.3f} "
              f"| cls loss {r['train_cls_loss'][0]:.2f} -> {r['train_cls_loss'][-1]:.2f} | {r['minutes']} min",
              flush=True)

    _plot(results, out / f"recipe_k{args.k}.png", base, args.k)


def _plot(results: dict, path: Path, base: str, k: int):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, fixed order
    labels = {"ultralytics_warmup": "3-epoch warmup (previous)", "app": "warmup >= 100 steps (app)",
              "app_low_lr": "app + low learning rate", "app_frozen": "app + frozen backbone"}
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for (name, r), c in zip(results.items(), colors):
        y = r["val_mAP50-95"]
        ax.plot(range(1, len(y) + 1), y, color=c, lw=2, label=f"{labels[name]}: best {r['best']:.2f}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation mAP50-95")
    ax.set_title(f"Fine-tuning recipe, {k} labelled images ({Path(base).stem})")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

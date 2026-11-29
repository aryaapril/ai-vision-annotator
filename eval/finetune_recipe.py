"""Which fine-tuning recipe should the app use? A small, controlled comparison.

Same 50 random African Wildlife training images (seed 0, the curve's k=50 set),
same base model, same schedule from the app (train_hparams); only ONE setting
changes per run. Selection is on the VALIDATION split (val mAP50-95 per epoch,
from Ultralytics' results.csv); the test split stays untouched for the curve.

    ultralytics_warmup   update every batch, Ultralytics' 3-epoch warmup (12 steps here)
    app                  update every batch, warmup >= 100 steps, Ultralytics' auto lr (1.25e-3)
    app_low_lr / _1e-4 / _5e-5   same with a fixed, smaller AdamW learning rate
                         (app_lr_5e-5 = the recipe the app uses, train_hparams)
    app_frozen           warmup >= 100 steps + frozen backbone (layers 0-9)
    ultralytics_default  plain Ultralytics defaults (accumulate to 64 images, 3-epoch warmup)

Note: Ultralytics copies the classifier rows of class names that exist in COCO
(elephant, zebra), so epoch 1 already scores well; a good recipe must keep that
and learn buffalo and rhino on top.

    python -m eval.finetune_recipe            # ~2-3 min per config on an RTX A6000 with yolo11x
                                              # (configs already in the results file are skipped)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

from .common import DATA_DIR, environment, results_dir, save_json
from .finetune_curve import write_subset

def _adamw(lr: float) -> dict:
    # an explicit optimizer also needs warmup_bias_lr=0, otherwise Ultralytics starts the bias lr at 0.1
    return {"optimizer": "AdamW", "lr0": lr, "warmup_bias_lr": 0.0}


CONFIGS = {
    "ultralytics_warmup": {"warmup_epochs": 3.0},
    "app": {},
    "app_low_lr": _adamw(0.0002),
    "app_frozen": {"freeze": 10},
    # round 2: plain Ultralytics defaults (accumulate to a nominal batch of 64, 3-epoch warmup)
    # and two lower learning rates
    "ultralytics_default": {"nbs": 64, "warmup_epochs": 3.0},
    "app_lr_1e-4": _adamw(0.0001),
    "app_lr_5e-5": _adamw(0.00005),
}
LABELS = {
    "ultralytics_warmup": "lr 1.25e-3 (auto), 3-epoch warmup", "app": "lr 1.25e-3 (auto)",
    "app_low_lr": "lr 2e-4", "app_frozen": "lr 1.25e-3 (auto), frozen backbone",
    "ultralytics_default": "Ultralytics defaults (lr 1.25e-3, 3-epoch warmup, nbs 64)","app_lr_1e-4": "lr 1e-4",
    "app_lr_5e-5": "lr 5e-5 (app recipe)",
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
    ap.add_argument("--force", action="store_true", help="re-run configs that are already in the results file")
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
    # The app's schedule (batch, updates, warmup, patience) without its optimizer settings: the
    # learning rate is what these runs compare (no override = Ultralytics' automatic choice).
    hp = {k: v for k, v in train_hparams(len(images), 50, registry.is_gpu()).items()
          if k not in ("optimizer", "lr0", "warmup_bias_lr")}

    path = out / f"recipe_k{args.k}.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    same = old.get("base") == base and old.get("seed") == args.seed and old.get("images") == [p.name for p in images]
    results = old.get("results", {}) if same else {}
    for name in args.configs:
        cfg = {**hp, **CONFIGS[name]}
        if name in results and results[name].get("settings") == cfg and not args.force:
            print(f"skip {name} (done)", flush=True)
            continue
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
                   "results": results, "environment": environment()}, path)
        print(f"RESULT {name:20s} best {r['best']:.3f} (epoch {r['best_epoch']}) last {r['last']:.3f} "
              f"| cls loss {r['train_cls_loss'][0]:.2f} -> {r['train_cls_loss'][-1]:.2f} | {r['minutes']} min",
              flush=True)

    _plot(results, out / f"recipe_k{args.k}.png", base, args.k)


def _plot(results: dict, path: Path, base: str, k: int):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # categorical palette, fixed order; a colour follows the config, not its rank
    colors = dict(zip(CONFIGS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]))
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for name in [n for n in CONFIGS if n in results]:
        r = results[name]
        y = r["val_mAP50-95"]
        ax.plot(range(1, len(y) + 1), y, color=colors[name], lw=2, label=f"{LABELS[name]}: best {r['best']:.2f}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation mAP50-95")
    ax.set_title(f"Fine-tuning recipe, {k} labelled images ({Path(base).stem})\n"
                 "warmup >= 100 steps unless a 3-epoch warmup is named", fontsize=10)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # below the axes: the curves fill the whole plot area
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

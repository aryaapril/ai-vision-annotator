"""Human-in-the-loop case study: suggestion quality vs. number of labelled images.

Simulates a user who labels k images in the app and presses "fine-tune":
YOLO11 (COCO-pretrained) is fine-tuned on k training images with the app's own
training recipe (app/services/finetune.py: train_hparams), the checkpoint is
selected on the validation split, and quality is reported on the held-out TEST
split with the same metric code as the zero-shot baselines (COCO detector,
YOLO-World).

Two design questions are answered with ablations:

1. Which images should the user label? (--strategies)
   random       k images drawn at random (nested: the 25 contain the 10, ...)
   uncertainty  active learning with the app's own scoring function
                (app/services/active_learning.py): start from the same 10
                random images; the model fine-tuned on the current set scores
                the remaining pool and the most uncertain images are added
                until the next k is reached.
2. Freeze the pretrained backbone with few labels? (--freeze 0 10)
   0 = train the full network, 10 = freeze the YOLO11 backbone (layers 0-9).
   The app's automatic rule (freeze below 50 images) is checked by this grid.

    python -m eval.finetune_curve --dataset wildlife --ks 10 25 50 100 all --epochs 50 \
        --strategies random uncertainty --freeze 0 10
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


def write_subset(root: Path, images: list[Path], out: Path) -> Path:
    """YOLO dataset dir with the given training images; val = the full val split."""
    if out.exists():
        shutil.rmtree(out)
    (out / "images" / "train").mkdir(parents=True)
    (out / "labels" / "train").mkdir(parents=True)
    for p in images:
        dst = out / "images" / "train" / p.name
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


EVAL_SPLIT = "test"  # best.pt is selected on 'val' during training, so we report on unseen 'test'


def evaluate(det, engine, dataset, split: str = EVAL_SPLIT) -> dict:
    images_dir, gt_path = resolve_dataset(dataset, split)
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
    ap.add_argument("--strategies", nargs="+", default=["random"], choices=["random", "uncertainty"])
    ap.add_argument("--freeze", nargs="+", type=int, default=[0], help="layers to freeze, e.g. 0 10")
    ap.add_argument("--base", default=None, help="base detector (default: app default for this device)")
    ap.add_argument("--open-vocab", default=None, help="YOLO-World weights for the zero-shot baseline")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO

    import tempfile

    from app.ai import registry
    from app.services.active_learning import SCORE_CONF, image_uncertainty, most_uncertain
    from app.services.finetune import auto_freeze, train_hparams

    # Ultralytics writes ~2 checkpoints per epoch; on a network drive that dominates the
    # run time, so training happens on local disk and only the final files are kept.
    scratch = Path(os.getenv("FT_SCRATCH", Path(tempfile.gettempdir()) / "annotator_ft"))

    base = args.base or registry.weights_name("detector")
    ov = args.open_vocab or registry.weights_name("open_vocab")
    root = (DATA_DIR / "african-wildlife" if args.dataset == "wildlife" else Path(args.dataset)).resolve()
    out = results_dir(f"finetune/{Path(args.dataset).name}")
    work = DATA_DIR / "_finetune_work"
    state_path = out / "curve.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if state.get("eval_split") != EVAL_SPLIT:
        state = {}  # results from an older protocol (val split / old training recipe) are not comparable
    curve: list[dict] = state.get("curve", [])

    def save():
        save_json({"base": base, "open_vocab": ov, "epochs": args.epochs, "eval_split": EVAL_SPLIT,
                   "baselines": baselines, "score_conf": SCORE_CONF, "curve": curve,
                   "environment": environment()}, state_path)

    def done(strategy, freeze, k):
        return next((c for c in curve if (c["strategy"], c["freeze"], c["k"]) == (strategy, freeze, k)), None)

    def train(images: list[Path], tag: str, freeze: int) -> Path:
        yaml = write_subset(root, images, work / tag)
        hp = train_hparams(len(images), args.epochs, registry.is_gpu())  # same recipe as the app
        model = YOLO(registry.weights_path(base))
        model.train(data=str(yaml), imgsz=640, device=registry.device(),
                    workers=4 if registry.is_gpu() else 0, project=str(scratch), name=tag, exist_ok=True,
                    seed=args.seed, deterministic=True, plots=False, verbose=False, val=True,
                    freeze=freeze or None, **hp)
        keep = out / "runs" / tag
        (keep / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(scratch / tag / "weights" / "best.pt", keep / "weights" / "best.pt")
        for f in ("results.csv", "args.yaml"):
            if (scratch / tag / f).exists():
                shutil.copy2(scratch / tag / f, keep / f)
        shutil.rmtree(scratch / tag, ignore_errors=True)
        train_hparams_used[tag] = hp
        return keep / "weights" / "best.pt"

    train_hparams_used: dict[str, dict] = {}

    def record(strategy, freeze, images, best: Path):
        r = evaluate(load_model("detector", str(best)), "detector", args.dataset)
        entry = {"strategy": strategy, "freeze": freeze, "k": len(images), "seed": args.seed, **r,
                 "train": train_hparams_used.get(best.parent.parent.name, {}),
                 "weights": str(best), "images": [p.name for p in images]}
        curve.append(entry)
        save()
        print(f"  [{strategy}, freeze={freeze}] k={len(images)}: mAP50-95 {r['mAP50-95']:.3f} "
              f"mAP50 {r['mAP50']:.3f} {r['per_class']}")
        return entry

    baselines = state.get("baselines")
    if not baselines:
        print("baseline: COCO detector (zero-shot)")
        baselines = {"coco_detector": evaluate(load_model("detector", base), "detector", args.dataset)}
        print("baseline: YOLO-World (zero-shot, class names as prompts)")
        baselines["open_vocab"] = evaluate(load_model("open_vocab", ov), "open_vocab", args.dataset)
        save()
    print({k: round(v["mAP50-95"], 3) for k, v in baselines.items()})

    pool = sorted((root / "images" / "train").iterdir())
    shuffled = pool[:]
    random.Random(args.seed).shuffle(shuffled)
    ks = [len(pool) if k == "all" else min(int(k), len(pool)) for k in args.ks]

    # ---------------------------------------------------------------- random selection
    if "random" in args.strategies:
        for freeze in args.freeze:
            for k in ks:
                if done("random", freeze, k):
                    print(f"skip random freeze={freeze} k={k} (done)")
                    continue
                images = shuffled[:k]
                print(f"fine-tuning: random, freeze={freeze}, {k} images")
                record("random", freeze, images, train(images, f"random_f{freeze}_k{k}", freeze))

    # ---------------------------------------------------------------- active learning
    if "uncertainty" in args.strategies:
        al_ks = [k for k in ks if k < len(pool)]  # "all" leaves nothing to select
        selected = shuffled[: al_ks[0]]  # same random start set as the random strategy
        prev_best = None
        for i, k in enumerate(al_ks):
            freeze = auto_freeze(k)  # exactly what the app would do
            if i > 0:
                det = load_model("detector", str(prev_best))
                chosen = {p.name for p in selected}
                scores = {}
                for p in pool:
                    if p.name in chosen:
                        continue
                    dets, _ = det.predict(str(p), conf=SCORE_CONF)
                    scores[p] = image_uncertainty([d.score for d in dets])
                picked = most_uncertain(scores, k - len(selected))
                selected = selected + picked
                print(f"active learning: added {len(picked)} most uncertain images "
                      f"(mean H {np.mean([scores[p] for p in picked]):.2f} vs pool {np.mean(list(scores.values())):.2f})")
            prev = done("uncertainty", freeze, k)
            if prev and prev["images"] == [p.name for p in selected]:
                prev_best = Path(prev["weights"])
                continue
            if i == 0 and done("random", freeze, k):  # identical training set -> reuse
                r = done("random", freeze, k)
                curve.append({**r, "strategy": "uncertainty"})
                save()
                prev_best = Path(r["weights"])
                continue
            print(f"fine-tuning: uncertainty, freeze={freeze}, {k} images")
            prev_best = train(selected, f"uncertainty_f{freeze}_k{k}", freeze)
            record("uncertainty", freeze, selected, prev_best)

    save()
    _plot(baselines, curve, out, base)


def _plot(baselines, curve, out: Path, base: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    series = sorted({(c["strategy"], c["freeze"]) for c in curve})
    style = {"random": "-o", "uncertainty": "-s"}
    for strategy, freeze in series:
        pts = sorted((c["k"], c["mAP50-95"]) for c in curve if (c["strategy"], c["freeze"]) == (strategy, freeze))
        label = f"{strategy} selection, {'backbone frozen' if freeze else 'full network'}"
        ax.plot([p[0] for p in pts], [p[1] for p in pts], style.get(strategy, "-o"), label=label, markersize=4)
    ax.axhline(baselines["coco_detector"]["mAP50-95"], color="gray", ls="--", label="COCO detector (zero-shot)")
    ax.axhline(baselines["open_vocab"]["mAP50-95"], color="purple", ls=":", label="YOLO-World (zero-shot)")
    ks = sorted({c["k"] for c in curve})
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("labelled images used for fine-tuning")
    ax.set_ylabel(f"{EVAL_SPLIT} mAP50-95")
    ax.set_title(f"Suggestion quality vs. labelling effort ({Path(base).stem})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

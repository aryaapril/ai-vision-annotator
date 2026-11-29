"""Human-in-the-loop case study: suggestion quality vs. number of labelled images.

Simulates a user who labels k images in the app and presses "fine-tune":
YOLO11 (COCO-pretrained) is fine-tuned on k training images with the app's own
training recipe (app/services/finetune.py: train_hparams), the checkpoint is
selected on the validation split, and quality is reported on the held-out TEST
split with the same metric code as the zero-shot baselines (COCO detector,
YOLO-World).

Every run uses exactly what the app does, including its freezing rule
(auto_freeze: backbone frozen below 50 images), so both strategies are compared
under identical training. The recipe itself is chosen in eval/finetune_recipe.py.

Which images should the user label? (--strategies)
   random       k images drawn at random (nested: the 25 contain the 10, ...)
   uncertainty  active learning with the app's own scoring function
                (app/services/active_learning.py): start from the same 10
                random images; the model fine-tuned on the current set scores
                the remaining pool and the most uncertain images are added
                until the next k is reached.

    python -m eval.finetune_curve --dataset wildlife --ks 10 25 50 100 all --epochs 50 \
        --strategies random uncertainty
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
        (out / "labels" / "train" / (p.stem + ".txt")).write_text(lbl.read_text(encoding="utf-8") if lbl.exists() else "")
    names = (root / "data.yaml").read_text(encoding="utf-8").split("names:")[1]
    yaml = out / "data.yaml"
    yaml.write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: {(root / 'images' / 'val').as_posix()}\nnames:{names}",
        encoding="utf-8",
    )
    return yaml


EVAL_SPLIT = "test"  # best.pt is selected on 'val' during training, so we report on unseen 'test'
# Bump when the protocol or the app's training recipe changes: older results are then recomputed.
PROTOCOL = "test-split/recipe-3 (AdamW lr 5e-5, warmup >= 100 steps, app freeze rule)"


def evaluate(det, engine, dataset, split: str = EVAL_SPLIT) -> dict:
    images_dir, gt_path = resolve_dataset(dataset, split)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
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
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    if state.get("protocol") != PROTOCOL:
        # Older protocol (val split / previous training recipe): not comparable. Baselines don't
        # depend on the recipe, so they are kept if they were measured on the same split.
        state = {"baselines": state.get("baselines")} if state.get("eval_split") == EVAL_SPLIT else {}
    curve: list[dict] = state.get("curve", [])

    def save():
        save_json({"base": base, "open_vocab": ov, "epochs": args.epochs, "eval_split": EVAL_SPLIT,
                   "protocol": PROTOCOL, "baselines": baselines, "score_conf": SCORE_CONF, "curve": curve,
                   "environment": environment()}, state_path)

    def done(strategy, k):
        return next((c for c in curve if (c["strategy"], c["k"]) == (strategy, k)), None)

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
        for k in ks:
            if done("random", k):
                print(f"skip random k={k} (done)")
                continue
            images = shuffled[:k]
            freeze = auto_freeze(k)  # exactly what the app would do
            print(f"fine-tuning: random, freeze={freeze}, {k} images")
            record("random", freeze, images, train(images, f"random_k{k}", freeze))

    # ---------------------------------------------------------------- active learning
    if "uncertainty" in args.strategies:
        al_ks = [k for k in ks if k < len(pool)]  # "all" leaves nothing to select
        selected = shuffled[: al_ks[0]]  # same random start set as the random strategy
        prev_best = None
        for i, k in enumerate(al_ks):
            freeze = auto_freeze(k)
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
            prev = done("uncertainty", k)
            if prev and prev["images"] == [p.name for p in selected]:
                prev_best = Path(prev["weights"])
                continue
            if i == 0 and done("random", k):  # identical training set -> reuse
                r = done("random", k)
                curve.append({**r, "strategy": "uncertainty"})
                save()
                prev_best = Path(r["weights"])
                continue
            print(f"fine-tuning: uncertainty, freeze={freeze}, {k} images")
            prev_best = train(selected, f"uncertainty_k{k}", freeze)
            record("uncertainty", freeze, selected, prev_best)

    save()
    _plot(baselines, curve, out, base)


def _plot(baselines, curve, out: Path, base: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    style = {"random": ("-o", "#257de0", "random selection"),
             "uncertainty": ("-s", "#f47230", "active learning (most uncertain first)")}
    for strategy in sorted({c["strategy"] for c in curve}):
        pts = sorted((c["k"], c["mAP50-95"]) for c in curve if c["strategy"] == strategy)
        fmt, color, label = style[strategy]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], fmt, color=color, label=label, markersize=5, lw=2)
    ax.axhline(baselines["coco_detector"]["mAP50-95"], color="#666666", ls="--", label="COCO detector (zero-shot)")
    ax.axhline(baselines["open_vocab"]["mAP50-95"], color="#00b894", ls=":", label="YOLO-World (zero-shot)")
    ks = sorted({c["k"] for c in curve})
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("labelled images used for fine-tuning (backbone frozen below 50, as in the app)")
    ax.set_ylabel(f"{EVAL_SPLIT} mAP50-95")
    ax.set_title(f"Suggestion quality vs. labelling effort ({Path(base).stem})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

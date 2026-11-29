"""Simulated annotator: how much work do the AI suggestions save?

For every image a simulated annotator turns the model's suggestions (score >=
threshold, as shown by the app's confidence slider) into the ground truth with
the cheapest sequence of edits:

    accept   suggestion matches a GT object (same class, IoU >= accept_iou)
    adjust   same class, 0.5 <= IoU < accept_iou        -> drag handles
    relabel  wrong class, IoU >= 0.5 (class-agnostic)   -> press a number key (+adjust if needed)
    delete   suggestion matches nothing                 -> false positive
    draw     GT object nobody suggested                 -> drawn manually

Manual baseline = draw every GT object. We report (a) action counts, which
need no assumptions, and (b) estimated time with per-action costs:

    draw_box  7.0 s  Papadopoulos et al., "Extreme clicking for efficient object
                     annotation", ICCV 2017 (7.0 s/box). Conventional drawing is
                     much slower (~25-35 s incl. quality control, Su et al. 2012),
                     so 7 s is deliberately favourable to MANUAL labelling.
    verify    1.6 s  Papadopoulos et al., "We don't need no bounding-boxes",
                     CVPR 2016 (box verification ~1.6 s).
    adjust    3.0 s  assumption (one or two handle drags)
    relabel   1.5 s  assumption (select + number key)
    delete    1.0 s  assumption (select + Del)

Costs can be overridden (--costs) or calibrated from the app's own user-study
log (--sessions sessions.csv sets draw_box to the measured manual s/object).

    python -m eval.simulate_effort --dataset coco_val500 --predictions eval/results/detection/<tag>/predictions.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .common import md_table, results_dir, save_json
from .eval_detection import federated_filter, resolve_dataset

DEFAULT_COSTS = {"draw": 7.0, "verify": 1.6, "adjust": 3.0, "relabel": 1.5, "delete": 1.0}
THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]


def simulate_image(gts: list[dict], preds: list[dict], accept_iou: float) -> dict:
    from app.geometry import box_iou_matrix

    c = dict.fromkeys(("accept", "adjust", "relabel", "delete", "draw"), 0)
    preds = sorted(preds, key=lambda p: -p["score"])
    g_used = [False] * len(gts)
    p_left = []
    G = np.array([g["bbox"] for g in gts]) if gts else np.zeros((0, 4))
    # pass 1: class-aware
    for p in preds:
        best, bi = 0.0, -1
        if len(G):
            ious = box_iou_matrix(np.array([p["bbox"]]), G)[0]
            for i, g in enumerate(gts):
                if not g_used[i] and g["category_id"] == p["category_id"] and ious[i] > best:
                    best, bi = ious[i], i
        if bi >= 0 and best >= 0.5:
            g_used[bi] = True
            c["accept" if best >= accept_iou else "adjust"] += 1
        else:
            p_left.append(p)
    # pass 2: right place, wrong class
    for p in p_left:
        best, bi = 0.0, -1
        if len(G):
            ious = box_iou_matrix(np.array([p["bbox"]]), G)[0]
            for i in range(len(gts)):
                if not g_used[i] and ious[i] > best:
                    best, bi = ious[i], i
        if bi >= 0 and best >= 0.5:
            g_used[bi] = True
            c["relabel"] += 1
            if best < accept_iou:
                c["adjust"] += 1
        else:
            c["delete"] += 1
    c["draw"] = g_used.count(False)
    return c


def cost(counts: dict, k: dict) -> float:
    # accepted and relabelled boxes are also verified by eye
    return (counts["accept"] + counts["relabel"]) * k["verify"] + counts["adjust"] * k["adjust"] + \
        counts["relabel"] * k["relabel"] + counts["delete"] * k["delete"] + counts["draw"] * k["draw"]


def calibrate(sessions_csv: Path) -> float | None:
    rows = [r for r in csv.DictReader(open(sessions_csv)) if r["mode"] == "manual" and int(r["final_objects"]) > 0]
    if not rows:
        return None
    return sum(float(r["active_seconds"]) for r in rows) / sum(int(r["final_objects"]) for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--accept-iou", type=float, default=0.8,
                    help="box IoU at which a suggestion is good enough without adjusting (human box agreement ~0.8-0.9)")
    ap.add_argument("--costs", type=json.loads, default={}, help='e.g. \'{"draw": 10}\'')
    ap.add_argument("--sessions", type=Path, help="app session log CSV to calibrate the draw cost")
    ap.add_argument("--app-threshold", type=float, default=0.15,
                    help="the app's default slider value (chosen from this sweep; was 0.3 before)")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    k = {**DEFAULT_COSTS, **args.costs}
    if args.sessions:
        measured = calibrate(args.sessions)
        if measured:
            print(f"calibrated draw cost from user study: {measured:.2f} s/object")
            k["draw"] = measured

    _, gt_path = resolve_dataset(args.dataset)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    preds = json.loads(args.predictions.read_text(encoding="utf-8"))
    preds = federated_filter(gt, preds)
    gts_by: dict[int, list] = {}
    for a in gt["annotations"]:
        if not a.get("iscrowd"):
            gts_by.setdefault(a["image_id"], []).append(a)
    preds_by: dict[int, list] = {}
    for p in preds:
        preds_by.setdefault(p["image_id"], []).append(p)
    n_gt = sum(len(v) for v in gts_by.values())
    manual_time = n_gt * k["draw"]

    sweep = []
    for t in THRESHOLDS:
        tot = dict.fromkeys(("accept", "adjust", "relabel", "delete", "draw"), 0)
        for im in gt["images"]:
            c = simulate_image(gts_by.get(im["id"], []), [p for p in preds_by.get(im["id"], []) if p["score"] >= t],
                               args.accept_iou)
            for key in tot:
                tot[key] += c[key]
        t_assist = cost(tot, k)
        actions = sum(tot.values())
        sweep.append({
            "threshold": t, **tot,
            "assisted_s_per_obj": t_assist / n_gt, "manual_s_per_obj": k["draw"],
            "time_saved_pct": 100 * (1 - t_assist / manual_time), "speedup": manual_time / t_assist,
            "actions_per_obj": actions / n_gt,
            "drawn_pct": 100 * tot["draw"] / n_gt,
        })
    best = max(sweep, key=lambda r: r["time_saved_pct"])
    at_app = min(sweep, key=lambda r: abs(r["threshold"] - args.app_threshold))

    tag = args.tag or args.predictions.parent.name
    out = results_dir(f"effort/{tag}")
    save_json({"dataset": args.dataset, "predictions": str(args.predictions), "n_images": len(gt["images"]),
               "n_objects": n_gt, "accept_iou": args.accept_iou, "costs_s": k,
               "best": best, "at_app_default": at_app, "sweep": sweep}, out / "effort.json")
    cols = ["threshold", "accept", "adjust", "relabel", "delete", "draw", "assisted_s_per_obj", "time_saved_pct", "speedup"]
    fmt = {"assisted_s_per_obj": "{:.2f}", "time_saved_pct": "{:.1f}", "speedup": "{:.2f}x"}
    (out / "effort.md").write_text(md_table(sweep, cols, fmt), encoding="utf-8")
    _plot(sweep, best, at_app, out, tag)

    print(f"{n_gt} objects | manual {k['draw']:.1f} s/obj")
    for name, r in (("best", best), (f"app default {args.app_threshold}", at_app)):
        print(f"{name:>18}: thr {r['threshold']:.2f} -> {r['assisted_s_per_obj']:.2f} s/obj, "
              f"{r['time_saved_pct']:.1f}% saved ({r['speedup']:.2f}x), only {r['drawn_pct']:.1f}% drawn by hand")


def _plot(sweep, best, at_app, out: Path, tag: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [r["threshold"] for r in sweep]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(t, [r["time_saved_pct"] for r in sweep], "-o", markersize=3)
    a1.axvline(best["threshold"], color="green", ls=":", label=f"best {best['threshold']:.2f}")
    a1.axvline(at_app["threshold"], color="gray", ls="--", label=f"app default {at_app['threshold']:.2f}")
    a1.set_xlabel("confidence threshold")
    a1.set_ylabel("time saved vs manual (%)")
    a1.grid(alpha=0.3)
    a1.legend()
    keys = ["accept", "adjust", "relabel", "delete", "draw"]
    bottom = np.zeros(len(t))
    for key in keys:
        v = np.array([r[key] for r in sweep], float)
        a2.bar(t, v, width=0.04, bottom=bottom, label=key)
        bottom += v
    a2.set_xlabel("confidence threshold")
    a2.set_ylabel("actions")
    a2.legend(fontsize=8)
    fig.suptitle(f"Simulated annotation effort ({tag})")
    fig.tight_layout()
    fig.savefig(out / "effort_vs_threshold.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Reproduce every number in the report with one command.

    python -m eval.run_all --profile quick     # CPU sanity check, ~15-30 min
    python -m eval.run_all --profile full      # GPU, the numbers used in the report
    python -m eval.run_all --summary-only      # just rebuild eval/results/summary.md

Each step runs as its own process; a failing step is logged and the suite
continues. Finished steps are skipped on re-runs (delete the result folder or
pass --force to recompute).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .common import RESULTS_DIR, environment, md_table

PROFILES = {
    "quick": {
        "n": 50,
        "detectors": ["yolo11n.pt", "yolo11s.pt"],
        "open_vocab": ["yolov8s-worldv2.pt"],
        "segmenters": ["mobile_sam.pt"],
        "seg_instances": 100,
        "effort_model": "yolo11s.pt",
        "finetune": {"ks": ["10", "20", "all"], "epochs": 3},
        "similar": {"ks": ["1", "5"], "seeds": ["0"]},
    },
    "full": {
        "n": 500,
        "detectors": ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt"],
        "open_vocab": ["yolov8s-worldv2.pt", "yolov8x-worldv2.pt"],
        "segmenters": ["mobile_sam.pt", "sam2.1_t.pt", "sam2.1_b.pt", "sam2.1_l.pt"],
        "seg_instances": 1000,
        "effort_model": "yolo11x.pt",
        "finetune": {"ks": ["10", "25", "50", "100", "all"], "epochs": 50},
        "similar": {"ks": ["1", "5", "10"], "seeds": ["0", "1", "2"]},
    },
}


def run(step: str, args: list[str], done_marker: Path, force: bool, log: list) -> None:
    # flush=True: when stdout is redirected to a log file, Python buffers it and the
    # progress markers would only appear at the very end.
    if done_marker.exists() and not force:
        print(f"skip  {step} (exists)", flush=True)
        log.append({"step": step, "status": "cached"})
        return
    print(f"\n=== {step} ===", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", *args])
    status = "ok" if r.returncode == 0 else f"FAILED ({r.returncode})"
    log.append({"step": step, "status": status, "minutes": round((time.time() - t0) / 60, 1)})
    print(f"--- {step}: {status} in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), default="quick")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--skip", nargs="*", default=[], help="detection lvis segmentation effort routing finetune similar")
    args = ap.parse_args()
    P = PROFILES[args.profile]
    n = P["n"]
    coco, lvis = f"coco_val{n}", f"lvis_val{n}"
    log: list = []

    if not args.summary_only:
        run("data: COCO", ["eval.datasets", "coco", "--n", str(n)], Path("/nonexistent"), True, log)
        if "lvis" not in args.skip:
            run("data: LVIS", ["eval.datasets", "lvis", "--n", str(n)], Path("/nonexistent"), True, log)
        if not {"finetune", "similar", "routing"} <= set(args.skip):
            run("data: wildlife", ["eval.datasets", "wildlife"], Path("/nonexistent"), True, log)
        if "similar" not in args.skip:
            run("data: other domains", ["eval.datasets", "domains"], Path("/nonexistent"), True, log)

        if "detection" not in args.skip:
            for m in P["detectors"]:
                tag = f"{coco}_detector_{Path(m).stem}"
                run(f"detection {m}", ["eval.eval_detection", "--dataset", coco, "--engine", "detector", "--model", m, "--tag", tag],
                    RESULTS_DIR / "detection" / tag / "metrics.json", args.force, log)
            for m in P["open_vocab"]:
                tag = f"{coco}_open_vocab_{Path(m).stem}"
                run(f"detection {m} (COCO, open-vocab)", ["eval.eval_detection", "--dataset", coco, "--engine", "open_vocab", "--model", m, "--tag", tag],
                    RESULTS_DIR / "detection" / tag / "metrics.json", args.force, log)
        if "lvis" not in args.skip:
            for m in P["open_vocab"]:
                tag = f"{lvis}_open_vocab_{Path(m).stem}"
                run(f"LVIS {m}", ["eval.eval_detection", "--dataset", lvis, "--engine", "open_vocab", "--model", m, "--tag", tag],
                    RESULTS_DIR / "detection" / tag / "metrics.json", args.force, log)
            m = P["effort_model"]
            tag = f"{lvis}_detector_{Path(m).stem}"
            run(f"LVIS {m} (closed-set reference)", ["eval.eval_detection", "--dataset", lvis, "--engine", "detector", "--model", m, "--tag", tag],
                RESULTS_DIR / "detection" / tag / "metrics.json", args.force, log)

        if "segmentation" not in args.skip:
            for m in P["segmenters"]:
                tag = f"{coco}_{Path(m).stem}"
                run(f"segmentation {m}", ["eval.eval_segmentation", "--dataset", coco, "--model", m,
                                          "--max-instances", str(P["seg_instances"]), "--tag", tag],
                    RESULTS_DIR / "segmentation" / tag / "metrics.json", args.force, log)

        if "effort" not in args.skip:
            for m in sorted({P["effort_model"], P["detectors"][0]}):
                det_tag = f"{coco}_detector_{Path(m).stem}"
                run(f"effort {m}", ["eval.simulate_effort", "--dataset", coco, "--predictions",
                                    str(RESULTS_DIR / "detection" / det_tag / "predictions.json"), "--tag", det_tag],
                    RESULTS_DIR / "effort" / det_tag / "effort.json", args.force, log)
            ov = P["open_vocab"][-1]
            det_tag = f"{lvis}_open_vocab_{Path(ov).stem}"
            if "lvis" not in args.skip:
                run(f"effort LVIS {ov}", ["eval.simulate_effort", "--dataset", lvis, "--predictions",
                                          str(RESULTS_DIR / "detection" / det_tag / "predictions.json"), "--tag", det_tag],
                    RESULTS_DIR / "effort" / det_tag / "effort.json", args.force, log)

        if "routing" not in args.skip:
            d, o = P["effort_model"], P["open_vocab"][-1]
            run("routing: hybrid vs YOLO-World vs arbitrated (wildlife)",
                ["eval.eval_routing", "--detector", d, "--open-vocab", o],
                RESULTS_DIR / "routing" / f"wildlife_{Path(d).stem}_{Path(o).stem}" / "metrics.json", args.force, log)

        if "finetune" not in args.skip:
            ft = P["finetune"]
            if args.profile == "full":  # needs a GPU: 4 trainings of yolo11x
                run("fine-tuning recipe check", ["eval.finetune_recipe"],
                    RESULTS_DIR / "finetune" / "recipe" / "recipe_k50.json", args.force, log)
            # Always invoked: the script itself skips (strategy, k) runs already in curve.json.
            run("fine-tuning curve: random vs active learning",
                ["eval.finetune_curve", "--dataset", "wildlife", "--epochs", str(ft["epochs"]), "--ks", *ft["ks"],
                 "--strategies", "random", "uncertainty"],
                Path("/nonexistent"), True, log)

        if "similar" not in args.skip:
            s = P["similar"]
            # full = GPU profile (the app's large models), quick = CPU profile: separate folders, both in the report
            folder = "similar_gpu" if args.profile == "full" else "similar"
            run("find similar vs text prompt (4 image domains)",
                ["eval.eval_similar", "--ks", *s["ks"], "--seeds", *s["seeds"], "--out", folder]
                + (["--force"] if args.force else []),
                RESULTS_DIR / folder / "summary.json", args.force, log)

    write_summary("(rebuilt from existing results)" if args.summary_only else args.profile, log)


# ------------------------------------------------------------------ summary.md
def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def write_summary(profile: str, log: list) -> None:
    R = RESULTS_DIR
    parts = [f"# Evaluation summary\n\nProfile: {profile} · generated {time.strftime('%Y-%m-%d %H:%M')}\n",
             "Environment: `" + json.dumps(environment()) + "`\n"]
    if log:
        parts += ["## Steps\n", md_table(log, ["step", "status", "minutes"]), ""]

    det_rows = []
    for d in sorted((R / "detection").glob("*")) if (R / "detection").exists() else []:
        m = _load(d / "metrics.json")
        if not m:
            continue
        det_rows.append({"run": d.name, "dataset": m["dataset"], "engine": m["engine"], "model": m["model"],
                         "images": m["n_images"], "mAP50-95": m["metrics"]["mAP50-95"], "mAP50": m["metrics"]["mAP50"],
                         "APr": m["metrics"].get("APr", ""), "APc": m["metrics"].get("APc", ""), "APf": m["metrics"].get("APf", ""),
                         "ms/img": m["latency"].get("mean_ms", ""), "device": m["environment"]["gpu"] or "cpu"})
    if det_rows:
        f3 = "{:.3f}"
        parts += ["## Detection (pre-labelling quality)\n",
                  md_table(det_rows, ["dataset", "engine", "model", "images", "mAP50-95", "mAP50", "APr", "APc", "APf", "ms/img", "device"],
                           {"mAP50-95": f3, "mAP50": f3, "APr": f3, "APc": f3, "APf": f3, "ms/img": "{:.0f}"}),
                  "\nAPr/APc/APf: LVIS rare/common/frequent classes (federated protocol, see eval_detection.py).\n"]

    seg_rows = []
    for d in sorted((R / "segmentation").glob("*")) if (R / "segmentation").exists() else []:
        m = _load(d / "metrics.json")
        if not m:
            continue
        a = m["all"]
        seg_rows.append({"model": m["model"], "instances": a["n"], "mIoU box": a["mIoU_box"], "mIoU 1 click": a["mIoU_1click"],
                         "1 click (argmax)": a["mIoU_1click_argmax"], "NoC@85": a["NoC@85"], "NoC@90": a["NoC@90"],
                         "manual vertices@85": a["manual_vertices@85"], "click reduction@85": a["click_reduction@85"],
                         "encode ms": m["latency"]["encode"].get("mean_ms", ""), "decode ms": m["latency"]["decode"].get("mean_ms", "")})
    if seg_rows:
        f3 = "{:.3f}"
        parts += ["## Segmentation (SAM click-to-segment vs manual polygons)\n",
                  md_table(seg_rows, list(seg_rows[0].keys()),
                           {"mIoU box": f3, "mIoU 1 click": f3, "1 click (argmax)": f3, "NoC@85": "{:.2f}", "NoC@90": "{:.2f}",
                            "manual vertices@85": "{:.1f}", "click reduction@85": "{:.1f}x", "encode ms": "{:.0f}", "decode ms": "{:.1f}"}),
                  "\nNoC@k: clicks until IoU >= k% (max 10). Manual vertices: fewest polygon points a perfect annotator needs for the same IoU.\n"]

    eff_rows = []
    for d in sorted((R / "effort").glob("*")) if (R / "effort").exists() else []:
        m = _load(d / "effort.json")
        if not m:
            continue
        for label, r in (("app default", m["at_app_default"]), ("best", m["best"])):
            eff_rows.append({"run": d.name, "setting": label, "threshold": r["threshold"], "objects": m["n_objects"],
                             "manual s/obj": r["manual_s_per_obj"], "assisted s/obj": r["assisted_s_per_obj"],
                             "time saved %": r["time_saved_pct"], "speed-up": r["speedup"], "drawn by hand %": r["drawn_pct"]})
    if eff_rows:
        parts += ["## Effort saved (simulated annotator, boxes)\n",
                  md_table(eff_rows, list(eff_rows[0].keys()),
                           {"manual s/obj": "{:.2f}", "assisted s/obj": "{:.2f}", "time saved %": "{:.1f}",
                            "speed-up": "{:.2f}x", "drawn by hand %": "{:.1f}"}), ""]

    for p in sorted((R / "routing").glob("*/metrics.json")) if (R / "routing").exists() else []:
        m = _load(p)
        rows = [{"routing": k, "mAP50-95": v["mAP50-95"], "mAP50": v["mAP50"], **v["per_class_AP50-95"]}
                for k, v in m["variants"].items()]
        cols = list(rows[0].keys())
        parts += [f"## Routing in a mixed project ({m['dataset']} {m['split']}, {m['detector']} + {m['open_vocab']})\n",
                  f"Known to YOLO11: {', '.join(m['known'])}; not: {', '.join(m['unknown'])}. "
                  f"Removed by arbitration: {m['removed_by_arbitration']}. Per-class columns: AP50-95.\n",
                  md_table(rows, cols, {c: "{:.3f}" for c in cols if c != "routing"}), ""]

    rc = _load(R / "finetune" / "recipe" / "recipe_k50.json")
    if rc:
        rows = [{"recipe": name, "best val mAP50-95": r["best"], "best epoch": r["best_epoch"],
                 "last val mAP50-95": r["last"], "epochs run": r["epochs_run"],
                 "cls loss first -> last": f"{r['train_cls_loss'][0]:.2f} -> {r['train_cls_loss'][-1]:.2f}",
                 "minutes": r["minutes"]} for name, r in rc["results"].items()]
        parts += [f"## Fine-tuning recipe check ({rc['k']} labelled images, {Path(rc['base']).stem}, val split)\n",
                  md_table(rows, list(rows[0].keys()),
                           {"best val mAP50-95": "{:.3f}", "last val mAP50-95": "{:.3f}"}),
                  "\n![](finetune/recipe/recipe_k50.png)\n"]

    ft = _load(R / "finetune" / "wildlife" / "curve.json")
    if ft:
        rows = [{"setting": "COCO detector (zero-shot)", "mAP50-95": ft["baselines"]["coco_detector"]["mAP50-95"],
                 **ft["baselines"]["coco_detector"]["per_class"]},
                {"setting": "YOLO-World (zero-shot)", "mAP50-95": ft["baselines"]["open_vocab"]["mAP50-95"],
                 **ft["baselines"]["open_vocab"]["per_class"]}]
        curve = sorted(ft["curve"], key=lambda c: (c.get("strategy", "random"), c["k"]))
        rows += [{"setting": f"{c.get('strategy', 'random')} · {c['k']} images"
                             f"{' · frozen backbone' if c.get('freeze') else ''}",
                  "mAP50-95": c["mAP50-95"], "mAP50": c["mAP50"], **c["per_class"]} for c in curve]
        rows[0]["mAP50"] = ft["baselines"]["coco_detector"]["mAP50"]
        rows[1]["mAP50"] = ft["baselines"]["open_vocab"]["mAP50"]
        classes = list(ft["baselines"]["coco_detector"]["per_class"])
        parts += [f"## Fine-tuning case study (African Wildlife, {ft.get('eval_split', 'val')} split)\n",
                  f"Protocol: {ft.get('protocol', 'previous recipe')}. Random selection vs active learning; "
                  "per-class columns are AP50-95.\n",
                  md_table(rows, ["setting", "mAP50-95", "mAP50", *classes],
                           {k: "{:.3f}" for k in ["mAP50-95", "mAP50", *classes]}),
                  "\n![](finetune/wildlife/learning_curve.png)\n"]

    # find similar: the app's GPU models (eval_similar --out similar_gpu) and its CPU models (default folder)
    for folder, label in (("similar_gpu", "GPU models: YOLOE-11L, YOLO-World v2-x"),
                          ("similar", "CPU models: YOLOE-11s, YOLO-World v2-s")):
        sim = R / folder / "summary.md"
        if sim.exists():
            title, *body = sim.read_text(encoding="utf-8").lstrip("# ").splitlines()
            parts += [f"## {title} ({label})\n", "\n".join(body), f"![]({folder}/plot.png)\n"]

    us = sorted((R / "user_study").glob("*/user_study.md")) if (R / "user_study").exists() else []
    for p in us:
        parts += [f"## User study ({p.parent.name})\n", p.read_text(encoding="utf-8")]

    R.mkdir(parents=True, exist_ok=True)
    (R / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"\nsummary -> {R / 'summary.md'}")


if __name__ == "__main__":
    main()

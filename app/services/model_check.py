"""Model check: is the AI good or bad on *this* project?

Benchmarks (eval/) say how a model does on public datasets. A user labelling
their own domain needs the answer for their own images. The images marked
*done* are human-verified, so they are ground truth: the model check runs an AI
engine on them, exactly as the editor would, and compares its suggestions with
the user's labels.

Leakage is avoided on purpose:
* find similar is scored leave-one-out: the image being scored never prompts
  the model with its own boxes (examples come from the other done images);
* a fine-tuned model is only scored on the images it was NOT trained on
  (its validation split and images marked done after training), because
  training images would flatter it.

Reported: AP50 per class and overall, precision / recall / F1 over the
confidence threshold (the best one is offered as the slider value), the
estimated annotation time saved at that threshold (same per-action costs as
eval/simulate_effort.py), a plain-language verdict and the worst images.
"""
from __future__ import annotations

import json
import logging
import random
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..config import settings
from ..db import Project, session_scope
from ..geometry import box_iou_matrix
from ..schemas import DetectRequest, SimilarRequest
from .detection import detect_image, finetuned_path, resolve_engine
from .export import image_path
from .finetune import _split
from .similar import NoExamples, find_similar

log = logging.getLogger(__name__)

MATCH_IOU = 0.5  # a suggestion counts as correct at IoU >= 0.5 with a same-class verified box
GOOD_IOU = 0.75  # below this a correct suggestion still needs its handles dragged
THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]
# Seconds per action (sources in eval/simulate_effort.py): drawing a box by hand is
# deliberately cheap (7 s, extreme clicking) so the saving is not overstated.
COSTS = {"draw": 7.0, "verify": 1.6, "adjust": 3.0, "delete": 1.0}
MIN_IMAGES = 3


# ------------------------------------------------------------------ scoring (pure functions)
def match(gts: list[dict], preds: list[dict], iou_thr: float = MATCH_IOU):
    """Greedy, class-aware matching (highest score first). Returns (tp_ious, n_fp, n_fn)."""
    used = [False] * len(gts)
    tps: list[float] = []
    fp = 0
    for p in sorted(preds, key=lambda p: -p["score"]):
        best, bi = 0.0, -1
        cands = [i for i, g in enumerate(gts) if not used[i] and g["class_id"] == p["class_id"]]
        if cands:
            ious = box_iou_matrix(np.array([p["bbox"]]), np.array([gts[i]["bbox"] for i in cands]))[0]
            j = int(np.argmax(ious))
            best, bi = float(ious[j]), cands[j]
        if best >= iou_thr:
            used[bi] = True
            tps.append(best)
        else:
            fp += 1
    return tps, fp, used.count(False)


def average_precision(per_image: list[tuple[list[dict], list[dict]]], class_id: int) -> float | None:
    """AP at IoU 0.5 for one class (all-point interpolated PR curve, as in VOC 2010+ / COCO)."""
    n_gt = sum(1 for gts, _ in per_image for g in gts if g["class_id"] == class_id)
    if n_gt == 0:
        return None
    scored = []  # (score, is_tp)
    for gts, preds in per_image:
        g = [x for x in gts if x["class_id"] == class_id]
        used = [False] * len(g)
        for p in sorted((p for p in preds if p["class_id"] == class_id), key=lambda p: -p["score"]):
            ok = False
            if g:
                ious = box_iou_matrix(np.array([p["bbox"]]), np.array([x["bbox"] for x in g]))[0]
                for j in np.argsort(-ious):
                    if ious[j] < MATCH_IOU:
                        break
                    if not used[j]:
                        used[j] = ok = True
                        break
            scored.append((p["score"], ok))
    if not scored:
        return 0.0
    scored.sort(key=lambda s: -s[0])
    tp = np.cumsum([s[1] for s in scored])
    fp = np.cumsum([not s[1] for s in scored])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]  # precision envelope
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def at_threshold(per_image, t: float) -> dict:
    tp = fp = fn = good = 0
    for gts, preds in per_image:
        ious, f_p, f_n = match(gts, [p for p in preds if p["score"] >= t])
        tp += len(ious)
        good += sum(i >= GOOD_IOU for i in ious)
        fp += f_p
        fn += f_n
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"threshold": t, "precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tp_exact": good}


def effort(op: dict) -> dict:
    """Time to turn the suggestions into the verified labels vs. drawing everything by hand."""
    n = op["tp"] + op["fn"]
    manual = COSTS["draw"] * n
    assisted = (COSTS["verify"] * op["tp"] + COSTS["adjust"] * (op["tp"] - op["tp_exact"])
                + COSTS["delete"] * op["fp"] + COSTS["draw"] * op["fn"])
    return {"manual_s": round(manual, 1), "assisted_s": round(assisted, 1),
            "time_saved_pct": round(100 * (1 - assisted / manual), 1) if manual else 0.0,
            "speedup": round(manual / assisted, 2) if assisted else None,
            "accepted": op["tp_exact"], "adjusted": op["tp"] - op["tp_exact"], "deleted": op["fp"], "drawn": op["fn"],
            "costs_s": COSTS}


def verdict(best: dict, saved_pct: float) -> dict:
    """Plain-language rating from F1, with advice that follows the precision / recall balance."""
    f1, p, r = best["f1"], best["precision"], best["recall"]
    if f1 >= 0.8:
        level, title = "strong", "Strong: suggestions are reliable"
    elif f1 >= 0.6:
        level, title = "good", "Good: clear time saver"
    elif f1 >= 0.4 or saved_pct > 0:
        level, title = "fair", "Fair: helps, but needs corrections"
    else:
        return {"level": "weak", "title": "Weak: the model does not know these classes yet",
                "advice": "Label a few images by hand, then use Find similar (G) or fine-tune, and check again."}
    if p - r >= 0.15:
        how = "almost always right" if p >= 0.9 else "mostly right" if p >= 0.7 else "often wrong"
        advice = (f"Suggestions are {how} ({p:.0%} correct) but {1 - r:.0%} of objects are missed: "
                  "Accept the good ones, then draw the missing ones.")
    elif r - p >= 0.15:
        advice = (f"Finds {r:.0%} of objects but {1 - p:.0%} of suggestions are wrong: "
                  f"set Min. confidence to {best['threshold']:.2f} and reject the rest with Del.")
    else:
        advice = f"Review each suggestion with Tab / A / Del at Min. confidence {best['threshold']:.2f}."
    if level == "fair":
        advice += (" Find similar (G) uses your accepted boxes right away; fine-tuning becomes possible at 8 done"
                   " images (in our evaluation, 10 labelled images already beat the pretrained models).")
    return {"level": level, "title": title, "advice": advice}


# Annotation sources each checked engine produces itself; "manual" and "segmenter" (SAM clicks) are human-driven.
# "auto" may use YOLO11, YOLO-World and the project's fine-tune, so all three count as its own output.
ENGINE_SOURCES = {
    "auto": {"detector", "open_vocab", "finetuned"},
    "detector": {"detector"},
    "open_vocab": {"open_vocab"},
    "finetuned": {"finetuned"},
    "similar": {"visual_prompt"},
}
CIRCULAR_SHARE = 0.8


def apply_provenance(res: dict, sources: list[str], engine: str) -> dict:
    """The ground truth is the user's verified boxes. If most of them are this engine's own suggestions that
    were accepted, objects it missed and nobody drew are absent from the ground truth, so recall (and AP) are
    upper bounds. Report the share and, above CIRCULAR_SHARE, downgrade the verdict instead of praising it."""
    own = ENGINE_SOURCES.get(engine, ENGINE_SOURCES["auto"])
    total = len(sources)
    from_engine = sum(1 for s in sources if s in own)
    by_hand = sum(1 for s in sources if s in ("manual", "segmenter"))
    res["provenance"] = {"total": total, "from_this_engine": from_engine, "by_hand": by_hand}
    share = from_engine / total if total else 0.0
    res["circular"] = bool(total) and share >= CIRCULAR_SHARE
    if res["circular"]:
        res["verdict"] = {
            "level": "caution",
            "title": "Probably overestimated: your ground truth comes from this AI",
            "advice": (f"{from_engine} of your {total} verified boxes are suggestions of this engine that you accepted"
                       f" ({by_hand} drawn by hand). Objects it missed and nobody drew are not in the ground truth,"
                       " so recall and AP here are upper bounds. Draw the missing objects (B) on a few done images,"
                       " then run the check again."),
        }
    return res


def summarise(per_image, classes: dict[int, str], names: list[str]) -> dict:
    sweep = [at_threshold(per_image, t) for t in THRESHOLDS]
    best = max(sweep, key=lambda s: (s["f1"], -s["threshold"]))
    per_class = []
    for cid, cname in classes.items():
        ap = average_precision(per_image, cid)
        if ap is None:
            continue
        sub = [([g for g in gts if g["class_id"] == cid], [p for p in preds if p["class_id"] == cid])
               for gts, preds in per_image]
        op = at_threshold(sub, best["threshold"])
        per_class.append({"class_id": cid, "class": cname, "n_gt": op["tp"] + op["fn"], "ap50": round(ap, 4),
                          "precision": round(op["precision"], 3), "recall": round(op["recall"], 3)})
    per_class.sort(key=lambda c: c["ap50"])
    eff = effort(best)
    failures = []
    for (gts, preds), name in zip(per_image, names):
        _, fp, fn = match(gts, [p for p in preds if p["score"] >= best["threshold"]])
        failures.append({"name": name, "fp": fp, "fn": fn})
    return {
        "map50": round(float(np.mean([c["ap50"] for c in per_class])), 4) if per_class else 0.0,
        "per_class": per_class,
        "sweep": [{k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()} for s in sweep],
        "best": {k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()},
        "effort": eff,
        "verdict": verdict(best, eff["time_saved_pct"]),
        "failures": failures,
    }


# ------------------------------------------------------------------ background job
_jobs: dict[int, dict] = {}
_lock = threading.Lock()


def _store(project_id: int):
    d = settings.data_dir / "model_checks"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"project_{project_id}.json"


def results(project_id: int) -> dict:
    p = _store(project_id)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def status(project_id: int) -> dict:
    with _lock:
        job = dict(_jobs.get(project_id, {"status": "idle"}))
    job["results"] = results(project_id)
    return job


def forget(project_id: int) -> None:
    """Drop a deleted project's stored result and job state."""
    with _lock:
        _jobs.pop(project_id, None)
    _store(project_id).unlink(missing_ok=True)


class CheckError(RuntimeError):
    pass


def start(project_id: int, engine: str, max_images: int) -> dict:
    db = session_scope()
    try:
        n_done = sum(i.status == "done" for i in db.get(Project, project_id).images)
    finally:
        db.close()
    if n_done < MIN_IMAGES:
        raise CheckError(f"mark at least {MIN_IMAGES} images as done first: they are the ground truth "
                         f"the AI is scored against (have {n_done})")
    with _lock:
        if _jobs.get(project_id, {}).get("status") == "running":
            raise CheckError("a model check is already running for this project")
        _jobs[project_id] = {"status": "running", "engine": engine, "done": 0, "total": 0}
    threading.Thread(target=_run, args=(project_id, engine, max_images), daemon=True).start()
    return status(project_id)


def _set(project_id: int, **kw) -> None:
    with _lock:
        _jobs[project_id].update(kw)


def not_trained_on(done: list, weights: str) -> tuple[list, str]:
    """The done images a fine-tuned model never saw in training. Exactly its training images are left out
    (read from the run's dataset folder), so its validation images and every image marked done after the
    training both count."""
    train_dir = Path(weights).parents[2] / "dataset" / "images" / "train"  # run_<id>/train/weights/best.pt
    if train_dir.is_dir():
        seen = {p.name for p in train_dir.iterdir()}
        return ([i for i in done if Path(i.filename).name not in seen],
                "fine-tuned model: scored only on images it was not trained on (its validation images and "
                "images marked done after training)")
    # dataset folder removed: fall back to the deterministic split
    return [i for i in done if _split(i) == "val"], "fine-tuned model: scored only on its validation images"


def _run(project_id: int, engine: str, max_images: int) -> None:
    db = session_scope()
    try:
        project = db.get(Project, project_id)
        classes = {c.id: c.name for c in project.classes}
        done = [i for i in project.images if i.status == "done"]
        note = ""
        resolved = "similar" if engine == "similar" else resolve_engine(engine, project, classes)
        weights = finetuned_path(project) if resolved.startswith("finetuned") else None
        if weights:
            done, note = not_trained_on(done, weights)
        if engine == "similar":
            note = "leave-one-out: each image is scored with examples from the project's other labelled images only"
        if len(done) < MIN_IMAGES:
            raise CheckError(f"needs at least {MIN_IMAGES} images marked done"
                             + (" that the fine-tuned model was not trained on" if note.startswith("fine") else "")
                             + f" (have {len(done)})")
        random.Random(0).shuffle(done)
        done = done[:max_images]
        _set(project_id, total=len(done))

        per_image, names, latency, engines, sources = [], [], [], set(), []
        for n, img in enumerate(done, 1):
            verified = [a for a in img.annotations if a.status == "accepted" and a.class_id in classes]
            gts = [{"class_id": a.class_id, "bbox": a.bbox} for a in verified]
            sources += [a.source or "manual" for a in verified]
            path, key = str(image_path(img)), f"{img.id}:{img.filename}"
            t0 = time.perf_counter()
            try:
                if engine == "similar":
                    resp = find_similar(db, img, path, SimilarRequest(
                        use_current_image=False, conf=0.05, max_reference_images=8), key)
                else:
                    resp = detect_image(project, img, path, DetectRequest(engine=engine, conf=0.05), key)
                preds = [{"class_id": s.class_id, "bbox": s.bbox, "score": s.score}
                         for s in resp.suggestions if s.class_id is not None]
                engines.add(resp.engine)
            except NoExamples:
                preds = []  # no other image has an example of these classes
            latency.append((time.perf_counter() - t0) * 1000)
            per_image.append((gts, preds))
            names.append({"id": img.id, "file": img.original_name})
            _set(project_id, done=n)

        res = apply_provenance(summarise(per_image, classes, names), sources, engine)
        res["failures"] = sorted(
            [{"image_id": nm["id"], "file": nm["file"], **f} for nm, f in zip(names, res["failures"])],
            key=lambda f: -(f["fp"] + f["fn"]))[:8]
        res.update({
            "engine": engine, "engine_used": " / ".join(sorted(engines)) or engine, "note": note,
            "n_images": len(per_image), "n_objects": sum(len(g) for g, _ in per_image),
            "ms_per_image": round(float(np.mean(latency)), 1) if latency else None,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        })
        store = results(project_id)
        store[engine] = res
        _store(project_id).write_text(json.dumps(store), encoding="utf-8")
        _set(project_id, status="done")
    except Exception as e:  # noqa: BLE001
        if not isinstance(e, CheckError):
            log.exception("model check failed")
        _set(project_id, status="failed", message=str(e))
    finally:
        db.close()

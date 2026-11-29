"""Analyse the real user study logged by the app (manual vs. AI-assisted).

Study protocol (see eval/README.md): the annotator splits their own photos
into two random halves of similar difficulty, labels one half in Manual mode
and the other in AI-assisted mode (alternating blocks to cancel learning
effects). The app logs active time, clicks and edit actions per image.

Input: the CSV from the project page ("Download session log") or directly the
SQLite database (--db data/annotator.db --project 1).

    python -m eval.analyze_user_study --csv sessions_project_1.csv
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path

import numpy as np

from .common import bootstrap_ci, md_table, results_dir, save_json


def load(args) -> list[dict]:
    if args.csv:
        rows = list(csv.DictReader(open(args.csv)))
    else:
        con = sqlite3.connect(args.db)
        con.row_factory = sqlite3.Row
        q = """SELECT s.* FROM annotation_sessions s JOIN images i ON i.id = s.image_id
               WHERE i.project_id = ? ORDER BY s.id"""
        rows = [dict(r) for r in con.execute(q, (args.project,))]
    for r in rows:
        for k in ("active_seconds",):
            r[k] = float(r[k])
        for k in ("clicks", "keystrokes", "created", "edited", "deleted", "ai_suggested", "ai_accepted",
                  "ai_rejected", "final_objects", "image_id"):
            r[k] = int(r[k])
    # One image may be visited several times: merge visits per (image, mode).
    merged: dict[tuple, dict] = {}
    for r in rows:
        key = (r["image_id"], r["mode"])
        m = merged.setdefault(key, {**r, "visits": 0})
        if m["visits"]:
            for k in ("active_seconds", "clicks", "keystrokes", "created", "edited", "deleted",
                      "ai_suggested", "ai_accepted", "ai_rejected"):
                m[k] += r[k]
            m["final_objects"] = r["final_objects"]  # state after the last visit
        m["visits"] += 1
    return [m for m in merged.values() if m["final_objects"] > 0 and m["active_seconds"] >= 2]


def permutation_test(a, b, n=10000, seed=0) -> float:
    """Two-sided permutation test on the difference of means (no scipy needed)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    obs = abs(a.mean() - b.mean())
    pool = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n):
        rng.shuffle(pool)
        hits += abs(pool[: len(a)].mean() - pool[len(a):].mean()) >= obs
    return (hits + 1) / (n + 1)


def summarise(rs: list[dict]) -> dict:
    spo = [r["active_seconds"] / r["final_objects"] for r in rs]
    cpo = [r["clicks"] / r["final_objects"] for r in rs]
    objs = sum(r["final_objects"] for r in rs)
    sugg = sum(r["ai_suggested"] for r in rs)
    return {
        "images": len(rs), "objects": objs,
        "s_per_obj_pooled": sum(r["active_seconds"] for r in rs) / objs,
        "s_per_obj_mean": float(np.mean(spo)), "s_per_obj_ci95": bootstrap_ci(spo),
        "s_per_img_median": float(np.median([r["active_seconds"] for r in rs])),
        "clicks_per_obj": sum(r["clicks"] for r in rs) / objs, "clicks_per_obj_ci95": bootstrap_ci(cpo),
        "ai_acceptance": sum(r["ai_accepted"] for r in rs) / sugg if sugg else None,
        "ai_rejection": sum(r["ai_rejected"] for r in rs) / sugg if sugg else None,
        "_spo": spo, "_cpo": cpo,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--db", type=Path, default=Path("data/annotator.db"))
    ap.add_argument("--project", type=int, default=1)
    ap.add_argument("--tag", default="user_study")
    args = ap.parse_args()

    rows = load(args)
    by = {m: summarise([r for r in rows if r["mode"] == m]) for m in ("manual", "assisted")
          if any(r["mode"] == m for r in rows)}
    if len(by) < 2:
        raise SystemExit("need sessions in BOTH manual and assisted mode")
    man, ass = by["manual"], by["assisted"]
    result = {
        "manual": {k: v for k, v in man.items() if not k.startswith("_")},
        "assisted": {k: v for k, v in ass.items() if not k.startswith("_")},
        "speedup_time": man["s_per_obj_pooled"] / ass["s_per_obj_pooled"],
        "time_saved_pct": 100 * (1 - ass["s_per_obj_pooled"] / man["s_per_obj_pooled"]),
        "click_reduction": man["clicks_per_obj"] / ass["clicks_per_obj"],
        "p_value_time_per_obj": permutation_test(man["_spo"], ass["_spo"]),
        "p_value_clicks_per_obj": permutation_test(man["_cpo"], ass["_cpo"]),
    }
    out = results_dir(f"user_study/{args.tag}")
    save_json(result, out / "user_study.json")
    tbl = [
        {"metric": "images", "manual": man["images"], "assisted": ass["images"]},
        {"metric": "objects", "manual": man["objects"], "assisted": ass["objects"]},
        {"metric": "seconds / object", "manual": f"{man['s_per_obj_pooled']:.2f}", "assisted": f"{ass['s_per_obj_pooled']:.2f}"},
        {"metric": "seconds / object 95% CI", "manual": "[{:.2f}, {:.2f}]".format(*man["s_per_obj_ci95"]),
         "assisted": "[{:.2f}, {:.2f}]".format(*ass["s_per_obj_ci95"])},
        {"metric": "clicks / object", "manual": f"{man['clicks_per_obj']:.2f}", "assisted": f"{ass['clicks_per_obj']:.2f}"},
        {"metric": "AI suggestions accepted", "manual": "-", "assisted": f"{100 * (ass['ai_acceptance'] or 0):.0f}%"},
    ]
    md = md_table(tbl, ["metric", "manual", "assisted"])
    md += (f"\n\nSpeed-up {result['speedup_time']:.2f}x ({result['time_saved_pct']:.1f}% time saved), "
           f"{result['click_reduction']:.2f}x fewer clicks. Permutation test p = {result['p_value_time_per_obj']:.4f} (time), "
           f"{result['p_value_clicks_per_obj']:.4f} (clicks).\n")
    (out / "user_study.md").write_text(md, encoding="utf-8")
    _plot(man, ass, out)
    print(md)


def _plot(man, ass, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    a1.boxplot([man["_spo"], ass["_spo"]], tick_labels=["manual", "AI-assisted"], showmeans=True)
    a1.set_ylabel("seconds per object (per image)")
    a1.grid(alpha=0.3)
    a2.boxplot([man["_cpo"], ass["_cpo"]], tick_labels=["manual", "AI-assisted"], showmeans=True)
    a2.set_ylabel("clicks per object (per image)")
    a2.grid(alpha=0.3)
    fig.suptitle("User study: annotation effort")
    fig.tight_layout()
    fig.savefig(out / "user_study.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

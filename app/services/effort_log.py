"""Turn raw editor sessions into one record per labelled image (shared by the Effort panel and
eval/analyze_user_study.py, so the app and the report count effort the same way).

* A visit without any labelling action (nothing created, edited, deleted, accepted or rejected) is not
  labelling work: opening a finished image again only to look at it, or to press Done, must not count its
  objects a second time.
* Several working visits to the same image in the same mode are merged: their time and actions add up, and
  the image's objects are the state after the last visit.
* An image worked on in both modes cannot be attributed to either, so it is left out of the comparison. The
  same holds for a manual visit that accepted AI suggestions (they were made before switching to Manual).
* Fly-bys (under 2 s of active time) and images left without objects are dropped.
"""
from __future__ import annotations

COUNTERS = ("active_seconds", "clicks", "keystrokes", "created", "edited", "deleted",
            "ai_suggested", "ai_accepted", "ai_rejected")
WORK = ("created", "edited", "deleted", "ai_accepted", "ai_rejected")
MIN_IMAGES_PER_MODE = 5  # a comparison from fewer images is not shown as a result (one study block = 5)


def per_image(rows: list[dict]) -> tuple[list[dict], int]:
    """rows: sessions in chronological order (dicts with the session fields). Returns (one record per
    (image, mode), number of images left out because they were worked on in both modes)."""
    merged: dict[tuple, dict] = {}
    for r in rows:
        if not any(r[k] for k in WORK):
            continue
        key = (r["image_id"], r["mode"])
        m = merged.get(key)
        if m is None:
            merged[key] = {**r, "visits": 1}
            continue
        for k in COUNTERS:
            m[k] += r[k]
        m["final_objects"] = r["final_objects"]  # state after the last visit
        m["visits"] += 1
    modes: dict[int, set] = {}
    for img, mode in merged:
        modes.setdefault(img, set()).add(mode)
    mixed = {img for img, ms in modes.items() if len(ms) > 1}
    mixed |= {img for (img, mode), m in merged.items() if mode == "manual" and m["ai_accepted"] > 0}
    out = [m for (img, _), m in merged.items()
           if img not in mixed and m["final_objects"] > 0 and m["active_seconds"] >= 2]
    return out, len(mixed)

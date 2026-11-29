"""Download model weights into WEIGHTS_DIR (used at Docker build time).

    python scripts/download_weights.py --set cpu      # small models (default)
    python scripts/download_weights.py --set gpu      # large models
    python scripts/download_weights.py --set all
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

SETS = {
    "cpu": ["yolo11s.pt", "yolov8s-worldv2.pt", "mobile_sam.pt", "yoloe-11s-seg.pt"],
    "gpu": ["yolo11x.pt", "yolov8x-worldv2.pt", "sam2.1_l.pt", "yoloe-11l-seg.pt"],
}
SETS["all"] = SETS["cpu"] + SETS["gpu"] + ["yolo11n.pt", "yolo11m.pt", "yolo11l.pt", "sam2.1_b.pt", "sam2.1_t.pt"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=sorted(SETS), default="cpu")
    ap.add_argument("--dir", default=os.getenv("WEIGHTS_DIR", "weights"))
    args = ap.parse_args()

    from ultralytics.utils.downloads import attempt_download_asset

    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in SETS[args.set]:
        path = attempt_download_asset(str(out / name))
        print(f"ok  {path}")

    # YOLO-World needs the CLIP ViT-B/32 text encoder; Ultralytics loads it from <weights>/clip.
    import clip

    clip.load("ViT-B/32", device="cpu", download_root=str(out / "clip"))
    print(f"ok  {out / 'clip' / 'ViT-B-32.pt'}")


if __name__ == "__main__":
    main()

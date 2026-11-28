"""Promptable segmentation with SAM / MobileSAM / SAM 2.

Latency design: SAM = heavy image encoder (ViT) + tiny prompt decoder. The
encoder output (image embedding) depends only on the image, so it is computed
once per image and cached (LRU). Every further click or box on that image only
runs the decoder, which takes milliseconds even on CPU. This makes the
click-to-segment tool feel interactive.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..geometry import mask_bbox, mask_to_polygons


@dataclass
class SegResult:
    mask: np.ndarray  # bool HxW
    score: float


class Segmenter:
    def __init__(self, weights: str, device: str, cache_size: int = 8, imgsz: int = 1024):
        from ultralytics.models.sam import Predictor, SAM2Predictor

        self.weights = weights
        self.name = Path(weights).name
        self.device = device
        cls = SAM2Predictor if "sam2" in self.name.lower() else Predictor
        self.predictor = cls(
            overrides=dict(
                model=weights,
                task="segment",
                mode="predict",
                imgsz=imgsz,
                conf=0.0,
                device=device,
                quantize=16 if device.startswith("cuda") else None,
                verbose=False,
                save=False,
            )
        )
        self._cache: "OrderedDict[str, tuple[object, tuple[int, int]]]" = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()
        self.last_encode_ms = 0.0
        # Build the model and warm up the encoder.
        self._encode("__warmup__", np.zeros((256, 256, 3), dtype=np.uint8))
        self._cache.clear()

    # ------------------------------------------------------------------ cache
    def _encode(self, key: str, image_bgr: np.ndarray):
        t0 = time.perf_counter()
        self.predictor.set_image(image_bgr)
        feats = self.predictor.features
        self.predictor.features = None  # we own the cache, not the predictor
        self.last_encode_ms = (time.perf_counter() - t0) * 1000
        entry = (feats, image_bgr.shape[:2])
        self._cache[key] = entry
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return entry

    def _features(self, key: str, image: str | Path | np.ndarray):
        if key in self._cache:
            self._cache.move_to_end(key)
            self.last_encode_ms = 0.0
            return self._cache[key]
        if isinstance(image, (str, Path)):
            arr = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if arr is None:
                raise ValueError(f"cannot read image {image}")
        else:
            arr = image
        return self._encode(key, arr)

    def precompute(self, key: str, image: str | Path | np.ndarray) -> float:
        """Encode an image ahead of time (called when the user opens it)."""
        with self._lock:
            self._features(key, image)
            return self.last_encode_ms

    # ------------------------------------------------------------------ inference
    def segment(
        self,
        key: str,
        image: str | Path | np.ndarray,
        points: list[list[float]] | None = None,
        labels: list[int] | None = None,
        box_xyxy: list[float] | None = None,
        whole_object: bool = True,
    ) -> tuple[SegResult | None, float]:
        """Segment ONE object from clicks and/or a box. Returns (result, ms)."""
        if not points and box_xyxy is None:
            return None, 0.0
        with self._lock:
            t0 = time.perf_counter()
            feats, src_shape = self._features(key, image)
            pts = lbl = None
            if points:
                pts = np.asarray([points], dtype=np.float32)  # (1, N, 2): one object, N clicks
                lbl = np.asarray([labels if labels else [1] * len(points)], dtype=np.int32)
            bxs = np.asarray([box_xyxy], dtype=np.float32) if box_xyxy is not None else None
            # A single click is ambiguous (part vs whole object): ask SAM for 3
            # candidates and keep the one with the highest predicted IoU.
            multimask = box_xyxy is None and points is not None and len(points) == 1
            masks, boxes = self.predictor.inference_features(
                feats, src_shape, bboxes=bxs, points=pts, labels=lbl, multimask_output=multimask
            )
            ms = (time.perf_counter() - t0) * 1000
        if masks is None or len(masks) == 0:
            return None, ms
        scores = boxes[:, 4].float().cpu().numpy()
        if multimask and whole_object:
            best = pick_mask(scores, masks.flatten(1).sum(1).cpu().numpy())
        else:
            best = int(np.argmax(scores))
        return SegResult(mask=masks[best].cpu().numpy().astype(bool), score=float(scores[best])), ms

    def segment_boxes(
        self, key: str, image: str | Path | np.ndarray, boxes_xyxy: list[list[float]], batch: int = 32
    ) -> tuple[list[SegResult], float]:
        """Box -> mask for many objects at once (used for 'auto-segment all')."""
        if not boxes_xyxy:
            return [], 0.0
        out: list[SegResult] = []
        with self._lock:
            t0 = time.perf_counter()
            feats, src_shape = self._features(key, image)
            for i in range(0, len(boxes_xyxy), batch):
                chunk = np.asarray(boxes_xyxy[i : i + batch], dtype=np.float32)
                masks, b = self.predictor.inference_features(feats, src_shape, bboxes=chunk, multimask_output=False)
                if masks is None:
                    out.extend(SegResult(np.zeros(src_shape, bool), 0.0) for _ in chunk)
                    continue
                sc = b[:, 4].float().cpu().numpy()
                out.extend(SegResult(m.cpu().numpy().astype(bool), float(s)) for m, s in zip(masks, sc))
            ms = (time.perf_counter() - t0) * 1000
        return out, ms


WHOLE_OBJECT_MARGIN = 0.05


def pick_mask(scores: np.ndarray, areas: np.ndarray, margin: float = WHOLE_OBJECT_MARGIN) -> int:
    """Choose among SAM's multimask candidates for a single click.

    SAM's highest predicted-IoU mask is frequently a *part* (shirt, wheel),
    while annotators almost always want the whole object. Among candidates
    whose score is within ``margin`` of the best, prefer the largest one.
    (Evaluated against plain argmax in eval/eval_segmentation.py.)
    """
    ok = np.where(scores >= scores.max() - margin)[0]
    return int(ok[np.argmax(areas[ok])])


def result_to_polygons(res: SegResult, tolerance: float = 1.0, keep_ratio: float = 0.05):
    """Mask -> polygon rings; drops specks smaller than keep_ratio of the largest part."""
    rings = mask_to_polygons(res.mask, tolerance=tolerance)
    if not rings:
        return [], [0.0, 0.0, 0.0, 0.0], 0.0
    from ..geometry import polygon_area

    areas = [polygon_area(r) for r in rings]
    rings = [r for r, a in zip(rings, areas) if a >= keep_ratio * areas[0]]
    return rings, mask_bbox(res.mask), float(res.mask.sum())

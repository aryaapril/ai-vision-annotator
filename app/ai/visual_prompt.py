"""Visual-prompt detection ("find similar"): YOLOE prompted with example boxes.

Text prompts (YOLO-World) only help when a class can be named in words the text
encoder knows. Many real projects can't be described that way: a defect type on
a circuit board, a cell type in a micrograph, a form field in a document. Here
the user's own boxes are the prompt instead:

1. For every reference image, YOLOE's prompt encoder turns the example boxes of
   each class into one visual prompt embedding (VPE) per class.
2. The VPEs of a class from all reference images are averaged and re-normalised
   into a single class prototype. One example already works, and every image
   the user labels adds to the prototype, without any training.
3. The prototypes replace the detector's class embeddings, and a normal forward
   pass on the target image finds all objects that look like the examples.

Embeddings are cached per (image, boxes), so repeated calls on the same project
only encode the newly labelled images.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..geometry import xyxy_to_xywh


@dataclass
class Exemplars:
    """Example boxes of one reference image: [x1, y1, x2, y2] in image pixels -> class key."""

    image_key: str
    path: str
    boxes: list[list[float]] = field(default_factory=list)
    classes: list[int] = field(default_factory=list)


@dataclass
class VPDetection:
    class_key: int
    bbox: list[float]  # [x, y, w, h]
    score: float
    polygon: list[list[float]] = field(default_factory=list)  # one ring, original image pixels


class VisualPromptDetector:
    def __init__(self, weights: str, device: str, imgsz: int = 640, cache_size: int = 256):
        from ultralytics import YOLOE

        self.weights = weights
        self.name = Path(weights).name
        self.device = device
        self.imgsz = imgsz
        self.model = YOLOE(weights)
        self._lock = threading.Lock()
        self._cache: "OrderedDict[tuple, dict[int, object]]" = OrderedDict()
        self._cache_size = cache_size

    # ------------------------------------------------------------------ embeddings
    def _embed(self, ex: Exemplars) -> dict[int, object]:
        """VPE per class key for one reference image (cached)."""
        key = (ex.image_key, tuple(tuple(round(v, 1) for v in b) for b in ex.boxes), tuple(ex.classes))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

        local = {c: i for i, c in enumerate(dict.fromkeys(ex.classes))}  # class key -> 0..k-1
        pred = YOLOEVPSegPredictor(overrides=dict(
            task="segment", mode="predict", save=False, batch=1, device=self.device, imgsz=self.imgsz, verbose=False,
        ))
        pred.set_prompts({
            "bboxes": np.asarray(ex.boxes, dtype=np.float32),
            "cls": np.asarray([local[c] for c in ex.classes]),
        })
        pred.setup_model(model=self.model.model, verbose=False)
        vpe = pred.get_vpe(ex.path)  # (1, k, D), L2-normalised
        out = {c: vpe[0, i].detach().float().cpu() for c, i in local.items()}
        self._cache[key] = out
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return out

    @staticmethod
    def prototypes(per_image: list[dict[int, object]]):
        """Average each class's embeddings over the reference images (then re-normalise)."""
        import torch

        sums: dict[int, list] = {}
        for emb in per_image:
            for c, v in emb.items():
                sums.setdefault(c, []).append(v)
        keys = sorted(sums)
        protos = torch.stack([torch.nn.functional.normalize(torch.stack(sums[c]).mean(0), dim=-1) for c in keys])
        return keys, protos

    # ------------------------------------------------------------------ detection
    def predict(
        self, target: str, refs: list[Exemplars], conf: float = 0.1, iou: float = 0.6, with_masks: bool = False,
    ) -> tuple[list[VPDetection], float]:
        """Learn class prototypes from ``refs`` and detect them on ``target`` (one locked step)."""
        refs = [r for r in refs if r.boxes]
        if not refs:
            return [], 0.0
        with self._lock:
            t0 = time.perf_counter()
            keys = self.set_prototypes(refs)
            dets = self.detect(target, keys, conf=conf, iou=iou, with_masks=with_masks)
            return dets, (time.perf_counter() - t0) * 1000

    def set_prototypes(self, refs: list[Exemplars]) -> list[int]:
        """Replace the detector's class embeddings by the prototypes; returns the class keys
        in embedding order. Caller holds the lock (the evaluation calls it once per run)."""
        keys, protos = self.prototypes([self._embed(r) for r in refs if r.boxes])
        names = [f"object{i}" for i in range(len(keys))]
        self.model.set_classes(names, protos.unsqueeze(0).to(next(self.model.model.parameters()).device))
        return keys

    def detect(
        self, target, keys: list[int], conf: float = 0.1, iou: float = 0.6, with_masks: bool = False,
    ) -> list[VPDetection]:
        res = self.model.predict(
            target, conf=conf, iou=iou, imgsz=self.imgsz, device=self.device, verbose=False,
            max_det=300, agnostic_nms=True,  # one suggestion per object, even if two classes look alike
        )[0]
        out: list[VPDetection] = []
        if res.boxes is None or len(res.boxes) == 0:
            return out
        xyxy = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        polys = res.masks.xy if (with_masks and res.masks is not None) else [None] * len(xyxy)
        for b, s, c, p in zip(xyxy, scores, cls, polys):
            ring: list[list[float]] = []
            if p is not None and len(p) >= 3:
                import cv2

                approx = cv2.approxPolyDP(np.asarray(p, dtype=np.float32).reshape(-1, 1, 2), 1.0, True)
                ring = [[float(x), float(y)] for x, y in approx.reshape(-1, 2)] if len(approx) >= 3 else []
            out.append(VPDetection(class_key=keys[c], bbox=xyxy_to_xywh(b), score=float(s), polygon=ring))
        out.sort(key=lambda d: -d.score)
        return out

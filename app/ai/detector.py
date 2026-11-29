"""Object detectors: closed-set YOLO11 and open-vocabulary YOLO-World."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..geometry import xyxy_to_xywh


@dataclass
class Detection:
    label: str
    bbox: list[float]  # [x, y, w, h]
    score: float


def _parse(results, names: dict[int, str]) -> list[Detection]:
    out: list[Detection] = []
    for r in results:
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        for b, s, c in zip(xyxy, conf, cls):
            out.append(Detection(label=names[int(c)], bbox=xyxy_to_xywh(b), score=float(s)))
    out.sort(key=lambda d: -d.score)
    return out


class Detector:
    """Closed-set detector (COCO-pretrained YOLO11 or a project fine-tune)."""

    def __init__(self, weights: str, device: str):
        from ultralytics import YOLO

        self.weights = weights
        self.name = Path(weights).name
        self.device = device
        self.model = YOLO(weights)
        self.names: dict[int, str] = dict(self.model.names)
        self.quantize = 16 if device.startswith("cuda") else None  # FP16 on GPU
        self._lock = threading.Lock()
        # Warm-up so the first user request is not slow (CUDA context, cudnn autotune).
        self.predict(np.zeros((320, 320, 3), dtype=np.uint8), conf=0.5)

    def predict(
        self,
        image,
        conf: float = 0.25,
        iou: float = 0.6,
        labels: list[str] | None = None,
        imgsz: int = 640,
    ) -> tuple[list[Detection], float]:
        classes = None
        if labels is not None:
            inv = {v: k for k, v in self.names.items()}
            classes = [inv[l] for l in labels if l in inv]
            if not classes:
                return [], 0.0
        with self._lock:
            t0 = time.perf_counter()
            res = self.model.predict(
                image, conf=conf, iou=iou, classes=classes, imgsz=imgsz,
                device=self.device, quantize=self.quantize, verbose=False, max_det=300,
            )
            ms = (time.perf_counter() - t0) * 1000
        return _parse(res, self.names), ms


class OpenVocabDetector:
    """YOLO-World: detects arbitrary classes given as text prompts.

    Setting the vocabulary runs the CLIP text encoder, so the last vocabulary is
    cached and only recomputed when the requested class list changes.
    """

    def __init__(self, weights: str, device: str):
        from ultralytics import YOLOWorld

        self.weights = weights
        self.name = Path(weights).name
        self.device = device
        self.model = YOLOWorld(weights)
        self.quantize = 16 if device.startswith("cuda") else None
        self._vocab: tuple[str, ...] | None = None
        self._clip = None  # CLIP text encoder, loaded once (see _set_vocab)
        self._lock = threading.Lock()

    def _set_vocab(self, vocab: list[str]) -> None:
        """Equivalent to YOLOWorld.set_classes (WorldModel.get_text_pe, full precision), except that the
        CLIP text encoder is loaded once and kept here. Ultralytics' default reloads it from disk on every
        vocabulary change (reading the ~350 MB file to verify it), which ran out of memory on a 16 GB
        laptop when a class was added. It is kept outside the detector network on purpose (Ultralytics' own
        cache option stores it inside, where FP16 inference would convert it too), and it runs on the CPU
        in full precision: OpenAI's CLIP loader keeps FP16 weights on a GPU, so with the default the
        precision depended on which device the detector was on at that moment. Encoding a few class
        names takes milliseconds; the detector forward pass moves the embeddings to its own device."""
        import torch
        from ultralytics.nn.text_model import build_text_model

        world = self.model.model
        if self._clip is None:
            self._clip = build_text_model("clip:ViT-B/32", device=torch.device("cpu"))
        tokens = self._clip.tokenize(vocab)
        feats = [self._clip.encode_text(t).detach() for t in tokens.split(80)]
        feats = feats[0] if len(feats) == 1 else torch.cat(feats, dim=0)
        world.txt_feats = feats.reshape(-1, len(vocab), feats.shape[-1])
        world.model[-1].nc = len(vocab)
        world.names = list(vocab)
        self.model.predictor = None

    def predict(
        self, image, labels: list[str], conf: float = 0.05, iou: float = 0.6, imgsz: int = 640
    ) -> tuple[list[Detection], float]:
        if not labels:
            return [], 0.0
        vocab = tuple(labels)
        with self._lock:
            if vocab != self._vocab:
                self._set_vocab(list(vocab))
                self._vocab = vocab
            t0 = time.perf_counter()
            res = self.model.predict(
                image, conf=conf, iou=iou, imgsz=imgsz,
                device=self.device, quantize=self.quantize, verbose=False, max_det=300,
            )
            ms = (time.perf_counter() - t0) * 1000
        names = {i: n for i, n in enumerate(vocab)}
        return _parse(res, names), ms

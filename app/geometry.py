"""Geometry helpers shared by the API, the exporters and the evaluation scripts."""
from __future__ import annotations

from typing import Iterable, Sequence

import cv2
import numpy as np

Ring = list[list[float]]


def xyxy_to_xywh(b: Sequence[float]) -> list[float]:
    x1, y1, x2, y2 = (float(v) for v in b)
    return [x1, y1, x2 - x1, y2 - y1]


def xywh_to_xyxy(b: Sequence[float]) -> list[float]:
    x, y, w, h = (float(v) for v in b)
    return [x, y, x + w, y + h]


def clip_xywh(b: Sequence[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = xywh_to_xyxy(b)
    x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
    y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def box_iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = xywh_to_xyxy(a)
    bx1, by1, bx2, by2 = xywh_to_xyxy(b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between two sets of xywh boxes, shape (len(a), len(b))."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a1, a2 = a[:, None, :2], a[:, None, :2] + a[:, None, 2:]
    b1, b2 = b[None, :, :2], b[None, :, :2] + b[None, :, 2:]
    wh = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] * a[:, 3])[:, None]
    area_b = (b[:, 2] * b[:, 3])[None, :]
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def mask_to_polygons(mask: np.ndarray, tolerance: float = 1.0, min_area: float = 16.0) -> list[Ring]:
    """Binary mask -> list of outer contours as polygons (largest first).

    ``tolerance`` is the Douglas-Peucker epsilon in pixels; it trades vertex
    count for fidelity (the UI exposes it so users get editable polygons).
    """
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if m.sum() == 0:
        return []
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys: list[tuple[float, Ring]] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        if tolerance > 0:
            c = cv2.approxPolyDP(c, tolerance, True)
        if len(c) < 3:
            continue
        ring = [[float(p[0][0]), float(p[0][1])] for p in c]
        polys.append((area, ring))
    polys.sort(key=lambda t: -t[0])
    return [r for _, r in polys]


def polygons_to_mask(rings: Iterable[Ring], width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = [np.round(np.asarray(r, dtype=np.float64)).astype(np.int32) for r in rings if len(r) >= 3]
    if pts:
        cv2.fillPoly(mask, pts, 1)
    return mask


def polygons_bbox(rings: Sequence[Ring]) -> list[float]:
    pts = np.asarray([p for r in rings for p in r], dtype=np.float64)
    if len(pts) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def polygon_area(ring: Ring) -> float:
    """Shoelace formula."""
    if len(ring) < 3:
        return 0.0
    p = np.asarray(ring, dtype=np.float64)
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a) > 0
    b = np.asarray(b) > 0
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def mask_bbox(mask: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]

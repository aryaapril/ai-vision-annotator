"""Mapping between model label names and the user's project classes."""
from __future__ import annotations

import re

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]

# Common alternative names (Pascal VOC, everyday language) -> COCO name.
SYNONYMS = {
    "people": "person", "human": "person", "pedestrian": "person", "man": "person", "woman": "person",
    "bike": "bicycle", "motorbike": "motorcycle", "aeroplane": "airplane", "plane": "airplane",
    "sofa": "couch", "diningtable": "dining table", "table": "dining table",
    "pottedplant": "potted plant", "plant": "potted plant", "tvmonitor": "tv", "monitor": "tv",
    "television": "tv", "phone": "cell phone", "mobile phone": "cell phone", "smartphone": "cell phone",
    "fridge": "refrigerator", "ball": "sports ball", "doughnut": "donut", "lorry": "truck",
    "ship": "boat", "puppy": "dog", "kitten": "cat",
}


def norm(name: str) -> str:
    """Lowercase, collapse separators, naive singularisation."""
    n = re.sub(r"[\s_\-]+", " ", name.strip().lower())
    if len(n) > 3 and n.endswith("s") and not n.endswith(("ss", "us", "is")):
        n = n[:-1]
    return n


_COCO_NORM = {norm(c): c for c in COCO_CLASSES}


def to_coco(name: str) -> str | None:
    """Return the COCO class matching a user class name, if any."""
    n = norm(name)
    if n in _COCO_NORM:
        return _COCO_NORM[n]
    syn = SYNONYMS.get(n) or SYNONYMS.get(n.replace(" ", ""))
    return syn


def build_label_map(model_names: list[str], project_classes: dict[int, str]) -> dict[str, int]:
    """Map model label -> project class id via normalised names and synonyms."""
    by_norm = {}
    for cid, cname in project_classes.items():
        by_norm.setdefault(norm(cname), cid)
        coco = to_coco(cname)
        if coco:
            by_norm.setdefault(norm(coco), cid)
    out = {}
    for label in model_names:
        cid = by_norm.get(norm(label))
        if cid is None:
            coco = to_coco(label)
            cid = by_norm.get(norm(coco)) if coco else None
        if cid is not None:
            out[label] = cid
    return out

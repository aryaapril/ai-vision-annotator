"""Matching user-defined class names to a model's own vocabulary.

No label set is hard-coded here. A closed-set detector's vocabulary is read
from the loaded model at runtime (``model.names``); a project's labels come from
the user. A user class is routed to the closed-set detector only if its name
matches one of the detector's classes exactly (after normalising case,
separators and a plural "s"). Every other name goes to the open-vocabulary
detector, which understands arbitrary text. Fuzzy matching (e.g. by text
embedding similarity) was deliberately not used: it maps "van" to "car" or
"truck" and would then attach the wrong label to suggestions, while the
open-vocabulary detector handles "van" correctly.
"""
from __future__ import annotations

import re
from collections.abc import Iterable


def norm(name: str) -> str:
    """Lowercase, collapse separators, naive singularisation ("cars" -> "car")."""
    n = re.sub(r"[\s_\-]+", " ", name.strip().lower())
    if len(n) > 3 and n.endswith("s") and not n.endswith(("ss", "us", "is")):
        n = n[:-1]
    return n


def in_vocab(name: str, vocab: Iterable[str]) -> bool:
    """True if a user class name is one of the model's own class names."""
    return norm(name) in {norm(v) for v in vocab}


def build_label_map(model_names: list[str], project_classes: dict[int, str]) -> dict[str, int]:
    """Map model label -> project class id for names that match after normalisation."""
    by_norm: dict[str, int] = {}
    for cid, cname in project_classes.items():
        by_norm.setdefault(norm(cname), cid)
    return {label: by_norm[norm(label)] for label in model_names if norm(label) in by_norm}

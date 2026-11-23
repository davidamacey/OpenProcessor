"""The coarse category of a detection, by class name (never by a class index).

The core routes report vehicles and people apart from every other object. The detector's labels are
COCO's: a person, and the five vehicle classes the old per-category indexes held.
"""

from __future__ import annotations

from typing import Literal

from src.utils.class_names import normalize_class_name


Category = Literal['vehicle', 'person', 'other']

PERSON = 'person'
VEHICLES = frozenset({'car', 'motorcycle', 'bus', 'truck', 'boat'})


def category_of(class_name: str | None) -> Category:
    """``vehicle`` for the vehicle classes, ``person`` for a person, else ``other``."""
    name = normalize_class_name(class_name or '')
    if name == PERSON:
        return 'person'
    return 'vehicle' if name in VEHICLES else 'other'

"""A face a person drew: which detection it is, and the name given to a new person.

Pure. The drawn box and the engine's boxes are fractions of the displayed (oriented) frame, the one
the viewer shows and the engine's face branch answers in, so no turn is applied to the drawn box.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence

type Box = tuple[float, float, float, float]

DRAWN_FACE_CONFIDENCE = 0.05
"""The detector's score floor for the pass over the whole photo that looks for the drawn face (the
product's own floor would be the very reason the face was missed)."""

MIN_IOU = 0.3
"""The least overlap (intersection over union) at which a detection is the face that was drawn."""


DUPLICATE_IOU = 0.5
"""The overlap at which a drawn box is a face the photo already holds, not a new one."""


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two ``x1, y1, x2, y2`` boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inside = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inside
    return inside / union


def best_match(drawn: Sequence[float], found: Sequence[Sequence[float]]) -> int | None:
    """The index of the detection that overlaps ``drawn`` most, at least :data:`MIN_IOU`; the first of
    equal overlaps; ``None`` when none reaches it."""
    best: int | None = None
    best_iou = 0.0
    for i, box in enumerate(found):
        overlap = iou(drawn, box)
        if overlap >= MIN_IOU and overlap > best_iou:
            best, best_iou = i, overlap
    return best


def tidy_name(name: str) -> str:
    """A new person's name with its spaces collapsed.

    Raises:
        ValueError: nothing but spaces."""
    tidy = ' '.join(name.split())
    if not tidy:
        raise ValueError('a name has a letter in it')
    return tidy

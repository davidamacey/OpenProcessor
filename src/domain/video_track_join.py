"""Which tracked face of the video engine a face of a still is (chapter 14, ``INTERFACE.md`` D6).

The video engine tracks faces on the frames it decodes and sends each still with its tracked face boxes
(``TrackedBox``: the track number and the box in the displayed frame). The photo engine finds the faces of the
same still again, with their landmarks, quality and ArcFace vectors, and those are the faces stored. Each
photo face takes the track of the engine face box it overlaps most: a pure function of two sets of boxes, no
I/O. Only the engine's **face** boxes are candidates, never its person or other object boxes (a person box
holds a face and would overlap it at a low IoU anyway, and it is another track).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
from scipy.optimize import linear_sum_assignment


if TYPE_CHECKING:
    from collections.abc import Sequence

#: A photo face joins an engine face box only when their boxes overlap by at least this (intersection over union).
MIN_IOU: Final = 0.5

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class TrackedFace:
    """One face box of the video engine: its track (``0``: the box has no track) and its box
    ``(x1, y1, x2, y2)`` normalised to the displayed frame."""

    track_no: int
    box: Box


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes; ``0.0`` for boxes that do not overlap or have no area."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def join_faces(engine_faces: Sequence[TrackedFace], photo_faces: Sequence[Box]) -> list[int | None]:
    """The track number of each photo face, in order; ``None`` for a face no tracked engine face box overlaps
    by :data:`MIN_IOU`.

    The pairing is one to one and maximises the total overlap (``scipy.optimize.linear_sum_assignment``, the
    Hungarian method: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html),
    so two close faces never share a track and the best single pair does not starve the others. A pair under
    the bar costs nothing and is dropped after the assignment.
    """
    joined: list[int | None] = [None] * len(photo_faces)
    candidates = [face for face in engine_faces if face.track_no > 0]
    if not candidates or not photo_faces:
        return joined
    overlap = np.array([[iou(face, c.box) for c in candidates] for face in photo_faces])
    overlap[overlap < MIN_IOU] = 0.0
    rows, cols = linear_sum_assignment(-overlap)
    for row, col in zip(rows, cols, strict=True):
        if overlap[row, col] > 0.0:
            joined[row] = candidates[col].track_no
    return joined

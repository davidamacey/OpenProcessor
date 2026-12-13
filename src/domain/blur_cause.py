"""Why a photo is blurry, from its focus grid: the faces missed, the subject missed, or everything soft (plan 17 section 6). Pure.

The grid (:class:`src.domain.focus_grid.FocusGrid`) holds one byte per cell, the log-scaled Laplacian variance of the cell. The
rule compares the cells of the photo's main faces (or, with none to judge, its main detection) with the rest, against the
byte of the library's ``blur_max``. A sharp subject on a soft background is shallow depth of field, not a defect, and
gets no cause.

Every cause is served as words only: step QD0 (``docs/research/sharpness_thresholds.md``) found no photo of the
registered kind in WIDER FACE (no positive), so the rule could not be scored and no cause is a reason to reject a photo.
For the same reason :data:`SOFT_Q` is a starting value and was not fitted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median
from typing import TYPE_CHECKING, Final, Literal

from src.domain.focus_grid import FocusGrid, quantise


if TYPE_CHECKING:
    from collections.abc import Sequence

type Box = tuple[float, float, float, float]
"""A box as fractions of the photo: ``(x1, y1, x2, y2)``."""
type CauseCode = Literal['faces_soft', 'subject_soft', 'all_soft']

SOFT_Q: Final = 90
"""A region whose median cell byte is below this is soft: a cell variance of about 18 (``quantise``), a starting value
[P] that QD0 could not fit (it found no positive photo to score)."""
MIN_CELLS: Final = 2
"""A face covering fewer cells than this is not judged."""
BACKGROUND_SHARE: Final = 0.9
"""The share of the other cells that a background's score is read at (its 90th percentile)."""

FACES_SOFT_WORDS: Final = (
    'The faces are soft and the background is sharp: the focus missed the faces'
)
SUBJECT_SOFT_WORDS: Final = 'The subject is soft and the background is sharp'
ALL_SOFT_WORDS: Final = 'Soft everywhere: camera shake, motion or missed focus'
WORDS: Final[dict[CauseCode, str]] = {
    'faces_soft': FACES_SOFT_WORDS,
    'subject_soft': SUBJECT_SOFT_WORDS,
    'all_soft': ALL_SOFT_WORDS,
}


@dataclass(frozen=True)
class Cause:
    code: CauseCode
    sentence: str


def _centre_in(grid: FocusGrid, box: Box) -> set[int]:
    """The indexes of the cells whose centre lies inside ``box``."""
    x1, y1, x2, y2 = box
    return {
        r * grid.cols + c
        for r in range(grid.rows)
        for c in range(grid.cols)
        if x1 <= (c + 0.5) / grid.cols <= x2 and y1 <= (r + 0.5) / grid.rows <= y2
    }


def _percentile(values: Sequence[int], share: float) -> int:
    """The nearest-rank percentile of ``values`` (not empty)."""
    ordered = sorted(values)
    return ordered[max(math.ceil(share * len(ordered)) - 1, 0)]


def judged_boxes(
    grid: FocusGrid, faces: Sequence[Box], subject: Box | None
) -> tuple[CauseCode, list[Box]] | None:
    """The boxes the rule judges: the faces that cover :data:`MIN_CELLS` or more, else the subject's, with the code
    a cause of that region carries; ``None`` when neither covers enough cells."""
    wide = [box for box in faces if len(_centre_in(grid, box)) >= MIN_CELLS]
    if wide:
        return 'faces_soft', wide
    if subject is not None and len(_centre_in(grid, subject)) >= MIN_CELLS:
        return 'subject_soft', [subject]
    return None


def _region(
    grid: FocusGrid, faces: Sequence[Box], subject: Box | None
) -> tuple[CauseCode, set[int]] | None:
    """The cells the rule judges: those of :func:`judged_boxes`."""
    judged = judged_boxes(grid, faces, subject)
    if judged is None:
        return None
    code, boxes = judged
    return code, set().union(*(_centre_in(grid, box) for box in boxes))


def blur_cause(
    grid: FocusGrid, faces: Sequence[Box], subject: Box | None, blur_max: float
) -> Cause | None:
    """The cause of a photo's blur, or ``None`` when it has none to give.

    ``faces`` are the main faces of the photo and ``subject`` its main detection; ``blur_max`` is the library's
    limit of whole-photo sharpness (0: no limit, no cause).

    * ``faces_soft`` (``subject_soft`` for a photo with no face to judge): the median byte of the region is below
      :data:`SOFT_Q` and the 90th percentile of the other cells is at or above the byte of ``blur_max``.
    * ``all_soft``: the 90th percentile of every cell is below the byte of ``blur_max``, unless the judged region is
      itself at or above it (a sharp subject on a soft background has no cause).
    """
    if blur_max <= 0 or not grid.cells:
        return None
    limit = quantise(blur_max)
    values = list(grid.cells)
    region = _region(grid, faces, subject)
    region_score: float | None = None
    if region is not None:
        code, inside = region
        region_score = median(values[i] for i in inside)
        outside = [v for i, v in enumerate(values) if i not in inside]
        if outside and region_score < SOFT_Q and _percentile(outside, BACKGROUND_SHARE) >= limit:
            return Cause(code, WORDS[code])
    if _percentile(values, BACKGROUND_SHARE) < limit and (
        region_score is None or region_score < limit
    ):
        return Cause('all_soft', WORDS['all_soft'])
    return None

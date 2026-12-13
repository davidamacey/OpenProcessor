"""What a face's expression scores mean (plan 17, ``docs/design/v080_rust/17_culling_and_photo_quality_plan.md`` 3.1).

A face's ``eyes_closed`` score is the lower of the landmarker's two blink blendshapes, so it is high only when both eyes
are closed. Eyes count as closed at or above :data:`EYES_CLOSED_CUT`. The scores are stored, not the decision, so a
re-registered cut needs no model run, only the counts again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Sequence


EYES_CLOSED_CUT: Final = 0.3456573486328125
"""The closed-eyes cut: the highest threshold with precision at least 0.95 on all 2,386 faces of the CEW set, the
registered re-fit R5c (``docs/research/photo_quality_eval.md``)."""

SMILE_CUT: Final = 0.3236
"""The smile cut: the full-set cut of R5 on ``genki4k``, best accuracy (``docs/research/photo_quality_eval.md``); it is
checked again on the product path in Q3 and decides only the count of smiling faces, so a re-registered cut needs no
model run."""

MAIN_FACE_SHARE: Final = 0.5
"""A face counts for its photo when its side is at least this share of the photo's largest face: a stranger in the
background never makes a photo "eyes closed"."""


@dataclass(frozen=True)
class FaceTrait:
    """One face of a photo as the counts see it: its side in pixels and its two scores (``None``: not judged)."""

    side_px: float
    eyes_closed: float | None
    smile: float | None


@dataclass(frozen=True)
class PhotoCounts:
    """What ``photo_face_traits`` stores: the judged main faces of a photo, and how many of them look closed and smiling."""

    judged: int
    closed: int
    smiling: int


def judged(eyes_closed: float | None, smile: float | None) -> bool:
    """Whether a face has its scores: the engine answers both or neither (a face not judged has no score, never zero)."""
    return eyes_closed is not None and smile is not None


def is_closed(eyes_closed: float) -> bool:
    """Whether a blink score is at or above :data:`EYES_CLOSED_CUT`."""
    return eyes_closed >= EYES_CLOSED_CUT


def is_smiling(smile: float) -> bool:
    """Whether a smile score is at or above :data:`SMILE_CUT`."""
    return smile >= SMILE_CUT


def photo_counts(faces: Sequence[FaceTrait]) -> PhotoCounts:
    """The counts of a photo from all its faces: the judged faces whose side is at least :data:`MAIN_FACE_SHARE` of the
    largest face of the photo (judged or not). A photo with no face has counts of zero."""
    if not faces:
        return PhotoCounts(0, 0, 0)
    least = MAIN_FACE_SHARE * max(f.side_px for f in faces)
    main = [f for f in faces if f.side_px >= least and judged(f.eyes_closed, f.smile)]
    return PhotoCounts(
        len(main),
        sum(1 for f in main if f.eyes_closed is not None and is_closed(f.eyes_closed)),
        sum(1 for f in main if f.smile is not None and is_smiling(f.smile)),
    )

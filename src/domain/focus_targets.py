"""Where "zoom to the sharpest face or the subject" goes in a photo (plan 17 section 4). Pure.

A photo serves an ordered list of targets: its faces first, the sharpest at the front, then its main subject.
The faces are a parameter, not a read: a caller passes ``faces_shown=False`` while faces are off for the library
or the in-app action of faces (plan 15) is not ``show``, and no face is a target then. A face is a target only
when the detector measured it at :data:`MIN_FACE_PX` or more on its short side.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal


MIN_FACE_PX: Final = 32
"""A face smaller than this, in native pixels, is not a place worth a deep zoom."""
SHARPEST_FACE: Final = 'Sharpest face'
MAIN_SUBJECT: Final = 'Main subject'

type Box = tuple[float, float, float, float]
type Kind = Literal['face', 'subject']


@dataclass(frozen=True)
class FaceFacts:
    """One stored face, as the viewer's targets read it."""

    face_key: int
    box: Box
    sharpness: float | None
    side_px: int | None


@dataclass(frozen=True)
class SubjectFacts:
    """The detection with the largest area times confidence of the photo, named by the detector's class."""

    class_name: str | None
    box: Box


@dataclass(frozen=True)
class FocusPlace:
    kind: Kind
    box: Box
    label: str


def _clamped(box: Box) -> Box:
    x1, y1, x2, y2 = (min(1.0, max(0.0, v)) for v in box)
    return (x1, y1, x2, y2)


def _face_order(face: FaceFacts) -> tuple[bool, float, int, int]:
    """Measured faces first, the sharpest first; a tie goes to the larger face, then the earlier key."""
    return (
        face.sharpness is None,
        -(face.sharpness or 0.0),
        -(face.side_px or 0),
        face.face_key,
    )


def shown_faces(faces: list[FaceFacts]) -> list[FaceFacts]:
    """The faces that can be a target, the sharpest first: measured at :data:`MIN_FACE_PX` or more."""
    return sorted(
        (f for f in faces if f.side_px is not None and f.side_px >= MIN_FACE_PX), key=_face_order
    )


def focus_targets(
    faces: list[FaceFacts], subject: SubjectFacts | None, *, faces_shown: bool
) -> list[FocusPlace]:
    """The targets of one photo: its shown faces by sharpness, then its main subject; empty for neither."""
    targets: list[FocusPlace] = []
    if faces_shown:
        for place, face in enumerate(shown_faces(faces), start=1):
            label = SHARPEST_FACE if place == 1 and face.sharpness is not None else f'Face {place}'
            targets.append(FocusPlace('face', _clamped(face.box), label))
    if subject is not None:
        label = MAIN_SUBJECT if not subject.class_name else f'{MAIN_SUBJECT}: {subject.class_name}'
        targets.append(FocusPlace('subject', _clamped(subject.box), label))
    return targets

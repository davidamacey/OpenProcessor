"""The stored boxes of a list of photos, as the subjects the framing of a slideshow reads.

The statements are the repository's (:mod:`src.db.repos.memory_subject_reads`); this module turns
their rows into :class:`~src.domain.framing.PhotoSubject` values. A box named ``person`` is a person
box, a box named like one of the detector's animal classes is an animal box (class identity is the name,
never the index). No picture is opened.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Final

from src.db.repos.memory_subject_reads import subject_rows
from src.domain.framing import PhotoSubject


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.memory_timeline import Rect

PERSON_CLASS: Final = 'person'
ANIMAL_CLASSES: Final = frozenset(
    {'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe'}
)
"""The animal classes of the stock detectors' vocabulary (``labels.txt``), by name."""


def _rect(box: Sequence[float]) -> Rect:
    x0, y0, x1, y1 = box
    return (x0, y0, x1, y1)


def subjects_from_rows(
    sizes: Iterable[tuple[int, int, int]],
    faces: Iterable[tuple[int, Sequence[float]]],
    boxes: Iterable[tuple[int, Sequence[float], str | None]],
    captures: Iterable[tuple[int, float | None, str | None]] = (),
) -> dict[int, PhotoSubject]:
    """``photo key -> subject`` from the rows of the statements; a photo with no row of its
    own has no boxes of that kind (and no capture time or burst id)."""
    taken = {key: (when, burst) for key, when, burst in captures}
    face_of: dict[int, list[Rect]] = defaultdict(list)
    for key, bbox in faces:
        face_of[key].append(_rect(bbox))
    person_of: dict[int, list[Rect]] = defaultdict(list)
    animal_of: dict[int, list[Rect]] = defaultdict(list)
    object_of: dict[int, list[Rect]] = defaultdict(list)
    for key, bbox, name in boxes:
        if name == PERSON_CLASS:
            person_of[key].append(_rect(bbox))
        elif name in ANIMAL_CLASSES:
            animal_of[key].append(_rect(bbox))
        else:
            object_of[key].append(_rect(bbox))
    return {
        key: PhotoSubject(
            width=width,
            height=height,
            faces=tuple(face_of[key]),
            persons=tuple(person_of[key]),
            objects=tuple(object_of[key]),
            animals=tuple(animal_of[key]),
            taken_s=taken.get(key, (None, None))[0],
            burst_id=taken.get(key, (None, None))[1],
        )
        for key, width, height in sizes
    }


async def photo_subjects(
    session: AsyncSession,
    project_id: uuid.UUID,
    photo_keys: Sequence[int],
    *,
    with_capture: bool = False,
) -> Mapping[int, PhotoSubject]:
    """The subject of each photo among ``photo_keys`` that exists in the project; ``with_capture`` adds
    when it was taken and its burst id (a slideshow's shared frames read them; the prints do not)."""
    rows = await subject_rows(session, project_id, photo_keys, with_capture=with_capture)
    return subjects_from_rows(rows.sizes, rows.faces, rows.boxes, rows.captures)

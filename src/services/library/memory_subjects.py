"""The stored boxes of a list of photos, as the subjects the framing of a slideshow reads.

Three statements for the whole list, never one per photo: the photos' stored size (``pk_photos``), their
faces (``ix_faces_photo_key``) and their largest boxes (``ix_item_state_photo_rank``; at most
``BOXES_PER_PHOTO`` per photo, largest first, boxes a person excluded left out). The class name of
a box is the project's name for its class, else the detector's (class identity is the name, never the
index): a box named ``person`` is a person box. The photo's size is the oriented frame the boxes are
fractions of (``photos.width`` and ``photos.height``). No picture is opened.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.domain.framing import PhotoSubject


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.memory_timeline import Rect

PERSON_CLASS: Final = 'person'
BOXES_PER_PHOTO: Final = 8

SIZES_SQL = text(
    'SELECT photo_key, width, height FROM photos '
    'WHERE photo_key = ANY(:keys) AND project_id = :project'
)
FACES_SQL = text(
    'SELECT photo_key, bbox FROM faces '
    'WHERE photo_key = ANY(:keys) AND project_id = :project ORDER BY photo_key, face_key'
)
BOXES_SQL = text(
    'SELECT photo_key, bbox, class_name FROM ('
    'SELECT s.photo_key, s.bbox, COALESCE(pc.name, s.detector_class_name) AS class_name, '
    'row_number() OVER (PARTITION BY s.photo_key ORDER BY s.area DESC, s.item_key) AS n '
    'FROM item_state s LEFT JOIN project_classes pc '
    'ON pc.project_id = s.project_id AND pc.class_id = s.class_id '
    'WHERE s.photo_key = ANY(:keys) AND s.project_id = :project AND NOT s.excluded) ranked '
    'WHERE n <= :per_photo ORDER BY photo_key, n'
)


def _rect(box: Sequence[float]) -> Rect:
    x0, y0, x1, y1 = box
    return (x0, y0, x1, y1)


def subjects_from_rows(
    sizes: Iterable[tuple[int, int, int]],
    faces: Iterable[tuple[int, Sequence[float]]],
    boxes: Iterable[tuple[int, Sequence[float], str | None]],
) -> dict[int, PhotoSubject]:
    """``photo key -> subject`` from the rows of the three statements; a photo with no row of its
    own has no boxes of that kind."""
    face_of: dict[int, list[Rect]] = defaultdict(list)
    for key, bbox in faces:
        face_of[key].append(_rect(bbox))
    person_of: dict[int, list[Rect]] = defaultdict(list)
    object_of: dict[int, list[Rect]] = defaultdict(list)
    for key, bbox, name in boxes:
        (person_of if name == PERSON_CLASS else object_of)[key].append(_rect(bbox))
    return {
        key: PhotoSubject(
            width=width,
            height=height,
            faces=tuple(face_of[key]),
            persons=tuple(person_of[key]),
            objects=tuple(object_of[key]),
        )
        for key, width, height in sizes
    }


async def photo_subjects(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> Mapping[int, PhotoSubject]:
    """The subject of each photo among ``photo_keys`` that exists in the project."""
    if not photo_keys:
        return {}
    params: dict[str, Any] = {'keys': sorted(set(photo_keys)), 'project': project_id}
    sizes = await session.execute(SIZES_SQL, params)
    faces = await session.execute(FACES_SQL, params)
    boxes = await session.execute(BOXES_SQL, {**params, 'per_photo': BOXES_PER_PHOTO})
    return subjects_from_rows(
        [(r.photo_key, r.width, r.height) for r in sizes],
        [(r.photo_key, r.bbox) for r in faces],
        [(r.photo_key, r.bbox, r.class_name) for r in boxes],
    )

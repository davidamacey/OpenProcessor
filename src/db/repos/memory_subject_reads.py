"""The stored boxes of a list of photos, as the rows the framing of a slideshow reads.

Three statements for the whole list (a fourth for the memory's slideshow: when each was taken), never one per
photo: the photos' stored size (``pk_photos``), their
faces (``ix_faces_photo_key``) and their largest boxes (``ix_item_state_photo_rank``; at most
``BOXES_PER_PHOTO`` per photo, largest first, boxes a person excluded left out). The class name of a
box is the project's name for its class, else the detector's (class identity is the name, never the
index). The photo's size is the oriented frame the boxes are fractions of (``photos.width`` and
``photos.height``). Every function takes a session already inside ``project_tx``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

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


CAPTURE_SQL = text(
    'SELECT photo_key, EXTRACT(EPOCH FROM taken_utc)::float8 AS taken_s, burst_id FROM photo_capture '
    'WHERE photo_key = ANY(:keys) AND project_id = :project'
)


@dataclass(frozen=True)
class SubjectRows:
    """The rows of the three statements, as the pure ``subjects_from_rows`` takes them."""

    sizes: list[tuple[int, int, int]]
    faces: list[tuple[int, Sequence[float]]]
    boxes: list[tuple[int, Sequence[float], str | None]]
    captures: list[tuple[int, float | None, str | None]] = field(default_factory=list)
    """``(photo key, taken in UTC seconds, camera burst id)``; read only when asked for."""


async def subject_rows(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    *,
    with_capture: bool = False,
) -> SubjectRows:
    """The size, faces and largest boxes of each photo among ``photo_keys`` that exists in the project,
    and with ``with_capture`` when each was taken (the slideshow's burst trios)."""
    if not photo_keys:
        return SubjectRows([], [], [])
    params: dict[str, Any] = {'keys': sorted(set(photo_keys)), 'project': project}
    sizes = await session.execute(SIZES_SQL, params)
    faces = await session.execute(FACES_SQL, params)
    boxes = await session.execute(BOXES_SQL, {**params, 'per_photo': BOXES_PER_PHOTO})
    captures = await session.execute(CAPTURE_SQL, params) if with_capture else ()
    return SubjectRows(
        [(r.photo_key, r.width, r.height) for r in sizes],
        [(r.photo_key, r.bbox) for r in faces],
        [(r.photo_key, r.bbox, r.class_name) for r in boxes],
        [(r.photo_key, r.taken_s, r.burst_id) for r in captures],
    )

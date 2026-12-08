"""The reads that shape a core ``/ingest`` answer: what the photos of one request hold.

Every statement reads by set (``= ANY``) over the indexes of the table it names: ``uq_photos_image_id``
(project, image id) and the primary key of ``photos``; ``photo_key`` of ``item_state``, ``faces`` and
``text_lines`` (``fk_index``).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import text

from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

#: Characters of the whole-photo text the single answer reports.
FULL_TEXT_CHARS = 200

PHOTOS_BY_ID = text(
    "SELECT photo_key, image_id, source_identifier, client_metadata ->> 'image_path' AS client_path "
    'FROM photos WHERE project_id = :project AND image_id = ANY(:ids)'
)
# a neighbour that is in the trash is not offered as a candidate
PHOTOS_BY_KEY = text(
    "SELECT p.photo_key, p.image_id, p.source_identifier, p.client_metadata ->> 'image_path' AS client_path "
    'FROM photos p JOIN photo_state ps ON ps.photo_key = p.photo_key AND ps.trashed_at IS NULL '
    'WHERE p.project_id = :project AND p.photo_key = ANY(:keys)'
)
ITEM_CLASSES = text(
    'SELECT photo_key, detector_class_name AS class_name, count(*) AS n FROM item_state '
    'WHERE project_id = :project AND photo_key = ANY(:keys) GROUP BY photo_key, detector_class_name'
)
FACE_COUNTS = text(
    'SELECT photo_key, count(*) AS n FROM faces '
    'WHERE project_id = :project AND photo_key = ANY(:keys) GROUP BY photo_key'
)
WHOLE_PHOTO_TEXT = text(
    "SELECT photo_key, count(*) AS n, left(string_agg(text, ' ' ORDER BY seq), :chars) AS full_text "
    'FROM text_lines WHERE project_id = :project AND photo_key = ANY(:keys) AND item_key IS NULL '
    'GROUP BY photo_key'
)


@dataclass(frozen=True)
class PhotoName:
    """A stored photo's keys and the id the client gave it."""

    photo_key: int
    image_id: str
    source_identifier: str | None
    client_path: str | None = None
    """The ``image_path`` the client sent (``client_metadata``), if any."""

    @property
    def image_path(self) -> str:
        """What a client calls the photo's file: its path, else its own id, else the content id."""
        return self.client_path or self.source_identifier or self.image_id


async def photo_names_by_image_id(
    session: AsyncSession, project: uuid.UUID, image_ids: Sequence[uuid.UUID]
) -> dict[str, PhotoName]:
    """The photos among ``image_ids``, by wire id."""
    rows = await session.execute(PHOTOS_BY_ID, {'project': project, 'ids': list(image_ids)})
    return {
        to_wire(r.image_id): PhotoName(
            r.photo_key, to_wire(r.image_id), r.source_identifier, r.client_path
        )
        for r in rows
    }


async def photo_names_by_key(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, PhotoName]:
    """The photos among ``keys`` that are not in the trash, by ``photo_key``."""
    rows = await session.execute(PHOTOS_BY_KEY, {'project': project, 'keys': list(keys)})
    return {
        r.photo_key: PhotoName(r.photo_key, to_wire(r.image_id), r.source_identifier, r.client_path)
        for r in rows
    }


async def item_class_counts(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, dict[str | None, int]]:
    """Per photo, the stored items by the detector's own class name."""
    rows = await session.execute(ITEM_CLASSES, {'project': project, 'keys': list(keys)})
    found: dict[int, dict[str | None, int]] = {}
    for r in rows:
        found.setdefault(r.photo_key, {})[r.class_name] = r.n
    return found


async def face_counts(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, int]:
    """Per photo, the stored faces."""
    rows = await session.execute(FACE_COUNTS, {'project': project, 'keys': list(keys)})
    return {r.photo_key: r.n for r in rows}


async def whole_photo_text(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, tuple[int, str]]:
    """Per photo with whole-photo text, the line count and the first :data:`FULL_TEXT_CHARS`
    characters of its text in reading order."""
    rows = await session.execute(
        WHOLE_PHOTO_TEXT, {'project': project, 'keys': list(keys), 'chars': FULL_TEXT_CHARS}
    )
    return {r.photo_key: (r.n, r.full_text or '') for r in rows}

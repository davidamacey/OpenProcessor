"""How many of a library's photos plate reading would work on: the photos with a vehicle large enough.

One statement, run inside the caller's ``project_tx`` as the application role. It is a module constant so the
plan test (``tests/db/test_identity_text_library_search_plans.py``) reads the very text the code sends. The
statement walks the project's items through an index on ``project_id`` (``ix_item_state_project_key``, or the
partial ``ix_item_state_detector_class`` when the planner prices that lower: every item with a detected class is
in it) and reads each photo by its primary key (``pk_photos``), never by a scan of either table; the vehicle test
is the plate pass's own (``IDENTITY_TEXT_VEHICLE_MIN_PX``, the box's longer side in
native pixels), so the count is the photos the pass would search for plates.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.types import Text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

PHOTOS_WITH_VEHICLES_SQL = text(
    'SELECT count(DISTINCT s.photo_key)::int AS n FROM item_state s '
    'JOIN photos p ON p.photo_key = s.photo_key '
    "WHERE s.project_id = :project AND p.media_kind = 'photo' AND NOT s.excluded "
    'AND lower(s.detector_class_name) = ANY(:classes) '
    'AND greatest((s.bbox[3] - s.bbox[1]) * p.width, (s.bbox[4] - s.bbox[2]) * p.height) >= :floor'
).bindparams(bindparam('classes', type_=ARRAY(Text())))


async def photos_with_vehicles(
    session: AsyncSession, project: uuid.UUID, classes: Sequence[str], floor_px: float
) -> int:
    """The photos holding at least one vehicle item (lower-case ``classes``) whose longer side is at least
    ``floor_px`` native pixels."""
    row = (
        await session.execute(
            PHOTOS_WITH_VEHICLES_SQL,
            {'project': project, 'classes': list(classes), 'floor': floor_px},
        )
    ).one()
    return int(row.n)

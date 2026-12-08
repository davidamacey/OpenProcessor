"""The viewer's beacon: which photos the person opened (lane L-X).

``POST {L}/photos/viewed`` carries the photos a viewer showed. The ids are turned into keys once, the photos
the default view does not show (in the trash, hidden, archived, or left out by an exclusion rule at a level
that hides) are dropped, and one upsert records the rest. A ``GET`` of a photo writes nothing: a
read is never a view, only the beacon says so. The record never leaves the host.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

from src.db.queries.library_filter.visibility import visibility_clause
from src.db.repos import photo_exposure
from src.db.repos.library_memory_reads import eligible_among
from src.db.repos.photo_locks import lock_photos
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import project_tx
from src.domain.wire_ids import WireIdError
from src.services.library.exclusion_filters import view_filter
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


async def photos_viewed(session: AsyncSession, project: uuid.UUID, image_ids: Sequence[str]) -> int:
    """Record the photos among ``image_ids`` that the default view shows as opened now; how many.

    An id the library does not hold, and a photo the view does not show, is ignored.

    Raises:
        RequestRejectedError: 422 ``validation_failed`` for an id that is not a photo id.
    """
    now = dt.datetime.now(dt.UTC)
    async with project_tx(session, project):
        try:
            found = await photo_keys_by_image_id(session, project, image_ids)
        except WireIdError as exc:
            raise rejection(422, 'validation_failed', str(exc)) from exc
        if not found:
            return 0
        view = await view_filter(session, project)
        shown = await eligible_among(
            session,
            project,
            list(found.values()),
            [visibility_clause('default'), *view.where],
            view.params,
        )
        held = await lock_photos(session, shown)
        return await photo_exposure.mark_opened(session, project, held, now)

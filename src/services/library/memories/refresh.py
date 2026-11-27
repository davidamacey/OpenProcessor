"""A person's writes on a memory's lifecycle: "Finish now" (a draft becomes ready at once) and, beside it,
the refresh of a saved memory.

``memory_details.ready_at`` and ``stage`` are not claims: the generator writes them, and so does this
module for the person's one click, which beside ``seen_at`` is the only other write to that row. The
generator never clears ``ready_at``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING

from src.db.repos import library_memory_views as views, library_memory_writes as writes
from src.db.session import project_tx
from src.services.library.memories import detail


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_create import Memory


async def finish_now(session: AsyncSession, project: uuid.UUID, memory_id: str) -> Memory:
    """``POST {L}/memories/{memory_id}/ready``: the memory is ready now (a memory that already was keeps its
    ``ready_at``), and the memory is served.

    Raises:
        RequestRejectedError: 404 ``not_found`` for an unknown id or another library's.
    """
    try:
        wanted = uuid.UUID(memory_id)
    except ValueError as exc:
        raise detail.not_found(memory_id) from exc
    async with project_tx(session, project):
        row = await views.memory_row(session, project, wanted)
        if row is None:
            raise detail.not_found(memory_id)
        await writes.mark_ready(session, project, row.entity_key, dt.datetime.now(dt.UTC))
    return await detail.get_memory(session, project, memory_id)

"""The track a memory's slideshow would use when none is chosen (``GET {L}/memories/{id}/music/suggested``).

It reads the timeline as it is served now, so it needs :mod:`src.services.library.timelines`, which in
turn picks the default track through :mod:`src.services.library.music_tracks`; this module sits above
both.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from src.db.repos import library_memory_views as memory_views
from src.db.session import project_tx
from src.schemas.curation.library_create import MusicSuggested
from src.services.library import music_tracks, timelines


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


async def suggested(session: AsyncSession, project: uuid.UUID, memory_id: str) -> MusicSuggested:
    """``pick_for`` the memory's mood and the length of its timeline as it is served now. The answer is
    empty until the first starter track is analysed.

    Raises:
        RequestRejectedError: 404 for a memory the library does not hold.
    """
    served = await timelines.get_timeline(session, project, memory_id)
    length_s = max((s.start_s + s.duration_s for s in served.timeline.items), default=0.0)
    async with project_tx(session, project):
        memory = await memory_views.memory_row(session, project, uuid.UUID(memory_id))
    chosen = await music_tracks.pick_for(
        session, project, None if memory is None else memory.mood, length_s
    )
    return MusicSuggested(track=None if chosen is None else music_tracks.to_wire(chosen))

"""Curation router sub-module: a library's "create" phase (``{L}`` is ``/library`` of a project).

``GET`` and ``PUT {L}/memories/{memory_id}/timeline`` serve and store the slideshow timeline of a
memory. Thin adapters over :mod:`src.services.library.timelines`; every route needs a library project
(409 ``project_not_library``).
"""

from __future__ import annotations

from fastapi import Depends

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._api_error import revision_conflict_error
from src.routers.curation._common import router
from src.schemas.curation.library_create import MemoryTimeline, MemoryTimelineWrite
from src.services.library import timelines
from src.services.library.scope import require_library
from src.services.record.human import RevisionConflictError


TAG = 'Library memories'
LIBRARY = [Depends(require_library)]


@router.get(
    '/library/memories/{memory_id}/timeline',
    response_model=MemoryTimeline,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_memory_timeline(session: DbSessionDep, memory_id: str) -> MemoryTimeline:
    """The slideshow timeline of a memory with the `revision` to edit against: the person's saved
    edit, or (revision 0) one built from the memory's photos. A shot whose photo an exclusion rule
    now leaves out of created outputs, or that is in the trash or hidden, is not served."""
    return await timelines.get_timeline(session, current_project_id(), memory_id)


@router.put(
    '/library/memories/{memory_id}/timeline',
    response_model=MemoryTimeline,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def put_memory_timeline(memory_id: str, body: MemoryTimelineWrite) -> MemoryTimeline:
    """Save the person's timeline, as one operation `memory_timeline_edit` that undo takes back.
    409 `revision_conflict` when `expected_revision` is not the timeline's revision; 422 when a
    photo is not in the library, is in the trash or hidden, or is left out of created outputs by an
    exclusion rule."""
    try:
        return await timelines.put_timeline(current_project_id(), memory_id, body)
    except RevisionConflictError as exc:
        raise revision_conflict_error(memory_id, exc.actual) from exc

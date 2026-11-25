"""Curation router sub-module: a library's "create" phase (``{L}`` is ``/library`` of a project).

The memories (list, one memory, edit, take photos out, build) and the slideshow timeline of a memory.
Thin adapters over :mod:`src.services.library.memories` and :mod:`src.services.library.timelines`; every
route needs a library project (409 ``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._api_error import api_error, revision_conflict_error
from src.routers.curation._common import router
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_create import (
    Memories,
    MemoriesBuildRequest,
    MemoriesQuery,
    Memory,
    MemoryPatch,
    MemoryPhotosRemoveRequest,
    MemoryTimeline,
    MemoryTimelineWrite,
)
from src.services.curation.list_cursor import CursorError
from src.services.library import timelines
from src.services.library.memories import detail, edits, job
from src.services.library.scope import require_library
from src.services.record.human import RevisionConflictError


TAG = 'Library memories'
LIBRARY = [Depends(require_library)]


@router.get('/library/memories', response_model=Memories, tags=[TAG], dependencies=LIBRARY)
async def list_memories(session: DbSessionDep, q: Annotated[MemoriesQuery, Query()]) -> Memories:
    """The memories, newest period first; `state` and `kind` narrow the list. Each count and cover is of
    the photos the library's rules let a memory show now, and `total` counts only the memories that have
    at least one such photo. A memory in the page is marked seen: `is_new` is what it was before this
    call."""
    try:
        return await detail.list_memories(session, current_project_id(), q)
    except CursorError as exc:
        raise api_error(400, 'cursor_invalid', str(exc)) from exc


@router.post('/library/memories/build', response_model=JobRefWire, tags=[TAG], dependencies=LIBRARY)
async def build_memories(session: DbSessionDep, body: MemoriesBuildRequest) -> JobRefWire:
    """Queue the memories build for `kinds` (all kinds when left out). 409 `memories_disabled` while the
    library setting `memories_enabled` is off; 409 `job_busy` while a build runs."""
    job_id = await job.start_build(session, current_project_id(), body.kinds)
    return JobRefWire(kind=job.JOB_KIND, kind_label=job.JOB_LABEL, id=job_id, label=job.JOB_LABEL)


@router.get(
    '/library/memories/{memory_id}', response_model=Memory, tags=[TAG], dependencies=LIBRARY
)
async def get_memory(session: DbSessionDep, memory_id: str) -> Memory:
    """One memory with its chapters and photos (404 for an unknown one, or one with no photo the
    library's rules let it show)."""
    return await detail.get_memory(session, current_project_id(), memory_id)


@router.patch(
    '/library/memories/{memory_id}', response_model=Memory, tags=[TAG], dependencies=LIBRARY
)
async def patch_memory(memory_id: str, body: MemoryPatch) -> Memory:
    """Rename or describe a memory, save it or dismiss it (`state`), as one operation `memory_edit` that
    undo takes back. 409 `revision_conflict` when `expected_revision` is behind."""
    try:
        return await edits.patch_memory(current_project_id(), memory_id, body)
    except RevisionConflictError as exc:
        raise revision_conflict_error(memory_id, exc.actual) from exc


@router.post(
    '/library/memories/{memory_id}/photos/remove',
    response_model=Memory,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def remove_memory_photos(memory_id: str, body: MemoryPhotosRemoveRequest) -> Memory:
    """Take photos out of a memory, as one operation `memory_photos_remove` that undo takes back. A
    photo that is not in the memory is left alone; a rebuild never puts a removed photo back."""
    return await edits.remove_photos(current_project_id(), memory_id, body)


@router.get(
    '/library/memories/{memory_id}/timeline',
    response_model=MemoryTimeline,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_memory_timeline(session: DbSessionDep, memory_id: str) -> MemoryTimeline:
    """The slideshow timeline of a memory with the `revision` to edit against: the person's saved
    edit, or (revision 0) one built from the memory's photos. A shot whose photo a memory may not hold
    now (an exclusion rule, a utility photo, the trash, hidden, archived, not processed, too blurry, or
    under the top of a stack) is not served."""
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
    photo is not in the library or a memory may not hold it (the same rules as `GET`)."""
    try:
        return await timelines.put_timeline(current_project_id(), memory_id, body)
    except RevisionConflictError as exc:
        raise revision_conflict_error(memory_id, exc.actual) from exc

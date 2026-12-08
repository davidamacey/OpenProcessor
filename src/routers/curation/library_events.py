"""Curation router sub-module: the library's events and trips (``{L}`` is ``/library`` of a project).

Thin adapters over :mod:`src.services.library.event_lists` and the events job. Every route needs a
library project (``409 project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.db.queries.item_filter import FilterNotMovedError
from src.routers.curation._api_error import api_error, revision_conflict_error
from src.routers.curation._common import router
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_create import (
    Event,
    EventPhotosQuery,
    Events,
    EventsQuery,
    EventsRebuildRequest,
)
from src.schemas.curation.library_organise import TimelinePhotos
from src.schemas.curation.library_today import EventPatch
from src.services.curation.list_cursor import CursorError
from src.services.jobs.service import start_job
from src.services.library import event_lists
from src.services.library.scope import require_library
from src.services.record.human import RevisionConflictError


TAG = 'Library events'
LIBRARY = [Depends(require_library)]
JOB_KIND = 'library_events_build'
JOB_LABEL = 'Group photos into events and trips'


def _bad_request(exc: Exception) -> HTTPException:
    if isinstance(exc, CursorError):
        return api_error(400, 'cursor_invalid', str(exc))
    return HTTPException(status_code=400, detail=str(exc))


@router.get('/library/events', response_model=Events, tags=[TAG], dependencies=LIBRARY)
async def list_library_events(session: DbSessionDep, q: Annotated[EventsQuery, Query()]) -> Events:
    """The events and trips with a photo the filter keeps, newest first; `kind` narrows to one of
    them. Each count and cover is of the photos a person can see."""
    try:
        return await event_lists.list_events(session, current_project_id(), q)
    except (CursorError, ValueError, FilterNotMovedError) as exc:
        raise _bad_request(exc) from exc


@router.post('/library/events/rebuild', response_model=JobRefWire, tags=[TAG], dependencies=LIBRARY)
async def rebuild_library_events(session: DbSessionDep, body: EventsRebuildRequest) -> JobRefWire:
    """Queue the events job: `incremental` takes the photos not yet grouped, `full` groups the whole
    library again and keeps each event whose photos overlap by half. 409 `job_busy` while one runs."""
    started = await start_job(
        session,
        JOB_KIND,
        current_project_id(),
        params={'scope': body.scope},
        requested_by='api',
    )
    return JobRefWire(kind=JOB_KIND, kind_label=JOB_LABEL, id=str(started.job.id), label=JOB_LABEL)


@router.get('/library/events/{event_id}', response_model=Event, tags=[TAG], dependencies=LIBRARY)
async def get_library_event(session: DbSessionDep, event_id: str) -> Event:
    """One event or trip with a chapter for each day of its visible photos (404 for an unknown one
    or one with no visible photo)."""
    return await event_lists.get_event(session, current_project_id(), event_id)


@router.patch('/library/events/{event_id}', response_model=Event, tags=[TAG], dependencies=LIBRARY)
async def patch_library_event(session: DbSessionDep, event_id: str, body: EventPatch) -> Event:
    """Set, change or clear the note of an event or trip (`note: null` clears), as one operation
    `entity_note` that undo takes back. 409 `revision_conflict` when `expected_revision` is behind; 422
    for a note over 2,000 characters; 404 for an unknown event."""
    try:
        return await event_lists.patch_event(session, current_project_id(), event_id, body)
    except RevisionConflictError as exc:
        raise revision_conflict_error(event_id, exc.actual) from exc


@router.get(
    '/library/events/{event_id}/photos',
    response_model=TimelinePhotos,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def list_library_event_photos(
    session: DbSessionDep, event_id: str, q: Annotated[EventPhotosQuery, Query()]
) -> TimelinePhotos:
    """The visible photos of one event or trip, paged by the served cursor (404 for an unknown
    one). `bucket` is empty: it is one list."""
    try:
        return await event_lists.list_event_photos(
            session, current_project_id(), event_id, cursor=q.cursor, limit=q.limit
        )
    except CursorError as exc:
        raise _bad_request(exc) from exc

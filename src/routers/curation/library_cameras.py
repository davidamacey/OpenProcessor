"""Curation router sub-module: the clock of each camera body of a library (``{L}`` is ``/library`` of a project).

Thin adapters over :mod:`src.services.library.camera_clocks`. Every route needs a library project
(``409 project_not_library``).

- ``GET  {L}/cameras``                       ``Cameras``: the bodies the photos name, each with its clock
- ``PUT  {L}/cameras/{camera_id}/clock``     ``CameraClockEdit`` in, ``CameraClockResult`` out
- ``POST {L}/cameras/clock_from_pair``       ``ClockPairRequest`` in, ``ClockFromPair`` out: a read
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import Depends, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.domain.wire_ids import parse_dashed
from src.routers._read_only import READ_ONLY_POST
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.schemas.curation.library_cameras import (
    MAX_CAMERAS_PER_PAGE,
    CameraClockEdit,
    CameraClockResult,
    Cameras,
    ClockFromPair,
    ClockPairRequest,
)
from src.services.curation.list_cursor import CursorError
from src.services.library import camera_clocks
from src.services.library.scope import require_library


TAG = 'Library cameras'
LIBRARY = [Depends(require_library)]


@router.get('/library/cameras', response_model=Cameras, tags=[TAG], dependencies=LIBRARY)
async def list_library_cameras(
    session: DbSessionDep,
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=MAX_CAMERAS_PER_PAGE)] = 100,
) -> Cameras:
    """The camera bodies the library's photos name (by serial, else by make and model), each with its clock, a page
    at a time. A body is named by `camera_id`; only the last four characters of a serial are served. 400
    `cursor_invalid` for a cursor of another list."""
    try:
        return await camera_clocks.list_cameras(
            session, current_project_id(), cursor=cursor, limit=limit
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc


def _camera_id(text: str) -> uuid.UUID:
    found = parse_dashed(text)
    if found is None:
        raise api_error(404, 'not_found', f'no camera {text!r} in this library')
    return found


@router.put(
    '/library/cameras/{camera_id}/clock',
    response_model=CameraClockResult,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def put_library_camera_clock(
    session: DbSessionDep, camera_id: str, body: CameraClockEdit, _job_key: JobStartKey = None
) -> CameraClockResult:
    """Set the whole clock of a camera body: the seconds its photos' times are off, for all of them or for a range of
    their camera times. The files are never written; photos of the body imported later get the clock too, and a time
    a person set for one photo is never moved. A dry run counts the photos it reaches and writes nothing; otherwise
    one operation `camera_clock` (undoable) and a job that moves the photos, the events and the stacks are written.
    404 for a body no photo names; 422 for an offset out of bounds or ranges that overlap; 409 `revision_conflict`
    when the clock changed since it was read."""
    return await camera_clocks.put_clock(session, current_project_id(), _camera_id(camera_id), body)


@router.post(
    '/library/cameras/clock_from_pair',
    response_model=ClockFromPair,
    tags=[TAG],
    dependencies=LIBRARY,
    openapi_extra=READ_ONLY_POST,
)
async def post_library_clock_from_pair(
    session: DbSessionDep, body: ClockPairRequest
) -> ClockFromPair:
    """The offset that makes the second photo's camera agree with the first photo, taken at the same moment by the
    body whose clock is right. Nothing is written. 404 for a photo the library does not show; 422 for a photo with no
    capture time or no known camera, two photos of one body, or an offset out of bounds."""
    return await camera_clocks.clock_from_pair(session, current_project_id(), body)

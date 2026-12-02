"""Curation router sub-module: one library video, its file, its GPS track on its own timeline.

- ``GET {L}/videos/{image_id}``          the video's facts, the types the player tests and its track id
- ``GET {L}/videos/{image_id}/file``     the original, ``206`` for a ``Range`` request (RFC 9110 section 14)
- ``GET {L}/videos/{image_id}/track``    the GPS positions in seconds from the video's start
- ``GET {L}/tracks/{track_id}/videos``   the videos recorded along a track, by start time

``{L}`` is ``/library`` under the bound project; every route refuses a workspace project
(``require_library``). The listing of all videos is in ``library_tracks``.
"""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import Depends, Query, Request, Response

from src.config.media import MediaSettings
from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.db.session import async_session_factory, project_tx
from src.routers.curation._accel_send import send_stored_file
from src.routers.curation._common import router
from src.routers.curation._cursor_params import cursor_refused
from src.routers.curation._derived_send import source_missing
from src.routers.curation._library_ids import missing, wire_uuid
from src.schemas.curation.library_trash import MediaTrashRequest, MediaTrashResponse
from src.schemas.curation.library_video import (
    TrackVideos,
    TrackVideosQuery,
    VideoDetail,
    VideoTrack,
)
from src.services.curation.list_cursor import CursorError
from src.services.library import media_trash
from src.services.library.scope import require_library
from src.services.library.video.detail import read_video_detail
from src.services.library.video.files import CACHE_CONTROL, find_video_file
from src.services.library.video.track import read_track_videos, read_video_track


_LIBRARY = [Depends(require_library)]


@router.get(
    '/library/videos/{image_id}',
    response_model=VideoDetail,
    tags=['Library tracks'],
    dependencies=_LIBRARY,
)
async def get_video_route(image_id: str, session: DbSessionDep) -> VideoDetail:
    """One video: its size as displayed, codec words, the types the player tests, and the track the map
    uses. 404 for an id this library does not hold."""
    project = current_project_id()
    async with project_tx(session, project):
        found = await read_video_detail(
            session,
            project,
            wire_uuid('video', image_id),
            transcode_on=MediaSettings.from_env().transcode == 'nvenc',
        )
    if found is None:
        raise missing('video', image_id)
    return found


@router.get(
    '/library/videos/{image_id}/file',
    response_class=Response,
    tags=['Library tracks'],
    dependencies=_LIBRARY,
)
async def get_video_file_route(image_id: str, request: Request) -> Response:
    """The original file as stored, with byte ranges: a request with a `Range` header answers `206` with
    that part (`416` past the end; more than one range is answered for the first), so a player can seek
    without downloading the whole file. No database session is open while the file streams. Behind
    Cropwright's nginx the answer is empty with an `X-Accel-Redirect` and nginx sends the bytes and the
    ranges itself. 404 for an id this library does not hold, the typed `source_missing` 404 when the file
    is gone."""
    project = current_project_id()
    wanted = wire_uuid('video', image_id)
    async with async_session_factory()() as session, project_tx(session, project):
        found = await find_video_file(session, project, wanted)
    if found is None:
        raise missing('video', image_id)
    if found.path is None:  # an object of a bucket store: ``present`` already says it is there
        if not found.present:
            raise source_missing(found.key)
    elif not found.present or not await asyncio.to_thread(found.path.is_file):
        raise source_missing(str(found.path))
    return send_stored_file(
        request,
        found.key,
        found.path,
        media_type=found.media_type,
        filename=found.file_name,
        headers={'Cache-Control': CACHE_CONTROL},
    )


@router.get(
    '/library/videos/{image_id}/track',
    response_model=VideoTrack,
    tags=['Library tracks'],
    dependencies=_LIBRARY,
)
async def get_video_track_route(image_id: str, session: DbSessionDep) -> VideoTrack:
    """Where the video was, on the video's own timeline: the positions in seconds from its start, split
    where the recording has holes and thinned to a bound, with the served sentences for a missing route.
    The track is the video's own, else the GPX track that covers its time the most."""
    project = current_project_id()
    async with project_tx(session, project):
        found = await read_video_track(session, project, wire_uuid('video', image_id))
    if found is None:
        raise missing('video', image_id)
    return found


@router.get(
    '/library/tracks/{track_id}/videos',
    response_model=TrackVideos,
    tags=['Library tracks'],
    dependencies=_LIBRARY,
)
async def get_track_videos_route(
    track_id: str, session: DbSessionDep, query: Annotated[TrackVideosQuery, Query()]
) -> TrackVideos:
    """The videos that ran over a track's time, by start time, each with its offset from the track's
    start. A video that started more than a day before the track is not listed."""
    project = current_project_id()
    wanted = wire_uuid('track', track_id)
    try:
        async with project_tx(session, project):
            found = await read_track_videos(session, project, wanted, query)
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    if found is None:
        raise missing('track', track_id)
    return found


async def _move_videos(
    session: DbSessionDep, request: MediaTrashRequest, *, trash: bool
) -> MediaTrashResponse:
    return await media_trash.move_media(
        session, current_project_id(), 'video', request.ids, trash=trash, dry_run=request.dry_run
    )


@router.post(
    '/library/videos/trash',
    response_model=MediaTrashResponse,
    tags=['Library videos'],
    dependencies=_LIBRARY,
)
async def trash_videos_route(
    session: DbSessionDep, request: MediaTrashRequest
) -> MediaTrashResponse:
    """Move videos to the trash (30 days), as one operation. An unknown id is skipped; a dry run counts."""
    return await _move_videos(session, request, trash=True)


@router.post(
    '/library/videos/restore',
    response_model=MediaTrashResponse,
    tags=['Library videos'],
    dependencies=_LIBRARY,
)
async def restore_videos_route(
    session: DbSessionDep, request: MediaTrashRequest
) -> MediaTrashResponse:
    """Move videos out of the trash, as one operation."""
    return await _move_videos(session, request, trash=False)

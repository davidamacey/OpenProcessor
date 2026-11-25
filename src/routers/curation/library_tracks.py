"""Curation router sub-module: a library's GPS tracks and videos.

``GET /library/tracks`` and ``GET /library/tracks/{track_id}`` serve the tracks found in video files and
GPX files (a page of cards; one track with its line, a page of points and the photos along it);
``POST /library/tracks/gpx`` stores uploaded GPX files as tracks; ``GET /library/videos`` lists the
videos the source scan found. Every route is for a library project (409 ``project_not_library``).
"""

from typing import Annotated

from fastapi import Depends, File, Query, UploadFile

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.upload_limits import GPX_MAX_BYTES, GPX_MAX_MB, UploadTooLargeError
from src.domain.gps_track import GpxRefusedError
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.routers.curation._cursor_params import cursor_refused
from src.routers.curation._library_ids import missing, wire_uuid
from src.schemas.curation.library_metadata import Track, TrackQuery, Tracks, TracksQuery, Videos
from src.schemas.curation.library_organise import PageQuery
from src.schemas.curation.library_trash import MediaTrashRequest, MediaTrashResponse
from src.services.curation.list_cursor import CursorError
from src.services.curation.location_policy_store import get_location_policy
from src.services.library import media_trash
from src.services.library.metadata import tracks as service
from src.services.library.scope import require_library


_LIBRARY = [Depends(require_library)]


@router.get(
    '/library/tracks', response_model=Tracks, tags=['Library tracks'], dependencies=_LIBRARY
)
async def list_tracks_route(
    session: DbSessionDep, query: Annotated[TracksQuery, Query()]
) -> Tracks:
    """The tracks of the library in a time range, newest first, as cards."""
    try:
        return await service.list_tracks(session, current_project_id(), query)
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    except ValueError as exc:
        raise api_error(
            422, 'invalid_request', f'from and to are UTC dates or date-times: {exc}'
        ) from exc


@router.get(
    '/library/tracks/{track_id}',
    response_model=Track,
    tags=['Library tracks'],
    dependencies=_LIBRARY,
)
async def get_track_route(
    track_id: str, session: DbSessionDep, query: Annotated[TrackQuery, Query()]
) -> Track:
    """One track: its card, its line, a page of points and the photos taken along it."""
    wanted = wire_uuid('track', track_id)
    try:
        found = await service.track_detail(session, current_project_id(), wanted, query)
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    if found is None:
        raise missing('track', track_id)
    return found


@router.post(
    '/library/tracks/gpx', response_model=Tracks, tags=['Library tracks'], dependencies=_LIBRARY
)
async def upload_gpx_route(
    session: DbSessionDep,
    files: Annotated[
        list[UploadFile],
        File(
            description=f'GPX files, each at most {GPX_MAX_BYTES} bytes; at most {service.GPX_UPLOAD_MAX_FILES} files.'
        ),
    ],
) -> Tracks:
    """Store the segments of uploaded GPX files as tracks, under the project's location policy. The
    files themselves are not kept."""
    if len(files) > service.GPX_UPLOAD_MAX_FILES:
        raise api_error(
            422, 'invalid_request', f'at most {service.GPX_UPLOAD_MAX_FILES} files a request'
        )
    received = [(f.filename or 'upload.gpx', await f.read(GPX_MAX_BYTES + 1)) for f in files]
    if any(len(data) > GPX_MAX_BYTES for _, data in received):
        raise UploadTooLargeError(cap_mb=GPX_MAX_MB)
    try:
        return await service.upload_gpx(
            session, current_project_id(), received, await get_location_policy()
        )
    except GpxRefusedError as exc:
        raise api_error(422, 'invalid_request', str(exc)) from exc


@router.get(
    '/library/videos', response_model=Videos, tags=['Library tracks'], dependencies=_LIBRARY
)
async def list_videos_route(session: DbSessionDep, query: Annotated[PageQuery, Query()]) -> Videos:
    """The videos the source scan found, newest scan first."""
    try:
        return await service.list_videos(session, current_project_id(), query)
    except CursorError as exc:
        raise cursor_refused(exc) from exc


async def _move_tracks(
    session: DbSessionDep, request: MediaTrashRequest, *, trash: bool
) -> MediaTrashResponse:
    try:
        return await media_trash.move_media(
            session,
            current_project_id(),
            'track',
            request.ids,
            trash=trash,
            dry_run=request.dry_run,
        )
    except media_trash.EmbeddedTrackError as exc:
        raise api_error(
            422, 'embedded_track', 'A track read from a video goes to the trash with its video.'
        ) from exc


@router.post(
    '/library/tracks/trash',
    response_model=MediaTrashResponse,
    tags=['Library tracks'],
    dependencies=_LIBRARY,
)
async def trash_tracks_route(
    session: DbSessionDep, request: MediaTrashRequest
) -> MediaTrashResponse:
    """Move tracks to the trash (30 days), as one operation. An unknown id is skipped; a dry run counts."""
    return await _move_tracks(session, request, trash=True)


@router.post(
    '/library/tracks/restore',
    response_model=MediaTrashResponse,
    tags=['Library tracks'],
    dependencies=_LIBRARY,
)
async def restore_tracks_route(
    session: DbSessionDep, request: MediaTrashRequest
) -> MediaTrashResponse:
    """Move tracks out of the trash, as one operation."""
    return await _move_tracks(session, request, trash=False)

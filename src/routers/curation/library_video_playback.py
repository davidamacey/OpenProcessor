"""Curation router sub-module: how a library video is played, and its prepared files.

- ``GET  {L}/videos/{image_id}/playback``          the plan for what the browser can play; writes nothing
- ``POST {L}/videos/{image_id}/playback``          start or join the preparation of one mode
- ``GET  {L}/videos/{image_id}/remux``             the remuxed MP4, ``206`` for a ``Range`` request
- ``GET  {L}/videos/{image_id}/preview``           the silent hover-preview MP4, ``206`` for a ``Range`` request
- ``GET  {L}/videos/{image_id}/hls/index.m3u8``    the HLS playlist (RFC 8216), a VOD list of every segment
- ``GET  {L}/videos/{image_id}/hls/{name}``        ``init.mp4`` or one ``seg_NNNNN.m4s``
- ``GET  {L}/videos/{image_id}/redaction``         the faces and plates the player blurs or covers while it plays

``{L}`` is ``/library`` under the bound project; every route refuses a workspace project
(``require_library``). The decision is ``src/domain/video_playback.py``; the files are sent after the
database session is closed. Behind Cropwright's nginx a file answer is empty with an ``X-Accel-Redirect``
(``_accel_send``) and nginx sends the bytes; otherwise the Rust front streams them. With the store on a
bucket the answer is empty with ``x-op-store-key`` and the front sends the object and one byte range.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Annotated, Final

from fastapi import Depends, HTTPException, Query, Request, Response

from src.config.media import transcode_on
from src.config.project_context import current_project_id
from src.db.session import async_session_factory, project_tx
from src.domain.video_codec import HLS_MIME
from src.routers.curation._accel_send import accel_supported, send_stored_file
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.routers.curation._library_ids import missing, wire_uuid
from src.routers.curation._server_settings_dep import ServerSettingsDep
from src.schemas.curation.library_video import PlaybackPlan, PlaybackQuery, PlaybackRequest
from src.schemas.curation.privacy_display import VideoRedaction, VideoRedactionQuery
from src.services.library.scope import require_library
from src.services.library.video import playback, prepared_files
from src.services.library.video.files import CACHE_CONTROL
from src.services.library.video.playback import REMUX_MIME, RETRY_AFTER_S
from src.services.library.video.transcode import INDEX_NAME
from src.services.privacy.video_redaction import read_redaction_of_video


if TYPE_CHECKING:
    import uuid
    from enum import Enum

_LIBRARY = [Depends(require_library)]
_TAGS: Final[list[str | Enum]] = ['Library tracks']
_SEGMENT_MIME: Final = 'video/mp4'


@router.get(
    '/library/videos/{image_id}/playback',
    response_model=PlaybackPlan,
    tags=_TAGS,
    dependencies=_LIBRARY,
)
async def get_playback_route(
    image_id: str, query: Annotated[PlaybackQuery, Query()], server: ServerSettingsDep
) -> PlaybackPlan:
    """How to play this video for what the browser said it can play: the original as it is, a remux,
    or an HLS version made on the server's graphics card, with the state of that version and a served
    sentence. Writes nothing. 404 for an id this library does not hold."""
    found = await playback.plan(
        async_session_factory(),
        current_project_id(),
        wire_uuid('video', image_id),
        query,
        transcode_on=transcode_on(server.videos),
    )
    if found is None:
        raise missing('video', image_id)
    return found


@router.post(
    '/library/videos/{image_id}/playback',
    response_model=PlaybackPlan,
    tags=_TAGS,
    dependencies=_LIBRARY,
)
async def post_playback_route(
    image_id: str, body: PlaybackRequest, server: ServerSettingsDep
) -> PlaybackPlan:
    """Start the preparation of `remux` or `transcode`, or join the one that is running (a repeat
    starts nothing new), and record that the video is being played so the cache keeps it. A mode the
    rules refuse answers the `none` plan and starts nothing. 404 for an id this library does not hold."""
    found = await playback.prepare(
        async_session_factory(),
        current_project_id(),
        wire_uuid('video', image_id),
        body,
        transcode_on=transcode_on(server.videos),
    )
    if found is None:
        raise missing('video', image_id)
    return found


def _not_ready(status: int, message: str, **headers: str) -> HTTPException:
    """The ``playable_not_ready`` answer through the normal error path; ``headers`` ride on it."""
    refusal = api_error(status, 'playable_not_ready', message)
    refusal.headers = headers or None
    return refusal


async def _prepared_response(
    request: Request,
    found: prepared_files.PreparedFile | None,
    image_id: str,
    media_type: str,
    name: str = '',
) -> Response:
    """Send a prepared file, or the 503 a client retries, or the 404 it does not."""
    if found is None:
        raise missing('video', image_id)
    if found.key is None:
        if found.retry:
            raise _not_ready(
                503, 'this part is not ready yet', **{'Retry-After': str(RETRY_AFTER_S)}
            )
        raise _not_ready(404, 'this prepared version is not ready')
    playlist = name == INDEX_NAME
    if playlist and found.path is not None and not accel_supported(request):
        # replaced in place when the job ends: one read, so size and bytes agree
        content = await asyncio.to_thread(found.path.read_bytes)
        return Response(content, media_type=media_type, headers={'Cache-Control': 'no-cache'})
    # nginx opens the playlist once, and the job replaces it by rename, so its size and bytes agree too
    return send_stored_file(
        request,
        found.key,
        found.path,
        media_type=media_type,
        headers={'Cache-Control': 'no-cache' if playlist else CACHE_CONTROL},
    )


@router.get(
    '/library/videos/{image_id}/remux',
    response_class=Response,
    tags=_TAGS,
    dependencies=_LIBRARY,
)
async def get_video_remux_route(image_id: str, request: Request) -> Response:
    """The remuxed MP4 (the video stream copied into a file a browser opens), with byte ranges as the
    original's file route. 404 until the version is ready."""
    wanted = wire_uuid('video', image_id)
    found = await prepared_files.remux_answer(async_session_factory(), current_project_id(), wanted)
    return await _prepared_response(request, found, image_id, REMUX_MIME)


@router.get(
    '/library/videos/{image_id}/preview',
    response_class=Response,
    tags=_TAGS,
    dependencies=_LIBRARY,
)
async def get_video_preview_route(image_id: str, request: Request) -> Response:
    """The short silent clip a grid tile plays on hover, with byte ranges as the remux route. 404 until the
    preview is ready (tiles carry `preview_url` only then)."""
    wanted = wire_uuid('video', image_id)
    found = await prepared_files.preview_answer(
        async_session_factory(), current_project_id(), wanted
    )
    return await _prepared_response(request, found, image_id, REMUX_MIME)


@router.get(
    '/library/videos/{image_id}/hls/index.m3u8',
    response_class=Response,
    tags=_TAGS,
    dependencies=_LIBRARY,
)
async def get_video_hls_playlist_route(image_id: str, request: Request) -> Response:
    """The HLS playlist: every segment listed from the first second, `#EXT-X-ENDLIST` at the end, so a
    player plays it from 0 with the true duration. 404 until the job has written it."""
    return await _hls(request, image_id, INDEX_NAME)


@router.get(
    '/library/videos/{image_id}/hls/{name}',
    response_class=Response,
    tags=_TAGS,
    dependencies=_LIBRARY,
)
async def get_video_hls_file_route(image_id: str, name: str, request: Request) -> Response:
    """`init.mp4` or one `seg_NNNNN.m4s`. A part the job has not written yet answers 503 with
    `Retry-After` while the job is alive (a player retries a 5xx) and 404 once it is not; any other
    name is 404."""
    return await _hls(request, image_id, name)


async def _hls(request: Request, image_id: str, name: str) -> Response:
    wanted: uuid.UUID = wire_uuid('video', image_id)
    found = await prepared_files.hls_answer(
        async_session_factory(), current_project_id(), wanted, name
    )
    mime = HLS_MIME if name == INDEX_NAME else _SEGMENT_MIME
    return await _prepared_response(request, found, image_id, mime, name)


@router.get(
    '/library/videos/{image_id}/redaction',
    response_model=VideoRedaction,
    tags=_TAGS,
    dependencies=_LIBRARY,
)
async def get_video_redaction_route(
    image_id: str, query: Annotated[VideoRedactionQuery, Query()]
) -> VideoRedaction:
    """The spans the player draws over the video while it plays: for each face or plate whose in-app display
    action is `blur` or `hide`, a box and a style over a stretch of time. Empty under `show`. `pending` is true
    while the analysis that finds the boxes has not settled: the player shows the poster and does not start. A
    long video is answered in pages; `next_from_s` is the `from_s` of the next one. 404 for an id this library
    does not hold."""
    project = current_project_id()
    wanted = wire_uuid('video', image_id)
    async with async_session_factory()() as session, project_tx(session, project):
        found = await read_redaction_of_video(session, project, wanted, from_s=query.from_s)
    if found is None:
        raise missing('video', image_id)
    return found

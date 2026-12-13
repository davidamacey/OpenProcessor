"""What a share answers with a video: the response helpers the nine video routes call (plan 15 section 4.12).

A video of a share passes the share rule first (``videos.shared_video``: a video outside the share or not shared now
is the one 404 before any byte). What is then sent is chosen by :func:`src.services.sharing.videos.share_file`: the
burned copy while a redaction applies, the original only where the share's own rules let it go, else the share copy.
A copy that is not ready answers 409 ``redaction_pending`` with ``Retry-After`` and the served sentence, one that
could not be made 409 ``redaction_failed``; no path sends the original or an unburned file in their place.

The file route is what a player reads, one byte range at a time: it checks only that the file its URL names is still
the one the share may send (:func:`src.services.sharing.videos.is_current`), then names the file to the front
(``store_response``) or streams the original (``send_stored_file``). Share video is ``private, max-age=600`` and
carries the headers that stop a browser from running a user's file, as a share picture does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from fastapi import HTTPException, Query, Request, Response

from src.config.project_context import current_project_key
from src.core.store_response import content_disposition, store_response
from src.db.session import async_session_factory, project_tx
from src.domain.outbound_keys import video_key
from src.domain.redaction import PENDING_RENDER
from src.domain.video_copy_words import PENDING_WORDS, RETRY_AFTER_S, failed_words
from src.domain.wire_ids import to_uuid
from src.routers.curation._accel_send import send_stored_file
from src.routers.curation.sharing._pictures import PICTURE_HEADERS
from src.schemas.curation.config_common import error_body
from src.services.curation.derived_files import derived_stored_file
from src.services.library.video.files import find_video_file
from src.services.privacy import outbound
from src.services.sharing import videos
from src.services.sharing.refusals import not_found


if TYPE_CHECKING:
    import uuid

    from src.schemas.curation.shared_video import SharedVideoPlayback
    from src.services.sharing.guard import ShareScope

CopyQ = Annotated[
    str,
    Query(
        min_length=1,
        max_length=36,
        description='The file a playback answer named: a burned copy by its id, or `original`.',
    ),
]


def _pending() -> HTTPException:
    return HTTPException(
        status_code=409,
        detail=error_body('redaction_pending', PENDING_WORDS[PENDING_RENDER]),
        headers={'Retry-After': str(RETRY_AFTER_S)},
    )


def _refusal(sent: outbound.Pending | outbound.Failed) -> HTTPException:
    """The 409 of a video whose file cannot be sent now: no video, only the sentence and when to ask."""
    if isinstance(sent, outbound.Pending):
        return HTTPException(
            status_code=409,
            detail=error_body('redaction_pending', PENDING_WORDS[sent.reason]),
            headers={'Retry-After': str(RETRY_AFTER_S)},
        )
    return HTTPException(
        status_code=409,
        detail=error_body('redaction_failed', failed_words(sent.reason)),
        headers={'Retry-After': str(outbound.RETRY_AFTER_S)},
    )


async def send_playback(scope: ShareScope, image_id: str, *, base: str) -> SharedVideoPlayback:
    """How a viewer plays the video: its file, or that the file is being prepared, or why it could not be."""
    return await videos.playback(scope, image_id, base=base)


async def _original(
    request: Request, scope: ShareScope, video: videos.SharedVideo, name: str | None
) -> Response:
    """The video's own file, with byte ranges (``name`` makes it a download under that name)."""
    async with async_session_factory()() as session, project_tx(session, scope.project_id):
        found = await find_video_file(session, scope.project_id, to_uuid(video.photo.image_id))
    if found is None or not found.present:
        raise not_found('source_unavailable')
    headers = dict(PICTURE_HEADERS)
    if name is not None:
        headers['Content-Disposition'] = content_disposition(name)
    return send_stored_file(
        request, found.key, found.path, media_type=found.media_type, headers=headers
    )


def _copy(video: videos.SharedVideo, copy_id: uuid.UUID, name: str | None) -> Response:
    headers = dict(PICTURE_HEADERS)
    if name is not None:
        headers['Content-Disposition'] = content_disposition(name)
    key = video_key(current_project_key(), video.photo.image_id, copy_id)
    return store_response(derived_stored_file(key, headers, videos.COPY_MIME))


async def send_file(request: Request, scope: ShareScope, image_id: str, copy: str) -> Response:
    """The file a playback answer named, for the byte ranges a player asks: 409 ``redaction_pending`` unless the
    copy ``copy`` (an id, or ``original``) may still be sent now.

    Raises:
        RequestRejectedError: the video is not in the share, or ``copy`` is neither ``original`` nor an id (the one 404).
        HTTPException: 409 ``redaction_pending``.
    """
    video = await videos.shared_video(scope, image_id)
    if not await videos.is_current(scope, video, copy, 'share'):
        raise _pending()
    if copy == videos.ORIGINAL:
        return await _original(request, scope, video, None)
    return _copy(video, to_uuid(copy), None)


def _download_name(image_id: str) -> str:
    return f'video-{image_id[:8]}.mp4'


async def send_download(request: Request, scope: ShareScope, image_id: str) -> Response:
    """The video as a file, only when the share allows downloads: the file of the download styles (the stricter of
    ``shares`` and ``exports``), named ``video-<n>.mp4``.

    Raises:
        RequestRejectedError: downloads are off, or the video is not in the share (the one 404).
        HTTPException: 409 ``redaction_pending`` or ``redaction_failed``.
    """
    if not scope.allow_download:
        raise not_found('download_off')
    video = await videos.shared_video(scope, image_id)
    sent = await videos.share_file(scope, video, 'share_file')
    name = _download_name(video.photo.image_id)
    if isinstance(sent, outbound.Ready):
        return _copy(video, sent.copy_id, name)
    if isinstance(sent, outbound.Original):
        return await _original(request, scope, video, name)
    assert isinstance(sent, outbound.Pending | outbound.Failed)  # resolve_video answers no other
    raise _refusal(sent)

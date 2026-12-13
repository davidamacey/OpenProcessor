"""Which file a share sends of a video, and how a viewer plays it (plan 15 section 4.12).

A video of a share is found under the share rule first (S9: a video outside the share, not shared now, not a video or
gone is the one 404). Then :func:`share_file` says what the share sends, in this order:

1. a redaction applies (a style of ``shares`` is not ``show`` and the video holds a box of that subject): the burned
   copy of the video, or *pending*, or *failed* (never the file);
2. else the original, only while the share's details choice is ``keep``, the library's location policy is ``store``,
   the file is one every browser plays as it is (``universal_version`` of its facts is ``none``) and every style of the
   send is ``show``;
3. else the share copy: the same job with no boxes, a metadata-free stream copy or full encode, so no position track,
   no embedded metadata and no format a browser cannot open leaves.

Playback takes the ``shares`` styles, a download the stricter of ``shares`` and ``exports`` (``share_file``). Each byte
range of a played file asks :func:`is_current` only: the named copy is the video's, ready, of the current
privacy revision and ledger stamp and of the styles the send needs now (:func:`outbound.video_file_current`), or the
original is still allowed. Nothing is sent otherwise: the answer is a 409 ``redaction_pending`` with the sentence.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Final

from src.db.repos import library_video_reads
from src.domain.derived_keys import cache_key_of_hex
from src.domain.share_words import KEEP
from src.domain.video_codec import facts_of_row
from src.domain.video_copy_words import PENDING_WORDS, RETRY_AFTER_S, failed_words
from src.domain.video_playback import universal_version
from src.domain.wire_ids import WireIdError, to_uuid, to_wire
from src.schemas.curation.shared_video import SharedVideoPlayback
from src.services.curation.image_facts import shared_picture_url
from src.services.curation.image_serving import read_photo
from src.services.library.video.files import media_type_of
from src.services.privacy import outbound
from src.services.sharing.refusals import not_found
from src.services.sharing.views import location_policy, share_read, shared_photo_key


if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from src.db.repos.photo_reads import PhotoSource
    from src.domain.redaction import Send
    from src.domain.video_codec import VideoFacts
    from src.services.sharing.guard import ShareScope

ORIGINAL: Final = 'original'
"""The value of the ``copy`` query of the file route that names the video's own file."""
COPY_MIME: Final = 'video/mp4'


@dataclasses.dataclass(frozen=True)
class SharedVideo:
    """A video of the share: its photo row, its ``library_videos`` row and the stream facts of the file."""

    photo: PhotoSource
    row: Mapping[str, Any]
    facts: VideoFacts


async def shared_video(scope: ShareScope, image_id: str) -> SharedVideo:
    """The video ``image_id`` when it is in the share and shared now.

    Raises:
        RequestRejectedError: the id is no video of the share (the one 404).
    """
    async with share_read(scope) as session:
        await shared_photo_key(session, scope, image_id)
        photo = await read_photo(session, scope.project_id, to_uuid(image_id))
        if photo is None or photo.media_kind != 'video':
            raise not_found('video_gone')
        row = await library_video_reads.video_by_image_id(
            session, scope.project_id, to_uuid(image_id)
        )
    if row is None:
        raise not_found('video_gone')
    return SharedVideo(photo, row, facts_of_row(row))


async def _original_may_go(scope: ShareScope, video: SharedVideo) -> bool:
    """The share's own rules for sending the video's file: details ``keep``, position policy ``store``, the file there
    and one every browser plays as it is."""
    if scope.details != KEEP or video.row['source_state'] != 'present':
        return False
    if video.facts.container is None or universal_version(video.facts) != 'none':
        return False
    return await location_policy(scope) == 'store'


async def share_file(
    scope: ShareScope, video: SharedVideo, sends: Send
) -> outbound.Copy | outbound.Original:
    """What the share sends of ``video`` for ``sends``: a ready copy, the original, or why not yet."""
    return await outbound.resolve_video(
        scope.project_id, video.photo, sends, original_may_go=await _original_may_go(scope, video)
    )


async def is_current(scope: ShareScope, video: SharedVideo, named: str, sends: Send) -> bool:
    """The byte-range check of the file route: the named copy is ready and current for ``sends``, or the original is
    named and still allowed.

    Raises:
        RequestRejectedError: ``named`` is neither ``original`` nor a copy id (the one 404).
    """
    if named == ORIGINAL:
        if not await _original_may_go(scope, video):
            return False
        async with share_read(scope) as session:
            return await outbound.original_allowed(session, scope.project_id, sends)
    try:
        copy_id = to_uuid(named)
    except WireIdError:
        raise not_found('malformed_copy_id') from None
    async with share_read(scope) as session:
        return await outbound.video_file_current(
            session, scope.project_id, video.photo.photo_key, copy_id, sends
        )


async def playback(scope: ShareScope, image_id: str, *, base: str) -> SharedVideoPlayback:
    """The plan of a viewer for the video ``image_id``: the file to play, or that it is being prepared, or why it
    could not be (``base`` is the share's own route prefix).

    Raises:
        RequestRejectedError: the id is no video of the share (the one 404).
    """
    video = await shared_video(scope, image_id)
    wire = video.photo.image_id
    sent = await share_file(scope, video, 'share')
    shape = {
        'duration_s': video.row['duration_s'],
        'width': video.row['width'],
        'height': video.row['height'],
        'poster_url': shared_picture_url(
            base, wire, 'preview', cache_key_of_hex(video.photo.content_sha256, video.photo.imohash)
        ),
    }
    file_url = f'{base}/videos/{wire}/file'
    match sent:
        case outbound.Ready(copy_id):
            return SharedVideoPlayback(
                state='ready',
                file_url=f'{file_url}?copy={to_wire(copy_id)}',
                mime=COPY_MIME,
                words=None,
                retry_after_s=None,
                **shape,
            )
        case outbound.Original():
            return SharedVideoPlayback(
                state='ready',
                file_url=f'{file_url}?copy={ORIGINAL}',
                mime=media_type_of(str(video.row['path'])),
                words=None,
                retry_after_s=None,
                **shape,
            )
        case outbound.Pending(reason):
            return SharedVideoPlayback(
                state='preparing',
                file_url=None,
                mime=None,
                words=PENDING_WORDS[reason],
                retry_after_s=RETRY_AFTER_S,
                **shape,
            )
        case outbound.Failed(reason):
            return SharedVideoPlayback(
                state='failed',
                file_url=None,
                mime=None,
                words=failed_words(reason),
                retry_after_s=None,
                **shape,
            )
        case outbound.Unredacted():  # pragma: no cover  resolve_video never answers it
            raise AssertionError(sent)
    raise AssertionError(sent)  # pragma: no cover

"""A video's caption tracks: how a track is named, labelled and keyed (chapter 14).

A track is one row of ``video_captions`` and one WebVTT file in the store. Its wire id is derived from the
video, the source and the language (the table keeps no public id and an integer key never leaves the
server), so a track written again keeps its id and a player that holds a track url keeps a good one.

The file of a track lives under the video's own folder (``derived/video/<video id>/captions/``), which the
erasure of the video and the orphan sweep of the prepared-video cache both remove as a whole.
"""

from __future__ import annotations

import contextlib
import re
import uuid
from typing import TYPE_CHECKING, Final

from src.config.project_context import project_api_base
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_video_reads as reads, video_captions as repo
from src.db.session import project_tx
from src.domain import video_keys, video_words
from src.domain.storage_keys import store_kind_key
from src.domain.stored_file import StoredFile
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_video_analysis import CaptionTrack
from src.services.jobs.service import start_job


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


_NAMESPACE: Final = uuid.UUID('c0e5b2a8-6f0e-4d57-9b1a-3a7d4e2f81c6')
CAPTIONS_FOLDER: Final = 'captions'
_LANGUAGE: Final = re.compile(r'[a-z]{2,3}')
_UNDETERMINED: Final = 'und'
KIND: Final = 'library_video_captions'
MEDIA_TYPE: Final = 'text/vtt'
CACHE_CONTROL: Final = 'private, no-cache'
"""A track written again keeps its key and its url, so a player revalidates the file instead of holding it."""


def caption_wire_id(image_id: uuid.UUID, source: str, language: str | None) -> uuid.UUID:
    """The public id of the track of ``source`` and ``language`` of a video (the table's unique key)."""
    return uuid.uuid5(_NAMESPACE, f'{image_id}/{source}/{language or ""}')


def vtt_key(project_key: int, image_id: uuid.UUID, caption_id: uuid.UUID) -> str:
    """``store/projects/<key>/derived/video/<video id>/captions/<caption id>.vtt``.

    Raises:
        TypeError: ``image_id`` is not a ``uuid.UUID``.
    """
    if not isinstance(image_id, uuid.UUID):
        raise TypeError(f'video id must be a uuid.UUID: {image_id!r}')
    return store_kind_key(
        str(project_key),
        video_keys.VIDEO_KIND,
        to_wire(image_id),
        CAPTIONS_FOLDER,
        f'{caption_id}.vtt',
    )


def language_of(tag: str | None) -> str | None:
    """The language subtag of a stream's ``language`` tag (ISO 639-2: ``eng``), or ``None`` when the file
    says none (``und``, empty, or anything that is not two or three lower-case letters)."""
    found = (tag or '').strip().lower()
    return found if _LANGUAGE.fullmatch(found) and found != _UNDETERMINED else None


def track_label(source: str, language: str | None) -> str:
    """The name the captions menu shows: where the track came from, then its language."""
    words = video_words.CAPTION_SOURCE_WORDS[source]
    return words if language is None else f'{words} ({language})'


def track_url(image_id: uuid.UUID, caption_id: uuid.UUID) -> str:
    """The route of a track's WebVTT file."""
    return f'{project_api_base()}/library/videos/{to_wire(image_id)}/captions/{caption_id}.vtt'


def _wire(image_id: uuid.UUID, row: repo.TrackRow) -> CaptionTrack:
    caption_id = caption_wire_id(image_id, row.source, row.language)
    return CaptionTrack(
        caption_id=str(caption_id),
        source=row.source,
        language=row.language,
        label=row.label,
        source_words=video_words.CAPTION_SOURCE_WORDS[row.source],
        cue_count=row.cue_count,
        url=track_url(image_id, caption_id),
    )


async def tracks_of_video(
    session: AsyncSession, project: uuid.UUID, image_id: uuid.UUID, photo_key: int
) -> list[CaptionTrack]:
    """The tracks the player is offered; a track with no cue yet (a transcript still coming) is not one."""
    rows = await repo.tracks_of(session, project, photo_key, min_cues=1)
    return [_wire(image_id, row) for row in rows]


async def caption_file(
    session_factory: async_sessionmaker[AsyncSession],
    project: uuid.UUID,
    image_id: uuid.UUID,
    caption_id: uuid.UUID,
) -> StoredFile | None:
    """The stored WebVTT of one track, or ``None`` for a video this library does not hold (trashed, in the locked
    folder, absent) and for a track it does not have or that has no cue yet. Only the key is read: the route
    names the file and the front sends it."""
    async with session_factory() as session, project_tx(session, project):
        video = await reads.video_by_image_id(session, project, image_id)
        if video is None:
            return None
        rows = await repo.tracks_of(session, project, video['photo_key'], min_cues=1)
    for row in rows:
        if caption_wire_id(image_id, row.source, row.language) == caption_id:
            return StoredFile(row.vtt_key, MEDIA_TYPE, {'cache-control': CACHE_CONTROL})
    return None


async def queue_for_photos(
    session_factory: async_sessionmaker[AsyncSession], project: uuid.UUID, photo_keys: Sequence[int]
) -> int:
    """Start the captions job of each of these videos (photo keys); the number started. A video whose job is
    already live is left to it, and a key that is no video of the project is passed over."""
    if not photo_keys:
        return 0
    async with session_factory() as session, project_tx(session, project):
        image_ids = await repo.video_image_ids(session, project, photo_keys)
    started = 0
    for image_id in image_ids:
        async with session_factory() as session:
            with contextlib.suppress(
                RequestRejectedError
            ):  # an earlier job of this video is still live
                await start_job(session, KIND, project, params={'image_id': str(image_id)})
                started += 1
    return started

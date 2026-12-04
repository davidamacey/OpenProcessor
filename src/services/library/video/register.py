"""Register videos as library items (chapter 14, ``INTERFACE.md`` decision D1 and facts 16 and 19).

A video the scan finds or a person uploads becomes one ``photos`` row (``media_kind = 'video'``) through the
one photo writer :func:`~src.services.curation.ingest_index.store_new_photos` (the imohash and original-hash
locks, the SHA-256 ``duplicate`` answer, the row, the ``face_detector`` and ``face_grouping`` ledger rows
``pending``), its capture row and ``photo_state`` through :func:`~src.db.repos.state.store_states`, its stream
facts in ``library_videos`` by ``photo_key`` and the analysis ledger row ``video_analysis`` ``pending``. All of
it is one transaction of the caller's; nothing here reads a file or calls the front (the caller fingerprints
first, outside any transaction).

A video whose facts give no size is refused ``video_unreadable``: ``photos`` requires a width and a height above
zero, and a video that cannot say how big it is cannot be shown. A duplicate (the project holds these exact
bytes) is answered with the image id it duplicates and stores no row. A file whose row already exists is not
registered again: the scan refreshes its facts in place.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from src.db.repos.analysers import LedgerEntry, get_or_create_analyser, record_ledger
from src.db.repos.library_videos import NewVideo, upsert_videos
from src.db.repos.photos import NewPhoto
from src.db.repos.state import store_states
from src.domain.decode_route import VIDEO_GPU
from src.domain.video_analysis import ANALYSIS_VERSION
from src.domain.video_codec import VideoFacts, display_size
from src.services.curation.ingest_index import store_new_photos
from src.services.erasure.runner import ClipPhotos, erase_photos
from src.services.near_duplicates.content_key import content_image_id
from src.services.source_backfill.capture import KIND as CAPTURE_KIND, capture_analyser, capture_row


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.capture_metadata import CaptureMetadata
    from src.domain.content_ref import ContentRef

VIDEO_DECODE_ROUTE: Final = VIDEO_GPU
"""``photos.decode_route`` of a video: the engine decodes it with NVDEC (``INTERFACE.md`` fact 16)."""
UNREADABLE: Final = 'video_unreadable'
"""The refusal word (``REFUSAL_WORDS``) of a video whose facts give no size."""
ANALYSER_KIND: Final = 'video_analysis'

Outcome = Literal['registered', 'duplicate', 'refused', 'failed']


@dataclass(frozen=True)
class VideoToRegister:
    """One video as the caller read it: its facts and capture, and the bytes' identity from the front."""

    key: str
    """The storage key of the file (``photos.storage_key`` and ``library_videos.content_key``)."""
    identifier: str | None
    """What the client calls it (``photos.source_identifier``): the path in a folder walk."""
    row: NewVideo
    capture: CaptureMetadata
    content: ContentRef


@dataclass(frozen=True)
class Registered:
    """What happened to one video of the call."""

    key: str
    outcome: Outcome
    image_id: str | None = None
    """The video's image id (``registered``), or the held photo's one (``duplicate``)."""
    photo_key: int | None = None
    video_key: int | None = None
    reason: str | None = None


def displayed_size(row: NewVideo) -> tuple[int, int] | None:
    """The width and height a person sees: the coded size with the rotation applied; ``None`` when the
    facts give no size above zero (the video is then refused :data:`UNREADABLE`)."""
    facts = VideoFacts(
        container=row.container,
        codec=row.codec,
        codec_string=row.codec_string,
        audio_codec=row.audio_codec,
        bit_depth=row.bit_depth,
        transfer=row.transfer,
        width=row.width,
        height=row.height,
        rotation_deg=row.rotation_deg,
        frame_rate=row.frame_rate,
        size_bytes=row.size_bytes,
        duration_s=row.duration_s,
    )
    size = display_size(facts)
    return size if size is not None and min(size) > 0 else None


def new_photo(video: VideoToRegister, size: tuple[int, int], source: str) -> NewPhoto:
    """The ``photos`` row of a video (``INTERFACE.md`` fact 16)."""
    return NewPhoto(
        image_id=content_image_id(video.content.imohash),
        imohash=bytes.fromhex(video.content.imohash),
        content_sha256=bytes.fromhex(video.content.sha256),
        storage_key=video.key,
        size_bytes=video.content.size,
        width=size[0],
        height=size[1],
        frame=1,
        decode_route=VIDEO_DECODE_ROUTE,
        source=source,
        source_identifier=video.identifier,
        media_kind='video',
    )


async def video_analyser(session: AsyncSession) -> int:
    """The analyser the ``video_analysis`` ledger rows name; the analysis lane records its own method."""
    return await get_or_create_analyser(
        session, kind=ANALYSER_KIND, name=ANALYSER_KIND, version=ANALYSIS_VERSION, params={}
    )


async def register_videos(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    videos: Sequence[VideoToRegister],
    *,
    source: str,
    policy: str,
) -> list[Registered]:
    """Register the videos in the caller's transaction (``project_tx``); one answer per video, in order.

    ``source`` is the ingest source's tag, ``policy`` the project's location policy (a capture's position is
    kept only as it allows). The ledger gets ``video_analysis`` ``pending`` for each video stored, beside the
    two face rows :func:`store_new_photos` writes."""
    sizes = {v.key: displayed_size(v.row) for v in videos}
    answers: dict[str, Registered] = {
        v.key: Registered(v.key, 'refused', reason=UNREADABLE)
        for v in videos
        if sizes[v.key] is None
    }
    ready = [v for v in videos if sizes[v.key] is not None]
    every = [new_photo(v, sizes[v.key], source) for v in ready]  # type: ignore[arg-type]  # sizes checked above
    # one photo per image id: a second copy of the bytes in the call has no row of its own
    first: dict[str, tuple[VideoToRegister, NewPhoto]] = {}
    repeats: list[tuple[VideoToRegister, NewPhoto]] = []
    for v, r in zip(ready, every, strict=True):
        if r.image_id in first:
            repeats.append((v, r))
        else:
            first[r.image_id] = (v, r)
    ready = [v for v, _r in first.values()]
    rows = [r for _v, r in first.values()]
    stored = await store_new_photos(session, project, lock_key, rows)
    keys = [stored.stored[r.image_id] for r in rows if r.image_id in stored.stored]
    kept = [(v, r) for v, r in zip(ready, rows, strict=True) if r.image_id in stored.stored]
    if kept:
        reader = await capture_analyser(session)
        await store_states(
            session,
            project,
            capture=[
                capture_row(
                    v.capture, policy, photo_key=stored.stored[r.image_id], analyser_id=reader
                )
                for v, r in kept
            ],
        )
        video_keys = await upsert_videos(
            session, project, [(stored.stored[r.image_id], v.row) for v, r in kept]
        )
        analyser = await video_analyser(session)
        await record_ledger(
            session,
            project,
            [
                *(LedgerEntry(key, CAPTURE_KIND, reader, 'done') for key in keys),
                *(LedgerEntry(key, ANALYSER_KIND, analyser, 'pending') for key in keys),
            ],
        )
        for v, r in kept:
            answers[v.key] = Registered(
                v.key,
                'registered',
                image_id=r.image_id,
                photo_key=stored.stored[r.image_id],
                video_key=video_keys[v.key],
            )
    for v, r in zip(ready, rows, strict=True):
        if r.image_id in stored.duplicate:
            answers[v.key] = Registered(v.key, 'duplicate', image_id=stored.duplicate[r.image_id])
        elif v.key not in answers:
            answers[v.key] = Registered(v.key, 'failed', reason='not stored: taken, raced or lost')
    for v, r in repeats:
        holder, held = first[r.image_id]
        outcome = answers[holder.key]
        # the same bytes as the first copy are a duplicate of the photo it is or duplicates; the same
        # imohash with other bytes (a sampled-hash collision) cannot be a photo of its own under that id
        if (
            outcome.outcome in ('registered', 'duplicate')
            and held.content_sha256 == r.content_sha256
        ):
            answers[v.key] = Registered(v.key, 'duplicate', image_id=outcome.image_id)
        else:
            answers[v.key] = Registered(v.key, 'failed', reason='not stored: taken, raced or lost')
    return [answers[v.key] for v in videos]


async def remove_registered_clips(
    job_id: uuid.UUID, project: uuid.UUID, photo_keys: Sequence[int]
) -> int:
    """Remove the videos that were registered as items and are the clip of a Live Photo: their rows and
    derived files go through the erasure runner, with no tombstone and no removal of the file (it is a
    member now, and its row was written first). ``job_id`` is the running job (the erasure row names a
    ``jobs`` row; a pass of the same job writes its own row). Its own transactions: call it after the
    caller's commit. Returns the photos removed."""
    if not photo_keys:
        return 0
    answer = await erase_photos(job_id, project, ClipPhotos(tuple(photo_keys)), reach_copies=False)
    return answer.n_photos

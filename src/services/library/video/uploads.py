"""Videos a person uploads: kept in the store like a photo's original, then registered as library items.

A kept file never reaches the photo engine as a video: :func:`register_landed_videos` reads its streams and
capture from the front (outside any transaction), then registers it through the one registration of
:mod:`src.services.library.video.register` (the same as the folder scan) and stores its embedded track. Each
file answers one :class:`~src.services.curation.ingest_models.IngestResult`, so the upload routes answer as
they do for photos.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.clients.photo_path_keys import kept_location
from src.config.project_context import current_project_key
from src.db.repos import settings as settings_repo, video_frames
from src.db.session import async_session_factory, project_tx
from src.domain.accepted_formats import extensions_of_kind
from src.domain.video_words import REFUSAL_WORDS
from src.services.config_store.bound_project import bound_project_id
from src.services.curation.ingest_library import is_library
from src.services.curation.ingest_models import (
    ERROR_KIND_DECODE_FAILED,
    ERROR_KIND_UNSUPPORTED_TYPE,
    BatchIngestResult,
    IngestResult,
    IngestSummary,
)
from src.services.library.changes import announce_library_changed
from src.services.library.erased_originals import readd
from src.services.library.metadata.scan import VideoRead, read_videos, video_row
from src.services.library.metadata.tracks import FileSegments, store_files
from src.services.library.video.register import (
    UNREADABLE,
    Registered,
    VideoToRegister,
    register_videos,
)


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.content_ref import ContentRef

VIDEO_EXTENSIONS = frozenset(extensions_of_kind('video'))
NOT_A_LIBRARY = 'Videos are kept by a photo library; this project is not one.'


@dataclass(frozen=True)
class LandedVideo:
    """One kept video: its store key, the name the client gave it and what the front measured of it."""

    key: str
    identifier: str | None
    content: ContentRef
    requested_choice: Mapping[str, Any] | None = None
    """The choice the file asked for at upload, resolved against the library's
    (:func:`~src.services.library.video.upload_choice.file_choice_document`); stored as the video's own."""


def is_video(extension: str) -> bool:
    """Whether a file with this extension (lower case, with its dot) is kept as a video, not ingested."""
    return extension.lower() in VIDEO_EXTENSIONS


def _failed(video: LandedVideo, kind: str, error: str) -> IngestResult:
    return IngestResult(
        status='failed',
        image_path=kept_location(video.key),
        imohash=video.content.imohash,
        error=error,
        error_kind=kind,
        source_identifier=video.identifier,
    )


async def register_landed_videos(
    videos: Sequence[LandedVideo], *, source: str
) -> list[IngestResult]:
    """Register the kept videos as library items; one result per video, in order (``success`` with the
    image id, ``duplicate`` with the held photo's, or ``failed``)."""
    if not is_library():
        return [_failed(v, ERROR_KIND_UNSUPPORTED_TYPE, NOT_A_LIBRARY) for v in videos]
    project = await bound_project_id()
    lock_key = current_project_key()
    await readd(project, [v.content.sha256 for v in videos])
    reads = await read_videos(get_photo_path_client(), [(v.key, v.content.size) for v in videos])
    results: dict[str, IngestResult] = {}
    readable: list[tuple[LandedVideo, VideoRead]] = []
    for video, read in zip(videos, reads, strict=True):
        if isinstance(read, PhotoPathError):
            results[video.key] = _failed(video, ERROR_KIND_DECODE_FAILED, REFUSAL_WORDS[UNREADABLE])
            continue
        readable.append((video, read))
    async with async_session_factory()() as session, project_tx(session, project):
        # read here, after the files: a policy tightened while they were read holds for these rows too
        policy = await settings_repo.location_policy_for_write(session, project)
        ready = [
            (
                video,
                VideoToRegister(
                    video.key,
                    video.identifier,
                    video_row(video.key, video.content.size, read, policy),
                    read.capture,
                    video.content,
                ),
                read,
            )
            for video, read in readable
        ]
        registered = await register_videos(
            session, project, lock_key, [r for _v, r, _read in ready], source=source, policy=policy
        )
        await store_files(
            session,
            project,
            [
                FileSegments(
                    'video_embedded',
                    answer.video_key,
                    (video.identifier or video.key).rsplit('/', 1)[-1],
                    read.tracks.device,
                    read.tracks.segments,
                )
                for (video, _r, read), answer in zip(ready, registered, strict=True)
                if answer.video_key is not None
            ],
            policy,
        )
        await _store_requested_choices(
            session, [(v, a) for (v, _r, _read), a in zip(ready, registered, strict=True)]
        )
        added = sum(1 for a in registered if a.outcome == 'registered')
        if added:
            await announce_library_changed(session, project, added=added)
    for (video, _r, _read), answer in zip(ready, registered, strict=True):
        path = kept_location(video.key)
        if answer.outcome == 'registered':
            results[video.key] = IngestResult(
                status='success',
                image_id=answer.image_id or '',
                image_path=path,
                imohash=video.content.imohash,
                source_identifier=video.identifier,
                decode_route='video_gpu',
            )
        elif answer.outcome == 'duplicate':
            results[video.key] = IngestResult(
                status='duplicate',
                image_id=answer.image_id or '',
                image_path=path,
                imohash=video.content.imohash,
                source_identifier=video.identifier,
            )
        else:
            error = REFUSAL_WORDS[UNREADABLE] if answer.reason == UNREADABLE else 'not stored'
            results[video.key] = _failed(video, ERROR_KIND_DECODE_FAILED, error)
    return [results[v.key] for v in videos]


async def _store_requested_choices(
    session: AsyncSession, registered: Sequence[tuple[LandedVideo, Registered]]
) -> None:
    """Store each newly registered video's own choice, one write per distinct document (a video that was a
    duplicate keeps the choice of the video it duplicates)."""
    groups: dict[str, list[int]] = {}
    for video, answer in registered:
        if (
            video.requested_choice is not None
            and answer.outcome == 'registered'
            and answer.photo_key is not None
        ):
            groups.setdefault(json.dumps(video.requested_choice, sort_keys=True), []).append(
                answer.photo_key
            )
    for document, keys in groups.items():
        await video_frames.set_requested_choice(session, keys, json.loads(document))


def with_results(
    batch: BatchIngestResult | None, extra: Sequence[IngestResult]
) -> BatchIngestResult:
    """``batch`` (the photos' answer, or none) followed by the results of videos, the summary counting both."""
    summary = IngestSummary() if batch is None else batch.summary.model_copy()
    for result in extra:
        if result.status == 'success':
            summary.successful += 1
        elif result.status == 'duplicate':
            summary.duplicates += 1
        else:
            summary.failed += 1
    results = [*([] if batch is None else batch.results), *extra]
    status: Literal['success', 'partial', 'error']
    if summary.failed == 0:
        status = 'success'
    elif summary.successful == 0 and summary.duplicates == 0:
        status = 'error'
    else:
        status = 'partial'
    return BatchIngestResult(status=status, summary=summary, results=results)

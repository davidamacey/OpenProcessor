"""The ``library_metadata_scan`` job: the media of a library's folder sources, read without decoding a frame.

For each folder source of the project the media pass (:func:`scan_library_media`) lists the videos, GPX
files and members of photos that are new or changed. A video gets the front's ``capture`` and ``tracks``
calls and one ``library_videos`` row (no ``photos`` row, no frame decoded) and its embedded track under
the project's location policy; a GPX file is parsed and stored the same way. A file that did not read
(an outage of the reader) is left for the next pass: the source's watermark does not move past it.

Pausable and sliced: after a chunk of files the handler returns :class:`Yield` once its slice ran, and
:class:`Paused` when a pause was requested. A resumed delivery walks the source again and skips what is
stored and unchanged, so every slice that reads anything moves the scan forward.
"""

from __future__ import annotations

import asyncio
import itertools
import time
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src.clients.photo_path import (
    PhotoPathError,
    UnservablePathError,
    file_key,
    get_photo_path_client,
)
from src.core.upload_limits import GPX_MAX_BYTES
from src.db.repos.library_videos import NewVideo, known_videos, upsert_video
from src.domain.gps_track import GpxRefusedError, parse_gpx, video_clock
from src.domain.location_policy import apply_location_policy
from src.services.curation.bulk_ingest.folder_scan import (
    LIBRARY_MEDIA_WATERMARK_META,
    MediaEntry,
    scan_library_media,
)
from src.services.curation.bulk_ingest.s3_listing import WATERMARK_OVERLAP_S
from src.services.curation.bulk_ingest.sources import list_sources, source_queue
from src.services.curation.bulk_ingest.walk import WalkStats
from src.services.curation.location_policy_store import get_location_policy
from src.services.jobs.bound import bound_job_project
from src.services.library.metadata.tracks import store_segments
from src.tasks.runtime.context import JobResult, Paused, Yield


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterator, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.photo_path import PhotoPathClient
    from src.domain.capture_metadata import CaptureMetadata
    from src.domain.gps_track import FileTracks
    from src.services.curation.bulk_ingest.sources import IngestSource
    from src.tasks.runtime.context import JobContext

CHUNK: Final = 50
STEP_MEDIA: Final = 'media'


@dataclass
class ScanCounts:
    """What a scan did, by outcome; ``failed`` files are retried by the next pass."""

    videos: int = 0
    unchanged: int = 0
    gpx_files: int = 0
    segments: int = 0
    members: int = 0
    missing: int = 0
    refused: int = 0
    failed: int = 0

    def add(self, other: ScanCounts) -> None:
        for name, value in asdict(other).items():
            setattr(self, name, getattr(self, name) + value)


@dataclass
class _State:
    """The cursor and counts a checkpoint carries: the source being walked and the tally so far."""

    source_index: int = 0
    counts: ScanCounts = field(default_factory=ScanCounts)

    @classmethod
    def restore(cls, saved: dict[str, Any]) -> _State:
        return cls(int(saved.get('source_index', 0)), ScanCounts(**saved.get('counts', {})))

    def cursor(self) -> dict[str, Any]:
        return {'source_index': self.source_index, 'counts': asdict(self.counts)}


@dataclass(frozen=True)
class VideoRead:
    """The two reads of one video."""

    capture: CaptureMetadata
    tracks: FileTracks


async def read_videos(
    client: PhotoPathClient, items: Sequence[tuple[str, int]]
) -> list[VideoRead | PhotoPathError]:
    """``capture`` for all the keys in one call, then ``tracks`` for each (one key a call: a track
    read is long). A capture the reader could not make (``exif_status`` ``unknown``) is a failure."""
    if not items:
        return []
    captures = await client.capture([key for key, _ in items])
    reads: list[VideoRead | PhotoPathError] = []
    for (key, size), capture in zip(items, captures, strict=True):
        if isinstance(capture, PhotoPathError):
            reads.append(capture)
        elif capture.exif_status == 'unknown':
            reads.append(PhotoPathError(key=key, kind='failed', detail='the capture read failed'))
        else:
            tracks = await client.tracks(key, size)
            reads.append(
                tracks if isinstance(tracks, PhotoPathError) else VideoRead(capture, tracks)
            )
    return reads


def video_row(key: str, size: int, read: VideoRead, policy: str) -> NewVideo:
    """The ``library_videos`` row of a read: capture under the policy, the clock of
    :func:`~src.domain.gps_track.video_clock`, the stream facts as the player needs them."""
    clock, start = video_clock(read.capture, read.tracks)
    streams = read.tracks.streams
    video, audio = streams.video, streams.audio
    duration = streams.duration_s
    return NewVideo(
        content_key=key,
        path=key,
        size_bytes=size,
        duration_s=duration,
        codec=None if video is None else video.fourcc,
        width=streams.width,
        height=streams.height,
        capture=asdict(apply_location_policy(clock, policy)),
        has_track=read.tracks.has_track,
        start_utc=start,
        end_utc=None if start is None or duration is None else start + timedelta(seconds=duration),
        container=streams.container,
        codec_string=None if video is None else video.codec_string,
        audio_codec=None if audio is None else audio.codec_string or audio.fourcc,
        bit_depth=None if video is None else video.bit_depth,
        transfer=None if video is None else video.transfer,
        frame_rate=streams.frame_rate,
        rotation_deg=streams.rotation_deg,
    )


def _keys_of(entries: Sequence[MediaEntry], counts: ScanCounts) -> dict[MediaEntry, str]:
    keyed: dict[MediaEntry, str] = {}
    for entry in entries:
        try:
            keyed[entry] = file_key(str(entry.path))
        except UnservablePathError:
            counts.refused += 1
    return keyed


def _unchanged(entry: MediaEntry, known: Any) -> bool:
    return (
        known is not None
        and known.size_bytes == entry.size
        and entry.mtime_ns / 1e9 <= known.scanned_at.timestamp()
    )


async def _scan_videos(
    ctx: JobContext,
    client: PhotoPathClient,
    project_id: uuid.UUID,
    policy: str,
    keyed: dict[MediaEntry, str],
    counts: ScanCounts,
) -> None:
    async with ctx.session() as session:
        known = await known_videos(session, project_id, list(keyed.values()))
    todo = []
    for entry, key in keyed.items():
        if _unchanged(entry, known.get(key)):
            counts.unchanged += 1
        else:
            todo.append((entry, key))
    reads = await read_videos(client, [(key, entry.size) for entry, key in todo])
    async with ctx.session() as session:
        for (entry, key), read in zip(todo, reads, strict=True):
            if isinstance(read, PhotoPathError):
                counts.missing += read.kind == 'not_found'
                counts.failed += read.kind != 'not_found'
                continue
            await _store_video(session, project_id, policy, entry, key, read)
            counts.videos += 1


async def _store_video(
    session: AsyncSession,
    project_id: uuid.UUID,
    policy: str,
    entry: MediaEntry,
    key: str,
    read: VideoRead,
) -> None:
    video_key = await upsert_video(session, project_id, video_row(key, entry.size, read, policy))
    await store_segments(
        session,
        project_id,
        source_kind='video_embedded',
        video_key=video_key,
        file_name=entry.path.name,
        device=read.tracks.device,
        segments=read.tracks.segments,
        policy=policy,
    )


async def _scan_gpx(
    ctx: JobContext, project_id: uuid.UUID, policy: str, entry: MediaEntry, counts: ScanCounts
) -> None:
    if entry.size > GPX_MAX_BYTES:
        counts.refused += 1
        return
    try:
        data = await asyncio.to_thread(entry.path.read_bytes)
        creator, segments = await asyncio.to_thread(parse_gpx, data, max_bytes=GPX_MAX_BYTES)
    except FileNotFoundError:
        counts.missing += 1
        return
    except OSError:
        counts.failed += 1
        return
    except GpxRefusedError:
        counts.refused += 1
        return
    async with ctx.session() as session:
        counts.segments += await store_segments(
            session,
            project_id,
            source_kind='gpx_file',
            video_key=None,
            file_name=entry.path.name,
            device=creator,
            segments=segments,
            policy=policy,
        )
    counts.gpx_files += 1


async def scan_chunk(
    ctx: JobContext,
    client: PhotoPathClient,
    project_id: uuid.UUID,
    policy: str,
    entries: Sequence[MediaEntry],
) -> ScanCounts:
    """One chunk of the media pass. Reads happen outside any transaction; a chunk's rows are
    written together."""
    counts = ScanCounts()
    keyed = await asyncio.to_thread(_keys_of, entries, counts)
    videos = {e: k for e, k in keyed.items() if e.kind == 'video'}
    await _scan_videos(ctx, client, project_id, policy, videos, counts)
    for entry in keyed:
        if entry.kind == 'track':
            await _scan_gpx(ctx, project_id, policy, entry, counts)
        elif entry.kind == 'member':
            counts.members += 1
    return counts


def _take(walk: Iterator[MediaEntry], size: int) -> list[MediaEntry]:
    return list(itertools.islice(walk, size))


async def _interrupted(ctx: JobContext, *, worked: bool) -> JobResult | Yield | Paused | None:
    if ctx.cancelled():
        return JobResult({'cancelled': True})
    if ctx.paused():
        return Paused()
    if worked and ctx.slice_due():
        return Yield()
    return None


async def _scan_source(
    ctx: JobContext,
    state: _State,
    client: PhotoPathClient,
    project_id: uuid.UUID,
    policy: str,
    source: IngestSource,
) -> JobResult | Yield | Paused | None:
    """The media pass of one folder source; ``None`` once it ended. The watermark moves only after a
    pass that was not interrupted and left no file unread."""
    queue = source_queue(source)
    watermark = await asyncio.to_thread(queue.meta_get, LIBRARY_MEDIA_WATERMARK_META)
    started = time.time()
    failed_before = state.counts.failed
    walk = scan_library_media(
        Path(source.path),
        watermark=watermark,
        should_stop=ctx.cancelled,
        now=started,
        stats=WalkStats(),
    )
    try:
        while entries := await asyncio.to_thread(_take, walk, CHUNK):
            done = await scan_chunk(ctx, client, project_id, policy, entries)
            state.counts.add(done)
            await ctx.checkpoint(state.cursor())
            await ctx.progress(state.counts.videos, None, STEP_MEDIA, asdict(state.counts))
            worked = bool(done.videos or done.gpx_files or done.failed)
            if (stop := await _interrupted(ctx, worked=worked)) is not None:
                return stop
    finally:
        await asyncio.to_thread(walk.close)  # type: ignore[attr-defined]
    if state.counts.failed == failed_before:
        await asyncio.to_thread(
            queue.meta_set, LIBRARY_MEDIA_WATERMARK_META, started - WATERMARK_OVERLAP_S
        )
    return None


async def run(ctx: JobContext) -> JobResult | Yield | Paused:
    """``library_metadata_scan``: the media of every folder source of the project."""
    state = _State.restore(dict(ctx.resume_from or {}))
    async with bound_job_project(ctx) as project_id:
        policy = await get_location_policy()
        client = get_photo_path_client()
        sources = [s for s in await list_sources() if s.backend == 'folder']
        for index in range(state.source_index, len(sources)):
            state.source_index = index
            if (
                stop := await _scan_source(ctx, state, client, project_id, policy, sources[index])
            ) is not None:
                return stop
        state.source_index = len(sources)
    return JobResult(asdict(state.counts), with_errors=state.counts.failed > 0)

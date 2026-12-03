"""The ``library_metadata_scan`` job: the media of a library's folder sources, read without decoding a frame.

For each folder source of the project the media pass (:func:`scan_library_media`) lists the videos, GPX
files and members of photos and reads those that are new or changed: a file at or after the source's
watermark, or an older one that no stored row (or GPX ledger entry) holds with its size, so a file copied
in with its old time kept is found and a file already stored is never read again (:func:`_unseen`). A video gets the front's ``capture`` and ``tracks``
calls (no frame is decoded) and is registered as a library item (:func:`~src.services.library.video.register.register_videos`:
one ``photos`` row, its state and its ``library_videos`` facts) with its embedded track under the project's
location policy; the clip of a Live Photo is a member of its still and never an item. A GPX file is parsed and
stored the same way. A file that did not read
(an outage of the reader) is left for the next pass: the source's watermark does not move past it.

Pausable and sliced: after a chunk of files the handler returns :class:`Yield` once its slice ran, and
:class:`Paused` when a pause was requested. A resumed delivery walks the source again and skips what is
stored and unchanged, so every slice that reads anything moves the scan forward.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import time
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.clients.photo_path_keys import UnservablePathError, file_key, key_path
from src.config.project_context import current_project_key
from src.core.upload_limits import GPX_MAX_BYTES
from src.db.repos.library_files import orphans_page, photos_after
from src.db.repos.library_videos import KnownVideo, NewVideo, known_videos, upsert_videos
from src.db.session import async_session_factory
from src.domain.gps_track import TRACKS_READER_VERSION, GpxRefusedError, parse_gpx, video_clock
from src.domain.location_policy import apply_location_policy
from src.domain.video_words import REFUSAL_WORDS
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
from src.services.library.erased_originals import erased_new_files, gpx_erased
from src.services.library.metadata.aae import AaeError, parse_aae
from src.services.library.metadata.bundles import (
    ROLE_BY_SUFFIX,
    Linked,
    MemberFile,
    adopt_clips,
    edited_candidates,
    link_members,
    recorded_members,
)
from src.services.library.metadata.tracks import FileSegments, store_files, store_segments
from src.services.library.video.captions import queue_for_photos
from src.services.library.video.register import (
    UNREADABLE,
    VideoToRegister,
    register_videos,
    remove_registered_clips,
)
from src.tasks.runtime.context import JobResult, Paused, Yield


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterator, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.photo_path import PhotoPathClient
    from src.domain.capture_metadata import CaptureMetadata
    from src.domain.content_ref import ContentRef
    from src.domain.gps_track import FileTracks
    from src.services.curation.bulk_ingest.source_queue import SourceQueue
    from src.services.curation.bulk_ingest.sources import IngestSource
    from src.tasks.runtime.context import JobContext

CHUNK: Final = 50
LISTING_PAGE: Final = 500
"""Files of the walk checked against the database at once; the unseen ones are read in :data:`CHUNK`."""
GPX_SEEN_META: Final = 'library_gpx_seen'
"""A source queue's ledger ``{path: "<mtime_ns>:<size>"}`` of the GPX files read (stored, refused or
erased): a GPX file has no row keyed by path, and a few thousand small entries are cheap to keep."""
STEP_MEDIA: Final = 'media'
STEP_RELINK: Final = 'relink'


@dataclass
class ScanCounts:
    """What a scan did, by outcome; ``failed`` files are retried by the next pass."""

    videos: int = 0
    duplicates: int = 0
    unreadable: int = 0
    unchanged: int = 0
    gpx_files: int = 0
    segments: int = 0
    linked: int = 0
    orphans: int = 0
    clips_adopted: int = 0
    missing: int = 0
    refused: int = 0
    erased: int = 0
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
        tracks_reader=TRACKS_READER_VERSION,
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
    """The file is stored as it is now and by the current ``tracks`` reader: a video an older reader
    stored is read again, so what a reader change alters reaches the stored tracks."""
    return (
        known is not None
        and known.tracks_reader == TRACKS_READER_VERSION
        and known.size_bytes == entry.size
        and entry.mtime_ns / 1e9 <= known.scanned_at.timestamp()
    )


async def _scan_videos(
    ctx: JobContext,
    client: PhotoPathClient,
    project_id: uuid.UUID,
    lock_key: int,
    policy: str,
    source: str,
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
    async with ctx.session() as session:
        erased = await erased_new_files(
            session,
            client,
            project_id,
            [(key, entry.size) for entry, key in todo if key not in known],
        )
    counts.erased += len(erased)
    todo = [(entry, key) for entry, key in todo if key not in erased]
    reads = await read_videos(client, [(key, entry.size) for entry, key in todo])
    good = []
    for (entry, key), read in zip(todo, reads, strict=True):
        if isinstance(read, PhotoPathError):
            counts.missing += read.kind == 'not_found'
            counts.failed += read.kind != 'not_found'
        else:
            good.append((entry, key, read))
    clips = [
        MemberFile(
            'motion',
            key,
            entry.size,
            read.capture.taken_local,
            content_identifier=read.capture.content_identifier,
        )
        for entry, key, read in good
    ]
    async with ctx.session() as session:
        pairs = await link_members(session, project_id, lock_key, clips)
    counts.linked += sum(key in pairs.linked for _entry, key, _read in good)
    # the clip of a Live Photo is a member, never a video of its own
    stored = [(entry, key, read) for entry, key, read in good if key not in pairs.linked]
    fresh = [t for t in stored if t[1] not in known]
    prints = await _fingerprints(client, [key for _entry, key, _read in fresh], counts)
    async with ctx.session() as session:
        await _store_videos(
            session,
            project_id,
            lock_key,
            policy,
            source,
            [(t, known[t[1]]) for t in stored if t[1] in known],
            [(t, prints[t[1]]) for t in fresh if t[1] in prints],
            counts,
        )


async def _fingerprints(
    client: PhotoPathClient, keys: Sequence[str], counts: ScanCounts
) -> dict[str, ContentRef]:
    """The size, imohash and SHA-256 of the files (the front reads each file whole, so this runs outside any
    transaction); a file that did not read is counted ``failed`` (``missing``: gone) and left for the next pass."""
    if not keys:
        return {}
    found: dict[str, ContentRef] = {}
    for key, answer in zip(keys, await client.fingerprint(keys), strict=True):
        if isinstance(answer, PhotoPathError):
            counts.missing += answer.kind == 'not_found'
            counts.failed += answer.kind != 'not_found'
        else:
            found[key] = answer
    return found


async def _store_videos(
    session: AsyncSession,
    project_id: uuid.UUID,
    lock_key: int,
    policy: str,
    source: str,
    changed: Sequence[tuple[tuple[MediaEntry, str, VideoRead], KnownVideo]],
    fresh: Sequence[tuple[tuple[MediaEntry, str, VideoRead], ContentRef]],
    counts: ScanCounts,
) -> None:
    """The videos of a page: the new ones registered as library items, the facts of the changed ones
    replaced on the photo they have, and the embedded tracks of both, written as sets."""
    registered = await register_videos(
        session,
        project_id,
        lock_key,
        [
            VideoToRegister(
                key,
                str(entry.path),
                video_row(key, entry.size, read, policy),
                read.capture,
                content,
            )
            for (entry, key, read), content in fresh
        ],
        source=source,
        policy=policy,
    )
    video_keys: dict[str, int] = {}
    for answer in registered:
        if answer.outcome == 'registered' and answer.video_key is not None:
            video_keys[answer.key] = answer.video_key
            counts.videos += 1
        elif answer.outcome == 'duplicate':
            counts.duplicates += 1
        elif answer.reason == UNREADABLE:
            counts.unreadable += 1
        else:
            counts.failed += 1
    video_keys.update(
        await upsert_videos(
            session,
            project_id,
            [
                (known.photo_key, video_row(key, entry.size, read, policy))
                for (entry, key, read), known in changed
            ],
        )
    )
    counts.videos += len(changed)
    await store_files(
        session,
        project_id,
        [
            FileSegments(
                'video_embedded',
                video_keys[key],
                entry.path.name,
                read.tracks.device,
                read.tracks.segments,
            )
            for (entry, key, read), _known_or_content in [*changed, *fresh]
            if key in video_keys
        ],
        policy,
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
    digest = hashlib.sha256(data).digest()
    async with ctx.session() as session:
        if await gpx_erased(session, project_id, digest):
            counts.erased += 1
            return
        counts.segments += len(
            await store_segments(
                session,
                project_id,
                source_kind='gpx_file',
                video_key=None,
                file_name=entry.path.name,
                device=creator,
                segments=segments,
                policy=policy,
                source_sha256=digest,
            )
        )
    counts.gpx_files += 1


_EMPTY_RECIPE: Final[dict[str, Any]] = {'format': None, 'version': None, 'adjustments': []}


def _read_recipe(storage_key: str) -> dict[str, Any]:
    try:
        return parse_aae(key_path(storage_key).read_bytes())
    except (AaeError, OSError, UnservablePathError):
        return dict(_EMPTY_RECIPE)


async def member_files(
    client: PhotoPathClient, items: Sequence[tuple[str, str, int]], counts: ScanCounts
) -> list[MemberFile]:
    """``(role, storage key, size)`` as members: an edit recipe is read and parsed, a RAW file's capture
    time is asked of the front (a pair is confirmed by it). A RAW whose capture did not read is left for
    the next pass (counted ``failed``)."""
    raws = [key for role, key, _ in items if role == 'raw']
    captured = dict(zip(raws, await client.capture(raws) if raws else [], strict=True))
    members: list[MemberFile] = []
    for role, key, size in items:
        if role == 'recipe':
            members.append(
                MemberFile(role, key, size, recipe=await asyncio.to_thread(_read_recipe, key))
            )
        elif role == 'raw':
            capture = captured[key]
            if isinstance(capture, PhotoPathError) or capture.exif_status == 'unknown':
                counts.failed += 1
            else:
                members.append(MemberFile(role, key, size, taken_local=capture.taken_local))
        else:
            members.append(MemberFile(role, key, size))
    return members


async def _caption(project_id: uuid.UUID, done: Linked) -> None:
    """Read again the captions of the videos a subtitle file was just linked to (their own job each)."""
    if done.subtitled:
        await queue_for_photos(async_session_factory(), project_id, done.subtitled)


async def _scan_members(
    ctx: JobContext,
    client: PhotoPathClient,
    project_id: uuid.UUID,
    lock_key: int,
    keyed: dict[MediaEntry, str],
    counts: ScanCounts,
) -> None:
    items = [(ROLE_BY_SUFFIX[e.path.suffix.lower()], key, e.size) for e, key in keyed.items()]
    members = await member_files(client, items, counts)
    async with ctx.session() as session:
        done = await link_members(session, project_id, lock_key, members)
    counts.linked += len(done.linked)
    counts.orphans += len(done.orphaned)
    await _caption(project_id, done)


async def scan_chunk(
    ctx: JobContext,
    client: PhotoPathClient,
    project_id: uuid.UUID,
    lock_key: int,
    policy: str,
    source: str,
    entries: Sequence[MediaEntry],
) -> ScanCounts:
    """One chunk of the media pass (``source`` is the ingest source's tag). Reads happen outside any
    transaction; a chunk's rows are written together."""
    counts = ScanCounts()
    keyed = await asyncio.to_thread(_keys_of, entries, counts)
    videos = {e: k for e, k in keyed.items() if e.kind == 'video'}
    await _scan_videos(ctx, client, project_id, lock_key, policy, source, videos, counts)
    for entry in keyed:
        if entry.kind == 'track':
            await _scan_gpx(ctx, project_id, policy, entry, counts)
    members = {e: k for e, k in keyed.items() if e.kind == 'member'}
    if members:
        await _scan_members(ctx, client, project_id, lock_key, members, counts)
    return counts


PHOTO_MARK_META: Final = 'library_photo_mark'


def _existing_sizes(keys: Sequence[str]) -> dict[str, int]:
    found: dict[str, int] = {}
    for key in keys:
        try:
            found[key] = key_path(key).stat().st_size
        except (OSError, UnservablePathError):
            continue
    return found


async def _relink_orphans(
    ctx: JobContext,
    client: PhotoPathClient,
    project_id: uuid.UUID,
    lock_key: int,
    counts: ScanCounts,
) -> JobResult | Yield | Paused | None:
    """Walk the project's orphans (by key) and link those whose photo exists now."""
    after = 0
    while True:
        async with ctx.session() as session:
            page = await orphans_page(session, project_id, after)
        if not page:
            return None
        after = page[-1].orphan_key or after
        items = [(o.role, o.storage_key, o.size_bytes) for o in page]
        members = await member_files(client, items, counts)
        async with ctx.session() as session:
            done = await link_members(session, project_id, lock_key, members)
        counts.linked += len(done.linked)
        await _caption(project_id, done)
        if (stop := await _interrupted(ctx, worked=False)) is not None:
            return stop


async def _source_prefix(source: IngestSource) -> str:
    """The key prefix of a folder source's files; :class:`UnservablePathError` when its path is under
    no configured photo root."""
    return (await asyncio.to_thread(file_key, str(Path(source.path) / 'x'))).removesuffix('x')


async def _relink_photos(
    ctx: JobContext,
    client: PhotoPathClient,
    project_id: uuid.UUID,
    lock_key: int,
    source: IngestSource,
    counts: ScanCounts,
) -> JobResult | Yield | Paused | None:
    """The photos of a folder source ingested since the last run: the clips stored before their still
    become motion members, and an ``IMG_E`` render beside a photo becomes its edited member. The mark
    (the last photo key done) is kept in the source's scan state."""
    queue = source_queue(source)
    prefix = await _source_prefix(source)
    mark = int(await asyncio.to_thread(queue.meta_get, PHOTO_MARK_META, 0) or 0)
    while True:
        async with ctx.session() as session:
            page = await photos_after(session, project_id, mark, key_prefix=prefix)
        if not page:
            return None
        async with ctx.session() as session:
            adopted = await adopt_clips(session, project_id, lock_key, page)
        counts.clips_adopted += adopted.clips
        await remove_registered_clips(ctx.job_id, project_id, adopted.registered)
        await ctx.progress(counts.clips_adopted, None, STEP_RELINK, asdict(counts))
        wanted = {key: storage for _, storage in page for key in edited_candidates(storage)}
        sizes = await asyncio.to_thread(_existing_sizes, list(wanted))
        members = await member_files(
            client, [('edited', key, size) for key, size in sizes.items()], counts
        )
        if members:
            async with ctx.session() as session:
                done = await link_members(session, project_id, lock_key, members)
            counts.linked += len(done.linked)
        mark = page[-1][0]
        await asyncio.to_thread(queue.meta_set, PHOTO_MARK_META, mark)
        if (stop := await _interrupted(ctx, worked=False)) is not None:
            return stop


async def _relink(
    ctx: JobContext,
    state: _State,
    client: PhotoPathClient,
    project_id: uuid.UUID,
    lock_key: int,
    sources: Sequence[IngestSource],
) -> JobResult | Yield | Paused | None:
    """Re-link: the orphans first, then the photos that arrived since the last run."""
    if (stop := await _relink_orphans(ctx, client, project_id, lock_key, state.counts)) is not None:
        return stop
    for source in sources:
        stop = await _relink_photos(ctx, client, project_id, lock_key, source, state.counts)
        if stop is not None:
            return stop
    await ctx.checkpoint(state.cursor())
    return None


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


def _stamp(entry: MediaEntry) -> str:
    return f'{entry.mtime_ns}:{entry.size}'


async def _recorded(
    ctx: JobContext, project_id: uuid.UUID, keyed: dict[MediaEntry, str]
) -> set[MediaEntry]:
    """The listed videos and members the database holds with the size they have now: a video's row
    (:func:`_unchanged`), or a member's row in ``photo_files`` or ``orphan_files``. Reads for the
    whole page: the videos by ``uq_library_videos_content_key``, the members by
    :func:`recorded_members`."""
    files = {e: k for e, k in keyed.items() if e.kind != 'track'}
    if not files:
        return set()
    async with ctx.session() as session:
        known = await known_videos(
            session, project_id, [k for e, k in files.items() if e.kind == 'video']
        )
        stored = await recorded_members(
            session,
            project_id,
            [(ROLE_BY_SUFFIX[e.path.suffix.lower()], k, e.size) for e, k in files.items()],
        )
    return {e for e, k in files.items() if k in stored or _unchanged(e, known.get(k))}


async def _unseen(
    ctx: JobContext,
    project_id: uuid.UUID,
    page: list[MediaEntry],
    watermark: float | None,
    seen_gpx: dict[str, str],
) -> list[MediaEntry]:
    """The files of a page to read. A file at or after the watermark is new or changed since the last
    pass. An older one is read only when nothing holds it: a file copied in with its old time kept
    (``cp -p``, ``rsync -t``, a camera import) is older than every earlier pass, so the listing is
    checked against what is stored, never against the time. A GPX file has no row of its own: the
    source's ledger of ``mtime_ns:size`` by path stands for it."""
    old = [e for e in page if watermark is not None and e.mtime_ns / 1e9 < watermark]
    if not old:
        return page
    keyed = await asyncio.to_thread(_keys_of, old, ScanCounts())
    held = await _recorded(ctx, project_id, keyed)
    held |= {e for e in old if e.kind == 'track' and seen_gpx.get(str(e.path)) == _stamp(e)}
    return [e for e in page if e not in held]


async def _read_slice(
    ctx: JobContext,
    state: _State,
    client: PhotoPathClient,
    project_id: uuid.UUID,
    lock_key: int,
    policy: str,
    source: str,
    queue: SourceQueue,
    seen_gpx: dict[str, str],
    entries: list[MediaEntry],
) -> JobResult | Yield | Paused | None:
    done = await scan_chunk(ctx, client, project_id, lock_key, policy, source, entries)
    state.counts.add(done)
    if not (done.failed or done.missing):
        read = {str(e.path): _stamp(e) for e in entries if e.kind == 'track'}
        if changed := {p: s for p, s in read.items() if seen_gpx.get(p) != s}:
            seen_gpx.update(changed)
            await asyncio.to_thread(queue.meta_set, GPX_SEEN_META, seen_gpx)
    await ctx.checkpoint(state.cursor())
    await ctx.progress(state.counts.videos, None, STEP_MEDIA, asdict(state.counts))
    worked = bool(
        done.videos
        or done.duplicates
        or done.unreadable
        or done.gpx_files
        or done.linked
        or done.orphans
        or done.failed
    )
    return await _interrupted(ctx, worked=worked)


async def _scan_source(
    ctx: JobContext,
    state: _State,
    client: PhotoPathClient,
    project_id: uuid.UUID,
    lock_key: int,
    policy: str,
    source: IngestSource,
) -> JobResult | Yield | Paused | None:
    """The media pass of one folder source; ``None`` once it ended. The listing is whole; what is read
    is decided by :func:`_unseen`. The watermark moves only after a pass that was not interrupted and
    left no file unread: a folder the walk could not list counts as a failure, and a folder whose path
    has no key (an unset ``OP_SOURCE_ROOT``) fails the job by name, because a mark moved past files
    nobody read would hide them from every later pass."""
    await _source_prefix(source)
    queue = source_queue(source)
    watermark = await asyncio.to_thread(queue.meta_get, LIBRARY_MEDIA_WATERMARK_META)
    seen_gpx: dict[str, str] = dict(await asyncio.to_thread(queue.meta_get, GPX_SEEN_META, {}))
    started = time.time()
    failed_before = state.counts.failed
    stats = WalkStats()
    walk = scan_library_media(
        Path(source.path), should_stop=ctx.cancelled, now=started, stats=stats
    )
    read = partial(
        _read_slice,
        ctx,
        state,
        client,
        project_id,
        lock_key,
        policy,
        source.source_tag,
        queue,
        seen_gpx,
    )
    try:
        while page := await asyncio.to_thread(_take, walk, LISTING_PAGE):
            todo = await _unseen(ctx, project_id, page, watermark, seen_gpx)
            state.counts.unchanged += len(page) - len(todo)
            for start in range(0, len(todo), CHUNK):
                if (stop := await read(todo[start : start + CHUNK])) is not None:
                    return stop
            if not todo and (stop := await _interrupted(ctx, worked=False)) is not None:
                return stop
    finally:
        await asyncio.to_thread(walk.close)  # type: ignore[attr-defined]
    state.counts.failed += stats.unreadable_dirs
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
        lock_key = current_project_key()
        sources = [s for s in await list_sources() if s.backend == 'folder']
        for index in range(state.source_index, len(sources)):
            state.source_index = index
            if (
                stop := await _scan_source(
                    ctx, state, client, project_id, lock_key, policy, sources[index]
                )
            ) is not None:
                return stop
        state.source_index = len(sources)
        if (stop := await _relink(ctx, state, client, project_id, lock_key, sources)) is not None:
            return stop
    summary: dict[str, Any] = asdict(state.counts)
    if state.counts.unreadable:
        summary['notes'] = [
            f'{state.counts.unreadable} videos: {REFUSAL_WORDS[UNREADABLE]}',
        ]
    return JobResult(summary, with_errors=state.counts.failed > 0)

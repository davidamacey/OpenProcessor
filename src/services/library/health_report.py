"""The health report: a nightly check that lists what is lost or damaged and never repairs or deletes anything.

Four things are reported (``library_health_findings``, the kinds of :mod:`src.domain.health_words`):

* ``unknown_file``: a file in a watched folder that no photo and no ingest record holds (one still being copied in,
  modified within the folder scan's settle window, is worded as waiting to be imported);
* ``missing_original`` and ``root_unmounted``: an original the record names that is gone, or a whole folder that
  is not connected (one finding for the folder, never one per file);
* ``checksum_mismatch``: an original whose bytes no longer match the SHA-256 it was stored with;
* ``orphan_derived``: stored thumbnails or crops of a photo the library does not have.

The first two come from the source scan: :func:`record_scan_findings` runs at the end of the scan and only reads
what the scan already holds in memory (its listing and the photos it found gone), so no folder is walked twice.
The job ``library_health`` (:mod:`health_run`: the scan step first, then :func:`check_project`; one at a time per
library by its exclusive group) adds the rest,
inside the library's ``health_check_minutes``: the kept originals still in the store, the stored thumbnails
and crops with no photo, and the SHA-256 of the next ``health_check_share`` of the photos by ``checked_at``
(never-checked first), hashed by the Rust front. A run that reaches its limit stops, says so, and the next night
goes on from ``checked_at``. Every finding is an upsert on (kind, photo, path), so a second run adds none; a
finding a later run sees fixed gets ``resolved_at`` (a person's ``dismissed_at`` is a different fact and stays).

The report is read by :func:`read_report`; nothing is counted or hashed in a request.
Chapter 11 (backup) reuses the job as its verify step: its findings are a stable list with an id.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import datetime as dt
import math
import posixpath
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.clients.photo_path_keys import UnservablePathError, file_key
from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_health as repo
from src.db.repos.library_report import newest_result
from src.db.repos.photos import (
    keys_still_held,
    photo_keys_by_image_id,
    photo_names,
    photos_by_sha256,
)
from src.db.repos.projects import get_by_id
from src.db.session import project_tx
from src.domain import health_words
from src.domain.derived_keys import CROPS, IMAGE_ID, THUMBS, derived_dir
from src.domain.storage_keys import STORE_ROOT, make_key
from src.domain.video_codec import facts_of_streams, readable_size
from src.domain.wire_ids import to_wire
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_running import HealthFinding, HealthReport
from src.services.curation.bulk_ingest.folder_scan import SETTLE_S
from src.services.curation.bulk_ingest.limits import VIDEO_EXTENSIONS
from src.services.curation.bulk_ingest.sources import list_sources
from src.services.curation.bulk_ingest.walk import iter_image_paths
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.jobs.service import start_job
from src.services.library import settings
from src.services.library.metadata.scan import read_videos
from src.services.library.video.recheck import (
    requeue_outdated,
    requeue_refusable,
    start_motion_read,
    start_outdated_storyboards,
)
from src.services.library.video.register import UNREADABLE
from src.services.library.video.reopen import reopen_choice_refusals
from src.services.library.video.uploads import is_video
from src.services.rejections import rejection
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.photo_path import PhotoPathClient
    from src.services.curation.bulk_ingest.sources import IngestSource
    from src.tasks.runtime.context import JobContext

JOB_KIND: Final = 'library_health'
QUARANTINE_DIR: Final = '.op-quarantine'
"""The hidden folder an emptied trash moves folder originals into; its files are not unknown ones."""
VERSION_SEP: Final = '\x1f'
"""Separates a folder file's path from its ``mtime_ns:size`` in ``ingest_source_files.file_key``."""
BATCH: Final = 500
"""Rows per statement of the scan step and per read of the store's listings."""
HASH_BATCH: Final = 32
"""Files hashed per call of the front; with its 120 s read timeout this bounds the time past the limit."""
SORT_ID: Final = 'health_findings'
TOKEN_PREFIX: Final = 'finding:'
SECONDS_PER_MINUTE: Final = 60
THIRTY_DAYS: Final = dt.timedelta(days=30)
AREA_WORDS: Final = {THUMBS: 'thumbnails', CROPS: 'crops'}
NOT_FOUND: Final = 'not_found'


# --- the findings step of the source scan -----------------------------------------------------------


@dataclass
class MissingPhoto:
    photo_key: int
    key: str


@dataclass
class RootReading:
    """What the scan read of one folder source: its files no photo held and its photos with no file."""

    name: str
    prefix: str
    path: Path
    source_id: str
    unknown: set[str] = field(default_factory=set)
    missing: list[MissingPhoto] = field(default_factory=list)


def source_prefix(source: IngestSource) -> str | None:
    """The key prefix of a folder source (``source/<root name>/<folder path>/``); ``None`` for a folder
    outside every configured root."""
    try:
        return file_key(str(Path(source.path) / 'x')).removesuffix('x')
    except ValueError:
        return None


def _abs_path(root: RootReading, key: str) -> str:
    """The path as the ingest queue writes it (the walk's own path under the source's configured folder)."""
    return str(root.path / key[len(root.prefix) :])


def _stat_versions(paths: Sequence[str]) -> dict[str, tuple[str, float]]:
    """``(<path>\\x1f<mtime_ns>:<size>, mtime)`` of each file that can be read now (blocking); a file that cannot is
    left out."""
    found: dict[str, tuple[str, float]] = {}
    for path in paths:
        try:
            st = Path(path).stat()
        except OSError:
            continue
        found[path] = (f'{path}{VERSION_SEP}{st.st_mtime_ns}:{st.st_size}', st.st_mtime)
    return found


def _in_quarantine(key: str) -> bool:
    return f'/{QUARANTINE_DIR}/' in f'/{key}'


@dataclass(frozen=True)
class UnknownFile:
    """A file no photo and no ingest record holds; ``settling``: it was modified within the folder scan's settle
    window, so the scan leaves it for the next pass and it is about to be imported, not unknown."""

    key: str
    settling: bool
    refused: str | None = None
    """The refusal word of a video the library could not read as one (``video_unreadable``)."""


async def _unknown_files(
    ctx: JobContext, project: uuid.UUID, root: RootReading
) -> list[UnknownFile]:
    """The listed files of ``root`` that no photo holds (after the scan's repoints) and the ingest source has no
    record of: a file that repeats a stored photo, one ingest failed or skipped, or one waiting in the queue
    has a record and is not unknown; neither is anything in the quarantine folder. A file still being copied in
    (modified less than :data:`folder_scan.SETTLE_S` seconds ago, the scan's own test) is ``settling``."""
    candidates = sorted(k for k in root.unknown if not _in_quarantine(k))
    out: list[UnknownFile] = []
    now = time.time()
    for start in range(0, len(candidates), BATCH):
        chunk = candidates[start : start + BATCH]
        async with ctx.session() as session:
            held = await keys_still_held(session, project, chunk)
        chunk = [k for k in chunk if k not in held]
        versions = await asyncio.to_thread(_stat_versions, [_abs_path(root, k) for k in chunk])
        async with ctx.session() as session:
            known = await repo.ingest_known(
                session, root.source_id, [v for v, _ in versions.values()]
            )
        listed = [
            (k, found)
            for k in chunk
            if (found := versions.get(_abs_path(root, k))) and found[0] not in known
        ]
        videos = [
            (k, int(found[0].rsplit(':', 1)[1]))
            for k, found in listed
            if found[1] <= now - SETTLE_S and is_video(posixpath.splitext(k)[1])
        ]
        refused = await video_refusals(get_photo_path_client(), videos) if videos else {}
        out.extend(UnknownFile(k, found[1] > now - SETTLE_S, refused.get(k)) for k, found in listed)
    return out


async def video_refusals(
    client: PhotoPathClient, files: Sequence[tuple[str, int]]
) -> dict[str, str]:
    """The refusal word of each ``(file key, size)`` the library cannot read as a video: its streams give no
    picture size (no video track, no ``moov``, not a video at all), the test registration applies. A file the
    front could not read at all (an outage) says nothing; the next night looks again."""
    if not files:
        return {}
    reads = await read_videos(client, files)
    return {
        key: UNREADABLE
        for (key, size), read in zip(files, reads, strict=True)
        if not isinstance(read, PhotoPathError)
        and readable_size(facts_of_streams(read.tracks.streams, size)) is None
    }


def _list_videos(root_path: Path, should_stop: Callable[[], bool]) -> set[str]:
    """The keys of the video files under ``root_path`` (blocking): the source scan lists photos only, so a video the
    library refused is found by this walk."""
    keys: set[str] = set()
    for path in iter_image_paths(root_path, frozenset(VIDEO_EXTENSIONS), should_stop=should_stop):
        try:
            keys.add(file_key(str(path)))
        except UnservablePathError:
            continue
    return keys


async def _refused_videos(
    ctx: JobContext, project: uuid.UUID, root: RootReading, skip: set[str]
) -> list[UnknownFile]:
    """The video files of ``root`` no photo holds and the library cannot read as a video (registration refuses
    them, ``video_unreadable``), whatever extensions the folder source lists and whether or not the ingest queue
    has a record of them. A video that reads is not listed: the media scan registers it. ``skip``: keys already
    found unknown."""
    listing = await asyncio.to_thread(_list_videos, root.path, ctx.cancelled)
    candidates = sorted(k for k in listing if not _in_quarantine(k) and k not in skip)
    out: list[UnknownFile] = []
    now = time.time()
    for start in range(0, len(candidates), BATCH):
        chunk = candidates[start : start + BATCH]
        async with ctx.session() as session:
            held = await keys_still_held(session, project, chunk)
        chunk = [k for k in chunk if k not in held]
        stats = await asyncio.to_thread(_stat_versions, [_abs_path(root, k) for k in chunk])
        settled = [
            (k, int(found[0].rsplit(':', 1)[1]))
            for k in chunk
            if (found := stats.get(_abs_path(root, k))) and found[1] <= now - SETTLE_S
        ]
        refused = await video_refusals(get_photo_path_client(), settled) if settled else {}
        out.extend(UnknownFile(k, False, word) for k, word in refused.items())
    return out


def _name_of(key: str) -> dict[str, Any]:
    return {health_words.DETAIL_NAME: health_words.file_name(key)}


def _unknown_finding(file: UnknownFile) -> repo.NewFinding:
    detail = _name_of(file.key)
    if file.settling:
        detail[health_words.DETAIL_WAITING] = True
    elif file.refused is not None:
        detail[health_words.DETAIL_REFUSED] = file.refused
    return repo.NewFinding('unknown_file', file.key, None, detail)


async def _upsert_all(
    ctx: JobContext, project: uuid.UUID, findings: Sequence[repo.NewFinding]
) -> None:
    for start in range(0, len(findings), BATCH):
        async with ctx.session() as session:
            await repo.upsert_findings(
                session, project, ctx.job_id, findings[start : start + BATCH]
            )


async def record_scan_findings(
    ctx: JobContext,
    project: uuid.UUID,
    readings: Sequence[RootReading],
    unmounted: Sequence[str],
) -> None:
    """The findings of a finished source scan; only reads what the scan found, writes only findings.

    Each root the scan read: its unknown files and its missing photos are recorded, and the open findings of
    that root the scan no longer sees are marked resolved. A root the scan could not reach becomes one
    ``root_unmounted`` finding and its files are left as they are (never every file missing); a root read
    again resolves its old ``root_unmounted`` finding.
    """
    for root in readings:
        unknown = await _unknown_files(ctx, project, root)
        unknown += await _refused_videos(ctx, project, root, {f.key for f in unknown})
        await _upsert_all(
            ctx,
            project,
            [_unknown_finding(f) for f in unknown]
            + [
                repo.NewFinding(
                    'missing_original',
                    m.key,
                    m.photo_key,
                    {**_name_of(m.key), health_words.DETAIL_WHERE: health_words.FOLDER},
                )
                for m in root.missing
            ],
        )
        async with ctx.session() as session:
            for kind in ('unknown_file', 'missing_original'):
                await repo.resolve_unseen(session, project, kind, root.prefix, ctx.job_id)
    async with ctx.session() as session:
        await repo.resolve_paths(session, project, 'root_unmounted', [r.name for r in readings])
    await _upsert_all(
        ctx, project, [repo.NewFinding('root_unmounted', n, None, {'name': n}) for n in unmounted]
    )


# --- the nightly job ----------------------------------------------------------------------------------


class Deadline:
    """The run's time limit; the clock is a parameter so a test can move it."""

    def __init__(self, minutes: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._end = clock() + minutes * SECONDS_PER_MINUTE

    def reached(self) -> bool:
        return self._clock() >= self._end


@dataclass
class Tally:
    """What one run did; ``stopped`` is true when a step did not finish because the limit was reached."""

    checked: int = 0
    missing: int = 0
    changed: int = 0
    orphans: int = 0
    unreadable: int = 0
    stopped: bool = False


def _where(storage_key: str) -> str:
    return health_words.STORE if storage_key.startswith(f'{STORE_ROOT}/') else health_words.FOLDER


def _missing(photo_key: int, storage_key: str, name: str | None) -> repo.NewFinding:
    detail = {
        health_words.DETAIL_NAME: health_words.file_name(name or storage_key),
        health_words.DETAIL_WHERE: _where(storage_key),
    }
    return repo.NewFinding('missing_original', storage_key, photo_key, detail)


async def _check_uploaded(
    ctx: JobContext,
    client: PhotoPathClient,
    project: uuid.UUID,
    project_key: int,
    deadline: Deadline,
    tally: Tally,
) -> None:
    """The kept originals: each one the store no longer holds is a finding, each one it holds closes an old one."""
    after = 0
    while True:
        if deadline.reached() or ctx.cancelled():
            tally.stopped = True
            return
        async with ctx.session() as session:
            page = await repo.uploaded_page(session, project, after, BATCH)
        if not page:
            return
        after = page[-1].photo_key
        keys = sorted({p.storage_key for p in page})
        present = dict(zip(keys, await client.originals_present(project_key, keys), strict=True))
        gone = [p for p in page if present[p.storage_key] is False]
        back = [p.photo_key for p in page if present[p.storage_key] is True]
        tally.unreadable += sum(isinstance(v, PhotoPathError) for v in present.values())
        tally.missing += len(gone)
        await _upsert_all(
            ctx, project, [_missing(p.photo_key, p.storage_key, p.source_identifier) for p in gone]
        )
        async with ctx.session() as session:
            await repo.resolve_for_photos(session, project, ['missing_original'], back)


async def _check_derived(
    ctx: JobContext,
    store: Any,
    project: uuid.UUID,
    project_key: int,
    deadline: Deadline,
    tally: Tally,
) -> None:
    """Stored thumbnails and crops are one folder per photo wire id; a folder whose id no photo has is a finding."""
    for area in (THUMBS, CROPS):
        folder = make_key(STORE_ROOT, *derived_dir(project_key).split('/'), area)
        names = await asyncio.to_thread(store.list_folders, folder)
        ids = sorted(n for n in names if IMAGE_ID.fullmatch(n))
        for start in range(0, len(ids), BATCH):
            if deadline.reached() or ctx.cancelled():
                tally.stopped = True
                return
            chunk = ids[start : start + BATCH]
            async with ctx.session() as session:
                held = await photo_keys_by_image_id(session, project, chunk)
            orphans = [i for i in chunk if i not in held]
            tally.orphans += len(orphans)
            await _upsert_all(
                ctx,
                project,
                [
                    repo.NewFinding(
                        'orphan_derived',
                        f'{area}/{i}',
                        None,
                        {
                            health_words.DETAIL_NAME: i[:8],
                            health_words.DETAIL_AREA: AREA_WORDS[area],
                        },
                    )
                    for i in orphans
                ],
            )
    async with ctx.session() as session:
        await repo.resolve_unseen(session, project, 'orphan_derived', '', ctx.job_id)


async def _unmounted_prefixes(ctx: JobContext, project: uuid.UUID) -> list[str]:
    """The key prefixes of the folder sources the last scan found not connected (their open
    ``root_unmounted`` findings): a photo under one is not asked of the front, whose answer for a folder
    that is not there is ``not_found`` for every file."""
    async with ctx.session() as session:
        names = set(await repo.open_paths(session, project, 'root_unmounted'))
    if not names:
        return []
    prefixes = (
        source_prefix(s) for s in await list_sources() if s.backend == 'folder' and s.name in names
    )
    return [p for p in prefixes if p is not None]


async def _changed_findings(
    ctx: JobContext, project: uuid.UUID, changed: Sequence[tuple[repo.CheckPhoto, str]]
) -> list[repo.NewFinding]:
    """A ``checksum_mismatch`` finding for each photo whose file now hashes to ``found``. When another photo of the
    library holds exactly those bytes the file was overwritten with that photo's picture (a conflict: nothing is
    merged or trashed, a person decides), and the finding names that photo."""
    if not changed:
        return []
    found_hash = {photo.photo_key: bytes.fromhex(found) for photo, found in changed}
    async with ctx.session() as session:
        holders = await photos_by_sha256(session, project, found_hash.values())
        elsewhere = {
            key: holders[sha][0]
            for key, sha in found_hash.items()
            if sha in holders and holders[sha][0] != key
        }
        names = await photo_names(session, project, elsewhere.values())
    out: list[repo.NewFinding] = []
    for photo, found in changed:
        detail: dict[str, Any] = {
            health_words.DETAIL_NAME: health_words.file_name(
                photo.source_identifier or photo.storage_key
            ),
            health_words.DETAIL_EXPECTED: health_words.short_hash(photo.content_sha256),
            health_words.DETAIL_FOUND: health_words.short_hash(found),
        }
        if (other := elsewhere.get(photo.photo_key)) is not None and other in names:
            identifier, storage_key = names[other]
            detail[health_words.DETAIL_SAME_AS] = health_words.file_name(identifier or storage_key)
        out.append(repo.NewFinding('checksum_mismatch', photo.storage_key, photo.photo_key, detail))
    return out


async def _check_content(
    ctx: JobContext,
    client: PhotoPathClient,
    project: uuid.UUID,
    share: float,
    deadline: Deadline,
    tally: Tally,
    unmounted: Sequence[str] = (),
) -> None:
    """Hash the next ``share`` of the photos, the longest unchecked first, and compare with the stored SHA-256.
    A photo under an ``unmounted`` folder is not read at all and stays unchecked (its one finding is the
    folder's, not a file's); it is checked once the scan sees the folder again."""
    async with ctx.session() as session:
        total = await repo.photo_count(session, project)
    want = math.ceil(total * share)
    skip: list[int] = []
    while tally.checked < want:
        if deadline.reached() or ctx.cancelled():
            tally.stopped = True
            return
        async with ctx.session() as session:
            batch = await repo.next_to_check(
                session, project, skip, min(HASH_BATCH, want - tally.checked), away=unmounted
            )
        if not batch:
            return
        answers = await client.fingerprint([p.storage_key for p in batch])
        findings: list[repo.NewFinding] = []
        changed: list[tuple[repo.CheckPhoto, str]] = []
        sound: list[int] = []
        done: dict[int, bytes | None] = {}
        for photo, answer in zip(batch, answers, strict=True):
            if isinstance(answer, PhotoPathError):
                if answer.kind != NOT_FOUND:
                    skip.append(photo.photo_key)
                    tally.unreadable += 1
                    continue
                findings.append(
                    _missing(photo.photo_key, photo.storage_key, photo.source_identifier)
                )
                tally.missing += 1
            elif photo.content_sha256 is not None and answer.sha256 != photo.content_sha256.hex():
                changed.append((photo, answer.sha256))
                tally.changed += 1
            else:
                sound.append(photo.photo_key)
            done[photo.photo_key] = photo.content_sha256
        findings += await _changed_findings(ctx, project, changed)
        async with ctx.session() as session:
            await repo.upsert_findings_if_current(session, project, ctx.job_id, findings, done)
        async with ctx.session() as session:
            await repo.resolve_for_photos(
                session, project, ['missing_original', 'checksum_mismatch'], sound
            )
            await repo.mark_checked_if_current(session, project, done)
        tally.checked += len(done)
        await ctx.progress(tally.checked, want, 'checksums', {'checked': tally.checked})


async def check_library(
    ctx: JobContext,
    client: PhotoPathClient,
    store: Any,
    project: uuid.UUID,
    *,
    project_key: int,
    minutes: int,
    share: float,
    clock: Callable[[], float] = time.monotonic,
    unmounted: Sequence[str] = (),
) -> JobResult:
    """One run of the check inside ``minutes``. The cheap steps come first, so the limit can only cut short
    the hashing, which the next night continues from ``checked_at``."""
    deadline = Deadline(minutes, clock)
    tally = Tally()
    await _check_uploaded(ctx, client, project, project_key, deadline, tally)
    await _check_derived(ctx, store, project, project_key, deadline, tally)

    def stop() -> bool:
        return deadline.reached() or ctx.cancelled()

    await requeue_refusable(ctx, project, should_stop=stop)
    await requeue_outdated(ctx, project, should_stop=stop)
    await reopen_choice_refusals(ctx, project, should_stop=stop)
    await start_outdated_storyboards(ctx, project, should_stop=stop)
    await start_motion_read(ctx, project)
    await _check_content(ctx, client, project, share, deadline, tally, unmounted)
    if ctx.cancelled():
        return JobResult({'cancelled': True})
    async with ctx.session() as session:
        total = await repo.photo_count(session, project)
        recent = await repo.checked_since(session, project, dt.datetime.now(dt.UTC) - THIRTY_DAYS)
    return JobResult(
        {
            'finished_at': dt.datetime.now(dt.UTC).isoformat().replace('+00:00', 'Z'),
            'stopped_at_limit': tally.stopped,
            'checked': tally.checked,
            'missing': tally.missing,
            'changed': tally.changed,
            'orphans': tally.orphans,
            'unreadable': tally.unreadable,
            'checked_share_30d': round(recent / total, 4) if total else 0.0,
        }
    )


async def check_project(ctx: JobContext, project: uuid.UUID) -> JobResult:
    """The checks of ``library_health`` for the bound ``project`` (after the scan step, see :mod:`health_run`)."""
    async with ctx.session() as session:
        values = await settings.read_values(session, project)
        record = await get_by_id(session, project)
    if record is None:
        msg = f'project {project} is gone'
        raise LookupError(msg)
    return await check_library(
        ctx,
        get_photo_path_client(),
        build_rooted_store(storage_root_paths()),
        project,
        project_key=record.lock_key,
        minutes=values.health_check_minutes,
        share=values.health_check_share,
        unmounted=await _unmounted_prefixes(ctx, project),
    )


# --- what a request reads -------------------------------------------------------------------------------


def finding_id(finding_key: int) -> str:
    """The wire id of a finding: an opaque token (the table has no public id; a key is never a wire field)."""
    return base64.urlsafe_b64encode(f'{TOKEN_PREFIX}{finding_key}'.encode()).decode().rstrip('=')


def finding_key_of(token: str) -> int:
    """The key behind a wire id; a token this build did not make is a 404."""
    try:
        raw = base64.urlsafe_b64decode(token + '=' * (-len(token) % 4)).decode()
        if raw.startswith(TOKEN_PREFIX):
            return int(raw[len(TOKEN_PREFIX) :])
    except (binascii.Error, ValueError):
        pass
    raise rejection(404, 'not_found', 'no such finding in this library')


def _iso(moment: dt.datetime) -> str:
    return moment.astimezone(dt.UTC).isoformat().replace('+00:00', 'Z')


def _wire(row: repo.FindingRow) -> HealthFinding:
    resolved = row.resolved_at is not None
    closed = row.resolved_at or row.dismissed_at
    return HealthFinding(
        finding_id=finding_id(row.finding_key),
        kind=row.kind,
        kind_label=health_words.kind_label(row.kind),
        state='resolved' if resolved else 'dismissed' if row.dismissed_at else 'open',
        sentence=health_words.sentence_of(row.kind, row.path, row.detail),
        image_id=None if row.image_id is None else to_wire(row.image_id),
        path=row.path,
        refusal=health_words.refusal_of(row.detail),
        found_at=_iso(row.found_at),
        closed_at=None if closed is None else _iso(closed),
    )


def _after(cursor: str | None) -> int | None:
    if cursor is None:
        return None
    try:
        return int(decode_cursor(cursor, sort_id=SORT_ID)[0])
    except (IndexError, TypeError, ValueError) as exc:
        msg = 'cursor is not one the health report served'
        raise CursorError(msg) from exc


async def read_report(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    everything: bool,
    cursor: str | None,
    limit: int,
) -> HealthReport:
    """``GET {L}/health_report``: the open findings, or with ``everything`` also the dismissed and resolved ones,
    newest first, with the last run's facts.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    after = _after(cursor)
    async with project_tx(session, project):
        rows = await repo.findings_page(
            session, project, everything=everything, after=after, limit=limit + 1
        )
        open_n, open_capped = await repo.count_findings(session, project, closed=False)
        closed_n, closed_capped = (
            await repo.count_findings(session, project, closed=True) if everything else (0, False)
        )
        last = await newest_result(session, project, JOB_KIND) or {}
    page = rows[:limit]
    total = min(open_n + closed_n, repo.COUNT_CAP)
    return HealthReport(
        findings=[_wire(r) for r in page],
        next_cursor=encode_cursor(SORT_ID, [page[-1].finding_key]) if len(rows) > limit else None,
        total=total,
        total_capped=open_capped or closed_capped or open_n + closed_n > repo.COUNT_CAP,
        last_run_at=last.get('finished_at'),
        stopped_at_limit=bool(last.get('stopped_at_limit')),
        checked_share_30d=float(last.get('checked_share_30d', 0.0)),
        sentence=health_words.report_sentence(
            open_n, capped=open_capped, ever_run='finished_at' in last
        ),
    )


async def set_dismissed(
    session: AsyncSession, project: uuid.UUID, token: str, *, dismissed: bool, limit: int
) -> HealthReport:
    """``POST {L}/health_report/{finding_id}/dismiss``: hide a finding or (``dismissed`` false) show it again;
    the answer is the open list as it reads now. A finding of another library is a 404, as is an unknown one."""
    async with project_tx(session, project):
        found = await repo.set_dismissed(session, project, finding_key_of(token), dismissed)
    if not found:
        raise rejection(404, 'not_found', 'no such finding in this library')
    return await read_report(session, project, everything=False, cursor=None, limit=limit)


async def start_run(session: AsyncSession, project: uuid.UUID) -> JobRefWire:
    """``POST {L}/health_report/run``: start the check now; while one runs, answer that job instead."""
    label = 'Health check'
    try:
        started = await start_job(session, JOB_KIND, project, params={}, requested_by='api')
    except RequestRejectedError as exc:
        active = exc.detail.get('active_job_id') if isinstance(exc.detail, dict) else None
        busy = isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy'
        if not busy or not active:
            raise
        return JobRefWire(kind=JOB_KIND, kind_label=label, id=str(active), label=label)
    return JobRefWire(kind=JOB_KIND, kind_label=label, id=str(started.job.id), label=label)

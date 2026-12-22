"""A selection of photos as one zip with its sidecars, and what it says about where the photos were taken.

``POST {L}/exports/zip/estimate`` serves the location choices under the library's location policy and the
size of the zip before anything starts. ``POST {L}/exports/zip`` checks the same limits (at most
:data:`~src.domain.export_words.ZIP_MAX_PHOTOS` photos or :data:`~src.domain.export_words.ZIP_MAX_BYTES`
bytes), refuses a location choice the policy does not allow, and starts the job ``library_zip`` (one at a
time per library, its exclusive group). The id the job reference carries is the export id:
``GET {L}/exports/{export_id}`` and ``GET {L}/exports/{export_id}/file`` take the job's id.

The job (:mod:`src.services.library.zip_job`) writes the zip under the store's ``exports`` kind. The zip
lasts :data:`~src.domain.export_words.ZIP_KEEP_HOURS` hours: past that the status answers ``expired``,
the file route answers 410, and the expiry tick (:func:`expire_files`) removes the file.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.clients.photo_path import get_photo_path_client
from src.clients.storage.roots import RootedStore, RootNotConfiguredError, build_rooted_store
from src.config.project_context import current_project
from src.config.storage import storage_root_paths
from src.core.store_response import content_disposition
from src.db.repos import jobs as jobs_repo, library_zip as repo, settings as settings_repo
from src.db.session import async_session_factory, project_tx
from src.domain import export_words as words, job_states
from src.domain.storage_keys import store_kind_key
from src.domain.stored_file import StoredFile
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_tidy import (
    ZipChoice,
    ZipEstimate,
    ZipEstimateRequest,
    ZipExport,
    ZipExportRequest,
)
from src.services.curation.location_policy_store import read_location_policy
from src.services.jobs.service import start_job
from src.services.library import query, zip_redaction
from src.services.library.annotations import selection_scope
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_organise import LibrarySelection

JOB_KIND: Final = 'library_zip'
JOB_LABEL: Final = 'Zip of your photos'
ZIP_DIR: Final = 'library_zip'
"""The folder of the zips below the project's exports folder."""
WORK_DIR: Final = 'library_zip_work'
"""The folder of the copies a running job makes (a rewritten photo, a sidecar), below the exports folder."""
_MEDIA_TYPE: Final = 'application/zip'


def zip_key(project_key: int, export_id: uuid.UUID | str) -> str:
    """``store/projects/<key>/derived/exports/library_zip/<export id>.zip``."""
    return store_kind_key(str(project_key), 'exports', ZIP_DIR, f'{export_id}.zip')


def part_key(project_key: int, export_id: uuid.UUID | str) -> str:
    """The file the job writes before it is whole: the same folder, ``.part`` after the name."""
    return f'{zip_key(project_key, export_id)}.part'


def work_prefix(project_key: int, export_id: uuid.UUID | str) -> str:
    return store_kind_key(str(project_key), 'exports', WORK_DIR, str(export_id))


@dataclass(frozen=True)
class Measured:
    """The photos of a selection that a zip can take: their keys, count and bytes; ``capped`` when the
    walk stopped above :data:`~src.domain.export_words.ZIP_MAX_PHOTOS` photos (no size is then known)."""

    keys: frozenset[int]
    n: int
    size_bytes: int
    capped: bool

    @property
    def over(self) -> bool:
        return self.capped or self.n > words.ZIP_MAX_PHOTOS or self.size_bytes > words.ZIP_MAX_BYTES

    @property
    def refusal(self) -> str | None:
        if not self.over:
            return None
        return words.too_many_sentence(self.n, self.size_bytes, capped=self.capped)


async def measure(
    session: AsyncSession,
    project: uuid.UUID,
    parts: Sequence[LibrarySelection],
    *,
    watermark: int | None = None,
) -> Measured:
    """Walk the parts (each in chunks, the walk stops above the photo cap) and total the photos that are
    not in the trash. The session is inside ``project_tx``."""
    keys: set[int] = set()
    capped = False
    for part in parts:
        scope = await selection_scope(session, project, part)
        async for chunk in query.resolve_selection(session, scope, part, watermark=watermark):
            keys.update(chunk.photo_keys)
            if len(keys) > words.ZIP_MAX_PHOTOS:
                capped = True
                break
        if capped:
            break
    if capped:
        return Measured(frozenset(), words.ZIP_MAX_PHOTOS + 1, 0, capped=True)
    found = await repo.totals(session, project, keys)
    return Measured(frozenset(keys), found.n, found.size_bytes, capped=False)


def choices_for(policy: str) -> list[ZipChoice]:
    """The four location choices with whether ``policy`` allows each.

    Raises:
        ValueError: ``policy`` is not a location policy (never offered, never let through).
    """
    allowed = words.allowed_values(policy)
    return [
        ZipChoice(
            value=w.value,
            label=w.label,
            help=w.help,
            allowed=w.value in allowed,
            reason=None if w.value in allowed else words.NOT_ALLOWED_BY_POLICY,
        )
        for w in words.LOCATION_WORDS
    ]


async def _policy() -> str:
    policy, _revision = await read_location_policy(fresh=True)
    try:
        words.allowed_values(policy)
    except ValueError:
        raise rejection(
            503, 'rules_unreadable', "the library's location policy could not be read"
        ) from None
    return policy


async def estimate(
    session: AsyncSession, project: uuid.UUID, body: ZipEstimateRequest
) -> ZipEstimate:
    """``POST {L}/exports/zip/estimate``: the choices the policy allows and the size of the zip."""
    policy = await _policy()
    async with project_tx(session, project):
        measured = await measure(session, project, body.parts)
    return ZipEstimate(
        choices=choices_for(policy),
        n_photos=measured.n,
        n_photos_capped=measured.capped,
        size_bytes=measured.size_bytes,
        refusal=measured.refusal,
        sentence=measured.refusal or words.estimate_sentence(measured.n, measured.size_bytes),
    )


async def start_zip(
    session: AsyncSession, project: uuid.UUID, body: ZipExportRequest
) -> JobRefWire:
    """``POST {L}/exports/zip``: refuse a choice the policy does not allow and a selection over the limits,
    else start the job and answer its reference (its id is the export id). A zip already being made in
    this library answers 409 ``job_busy`` with the running job's id; one that holds a video whose covered copy is
    not ready answers 409 ``zip_redaction_pending`` with ``Retry-After`` and starts the burns."""
    policy = await _policy()
    if body.location not in words.allowed_values(policy):
        raise rejection(
            422, 'zip_location_not_allowed', words.NOT_ALLOWED_BY_POLICY, location=body.location
        )
    async with project_tx(session, project):
        watermark = await query.selection_watermark(session, project)
        measured = await measure(session, project, body.parts, watermark=watermark)
    if measured.refusal is not None:
        raise rejection(422, 'zip_too_large', measured.refusal)
    if measured.n == 0:
        raise rejection(422, 'zip_empty', words.estimate_sentence(0, 0))
    await zip_redaction.refuse_while_pending(
        project, sorted(measured.keys), 'export', original_video=body.location == words.KEEP
    )
    started = await start_job(
        session,
        JOB_KIND,
        project,
        params={
            'parts': [p.model_dump(mode='json') for p in body.parts],
            'location': body.location,
            'sidecars': body.sidecars,
            'embed_tags': body.embed_tags,
            'raw_sidecars': body.raw_sidecars,
            'max_key': watermark,
            'n_photos': measured.n,
        },
        requested_by='api',
    )
    return JobRefWire(kind=JOB_KIND, kind_label=JOB_LABEL, id=str(started.job.id), label=JOB_LABEL)


def _store() -> RootedStore:
    return build_rooted_store(storage_root_paths())


def _file_present(key: str) -> bool:
    """Whether the zip is in the store (blocking: a bucket asks the network)."""
    try:
        return _store().exists(key)
    except RootNotConfiguredError:
        return False


def _iso(moment: dt.datetime) -> str:
    return moment.astimezone(dt.UTC).isoformat().replace('+00:00', 'Z')


async def _job(session: AsyncSession, project: uuid.UUID, export_id: str) -> jobs_repo.JobRow:
    wanted = parse_dashed(export_id)
    if wanted is None:
        raise rejection(404, 'export_not_found', 'There is no such zip.')
    async with project_tx(session, project):
        row = await session.run_sync(lambda sync: jobs_repo.get(sync, wanted, project))
    if row is None or row.kind != JOB_KIND:
        raise rejection(404, 'export_not_found', 'There is no such zip.')
    return row


async def _refuse_disallowed(
    session: AsyncSession, project: uuid.UUID, row: jobs_repo.JobRow
) -> None:
    """410 ``zip_expired`` when the library's location policy no longer allows what the zip was built with:
    one made or still being written before the policy was tightened may hold exact positions."""
    async with project_tx(session, project):
        policy = await settings_repo.location_policy_in(session, project)
    if (row.params or {}).get('location') not in words.allowed_values(policy):
        raise rejection(410, 'zip_expired', words.NOT_ALLOWED_BY_POLICY)


async def _ready_key(row: jobs_repo.JobRow, now: dt.datetime) -> str | None:
    """The key of the zip of a finished job that is still there and not past its time, else ``None``."""
    if row.status not in {job_states.COMPLETED, job_states.COMPLETED_WITH_ERRORS}:
        return None
    key = (row.result or {}).get('key')
    if not isinstance(key, str) or row.finished_at is None:
        return None
    if now >= row.finished_at + dt.timedelta(hours=words.ZIP_KEEP_HOURS):
        return None
    return key if await asyncio.to_thread(_file_present, key) else None


async def read_export(
    session: AsyncSession, project: uuid.UUID, export_id: str, *, now: dt.datetime | None = None
) -> ZipExport:
    """``GET {L}/exports/{export_id}``: the state, the photos written so far, the size and expiry."""
    at = dt.datetime.now(dt.UTC) if now is None else now
    row = await _job(session, project, export_id)
    await _refuse_disallowed(session, project, row)
    params, result = row.params or {}, row.result or {}
    finished = row.status in {job_states.COMPLETED, job_states.COMPLETED_WITH_ERRORS}
    ready = await _ready_key(row, at)
    state = 'expired' if finished and ready is None else row.status
    n_photos = int(params.get('n_photos', 0))
    done = int((row.progress or {}).get('done', 0))
    left_out = int(result.get('left_out', 0))
    expires = (
        row.finished_at + dt.timedelta(hours=words.ZIP_KEEP_HOURS)
        if finished and row.finished_at is not None
        else None
    )
    slug = current_project().record.slug
    return ZipExport(
        export_id=str(row.id),
        state=state,
        state_label=words.STATE_LABELS.get(state, state),
        n_photos=n_photos,
        progress_photos=n_photos if finished else done,
        location=params.get('location', 'keep'),
        sidecars=bool(params.get('sidecars', False)),
        size_bytes=int(result['size_bytes'])
        if ready is not None and 'size_bytes' in result
        else None,
        created_at=_iso(row.created_at),
        expires_at=None if expires is None else _iso(expires),
        file_url=None
        if ready is None
        else f'/curation/projects/{slug}/library/exports/{row.id}/file',
        sentence=words.state_sentence(
            state,
            n_photos=n_photos,
            progress_photos=done,
            left_out=left_out,
            size_bytes=result.get('size_bytes'),
            videos_pending=int(result.get('video_redaction_pending', 0)),
        ),
    )


async def export_file(
    session: AsyncSession, project: uuid.UUID, export_id: str, *, now: dt.datetime | None = None
) -> StoredFile:
    """``GET {L}/exports/{export_id}/file``: the zip as a stored file the front sends. 404 while the job has
    no file yet, 410 ``zip_expired`` once it is past its time or removed."""
    at = dt.datetime.now(dt.UTC) if now is None else now
    row = await _job(session, project, export_id)
    await _refuse_disallowed(session, project, row)
    ready = await _ready_key(row, at)
    if ready is not None:
        name = f'photos-{(row.finished_at or at).date().isoformat()}.zip'
        return StoredFile(
            ready,
            _MEDIA_TYPE,
            {'content-disposition': content_disposition(name), 'cache-control': 'no-store'},
        )
    if row.status in {job_states.COMPLETED, job_states.COMPLETED_WITH_ERRORS}:
        raise rejection(
            410,
            'zip_expired',
            words.state_sentence('expired', n_photos=0, progress_photos=0, left_out=0),
        )
    raise rejection(404, 'export_not_found', 'The zip is not written yet.')


def expire_files(project_key: int, now_s: float, *, store: RootedStore | None = None) -> int:
    """Remove the files of a project's zips (and the copies a job left behind) older than
    :data:`~src.domain.export_words.ZIP_KEEP_HOURS` hours; returns how many. Blocking."""
    held = _store() if store is None else store
    limit = now_s - words.ZIP_KEEP_HOURS * 3600
    removed = 0
    for folder in (ZIP_DIR, WORK_DIR):
        prefix = store_kind_key(str(project_key), 'exports', folder)
        for key in held.list_prefix(prefix):
            try:
                if held.stat(key).mtime < limit:
                    removed += held.delete_prefix(key)
            except FileNotFoundError:
                continue
    return removed


def derived_paths(job_ids: Sequence[uuid.UUID]) -> list[str]:
    """The zip file of each job (a library's export or a share's) and the part file it writes first, relative
    to the project's derived folder (the form ``forget_derived`` takes)."""
    return [
        path
        for job_id in job_ids
        for path in (f'exports/{ZIP_DIR}/{job_id}.zip', f'exports/{ZIP_DIR}/{job_id}.zip.part')
    ]


async def delete_files(project: uuid.UUID, project_key: int) -> int:
    """Remove the files of every export zip of the library through the Rust front; how many it removed."""
    async with async_session_factory()() as session, project_tx(session, project):
        found = await repo.library_zip_jobs(session, project)
    if not found:
        return 0
    return await get_photo_path_client().forget_derived(project_key, paths=derived_paths(found))


def result_of(
    key: str,
    size: int,
    n_photos: int,
    left_out: int,
    *,
    photo_keys: Sequence[int] | None = None,
    video_pending: int = 0,
) -> dict[str, Any]:
    """What a finished job keeps: the zip's key and size, the photos in it and those left out. A share's zip
    also keeps the keys of the photos it holds (``photo_keys``), which its withdrawal rule reads. Videos whose
    covered copy was not ready when the job began are counted in ``video_redaction_pending`` (only when there are any)."""
    result: dict[str, Any] = {
        'key': key,
        'size_bytes': size,
        'n_photos': n_photos,
        'left_out': left_out,
    }
    if photo_keys is not None:
        result['photo_keys'] = list(photo_keys)
    if video_pending:
        result['video_redaction_pending'] = video_pending
    return result

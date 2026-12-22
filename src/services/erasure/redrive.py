"""Finish, or mark as failed, an erasure whose job stopped.

The rows of an erased photo are deleted first; its copies in other projects and its files follow from
the entries on the job's ``erasure_jobs`` row. A job that stops in between leaves the row ``running``.
Its failing run settles it (:func:`settle_job`); the reaper and a hard kill bypass that, so the daily
trash tick settles the rows of ended jobs too (:func:`tick_project`) and, while a row still holds files,
starts job ``library_erasure`` with subject ``redrive`` (:func:`run`), which runs on a worker that may
write the store. That job erases nothing the stopped job had not erased: it removes the pending files
and, only for a row whose erasure reached copies, the copies of the photos already erased, acting as the
person the row names. A photo the project holds again (added anew since) keeps its files and its
copies: those entries are dropped, never acted on.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import logging
import socket
import uuid
from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from src.core.exceptions import RequestRejectedError
from src.db.repos import erasure as repo, erasure_redrive as redrive_repo, privacy_purges
from src.db.session import async_session_factory, bind_user_actor, deployment_tx
from src.domain.sidecar_tags import SIDECARS_DIR, SOURCE_PREFIX, XMP_SUFFIX
from src.services.erasure import copies, files, runner
from src.services.erasure.pending import clear_in
from src.services.periodic.runner import start_job_or_busy


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.erasure import JobRow
    from src.db.repos.projects import ProjectRow

logger = logging.getLogger(__name__)

KIND = 'library_erasure'
ROWS_PER_RUN = 1_000
# The front, the store, the database and a malformed entry: what one row's files can fail with.
_ROW_ERRORS = (
    RuntimeError,
    OSError,
    ValueError,
    LookupError,
    SQLAlchemyError,
    RequestRejectedError,
)
_REASON = (
    'the erasure runner finishes what a stopped erasure left, copies in other projects included'
)
_AUDIT_KINDS = {
    'photo': ('photos', runner.PHOTO_COUNTS),
    'person': ('person', runner.PERSON_COUNTS),
    'plate_text': ('plate_text', ()),
    'faces_all': ('faces', ()),
    'text_all': ('ocr', ()),
    'project': ('project', ()),
}


async def _settle(session: AsyncSession, rows: list[redrive_repo.DeadRow]) -> int:
    """The counts-only audit row of each kind of subject, flagged ``failed``, then the rows to
    ``failed``. A purge removes in committed chunks, so the audit says how far it got."""
    for subject_kind in sorted({r.subject_kind for r in rows}):
        kind, names = _AUDIT_KINDS[subject_kind]
        totals = dict.fromkeys(names, 0)
        for row in rows:
            if row.subject_kind == subject_kind:
                for name, n in row.counts.items():
                    totals[name] = totals.get(name, 0) + int(n)
        await privacy_purges.record(
            session,
            kind,
            {**totals, 'failed': 1},
            actor=runner.ACTOR,
            host=socket.gethostname(),
        )
    if rows:
        await redrive_repo.settle_rows(session, [r.id for r in rows])
    return len(rows)


async def settle_job(job_id: uuid.UUID) -> int:
    """Settle the rows the failing run of ``job_id`` still holds; how many."""
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        return await _settle(session, await redrive_repo.lock_running_rows_of_job(session, job_id))


async def settle_job_logged(job_id: uuid.UUID) -> None:
    """:func:`settle_job` for a run that is already raising: a database that is down is logged and
    never replaces the run's own failure; the tick settles the rows later."""
    try:
        await settle_job(job_id)
    except (SQLAlchemyError, OSError):
        logger.exception('erasure_settle_failed job_id=%s', job_id)


async def tick_project(project_id: uuid.UUID) -> None:
    """Settle the project's dead rows and, when a row still holds files, start the job that removes
    them. One start per hour; a live erasure of the project leaves it for the next tick."""
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        await _settle(session, await redrive_repo.lock_dead_rows(session, project_id))
        left = await redrive_repo.rows_with_work_left(session, project_id, 1)
    if left:
        hour = dt.datetime.now(dt.UTC).strftime('%Y-%m-%dT%H')
        await start_job_or_busy(
            project_id, KIND, f'{KIND}:redrive:{project_id}:{hour}', params={'subject': 'redrive'}
        )


def _sidecar_source(path: str) -> str:
    """The key of the photo a ``sidecar:`` entry was made from (the reverse of ``sidecar_relative``)."""
    return SOURCE_PREFIX + path.removeprefix(f'{SIDECARS_DIR}/').removesuffix(XMP_SUFFIX)


async def _drop_held_again(project: ProjectRow, row: JobRow) -> JobRow:
    """The row without the entries that name something the project holds again, cleared with nothing
    removed: the sweep runs long after the erasure, and a photo added anew since is not the erased one.
    ``original:`` entries are counted under their own lock at the file step, ``face:`` crops belong to
    photos that stayed, and a ``transcript:`` id is never used twice."""
    pending = files.split_entries(row.pending_files, project.lock_key)
    named: dict[str, tuple[str, str]] = {}
    for entry, image in (*pending.derived.items(), *pending.outbound.items()):
        named[entry] = ('image', image)
    for entry, key in pending.uploads.items():
        named[entry] = ('key', key)
    for entry, path in pending.sidecars.items():
        named[entry] = ('key', _sidecar_source(path))
    for entry, path in pending.links.items():
        named[entry] = ('link', path)
    for entry, path in pending.raw_previews.items():
        named[entry] = ('sha', path.rsplit('/', 1)[-1].removesuffix('.jpg'))
    wanted = set(named.values())
    wanted |= {('key', key) for key, _ in pending.quarantines.values()}
    wanted |= {('sha', sha) for _, sha in pending.quarantines.values()}
    by_kind: dict[str, list[str]] = {'image': [], 'key': [], 'sha': [], 'link': []}
    for kind, value in sorted(wanted):
        by_kind[kind].append(value)
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        held = await redrive_repo.held_again(
            session,
            project.id,
            images=[uuid.UUID(v) for v in by_kind['image']],
            keys=by_kind['key'],
            shas=[bytes.fromhex(v) for v in by_kind['sha']],
            links=by_kind['link'],
        )
    drop = [e for e, name in named.items() if name in held]
    drop += [
        e
        for e, (key, sha) in pending.quarantines.items()
        if ('key', key) in held or ('sha', sha) in held
    ]
    return await clear_in(project.id, row, drop, 0) if drop else row


async def _finish_row(job_id: uuid.UUID, project: ProjectRow, work: redrive_repo.WorkRow) -> None:
    """The copies of the row's erased photos first (while its ``derived:`` entries still name them),
    as the person the row names, then its files."""
    row = await _drop_held_again(project, work.row)
    if work.reach_copies:
        ids = copies.pending_image_ids(row.pending_files)
        actor = (
            contextlib.nullcontext()
            if work.actor_user_key is None
            else bind_user_actor(work.actor_user_key)
        )
        with actor:
            await copies.erase_copies(job_id, project, ids, runner.erase_copy_chunk)
    await files.remove_pending(project, row)


async def run(
    job_id: uuid.UUID,
    project_id: uuid.UUID,
    *,
    progress: Callable[..., Awaitable[None]] | None,
) -> runner.ErasureResult:
    """Finish the project's rows with work left. A row that cannot be finished does not hold back the
    others; the first failure is raised at the end, so the job says it did not finish.

    The answer counts what this job erased (the copies), under its own rows."""
    project = await runner.project_of(project_id)
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        rows = await redrive_repo.rows_with_work_left(session, project_id, ROWS_PER_RUN)
    failure: Exception | None = None
    for done, work in enumerate(rows, start=1):
        try:
            await _finish_row(job_id, project, work)
        except _ROW_ERRORS as exc:
            logger.warning('erasure_redrive_row_failed row=%s', work.row.id, exc_info=True)
            failure = failure or exc
        if progress is not None:
            await progress(done, len(rows), 'erasures')
    if failure is not None:
        raise failure
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        opened = await repo.job_rows(session, job_id)
    if opened:
        await runner.finish(job_id, 'photos')
    return await runner.result_of(job_id)

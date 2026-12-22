"""Finish, or mark as failed, an erasure whose job stopped.

The rows of an erased photo are deleted first; its copies in other projects and its files follow from
the entries on the job's ``erasure_jobs`` row. A job that stops in between leaves the row ``running``.
Its failing run settles it (:func:`settle_job`); the reaper and a hard kill bypass that, so the daily
trash tick settles the rows of ended jobs too (:func:`tick_project`) and, while a row still holds files,
starts job ``library_erasure`` with subject ``redrive`` (:func:`run`), which runs on a worker that may
write the store. That job erases nothing the stopped job had not erased: it removes the pending files
and, only for a row whose erasure reached copies, the copies of the photos already erased, acting as the
person the row names (the system for a row of no person). A photo the project holds again (added anew
since) keeps its files and its copies (``files.drop_held_again``). A row from before an upgrade whose job
is gone has no recorded reach: no copy is removed for it, and its photos' ids stay on it as
``unwalked:`` entries. The tick starts at most one job a day for a project; it skips paused and
archived projects, whose files wait until they are resumed.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import logging
import socket
import uuid
from functools import partial
from typing import TYPE_CHECKING

from sqlalchemy.exc import DBAPIError, SQLAlchemyError

from src.core.exceptions import RequestRejectedError
from src.db.repos import erasure as repo, erasure_redrive as redrive_repo, privacy_purges
from src.db.session import (
    actor_refusal,
    async_session_factory,
    bind_user_actor,
    deployment_tx,
    system_actor,
)
from src.domain.job_failure import JobFailedError
from src.services.erasure import copies, files, runner
from src.services.jobs.front_outage import through_front_outage
from src.services.periodic.runner import start_job_or_busy
from src.services.sharing import share_zip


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
_SYSTEM_REASON = 'finish an erasure that no person started'
_REFUSED = (
    'An erasure could not be finished: the person who asked for it is not an active account '
    'or no longer a member of the project.'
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
    them. One start a day, so a row that can never be finished fails one job a day; a live erasure of
    the project leaves it for the next tick."""
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        await _settle(session, await redrive_repo.lock_dead_rows(session, project_id))
        left = await redrive_repo.rows_with_work_left(session, project_id, 1)
    if left:
        day = dt.datetime.now(dt.UTC).date().isoformat()
        await start_job_or_busy(
            project_id, KIND, f'{KIND}:redrive:{project_id}:{day}', params={'subject': 'redrive'}
        )


async def _record_unwalked(project: ProjectRow, row: JobRow) -> JobRow:
    """Before the files of a row whose copies cannot be looked for go: keep, as ``unwalked:`` entries,
    the ids its ``derived:`` entries name, the only trace of which photos may have copies elsewhere."""
    pending = files.split_entries(row.pending_files, project.lock_key)
    recorded = [f'{files.UNWALKED}:{image}' for image in sorted(set(pending.derived.values()))]
    new = [entry for entry in recorded if entry not in row.pending_files]
    if not new:
        return row
    counts = runner.added(row.counts, copies_not_walked=len(new))
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        await repo.finish_chunk(session, project.id, row.id, counts, new)
    logger.warning('erasure_copies_not_walked row=%s photos=%d', row.id, len(new))
    return dataclasses.replace(row, counts=counts, pending_files=(*row.pending_files, *new))


async def _finish_row(job_id: uuid.UUID, project: ProjectRow, work: redrive_repo.WorkRow) -> None:
    """The copies of the row's erased photos first (while its ``derived:`` entries still name them),
    as the person the row names, then its files. For a person who is disabled or deleted no copy is walked:
    the ids are recorded, the library's own files still go, and the refusal is still raised."""
    row = work.row
    if work.reach_copies is None:
        row = await _record_unwalked(project, row)
    row = await files.drop_held_again(project, row)
    refused: DBAPIError | None = None
    if work.reach_copies:
        try:
            await _walk_copies(job_id, project, work.actor_user_key, row)
        except DBAPIError as exc:
            if actor_refusal(exc) != 'user_not_active':  # a lost membership can be given back
                raise
            refused = exc
            row = await _record_unwalked(project, row)
    await files.remove_pending(project, row)
    if refused is not None:
        raise refused


async def _walk_copies(
    job_id: uuid.UUID, project: ProjectRow, user_key: int | None, row: JobRow
) -> None:
    ids = copies.pending_image_ids(row.pending_files)
    actor = system_actor(_SYSTEM_REASON) if user_key is None else bind_user_actor(user_key)
    with actor:
        await copies.erase_copies(job_id, project, ids, runner.erase_copy_chunk)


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
    # A zip may hold an erased photo. It goes while the rows still list files: a failure here leaves
    # them for the next run.
    await through_front_outage(partial(share_zip.delete_files, project.id, project.lock_key))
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
        if code := actor_refusal(failure):
            raise JobFailedError(code, _REFUSED) from failure
        raise failure
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        opened = await repo.job_rows(session, job_id)
    if opened:
        await runner.finish(job_id, 'photos')
    return await runner.result_of(job_id)

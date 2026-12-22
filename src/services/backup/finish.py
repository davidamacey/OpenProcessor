"""Undo a restore, or free the library kept from before it: the job ``backup_restore_finish``.

Chapter 11, ``INTERFACE.md`` section 6 ("Undo and discard") and card L-RS step 5. While ``<live>_before_<stamp>``
exists, the newest restore can be taken back or its kept library freed; both refuse while a restore is under way.

- **Undo** runs the restore's own executor with the names swapped: the kept database comes in as the restore
  database, the restored one is set aside as ``<live>_undone_<stamp>`` and dropped at the executor's step 10 (it is
  a copy of a restore point still in the repository). Before it hands over, the job opens the kept database to
  connections (step 3 of the restore closed it), copies today's backup places into it by name and writes the undo's
  own row there, which the executor's step 6 closes, and its own job row as finished (the live database's row goes
  with the restored database the undo drops, and a client polling the job must still find it), in one transaction,
  exactly as the prepare does for a restore. The accounts and the sharing of the library that is current are
  written over the kept one too (``restore_accounts``): what was changed, revoked or ended since the restore stays
  so. When the executor's message cannot be sent the journal stays and the maintenance tick sends it.
- **Discard** closes the kept database to new connections and drops it ``WITH (FORCE)`` (PostgreSQL 18, DROP
  DATABASE), then records the discard in the live database. The product never drops it on its own.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal

from sqlalchemy.orm import Session

from src.clients import task_queue
from src.config.database import MAINTENANCE_DATABASE, DatabaseSettings
from src.core.logging import get_logger
from src.db.repos import (
    backup_databases as databases,
    backup_runs as runs_repo,
    backup_targets as targets_repo,
    jobs as jobs_repo,
)
from src.db.session import deployment_tx
from src.domain import backup_words as words
from src.domain.job_failure import JobFailedError
from src.domain.maintenance import REASON_RESTORE, RestoreJournal
from src.schemas.curation.config_common import JobRefWire
from src.services.backup import (
    dump_restore,
    maintenance_writer as writer,
    restore,
    restore_accounts,
    swap,
)
from src.services.backup.maintenance_writer import MaintenanceWriteError
from src.services.jobs.service import start_job
from src.services.rejections import rejection
from src.utils import maintenance_state
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.jobs import CarriedJob
    from src.domain.maintenance import PausedJob
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

JOB_KIND: Final = 'backup_restore_finish'
Action = Literal['undo', 'discard_previous']
ROW_KINDS: Final[Mapping[str, str]] = {
    'undo': swap.UNDO_KIND,
    'discard_previous': 'restore_discard',
}
"""The ``backup_runs.kind`` each action records (``BACKUP_RUN_KINDS``)."""
_REASON = 'restore finish: the kept database and the restore rows are deployment-wide'


@dataclass(frozen=True)
class Kept:
    """The newest restore whose database from before it is still on the server."""

    name: str
    target_id: uuid.UUID
    restored_at: dt.datetime
    """When that restore started: the jobs its drain paused in the kept database were paused after."""
    since_the_dump: Mapping[str, Any] = field(default_factory=dict)
    """The restore's record of what the live database held and its copy did not (``restore_shares``)."""


@dataclass(frozen=True)
class UndoRequest:
    run_id: uuid.UUID
    """The finish job's id: the undo's run id, its row and its journal."""
    kept: Kept
    live: str
    stamp: str
    live_targets: tuple[Mapping[str, Any], ...]
    job: CarriedJob | None = None
    """The finish job's own row in the live database, written into the kept database as finished."""

    @property
    def undone_db(self) -> str:
        return swap.undone_name(self.live, self.stamp)


def undo_result(request: UndoRequest) -> dict[str, Any]:
    """What the undo job ends with, as the live database and the kept one both record it."""
    return {'run_id': str(request.run_id), 'status': 'prepared', 'restore_db': request.kept.name}


@dataclass(frozen=True)
class FinishDeps:
    """The finish's collaborators: the cluster and the queue."""

    open_kept: Callable[[str], None]
    """``ALLOW_CONNECTIONS true`` on the kept database (the restore's step 3 closed it)."""
    drain: Callable[[list[PausedJob]], None]
    """Wait for the requests in flight and stop running work (``swap.drain_running_work``); the list gets the jobs
    it paused."""
    resume: Callable[[Sequence[PausedJob]], None]
    """Run them again: the undo did not happen."""
    seed_undo: Callable[[UndoRequest], None]
    send_swap: Callable[[str], None]
    drop_kept: Callable[[str], None]
    """``ALLOW_CONNECTIONS false``, then ``DROP DATABASE ... WITH (FORCE)``."""


def undo(request: UndoRequest, deps: FinishDeps) -> RestoreJournal:
    """Hand the kept database to the executor as the restore database; the journal written.

    Raises:
        JobFailedError: ``restore_running`` when maintenance is already held.
    """
    try:
        writer.enter('read_only', REASON_RESTORE, str(request.run_id))
    except MaintenanceWriteError as exc:
        raise JobFailedError('restore_running', words.ERROR_WORDS['restore_running']) from exc
    paused: list[PausedJob] = []
    try:
        deps.open_kept(request.kept.name)
        deps.drain(paused)
        deps.seed_undo(request)
        journal = RestoreJournal(
            run_id=str(request.run_id),
            target_id=str(request.kept.target_id),
            stamp=request.stamp,
            step=0,
            restore_db=request.kept.name,
            before_db=request.undone_db,
            updated_at=now_iso(),
            paused_jobs=paused,
        )
        writer.advance(0, 'read_only', journal)
    except Exception:
        writer.leave()
        deps.resume(paused)
        raise
    try:
        deps.send_swap(str(request.run_id))
    except task_queue.QueueUnavailableError as exc:
        logger.warning('restore_undo_send_failed', run_id=journal.run_id, error=str(exc))
    return journal


# --- the real collaborators ---------------------------------------------------------------------------------


class _LiveDeps:
    def __init__(self, settings: DatabaseSettings) -> None:
        self.settings = settings
        self.cluster = swap.PgCluster(
            swap.super_engine(settings, MAINTENANCE_DATABASE, autocommit=True), settings.name
        )

    def open_kept(self, name: str) -> None:
        self.cluster.set_allow_connections(name, allow=True)

    def seed_undo(self, request: UndoRequest) -> None:
        live_engine = swap.super_engine(self.settings, self.settings.name, autocommit=False)
        engine = swap.super_engine(self.settings, request.kept.name, autocommit=False)
        try:
            with Session(live_engine) as live, Session(engine) as session, session.begin():
                live.connection(
                    execution_options={
                        'isolation_level': 'REPEATABLE READ',
                        'postgresql_readonly': True,
                    }
                )
                runs_repo.copy_targets(session, request.live_targets)
                swap.requeue_drained(session, request.kept.restored_at)
                carried = restore_accounts.copy_live_security_state(
                    live, session, since_the_dump=request.kept.since_the_dump
                )
                written = runs_repo.insert_restore_running(
                    session,
                    run_id=request.run_id,
                    target_id=request.kept.target_id,
                    started_at=swap.started_at(request.stamp),
                    detail={'accounts': carried.as_detail()},
                    kind=swap.UNDO_KIND,
                )
                if not written:
                    raise JobFailedError('restore_failed', words.RESTORE_FAILED)
                if request.job is not None:
                    jobs_repo.insert_finished_copy(session, request.job, undo_result(request))
        finally:
            engine.dispose()
            live_engine.dispose()

    @staticmethod
    def send_swap(run_id: str) -> None:
        task_queue.enqueue(swap.SWAP_TASK, job_id=run_id)

    def drop_kept(self, name: str) -> None:
        self.cluster.set_allow_connections(name, allow=False)
        self.cluster.drop(name)

    def deps(self) -> FinishDeps:
        return FinishDeps(
            open_kept=self.open_kept,
            drain=swap.drain_running_work,
            resume=swap.resume_jobs,
            seed_undo=self.seed_undo,
            send_swap=self.send_swap,
            drop_kept=self.drop_kept,
        )


def _on_server(settings: DatabaseSettings, name: str) -> bool:
    server = dump_restore.Server(settings, bootstrap_roles=False)
    with dump_restore.open_maintenance(server) as conn:
        return name in databases.list_databases(conn, f'{settings.name}_before_')


async def _kept(ctx: JobContext, settings: DatabaseSettings) -> Kept:
    async with ctx.session() as session:
        newest = await runs_repo.newest_restore_step(session)
    detail = (newest.detail or {}) if newest is not None else {}
    kept = detail.get('kept_database')
    name = kept.get('name') if isinstance(kept, dict) else None
    if newest is None or newest.kind != swap.RESTORE_KIND or not isinstance(name, str):
        raise JobFailedError('not_found', words.NOTHING_KEPT)
    if not await asyncio.to_thread(_on_server, settings, name):
        raise JobFailedError('not_found', words.NOTHING_KEPT)
    return Kept(
        name=name,
        target_id=newest.target_id,
        restored_at=newest.started_at,
        since_the_dump=(detail.get('accounts') or {}).get('shares_since_the_dump') or {},
    )


async def _discard(ctx: JobContext, live: _LiveDeps, kept: Kept) -> dict[str, Any]:
    started = dt.datetime.now(dt.UTC)
    await asyncio.to_thread(live.drop_kept, kept.name)
    async with ctx.session() as session:
        await runs_repo.insert_restore_done(
            session,
            run_id=uuid.UUID(str(ctx.job_id)),
            target_id=kept.target_id,
            kind=ROW_KINDS['discard_previous'],
            status='succeeded',
            started_at=started,
            error_code=None,
        )
    logger.info('restore_kept_database_dropped', database=kept.name)
    return {'status': 'discarded', 'database': kept.name}


async def run_finish_job(ctx: JobContext) -> dict[str, Any]:
    """``backup_restore_finish``: undo the newest restore or free the library kept from before it."""
    action = str(ctx.params.get('action') or '')
    if action not in ROW_KINDS:
        raise JobFailedError('invalid_request', f'There is no restore action {action!r}.')
    if maintenance_state.restore_held():
        raise JobFailedError('restore_running', words.ERROR_WORDS['restore_running'])
    settings = DatabaseSettings.from_env()
    kept = await _kept(ctx, settings)
    live = _LiveDeps(settings)
    if action == 'discard_previous':
        return await _discard(ctx, live, kept)
    if restore.pooler_in_path(settings):
        raise JobFailedError('pooler_in_path', words.ERROR_WORDS['pooler_in_path'])
    async with ctx.session() as session:
        live_targets = await targets_repo.list_all(session)
        job = await session.run_sync(lambda sync: jobs_repo.get_carried(sync, ctx.job_id))
    request = UndoRequest(
        run_id=uuid.UUID(str(ctx.job_id)),
        kept=kept,
        live=settings.name,
        stamp=dt.datetime.now(dt.UTC).strftime(swap.STAMP_FORMAT),
        live_targets=tuple(restore.target_document(t) for t in live_targets),
        job=job,
    )
    journal = await asyncio.to_thread(undo, request, live.deps())
    logger.info('restore_undo_prepared', run_id=journal.run_id, kept=kept.name)
    return undo_result(request)


# --- the routes -----------------------------------------------------------------------------------------------


async def start_finish(session: AsyncSession, action: Action) -> JobRefWire:
    """``POST /curation/backup/restore/undo`` and ``.../discard_previous``: start the job.

    Raises:
        RequestRejectedError: 404 when no library is kept from before a restore; 409 ``job_busy`` while another
            backup job runs.
    """
    async with deployment_tx(session, _REASON):
        newest = await runs_repo.newest_restore_step(session)
    if newest is None or newest.kind != swap.RESTORE_KIND:
        raise rejection(404, 'not_found', words.NOTHING_KEPT)
    label = words.RUN_KIND_LABELS[ROW_KINDS[action]]
    started = await start_job(
        session, JOB_KIND, None, params={'action': action}, requested_by='api'
    )
    return JobRefWire(kind=JOB_KIND, kind_label=label, id=str(started.job.id), label=label)

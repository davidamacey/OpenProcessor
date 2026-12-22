"""The restore's executor: swap the live database for the restored one, driven by the journal in the maintenance file.

Not a job: a job's heartbeat loses its lease when the database goes away (chapter 11, ``INTERFACE.md`` fact 6). The
journal (``RestoreJournal`` in ``maintenance/state.json``) outlives every service, so the executor is sent again
after a crash or a stall and carries on. ``journal.step`` is the last step done; each step first reads
``pg_database`` (and the journal), does only what is not done, then advances the journal. The steps
(``INTERFACE.md`` section 6, "Restore"):

1. ``offline``.
2. Wait for the requests in flight (``DRAIN_S``, the front's grace) and stop running work: every ``running`` or
   ``cancelling`` job outside the group ``backup`` is asked to pause (a pausable kind) or cancel, and the step waits
   up to ``QUIESCE_S`` for none; a job still running then stops the restore with ``jobs_still_running``, because a
   late handler would write keys of the old timeline into the restored database.
3. ``ALTER DATABASE <live> WITH ALLOW_CONNECTIONS false`` ("no one can connect"), then
   ``pg_terminate_backend(pid, 5000)`` of every other session, repeated a bounded number of rounds until
   ``pg_stat_activity`` shows none (PostgreSQL 18, ALTER DATABASE; functions-admin, "Server Signaling Functions").
4. The swap, atomic: both databases closed to new connections and their sessions ended, then ONE transaction on the
   cluster's ``postgres`` database as the superuser ("the current database cannot be renamed"): ``ALTER DATABASE
   <live> RENAME TO <before>``, ``ALTER DATABASE <restore> RENAME TO <live>``, ``ALTER DATABASE <live> WITH
   ALLOW_CONNECTIONS true``. PostgreSQL 18 refuses only ``SET TABLESPACE`` of ALTER DATABASE inside a transaction
   block; a rename and ``ALLOW_CONNECTIONS`` are catalog updates (``RenameDatabase`` and ``AlterDatabase`` in
   ``dbcommands.c``) that commit or roll back together, and a rename keeps its lock until the commit.
5. The check: the live name is the restored database and accepts connections.
6. The post-restore transaction (:mod:`post_restore`). 7. ``read_only``. 8. The reconcile, so restore points
   newer than the dump are listed again. 9. The files the restored database names and the store lacks.
10. ``off``. 11. The health report of every library.

Before step 4 a failure is taken back: the live database accepts connections again, the restore database is
dropped (never while no live database exists), the failure is recorded in the live database and maintenance ends.
From step 4 on the executor only goes forward: a failed step is tried ``FORWARD_TRIES`` times, then the install
stays ``offline`` and the beat tick ``backup_maintenance`` sends the executor again. An undo needs nothing from the
repository, so its step 8 is left to the next prune when the repository cannot be listed. Exactly one database carries
the live name at every moment: PostgreSQL refuses a rename onto an existing name, and the two renames commit together.

What a kill leaves at each journal step, and what the next executor does (it reads the journal and ``pg_database``;
``<before>`` present means the swap committed, whatever the journal says):

====  ===========================================================  ==================================================
step  the cluster after a kill there                               the next executor
====  ===========================================================  ==================================================
0     live (open), restore (open); maintenance ``read_only``       steps 1 to 3, or rolls back (live open, restore
                                                                   dropped, a failed row, maintenance off)
1     the same; ``offline``                                        the same
2     the same; running work asked to stop                         the same
3     live closed and its sessions ended, restore                  step 4, or rolls back on a failure in steps 1-3
      (a kill inside step 4 before the commit: restore closed too) (live opened again)
4     live = the restored database (open), before (closed); or,    step 5: nothing to rename, the live name opened if
      killed after the commit and before the journal: the same     a hand closed it; forward from there
      with the journal still at 3
5     the same                                                     step 6, the post-restore transaction
6-9   the same; the restore's row closed (6), ``read_only`` (7),   the next step; every step is idempotent (6 runs
      reconciled (8), files put back (9)                           again in one transaction, 8 and 9 add only what
                                                                   is missing)
10    an undo's restored database dropped, maintenance off         nothing: the journal left with the file (the
                                                                   health reports of 11 come with the nightly tick)
====  ===========================================================  ==================================================

A cluster with ``<before>`` and ``<restore>`` but no live name (two renames in two transactions, as an executor
before 4 Dec did) is finished forward by step 5.

The live name is ``DatabaseSettings.name`` (``OP_DB_NAME``), never a literal. This module and ``dump_restore.py`` are
the only readers of the superuser's password file.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import time
import uuid
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, Protocol

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.clients.restic import ResticError
from src.config.advisory_locks import LIBRARY_HEALTH_NIGHTLY, RESTORE_SWAP
from src.config.database import MAINTENANCE_DATABASE, DatabaseSettings
from src.config.job_kinds import KINDS
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.engine import run_with_engine, server_engine
from src.db.repos import (
    backup_runs as runs_repo,
    backup_targets as targets_repo,
    job_events,
    jobs as jobs_repo,
)
from src.db.session import async_session_factory, deployment_tx
from src.domain import backup_policy as policy, backup_words as words
from src.domain.job_failure import JobFailedError
from src.domain.maintenance import REASON_RESTORE, REASON_RESTORE_STOPPED, STEPS_TOTAL
from src.services.backup import (
    maintenance_writer as writer,
    post_restore,
    reconcile,
    restore_files,
    targets,
)
from src.services.backup.maintenance_writer import MaintenanceWriteError
from src.services.jobs.service import cancel_job, pause_job, resume_job, withdraw_pause
from src.services.library.health_report import JOB_KIND as HEALTH_KIND
from src.services.periodic.runner import TickProject, for_each_project, start_job_or_busy
from src.utils import maintenance_state
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from sqlalchemy.engine import Connection, Engine
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.queue_controls import RunningJob
    from src.domain.maintenance import PausedJob, RestoreJournal

logger = get_logger(__name__)

STEP_OFFLINE: Final = 1
STEP_QUIESCE: Final = 2
STEP_CLOSE: Final = 3
STEP_SET_ASIDE: Final = 4
STEP_SWITCH: Final = 5
STEP_SETTLE: Final = 6
STEP_READ_ONLY: Final = 7
STEP_RECONCILE: Final = 8
STEP_FILES: Final = 9
STEP_OFF: Final = 10
STEP_HEALTH: Final = 11

STAMP_FORMAT: Final = '%Y%m%d%H%M%S'
"""The UTC moment the restore started, as it appears in the names of its databases."""
TERMINATE_TIMEOUT_MS: Final = 5000
TERMINATE_ROUNDS: Final = 6
QUIESCE_POLL_S: Final = 5.0
HEARTBEAT_S: Final = 60.0
"""A wait re-writes the journal this often, so the stall tick never sends a second executor while one waits."""
FORWARD_TRIES: Final = 3
RETRY_PAUSE_S: Final = 5.0
ERROR_CHARS: Final = 500
"""The longest error a stopped journal keeps (a driver message can be long)."""
REQUESTER: Final = 'restore'
RESTORE_KIND: Final = 'restore'
UNDO_KIND: Final = restore_files.UNDO_KIND
UNDONE_INFIX: Final = '_undone_'
"""An undo runs this executor with the names swapped: the kept database comes in as the restore database and the
restored one is set aside as ``<live>_undone_<stamp>``, dropped at step 10 (a copy of a point still in the
repository)."""
APPLICATION: Final = 'op-restore-swap'
SWAP_TASK: Final = 'op.backup.swap'
_REASON = 'restore: the swap stops work and records itself in every library'

Outcome = Literal['nothing', 'done', 'rolled_back', 'busy']


class SwapError(RuntimeError):
    """The databases are not in a state this step can act on; the message names what is wrong."""

    code: str | None = None


class WorkStillRunningError(SwapError):
    code = 'jobs_still_running'


class SwapStoppedError(RuntimeError):
    """A step from 4 on failed every try: the install stays offline until the executor is sent again."""

    def __init__(self, step: int) -> None:
        super().__init__(
            f'restore stopped at step {step}: see `./openprocessor backup maintenance status`'
        )
        self.step = step


RETRYABLE: Final = (
    SQLAlchemyError,
    OSError,
    SwapError,
    MaintenanceWriteError,
    ResticError,
    post_restore.PostRestoreError,
)
"""What a step may raise and still be tried again (forward) or taken back (before step 4)."""


class Cluster(Protocol):
    """The cluster-level statements of the swap (``pg_database``, sessions, renames, drops)."""

    def databases(self, names: Sequence[str]) -> dict[str, bool]: ...

    def set_allow_connections(self, name: str, *, allow: bool) -> None: ...

    def terminate_sessions(self, name: str) -> int: ...

    def swap(self, renames: Sequence[tuple[str, str]], opened: str) -> None:
        """Every rename in order, then ``ALLOW_CONNECTIONS true`` on ``opened``: one transaction, all or nothing."""
        ...

    def drop(self, name: str) -> None: ...

    def size_bytes(self, name: str) -> int: ...

    def singleton(self) -> AbstractContextManager[bool]:
        """Hold the one-executor lock for the block; ``False`` inside when another executor holds it."""
        ...


class PgCluster:
    """:class:`Cluster` on the server: each statement on a fresh connection to the ``postgres`` database, so a
    connection lost in a restart never stalls the next step."""

    def __init__(self, engine: Engine, live: str) -> None:
        self._engine = engine
        self._live = live

    @contextmanager
    def _connection(self) -> Iterator[Connection]:
        with self._engine.connect() as conn:
            yield conn

    def databases(self, names: Sequence[str]) -> dict[str, bool]:
        with self._connection() as conn:
            return runs_repo.databases(conn, names)

    def set_allow_connections(self, name: str, *, allow: bool) -> None:
        with self._connection() as conn:
            runs_repo.set_allow_connections(conn, name, allow=allow)

    def terminate_sessions(self, name: str) -> int:
        with self._connection() as conn:
            return runs_repo.terminate_sessions(conn, name, TERMINATE_TIMEOUT_MS)

    def swap(self, renames: Sequence[tuple[str, str]], opened: str) -> None:
        # the engine is autocommit; this connection alone runs one transaction (SQLAlchemy 2.0, "Setting
        # Isolation Level or DBAPI Autocommit for a Connection")
        with self._connection() as conn:
            conn.execution_options(isolation_level='READ COMMITTED')
            with conn.begin():
                runs_repo.swap_databases(conn, renames, opened)

    def drop(self, name: str) -> None:
        with self._connection() as conn:
            runs_repo.drop_database(conn, name)

    def size_bytes(self, name: str) -> int:
        with self._connection() as conn:
            return runs_repo.database_size(conn, name)

    @contextmanager
    def singleton(self) -> Iterator[bool]:
        with self._connection() as conn:
            held = runs_repo.try_session_lock(conn, RESTORE_SWAP, self._live)
            try:
                yield held
            finally:
                if held:
                    runs_repo.session_unlock(conn, RESTORE_SWAP, self._live)


@dataclass(frozen=True)
class SwapDeps:
    """What the executor acts through: the cluster, and one function per step that is not a rename."""

    live: str
    cluster: Cluster
    stop_work: Callable[[], int]
    resume: Callable[[Sequence[PausedJob]], None]
    """Run again what the prepare's drain paused, when the swap is rolled back."""
    """Ask every running job outside the backup group to stop; how many were still running."""
    settle: Callable[[RestoreJournal, post_restore.KeptFacts], None]
    reconcile: Callable[[RestoreJournal], None]
    restore_files: Callable[[RestoreJournal], None]
    start_health: Callable[[RestoreJournal], None]
    record_rollback: Callable[[RestoreJournal, str | None], None]
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic


def undone_name(live: str, stamp: str) -> str:
    return f'{live}{UNDONE_INFIX}{stamp}'


def is_undo(journal: RestoreJournal, live: str) -> bool:
    """Whether the journal is an undo's: only an undo sets the restored database aside under the undone name."""
    return journal.before_db == undone_name(live, journal.stamp)


def started_at(stamp: str) -> dt.datetime:
    """The moment a restore started, from the stamp of its database names."""
    return dt.datetime.strptime(stamp, STAMP_FORMAT).replace(tzinfo=dt.UTC)


def run(deps: SwapDeps) -> Outcome:
    """Carry the restore the maintenance file names from its journal's step to the end.

    One executor at a time: the run holds the session lock ``RESTORE_SWAP`` on the cluster's ``postgres`` database
    (never renamed, so the lock outlives the swap, and it ends with the connection when a worker is killed). A
    second executor sent while the first runs answers ``busy`` and touches nothing.

    Raises:
        SwapStoppedError: a step from 4 on failed every try; maintenance stays ``offline``.
        SwapError: before step 4 there is no live database, so nothing can be taken back.
        MaintenanceUnreadableError: the maintenance file cannot be read.
    """
    with deps.cluster.singleton() as alone:
        if not alone:
            logger.info('restore_executor_busy')
            return 'busy'
        return _run(deps)


def _run(deps: SwapDeps) -> Outcome:
    held = maintenance_state.load(maintenance_state.state_path())
    if held is None or held.journal is None:
        return 'nothing'
    journal = held.journal
    if journal.step < STEP_SET_ASIDE and not _set_aside(deps, journal):
        try:
            journal = _close_live(deps, journal)
        except RETRYABLE as exc:
            logger.warning('restore_rolled_back', step=journal.step, error=str(exc))
            _roll_back(deps, journal, getattr(exc, 'code', None))
            return 'rolled_back'
    for step in range(max(journal.step + 1, STEP_SET_ASIDE), STEPS_TOTAL + 1):
        journal = _tried(deps, journal, step)
    return 'done'


def _set_aside(deps: SwapDeps, journal: RestoreJournal) -> bool:
    """Whether step 4 happened, whatever the journal says: only that rename makes the kept name."""
    return journal.before_db in deps.cluster.databases([journal.before_db])


def _advance(journal: RestoreJournal, step: int, level: str) -> RestoreJournal:
    moved = journal.model_copy(update={'step': step, 'error': None})
    writer.advance(step, level, moved, reason=REASON_RESTORE)
    return moved


def _wait(deps: SwapDeps, journal: RestoreJournal, seconds: float) -> None:
    deadline = deps.clock() + seconds
    while (left := deadline - deps.clock()) > 0:
        deps.sleep(min(left, HEARTBEAT_S))
        writer.advance(journal.step, 'offline', journal)


def _quiesce(deps: SwapDeps, journal: RestoreJournal) -> None:
    deadline = deps.clock() + policy.QUIESCE_S
    beat = deps.clock()
    while deps.stop_work() > 0:
        if deps.clock() >= deadline:
            raise WorkStillRunningError(
                f'work outside the backup group still ran after {policy.QUIESCE_S} s'
            )
        deps.sleep(QUIESCE_POLL_S)
        if deps.clock() - beat >= HEARTBEAT_S:
            writer.advance(journal.step, 'offline', journal)
            beat = deps.clock()


def _end_sessions(deps: SwapDeps, name: str) -> None:
    for _ in range(TERMINATE_ROUNDS):
        if deps.cluster.terminate_sessions(name) == 0:
            return
    raise SwapError(f'sessions on {name} did not end after {TERMINATE_ROUNDS} rounds')


def _close_live(deps: SwapDeps, journal: RestoreJournal) -> RestoreJournal:
    """Steps 1 to 3; a failure here is taken back by the caller."""
    found = deps.cluster.databases([deps.live, journal.restore_db])
    if journal.restore_db not in found:
        raise SwapError(f'the restore database {journal.restore_db} is gone')
    if deps.live not in found:
        raise SwapError(f'the live database {deps.live} is gone')
    if journal.step < STEP_OFFLINE:
        journal = _advance(journal, STEP_OFFLINE, 'offline')
    if journal.step < STEP_QUIESCE:
        _wait(deps, journal, policy.DRAIN_S)
        _quiesce(deps, journal)
        journal = _advance(journal, STEP_QUIESCE, 'offline')
    if journal.step < STEP_CLOSE:
        if deps.cluster.databases([deps.live]).get(deps.live, False):
            deps.cluster.set_allow_connections(deps.live, allow=False)
        _end_sessions(deps, deps.live)
        journal = _advance(journal, STEP_CLOSE, 'offline')
    return journal


def _roll_back(deps: SwapDeps, journal: RestoreJournal, code: str | None) -> None:
    found = deps.cluster.databases([deps.live, journal.restore_db])
    if deps.live not in found:
        raise SwapError(
            f'the live database {deps.live} is gone before the swap; '
            f'the restore database {journal.restore_db} is kept'
        )
    if not found[deps.live]:
        deps.cluster.set_allow_connections(deps.live, allow=True)
    if journal.restore_db in found and not is_undo(journal, deps.live):
        deps.cluster.drop(journal.restore_db)
    deps.record_rollback(journal, code)
    writer.leave()
    deps.resume(journal.paused_jobs)


def _tried(deps: SwapDeps, journal: RestoreJournal, step: int) -> RestoreJournal:
    error = ''
    for attempt in range(1, FORWARD_TRIES + 1):
        try:
            return _forward(deps, journal, step)
        except RETRYABLE as exc:
            error = f'step {step}: {type(exc).__name__}: {exc}'[:ERROR_CHARS]
            logger.warning('restore_step_failed', step=step, attempt=attempt, error=str(exc))
            if attempt < FORWARD_TRIES:
                deps.sleep(RETRY_PAUSE_S)
    if step < STEP_OFF:
        stopped = journal.model_copy(update={'error': error})
        writer.advance(journal.step, 'offline', stopped, reason=REASON_RESTORE_STOPPED)
    raise SwapStoppedError(step)


def _forward(deps: SwapDeps, journal: RestoreJournal, step: int) -> RestoreJournal:
    if step == STEP_SET_ASIDE:
        _swap_in(deps, journal)
        return _advance(journal, step, 'offline')
    if step == STEP_SWITCH:
        _check_swapped(deps, journal)
        return _advance(journal, step, 'offline')
    if step == STEP_SETTLE:
        kept = post_restore.KeptFacts(
            name=journal.before_db,
            size_bytes=deps.cluster.size_bytes(journal.before_db),
            created_at=now_iso(),
            restored_size_bytes=deps.cluster.size_bytes(deps.live),
        )
        deps.settle(journal, kept)
        return _advance(journal, step, 'offline')
    if step == STEP_READ_ONLY:
        return _advance(journal, step, 'read_only')
    if step == STEP_RECONCILE:
        try:
            deps.reconcile(journal)
        except ResticError as exc:
            if not is_undo(journal, deps.live):
                raise
            logger.warning('restore_undo_reconcile_skipped', error=str(exc))
        return _advance(journal, step, 'read_only')
    if step == STEP_FILES:
        deps.restore_files(journal)
        return _advance(journal, step, 'read_only')
    if step == STEP_OFF:
        if is_undo(journal, deps.live):
            deps.cluster.drop(journal.before_db)
        writer.leave()
        return journal.model_copy(update={'step': step})
    if step == STEP_HEALTH:
        deps.start_health(journal)
        return journal.model_copy(update={'step': step})
    raise SwapError(f'there is no step {step}')


def _close(deps: SwapDeps, found: dict[str, bool], *names: str) -> None:
    """No new session on ``names``, then none left: a rename refuses a database another session is on."""
    for name in names:
        if found.get(name, False):
            deps.cluster.set_allow_connections(name, allow=False)
    for name in names:
        _end_sessions(deps, name)


def _swap_in(deps: SwapDeps, journal: RestoreJournal) -> None:
    """Step 4: both renames and the live name opened, in one transaction (a failure leaves both names as they were)."""
    found = deps.cluster.databases([deps.live, journal.before_db, journal.restore_db])
    if journal.before_db in found:
        return  # the swap committed and the kill came before the journal moved
    if deps.live not in found or journal.restore_db not in found:
        raise SwapError(
            f'cannot swap in {journal.restore_db}: live {deps.live in found}, '
            f'restore {journal.restore_db in found}'
        )
    _close(deps, found, deps.live, journal.restore_db)
    deps.cluster.swap(
        [(deps.live, journal.before_db), (journal.restore_db, deps.live)], opened=deps.live
    )


def _check_swapped(deps: SwapDeps, journal: RestoreJournal) -> None:
    """Step 5: the live name is the restored database and accepts connections."""
    found = deps.cluster.databases([deps.live, journal.before_db, journal.restore_db])
    if deps.live not in found and {journal.before_db, journal.restore_db} <= found.keys():
        _close(deps, found, journal.restore_db)
        deps.cluster.swap([(journal.restore_db, deps.live)], opened=deps.live)
        return
    if deps.live not in found or journal.before_db not in found or journal.restore_db in found:
        raise SwapError(
            f'the swap to {journal.restore_db} is not done: live {deps.live in found}, '
            f'before {journal.before_db in found}, restore {journal.restore_db in found}'
        )
    if not found[deps.live]:
        deps.cluster.set_allow_connections(deps.live, allow=True)


# --- the real collaborators --------------------------------------------------------------------------------


def drain_running_work(
    paused: list[PausedJob],
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Before a prepare or an undo reads the live database's security state: the requests in flight finish
    (``DRAIN_S``, the front's grace) and running work stops, so no change of theirs is missed.

    A job that can pause is asked to; the others are waited for. Nothing is canceled, so a restore that does not
    happen loses no work: ``paused`` gets what this drain paused, and the caller resumes it then.

    Raises:
        JobFailedError: ``jobs_still_running`` when work still runs after ``QUIESCE_S``.
    """
    sleep(policy.DRAIN_S)
    deadline = clock() + policy.QUIESCE_S
    while True:
        running, newly = pause_work()
        paused += newly
        if not running:
            return
        if clock() >= deadline:
            code = 'jobs_still_running'
            raise JobFailedError(code, words.ERROR_WORDS[code])
        sleep(QUIESCE_POLL_S)


def super_engine(settings: DatabaseSettings, database: str, *, autocommit: bool) -> Engine:
    """An unpooled engine as the superuser on ``database`` of the direct host (never through a pooler)."""
    return server_engine(settings, database, APPLICATION, autocommit=autocommit)


async def _ask_to_stop(session: AsyncSession, job: RunningJob) -> None:
    kind = KINDS.get(job.kind)
    try:
        if kind is not None and kind.pausable and job.status == 'running':
            await pause_job(session, job.id, job.project_id, reason='user')
        else:
            await cancel_job(session, job.id, job.project_id, requested_by=REQUESTER)
    except RequestRejectedError as exc:
        logger.info('restore_stop_refused', job_id=str(job.id), detail=str(exc))


async def _stop_work() -> int:
    async with async_session_factory()() as session:
        async with deployment_tx(session, _REASON):
            live = await runs_repo.live_work(session)
        for job in live:
            await _ask_to_stop(session, job)
    return len(live)


async def _pause_work() -> tuple[int, list[PausedJob]]:
    paused: list[PausedJob] = []
    async with async_session_factory()() as session:
        async with deployment_tx(session, _REASON):
            live = await runs_repo.live_work(session)
        for job in live:
            kind = KINDS.get(job.kind)
            if kind is None or not kind.pausable or job.status != 'running':
                continue
            try:
                asked = await pause_job(session, job.id, job.project_id, reason='user')
            except RequestRejectedError as exc:
                logger.info('restore_pause_refused', job_id=str(job.id), detail=str(exc))
                continue
            if asked.changed:  # a pause a person asked for stays theirs
                project = None if job.project_id is None else str(job.project_id)
                paused.append((str(job.id), project))
    return len(live), paused


def pause_work() -> tuple[int, list[PausedJob]]:
    """The drain's look: how many jobs still run outside the backup group, and those it just asked to pause."""
    return asyncio.run(run_with_engine(_pause_work(), f'{APPLICATION}-drain', one_shot=True))


async def _resume_jobs(paused: Sequence[PausedJob]) -> None:
    async with async_session_factory()() as session:
        for job_id, project_id in paused:
            job = uuid.UUID(job_id)
            project = None if project_id is None else uuid.UUID(project_id)
            try:
                if not await withdraw_pause(session, job, project):
                    await resume_job(session, job, project)
            except (RequestRejectedError, SQLAlchemyError) as exc:
                logger.warning('restore_resume_failed', job_id=job_id, detail=str(exc))


def resume_jobs(paused: Sequence[PausedJob]) -> None:
    """Run again what a drain paused: the restore did not happen. A job that cannot be resumed stays paused."""
    if paused:
        asyncio.run(run_with_engine(_resume_jobs(paused), f'{APPLICATION}-resume', one_shot=True))


def requeue_drained(session: Session, since: dt.datetime) -> None:
    """Put the jobs a drain paused from ``since`` on back in their queue, in ``session``'s database: the drain's
    list is gone (its prepare died, or its restore is being undone)."""
    for row in jobs_repo.requeue_drained(session, since):
        job_events.emit_state(session, row)


def requeue_drained_live(settings: DatabaseSettings, since: dt.datetime) -> None:
    """:func:`requeue_drained` in the live database, as the superuser."""
    engine = super_engine(settings, settings.name, autocommit=False)
    try:
        with Session(engine) as session, session.begin():
            requeue_drained(session, since)
    finally:
        engine.dispose()


def stop_work() -> int:
    """Step 2's look: ask what still runs outside the backup group to stop; how many still ran."""
    return asyncio.run(run_with_engine(_stop_work(), f'{APPLICATION}-quiesce', one_shot=True))


async def _record_rollback(journal: RestoreJournal, code: str | None) -> None:
    live = DatabaseSettings.from_env().name
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        await runs_repo.insert_restore_done(
            session,
            run_id=uuid.UUID(journal.run_id),
            target_id=uuid.UUID(journal.target_id),
            kind=UNDO_KIND if is_undo(journal, live) else RESTORE_KIND,
            status='failed',
            started_at=started_at(journal.stamp),
            error_code=code,
        )


def record_rollback(journal: RestoreJournal, code: str | None) -> None:
    """The restore taken back before the swap, as a failed row of the live database."""
    asyncio.run(run_with_engine(_record_rollback(journal, code), APPLICATION, one_shot=True))


async def _reconcile(journal: RestoreJournal) -> None:
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        target = await targets_repo.get_by_id(session, uuid.UUID(journal.target_id))
    if target is None:
        raise SwapError(f'the restored database holds no backup place {journal.target_id}')
    await reconcile.reconcile(targets.restic_client_for(target), target.target_key)


def reconcile_target(journal: RestoreJournal) -> None:
    """Step 8: list the target's restore points again in the restored database."""
    asyncio.run(run_with_engine(_reconcile(journal), APPLICATION, one_shot=True))


def settler(settings: DatabaseSettings) -> Callable[[RestoreJournal, post_restore.KeptFacts], None]:
    """Step 6 as the superuser on the database that now carries the live name, in one transaction."""

    def settle(journal: RestoreJournal, kept: post_restore.KeptFacts) -> None:
        engine = super_engine(settings, settings.name, autocommit=False)
        try:
            with Session(engine) as session, session.begin():
                post_restore.settle(session, uuid.UUID(journal.run_id), kept)
        finally:
            engine.dispose()

    return settle


async def _start_health(journal: RestoreJournal) -> None:
    key = f'{HEALTH_KIND}:restore:{journal.run_id}'

    async def one(project: TickProject) -> None:
        if project.record.kind == 'library':
            await start_job_or_busy(project.id, HEALTH_KIND, key)

    await for_each_project(LIBRARY_HEALTH_NIGHTLY, one, task=SWAP_TASK)


def start_health(journal: RestoreJournal) -> None:
    """Step 11: one health report per library, keyed by the restore (a second executor starts none again)."""
    asyncio.run(run_with_engine(_start_health(journal), APPLICATION, one_shot=True))


def swap_deps(settings: DatabaseSettings) -> SwapDeps:
    """The executor's real collaborators: the cluster through the ``postgres`` database as the superuser."""
    return SwapDeps(
        live=settings.name,
        cluster=PgCluster(
            super_engine(settings, MAINTENANCE_DATABASE, autocommit=True), settings.name
        ),
        stop_work=stop_work,
        resume=resume_jobs,
        settle=settler(settings),
        reconcile=reconcile_target,
        restore_files=restore_files.restore_files,
        start_health=start_health,
        record_rollback=record_rollback,
    )

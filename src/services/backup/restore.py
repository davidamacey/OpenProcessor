"""Prepare a restore: the job ``backup_restore``, beside the live database, which it never touches.

Chapter 11, ``INTERFACE.md`` section 6 ("Restore", the prepare) and card L-RS step 1. Order:

1. Refuse, before anything is made: a restore already holding maintenance (``restore_running``), a paused backup
   queue (``backup_queue_paused``), a pooler between the worker and PostgreSQL (``pooler_in_path``), a confirmation
   that is not the point's served phrase, a database kept from an earlier restore (``kept_database_exists``).
2. ``read_only`` (the maintenance writer). From here every failure drops the restore database and leaves
   maintenance, and the job fails with its code.
3. The free space of the PostgreSQL volume against the manifest's database size times ``SPACE_FACTOR`` plus
   ``CRITICAL_SHARE`` of the volume (``not_enough_space``).
4. ``restic dump`` of the point's database to scratch, ``pg_restore`` into ``<live>_restore_<stamp>`` with the live
   database's owner, encoding, locale provider and collation, the migrations to head (``dump_restore``, behind its
   live flag); a dump this build cannot read is ``schema_too_new``.
5. The live database's access list and its ``pg_db_role_setting`` rows onto the restore database.
6. Exact counts against the manifest (``verify_mismatch``).
7. Inside the restore database, one transaction: the live ``backup_targets`` rows by name (the backup's row keeps
   its settings and takes the live id, kind and repository; a target added after the dump is kept) and the restore's own row (``running``, the point in ``detail.point``),
   which the swap closes, and this job's own row as finished (the live database's row goes with the database set
   aside, and a client polling the job after the swap must still find it). The accounts too (chapter 13,
   ``restore_accounts``): the live passwords, revoked keys, passkeys, people and audit rows over the restored
   copy, from a second connection to the live database (read only); the count of each goes into the restore's row.
8. The journal (step 0, both names) and ``op.backup.swap``; the job ends ``prepared``. A broker that refuses the
   message leaves the journal, and the stall tick sends it again.

A point older than the settings' move into the app also gets the values the upgrade imported (``restore_settings``,
step 7). A prepare whose job died before step 8 leaves no journal: the stall tick sees the job's lease has ended and
the executor takes it back (:func:`take_back_dead_prepare`).

``prepare`` holds the order and takes its collaborators (:class:`PrepareDeps`), so it needs no database to be
tested; ``run_restore_job`` supplies the real ones. ``start_restore`` is ``POST /curation/backup/restore``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import shutil
import uuid
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy.orm import Session

from src.clients import task_queue
from src.clients.restic import (
    RepositoryLockedError,
    RepositoryMissingError,
    ResticClient,
    ResticError,
    WrongPasswordError,
)
from src.clients.storage.scratch import ScratchFolder
from src.config.database import DatabaseSettings
from src.config.queue import TaskQueues
from src.core.logging import get_logger
from src.db.repos import (
    backup_databases as databases,
    backup_runs as runs_repo,
    backup_targets as targets_repo,
    jobs as jobs_repo,
    queue_controls,
)
from src.db.session import deployment_tx
from src.domain import backup_policy as policy, backup_words as words
from src.domain.job_failure import JobFailedError
from src.domain.maintenance import REASON_RESTORE, RestoreJournal
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.config_common import JobRefWire
from src.services.backup import (
    dump_restore,
    maintenance_writer as writer,
    restore_accounts,
    restore_settings,
    swap,
    targets,
    verify,
)
from src.services.backup.maintenance_writer import MaintenanceWriteError
from src.services.backup.manifest import MANIFEST_FILE
from src.services.backup.runs import MANIFEST_FOLDER
from src.services.jobs.service import start_job
from src.services.rejections import rejection
from src.utils import maintenance_state
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.backup_runs import RunRow
    from src.db.repos.backup_targets import TargetRow
    from src.db.repos.jobs import CarriedJob
    from src.domain.maintenance import PausedJob
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

JOB_KIND: Final = 'backup_restore'
JOB_LABEL: Final = 'Restore'
PG_VOLUME: Final = Path('/pgdata')
"""The worker's read-only view of the PostgreSQL volume (an empty folder of it): only its free space is read."""
CRITICAL_SHARE: Final = 0.05
"""The share of the PostgreSQL volume a restore leaves free on top of what it needs, so the live database keeps
room to write while both copies exist."""
NAME_MAX: Final = 63
"""PostgreSQL's longest identifier (``NAMEDATALEN - 1``)."""
MANIFEST_TIMEOUT_S: Final = 600.0
_REASON = 'restore: the targets, the points and the queue controls are deployment-wide'


class PrepareError(Exception):
    """The prepare stops: ``code`` is the served refusal (``None``: a failure with no code of its own)."""

    def __init__(self, code: str | None, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PrepareRequest:
    """What the job was asked and read before anything is made."""

    run_id: uuid.UUID
    target: TargetRow
    point: RunRow
    live: str
    stamp: str
    live_targets: tuple[Mapping[str, Any], ...]
    job: CarriedJob | None = None
    """The ``backup_restore`` job's own row in the live database, written into the restore database as finished."""

    @property
    def restore_db(self) -> str:
        return f'{self.live}_restore_{self.stamp}'

    @property
    def before_db(self) -> str:
        return f'{self.live}_before_{self.stamp}'


@dataclass(frozen=True)
class PrepareDeps:
    """The prepare's collaborators: the cluster, the repository and the queue."""

    kept_databases: Callable[[], list[str]]
    drop_leftovers: Callable[[], None]
    free_and_total: Callable[[], tuple[int, int]]
    restore: Callable[[PrepareRequest], None]
    """``restic dump`` to scratch, then ``pg_restore`` and the migrations into the restore database."""
    copy_database_settings: Callable[[PrepareRequest], None]
    count: Callable[[PrepareRequest], dict[str, int]]
    drain: Callable[[list[PausedJob]], None]
    """Wait for the requests in flight and stop running work (``swap.drain_running_work``), just before ``seed``
    reads the live database; the list gets the jobs it paused."""
    resume: Callable[[Sequence[PausedJob]], None]
    """Run them again: the restore did not happen."""
    seed: Callable[[PrepareRequest], None]
    drop: Callable[[str], None]
    send_swap: Callable[[str], None]


def prepared_result(request: PrepareRequest) -> dict[str, Any]:
    """What the job ends with, as the live database and the restored one both record it."""
    return {'run_id': str(request.run_id), 'status': 'prepared', 'restore_db': request.restore_db}


def pooler_in_path(settings: DatabaseSettings) -> bool:
    """A pooler would hold connections to the old database across the swap."""
    return settings.pooler != 'none' or settings.host != settings.direct_host


def restore_held() -> bool:
    """Whether a restore holds the install (an unreadable maintenance file counts as held: fail closed)."""
    try:
        held = maintenance_state.load(maintenance_state.state_path())
    except maintenance_state.MaintenanceUnreadableError:
        return True
    return held is not None and (held.state.level != 'off' or held.journal is not None)


def confirm_phrase(point: RunRow, target: TargetRow) -> str:
    """The phrase the screen serves for the point (one definition: the restore point's wire)."""
    return targets.restore_point_wire(point, target, estimate=None, now_counts=None).confirm_phrase


def space_needed(database_bytes: int, volume_bytes: int) -> int:
    return int(database_bytes * policy.SPACE_FACTOR + volume_bytes * CRITICAL_SHARE)


def manifest_complete(document: Any) -> bool:
    """Whether a manifest holds what the prepare checks against: the row counts and the database's size."""
    return (
        isinstance(document, dict)
        and isinstance(document.get('row_counts'), dict)
        and isinstance(document.get('database_size_bytes'), int)
    )


def _no_manifest(why: str) -> PrepareError:
    return PrepareError('verify_mismatch', f'{words.RESTORE_NO_MANIFEST} ({why})')


def manifest_of(client: ResticClient, point: RunRow, scratch: Path) -> dict[str, Any]:
    """The point's manifest: its row's, else the ``manifest.json`` of its last file snapshot.

    A point the reconcile listed (a database that never saw the run: a new install, or a restored copy older than
    the run) has a row without a manifest; the run wrote one into its last file pass, in its ``manifest`` folder.

    Raises:
        PrepareError: ``verify_mismatch`` when neither holds a complete manifest: a restore never goes on without
            the counts to check and the size to make room for.
    """
    if manifest_complete(point.manifest):
        return dict(point.manifest or {})
    found = client.snapshots(
        timeout_s=MANIFEST_TIMEOUT_S, tags=['op', f'run:{point.run_id}', 'files']
    )
    if not found:
        raise _no_manifest('the backup holds no file copy')
    last = max(found, key=lambda s: s.time)
    folders = [p for p in last.paths if PurePosixPath(p).name == MANIFEST_FOLDER]
    if len(folders) != 1:
        raise _no_manifest('its last file copy holds no manifest folder')
    written = scratch / MANIFEST_FILE
    try:
        client.dump(
            last.id,
            str(PurePosixPath(folders[0]) / MANIFEST_FILE),
            written,
            timeout_s=MANIFEST_TIMEOUT_S,
        )
        document = json.loads(written.read_text(encoding='utf-8'))
    except (ResticError, OSError, ValueError) as exc:
        raise _no_manifest(type(exc).__name__) from exc
    finally:
        written.unlink(missing_ok=True)
    if not manifest_complete(document):
        raise _no_manifest('the manifest has no row counts or database size')
    return dict(document)


def with_manifest(request: PrepareRequest, client: ResticClient, scratch: Path) -> PrepareRequest:
    """``request`` whose point carries its complete manifest (:func:`manifest_of`)."""
    return replace(
        request, point=replace(request.point, manifest=manifest_of(client, request.point, scratch))
    )


def prepare(request: PrepareRequest, deps: PrepareDeps) -> RestoreJournal:
    """Steps 2 to 8 (the caller refused step 1's cases): the journal written, the swap sent.

    Raises:
        PrepareError: a refusal or a failure; the restore database is dropped and maintenance left.
    """
    if len(request.before_db) > NAME_MAX or len(request.restore_db) > NAME_MAX:
        raise PrepareError(None, f'the database name {request.live!r} is too long for a restore')
    if deps.kept_databases():
        raise PrepareError('kept_database_exists', words.ERROR_WORDS['kept_database_exists'])
    try:
        writer.enter('read_only', REASON_RESTORE, str(request.run_id))
    except MaintenanceWriteError as exc:
        raise PrepareError('restore_running', words.ERROR_WORDS['restore_running']) from exc
    paused: list[PausedJob] = []
    try:
        journal = _beside_live(request, deps, paused)
    except Exception:
        try:
            deps.drop(request.restore_db)
        finally:
            writer.leave()
            deps.resume(paused)
        raise
    try:
        deps.send_swap(str(request.run_id))
    except task_queue.QueueUnavailableError as exc:
        # The journal is written, so the restore is prepared: failing the job now would report a failure
        # that the stall tick then turns into a restore.
        logger.warning('restore_swap_not_sent', run_id=str(request.run_id), error=str(exc))
    return journal


def drop_restore_databases(settings: DatabaseSettings) -> None:
    """Every restore database a prepare left: nothing else uses that name, and the database kept from before a
    restore has another (``<live>_before_<stamp>``)."""
    server = dump_restore.Server(settings, bootstrap_roles=False)
    with dump_restore.open_maintenance(server) as conn:
        for name in databases.list_databases(conn, f'{settings.name}_restore_'):
            databases.drop_database(conn, name)


def remove_dead_prepare(settings: DatabaseSettings, run_id: str) -> None:
    """What a killed prepare left behind: its restore database and its scratch folder (the dump)."""
    ScratchFolder(run_id).remove()
    drop_restore_databases(settings)


def take_back_dead_prepare(run_id: str, remove: Callable[[], None]) -> bool:
    """End the maintenance of a prepare that died before its journal; whether there was one to end.

    Run by ``op.backup.swap``, whose one worker slot a live prepare would still hold. It acts only while the
    maintenance is this run's restore and no journal was written: the live database has not been touched. The
    maintenance ends even when the leftovers cannot be removed (the next restore removes them), so the library is
    never left read-only.
    """
    held = maintenance_state.load(maintenance_state.state_path())
    if (
        held is None
        or held.journal is not None
        or held.state.run_id != run_id
        or held.state.reason != REASON_RESTORE
    ):
        return False
    logger.warning('restore_prepare_taken_back', run_id=run_id)
    try:
        remove()
    finally:
        writer.leave()
    return True


def _beside_live(
    request: PrepareRequest, deps: PrepareDeps, paused: list[PausedJob]
) -> RestoreJournal:
    if not manifest_complete(request.point.manifest):
        raise _no_manifest('the restore point has no manifest')
    deps.drop_leftovers()
    free, total = deps.free_and_total()
    size = int((request.point.manifest or {})['database_size_bytes'])
    if free < space_needed(size, total):
        raise PrepareError('not_enough_space', words.RESTORE_NO_ROOM)
    deps.restore(request)
    deps.copy_database_settings(request)
    manifest = request.point.manifest or {}
    _checked, differing = verify.compare_counts(
        manifest['row_counts'],
        deps.count(request),
        manifest.get('excluded_table_data', []),
    )
    if differing:
        named = '; '.join(
            f'{table}: {found} restored, {recorded} recorded'
            for table, found, recorded in differing[:5]
        )
        raise PrepareError('verify_mismatch', f'the restored copy differs: {named}')
    deps.drain(paused)
    deps.seed(request)
    journal = RestoreJournal(
        run_id=str(request.run_id),
        target_id=str(request.target.target_id),
        stamp=request.stamp,
        step=0,
        restore_db=request.restore_db,
        before_db=request.before_db,
        updated_at=now_iso(),
        paused_jobs=paused,
    )
    writer.advance(0, 'read_only', journal)
    return journal


# --- the route --------------------------------------------------------------------------------------------


def _uuid(raw: str, what: str) -> uuid.UUID:
    parsed = parse_dashed(raw)
    if parsed is None:
        raise rejection(404, 'not_found', f'There is no {what} {raw}.')
    return parsed


async def _target_and_point(
    session: AsyncSession, target_id: uuid.UUID, run_id: uuid.UUID
) -> tuple[TargetRow | None, RunRow | None]:
    async with deployment_tx(session, _REASON):
        target = await targets_repo.get_by_id(session, target_id)
        if target is None:
            return None, None
        return target, await runs_repo.point(session, target.target_key, run_id)


async def start_restore(
    session: AsyncSession, target_id: str, run_id: str, confirm: str
) -> JobRefWire:
    """``POST /curation/backup/restore``: start the prepare of a restore to the point ``run_id``.

    Raises:
        RequestRejectedError: 404 for an unknown target or point; 422 when ``confirm`` is not the point's phrase;
            409 ``job_busy`` while another backup job runs.
    """
    target, point = await _target_and_point(
        session, _uuid(target_id, 'backup place'), _uuid(run_id, 'restore point')
    )
    if target is None or point is None:
        raise rejection(404, 'not_found', f'There is no restore point {run_id}.')
    if confirm != confirm_phrase(point, target):
        raise rejection(422, 'invalid_request', words.RESTORE_CONFIRM_MISMATCH)
    started = await start_job(
        session,
        JOB_KIND,
        None,
        params={'target_id': target_id, 'run_id': run_id, 'confirm': confirm},
        requested_by='api',
    )
    return JobRefWire(kind=JOB_KIND, kind_label=JOB_LABEL, id=str(started.job.id), label=JOB_LABEL)


# --- the job ----------------------------------------------------------------------------------------------


def target_document(target: TargetRow) -> dict[str, Any]:
    values = {f: getattr(target, f) for f in runs_repo.TARGET_FIELDS}
    values['target_id'] = str(target.target_id)
    values['include_sources'] = list(target.include_sources)
    return values


def _restic_code(exc: ResticError) -> str | None:
    for kind, code in (
        (RepositoryMissingError, 'target_missing'),
        (WrongPasswordError, 'wrong_password'),
        (RepositoryLockedError, 'repository_locked'),
    ):
        if isinstance(exc, kind):
            return code
    return None


def _revision_of(point: RunRow) -> str | None:
    """The schema revision of the point's dump: its row's, else its manifest's."""
    return point.schema_revision or (point.manifest or {}).get('schema_revision')


class LiveDeps:
    """The real collaborators of :func:`prepare` on the live server."""

    def __init__(self, settings: DatabaseSettings, target: TargetRow, scratch: Path) -> None:
        self.settings = settings
        self.server = dump_restore.Server(settings, bootstrap_roles=False)
        self.target = target
        self.scratch = scratch

    def kept_databases(self) -> list[str]:
        with dump_restore.open_maintenance(self.server) as conn:
            return databases.list_databases(conn, f'{self.settings.name}_before_')

    def drop_leftovers(self) -> None:
        drop_restore_databases(self.settings)

    def drop(self, name: str) -> None:
        with dump_restore.open_maintenance(self.server) as conn:
            databases.drop_database(conn, name)

    @staticmethod
    def free_and_total() -> tuple[int, int]:
        usage = shutil.disk_usage(PG_VOLUME)
        return usage.free, usage.total

    def restore(self, request: PrepareRequest) -> None:
        with dump_restore.open_maintenance(self.server) as conn:
            spec = databases.read_spec(conn, self.settings.name)
        if spec is None:
            raise PrepareError(
                None, f'the live database {self.settings.name!r} is not on its server'
            )
        client = targets.restic_client_for(self.target)
        dump = dump_restore.dump_to_scratch(client, request.point, self.scratch)
        revision = _revision_of(request.point)
        try:
            dump_restore.restore_into(
                self.server,
                request.restore_db,
                dump,
                spec,
                schema_revision=revision,
                allow_live=True,
            )
        finally:
            dump.unlink(missing_ok=True)

    def copy_database_settings(self, request: PrepareRequest) -> None:
        with dump_restore.open_maintenance(self.server) as conn:
            grants = runs_repo.database_grants(conn, self.settings.name)
            if grants is None:
                raise PrepareError(None, f'the live database {self.settings.name!r} is gone')
            runs_repo.apply_grants(conn, request.restore_db, grants)
            settings = runs_repo.database_role_settings(conn, self.settings.name)
            runs_repo.apply_role_settings(conn, request.restore_db, settings)

    def count(self, request: PrepareRequest) -> dict[str, int]:
        return dump_restore.count_tables(self.server, request.restore_db, allow_live=True)

    def seed(self, request: PrepareRequest) -> None:
        live_engine = swap.super_engine(self.settings, self.settings.name, autocommit=False)
        engine = swap.super_engine(self.settings, request.restore_db, autocommit=False)
        try:
            with Session(live_engine) as live, Session(engine) as session, session.begin():
                live.connection(
                    execution_options={
                        'isolation_level': 'REPEATABLE READ',
                        'postgresql_readonly': True,
                    }
                )
                runs_repo.copy_targets(session, request.live_targets)
                carried = restore_accounts.copy_live_security_state(live, session)
                detail: dict[str, Any] = {
                    'point': str(request.point.run_id),
                    'accounts': carried.as_detail(),
                }
                revision = _revision_of(request.point)
                if revision is not None and restore_settings.predates_settings(revision):
                    detail['settings'] = restore_settings.copy_imported_settings(live, session)
                written = runs_repo.insert_restore_running(
                    session,
                    run_id=request.run_id,
                    target_id=request.target.target_id,
                    started_at=swap.started_at(request.stamp),
                    detail=detail,
                    kind=swap.RESTORE_KIND,
                )
                if not written:
                    raise PrepareError(
                        None, 'the restore database holds no row for the backup place'
                    )
                if request.job is not None:
                    jobs_repo.insert_finished_copy(session, request.job, prepared_result(request))
        finally:
            engine.dispose()
            live_engine.dispose()

    @staticmethod
    def send_swap(run_id: str) -> None:
        task_queue.enqueue(swap.SWAP_TASK, job_id=run_id)

    def deps(self) -> PrepareDeps:
        return PrepareDeps(
            kept_databases=self.kept_databases,
            drop_leftovers=self.drop_leftovers,
            free_and_total=self.free_and_total,
            restore=self.restore,
            copy_database_settings=self.copy_database_settings,
            count=self.count,
            drain=swap.drain_running_work,
            resume=swap.resume_jobs,
            seed=self.seed,
            drop=self.drop,
            send_swap=self.send_swap,
        )


async def _refusal(ctx: JobContext, settings: DatabaseSettings) -> str | None:
    if restore_held():
        return 'restore_running'
    async with ctx.session() as session:
        paused = await session.run_sync(
            lambda sync: queue_controls.is_paused(sync, TaskQueues.BACKUP)
        )
    if paused:
        return 'backup_queue_paused'
    if pooler_in_path(settings):
        return 'pooler_in_path'
    return None


async def _request(ctx: JobContext, settings: DatabaseSettings) -> PrepareRequest:
    target_id = uuid.UUID(str(ctx.params.get('target_id') or ''))
    run_id = uuid.UUID(str(ctx.params.get('run_id') or ''))
    async with ctx.session() as session:
        target = await targets_repo.get_by_id(session, target_id)
        point = (
            None if target is None else await runs_repo.point(session, target.target_key, run_id)
        )
        live_targets = await targets_repo.list_all(session)
        job = await session.run_sync(lambda sync: jobs_repo.get_carried(sync, ctx.job_id))
    if target is None or point is None:
        raise JobFailedError('not_found', f'There is no restore point {run_id}.')
    if str(ctx.params.get('confirm') or '') != confirm_phrase(point, target):
        raise JobFailedError('invalid_request', words.RESTORE_CONFIRM_MISMATCH)
    return PrepareRequest(
        run_id=uuid.UUID(str(ctx.job_id)),
        target=target,
        point=point,
        live=settings.name,
        stamp=dt.datetime.now(dt.UTC).strftime(swap.STAMP_FORMAT),
        live_targets=tuple(target_document(t) for t in live_targets),
        job=job,
    )


async def run_restore_job(ctx: JobContext) -> dict[str, Any]:
    """``backup_restore``: prepare the restore the job's parameters name, then hand it to the swap."""
    settings = DatabaseSettings.from_env()
    request = await _request(ctx, settings)
    code = await _refusal(ctx, settings)
    if code is not None:
        raise JobFailedError(code, words.ERROR_WORDS[code])
    with ScratchFolder(str(ctx.job_id)) as scratch:
        live = LiveDeps(settings, request.target, scratch.path)
        try:
            client = targets.restic_client_for(request.target)
            request = await asyncio.to_thread(with_manifest, request, client, scratch.path)
            journal = await asyncio.to_thread(prepare, request, live.deps())
        except PrepareError as exc:
            raise JobFailedError(exc.code or 'restore_failed', _served(exc)) from exc
        except dump_restore.DumpRestoreError as exc:
            code = exc.code or 'restore_failed'
            raise JobFailedError(code, words.ERROR_WORDS.get(code, words.RESTORE_FAILED)) from exc
        except ResticError as exc:
            code = _restic_code(exc) or 'restore_failed'
            raise JobFailedError(code, words.ERROR_WORDS.get(code, words.RESTORE_FAILED)) from exc
    logger.info('restore_prepared', run_id=journal.run_id, restore_db=journal.restore_db)
    return prepared_result(request)


def _served(exc: PrepareError) -> str:
    if exc.code is not None and exc.code in words.ERROR_WORDS:
        return words.ERROR_WORDS[exc.code]
    logger.warning('restore_prepare_failed', code=exc.code, error=str(exc))
    return words.RESTORE_FAILED if exc.code != 'not_enough_space' else words.RESTORE_NO_ROOM

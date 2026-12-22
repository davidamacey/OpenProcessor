"""The statements over ``backup_runs``: what each target did (chapter 11).

A run row is the served index of the repository: the repository is the truth of which restore points exist
(``reconcile``). Every list is paged by ``run_key`` (keyset, never ``OFFSET``). The statements the screen reads
for a whole page of targets are one statement each over every target (a ``LATERAL`` per target, never a query
per row). Functions take the caller's session and never commit.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import psycopg
from psycopg import sql
from sqlalchemy import ARRAY, Text, bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from src.db.repos.queue_controls import RunningJob
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.engine import Connection
    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session

RUN_COLUMNS: Final = (
    'r.run_key, r.run_id, r.target_key, r.job_id, r.kind, r.status, r.started_at, r.finished_at, '
    'r.db_snapshot, r.files_snapshots, r.schema_revision, r.manifest, r.bytes_added, r.error_code, '
    'r.verified_at, r.verify, r.forgotten_at, r.detail'
)
_FIELDS: Final = tuple(c.strip().removeprefix('r.') for c in RUN_COLUMNS.split(','))

_PER_TARGET: Final = (
    'SELECT t.target_id, {columns} FROM backup_targets t CROSS JOIN LATERAL ('
    'SELECT * FROM backup_runs x WHERE x.target_key = t.target_key AND {where} ORDER BY {order} LIMIT 1'
    ') r'
)
R5_LAST_RUN_SQL: Final = _PER_TARGET.format(
    columns=RUN_COLUMNS, where="x.kind = 'backup'", order='x.run_key DESC'
)
"""R5, every target's newest backup run, whatever its end (``ix_backup_runs_target``)."""
R6_LAST_SUCCESS_SQL: Final = _PER_TARGET.format(
    columns=RUN_COLUMNS,
    where="x.kind = 'backup' AND x.status IN ('succeeded', 'partial') AND x.forgotten_at IS NULL",
    order='x.run_key DESC',
)
"""R6, every target's newest restore point (``ix_backup_runs_points``)."""
R7_LAST_VERIFIED_SQL: Final = _PER_TARGET.format(
    columns=RUN_COLUMNS, where='x.verified_at IS NOT NULL', order='x.verified_at DESC'
)
"""R7, every target's run whose restore test passed most recently (``ix_backup_runs_verified``): when a test is due."""
R14_LAST_GOOD_SQL: Final = _PER_TARGET.format(
    columns=RUN_COLUMNS,
    where="x.kind = 'backup' AND x.verified_at IS NOT NULL",
    order='x.run_key DESC',
)
"""R14, every target's newest-made backup that passed a restore test (``ix_backup_runs_target`` backwards): the last
good backup. A backup tested late does not outrank a newer one that was tested earlier."""
R8_KEPT_SQL: Final = (
    f'SELECT t.target_id, {RUN_COLUMNS} FROM backup_targets t CROSS JOIN LATERAL ('  # nosec B608  constants only
    "SELECT * FROM backup_runs x WHERE x.target_key = t.target_key AND x.status = 'succeeded' "
    "AND x.kind IN ('restore', 'restore_undo', 'restore_discard') ORDER BY x.run_key DESC LIMIT 1"
    ') r ORDER BY r.run_key DESC LIMIT 1'
)
"""R8, the newest restore, undo or discard of the install (``ix_backup_runs_target`` per target): the
newest one is a ``restore`` while a database from before it is kept."""


@dataclass(frozen=True)
class RunRow:
    run_key: int
    run_id: uuid.UUID
    target_key: int
    target_id: uuid.UUID
    job_id: uuid.UUID | None
    kind: str
    status: str
    started_at: dt.datetime
    finished_at: dt.datetime | None
    db_snapshot: str | None
    files_snapshots: list[str]
    schema_revision: str | None
    manifest: dict[str, Any] | None
    bytes_added: int | None
    error_code: str | None
    verified_at: dt.datetime | None
    verify: dict[str, Any] | None
    forgotten_at: dt.datetime | None
    detail: dict[str, Any] | None


def _run(row: Any) -> RunRow:
    values = {name: row._mapping[name] for name in _FIELDS}
    return RunRow(target_id=row._mapping['target_id'], **values)


async def _per_target(session: AsyncSession, statement: str) -> dict[int, RunRow]:
    rows = [_run(r) for r in await session.execute(text(statement))]
    return {r.target_key: r for r in rows}


async def last_runs(session: AsyncSession) -> dict[int, RunRow]:
    """R5: each target's newest backup run, by ``target_key``."""
    return await _per_target(session, R5_LAST_RUN_SQL)


async def last_successes(session: AsyncSession) -> dict[int, RunRow]:
    """R6: each target's newest restore point."""
    return await _per_target(session, R6_LAST_SUCCESS_SQL)


async def last_verified(session: AsyncSession) -> dict[int, RunRow]:
    """R7: each target's run whose restore test passed most recently."""
    return await _per_target(session, R7_LAST_VERIFIED_SQL)


async def last_good(session: AsyncSession) -> dict[int, RunRow]:
    """R14: each target's newest-made backup that passed a restore test."""
    return await _per_target(session, R14_LAST_GOOD_SQL)


async def newest_restore_step(session: AsyncSession) -> RunRow | None:
    """R8: the install's newest finished restore, undo or discard, or ``None`` before the first."""
    row = (await session.execute(text(R8_KEPT_SQL))).first()
    return None if row is None else _run(row)


# --- the pages of runs and restore points -----------------------------------------------------------------

FIRST_AFTER: Final = 2**63 - 1
"""``run_key < FIRST_AFTER`` is every run: one statement for the first page and the next ones."""
_PAGE: Final = (
    'SELECT {columns}, t.target_id FROM backup_runs r JOIN backup_targets t ON t.target_key = r.target_key '
    'WHERE r.target_key = :target_key AND r.run_key < :after{where} ORDER BY r.run_key DESC LIMIT :limit'
)
_POINTS_WHERE: Final = (
    " AND r.kind = 'backup' AND r.status IN ('succeeded', 'partial') AND r.forgotten_at IS NULL"
)
R1_RUNS_SQL: Final = _PAGE.format(columns=RUN_COLUMNS, where='')  # nosec B608  constants only
"""R1, a target's runs newest first, after a cursor (``ix_backup_runs_target``)."""
R2_POINTS_SQL: Final = _PAGE.format(columns=RUN_COLUMNS, where=_POINTS_WHERE)  # nosec B608  constants only
"""R2, a target's restore points newest first, after a cursor (``ix_backup_runs_points``)."""
_COUNT: Final = 'SELECT count(*) FROM (SELECT 1 FROM backup_runs r WHERE r.target_key = :target_key{where} LIMIT :cap) c'
R1_COUNT_SQL: Final = _COUNT.format(where='')  # nosec B608  constants only
R2_COUNT_SQL: Final = _COUNT.format(where=_POINTS_WHERE)  # nosec B608  constants only
"""The capped counts of the two lists: they stop at ``cap`` rows."""
R10_LAST_RESTORE_SQL: Final = (
    f'SELECT t.target_id, {RUN_COLUMNS} FROM backup_targets t CROSS JOIN LATERAL ('  # nosec B608  constants only
    "SELECT * FROM backup_runs x WHERE x.target_key = t.target_key AND x.kind = 'restore' "
    "AND x.status = 'succeeded' ORDER BY x.run_key DESC LIMIT 1) r ORDER BY r.run_key DESC LIMIT 1"
)
"""R10, the install's newest finished restore (``ix_backup_runs_target`` per target): its time scales the estimate."""
COUNTED_TABLES: Final = ('photos', 'claims')
"""The tables whose growth since a restore point is told: photos, and claims (what a person decided)."""
R11_ESTIMATES_SQL: Final = text(
    'SELECT c.relname AS name, c.reltuples::bigint AS n FROM pg_class c '
    "WHERE c.oid = ANY (ARRAY['photos'::regclass, 'claims'::regclass])"
)
"""R11, the catalogue's row estimates now (``pg_class`` by oid): never a ``count(*)`` in a request. ``-1`` is a
table nobody has analysed yet."""


async def runs_page(session: AsyncSession, target_key: int, after: int, limit: int) -> list[RunRow]:
    """R1: up to ``limit`` of the target's runs older than ``after``, newest first."""
    rows = await session.execute(
        text(R1_RUNS_SQL), {'target_key': target_key, 'after': after, 'limit': limit}
    )
    return [_run(r) for r in rows]


async def points_page(
    session: AsyncSession, target_key: int, after: int, limit: int
) -> list[RunRow]:
    """R2: up to ``limit`` of the target's restore points older than ``after``, newest first."""
    rows = await session.execute(
        text(R2_POINTS_SQL), {'target_key': target_key, 'after': after, 'limit': limit}
    )
    return [_run(r) for r in rows]


async def count_runs(session: AsyncSession, target_key: int, cap: int, *, points: bool) -> int:
    """How many runs (or restore points) the target has, stopping at ``cap``."""
    statement = R2_COUNT_SQL if points else R1_COUNT_SQL
    return int(
        (
            await session.execute(text(statement), {'target_key': target_key, 'cap': cap})
        ).scalar_one()
    )


async def last_restore(session: AsyncSession) -> RunRow | None:
    """R10: the newest finished restore of the install, or ``None`` before the first."""
    row = (await session.execute(text(R10_LAST_RESTORE_SQL))).first()
    return None if row is None else _run(row)


async def table_estimates(session: AsyncSession) -> dict[str, int]:
    """R11: the catalogue's row estimate of each of ``COUNTED_TABLES`` (``-1``: not analysed yet)."""
    return {str(r.name): int(r.n) for r in await session.execute(R11_ESTIMATES_SQL)}


def table_estimates_now(session: Session) -> dict[str, int]:
    """R11 inside the restore's own transaction: the estimates of ``COUNTED_TABLES`` of the restored database."""
    return {str(r.name): int(r.n) for r in session.execute(R11_ESTIMATES_SQL)}


# --- the reconcile -------------------------------------------------------------------------------------

R4_INSERT_POINTS_SQL: Final = text(
    'INSERT INTO backup_runs (run_id, target_key, kind, status, started_at, finished_at, db_snapshot, '
    "files_snapshots) SELECT p.run_id, :target_key, 'backup', 'succeeded', p.started_at, p.finished_at, "
    'p.db_snapshot, p.files_snapshots FROM jsonb_to_recordset(:points) AS p(run_id uuid, '
    'started_at timestamptz, finished_at timestamptz, db_snapshot text, files_snapshots text[]) '
    'ON CONFLICT DO NOTHING RETURNING run_key'
).bindparams(bindparam('points', type_=JSONB))
"""R4, the reconcile's upsert: a point of the repository the index lacks, keyed by ``(target_key, db_snapshot)``
(``uq_backup_runs_snapshot``) and by ``run_id`` (``uq_backup_runs_run_id``). A row that exists is left as it is."""
R13_MARK_FORGOTTEN_SQL: Final = text(
    'UPDATE backup_runs r SET forgotten_at = now() WHERE r.target_key = :target_key '
    "AND r.kind = 'backup' AND r.forgotten_at IS NULL AND r.db_snapshot IS NOT NULL "
    'AND NOT EXISTS (SELECT 1 FROM unnest(:present) AS s(id) WHERE starts_with(s.id, r.db_snapshot)) '
    'RETURNING r.run_key'
).bindparams(bindparam('present', type_=ARRAY(Text())))
"""R13, the runs whose dump retention removed (``ix_backup_runs_target``). A stored id may be the short form restic
prints after a backup, the listing gives the full one: the match is by prefix."""


R4_ADOPT_POINTS_SQL: Final = text(
    "UPDATE backup_runs r SET status = 'succeeded', finished_at = p.finished_at, db_snapshot = p.db_snapshot, "
    'files_snapshots = p.files_snapshots FROM jsonb_to_recordset(:points) AS p(run_id uuid, '
    'started_at timestamptz, finished_at timestamptz, db_snapshot text, files_snapshots text[]) '
    "WHERE r.run_id = p.run_id AND r.target_key = :target_key AND r.kind = 'backup' AND r.status = 'running' "
    'AND r.db_snapshot IS NULL RETURNING r.run_key'
).bindparams(bindparam('points', type_=JSONB))
"""R4, the other half: a run the repository holds completely whose row still says ``running`` with no snapshot is the
run a dump was taken in (a restored database holds the row as it was when the dump began), or one whose worker
stopped after its last file pass. The run's tag (``run:<run_id>``) names the row; it is closed as a restore point."""


async def insert_missing_points(
    session: AsyncSession, target_key: int, points: Sequence[Mapping[str, Any]]
) -> int:
    """R4: add the repository's complete runs the index does not hold, and close the ``running`` row of a run the
    repository holds (each a mapping of ``run_id``, ``started_at``, ``finished_at``, ``db_snapshot``,
    ``files_snapshots``, as JSON scalars); how many points were added or adopted."""
    if not points:
        return 0
    arguments = {'target_key': target_key, 'points': list(points)}
    adopted = await session.execute(R4_ADOPT_POINTS_SQL, arguments)
    inserted = await session.execute(R4_INSERT_POINTS_SQL, arguments)
    return len(adopted.all()) + len(inserted.all())


async def mark_forgotten(
    session: AsyncSession, target_key: int, present_snapshots: Sequence[str]
) -> int:
    """R13: mark the target's runs whose dump is not among ``present_snapshots``; how many were marked."""
    rows = await session.execute(
        R13_MARK_FORGOTTEN_SQL, {'target_key': target_key, 'present': list(present_snapshots)}
    )
    return len(rows.all())


# --- a run's own rows ----------------------------------------------------------------------------------

INSERT_RUNNING_SQL: Final = text(
    'INSERT INTO backup_runs (run_id, target_key, job_id, kind, status) '
    "VALUES (:run_id, :target_key, :job_id, 'backup', 'running')"
)
"""One insert; the unique ``run_id`` is the idempotency key of a redelivered job."""
FAIL_STALE_SQL: Final = text(
    "UPDATE backup_runs SET status = 'failed', finished_at = now(), error_code = 'backup_interrupted' "
    "WHERE target_key = :target_key AND kind = 'backup' AND status = 'running' RETURNING run_key"
)
"""A run left ``running`` by a worker that stopped: only one backup job runs at a time (the exclusive group), so
every running backup row of the target is stale when a new run starts (``ix_backup_runs_target``)."""
FINISH_SQL: Final = text(
    'UPDATE backup_runs SET status = :status, finished_at = now(), error_code = :error_code, '
    'db_snapshot = :db_snapshot, files_snapshots = :files_snapshots, schema_revision = :schema_revision, '
    'manifest = :manifest, bytes_added = :bytes_added WHERE run_id = :run_id'
).bindparams(bindparam('files_snapshots', type_=ARRAY(Text())), bindparam('manifest', type_=JSONB))
"""The end of a run, by the unique ``run_id`` (``uq_backup_runs_run_id``)."""
R9_LAST_BYTES_SQL: Final = text(
    "SELECT bytes_added FROM backup_runs WHERE target_key = :target_key AND kind = 'backup' "
    "AND status = 'succeeded' ORDER BY run_key DESC LIMIT 1"
)
"""R9, what the target's last good run added (``ix_backup_runs_target`` backwards): the free-space rule."""
KEYS_HELD_SQL: Final = text(
    'SELECT DISTINCT h.storage_key FROM projects pr '
    'CROSS JOIN LATERAL (SELECT ph.storage_key FROM photos ph '
    'WHERE ph.project_id = pr.id AND ph.storage_key = ANY(:keys)) h'
).bindparams(bindparam('keys', type_=ARRAY(Text())))
"""The storage keys among a short list that some photo of any library holds: a few unreadable files at most.
Deployment-wide on purpose (a backup copies every library); one probe of ``ix_photos_storage_key``
(``project_id``, ``storage_key``, ``photo_key``) per project, its leading column bound by the lateral join, as
``erasure_kept._SOURCE_KEYS_HELD`` reads it."""


async def insert_running(
    session: AsyncSession, run_id: uuid.UUID, target_key: int, job_id: uuid.UUID | None
) -> None:
    await session.execute(
        INSERT_RUNNING_SQL, {'run_id': run_id, 'target_key': target_key, 'job_id': job_id}
    )


async def fail_stale(session: AsyncSession, target_key: int) -> int:
    """Mark the target's backup rows that still say ``running`` as failed; how many."""
    return len((await session.execute(FAIL_STALE_SQL, {'target_key': target_key})).all())


async def finish(
    session: AsyncSession,
    run_id: uuid.UUID,
    *,
    status: str,
    error_code: str | None,
    db_snapshot: str | None,
    files_snapshots: Sequence[str],
    schema_revision: str | None,
    manifest: Mapping[str, Any] | None,
    bytes_added: int | None,
) -> None:
    await session.execute(
        FINISH_SQL,
        {
            'run_id': run_id,
            'status': status,
            'error_code': error_code,
            'db_snapshot': db_snapshot,
            'files_snapshots': list(files_snapshots),
            'schema_revision': schema_revision,
            'manifest': None if manifest is None else dict(manifest),
            'bytes_added': bytes_added,
        },
    )


async def last_bytes_added(session: AsyncSession, target_key: int) -> int | None:
    """R9: the bytes the target's newest good backup added, or ``None`` before one."""
    row = (await session.execute(R9_LAST_BYTES_SQL, {'target_key': target_key})).first()
    return None if row is None or row[0] is None else int(row[0])


async def keys_held(session: AsyncSession, keys: Sequence[str]) -> set[str]:
    """The storage keys among ``keys`` a photo holds now (a fresh read)."""
    if not keys:
        return set()
    rows = await session.execute(KEYS_HELD_SQL, {'keys': list(keys)})
    return {r[0] for r in rows}


# --- the schedule's reads and the prune's own rows (lane L-SC) ---------------------------------------------

R14_PENDING_VERIFY_SQL: Final = (
    f'SELECT t.target_id, {RUN_COLUMNS} FROM backup_targets t CROSS JOIN LATERAL ('  # nosec B608  constants only
    "SELECT * FROM backup_runs x WHERE x.target_key = t.target_key AND x.kind = 'backup' "
    "AND x.status IN ('succeeded', 'partial') AND x.forgotten_at IS NULL "
    'ORDER BY x.run_key DESC LIMIT 1) r WHERE r.verify IS NULL'
)
"""R14, each target's newest finished backup when no check has been written for it (the partial index
``ix_backup_runs_points``, whose predicate is the statement's): the tick starts one check per such run."""
R15_LAST_PRUNE_SQL: Final = _PER_TARGET.format(
    columns=RUN_COLUMNS, where="x.kind = 'prune' AND x.status = 'succeeded'", order='x.run_key DESC'
)
"""R15, each target's newest finished prune (``ix_backup_runs_target``): a backup that finished after it is not
yet thinned."""


INSERT_PRUNE_RUNNING_SQL: Final = text(
    'INSERT INTO backup_runs (run_id, target_key, job_id, kind, status) '
    "VALUES (:run_id, :target_key, :job_id, 'prune', 'running')"
)
FAIL_STALE_PRUNE_SQL: Final = text(
    "UPDATE backup_runs SET status = 'failed', finished_at = now() "
    "WHERE target_key = :target_key AND kind = 'prune' AND status = 'running' RETURNING run_key"
)
"""A prune row left ``running`` by a worker that stopped (one backup-group job at a time, so every such row of the
target is stale when a new prune starts; ``ix_backup_runs_target``)."""


async def pending_verifies(session: AsyncSession) -> dict[int, RunRow]:
    """R14: the newest finished backup of each target that has no check yet, by ``target_key``."""
    return await _per_target(session, R14_PENDING_VERIFY_SQL)


async def last_prunes(session: AsyncSession) -> dict[int, RunRow]:
    """R15: each target's newest finished prune, by ``target_key``."""
    return await _per_target(session, R15_LAST_PRUNE_SQL)


R16_FAILED_DUMPS_SQL: Final = text(
    "SELECT db_snapshot FROM backup_runs WHERE target_key = :target_key AND kind = 'backup' "
    "AND status = 'failed' AND db_snapshot IS NOT NULL AND forgotten_at IS NULL"
)
"""R16, the dumps that rows of a target's failed runs record and the repository may still hold
(``ix_backup_runs_target``): the prune removes them."""


async def failed_dumps(session: AsyncSession, target_key: int) -> frozenset[str]:
    """R16."""
    rows = await session.execute(R16_FAILED_DUMPS_SQL, {'target_key': target_key})
    return frozenset(rows.scalars())


async def insert_prune_running(
    session: AsyncSession, run_id: uuid.UUID, target_key: int, job_id: uuid.UUID | None
) -> None:
    await session.execute(
        INSERT_PRUNE_RUNNING_SQL, {'run_id': run_id, 'target_key': target_key, 'job_id': job_id}
    )


async def fail_stale_prunes(session: AsyncSession, target_key: int) -> int:
    """Mark the target's prune rows that still say ``running`` as failed; how many."""
    return len((await session.execute(FAIL_STALE_PRUNE_SQL, {'target_key': target_key})).all())


# --- a verify's rows ------------------------------------------------------------------------------------

RUN_BY_ID_SQL: Final = text(
    f'SELECT {RUN_COLUMNS}, t.target_id FROM backup_runs r '  # nosec B608  constants only
    'JOIN backup_targets t ON t.target_key = r.target_key '
    'WHERE r.run_id = :run_id AND r.target_key = :target_key'
)
"""One run of a target by its wire id (``uq_backup_runs_run_id``): the restore point a person asked to check."""
INSERT_VERIFY_SQL: Final = text(
    'INSERT INTO backup_runs (run_id, target_key, job_id, kind, status) '
    "VALUES (:run_id, :target_key, :job_id, 'verify', 'running')"
)
"""The row a verify job shows in the target's list; the unique ``run_id`` is a redelivered job's idempotency key."""
FINISH_VERIFY_SQL: Final = text(
    'UPDATE backup_runs SET status = :status, finished_at = now(), error_code = :error_code, '
    "verify = :verify WHERE run_id = :run_id AND kind = 'verify'"
).bindparams(bindparam('verify', type_=JSONB))
"""The end of a verify row, by the unique ``run_id`` (``uq_backup_runs_run_id``)."""
RECORD_RESTORE_SQL: Final = text(
    'UPDATE backup_runs SET verify = :verify, '
    'verified_at = CASE WHEN CAST(:passed AS boolean) THEN now() END '
    "WHERE run_id = :run_id AND kind = 'backup'"
).bindparams(bindparam('verify', type_=JSONB))
"""What a restore test found, on the backup run it tested (``uq_backup_runs_run_id``): a pass sets ``verified_at``
(the last good backup), a failure clears it, so a copy that once passed and no longer does is not "good"."""
RECORD_CHECK_SQL: Final = text(
    'UPDATE backup_runs SET verify = :verify '
    "WHERE run_id = :run_id AND kind = 'backup' AND verified_at IS NULL"
).bindparams(bindparam('verify', type_=JSONB))
"""What a repository check found, on the backup run it followed (``uq_backup_runs_run_id``). A check reads
repository data; only a restore test makes a run good, so it never sets ``verified_at`` and never overwrites the
result of a restore test."""
FAIL_STALE_VERIFY_SQL: Final = text(
    "UPDATE backup_runs SET status = 'failed', finished_at = now() "
    "WHERE target_key = :target_key AND kind = 'verify' AND status = 'running' RETURNING run_key"
)
"""Verify rows a worker that stopped left ``running``: one backup job runs at a time (the exclusive group), so
every running verify row of the target is stale when a new verify starts (``ix_backup_runs_target``)."""
ADVANCE_GROUP_SQL: Final = text(
    'UPDATE backup_targets SET check_next_group = (check_next_group % check_groups) + 1, '
    'updated_at = now() WHERE target_key = :target_key'
)
"""The next group of the rotating ``--read-data-subset`` (``backup_targets_pkey``)."""


async def run_by_id(session: AsyncSession, target_key: int, run_id: uuid.UUID) -> RunRow | None:
    """The target's run with this wire id, or ``None``."""
    row = (
        await session.execute(RUN_BY_ID_SQL, {'run_id': run_id, 'target_key': target_key})
    ).first()
    return None if row is None else _run(row)


async def insert_verify_running(
    session: AsyncSession, run_id: uuid.UUID, target_key: int, job_id: uuid.UUID | None
) -> None:
    """The row of a verify that has started."""
    await session.execute(
        INSERT_VERIFY_SQL, {'run_id': run_id, 'target_key': target_key, 'job_id': job_id}
    )


async def finish_verify(
    session: AsyncSession,
    run_id: uuid.UUID,
    *,
    status: str,
    error_code: str | None,
    verify: Mapping[str, Any],
) -> None:
    """End a verify row with its result."""
    await session.execute(
        FINISH_VERIFY_SQL,
        {'run_id': run_id, 'status': status, 'error_code': error_code, 'verify': dict(verify)},
    )


async def record_restore_test(
    session: AsyncSession, run_id: uuid.UUID, verify: Mapping[str, Any], *, passed: bool
) -> None:
    """Write a restore test's result on the backup run it tested."""
    await session.execute(
        RECORD_RESTORE_SQL, {'run_id': run_id, 'verify': dict(verify), 'passed': passed}
    )


async def record_check(session: AsyncSession, run_id: uuid.UUID, verify: Mapping[str, Any]) -> None:
    """Write a repository check's result on the backup run it followed, unless a restore test holds it."""
    await session.execute(RECORD_CHECK_SQL, {'run_id': run_id, 'verify': dict(verify)})


async def fail_stale_verifies(session: AsyncSession, target_key: int) -> int:
    """Mark the target's verify rows that still say ``running`` as failed; how many."""
    return len((await session.execute(FAIL_STALE_VERIFY_SQL, {'target_key': target_key})).all())


async def advance_check_group(session: AsyncSession, target_key: int) -> None:
    """Move the target's rotating check to its next group (the last group is followed by the first)."""
    await session.execute(ADVANCE_GROUP_SQL, {'target_key': target_key})


# --- the manifest's reads, under one exported snapshot (a blocking connection) -----------------------------

EXPORT_SNAPSHOT_SQL: Final = text('SELECT pg_export_snapshot()')
META_SQL: Final = text(
    "SELECT current_setting('server_version') AS server_version, "
    'pg_database_size(current_database()) AS size_bytes, '
    '(SELECT version_num FROM alembic_version LIMIT 1) AS revision'
)
ROW_COUNTS_SQL: Final = text(
    "SELECT CASE WHEN n.nspname = 'public' THEN c.relname ELSE n.nspname || '.' || c.relname END AS name, "
    "(xpath('/row/c/text()', query_to_xml("
    "format('SELECT count(*) AS c FROM %I.%I', n.nspname, c.relname), false, true, '')))[1]::text::bigint AS n "
    'FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace '
    "WHERE c.relkind IN ('r', 'p') AND NOT c.relispartition "
    "AND n.nspname NOT IN ('pg_catalog', 'information_schema') AND n.nspname NOT LIKE 'pg_toast%' "
    "AND NOT EXISTS (SELECT 1 FROM pg_depend d WHERE d.classid = 'pg_class'::regclass "
    "AND d.objid = c.oid AND d.deptype = 'e') ORDER BY 1"
)
"""The exact row count of every table, in one statement under the snapshot: the documented
``query_to_xml`` way to count rows of tables chosen from the catalogue (identifiers quoted by ``%I``)."""
ORIGINALS_SQL: Final = text(
    'SELECT p.project_id, count(*) AS n, coalesce(sum(p.size_bytes), 0)::bigint AS bytes, '
    "encode(sha256(convert_to(string_agg(p.storage_key, E'\\n' ORDER BY p.storage_key COLLATE \"C\"), 'UTF8')), 'hex') "
    'AS keys_sha256 FROM photos p '
    'WHERE p.storage_key COLLATE "C" >= \'store/projects/\' AND p.storage_key COLLATE "C" < \'store/projects0\' '
    "AND p.storage_key ~ '^store/projects/[0-9]+/originals/' GROUP BY p.project_id ORDER BY p.project_id"
)
"""The uploaded originals of each project: count, bytes and a SHA-256 over their sorted keys. A job statement over
the whole table, timed at 500,000 photos by the gate (the range lets ``ix_photos_storage_key_c`` bound it)."""
PING_SQL: Final = text('SELECT 1')


@dataclass(frozen=True)
class MetaRow:
    server_version: str
    size_bytes: int
    revision: str | None


@dataclass(frozen=True)
class OriginalsRow:
    project_id: uuid.UUID
    count: int
    size_bytes: int
    keys_sha256: str


def export_snapshot(conn: Connection) -> str:
    """Begin the snapshot: the exported identifier ``pg_dump --snapshot`` takes."""
    return str(conn.execute(EXPORT_SNAPSHOT_SQL).scalar_one())


def read_meta(conn: Connection) -> MetaRow:
    row = conn.execute(META_SQL).one()
    return MetaRow(str(row.server_version), int(row.size_bytes), row.revision)


def read_row_counts(conn: Connection) -> dict[str, int]:
    return {str(r.name): int(r.n) for r in conn.execute(ROW_COUNTS_SQL)}


def read_originals(conn: Connection) -> list[OriginalsRow]:
    return [
        OriginalsRow(r.project_id, int(r.n), int(r.bytes), str(r.keys_sha256))
        for r in conn.execute(ORIGINALS_SQL)
    ]


def ping(conn: Connection) -> None:
    conn.execute(PING_SQL)


def keys_held_in(conn: Connection, keys: Sequence[str]) -> set[str]:
    """The storage keys among ``keys`` a photo holds in the connection's snapshot."""
    return {r[0] for r in conn.execute(KEYS_HELD_SQL, {'keys': list(keys)})}


# --- the restore: the database swap, on the cluster's maintenance database as the superuser ------------------
# PostgreSQL 18: ALTER DATABASE (``RENAME TO`` is refused for the current database, so these run connected to
# ``postgres``; ``ALLOW_CONNECTIONS false``: "no one can connect"), DROP DATABASE (not in a transaction block;
# ``WITH (FORCE)`` terminates the sessions left), ``pg_terminate_backend(pid, timeout)`` (waits up to ``timeout`` ms
# for the process and answers false when it is still there). Identifiers cannot be bound, so a database name is
# checked against the identifier pattern and quoted by the dialect before it is written into a statement.

_DATABASE_NAME = re.compile(r'^[a-z_][a-z0-9_]{0,62}$')
DATABASES_SQL: Final = text(
    'SELECT datname, datallowconn FROM pg_database WHERE datname = ANY(:names)'
).bindparams(bindparam('names', type_=ARRAY(Text())))
"""Which of the names exist and whether each accepts connections (the catalogue, a handful of rows)."""
TERMINATE_SQL: Final = text(
    'SELECT count(*) FILTER (WHERE NOT pg_terminate_backend(a.pid, :timeout_ms)) AS left_over '
    'FROM pg_stat_activity a WHERE a.datname = :name AND a.pid <> pg_backend_pid()'
)
"""End every other session on one database, waiting for each; how many did not end in time."""
OTHER_SESSIONS_SQL: Final = text(
    'SELECT count(*) FROM pg_stat_activity a WHERE a.datname = :name AND a.pid <> pg_backend_pid()'
)
DATABASE_SIZE_SQL: Final = text('SELECT pg_database_size(:name)')
TRY_SESSION_LOCK_SQL: Final = text('SELECT pg_try_advisory_lock(:class, hashtext(:key))')
SESSION_UNLOCK_SQL: Final = text('SELECT pg_advisory_unlock(:class, hashtext(:key))')
"""A session-level advisory lock (PostgreSQL 18, 9.28.10 "Advisory Lock Functions"): held until unlocked or until
the session ends, whatever happens to the transaction."""


def quoted_database(conn: Connection, name: str) -> str:
    """``name`` quoted for a statement, after the identifier check.

    Raises:
        ValueError: ``name`` is not a plain lower-case PostgreSQL identifier.
    """
    if not _DATABASE_NAME.fullmatch(name):
        raise ValueError(f'not a database name this install makes: {name!r}')
    return str(conn.dialect.identifier_preparer.quote_identifier(name))


def databases(conn: Connection, names: Sequence[str]) -> dict[str, bool]:
    """``{name: accepts connections}`` for those of ``names`` that exist."""
    rows = conn.execute(DATABASES_SQL, {'names': list(names)})
    return {str(r.datname): bool(r.datallowconn) for r in rows}


def set_allow_connections(conn: Connection, name: str, *, allow: bool) -> None:
    flag = 'true' if allow else 'false'
    conn.execute(
        text(f'ALTER DATABASE {quoted_database(conn, name)} WITH ALLOW_CONNECTIONS {flag}')
    )


def terminate_sessions(conn: Connection, name: str, timeout_ms: int) -> int:
    """End the other sessions on ``name``; how many are still there afterwards."""
    conn.execute(TERMINATE_SQL, {'name': name, 'timeout_ms': timeout_ms})
    return int(conn.execute(OTHER_SESSIONS_SQL, {'name': name}).scalar_one())


def swap_databases(conn: Connection, renames: Sequence[tuple[str, str]], opened: str) -> None:
    """Every ``(old, new)`` rename in order, then ``ALLOW_CONNECTIONS true`` on ``opened``: the caller's one
    transaction, so a crash leaves all of it or none (a database rename and ``ALLOW_CONNECTIONS`` are catalog updates
    PostgreSQL 18 allows in a transaction block; only ``SET TABLESPACE`` is refused there, ALTER DATABASE)."""
    for old, new in renames:
        conn.execute(
            text(
                f'ALTER DATABASE {quoted_database(conn, old)} RENAME TO {quoted_database(conn, new)}'
            )
        )
    conn.execute(
        text(f'ALTER DATABASE {quoted_database(conn, opened)} WITH ALLOW_CONNECTIONS true')
    )


def drop_database(conn: Connection, name: str) -> None:
    conn.execute(text(f'DROP DATABASE IF EXISTS {quoted_database(conn, name)} WITH (FORCE)'))


def database_size(conn: Connection, name: str) -> int:
    return int(conn.execute(DATABASE_SIZE_SQL, {'name': name}).scalar_one())


def try_session_lock(conn: Connection, lock_class: int, key: str) -> bool:
    """Take ``(lock_class, hashtext(key))`` for the connection's session; false when another session holds it.

    ``key`` is the live database's name, so two installs on one server do not share the lock."""
    return bool(conn.execute(TRY_SESSION_LOCK_SQL, {'class': lock_class, 'key': key}).scalar_one())


def session_unlock(conn: Connection, lock_class: int, key: str) -> None:
    conn.execute(SESSION_UNLOCK_SQL, {'class': lock_class, 'key': key})


# --- the restore: the work that must stop before the swap (the live database, deployment scope) -------------

LIVE_WORK_CAP: Final = 1000
"""Most running jobs one look reads; a server runs as many jobs as it has workers, far fewer."""
RS1_LIVE_WORK_SQL: Final = text(
    'SELECT id, project_id, kind, status FROM jobs '
    "WHERE status IN ('running', 'cancelling') AND exclusive_group IS DISTINCT FROM 'backup' "
    'ORDER BY id LIMIT :cap'
)
"""RS1, the running jobs outside the group ``backup`` in every project (``ix_jobs_live``)."""


async def live_work(session: AsyncSession) -> list[RunningJob]:
    """RS1: what still runs outside the backup group (at most :data:`LIVE_WORK_CAP`)."""
    rows = await session.execute(RS1_LIVE_WORK_SQL, {'cap': LIVE_WORK_CAP})
    return [RunningJob(r.id, r.project_id, r.kind, r.status) for r in rows]


INSERT_RESTORE_DONE_SQL: Final = text(
    'INSERT INTO backup_runs (run_id, target_key, kind, status, started_at, finished_at, error_code) '
    'SELECT :run_id, t.target_key, :kind, :status, :started_at, now(), :error_code FROM backup_targets t '
    'WHERE t.target_id = :target_id ON CONFLICT (run_id) DO NOTHING RETURNING run_key'
)
"""A restore step that ends in the live database: a restore taken back before the swap (``failed``) or a discard
of the kept database (``uq_backup_runs_run_id``)."""


async def insert_restore_done(
    session: AsyncSession,
    *,
    run_id: uuid.UUID,
    target_id: uuid.UUID,
    kind: str,
    status: str,
    started_at: dt.datetime,
    error_code: str | None,
) -> bool:
    """Record a finished restore step; false when the row exists or the target is gone."""
    rows = await session.execute(
        INSERT_RESTORE_DONE_SQL,
        {
            'run_id': run_id,
            'target_id': target_id,
            'kind': kind,
            'status': status,
            'started_at': started_at,
            'error_code': error_code,
        },
    )
    return rows.first() is not None


# --- the restore: the post-restore transaction, in the restored database as the superuser --------------------
# A logical restore keeps ``xid8`` values of the cluster that wrote them; in a new cluster they can lie above its
# counter (PostgreSQL 18, 9.27.5: xid8 "does not wrap around during the life of an installation"). Rows at or above
# ``pg_snapshot_xmin(pg_current_snapshot())`` are settled to it. ``claims`` is append only, so its trigger is off
# for the settle and on again inside the same transaction (the pattern of revision ``0010b``).

SETTLED_XID_SQL: Final = text('SELECT pg_snapshot_xmin(pg_current_snapshot())::text')
TRUNCATE_EVENTS_SQL: Final = text('TRUNCATE events')
CLAIMS_TRIGGER_OFF_SQL: Final = text('ALTER TABLE claims DISABLE TRIGGER claims_append_only')
CLAIMS_TRIGGER_ON_SQL: Final = text('ALTER TABLE claims ENABLE TRIGGER claims_append_only')
SETTLE_PHOTOS_SQL: Final = text(
    'UPDATE photos SET added_xid = CAST(:settled AS xid8) WHERE added_xid >= CAST(:settled AS xid8)'
)
SETTLE_CLAIMS_SQL: Final = text(
    'UPDATE claims SET added_xid = CAST(:settled AS xid8) WHERE added_xid >= CAST(:settled AS xid8)'
)
"""The two settles: job statements over whole tables, timed at 500,000 photos by the gate."""
EXPIRE_LEASES_SQL: Final = text(
    "UPDATE jobs SET lease_expires_at = now() - interval '1 second' "
    "WHERE status IN ('running', 'cancelling')"
)
"""The restored jobs that say they run belong to workers of another time: their leases end now, so the reaper's
rule a (``jobs_reaper.lose_expired``) moves them (``ix_jobs_live``)."""
FINISH_RESTORE_SQL: Final = text(
    "UPDATE backup_runs SET status = 'succeeded', finished_at = now(), error_code = NULL, "
    "detail = coalesce(detail, '{}'::jsonb) || :detail WHERE run_id = :run_id "
    "AND kind IN ('restore', 'restore_undo') RETURNING run_key"
).bindparams(bindparam('detail', type_=JSONB))
"""The restore's own row, written into the restore database by the prepare, closed (``uq_backup_runs_run_id``)."""


def settled_xid(session: Session) -> str:
    return str(session.execute(SETTLED_XID_SQL).scalar_one())


def truncate_events(session: Session) -> None:
    session.execute(TRUNCATE_EVENTS_SQL)


def settle_added_xids(session: Session, settled: str) -> tuple[int, int]:
    """Bring ``photos.added_xid`` and ``claims.added_xid`` at or above ``settled`` down to it; how many of each."""
    photos = rows_affected(session.execute(SETTLE_PHOTOS_SQL, {'settled': settled}))
    session.execute(CLAIMS_TRIGGER_OFF_SQL)
    claims = rows_affected(session.execute(SETTLE_CLAIMS_SQL, {'settled': settled}))
    session.execute(CLAIMS_TRIGGER_ON_SQL)
    return photos, claims


def expire_live_leases(session: Session) -> int:
    return rows_affected(session.execute(EXPIRE_LEASES_SQL))


def finish_restore(session: Session, run_id: uuid.UUID, detail: Mapping[str, Any]) -> bool:
    """Close the restore's row; false when the restored database holds no such row."""
    rows = session.execute(FINISH_RESTORE_SQL, {'run_id': run_id, 'detail': dict(detail)})
    return rows.first() is not None


ADD_RESTORE_DETAIL_SQL: Final = text(
    "UPDATE backup_runs SET detail = coalesce(detail, '{}'::jsonb) || :detail WHERE run_id = :run_id "
    "AND kind IN ('restore', 'restore_undo') RETURNING run_key"
).bindparams(bindparam('detail', type_=JSONB))
"""RS2: what a restore's later steps add to its row (the files put back), ``uq_backup_runs_run_id``."""


async def add_restore_detail(
    session: AsyncSession, run_id: uuid.UUID, detail: Mapping[str, Any]
) -> bool:
    """Merge ``detail`` into the restore's row; false when the database holds no such row."""
    rows = await session.execute(ADD_RESTORE_DETAIL_SQL, {'run_id': run_id, 'detail': dict(detail)})
    return rows.first() is not None


# --- the restore's prepare: the point, and what the restore database takes over from the live one ---------------

POINT_SQL: Final = text(
    f'SELECT {RUN_COLUMNS}, t.target_id FROM backup_runs r JOIN backup_targets t ON t.target_key = r.target_key '  # nosec B608  constants only
    "WHERE r.run_id = :run_id AND r.target_key = :target_key AND r.kind = 'backup' "
    "AND r.status IN ('succeeded', 'partial') AND r.forgotten_at IS NULL AND r.db_snapshot IS NOT NULL"
)
"""One restore point of a target by its wire id (``uq_backup_runs_run_id``)."""


async def point(session: AsyncSession, target_key: int, run_id: uuid.UUID) -> RunRow | None:
    """The target's restore point ``run_id``, or ``None`` when it is not one (failed, forgotten, another target)."""
    row = (await session.execute(POINT_SQL, {'run_id': run_id, 'target_key': target_key})).first()
    return None if row is None else _run(row)


# The database-level grants and the role settings of a database are not in a dump without ``--create`` (PostgreSQL
# 18 pg_restore, ``--create``), and ``ALTER ROLE ... IN DATABASE`` settings are keyed by the database's oid, so
# they stay with the old database across a rename: the prepare reads them from the live database and writes them
# onto the restore database. Statements on an autocommit psycopg connection as the superuser.

DATABASE_GRANTS_SQL: Final = (
    'SELECT d.datacl IS NULL AS default_acl, pg_get_userbyid(d.datdba) AS owner, a.privilege_type, '
    'a.is_grantable, r.rolname AS grantee FROM pg_database d '
    'LEFT JOIN LATERAL aclexplode(d.datacl) a ON true LEFT JOIN pg_roles r ON r.oid = a.grantee '
    'WHERE d.datname = %s ORDER BY r.rolname NULLS FIRST, a.privilege_type'
)
DATABASE_ROLE_SETTINGS_SQL: Final = (
    'SELECT r.rolname AS role, s.setconfig FROM pg_db_role_setting s '
    'JOIN pg_database d ON d.oid = s.setdatabase LEFT JOIN pg_roles r ON r.oid = s.setrole '
    'WHERE d.datname = %s ORDER BY r.rolname NULLS FIRST'
)
DATABASE_PRIVILEGES: Final = frozenset({'CREATE', 'TEMPORARY', 'CONNECT'})
LIST_SETTINGS: Final = frozenset(
    {'search_path', 'temp_tablespaces', 'local_preload_libraries', 'session_preload_libraries'}
)
"""Settings whose value is a list: ``setconfig`` keeps them as one comma-separated string, each element written back
as its own literal (the way ``pg_dump`` writes them), never as one quoted string."""
_SETTING_NAME = re.compile(r'^[a-z_][a-z0-9_.]*$')


@dataclass(frozen=True)
class DatabaseGrant:
    grantee: str | None
    """``None`` is ``PUBLIC``."""
    privilege: str
    grantable: bool


@dataclass(frozen=True)
class DatabaseGrants:
    owner: str
    grants: tuple[DatabaseGrant, ...] | None
    """``None`` is the default access list (the owner and ``PUBLIC``'s connect and temporary)."""


def database_grants(conn: psycopg.Connection[Any], name: str) -> DatabaseGrants | None:
    """The access list of database ``name``, or ``None`` when there is no such database."""
    rows = conn.execute(DATABASE_GRANTS_SQL, (name,)).fetchall()
    if not rows:
        return None
    default_acl, owner = rows[0][0], str(rows[0][1])
    if default_acl:
        return DatabaseGrants(owner, None)
    grants = tuple(
        DatabaseGrant(None if grantee is None else str(grantee), str(privilege), bool(grantable))
        for _d, _o, privilege, grantable, grantee in rows
    )
    return DatabaseGrants(owner, grants)


def apply_grants(conn: psycopg.Connection[Any], database: str, found: DatabaseGrants) -> None:
    """Make the access list of ``database`` the one ``found`` describes."""
    if found.grants is None:
        return
    target = sql.Identifier(database)
    conn.execute(sql.SQL('REVOKE ALL ON DATABASE {} FROM PUBLIC').format(target))
    conn.execute(
        sql.SQL('REVOKE ALL ON DATABASE {} FROM {}').format(target, sql.Identifier(found.owner))
    )
    for grant in found.grants:
        if grant.privilege not in DATABASE_PRIVILEGES:
            raise ValueError(f'not a database privilege: {grant.privilege!r}')
        who = sql.SQL('PUBLIC') if grant.grantee is None else sql.Identifier(grant.grantee)
        option = sql.SQL(' WITH GRANT OPTION') if grant.grantable else sql.SQL('')
        conn.execute(
            sql.SQL('GRANT {} ON DATABASE {} TO {}{}').format(
                sql.SQL(grant.privilege), target, who, option
            )
        )


def database_role_settings(
    conn: psycopg.Connection[Any], name: str
) -> list[tuple[str | None, list[str]]]:
    """``(role or None for every role, ["name=value", ...])`` of database ``name``."""
    rows = conn.execute(DATABASE_ROLE_SETTINGS_SQL, (name,)).fetchall()
    return [(None if r[0] is None else str(r[0]), [str(c) for c in r[1] or ()]) for r in rows]


def setting_statement(database: str, role: str | None, item: str) -> sql.Composed:
    """``ALTER ROLE ... IN DATABASE ... SET`` (or ``ALTER DATABASE ... SET``) for one ``name=value`` item."""
    name, _sep, value = item.partition('=')
    if not _SETTING_NAME.fullmatch(name):
        raise ValueError(f'not a setting name: {name!r}')
    parts = [v.strip().strip('"') for v in value.split(',')] if name in LIST_SETTINGS else [value]
    values = sql.SQL(', ').join(sql.Literal(v) for v in parts)
    if role is None:
        return sql.SQL('ALTER DATABASE {} SET {} TO {}').format(
            sql.Identifier(database), sql.Identifier(*name.split('.')), values
        )
    return sql.SQL('ALTER ROLE {} IN DATABASE {} SET {} TO {}').format(
        sql.Identifier(role), sql.Identifier(database), sql.Identifier(*name.split('.')), values
    )


def apply_role_settings(
    conn: psycopg.Connection[Any], database: str, settings: list[tuple[str | None, list[str]]]
) -> None:
    for role, items in settings:
        for item in items:
            conn.execute(setting_statement(database, role, item))


# Inside the restore database, as the superuser in one transaction: the live targets by name (the database's own
# row keeps its settings and takes the live id, kind and repository, which name this install's repository and the
# wire id; a target added after the dump is inserted), and the restore's own row the swap closes.

TARGET_RECORD: Final = (
    'target_id uuid, name text, kind text, repository text, enabled boolean, time_zone text, '
    'schedule_hour smallint, every_hours smallint, keep_daily smallint, keep_weekly smallint, '
    'keep_monthly smallint, include_originals boolean, include_state_files boolean, '
    'include_promoted_models boolean, include_install_files boolean, include_sources text[], '
    'verify_every_days smallint, check_next_group smallint, check_groups smallint'
)
TARGET_FIELDS: Final = tuple(part.split()[0] for part in TARGET_RECORD.split(', '))
TARGET_IDENTITY: Final = ('target_id', 'kind', 'repository')
# upsert kept as written: a restore-time copy of rows given as JSON with no model to key on; every identity field is written
COPY_TARGETS_SQL: Final = text(
    f'INSERT INTO backup_targets ({", ".join(TARGET_FIELDS)}) '  # nosec B608  constants only
    f'SELECT {", ".join(TARGET_FIELDS)} FROM jsonb_to_recordset(:rows) AS t({TARGET_RECORD}) '
    'ON CONFLICT (name) DO UPDATE SET ' + ', '.join(f'{f} = EXCLUDED.{f}' for f in TARGET_IDENTITY)
).bindparams(bindparam('rows', type_=JSONB))
INSERT_RESTORE_RUNNING_SQL: Final = text(
    'INSERT INTO backup_runs (run_id, target_key, kind, status, started_at, detail) '
    "SELECT :run_id, t.target_key, :kind, 'running', :started_at, :detail FROM backup_targets t "
    'WHERE t.target_id = :target_id ON CONFLICT (run_id) DO NOTHING RETURNING run_key'
).bindparams(bindparam('detail', type_=JSONB))


def copy_targets(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write the live targets into the restore database (each a mapping of :data:`TARGET_FIELDS` as JSON)."""
    if rows:
        session.execute(COPY_TARGETS_SQL, {'rows': [dict(r) for r in rows]})


def insert_restore_running(
    session: Session,
    *,
    run_id: uuid.UUID,
    target_id: uuid.UUID,
    started_at: dt.datetime,
    detail: Mapping[str, Any],
    kind: str,
) -> bool:
    """The restore's (or undo's) own row in the database the swap brings in; false when the target is not there."""
    rows = session.execute(
        INSERT_RESTORE_RUNNING_SQL,
        {
            'kind': kind,
            'run_id': run_id,
            'target_id': target_id,
            'started_at': started_at,
            'detail': dict(detail),
        },
    )
    return rows.first() is not None

"""The statements over ``backup_runs``: what each target did (chapter 11).

A run row is the served index of the repository: the repository is the truth of which restore points exist
(``reconcile``). Every list is paged by ``run_key`` (keyset, never ``OFFSET``). The statements the screen reads
for a whole page of targets are one statement each over every target (a ``LATERAL`` per target, never a query
per row). Functions take the caller's session and never commit.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import ARRAY, Text, bindparam, text
from sqlalchemy.dialects.postgresql import JSONB


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.engine import Connection
    from sqlalchemy.ext.asyncio import AsyncSession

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
"""R7, every target's newest verified run (``ix_backup_runs_verified``): the last good backup."""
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
    """R7: each target's newest verified run."""
    return await _per_target(session, R7_LAST_VERIFIED_SQL)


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


async def insert_missing_points(
    session: AsyncSession, target_key: int, points: Sequence[Mapping[str, Any]]
) -> int:
    """R4: add the repository's complete runs the index does not hold (each a mapping of ``run_id``,
    ``started_at``, ``finished_at``, ``db_snapshot``, ``files_snapshots``, as JSON scalars); how many were added."""
    if not points:
        return 0
    rows = await session.execute(
        R4_INSERT_POINTS_SQL, {'target_key': target_key, 'points': list(points)}
    )
    return len(rows.all())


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
    "UPDATE backup_runs SET status = 'failed', finished_at = now() "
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
    'SELECT DISTINCT storage_key FROM photos WHERE storage_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=ARRAY(Text())))
"""The storage keys among a short list that some photo of any library holds: a few unreadable files at most."""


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
"""R14, each target's newest finished backup when no check has been written for it (``ix_backup_runs_target``):
the tick starts one check per such run."""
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

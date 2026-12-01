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

from sqlalchemy import text


if TYPE_CHECKING:
    import datetime as dt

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
    where="x.kind = 'backup' AND x.status = 'succeeded' AND x.forgotten_at IS NULL",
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

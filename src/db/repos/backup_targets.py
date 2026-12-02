"""The statements over ``backup_targets``: the places a library is copied to (chapter 11).

The table is deployment-wide (no project column, no row-level security) and holds a handful of rows, so
:data:`T1_SQL` reads it whole by the primary key. A target is found from the wire by the unique ``target_id``
(:data:`T2_SQL`). A target is created and removed, and its credentials set, only by the server's command line
(``scripts/backup/cli.py``): :func:`insert` and :func:`delete_by_name` are its two writes; no route calls them. Functions take the caller's session and never commit.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import ARRAY, UUID, bindparam, func, select, text, update

from src.db.models.backup import BackupTarget as BackupTargetModel


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

COLUMNS: Final = (
    'target_key, target_id, name, kind, repository, enabled, time_zone, schedule_hour, every_hours, '
    'keep_daily, keep_weekly, keep_monthly, include_originals, include_state_files, '
    'include_promoted_models, include_install_files, include_sources, verify_every_days, '
    'check_next_group, check_groups'
)
T1_SQL: Final = f'SELECT {COLUMNS} FROM backup_targets ORDER BY target_key'  # nosec B608  constants only
"""T1, every target: the table is one page, so the read has no index to choose."""
T2_SQL: Final = f'SELECT {COLUMNS} FROM backup_targets WHERE target_id = :target_id'  # nosec B608  constants only
"""T2, one target by its wire id (``uq_backup_targets_target_id``)."""
INSERT_SQL: Final = (
    'INSERT INTO backup_targets (name, kind, repository) VALUES (:name, :kind, :repository) '
    f'RETURNING {COLUMNS}'  # nosec B608  constants only
)
"""T3, one target made by the command line: every other column takes its default (``uq_backup_targets_name``
refuses a second row of the name)."""
DELETE_SQL: Final = 'DELETE FROM backup_targets WHERE name = :name RETURNING target_key'
"""T4, one target removed by its name (``uq_backup_targets_name``); its runs go with it (``ON DELETE CASCADE``)."""
PATCHABLE: Final = frozenset(
    {
        'enabled',
        'time_zone',
        'schedule_hour',
        'every_hours',
        'keep_daily',
        'keep_weekly',
        'keep_monthly',
        'include_originals',
        'include_state_files',
        'include_promoted_models',
        'include_install_files',
        'include_sources',
        'verify_every_days',
    }
)
"""The columns a screen may change: never the name, the kind or the repository."""
SOURCES_SQL: Final = text(
    'SELECT id, kind, config FROM ingest_sources WHERE id = ANY(:ids)'
).bindparams(bindparam('ids', type_=ARRAY(UUID(as_uuid=True))))
"""The ingest sources named by a target's includes, by the primary key."""


@dataclass(frozen=True)
class TargetRow:
    target_key: int
    target_id: uuid.UUID
    name: str
    kind: str
    repository: str
    enabled: bool
    time_zone: str
    schedule_hour: int
    every_hours: int
    keep_daily: int
    keep_weekly: int
    keep_monthly: int
    include_originals: bool
    include_state_files: bool
    include_promoted_models: bool
    include_install_files: bool
    include_sources: list[str]
    verify_every_days: int
    check_next_group: int
    check_groups: int


@dataclass(frozen=True)
class SourceRef:
    """A folder or bucket source of a library: ``path`` is set for a folder source."""

    source_id: uuid.UUID
    kind: str
    path: str | None


def _target(row: Any) -> TargetRow:
    return TargetRow(**{c.strip(): row._mapping[c.strip()] for c in COLUMNS.split(',')})


async def list_all(session: AsyncSession) -> list[TargetRow]:
    """T1: every target, oldest first."""
    return [_target(r) for r in await session.execute(text(T1_SQL))]


async def get_by_id(session: AsyncSession, target_id: uuid.UUID) -> TargetRow | None:
    """T2: the target with this wire id, or ``None``."""
    row = (await session.execute(text(T2_SQL), {'target_id': target_id})).first()
    return None if row is None else _target(row)


async def insert(session: AsyncSession, name: str, kind: str, repository: str) -> TargetRow:
    """T3: make a target with the defaults of ``backup_policy``; a name already taken raises ``IntegrityError``."""
    row = (
        await session.execute(
            text(INSERT_SQL), {'name': name, 'kind': kind, 'repository': repository}
        )
    ).one()
    return _target(row)


async def delete_by_name(session: AsyncSession, name: str) -> bool:
    """T4: remove the target of this name; whether there was one. The repository itself is never touched."""
    return (await session.execute(text(DELETE_SQL), {'name': name})).first() is not None


async def patch(
    session: AsyncSession, target_key: int, changes: Mapping[str, Any]
) -> TargetRow | None:
    """Change the named columns of a target (only :data:`PATCHABLE` ones) and return it as it reads now."""
    unknown = set(changes) - PATCHABLE
    if unknown:
        raise ValueError(f'not a patchable backup target column: {sorted(unknown)}')
    columns = [getattr(BackupTargetModel, c.strip()) for c in COLUMNS.split(',')]
    if not changes:
        read = select(*columns).where(BackupTargetModel.target_key == target_key)
        row = (await session.execute(read)).first()
    else:
        write = (
            update(BackupTargetModel)
            .where(BackupTargetModel.target_key == target_key)
            .values(**changes, updated_at=func.now())
            .returning(*columns)
        )
        row = (await session.execute(write)).first()
    return None if row is None else _target(row)


async def sources_by_id(
    session: AsyncSession, ids: Sequence[uuid.UUID]
) -> dict[uuid.UUID, SourceRef]:
    """Which of these ingest sources exist (by ``ingest_sources_pkey``) and where a folder source reads."""
    if not ids:
        return {}
    found: dict[uuid.UUID, SourceRef] = {}
    for row in await session.execute(SOURCES_SQL, {'ids': list(ids)}):
        config = row.config if isinstance(row.config, dict) else {}
        path = config.get('path')
        found[row.id] = SourceRef(
            row.id, row.kind, path if isinstance(path, str) and path else None
        )
    return found

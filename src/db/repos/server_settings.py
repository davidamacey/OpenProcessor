"""The server settings row: ``deployment_settings('server_settings')``.

One row whose jsonb value is the five sections of :mod:`src.services.server_settings`, written whole with an expected
revision. A write bumps the ``server_settings`` counter of ``deployment_counters`` in the same transaction, so every
process that caches the row sees it within the counter window (:mod:`src.services.projects.counter_watch`). Every
function takes the caller's session inside a deployment transaction and never commits. The async and the sync
function of a pair send the same statement (``tests/db/test_server_settings_plan.py`` reads their plans).

Revision ``0`` means no row. A create is an insert that does nothing when the row exists; a change is an update that
matches the expected revision, so two writers of the same revision cannot both win (PostgreSQL "Transaction
Isolation": the second update re-reads the row and finds no match under READ COMMITTED).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from sqlalchemy import text

from src.config.advisory_locks import MODEL_CHOICE
from src.db.repos.config_base import RevisionConflictError, actor_label
from src.db.repos.deployment_counters import bump_counter, bump_counter_sync


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session

KEY: Final = 'server_settings'
COUNTER: Final = 'server_settings'
"""The ``deployment_counters`` row every write bumps."""
NO_ROW: Final = 0

READ_SQL: Final = 'SELECT value, revision FROM deployment_settings WHERE key = :key'
CREATE_SQL: Final = (
    'INSERT INTO deployment_settings (key, value, updated_by) '
    'VALUES (:key, CAST(:value AS jsonb), :by) '
    'ON CONFLICT (key) DO NOTHING RETURNING revision'
)
UPDATE_SQL: Final = (
    'UPDATE deployment_settings SET value = CAST(:value AS jsonb), revision = revision + 1, '
    'updated_at = now(), updated_by = :by '
    'WHERE key = :key AND revision = :expected RETURNING revision'
)
_LOCK_MODELS = text(f'SELECT pg_advisory_xact_lock({MODEL_CHOICE}, 0)')  # nosec B608  an int constant
_LOCK_MODELS_SHARED = text(
    f'SELECT pg_advisory_xact_lock_shared({MODEL_CHOICE}, 0)'  # nosec B608  an int constant
)
_READ = text(READ_SQL)
_CREATE = text(CREATE_SQL)
_UPDATE = text(UPDATE_SQL)


class Stored(NamedTuple):
    value: dict[str, Any]
    revision: int


def _stored(row: Any) -> Stored | None:
    return None if row is None else Stored(dict(row.value), int(row.revision))


def _write_params(value: dict[str, Any], expected_revision: int, by: str | None) -> dict[str, Any]:
    params: dict[str, Any] = {'key': KEY, 'value': json.dumps(value), 'by': actor_label(by)}
    if expected_revision != NO_ROW:
        params['expected'] = expected_revision
    return params


async def lock_model_choice(session: AsyncSession, *, shared: bool = False) -> None:
    """Held to the end of the transaction: exclusive for a write of the models that are off, ``shared`` for the
    activation of a profile that runs models. Take it before the read the write is decided on."""
    await session.execute(_LOCK_MODELS_SHARED if shared else _LOCK_MODELS)


async def read(session: AsyncSession) -> Stored | None:
    """The stored document and its revision, ``None`` while nothing was saved."""
    return _stored((await session.execute(_READ, {'key': KEY})).one_or_none())


def read_sync(session: Session) -> Stored | None:
    return _stored(session.execute(_READ, {'key': KEY}).one_or_none())


async def write(
    session: AsyncSession, value: dict[str, Any], *, expected_revision: int, by: str | None = None
) -> int:
    """Store ``value`` over the revision the caller read (``0``: no row yet); the new revision.
    :class:`~src.db.repos.config_base.RevisionConflictError` carries the stored revision when it moved."""
    statement = _CREATE if expected_revision == NO_ROW else _UPDATE
    revision = (
        await session.execute(statement, _write_params(value, expected_revision, by))
    ).scalar_one_or_none()
    if revision is None:
        current = await read(session)
        raise RevisionConflictError(NO_ROW if current is None else current.revision)
    await bump_counter(session, COUNTER)
    return int(revision)


def write_sync(
    session: Session, value: dict[str, Any], *, expected_revision: int, by: str | None = None
) -> int:
    statement = _CREATE if expected_revision == NO_ROW else _UPDATE
    revision = session.execute(
        statement, _write_params(value, expected_revision, by)
    ).scalar_one_or_none()
    if revision is None:
        current = read_sync(session)
        raise RevisionConflictError(NO_ROW if current is None else current.revision)
    bump_counter_sync(session, COUNTER)
    return int(revision)

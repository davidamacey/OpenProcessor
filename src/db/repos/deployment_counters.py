"""Revision counters in ``deployment_counters``: one row per thing a process may cache.

A writer bumps the row in the SAME transaction as the write it guards, so a reader that sees a new value
sees the committed write. A reader keeps what it read under the value it saw and reads the counters again at
most once a window (:mod:`src.services.projects.counter_watch`), so a change reaches every process within
that window. The rows:

- ``projects_revision``: the project registry (:mod:`src.db.repos.projects`).
- ``accounts``: what a cached API-key lookup holds (the key's revocation and expiry, its person's state and
  role). Every write that changes one bumps it (:func:`bump_accounts_revision`);
  ``tests/auth/test_accounts_bump_guard.py`` fails for a repository function that writes ``api_keys`` or
  ``users`` without it.
- ``project_settings:<project id>``: the library settings of one project (:func:`bump_settings_revision`).

The table has no row-level policy, so a bump works in any scope.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import Insert, insert as pg_insert

from src.db.models.projects import DeploymentCounter


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session

ACCOUNTS_COUNTER: Final = 'accounts'
SETTINGS_COUNTER_PREFIX: Final = 'project_settings:'
BUMPED_INFO_KEY: Final = 'deployment_counters_bumped'
"""``Session.info`` key set when the session bumped a counter: the process watch expires its snapshot when that
session commits, so the writer's own process reads the new value at once."""
SETTINGS_WRITTEN_INFO_KEY: Final = 'project_settings_written'
"""``Session.info`` key holding the projects whose settings this transaction wrote: it reads them from the
row, never from a cache, because its own write is not committed."""


def settings_counter(project_id: uuid.UUID) -> str:
    return f'{SETTINGS_COUNTER_PREFIX}{project_id}'


def _bump(name: str) -> Insert:
    # upsert kept as written: a counter: the stored value plus one, not the inserted value
    return (
        pg_insert(DeploymentCounter)
        .values(name=name, value=1)
        .on_conflict_do_update(
            index_elements=[DeploymentCounter.name], set_={'value': DeploymentCounter.value + 1}
        )
    )


async def bump_counter(session: AsyncSession, name: str) -> None:
    """Add one to the counter ``name`` (created at 1)."""
    await session.execute(_bump(name))
    session.sync_session.info[BUMPED_INFO_KEY] = True


def bump_counter_sync(session: Session, name: str) -> None:
    session.execute(_bump(name))
    session.info[BUMPED_INFO_KEY] = True


async def bump_accounts_revision(session: AsyncSession) -> None:
    """Call in the transaction of every write that revokes or ends a key, or changes a person's state or
    role."""
    await bump_counter(session, ACCOUNTS_COUNTER)


def bump_accounts_revision_sync(session: Session) -> None:
    bump_counter_sync(session, ACCOUNTS_COUNTER)


async def bump_settings_revision(session: AsyncSession, project_id: uuid.UUID) -> None:
    """Call in the transaction of every write of a ``project_settings`` column the library settings read."""
    _mark_settings_written(session.sync_session, project_id)
    await bump_counter(session, settings_counter(project_id))


def bump_settings_revision_sync(session: Session, project_id: uuid.UUID) -> None:
    _mark_settings_written(session, project_id)
    bump_counter_sync(session, settings_counter(project_id))


def _mark_settings_written(session: Session, project_id: uuid.UUID) -> None:
    written: set[uuid.UUID] = session.info.setdefault(SETTINGS_WRITTEN_INFO_KEY, set())
    written.add(project_id)


def read_counters_sync(session: Session, names: Collection[str]) -> dict[str, int]:
    """The values of the counters among ``names`` that exist, in one indexed read of the primary key."""
    rows = session.execute(
        select(DeploymentCounter.name, DeploymentCounter.value).where(
            DeploymentCounter.name.in_(sorted(names))
        )
    )
    return {name: int(value) for name, value in rows}

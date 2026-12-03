"""What the backup command line reads and writes in the database, behind the backup service.

``scripts/backup`` (``./openprocessor backup ...``, the offline restore) runs as ``__main__``: it may not open a
deployment-wide transaction itself (``src/db/scope_allowlist.py``), and the targets and restore points it
needs are deployment-wide tables. Each function opens its own session and transaction, as the system (the
script has bound its process actor, ``bind_script_actor``), and answers plain rows.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Final

from sqlalchemy.exc import IntegrityError

from src.db.repos import backup_runs as runs_repo, backup_targets as targets_repo
from src.db.session import async_session_factory, deployment_tx


if TYPE_CHECKING:
    from src.db.repos.backup_runs import RunRow
    from src.db.repos.backup_targets import TargetRow

_REASON: Final = 'backup command line: the targets and points are deployment-wide'


class TargetNameTakenError(ValueError):
    """A backup place of this name already exists."""


async def list_targets() -> list[TargetRow]:
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        return await targets_repo.list_all(session)


async def add_target(name: str, kind: str, repository: str) -> TargetRow:
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        try:
            return await targets_repo.insert(session, name, kind, repository)
        except IntegrityError:
            raise TargetNameTakenError(name) from None


async def remove_target(name: str) -> bool:
    """Whether a target of this name existed; its repository and password file are never touched."""
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        return await targets_repo.delete_by_name(session, name)


async def newest_point(target_key: int) -> RunRow | None:
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        page = await runs_repo.points_page(session, target_key, runs_repo.FIRST_AFTER, 1)
    return page[0] if page else None


async def point(target_key: int, run_id: uuid.UUID) -> RunRow | None:
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        return await runs_repo.point(session, target_key, run_id)


async def targets_and_estimates(*, with_estimates: bool) -> tuple[list[TargetRow], dict[str, int]]:
    """Every target, and (when asked) the catalogue's row estimate of each counted table, in one transaction."""
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        rows = await targets_repo.list_all(session)
        estimates = await runs_repo.table_estimates(session) if with_estimates else {}
    return rows, estimates

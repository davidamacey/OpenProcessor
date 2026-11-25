"""The privacy policy of text on an object: one row per project (no row reads as ``off``).

Every function takes a session already inside ``project_tx`` and never commits. This module reads
and writes the row (:func:`put_policy`). Both statements use the primary key ``project_id``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.library_advanced import IdentityTextPolicy


if TYPE_CHECKING:
    import uuid
    from typing import Any

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.sql.dml import ReturningUpdate


@dataclass(frozen=True)
class PolicyRow:
    mode: str
    raw_retention_days: int | None
    revision: int


def read_statement(project_id: uuid.UUID) -> Select[str, int | None, int]:
    """The read by the primary key ``identity_text_policies_pkey``."""
    return select(
        IdentityTextPolicy.mode,
        IdentityTextPolicy.raw_retention_days,
        IdentityTextPolicy.revision,
    ).where(IdentityTextPolicy.project_id == project_id)


def update_statement(
    project_id: uuid.UUID,
    *,
    mode: str,
    raw_retention_days: int | None,
    expected_revision: int,
    by: str,
) -> ReturningUpdate[Any]:
    """The compare-and-set write by the primary key ``identity_text_policies_pkey``."""
    return (
        update(IdentityTextPolicy)
        .where(
            IdentityTextPolicy.project_id == project_id,
            IdentityTextPolicy.revision == expected_revision,
        )
        .values(
            mode=mode,
            raw_retention_days=raw_retention_days,
            revision=IdentityTextPolicy.revision + 1,
            updated_at=func.now(),
            updated_by=by,
        )
        .returning(IdentityTextPolicy.revision)
    )


async def read_policy(session: AsyncSession, project_id: uuid.UUID) -> PolicyRow | None:
    """The project's policy row (primary key ``project_id``); ``None`` before the first ``PUT``."""
    row = (await session.execute(read_statement(project_id))).one_or_none()
    return None if row is None else PolicyRow(row.mode, row.raw_retention_days, row.revision)


class PolicyRevisionConflictError(Exception):
    """``expected_revision`` is not the row's revision (0 means the caller saw no row)."""

    def __init__(self, current_revision: int) -> None:
        self.current_revision = current_revision
        super().__init__(f'revision conflict (current_revision={current_revision})')


async def put_policy(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    mode: str,
    raw_retention_days: int | None,
    expected_revision: int,
    by: str,
) -> PolicyRow:
    """Create the row (``expected_revision`` 0) or replace it when the revision is current; one
    statement either way, so two writers cannot both win. The primary key ``project_id`` serves
    both. Stored data is not touched: a mode change never removes a reading (only the purge does).

    Raises:
        PolicyRevisionConflictError: another write got in first.
    """
    if expected_revision == 0:
        won = (
            await session.execute(
                pg_insert(IdentityTextPolicy)
                .values(
                    project_id=project_id,
                    mode=mode,
                    raw_retention_days=raw_retention_days,
                    updated_by=by,
                )
                .on_conflict_do_nothing(index_elements=['project_id'])
                .returning(IdentityTextPolicy.revision)
            )
        ).scalar_one_or_none()
    else:
        won = (
            await session.execute(
                update_statement(
                    project_id,
                    mode=mode,
                    raw_retention_days=raw_retention_days,
                    expected_revision=expected_revision,
                    by=by,
                )
            )
        ).scalar_one_or_none()
    if won is None:
        current = await read_policy(session, project_id)
        raise PolicyRevisionConflictError(0 if current is None else current.revision)
    return PolicyRow(mode, raw_retention_days, won)

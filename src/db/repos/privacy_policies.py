"""The privacy settings of a project: one row per project (no row reads as plate mode ``raw`` and every action ``show``).

Every function takes a session already inside ``project_tx`` and never commits. This module reads and writes the row
(:func:`put_policy`). Both statements use the primary key ``project_id``. The row holds the plate text mode and its
retention, and the display action of faces and plates on each surface (plan 15 section 4.2); a write here replaces
all of them, so a caller names the actions it wants and none is reset by leaving it out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.library_advanced import PrivacyPolicy
from src.domain.privacy_display import ACTION_COLUMNS, PrivacyValues, parse_values


if TYPE_CHECKING:
    import uuid
    from typing import Any

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.sql.dml import ReturningUpdate


@dataclass(frozen=True)
class PolicyRow:
    plate_mode: str
    raw_retention_days: int | None
    revision: int
    actions: PrivacyValues = field(default_factory=PrivacyValues)
    """The six display actions; the default is what a project with no row reads as (all ``show``)."""


_ACTIONS = tuple(getattr(PrivacyPolicy, column) for column in ACTION_COLUMNS.values())
_RETURNED = (PrivacyPolicy.revision, *_ACTIONS)


def _actions(row: Any) -> PrivacyValues:
    return parse_values({column: getattr(row, column) for column in ACTION_COLUMNS.values()})


def _action_values(actions: PrivacyValues) -> dict[str, str]:
    return {column: getattr(actions, column) for column in ACTION_COLUMNS.values()}


def read_statement(project_id: uuid.UUID) -> Select[Any]:
    """The read by the primary key ``pk_privacy_policies``."""
    return select(
        PrivacyPolicy.plate_mode,
        PrivacyPolicy.raw_retention_days,
        PrivacyPolicy.revision,
        *_ACTIONS,
    ).where(PrivacyPolicy.project_id == project_id)


def update_statement(
    project_id: uuid.UUID,
    *,
    plate_mode: str,
    raw_retention_days: int | None,
    actions: PrivacyValues,
    expected_revision: int,
    by: str,
) -> ReturningUpdate[Any]:
    """The compare-and-set write by the primary key ``pk_privacy_policies``; it returns the new revision and the
    actions the row now holds."""
    return (
        update(PrivacyPolicy)
        .where(
            PrivacyPolicy.project_id == project_id,
            PrivacyPolicy.revision == expected_revision,
        )
        .values(
            plate_mode=plate_mode,
            raw_retention_days=raw_retention_days,
            **_action_values(actions),
            revision=PrivacyPolicy.revision + 1,
            updated_at=func.now(),
            updated_by=by,
        )
        .returning(*_RETURNED)
    )


async def read_policy(session: AsyncSession, project_id: uuid.UUID) -> PolicyRow | None:
    """The project's privacy row (primary key ``project_id``); ``None`` before the first ``PUT``.

    Raises:
        PrivacyRowError: a stored action is not one of the three (the check refuses it, so this is a database
            that was edited by hand); no reader guesses ``show``.
    """
    row = (await session.execute(read_statement(project_id))).one_or_none()
    if row is None:
        return None
    return PolicyRow(row.plate_mode, row.raw_retention_days, row.revision, _actions(row))


class PolicyRevisionConflictError(Exception):
    """``expected_revision`` is not the row's revision (0 means the caller saw no row)."""

    def __init__(self, current_revision: int) -> None:
        self.current_revision = current_revision
        super().__init__(f'revision conflict (current_revision={current_revision})')


async def put_policy(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    plate_mode: str,
    raw_retention_days: int | None,
    actions: PrivacyValues,
    expected_revision: int,
    by: str,
) -> PolicyRow:
    """Create the row (``expected_revision`` 0) or replace it when the revision is current; one
    statement either way, so two writers cannot both win. The primary key ``project_id`` serves
    both. Stored data is not touched: a mode change never removes a reading (only the purge does). The six display
    actions are part of the write and have no default here, so a caller cannot reset one by omission.

    Raises:
        PolicyRevisionConflictError: another write got in first.
    """
    if expected_revision == 0:
        won = (
            await session.execute(
                pg_insert(PrivacyPolicy)
                .values(
                    project_id=project_id,
                    plate_mode=plate_mode,
                    raw_retention_days=raw_retention_days,
                    **_action_values(actions),
                    updated_by=by,
                )
                .on_conflict_do_nothing(index_elements=['project_id'])
                .returning(*_RETURNED)
            )
        ).one_or_none()
    else:
        won = (
            await session.execute(
                update_statement(
                    project_id,
                    plate_mode=plate_mode,
                    raw_retention_days=raw_retention_days,
                    actions=actions,
                    expected_revision=expected_revision,
                    by=by,
                )
            )
        ).one_or_none()
    if won is None:
        current = await read_policy(session, project_id)
        raise PolicyRevisionConflictError(0 if current is None else current.revision)
    return PolicyRow(plate_mode, raw_retention_days, won.revision, _actions(won))

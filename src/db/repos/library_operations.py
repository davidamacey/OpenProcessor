"""The library's operations, newest first: the list the Activity screen reads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select, tuple_

from src.db.models.datasets import LabelOperation
from src.domain.library_operations import LISTED_OPERATION_KINDS


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class OperationListRow:
    id: uuid.UUID
    kind: str
    params: Any
    created_at: dt.datetime
    undone_at: dt.datetime | None


def page_statement(
    project: uuid.UUID, after: tuple[dt.datetime, uuid.UUID] | None, limit: int
) -> Select[Any]:
    """The page: the listed library kinds by keyset on ``(created_at DESC, id DESC)``
    (``ix_label_operations_recent``); no ``OFFSET``."""
    statement = (
        select(
            LabelOperation.id,
            LabelOperation.kind,
            LabelOperation.params,
            LabelOperation.created_at,
            LabelOperation.undone_at,
        )
        .where(
            LabelOperation.project_id == project,
            LabelOperation.kind.in_(LISTED_OPERATION_KINDS),
        )
        .order_by(LabelOperation.created_at.desc(), LabelOperation.id.desc())
        .limit(limit)
    )
    if after is not None:
        statement = statement.where(
            tuple_(LabelOperation.created_at, LabelOperation.id) < tuple_(*after)
        )
    return statement


async def list_library_operations(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    after: tuple[dt.datetime, uuid.UUID] | None,
    limit: int,
) -> list[OperationListRow]:
    """Up to ``limit`` library operations after the row ``after`` (its ``created_at`` and id)."""
    return [
        OperationListRow(*r) for r in await session.execute(page_statement(project, after, limit))
    ]


async def count_library_operations(session: AsyncSession, project: uuid.UUID) -> int:
    """How many library operations the project keeps: the retention caps bound it to 6,000."""
    found = await session.execute(
        select(func.count())
        .select_from(LabelOperation)
        .where(
            LabelOperation.project_id == project,
            LabelOperation.kind.in_(LISTED_OPERATION_KINDS),
        )
    )
    return int(found.scalar_one())

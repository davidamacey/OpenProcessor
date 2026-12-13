"""The statements of the timeline reads, run as the statement builders of ``src/db/queries/library_filter`` made them.

The timeline service chooses a statement (a row by key, the photos before a position, the month summary,
the buckets of a filter) and its bound values; these functions run it in the library's ``project_tx`` and
shape the answer. The plans of the statements are the builders' (``tests/db/test_library_timeline_plans.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.queries.totals import scalar_in_budget


if TYPE_CHECKING:
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession


def _statement(sql: str) -> Any:
    return text(sql)


async def first_mapping(
    session: AsyncSession, sql: str, params: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The first row of ``sql`` as a dict, or ``None``."""
    row = (await session.execute(_statement(sql), params)).mappings().first()
    return None if row is None else dict(row)


async def one_value(session: AsyncSession, sql: str, params: Mapping[str, Any]) -> Any:
    """The one value of ``sql``."""
    return (await session.execute(_statement(sql), params)).scalar_one()


async def all_rows(session: AsyncSession, sql: str, params: Mapping[str, Any]) -> list[Any]:
    """Every row of ``sql``."""
    return list((await session.execute(_statement(sql), params)).all())


async def capped_count(
    session: AsyncSession, sql: str, params: Mapping[str, Any], budget_ms: int
) -> Any | None:
    """The count of ``sql`` read inside ``budget_ms``, or ``None`` when it ran over."""
    return await scalar_in_budget(session, _statement(sql), params, budget_ms)

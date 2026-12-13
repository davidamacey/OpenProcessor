"""Runs the statements of one ``GET /regions`` page (built by ``src/db/queries/item_filter/boxes.py``).

The session is inside the caller's ``project_tx``; the statement text carries bound ``:name`` parameters
and is never given a value inline.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


async def rows(session: AsyncSession, sql: str, params: dict[str, Any]) -> list[Any]:
    return list((await session.execute(text(sql), params)).all())


async def scalar(session: AsyncSession, sql: str, params: dict[str, Any]) -> Any:
    return (await session.execute(text(sql), params)).scalar_one()

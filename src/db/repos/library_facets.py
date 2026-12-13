"""The grouped statement of one library facet, run over the photos a filter keeps."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


async def _all(session: AsyncSession, sql: str, params: dict[str, Any]) -> list[Any]:
    return list((await session.execute(text(sql), params)).all())


async def facet_rows(session: AsyncSession, sql: str, params: dict[str, Any]) -> list[Any]:
    """The rows of one facet statement (``value, label, count, values_total``)."""
    return await _all(session, sql, params)

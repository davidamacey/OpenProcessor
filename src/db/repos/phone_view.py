"""The read of what a phone may see: the photos of a key list that pass the library's view rule."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


async def _scalars(session: AsyncSession, sql: str, params: dict[str, Any]) -> list[Any]:
    return list((await session.execute(text(sql), params)).scalars())


async def keys_in_view(
    session: AsyncSession, sql: str, params: dict[str, Any], keys: Sequence[int]
) -> set[int]:
    """The keys of ``keys`` the statement ``sql`` (``subset_sql`` over the view conjuncts, with their
    bound ``params``) keeps, in one statement by the primary key of ``photo_state``."""
    return {int(k) for k in await _scalars(session, sql, {**params, 'keys': list(keys)})}

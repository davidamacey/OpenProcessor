"""The driver cursor of a session's connection, for ``COPY`` (SQLAlchemy has no API for it).

``AsyncConnection.get_raw_connection()`` returns the pool's proxied connection; its ``driver_connection`` is the
psycopg ``AsyncConnection`` (SQLAlchemy 2.1 docs, "PoolProxiedConnection.driver_connection"), typed
``Any | None`` because a connection that was closed has none. The four repositories that stream rows with
``cursor.copy`` open it here, so the closed-connection case is one error in one place.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncSession


@asynccontextmanager
async def driver_cursor(session: AsyncSession) -> AsyncIterator[Any]:
    """A psycopg cursor on the session's own connection (so on its transaction), closed on exit."""
    connection = await session.connection()
    raw = await connection.get_raw_connection()
    driver = raw.driver_connection
    if driver is None:
        msg = 'the session has no driver connection: it was closed'
        raise RuntimeError(msg)
    async with driver.cursor() as cursor:
        yield cursor

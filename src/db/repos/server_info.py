"""Facts a session reads about the server it is connected to."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

_CLUSTER_NAME = text("SELECT current_setting('cluster_name')")


async def cluster_name(session: AsyncSession) -> str | None:
    """The server's ``cluster_name`` setting (empty when none is set)."""
    name = await session.scalar(_CLUSTER_NAME)
    return None if name is None else str(name)

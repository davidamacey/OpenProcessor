"""The transaction-level advisory lock of a periodic tick (``pg_try_advisory_xact_lock``).

https://www.postgresql.org/docs/current/explicit-locking.html#ADVISORY-LOCKS
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncConnection

_LOCK = text('SELECT pg_try_advisory_xact_lock(:class, :obj)')


async def try_xact_lock(conn: AsyncConnection, lock_class: int, obj: int) -> bool:
    """``True`` when this transaction took ``(lock_class, obj)``; it is released when it ends."""
    return bool((await conn.execute(_LOCK, {'class': lock_class, 'obj': obj})).scalar_one())

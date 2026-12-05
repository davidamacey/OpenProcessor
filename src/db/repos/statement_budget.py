"""Bound every statement of the open transaction.

``SET LOCAL statement_timeout`` (https://www.postgresql.org/docs/18/sql-set.html) lasts to the end of the
transaction, so a pooled connection never carries it to the next user. It is ``set_config(..., is_local => true)``
here so the value is a bound parameter (https://www.postgresql.org/docs/18/functions-admin.html). A statement
that runs over is cancelled with ``query_canceled`` (SQLSTATE 57014,
https://www.postgresql.org/docs/18/errcodes-appendix.html).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import text


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

_SET: Final = text("SELECT set_config('statement_timeout', :limit, true)")


async def bound_statements(session: AsyncSession, seconds: int) -> None:
    """Cancel any statement of the session's current transaction that runs over ``seconds``.

    Raises:
        ValueError: ``seconds`` is not positive (0 would switch the limit off).
    """
    if seconds < 1:
        msg = f'seconds must be at least 1, not {seconds}'
        raise ValueError(msg)
    await session.execute(_SET, {'limit': f'{seconds}s'})
